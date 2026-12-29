#include "engine/models/qwen4/gdn.hpp"
#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <cooperative_groups.h>

#include <cmath>
#include <cstdint>
#include <mutex>

namespace cg = cooperative_groups;

namespace q4::engine {

namespace {

__device__ __forceinline__ float dev_bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float dev_softplus_threshold20(float x) {
    return (x <= kGdnSoftplusThreshold) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ void dev_compute_g_beta(
    float a,
    float b,
    float a_log,
    float dt_bias,
    float& g_out,
    float& beta_out) {
    const float sp = dev_softplus_threshold20(a + dt_bias);
    g_out = expf(-expf(a_log) * sp);
    beta_out = 1.0f / (1.0f + expf(-b));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    return q4::engine::warp_reduce_sum_f32(val);
}

__device__ __forceinline__ float halfwarp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float halfwarp_reduce_sum_mask(float val, unsigned mask) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset);
    }
    return val;
}

struct alignas(32) float8_v {
    float a0, a1, a2, a3, a4, a5, a6, a7;
};

struct alignas(32) uint8_v {
    std::uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

// Native SM120 256-bit (32B = 8 FP32) streaming loads/stores for read-once/write-once
// FP32 GDN recurrent state & snapshots (60 MiB/step @ B=1 .. 3.84 GiB/step @ B=64).
// Uses L1::no_allocate.L2::evict_first.L2::128B (256-bit streaming load that bypasses L1
// and lets L2 reclaim the line early): keeps q/k/v/weights hot in L1 and prefetches 512B state rows.
__device__ __forceinline__ float8_v ld_global_na_ef_v8_f32(const float* ptr) {
    float8_v v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(v.a0), "=f"(v.a1), "=f"(v.a2), "=f"(v.a3),
          "=f"(v.a4), "=f"(v.a5), "=f"(v.a6), "=f"(v.a7)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_na_v8_f32(float* ptr, float8_v v) {
    asm volatile(
        "st.global.L1::no_allocate.v8.f32 "
        "[%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(ptr),
           "f"(v.a0), "f"(v.a1), "f"(v.a2), "f"(v.a3),
           "f"(v.a4), "f"(v.a5), "f"(v.a6), "f"(v.a7));
}

// Native SM120 256-bit streaming store with L1::no_allocate.L2::evict_first
// (emits STG.E.NA.EFL2.256; forbids immediate-evict store STG.E.EF): avoids thrashing
// 128 MiB L2 with 128-256 MiB of write-once FP32 SSM state during high-batch decode (B>=9).
__device__ __forceinline__ void st_global_na_efl2_v8_f32(float* ptr, float8_v v) {
    asm volatile(
        "st.global.L1::no_allocate.L2::evict_first.v8.f32 "
        "[%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(ptr),
           "f"(v.a0), "f"(v.a1), "f"(v.a2), "f"(v.a3),
           "f"(v.a4), "f"(v.a5), "f"(v.a6), "f"(v.a7)
        : "memory");
}

// Native SM120 256-bit coherent WB store for the fallback.
__device__ __forceinline__ void st_global_wb_v8_f32(float* ptr, float8_v v) {
    asm volatile(
        "st.global.wb.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(ptr),
           "f"(v.a0), "f"(v.a1), "f"(v.a2), "f"(v.a3),
           "f"(v.a4), "f"(v.a5), "f"(v.a6), "f"(v.a7));
}

// Native SM120 256-bit streaming loads (256-bit load with 128B L2 prefetch): read-once streaming
// tensors bypass L1, let L2 reclaim lines early, and issue 128B L2 prefetch with zero extra regs.
__device__ __forceinline__ uint8_v ld_global_ef_v8_b32(const void* ptr) {
    uint8_v v;
    asm(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float8_v ld_global_ef_v8_f32(const float* ptr) {
    float8_v v;
    asm(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(v.a0), "=f"(v.a1), "=f"(v.a2), "=f"(v.a3),
          "=f"(v.a4), "=f"(v.a5), "=f"(v.a6), "=f"(v.a7)
        : "l"(ptr));
    return v;
}

// Volatile SM120 256-bit streaming load (L1 bypass + early L2 reclaim + 128B prefetch) pinned before the kernel early-launch wait.
__device__ __forceinline__ float8_v ld_global_ef_v8_f32_v(const float* ptr) {
    float8_v v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(v.a0), "=f"(v.a1), "=f"(v.a2), "=f"(v.a3),
          "=f"(v.a4), "=f"(v.a5), "=f"(v.a6), "=f"(v.a7)
        : "l"(ptr));
    return v;
}

// SM120 核函数提前启动辅助函数：
// - 上游核函数在所有退出路径都调用 gdn_pdl_trigger_launch() 发出提前启动信号，
//   使下游核函数可以提前启动并预取不可变权重与互不重叠的初始 SSM 状态。
// - 下游核函数在读取任何 conv_qkv 之前，必须先调用 gdn_pdl_wait_primary() 等待前序核函数完成信号。
__device__ __forceinline__ void gdn_pdl_trigger_launch() {
    q4::engine::pdl_trigger_launch();
}

__device__ __forceinline__ void gdn_pdl_wait_primary() {
    q4::engine::pdl_wait_primary();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" ::: "memory");
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_gdn_pdl_kernel(KernelFn fn, dim3 grid, dim3 block,
                                  std::size_t smem_bytes, cudaStream_t stream,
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

// 在等待前序核函数信号之后使用的 volatile 一致性 L1/L2 读取（不会被编译器提前到等待之前，
// 可变缓冲区不使用只读缓存）。
__device__ __forceinline__ uint4 ld_global_en_u4_v(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_en_u2_v(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.L1::evict_normal.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_global_en_u32_v(const std::uint32_t* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.L1::evict_normal.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_global_en_f32_v(const float* ptr) {
    float v;
    asm volatile("ld.global.L1::evict_normal.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 ld_global_en_bf16_v(const __nv_bfloat16* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.L1::evict_normal.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

// 仅供不可变权重使用的 volatile 缓存读取，固定在等待前序核函数信号之前执行（严禁用于可变张量）。
__device__ __forceinline__ __nv_bfloat16 ld_global_nc_bf16_v(const __nv_bfloat16* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

__device__ __forceinline__ uint2 ld_global_nc_u2_v(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

// 普通一致性 L1/L2 读取（不使用强同步访存，可变缓冲区不使用只读缓存，零缓存策略描述符寄存器开销）。
__device__ __forceinline__ uint8_v ld_global_en_v8_b32(const void* ptr) {
    uint8_v v;
    asm("ld.global.L1::evict_normal.L2::128B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr));
    return v;
}

// 绕过 L1、并预取 128B 到 L2 的一次性流式读取：用于 cp_dH / cp_O_local（128/64 位）
// 以及 out_core_staging / z（256 位，用完后允许 L2 提前回收缓存行）。
__device__ __forceinline__ float4 ld_global_na_ef_f4(const float4* ptr) {
    float4 v;
    asm("ld.global.L1::no_allocate.L2::128B.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 ld_global_na_ef_f2(const float2* ptr) {
    float2 v;
    asm("ld.global.L1::no_allocate.L2::128B.v2.f32 {%0, %1}, [%2];\n"
        : "=f"(v.x), "=f"(v.y)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_global_na_ef_f32(const float* ptr) {
    float v;
    asm("ld.global.L1::no_allocate.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_v ld_global_na_ef_v8_b32_v(const void* ptr) {
    uint8_v v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_v ld_global_ef_v8_b32_v(const void* ptr) {
    uint8_v v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 ld_global_cg_bf16(const __nv_bfloat16* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

__device__ __forceinline__ void st_global_cg_u32(void* ptr, std::uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_global_cg_u16(void* ptr, std::uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(ptr), "h"(v) : "memory");
}

__device__ __forceinline__ uint4 ld_global_en_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.L1::evict_normal.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_global_en_u32(const std::uint32_t* ptr) {
    std::uint32_t v;
    asm("ld.global.L1::evict_normal.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_global_en_f32(const float* ptr) {
    float v;
    asm("ld.global.L1::evict_normal.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::int32_t ld_global_en_s32(const std::int32_t* ptr) {
    std::int32_t v;
    asm("ld.global.L1::evict_normal.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

template <typename T>
__device__ __forceinline__ T* ld_global_en_ptr(T* const* ptr) {
    std::uint64_t v;
    asm("ld.global.L1::evict_normal.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return reinterpret_cast<T*>(v);
}

__device__ __forceinline__ std::uint8_t ld_global_en_u8(const std::uint8_t* ptr) {
    std::uint32_t v;
    asm("ld.global.L1::evict_normal.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<std::uint8_t>(v);
}

__device__ __forceinline__ __nv_bfloat16 ld_global_en_bf16(const __nv_bfloat16* ptr) {
    std::uint16_t v;
    asm("ld.global.L1::evict_normal.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

// Immutable-weight-only 256-bit cached load (NEVER use on mutable tensors).
__device__ __forceinline__ uint8_v ld_global_nc_v8_b32(const void* ptr) {
    uint8_v v;
    asm(
        "ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_v8_b32(void* ptr, uint8_v v) {
    asm volatile(
        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(ptr),
           "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3),
           "r"(v.x4), "r"(v.x5), "r"(v.x6), "r"(v.x7));
}

// 128-bit streaming loads/stores for FP32 GDN recurrent state (fallback / 16B).
__device__ __forceinline__ float4 ld_global_cs_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_na_f4(float4* ptr, float4 v) {
    asm volatile("st.global.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void st_global_na_f2(float2* ptr, float2 v) {
    asm volatile("st.global.L1::no_allocate.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y));
}

__device__ __forceinline__ void st_global_na_f32(float* ptr, float v) {
    asm volatile("st.global.L1::no_allocate.f32 [%0], %1;\n"
                 :: "l"(ptr), "f"(v));
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_u4(void* ptr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void st_global_u2(void* ptr, uint2 v) {
    asm volatile("st.global.v2.u32 [%0], {%1, %2};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ void st_global_u32(void* ptr, std::uint32_t v) {
    asm volatile("st.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(v));
}

// Bit-exact BF16x2 -> float2 unpack via single PRMT per element (saves 1 SHF/pair
// vs __bfloat1622float2's PRMT+2xSHF on SM120).
__device__ __forceinline__ float2 bf16x2_to_f2_fast(std::uint32_t packed) {
    float2 out;
    out.x = __uint_as_float(__byte_perm(packed, 0u, 0x1044u));
    out.y = __uint_as_float(__byte_perm(packed, 0u, 0x3244u));
    return out;
}

// Async 16-byte global->shared copy bypassing L1 (SM80+ / SM120).
__device__ __forceinline__ void cp_async_cg_16B(void* smem_ptr, const void* gmem_ptr) {
    const std::uint32_t smem_addr =
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

// Async 16-byte global->shared copy with hardware zero-fill when src_bytes == 0.
__device__ __forceinline__ void cp_async_cg_16B_zfill(
    void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    const std::uint32_t smem_addr =
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void ldmatrix_m8n8_x2(
    std::uint32_t& r0, std::uint32_t& r1, const void* smem_ptr) {
    const std::uint32_t addr =
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_m8n8_x2_trans(
    std::uint32_t& r0, std::uint32_t& r1, const void* smem_ptr) {
    const std::uint32_t addr =
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_m8n8_x4(
    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3,
    const void* smem_ptr) {
    q4::engine::ldmatrix_x4_b16(r0, r1, r2, r3, smem_ptr);
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// 绕过过期 L1 的 L2 一致性读取，用于最后一个线程块的跨线程块归约。
__device__ __forceinline__ float ld_global_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

// 绕过 L1 回写缓存的 L2 一致性写入，用于跨线程块归约数据交接。
__device__ __forceinline__ void st_global_cg_f32(float* ptr, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void st_global_cg_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void st_global_cg_s32(std::int32_t* ptr, std::int32_t v) {
    asm volatile("st.global.cg.s32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

// L1/L2 一致性全局读取（对可变解码输入不使用只读缓存）。
__device__ __forceinline__ __nv_bfloat16 ld_global_ca_bf16(const __nv_bfloat16* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.ca.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

__device__ __forceinline__ float ld_global_ca_f32_nv(const float* ptr) {
    float v;
    asm("ld.global.ca.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

// 供展开的大批量张量循环使用的非 volatile 一致性 L1/L2 读取：仍发出
// 精确的 L1/L2 一致性读取指令（不使用只读缓存），同时允许编译器重叠多个循环迭代的独立读取。
__device__ __forceinline__ __nv_bfloat16 ld_global_ca_bf16_nv(const __nv_bfloat16* ptr) {
    std::uint16_t v;
    asm("ld.global.ca.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

__device__ __forceinline__ uint4 ld_global_ca_u4_nv(const uint4* ptr) {
    uint4 v;
    asm("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_ca_f4_nv(const float4* ptr) {
    float4 v;
    asm("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

// Fast PTX math helpers (CALL=0, FCHK=0 on SM120; exact edge handling for +-inf/NaN).
__device__ __forceinline__ float fast_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_exp_f32(float x) {
    constexpr float kLog2E = 1.4426950408889634f;
    return fast_exp2_f32(x * kLog2E);
}

__device__ __forceinline__ float fast_log2_f32(float x) {
    float y;
    asm("lg2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_rsqrt_f32(float x) {
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    // One Newton-Raphson step (safe for x >= 1e-6f; eliminates approx rounding error).
    return y * fmaf(-0.5f * x, y * y, 1.5f);
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    constexpr float kNegLog2E = -1.4426950408889634f;
    return fast_rcp_f32(1.0f + fast_exp2_f32(x * kNegLog2E));
}

// Single-MUFU SM120 sigmoid / SiLU via hardware tanh.approx.f32 (exact on +-0/+-inf, NaN-preserving,
// max_abs <= 3.52e-6 — safe for BF16 outputs; NEVER use for FP32 state recurrence beta!).
__device__ __forceinline__ float fast_sigmoid_tanh_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float fast_silu_tanh_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f * x, t, 0.5f * x);
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

// Exact 24-bit (< 0.5 ULP) inline SiLU with ZERO CALL / ZERO FCHK on SM120:
// Cody-Waite range reduction + degree-6 exp(r) + exact integer ex2 + 1-NR rcp.
// Matches IEEE acc / (1 + expf(-acc)) to 0 BF16 ULP on conv1d_decode!
__device__ __forceinline__ float exact_inline_silu_f32(float x) {
    const float u = -x;
    const float n = rintf(u * 1.4426950408889634f);
    float r = fmaf(n, -0.693147182464599609375f, u);
    r = fmaf(n, 1.90465429995776804525e-09f, r);
    float p = fmaf(r, 1.0f / 5040.0f, 1.0f / 720.0f);
    p = fmaf(r, p, 1.0f / 120.0f);
    p = fmaf(r, p, 1.0f / 24.0f);
    p = fmaf(r, p, 1.0f / 6.0f);
    p = fmaf(r, p, 0.5f);
    p = fmaf(r, p, 1.0f);
    p = fmaf(r, p, 1.0f);
    const float d = 1.0f + p * fast_exp2_f32(n);
    float inv = fast_rcp_f32(d);
    inv = inv * fmaf(-d, inv, 2.0f);
    const float q = x * inv;
    return (u > 80.0f) ? 0.0f : fmaf(fmaf(-q, d, x), inv, q);
}

__device__ __forceinline__ void fast_compute_g_beta(
    float a,
    float b,
    float a_log,
    float dt_bias,
    float& g_out,
    float& beta_out) {
    constexpr float kLn2 = 0.6931471805599453f;
    const float x = a + dt_bias;
    float sp;
    if (x > kGdnSoftplusThreshold) {
        sp = x;
    } else if (x < -10.0f) {
        const float e = fast_exp_f32(x);
        sp = e * fmaf(-0.5f, e, 1.0f);
    } else {
        sp = fast_log2_f32(1.0f + fast_exp_f32(x)) * kLn2;
    }
    g_out = fast_exp_f32(-fast_exp_f32(a_log) * sp);
    beta_out = fast_sigmoid_f32(b);
}

__device__ __forceinline__ std::uint8_t ld_global_ca_u8(const std::uint8_t* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.ca.u8 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return static_cast<std::uint8_t>(v);
}

__device__ __forceinline__ std::int32_t ld_global_ca_s32(const std::int32_t* ptr) {
    std::int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

// Formal SM120 PTX GPU-scope release-acquire atomic helper.
__device__ __forceinline__ std::int32_t atomic_add_acq_rel_gpu_s32(
    std::int32_t* ptr, std::int32_t val) {
    std::int32_t prev;
    asm volatile("atom.global.acq_rel.gpu.add.s32 %0, [%1], %2;\n"
                 : "=r"(prev) : "l"(ptr), "r"(val) : "memory");
    return prev;
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    const std::uint16_t a = __bfloat16_as_ushort(lo);
    const std::uint16_t b = __bfloat16_as_ushort(hi);
    return static_cast<std::uint32_t>(a) | (static_cast<std::uint32_t>(b) << 16);
}

// Single-instruction SM120 F2FP.BF16 round-to-nearest-even pack of 2 FP32 -> BF16x2.
__device__ __forceinline__ std::uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
    std::uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

// Exact 24-bit IEEE FP32 -> 3x BF16x2 decomposition (0 mantissa bits lost for all
// normal IEEE FP32 values: x == float(hi) + float(mid) + float(lo) identically).
// Used with BF16->FP32 Tensor Cores (ZERO TF32) for bit-accurate FP32 matrix products.
__device__ __forceinline__ void split_f32x2_to_3bf16x2(
    float x0, float x1,
    std::uint32_t& hi, std::uint32_t& mid, std::uint32_t& lo) {
    hi = pack_f32x2_to_bf16x2(x0, x1);
    const float2 hf = bf16x2_to_f2_fast(hi);
    const float r10 = x0 - hf.x;
    const float r11 = x1 - hf.y;
    mid = pack_f32x2_to_bf16x2(r10, r11);
    const float2 mf = bf16x2_to_f2_fast(mid);
    lo = pack_f32x2_to_bf16x2(r10 - mf.x, r11 - mf.y);
}

// 16-bit FP32 -> 2x BF16x2 decomposition for BF16-output Step 1 TC3 (hi*hi + hi*lo + lo*hi,
// ZERO TF32; NEVER used for FP32 recurrent state!).
__device__ __forceinline__ void split_f32x2_to_2bf16x2(
    float x0, float x1,
    std::uint32_t& hi, std::uint32_t& lo) {
    hi = pack_f32x2_to_bf16x2(x0, x1);
    const float2 hf = bf16x2_to_f2_fast(hi);
    lo = pack_f32x2_to_bf16x2(x0 - hf.x, x1 - hf.y);
}

// Single-instruction SM120 HMUL2.BF16 (bit-exact to dev_bf16_round(a * b)).
__device__ __forceinline__ std::uint32_t bf16x2_mul_u32(std::uint32_t a, std::uint32_t b) {
    std::uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

// SM120 Tensor Core MMA: D[16x8] = A[16x16] @ B[16x8] + C[16x8]
// A row-major BF16, B col-major BF16 (= row-major [8x16]), C/D FP32.
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Compute 64x64 A_rows @ K_smem^T into smem_out[64][64] FP32 using SM120 Tensor Cores.
// Requires blockDim.x == 256 (8 warps).
//   a_stride: row stride of A_rows (e.g., 128/136 for smem_K, kGdnQDim=2048 for global Q).
//   is_kk_matrix: when true, writes beta[i] * exp2(log_g[i]-log_g[j]) * dot for i>j,
//                 1.0 on diagonal, 0.0 on upper triangle.
//   when false, writes exp2(log_g[i]-log_g[j]) * dot for i>=j, 0.0 on upper triangle.
template <int KStride, bool UseU32A, bool IsGlobalA>
__device__ __forceinline__ void mma_64x64_qk_or_kk_impl(
    const __nv_bfloat16* a_rows,
    std::int64_t a_stride,
    const __nv_bfloat16 smem_K[kGdnChunkSize][KStride],
    const float smem_log_g[kGdnChunkSize],
    const float smem_beta[kGdnChunkSize],
    float smem_out[kGdnChunkSize][kGdnChunkSize],
    int c_len,
    bool is_kk_matrix) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;      // 0..7
    const int tid_in_grp = lane_id & 3;     // 0..3

    // 8 warps tile 4x2 of (16x32) = 64x64. Each warp runs 4 m16n8 tiles along N.
    const int m_base = (warp_id >> 1) * 16; // 0, 16, 32, 48
    const int n_group = (warp_id & 1) * 32; // 0, 32

    const int row_a0 = m_base + group_id;
    const int row_a1 = m_base + group_id + 8;

    // Fast path: warp-level skip when all 4 sub-tiles are strictly upper triangular
    // or out of bounds.
    if (n_group >= m_base + 16 || m_base >= c_len || n_group >= c_len) {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c0 = n_group + sub * 8 + tid_in_grp * 2;
            smem_out[row_a0][c0 + 0] = 0.0f;
            smem_out[row_a0][c0 + 1] = 0.0f;
            smem_out[row_a1][c0 + 0] = 0.0f;
            smem_out[row_a1][c0 + 1] = 0.0f;
        }
        return;
    }

    // Swapped loop order: iterate kk once and reuse a0..a3 across all 4 sub-tiles
    // (eliminates 4x redundant global Q loads!).
    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
    const __nv_bfloat16* pa0 = a_rows + static_cast<std::int64_t>(row_a0) * a_stride;
    const __nv_bfloat16* pa1 = a_rows + static_cast<std::int64_t>(row_a1) * a_stride;
    const bool a0_valid = (row_a0 < c_len);
    const bool a1_valid = (row_a1 < c_len);

    if constexpr (UseU32A) {
        const std::uint32_t* pa0_u32 = reinterpret_cast<const std::uint32_t*>(pa0);
        const std::uint32_t* pa1_u32 = reinterpret_cast<const std::uint32_t*>(pa1);
        #pragma unroll
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k0 = kk + tid_in_grp * 2;
            const int k1 = k0 + 8;
            const int k0_u = k0 >> 1;
            const int k1_u = k1 >> 1;
            std::uint32_t a0, a1, a2, a3;
            if constexpr (IsGlobalA) {
                a0 = a0_valid ? ld_global_en_u32(&pa0_u32[k0_u]) : 0u;
                a1 = a1_valid ? ld_global_en_u32(&pa1_u32[k0_u]) : 0u;
                a2 = a0_valid ? ld_global_en_u32(&pa0_u32[k1_u]) : 0u;
                a3 = a1_valid ? ld_global_en_u32(&pa1_u32[k1_u]) : 0u;
            } else {
                a0 = a0_valid ? pa0_u32[k0_u] : 0u;
                a1 = a1_valid ? pa1_u32[k0_u] : 0u;
                a2 = a0_valid ? pa0_u32[k1_u] : 0u;
                a3 = a1_valid ? pa1_u32[k1_u] : 0u;
            }

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < m_base + 16 && n_base < c_len) {
                    const int row_b = n_base + group_id;
                    const std::uint32_t* pb_u32 =
                        reinterpret_cast<const std::uint32_t*>(&smem_K[row_b][0]);
                    const bool b_valid = (row_b < c_len);
                    const std::uint32_t b0 = b_valid ? pb_u32[k0_u] : 0u;
                    const std::uint32_t b1 = b_valid ? pb_u32[k1_u] : 0u;
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k0 = kk + tid_in_grp * 2;
            const int k1 = k0 + 8;
            const int k0_u = k0 >> 1;
            const int k1_u = k1 >> 1;
            const std::uint32_t a0 = a0_valid
                ? (IsGlobalA ? pack_bf16x2(ld_global_ca_bf16(&pa0[k0]), ld_global_ca_bf16(&pa0[k0 + 1]))
                             : pack_bf16x2(pa0[k0], pa0[k0 + 1]))
                : 0u;
            const std::uint32_t a1 = a1_valid
                ? (IsGlobalA ? pack_bf16x2(ld_global_ca_bf16(&pa1[k0]), ld_global_ca_bf16(&pa1[k0 + 1]))
                             : pack_bf16x2(pa1[k0], pa1[k0 + 1]))
                : 0u;
            const std::uint32_t a2 = a0_valid
                ? (IsGlobalA ? pack_bf16x2(ld_global_ca_bf16(&pa0[k1]), ld_global_ca_bf16(&pa0[k1 + 1]))
                             : pack_bf16x2(pa0[k1], pa0[k1 + 1]))
                : 0u;
            const std::uint32_t a3 = a1_valid
                ? (IsGlobalA ? pack_bf16x2(ld_global_ca_bf16(&pa1[k1]), ld_global_ca_bf16(&pa1[k1 + 1]))
                             : pack_bf16x2(pa1[k1], pa1[k1 + 1]))
                : 0u;

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < m_base + 16 && n_base < c_len) {
                    const int row_b = n_base + group_id;
                    const std::uint32_t* pb_u32 =
                        reinterpret_cast<const std::uint32_t*>(&smem_K[row_b][0]);
                    const bool b_valid = (row_b < c_len);
                    const std::uint32_t b0 = b_valid ? pb_u32[k0_u] : 0u;
                    const std::uint32_t b1 = b_valid ? pb_u32[k1_u] : 0u;
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    }

    auto store_elem = [&](int r, int c, float raw) {
        if (r >= c_len || c >= c_len) {
            smem_out[r][c] = 0.0f;
        } else if (is_kk_matrix) {
            if (r == c) smem_out[r][c] = 1.0f;
            else if (r > c) smem_out[r][c] = smem_beta[r] * exp2f(smem_log_g[r] - smem_log_g[c]) * raw;
            else smem_out[r][c] = 0.0f;
        } else {
            if (r >= c) smem_out[r][c] = exp2f(smem_log_g[r] - smem_log_g[c]) * raw;
            else smem_out[r][c] = 0.0f;
        }
    };

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int n_base = n_group + sub * 8;
        const int c0 = n_base + tid_in_grp * 2;
        const int c1 = c0 + 1;
        if (n_base >= m_base + 16 || n_base >= c_len) {
            smem_out[row_a0][c0] = 0.0f;
            smem_out[row_a0][c1] = 0.0f;
            smem_out[row_a1][c0] = 0.0f;
            smem_out[row_a1][c1] = 0.0f;
        } else {
            store_elem(row_a0, c0, d0[sub]);
            store_elem(row_a0, c1, d1[sub]);
            store_elem(row_a1, c0, d2[sub]);
            store_elem(row_a1, c1, d3[sub]);
        }
    }
}

__device__ __forceinline__ void mma_64x64_qk_or_kk(
    const __nv_bfloat16* a_rows,
    std::int64_t a_stride,
    const __nv_bfloat16 smem_K[kGdnChunkSize][kGdnHeadDim],
    const float smem_log_g[kGdnChunkSize],
    const float smem_beta[kGdnChunkSize],
    float smem_out[kGdnChunkSize][kGdnChunkSize],
    int c_len,
    bool is_kk_matrix) {
    if ((reinterpret_cast<std::uintptr_t>(a_rows) & 3u) == 0u && ((a_stride & 1) == 0)) {
        mma_64x64_qk_or_kk_impl<kGdnHeadDim, true, false>(
            a_rows, a_stride, smem_K, smem_log_g, smem_beta, smem_out, c_len, is_kk_matrix);
    } else {
        mma_64x64_qk_or_kk_impl<kGdnHeadDim, false, false>(
            a_rows, a_stride, smem_K, smem_log_g, smem_beta, smem_out, c_len, is_kk_matrix);
    }
}

// Packed 64x72 AQ Tensor Core MMA for gdn_cp_chunk_local_kernel reading
// XOR-swizzled smem_K[64][128] (c8_swz = c8 ^ (r & 7)) via zero-bank-conflict ldmatrix:
// - IsKKMatrix == true: writes lower-triangular A into smem_AQ[r][0..63] (0 on upper triangle)
// - IsKKMatrix == false: writes flipped lower-triangular QK[r][c] into
//   smem_AQ[63 - r][((67 - r) & ~3) + c], preserving A_inv in the lower triangle!
template <int AQStride, bool UseU32A, bool IsGlobalA, bool IsKKMatrix>
__device__ __forceinline__ void mma_64x64_packed_aq_swz_impl(
    const __nv_bfloat16* a_rows,
    std::int64_t a_stride,
    const __nv_bfloat16 smem_K[kGdnChunkSize][kGdnHeadDim],
    const float smem_log_g[kGdnChunkSize],
    const float smem_beta[kGdnChunkSize],
    float smem_AQ[kGdnChunkSize][AQStride],
    int c_len) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int m_base = (warp_id >> 1) * 16;
    const int n_group = (warp_id & 1) * 32;
    const int row_a0 = m_base + group_id;
    const int row_a1 = m_base + group_id + 8;

    auto swz_k = [](int r, int c8) -> int { return c8 ^ (r & 7); };
    auto write_qk_zero = [&](int r, int c) {
        if (c < ((r + 4) & ~3)) {
            smem_AQ[63 - r][((67 - r) & ~3) + c] = 0.0f;
        }
    };

    if (n_group >= m_base + 16 || m_base >= c_len || n_group >= c_len) {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c0 = n_group + sub * 8 + tid_in_grp * 2;
            if constexpr (IsKKMatrix) {
                smem_AQ[row_a0][c0 + 0] = 0.0f;
                smem_AQ[row_a0][c0 + 1] = 0.0f;
                smem_AQ[row_a1][c0 + 0] = 0.0f;
                smem_AQ[row_a1][c0 + 1] = 0.0f;
            } else {
                write_qk_zero(row_a0, c0);
                write_qk_zero(row_a0, c0 + 1);
                write_qk_zero(row_a1, c0);
                write_qk_zero(row_a1, c0 + 1);
            }
        }
        return;
    }

    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
    const __nv_bfloat16* pa0 = a_rows + static_cast<std::int64_t>(row_a0) * a_stride;
    const __nv_bfloat16* pa1 = a_rows + static_cast<std::int64_t>(row_a1) * a_stride;
    const bool a0_valid = (row_a0 < c_len);
    const bool a1_valid = (row_a1 < c_len);
    const int ld_a_row = m_base + (lane_id & 15);
    const int ld_a_c8_off = lane_id >> 4;
    const int ld_b_off = lane_id & 7;
    const int ld_b_c8_off = (lane_id >> 3) & 1;

    if constexpr (!IsGlobalA) {
        const auto (*smem_A)[kGdnHeadDim] =
            (a_rows != nullptr)
                ? reinterpret_cast<const __nv_bfloat16 (*)[kGdnHeadDim]>(a_rows)
                : smem_K;
        #pragma unroll
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k8 = kk >> 3;
            std::uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4(a0, a1, a2, a3,
                             &smem_A[ld_a_row][swz_k(ld_a_row, k8 + ld_a_c8_off) * 8]);
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < m_base + 16 && n_base < c_len) {
                    const int b_row = n_base + ld_b_off;
                    std::uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1,
                                     &smem_K[b_row][swz_k(b_row, k8 + ld_b_c8_off) * 8]);
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    } else if constexpr (UseU32A) {
        const std::uint32_t* pa0_u32 = reinterpret_cast<const std::uint32_t*>(pa0);
        const std::uint32_t* pa1_u32 = reinterpret_cast<const std::uint32_t*>(pa1);
        #pragma unroll
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k8 = kk >> 3;
            const int k0_u = (kk + tid_in_grp * 2) >> 1;
            const int k1_u = k0_u + 4;
            const std::uint32_t a0 = a0_valid ? ld_global_en_u32(&pa0_u32[k0_u]) : 0u;
            const std::uint32_t a1 = a1_valid ? ld_global_en_u32(&pa1_u32[k0_u]) : 0u;
            const std::uint32_t a2 = a0_valid ? ld_global_en_u32(&pa0_u32[k1_u]) : 0u;
            const std::uint32_t a3 = a1_valid ? ld_global_en_u32(&pa1_u32[k1_u]) : 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < m_base + 16 && n_base < c_len) {
                    const int b_row = n_base + ld_b_off;
                    std::uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1,
                                     &smem_K[b_row][swz_k(b_row, k8 + ld_b_c8_off) * 8]);
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k8 = kk >> 3;
            const int k0 = kk + tid_in_grp * 2;
            const int k1 = k0 + 8;
            const std::uint32_t a0 = a0_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa0[k0]), ld_global_ca_bf16(&pa0[k0 + 1])) : 0u;
            const std::uint32_t a1 = a1_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa1[k0]), ld_global_ca_bf16(&pa1[k0 + 1])) : 0u;
            const std::uint32_t a2 = a0_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa0[k1]), ld_global_ca_bf16(&pa0[k1 + 1])) : 0u;
            const std::uint32_t a3 = a1_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa1[k1]), ld_global_ca_bf16(&pa1[k1 + 1])) : 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < m_base + 16 && n_base < c_len) {
                    const int b_row = n_base + ld_b_off;
                    std::uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1,
                                     &smem_K[b_row][swz_k(b_row, k8 + ld_b_c8_off) * 8]);
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    }

    auto store_elem = [&](int r, int c, float raw) {
        if constexpr (IsKKMatrix) {
            float v = 0.0f;
            if (r < c_len && c < c_len) {
                if (r == c) v = 1.0f;
                else if (r > c) v = smem_beta[r] * exp2f(smem_log_g[r] - smem_log_g[c]) * raw;
            }
            smem_AQ[r][c] = v;
        } else if (c < ((r + 4) & ~3)) {
            std::uint32_t packed = 0u;
            if (r < c_len && c < c_len && c <= r) {
                const float v = exp2f(smem_log_g[r] - smem_log_g[c]) * raw;
                const __nv_bfloat16 hi = __float2bfloat16_rn(v);
                const __nv_bfloat16 lo = __float2bfloat16_rn(v - __bfloat162float(hi));
                packed = pack_bf16x2(hi, lo);
            }
            smem_AQ[63 - r][((67 - r) & ~3) + c] = __uint_as_float(packed);
        }
    };

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int n_base = n_group + sub * 8;
        const int c0 = n_base + tid_in_grp * 2;
        if (n_base >= m_base + 16 || n_base >= c_len) {
            if constexpr (IsKKMatrix) {
                smem_AQ[row_a0][c0] = 0.0f;
                smem_AQ[row_a0][c0 + 1] = 0.0f;
                smem_AQ[row_a1][c0] = 0.0f;
                smem_AQ[row_a1][c0 + 1] = 0.0f;
            } else {
                write_qk_zero(row_a0, c0);
                write_qk_zero(row_a0, c0 + 1);
                write_qk_zero(row_a1, c0);
                write_qk_zero(row_a1, c0 + 1);
            }
        } else {
            store_elem(row_a0, c0, d0[sub]);
            store_elem(row_a0, c0 + 1, d1[sub]);
            store_elem(row_a1, c0, d2[sub]);
            store_elem(row_a1, c0 + 1, d3[sub]);
        }
    }
}

// 512-thread (16-warp) packed 64x72 AQ Tensor Core MMA on XOR-swizzled smem_K[64][128]:
// 16 warps = 4 M-tiles x 4 N-groups, at most 2 sub-tiles per warp.
template <int AQStride, bool UseU32A, bool IsGlobalA, bool IsKKMatrix>
__device__ __forceinline__ void mma_64x64_packed_aq_swz_512_impl(
    const __nv_bfloat16* a_rows,
    std::int64_t a_stride,
    const __nv_bfloat16 smem_K[kGdnChunkSize][kGdnHeadDim],
    const float smem_log_g[kGdnChunkSize],
    const float smem_beta[kGdnChunkSize],
    float smem_AQ[kGdnChunkSize][AQStride],
    int c_len) {
    const int warp_id = threadIdx.x >> 5;   // 0..15
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int m_base = (warp_id >> 2) * 16; // 0, 16, 32, 48
    const int n_group = (warp_id & 3) * 16; // 0, 16, 32, 48
    const int row_a0 = m_base + group_id;
    const int row_a1 = m_base + group_id + 8;

    auto swz_k = [](int r, int c8) -> int { return c8 ^ (r & 7); };
    auto write_qk_zero = [&](int r, int c) {
        if (c < ((r + 4) & ~3)) {
            smem_AQ[63 - r][((67 - r) & ~3) + c] = 0.0f;
        }
    };

    if (n_group >= m_base + 16 || m_base >= c_len || n_group >= c_len) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c0 = n_group + sub * 8 + tid_in_grp * 2;
            if constexpr (IsKKMatrix) {
                smem_AQ[row_a0][c0 + 0] = 0.0f;
                smem_AQ[row_a0][c0 + 1] = 0.0f;
                smem_AQ[row_a1][c0 + 0] = 0.0f;
                smem_AQ[row_a1][c0 + 1] = 0.0f;
            } else {
                write_qk_zero(row_a0, c0);
                write_qk_zero(row_a0, c0 + 1);
                write_qk_zero(row_a1, c0);
                write_qk_zero(row_a1, c0 + 1);
            }
        }
        return;
    }

    float d0[2] = {}, d1[2] = {}, d2[2] = {}, d3[2] = {};
    const __nv_bfloat16* pa0 = a_rows + static_cast<std::int64_t>(row_a0) * a_stride;
    const __nv_bfloat16* pa1 = a_rows + static_cast<std::int64_t>(row_a1) * a_stride;
    const bool a0_valid = (row_a0 < c_len);
    const bool a1_valid = (row_a1 < c_len);
    const int ld_a_row = m_base + (lane_id & 15);
    const int ld_a_c8_off = lane_id >> 4;
    const int ld_b_off = lane_id & 7;
    const int ld_b_c8_off = (lane_id >> 3) & 1;

    if constexpr (!IsGlobalA) {
        const auto (*smem_A)[kGdnHeadDim] =
            (a_rows != nullptr)
                ? reinterpret_cast<const __nv_bfloat16 (*)[kGdnHeadDim]>(a_rows)
                : smem_K;
        #pragma unroll
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k8 = kk >> 3;
            std::uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4(a0, a1, a2, a3,
                             &smem_A[ld_a_row][swz_k(ld_a_row, k8 + ld_a_c8_off) * 8]);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < c_len) {
                    const int b_row = n_base + ld_b_off;
                    std::uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1,
                                     &smem_K[b_row][swz_k(b_row, k8 + ld_b_c8_off) * 8]);
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    } else if constexpr (UseU32A) {
        const std::uint32_t* pa0_u32 = reinterpret_cast<const std::uint32_t*>(pa0);
        const std::uint32_t* pa1_u32 = reinterpret_cast<const std::uint32_t*>(pa1);
        #pragma unroll
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k8 = kk >> 3;
            const int k0_u = (kk + tid_in_grp * 2) >> 1;
            const int k1_u = k0_u + 4;
            const std::uint32_t a0 = a0_valid ? ld_global_en_u32(&pa0_u32[k0_u]) : 0u;
            const std::uint32_t a1 = a1_valid ? ld_global_en_u32(&pa1_u32[k0_u]) : 0u;
            const std::uint32_t a2 = a0_valid ? ld_global_en_u32(&pa0_u32[k1_u]) : 0u;
            const std::uint32_t a3 = a1_valid ? ld_global_en_u32(&pa1_u32[k1_u]) : 0u;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < c_len) {
                    const int b_row = n_base + ld_b_off;
                    std::uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1,
                                     &smem_K[b_row][swz_k(b_row, k8 + ld_b_c8_off) * 8]);
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int kk = 0; kk < kGdnHeadDim; kk += 16) {
            const int k8 = kk >> 3;
            const int k0 = kk + tid_in_grp * 2;
            const int k1 = k0 + 8;
            const std::uint32_t a0 = a0_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa0[k0]), ld_global_ca_bf16(&pa0[k0 + 1])) : 0u;
            const std::uint32_t a1 = a1_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa1[k0]), ld_global_ca_bf16(&pa1[k0 + 1])) : 0u;
            const std::uint32_t a2 = a0_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa0[k1]), ld_global_ca_bf16(&pa0[k1 + 1])) : 0u;
            const std::uint32_t a3 = a1_valid
                ? pack_bf16x2(ld_global_ca_bf16(&pa1[k1]), ld_global_ca_bf16(&pa1[k1 + 1])) : 0u;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int n_base = n_group + sub * 8;
                if (n_base < c_len) {
                    const int b_row = n_base + ld_b_off;
                    std::uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1,
                                     &smem_K[b_row][swz_k(b_row, k8 + ld_b_c8_off) * 8]);
                    mma_m16n8k16_bf16_f32(
                        d0[sub], d1[sub], d2[sub], d3[sub],
                        a0, a1, a2, a3, b0, b1,
                        d0[sub], d1[sub], d2[sub], d3[sub]);
                }
            }
        }
    }

    auto store_elem = [&](int r, int c, float raw) {
        if constexpr (IsKKMatrix) {
            float v = 0.0f;
            if (r < c_len && c < c_len) {
                if (r == c) v = 1.0f;
                else if (r > c) v = smem_beta[r] * exp2f(smem_log_g[r] - smem_log_g[c]) * raw;
            }
            smem_AQ[r][c] = v;
        } else if (c < ((r + 4) & ~3)) {
            std::uint32_t packed = 0u;
            if (r < c_len && c < c_len && c <= r) {
                const float v = exp2f(smem_log_g[r] - smem_log_g[c]) * raw;
                const __nv_bfloat16 hi = __float2bfloat16_rn(v);
                const __nv_bfloat16 lo = __float2bfloat16_rn(v - __bfloat162float(hi));
                packed = pack_bf16x2(hi, lo);
            }
            smem_AQ[63 - r][((67 - r) & ~3) + c] = __uint_as_float(packed);
        }
    };

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int n_base = n_group + sub * 8;
        const int c0 = n_base + tid_in_grp * 2;
        if (n_base >= c_len) {
            if constexpr (IsKKMatrix) {
                smem_AQ[row_a0][c0] = 0.0f;
                smem_AQ[row_a0][c0 + 1] = 0.0f;
                smem_AQ[row_a1][c0] = 0.0f;
                smem_AQ[row_a1][c0 + 1] = 0.0f;
            } else {
                write_qk_zero(row_a0, c0);
                write_qk_zero(row_a0, c0 + 1);
                write_qk_zero(row_a1, c0);
                write_qk_zero(row_a1, c0 + 1);
            }
        } else {
            store_elem(row_a0, c0, d0[sub]);
            store_elem(row_a0, c0 + 1, d1[sub]);
            store_elem(row_a1, c0, d2[sub]);
            store_elem(row_a1, c0 + 1, d3[sub]);
        }
    }
}

__device__ __forceinline__ void log_scan_64(
    const float* __restrict__ g_in,
    std::int32_t tok_base,
    int h_v,
    int c_len,
    float smem_log_g[kGdnChunkSize],
    float smem_cp[kGdnChunkSize],
    float smem_gamma_end[kGdnChunkSize],
    const float* __restrict__ beta_in,
    float smem_beta[kGdnChunkSize]) {
    const int tid = threadIdx.x;
    if (tid < kGdnChunkSize) {
        const float g_val = (tid < c_len)
            ? ld_global_en_f32(&g_in[static_cast<std::int64_t>(tok_base + tid) * kGdnNumVHeads + h_v])
            : 1.0f;
        float lg = log2f(g_val + kGdnLog2Eps);
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float n = __shfl_up_sync(0xffffffffu, lg, offset);
            if ((tid & 31) >= offset) lg += n;
        }
        smem_log_g[tid] = lg;
        smem_beta[tid] = (tid < c_len)
            ? ld_global_en_f32(&beta_in[static_cast<std::int64_t>(tok_base + tid) * kGdnNumVHeads + h_v])
            : 0.0f;
    }
    __syncthreads();
    if (tid >= 32 && tid < c_len) {
        smem_log_g[tid] += smem_log_g[31];
    }
    __syncthreads();
    if (tid < kGdnChunkSize) {
        if (tid < c_len) {
            smem_cp[tid] = exp2f(smem_log_g[tid]);
            smem_gamma_end[tid] = exp2f(smem_log_g[c_len - 1] - smem_log_g[tid]);
        } else {
            smem_cp[tid] = 0.0f;
            smem_gamma_end[tid] = 0.0f;
        }
    }
}

template <int AStride>
__device__ __forceinline__ void invert_unit_lower_inplace_strided(
    float smem_A[kGdnChunkSize][AStride], int c_len) {
    const int tid = threadIdx.x;
    for (int i = 1; i < c_len; ++i) {
        float val = 0.0f;
        if (tid < i) {
            val = -smem_A[i][tid];
            for (int p = tid + 1; p < i; ++p) {
                val -= smem_A[i][p] * smem_A[p][tid];
            }
        }
        __syncthreads();
        if (tid < i) {
            smem_A[i][tid] = val;
        }
        __syncthreads();
    }
}

// Block-recursive 64x64 unit lower-triangular inverse (4x16 -> 2x32 -> 1x64).
// Cuts barriers from 126 __syncthreads() to 5 __syncthreads() and serial depth
// from 1,953 FMAs to 105 FMAs while keeping strict IEEE FP32 math and reusing
// idle smem_tile[64][32] as scratch (zero extra shared memory).
// Requires blockDim.x == 256 (8 warps) and full 64x64 unit lower-triangular A.
template <int AStride, int TileStride>
__device__ __forceinline__ void invert_unit_lower_64_fast_strided(
    float smem_A[kGdnChunkSize][AStride],
    float smem_tile[32][TileStride]) {
    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;    // 0..31

    // Step 1: 4-level parallel block-recursive inversion of the four 16x16 diagonal
    // blocks (2x2 -> 4x4 -> 8x8 -> 16x16) across all 8 warps!
    // Cuts serial depth from 120 dependent FMAs + 30 __syncwarp() to 29 FMAs + 4 barriers.
    {
        const int tid = threadIdx.x;
        // Level 1 (2x2, 32 blocks) + Level 2 (4x4, 16 blocks) in warp 0.
        if (tid < 32) {
            smem_A[2 * tid + 1][2 * tid] = -smem_A[2 * tid + 1][2 * tid];
        }
        __syncwarp();
        if (tid < 16) {
            const int s = tid * 4;
            const float a = smem_A[s + 1][s + 0];
            const float d = smem_A[s + 3][s + 2];
            const float b00 = smem_A[s + 2][s + 0];
            const float b01 = smem_A[s + 2][s + 1];
            const float b10 = smem_A[s + 3][s + 0];
            const float b11 = smem_A[s + 3][s + 1];
            const float t00 = fmaf(b01, a, b00);
            const float t10 = fmaf(b11, a, b10);
            smem_A[s + 2][s + 0] = -t00;
            smem_A[s + 2][s + 1] = -b01;
            smem_A[s + 3][s + 0] = -fmaf(d, t00, t10);
            smem_A[s + 3][s + 1] = -fmaf(d, b01, b11);
        }
        __syncthreads();

        // Level 3 (8x8, 8 blocks): 1 warp per 8x8 block (lanes 0..15 compute 4x4 off-diag).
        if (lane < 16) {
            const int s = warp_id * 8;
            const int r = lane >> 2; // 0..3
            const int c = lane & 3;  // 0..3
            const float4 av = *reinterpret_cast<const float4*>(&smem_A[s + 4 + r][s]);
            const float t = fmaf(av.w, smem_A[s + 3][s + c],
                            fmaf(av.z, smem_A[s + 2][s + c],
                            fmaf(av.y, smem_A[s + 1][s + c],
                                 av.x * smem_A[s + 0][s + c])));
            smem_tile[warp_id * 4 + r][c] = t;
            __syncwarp(0x0000ffffu);
            const float4 lv = *reinterpret_cast<const float4*>(&smem_A[s + 4 + r][s + 4]);
            const float o = fmaf(lv.w, smem_tile[warp_id * 4 + 3][c],
                            fmaf(lv.z, smem_tile[warp_id * 4 + 2][c],
                            fmaf(lv.y, smem_tile[warp_id * 4 + 1][c],
                                 lv.x * smem_tile[warp_id * 4 + 0][c])));
            smem_A[s + 4 + r][s + c] = -o;
        }
        __syncthreads();

        // Level 4 (16x16, 4 blocks): 2 warps (64 threads) per 16x16 block compute 8x8 off-diag.
        {
            const int blk = warp_id >> 1;                // 0..3
            const int s = blk * 16;                      // 0, 16, 32, 48
            const int r = (warp_id & 1) * 4 + (lane >> 3); // 0..7
            const int c = lane & 7;                      // 0..7
            const float4 a0 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 0]);
            const float4 a1 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 4]);
            float t = a0.x * smem_A[s + 0][s + c];
            t = fmaf(a0.y, smem_A[s + 1][s + c], t);
            t = fmaf(a0.z, smem_A[s + 2][s + c], t);
            t = fmaf(a0.w, smem_A[s + 3][s + c], t);
            t = fmaf(a1.x, smem_A[s + 4][s + c], t);
            t = fmaf(a1.y, smem_A[s + 5][s + c], t);
            t = fmaf(a1.z, smem_A[s + 6][s + c], t);
            t = fmaf(a1.w, smem_A[s + 7][s + c], t);
            smem_tile[blk * 8 + r][c] = t;
            __syncthreads();
            const float4 l0 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 8]);
            const float4 l1 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 12]);
            float o = l0.x * smem_tile[blk * 8 + 0][c];
            o = fmaf(l0.y, smem_tile[blk * 8 + 1][c], o);
            o = fmaf(l0.z, smem_tile[blk * 8 + 2][c], o);
            o = fmaf(l0.w, smem_tile[blk * 8 + 3][c], o);
            o = fmaf(l1.x, smem_tile[blk * 8 + 4][c], o);
            o = fmaf(l1.y, smem_tile[blk * 8 + 5][c], o);
            o = fmaf(l1.z, smem_tile[blk * 8 + 6][c], o);
            o = fmaf(l1.w, smem_tile[blk * 8 + 7][c], o);
            smem_A[s + 8 + r][s + c] = -o;
        }
        __syncthreads();
    }

    // Steps 2-3: warps 0..3 compute 32x32 block 0 off-diagonal (A10 <- -A11^-1 @ A10 @ A00^-1);
    //            warps 4..7 compute 32x32 block 1 off-diagonal (A32 <- -A33^-1 @ A32 @ A22^-1).
    {
        const int blk = warp_id >> 2;          // 0 or 1
        const int sub_w = warp_id & 3;         // 0..3
        const int s = blk * 32;                // 0 or 32
        const int lane_lo = lane & 15;         // 0..15 (col)
        const int lane_hi = lane >> 4;         // 0 or 1 (row pair)
        const int r0 = sub_w * 4 + lane_hi * 2;
        const int r1 = r0 + 1;
        const int t_off = blk * 16;            // smem_tile[0..15] vs [16..31]

        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int k4 = 0; k4 < 16; k4 += 4) {
            const float4 a0v = *reinterpret_cast<const float4*>(&smem_A[s + 16 + r0][s + k4]);
            const float4 a1v = *reinterpret_cast<const float4*>(&smem_A[s + 16 + r1][s + k4]);
            const float b0 = smem_A[s + k4 + 0][s + lane_lo];
            const float b1 = smem_A[s + k4 + 1][s + lane_lo];
            const float b2 = smem_A[s + k4 + 2][s + lane_lo];
            const float b3 = smem_A[s + k4 + 3][s + lane_lo];
            t0 = fmaf(a0v.x, b0, t0); t1 = fmaf(a1v.x, b0, t1);
            t0 = fmaf(a0v.y, b1, t0); t1 = fmaf(a1v.y, b1, t1);
            t0 = fmaf(a0v.z, b2, t0); t1 = fmaf(a1v.z, b2, t1);
            t0 = fmaf(a0v.w, b3, t0); t1 = fmaf(a1v.w, b3, t1);
        }
        smem_tile[t_off + r0][lane_lo] = t0;
        smem_tile[t_off + r1][lane_lo] = t1;
        __syncthreads();

        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k4 = 0; k4 < 16; k4 += 4) {
            const float4 a0v = *reinterpret_cast<const float4*>(&smem_A[s + 16 + r0][s + 16 + k4]);
            const float4 a1v = *reinterpret_cast<const float4*>(&smem_A[s + 16 + r1][s + 16 + k4]);
            const float b0 = smem_tile[t_off + k4 + 0][lane_lo];
            const float b1 = smem_tile[t_off + k4 + 1][lane_lo];
            const float b2 = smem_tile[t_off + k4 + 2][lane_lo];
            const float b3 = smem_tile[t_off + k4 + 3][lane_lo];
            o0 = fmaf(a0v.x, b0, o0); o1 = fmaf(a1v.x, b0, o1);
            o0 = fmaf(a0v.y, b1, o0); o1 = fmaf(a1v.y, b1, o1);
            o0 = fmaf(a0v.z, b2, o0); o1 = fmaf(a1v.z, b2, o1);
            o0 = fmaf(a0v.w, b3, o0); o1 = fmaf(a1v.w, b3, o1);
        }
        smem_A[s + 16 + r0][s + lane_lo] = -o0;
        smem_A[s + 16 + r1][s + lane_lo] = -o1;
        __syncthreads();
    }

    // Steps 4-5: all 8 warps compute 64x64 off-diagonal (A[32..63][0..31] <- -A11^-1 @ A10 @ A00^-1)
    //            using 16B-aligned broadcast LDS.128 (4x fewer broadcast shared-memory loads).
    {
        const int r_base = warp_id * 4;
        float t[4] = {};
        #pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const float4 a0v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 0][k4]);
            const float4 a1v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 1][k4]);
            const float4 a2v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 2][k4]);
            const float4 a3v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 3][k4]);
            const float b0 = smem_A[k4 + 0][lane];
            const float b1 = smem_A[k4 + 1][lane];
            const float b2 = smem_A[k4 + 2][lane];
            const float b3 = smem_A[k4 + 3][lane];
            t[0] = fmaf(a0v.x, b0, t[0]); t[1] = fmaf(a1v.x, b0, t[1]);
            t[2] = fmaf(a2v.x, b0, t[2]); t[3] = fmaf(a3v.x, b0, t[3]);
            t[0] = fmaf(a0v.y, b1, t[0]); t[1] = fmaf(a1v.y, b1, t[1]);
            t[2] = fmaf(a2v.y, b1, t[2]); t[3] = fmaf(a3v.y, b1, t[3]);
            t[0] = fmaf(a0v.z, b2, t[0]); t[1] = fmaf(a1v.z, b2, t[1]);
            t[2] = fmaf(a2v.z, b2, t[2]); t[3] = fmaf(a3v.z, b2, t[3]);
            t[0] = fmaf(a0v.w, b3, t[0]); t[1] = fmaf(a1v.w, b3, t[1]);
            t[2] = fmaf(a2v.w, b3, t[2]); t[3] = fmaf(a3v.w, b3, t[3]);
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            smem_tile[r_base + rr][lane] = t[rr];
        }
        __syncthreads();

        float o[4] = {};
        #pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const float4 a0v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 0][32 + k4]);
            const float4 a1v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 1][32 + k4]);
            const float4 a2v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 2][32 + k4]);
            const float4 a3v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 3][32 + k4]);
            const float b0 = smem_tile[k4 + 0][lane];
            const float b1 = smem_tile[k4 + 1][lane];
            const float b2 = smem_tile[k4 + 2][lane];
            const float b3 = smem_tile[k4 + 3][lane];
            o[0] = fmaf(a0v.x, b0, o[0]); o[1] = fmaf(a1v.x, b0, o[1]);
            o[2] = fmaf(a2v.x, b0, o[2]); o[3] = fmaf(a3v.x, b0, o[3]);
            o[0] = fmaf(a0v.y, b1, o[0]); o[1] = fmaf(a1v.y, b1, o[1]);
            o[2] = fmaf(a2v.y, b1, o[2]); o[3] = fmaf(a3v.y, b1, o[3]);
            o[0] = fmaf(a0v.z, b2, o[0]); o[1] = fmaf(a1v.z, b2, o[1]);
            o[2] = fmaf(a2v.z, b2, o[2]); o[3] = fmaf(a3v.z, b2, o[3]);
            o[0] = fmaf(a0v.w, b3, o[0]); o[1] = fmaf(a1v.w, b3, o[1]);
            o[2] = fmaf(a2v.w, b3, o[2]); o[3] = fmaf(a3v.w, b3, o[3]);
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            smem_A[32 + r_base + rr][lane] = -o[rr];
        }
        __syncthreads();
    }
}

// 512-thread (16-warp) block-recursive 64x64 unit lower-triangular inverse.
template <int AStride, int TileStride>
__device__ __forceinline__ void invert_unit_lower_64_fast_512(
    float smem_A[kGdnChunkSize][AStride],
    float smem_tile[32][TileStride]) {
    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;    // 0..31

    // Step 1: 2x2 -> 4x4 -> 8x8 -> 16x16 diagonal blocks.
    {
        const int tid = threadIdx.x;
        if (tid < 32) {
            smem_A[2 * tid + 1][2 * tid] = -smem_A[2 * tid + 1][2 * tid];
        }
        __syncwarp();
        if (tid < 16) {
            const int s = tid * 4;
            const float a = smem_A[s + 1][s + 0];
            const float d = smem_A[s + 3][s + 2];
            const float b00 = smem_A[s + 2][s + 0];
            const float b01 = smem_A[s + 2][s + 1];
            const float b10 = smem_A[s + 3][s + 0];
            const float b11 = smem_A[s + 3][s + 1];
            const float t00 = fmaf(b01, a, b00);
            const float t10 = fmaf(b11, a, b10);
            smem_A[s + 2][s + 0] = -t00;
            smem_A[s + 2][s + 1] = -b01;
            smem_A[s + 3][s + 0] = -fmaf(d, t00, t10);
            smem_A[s + 3][s + 1] = -fmaf(d, b01, b11);
        }
        __syncthreads();

        if (warp_id < 8 && lane < 16) {
            const int s = warp_id * 8;
            const int r = lane >> 2;
            const int c = lane & 3;
            const float4 av = *reinterpret_cast<const float4*>(&smem_A[s + 4 + r][s]);
            const float t = fmaf(av.w, smem_A[s + 3][s + c],
                            fmaf(av.z, smem_A[s + 2][s + c],
                            fmaf(av.y, smem_A[s + 1][s + c],
                                 av.x * smem_A[s + 0][s + c])));
            smem_tile[warp_id * 4 + r][c] = t;
            __syncwarp(0x0000ffffu);
            const float4 lv = *reinterpret_cast<const float4*>(&smem_A[s + 4 + r][s + 4]);
            const float o = fmaf(lv.w, smem_tile[warp_id * 4 + 3][c],
                            fmaf(lv.z, smem_tile[warp_id * 4 + 2][c],
                            fmaf(lv.y, smem_tile[warp_id * 4 + 1][c],
                                 lv.x * smem_tile[warp_id * 4 + 0][c])));
            smem_A[s + 4 + r][s + c] = -o;
        }
        __syncthreads();

        if (warp_id < 8) {
            const int blk = warp_id >> 1;
            const int s = blk * 16;
            const int r = (warp_id & 1) * 4 + (lane >> 3);
            const int c = lane & 7;
            const float4 a0 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 0]);
            const float4 a1 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 4]);
            float t = a0.x * smem_A[s + 0][s + c];
            t = fmaf(a0.y, smem_A[s + 1][s + c], t);
            t = fmaf(a0.z, smem_A[s + 2][s + c], t);
            t = fmaf(a0.w, smem_A[s + 3][s + c], t);
            t = fmaf(a1.x, smem_A[s + 4][s + c], t);
            t = fmaf(a1.y, smem_A[s + 5][s + c], t);
            t = fmaf(a1.z, smem_A[s + 6][s + c], t);
            t = fmaf(a1.w, smem_A[s + 7][s + c], t);
            smem_tile[blk * 8 + r][c] = t;
        }
        __syncthreads();
        if (warp_id < 8) {
            const int blk = warp_id >> 1;
            const int s = blk * 16;
            const int r = (warp_id & 1) * 4 + (lane >> 3);
            const int c = lane & 7;
            const float4 l0 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 8]);
            const float4 l1 = *reinterpret_cast<const float4*>(&smem_A[s + 8 + r][s + 12]);
            float o = l0.x * smem_tile[blk * 8 + 0][c];
            o = fmaf(l0.y, smem_tile[blk * 8 + 1][c], o);
            o = fmaf(l0.z, smem_tile[blk * 8 + 2][c], o);
            o = fmaf(l0.w, smem_tile[blk * 8 + 3][c], o);
            o = fmaf(l1.x, smem_tile[blk * 8 + 4][c], o);
            o = fmaf(l1.y, smem_tile[blk * 8 + 5][c], o);
            o = fmaf(l1.z, smem_tile[blk * 8 + 6][c], o);
            o = fmaf(l1.w, smem_tile[blk * 8 + 7][c], o);
            smem_A[s + 8 + r][s + c] = -o;
        }
        __syncthreads();
    }

    // Steps 2-3: 16 warps (8 per 32x32 block -> 1 row/half-warp!).
    {
        const int blk = warp_id >> 3;  // 0 or 1
        const int sub_w = warp_id & 7; // 0..7
        const int s = blk * 32;
        const int lane_lo = lane & 15; // 0..15 (col)
        const int lane_hi = lane >> 4; // 0 or 1
        const int r = sub_w * 2 + lane_hi;
        const int t_off = blk * 16;

        float t0 = 0.0f;
        #pragma unroll
        for (int k4 = 0; k4 < 16; k4 += 4) {
            const float4 av = *reinterpret_cast<const float4*>(&smem_A[s + 16 + r][s + k4]);
            t0 = fmaf(av.x, smem_A[s + k4 + 0][s + lane_lo], t0);
            t0 = fmaf(av.y, smem_A[s + k4 + 1][s + lane_lo], t0);
            t0 = fmaf(av.z, smem_A[s + k4 + 2][s + lane_lo], t0);
            t0 = fmaf(av.w, smem_A[s + k4 + 3][s + lane_lo], t0);
        }
        smem_tile[t_off + r][lane_lo] = t0;
        __syncthreads();

        float o0 = 0.0f;
        #pragma unroll
        for (int k4 = 0; k4 < 16; k4 += 4) {
            const float4 av = *reinterpret_cast<const float4*>(&smem_A[s + 16 + r][s + 16 + k4]);
            o0 = fmaf(av.x, smem_tile[t_off + k4 + 0][lane_lo], o0);
            o0 = fmaf(av.y, smem_tile[t_off + k4 + 1][lane_lo], o0);
            o0 = fmaf(av.z, smem_tile[t_off + k4 + 2][lane_lo], o0);
            o0 = fmaf(av.w, smem_tile[t_off + k4 + 3][lane_lo], o0);
        }
        smem_A[s + 16 + r][s + lane_lo] = -o0;
        __syncthreads();
    }

    // Steps 4-5 use all 16 warps, 2 rows per warp.
    {
        const int r_base = warp_id * 2;
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const float4 a0v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 0][k4]);
            const float4 a1v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 1][k4]);
            const float b0 = smem_A[k4 + 0][lane];
            const float b1 = smem_A[k4 + 1][lane];
            const float b2 = smem_A[k4 + 2][lane];
            const float b3 = smem_A[k4 + 3][lane];
            t0 = fmaf(a0v.x, b0, t0); t1 = fmaf(a1v.x, b0, t1);
            t0 = fmaf(a0v.y, b1, t0); t1 = fmaf(a1v.y, b1, t1);
            t0 = fmaf(a0v.z, b2, t0); t1 = fmaf(a1v.z, b2, t1);
            t0 = fmaf(a0v.w, b3, t0); t1 = fmaf(a1v.w, b3, t1);
        }
        smem_tile[r_base + 0][lane] = t0;
        smem_tile[r_base + 1][lane] = t1;
        __syncthreads();

        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const float4 a0v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 0][32 + k4]);
            const float4 a1v = *reinterpret_cast<const float4*>(&smem_A[32 + r_base + 1][32 + k4]);
            const float b0 = smem_tile[k4 + 0][lane];
            const float b1 = smem_tile[k4 + 1][lane];
            const float b2 = smem_tile[k4 + 2][lane];
            const float b3 = smem_tile[k4 + 3][lane];
            o0 = fmaf(a0v.x, b0, o0); o1 = fmaf(a1v.x, b0, o1);
            o0 = fmaf(a0v.y, b1, o0); o1 = fmaf(a1v.y, b1, o1);
            o0 = fmaf(a0v.z, b2, o0); o1 = fmaf(a1v.z, b2, o1);
            o0 = fmaf(a0v.w, b3, o0); o1 = fmaf(a1v.w, b3, o1);
        }
        smem_A[32 + r_base + 0][lane] = -o0;
        smem_A[32 + r_base + 1][lane] = -o1;
        __syncthreads();
    }
}

__device__ __forceinline__ float load_conv_tap(
    std::int32_t p,
    std::int32_t start,
    std::int32_t slot,
    bool has_init,
    const __nv_bfloat16* __restrict__ conv_state,
    std::int64_t state_base,
    std::int64_t tap_stride,
    const __nv_bfloat16* __restrict__ qkv,
    std::int64_t qkv_stride,
    int c) {
    if (p >= start) {
        return __bfloat162float(ld_global_ca_bf16(&qkv[static_cast<std::int64_t>(p) * qkv_stride + c]));
    }
    if (slot >= 0 && has_init) {
        const std::int64_t tap = static_cast<std::int64_t>(p - (start - kGdnConvHist));
        return __bfloat162float(ld_global_ca_bf16(&conv_state[state_base + tap * tap_stride]));
    }
    return 0.0f;
}

__device__ __forceinline__ void unpack_u4_to_f8(uint4 u, float dst[8]) {
    const float2 f0 = bf16x2_to_f2_fast(u.x);
    const float2 f1 = bf16x2_to_f2_fast(u.y);
    const float2 f2 = bf16x2_to_f2_fast(u.z);
    const float2 f3 = bf16x2_to_f2_fast(u.w);
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
}

// Load 8 channels of initial conv_state [3 taps] into packed BF16x2 uint4 (t0, t1, t2).
__device__ __forceinline__ void load_conv_state_8_packed(
    const __nv_bfloat16* __restrict__ conv_state,
    std::int32_t slot,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    int c_base,
    uint4& t0,
    uint4& t1,
    uint4& t2) {
    const std::int64_t slot_off = static_cast<std::int64_t>(slot) * slot_stride;
    const bool cs_base16 =
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 15u) == 0u) &&
        ((slot_stride & 7) == 0);
    if (cs_base16 && ch_stride == kGdnConvHist && tap_stride == 1) {
        const __nv_bfloat16* p = conv_state + slot_off + static_cast<std::int64_t>(c_base) * kGdnConvHist;
        const uint4 s0 = ld_global_ca_u4_nv(reinterpret_cast<const uint4*>(p + 0));
        const uint4 s1 = ld_global_ca_u4_nv(reinterpret_cast<const uint4*>(p + 8));
        const uint4 s2 = ld_global_ca_u4_nv(reinterpret_cast<const uint4*>(p + 16));
        const std::uint32_t su[12] = {
            s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w, s2.x, s2.y, s2.z, s2.w
        };
        std::uint32_t a[4], b[4], c[4];
        #pragma unroll
        for (int p_i = 0; p_i < 4; ++p_i) {
            const std::uint32_t u0 = su[3 * p_i + 0];
            const std::uint32_t u1 = su[3 * p_i + 1];
            const std::uint32_t u2 = su[3 * p_i + 2];
            a[p_i] = __byte_perm(u0, u1, 0x7610u);
            b[p_i] = __byte_perm(u0, u2, 0x5432u);
            c[p_i] = __byte_perm(u1, u2, 0x7610u);
        }
        t0 = make_uint4(a[0], a[1], a[2], a[3]);
        t1 = make_uint4(b[0], b[1], b[2], b[3]);
        t2 = make_uint4(c[0], c[1], c[2], c[3]);
    } else if (cs_base16 && ch_stride == 1 && ((tap_stride & 7) == 0)) {
        const __nv_bfloat16* p = conv_state + slot_off + c_base;
        t0 = ld_global_ca_u4_nv(reinterpret_cast<const uint4*>(p + 0 * tap_stride));
        t1 = ld_global_ca_u4_nv(reinterpret_cast<const uint4*>(p + 1 * tap_stride));
        t2 = ld_global_ca_u4_nv(reinterpret_cast<const uint4*>(p + 2 * tap_stride));
    } else {
        std::uint32_t a[4], b[4], c[4];
        #pragma unroll
        for (int p_i = 0; p_i < 4; ++p_i) {
            const std::int64_t sb0 = slot_off + static_cast<std::int64_t>(c_base + 2 * p_i) * ch_stride;
            const std::int64_t sb1 = sb0 + ch_stride;
            a[p_i] = pack_bf16x2(ld_global_ca_bf16_nv(&conv_state[sb0 + 0 * tap_stride]),
                                 ld_global_ca_bf16_nv(&conv_state[sb1 + 0 * tap_stride]));
            b[p_i] = pack_bf16x2(ld_global_ca_bf16_nv(&conv_state[sb0 + 1 * tap_stride]),
                                 ld_global_ca_bf16_nv(&conv_state[sb1 + 1 * tap_stride]));
            c[p_i] = pack_bf16x2(ld_global_ca_bf16_nv(&conv_state[sb0 + 2 * tap_stride]),
                                 ld_global_ca_bf16_nv(&conv_state[sb1 + 2 * tap_stride]));
        }
        t0 = make_uint4(a[0], a[1], a[2], a[3]);
        t1 = make_uint4(b[0], b[1], b[2], b[3]);
        t2 = make_uint4(c[0], c[1], c[2], c[3]);
    }
}

} // namespace

// ============================================================================
// 1. gdn_conv1d_decode_kernel
//    BF16x2 vectorized decode conv1d + PRMT ring shift + HMUL2.BF16 bit-exact
//    Triton product rounding + CALL-free/FCHK-free exact inline SiLU + F2FP.BF16:
//    - Grid: (32, B), Block: 128 (4096 threads/batch = 128 warps/batch, 2 ch/thr).
//    - 每个线程束实现 100% 连续对齐的缓存行突发访存（128B qkv、384B conv_state、
//      512B 128 位只读缓存权重读取），不使用共享内存，无同步栅栏，零线程栈帧，零本地显存。
//    - Covers both default [slot, 8192, 3] and transposed [slot, 3, 8192] layouts
//      plus arbitrary unaligned/strided fallback (B=1..32 & M=4..6 verify mode).
// ============================================================================
__global__ __launch_bounds__(256) void gdn_conv1d_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ out_conv_qkv,
    int batch_size,
    std::int64_t qkv_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride) {
    const int b = blockIdx.y;
    const int c_base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (b >= batch_size || c_base >= kGdnConvDim) {
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t slot = ld_global_en_s32(&state_indices[b]);
    if (slot < 0) {
        gdn_pdl_trigger_launch();
        return;
    }

    const bool io_aligned4 =
        ((reinterpret_cast<std::uintptr_t>(qkv) & 3u) == 0u) &&
        ((qkv_stride & 1) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(out_conv_qkv) & 3u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_weight) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 3u) == 0u) &&
        ((slot_stride & 1) == 0);

    const __nv_bfloat16* qkv_ptr = qkv + static_cast<std::int64_t>(b) * qkv_stride + c_base;
    __nv_bfloat16* out_ptr = out_conv_qkv + static_cast<std::int64_t>(b) * kGdnConvDim + c_base;
    const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::int64_t>(c_base) * kGdnConvKernel;
    const std::int64_t slot_off = static_cast<std::int64_t>(slot) * slot_stride;

    if (io_aligned4 && ch_stride == kGdnConvHist && tap_stride == 1) {
        __nv_bfloat16* cs_ptr = conv_state + slot_off + static_cast<std::int64_t>(c_base) * kGdnConvHist;
        const std::uint32_t xp = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(qkv_ptr));
        const std::uint32_t u0 = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(cs_ptr + 0));
        const std::uint32_t u1 = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(cs_ptr + 2));
        const std::uint32_t u2 = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(cs_ptr + 4));
        const uint4 wv = ld_global_nc_u4(w_ptr);

        const std::uint32_t sn0 = __byte_perm(u0, u1, 0x5432u);   // (h1_e, h2_e)
        const std::uint32_t sn1 = __byte_perm(xp, u2, 0x5410u);   // (x_e,  h1_o)
        const std::uint32_t h2x_o = __byte_perm(u2, xp, 0x7632u); // (h2_o, x_o)
        const std::uint32_t h2x_e = __byte_perm(u1, xp, 0x5410u); // (h2_e, x_e)
        const std::uint32_t h01_o = __byte_perm(u1, u2, 0x5432u); // (h0_o, h1_o)

        const float2 pe01 = bf16x2_to_f2_fast(bf16x2_mul_u32(u0, wv.x));
        const float2 pe23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_e, wv.y));
        const float acc_e = ((pe01.x + pe01.y) + pe23.x) + pe23.y;

        const float2 po01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_o, wv.z));
        const float2 po23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_o, wv.w));
        const float acc_o = ((po01.x + po01.y) + po23.x) + po23.y;

        const std::uint32_t out_pack = pack_f32x2_to_bf16x2(exact_inline_silu_f32(acc_e),
                                                            exact_inline_silu_f32(acc_o));
        st_global_u32(out_ptr, out_pack);
        gdn_pdl_trigger_launch();
        st_global_u32(cs_ptr + 0, sn0);
        st_global_u32(cs_ptr + 2, sn1);
        st_global_u32(cs_ptr + 4, h2x_o);
        return;
    }

    if (io_aligned4 && ch_stride == 1 && ((tap_stride & 1) == 0)) {
        __nv_bfloat16* cs_ptr = conv_state + slot_off + c_base;
        const std::uint32_t xp = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(qkv_ptr));
        const std::uint32_t h0u = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(cs_ptr + 0 * tap_stride));
        const std::uint32_t h1u = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(cs_ptr + 1 * tap_stride));
        const std::uint32_t h2u = ld_global_en_u32(reinterpret_cast<const std::uint32_t*>(cs_ptr + 2 * tap_stride));
        const uint4 wv = ld_global_nc_u4(w_ptr);

        const std::uint32_t h01_e = __byte_perm(h0u, h1u, 0x5410u);
        const std::uint32_t h2x_e = __byte_perm(h2u, xp, 0x5410u);
        const std::uint32_t h01_o = __byte_perm(h0u, h1u, 0x7632u);
        const std::uint32_t h2x_o = __byte_perm(h2u, xp, 0x7632u);

        const float2 pe01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_e, wv.x));
        const float2 pe23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_e, wv.y));
        const float acc_e = ((pe01.x + pe01.y) + pe23.x) + pe23.y;

        const float2 po01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_o, wv.z));
        const float2 po23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_o, wv.w));
        const float acc_o = ((po01.x + po01.y) + po23.x) + po23.y;

        st_global_u32(out_ptr, pack_f32x2_to_bf16x2(exact_inline_silu_f32(acc_e),
                                                    exact_inline_silu_f32(acc_o)));
        gdn_pdl_trigger_launch();
        st_global_u32(cs_ptr + 0 * tap_stride, h1u);
        st_global_u32(cs_ptr + 1 * tap_stride, h2u);
        st_global_u32(cs_ptr + 2 * tap_stride, xp);
        return;
    }

    // Coherent scalar fallback for arbitrary alignment/strides.
    gdn_pdl_trigger_launch();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = c_base + i;
        const std::int64_t state_base = slot_off + static_cast<std::int64_t>(c) * ch_stride;
        const __nv_bfloat16 h0_bf = ld_global_ca_bf16_nv(&conv_state[state_base + 0 * tap_stride]);
        const __nv_bfloat16 h1_bf = ld_global_ca_bf16_nv(&conv_state[state_base + 1 * tap_stride]);
        const __nv_bfloat16 h2_bf = ld_global_ca_bf16_nv(&conv_state[state_base + 2 * tap_stride]);
        const __nv_bfloat16 x_bf = ld_global_ca_bf16_nv(&qkv_ptr[i]);

        const float h0 = __bfloat162float(h0_bf);
        const float h1 = __bfloat162float(h1_bf);
        const float h2 = __bfloat162float(h2_bf);
        const float x = __bfloat162float(x_bf);

        const std::int64_t w_base = static_cast<std::int64_t>(c) * kGdnConvKernel;
        const float w0 = __bfloat162float(conv_weight[w_base + 0]);
        const float w1 = __bfloat162float(conv_weight[w_base + 1]);
        const float w2 = __bfloat162float(conv_weight[w_base + 2]);
        const float w3 = __bfloat162float(conv_weight[w_base + 3]);

        const float acc = dev_bf16_round(h0 * w0) + dev_bf16_round(h1 * w1) +
                          dev_bf16_round(h2 * w2) + dev_bf16_round(x * w3);
        out_ptr[i] = __float2bfloat16_rn(exact_inline_silu_f32(acc));

        conv_state[state_base + 0 * tap_stride] = h1_bf;
        conv_state[state_base + 1 * tap_stride] = h2_bf;
        conv_state[state_base + 2 * tap_stride] = x_bf;
    }
}

// ============================================================================
// 1b. gdn_conv1d_verify_multistep_kernel
//     Fuses steps (1..kGdnMaxVerifySteps=8) of gdn_conv1d_decode + inline
//     conv_state snapshots (t = 0..steps-2 to snap_base + b * snap_stride + t)
//     into 1 kernel launch per GDN layer (210 launches -> 30 launches/cycle).
//     Reads conv_state[slot] and conv_weight ONCE into registers, shifts the
//     3-tap window in registers across t = 0..steps-1, writes step-major
//     out_conv_qkv[t, b], writes snapshots inline for t < steps - 1, and writes
//     final conv_state[slot] ONCE.
//     100% bit-exact parity vs looping gdn_conv1d_decode_kernel + snapshot copy
//     across contiguous [slot,8192,3], transposed [slot,3,8192], and unaligned
//     fallback. Grid: (64, B), Block: 64 (2 ch/thr), zero shared memory, zero stack, zero local memory.
// ============================================================================
// Piggybacked [steps, B, 64] BF16 pack from fused [steps, B, 12352] qkvzba output into
// packed dflash_gdn_ba_all_ on blockIdx.x == 0 (8 threads x steps x 16B).
__device__ __forceinline__ void gdn_conv1d_pack_ba_verify(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out_ba_packed,
    int steps,
    int batch_size,
    int b,
    std::int64_t qkv_stride) {
    if (out_ba_packed == nullptr || blockIdx.x != 0) return;
    const bool ba_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(qkv) & 15u) == 0u) &&
        ((qkv_stride & 7) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(out_ba_packed) & 15u) == 0u);
    const std::int64_t qkv_step_stride = static_cast<std::int64_t>(batch_size) * qkv_stride;
    const std::int64_t ba_step_stride = static_cast<std::int64_t>(batch_size) * kGdnBaDim;
    if (ba_aligned16) {
        if (threadIdx.x < 8) {
            const int off = static_cast<int>(threadIdx.x) * 8;
            const __nv_bfloat16* src =
                qkv + static_cast<std::int64_t>(b) * qkv_stride + kGdnQkvzDim + off;
            __nv_bfloat16* dst =
                out_ba_packed + static_cast<std::int64_t>(b) * kGdnBaDim + off;
            #pragma unroll 1
            for (int t = 0; t < steps; ++t) {
                const uint4 v = ld_global_en_u4_v(reinterpret_cast<const uint4*>(src));
                *reinterpret_cast<uint4*>(dst) = v;
                src += qkv_step_stride;
                dst += ba_step_stride;
            }
        }
    } else if (threadIdx.x < 32) {
        const int off = static_cast<int>(threadIdx.x) * 2;
        const __nv_bfloat16* src =
            qkv + static_cast<std::int64_t>(b) * qkv_stride + kGdnQkvzDim + off;
        __nv_bfloat16* dst =
            out_ba_packed + static_cast<std::int64_t>(b) * kGdnBaDim + off;
        #pragma unroll 1
        for (int t = 0; t < steps; ++t) {
            dst[0] = ld_global_en_bf16_v(src + 0);
            dst[1] = ld_global_en_bf16_v(src + 1);
            src += qkv_step_stride;
            dst += ba_step_stride;
        }
    }
}

__global__ __launch_bounds__(256) void gdn_conv1d_verify_multistep_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ out_conv_qkv,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t qkv_stride,
    std::int64_t out_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    const std::int32_t* __restrict__ cu_seqlens_q,
    __nv_bfloat16* __restrict__ out_ba_packed) {
    const int b = blockIdx.y;
    const int c_base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (b >= batch_size || c_base >= kGdnConvDim) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    int row_start = b;
    int steps_b = steps;
    int tok_step = batch_size;
    if (cu_seqlens_q != nullptr) {
        row_start = ld_global_en_s32(&cu_seqlens_q[b]);
        steps_b = ld_global_en_s32(&cu_seqlens_q[b + 1]) - row_start;
        tok_step = 1;
    }
    if (steps_b <= 0 || steps_b > kGdnMaxVerifySteps) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t slot = ld_global_en_s32(&state_indices[b]);
    if (slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const bool io_aligned4 =
        ((reinterpret_cast<std::uintptr_t>(qkv) & 3u) == 0u) &&
        ((qkv_stride & 1) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(out_conv_qkv) & 3u) == 0u) &&
        ((out_stride & 1) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(conv_weight) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 3u) == 0u) &&
        ((slot_stride & 1) == 0);

    const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::int64_t>(c_base) * kGdnConvKernel;
    const std::int64_t slot_off = static_cast<std::int64_t>(slot) * slot_stride;
    const std::int64_t qkv_step_stride = static_cast<std::int64_t>(tok_step) * qkv_stride;
    const std::int64_t out_step_stride = static_cast<std::int64_t>(tok_step) * out_stride;

    if (io_aligned4 && ch_stride == kGdnConvHist && tap_stride == 1) {
        const std::int64_t c_off = static_cast<std::int64_t>(c_base) * kGdnConvHist;
        __nv_bfloat16* cs_ptr = conv_state + slot_off + c_off;
        // SM120 核函数提前启动重叠：等待前序信号前先预取互不重叠的 conv_state 与不可变 conv_weight
        std::uint32_t u0 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 0));
        std::uint32_t u1 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 2));
        std::uint32_t u2 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 4));
        const uint4 wv = ld_global_nc_u4(w_ptr);

        gdn_pdl_wait_primary();
        gdn_conv1d_pack_ba_verify(qkv, out_ba_packed, steps, batch_size, b, qkv_stride);

        const __nv_bfloat16* qkv_ptr = qkv + static_cast<std::int64_t>(row_start) * qkv_stride + c_base;
        __nv_bfloat16* out_ptr = out_conv_qkv + static_cast<std::int64_t>(row_start) * out_stride + c_base;
        std::uint32_t xp = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(qkv_ptr));

        #pragma unroll 1
        for (int t = 0; t < steps_b; ++t) {
            std::uint32_t xp_next = 0u;
            if (t + 1 < steps_b) {
                xp_next = ld_global_en_u32_v(
                    reinterpret_cast<const std::uint32_t*>(qkv_ptr + qkv_step_stride));
            }

            const std::uint32_t sn0 = __byte_perm(u0, u1, 0x5432u);   // (h1_e, h2_e)
            const std::uint32_t sn1 = __byte_perm(xp, u2, 0x5410u);   // (x_e,  h1_o)
            const std::uint32_t h2x_o = __byte_perm(u2, xp, 0x7632u); // (h2_o, x_o)
            const std::uint32_t h2x_e = __byte_perm(u1, xp, 0x5410u); // (h2_e, x_e)
            const std::uint32_t h01_o = __byte_perm(u1, u2, 0x5432u); // (h0_o, h1_o)

            const float2 pe01 = bf16x2_to_f2_fast(bf16x2_mul_u32(u0, wv.x));
            const float2 pe23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_e, wv.y));
            const float acc_e = ((pe01.x + pe01.y) + pe23.x) + pe23.y;

            const float2 po01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_o, wv.z));
            const float2 po23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_o, wv.w));
            const float acc_o = ((po01.x + po01.y) + po23.x) + po23.y;

            st_global_u32(out_ptr, pack_f32x2_to_bf16x2(exact_inline_silu_f32(acc_e),
                                                        exact_inline_silu_f32(acc_o)));

            u0 = sn0;
            u1 = sn1;
            u2 = h2x_o;

            if (snap_base_slot >= 0 && t < steps_b - 1) {
                const std::int32_t snap_slot = snap_base_slot + b * snap_batch_stride + t;
                if (snap_slot >= 0) {
                    __nv_bfloat16* snap_ptr =
                        conv_state + static_cast<std::int64_t>(snap_slot) * slot_stride + c_off;
                    st_global_u32(snap_ptr + 0, u0);
                    st_global_u32(snap_ptr + 2, u1);
                    st_global_u32(snap_ptr + 4, u2);
                }
            }

            qkv_ptr += qkv_step_stride;
            out_ptr += out_step_stride;
            xp = xp_next;
        }

        gdn_pdl_trigger_launch();
        st_global_u32(cs_ptr + 0, u0);
        st_global_u32(cs_ptr + 2, u1);
        st_global_u32(cs_ptr + 4, u2);
        return;
    }

    if (io_aligned4 && ch_stride == 1 && ((tap_stride & 1) == 0)) {
        __nv_bfloat16* cs_ptr = conv_state + slot_off + c_base;
        std::uint32_t h0u = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 0 * tap_stride));
        std::uint32_t h1u = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 1 * tap_stride));
        std::uint32_t h2u = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 2 * tap_stride));
        const uint4 wv = ld_global_nc_u4(w_ptr);

        gdn_pdl_wait_primary();
        gdn_conv1d_pack_ba_verify(qkv, out_ba_packed, steps, batch_size, b, qkv_stride);

        const __nv_bfloat16* qkv_ptr = qkv + static_cast<std::int64_t>(row_start) * qkv_stride + c_base;
        __nv_bfloat16* out_ptr = out_conv_qkv + static_cast<std::int64_t>(row_start) * out_stride + c_base;
        std::uint32_t xp = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(qkv_ptr));

        #pragma unroll 1
        for (int t = 0; t < steps_b; ++t) {
            std::uint32_t xp_next = 0u;
            if (t + 1 < steps_b) {
                xp_next = ld_global_en_u32_v(
                    reinterpret_cast<const std::uint32_t*>(qkv_ptr + qkv_step_stride));
            }

            const std::uint32_t h01_e = __byte_perm(h0u, h1u, 0x5410u);
            const std::uint32_t h2x_e = __byte_perm(h2u, xp, 0x5410u);
            const std::uint32_t h01_o = __byte_perm(h0u, h1u, 0x7632u);
            const std::uint32_t h2x_o = __byte_perm(h2u, xp, 0x7632u);

            const float2 pe01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_e, wv.x));
            const float2 pe23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_e, wv.y));
            const float acc_e = ((pe01.x + pe01.y) + pe23.x) + pe23.y;

            const float2 po01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_o, wv.z));
            const float2 po23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_o, wv.w));
            const float acc_o = ((po01.x + po01.y) + po23.x) + po23.y;

            st_global_u32(out_ptr, pack_f32x2_to_bf16x2(exact_inline_silu_f32(acc_e),
                                                        exact_inline_silu_f32(acc_o)));

            h0u = h1u;
            h1u = h2u;
            h2u = xp;

            if (snap_base_slot >= 0 && t < steps_b - 1) {
                const std::int32_t snap_slot = snap_base_slot + b * snap_batch_stride + t;
                if (snap_slot >= 0) {
                    __nv_bfloat16* snap_ptr =
                        conv_state + static_cast<std::int64_t>(snap_slot) * slot_stride + c_base;
                    st_global_u32(snap_ptr + 0 * tap_stride, h0u);
                    st_global_u32(snap_ptr + 1 * tap_stride, h1u);
                    st_global_u32(snap_ptr + 2 * tap_stride, h2u);
                }
            }

            qkv_ptr += qkv_step_stride;
            out_ptr += out_step_stride;
            xp = xp_next;
        }

        gdn_pdl_trigger_launch();
        st_global_u32(cs_ptr + 0 * tap_stride, h0u);
        st_global_u32(cs_ptr + 1 * tap_stride, h1u);
        st_global_u32(cs_ptr + 2 * tap_stride, h2u);
        return;
    }

    // Coherent scalar fallback for arbitrary alignment/strides.
    gdn_pdl_wait_primary();
    gdn_conv1d_pack_ba_verify(qkv, out_ba_packed, steps, batch_size, b, qkv_stride);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = c_base + i;
        const std::int64_t c_ch = static_cast<std::int64_t>(c) * ch_stride;
        const std::int64_t state_base = slot_off + c_ch;
        __nv_bfloat16 h0_bf = ld_global_ca_bf16_nv(&conv_state[state_base + 0 * tap_stride]);
        __nv_bfloat16 h1_bf = ld_global_ca_bf16_nv(&conv_state[state_base + 1 * tap_stride]);
        __nv_bfloat16 h2_bf = ld_global_ca_bf16_nv(&conv_state[state_base + 2 * tap_stride]);

        const std::int64_t w_base = static_cast<std::int64_t>(c) * kGdnConvKernel;
        const float w0 = __bfloat162float(conv_weight[w_base + 0]);
        const float w1 = __bfloat162float(conv_weight[w_base + 1]);
        const float w2 = __bfloat162float(conv_weight[w_base + 2]);
        const float w3 = __bfloat162float(conv_weight[w_base + 3]);

        #pragma unroll 1
        for (int t = 0; t < steps_b; ++t) {
            const std::int64_t tok =
                static_cast<std::int64_t>(row_start) + static_cast<std::int64_t>(t) * tok_step;
            const __nv_bfloat16 x_bf = ld_global_en_bf16_v(&qkv[tok * qkv_stride + c]);
            const float acc =
                dev_bf16_round(__bfloat162float(h0_bf) * w0) +
                dev_bf16_round(__bfloat162float(h1_bf) * w1) +
                dev_bf16_round(__bfloat162float(h2_bf) * w2) +
                dev_bf16_round(__bfloat162float(x_bf) * w3);
            out_conv_qkv[tok * out_stride + c] = __float2bfloat16_rn(exact_inline_silu_f32(acc));

            h0_bf = h1_bf;
            h1_bf = h2_bf;
            h2_bf = x_bf;

            if (snap_base_slot >= 0 && t < steps_b - 1) {
                const std::int32_t snap_slot = snap_base_slot + b * snap_batch_stride + t;
                if (snap_slot >= 0) {
                    const std::int64_t snap_base =
                        static_cast<std::int64_t>(snap_slot) * slot_stride + c_ch;
                    conv_state[snap_base + 0 * tap_stride] = h0_bf;
                    conv_state[snap_base + 1 * tap_stride] = h1_bf;
                    conv_state[snap_base + 2 * tap_stride] = h2_bf;
                }
            }
        }

        conv_state[state_base + 0 * tap_stride] = h0_bf;
        conv_state[state_base + 1 * tap_stride] = h1_bf;
        conv_state[state_base + 2 * tap_stride] = h2_bf;
    }
    gdn_pdl_trigger_launch();
}

// ============================================================================
// 2. gdn_conv1d_prefill_kernel
//    Grid: dim3(33, kTokenStripes=16, num_seqs), Block: 128 threads (4 warps).
//    - blk_x in [0, 31]: 2 heads/warp (16 threads/head x 8 BF16 = 128 dims/head,
//      512B contiguous per warp), 4 warps = 4 token sub-stripes (64 stripes/seq).
//      使用一致性 128 位全局读写指令（每指令 8 个 BF16），FP32 寄存器保存权重与滑动历史，
//      无须每词元重排，半线程束 4 次洗牌完成 Q/K L2 归一化，F2FP.BF16 打包，
//      软件流水线预取下一词元；不使用共享内存，无同步栅栏，寄存器 <= 96，零栈帧，零本地显存。
//    - blk_x == 32: g/beta (64 warps split seq_len contiguously, 32 lanes = 32 heads).
//    Final 3 taps are written ONCE by gdn_conv1d_prefill_writeback_state_kernel.
// ============================================================================
__global__ __launch_bounds__(128) void gdn_conv1d_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    float* __restrict__ out_g,
    float* __restrict__ out_beta,
    std::int64_t qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride) {
    const int blk_x = blockIdx.x;
    const int stripe_idx = blockIdx.y;
    const int seq = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const std::int32_t start = ld_global_ca_s32(&cu_seqlens[seq]);
    const std::int32_t end = ld_global_ca_s32(&cu_seqlens[seq + 1]);
    const std::int32_t seq_len = end - start;
    if (seq_len <= 0) {
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t total_warps = static_cast<std::int32_t>(gridDim.y) * 4;
    const std::int32_t g_warp = stripe_idx * 4 + warp_id;
    const std::int32_t w_chunk = (seq_len + total_warps - 1) / total_warps;
    const std::int32_t w_start = start + g_warp * w_chunk;
    if (w_start >= end) {
        gdn_pdl_trigger_launch();
        return;
    }
    const std::int32_t w_end = (w_start + w_chunk < end) ? (w_start + w_chunk) : end;

    if (blk_x == 32) {
        const float a_log_f = __bfloat162float(a_log[lane_id]);
        const float dt_bias_f = __bfloat162float(dt_bias[lane_id]);
        for (std::int32_t tok = w_start; tok < w_end; ++tok) {
            const std::int64_t ba_base = static_cast<std::int64_t>(tok) * ba_stride;
            const float b_f = __bfloat162float(ld_global_ca_bf16_nv(&ba[ba_base + lane_id]));
            const float a_f = __bfloat162float(
                ld_global_ca_bf16_nv(&ba[ba_base + kGdnNumVHeads + lane_id]));
            float g_val = 0.0f, beta_val = 0.0f;
            fast_compute_g_beta(a_f, b_f, a_log_f, dt_bias_f, g_val, beta_val);
            const std::int64_t out_idx =
                static_cast<std::int64_t>(tok) * kGdnNumVHeads + lane_id;
            out_g[out_idx] = g_val;
            out_beta[out_idx] = beta_val;
        }
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t slot =
        (cache_indices != nullptr && conv_state != nullptr)
            ? ld_global_ca_s32(&cache_indices[seq])
            : -1;
    const bool has_init =
        (has_initial_state == nullptr) ||
        (ld_global_ca_u8(reinterpret_cast<const std::uint8_t*>(&has_initial_state[seq])) != 0);

    const int head_in_warp = lane_id >> 4; // 0 or 1
    const int lane16 = lane_id & 15;       // 0..15 (8 BF16/lane = 128 dims/head)
    const int head_global = blk_x * 2 + head_in_warp;
    const int d_base = lane16 * 8;
    const int c_base = head_global * kGdnHeadDim + d_base;
    const bool is_qk = (head_global < (kGdnNumQHeads + kGdnNumKHeads));

    __nv_bfloat16* out_base_ptr = nullptr;
    std::int64_t out_stride = 0;
    if (head_global < kGdnNumQHeads) {
        out_base_ptr = out_q + head_global * kGdnHeadDim + d_base;
        out_stride = kGdnQDim;
    } else if (head_global < kGdnNumQHeads + kGdnNumKHeads) {
        out_base_ptr = out_k + (head_global - kGdnNumQHeads) * kGdnHeadDim + d_base;
        out_stride = kGdnKDim;
    } else {
        out_base_ptr = out_v + (head_global - (kGdnNumQHeads + kGdnNumKHeads)) * kGdnHeadDim + d_base;
        out_stride = kGdnVDim;
    }

    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(qkv) & 15u) == 0u) &&
        ((qkv_stride & 7) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(out_base_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_weight) & 15u) == 0u);

    if (aligned16) {
        const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::int64_t>(c_base) * kGdnConvKernel;
        float w0[8], w1[8], w2[8], w3[8];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 wv = ld_global_nc_u4(w_ptr + g * 8);
            const float2 a = bf16x2_to_f2_fast(wv.x);
            const float2 b = bf16x2_to_f2_fast(wv.y);
            const float2 c = bf16x2_to_f2_fast(wv.z);
            const float2 d = bf16x2_to_f2_fast(wv.w);
            w0[2 * g + 0] = a.x; w1[2 * g + 0] = a.y; w2[2 * g + 0] = b.x; w3[2 * g + 0] = b.y;
            w0[2 * g + 1] = c.x; w1[2 * g + 1] = c.y; w2[2 * g + 1] = d.x; w3[2 * g + 1] = d.y;
        }

        float h0[8], h1[8], h2[8];
        if (w_start - 3 >= start) {
            const __nv_bfloat16* hp = qkv + static_cast<std::int64_t>(w_start - 3) * qkv_stride + c_base;
            unpack_u4_to_f8(ld_global_en_u4(reinterpret_cast<const uint4*>(hp)), h0);
            unpack_u4_to_f8(ld_global_en_u4(reinterpret_cast<const uint4*>(hp + qkv_stride)), h1);
            unpack_u4_to_f8(ld_global_en_u4(reinterpret_cast<const uint4*>(hp + 2 * qkv_stride)), h2);
        } else {
            uint4 cs0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 cs1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 cs2 = make_uint4(0u, 0u, 0u, 0u);
            if (slot >= 0 && has_init) {
                load_conv_state_8_packed(
                    conv_state, slot, slot_stride, ch_stride, tap_stride, c_base,
                    cs0, cs1, cs2);
            }
            auto fill_tap8 = [&](std::int32_t p, float dst[8]) {
                uint4 u;
                if (p >= start) {
                    u = ld_global_en_u4(reinterpret_cast<const uint4*>(
                        qkv + static_cast<std::int64_t>(p) * qkv_stride + c_base));
                } else {
                    const int tap = static_cast<int>(p - (start - kGdnConvHist));
                    u = (tap == 0) ? cs0 : (tap == 1) ? cs1 : cs2;
                }
                unpack_u4_to_f8(u, dst);
            };
            fill_tap8(w_start - 3, h0);
            fill_tap8(w_start - 2, h1);
            fill_tap8(w_start - 1, h2);
        }

        const __nv_bfloat16* x_ptr = qkv + static_cast<std::int64_t>(w_start) * qkv_stride + c_base;
        __nv_bfloat16* o_ptr = out_base_ptr + static_cast<std::int64_t>(w_start) * out_stride;
        uint4 x_cur = ld_global_en_u4(reinterpret_cast<const uint4*>(x_ptr));

        if (is_qk) {
            #pragma unroll 1
            for (std::int32_t tok = w_start; tok < w_end; ++tok) {
                uint4 x_nxt;
                if (tok + 1 < w_end) {
                    x_nxt = ld_global_en_u4(reinterpret_cast<const uint4*>(x_ptr + qkv_stride));
                }
                float x[8], val[8];
                unpack_u4_to_f8(x_cur, x);
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float acc = fmaf(h0[i], w0[i], fmaf(h1[i], w1[i],
                                      fmaf(h2[i], w2[i], x[i] * w3[i])));
                    const float v = fast_silu_tanh_f32(acc);
                    val[i] = v;
                    sq = fmaf(v, v, sq);
                    h0[i] = h1[i];
                    h1[i] = h2[i];
                    h2[i] = x[i];
                }
                const float inv = fast_rsqrt_f32(halfwarp_reduce_sum(sq) + kGdnL2Eps);
                st_global_u4(o_ptr, make_uint4(
                    pack_f32x2_to_bf16x2(val[0] * inv, val[1] * inv),
                    pack_f32x2_to_bf16x2(val[2] * inv, val[3] * inv),
                    pack_f32x2_to_bf16x2(val[4] * inv, val[5] * inv),
                    pack_f32x2_to_bf16x2(val[6] * inv, val[7] * inv)));
                x_ptr += qkv_stride;
                o_ptr += out_stride;
                x_cur = x_nxt;
            }
        } else {
            #pragma unroll 1
            for (std::int32_t tok = w_start; tok < w_end; ++tok) {
                uint4 x_nxt;
                if (tok + 1 < w_end) {
                    x_nxt = ld_global_en_u4(reinterpret_cast<const uint4*>(x_ptr + qkv_stride));
                }
                float x[8], val[8];
                unpack_u4_to_f8(x_cur, x);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float acc = fmaf(h0[i], w0[i], fmaf(h1[i], w1[i],
                                      fmaf(h2[i], w2[i], x[i] * w3[i])));
                    val[i] = fast_silu_tanh_f32(acc);
                    h0[i] = h1[i];
                    h1[i] = h2[i];
                    h2[i] = x[i];
                }
                st_global_u4(o_ptr, make_uint4(
                    pack_f32x2_to_bf16x2(val[0], val[1]),
                    pack_f32x2_to_bf16x2(val[2], val[3]),
                    pack_f32x2_to_bf16x2(val[4], val[5]),
                    pack_f32x2_to_bf16x2(val[6], val[7])));
                x_ptr += qkv_stride;
                o_ptr += out_stride;
                x_cur = x_nxt;
            }
        }
        gdn_pdl_trigger_launch();
        return;
    }

    // Coherent scalar fallback for unaligned pointers/strides (ZERO local arrays -> STACK:0).
    for (std::int32_t tok = w_start; tok < w_end; ++tok) {
        __nv_bfloat16* o_ptr = out_base_ptr + static_cast<std::int64_t>(tok) * out_stride;
        if (is_qk) {
            float sq = 0.0f;
            #pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int c = c_base + i;
                const std::int64_t sb = (slot >= 0)
                    ? (static_cast<std::int64_t>(slot) * slot_stride +
                       static_cast<std::int64_t>(c) * ch_stride)
                    : 0;
                const float t0 = load_conv_tap(tok - 3, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float t1 = load_conv_tap(tok - 2, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float t2 = load_conv_tap(tok - 1, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float x = __bfloat162float(ld_global_ca_bf16_nv(&qkv[static_cast<std::int64_t>(tok) * qkv_stride + c]));
                const std::int64_t wb = static_cast<std::int64_t>(c) * kGdnConvKernel;
                const float acc = fmaf(t0, __bfloat162float(conv_weight[wb + 0]),
                                  fmaf(t1, __bfloat162float(conv_weight[wb + 1]),
                                  fmaf(t2, __bfloat162float(conv_weight[wb + 2]),
                                       x * __bfloat162float(conv_weight[wb + 3]))));
                const float v = fast_silu_f32(acc);
                sq = fmaf(v, v, sq);
            }
            const float inv = fast_rsqrt_f32(halfwarp_reduce_sum(sq) + kGdnL2Eps);
            #pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int c = c_base + i;
                const std::int64_t sb = (slot >= 0)
                    ? (static_cast<std::int64_t>(slot) * slot_stride +
                       static_cast<std::int64_t>(c) * ch_stride)
                    : 0;
                const float t0 = load_conv_tap(tok - 3, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float t1 = load_conv_tap(tok - 2, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float t2 = load_conv_tap(tok - 1, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float x = __bfloat162float(ld_global_ca_bf16_nv(&qkv[static_cast<std::int64_t>(tok) * qkv_stride + c]));
                const std::int64_t wb = static_cast<std::int64_t>(c) * kGdnConvKernel;
                const float acc = fmaf(t0, __bfloat162float(conv_weight[wb + 0]),
                                  fmaf(t1, __bfloat162float(conv_weight[wb + 1]),
                                  fmaf(t2, __bfloat162float(conv_weight[wb + 2]),
                                       x * __bfloat162float(conv_weight[wb + 3]))));
                o_ptr[i] = __float2bfloat16_rn(fast_silu_f32(acc) * inv);
            }
        } else {
            #pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int c = c_base + i;
                const std::int64_t sb = (slot >= 0)
                    ? (static_cast<std::int64_t>(slot) * slot_stride +
                       static_cast<std::int64_t>(c) * ch_stride)
                    : 0;
                const float t0 = load_conv_tap(tok - 3, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float t1 = load_conv_tap(tok - 2, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float t2 = load_conv_tap(tok - 1, start, slot, has_init, conv_state, sb, tap_stride, qkv, qkv_stride, c);
                const float x = __bfloat162float(ld_global_ca_bf16_nv(&qkv[static_cast<std::int64_t>(tok) * qkv_stride + c]));
                const std::int64_t wb = static_cast<std::int64_t>(c) * kGdnConvKernel;
                const float acc = fmaf(t0, __bfloat162float(conv_weight[wb + 0]),
                                  fmaf(t1, __bfloat162float(conv_weight[wb + 1]),
                                  fmaf(t2, __bfloat162float(conv_weight[wb + 2]),
                                       x * __bfloat162float(conv_weight[wb + 3]))));
                o_ptr[i] = __float2bfloat16_rn(fast_silu_f32(acc));
            }
        }
    }
    gdn_pdl_trigger_launch();
}

// Contiguous channel-fast 16B-aligned SM120 conv1d prefill fast path:
// Grid: dim3(8, stripes, num_seqs) (8 channel-blocks x 128T x 8 BF16 = 8192 channels,
// 并将 ba 的 g/beta 计算合并进 ch_blk == 0 && tid < 32，无需额外的 ba 线程块）。
// 按连续显存地址遍历词元可提高 GDDR7 行缓冲区命中率，并让 L2 缓存的一致性 128 位读取在 3 抽头边界处 100% 命中 L2；
// FP32 寄存器保存权重与滑动历史（每词元 8 次字节重排）、提前 1 词元预取、单次 tanh 近似 SiLU，
// 寄存器 <= 88，零线程栈帧，零本地显存，禁止立即回收缓存的写回指令（STG.E.EF），可变缓冲区不使用只读缓存。
__global__ __launch_bounds__(128) void gdn_conv1d_prefill_sweep_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    float* __restrict__ out_g,
    float* __restrict__ out_beta,
    std::int64_t qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride) {
    constexpr int kHeadsPerCTA = 8; // 128 threads / 16 threads per head
    const int ch_blk = blockIdx.x;
    const int stripe = blockIdx.y;
    const int num_stripes = gridDim.y;
    const int seq = blockIdx.z;
    const int tid = threadIdx.x;

    const std::int32_t start = ld_global_en_s32(&cu_seqlens[seq]);
    const std::int32_t end = ld_global_en_s32(&cu_seqlens[seq + 1]);
    const std::int32_t seq_len = end - start;
    if (seq_len <= 0) {
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t per = (seq_len + num_stripes - 1) / num_stripes;
    const std::int32_t w_start = start + stripe * per;
    if (w_start >= end) {
        gdn_pdl_trigger_launch();
        return;
    }
    const std::int32_t w_end = (w_start + per < end) ? (w_start + per) : end;

    const float a_log_f = (ch_blk == 0 && tid < kGdnNumVHeads) ? __bfloat162float(a_log[tid]) : 0.0f;
    const float dt_bias_f = (ch_blk == 0 && tid < kGdnNumVHeads) ? __bfloat162float(dt_bias[tid]) : 0.0f;

    const int head_global = ch_blk * kHeadsPerCTA + (tid >> 4);
    const int d_base = (tid & 15) * 8;
    const int c_base = head_global * kGdnHeadDim + d_base;
    const bool is_qk = (head_global < (kGdnNumQHeads + kGdnNumKHeads));

    __nv_bfloat16* out_base_ptr = nullptr;
    std::int64_t out_stride = 0;
    if (head_global < kGdnNumQHeads) {
        out_base_ptr = out_q + head_global * kGdnHeadDim + d_base;
        out_stride = kGdnQDim;
    } else if (head_global < kGdnNumQHeads + kGdnNumKHeads) {
        out_base_ptr = out_k + (head_global - kGdnNumQHeads) * kGdnHeadDim + d_base;
        out_stride = kGdnKDim;
    } else {
        out_base_ptr = out_v + (head_global - (kGdnNumQHeads + kGdnNumKHeads)) * kGdnHeadDim + d_base;
        out_stride = kGdnVDim;
    }

    const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::int64_t>(c_base) * kGdnConvKernel;
    float w0[8], w1[8], w2[8], w3[8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 wv = ld_global_nc_u4(w_ptr + g * 8);
        const float2 a = bf16x2_to_f2_fast(wv.x);
        const float2 b = bf16x2_to_f2_fast(wv.y);
        const float2 c = bf16x2_to_f2_fast(wv.z);
        const float2 d = bf16x2_to_f2_fast(wv.w);
        w0[2 * g + 0] = a.x; w1[2 * g + 0] = a.y; w2[2 * g + 0] = b.x; w3[2 * g + 0] = b.y;
        w0[2 * g + 1] = c.x; w1[2 * g + 1] = c.y; w2[2 * g + 1] = d.x; w3[2 * g + 1] = d.y;
    }

    float h0[8], h1[8], h2[8];
    if (w_start - 3 >= start) {
        const __nv_bfloat16* hp = qkv + static_cast<std::int64_t>(w_start - 3) * qkv_stride + c_base;
        unpack_u4_to_f8(ld_global_en_u4(reinterpret_cast<const uint4*>(hp)), h0);
        unpack_u4_to_f8(ld_global_en_u4(reinterpret_cast<const uint4*>(hp + qkv_stride)), h1);
        unpack_u4_to_f8(ld_global_en_u4(reinterpret_cast<const uint4*>(hp + 2 * qkv_stride)), h2);
    } else {
        const std::int32_t slot =
            (cache_indices != nullptr && conv_state != nullptr)
                ? ld_global_en_s32(&cache_indices[seq])
                : -1;
        const bool has_init =
            (has_initial_state == nullptr) ||
            (ld_global_en_u8(reinterpret_cast<const std::uint8_t*>(&has_initial_state[seq])) != 0);
        uint4 cs0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 cs1 = cs0;
        uint4 cs2 = cs0;
        if (slot >= 0 && has_init) {
            load_conv_state_8_packed(
                conv_state, slot, slot_stride, ch_stride, tap_stride, c_base,
                cs0, cs1, cs2);
        }
        auto fill_tap8 = [&](std::int32_t p, float dst[8]) {
            uint4 u;
            if (p >= start) {
                u = ld_global_en_u4(reinterpret_cast<const uint4*>(
                    qkv + static_cast<std::int64_t>(p) * qkv_stride + c_base));
            } else {
                const int tap = static_cast<int>(p - (start - kGdnConvHist));
                u = (tap == 0) ? cs0 : (tap == 1) ? cs1 : cs2;
            }
            unpack_u4_to_f8(u, dst);
        };
        fill_tap8(w_start - 3, h0);
        fill_tap8(w_start - 2, h1);
        fill_tap8(w_start - 1, h2);
    }

    const __nv_bfloat16* x_ptr = qkv + static_cast<std::int64_t>(w_start) * qkv_stride + c_base;
    __nv_bfloat16* o_ptr = out_base_ptr + static_cast<std::int64_t>(w_start) * out_stride;
    uint4 x_cur = ld_global_en_u4(reinterpret_cast<const uint4*>(x_ptr));

    if (is_qk) {
        #pragma unroll 1
        for (std::int32_t tok = w_start; tok < w_end; ++tok) {
            uint4 x_nxt{};
            if (tok + 1 < w_end) {
                x_nxt = ld_global_en_u4(reinterpret_cast<const uint4*>(x_ptr + qkv_stride));
            }
            float x[8], val[8];
            unpack_u4_to_f8(x_cur, x);
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float acc = fmaf(h0[i], w0[i], fmaf(h1[i], w1[i],
                                  fmaf(h2[i], w2[i], x[i] * w3[i])));
                const float v = fast_silu_tanh_f32(acc);
                val[i] = v;
                sq = fmaf(v, v, sq);
                h0[i] = h1[i];
                h1[i] = h2[i];
                h2[i] = x[i];
            }
            const float inv = fast_rsqrt_f32(halfwarp_reduce_sum(sq) + kGdnL2Eps);
            st_global_u4(o_ptr, make_uint4(
                pack_f32x2_to_bf16x2(val[0] * inv, val[1] * inv),
                pack_f32x2_to_bf16x2(val[2] * inv, val[3] * inv),
                pack_f32x2_to_bf16x2(val[4] * inv, val[5] * inv),
                pack_f32x2_to_bf16x2(val[6] * inv, val[7] * inv)));
            if (ch_blk == 0 && tid < kGdnNumVHeads) {
                const std::int64_t ba_base = static_cast<std::int64_t>(tok) * ba_stride;
                const float b_f = __bfloat162float(ld_global_en_bf16(&ba[ba_base + tid]));
                const float a_f = __bfloat162float(ld_global_en_bf16(&ba[ba_base + kGdnNumVHeads + tid]));
                float g_val = 0.0f, beta_val = 0.0f;
                fast_compute_g_beta(a_f, b_f, a_log_f, dt_bias_f, g_val, beta_val);
                const std::int64_t out_idx = static_cast<std::int64_t>(tok) * kGdnNumVHeads + tid;
                out_g[out_idx] = g_val;
                out_beta[out_idx] = beta_val;
            }
            x_ptr += qkv_stride;
            o_ptr += out_stride;
            x_cur = x_nxt;
        }
    } else {
        #pragma unroll 1
        for (std::int32_t tok = w_start; tok < w_end; ++tok) {
            uint4 x_nxt{};
            if (tok + 1 < w_end) {
                x_nxt = ld_global_en_u4(reinterpret_cast<const uint4*>(x_ptr + qkv_stride));
            }
            float x[8], val[8];
            unpack_u4_to_f8(x_cur, x);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float acc = fmaf(h0[i], w0[i], fmaf(h1[i], w1[i],
                                  fmaf(h2[i], w2[i], x[i] * w3[i])));
                val[i] = fast_silu_tanh_f32(acc);
                h0[i] = h1[i];
                h1[i] = h2[i];
                h2[i] = x[i];
            }
            st_global_u4(o_ptr, make_uint4(
                pack_f32x2_to_bf16x2(val[0], val[1]),
                pack_f32x2_to_bf16x2(val[2], val[3]),
                pack_f32x2_to_bf16x2(val[4], val[5]),
                pack_f32x2_to_bf16x2(val[6], val[7])));
            x_ptr += qkv_stride;
            o_ptr += out_stride;
            x_cur = x_nxt;
        }
    }
    gdn_pdl_trigger_launch();
}

// ============================================================================
// 2b. gdn_conv1d_prefill_writeback_state_kernel
//     Grid: dim3(32, num_seqs), Block: 128 threads (4096 threads x 2 BF16 = 8192).
//     Race-free BF16x2 vectorized writeback of final 3 conv taps [end-3, end-2, end-1]
//     （每线程束 128B/384B 连续合并突发访存；seq_len < 3 时平移旧 conv_state
//     and honoring has_initial_state; STACK:0, LOCAL:0).
// ============================================================================
__global__ __launch_bounds__(128) void gdn_conv1d_prefill_writeback_state_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    std::int64_t qkv_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride) {
    // Wait for conv1d_prefill_sweep to finish reading prior conv_state, then immediately
    // trigger downstream Pass 1 (which reads q/k/v/g/beta and never touches conv_state!).
    gdn_pdl_wait_primary();
    gdn_pdl_trigger_launch();
    if (conv_state == nullptr || cache_indices == nullptr) return;
    const int seq = blockIdx.y;
    const int c_base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (c_base >= kGdnConvDim) return;

    const std::int32_t slot = ld_global_en_s32(&cache_indices[seq]);
    if (slot < 0) return;

    const std::int32_t start = ld_global_en_s32(&cu_seqlens[seq]);
    const std::int32_t end = ld_global_en_s32(&cu_seqlens[seq + 1]);
    if (end <= start) return;

    const bool has_init =
        (has_initial_state == nullptr) ||
        (ld_global_en_u8(reinterpret_cast<const std::uint8_t*>(&has_initial_state[seq])) != 0);
    const std::int64_t slot_off = static_cast<std::int64_t>(slot) * slot_stride;
    const std::int32_t p0 = end - 3;
    const std::int32_t p1 = end - 2;
    const std::int32_t p2 = end - 1;

    const bool aligned4 =
        ((reinterpret_cast<std::uintptr_t>(qkv) & 3u) == 0u) &&
        ((qkv_stride & 1) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 3u) == 0u) &&
        ((slot_stride & 1) == 0);
    const bool is_contig = (ch_stride == kGdnConvHist && tap_stride == 1);
    const bool is_transp = (ch_stride == 1 && ((tap_stride & 1) == 0));

    if (aligned4 && (is_contig || is_transp)) {
        std::uint32_t t0 = 0u, t1 = 0u;
        const std::uint32_t t2 = ld_global_en_u32_v(
            reinterpret_cast<const std::uint32_t*>(qkv + static_cast<std::int64_t>(p2) * qkv_stride + c_base));
        if (p0 >= start) {
            t0 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(
                qkv + static_cast<std::int64_t>(p0) * qkv_stride + c_base));
            t1 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(
                qkv + static_cast<std::int64_t>(p1) * qkv_stride + c_base));
        } else {
            std::uint32_t cs0 = 0u, cs1 = 0u, cs2 = 0u;
            if (has_init) {
                if (is_contig) {
                    const __nv_bfloat16* p = conv_state + slot_off + static_cast<std::int64_t>(c_base) * kGdnConvHist;
                    const std::uint32_t u0 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(p + 0));
                    const std::uint32_t u1 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(p + 2));
                    const std::uint32_t u2 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(p + 4));
                    cs0 = __byte_perm(u0, u1, 0x7610u);
                    cs1 = __byte_perm(u0, u2, 0x5432u);
                    cs2 = __byte_perm(u1, u2, 0x7610u);
                } else {
                    const __nv_bfloat16* p = conv_state + slot_off + c_base;
                    cs0 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(p + 0 * tap_stride));
                    cs1 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(p + 1 * tap_stride));
                    cs2 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(p + 2 * tap_stride));
                }
            }
            const int tap0 = static_cast<int>(p0 - (start - kGdnConvHist));
            t0 = (tap0 == 0) ? cs0 : (tap0 == 1) ? cs1 : cs2;
            if (p1 >= start) {
                t1 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(
                    qkv + static_cast<std::int64_t>(p1) * qkv_stride + c_base));
            } else {
                const int tap1 = static_cast<int>(p1 - (start - kGdnConvHist));
                t1 = (tap1 == 0) ? cs0 : (tap1 == 1) ? cs1 : cs2;
            }
        }

        if (is_contig) {
            __nv_bfloat16* cs_ptr = conv_state + slot_off + static_cast<std::int64_t>(c_base) * kGdnConvHist;
            st_global_u32(cs_ptr + 0, __byte_perm(t0, t1, 0x5410u));
            st_global_u32(cs_ptr + 2, __byte_perm(t2, t0, 0x7610u));
            st_global_u32(cs_ptr + 4, __byte_perm(t1, t2, 0x7632u));
        } else {
            __nv_bfloat16* cs_ptr = conv_state + slot_off + c_base;
            st_global_u32(cs_ptr + 0 * tap_stride, t0);
            st_global_u32(cs_ptr + 1 * tap_stride, t1);
            st_global_u32(cs_ptr + 2 * tap_stride, t2);
        }
        return;
    }

    const __nv_bfloat16 zero_bf16 = __ushort_as_bfloat16(0u);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = c_base + i;
        const std::int64_t state_base = slot_off + static_cast<std::int64_t>(c) * ch_stride;
        __nv_bfloat16 t0 = zero_bf16;
        if (p0 >= start) {
            t0 = ld_global_ca_bf16_nv(&qkv[static_cast<std::int64_t>(p0) * qkv_stride + c]);
        } else if (has_init) {
            t0 = ld_global_ca_bf16_nv(&conv_state[state_base + static_cast<std::int64_t>(p0 - (start - kGdnConvHist)) * tap_stride]);
        }
        __nv_bfloat16 t1 = zero_bf16;
        if (p1 >= start) {
            t1 = ld_global_ca_bf16_nv(&qkv[static_cast<std::int64_t>(p1) * qkv_stride + c]);
        } else if (has_init) {
            t1 = ld_global_ca_bf16_nv(&conv_state[state_base + static_cast<std::int64_t>(p1 - (start - kGdnConvHist)) * tap_stride]);
        }
        const __nv_bfloat16 t2 = ld_global_ca_bf16_nv(&qkv[static_cast<std::int64_t>(p2) * qkv_stride + c]);

        conv_state[state_base + 0 * tap_stride] = t0;
        conv_state[state_base + 1 * tap_stride] = t1;
        conv_state[state_base + 2 * tap_stride] = t2;
    }
}

// ============================================================================
// 3. gdn_recurrent_decode_kernel
//    Grid: (32 * 16, B) -> 512 blocks at B=1 saturating 188 SM120 SMs.
//    128-bit streaming float4 loads/stores for FP32 state.
//    Zero shared memory, zero __syncthreads().
// ============================================================================
__global__ __launch_bounds__(256, 4) void gdn_recurrent_decode_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    __nv_bfloat16* __restrict__ out_core,
    int batch_size,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kVSplits = kGdnHeadDim / kWarpsPerBlock; // 16

    const int b = blockIdx.y;
    if (b >= batch_size) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t slot = ld_global_en_s32(&ssm_state_indices[b]);
    if (slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int h_v = blockIdx.x / kVSplits;
    const int v_split = blockIdx.x % kVSplits;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int v = v_split * kWarpsPerBlock + warp_id;
    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = lane_id * 4;

    const __nv_bfloat16* qkv_b = mixed_qkv + static_cast<std::int64_t>(b) * kGdnConvDim;
    const __nv_bfloat16* q_ptr = qkv_b + h_qk * kGdnHeadDim + k_base;
    const __nv_bfloat16* k_ptr = qkv_b + kGdnQDim + h_qk * kGdnHeadDim + k_base;

    float q0 = __bfloat162float(ld_global_ca_bf16(&q_ptr[0]));
    float q1 = __bfloat162float(ld_global_ca_bf16(&q_ptr[1]));
    float q2 = __bfloat162float(ld_global_ca_bf16(&q_ptr[2]));
    float q3 = __bfloat162float(ld_global_ca_bf16(&q_ptr[3]));

    float k0 = __bfloat162float(ld_global_ca_bf16(&k_ptr[0]));
    float k1 = __bfloat162float(ld_global_ca_bf16(&k_ptr[1]));
    float k2 = __bfloat162float(ld_global_ca_bf16(&k_ptr[2]));
    float k3 = __bfloat162float(ld_global_ca_bf16(&k_ptr[3]));

    if (use_qk_l2norm) {
        const float q_sq = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float k_sq = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float q_inv = (1.0f / sqrtf(q_sq + kGdnL2Eps)) * scale;
        const float k_inv = 1.0f / sqrtf(k_sq + kGdnL2Eps);
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;
        k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
    } else {
        q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;
    }

    float decay = 0.0f, beta = 0.0f;
    if (lane_id == 0) {
        const std::int64_t ba_base = static_cast<std::int64_t>(b) * ba_stride;
        const float b_val = __bfloat162float(ld_global_ca_bf16(&ba[ba_base + h_v]));
        const float a_val = __bfloat162float(ld_global_ca_bf16(&ba[ba_base + kGdnNumVHeads + h_v]));
        dev_compute_g_beta(
            a_val, b_val,
            __bfloat162float(a_log[h_v]),
            __bfloat162float(dt_bias[h_v]),
            decay, beta);
    }
    decay = __shfl_sync(0xffffffffu, decay, 0);
    beta = __shfl_sync(0xffffffffu, beta, 0);

    const float v_val = __bfloat162float(
        ld_global_ca_bf16(&qkv_b[kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v]));

    float4* state_row = reinterpret_cast<float4*>(
        ssm_state + static_cast<std::int64_t>(slot) * slot_stride +
        (static_cast<std::int64_t>(h_v) * kGdnHeadDim + v) * kGdnHeadDim);

    float4 s = ld_global_cs_f4(state_row + lane_id);
    s.x *= decay;
    s.y *= decay;
    s.z *= decay;
    s.w *= decay;

    const float kv_mem = warp_reduce_sum(s.x * k0 + s.y * k1 + s.z * k2 + s.w * k3);
    const float delta = (v_val - kv_mem) * beta;

    s.x += delta * k0;
    s.y += delta * k1;
    s.z += delta * k2;
    s.w += delta * k3;

    st_global_na_f4(state_row + lane_id, s);

    const float out_v = warp_reduce_sum(s.x * q0 + s.y * q1 + s.z * q2 + s.w * q3);
    if (lane_id == 0) {
        out_core[(static_cast<std::int64_t>(b) * kGdnNumVHeads + h_v) * kGdnHeadDim + v] =
            __float2bfloat16_rn(out_v);
    }
}

// ============================================================================
// 3b. gdn_recurrent_decode_fused_norm_kernel
//     Single-launch fusion: Q/K L2-norm + exp-gate g + sigmoid beta +
//     原生 SM120 256 位流式读写 FP32 递归状态，并提前预取后续 V 行 + 融合输出 sigmoid-RMSNorm。
//     Grid: (32 * 8, B) -> B=1 时启动 256 个线程块以覆盖全部 188 个计算单元。
//     Block: 128 线程 = 4 线程束 = 8 半线程束（16 线程 x 8 FP32 = 每行 128 维），
//     每个半线程束负责 2 个 V 行（每块 16 行），并在计算 Q/K/g/beta 之前通过
//     256 位绕过 L1 且允许 L2 提前回收的读取指令提前预取两行（无需计算前同步栅栏，
//     在 B=1..16 时保持较高的每计算单元驻留线程块数）。
//     由 0 号线程统一写入 core_fp32（4 次 128 位 GPU 作用域强同步写入）+
//     partial_sq + 1 次 acquire-release 原子加（将 3 次内存栅栏减为 1 次）
//     + 普通缓存一致性清零计数与预计算倒数，然后全部 128 线程执行 RMSNorm+sigmoid。
//     无需 cudaMemsetAsync，支持 CUDA Graph 录制，可变缓冲区不使用只读缓存，零线程栈帧，零本地显存。
// ============================================================================
__global__ __launch_bounds__(128, 4) void gdn_recurrent_decode_fused_norm_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int batch_size,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    constexpr int kVSplits = GdnDecodeFusedScratch::kVSplits; // 8
    constexpr int kRowsPerBlock = kGdnHeadDim / kVSplits;     // 16
    constexpr int kHalfWarps = 8;                             // 128 / 16
    constexpr int kRowsPerHW = kRowsPerBlock / kHalfWarps;    // 2

    const int b = blockIdx.y;
    if (b >= batch_size) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t slot = ld_global_en_s32(&ssm_state_indices[b]);
    if (slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int h_v = blockIdx.x / kVSplits;
    const int v_split = blockIdx.x % kVSplits;
    const int hw_id = threadIdx.x >> 4; // 0..7
    const int hl = threadIdx.x & 15;    // 0..15 (16 lanes x 8 floats = 128)
    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = hl * 8;
    const int v_base = v_split * kRowsPerBlock;
    const int v0 = v_base + hw_id * kRowsPerHW;
    const int head_global = b * kGdnNumVHeads + h_v;
    const std::int64_t head_mat_off =
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);

    // SM120 核函数提前启动重叠：等待前序信号前先预取只读不可变权重（a_log、dt_bias、
    // norm_weight）以及互不重叠的初始 SSM 状态行（256 位绕过 L1、允许 L2 提前回收的读取指令，
    // 与 conv1d_decode 写入区域完全分离）。等待信号前严禁读取 mixed_qkv / ba / z。
    __shared__ __align__(8) uint2 smem_nw[32];
    const bool nw_aligned8 = (reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u;
    if (threadIdx.x < 32 && nw_aligned8) {
        smem_nw[threadIdx.x] = ld_global_nc_u2_v(&norm_weight[threadIdx.x * 4]);
    }
    const float a_log_val = (hl == 0) ? __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v])) : 0.0f;
    const float dt_bias_val = (hl == 0) ? __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v])) : 0.0f;

    float8_v s[kRowsPerHW];
    #pragma unroll
    for (int r = 0; r < kRowsPerHW; ++r) {
        const float* state_ptr =
            ssm_state + static_cast<std::int64_t>(slot) * slot_stride +
            head_mat_off + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim + k_base;
        if (state_aligned32) {
            s[r] = ld_global_ef_v8_f32_v(state_ptr);
        } else {
            const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(state_ptr));
            const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(state_ptr + 4));
            s[r] = float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        }
    }

    gdn_pdl_wait_primary();

    const __nv_bfloat16* qkv_b = mixed_qkv + static_cast<std::int64_t>(b) * kGdnConvDim;
    const __nv_bfloat16* q_ptr = qkv_b + h_qk * kGdnHeadDim + k_base;
    const __nv_bfloat16* k_ptr = qkv_b + kGdnQDim + h_qk * kGdnHeadDim + k_base;
    const bool qkv_aligned16 = (reinterpret_cast<std::uintptr_t>(mixed_qkv) & 15u) == 0u;

    float q0, q1, q2, q3, q4, q5, q6, q7;
    float k0, k1, k2, k3, k4, k5, k6, k7;
    float v_pair[kRowsPerHW];
    if (qkv_aligned16) {
        const uint4 qu = ld_global_en_u4_v(reinterpret_cast<const uint4*>(q_ptr));
        const uint4 ku = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr));
        const std::uint32_t vp = ld_global_en_u32_v(
            reinterpret_cast<const std::uint32_t*>(&qkv_b[kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v0]));
        const float2 q01 = bf16x2_to_f2_fast(qu.x), q23 = bf16x2_to_f2_fast(qu.y);
        const float2 q45 = bf16x2_to_f2_fast(qu.z), q67 = bf16x2_to_f2_fast(qu.w);
        const float2 k01 = bf16x2_to_f2_fast(ku.x), k23 = bf16x2_to_f2_fast(ku.y);
        const float2 k45 = bf16x2_to_f2_fast(ku.z), k67 = bf16x2_to_f2_fast(ku.w);
        const float2 vf = bf16x2_to_f2_fast(vp);
        q0 = q01.x; q1 = q01.y; q2 = q23.x; q3 = q23.y;
        q4 = q45.x; q5 = q45.y; q6 = q67.x; q7 = q67.y;
        k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
        k4 = k45.x; k5 = k45.y; k6 = k67.x; k7 = k67.y;
        v_pair[0] = vf.x;
        v_pair[1] = vf.y;
    } else {
        q0 = __bfloat162float(ld_global_ca_bf16(&q_ptr[0]));
        q1 = __bfloat162float(ld_global_ca_bf16(&q_ptr[1]));
        q2 = __bfloat162float(ld_global_ca_bf16(&q_ptr[2]));
        q3 = __bfloat162float(ld_global_ca_bf16(&q_ptr[3]));
        q4 = __bfloat162float(ld_global_ca_bf16(&q_ptr[4]));
        q5 = __bfloat162float(ld_global_ca_bf16(&q_ptr[5]));
        q6 = __bfloat162float(ld_global_ca_bf16(&q_ptr[6]));
        q7 = __bfloat162float(ld_global_ca_bf16(&q_ptr[7]));
        k0 = __bfloat162float(ld_global_ca_bf16(&k_ptr[0]));
        k1 = __bfloat162float(ld_global_ca_bf16(&k_ptr[1]));
        k2 = __bfloat162float(ld_global_ca_bf16(&k_ptr[2]));
        k3 = __bfloat162float(ld_global_ca_bf16(&k_ptr[3]));
        k4 = __bfloat162float(ld_global_ca_bf16(&k_ptr[4]));
        k5 = __bfloat162float(ld_global_ca_bf16(&k_ptr[5]));
        k6 = __bfloat162float(ld_global_ca_bf16(&k_ptr[6]));
        k7 = __bfloat162float(ld_global_ca_bf16(&k_ptr[7]));
        v_pair[0] = __bfloat162float(ld_global_ca_bf16(&qkv_b[kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v0]));
        v_pair[1] = __bfloat162float(ld_global_ca_bf16(&qkv_b[kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v0 + 1]));
    }

    if (use_qk_l2norm) {
        const float q_sq = halfwarp_reduce_sum(
            fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, fmaf(q3, q3,
            fmaf(q4, q4, fmaf(q5, q5, fmaf(q6, q6, q7 * q7))))))));
        const float k_sq = halfwarp_reduce_sum(
            fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, fmaf(k3, k3,
            fmaf(k4, k4, fmaf(k5, k5, fmaf(k6, k6, k7 * k7))))))));
        const float q_inv = fast_rsqrt_f32(q_sq + kGdnL2Eps) * scale;
        const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;
        q4 *= q_inv; q5 *= q_inv; q6 *= q_inv; q7 *= q_inv;
        k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
        k4 *= k_inv; k5 *= k_inv; k6 *= k_inv; k7 *= k_inv;
    } else {
        q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;
        q4 *= scale; q5 *= scale; q6 *= scale; q7 *= scale;
    }

    float decay = 0.0f, beta = 0.0f;
    if (hl == 0) {
        const std::int64_t ba_base = static_cast<std::int64_t>(b) * ba_stride;
        const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + h_v]));
        const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]));
        fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, decay, beta);
    }
    const int src_lane = threadIdx.x & 16;
    decay = __shfl_sync(0xffffffffu, decay, src_lane);
    beta = __shfl_sync(0xffffffffu, beta, src_lane);

    __shared__ float smem_core[kRowsPerBlock];

    // Hold updated s[0..1] in registers so 2.0 MiB/layer FP32 ssm_state writeback runs
    // AFTER out_gated + early launch release (100% overlapped with downstream out_proj GEMV!).
    #pragma unroll
    for (int r = 0; r < kRowsPerHW; ++r) {
        const float v_val = v_pair[r];

        s[r].a0 *= decay; s[r].a1 *= decay; s[r].a2 *= decay; s[r].a3 *= decay;
        s[r].a4 *= decay; s[r].a5 *= decay; s[r].a6 *= decay; s[r].a7 *= decay;

        const float kv_mem = halfwarp_reduce_sum(
            fmaf(s[r].a0, k0, fmaf(s[r].a1, k1, fmaf(s[r].a2, k2, fmaf(s[r].a3, k3,
            fmaf(s[r].a4, k4, fmaf(s[r].a5, k5, fmaf(s[r].a6, k6, s[r].a7 * k7))))))));
        const float delta = (v_val - kv_mem) * beta;

        s[r].a0 = fmaf(delta, k0, s[r].a0); s[r].a1 = fmaf(delta, k1, s[r].a1);
        s[r].a2 = fmaf(delta, k2, s[r].a2); s[r].a3 = fmaf(delta, k3, s[r].a3);
        s[r].a4 = fmaf(delta, k4, s[r].a4); s[r].a5 = fmaf(delta, k5, s[r].a5);
        s[r].a6 = fmaf(delta, k6, s[r].a6); s[r].a7 = fmaf(delta, k7, s[r].a7);

        const float out_v = halfwarp_reduce_sum(
            fmaf(s[r].a0, q0, fmaf(s[r].a1, q1, fmaf(s[r].a2, q2, fmaf(s[r].a3, q3,
            fmaf(s[r].a4, q4, fmaf(s[r].a5, q5, fmaf(s[r].a6, q6, s[r].a7 * q7))))))));
        if (hl == 0) {
            smem_core[hw_id * kRowsPerHW + r] = out_v;
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        float* core_head = core_fp32_scratch + static_cast<std::int64_t>(head_global) * kGdnHeadDim;
        const bool core_aligned16 = (reinterpret_cast<std::uintptr_t>(core_fp32_scratch) & 15u) == 0u;
        const bool psq_aligned16 = (reinterpret_cast<std::uintptr_t>(partial_sq_scratch) & 15u) == 0u;

        int is_last_i = 0;
        float inv = 0.0f;
        if (threadIdx.x == 0) {
            float blk_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = reinterpret_cast<const float4*>(smem_core)[i];
                if (core_aligned16) {
                    st_global_cg_f4(reinterpret_cast<float4*>(&core_head[v_base + i * 4]), cv);
                } else {
                    st_global_cg_f32(&core_head[v_base + i * 4 + 0], cv.x);
                    st_global_cg_f32(&core_head[v_base + i * 4 + 1], cv.y);
                    st_global_cg_f32(&core_head[v_base + i * 4 + 2], cv.z);
                    st_global_cg_f32(&core_head[v_base + i * 4 + 3], cv.w);
                }
                blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, blk_sq))));
            }
            st_global_cg_f32(&partial_sq_scratch[head_global * kVSplits + v_split], blk_sq);
            const std::int32_t prev = atomic_add_acq_rel_gpu_s32(&done_count[head_global], 1);
            is_last_i = (prev == kVSplits - 1) ? 1 : 0;
            if (is_last_i) {
                st_global_cg_s32(&done_count[head_global], 0);
                const float* psq_ptr = partial_sq_scratch + head_global * kVSplits;
                float total_sq = 0.0f;
                if (psq_aligned16) {
                    const float4 p0 = ld_global_cg_f4(reinterpret_cast<const float4*>(psq_ptr + 0));
                    const float4 p1 = ld_global_cg_f4(reinterpret_cast<const float4*>(psq_ptr + 4));
                    total_sq = (((p0.x + p0.y) + p0.z) + p0.w) + (((p1.x + p1.y) + p1.z) + p1.w);
                } else {
                    const float p0 = ld_global_cg_f32(psq_ptr + 0);
                    const float p1 = ld_global_cg_f32(psq_ptr + 1);
                    const float p2 = ld_global_cg_f32(psq_ptr + 2);
                    const float p3 = ld_global_cg_f32(psq_ptr + 3);
                    const float p4 = ld_global_cg_f32(psq_ptr + 4);
                    const float p5 = ld_global_cg_f32(psq_ptr + 5);
                    const float p6 = ld_global_cg_f32(psq_ptr + 6);
                    const float p7 = ld_global_cg_f32(psq_ptr + 7);
                    total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
                }
                inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);
            }
        }
        is_last_i = __shfl_sync(0xffffffffu, is_last_i, 0);
        if (is_last_i) {
            inv = __shfl_sync(0xffffffffu, inv, 0);
            const int d4 = threadIdx.x * 4;
            const __nv_bfloat16* z_row = z + static_cast<std::int64_t>(b) * z_row_stride + h_v * kGdnHeadDim + d4;
            __nv_bfloat16* out_row = out_gated + static_cast<std::int64_t>(head_global) * kGdnHeadDim + d4;
            const float4 cv = core_aligned16
                ? ld_global_cg_f4(reinterpret_cast<const float4*>(&core_head[d4]))
                : make_float4(ld_global_cg_f32(&core_head[d4 + 0]), ld_global_cg_f32(&core_head[d4 + 1]),
                              ld_global_cg_f32(&core_head[d4 + 2]), ld_global_cg_f32(&core_head[d4 + 3]));
            const bool vec8_ok =
                ((reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(z_row) & 7u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(out_row) & 7u) == 0u);
            if (vec8_ok) {
                const uint2 wu = smem_nw[threadIdx.x];
                const uint2 zu = ld_global_en_u2_v(z_row);
                const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
                const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
                const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                    cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                    cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
                const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                    cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                    cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
                st_global_u2(out_row, make_uint2(o01, o23));
            } else {
                out_row[0] = __float2bfloat16_rn(cv.x * inv * __bfloat162float(norm_weight[d4 + 0]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[0]))));
                out_row[1] = __float2bfloat16_rn(cv.y * inv * __bfloat162float(norm_weight[d4 + 1]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[1]))));
                out_row[2] = __float2bfloat16_rn(cv.z * inv * __bfloat162float(norm_weight[d4 + 2]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[2]))));
                out_row[3] = __float2bfloat16_rn(cv.w * inv * __bfloat162float(norm_weight[d4 + 3]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[3]))));
            }
        }
    }
    // Release downstream out_proj to start waiting/prefetching NOW while 2.0 MiB/layer FP32 ssm_state flushes!
    __syncthreads();
    gdn_pdl_trigger_launch();
    #pragma unroll
    for (int r = 0; r < kRowsPerHW; ++r) {
        float* state_ptr =
            ssm_state + static_cast<std::int64_t>(slot) * slot_stride +
            head_mat_off + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim + k_base;
        if (state_aligned32) {
            st_global_na_v8_f32(state_ptr, s[r]);
        } else {
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                            make_float4(s[r].a0, s[r].a1, s[r].a2, s[r].a3));
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                            make_float4(s[r].a4, s[r].a5, s[r].a6, s[r].a7));
        }
    }
}

// ============================================================================
// 3b-single. gdn_recurrent_decode_fused_norm_single_cta_kernel (VSplits = 1)
//            B >= 5 时（32*B >= 160..2048 个线程块，覆盖 B=32 与 B=64）：
//            单个线程块完整负责一个 (b, h_v) 头（全部 128 个 V 行 -> 无需
//            跨线程块原子操作、无需临时显存读写、总共只需 1 次同步栅栏，
//            1-row software-pipelined 256-bit GDDR7 streaming -> REG <= 64,
//            4 CTAs/SM (+33% occupancy on B=32/64!), 100% bit-exact to VSplits=8!).
// ============================================================================
__global__ __launch_bounds__(256, 4) void gdn_recurrent_decode_fused_norm_single_cta_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    __nv_bfloat16* __restrict__ out_gated,
    int batch_size,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    constexpr int kHalfWarps = 16; // 256 / 16
    constexpr int kRowsPerHW = kGdnHeadDim / kHalfWarps; // 8

    const int b = blockIdx.y;
    if (b >= batch_size) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t slot = ld_global_en_s32(&ssm_state_indices[b]);
    if (slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int h_v = blockIdx.x;
    const int hw_id = threadIdx.x >> 4; // 0..15
    const int hl = threadIdx.x & 15;    // 0..15 (16 lanes x 8 floats = 128)
    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = hl * 8;
    const int v0 = hw_id * kRowsPerHW;
    const int head_global = b * kGdnNumVHeads + h_v;
    const std::int64_t head_base_off =
        static_cast<std::int64_t>(slot) * slot_stride +
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);

    auto load_row = [&](int v_row) -> float8_v {
        const float* p = ssm_state + head_base_off + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };
    auto load_row_pdl = load_row;

    // SM120 核函数提前启动重叠：等待前序信号前先预取不可变权重（a_log、dt_bias、norm_weight）
    // 以及前 2 行互不重叠的初始 SSM 状态（256 位绕过 L1、允许 L2 提前回收的读取指令）。
    // 等待信号前严禁读取 conv_qkv。
    __shared__ __align__(8) uint2 smem_nw[32];
    const bool nw_aligned8 = (reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u;
    if (threadIdx.x < 32 && nw_aligned8) {
        smem_nw[threadIdx.x] = ld_global_nc_u2_v(&norm_weight[threadIdx.x * 4]);
    }
    const float a_log_val = (hl == 0) ? __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v])) : 0.0f;
    const float dt_bias_val = (hl == 0) ? __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v])) : 0.0f;

    float8_v s_cur = load_row_pdl(v0 + 0);

    gdn_pdl_wait_primary();

    const __nv_bfloat16* qkv_b = mixed_qkv + static_cast<std::int64_t>(b) * kGdnConvDim;
    const __nv_bfloat16* q_ptr = qkv_b + h_qk * kGdnHeadDim + k_base;
    const __nv_bfloat16* k_ptr = qkv_b + kGdnQDim + h_qk * kGdnHeadDim + k_base;
    const __nv_bfloat16* v_ptr = qkv_b + kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v0;
    const bool qkv_aligned16 = (reinterpret_cast<std::uintptr_t>(mixed_qkv) & 15u) == 0u;

    float q0, q1, q2, q3, q4, q5, q6, q7;
    float k0, k1, k2, k3, k4, k5, k6, k7;
    uint4 vu_packed;
    if (qkv_aligned16) {
        const uint4 qu = ld_global_en_u4_v(reinterpret_cast<const uint4*>(q_ptr));
        const uint4 ku = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr));
        vu_packed = ld_global_en_u4_v(reinterpret_cast<const uint4*>(v_ptr));
        const float2 q01 = bf16x2_to_f2_fast(qu.x), q23 = bf16x2_to_f2_fast(qu.y);
        const float2 q45 = bf16x2_to_f2_fast(qu.z), q67 = bf16x2_to_f2_fast(qu.w);
        const float2 k01 = bf16x2_to_f2_fast(ku.x), k23 = bf16x2_to_f2_fast(ku.y);
        const float2 k45 = bf16x2_to_f2_fast(ku.z), k67 = bf16x2_to_f2_fast(ku.w);
        q0 = q01.x; q1 = q01.y; q2 = q23.x; q3 = q23.y;
        q4 = q45.x; q5 = q45.y; q6 = q67.x; q7 = q67.y;
        k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
        k4 = k45.x; k5 = k45.y; k6 = k67.x; k7 = k67.y;
    } else {
        q0 = __bfloat162float(ld_global_ca_bf16(&q_ptr[0]));
        q1 = __bfloat162float(ld_global_ca_bf16(&q_ptr[1]));
        q2 = __bfloat162float(ld_global_ca_bf16(&q_ptr[2]));
        q3 = __bfloat162float(ld_global_ca_bf16(&q_ptr[3]));
        q4 = __bfloat162float(ld_global_ca_bf16(&q_ptr[4]));
        q5 = __bfloat162float(ld_global_ca_bf16(&q_ptr[5]));
        q6 = __bfloat162float(ld_global_ca_bf16(&q_ptr[6]));
        q7 = __bfloat162float(ld_global_ca_bf16(&q_ptr[7]));
        k0 = __bfloat162float(ld_global_ca_bf16(&k_ptr[0]));
        k1 = __bfloat162float(ld_global_ca_bf16(&k_ptr[1]));
        k2 = __bfloat162float(ld_global_ca_bf16(&k_ptr[2]));
        k3 = __bfloat162float(ld_global_ca_bf16(&k_ptr[3]));
        k4 = __bfloat162float(ld_global_ca_bf16(&k_ptr[4]));
        k5 = __bfloat162float(ld_global_ca_bf16(&k_ptr[5]));
        k6 = __bfloat162float(ld_global_ca_bf16(&k_ptr[6]));
        k7 = __bfloat162float(ld_global_ca_bf16(&k_ptr[7]));
        vu_packed = make_uint4(
            pack_bf16x2(ld_global_ca_bf16(&v_ptr[0]), ld_global_ca_bf16(&v_ptr[1])),
            pack_bf16x2(ld_global_ca_bf16(&v_ptr[2]), ld_global_ca_bf16(&v_ptr[3])),
            pack_bf16x2(ld_global_ca_bf16(&v_ptr[4]), ld_global_ca_bf16(&v_ptr[5])),
            pack_bf16x2(ld_global_ca_bf16(&v_ptr[6]), ld_global_ca_bf16(&v_ptr[7])));
    }

    if (use_qk_l2norm) {
        const float q_sq = halfwarp_reduce_sum(
            fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, fmaf(q3, q3,
            fmaf(q4, q4, fmaf(q5, q5, fmaf(q6, q6, q7 * q7))))))));
        const float k_sq = halfwarp_reduce_sum(
            fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, fmaf(k3, k3,
            fmaf(k4, k4, fmaf(k5, k5, fmaf(k6, k6, k7 * k7))))))));
        const float q_inv = fast_rsqrt_f32(q_sq + kGdnL2Eps) * scale;
        const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;
        q4 *= q_inv; q5 *= q_inv; q6 *= q_inv; q7 *= q_inv;
        k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
        k4 *= k_inv; k5 *= k_inv; k6 *= k_inv; k7 *= k_inv;
    } else {
        q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;
        q4 *= scale; q5 *= scale; q6 *= scale; q7 *= scale;
    }

    float decay = 0.0f, beta = 0.0f;
    if (hl == 0) {
        const std::int64_t ba_base = static_cast<std::int64_t>(b) * ba_stride;
        const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + h_v]));
        const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]));
        fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, decay, beta);
    }
    const int src_lane = threadIdx.x & 16;
    decay = __shfl_sync(0xffffffffu, decay, src_lane);
    beta = __shfl_sync(0xffffffffu, beta, src_lane);

    __shared__ __align__(16) float smem_core[kGdnHeadDim];
    const std::uint32_t v_u32[4] = {vu_packed.x, vu_packed.y, vu_packed.z, vu_packed.w};

    // Software-pipelined streaming update over all 8 assigned V-rows (1-row lookahead
    // keeps REG <= 64 -> 4 CTAs/SM = 64 active half-warps/SM on B=32 & B=64!).
    #pragma unroll 1
    for (int r = 0; r < kRowsPerHW; ++r) {
        float8_v cur = s_cur;
        if (r + 1 < kRowsPerHW) {
            s_cur = load_row(v0 + r + 1);
        }
        const float2 vp = bf16x2_to_f2_fast(v_u32[r >> 1]);
        const float v_val = (r & 1) ? vp.y : vp.x;

        cur.a0 *= decay; cur.a1 *= decay; cur.a2 *= decay; cur.a3 *= decay;
        cur.a4 *= decay; cur.a5 *= decay; cur.a6 *= decay; cur.a7 *= decay;

        const float kv_mem = halfwarp_reduce_sum(
            fmaf(cur.a0, k0, fmaf(cur.a1, k1, fmaf(cur.a2, k2, fmaf(cur.a3, k3,
            fmaf(cur.a4, k4, fmaf(cur.a5, k5, fmaf(cur.a6, k6, cur.a7 * k7))))))));
        const float delta = (v_val - kv_mem) * beta;

        cur.a0 = fmaf(delta, k0, cur.a0); cur.a1 = fmaf(delta, k1, cur.a1);
        cur.a2 = fmaf(delta, k2, cur.a2); cur.a3 = fmaf(delta, k3, cur.a3);
        cur.a4 = fmaf(delta, k4, cur.a4); cur.a5 = fmaf(delta, k5, cur.a5);
        cur.a6 = fmaf(delta, k6, cur.a6); cur.a7 = fmaf(delta, k7, cur.a7);

        float* state_ptr = ssm_state + head_base_off + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim;
        if (state_aligned32) {
            st_global_na_efl2_v8_f32(state_ptr, cur);
        } else {
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                            make_float4(cur.a0, cur.a1, cur.a2, cur.a3));
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                            make_float4(cur.a4, cur.a5, cur.a6, cur.a7));
        }

        const float out_v = halfwarp_reduce_sum(
            fmaf(cur.a0, q0, fmaf(cur.a1, q1, fmaf(cur.a2, q2, fmaf(cur.a3, q3,
            fmaf(cur.a4, q4, fmaf(cur.a5, q5, fmaf(cur.a6, q6, cur.a7 * q7))))))));
        if (hl == 0) {
            smem_core[v0 + r] = out_v;
        }
    }
    __syncthreads();

    // ONE barrier total! Warp 0 computes exact 8x16-row tree reduction (100% bit-exact
    // to VSplits=8 & verify_multistep!) + vectorized 32-lane RMSNorm+sigmoid -> BF16 out_gated.
    if (threadIdx.x >= 32) {
        gdn_pdl_trigger_launch();
        return;
    }

    float my_blk_sq = 0.0f;
    if (threadIdx.x < 8) {
        const float4* cp = reinterpret_cast<const float4*>(&smem_core[threadIdx.x * 16]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 cv = cp[i];
            my_blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, my_blk_sq))));
        }
    }
    const float p0 = __shfl_sync(0xffffffffu, my_blk_sq, 0);
    const float p1 = __shfl_sync(0xffffffffu, my_blk_sq, 1);
    const float p2 = __shfl_sync(0xffffffffu, my_blk_sq, 2);
    const float p3 = __shfl_sync(0xffffffffu, my_blk_sq, 3);
    const float p4 = __shfl_sync(0xffffffffu, my_blk_sq, 4);
    const float p5 = __shfl_sync(0xffffffffu, my_blk_sq, 5);
    const float p6 = __shfl_sync(0xffffffffu, my_blk_sq, 6);
    const float p7 = __shfl_sync(0xffffffffu, my_blk_sq, 7);
    const float total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
    const float inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

    const int d4 = threadIdx.x * 4;
    const float4 cv = reinterpret_cast<const float4*>(smem_core)[threadIdx.x];
    const __nv_bfloat16* z_row = z + static_cast<std::int64_t>(b) * z_row_stride + h_v * kGdnHeadDim + d4;
    __nv_bfloat16* out_row = out_gated + static_cast<std::int64_t>(head_global) * kGdnHeadDim + d4;
    const bool vec8_ok =
        ((reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z_row) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out_row) & 7u) == 0u);
    if (vec8_ok) {
        const uint2 wu = smem_nw[threadIdx.x];
        const uint2 zu = ld_global_en_u2_v(z_row);
        const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
        const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
        const std::uint32_t o01 = pack_f32x2_to_bf16x2(
            cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
            cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
        const std::uint32_t o23 = pack_f32x2_to_bf16x2(
            cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
            cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
        st_global_u2(out_row, make_uint2(o01, o23));
    } else {
        out_row[0] = __float2bfloat16_rn(cv.x * inv * __bfloat162float(norm_weight[d4 + 0]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[0]))));
        out_row[1] = __float2bfloat16_rn(cv.y * inv * __bfloat162float(norm_weight[d4 + 1]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[1]))));
        out_row[2] = __float2bfloat16_rn(cv.z * inv * __bfloat162float(norm_weight[d4 + 2]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[2]))));
        out_row[3] = __float2bfloat16_rn(cv.w * inv * __bfloat162float(norm_weight[d4 + 3]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[3]))));
    }
    gdn_pdl_trigger_launch();
}

// ============================================================================
// 3b-split. gdn_recurrent_decode_fused_norm_vsplit_kernel<VSplits>
//           小批量（B=1..3）：VSplits=4（B=1 时每批 128 个线程块，单批调度完成）
//           或 VSplits=2（B=2..3 时每批 64 个线程块，单批调度完成），每块 256 线程，
//           100% bit-exact 8x16-row partial_sq reduction + single-barrier
//           Warp-0 vectorized epilogue!
// ============================================================================
template <int VSplits>
__global__ __launch_bounds__(256, 4) void gdn_recurrent_decode_fused_norm_vsplit_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int batch_size,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    static_assert(VSplits == 2 || VSplits == 4, "VSplits must be 2 or 4");
    constexpr int kRowsPerBlock = kGdnHeadDim / VSplits; // 64 or 32
    constexpr int kHalfWarps = 16;                       // 256 / 16
    constexpr int kRowsPerHW = kRowsPerBlock / kHalfWarps; // 4 or 2
    constexpr int kChunks16 = kRowsPerBlock / 16;        // 4 or 2

    const int b = blockIdx.y;
    if (b >= batch_size) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t slot = ld_global_en_s32(&ssm_state_indices[b]);
    if (slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int h_v = blockIdx.x / VSplits;
    const int v_split = blockIdx.x % VSplits;
    const int hw_id = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = hl * 8;
    const int v_base = v_split * kRowsPerBlock;
    const int v0 = v_base + hw_id * kRowsPerHW;
    const int head_global = b * kGdnNumVHeads + h_v;
    const std::int64_t head_base_off =
        static_cast<std::int64_t>(slot) * slot_stride +
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);

    auto load_row = [&](int v_row) -> float8_v {
        const float* p = ssm_state + head_base_off + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };
    auto load_row_pdl = load_row;

    // SM120 核函数提前启动重叠：等待前序信号前先预取不可变权重（a_log、dt_bias、norm_weight）
    // 以及前 2 行互不重叠的初始 SSM 状态（256 位绕过 L1、允许 L2 提前回收的读取指令）。
    // 等待信号前严禁读取 conv_qkv。
    __shared__ __align__(8) uint2 smem_nw[32];
    const bool nw_aligned8 = (reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u;
    if (threadIdx.x < 32 && nw_aligned8) {
        smem_nw[threadIdx.x] = ld_global_nc_u2_v(&norm_weight[threadIdx.x * 4]);
    }
    const float a_log_val = (hl == 0) ? __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v])) : 0.0f;
    const float dt_bias_val = (hl == 0) ? __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v])) : 0.0f;

    float8_v s_cur = load_row_pdl(v0 + 0);

    gdn_pdl_wait_primary();

    const __nv_bfloat16* qkv_b = mixed_qkv + static_cast<std::int64_t>(b) * kGdnConvDim;
    const __nv_bfloat16* q_ptr = qkv_b + h_qk * kGdnHeadDim + k_base;
    const __nv_bfloat16* k_ptr = qkv_b + kGdnQDim + h_qk * kGdnHeadDim + k_base;
    const __nv_bfloat16* v_ptr = qkv_b + kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v0;
    const bool qkv_aligned16 = (reinterpret_cast<std::uintptr_t>(mixed_qkv) & 15u) == 0u;

    float q0, q1, q2, q3, q4, q5, q6, q7;
    float k0, k1, k2, k3, k4, k5, k6, k7;
    uint2 vu_packed = make_uint2(0u, 0u);
    if (qkv_aligned16) {
        const uint4 qu = ld_global_en_u4_v(reinterpret_cast<const uint4*>(q_ptr));
        const uint4 ku = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr));
        const float2 q01 = bf16x2_to_f2_fast(qu.x), q23 = bf16x2_to_f2_fast(qu.y);
        const float2 q45 = bf16x2_to_f2_fast(qu.z), q67 = bf16x2_to_f2_fast(qu.w);
        const float2 k01 = bf16x2_to_f2_fast(ku.x), k23 = bf16x2_to_f2_fast(ku.y);
        const float2 k45 = bf16x2_to_f2_fast(ku.z), k67 = bf16x2_to_f2_fast(ku.w);
        q0 = q01.x; q1 = q01.y; q2 = q23.x; q3 = q23.y;
        q4 = q45.x; q5 = q45.y; q6 = q67.x; q7 = q67.y;
        k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
        k4 = k45.x; k5 = k45.y; k6 = k67.x; k7 = k67.y;
        if constexpr (kRowsPerHW == 2) {
            vu_packed.x = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(v_ptr));
        } else {
            vu_packed = ld_global_en_u2_v(v_ptr);
        }
    } else {
        q0 = __bfloat162float(ld_global_ca_bf16(&q_ptr[0]));
        q1 = __bfloat162float(ld_global_ca_bf16(&q_ptr[1]));
        q2 = __bfloat162float(ld_global_ca_bf16(&q_ptr[2]));
        q3 = __bfloat162float(ld_global_ca_bf16(&q_ptr[3]));
        q4 = __bfloat162float(ld_global_ca_bf16(&q_ptr[4]));
        q5 = __bfloat162float(ld_global_ca_bf16(&q_ptr[5]));
        q6 = __bfloat162float(ld_global_ca_bf16(&q_ptr[6]));
        q7 = __bfloat162float(ld_global_ca_bf16(&q_ptr[7]));
        k0 = __bfloat162float(ld_global_ca_bf16(&k_ptr[0]));
        k1 = __bfloat162float(ld_global_ca_bf16(&k_ptr[1]));
        k2 = __bfloat162float(ld_global_ca_bf16(&k_ptr[2]));
        k3 = __bfloat162float(ld_global_ca_bf16(&k_ptr[3]));
        k4 = __bfloat162float(ld_global_ca_bf16(&k_ptr[4]));
        k5 = __bfloat162float(ld_global_ca_bf16(&k_ptr[5]));
        k6 = __bfloat162float(ld_global_ca_bf16(&k_ptr[6]));
        k7 = __bfloat162float(ld_global_ca_bf16(&k_ptr[7]));
        vu_packed.x = pack_bf16x2(ld_global_ca_bf16(&v_ptr[0]), ld_global_ca_bf16(&v_ptr[1]));
        if constexpr (kRowsPerHW == 4) {
            vu_packed.y = pack_bf16x2(ld_global_ca_bf16(&v_ptr[2]), ld_global_ca_bf16(&v_ptr[3]));
        }
    }

    if (use_qk_l2norm) {
        const float q_sq = halfwarp_reduce_sum(
            fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, fmaf(q3, q3,
            fmaf(q4, q4, fmaf(q5, q5, fmaf(q6, q6, q7 * q7))))))));
        const float k_sq = halfwarp_reduce_sum(
            fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, fmaf(k3, k3,
            fmaf(k4, k4, fmaf(k5, k5, fmaf(k6, k6, k7 * k7))))))));
        const float q_inv = fast_rsqrt_f32(q_sq + kGdnL2Eps) * scale;
        const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;
        q4 *= q_inv; q5 *= q_inv; q6 *= q_inv; q7 *= q_inv;
        k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
        k4 *= k_inv; k5 *= k_inv; k6 *= k_inv; k7 *= k_inv;
    } else {
        q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;
        q4 *= scale; q5 *= scale; q6 *= scale; q7 *= scale;
    }

    float decay = 0.0f, beta = 0.0f;
    if (hl == 0) {
        const std::int64_t ba_base = static_cast<std::int64_t>(b) * ba_stride;
        const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + h_v]));
        const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]));
        fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, decay, beta);
    }
    const int src_lane = threadIdx.x & 16;
    decay = __shfl_sync(0xffffffffu, decay, src_lane);
    beta = __shfl_sync(0xffffffffu, beta, src_lane);

    __shared__ __align__(16) float smem_core[kRowsPerBlock];

    #pragma unroll 1
    for (int r = 0; r < kRowsPerHW; ++r) {
        float8_v cur = s_cur;
        if (r + 1 < kRowsPerHW) {
            s_cur = load_row(v0 + r + 1);
        }
        const std::uint32_t v_word = (r < 2) ? vu_packed.x : vu_packed.y;
        const float2 vp = bf16x2_to_f2_fast(v_word);
        const float v_val = (r & 1) ? vp.y : vp.x;

        cur.a0 *= decay; cur.a1 *= decay; cur.a2 *= decay; cur.a3 *= decay;
        cur.a4 *= decay; cur.a5 *= decay; cur.a6 *= decay; cur.a7 *= decay;

        const float kv_mem = halfwarp_reduce_sum(
            fmaf(cur.a0, k0, fmaf(cur.a1, k1, fmaf(cur.a2, k2, fmaf(cur.a3, k3,
            fmaf(cur.a4, k4, fmaf(cur.a5, k5, fmaf(cur.a6, k6, cur.a7 * k7))))))));
        const float delta = (v_val - kv_mem) * beta;

        cur.a0 = fmaf(delta, k0, cur.a0); cur.a1 = fmaf(delta, k1, cur.a1);
        cur.a2 = fmaf(delta, k2, cur.a2); cur.a3 = fmaf(delta, k3, cur.a3);
        cur.a4 = fmaf(delta, k4, cur.a4); cur.a5 = fmaf(delta, k5, cur.a5);
        cur.a6 = fmaf(delta, k6, cur.a6); cur.a7 = fmaf(delta, k7, cur.a7);

        float* state_ptr = ssm_state + head_base_off + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim;
        if (state_aligned32) {
            if constexpr (VSplits <= 2) {
                st_global_na_efl2_v8_f32(state_ptr, cur);
            } else {
                st_global_na_v8_f32(state_ptr, cur);
            }
        } else {
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                            make_float4(cur.a0, cur.a1, cur.a2, cur.a3));
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                            make_float4(cur.a4, cur.a5, cur.a6, cur.a7));
        }

        const float out_v = halfwarp_reduce_sum(
            fmaf(cur.a0, q0, fmaf(cur.a1, q1, fmaf(cur.a2, q2, fmaf(cur.a3, q3,
            fmaf(cur.a4, q4, fmaf(cur.a5, q5, fmaf(cur.a6, q6, cur.a7 * q7))))))));
        if (hl == 0) {
            smem_core[hw_id * kRowsPerHW + r] = out_v;
        }
    }
    __syncthreads();

    if (threadIdx.x >= 32) {
        gdn_pdl_trigger_launch();
        return;
    }

    float* core_head = core_fp32_scratch + static_cast<std::int64_t>(head_global) * kGdnHeadDim;
    const bool core_aligned16 = (reinterpret_cast<std::uintptr_t>(core_fp32_scratch) & 15u) == 0u;
    const bool psq_aligned16 = (reinterpret_cast<std::uintptr_t>(partial_sq_scratch) & 15u) == 0u;

    int is_last_i = 0;
    float inv = 0.0f;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int c = 0; c < kChunks16; ++c) {
            float blk_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = reinterpret_cast<const float4*>(&smem_core[c * 16 + i * 4])[0];
                if (core_aligned16) {
                    st_global_cg_f4(reinterpret_cast<float4*>(&core_head[v_base + c * 16 + i * 4]), cv);
                } else {
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 0], cv.x);
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 1], cv.y);
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 2], cv.z);
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 3], cv.w);
                }
                blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, blk_sq))));
            }
            st_global_cg_f32(&partial_sq_scratch[head_global * 8 + v_split * kChunks16 + c], blk_sq);
        }
        const std::int32_t prev = atomic_add_acq_rel_gpu_s32(&done_count[head_global], 1);
        is_last_i = (prev == VSplits - 1) ? 1 : 0;
        if (is_last_i) {
            st_global_cg_s32(&done_count[head_global], 0);
            const float* psq_ptr = partial_sq_scratch + head_global * 8;
            float total_sq = 0.0f;
            if (psq_aligned16) {
                const float4 p0 = ld_global_cg_f4(reinterpret_cast<const float4*>(psq_ptr + 0));
                const float4 p1 = ld_global_cg_f4(reinterpret_cast<const float4*>(psq_ptr + 4));
                total_sq = (((p0.x + p0.y) + p0.z) + p0.w) + (((p1.x + p1.y) + p1.z) + p1.w);
            } else {
                const float p0 = ld_global_cg_f32(psq_ptr + 0);
                const float p1 = ld_global_cg_f32(psq_ptr + 1);
                const float p2 = ld_global_cg_f32(psq_ptr + 2);
                const float p3 = ld_global_cg_f32(psq_ptr + 3);
                const float p4 = ld_global_cg_f32(psq_ptr + 4);
                const float p5 = ld_global_cg_f32(psq_ptr + 5);
                const float p6 = ld_global_cg_f32(psq_ptr + 6);
                const float p7 = ld_global_cg_f32(psq_ptr + 7);
                total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
            }
            inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);
        }
    }
    is_last_i = __shfl_sync(0xffffffffu, is_last_i, 0);
    if (!is_last_i) {
        gdn_pdl_trigger_launch();
        return;
    }
    inv = __shfl_sync(0xffffffffu, inv, 0);

    const int d4 = threadIdx.x * 4;
    const __nv_bfloat16* z_row = z + static_cast<std::int64_t>(b) * z_row_stride + h_v * kGdnHeadDim + d4;
    __nv_bfloat16* out_row = out_gated + static_cast<std::int64_t>(head_global) * kGdnHeadDim + d4;
    const float4 cv = core_aligned16
        ? ld_global_cg_f4(reinterpret_cast<const float4*>(&core_head[d4]))
        : make_float4(ld_global_cg_f32(&core_head[d4 + 0]), ld_global_cg_f32(&core_head[d4 + 1]),
                      ld_global_cg_f32(&core_head[d4 + 2]), ld_global_cg_f32(&core_head[d4 + 3]));
    const bool vec8_ok =
        ((reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z_row) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out_row) & 7u) == 0u);
    if (vec8_ok) {
        const uint2 wu = smem_nw[threadIdx.x];
        const uint2 zu = ld_global_en_u2_v(z_row);
        const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
        const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
        const std::uint32_t o01 = pack_f32x2_to_bf16x2(
            cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
            cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
        const std::uint32_t o23 = pack_f32x2_to_bf16x2(
            cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
            cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
        st_global_u2(out_row, make_uint2(o01, o23));
    } else {
        out_row[0] = __float2bfloat16_rn(cv.x * inv * __bfloat162float(norm_weight[d4 + 0]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[0]))));
        out_row[1] = __float2bfloat16_rn(cv.y * inv * __bfloat162float(norm_weight[d4 + 1]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[1]))));
        out_row[2] = __float2bfloat16_rn(cv.z * inv * __bfloat162float(norm_weight[d4 + 2]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[2]))));
        out_row[3] = __float2bfloat16_rn(cv.w * inv * __bfloat162float(norm_weight[d4 + 3]) *
                                         fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[3]))));
    }
    gdn_pdl_trigger_launch();
}

// ============================================================================
// 3b-fused. gdn_decode_fused_conv_ssm_norm_cluster_kernel<VSplits, BlockThreads>
//           & gdn_decode_fused_conv_ssm_norm_single_cta_kernel
//           SM120 Single-kernel AR decode (B=1..64): fuses vectorized 4-ch
//           conv1d(Q,K,V) + SiLU + L2-norm + g/beta + FP32 SSM update +
//           RMSNorm * sigmoid(z) -> out_gated!
//           - Vectorized 4-ch conv1d: 1x uint2 qkv + 2x uint4 conv_weight +
//             3x uint2 conv_state (both contiguous [slot, 8192, 3] and
//             transposed [slot, 3, 8192]) with PRMT shift + HMUL2.BF16 exact
//             rounding + CALL-free exact inline SiLU + coalesced 4-ch uint2
//             conv_state writeback (clean scalar fallback for arbitrary layout).
//           - SM120 Cluster DSMEM (ClusterSize = 2 * VSplits per (b, h_qk)):
//             * ZERO core_fp32_scratch / partial_sq_scratch global traffic!
//             * ZERO global done_count atomics, ZERO MEMBAR/CCTL.IVALL!
//             * Each CTA owns 1 V-head slice (kRowsPerBlock = 128 / VSplits),
//               exchanges only VSplits peer floats via cluster DSMEM (hiding
//               cluster barrier behind z prefetch!), writes its OWN disjoint
//               out_gated slice in parallel, emits early launch release, then flushes
//               ssm_state (deferred when kRowsPerHW <= 2) & conv_state[V]
//               (+ rank 0 flushes conv_state[Q/K] 100% WAR-race-free!).
//           - 0-ULP bit-exact conv_state, strict IEEE FP32 SSM state,
//             STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.
// ============================================================================
__device__ __forceinline__ __nv_bfloat16 gdn_conv1d_step_1ch_exact(
    const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ qkv_b,
    std::int64_t conv_slot_off,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    int c,
    __nv_bfloat16& out_t0,
    __nv_bfloat16& out_t1,
    __nv_bfloat16& out_t2) {
    const std::int64_t sb = conv_slot_off + static_cast<std::int64_t>(c) * ch_stride;
    const __nv_bfloat16 h0 = ld_global_en_bf16_v(&conv_state[sb + 0 * tap_stride]);
    const __nv_bfloat16 h1 = ld_global_en_bf16_v(&conv_state[sb + 1 * tap_stride]);
    const __nv_bfloat16 h2 = ld_global_en_bf16_v(&conv_state[sb + 2 * tap_stride]);
    const __nv_bfloat16 x = ld_global_en_bf16_v(&qkv_b[c]);
    const std::int64_t wb = static_cast<std::int64_t>(c) * kGdnConvKernel;
    const __nv_bfloat16 w0 = ld_global_nc_bf16_v(&conv_weight[wb + 0]);
    const __nv_bfloat16 w1 = ld_global_nc_bf16_v(&conv_weight[wb + 1]);
    const __nv_bfloat16 w2 = ld_global_nc_bf16_v(&conv_weight[wb + 2]);
    const __nv_bfloat16 w3 = ld_global_nc_bf16_v(&conv_weight[wb + 3]);
    const float p0 = __bfloat162float(__hmul(h0, w0));
    const float p1 = __bfloat162float(__hmul(h1, w1));
    const float p2 = __bfloat162float(__hmul(h2, w2));
    const float p3 = __bfloat162float(__hmul(x, w3));
    const float acc = ((p0 + p1) + p2) + p3;
    out_t0 = h1;
    out_t1 = h2;
    out_t2 = x;
    return __float2bfloat16_rn(exact_inline_silu_f32(acc));
}

__device__ __forceinline__ void gdn_conv1d_store_1ch(
    __nv_bfloat16* __restrict__ conv_state,
    std::int64_t conv_slot_off,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    int c,
    __nv_bfloat16 t0,
    __nv_bfloat16 t1,
    __nv_bfloat16 t2) {
    const std::int64_t sb = conv_slot_off + static_cast<std::int64_t>(c) * ch_stride;
    conv_state[sb + 0 * tap_stride] = t0;
    conv_state[sb + 1 * tap_stride] = t1;
    conv_state[sb + 2 * tap_stride] = t2;
}

// Vectorized 4-channel causal conv1d step (c0 must be a multiple of 4; 0-ULP bit-exact to
// gdn_conv1d_decode_kernel). Uses 64-bit uint2 loads for qkv & conv_state + 128-bit uint4
// loads for conv_weight, sequencing pair 0..1 then pair 2..3 to keep register pressure low.
// conv_mode: 1 = contiguous [slot, 8192, 3] 8B-aligned, 2 = transposed [slot, 3, 8192] 8B-aligned,
//            0 = arbitrary unaligned/strided scalar fallback.
__device__ __forceinline__ float4 gdn_conv1d_step_4ch_exact(
    const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ qkv_b,
    std::int64_t conv_slot_off,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    int conv_mode,
    int c0,
    uint2& ns0,
    uint2& ns1,
    uint2& ns2) {
    if (conv_mode == 1) {
        const __nv_bfloat16* cs_ptr =
            conv_state + conv_slot_off + static_cast<std::int64_t>(c0) * kGdnConvHist;
        const uint2 s0 = ld_global_en_u2_v(cs_ptr + 0);
        const uint2 s1 = ld_global_en_u2_v(cs_ptr + 4);
        const uint2 s2 = ld_global_en_u2_v(cs_ptr + 8);
        const uint2 xp = ld_global_en_u2_v(qkv_b + c0);
        const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::int64_t>(c0) * kGdnConvKernel;
        const uint4 w01 = ld_global_nc_u4(w_ptr + 0);
        const uint4 w23 = ld_global_nc_u4(w_ptr + 8);

        const std::uint32_t h2x_0 = __byte_perm(s0.y, xp.x, 0x5410u);
        const std::uint32_t h01_1 = __byte_perm(s0.y, s1.x, 0x5432u);
        const std::uint32_t h2x_1 = __byte_perm(s1.x, xp.x, 0x7632u);
        const float2 p0a = bf16x2_to_f2_fast(bf16x2_mul_u32(s0.x, w01.x));
        const float2 p0b = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_0, w01.y));
        const float2 p1a = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_1, w01.z));
        const float2 p1b = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_1, w01.w));
        const float2 f01 = bf16x2_to_f2_fast(pack_f32x2_to_bf16x2(
            exact_inline_silu_f32(((p0a.x + p0a.y) + p0b.x) + p0b.y),
            exact_inline_silu_f32(((p1a.x + p1a.y) + p1b.x) + p1b.y)));

        const std::uint32_t h2x_2 = __byte_perm(s2.x, xp.y, 0x5410u);
        const std::uint32_t h01_3 = __byte_perm(s2.x, s2.y, 0x5432u);
        const std::uint32_t h2x_3 = __byte_perm(s2.y, xp.y, 0x7632u);
        const float2 p2a = bf16x2_to_f2_fast(bf16x2_mul_u32(s1.y, w23.x));
        const float2 p2b = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_2, w23.y));
        const float2 p3a = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_3, w23.z));
        const float2 p3b = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_3, w23.w));
        const float2 f23 = bf16x2_to_f2_fast(pack_f32x2_to_bf16x2(
            exact_inline_silu_f32(((p2a.x + p2a.y) + p2b.x) + p2b.y),
            exact_inline_silu_f32(((p3a.x + p3a.y) + p3b.x) + p3b.y)));

        ns0 = make_uint2(__byte_perm(s0.x, s0.y, 0x5432u),
                         __byte_perm(xp.x, s1.x, 0x5410u));
        ns1 = make_uint2(h2x_1,
                         __byte_perm(s1.y, s2.x, 0x5432u));
        ns2 = make_uint2(__byte_perm(xp.y, s2.y, 0x5410u),
                         h2x_3);
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    }

    if (conv_mode == 2) {
        const __nv_bfloat16* cs_ptr = conv_state + conv_slot_off + c0;
        const uint2 h0u = ld_global_en_u2_v(cs_ptr + 0 * tap_stride);
        const uint2 h1u = ld_global_en_u2_v(cs_ptr + 1 * tap_stride);
        const uint2 h2u = ld_global_en_u2_v(cs_ptr + 2 * tap_stride);
        const uint2 xp = ld_global_en_u2_v(qkv_b + c0);
        const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::int64_t>(c0) * kGdnConvKernel;
        const uint4 w01 = ld_global_nc_u4(w_ptr + 0);
        const uint4 w23 = ld_global_nc_u4(w_ptr + 8);

        ns0 = h1u;
        ns1 = h2u;
        ns2 = xp;

        const float2 p0a = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h0u.x, h1u.x, 0x5410u), w01.x));
        const float2 p0b = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h2u.x, xp.x, 0x5410u), w01.y));
        const float2 p1a = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h0u.x, h1u.x, 0x7632u), w01.z));
        const float2 p1b = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h2u.x, xp.x, 0x7632u), w01.w));
        const float2 f01 = bf16x2_to_f2_fast(pack_f32x2_to_bf16x2(
            exact_inline_silu_f32(((p0a.x + p0a.y) + p0b.x) + p0b.y),
            exact_inline_silu_f32(((p1a.x + p1a.y) + p1b.x) + p1b.y)));

        const float2 p2a = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h0u.y, h1u.y, 0x5410u), w23.x));
        const float2 p2b = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h2u.y, xp.y, 0x5410u), w23.y));
        const float2 p3a = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h0u.y, h1u.y, 0x7632u), w23.z));
        const float2 p3b = bf16x2_to_f2_fast(bf16x2_mul_u32(__byte_perm(h2u.y, xp.y, 0x7632u), w23.w));
        const float2 f23 = bf16x2_to_f2_fast(pack_f32x2_to_bf16x2(
            exact_inline_silu_f32(((p2a.x + p2a.y) + p2b.x) + p2b.y),
            exact_inline_silu_f32(((p3a.x + p3a.y) + p3b.x) + p3b.y)));
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    }

    __nv_bfloat16 t0_0, t1_0, t2_0, t0_1, t1_1, t2_1, t0_2, t1_2, t2_2, t0_3, t1_3, t2_3;
    const __nv_bfloat16 y0 = gdn_conv1d_step_1ch_exact(
        conv_state, conv_weight, qkv_b, conv_slot_off, ch_stride, tap_stride, c0 + 0, t0_0, t1_0, t2_0);
    const __nv_bfloat16 y1 = gdn_conv1d_step_1ch_exact(
        conv_state, conv_weight, qkv_b, conv_slot_off, ch_stride, tap_stride, c0 + 1, t0_1, t1_1, t2_1);
    const __nv_bfloat16 y2 = gdn_conv1d_step_1ch_exact(
        conv_state, conv_weight, qkv_b, conv_slot_off, ch_stride, tap_stride, c0 + 2, t0_2, t1_2, t2_2);
    const __nv_bfloat16 y3 = gdn_conv1d_step_1ch_exact(
        conv_state, conv_weight, qkv_b, conv_slot_off, ch_stride, tap_stride, c0 + 3, t0_3, t1_3, t2_3);
    ns0 = make_uint2(pack_bf16x2(t0_0, t1_0), pack_bf16x2(t2_0, t0_1));
    ns1 = make_uint2(pack_bf16x2(t1_1, t2_1), pack_bf16x2(t0_2, t1_2));
    ns2 = make_uint2(pack_bf16x2(t2_2, t0_3), pack_bf16x2(t1_3, t2_3));
    return make_float4(__bfloat162float(y0), __bfloat162float(y1),
                       __bfloat162float(y2), __bfloat162float(y3));
}

__device__ __forceinline__ void gdn_conv1d_store_4ch(
    __nv_bfloat16* __restrict__ conv_state,
    std::int64_t conv_slot_off,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    int conv_mode,
    int c0,
    uint2 ns0,
    uint2 ns1,
    uint2 ns2) {
    if (conv_mode == 1) {
        __nv_bfloat16* p =
            conv_state + conv_slot_off + static_cast<std::int64_t>(c0) * kGdnConvHist;
        st_global_u2(p + 0, ns0);
        st_global_u2(p + 4, ns1);
        st_global_u2(p + 8, ns2);
        return;
    }
    if (conv_mode == 2) {
        __nv_bfloat16* p = conv_state + conv_slot_off + c0;
        st_global_u2(p + 0 * tap_stride, ns0);
        st_global_u2(p + 1 * tap_stride, ns1);
        st_global_u2(p + 2 * tap_stride, ns2);
        return;
    }
    auto lo16 = [](std::uint32_t u) -> __nv_bfloat16 {
        return __ushort_as_bfloat16(static_cast<std::uint16_t>(u & 0xffffu));
    };
    auto hi16 = [](std::uint32_t u) -> __nv_bfloat16 {
        return __ushort_as_bfloat16(static_cast<std::uint16_t>(u >> 16));
    };
    gdn_conv1d_store_1ch(conv_state, conv_slot_off, ch_stride, tap_stride, c0 + 0,
                         lo16(ns0.x), hi16(ns0.x), lo16(ns0.y));
    gdn_conv1d_store_1ch(conv_state, conv_slot_off, ch_stride, tap_stride, c0 + 1,
                         hi16(ns0.y), lo16(ns1.x), hi16(ns1.x));
    gdn_conv1d_store_1ch(conv_state, conv_slot_off, ch_stride, tap_stride, c0 + 2,
                         lo16(ns1.y), hi16(ns1.y), lo16(ns2.x));
    gdn_conv1d_store_1ch(conv_state, conv_slot_off, ch_stride, tap_stride, c0 + 3,
                         hi16(ns2.x), lo16(ns2.y), hi16(ns2.y));
}

template <int VSplits, int BlockThreads>
__global__ __cluster_dims__(2 * VSplits, 1, 1)
__launch_bounds__(BlockThreads, (BlockThreads == 128 ? 6 : 4))
void gdn_decode_fused_conv_ssm_norm_cluster_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ conv_state_indices,
    const std::int32_t* __restrict__ ssm_state_indices,
    __nv_bfloat16* __restrict__ out_gated,
    int batch_size,
    std::int64_t qkvz_stride,
    std::int64_t ba_stride,
    std::int64_t conv_slot_stride,
    std::int64_t conv_ch_stride,
    std::int64_t conv_tap_stride,
    std::int64_t ssm_slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    static_assert(VSplits == 1 || VSplits == 2 || VSplits == 4 || VSplits == 8,
                  "VSplits must be 1, 2, 4, or 8");
    static_assert(BlockThreads == 128 || BlockThreads == 256,
                  "BlockThreads must be 128 or 256");
    constexpr int kClusterSize = 2 * VSplits;
    constexpr int kRowsPerBlock = kGdnHeadDim / VSplits; // 128, 64, 32, 16
    constexpr int kHalfWarps = BlockThreads / 16;        // 16 or 8
    constexpr int kRowsPerHW = kRowsPerBlock / kHalfWarps; // 8, 4, 2, 2
    constexpr int kVec4PerBlock = kRowsPerBlock / 4;     // 32, 16, 8, 4
    constexpr int kChunks16 = kRowsPerBlock / 16;        // 8, 4, 2, 1
    constexpr bool kDeferSsmStore = (kRowsPerHW <= 2);

    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch_size) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t conv_slot = ld_global_en_s32(&conv_state_indices[b]);
    const std::int32_t ssm_slot =
        (ssm_state_indices != nullptr) ? ld_global_en_s32(&ssm_state_indices[b]) : conv_slot;
    if (conv_slot < 0 || ssm_slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    cg::cluster_group cluster = cg::this_cluster();
    const int h_qk = static_cast<int>(blockIdx.x) / kClusterSize;
    const int rank = static_cast<int>(blockIdx.x) % kClusterSize;
    const int hv_loc = rank / VSplits;       // 0 or 1
    const int v_split = rank % VSplits;      // 0..VSplits-1
    const int h_v = h_qk * kGdnGroupRatio + hv_loc;
    const int head_global = b * kGdnNumVHeads + h_v;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;            // 0..7 (or 0..3)
    const int lane_id = tid & 31;
    const int hw_id = tid >> 4;              // 0..15 (or 0..7)
    const int hl = tid & 15;                 // 0..15
    const int k_base = hl * 8;
    const int v_base = v_split * kRowsPerBlock;
    const int v0 = v_base + hw_id * kRowsPerHW;

    const std::int64_t conv_slot_off = static_cast<std::int64_t>(conv_slot) * conv_slot_stride;
    const std::int64_t ssm_head_base =
        static_cast<std::int64_t>(ssm_slot) * ssm_slot_stride +
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((ssm_slot_stride & 7) == 0);

    auto load_ssm_row = [&](int v_row) -> float8_v {
        const float* p = ssm_state + ssm_head_base + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };

    __shared__ __align__(8) uint2 smem_nw[kVec4PerBlock];
    __shared__ __align__(16) float smem_q[kGdnHeadDim];
    __shared__ __align__(16) float smem_k[kGdnHeadDim];
    __shared__ __align__(16) float smem_v[kRowsPerBlock];
    __shared__ __align__(16) float smem_core[kRowsPerBlock];
    __shared__ __align__(8) uint2 smem_qk_cs[2][32][3];
    __shared__ __align__(8) uint2 smem_v_cs[kVec4PerBlock][3];
    __shared__ float smem_decay;
    __shared__ float smem_beta;
    __shared__ float smem_sq;

    // SM120 核函数提前启动重叠：等待前序信号前先预取不可变的 norm_weight 分片、
    // a_log/dt_bias 以及 2 行互不重叠的初始 ssm_state（两行并行预取），
    // 使用 256 位绕过 L1、允许 L2 提前回收的读取指令（等待信号前严禁读取 qkvz / ba）。
    const bool nw_aligned8 = (reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u;
    if (tid < kVec4PerBlock && nw_aligned8) {
        smem_nw[tid] = ld_global_nc_u2_v(&norm_weight[v_base + tid * 4]);
    }
    const float a_log_val =
        (warp_id == 3 && lane_id == 0) ? __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v])) : 0.0f;
    const float dt_bias_val =
        (warp_id == 3 && lane_id == 0) ? __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v])) : 0.0f;

    float8_v s_reg[2];
    s_reg[0] = load_ssm_row(v0 + 0);
    s_reg[1] = load_ssm_row(v0 + 1);

    // Strictly wait for producer (in_proj_ba / in_proj_qkvz) BEFORE reading qkvz / ba!
    gdn_pdl_wait_primary();

    const __nv_bfloat16* qkv_b = qkvz + static_cast<std::int64_t>(b) * qkvz_stride;
    const __nv_bfloat16* z_b = qkv_b + kGdnConvDim;
    const bool qkv_aligned8 = ((reinterpret_cast<std::uintptr_t>(qkv_b) & 7u) == 0u);
    const bool cw_aligned16 = ((reinterpret_cast<std::uintptr_t>(conv_weight) & 15u) == 0u);
    const bool cs_aligned8 =
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 7u) == 0u) &&
        ((conv_slot_stride & 3) == 0);
    const int conv_mode =
        (qkv_aligned8 && cw_aligned16 && cs_aligned8)
            ? ((conv_ch_stride == kGdnConvHist && conv_tap_stride == 1)
                   ? 1
                   : ((conv_ch_stride == 1 && ((conv_tap_stride & 3) == 0)) ? 2 : 0))
            : 0;

    // Parallel vectorized 4-ch conv1d across Warps 0..3:
    if (warp_id == 0 || warp_id == 1) {
        const int is_k = warp_id;
        const int c0 = (is_k ? kGdnQDim : 0) + h_qk * kGdnHeadDim + lane_id * 4;
        uint2 ns0, ns1, ns2;
        const float4 y = gdn_conv1d_step_4ch_exact(
            conv_state, conv_weight, qkv_b, conv_slot_off,
            conv_ch_stride, conv_tap_stride, conv_mode, c0, ns0, ns1, ns2);
        if (rank == 0) {
            smem_qk_cs[is_k][lane_id][0] = ns0;
            smem_qk_cs[is_k][lane_id][1] = ns1;
            smem_qk_cs[is_k][lane_id][2] = ns2;
        }
        float* dst = is_k ? smem_k : smem_q;
        reinterpret_cast<float4*>(dst)[lane_id] = y;
    } else if (warp_id == 2 && lane_id < kVec4PerBlock) {
        const int c_v = kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v_base + lane_id * 4;
        uint2 ns0, ns1, ns2;
        const float4 y = gdn_conv1d_step_4ch_exact(
            conv_state, conv_weight, qkv_b, conv_slot_off,
            conv_ch_stride, conv_tap_stride, conv_mode, c_v, ns0, ns1, ns2);
        reinterpret_cast<float4*>(smem_v)[lane_id] = y;
        smem_v_cs[lane_id][0] = ns0;
        smem_v_cs[lane_id][1] = ns1;
        smem_v_cs[lane_id][2] = ns2;
    } else if (warp_id == 3 && lane_id == 0) {
        const std::int64_t ba_base = static_cast<std::int64_t>(b) * ba_stride;
        const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + h_v]));
        const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]));
        float d_val = 0.0f, bt_val = 0.0f;
        fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, d_val, bt_val);
        smem_decay = d_val;
        smem_beta = bt_val;
    }
    __syncthreads();

    if constexpr (VSplits == 1) {
        cluster.barrier_arrive();
    }

    // 0-ULP bit-exact 16-lane half-warp Q/K L2-norm matching gdn_recurrent_decode_fused_norm!
    float4 ql = reinterpret_cast<const float4*>(smem_q)[hl * 2 + 0];
    float4 qh = reinterpret_cast<const float4*>(smem_q)[hl * 2 + 1];
    float4 kl = reinterpret_cast<const float4*>(smem_k)[hl * 2 + 0];
    float4 kh = reinterpret_cast<const float4*>(smem_k)[hl * 2 + 1];
    if (use_qk_l2norm) {
        const float q_sq = halfwarp_reduce_sum(
            fmaf(ql.x, ql.x, fmaf(ql.y, ql.y, fmaf(ql.z, ql.z, fmaf(ql.w, ql.w,
            fmaf(qh.x, qh.x, fmaf(qh.y, qh.y, fmaf(qh.z, qh.z, qh.w * qh.w))))))));
        const float k_sq = halfwarp_reduce_sum(
            fmaf(kl.x, kl.x, fmaf(kl.y, kl.y, fmaf(kl.z, kl.z, fmaf(kl.w, kl.w,
            fmaf(kh.x, kh.x, fmaf(kh.y, kh.y, fmaf(kh.z, kh.z, kh.w * kh.w))))))));
        const float q_inv = fast_rsqrt_f32(q_sq + kGdnL2Eps) * scale;
        const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
        ql.x *= q_inv; ql.y *= q_inv; ql.z *= q_inv; ql.w *= q_inv;
        qh.x *= q_inv; qh.y *= q_inv; qh.z *= q_inv; qh.w *= q_inv;
        kl.x *= k_inv; kl.y *= k_inv; kl.z *= k_inv; kl.w *= k_inv;
        kh.x *= k_inv; kh.y *= k_inv; kh.z *= k_inv; kh.w *= k_inv;
    } else {
        ql.x *= scale; ql.y *= scale; ql.z *= scale; ql.w *= scale;
        qh.x *= scale; qh.y *= scale; qh.z *= scale; qh.w *= scale;
    }
    const float decay = smem_decay;
    const float beta = smem_beta;

    if constexpr (kDeferSsmStore) {
        #pragma unroll
        for (int r = 0; r < kRowsPerHW; ++r) {
            const float v_val = smem_v[hw_id * kRowsPerHW + r];
            s_reg[r].a0 *= decay; s_reg[r].a1 *= decay; s_reg[r].a2 *= decay; s_reg[r].a3 *= decay;
            s_reg[r].a4 *= decay; s_reg[r].a5 *= decay; s_reg[r].a6 *= decay; s_reg[r].a7 *= decay;
            const float kv_mem = halfwarp_reduce_sum(
                fmaf(s_reg[r].a0, kl.x, fmaf(s_reg[r].a1, kl.y, fmaf(s_reg[r].a2, kl.z, fmaf(s_reg[r].a3, kl.w,
                fmaf(s_reg[r].a4, kh.x, fmaf(s_reg[r].a5, kh.y, fmaf(s_reg[r].a6, kh.z, s_reg[r].a7 * kh.w))))))));
            const float delta = (v_val - kv_mem) * beta;
            s_reg[r].a0 = fmaf(delta, kl.x, s_reg[r].a0); s_reg[r].a1 = fmaf(delta, kl.y, s_reg[r].a1);
            s_reg[r].a2 = fmaf(delta, kl.z, s_reg[r].a2); s_reg[r].a3 = fmaf(delta, kl.w, s_reg[r].a3);
            s_reg[r].a4 = fmaf(delta, kh.x, s_reg[r].a4); s_reg[r].a5 = fmaf(delta, kh.y, s_reg[r].a5);
            s_reg[r].a6 = fmaf(delta, kh.z, s_reg[r].a6); s_reg[r].a7 = fmaf(delta, kh.w, s_reg[r].a7);
            const float out_v = halfwarp_reduce_sum(
                fmaf(s_reg[r].a0, ql.x, fmaf(s_reg[r].a1, ql.y, fmaf(s_reg[r].a2, ql.z, fmaf(s_reg[r].a3, ql.w,
                fmaf(s_reg[r].a4, qh.x, fmaf(s_reg[r].a5, qh.y, fmaf(s_reg[r].a6, qh.z, s_reg[r].a7 * qh.w))))))));
            if (hl == 0) {
                smem_core[hw_id * kRowsPerHW + r] = out_v;
            }
        }
    } else {
        // 2-row software-pipelined lookahead (1024 B/half-warp in flight -> cuts long_sb DRAM stalls!).
        #pragma unroll 1
        for (int r = 0; r < kRowsPerHW; ++r) {
            float8_v cur = s_reg[0];
            s_reg[0] = s_reg[1];
            if (r + 2 < kRowsPerHW) {
                s_reg[1] = load_ssm_row(v0 + r + 2);
            }
            const float v_val = smem_v[hw_id * kRowsPerHW + r];
            cur.a0 *= decay; cur.a1 *= decay; cur.a2 *= decay; cur.a3 *= decay;
            cur.a4 *= decay; cur.a5 *= decay; cur.a6 *= decay; cur.a7 *= decay;
            const float kv_mem = halfwarp_reduce_sum(
                fmaf(cur.a0, kl.x, fmaf(cur.a1, kl.y, fmaf(cur.a2, kl.z, fmaf(cur.a3, kl.w,
                fmaf(cur.a4, kh.x, fmaf(cur.a5, kh.y, fmaf(cur.a6, kh.z, cur.a7 * kh.w))))))));
            const float delta = (v_val - kv_mem) * beta;
            cur.a0 = fmaf(delta, kl.x, cur.a0); cur.a1 = fmaf(delta, kl.y, cur.a1);
            cur.a2 = fmaf(delta, kl.z, cur.a2); cur.a3 = fmaf(delta, kl.w, cur.a3);
            cur.a4 = fmaf(delta, kh.x, cur.a4); cur.a5 = fmaf(delta, kh.y, cur.a5);
            cur.a6 = fmaf(delta, kh.z, cur.a6); cur.a7 = fmaf(delta, kh.w, cur.a7);

            float* state_ptr = ssm_state + ssm_head_base + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim;
            if (state_aligned32) {
                if constexpr (VSplits <= 2) {
                    st_global_na_efl2_v8_f32(state_ptr, cur);
                } else {
                    st_global_na_v8_f32(state_ptr, cur);
                }
            } else {
                st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                                make_float4(cur.a0, cur.a1, cur.a2, cur.a3));
                st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                                make_float4(cur.a4, cur.a5, cur.a6, cur.a7));
            }

            const float out_v = halfwarp_reduce_sum(
                fmaf(cur.a0, ql.x, fmaf(cur.a1, ql.y, fmaf(cur.a2, ql.z, fmaf(cur.a3, ql.w,
                fmaf(cur.a4, qh.x, fmaf(cur.a5, qh.y, fmaf(cur.a6, qh.z, cur.a7 * qh.w))))))));
            if (hl == 0) {
                smem_core[hw_id * kRowsPerHW + r] = out_v;
            }
        }
    }
    __syncthreads();

    if constexpr (VSplits == 1) {
        if (warp_id == 0) {
            float my_blk_sq = 0.0f;
            if (lane_id < 8) {
                const float4* cp = reinterpret_cast<const float4*>(&smem_core[lane_id * 16]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 cv = cp[i];
                    my_blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, my_blk_sq))));
                }
            }
            const float p0 = __shfl_sync(0xffffffffu, my_blk_sq, 0);
            const float p1 = __shfl_sync(0xffffffffu, my_blk_sq, 1);
            const float p2 = __shfl_sync(0xffffffffu, my_blk_sq, 2);
            const float p3 = __shfl_sync(0xffffffffu, my_blk_sq, 3);
            const float p4 = __shfl_sync(0xffffffffu, my_blk_sq, 4);
            const float p5 = __shfl_sync(0xffffffffu, my_blk_sq, 5);
            const float p6 = __shfl_sync(0xffffffffu, my_blk_sq, 6);
            const float p7 = __shfl_sync(0xffffffffu, my_blk_sq, 7);
            const float total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
            const float inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

            const int d4 = lane_id * 4;
            const float4 cv = reinterpret_cast<const float4*>(smem_core)[lane_id];
            const __nv_bfloat16* z_row = z_b + h_v * kGdnHeadDim + d4;
            __nv_bfloat16* out_row = out_gated + static_cast<std::int64_t>(head_global) * kGdnHeadDim + d4;
            const bool vec8_ok =
                nw_aligned8 &&
                ((reinterpret_cast<std::uintptr_t>(z_row) & 7u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(out_row) & 7u) == 0u);
            if (vec8_ok) {
                const uint2 wu = smem_nw[lane_id];
                const uint2 zu = ld_global_en_u2_v(z_row);
                const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
                const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
                const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                    cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                    cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
                const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                    cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                    cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
                st_global_u2(out_row, make_uint2(o01, o23));
            } else {
                out_row[0] = __float2bfloat16_rn(cv.x * inv * __bfloat162float(norm_weight[d4 + 0]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[0]))));
                out_row[1] = __float2bfloat16_rn(cv.y * inv * __bfloat162float(norm_weight[d4 + 1]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[1]))));
                out_row[2] = __float2bfloat16_rn(cv.z * inv * __bfloat162float(norm_weight[d4 + 2]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[2]))));
                out_row[3] = __float2bfloat16_rn(cv.w * inv * __bfloat162float(norm_weight[d4 + 3]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[3]))));
            }
        }
        __syncthreads();
        gdn_pdl_trigger_launch();

        if (tid < kVec4PerBlock) {
            gdn_conv1d_store_4ch(
                conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
                kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + tid * 4,
                smem_v_cs[tid][0], smem_v_cs[tid][1], smem_v_cs[tid][2]);
        }
        cluster.barrier_wait();
        if (rank == 0 && tid < 64) {
            const int qk_sel = tid >> 5;
            const int qk_i = tid & 31;
            gdn_conv1d_store_4ch(
                conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
                (qk_sel ? kGdnQDim : 0) + h_qk * kGdnHeadDim + qk_i * 4,
                smem_qk_cs[qk_sel][qk_i][0], smem_qk_cs[qk_sel][qk_i][1], smem_qk_cs[qk_sel][qk_i][2]);
        }
        return;
    }

    // Multi-split Cluster DSMEM path (VSplits in {2, 4, 8}, ClusterSize in {4, 8, 16}):
    if (warp_id == 0) {
        float blk_sq = 0.0f;
        if (lane_id < kChunks16) {
            const float4* cp = reinterpret_cast<const float4*>(&smem_core[lane_id * 16]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = cp[i];
                blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, blk_sq))));
            }
        }
        float loc_sq = blk_sq;
        if constexpr (kChunks16 == 2) {
            loc_sq = __shfl_sync(0xffffffffu, blk_sq, 0) + __shfl_sync(0xffffffffu, blk_sq, 1);
        } else if constexpr (kChunks16 == 4) {
            const float p0 = __shfl_sync(0xffffffffu, blk_sq, 0);
            const float p1 = __shfl_sync(0xffffffffu, blk_sq, 1);
            const float p2 = __shfl_sync(0xffffffffu, blk_sq, 2);
            const float p3 = __shfl_sync(0xffffffffu, blk_sq, 3);
            loc_sq = ((p0 + p1) + p2) + p3;
        }
        if (lane_id == 0) {
            smem_sq = loc_sq;
        }
    }
    __syncthreads();
    cluster.barrier_arrive();

    // Hide cluster barrier latency by prefetching ONLY z_row (2 regs!) on aligned fast path.
    uint2 zu_pre = make_uint2(0u, 0u);
    bool vec8_ok = false;
    if (warp_id == 0 && lane_id < kVec4PerBlock) {
        const int d4 = v_base + lane_id * 4;
        const __nv_bfloat16* z_row = z_b + h_v * kGdnHeadDim + d4;
        const __nv_bfloat16* out_row = out_gated + static_cast<std::int64_t>(head_global) * kGdnHeadDim + d4;
        vec8_ok = nw_aligned8 &&
                  ((reinterpret_cast<std::uintptr_t>(z_row) & 7u) == 0u) &&
                  ((reinterpret_cast<std::uintptr_t>(out_row) & 7u) == 0u);
        if (vec8_ok) {
            zu_pre = ld_global_en_u2_v(z_row);
        }
    }

    cluster.barrier_wait();

    // DSMEM sq exchange (ONLY VSplits peer floats in parallel!) + parallel out_gated write!
    if (warp_id == 0) {
        float peer_sq = 0.0f;
        if (lane_id < VSplits) {
            const float* remote_sq =
                cluster.map_shared_rank(&smem_sq, hv_loc * VSplits + lane_id);
            peer_sq = *remote_sq;
        }
        float total_sq = 0.0f;
        if constexpr (VSplits == 2) {
            total_sq = __shfl_sync(0xffffffffu, peer_sq, 0) + __shfl_sync(0xffffffffu, peer_sq, 1);
        } else if constexpr (VSplits == 4) {
            const float s0 = __shfl_sync(0xffffffffu, peer_sq, 0);
            const float s1 = __shfl_sync(0xffffffffu, peer_sq, 1);
            const float s2 = __shfl_sync(0xffffffffu, peer_sq, 2);
            const float s3 = __shfl_sync(0xffffffffu, peer_sq, 3);
            total_sq = (s0 + s1) + (s2 + s3);
        } else {
            const float s0 = __shfl_sync(0xffffffffu, peer_sq, 0);
            const float s1 = __shfl_sync(0xffffffffu, peer_sq, 1);
            const float s2 = __shfl_sync(0xffffffffu, peer_sq, 2);
            const float s3 = __shfl_sync(0xffffffffu, peer_sq, 3);
            const float s4 = __shfl_sync(0xffffffffu, peer_sq, 4);
            const float s5 = __shfl_sync(0xffffffffu, peer_sq, 5);
            const float s6 = __shfl_sync(0xffffffffu, peer_sq, 6);
            const float s7 = __shfl_sync(0xffffffffu, peer_sq, 7);
            total_sq = (((s0 + s1) + s2) + s3) + (((s4 + s5) + s6) + s7);
        }
        const float inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

        if (lane_id < kVec4PerBlock) {
            const int d4 = v_base + lane_id * 4;
            const float4 cv = reinterpret_cast<const float4*>(smem_core)[lane_id];
            __nv_bfloat16* out_row = out_gated + static_cast<std::int64_t>(head_global) * kGdnHeadDim + d4;
            if (vec8_ok) {
                const uint2 wu = smem_nw[lane_id];
                const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
                const float2 z01 = bf16x2_to_f2_fast(zu_pre.x), z23 = bf16x2_to_f2_fast(zu_pre.y);
                const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                    cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                    cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
                const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                    cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                    cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
                st_global_u2(out_row, make_uint2(o01, o23));
            } else {
                const __nv_bfloat16* z_row = z_b + h_v * kGdnHeadDim + d4;
                out_row[0] = __float2bfloat16_rn(cv.x * inv * __bfloat162float(norm_weight[d4 + 0]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[0]))));
                out_row[1] = __float2bfloat16_rn(cv.y * inv * __bfloat162float(norm_weight[d4 + 1]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[1]))));
                out_row[2] = __float2bfloat16_rn(cv.z * inv * __bfloat162float(norm_weight[d4 + 2]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[2]))));
                out_row[3] = __float2bfloat16_rn(cv.w * inv * __bfloat162float(norm_weight[d4 + 3]) *
                                                 fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[3]))));
            }
        }
    }

    __syncthreads();
    gdn_pdl_trigger_launch();
    cluster.barrier_arrive();

    if constexpr (kDeferSsmStore) {
        #pragma unroll
        for (int r = 0; r < kRowsPerHW; ++r) {
            float* state_ptr = ssm_state + ssm_head_base + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim;
            if (state_aligned32) {
                st_global_na_v8_f32(state_ptr, s_reg[r]);
            } else {
                st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                                make_float4(s_reg[r].a0, s_reg[r].a1, s_reg[r].a2, s_reg[r].a3));
                st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                                make_float4(s_reg[r].a4, s_reg[r].a5, s_reg[r].a6, s_reg[r].a7));
            }
        }
    }

    if (tid < kVec4PerBlock) {
        gdn_conv1d_store_4ch(
            conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
            kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v_base + tid * 4,
            smem_v_cs[tid][0], smem_v_cs[tid][1], smem_v_cs[tid][2]);
    }
    if (rank == 0 && tid < 64) {
        const int qk_sel = tid >> 5;
        const int qk_i = tid & 31;
        gdn_conv1d_store_4ch(
            conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
            (qk_sel ? kGdnQDim : 0) + h_qk * kGdnHeadDim + qk_i * 4,
            smem_qk_cs[qk_sel][qk_i][0], smem_qk_cs[qk_sel][qk_i][1], smem_qk_cs[qk_sel][qk_i][2]);
    }

    cluster.barrier_wait();
}

// Non-cluster single-CTA-per-(b, h_qk) kernel for high batch (B>=8):
// 2-row SSM lookahead, direct register->global 4-ch conv_state writeback during conv1d
// (ZERO smem_qk_cs / smem_v_cs -> 4.3 KiB SMEM, 100% overlapped with 16-row SSM loop,
// ZERO tail after early launch release!), 0-ULP bit-exact Q/K L2-norm, ZERO cluster sync, ZERO atomics!
__global__ __launch_bounds__(256, 4) void gdn_decode_fused_conv_ssm_norm_single_cta_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ conv_state_indices,
    const std::int32_t* __restrict__ ssm_state_indices,
    __nv_bfloat16* __restrict__ out_gated,
    int batch_size,
    std::int64_t qkvz_stride,
    std::int64_t ba_stride,
    std::int64_t conv_slot_stride,
    std::int64_t conv_ch_stride,
    std::int64_t conv_tap_stride,
    std::int64_t ssm_slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    constexpr int kRowsPerHW = 16; // 128 / 8 half-warps per V-head

    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch_size) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t conv_slot = ld_global_en_s32(&conv_state_indices[b]);
    const std::int32_t ssm_slot =
        (ssm_state_indices != nullptr) ? ld_global_en_s32(&ssm_state_indices[b]) : conv_slot;
    if (conv_slot < 0 || ssm_slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int h_qk = static_cast<int>(blockIdx.x);
    const int h_v0 = h_qk * kGdnGroupRatio;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int hw_id = tid >> 4;
    const int hl = tid & 15;
    const int hv_loc = hw_id >> 3;
    const int hw_in = hw_id & 7;
    const int h_v = h_v0 + hv_loc;
    const int k_base = hl * 8;
    const int v0 = hw_in * kRowsPerHW;
    const int head0_global = b * kGdnNumVHeads + h_v0;

    const std::int64_t conv_slot_off = static_cast<std::int64_t>(conv_slot) * conv_slot_stride;
    const std::int64_t ssm_head_base =
        static_cast<std::int64_t>(ssm_slot) * ssm_slot_stride +
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((ssm_slot_stride & 7) == 0);

    auto load_ssm_row = [&](int v_row) -> float8_v {
        const float* p = ssm_state + ssm_head_base + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };

    __shared__ __align__(8) uint2 smem_nw[32];
    __shared__ __align__(16) float smem_q[kGdnHeadDim];
    __shared__ __align__(16) float smem_k[kGdnHeadDim];
    __shared__ __align__(16) float smem_v[2][kGdnHeadDim];
    __shared__ __align__(16) float smem_core[2][kGdnHeadDim];
    __shared__ float smem_decay[2];
    __shared__ float smem_beta[2];

    const bool nw_aligned8 = (reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u;
    if (tid < 32 && nw_aligned8) {
        smem_nw[tid] = ld_global_nc_u2_v(&norm_weight[tid * 4]);
    }
    const float a_log_val = (warp_id == 4 && lane_id < 2)
        ? __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v0 + lane_id])) : 0.0f;
    const float dt_bias_val = (warp_id == 4 && lane_id < 2)
        ? __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v0 + lane_id])) : 0.0f;

    float8_v s_cur = load_ssm_row(v0 + 0);
    float8_v s_nxt = load_ssm_row(v0 + 1);

    gdn_pdl_wait_primary();

    const __nv_bfloat16* qkv_b = qkvz + static_cast<std::int64_t>(b) * qkvz_stride;
    const __nv_bfloat16* z_b = qkv_b + kGdnConvDim;
    const bool qkv_aligned8 = ((reinterpret_cast<std::uintptr_t>(qkv_b) & 7u) == 0u);
    const bool cw_aligned16 = ((reinterpret_cast<std::uintptr_t>(conv_weight) & 15u) == 0u);
    const bool cs_aligned8 =
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 7u) == 0u) &&
        ((conv_slot_stride & 3) == 0);
    const int conv_mode =
        (qkv_aligned8 && cw_aligned16 && cs_aligned8)
            ? ((conv_ch_stride == kGdnConvHist && conv_tap_stride == 1)
                   ? 1
                   : ((conv_ch_stride == 1 && ((conv_tap_stride & 3) == 0)) ? 2 : 0))
            : 0;

    if (warp_id < 2) {
        const int is_k = warp_id;
        const int c0 = (is_k ? kGdnQDim : 0) + h_qk * kGdnHeadDim + lane_id * 4;
        uint2 ns0, ns1, ns2;
        const float4 y = gdn_conv1d_step_4ch_exact(
            conv_state, conv_weight, qkv_b, conv_slot_off,
            conv_ch_stride, conv_tap_stride, conv_mode, c0, ns0, ns1, ns2);
        float* dst = is_k ? smem_k : smem_q;
        reinterpret_cast<float4*>(dst)[lane_id] = y;
        gdn_conv1d_store_4ch(
            conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
            c0, ns0, ns1, ns2);
    } else if (warp_id < 4) {
        const int v_hv = warp_id - 2;
        const int c_v = kGdnQDim + kGdnKDim + (h_v0 + v_hv) * kGdnHeadDim + lane_id * 4;
        uint2 ns0, ns1, ns2;
        const float4 y = gdn_conv1d_step_4ch_exact(
            conv_state, conv_weight, qkv_b, conv_slot_off,
            conv_ch_stride, conv_tap_stride, conv_mode, c_v, ns0, ns1, ns2);
        reinterpret_cast<float4*>(smem_v[v_hv])[lane_id] = y;
        gdn_conv1d_store_4ch(
            conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
            c_v, ns0, ns1, ns2);
    } else if (warp_id == 4 && lane_id < 2) {
        const std::int64_t ba_base = static_cast<std::int64_t>(b) * ba_stride;
        const int hv_cur = h_v0 + lane_id;
        const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + hv_cur]));
        const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + hv_cur]));
        float d_val = 0.0f, bt_val = 0.0f;
        fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, d_val, bt_val);
        smem_decay[lane_id] = d_val;
        smem_beta[lane_id] = bt_val;
    }
    __syncthreads();

    float4 ql = reinterpret_cast<const float4*>(smem_q)[hl * 2 + 0];
    float4 qh = reinterpret_cast<const float4*>(smem_q)[hl * 2 + 1];
    float4 kl = reinterpret_cast<const float4*>(smem_k)[hl * 2 + 0];
    float4 kh = reinterpret_cast<const float4*>(smem_k)[hl * 2 + 1];
    if (use_qk_l2norm) {
        const float q_sq = halfwarp_reduce_sum(
            fmaf(ql.x, ql.x, fmaf(ql.y, ql.y, fmaf(ql.z, ql.z, fmaf(ql.w, ql.w,
            fmaf(qh.x, qh.x, fmaf(qh.y, qh.y, fmaf(qh.z, qh.z, qh.w * qh.w))))))));
        const float k_sq = halfwarp_reduce_sum(
            fmaf(kl.x, kl.x, fmaf(kl.y, kl.y, fmaf(kl.z, kl.z, fmaf(kl.w, kl.w,
            fmaf(kh.x, kh.x, fmaf(kh.y, kh.y, fmaf(kh.z, kh.z, kh.w * kh.w))))))));
        const float q_inv = fast_rsqrt_f32(q_sq + kGdnL2Eps) * scale;
        const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
        ql.x *= q_inv; ql.y *= q_inv; ql.z *= q_inv; ql.w *= q_inv;
        qh.x *= q_inv; qh.y *= q_inv; qh.z *= q_inv; qh.w *= q_inv;
        kl.x *= k_inv; kl.y *= k_inv; kl.z *= k_inv; kl.w *= k_inv;
        kh.x *= k_inv; kh.y *= k_inv; kh.z *= k_inv; kh.w *= k_inv;
    } else {
        ql.x *= scale; ql.y *= scale; ql.z *= scale; ql.w *= scale;
        qh.x *= scale; qh.y *= scale; qh.z *= scale; qh.w *= scale;
    }
    const float decay = smem_decay[hv_loc];
    const float beta = smem_beta[hv_loc];

    #pragma unroll 1
    for (int r = 0; r < kRowsPerHW; ++r) {
        float8_v cur = s_cur;
        s_cur = s_nxt;
        if (r + 2 < kRowsPerHW) {
            s_nxt = load_ssm_row(v0 + r + 2);
        }
        const float v_val = smem_v[hv_loc][hw_in * kRowsPerHW + r];
        cur.a0 *= decay; cur.a1 *= decay; cur.a2 *= decay; cur.a3 *= decay;
        cur.a4 *= decay; cur.a5 *= decay; cur.a6 *= decay; cur.a7 *= decay;
        const float kv_mem = halfwarp_reduce_sum(
            fmaf(cur.a0, kl.x, fmaf(cur.a1, kl.y, fmaf(cur.a2, kl.z, fmaf(cur.a3, kl.w,
            fmaf(cur.a4, kh.x, fmaf(cur.a5, kh.y, fmaf(cur.a6, kh.z, cur.a7 * kh.w))))))));
        const float delta = (v_val - kv_mem) * beta;
        cur.a0 = fmaf(delta, kl.x, cur.a0); cur.a1 = fmaf(delta, kl.y, cur.a1);
        cur.a2 = fmaf(delta, kl.z, cur.a2); cur.a3 = fmaf(delta, kl.w, cur.a3);
        cur.a4 = fmaf(delta, kh.x, cur.a4); cur.a5 = fmaf(delta, kh.y, cur.a5);
        cur.a6 = fmaf(delta, kh.z, cur.a6); cur.a7 = fmaf(delta, kh.w, cur.a7);

        float* state_ptr = ssm_state + ssm_head_base + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim;
        if (state_aligned32) {
            st_global_na_efl2_v8_f32(state_ptr, cur);
        } else {
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                            make_float4(cur.a0, cur.a1, cur.a2, cur.a3));
            st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                            make_float4(cur.a4, cur.a5, cur.a6, cur.a7));
        }

        const float out_v = halfwarp_reduce_sum(
            fmaf(cur.a0, ql.x, fmaf(cur.a1, ql.y, fmaf(cur.a2, ql.z, fmaf(cur.a3, ql.w,
            fmaf(cur.a4, qh.x, fmaf(cur.a5, qh.y, fmaf(cur.a6, qh.z, cur.a7 * qh.w))))))));
        if (hl == 0) {
            smem_core[hv_loc][hw_in * kRowsPerHW + r] = out_v;
        }
    }
    __syncthreads();

    if (warp_id < 2) {
        const int hl_v = warp_id;
        const int hv_cur = h_v0 + hl_v;
        const int hg_cur = head0_global + hl_v;
        float my_blk_sq = 0.0f;
        if (lane_id < 8) {
            const float4* cp = reinterpret_cast<const float4*>(&smem_core[hl_v][lane_id * 16]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = cp[i];
                my_blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, my_blk_sq))));
            }
        }
        const float p0 = __shfl_sync(0xffffffffu, my_blk_sq, 0);
        const float p1 = __shfl_sync(0xffffffffu, my_blk_sq, 1);
        const float p2 = __shfl_sync(0xffffffffu, my_blk_sq, 2);
        const float p3 = __shfl_sync(0xffffffffu, my_blk_sq, 3);
        const float p4 = __shfl_sync(0xffffffffu, my_blk_sq, 4);
        const float p5 = __shfl_sync(0xffffffffu, my_blk_sq, 5);
        const float p6 = __shfl_sync(0xffffffffu, my_blk_sq, 6);
        const float p7 = __shfl_sync(0xffffffffu, my_blk_sq, 7);
        const float total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
        const float inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

        const int d4 = lane_id * 4;
        const float4 cv = reinterpret_cast<const float4*>(smem_core[hl_v])[lane_id];
        const __nv_bfloat16* z_row = z_b + hv_cur * kGdnHeadDim + d4;
        __nv_bfloat16* out_row = out_gated + static_cast<std::int64_t>(hg_cur) * kGdnHeadDim + d4;
        const bool vec8_ok =
            nw_aligned8 &&
            ((reinterpret_cast<std::uintptr_t>(z_row) & 7u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(out_row) & 7u) == 0u);
        if (vec8_ok) {
            const uint2 wu = smem_nw[lane_id];
            const uint2 zu = ld_global_en_u2_v(z_row);
            const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
            const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
            const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
            const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
            st_global_u2(out_row, make_uint2(o01, o23));
        } else {
            out_row[0] = __float2bfloat16_rn(cv.x * inv * __bfloat162float(norm_weight[d4 + 0]) *
                                             fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[0]))));
            out_row[1] = __float2bfloat16_rn(cv.y * inv * __bfloat162float(norm_weight[d4 + 1]) *
                                             fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[1]))));
            out_row[2] = __float2bfloat16_rn(cv.z * inv * __bfloat162float(norm_weight[d4 + 2]) *
                                             fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[2]))));
            out_row[3] = __float2bfloat16_rn(cv.w * inv * __bfloat162float(norm_weight[d4 + 3]) *
                                             fast_sigmoid_tanh_f32(__bfloat162float(ld_global_en_bf16_v(&z_row[3]))));
        }
    }
    __syncthreads();
    gdn_pdl_trigger_launch();
}

// ============================================================================
// 3c. gdn_recurrent_verify_multistep_kernel & _mapped_kernel (+ adaptive VSplits)
//     Fuses K+1 (up to kGdnMaxVerifySteps=8) step-major [steps, B] decode steps
//     + streaming 256-bit FP32 snapshot writes (t = 0..steps-2) + fused
//     在单次遍历 ssm_state 内完成 RMSNorm+sigmoid(z)（使用 256 位绕过 L1 且允许 L2 提前回收的读取指令
//     读取一次 ssm_state，使用 256 位绕过 L1、保留 L2 的写入指令写回快照与最终状态，
//     禁止使用立即回收缓存的写回指令 STG.E.EF）。
//     作为 SM120 核函数提前启动的下游消费者（通过 cudaLaunchKernelEx 启用）：
//     - 等待前序信号前先重叠预取不可变权重（a_log、dt_bias、norm_weight）、
//       只读槽位/快照元数据以及互不重叠的初始 ssm_state 行
//       （256 位绕过 L1、允许 L2 提前回收的读取指令；等待信号前严禁读取 mixed_qkv/ba/z）。
//     - 自适应 VSplits ∈ {1, 2, 4, 8}（Block: 256 线程 = 16 半线程束）：
//       * VSplits=1 (B>=4)：每个 (b, h_v) 由 1 个线程块独占 -> 无需跨线程块原子操作，
//         无需临时显存读写，Q/K/ba 重复计算减少 8 倍，收尾只需 1 次同步栅栏。
//       * VSplits=2 (B=2..3) / VSplits=4 (B=1)：单批调度填满 SM120 计算单元，
//         Warp-0 并行发布临时结果 + 单次 acquire-release 原子操作 + 多步骤线程束并行收尾。
//     与 VSplits=8 及顺序融合解码逐位完全一致，严格保持 IEEE FP32 状态，
//     禁用 TF32，无需 cudaMemset，支持 CUDA Graph，可变缓冲区不使用只读缓存，零线程栈帧，零本地显存。
// ============================================================================
template <bool UseSlotMap, int VSplits>
__device__ __forceinline__ void gdn_recurrent_verify_multistep_impl(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    int snapshot_mode = 0,
    const std::int32_t* __restrict__ cu_seqlens_q = nullptr) {
    static_assert(VSplits == 1 || VSplits == 2 || VSplits == 4 || VSplits == 8,
                  "VSplits must be 1, 2, 4, or 8");
    constexpr int kRowsPerBlock = kGdnHeadDim / VSplits; // 128, 64, 32, 16
    constexpr int kHalfWarps = 16;                       // 256 / 16
    constexpr int kRowsPerHW = kRowsPerBlock / kHalfWarps; // 8, 4, 2, 1
    constexpr int kChunks16 = kRowsPerBlock / 16;        // 8, 4, 2, 1
    static_assert(kGdnMaxVerifySteps <= 8,
                  "RMSNorm epilogue maps 1 warp per step across 8 warps (256 threads)");
    static_assert(VSplits == 1 || kGdnMaxVerifySteps * kChunks16 <= 32,
                  "Warp-0 parallel publish requires steps * kChunks16 <= 32 lanes");

    const int b = blockIdx.y;
    if (b >= batch_size) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    int row_start = b;
    int steps_b = steps;
    int tok_step = batch_size;
    if (cu_seqlens_q != nullptr) {
        row_start = ld_global_en_s32(&cu_seqlens_q[b]);
        steps_b = ld_global_en_s32(&cu_seqlens_q[b + 1]) - row_start;
        tok_step = 1;
    }
    if (steps_b <= 0 || steps_b > kGdnMaxVerifySteps) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t logical_slot = ld_global_en_s32(&ssm_state_indices[b]);
    if (logical_slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }
    std::int32_t slot = logical_slot;
    if constexpr (UseSlotMap) {
        if (ssm_slot_map != nullptr) {
            slot = ld_global_en_s32(&ssm_slot_map[logical_slot]);
            if (slot < 0) {
                gdn_pdl_wait_primary();
                gdn_pdl_trigger_launch();
                return;
            }
        }
    }

    const int h_v = (VSplits == 1) ? static_cast<int>(blockIdx.x)
                                   : static_cast<int>(blockIdx.x) / VSplits;
    const int v_split = (VSplits == 1) ? 0 : static_cast<int>(blockIdx.x) % VSplits;
    const int hw_id = threadIdx.x >> 4; // 0..15
    const int hl = threadIdx.x & 15;    // 0..15
    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = hl * 8;
    const int v_base = v_split * kRowsPerBlock;
    const int v0 = v_base + hw_id * kRowsPerHW;
    const int head_global = b * kGdnNumVHeads + h_v;
    const std::int64_t head_mat_off =
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim;
    const std::int64_t head_base_off =
        static_cast<std::int64_t>(slot) * slot_stride + head_mat_off + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);

    auto load_row = [&](int v_row) -> float8_v {
        const float* p = ssm_state + head_base_off + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };
    auto load_row_pdl = load_row;

    __shared__ __align__(16) float smem_q[kGdnMaxVerifySteps][kGdnHeadDim];
    __shared__ __align__(16) float smem_k[kGdnMaxVerifySteps][kGdnHeadDim];
    __shared__ __align__(16) __nv_bfloat16 smem_v[kGdnMaxVerifySteps][kRowsPerBlock];
    __shared__ __align__(16) float smem_core[kGdnMaxVerifySteps][kRowsPerBlock];
    __shared__ __align__(8) uint2 smem_nw[32];
    __shared__ float smem_decay[kGdnMaxVerifySteps];
    __shared__ float smem_beta[kGdnMaxVerifySteps];
    __shared__ std::int32_t smem_snap[kGdnMaxVerifySteps];
    __shared__ std::int32_t smem_final_slot;
    __shared__ bool smem_is_last;

    // SM120 核函数提前启动重叠：等待前序信号前先预取不可变权重（norm_weight、a_log、dt_bias）、
    // 解析只读的 snap_slot 表与最终写入槽位，并预取互不重叠的初始 ssm_state 行
    // （256 位绕过 L1、允许 L2 提前回收的读取指令）。等待信号前严禁读取 mixed_qkv / ba / z。
    const bool nw_aligned8 = (reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u;
    if (threadIdx.x < 32 && nw_aligned8) {
        smem_nw[threadIdx.x] = ld_global_nc_u2_v(&norm_weight[threadIdx.x * 4]);
    }
    const bool out_of_place =
        (steps_b >= 2) &&
        (snap_base_slot >= 0) &&
        (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kZeroOutOfPlace) ||
         snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kMidpointOutOfPlace));
    const int midpoint_step =
        (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kMidpointOutOfPlace))
            ? gdn_verify_midpoint_step(steps_b)
            : -1;
    if (threadIdx.x == 0) {
        std::int32_t phys_final = slot;
        if (out_of_place) {
            const std::int32_t logical_final = snap_base_slot + b * snap_batch_stride + 0;
            if (logical_final >= 0) {
                if constexpr (UseSlotMap) {
                    phys_final = (ssm_slot_map != nullptr)
                        ? ld_global_en_s32(&ssm_slot_map[logical_final])
                        : logical_final;
                } else {
                    phys_final = logical_final;
                }
            } else {
                phys_final = -1;
            }
        }
        smem_final_slot = phys_final;
    }
    float a_log_val = 0.0f;
    float dt_bias_val = 0.0f;
    if (hw_id < steps_b && hl == 0) {
        const int t = hw_id;
        a_log_val = __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v]));
        dt_bias_val = __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v]));
        std::int32_t phys_snap = -1;
        if (snap_base_slot >= 0 && t < steps_b - 1) {
            std::int32_t logical_snap = -1;
            if (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kAllStepsInPlace)) {
                logical_snap = snap_base_slot + b * snap_batch_stride + t;
            } else if (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kStride2InPlace)) {
                if ((t & 1) == 0) logical_snap = snap_base_slot + b * snap_batch_stride + t;
            } else if (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kMidpointOutOfPlace)) {
                if (midpoint_step >= 0 && t == midpoint_step) {
                    logical_snap = snap_base_slot + b * snap_batch_stride + 1;
                }
            }
            if (logical_snap >= 0) {
                if constexpr (UseSlotMap) {
                    phys_snap = (ssm_slot_map != nullptr)
                        ? ld_global_en_s32(&ssm_slot_map[logical_snap])
                        : logical_snap;
                } else {
                    phys_snap = logical_snap;
                }
            }
        }
        smem_snap[t] = phys_snap;
    }

    float8_v s_cur = load_row_pdl(v0);

    gdn_pdl_wait_primary();

    // 等待前序核函数信号返回后：在 256 位 GDDR7 初始状态读取完成期间，
    // 由半线程束 0..steps_b-1 并行准备所有步骤的 Q、K、V、decay、beta 写入共享内存。
    if (hw_id < steps_b) {
        const unsigned hw_mask = (hw_id & 1) ? 0xffff0000u : 0x0000ffffu;
        const int t = hw_id;
        const std::int64_t tok =
            static_cast<std::int64_t>(row_start) + static_cast<std::int64_t>(t) * tok_step;
        const __nv_bfloat16* qkv_b = mixed_qkv + tok * mixed_qkv_stride;
        const __nv_bfloat16* q_ptr = qkv_b + h_qk * kGdnHeadDim + k_base;
        const __nv_bfloat16* k_ptr = qkv_b + kGdnQDim + h_qk * kGdnHeadDim + k_base;
        const __nv_bfloat16* v_ptr = qkv_b + kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v_base;
        const bool qkv_aligned16 =
            ((reinterpret_cast<std::uintptr_t>(mixed_qkv) & 15u) == 0u) &&
            ((mixed_qkv_stride & 7) == 0);

        float q0, q1, q2, q3, q4, q5, q6, q7;
        float k0, k1, k2, k3, k4, k5, k6, k7;
        if (qkv_aligned16) {
            const uint4 qu = ld_global_en_u4_v(reinterpret_cast<const uint4*>(q_ptr));
            const uint4 ku = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr));
            const float2 q01 = bf16x2_to_f2_fast(qu.x), q23 = bf16x2_to_f2_fast(qu.y);
            const float2 q45 = bf16x2_to_f2_fast(qu.z), q67 = bf16x2_to_f2_fast(qu.w);
            const float2 k01 = bf16x2_to_f2_fast(ku.x), k23 = bf16x2_to_f2_fast(ku.y);
            const float2 k45 = bf16x2_to_f2_fast(ku.z), k67 = bf16x2_to_f2_fast(ku.w);
            q0 = q01.x; q1 = q01.y; q2 = q23.x; q3 = q23.y;
            q4 = q45.x; q5 = q45.y; q6 = q67.x; q7 = q67.y;
            k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
            k4 = k45.x; k5 = k45.y; k6 = k67.x; k7 = k67.y;

            if constexpr (kRowsPerHW == 8) {
                reinterpret_cast<uint4*>(smem_v[t])[hl] =
                    ld_global_en_u4_v(reinterpret_cast<const uint4*>(v_ptr + hl * 8));
            } else if constexpr (kRowsPerHW == 4) {
                reinterpret_cast<uint2*>(smem_v[t])[hl] =
                    ld_global_en_u2_v(v_ptr + hl * 4);
            } else if constexpr (kRowsPerHW == 2) {
                reinterpret_cast<std::uint32_t*>(smem_v[t])[hl] =
                    ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(v_ptr + hl * 2));
            } else {
                smem_v[t][hl] = ld_global_en_bf16_v(&v_ptr[hl]);
            }
        } else {
            q0 = __bfloat162float(ld_global_ca_bf16(&q_ptr[0]));
            q1 = __bfloat162float(ld_global_ca_bf16(&q_ptr[1]));
            q2 = __bfloat162float(ld_global_ca_bf16(&q_ptr[2]));
            q3 = __bfloat162float(ld_global_ca_bf16(&q_ptr[3]));
            q4 = __bfloat162float(ld_global_ca_bf16(&q_ptr[4]));
            q5 = __bfloat162float(ld_global_ca_bf16(&q_ptr[5]));
            q6 = __bfloat162float(ld_global_ca_bf16(&q_ptr[6]));
            q7 = __bfloat162float(ld_global_ca_bf16(&q_ptr[7]));
            k0 = __bfloat162float(ld_global_ca_bf16(&k_ptr[0]));
            k1 = __bfloat162float(ld_global_ca_bf16(&k_ptr[1]));
            k2 = __bfloat162float(ld_global_ca_bf16(&k_ptr[2]));
            k3 = __bfloat162float(ld_global_ca_bf16(&k_ptr[3]));
            k4 = __bfloat162float(ld_global_ca_bf16(&k_ptr[4]));
            k5 = __bfloat162float(ld_global_ca_bf16(&k_ptr[5]));
            k6 = __bfloat162float(ld_global_ca_bf16(&k_ptr[6]));
            k7 = __bfloat162float(ld_global_ca_bf16(&k_ptr[7]));
            #pragma unroll
            for (int r = 0; r < kRowsPerHW; ++r) {
                smem_v[t][hl * kRowsPerHW + r] = ld_global_ca_bf16(&v_ptr[hl * kRowsPerHW + r]);
            }
        }

        if (use_qk_l2norm) {
            const float q_sq = halfwarp_reduce_sum_mask(
                fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, fmaf(q3, q3,
                fmaf(q4, q4, fmaf(q5, q5, fmaf(q6, q6, q7 * q7))))))), hw_mask);
            const float k_sq = halfwarp_reduce_sum_mask(
                fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, fmaf(k3, k3,
                fmaf(k4, k4, fmaf(k5, k5, fmaf(k6, k6, k7 * k7))))))), hw_mask);
            const float q_inv = fast_rsqrt_f32(q_sq + kGdnL2Eps) * scale;
            const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
            q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;
            q4 *= q_inv; q5 *= q_inv; q6 *= q_inv; q7 *= q_inv;
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
            k4 *= k_inv; k5 *= k_inv; k6 *= k_inv; k7 *= k_inv;
        } else {
            q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;
            q4 *= scale; q5 *= scale; q6 *= scale; q7 *= scale;
        }

        reinterpret_cast<float4*>(smem_q[t])[hl * 2 + 0] = make_float4(q0, q1, q2, q3);
        reinterpret_cast<float4*>(smem_q[t])[hl * 2 + 1] = make_float4(q4, q5, q6, q7);
        reinterpret_cast<float4*>(smem_k[t])[hl * 2 + 0] = make_float4(k0, k1, k2, k3);
        reinterpret_cast<float4*>(smem_k[t])[hl * 2 + 1] = make_float4(k4, k5, k6, k7);

        if (hl == 0) {
            const std::int64_t ba_base = tok * ba_stride;
            const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + h_v]));
            const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]));
            float decay = 0.0f, beta = 0.0f;
            fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, decay, beta);
            smem_decay[t] = decay;
            smem_beta[t] = beta;
        }
    }
    __syncthreads();

    // Row-outer, step-inner recurrence with software-pipelined 256-bit LDG.E.NA.EFL2.LTC128B.256
    // prefetch of row r+1 while row r steps through t = 0..steps-1 in registers!
    // When VSplits == 8 (kRowsPerHW == 1, B=1), hold s_final in registers and defer the
    // 2.0 MiB/layer final_slot writeback until AFTER out_gated + early launch release (overlapped with out_proj!).
    float8_v s_final{};
    #pragma unroll 1
    for (int r = 0; r < kRowsPerHW; ++r) {
        float8_v s = s_cur;
        if constexpr (kRowsPerHW >= 2) {
            if (r + 1 < kRowsPerHW) {
                s_cur = load_row(v0 + r + 1);
            }
        }
        const int v_local = hw_id * kRowsPerHW + r;
        const int v = v_base + v_local;

        #pragma unroll 1
        for (int t = 0; t < steps_b; ++t) {
            const float decay = smem_decay[t];
            const float beta = smem_beta[t];
            const float v_val = __bfloat162float(smem_v[t][v_local]);
            const float4 kl = reinterpret_cast<const float4*>(smem_k[t])[hl * 2 + 0];
            const float4 kh = reinterpret_cast<const float4*>(smem_k[t])[hl * 2 + 1];

            s.a0 *= decay; s.a1 *= decay; s.a2 *= decay; s.a3 *= decay;
            s.a4 *= decay; s.a5 *= decay; s.a6 *= decay; s.a7 *= decay;

            const float kv_mem = halfwarp_reduce_sum(
                fmaf(s.a0, kl.x, fmaf(s.a1, kl.y, fmaf(s.a2, kl.z, fmaf(s.a3, kl.w,
                fmaf(s.a4, kh.x, fmaf(s.a5, kh.y, fmaf(s.a6, kh.z, s.a7 * kh.w))))))));
            const float delta = (v_val - kv_mem) * beta;

            s.a0 = fmaf(delta, kl.x, s.a0); s.a1 = fmaf(delta, kl.y, s.a1);
            s.a2 = fmaf(delta, kl.z, s.a2); s.a3 = fmaf(delta, kl.w, s.a3);
            s.a4 = fmaf(delta, kh.x, s.a4); s.a5 = fmaf(delta, kh.y, s.a5);
            s.a6 = fmaf(delta, kh.z, s.a6); s.a7 = fmaf(delta, kh.w, s.a7);

            const std::int32_t phys_snap = smem_snap[t];
            if (phys_snap >= 0) {
                float* snap_ptr =
                    ssm_state + static_cast<std::int64_t>(phys_snap) * slot_stride +
                    head_mat_off + static_cast<std::int64_t>(v) * kGdnHeadDim + k_base;
                if (state_aligned32) {
                    st_global_na_v8_f32(snap_ptr, s);
                } else {
                    st_global_na_f4(reinterpret_cast<float4*>(snap_ptr),
                                    make_float4(s.a0, s.a1, s.a2, s.a3));
                    st_global_na_f4(reinterpret_cast<float4*>(snap_ptr + 4),
                                    make_float4(s.a4, s.a5, s.a6, s.a7));
                }
            }

            // Load ql/qh AFTER kl/kh are dead so REG drops 68 -> <=64 (4 CTAs/SM on B=2..4!).
            const float4 ql = reinterpret_cast<const float4*>(smem_q[t])[hl * 2 + 0];
            const float4 qh = reinterpret_cast<const float4*>(smem_q[t])[hl * 2 + 1];
            const float out_v = halfwarp_reduce_sum(
                fmaf(s.a0, ql.x, fmaf(s.a1, ql.y, fmaf(s.a2, ql.z, fmaf(s.a3, ql.w,
                fmaf(s.a4, qh.x, fmaf(s.a5, qh.y, fmaf(s.a6, qh.z, s.a7 * qh.w))))))));
            if (hl == 0) {
                smem_core[t][v_local] = out_v;
            }
        }

        if constexpr (VSplits == 8) {
            s_final = s;
        } else {
            // Write final updated FP32 ssm_state ONCE from registers via 256-bit STG.E.NA.ENL2.256
            // into smem_final_slot (== slot in-place; == map[snap+0] in out-of-place modes).
            const std::int32_t final_slot = smem_final_slot;
            if (final_slot >= 0) {
                float* state_ptr =
                    ssm_state + static_cast<std::int64_t>(final_slot) * slot_stride +
                    head_mat_off + static_cast<std::int64_t>(v) * kGdnHeadDim + k_base;
                if (state_aligned32) {
                    st_global_na_v8_f32(state_ptr, s);
                } else {
                    st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                                    make_float4(s.a0, s.a1, s.a2, s.a3));
                    st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                                    make_float4(s.a4, s.a5, s.a6, s.a7));
                }
            }
        }
    }
    __syncthreads();

    if constexpr (VSplits == 1) {
        // 单线程块路径：无需原子操作、无需临时显存读写、无需第 2 次同步栅栏。
        // Warps 0..steps_b-1 run all steps' RMSNorm + sigmoid(z) IN PARALLEL from smem_core,
        // using the exact 8x16-row tree reduction (100% bit-exact to VSplits=8!).
        const int warp_id = threadIdx.x >> 5;
        const int lane_id = threadIdx.x & 31;
        if (warp_id < steps_b) {
            const int t = warp_id;
            const std::int64_t tok =
                static_cast<std::int64_t>(row_start) + static_cast<std::int64_t>(t) * tok_step;
            const std::int64_t head_t = tok * kGdnNumVHeads + h_v;

            float my_blk_sq = 0.0f;
            if (lane_id < 8) {
                const float4* cp = reinterpret_cast<const float4*>(&smem_core[t][lane_id * 16]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 cv = cp[i];
                    my_blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, my_blk_sq))));
                }
            }
            const float p0 = __shfl_sync(0xffffffffu, my_blk_sq, 0);
            const float p1 = __shfl_sync(0xffffffffu, my_blk_sq, 1);
            const float p2 = __shfl_sync(0xffffffffu, my_blk_sq, 2);
            const float p3 = __shfl_sync(0xffffffffu, my_blk_sq, 3);
            const float p4 = __shfl_sync(0xffffffffu, my_blk_sq, 4);
            const float p5 = __shfl_sync(0xffffffffu, my_blk_sq, 5);
            const float p6 = __shfl_sync(0xffffffffu, my_blk_sq, 6);
            const float p7 = __shfl_sync(0xffffffffu, my_blk_sq, 7);
            const float total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
            const float inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

            const int d_base = lane_id * 4;
            const float4 cv = reinterpret_cast<const float4*>(smem_core[t])[lane_id];
            const __nv_bfloat16* z_ptr = z + tok * z_row_stride + h_v * kGdnHeadDim + d_base;
            const __nv_bfloat16* w_ptr = norm_weight + d_base;
            __nv_bfloat16* o_ptr = out_gated + head_t * kGdnHeadDim + d_base;

            const bool epilogue_vec =
                ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) && ((z_row_stride & 3) == 0) &&
                nw_aligned8 &&
                ((reinterpret_cast<std::uintptr_t>(out_gated) & 7u) == 0u);

            if (epilogue_vec) {
                const uint2 zu = ld_global_en_u2_v(z_ptr);
                const uint2 wu = smem_nw[lane_id];
                const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
                const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
                const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                    cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                    cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
                const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                    cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                    cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
                st_global_u2(o_ptr, make_uint2(o01, o23));
            } else {
                const float c_arr[4] = {cv.x, cv.y, cv.z, cv.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float w_val = __bfloat162float(w_ptr[i]);
                    const float z_val = __bfloat162float(ld_global_en_bf16_v(&z_ptr[i]));
                    o_ptr[i] = __float2bfloat16_rn(c_arr[i] * inv * w_val * fast_sigmoid_tanh_f32(z_val));
                }
            }
        }
        gdn_pdl_trigger_launch();
        return;
    }

    const bool core_aligned16 = (reinterpret_cast<std::uintptr_t>(core_fp32_scratch) & 15u) == 0u;
    const bool psq_aligned16 = (reinterpret_cast<std::uintptr_t>(partial_sq_scratch) & 15u) == 0u;

    // Parallel Warp-0 publish: steps_b * kChunks16 <= 8 * 4 = 32 <= 32 lanes publish all
    // core_fp32 + partial_sq chunks in parallel, followed by GPU-scope fence + 1 acq_rel atomic.
    if (threadIdx.x < 32) {
        const int total_chunks = steps_b * kChunks16;
        if (threadIdx.x < total_chunks) {
            const int t = threadIdx.x / kChunks16;
            const int c = threadIdx.x % kChunks16;
            const std::int64_t tok =
                static_cast<std::int64_t>(row_start) + static_cast<std::int64_t>(t) * tok_step;
            const std::int64_t head_t = tok * kGdnNumVHeads + h_v;
            float* core_head = core_fp32_scratch + head_t * kGdnHeadDim;
            float blk_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = reinterpret_cast<const float4*>(&smem_core[t][c * 16 + i * 4])[0];
                if (core_aligned16) {
                    st_global_cg_f4(reinterpret_cast<float4*>(&core_head[v_base + c * 16 + i * 4]), cv);
                } else {
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 0], cv.x);
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 1], cv.y);
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 2], cv.z);
                    st_global_cg_f32(&core_head[v_base + c * 16 + i * 4 + 3], cv.w);
                }
                blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, blk_sq))));
            }
            st_global_cg_f32(&partial_sq_scratch[head_t * 8 + v_split * kChunks16 + c], blk_sq);
        }
        // All lanes wrote via st.global.cg (STG.E.STRONG.GPU); __syncwarp() + lane-0
        // atom.global.acq_rel.gpu emits 1 MEMBAR.ALL.GPU + 1 CCTL.IVALL (no duplicate fence!).
        __syncwarp();
        if (threadIdx.x == 0) {
            const std::int32_t prev = atomic_add_acq_rel_gpu_s32(&done_count[head_global], 1);
            const bool is_last = (prev == VSplits - 1);
            if (is_last) {
                st_global_cg_s32(&done_count[head_global], 0);
            }
            smem_is_last = is_last;
        }
    }
    __syncthreads();

    if (smem_is_last) {
        // Last split for (b, h_v): warps 0..steps_b-1 run all steps' RMSNorm + sigmoid(z) IN PARALLEL!
        const int warp_id = threadIdx.x >> 5;
        const int lane_id = threadIdx.x & 31;
        if (warp_id < steps_b) {
            const int t = warp_id;
            const std::int64_t tok =
                static_cast<std::int64_t>(row_start) + static_cast<std::int64_t>(t) * tok_step;
            const std::int64_t head_t = tok * kGdnNumVHeads + h_v;

            float inv = 0.0f;
            if (lane_id == 0) {
                const float* psq_ptr = partial_sq_scratch + head_t * 8;
                float total_sq = 0.0f;
                if (psq_aligned16) {
                    const float4 p0 = ld_global_cg_f4(reinterpret_cast<const float4*>(psq_ptr + 0));
                    const float4 p1 = ld_global_cg_f4(reinterpret_cast<const float4*>(psq_ptr + 4));
                    total_sq = (((p0.x + p0.y) + p0.z) + p0.w) + (((p1.x + p1.y) + p1.z) + p1.w);
                } else {
                    const float p0 = ld_global_cg_f32(psq_ptr + 0);
                    const float p1 = ld_global_cg_f32(psq_ptr + 1);
                    const float p2 = ld_global_cg_f32(psq_ptr + 2);
                    const float p3 = ld_global_cg_f32(psq_ptr + 3);
                    const float p4 = ld_global_cg_f32(psq_ptr + 4);
                    const float p5 = ld_global_cg_f32(psq_ptr + 5);
                    const float p6 = ld_global_cg_f32(psq_ptr + 6);
                    const float p7 = ld_global_cg_f32(psq_ptr + 7);
                    total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
                }
                inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);
            }
            inv = __shfl_sync(0xffffffffu, inv, 0);

            const int d_base = lane_id * 4;
            const float* core_head = core_fp32_scratch + head_t * kGdnHeadDim;
            const __nv_bfloat16* z_ptr = z + tok * z_row_stride + h_v * kGdnHeadDim + d_base;
            const __nv_bfloat16* w_ptr = norm_weight + d_base;
            __nv_bfloat16* o_ptr = out_gated + head_t * kGdnHeadDim + d_base;

            const bool epilogue_vec =
                core_aligned16 &&
                ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) && ((z_row_stride & 3) == 0) &&
                nw_aligned8 &&
                ((reinterpret_cast<std::uintptr_t>(out_gated) & 7u) == 0u);

            if (epilogue_vec) {
                const float4 cv = ld_global_cg_f4(reinterpret_cast<const float4*>(&core_head[d_base]));
                const uint2 zu = ld_global_en_u2_v(z_ptr);
                const uint2 wu = smem_nw[lane_id];
                const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
                const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
                const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                    cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                    cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
                const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                    cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                    cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
                st_global_u2(o_ptr, make_uint2(o01, o23));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float c_val = ld_global_cg_f32(&core_head[d_base + i]);
                    const float w_val = __bfloat162float(w_ptr[i]);
                    const float z_val = __bfloat162float(ld_global_en_bf16_v(&z_ptr[i]));
                    o_ptr[i] = __float2bfloat16_rn(c_val * inv * w_val * fast_sigmoid_tanh_f32(z_val));
                }
            }
        }
    }
    if constexpr (VSplits == 8) {
        // Release downstream out_proj to start waiting/prefetching NOW while 2.0 MiB/layer final_slot flushes!
        __syncthreads();
        gdn_pdl_trigger_launch();
        const std::int32_t final_slot = smem_final_slot;
        if (final_slot >= 0) {
            float* state_ptr =
                ssm_state + static_cast<std::int64_t>(final_slot) * slot_stride +
                head_mat_off + static_cast<std::int64_t>(v0) * kGdnHeadDim + k_base;
            if (state_aligned32) {
                st_global_na_v8_f32(state_ptr, s_final);
            } else {
                st_global_na_f4(reinterpret_cast<float4*>(state_ptr),
                                make_float4(s_final.a0, s_final.a1, s_final.a2, s_final.a3));
                st_global_na_f4(reinterpret_cast<float4*>(state_ptr + 4),
                                make_float4(s_final.a4, s_final.a5, s_final.a6, s_final.a7));
            }
        }
    } else {
        gdn_pdl_trigger_launch();
    }
}

template <bool UseSlotMap, int VSplits>
__global__ __launch_bounds__(256, 4) void gdn_recurrent_verify_multistep_vsplit_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    int snapshot_mode,
    const std::int32_t* __restrict__ cu_seqlens_q = nullptr) {
    gdn_recurrent_verify_multistep_impl<UseSlotMap, VSplits>(
        mixed_qkv, z, ba, a_log, dt_bias, norm_weight,
        ssm_state, ssm_state_indices, ssm_slot_map,
        core_fp32_scratch, partial_sq_scratch, done_count, out_gated,
        steps, batch_size, snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride, slot_stride,
        scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
}

__global__ __launch_bounds__(256, 4) void gdn_recurrent_verify_multistep_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    gdn_recurrent_verify_multistep_impl<false, GdnDecodeFusedScratch::kVSplits>(
        mixed_qkv, z, ba, a_log, dt_bias, norm_weight,
        ssm_state, ssm_state_indices, nullptr,
        core_fp32_scratch, partial_sq_scratch, done_count, out_gated,
        steps, batch_size, snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride, slot_stride,
        scale, eps, use_qk_l2norm);
}

__global__ __launch_bounds__(256, 4) void gdn_recurrent_verify_multistep_mapped_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    gdn_recurrent_verify_multistep_impl<true, GdnDecodeFusedScratch::kVSplits>(
        mixed_qkv, z, ba, a_log, dt_bias, norm_weight,
        ssm_state, ssm_state_indices, ssm_slot_map,
        core_fp32_scratch, partial_sq_scratch, done_count, out_gated,
        steps, batch_size, snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride, slot_stride,
        scale, eps, use_qk_l2norm, /*snapshot_mode=*/0);
}

// ============================================================================
// 3c-rollback. gdn_ssm_rollback_recompute_1step[_all_layers]_kernel
//     Exact 1-step FP32 GDN SSM rollback recompute for stride-2 sparse
//     snapshots (0-ULP bit-exact to full per-step snapshots in
//     gdn_recurrent_verify_multistep_impl).
//     - Early-exits immediately unless 0 <= accepted < steps - 1 && (accepted & 1) == 1.
//     - Uses exact same BF16->FP32 unpack, L2-norm fast_rsqrt_f32, fast_compute_g_beta,
//       FMA dot/update order, 256-bit ld.global.L1::evict_first.L2::evict_first.v8.f32
//       and st.global.L1::no_allocate.v8.f32 (no immediate-evict store STG.E.EF, no .nc on mutable
//       buffers, ZERO shared memory, STACK:0, LOCAL:0).
// ============================================================================
template <int VSplits>
__device__ __forceinline__ void gdn_ssm_rollback_recompute_1step_impl(
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const std::int32_t* __restrict__ state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    const std::int32_t* __restrict__ accepted_dev,
    int b,
    int h_v,
    int v_split,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    bool use_qk_l2norm) {
    static_assert(VSplits == 1 || VSplits == 8, "VSplits must be 1 or 8");
    constexpr int kRowsPerBlock = kGdnHeadDim / VSplits;   // 128 or 16
    constexpr int kHalfWarps = 16;                         // 256 / 16
    constexpr int kRowsPerHW = kRowsPerBlock / kHalfWarps; // 8 or 1

    if (b >= batch_size || steps <= 1 || snap_base_slot < 0) return;
    if (ssm_state == nullptr || a_log == nullptr || dt_bias == nullptr) return;

    const std::int32_t accepted = ld_global_en_s32(&accepted_dev[b]);
    if (accepted < 0 || accepted >= steps - 1 || (accepted & 1) == 0) return;

    const std::int32_t logical_dst = ld_global_en_s32(&state_indices[b]);
    if (logical_dst < 0) return;
    const std::int32_t logical_src =
        snap_base_slot + b * snap_batch_stride + (accepted - 1);
    if (logical_src < 0) return;

    std::int32_t phys_src = logical_src;
    std::int32_t phys_dst = logical_dst;
    if (ssm_slot_map != nullptr) {
        phys_src = ld_global_en_s32(&ssm_slot_map[logical_src]);
        phys_dst = ld_global_en_s32(&ssm_slot_map[logical_dst]);
        if (phys_src < 0 || phys_dst < 0) return;
    }

    const int hw_id = threadIdx.x >> 4; // 0..15
    const int hl = threadIdx.x & 15;    // 0..15
    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = hl * 8;
    const int v_base = v_split * kRowsPerBlock;
    const int v0 = v_base + hw_id * kRowsPerHW;
    const std::int64_t head_mat_off =
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim;
    const std::int64_t src_base_off =
        static_cast<std::int64_t>(phys_src) * slot_stride + head_mat_off + k_base;
    const std::int64_t dst_base_off =
        static_cast<std::int64_t>(phys_dst) * slot_stride + head_mat_off + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);

    auto load_src_row = [&](int v_row) -> float8_v {
        const float* p =
            ssm_state + src_base_off + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };

    float8_v s_cur = load_src_row(v0);

    const std::int64_t tok =
        static_cast<std::int64_t>(accepted) * batch_size + b;
    const __nv_bfloat16* qkv_b = conv_qkv + tok * conv_qkv_stride;
    const __nv_bfloat16* k_ptr = qkv_b + kGdnQDim + h_qk * kGdnHeadDim + k_base;
    const __nv_bfloat16* v_ptr = qkv_b + kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v0;
    const bool qkv_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(conv_qkv) & 15u) == 0u) &&
        ((conv_qkv_stride & 7) == 0);

    float k0, k1, k2, k3, k4, k5, k6, k7;
    float v_vals[kRowsPerHW];
    if (qkv_aligned16) {
        const uint4 ku = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr));
        const float2 k01 = bf16x2_to_f2_fast(ku.x), k23 = bf16x2_to_f2_fast(ku.y);
        const float2 k45 = bf16x2_to_f2_fast(ku.z), k67 = bf16x2_to_f2_fast(ku.w);
        k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
        k4 = k45.x; k5 = k45.y; k6 = k67.x; k7 = k67.y;

        if constexpr (kRowsPerHW == 8) {
            const uint4 vu = ld_global_en_u4_v(reinterpret_cast<const uint4*>(v_ptr));
            const float2 v01 = bf16x2_to_f2_fast(vu.x), v23 = bf16x2_to_f2_fast(vu.y);
            const float2 v45 = bf16x2_to_f2_fast(vu.z), v67 = bf16x2_to_f2_fast(vu.w);
            v_vals[0] = v01.x; v_vals[1] = v01.y; v_vals[2] = v23.x; v_vals[3] = v23.y;
            v_vals[4] = v45.x; v_vals[5] = v45.y; v_vals[6] = v67.x; v_vals[7] = v67.y;
        } else {
            v_vals[0] = __bfloat162float(ld_global_en_bf16_v(&v_ptr[0]));
        }
    } else {
        k0 = __bfloat162float(ld_global_ca_bf16(&k_ptr[0]));
        k1 = __bfloat162float(ld_global_ca_bf16(&k_ptr[1]));
        k2 = __bfloat162float(ld_global_ca_bf16(&k_ptr[2]));
        k3 = __bfloat162float(ld_global_ca_bf16(&k_ptr[3]));
        k4 = __bfloat162float(ld_global_ca_bf16(&k_ptr[4]));
        k5 = __bfloat162float(ld_global_ca_bf16(&k_ptr[5]));
        k6 = __bfloat162float(ld_global_ca_bf16(&k_ptr[6]));
        k7 = __bfloat162float(ld_global_ca_bf16(&k_ptr[7]));
        #pragma unroll
        for (int r = 0; r < kRowsPerHW; ++r) {
            v_vals[r] = __bfloat162float(ld_global_ca_bf16(&v_ptr[r]));
        }
    }

    if (use_qk_l2norm) {
        const float k_sq = halfwarp_reduce_sum(
            fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, fmaf(k3, k3,
            fmaf(k4, k4, fmaf(k5, k5, fmaf(k6, k6, k7 * k7))))))));
        const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
        k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
        k4 *= k_inv; k5 *= k_inv; k6 *= k_inv; k7 *= k_inv;
    }

    float decay = 0.0f, beta = 0.0f;
    if (hl == 0) {
        const float a_log_val = __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v]));
        const float dt_bias_val = __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v]));
        const std::int64_t ba_base = tok * ba_stride;
        const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + h_v]));
        const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]));
        fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, decay, beta);
    }
    const int src_lane = threadIdx.x & 16;
    decay = __shfl_sync(0xffffffffu, decay, src_lane);
    beta = __shfl_sync(0xffffffffu, beta, src_lane);

    #pragma unroll
    for (int r = 0; r < kRowsPerHW; ++r) {
        float8_v s = s_cur;
        if constexpr (kRowsPerHW >= 2) {
            if (r + 1 < kRowsPerHW) {
                s_cur = load_src_row(v0 + r + 1);
            }
        }

        s.a0 *= decay; s.a1 *= decay; s.a2 *= decay; s.a3 *= decay;
        s.a4 *= decay; s.a5 *= decay; s.a6 *= decay; s.a7 *= decay;

        const float kv_mem = halfwarp_reduce_sum(
            fmaf(s.a0, k0, fmaf(s.a1, k1, fmaf(s.a2, k2, fmaf(s.a3, k3,
            fmaf(s.a4, k4, fmaf(s.a5, k5, fmaf(s.a6, k6, s.a7 * k7))))))));
        const float delta = (v_vals[r] - kv_mem) * beta;

        s.a0 = fmaf(delta, k0, s.a0); s.a1 = fmaf(delta, k1, s.a1);
        s.a2 = fmaf(delta, k2, s.a2); s.a3 = fmaf(delta, k3, s.a3);
        s.a4 = fmaf(delta, k4, s.a4); s.a5 = fmaf(delta, k5, s.a5);
        s.a6 = fmaf(delta, k6, s.a6); s.a7 = fmaf(delta, k7, s.a7);

        float* dst_ptr =
            ssm_state + dst_base_off + static_cast<std::int64_t>(v0 + r) * kGdnHeadDim;
        if (state_aligned32) {
            st_global_na_v8_f32(dst_ptr, s);
        } else {
            st_global_na_f4(reinterpret_cast<float4*>(dst_ptr),
                            make_float4(s.a0, s.a1, s.a2, s.a3));
            st_global_na_f4(reinterpret_cast<float4*>(dst_ptr + 4),
                            make_float4(s.a4, s.a5, s.a6, s.a7));
        }
    }
}

__global__ __launch_bounds__(256, 4) void gdn_ssm_rollback_recompute_1step_kernel(
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const std::int32_t* __restrict__ state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    const std::int32_t* __restrict__ accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm) {
    (void)scale;
    const int b = static_cast<int>(blockIdx.y);
    const int h_v = static_cast<int>(blockIdx.x) / 8;
    const int v_split = static_cast<int>(blockIdx.x) % 8;
    gdn_ssm_rollback_recompute_1step_impl<8>(
        ssm_state, a_log, dt_bias, conv_qkv, ba,
        state_indices, ssm_slot_map, accepted_dev,
        b, h_v, v_split, batch_size, steps, snap_base_slot, snap_batch_stride,
        conv_qkv_stride, ba_stride, slot_stride, use_qk_l2norm);
}

__global__ __launch_bounds__(256, 4) void gdn_ssm_rollback_recompute_1step_all_layers_kernel(
    float* const* __restrict__ ssm_state_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ a_log_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ dt_bias_ptrs_dev,
    const __nv_bfloat16* __restrict__ conv_qkv_all,
    const __nv_bfloat16* __restrict__ ba_all,
    const std::int32_t* __restrict__ state_indices_dev,
    const std::int32_t* __restrict__ ssm_slot_map_dev,
    const std::int32_t* __restrict__ accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm) {
    (void)scale;
    const int h_v = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= batch_size || layer >= kGdnNumLayers || steps <= 1 || snap_base_slot < 0) return;

    // Fast uniform early-exit BEFORE chasing per-layer pointer tables.
    const std::int32_t accepted = ld_global_en_s32(&accepted_dev[b]);
    if (accepted < 0 || accepted >= steps - 1 || (accepted & 1) == 0) return;

    float* ssm_state = ld_global_en_ptr(&ssm_state_ptrs_dev[layer]);
    if (ssm_state == nullptr) return;
    const __nv_bfloat16* a_log = ld_global_en_ptr(&a_log_ptrs_dev[layer]);
    const __nv_bfloat16* dt_bias = ld_global_en_ptr(&dt_bias_ptrs_dev[layer]);
    const std::int64_t M = static_cast<std::int64_t>(steps) * batch_size;
    const __nv_bfloat16* conv_qkv =
        conv_qkv_all + static_cast<std::int64_t>(layer) * M * kGdnConvDim;
    const __nv_bfloat16* ba =
        ba_all + static_cast<std::int64_t>(layer) * M * kGdnBaDim;

    gdn_ssm_rollback_recompute_1step_impl<1>(
        ssm_state, a_log, dt_bias, conv_qkv, ba,
        state_indices_dev, ssm_slot_map_dev, accepted_dev,
        b, h_v, /*v_split=*/0, batch_size, steps, snap_base_slot, snap_batch_stride,
        static_cast<std::int64_t>(kGdnConvDim),
        static_cast<std::int64_t>(kGdnBaDim),
        slot_stride, use_qk_l2norm);
}

// ============================================================================
// 3c-rollback-ksteps. gdn_ssm_rollback_recompute_ksteps[_all_layers]_kernel
//     Exact k-step (1 <= k <= steps-1) FP32 GDN SSM rollback recompute for
//     out-of-place zero-snapshot (midpoint_step < 0) and 1-midpoint
//     (midpoint_step >= 0) verify modes.
//     - Reads src state ONCE (256-bit ld.global.L1::evict_first.L2::evict_first.v8.f32),
//       prepares all k steps' K, V, decay, beta in parallel across half-warps 0..k-1
//       while the initial 256-bit GDDR7 load completes, runs all k exact FP32
//       recurrence steps in registers, and writes dst state ONCE (256-bit
//       st.global.L1::no_allocate.v8.f32).
//     - 0-ULP bit-exact IEEE FP32 parity vs gdn_recurrent_verify_multistep_impl!
//     - 5.3 KiB smem, 4 CTAs/SM, STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.
// ============================================================================
template <int VSplits>
__device__ __forceinline__ void gdn_ssm_rollback_recompute_ksteps_impl(
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const std::int32_t* __restrict__ state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    const std::int32_t* __restrict__ accepted_dev,
    const std::int32_t* __restrict__ active_batch_size_dev,
    int b,
    int h_v,
    int v_split,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    bool use_qk_l2norm,
    int row_start,
    int tok_step) {
    static_assert(VSplits == 1 || VSplits == 8, "VSplits must be 1 or 8");
    constexpr int kRowsPerBlock = kGdnHeadDim / VSplits;    // 128 or 16
    constexpr int kHalfWarps = 16;                          // 256 / 16
    constexpr int kRowsPerHW = kRowsPerBlock / kHalfWarps;  // 8 or 1
    constexpr int kMaxRollbackSteps = kGdnMaxVerifySteps - 1; // 7

    if (b >= max_batch_size || steps <= 1 || steps > kGdnMaxVerifySteps) return;
    if (active_batch_size_dev != nullptr) {
        const std::int32_t active_b = ld_global_en_s32(active_batch_size_dev);
        if (b >= active_b) return;
    }
    if (ssm_state == nullptr || a_log == nullptr || dt_bias == nullptr) return;

    const std::int32_t accepted = ld_global_en_s32(&accepted_dev[b]);
    if (accepted < 0 || accepted >= steps - 1) return;

    const bool use_mid = (midpoint_step >= 0 && midpoint_step < steps - 1 && snap_base_slot >= 0);
    if (use_mid && accepted == midpoint_step) return;

    const std::int32_t logical_dst = ld_global_en_s32(&state_indices[b]);
    if (logical_dst < 0) return;

    int t_start = 0;
    std::int32_t logical_src = logical_dst;
    if (use_mid && accepted > midpoint_step) {
        t_start = midpoint_step + 1;
        logical_src = snap_base_slot + b * snap_batch_stride + 1;
        if (logical_src < 0) return;
    }

    std::int32_t phys_src = logical_src;
    std::int32_t phys_dst = logical_dst;
    if (ssm_slot_map != nullptr) {
        phys_src = ld_global_en_s32(&ssm_slot_map[logical_src]);
        phys_dst = ld_global_en_s32(&ssm_slot_map[logical_dst]);
        if (phys_src < 0 || phys_dst < 0) return;
    }

    const int k_steps = accepted - t_start + 1; // in [1, kMaxRollbackSteps]
    const int hw_id = threadIdx.x >> 4; // 0..15
    const int hl = threadIdx.x & 15;    // 0..15
    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = hl * 8;
    const int v_base = v_split * kRowsPerBlock;
    const int v0 = v_base + hw_id * kRowsPerHW;
    const std::int64_t head_mat_off =
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim;
    const std::int64_t src_base_off =
        static_cast<std::int64_t>(phys_src) * slot_stride + head_mat_off + k_base;
    const std::int64_t dst_base_off =
        static_cast<std::int64_t>(phys_dst) * slot_stride + head_mat_off + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);

    auto load_src_row = [&](int v_row) -> float8_v {
        const float* p =
            ssm_state + src_base_off + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };

    __shared__ __align__(16) float smem_k[kMaxRollbackSteps][kGdnHeadDim];
    __shared__ __align__(16) __nv_bfloat16 smem_v[kMaxRollbackSteps][kRowsPerBlock];
    __shared__ float smem_decay[kMaxRollbackSteps];
    __shared__ float smem_beta[kMaxRollbackSteps];

    // Prefetch initial SSM row immediately so GDDR7 latency hides behind K/V/ba prep!
    float8_v s_cur = load_src_row(v0);

    if (hw_id < k_steps) {
        const unsigned hw_mask = (hw_id & 1) ? 0xffff0000u : 0x0000ffffu;
        const int s_idx = hw_id;
        const int t = t_start + s_idx;
        const std::int64_t tok =
            static_cast<std::int64_t>(row_start) + static_cast<std::int64_t>(t) * tok_step;
        const __nv_bfloat16* qkv_b = conv_qkv + tok * conv_qkv_stride;
        const __nv_bfloat16* k_ptr = qkv_b + kGdnQDim + h_qk * kGdnHeadDim + k_base;
        const __nv_bfloat16* v_ptr = qkv_b + kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v_base;
        const bool qkv_aligned16 =
            ((reinterpret_cast<std::uintptr_t>(conv_qkv) & 15u) == 0u) &&
            ((conv_qkv_stride & 7) == 0);

        float k0, k1, k2, k3, k4, k5, k6, k7;
        if (qkv_aligned16) {
            const uint4 ku = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr));
            const float2 k01 = bf16x2_to_f2_fast(ku.x), k23 = bf16x2_to_f2_fast(ku.y);
            const float2 k45 = bf16x2_to_f2_fast(ku.z), k67 = bf16x2_to_f2_fast(ku.w);
            k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
            k4 = k45.x; k5 = k45.y; k6 = k67.x; k7 = k67.y;

            if constexpr (kRowsPerHW == 8) {
                reinterpret_cast<uint4*>(smem_v[s_idx])[hl] =
                    ld_global_en_u4_v(reinterpret_cast<const uint4*>(v_ptr + hl * 8));
            } else {
                smem_v[s_idx][hl] = ld_global_en_bf16_v(&v_ptr[hl]);
            }
        } else {
            k0 = __bfloat162float(ld_global_ca_bf16(&k_ptr[0]));
            k1 = __bfloat162float(ld_global_ca_bf16(&k_ptr[1]));
            k2 = __bfloat162float(ld_global_ca_bf16(&k_ptr[2]));
            k3 = __bfloat162float(ld_global_ca_bf16(&k_ptr[3]));
            k4 = __bfloat162float(ld_global_ca_bf16(&k_ptr[4]));
            k5 = __bfloat162float(ld_global_ca_bf16(&k_ptr[5]));
            k6 = __bfloat162float(ld_global_ca_bf16(&k_ptr[6]));
            k7 = __bfloat162float(ld_global_ca_bf16(&k_ptr[7]));
            #pragma unroll
            for (int r = 0; r < kRowsPerHW; ++r) {
                smem_v[s_idx][hl * kRowsPerHW + r] = ld_global_ca_bf16(&v_ptr[hl * kRowsPerHW + r]);
            }
        }

        if (use_qk_l2norm) {
            const float k_sq = halfwarp_reduce_sum_mask(
                fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, fmaf(k3, k3,
                fmaf(k4, k4, fmaf(k5, k5, fmaf(k6, k6, k7 * k7))))))), hw_mask);
            const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
            k4 *= k_inv; k5 *= k_inv; k6 *= k_inv; k7 *= k_inv;
        }

        reinterpret_cast<float4*>(smem_k[s_idx])[hl * 2 + 0] = make_float4(k0, k1, k2, k3);
        reinterpret_cast<float4*>(smem_k[s_idx])[hl * 2 + 1] = make_float4(k4, k5, k6, k7);

        if (hl == 0) {
            const float a_log_val = __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v]));
            const float dt_bias_val = __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v]));
            const std::int64_t ba_base = tok * ba_stride;
            const float b_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + h_v]));
            const float a_val = __bfloat162float(ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]));
            float decay = 0.0f, beta = 0.0f;
            fast_compute_g_beta(a_val, b_val, a_log_val, dt_bias_val, decay, beta);
            smem_decay[s_idx] = decay;
            smem_beta[s_idx] = beta;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int r = 0; r < kRowsPerHW; ++r) {
        float8_v s = s_cur;
        if constexpr (kRowsPerHW >= 2) {
            if (r + 1 < kRowsPerHW) {
                s_cur = load_src_row(v0 + r + 1);
            }
        }
        const int v_local = hw_id * kRowsPerHW + r;
        const int v = v_base + v_local;

        #pragma unroll 1
        for (int s_idx = 0; s_idx < k_steps; ++s_idx) {
            const float decay = smem_decay[s_idx];
            const float beta = smem_beta[s_idx];
            const float v_val = __bfloat162float(smem_v[s_idx][v_local]);
            const float4 kl = reinterpret_cast<const float4*>(smem_k[s_idx])[hl * 2 + 0];
            const float4 kh = reinterpret_cast<const float4*>(smem_k[s_idx])[hl * 2 + 1];

            s.a0 *= decay; s.a1 *= decay; s.a2 *= decay; s.a3 *= decay;
            s.a4 *= decay; s.a5 *= decay; s.a6 *= decay; s.a7 *= decay;

            const float kv_mem = halfwarp_reduce_sum(
                fmaf(s.a0, kl.x, fmaf(s.a1, kl.y, fmaf(s.a2, kl.z, fmaf(s.a3, kl.w,
                fmaf(s.a4, kh.x, fmaf(s.a5, kh.y, fmaf(s.a6, kh.z, s.a7 * kh.w))))))));
            const float delta = (v_val - kv_mem) * beta;

            s.a0 = fmaf(delta, kl.x, s.a0); s.a1 = fmaf(delta, kl.y, s.a1);
            s.a2 = fmaf(delta, kl.z, s.a2); s.a3 = fmaf(delta, kl.w, s.a3);
            s.a4 = fmaf(delta, kh.x, s.a4); s.a5 = fmaf(delta, kh.y, s.a5);
            s.a6 = fmaf(delta, kh.z, s.a6); s.a7 = fmaf(delta, kh.w, s.a7);
        }

        float* dst_ptr =
            ssm_state + dst_base_off + static_cast<std::int64_t>(v) * kGdnHeadDim;
        if (state_aligned32) {
            st_global_na_v8_f32(dst_ptr, s);
        } else {
            st_global_na_f4(reinterpret_cast<float4*>(dst_ptr),
                            make_float4(s.a0, s.a1, s.a2, s.a3));
            st_global_na_f4(reinterpret_cast<float4*>(dst_ptr + 4),
                            make_float4(s.a4, s.a5, s.a6, s.a7));
        }
    }
}

__global__ __launch_bounds__(256, 4) void gdn_ssm_rollback_recompute_ksteps_kernel(
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const std::int32_t* __restrict__ state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    const std::int32_t* __restrict__ accepted_dev,
    const std::int32_t* __restrict__ active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm) {
    (void)scale;
    const int b = static_cast<int>(blockIdx.y);
    const int h_v = static_cast<int>(blockIdx.x) / 8;
    const int v_split = static_cast<int>(blockIdx.x) % 8;
    gdn_ssm_rollback_recompute_ksteps_impl<8>(
        ssm_state, a_log, dt_bias, conv_qkv, ba,
        state_indices, ssm_slot_map, accepted_dev, active_batch_size_dev,
        b, h_v, v_split, max_batch_size, steps, snap_base_slot, snap_batch_stride,
        midpoint_step, conv_qkv_stride, ba_stride, slot_stride, use_qk_l2norm,
        b, max_batch_size);
}

__global__ __launch_bounds__(256, 4) void gdn_ssm_rollback_recompute_ksteps_all_layers_kernel(
    float* const* __restrict__ ssm_state_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ a_log_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ dt_bias_ptrs_dev,
    const __nv_bfloat16* __restrict__ conv_qkv_all,
    const __nv_bfloat16* __restrict__ ba_all,
    const std::int32_t* __restrict__ state_indices_dev,
    const std::int32_t* __restrict__ ssm_slot_map_dev,
    const std::int32_t* __restrict__ accepted_dev,
    const std::int32_t* __restrict__ active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    const std::int32_t* __restrict__ cu_seqlens_q_dev,
    int total_tokens) {
    (void)scale;
    const int h_v = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= max_batch_size || layer >= kGdnNumLayers) return;
    if (active_batch_size_dev != nullptr) {
        const std::int32_t active_b = ld_global_en_s32(active_batch_size_dev);
        if (b >= active_b) return;
    }

    int row_start = b;
    int steps_b = steps;
    int tok_step = max_batch_size;
    std::int64_t layer_tokens = static_cast<std::int64_t>(steps) * max_batch_size;
    if (cu_seqlens_q_dev != nullptr) {
        row_start = ld_global_en_s32(&cu_seqlens_q_dev[b]);
        steps_b = ld_global_en_s32(&cu_seqlens_q_dev[b + 1]) - row_start;
        tok_step = 1;
        layer_tokens = static_cast<std::int64_t>(total_tokens);
    }
    if (steps_b <= 1 || steps_b > kGdnMaxVerifySteps) return;

    // Fast uniform early-exit BEFORE chasing per-layer pointer tables!
    const std::int32_t accepted = ld_global_en_s32(&accepted_dev[b]);
    if (accepted < 0 || accepted >= steps_b - 1) return;
    if (midpoint_step >= 0 && midpoint_step < steps_b - 1 && snap_base_slot >= 0 && accepted == midpoint_step) {
        return;
    }

    float* ssm_state = ld_global_en_ptr(&ssm_state_ptrs_dev[layer]);
    if (ssm_state == nullptr) return;
    const __nv_bfloat16* a_log = ld_global_en_ptr(&a_log_ptrs_dev[layer]);
    const __nv_bfloat16* dt_bias = ld_global_en_ptr(&dt_bias_ptrs_dev[layer]);
    const __nv_bfloat16* conv_qkv =
        conv_qkv_all + static_cast<std::int64_t>(layer) * layer_tokens * kGdnConvDim;
    const __nv_bfloat16* ba =
        ba_all + static_cast<std::int64_t>(layer) * layer_tokens * kGdnBaDim;

    gdn_ssm_rollback_recompute_ksteps_impl<1>(
        ssm_state, a_log, dt_bias, conv_qkv, ba,
        state_indices_dev, ssm_slot_map_dev, accepted_dev, /*active_batch_size_dev=*/nullptr,
        b, h_v, /*v_split=*/0, max_batch_size, steps_b, snap_base_slot, snap_batch_stride,
        midpoint_step,
        static_cast<std::int64_t>(kGdnConvDim),
        static_cast<std::int64_t>(kGdnBaDim),
        slot_stride, use_qk_l2norm,
        row_start, tok_step);
}

// ============================================================================
// 3d. gdn_recurrent_short_prefill_kernel
//     寄存器常驻的顺序 FP32 递归计算，使用 SM120 256 位流式读写访问状态。
//     每个半线程束负责 1 个 V 行（16 线程 x 8 FP32 = 128 维），软件流水线预取下一词元，
//     双树形 FMA 点积，并将衰减计算与 kv_mem 归约重叠执行。支持满足
//     v_splits * (blockDim.x / 16) == 128 的任意配置（例如 v_splits=32、blockDim=64 时，
//     B=1 可启动 1024 个线程块，以每计算单元 5-6 个线程块覆盖全部 188 个 SM120 计算单元）。
//     不使用共享内存，无 __syncthreads()，可变缓冲区不使用只读缓存，禁止立即回收缓存的写回指令（STG.E.EF），零线程栈帧，零本地显存。
// ============================================================================
__global__ __launch_bounds__(256, 4) void gdn_recurrent_short_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* initial_state,
    float* final_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride,
    float scale) {
    static_assert(sizeof(bool) == 1, "bool must be 1 byte for ld_global_ca_u8");

    const int seq = blockIdx.y;
    const std::int32_t slot =
        (cache_indices != nullptr) ? ld_global_en_s32(&cache_indices[seq]) : -1;
    if (slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t seq_start = ld_global_en_s32(&cu_seqlens[seq]);
    const std::int32_t seq_end = ld_global_en_s32(&cu_seqlens[seq + 1]);
    if (seq_end <= seq_start) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const bool has_init =
        ((has_initial_state == nullptr) ||
         (ld_global_en_u8(reinterpret_cast<const std::uint8_t*>(&has_initial_state[seq])) != 0)) &&
        (initial_state != nullptr);

    const int v_splits = gridDim.x / kGdnNumVHeads;
    const int rows_per_block = blockDim.x >> 4;
    const int h_v = blockIdx.x / v_splits;
    const int v_split = blockIdx.x % v_splits;
    const int hw_id = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int v = v_split * rows_per_block + hw_id;
    if (v >= kGdnHeadDim) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int h_qk = h_v / kGdnGroupRatio;
    const int k_base = hl * 8;
    const std::int64_t state_base =
        static_cast<std::int64_t>(slot) * slot_stride +
        static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim +
        static_cast<std::int64_t>(v) * kGdnHeadDim + k_base;
    const bool init_aligned32 =
        has_init && ((reinterpret_cast<std::uintptr_t>(initial_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);
    const bool final_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(final_state) & 31u) == 0u) &&
        ((slot_stride & 7) == 0);

    // SM120 核函数提前启动重叠：在 conv1d_prefill_writeback_state 收尾期间，
    // 先用 256 位绕过 L1、允许 L2 提前回收的读取指令加载互不重叠的 initial_state，
    // 然后严格等待前序核函数信号，再读取 q/k/v/g/beta。
    float8_v s;
    if (has_init) {
        const float* src_ptr = initial_state + state_base;
        if (init_aligned32) {
            s = ld_global_na_ef_v8_f32(src_ptr);
        } else {
            const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(src_ptr));
            const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(src_ptr + 4));
            s = float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        }
    } else {
        s = float8_v{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    gdn_pdl_wait_primary();

    const bool qk_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(q_in) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(k_in) & 15u) == 0u);

    if (qk_aligned16) {
        const __nv_bfloat16* q_ptr =
            q_in + static_cast<std::int64_t>(seq_start) * kGdnQDim + h_qk * kGdnHeadDim + k_base;
        const __nv_bfloat16* k_ptr =
            k_in + static_cast<std::int64_t>(seq_start) * kGdnKDim + h_qk * kGdnHeadDim + k_base;
        const __nv_bfloat16* v_ptr =
            v_in + static_cast<std::int64_t>(seq_start) * kGdnVDim + h_v * kGdnHeadDim + v;
        __nv_bfloat16* o_ptr =
            out_core + static_cast<std::int64_t>(seq_start) * kGdnVDim + h_v * kGdnHeadDim + v;
        const float* g_ptr = g_in + static_cast<std::int64_t>(seq_start) * kGdnNumVHeads + h_v;
        const float* b_ptr = beta_in + static_cast<std::int64_t>(seq_start) * kGdnNumVHeads + h_v;

        // Prologue prefetch for tok = seq_start (non-strong volatile load after waiting for the preceding kernel!).
        uint4 qu = ld_global_en_u4_v(reinterpret_cast<const uint4*>(q_ptr));
        uint4 ku = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr));
        __nv_bfloat16 v_bf = ld_global_en_bf16_v(v_ptr);
        float decay = ld_global_en_f32_v(g_ptr);
        float beta = ld_global_en_f32_v(b_ptr);

        #pragma unroll 1
        for (std::int32_t tok = seq_start; tok < seq_end; ++tok) {
            uint4 qu_n, ku_n;
            __nv_bfloat16 v_bf_n;
            float decay_n, beta_n;
            if (tok + 1 < seq_end) {
                qu_n = ld_global_en_u4_v(reinterpret_cast<const uint4*>(q_ptr + kGdnQDim));
                ku_n = ld_global_en_u4_v(reinterpret_cast<const uint4*>(k_ptr + kGdnKDim));
                v_bf_n = ld_global_en_bf16_v(v_ptr + kGdnVDim);
                decay_n = ld_global_en_f32_v(g_ptr + kGdnNumVHeads);
                beta_n = ld_global_en_f32_v(b_ptr + kGdnNumVHeads);
            }

            const float2 k01 = bf16x2_to_f2_fast(ku.x), k23 = bf16x2_to_f2_fast(ku.y);
            const float2 k45 = bf16x2_to_f2_fast(ku.z), k67 = bf16x2_to_f2_fast(ku.w);
            const float2 q01 = bf16x2_to_f2_fast(qu.x), q23 = bf16x2_to_f2_fast(qu.y);
            const float2 q45 = bf16x2_to_f2_fast(qu.z), q67 = bf16x2_to_f2_fast(qu.w);
            const float v_val = __bfloat162float(v_bf);

            // Compute un-decayed dot product first so s *= decay overlaps with reduction!
            const float kd_lo = fmaf(s.a0, k01.x, fmaf(s.a1, k01.y, fmaf(s.a2, k23.x, s.a3 * k23.y)));
            const float kd_hi = fmaf(s.a4, k45.x, fmaf(s.a5, k45.y, fmaf(s.a6, k67.x, s.a7 * k67.y)));
            s.a0 *= decay; s.a1 *= decay; s.a2 *= decay; s.a3 *= decay;
            s.a4 *= decay; s.a5 *= decay; s.a6 *= decay; s.a7 *= decay;
            const float kv_mem = halfwarp_reduce_sum(kd_lo + kd_hi) * decay;
            const float delta = (v_val - kv_mem) * beta;

            s.a0 = fmaf(delta, k01.x, s.a0); s.a1 = fmaf(delta, k01.y, s.a1);
            s.a2 = fmaf(delta, k23.x, s.a2); s.a3 = fmaf(delta, k23.y, s.a3);
            s.a4 = fmaf(delta, k45.x, s.a4); s.a5 = fmaf(delta, k45.y, s.a5);
            s.a6 = fmaf(delta, k67.x, s.a6); s.a7 = fmaf(delta, k67.y, s.a7);

            const float qd_lo = fmaf(s.a0, q01.x, fmaf(s.a1, q01.y, fmaf(s.a2, q23.x, s.a3 * q23.y)));
            const float qd_hi = fmaf(s.a4, q45.x, fmaf(s.a5, q45.y, fmaf(s.a6, q67.x, s.a7 * q67.y)));
            const float out_v = halfwarp_reduce_sum(qd_lo + qd_hi);
            if (hl == 0) {
                *o_ptr = __float2bfloat16_rn(out_v * scale);
            }

            q_ptr += kGdnQDim;
            k_ptr += kGdnKDim;
            v_ptr += kGdnVDim;
            o_ptr += kGdnVDim;
            g_ptr += kGdnNumVHeads;
            b_ptr += kGdnNumVHeads;
            qu = qu_n; ku = ku_n; v_bf = v_bf_n; decay = decay_n; beta = beta_n;
        }
    } else {
        #pragma unroll 1
        for (std::int32_t tok = seq_start; tok < seq_end; ++tok) {
            const __nv_bfloat16* q_ptr =
                q_in + static_cast<std::int64_t>(tok) * kGdnQDim + h_qk * kGdnHeadDim + k_base;
            const __nv_bfloat16* k_ptr =
                k_in + static_cast<std::int64_t>(tok) * kGdnKDim + h_qk * kGdnHeadDim + k_base;
            const float q0 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[0]));
            const float q1 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[1]));
            const float q2 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[2]));
            const float q3 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[3]));
            const float q4 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[4]));
            const float q5 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[5]));
            const float q6 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[6]));
            const float q7 = __bfloat162float(ld_global_ca_bf16_nv(&q_ptr[7]));
            const float k0 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[0]));
            const float k1 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[1]));
            const float k2 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[2]));
            const float k3 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[3]));
            const float k4 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[4]));
            const float k5 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[5]));
            const float k6 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[6]));
            const float k7 = __bfloat162float(ld_global_ca_bf16_nv(&k_ptr[7]));
            const std::int64_t gb_idx = static_cast<std::int64_t>(tok) * kGdnNumVHeads + h_v;
            const float decay = ld_global_ca_f32_nv(&g_in[gb_idx]);
            const float beta = ld_global_ca_f32_nv(&beta_in[gb_idx]);
            const std::int64_t vh_base = static_cast<std::int64_t>(tok) * kGdnVDim + h_v * kGdnHeadDim;
            const float v_val = __bfloat162float(ld_global_ca_bf16_nv(&v_in[vh_base + v]));

            s.a0 *= decay; s.a1 *= decay; s.a2 *= decay; s.a3 *= decay;
            s.a4 *= decay; s.a5 *= decay; s.a6 *= decay; s.a7 *= decay;
            const float kv_mem = halfwarp_reduce_sum(
                fmaf(s.a0, k0, fmaf(s.a1, k1, fmaf(s.a2, k2, fmaf(s.a3, k3,
                fmaf(s.a4, k4, fmaf(s.a5, k5, fmaf(s.a6, k6, s.a7 * k7))))))));
            const float delta = (v_val - kv_mem) * beta;
            s.a0 = fmaf(delta, k0, s.a0); s.a1 = fmaf(delta, k1, s.a1);
            s.a2 = fmaf(delta, k2, s.a2); s.a3 = fmaf(delta, k3, s.a3);
            s.a4 = fmaf(delta, k4, s.a4); s.a5 = fmaf(delta, k5, s.a5);
            s.a6 = fmaf(delta, k6, s.a6); s.a7 = fmaf(delta, k7, s.a7);
            const float out_v = halfwarp_reduce_sum(
                fmaf(s.a0, q0, fmaf(s.a1, q1, fmaf(s.a2, q2, fmaf(s.a3, q3,
                fmaf(s.a4, q4, fmaf(s.a5, q5, fmaf(s.a6, q6, s.a7 * q7))))))));
            if (hl == 0) {
                out_core[vh_base + v] = __float2bfloat16_rn(out_v * scale);
            }
        }
    }

    // Trigger downstream out_rmsnorm_gate BEFORE final_state writeback (disjoint buffers)!
    gdn_pdl_trigger_launch();

    // Write final FP32 state ONCE from registers via 256-bit STG.E.NA.ENL2.256 (safe when aliased).
    float* dst_ptr = final_state + state_base;
    if (final_aligned32) {
        st_global_na_v8_f32(dst_ptr, s);
    } else {
        st_global_na_f4(reinterpret_cast<float4*>(dst_ptr),
                        make_float4(s.a0, s.a1, s.a2, s.a3));
        st_global_na_f4(reinterpret_cast<float4*>(dst_ptr + 4),
                        make_float4(s.a4, s.a5, s.a6, s.a7));
    }
}

// ============================================================================
// 4. gdn_chunked_prefill_kernel
//    64-row chunked WY gated delta rule in FP32 accumulation with SM120
//    Tensor Cores (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32).
//    Static shared memory: ~42 KB (< 48 KB default limit).
// ============================================================================
__global__ __launch_bounds__(256, 2) void gdn_chunked_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* initial_state,
    float* final_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride,
    float scale) {
    constexpr int kC = kGdnChunkSize;
    constexpr int kD = kGdnHeadDim;
    constexpr int kBV = 32;

    const int h_v = blockIdx.x;
    const int seq = blockIdx.y;
    const int tid = threadIdx.x;
    const int h_qk = h_v / kGdnGroupRatio;

    const std::int32_t slot =
        (cache_indices != nullptr) ? ld_global_ca_s32(&cache_indices[seq]) : -1;
    if (slot < 0) return;

    const std::int32_t seq_start = ld_global_ca_s32(&cu_seqlens[seq]);
    const std::int32_t seq_end = ld_global_ca_s32(&cu_seqlens[seq + 1]);
    const int seq_len = seq_end - seq_start;
    if (seq_len <= 0) return;

    const bool has_init =
        ((has_initial_state == nullptr) ||
         (ld_global_ca_u8(reinterpret_cast<const std::uint8_t*>(&has_initial_state[seq])) != 0)) &&
        (initial_state != nullptr);

    const std::int64_t state_offset =
        static_cast<std::int64_t>(slot) * slot_stride +
        static_cast<std::int64_t>(h_v) * kD * kD;
    float* dst_state = final_state + state_offset;
    const float* init_ptr = has_init ? (initial_state + state_offset) : nullptr;

    __shared__ float smem_log_g[kC];
    __shared__ float smem_cp[kC];
    __shared__ float smem_gamma_end[kC];
    __shared__ float smem_beta[kC];
    __shared__ float smem_qk[kC];
    __shared__ __nv_bfloat16 smem_K[kC][kD];
    __shared__ float smem_A[kC][kC];
    __shared__ float smem_U[kC][kBV];

    for (int c_start = 0; c_start < seq_len; c_start += kC) {
        const int c_len = (seq_len - c_start < kC) ? (seq_len - c_start) : kC;
        const std::int32_t tok_base = seq_start + c_start;
        const float* src_state = (c_start == 0) ? init_ptr : dst_state;

        log_scan_64(g_in, tok_base, h_v, c_len,
                    smem_log_g, smem_cp, smem_gamma_end, beta_in, smem_beta);

        // Load K chunk [c_len, 128] BF16 into shared memory.
        for (int idx = tid; idx < c_len * kD; idx += blockDim.x) {
            const int t = idx / kD;
            const int d = idx % kD;
            smem_K[t][d] = ld_global_ca_bf16_nv(
                &k_in[static_cast<std::int64_t>(tok_base + t) * kGdnKDim + h_qk * kD + d]);
        }
        __syncthreads();

        // Build unit lower-triangular A using SM120 Tensor Cores for 64x64 K@K^T.
        mma_64x64_qk_or_kk(&smem_K[0][0], kD, smem_K, smem_log_g, smem_beta,
                           smem_A, c_len, /*is_kk_matrix=*/true);
        __syncthreads();

        invert_unit_lower_inplace_strided<kC>(smem_A, c_len);

        const float decay_end = smem_cp[c_len - 1];
        for (int v_tile = 0; v_tile < kD; v_tile += kBV) {
            for (int idx = tid; idx < c_len * kBV; idx += blockDim.x) {
                const int t = idx / kBV;
                const int vl = idx % kBV;
                const int v = v_tile + vl;
                float kh = 0.0f;
                if (src_state != nullptr) {
                    const float* srow = src_state + static_cast<std::int64_t>(v) * kD;
                    #pragma unroll 4
                    for (int d = 0; d < kD; ++d) {
                        kh += __bfloat162float(smem_K[t][d]) * ld_global_ca_f32_nv(&srow[d]);
                    }
                }
                const float v_val = __bfloat162float(ld_global_ca_bf16_nv(
                    &v_in[static_cast<std::int64_t>(tok_base + t) * kGdnVDim + h_v * kD + v]));
                smem_U[t][vl] = smem_beta[t] * (v_val - smem_cp[t] * kh);
            }
            __syncthreads();

            float u_reg[8];
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int idx = tid + step * 256;
                float acc = 0.0f;
                if (idx < c_len * kBV) {
                    const int t = idx / kBV;
                    const int vl = idx % kBV;
                    for (int s = 0; s <= t; ++s) {
                        acc += smem_A[t][s] * smem_U[s][vl];
                    }
                }
                u_reg[step] = acc;
            }
            __syncthreads();
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int idx = tid + step * 256;
                if (idx < c_len * kBV) {
                    const int t = idx / kBV;
                    const int vl = idx % kBV;
                    smem_U[t][vl] = u_reg[step];
                }
            }
            __syncthreads();

            for (int t = 0; t < c_len; ++t) {
                const __nv_bfloat16* qt =
                    q_in + static_cast<std::int64_t>(tok_base + t) * kGdnQDim + h_qk * kD;
                if (tid <= t) {
                    float dot = 0.0f;
                    #pragma unroll 4
                    for (int d = 0; d < kD; ++d) {
                        dot += __bfloat162float(ld_global_ca_bf16_nv(&qt[d])) *
                               __bfloat162float(smem_K[tid][d]);
                    }
                    smem_qk[tid] = dot * exp2f(smem_log_g[t] - smem_log_g[tid]);
                }
                __syncthreads();

                if (tid < kBV) {
                    const int v = v_tile + tid;
                    float qh = 0.0f;
                    if (src_state != nullptr) {
                        const float* srow = src_state + static_cast<std::int64_t>(v) * kD;
                        #pragma unroll 4
                        for (int d = 0; d < kD; ++d) {
                            qh += __bfloat162float(ld_global_ca_bf16_nv(&qt[d])) *
                                  ld_global_ca_f32_nv(&srow[d]);
                        }
                    }
                    float qku = 0.0f;
                    for (int s = 0; s <= t; ++s) qku += smem_qk[s] * smem_U[s][tid];
                    out_core[static_cast<std::int64_t>(tok_base + t) * kGdnVDim + h_v * kD + v] =
                        __float2bfloat16_rn((qh * smem_cp[t] + qku) * scale);
                }
                __syncthreads();
            }

            for (int idx = tid; idx < kBV * kD; idx += blockDim.x) {
                const int vl = idx / kD;
                const int d = idx % kD;
                const int v = v_tile + vl;
                const std::int64_t sidx = static_cast<std::int64_t>(v) * kD + d;
                float acc = (src_state != nullptr) ? (ld_global_ca_f32_nv(&src_state[sidx]) * decay_end) : 0.0f;
                for (int s = 0; s < c_len; ++s) {
                    acc += (smem_U[s][vl] * smem_gamma_end[s]) * __bfloat162float(smem_K[s][d]);
                }
                dst_state[sidx] = acc;
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 4b. gdn_cp_chunk_local_kernel
//     Context-Parallel Pass 1: Grid = (32, total_chunks), Block = 256.
//     Runs ALL 64-row chunks across ALL sequences in parallel on 188 SM120 SMs!
//     Uses SM120 BF16->FP32 Tensor Cores (ZERO TF32!) for ALL 6 GEMMs:
//     - K@K^T & Q@K^T via ldmatrix on XOR-swizzled smem_K[64][128] (no K transpose!)
//     - Exact 3-term 24-bit IEEE FP32 (hi + mid + lo) @ BF16 ldmatrix.trans for
//       U_tile, W_tile, dH_c, and G_c (strict IEEE FP32 state <= 2e-7!)
//     - 非状态、目标为 BF16 的输出 O_local 和 Q_eff 采用 3 次 BF16->FP32 矩阵乘拆解
//       （hi*hi + hi*lo + lo*hi），并使用向量化 64 位写回与 32 位读取。
//     - 独立的异或交错 smem_VT[64][32] 通过 cp.async.cg 加载，并与 K@K^T/求逆/Q@K^T 及
//       W_tile/Q_eff/G_c 重叠执行（无 STS.16 存储体冲突，无需别名同步栅栏）。
//     - 零存储体冲突的异或交错 smem_u.T[32][64]（矩阵乘写入与 LDS.64 读取双射无冲突）。
//     静态共享内存总计 48,384 B（< 48 KiB，支持每计算单元驻留 2 个线程块），零线程栈帧，零本地显存。
// ============================================================================
__global__ __launch_bounds__(256, 2) void gdn_cp_chunk_local_kernel(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* g_in,
    const float* beta_in,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    int num_seqs,
    float* __restrict__ cp_G,
    float* __restrict__ cp_dH,
    float* __restrict__ cp_U_tmp,
    float* __restrict__ cp_W_tmp,
    float* __restrict__ cp_Q_eff,
    float* __restrict__ cp_O_local,
    float scale) {
    (void)cp_U_tmp;
    (void)cp_W_tmp;
    constexpr int kC = kGdnChunkSize; // 64
    constexpr int kD = kGdnHeadDim;   // 128
    constexpr int kAQStride = kC + 8; // 72 floats (288B -> 0 bank conflicts on LDS.64!)
    constexpr int kBD = 32;

    const int h_v = blockIdx.x;
    // Process chunks in reverse order so the earliest chunks (ch = 0, 1, ...) finish last
    // and remain hot in L2 cache when Pass 2 (fixup) starts at ch = 0!
    const int global_chunk = (gridDim.y - 1) - blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;     // 0..7
    const int lane = tid & 31;        // 0..31
    const int h_qk = h_v / kGdnGroupRatio;

    // Locate owning sequence and local chunk index via chunk_offsets.
    int lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (ld_global_en_s32(&chunk_offsets[mid]) <= global_chunk) lo = mid;
        else hi = mid - 1;
    }
    const int seq = lo;
    const int local_chunk = global_chunk - ld_global_en_s32(&chunk_offsets[seq]);
    const std::int32_t seq_start = ld_global_en_s32(&cu_seqlens[seq]);
    const std::int32_t seq_end = ld_global_en_s32(&cu_seqlens[seq + 1]);
    const int c_start = local_chunk * kC;
    const int c_len = (seq_end - (seq_start + c_start) < kC)
                          ? (seq_end - (seq_start + c_start))
                          : kC;
    gdn_pdl_wait_primary();
    if (tid == 0 && cp_W_tmp != nullptr) {
        st_global_cg_s32(
            &reinterpret_cast<std::int32_t*>(cp_W_tmp)[static_cast<std::int64_t>(global_chunk) * kGdnNumVHeads + h_v],
            0);
    }
    if (c_len <= 0) {
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t tok_base = seq_start + c_start;

    __shared__ float smem_log_g[kC];                               //    256 B
    __shared__ float smem_cp[kC];                                  //    256 B
    __shared__ float smem_gamma_end[kC];                           //    256 B
    __shared__ float smem_beta[kC];                                //    256 B
    __shared__ float smem_beta_cp[kC];                             //    256 B
    __shared__ __align__(16) __nv_bfloat16 smem_K[kC][kD];         // 16,384 B (XOR-swizzled c8 ^ (r&7))
    __shared__ __align__(16) float smem_AQ[kC][kAQStride];         // 18,432 B
    __shared__ __align__(16) union {
        float flat[32][33];                                        //  4,224 B (inv64 scratch)
        float T[kBD][kC];                                          //  8,192 B (XOR-swizzled [d][s])
        float O[kC][kBD];                                          //  8,192 B (XOR-swizzled [t][d] epilogue)
    } smem_u;
    __shared__ __align__(16) __nv_bfloat16 smem_VT[kC][kBD];       //  4,096 B (XOR-swizzled c8 ^ ((r>>1)&3))
                                                                   // total: 48,384 B (< 48 KiB -> occ=2!)

    auto swz_k = [](int r, int c8) -> int { return c8 ^ (r & 7); };
    auto swz_v = [](int r, int c8) -> int { return c8 ^ ((r >> 1) & 3); };
    // Bijective on BOTH Read (grp=0..3 -> d&3) AND Write (t4=0..3 -> (d>>1)&3)!
    auto swz_T = [](int d) -> int { return ((d & 3) ^ ((d >> 2) & 1)) << 3; };

    const __nv_bfloat16* k_base =
        k_in + static_cast<std::int64_t>(tok_base) * kGdnKDim + h_qk * kD;
    const __nv_bfloat16* v_base =
        v_in + static_cast<std::int64_t>(tok_base) * kGdnVDim + h_v * kD;
    const bool k_aligned16 = (reinterpret_cast<std::uintptr_t>(k_base) & 15u) == 0u;
    const bool v_aligned16 = (reinterpret_cast<std::uintptr_t>(v_base) & 15u) == 0u;
    const int vr = tid >> 2;  // 0..63
    const int vc8 = tid & 3;  // 0..3 (8 BF16 = 16B per thread)

    auto issue_V_tile = [&](int d_base) {
        if (v_aligned16) {
            const __nv_bfloat16* src = (vr < c_len)
                ? (v_base + static_cast<std::int64_t>(vr) * kGdnVDim + d_base + vc8 * 8)
                : v_base;
            cp_async_cg_16B_zfill(
                &smem_VT[vr][swz_v(vr, vc8) * 8], src, (vr < c_len) ? 16 : 0);
            cp_async_commit_group();
        } else {
            __nv_bfloat16* dst = &smem_VT[vr][swz_v(vr, vc8) * 8];
            if (vr < c_len) {
                const __nv_bfloat16* src =
                    v_base + static_cast<std::int64_t>(vr) * kGdnVDim + d_base + vc8 * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = ld_global_en_bf16(&src[i]);
            } else {
                const __nv_bfloat16 z_bf = __ushort_as_bfloat16(0u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = z_bf;
            }
        }
    };

    // Issue async K[c_len, 128] load FIRST to overlap with log_scan_64!
    if (k_aligned16) {
        const int row_k = tid >> 4; // 0..15
        const int col_k = tid & 15; // 0..15 (8 BF16 = 16B)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int t = row_k + step * 16;
            const __nv_bfloat16* src = (t < c_len)
                ? (k_base + static_cast<std::int64_t>(t) * kGdnKDim + col_k * 8)
                : k_base;
            cp_async_cg_16B_zfill(
                &smem_K[t][swz_k(t, col_k) * 8], src, (t < c_len) ? 16 : 0);
        }
        cp_async_commit_group();
    } else {
        for (int idx = tid; idx < kC * kD; idx += blockDim.x) {
            const int t = idx / kD;
            const int d = idx % kD;
            const int c8 = d >> 3;
            smem_K[t][swz_k(t, c8) * 8 + (d & 7)] = (t < c_len)
                ? ld_global_en_bf16(&k_base[static_cast<std::int64_t>(t) * kGdnKDim + d])
                : __ushort_as_bfloat16(0u);
        }
    }

    // Issue V_tile[0] async load too (overlaps with log_scan_64 + K@K^T + inv + Q@K^T!).
    issue_V_tile(0);

    log_scan_64(g_in, tok_base, h_v, c_len,
                smem_log_g, smem_cp, smem_gamma_end, beta_in, smem_beta);
    if (tid < kC) {
        smem_beta_cp[tid] = smem_beta[tid] * smem_cp[tid];
    }
    // Wait for K (keeping V_tile[0] in flight if v_aligned16!).
    if (k_aligned16) {
        if (v_aligned16) cp_async_wait_group<1>();
        else cp_async_wait_group<0>();
    }
    __syncthreads();

    // 1. Tensor Core K@K^T -> lower triangle of smem_AQ[64][72].
    mma_64x64_packed_aq_swz_impl<kAQStride, true, false, true>(
        nullptr, 0, smem_K, smem_log_g, smem_beta, smem_AQ, c_len);
    __syncthreads();

    // 2. Invert A in-place in lower triangle of smem_AQ (upper triangle still 0.0f).
    if (c_len == kC) {
        invert_unit_lower_64_fast_strided<kAQStride, 33>(smem_AQ, smem_u.flat);
    } else {
        invert_unit_lower_inplace_strided<kAQStride>(smem_AQ, c_len);
    }

    // 3. Tensor Core Q@K^T -> flipped upper triangle of smem_AQ (preserves A_inv!).
    const __nv_bfloat16* q_base =
        q_in + static_cast<std::int64_t>(tok_base) * kGdnQDim + h_qk * kD;
    const bool q_aligned4 = (reinterpret_cast<std::uintptr_t>(q_base) & 3u) == 0u;
    if (q_aligned4) {
        mma_64x64_packed_aq_swz_impl<kAQStride, true, true, false>(
            q_base, kGdnQDim, smem_K, smem_log_g, smem_beta, smem_AQ, c_len);
    } else {
        mma_64x64_packed_aq_swz_impl<kAQStride, false, true, false>(
            q_base, kGdnQDim, smem_K, smem_log_g, smem_beta, smem_AQ, c_len);
    }
    // Wait for V_tile[0] to complete before entering the d_base loop.
    if (v_aligned16) cp_async_wait_group<0>();
    __syncthreads();

    const std::size_t ch_head = static_cast<std::size_t>(global_chunk) * kGdnNumVHeads + h_v;
    float* g_dst = cp_G + ch_head * (kD * kD);
    float* dh_dst = cp_dH + ch_head * (kD * kD);
    const float decay_end = smem_cp[c_len - 1];
    const bool ol_aligned32 = (reinterpret_cast<std::uintptr_t>(cp_O_local) & 31u) == 0u;
    const bool qe_aligned32 = (reinterpret_cast<std::uintptr_t>(cp_Q_eff) & 31u) == 0u;
    const bool q_aligned16 = (reinterpret_cast<std::uintptr_t>(q_base) & 15u) == 0u;

    // 3-term exact 24-bit IEEE FP32 BF16-MMA geometry for dH_c and G_c:
    // 8 warps = 2 M-tiles (16 rows each = 32 rows) x 4 N-groups (32 cols = 4 x n8 = 128 cols).
    const int grp = lane >> 2;           // 0..7
    const int t4 = lane & 3;             // 0..3
    const int lane16 = lane & 15;        // 0..15 (row offset for ldmatrix.trans)
    const int mma_m_tile = warp_id >> 2; // 0 or 1
    const int mma_n_grp = warp_id & 3;   // 0..3
    const int mma_r0 = mma_m_tile * 16 + grp;
    const int mma_r1 = mma_r0 + 8;
    const int mma_r0_swz = swz_T(mma_r0);
    const int mma_r1_swz = swz_T(mma_r1);
    const int mma_n_base = mma_n_grp * 32;

    auto mma_3term_out = [&](int d_base, float* dst, bool is_G) {
        const float sgn = is_G ? -1.0f : 1.0f;
        float hi_acc[4][4] = {};
        float lo_acc[4][4] = {};
        #pragma unroll
        for (int ks = 0; ks < kC; ks += 16) {
            const int s0 = ks + t4 * 2;
            const int s1 = s0 + 8;
            const float2 g01 = *reinterpret_cast<const float2*>(&smem_gamma_end[s0]);
            const float2 g23 = *reinterpret_cast<const float2*>(&smem_gamma_end[s1]);
            const float g0 = sgn * g01.x, g1 = sgn * g01.y;
            const float g2 = sgn * g23.x, g3 = sgn * g23.y;

            const float2 u0_0 = *reinterpret_cast<const float2*>(&smem_u.T[mma_r0][s0 ^ mma_r0_swz]);
            const float2 u1_0 = *reinterpret_cast<const float2*>(&smem_u.T[mma_r1][s0 ^ mma_r1_swz]);
            const float2 u0_1 = *reinterpret_cast<const float2*>(&smem_u.T[mma_r0][s1 ^ mma_r0_swz]);
            const float2 u1_1 = *reinterpret_cast<const float2*>(&smem_u.T[mma_r1][s1 ^ mma_r1_swz]);

            std::uint32_t ah0, am0, al0, ah1, am1, al1, ah2, am2, al2, ah3, am3, al3;
            split_f32x2_to_3bf16x2(u0_0.x * g0, u0_0.y * g1, ah0, am0, al0);
            split_f32x2_to_3bf16x2(u1_0.x * g0, u1_0.y * g1, ah1, am1, al1);
            split_f32x2_to_3bf16x2(u0_1.x * g2, u0_1.y * g3, ah2, am2, al2);
            split_f32x2_to_3bf16x2(u1_1.x * g2, u1_1.y * g3, ah3, am3, al3);

            const int ld_r = ks + lane16;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col8 = (mma_n_base >> 3) + nt;
                std::uint32_t b0, b1;
                ldmatrix_m8n8_x2_trans(b0, b1, &smem_K[ld_r][swz_k(ld_r, col8) * 8]);
                mma_m16n8k16_bf16_f32(
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                    al0, al1, al2, al3, b0, b1,
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
                mma_m16n8k16_bf16_f32(
                    hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3],
                    ah0, ah1, ah2, ah3, b0, b1,
                    hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3]);
                mma_m16n8k16_bf16_f32(
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                    am0, am1, am2, am3, b0, b1,
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
            }
        }
        const int gr0 = d_base + mma_r0;
        const int gr1 = d_base + mma_r1;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = mma_n_base + nt * 8 + t4 * 2;
            float v0 = hi_acc[nt][0] + lo_acc[nt][0];
            float v1 = hi_acc[nt][1] + lo_acc[nt][1];
            float v2 = hi_acc[nt][2] + lo_acc[nt][2];
            float v3 = hi_acc[nt][3] + lo_acc[nt][3];
            if (is_G) {
                if (gr0 == col0 + 0) v0 += decay_end;
                if (gr0 == col0 + 1) v1 += decay_end;
                if (gr1 == col0 + 0) v2 += decay_end;
                if (gr1 == col0 + 1) v3 += decay_end;
            }
            st_global_na_f2(reinterpret_cast<float2*>(&dst[gr0 * kD + col0]), make_float2(v0, v1));
            st_global_na_f2(reinterpret_cast<float2*>(&dst[gr1 * kD + col0]), make_float2(v2, v3));
        }
    };

    // Exact 3-term 24-bit IEEE FP32 BF16-MMA for lower-triangular U_tile / W_tile:
    // Computes smem_u.T[d][t ^ swz_T(d)] = sum_{s<=t} (A_inv[t, s] * scale_s[s]) * B[s, d],
    // loading B transposed directly from smem_VT (use_v=true) or smem_K (use_v=false)
    // via single zero-bank-conflict ldmatrix.m8n8.x2.trans!
    auto mma_3term_tri_uw = [&](int d_base, const float* scale_s, bool use_v) {
        const int n_tile = warp_id & 3;  // 0..3
        const int n_base = n_tile * 8;
        const int pair_id = warp_id >> 2; // 0 -> {0, 3}, 1 -> {1, 2}
        const int m_blks[2] = { pair_id, 3 - pair_id };
        const int d0 = n_base + t4 * 2;
        const int d0_swz = swz_T(d0 + 0);
        const int d1_swz = swz_T(d0 + 1);
        const int k_col8 = (d_base >> 3) + n_tile;

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int m_blk = m_blks[mi];
            const int m_base = m_blk * 16;
            const int r0 = m_base + grp;
            const int r1 = r0 + 8;
            float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
            float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;

            for (int ks = 0; ks <= m_base; ks += 16) {
                const int s0 = ks + t4 * 2;
                const int s1 = s0 + 8;
                const float2 sc01 = *reinterpret_cast<const float2*>(&scale_s[s0]);
                const float2 sc23 = *reinterpret_cast<const float2*>(&scale_s[s1]);
                float2 a0_0 = *reinterpret_cast<const float2*>(&smem_AQ[r0][s0]);
                const float2 a1_0 = *reinterpret_cast<const float2*>(&smem_AQ[r1][s0]);
                float2 a0_1 = (ks < m_base)
                    ? *reinterpret_cast<const float2*>(&smem_AQ[r0][s1])
                    : make_float2(0.0f, 0.0f);
                float2 a1_1 = *reinterpret_cast<const float2*>(&smem_AQ[r1][s1]);
                if (ks == m_base) {
                    if (s0 > r0) a0_0.x = 0.0f;
                    if (s0 + 1 > r0) a0_0.y = 0.0f;
                    if (s1 > r1) a1_1.x = 0.0f;
                    if (s1 + 1 > r1) a1_1.y = 0.0f;
                }

                std::uint32_t ah0, am0, al0, ah1, am1, al1, ah2, am2, al2, ah3, am3, al3;
                split_f32x2_to_3bf16x2(a0_0.x * sc01.x, a0_0.y * sc01.y, ah0, am0, al0);
                split_f32x2_to_3bf16x2(a1_0.x * sc01.x, a1_0.y * sc01.y, ah1, am1, al1);
                split_f32x2_to_3bf16x2(a0_1.x * sc23.x, a0_1.y * sc23.y, ah2, am2, al2);
                split_f32x2_to_3bf16x2(a1_1.x * sc23.x, a1_1.y * sc23.y, ah3, am3, al3);

                const int ld_r = ks + lane16;
                std::uint32_t b0, b1;
                if (use_v) {
                    ldmatrix_m8n8_x2_trans(b0, b1, &smem_VT[ld_r][swz_v(ld_r, n_tile) * 8]);
                } else {
                    ldmatrix_m8n8_x2_trans(b0, b1, &smem_K[ld_r][swz_k(ld_r, k_col8) * 8]);
                }
                mma_m16n8k16_bf16_f32(lo0, lo1, lo2, lo3, al0, al1, al2, al3, b0, b1, lo0, lo1, lo2, lo3);
                mma_m16n8k16_bf16_f32(lo0, lo1, lo2, lo3, am0, am1, am2, am3, b0, b1, lo0, lo1, lo2, lo3);
                mma_m16n8k16_bf16_f32(hi0, hi1, hi2, hi3, ah0, ah1, ah2, ah3, b0, b1, hi0, hi1, hi2, hi3);
            }
            smem_u.T[d0 + 0][r0 ^ d0_swz] = (r0 < c_len) ? (hi0 + lo0) : 0.0f;
            smem_u.T[d0 + 1][r0 ^ d1_swz] = (r0 < c_len) ? (hi1 + lo1) : 0.0f;
            smem_u.T[d0 + 0][r1 ^ d0_swz] = (r1 < c_len) ? (hi2 + lo2) : 0.0f;
            smem_u.T[d0 + 1][r1 ^ d1_swz] = (r1 < c_len) ? (hi3 + lo3) : 0.0f;
        }
    };

    // 对目标为 BF16 的非状态输出采用 3 次 BF16->FP32 矩阵乘拆解（禁用 TF32），
    // 先经由 smem_u.O[64][32] 中转以实现每行 128B 连续合并的 256 位写回
    // （cp_O_local、cp_Q_eff）和每行 64B 的 128 位 Q 读取。
    // NEVER touches FP32 recurrent state H, G_c, or dH_c!
    auto swz_O = [](int r, int c2) -> int { return c2 ^ ((r & 3) << 2) ^ ((r & 1) << 1); };

    auto mma_tc3_tri_qk_out = [&](int d_base, bool is_qeff) {
        const int n_tile = warp_id & 3;
        const int n_base = n_tile * 8;
        const int pair_id = warp_id >> 2;
        const int m_blks[2] = { pair_id, 3 - pair_id };
        const int col = n_base + grp;
        const int col_swz = swz_T(col);
        const int d0 = n_base + t4 * 2;
        const int c2 = d0 >> 1;

        float out_r[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int m_blk = m_blks[mi];
            const int m_base = m_blk * 16;
            const int r0 = m_base + grp;
            const int r1 = r0 + 8;
            const float* p_r0 = &smem_AQ[63 - r0][(67 - r0) & ~3];
            const float* p_r1 = &smem_AQ[63 - r1][(67 - r1) & ~3];

            float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
            float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;

            for (int ks = 0; ks <= m_base; ks += 16) {
                const int s0 = ks + t4 * 2;
                const int s1 = s0 + 8;
                const uint2 a0_0 = (ks < m_base || s0 <= r0)
                    ? *reinterpret_cast<const uint2*>(p_r0 + s0)
                    : make_uint2(0u, 0u);
                const uint2 a1_0 = *reinterpret_cast<const uint2*>(p_r1 + s0);
                const uint2 a0_1 = (ks < m_base)
                    ? *reinterpret_cast<const uint2*>(p_r0 + s1)
                    : make_uint2(0u, 0u);
                const uint2 a1_1 = (ks < m_base || s1 <= r1)
                    ? *reinterpret_cast<const uint2*>(p_r1 + s1)
                    : make_uint2(0u, 0u);

                const float2 b0_f = *reinterpret_cast<const float2*>(&smem_u.T[col][s0 ^ col_swz]);
                const float2 b1_f = *reinterpret_cast<const float2*>(&smem_u.T[col][s1 ^ col_swz]);

                const std::uint32_t ah0 = __byte_perm(a0_0.x, a0_0.y, 0x5410u);
                const std::uint32_t al0 = __byte_perm(a0_0.x, a0_0.y, 0x7632u);
                const std::uint32_t ah1 = __byte_perm(a1_0.x, a1_0.y, 0x5410u);
                const std::uint32_t al1 = __byte_perm(a1_0.x, a1_0.y, 0x7632u);
                const std::uint32_t ah2 = __byte_perm(a0_1.x, a0_1.y, 0x5410u);
                const std::uint32_t al2 = __byte_perm(a0_1.x, a0_1.y, 0x7632u);
                const std::uint32_t ah3 = __byte_perm(a1_1.x, a1_1.y, 0x5410u);
                const std::uint32_t al3 = __byte_perm(a1_1.x, a1_1.y, 0x7632u);

                std::uint32_t bh0, bl0, bh1, bl1;
                split_f32x2_to_2bf16x2(b0_f.x, b0_f.y, bh0, bl0);
                split_f32x2_to_2bf16x2(b1_f.x, b1_f.y, bh1, bl1);

                mma_m16n8k16_bf16_f32(lo0, lo1, lo2, lo3, ah0, ah1, ah2, ah3, bl0, bl1, lo0, lo1, lo2, lo3);
                mma_m16n8k16_bf16_f32(lo0, lo1, lo2, lo3, al0, al1, al2, al3, bh0, bh1, lo0, lo1, lo2, lo3);
                mma_m16n8k16_bf16_f32(hi0, hi1, hi2, hi3, ah0, ah1, ah2, ah3, bh0, bh1, hi0, hi1, hi2, hi3);
            }
            out_r[mi][0] = hi0 + lo0;
            out_r[mi][1] = hi1 + lo1;
            out_r[mi][2] = hi2 + lo2;
            out_r[mi][3] = hi3 + lo3;
        }

        // Wait for all warps to finish reading smem_u.T (both mma_3term_out and here),
        // 再中转写入异或交错的 smem_u.O[64][32]，最后以 256 位连续合并写入刷回显存。
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m_blks[mi] * 16 + grp;
            const int r1 = r0 + 8;
            *reinterpret_cast<float2*>(&smem_u.O[r0][swz_O(r0, c2) * 2]) =
                make_float2(out_r[mi][0], out_r[mi][1]);
            *reinterpret_cast<float2*>(&smem_u.O[r1][swz_O(r1, c2) * 2]) =
                make_float2(out_r[mi][2], out_r[mi][3]);
        }
        __syncthreads();

        // 256 threads = 64 rows x 4 threads/row (8 floats = 32B/thread -> 128B contiguous/row!).
        if (vr < c_len) {
            const int oc2 = vc8 * 4;
            const float4 f0 = *reinterpret_cast<const float4*>(&smem_u.O[vr][swz_O(vr, oc2 + 0) * 2]);
            const float4 f1 = *reinterpret_cast<const float4*>(&smem_u.O[vr][swz_O(vr, oc2 + 2) * 2]);
            if (!is_qeff) {
                float8_v ov{scale * f0.x, scale * f0.y, scale * f0.z, scale * f0.w,
                            scale * f1.x, scale * f1.y, scale * f1.z, scale * f1.w};
                float* dst = &cp_O_local[static_cast<std::int64_t>(tok_base + vr) * kGdnVDim +
                                         h_v * kD + d_base + vc8 * 8];
                if (ol_aligned32) {
                    st_global_na_v8_f32(dst, ov);
                } else {
                    st_global_na_f32(dst + 0, ov.a0); st_global_na_f32(dst + 1, ov.a1);
                    st_global_na_f32(dst + 2, ov.a2); st_global_na_f32(dst + 3, ov.a3);
                    st_global_na_f32(dst + 4, ov.a4); st_global_na_f32(dst + 5, ov.a5);
                    st_global_na_f32(dst + 6, ov.a6); st_global_na_f32(dst + 7, ov.a7);
                }
            } else {
                const float cp_v = smem_cp[vr];
                const __nv_bfloat16* qp =
                    q_base + static_cast<std::int64_t>(vr) * kGdnQDim + d_base + vc8 * 8;
                float qf[8];
                if (q_aligned16) {
                    const uint4 qu = ld_global_en_u4(reinterpret_cast<const uint4*>(qp));
                    const float2 q01 = bf16x2_to_f2_fast(qu.x);
                    const float2 q23 = bf16x2_to_f2_fast(qu.y);
                    const float2 q45 = bf16x2_to_f2_fast(qu.z);
                    const float2 q67 = bf16x2_to_f2_fast(qu.w);
                    qf[0] = q01.x; qf[1] = q01.y; qf[2] = q23.x; qf[3] = q23.y;
                    qf[4] = q45.x; qf[5] = q45.y; qf[6] = q67.x; qf[7] = q67.y;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) qf[i] = __bfloat162float(ld_global_en_bf16(&qp[i]));
                }
                float8_v qv{
                    scale * fmaf(cp_v, qf[0], -f0.x), scale * fmaf(cp_v, qf[1], -f0.y),
                    scale * fmaf(cp_v, qf[2], -f0.z), scale * fmaf(cp_v, qf[3], -f0.w),
                    scale * fmaf(cp_v, qf[4], -f1.x), scale * fmaf(cp_v, qf[5], -f1.y),
                    scale * fmaf(cp_v, qf[6], -f1.z), scale * fmaf(cp_v, qf[7], -f1.w)
                };
                float* dst = &cp_Q_eff[static_cast<std::int64_t>(tok_base + vr) * kGdnVDim +
                                       h_v * kD + d_base + vc8 * 8];
                if (qe_aligned32) {
                    st_global_na_v8_f32(dst, qv);
                } else {
                    st_global_na_f32(dst + 0, qv.a0); st_global_na_f32(dst + 1, qv.a1);
                    st_global_na_f32(dst + 2, qv.a2); st_global_na_f32(dst + 3, qv.a3);
                    st_global_na_f32(dst + 4, qv.a4); st_global_na_f32(dst + 5, qv.a5);
                    st_global_na_f32(dst + 6, qv.a6); st_global_na_f32(dst + 7, qv.a7);
                }
            }
        }
    };

    // Single pass over D = 128 in 4 tiles of kBD = 32: ZERO cp_U_tmp, ZERO cp_W_tmp!
    // 100% of all GEMMs run on SM120 BF16->FP32 Tensor Cores (ZERO TF32, ZERO bank conflicts)!
    #pragma unroll 1
    for (int d_base = 0; d_base < kD; d_base += kBD) {
        // U_tile = (A_inv * diag(beta)) @ V_tile -> smem_u.T via exact 3-term MMA!
        mma_3term_tri_uw(d_base, smem_beta, /*use_v=*/true);
        __syncthreads();

        // Prefetch NEXT V_tile via cp.async.cg NOW so it overlaps with dH_c + O_local + W_tile + G_c + Q_eff!
        if (d_base + kBD < kD) {
            issue_V_tile(d_base + kBD);
        }

        // 1) dH_c[d_base+r, c] = sum_{s=0}^{c_len-1} (U_tile[s, r] * gamma_end[s]) * K[s, c]
        mma_3term_out(d_base, dh_dst, /*is_G=*/false);

        // 2) O_local = scale * (QK @ U_tile)（3 次 BF16->FP32 矩阵乘 + 256 位连续合并写入）
        mma_tc3_tri_qk_out(d_base, /*is_qeff=*/false);
        __syncthreads();

        // W_tile = (A_inv * diag(beta * cp)) @ K_tile -> smem_u.T via exact 3-term MMA!
        mma_3term_tri_uw(d_base, smem_beta_cp, /*use_v=*/false);
        __syncthreads();

        // 1) G_c[d_base+r, c] = (r==c ? decay_end : 0) - sum_{s=0}^{c_len-1} (W_tile[s, r] * gamma_end[s]) * K[s, c]
        mma_3term_out(d_base, g_dst, /*is_G=*/true);

        // 2) Q_eff = scale * (cp * Q - QK @ W_tile)（3 次 BF16->FP32 矩阵乘 + 256 位连续合并写入）
        mma_tc3_tri_qk_out(d_base, /*is_qeff=*/true);

        if (d_base + kBD < kD) {
            if (v_aligned16) cp_async_wait_group<0>();
            __syncthreads();
        }
    }
    gdn_pdl_trigger_launch();
}

// ============================================================================
// 4b-wide. gdn_cp_chunk_local_wide_kernel（83.25 KiB 动态共享内存，每计算单元 1 个线程块）
//          单遍处理 kBD = 128（无需 d_base 循环）：
//          - 将 K[64][128]（常规缓存的 256 位一致性读取）和 V[64][128]（绕过 L1、允许 L2 提前回收的
//            256 位流式读取，避免不再使用的 V 把热点 G/dH 挤出 L2）加载到异或交错共享内存
//            （零存储体冲突，无需 K 转置）。
//          - 预先将 (QK_hi, QK_lo) 打包进 smem_AQ[64][72]（无额外共享内存，省去 F2FP）。
//          - 在 U、W、O_local、Q_eff 上实现 4 倍 N 分块复用（每线程束 32 列，A_inv 和 QK 拆解减少 75%），
//            在 dH_c 与 G_c 上实现 16 倍 N 分块复用（每线程束全部 128 列，U/W 拆解减少 75%）。
//          - U、W、dH_c、G_c 采用严格 3 项 24 位 IEEE FP32 BF16->FP32 矩阵乘
//            （状态精度误差 <= 2e-7，禁用 TF32）。
//          - 非状态输出 O_local 与 Q_eff 采用 3 次 BF16->FP32 矩阵乘拆解，
//            经由异或交错的 smem_u.O[64][128] 中转后以每行 512B 连续合并 256 位写回。
//          零线程栈帧，零本地显存，零寄存器溢出读写，禁止立即回收缓存的写回指令（STG.E.EF），禁用 TF32。
// ============================================================================
constexpr std::size_t kGdnCpLocalWideSmemBytes =
    (5 * kGdnChunkSize) * sizeof(float) +                         //  1,280 B (1D vectors)
    (kGdnChunkSize * kGdnHeadDim) * sizeof(__nv_bfloat16) +       // 16,384 B (smem_K[64][128])
    (kGdnChunkSize * (kGdnChunkSize + 8)) * sizeof(float) +       // 18,432 B (smem_AQ[64][72])
    (kGdnHeadDim * kGdnChunkSize) * sizeof(float) +               // 32,768 B (smem_T[128][64] / O[64][128] / flat[32][33])
    (kGdnChunkSize * kGdnHeadDim) * sizeof(__nv_bfloat16);        // 16,384 B (smem_V[64][128])
                                                                  // Total: 85,248 B (83.25 KiB <= 99 KiB!)

__global__ __launch_bounds__(512, 1) void gdn_cp_chunk_local_wide_kernel(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* g_in,
    const float* beta_in,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    int num_seqs,
    float* __restrict__ cp_G,
    float* __restrict__ cp_dH,
    float* __restrict__ cp_Q_eff,
    float* __restrict__ cp_O_local,
    float scale,
    std::int32_t* __restrict__ done_count_init = nullptr) {
    constexpr int kC = kGdnChunkSize; // 64
    constexpr int kD = kGdnHeadDim;   // 128
    constexpr int kAQStride = kC + 8; // 72 floats

    const int h_v = blockIdx.x;
    const int global_chunk = (gridDim.y - 1) - blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;     // 0..15 (16 warps = 4 warps/SMSP!)
    const int lane = tid & 31;        // 0..31
    const int h_qk = h_v / kGdnGroupRatio;

    int lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (ld_global_en_s32(&chunk_offsets[mid]) <= global_chunk) lo = mid;
        else hi = mid - 1;
    }
    const int seq = lo;
    const int local_chunk = global_chunk - ld_global_en_s32(&chunk_offsets[seq]);
    const std::int32_t seq_start = ld_global_en_s32(&cu_seqlens[seq]);
    const std::int32_t seq_end = ld_global_en_s32(&cu_seqlens[seq + 1]);
    const int c_start = local_chunk * kC;
    const int c_len = (seq_end - (seq_start + c_start) < kC)
                          ? (seq_end - (seq_start + c_start))
                          : kC;
    gdn_pdl_wait_primary();
    if (tid == 0 && done_count_init != nullptr) {
        st_global_cg_s32(
            &done_count_init[static_cast<std::int64_t>(global_chunk) * kGdnNumVHeads + h_v], 0);
    }
    if (c_len <= 0) {
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t tok_base = seq_start + c_start;

    extern __shared__ float smem_dyn[];
    float* smem_log_g = smem_dyn;
    float* smem_cp = smem_log_g + kC;
    float* smem_gamma_end = smem_cp + kC;
    float* smem_beta = smem_gamma_end + kC;
    float* smem_beta_cp = smem_beta + kC;
    auto (*smem_K)[kD] = reinterpret_cast<__nv_bfloat16 (*)[kD]>(smem_beta_cp + kC);
    auto (*smem_AQ)[kAQStride] = reinterpret_cast<float (*)[kAQStride]>(
        reinterpret_cast<char*>(smem_K) + kC * kD * sizeof(__nv_bfloat16));
    float* smem_u_base = reinterpret_cast<float*>(
        reinterpret_cast<char*>(smem_AQ) + kC * kAQStride * sizeof(float));
    auto (*smem_flat)[33] = reinterpret_cast<float (*)[33]>(smem_u_base);
    auto (*smem_T)[kC] = reinterpret_cast<float (*)[kC]>(smem_u_base);
    auto (*smem_O)[kD] = reinterpret_cast<float (*)[kD]>(smem_u_base);
    auto (*smem_V)[kD] = reinterpret_cast<__nv_bfloat16 (*)[kD]>(
        reinterpret_cast<char*>(smem_u_base) + kD * kC * sizeof(float));

    auto swz_k = [](int r, int c8) -> int { return c8 ^ (r & 7); };
    auto swz_T = [](int d) -> int { return ((d & 3) ^ ((d >> 2) & 1)) << 3; };
    auto swz_O = [](int r, int c2) -> int { return c2 ^ ((r & 3) << 2) ^ ((c2 & 16) >> 3); };

    const __nv_bfloat16* k_base =
        k_in + static_cast<std::int64_t>(tok_base) * kGdnKDim + h_qk * kD;
    const __nv_bfloat16* v_base =
        v_in + static_cast<std::int64_t>(tok_base) * kGdnVDim + h_v * kD;
    const __nv_bfloat16* q_base =
        q_in + static_cast<std::int64_t>(tok_base) * kGdnQDim + h_qk * kD;
    const bool q_aligned16 = (reinterpret_cast<std::uintptr_t>(q_base) & 15u) == 0u;

    const int row_kv = tid >> 3; // 0..63
    const int col16 = tid & 7;   // 0..7
    const bool hi4 = (col16 & 4) != 0;
    const int c8_a = col16 * 2 + (hi4 ? 1 : 0);
    const int c8_b = col16 * 2 + (hi4 ? 0 : 1);

    // 加载 K[64][128]（常规缓存 256 位一致性读取）与 V[64][128]（绕过 L1、允许 L2 提前回收的 256 位读取）
    // via 0-bank-conflict hi4-swapped STS.128.
    if ((reinterpret_cast<std::uintptr_t>(k_base) & 31u) == 0u) {
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0;
        if (row_kv < c_len) {
            const uint8_v kv = ld_global_en_v8_b32(
                k_base + static_cast<std::int64_t>(row_kv) * kGdnKDim + col16 * 16);
            u0 = make_uint4(kv.x0, kv.x1, kv.x2, kv.x3);
            u1 = make_uint4(kv.x4, kv.x5, kv.x6, kv.x7);
        }
        *reinterpret_cast<uint4*>(&smem_K[row_kv][swz_k(row_kv, c8_a) * 8]) = hi4 ? u1 : u0;
        *reinterpret_cast<uint4*>(&smem_K[row_kv][swz_k(row_kv, c8_b) * 8]) = hi4 ? u0 : u1;
    } else {
        for (int idx = tid; idx < kC * kD; idx += blockDim.x) {
            const int t = idx / kD;
            const int d = idx % kD;
            smem_K[t][swz_k(t, d >> 3) * 8 + (d & 7)] = (t < c_len)
                ? ld_global_en_bf16(&k_base[static_cast<std::int64_t>(t) * kGdnKDim + d])
                : __ushort_as_bfloat16(0u);
        }
    }

    if ((reinterpret_cast<std::uintptr_t>(v_base) & 31u) == 0u) {
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0;
        if (row_kv < c_len) {
            const uint8_v vv = ld_global_ef_v8_b32(
                v_base + static_cast<std::int64_t>(row_kv) * kGdnVDim + col16 * 16);
            u0 = make_uint4(vv.x0, vv.x1, vv.x2, vv.x3);
            u1 = make_uint4(vv.x4, vv.x5, vv.x6, vv.x7);
        }
        *reinterpret_cast<uint4*>(&smem_V[row_kv][swz_k(row_kv, c8_a) * 8]) = hi4 ? u1 : u0;
        *reinterpret_cast<uint4*>(&smem_V[row_kv][swz_k(row_kv, c8_b) * 8]) = hi4 ? u0 : u1;
    } else {
        for (int idx = tid; idx < kC * kD; idx += blockDim.x) {
            const int t = idx / kD;
            const int d = idx % kD;
            smem_V[t][swz_k(t, d >> 3) * 8 + (d & 7)] = (t < c_len)
                ? ld_global_en_bf16(&v_base[static_cast<std::int64_t>(t) * kGdnVDim + d])
                : __ushort_as_bfloat16(0u);
        }
    }

    log_scan_64(g_in, tok_base, h_v, c_len,
                smem_log_g, smem_cp, smem_gamma_end, beta_in, smem_beta);
    if (tid < kC) {
        smem_beta_cp[tid] = smem_beta[tid] * smem_cp[tid];
    }
    __syncthreads();

    // 1. 16-warp Tensor Core K@K^T -> lower triangle of smem_AQ[64][72].
    mma_64x64_packed_aq_swz_512_impl<kAQStride, true, false, true>(
        nullptr, 0, smem_K, smem_log_g, smem_beta, smem_AQ, c_len);
    __syncthreads();

    // 2. 16-warp block-recursive invert A in-place in lower triangle of smem_AQ.
    if (c_len == kC) {
        invert_unit_lower_64_fast_512<kAQStride, 33>(smem_AQ, smem_flat);
    } else {
        invert_unit_lower_inplace_strided<kAQStride>(smem_AQ, c_len);
    }

    // 3. 16-warp Tensor Core Q@K^T -> pre-packed (QK_hi, QK_lo) in flipped upper triangle.
    const bool q_aligned4 = (reinterpret_cast<std::uintptr_t>(q_base) & 3u) == 0u;
    if (q_aligned4) {
        mma_64x64_packed_aq_swz_512_impl<kAQStride, true, true, false>(
            q_base, kGdnQDim, smem_K, smem_log_g, smem_beta, smem_AQ, c_len);
    } else {
        mma_64x64_packed_aq_swz_512_impl<kAQStride, false, true, false>(
            q_base, kGdnQDim, smem_K, smem_log_g, smem_beta, smem_AQ, c_len);
    }
    __syncthreads();

    const std::size_t ch_head = static_cast<std::size_t>(global_chunk) * kGdnNumVHeads + h_v;
    float* g_dst = cp_G + ch_head * (kD * kD);
    float* dh_dst = cp_dH + ch_head * (kD * kD);
    const float decay_end = smem_cp[c_len - 1];
    const bool ol_aligned32 = (reinterpret_cast<std::uintptr_t>(cp_O_local) & 31u) == 0u;
    const bool qe_aligned32 = (reinterpret_cast<std::uintptr_t>(cp_Q_eff) & 31u) == 0u;

    const int grp = lane >> 2;    // 0..7
    const int t4 = lane & 3;      // 0..3
    const int lane16 = lane & 15; // 0..15

    // 16-warp exact 3-term 24-bit IEEE FP32 BF16-MMA for FULL 64x128 U or W!
    // 16 warps = 2 M-pairs ({0,3} & {1,2}) x 8 N-groups (2 N-tiles = 16 cols/warp).
    auto mma_3term_tri_uw_full = [&](const __nv_bfloat16 (*B)[kD], const float* scale_s) {
        const int n_grp = warp_id & 7;    // 0..7 (16 cols each = 128 cols)
        const int pair_id = warp_id >> 3; // 0 -> {0, 3}, 1 -> {1, 2}
        const int m_blks[2] = { pair_id, 3 - pair_id };

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int m_blk = m_blks[mi];
            const int m_base = m_blk * 16;
            const int r0 = m_base + grp;
            const int r1 = r0 + 8;
            float hi_acc[2][4] = {};
            float lo_acc[2][4] = {};

            for (int ks = 0; ks <= m_base; ks += 16) {
                const int s0 = ks + t4 * 2;
                const int s1 = s0 + 8;
                const float2 sc01 = *reinterpret_cast<const float2*>(&scale_s[s0]);
                const float2 sc23 = *reinterpret_cast<const float2*>(&scale_s[s1]);
                float2 a0_0 = *reinterpret_cast<const float2*>(&smem_AQ[r0][s0]);
                const float2 a1_0 = *reinterpret_cast<const float2*>(&smem_AQ[r1][s0]);
                float2 a0_1 = (ks < m_base)
                    ? *reinterpret_cast<const float2*>(&smem_AQ[r0][s1])
                    : make_float2(0.0f, 0.0f);
                float2 a1_1 = *reinterpret_cast<const float2*>(&smem_AQ[r1][s1]);
                if (ks == m_base) {
                    if (s0 > r0) a0_0.x = 0.0f;
                    if (s0 + 1 > r0) a0_0.y = 0.0f;
                    if (s1 > r1) a1_1.x = 0.0f;
                    if (s1 + 1 > r1) a1_1.y = 0.0f;
                }

                std::uint32_t ah0, am0, al0, ah1, am1, al1, ah2, am2, al2, ah3, am3, al3;
                split_f32x2_to_3bf16x2(a0_0.x * sc01.x, a0_0.y * sc01.y, ah0, am0, al0);
                split_f32x2_to_3bf16x2(a1_0.x * sc01.x, a1_0.y * sc01.y, ah1, am1, al1);
                split_f32x2_to_3bf16x2(a0_1.x * sc23.x, a0_1.y * sc23.y, ah2, am2, al2);
                split_f32x2_to_3bf16x2(a1_1.x * sc23.x, a1_1.y * sc23.y, ah3, am3, al3);

                const int ld_r = ks + lane16;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col8 = n_grp * 2 + nt;
                    std::uint32_t b0, b1;
                    ldmatrix_m8n8_x2_trans(b0, b1, &B[ld_r][swz_k(ld_r, col8) * 8]);
                    mma_m16n8k16_bf16_f32(
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                        al0, al1, al2, al3, b0, b1,
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
                    mma_m16n8k16_bf16_f32(
                        hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3],
                        ah0, ah1, ah2, ah3, b0, b1,
                        hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3]);
                    mma_m16n8k16_bf16_f32(
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                        am0, am1, am2, am3, b0, b1,
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int d0 = n_grp * 16 + nt * 8 + t4 * 2;
                const int d0_swz = swz_T(d0 + 0);
                const int d1_swz = swz_T(d0 + 1);
                smem_T[d0 + 0][r0 ^ d0_swz] = (r0 < c_len) ? (hi_acc[nt][0] + lo_acc[nt][0]) : 0.0f;
                smem_T[d0 + 1][r0 ^ d1_swz] = (r0 < c_len) ? (hi_acc[nt][1] + lo_acc[nt][1]) : 0.0f;
                smem_T[d0 + 0][r1 ^ d0_swz] = (r1 < c_len) ? (hi_acc[nt][2] + lo_acc[nt][2]) : 0.0f;
                smem_T[d0 + 1][r1 ^ d1_swz] = (r1 < c_len) ? (hi_acc[nt][3] + lo_acc[nt][3]) : 0.0f;
            }
        }
    };

    // 16-warp exact 3-term 24-bit IEEE FP32 BF16-MMA for FULL 128x128 dH_c or G_c!
    // 16 warps = 8 M-tiles (16 rows each = 128 rows) x 2 N-halves (8 N-tiles = 64 cols/warp)
    // -> SINGLE PASS, 4 warps/SMSP, REG <= 128, 2x U/W split reuse!
    auto mma_3term_out_full = [&](float* dst, bool is_G) {
        const float sgn = is_G ? -1.0f : 1.0f;
        const int m_tile = warp_id >> 1;      // 0..7
        const int n_half_base = (warp_id & 1) * 64;
        const int r0 = m_tile * 16 + grp;
        const int r1 = r0 + 8;
        const int r0_swz = swz_T(r0);
        const int r1_swz = swz_T(r1);

        float hi_acc[8][4] = {};
        float lo_acc[8][4] = {};
        #pragma unroll 1
        for (int ks = 0; ks < kC; ks += 16) {
            const int s0 = ks + t4 * 2;
            const int s1 = s0 + 8;
            const float2 g01 = *reinterpret_cast<const float2*>(&smem_gamma_end[s0]);
            const float2 g23 = *reinterpret_cast<const float2*>(&smem_gamma_end[s1]);
            const float g0 = sgn * g01.x, g1 = sgn * g01.y;
            const float g2 = sgn * g23.x, g3 = sgn * g23.y;

            const float2 u0_0 = *reinterpret_cast<const float2*>(&smem_T[r0][s0 ^ r0_swz]);
            const float2 u1_0 = *reinterpret_cast<const float2*>(&smem_T[r1][s0 ^ r1_swz]);
            const float2 u0_1 = *reinterpret_cast<const float2*>(&smem_T[r0][s1 ^ r0_swz]);
            const float2 u1_1 = *reinterpret_cast<const float2*>(&smem_T[r1][s1 ^ r1_swz]);

            std::uint32_t ah0, am0, al0, ah1, am1, al1, ah2, am2, al2, ah3, am3, al3;
            split_f32x2_to_3bf16x2(u0_0.x * g0, u0_0.y * g1, ah0, am0, al0);
            split_f32x2_to_3bf16x2(u1_0.x * g0, u1_0.y * g1, ah1, am1, al1);
            split_f32x2_to_3bf16x2(u0_1.x * g2, u0_1.y * g3, ah2, am2, al2);
            split_f32x2_to_3bf16x2(u1_1.x * g2, u1_1.y * g3, ah3, am3, al3);

            const int ld_r = ks + lane16;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col8 = (n_half_base >> 3) + nt;
                std::uint32_t b0, b1;
                ldmatrix_m8n8_x2_trans(b0, b1, &smem_K[ld_r][swz_k(ld_r, col8) * 8]);
                mma_m16n8k16_bf16_f32(
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                    al0, al1, al2, al3, b0, b1,
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
                mma_m16n8k16_bf16_f32(
                    hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3],
                    ah0, ah1, ah2, ah3, b0, b1,
                    hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3]);
                mma_m16n8k16_bf16_f32(
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                    am0, am1, am2, am3, b0, b1,
                    lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = n_half_base + nt * 8 + t4 * 2;
            float v0 = hi_acc[nt][0] + lo_acc[nt][0];
            float v1 = hi_acc[nt][1] + lo_acc[nt][1];
            float v2 = hi_acc[nt][2] + lo_acc[nt][2];
            float v3 = hi_acc[nt][3] + lo_acc[nt][3];
            if (is_G) {
                if (r0 == col0 + 0) v0 += decay_end;
                if (r0 == col0 + 1) v1 += decay_end;
                if (r1 == col0 + 0) v2 += decay_end;
                if (r1 == col0 + 1) v3 += decay_end;
            }
            st_global_na_f2(reinterpret_cast<float2*>(&dst[r0 * kD + col0]), make_float2(v0, v1));
            st_global_na_f2(reinterpret_cast<float2*>(&dst[r1 * kD + col0]), make_float2(v2, v3));
        }
    };

    // 16-warp 3-MMA BF16->FP32 Tensor Core for FULL 64x128 O_local or Q_eff!
    // 经由异或交错的 smem_O[64][128] 中转，实现每行 512B 连续合并的 256 位写回。
    auto mma_tc3_tri_qk_out_full = [&](bool is_qeff) {
        const int n_grp = warp_id & 7;
        const int pair_id = warp_id >> 3;
        const int m_blks[2] = { pair_id, 3 - pair_id };

        float out_r[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int m_blk = m_blks[mi];
            const int m_base = m_blk * 16;
            const int r0 = m_base + grp;
            const int r1 = r0 + 8;
            const float* p_r0 = &smem_AQ[63 - r0][(67 - r0) & ~3];
            const float* p_r1 = &smem_AQ[63 - r1][(67 - r1) & ~3];

            float hi_acc[2][4] = {};
            float lo_acc[2][4] = {};

            for (int ks = 0; ks <= m_base; ks += 16) {
                const int s0 = ks + t4 * 2;
                const int s1 = s0 + 8;
                const uint2 a0_0 = (ks < m_base || s0 <= r0)
                    ? *reinterpret_cast<const uint2*>(p_r0 + s0)
                    : make_uint2(0u, 0u);
                const uint2 a1_0 = *reinterpret_cast<const uint2*>(p_r1 + s0);
                const uint2 a0_1 = (ks < m_base)
                    ? *reinterpret_cast<const uint2*>(p_r0 + s1)
                    : make_uint2(0u, 0u);
                const uint2 a1_1 = (ks < m_base || s1 <= r1)
                    ? *reinterpret_cast<const uint2*>(p_r1 + s1)
                    : make_uint2(0u, 0u);

                const std::uint32_t ah0 = __byte_perm(a0_0.x, a0_0.y, 0x5410u);
                const std::uint32_t al0 = __byte_perm(a0_0.x, a0_0.y, 0x7632u);
                const std::uint32_t ah1 = __byte_perm(a1_0.x, a1_0.y, 0x5410u);
                const std::uint32_t al1 = __byte_perm(a1_0.x, a1_0.y, 0x7632u);
                const std::uint32_t ah2 = __byte_perm(a0_1.x, a0_1.y, 0x5410u);
                const std::uint32_t al2 = __byte_perm(a0_1.x, a0_1.y, 0x7632u);
                const std::uint32_t ah3 = __byte_perm(a1_1.x, a1_1.y, 0x5410u);
                const std::uint32_t al3 = __byte_perm(a1_1.x, a1_1.y, 0x7632u);

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col = n_grp * 16 + nt * 8 + grp;
                    const int col_swz = swz_T(col);
                    const float2 b0_f = *reinterpret_cast<const float2*>(&smem_T[col][s0 ^ col_swz]);
                    const float2 b1_f = *reinterpret_cast<const float2*>(&smem_T[col][s1 ^ col_swz]);
                    std::uint32_t bh0, bl0, bh1, bl1;
                    split_f32x2_to_2bf16x2(b0_f.x, b0_f.y, bh0, bl0);
                    split_f32x2_to_2bf16x2(b1_f.x, b1_f.y, bh1, bl1);
                    mma_m16n8k16_bf16_f32(
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                        ah0, ah1, ah2, ah3, bl0, bl1,
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
                    mma_m16n8k16_bf16_f32(
                        hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3],
                        ah0, ah1, ah2, ah3, bh0, bh1,
                        hi_acc[nt][0], hi_acc[nt][1], hi_acc[nt][2], hi_acc[nt][3]);
                    mma_m16n8k16_bf16_f32(
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3],
                        al0, al1, al2, al3, bh0, bh1,
                        lo_acc[nt][0], lo_acc[nt][1], lo_acc[nt][2], lo_acc[nt][3]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                out_r[mi][nt][0] = hi_acc[nt][0] + lo_acc[nt][0];
                out_r[mi][nt][1] = hi_acc[nt][1] + lo_acc[nt][1];
                out_r[mi][nt][2] = hi_acc[nt][2] + lo_acc[nt][2];
                out_r[mi][nt][3] = hi_acc[nt][3] + lo_acc[nt][3];
            }
        }

        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m_blks[mi] * 16 + grp;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c2 = (n_grp * 16 + nt * 8 + t4 * 2) >> 1;
                *reinterpret_cast<float2*>(&smem_O[r0][swz_O(r0, c2) * 2]) =
                    make_float2(out_r[mi][nt][0], out_r[mi][nt][1]);
                *reinterpret_cast<float2*>(&smem_O[r1][swz_O(r1, c2) * 2]) =
                    make_float2(out_r[mi][nt][2], out_r[mi][nt][3]);
            }
        }
        __syncthreads();

        // 写回完整 64x128：512 线程 = 32 行 x 每行 16 线程 -> 每线程仅需 2 次 256 位绕过 L1 写入。
        const int r_base = tid >> 4; // 0..31
        const int c8 = tid & 15;     // 0..15 (8 floats = 32B)
        const int oc2 = c8 * 4;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r = r_base + step * 32;
            if (r < c_len) {
                const float4 f0 = *reinterpret_cast<const float4*>(&smem_O[r][swz_O(r, oc2 + 0) * 2]);
                const float4 f1 = *reinterpret_cast<const float4*>(&smem_O[r][swz_O(r, oc2 + 2) * 2]);
                if (!is_qeff) {
                    float8_v ov{scale * f0.x, scale * f0.y, scale * f0.z, scale * f0.w,
                                scale * f1.x, scale * f1.y, scale * f1.z, scale * f1.w};
                    float* dst = &cp_O_local[static_cast<std::int64_t>(tok_base + r) * kGdnVDim +
                                             h_v * kD + c8 * 8];
                    if (ol_aligned32) {
                        st_global_na_v8_f32(dst, ov);
                    } else {
                        st_global_na_f32(dst + 0, ov.a0); st_global_na_f32(dst + 1, ov.a1);
                        st_global_na_f32(dst + 2, ov.a2); st_global_na_f32(dst + 3, ov.a3);
                        st_global_na_f32(dst + 4, ov.a4); st_global_na_f32(dst + 5, ov.a5);
                        st_global_na_f32(dst + 6, ov.a6); st_global_na_f32(dst + 7, ov.a7);
                    }
                } else {
                    const float cp_v = smem_cp[r];
                    const __nv_bfloat16* qp =
                        q_base + static_cast<std::int64_t>(r) * kGdnQDim + c8 * 8;
                    float qf[8];
                    if (q_aligned16) {
                        const uint4 qu = ld_global_en_u4(reinterpret_cast<const uint4*>(qp));
                        const float2 q01 = bf16x2_to_f2_fast(qu.x);
                        const float2 q23 = bf16x2_to_f2_fast(qu.y);
                        const float2 q45 = bf16x2_to_f2_fast(qu.z);
                        const float2 q67 = bf16x2_to_f2_fast(qu.w);
                        qf[0] = q01.x; qf[1] = q01.y; qf[2] = q23.x; qf[3] = q23.y;
                        qf[4] = q45.x; qf[5] = q45.y; qf[6] = q67.x; qf[7] = q67.y;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) qf[i] = __bfloat162float(ld_global_en_bf16(&qp[i]));
                    }
                    float8_v qv{
                        scale * fmaf(cp_v, qf[0], -f0.x), scale * fmaf(cp_v, qf[1], -f0.y),
                        scale * fmaf(cp_v, qf[2], -f0.z), scale * fmaf(cp_v, qf[3], -f0.w),
                        scale * fmaf(cp_v, qf[4], -f1.x), scale * fmaf(cp_v, qf[5], -f1.y),
                        scale * fmaf(cp_v, qf[6], -f1.z), scale * fmaf(cp_v, qf[7], -f1.w)
                    };
                    float* dst = &cp_Q_eff[static_cast<std::int64_t>(tok_base + r) * kGdnVDim +
                                           h_v * kD + c8 * 8];
                    if (qe_aligned32) {
                        st_global_na_v8_f32(dst, qv);
                    } else {
                        st_global_na_f32(dst + 0, qv.a0); st_global_na_f32(dst + 1, qv.a1);
                        st_global_na_f32(dst + 2, qv.a2); st_global_na_f32(dst + 3, qv.a3);
                        st_global_na_f32(dst + 4, qv.a4); st_global_na_f32(dst + 5, qv.a5);
                        st_global_na_f32(dst + 6, qv.a6); st_global_na_f32(dst + 7, qv.a7);
                    }
                }
            }
        }
    };

    // Single-pass FULL D=128 pipeline (ZERO d_base loop, 16 warps = 4 warps/SMSP!).
    mma_3term_tri_uw_full(smem_V, smem_beta);
    __syncthreads();

    mma_3term_out_full(dh_dst, /*is_G=*/false);
    mma_tc3_tri_qk_out_full(/*is_qeff=*/false);
    __syncthreads();

    mma_3term_tri_uw_full(smem_K, smem_beta_cp);
    __syncthreads();

    mma_3term_out_full(g_dst, /*is_G=*/true);
    mma_tc3_tri_qk_out_full(/*is_qeff=*/true);
    gdn_pdl_trigger_launch();
}

// ============================================================================
// 4c. gdn_cp_chunk_fixup_kernel
//     Context-Parallel 第二遍扫描：Grid = (32, 5, num_seqs)（160 个线程块 <= 188 个计算单元，
//     单批调度全部放得下，V 分片 {26,26,26,26,24}；也兼容 gridDim.y == 4 每分片 32 行），Block = 256。
//     异或交错 smem_H[32][128]（16,384 B）+ 双缓冲 kTT=32/kKT=32
//     smem_buf[2][32*128]（32,768 B）= 49,152 B（48 KiB 静态共享内存），将 T 分块（每块 2 个）、
//     K 分块（每块 4 个）与同步栅栏数量减半。
//     - 步骤 1：4x4 寄存器分块计算 Q_eff @ H^T（线程束内 K 维度 4 路归约），
//       全部线程参与 O_local 预取与 BF16 out_core 写入。
//     - 步骤 2：4x4 严格 IEEE FP32 计算 H @ G_c + dH（16B 对齐广播 LDS.128 读取 smem_H，
//       流水线加载 G，禁用 TF32，不使用 ld_global_cs）。
//     - initial_state / final_state 使用原生 SM120 256 位一致性读取（ld_global_ca_v8_f32）
//       与 256 位写回（st_global_wb_v8_f32）。
//     寄存器 <= 128，零本地显存，零线程栈帧，可变缓冲区不使用只读缓存，热点缓冲区不使用 .cs。
// ============================================================================
__global__ __launch_bounds__(256, 2) void gdn_cp_chunk_fixup_kernel(
    const float* cp_G,
    const float* cp_dH,
    const float* cp_Q_eff,
    const float* cp_O_local,
    const float* initial_state,
    float* final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride) {
    constexpr int kC = kGdnChunkSize; // 64
    constexpr int kD = kGdnHeadDim;   // 128
    constexpr int kD4 = kD / 4;       // 32
    constexpr int kVTMax = 32;        // Supports both 5-split (max 26) and 4-split (32)
    constexpr int kTT = 32;           // 2 token tiles per 64-token chunk
    constexpr int kKT = 32;           // 4 K-tiles per 128-dim head
    constexpr int kNumKTiles = kD / kKT; // 4
    constexpr int kBufFloats = kTT * kD; // 4,096 floats = 16,384 B

    const int h_v = blockIdx.x;
    const int sp = blockIdx.y;
    const int seq = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    // Partition 128 V-rows across gridDim.y (5-split -> {26,26,26,26,24}, 4-split -> {32,32,32,32}).
    int v_base = 0;
    int v_len = 0;
    if (gridDim.y == 5) {
        v_base = (sp < 4) ? (sp * 26) : 104;
        v_len = (sp < 4) ? 26 : 24;
    } else {
        v_base = sp * 32;
        v_len = (kD - v_base < 32) ? (kD - v_base) : 32;
    }
    if (v_len <= 0) return;

    const std::int32_t slot = (cache_indices != nullptr) ? ld_global_ca_s32(&cache_indices[seq]) : -1;
    if (slot < 0) return;

    const std::int32_t seq_start = ld_global_ca_s32(&cu_seqlens[seq]);
    const std::int32_t seq_end = ld_global_ca_s32(&cu_seqlens[seq + 1]);
    if (seq_end <= seq_start) return;

    const int ch_begin = ld_global_ca_s32(&chunk_offsets[seq]);
    const int ch_end = ld_global_ca_s32(&chunk_offsets[seq + 1]);
    if (ch_end <= ch_begin) return;

    const bool has_init =
        ((has_initial_state == nullptr) ||
         (ld_global_ca_u8(reinterpret_cast<const std::uint8_t*>(&has_initial_state[seq])) != 0)) &&
        (initial_state != nullptr);

    const std::int64_t state_offset =
        static_cast<std::int64_t>(slot) * slot_stride +
        static_cast<std::int64_t>(h_v) * kD * kD +
        static_cast<std::int64_t>(v_base) * kD;
    float* dst_state = final_state + state_offset;
    const float* init_ptr = has_init ? (initial_state + state_offset) : nullptr;

    __shared__ __align__(128) float smem_H[kVTMax][kD];       // 16,384 B
    __shared__ __align__(128) float smem_buf[2][kBufFloats];  // 32,768 B (total: 49,152 B = 48 KiB)

    // XOR bank swizzle on float4 column index k4: zero bank conflicts in Step 1 & Step 2.
    auto swz = [](int r, int k4) -> int { return k4 ^ (r & 7); };

    // Async L2-cached (cp.async.cg, ZERO .cs) load of Q_eff[q_tok_base .. +t_len)[128].
    auto issue_Q = [&](int buf_slot, std::int32_t q_tok_base, int t_len) {
        float* dst = smem_buf[buf_slot];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = warp_id + s * 8;
            if (r < t_len) {
                const float* src = cp_Q_eff +
                    static_cast<std::int64_t>(q_tok_base + r) * kGdnVDim + h_v * kD;
                cp_async_cg_16B(dst + r * kD + lane * 4, src + lane * 4);
            }
        }
        cp_async_commit_group();
    };

    // Async L2-cached (cp.async.cg, ZERO .cs) load of G_c[k0 .. k0+32)[128].
    auto issue_G = [&](int buf_slot, const float* g_mat, int k0) {
        float* dst = smem_buf[buf_slot];
        const float4* gn_f4 = reinterpret_cast<const float4*>(
            g_mat + static_cast<std::int64_t>(k0) * kD);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = warp_id + s * 8;
            cp_async_cg_16B(dst + r * kD + lane * 4, gn_f4 + r * kD4 + lane);
        }
        cp_async_commit_group();
    };

    // Issue Q[0] of first chunk FIRST to overlap with initial smem_H load!
    int q_cur_slot = 0;
    {
        const int c_len0 = (seq_end - seq_start < kC) ? (seq_end - seq_start) : kC;
        const int t_len0 = (c_len0 < kTT) ? c_len0 : kTT;
        issue_Q(q_cur_slot, seq_start, t_len0);
    }

    // 通过一致性 256 位读取一次性加载 smem_H[v_len][128]（不使用 .cs）。
    const int hw_id = tid >> 4; // 0..15
    const int hl = tid & 15;    // 0..15
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (init_ptr != nullptr) {
        const bool init_aligned32 =
            ((reinterpret_cast<std::uintptr_t>(init_ptr) & 31u) == 0u);
        if (init_aligned32) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int r = hw_id + step * 16;
                if (r < v_len) {
                    const float8_v v = ld_global_ef_v8_f32(init_ptr + r * kD + hl * 8);
                    reinterpret_cast<float4*>(&smem_H[r][0])[swz(r, hl * 2)] =
                        make_float4(v.a0, v.a1, v.a2, v.a3);
                    reinterpret_cast<float4*>(&smem_H[r][0])[swz(r, hl * 2 + 1)] =
                        make_float4(v.a4, v.a5, v.a6, v.a7);
                }
            }
        } else {
            const float4* init_f4 = reinterpret_cast<const float4*>(init_ptr);
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int r = warp_id + step * 8;
                if (r < v_len) {
                    reinterpret_cast<float4*>(&smem_H[r][0])[swz(r, lane)] =
                        init_f4[r * kD4 + lane];
                }
            }
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp_id + step * 8;
            if (r < v_len) {
                reinterpret_cast<float4*>(&smem_H[r][0])[swz(r, lane)] = zero4;
            }
        }
    }

    // Step 1 mapping: 8 warps x 4 tokens/warp = 32 tokens (kTT=32);
    // inside each warp: v_grp = lane & 7 (4 V-rows v_grp + {0,8,16,24}),
    // k_split = lane >> 3 (0..3, interleaved float4 K-split -> 4x4 tile/thread).
    const int s1_t_base = warp_id * 4;
    const int s1_v_grp = lane & 7;
    const int s1_k_split = lane >> 3;

    // Step 2 mapping: evenly distribute v_len rows across 8 warps (3 or 4 rows/warp).
    const int q_rows = v_len >> 3;  // 3 (for 24/26) or 4 (for 32)
    const int rem_rows = v_len & 7; // 0 (for 24/32) or 2 (for 26)
    const int s2_v_base = warp_id * q_rows + ((warp_id < rem_rows) ? warp_id : rem_rows);
    const int s2_rows = q_rows + ((warp_id < rem_rows) ? 1 : 0);

    for (int ch = ch_begin; ch < ch_end; ++ch) {
        const int local_ch = ch - ch_begin;
        const std::int32_t tok_base = seq_start + local_ch * kC;
        const int c_len = (seq_end - tok_base < kC) ? (seq_end - tok_base) : kC;
        if (c_len <= 0) continue;

        const std::size_t ch_head = static_cast<std::size_t>(ch) * kGdnNumVHeads + h_v;
        const float* g_mat = cp_G + ch_head * (kD * kD);
        const float* dh_mat =
            cp_dH + ch_head * (kD * kD) + static_cast<std::int64_t>(v_base) * kD;
        const float4* dh_f4 = reinterpret_cast<const float4*>(dh_mat);

        const int num_t_tiles = (c_len + kTT - 1) / kTT;
        int cur_slot = q_cur_slot;
        int g_cur_slot = 0;
        float4 acc_h[4];

        // Step 1: Output fixup O[t, v] = O_local[t, v] + dot(Q_eff[t, :], H[v, :])
        #pragma unroll 1
        for (int tt = 0; tt < num_t_tiles; ++tt) {
            const int t0 = tt * kTT;
            const int t_len = (c_len - t0 < kTT) ? (c_len - t0) : kTT;
            const int next_slot = cur_slot ^ 1;
            const bool is_last_t = (tt + 1 == num_t_tiles);

            if (!is_last_t) {
                const int nt_len = (c_len - (t0 + kTT) < kTT) ? (c_len - (t0 + kTT)) : kTT;
                issue_Q(next_slot, tok_base + t0 + kTT, nt_len);
            } else {
                g_cur_slot = next_slot;
                issue_G(g_cur_slot, g_mat, 0);
            }
            cp_async_wait_group<1>();
            __syncthreads();

            // Prefetch cp_O_local for this lane's assigned token BEFORE the FMA loop.
            const int my_t = s1_t_base + s1_k_split;
            const bool do_store = (my_t < t_len);
            const std::int64_t out_row =
                static_cast<std::int64_t>(tok_base + t0 + my_t) * kGdnVDim +
                h_v * kD + v_base + s1_v_grp;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            if (do_store) {
                o0 = ld_global_ca_f32_nv(&cp_O_local[out_row + 0]);
                o1 = ld_global_ca_f32_nv(&cp_O_local[out_row + 8]);
                o2 = ld_global_ca_f32_nv(&cp_O_local[out_row + 16]);
                if (s1_v_grp + 24 < v_len) o3 = ld_global_ca_f32_nv(&cp_O_local[out_row + 24]);
            }

            // On last Q tile, prefetch Step 2's dH straight into registers!
            if (is_last_t) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    if (rr < s2_rows) acc_h[rr] = ld_global_ca_f4_nv(&dh_f4[(s2_v_base + rr) * kD4 + lane]);
                }
            }

            const int rt0 = (s1_t_base + 0 < t_len) ? (s1_t_base + 0) : 0;
            const int rt1 = (s1_t_base + 1 < t_len) ? (s1_t_base + 1) : 0;
            const int rt2 = (s1_t_base + 2 < t_len) ? (s1_t_base + 2) : 0;
            const int rt3 = (s1_t_base + 3 < t_len) ? (s1_t_base + 3) : 0;
            const float4* q0p = reinterpret_cast<const float4*>(&smem_buf[cur_slot][rt0 * kD]);
            const float4* q1p = reinterpret_cast<const float4*>(&smem_buf[cur_slot][rt1 * kD]);
            const float4* q2p = reinterpret_cast<const float4*>(&smem_buf[cur_slot][rt2 * kD]);
            const float4* q3p = reinterpret_cast<const float4*>(&smem_buf[cur_slot][rt3 * kD]);
            const float4* h0p = reinterpret_cast<const float4*>(&smem_H[s1_v_grp + 0][0]);
            const float4* h1p = reinterpret_cast<const float4*>(&smem_H[s1_v_grp + 8][0]);
            const float4* h2p = reinterpret_cast<const float4*>(&smem_H[s1_v_grp + 16][0]);
            const int h3_row = (s1_v_grp + 24 < v_len) ? (s1_v_grp + 24) : 0;
            const float4* h3p = reinterpret_cast<const float4*>(&smem_H[h3_row][0]);

            float c[4][4] = {};
            #pragma unroll 4
            for (int kk = 0; kk < 8; ++kk) {
                const int k4 = kk * 4 + s1_k_split;
                const int sk4 = k4 ^ s1_v_grp;
                const float4 q0 = q0p[k4], q1 = q1p[k4], q2 = q2p[k4], q3 = q3p[k4];
                const float4 h0 = h0p[sk4], h1 = h1p[sk4], h2 = h2p[sk4];
                const float4 h3 = h3p[k4 ^ (h3_row & 7)];
                auto dot4 = [](float4 a, float4 b, float acc) {
                    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
                };
                c[0][0] = dot4(q0, h0, c[0][0]); c[0][1] = dot4(q0, h1, c[0][1]);
                c[0][2] = dot4(q0, h2, c[0][2]); c[0][3] = dot4(q0, h3, c[0][3]);
                c[1][0] = dot4(q1, h0, c[1][0]); c[1][1] = dot4(q1, h1, c[1][1]);
                c[1][2] = dot4(q1, h2, c[1][2]); c[1][3] = dot4(q1, h3, c[1][3]);
                c[2][0] = dot4(q2, h0, c[2][0]); c[2][1] = dot4(q2, h1, c[2][1]);
                c[2][2] = dot4(q2, h2, c[2][2]); c[2][3] = dot4(q2, h3, c[2][3]);
                c[3][0] = dot4(q3, h0, c[3][0]); c[3][1] = dot4(q3, h1, c[3][1]);
                c[3][2] = dot4(q3, h2, c[3][2]); c[3][3] = dot4(q3, h3, c[3][3]);
            }

            // Reduce-scatter split-K=4 across k_split (lane bits 3,4) in 12 shuffles (vs 32).
            const bool hi_half = (s1_k_split & 2) != 0;
            const bool odd_k = (s1_k_split & 1) != 0;
            float mv[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float s0 = hi_half ? c[0][n] : c[2][n];
                const float s1 = hi_half ? c[1][n] : c[3][n];
                const float r0 = (hi_half ? c[2][n] : c[0][n]) + __shfl_xor_sync(0xffffffffu, s0, 16);
                const float r1 = (hi_half ? c[3][n] : c[1][n]) + __shfl_xor_sync(0xffffffffu, s1, 16);
                const float send = odd_k ? r0 : r1;
                mv[n] = (odd_k ? r1 : r0) + __shfl_xor_sync(0xffffffffu, send, 8);
            }

            if (do_store) {
                out_core[out_row + 0] = __float2bfloat16_rn(o0 + mv[0]);
                out_core[out_row + 8] = __float2bfloat16_rn(o1 + mv[1]);
                out_core[out_row + 16] = __float2bfloat16_rn(o2 + mv[2]);
                if (s1_v_grp + 24 < v_len) {
                    out_core[out_row + 24] = __float2bfloat16_rn(o3 + mv[3]);
                }
            }
            cur_slot = next_slot;
            __syncthreads();
        }

        // Step 2: Strict IEEE FP32 state update H_next = dH + H @ G_c (kKT = 32 -> 4 tiles).
        const bool has_next_ch = (ch + 1 < ch_end);
        int next_ch_q_slot = 0;

        #pragma unroll 1
        for (int kt = 0; kt < kNumKTiles; ++kt) {
            const int cur = g_cur_slot ^ (kt & 1);
            const int next = cur ^ 1;
            const int k0 = kt * kKT;

            if (kt + 1 < kNumKTiles) {
                issue_G(next, g_mat, k0 + kKT);
                cp_async_wait_group<1>();
            } else if (has_next_ch) {
                next_ch_q_slot = next;
                const std::int32_t next_tok_base = seq_start + (local_ch + 1) * kC;
                const int next_c_len = (seq_end - next_tok_base < kC) ? (seq_end - next_tok_base) : kC;
                const int next_t_len = (next_c_len < kTT) ? next_c_len : kTT;
                issue_Q(next_ch_q_slot, next_tok_base, next_t_len);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            if (s2_rows == 4) {
                #pragma unroll 4
                for (int k4 = 0; k4 < kKT; k4 += 4) {
                    const int bk4 = (k0 + k4) >> 2;
                    const float4 h0 = reinterpret_cast<const float4*>(&smem_H[s2_v_base + 0][0])[swz(s2_v_base + 0, bk4)];
                    const float4 h1 = reinterpret_cast<const float4*>(&smem_H[s2_v_base + 1][0])[swz(s2_v_base + 1, bk4)];
                    const float4 h2 = reinterpret_cast<const float4*>(&smem_H[s2_v_base + 2][0])[swz(s2_v_base + 2, bk4)];
                    const float4 h3 = reinterpret_cast<const float4*>(&smem_H[s2_v_base + 3][0])[swz(s2_v_base + 3, bk4)];
                    const float4 g0 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 0) * kD])[lane];
                    const float4 g1 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 1) * kD])[lane];
                    acc_h[0].x = fmaf(h0.x, g0.x, acc_h[0].x); acc_h[0].y = fmaf(h0.x, g0.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.x, g0.z, acc_h[0].z); acc_h[0].w = fmaf(h0.x, g0.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.x, g0.x, acc_h[1].x); acc_h[1].y = fmaf(h1.x, g0.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.x, g0.z, acc_h[1].z); acc_h[1].w = fmaf(h1.x, g0.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.x, g0.x, acc_h[2].x); acc_h[2].y = fmaf(h2.x, g0.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.x, g0.z, acc_h[2].z); acc_h[2].w = fmaf(h2.x, g0.w, acc_h[2].w);
                    acc_h[3].x = fmaf(h3.x, g0.x, acc_h[3].x); acc_h[3].y = fmaf(h3.x, g0.y, acc_h[3].y);
                    acc_h[3].z = fmaf(h3.x, g0.z, acc_h[3].z); acc_h[3].w = fmaf(h3.x, g0.w, acc_h[3].w);
                    const float4 g2 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 2) * kD])[lane];
                    acc_h[0].x = fmaf(h0.y, g1.x, acc_h[0].x); acc_h[0].y = fmaf(h0.y, g1.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.y, g1.z, acc_h[0].z); acc_h[0].w = fmaf(h0.y, g1.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.y, g1.x, acc_h[1].x); acc_h[1].y = fmaf(h1.y, g1.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.y, g1.z, acc_h[1].z); acc_h[1].w = fmaf(h1.y, g1.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.y, g1.x, acc_h[2].x); acc_h[2].y = fmaf(h2.y, g1.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.y, g1.z, acc_h[2].z); acc_h[2].w = fmaf(h2.y, g1.w, acc_h[2].w);
                    acc_h[3].x = fmaf(h3.y, g1.x, acc_h[3].x); acc_h[3].y = fmaf(h3.y, g1.y, acc_h[3].y);
                    acc_h[3].z = fmaf(h3.y, g1.z, acc_h[3].z); acc_h[3].w = fmaf(h3.y, g1.w, acc_h[3].w);
                    const float4 g3 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 3) * kD])[lane];
                    acc_h[0].x = fmaf(h0.z, g2.x, acc_h[0].x); acc_h[0].y = fmaf(h0.z, g2.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.z, g2.z, acc_h[0].z); acc_h[0].w = fmaf(h0.z, g2.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.z, g2.x, acc_h[1].x); acc_h[1].y = fmaf(h1.z, g2.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.z, g2.z, acc_h[1].z); acc_h[1].w = fmaf(h1.z, g2.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.z, g2.x, acc_h[2].x); acc_h[2].y = fmaf(h2.z, g2.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.z, g2.z, acc_h[2].z); acc_h[2].w = fmaf(h2.z, g2.w, acc_h[2].w);
                    acc_h[3].x = fmaf(h3.z, g2.x, acc_h[3].x); acc_h[3].y = fmaf(h3.z, g2.y, acc_h[3].y);
                    acc_h[3].z = fmaf(h3.z, g2.z, acc_h[3].z); acc_h[3].w = fmaf(h3.z, g2.w, acc_h[3].w);
                    acc_h[0].x = fmaf(h0.w, g3.x, acc_h[0].x); acc_h[0].y = fmaf(h0.w, g3.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.w, g3.z, acc_h[0].z); acc_h[0].w = fmaf(h0.w, g3.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.w, g3.x, acc_h[1].x); acc_h[1].y = fmaf(h1.w, g3.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.w, g3.z, acc_h[1].z); acc_h[1].w = fmaf(h1.w, g3.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.w, g3.x, acc_h[2].x); acc_h[2].y = fmaf(h2.w, g3.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.w, g3.z, acc_h[2].z); acc_h[2].w = fmaf(h2.w, g3.w, acc_h[2].w);
                    acc_h[3].x = fmaf(h3.w, g3.x, acc_h[3].x); acc_h[3].y = fmaf(h3.w, g3.y, acc_h[3].y);
                    acc_h[3].z = fmaf(h3.w, g3.z, acc_h[3].z); acc_h[3].w = fmaf(h3.w, g3.w, acc_h[3].w);
                }
            } else {
                #pragma unroll 4
                for (int k4 = 0; k4 < kKT; k4 += 4) {
                    const int bk4 = (k0 + k4) >> 2;
                    const float4 h0 = reinterpret_cast<const float4*>(&smem_H[s2_v_base + 0][0])[swz(s2_v_base + 0, bk4)];
                    const float4 h1 = reinterpret_cast<const float4*>(&smem_H[s2_v_base + 1][0])[swz(s2_v_base + 1, bk4)];
                    const float4 h2 = reinterpret_cast<const float4*>(&smem_H[s2_v_base + 2][0])[swz(s2_v_base + 2, bk4)];
                    const float4 g0 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 0) * kD])[lane];
                    const float4 g1 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 1) * kD])[lane];
                    acc_h[0].x = fmaf(h0.x, g0.x, acc_h[0].x); acc_h[0].y = fmaf(h0.x, g0.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.x, g0.z, acc_h[0].z); acc_h[0].w = fmaf(h0.x, g0.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.x, g0.x, acc_h[1].x); acc_h[1].y = fmaf(h1.x, g0.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.x, g0.z, acc_h[1].z); acc_h[1].w = fmaf(h1.x, g0.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.x, g0.x, acc_h[2].x); acc_h[2].y = fmaf(h2.x, g0.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.x, g0.z, acc_h[2].z); acc_h[2].w = fmaf(h2.x, g0.w, acc_h[2].w);
                    const float4 g2 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 2) * kD])[lane];
                    acc_h[0].x = fmaf(h0.y, g1.x, acc_h[0].x); acc_h[0].y = fmaf(h0.y, g1.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.y, g1.z, acc_h[0].z); acc_h[0].w = fmaf(h0.y, g1.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.y, g1.x, acc_h[1].x); acc_h[1].y = fmaf(h1.y, g1.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.y, g1.z, acc_h[1].z); acc_h[1].w = fmaf(h1.y, g1.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.y, g1.x, acc_h[2].x); acc_h[2].y = fmaf(h2.y, g1.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.y, g1.z, acc_h[2].z); acc_h[2].w = fmaf(h2.y, g1.w, acc_h[2].w);
                    const float4 g3 = reinterpret_cast<const float4*>(&smem_buf[cur][(k4 + 3) * kD])[lane];
                    acc_h[0].x = fmaf(h0.z, g2.x, acc_h[0].x); acc_h[0].y = fmaf(h0.z, g2.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.z, g2.z, acc_h[0].z); acc_h[0].w = fmaf(h0.z, g2.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.z, g2.x, acc_h[1].x); acc_h[1].y = fmaf(h1.z, g2.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.z, g2.z, acc_h[1].z); acc_h[1].w = fmaf(h1.z, g2.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.z, g2.x, acc_h[2].x); acc_h[2].y = fmaf(h2.z, g2.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.z, g2.z, acc_h[2].z); acc_h[2].w = fmaf(h2.z, g2.w, acc_h[2].w);
                    acc_h[0].x = fmaf(h0.w, g3.x, acc_h[0].x); acc_h[0].y = fmaf(h0.w, g3.y, acc_h[0].y);
                    acc_h[0].z = fmaf(h0.w, g3.z, acc_h[0].z); acc_h[0].w = fmaf(h0.w, g3.w, acc_h[0].w);
                    acc_h[1].x = fmaf(h1.w, g3.x, acc_h[1].x); acc_h[1].y = fmaf(h1.w, g3.y, acc_h[1].y);
                    acc_h[1].z = fmaf(h1.w, g3.z, acc_h[1].z); acc_h[1].w = fmaf(h1.w, g3.w, acc_h[1].w);
                    acc_h[2].x = fmaf(h2.w, g3.x, acc_h[2].x); acc_h[2].y = fmaf(h2.w, g3.y, acc_h[2].y);
                    acc_h[2].z = fmaf(h2.w, g3.z, acc_h[2].z); acc_h[2].w = fmaf(h2.w, g3.w, acc_h[2].w);
                }
            }
            if (kt + 1 < kNumKTiles) {
                __syncthreads();
            }
        }

        // Write updated rows back into XOR-swizzled smem_H.
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            if (rr < s2_rows) {
                const int vr = s2_v_base + rr;
                reinterpret_cast<float4*>(&smem_H[vr][0])[swz(vr, lane)] = acc_h[rr];
            }
        }
        q_cur_slot = next_ch_q_slot;
        __syncthreads();
    }

    // 通过 256 位一致性写回一次性将 smem_H[v_len][128] 写回 final_state（不使用 .cs）。
    if ((reinterpret_cast<std::uintptr_t>(dst_state) & 31u) == 0u) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r = hw_id + step * 16;
            if (r < v_len) {
                const float4 lo = reinterpret_cast<const float4*>(&smem_H[r][0])[swz(r, hl * 2)];
                const float4 hi = reinterpret_cast<const float4*>(&smem_H[r][0])[swz(r, hl * 2 + 1)];
                st_global_wb_v8_f32(
                    dst_state + r * kD + hl * 8,
                    float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w});
            }
        }
    } else {
        float4* dst_f4 = reinterpret_cast<float4*>(dst_state);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp_id + step * 8;
            if (r < v_len) {
                dst_f4[r * kD4 + lane] =
                    reinterpret_cast<const float4*>(&smem_H[r][0])[swz(r, lane)];
            }
        }
    }
}

// ============================================================================
// 4d. gdn_cp_chunk_fixup_wide_kernel<Splits>
//     launch_gdn_chunked_prefill_cp 使用的高吞吐 97.5 KiB 动态共享内存第二遍扫描核函数：
//     - 步长 132 填充的 smem_H[32][132]（16,896 B，FP32）+ 双缓冲
//       smem_buf[2][64*128]（65,536 B，FP32）+ 预拆分 BF16 smem_H_hi/lo[32][136]
//       （17,408 B）= 99,840 B（97.5 KiB <= SM120 动态上限 101,376 B）。
//     - 步骤 1（Q_eff @ H^T + O_local -> BF16 out_core，不改动 FP32 状态 H）：
//       3 次 16 位 BF16->FP32 矩阵乘拆解（hi*hi + hi*lo + lo*hi，禁用 TF32），
//       异或交错 cp.async.cg 加载 Q_eff 与预拆分 smem_H_hi/lo（零存储体冲突），
//       预取 64 位 ld_global_cs_f2_nv 读取 cp_O_local，32 位连续合并写回 out_core。
//     - 步骤 2（H_next = dH + H @ G_c，严格 IEEE FP32，禁用 TF32）：
//       同步前等待 cp.async 流水线（每块减少 2 次栅栏），将普通 dH128 预取均衡分配到
//       kt=0 和 kt=1 中重叠执行，Splits==5 上使用软件流水线 h/g 乘加循环（同时覆盖 7 行与 6 行），
//       跨两个 k_sp 线程束执行并行共享内存归约并刷新 smem_H_hi/lo
//       （Splits==4 时使用线程束内 __shfl_xor_sync(16) 归约并刷新）。
//     - initial/final state 使用原生 SM120 256 位绕过 L1 且允许 L2 提前回收的读取与 256 位写回。
//     严格 IEEE FP32 状态（误差 <= 2e-7，禁用 TF32），零线程栈帧，零本地显存，
//     禁止立即回收缓存的写回指令（STG.E.EF），可变缓冲区不使用只读缓存。
// ============================================================================
constexpr std::size_t kGdnCpFixupWideSmemBytes =
    (32 * 132) * sizeof(float) +
    (2 * 64 * 128) * sizeof(float) +
    (2 * 32 * 136) * sizeof(__nv_bfloat16); // 99,840 B (97.5 KiB <= 101,376 B)

template <int Splits, bool FusedNorm>
__device__ __forceinline__ void gdn_cp_chunk_fixup_wide_impl(
    const float* cp_G,
    const float* cp_dH,
    const float* cp_Q_eff,
    const float* cp_O_local,
    const float* initial_state,
    float* final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    std::int64_t z_row_stride,
    float eps) {
    static_assert(Splits == 4 || Splits == 5, "Splits must be 4 or 5");
    constexpr int kC = kGdnChunkSize; // 64
    constexpr int kD = kGdnHeadDim;   // 128
    constexpr int kD4 = kD / 4;       // 32
    constexpr int kHStride = 132;     // 132 % 32 = 4 -> 0 bank conflicts in Step 2!
    constexpr int kHStride4 = kHStride / 4; // 33
    constexpr int kBfStride = 136;    // 272 B -> 0 bank conflicts in Step 1 TC3!
    constexpr int kBufFloats = kC * kD;     // 8,192 floats = 32,768 B

    const int h_v = blockIdx.x;
    const int sp = blockIdx.y;
    const int seq = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int grp = lane >> 2;    // 0..7
    const int t4 = lane & 3;      // 0..3

    const int v_base = (Splits == 5) ? ((sp < 4) ? (sp * 26) : 104) : (sp * 32);
    const int v_len = (Splits == 5) ? ((sp < 4) ? 26 : 24) : 32;

    const std::int32_t slot =
        (cache_indices != nullptr) ? ld_global_en_s32(&cache_indices[seq]) : -1;
    if (slot < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t seq_start = ld_global_en_s32(&cu_seqlens[seq]);
    const std::int32_t seq_end = ld_global_en_s32(&cu_seqlens[seq + 1]);
    if (seq_end <= seq_start) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int ch_begin = ld_global_en_s32(&chunk_offsets[seq]);
    const int ch_end = ld_global_en_s32(&chunk_offsets[seq + 1]);
    if (ch_end <= ch_begin) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const bool has_init =
        ((has_initial_state == nullptr) ||
         (ld_global_en_u8(reinterpret_cast<const std::uint8_t*>(&has_initial_state[seq])) != 0)) &&
        (initial_state != nullptr);

    const std::int64_t state_offset =
        static_cast<std::int64_t>(slot) * slot_stride +
        static_cast<std::int64_t>(h_v) * kD * kD +
        static_cast<std::int64_t>(v_base) * kD;
    float* dst_state = final_state + state_offset;
    const float* init_ptr = has_init ? (initial_state + state_offset) : nullptr;
    const bool ol_aligned8 = (reinterpret_cast<std::uintptr_t>(cp_O_local) & 7u) == 0u;
    const bool out_aligned4 = (reinterpret_cast<std::uintptr_t>(out_core) & 3u) == 0u;

    extern __shared__ float smem_raw[];
    float* smem_H = smem_raw;
    float (*smem_buf)[kBufFloats] =
        reinterpret_cast<float (*)[kBufFloats]>(smem_raw + 32 * kHStride);
    __nv_bfloat16* smem_H_hi =
        reinterpret_cast<__nv_bfloat16*>(smem_raw + 32 * kHStride + 2 * kBufFloats);
    __nv_bfloat16* smem_H_lo = smem_H_hi + 32 * kBfStride;
    // Reuse row-0 unused padding slot smem_H[128] (0 B extra static/dynamic SMEM!).
    int* smem_is_last_ptr = reinterpret_cast<int*>(smem_H + 128);

    auto swz_q = [](int r, int col4) -> int { return col4 ^ (r & 7); };

    auto issue_Q64 = [&](int buf_slot, std::int32_t tok_base, int c_len) {
        float* dst = smem_buf[buf_slot];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = warp_id + s * 8;
            if (r < c_len) {
                const float* src = cp_Q_eff +
                    static_cast<std::int64_t>(tok_base + r) * kGdnVDim + h_v * kD;
                cp_async_cg_16B(dst + r * kD + swz_q(r, lane) * 4, src + lane * 4);
            }
        }
        cp_async_commit_group();
    };

    auto issue_G64 = [&](int buf_slot, const float* g_mat, int k0) {
        float* dst = smem_buf[buf_slot];
        const float4* gn = reinterpret_cast<const float4*>(
            g_mat + static_cast<std::int64_t>(k0) * kD);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = warp_id + s * 8;
            cp_async_cg_16B(dst + r * kD + lane * 4, gn + r * kD4 + lane);
        }
        cp_async_commit_group();
    };

    auto fma4 = [](float s, float4 g, float4& acc) {
        acc.x = fmaf(s, g.x, acc.x);
        acc.y = fmaf(s, g.y, acc.y);
        acc.z = fmaf(s, g.z, acc.z);
        acc.w = fmaf(s, g.w, acc.w);
    };

    // SM120 核函数提前启动重叠：在第一遍扫描收尾期间，先加载并预拆分 initial_state -> smem_H / smem_H_hi/lo
    // （与第一遍写入的 cp_G/cp_dH/cp_Q_eff/cp_O_local 完全分离）。
    const int hw_id = tid >> 4; // 0..15
    const int hl = tid & 15;    // 0..15
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool init_aligned32 =
        (init_ptr != nullptr) && ((reinterpret_cast<std::uintptr_t>(init_ptr) & 31u) == 0u);
    if (init_aligned32) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r = hw_id + step * 16;
            float4 f0 = zero4, f1 = zero4;
            if (r < v_len) {
                const float8_v v = ld_global_ef_v8_f32_v(init_ptr + r * kD + hl * 8);
                f0 = make_float4(v.a0, v.a1, v.a2, v.a3);
                f1 = make_float4(v.a4, v.a5, v.a6, v.a7);
            }
            reinterpret_cast<float4*>(smem_H + r * kHStride)[hl * 2 + 0] = f0;
            reinterpret_cast<float4*>(smem_H + r * kHStride)[hl * 2 + 1] = f1;
            std::uint32_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
            split_f32x2_to_2bf16x2(f0.x, f0.y, hi0, lo0);
            split_f32x2_to_2bf16x2(f0.z, f0.w, hi1, lo1);
            split_f32x2_to_2bf16x2(f1.x, f1.y, hi2, lo2);
            split_f32x2_to_2bf16x2(f1.z, f1.w, hi3, lo3);
            reinterpret_cast<uint4*>(smem_H_hi + r * kBfStride)[hl] =
                make_uint4(hi0, hi1, hi2, hi3);
            reinterpret_cast<uint4*>(smem_H_lo + r * kBfStride)[hl] =
                make_uint4(lo0, lo1, lo2, lo3);
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp_id + step * 8;
            float4 fv = zero4;
            if (r < v_len && init_ptr != nullptr) {
                fv = ld_global_ca_f4_nv(reinterpret_cast<const float4*>(init_ptr) + r * kD4 + lane);
            }
            reinterpret_cast<float4*>(smem_H + r * kHStride)[lane] = fv;
            std::uint32_t hi0, lo0, hi1, lo1;
            split_f32x2_to_2bf16x2(fv.x, fv.y, hi0, lo0);
            split_f32x2_to_2bf16x2(fv.z, fv.w, hi1, lo1);
            reinterpret_cast<uint2*>(smem_H_hi + r * kBfStride)[lane] = make_uint2(hi0, hi1);
            reinterpret_cast<uint2*>(smem_H_lo + r * kBfStride)[lane] = make_uint2(lo0, lo1);
        }
    }

    // Strictly wait for Pass 1 (cp_G/cp_dH/cp_Q_eff/cp_O_local/done_count) BEFORE reading!
    gdn_pdl_wait_primary();

    int q_cur_slot = 0;
    {
        const int c_len0 = (seq_end - seq_start < kC) ? (seq_end - seq_start) : kC;
        issue_Q64(q_cur_slot, seq_start, c_len0);
    }
    cp_async_wait_group<0>();
    __syncthreads();

    // Step 1 TC3 geometry (8 warps = 4 M-tiles x 2 N-groups of 16 V-cols each).
    const int tc_mt = warp_id >> 1; // 0..3
    const int tc_ng = warp_id & 1;  // 0..1

    // Step 2 thread-group geometry:
    // - Splits == 5: 4 M-groups ({7,7,6,6} or {6,6,6,6}) x 2 K-splits
    // - Splits == 4: 8 M-groups (4 rows/warp) x 2 intra-warp half-warp K-splits
    const int m_grp = warp_id >> 1;
    const int k_sp = warp_id & 1;
    const int q_r5 = v_len >> 2;
    const int rem_r5 = v_len & 3;
    const int s2_v_base5 = m_grp * q_r5 + ((m_grp < rem_r5) ? m_grp : rem_r5);
    const int s2_rows5 = q_r5 + ((m_grp < rem_r5) ? 1 : 0);

    const int k_hw = lane >> 4;
    const int lane_n = lane & 15;
    const int s2_v_base4 = warp_id * 4;

    const bool fused_aligned32 = FusedNorm &&
        ((reinterpret_cast<std::uintptr_t>(out_core) & 31u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z) & 31u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(norm_weight) & 31u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out_gated) & 31u) == 0u) &&
        ((z_row_stride & 15) == 0);

    for (int ch = ch_begin; ch < ch_end; ++ch) {
        const int local_ch = ch - ch_begin;
        const std::int32_t tok_base = seq_start + local_ch * kC;
        const int c_len = (seq_end - tok_base < kC) ? (seq_end - tok_base) : kC;
        if (c_len <= 0) continue;

        const std::size_t ch_head = static_cast<std::size_t>(ch) * kGdnNumVHeads + h_v;
        const float* g_mat = cp_G + ch_head * (kD * kD);
        const float4* dh_f4 = reinterpret_cast<const float4*>(
            cp_dH + ch_head * (kD * kD) + static_cast<std::int64_t>(v_base) * kD);

        const int g_slot0 = q_cur_slot ^ 1;
        issue_G64(g_slot0, g_mat, 0);

        // Step 1: Zero-bank-conflict 3-MMA BF16-TC output fixup (BF16 out_core ONLY;
        // NEVER touches FP32 state H, ZERO TF32!). Uses L2-preserving streaming loads on
        // read-once cp_O_local so shared cp_G/cp_Q_eff remain pinned in L2 across all V-splits!
        {
            const int r0 = tc_mt * 16 + grp;
            const int r1 = r0 + 8;
            const int vc0 = tc_ng * 16 + t4 * 2;
            const int vc1 = vc0 + 8;
            const bool v0_ok = (Splits == 4) || (vc0 < v_len);
            const bool v1_ok = (Splits == 4) || (vc1 < v_len);
            const std::int64_t row0 =
                static_cast<std::int64_t>(tok_base + r0) * kGdnVDim + h_v * kD + v_base;
            const std::int64_t row1 =
                static_cast<std::int64_t>(tok_base + r1) * kGdnVDim + h_v * kD + v_base;

            auto load_ol2 = [&](std::int64_t idx) -> float2 {
                if (ol_aligned8) {
                    return ld_global_na_ef_f2(reinterpret_cast<const float2*>(&cp_O_local[idx]));
                }
                return make_float2(ld_global_na_ef_f32(&cp_O_local[idx]),
                                   ld_global_na_ef_f32(&cp_O_local[idx + 1]));
            };

            float2 ol00 = make_float2(0.0f, 0.0f), ol01 = ol00, ol10 = ol00, ol11 = ol00;
            if (r0 < c_len) {
                if (v0_ok) ol00 = load_ol2(row0 + vc0);
                if (v1_ok) ol01 = load_ol2(row0 + vc1);
            }
            if (r1 < c_len) {
                if (v0_ok) ol10 = load_ol2(row1 + vc0);
                if (v1_ok) ol11 = load_ol2(row1 + vc1);
            }

            const int qr0 = (r0 < c_len) ? r0 : 0;
            const int qr1 = (r1 < c_len) ? r1 : 0;
            const float* q0p = smem_buf[q_cur_slot] + qr0 * kD;
            const float* q1p = smem_buf[q_cur_slot] + qr1 * kD;
            const std::uint32_t* h0_hi =
                reinterpret_cast<const std::uint32_t*>(smem_H_hi + (tc_ng * 16 + 0 + grp) * kBfStride);
            const std::uint32_t* h0_lo =
                reinterpret_cast<const std::uint32_t*>(smem_H_lo + (tc_ng * 16 + 0 + grp) * kBfStride);
            const std::uint32_t* h1_hi =
                reinterpret_cast<const std::uint32_t*>(smem_H_hi + (tc_ng * 16 + 8 + grp) * kBfStride);
            const std::uint32_t* h1_lo =
                reinterpret_cast<const std::uint32_t*>(smem_H_lo + (tc_ng * 16 + 8 + grp) * kBfStride);

            float d0[4] = {}, l0[4] = {}, d1[4] = {}, l1[4] = {};
            #pragma unroll
            for (int ks = 0; ks < kD; ks += 16) {
                const int s0 = ks + t4 * 2;
                const int s1 = s0 + 8;
                const int u0 = s0 >> 1;
                const int u1 = s1 >> 1;
                const int c4_0 = s0 >> 2, c2_0 = (s0 >> 1) & 1;
                const int c4_1 = s1 >> 2, c2_1 = (s1 >> 1) & 1;
                const float2 q0a = *reinterpret_cast<const float2*>(q0p + swz_q(qr0, c4_0) * 4 + c2_0 * 2);
                const float2 q1a = *reinterpret_cast<const float2*>(q1p + swz_q(qr1, c4_0) * 4 + c2_0 * 2);
                const float2 q0b = *reinterpret_cast<const float2*>(q0p + swz_q(qr0, c4_1) * 4 + c2_1 * 2);
                const float2 q1b = *reinterpret_cast<const float2*>(q1p + swz_q(qr1, c4_1) * 4 + c2_1 * 2);
                std::uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                split_f32x2_to_2bf16x2(q0a.x, q0a.y, ah0, al0);
                split_f32x2_to_2bf16x2(q1a.x, q1a.y, ah1, al1);
                split_f32x2_to_2bf16x2(q0b.x, q0b.y, ah2, al2);
                split_f32x2_to_2bf16x2(q1b.x, q1b.y, ah3, al3);

                const std::uint32_t bh0 = h0_hi[u0], bl0 = h0_lo[u0];
                const std::uint32_t bh1 = h0_hi[u1], bl1 = h0_lo[u1];
                mma_m16n8k16_bf16_f32(l0[0], l0[1], l0[2], l0[3], ah0, ah1, ah2, ah3, bl0, bl1, l0[0], l0[1], l0[2], l0[3]);
                mma_m16n8k16_bf16_f32(l0[0], l0[1], l0[2], l0[3], al0, al1, al2, al3, bh0, bh1, l0[0], l0[1], l0[2], l0[3]);
                mma_m16n8k16_bf16_f32(d0[0], d0[1], d0[2], d0[3], ah0, ah1, ah2, ah3, bh0, bh1, d0[0], d0[1], d0[2], d0[3]);

                const std::uint32_t bh2 = h1_hi[u0], bl2 = h1_lo[u0];
                const std::uint32_t bh3 = h1_hi[u1], bl3 = h1_lo[u1];
                mma_m16n8k16_bf16_f32(l1[0], l1[1], l1[2], l1[3], ah0, ah1, ah2, ah3, bl2, bl3, l1[0], l1[1], l1[2], l1[3]);
                mma_m16n8k16_bf16_f32(l1[0], l1[1], l1[2], l1[3], al0, al1, al2, al3, bh2, bh3, l1[0], l1[1], l1[2], l1[3]);
                mma_m16n8k16_bf16_f32(d1[0], d1[1], d1[2], d1[3], ah0, ah1, ah2, ah3, bh2, bh3, d1[0], d1[1], d1[2], d1[3]);
            }

            auto store_o2 = [&](std::int64_t idx, float a, float b) {
                if constexpr (FusedNorm) {
                    if (out_aligned4) {
                        st_global_cg_u32(&out_core[idx], pack_f32x2_to_bf16x2(a, b));
                    } else {
                        st_global_cg_u16(&out_core[idx + 0], __bfloat16_as_ushort(__float2bfloat16_rn(a)));
                        st_global_cg_u16(&out_core[idx + 1], __bfloat16_as_ushort(__float2bfloat16_rn(b)));
                    }
                } else {
                    if (out_aligned4) {
                        st_global_u32(&out_core[idx], pack_f32x2_to_bf16x2(a, b));
                    } else {
                        out_core[idx + 0] = __float2bfloat16_rn(a);
                        out_core[idx + 1] = __float2bfloat16_rn(b);
                    }
                }
            };
            if (r0 < c_len) {
                if (v0_ok) store_o2(row0 + vc0, ol00.x + d0[0] + l0[0], ol00.y + d0[1] + l0[1]);
                if (v1_ok) store_o2(row0 + vc1, ol01.x + d1[0] + l1[0], ol01.y + d1[1] + l1[1]);
            }
            if (r1 < c_len) {
                if (v0_ok) store_o2(row1 + vc0, ol10.x + d0[2] + l0[2], ol10.y + d0[3] + l0[3]);
                if (v1_ok) store_o2(row1 + vc1, ol11.x + d1[2] + l1[2], ol11.y + d1[3] + l1[3]);
            }
        }

        // Fused L2-resident RMSNorm * sigmoid(z) epilogue: runs on the LAST V-split for
        // (ch, h_v) WHILE G[0..63] cp.async is in flight! Reads 16 KiB out_core straight
        // from L2 (ZERO GDDR7 DRAM read!) and marks dead staging lines L2::evict_first!
        if constexpr (FusedNorm) {
            __syncthreads();
            if (tid == 0) {
                // Preceded by __syncthreads(); atom.global.acq_rel.gpu already emits
                // MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR + ATOMG + CCTL.IVALL (no duplicate fence!).
                const std::int32_t prev = atomic_add_acq_rel_gpu_s32(
                    &done_count[static_cast<std::int64_t>(ch) * kGdnNumVHeads + h_v], 1);
                *smem_is_last_ptr = (prev == Splits - 1) ? 1 : 0;
            }
            __syncthreads();
            if (*smem_is_last_ptr != 0) {
                const int qw = tid >> 3;    // 0..31 (32 tokens/pass)
                const int lane8 = tid & 7;  // 0..7  (8 threads x 16 BF16 = 128)
                const int d_base = lane8 * 16;
                // Uniform 8-lane sub-warp mask so c_len % 4 != 0 never deadlocks WARPSYNC!
                const unsigned mask8 = 0xffu << (lane & 24);
                const __nv_bfloat16* w_ptr = norm_weight + d_base;
                if (fused_aligned32) {
                    const uint8_v wu = ld_global_nc_v8_b32(w_ptr);
                    const std::uint32_t w_raw[8] = {wu.x0, wu.x1, wu.x2, wu.x3, wu.x4, wu.x5, wu.x6, wu.x7};
                    #pragma unroll 1
                    for (int pass = 0; pass < 2; ++pass) {
                        const int t_loc = qw + pass * 32;
                        if (t_loc < c_len) {
                            const std::int64_t tok = static_cast<std::int64_t>(tok_base + t_loc);
                            const __nv_bfloat16* c_ptr = out_core + tok * kGdnVDim + h_v * kD + d_base;
                            const __nv_bfloat16* z_ptr = z + tok * z_row_stride + h_v * kD + d_base;
                            __nv_bfloat16* o_ptr = out_gated + tok * kGdnVDim + h_v * kD + d_base;
                            const uint8_v cu = ld_global_na_ef_v8_b32_v(c_ptr);
                            const uint8_v zu = ld_global_ef_v8_b32_v(z_ptr);
                            const std::uint32_t c_raw[8] = {cu.x0, cu.x1, cu.x2, cu.x3, cu.x4, cu.x5, cu.x6, cu.x7};
                            const std::uint32_t z_raw[8] = {zu.x0, zu.x1, zu.x2, zu.x3, zu.x4, zu.x5, zu.x6, zu.x7};
                            float sq = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float2 cf = bf16x2_to_f2_fast(c_raw[i]);
                                sq = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sq));
                            }
                            sq += __shfl_xor_sync(mask8, sq, 4);
                            sq += __shfl_xor_sync(mask8, sq, 2);
                            sq += __shfl_xor_sync(mask8, sq, 1);
                            const float inv = fast_rsqrt_f32(sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);
                            std::uint32_t o_raw[8];
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float2 cf = bf16x2_to_f2_fast(c_raw[i]);
                                const float2 zf = bf16x2_to_f2_fast(z_raw[i]);
                                const float2 wf = bf16x2_to_f2_fast(w_raw[i]);
                                o_raw[i] = pack_f32x2_to_bf16x2(
                                    cf.x * inv * wf.x * fast_sigmoid_tanh_f32(zf.x),
                                    cf.y * inv * wf.y * fast_sigmoid_tanh_f32(zf.y));
                            }
                            st_global_v8_b32(
                                o_ptr,
                                uint8_v{o_raw[0], o_raw[1], o_raw[2], o_raw[3], o_raw[4], o_raw[5], o_raw[6], o_raw[7]});
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int pass = 0; pass < 2; ++pass) {
                        const int t_loc = qw + pass * 32;
                        if (t_loc < c_len) {
                            const std::int64_t tok = static_cast<std::int64_t>(tok_base + t_loc);
                            const __nv_bfloat16* c_ptr = out_core + tok * kGdnVDim + h_v * kD + d_base;
                            const __nv_bfloat16* z_ptr = z + tok * z_row_stride + h_v * kD + d_base;
                            __nv_bfloat16* o_ptr = out_gated + tok * kGdnVDim + h_v * kD + d_base;
                            float sq = 0.0f;
                            #pragma unroll 1
                            for (int i = 0; i < 16; ++i) {
                                const float cv = __bfloat162float(ld_global_cg_bf16(&c_ptr[i]));
                                sq = fmaf(cv, cv, sq);
                            }
                            sq += __shfl_xor_sync(mask8, sq, 4);
                            sq += __shfl_xor_sync(mask8, sq, 2);
                            sq += __shfl_xor_sync(mask8, sq, 1);
                            const float inv = fast_rsqrt_f32(sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);
                            #pragma unroll 1
                            for (int i = 0; i < 16; ++i) {
                                const float cv = __bfloat162float(ld_global_cg_bf16(&c_ptr[i]));
                                const float zv = __bfloat162float(ld_global_ca_bf16(&z_ptr[i]));
                                const float wv = __bfloat162float(w_ptr[i]);
                                o_ptr[i] = __float2bfloat16_rn(cv * inv * wv * fast_sigmoid_tanh_f32(zv));
                            }
                        }
                    }
                }
            }
        }

        // Wait-before-barrier: G[0..63] ready AND all warps finished reading smem_buf[q_cur_slot].
        cp_async_wait_group<0>();
        __syncthreads();

        // Step 2: 100% STRICT IEEE FP32 state update H_next = dH + H @ G_c.
        // Lean register schedule (no duplicate nh0..nh6 / live dh4_0+dh4_1 arrays) trims
        // REG:197/175 -> <= 128 with STACK:0, LOCAL:0 and L2-preserving ld_global_na_ef_f4!
        const bool has_next_ch = (ch + 1 < ch_end);
        const int next_ch_q_slot = g_slot0;
        issue_G64(q_cur_slot, g_mat, 64);

        float4 acc5[7] = {};
        float4 acc4_0[4] = {}, acc4_1[4] = {};

        auto run_s2 = [&](int kt, int buf_slot) {
            if constexpr (Splits == 5) {
                const int k_sub = k_sp * 32;
                const float4* gp = reinterpret_cast<const float4*>(smem_buf[buf_slot] + k_sub * kD) + lane;
                const float4* hp = reinterpret_cast<const float4*>(smem_H + s2_v_base5 * kHStride) +
                                   ((kt * 64 + k_sub) >> 2);
                if (s2_rows5 == 7) {
                    #pragma unroll 2
                    for (int k4 = 0; k4 < 8; ++k4) {
                        const float4 h0 = hp[0 * kHStride4 + k4];
                        const float4 h1 = hp[1 * kHStride4 + k4];
                        const float4 h2 = hp[2 * kHStride4 + k4];
                        const float4 h3 = hp[3 * kHStride4 + k4];
                        const float4 h4 = hp[4 * kHStride4 + k4];
                        const float4 h5 = hp[5 * kHStride4 + k4];
                        const float4 h6 = hp[6 * kHStride4 + k4];
                        const float4 g0 = gp[(k4 * 4 + 0) * kD4];
                        const float4 g1 = gp[(k4 * 4 + 1) * kD4];
                        fma4(h0.x, g0, acc5[0]); fma4(h1.x, g0, acc5[1]); fma4(h2.x, g0, acc5[2]);
                        fma4(h3.x, g0, acc5[3]); fma4(h4.x, g0, acc5[4]); fma4(h5.x, g0, acc5[5]);
                        fma4(h6.x, g0, acc5[6]);
                        const float4 g2 = gp[(k4 * 4 + 2) * kD4];
                        fma4(h0.y, g1, acc5[0]); fma4(h1.y, g1, acc5[1]); fma4(h2.y, g1, acc5[2]);
                        fma4(h3.y, g1, acc5[3]); fma4(h4.y, g1, acc5[4]); fma4(h5.y, g1, acc5[5]);
                        fma4(h6.y, g1, acc5[6]);
                        const float4 g3 = gp[(k4 * 4 + 3) * kD4];
                        fma4(h0.z, g2, acc5[0]); fma4(h1.z, g2, acc5[1]); fma4(h2.z, g2, acc5[2]);
                        fma4(h3.z, g2, acc5[3]); fma4(h4.z, g2, acc5[4]); fma4(h5.z, g2, acc5[5]);
                        fma4(h6.z, g2, acc5[6]);
                        fma4(h0.w, g3, acc5[0]); fma4(h1.w, g3, acc5[1]); fma4(h2.w, g3, acc5[2]);
                        fma4(h3.w, g3, acc5[3]); fma4(h4.w, g3, acc5[4]); fma4(h5.w, g3, acc5[5]);
                        fma4(h6.w, g3, acc5[6]);
                    }
                } else {
                    #pragma unroll 2
                    for (int k4 = 0; k4 < 8; ++k4) {
                        const float4 h0 = hp[0 * kHStride4 + k4];
                        const float4 h1 = hp[1 * kHStride4 + k4];
                        const float4 h2 = hp[2 * kHStride4 + k4];
                        const float4 h3 = hp[3 * kHStride4 + k4];
                        const float4 h4 = hp[4 * kHStride4 + k4];
                        const float4 h5 = hp[5 * kHStride4 + k4];
                        const float4 g0 = gp[(k4 * 4 + 0) * kD4];
                        const float4 g1 = gp[(k4 * 4 + 1) * kD4];
                        fma4(h0.x, g0, acc5[0]); fma4(h1.x, g0, acc5[1]); fma4(h2.x, g0, acc5[2]);
                        fma4(h3.x, g0, acc5[3]); fma4(h4.x, g0, acc5[4]); fma4(h5.x, g0, acc5[5]);
                        const float4 g2 = gp[(k4 * 4 + 2) * kD4];
                        fma4(h0.y, g1, acc5[0]); fma4(h1.y, g1, acc5[1]); fma4(h2.y, g1, acc5[2]);
                        fma4(h3.y, g1, acc5[3]); fma4(h4.y, g1, acc5[4]); fma4(h5.y, g1, acc5[5]);
                        const float4 g3 = gp[(k4 * 4 + 3) * kD4];
                        fma4(h0.z, g2, acc5[0]); fma4(h1.z, g2, acc5[1]); fma4(h2.z, g2, acc5[2]);
                        fma4(h3.z, g2, acc5[3]); fma4(h4.z, g2, acc5[4]); fma4(h5.z, g2, acc5[5]);
                        fma4(h0.w, g3, acc5[0]); fma4(h1.w, g3, acc5[1]); fma4(h2.w, g3, acc5[2]);
                        fma4(h3.w, g3, acc5[3]); fma4(h4.w, g3, acc5[4]); fma4(h5.w, g3, acc5[5]);
                    }
                }
            } else {
                const int k_sub = k_hw * 32;
                const float4* gp = reinterpret_cast<const float4*>(smem_buf[buf_slot] + k_sub * kD) + lane_n;
                const float4* hp = reinterpret_cast<const float4*>(smem_H + s2_v_base4 * kHStride) +
                                   ((kt * 64 + k_sub) >> 2);
                #pragma unroll 2
                for (int k4 = 0; k4 < 8; ++k4) {
                    const float4 h0 = hp[0 * kHStride4 + k4], h1 = hp[1 * kHStride4 + k4];
                    const float4 h2 = hp[2 * kHStride4 + k4], h3 = hp[3 * kHStride4 + k4];
                    {
                        const float4 ga = gp[(k4 * 4 + 0) * kD4], gb = gp[(k4 * 4 + 0) * kD4 + 16];
                        fma4(h0.x, ga, acc4_0[0]); fma4(h0.x, gb, acc4_1[0]);
                        fma4(h1.x, ga, acc4_0[1]); fma4(h1.x, gb, acc4_1[1]);
                        fma4(h2.x, ga, acc4_0[2]); fma4(h2.x, gb, acc4_1[2]);
                        fma4(h3.x, ga, acc4_0[3]); fma4(h3.x, gb, acc4_1[3]);
                    }
                    {
                        const float4 ga = gp[(k4 * 4 + 1) * kD4], gb = gp[(k4 * 4 + 1) * kD4 + 16];
                        fma4(h0.y, ga, acc4_0[0]); fma4(h0.y, gb, acc4_1[0]);
                        fma4(h1.y, ga, acc4_0[1]); fma4(h1.y, gb, acc4_1[1]);
                        fma4(h2.y, ga, acc4_0[2]); fma4(h2.y, gb, acc4_1[2]);
                        fma4(h3.y, ga, acc4_0[3]); fma4(h3.y, gb, acc4_1[3]);
                    }
                    {
                        const float4 ga = gp[(k4 * 4 + 2) * kD4], gb = gp[(k4 * 4 + 2) * kD4 + 16];
                        fma4(h0.z, ga, acc4_0[0]); fma4(h0.z, gb, acc4_1[0]);
                        fma4(h1.z, ga, acc4_0[1]); fma4(h1.z, gb, acc4_1[1]);
                        fma4(h2.z, ga, acc4_0[2]); fma4(h2.z, gb, acc4_1[2]);
                        fma4(h3.z, ga, acc4_0[3]); fma4(h3.z, gb, acc4_1[3]);
                    }
                    {
                        const float4 ga = gp[(k4 * 4 + 3) * kD4], gb = gp[(k4 * 4 + 3) * kD4 + 16];
                        fma4(h0.w, ga, acc4_0[0]); fma4(h0.w, gb, acc4_1[0]);
                        fma4(h1.w, ga, acc4_0[1]); fma4(h1.w, gb, acc4_1[1]);
                        fma4(h2.w, ga, acc4_0[2]); fma4(h2.w, gb, acc4_1[2]);
                        fma4(h3.w, ga, acc4_0[3]); fma4(h3.w, gb, acc4_1[3]);
                    }
                }
            }
        };

        run_s2(0, g_slot0);
        cp_async_wait_group<0>();
        __syncthreads();

        if (has_next_ch) {
            const std::int32_t next_tok_base = seq_start + (local_ch + 1) * kC;
            const int next_c_len =
                (seq_end - next_tok_base < kC) ? (seq_end - next_tok_base) : kC;
            issue_Q64(next_ch_q_slot, next_tok_base, next_c_len);
        }

        // L1-bypassing + L2-128B-prefetching read-once dH prefetch overlapped with kt=1!
        float4 dh_buf[4];
        if constexpr (Splits == 5) {
            if (k_sp == 0) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    if (rr < s2_rows5) {
                        dh_buf[rr] = ld_global_na_ef_f4(&dh_f4[(s2_v_base5 + rr) * kD4 + lane]);
                    }
                }
            } else {
                #pragma unroll
                for (int rr = 4; rr < 7; ++rr) {
                    if (rr < s2_rows5) {
                        dh_buf[rr - 4] = ld_global_na_ef_f4(&dh_f4[(s2_v_base5 + rr) * kD4 + lane]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                dh_buf[rr] = ld_global_na_ef_f4(&dh_f4[(s2_v_base4 + rr) * kD4 + lane]);
            }
        }

        run_s2(1, q_cur_slot);

        // Add prefetched dH, reduce K-splits in parallel, and refresh smem_H + smem_H_hi/lo.
        if constexpr (Splits == 5) {
            if (k_sp == 0) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    if (rr < s2_rows5) {
                        acc5[rr].x += dh_buf[rr].x; acc5[rr].y += dh_buf[rr].y;
                        acc5[rr].z += dh_buf[rr].z; acc5[rr].w += dh_buf[rr].w;
                    }
                }
            } else {
                #pragma unroll
                for (int rr = 4; rr < 7; ++rr) {
                    if (rr < s2_rows5) {
                        acc5[rr].x += dh_buf[rr - 4].x; acc5[rr].y += dh_buf[rr - 4].y;
                        acc5[rr].z += dh_buf[rr - 4].z; acc5[rr].w += dh_buf[rr - 4].w;
                    }
                }
            }
            __syncthreads();
            float4* red = reinterpret_cast<float4*>(smem_buf[q_cur_slot]);
            if (k_sp == 1) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    if (rr < s2_rows5) red[(s2_v_base5 + rr) * kD4 + lane] = acc5[rr];
                }
            } else {
                #pragma unroll
                for (int rr = 4; rr < 7; ++rr) {
                    if (rr < s2_rows5) red[(s2_v_base5 + rr) * kD4 + lane] = acc5[rr];
                }
            }
            __syncthreads();
            auto finish_row = [&](int rr) {
                const int vr = s2_v_base5 + rr;
                const float4 p = red[vr * kD4 + lane];
                const float4 sum = make_float4(
                    acc5[rr].x + p.x, acc5[rr].y + p.y,
                    acc5[rr].z + p.z, acc5[rr].w + p.w);
                reinterpret_cast<float4*>(smem_H + vr * kHStride)[lane] = sum;
                if (has_next_ch) {
                    std::uint32_t hi0, lo0, hi1, lo1;
                    split_f32x2_to_2bf16x2(sum.x, sum.y, hi0, lo0);
                    split_f32x2_to_2bf16x2(sum.z, sum.w, hi1, lo1);
                    reinterpret_cast<uint2*>(smem_H_hi + vr * kBfStride)[lane] = make_uint2(hi0, hi1);
                    reinterpret_cast<uint2*>(smem_H_lo + vr * kBfStride)[lane] = make_uint2(lo0, lo1);
                }
            };
            if (k_sp == 0) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) if (rr < s2_rows5) finish_row(rr);
            } else {
                #pragma unroll
                for (int rr = 4; rr < 7; ++rr) if (rr < s2_rows5) finish_row(rr);
            }
        } else {
            __syncthreads();
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = s2_v_base4 + rr;
                const float4 dh = dh_buf[rr];
                const float4 send = (k_hw == 0) ? acc4_1[rr] : acc4_0[rr];
                const float4 keep = (k_hw == 0) ? acc4_0[rr] : acc4_1[rr];
                const float4 sum = make_float4(
                    dh.x + keep.x + __shfl_xor_sync(0xffffffffu, send.x, 16),
                    dh.y + keep.y + __shfl_xor_sync(0xffffffffu, send.y, 16),
                    dh.z + keep.z + __shfl_xor_sync(0xffffffffu, send.z, 16),
                    dh.w + keep.w + __shfl_xor_sync(0xffffffffu, send.w, 16));
                reinterpret_cast<float4*>(smem_H + vr * kHStride)[lane] = sum;
                if (has_next_ch) {
                    std::uint32_t hi0, lo0, hi1, lo1;
                    split_f32x2_to_2bf16x2(sum.x, sum.y, hi0, lo0);
                    split_f32x2_to_2bf16x2(sum.z, sum.w, hi1, lo1);
                    reinterpret_cast<uint2*>(smem_H_hi + vr * kBfStride)[lane] = make_uint2(hi0, hi1);
                    reinterpret_cast<uint2*>(smem_H_lo + vr * kBfStride)[lane] = make_uint2(lo0, lo1);
                }
            }
        }

        if (has_next_ch) cp_async_wait_group<0>();
        __syncthreads();
        q_cur_slot = next_ch_q_slot;
    }

    // Trigger downstream out_rmsnorm_gate (or out_proj) BEFORE final_state writeback!
    gdn_pdl_trigger_launch();

    // Write smem_H[v_len][128] back to final_state ONCE via 256-bit STG.E.NA.ENL2.256 (forbids STG.E.EF, no L1 alloc!).
    if ((reinterpret_cast<std::uintptr_t>(dst_state) & 31u) == 0u) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r = hw_id + step * 16;
            if (r < v_len) {
                const float4 lo = reinterpret_cast<const float4*>(smem_H + r * kHStride)[hl * 2 + 0];
                const float4 hi = reinterpret_cast<const float4*>(smem_H + r * kHStride)[hl * 2 + 1];
                st_global_na_v8_f32(
                    dst_state + r * kD + hl * 8,
                    float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w});
            }
        }
    } else {
        float4* dst_f4 = reinterpret_cast<float4*>(dst_state);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp_id + step * 8;
            if (r < v_len) {
                dst_f4[r * kD4 + lane] =
                    reinterpret_cast<const float4*>(smem_H + r * kHStride)[lane];
            }
        }
    }
}

template <int Splits>
__global__ __launch_bounds__(256, 1) void gdn_cp_chunk_fixup_wide_kernel(
    const float* cp_G,
    const float* cp_dH,
    const float* cp_Q_eff,
    const float* cp_O_local,
    const float* initial_state,
    float* final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride) {
    gdn_cp_chunk_fixup_wide_impl<Splits, false>(
        cp_G, cp_dH, cp_Q_eff, cp_O_local, initial_state, final_state,
        cu_seqlens, chunk_offsets, cache_indices, has_initial_state,
        out_core, slot_stride,
        nullptr, nullptr, nullptr, nullptr, 0, kGdnNormEps);
}

template <int Splits>
__global__ __launch_bounds__(256, 1) void gdn_cp_chunk_fixup_wide_fused_norm_kernel(
    const float* cp_G,
    const float* cp_dH,
    const float* cp_Q_eff,
    const float* cp_O_local,
    const float* initial_state,
    float* final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    __nv_bfloat16* __restrict__ out_core_staging,
    std::int64_t slot_stride,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    std::int64_t z_row_stride,
    float eps) {
    gdn_cp_chunk_fixup_wide_impl<Splits, true>(
        cp_G, cp_dH, cp_Q_eff, cp_O_local, initial_state, final_state,
        cu_seqlens, chunk_offsets, cache_indices, has_initial_state,
        out_core_staging, slot_stride,
        z, norm_weight, done_count, out_gated, z_row_stride, eps);
}

// ============================================================================
// 5. gdn_out_rmsnorm_gate_kernel
//    原生 SM120 256 位向量化读写 RMSNorm + sigmoid(z)：
//    每 8 个线程（四分之一线程束）处理 128 个 BF16（256B）头行 -> 每线程 16 BF16 = 32B，
//    全局访存指令减半，线程束洗牌次数从 4 降为 3。
//    支持 blockDim = 64（小批量每线程块 8 行）与 128（预填充每线程块 16 行）。
// ============================================================================
__device__ __forceinline__ void gdn_out_rmsnorm_gate_body(
    const __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    std::int64_t z_row_stride,
    float eps) {
    const int rows_per_block = blockDim.x >> 3; // 8 threads per 128-BF16 head row
    const int row_global = blockIdx.x * rows_per_block + (threadIdx.x >> 3);
    const int total_rows = num_tokens * kGdnNumVHeads;
    if (row_global >= total_rows) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const int lane8 = threadIdx.x & 7;
    const int tok = row_global / kGdnNumVHeads;
    const int h = row_global % kGdnNumVHeads;
    const int d_base = lane8 * 16;

    const __nv_bfloat16* c_ptr =
        core + static_cast<std::int64_t>(row_global) * kGdnHeadDim + d_base;
    const __nv_bfloat16* z_ptr =
        z + static_cast<std::int64_t>(tok) * z_row_stride + h * kGdnHeadDim + d_base;
    const __nv_bfloat16* w_ptr = norm_weight + d_base;
    __nv_bfloat16* o_ptr =
        out + static_cast<std::int64_t>(row_global) * kGdnHeadDim + d_base;

    const bool aligned32 =
        ((reinterpret_cast<std::uintptr_t>(core) & 31u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z) & 31u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(norm_weight) & 31u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 31u) == 0u) &&
        ((z_row_stride & 15) == 0);

    if (aligned32) {
        // SM120 核函数提前启动重叠：等待 fixup_wide 完成 final_state 写回期间预取不可变 norm_weight，
        // 读取可变 core/z 前严格等待前序核函数信号。
        const uint8_v wu = ld_global_nc_v8_b32(w_ptr); // immutable weight -> cached
        gdn_pdl_wait_primary();
        // Keep cu/zu/wu packed as BF16x2 (24 regs vs 48 floats -> ~40 regs/thread -> 100% occupancy!).
        const uint8_v cu = ld_global_ef_v8_b32_v(c_ptr);
        const uint8_v zu = ld_global_ef_v8_b32_v(z_ptr);
        const std::uint32_t c_raw[8] = {cu.x0, cu.x1, cu.x2, cu.x3, cu.x4, cu.x5, cu.x6, cu.x7};
        const std::uint32_t z_raw[8] = {zu.x0, zu.x1, zu.x2, zu.x3, zu.x4, zu.x5, zu.x6, zu.x7};
        const std::uint32_t w_raw[8] = {wu.x0, wu.x1, wu.x2, wu.x3, wu.x4, wu.x5, wu.x6, wu.x7};
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 cf = bf16x2_to_f2_fast(c_raw[i]);
            sq = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sq));
        }
        const unsigned mask8 = 0xffu << (threadIdx.x & 24);
        sq += __shfl_xor_sync(mask8, sq, 4);
        sq += __shfl_xor_sync(mask8, sq, 2);
        sq += __shfl_xor_sync(mask8, sq, 1);
        const float inv = fast_rsqrt_f32(sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

        std::uint32_t o_raw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 cf = bf16x2_to_f2_fast(c_raw[i]);
            const float2 zf = bf16x2_to_f2_fast(z_raw[i]);
            const float2 wf = bf16x2_to_f2_fast(w_raw[i]);
            o_raw[i] = pack_f32x2_to_bf16x2(
                cf.x * inv * wf.x * fast_sigmoid_tanh_f32(zf.x),
                cf.y * inv * wf.y * fast_sigmoid_tanh_f32(zf.y));
        }
        st_global_v8_b32(
            o_ptr,
            uint8_v{o_raw[0], o_raw[1], o_raw[2], o_raw[3], o_raw[4], o_raw[5], o_raw[6], o_raw[7]});
        gdn_pdl_trigger_launch();
        return;
    }

    gdn_pdl_wait_primary();
    float c[16], zv[16], w[16];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        c[i] = __bfloat162float(ld_global_en_bf16_v(&c_ptr[i]));
        zv[i] = __bfloat162float(ld_global_en_bf16_v(&z_ptr[i]));
        w[i] = __bfloat162float(w_ptr[i]);
        sq = fmaf(c[i], c[i], sq);
    }
    const unsigned mask8 = 0xffu << (threadIdx.x & 24);
    sq += __shfl_xor_sync(mask8, sq, 4);
    sq += __shfl_xor_sync(mask8, sq, 2);
    sq += __shfl_xor_sync(mask8, sq, 1);
    const float inv = fast_rsqrt_f32(sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_ptr[i] = __float2bfloat16_rn(c[i] * inv * w[i] * fast_sigmoid_tanh_f32(zv[i]));
    }
    gdn_pdl_trigger_launch();
}

__global__ __launch_bounds__(128) void gdn_out_rmsnorm_gate_kernel(
    const __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    std::int64_t z_row_stride,
    float eps) {
    gdn_out_rmsnorm_gate_body(core, z, norm_weight, out, num_tokens, z_row_stride, eps);
}

__global__ __launch_bounds__(128) void gdn_out_rmsnorm_gate_varlen_kernel(
    const __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    const std::int32_t* __restrict__ cu_seqlens,
    int num_seqs,
    std::int64_t z_row_stride,
    float eps) {
    const int num_tokens = ld_global_en_s32(&cu_seqlens[num_seqs]);
    gdn_out_rmsnorm_gate_body(core, z, norm_weight, out, num_tokens, z_row_stride, eps);
}

// ============================================================================
// Host launch wrappers (zero allocations, zero host sync, CUDA-Graph safe)
// ============================================================================

void launch_gdn_conv1d_decode(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv,
    int batch_size,
    cudaStream_t stream,
    std::int64_t qkv_stride) {
    if (batch_size <= 0) return;
    // 2 channels/thread (BF16x2 HMUL2 + F2FP) -> 4096 threads/batch.
    // B=1..2: 64 threads -> 64/128 CTAs (2x SM utilization on 188 SMs while leaving headroom for early launch overlap!).
    // B=3..4: 128 threads -> 96/128 CTAs; B>=5 (incl. B=32/64): 256 threads -> 80..1024 CTAs.
    const int threads = (batch_size <= 2) ? 64 : ((batch_size <= 4) ? 128 : 256);
    constexpr int kVecThreads = kGdnConvDim / 2; // 4096
    const dim3 grid((kVecThreads + threads - 1) / threads, batch_size);
    gdn_conv1d_decode_kernel<<<grid, dim3(threads), 0, stream>>>(
        qkv, conv_weight, conv_state.data, state_indices, out_conv_qkv,
        batch_size, qkv_stride,
        conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride);
    Q4_CHECK(cudaGetLastError());
}

void launch_gdn_conv1d_verify_multistep_pdl(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t qkv_stride,
    std::int64_t out_stride,
    bool pdl_wait,
    __nv_bfloat16* out_ba_packed) {
    if (batch_size <= 0 || steps <= 0) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_conv1d_verify_multistep: steps > kGdnMaxVerifySteps");
    }
    if (out_ba_packed != nullptr && qkv_stride < kGdnQkvzDim + kGdnBaDim) {
        throw std::invalid_argument(
            "launch_gdn_conv1d_verify_multistep_pdl: out_ba_packed requires qkv_stride >= 12352");
    }
    const int threads = (batch_size <= 2) ? 64 : ((batch_size <= 4) ? 128 : 256);
    constexpr int kVecThreads = kGdnConvDim / 2; // 4096
    const dim3 grid((kVecThreads + threads - 1) / threads, batch_size);
    const std::int32_t* null_cu_seqlens = nullptr;
    if (pdl_wait) {
        launch_gdn_pdl_kernel(
            gdn_conv1d_verify_multistep_kernel, grid, dim3(threads), 0, stream,
            qkv, conv_weight, conv_state.data, state_indices, out_conv_qkv,
            steps, batch_size, snap_base_slot, snap_batch_stride,
            qkv_stride, out_stride,
            conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
            null_cu_seqlens, out_ba_packed);
    } else {
        gdn_conv1d_verify_multistep_kernel<<<grid, dim3(threads), 0, stream>>>(
            qkv, conv_weight, conv_state.data, state_indices, out_conv_qkv,
            steps, batch_size, snap_base_slot, snap_batch_stride,
            qkv_stride, out_stride,
            conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
            null_cu_seqlens, out_ba_packed);
        Q4_CHECK(cudaGetLastError());
    }
}

void launch_gdn_conv1d_verify_ragged_pdl(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    const std::int32_t* cu_seqlens_q,
    __nv_bfloat16* out_conv_qkv,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t qkv_stride,
    std::int64_t out_stride,
    bool pdl_wait) {
    if (batch_size <= 0 || cu_seqlens_q == nullptr) return;
    const int threads = (batch_size <= 2) ? 64 : ((batch_size <= 4) ? 128 : 256);
    constexpr int kVecThreads = kGdnConvDim / 2; // 4096
    const dim3 grid((kVecThreads + threads - 1) / threads, batch_size);
    if (pdl_wait) {
        launch_gdn_pdl_kernel(
            gdn_conv1d_verify_multistep_kernel, grid, dim3(threads), 0, stream,
            qkv, conv_weight, conv_state.data, state_indices, out_conv_qkv,
            /*steps=*/0, batch_size, snap_base_slot, snap_batch_stride,
            qkv_stride, out_stride,
            conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
            cu_seqlens_q, /*out_ba_packed=*/nullptr);
    } else {
        gdn_conv1d_verify_multistep_kernel<<<grid, dim3(threads), 0, stream>>>(
            qkv, conv_weight, conv_state.data, state_indices, out_conv_qkv,
            /*steps=*/0, batch_size, snap_base_slot, snap_batch_stride,
            qkv_stride, out_stride,
            conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
            cu_seqlens_q, /*out_ba_packed=*/nullptr);
        Q4_CHECK(cudaGetLastError());
    }
}

void launch_gdn_conv1d_verify_multistep(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t qkv_stride,
    std::int64_t out_stride) {
    launch_gdn_conv1d_verify_multistep_pdl(
        qkv, conv_weight, conv_state, state_indices, out_conv_qkv,
        steps, batch_size, stream, snap_base_slot, snap_batch_stride,
        qkv_stride, out_stride, /*pdl_wait=*/false);
}

void launch_gdn_conv1d_prefill_hint(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    GdnConvStateDesc conv_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_tokens_hint,
    const GdnPrefillWorkspace& ws,
    cudaStream_t stream,
    std::int64_t qkv_stride,
    std::int64_t ba_stride) {
    if (num_seqs <= 0) return;
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(qkv) & 15u) == 0u) &&
        ((qkv_stride & 7) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(ws.q) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.k) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.v) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_weight) & 15u) == 0u);
    if (aligned16) {
        const int stripes = gdn_conv1d_prefill_stripes(num_seqs, total_tokens_hint);
        gdn_conv1d_prefill_sweep_kernel<<<dim3(8, stripes, num_seqs), dim3(128), 0, stream>>>(
            qkv, ba, conv_weight, a_log, dt_bias,
            conv_state.data, cu_seqlens, cache_indices, has_initial_state,
            ws.q, ws.k, ws.v, ws.g, ws.beta,
            qkv_stride, ba_stride,
            conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride);
    } else {
        constexpr int kTokenStripes = 16;
        gdn_conv1d_prefill_kernel<<<dim3(33, kTokenStripes, num_seqs), dim3(kGdnHeadDim), 0, stream>>>(
            qkv, ba, conv_weight, a_log, dt_bias,
            conv_state.data, cu_seqlens, cache_indices, has_initial_state,
            ws.q, ws.k, ws.v, ws.g, ws.beta,
            qkv_stride, ba_stride,
            conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride);
    }
    Q4_CHECK(cudaGetLastError());
    launch_gdn_pdl_kernel(
        gdn_conv1d_prefill_writeback_state_kernel, dim3(32, num_seqs), dim3(128), 0, stream,
        qkv, conv_state.data, cu_seqlens, cache_indices, has_initial_state,
        qkv_stride, conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride);
}

void launch_gdn_conv1d_prefill(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnConvStateDesc conv_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    const GdnPrefillWorkspace& ws,
    cudaStream_t stream,
    std::int64_t qkv_stride,
    std::int64_t ba_stride) {
    launch_gdn_conv1d_prefill_hint(
        qkv, ba, weights.conv_weight, weights.a_log, weights.dt_bias,
        conv_state, cu_seqlens, cache_indices, has_initial_state,
        num_seqs, /*total_tokens_hint=*/0, ws, stream, qkv_stride, ba_stride);
}

namespace {

__device__ __forceinline__ void st_global_na_efl2_v8_f32_nomem(float* ptr, float8_v v) {
    asm volatile(
        "st.global.L1::no_allocate.L2::evict_first.v8.f32 "
        "[%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(ptr),
           "f"(v.a0), "f"(v.a1), "f"(v.a2), "f"(v.a3),
           "f"(v.a4), "f"(v.a5), "f"(v.a6), "f"(v.a7));
}

__device__ __forceinline__ void st_global_na_u32(void* ptr, std::uint32_t v) {
    asm volatile("st.global.L1::no_allocate.u32 [%0], %1;\n" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ void gdn_conv1d_store_2ch(
    __nv_bfloat16* __restrict__ conv_state,
    std::int64_t conv_slot_off,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    int conv_mode,
    int c0,
    std::uint32_t u0,
    std::uint32_t u1,
    std::uint32_t u2) {
    if (conv_mode == 1) {
        __nv_bfloat16* p = conv_state + conv_slot_off + static_cast<std::int64_t>(c0) * kGdnConvHist;
        st_global_u32(p + 0, u0);
        st_global_u32(p + 2, u1);
        st_global_u32(p + 4, u2);
        return;
    }
    if (conv_mode == 2) {
        __nv_bfloat16* p = conv_state + conv_slot_off + c0;
        st_global_u32(p + 0 * tap_stride, u0);
        st_global_u32(p + 1 * tap_stride, u1);
        st_global_u32(p + 2 * tap_stride, u2);
        return;
    }
    auto lo16 = [](std::uint32_t u) -> __nv_bfloat16 {
        return __ushort_as_bfloat16(static_cast<std::uint16_t>(u & 0xffffu));
    };
    auto hi16 = [](std::uint32_t u) -> __nv_bfloat16 {
        return __ushort_as_bfloat16(static_cast<std::uint16_t>(u >> 16));
    };
    const std::int64_t sb0 = conv_slot_off + static_cast<std::int64_t>(c0 + 0) * ch_stride;
    const std::int64_t sb1 = conv_slot_off + static_cast<std::int64_t>(c0 + 1) * ch_stride;
    conv_state[sb0 + 0 * tap_stride] = lo16(u0);
    conv_state[sb0 + 1 * tap_stride] = hi16(u0);
    conv_state[sb0 + 2 * tap_stride] = lo16(u1);
    conv_state[sb1 + 0 * tap_stride] = hi16(u1);
    conv_state[sb1 + 1 * tap_stride] = lo16(u2);
    conv_state[sb1 + 2 * tap_stride] = hi16(u2);
}

// ============================================================================
// Single-Kernel SM120 Cluster-DSMEM Fused Multi-Step Verify (7-Warp 2-ch Conv1d
// + 2-Row Simultaneous FP32 SSM Recurrence + Cluster-DSMEM RMSNorm + BA-copy)
// ============================================================================
template <bool UseSlotMap, int VSplits, bool kHasIntermediateSnaps, bool kEvictL2>
__global__ __cluster_dims__(2 * VSplits, 1, 1)
__launch_bounds__(256, (kHasIntermediateSnaps ? 3 : 4))
void gdn_verify_fused_conv_ssm_norm_v2_cluster_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ conv_state_indices,
    const std::int32_t* __restrict__ ssm_state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    __nv_bfloat16* __restrict__ out_conv_qkv,
    __nv_bfloat16* __restrict__ out_ba_copy,
    __nv_bfloat16* __restrict__ out_gated,
    int steps,
    int batch_size,
    int conv_snap_base_slot,
    int conv_snap_batch_stride,
    int ssm_snap_base_slot,
    int ssm_snap_batch_stride,
    std::int64_t qkvz_stride,
    std::int64_t out_conv_stride,
    std::int64_t ba_stride,
    std::int64_t conv_slot_stride,
    std::int64_t conv_ch_stride,
    std::int64_t conv_tap_stride,
    std::int64_t ssm_slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    int snapshot_mode) {
    static_assert(VSplits == 1 || VSplits == 2 || VSplits == 4,
                  "VSplits must be 1, 2, or 4 (Cluster-2, Cluster-4, Cluster-8)");
    constexpr int kClusterSize = 2 * VSplits;
    constexpr int kRowsPerBlock = kGdnHeadDim / VSplits;
    constexpr int kHalfWarps = 16;
    constexpr int kRowsPerHW = kRowsPerBlock / kHalfWarps; // 8, 4, 2
    constexpr int kChunks16 = kRowsPerBlock / 16;          // 8, 4, 2
    constexpr int kVec4PerBlock = kRowsPerBlock / 4;       // 32, 16, 8
    constexpr int kVec2PerBlock = kRowsPerBlock / 2;       // 64, 32, 16

    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch_size || steps <= 0 || steps > kGdnMaxVerifySteps) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }

    const std::int32_t conv_slot = ld_global_en_s32(&conv_state_indices[b]);
    const std::int32_t logical_ssm =
        (ssm_state_indices != nullptr) ? ld_global_en_s32(&ssm_state_indices[b]) : conv_slot;
    if (conv_slot < 0 || logical_ssm < 0) {
        gdn_pdl_wait_primary();
        gdn_pdl_trigger_launch();
        return;
    }
    std::int32_t slot = logical_ssm;
    if constexpr (UseSlotMap) {
        if (ssm_slot_map != nullptr) {
            slot = ld_global_en_s32(&ssm_slot_map[logical_ssm]);
            if (slot < 0) {
                gdn_pdl_wait_primary();
                gdn_pdl_trigger_launch();
                return;
            }
        }
    }

    cg::cluster_group cluster = cg::this_cluster();
    const int h_qk = static_cast<int>(blockIdx.x) / kClusterSize;
    const int rank = static_cast<int>(blockIdx.x) % kClusterSize;
    const int hv_loc = rank / VSplits;
    const int v_split = rank % VSplits;
    const int h_v = h_qk * kGdnGroupRatio + hv_loc;
    const int head_global = b * kGdnNumVHeads + h_v;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int hw_id = tid >> 4;
    const int hl = tid & 15;
    const int k_base = hl * 8;
    const int v_base = v_split * kRowsPerBlock;
    const int v0 = v_base + hw_id * kRowsPerHW;

    const std::int64_t head_step_stride = static_cast<std::int64_t>(batch_size) * kGdnNumVHeads;
    const std::int64_t conv_slot_off = static_cast<std::int64_t>(conv_slot) * conv_slot_stride;
    const std::int64_t head_mat_off = static_cast<std::int64_t>(h_v) * kGdnHeadDim * kGdnHeadDim;
    const std::int64_t head_base_off =
        static_cast<std::int64_t>(slot) * ssm_slot_stride + head_mat_off + k_base;
    const bool state_aligned32 =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 31u) == 0u) &&
        ((ssm_slot_stride & 7) == 0);

    auto load_row = [&](int v_row) -> float8_v {
        const float* p = ssm_state + head_base_off + static_cast<std::int64_t>(v_row) * kGdnHeadDim;
        if (state_aligned32) return ld_global_ef_v8_f32_v(p);
        const float4 lo = ld_global_cs_f4(reinterpret_cast<const float4*>(p));
        const float4 hi = ld_global_cs_f4(reinterpret_cast<const float4*>(p + 4));
        return float8_v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    };

    auto store_row = [&](float* p, float8_v s) {
        if (state_aligned32) {
            if constexpr (kEvictL2) {
                st_global_na_efl2_v8_f32_nomem(p, s);
            } else {
                st_global_na_v8_f32(p, s);
            }
        } else {
            st_global_na_f4(reinterpret_cast<float4*>(p), make_float4(s.a0, s.a1, s.a2, s.a3));
            st_global_na_f4(reinterpret_cast<float4*>(p + 4), make_float4(s.a4, s.a5, s.a6, s.a7));
        }
    };

    __shared__ __align__(16) float smem_q[kGdnMaxVerifySteps][kGdnHeadDim];
    __shared__ __align__(16) float smem_k[kGdnMaxVerifySteps][kGdnHeadDim];
    __shared__ __align__(16) __nv_bfloat16 smem_v[kGdnMaxVerifySteps][kRowsPerBlock];
    __shared__ __align__(16) float smem_core[kGdnMaxVerifySteps][kRowsPerBlock];
    __shared__ __align__(16) float smem_psq[kGdnMaxVerifySteps][kChunks16];
    __shared__ __align__(8) uint2 smem_nw[kVec4PerBlock];
    __shared__ std::uint32_t smem_qk_cs[2][64][3];
    __shared__ std::uint32_t smem_v_cs[kVec2PerBlock][3];
    __shared__ float smem_decay[kGdnMaxVerifySteps];
    __shared__ float smem_beta[kGdnMaxVerifySteps];
    __shared__ std::int32_t smem_snap[kGdnMaxVerifySteps];
    __shared__ std::int32_t smem_final_slot;
    __shared__ float smem_a_log;
    __shared__ float smem_dt_bias;

    const bool nw_aligned8 = (reinterpret_cast<std::uintptr_t>(norm_weight) & 7u) == 0u;
    if (tid < kVec4PerBlock && nw_aligned8) {
        smem_nw[tid] = ld_global_nc_u2_v(&norm_weight[v_base + tid * 4]);
    }
    const bool out_of_place =
        (steps >= 2) &&
        (ssm_snap_base_slot >= 0) &&
        (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kZeroOutOfPlace) ||
         snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kMidpointOutOfPlace));
    if (tid == 0) {
        smem_a_log = __bfloat162float(ld_global_nc_bf16_v(&a_log[h_v]));
        smem_dt_bias = __bfloat162float(ld_global_nc_bf16_v(&dt_bias[h_v]));
        std::int32_t phys_final = slot;
        if (out_of_place) {
            const std::int32_t logical_final = ssm_snap_base_slot + b * ssm_snap_batch_stride + 0;
            if (logical_final >= 0) {
                if constexpr (UseSlotMap) {
                    phys_final = (ssm_slot_map != nullptr)
                        ? ld_global_en_s32(&ssm_slot_map[logical_final])
                        : logical_final;
                } else {
                    phys_final = logical_final;
                }
            } else {
                phys_final = -1;
            }
        }
        smem_final_slot = phys_final;
    }
    if constexpr (kHasIntermediateSnaps) {
        const int midpoint_step =
            (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kMidpointOutOfPlace))
                ? gdn_verify_midpoint_step(steps)
                : -1;
        if (warp_id == 3 && lane_id < steps) {
            const int t = lane_id;
            std::int32_t phys_snap = -1;
            if (ssm_snap_base_slot >= 0 && t < steps - 1) {
                std::int32_t logical_snap = -1;
                if (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kAllStepsInPlace)) {
                    logical_snap = ssm_snap_base_slot + b * ssm_snap_batch_stride + t;
                } else if (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kStride2InPlace)) {
                    if ((t & 1) == 0) logical_snap = ssm_snap_base_slot + b * ssm_snap_batch_stride + t;
                } else if (snapshot_mode == static_cast<int>(GdnVerifySnapshotMode::kMidpointOutOfPlace)) {
                    if (midpoint_step >= 0 && t == midpoint_step) {
                        logical_snap = ssm_snap_base_slot + b * ssm_snap_batch_stride + 1;
                    }
                }
                if (logical_snap >= 0) {
                    if constexpr (UseSlotMap) {
                        phys_snap = (ssm_slot_map != nullptr)
                            ? ld_global_en_s32(&ssm_slot_map[logical_snap])
                            : logical_snap;
                    } else {
                        phys_snap = logical_snap;
                    }
                }
            }
            smem_snap[t] = phys_snap;
        }
    }

    // Early-launch overlap: issue BOTH initial SSM rows before waiting for preceding kernel!
    float8_v s0 = load_row(v0 + 0);
    float8_v s1 = load_row(v0 + 1);

    gdn_pdl_wait_primary();
    __syncthreads();

    const bool qkv_aligned4 =
        ((reinterpret_cast<std::uintptr_t>(qkvz) & 3u) == 0u) && ((qkvz_stride & 1) == 0);
    const bool out_conv_aligned4 =
        (out_conv_qkv == nullptr) ||
        (((reinterpret_cast<std::uintptr_t>(out_conv_qkv) & 3u) == 0u) && ((out_conv_stride & 1) == 0));
    const bool cw_aligned16 = ((reinterpret_cast<std::uintptr_t>(conv_weight) & 15u) == 0u);
    const bool cs_aligned4 =
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 3u) == 0u) && ((conv_slot_stride & 1) == 0);
    const int conv_mode =
        (qkv_aligned4 && out_conv_aligned4 && cw_aligned16 && cs_aligned4)
            ? ((conv_ch_stride == kGdnConvHist && conv_tap_stride == 1)
                   ? 1
                   : ((conv_ch_stride == 1 && ((conv_tap_stride & 1) == 0)) ? 2 : 0))
            : 0;

    const std::int64_t qkv_step_stride = static_cast<std::int64_t>(batch_size) * qkvz_stride;
    const std::int64_t out_conv_step_stride = static_cast<std::int64_t>(batch_size) * out_conv_stride;

    auto run_conv_2ch_steps = [&](int c0, int kind, int pair_idx, bool write_global) {
        const __nv_bfloat16* qkv_ptr = qkvz + static_cast<std::int64_t>(b) * qkvz_stride + c0;
        __nv_bfloat16* out_ptr =
            (out_conv_qkv != nullptr) ? (out_conv_qkv + static_cast<std::int64_t>(b) * out_conv_stride + c0) : nullptr;
        const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::int64_t>(c0) * kGdnConvKernel;

        if (conv_mode == 1) {
            const std::int64_t c_off = static_cast<std::int64_t>(c0) * kGdnConvHist;
            const __nv_bfloat16* cs_ptr = conv_state + conv_slot_off + c_off;
            std::uint32_t u0 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 0));
            std::uint32_t u1 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 2));
            std::uint32_t u2 = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 4));
            const uint4 wv = ld_global_nc_u4(w_ptr);
            std::uint32_t xp = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(qkv_ptr));

            #pragma unroll 1
            for (int t = 0; t < steps; ++t) {
                std::uint32_t xp_next = 0u;
                if (t + 1 < steps) {
                    xp_next = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(qkv_ptr + qkv_step_stride));
                }

                const std::uint32_t sn0 = __byte_perm(u0, u1, 0x5432u);
                const std::uint32_t sn1 = __byte_perm(xp, u2, 0x5410u);
                const std::uint32_t h2x_o = __byte_perm(u2, xp, 0x7632u);
                const std::uint32_t h2x_e = __byte_perm(u1, xp, 0x5410u);
                const std::uint32_t h01_o = __byte_perm(u1, u2, 0x5432u);

                const float2 pe01 = bf16x2_to_f2_fast(bf16x2_mul_u32(u0, wv.x));
                const float2 pe23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_e, wv.y));
                const float acc_e = ((pe01.x + pe01.y) + pe23.x) + pe23.y;

                const float2 po01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_o, wv.z));
                const float2 po23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_o, wv.w));
                const float acc_o = ((po01.x + po01.y) + po23.x) + po23.y;

                const std::uint32_t y01 = pack_f32x2_to_bf16x2(
                    exact_inline_silu_f32(acc_e), exact_inline_silu_f32(acc_o));

                if (write_global && out_ptr != nullptr) {
                    st_global_na_u32(out_ptr, y01);
                }
                if (kind == 2) {
                    reinterpret_cast<std::uint32_t*>(smem_v[t])[pair_idx] = y01;
                } else {
                    const float2 f01 = bf16x2_to_f2_fast(y01);
                    float* dst = (kind == 0) ? smem_q[t] : smem_k[t];
                    reinterpret_cast<float2*>(dst)[pair_idx] = f01;
                }

                u0 = sn0; u1 = sn1; u2 = h2x_o;
                if (write_global && conv_snap_base_slot >= 0 && t < steps - 1) {
                    const std::int32_t snap_slot = conv_snap_base_slot + b * conv_snap_batch_stride + t;
                    if (snap_slot >= 0) {
                        __nv_bfloat16* sp =
                            conv_state + static_cast<std::int64_t>(snap_slot) * conv_slot_stride + c_off;
                        st_global_na_u32(sp + 0, u0);
                        st_global_na_u32(sp + 2, u1);
                        st_global_na_u32(sp + 4, u2);
                    }
                }
                qkv_ptr += qkv_step_stride;
                if (out_ptr != nullptr) out_ptr += out_conv_step_stride;
                xp = xp_next;
            }
            if (write_global) {
                if (kind == 2) {
                    smem_v_cs[pair_idx][0] = u0;
                    smem_v_cs[pair_idx][1] = u1;
                    smem_v_cs[pair_idx][2] = u2;
                } else {
                    smem_qk_cs[kind][pair_idx][0] = u0;
                    smem_qk_cs[kind][pair_idx][1] = u1;
                    smem_qk_cs[kind][pair_idx][2] = u2;
                }
            }
        } else if (conv_mode == 2) {
            const __nv_bfloat16* cs_ptr = conv_state + conv_slot_off + c0;
            std::uint32_t h0u = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 0 * conv_tap_stride));
            std::uint32_t h1u = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 1 * conv_tap_stride));
            std::uint32_t h2u = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(cs_ptr + 2 * conv_tap_stride));
            const uint4 wv = ld_global_nc_u4(w_ptr);
            std::uint32_t xp = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(qkv_ptr));

            #pragma unroll 1
            for (int t = 0; t < steps; ++t) {
                std::uint32_t xp_next = 0u;
                if (t + 1 < steps) {
                    xp_next = ld_global_en_u32_v(reinterpret_cast<const std::uint32_t*>(qkv_ptr + qkv_step_stride));
                }

                const std::uint32_t h01_e = __byte_perm(h0u, h1u, 0x5410u);
                const std::uint32_t h2x_e = __byte_perm(h2u, xp, 0x5410u);
                const std::uint32_t h01_o = __byte_perm(h0u, h1u, 0x7632u);
                const std::uint32_t h2x_o = __byte_perm(h2u, xp, 0x7632u);

                const float2 pe01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_e, wv.x));
                const float2 pe23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_e, wv.y));
                const float acc_e = ((pe01.x + pe01.y) + pe23.x) + pe23.y;

                const float2 po01 = bf16x2_to_f2_fast(bf16x2_mul_u32(h01_o, wv.z));
                const float2 po23 = bf16x2_to_f2_fast(bf16x2_mul_u32(h2x_o, wv.w));
                const float acc_o = ((po01.x + po01.y) + po23.x) + po23.y;

                const std::uint32_t y01 = pack_f32x2_to_bf16x2(
                    exact_inline_silu_f32(acc_e), exact_inline_silu_f32(acc_o));

                if (write_global && out_ptr != nullptr) {
                    st_global_na_u32(out_ptr, y01);
                }
                if (kind == 2) {
                    reinterpret_cast<std::uint32_t*>(smem_v[t])[pair_idx] = y01;
                } else {
                    const float2 f01 = bf16x2_to_f2_fast(y01);
                    float* dst = (kind == 0) ? smem_q[t] : smem_k[t];
                    reinterpret_cast<float2*>(dst)[pair_idx] = f01;
                }

                h0u = h1u; h1u = h2u; h2u = xp;
                if (write_global && conv_snap_base_slot >= 0 && t < steps - 1) {
                    const std::int32_t snap_slot = conv_snap_base_slot + b * conv_snap_batch_stride + t;
                    if (snap_slot >= 0) {
                        __nv_bfloat16* sp =
                            conv_state + static_cast<std::int64_t>(snap_slot) * conv_slot_stride + c0;
                        st_global_na_u32(sp + 0 * conv_tap_stride, h0u);
                        st_global_na_u32(sp + 1 * conv_tap_stride, h1u);
                        st_global_na_u32(sp + 2 * conv_tap_stride, h2u);
                    }
                }
                qkv_ptr += qkv_step_stride;
                if (out_ptr != nullptr) out_ptr += out_conv_step_stride;
                xp = xp_next;
            }
            if (write_global) {
                if (kind == 2) {
                    smem_v_cs[pair_idx][0] = h0u;
                    smem_v_cs[pair_idx][1] = h1u;
                    smem_v_cs[pair_idx][2] = h2u;
                } else {
                    smem_qk_cs[kind][pair_idx][0] = h0u;
                    smem_qk_cs[kind][pair_idx][1] = h1u;
                    smem_qk_cs[kind][pair_idx][2] = h2u;
                }
            }
        } else {
            __nv_bfloat16 th0[2], th1[2], th2[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const std::int64_t sb = conv_slot_off + static_cast<std::int64_t>(c0 + i) * conv_ch_stride;
                th0[i] = ld_global_ca_bf16_nv(&conv_state[sb + 0 * conv_tap_stride]);
                th1[i] = ld_global_ca_bf16_nv(&conv_state[sb + 1 * conv_tap_stride]);
                th2[i] = ld_global_ca_bf16_nv(&conv_state[sb + 2 * conv_tap_stride]);
            }
            #pragma unroll 1
            for (int t = 0; t < steps; ++t) {
                __nv_bfloat16 y_bf[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const std::int64_t wb = static_cast<std::int64_t>(c0 + i) * kGdnConvKernel;
                    const __nv_bfloat16 w0 = ld_global_nc_bf16_v(&conv_weight[wb + 0]);
                    const __nv_bfloat16 w1 = ld_global_nc_bf16_v(&conv_weight[wb + 1]);
                    const __nv_bfloat16 w2 = ld_global_nc_bf16_v(&conv_weight[wb + 2]);
                    const __nv_bfloat16 w3 = ld_global_nc_bf16_v(&conv_weight[wb + 3]);
                    const __nv_bfloat16 x = ld_global_ca_bf16_nv(qkv_ptr + i);
                    const float p0 = __bfloat162float(__hmul(th0[i], w0));
                    const float p1 = __bfloat162float(__hmul(th1[i], w1));
                    const float p2 = __bfloat162float(__hmul(th2[i], w2));
                    const float p3 = __bfloat162float(__hmul(x, w3));
                    const float acc = ((p0 + p1) + p2) + p3;
                    y_bf[i] = __float2bfloat16_rn(exact_inline_silu_f32(acc));
                    if (write_global && out_ptr != nullptr) out_ptr[i] = y_bf[i];
                    th0[i] = th1[i]; th1[i] = th2[i]; th2[i] = x;
                    if (write_global && conv_snap_base_slot >= 0 && t < steps - 1) {
                        const std::int32_t snap_slot = conv_snap_base_slot + b * conv_snap_batch_stride + t;
                        if (snap_slot >= 0) {
                            const std::int64_t ssb =
                                static_cast<std::int64_t>(snap_slot) * conv_slot_stride +
                                static_cast<std::int64_t>(c0 + i) * conv_ch_stride;
                            conv_state[ssb + 0 * conv_tap_stride] = th0[i];
                            conv_state[ssb + 1 * conv_tap_stride] = th1[i];
                            conv_state[ssb + 2 * conv_tap_stride] = th2[i];
                        }
                    }
                }
                if (kind == 2) {
                    smem_v[t][pair_idx * 2 + 0] = y_bf[0];
                    smem_v[t][pair_idx * 2 + 1] = y_bf[1];
                } else {
                    float* dst = (kind == 0) ? smem_q[t] : smem_k[t];
                    dst[pair_idx * 2 + 0] = __bfloat162float(y_bf[0]);
                    dst[pair_idx * 2 + 1] = __bfloat162float(y_bf[1]);
                }
                qkv_ptr += qkv_step_stride;
                if (out_ptr != nullptr) out_ptr += out_conv_step_stride;
            }
            if (write_global) {
                const std::uint32_t p0 = pack_bf16x2(th0[0], th1[0]);
                const std::uint32_t p1 = pack_bf16x2(th2[0], th0[1]);
                const std::uint32_t p2 = pack_bf16x2(th1[1], th2[1]);
                if (kind == 2) {
                    smem_v_cs[pair_idx][0] = p0;
                    smem_v_cs[pair_idx][1] = p1;
                    smem_v_cs[pair_idx][2] = p2;
                } else {
                    smem_qk_cs[kind][pair_idx][0] = p0;
                    smem_qk_cs[kind][pair_idx][1] = p1;
                    smem_qk_cs[kind][pair_idx][2] = p2;
                }
            }
        }
    };

    if (warp_id == 0 || warp_id == 4) {
        const int pair_idx = ((warp_id == 4) ? 32 : 0) + lane_id;
        run_conv_2ch_steps(h_qk * kGdnHeadDim + pair_idx * 2, 0, pair_idx, (rank == 0));
    } else if (warp_id == 1 || warp_id == 5) {
        const int pair_idx = ((warp_id == 5) ? 32 : 0) + lane_id;
        run_conv_2ch_steps(kGdnQDim + h_qk * kGdnHeadDim + pair_idx * 2, 1, pair_idx, (rank == 0));
    } else if (warp_id == 2 || warp_id == 6) {
        const int pair_idx = ((warp_id == 6) ? 32 : 0) + lane_id;
        if (pair_idx < kVec2PerBlock) {
            run_conv_2ch_steps(kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v_base + pair_idx * 2, 2, pair_idx, true);
        }
    } else if (warp_id == 3 && lane_id < steps) {
        const int t = lane_id;
        const std::int64_t tok = static_cast<std::int64_t>(t) * batch_size + b;
        const std::int64_t ba_base = tok * ba_stride;
        const __nv_bfloat16 b_bf = ld_global_en_bf16_v(&ba[ba_base + h_v]);
        const __nv_bfloat16 a_bf = ld_global_en_bf16_v(&ba[ba_base + kGdnNumVHeads + h_v]);
        if (out_ba_copy != nullptr && v_split == 0) {
            const std::int64_t dst_ba = tok * kGdnBaDim;
            out_ba_copy[dst_ba + h_v] = b_bf;
            out_ba_copy[dst_ba + kGdnNumVHeads + h_v] = a_bf;
        }
        float decay = 0.0f, beta = 0.0f;
        fast_compute_g_beta(__bfloat162float(a_bf), __bfloat162float(b_bf),
                            smem_a_log, smem_dt_bias, decay, beta);
        smem_decay[t] = decay;
        smem_beta[t] = beta;
    }
    __syncthreads();

    if constexpr (VSplits == 1) {
        cluster.barrier_arrive();
    }

    // 0-ULP bit-exact 16-lane half-warp Q/K L2-norm.
    if (hw_id < steps) {
        const unsigned hw_mask = (hw_id & 1) ? 0xffff0000u : 0x0000ffffu;
        const int t = hw_id;
        float4 ql = reinterpret_cast<const float4*>(smem_q[t])[hl * 2 + 0];
        float4 qh = reinterpret_cast<const float4*>(smem_q[t])[hl * 2 + 1];
        float4 kl = reinterpret_cast<const float4*>(smem_k[t])[hl * 2 + 0];
        float4 kh = reinterpret_cast<const float4*>(smem_k[t])[hl * 2 + 1];
        if (use_qk_l2norm) {
            const float q_sq = halfwarp_reduce_sum_mask(
                fmaf(ql.x, ql.x, fmaf(ql.y, ql.y, fmaf(ql.z, ql.z, fmaf(ql.w, ql.w,
                fmaf(qh.x, qh.x, fmaf(qh.y, qh.y, fmaf(qh.z, qh.z, qh.w * qh.w))))))), hw_mask);
            const float k_sq = halfwarp_reduce_sum_mask(
                fmaf(kl.x, kl.x, fmaf(kl.y, kl.y, fmaf(kl.z, kl.z, fmaf(kl.w, kl.w,
                fmaf(kh.x, kh.x, fmaf(kh.y, kh.y, fmaf(kh.z, kh.z, kh.w * kh.w))))))), hw_mask);
            const float q_inv = fast_rsqrt_f32(q_sq + kGdnL2Eps) * scale;
            const float k_inv = fast_rsqrt_f32(k_sq + kGdnL2Eps);
            ql.x *= q_inv; ql.y *= q_inv; ql.z *= q_inv; ql.w *= q_inv;
            qh.x *= q_inv; qh.y *= q_inv; qh.z *= q_inv; qh.w *= q_inv;
            kl.x *= k_inv; kl.y *= k_inv; kl.z *= k_inv; kl.w *= k_inv;
            kh.x *= k_inv; kh.y *= k_inv; kh.z *= k_inv; kh.w *= k_inv;
        } else {
            ql.x *= scale; ql.y *= scale; ql.z *= scale; ql.w *= scale;
            qh.x *= scale; qh.y *= scale; qh.z *= scale; qh.w *= scale;
        }
        reinterpret_cast<float4*>(smem_q[t])[hl * 2 + 0] = ql;
        reinterpret_cast<float4*>(smem_q[t])[hl * 2 + 1] = qh;
        reinterpret_cast<float4*>(smem_k[t])[hl * 2 + 0] = kl;
        reinterpret_cast<float4*>(smem_k[t])[hl * 2 + 1] = kh;
    }
    __syncthreads();

    // 2-Row Simultaneous FP32 SSM Recurrence.
    #pragma unroll 1
    for (int r = 0; r < kRowsPerHW; r += 2) {
        if (r > 0) {
            s0 = load_row(v0 + r + 0);
            s1 = load_row(v0 + r + 1);
        }
        const int v_local0 = hw_id * kRowsPerHW + r;
        const int v_glob0 = v_base + v_local0;

        #pragma unroll 1
        for (int t = 0; t < steps; ++t) {
            const float decay = smem_decay[t];
            const float beta = smem_beta[t];
            const float v_val0 = __bfloat162float(smem_v[t][v_local0 + 0]);
            const float v_val1 = __bfloat162float(smem_v[t][v_local0 + 1]);
            const float4 kl = reinterpret_cast<const float4*>(smem_k[t])[hl * 2 + 0];
            const float4 kh = reinterpret_cast<const float4*>(smem_k[t])[hl * 2 + 1];

            s0.a0 *= decay; s0.a1 *= decay; s0.a2 *= decay; s0.a3 *= decay;
            s0.a4 *= decay; s0.a5 *= decay; s0.a6 *= decay; s0.a7 *= decay;
            s1.a0 *= decay; s1.a1 *= decay; s1.a2 *= decay; s1.a3 *= decay;
            s1.a4 *= decay; s1.a5 *= decay; s1.a6 *= decay; s1.a7 *= decay;

            const float dot0_k =
                fmaf(s0.a0, kl.x, fmaf(s0.a1, kl.y, fmaf(s0.a2, kl.z, fmaf(s0.a3, kl.w,
                fmaf(s0.a4, kh.x, fmaf(s0.a5, kh.y, fmaf(s0.a6, kh.z, s0.a7 * kh.w)))))));
            const float dot1_k =
                fmaf(s1.a0, kl.x, fmaf(s1.a1, kl.y, fmaf(s1.a2, kl.z, fmaf(s1.a3, kl.w,
                fmaf(s1.a4, kh.x, fmaf(s1.a5, kh.y, fmaf(s1.a6, kh.z, s1.a7 * kh.w)))))));

            const float kv_mem0 = halfwarp_reduce_sum(dot0_k);
            const float kv_mem1 = halfwarp_reduce_sum(dot1_k);
            const float delta0 = (v_val0 - kv_mem0) * beta;
            const float delta1 = (v_val1 - kv_mem1) * beta;

            s0.a0 = fmaf(delta0, kl.x, s0.a0); s0.a1 = fmaf(delta0, kl.y, s0.a1);
            s0.a2 = fmaf(delta0, kl.z, s0.a2); s0.a3 = fmaf(delta0, kl.w, s0.a3);
            s0.a4 = fmaf(delta0, kh.x, s0.a4); s0.a5 = fmaf(delta0, kh.y, s0.a5);
            s0.a6 = fmaf(delta0, kh.z, s0.a6); s0.a7 = fmaf(delta0, kh.w, s0.a7);

            s1.a0 = fmaf(delta1, kl.x, s1.a0); s1.a1 = fmaf(delta1, kl.y, s1.a1);
            s1.a2 = fmaf(delta1, kl.z, s1.a2); s1.a3 = fmaf(delta1, kl.w, s1.a3);
            s1.a4 = fmaf(delta1, kh.x, s1.a4); s1.a5 = fmaf(delta1, kh.y, s1.a5);
            s1.a6 = fmaf(delta1, kh.z, s1.a6); s1.a7 = fmaf(delta1, kh.w, s1.a7);

            if constexpr (kHasIntermediateSnaps) {
                const std::int32_t phys_snap = smem_snap[t];
                if (phys_snap >= 0) {
                    float* snap_ptr =
                        ssm_state + static_cast<std::int64_t>(phys_snap) * ssm_slot_stride +
                        head_mat_off + static_cast<std::int64_t>(v_glob0) * kGdnHeadDim + k_base;
                    store_row(snap_ptr, s0);
                    store_row(snap_ptr + kGdnHeadDim, s1);
                }
            }

            const float4 ql = reinterpret_cast<const float4*>(smem_q[t])[hl * 2 + 0];
            const float4 qh = reinterpret_cast<const float4*>(smem_q[t])[hl * 2 + 1];
            const float dot0_q =
                fmaf(s0.a0, ql.x, fmaf(s0.a1, ql.y, fmaf(s0.a2, ql.z, fmaf(s0.a3, ql.w,
                fmaf(s0.a4, qh.x, fmaf(s0.a5, qh.y, fmaf(s0.a6, qh.z, s0.a7 * qh.w)))))));
            const float dot1_q =
                fmaf(s1.a0, ql.x, fmaf(s1.a1, ql.y, fmaf(s1.a2, ql.z, fmaf(s1.a3, ql.w,
                fmaf(s1.a4, qh.x, fmaf(s1.a5, qh.y, fmaf(s1.a6, qh.z, s1.a7 * qh.w)))))));
            const float out_v0 = halfwarp_reduce_sum(dot0_q);
            const float out_v1 = halfwarp_reduce_sum(dot1_q);
            if (hl == 0) {
                smem_core[t][v_local0 + 0] = out_v0;
                smem_core[t][v_local0 + 1] = out_v1;
            }
        }

        const std::int32_t final_slot = smem_final_slot;
        if (final_slot >= 0) {
            float* state_ptr =
                ssm_state + static_cast<std::int64_t>(final_slot) * ssm_slot_stride +
                head_mat_off + static_cast<std::int64_t>(v_glob0) * kGdnHeadDim + k_base;
            store_row(state_ptr, s0);
            store_row(state_ptr + kGdnHeadDim, s1);
        }
    }
    __syncthreads();

    const bool qkv_aligned8 =
        ((reinterpret_cast<std::uintptr_t>(qkvz) & 7u) == 0u) && ((qkvz_stride & 3) == 0);
    if constexpr (VSplits == 1) {
        if (warp_id < steps) {
            const int t = warp_id;
            const std::int64_t head_t = static_cast<std::int64_t>(t) * head_step_stride + head_global;
            const std::int64_t tok = static_cast<std::int64_t>(t) * batch_size + b;

            float my_blk_sq = 0.0f;
            if (lane_id < 8) {
                const float4* cp = reinterpret_cast<const float4*>(&smem_core[t][lane_id * 16]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 cv = cp[i];
                    my_blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, my_blk_sq))));
                }
            }
            const float p0 = __shfl_sync(0xffffffffu, my_blk_sq, 0);
            const float p1 = __shfl_sync(0xffffffffu, my_blk_sq, 1);
            const float p2 = __shfl_sync(0xffffffffu, my_blk_sq, 2);
            const float p3 = __shfl_sync(0xffffffffu, my_blk_sq, 3);
            const float p4 = __shfl_sync(0xffffffffu, my_blk_sq, 4);
            const float p5 = __shfl_sync(0xffffffffu, my_blk_sq, 5);
            const float p6 = __shfl_sync(0xffffffffu, my_blk_sq, 6);
            const float p7 = __shfl_sync(0xffffffffu, my_blk_sq, 7);
            const float total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
            const float inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

            const int d_base = lane_id * 4;
            const float4 cv = reinterpret_cast<const float4*>(smem_core[t])[lane_id];
            const __nv_bfloat16* z_ptr = qkvz + tok * qkvz_stride + kGdnConvDim + h_v * kGdnHeadDim + d_base;
            __nv_bfloat16* o_ptr = out_gated + head_t * kGdnHeadDim + d_base;
            const bool epilogue_vec =
                qkv_aligned8 && nw_aligned8 && ((reinterpret_cast<std::uintptr_t>(out_gated) & 7u) == 0u);
            if (epilogue_vec) {
                const uint2 zu = ld_global_en_u2_v(z_ptr);
                const uint2 wu = smem_nw[lane_id];
                const float2 z01 = bf16x2_to_f2_fast(zu.x), z23 = bf16x2_to_f2_fast(zu.y);
                const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
                const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                    cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                    cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
                const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                    cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                    cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
                st_global_u2(o_ptr, make_uint2(o01, o23));
            } else {
                const __nv_bfloat16* w_ptr = norm_weight + d_base;
                const float c_arr[4] = {cv.x, cv.y, cv.z, cv.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float w_val = __bfloat162float(w_ptr[i]);
                    const float z_val = __bfloat162float(ld_global_en_bf16_v(&z_ptr[i]));
                    o_ptr[i] = __float2bfloat16_rn(c_arr[i] * inv * w_val * fast_sigmoid_tanh_f32(z_val));
                }
            }
        }
        __syncthreads();
        gdn_pdl_trigger_launch();

        if (tid < kVec2PerBlock) {
            gdn_conv1d_store_2ch(
                conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
                kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + tid * 2,
                smem_v_cs[tid][0], smem_v_cs[tid][1], smem_v_cs[tid][2]);
        }
        cluster.barrier_wait();
        if (rank == 0 && tid < 128) {
            const int qk_sel = tid >> 6;
            const int qk_i = tid & 63;
            gdn_conv1d_store_2ch(
                conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
                (qk_sel ? kGdnQDim : 0) + h_qk * kGdnHeadDim + qk_i * 2,
                smem_qk_cs[qk_sel][qk_i][0], smem_qk_cs[qk_sel][qk_i][1], smem_qk_cs[qk_sel][qk_i][2]);
        }
        return;
    }

    // Multi-split Cluster DSMEM epilogue (VSplits in {2, 4}, ClusterSize in {4, 8}):
    if (warp_id < steps && lane_id < kChunks16) {
        const float4* cp = reinterpret_cast<const float4*>(&smem_core[warp_id][lane_id * 16]);
        float blk_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 cv = cp[i];
            blk_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, blk_sq))));
        }
        smem_psq[warp_id][lane_id] = blk_sq;
    }
    __syncthreads();
    cluster.barrier_arrive();

    uint2 zu_pre = make_uint2(0u, 0u);
    bool epilogue_vec = false;
    if (warp_id < steps && lane_id < kVec4PerBlock) {
        const int t = warp_id;
        const std::int64_t tok = static_cast<std::int64_t>(t) * batch_size + b;
        const int d_base = v_base + lane_id * 4;
        const __nv_bfloat16* z_ptr = qkvz + tok * qkvz_stride + kGdnConvDim + h_v * kGdnHeadDim + d_base;
        epilogue_vec =
            qkv_aligned8 && nw_aligned8 && ((reinterpret_cast<std::uintptr_t>(out_gated) & 7u) == 0u);
        if (epilogue_vec) {
            zu_pre = ld_global_en_u2_v(z_ptr);
        }
    }

    cluster.barrier_wait();

    if (warp_id < steps) {
        const int t = warp_id;
        float p_lane = 0.0f;
        if (lane_id < 8) {
            const int sr = hv_loc * VSplits + (lane_id / kChunks16);
            const int sc = lane_id % kChunks16;
            const float* remote_psq = cluster.map_shared_rank(&smem_psq[t][sc], sr);
            p_lane = *remote_psq;
        }
        const float p0 = __shfl_sync(0xffffffffu, p_lane, 0);
        const float p1 = __shfl_sync(0xffffffffu, p_lane, 1);
        const float p2 = __shfl_sync(0xffffffffu, p_lane, 2);
        const float p3 = __shfl_sync(0xffffffffu, p_lane, 3);
        const float p4 = __shfl_sync(0xffffffffu, p_lane, 4);
        const float p5 = __shfl_sync(0xffffffffu, p_lane, 5);
        const float p6 = __shfl_sync(0xffffffffu, p_lane, 6);
        const float p7 = __shfl_sync(0xffffffffu, p_lane, 7);
        const float total_sq = (((p0 + p1) + p2) + p3) + (((p4 + p5) + p6) + p7);
        const float inv = fast_rsqrt_f32(total_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + eps);

        if (lane_id < kVec4PerBlock) {
            const std::int64_t head_t = static_cast<std::int64_t>(t) * head_step_stride + head_global;
            const int d_base = v_base + lane_id * 4;
            const float4 cv = reinterpret_cast<const float4*>(smem_core[t])[lane_id];
            __nv_bfloat16* o_ptr = out_gated + head_t * kGdnHeadDim + d_base;

            if (epilogue_vec) {
                const uint2 wu = smem_nw[lane_id];
                const float2 z01 = bf16x2_to_f2_fast(zu_pre.x), z23 = bf16x2_to_f2_fast(zu_pre.y);
                const float2 w01 = bf16x2_to_f2_fast(wu.x), w23 = bf16x2_to_f2_fast(wu.y);
                const std::uint32_t o01 = pack_f32x2_to_bf16x2(
                    cv.x * inv * w01.x * fast_sigmoid_tanh_f32(z01.x),
                    cv.y * inv * w01.y * fast_sigmoid_tanh_f32(z01.y));
                const std::uint32_t o23 = pack_f32x2_to_bf16x2(
                    cv.z * inv * w23.x * fast_sigmoid_tanh_f32(z23.x),
                    cv.w * inv * w23.y * fast_sigmoid_tanh_f32(z23.y));
                st_global_u2(o_ptr, make_uint2(o01, o23));
            } else {
                const std::int64_t tok = static_cast<std::int64_t>(t) * batch_size + b;
                const __nv_bfloat16* z_ptr = qkvz + tok * qkvz_stride + kGdnConvDim + h_v * kGdnHeadDim + d_base;
                const __nv_bfloat16* w_ptr = norm_weight + d_base;
                const float c_arr[4] = {cv.x, cv.y, cv.z, cv.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float w_val = __bfloat162float(w_ptr[i]);
                    const float z_val = __bfloat162float(ld_global_en_bf16_v(&z_ptr[i]));
                    o_ptr[i] = __float2bfloat16_rn(c_arr[i] * inv * w_val * fast_sigmoid_tanh_f32(z_val));
                }
            }
        }
    }

    __syncthreads();
    gdn_pdl_trigger_launch();
    cluster.barrier_arrive();

    if (tid < kVec2PerBlock) {
        gdn_conv1d_store_2ch(
            conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
            kGdnQDim + kGdnKDim + h_v * kGdnHeadDim + v_base + tid * 2,
            smem_v_cs[tid][0], smem_v_cs[tid][1], smem_v_cs[tid][2]);
    }
    if (rank == 0 && tid < 128) {
        const int qk_sel = tid >> 6;
        const int qk_i = tid & 63;
        gdn_conv1d_store_2ch(
            conv_state, conv_slot_off, conv_ch_stride, conv_tap_stride, conv_mode,
            (qk_sel ? kGdnQDim : 0) + h_qk * kGdnHeadDim + qk_i * 2,
            smem_qk_cs[qk_sel][qk_i][0], smem_qk_cs[qk_sel][qk_i][1], smem_qk_cs[qk_sel][qk_i][2]);
    }
    cluster.barrier_wait();
}

} // namespace

void launch_gdn_verify_fused_conv_ssm_norm_mapped_mode(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnConvStateDesc conv_state,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* conv_state_indices,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    __nv_bfloat16* out_conv_qkv,
    __nv_bfloat16* out_ba_copy,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int conv_snap_base_slot,
    int conv_snap_batch_stride,
    int ssm_snap_base_slot,
    int ssm_snap_batch_stride,
    std::int64_t qkvz_stride,
    std::int64_t out_conv_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    int snapshot_mode) {
    if (batch_size <= 0 || steps <= 0) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_verify_fused_conv_ssm_norm_mapped_mode: steps > kGdnMaxVerifySteps");
    }
    const bool has_inter_snaps =
        (ssm_snap_base_slot >= 0) &&
        (snapshot_mode != static_cast<int>(GdnVerifySnapshotMode::kZeroOutOfPlace));

    auto launch_one = [&](auto use_map_tag, auto vs_tag, auto inter_tag) {
        constexpr bool kUseMap = decltype(use_map_tag)::value;
        constexpr int kVS = decltype(vs_tag)::value;
        constexpr bool kInter = decltype(inter_tag)::value;
        const dim3 grid(kGdnNumVHeads * kVS, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_verify_fused_conv_ssm_norm_v2_cluster_kernel<kUseMap, kVS, kInter, true>,
                grid, dim3(256), 0, stream,
                qkvz, ba, conv_weight, a_log, dt_bias, norm_weight,
                conv_state.data, ssm_state.data, conv_state_indices, ssm_state_indices, ssm_slot_map,
                out_conv_qkv, out_ba_copy, out_gated,
                steps, batch_size, conv_snap_base_slot, conv_snap_batch_stride,
                ssm_snap_base_slot, ssm_snap_batch_stride,
                qkvz_stride, out_conv_stride, ba_stride,
                conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
                ssm_state.slot_stride, scale, eps, use_qk_l2norm, snapshot_mode);
        } else {
            gdn_verify_fused_conv_ssm_norm_v2_cluster_kernel<kUseMap, kVS, kInter, true>
                <<<grid, dim3(256), 0, stream>>>(
                    qkvz, ba, conv_weight, a_log, dt_bias, norm_weight,
                    conv_state.data, ssm_state.data, conv_state_indices, ssm_state_indices, ssm_slot_map,
                    out_conv_qkv, out_ba_copy, out_gated,
                    steps, batch_size, conv_snap_base_slot, conv_snap_batch_stride,
                    ssm_snap_base_slot, ssm_snap_batch_stride,
                    qkvz_stride, out_conv_stride, ba_stride,
                    conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
                    ssm_state.slot_stride, scale, eps, use_qk_l2norm, snapshot_mode);
            Q4_CHECK(cudaGetLastError());
        }
    };

    auto dispatch = [&](auto use_map_tag, auto inter_tag) {
        if (batch_size <= 2) {
            launch_one(use_map_tag, std::integral_constant<int, 4>{}, inter_tag);
        } else if (batch_size <= 4 || steps <= 4) {
            launch_one(use_map_tag, std::integral_constant<int, 2>{}, inter_tag);
        } else {
            launch_one(use_map_tag, std::integral_constant<int, 1>{}, inter_tag);
        }
    };

    if (ssm_slot_map != nullptr) {
        if (has_inter_snaps) dispatch(std::true_type{}, std::true_type{});
        else dispatch(std::true_type{}, std::false_type{});
    } else {
        if (has_inter_snaps) dispatch(std::false_type{}, std::true_type{});
        else dispatch(std::false_type{}, std::false_type{});
    }
}

namespace {

inline bool ensure_gdn_cluster16_allowed() noexcept {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, []() {
        const void* fn = reinterpret_cast<const void*>(
            gdn_decode_fused_conv_ssm_norm_cluster_kernel<8, 128>);
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) ==
            cudaSuccess) {
            ok = true;
        } else {
            cudaGetLastError();
            ok = false;
        }
    });
    return ok;
}

} // namespace

void launch_gdn_decode_fused_conv_ssm_norm(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnConvStateDesc conv_state,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* conv_state_indices,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    std::int64_t qkvz_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait) {
    (void)scratch;
    if (batch_size <= 0) return;

    auto dispatch_cluster = [&](auto vs_tag, auto thr_tag) {
        constexpr int kVS = decltype(vs_tag)::value;
        constexpr int kThr = decltype(thr_tag)::value;
        const dim3 grid(kGdnNumVHeads * kVS, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_decode_fused_conv_ssm_norm_cluster_kernel<kVS, kThr>,
                grid, dim3(kThr), 0, stream,
                qkvz, ba, conv_weight, a_log, dt_bias, norm_weight,
                conv_state.data, ssm_state.data, conv_state_indices, ssm_state_indices,
                out_gated, batch_size, qkvz_stride, ba_stride,
                conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
                ssm_state.slot_stride, scale, eps, use_qk_l2norm);
        } else {
            gdn_decode_fused_conv_ssm_norm_cluster_kernel<kVS, kThr>
                <<<grid, dim3(kThr), 0, stream>>>(
                    qkvz, ba, conv_weight, a_log, dt_bias, norm_weight,
                    conv_state.data, ssm_state.data, conv_state_indices, ssm_state_indices,
                    out_gated, batch_size, qkvz_stride, ba_stride,
                    conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
                    ssm_state.slot_stride, scale, eps, use_qk_l2norm);
            Q4_CHECK(cudaGetLastError());
        }
    };

    auto dispatch_single = [&]() {
        const dim3 grid(kGdnNumQHeads, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_decode_fused_conv_ssm_norm_single_cta_kernel,
                grid, dim3(256), 0, stream,
                qkvz, ba, conv_weight, a_log, dt_bias, norm_weight,
                conv_state.data, ssm_state.data, conv_state_indices, ssm_state_indices,
                out_gated, batch_size, qkvz_stride, ba_stride,
                conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
                ssm_state.slot_stride, scale, eps, use_qk_l2norm);
        } else {
            gdn_decode_fused_conv_ssm_norm_single_cta_kernel<<<grid, dim3(256), 0, stream>>>(
                qkvz, ba, conv_weight, a_log, dt_bias, norm_weight,
                conv_state.data, ssm_state.data, conv_state_indices, ssm_state_indices,
                out_gated, batch_size, qkvz_stride, ba_stride,
                conv_state.slot_stride, conv_state.ch_stride, conv_state.tap_stride,
                ssm_state.slot_stride, scale, eps, use_qk_l2norm);
            Q4_CHECK(cudaGetLastError());
        }
    };

    if (batch_size >= 8) {
        // B >= 8: 128..1024 CTAs (1 CTA per (b, h_qk)), 2-row SSM lookahead, direct 4-ch
        // conv_state writeback, zero cluster sync, half Q/K conv1d work.
        dispatch_single();
    } else if (batch_size >= 4) {
        // B = 4..7: 128..224 CTAs (Cluster-2, VSplits=1 -> 1 CTA per (b, h_v), local RMSNorm).
        dispatch_cluster(std::integral_constant<int, 1>{}, std::integral_constant<int, 256>{});
    } else if (batch_size >= 2) {
        // B = 2..3: 128..192 CTAs (Cluster-4, VSplits=2 -> DSMEM 2-rank sq reduction).
        dispatch_cluster(std::integral_constant<int, 2>{}, std::integral_constant<int, 256>{});
    } else {
        // B = 1: 256 CTAs x 128T (Cluster-16, VSplits=8) saturating all 188 SM120 SMs,
        // with portable Cluster-8 fallback if non-portable cluster size is unavailable.
        if (ensure_gdn_cluster16_allowed()) {
            dispatch_cluster(std::integral_constant<int, 8>{}, std::integral_constant<int, 128>{});
        } else {
            dispatch_cluster(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{});
        }
    }
}

void launch_gdn_recurrent_decode(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    __nv_bfloat16* out_core,
    int batch_size,
    cudaStream_t stream,
    std::int64_t ba_stride,
    float scale,
    bool use_qk_l2norm) {
    if (batch_size <= 0) return;
    constexpr int kVSplits = kGdnHeadDim / 8; // 16
    gdn_recurrent_decode_kernel<<<dim3(kGdnNumVHeads * kVSplits, batch_size), dim3(256), 0, stream>>>(
        mixed_qkv, ba, weights.a_log, weights.dt_bias,
        ssm_state.data, ssm_state_indices, out_core,
        batch_size, ba_stride, ssm_state.slot_stride, scale, use_qk_l2norm);
    Q4_CHECK(cudaGetLastError());
}

void launch_gdn_recurrent_decode_fused_norm(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait) {
    if (batch_size <= 0) return;
    const bool has_scratch =
        (scratch.core_fp32 != nullptr) &&
        (scratch.partial_sq != nullptr) &&
        (scratch.done_count != nullptr);
    if (batch_size >= 5 || !has_scratch) {
        // B >= 5 (160..2,048 CTAs, incl. B=32=1024 & B=64=2048): 1 CTA per (b, h_v) head
        // -> ZERO cross-CTA atomics, ZERO scratch traffic, 4 CTAs/SM (+33% occupancy), opt-in early kernel launch!
        const dim3 grid(kGdnNumVHeads, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_decode_fused_norm_single_cta_kernel, grid, dim3(256), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
        } else {
            gdn_recurrent_decode_fused_norm_single_cta_kernel<<<grid, dim3(256), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
            Q4_CHECK(cudaGetLastError());
        }
    } else if (batch_size >= 3) {
        // B = 3..4 (192..256 CTAs saturating all 188 SM120 SMs!): VSplits = 2 + 4 CTAs/SM + early launch!
        const dim3 grid(kGdnNumVHeads * 2, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_decode_fused_norm_vsplit_kernel<2>, grid, dim3(256), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
        } else {
            gdn_recurrent_decode_fused_norm_vsplit_kernel<2><<<grid, dim3(256), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
            Q4_CHECK(cudaGetLastError());
        }
    } else if (batch_size == 2) {
        // B = 2 (256 CTAs saturating all 188 SM120 SMs!): VSplits = 4 + 4 CTAs/SM + early launch!
        const dim3 grid(kGdnNumVHeads * 4, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_decode_fused_norm_vsplit_kernel<4>, grid, dim3(256), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
        } else {
            gdn_recurrent_decode_fused_norm_vsplit_kernel<4><<<grid, dim3(256), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
            Q4_CHECK(cudaGetLastError());
        }
    } else {
        // B = 1 (256 CTAs x 128T saturating ALL 188 SM120 SMs instead of leaving 60 SMs idle!):
        // VSplits = 8 + up-front 2-row 256-bit prefetch + opt-in SM120 early launch!
        const dim3 grid(kGdnNumVHeads * GdnDecodeFusedScratch::kVSplits, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_decode_fused_norm_kernel, grid, dim3(128), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
        } else {
            gdn_recurrent_decode_fused_norm_kernel<<<grid, dim3(128), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, batch_size, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm);
            Q4_CHECK(cudaGetLastError());
        }
    }
}

void launch_gdn_recurrent_decode_fused_norm(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    launch_gdn_recurrent_decode_fused_norm(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, scratch, out_gated,
        batch_size, stream, z_row_stride, ba_stride, scale, eps, use_qk_l2norm,
        /*pdl_wait=*/false);
}

namespace {

template <bool UseSlotMap>
inline void dispatch_gdn_verify_multistep_pdl(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    int snapshot_mode,
    const std::int32_t* cu_seqlens_q = nullptr) {
    const bool has_scratch =
        (scratch.core_fp32 != nullptr) &&
        (scratch.partial_sq != nullptr) &&
        (scratch.done_count != nullptr);
    if (batch_size >= 5 || !has_scratch) {
        // B >= 5 (160..2048 CTAs): VSplits = 1 -> ZERO cross-CTA atomics, ZERO scratch
        // DRAM/L2 traffic, 8x fewer Q/K/ba prep, opt-in SM120 early launch, 100% bit-exact vs VSplits=8!
        const dim3 grid(kGdnNumVHeads, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 1>, grid, dim3(256), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
        } else {
            gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 1><<<grid, dim3(256), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
            Q4_CHECK(cudaGetLastError());
        }
    } else if (batch_size >= 3) {
        // B = 3..4 (192..256 CTAs saturating all 188 SM120 SMs!): VSplits = 2 + opt-in SM120 early launch!
        const dim3 grid(kGdnNumVHeads * 2, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 2>, grid, dim3(256), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
        } else {
            gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 2><<<grid, dim3(256), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
            Q4_CHECK(cudaGetLastError());
        }
    } else if (batch_size == 2) {
        // B = 2 (256 CTAs saturating all 188 SM120 SMs!): VSplits = 4 + opt-in SM120 early launch!
        const dim3 grid(kGdnNumVHeads * 4, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 4>, grid, dim3(256), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
        } else {
            gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 4><<<grid, dim3(256), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
            Q4_CHECK(cudaGetLastError());
        }
    } else {
        // B = 1 (256 CTAs saturating all 188 SM120 SMs in one scheduling batch at 4 CTAs/SM,
        // kRowsPerHW = 1, <= 60 regs, 10.1 KiB smem): VSplits = 8 + opt-in SM120 early launch!
        const dim3 grid(kGdnNumVHeads * 8, batch_size);
        if (pdl_wait) {
            launch_gdn_pdl_kernel(
                gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 8>, grid, dim3(256), 0, stream,
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
        } else {
            gdn_recurrent_verify_multistep_vsplit_kernel<UseSlotMap, 8><<<grid, dim3(256), 0, stream>>>(
                mixed_qkv, z, ba, weights.a_log, weights.dt_bias, weights.norm_weight,
                ssm_state.data, ssm_state_indices, ssm_slot_map,
                scratch.core_fp32, scratch.partial_sq, scratch.done_count,
                out_gated, steps, batch_size, snap_base_slot, snap_batch_stride,
                mixed_qkv_stride, z_row_stride, ba_stride, ssm_state.slot_stride,
                scale, eps, use_qk_l2norm, snapshot_mode, cu_seqlens_q);
            Q4_CHECK(cudaGetLastError());
        }
    }
}

} // namespace

void launch_gdn_recurrent_verify_multistep(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    bool stride2_snapshots) {
    if (batch_size <= 0 || steps <= 0) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_recurrent_verify_multistep: steps > kGdnMaxVerifySteps");
    }
    const int mode = stride2_snapshots
        ? static_cast<int>(GdnVerifySnapshotMode::kStride2InPlace)
        : static_cast<int>(GdnVerifySnapshotMode::kAllStepsInPlace);
    dispatch_gdn_verify_multistep_pdl<false>(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, nullptr,
        scratch, out_gated, steps, batch_size, stream,
        snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride,
        scale, eps, use_qk_l2norm, pdl_wait, mode);
}

void launch_gdn_recurrent_verify_multistep(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait) {
    launch_gdn_recurrent_verify_multistep(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, scratch, out_gated,
        steps, batch_size, stream, snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride, scale, eps, use_qk_l2norm,
        pdl_wait, /*stride2_snapshots=*/false);
}

void launch_gdn_recurrent_verify_multistep(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    launch_gdn_recurrent_verify_multistep(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, scratch, out_gated,
        steps, batch_size, stream, snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride, scale, eps, use_qk_l2norm,
        /*pdl_wait=*/false, /*stride2_snapshots=*/false);
}

void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    GdnVerifySnapshotMode snapshot_mode) {
    if (batch_size <= 0 || steps <= 0) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_recurrent_verify_multistep_mapped: steps > kGdnMaxVerifySteps");
    }
    const int mode = static_cast<int>(snapshot_mode);
    if (ssm_slot_map == nullptr) {
        dispatch_gdn_verify_multistep_pdl<false>(
            mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, nullptr,
            scratch, out_gated, steps, batch_size, stream,
            snap_base_slot, snap_batch_stride,
            mixed_qkv_stride, z_row_stride, ba_stride,
            scale, eps, use_qk_l2norm, pdl_wait, mode);
    } else {
        dispatch_gdn_verify_multistep_pdl<true>(
            mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, ssm_slot_map,
            scratch, out_gated, steps, batch_size, stream,
            snap_base_slot, snap_batch_stride,
            mixed_qkv_stride, z_row_stride, ba_stride,
            scale, eps, use_qk_l2norm, pdl_wait, mode);
    }
}

void launch_gdn_recurrent_verify_multistep_mapped_mode(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    int snapshot_mode) {
    GdnLayerWeights weights{};
    weights.a_log = a_log;
    weights.dt_bias = dt_bias;
    weights.norm_weight = norm_weight;
    launch_gdn_recurrent_verify_multistep_mapped(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, ssm_slot_map,
        scratch, out_gated, steps, batch_size, stream,
        snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride,
        scale, eps, use_qk_l2norm, pdl_wait,
        static_cast<GdnVerifySnapshotMode>(snapshot_mode));
}

void launch_gdn_recurrent_verify_ragged_mapped_mode(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const std::int32_t* cu_seqlens_q,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    int snapshot_mode) {
    if (batch_size <= 0 || cu_seqlens_q == nullptr) return;
    GdnLayerWeights weights{};
    weights.a_log = a_log;
    weights.dt_bias = dt_bias;
    weights.norm_weight = norm_weight;
    if (ssm_slot_map == nullptr) {
        dispatch_gdn_verify_multistep_pdl<false>(
            mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, nullptr,
            scratch, out_gated, /*steps=*/0, batch_size, stream,
            snap_base_slot, snap_batch_stride,
            mixed_qkv_stride, z_row_stride, ba_stride,
            scale, eps, use_qk_l2norm, pdl_wait, snapshot_mode, cu_seqlens_q);
    } else {
        dispatch_gdn_verify_multistep_pdl<true>(
            mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, ssm_slot_map,
            scratch, out_gated, /*steps=*/0, batch_size, stream,
            snap_base_slot, snap_batch_stride,
            mixed_qkv_stride, z_row_stride, ba_stride,
            scale, eps, use_qk_l2norm, pdl_wait, snapshot_mode, cu_seqlens_q);
    }
}

void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    bool stride2_snapshots) {
    launch_gdn_recurrent_verify_multistep_mapped(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, ssm_slot_map,
        scratch, out_gated, steps, batch_size, stream,
        snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride,
        scale, eps, use_qk_l2norm, pdl_wait,
        stride2_snapshots ? GdnVerifySnapshotMode::kStride2InPlace
                          : GdnVerifySnapshotMode::kAllStepsInPlace);
}

void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait) {
    launch_gdn_recurrent_verify_multistep_mapped(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, ssm_slot_map,
        scratch, out_gated, steps, batch_size, stream, snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride, scale, eps, use_qk_l2norm,
        pdl_wait, /*stride2_snapshots=*/false);
}

void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    launch_gdn_recurrent_verify_multistep_mapped(
        mixed_qkv, z, ba, weights, ssm_state, ssm_state_indices, ssm_slot_map,
        scratch, out_gated, steps, batch_size, stream, snap_base_slot, snap_batch_stride,
        mixed_qkv_stride, z_row_stride, ba_stride, scale, eps, use_qk_l2norm,
        /*pdl_wait=*/false, /*stride2_snapshots=*/false);
}

void launch_gdn_ssm_rollback_recompute_1step(
    GdnRecurrentStateDesc ssm_state,
    const GdnLayerWeights& weights,
    const __nv_bfloat16* conv_qkv,
    const __nv_bfloat16* ba,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    cudaStream_t stream,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    float scale,
    bool use_qk_l2norm) {
    if (batch_size <= 0 || steps <= 1 || snap_base_slot < 0) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_ssm_rollback_recompute_1step: steps > kGdnMaxVerifySteps");
    }
    const dim3 grid(kGdnNumVHeads * 8, batch_size);
    gdn_ssm_rollback_recompute_1step_kernel<<<grid, dim3(256), 0, stream>>>(
        ssm_state.data, weights.a_log, weights.dt_bias, conv_qkv, ba,
        state_indices_dev, ssm_slot_map_dev, accepted_dev,
        batch_size, steps, snap_base_slot, snap_batch_stride,
        conv_qkv_stride, ba_stride, ssm_state.slot_stride,
        scale, use_qk_l2norm);
    Q4_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_rollback_recompute_1step_all_layers(
    float* const* ssm_state_ptrs_dev,
    const __nv_bfloat16* const* a_log_ptrs_dev,
    const __nv_bfloat16* const* dt_bias_ptrs_dev,
    const __nv_bfloat16* conv_qkv_all,
    const __nv_bfloat16* ba_all,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    cudaStream_t stream) {
    if (batch_size <= 0 || steps <= 1 || snap_base_slot < 0) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_ssm_rollback_recompute_1step_all_layers: steps > kGdnMaxVerifySteps");
    }
    const dim3 grid(kGdnNumVHeads, kGdnNumLayers, batch_size);
    gdn_ssm_rollback_recompute_1step_all_layers_kernel<<<grid, dim3(256), 0, stream>>>(
        ssm_state_ptrs_dev, a_log_ptrs_dev, dt_bias_ptrs_dev, conv_qkv_all, ba_all,
        state_indices_dev, ssm_slot_map_dev, accepted_dev,
        batch_size, steps, snap_base_slot, snap_batch_stride,
        slot_stride, scale, use_qk_l2norm);
    Q4_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_rollback_recompute_ksteps(
    GdnRecurrentStateDesc ssm_state,
    const GdnLayerWeights& weights,
    const __nv_bfloat16* conv_qkv,
    const __nv_bfloat16* ba,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    const std::int32_t* active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    cudaStream_t stream,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    float scale,
    bool use_qk_l2norm) {
    if (max_batch_size <= 0 || steps <= 1) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_ssm_rollback_recompute_ksteps: steps > kGdnMaxVerifySteps");
    }
    const dim3 grid(kGdnNumVHeads * 8, max_batch_size);
    gdn_ssm_rollback_recompute_ksteps_kernel<<<grid, dim3(256), 0, stream>>>(
        ssm_state.data, weights.a_log, weights.dt_bias, conv_qkv, ba,
        state_indices_dev, ssm_slot_map_dev, accepted_dev, active_batch_size_dev,
        max_batch_size, steps, snap_base_slot, snap_batch_stride, midpoint_step,
        conv_qkv_stride, ba_stride, ssm_state.slot_stride,
        scale, use_qk_l2norm);
    Q4_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_rollback_recompute_ksteps_all_layers(
    float* const* ssm_state_ptrs_dev,
    const __nv_bfloat16* const* a_log_ptrs_dev,
    const __nv_bfloat16* const* dt_bias_ptrs_dev,
    const __nv_bfloat16* conv_qkv_all,
    const __nv_bfloat16* ba_all,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    const std::int32_t* active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    cudaStream_t stream) {
    if (max_batch_size <= 0 || steps <= 1) return;
    if (steps > kGdnMaxVerifySteps) {
        throw std::invalid_argument("launch_gdn_ssm_rollback_recompute_ksteps_all_layers: steps > kGdnMaxVerifySteps");
    }
    const dim3 grid(kGdnNumVHeads, kGdnNumLayers, max_batch_size);
    gdn_ssm_rollback_recompute_ksteps_all_layers_kernel<<<grid, dim3(256), 0, stream>>>(
        ssm_state_ptrs_dev, a_log_ptrs_dev, dt_bias_ptrs_dev, conv_qkv_all, ba_all,
        state_indices_dev, ssm_slot_map_dev, accepted_dev, active_batch_size_dev,
        max_batch_size, steps, snap_base_slot, snap_batch_stride, midpoint_step,
        slot_stride, scale, use_qk_l2norm,
        /*cu_seqlens_q_dev=*/nullptr, /*total_tokens=*/0);
    Q4_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_rollback_recompute_ksteps_ragged_all_layers(
    float* const* ssm_state_ptrs_dev,
    const __nv_bfloat16* const* a_log_ptrs_dev,
    const __nv_bfloat16* const* dt_bias_ptrs_dev,
    const __nv_bfloat16* conv_qkv_all,
    const __nv_bfloat16* ba_all,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    const std::int32_t* cu_seqlens_q_dev,
    int batch_size,
    int total_tokens,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    cudaStream_t stream) {
    if (batch_size <= 0 || total_tokens <= 0 || cu_seqlens_q_dev == nullptr) return;
    const dim3 grid(kGdnNumVHeads, kGdnNumLayers, batch_size);
    gdn_ssm_rollback_recompute_ksteps_all_layers_kernel<<<grid, dim3(256), 0, stream>>>(
        ssm_state_ptrs_dev, a_log_ptrs_dev, dt_bias_ptrs_dev, conv_qkv_all, ba_all,
        state_indices_dev, ssm_slot_map_dev, accepted_dev, /*active_batch_size_dev=*/nullptr,
        batch_size, /*steps=*/0, snap_base_slot, snap_batch_stride, midpoint_step,
        slot_stride, scale, use_qk_l2norm,
        cu_seqlens_q_dev, total_tokens);
    Q4_CHECK(cudaGetLastError());
}

void launch_gdn_chunked_prefill(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    GdnRecurrentStateDesc final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    __nv_bfloat16* out_core,
    cudaStream_t stream,
    float scale) {
    if (num_seqs <= 0) return;
    // 无条件分派至寄存器常驻顺序递归核函数（零线程栈帧，零本地显存，可变缓冲区不使用只读缓存，
    // 安全处理 seq_len == 0 与任意长度，支持 CUDA Graph 录制）。
    // B <= 2 时使用 16 路 V 分片 x 128 线程（每序列 512 个线程块）覆盖全部 188 个计算单元；
    // B > 2 时使用 8 路 V 分片 x 256 线程（每序列 256 个线程块）以提高 Q/K/g/beta 的 L1 共享率。
    if (num_seqs <= 2) {
        constexpr int kVSplits = 16;
        launch_gdn_pdl_kernel(
            gdn_recurrent_short_prefill_kernel, dim3(kGdnNumVHeads * kVSplits, num_seqs), dim3(128), 0, stream,
            q, k, v, g, beta, initial_state, final_state.data,
            cu_seqlens, cache_indices, has_initial_state, out_core,
            final_state.slot_stride, scale);
    } else {
        constexpr int kVSplits = 8;
        launch_gdn_pdl_kernel(
            gdn_recurrent_short_prefill_kernel, dim3(kGdnNumVHeads * kVSplits, num_seqs), dim3(256), 0, stream,
            q, k, v, g, beta, initial_state, final_state.data,
            cu_seqlens, cache_indices, has_initial_state, out_core,
            final_state.slot_stride, scale);
    }
}

void launch_gdn_chunked_prefill_cp(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    GdnRecurrentStateDesc final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_chunks,
    const GdnCpWorkspace& cp_ws,
    __nv_bfloat16* out_core,
    cudaStream_t stream,
    float scale) {
    if (num_seqs <= 0 || total_chunks <= 0) return;
    static std::once_flag wide_attr_once;
    std::call_once(wide_attr_once, []() {
        Q4_CHECK(cudaFuncSetAttribute(
            gdn_cp_chunk_local_wide_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kGdnCpLocalWideSmemBytes)));
        Q4_CHECK(cudaFuncSetAttribute(
            gdn_cp_chunk_fixup_wide_kernel<5>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kGdnCpFixupWideSmemBytes)));
        Q4_CHECK(cudaFuncSetAttribute(
            gdn_cp_chunk_fixup_wide_kernel<4>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kGdnCpFixupWideSmemBytes)));
        Q4_CHECK(cudaFuncSetAttribute(
            gdn_cp_chunk_fixup_wide_fused_norm_kernel<5>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kGdnCpFixupWideSmemBytes)));
        Q4_CHECK(cudaFuncSetAttribute(
            gdn_cp_chunk_fixup_wide_fused_norm_kernel<4>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kGdnCpFixupWideSmemBytes)));
    });
    // 第一遍扫描（在 conv1d_prefill_writeback 之后通过提前启动衔接，并提前触发第二遍扫描）：
    // - total_chunks in [7, 11]（224..352 个线程块）：256 线程、每计算单元 2 块，单批最多容纳 376 个线程块。
    // - total_chunks <= 6 or >= 12: 512T 83.25 KiB dynamic SMEM single-pass kBD=128 kernel!
    if (total_chunks >= 7 && total_chunks <= 11) {
        launch_gdn_pdl_kernel(
            gdn_cp_chunk_local_kernel, dim3(kGdnNumVHeads, total_chunks), dim3(256), 0, stream,
            q, k, v, g, beta, cu_seqlens, chunk_offsets, num_seqs,
            cp_ws.G, cp_ws.dH, static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            cp_ws.Q_eff, cp_ws.O_local, scale);
    } else {
        launch_gdn_pdl_kernel(
            gdn_cp_chunk_local_wide_kernel, dim3(kGdnNumVHeads, total_chunks), dim3(512), kGdnCpLocalWideSmemBytes, stream,
            q, k, v, g, beta, cu_seqlens, chunk_offsets, num_seqs,
            cp_ws.G, cp_ws.dH, cp_ws.Q_eff, cp_ws.O_local, scale, static_cast<std::int32_t*>(nullptr));
    }
    // 启用 97.5 KiB 动态共享内存的第二遍扫描（在第一遍后通过提前启动衔接，隐藏 initial_state 读取耗时）
    if (num_seqs <= 3) {
        launch_gdn_pdl_kernel(
            gdn_cp_chunk_fixup_wide_kernel<5>,
            dim3(kGdnNumVHeads, 5, num_seqs), dim3(256), kGdnCpFixupWideSmemBytes, stream,
            cp_ws.G, cp_ws.dH, cp_ws.Q_eff, cp_ws.O_local,
            initial_state, final_state.data,
            cu_seqlens, chunk_offsets, cache_indices, has_initial_state,
            out_core, final_state.slot_stride);
    } else {
        launch_gdn_pdl_kernel(
            gdn_cp_chunk_fixup_wide_kernel<4>,
            dim3(kGdnNumVHeads, 4, num_seqs), dim3(256), kGdnCpFixupWideSmemBytes, stream,
            cp_ws.G, cp_ws.dH, cp_ws.Q_eff, cp_ws.O_local,
            initial_state, final_state.data,
            cu_seqlens, chunk_offsets, cache_indices, has_initial_state,
            out_core, final_state.slot_stride);
    }
}

void launch_gdn_chunked_prefill_cp_fused_norm(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const __nv_bfloat16* z,
    const __nv_bfloat16* norm_weight,
    const float* initial_state,
    GdnRecurrentStateDesc final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_chunks,
    const GdnCpWorkspace& cp_ws,
    __nv_bfloat16* out_core_staging,
    __nv_bfloat16* out_gated,
    cudaStream_t stream,
    std::int64_t z_row_stride,
    float scale,
    float eps) {
    if (num_seqs <= 0 || total_chunks <= 0) return;
    if (z == nullptr || norm_weight == nullptr || out_gated == nullptr) {
        throw std::invalid_argument("launch_gdn_chunked_prefill_cp_fused_norm: null required buffer");
    }
    // 按提前启动链式串联 Pass 1 -> Pass 2（在写回 final_state 前提前放行后续核函数）->
    // 高度并行的 256 位 gdn_out_rmsnorm_gate_varlen_kernel（逐位一致，支持 CUDA Graph，无主机同步）。
    launch_gdn_chunked_prefill_cp(
        q, k, v, g, beta, initial_state, final_state,
        cu_seqlens, chunk_offsets, cache_indices, has_initial_state,
        num_seqs, total_chunks, cp_ws, out_core_staging, stream, scale);
    const int max_tokens = total_chunks * kGdnChunkSize;
    constexpr int kRowsPerBlock = 16;
    const int max_rows = max_tokens * kGdnNumVHeads;
    const dim3 grid((max_rows + kRowsPerBlock - 1) / kRowsPerBlock);
    launch_gdn_pdl_kernel(
        gdn_out_rmsnorm_gate_varlen_kernel, grid, dim3(kRowsPerBlock * 8), 0, stream,
        out_core_staging, z, norm_weight, out_gated, cu_seqlens, num_seqs, z_row_stride, eps);
}

void launch_gdn_out_rmsnorm_gate(
    const __nv_bfloat16* core,
    const __nv_bfloat16* z,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out,
    int num_tokens,
    cudaStream_t stream,
    std::int64_t z_row_stride,
    float eps) {
    if (num_tokens <= 0) return;
    const int rows_per_block = (num_tokens <= 8) ? 8 : 16;
    const int total_rows = num_tokens * kGdnNumVHeads;
    const dim3 grid((total_rows + rows_per_block - 1) / rows_per_block);
    launch_gdn_pdl_kernel(
        gdn_out_rmsnorm_gate_kernel, grid, dim3(rows_per_block * 8), 0, stream,
        core, z, norm_weight, out, num_tokens, z_row_stride, eps);
}

void launch_gdn_decode_core_fused(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnConvStateDesc conv_state,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* scratch_conv_qkv,
    const GdnDecodeFusedScratch& fused_scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream) {
    if (batch_size <= 0) return;
    launch_gdn_conv1d_decode(
        qkvz, weights.conv_weight, conv_state, state_indices,
        scratch_conv_qkv, batch_size, stream, kGdnQkvzDim);
    launch_gdn_recurrent_decode_fused_norm(
        scratch_conv_qkv, qkvz + kGdnConvDim, ba, weights,
        ssm_state, state_indices, fused_scratch, out_gated,
        batch_size, stream, kGdnQkvzDim, kGdnBaDim, kGdnScale, kGdnNormEps,
        /*use_qk_l2norm=*/true, /*pdl_wait=*/true);
}

void launch_gdn_prefill_core(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnConvStateDesc conv_state,
    const float* initial_ssm_state,
    GdnRecurrentStateDesc final_ssm_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_tokens,
    const GdnPrefillWorkspace& ws,
    __nv_bfloat16* out_gated,
    cudaStream_t stream) {
    if (num_seqs <= 0 || total_tokens <= 0) return;
    launch_gdn_conv1d_prefill(
        qkvz, ba, weights, conv_state, cu_seqlens, cache_indices,
        has_initial_state, num_seqs, ws, stream, kGdnQkvzDim, kGdnBaDim);
    launch_gdn_chunked_prefill(
        ws.q, ws.k, ws.v, ws.g, ws.beta, initial_ssm_state, final_ssm_state,
        cu_seqlens, cache_indices, has_initial_state, num_seqs, ws.core,
        stream, kGdnScale);
    launch_gdn_out_rmsnorm_gate(
        ws.core, qkvz + kGdnConvDim, weights.norm_weight,
        out_gated, total_tokens, stream, kGdnQkvzDim, kGdnNormEps);
}

} // namespace q4::engine
