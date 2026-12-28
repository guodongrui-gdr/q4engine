#pragma once

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

#include "cuda.hpp"
#include "engine/core/cuda_device.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace q4::engine {

// Per-device cached SM count query (safe during CUDA Graph capture; lock-free fast path).
// Coordinates with engine/core/cuda_device.hpp (`get_device_profile`) on cold miss.
inline int q4_get_device_sm_count_for(int dev, int fallback = 188) noexcept {
    constexpr int kMaxCachedDevices = 32;
    static std::array<std::atomic<int>, kMaxCachedDevices> cache{};
    if (dev >= 0 && dev < kMaxCachedDevices) {
        const int cached = cache[static_cast<size_t>(dev)].load(std::memory_order_relaxed);
        if (cached > 0) {
            return cached;
        }
    }
    if (is_cuda_visible_devices_empty()) {
        return (fallback > 0) ? fallback : 188;
    }
    const DeviceProfile prof = get_device_profile(dev);
    if (prof.valid && prof.sm_count > 0) {
        if (dev >= 0 && dev < kMaxCachedDevices) {
            cache[static_cast<size_t>(dev)].store(prof.sm_count, std::memory_order_relaxed);
        }
        return prof.sm_count;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sms > 0) {
        if (dev >= 0 && dev < kMaxCachedDevices) {
            cache[static_cast<size_t>(dev)].store(sms, std::memory_order_relaxed);
        }
        return sms;
    }
    return (fallback > 0) ? fallback : 188;
}

inline int q4_get_device_sm_count(int fallback = 188) noexcept {
    if (is_cuda_visible_devices_empty()) {
        return (fallback > 0) ? fallback : 188;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return (fallback > 0) ? fallback : 188;
    }
    return q4_get_device_sm_count_for(dev, fallback);
}

// Host launcher for SM90+/SM120 Programmatic Dependent Launch (PDL) kernels.
template <typename KernelFn, typename... Args>
inline void launch_pdl_kernel_ex(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    Q4_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

#if defined(__CUDACC__)

// SM90+/SM120 Programmatic Dependent Launch (PDL) device primitives.
__device__ __forceinline__ void pdl_wait_primary() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger_launch() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Warp-wide butterfly reductions (full-mask 32-lane).
__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// Strict IEEE FP32 accumulation BF16 Tensor Core MMA (16x8x16, TF32:0).
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Strict IEEE FP32 accumulation FP16 Tensor Core MMA (16x8x16, TF32:0).
__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Coherent L1::evict_last 256-bit global load for hot activation rows (32B aligned).
// Marked volatile so ptxas never hoists loads above cudaGridDependencySynchronize().
__device__ __forceinline__ void ld_el_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_last.v8.u32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Exact FP8 E4M3FN byte -> FP32 scalar conversion via SM89+/SM120 PTX.
__device__ __forceinline__ float cvt_e4m3_to_f32_dev(uint8_t b) {
    const uint16_t h_in = static_cast<uint16_t>(b);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(h_in));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
}

// SM80+/SM120 shared-memory matrix load (4x 8x8 b16 tiles).
__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    ldmatrix_x4_b16(r0, r1, r2, r3, addr);
}

#endif // defined(__CUDACC__)

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
