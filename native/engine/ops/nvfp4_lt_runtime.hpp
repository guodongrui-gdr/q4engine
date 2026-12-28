#pragma once

// =============================================================================
// Internal shared primitives, cuBLASLt handle runtime, and cross-file host
// dispatch declarations for the split SM120 Blackwell NVFP4 source files:
//   - nvfp4_w4a16_fp16mma.cu  (SM120a guarded FP16-MMA W4A16, M=17..64)
//   - nvfp4_mxf4_smallm.cu    (SM120a native mxf4nvf4 small-M W4A4 & fused MLP)
//   - nvfp4_w4a16.cu          (W4A16 GEMV/TC, SwiGLU->BF16, embed, lm_head,
//                              shared cuBLASLt handle cache)
//   - nvfp4_w4a4.cu           (128x4 SF swizzle, quantizers, W4A4 cuBLASLt/MLP)
//
// All device helpers here are `__device__ __forceinline__` so CUDA separable
// compilation (`-rdc=true`) is NOT required.
// =============================================================================

#include "engine/ops/cublas_lt_runtime.hpp"
#include "engine/ops/nvfp4_gemm.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace q4::engine::nvfp4_detail {

inline constexpr int kW4A16Fp16MmaMinM = 17;
inline constexpr int kW4A16Fp16MmaMaxM = 64;
inline constexpr int kMxf4SmallmMaxM = 32;

inline bool ptr_aligned(const void* ptr, size_t alignment) noexcept {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_pdl_kernel(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl_attr,
    Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (enable_pdl_attr) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, fn, args...);
}

#ifdef __CUDACC__

using q4::engine::cvt_e4m3_to_f32_dev;
using q4::engine::ld_el_v8;
using q4::engine::mma_m16n8k16_bf16_f32;
using q4::engine::mma_m16n8k16_f16_f32;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM120_FAMILY)
__device__ __forceinline__ void unpack_nvfp4_u32_to_h2x4(
    uint32_t w, uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3) {
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w));
}

__device__ __forceinline__ void dequant_nvfp4_u32_to_f16x8(
    uint32_t w, uint32_t scale_h2,
    uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3) {
    unpack_nvfp4_u32_to_h2x4(w, h0, h1, h2, h3);
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h0) : "r"(scale_h2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h1) : "r"(scale_h2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h2) : "r"(scale_h2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h3) : "r"(scale_h2));
}
#endif

#endif // __CUDACC__

// -----------------------------------------------------------------------------
// Shared per-device cuBLASLt handle (lock-free fast path in cublas_lt_runtime.hpp).
// Reused across BF16 GEMM, NVFP4 W4A16 prefill, and NVFP4 W4A4 cuBLASLt.
// -----------------------------------------------------------------------------
inline cublasLtHandle_t get_or_create_nvfp4_lt_handle(int device, bool allow_create = true) noexcept {
    return ::q4::engine::get_shared_cublas_lt_handle(device, allow_create);
}

// -----------------------------------------------------------------------------
// Cross-file host entry points defined in nvfp4_w4a16_fp16mma.cu
// -----------------------------------------------------------------------------
bool w4a16_fp16mma_is_supported(cudaStream_t stream = nullptr) noexcept;

bool launch_w4a16_fp16mma_gemm(
    const __nv_bfloat16* x_bf16,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y_bf16,
    int m,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = false,
    int num_sms = kSm120DefaultSms);

// -----------------------------------------------------------------------------
// Cross-file host entry points defined in nvfp4_mxf4_smallm.cu
// -----------------------------------------------------------------------------
bool mxf4_smallm_is_supported(cudaStream_t stream = nullptr) noexcept;

bool launch_mxf4_smallm_gemm(
    const uint8_t* x_fp4,
    const uint8_t* x_sf,
    bool x_sf_swizzled,
    const float* x_gscale_dev,
    float x_static_scale,
    Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w,
    bool use_w_swizzled_sf,
    __nv_bfloat16* y_bf16,
    int m,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = false);

bool launch_mxf4_smallm_fused_gate_up_swiglu_bf16(
    const uint8_t* x_fp4,
    const uint8_t* x_sf,
    bool x_sf_swizzled,
    const float* x_gscale_dev,
    float x_static_scale,
    Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w_gate_up,
    bool use_w_swizzled_sf,
    __nv_bfloat16* out_bf16,
    int m,
    cudaStream_t stream,
    bool bf16_round_before_swiglu = true,
    bool pdl_wait = false,
    bool pdl_trigger = false);

bool launch_mxf4_smallm_mlp_fused(
    const uint8_t* x_fp4,
    const uint8_t* x_sf,
    bool x_sf_swizzled,
    const float* x_gscale_dev,
    float x_static_scale,
    Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w_gate_up,
    const Nvfp4WeightView& w_down,
    bool use_w_swizzled_sf,
    __nv_bfloat16* y_bf16,
    int m,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool bf16_round_before_swiglu = true,
    bool pdl_wait = false,
    bool pdl_trigger = false);

} // namespace q4::engine::nvfp4_detail
