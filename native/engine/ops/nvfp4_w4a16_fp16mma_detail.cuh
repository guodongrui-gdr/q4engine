#pragma once

#include "engine/ops/nvfp4_gemm.hpp"
#include "engine/ops/nvfp4_lt_runtime.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Include at file scope. W and its block-16 scales are both row-major.
namespace q4::engine::nvfp4_detail {

namespace w4a16_fp16mma_impl {

using BF = __nv_bfloat16;
using U = uint32_t;

struct Plan {
    int rows, stride, groups, wk, split;

    constexpr size_t packed_end() const {
        return size_t(rows) * (sizeof(int) + size_t(stride) * sizeof(BF));
    }
};

// Keep the reference BF16-path K-stripe order, including its change from four to
// two stripes on wide projections when four planes exceed 32 MiB.
// With split-K, each warp writes its own plane for an ordered final sum.
inline constexpr Plan plan(int m, int n, int k, int max_split) {
    constexpr size_t budget = 32u << 20;
    const size_t plane = size_t(n) * m * sizeof(float);
    const bool long_k = k >= 16384;
    const bool wide = n >= 16384;
    const int stripes = m <= 32 ? (long_k ? 8 : wide ? 6 : 4)
                                : (plane * 4 > budget ? 2 : 4);
    Plan c{(m + 31) & ~31, (k + 255) & ~255, 1, stripes, 1};
    // Small short-K tiles can reduce locally. For wider outputs keep
    // the same local reduction if scratch would exceed the budget.
    if (k < 1024 || (m <= 32 && !wide && !long_k) || c.packed_end() + plane * stripes > budget)
        return c;
    const int target = long_k ? stripes/2 : m <= 32 ? 3 : wide ? 2 : 4;
    c.split = std::min(target, max_split);
    while (stripes % c.split) --c.split;
    c.wk = stripes / c.split;
    if (c.split > 1) {
        const int groups = m <= 32 ? (k >= 32768 ? 2 : 1)
                                  : wide || long_k ? (c.wk == 1 ? 1 : 2) : 4;
        if (n % (16 * groups) == 0) c.groups = groups;
    }
    return c;
}

struct Args {
    const BF* x;
    const U *w, *sf;
    BF* y;
    float* partial;
    U* packed;
    int* shifts;
    int m, n, k, stride, wk, groups, split;
    float alpha;
    bool wait, trigger;
};

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
constexpr int kPackThreads = 1024;
constexpr U kMask = 0xffffffffu;
constexpr int kFallback = 256;

// For a normal BF16, the low bit is at exponent e-7. With e >= -17
// all eight bits survive even in a subnormal half. Keep amax <= 2^14.
// A nonzero BF16 subnormal or an incompatible span takes the raw path.
__device__ __forceinline__ int shift_for(U lo, U hi) {
    if (!hi) return 0;
    if (lo < 128 || hi >= 0x7f80) return kFallback;
    const int lower = -17 - (int(lo >> 7) - 127);
    const int upper = 14 - (int(hi >> 7) - 127 + int((hi & 127) != 0));
    return lower > upper ? kFallback : min(upper, max(0, lower));
}

__device__ __forceinline__ float pow2i(int shift) {
    return __int_as_float((127 + shift) << 23);
}

struct alignas(32) Vec { U u[8]; };

__device__ __forceinline__ Vec read_x(const void* ptr) {
    Vec a;
    uint4 lo, hi;
    ld_el_v8(ptr, lo, hi);
    a.u[0] = lo.x; a.u[1] = lo.y; a.u[2] = lo.z; a.u[3] = lo.w;
    a.u[4] = hi.x; a.u[5] = hi.y; a.u[6] = hi.z; a.u[7] = hi.w;
    return a;
}

// One warp reads 8 rows x 4 lanes x 16 halves in a contiguous 1 KiB.
__device__ __forceinline__ size_t offset(int row, int stride, int i, int b) {
    return size_t(row / 8) * stride * 4 + size_t(i / 4) * 1024 + b * 256 + row % 8 * 32 + i % 4 * 8;
}

__device__ __forceinline__ void pack_row(const Args& p) {
    __shared__ U minima[32], maxima[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    if (p.wait) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
    U lo = 0x7fff, hi = 0;
    const BF* src = p.x + size_t(min(r, p.m - 1)) * p.k;
    for (int i = tid; i < p.k / 8; i += blockDim.x) {
        uint4 data = reinterpret_cast<const uint4*>(src)[i];
        U values[] = {data.x, data.y, data.z, data.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            U a = values[j] & 32767, b = (values[j] >> 16) & 32767;
            lo = min(lo, min(a ? a : 32767u, b ? b : 32767u));
            hi = max(hi, max(a, b));
        }
    }
    lo = __reduce_min_sync(kMask, lo);
    hi = __reduce_max_sync(kMask, hi);
    if (!lane) {
        minima[tid / 32] = lo;
        maxima[tid / 32] = hi;
    }
    __syncthreads();
    lo = __reduce_min_sync(kMask, lane < int(blockDim.x / 32) ? minima[lane] : 32767u);
    hi = __reduce_max_sync(kMask, lane < int(blockDim.x / 32) ? maxima[lane] : 0u);
    const int shift = shift_for(lo, hi);
    if (!tid) p.shifts[r] = shift;
    cudaTriggerProgrammaticLaunchCompletion();
    if (shift == kFallback) return;
    const float scale = pow2i(shift);
    for (int i = tid; i < p.stride / 16; i += blockDim.x) {
        Vec v{};
        if (i < p.k / 16) {
            v = read_x(src + i * 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float a = __uint_as_float(v.u[j] << 16);
                float b = __uint_as_float(v.u[j] & 0xffff0000u);
                asm("cvt.rn.f16x2.f32 %0,%2,%1;" : "=r"(v.u[j]) : "f"(a * scale), "f"(b * scale));
            }
        }
        *reinterpret_cast<Vec*>(p.packed + offset(r, p.stride, i / 4, i % 4)) = v;
    }
}

struct Weight { U u[8], sf; };

__device__ __forceinline__ Weight fetch(const Args& p, int col, int i) {
    Weight w;
    auto& v = w.u;
    const size_t j = size_t(col) * (p.k / 64) + min(i, p.k / 64 - 1);
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::128B.v8.u32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]),"=r"(v[4]),"=r"(v[5]),"=r"(v[6]),"=r"(v[7])
        : "l"(p.w + j * 8));
    asm volatile("ld.global.cs.u32 %0,[%1];" : "=r"(w.sf) : "l"(p.sf + j));
    return w;
}

__device__ __forceinline__ void dequant(U v, U s, U* out) {
    dequant_nvfp4_u32_to_f16x8(v, s, out[0], out[1], out[2], out[3]);
}

template<bool Raw>
__device__ __forceinline__ void mma(float4& d, U a, U b, U c, U e, U x, U y) {
    if constexpr (Raw) {
        mma_m16n8k16_bf16_f32(d.x, d.y, d.z, d.w, a, b, c, e, x, y);
    } else {
        mma_m16n8k16_f16_f32(d.x, d.y, d.z, d.w, a, b, c, e, x, y);
    }
}

// Undo the exact power of two only after the last FP32 addition. Use a
// wider exponent for extreme scales to avoid intermediate overflow.
__device__ __forceinline__ __nv_bfloat162 output(float2 v, int shift, float alpha) {
    const float inv = pow2i(-shift);
    if (shift < -64 || shift > 64) {
        const double factor = double(inv) * alpha;
        return __floats2bfloat162_rn(float(v.x * factor), float(v.y * factor));
    }
    return __floats2bfloat162_rn(v.x * inv * alpha, v.y * inv * alpha);
}

// Lane 4*g+t owns 64 consecutive K values. Apply the same permutation
// to X and W. Each warp computes 16*R rows by 16 output columns.
template<bool Raw, int R>
__device__ __forceinline__ void consume(const Args& p, int i,
                                       const Weight (&w)[2], float4 (&d)[R][2]) {
    U sf[2][4];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            U pair;
            asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(pair) : "h"(uint16_t(w[j].sf >> (16 * l))));
            sf[j][2*l] = __byte_perm(pair, pair, 0x1010);
            sf[j][2*l+1] = __byte_perm(pair, pair, 0x3232);
        }
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        Vec we[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            dequant(w[j].u[2*b], sf[j][b], we[j].u);
            dequant(w[j].u[2*b+1], sf[j][b], we[j].u + 4);
            if constexpr (Raw) {
                #pragma unroll
                for (int a = 0; a < 8; ++a) {
                    U v = we[j].u[a];
                    float x = __half2float(__ushort_as_half(v));
                    float y = __half2float(__ushort_as_half(v >> 16));
                    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(we[j].u[a]) : "f"(x), "f"(y));
                }
            }
        }
        #pragma unroll
        for (int h = 0; h < R; ++h) {
            Vec x[2]{};
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                int r = 16*h + threadIdx.x/4 + 8*l;
                if constexpr (Raw) {
                    if (r < p.m && i < p.k/64)
                        x[l] = read_x(p.x + size_t(r)*p.k + i*64 + b*16);
                } else {
                    x[l] = read_x(p.packed + offset(r, p.stride, i, b));
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int a = 0; a < 8; a += 2)
                    mma<Raw>(d[h][j], x[0].u[a], x[1].u[a], x[0].u[a+1], x[1].u[a+1],
                             we[j].u[a], we[j].u[a+1]);
            }
        }
    }
}

template<int R>
__device__ __forceinline__ void compute(const Args& p) {
    extern __shared__ float2 sums[];
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    const int group = threadIdx.z, z = threadIdx.y, warp = group*p.wk + z;
    const int col = (blockIdx.x*p.groups + group)*16;
    const int step = p.split*p.wk, end = p.stride/256;
    int q = blockIdx.y*p.wk + z;
    Weight w[2]{};
    if (q < end) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) w[j] = fetch(p, col + 8*j + g, q*4 + t);
    }
    cudaGridDependencySynchronize();
    asm volatile("" ::: "memory");
    bool bad = false;
    #pragma unroll
    for (int a = 0; a < R/2; ++a) bad |= p.shifts[lane + 32*a] == kFallback;
    const bool raw = __any_sync(kMask, bad);
    float4 d[R][2]{};
    #pragma unroll 1
    for (; q < end; q += step) {
        Weight next[2]{};
        if (q + step < end) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) next[j] = fetch(p, col + 8*j + g, (q + step)*4 + t);
        }
        if (raw) consume<true>(p, q*4 + t, w, d);
        else consume<false>(p, q*4 + t, w, d);
        #pragma unroll
        for (int j = 0; j < 2; ++j) w[j] = next[j];
    }
    if (p.trigger || p.split > 1) cudaTriggerProgrammaticLaunchCompletion();
    if (p.split > 1) {
        const int plane = blockIdx.y*p.wk + z;
        float2* dst = reinterpret_cast<float2*>(p.partial) + plane*p.m*(p.n/2);
        #pragma unroll
        for (int h = 0; h < R; ++h) {
            const int r = 16*h + g;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int pos = r*(p.n/2) + col/2 + j*4 + t;
                const float4 a = d[h][j];
                if (r < p.m) dst[pos] = make_float2(a.x, a.y);
                if (r + 8 < p.m) dst[pos + 4*p.n] = make_float2(a.z, a.w);
            }
        }
        return;
    }
    constexpr int count = R*16*8;
    #pragma unroll
    for (int h = 0; h < R; ++h) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int pos = warp*count + (16*h + g)*8 + j*4 + t;
            float4 a = d[h][j];
            sums[pos] = make_float2(a.x, a.y);
            sums[pos + 64] = make_float2(a.z, a.w);
        }
    }
    __syncthreads();
    for (int a = z*32 + lane; a < count; a += p.wk*32) {
        const int r = a/8;
        if (r >= p.m) continue;
        float2 v{};
        for (int k = 0; k < p.wk; ++k) {
            float2 u = sums[(group*p.wk + k)*count + a];
            v.x += u.x;
            v.y += u.y;
        }
        const size_t idx = size_t(r)*p.n + col + 2*(a%8);
        *reinterpret_cast<__nv_bfloat162*>(p.y + idx) = output(v, raw ? 0 : p.shifts[r], p.alpha);
    }
}
#else
// Generic sm_120 has the same binaryVersion. Give its inert pack kernel
// a distinct launch bound that the host can inspect during stream capture.
constexpr int kPackThreads = 32;
#endif

static __global__ void __launch_bounds__(kPackThreads) pack(Args p) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    pack_row(p);
#else
    (void)p;
#endif
}

template<int R>
static __global__ void __maxnreg__(R == 2 ? 160 : 255) tensor(Args p) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    compute<R>(p);
#else
    (void)p;
#endif
}

static __global__ void finish(Args p) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    cudaGridDependencySynchronize();
    asm volatile("" ::: "memory");
    if (p.trigger) cudaTriggerProgrammaticLaunchCompletion();
    const int i = blockIdx.x*blockDim.x + threadIdx.x, size = p.m*p.n/2;
    // Split-K always covers exactly one M tile. All warps must vote before
    // inactive lanes in the final block leave.
    const int lane = threadIdx.x % 32;
    bool bad = p.shifts[lane] == kFallback;
    if (p.m > 32) bad |= p.shifts[lane + 32] == kFallback;
    const bool raw = __any_sync(kMask, bad);
    if (i >= size) return;
    float2 v{};
    for (int j = 0; j < p.split*p.wk; ++j) {
        auto u = reinterpret_cast<const float2*>(p.partial)[j*size + i];
        v.x += u.x;
        v.y += u.y;
    }
    reinterpret_cast<__nv_bfloat162*>(p.y)[i] = output(v, raw ? 0 : p.shifts[i/(p.n/2)], p.alpha);
#else
    (void)p;
#endif
}

using nvfp4_detail::ptr_aligned;
using Kernel = void (*)(Args);

inline bool launch(Kernel kernel, dim3 grid, dim3 block, int bytes,
                   cudaStream_t stream, const Args& p) {
    return launch_pdl_kernel(kernel, grid, block, static_cast<size_t>(bytes),
                             stream, p.wait, p) == cudaSuccess;
}

} // namespace w4a16_fp16mma_impl

// The default covers the full launch plan. Each inter-CTA split can
// hold multiple independent warp partials. A cap of 1 sizes pack-only scratch.
inline constexpr size_t w4a16_fp16mma_workspace_bytes(
    int m, int n, int k, int max_split_k = 4) noexcept {
    if (m < kW4A16Fp16MmaMinM || m > kW4A16Fp16MmaMaxM || n < 32 || n % 16 ||
        k < 64 || k % 64 || k > INT_MAX - 255 || max_split_k < 1) return 0;
    const auto config = w4a16_fp16mma_impl::plan(m, n, k, max_split_k);
    return config.packed_end() + (config.split > 1 ? size_t(m)*n*config.split*config.wk*sizeof(float) : 0);
}

bool w4a16_fp16mma_is_supported(cudaStream_t stream) noexcept {
    (void)stream;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool available = false;
    if (device != cached_device) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, w4a16_fp16mma_impl::pack) != cudaSuccess) return false;
        available = attr.maxThreadsPerBlock == 1024;
        cached_device = device;
    }
    return available;
}

// 32-byte X, W and workspace alignment. SF and Y use 4-byte accesses.
// A single incompatible row switches the entire M tile to BF16 MMA.
bool launch_w4a16_fp16mma_gemm(
    const __nv_bfloat16* x_bf16, const Nvfp4WeightView& w, __nv_bfloat16* y_bf16,
    int m, void* workspace, size_t workspace_bytes, cudaStream_t stream,
    bool pdl_wait, bool pdl_trigger, int num_sms) {
    using namespace w4a16_fp16mma_impl;
    (void)num_sms;
    if (w.rows > INT_MAX || w.cols > INT_MAX || !ptr_aligned(x_bf16, 32) || !ptr_aligned(w.data, 32) ||
        !ptr_aligned(w.scale, 4) || !ptr_aligned(y_bf16, 4) || !ptr_aligned(workspace, 32)) return false;
    const int n = int(w.rows), k = int(w.cols);
    const size_t need = w4a16_fp16mma_workspace_bytes(m, n, k);
    if (!need || workspace_bytes < need || !w4a16_fp16mma_is_supported(stream)) return false;

    const Plan c = plan(m, n, k, 4);
    auto* base = static_cast<uint8_t*>(workspace);
    Args p{};
    p.w = reinterpret_cast<const U*>(w.data);
    p.sf = reinterpret_cast<const U*>(w.scale);
    p.shifts = reinterpret_cast<int*>(base);
    p.packed = reinterpret_cast<U*>(base + c.rows*sizeof(int));
    p.partial = reinterpret_cast<float*>(base + c.packed_end());
    p.n = n;
    p.k = k;
    p.alpha = w.weight_scale_2;
    p.stride = c.stride;
    p.wk = c.wk;
    p.groups = c.groups;
    p.split = c.split;
    p.x = x_bf16;
    p.y = y_bf16;
    p.m = m;
    p.wait = pdl_wait;
    p.trigger = pdl_trigger;
    if (!launch(pack, dim3(c.rows), dim3(k > 8192 ? 1024 : 512), 0, stream, p)) return false;
    p.wait = true;
    const int smem = c.split > 1 ? 0 : c.groups*c.wk*c.rows*16*sizeof(float);
    if (!launch(c.rows == 32 ? tensor<2> : tensor<4>, dim3(n/(16*c.groups), c.split),
                dim3(32, c.wk, c.groups), smem, stream, p)) return false;
    return c.split == 1 || launch(finish, dim3((m*n + 255)/256), dim3(128), 0, stream, p);
}

} // namespace q4::engine::nvfp4_detail
