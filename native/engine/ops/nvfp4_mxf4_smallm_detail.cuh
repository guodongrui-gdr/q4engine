#pragma once

#include "engine/ops/nvfp4_gemm.hpp"
#include "engine/ops/nvfp4_lt_runtime.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Include at file scope. Inputs are packed row-major E2M1 with one UE4M3
// scale per 16 elements. The optional device alpha is sampled at execution
// time, before the BF16 conversion (including DynamicPerToken).
namespace q4::engine::nvfp4_detail {

// Upper bound for FP32 partials. A single split writes directly to BF16.
inline constexpr size_t mxf4_smallm_workspace_bytes(int m, int n, int max_split_k = 4) noexcept {
    return m > 0 && n > 0 && max_split_k > 1
        ? size_t(m) * n * max_split_k * sizeof(float) : 0;
}

namespace mxf4_smallm_impl {

using BF = __nv_bfloat16;
using U = uint32_t;

enum class Load { Shuffle, Hint128, Pipeline, MatrixW, MatrixX, MatrixBoth };

struct Args {
    const U *x, *xs, *w, *ws;
    const float* scale;
    float alpha;  // weight_scale_2, premultiplied by the activation scale if supplied on host
    int m, n, k;
    bool per_token, xsw, wsw, wait, trigger;
    BF* y;
    uint8_t *packed, *sf;
    float down_scale;
    bool round;
    float* partial;
    int warps_k;
    bool contiguous;
};

struct alignas(16) Frag {
    float a, b, c, d;
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)

constexpr unsigned kMask = 0xffffffffu;

__device__ __forceinline__ float row_alpha(const Args& p, int r) {
    return p.scale ? p.scale[p.per_token ? r : 0] * p.alpha : p.alpha;
}

// Four FP8 factors are consumed together. Separate the row base from the
// step along K so the layout decision stays out of the K loop.
__device__ __forceinline__ size_t sf_word(int r, int word, int k, bool sw) {
    const unsigned stride = unsigned(k) >> 6;
    const size_t row = sw ? size_t(r & ~127) * stride + (r & 31) * 4 + ((r >> 5) & 3)
                          : size_t(r) * stride;
    return row + size_t(word) * (sw ? 128 : 1);
}

__device__ __forceinline__ U x_word(int r, int word, int k, bool sw) {
    const U row = sw ? (r & 31) * 4 + (r >> 5) : U(r) * (U(k) >> 6);
    return row + U(word) * (sw ? 128 : 1);
}

__device__ __forceinline__ void store_pair(BF* dst, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ uint8_t block_scale(float mx, float scale, float& inv) {
    const float s = mx > 0 ? fminf(kNvfp8E4M3MaxVal,
        fmaxf(kNvfp4MinBlockScale, mx / (kNvfp4MaxVal * scale))) : 0.f;
    uint16_t code;
    U h;
    float decoded;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(code) : "f"(s), "f"(0.f));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(code));
    asm("cvt.f32.f16 %0, %1;" : "=f"(decoded) : "h"(uint16_t(h)));
    inv = code ? 1.f / (decoded * scale) : 0.f;
    return uint8_t(code);
}

// Each four-lane group owns one block of 16 output channels. Even invalid rows
// participate in the shuffles. Only the live rows access activation scales.
__device__ __forceinline__ void fuse(const Args& p, int r, int col, int t,
                                     float4 gate, float4 up) {
    const int width = p.n / 2;
    const float alpha = row_alpha(p, min(r, p.m - 1));
    float v[] = {gate.x, gate.y, gate.z, gate.w};
    float u[] = {up.x, up.y, up.z, up.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i] * alpha, b = u[i] * alpha;
        if (p.round) {
            a = float(BF(a));
            b = float(BF(b));
        }
        v[i] = (a / (1.f + expf(-a))) * b;
    }
    if (p.y) {
        if (r < p.m) {
            BF* dst = p.y + size_t(r) * width + col + 2 * t;
            store_pair(dst, v[0], v[1]);
            store_pair(dst + 8, v[2], v[3]);
        }
        return;
    }
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    mx = fmaxf(mx, __shfl_xor_sync(kMask, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(kMask, mx, 2));
    if (r < p.m) {
        float inv;
        const uint8_t code = block_scale(mx, p.down_scale, inv);
        uint16_t pairs;
        asm("{ .reg .b8 x,y; cvt.rn.satfinite.e2m1x2.f32 x,%2,%1;"
            "cvt.rn.satfinite.e2m1x2.f32 y,%4,%3; mov.b16 %0,{x,y}; }"
            : "=h"(pairs) : "f"(v[0]*inv), "f"(v[1]*inv), "f"(v[2]*inv), "f"(v[3]*inv));
        auto* dst = p.packed + size_t(r) * (width / 2) + col / 2 + t;
        dst[0] = uint8_t(pairs);
        dst[4] = uint8_t(pairs >> 8);
        if (!t) p.sf[size_t(r) * (width / 16) + col / 16] = code;
    }
}

// A selects a pair of lanes, B selects one lane. Each lane supplies four UE4M3 scales.
template<int S>
__device__ __forceinline__ void mma(Frag& d, U a, U b, U c, U e, U w0, U w1, U sa, U sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,%11},%12,{0,%13};"
        : "+f"(d.a), "+f"(d.b), "+f"(d.c), "+f"(d.d)
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(w0), "r"(w1),
          "r"(sa), "n"(S & 1), "r"(sb), "n"(S));
}

struct Block { U v[8], sf; };

template<int T, bool Fused, Load L>
__device__ __forceinline__ void fetch(const Args& p, Block (&b)[T], int col, int g, int t, int q) {
    #pragma unroll
    for (int j = 0; j < T; ++j) {
        const int n = col + g + (Fused ? (j % 2) * 8 + (j / 2) * (p.n / 2) : j * 8);
        const U* ptr = p.w + size_t(n) * (p.k / 8) + q * 32 + t * 8;
        auto& v = b[j].v;
#define Q4_MXF4_LOAD_W(hint) \
        asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first." hint "v8.u32 " \
                     "{%0,%1,%2,%3,%4,%5,%6,%7},[%8];" \
            : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), \
              "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(ptr))
        if constexpr (L == Load::Hint128) {
            Q4_MXF4_LOAD_W("L2::128B.");
        } else {
            Q4_MXF4_LOAD_W("");
        }
#undef Q4_MXF4_LOAD_W
        b[j].sf = p.ws[sf_word(n, q * 4 + t, p.k, p.wsw)];
    }
}

// XOR the row into the shared-memory column to avoid bank conflicts on both
// STS.128 and LDSM. Each warp reuses its own 1 KiB for all operands.
__device__ __forceinline__ void matrix_transpose(Block& b, int g, int t) {
    extern __shared__ Frag scratch[];
    auto* tmp = reinterpret_cast<uint4*>(scratch) + (threadIdx.x / 32) * 64;
    const int lane = threadIdx.x % 32, row = lane % 8;
    const int src = 4*g + (t ^ (g/2)), dst = 4*row + ((lane/8) ^ (row/2));
    tmp[src] = make_uint4(b.v[0], b.v[1], b.v[2], b.v[3]);
    tmp[src + 32] = make_uint4(b.v[4], b.v[5], b.v[6], b.v[7]);
    __syncwarp();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        U addr = __cvta_generic_to_shared(tmp + dst + h*32);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(b.v[4*h]), "=r"(b.v[4*h+1]), "=r"(b.v[4*h+2]), "=r"(b.v[4*h+3])
            : "r"(addr) : "memory");
    }
    __syncwarp();
}

__device__ __forceinline__ void shuffle_transpose(Block& b, int t) {
    #pragma unroll
    for (int bit = 1; bit <= 2; bit *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!(i & bit)) {
                const U a = b.v[i], c = b.v[i | bit];
                const U x = __shfl_xor_sync(kMask, (t & bit) ? a : c, bit);
                b.v[i] = (t & bit) ? x : a;
                b.v[i | bit] = (t & bit) ? c : x;
            }
        }
    }
}

__device__ __forceinline__ void fetch_x(Block& a, const U* ptr) {
    uint4 lo, hi;
    ld_el_v8(ptr, lo, hi);
    a.v[0] = lo.x; a.v[1] = lo.y; a.v[2] = lo.z; a.v[3] = lo.w;
    a.v[4] = hi.x; a.v[5] = hi.y; a.v[6] = hi.z; a.v[7] = hi.w;
}

template<int S, int T>
__device__ __forceinline__ void step(Frag (&d)[T], const Block (&w)[T],
                                     U a, U b, U c, U e, U sa) {
    #pragma unroll
    for (int j = 0; j < T; ++j)
        mma<S>(d[j], a, b, c, e, w[j].v[S], w[j].v[S+4], sa, w[j].sf);
}

template<int S, int T, int R>
__device__ __forceinline__ void scalar_step(const Args& p, const Block (&w)[T], Frag (&d)[R][T],
                                            int g, int t, int q) {
    #pragma unroll
    for (int h = 0; h < R; ++h) {
        const int r0 = min(h*16 + g, p.m-1), r1 = min(h*16 + g + 8, p.m-1);
        const U* x = p.x + q*32 + 8*S + t;
        const size_t stride = p.k/8;
        const U sa = p.xs[x_word((t & 1) ? r1 : r0, q*4 + S/2*2 + t/2, p.k, p.xsw)];
        step<S>(d[h], w, x[r0*stride], x[r1*stride], x[r0*stride+4], x[r1*stride+4], sa);
    }
}

template<Load L, int T, int R>
__device__ __forceinline__ void consume(const Args& p, Block (&w)[T], Frag (&d)[R][T],
                                        int g, int t, int q) {
    #pragma unroll
    for (int j = 0; j < T; ++j) {
        if constexpr (L == Load::MatrixW || L == Load::MatrixBoth)
            matrix_transpose(w[j], g, t);
        else
            shuffle_transpose(w[j], t);
    }
    if constexpr (L == Load::MatrixX || L == Load::MatrixBoth) {
        #pragma unroll
        for (int h = 0; h < R; ++h) {
            const int r0 = min(h*16 + g, p.m-1), r1 = min(h*16 + g + 8, p.m-1);
            const int r = (t & 1) ? r1 : r0;
            const U sa = p.xs[x_word(r, q*4 + t/2, p.k, p.xsw)];
            const U sb = p.xs[x_word(r, q*4 + t/2 + 2, p.k, p.xsw)];
            const U* x0 = p.x + size_t(r0) * (p.k/8) + q*32;
            const U* x1 = p.x + size_t(r1) * (p.k/8) + q*32;
            Block a, b;
            fetch_x(a, x0 + t*8);
            fetch_x(b, x1 + t*8);
            matrix_transpose(a, g, t);
            matrix_transpose(b, g, t);
            step<0>(d[h], w, a.v[0], b.v[0], a.v[4], b.v[4], sa);
            step<1>(d[h], w, a.v[1], b.v[1], a.v[5], b.v[5], sa);
            step<2>(d[h], w, a.v[2], b.v[2], a.v[6], b.v[6], sb);
            step<3>(d[h], w, a.v[3], b.v[3], a.v[7], b.v[7], sb);
        }
    } else {
        scalar_step<0>(p, w, d, g, t, q);
        scalar_step<1>(p, w, d, g, t, q);
        scalar_step<2>(p, w, d, g, t, q);
        scalar_step<3>(p, w, d, g, t, q);
    }
}

__device__ __forceinline__ void emit(const Args& p, int r, int col, float a, float b) {
    if (r >= p.m) return;
    const size_t offset = size_t(r) * p.n + col;
    if (gridDim.y == 1) {
        const float alpha = row_alpha(p, r);
        store_pair(p.y + offset, a * alpha, b * alpha);
    } else {
        *reinterpret_cast<float2*>(p.partial + blockIdx.y * p.m * p.n + offset) = make_float2(a, b);
    }
}

__device__ __forceinline__ void add(Frag& acc, Frag v) {
    acc.a += v.a;
    acc.b += v.b;
    acc.c += v.c;
    acc.d += v.d;
}

// T counts 8-column fragments, R counts 16-row fragments. A fused tile
// pairs two gate fragments with the corresponding two up fragments.
template<int T, int R, bool Fused, Load L>
__device__ __forceinline__ void compute(const Args& p) {
    extern __shared__ Frag scratch[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, t = lane % 4;
    static_assert(!Fused || T == 4);
    constexpr bool four_warps = Fused && R == 2;
    const int wk = four_warps ? warp : warp % p.warps_k;
    const int group = four_warps ? 0 : warp / p.warps_k;
    const int col = (blockIdx.x * (blockDim.x/32/p.warps_k) + group) * (Fused ? 16 : T*8);
    int start = blockIdx.y * p.warps_k + wk, stride = gridDim.y * p.warps_k;
    int end = p.k / 256;
    if (p.contiguous) {
        start = end * blockIdx.y / gridDim.y + wk;
        end = end * (blockIdx.y + 1) / gridDim.y;
        stride = p.warps_k;
    }
    Frag d[R][T]{};
    Block w[T];
    // Only immutable weights may be read before the producer has completed.
    if (start < end) fetch<T, Fused, L>(p, w, col, g, t, start);
    if (p.wait) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
    #pragma unroll 1
    for (int q = start; q < end; q += stride) {
        if constexpr (L == Load::Pipeline) {
            Block next[T]{};
            if (q + stride < end) fetch<T, Fused, L>(p, next, col, g, t, q + stride);
            consume<L>(p, w, d, g, t, q);
            #pragma unroll
            for (int j = 0; j < T; ++j) w[j] = next[j];
        } else {
            consume<L>(p, w, d, g, t, q);
            if (q + stride < end) fetch<T, Fused, L>(p, w, col, g, t, q + stride);
        }
    }
    if (p.trigger) cudaTriggerProgrammaticLaunchCompletion();

    if (four_warps || p.warps_k > 1) {
        if constexpr (L >= Load::MatrixW) __syncthreads();  // reuse transpose storage
        #pragma unroll
        for (int h = 0; h < R; ++h) {
            #pragma unroll
            for (int j = 0; j < T; ++j)
                scratch[((warp*R + h)*T + j)*32 + lane] = d[h][j];
        }
        __syncthreads();
        if constexpr (four_warps) {
            // Four K warps each reduce and quantize eight of the 32 rows.
            // The h-th row tile occupies four consecutive fragments per warp.
            float2 sum[4]{};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    Frag v = scratch[((k*2 + wk/2)*4 + j)*32 + lane];
                    sum[j].x += (wk & 1) ? v.c : v.a;
                    sum[j].y += (wk & 1) ? v.d : v.b;
                }
            }
            fuse(p, wk*8 + g, col, t,
                 make_float4(sum[0].x, sum[0].y, sum[1].x, sum[1].y),
                 make_float4(sum[2].x, sum[2].y, sum[3].x, sum[3].y));
            return;
        }
        if constexpr (!Fused && L >= Load::MatrixW) {
            // Share the epilogue across K warps, one fragment per iteration.
            for (int i = wk; i < R*T; i += p.warps_k) {
                Frag sum{};
                for (int k = 0; k < p.warps_k; ++k)
                    add(sum, scratch[((group*p.warps_k + k)*R*T + i)*32 + lane]);
                const int row = i/T*16 + g, c = col + i%T*8 + 2*t;
                emit(p, row, c, sum.a, sum.b);
                emit(p, row + 8, c, sum.c, sum.d);
            }
            return;
        }
        if (wk) return;
        for (int k = 1; k < p.warps_k; ++k) {
            #pragma unroll
            for (int h = 0; h < R; ++h) {
                #pragma unroll
                for (int j = 0; j < T; ++j)
                    add(d[h][j], scratch[(((warp+k)*R + h)*T + j)*32 + lane]);
            }
        }
    }

    #pragma unroll
    for (int h = 0; h < R; ++h) {
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int r = h*16 + g + l*8;
            if constexpr (Fused) {
                auto pair = [&](int j) {
                    const Frag a = d[h][j], b = d[h][j+1];
                    return l ? make_float4(a.c, a.d, b.c, b.d) : make_float4(a.a, a.b, b.a, b.b);
                };
                fuse(p, r, col, t, pair(0), pair(2));
            } else {
                #pragma unroll
                for (int j = 0; j < T; ++j) {
                    const Frag v = d[h][j];
                    emit(p, r, col + j*8 + 2*t, l ? v.c : v.a, l ? v.d : v.b);
                }
            }
        }
    }
}

constexpr int kFinishThreads = 128;
#else
// A generic sm_120 image has the same binaryVersion as sm_120a. Mark the
// inert image with a different maxThreadsPerBlock, visible without a launch.
constexpr int kFinishThreads = 32;
#endif

template<int T, int R, bool Fused, Load L>
static __global__ void small(Args p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    compute<T, R, Fused, L>(p);
#else
    (void)p;
#endif
}

template<int Split>
static __global__ void __launch_bounds__(kFinishThreads) finish(Args p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    if (p.wait) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
    const int r = blockIdx.y, col = blockIdx.x * 512 + threadIdx.x * 4;
    if (col >= p.n) return;
    const int offset = r * p.n + col, plane = p.m * (p.n / 4);
    const auto* src = reinterpret_cast<const float4*>(p.partial + offset);
    float4 v = src[0];
    #pragma unroll
    for (int k = 1; k < Split; ++k) {
        const float4 z = src[k * plane];
        v.x += z.x;
        v.y += z.y;
        v.z += z.z;
        v.w += z.w;
    }
    if (p.trigger) cudaTriggerProgrammaticLaunchCompletion();
    const float alpha = row_alpha(p, r);
    store_pair(p.y + offset, v.x * alpha, v.y * alpha);
    store_pair(p.y + offset + 2, v.z * alpha, v.w * alpha);
#else
    (void)p;
#endif
}

// Compile-time geometry constants for the M=1 fused SwiGLU MLP fast path
// (hidden=6656, intermediate=19968, gate_up=39936; 256-elem K steps).
inline constexpr int kMxf4SingleMlpSpecHidden = 6656;
inline constexpr int kMxf4SingleMlpSpecIntermediate = 19968;
inline constexpr int kMxf4SingleMlpSpecGateUpRows = kMxf4SingleMlpSpecIntermediate * 2;
inline constexpr int kMxf4SingleMlpSpecKStep = 256;

// M=1 fused SwiGLU MLP uses only row zero of each m16n8 fragment. The two halves
// of A therefore refer to the same row. Load each of its 32 words once
// per warp, then broadcast the exact words selected by scalar_step.
// Keep the original K partition (gate/up 3, down 6) and FP32 add order.
template <bool Gate,
          int HiddenDim = kMxf4SingleMlpSpecHidden,
          int InterDim = kMxf4SingleMlpSpecIntermediate>
static __global__ void muse_single_mlp(Args p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    constexpr int T = Gate ? 4 : 1;
    constexpr int KWarps = Gate ? 3 : 6;
    constexpr int K = Gate ? HiddenDim : InterDim;
    constexpr int N = Gate ? (InterDim * 2) : HiddenDim;
    constexpr int End = K / kMxf4SingleMlpSpecKStep;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int g = lane / 4, t = lane % 4;
    const int col = blockIdx.x * (Gate ? 16 : 8);
    p.k = K;
    p.n = N;
    p.m = 1;
    p.wsw = false;
    p.scale = nullptr;
    p.round = true;
    if constexpr (Gate) p.y = nullptr;

    Frag d[T]{};
    Block w[T];
    fetch<T, Gate, Load::Shuffle>(p, w, col, g, t, warp);
    cudaGridDependencySynchronize();
    asm volatile("" ::: "memory");
    #pragma unroll 1
    for (int q = warp; q < End; q += KWarps) {
        Block next[T];
        if constexpr (!Gate) {
            if (q + KWarps < End)
                fetch<T, Gate, Load::Shuffle>(p, next, col, g, t, q + KWarps);
        }
        const U x = p.x[32*q + lane];
        const U sa = p.xs[4*q + t/2], sb = p.xs[4*q + 2 + t/2];
        #pragma unroll
        for (int j = 0; j < T; ++j) shuffle_transpose(w[j], t);
        auto apply = [&]<int S>() {
            const U lo = __shfl_sync(kMask, x, 8*S + t);
            const U hi = __shfl_sync(kMask, x, 8*S + 4 + t);
            step<S>(d, w, lo, lo, hi, hi, S < 2 ? sa : sb);
        };
        apply.template operator()<0>();
        apply.template operator()<1>();
        apply.template operator()<2>();
        apply.template operator()<3>();
        if (q + KWarps < End) {
            if constexpr (Gate) {
                fetch<T, Gate, Load::Shuffle>(p, w, col, g, t, q + KWarps);
            } else {
                w[0] = next[0];
            }
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();

    // Only four lanes produce row zero. Warp zero keeps its own partial
    // in registers. Scratch holds 256 bytes (gate) or 160 bytes (down).
    __shared__ float2 partial[KWarps - 1][T][4];
    if (warp && !g) {
        #pragma unroll
        for (int j = 0; j < T; ++j)
            partial[warp - 1][j][t] = make_float2(d[j].a, d[j].b);
    }
    __syncthreads();
    if (warp) return;
    if (!g) {
        #pragma unroll
        for (int k = 0; k < KWarps - 1; ++k) {
            #pragma unroll
            for (int j = 0; j < T; ++j) {
                const float2 v = partial[k][j][t];
                d[j].a += v.x;
                d[j].b += v.y;
            }
        }
    }
    if constexpr (Gate) {
        // Keep all lanes live for fuse's full-mask XOR shuffles.
        fuse(p, g, col, t, make_float4(d[0].a, d[0].b, d[1].a, d[1].b),
             make_float4(d[2].a, d[2].b, d[3].a, d[3].b));
    } else if (!g) {
        emit(p, 0, col + 2*t, d[0].a, d[0].b);
    }
#else
    (void)p;
#endif
}

} // namespace mxf4_smallm_impl

// Query the selected image even during first-use graph capture. No launch,
// stream operation, symbol copy or host synchronization is needed.
bool mxf4_smallm_is_supported(cudaStream_t stream) noexcept {
    (void)stream;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool available = false;
    if (device != cached_device) {
        int major = 0;
        cudaFuncAttributes attr{};
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            major != 12 || cudaFuncGetAttributes(&attr, mxf4_smallm_impl::finish<2>) != cudaSuccess)
            return false;
        available = attr.maxThreadsPerBlock == 128;
        cached_device = device;
    }
    return available;
}

namespace mxf4_smallm_impl {

inline bool valid_weight(const Nvfp4WeightView& w, bool sw) {
    return w.rows >= 32 && w.rows <= INT_MAX && w.rows % 32 == 0 &&
           w.cols >= 256 && w.cols <= INT_MAX && w.cols % 256 == 0 &&
           ptr_aligned(w.data, 32) && ptr_aligned(sw ? w.scale_swizzled : w.scale, 4);
}

inline bool prepare(Args& p, const uint8_t* x, const uint8_t* xs, bool xsw,
                    const float* scale, float host_scale, Nvfp4ActScaleMode mode,
                    const Nvfp4WeightView& w, bool wsw, int m, cudaStream_t stream,
                    bool wait, bool trigger) {
    if (m < 1 || m > kMxf4SmallmMaxM || !valid_weight(w, wsw) ||
        !ptr_aligned(x, 32) || !ptr_aligned(xs, 4) ||
        (mode != Nvfp4ActScaleMode::StaticPerTensor &&
         mode != Nvfp4ActScaleMode::DynamicPerTensor && mode != Nvfp4ActScaleMode::DynamicPerToken) ||
        (scale ? !ptr_aligned(scale, 4) : mode != Nvfp4ActScaleMode::StaticPerTensor) ||
        !mxf4_smallm_is_supported(stream)) return false;
    p.x = reinterpret_cast<const U*>(x);
    p.xs = reinterpret_cast<const U*>(xs);
    p.w = reinterpret_cast<const U*>(w.data);
    p.ws = reinterpret_cast<const U*>(wsw ? w.scale_swizzled : w.scale);
    p.scale = scale;
    p.alpha = scale ? w.weight_scale_2 : host_scale * w.weight_scale_2;
    p.per_token = mode == Nvfp4ActScaleMode::DynamicPerToken;
    p.m = m;
    p.n = int(w.rows);
    p.k = int(w.cols);
    p.xsw = xsw;
    p.wsw = wsw;
    p.wait = wait;
    p.trigger = trigger;
    return true;
}

using Kernel = void (*)(Args);

inline bool launch(Kernel fn, dim3 grid, int threads, int bytes, cudaStream_t stream, const Args& p) {
    return launch_pdl_kernel(fn, grid, dim3(threads), static_cast<size_t>(bytes),
                             stream, p.wait, p) == cudaSuccess;
}

template<int T, int R, bool Fused, Load L>
inline bool run(Args p, cudaStream_t stream, int wk, int groups = 1,
                int split = 1, bool contiguous = false) {
    // The 32-row fused reducer needs four warps even when K has fewer
    // than four slices. Warps with no input contribute zero fragments.
    if ((Fused && R == 2) || p.n % (8*T*groups)) groups = 1;
    if (!p.partial || p.k/256 < split) split = 1;
    p.warps_k = Fused && R == 2 ? 4 : std::min(wk, p.k / 256 / split);
    p.contiguous = contiguous && split > 1;
    const int warps = groups * p.warps_k;
    const int reduction = p.warps_k > 1 ? R*T*32*int(sizeof(Frag)) : 0;
    const int smem = warps * std::max(reduction, L >= Load::MatrixW ? 1024 : 0);
    const bool trigger = p.trigger;
    if (split > 1) p.trigger = true;
    if (!launch(small<T, R, Fused, L>, dim3(p.n / (8*T*groups), split),
                warps * 32, smem, stream, p)) return false;
    if (split == 1) return true;
    p.wait = true;
    p.trigger = trigger;
    Kernel reduce = split == 2 ? finish<2> : split == 3 ? finish<3> : finish<4>;
    return launch(reduce, dim3((p.n + 511u) / 512, p.m), 128, 0, stream, p);
}

// Wide projections favor N-parallel CTAs. For narrower, long-K projections
// distribute K across warps and, if scratch is available, across CTAs.
inline bool gemm(Args p, void* workspace, size_t bytes, cudaStream_t stream) {
    using enum Load;
    if (p.n >= p.k) {
        if (p.m > 16)
            return run<4,2,false,MatrixBoth>(p, stream, 4);
        if (p.m > 8) return run<2,1,false,MatrixX>(p, stream, 2);
        if (p.m > 4)
            return p.wsw ? run<4,1,false,MatrixW>(p, stream, 6)
                         : run<4,1,false,Hint128>(p, stream, 6);
        if (p.m > 1) return run<4,1,false,Shuffle>(p, stream, p.wsw ? 2 : 8);
        return p.wsw ? run<4,1,false,Hint128>(p, stream, 6)
                     : run<4,1,false,Shuffle>(p, stream, 6);
    }
    if (p.m > 16) {
        int split = p.wsw ? 3 : 4;
        while (split > 1 && mxf4_smallm_workspace_bytes(p.m, p.n, split) > (2u << 20)) --split;
        const size_t need = mxf4_smallm_workspace_bytes(p.m, p.n, split);
        if (split > 1 && ptr_aligned(workspace, 16) && need <= bytes)
            p.partial = static_cast<float*>(workspace);
        if (split <= 2 || !p.partial)
            return run<2,2,false,MatrixBoth>(p, stream, p.partial ? 3 : 4, 1, split);
        return p.wsw ? run<4,2,false,MatrixBoth>(p, stream, 3, 1, split, true)
                     : run<2,2,false,MatrixX>(p, stream, 3, 1, split);
    }
    if (p.m == 1 && !p.wsw) return run<1,1,false,Pipeline>(p, stream, 6);
    if (p.m > 1 && p.m <= 4) return run<4,1,false,Shuffle>(p, stream, 6);
    return run<2,1,false,MatrixBoth>(p, stream, p.m > 8 && p.wsw ? 8 : 6);
}

inline bool gate(Args p, cudaStream_t stream, bool chain = false) {
    using enum Load;
    if (p.m > 16) return run<4,2,true,MatrixBoth>(p, stream, 4);
    if (p.m > 1) return run<4,1,true,MatrixBoth>(p, stream, 8);
    return chain ? run<4,1,true,MatrixX>(p, stream, 3)
                 : run<4,1,true,Shuffle>(p, stream, 6);
}

inline float safe_scale(float scale) {
    return scale > 1e-30f ? scale : 1e-12f / kNvfp4GlobalScaleNum;
}

} // namespace mxf4_smallm_impl

// X and W use 32-byte vector loads. SF inputs and BF16 outputs require 4-byte
// alignment. Missing or short scratch always selects a direct BF16 epilogue.
bool launch_mxf4_smallm_gemm(
    const uint8_t* x_fp4, const uint8_t* x_sf, bool x_sf_swizzled,
    const float* x_gscale_dev, float x_static_scale, Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w, bool use_w_swizzled_sf, __nv_bfloat16* y_bf16,
    int m, void* workspace, size_t workspace_bytes, cudaStream_t stream,
    bool pdl_wait, bool pdl_trigger) {
    using namespace mxf4_smallm_impl;
    Args p{};
    if (!ptr_aligned(y_bf16, 4) ||
        !prepare(p, x_fp4, x_sf, x_sf_swizzled, x_gscale_dev, x_static_scale, scale_mode,
                 w, use_w_swizzled_sf, m, stream, pdl_wait, pdl_trigger)) return false;
    p.y = y_bf16;
    return gemm(p, workspace, workspace_bytes, stream);
}

// Round the scaled projections in registers to reproduce the BF16 intermediate.
bool launch_mxf4_smallm_fused_gate_up_swiglu_bf16(
    const uint8_t* x_fp4, const uint8_t* x_sf, bool x_sf_swizzled,
    const float* x_gscale_dev, float x_static_scale, Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w_gate_up, bool use_w_swizzled_sf, __nv_bfloat16* out_bf16,
    int m, cudaStream_t stream, bool bf16_round_before_swiglu,
    bool pdl_wait, bool pdl_trigger) {
    using namespace mxf4_smallm_impl;
    Args p{};
    if (!ptr_aligned(out_bf16, 4) ||
        !prepare(p, x_fp4, x_sf, x_sf_swizzled, x_gscale_dev, x_static_scale, scale_mode,
                 w_gate_up, use_w_swizzled_sf, m, stream, pdl_wait, pdl_trigger)) return false;
    p.y = out_bf16;
    p.round = bf16_round_before_swiglu;
    return gate(p, stream);
}

// Two PDL launches. The intermediate occupies m * I * 9/16 bytes after
// aligning the caller's workspace to 32 bytes. Validate both stages up front.
bool launch_mxf4_smallm_mlp_fused(
    const uint8_t* x_fp4, const uint8_t* x_sf, bool x_sf_swizzled,
    const float* x_gscale_dev, float x_static_scale, Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w_gate_up, const Nvfp4WeightView& w_down,
    bool use_w_swizzled_sf, __nv_bfloat16* y_bf16, int m,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    bool bf16_round_before_swiglu, bool pdl_wait, bool pdl_trigger) {
    using namespace mxf4_smallm_impl;
    Args a{}, b{};
    if (!workspace || !ptr_aligned(y_bf16, 4) || !(w_down.input_scale > 0.f) ||
        w_down.cols != w_gate_up.rows / 2 || w_down.rows != w_gate_up.cols ||
        !prepare(a, x_fp4, x_sf, x_sf_swizzled, x_gscale_dev, x_static_scale, scale_mode,
                 w_gate_up, use_w_swizzled_sf, m, stream, pdl_wait, true)) return false;
    const size_t pad = -reinterpret_cast<uintptr_t>(workspace) & 31u;
    const size_t elements = size_t(m) * w_down.cols;
    if (workspace_bytes < pad + elements / 2 + elements / 16) return false;
    a.packed = static_cast<uint8_t*>(workspace) + pad;
    a.sf = a.packed + elements / 2;
    a.down_scale = safe_scale(w_down.input_scale);
    a.round = bf16_round_before_swiglu;
    if (!prepare(b, a.packed, a.sf, false, nullptr, a.down_scale, Nvfp4ActScaleMode::StaticPerTensor,
                 w_down, use_w_swizzled_sf, m, stream, true, pdl_trigger)) return false;
    b.y = y_bf16;
    if (m == 1 &&
        a.k == kMxf4SingleMlpSpecHidden &&
        a.n == kMxf4SingleMlpSpecGateUpRows &&
        b.k == kMxf4SingleMlpSpecIntermediate &&
        b.n == kMxf4SingleMlpSpecHidden &&
        !a.xsw && !a.wsw && !a.scale && a.round && pdl_wait && pdl_trigger) {
        if (!launch(muse_single_mlp<true, kMxf4SingleMlpSpecHidden, kMxf4SingleMlpSpecIntermediate>,
                    dim3(a.n / 32), 96, 0, stream, a))
            return false;
        return launch(muse_single_mlp<false, kMxf4SingleMlpSpecHidden, kMxf4SingleMlpSpecIntermediate>,
                      dim3(b.n / 8), 192, 0, stream, b);
    }
    // Use an intra-CTA K reduction here. Inter-CTA split-K would add a
    // third launch and require partials beyond the intermediate buffer.
    if (!gate(a, stream, true)) return false;
    if (m > 16) return run<2,2,false,Load::MatrixBoth>(b, stream, 4);
    if (m == 1) return run<1,1,false,Load::Pipeline>(b, stream, 6);
    return run<2,1,false,Load::MatrixBoth>(b, stream, 4);
}

} // namespace q4::engine::nvfp4_detail
