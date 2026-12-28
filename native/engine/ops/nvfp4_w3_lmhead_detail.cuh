#pragma once

// SM120a Single-Pass M=33..128 Fused NVFP4 W4A16 LM Head Kernels:
//   - M = 33..64 uses R64x128_FP16 (1x8 warps, RegB, BK=128, BN=128, 376 CTAs).
//   - M = 65..128 uses S128x64_FP16_pipe (4x2 warps, 2-stage cp.async X, pipelined SMEM B).
//   - Overflow/subnormal guard: device-side power-of-2 row scaling + automatic mutually-exclusive
//     S128x64_BF16 fallback without host synchronization.
//
// Included inside `namespace q4::engine::nvfp4_w4a16_detail` from `nvfp4_w4a16_detail.cuh`
// right after `nvfp4_w4a16_w2_kernels.cuh`.

namespace w3_lm {

using w2::TokPair;

__host__ __device__ constexpr int permute_k(int i) noexcept {
    return (i & ~127) + ((i & 24) << 2) + ((i & 7) << 2) + ((i >> 5) & 3);
}

__host__ __device__ constexpr int fp16_downshift(uint32_t maxbits) noexcept {
    return maxbits <= 0x4580u
        ? 0
        : static_cast<int>(maxbits >> 7) - 127 - 12 + static_cast<int>((maxbits & 127u) != 0u);
}

struct LmArgs {
    const __nv_bfloat16* x;
    const uint4* w;
    const uint32_t* scale;
    uint32_t* packed;
    float* restore;
    float* pv;
    int32_t* pi;
    int32_t* inexact;
    int m;
    int n;
    int k;
    float eff_scale;
    float output_multiplier;
    float logit_softcap;
    float inv_softcap;
};

// One CTA per row: checks FP16 representability with per-row power-of-2 downshift
// and permutes K pairs to preserve exact BF16-path MMA reduction order.
template <bool kHalf, bool kPdlWait>
__global__ __launch_bounds__(256, 4)
void nvfp4_w3_lm_prepare_kernel(LmArgs a) {
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    if constexpr (!kHalf) {
        if (!*a.inexact) return;
    }
    __shared__ uint32_t maxima[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int l = tid & 31;
    const uint32_t* x = reinterpret_cast<const uint32_t*>(a.x) + static_cast<int64_t>(r) * (a.k >> 1);
    uint32_t* y = a.packed + static_cast<int64_t>(r) * (a.k >> 1);

    int shift = 0;
    if constexpr (kHalf) {
        uint32_t hi = 0u;
        for (int i = tid; i < (a.k >> 1); i += 256) {
            const uint32_t v = x[i];
            hi = max(hi, max(v & 32767u, (v >> 16) & 32767u));
        }
        hi = __reduce_max_sync(0xFFFFFFFFu, hi);
        if (l == 0) maxima[tid >> 5] = hi;
        __syncthreads();
        hi = __reduce_max_sync(0xFFFFFFFFu, (l < 8) ? maxima[l] : 0u);
        shift = fp16_downshift(hi);
    }

    const float up = __int_as_float((127 + shift) << 23);
    const float down = __int_as_float((127 - shift) << 23);
    bool bad = false;
    for (int i = tid; i < (a.k >> 1); i += 256) {
        uint32_t v = x[i];
        if constexpr (kHalf) {
            const float p = __uint_as_float(v << 16);
            const float q = __uint_as_float(v & 0xFFFF0000u);
            const __half2 h = __floats2half2_rn(p * down, q * down);
            const float2 f = __half22float2(h);
            bad |= (f.x * up != p || f.y * up != q);
            v = *reinterpret_cast<const uint32_t*>(&h);
        }
        y[permute_k(i)] = v;
    }
    if (tid == 0) {
        a.restore[r] = up;
    }
    if constexpr (kHalf) {
        if (__syncthreads_or(bad) && tid == 0) {
            atomicExch(a.inexact, 1);
        }
    }
}

template <bool kHalf>
__device__ __forceinline__ uint4 unpack_w(uint32_t word, uint32_t s) {
    if constexpr (!kHalf) {
        return dequant_fp4_u32_to_bf16_u4(word, s);
    }
#if Q4_NVFP4_HAS_E2M1_CVT
    uint4 h{};
    nvfp4_detail::dequant_nvfp4_u32_to_f16x8(word, s, h.x, h.y, h.z, h.w);
    return h;
#else
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <bool kHalf>
__device__ __forceinline__ void mma_step(float (&c)[4], uint4 x, uint32_t p, uint32_t q) {
    if constexpr (kHalf) {
        nvfp4_detail::mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], x.x, x.y, x.z, x.w, p, q);
    } else {
        mma_m16n8k16_bf16_f32(c[0], c[1], c[2], c[3], x.x, x.y, x.z, x.w, p, q);
    }
}

template <int kRows, int kCols, bool kRegB>
struct LmTile {
    static constexpr int BM = kRows;
    static constexpr int BN = kCols;
    static constexpr int BK = kRegB ? 128 : 64;
    static constexpr int groups = BN / 64;
    static constexpr int MR = kRegB ? (BM / 16) : (BM / 64);
    static constexpr int NC = kRegB ? groups : (BN / 16);
    static constexpr int stride = (BM * BK) / 8;
    static constexpr int bytes = 4 * BK * (BM + (kRegB ? 0 : BN));
    static_assert((BM == 64 || BM == 128) && (BN == 64 || BN == 128));
    static_assert(bytes >= BM * BN * static_cast<int>(sizeof(float)));

    float c[MR][NC][4];

    __device__ __forceinline__ int wm() const {
        return kRegB ? 0 : (threadIdx.x >> 6) * (MR * 16);
    }
    __device__ __forceinline__ int wn() const {
        return kRegB ? (threadIdx.x >> 5) * 8 : ((threadIdx.x >> 5) & 1) * (BN >> 1);
    }

    __device__ __forceinline__ void stage(const LmArgs& a, uint4* buf, int k0) {
        if (k0 < a.k) {
            w2::stage_x_cpasync<BM, BK, 256>(
                reinterpret_cast<const __nv_bfloat16*>(a.packed), a.m, a.k, buf, 0, k0);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }

    __device__ __forceinline__ void load(const LmArgs& a, int col, int k0, w2::Chunk64 (&p)[groups]) {
        const int row_in_64 = threadIdx.x >> 2;
        const int t = threadIdx.x & 3;
        const int k_chunks = a.k >> 6;
        #pragma unroll
        for (int g = 0; g < groups; ++g) {
            const int nrow = col + 64 * g + row_in_64;
            if (nrow < a.n) {
                p[g].load(a.w, a.scale,
                          static_cast<int>(static_cast<int64_t>(nrow) * k_chunks + (k0 >> 6) + t));
            }
        }
    }

    __device__ __forceinline__ static uint32_t word(const w2::Chunk64& p, int i) {
        const uint32_t words[8] = {
            p.a.x, p.a.y, p.a.z, p.a.w,
            p.b.x, p.b.y, p.b.z, p.b.w
        };
        return words[i];
    }

    template <bool kHalf>
    __device__ __forceinline__ void compute(
        uint4* ax,
        uint4* bw,
        const w2::Chunk64 (&cur)[groups],
        const uint32_t (&sf)[groups][4],
        int step) {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int u = 0; u < BK / 8; u += 2) {
            uint4 x[MR];
            #pragma unroll
            for (int r = 0; r < MR; ++r) {
                ldmatrix_x4_b16(x[r].x, x[r].y, x[r].z, x[r].w,
                                ax + w2::index_x_swz<BK>(wm() + 16 * r + (lane & 15),
                                                         u + (lane >> 4)));
            }
            if constexpr (kRegB) {
                #pragma unroll
                for (int g = 0; g < groups; ++g) {
                    const int j = step * (BK / 64) + (u >> 3);
                    const uint4 v = unpack_w<kHalf>(word(cur[g], 2 * j + ((u & 7) >> 2)), sf[g][j]);
                    #pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        mma_step<kHalf>(c[r][g], x[r], (u & 2) ? v.z : v.x, (u & 2) ? v.w : v.y);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < NC; j += 2) {
                    uint4 v;
                    ldmatrix_x4_b16(
                        v.x, v.y, v.z, v.w,
                        bw + w2::index_x_swz<64>(
                            wn() + 8 * j + 8 * (lane >> 4) + (lane & 7),
                            u + ((lane >> 3) & 1)));
                    #pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        mma_step<kHalf>(c[r][j], x[r], v.x, v.y);
                        mma_step<kHalf>(c[r][j + 1], x[r], v.z, v.w);
                    }
                }
            }
        }
    }

    template <bool kHalf>
    __device__ __forceinline__ void product(const LmArgs& a, uint4* sm, int col) {
        const int tid = threadIdx.x;
        const int t = tid & 3;
        w2::Chunk64 cur[groups]{};
        load(a, col, 0, cur);
        stage(a, sm, 0);

        #pragma unroll 1
        for (int k0 = 0; k0 < a.k; k0 += 256) {
            w2::Chunk64 next_p[groups]{};
            if (k0 + 256 < a.k) {
                load(a, col, k0 + 256, next_p);
            }
            uint32_t sf[groups][4]{};
            #pragma unroll
            for (int g = 0; g < groups; ++g) {
                cvt_e4m3x4_to_scale_u32x4(cur[g].sc, sf[g][0], sf[g][1], sf[g][2], sf[g][3]);
            }
            #pragma unroll
            for (int step = 0; step < 256 / BK; ++step) {
                const int b = step & 1;
                uint4* ax = sm + b * stride;
                uint4* bw = kRegB ? nullptr : (sm + 2 * stride + b * (BN * 8));
                stage(a, sm + (b ^ 1) * stride, k0 + (step + 1) * BK);
                if constexpr (!kRegB) {
                    #pragma unroll
                    for (int g = 0; g < groups; ++g) {
                        const int row = (tid >> 2) + 64 * g;
                        const uint4 lo = unpack_w<kHalf>(word(cur[g], 2 * step), sf[g][step]);
                        const uint4 hi = unpack_w<kHalf>(word(cur[g], 2 * step + 1), sf[g][step]);
                        const uint32_t pairs[8] = {
                            lo.x, lo.y, lo.z, lo.w,
                            hi.x, hi.y, hi.z, hi.w
                        };
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            reinterpret_cast<uint32_t*>(bw + w2::index_x_swz<64>(row, u))[t] = pairs[u];
                        }
                    }
                }
                asm volatile("cp.async.wait_group 1;" ::: "memory");
                __syncthreads();
                compute<kHalf>(ax, bw, cur, sf, step);
                __syncthreads();
            }
            #pragma unroll
            for (int g = 0; g < groups; ++g) {
                cur[g] = next_p[g];
            }
        }
    }

    template <bool kHalf>
    __device__ __forceinline__ void emit(const LmArgs& a, float* scores) {
        const int lane = threadIdx.x & 31;
        const float eff_scale = kHalf ? a.eff_scale : nvfp4_tc_eff_scale(a.eff_scale);
        #pragma unroll
        for (int h = 0; h < 2 * MR; ++h) {
            const int row = wm() + h * 8 + (lane >> 2);
            const float up = (kHalf && row < a.m) ? a.restore[row] : 1.0f;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int q = (wn() + j * (kRegB ? 64 : 8) + (lane & 3) * 2) ^ ((row & 7) * 8);
                const float* pair = c[h >> 1][j] + (h & 1) * 2;
                const float v0 = apply_lm_head_epilogue_dev(
                    pair[0] * up * eff_scale,
                    a.output_multiplier, a.logit_softcap, a.inv_softcap);
                const float v1 = apply_lm_head_epilogue_dev(
                    pair[1] * up * eff_scale,
                    a.output_multiplier, a.logit_softcap, a.inv_softcap);
                *reinterpret_cast<float2*>(scores + row * BN + q) = make_float2(v0, v1);
            }
        }
    }
};

template <class T, int kTK>
struct LmLayout {
    static constexpr int BM = T::BM;
    static constexpr bool localList = (BM == 64 && T::bytes <= 32768 && kTK == 16);
    static constexpr int bytes = T::bytes + (kTK == 1 ? 0 :
        BM * static_cast<int>(sizeof(float)) +
        (localList ? BM * kTK * static_cast<int>(sizeof(TokPair)) : 0));
    static constexpr int blocks = (bytes <= 50 * 1024) ? 2 : 1;
};

__device__ __forceinline__ TokPair better_pair(TokPair p, TokPair q) {
    return w2::tok_wins(p, q) ? p : q;
}

template <class T, bool kHalf, int kTK>
__global__ __launch_bounds__(256, (LmLayout<T, kTK>::blocks))
void nvfp4_w3_lm_single_pass_kernel(LmArgs a) {
    if (bool(*a.inexact) == kHalf) {
        if constexpr (kHalf) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }
    using L = LmLayout<T, kTK>;
    constexpr int BM = T::BM;
    constexpr int BN = T::BN;
    constexpr TokPair kEmpty{-INFINITY, INT_MAX};

    extern __shared__ uint4 storage[];
    float* scores = reinterpret_cast<float*>(storage);
    float* kth = scores + T::bytes / 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int l = tid & 31;
    const int part = blockIdx.x;
    const int parts = gridDim.x;
    TokPair best = kEmpty;

    if constexpr (kTK != 1) {
        if (tid < BM) kth[tid] = -INFINITY;
    }

    for (int col = part * BN; col < a.n; col += parts * BN) {
        T tile{};
        tile.template product<kHalf>(a, storage, col);
        tile.template emit<kHalf>(a, scores);
        __syncthreads();

        const bool first = (col == part * BN);
        const bool last = (col + parts * BN >= a.n);

        #pragma unroll 1
        for (int j = 0; j < BM / 8; ++j) {
            const int row = warp + j * 8;
            if (row >= a.m) break;
            const size_t idx = (static_cast<size_t>(row) * parts + part) * kTK + l;
            const int off = row * BN + (l ^ (warp * 8));
            TokPair p[BN / 32];
            #pragma unroll
            for (int i = 0; i < BN / 32; ++i) {
                const int id = col + l + i * 32;
                p[i] = (id < a.n) ? TokPair{scores[off ^ (i * 32)], id} : kEmpty;
            }
            if constexpr (kTK == 1) {
                TokPair b = better_pair(p[0], p[1]);
                if constexpr (BN == 128) {
                    b = better_pair(b, better_pair(p[2], p[3]));
                }
                const float limit = __shfl_sync(0xFFFFFFFFu, best.v, j);
                if (__any_sync(0xFFFFFFFFu, b.v > limit)) {
                    warp_reduce_argmax(b.v, b.id);
                    if (l == j) best = b;
                }
            } else {
                const float limit = kth[row];
                bool hit = false;
                #pragma unroll
                for (int i = 0; i < BN / 32; ++i) {
                    hit |= (p[i].v > limit);
                }
                TokPair* lists = reinterpret_cast<TokPair*>(kth + BM);
                if (__any_sync(0xFFFFFFFFu, hit)) {
                    TokPair x = kEmpty;
                    TokPair y = kEmpty;
                    if (!first) {
                        if constexpr (L::localList) {
                            if (l < kTK) x = lists[row * kTK + l];
                        } else {
                            if (l < kTK) x = {a.pv[idx], a.pi[idx]};
                            if constexpr (kTK == 64) y = {a.pv[idx + 32], a.pi[idx + 32]};
                        }
                    }
                    if constexpr (kTK == 16) {
                        #pragma unroll
                        for (int i = 0; i < BN / 32; ++i) {
                            w2::tok_insert16(x, p[i], l);
                        }
                        if (l == 15) kth[row] = x.v;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < BN / 32; i += 2) {
                            w2::tok_insert64(x, y, p[i], p[i + 1], l);
                        }
                        if (l == 31) kth[row] = y.v;
                    }
                    if constexpr (L::localList) {
                        if (l < kTK) lists[row * kTK + l] = x;
                    } else {
                        if (l < kTK) {
                            a.pv[idx] = x.v;
                            a.pi[idx] = x.id;
                        }
                        if constexpr (kTK == 64) {
                            a.pv[idx + 32] = y.v;
                            a.pi[idx + 32] = y.id;
                        }
                    }
                }
                if constexpr (L::localList) {
                    if (last && l < kTK) {
                        const TokPair x = lists[row * kTK + l];
                        a.pv[idx] = x.v;
                        a.pi[idx] = x.id;
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (kTK == 1) {
        const int r = warp + 8 * l;
        if (r < a.m && r < BM) {
            const size_t out = static_cast<size_t>(r) * parts + part;
            a.pv[out] = best.v;
            a.pi[out] = best.id;
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

using TileR64x128 = LmTile<64, 128, true>;
using TileS128x64 = LmTile<128, 64, false>;

template <class T, bool kHalf, int kTK>
inline void launch_stage1_w3(LmArgs a, int parts, cudaStream_t stream) {
    constexpr int smem_bytes = LmLayout<T, kTK>::bytes;
    auto fn = nvfp4_w3_lm_single_pass_kernel<T, kHalf, kTK>;
    static const bool configured = [=]() {
        Q4_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        return true;
    }();
    (void)configured;
    fn<<<static_cast<unsigned int>(parts), 256u, smem_bytes, stream>>>(a);
    Q4_CHECK(cudaGetLastError());
}

// Try launching single-pass M=33..128 fused LM head (argmax when kTK==1, top-k when 16/64).
// Returns true if executed, false if workspace too small or non-SM120a image.
template <int kTK>
inline bool try_run_w3_lm_head(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& lm_head_w,
    float* out_vals,       // unused when kTK == 1
    int32_t* out_ids,
    int m,
    int n,
    int k,
    int top_k,
    const Nvfp4LmHeadEpilogue& ep,
    float inv_softcap,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait) {
    if (m < 33 || m > 128 || (k & 255) != 0 || workspace == nullptr) {
        return false;
    }
    if (!nvfp4_detail::mxf4_smallm_is_supported(stream)) {
        return false;
    }

    const bool use_r64 = (m <= 64);
    const int bn = use_r64 ? 128 : 64;
    const int max_tiles = std::max(1, (n + bn - 1) / bn);
    const int sm_count = std::max(1, q4_get_device_sm_count(kSm120DefaultSms));
    const int parts = std::max(1, std::min(max_tiles, sm_count * 2));

    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = nvfp4_align_up(static_cast<size_t>(raw), 256u);
    const size_t pad = static_cast<size_t>(aligned - raw);
    const size_t pv_bytes = nvfp4_align_up(
        static_cast<size_t>(m) * static_cast<size_t>(parts) * static_cast<size_t>(kTK) * sizeof(float), 256u);
    const size_t pi_bytes = nvfp4_align_up(
        static_cast<size_t>(m) * static_cast<size_t>(parts) * static_cast<size_t>(kTK) * sizeof(int32_t), 256u);
    const size_t pack_bytes = nvfp4_align_up(
        static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(uint16_t), 256u);
    const size_t restore_bytes = nvfp4_align_up(static_cast<size_t>(m) * sizeof(float), 256u);
    const size_t inexact_bytes = 256u;
    const size_t total_need = pad + pv_bytes + pi_bytes + pack_bytes + restore_bytes + inexact_bytes;
    if (workspace_bytes < total_need) {
        return false;
    }

    auto* base = reinterpret_cast<uint8_t*>(aligned);
    LmArgs a{};
    a.x = x;
    a.w = reinterpret_cast<const uint4*>(lm_head_w.data);
    a.scale = reinterpret_cast<const uint32_t*>(lm_head_w.scale);
    a.pv = reinterpret_cast<float*>(base);
    a.pi = reinterpret_cast<int32_t*>(base + pv_bytes);
    a.packed = reinterpret_cast<uint32_t*>(base + pv_bytes + pi_bytes);
    a.restore = reinterpret_cast<float*>(base + pv_bytes + pi_bytes + pack_bytes);
    a.inexact = reinterpret_cast<int32_t*>(base + pv_bytes + pi_bytes + pack_bytes + restore_bytes);
    a.m = m;
    a.n = n;
    a.k = k;
    a.eff_scale = lm_head_w.weight_scale_2;
    a.output_multiplier = ep.output_multiplier;
    a.logit_softcap = ep.logit_softcap;
    a.inv_softcap = inv_softcap;

    Q4_CHECK(cudaMemsetAsync(a.inexact, 0, sizeof(int32_t), stream));
    if (pdl_wait) {
        launch_pdl_ex(nvfp4_w3_lm_prepare_kernel<true, true>,
                      dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, true, a);
    } else {
        launch_pdl_ex(nvfp4_w3_lm_prepare_kernel<true, false>,
                      dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, false, a);
    }
    nvfp4_w3_lm_prepare_kernel<false, false><<<static_cast<unsigned int>(m), 256u, 0, stream>>>(a);
    Q4_CHECK(cudaGetLastError());

    // Mutually-exclusive device-guarded BF16 fallback + SM120a FP16-MMA fast path.
    // Zero D2H syncs; only the active grid touches weights.
    launch_stage1_w3<TileS128x64, false, kTK>(a, parts, stream);
    if (use_r64) {
        launch_stage1_w3<TileR64x128, true, kTK>(a, parts, stream);
    } else {
        launch_stage1_w3<TileS128x64, true, kTK>(a, parts, stream);
    }

    if constexpr (kTK == 1) {
        launch_pdl_ex(nvfp4_lm_head_argmax_stage2_kernel<true>,
                      dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, true,
                      a.pv, a.pi, out_ids, m, parts);
    } else {
        launch_pdl_ex(w2::nvfp4_w2_lm_head_topk_stage2_kernel<kTK>,
                      dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, true,
                      a.pv, a.pi, out_vals, out_ids, parts, top_k);
    }
    return true;
}

} // namespace w3_lm
