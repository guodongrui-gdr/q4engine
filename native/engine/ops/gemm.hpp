#pragma once

#include "engine/core/dtype.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// RTX PRO 6000 Blackwell Workstation Edition (SM120) default SM count.
inline constexpr int kSm120DefaultSms = 188;
inline constexpr int kGemvScalarMaxM = 6;
inline constexpr int kGemvMaxCustomM = 64;
inline constexpr int kLmHeadMaxTopK = 64;
inline constexpr int kLmHeadMaxBatchM = 32;
inline constexpr int kLmHeadArgmaxMaxBatchM = 64;
inline constexpr int kLtSmallMinM = 5;
inline constexpr int kLtSmallMaxM = 64;
inline constexpr int kLtSmallMaxN = 32768;
inline constexpr int kLtSmallNarrowMaxM = 16;
inline constexpr int kLtSmallNarrowMaxN = 4096;
inline constexpr int kLtSmallNarrowMinK = 2048;
inline constexpr int kLtMinM = 65;
inline constexpr int kGemvVecWidth = 8; // uint4 = 16 bytes = 8 BF16 elements
inline constexpr size_t kGemvWorkspaceAlign = 256;
inline constexpr size_t kLtMaxWorkspaceBytes = size_t{32} << 20;

inline bool use_cublaslt_bf16(int m) noexcept {
    return m >= kLtMinM;
}

inline bool use_cublaslt_small_bf16(int m) noexcept {
    return m >= kLtSmallMinM && m <= kLtSmallMaxM;
}

// Shape-gated small-M strict-FP32 cublasLtMatmul dispatch:
// - Never intercepts huge-N LM Head (N > kLtSmallMaxN = 32768), where cublasGemmEx's TILE_64x64 / TILE_256x64
//   already saturates SMs.
// - Covers SWA kv_b_proj (28672x512) and fused L0 gate+up (27648x3072) up to N <= 32768.
// - For 5 <= M <= 16: restricted strictly to split-K-benefiting shapes (N <= 4096, K >= 2048:
//   hc_down 272x8192, fhc_down 256x8192, out_proj 2048x4096, qsa_idx 640x2048, gdn_ba 64x2048).
//   Wide-N or short-K shapes (hc_up 8192x256, qkv/qkvz 9216..12288x2048)
//   go directly to cublasGemmEx.
// - For 17 <= M <= 64, covers all dense transformer shapes (N <= 32768).
inline bool use_cublaslt_small_bf16(int m, int n, int k) noexcept {
    if (!use_cublaslt_small_bf16(m) || n <= 0 || k <= 0 || n > kLtSmallMaxN) {
        return false;
    }
    if (m <= kLtSmallNarrowMaxM) {
        return n <= kLtSmallNarrowMaxN && k >= kLtSmallNarrowMinK;
    }
    return true;
}

struct GemvPlan {
    bool use_custom_gemv = false;
    bool use_tc_mma = false; // single-block cooperative SM120 BF16 mma.sync.m16n8k16 (strict FP32 accum)
    int m = 0;
    int n = 0;
    int k = 0;
    int split_k = 1;
    int rows_per_block = 4;
    int warps_per_row = 1;
    int warps_per_block = 4;
    int threads_per_block = 128;
    int k_chunk_elems = 0; // aligned to kGemvVecWidth (or 32 * kGemvVecWidth elements when split_k > 1)
    int grid_n = 0;
    int grid_k = 1;
    size_t workspace_bytes = 0; // FP32 partial sum buffer size, 256B-aligned
    // 2D warp-tiled TC geometry (used when use_tc_mma == true, especially M = 9..64):
    int tc_warps_m = 1;     // M-warps per thread block (16*tc_warp_mtiles rows/warp, or 8 when m <= 8)
    int tc_warps_n = 1;     // N-warps per thread block
    int tc_warp_mtiles = 1; // 16-row M-tiles per warp (1 or 2)
    int tc_warp_ntiles = 1; // 8-row N-tiles per warp (1 or 2)
    bool tc_keep_l2_w = false; // L2::evict_normal for W when grid_m > 1 and W fits in L2
    int tc_cluster_k = 1;   // SM120 portable cross-block shared-memory cooperative K-split (1 = non-cluster, 4 or 8)
    int grid_m = 1;         // ceil(m / (tc_warps_m * tc_warp_mtiles * 16))
};

inline size_t align_up_bytes(size_t bytes, size_t alignment) noexcept {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

// Compute the tile geometry for row-major Y[M, N] = X[M, K] @ W[N, K]^T (strict FP32 accum).
// - M = 1..8 dense shapes (N <= 16384, K % 64 == 0):
//   * single-block cooperative SM120 BF16 Tensor Core kernel (zero-shuffle mma.sync.m16n8k16,
//     split_k = 1, workspace_bytes = 0) for M=3..8 (shape-gated) and 1-row/half-warp 256-bit
//     GEMV (evict-first streaming 256-bit reads in L1/L2) for M=1..6.
// - M = 9..64 dense shapes (N <= 16384, K % 64 == 0):
//   * Zero-spill 2D warp-tiled single-block SM120 BF16 Tensor Core kernel (split_k = 1,
//     workspace_bytes = 0) on the shapes selected below.
// - Huge vocab LM Head (N > 16384, M = 1..6): 4-warp x 2-row/warp 256-bit GEMV (zero shared memory/sync).
// - Otherwise (M > 64, huge vocab M > 6, or unaligned K): falls back to cuBLASLt / cuBLAS.
inline GemvPlan plan_gemv_splitk(int m, int n, int k,
                                 int num_sms = kSm120DefaultSms,
                                 size_t max_workspace_bytes = size_t{64} << 20) noexcept {
    (void)num_sms;
    (void)max_workspace_bytes;
    GemvPlan p{};
    p.m = m;
    p.n = n;
    p.k = k;
    if (m < 1 || m > kGemvMaxCustomM || n < 1 || k < 1 || (k % kGemvVecWidth) != 0) {
        p.use_custom_gemv = false;
        return p;
    }

    const bool tc_aligned = (n <= kLtSmallMaxN) && (k >= 64) && ((k % 64) == 0);

    // M = 9..64: 2D warp-tiled zero-spill SM120 BF16 TC path (strict FP32 accum, split_k=1, ws=0).
    // Tile selection by shape for CUDA Graph replay.
    // - Short-K (k < 512, hc_up 8192x256): 1x4x1 0-SMEM (M<=16), 2x2x1n2 0-SMEM (M<=32),
    //   4x2x1 0-SMEM (M<=48), 2x2x2m2 (M<=64).
    // - Medium-K (512 <= k < 2048, n <= 2048, shared_down 2048x512): 1x2x4 (M<=32), 2x2x4m2 (M<=64).
    // - Ultra-narrow N (n <= 256, k <= 2048, gdn_ba/router): 1x1x16 (M=9..64).
    // - Narrow-N medium-K (256 < n <= 512, k <= 2048): 1x1x16 (M<=32), 1x2x8 (M<=64).
    // - Narrow-N huge-K (n <= 512, k > 2048, hc_down/fhc_down/512x8192):
    //   * M=9..32: single-block 1x1x16 TC (zero workspace).
    //   * M=33..64: portable SM120 cp.async + ldmatrix cross-block shared-memory cooperative TC (zero workspace,
    //     zero splitKreduce): BM=32 BN=16 C=8 (n<=288), BM=32 BN=16 C=4 (288<n<=512, M<=56),
    //     BM=32 BN=32 C=8 (288<n<=512, M=57..64).
    // - Medium-narrow N (512 < n < 1024, k >= 2048, qsa_idx): 1x1x16 (M<=16), 1x2x8 (M<=64).
    // - 1K N (1024 <= n <= 1536, k >= 2048, shared_gate_up): 1x1x16 (M<=16), 1x2x8 (M<=32), 1x2x8m2_L2 (M<=64).
    // - 2K N (1536 < n <= 2048, k >= 2048, out_proj/mtp_fc/2048x8192): 1x2x8 (M<=16),
    //   2x2x4 (M<=32, reads W once across M=17..32), 1x2x4n2 (M<=48), 1x2x4m2n2 (M<=64).
    // - Medium-wide N (2048 < n <= 6144, k >= 2048, e.g. dflash2_qkv 2560x2048, 4096x2048):
    //   1x2x4 (M<=16, 100% active warps), 2x1x4 (M<=32), 4x1x2 (M<=64).
    // - Wide N (6144 < n <= 8192, k >= 2048, e.g. 8192x2048): 1x2x4 (M<=16), 2x1x4 (M<=32), 4x2x1 0-SMEM (M<=64).
    // - QSA QKV (8192 < n <= 9856, k >= 2048): 1x2x4 (M<=16, REG:64 4 CTAs/SM + 2x-W loop), 2x1x4 (M<=32); M=33..64 -> Lt (sk=1).
    // - PLE KV (9856 < n < 12288, k >= 2048): 1x2x4 (M<=16), 2x1x4 (M<=32), 3x1x2n2 (M<=48), 2x1x2m2n2 (M<=64).
    // - GDN QKVZ (12288 <= n <= 16384, k >= 2048): 1x2x4 (M<=16), 2x1x4 (M<=32), 4x1x2 (M<=64).
    if (m > 8) {
        if (!tc_aligned) {
            p.use_custom_gemv = false;
            return p;
        }
        int wm = 0, wn = 0, wk = 0, mt = 1, nt = 1, ck = 1;
        bool keep_l2_w = false;
        if (k < 512) {
            if (m <= 16) {
                wm = 1; wn = 4; wk = 1; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 2; wn = 2; wk = 1; mt = 1; nt = 2;
            } else if (m <= 48) {
                wm = 4; wn = 2; wk = 1; mt = 1; nt = 1;
            } else {
                wm = 2; wn = 2; wk = 2; mt = 2; nt = 1;
            }
        } else if (k < 2048 && n <= 2048) {
            if (m <= 32) {
                wm = 1; wn = 2; wk = 4; mt = 1; nt = 1;
            } else {
                wm = 2; wn = 2; wk = 4; mt = 2; nt = 1;
            }
        } else if (n <= 256 && k <= 2048) {
            wm = 1; wn = 1; wk = 16; mt = 1; nt = 1;
        } else if (n <= 512 && k <= 2048) {
            if (m <= 32) {
                wm = 1; wn = 1; wk = 16; mt = 1; nt = 1;
            } else {
                wm = 1; wn = 2; wk = 8; mt = 1; nt = 1;
            }
        } else if (n <= 512) {
            if (m <= 32) {
                wm = 1; wn = 1; wk = 16; mt = 1; nt = 1;
            } else if (n <= 288) {
                // hc_down (272x8192) & fhc_down (256x8192) M=33..64: BM=32 BN=16 BK=64 C=8 cross-block shared memory.
                wm = 2; wn = 1; wk = 1; mt = 1; nt = 2; ck = 8;
            } else if (m <= 56) {
                // 512x8192 M=33..56: BM=32 BN=16 BK=64 C=4 cross-block shared memory.
                wm = 2; wn = 1; wk = 1; mt = 1; nt = 2; ck = 4;
            } else {
                // 512x8192 M=57..64: BM=32 BN=32 BK=64 C=8 cross-block shared memory.
                wm = 2; wn = 2; wk = 1; mt = 1; nt = 2; ck = 8;
            }
        } else if (n < 1024) {
            if (m <= 16) {
                wm = 1; wn = 1; wk = 16; mt = 1; nt = 1;
            } else {
                wm = 1; wn = 2; wk = 8; mt = 1; nt = 1;
            }
        } else if (n <= 1536) {
            if (m <= 16) {
                wm = 1; wn = 1; wk = 16; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 1; wn = 2; wk = 8; mt = 1; nt = 1;
            } else {
                wm = 1; wn = 2; wk = 8; mt = 2; nt = 1; keep_l2_w = true;
            }
        } else if (n <= 2048) {
            if (m <= 16) {
                wm = 1; wn = 2; wk = 8; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 2; wn = 2; wk = 4; mt = 1; nt = 1;
            } else if (m <= 48) {
                wm = 1; wn = 2; wk = 4; mt = 1; nt = 2;
            } else {
                wm = 1; wn = 2; wk = 4; mt = 2; nt = 2;
            }
        } else if (n <= 6144) {
            if (m <= 16) {
                wm = 1; wn = 2; wk = 4; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 2; wn = 1; wk = 4; mt = 1; nt = 1;
            } else {
                wm = 4; wn = 1; wk = 2; mt = 1; nt = 1;
            }
        } else if (n <= 8192) {
            if (m <= 16) {
                wm = 1; wn = 2; wk = 4; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 2; wn = 1; wk = 4; mt = 1; nt = 1;
            } else {
                wm = 4; wn = 2; wk = 1; mt = 1; nt = 1;
            }
        } else if (n <= 9856) {
            if (m <= 16) {
                wm = 1; wn = 2; wk = 4; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 2; wn = 1; wk = 4; mt = 1; nt = 1;
            }
        } else if (n < 12288) {
            if (m <= 16) {
                wm = 1; wn = 2; wk = 4; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 2; wn = 1; wk = 4; mt = 1; nt = 1;
            } else if (m <= 48) {
                wm = 3; wn = 1; wk = 2; mt = 1; nt = 2;
            } else {
                wm = 2; wn = 1; wk = 2; mt = 2; nt = 2;
            }
        } else {
            if (m <= 16) {
                wm = 1; wn = 2; wk = 4; mt = 1; nt = 1;
            } else if (m <= 32) {
                wm = 2; wn = 1; wk = 4; mt = 1; nt = 1;
            } else {
                wm = 4; wn = 1; wk = 2; mt = 1; nt = 1;
            }
        }
        if (wm == 0) {
            p.use_custom_gemv = false;
            return p;
        }
        p.use_custom_gemv = true;
        p.use_tc_mma = true;
        p.split_k = 1;
        p.grid_k = ck;
        p.k_chunk_elems = k;
        p.workspace_bytes = 0;
        p.tc_warps_m = wm;
        p.tc_warps_n = wn;
        p.warps_per_row = wk;
        p.tc_warp_mtiles = mt;
        p.tc_warp_ntiles = nt;
        p.tc_keep_l2_w = keep_l2_w;
        p.tc_cluster_k = ck;
        p.rows_per_block = wn * nt * 8;
        p.warps_per_block = wm * wn * wk;
        p.threads_per_block = p.warps_per_block * 32;
        p.grid_n = (n + p.rows_per_block - 1) / p.rows_per_block;
        const int cta_m = wm * mt * 16;
        p.grid_m = (m + cta_m - 1) / cta_m;
        return p;
    }

    // M = 1..8 single-block SM120 BF16 Tensor Core path (strict FP32 accum, zero splitKreduce):
    // - Short-K projections (k < 512, e.g. hc_up 8192x256): M = 3..8, 4 independent N-warps
    //   (32 rows/block, kWarpsK=1, ZERO shared memory, ZERO __syncthreads(), REG:38).
    // - Medium-K projections (512 <= k < 2048, e.g. shared_down 2048x512): M = 3..8 (4 warps, 4 blocks/SM).
    // - Ultra-narrow N (n <= 64, k <= 2048, e.g. gdn_ba 64x2048): M = 1..8 stays on scalar 1-row/block
    //   4w coop 256-bit (64 blocks vs 8 blocks on 188 SMs).
    // - Narrow-N huge-K (64 < n <= 512, k > 4096, e.g. hc_down 272x8192): M = 6..8 TC 16w
    //   (M = 1..5 stays on 272-block scalar 1-row coop 256-bit).
    // - Medium/wide dense projections (64 < n <= 16384, k >= 2048, e.g. router/qsa_idx/sh_gate_up/
    //   out_proj/mtp_fc/qsa_qkv/ple_kv/gdn_qkvz): lean REG:38 TC 16w (3 blocks/SM = 48 warps/SM)
    //   engages at M = 4..8 (and M = 3..8 for n >= 10240 ple_kv/gdn_qkvz).
    bool want_tc = false;
    if (tc_aligned) {
        if (k < 512) {
            want_tc = (m >= 3);
        } else if (k < 2048 && n <= 2048) {
            want_tc = (m >= 3);
        } else if (n <= 64 && k <= 2048) {
            // Keep ultra-narrow N<=64 (gdn_ba 64x2048) on 64-block 1-row/block scalar coop for M=1..8
            // so 64 SMs run in parallel instead of only 8 SMs under 8-row TC.
            want_tc = false;
        } else if (n <= 64) {
            want_tc = (m >= 7);
        } else if (n <= 512 && k > 4096) {
            want_tc = (m >= 6);
        } else if (n >= 10240) {
            want_tc = (m >= 3);
        } else {
            want_tc = (m >= 4);
        }
    }

    if (want_tc) {
        p.use_custom_gemv = true;
        p.use_tc_mma = true;
        p.split_k = 1;
        p.grid_k = 1;
        p.k_chunk_elems = k;
        p.workspace_bytes = 0;
        p.tc_warps_m = 1;
        p.tc_warp_mtiles = 1;
        p.tc_warp_ntiles = 1;
        p.grid_m = 1;
        if (k < 512) {
            // hc_up 8192x256: 4 independent N-warps (32 rows/block, kWarpsK=1, zero shared memory/sync).
            p.tc_warps_n = 4;
            p.warps_per_row = 1;
            p.rows_per_block = 32;
            p.warps_per_block = 4;
            p.threads_per_block = 128;
            p.grid_n = (n + 31) / 32;
            return p;
        }
        p.tc_warps_n = 1;
        p.rows_per_block = 8;
        if (k < 2048) {
            p.warps_per_row = 4; // e.g. shared_down 2048x512 (4 blocks/SM, REG<=40)
        } else {
            // Lean REG<=64 SM120 TC 16w hits 2-3 blocks/SM (32-48 warps/SM) across all K>=2048 shapes.
            p.warps_per_row = 16;
        }
        p.warps_per_block = p.warps_per_row;
        p.threads_per_block = p.warps_per_block * 32;
        p.grid_n = (n + 7) / 8;
        return p;
    }

    // Scalar custom GEMV covers M = 1..6 (and M = 7..8 for ultra-narrow N <= 64, K >= 1024 gdn_ba).
    const bool allow_narrow_m78 = (m >= 7 && m <= 8 && n <= 64 && k >= 1024 && k <= 2048);
    if (m > kGemvScalarMaxM && !allow_narrow_m78) {
        p.use_custom_gemv = false;
        return p;
    }
    if (m >= 5 && k < 512) {
        p.use_custom_gemv = false;
        return p;
    }
    if (m == 6 && n <= 512 && k >= 4096) {
        p.use_custom_gemv = false;
        return p;
    }

    p.use_custom_gemv = true;
    p.use_tc_mma = false;
    p.split_k = 1;
    p.grid_k = 1;
    p.k_chunk_elems = k;
    p.workspace_bytes = 0;

    if (n <= 512) {
        // Single-block cooperative 1-row/block multi-warp 256-bit (e.g. gdn_ba 64x2048, router 256x2048,
        // hc_down 272x8192, fhc_down 256x8192): 1-row/block preserves full SM utilization.
        p.rows_per_block = 1;
        if (k >= 4096) {
            p.warps_per_row = 8;
        } else if (k >= 1024) {
            p.warps_per_row = (m == 4 && n >= 128 && n <= 256) ? 8 : 4;
        } else if (k >= 512) {
            p.warps_per_row = 2;
        } else {
            p.warps_per_row = 1;
        }
        p.warps_per_block = p.warps_per_row;
        p.threads_per_block = p.warps_per_block * 32;
        p.grid_n = n;
    } else if (n <= 1024) {
        // Medium-small N (e.g. qsa_idx 640x2048, shared_gate_up 1024x2048): 1-row/block.
        p.rows_per_block = 1;
        if (k >= 2048) {
            if (m == 1 && n < 1024) {
                p.warps_per_row = 8;
            } else if ((m == 2 || m == 4) && n == 1024) {
                p.warps_per_row = 2;
            } else {
                p.warps_per_row = 4;
            }
        } else if (k >= 512) {
            p.warps_per_row = 2;
        } else {
            p.warps_per_row = 1;
        }
        p.warps_per_block = p.warps_per_row;
        p.threads_per_block = p.warps_per_block * 32;
        p.grid_n = n;
    } else if (n <= 2048) {
        // Medium N (e.g. out_proj 2048x4096 at M=1..4, mtp_fc 2048x2048, shared_down 2048x512):
        // - K == 512 (M=1..2): 4 independent warps (1 warp/row, 4 rows/block, zero shared memory,
        //   zero __syncthreads(), 100% active lanes — eliminates the 50%-idle warp in 2w).
        // - Otherwise: 1-row/block multi-warp coop 256-bit with streaming L1-bypass/L2-evict-first reads + 256-bit X.
        if (k == 512 && m <= 2 && (k % 16) == 0) {
            p.rows_per_block = 4;
            p.warps_per_row = 1;
            p.warps_per_block = 4;
            p.threads_per_block = 128;
            p.grid_n = (n + 3) / 4;
            return p;
        }
        p.rows_per_block = 1;
        if (k >= 4096) {
            p.warps_per_row = (m == 1) ? 8 : 2;
        } else if (k >= 2048) {
            p.warps_per_row = (m <= 2) ? 2 : 4;
        } else if (k >= 512) {
            p.warps_per_row = 2;
        } else {
            p.warps_per_row = 1;
        }
        p.warps_per_block = p.warps_per_row;
        p.threads_per_block = p.warps_per_block * 32;
        p.grid_n = n;
    } else if (n <= kLtSmallMaxN && k >= 1024) {
        // Wide dense projections at M=1..4 (qkv/qkvz/ple_kv and Hy4.1 K=1024/1536/3072
        // projections such as routed_up/shared_down 3072x1536, engram 12288/15360x1536,
        // L0 q_b_proj 8192x1024, fused dense gate+up 27648x3072):
        // 1-row/block coop 256-bit keeps warps on the same contiguous DRAM row with 256-bit
        // L1::evict_last X loads, dual FP32 accum, full W+X pipeline, and PDL support.
        p.rows_per_block = (m <= 4) ? 1 : 2;
        p.warps_per_row = (m == 4) ? 4 : 2;
        p.warps_per_block = p.warps_per_row;
        p.threads_per_block = p.warps_per_block * 32;
        p.grid_n = (n + p.rows_per_block - 1) / p.rows_per_block;
    } else if (k <= 256 && (k % 16) == 0) {
        // Small-K wide N (hc_up 8192x256):
        // - M=1..2: 1-warp (2 half-warps x 1 row/hw = 2 rows/block, 256-bit L1::evict_last X,
        //   zero shared memory or synchronization).
        // - M>=3: 2-warp (4 half-warps x 2 rows/hw = 8 rows/block).
        if (m <= 2) {
            p.rows_per_block = 2;
            p.warps_per_row = 1;
            p.warps_per_block = 1;
            p.threads_per_block = 32;
            p.grid_n = (n + 1) / 2;
        } else {
            p.rows_per_block = 8;
            p.warps_per_row = 1;
            p.warps_per_block = 2;
            p.threads_per_block = 64;
            p.grid_n = (n + 7) / 8;
        }
    } else {
        // Huge vocab LM Head (248320x2048) and general fallback:
        // 4 warps/block x 2 rows/warp = 8 rows/block, 2x 256-bit reads + 2x x reuse, zero shared memory/sync.
        p.rows_per_block = 8;
        p.warps_per_row = 1;
        p.warps_per_block = 4;
        p.threads_per_block = 128;
        p.grid_n = (n + 7) / 8;
    }
    return p;
}

// Compute exact Split-K [k_begin, k_end) range for split index s.
inline void splitk_range(const GemvPlan& plan, int s, int& k_begin, int& k_end) noexcept {
    k_begin = s * plan.k_chunk_elems;
    k_end = std::min(plan.k, k_begin + plan.k_chunk_elems);
}

// Returns true when `plan` selects a custom SM120 M=1..8 256-bit GEMV or M=1..32
// TC MMA kernel (including M=9..32 Cluster-DSMEM v8 and 2D warp-tiled TC) supporting
// overlapped dependent kernel launch (trigger on epilogue / prefetch weights early) when X and W are 32B-aligned.
inline bool gemm_bf16_supports_pdl(const GemvPlan& plan) noexcept {
    if (!plan.use_custom_gemv || plan.split_k != 1 || plan.tc_cluster_k != 1 ||
        plan.m < 1 || plan.k < 16 || (plan.k % 16) != 0) {
        return false;
    }
    if (plan.use_tc_mma) {
        if (plan.m > 32 || plan.k < 64 || (plan.k % 64) != 0) {
            return false;
        }
        if (plan.m > 8) {
            return !plan.tc_keep_l2_w;
        }
        return true;
    }
    if (plan.m > 8) {
        return false;
    }
    if (plan.rows_per_block == 1 && plan.warps_per_row >= 2 && plan.warps_per_row <= 8) {
        return true;
    }
    if (plan.rows_per_block == 4 && plan.warps_per_row == 1 && plan.warps_per_block == 4 &&
        plan.k >= 512 && plan.m <= 4) {
        return true;
    }
    if (plan.rows_per_block == 2 && plan.warps_per_row == 1 && plan.k <= 256 && plan.m <= 2) {
        return true;
    }
    return false;
}

inline bool gemm_bf16_supports_pdl(int m, int n, int k,
                                   int num_sms = kSm120DefaultSms) noexcept {
    return gemm_bf16_supports_pdl(plan_gemv_splitk(m, n, k, num_sms, 0));
}

// Plan for the fused M=1..64 LM Head GEMV/TC + Greedy Argmax fast path.
// Streams W[N, K] once in registers and emits only per-block (max_val, max_idx)
// per row, followed by a final argmax reduction (saving [M, N] global write+read).
struct LmHeadArgmaxPlan {
    int m = 1;
    int n = 0;
    int k = 0;
    int threads_per_block = 256;
    int warps_per_block = 8;
    int grid_blocks = 0;
    size_t partial_vals_bytes = 0; // [m, grid_blocks] float
    size_t partial_ids_bytes = 0;  // [m, grid_blocks] int32
    size_t total_workspace_bytes = 0; // 256B-aligned
};

// A CPU-only caller cannot query the device. Reserve the default SM120 capacity
// for automatic selection. Both launchers bound the detected count by this plan.
inline constexpr int lm_head_sms(int requested, int detected = kSm120DefaultSms) noexcept {
    return requested > 0 ? requested : std::clamp(detected, 1, kSm120DefaultSms);
}

inline LmHeadArgmaxPlan plan_lm_head_argmax(int n = 248320,
                                            int k = 2048,
                                            int num_sms = kSm120DefaultSms,
                                            int m = 1) noexcept {
    LmHeadArgmaxPlan p{};
    p.m = std::max(1, m);
    p.n = n;
    p.k = k;
    p.threads_per_block = 256;
    p.warps_per_block = 8;
    const int max_useful = (n + p.warps_per_block - 1) / p.warps_per_block;
    // Persistent wave: 4 blocks/SM saturates 188 SMs (752 blocks) while minimizing partial buffer.
    p.grid_blocks = std::max(1, std::min(max_useful, lm_head_sms(num_sms) * 4));
    const size_t total_partials = static_cast<size_t>(p.m) * static_cast<size_t>(p.grid_blocks);
    p.partial_vals_bytes = align_up_bytes(total_partials * sizeof(float),
                                          kGemvWorkspaceAlign);
    p.partial_ids_bytes = align_up_bytes(total_partials * sizeof(int32_t),
                                         kGemvWorkspaceAlign);
    p.total_workspace_bytes = p.partial_vals_bytes + p.partial_ids_bytes;
    return p;
}

// CPU reference: fused M=1 LM Head projection + greedy argmax (lower-ID tie-break,
// rounds each dot product to BF16 before comparison to match unfused GEMV + argmax).
inline int32_t lm_head_greedy_argmax_cpu(
    std::span<const uint16_t> x, // [K]
    std::span<const uint16_t> w, // [N, K]
    int n, int k) {
    if (n <= 0 || k <= 0 ||
        static_cast<int>(x.size()) < k ||
        static_cast<int>(w.size()) < n * k) {
        throw std::invalid_argument("lm_head_greedy_argmax_cpu: invalid shapes");
    }
    float best_val = -1.0f / 0.0f;
    int32_t best_id = 0;
    for (int col = 0; col < n; ++col) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
            acc += bf16_bits_to_f32(x[kk]) * bf16_bits_to_f32(w[col * k + kk]);
        }
        const float logit = round_bf16_f32(acc);
        if (col == 0 || logit > best_val) {
            best_val = logit;
            best_id = col;
        }
    }
    return best_id;
}

// CPU reference: batched fused LM Head projection + greedy argmax for M rows.
inline void lm_head_greedy_argmax_batched_cpu(
    std::span<const uint16_t> x, // [M, K]
    std::span<const uint16_t> w, // [N, K]
    std::span<int32_t> out_ids,  // [M]
    int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0 ||
        static_cast<int>(x.size()) < m * k ||
        static_cast<int>(w.size()) < n * k ||
        static_cast<int>(out_ids.size()) < m) {
        throw std::invalid_argument("lm_head_greedy_argmax_batched_cpu: invalid shapes");
    }
    for (int row = 0; row < m; ++row) {
        out_ids[row] = lm_head_greedy_argmax_cpu(
            x.subspan(static_cast<size_t>(row) * k, static_cast<size_t>(k)), w, n, k);
    }
}

// Plan for fused batched M=1..32 LM Head BF16 projection + exact Top-K (1 <= top_k <= 64).
// Streams W[N, K] once with strict FP32 accum and emits only per-block top_k (float val, int32 id)
// partials per row, followed by an 8-warp parallel tree-merge reduction — ZERO [M, N] logits DRAM!
struct LmHeadTopKPlan {
    int m = 1;
    int n = 0;
    int k = 0;
    int top_k = 1;
    int threads_per_block = 256;
    int warps_per_block = 8;
    int grid_blocks = 0;
    size_t partial_vals_bytes = 0;   // [m, grid_blocks, top_k] float (256B-aligned)
    size_t partial_ids_bytes = 0;    // [m, grid_blocks, top_k] int32 (256B-aligned)
    size_t total_workspace_bytes = 0; // 256B-aligned
};

inline LmHeadTopKPlan plan_lm_head_topk(int n = 248320,
                                        int k = 2048,
                                        int top_k = kLmHeadMaxTopK,
                                        int m = 1,
                                        int num_sms = kSm120DefaultSms) noexcept {
    LmHeadTopKPlan p{};
    p.m = std::max(1, m);
    p.n = n;
    p.k = k;
    p.top_k = std::max(1, std::min(top_k, kLmHeadMaxTopK));
    p.threads_per_block = 256;
    p.warps_per_block = 8;
    // Each thread block step processes 8 warps x 8 N-rows = 64 vocab tokens.
    const int max_useful = (n + 63) / 64;
    // 2 blocks/SM (376 blocks on 188 SMs) fills 1.0 exact persistent wave at 2 blocks/SM
    // occupancy (eliminating the 1.5-wave tail of 3 blocks/SM and cutting step-2 partials 33%).
    p.grid_blocks = std::max(1, std::min(max_useful, lm_head_sms(num_sms) * 2));
    const size_t total_partials =
        static_cast<size_t>(p.m) * static_cast<size_t>(p.grid_blocks) *
        static_cast<size_t>(p.top_k);
    p.partial_vals_bytes = align_up_bytes(total_partials * sizeof(float), kGemvWorkspaceAlign);
    p.partial_ids_bytes = align_up_bytes(total_partials * sizeof(int32_t), kGemvWorkspaceAlign);
    p.total_workspace_bytes = p.partial_vals_bytes + p.partial_ids_bytes;
    return p;
}

// CPU reference: batched fused LM Head projection + exact sorted Top-K (1 <= top_k <= 64).
// Rounds each FP32 dot product to BF16 before comparison (matching unfused GEMV + topk) and
// breaks exact value ties by lower token ID.
inline void lm_head_topk_bf16_batched_cpu(
    std::span<const uint16_t> x, // [M, K]
    std::span<const uint16_t> w, // [N, K]
    std::span<float> out_vals,   // [M, top_k]
    std::span<int32_t> out_ids,  // [M, top_k]
    int m, int n, int k, int top_k) {
    if (m <= 0 || n <= 0 || k <= 0 || top_k <= 0 || top_k > kLmHeadMaxTopK || top_k > n ||
        static_cast<int>(x.size()) < m * k ||
        static_cast<int>(w.size()) < n * k ||
        static_cast<int>(out_vals.size()) < m * top_k ||
        static_cast<int>(out_ids.size()) < m * top_k) {
        throw std::invalid_argument("lm_head_topk_bf16_batched_cpu: invalid shapes");
    }
    struct Entry {
        float val;
        int32_t id;
    };
    auto better = [](const Entry& a, const Entry& b) noexcept {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    Entry buf[kLmHeadMaxTopK];
    for (int row = 0; row < m; ++row) {
        int count = 0;
        for (int col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                acc += bf16_bits_to_f32(x[row * k + kk]) * bf16_bits_to_f32(w[col * k + kk]);
            }
            const Entry cand{round_bf16_f32(acc), col};
            if (count < top_k) {
                buf[count++] = cand;
                for (int i = count - 1; i > 0 && better(buf[i], buf[i - 1]); --i) {
                    std::swap(buf[i], buf[i - 1]);
                }
            } else if (better(cand, buf[top_k - 1])) {
                buf[top_k - 1] = cand;
                for (int i = top_k - 1; i > 0 && better(buf[i], buf[i - 1]); --i) {
                    std::swap(buf[i], buf[i - 1]);
                }
            }
        }
        for (int j = 0; j < top_k; ++j) {
            out_vals[static_cast<size_t>(row) * top_k + j] = buf[j].val;
            out_ids[static_cast<size_t>(row) * top_k + j] = buf[j].id;
        }
    }
}

// CPU reference: Y[M, N] = X[M, K] @ W[N, K]^T with FP32 accumulation and BF16 output.
inline void gemm_bf16_cpu(
    std::span<const uint16_t> x, // [M, K]
    std::span<const uint16_t> w, // [N, K]
    std::span<uint16_t> y,       // [M, N]
    int m, int n, int k) {
    if (m < 0 || n < 0 || k < 0 ||
        static_cast<int>(x.size()) < m * k ||
        static_cast<int>(w.size()) < n * k ||
        static_cast<int>(y.size()) < m * n) {
        throw std::invalid_argument("gemm_bf16_cpu: invalid shapes");
    }
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                acc += bf16_bits_to_f32(x[row * k + kk]) * bf16_bits_to_f32(w[col * k + kk]);
            }
            y[row * n + col] = f32_to_bf16_bits(acc);
        }
    }
}

// CPU reference: fused BF16 Gate+Up projection + SwiGLU activation:
//   Y[m, n] = bf16(SiLU(bf16(X[m,:] @ W_gate[n,:]^T)) * bf16(X[m,:] @ W_up[n,:]^T))
// Strict FP32 accumulation and BF16 output, matching unfused BF16 GEMM + dense SwiGLU.
inline void gemm_bf16_gate_up_swiglu_cpu(
    std::span<const uint16_t> x,       // [M, K]
    std::span<const uint16_t> w_gate,  // [N, K]
    std::span<const uint16_t> w_up,    // [N, K]
    std::span<uint16_t> y,             // [M, N]
    int m, int n, int k) {
    if (m < 0 || n < 0 || k < 0 ||
        static_cast<size_t>(x.size()) < static_cast<size_t>(m) * static_cast<size_t>(k) ||
        static_cast<size_t>(w_gate.size()) < static_cast<size_t>(n) * static_cast<size_t>(k) ||
        static_cast<size_t>(w_up.size()) < static_cast<size_t>(n) * static_cast<size_t>(k) ||
        static_cast<size_t>(y.size()) < static_cast<size_t>(m) * static_cast<size_t>(n)) {
        throw std::invalid_argument("gemm_bf16_gate_up_swiglu_cpu: invalid shapes");
    }
    for (int row = 0; row < m; ++row) {
        const size_t x_off = static_cast<size_t>(row) * static_cast<size_t>(k);
        const size_t y_off = static_cast<size_t>(row) * static_cast<size_t>(n);
        for (int col = 0; col < n; ++col) {
            const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(k);
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                const float xv = bf16_bits_to_f32(x[x_off + kk]);
                acc_g += xv * bf16_bits_to_f32(w_gate[w_off + kk]);
                acc_u += xv * bf16_bits_to_f32(w_up[w_off + kk]);
            }
            const float gb = round_bf16_f32(acc_g);
            const float ub = round_bf16_f32(acc_u);
            const float silu = gb * sigmoid_f32(gb);
            y[y_off + col] = f32_to_bf16_bits(silu * ub);
        }
    }
}

// Deterministic zero-overhead SM120 scoring for strict-FP32 REDUCTION_SCHEME_NONE
// Deterministic zero-overhead SM120 latency-based scoring for strict-FP32
// cublasLtMatmul candidates at M >= kLtMinM (65..255 chunked/incremental prefill
// and M >= 256 prefill; NO live GPU timing loop).
// Models single-wave latency for SM120 cuBLASLt cutlass_80 algo_id=21 using
// T_wave = T_fixed(tile) + slope(tile, stages, occupancy) * K_eff, exact SM wave
// quantization ceil(blocks / (num_sms * occ)), GigaThread 2-block/SM packing transition on
// TILE_64x64 32x6 (s=12) vs 1-block/SM 32x10 (s=25) for 128 < blocks <= num_sms, and FP32
// COMPUTE_TYPE split-K reduction cost when split_k > 1.
// Returns score = 1000 / est_us (higher score = faster kernel).
struct LtAlgoScoreInput {
    int algo_id = 0;
    int tile_id = 0;
    int stages_id = 0;
    int heuristic_idx = 0;
};

inline bool lt_tile_dims_and_peak(int tile_id, int& tile_n, int& tile_m, float& peak_rel) noexcept {
    // Note: in column-major Y^T[N, M] = W^T[N, K] @ X^T[K, M], TILE_AxB spans (N=A, M=B).
    switch (tile_id) {
        case 24: tile_n = 256; tile_m = 128; peak_rel = 1.00f; return true; // TILE_256x128
        case 23: tile_n = 128; tile_m = 256; peak_rel = 1.00f; return true; // TILE_128x256
        case 20: tile_n = 128; tile_m = 128; peak_rel = 0.91f; return true; // TILE_128x128
        case 19: tile_n = 64;  tile_m = 256; peak_rel = 0.90f; return true; // TILE_64x256
        case 21: tile_n = 256; tile_m = 64;  peak_rel = 0.90f; return true; // TILE_256x64
        case 18: tile_n = 128; tile_m = 64;  peak_rel = 0.86f; return true; // TILE_128x64
        case 17: tile_n = 64;  tile_m = 128; peak_rel = 0.86f; return true; // TILE_64x128
        case 15: tile_n = 64;  tile_m = 64;  peak_rel = 0.58f; return true; // TILE_64x64
        case 16: tile_n = 128; tile_m = 32;  peak_rel = 0.55f; return true; // TILE_128x32
        case 14: tile_n = 32;  tile_m = 128; peak_rel = 0.55f; return true; // TILE_32x128
        case 12: tile_n = 32;  tile_m = 64;  peak_rel = 0.45f; return true; // TILE_32x64
        case 13: tile_n = 64;  tile_m = 32;  peak_rel = 0.45f; return true; // TILE_64x32
        case 11: tile_n = 32;  tile_m = 32;  peak_rel = 0.17f; return true; // TILE_32x32
        default: tile_n = 0;   tile_m = 0;   peak_rel = 0.40f; return false;
    }
}

inline float lt_tile_fixed_us_sm120(int tile_id) noexcept {
    switch (tile_id) {
        case 23:
        case 24:
            return 2.40f;
        case 19:
        case 20:
        case 21:
            return 1.70f;
        case 17:
        case 18:
            return 1.85f;
        case 15:
        case 14:
        case 16:
            return 1.50f;
        case 12:
        case 13:
            return 1.35f;
        case 11:
            return 1.20f;
        default:
            return 2.00f;
    }
}

inline float lt_stages_factor_sm120(int tile_id,
                                    int stages_id,
                                    int64_t k_per_split = 0,
                                    int64_t waves = 1) noexcept {
    // STAGES enum IDs from cublasLt.h (CUDA 13.0 / cuBLASLt 13.1):
    // 32x3=9, 32x4=10, 32x5=11, 32x6=12, 64x1..64x6=13..18, 128x1=19, 128x2=20, 32x10=25.
    if (tile_id == 23 || tile_id == 24) {
        return (stages_id == 9) ? 1.00f : 0.90f; // 32x3
    }
    if (tile_id == 20) {
        // Select pipeline depth using K per split and the wave count.
        if (k_per_split >= 2048 && (waves >= 3 || k_per_split >= 8192)) {
            if (stages_id == 15) return 1.030f; // 64x3
            if (stages_id == 12) return 1.025f; // 32x6
            if (stages_id == 11) return 1.010f; // 32x5
            if (stages_id == 10) return 1.00f;  // 32x4
            if (stages_id >= 13 && stages_id <= 18) return 0.94f;
            return 0.90f;
        }
        if (k_per_split >= 512) {
            if (stages_id == 12) return 1.025f; // 32x6
            if (stages_id == 15) return 1.020f; // 64x3
            if (stages_id == 11) return 1.010f; // 32x5
            if (stages_id == 10) return 1.00f;  // 32x4
            if (stages_id >= 13 && stages_id <= 18) return 0.94f;
            return 0.90f;
        }
        if (stages_id == 10) return 1.00f; // 32x4 (fastest on short K < 512)
        if (stages_id == 11 || stages_id == 12) return 0.98f;
        if (stages_id >= 13 && stages_id <= 18) return 0.92f;
        return 0.90f;
    }
    if (tile_id == 19 || tile_id == 21) {
        if (stages_id == 10) return 1.00f;
        if (stages_id == 11 || stages_id == 12) return 0.96f;
        if (stages_id >= 13 && stages_id <= 18) return 0.88f;
        return 0.90f;
    }
    if (tile_id == 17 || tile_id == 18) {
        // Prefer 64x4 (16) for K >= 512.
        if (k_per_split >= 512) {
            if (stages_id == 16) return 1.035f; // 64x4
            if (stages_id == 15) return 1.015f; // 64x3
            if (stages_id == 12) return 1.00f;  // 32x6
            if (stages_id >= 9 && stages_id <= 11) return 0.96f;
            return 0.90f;
        }
        if (stages_id == 12) return 1.00f; // 32x6
        if (stages_id == 10 || stages_id == 11 || stages_id == 9) return 0.96f;
        if (stages_id >= 13 && stages_id <= 18) return 0.90f;
        return 0.90f;
    }
    if (tile_id == 15) {
        if (stages_id == 12) return 1.00f; // 32x6 (2 blocks/SM)
        if (k_per_split >= 1024) {
            if (stages_id == 18) return 1.005f; // 64x6 (1 block/SM)
            if (stages_id == 25) return 1.000f; // 32x10 (1 block/SM)
        } else {
            if (stages_id == 25) return 0.996f; // 32x10 (1 block/SM)
            if (stages_id == 18) return 0.990f; // 64x6
        }
        if (stages_id >= 13 && stages_id <= 17) return 0.82f;
        return 0.88f;
    }
    if (tile_id == 11) {
        if (stages_id == 20) return 1.00f; // 128x2
        if (stages_id == 14) return 0.98f; // 64x2
        if (stages_id == 13 || stages_id == 19) return 0.94f; // 64x1 / 128x1
        return 0.88f;
    }
    if (stages_id >= 7 && stages_id <= 12) return 0.98f;
    if (stages_id == 25) return 0.98f;
    if (stages_id >= 13 && stages_id <= 18) return 0.88f;
    return 0.90f;
}

inline float lt_score_sm120_candidate(int m, int n, int k,
                                      const LtAlgoScoreInput& c,
                                      int num_sms = kSm120DefaultSms,
                                      int split_k = 1) noexcept {
    int tile_n = 0;
    int tile_m = 0;
    float peak_rel = 0.40f;
    if (num_sms <= 0 || m <= 0 || n <= 0 || k <= 0 ||
        !lt_tile_dims_and_peak(c.tile_id, tile_n, tile_m, peak_rel)) {
        return 1.0e-3f;
    }
    const int sk = std::max(1, split_k);
    const int64_t grid_n = (static_cast<int64_t>(n) + tile_n - 1) / tile_n;
    const int64_t grid_m = (static_cast<int64_t>(m) + tile_m - 1) / tile_m;
    const int64_t ctas = grid_n * grid_m * static_cast<int64_t>(sk);

    // Model the transition to packing two blocks per SM.
    const int64_t pack_thresh =
        (sk > 1) ? (static_cast<int64_t>(num_sms) / 2)
                 : ((static_cast<int64_t>(num_sms) * 2) / 3 - 1);
    int64_t waves = 1;
    float area_per_wave = static_cast<float>(tile_n * tile_m);
    float eff_peak = peak_rel;

    if (c.tile_id == 15 && c.stages_id == 12) {
        if (ctas <= pack_thresh) {
            waves = 1;
            area_per_wave = static_cast<float>(tile_n * tile_m);
            eff_peak = 0.68f;
        } else {
            const int64_t wave_slots = static_cast<int64_t>(num_sms) * 2;
            waves = (ctas + wave_slots - 1) / wave_slots;
            area_per_wave = static_cast<float>(tile_n * tile_m * 2);
            eff_peak = 0.70f;
        }
    } else if (c.tile_id == 15) {
        waves = (ctas + num_sms - 1) / num_sms;
        area_per_wave = static_cast<float>(tile_n * tile_m);
        eff_peak = (waves == 1) ? 0.64f : 0.56f;
    } else if (c.tile_id == 11) {
        const int64_t occ = (c.stages_id == 20) ? 2 :
                            ((c.stages_id == 14 || c.stages_id == 19) ? 5 :
                             ((c.stages_id == 13) ? 9 : 10));
        const int64_t wave_slots = static_cast<int64_t>(num_sms) * occ;
        waves = (ctas + wave_slots - 1) / wave_slots;
        const int64_t active =
            std::min<int64_t>(occ, std::max<int64_t>(1, (ctas + num_sms - 1) / num_sms));
        area_per_wave = static_cast<float>(tile_n * tile_m) * static_cast<float>(active);
        eff_peak = peak_rel;
    } else {
        waves = (ctas + num_sms - 1) / num_sms;
        area_per_wave = static_cast<float>(tile_n * tile_m);
        if (c.tile_id == 23 || c.tile_id == 24) {
            // 1-wave 128x256/256x128 runs at peak boost; sustained multi-wave drops slightly vs square 128x128.
            eff_peak = (waves >= 2) ? 0.98f : 1.00f;
        } else if (c.tile_id == 17 || c.tile_id == 18) {
            // Lower arithmetic intensity (85.3 vs 170.7) degrades under heavy multi-wave L2 contention
            // (e.g. >= 4 waves like gdn_qkvz M=512 = 768 blocks = 4.09w, or 512 blocks = 2.72w on
            // out_proj M=2048 / sh_gateup M=4096), whereas sparse-tail 2-3w (gdn_qkvz M=256 = 2.04w)
            // stays near single-wave peak (0.81f on SM120).
            const int64_t rem = ctas % num_sms;
            const bool heavy_multiwave = (waves >= 2) && (waves >= 4 || rem == 0 || rem * 2 >= num_sms);
            eff_peak = heavy_multiwave ? 0.72f : 0.81f;
        } else {
            eff_peak = peak_rel;
        }
    }

    const int64_t k_per_split = (static_cast<int64_t>(k) + sk - 1) / sk;
    const int k_step = (c.stages_id >= 13 && c.stages_id <= 18) ? 64 :
                       ((c.stages_id >= 19 && c.stages_id <= 24) ? 128 : 32);
    const int64_t k_eff = ((k_per_split + k_step - 1) / k_step) * k_step;

    // Prefer the cutlass_80 BF16 Tensor Core algorithm (algo_id=21).
    const float algo_factor = (c.algo_id == 21) ? 1.00f : ((c.algo_id == 23) ? 0.85f : 0.92f);
    const float stage_factor =
        lt_stages_factor_sm120(c.tile_id, c.stages_id, k_per_split, (sk > 1 && c.tile_id == 20) ? std::max<int64_t>(waves, 3) : waves);

    // Latency scale per 1000 K for 32768-element tiles at peak_rel=1.0.
    constexpr float kUsPerElemK = 0.02254f / 32768.0f;
    const float slope = (area_per_wave * kUsPerElemK) / (eff_peak * stage_factor * algo_factor);
    const float t_fixed = lt_tile_fixed_us_sm120(c.tile_id);
    float est_us = 1.20f + static_cast<float>(waves) * (t_fixed + slope * static_cast<float>(k_eff));

    if (sk > 1) {
        const float ws_mib =
            static_cast<float>(4.0 * static_cast<double>(m) * static_cast<double>(n) *
                               static_cast<double>(sk)) /
            static_cast<float>(1024.0 * 1024.0);
        // L2-resident FP32 partials (<= 10 MiB on SM120 128 MiB L2) incur light reduction cost;
        // large FP32 partial buffers (> 10 MiB) spill L2 and incur heavy DRAM reduction traffic.
        const float large_ws_extra = std::max(0.0f, ws_mib - 10.0f) * 0.75f;
        // Tall 1-column grids (grid_n == 1, e.g. gdn_ba M=4096/8192) with > 4.5 MiB FP32 partials
        // suffer narrow-row splitKreduce overhead vs sk=1/low-sk tiles.
        const float narrow_col_extra =
            (grid_n == 1) ? (std::max(0.0f, ws_mib - 4.5f) * 2.00f) : 0.0f;
        est_us += 1.35f + 0.18f * ws_mib + large_ws_extra + narrow_col_extra +
                  0.015f * static_cast<float>(sk);
        if (sk >= 3 && (static_cast<int64_t>(k) % (static_cast<int64_t>(sk) * k_step)) != 0) {
            est_us += 3.20f; // uneven split-K slice imbalance (e.g. sk=5/9/11 vs exact divisor)
        }
    }

    // Tiny deterministic tie-breakers: prefer square 128x128, then orientation-matched 64x128/128x64 and 128x256.
    if (c.tile_id == 20) {
        est_us -= 0.02f;
    } else if ((c.tile_id == 17 && m >= n) || (c.tile_id == 18 && n > m) || c.tile_id == 23) {
        est_us -= 0.01f;
    }
    est_us += 1.0e-4f * static_cast<float>(std::max(0, c.heuristic_idx));
    return 1000.0f / std::max(0.1f, est_us);
}

inline int lt_preferred_stages_sm120(int tile_id) noexcept {
    switch (tile_id) {
        case 23:
        case 24:
            return 9;  // CUBLASLT_MATMUL_STAGES_32x3
        case 19:
        case 20:
        case 21:
            return 10; // CUBLASLT_MATMUL_STAGES_32x4
        case 17:
        case 18:
            return 12; // CUBLASLT_MATMUL_STAGES_32x6
        case 15:
            return 12; // CUBLASLT_MATMUL_STAGES_32x6
        default:
            return 0;
    }
}

// Deterministic zero-overhead SM120 scoring for small-M (5 <= M <= 64) strict-FP32
// cublasLtMatmul candidates (allows CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE split-K).
// Favor deep pipelines and moderate split-K values for graph replay.
// - Continuous split-K penalty prefers moderate split-K (e.g. sk=8 TILE_64x64 32x10 on
//   out_proj 2048x4096 and sk=38 128x2 on hc_down 272x8192) over high-split-K bloat.
// - Penalizes tiny TILE_16x16 (5) on wide N so it can never downgrade TILE_64x64.
inline float lt_score_sm120_small_candidate(int m, int n, int k,
                                            const LtAlgoScoreInput& c,
                                            int split_k) noexcept {
    (void)k;
    const float algo_factor = (c.algo_id == 21) ? 1.00f : ((c.algo_id == 23) ? 0.85f : 0.90f);
    float stage_bonus = 0.0f;
    switch (c.stages_id) {
        case 12: // 32x6
        case 25: // 32x10
        case 20: // 128x2
            stage_bonus = 0.09f;
            break;
        case 9:  // 32x3
        case 10: // 32x4
        case 11: // 32x5
            stage_bonus = 0.04f;
            break;
        case 13: // 64x1
        case 14: // 64x2
            stage_bonus = 0.03f;
            break;
        case 7:  // 32x1
        case 8:  // 32x2
        case 15: // 64x3
        case 16: // 64x4
        case 17: // 64x5
        case 18: // 64x6
        case 19: // 128x1
            stage_bonus = 0.00f;
            break;
        default:
            stage_bonus = 0.01f;
            break;
    }
    int tile_n = 0;
    int tile_m = 0;
    float peak_rel = 0.0f;
    float tile_penalty = 0.0f;
    if (c.tile_id == 5 && (n >= kLtSmallMaxN || (m > kLtSmallNarrowMaxM && n >= 4096))) {
        tile_penalty = 0.12f;
    } else if (lt_tile_dims_and_peak(c.tile_id, tile_n, tile_m, peak_rel) &&
               tile_m >= 128 && m <= kLtSmallMaxM) {
        // Avoid tiles whose M-dimension (>= 128) wastes >= 50% of MMA work for M <= 64.
        tile_penalty = 0.08f;
    }
    const float sk_penalty =
        std::min(0.06f, 0.0008f * static_cast<float>(std::max(0, split_k - 1)));
    const float hidx_penalty = 0.022f * static_cast<float>(std::max(0, c.heuristic_idx));
    return algo_factor + stage_bonus - tile_penalty - sk_penalty - hidx_penalty;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Pre-warm the strict-FP32 cublasLt heuristic cache for (m, n, k) on the current device.
// Safe to call before CUDA Graph capture; no-op (returns false) outside Lt ranges or during capture.
bool warmup_gemm_bf16_lt(
    int m,
    int n,
    int k,
    size_t workspace_bytes = kLtMaxWorkspaceBytes,
    cudaStream_t stream = nullptr);

// Row-major Y[M, N] = X[M, K] @ W[N, K]^T.
// - M = 1..6 (aligned K, shape-gated at M=5,6): custom SM120 256-bit BF16 GEMV (strict FP32
//   accum; 1/2-row cooperative multi-warp, half-warp 256-bit for K<=256, and 2-row-per-warp 256-bit for LM Head).
// - 5 <= M <= 64 (shape-gated, aligned, when not handled by custom GEMV): deterministic cached
//   strict-FP32 cublasLtMatmul allowing COMPUTE_TYPE FP32 split-K reduction for split-K-benefiting
//   projections (excludes LM Head N > 16384 and M <= 16 wide-N/short-K shapes where cublasGemmEx matches).
// - M >= 65 (aligned): deterministic cached strict-FP32 cublasLtMatmul
//   (CUBLAS_COMPUTE_32F, CUDA_R_32F, CUBLASLT_MATMUL_DESC_FAST_ACCUM = 0, selecting the
//   highest-scoring valid strict-FP32 candidate via lt_score_sm120_candidate across
//   heuristics, canonical SM120 algo_id=21 K=32 stage tiles, and under-saturated FP32
//   COMPUTE_TYPE split-K twins, falling back cleanly to cublasGemmEx if unaligned/invalid).
//   Zero live GPU autotuning.
// - Unaligned shapes (or M=7..64 outside small-M gate): cublasGemmEx (CUBLAS_COMPUTE_32F,
//   CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION).
// - Zero cudaMalloc during inference; workspace is caller-provided (nullable -> ws=0).
void gemm_bf16(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// Explicit launcher for custom Split-K GEMV (exposed for direct unit/bench calls).
void launch_gemv_bf16_splitk(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float* partials,
    const GemvPlan& plan,
    cudaStream_t stream);

// Opt-in SM120 overlapped-launch variant of gemm_bf16 for chained M=1..8
// decode GEMVs (or when preceded by an overlapped-launch producer kernel on the same stream).
// Equivalent to gemm_bf16_pdl(..., stream, /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms).
// Falls back cleanly to standard gemm_bf16 outside custom M=1..8 32B-aligned paths.
void gemm_bf16_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// Additive SM120 overlapped-launch overload with explicit producer/consumer control for HC <-> GDN/QSA chaining:
// - pdl_wait=true: launches via cudaLaunchKernelEx with
//   cudaLaunchAttributeProgrammaticStreamSerialization=1, prefetches immutable weights W
//   before cudaGridDependencySynchronize(), and NEVER reads X before waiting on the predecessor.
// - pdl_trigger=true: emits cudaTriggerProgrammaticLaunchCompletion() on ALL
//   exit paths (including early-return OOB thread blocks) so downstream overlapped consumers hide
//   launch latency + weight prefetches with this kernel's epilogue.
// - Covers custom M=1..8 BF16 GEMV & M=1..32 SM120 TC MMA kernels (incl. Cluster-DSMEM v8);
//   falls back cleanly to gemm_bf16 when (!pdl_wait && !pdl_trigger) or outside supported paths.
void gemm_bf16_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms = kSm120DefaultSms);

// Opt-in greedy verification for a single sequence. M=2..8 uses the M=1
// decode reduction order, including the grouping of K across lanes and warps.
// Unsupported layouts replay individual rows. Other M use gemm_bf16_pdl.
void gemm_bf16_ar_verify_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms = kSm120DefaultSms);

// Greedy verification for 2 <= ar_batch <= 8 and 2 <= M <= 32.
// ar_batch is the physical row count of the corresponding ordinary decode.
// Aligned Qwen4 projections accept ragged M. Other layouts require complete
// AR groups for exact replay. Use gemm_bf16_ar_verify_pdl for a single sequence.
void gemm_bf16_batched_ar_verify_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int ar_batch,
    int num_sms = kSm120DefaultSms);

// Fused BF16 Gate+Up projection + SwiGLU activation in a single kernel launch:
//   Y[M, N] = bf16(SiLU(bf16(X @ W_gate^T)) * bf16(X @ W_up^T))
// Strict FP32 accumulation (ZERO TF32), zero [M, 2N] intermediate DRAM round-trip, zero workspace.
// - M = 1..3 (K % 16 == 0, 32B-aligned): SM120 256-bit cooperative dual-weight GEMV (reads X once).
// - M = 4..32+ (K % 64 == 0, 32B-aligned): SM120 zero-shuffle BF16 Tensor Core MMA (strict FP32).
// - Any other shape/alignment: general strict-FP32 fused fallback kernel.
// Supports optional SM120 overlapped kernel launch (pdl_wait / pdl_trigger).
void gemm_bf16_gate_up_swiglu(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* w_up,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = false,
    int num_sms = kSm120DefaultSms);

// Fused batched M=1..64 LM Head BF16 projection + Greedy Argmax fast path (ZERO [M, N] logits DRAM).
// Streams W[N, K] once with streaming 256-bit L2::128B loads (SM120 BF16 TC with strict IEEE FP32
// accum), computes all M FP32 dot products per weight row simultaneously, rounds each logit to BF16
// in registers before comparison (matching unfused GEMM + argmax), and breaks exact ties by lower ID.
void launch_lm_head_greedy_argmax_batched(
    const __nv_bfloat16* x,       // [M, K] BF16, 16B aligned
    const __nv_bfloat16* w,       // [N, K] BF16, 16B aligned (K % 8 == 0)
    int32_t* out_token_ids,       // [M] device output
    void* workspace,              // >= plan_lm_head_argmax(n, k, num_sms, m).total_workspace_bytes
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// Fused M=1 LM Head GEMV + Greedy Argmax fast path (no full [N] logits buffer written).
// Kept 100% API-compatible; delegates to launch_lm_head_greedy_argmax_batched(..., m=1, ...).
void launch_lm_head_greedy_argmax(
    const __nv_bfloat16* x,       // [K] BF16, 16B aligned
    const __nv_bfloat16* w,       // [N, K] BF16, 16B aligned (K % 8 == 0)
    int32_t* out_token_id,        // [1] device output
    void* workspace,              // >= plan_lm_head_argmax(n, k, num_sms).total_workspace_bytes
    size_t workspace_bytes,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// Fused batched M=1..32 LM Head BF16 projection + exact Top-K (1 <= top_k <= 64).
// Strict BF16 weights + IEEE FP32 accumulation; ZERO [M, N] logits DRAM write/read!
// Emits sorted descending top_k (float val, int32 id) per row (ties broken by lower ID).
void launch_lm_head_topk_bf16_batched(
    const __nv_bfloat16* x,       // [M, K] BF16, 16B aligned (32B preferred for TC path)
    const __nv_bfloat16* w,       // [N, K] BF16, 16B aligned (32B preferred; K % 8 == 0)
    float* out_vals,              // [M, top_k] device output (BF16-rounded logits, descending)
    int32_t* out_ids,             // [M, top_k] device output (lower-ID tie-break)
    void* workspace,              // >= plan_lm_head_topk(n, k, top_k, m, num_sms).total_workspace_bytes
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    int top_k,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
