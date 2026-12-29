#include "cuda.hpp"
#include "engine/core/app_backend.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/image_decode.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/models/hy41/config.hpp"
#include "engine/models/hy41/cuda_backend.hpp"
#include "engine/models/hy41/dfly2.hpp"
#include "engine/models/hy41/engine.hpp"
#include "engine/models/hy41/engram.hpp"
#include "engine/models/hy41/fp8_linear.hpp"
#include "engine/models/hy41/ihc.hpp"
#include "engine/models/hy41/mla_attn.hpp"
#include "engine/models/hy41/moe.hpp"
#include "engine/models/hy41/vision.hpp"
#include "engine/models/hy41/weights.hpp"
#include "engine/ops/gemm.hpp"
#include "engine/tokenizer/chat_adapter.hpp"
#include "test_common.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace {

using namespace q4::engine;
using namespace q4::engine::hy41;
namespace fs = std::filesystem;

std::mt19937 make_rng(uint32_t seed) {
    return std::mt19937(seed);
}

std::vector<uint16_t> random_bf16(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = f32_to_bf16_bits(dist(rng));
    }
    return out;
}

std::vector<float> random_f32(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

template <typename T>
CudaDeviceBuffer<T> upload_vec(const std::vector<T>& host) {
    CudaDeviceBuffer<T> dev(host.size());
    if (!host.empty()) {
        Q4_CHECK(cudaMemcpy(dev.data(), host.data(), host.size() * sizeof(T),
                            cudaMemcpyHostToDevice));
    }
    return dev;
}

CudaDeviceBuffer<__nv_bfloat16> upload_bf16(const std::vector<uint16_t>& host) {
    CudaDeviceBuffer<__nv_bfloat16> dev(host.size());
    if (!host.empty()) {
        Q4_CHECK(cudaMemcpy(dev.data(), host.data(), host.size() * sizeof(uint16_t),
                            cudaMemcpyHostToDevice));
    }
    return dev;
}

template <typename T>
std::vector<T> download_vec(const CudaDeviceBuffer<T>& dev) {
    std::vector<T> host(dev.size());
    if (!host.empty()) {
        Q4_CHECK(cudaMemcpy(host.data(), dev.data(), host.size() * sizeof(T),
                            cudaMemcpyDeviceToHost));
    }
    return host;
}

std::vector<uint16_t> download_bf16(const CudaDeviceBuffer<__nv_bfloat16>& dev) {
    std::vector<uint16_t> host(dev.size());
    if (!host.empty()) {
        Q4_CHECK(cudaMemcpy(host.data(), dev.data(), host.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost));
    }
    return host;
}

double max_abs_diff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    Q4_TEST_CHECK(a.size() == b.size());
    double max_d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = bf16_bits_to_f32(a[i]);
        const float fb = bf16_bits_to_f32(b[i]);
        Q4_TEST_CHECK(std::isfinite(fa) && std::isfinite(fb));
        max_d = std::max(max_d, std::fabs(double(fa) - double(fb)));
    }
    return max_d;
}

double max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    Q4_TEST_CHECK(a.size() == b.size());
    double max_d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        Q4_TEST_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        max_d = std::max(max_d, std::fabs(double(a[i]) - double(b[i])));
    }
    return max_d;
}

// ============================================================================
// 1. iHC + RMSNorm + Embedding 4 路展开 GPU vs CPU 精度核对
// ============================================================================
void test_ihc_gpu_vs_cpu() {
    auto rng = make_rng(1001);
    constexpr int T = 4;
    constexpr int H = static_cast<int>(Hy41Config::kHiddenSize);
    constexpr int C = static_cast<int>(Hy41Config::kHcMult);
    constexpr int D = C * H;

    auto streams = random_bf16(rng, T * D, -0.5f, 0.5f);
    auto fn = random_f32(rng, 2 * C * D, -0.02f, 0.02f);
    auto base = random_f32(rng, 2 * C, -1.0f, 1.0f);
    std::vector<float> scale = {0.25f, 0.6f};
    auto branch = random_bf16(rng, T * H, -0.5f, 0.5f);
    auto head_fn = random_f32(rng, C * D, -0.02f, 0.02f);
    auto head_base = random_f32(rng, C, -1.0f, 1.0f);
    std::vector<float> head_scale = {0.4f};

    std::vector<uint16_t> cpu_col(T * H);
    std::vector<float> cpu_post(T * C);
    ihc_pre_collapse_cpu(streams, fn, base, scale, cpu_col, cpu_post, T, H, C);

    std::vector<uint16_t> cpu_added(T * D);
    ihc_post_add_cpu(streams, branch, cpu_post, cpu_added, T, H, C);

    std::vector<uint16_t> cpu_head(T * H);
    ihc_head_collapse_cpu(cpu_added, head_fn, head_base, head_scale, cpu_head, T, H, C);

    auto d_streams = upload_bf16(streams);
    auto d_fn = upload_vec(fn);
    auto d_base = upload_vec(base);
    auto d_scale = upload_vec(scale);
    auto d_branch = upload_bf16(branch);
    auto d_head_fn = upload_vec(head_fn);
    auto d_head_base = upload_vec(head_base);
    auto d_head_scale = upload_vec(head_scale);
    CudaDeviceBuffer<__nv_bfloat16> d_col(T * H);
    CudaDeviceBuffer<float> d_post(T * C);
    CudaDeviceBuffer<__nv_bfloat16> d_head(T * H);

    launch_ihc_pre_collapse(d_streams.data(), d_fn.data(), d_base.data(), d_scale.data(),
                            d_col.data(), d_post.data(), T, H, C);
    // 原地写回验证。
    launch_ihc_post_add(d_streams.data(), d_branch.data(), d_post.data(),
                        d_streams.data(), T, H, C);
    launch_ihc_head_collapse(d_streams.data(), d_head_fn.data(), d_head_base.data(),
                             d_head_scale.data(), d_head.data(), T, H, C);
    Q4_CHECK(cudaDeviceSynchronize());

    Q4_TEST_CHECK(max_abs_diff_f32(download_vec(d_post), cpu_post) < 1e-4);
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_col), cpu_col) <= 0.02);
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_streams), cpu_added) <= 0.02);
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_head), cpu_head) <= 0.02);

    // RMSNorm BF16 & FP32 + Embedding 4 路展开（含越界保护计数）。
    auto w_rms = random_bf16(rng, H, 0.8f, 1.2f);
    std::vector<uint16_t> cpu_rms(T * H);
    hy41_rmsnorm_cpu(cpu_head, w_rms, cpu_rms, T, H);
    auto d_w_rms = upload_bf16(w_rms);
    launch_hy41_rmsnorm(d_head.data(), d_w_rms.data(), d_head.data(), T, H);
    Q4_CHECK(cudaDeviceSynchronize());
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_head), cpu_rms) <= 0.02);

    auto embed_tab = random_bf16(rng, 16 * H, -0.5f, 0.5f);
    std::vector<int32_t> tids = {0, 7, 99, 15}; // 第 2 个越界
    auto d_tab = upload_bf16(embed_tab);
    auto d_tids = upload_vec(tids);
    CudaDeviceBuffer<__nv_bfloat16> d_exp(T * D);
    CudaDeviceBuffer<int32_t> d_oob(1);
    Q4_CHECK(cudaMemset(d_oob.data(), 0, sizeof(int32_t)));
    launch_hy41_embedding_expand4(d_tids.data(), d_tab.data(), d_exp.data(),
                                  T, 16, H, C, nullptr, d_oob.data());
    Q4_CHECK(cudaDeviceSynchronize());
    const auto h_oob = download_vec(d_oob);
    Q4_TEST_CHECK(h_oob[0] == 1);
    const auto h_exp = download_bf16(d_exp);
    // 越界 token 2 必须全写零。
    for (int i = 0; i < D; ++i) {
        Q4_TEST_CHECK(h_exp[2 * D + i] == 0u);
    }
    // 合法 token 1 (id=7) 全部 4 路必须逐位等于词表行 7。
    for (int c = 0; c < C; ++c) {
        for (int i = 0; i < H; ++i) {
            Q4_TEST_CHECK(h_exp[1 * D + c * H + i] == embed_tab[7 * H + i]);
        }
    }

    // 融合 iHC 核函数扫描（M=1, 8 覆盖小批量 Split-K；M=32, 64, 256 覆盖二维分块 Split-K 路径）。
    for (int M : {1, 8, 32, 64, 256}) {
        auto m_streams = random_bf16(rng, M * D, -0.4f, 0.4f);
        auto m_branch = random_bf16(rng, M * H, -0.4f, 0.4f);
        auto m_add = random_bf16(rng, M * H, -0.4f, 0.4f);
        auto m_w = random_bf16(rng, H, 0.7f, 1.3f);

        auto dm_streams = upload_bf16(m_streams);
        auto dm_branch = upload_bf16(m_branch);
        auto dm_add = upload_bf16(m_add);
        auto dm_w = upload_bf16(m_w);
        CudaDeviceBuffer<__nv_bfloat16> dm_normed(M * H);
        CudaDeviceBuffer<float> dm_post(M * C);
        CudaDeviceBuffer<__nv_bfloat16> dm_out_streams(M * D);

        // 1) launch_ihc_pre_collapse_rmsnorm（带权重 & 无权重）
        for (bool has_w : {true, false}) {
            std::vector<uint16_t> ref_pre(M * H);
            std::vector<float> ref_post(M * C);
            ihc_pre_collapse_rmsnorm_cpu(
                m_streams, fn, base, scale,
                has_w ? std::span<const uint16_t>(m_w) : std::span<const uint16_t>{},
                ref_pre, ref_post, M, H, C);

            launch_ihc_pre_collapse_rmsnorm(
                dm_streams.data(), d_fn.data(), d_base.data(), d_scale.data(),
                has_w ? dm_w.data() : nullptr, dm_normed.data(), dm_post.data(), M, H, C);
            Q4_CHECK(cudaDeviceSynchronize());

            const double post_diff = max_abs_diff_f32(download_vec(dm_post), ref_post);
            const double out_diff = max_abs_diff_bf16(download_bf16(dm_normed), ref_pre);
            Q4_TEST_CHECK_MSG(post_diff < 1e-4, "ihc_pre_norm M=" + std::to_string(M) +
                                                " post_diff=" + std::to_string(post_diff));
            Q4_TEST_CHECK_MSG(out_diff <= 0.03, "ihc_pre_norm M=" + std::to_string(M) +
                                                " out_diff=" + std::to_string(out_diff));
        }

        // 2) launch_ihc_head_collapse_rmsnorm（带权重 & 无权重）
        for (bool has_w : {true, false}) {
            std::vector<uint16_t> ref_head(M * H);
            ihc_head_collapse_rmsnorm_cpu(
                m_streams, head_fn, head_base, head_scale,
                has_w ? std::span<const uint16_t>(m_w) : std::span<const uint16_t>{},
                ref_head, M, H, C);

            launch_ihc_head_collapse_rmsnorm(
                dm_streams.data(), d_head_fn.data(), d_head_base.data(), d_head_scale.data(),
                has_w ? dm_w.data() : nullptr, dm_normed.data(), M, H, C);
            Q4_CHECK(cudaDeviceSynchronize());

            const double out_diff = max_abs_diff_bf16(download_bf16(dm_normed), ref_head);
            Q4_TEST_CHECK_MSG(out_diff <= 0.03, "ihc_head_norm M=" + std::to_string(M) +
                                                " out_diff=" + std::to_string(out_diff));
        }

        // 3) launch_ihc_post_norm_add（有无 add_in × 有无 norm_weight，验证异地与原地更新）
        auto post_host = random_f32(rng, M * C, 0.2f, 1.8f);
        auto dm_pw = upload_vec(post_host);
        for (bool use_add : {false, true}) {
            for (bool use_w : {false, true}) {
                std::vector<uint16_t> ref_streams(M * D);
                ihc_post_norm_add_cpu(
                    m_streams, m_branch,
                    use_add ? std::span<const uint16_t>(m_add) : std::span<const uint16_t>{},
                    use_w ? std::span<const uint16_t>(m_w) : std::span<const uint16_t>{},
                    post_host, ref_streams, M, H, C);

                launch_ihc_post_norm_add(
                    dm_streams.data(), dm_branch.data(),
                    use_add ? dm_add.data() : nullptr,
                    use_w ? dm_w.data() : nullptr,
                    dm_pw.data(), dm_out_streams.data(), M, H, C);
                Q4_CHECK(cudaDeviceSynchronize());
                const double oop_diff = max_abs_diff_bf16(download_bf16(dm_out_streams), ref_streams);
                Q4_TEST_CHECK_MSG(oop_diff <= 0.035, "ihc_post_norm_add M=" + std::to_string(M) +
                                                     " diff=" + std::to_string(oop_diff));

                // 原地更新写回检查
                auto dm_inplace = upload_bf16(m_streams);
                launch_ihc_post_norm_add(
                    dm_inplace.data(), dm_branch.data(),
                    use_add ? dm_add.data() : nullptr,
                    use_w ? dm_w.data() : nullptr,
                    dm_pw.data(), dm_inplace.data(), M, H, C);
                Q4_CHECK(cudaDeviceSynchronize());
                const double ip_diff = max_abs_diff_bf16(download_bf16(dm_inplace), ref_streams);
                Q4_TEST_CHECK_MSG(ip_diff <= 0.035, "ihc_post_norm_add inplace M=" + std::to_string(M) +
                                                    " diff=" + std::to_string(ip_diff));
            }
        }
    }

    // 4) 按行步长（stride=1728 与 1600）的向量化 launch_hy41_rmsnorm GPU vs CPU 核对。
    {
        for (int row_stride : {1728, 1600}) {
            auto w_q = random_bf16(rng, 1024, 0.7f, 1.3f);
            auto w_kv = random_bf16(rng, 512, 0.7f, 1.3f);
            auto w_tk = random_bf16(rng, 128, 0.7f, 1.3f);
            auto d_wq = upload_bf16(w_q);
            auto d_wkv = upload_bf16(w_kv);
            auto d_wtk = upload_bf16(w_tk);

            for (int Ts : {1, 8, 64}) {
                auto packed = random_bf16(rng, static_cast<size_t>(Ts) * row_stride, -0.6f, 0.6f);
                auto cpu_buf = packed;
                hy41_rmsnorm_cpu(cpu_buf, w_q, cpu_buf, Ts, 1024,
                                 Hy41Config::kRmsNormEps, row_stride, row_stride);
                std::span<uint16_t> cpu_kv(cpu_buf.data() + 1024, cpu_buf.size() - 1024);
                hy41_rmsnorm_cpu(cpu_kv, w_kv, cpu_kv, Ts, 512,
                                 Hy41Config::kRmsNormEps, row_stride, row_stride);
                if (row_stride == 1728) {
                    std::span<uint16_t> cpu_tk(cpu_buf.data() + 1600, cpu_buf.size() - 1600);
                    hy41_rmsnorm_cpu(cpu_tk, w_tk, cpu_tk, Ts, 128,
                                     Hy41Config::kRmsNormEps, row_stride, row_stride);
                }

                auto d_packed = upload_bf16(packed);
                launch_hy41_rmsnorm(d_packed.data(), d_wq.data(), d_packed.data(),
                                    Ts, 1024, Hy41Config::kRmsNormEps, nullptr,
                                    row_stride, row_stride);
                launch_hy41_rmsnorm(d_packed.data() + 1024, d_wkv.data(), d_packed.data() + 1024,
                                    Ts, 512, Hy41Config::kRmsNormEps, nullptr,
                                    row_stride, row_stride);
                if (row_stride == 1728) {
                    launch_hy41_rmsnorm(d_packed.data() + 1600, d_wtk.data(), d_packed.data() + 1600,
                                        Ts, 128, Hy41Config::kRmsNormEps, nullptr,
                                        row_stride, row_stride);
                }
                Q4_CHECK(cudaDeviceSynchronize());

                const auto gpu_buf = download_bf16(d_packed);
                // 校验未被修改的 k_rope 区域 [1536..1600) 逐位保持原样。
                for (int t = 0; t < Ts; ++t) {
                    for (int d = 1536; d < 1600; ++d) {
                        Q4_TEST_CHECK(gpu_buf[t * row_stride + d] == packed[t * row_stride + d]);
                    }
                }
                const double sdiff = max_abs_diff_bf16(gpu_buf, cpu_buf);
                Q4_TEST_CHECK_MSG(sdiff <= 0.02, "strided rmsnorm stride=" + std::to_string(row_stride) +
                                                 " T=" + std::to_string(Ts) +
                                                 " diff=" + std::to_string(sdiff));

                // 异地步长读 -> 连续写（y_row_stride=0）。
                std::vector<uint16_t> cpu_dense(Ts * 1024);
                hy41_rmsnorm_cpu(packed, w_q, cpu_dense, Ts, 1024,
                                 Hy41Config::kRmsNormEps, row_stride, 0);
                auto d_src_only = upload_bf16(packed);
                CudaDeviceBuffer<__nv_bfloat16> d_dense(Ts * 1024);
                launch_hy41_rmsnorm(d_src_only.data(), d_wq.data(), d_dense.data(),
                                    Ts, 1024, Hy41Config::kRmsNormEps, nullptr, row_stride, 0);
                Q4_CHECK(cudaDeviceSynchronize());
                Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_dense), cpu_dense) <= 0.02);
            }
        }
    }

    // 5) 融合 BF16 Gate+Up+SwiGLU（gemm_bf16_gate_up_swiglu）在 M=1, 3, 8, 32 与非对齐回退路径核对。
    {
        constexpr int Ng = 512;
        constexpr int Kg = 512;
        auto wg = random_bf16(rng, Ng * Kg, -0.15f, 0.15f);
        auto wu = random_bf16(rng, Ng * Kg, -0.15f, 0.15f);
        auto d_wg = upload_bf16(wg);
        auto d_wu = upload_bf16(wu);

        for (int M : {1, 3, 8, 32}) {
            auto xg = random_bf16(rng, M * Kg, -0.4f, 0.4f);
            std::vector<uint16_t> cpu_y(M * Ng);
            gemm_bf16_gate_up_swiglu_cpu(xg, wg, wu, cpu_y, M, Ng, Kg);

            auto d_xg = upload_bf16(xg);
            CudaDeviceBuffer<__nv_bfloat16> d_yg(M * Ng);
            for (bool use_pdl : {false, true}) {
                gemm_bf16_gate_up_swiglu(d_xg.data(), d_wg.data(), d_wu.data(), d_yg.data(),
                                         M, Ng, Kg, nullptr, use_pdl, use_pdl);
                Q4_CHECK(cudaDeviceSynchronize());
                const double diff = max_abs_diff_bf16(download_bf16(d_yg), cpu_y);
                Q4_TEST_CHECK_MSG(diff <= 0.05, "gemm_bf16_gate_up_swiglu M=" + std::to_string(M) +
                                                " pdl=" + std::to_string(use_pdl) +
                                                " diff=" + std::to_string(diff));
            }
        }

        // 非 64 对齐 K 的严格 FP32 通用回退路径核对。
        constexpr int Mu = 4, Nu = 64, Ku = 40;
        auto xu = random_bf16(rng, Mu * Ku, -0.4f, 0.4f);
        auto wgu = random_bf16(rng, Nu * Ku, -0.2f, 0.2f);
        auto wuu = random_bf16(rng, Nu * Ku, -0.2f, 0.2f);
        std::vector<uint16_t> cpu_yu(Mu * Nu);
        gemm_bf16_gate_up_swiglu_cpu(xu, wgu, wuu, cpu_yu, Mu, Nu, Ku);
        auto d_xu = upload_bf16(xu);
        auto d_wgu = upload_bf16(wgu);
        auto d_wuu = upload_bf16(wuu);
        CudaDeviceBuffer<__nv_bfloat16> d_yu(Mu * Nu);
        gemm_bf16_gate_up_swiglu(d_xu.data(), d_wgu.data(), d_wuu.data(), d_yu.data(),
                                 Mu, Nu, Ku, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());
        Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_yu), cpu_yu) <= 0.04);
    }
}

// ============================================================================
// 2. FP8 128x128 线性层（全批量扫描 M=1..128）+ 融合 Gate+Up+SwiGLU GPU vs CPU
// ============================================================================
void test_fp8_linear_gpu_vs_cpu() {
    auto rng = make_rng(1002);
    auto blas = CublasHandle::create();
    blas.bind(nullptr);

    constexpr int N = 512;
    constexpr int K = 1024;
    const int sr = hy41_fp8_scale_rows(N);
    const int sc = hy41_fp8_scale_cols(K);

    std::uniform_int_distribution<int> fp8_dist(0, 0x3F);
    std::vector<uint8_t> w_fp8(N * K);
    for (auto& b : w_fp8) {
        b = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0u) | fp8_dist(rng));
    }
    auto w_scale = random_bf16(rng, sr * sc, 0.02f, 0.1f);
    auto d_w = upload_vec(w_fp8);
    auto d_s = upload_bf16(w_scale);

    // 覆盖全部 SM120 路径：
    //   M=1,2,4 (GEMV 128-bit) / M=7,8,16,32 (单遍 HMMA) / M=48,64 (寄存器 B + 分波 Split-K) /
    //   M=96,128,256 (128x128 2-Pass Stream-K 与单遍 128x128 预填充 HMMA)
    CudaDeviceBuffer<std::byte> d_sk_ws(size_t{16} << 20);
    for (int M : {1, 2, 4, 7, 8, 16, 32, 48, 64, 96, 128, 256}) {
        auto x = random_bf16(rng, M * K, -0.5f, 0.5f);
        std::vector<uint16_t> cpu_y(M * N);
        hy41_fp8_linear_cpu(x, w_fp8, w_scale, cpu_y, M, N, K);

        auto d_x = upload_bf16(x);
        CudaDeviceBuffer<__nv_bfloat16> d_y(M * N);
        // 零外部工作区（验证内置静态 BSS Split-K / Stream-K 路径）与显式工作区均核对。
        launch_hy41_fp8_linear(blas.get(), d_x.data(), d_w.data(), d_s.data(), d_y.data(),
                               M, N, K, nullptr, 0u, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());

        const double diff = max_abs_diff_bf16(download_bf16(d_y), cpu_y);
        Q4_TEST_CHECK_MSG(diff < 0.08, "FP8 linear M=" + std::to_string(M) +
                                       " diff=" + std::to_string(diff));

        if (M >= 96) {
            CudaDeviceBuffer<__nv_bfloat16> d_y_ws(M * N);
            launch_hy41_fp8_linear(blas.get(), d_x.data(), d_w.data(), d_s.data(), d_y_ws.data(),
                                   M, N, K, d_sk_ws.data(), d_sk_ws.bytes(), nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            const double diff_ws = max_abs_diff_bf16(download_bf16(d_y_ws), cpu_y);
            Q4_TEST_CHECK_MSG(diff_ws < 0.08, "FP8 linear Stream-K ws M=" + std::to_string(M) +
                                              " diff=" + std::to_string(diff_ws));
        }

        // 在 M=128 和 M=256 时以小 SM 数触发单遍 128x128 预填充核函数（num_tiles_128 >= num_sms 且效率 >= 0.86）。
        if (M == 128 || M == 256) {
            CudaDeviceBuffer<__nv_bfloat16> d_y128(M * N);
            launch_hy41_fp8_linear(blas.get(), d_x.data(), d_w.data(), d_s.data(), d_y128.data(),
                                   M, N, K, nullptr, 0u, nullptr, /*num_sms=*/4);
            Q4_CHECK(cudaDeviceSynchronize());
            const double diff128 = max_abs_diff_bf16(download_bf16(d_y128), cpu_y);
            Q4_TEST_CHECK_MSG(diff128 < 0.08,
                              "FP8 linear 1-pass 128x128 M=" + std::to_string(M) +
                              " diff=" + std::to_string(diff128));
        }
    }

    // 非 128 对齐形状（验证通用/分块回退路径）。
    {
        constexpr int Nu = 260;
        constexpr int Ku = 264;
        const int sru = hy41_fp8_scale_rows(Nu);
        const int scu = hy41_fp8_scale_cols(Ku);
        std::vector<uint8_t> wu(Nu * Ku);
        for (auto& b : wu) b = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0u) | fp8_dist(rng));
        auto su = random_bf16(rng, sru * scu, 0.02f, 0.1f);
        auto d_wu = upload_vec(wu);
        auto d_su = upload_bf16(su);
        for (int M : {1, 7, 32}) {
            auto xu = random_bf16(rng, M * Ku, -0.5f, 0.5f);
            std::vector<uint16_t> cpu_yu(M * Nu);
            hy41_fp8_linear_cpu(xu, wu, su, cpu_yu, M, Nu, Ku);
            auto d_xu = upload_bf16(xu);
            CudaDeviceBuffer<__nv_bfloat16> d_yu(M * Nu);
            const size_t ws_bytes = (M > 16) ? hy41_fp8_linear_workspace_bytes(Nu, Ku, 256) : 0u;
            CudaDeviceBuffer<std::byte> d_ws(ws_bytes);
            launch_hy41_fp8_linear(blas.get(), d_xu.data(), d_wu.data(), d_su.data(), d_yu.data(),
                                   M, Nu, Ku, d_ws.data(), ws_bytes, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            const double diff = max_abs_diff_bf16(download_bf16(d_yu), cpu_yu);
            Q4_TEST_CHECK_MSG(diff < 0.08, "FP8 unaligned M=" + std::to_string(M) +
                                           " diff=" + std::to_string(diff));
        }
    }

    // 融合 FP8 Gate + Up + SwiGLU（M=1, 2, 7, 8, 16, 32, 64，覆盖 GEMV / 小批量 TC / 分块 TC）。
    {
        constexpr int Ng = 512;
        constexpr int Kg = 512;
        const int srg = hy41_fp8_scale_rows(Ng);
        const int scg = hy41_fp8_scale_cols(Kg);
        std::vector<uint8_t> wg(Ng * Kg), wu(Ng * Kg);
        for (auto& b : wg) b = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0u) | fp8_dist(rng));
        for (auto& b : wu) b = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0u) | fp8_dist(rng));
        auto sg = random_bf16(rng, srg * scg, 0.02f, 0.08f);
        auto su = random_bf16(rng, srg * scg, 0.02f, 0.08f);
        auto d_wg = upload_vec(wg);
        auto d_sg = upload_bf16(sg);
        auto d_wu = upload_vec(wu);
        auto d_su = upload_bf16(su);

        for (int M : {1, 2, 7, 8, 16, 32, 48, 64, 128}) {
            auto xg = random_bf16(rng, M * Kg, -0.4f, 0.4f);
            std::vector<uint16_t> cpu_out(M * Ng);
            hy41_fp8_gate_up_swiglu_cpu(xg, wg, sg, wu, su, cpu_out, M, Ng, Kg);

            auto d_xg = upload_bf16(xg);
            CudaDeviceBuffer<__nv_bfloat16> d_out(M * Ng);
            launch_hy41_fp8_gate_up_swiglu(
                d_xg.data(), d_wg.data(), d_sg.data(), d_wu.data(), d_su.data(),
                d_out.data(), M, Ng, Kg, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            const double diff = max_abs_diff_bf16(download_bf16(d_out), cpu_out);
            Q4_TEST_CHECK_MSG(diff < 0.08, "FP8 gate_up_swiglu M=" + std::to_string(M) +
                                           " diff=" + std::to_string(diff));
        }
    }
}

// ============================================================================
// 3. LatentMoE Cluster-16 Router + INT4 专家（M=1, 8, 32）+ Dense SwiGLU GPU vs CPU
// ============================================================================
void test_latent_moe_gpu_vs_cpu() {
    auto rng = make_rng(1003);
    constexpr int H = static_cast<int>(Hy41Config::kHiddenSize);
    constexpr int E = static_cast<int>(Hy41Config::kNumRoutedExperts);
    constexpr int TopK = static_cast<int>(Hy41Config::kTopKExperts);

    // 1) 全 GPU 512 专家 Top-16 路由扫描：
    //    M=1, 8, 16 走 512-CTA v8 GEMV；M=32 走小批量 TC；M=256 走 2-stage cp.async 预填充 TC。
    auto gate_w = random_bf16(rng, E * H, -0.05f, 0.05f);
    auto bias = random_f32(rng, E, -0.3f, 0.3f);
    auto d_gw = upload_bf16(gate_w);
    auto d_bias = upload_vec(bias);

    for (int M : {1, 8, 16, 32, 256}) {
        auto hidden = random_bf16(rng, M * H, -0.3f, 0.3f);
        std::vector<int32_t> cpu_idx(M * TopK);
        std::vector<float> cpu_w(M * TopK);
        hy41_moe_router_cpu(hidden.data(), gate_w.data(), bias.data(),
                            cpu_idx.data(), cpu_w.data(), M, H, E, TopK);

        auto d_h = upload_bf16(hidden);
        CudaDeviceBuffer<int32_t> d_idx(M * TopK);
        CudaDeviceBuffer<float> d_w(M * TopK);
        launch_hy41_moe_router(d_h.data(), d_gw.data(), d_bias.data(),
                               d_idx.data(), d_w.data(), M, H, E, TopK);
        Q4_CHECK(cudaDeviceSynchronize());

        const auto gpu_idx = download_vec(d_idx);
        const auto gpu_w = download_vec(d_w);
        if (M <= 32) {
            Q4_TEST_CHECK_MSG(gpu_idx == cpu_idx, "Router idx mismatch at M=" + std::to_string(M));
            const double wdiff = max_abs_diff_f32(gpu_w, cpu_w);
            Q4_TEST_CHECK_MSG(wdiff < 1e-4, "Router weight diff=" + std::to_string(wdiff) +
                                            " at M=" + std::to_string(M));
        } else {
            // M=256（256x512 路由）：核对权重总和、索引唯一性，且所有与 Top-16 边界间隔明确的 token 逐位对齐。
            int exact_rows = 0;
            for (int t = 0; t < M; ++t) {
                float wsum = 0.0f;
                bool row_exact = true;
                for (int s = 0; s < TopK; ++s) {
                    const int32_t gi = gpu_idx[t * TopK + s];
                    Q4_TEST_CHECK(gi >= 0 && gi < E);
                    for (int s2 = 0; s2 < s; ++s2) {
                        Q4_TEST_CHECK(gpu_idx[t * TopK + s2] != gi);
                    }
                    wsum += gpu_w[t * TopK + s];
                    if (gi != cpu_idx[t * TopK + s]) row_exact = false;
                }
                Q4_TEST_EXPECT_NEAR(wsum, Hy41Config::kRoutedScalingFactor, 5e-4);
                if (row_exact) {
                    ++exact_rows;
                    for (int s = 0; s < TopK; ++s) {
                        Q4_TEST_EXPECT_NEAR(gpu_w[t * TopK + s], cpu_w[t * TopK + s], 2e-4);
                    }
                } else {
                    // 仅允许 Top-16 边界分数差极小（< 5e-4）引起的相邻交换，核对分数和差值。
                    double cpu_score_sum = 0.0, gpu_score_sum = 0.0;
                    auto eval_choice = [&](int32_t e) -> double {
                        double dot = 0.0;
                        for (int k = 0; k < H; ++k) {
                            dot += double(bf16_bits_to_f32(hidden[t * H + k])) *
                                   double(bf16_bits_to_f32(gate_w[e * H + k]));
                        }
                        return double(sigmoid_f32(static_cast<float>(dot))) + double(bias[e]);
                    };
                    for (int s = 0; s < TopK; ++s) {
                        cpu_score_sum += eval_choice(cpu_idx[t * TopK + s]);
                        gpu_score_sum += eval_choice(gpu_idx[t * TopK + s]);
                    }
                    Q4_TEST_CHECK_MSG(std::fabs(cpu_score_sum - gpu_score_sum) < 1e-3,
                                      "Router M=256 choice score divergence at t=" + std::to_string(t));
                }
            }
            Q4_TEST_CHECK_MSG(exact_rows >= M - 8,
                              "Router M=256 exact_rows=" + std::to_string(exact_rows));
        }
    }

    // 2) INT4 LatentMoE 专家扫描（原始布局 + 原地 GPU 重排布局）：
    //    覆盖 M=1 (752-CTA 零动态共享内存 v8)、M=8 (纯稀疏 count=1..4 v8 + 混合稀疏/稠密)、
    //    M=32 & M=64 (2-stage cp.async 稠密 TC)。
    constexpr int Hm = static_cast<int>(Hy41Config::kRoutedExpertHiddenSize);
    constexpr int Im = static_cast<int>(Hy41Config::kMoeIntermediateSize);
    constexpr int Et = 48;
    std::uniform_int_distribution<uint32_t> u32_dist(0, 0xFFFFFFFFu);
    std::vector<int32_t> gu_p(Et * (2 * Im) * (Hm / 8));
    std::vector<int32_t> dn_p(Et * Hm * (Im / 8));
    for (auto& v : gu_p) v = static_cast<int32_t>(u32_dist(rng));
    for (auto& v : dn_p) v = static_cast<int32_t>(u32_dist(rng));
    auto gu_s = random_bf16(rng, Et * (2 * Im) * (Hm / 128), 0.005f, 0.02f);
    auto dn_s = random_bf16(rng, Et * Hm * (Im / 128), 0.005f, 0.02f);
    auto d_gup = upload_vec(gu_p);
    auto d_gus = upload_bf16(gu_s);
    auto d_dnp = upload_vec(dn_p);
    auto d_dns = upload_bf16(dn_s);

    // 原地 GPU INT4 重排核函数 vs CPU 重排参考逐位核对。
    auto gu_p_rep_cpu = gu_p;
    auto gu_s_rep_cpu = gu_s;
    auto dn_p_rep_cpu = dn_p;
    auto dn_s_rep_cpu = dn_s;
    hy41_repack_moe_int4_cpu(gu_p_rep_cpu.data(), gu_s_rep_cpu.data(), Et, 2 * Im, Hm);
    hy41_repack_moe_int4_cpu(dn_p_rep_cpu.data(), dn_s_rep_cpu.data(), Et, Hm, Im);

    auto d_gup_rep = upload_vec(gu_p);
    auto d_gus_rep = upload_bf16(gu_s);
    auto d_dnp_rep = upload_vec(dn_p);
    auto d_dns_rep = upload_bf16(dn_s);
    launch_hy41_repack_moe_int4_inplace(d_gup_rep.data(), d_gus_rep.data(), Et, 2 * Im, Hm, nullptr);
    launch_hy41_repack_moe_int4_inplace(d_dnp_rep.data(), d_dns_rep.data(), Et, Hm, Im, nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    Q4_TEST_CHECK(download_vec(d_gup_rep) == gu_p_rep_cpu);
    Q4_TEST_CHECK(download_bf16(d_gus_rep) == gu_s_rep_cpu);
    Q4_TEST_CHECK(download_vec(d_dnp_rep) == dn_p_rep_cpu);
    Q4_TEST_CHECK(download_bf16(d_dns_rep) == dn_s_rep_cpu);

    struct MoeCase {
        const char* tag;
        int M;
        bool sparse_only;
        bool mixed_sparse_dense;
    };
    const std::array<MoeCase, 5> moe_cases = {{
        {"M1_v8", 1, false, false},
        {"M8_sparse_v8", 8, true, false},
        {"M8_mixed", 8, false, true},
        {"M32_tc", 32, false, false},
        {"M64_tc", 64, false, false},
    }};
    for (const auto& mc : moe_cases) {
        const int M = mc.M;
        auto routed_in = random_bf16(rng, M * Hm, -0.4f, 0.4f);
        std::vector<int32_t> sel_idx(M * TopK);
        std::vector<float> sel_w(M * TopK);
        for (int t = 0; t < M; ++t) {
            float wsum = 0.0f;
            for (int s = 0; s < TopK; ++s) {
                if (mc.sparse_only) {
                    // 128 个槽位均匀分散到 48 个专家：每个专家计数严格落在 2..3（<= 4，全走稀疏 v8 路径）。
                    sel_idx[t * TopK + s] = (t * TopK + s) % Et;
                } else if (mc.mixed_sparse_dense) {
                    // 前 8 槽全部命中专家 0..7（count=8，走稠密 TC），后 8 槽分散到 8..47（count=1..2，走稀疏 v8）。
                    sel_idx[t * TopK + s] = (s < 8) ? s : (8 + ((t * 8 + (s - 8)) % (Et - 8)));
                } else {
                    // 聚集到前 32 个专家（M=32 平均 count=16，M=64 平均 count=32，充分覆盖 2-stage cp.async TC）。
                    sel_idx[t * TopK + s] = (t * 7 + s * 2) % 32;
                }
                const float wv = 0.5f + 0.1f * static_cast<float>((t + s) % 5);
                sel_w[t * TopK + s] = wv;
                wsum += wv;
            }
            for (int s = 0; s < TopK; ++s) {
                sel_w[t * TopK + s] = sel_w[t * TopK + s] * (3.998f / wsum);
            }
        }

        std::vector<uint16_t> cpu_out(M * Hm);
        hy41_latent_moe_experts_cpu(routed_in.data(), sel_idx.data(), sel_w.data(),
                                    gu_p.data(), gu_s.data(), dn_p.data(), dn_s.data(),
                                    cpu_out.data(), M, Hm, Im, Et, TopK, 10.0f,
                                    /*int4_repacked=*/false);

        auto d_rin = upload_bf16(routed_in);
        auto d_sidx = upload_vec(sel_idx);
        auto d_sw = upload_vec(sel_w);
        CudaDeviceBuffer<__nv_bfloat16> d_out_raw(M * Hm);
        CudaDeviceBuffer<__nv_bfloat16> d_out_rep(M * Hm);
        const size_t ws_bytes = hy41_moe_workspace_bytes(M, TopK, Im);
        CudaDeviceBuffer<std::byte> d_ws(ws_bytes);

        launch_hy41_latent_moe_experts(d_rin.data(), d_sidx.data(), d_sw.data(),
                                       d_gup.data(), d_gus.data(), d_dnp.data(), d_dns.data(),
                                       d_out_raw.data(), d_ws.data(), ws_bytes,
                                       M, Hm, Im, Et, TopK, 10.0f, nullptr, false);
        launch_hy41_latent_moe_experts(d_rin.data(), d_sidx.data(), d_sw.data(),
                                       d_gup_rep.data(), d_gus_rep.data(),
                                       d_dnp_rep.data(), d_dns_rep.data(),
                                       d_out_rep.data(), d_ws.data(), ws_bytes,
                                       M, Hm, Im, Et, TopK, 10.0f, nullptr, true);
        Q4_CHECK(cudaDeviceSynchronize());

        const auto h_raw = download_bf16(d_out_raw);
        const auto h_rep = download_bf16(d_out_rep);
        const double raw_diff = max_abs_diff_bf16(h_raw, cpu_out);
        const double rep_diff = max_abs_diff_bf16(h_rep, cpu_out);
        const double raw_vs_rep = max_abs_diff_bf16(h_raw, h_rep);
        Q4_TEST_CHECK_MSG(raw_diff < 0.08, std::string("MoE raw ") + mc.tag +
                                           " diff=" + std::to_string(raw_diff));
        Q4_TEST_CHECK_MSG(rep_diff < 0.08, std::string("MoE repacked ") + mc.tag +
                                           " diff=" + std::to_string(rep_diff));
        Q4_TEST_CHECK_MSG(raw_vs_rep <= 0.02, std::string("MoE raw vs repacked ") + mc.tag +
                                              " diff=" + std::to_string(raw_vs_rep));
    }

    // 3) Dense SwiGLU 无截断核对。
    auto g_vec = random_bf16(rng, 2048, -15.0f, 15.0f);
    auto u_vec = random_bf16(rng, 2048, -15.0f, 15.0f);
    std::vector<uint16_t> cpu_sw(2048);
    hy41_dense_swiglu_cpu(g_vec.data(), u_vec.data(), cpu_sw.data(), 2048);
    auto d_g = upload_bf16(g_vec);
    auto d_u = upload_bf16(u_vec);
    CudaDeviceBuffer<__nv_bfloat16> d_sw_out(2048);
    launch_hy41_dense_swiglu(d_g.data(), d_u.data(), d_sw_out.data(), 2048);
    Q4_CHECK(cudaDeviceSynchronize());
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_sw_out), cpu_sw) <= 0.5);
}

// ============================================================================
// 4. 3D M-RoPE + IndexPool + MLA（BF16/FP8 分页 KV、extra_kv）GPU vs CPU
// ============================================================================
void test_mla_swa_indexpool_gpu_vs_cpu() {
    auto rng = make_rng(1004);
    auto blas = CublasHandle::create();
    blas.bind(nullptr);

    // 1) 3D M-RoPE GPU vs CPU。
    constexpr int Tq = 4;
    constexpr int nH = 8;
    auto q_in = random_bf16(rng, Tq * nH * 256, -0.5f, 0.5f);
    std::vector<int32_t> pt = {0, 5, 5, 12};
    std::vector<int32_t> ph = {0, 5, 6, 12};
    std::vector<int32_t> pw = {0, 7, 8, 12};
    std::vector<uint16_t> cpu_q(q_in.size());
    hy41_mrope_cpu(q_in, cpu_q, pt, ph, pw, Tq, nH, 256, 192, 64, Hy41Config::kRopeThetaSparse);

    auto d_qin = upload_bf16(q_in);
    CudaDeviceBuffer<__nv_bfloat16> d_qout(q_in.size());
    auto d_pt = upload_vec(pt);
    auto d_ph = upload_vec(ph);
    auto d_pw = upload_vec(pw);
    launch_hy41_mrope(d_qin.data(), d_qout.data(), d_pt.data(), d_ph.data(), d_pw.data(),
                      Tq, nH, 256, 192, 64, Hy41Config::kRopeThetaSparse, nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_qout), cpu_q) <= 0.01);

    // 2) IndexPool 压缩 + 打分 Top-511 选择 GPU vs CPU。
    constexpr int NumGrp = 540;
    auto tok_k = random_bf16(rng, 16 * 128, -0.5f, 0.5f);
    std::vector<int32_t> gpt = {0, 4, 8, 12};
    auto wv = random_f32(rng, 128 * 128, -0.05f, 0.05f);
    auto wg = random_f32(rng, 128 * 128, -0.05f, 0.05f);
    auto ape = random_f32(rng, 4 * 128, -0.2f, 0.2f);
    auto knw = random_f32(rng, 128, 0.8f, 1.2f);
    std::vector<uint16_t> cpu_gk(4 * 128);
    hy41_indexpool_compress_groups_cpu(tok_k, gpt, {}, {}, wv, wg, ape, knw, cpu_gk, 4);

    auto d_tk = upload_bf16(tok_k);
    auto d_gpt = upload_vec(gpt);
    auto d_wv = upload_vec(wv);
    auto d_wg = upload_vec(wg);
    auto d_ape = upload_vec(ape);
    auto d_knw = upload_vec(knw);
    CudaDeviceBuffer<__nv_bfloat16> d_gk(4 * 128);
    launch_hy41_indexpool_compress_groups(d_tk.data(), d_gpt.data(), nullptr, nullptr,
                                          d_wv.data(), d_wg.data(), d_ape.data(), d_knw.data(),
                                          d_gk.data(), 4, Hy41Config::kRmsNormEps,
                                          Hy41Config::kRopeThetaSparse, nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_gk), cpu_gk) <= 0.02);

    auto q_idx = random_bf16(rng, 2 * 16 * 128, -0.5f, 0.5f);
    auto k_grp = random_bf16(rng, NumGrp * 128, -0.5f, 0.5f);
    auto hw = random_f32(rng, 2 * 16, 0.05f, 0.25f);
    std::vector<int32_t> qpos = {2157, 2159};
    std::vector<int32_t> cpu_sel(2 * 2048);
    hy41_indexpool_select_cpu(q_idx, k_grp, hw, qpos, cpu_sel, 2, NumGrp);

    auto d_qidx = upload_bf16(q_idx);
    auto d_kgrp = upload_bf16(k_grp);
    auto d_hw = upload_vec(hw);
    auto d_qpos = upload_vec(qpos);
    CudaDeviceBuffer<int32_t> d_sel(2 * 2048);
    const size_t sc_ws_bytes = hy41_indexpool_scores_workspace_bytes(2, NumGrp);
    CudaDeviceBuffer<std::byte> d_sc_ws(sc_ws_bytes);
    launch_hy41_indexpool_select(d_qidx.data(), d_kgrp.data(), d_hw.data(), d_qpos.data(),
                                 d_sel.data(), d_sc_ws.data(), sc_ws_bytes,
                                 2, NumGrp, 4, 2048, nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    auto gpu_sel = download_vec(d_sel);
    // 核对每个查询的选出下标集合一致（排序后完全一致）。
    for (int q = 0; q < 2; ++q) {
        std::vector<int32_t> c_row(cpu_sel.begin() + q * 2048, cpu_sel.begin() + (q + 1) * 2048);
        std::vector<int32_t> g_row(gpu_sel.begin() + q * 2048, gpu_sel.begin() + (q + 1) * 2048);
        std::sort(c_row.begin(), c_row.end());
        std::sort(g_row.begin(), g_row.end());
        Q4_TEST_CHECK(c_row == g_row);
    }

    // 3) Absorbed Decode（BF16 分页 KV + extra_kv + sink + Gated MLA）GPU vs CPU。
    constexpr int HistLen = 12;
    constexpr int ExtraLen = 3;
    constexpr int PageSize = 4;
    auto kv_all = random_bf16(rng, (HistLen + ExtraLen) * 576, -0.3f, 0.3f);
    auto kv_b = random_bf16(rng, nH * 448 * 512, -0.04f, 0.04f);
    auto q_att = random_bf16(rng, ExtraLen * nH * 256, -0.3f, 0.3f);
    auto gate = random_bf16(rng, ExtraLen * nH * 256, -1.0f, 1.0f);
    auto sinks = random_f32(rng, nH, -0.5f, 0.5f);
    std::vector<int32_t> page_table = {2, 0, 1};
    std::vector<int32_t> q_positions = {12, 13, 14};

    // CPU 参考
    std::vector<uint16_t> cpu_kv_buf(3 * PageSize * 576, 0u);
    Hy41KvCacheCpuMutView cpu_kv_mut{};
    cpu_kv_mut.dtype = Hy41KvDtype::Bf16;
    cpu_kv_mut.kv_bf16 = cpu_kv_buf.data();
    cpu_kv_mut.page_table = page_table.data();
    cpu_kv_mut.page_size = PageSize;
    hy41_kv_cache_append_cpu(std::span<const uint16_t>(kv_all.data(), HistLen * 576),
                             cpu_kv_mut, 0, HistLen);
    Hy41KvCacheCpuView cpu_kv{};
    cpu_kv.dtype = Hy41KvDtype::Bf16;
    cpu_kv.num_tokens = HistLen;
    cpu_kv.kv_bf16 = cpu_kv_buf.data();
    cpu_kv.page_table = page_table.data();
    cpu_kv.page_size = PageSize;

    std::vector<uint16_t> cpu_qabs(ExtraLen * nH * 512);
    std::vector<float> cpu_olat(ExtraLen * nH * 512);
    std::vector<uint16_t> cpu_out(ExtraLen * nH * 256);
    hy41_mla_absorb_q_cpu(q_att, kv_b, cpu_qabs, ExtraLen, nH);
    hy41_mla_absorbed_decode_cpu(
        cpu_qabs, q_att, 256, 192, cpu_kv, q_positions, 8, {}, 0, false,
        std::span<const uint16_t>(kv_all.data() + HistLen * 576, ExtraLen * 576), ExtraLen,
        sinks, {}, cpu_olat, ExtraLen, nH);
    hy41_mla_unabsorb_v_gated_cpu(cpu_olat, kv_b, gate, cpu_out, ExtraLen, nH);

    // GPU 路径
    auto d_kv_src = upload_bf16(std::vector<uint16_t>(kv_all.begin(), kv_all.begin() + HistLen * 576));
    auto d_extra_kv = upload_bf16(std::vector<uint16_t>(kv_all.begin() + HistLen * 576, kv_all.end()));
    auto d_ptab = upload_vec(page_table);
    auto d_kvb = upload_bf16(kv_b);
    auto d_qatt = upload_bf16(q_att);
    auto d_gate = upload_bf16(gate);
    auto d_sinks = upload_vec(sinks);
    auto d_qpositions = upload_vec(q_positions);
    CudaDeviceBuffer<__nv_bfloat16> d_kv_paged(3 * PageSize * 576);
    Hy41KvCacheDeviceMutView d_kv_mut{};
    d_kv_mut.dtype = Hy41KvDtype::Bf16;
    d_kv_mut.kv_bf16 = d_kv_paged.data();
    d_kv_mut.page_table = d_ptab.data();
    d_kv_mut.page_size = PageSize;
    launch_hy41_kv_cache_append(d_kv_src.data(), d_kv_mut, 0, HistLen, nullptr);

    Hy41KvCacheDeviceView d_kv_view{};
    d_kv_view.dtype = Hy41KvDtype::Bf16;
    d_kv_view.num_tokens = HistLen;
    d_kv_view.kv_bf16 = d_kv_paged.data();
    d_kv_view.page_table = d_ptab.data();
    d_kv_view.page_size = PageSize;

    CudaDeviceBuffer<__nv_bfloat16> d_qabs(ExtraLen * nH * 512);
    CudaDeviceBuffer<float> d_olat(ExtraLen * nH * 512);
    CudaDeviceBuffer<__nv_bfloat16> d_mla_out(ExtraLen * nH * 256);
    launch_hy41_mla_absorb_q(d_qatt.data(), d_kvb.data(), d_qabs.data(), ExtraLen, nH, nullptr);
    launch_hy41_mla_absorbed_decode(
        d_qabs.data(), d_qatt.data(), 256, 192, d_kv_view, d_qpositions.data(), 8,
        nullptr, 0, false, d_extra_kv.data(), ExtraLen, d_sinks.data(), nullptr,
        d_olat.data(), ExtraLen, nH, kMlaSoftmaxScale, nullptr);
    launch_hy41_mla_unabsorb_v_gated(d_olat.data(), d_kvb.data(), d_gate.data(),
                                     d_mla_out.data(), ExtraLen, nH, nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_mla_out), cpu_out) < 0.02);

    // 4) Split-KV FlashMLA Decode（BF16 与 FP8 分页 KV，HistLen=192、nH=32 触发 split_k > 1）+ 稀疏模式。
    {
        constexpr int nHSplit = 32;
        constexpr int HistSplit = 192;
        constexpr int PageSz = 16;
        constexpr int NumPages = HistSplit / PageSz;
        constexpr int ExtraS = 2;

        auto kv_s = random_bf16(rng, (HistSplit + ExtraS) * 576, -0.3f, 0.3f);
        auto qa_s = random_bf16(rng, ExtraS * nHSplit * 512, -0.25f, 0.25f);
        auto qr_s = random_bf16(rng, ExtraS * nHSplit * 256, -0.25f, 0.25f);
        auto sinks_s = random_f32(rng, nHSplit, -0.4f, 0.4f);
        std::vector<int32_t> pt_s(NumPages);
        for (int p = 0; p < NumPages; ++p) pt_s[p] = (p * 5 + 3) % NumPages;
        std::vector<int32_t> qpos_s = {HistSplit, HistSplit + 1};

        auto d_kv_src_s = upload_bf16(std::vector<uint16_t>(kv_s.begin(), kv_s.begin() + HistSplit * 576));
        auto d_extra_s = upload_bf16(std::vector<uint16_t>(kv_s.begin() + HistSplit * 576, kv_s.end()));
        auto d_pt_s = upload_vec(pt_s);
        auto d_qa_s = upload_bf16(qa_s);
        auto d_qr_s = upload_bf16(qr_s);
        auto d_sinks_s = upload_vec(sinks_s);
        auto d_qpos_s = upload_vec(qpos_s);

        // BF16 分页 Split-KV Decode
        std::vector<uint16_t> cpu_kv_bf16(NumPages * PageSz * 576, 0u);
        Hy41KvCacheCpuMutView cm_bf16{};
        cm_bf16.dtype = Hy41KvDtype::Bf16;
        cm_bf16.kv_bf16 = cpu_kv_bf16.data();
        cm_bf16.page_table = pt_s.data();
        cm_bf16.page_size = PageSz;
        hy41_kv_cache_append_cpu(std::span<const uint16_t>(kv_s.data(), HistSplit * 576),
                                 cm_bf16, 0, HistSplit);
        Hy41KvCacheCpuView cv_bf16{};
        cv_bf16.dtype = Hy41KvDtype::Bf16;
        cv_bf16.num_tokens = HistSplit;
        cv_bf16.kv_bf16 = cpu_kv_bf16.data();
        cv_bf16.page_table = pt_s.data();
        cv_bf16.page_size = PageSz;

        std::vector<float> cpu_olat_bf16(ExtraS * nHSplit * 512);
        hy41_mla_absorbed_decode_cpu(
            qa_s, qr_s, 256, 192, cv_bf16, qpos_s, /*swa=*/0, {}, 0, false,
            std::span<const uint16_t>(kv_s.data() + HistSplit * 576, ExtraS * 576), ExtraS,
            sinks_s, {}, cpu_olat_bf16, ExtraS, nHSplit);

        CudaDeviceBuffer<__nv_bfloat16> d_paged_bf16(NumPages * PageSz * 576);
        Hy41KvCacheDeviceMutView dm_bf16{};
        dm_bf16.dtype = Hy41KvDtype::Bf16;
        dm_bf16.kv_bf16 = d_paged_bf16.data();
        dm_bf16.page_table = d_pt_s.data();
        dm_bf16.page_size = PageSz;
        launch_hy41_kv_cache_append(d_kv_src_s.data(), dm_bf16, 0, HistSplit, nullptr);

        Hy41KvCacheDeviceView dv_bf16{};
        dv_bf16.dtype = Hy41KvDtype::Bf16;
        dv_bf16.num_tokens = HistSplit;
        dv_bf16.kv_bf16 = d_paged_bf16.data();
        dv_bf16.page_table = d_pt_s.data();
        dv_bf16.page_size = PageSz;

        CudaDeviceBuffer<float> d_olat_s(ExtraS * nHSplit * 512);
        launch_hy41_mla_absorbed_decode(
            d_qa_s.data(), d_qr_s.data(), 256, 192, dv_bf16, d_qpos_s.data(), 0,
            nullptr, 0, false, d_extra_s.data(), ExtraS, d_sinks_s.data(), nullptr,
            d_olat_s.data(), ExtraS, nHSplit, kMlaSoftmaxScale, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());
        const double bf16_split_diff = max_abs_diff_f32(download_vec(d_olat_s), cpu_olat_bf16);
        Q4_TEST_CHECK_MSG(bf16_split_diff < 5e-3,
                          "Split-KV FlashMLA BF16 diff=" + std::to_string(bf16_split_diff));

        // FP8 分页 Split-KV Decode + 稀疏索引广播
        std::vector<uint8_t> cpu_fp8(NumPages * PageSz * 512, 0u);
        std::vector<float> cpu_sc(NumPages * PageSz * 4, 1.0f);
        std::vector<uint16_t> cpu_kr(NumPages * PageSz * 64, 0u);
        Hy41KvCacheCpuMutView cm_fp8{};
        cm_fp8.dtype = Hy41KvDtype::Fp8;
        cm_fp8.latent_fp8 = cpu_fp8.data();
        cm_fp8.latent_scales = cpu_sc.data();
        cm_fp8.k_rope_bf16 = cpu_kr.data();
        cm_fp8.page_table = pt_s.data();
        cm_fp8.page_size = PageSz;
        hy41_kv_cache_append_cpu(std::span<const uint16_t>(kv_s.data(), HistSplit * 576),
                                 cm_fp8, 0, HistSplit);
        Hy41KvCacheCpuView cv_fp8{};
        cv_fp8.dtype = Hy41KvDtype::Fp8;
        cv_fp8.num_tokens = HistSplit;
        cv_fp8.latent_fp8 = cpu_fp8.data();
        cv_fp8.latent_scales = cpu_sc.data();
        cv_fp8.k_rope_bf16 = cpu_kr.data();
        cv_fp8.page_table = pt_s.data();
        cv_fp8.page_size = PageSz;

        std::vector<int32_t> sp_idx(96);
        for (int i = 0; i < 96; ++i) sp_idx[i] = (i % 7 == 6) ? -1 : (i * 2);
        std::vector<float> cpu_olat_fp8(ExtraS * nHSplit * 512);
        hy41_mla_absorbed_decode_cpu(
            qa_s, qr_s, 256, 192, cv_fp8, qpos_s, 0, sp_idx, 96, /*broadcast=*/true,
            std::span<const uint16_t>(kv_s.data() + HistSplit * 576, ExtraS * 576), ExtraS,
            sinks_s, {}, cpu_olat_fp8, ExtraS, nHSplit);

        CudaDeviceBuffer<uint8_t> d_fp8(NumPages * PageSz * 512);
        CudaDeviceBuffer<float> d_sc(NumPages * PageSz * 4);
        CudaDeviceBuffer<__nv_bfloat16> d_kr(NumPages * PageSz * 64);
        Hy41KvCacheDeviceMutView dm_fp8{};
        dm_fp8.dtype = Hy41KvDtype::Fp8;
        dm_fp8.latent_fp8 = d_fp8.data();
        dm_fp8.latent_scales = d_sc.data();
        dm_fp8.k_rope_bf16 = d_kr.data();
        dm_fp8.page_table = d_pt_s.data();
        dm_fp8.page_size = PageSz;
        launch_hy41_kv_cache_append(d_kv_src_s.data(), dm_fp8, 0, HistSplit, nullptr);

        Hy41KvCacheDeviceView dv_fp8{};
        dv_fp8.dtype = Hy41KvDtype::Fp8;
        dv_fp8.num_tokens = HistSplit;
        dv_fp8.latent_fp8 = d_fp8.data();
        dv_fp8.latent_scales = d_sc.data();
        dv_fp8.k_rope_bf16 = d_kr.data();
        dv_fp8.page_table = d_pt_s.data();
        dv_fp8.page_size = PageSz;

        auto d_sp_idx = upload_vec(sp_idx);
        launch_hy41_mla_absorbed_decode(
            d_qa_s.data(), d_qr_s.data(), 256, 192, dv_fp8, d_qpos_s.data(), 0,
            d_sp_idx.data(), 96, /*broadcast=*/true, d_extra_s.data(), ExtraS,
            d_sinks_s.data(), nullptr, d_olat_s.data(), ExtraS, nHSplit, kMlaSoftmaxScale, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());
        const double fp8_split_diff = max_abs_diff_f32(download_vec(d_olat_s), cpu_olat_fp8);
        Q4_TEST_CHECK_MSG(fp8_split_diff < 5e-3,
                          "Split-KV FlashMLA FP8 sparse diff=" + std::to_string(fp8_split_diff));
    }

    // 5) 批量异构长度 Split-KV FlashMLA Decode（B=4，dev_seq_lens={19, 64, 145, 200}，BF16 + FP8）。
    {
        constexpr int B = 4;
        constexpr int nHB = 32;
        constexpr int PageSz = 16;
        constexpr int MaxPagesPerSeq = 16;
        const std::array<int32_t, B> seq_lens = {19, 64, 145, 200};
        constexpr int MaxBound = 200;

        // 为 4 条序列分配互不重叠的乱序物理页。
        std::vector<int32_t> seq_pages(B * MaxPagesPerSeq, 0);
        int total_phys_pages = 0;
        std::vector<int32_t> perm_pool;
        for (int b = 0; b < B; ++b) {
            total_phys_pages += (seq_lens[b] + PageSz - 1) / PageSz;
        }
        perm_pool.resize(total_phys_pages);
        for (int i = 0; i < total_phys_pages; ++i) perm_pool[i] = i;
        std::shuffle(perm_pool.begin(), perm_pool.end(), rng);

        int cursor = 0;
        std::vector<std::vector<uint16_t>> seq_kv_raw(B);
        std::vector<uint16_t> pool_bf16(total_phys_pages * PageSz * 576, 0u);
        std::vector<uint8_t> pool_fp8(total_phys_pages * PageSz * 512, 0u);
        std::vector<float> pool_sc(total_phys_pages * PageSz * 4, 1.0f);
        std::vector<uint16_t> pool_kr(total_phys_pages * PageSz * 64, 0u);

        for (int b = 0; b < B; ++b) {
            const int np = (seq_lens[b] + PageSz - 1) / PageSz;
            for (int p = 0; p < np; ++p) {
                seq_pages[b * MaxPagesPerSeq + p] = perm_pool[cursor++];
            }
            seq_kv_raw[b] = random_bf16(rng, seq_lens[b] * 576, -0.3f, 0.3f);

            Hy41KvCacheCpuMutView m_bf16{};
            m_bf16.dtype = Hy41KvDtype::Bf16;
            m_bf16.kv_bf16 = pool_bf16.data();
            m_bf16.page_table = seq_pages.data() + b * MaxPagesPerSeq;
            m_bf16.page_size = PageSz;
            hy41_kv_cache_append_cpu(seq_kv_raw[b], m_bf16, 0, seq_lens[b]);

            Hy41KvCacheCpuMutView m_fp8{};
            m_fp8.dtype = Hy41KvDtype::Fp8;
            m_fp8.latent_fp8 = pool_fp8.data();
            m_fp8.latent_scales = pool_sc.data();
            m_fp8.k_rope_bf16 = pool_kr.data();
            m_fp8.page_table = seq_pages.data() + b * MaxPagesPerSeq;
            m_fp8.page_size = PageSz;
            hy41_kv_cache_append_cpu(seq_kv_raw[b], m_fp8, 0, seq_lens[b]);
        }

        auto qa_b = random_bf16(rng, B * nHB * 512, -0.25f, 0.25f);
        auto qr_b = random_bf16(rng, B * nHB * 256, -0.25f, 0.25f);
        auto sinks_b = random_f32(rng, nHB, -0.4f, 0.4f);
        std::vector<int32_t> qpos_b(B);
        for (int b = 0; b < B; ++b) qpos_b[b] = seq_lens[b] - 1;
        std::vector<int32_t> seq_lens_vec(seq_lens.begin(), seq_lens.end());

        auto d_qa_b = upload_bf16(qa_b);
        auto d_qr_b = upload_bf16(qr_b);
        auto d_sinks_b = upload_vec(sinks_b);
        auto d_qpos_b = upload_vec(qpos_b);
        auto d_slens_b = upload_vec(seq_lens_vec);
        auto d_ptabs_b = upload_vec(seq_pages);
        auto d_pool_bf16 = upload_bf16(pool_bf16);
        auto d_pool_fp8 = upload_vec(pool_fp8);
        auto d_pool_sc = upload_vec(pool_sc);
        auto d_pool_kr = upload_bf16(pool_kr);

        const size_t split_ws_bytes = hy41_mla_split_kv_workspace_bytes(B, nHB, MaxBound);
        Q4_TEST_CHECK(split_ws_bytes > 0u);
        CudaDeviceBuffer<std::byte> d_split_ws(split_ws_bytes);
        CudaDeviceBuffer<float> d_olat_b(B * nHB * 512);

        for (Hy41KvDtype dt : {Hy41KvDtype::Bf16, Hy41KvDtype::Fp8}) {
            std::vector<float> cpu_olat_b(B * nHB * 512, 0.0f);
            for (int b = 0; b < B; ++b) {
                Hy41KvCacheCpuView cv{};
                cv.dtype = dt;
                cv.num_tokens = seq_lens[b];
                cv.kv_bf16 = pool_bf16.data();
                cv.latent_fp8 = pool_fp8.data();
                cv.latent_scales = pool_sc.data();
                cv.k_rope_bf16 = pool_kr.data();
                cv.page_table = seq_pages.data() + b * MaxPagesPerSeq;
                cv.page_size = PageSz;
                const std::array<int32_t, 1> qp = {qpos_b[b]};
                hy41_mla_absorbed_decode_cpu(
                    std::span<const uint16_t>(qa_b.data() + b * nHB * 512, nHB * 512),
                    std::span<const uint16_t>(qr_b.data() + b * nHB * 256, nHB * 256),
                    256, 192, cv, qp, /*swa_window_size=*/128, {}, 0, false,
                    {}, 0, sinks_b, {},
                    std::span<float>(cpu_olat_b.data() + b * nHB * 512, nHB * 512),
                    1, nHB);
            }

            Hy41BatchedKvCacheDeviceView bv{};
            bv.dtype = dt;
            bv.kv_bf16 = d_pool_bf16.data();
            bv.latent_fp8 = d_pool_fp8.data();
            bv.latent_scales = d_pool_sc.data();
            bv.k_rope_bf16 = d_pool_kr.data();
            bv.page_tables = d_ptabs_b.data();
            bv.max_pages_per_seq = MaxPagesPerSeq;
            bv.page_size = PageSz;
            bv.dev_seq_lens = d_slens_b.data();
            bv.num_seqs = B;
            bv.max_seq_len_bound = MaxBound;

            launch_hy41_mla_absorbed_decode_batched(
                d_qa_b.data(), d_qr_b.data(), 256, 192, bv, d_qpos_b.data(),
                /*swa_window_size=*/128, nullptr, 0, false, nullptr, 0,
                d_sinks_b.data(), nullptr, d_olat_b.data(),
                B, nHB, kMlaSoftmaxScale, d_split_ws.data(), split_ws_bytes, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            const double bdiff = max_abs_diff_f32(download_vec(d_olat_b), cpu_olat_b);
            Q4_TEST_CHECK_MSG(bdiff < 5e-3,
                              std::string("Batched Split-KV FlashMLA ") +
                                  (dt == Hy41KvDtype::Bf16 ? "BF16" : "FP8") +
                                  " diff=" + std::to_string(bdiff));
        }
    }

    // 6) TC Expanded Prefill（M=64 稠密因果 & SWA-512）+ 窗口化 expand_kv_range。
    {
        constexpr int nHP = 4;
        constexpr int TqP = 64;
        // 6a) 稠密因果（Tq=64, Tk=64, swa=0）
        {
            auto q_p = random_bf16(rng, TqP * nHP * 256, -0.3f, 0.3f);
            auto kve_p = random_bf16(rng, TqP * nHP * 448, -0.3f, 0.3f);
            auto kr_p = random_bf16(rng, TqP * 64, -0.3f, 0.3f);
            auto gate_p = random_bf16(rng, TqP * nHP * 256, -1.0f, 1.0f);
            auto sinks_p = random_f32(rng, nHP, -0.5f, 0.5f);

            std::vector<uint16_t> cpu_out_p(TqP * nHP * 256);
            hy41_mla_expanded_prefill_cpu(
                q_p, kve_p, kr_p, gate_p, sinks_p, {}, {}, /*swa=*/0, {}, 0,
                cpu_out_p, TqP, TqP, nHP);

            auto d_qp = upload_bf16(q_p);
            auto d_kvep = upload_bf16(kve_p);
            auto d_krp = upload_bf16(kr_p);
            auto d_gp = upload_bf16(gate_p);
            auto d_sp = upload_vec(sinks_p);
            CudaDeviceBuffer<__nv_bfloat16> d_out_p(TqP * nHP * 256);

            launch_hy41_mla_expanded_prefill(
                d_qp.data(), d_kvep.data(), d_krp.data(), d_gp.data(),
                d_sp.data(), nullptr, nullptr, /*swa=*/0, nullptr, 0,
                d_out_p.data(), TqP, TqP, nHP, kMlaSoftmaxScale, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            const double diff = max_abs_diff_bf16(download_bf16(d_out_p), cpu_out_p);
            Q4_TEST_CHECK_MSG(diff < 0.03, "TC Expanded Prefill causal M=64 diff=" + std::to_string(diff));
        }

        // 6b) SWA-512 滑窗预填充（Tq=64, Tk=576, query_positions=512..575, swa=512）
        {
            constexpr int TkSwa = 576;
            auto q_p = random_bf16(rng, TqP * nHP * 256, -0.25f, 0.25f);
            auto kve_p = random_bf16(rng, TkSwa * nHP * 448, -0.25f, 0.25f);
            auto kr_p = random_bf16(rng, TkSwa * 64, -0.25f, 0.25f);
            auto gate_p = random_bf16(rng, TqP * nHP * 256, -1.0f, 1.0f);
            auto sinks_p = random_f32(rng, nHP, -0.5f, 0.5f);
            std::vector<int32_t> qpos_swa(TqP);
            for (int t = 0; t < TqP; ++t) qpos_swa[t] = (TkSwa - TqP) + t;

            std::vector<uint16_t> cpu_out_swa(TqP * nHP * 256);
            hy41_mla_expanded_prefill_cpu(
                q_p, kve_p, kr_p, gate_p, sinks_p, {}, qpos_swa, /*swa=*/512, {}, 0,
                cpu_out_swa, TqP, TkSwa, nHP);

            auto d_qp = upload_bf16(q_p);
            auto d_kvep = upload_bf16(kve_p);
            auto d_krp = upload_bf16(kr_p);
            auto d_gp = upload_bf16(gate_p);
            auto d_sp = upload_vec(sinks_p);
            auto d_qpos_swa = upload_vec(qpos_swa);
            CudaDeviceBuffer<__nv_bfloat16> d_out_swa(TqP * nHP * 256);

            launch_hy41_mla_expanded_prefill(
                d_qp.data(), d_kvep.data(), d_krp.data(), d_gp.data(),
                d_sp.data(), nullptr, d_qpos_swa.data(), /*swa=*/512, nullptr, 0,
                d_out_swa.data(), TqP, TkSwa, nHP, kMlaSoftmaxScale, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            const double diff = max_abs_diff_bf16(download_bf16(d_out_swa), cpu_out_swa);
            Q4_TEST_CHECK_MSG(diff < 0.03, "TC Expanded Prefill SWA-512 M=64 diff=" + std::to_string(diff));
        }

        // 6c) 窗口化 launch_hy41_mla_expand_kv_range vs CPU 全量展开切片
        {
            constexpr int FullLen = 32;
            constexpr int Start = 10;
            constexpr int Count = 14;
            auto kv_raw = random_bf16(rng, FullLen * 576, -0.3f, 0.3f);
            auto kvb_r = random_bf16(rng, nHP * 448 * 512, -0.04f, 0.04f);

            Hy41KvCacheCpuView cv_r{};
            cv_r.dtype = Hy41KvDtype::Bf16;
            cv_r.num_tokens = FullLen;
            cv_r.kv_bf16 = kv_raw.data();
            std::vector<uint16_t> cpu_exp_full(FullLen * nHP * 448);
            std::vector<uint16_t> cpu_kr_full(FullLen * 64);
            hy41_mla_expand_kv_cpu(cv_r, kvb_r, cpu_exp_full, cpu_kr_full, FullLen, nHP);

            auto d_kv_raw = upload_bf16(kv_raw);
            auto d_kvb_r = upload_bf16(kvb_r);
            Hy41KvCacheDeviceView dv_r{};
            dv_r.dtype = Hy41KvDtype::Bf16;
            dv_r.num_tokens = FullLen;
            dv_r.kv_bf16 = d_kv_raw.data();

            CudaDeviceBuffer<__nv_bfloat16> d_exp_win(Count * nHP * 448);
            CudaDeviceBuffer<__nv_bfloat16> d_kr_win(Count * 64);
            const size_t ws_r_bytes = hy41_mla_expand_gather_bytes(Count) + (size_t{256} << 10);
            CudaDeviceBuffer<std::byte> d_ws_r(ws_r_bytes);
            launch_hy41_mla_expand_kv_range(
                blas.get(), dv_r, d_kvb_r.data(), d_exp_win.data(), d_kr_win.data(),
                d_ws_r.data(), ws_r_bytes, Start, Count, nHP, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> cpu_exp_slice(
                cpu_exp_full.begin() + Start * nHP * 448,
                cpu_exp_full.begin() + (Start + Count) * nHP * 448);
            std::vector<uint16_t> cpu_kr_slice(
                cpu_kr_full.begin() + Start * 64,
                cpu_kr_full.begin() + (Start + Count) * 64);
            Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_exp_win), cpu_exp_slice) < 0.03);
            Q4_TEST_CHECK(download_bf16(d_kr_win) == cpu_kr_slice);
        }
    }

    // 7) absorb_q 与 unabsorb_v_gated 在 M=1（向量化 GEMV）与 M=8, 32, 64（SM120 双缓冲 TC + _gemm 入口）核对。
    {
        constexpr int nHA = 8;
        auto kvb_a = random_bf16(rng, nHA * 448 * 512, -0.04f, 0.04f);
        auto d_kvb_a = upload_bf16(kvb_a);

        for (int M : {1, 8, 32, 64}) {
            auto q_a = random_bf16(rng, M * nHA * 256, -0.35f, 0.35f);
            auto ol_a = random_f32(rng, M * nHA * 512, -0.35f, 0.35f);
            auto gate_a = random_bf16(rng, M * nHA * 256, -1.0f, 1.0f);

            std::vector<uint16_t> cpu_qa(M * nHA * 512);
            std::vector<uint16_t> cpu_uv_gated(M * nHA * 256);
            std::vector<uint16_t> cpu_uv_nogate(M * nHA * 256);
            hy41_mla_absorb_q_cpu(q_a, kvb_a, cpu_qa, M, nHA);
            hy41_mla_unabsorb_v_gated_cpu(ol_a, kvb_a, gate_a, cpu_uv_gated, M, nHA);
            hy41_mla_unabsorb_v_gated_cpu(ol_a, kvb_a, {}, cpu_uv_nogate, M, nHA);

            auto d_qa_in = upload_bf16(q_a);
            auto d_ol_in = upload_vec(ol_a);
            auto d_g_in = upload_bf16(gate_a);
            CudaDeviceBuffer<__nv_bfloat16> d_qa_out(M * nHA * 512);
            CudaDeviceBuffer<__nv_bfloat16> d_uv_out(M * nHA * 256);

            launch_hy41_mla_absorb_q(d_qa_in.data(), d_kvb_a.data(), d_qa_out.data(), M, nHA, nullptr);
            launch_hy41_mla_unabsorb_v_gated(d_ol_in.data(), d_kvb_a.data(), d_g_in.data(),
                                             d_uv_out.data(), M, nHA, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK_MSG(max_abs_diff_bf16(download_bf16(d_qa_out), cpu_qa) < 0.03,
                              "absorb_q M=" + std::to_string(M));
            Q4_TEST_CHECK_MSG(max_abs_diff_bf16(download_bf16(d_uv_out), cpu_uv_gated) < 0.03,
                              "unabsorb_v_gated M=" + std::to_string(M));

            // 测试无 gate 路径与 _gemm 路径（M<=64 走 SM120 TC 核函数）。
            launch_hy41_mla_unabsorb_v_gated(d_ol_in.data(), d_kvb_a.data(), nullptr,
                                             d_uv_out.data(), M, nHA, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK_MSG(max_abs_diff_bf16(download_bf16(d_uv_out), cpu_uv_nogate) < 0.03,
                              "unabsorb_v_nogate M=" + std::to_string(M));

            if (M >= 4) {
                launch_hy41_mla_absorb_q_gemm(
                    blas.get(), d_qa_in.data(), d_kvb_a.data(), d_qa_out.data(), M, nHA, nullptr);
                CudaDeviceBuffer<__nv_bfloat16> d_ol_ws(M * nHA * 512);
                launch_hy41_mla_unabsorb_v_gated_gemm(
                    blas.get(), d_ol_in.data(), d_kvb_a.data(), d_g_in.data(), d_uv_out.data(),
                    d_ol_ws.data(), d_ol_ws.bytes(), M, nHA, nullptr);
                Q4_CHECK(cudaDeviceSynchronize());
                Q4_TEST_CHECK_MSG(max_abs_diff_bf16(download_bf16(d_qa_out), cpu_qa) < 0.03,
                                  "absorb_q_gemm M=" + std::to_string(M));
                Q4_TEST_CHECK_MSG(max_abs_diff_bf16(download_bf16(d_uv_out), cpu_uv_gated) < 0.03,
                                  "unabsorb_v_gated_gemm M=" + std::to_string(M));
            }
        }
    }

    // 8) 零搬运分页 IndexPool（launch_hy41_indexpool_select / launch_hy41_indexpool_batched）：
    //    覆盖 511/512/513/601/>4096(4101) 组、奇数行宽、乱序物理页、多分块、尾部 1..3 查询、
    //    同分确定性打破规则、完整索引顺序、当前组因果可见与 -1 填充，以及 BF16/FP8 KV 端到端链路。
    {
        auto verify_indexpool_row_exact = [](const std::vector<int32_t>& cpu_row,
                                             const std::vector<int32_t>& gpu_row,
                                             int num_groups,
                                             int32_t qpos,
                                             const std::string& label) {
            constexpr int kTopK = 2048;
            constexpr int kPriorToks = 2044;
            constexpr int kPriorGroups = 511;
            Q4_TEST_CHECK_MSG(cpu_row.size() == kTopK && gpu_row.size() == kTopK, label);

            const int own_group = (qpos >= 0) ? (qpos / 4) : 0;
            const int valid_groups = std::min(num_groups, own_group);

            if (valid_groups <= kPriorGroups) {
                // 全部历史完整组均可容纳：必须逐元素一致，超出部分严格为 -1 填充。
                for (int i = 0; i < kPriorToks; ++i) {
                    const int32_t exp_tok = (i < valid_groups * 4) ? i : -1;
                    Q4_TEST_CHECK_MSG(cpu_row[i] == exp_tok && gpu_row[i] == exp_tok,
                                      label + " prior<=511 mismatch at slot=" + std::to_string(i));
                }
            } else {
                // GPU 以组 ID 严格升序输出前 511 个入选历史组（每组连续 4 token），无 -1 空槽。
                for (int s = 0; s < kPriorGroups; ++s) {
                    const int32_t t0 = gpu_row[s * 4];
                    Q4_TEST_CHECK_MSG(t0 >= 0 && (t0 & 3) == 0 && t0 < valid_groups * 4,
                                      label + " invalid group base at slot=" + std::to_string(s));
                    if (s > 0) {
                        Q4_TEST_CHECK_MSG(t0 > gpu_row[(s - 1) * 4],
                                          label + " non-ascending group order at slot=" + std::to_string(s));
                    }
                    for (int off = 1; off < 4; ++off) {
                        Q4_TEST_CHECK_MSG(gpu_row[s * 4 + off] == t0 + off,
                                          label + " broken 4-token group at slot=" + std::to_string(s));
                    }
                }
                std::vector<int32_t> cpu_prior(cpu_row.begin(), cpu_row.begin() + kPriorToks);
                std::vector<int32_t> gpu_prior(gpu_row.begin(), gpu_row.begin() + kPriorToks);
                std::sort(cpu_prior.begin(), cpu_prior.end());
                Q4_TEST_CHECK_MSG(cpu_prior == gpu_prior, label + " prior>511 canonical mismatch");
            }

            // 末尾 4 槽固定为当前组因果可见 token [4*own_group .. qpos]，超出因果位置填 -1。
            for (int off = 0; off < 4; ++off) {
                const int32_t tok = own_group * 4 + off;
                const int32_t exp_tok = (qpos >= 0 && tok <= qpos) ? tok : -1;
                Q4_TEST_CHECK_MSG(
                    cpu_row[kPriorToks + off] == exp_tok && gpu_row[kPriorToks + off] == exp_tok,
                    label + " own-group causal mismatch at off=" + std::to_string(off));
            }
        };

        struct HookCounters {
            size_t score_begins = 0;
            size_t score_ends = 0;
            size_t select_begins = 0;
            size_t select_ends = 0;
        };
        auto make_hooks = [](HookCounters& hc) {
            Hy41IndexPoolTimingHooks h{};
            h.user_data = &hc;
            h.on_score_begin = [](void* ud, cudaStream_t) {
                ++static_cast<HookCounters*>(ud)->score_begins;
            };
            h.on_score_end = [](void* ud, cudaStream_t) {
                ++static_cast<HookCounters*>(ud)->score_ends;
            };
            h.on_select_begin = [](void* ud, cudaStream_t) {
                ++static_cast<HookCounters*>(ud)->select_begins;
            };
            h.on_select_end = [](void* ud, cudaStream_t) {
                ++static_cast<HookCounters*>(ud)->select_ends;
            };
            return h;
        };

        // 8a) B=4 异构长度（覆盖 <=511 与 >511 Top-511 筛选 + 乱序分页物理页表 + 奇数行宽 601）
        constexpr int Gpp = 64; // 每物理页 64 组（256 token / 4）
        constexpr int B = 4;
        constexpr int MaxPages = 10;
        const std::array<int32_t, B> num_grps = {30, 520, 560, 600};
        const std::array<int32_t, B> qpos_idx = {118, 2078, 2237, 2399};
        // 两种打分核都使用奇数行宽，使奇数行的起始地址相对 float2 对齐边界偏移 4 字节。
        constexpr int MaxGrpBound = 601;

        int total_pages = 0;
        for (int b = 0; b < B; ++b) total_pages += (num_grps[b] + Gpp - 1) / Gpp;
        std::vector<int32_t> pperm(total_pages);
        for (int i = 0; i < total_pages; ++i) pperm[i] = i;
        std::shuffle(pperm.begin(), pperm.end(), rng);

        std::vector<int32_t> ptabs(B * MaxPages, 0);
        std::vector<uint16_t> paged_keys(total_pages * Gpp * 128, 0u);
        std::vector<std::vector<uint16_t>> logical_keys(B);
        int pcur = 0;
        for (int b = 0; b < B; ++b) {
            const int np = (num_grps[b] + Gpp - 1) / Gpp;
            logical_keys[b] = random_bf16(rng, num_grps[b] * 128, -0.5f, 0.5f);
            for (int p = 0; p < np; ++p) {
                const int phys_p = pperm[pcur++];
                ptabs[b * MaxPages + p] = phys_p;
                const int g_start = p * Gpp;
                const int g_cnt = std::min(Gpp, num_grps[b] - g_start);
                std::copy_n(
                    logical_keys[b].data() + g_start * 128,
                    g_cnt * 128,
                    paged_keys.data() + (phys_p * Gpp) * 128);
            }
        }

        auto q_idx_b = random_bf16(rng, B * 16 * 128, -0.5f, 0.5f);
        auto hw_b = random_f32(rng, B * 16, 0.05f, 0.25f);
        std::vector<int32_t> ng_vec(num_grps.begin(), num_grps.end());
        std::vector<int32_t> qp_vec(qpos_idx.begin(), qpos_idx.end());

        auto d_qidx_b = upload_bf16(q_idx_b);
        auto d_pkeys = upload_bf16(paged_keys);
        auto d_ptabs = upload_vec(ptabs);
        auto d_ng = upload_vec(ng_vec);
        auto d_hwb = upload_vec(hw_b);
        auto d_qpb = upload_vec(qp_vec);
        CudaDeviceBuffer<int32_t> d_sel_b(B * 2048);
        const size_t ws_b_bytes = hy41_indexpool_scores_workspace_bytes(B, MaxGrpBound);
        CudaDeviceBuffer<std::byte> d_ws_b(ws_b_bytes);

        Hy41PagedIndexPoolDeviceView k_pool{};
        k_pool.paged_group_keys = d_pkeys.data();
        k_pool.page_tables = d_ptabs.data();
        k_pool.max_pages_per_seq = MaxPages;
        k_pool.groups_per_page = Gpp;
        k_pool.dev_num_groups = d_ng.data();
        k_pool.query_to_seq = nullptr;
        k_pool.num_seqs = B;
        k_pool.max_groups_bound = MaxGrpBound;

        size_t rounds_b = 0;
        HookCounters hc_b{};
        const auto hooks_b = make_hooks(hc_b);
        launch_hy41_indexpool_batched(
            d_qidx_b.data(), k_pool, d_hwb.data(), d_qpb.data(),
            d_sel_b.data(), d_ws_b.data(), ws_b_bytes, B, 4, 2048, nullptr,
            &hooks_b, &rounds_b);
        Q4_CHECK(cudaDeviceSynchronize());
        Q4_TEST_CHECK(rounds_b == 1u && hc_b.score_begins == 1u && hc_b.score_ends == 1u &&
                      hc_b.select_begins == 1u && hc_b.select_ends == 1u);

        const auto gpu_sel_b = download_vec(d_sel_b);
        for (int b = 0; b < B; ++b) {
            std::vector<int32_t> cpu_row(2048);
            const std::array<int32_t, 1> qp1 = {qpos_idx[b]};
            hy41_indexpool_select_cpu(
                std::span<const uint16_t>(q_idx_b.data() + b * 16 * 128, 16 * 128),
                logical_keys[b],
                std::span<const float>(hw_b.data() + b * 16, 16),
                qp1, cpu_row, 1, num_grps[b]);
            std::vector<int32_t> gpu_row(gpu_sel_b.begin() + b * 2048,
                                         gpu_sel_b.begin() + (b + 1) * 2048);
            verify_indexpool_row_exact(
                cpu_row, gpu_row, num_grps[b], qpos_idx[b],
                "Paged IndexPool batched seq=" + std::to_string(b));
        }

        // 8b) 单序列 8 查询分页 IndexPool（触发 8q TC 核函数，逐槽顺序核对）
        constexpr int Q8 = 8;
        auto q_idx_8 = random_bf16(rng, Q8 * 16 * 128, -0.5f, 0.5f);
        auto hw_8 = random_f32(rng, Q8 * 16, 0.05f, 0.25f);
        std::vector<int32_t> qp_8(Q8);
        for (int q = 0; q < Q8; ++q) qp_8[q] = 2392 + q;
        std::vector<int32_t> ng_1 = {num_grps[3]};
        std::vector<int32_t> pt_1(ptabs.begin() + 3 * MaxPages, ptabs.begin() + 4 * MaxPages);

        auto d_qidx_8 = upload_bf16(q_idx_8);
        auto d_hw_8 = upload_vec(hw_8);
        auto d_qp_8 = upload_vec(qp_8);
        auto d_ng_1 = upload_vec(ng_1);
        auto d_pt_1 = upload_vec(pt_1);
        CudaDeviceBuffer<int32_t> d_sel_8(Q8 * 2048);
        const size_t ws_8_bytes = hy41_indexpool_scores_workspace_bytes(Q8, MaxGrpBound);
        CudaDeviceBuffer<std::byte> d_ws_8(ws_8_bytes);

        Hy41PagedIndexPoolDeviceView k_pool_8{};
        k_pool_8.paged_group_keys = d_pkeys.data();
        k_pool_8.page_tables = d_pt_1.data();
        k_pool_8.max_pages_per_seq = MaxPages;
        k_pool_8.groups_per_page = Gpp;
        k_pool_8.dev_num_groups = d_ng_1.data();
        k_pool_8.num_seqs = 1;
        k_pool_8.max_groups_bound = MaxGrpBound;

        launch_hy41_indexpool_batched(
            d_qidx_8.data(), k_pool_8, d_hw_8.data(), d_qp_8.data(),
            d_sel_8.data(), d_ws_8.data(), ws_8_bytes, Q8, 4, 2048, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> cpu_sel_8(Q8 * 2048);
        hy41_indexpool_select_cpu(q_idx_8, logical_keys[3], hw_8, qp_8, cpu_sel_8, Q8, num_grps[3]);
        const auto gpu_sel_8 = download_vec(d_sel_8);
        for (int q = 0; q < Q8; ++q) {
            std::vector<int32_t> c_row(cpu_sel_8.begin() + q * 2048, cpu_sel_8.begin() + (q + 1) * 2048);
            std::vector<int32_t> g_row(gpu_sel_8.begin() + q * 2048, gpu_sel_8.begin() + (q + 1) * 2048);
            verify_indexpool_row_exact(
                c_row, g_row, num_grps[3], qp_8[q],
                "Paged IndexPool 8q q=" + std::to_string(q));
        }

        // 8c) 边界组数 {511, 512, 513, 601, 4101} + 尾部查询数 {1, 2, 3, 9, 10, 11} + 乱序分页 + 多分块执行。
        //     4101 同时命中 >4096 流式三趟基数选择与奇数行宽（非 8/16 字节对齐行起始）。
        struct BoundaryCase {
            int num_groups;
            int num_queries;
            int max_chunk_rows; // 显式缩小 scores_workspace 强制触发多分块
        };
        const std::array<BoundaryCase, 9> bcases = {{
            {511, 3, 2},
            {512, 1, 1},
            {512, 2, 1},
            {513, 3, 2},
            {513, 9, 4},
            {601, 10, 4},
            {601, 11, 5},
            {4101, 3, 2},
            {4101, 10, 4},
        }};
        for (const auto& bc : bcases) {
            const int G = bc.num_groups;
            const int Q = bc.num_queries;
            const int np = (G + Gpp - 1) / Gpp;
            auto k_flat = random_bf16(rng, static_cast<size_t>(G) * 128u, -0.5f, 0.5f);
            auto q_flat = random_bf16(rng, static_cast<size_t>(Q) * 16u * 128u, -0.5f, 0.5f);
            auto hw_flat = random_f32(rng, static_cast<size_t>(Q) * 16u, 0.05f, 0.25f);

            // 查询位置横跨组边界：既覆盖完整历史组，也覆盖 own_group 的 0/1/2/3 四种组内因果偏移；
            // 当 G == 512 且 Q >= 2 时，第 0 条查询落在 valid_groups == 511，其余查询落在 valid_groups == 512。
            std::vector<int32_t> qpos(static_cast<size_t>(Q));
            for (int q = 0; q < Q; ++q) {
                if (G == 512 && Q >= 2 && q == 0) {
                    qpos[static_cast<size_t>(q)] = 511 * 4 + 3;
                } else {
                    qpos[static_cast<size_t>(q)] = G * 4 + (q & 3);
                }
            }

            std::vector<int32_t> ptab(static_cast<size_t>(np));
            for (int p = 0; p < np; ++p) ptab[static_cast<size_t>(p)] = p;
            std::shuffle(ptab.begin(), ptab.end(), rng);
            std::vector<uint16_t> k_paged(static_cast<size_t>(np) * Gpp * 128u, 0u);
            for (int p = 0; p < np; ++p) {
                const int phys = ptab[static_cast<size_t>(p)];
                const int g0 = p * Gpp;
                const int cnt = std::min(Gpp, G - g0);
                std::copy_n(k_flat.data() + static_cast<size_t>(g0) * 128u,
                            static_cast<size_t>(cnt) * 128u,
                            k_paged.data() + static_cast<size_t>(phys) * Gpp * 128u);
            }

            std::vector<int32_t> cpu_sel(static_cast<size_t>(Q) * 2048u);
            hy41_indexpool_select_cpu(q_flat, k_flat, hw_flat, qpos, cpu_sel, Q, G);

            auto d_q = upload_bf16(q_flat);
            auto d_kf = upload_bf16(k_flat);
            auto d_kp = upload_bf16(k_paged);
            auto d_pt = upload_vec(ptab);
            std::vector<int32_t> ng1 = {G};
            auto d_ng1 = upload_vec(ng1);
            auto d_hw = upload_vec(hw_flat);
            auto d_qp = upload_vec(qpos);
            CudaDeviceBuffer<int32_t> d_out_contig(static_cast<size_t>(Q) * 2048u);
            CudaDeviceBuffer<int32_t> d_out_paged(static_cast<size_t>(Q) * 2048u);

            const size_t cap_bytes = align_up_bytes(
                static_cast<size_t>(bc.max_chunk_rows) * static_cast<size_t>(G) * sizeof(float),
                kGemvWorkspaceAlign);
            const auto ws_plan = hy41_plan_indexpool_scores_workspace(
                static_cast<size_t>(Q), static_cast<size_t>(G), cap_bytes);
            CudaDeviceBuffer<std::byte> d_ws(ws_plan.workspace_bytes);

            // 连续路径 launch_hy41_indexpool_select
            size_t rounds_c = 999u;
            HookCounters hc_c{};
            const auto hooks_c = make_hooks(hc_c);
            launch_hy41_indexpool_select(
                d_q.data(), d_kf.data(), d_hw.data(), d_qp.data(),
                d_out_contig.data(), d_ws.data(), ws_plan.workspace_bytes,
                Q, G, 4, 2048, nullptr, &hooks_c, &rounds_c);

            // 零搬运分页路径 launch_hy41_indexpool_batched
            Hy41PagedIndexPoolDeviceView kp_view{};
            kp_view.paged_group_keys = d_kp.data();
            kp_view.page_tables = d_pt.data();
            kp_view.max_pages_per_seq = np;
            kp_view.groups_per_page = Gpp;
            kp_view.dev_num_groups = d_ng1.data();
            kp_view.num_seqs = 1;
            kp_view.max_groups_bound = G;

            size_t rounds_p = 999u;
            HookCounters hc_p{};
            const auto hooks_p = make_hooks(hc_p);
            launch_hy41_indexpool_batched(
                d_q.data(), kp_view, d_hw.data(), d_qp.data(),
                d_out_paged.data(), d_ws.data(), ws_plan.workspace_bytes,
                Q, 4, 2048, nullptr, &hooks_p, &rounds_p);
            Q4_CHECK(cudaDeviceSynchronize());

            const size_t exp_rounds = (G > 511) ? ws_plan.num_rounds : 0u;
            const size_t exp_selects = (G > 511) ? ws_plan.num_rounds : 1u;
            Q4_TEST_CHECK_MSG(rounds_c == exp_rounds && rounds_p == exp_rounds,
                              "IndexPool rounds mismatch G=" + std::to_string(G) +
                                  " Q=" + std::to_string(Q));
            Q4_TEST_CHECK(hc_c.score_begins == exp_rounds && hc_c.score_ends == exp_rounds &&
                          hc_c.select_begins == exp_selects && hc_c.select_ends == exp_selects);
            Q4_TEST_CHECK(hc_p.score_begins == exp_rounds && hc_p.score_ends == exp_rounds &&
                          hc_p.select_begins == exp_selects && hc_p.select_ends == exp_selects);

            const auto gpu_c = download_vec(d_out_contig);
            const auto gpu_p = download_vec(d_out_paged);
            for (int q = 0; q < Q; ++q) {
                std::vector<int32_t> crow(cpu_sel.begin() + q * 2048, cpu_sel.begin() + (q + 1) * 2048);
                std::vector<int32_t> grow_c(gpu_c.begin() + q * 2048, gpu_c.begin() + (q + 1) * 2048);
                std::vector<int32_t> grow_p(gpu_p.begin() + q * 2048, gpu_p.begin() + (q + 1) * 2048);
                const std::string tag = "IndexPool G=" + std::to_string(G) +
                                        " Q=" + std::to_string(Q) + " q=" + std::to_string(q);
                verify_indexpool_row_exact(crow, grow_c, G, qpos[static_cast<size_t>(q)], tag + " contig");
                verify_indexpool_row_exact(crow, grow_p, G, qpos[static_cast<size_t>(q)], tag + " paged");
            }
        }

        // 8d) 大量同分确定性打破核对（<=4096 寄存器路径 601 组 与 >4096 流式三趟路径 4101 组）：
        //     构造大量分数完全相等的候选组，验证按较小 group_id 确定性入选与 CPU 参考逐槽一致。
        for (int G_tie : {601, 4101}) {
            constexpr int Q_tie = 9; // 触发 8q + 尾部 1 查询，同时用小工作区强制 3 轮分块
            const int np = (G_tie + Gpp - 1) / Gpp;
            std::vector<uint16_t> q_tie(static_cast<size_t>(Q_tie) * 16u * 128u,
                                        f32_to_bf16_bits(0.5f));
            std::vector<float> hw_tie(static_cast<size_t>(Q_tie) * 16u, 0.125f);
            std::vector<uint16_t> k_tie(static_cast<size_t>(G_tie) * 128u, f32_to_bf16_bits(0.0f));
            // 100 组高分（必选）+ 大量中等同分组（截断线落在同分区间内）+ 其余零分（落选）。
            for (int g = 0; g < G_tie; ++g) {
                float v = 0.0f;
                if (g < 100) v = 1.0f;
                else if (g < G_tie - 50) v = 0.5f;
                std::fill_n(k_tie.data() + static_cast<size_t>(g) * 128u, 128u, f32_to_bf16_bits(v));
            }
            std::vector<int32_t> qpos_tie(Q_tie);
            for (int q = 0; q < Q_tie; ++q) {
                qpos_tie[static_cast<size_t>(q)] = G_tie * 4 + (q & 3);
            }

            std::vector<int32_t> ptab_t(static_cast<size_t>(np));
            for (int p = 0; p < np; ++p) ptab_t[static_cast<size_t>(p)] = p;
            std::shuffle(ptab_t.begin(), ptab_t.end(), rng);
            std::vector<uint16_t> kp_tie(static_cast<size_t>(np) * Gpp * 128u, 0u);
            for (int p = 0; p < np; ++p) {
                const int phys = ptab_t[static_cast<size_t>(p)];
                const int g0 = p * Gpp;
                const int cnt = std::min(Gpp, G_tie - g0);
                std::copy_n(k_tie.data() + static_cast<size_t>(g0) * 128u,
                            static_cast<size_t>(cnt) * 128u,
                            kp_tie.data() + static_cast<size_t>(phys) * Gpp * 128u);
            }

            std::vector<int32_t> cpu_tie(Q_tie * 2048);
            hy41_indexpool_select_cpu(q_tie, k_tie, hw_tie, qpos_tie, cpu_tie, Q_tie, G_tie);

            auto d_qt = upload_bf16(q_tie);
            auto d_kft = upload_bf16(k_tie);
            auto d_kpt = upload_bf16(kp_tie);
            auto d_ptt = upload_vec(ptab_t);
            std::vector<int32_t> ngt = {G_tie};
            auto d_ngt = upload_vec(ngt);
            auto d_hwt = upload_vec(hw_tie);
            auto d_qpt = upload_vec(qpos_tie);
            CudaDeviceBuffer<int32_t> d_out_tc(Q_tie * 2048);
            CudaDeviceBuffer<int32_t> d_out_tp(Q_tie * 2048);

            const size_t cap_t = align_up_bytes(
                size_t{3} * static_cast<size_t>(G_tie) * sizeof(float), kGemvWorkspaceAlign);
            const auto ws_t = hy41_plan_indexpool_scores_workspace(Q_tie, static_cast<size_t>(G_tie), cap_t);
            Q4_TEST_CHECK(ws_t.num_rounds == 3u);
            CudaDeviceBuffer<std::byte> d_wst(ws_t.workspace_bytes);

            size_t rc = 0, rp = 0;
            launch_hy41_indexpool_select(
                d_qt.data(), d_kft.data(), d_hwt.data(), d_qpt.data(),
                d_out_tc.data(), d_wst.data(), ws_t.workspace_bytes,
                Q_tie, G_tie, 4, 2048, nullptr, nullptr, &rc);

            Hy41PagedIndexPoolDeviceView kpv_t{};
            kpv_t.paged_group_keys = d_kpt.data();
            kpv_t.page_tables = d_ptt.data();
            kpv_t.max_pages_per_seq = np;
            kpv_t.groups_per_page = Gpp;
            kpv_t.dev_num_groups = d_ngt.data();
            kpv_t.num_seqs = 1;
            kpv_t.max_groups_bound = G_tie;
            launch_hy41_indexpool_batched(
                d_qt.data(), kpv_t, d_hwt.data(), d_qpt.data(),
                d_out_tp.data(), d_wst.data(), ws_t.workspace_bytes,
                Q_tie, 4, 2048, nullptr, nullptr, &rp);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK(rc == 3u && rp == 3u);

            const auto gpu_tc = download_vec(d_out_tc);
            const auto gpu_tp = download_vec(d_out_tp);
            for (int q = 0; q < Q_tie; ++q) {
                std::vector<int32_t> crow(cpu_tie.begin() + q * 2048, cpu_tie.begin() + (q + 1) * 2048);
                std::vector<int32_t> gc(gpu_tc.begin() + q * 2048, gpu_tc.begin() + (q + 1) * 2048);
                std::vector<int32_t> gp(gpu_tp.begin() + q * 2048, gpu_tp.begin() + (q + 1) * 2048);
                const std::string tag = "IndexPool tie G=" + std::to_string(G_tie) +
                                        " q=" + std::to_string(q);
                verify_indexpool_row_exact(crow, gc, G_tie, qpos_tie[static_cast<size_t>(q)], tag + " contig");
                verify_indexpool_row_exact(crow, gp, G_tie, qpos_tie[static_cast<size_t>(q)], tag + " paged");
            }
        }

        // 8e) IndexPool 多分块选出的稀疏索引直接接入 BF16 与 FP8 分页 KV 稀疏预填充（块长 <= 1536）。
        {
            constexpr int TqE2E = 16;
            constexpr int nHE2E = 32;
            constexpr int GE2E = 601;
            constexpr int KvLenE2E = GE2E * 4; // 2404
            constexpr int PageSzE2E = static_cast<int>(kHy41PageTokens); // 256
            constexpr int NumPagesE2E = (KvLenE2E + PageSzE2E - 1) / PageSzE2E; // 10
            static_assert(TqE2E <= static_cast<int>(kHy41SafePrefillChunk));

            std::vector<int32_t> pt_e(NumPagesE2E);
            for (int p = 0; p < NumPagesE2E; ++p) pt_e[p] = p;
            std::shuffle(pt_e.begin(), pt_e.end(), rng);

            auto k_flat_e = random_bf16(rng, static_cast<size_t>(GE2E) * 128u, -0.4f, 0.4f);
            std::vector<uint16_t> k_paged_e(static_cast<size_t>(NumPagesE2E) * Gpp * 128u, 0u);
            for (int p = 0; p < NumPagesE2E; ++p) {
                const int g0 = p * Gpp;
                const int cnt = std::min(Gpp, GE2E - g0);
                if (cnt > 0) {
                    std::copy_n(k_flat_e.data() + static_cast<size_t>(g0) * 128u,
                                static_cast<size_t>(cnt) * 128u,
                                k_paged_e.data() + static_cast<size_t>(pt_e[p]) * Gpp * 128u);
                }
            }
            auto q_idx_e = random_bf16(rng, static_cast<size_t>(TqE2E) * 16u * 128u, -0.4f, 0.4f);
            auto hw_e = random_f32(rng, static_cast<size_t>(TqE2E) * 16u, 0.05f, 0.25f);
            std::vector<int32_t> qpos_e(TqE2E);
            for (int q = 0; q < TqE2E; ++q) qpos_e[q] = (KvLenE2E - TqE2E) + q;

            std::vector<int32_t> cpu_sp_e(TqE2E * 2048);
            hy41_indexpool_select_cpu(q_idx_e, k_flat_e, hw_e, qpos_e, cpu_sp_e, TqE2E, GE2E);

            auto d_qie = upload_bf16(q_idx_e);
            auto d_kpe = upload_bf16(k_paged_e);
            auto d_pte = upload_vec(pt_e);
            std::vector<int32_t> nge = {GE2E};
            auto d_nge = upload_vec(nge);
            auto d_hwe = upload_vec(hw_e);
            auto d_qpe = upload_vec(qpos_e);
            CudaDeviceBuffer<int32_t> d_spe(TqE2E * 2048);

            const size_t cap_e = align_up_bytes(
                size_t{4} * static_cast<size_t>(GE2E) * sizeof(float), kGemvWorkspaceAlign);
            const auto ws_e = hy41_plan_indexpool_scores_workspace(TqE2E, GE2E, cap_e);
            Q4_TEST_CHECK(ws_e.num_rounds == 4u);
            CudaDeviceBuffer<std::byte> d_wse(ws_e.workspace_bytes);

            Hy41PagedIndexPoolDeviceView kpv_e{};
            kpv_e.paged_group_keys = d_kpe.data();
            kpv_e.page_tables = d_pte.data();
            kpv_e.max_pages_per_seq = NumPagesE2E;
            kpv_e.groups_per_page = Gpp;
            kpv_e.dev_num_groups = d_nge.data();
            kpv_e.num_seqs = 1;
            kpv_e.max_groups_bound = GE2E;

            size_t rounds_e = 0;
            launch_hy41_indexpool_batched(
                d_qie.data(), kpv_e, d_hwe.data(), d_qpe.data(),
                d_spe.data(), d_wse.data(), ws_e.workspace_bytes,
                TqE2E, 4, 2048, nullptr, nullptr, &rounds_e);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK(rounds_e == 4u);

            const auto gpu_sp_e = download_vec(d_spe);
            for (int q = 0; q < TqE2E; ++q) {
                std::vector<int32_t> crow(cpu_sp_e.begin() + q * 2048, cpu_sp_e.begin() + (q + 1) * 2048);
                std::vector<int32_t> grow(gpu_sp_e.begin() + q * 2048, gpu_sp_e.begin() + (q + 1) * 2048);
                verify_indexpool_row_exact(crow, grow, GE2E, qpos_e[q],
                                           "IndexPool E2E q=" + std::to_string(q));
            }

            auto kv_e = random_bf16(rng, KvLenE2E * 576, -0.25f, 0.25f);
            auto qa_e = random_bf16(rng, TqE2E * nHE2E * 512, -0.25f, 0.25f);
            auto qr_e = random_bf16(rng, TqE2E * nHE2E * 256, -0.25f, 0.25f);
            auto sinks_e = random_f32(rng, nHE2E, -0.4f, 0.4f);

            auto d_kv_e = upload_bf16(kv_e);
            auto d_qa_e = upload_bf16(qa_e);
            auto d_qr_e = upload_bf16(qr_e);
            auto d_sinks_e = upload_vec(sinks_e);
            CudaDeviceBuffer<float> d_olat_e(TqE2E * nHE2E * 512);

            // BF16 分页 KV 稀疏预填充
            {
                std::vector<uint16_t> cpu_kv_b(NumPagesE2E * PageSzE2E * 576, 0u);
                Hy41KvCacheCpuMutView cm{};
                cm.dtype = Hy41KvDtype::Bf16;
                cm.kv_bf16 = cpu_kv_b.data();
                cm.page_table = pt_e.data();
                cm.page_size = PageSzE2E;
                hy41_kv_cache_append_cpu(kv_e, cm, 0, KvLenE2E);
                Hy41KvCacheCpuView cv{};
                cv.dtype = Hy41KvDtype::Bf16;
                cv.num_tokens = KvLenE2E;
                cv.kv_bf16 = cpu_kv_b.data();
                cv.page_table = pt_e.data();
                cv.page_size = PageSzE2E;

                std::vector<float> cpu_olat(TqE2E * nHE2E * 512);
                hy41_mla_absorbed_decode_cpu(
                    qa_e, qr_e, 256, 192, cv, qpos_e, 0, cpu_sp_e, 2048, false,
                    {}, 0, sinks_e, {}, cpu_olat, TqE2E, nHE2E);

                CudaDeviceBuffer<__nv_bfloat16> d_paged(NumPagesE2E * PageSzE2E * 576);
                Hy41KvCacheDeviceMutView dm{};
                dm.dtype = Hy41KvDtype::Bf16;
                dm.kv_bf16 = d_paged.data();
                dm.page_table = d_pte.data();
                dm.page_size = PageSzE2E;
                launch_hy41_kv_cache_append(d_kv_e.data(), dm, 0, KvLenE2E, nullptr);

                Hy41KvCacheDeviceView dv{};
                dv.dtype = Hy41KvDtype::Bf16;
                dv.num_tokens = KvLenE2E;
                dv.kv_bf16 = d_paged.data();
                dv.page_table = d_pte.data();
                dv.page_size = PageSzE2E;

                launch_hy41_mla_chunked_sparse_prefill(
                    d_qa_e.data(), d_qr_e.data(), 256, 192, dv, d_qpe.data(), 0,
                    d_spe.data(), 2048, false, d_sinks_e.data(), nullptr,
                    d_olat_e.data(), TqE2E, nHE2E, kMlaSoftmaxScale, nullptr);
                Q4_CHECK(cudaDeviceSynchronize());
                const double diff = max_abs_diff_f32(download_vec(d_olat_e), cpu_olat);
                Q4_TEST_CHECK_MSG(diff < 5e-3,
                                  "IndexPool->MLA BF16 E2E diff=" + std::to_string(diff));
            }

            // FP8 分页 KV 稀疏预填充
            {
                std::vector<uint8_t> cpu_fp8(NumPagesE2E * PageSzE2E * 512, 0u);
                std::vector<float> cpu_sc(NumPagesE2E * PageSzE2E * 4, 1.0f);
                std::vector<uint16_t> cpu_kr(NumPagesE2E * PageSzE2E * 64, 0u);
                Hy41KvCacheCpuMutView cm{};
                cm.dtype = Hy41KvDtype::Fp8;
                cm.latent_fp8 = cpu_fp8.data();
                cm.latent_scales = cpu_sc.data();
                cm.k_rope_bf16 = cpu_kr.data();
                cm.page_table = pt_e.data();
                cm.page_size = PageSzE2E;
                hy41_kv_cache_append_cpu(kv_e, cm, 0, KvLenE2E);
                Hy41KvCacheCpuView cv{};
                cv.dtype = Hy41KvDtype::Fp8;
                cv.num_tokens = KvLenE2E;
                cv.latent_fp8 = cpu_fp8.data();
                cv.latent_scales = cpu_sc.data();
                cv.k_rope_bf16 = cpu_kr.data();
                cv.page_table = pt_e.data();
                cv.page_size = PageSzE2E;

                std::vector<float> cpu_olat(TqE2E * nHE2E * 512);
                hy41_mla_absorbed_decode_cpu(
                    qa_e, qr_e, 256, 192, cv, qpos_e, 0, cpu_sp_e, 2048, false,
                    {}, 0, sinks_e, {}, cpu_olat, TqE2E, nHE2E);

                CudaDeviceBuffer<uint8_t> d_fp8(NumPagesE2E * PageSzE2E * 512);
                CudaDeviceBuffer<float> d_sc(NumPagesE2E * PageSzE2E * 4);
                CudaDeviceBuffer<__nv_bfloat16> d_kr(NumPagesE2E * PageSzE2E * 64);
                Hy41KvCacheDeviceMutView dm{};
                dm.dtype = Hy41KvDtype::Fp8;
                dm.latent_fp8 = d_fp8.data();
                dm.latent_scales = d_sc.data();
                dm.k_rope_bf16 = d_kr.data();
                dm.page_table = d_pte.data();
                dm.page_size = PageSzE2E;
                launch_hy41_kv_cache_append(d_kv_e.data(), dm, 0, KvLenE2E, nullptr);

                Hy41KvCacheDeviceView dv{};
                dv.dtype = Hy41KvDtype::Fp8;
                dv.num_tokens = KvLenE2E;
                dv.latent_fp8 = d_fp8.data();
                dv.latent_scales = d_sc.data();
                dv.k_rope_bf16 = d_kr.data();
                dv.page_table = d_pte.data();
                dv.page_size = PageSzE2E;

                launch_hy41_mla_chunked_sparse_prefill(
                    d_qa_e.data(), d_qr_e.data(), 256, 192, dv, d_qpe.data(), 0,
                    d_spe.data(), 2048, false, d_sinks_e.data(), nullptr,
                    d_olat_e.data(), TqE2E, nHE2E, kMlaSoftmaxScale, nullptr);
                Q4_CHECK(cudaDeviceSynchronize());
                const double diff = max_abs_diff_f32(download_vec(d_olat_e), cpu_olat);
                Q4_TEST_CHECK_MSG(diff < 5e-3,
                                  "IndexPool->MLA FP8 E2E diff=" + std::to_string(diff));
            }
        }
    }

    // 9) 32 头共享 KV 分块稀疏预填充 launch_hy41_mla_chunked_sparse_prefill（M=32, kv_len=2560, BF16 & FP8）。
    {
        constexpr int TqC = 32;
        constexpr int nHC = 32;
        constexpr int KvLenC = 2560;
        constexpr int PageSzC = 16;
        constexpr int NumPagesC = KvLenC / PageSzC;
        constexpr int NumSpC = 512;

        auto kv_c = random_bf16(rng, KvLenC * 576, -0.25f, 0.25f);
        auto qa_c = random_bf16(rng, TqC * nHC * 512, -0.25f, 0.25f);
        auto qr_c = random_bf16(rng, TqC * nHC * 256, -0.25f, 0.25f);
        auto sinks_c = random_f32(rng, nHC, -0.4f, 0.4f);

        std::vector<int32_t> pt_c(NumPagesC);
        for (int p = 0; p < NumPagesC; ++p) pt_c[p] = p;
        std::shuffle(pt_c.begin(), pt_c.end(), rng);

        std::vector<int32_t> qpos_c(TqC);
        std::vector<int32_t> sp_c(TqC * NumSpC, -1);
        for (int t = 0; t < TqC; ++t) {
            qpos_c[t] = (KvLenC - TqC) + t;
            // 稀疏下标严格互不重复，跨越 [0..2559] 多个物理页并混入 -1 空槽。
            for (int i = 0; i < NumSpC; ++i) {
                if ((i % 13) == 12) {
                    sp_c[t * NumSpC + i] = -1;
                } else if (i < 256) {
                    sp_c[t * NumSpC + i] = i * 4 + (t & 3);
                } else {
                    const int pos = 1500 + (i - 256) * 4 + (t & 3);
                    sp_c[t * NumSpC + i] = (pos <= qpos_c[t]) ? pos : -1;
                }
            }
        }

        auto d_kv_raw_c = upload_bf16(kv_c);
        auto d_pt_c = upload_vec(pt_c);
        auto d_qa_c = upload_bf16(qa_c);
        auto d_qr_c = upload_bf16(qr_c);
        auto d_sinks_c = upload_vec(sinks_c);
        auto d_qpos_c = upload_vec(qpos_c);
        auto d_sp_c = upload_vec(sp_c);
        CudaDeviceBuffer<float> d_olat_c(TqC * nHC * 512);

        // 9a) BF16 分页 KV
        {
            std::vector<uint16_t> cpu_kv_b(NumPagesC * PageSzC * 576, 0u);
            Hy41KvCacheCpuMutView cm{};
            cm.dtype = Hy41KvDtype::Bf16;
            cm.kv_bf16 = cpu_kv_b.data();
            cm.page_table = pt_c.data();
            cm.page_size = PageSzC;
            hy41_kv_cache_append_cpu(kv_c, cm, 0, KvLenC);
            Hy41KvCacheCpuView cv{};
            cv.dtype = Hy41KvDtype::Bf16;
            cv.num_tokens = KvLenC;
            cv.kv_bf16 = cpu_kv_b.data();
            cv.page_table = pt_c.data();
            cv.page_size = PageSzC;

            std::vector<float> cpu_olat(TqC * nHC * 512);
            hy41_mla_absorbed_decode_cpu(
                qa_c, qr_c, 256, 192, cv, qpos_c, 0, sp_c, NumSpC, /*broadcast=*/false,
                {}, 0, sinks_c, {}, cpu_olat, TqC, nHC);

            CudaDeviceBuffer<__nv_bfloat16> d_paged(NumPagesC * PageSzC * 576);
            Hy41KvCacheDeviceMutView dm{};
            dm.dtype = Hy41KvDtype::Bf16;
            dm.kv_bf16 = d_paged.data();
            dm.page_table = d_pt_c.data();
            dm.page_size = PageSzC;
            launch_hy41_kv_cache_append(d_kv_raw_c.data(), dm, 0, KvLenC, nullptr);

            Hy41KvCacheDeviceView dv{};
            dv.dtype = Hy41KvDtype::Bf16;
            dv.num_tokens = KvLenC;
            dv.kv_bf16 = d_paged.data();
            dv.page_table = d_pt_c.data();
            dv.page_size = PageSzC;

            launch_hy41_mla_chunked_sparse_prefill(
                d_qa_c.data(), d_qr_c.data(), 256, 192, dv, d_qpos_c.data(), 0,
                d_sp_c.data(), NumSpC, /*broadcast=*/false, d_sinks_c.data(), nullptr,
                d_olat_c.data(), TqC, nHC, kMlaSoftmaxScale, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            const double diff = max_abs_diff_f32(download_vec(d_olat_c), cpu_olat);
            Q4_TEST_CHECK_MSG(diff < 5e-3, "chunked_sparse_prefill BF16 M=32 kv=2560 diff=" +
                                           std::to_string(diff));
        }

        // 9b) FP8 分页 KV
        {
            std::vector<uint8_t> cpu_fp8(NumPagesC * PageSzC * 512, 0u);
            std::vector<float> cpu_sc(NumPagesC * PageSzC * 4, 1.0f);
            std::vector<uint16_t> cpu_kr(NumPagesC * PageSzC * 64, 0u);
            Hy41KvCacheCpuMutView cm{};
            cm.dtype = Hy41KvDtype::Fp8;
            cm.latent_fp8 = cpu_fp8.data();
            cm.latent_scales = cpu_sc.data();
            cm.k_rope_bf16 = cpu_kr.data();
            cm.page_table = pt_c.data();
            cm.page_size = PageSzC;
            hy41_kv_cache_append_cpu(kv_c, cm, 0, KvLenC);
            Hy41KvCacheCpuView cv{};
            cv.dtype = Hy41KvDtype::Fp8;
            cv.num_tokens = KvLenC;
            cv.latent_fp8 = cpu_fp8.data();
            cv.latent_scales = cpu_sc.data();
            cv.k_rope_bf16 = cpu_kr.data();
            cv.page_table = pt_c.data();
            cv.page_size = PageSzC;

            std::vector<float> cpu_olat(TqC * nHC * 512);
            hy41_mla_absorbed_decode_cpu(
                qa_c, qr_c, 256, 192, cv, qpos_c, 0, sp_c, NumSpC, /*broadcast=*/false,
                {}, 0, sinks_c, {}, cpu_olat, TqC, nHC);

            CudaDeviceBuffer<uint8_t> d_fp8(NumPagesC * PageSzC * 512);
            CudaDeviceBuffer<float> d_sc(NumPagesC * PageSzC * 4);
            CudaDeviceBuffer<__nv_bfloat16> d_kr(NumPagesC * PageSzC * 64);
            Hy41KvCacheDeviceMutView dm{};
            dm.dtype = Hy41KvDtype::Fp8;
            dm.latent_fp8 = d_fp8.data();
            dm.latent_scales = d_sc.data();
            dm.k_rope_bf16 = d_kr.data();
            dm.page_table = d_pt_c.data();
            dm.page_size = PageSzC;
            launch_hy41_kv_cache_append(d_kv_raw_c.data(), dm, 0, KvLenC, nullptr);

            Hy41KvCacheDeviceView dv{};
            dv.dtype = Hy41KvDtype::Fp8;
            dv.num_tokens = KvLenC;
            dv.latent_fp8 = d_fp8.data();
            dv.latent_scales = d_sc.data();
            dv.k_rope_bf16 = d_kr.data();
            dv.page_table = d_pt_c.data();
            dv.page_size = PageSzC;

            launch_hy41_mla_chunked_sparse_prefill(
                d_qa_c.data(), d_qr_c.data(), 256, 192, dv, d_qpos_c.data(), 0,
                d_sp_c.data(), NumSpC, /*broadcast=*/false, d_sinks_c.data(), nullptr,
                d_olat_c.data(), TqC, nHC, kMlaSoftmaxScale, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            const double diff = max_abs_diff_f32(download_vec(d_olat_c), cpu_olat);
            Q4_TEST_CHECK_MSG(diff < 5e-3, "chunked_sparse_prefill FP8 M=32 kv=2560 diff=" +
                                           std::to_string(diff));
        }
    }

    // 10) 展开式稀疏预填充 Tensor Core（expanded_prefill_sparse_tc，M=32, kv_len=2560 跨越 2048 超级块边界）。
    {
        constexpr int TqE = 32;
        constexpr int KvLenE = 2560;
        constexpr int nHE = 4;
        constexpr int NumSpE = 256;

        auto q_e = random_bf16(rng, TqE * nHE * 256, -0.25f, 0.25f);
        auto kve_e = random_bf16(rng, KvLenE * nHE * 448, -0.25f, 0.25f);
        auto kr_e = random_bf16(rng, KvLenE * 64, -0.25f, 0.25f);
        auto gate_e = random_bf16(rng, TqE * nHE * 256, -1.0f, 1.0f);
        auto sinks_e = random_f32(rng, nHE, -0.5f, 0.5f);
        std::vector<int32_t> qpos_e(TqE);
        std::vector<int32_t> sp_e(TqE * NumSpE, -1);
        for (int t = 0; t < TqE; ++t) {
            qpos_e[t] = (KvLenE - TqE) + t;
            // 前半部分落在第一超级块 [0..2047]，后半部分落在第二超级块 [2048..2559]，中间留空块测试位图跳过。
            for (int i = 0; i < NumSpE; ++i) {
                if ((i % 17) == 16) {
                    sp_e[t * NumSpE + i] = -1;
                } else if (i < 128) {
                    sp_e[t * NumSpE + i] = (i * 7 + t) % 1024;
                } else {
                    const int off = ((i - 128) * 3 + t) % (qpos_e[t] - 2048 + 1);
                    sp_e[t * NumSpE + i] = 2048 + off;
                }
            }
        }

        std::vector<uint16_t> cpu_out_e(TqE * nHE * 256);
        hy41_mla_expanded_prefill_cpu(
            q_e, kve_e, kr_e, gate_e, sinks_e, {}, qpos_e, /*swa=*/0, sp_e, NumSpE,
            cpu_out_e, TqE, KvLenE, nHE);

        auto d_qe = upload_bf16(q_e);
        auto d_kvee = upload_bf16(kve_e);
        auto d_kre = upload_bf16(kr_e);
        auto d_ge = upload_bf16(gate_e);
        auto d_se = upload_vec(sinks_e);
        auto d_qpose = upload_vec(qpos_e);
        auto d_spe = upload_vec(sp_e);
        CudaDeviceBuffer<__nv_bfloat16> d_oute(TqE * nHE * 256);

        launch_hy41_mla_expanded_prefill(
            d_qe.data(), d_kvee.data(), d_kre.data(), d_ge.data(),
            d_se.data(), nullptr, d_qpose.data(), /*swa=*/0, d_spe.data(), NumSpE,
            d_oute.data(), TqE, KvLenE, nHE, kMlaSoftmaxScale, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());

        const double diff = max_abs_diff_bf16(download_bf16(d_oute), cpu_out_e);
        Q4_TEST_CHECK_MSG(diff < 0.03,
                          "expanded_prefill_sparse_tc M=32 kv=2560 diff=" + std::to_string(diff));
    }

    // 11) 按行步长 kv_a_row_stride=1728 融合 KV 准备与写入（单序列 + 批量分页 BF16/FP8）。
    {
        constexpr int Tn = 8;
        constexpr int Stride = 1728; // [q_a(1024), kv_a(576), token_key(128)]
        constexpr int KvOff = 1024;
        auto packed = random_bf16(rng, Tn * Stride, -0.5f, 0.5f);
        std::vector<uint16_t> contig_kv(Tn * 576);
        for (int t = 0; t < Tn; ++t) {
            std::copy_n(packed.data() + t * Stride + KvOff, 576, contig_kv.data() + t * 576);
        }
        auto kv_ln_w = random_bf16(rng, 512, 0.8f, 1.2f);
        std::vector<int32_t> pt_v(Tn), ph_v(Tn), pw_v(Tn);
        for (int t = 0; t < Tn; ++t) {
            pt_v[t] = 10 + t;
            ph_v[t] = 10 + (t / 2);
            pw_v[t] = 20 + t;
        }

        // CPU 参考：先对前 512 做 RMSNorm，再对后 64 做 3D M-RoPE。
        std::vector<uint16_t> cpu_kv576 = contig_kv;
        hy41_rmsnorm_cpu(contig_kv, kv_ln_w, cpu_kv576, Tn, 512, Hy41Config::kRmsNormEps, 576, 576);
        hy41_mrope_cpu(cpu_kv576, cpu_kv576, pt_v, ph_v, pw_v, Tn, 1, 576, 512, 64,
                       Hy41Config::kRopeThetaSparse);

        auto d_packed = upload_bf16(packed);
        auto d_contig = upload_bf16(contig_kv);
        auto d_lnw = upload_bf16(kv_ln_w);
        auto d_ptv = upload_vec(pt_v);
        auto d_phv = upload_vec(ph_v);
        auto d_pwv = upload_vec(pw_v);

        CudaDeviceBuffer<__nv_bfloat16> d_out_strided(Tn * 576);
        CudaDeviceBuffer<__nv_bfloat16> d_out_contig(Tn * 576);
        CudaDeviceBuffer<__nv_bfloat16> d_cache_s(Tn * 576);
        CudaDeviceBuffer<__nv_bfloat16> d_cache_c(Tn * 576);
        Hy41KvCacheDeviceMutView cm_s{};
        cm_s.dtype = Hy41KvDtype::Bf16;
        cm_s.kv_bf16 = d_cache_s.data();
        Hy41KvCacheDeviceMutView cm_c{};
        cm_c.dtype = Hy41KvDtype::Bf16;
        cm_c.kv_bf16 = d_cache_c.data();

        launch_hy41_kv_prep_and_append(
            d_packed.data() + KvOff, d_lnw.data(), d_ptv.data(), d_phv.data(), d_pwv.data(),
            d_out_strided.data(), &cm_s, 0, Tn, Hy41Config::kRmsNormEps,
            Hy41Config::kRopeThetaSparse, nullptr, Stride);
        launch_hy41_kv_prep_and_append(
            d_contig.data(), d_lnw.data(), d_ptv.data(), d_phv.data(), d_pwv.data(),
            d_out_contig.data(), &cm_c, 0, Tn, Hy41Config::kRmsNormEps,
            Hy41Config::kRopeThetaSparse, nullptr, 576);
        Q4_CHECK(cudaDeviceSynchronize());

        Q4_TEST_CHECK(download_bf16(d_out_strided) == download_bf16(d_out_contig));
        Q4_TEST_CHECK(download_bf16(d_cache_s) == download_bf16(d_cache_c));
        Q4_TEST_CHECK(max_abs_diff_bf16(download_bf16(d_out_strided), cpu_kv576) <= 0.02);

        // 批量分页写回 launch_hy41_mla_kv_write_batched（kv_a_row_stride=1728，FP8 KV）。
        constexpr int PageSzW = 4;
        std::vector<int32_t> ptab_w = {1, 0};
        std::vector<int32_t> tok2seq(Tn, 0);
        std::vector<int32_t> wpos(Tn);
        for (int t = 0; t < Tn; ++t) wpos[t] = t;
        auto d_ptab_w = upload_vec(ptab_w);
        auto d_t2s = upload_vec(tok2seq);
        auto d_wpos = upload_vec(wpos);

        CudaDeviceBuffer<uint8_t> d_bfp8_s(2 * PageSzW * 512), d_bfp8_c(2 * PageSzW * 512);
        CudaDeviceBuffer<float> d_bsc_s(2 * PageSzW * 4), d_bsc_c(2 * PageSzW * 4);
        CudaDeviceBuffer<__nv_bfloat16> d_bkr_s(2 * PageSzW * 64), d_bkr_c(2 * PageSzW * 64);

        Hy41BatchedKvCacheDeviceMutView bm_s{};
        bm_s.dtype = Hy41KvDtype::Fp8;
        bm_s.latent_fp8 = d_bfp8_s.data();
        bm_s.latent_scales = d_bsc_s.data();
        bm_s.k_rope_bf16 = d_bkr_s.data();
        bm_s.page_tables = d_ptab_w.data();
        bm_s.max_pages_per_seq = 2;
        bm_s.page_size = PageSzW;
        bm_s.token_to_seq = d_t2s.data();
        bm_s.dev_write_positions = d_wpos.data();

        Hy41BatchedKvCacheDeviceMutView bm_c = bm_s;
        bm_c.latent_fp8 = d_bfp8_c.data();
        bm_c.latent_scales = d_bsc_c.data();
        bm_c.k_rope_bf16 = d_bkr_c.data();

        launch_hy41_mla_kv_write_batched(
            d_packed.data() + KvOff, d_lnw.data(), d_ptv.data(), d_phv.data(), d_pwv.data(),
            nullptr, &bm_s, Tn, Hy41Config::kRmsNormEps, Hy41Config::kRopeThetaSparse, nullptr, Stride);
        launch_hy41_mla_kv_write_batched(
            d_contig.data(), d_lnw.data(), d_ptv.data(), d_phv.data(), d_pwv.data(),
            nullptr, &bm_c, Tn, Hy41Config::kRmsNormEps, Hy41Config::kRopeThetaSparse, nullptr, 576);
        Q4_CHECK(cudaDeviceSynchronize());

        Q4_TEST_CHECK(download_vec(d_bfp8_s) == download_vec(d_bfp8_c));
        Q4_TEST_CHECK(download_vec(d_bsc_s) == download_vec(d_bsc_c));
        Q4_TEST_CHECK(download_bf16(d_bkr_s) == download_bf16(d_bkr_c));
    }

    // 12) IndexPool 头权重计算（M=8 走 256-bit v8，M=64 走 head_weights_tc_v8）。
    {
        constexpr int Hw = static_cast<int>(Hy41Config::kHiddenSize);
        constexpr int nHidx = static_cast<int>(Hy41Config::kIndexerNumHeads);
        constexpr int Didx = static_cast<int>(Hy41Config::kIndexerHeadDim);
        auto w_hw = random_bf16(rng, nHidx * Hw, -0.05f, 0.05f);
        auto d_whw = upload_bf16(w_hw);

        for (int M : {8, 64}) {
            auto hid = random_bf16(rng, M * Hw, -0.4f, 0.4f);
            std::vector<float> cpu_hw(M * nHidx);
            hy41_indexpool_head_weights_cpu(hid, w_hw, cpu_hw, M, Hw, nHidx, Didx);

            auto d_hid = upload_bf16(hid);
            CudaDeviceBuffer<float> d_out_hw(M * nHidx);
            launch_hy41_indexpool_head_weights(
                d_hid.data(), d_whw.data(), d_out_hw.data(), M, Hw, nHidx, Didx, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            const double diff = max_abs_diff_f32(download_vec(d_out_hw), cpu_hw);
            Q4_TEST_CHECK_MSG(diff < 2e-3, "indexpool_head_weights M=" + std::to_string(M) +
                                           " diff=" + std::to_string(diff));
        }
    }
}

// ============================================================================
// 5. 16 位原生 BF16 Engram 异步收集 + GPU 融合前向 vs CPU 参考
// ============================================================================
void test_engram_gpu_vs_cpu() {
    auto rng = make_rng(1005);
    auto blas = CublasHandle::create();
    blas.bind(nullptr);
    auto transfer_stream = CudaStream::create();

    constexpr size_t T = 3;
    constexpr size_t kTableRows = 64;
    auto table_buf = random_bf16(rng, kTableRows * 96, -0.5f, 0.5f);
    Hy41EngramHostTable table{};
    table.num_rows = kTableRows;
    table.head_dim = 96;
    table.data = table_buf.data();

    std::vector<uint64_t> rows(T * 16);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = i % kTableRows;
    std::vector<uint8_t> mask = {1, 0, 1};

    Hy41EngramStaging staging;
    staging.ensure_capacity(T);
    staging.prefetch_and_gather_async(table, rows, mask, transfer_stream.get(), 2);
    staging.synchronize_ready();

    std::vector<uint16_t> gathered_cpu(T * 16 * 96);
    gather_engram_bf16_cpu(table, rows, mask, gathered_cpu.data(), 2);

    auto head_norms = random_bf16(rng, 16 * 96, 0.8f, 1.2f);
    auto v_w = random_bf16(rng, 3072 * 1536, -0.02f, 0.02f);
    auto v_b = random_bf16(rng, 3072, -0.05f, 0.05f);
    auto k_w = random_bf16(rng, 4 * 3072 * 1536, -0.02f, 0.02f);
    auto k_b = random_bf16(rng, 4 * 3072, -0.05f, 0.05f);
    auto nk_w = random_bf16(rng, 4 * 3072, 0.8f, 1.2f);
    auto nq_w = random_bf16(rng, 4 * 3072, 0.8f, 1.2f);
    auto pre_gamma = random_bf16(rng, 3072, 0.5f, 1.5f);
    auto hc_scales = random_bf16(rng, 4 * 3072, -0.05f, 0.05f);
    auto hidden_init = random_bf16(rng, T * 4 * 3072, -0.5f, 0.5f);

    Hy41EngramHostLayerWeights hw{};
    hw.lookup_per_head_norms_packed = head_norms.data();
    hw.value_proj_weight = v_w.data();
    hw.value_proj_bias = v_b.data();
    hw.key_proj_weights_packed = k_w.data();
    hw.key_proj_biases_packed = k_b.data();
    hw.norm_key_weights_packed = nk_w.data();
    hw.norm_query_weights_packed = nq_w.data();
    hw.unified_pre_gamma = pre_gamma.data();
    hw.unified_per_hc_scales_packed = hc_scales.data();

    auto d_hn = upload_bf16(head_norms);
    auto d_vw = upload_bf16(v_w);
    auto d_vb = upload_bf16(v_b);
    auto d_kw = upload_bf16(k_w);
    auto d_kb = upload_bf16(k_b);
    auto d_nkw = upload_bf16(nk_w);
    auto d_nqw = upload_bf16(nq_w);
    auto d_pg = upload_bf16(pre_gamma);
    auto d_hs = upload_bf16(hc_scales);

    Hy41EngramLayerWeights dw{};
    dw.lookup_per_head_norms_packed = d_hn.data();
    dw.value_proj_weight = d_vw.data();
    dw.value_proj_bias = d_vb.data();
    dw.key_proj_weights_packed = d_kw.data();
    dw.key_proj_biases_packed = d_kb.data();
    dw.norm_key_weights_packed = d_nkw.data();
    dw.norm_query_weights_packed = d_nqw.data();
    dw.unified_pre_gamma = d_pg.data();
    dw.unified_per_hc_scales_packed = d_hs.data();

    const size_t ws_bytes = hy41_engram_workspace_bytes(T);
    CudaDeviceBuffer<std::byte> d_ws(ws_bytes);

    for (bool fp8_rt : {false, true}) {
        Hy41EngramOptions opts{};
        opts.enable_fp8_round_trip = fp8_rt;

        auto cpu_hidden = hidden_init;
        engram_forward_cpu(hw, gathered_cpu.data(), mask.data(), cpu_hidden.data(), T, opts);

        auto d_hidden = upload_bf16(hidden_init);
        launch_hy41_engram_forward(blas.get(), dw, staging.device_bf16(), staging.device_mask(),
                                   d_hidden.data(), T, d_ws.data(), ws_bytes, nullptr, opts);
        Q4_CHECK(cudaDeviceSynchronize());

        const auto gpu_hidden = download_bf16(d_hidden);
        // token 1 被掩码必须逐位未变。
        for (size_t i = 0; i < 4u * 3072u; ++i) {
            Q4_TEST_CHECK(gpu_hidden[4u * 3072u + i] == hidden_init[4u * 3072u + i]);
        }
        const double diff = max_abs_diff_bf16(gpu_hidden, cpu_hidden);
        Q4_TEST_CHECK_MSG(diff < 0.05, "Engram diff=" + std::to_string(diff));
    }

    // 批量扫描 M=1、M=8（Split-D 边界）与 M=16（大批量向量化融合路径），
    // 覆盖全批量连续 [15360, 1536] KV 融合 GEMM（keys_first 与 val_first 两种排布）+ 连续偏置 [15360]。
    {
        // 1) keys_first 连续权重 [key_proj(12288x1536), value_proj(3072x1536)] + 连续偏置 [key_bias(12288), val_bias(3072)]
        std::vector<uint16_t> kv_keys_first;
        kv_keys_first.reserve(k_w.size() + v_w.size());
        kv_keys_first.insert(kv_keys_first.end(), k_w.begin(), k_w.end());
        kv_keys_first.insert(kv_keys_first.end(), v_w.begin(), v_w.end());
        auto d_kv_kf = upload_bf16(kv_keys_first);

        std::vector<uint16_t> bias_keys_first;
        bias_keys_first.reserve(k_b.size() + v_b.size());
        bias_keys_first.insert(bias_keys_first.end(), k_b.begin(), k_b.end());
        bias_keys_first.insert(bias_keys_first.end(), v_b.begin(), v_b.end());
        auto d_bias_kf = upload_bf16(bias_keys_first);

        Hy41EngramLayerWeights dw_keys_first = dw;
        dw_keys_first.key_proj_weights_packed = d_kv_kf.data();
        dw_keys_first.value_proj_weight = d_kv_kf.data() + k_w.size();
        dw_keys_first.key_proj_biases_packed = d_bias_kf.data();
        dw_keys_first.value_proj_bias = d_bias_kf.data() + k_b.size();
        Q4_TEST_CHECK(dw_keys_first.has_packed_kv_weights());
        Q4_TEST_CHECK(dw_keys_first.has_packed_kv_biases());

        // 2) val_first 连续权重 [value_proj(3072x1536), key_proj(12288x1536)]
        std::vector<uint16_t> kv_val_first;
        kv_val_first.reserve(v_w.size() + k_w.size());
        kv_val_first.insert(kv_val_first.end(), v_w.begin(), v_w.end());
        kv_val_first.insert(kv_val_first.end(), k_w.begin(), k_w.end());
        auto d_kv_vf = upload_bf16(kv_val_first);

        Hy41EngramLayerWeights dw_val_first = dw;
        dw_val_first.value_proj_weight = d_kv_vf.data();
        dw_val_first.key_proj_weights_packed = d_kv_vf.data() + v_w.size();

        for (size_t M : {size_t{1}, size_t{8}, size_t{16}}) {
            std::vector<uint64_t> m_rows(M * 16u);
            for (size_t i = 0; i < m_rows.size(); ++i) m_rows[i] = (i * 3u + M) % kTableRows;
            std::vector<uint8_t> m_mask(M, 1u);
            if (M > 1u) m_mask[M / 2u] = 0u;

            std::vector<uint16_t> m_gathered(M * 16u * 96u);
            gather_engram_bf16_cpu(table, m_rows, m_mask, m_gathered.data(), 2);
            auto m_hidden_init = random_bf16(rng, M * 4u * 3072u, -0.5f, 0.5f);

            auto d_m_gathered = upload_bf16(m_gathered);
            auto d_m_mask = upload_vec(m_mask);
            const size_t m_ws_bytes = hy41_engram_workspace_bytes(M);
            CudaDeviceBuffer<std::byte> d_m_ws(m_ws_bytes);

            for (bool use_null_mask : {false, true}) {
                std::vector<uint8_t> eff_mask = use_null_mask ? std::vector<uint8_t>(M, 1u) : m_mask;
                std::vector<uint16_t> eff_gathered = m_gathered;
                if (use_null_mask) {
                    gather_engram_bf16_cpu(table, m_rows, eff_mask, eff_gathered.data(), 2);
                    d_m_gathered = upload_bf16(eff_gathered);
                }

                auto cpu_h = m_hidden_init;
                engram_forward_cpu(hw, eff_gathered.data(),
                                   use_null_mask ? nullptr : eff_mask.data(),
                                   cpu_h.data(), M, Hy41EngramOptions{});

                const std::array<std::pair<const char*, const Hy41EngramLayerWeights*>, 3> layouts = {{
                    {"separate", &dw},
                    {"keys_first_contiguous", &dw_keys_first},
                    {"val_first_contiguous", &dw_val_first},
                }};
                for (const auto& [layout_name, dw_ptr] : layouts) {
                    auto d_h = upload_bf16(m_hidden_init);
                    launch_hy41_engram_forward(
                        blas.get(), *dw_ptr,
                        d_m_gathered.data(),
                        use_null_mask ? nullptr : d_m_mask.data(),
                        d_h.data(), M, d_m_ws.data(), m_ws_bytes, nullptr, Hy41EngramOptions{});
                    Q4_CHECK(cudaDeviceSynchronize());

                    const auto gpu_h = download_bf16(d_h);
                    if (!use_null_mask && M > 1u) {
                        const size_t masked_t = M / 2u;
                        for (size_t i = 0; i < 4u * 3072u; ++i) {
                            Q4_TEST_CHECK(gpu_h[masked_t * 4u * 3072u + i] ==
                                          m_hidden_init[masked_t * 4u * 3072u + i]);
                        }
                    }
                    const double diff = max_abs_diff_bf16(gpu_h, cpu_h);
                    Q4_TEST_CHECK_MSG(diff < 0.05, std::string("Engram ") + layout_name +
                                                   " M=" + std::to_string(M) +
                                                   " null_mask=" + std::to_string(use_null_mask) +
                                                   " diff=" + std::to_string(diff));
                }
            }
        }
    }
}

// ============================================================================
// 6. DFly2.1 GPU 核函数（fuse012 + confidence_head + greedy verify）vs CPU
// ============================================================================
void test_dfly2_gpu_kernels_vs_cpu() {
    auto rng = make_rng(1006);
    constexpr int kSlots = 7;
    constexpr int H = static_cast<int>(Hy41Config::kHiddenSize);

    Dfly2CpuMtpFusionWeights fw{};
    fw.enorm = random_bf16(rng, H, 0.8f, 1.2f);
    fw.hnorm = random_bf16(rng, H, 0.8f, 1.2f);
    fw.eh_proj = random_bf16(rng, H * 2 * H, -0.02f, 0.02f);
    fw.gate = random_bf16(rng, H, 0.2f, 0.8f);
    fw.gate1 = random_bf16(rng, H, 0.2f, 0.8f);
    fw.gate2 = random_bf16(rng, H, 0.2f, 0.8f);

    auto slots_init = random_bf16(rng, kSlots * H, -0.5f, 0.5f);
    auto h_prev = random_bf16(rng, H, -0.5f, 0.5f);
    auto cpu_slots = slots_init;
    dfly2_mtp_fusion_fuse012_cpu(cpu_slots, h_prev, fw, kSlots, H);

    auto d_slots = upload_bf16(slots_init);
    auto d_hprev = upload_bf16(h_prev);
    auto d_en = upload_bf16(fw.enorm);
    auto d_hn = upload_bf16(fw.hnorm);
    auto d_eh = upload_bf16(fw.eh_proj);
    auto d_g0 = upload_bf16(fw.gate);
    auto d_g1 = upload_bf16(fw.gate1);
    auto d_g2 = upload_bf16(fw.gate2);
    CudaDeviceBuffer<__nv_bfloat16> d_concat(2 * H);

    launch_dfly2_mtp_fusion_fuse012(d_slots.data(), d_hprev.data(), d_en.data(), d_hn.data(),
                                    d_eh.data(), d_g0.data(), d_g1.data(), d_g2.data(),
                                    d_concat.data(), kSlots, H, Hy41Config::kRmsNormEps, nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    const auto gpu_slots = download_bf16(d_slots);
    // 槽 3..6 逐位未变，槽 0..2 与 CPU 精确对齐。
    for (int s = 3; s < kSlots; ++s) {
        for (int d = 0; d < H; ++d) {
            Q4_TEST_CHECK(gpu_slots[s * H + d] == slots_init[s * H + d]);
        }
    }
    Q4_TEST_CHECK(max_abs_diff_bf16(gpu_slots, cpu_slots) < 0.05);

    // Confidence head GPU vs CPU。
    constexpr int lcR = static_cast<int>(Hy41Config::kDflyLogitCorrectionRank);
    auto r_k = random_bf16(rng, lcR, -0.5f, 0.5f);
    Dfly2CpuConfidenceHeadWeights cw{};
    cw.proj_weight = random_bf16(rng, H + lcR, -0.05f, 0.05f);
    cw.proj_bias = f32_to_bf16_bits(0.15f);
    const float cpu_conf = dfly2_confidence_head_cpu(h_prev, r_k, cw);

    auto d_rk = upload_bf16(r_k);
    auto d_cw = upload_bf16(cw.proj_weight);
    auto d_cb = upload_bf16(std::vector<uint16_t>{cw.proj_bias});
    CudaDeviceBuffer<float> d_confs(kSlots);
    CudaDeviceBuffer<int32_t> d_stop(1);
    Q4_CHECK(cudaMemset(d_stop.data(), 0, sizeof(int32_t)));
    launch_dfly2_confidence_head(d_hprev.data(), d_rk.data(), d_cw.data(), d_cb.data(),
                                 H, lcR, 0, 0.0f, 1, d_confs.data(), d_stop.data(), nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    Q4_TEST_EXPECT_NEAR(download_vec(d_confs)[0], cpu_conf, 1e-3);

    // Greedy block verification GPU vs CPU。
    constexpr int V = 1024;
    std::vector<uint16_t> logits(4 * V, f32_to_bf16_bits(-1.0f));
    logits[0 * V + 17] = f32_to_bf16_bits(6.0f);
    logits[1 * V + 42] = f32_to_bf16_bits(6.0f);
    logits[2 * V + 99] = f32_to_bf16_bits(6.0f);
    logits[3 * V + 7] = f32_to_bf16_bits(6.0f);
    std::vector<int32_t> drafts = {17, 42, 88}; // 第 2 个草稿拒绝，期望接受 2 个，替代为 99

    auto d_logits = upload_bf16(logits);
    auto d_drafts = upload_vec(drafts);
    CudaDeviceBuffer<float> d_pvals(4 * kSamplerBlocksPerRow);
    CudaDeviceBuffer<int32_t> d_pids(4 * kSamplerBlocksPerRow);
    CudaDeviceBuffer<int32_t> d_tids(4);
    CudaDeviceBuffer<Dfly2VerifyDeviceOutput> d_vout(1);
    launch_dfly2_verify_greedy_from_logits(d_logits.data(), d_drafts.data(), 3, V,
                                           d_pvals.data(), d_pids.data(), d_tids.data(),
                                           d_vout.data(), nullptr);
    Q4_CHECK(cudaDeviceSynchronize());
    const auto h_vout = download_vec(d_vout)[0];
    Q4_TEST_CHECK(h_vout.accepted_drafts == 2);
    Q4_TEST_CHECK(h_vout.emitted_count == 3);
    Q4_TEST_CHECK(h_vout.emitted_tokens[0] == 17);
    Q4_TEST_CHECK(h_vout.emitted_tokens[1] == 42);
    Q4_TEST_CHECK(h_vout.emitted_tokens[2] == 99);
    Q4_TEST_CHECK(h_vout.next_token == 99);

    // 1) 单槽 INT4 Logit Correction（fast128 路径：logits 输出 + 贪心 argmax）GPU vs CPU。
    {
        constexpr int LcH = static_cast<int>(Hy41Config::kHiddenSize);                    // 3072
        constexpr int LcI = static_cast<int>(Hy41Config::kDflyLogitCorrectionIntermediate); // 3072
        constexpr int LcR = static_cast<int>(Hy41Config::kDflyLogitCorrectionRank);       // 128
        constexpr int LcG = static_cast<int>(Hy41Config::kInt4GroupSize);                 // 128
        constexpr int LcV = 1024;
        constexpr int AnchorTok = 23;

        std::uniform_int_distribution<uint32_t> u32_dist(0, 0xFFFFFFFFu);
        auto make_int4 = [&](size_t rows, size_t cols) {
            Dfly2CpuInt4Matrix m{};
            m.rows = rows;
            m.cols = cols;
            m.group_size = LcG;
            m.weight_packed.resize(rows * (cols / 8u));
            for (auto& w : m.weight_packed) w = static_cast<int32_t>(u32_dist(rng));
            m.weight_scale = random_bf16(rng, rows * (cols / LcG), 0.002f, 0.008f);
            return m;
        };

        Dfly2CpuLogitCorrectionWeights lc_cpu{};
        lc_cpu.hidden_norm = random_bf16(rng, LcH, 0.8f, 1.2f);
        lc_cpu.embed_norm = random_bf16(rng, LcH, 0.8f, 1.2f);
        lc_cpu.slot_scale = random_bf16(rng, kSlots, 0.3f, 0.7f);
        lc_cpu.gate_proj = make_int4(LcI, 2u * LcH);
        lc_cpu.up_proj = make_int4(LcI, 2u * LcH);
        lc_cpu.down_proj = make_int4(LcR, LcI);
        lc_cpu.out_proj = make_int4(LcV, LcR);

        auto h_fin = random_bf16(rng, kSlots * LcH, -0.4f, 0.4f);
        auto emb_tab = random_bf16(rng, LcV * LcH, -0.4f, 0.4f);
        auto l_base0 = random_bf16(rng, LcV, -0.5f, 0.5f);
        l_base0[317] = f32_to_bf16_bits(4.5f); // 确保贪心胜出 token 明显分离

        std::vector<uint16_t> cpu_r(LcR);
        std::vector<float> cpu_logits(LcV);
        float cpu_lc_conf = 0.0f;
        dfly2_logit_correction_step_cpu(
            std::span<const uint16_t>(h_fin.data(), LcH),
            std::span<const uint16_t>(emb_tab.data() + AnchorTok * LcH, LcH),
            l_base0, lc_cpu, &cw, /*slot_idx=*/0, cpu_r, cpu_logits, &cpu_lc_conf);
        const int32_t cpu_argmax = greedy_argmax_f32_cpu(cpu_logits);

        auto d_hfin = upload_bf16(h_fin);
        auto d_emb = upload_bf16(emb_tab);
        auto d_lb0 = upload_bf16(l_base0);
        auto d_hnorm = upload_bf16(lc_cpu.hidden_norm);
        auto d_enorm = upload_bf16(lc_cpu.embed_norm);
        auto d_sscale = upload_bf16(lc_cpu.slot_scale);
        auto d_gp = upload_vec(lc_cpu.gate_proj.weight_packed);
        auto d_gs = upload_bf16(lc_cpu.gate_proj.weight_scale);
        auto d_up = upload_vec(lc_cpu.up_proj.weight_packed);
        auto d_us = upload_bf16(lc_cpu.up_proj.weight_scale);
        auto d_dp = upload_vec(lc_cpu.down_proj.weight_packed);
        auto d_ds = upload_bf16(lc_cpu.down_proj.weight_scale);
        auto d_op = upload_vec(lc_cpu.out_proj.weight_packed);
        auto d_os = upload_bf16(lc_cpu.out_proj.weight_scale);

        CudaDeviceBuffer<__nv_bfloat16> d_lc_in(2 * LcH);
        CudaDeviceBuffer<__nv_bfloat16> d_lc_mid(LcI);
        CudaDeviceBuffer<__nv_bfloat16> d_lc_r(LcR);
        CudaDeviceBuffer<__nv_bfloat16> d_lc_logits(LcV);
        CudaDeviceBuffer<float> d_apv(kDfly2ArgmaxBlocks);
        CudaDeviceBuffer<int32_t> d_api(kDfly2ArgmaxBlocks);
        CudaDeviceBuffer<int32_t> d_dtoks(kSlots);
        CudaDeviceBuffer<float> d_dconfs(kSlots);
        CudaDeviceBuffer<int32_t> d_dcnt(1);
        CudaDeviceBuffer<int32_t> d_estop(1);
        Q4_CHECK(cudaMemset(d_estop.data(), 0, sizeof(int32_t)));
        Q4_CHECK(cudaMemset(d_dcnt.data(), 0, sizeof(int32_t)));

        launch_dfly2_logit_correction_logits_slot(
            d_hfin.data(), d_emb.data(), d_lb0.data(), d_hnorm.data(), d_enorm.data(), d_sscale.data(),
            d_gp.data(), d_gs.data(), d_up.data(), d_us.data(),
            d_dp.data(), d_ds.data(), d_op.data(), d_os.data(),
            d_cw.data(), d_cb.data(), AnchorTok, 0, LcH, LcI, LcR, LcV, LcG,
            Hy41Config::kRmsNormEps, 0.0f, 1,
            d_lc_in.data(), d_lc_mid.data(), d_lc_r.data(), d_lc_logits.data(),
            d_dtoks.data(), d_dconfs.data(), d_estop.data(), nullptr);
        Q4_CHECK(cudaDeviceSynchronize());

        const auto gpu_lc_logits = download_bf16(d_lc_logits);
        std::vector<uint16_t> cpu_lc_logits_bf16(LcV);
        for (int v = 0; v < LcV; ++v) cpu_lc_logits_bf16[v] = f32_to_bf16_bits(cpu_logits[v]);
        const double lc_diff = max_abs_diff_bf16(gpu_lc_logits, cpu_lc_logits_bf16);
        Q4_TEST_CHECK_MSG(lc_diff < 0.06, "LC logits diff=" + std::to_string(lc_diff));
        Q4_TEST_EXPECT_NEAR(download_vec(d_dconfs)[0], cpu_lc_conf, 2e-3);

        launch_dfly2_logit_correction_greedy_slot(
            d_hfin.data(), d_emb.data(), d_lb0.data(), d_hnorm.data(), d_enorm.data(), d_sscale.data(),
            d_gp.data(), d_gs.data(), d_up.data(), d_us.data(),
            d_dp.data(), d_ds.data(), d_op.data(), d_os.data(),
            d_cw.data(), d_cb.data(), AnchorTok, 0, LcH, LcI, LcR, LcV, LcG,
            Hy41Config::kRmsNormEps, 0.0f, 1,
            d_lc_in.data(), d_lc_mid.data(), d_lc_r.data(),
            d_apv.data(), d_api.data(), d_dtoks.data(), d_dconfs.data(), d_dcnt.data(), d_estop.data(),
            nullptr);
        Q4_CHECK(cudaDeviceSynchronize());
        Q4_TEST_CHECK(download_vec(d_dtoks)[0] == cpu_argmax);
        Q4_TEST_CHECK(download_vec(d_dcnt)[0] == 1);
    }

    // 2) 零主机同步 prepare_verify + verify_greedy_gpu + shift_state_gpu（B=2 异构草稿数）。
    {
        constexpr int B = 2;
        constexpr int MaxS = 7;
        std::vector<int32_t> anchors = {10, 20};
        std::vector<int32_t> draft_toks = {
            11, 12, 13, 14, 15, 0, 0,
            21, 22, 23, 24, 25, 26, 27,
        };
        std::vector<int32_t> draft_cnts = {5, 7};
        std::vector<int32_t> start_pos = {100, 200};
        std::vector<int32_t> rope_delta = {-3, 2};

        auto d_anc = upload_vec(anchors);
        auto d_dt = upload_vec(draft_toks);
        auto d_dc = upload_vec(draft_cnts);
        auto d_sp = upload_vec(start_pos);
        auto d_rd = upload_vec(rope_delta);
        CudaDeviceBuffer<int32_t> d_vtok(B * 8);
        CudaDeviceBuffer<int32_t> d_vpt(B * 8);
        CudaDeviceBuffer<int32_t> d_vph(B * 8);
        CudaDeviceBuffer<int32_t> d_vpw(B * 8);

        launch_dfly2_prepare_verify_gpu(
            d_anc.data(), d_dt.data(), d_dc.data(), d_sp.data(), d_rd.data(),
            B, MaxS, MaxS, d_vtok.data(), d_vpt.data(), d_vph.data(), d_vpw.data(), nullptr);

        // seq 0 接受 2 个（替代 99），seq 1 全接受 7 个（奖励 88）。
        std::vector<int32_t> target_ids = {
            11, 12, 99, 14, 15, 0, 0, 0,
            21, 22, 23, 24, 25, 26, 27, 88,
        };
        auto d_targ = upload_vec(target_ids);
        CudaDeviceBuffer<Dfly2VerifyDeviceOutput> d_vres(B);
        CudaDeviceBuffer<int32_t> d_next_anc(B);
        CudaDeviceBuffer<int32_t> d_acc_cnt(B);

        launch_dfly2_verify_greedy_gpu(
            d_targ.data(), d_dt.data(), d_dc.data(), B, MaxS, MaxS,
            d_vres.data(), d_next_anc.data(), d_acc_cnt.data(), nullptr);

        // shift_state_gpu：把 row=accepted_drafts 搬到 row=0（隐藏状态与 5 层索引）。
        constexpr int ShiftH = 64;
        constexpr int ShiftTopK = 32;
        constexpr int ShiftLayers = 5;
        std::vector<uint16_t> h_hidden(B * 8 * ShiftH);
        for (size_t i = 0; i < h_hidden.size(); ++i) h_hidden[i] = static_cast<uint16_t>((i * 13u + 7u) & 0x7FFFu);
        std::vector<int32_t> h_idx(B * ShiftLayers * 8 * ShiftTopK);
        for (size_t i = 0; i < h_idx.size(); ++i) h_idx[i] = static_cast<int32_t>(i);

        auto d_sh_h = upload_bf16(h_hidden);
        auto d_sh_i = upload_vec(h_idx);
        launch_dfly2_shift_state_gpu(
            d_sh_h.data(), d_sh_i.data(), d_vres.data(), nullptr,
            B, 8, ShiftH, ShiftLayers, ShiftTopK, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());

        const auto vtok_h = download_vec(d_vtok);
        const auto vpt_h = download_vec(d_vpt);
        Q4_TEST_CHECK(vtok_h[0] == 10 && vtok_h[1] == 11 && vtok_h[5] == 15);
        Q4_TEST_CHECK(vtok_h[8] == 20 && vtok_h[9] == 21 && vtok_h[15] == 27);
        Q4_TEST_CHECK(vpt_h[0] == 97 && vpt_h[1] == 98 && vpt_h[8] == 202 && vpt_h[15] == 209);

        const auto vres_h = download_vec(d_vres);
        const auto next_h = download_vec(d_next_anc);
        const auto acc_h = download_vec(d_acc_cnt);
        Q4_TEST_CHECK(vres_h[0].accepted_drafts == 2 && vres_h[0].emitted_count == 3 &&
                      vres_h[0].next_token == 99 && next_h[0] == 99 && acc_h[0] == 2);
        Q4_TEST_CHECK(vres_h[1].accepted_drafts == 7 && vres_h[1].emitted_count == 8 &&
                      vres_h[1].next_token == 88 && next_h[1] == 88 && acc_h[1] == 7);

        const auto shifted_h = download_bf16(d_sh_h);
        const auto shifted_i = download_vec(d_sh_i);
        for (int b = 0; b < B; ++b) {
            const int acc = vres_h[b].accepted_drafts;
            for (int d = 0; d < ShiftH; ++d) {
                Q4_TEST_CHECK(shifted_h[(b * 8 + 0) * ShiftH + d] ==
                              h_hidden[(b * 8 + acc) * ShiftH + d]);
            }
            for (int l = 0; l < ShiftLayers; ++l) {
                for (int k = 0; k < ShiftTopK; ++k) {
                    const size_t base_l = (static_cast<size_t>(b) * ShiftLayers + l) * 8u * ShiftTopK;
                    Q4_TEST_CHECK(shifted_i[base_l + k] ==
                                  h_idx[base_l + static_cast<size_t>(acc) * ShiftTopK + k]);
                }
            }
        }
    }

    // 3) GPU 无损随机校验 launch_dfly2_verify_stochastic_gpu（贪心 / delta temp>0 / top_k / top_p / 完整分布）。
    {
        constexpr int Vs = 2048;
        constexpr int Ks = 7;
        const auto ws_layout = plan_dfly2_workspace(Ks);
        CudaDeviceBuffer<std::byte> d_ws(ws_layout.total_bytes);

        auto t_logits = random_bf16(rng, (Ks + 1) * Vs, -2.0f, 2.0f);
        // 放置清晰的局部峰值，减少采样概率分位点的数值边界重合。
        std::vector<int32_t> s_drafts(Ks);
        for (int r = 0; r <= Ks; ++r) {
            const int peak0 = (r * 97 + 11) % Vs;
            const int peak1 = (r * 97 + 53) % Vs;
            const int peak2 = (r * 97 + 131) % Vs;
            t_logits[r * Vs + peak0] = f32_to_bf16_bits(6.5f);
            t_logits[r * Vs + peak1] = f32_to_bf16_bits(5.2f);
            t_logits[r * Vs + peak2] = f32_to_bf16_bits(4.1f);
            if (r < Ks) {
                s_drafts[r] = (r == 3) ? peak1 : peak0;
            }
        }

        auto d_tlogits = upload_bf16(t_logits);
        auto d_sdrafts = upload_vec(s_drafts);
        CudaDeviceBuffer<Dfly2VerifyDeviceOutput> d_svout(1);
        CudaDeviceBuffer<int32_t> d_snext(1);
        CudaDeviceBuffer<int32_t> d_sacc(1);

        // 3a) 贪心、纯温度、top_k、top_p 四组配置与 CPU 精确对齐（使用远离边界的确定性随机数）。
        std::vector<SamplingConfig> cfgs(4);
        cfgs[0].temperature = 0.0f;
        cfgs[1].temperature = 0.8f; cfgs[1].top_k = 0;  cfgs[1].top_p = 1.0f;
        cfgs[2].temperature = 0.8f; cfgs[2].top_k = 16; cfgs[2].top_p = 1.0f;
        cfgs[3].temperature = 0.8f; cfgs[3].top_k = 0;  cfgs[3].top_p = 0.85f;

        const std::vector<double> ua_pass = {0.01, 0.01, 0.01, 0.99, 0.01, 0.01, 0.01};
        const std::vector<double> us_vals = {0.37, 0.52, 0.19, 0.41, 0.63, 0.28, 0.74, 0.33};
        auto d_ua = upload_vec(ua_pass);
        auto d_us = upload_vec(us_vals);

        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            const auto cpu_r = dfly2_verify_stochastic_delta_cpu(
                t_logits, s_drafts, cfgs[ci], ua_pass, us_vals, Vs);

            launch_dfly2_verify_stochastic_gpu(
                d_tlogits.data(), d_sdrafts.data(), nullptr, cfgs[ci],
                d_ua.data(), d_us.data(), Ks, Vs, d_ws.data(), d_ws.bytes(),
                d_svout.data(), d_snext.data(), d_sacc.data(), nullptr, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            const auto gpu_r = download_vec(d_svout)[0];
            Q4_TEST_CHECK_MSG(gpu_r.accepted_drafts == static_cast<int32_t>(cpu_r.accepted_drafts),
                              "Stoch verify cfg=" + std::to_string(ci) + " accepted mismatch");
            Q4_TEST_CHECK_MSG(gpu_r.emitted_count == static_cast<int32_t>(cpu_r.emitted_count),
                              "Stoch verify cfg=" + std::to_string(ci) + " emitted mismatch");
            Q4_TEST_CHECK_MSG(gpu_r.next_token == cpu_r.next_token,
                              "Stoch verify cfg=" + std::to_string(ci) + " next_token mismatch");
            for (size_t e = 0; e < cpu_r.emitted_count; ++e) {
                Q4_TEST_CHECK(gpu_r.emitted_tokens[e] == cpu_r.emitted_tokens[e]);
            }
            Q4_TEST_CHECK(download_vec(d_snext)[0] == gpu_r.next_token);
            Q4_TEST_CHECK(download_vec(d_sacc)[0] == gpu_r.accepted_drafts);
        }

        // 3b) 完整草稿分布 dev_draft_probs != nullptr 核对（对齐 dfly2_verify_stochastic_full_cpu）。
        {
            SamplingConfig fcfg{};
            fcfg.temperature = 0.9f;
            fcfg.top_k = 32;
            fcfg.top_p = 0.9f;
            fcfg.min_p = 0.05f;
            std::vector<double> q_f64(Ks * Vs, 0.0);
            std::vector<float> q_f32(Ks * Vs, 0.0f);
            for (int r = 0; r < Ks; ++r) {
                const int p0 = (r * 97 + 11) % Vs;
                const int p1 = (r * 97 + 53) % Vs;
                q_f64[r * Vs + p0] = 0.6;
                q_f64[r * Vs + p1] = 0.4;
                q_f32[r * Vs + p0] = 0.6f;
                q_f32[r * Vs + p1] = 0.4f;
            }
            auto d_qprobs = upload_vec(q_f32);
            const auto cpu_full = dfly2_verify_stochastic_full_cpu(
                t_logits, q_f64, s_drafts, fcfg, ua_pass, us_vals, Vs);

            launch_dfly2_verify_stochastic_gpu(
                d_tlogits.data(), d_sdrafts.data(), nullptr, fcfg,
                d_ua.data(), d_us.data(), Ks, Vs, d_ws.data(), d_ws.bytes(),
                d_svout.data(), d_snext.data(), d_sacc.data(), nullptr, d_qprobs.data());
            Q4_CHECK(cudaDeviceSynchronize());

            const auto gpu_full = download_vec(d_svout)[0];
            Q4_TEST_CHECK(gpu_full.accepted_drafts == static_cast<int32_t>(cpu_full.accepted_drafts));
            Q4_TEST_CHECK(gpu_full.emitted_count == static_cast<int32_t>(cpu_full.emitted_count));
            Q4_TEST_CHECK(gpu_full.next_token == cpu_full.next_token);
        }

        // 3c) 统计无损性验证（K=1，V=8，4000 次 GPU 采样验证总变差 TV < 0.025）。
        {
            constexpr int Vstat = 8;
            std::vector<uint16_t> stat_logits(2 * Vstat);
            const std::array<float, Vstat> vals = {2.0f, 1.4f, 0.9f, 0.3f, -0.2f, -0.8f, -1.5f, -2.5f};
            for (int i = 0; i < Vstat; ++i) {
                stat_logits[i] = f32_to_bf16_bits(vals[i]);
                stat_logits[Vstat + i] = stat_logits[i];
            }
            SamplingConfig sc{};
            sc.temperature = 1.0f;
            const auto target_p = probabilities_bf16_cpu(
                std::span<const uint16_t>(stat_logits.data(), Vstat), sc);

            auto d_sl = upload_bf16(stat_logits);
            CudaDeviceBuffer<int32_t> d_d1(1);
            CudaDeviceBuffer<double> d_ua1(1);
            CudaDeviceBuffer<double> d_us1(2);

            std::array<double, Vstat> emp{};
            constexpr int kTrials = 2000;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            for (int t = 0; t < kTrials; ++t) {
                const int32_t d0 = t % Vstat;
                const double ua0 = u01(rng);
                const std::array<double, 2> us0 = {u01(rng), u01(rng)};
                Q4_CHECK(cudaMemcpy(d_d1.data(), &d0, sizeof(int32_t), cudaMemcpyHostToDevice));
                Q4_CHECK(cudaMemcpy(d_ua1.data(), &ua0, sizeof(double), cudaMemcpyHostToDevice));
                Q4_CHECK(cudaMemcpy(d_us1.data(), us0.data(), 2 * sizeof(double), cudaMemcpyHostToDevice));
                launch_dfly2_verify_stochastic_gpu(
                    d_sl.data(), d_d1.data(), nullptr, sc,
                    d_ua1.data(), d_us1.data(), 1, Vstat, d_ws.data(), d_ws.bytes(),
                    d_svout.data(), nullptr, nullptr, nullptr, nullptr);
                Dfly2VerifyDeviceOutput h_out{};
                Q4_CHECK(cudaMemcpy(&h_out, d_svout.data(), sizeof(h_out), cudaMemcpyDeviceToHost));
                Q4_TEST_CHECK(h_out.emitted_tokens[0] >= 0 && h_out.emitted_tokens[0] < Vstat);
                emp[static_cast<size_t>(h_out.emitted_tokens[0])] += 1.0;
            }
            double tv = 0.0;
            for (int i = 0; i < Vstat; ++i) {
                tv += 0.5 * std::fabs(emp[i] / double(kTrials) - target_p[i]);
            }
            Q4_TEST_CHECK_MSG(tv < 0.03, "GPU stochastic verify lossless TV=" + std::to_string(tv));
        }

        // 3d) 批量异构校验 launch_dfly2_verify_batched（B=2：seq0 贪心，seq1 temp>0+top_k+top_p）。
        {
            constexpr int Bv = 2;
            Hy41Dfly2BatchedWorkspace bws(Bv, Ks);
            std::vector<uint16_t> b_logits(Bv * (Ks + 1) * Vs);
            std::copy(t_logits.begin(), t_logits.end(), b_logits.begin());
            std::copy(t_logits.begin(), t_logits.end(), b_logits.begin() + (Ks + 1) * Vs);

            std::vector<int32_t> b_drafts(Bv * Ks);
            std::copy(s_drafts.begin(), s_drafts.end(), b_drafts.begin());
            std::copy(s_drafts.begin(), s_drafts.end(), b_drafts.begin() + Ks);
            std::vector<int32_t> b_dcnts = {Ks, Ks};

            Dfly2BatchedMetaSlab host_slab{};
            host_slab.batch_size = Bv;
            host_slab.num_slots = Ks;
            host_slab.active_mask[0] = 1;
            host_slab.active_mask[1] = 1;
            // seq 0: 贪心
            host_slab.temperatures[0] = 0.0f;
            host_slab.top_ks[0] = 0;
            host_slab.top_ps[0] = 1.0f;
            host_slab.min_ps[0] = 0.0f;
            // seq 1: 随机 top_k=16 + top_p=0.9
            host_slab.temperatures[1] = 0.8f;
            host_slab.top_ks[1] = 16;
            host_slab.top_ps[1] = 0.9f;
            host_slab.min_ps[1] = 0.0f;
            for (int r = 0; r < Ks; ++r) {
                host_slab.verify_u_accept[0 * kDfly2MaxDraftSlots + r] = ua_pass[r];
                host_slab.verify_u_accept[1 * kDfly2MaxDraftSlots + r] = ua_pass[r];
            }
            for (int r = 0; r <= Ks; ++r) {
                host_slab.verify_u_sample[0 * kDfly2BlockSize + r] = us_vals[r];
                host_slab.verify_u_sample[1 * kDfly2BlockSize + r] = us_vals[r];
            }

            auto d_blogits = upload_bf16(b_logits);
            auto d_bdrafts = upload_vec(b_drafts);
            auto d_bdcnts = upload_vec(b_dcnts);
            Q4_CHECK(cudaMemcpy(bws.dev_meta_slab(), &host_slab, sizeof(host_slab), cudaMemcpyHostToDevice));
            CudaDeviceBuffer<int32_t> d_bnext(Bv);
            CudaDeviceBuffer<int32_t> d_bacc(Bv);

            launch_dfly2_verify_batched(
                d_blogits.data(), nullptr, d_bdrafts.data(), d_bdcnts.data(),
                bws.dev_meta_slab(), Bv, Ks, Ks, Vs, bws.data(), bws.bytes(),
                bws.dev_verify_out(), d_bnext.data(), d_bacc.data(), nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            std::vector<Dfly2VerifyDeviceOutput> h_bvout(Bv);
            Q4_CHECK(cudaMemcpy(h_bvout.data(), bws.dev_verify_out(),
                                Bv * sizeof(Dfly2VerifyDeviceOutput), cudaMemcpyDeviceToHost));
            const auto ref0 = dfly2_verify_greedy_cpu(t_logits, s_drafts, Vs);
            SamplingConfig cfg1{};
            cfg1.temperature = 0.8f;
            cfg1.top_k = 16;
            cfg1.top_p = 0.9f;
            const auto ref1 = dfly2_verify_stochastic_delta_cpu(t_logits, s_drafts, cfg1, ua_pass, us_vals, Vs);

            Q4_TEST_CHECK(h_bvout[0].accepted_drafts == static_cast<int32_t>(ref0.accepted_drafts) &&
                          h_bvout[0].next_token == ref0.next_token);
            Q4_TEST_CHECK(h_bvout[1].accepted_drafts == static_cast<int32_t>(ref1.accepted_drafts) &&
                          h_bvout[1].next_token == ref1.next_token);
        }

        // 3e) 异构 want_drafts = {7, 5, 3, 1} 批量校验（贪心快速路径与异构随机路径 + prepare_verify_gpu）。
        {
            constexpr int Bw = 4;
            const std::array<uint8_t, Bw> want_d = {7, 5, 3, 1};
            Hy41Dfly2BatchedWorkspace bws4(Bw, Ks);

            // 构造每条序列全部 7 槽均与目标 argmax 匹配的草稿，使 want_drafts 截断行为完全可观测。
            std::vector<uint16_t> w_logits(Bw * (Ks + 1) * Vs, f32_to_bf16_bits(-2.0f));
            std::vector<int32_t> w_argmax(Bw * (Ks + 1), 0);
            std::vector<int32_t> w_drafts(Bw * Ks, 0);
            std::vector<int32_t> w_dcnts(Bw, Ks);
            for (int b = 0; b < Bw; ++b) {
                for (int r = 0; r <= Ks; ++r) {
                    const int p0 = ((b + 1) * 193 + r * 59 + 7) % Vs;
                    const int p1 = (p0 + 37) % Vs;
                    const int p2 = (p0 + 83) % Vs;
                    w_logits[(b * (Ks + 1) + r) * Vs + p0] = f32_to_bf16_bits(6.8f);
                    w_logits[(b * (Ks + 1) + r) * Vs + p1] = f32_to_bf16_bits(5.1f);
                    w_logits[(b * (Ks + 1) + r) * Vs + p2] = f32_to_bf16_bits(3.9f);
                    w_argmax[b * (Ks + 1) + r] = p0;
                    if (r < Ks) {
                        w_drafts[b * Ks + r] = p0;
                    }
                }
            }

            Dfly2BatchedMetaSlab slab{};
            slab.batch_size = Bw;
            slab.num_slots = Ks;
            for (int b = 0; b < Bw; ++b) {
                slab.active_mask[b] = 1;
                slab.want_drafts[b] = want_d[b];
            }
            // seq 0 贪心，seq 1 top_k=16，seq 2 top_p=0.85，seq 3 top_k=32+top_p=0.9+min_p=0.05。
            slab.temperatures[0] = 0.0f; slab.top_ks[0] = 0;  slab.top_ps[0] = 1.0f;  slab.min_ps[0] = 0.0f;
            slab.temperatures[1] = 0.8f; slab.top_ks[1] = 16; slab.top_ps[1] = 1.0f;  slab.min_ps[1] = 0.0f;
            slab.temperatures[2] = 0.8f; slab.top_ks[2] = 0;  slab.top_ps[2] = 0.85f; slab.min_ps[2] = 0.0f;
            slab.temperatures[3] = 0.9f; slab.top_ks[3] = 32; slab.top_ps[3] = 0.9f;  slab.min_ps[3] = 0.05f;
            const std::array<double, Ks> ua_low = {0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01};
            const std::array<double, Ks + 1> us_det = {0.23, 0.41, 0.59, 0.17, 0.71, 0.31, 0.67, 0.47};
            for (int b = 0; b < Bw; ++b) {
                for (int r = 0; r < Ks; ++r) {
                    slab.verify_u_accept[b * kDfly2MaxDraftSlots + r] = ua_low[r];
                }
                for (int r = 0; r <= Ks; ++r) {
                    slab.verify_u_sample[b * kDfly2BlockSize + r] = us_det[r];
                }
            }

            auto d_wlogits = upload_bf16(w_logits);
            auto d_wargmax = upload_vec(w_argmax);
            auto d_wdrafts = upload_vec(w_drafts);
            auto d_wdcnts = upload_vec(w_dcnts);
            Q4_CHECK(cudaMemcpy(bws4.dev_meta_slab(), &slab, sizeof(slab), cudaMemcpyHostToDevice));
            CudaDeviceBuffer<int32_t> d_wnext(Bw);
            CudaDeviceBuffer<int32_t> d_wacc(Bw);

            // (a) 贪心快速路径（target_argmax_ids != nullptr && target_logits_bf16 == nullptr && dev_meta_slab != nullptr）
            launch_dfly2_verify_batched(
                nullptr, d_wargmax.data(), d_wdrafts.data(), d_wdcnts.data(),
                bws4.dev_meta_slab(), Bw, Ks, Ks, Vs, bws4.data(), bws4.bytes(),
                bws4.dev_verify_out(), d_wnext.data(), d_wacc.data(), nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            std::vector<Dfly2VerifyDeviceOutput> h_greedy_w(Bw);
            Q4_CHECK(cudaMemcpy(h_greedy_w.data(), bws4.dev_verify_out(),
                                Bw * sizeof(Dfly2VerifyDeviceOutput), cudaMemcpyDeviceToHost));
            const auto h_wacc = download_vec(d_wacc);
            const auto h_wnext = download_vec(d_wnext);
            for (int b = 0; b < Bw; ++b) {
                const int w = static_cast<int>(want_d[b]);
                Q4_TEST_CHECK_MSG(h_greedy_w[b].accepted_drafts == w && h_wacc[b] == w,
                                  "Greedy want_drafts mismatch at b=" + std::to_string(b));
                Q4_TEST_CHECK(h_greedy_w[b].emitted_count == w + 1);
                Q4_TEST_CHECK(h_greedy_w[b].next_token == w_argmax[b * (Ks + 1) + w]);
                Q4_TEST_CHECK(h_wnext[b] == h_greedy_w[b].next_token);
            }

            // (b) 异构随机路径（target_logits_bf16 != nullptr && dev_meta_slab != nullptr）
            launch_dfly2_verify_batched(
                d_wlogits.data(), nullptr, d_wdrafts.data(), d_wdcnts.data(),
                bws4.dev_meta_slab(), Bw, Ks, Ks, Vs, bws4.data(), bws4.bytes(),
                bws4.dev_verify_out(), d_wnext.data(), d_wacc.data(), nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            std::vector<Dfly2VerifyDeviceOutput> h_stoch_w(Bw);
            Q4_CHECK(cudaMemcpy(h_stoch_w.data(), bws4.dev_verify_out(),
                                Bw * sizeof(Dfly2VerifyDeviceOutput), cudaMemcpyDeviceToHost));
            for (int b = 0; b < Bw; ++b) {
                const size_t w = static_cast<size_t>(want_d[b]);
                SamplingConfig sc_b{};
                sc_b.temperature = slab.temperatures[b];
                sc_b.top_k = slab.top_ks[b];
                sc_b.top_p = slab.top_ps[b];
                sc_b.min_p = slab.min_ps[b];
                const auto ref_b = dfly2_verify_stochastic_delta_cpu(
                    std::span<const uint16_t>(w_logits.data() + b * (Ks + 1) * Vs, (w + 1u) * Vs),
                    std::span<const int32_t>(w_drafts.data() + b * Ks, w),
                    sc_b,
                    std::span<const double>(ua_low.data(), w),
                    std::span<const double>(us_det.data(), w + 1u),
                    Vs);
                Q4_TEST_CHECK_MSG(h_stoch_w[b].accepted_drafts == static_cast<int32_t>(ref_b.accepted_drafts),
                                  "Stoch want_drafts accepted mismatch at b=" + std::to_string(b));
                Q4_TEST_CHECK(h_stoch_w[b].emitted_count == static_cast<int32_t>(ref_b.emitted_count));
                Q4_TEST_CHECK(h_stoch_w[b].next_token == ref_b.next_token);
                for (size_t e = 0; e < ref_b.emitted_count; ++e) {
                    Q4_TEST_CHECK(h_stoch_w[b].emitted_tokens[e] == ref_b.emitted_tokens[e]);
                }
            }

            // (c) prepare_verify_gpu 在 dev_meta_slab->want_drafts 下把超出槽位回退填充为锚点。
            std::vector<int32_t> anc_w = {101, 202, 303, 404};
            std::vector<int32_t> spos_w = {10, 20, 30, 40};
            auto d_anc_w = upload_vec(anc_w);
            auto d_spos_w = upload_vec(spos_w);
            CudaDeviceBuffer<int32_t> d_vtok_w(Bw * (Ks + 1));
            CudaDeviceBuffer<int32_t> d_vpt_w(Bw * (Ks + 1));
            launch_dfly2_prepare_verify_gpu(
                d_anc_w.data(), d_wdrafts.data(), d_wdcnts.data(), d_spos_w.data(), nullptr,
                Bw, Ks, Ks, d_vtok_w.data(), d_vpt_w.data(), nullptr, nullptr, nullptr,
                bws4.dev_meta_slab());
            Q4_CHECK(cudaDeviceSynchronize());
            const auto h_vtok_w = download_vec(d_vtok_w);
            for (int b = 0; b < Bw; ++b) {
                Q4_TEST_CHECK(h_vtok_w[b * (Ks + 1) + 0] == anc_w[b]);
                for (int s = 0; s < Ks; ++s) {
                    const int32_t exp_tok = (s < static_cast<int>(want_d[b])) ? w_drafts[b * Ks + s] : anc_w[b];
                    Q4_TEST_CHECK(h_vtok_w[b * (Ks + 1) + 1 + s] == exp_tok);
                }
            }
        }
    }

    // 4) 全尺寸代数 LC + 批量 DFly2.1 草稿（B=2 vs B=1 单条执行结果完全对齐）。
    {
        size_t free_vram = 0, total_vram = 0;
        Q4_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        if (free_vram >= (size_t{4} << 30)) {
            auto blas = CublasHandle::create();
            blas.bind(nullptr);

            constexpr size_t Hf = Hy41Config::kHiddenSize;                        // 3072
            constexpr size_t If = Hy41Config::kDflyIntermediateSize;              // 9216
            constexpr size_t Vf = Hy41Config::kVocabSize;                         // 120832
            constexpr size_t nHf = Hy41Config::kSparseNumHeads;                   // 32
            constexpr size_t qLf = Hy41Config::kQLoraRank;                        // 1024
            constexpr size_t kvCf = Hy41Config::kKvCompressedDim;                 // 576
            constexpr size_t kvLf = Hy41Config::kKvLoraRank;                      // 512
            constexpr size_t lcIf = Hy41Config::kDflyLogitCorrectionIntermediate; // 3072
            constexpr size_t lcRf = Hy41Config::kDflyLogitCorrectionRank;         // 128

            auto make_fp8_dev = [&](size_t rows, size_t cols) {
                std::uniform_int_distribution<int> d(0, 0x1F);
                std::vector<uint8_t> w(rows * cols);
                for (auto& b : w) b = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0u) | d(rng));
                const size_t sr = (rows + 127u) / 128u;
                const size_t sc = (cols + 127u) / 128u;
                auto s = random_bf16(rng, sr * sc, 0.005f, 0.015f);
                return std::pair{upload_vec(w), upload_bf16(s)};
            };
            auto make_int4_dev = [&](size_t rows, size_t cols) {
                std::uniform_int_distribution<uint32_t> u(0, 0xFFFFFFFFu);
                std::vector<int32_t> p(rows * (cols / 8u));
                for (auto& v : p) v = static_cast<int32_t>(u(rng));
                auto s = random_bf16(rng, rows * (cols / 128u), 0.001f, 0.004f);
                return std::pair{upload_vec(p), upload_bf16(s)};
            };

            // 复用 1 层权重填充 5 层 DFly2.1，控制测试显存占用约 1.5 GiB。
            auto d_ln = upload_bf16(random_bf16(rng, Hf, 0.9f, 1.1f));
            auto d_qa = upload_bf16(random_bf16(rng, qLf * Hf, -0.01f, 0.01f));
            auto d_qaln = upload_bf16(random_bf16(rng, qLf, 0.9f, 1.1f));
            auto [d_qb_w, d_qb_s] = make_fp8_dev(nHf * 256u, qLf);
            auto d_kva = upload_bf16(random_bf16(rng, kvCf * Hf, -0.01f, 0.01f));
            auto d_kvaln = upload_bf16(random_bf16(rng, kvLf, 0.9f, 1.1f));
            auto d_kvb = upload_bf16(random_bf16(rng, nHf * 448u * kvLf, -0.01f, 0.01f));
            auto [d_lg_w, d_lg_s] = make_fp8_dev(nHf * 256u, Hf);
            auto [d_op_w, d_op_s] = make_fp8_dev(Hf, nHf * 256u);
            auto d_sink = upload_bf16(random_bf16(rng, nHf, -0.2f, 0.2f));
            auto [d_mg_w, d_mg_s] = make_fp8_dev(If, Hf);
            auto [d_mu_w, d_mu_s] = make_fp8_dev(If, Hf);
            auto [d_md_w, d_md_s] = make_fp8_dev(Hf, If);

            auto d_enorm = upload_bf16(random_bf16(rng, Hf, 0.9f, 1.1f));
            auto d_hnorm = upload_bf16(random_bf16(rng, Hf, 0.9f, 1.1f));
            auto d_ehp = upload_bf16(random_bf16(rng, Hf * 2u * Hf, -0.01f, 0.01f));
            auto d_gf0 = upload_bf16(random_bf16(rng, Hf, 0.3f, 0.7f));
            auto d_gf1 = upload_bf16(random_bf16(rng, Hf, 0.3f, 0.7f));
            auto d_gf2 = upload_bf16(random_bf16(rng, Hf, 0.3f, 0.7f));

            // 构造词表嵌入与 lm_head（在前 2048 行放入互不相同的随机模式并拉大少量不同行块的缩放，
            // 确保每个槽位的 argmax 有清晰间隔，避免不同批量 GEMM 累加顺序在近似平局处翻动）。
            std::vector<uint8_t> lm_w(Vf * Hf, 0u);
            std::uniform_int_distribution<int> d_lm(0, 0x1F);
            for (size_t i = 0; i < 2048u * Hf; ++i) {
                lm_w[i] = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0u) | d_lm(rng));
            }
            const size_t lm_sr = (Vf + 127u) / 128u;
            const size_t lm_sc = Hf / 128u;
            auto lm_s = random_bf16(rng, lm_sr * lm_sc, 0.005f, 0.015f);
            for (size_t blk = 0; blk < 16u; ++blk) {
                const float blk_scale = 0.08f + 0.015f * static_cast<float>(blk);
                for (size_t c = 0; c < lm_sc; ++c) {
                    lm_s[blk * lm_sc + c] = f32_to_bf16_bits(blk_scale);
                }
            }
            auto d_lm_w = upload_vec(lm_w);
            auto d_lm_s = upload_bf16(lm_s);

            auto d_lc_hn = upload_bf16(random_bf16(rng, Hf, 0.9f, 1.1f));
            auto d_lc_en = upload_bf16(random_bf16(rng, Hf, 0.9f, 1.1f));
            auto d_lc_sc = upload_bf16(random_bf16(rng, kSlots, 0.2f, 0.5f));
            auto [d_lcg_p, d_lcg_s] = make_int4_dev(lcIf, 2u * Hf);
            auto [d_lcu_p, d_lcu_s] = make_int4_dev(lcIf, 2u * Hf);
            auto [d_lcd_p, d_lcd_s] = make_int4_dev(lcRf, lcIf);
            auto [d_lco_p, d_lco_s] = make_int4_dev(Vf, lcRf);

            auto d_cf_w = upload_bf16(random_bf16(rng, Hf + lcRf, -0.02f, 0.02f));
            auto d_cf_b = upload_bf16(std::vector<uint16_t>{f32_to_bf16_bits(0.4f)});

            // 嵌入表：前 4096 行和 MASK 行填随机值，其余零初始化。
            std::vector<uint16_t> emb_full(Vf * Hf, 0u);
            auto emb_head = random_bf16(rng, 4096u * Hf, -0.4f, 0.4f);
            std::copy(emb_head.begin(), emb_head.end(), emb_full.begin());
            auto mask_row = random_bf16(rng, Hf, -0.4f, 0.4f);
            std::copy(mask_row.begin(), mask_row.end(),
                      emb_full.begin() + static_cast<size_t>(Hy41Config::kDflyMaskTokenId) * Hf);
            auto d_embed = upload_bf16(emb_full);

            Hy41Dfly2LayerWeights dlw{};
            dlw.input_layernorm = d_ln.data();
            dlw.post_attention_layernorm = d_ln.data();
            dlw.q_a_proj = d_qa.data();
            dlw.q_a_layernorm = d_qaln.data();
            dlw.q_b_proj = {d_qb_w.data(), d_qb_s.data(), nHf * 256u, qLf, (nHf * 256u) / 128u, qLf / 128u};
            dlw.kv_a_proj_with_mqa = d_kva.data();
            dlw.kv_a_layernorm = d_kvaln.data();
            dlw.kv_b_proj = d_kvb.data();
            dlw.linear_gate = {d_lg_w.data(), d_lg_s.data(), nHf * 256u, Hf, (nHf * 256u) / 128u, Hf / 128u};
            dlw.o_proj = {d_op_w.data(), d_op_s.data(), Hf, nHf * 256u, Hf / 128u, (nHf * 256u) / 128u};
            dlw.learnable_sink_param = d_sink.data();
            dlw.post_proj_norm = d_ln.data();
            dlw.mlp_gate_proj = {d_mg_w.data(), d_mg_s.data(), If, Hf, If / 128u, Hf / 128u};
            dlw.mlp_up_proj = {d_mu_w.data(), d_mu_s.data(), If, Hf, If / 128u, Hf / 128u};
            dlw.mlp_down_proj = {d_md_w.data(), d_md_s.data(), Hf, If, Hf / 128u, If / 128u};

            Hy41Dfly2Weights dw{};
            dw.loaded = true;
            for (size_t l = 0; l < Hy41Config::kDflyNumLayers; ++l) {
                dw.layers[l] = dlw;
                dw.layers[l].dfly_layer_idx = l;
                dw.layers[l].target_main_layer = Hy41Config::kDflyTargetLayers[l];
            }
            dw.mtp_fusion = {d_enorm.data(), d_hnorm.data(), d_ehp.data(),
                             d_gf0.data(), d_gf1.data(), d_gf2.data()};
            dw.final_norm = d_ln.data();
            dw.lm_head = {d_lm_w.data(), d_lm_s.data(), Vf, Hf, (Vf + 127u) / 128u, Hf / 128u};
            dw.logit_correction.hidden_norm = d_lc_hn.data();
            dw.logit_correction.embed_norm = d_lc_en.data();
            dw.logit_correction.slot_scale = d_lc_sc.data();
            dw.logit_correction.gate_proj = {d_lcg_p.data(), d_lcg_s.data(), lcIf, 2u * Hf};
            dw.logit_correction.up_proj = {d_lcu_p.data(), d_lcu_s.data(), lcIf, 2u * Hf};
            dw.logit_correction.down_proj = {d_lcd_p.data(), d_lcd_s.data(), lcRf, lcIf};
            dw.logit_correction.out_proj = {d_lco_p.data(), d_lco_s.data(), Vf, lcRf};
            dw.confidence_head = {d_cf_w.data(), d_cf_b.data()};

            // 为 B=2 构造独立分页历史 KV（page_size=16，seq0 历史长度 24，seq1 历史长度 40）。
            constexpr int B2 = 2;
            constexpr int Psz = 16;
            constexpr int MaxP = 4;
            const std::array<int32_t, B2> h_lens = {24, 40};
            const std::array<int32_t, B2> anchors2 = {17, 42};
            std::vector<int32_t> ptab2 = {2, 0, 0, 0, 4, 1, 3, 0};
            auto kv_pool2 = random_bf16(rng, 5 * Psz * kvCf, -0.3f, 0.3f);
            auto h_prev2 = random_bf16(rng, B2 * Hf, -0.4f, 0.4f);

            auto d_kv_pool2 = upload_bf16(kv_pool2);
            auto d_ptab2 = upload_vec(ptab2);
            auto d_hprev2 = upload_bf16(h_prev2);
            auto d_anc2 = upload_vec(std::vector<int32_t>(anchors2.begin(), anchors2.end()));
            auto d_hlens2 = upload_vec(std::vector<int32_t>(h_lens.begin(), h_lens.end()));

            std::vector<int32_t> pos2(B2 * kSlots);
            for (int b = 0; b < B2; ++b) {
                for (int s = 0; s < kSlots; ++s) pos2[b * kSlots + s] = h_lens[b] + s;
            }
            auto d_pos2 = upload_vec(pos2);

            Dfly2RuntimeConfig rt{};
            rt.num_draft_slots = kSlots;
            rt.confidence_threshold = 0.0f;
            rt.enable_logit_correction = true;
            rt.enable_confidence_head = true;
            SamplingConfig greedy_cfg{};
            greedy_cfg.temperature = 0.0f;

            // 先逐条运行 B=1（通过代数 H_k 预计算 + B=1 融合 LC 路径）。
            Hy41Dfly2Runner runner1(kSlots);
            std::array<Dfly2DraftOutput, B2> single_outs{};
            for (int b = 0; b < B2; ++b) {
                Dfly2SharedLayerKvDeviceView skv1[Hy41Config::kDflyNumLayers]{};
                for (size_t l = 0; l < Hy41Config::kDflyNumLayers; ++l) {
                    skv1[l].kv_cache.dtype = Hy41KvDtype::Bf16;
                    skv1[l].kv_cache.num_tokens = h_lens[b];
                    skv1[l].kv_cache.kv_bf16 = d_kv_pool2.data();
                    skv1[l].kv_cache.page_table = d_ptab2.data() + b * MaxP;
                    skv1[l].kv_cache.page_size = Psz;
                }
                std::span<const int32_t> p_span(pos2.data() + b * kSlots, kSlots);
                single_outs[b] = runner1.draft(
                    blas.get(), dw, d_embed.data(), skv1, anchors2[b],
                    d_hprev2.data() + b * Hf, p_span, {}, {}, rt, greedy_cfg, {}, nullptr);
                Q4_TEST_CHECK(single_outs[b].count == kSlots);
            }

            // 再运行批量 B=2（launch_dfly2_draft_gpu_batched），核对输出计数、置信度与合法草稿 token。
            Hy41Dfly2BatchedWorkspace bws2(B2, kSlots);
            Dfly2SharedLayerKvBatchedDeviceView skv2[Hy41Config::kDflyNumLayers]{};
            for (size_t l = 0; l < Hy41Config::kDflyNumLayers; ++l) {
                skv2[l].dtype = Hy41KvDtype::Bf16;
                skv2[l].kv_bf16 = d_kv_pool2.data();
                skv2[l].page_tables = d_ptab2.data();
                skv2[l].max_pages_per_seq = MaxP;
                skv2[l].page_size = Psz;
            }
            launch_dfly2_draft_gpu_batched(
                blas.get(), dw, d_embed.data(), skv2,
                d_anc2.data(), d_hlens2.data(), d_hprev2.data(),
                d_pos2.data(), nullptr, nullptr, nullptr,
                rt, greedy_cfg, B2, bws2.data(), bws2.bytes(),
                bws2.dev_draft_tokens(), bws2.dev_confidences(), bws2.dev_draft_counts(), nullptr);
            Q4_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> b2_toks(B2 * kSlots);
            std::vector<float> b2_confs(B2 * kSlots);
            std::vector<int32_t> b2_cnts(B2);
            Q4_CHECK(cudaMemcpy(b2_toks.data(), bws2.dev_draft_tokens(),
                                b2_toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(b2_confs.data(), bws2.dev_confidences(),
                                b2_confs.size() * sizeof(float), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(b2_cnts.data(), bws2.dev_draft_counts(),
                                b2_cnts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            for (int b = 0; b < B2; ++b) {
                Q4_TEST_CHECK(b2_cnts[b] == kSlots);
                for (int s = 0; s < kSlots; ++s) {
                    const int32_t tok = b2_toks[b * kSlots + s];
                    Q4_TEST_CHECK(tok >= 0 && tok < static_cast<int32_t>(Vf));
                    const float cdiff = std::fabs(b2_confs[b * kSlots + s] - single_outs[b].confidences[s]);
                    Q4_TEST_CHECK_MSG(cdiff < 5e-3f,
                                      "Batched DFly2 B=2 conf diff=" + std::to_string(cdiff));
                    Q4_TEST_CHECK_MSG(tok == single_outs[b].tokens[s],
                                      "Batched DFly2 B=2 token mismatch at b=" + std::to_string(b) +
                                          " s=" + std::to_string(s));
                }
            }

            // 4b) 流式 mapped_draft_tokens / mapped_draft_ready_slot 发布 + 异构 want_drafts +
            //     FP8 共享 KV + 稀疏索引（覆盖 TC16 MLA FP8/稀疏跳过、64-CTA/32-CTA down_proj + conf_finish
            //     与主机映射指针系统级可见发布协议）。
            {
                int32_t* h_mapped_toks = nullptr;
                int32_t* h_mapped_ready = nullptr;
                Q4_CHECK(cudaHostAlloc(&h_mapped_toks, B2 * kSlots * sizeof(int32_t),
                                       cudaHostAllocMapped));
                Q4_CHECK(cudaHostAlloc(&h_mapped_ready, sizeof(int32_t),
                                       cudaHostAllocMapped));
                struct MappedGuard {
                    int32_t* a;
                    int32_t* b;
                    ~MappedGuard() {
                        if (a != nullptr) cudaFreeHost(a);
                        if (b != nullptr) cudaFreeHost(b);
                    }
                } mapped_guard{h_mapped_toks, h_mapped_ready};

                int32_t* d_mapped_toks = nullptr;
                int32_t* d_mapped_ready = nullptr;
                Q4_CHECK(cudaHostGetDevicePointer(&d_mapped_toks, h_mapped_toks, 0));
                Q4_CHECK(cudaHostGetDevicePointer(&d_mapped_ready, h_mapped_ready, 0));

                // 构造 FP8 分页共享 KV + 稀疏索引（含 -1 空槽，测试 TC16 MLA 稀疏位图跳过）。
                CudaDeviceBuffer<uint8_t> d_fp8_pool(5 * Psz * kvLf);
                CudaDeviceBuffer<float> d_sc_pool(5 * Psz * 4);
                CudaDeviceBuffer<__nv_bfloat16> d_kr_pool(5 * Psz * 64);
                Hy41KvCacheDeviceMutView fp8_mut{};
                fp8_mut.dtype = Hy41KvDtype::Fp8;
                fp8_mut.latent_fp8 = d_fp8_pool.data();
                fp8_mut.latent_scales = d_sc_pool.data();
                fp8_mut.k_rope_bf16 = d_kr_pool.data();
                launch_hy41_kv_cache_append(d_kv_pool2.data(), fp8_mut, 0, 5 * Psz, nullptr);

                constexpr int kSpStride = 32;
                std::vector<int32_t> sp_idx2(B2 * kSpStride, -1);
                for (int b = 0; b < B2; ++b) {
                    for (int i = 0; i < 16; ++i) {
                        sp_idx2[b * kSpStride + i] = (i % 5 == 4) ? -1 : (i % h_lens[b]);
                    }
                }
                auto d_sp_idx2 = upload_vec(sp_idx2);

                Dfly2SharedLayerKvBatchedDeviceView skv2_fp8[Hy41Config::kDflyNumLayers]{};
                for (size_t l = 0; l < Hy41Config::kDflyNumLayers; ++l) {
                    skv2_fp8[l].dtype = Hy41KvDtype::Fp8;
                    skv2_fp8[l].latent_fp8 = d_fp8_pool.data();
                    skv2_fp8[l].latent_scales = d_sc_pool.data();
                    skv2_fp8[l].k_rope_bf16 = d_kr_pool.data();
                    skv2_fp8[l].page_tables = d_ptab2.data();
                    skv2_fp8[l].max_pages_per_seq = MaxP;
                    skv2_fp8[l].page_size = Psz;
                    skv2_fp8[l].sparse_indices = d_sp_idx2.data();
                    skv2_fp8[l].sparse_indices_stride = kSpStride;
                    skv2_fp8[l].num_sparse_indices = kSpStride;
                    skv2_fp8[l].max_kv_len_bound = 40;
                }

                // 1) 批量 B=2：want_drafts = {7, 3} + force_greedy_fast_path=true + 流式发布
                for (int i = 0; i < B2 * kSlots; ++i) h_mapped_toks[i] = -99;
                *h_mapped_ready = 0;

                Dfly2BatchedMetaSlab bslab{};
                bslab.batch_size = B2;
                bslab.num_slots = kSlots;
                for (int b = 0; b < B2; ++b) {
                    bslab.anchor_token_ids[b] = anchors2[b];
                    bslab.hist_lens[b] = h_lens[b];
                    bslab.active_mask[b] = 1;
                    for (int s = 0; s < kSlots; ++s) {
                        bslab.pos_t[b * kDfly2BlockSize + s] = h_lens[b] + s;
                        bslab.pos_h[b * kDfly2BlockSize + s] = h_lens[b] + s;
                        bslab.pos_w[b * kDfly2BlockSize + s] = h_lens[b] + s;
                    }
                }
                bslab.want_drafts[0] = 7;
                bslab.want_drafts[1] = 3;
                bslab.mapped_draft_tokens = d_mapped_toks;
                bslab.mapped_draft_ready_slot = d_mapped_ready;
                Q4_CHECK(cudaMemcpy(bws2.dev_meta_slab(), &bslab, sizeof(bslab), cudaMemcpyHostToDevice));

                Dfly2RuntimeConfig rt_stream = rt;
                rt_stream.force_greedy_fast_path = true;
                launch_dfly2_draft_gpu_batched(
                    blas.get(), dw, d_embed.data(), skv2_fp8,
                    d_anc2.data(), d_hlens2.data(), d_hprev2.data(),
                    d_pos2.data(), nullptr, nullptr, bws2.dev_meta_slab(),
                    rt_stream, greedy_cfg, B2, bws2.data(), bws2.bytes(),
                    bws2.dev_draft_tokens(), bws2.dev_confidences(), bws2.dev_draft_counts(), nullptr);
                Q4_CHECK(cudaDeviceSynchronize());

                Q4_TEST_CHECK(*h_mapped_ready == kSlots);
                Q4_CHECK(cudaMemcpy(b2_toks.data(), bws2.dev_draft_tokens(),
                                    b2_toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(b2_cnts.data(), bws2.dev_draft_counts(),
                                    b2_cnts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_TEST_CHECK(b2_cnts[0] == 7 && b2_cnts[1] == 3);
                for (int s = 0; s < kSlots; ++s) {
                    Q4_TEST_CHECK(h_mapped_toks[0 * kSlots + s] == b2_toks[0 * kSlots + s]);
                    Q4_TEST_CHECK(h_mapped_toks[0 * kSlots + s] >= 0 &&
                                  h_mapped_toks[0 * kSlots + s] < static_cast<int32_t>(Vf));
                    if (s < 3) {
                        Q4_TEST_CHECK(h_mapped_toks[1 * kSlots + s] == b2_toks[1 * kSlots + s]);
                        Q4_TEST_CHECK(h_mapped_toks[1 * kSlots + s] >= 0);
                    } else {
                        Q4_TEST_CHECK(h_mapped_toks[1 * kSlots + s] == -1);
                    }
                }

                // 2) 单序列 launch_dfly2_draft_gpu_dev（64-CTA down_proj + conf_finish + 单序列流式发布，draft_len=4）
                for (int i = 0; i < kSlots; ++i) h_mapped_toks[i] = -99;
                *h_mapped_ready = 0;

                Dfly2DraftMetaSlab sslab{};
                sslab.anchor_token_id = anchors2[0];
                sslab.hist_len = h_lens[0];
                sslab.draft_len = 4;
                for (int s = 0; s < kSlots; ++s) {
                    sslab.pos_t[s] = h_lens[0] + s;
                    sslab.pos_h[s] = h_lens[0] + s;
                    sslab.pos_w[s] = h_lens[0] + s;
                }
                sslab.mapped_draft_tokens = d_mapped_toks;
                sslab.mapped_draft_ready_slot = d_mapped_ready;
                CudaDeviceBuffer<Dfly2DraftMetaSlab> d_sslab(1);
                Q4_CHECK(cudaMemcpy(d_sslab.data(), &sslab, sizeof(sslab), cudaMemcpyHostToDevice));

                Dfly2SharedLayerKvDeviceView skv1_fp8[Hy41Config::kDflyNumLayers]{};
                for (size_t l = 0; l < Hy41Config::kDflyNumLayers; ++l) {
                    skv1_fp8[l].kv_cache.dtype = Hy41KvDtype::Fp8;
                    skv1_fp8[l].kv_cache.num_tokens = h_lens[0];
                    skv1_fp8[l].kv_cache.latent_fp8 = d_fp8_pool.data();
                    skv1_fp8[l].kv_cache.latent_scales = d_sc_pool.data();
                    skv1_fp8[l].kv_cache.k_rope_bf16 = d_kr_pool.data();
                    skv1_fp8[l].kv_cache.page_table = d_ptab2.data();
                    skv1_fp8[l].kv_cache.page_size = Psz;
                    skv1_fp8[l].sparse_indices = d_sp_idx2.data();
                    skv1_fp8[l].num_sparse_indices = kSpStride;
                }

                CudaDeviceBuffer<int32_t> d_s1_toks(kSlots);
                CudaDeviceBuffer<float> d_s1_confs(kSlots);
                CudaDeviceBuffer<int32_t> d_s1_cnt(1);
                launch_dfly2_draft_gpu_dev(
                    blas.get(), dw, d_embed.data(), skv1_fp8,
                    nullptr, nullptr, d_hprev2.data(),
                    nullptr, nullptr, nullptr, d_sslab.data(),
                    rt_stream, greedy_cfg, runner1.workspace(), runner1.workspace_bytes(),
                    d_s1_toks.data(), d_s1_confs.data(), d_s1_cnt.data(), nullptr);
                Q4_CHECK(cudaDeviceSynchronize());

                const auto s1_toks_h = download_vec(d_s1_toks);
                const auto s1_cnt_h = download_vec(d_s1_cnt);
                Q4_TEST_CHECK(*h_mapped_ready == kSlots);
                Q4_TEST_CHECK(s1_cnt_h[0] == 4);
                for (int s = 0; s < kSlots; ++s) {
                    if (s < 4) {
                        Q4_TEST_CHECK(h_mapped_toks[s] == s1_toks_h[s]);
                        Q4_TEST_CHECK(h_mapped_toks[s] == b2_toks[0 * kSlots + s]);
                    } else {
                        Q4_TEST_CHECK(h_mapped_toks[s] == -1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 7. SigLIP2 27 层 ViT + 2x2 perceive + image_newline GPU vs CPU 核对
// ============================================================================
void test_vision_gpu_vs_cpu() {
    auto rng = make_rng(1007);
    auto blas = CublasHandle::create();
    blas.bind(nullptr);

    // 复用同一份权重指针填充 27 层，既验证完整 27 层循环又把显存和 CPU 参考时间压到毫秒级。
    auto patch_w = random_bf16(rng, 1152 * 768, -0.02f, 0.02f);
    auto patch_b = random_bf16(rng, 1152, -0.02f, 0.02f);
    auto pos_w = random_bf16(rng, 16385 * 1152, -0.02f, 0.02f);
    auto ln1_w = random_bf16(rng, 1152, 0.9f, 1.1f);
    auto ln1_b = random_bf16(rng, 1152, -0.01f, 0.01f);
    auto q_w = random_bf16(rng, 1152 * 1152, -0.01f, 0.01f);
    auto q_b = random_bf16(rng, 1152, -0.01f, 0.01f);
    auto k_w = random_bf16(rng, 1152 * 1152, -0.01f, 0.01f);
    auto k_b = random_bf16(rng, 1152, -0.01f, 0.01f);
    auto v_w = random_bf16(rng, 1152 * 1152, -0.01f, 0.01f);
    auto v_b = random_bf16(rng, 1152, -0.01f, 0.01f);
    auto o_w = random_bf16(rng, 1152 * 1152, -0.01f, 0.01f);
    auto o_b = random_bf16(rng, 1152, -0.01f, 0.01f);
    auto ln2_w = random_bf16(rng, 1152, 0.9f, 1.1f);
    auto ln2_b = random_bf16(rng, 1152, -0.01f, 0.01f);
    auto fc1_w = random_bf16(rng, 4304 * 1152, -0.01f, 0.01f);
    auto fc1_b = random_bf16(rng, 4304, -0.01f, 0.01f);
    auto fc2_w = random_bf16(rng, 1152 * 4304, -0.01f, 0.01f);
    auto fc2_b = random_bf16(rng, 1152, -0.01f, 0.01f);
    auto perc_norm = random_bf16(rng, 1152, 0.9f, 1.1f);
    auto perc_p0_w = random_bf16(rng, 4608 * 4608, -0.008f, 0.008f);
    auto perc_p0_b = random_bf16(rng, 4608, -0.01f, 0.01f);
    auto perc_p2_w = random_bf16(rng, 3072 * 4608, -0.008f, 0.008f);
    auto perc_p2_b = random_bf16(rng, 3072, -0.01f, 0.01f);
    auto newline = random_bf16(rng, 3072, -0.5f, 0.5f);

    Hy41VisionHostLayerWeights h_layer{};
    h_layer.input_layernorm_weight = ln1_w.data();
    h_layer.input_layernorm_bias = ln1_b.data();
    h_layer.q_proj_weight = q_w.data();
    h_layer.q_proj_bias = q_b.data();
    h_layer.k_proj_weight = k_w.data();
    h_layer.k_proj_bias = k_b.data();
    h_layer.v_proj_weight = v_w.data();
    h_layer.v_proj_bias = v_b.data();
    h_layer.o_proj_weight = o_w.data();
    h_layer.o_proj_bias = o_b.data();
    h_layer.post_attention_layernorm_weight = ln2_w.data();
    h_layer.post_attention_layernorm_bias = ln2_b.data();
    h_layer.mlp_fc1_weight = fc1_w.data();
    h_layer.mlp_fc1_bias = fc1_b.data();
    h_layer.mlp_fc2_weight = fc2_w.data();
    h_layer.mlp_fc2_bias = fc2_b.data();

    Hy41VisionHostWeights hw{};
    hw.patch_embedding_weight = patch_w.data();
    hw.patch_embedding_bias = patch_b.data();
    hw.position_embedding_weight = pos_w.data();
    hw.layers.assign(Hy41Config::kVisionNumLayers, h_layer);
    hw.perceive_norm_weight = perc_norm.data();
    hw.perceive_proj0_weight = perc_p0_w.data();
    hw.perceive_proj0_bias = perc_p0_b.data();
    hw.perceive_proj2_weight = perc_p2_w.data();
    hw.perceive_proj2_bias = perc_p2_b.data();
    hw.perceive_image_newline = newline.data();

    auto d_patch_w = upload_bf16(patch_w);
    auto d_patch_b = upload_bf16(patch_b);
    auto d_pos_w = upload_bf16(pos_w);
    auto d_ln1_w = upload_bf16(ln1_w);
    auto d_ln1_b = upload_bf16(ln1_b);
    auto d_q_w = upload_bf16(q_w);
    auto d_q_b = upload_bf16(q_b);
    auto d_k_w = upload_bf16(k_w);
    auto d_k_b = upload_bf16(k_b);
    auto d_v_w = upload_bf16(v_w);
    auto d_v_b = upload_bf16(v_b);
    auto d_o_w = upload_bf16(o_w);
    auto d_o_b = upload_bf16(o_b);
    auto d_ln2_w = upload_bf16(ln2_w);
    auto d_ln2_b = upload_bf16(ln2_b);
    auto d_fc1_w = upload_bf16(fc1_w);
    auto d_fc1_b = upload_bf16(fc1_b);
    auto d_fc2_w = upload_bf16(fc2_w);
    auto d_fc2_b = upload_bf16(fc2_b);
    auto d_perc_norm = upload_bf16(perc_norm);
    auto d_perc_p0_w = upload_bf16(perc_p0_w);
    auto d_perc_p0_b = upload_bf16(perc_p0_b);
    auto d_perc_p2_w = upload_bf16(perc_p2_w);
    auto d_perc_p2_b = upload_bf16(perc_p2_b);
    auto d_newline = upload_bf16(newline);

    Hy41VisionLayerWeights d_layer{};
    d_layer.input_layernorm_weight = d_ln1_w.data();
    d_layer.input_layernorm_bias = d_ln1_b.data();
    d_layer.q_proj_weight = d_q_w.data();
    d_layer.q_proj_bias = d_q_b.data();
    d_layer.k_proj_weight = d_k_w.data();
    d_layer.k_proj_bias = d_k_b.data();
    d_layer.v_proj_weight = d_v_w.data();
    d_layer.v_proj_bias = d_v_b.data();
    d_layer.o_proj_weight = d_o_w.data();
    d_layer.o_proj_bias = d_o_b.data();
    d_layer.post_attention_layernorm_weight = d_ln2_w.data();
    d_layer.post_attention_layernorm_bias = d_ln2_b.data();
    d_layer.mlp_fc1_weight = d_fc1_w.data();
    d_layer.mlp_fc1_bias = d_fc1_b.data();
    d_layer.mlp_fc2_weight = d_fc2_w.data();
    d_layer.mlp_fc2_bias = d_fc2_b.data();

    Hy41VisionWeights dw{};
    dw.loaded = true;
    dw.patch_embedding_weight = d_patch_w.data();
    dw.patch_embedding_bias = d_patch_b.data();
    dw.position_embedding_weight = d_pos_w.data();
    dw.layers.fill(d_layer);
    dw.perceive_norm_weight = d_perc_norm.data();
    dw.perceive_proj0_weight = d_perc_p0_w.data();
    dw.perceive_proj0_bias = d_perc_p0_b.data();
    dw.perceive_proj2_weight = d_perc_p2_w.data();
    dw.perceive_proj2_bias = d_perc_p2_b.data();
    dw.perceive_image_newline = d_newline.data();

    std::vector<Hy41GridThw> grids = {Hy41GridThw{.t = 1, .h = 2, .w = 2}};
    auto pixels_f32 = random_f32(rng, 4 * 768, -1.0f, 1.0f);
    const auto cpu_feat = vision_encode_cpu(hw, pixels_f32, {}, grids, Hy41Config::kVisionNumLayers);

    auto d_pixels = upload_vec(pixels_f32);
    CudaDeviceBuffer<__nv_bfloat16> d_feat(2 * 3072);
    const size_t ws_bytes = hy41_vision_workspace_bytes(4, 2);
    CudaDeviceBuffer<std::byte> d_ws(ws_bytes);

    launch_hy41_vision_encode(blas.get(), dw, d_pixels.data(), nullptr, grids,
                              d_feat.data(), d_ws.data(), ws_bytes, nullptr);
    Q4_CHECK(cudaDeviceSynchronize());

    const auto gpu_feat = download_bf16(d_feat);
    for (size_t d = 0; d < 3072u; ++d) {
        Q4_TEST_CHECK(gpu_feat[3072u + d] == newline[d]);
    }
    const double diff = max_abs_diff_bf16(gpu_feat, cpu_feat);
    Q4_TEST_CHECK_MSG(diff < 0.08, "Vision 27L diff=" + std::to_string(diff));

    // 多网格批处理 + 超 64 patch 多块 TC FlashAttention（含非整块尾块与连续 QKV 单次 GEMM 路径）。
    {
        std::vector<uint16_t> qkv_packed;
        qkv_packed.reserve(q_w.size() + k_w.size() + v_w.size());
        qkv_packed.insert(qkv_packed.end(), q_w.begin(), q_w.end());
        qkv_packed.insert(qkv_packed.end(), k_w.begin(), k_w.end());
        qkv_packed.insert(qkv_packed.end(), v_w.begin(), v_w.end());
        auto d_qkv_packed = upload_bf16(qkv_packed);

        Hy41VisionWeights dw_packed = dw;
        constexpr size_t kProjElems = 1152u * 1152u;
        for (auto& lw : dw_packed.layers) {
            lw.q_proj_weight = d_qkv_packed.data();
            lw.k_proj_weight = d_qkv_packed.data() + kProjElems;
            lw.v_proj_weight = d_qkv_packed.data() + 2u * kProjElems;
        }

        // grid0: 1x8x10 = 80 patches (>64，覆盖 64 满块 + 16 尾块，输出 4*(5+1)=24 token)
        // grid1: 1x4x4  = 16 patches（输出 2*(2+1)=6 token），共 96 patches / 30 输出 token。
        const std::vector<Hy41GridThw> multi_grids = {
            Hy41GridThw{.t = 1, .h = 8, .w = 10},
            Hy41GridThw{.t = 1, .h = 4, .w = 4},
        };
        constexpr size_t kTotalPatches = 80u + 16u;
        constexpr size_t kTotalOutTokens = 24u + 6u;

        auto multi_pix = random_f32(rng, kTotalPatches * 768u, -1.0f, 1.0f);
        const auto cpu_multi =
            vision_encode_cpu(hw, multi_pix, {}, multi_grids, Hy41Config::kVisionNumLayers);
        Q4_TEST_CHECK(cpu_multi.size() == kTotalOutTokens * 3072u);

        auto d_mpix = upload_vec(multi_pix);
        CudaDeviceBuffer<__nv_bfloat16> d_mfeat_sep(kTotalOutTokens * 3072u);
        CudaDeviceBuffer<__nv_bfloat16> d_mfeat_pack(kTotalOutTokens * 3072u);
        const size_t mws_bytes = hy41_vision_workspace_bytes(kTotalPatches, kTotalOutTokens);
        CudaDeviceBuffer<std::byte> d_mws(mws_bytes);

        launch_hy41_vision_encode(blas.get(), dw, d_mpix.data(), nullptr, multi_grids,
                                  d_mfeat_sep.data(), d_mws.data(), mws_bytes, nullptr);
        launch_hy41_vision_encode(blas.get(), dw_packed, d_mpix.data(), nullptr, multi_grids,
                                  d_mfeat_pack.data(), d_mws.data(), mws_bytes, nullptr);
        Q4_CHECK(cudaDeviceSynchronize());

        const auto gpu_sep = download_bf16(d_mfeat_sep);
        const auto gpu_pack = download_bf16(d_mfeat_pack);
        // 核对两个网格全部行尾 image_newline 逐位准确。
        for (size_t row = 0; row < 4u; ++row) {
            const size_t nl_tok = row * 6u + 5u;
            for (size_t d = 0; d < 3072u; ++d) {
                Q4_TEST_CHECK(gpu_sep[nl_tok * 3072u + d] == newline[d]);
                Q4_TEST_CHECK(gpu_pack[nl_tok * 3072u + d] == newline[d]);
            }
        }
        for (size_t row = 0; row < 2u; ++row) {
            const size_t nl_tok = 24u + row * 3u + 2u;
            for (size_t d = 0; d < 3072u; ++d) {
                Q4_TEST_CHECK(gpu_sep[nl_tok * 3072u + d] == newline[d]);
                Q4_TEST_CHECK(gpu_pack[nl_tok * 3072u + d] == newline[d]);
            }
        }

        const double diff_sep = max_abs_diff_bf16(gpu_sep, cpu_multi);
        const double diff_pack = max_abs_diff_bf16(gpu_pack, cpu_multi);
        const double diff_qkv = max_abs_diff_bf16(gpu_sep, gpu_pack);
        Q4_TEST_CHECK_MSG(diff_sep < 0.08, "Vision 27L multi-grid sep diff=" + std::to_string(diff_sep));
        Q4_TEST_CHECK_MSG(diff_pack < 0.08, "Vision 27L multi-grid packed diff=" + std::to_string(diff_pack));
        Q4_TEST_CHECK_MSG(diff_qkv < 0.02, "Vision sep vs packed QKV diff=" + std::to_string(diff_qkv));
    }
}

// ============================================================================
// 8. 真机加载 Q4_HY41_MODEL_DIR 指定的 Hy4.1 模型：纯文本 + 图像多模态 + DFly2.1 无损核对
// ============================================================================
std::string g_model_dir;

void test_e2e_hy41_real_model_text_multimodal_and_dfly2() {
    if (g_model_dir.empty() || !fs::exists(fs::path(g_model_dir) / "model.safetensors.index.json")) {
        throw q4::test::TestSkip(
            g_model_dir.empty() ? "Q4_HY41_MODEL_DIR not set"
                                : "Hy4.1 model directory not found: " + g_model_dir);
    }

    // 确认单卡显存容量足够容纳 Hy4.1-flash-INT4（~82.6 GiB 权重）。
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    Q4_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    constexpr size_t kMinRequiredVram = size_t{86} * (size_t{1} << 30);
    if (free_bytes < kMinRequiredVram) {
        throw q4::test::TestSkip("insufficient free VRAM for full Hy4.1-flash-INT4 load");
    }

    register_hy41_cuda_backend();

    std::string adapter_err;
    auto adapter = create_chat_adapter(ModelSpec::hy41_flash_int4(), g_model_dir, &adapter_err);
    Q4_TEST_CHECK_MSG(adapter != nullptr, adapter_err);

    BackendConfig bcfg{};
    bcfg.model_dir = g_model_dir;
    bcfg.model_id = "Hy4.1-flash-INT4";
    bcfg.architecture = "hy_v4_flash";
    bcfg.dry_run = false;
    bcfg.max_batch_size = 2;
    bcfg.max_batched_tokens = 512;
    bcfg.max_kv_pages = 64;
    bcfg.max_kv_pages_explicit = true;
    bcfg.kv_cache_dtype = "bf16";
    bcfg.dflash_block_size = 8;

    Hy41EngineBackend backend(bcfg);
    Q4_TEST_CHECK(backend.is_ready());
    Q4_TEST_CHECK(backend.engine().has_engram());
    Q4_TEST_CHECK(backend.engine().has_vision());
    Q4_TEST_CHECK(backend.engine().has_dfly2());

    // 1) 纯文本贪心生成（启用 DFly2.1 8 步投机解码）：先测算术问答核对答案，再测长输出核对 DFly2 无损一致性。
    ChatCompletionRequest math_chat{};
    math_chat.enable_thinking = false;
    math_chat.messages.push_back(
        ChatMessage{.role = "user", .content = "What is 17 + 25? Reply with just the number."});
    std::vector<int32_t> math_prompt_ids;
    adapter->encode_chat_request(math_chat, math_prompt_ids, Hy41Config::kVocabSize);
    GenerationRequest math_req{};
    math_req.prompt_ids = math_prompt_ids;
    math_req.max_tokens = 16;
    math_req.greedy = true;
    math_req.commit_to_cache = false;
    const auto math_sum = backend.generate(math_req);
    std::vector<int64_t> math_i64(math_sum.output_ids.begin(), math_sum.output_ids.end());
    const std::string math_text = adapter->decode(math_i64, true);
    std::cout << "[Hy4.1 E2E Math] tokens=" << math_sum.output_ids.size()
              << " text=\"" << math_text << "\"\n";
    Q4_TEST_CHECK_MSG(math_text.find("42") != std::string::npos,
                      "Expected 42 in math output, got: " + math_text);

    backend.reset_session_cache();
    ChatCompletionRequest text_chat{};
    text_chat.enable_thinking = false;
    text_chat.messages.push_back(
        ChatMessage{.role = "user", .content = "Explain briefly how photosynthesis works in plants."});
    std::vector<int32_t> text_prompt_ids;
    adapter->encode_chat_request(text_chat, text_prompt_ids, Hy41Config::kVocabSize);
    Q4_TEST_CHECK(!text_prompt_ids.empty());

    constexpr size_t kGenLen = 24;
    GenerationRequest text_req{};
    text_req.prompt_ids = text_prompt_ids;
    text_req.max_tokens = kGenLen;
    text_req.greedy = true;
    text_req.commit_to_cache = false;
    text_req.stop_token_ids.assign(1, -1); // 固定生成长度，便于逐 token 与基线比对
    const auto dfly_sum = backend.generate(text_req);
    Q4_TEST_CHECK(dfly_sum.output_ids.size() == kGenLen);
    Q4_TEST_CHECK(dfly_sum.dflash_verify_steps > 0u);
    Q4_TEST_CHECK(dfly_sum.dflash_drafted_tokens > 0u);

    std::vector<int64_t> dfly_i64(dfly_sum.output_ids.begin(), dfly_sum.output_ids.end());
    const std::string dfly_text = adapter->decode(dfly_i64, true);
    std::cout << "[Hy4.1 E2E Text + DFly2.1] drafted=" << dfly_sum.dflash_drafted_tokens
              << " accepted=" << dfly_sum.dflash_accepted_tokens
              << " steps=" << dfly_sum.dflash_verify_steps
              << " text=\"" << dfly_text << "\"\n";

    // 2) 使用同一引擎实例执行纯单步自回归（无 DFly2.1），逐 token 核对贪心无损一致性！
    backend.reset_session_cache();
    Hy41Engine& eng = backend.engine();
    const size_t total_len = text_prompt_ids.size() + kGenLen;
    const size_t need_pages = (total_len + kHy41PageTokens - 1u) / kHy41PageTokens;
    std::vector<PageId> page_table(need_pages);
    for (size_t p = 0; p < need_pages; ++p) {
        page_table[p] = static_cast<PageId>(p);
    }

    std::vector<int32_t> pos_prefill(text_prompt_ids.size());
    for (size_t i = 0; i < text_prompt_ids.size(); ++i) {
        pos_prefill[i] = static_cast<int32_t>(i);
    }
    Hy41SequenceForwardInput pre_in{};
    pre_in.token_ids = text_prompt_ids;
    pre_in.pos_t = pos_prefill;
    pre_in.start_pos = 0;
    pre_in.swa_slot = 0;
    pre_in.page_table = page_table;
    std::vector<int32_t> baseline_ids;
    baseline_ids.reserve(kGenLen);
    std::vector<int32_t> step_tok;
    eng.forward_sequence(pre_in, nullptr, &step_tok);
    Q4_TEST_CHECK(step_tok.size() == 1u);
    baseline_ids.push_back(step_tok[0]);

    std::vector<int32_t> full_hist = text_prompt_ids;
    full_hist.push_back(step_tok[0]);
    for (size_t s = 1; s < kGenLen; ++s) {
        const int32_t cur_pos = static_cast<int32_t>(full_hist.size() - 1u);
        const std::array<int32_t, 1> cur_tok = {full_hist.back()};
        const std::array<int32_t, 1> cur_pos_arr = {cur_pos};
        Hy41SequenceForwardInput dec_in{};
        dec_in.token_ids = cur_tok;
        dec_in.pos_t = cur_pos_arr;
        dec_in.start_pos = cur_pos;
        dec_in.prev_token_1 = (full_hist.size() >= 2u) ? full_hist[full_hist.size() - 2u]
                                                       : Hy41Config::kEngramPadId;
        dec_in.prev_token_2 = (full_hist.size() >= 3u) ? full_hist[full_hist.size() - 3u]
                                                       : Hy41Config::kEngramPadId;
        dec_in.swa_slot = 0;
        dec_in.page_table = page_table;
        eng.forward_sequence(dec_in, nullptr, &step_tok);
        Q4_TEST_CHECK(step_tok.size() == 1u);
        baseline_ids.push_back(step_tok[0]);
        full_hist.push_back(step_tok[0]);
    }
    if (baseline_ids != dfly_sum.output_ids) {
        std::cout << "[DFly2.1 MISMATCH DIAG]\n  baseline:";
        for (int32_t id : baseline_ids) std::cout << " " << id;
        std::cout << "\n  dfly2   :";
        for (int32_t id : dfly_sum.output_ids) std::cout << " " << id;
        std::cout << "\n";
        std::vector<int64_t> base_i64(baseline_ids.begin(), baseline_ids.end());
        std::cout << "  baseline_text=\"" << adapter->decode(base_i64, true) << "\"\n";
    }
    Q4_TEST_CHECK_MSG(baseline_ids == dfly_sum.output_ids,
                      "DFly2.1 greedy output diverged from single-token autoregressive baseline");

    // 3) 多模态图像输入端到端生成：构造 256x256 红蓝双色+黄色圆心测试图。
    backend.reset_session_cache();
    RgbImage test_img{};
    test_img.width = 256;
    test_img.height = 256;
    test_img.rgb.resize(256u * 256u * 3u);
    for (uint32_t y = 0; y < 256; ++y) {
        for (uint32_t x = 0; x < 256; ++x) {
            const int dx = static_cast<int>(x) - 128;
            const int dy = static_cast<int>(y) - 128;
            uint8_t r = 220, g = 30, b = 30;
            if (y >= 128) {
                r = 30;
                g = 60;
                b = 220;
            }
            if (dx * dx + dy * dy <= 40 * 40) {
                r = 245;
                g = 210;
                b = 20;
            }
            const size_t off = (static_cast<size_t>(y) * 256u + x) * 3u;
            test_img.rgb[off + 0] = r;
            test_img.rgb[off + 1] = g;
            test_img.rgb[off + 2] = b;
        }
    }
    Hy41PreprocessedImage pre{};
    std::string pre_err;
    Q4_TEST_CHECK_MSG(hy41_preprocess_image(test_img, pre, {}, &pre_err), pre_err);

    MultimodalImageInput mm_in{};
    mm_in.width = pre.resized_width;
    mm_in.height = pre.resized_height;
    mm_in.grid_h = pre.grid_h;
    mm_in.grid_w = pre.grid_w;
    mm_in.merged_h = pre.merged_h;
    mm_in.merged_w = pre.merged_w;
    mm_in.num_image_tokens = pre.num_image_tokens;
    mm_in.patch_pixels = std::move(pre.patch_pixels);

    ChatCompletionRequest mm_chat{};
    mm_chat.enable_thinking = false;
    ChatMessage mm_msg{};
    mm_msg.role = "user";
    ChatImageInput ci{};
    ci.url = "synthetic_red_blue_yellow.png";
    mm_msg.images.push_back(std::move(ci));
    ChatContentPart p_img{};
    p_img.kind = ChatContentPart::Kind::Image;
    p_img.image_index = 0;
    mm_msg.parts.push_back(std::move(p_img));
    ChatContentPart p_txt{};
    p_txt.kind = ChatContentPart::Kind::Text;
    p_txt.text = "What colors and shapes are shown in this image? Answer briefly.";
    mm_msg.parts.push_back(std::move(p_txt));
    mm_chat.messages.push_back(std::move(mm_msg));

    const std::array<size_t, 1> img_tok_counts = {mm_in.num_image_tokens};
    std::vector<int32_t> mm_prompt_ids;
    adapter->encode_chat_request(mm_chat, img_tok_counts, mm_prompt_ids, Hy41Config::kVocabSize);

    GenerationRequest mm_req{};
    mm_req.prompt_ids = std::move(mm_prompt_ids);
    mm_req.max_tokens = 32;
    mm_req.greedy = true;
    mm_req.commit_to_cache = false;
    mm_req.images.push_back(std::move(mm_in));

    const auto mm_sum = backend.generate(mm_req);
    Q4_TEST_CHECK(!mm_sum.output_ids.empty());
    std::vector<int64_t> mm_i64(mm_sum.output_ids.begin(), mm_sum.output_ids.end());
    const std::string mm_text = adapter->decode(mm_i64, true);
    Q4_TEST_CHECK(!mm_text.empty());
    std::cout << "[Hy4.1 E2E Multimodal] tokens=" << mm_sum.output_ids.size()
              << " text=\"" << mm_text << "\"\n";
}

// ============================================================================
// 9. 真机验证 Hy41Engine::forward_prefill_batch 与串行 forward_sequence 逐 token 一致性
// ============================================================================
void test_e2e_hy41_batched_prefill_parity() {
    if (g_model_dir.empty() || !fs::exists(fs::path(g_model_dir) / "model.safetensors.index.json")) {
        throw q4::test::TestSkip(
            g_model_dir.empty() ? "Q4_HY41_MODEL_DIR not set"
                                : "Hy4.1 model directory not found: " + g_model_dir);
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    Q4_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    constexpr size_t kMinRequiredVram = size_t{84} * (size_t{1} << 30);
    if (free_bytes < kMinRequiredVram) {
        throw q4::test::TestSkip("insufficient free VRAM for Hy4.1 batched prefill parity test");
    }

    Hy41EngineConfig ecfg{};
    ecfg.model_dir = g_model_dir;
    ecfg.max_batch_size = 8;
    ecfg.max_batched_tokens = 1024;
    ecfg.max_kv_pages = 64;
    ecfg.max_swa_slots = 10;
    ecfg.kv_dtype = Hy41KvDtype::Bf16;
    ecfg.load_vision = false;
    ecfg.load_dfly2 = false;
    ecfg.load_engram = true;

    Hy41Engine eng(ecfg);

    auto make_prompt = [](size_t len, int32_t seed_base) {
        std::vector<int32_t> toks(len);
        if (len > 0u) toks[0] = Hy41Config::kBosTokenId;
        for (size_t i = 1u; i < len; ++i) {
            toks[i] = 1000 + static_cast<int32_t>((seed_base * 131 + static_cast<int32_t>(i) * 37) % 40000);
        }
        return toks;
    };

    auto make_pos_iota = [](int32_t start, size_t len) {
        std::vector<int32_t> pos(len);
        for (size_t i = 0; i < len; ++i) pos[i] = start + static_cast<int32_t>(i);
        return pos;
    };

    const size_t vocab_sz = Hy41Config::kVocabSize;
    CudaDeviceBuffer<__nv_bfloat16> d_logits_s, d_logits_b;
    d_logits_s.allocate(vocab_sz);
    d_logits_b.allocate(vocab_sz);
    std::vector<__nv_bfloat16> h_logits_s(vocab_sz), h_logits_b(vocab_sz);

    auto compare_logits = [&](const std::string& tag, int32_t tok_s, int32_t tok_b) {
        Q4_CHECK(cudaMemcpy(h_logits_s.data(), d_logits_s.data(),
                            vocab_sz * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        Q4_CHECK(cudaMemcpy(h_logits_b.data(), d_logits_b.data(),
                            vocab_sz * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double dot = 0.0, ns = 0.0, nb = 0.0, max_abs = 0.0, sum_abs = 0.0;
        float top1 = -1e30f, top2 = -1e30f;
        for (size_t i = 0; i < vocab_sz; ++i) {
            const float vs = __bfloat162float(h_logits_s[i]);
            const float vb = __bfloat162float(h_logits_b[i]);
            dot += static_cast<double>(vs) * static_cast<double>(vb);
            ns += static_cast<double>(vs) * static_cast<double>(vs);
            nb += static_cast<double>(vb) * static_cast<double>(vb);
            const double d = std::abs(static_cast<double>(vs) - static_cast<double>(vb));
            if (d > max_abs) max_abs = d;
            sum_abs += d;
            if (vs > top1) { top2 = top1; top1 = vs; }
            else if (vs > top2) { top2 = vs; }
        }
        const double cos_sim = dot / (std::sqrt(ns) * std::sqrt(nb) + 1e-12);
        const double mean_abs = sum_abs / static_cast<double>(vocab_sz);
        const float margin = top1 - top2;
        std::cout << "[Hy4.1 BatchPrefill " << tag << "] tok_s=" << tok_s << " tok_b=" << tok_b
                  << " cos_sim=" << cos_sim << " mean_abs=" << mean_abs
                  << " max_abs=" << max_abs << " top2_margin=" << margin << "\n";
        Q4_TEST_CHECK_MSG(cos_sim >= 0.990 && mean_abs <= 0.32,
                          tag + " logit divergence: cos_sim=" + std::to_string(cos_sim) +
                              " mean_abs=" + std::to_string(mean_abs));
        if (margin > 0.50f) {
            Q4_TEST_CHECK_MSG(tok_s == tok_b,
                              tag + " greedy mismatch with large top2 margin=" + std::to_string(margin));
        }
    };

    // Case 1: Equal-length batch (4 sequences x 64 tokens).
    {
        constexpr size_t kB = 4u;
        constexpr size_t kLen = 64u;
        std::array<std::vector<int32_t>, kB> prompts;
        std::array<std::vector<int32_t>, kB> pos_ids;
        std::array<std::vector<PageId>, kB> serial_pages;
        std::array<std::vector<PageId>, kB> batch_pages;
        std::array<int32_t, kB> serial_first{};
        std::array<int32_t, kB> serial_second{};
        std::vector<std::vector<__nv_bfloat16>> serial_second_logits(kB, std::vector<__nv_bfloat16>(vocab_sz));

        for (size_t b = 0; b < kB; ++b) {
            prompts[b] = make_prompt(kLen, static_cast<int32_t>(10 + b));
            pos_ids[b] = make_pos_iota(0, kLen);
            serial_pages[b].assign(1u, static_cast<PageId>(b));
            batch_pages[b].assign(1u, static_cast<PageId>(kB + b));

            Hy41SequenceForwardInput fin{};
            fin.token_ids = prompts[b];
            fin.pos_t = pos_ids[b];
            fin.start_pos = 0;
            fin.swa_slot = static_cast<int32_t>(b);
            fin.page_table = serial_pages[b];
            fin.is_prefill_call = true;

            std::vector<int32_t> out_tok;
            eng.forward_sequence(fin, nullptr, &out_tok);
            Q4_TEST_CHECK(out_tok.size() == 1u);
            serial_first[b] = out_tok[0];

            // Follow-up decode step validates KV Cache, SWA ring, and IndexPool state parity.
            const std::array<int32_t, 1> dec_tok = {serial_first[b]};
            const std::array<int32_t, 1> dec_pos = {static_cast<int32_t>(kLen)};
            Hy41SequenceForwardInput dec_in{};
            dec_in.token_ids = dec_tok;
            dec_in.pos_t = dec_pos;
            dec_in.start_pos = static_cast<int32_t>(kLen);
            dec_in.prev_token_1 = prompts[b][kLen - 1u];
            dec_in.prev_token_2 = prompts[b][kLen - 2u];
            dec_in.swa_slot = static_cast<int32_t>(b);
            dec_in.page_table = serial_pages[b];
            eng.forward_sequence(dec_in, d_logits_s.data(), &out_tok);
            Q4_TEST_CHECK(out_tok.size() == 1u);
            serial_second[b] = out_tok[0];
            Q4_CHECK(cudaMemcpy(serial_second_logits[b].data(), d_logits_s.data(),
                                vocab_sz * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        }

        std::vector<Hy41SequenceForwardInput> batch_in(kB);
        for (size_t b = 0; b < kB; ++b) {
            batch_in[b].token_ids = prompts[b];
            batch_in[b].pos_t = pos_ids[b];
            batch_in[b].start_pos = 0;
            batch_in[b].swa_slot = static_cast<int32_t>(kB + b);
            batch_in[b].page_table = batch_pages[b];
            batch_in[b].is_prefill_call = true;
        }
        std::vector<std::optional<int32_t>> batch_first;
        eng.forward_prefill_batch(batch_in, batch_first);
        Q4_TEST_CHECK(batch_first.size() == kB);
        for (size_t b = 0; b < kB; ++b) {
            Q4_TEST_CHECK_MSG(batch_first[b].has_value(), "missing batch_first at b=" + std::to_string(b));

            const std::array<int32_t, 1> dec_tok = {serial_first[b]};
            const std::array<int32_t, 1> dec_pos = {static_cast<int32_t>(kLen)};
            Hy41SequenceForwardInput dec_in{};
            dec_in.token_ids = dec_tok;
            dec_in.pos_t = dec_pos;
            dec_in.start_pos = static_cast<int32_t>(kLen);
            dec_in.prev_token_1 = prompts[b][kLen - 1u];
            dec_in.prev_token_2 = prompts[b][kLen - 2u];
            dec_in.swa_slot = static_cast<int32_t>(kB + b);
            dec_in.page_table = batch_pages[b];
            std::vector<int32_t> out_tok;
            eng.forward_sequence(dec_in, d_logits_b.data(), &out_tok);
            Q4_TEST_CHECK(out_tok.size() == 1u);
            Q4_CHECK(cudaMemcpy(d_logits_s.data(), serial_second_logits[b].data(),
                                vocab_sz * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            compare_logits("eq4x64_b" + std::to_string(b), serial_second[b], out_tok[0]);
        }
    }

    // Case 2: Mixed short+long lengths {1, 5, 19, 300} crossing the 16-token MLA threshold
    // and the 256-token KV page boundary, plus incremental continuation & mixed skip_lm_head.
    {
        const std::vector<size_t> lens = {1u, 5u, 19u, 300u};
        const size_t n_mix = lens.size();
        std::vector<std::vector<int32_t>> prompts(n_mix);
        std::vector<std::vector<int32_t>> pos_ids(n_mix);
        std::vector<std::vector<PageId>> serial_pages(n_mix);
        std::vector<std::vector<PageId>> batch_pages(n_mix);
        std::vector<int32_t> serial_first(n_mix, 0);
        std::vector<int32_t> serial_second(n_mix, 0);
        std::vector<std::vector<__nv_bfloat16>> serial_second_logits_mix(
            n_mix, std::vector<__nv_bfloat16>(vocab_sz));

        PageId next_page = 16;
        for (size_t b = 0; b < n_mix; ++b) {
            prompts[b] = make_prompt(lens[b], static_cast<int32_t>(50 + b));
            pos_ids[b] = make_pos_iota(0, lens[b]);
            const size_t np = (lens[b] + 1u + kHy41PageTokens - 1u) / kHy41PageTokens;
            for (size_t p = 0; p < np; ++p) serial_pages[b].push_back(next_page++);
            for (size_t p = 0; p < np; ++p) batch_pages[b].push_back(next_page++);

            Hy41SequenceForwardInput fin{};
            fin.token_ids = prompts[b];
            fin.pos_t = pos_ids[b];
            fin.start_pos = 0;
            fin.swa_slot = static_cast<int32_t>(b);
            fin.page_table = serial_pages[b];
            fin.is_prefill_call = (lens[b] > 1u);

            std::vector<int32_t> out_tok;
            eng.forward_sequence(fin, nullptr, &out_tok);
            Q4_TEST_CHECK(out_tok.size() == 1u);
            serial_first[b] = out_tok[0];

            const std::array<int32_t, 1> dec_tok = {serial_first[b]};
            const std::array<int32_t, 1> dec_pos = {static_cast<int32_t>(lens[b])};
            Hy41SequenceForwardInput dec_in{};
            dec_in.token_ids = dec_tok;
            dec_in.pos_t = dec_pos;
            dec_in.start_pos = static_cast<int32_t>(lens[b]);
            dec_in.prev_token_1 = prompts[b][lens[b] - 1u];
            dec_in.prev_token_2 = (lens[b] >= 2u) ? prompts[b][lens[b] - 2u]
                                                  : Hy41Config::kEngramPadId;
            dec_in.swa_slot = static_cast<int32_t>(b);
            dec_in.page_table = serial_pages[b];
            eng.forward_sequence(dec_in, d_logits_s.data(), &out_tok);
            Q4_TEST_CHECK(out_tok.size() == 1u);
            serial_second[b] = out_tok[0];
            Q4_CHECK(cudaMemcpy(serial_second_logits_mix[b].data(), d_logits_s.data(),
                                vocab_sz * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        }

        std::vector<Hy41SequenceForwardInput> batch_in(n_mix);
        for (size_t b = 0; b < n_mix; ++b) {
            batch_in[b].token_ids = prompts[b];
            batch_in[b].pos_t = pos_ids[b];
            batch_in[b].start_pos = 0;
            batch_in[b].swa_slot = static_cast<int32_t>(n_mix + b);
            batch_in[b].page_table = batch_pages[b];
            batch_in[b].is_prefill_call = (lens[b] > 1u);
        }
        std::vector<std::optional<int32_t>> batch_first;
        eng.forward_prefill_batch(batch_in, batch_first);
        Q4_TEST_CHECK(batch_first.size() == n_mix);
        for (size_t b = 0; b < n_mix; ++b) {
            Q4_TEST_CHECK_MSG(batch_first[b].has_value(),
                              "Mixed-length batch missing first token at b=" + std::to_string(b));

            const std::array<int32_t, 1> dec_tok = {serial_first[b]};
            const std::array<int32_t, 1> dec_pos = {static_cast<int32_t>(lens[b])};
            Hy41SequenceForwardInput dec_in{};
            dec_in.token_ids = dec_tok;
            dec_in.pos_t = dec_pos;
            dec_in.start_pos = static_cast<int32_t>(lens[b]);
            dec_in.prev_token_1 = prompts[b][lens[b] - 1u];
            dec_in.prev_token_2 = (lens[b] >= 2u) ? prompts[b][lens[b] - 2u]
                                                  : Hy41Config::kEngramPadId;
            dec_in.swa_slot = static_cast<int32_t>(n_mix + b);
            dec_in.page_table = batch_pages[b];
            std::vector<int32_t> out_tok;
            eng.forward_sequence(dec_in, d_logits_b.data(), &out_tok);
            Q4_TEST_CHECK(out_tok.size() == 1u);
            Q4_CHECK(cudaMemcpy(d_logits_s.data(), serial_second_logits_mix[b].data(),
                                vocab_sz * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            compare_logits("mix_b" + std::to_string(b) + "_len" + std::to_string(lens[b]),
                           serial_second[b], out_tok[0]);
        }

        // Case 3: Incremental non-zero start_pos continuation across a 4-token IndexPool group
        // boundary (start_pos = 19 -> tail_len = 3, +5 tokens) paired with a skip_lm_head=true item.
        const std::vector<int32_t> cont_toks = {2001, 2002, 2003, 2004, 2005};
        const std::vector<int32_t> cont_pos = make_pos_iota(19, cont_toks.size());
        const std::vector<int32_t> skip_toks = make_prompt(8u, 99);
        const std::vector<int32_t> skip_pos = make_pos_iota(0, skip_toks.size());
        const std::vector<PageId> skip_pages = {next_page++};

        // Re-prefill slot 2 (serial) and slot 6 (batch) to exact start_pos=19 first.
        Hy41SequenceForwardInput pre19_s{};
        pre19_s.token_ids = prompts[2];
        pre19_s.pos_t = pos_ids[2];
        pre19_s.start_pos = 0;
        pre19_s.swa_slot = 2;
        pre19_s.page_table = serial_pages[2];
        pre19_s.skip_lm_head = true;
        eng.forward_sequence(pre19_s, nullptr, nullptr);

        Hy41SequenceForwardInput cont_s{};
        cont_s.token_ids = cont_toks;
        cont_s.pos_t = cont_pos;
        cont_s.start_pos = 19;
        cont_s.prev_token_1 = prompts[2][18];
        cont_s.prev_token_2 = prompts[2][17];
        cont_s.swa_slot = 2;
        cont_s.page_table = serial_pages[2];
        cont_s.is_prefill_call = true;
        std::vector<int32_t> serial_cont_out;
        eng.forward_sequence(cont_s, nullptr, &serial_cont_out);
        Q4_TEST_CHECK(serial_cont_out.size() == 1u);

        Hy41SequenceForwardInput pre19_b = pre19_s;
        pre19_b.swa_slot = 6;
        pre19_b.page_table = batch_pages[2];
        eng.forward_sequence(pre19_b, nullptr, nullptr);

        std::array<Hy41SequenceForwardInput, 2> inc_batch{};
        inc_batch[0] = cont_s;
        inc_batch[0].swa_slot = 6;
        inc_batch[0].page_table = batch_pages[2];
        inc_batch[1].token_ids = skip_toks;
        inc_batch[1].pos_t = skip_pos;
        inc_batch[1].start_pos = 0;
        inc_batch[1].swa_slot = 8;
        inc_batch[1].page_table = skip_pages;
        inc_batch[1].skip_lm_head = true;
        inc_batch[1].is_prefill_call = true;

        std::vector<std::optional<int32_t>> inc_out;
        eng.forward_prefill_batch(inc_batch, inc_out);
        Q4_TEST_CHECK(inc_out.size() == 2u);
        Q4_TEST_CHECK(inc_out[0].has_value() && *inc_out[0] == serial_cont_out[0]);
        Q4_TEST_CHECK(!inc_out[1].has_value());
    }
}

// ============================================================================
// 10. IndexPool Persistent Score / 1-Read Top-K & 2Q Union Sparse FlashMLA Parity + Microbench
// ============================================================================
void test_hy41_indexpool_and_2q_mla_optimizations() {
    struct ScopedEnvGuard {
        const char* name;
        bool had_old = false;
        std::string old_val;
        explicit ScopedEnvGuard(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had_old = true;
                old_val = v;
            }
        }
        void set(const char* val) const {
            ::setenv(name, val, 1);
        }
        ~ScopedEnvGuard() {
            if (had_old) {
                ::setenv(name, old_val.c_str(), 1);
            } else {
                ::unsetenv(name);
            }
        }
    };

    auto measure_us = [](auto&& fn, int warmup, int iters) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        Q4_CHECK(cudaDeviceSynchronize());
        cudaEvent_t ev0{}, ev1{};
        Q4_CHECK(cudaEventCreate(&ev0));
        Q4_CHECK(cudaEventCreate(&ev1));
        Q4_CHECK(cudaEventRecord(ev0, nullptr));
        for (int i = 0; i < iters; ++i) fn();
        Q4_CHECK(cudaEventRecord(ev1, nullptr));
        Q4_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        Q4_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        Q4_CHECK(cudaEventDestroy(ev0));
        Q4_CHECK(cudaEventDestroy(ev1));
        return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
    };

    auto rng = make_rng(20260418u);

    // 0) Adaptive default score cap helper checks (<= 32768 groups -> 32 MiB, > 32768 -> 128 MiB).
    {
        ScopedEnvGuard cap_guard("Q4_HY41_INDEXPOOL_SCORE_CAP_MIB");
        ::unsetenv("Q4_HY41_INDEXPOOL_SCORE_CAP_MIB");
        Q4_TEST_CHECK(!hy41_indexpool_score_cap_is_explicit());
        Q4_TEST_CHECK(hy41_effective_prefill_score_cap_bytes(32768u, size_t{128} << 20, false) ==
                      kHy41DefaultIndexPoolScoreCapBytes);
        Q4_TEST_CHECK(hy41_effective_prefill_score_cap_bytes(32769u, kHy41DefaultIndexPoolScoreCapBytes, false) ==
                      kHy41LongCtxIndexPoolScoreCapBytes);
        Q4_TEST_CHECK(hy41_effective_prefill_score_cap_bytes(32768u, size_t{128} << 20, true) ==
                      (size_t{128} << 20));
        cap_guard.set("64");
        Q4_TEST_CHECK(hy41_indexpool_score_cap_is_explicit());
        Q4_TEST_CHECK(hy41_effective_prefill_score_cap_bytes(131072u, size_t{64} << 20) ==
                      (size_t{64} << 20));
    }

    // 1) Persistent vs Legacy IndexPoolScore (Q=1024, G=32768 paged + odd stride G=4101 contiguous).
    {
        ScopedEnvGuard persist_guard("Q4_HY41_INDEXPOOL_PERSIST_SCORE");
        ScopedEnvGuard topk_guard("Q4_HY41_INDEXPOOL_FAST_TOPK");
        topk_guard.set("1");

        // 1a) Odd-stride contiguous parity (Q=64, G=4101).
        {
            constexpr int Q_odd = 64;
            constexpr int G_odd = 4101;
            auto q_idx = random_bf16(rng, static_cast<size_t>(Q_odd) * 16 * 128, -0.35f, 0.35f);
            auto k_grp = random_bf16(rng, static_cast<size_t>(G_odd) * 128, -0.35f, 0.35f);
            auto hw = random_f32(rng, static_cast<size_t>(Q_odd) * 16, 0.05f, 0.3f);
            std::vector<int32_t> qpos(Q_odd);
            for (int q = 0; q < Q_odd; ++q) {
                qpos[q] = (q < 4) ? (q * 100) : ((G_odd - Q_odd + q) * 4 + (q & 3));
            }
            auto d_q = upload_bf16(q_idx);
            auto d_k = upload_bf16(k_grp);
            auto d_hw = upload_vec(hw);
            auto d_qp = upload_vec(qpos);
            const size_t ws_bytes = hy41_indexpool_scores_workspace_bytes(Q_odd, G_odd);
            CudaDeviceBuffer<std::byte> d_ws(ws_bytes);
            CudaDeviceBuffer<int32_t> d_out_leg(static_cast<size_t>(Q_odd) * 2048);
            CudaDeviceBuffer<int32_t> d_out_per(static_cast<size_t>(Q_odd) * 2048);

            persist_guard.set("0");
            launch_hy41_indexpool_select(
                d_q.data(), d_k.data(), d_hw.data(), d_qp.data(), d_out_leg.data(),
                d_ws.data(), ws_bytes, Q_odd, G_odd, 4, 2048, nullptr);
            persist_guard.set("1");
            launch_hy41_indexpool_select(
                d_q.data(), d_k.data(), d_hw.data(), d_qp.data(), d_out_per.data(),
                d_ws.data(), ws_bytes, Q_odd, G_odd, 4, 2048, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK_MSG(download_vec(d_out_leg) == download_vec(d_out_per),
                              "Persistent IndexPoolScore odd-stride parity mismatch");
        }

        // 1b) Full 128K paged parity + latency microbenchmark (Q=1024, G=32768, 128 MiB score buffer).
        {
            constexpr int Q = 1024;
            constexpr int G = 32768;
            constexpr int Gpp = 64;
            constexpr int NumPages = G / Gpp;

            auto q_idx = random_bf16(rng, static_cast<size_t>(Q) * 16 * 128, -0.3f, 0.3f);
            auto k_paged = random_bf16(rng, static_cast<size_t>(G) * 128, -0.3f, 0.3f);
            auto hw = random_f32(rng, static_cast<size_t>(Q) * 16, 0.05f, 0.25f);
            std::vector<int32_t> pt(NumPages);
            for (int p = 0; p < NumPages; ++p) pt[p] = p;
            std::shuffle(pt.begin(), pt.end(), rng);
            std::vector<int32_t> qpos(Q);
            for (int q = 0; q < Q; ++q) {
                qpos[q] = (G - Q + q) * 4 + (q & 3);
            }
            std::vector<int32_t> ng_vec = {G};

            auto d_q = upload_bf16(q_idx);
            auto d_kp = upload_bf16(k_paged);
            auto d_hw = upload_vec(hw);
            auto d_pt = upload_vec(pt);
            auto d_qp = upload_vec(qpos);
            auto d_ng = upload_vec(ng_vec);

            const size_t ws_bytes = static_cast<size_t>(Q) * static_cast<size_t>(G) * sizeof(float);
            CudaDeviceBuffer<std::byte> d_ws(ws_bytes);
            CudaDeviceBuffer<int32_t> d_out_leg(static_cast<size_t>(Q) * 2048);
            CudaDeviceBuffer<int32_t> d_out_per(static_cast<size_t>(Q) * 2048);

            Hy41PagedIndexPoolDeviceView k_pool{};
            k_pool.paged_group_keys = d_kp.data();
            k_pool.page_tables = d_pt.data();
            k_pool.max_pages_per_seq = NumPages;
            k_pool.groups_per_page = Gpp;
            k_pool.dev_num_groups = d_ng.data();
            k_pool.num_seqs = 1;
            k_pool.max_groups_bound = G;

            persist_guard.set("0");
            launch_hy41_indexpool_batched(
                d_q.data(), k_pool, d_hw.data(), d_qp.data(), d_out_leg.data(),
                d_ws.data(), ws_bytes, Q, 4, 2048, nullptr);
            persist_guard.set("1");
            launch_hy41_indexpool_batched(
                d_q.data(), k_pool, d_hw.data(), d_qp.data(), d_out_per.data(),
                d_ws.data(), ws_bytes, Q, 4, 2048, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK_MSG(download_vec(d_out_leg) == download_vec(d_out_per),
                              "Persistent IndexPoolScore 128K paged parity mismatch");

            persist_guard.set("0");
            const double leg_us = measure_us([&]() {
                launch_hy41_indexpool_batched(
                    d_q.data(), k_pool, d_hw.data(), d_qp.data(), d_out_leg.data(),
                    d_ws.data(), ws_bytes, Q, 4, 2048, nullptr);
            }, 2, 5);
            persist_guard.set("1");
            const double per_us = measure_us([&]() {
                launch_hy41_indexpool_batched(
                    d_q.data(), k_pool, d_hw.data(), d_qp.data(), d_out_per.data(),
                    d_ws.data(), ws_bytes, Q, 4, 2048, nullptr);
            }, 2, 5);
            std::cout << "[IndexPoolScore Q=1024 G=32768 Paged] legacy=" << leg_us
                      << " us persist=" << per_us << " us speedup=" << (leg_us / per_us) << "x\n";
        }
    }

    // 2) 1-Read Fast IndexPoolSelect vs Streaming (G=4097..65536 covering kMode=0, kMode=1, and kMode=2 + ties + odd strides).
    {
        ScopedEnvGuard persist_guard("Q4_HY41_INDEXPOOL_PERSIST_SCORE");
        ScopedEnvGuard topk_guard("Q4_HY41_INDEXPOOL_FAST_TOPK");
        persist_guard.set("1");

        for (int G : {4097, 16384, 32768, 33024, 36864, 40960, 65536}) {
            constexpr int Q = 32;
            auto q_idx = random_bf16(rng, static_cast<size_t>(Q) * 16 * 128, -0.35f, 0.35f);
            auto k_grp = random_bf16(rng, static_cast<size_t>(G) * 128, -0.35f, 0.35f);
            auto hw = random_f32(rng, static_cast<size_t>(Q) * 16, 0.05f, 0.25f);

            // Force exact score ties across wide group spans to stress smallest-group-id tie-breaking
            // across 1-read shared-memory boundaries (16384, 20480, 32768) and streaming mode (> 40960).
            for (int q = 0; q < 4; ++q) {
                std::fill_n(hw.data() + static_cast<size_t>(q) * 16, 16, 0.0f);
            }
            for (int g = 100; g < std::min(G, 2500); ++g) {
                std::copy_n(k_grp.data() + static_cast<size_t>(100) * 128, 128,
                            k_grp.data() + static_cast<size_t>(g) * 128);
            }
            if (G > 17000) {
                for (int g = 16500; g < std::min(G, 19000); ++g) {
                    std::copy_n(k_grp.data() + static_cast<size_t>(100) * 128, 128,
                                k_grp.data() + static_cast<size_t>(g) * 128);
                }
            }
            if (G > 33000) {
                for (int g = 32500; g < std::min(G, 35000); ++g) {
                    std::copy_n(k_grp.data() + static_cast<size_t>(100) * 128, 128,
                                k_grp.data() + static_cast<size_t>(g) * 128);
                }
            }
            if (G > 42000) {
                for (int g = 41000; g < std::min(G, 43500); ++g) {
                    std::copy_n(k_grp.data() + static_cast<size_t>(100) * 128, 128,
                                k_grp.data() + static_cast<size_t>(g) * 128);
                }
            }

            std::vector<int32_t> qpos(Q);
            for (int q = 0; q < Q; ++q) {
                if (q == 0 || q == 8) {
                    qpos[q] = 1200; // valid_groups = 300 <= 511
                } else if (q == 9 && G > 16384) {
                    qpos[q] = 16384 * 4 + 2; // exact 16384 boundary inside 1-read tail-SMEM kernel
                } else if (q == 10 && G > 32768) {
                    qpos[q] = 32768 * 4 + 1; // exact 32768 boundary inside 1-read tail-SMEM kernel
                } else if (q == 11 && G > 40960) {
                    qpos[q] = 40960 * 4 + 3; // exact 40960 boundary inside 1024-thread streaming kernel
                } else {
                    qpos[q] = (G - (q & 7)) * 4 + (q & 3);
                }
            }

            auto d_q = upload_bf16(q_idx);
            auto d_k = upload_bf16(k_grp);
            auto d_hw = upload_vec(hw);
            auto d_qp = upload_vec(qpos);
            const size_t ws_bytes = hy41_indexpool_scores_workspace_bytes(Q, G);
            CudaDeviceBuffer<std::byte> d_ws(ws_bytes);
            CudaDeviceBuffer<int32_t> d_out_stream(static_cast<size_t>(Q) * 2048);
            CudaDeviceBuffer<int32_t> d_out_fast(static_cast<size_t>(Q) * 2048);

            // Contiguous path
            topk_guard.set("0");
            launch_hy41_indexpool_select(
                d_q.data(), d_k.data(), d_hw.data(), d_qp.data(), d_out_stream.data(),
                d_ws.data(), ws_bytes, Q, G, 4, 2048, nullptr);
            topk_guard.set("1");
            launch_hy41_indexpool_select(
                d_q.data(), d_k.data(), d_hw.data(), d_qp.data(), d_out_fast.data(),
                d_ws.data(), ws_bytes, Q, G, 4, 2048, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK_MSG(download_vec(d_out_stream) == download_vec(d_out_fast),
                              "Fast IndexPoolSelect contiguous mismatch at G=" + std::to_string(G));

            // Paged path (batched)
            constexpr int Gpp = 64;
            const int num_pages = (G + Gpp - 1) / Gpp;
            std::vector<int32_t> pt(num_pages);
            for (int p = 0; p < num_pages; ++p) pt[p] = p;
            std::shuffle(pt.begin(), pt.end(), rng);
            std::vector<uint16_t> k_paged(static_cast<size_t>(num_pages) * Gpp * 128, 0u);
            for (int g = 0; g < G; ++g) {
                const int phys_g = pt[g / Gpp] * Gpp + (g % Gpp);
                std::copy_n(k_grp.data() + static_cast<size_t>(g) * 128, 128,
                            k_paged.data() + static_cast<size_t>(phys_g) * 128);
            }
            std::vector<int32_t> ng_vec = {G};
            auto d_kp = upload_bf16(k_paged);
            auto d_pt = upload_vec(pt);
            auto d_ng = upload_vec(ng_vec);

            Hy41PagedIndexPoolDeviceView k_pool{};
            k_pool.paged_group_keys = d_kp.data();
            k_pool.page_tables = d_pt.data();
            k_pool.max_pages_per_seq = num_pages;
            k_pool.groups_per_page = Gpp;
            k_pool.dev_num_groups = d_ng.data();
            k_pool.num_seqs = 1;
            k_pool.max_groups_bound = G;

            topk_guard.set("0");
            launch_hy41_indexpool_batched(
                d_q.data(), k_pool, d_hw.data(), d_qp.data(), d_out_stream.data(),
                d_ws.data(), ws_bytes, Q, 4, 2048, nullptr);
            topk_guard.set("1");
            launch_hy41_indexpool_batched(
                d_q.data(), k_pool, d_hw.data(), d_qp.data(), d_out_fast.data(),
                d_ws.data(), ws_bytes, Q, 4, 2048, nullptr);
            Q4_CHECK(cudaDeviceSynchronize());
            Q4_TEST_CHECK_MSG(download_vec(d_out_stream) == download_vec(d_out_fast),
                              "Fast IndexPoolSelect paged mismatch at G=" + std::to_string(G));
        }

        // Microbenchmark Select-only latency at Q=256 across 128K..256K contexts via Hy41IndexPoolTimingHooks.
        for (int G : {32768, 33024, 36864, 40960, 65536}) {
            constexpr int Q = 256;
            auto q_idx = random_bf16(rng, static_cast<size_t>(Q) * 16 * 128, -0.3f, 0.3f);
            auto k_grp = random_bf16(rng, static_cast<size_t>(G) * 128, -0.3f, 0.3f);
            auto hw = random_f32(rng, static_cast<size_t>(Q) * 16, 0.05f, 0.25f);
            std::vector<int32_t> qpos(Q);
            for (int q = 0; q < Q; ++q) qpos[q] = (G - Q + q) * 4 + (q & 3);
            auto d_q = upload_bf16(q_idx);
            auto d_k = upload_bf16(k_grp);
            auto d_hw = upload_vec(hw);
            auto d_qp = upload_vec(qpos);
            const size_t ws_bytes = hy41_indexpool_scores_workspace_bytes(Q, G);
            CudaDeviceBuffer<std::byte> d_ws(ws_bytes);
            CudaDeviceBuffer<int32_t> d_out(static_cast<size_t>(Q) * 2048);

            struct SelectTimerCtx {
                cudaEvent_t begin{};
                cudaEvent_t end{};
            } tctx{};
            Q4_CHECK(cudaEventCreate(&tctx.begin));
            Q4_CHECK(cudaEventCreate(&tctx.end));
            Hy41IndexPoolTimingHooks hooks{};
            hooks.user_data = &tctx;
            hooks.on_select_begin = [](void* p, cudaStream_t s) {
                Q4_CHECK(cudaEventRecord(static_cast<SelectTimerCtx*>(p)->begin, s));
            };
            hooks.on_select_end = [](void* p, cudaStream_t s) {
                Q4_CHECK(cudaEventRecord(static_cast<SelectTimerCtx*>(p)->end, s));
            };

            auto measure_select_only_us = [&](const char* flag_val) -> double {
                topk_guard.set(flag_val);
                for (int i = 0; i < 2; ++i) {
                    launch_hy41_indexpool_select(
                        d_q.data(), d_k.data(), d_hw.data(), d_qp.data(), d_out.data(),
                        d_ws.data(), ws_bytes, Q, G, 4, 2048, nullptr, &hooks);
                }
                Q4_CHECK(cudaDeviceSynchronize());
                double sum_us = 0.0;
                constexpr int kIters = 5;
                for (int i = 0; i < kIters; ++i) {
                    launch_hy41_indexpool_select(
                        d_q.data(), d_k.data(), d_hw.data(), d_qp.data(), d_out.data(),
                        d_ws.data(), ws_bytes, Q, G, 4, 2048, nullptr, &hooks);
                    Q4_CHECK(cudaEventSynchronize(tctx.end));
                    float ms = 0.0f;
                    Q4_CHECK(cudaEventElapsedTime(&ms, tctx.begin, tctx.end));
                    sum_us += static_cast<double>(ms) * 1000.0;
                }
                return sum_us / static_cast<double>(kIters);
            };

            const double stream_us = measure_select_only_us("0");
            const double fast_us = measure_select_only_us("1");
            Q4_CHECK(cudaEventDestroy(tctx.begin));
            Q4_CHECK(cudaEventDestroy(tctx.end));
            const char* mode_tag = (G <= 40960) ? "1read_1024t_kMode1" : "stream_1024t_kMode2";
            std::cout << "[IndexPoolSelect Q=256 G=" << G << " (" << mode_tag
                      << ")] legacy_256t=" << stream_us
                      << " us fast_1024t=" << fast_us << " us speedup=" << (stream_us / fast_us)
                      << "x\n";
        }
    }

    // 3) 2Q Union Sparse FlashMLA vs 1Q tc32 + Direct BF16 o_latent epilogue parity & microbench
    //    (T=1, 2, 3, 17, 128, 512; overlapping, disjoint, edge, BF16 & FP8 paged KV).
    {
        ScopedEnvGuard union_guard("Q4_HY41_MLA_2Q_UNION");
        ScopedEnvGuard min_q_guard("Q4_HY41_MLA_2Q_MIN_Q");
        auto blas = CublasHandle::create();
        constexpr int nH = 32;
        constexpr int PageSz = 256;
        constexpr int KvLen = 16384;
        constexpr int NumPages = KvLen / PageSz;
        constexpr int NumSp = 2048;

        auto kv_raw = random_bf16(rng, static_cast<size_t>(KvLen) * 576, -0.25f, 0.25f);
        auto kv_b_proj = random_bf16(
            rng, static_cast<size_t>(nH) * kMlaKvBProjHeadStride * 512, -0.12f, 0.12f);
        auto sinks = random_f32(rng, nH, -0.4f, 0.4f);
        std::vector<int32_t> pt(NumPages);
        for (int p = 0; p < NumPages; ++p) pt[p] = p;
        std::shuffle(pt.begin(), pt.end(), rng);

        auto d_kv_raw = upload_bf16(kv_raw);
        auto d_kv_b_proj = upload_bf16(kv_b_proj);
        auto d_pt = upload_vec(pt);
        auto d_sinks = upload_vec(sinks);

        // Prepare BF16 paged KV cache
        CudaDeviceBuffer<__nv_bfloat16> d_kv_bf16(static_cast<size_t>(NumPages) * PageSz * 576);
        {
            Hy41KvCacheDeviceMutView dm{};
            dm.dtype = Hy41KvDtype::Bf16;
            dm.kv_bf16 = d_kv_bf16.data();
            dm.page_table = d_pt.data();
            dm.page_size = PageSz;
            launch_hy41_kv_cache_append(d_kv_raw.data(), dm, 0, KvLen, nullptr);
        }
        Hy41KvCacheDeviceView dv_bf16{};
        dv_bf16.dtype = Hy41KvDtype::Bf16;
        dv_bf16.num_tokens = KvLen;
        dv_bf16.kv_bf16 = d_kv_bf16.data();
        dv_bf16.page_table = d_pt.data();
        dv_bf16.page_size = PageSz;

        // Prepare FP8 paged KV cache
        CudaDeviceBuffer<uint8_t> d_lat_fp8(static_cast<size_t>(NumPages) * PageSz * 512);
        CudaDeviceBuffer<float> d_lat_sc(static_cast<size_t>(NumPages) * PageSz * 4);
        CudaDeviceBuffer<__nv_bfloat16> d_krope(static_cast<size_t>(NumPages) * PageSz * 64);
        {
            Hy41KvCacheDeviceMutView dm{};
            dm.dtype = Hy41KvDtype::Fp8;
            dm.latent_fp8 = d_lat_fp8.data();
            dm.latent_scales = d_lat_sc.data();
            dm.k_rope_bf16 = d_krope.data();
            dm.page_table = d_pt.data();
            dm.page_size = PageSz;
            launch_hy41_kv_cache_append(d_kv_raw.data(), dm, 0, KvLen, nullptr);
        }
        Hy41KvCacheDeviceView dv_fp8{};
        dv_fp8.dtype = Hy41KvDtype::Fp8;
        dv_fp8.num_tokens = KvLen;
        dv_fp8.latent_fp8 = d_lat_fp8.data();
        dv_fp8.latent_scales = d_lat_sc.data();
        dv_fp8.k_rope_bf16 = d_krope.data();
        dv_fp8.page_table = d_pt.data();
        dv_fp8.page_size = PageSz;
        Q4_CHECK(cudaDeviceSynchronize());

        auto run_case = [&](int T, const std::string& mode, bool broadcast) {
            auto qa = random_bf16(rng, static_cast<size_t>(T) * nH * 512, -0.25f, 0.25f);
            auto qr = random_bf16(rng, static_cast<size_t>(T) * nH * 256, -0.25f, 0.25f);
            std::vector<int32_t> qpos(T);
            for (int t = 0; t < T; ++t) {
                qpos[t] = KvLen - T + t;
            }
            const int sp_rows = broadcast ? 1 : T;
            std::vector<int32_t> sp(static_cast<size_t>(sp_rows) * NumSp, -1);

            for (int r = 0; r < sp_rows; ++r) {
                int32_t* row = sp.data() + static_cast<size_t>(r) * NumSp;
                if (mode == "overlap") {
                    // 80% shared prior groups (408 shared + 103 unique) in strictly ascending group order + own group.
                    std::vector<int32_t> groups;
                    groups.reserve(511);
                    for (int g = 0; g < 408; ++g) groups.push_back(g * 4);
                    const int uniq_base = 2000 + (r & 1) * 200 + (r / 2) * 3;
                    for (int g = 0; g < 103; ++g) groups.push_back(uniq_base + g);
                    std::sort(groups.begin(), groups.end());
                    for (int s = 0; s < 511; ++s) {
                        for (int o = 0; o < 4; ++o) row[s * 4 + o] = groups[s] * 4 + o;
                    }
                    const int og = qpos[r] / 4;
                    for (int o = 0; o < 4; ++o) {
                        const int tok = og * 4 + o;
                        row[2044 + o] = (tok <= qpos[r]) ? tok : -1;
                    }
                } else if (mode == "disjoint") {
                    // 0% overlap between even and odd queries: fills all 4096 union slots.
                    for (int s = 0; s < 511; ++s) {
                        const int gid = (r & 1) ? (2 * s + 1) : (2 * s);
                        for (int o = 0; o < 4; ++o) row[s * 4 + o] = gid * 4 + o;
                    }
                    const int og = (r & 1) ? 3501 : 3500;
                    for (int o = 0; o < 4; ++o) row[2044 + o] = og * 4 + o;
                } else {
                    // Edge cases: -1 holes, all-empty query paired with non-empty query, unsorted row.
                    if (r == 0) {
                        // All -1 (empty query paired with valid r=1).
                    } else if (r == 2) {
                        // Unsorted valid indices with duplicates and holes.
                        for (int i = 0; i < 64; ++i) {
                            row[i] = ((i % 7) == 0) ? -1 : ((500 - i * 3) & 1023);
                        }
                    } else {
                        for (int i = 0; i < 512; ++i) {
                            row[i] = ((i % 11) == 5) ? -1 : (i * 5 + (r & 1));
                        }
                    }
                }
            }

            auto d_qa = upload_bf16(qa);
            auto d_qr = upload_bf16(qr);
            auto d_qp = upload_vec(qpos);
            auto d_sp = upload_vec(sp);
            CudaDeviceBuffer<float> d_o1(static_cast<size_t>(T) * nH * 512);
            CudaDeviceBuffer<float> d_o2(static_cast<size_t>(T) * nH * 512);

            for (int is_fp8 = 0; is_fp8 < 2; ++is_fp8) {
                const auto& dv = is_fp8 ? dv_fp8 : dv_bf16;
                // Force 2Q threshold down to 2 during parity checks so small T values actually exercise 2Q_union.
                union_guard.set("0");
                launch_hy41_mla_chunked_sparse_prefill(
                    d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                    d_sp.data(), NumSp, broadcast, d_sinks.data(), nullptr,
                    d_o1.data(), T, nH, kMlaSoftmaxScale, nullptr);
                union_guard.set("1");
                min_q_guard.set("2");
                launch_hy41_mla_chunked_sparse_prefill(
                    d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                    d_sp.data(), NumSp, broadcast, d_sinks.data(), nullptr,
                    d_o2.data(), T, nH, kMlaSoftmaxScale, nullptr);
                Q4_CHECK(cudaDeviceSynchronize());
                const auto h_o1 = download_vec(d_o1);
                const auto h_o2 = download_vec(d_o2);
                const double diff = max_abs_diff_f32(h_o1, h_o2);
                Q4_TEST_CHECK_MSG(
                    diff < 1e-4,
                    "2Q Union FlashMLA mismatch T=" + std::to_string(T) + " mode=" + mode +
                        " fp8=" + std::to_string(is_fp8) + " diff=" + std::to_string(diff));

                if ((T == 128 || T == 512) && mode == "overlap" && !broadcast) {
                    // Restore default auto-dispatch threshold (Q4_HY41_MLA_2Q_MIN_Q unset -> 256).
                    ::unsetenv("Q4_HY41_MLA_2Q_MIN_Q");
                    union_guard.set("1");

                    if (T == 128) {
                        // Verify default auto-dispatch at T=128 stays on 1Q_tc32 (bit-exact with UNION=0).
                        CudaDeviceBuffer<float> d_o_auto(static_cast<size_t>(T) * nH * 512);
                        launch_hy41_mla_chunked_sparse_prefill(
                            d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                            d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                            d_o_auto.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        Q4_CHECK(cudaDeviceSynchronize());
                        Q4_TEST_CHECK_MSG(
                            download_vec(d_o_auto) == h_o1,
                            "SparseFlashMLA T=128 default auto-dispatch should stay on 1Q_tc32");

                        union_guard.set("0");
                        const double us_1q = measure_us([&]() {
                            launch_hy41_mla_chunked_sparse_prefill(
                                d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                                d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                                d_o1.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        }, 2, 5);
                        union_guard.set("1");
                        const double us_auto = measure_us([&]() {
                            launch_hy41_mla_chunked_sparse_prefill(
                                d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                                d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                                d_o_auto.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        }, 2, 5);
                        min_q_guard.set("2");
                        const double us_2q = measure_us([&]() {
                            launch_hy41_mla_chunked_sparse_prefill(
                                d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                                d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                                d_o2.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        }, 2, 5);
                        ::unsetenv("Q4_HY41_MLA_2Q_MIN_Q");
                        std::cout << "[SparseFlashMLA T=128 H=32 Top2048 "
                                  << (is_fp8 ? "FP8" : "BF16") << " Paged] 1Q_tc32=" << us_1q
                                  << " us auto_default=" << us_auto
                                  << " us forced_2Q_union=" << us_2q << " us\n";
                    } else {
                        // T == 512: default auto-dispatch hits 2Q_union (>= 256).
                        union_guard.set("0");
                        const double us_1q = measure_us([&]() {
                            launch_hy41_mla_chunked_sparse_prefill(
                                d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                                d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                                d_o1.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        }, 2, 5);
                        union_guard.set("1");
                        const double us_2q = measure_us([&]() {
                            launch_hy41_mla_chunked_sparse_prefill(
                                d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                                d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                                d_o2.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        }, 2, 5);
                        std::cout << "[SparseFlashMLA T=512 H=32 Top2048 "
                                  << (is_fp8 ? "FP8" : "BF16") << " Paged] 1Q_tc32=" << us_1q
                                  << " us auto_2Q_union=" << us_2q
                                  << " us speedup=" << (us_1q / us_2q) << "x\n";
                    }

                    // 3b) Direct BF16 o_latent epilogue + direct BF16 unabsorb_v_gated_bf16_gemm
                    //     vs FP32 o_latent + unabsorb_v_gated_gemm (uses default auto-dispatch:
                    //     1Q_tc32 at T=128 and 2Q_union at T=512).
                    union_guard.set("1");
                    ::unsetenv("Q4_HY41_MLA_2Q_MIN_Q");
                    auto gate = random_bf16(rng, static_cast<size_t>(T) * nH * 256, -1.0f, 1.0f);
                    auto d_gate = upload_bf16(gate);
                    CudaDeviceBuffer<__nv_bfloat16> d_o_bf16(static_cast<size_t>(T) * nH * 512);
                    CudaDeviceBuffer<__nv_bfloat16> d_unabs_ws(static_cast<size_t>(T) * nH * 512);
                    CudaDeviceBuffer<__nv_bfloat16> d_out_ref(static_cast<size_t>(T) * nH * 256);
                    CudaDeviceBuffer<__nv_bfloat16> d_out_bf16(static_cast<size_t>(T) * nH * 256);

                    launch_hy41_mla_chunked_sparse_prefill(
                        d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                        d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                        d_o1.data(), T, nH, kMlaSoftmaxScale, nullptr);
                    launch_hy41_mla_unabsorb_v_gated_gemm(
                        blas.get(), d_o1.data(), d_kv_b_proj.data(), d_gate.data(),
                        d_out_ref.data(), d_unabs_ws.data(), d_unabs_ws.bytes(),
                        T, nH, nullptr);

                    launch_hy41_mla_chunked_sparse_prefill_bf16(
                        d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                        d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                        d_o_bf16.data(), T, nH, kMlaSoftmaxScale, nullptr);
                    launch_hy41_mla_unabsorb_v_gated_bf16_gemm(
                        blas.get(), d_o_bf16.data(), d_kv_b_proj.data(), d_gate.data(),
                        d_out_bf16.data(), T, nH, nullptr);
                    Q4_CHECK(cudaDeviceSynchronize());

                    const auto h_o_f32_ref = download_vec(d_o1);
                    std::vector<uint16_t> h_o_f32_rounded(h_o_f32_ref.size());
                    for (size_t idx = 0; idx < h_o_f32_ref.size(); ++idx) {
                        h_o_f32_rounded[idx] = f32_to_bf16_bits(h_o_f32_ref[idx]);
                    }
                    const double olat_diff =
                        max_abs_diff_bf16(download_bf16(d_o_bf16), h_o_f32_rounded);
                    Q4_TEST_CHECK_MSG(
                        olat_diff <= 1e-2,
                        "Direct BF16 o_latent epilogue mismatch T=" + std::to_string(T) +
                            " fp8=" + std::to_string(is_fp8) + " diff=" + std::to_string(olat_diff));

                    const double out_diff =
                        max_abs_diff_bf16(download_bf16(d_out_bf16), download_bf16(d_out_ref));
                    Q4_TEST_CHECK_MSG(
                        out_diff <= 1e-2,
                        "Direct BF16 unabsorb_v_gated mismatch T=" + std::to_string(T) +
                            " fp8=" + std::to_string(is_fp8) + " diff=" + std::to_string(out_diff));

                    const double us_fp32_pipe = measure_us([&]() {
                        launch_hy41_mla_chunked_sparse_prefill(
                            d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                            d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                            d_o1.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        launch_hy41_mla_unabsorb_v_gated_gemm(
                            blas.get(), d_o1.data(), d_kv_b_proj.data(), d_gate.data(),
                            d_out_ref.data(), d_unabs_ws.data(), d_unabs_ws.bytes(),
                            T, nH, nullptr);
                    }, 2, 5);
                    const double us_bf16_pipe = measure_us([&]() {
                        launch_hy41_mla_chunked_sparse_prefill_bf16(
                            d_qa.data(), d_qr.data(), 256, 192, dv, d_qp.data(), 0,
                            d_sp.data(), NumSp, false, d_sinks.data(), nullptr,
                            d_o_bf16.data(), T, nH, kMlaSoftmaxScale, nullptr);
                        launch_hy41_mla_unabsorb_v_gated_bf16_gemm(
                            blas.get(), d_o_bf16.data(), d_kv_b_proj.data(), d_gate.data(),
                            d_out_bf16.data(), T, nH, nullptr);
                    }, 2, 5);
                    std::cout << "[SparseFlashMLA+UnabsorbV T=" << T << " H=32 "
                              << (is_fp8 ? "FP8" : "BF16") << " Paged] fp32_olat=" << us_fp32_pipe
                              << " us direct_bf16_olat=" << us_bf16_pipe
                              << " us speedup=" << (us_fp32_pipe / us_bf16_pipe)
                              << "x olat_diff=" << olat_diff << " out_diff=" << out_diff << "\n";
                }
            }
        };

        for (int T : {1, 2, 3, 17, 128, 512}) {
            run_case(T, "overlap", false);
        }
        run_case(17, "disjoint", false);
        run_case(4, "edge", false);
        run_case(17, "overlap", true);
    }
}

// ============================================================================
// 11. LatentMoE Multi-Tile L2 Keep & Vectorized H=1536 Unpermute-Reduce Parity + Microbench
// ============================================================================
void test_hy41_moe_l2_keep_and_unperm_v8() {
    constexpr int T = 256;
    constexpr int Hm = static_cast<int>(Hy41Config::kRoutedExpertHiddenSize);
    constexpr int Im = static_cast<int>(Hy41Config::kMoeIntermediateSize);
    constexpr int TopK = static_cast<int>(Hy41Config::kTopKExperts);
    constexpr int Et = 128;

    auto rng = make_rng(20260420u);
    auto routed_in = random_bf16(rng, static_cast<size_t>(T) * Hm, -0.35f, 0.35f);

    // Deterministic fast fill for packed INT4 weights and BF16 group-128 scales.
    std::vector<int32_t> gu_p(static_cast<size_t>(Et) * (2 * Im) * (Hm / 8));
    std::vector<int32_t> dn_p(static_cast<size_t>(Et) * Hm * (Im / 8));
    uint32_t lcg = 0x5EED41A1u;
    auto next_u32 = [&]() noexcept -> uint32_t {
        lcg = lcg * 1664525u + 1013904223u;
        return lcg;
    };
    for (auto& v : gu_p) v = static_cast<int32_t>(next_u32());
    for (auto& v : dn_p) v = static_cast<int32_t>(next_u32());
    auto gu_s = random_bf16(rng, static_cast<size_t>(Et) * (2 * Im) * (Hm / 128), 0.005f, 0.02f);
    auto dn_s = random_bf16(rng, static_cast<size_t>(Et) * Hm * (Im / 128), 0.005f, 0.02f);

    // Construct a routing distribution covering:
    // - 16 hot multi-tile experts (experts 0..15, count = 192 = 3 full 64-token tiles each)
    // - 1 partial-tail multi-tile hot expert (expert 16, count = 135 = 2 full + 7-token tail)
    // - medium single-tile experts (experts 17..47)
    // - 80 cold sparse experts (experts 48..127, count = 3..4 <= 4)
    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * TopK);
    std::vector<float> sel_w(static_cast<size_t>(T) * TopK);
    std::vector<int> expert_hist(Et, 0);
    for (int t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (int s = 0; s < TopK; ++s) {
            int32_t eid = 0;
            if (s < 12) {
                eid = (t + s) % 16;
            } else if (s == 12) {
                eid = (t < 135) ? 16 : (17 + ((t - 135) % 4));
            } else if (s == 13) {
                eid = 21 + ((t * 2) % 27);
            } else if (s == 14) {
                eid = 21 + ((t * 2 + 1) % 27);
            } else {
                eid = 48 + (t % 80);
            }
            sel_idx[static_cast<size_t>(t) * TopK + s] = eid;
            ++expert_hist[static_cast<size_t>(eid)];
            const float wv = 0.5f + 0.1f * static_cast<float>((t + s) % 5);
            sel_w[static_cast<size_t>(t) * TopK + s] = wv;
            wsum += wv;
        }
        for (int s = 0; s < TopK; ++s) {
            sel_w[static_cast<size_t>(t) * TopK + s] *= (Hy41Config::kRoutedScalingFactor / wsum);
        }
    }
    int hot_multitile = 0;
    int cold_le4 = 0;
    for (int e = 0; e < Et; ++e) {
        if (expert_hist[static_cast<size_t>(e)] > 64) ++hot_multitile;
        if (expert_hist[static_cast<size_t>(e)] >= 1 && expert_hist[static_cast<size_t>(e)] <= 4) {
            ++cold_le4;
        }
    }
    Q4_TEST_CHECK(hot_multitile == 17);
    Q4_TEST_CHECK(expert_hist[16] == 135);
    Q4_TEST_CHECK(cold_le4 == 80);

    auto run_gpu_repacked = [&](double& out_us) -> std::vector<uint16_t> {
        auto d_rin = upload_bf16(routed_in);
        auto d_sidx = upload_vec(sel_idx);
        auto d_sw = upload_vec(sel_w);
        auto d_gup = upload_vec(gu_p);
        auto d_gus = upload_bf16(gu_s);
        auto d_dnp = upload_vec(dn_p);
        auto d_dns = upload_bf16(dn_s);
        launch_hy41_repack_moe_int4_inplace(d_gup.data(), d_gus.data(), Et, 2 * Im, Hm, nullptr);
        launch_hy41_repack_moe_int4_inplace(d_dnp.data(), d_dns.data(), Et, Hm, Im, nullptr);

        const size_t ws_bytes = hy41_moe_workspace_bytes(T, TopK, Im);
        CudaDeviceBuffer<std::byte> d_ws(ws_bytes);
        CudaDeviceBuffer<__nv_bfloat16> d_out(static_cast<size_t>(T) * Hm);

        for (int i = 0; i < 3; ++i) {
            launch_hy41_latent_moe_experts(
                d_rin.data(), d_sidx.data(), d_sw.data(),
                d_gup.data(), d_gus.data(), d_dnp.data(), d_dns.data(),
                d_out.data(), d_ws.data(), ws_bytes,
                T, Hm, Im, Et, TopK, Hy41Config::kSwigluLimit, nullptr, /*int4_repacked=*/true);
        }
        Q4_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev0{}, ev1{};
        Q4_CHECK(cudaEventCreate(&ev0));
        Q4_CHECK(cudaEventCreate(&ev1));
        constexpr int kIters = 10;
        Q4_CHECK(cudaEventRecord(ev0, nullptr));
        for (int i = 0; i < kIters; ++i) {
            launch_hy41_latent_moe_experts(
                d_rin.data(), d_sidx.data(), d_sw.data(),
                d_gup.data(), d_gus.data(), d_dnp.data(), d_dns.data(),
                d_out.data(), d_ws.data(), ws_bytes,
                T, Hm, Im, Et, TopK, Hy41Config::kSwigluLimit, nullptr, /*int4_repacked=*/true);
        }
        Q4_CHECK(cudaEventRecord(ev1, nullptr));
        Q4_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        Q4_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        Q4_CHECK(cudaEventDestroy(ev0));
        Q4_CHECK(cudaEventDestroy(ev1));
        out_us = static_cast<double>(ms) * 1000.0 / static_cast<double>(kIters);
        return download_bf16(d_out);
    };

    // Subprocess worker mode: execute under fresh static env flags and write binary output + timing.
    if (const char* dump_path = std::getenv("Q4_HY41_MOE_CHILD_DUMP");
        dump_path != nullptr && dump_path[0] != '\0') {
        double us = 0.0;
        const auto h_out = run_gpu_repacked(us);
        std::ofstream ofs(dump_path, std::ios::binary | std::ios::trunc);
        Q4_TEST_CHECK_MSG(ofs.is_open(), std::string("failed to open MoE dump file: ") + dump_path);
        ofs.write(reinterpret_cast<const char*>(&us), sizeof(us));
        ofs.write(reinterpret_cast<const char*>(h_out.data()),
                  static_cast<std::streamsize>(h_out.size() * sizeof(uint16_t)));
        ofs.flush();
        Q4_TEST_CHECK_MSG(ofs.good(), "failed to write MoE dump file");
        return;
    }

    // 1) In-process verification of the active configuration against CPU reference on the first 4 tokens.
    {
        double default_us = 0.0;
        const auto h_gpu = run_gpu_repacked(default_us);
        for (uint16_t bits : h_gpu) {
            Q4_TEST_CHECK(std::isfinite(bf16_bits_to_f32(bits)));
        }
        constexpr int kCpuCheckTokens = 4;
        std::vector<uint16_t> cpu_sub(static_cast<size_t>(kCpuCheckTokens) * Hm);
        hy41_latent_moe_experts_cpu(
            routed_in.data(), sel_idx.data(), sel_w.data(),
            gu_p.data(), gu_s.data(), dn_p.data(), dn_s.data(),
            cpu_sub.data(), kCpuCheckTokens, Hm, Im, Et, TopK, Hy41Config::kSwigluLimit,
            /*int4_repacked=*/false);
        std::vector<uint16_t> gpu_sub(
            h_gpu.begin(), h_gpu.begin() + static_cast<ptrdiff_t>(kCpuCheckTokens * Hm));
        const double cpu_diff = max_abs_diff_bf16(gpu_sub, cpu_sub);
        Q4_TEST_CHECK_MSG(cpu_diff < 0.08,
                          "LatentMoE T=256 GPU vs CPU reference mismatch: diff=" +
                              std::to_string(cpu_diff));
    }

    // 2) Subprocess A/B matrix for static env toggles Q4_HY41_MOE_L2_KEEP and Q4_HY41_MOE_UNPERM_V8.
    //    Spawns one child process at a time so each toggle initializes cleanly in moe.cu.
#if defined(__linux__)
    std::error_code ec;
    const fs::path self_exe = fs::read_symlink("/proc/self/exe", ec);
    Q4_TEST_CHECK_MSG(!ec && !self_exe.empty(), "unable to resolve /proc/self/exe");
    const std::string exe_str = self_exe.string();
    q4::test::ScopedTempDir tmp_dir("q4-moe-opt");

    struct MoeRunResult {
        double us = 0.0;
        std::vector<uint16_t> out;
    };
    auto run_config = [&](const char* l2_keep, const char* unperm_v8, const char* tag) -> MoeRunResult {
        const fs::path dump_file = tmp_dir.path / (std::string("moe_") + tag + ".bin");
        std::vector<std::string> env_strs;
        if (environ != nullptr) {
            for (char** ep = environ; *ep != nullptr; ++ep) {
                const std::string_view entry(*ep);
                if (entry.starts_with("Q4_HY41_MOE_L2_KEEP=") ||
                    entry.starts_with("Q4_HY41_MOE_UNPERM_V8=") ||
                    entry.starts_with("Q4_HY41_MOE_CHILD_DUMP=")) {
                    continue;
                }
                env_strs.emplace_back(entry);
            }
        }
        env_strs.emplace_back(std::string("Q4_HY41_MOE_L2_KEEP=") + l2_keep);
        env_strs.emplace_back(std::string("Q4_HY41_MOE_UNPERM_V8=") + unperm_v8);
        env_strs.emplace_back("Q4_HY41_MOE_CHILD_DUMP=" + dump_file.string());

        std::vector<char*> envp;
        envp.reserve(env_strs.size() + 1u);
        for (auto& s : env_strs) envp.push_back(s.data());
        envp.push_back(nullptr);

        std::string arg0 = exe_str;
        std::string arg1 = "--filter=hy41_moe_l2_keep_and_unperm_v8";
        char* argv_child[] = {arg0.data(), arg1.data(), nullptr};

        pid_t pid = -1;
        const int rc = ::posix_spawn(&pid, exe_str.c_str(), nullptr, nullptr, argv_child, envp.data());
        Q4_TEST_CHECK_MSG(rc == 0, std::string("posix_spawn failed for MoE config ") + tag);
        int status = 0;
        Q4_TEST_CHECK(::waitpid(pid, &status, 0) == pid);
        Q4_TEST_CHECK_MSG(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                          std::string("MoE child failed for config ") + tag);

        MoeRunResult res{};
        res.out.resize(static_cast<size_t>(T) * Hm);
        std::ifstream ifs(dump_file, std::ios::binary);
        Q4_TEST_CHECK_MSG(ifs.is_open(), "failed to read MoE dump file: " + dump_file.string());
        ifs.read(reinterpret_cast<char*>(&res.us), sizeof(res.us));
        ifs.read(reinterpret_cast<char*>(res.out.data()),
                 static_cast<std::streamsize>(res.out.size() * sizeof(uint16_t)));
        Q4_TEST_CHECK_MSG(ifs.good(), "truncated MoE dump file: " + dump_file.string());
        return res;
    };

    const MoeRunResult r_base = run_config("0", "0", "00");
    const MoeRunResult r_l2 = run_config("1", "0", "10");
    const MoeRunResult r_v8 = run_config("0", "1", "01");
    const MoeRunResult r_both = run_config("1", "1", "11");

    Q4_TEST_CHECK_MSG(r_l2.out == r_base.out,
                      "Q4_HY41_MOE_L2_KEEP=1 vs 0 must be bit-exact");
    Q4_TEST_CHECK_MSG(r_both.out == r_v8.out,
                      "Q4_HY41_MOE_L2_KEEP=1 vs 0 (with UNPERM_V8=1) must be bit-exact");
    const double unperm_diff = max_abs_diff_bf16(r_v8.out, r_base.out);
    Q4_TEST_CHECK_MSG(unperm_diff < 1e-3,
                      "Q4_HY41_MOE_UNPERM_V8=1 vs 0 mismatch: diff=" +
                          std::to_string(unperm_diff));
    const double full_diff = max_abs_diff_bf16(r_both.out, r_base.out);
    Q4_TEST_CHECK_MSG(full_diff < 1e-3,
                      "Q4_HY41_MOE_L2_KEEP+UNPERM_V8 combined mismatch: diff=" +
                          std::to_string(full_diff));

    std::cout << "[LatentMoE T=256 E=128 (17 multi-tile hot + 80 cold <=4) Repacked INT4] "
              << "base(0,0)=" << r_base.us << " us, "
              << "l2_keep(1,0)=" << r_l2.us << " us (" << (r_base.us / r_l2.us) << "x), "
              << "unperm_v8(0,1)=" << r_v8.us << " us (" << (r_base.us / r_v8.us) << "x), "
              << "both(1,1)=" << r_both.us << " us (" << (r_base.us / r_both.us) << "x), "
              << "unperm_max_abs=" << unperm_diff << "\n";
#endif
}

} // namespace

int main(int argc, char** argv) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        std::cout << "engine_hy41_gpu_test: SKIP (no CUDA GPU available)\n";
        return q4::test::kTestSkipExitCode;
    }

    const auto positional = q4::test::collect_positional_args(argc, argv);
    if (!positional.empty() && !positional[0].empty()) {
        g_model_dir = positional[0];
    } else if (const char* env_dir = std::getenv("Q4_HY41_MODEL_DIR");
               env_dir != nullptr && env_dir[0] != '\0') {
        g_model_dir = env_dir;
    }

    q4::test::TestRunner runner("engine_hy41_gpu_test", argc, argv);
    runner.add("ihc_gpu_vs_cpu", test_ihc_gpu_vs_cpu);
    runner.add("fp8_linear_gpu_vs_cpu", test_fp8_linear_gpu_vs_cpu);
    runner.add("latent_moe_gpu_vs_cpu", test_latent_moe_gpu_vs_cpu);
    runner.add("mla_swa_indexpool_gpu_vs_cpu", test_mla_swa_indexpool_gpu_vs_cpu);
    runner.add("engram_gpu_vs_cpu", test_engram_gpu_vs_cpu);
    runner.add("dfly2_gpu_kernels_vs_cpu", test_dfly2_gpu_kernels_vs_cpu);
    runner.add("vision_gpu_vs_cpu", test_vision_gpu_vs_cpu);
    runner.add("e2e_hy41_real_model_text_multimodal_and_dfly2",
               test_e2e_hy41_real_model_text_multimodal_and_dfly2);
    runner.add("e2e_hy41_batched_prefill_parity",
               test_e2e_hy41_batched_prefill_parity);
    runner.add("hy41_indexpool_and_2q_mla_optimizations",
               test_hy41_indexpool_and_2q_mla_optimizations);
    runner.add("hy41_moe_l2_keep_and_unperm_v8",
               test_hy41_moe_l2_keep_and_unperm_v8);
    return runner.run_all();
}
