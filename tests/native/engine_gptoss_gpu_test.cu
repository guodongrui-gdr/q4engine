// GPU unit tests and optional live checkpoint smoke test for OpenAI gpt-oss
// (MXFP4 MoE + alternating SWA-128 / Global Paged BF16 GQA with learnable sinks).
// Compares each Layer-2 GPU kernel against its exact FP32 CPU reference:
//   1. launch_gqa_residual_add_rmsnorm (H=2880, bias / norm_out / unit_offset)
//   2. launch_gqa_qkv_prep (D=64, qkv_bias, YaRN rope_inv_freq & concentration,
//      Global Paged BF16 + Local SWA chunk buffers + launch_gqa_swa_ring_commit_tail)
//   3. launch_gqa_decode (D=64, GQA=8, attn_sinks, SWA-128 & Global Paged BF16
//      with split_k=1 and split_k>1, plus padded seq_len=0 slot)
//   4. launch_gqa_prefill (D=64, GQA=8, attn_sinks, ragged multi-seq Global Paged
//      BF16 and SWA ring + contiguous k_chunk/v_chunk)
//   5. launch_moe_router_topk (TopKThenSoftmax, SoftmaxThenTopK, SigmoidBiasTopK,
//      E=128, top_k=4, M=1/16/128)
//   6. launch_mxfp4_moe (M=1/4/16/64/128, Interleaved OaiClampedSwiGLU & SplitHalf
//      SiLU, with/without bias & fuse_residual_add, plus H=2880/I=2880 shape)
//   7. Optional live checkpoint smoke test when a valid model directory is passed.

#include "engine/models/gptoss/config.hpp"
#include "engine/models/gptoss/engine.hpp"
#include "engine/ops/moe_routing.hpp"
#include "engine/ops/mxfp4_moe.hpp"
#include "engine/ops/paged_gqa_attn.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace q4::engine;

int g_failures = 0;

void cuda_check(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::cerr << "[FAIL] CUDA error at line " << line << " (" << expr
                  << "): " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

void cublas_check(cublasStatus_t st, const char* expr, int line) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "[FAIL] cuBLAS error at line " << line << " (" << expr
                  << "): status=" << static_cast<int>(st) << "\n";
        std::exit(1);
    }
}

#define CUDA_OK(expr) cuda_check((expr), #expr, __LINE__)
#define CUBLAS_OK(expr) cublas_check((expr), #expr, __LINE__)

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n = 0) : count(n) {
        if (n > 0) {
            CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
        }
    }

    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    DevBuf(DevBuf&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }

    DevBuf& operator=(DevBuf&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    size_t bytes() const noexcept {
        return count * sizeof(T);
    }

    void zero(cudaStream_t s = nullptr) {
        if (count > 0) {
            CUDA_OK(cudaMemsetAsync(ptr, 0, count * sizeof(T), s));
        }
    }

    void fill_byte(int val, cudaStream_t s = nullptr) {
        if (count > 0) {
            CUDA_OK(cudaMemsetAsync(ptr, val, count * sizeof(T), s));
        }
    }

    void upload(const std::vector<T>& h, cudaStream_t s = nullptr) {
        if (h.size() != count) {
            std::cerr << "[FAIL] DevBuf::upload size mismatch (" << h.size()
                      << " != " << count << ")\n";
            std::exit(1);
        }
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice, s));
            // Synchronize so temporary host vectors passed by rvalue remain valid until copy completes.
            CUDA_OK(cudaStreamSynchronize(s));
        }
    }

    std::vector<T> download(cudaStream_t s = nullptr) const {
        std::vector<T> h(count);
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s));
            CUDA_OK(cudaStreamSynchronize(s));
        }
        return h;
    }

    __nv_bfloat16* bf16() const {
        return reinterpret_cast<__nv_bfloat16*>(ptr);
    }
};

struct ParityStats {
    float max_abs = 0.0f;
    double cosine = 0.0;
    size_t nan_count = 0;
};

ParityStats compute_stats(const std::vector<float>& got, const std::vector<float>& ref) {
    ParityStats st{};
    if (got.size() != ref.size() || got.empty()) {
        st.max_abs = std::numeric_limits<float>::infinity();
        return st;
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nan_count;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > st.max_abs) st.max_abs = d;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        na += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double denom = std::sqrt(na * nb);
    st.cosine = (denom > 0.0) ? (dot / denom) : (st.max_abs == 0.0f ? 1.0 : 0.0);
    return st;
}

std::vector<uint16_t> f32_to_bf16_vec(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = gqa_f32_to_bf16_bits(v[i]);
    }
    return out;
}

std::vector<float> bf16_to_f32_vec(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = gqa_bf16_bits_to_f32(v[i]);
    }
    return out;
}

std::vector<float> make_rand_bf16_f32(size_t n, std::mt19937& rng, float stddev = 0.5f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = gqa_bf16_round(dist(rng));
    }
    return out;
}

void check_parity_f32(const std::vector<float>& got,
                      const std::vector<float>& ref,
                      const std::string& tag,
                      float max_abs_tol,
                      double min_cos) {
    const ParityStats st = compute_stats(got, ref);
    const bool ok = (st.nan_count == 0) && (st.max_abs <= max_abs_tol) && (st.cosine >= min_cos);
    if (!ok) {
        std::cerr << "[FAIL] " << tag << " nan=" << st.nan_count
                  << " max_abs=" << st.max_abs << " (tol=" << max_abs_tol << ")"
                  << " cos=" << std::setprecision(7) << st.cosine << " (min=" << min_cos << ")\n";
        ++g_failures;
    }
}

void check_parity(const std::vector<uint16_t>& got_bf16,
                  const std::vector<float>& ref_f32,
                  const std::string& tag,
                  float max_abs_tol,
                  double min_cos) {
    check_parity_f32(bf16_to_f32_vec(got_bf16), ref_f32, tag, max_abs_tol, min_cos);
}

void apply_yarn_rope_head_cpu(float* head,
                              int head_dim,
                              int32_t position,
                              const float* inv_freq,
                              float concentration) {
    const int half = head_dim / 2;
    for (int d = 0; d < half; ++d) {
        const double angle = static_cast<double>(position) * static_cast<double>(inv_freq[d]);
        const float c = static_cast<float>(std::cos(angle)) * concentration;
        const float s = static_cast<float>(std::sin(angle)) * concentration;
        const float x0 = head[d];
        const float x1 = head[d + half];
        head[d] = x0 * c - x1 * s;
        head[d + half] = x1 * c + x0 * s;
    }
}

// ============================================================================
// 1. launch_gqa_residual_add_rmsnorm (H = 2880)
// ============================================================================
void test_residual_add_rmsnorm_gpu(cudaStream_t stream) {
    std::cout << "[1/6] launch_gqa_residual_add_rmsnorm (H=2880)...\n";
    std::mt19937 rng(1001u);
    constexpr int H = static_cast<int>(GptOssConfig::kHiddenSize);

    for (int M : {1, 7, 32}) {
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
        const auto hx0 = make_rand_bf16_f32(total, rng, 0.8f);
        const auto hy = make_rand_bf16_f32(total, rng, 1.2f);
        const auto hbias = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.4f);
        const auto hw = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.3f);

        DevBuf<uint16_t> d_x(total), d_y(total), d_bias(H), d_w(H), d_norm(total);
        d_y.upload(f32_to_bf16_vec(hy), stream);
        d_bias.upload(f32_to_bf16_vec(hbias), stream);
        d_w.upload(f32_to_bf16_vec(hw), stream);

        for (bool with_bias : {false, true}) {
            for (bool with_norm_out : {false, true}) {
                for (bool unit_offset : {false, true}) {
                    d_x.upload(f32_to_bf16_vec(hx0), stream);
                    d_norm.zero(stream);

                    std::vector<float> ref_x = hx0;
                    std::vector<float> ref_norm(total, 0.0f);
                    gqa_residual_add_rmsnorm_cpu(
                        ref_x.data(),
                        hy.data(),
                        with_bias ? hbias.data() : nullptr,
                        hw.data(),
                        with_norm_out ? ref_norm.data() : nullptr,
                        M,
                        H,
                        GptOssConfig::kRmsNormEps,
                        unit_offset,
                        /*round_residual_bf16=*/true);

                    GqaResidualRmsNormParams p{};
                    p.x_inout = d_x.bf16();
                    p.y_in = d_y.bf16();
                    p.y_bias = with_bias ? d_bias.bf16() : nullptr;
                    p.weight = d_w.bf16();
                    p.norm_out = with_norm_out ? d_norm.bf16() : nullptr;
                    p.num_tokens = M;
                    p.hidden_size = H;
                    p.eps = GptOssConfig::kRmsNormEps;
                    p.add_unit_offset = unit_offset;
                    launch_gqa_residual_add_rmsnorm(p, stream);

                    const std::string tag = "res_rmsnorm M=" + std::to_string(M) +
                                            " bias=" + std::to_string(with_bias) +
                                            " norm=" + std::to_string(with_norm_out) +
                                            " uo=" + std::to_string(unit_offset);
                    check_parity(d_x.download(stream), ref_x, tag + " x_inout", 2e-2f, 0.9999);
                    if (with_norm_out) {
                        check_parity(
                            d_norm.download(stream), ref_norm, tag + " norm_out", 2e-2f, 0.9998);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. launch_gqa_qkv_prep (D=64, bias, YaRN) & launch_gqa_swa_ring_commit_tail
// ============================================================================
void test_qkv_prep_and_swa_commit_gpu(cudaStream_t stream) {
    std::cout << "[2/6] launch_gqa_qkv_prep (D=64, YaRN, bias) & launch_gqa_swa_ring_commit_tail...\n";
    std::mt19937 rng(2002u);

    constexpr int Q = static_cast<int>(GptOssConfig::kNumQHeads);         // 64
    constexpr int KV = static_cast<int>(GptOssConfig::kNumKvHeads);       // 8
    constexpr int D = static_cast<int>(GptOssConfig::kHeadDim);           // 64
    constexpr int q_dim = static_cast<int>(GptOssConfig::kQDim);          // 4096
    constexpr int kv_dim = static_cast<int>(GptOssConfig::kKvDim);        // 512
    constexpr int qkv_dim = static_cast<int>(GptOssConfig::kQkvDim);      // 5120
    constexpr int ring_cap = static_cast<int>(GptOssConfig::kSwaRingCapacity); // 256
    constexpr int page_tokens = static_cast<int>(GptOssConfig::kPageTokens);   // 256

    const gptoss::GptOssYarnRopeTable yarn = gptoss::compute_gptoss_yarn_rope();
    std::vector<float> h_inv_freq(yarn.inv_freq.begin(), yarn.inv_freq.end());
    DevBuf<float> d_inv_freq(h_inv_freq.size());
    d_inv_freq.upload(h_inv_freq, stream);

    const auto h_bias = make_rand_bf16_f32(static_cast<size_t>(qkv_dim), rng, 0.35f);
    DevBuf<uint16_t> d_bias(qkv_dim);
    d_bias.upload(f32_to_bf16_vec(h_bias), stream);

    // 2a. Global Paged BF16 with shuffled page table across page boundaries.
    {
        const std::vector<int32_t> h_pos = {0, 127, 255, 256, 257, 513};
        const std::vector<int32_t> h_slots = {1, 0, 1, 0, 1, 0};
        const int M = static_cast<int>(h_pos.size());
        const int max_pages_per_seq = 4;
        const int num_phys_pages = 8;
        const int num_global_layers = 2;
        const int layer_idx = 1;
        const std::vector<int32_t> h_pt = {6, 1, 4, 2, 5, 0, 7, 3};

        const auto h_qkv = make_rand_bf16_f32(static_cast<size_t>(M * qkv_dim), rng, 0.6f);
        DevBuf<uint16_t> d_qkv(h_qkv.size());
        DevBuf<uint16_t> d_q_out(static_cast<size_t>(M * q_dim));
        DevBuf<int32_t> d_pos(M), d_slots(M), d_pt(h_pt.size());
        d_qkv.upload(f32_to_bf16_vec(h_qkv), stream);
        d_pos.upload(h_pos, stream);
        d_slots.upload(h_slots, stream);
        d_pt.upload(h_pt, stream);

        const size_t pool_elems = static_cast<size_t>(num_phys_pages) * num_global_layers * 2u *
                                  static_cast<size_t>(page_tokens) * KV * D;
        DevBuf<uint16_t> d_kv(pool_elems);
        d_kv.zero(stream);

        PagedBf16KvView pkv = PagedBf16KvView::make_combined(
            d_kv.ptr, d_pt.ptr, max_pages_per_seq, num_global_layers, layer_idx, page_tokens, KV, D);

        GqaQkvPrepParams p{};
        p.qkv_in = d_qkv.bf16();
        p.q_out = d_q_out.bf16();
        p.positions = d_pos.ptr;
        p.slot_ids = d_slots.ptr;
        p.num_tokens = M;
        p.qkv_row_stride = qkv_dim;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.qk_norm_kind = GqaQkNormKind::None;
        p.apply_rope = true;
        p.rope_layout = GqaRopeLayout::HalfSplit;
        p.kv_mode = GqaKvMode::GlobalPagedBf16;
        p.paged_bf16_kv = pkv;
        p.qkv_bias = d_bias.bf16();
        p.rope_inv_freq = d_inv_freq.ptr;
        p.rope_concentration = yarn.concentration;
        launch_gqa_qkv_prep(p, stream);

        const auto got_q = d_q_out.download(stream);
        const auto got_kv = d_kv.download(stream);
        const int64_t half_elems = static_cast<int64_t>(page_tokens) * KV * D;

        std::vector<float> ref_q(static_cast<size_t>(M * q_dim));
        for (int t = 0; t < M; ++t) {
            const float* row = h_qkv.data() + static_cast<size_t>(t) * qkv_dim;
            const int32_t pos = h_pos[static_cast<size_t>(t)];
            const int32_t slot = h_slots[static_cast<size_t>(t)];
            for (int qh = 0; qh < Q; ++qh) {
                float* dst = ref_q.data() + static_cast<size_t>((t * Q + qh) * D);
                for (int d = 0; d < D; ++d) {
                    dst[d] = row[qh * D + d] + h_bias[static_cast<size_t>(qh * D + d)];
                }
                apply_yarn_rope_head_cpu(dst, D, pos, h_inv_freq.data(), yarn.concentration);
            }

            const int lp = pos / page_tokens;
            const int po = pos % page_tokens;
            const int pp = h_pt[static_cast<size_t>(slot * max_pages_per_seq + lp)];
            for (int kvh = 0; kvh < KV; ++kvh) {
                const int64_t off =
                    static_cast<int64_t>(pp) * pkv.page_stride_elems +
                    static_cast<int64_t>(layer_idx) * pkv.layer_stride_elems +
                    static_cast<int64_t>(po) * pkv.token_stride_elems +
                    static_cast<int64_t>(kvh) * pkv.head_stride_elems;
                std::vector<float> ref_k(D), ref_v(D);
                for (int d = 0; d < D; ++d) {
                    ref_k[static_cast<size_t>(d)] =
                        row[q_dim + kvh * D + d] + h_bias[static_cast<size_t>(q_dim + kvh * D + d)];
                    ref_v[static_cast<size_t>(d)] =
                        row[q_dim + kv_dim + kvh * D + d] +
                        h_bias[static_cast<size_t>(q_dim + kv_dim + kvh * D + d)];
                }
                apply_yarn_rope_head_cpu(ref_k.data(), D, pos, h_inv_freq.data(), yarn.concentration);
                std::vector<uint16_t> got_k(got_kv.begin() + off, got_kv.begin() + off + D);
                std::vector<uint16_t> got_v(got_kv.begin() + half_elems + off,
                                            got_kv.begin() + half_elems + off + D);
                check_parity(got_k, ref_k, "qkv_prep_global K t=" + std::to_string(t), 3e-2f, 0.9997);
                check_parity(got_v, ref_v, "qkv_prep_global V t=" + std::to_string(t), 2e-2f, 0.9998);
            }
        }
        check_parity(got_q, ref_q, "qkv_prep_global Q", 3e-2f, 0.9997);
    }

    // 2b. SWA prefill chunk write (k_chunk_out / v_chunk_out) + launch_gqa_swa_ring_commit_tail.
    // Seq 0: q_len=300 (> ring_cap=256), kv_len=300 -> commits trailing 256 tokens [44..299].
    // Seq 1: q_len=40, prefix=100, kv_len=140 -> commits all 40 tokens at pos [100..139].
    {
        const std::vector<int32_t> h_cu = {0, 300, 340};
        const std::vector<int32_t> h_seq_slots = {1, 0};
        const std::vector<int32_t> h_seq_kv_lens = {300, 140};
        const int total_q = 340;
        const int max_slots = 2;
        const int num_swa_layers = 2;
        const int layer_idx = 1;

        std::vector<int32_t> h_pos(static_cast<size_t>(total_q));
        std::vector<int32_t> h_tok_slots(static_cast<size_t>(total_q));
        for (int i = 0; i < 300; ++i) {
            h_pos[static_cast<size_t>(i)] = i;
            h_tok_slots[static_cast<size_t>(i)] = h_seq_slots[0];
        }
        for (int i = 0; i < 40; ++i) {
            h_pos[static_cast<size_t>(300 + i)] = 100 + i;
            h_tok_slots[static_cast<size_t>(300 + i)] = h_seq_slots[1];
        }

        const auto h_qkv = make_rand_bf16_f32(static_cast<size_t>(total_q * qkv_dim), rng, 0.5f);
        DevBuf<uint16_t> d_qkv(h_qkv.size());
        DevBuf<uint16_t> d_q_out(static_cast<size_t>(total_q * q_dim));
        DevBuf<uint16_t> d_k_chunk(static_cast<size_t>(total_q * kv_dim));
        DevBuf<uint16_t> d_v_chunk(static_cast<size_t>(total_q * kv_dim));
        DevBuf<int32_t> d_pos(total_q), d_tok_slots(total_q);
        DevBuf<int32_t> d_cu(h_cu.size()), d_seq_slots(h_seq_slots.size()),
            d_seq_kv_lens(h_seq_kv_lens.size());
        d_qkv.upload(f32_to_bf16_vec(h_qkv), stream);
        d_pos.upload(h_pos, stream);
        d_tok_slots.upload(h_tok_slots, stream);
        d_cu.upload(h_cu, stream);
        d_seq_slots.upload(h_seq_slots, stream);
        d_seq_kv_lens.upload(h_seq_kv_lens, stream);

        const size_t swa_elems = static_cast<size_t>(max_slots) * num_swa_layers * 2u *
                                 static_cast<size_t>(ring_cap) * KV * D;
        DevBuf<uint16_t> d_swa(swa_elems);
        // Fill with sentinel 0x3C00 to detect unintended writes outside committed positions.
        std::vector<uint16_t> sentinel(swa_elems, 0x3C00u);
        d_swa.upload(sentinel, stream);

        SwaRingKvView swa = SwaRingKvView::make_combined(
            d_swa.ptr, num_swa_layers, layer_idx, ring_cap, KV, D);

        GqaQkvPrepParams p{};
        p.qkv_in = d_qkv.bf16();
        p.q_out = d_q_out.bf16();
        p.positions = d_pos.ptr;
        p.slot_ids = d_tok_slots.ptr;
        p.num_tokens = total_q;
        p.qkv_row_stride = qkv_dim;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.qk_norm_kind = GqaQkNormKind::None;
        p.apply_rope = true;
        p.rope_layout = GqaRopeLayout::HalfSplit;
        p.kv_mode = GqaKvMode::LocalSwaBf16;
        p.swa_kv = swa;
        p.qkv_bias = d_bias.bf16();
        p.rope_inv_freq = d_inv_freq.ptr;
        p.rope_concentration = yarn.concentration;
        p.k_chunk_out = d_k_chunk.bf16();
        p.v_chunk_out = d_v_chunk.bf16();
        launch_gqa_qkv_prep(p, stream);

        // Verify chunk outputs before committing to the ring.
        const auto got_q = d_q_out.download(stream);
        const auto got_kc = d_k_chunk.download(stream);
        const auto got_vc = d_v_chunk.download(stream);
        const auto swa_before = d_swa.download(stream);
        expect(swa_before == sentinel, "qkv_prep with k_chunk_out/v_chunk_out must not touch SWA ring");

        std::vector<float> ref_q(static_cast<size_t>(total_q * q_dim));
        std::vector<float> ref_k(static_cast<size_t>(total_q * kv_dim));
        std::vector<float> ref_v(static_cast<size_t>(total_q * kv_dim));
        for (int t = 0; t < total_q; ++t) {
            const float* row = h_qkv.data() + static_cast<size_t>(t) * qkv_dim;
            const int32_t pos = h_pos[static_cast<size_t>(t)];
            for (int qh = 0; qh < Q; ++qh) {
                float* dst = ref_q.data() + static_cast<size_t>((t * Q + qh) * D);
                for (int d = 0; d < D; ++d) {
                    dst[d] = row[qh * D + d] + h_bias[static_cast<size_t>(qh * D + d)];
                }
                apply_yarn_rope_head_cpu(dst, D, pos, h_inv_freq.data(), yarn.concentration);
            }
            for (int kvh = 0; kvh < KV; ++kvh) {
                float* kd = ref_k.data() + static_cast<size_t>((t * KV + kvh) * D);
                float* vd = ref_v.data() + static_cast<size_t>((t * KV + kvh) * D);
                for (int d = 0; d < D; ++d) {
                    kd[d] = row[q_dim + kvh * D + d] +
                            h_bias[static_cast<size_t>(q_dim + kvh * D + d)];
                    vd[d] = row[q_dim + kv_dim + kvh * D + d] +
                            h_bias[static_cast<size_t>(q_dim + kv_dim + kvh * D + d)];
                }
                apply_yarn_rope_head_cpu(kd, D, pos, h_inv_freq.data(), yarn.concentration);
            }
        }
        check_parity(got_q, ref_q, "qkv_prep_swa_chunk Q", 3e-2f, 0.9997);
        check_parity(got_kc, ref_k, "qkv_prep_swa_chunk K", 3e-2f, 0.9997);
        check_parity(got_vc, ref_v, "qkv_prep_swa_chunk V", 2e-2f, 0.9998);

        // Commit trailing tokens into the SWA ring and verify bit-exact copy.
        GqaSwaRingCommitTailParams cp{};
        cp.k_chunk = d_k_chunk.bf16();
        cp.v_chunk = d_v_chunk.bf16();
        cp.cu_q_seqlens = d_cu.ptr;
        cp.seq_slot_ids = d_seq_slots.ptr;
        cp.seq_kv_lens = d_seq_kv_lens.ptr;
        cp.num_seqs = 2;
        cp.swa_kv = swa;
        launch_gqa_swa_ring_commit_tail(cp, stream);

        const auto got_swa = d_swa.download(stream);
        const int64_t half_elems = static_cast<int64_t>(ring_cap) * KV * D;
        size_t commit_diffs = 0;

        // Seq 0: trailing 256 tokens [44..299] -> ring positions pos % 256.
        for (int t = 44; t < 300; ++t) {
            const int rp = t % ring_cap;
            const int64_t off =
                static_cast<int64_t>(h_seq_slots[0]) * swa.slot_stride_elems +
                static_cast<int64_t>(layer_idx) * swa.layer_stride_elems +
                static_cast<int64_t>(rp) * swa.token_stride_elems;
            for (int i = 0; i < kv_dim; ++i) {
                const size_t src_i = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(i);
                if (got_swa[static_cast<size_t>(off + i)] != got_kc[src_i]) ++commit_diffs;
                if (got_swa[static_cast<size_t>(half_elems + off + i)] != got_vc[src_i]) ++commit_diffs;
            }
        }
        // Seq 1: 40 tokens at pos [100..139]; untouched positions (e.g. 99 and 140) remain sentinel.
        for (int i = 0; i < 40; ++i) {
            const int t = 300 + i;
            const int rp = (100 + i) % ring_cap;
            const int64_t off =
                static_cast<int64_t>(h_seq_slots[1]) * swa.slot_stride_elems +
                static_cast<int64_t>(layer_idx) * swa.layer_stride_elems +
                static_cast<int64_t>(rp) * swa.token_stride_elems;
            for (int j = 0; j < kv_dim; ++j) {
                const size_t src_j = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(j);
                if (got_swa[static_cast<size_t>(off + j)] != got_kc[src_j]) ++commit_diffs;
                if (got_swa[static_cast<size_t>(half_elems + off + j)] != got_vc[src_j]) ++commit_diffs;
            }
        }
        for (int untouched_rp : {0, 99, 140, 255}) {
            const int64_t off =
                static_cast<int64_t>(h_seq_slots[1]) * swa.slot_stride_elems +
                static_cast<int64_t>(layer_idx) * swa.layer_stride_elems +
                static_cast<int64_t>(untouched_rp) * swa.token_stride_elems;
            if (got_swa[static_cast<size_t>(off)] != 0x3C00u ||
                got_swa[static_cast<size_t>(half_elems + off)] != 0x3C00u) {
                ++commit_diffs;
            }
        }
        expect(commit_diffs == 0,
               "swa_ring_commit_tail diffs=" + std::to_string(commit_diffs));
    }

    // 2c. Direct SWA decode ring write (k_chunk_out == nullptr) across wrap-around positions.
    {
        const std::vector<int32_t> h_pos = {0, 127, 128, 255, 256, 257};
        const std::vector<int32_t> h_slots = {0, 1, 0, 1, 2, 2};
        const int M = static_cast<int>(h_pos.size());
        const int max_slots = 3;
        const int num_swa_layers = 1;

        const auto h_qkv = make_rand_bf16_f32(static_cast<size_t>(M * qkv_dim), rng, 0.5f);
        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_q_out(static_cast<size_t>(M * q_dim));
        DevBuf<int32_t> d_pos(M), d_slots(M);
        d_qkv.upload(f32_to_bf16_vec(h_qkv), stream);
        d_pos.upload(h_pos, stream);
        d_slots.upload(h_slots, stream);

        const size_t swa_elems = static_cast<size_t>(max_slots) * num_swa_layers * 2u *
                                 static_cast<size_t>(ring_cap) * KV * D;
        DevBuf<uint16_t> d_swa(swa_elems);
        d_swa.zero(stream);

        SwaRingKvView swa = SwaRingKvView::make_combined(
            d_swa.ptr, num_swa_layers, 0, ring_cap, KV, D);

        GqaQkvPrepParams p{};
        p.qkv_in = d_qkv.bf16();
        p.q_out = d_q_out.bf16();
        p.positions = d_pos.ptr;
        p.slot_ids = d_slots.ptr;
        p.num_tokens = M;
        p.qkv_row_stride = qkv_dim;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.qk_norm_kind = GqaQkNormKind::None;
        p.apply_rope = true;
        p.rope_layout = GqaRopeLayout::HalfSplit;
        p.kv_mode = GqaKvMode::LocalSwaBf16;
        p.swa_kv = swa;
        p.qkv_bias = d_bias.bf16();
        p.rope_inv_freq = d_inv_freq.ptr;
        p.rope_concentration = yarn.concentration;
        launch_gqa_qkv_prep(p, stream);

        const auto got_swa = d_swa.download(stream);
        const int64_t half_elems = static_cast<int64_t>(ring_cap) * KV * D;
        for (int t = 0; t < M; ++t) {
            const float* row = h_qkv.data() + static_cast<size_t>(t) * qkv_dim;
            const int rp = h_pos[static_cast<size_t>(t)] % ring_cap;
            const int slot = h_slots[static_cast<size_t>(t)];
            for (int kvh = 0; kvh < KV; ++kvh) {
                const int64_t off =
                    static_cast<int64_t>(slot) * swa.slot_stride_elems +
                    static_cast<int64_t>(rp) * swa.token_stride_elems +
                    static_cast<int64_t>(kvh) * swa.head_stride_elems;
                std::vector<float> ref_k(D), ref_v(D);
                for (int d = 0; d < D; ++d) {
                    ref_k[static_cast<size_t>(d)] =
                        row[q_dim + kvh * D + d] + h_bias[static_cast<size_t>(q_dim + kvh * D + d)];
                    ref_v[static_cast<size_t>(d)] =
                        row[q_dim + kv_dim + kvh * D + d] +
                        h_bias[static_cast<size_t>(q_dim + kv_dim + kvh * D + d)];
                }
                apply_yarn_rope_head_cpu(
                    ref_k.data(), D, h_pos[static_cast<size_t>(t)], h_inv_freq.data(),
                    yarn.concentration);
                std::vector<uint16_t> got_k(got_swa.begin() + off, got_swa.begin() + off + D);
                std::vector<uint16_t> got_v(got_swa.begin() + half_elems + off,
                                            got_swa.begin() + half_elems + off + D);
                check_parity(got_k, ref_k, "qkv_prep_swa_direct K t=" + std::to_string(t), 3e-2f, 0.9997);
                check_parity(got_v, ref_v, "qkv_prep_swa_direct V t=" + std::to_string(t), 2e-2f, 0.9998);
            }
        }
    }
}

// ============================================================================
// 3. launch_gqa_decode (D=64, GQA=8, attn_sinks, SWA-128 & Global split_k)
// ============================================================================
void test_gqa_decode_gpu(cudaStream_t stream) {
    std::cout << "[3/6] launch_gqa_decode (D=64, GQA=8, attn_sinks, SWA-128 & Global)...\n";
    std::mt19937 rng(3003u);

    constexpr int Q = static_cast<int>(GptOssConfig::kNumQHeads);         // 64
    constexpr int KV = static_cast<int>(GptOssConfig::kNumKvHeads);       // 8
    constexpr int D = static_cast<int>(GptOssConfig::kHeadDim);           // 64
    constexpr float scale = GptOssConfig::kAttnScale;                     // 0.125
    constexpr int swa_win = static_cast<int>(GptOssConfig::kSlidingWindow); // 128
    constexpr int ring_cap = static_cast<int>(GptOssConfig::kSwaRingCapacity); // 256
    constexpr int page_tokens = static_cast<int>(GptOssConfig::kPageTokens);   // 256

    // Diverse per-head sinks spanning negative, neutral, and strong positive logits.
    std::vector<float> h_sinks(Q);
    for (int h = 0; h < Q; ++h) {
        h_sinks[static_cast<size_t>(h)] =
            gqa_bf16_round(-3.0f + 0.15f * static_cast<float>(h));
    }
    DevBuf<uint16_t> d_sinks(Q);
    d_sinks.upload(f32_to_bf16_vec(h_sinks), stream);

    // 3a. Local SWA-128 decode with boundary lengths (1, 128, 129, 300) + padded seq_len=0 slot.
    {
        const std::vector<int32_t> h_kv_lens = {1, 128, 129, 300, 0};
        const std::vector<int32_t> h_slots = {2, 0, 3, 1, 4};
        const int B = static_cast<int>(h_kv_lens.size());
        const int max_slots = 5;
        const int num_layers = 2;
        const int layer_idx = 1;

        const auto h_q = make_rand_bf16_f32(static_cast<size_t>(B * Q * D), rng, 0.7f);
        std::vector<std::vector<float>> seq_k(static_cast<size_t>(B));
        std::vector<std::vector<float>> seq_v(static_cast<size_t>(B));

        const size_t swa_elems = static_cast<size_t>(max_slots) * num_layers * 2u *
                                 static_cast<size_t>(ring_cap) * KV * D;
        std::vector<uint16_t> h_swa(swa_elems, 0u);
        SwaRingKvView swa_cpu = SwaRingKvView::make_combined(
            h_swa.data(), num_layers, layer_idx, ring_cap, KV, D);
        const int64_t half_elems = static_cast<int64_t>(ring_cap) * KV * D;

        for (int b = 0; b < B; ++b) {
            const int len = h_kv_lens[static_cast<size_t>(b)];
            if (len <= 0) continue;
            seq_k[static_cast<size_t>(b)] = make_rand_bf16_f32(static_cast<size_t>(len * KV * D), rng, 0.7f);
            seq_v[static_cast<size_t>(b)] = make_rand_bf16_f32(static_cast<size_t>(len * KV * D), rng, 0.7f);
            const int slot = h_slots[static_cast<size_t>(b)];
            for (int pos = 0; pos < len; ++pos) {
                const int rp = pos % ring_cap;
                const int64_t off =
                    static_cast<int64_t>(slot) * swa_cpu.slot_stride_elems +
                    static_cast<int64_t>(layer_idx) * swa_cpu.layer_stride_elems +
                    static_cast<int64_t>(rp) * swa_cpu.token_stride_elems;
                for (int i = 0; i < KV * D; ++i) {
                    const size_t src_i = static_cast<size_t>(pos * KV * D + i);
                    h_swa[static_cast<size_t>(off + i)] = gqa_f32_to_bf16_bits(seq_k[static_cast<size_t>(b)][src_i]);
                    h_swa[static_cast<size_t>(half_elems + off + i)] =
                        gqa_f32_to_bf16_bits(seq_v[static_cast<size_t>(b)][src_i]);
                }
            }
        }

        DevBuf<uint16_t> d_q(h_q.size()), d_out(h_q.size()), d_swa(swa_elems);
        DevBuf<int32_t> d_slots(B), d_lens(B);
        d_q.upload(f32_to_bf16_vec(h_q), stream);
        d_swa.upload(h_swa, stream);
        d_slots.upload(h_slots, stream);
        d_lens.upload(h_kv_lens, stream);
        d_out.fill_byte(0x55, stream);

        SwaRingKvView swa_gpu = SwaRingKvView::make_combined(
            d_swa.ptr, num_layers, layer_idx, ring_cap, KV, D);

        GqaDecodeParams p{};
        p.q = d_q.bf16();
        p.out = d_out.bf16();
        p.slot_ids = d_slots.ptr;
        p.kv_lens = d_lens.ptr;
        p.batch_size = B;
        p.tokens_per_seq = 1;
        p.max_kv_len_hint = swa_win;
        p.max_split_k = 1;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.attn_scale = scale;
        p.sliding_window = swa_win;
        p.gate_act = GqaGateActivation::None;
        p.kv_mode = GqaKvMode::LocalSwaBf16;
        p.swa_kv = swa_gpu;
        p.attn_sinks = d_sinks.bf16();
        launch_gqa_decode(p, stream);

        const auto got = d_out.download(stream);
        for (int b = 0; b < B; ++b) {
            const size_t beg = static_cast<size_t>(b * Q * D);
            std::vector<uint16_t> got_b(got.begin() + static_cast<std::ptrdiff_t>(beg),
                                        got.begin() + static_cast<std::ptrdiff_t>(beg + Q * D));
            const int len = h_kv_lens[static_cast<size_t>(b)];
            if (len == 0) {
                const auto f = bf16_to_f32_vec(got_b);
                float max_abs = 0.0f;
                size_t nans = 0;
                for (float v : f) {
                    if (!std::isfinite(v)) ++nans;
                    else max_abs = std::max(max_abs, std::fabs(v));
                }
                expect(nans == 0 && max_abs == 0.0f,
                       "decode SWA padded seq_len=0 slot must be finite zero");
            } else {
                std::vector<float> ref_b(static_cast<size_t>(Q * D));
                gqa_attention_seq_cpu(
                    h_q.data() + beg,
                    seq_k[static_cast<size_t>(b)].data(),
                    seq_v[static_cast<size_t>(b)].data(),
                    nullptr,
                    ref_b.data(),
                    1, len, Q, KV, D, scale, swa_win, GqaGateActivation::None, true, h_sinks.data());
                check_parity(got_b, ref_b,
                             "decode_swa128 b=" + std::to_string(b) + " len=" + std::to_string(len),
                             3e-2f, 0.9995);
            }
        }
    }

    // 3b. Global Paged BF16 decode with split_k=1 and split_k>1, plus padded seq_len=0 slot.
    {
        const std::vector<int32_t> h_kv_lens = {17, 257, 600, 0};
        const std::vector<int32_t> h_slots = {1, 0, 2, 3};
        const int B = static_cast<int>(h_kv_lens.size());
        const int max_pages_per_seq = 4;
        const int num_phys_pages = 16;
        const int num_global_layers = 2;
        const int layer_idx = 1;
        // Shuffled physical page table [4 slots x 4 pages]
        const std::vector<int32_t> h_pt = {
            11,  3, 14,  0,
             5, 12,  1,  8,
             9,  2, 15,  6,
             4, 10,  7, 13,
        };

        const auto h_q = make_rand_bf16_f32(static_cast<size_t>(B * Q * D), rng, 0.7f);
        std::vector<std::vector<float>> seq_k(static_cast<size_t>(B));
        std::vector<std::vector<float>> seq_v(static_cast<size_t>(B));

        const size_t pool_elems = static_cast<size_t>(num_phys_pages) * num_global_layers * 2u *
                                  static_cast<size_t>(page_tokens) * KV * D;
        std::vector<uint16_t> h_kv(pool_elems, 0u);
        PagedBf16KvView pkv_cpu = PagedBf16KvView::make_combined(
            h_kv.data(), h_pt.data(), max_pages_per_seq, num_global_layers, layer_idx,
            page_tokens, KV, D);
        const int64_t half_elems = static_cast<int64_t>(page_tokens) * KV * D;

        for (int b = 0; b < B; ++b) {
            const int len = h_kv_lens[static_cast<size_t>(b)];
            if (len <= 0) continue;
            seq_k[static_cast<size_t>(b)] = make_rand_bf16_f32(static_cast<size_t>(len * KV * D), rng, 0.7f);
            seq_v[static_cast<size_t>(b)] = make_rand_bf16_f32(static_cast<size_t>(len * KV * D), rng, 0.7f);
            const int slot = h_slots[static_cast<size_t>(b)];
            for (int pos = 0; pos < len; ++pos) {
                const int lp = pos / page_tokens;
                const int po = pos % page_tokens;
                const int pp = h_pt[static_cast<size_t>(slot * max_pages_per_seq + lp)];
                const int64_t off =
                    static_cast<int64_t>(pp) * pkv_cpu.page_stride_elems +
                    static_cast<int64_t>(layer_idx) * pkv_cpu.layer_stride_elems +
                    static_cast<int64_t>(po) * pkv_cpu.token_stride_elems;
                for (int i = 0; i < KV * D; ++i) {
                    const size_t src_i = static_cast<size_t>(pos * KV * D + i);
                    h_kv[static_cast<size_t>(off + i)] = gqa_f32_to_bf16_bits(seq_k[static_cast<size_t>(b)][src_i]);
                    h_kv[static_cast<size_t>(half_elems + off + i)] =
                        gqa_f32_to_bf16_bits(seq_v[static_cast<size_t>(b)][src_i]);
                }
            }
        }

        DevBuf<uint16_t> d_q(h_q.size()), d_out_sk1(h_q.size()), d_out_skn(h_q.size()), d_kv(pool_elems);
        DevBuf<int32_t> d_slots(B), d_lens(B), d_pt(h_pt.size());
        const size_t ws_bytes = gqa_decode_workspace_bytes(B, Q, D, 32);
        DevBuf<uint8_t> d_ws(ws_bytes);
        d_q.upload(f32_to_bf16_vec(h_q), stream);
        d_kv.upload(h_kv, stream);
        d_slots.upload(h_slots, stream);
        d_lens.upload(h_kv_lens, stream);
        d_pt.upload(h_pt, stream);
        d_ws.zero(stream);

        PagedBf16KvView pkv_gpu = PagedBf16KvView::make_combined(
            d_kv.ptr, d_pt.ptr, max_pages_per_seq, num_global_layers, layer_idx,
            page_tokens, KV, D);

        for (int max_sk : {1, 32}) {
            DevBuf<uint16_t>& d_out = (max_sk == 1) ? d_out_sk1 : d_out_skn;
            d_out.fill_byte(0x55, stream);

            GqaDecodeParams p{};
            p.q = d_q.bf16();
            p.out = d_out.bf16();
            p.slot_ids = d_slots.ptr;
            p.kv_lens = d_lens.ptr;
            p.workspace = (max_sk > 1) ? d_ws.ptr : nullptr;
            p.workspace_bytes = (max_sk > 1) ? ws_bytes : 0u;
            p.batch_size = B;
            p.tokens_per_seq = 1;
            p.max_kv_len_hint = 1024;
            p.max_split_k = max_sk;
            p.num_q_heads = Q;
            p.num_kv_heads = KV;
            p.head_dim = D;
            p.attn_scale = scale;
            p.sliding_window = 0;
            p.gate_act = GqaGateActivation::None;
            p.kv_mode = GqaKvMode::GlobalPagedBf16;
            p.paged_bf16_kv = pkv_gpu;
            p.attn_sinks = d_sinks.bf16();
            launch_gqa_decode(p, stream);

            const auto got = d_out.download(stream);
            for (int b = 0; b < B; ++b) {
                const size_t beg = static_cast<size_t>(b * Q * D);
                std::vector<uint16_t> got_b(got.begin() + static_cast<std::ptrdiff_t>(beg),
                                            got.begin() + static_cast<std::ptrdiff_t>(beg + Q * D));
                const int len = h_kv_lens[static_cast<size_t>(b)];
                const std::string tag = "decode_global sk=" + std::to_string(max_sk) +
                                        " b=" + std::to_string(b) + " len=" + std::to_string(len);
                if (len == 0) {
                    const auto f = bf16_to_f32_vec(got_b);
                    float max_abs = 0.0f;
                    size_t nans = 0;
                    for (float v : f) {
                        if (!std::isfinite(v)) ++nans;
                        else max_abs = std::max(max_abs, std::fabs(v));
                    }
                    expect(nans == 0 && max_abs == 0.0f, tag + " padded slot must be finite zero");
                } else {
                    std::vector<float> ref_b(static_cast<size_t>(Q * D));
                    gqa_attention_seq_cpu(
                        h_q.data() + beg,
                        seq_k[static_cast<size_t>(b)].data(),
                        seq_v[static_cast<size_t>(b)].data(),
                        nullptr,
                        ref_b.data(),
                        1, len, Q, KV, D, scale, 0, GqaGateActivation::None, true, h_sinks.data());
                    check_parity(got_b, ref_b, tag, 3e-2f, 0.9995);
                }
            }
        }
        const auto out_skn = d_out_skn.download(stream);
        const auto out_sk1 = d_out_sk1.download(stream);
        check_parity_f32(
            bf16_to_f32_vec(out_skn),
            bf16_to_f32_vec(out_sk1),
            "decode_global split_k>1 vs split_k=1",
            2e-2f, 0.9998);
        const std::vector<uint16_t> sk1_b0(
            out_sk1.begin(), out_sk1.begin() + static_cast<std::ptrdiff_t>(Q * D));
        const std::vector<uint16_t> skn_b0(
            out_skn.begin(), out_skn.begin() + static_cast<std::ptrdiff_t>(Q * D));
        expect(sk1_b0 == skn_b0,
               "decode_global len=17 split_k=1 vs split_k=32 must be bit-exact");
    }
}

// ============================================================================
// 4. launch_gqa_prefill (D=64, GQA=8, attn_sinks, ragged Global & SWA+chunk)
// ============================================================================
void test_gqa_prefill_gpu(cudaStream_t stream) {
    std::cout << "[4/6] launch_gqa_prefill (D=64, GQA=8, attn_sinks, Global & SWA+chunk)...\n";
    std::mt19937 rng(4004u);

    constexpr int Q = static_cast<int>(GptOssConfig::kNumQHeads);         // 64
    constexpr int KV = static_cast<int>(GptOssConfig::kNumKvHeads);       // 8
    constexpr int D = static_cast<int>(GptOssConfig::kHeadDim);           // 64
    constexpr float scale = GptOssConfig::kAttnScale;                     // 0.125
    constexpr int swa_win = static_cast<int>(GptOssConfig::kSlidingWindow); // 128
    constexpr int ring_cap = static_cast<int>(GptOssConfig::kSwaRingCapacity); // 256
    constexpr int page_tokens = static_cast<int>(GptOssConfig::kPageTokens);   // 256

    std::vector<float> h_sinks(Q);
    for (int h = 0; h < Q; ++h) {
        h_sinks[static_cast<size_t>(h)] =
            gqa_bf16_round(-2.5f + 0.12f * static_cast<float>(h));
    }
    DevBuf<uint16_t> d_sinks(Q);
    d_sinks.upload(f32_to_bf16_vec(h_sinks), stream);

    // 4a. Ragged multi-seq Global Paged BF16 prefill (cold short, cold multi-page, incremental).
    {
        const std::vector<int32_t> q_lens = {19, 270, 25};
        const std::vector<int32_t> kv_lens = {19, 270, 290};
        const std::vector<int32_t> h_slots = {2, 0, 1};
        const int num_seqs = static_cast<int>(q_lens.size());
        std::vector<int32_t> h_cu(static_cast<size_t>(num_seqs + 1), 0);
        int max_q = 0;
        for (int s = 0; s < num_seqs; ++s) {
            h_cu[static_cast<size_t>(s + 1)] = h_cu[static_cast<size_t>(s)] + q_lens[static_cast<size_t>(s)];
            max_q = std::max(max_q, q_lens[static_cast<size_t>(s)]);
        }
        const int total_q = h_cu.back();

        const int max_pages_per_seq = 2;
        const int num_phys_pages = 8;
        const int num_global_layers = 2;
        const int layer_idx = 0;
        const std::vector<int32_t> h_pt = {5, 1, 7, 2, 4, 0, 6, 3};

        const auto h_q = make_rand_bf16_f32(static_cast<size_t>(total_q * Q * D), rng, 0.6f);
        std::vector<std::vector<float>> seq_k(static_cast<size_t>(num_seqs));
        std::vector<std::vector<float>> seq_v(static_cast<size_t>(num_seqs));

        const size_t pool_elems = static_cast<size_t>(num_phys_pages) * num_global_layers * 2u *
                                  static_cast<size_t>(page_tokens) * KV * D;
        std::vector<uint16_t> h_kv(pool_elems, 0u);
        PagedBf16KvView pkv_cpu = PagedBf16KvView::make_combined(
            h_kv.data(), h_pt.data(), max_pages_per_seq, num_global_layers, layer_idx,
            page_tokens, KV, D);
        const int64_t half_elems = static_cast<int64_t>(page_tokens) * KV * D;

        for (int s = 0; s < num_seqs; ++s) {
            const int kvl = kv_lens[static_cast<size_t>(s)];
            seq_k[static_cast<size_t>(s)] = make_rand_bf16_f32(static_cast<size_t>(kvl * KV * D), rng, 0.6f);
            seq_v[static_cast<size_t>(s)] = make_rand_bf16_f32(static_cast<size_t>(kvl * KV * D), rng, 0.6f);
            const int slot = h_slots[static_cast<size_t>(s)];
            for (int pos = 0; pos < kvl; ++pos) {
                const int lp = pos / page_tokens;
                const int po = pos % page_tokens;
                const int pp = h_pt[static_cast<size_t>(slot * max_pages_per_seq + lp)];
                const int64_t off =
                    static_cast<int64_t>(pp) * pkv_cpu.page_stride_elems +
                    static_cast<int64_t>(layer_idx) * pkv_cpu.layer_stride_elems +
                    static_cast<int64_t>(po) * pkv_cpu.token_stride_elems;
                for (int i = 0; i < KV * D; ++i) {
                    const size_t src_i = static_cast<size_t>(pos * KV * D + i);
                    h_kv[static_cast<size_t>(off + i)] = gqa_f32_to_bf16_bits(seq_k[static_cast<size_t>(s)][src_i]);
                    h_kv[static_cast<size_t>(half_elems + off + i)] =
                        gqa_f32_to_bf16_bits(seq_v[static_cast<size_t>(s)][src_i]);
                }
            }
        }

        DevBuf<uint16_t> d_q(h_q.size()), d_out(h_q.size()), d_kv(pool_elems);
        DevBuf<int32_t> d_cu(h_cu.size()), d_slots(num_seqs), d_kv_lens(num_seqs), d_pt(h_pt.size());
        d_q.upload(f32_to_bf16_vec(h_q), stream);
        d_kv.upload(h_kv, stream);
        d_cu.upload(h_cu, stream);
        d_slots.upload(h_slots, stream);
        d_kv_lens.upload(kv_lens, stream);
        d_pt.upload(h_pt, stream);
        d_out.zero(stream);

        PagedBf16KvView pkv_gpu = PagedBf16KvView::make_combined(
            d_kv.ptr, d_pt.ptr, max_pages_per_seq, num_global_layers, layer_idx,
            page_tokens, KV, D);

        GqaPrefillParams p{};
        p.q = d_q.bf16();
        p.out = d_out.bf16();
        p.cu_q_seqlens = d_cu.ptr;
        p.seq_slot_ids = d_slots.ptr;
        p.seq_kv_lens = d_kv_lens.ptr;
        p.num_seqs = num_seqs;
        p.max_q_len = max_q;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.attn_scale = scale;
        p.sliding_window = 0;
        p.gate_act = GqaGateActivation::None;
        p.kv_mode = GqaKvMode::GlobalPagedBf16;
        p.paged_bf16_kv = pkv_gpu;
        p.attn_sinks = d_sinks.bf16();
        launch_gqa_prefill(p, stream);

        const auto got = d_out.download(stream);
        for (int s = 0; s < num_seqs; ++s) {
            const int q0 = h_cu[static_cast<size_t>(s)];
            const int ql = q_lens[static_cast<size_t>(s)];
            const int kvl = kv_lens[static_cast<size_t>(s)];
            std::vector<float> ref_s(static_cast<size_t>(ql * Q * D));
            gqa_attention_seq_cpu(
                h_q.data() + static_cast<size_t>(q0 * Q * D),
                seq_k[static_cast<size_t>(s)].data(),
                seq_v[static_cast<size_t>(s)].data(),
                nullptr,
                ref_s.data(),
                ql, kvl, Q, KV, D, scale, 0, GqaGateActivation::None, true, h_sinks.data());
            const size_t beg = static_cast<size_t>(q0 * Q * D);
            std::vector<uint16_t> got_s(got.begin() + static_cast<std::ptrdiff_t>(beg),
                                        got.begin() + static_cast<std::ptrdiff_t>(beg + ql * Q * D));
            check_parity(got_s, ref_s, "prefill_global seq=" + std::to_string(s), 3e-2f, 0.9995);
        }
    }

    // 4b. Ragged multi-seq SWA-128 prefill reading historical prefix from SWA ring
    //     and current chunk from contiguous k_chunk/v_chunk buffers.
    {
        const std::vector<int32_t> q_lens = {150, 40, 35};
        const std::vector<int32_t> kv_lens = {150, 200, 310};
        const std::vector<int32_t> h_slots = {1, 2, 0};
        const int num_seqs = static_cast<int>(q_lens.size());
        std::vector<int32_t> h_cu(static_cast<size_t>(num_seqs + 1), 0);
        int max_q = 0;
        for (int s = 0; s < num_seqs; ++s) {
            h_cu[static_cast<size_t>(s + 1)] = h_cu[static_cast<size_t>(s)] + q_lens[static_cast<size_t>(s)];
            max_q = std::max(max_q, q_lens[static_cast<size_t>(s)]);
        }
        const int total_q = h_cu.back();
        const int max_slots = 3;
        const int num_swa_layers = 2;
        const int layer_idx = 1;

        const auto h_q = make_rand_bf16_f32(static_cast<size_t>(total_q * Q * D), rng, 0.6f);
        std::vector<std::vector<float>> seq_k(static_cast<size_t>(num_seqs));
        std::vector<std::vector<float>> seq_v(static_cast<size_t>(num_seqs));
        std::vector<uint16_t> h_k_chunk(static_cast<size_t>(total_q * KV * D), 0u);
        std::vector<uint16_t> h_v_chunk(static_cast<size_t>(total_q * KV * D), 0u);

        const size_t swa_elems = static_cast<size_t>(max_slots) * num_swa_layers * 2u *
                                 static_cast<size_t>(ring_cap) * KV * D;
        std::vector<uint16_t> h_swa(swa_elems, 0u);
        SwaRingKvView swa_cpu = SwaRingKvView::make_combined(
            h_swa.data(), num_swa_layers, layer_idx, ring_cap, KV, D);
        const int64_t half_elems = static_cast<int64_t>(ring_cap) * KV * D;

        for (int s = 0; s < num_seqs; ++s) {
            const int ql = q_lens[static_cast<size_t>(s)];
            const int kvl = kv_lens[static_cast<size_t>(s)];
            const int prefix = kvl - ql;
            const int q0 = h_cu[static_cast<size_t>(s)];
            const int slot = h_slots[static_cast<size_t>(s)];

            seq_k[static_cast<size_t>(s)] = make_rand_bf16_f32(static_cast<size_t>(kvl * KV * D), rng, 0.6f);
            seq_v[static_cast<size_t>(s)] = make_rand_bf16_f32(static_cast<size_t>(kvl * KV * D), rng, 0.6f);

            // Historical prefix [0..prefix-1] lives in the SWA ring at (pos % ring_cap).
            for (int pos = 0; pos < prefix; ++pos) {
                const int rp = pos % ring_cap;
                const int64_t off =
                    static_cast<int64_t>(slot) * swa_cpu.slot_stride_elems +
                    static_cast<int64_t>(layer_idx) * swa_cpu.layer_stride_elems +
                    static_cast<int64_t>(rp) * swa_cpu.token_stride_elems;
                for (int i = 0; i < KV * D; ++i) {
                    const size_t src_i = static_cast<size_t>(pos * KV * D + i);
                    h_swa[static_cast<size_t>(off + i)] = gqa_f32_to_bf16_bits(seq_k[static_cast<size_t>(s)][src_i]);
                    h_swa[static_cast<size_t>(half_elems + off + i)] =
                        gqa_f32_to_bf16_bits(seq_v[static_cast<size_t>(s)][src_i]);
                }
            }
            // Current chunk [prefix..kvl-1] lives in contiguous k_chunk / v_chunk.
            for (int qi = 0; qi < ql; ++qi) {
                const int pos = prefix + qi;
                for (int i = 0; i < KV * D; ++i) {
                    const size_t src_i = static_cast<size_t>(pos * KV * D + i);
                    const size_t dst_i = static_cast<size_t>((q0 + qi) * KV * D + i);
                    h_k_chunk[dst_i] = gqa_f32_to_bf16_bits(seq_k[static_cast<size_t>(s)][src_i]);
                    h_v_chunk[dst_i] = gqa_f32_to_bf16_bits(seq_v[static_cast<size_t>(s)][src_i]);
                }
            }
        }

        DevBuf<uint16_t> d_q(h_q.size()), d_out(h_q.size()), d_swa(swa_elems);
        DevBuf<uint16_t> d_kc(h_k_chunk.size()), d_vc(h_v_chunk.size());
        DevBuf<int32_t> d_cu(h_cu.size()), d_slots(num_seqs), d_kv_lens(num_seqs);
        d_q.upload(f32_to_bf16_vec(h_q), stream);
        d_swa.upload(h_swa, stream);
        d_kc.upload(h_k_chunk, stream);
        d_vc.upload(h_v_chunk, stream);
        d_cu.upload(h_cu, stream);
        d_slots.upload(h_slots, stream);
        d_kv_lens.upload(kv_lens, stream);
        d_out.zero(stream);

        SwaRingKvView swa_gpu = SwaRingKvView::make_combined(
            d_swa.ptr, num_swa_layers, layer_idx, ring_cap, KV, D);

        GqaPrefillParams p{};
        p.q = d_q.bf16();
        p.out = d_out.bf16();
        p.cu_q_seqlens = d_cu.ptr;
        p.seq_slot_ids = d_slots.ptr;
        p.seq_kv_lens = d_kv_lens.ptr;
        p.num_seqs = num_seqs;
        p.max_q_len = max_q;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.attn_scale = scale;
        p.sliding_window = swa_win;
        p.gate_act = GqaGateActivation::None;
        p.kv_mode = GqaKvMode::LocalSwaBf16;
        p.swa_kv = swa_gpu;
        p.attn_sinks = d_sinks.bf16();
        p.k_chunk = d_kc.bf16();
        p.v_chunk = d_vc.bf16();
        launch_gqa_prefill(p, stream);

        const auto got = d_out.download(stream);
        for (int s = 0; s < num_seqs; ++s) {
            const int q0 = h_cu[static_cast<size_t>(s)];
            const int ql = q_lens[static_cast<size_t>(s)];
            const int kvl = kv_lens[static_cast<size_t>(s)];
            std::vector<float> ref_s(static_cast<size_t>(ql * Q * D));
            gqa_attention_seq_cpu(
                h_q.data() + static_cast<size_t>(q0 * Q * D),
                seq_k[static_cast<size_t>(s)].data(),
                seq_v[static_cast<size_t>(s)].data(),
                nullptr,
                ref_s.data(),
                ql, kvl, Q, KV, D, scale, swa_win, GqaGateActivation::None, true, h_sinks.data());
            const size_t beg = static_cast<size_t>(q0 * Q * D);
            std::vector<uint16_t> got_s(got.begin() + static_cast<std::ptrdiff_t>(beg),
                                        got.begin() + static_cast<std::ptrdiff_t>(beg + ql * Q * D));
            check_parity(got_s, ref_s, "prefill_swa128_chunk seq=" + std::to_string(s), 3e-2f, 0.9995);
        }
    }
}

// ============================================================================
// 5. launch_moe_router_topk (E=128, top_k=4, M=1/16/128, all 3 strategies)
// ============================================================================
void test_moe_router_topk_gpu(cublasHandle_t blas, cudaStream_t stream) {
    std::cout << "[5/6] launch_moe_router_topk (E=128, top_k=4, M=1/16/128)...\n";
    std::mt19937 rng(5005u);

    constexpr int H = static_cast<int>(GptOssConfig::kHiddenSize); // 2880
    constexpr int E = static_cast<int>(GptOssConfig::kNumExperts); // 128
    constexpr int K = static_cast<int>(GptOssConfig::kTopK);       // 4

    // Build well-conditioned weights/biases so BF16 logit rounding does not cause
    // near-tie rank swaps between rank 4 and rank 5 on synthetic inputs.
    const auto h_w = make_rand_bf16_f32(static_cast<size_t>(E * H), rng, 0.05f);
    const auto h_bias = make_rand_bf16_f32(static_cast<size_t>(E), rng, 0.3f);
    std::vector<float> h_corr(E);
    for (int e = 0; e < E; ++e) {
        h_corr[static_cast<size_t>(e)] = -0.15f + 0.0025f * static_cast<float>((e * 37) % E);
    }

    DevBuf<uint16_t> d_w(h_w.size()), d_bias(h_bias.size());
    DevBuf<float> d_corr(E);
    d_w.upload(f32_to_bf16_vec(h_w), stream);
    d_bias.upload(f32_to_bf16_vec(h_bias), stream);
    d_corr.upload(h_corr, stream);

    const size_t ws_bytes = moe_router_workspace_bytes(128, E);
    DevBuf<uint8_t> d_ws(ws_bytes);

    struct RouterCase {
        MoeRoutingKind kind;
        bool use_bias;
        bool use_corr;
        bool norm_topk;
        float scale;
        const char* name;
    };
    const std::array<RouterCase, 4> cases = {{
        {MoeRoutingKind::TopKThenSoftmax, true,  false, true,  1.0f, "TopKThenSoftmax_bias"},
        {MoeRoutingKind::TopKThenSoftmax, false, false, true,  1.0f, "TopKThenSoftmax_nobias"},
        {MoeRoutingKind::SoftmaxThenTopK, true,  false, true,  1.0f, "SoftmaxThenTopK_norm"},
        {MoeRoutingKind::SigmoidBiasTopK, true,  true,  true,  2.5f, "SigmoidBiasTopK_corr"},
    }};

    for (int M : {1, 16, 128}) {
        // Generate random tokens with a clean selection-score margin between rank K-1 and rank K.
        std::vector<float> h_x(static_cast<size_t>(M * H));
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        for (int t = 0; t < M; ++t) {
            float* row = h_x.data() + static_cast<size_t>(t * H);
            for (int attempt = 0; attempt < 32; ++attempt) {
                for (int h = 0; h < H; ++h) {
                    row[h] = gqa_bf16_round(xdist(rng));
                }
                // Add a small deterministic direction along 4 distinct experts' weight rows
                // so top-4 selection scores stay cleanly separated from rank 5.
                for (int j = 0; j < K; ++j) {
                    const int target_e = (t * 13 + j * 29 + attempt * 7) % E;
                    const float gain = 0.25f * static_cast<float>(K - j);
                    const float* wrow = h_w.data() + static_cast<size_t>(target_e * H);
                    for (int h = 0; h < H; ++h) {
                        row[h] = gqa_bf16_round(row[h] + gain * wrow[h]);
                    }
                }
                std::vector<float> logits(E);
                for (int e = 0; e < E; ++e) {
                    double dot = static_cast<double>(h_bias[static_cast<size_t>(e)]);
                    const float* wrow = h_w.data() + static_cast<size_t>(e * H);
                    for (int h = 0; h < H; ++h) {
                        dot += static_cast<double>(row[h]) * static_cast<double>(wrow[h]);
                    }
                    logits[static_cast<size_t>(e)] = static_cast<float>(dot);
                }
                std::sort(logits.begin(), logits.end(), std::greater<float>());
                if ((logits[K - 1] - logits[K]) >= 0.25f) {
                    break;
                }
            }
        }

        DevBuf<uint16_t> d_x(h_x.size());
        DevBuf<int32_t> d_ids(static_cast<size_t>(M * K));
        DevBuf<float> d_weights(static_cast<size_t>(M * K));
        d_x.upload(f32_to_bf16_vec(h_x), stream);

        for (const auto& tc : cases) {
            std::vector<int32_t> ref_ids(static_cast<size_t>(M * K), -1);
            std::vector<float> ref_w(static_cast<size_t>(M * K), 0.0f);
            moe_router_cpu(
                h_x.data(),
                h_w.data(),
                tc.use_bias ? h_bias.data() : nullptr,
                tc.use_corr ? h_corr.data() : nullptr,
                ref_ids.data(),
                ref_w.data(),
                M, H, E, K,
                tc.kind,
                tc.norm_topk,
                tc.scale);

            d_ids.zero(stream);
            d_weights.zero(stream);

            MoeRouterParams p{};
            p.x = d_x.bf16();
            p.weight = d_w.bf16();
            p.bias = tc.use_bias ? d_bias.bf16() : nullptr;
            p.e_score_correction_bias = tc.use_corr ? d_corr.ptr : nullptr;
            p.topk_ids = d_ids.ptr;
            p.topk_weights = d_weights.ptr;
            p.num_tokens = M;
            p.hidden_size = H;
            p.num_experts = E;
            p.top_k = K;
            p.kind = tc.kind;
            p.norm_topk_prob = tc.norm_topk;
            p.routed_scaling_factor = tc.scale;
            p.workspace = d_ws.ptr;
            p.workspace_bytes = ws_bytes;
            launch_moe_router_topk(blas, p, stream);

            const auto got_ids = d_ids.download(stream);
            const auto got_w = d_weights.download(stream);

            const std::string tag = std::string(tc.name) + " M=" + std::to_string(M);
            size_t id_mismatches = 0;
            for (size_t i = 0; i < ref_ids.size(); ++i) {
                if (got_ids[i] != ref_ids[i]) {
                    ++id_mismatches;
                }
            }
            expect(id_mismatches == 0,
                   tag + " topk_ids mismatches=" + std::to_string(id_mismatches));
            check_parity_f32(got_w, ref_w, tag + " topk_weights", 2e-2f, 0.9995);
        }
    }
}

// ============================================================================
// 6. launch_mxfp4_moe (M=1/4/16/64/128, Interleaved OaiClampedSwiGLU & SplitHalf SiLU)
// ============================================================================
void fill_random_mxfp4_weights(std::vector<uint8_t>& blocks,
                               std::vector<uint8_t>& scales,
                               std::mt19937& rng,
                               uint8_t min_exp,
                               uint8_t max_exp) {
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(static_cast<int>(min_exp), static_cast<int>(max_exp));
    for (uint8_t& b : blocks) {
        b = static_cast<uint8_t>(byte_dist(rng));
    }
    for (uint8_t& s : scales) {
        s = static_cast<uint8_t>(exp_dist(rng));
    }
}

void run_mxfp4_moe_case(cudaStream_t stream,
                        std::mt19937& rng,
                        int M,
                        int E,
                        int K,
                        int H,
                        int I,
                        Mxfp4GluKind glu_kind,
                        Mxfp4GateUpLayout layout,
                        float alpha,
                        float limit,
                        float up_offset,
                        bool with_bias,
                        bool fuse_residual,
                        bool skew_dense_buckets,
                        const std::string& tag) {
    const size_t two_I = static_cast<size_t>(2 * I);
    const size_t h_blk = static_cast<size_t>(H / kMxfp4BlockSize);
    const size_t i_blk = static_cast<size_t>(I / kMxfp4BlockSize);

    std::vector<uint8_t> h_gu_b(static_cast<size_t>(E) * two_I * h_blk * kMxfp4BytesPerBlock);
    std::vector<uint8_t> h_gu_s(static_cast<size_t>(E) * two_I * h_blk);
    std::vector<uint8_t> h_dn_b(static_cast<size_t>(E) * static_cast<size_t>(H) * i_blk * kMxfp4BytesPerBlock);
    std::vector<uint8_t> h_dn_s(static_cast<size_t>(E) * static_cast<size_t>(H) * i_blk);
    // Keep UE8M0 exponents modest so dot products stay well inside BF16 range;
    // slightly larger exponents on gate_up exercise the +/-7.0 OaiClampedSwiGLU clamp.
    const uint8_t gu_max_exp = (H >= 2048) ? 120u : 123u;
    const uint8_t gu_min_exp = static_cast<uint8_t>(gu_max_exp - 3u);
    const uint8_t dn_max_exp = (I >= 2048) ? 120u : 122u;
    const uint8_t dn_min_exp = static_cast<uint8_t>(dn_max_exp - 3u);
    fill_random_mxfp4_weights(h_gu_b, h_gu_s, rng, gu_min_exp, gu_max_exp);
    fill_random_mxfp4_weights(h_dn_b, h_dn_s, rng, dn_min_exp, dn_max_exp);

    // Boost a few gate_up rows in OaiClampedSwiGLU mode so clamping at +/-limit is exercised.
    if (glu_kind == Mxfp4GluKind::OaiClampedSwiGLU && limit > 0.0f) {
        const size_t boost_rows = std::min<size_t>(4u, two_I);
        for (int e = 0; e < std::min(E, 4); ++e) {
            for (size_t r = 0; r < boost_rows; ++r) {
                for (size_t b = 0; b < h_blk; ++b) {
                    h_gu_s[(static_cast<size_t>(e) * two_I + r) * h_blk + b] =
                        static_cast<uint8_t>(gu_max_exp + 2u);
                }
            }
        }
    }

    const auto h_x = make_rand_bf16_f32(static_cast<size_t>(M * H), rng, 0.6f);
    const auto h_res0 = make_rand_bf16_f32(static_cast<size_t>(M * H), rng, 0.5f);
    const auto h_gu_bias = make_rand_bf16_f32(static_cast<size_t>(E) * two_I, rng, 0.3f);
    const auto h_dn_bias = make_rand_bf16_f32(static_cast<size_t>(E) * static_cast<size_t>(H), rng, 0.3f);

    std::vector<int32_t> h_ids(static_cast<size_t>(M * K));
    std::vector<float> h_w(static_cast<size_t>(M * K));
    std::uniform_real_distribution<float> wdist(0.2f, 1.0f);
    for (int t = 0; t < M; ++t) {
        std::vector<int32_t> picked;
        picked.reserve(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
            int32_t eid = 0;
            if (skew_dense_buckets && (t % 4) != 3) {
                // Concentrate 75% of tokens onto experts [0..min(E,8)-1] to exercise
                // dense Tensor Core buckets (count > 8) alongside sparse buckets.
                const int hot_pool = std::max(K, std::min(E, 8));
                eid = (t * 3 + k) % hot_pool;
            } else {
                eid = static_cast<int32_t>((t * 17 + k * 29 + 5) % E);
            }
            while (std::find(picked.begin(), picked.end(), eid) != picked.end()) {
                eid = (eid + 1) % E;
            }
            picked.push_back(eid);
            h_ids[static_cast<size_t>(t * K + k)] = eid;
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float w = wdist(rng);
            h_w[static_cast<size_t>(t * K + k)] = w;
            wsum += w;
        }
        for (int k = 0; k < K; ++k) {
            h_w[static_cast<size_t>(t * K + k)] /= wsum;
        }
    }

    std::vector<float> ref_out = fuse_residual ? h_res0 : std::vector<float>(static_cast<size_t>(M * H), 0.0f);
    mxfp4_moe_cpu(
        h_x.data(),
        ref_out.data(),
        fuse_residual,
        h_ids.data(),
        h_w.data(),
        h_gu_b.data(),
        h_gu_s.data(),
        with_bias ? h_gu_bias.data() : nullptr,
        h_dn_b.data(),
        h_dn_s.data(),
        with_bias ? h_dn_bias.data() : nullptr,
        M, K, E, H, I,
        glu_kind, layout, alpha, limit, up_offset);

    DevBuf<uint16_t> d_x(h_x.size()), d_out(h_res0.size());
    DevBuf<int32_t> d_ids(h_ids.size());
    DevBuf<float> d_w(h_w.size());
    DevBuf<uint8_t> d_gu_b(h_gu_b.size()), d_gu_s(h_gu_s.size());
    DevBuf<uint8_t> d_dn_b(h_dn_b.size()), d_dn_s(h_dn_s.size());
    DevBuf<uint16_t> d_gu_bias(with_bias ? h_gu_bias.size() : 0u);
    DevBuf<uint16_t> d_dn_bias(with_bias ? h_dn_bias.size() : 0u);

    const size_t ws_bytes = mxfp4_moe_workspace_bytes(M, K, H, I, E);
    DevBuf<uint8_t> d_ws(ws_bytes);

    d_x.upload(f32_to_bf16_vec(h_x), stream);
    if (fuse_residual) {
        d_out.upload(f32_to_bf16_vec(h_res0), stream);
    } else {
        d_out.fill_byte(0x5A, stream);
    }
    d_ids.upload(h_ids, stream);
    d_w.upload(h_w, stream);
    d_gu_b.upload(h_gu_b, stream);
    d_gu_s.upload(h_gu_s, stream);
    d_dn_b.upload(h_dn_b, stream);
    d_dn_s.upload(h_dn_s, stream);
    if (with_bias) {
        d_gu_bias.upload(f32_to_bf16_vec(h_gu_bias), stream);
        d_dn_bias.upload(f32_to_bf16_vec(h_dn_bias), stream);
    }
    d_ws.zero(stream);

    Mxfp4MoeParams p{};
    p.x_bf16 = d_x.bf16();
    p.out_or_residual_bf16 = d_out.bf16();
    p.fuse_residual_add = fuse_residual;
    p.topk_ids = d_ids.ptr;
    p.topk_weights = d_w.ptr;
    p.weights.gate_up_blocks = d_gu_b.ptr;
    p.weights.gate_up_scales = d_gu_s.ptr;
    p.weights.gate_up_bias = with_bias ? d_gu_bias.bf16() : nullptr;
    p.weights.down_blocks = d_dn_b.ptr;
    p.weights.down_scales = d_dn_s.ptr;
    p.weights.down_bias = with_bias ? d_dn_bias.bf16() : nullptr;
    p.weights.num_experts = E;
    p.weights.hidden_size = H;
    p.weights.intermediate_size = I;
    p.num_tokens = M;
    p.top_k = K;
    p.glu_kind = glu_kind;
    p.gate_up_layout = layout;
    p.swiglu_alpha = alpha;
    p.swiglu_limit = limit;
    p.up_offset = up_offset;
    p.workspace = d_ws.ptr;
    p.workspace_bytes = ws_bytes;
    launch_mxfp4_moe(p, stream);

    float ref_max = 0.0f;
    for (float v : ref_out) ref_max = std::max(ref_max, std::fabs(v));
    const float tol = std::max(6e-2f, 0.03f * ref_max);
    check_parity(d_out.download(stream), ref_out, tag, tol, 0.999);
}

void run_mxfp4_moe_post_rmsnorm_parity_case(cudaStream_t stream,
                                            std::mt19937& rng,
                                            int M,
                                            int E,
                                            int K,
                                            int H,
                                            int I,
                                            bool skew_dense_buckets,
                                            bool alias_x_and_norm_out,
                                            const std::string& tag) {
    const size_t two_I = static_cast<size_t>(2 * I);
    const size_t h_blk = static_cast<size_t>(H / kMxfp4BlockSize);
    const size_t i_blk = static_cast<size_t>(I / kMxfp4BlockSize);

    std::vector<uint8_t> h_gu_b(static_cast<size_t>(E) * two_I * h_blk * kMxfp4BytesPerBlock);
    std::vector<uint8_t> h_gu_s(static_cast<size_t>(E) * two_I * h_blk);
    std::vector<uint8_t> h_dn_b(static_cast<size_t>(E) * static_cast<size_t>(H) * i_blk * kMxfp4BytesPerBlock);
    std::vector<uint8_t> h_dn_s(static_cast<size_t>(E) * static_cast<size_t>(H) * i_blk);
    const uint8_t gu_max_exp = (H >= 2048) ? 120u : 123u;
    const uint8_t gu_min_exp = static_cast<uint8_t>(gu_max_exp - 3u);
    const uint8_t dn_max_exp = (I >= 2048) ? 120u : 122u;
    const uint8_t dn_min_exp = static_cast<uint8_t>(dn_max_exp - 3u);
    fill_random_mxfp4_weights(h_gu_b, h_gu_s, rng, gu_min_exp, gu_max_exp);
    fill_random_mxfp4_weights(h_dn_b, h_dn_s, rng, dn_min_exp, dn_max_exp);

    const auto h_x = make_rand_bf16_f32(static_cast<size_t>(M * H), rng, 0.6f);
    const auto h_res0 = make_rand_bf16_f32(static_cast<size_t>(M * H), rng, 0.5f);
    const auto h_gu_bias = make_rand_bf16_f32(static_cast<size_t>(E) * two_I, rng, 0.3f);
    const auto h_dn_bias = make_rand_bf16_f32(static_cast<size_t>(E) * static_cast<size_t>(H), rng, 0.3f);
    const auto h_norm_w = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.4f);

    std::vector<int32_t> h_ids(static_cast<size_t>(M * K));
    std::vector<float> h_w(static_cast<size_t>(M * K));
    std::uniform_real_distribution<float> wdist(0.2f, 1.0f);
    for (int t = 0; t < M; ++t) {
        std::vector<int32_t> picked;
        picked.reserve(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
            int32_t eid = 0;
            if (skew_dense_buckets && (t % 4) != 3) {
                const int hot_pool = std::max(K, std::min(E, 8));
                eid = (t * 3 + k) % hot_pool;
            } else {
                eid = static_cast<int32_t>((t * 17 + k * 29 + 5) % E);
            }
            while (std::find(picked.begin(), picked.end(), eid) != picked.end()) {
                eid = (eid + 1) % E;
            }
            picked.push_back(eid);
            h_ids[static_cast<size_t>(t * K + k)] = eid;
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float w = wdist(rng);
            h_w[static_cast<size_t>(t * K + k)] = w;
            wsum += w;
        }
        for (int k = 0; k < K; ++k) {
            h_w[static_cast<size_t>(t * K + k)] /= wsum;
        }
    }

    const auto h_x_bf16 = f32_to_bf16_vec(h_x);
    const auto h_res0_bf16 = f32_to_bf16_vec(h_res0);

    DevBuf<uint16_t> d_x_sep(h_x.size()), d_x_fused(h_x.size());
    DevBuf<uint16_t> d_out_sep(h_res0.size()), d_out_fused(h_res0.size());
    DevBuf<uint16_t> d_norm_sep(h_res0.size()), d_norm_fused(h_res0.size());
    DevBuf<uint16_t> d_norm_w(static_cast<size_t>(H));
    DevBuf<int32_t> d_ids(h_ids.size());
    DevBuf<float> d_w(h_w.size());
    DevBuf<uint8_t> d_gu_b(h_gu_b.size()), d_gu_s(h_gu_s.size());
    DevBuf<uint8_t> d_dn_b(h_dn_b.size()), d_dn_s(h_dn_s.size());
    DevBuf<uint16_t> d_gu_bias(h_gu_bias.size()), d_dn_bias(h_dn_bias.size());

    const size_t ws_bytes = mxfp4_moe_workspace_bytes(M, K, H, I, E);
    DevBuf<uint8_t> d_ws(ws_bytes);

    d_x_sep.upload(h_x_bf16, stream);
    d_x_fused.upload(h_x_bf16, stream);
    d_out_sep.upload(h_res0_bf16, stream);
    d_out_fused.upload(h_res0_bf16, stream);
    d_norm_sep.fill_byte(0x5A, stream);
    d_norm_fused.fill_byte(0xA5, stream);
    d_norm_w.upload(f32_to_bf16_vec(h_norm_w), stream);
    d_ids.upload(h_ids, stream);
    d_w.upload(h_w, stream);
    d_gu_b.upload(h_gu_b, stream);
    d_gu_s.upload(h_gu_s, stream);
    d_dn_b.upload(h_dn_b, stream);
    d_dn_s.upload(h_dn_s, stream);
    d_gu_bias.upload(f32_to_bf16_vec(h_gu_bias), stream);
    d_dn_bias.upload(f32_to_bf16_vec(h_dn_bias), stream);
    d_ws.zero(stream);

    // Reference GPU path: separate launch_mxfp4_moe + launch_gqa_rmsnorm.
    Mxfp4MoeParams sep_p{};
    sep_p.x_bf16 = d_x_sep.bf16();
    sep_p.out_or_residual_bf16 = d_out_sep.bf16();
    sep_p.fuse_residual_add = true;
    sep_p.topk_ids = d_ids.ptr;
    sep_p.topk_weights = d_w.ptr;
    sep_p.weights.gate_up_blocks = d_gu_b.ptr;
    sep_p.weights.gate_up_scales = d_gu_s.ptr;
    sep_p.weights.gate_up_bias = d_gu_bias.bf16();
    sep_p.weights.down_blocks = d_dn_b.ptr;
    sep_p.weights.down_scales = d_dn_s.ptr;
    sep_p.weights.down_bias = d_dn_bias.bf16();
    sep_p.weights.num_experts = E;
    sep_p.weights.hidden_size = H;
    sep_p.weights.intermediate_size = I;
    sep_p.num_tokens = M;
    sep_p.top_k = K;
    sep_p.glu_kind = Mxfp4GluKind::OaiClampedSwiGLU;
    sep_p.gate_up_layout = Mxfp4GateUpLayout::Interleaved;
    sep_p.swiglu_alpha = GptOssConfig::kSwigluAlpha;
    sep_p.swiglu_limit = GptOssConfig::kSwigluLimit;
    sep_p.up_offset = 1.0f;
    sep_p.workspace = d_ws.ptr;
    sep_p.workspace_bytes = ws_bytes;
    sep_p.pdl_wait = false;
    sep_p.pdl_trigger = true;
    launch_mxfp4_moe(sep_p, stream);

    GqaRmsNormParams rn{};
    rn.x = d_out_sep.bf16();
    rn.weight = d_norm_w.bf16();
    rn.out = d_norm_sep.bf16();
    rn.num_tokens = M;
    rn.hidden_size = H;
    rn.eps = GptOssConfig::kRmsNormEps;
    rn.add_unit_offset = false;
    rn.pdl_wait = true;
    rn.pdl_trigger = false;
    launch_gqa_rmsnorm(rn, stream);

    // Fused GPU path: launch_mxfp4_moe with fused post_rmsnorm epilogue.
    d_ws.zero(stream);
    Mxfp4MoeParams fused_p = sep_p;
    fused_p.x_bf16 = d_x_fused.bf16();
    fused_p.out_or_residual_bf16 = d_out_fused.bf16();
    fused_p.post_rmsnorm_weight = d_norm_w.bf16();
    fused_p.post_rmsnorm_out = alias_x_and_norm_out ? d_x_fused.bf16() : d_norm_fused.bf16();
    fused_p.post_rmsnorm_eps = GptOssConfig::kRmsNormEps;
    fused_p.post_rmsnorm_add_unit_offset = false;
    fused_p.pdl_trigger = true;
    launch_mxfp4_moe(fused_p, stream);

    const auto got_out_sep = d_out_sep.download(stream);
    const auto got_out_fused = d_out_fused.download(stream);
    const auto got_norm_sep = d_norm_sep.download(stream);
    const auto got_norm_fused =
        alias_x_and_norm_out ? d_x_fused.download(stream) : d_norm_fused.download(stream);

    check_parity(got_out_fused, bf16_to_f32_vec(got_out_sep), tag + " out_or_residual", 1e-4f, 0.999999);
    check_parity(got_norm_fused, bf16_to_f32_vec(got_norm_sep), tag + " post_rmsnorm_out", 2e-2f, 0.9999);
}

void test_mxfp4_moe_gpu(cudaStream_t stream) {
    std::cout << "[6/6] launch_mxfp4_moe (M=1/4/16/64/128, Interleaved/SplitHalf, bias/residual, post_rmsnorm)...\n";
    std::mt19937 rng(6006u);

    // 6a. Full M sweep {1, 4, 16, 64, 128} across E=32, H=256, I=256:
    //     exercises M=1 zero-sort GEMV, sparse count<=8 buckets, dense count>8
    //     Tensor Core MMA buckets, FP32 partials (M<=64), and BF16 partials (M=128).
    for (int M : {1, 4, 16, 64, 128}) {
        const bool skew = (M >= 16);
        run_mxfp4_moe_case(
            stream, rng, M, /*E=*/32, /*K=*/4, /*H=*/256, /*I=*/256,
            Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
            GptOssConfig::kSwigluAlpha, GptOssConfig::kSwigluLimit, 1.0f,
            /*with_bias=*/true, /*fuse_residual=*/true, skew,
            "mxfp4_moe_oai_bias_res M=" + std::to_string(M));

        run_mxfp4_moe_case(
            stream, rng, M, /*E=*/32, /*K=*/4, /*H=*/256, /*I=*/256,
            Mxfp4GluKind::SiLU, Mxfp4GateUpLayout::SplitHalf,
            1.0f, 0.0f, 0.0f,
            /*with_bias=*/false, /*fuse_residual=*/false, skew,
            "mxfp4_moe_splithalf_silu M=" + std::to_string(M));
    }

    // 6b. Full 128-expert range check (M=16, E=128, H=256, I=256) without bias & without residual,
    //     plus bias-only without residual.
    run_mxfp4_moe_case(
        stream, rng, /*M=*/16, /*E=*/128, /*K=*/4, /*H=*/256, /*I=*/256,
        Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
        GptOssConfig::kSwigluAlpha, GptOssConfig::kSwigluLimit, 1.0f,
        /*with_bias=*/false, /*fuse_residual=*/true, /*skew=*/false,
        "mxfp4_moe_e128_nobias_res");

    run_mxfp4_moe_case(
        stream, rng, /*M=*/16, /*E=*/128, /*K=*/4, /*H=*/256, /*I=*/256,
        Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
        GptOssConfig::kSwigluAlpha, GptOssConfig::kSwigluLimit, 1.0f,
        /*with_bias=*/true, /*fuse_residual=*/false, /*skew=*/true,
        "mxfp4_moe_e128_bias_nores");

    // 6c. Production gpt-oss hidden/intermediate shape (H=2880, I=2880) on both M=1 and M=16.
    run_mxfp4_moe_case(
        stream, rng, /*M=*/1, /*E=*/8, /*K=*/4,
        static_cast<int>(GptOssConfig::kHiddenSize),
        static_cast<int>(GptOssConfig::kIntermediateSize),
        Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
        GptOssConfig::kSwigluAlpha, GptOssConfig::kSwigluLimit, 1.0f,
        /*with_bias=*/true, /*fuse_residual=*/true, /*skew=*/false,
        "mxfp4_moe_2880 M=1");

    run_mxfp4_moe_case(
        stream, rng, /*M=*/16, /*E=*/8, /*K=*/4,
        static_cast<int>(GptOssConfig::kHiddenSize),
        static_cast<int>(GptOssConfig::kIntermediateSize),
        Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
        GptOssConfig::kSwigluAlpha, GptOssConfig::kSwigluLimit, 1.0f,
        /*with_bias=*/true, /*fuse_residual=*/true, /*skew=*/true,
        "mxfp4_moe_2880 M=16");

    // 6d. Fused post_rmsnorm epilogue GPU parity vs separate launch_mxfp4_moe + launch_gqa_rmsnorm
    //     on M=1 and M=16 (H=2880, I=2880, fuse_residual_add=true), covering both separate output
    //     buffers and in-place x_bf16 == post_rmsnorm_out aliasing used by GptOssEngine.
    run_mxfp4_moe_post_rmsnorm_parity_case(
        stream, rng, /*M=*/1, /*E=*/8, /*K=*/4,
        static_cast<int>(GptOssConfig::kHiddenSize),
        static_cast<int>(GptOssConfig::kIntermediateSize),
        /*skew_dense_buckets=*/false, /*alias_x_and_norm_out=*/false,
        "mxfp4_moe_post_rmsnorm_2880 M=1");

    run_mxfp4_moe_post_rmsnorm_parity_case(
        stream, rng, /*M=*/1, /*E=*/8, /*K=*/4,
        static_cast<int>(GptOssConfig::kHiddenSize),
        static_cast<int>(GptOssConfig::kIntermediateSize),
        /*skew_dense_buckets=*/false, /*alias_x_and_norm_out=*/true,
        "mxfp4_moe_post_rmsnorm_2880_alias M=1");

    run_mxfp4_moe_post_rmsnorm_parity_case(
        stream, rng, /*M=*/16, /*E=*/8, /*K=*/4,
        static_cast<int>(GptOssConfig::kHiddenSize),
        static_cast<int>(GptOssConfig::kIntermediateSize),
        /*skew_dense_buckets=*/true, /*alias_x_and_norm_out=*/false,
        "mxfp4_moe_post_rmsnorm_2880 M=16");

    run_mxfp4_moe_post_rmsnorm_parity_case(
        stream, rng, /*M=*/16, /*E=*/8, /*K=*/4,
        static_cast<int>(GptOssConfig::kHiddenSize),
        static_cast<int>(GptOssConfig::kIntermediateSize),
        /*skew_dense_buckets=*/true, /*alias_x_and_norm_out=*/true,
        "mxfp4_moe_post_rmsnorm_2880_alias M=16");
}

// ============================================================================
// 7. Optional Live Checkpoint Smoke Test (Weights + Prefill + Decode + Graph)
// ============================================================================
void test_live_checkpoint_smoke(const std::filesystem::path& model_dir) {
    std::cout << "[7/7] Live gpt-oss checkpoint smoke test: " << model_dir << "\n";

    GptOssEngineConfig cfg{};
    cfg.model_dir = model_dir.string();
    cfg.max_batch_size = 4;
    cfg.max_batched_tokens = 256;
    cfg.max_kv_pages = 16;
    cfg.max_kv_pages_explicit = true;
    cfg.max_swa_slots = 6;
    cfg.enable_cuda_graphs = true;
    cfg.cuda_graph_buckets.assign(1u, size_t{1});

    GptOssEngine eng(cfg);
    expect(eng.weights().is_loaded(), "live smoke: GptOssWeights must be loaded");
    expect(eng.weights().layers.size() == eng.config().shape.num_layers,
           "live smoke: loaded layer count mismatch");
    expect(eng.weights().embed_tokens != nullptr && eng.weights().lm_head != nullptr,
           "live smoke: embed_tokens / lm_head null");
    std::cout << "  " << eng.cold_start_profile().format_text() << "\n";

    cudaStream_t stream = eng.primary_stream();
    const GptOssDecodeGraphIO& io = eng.decode_graph_io();
    const int max_pages = static_cast<int>(io.max_pages);
    expect(max_pages > 0, "live smoke: decode_graph_io().max_pages > 0");

    // Short valid Harmony prompt token sequence.
    const std::vector<int32_t> prompt = {
        GptOssConfig::kStartTokenId,
        1428, // "user"
        GptOssConfig::kMessageTokenId,
        16, 10, 17, 28,
        GptOssConfig::kEndTokenId,
        GptOssConfig::kStartTokenId,
        173781, // "assistant"
    };
    const int plen = static_cast<int>(prompt.size());
    constexpr int kDecodeSteps = 8;

    DevBuf<int32_t> d_tok(static_cast<size_t>(plen));
    DevBuf<int32_t> d_pos(static_cast<size_t>(plen));
    DevBuf<int32_t> d_seq(static_cast<size_t>(plen));
    DevBuf<int32_t> d_swa(1);
    DevBuf<int32_t> d_cu(2);
    DevBuf<int32_t> d_slen(1);
    DevBuf<int32_t> d_bt(static_cast<size_t>(max_pages));
    DevBuf<int32_t> d_out_tok(1);

    auto run_prefill_into = [&](int32_t swa_slot, int32_t kv_page) -> int32_t {
        std::vector<int32_t> h_pos(static_cast<size_t>(plen));
        std::iota(h_pos.begin(), h_pos.end(), 0);
        std::vector<int32_t> h_seq(static_cast<size_t>(plen), 0);
        std::vector<int32_t> h_cu = {0, plen};
        std::vector<int32_t> h_bt(static_cast<size_t>(max_pages), kv_page);

        d_tok.upload(prompt, stream);
        d_pos.upload(h_pos, stream);
        d_seq.upload(h_seq, stream);
        d_swa.upload({swa_slot}, stream);
        d_cu.upload(h_cu, stream);
        d_slen.upload({plen}, stream);
        d_bt.upload(h_bt, stream);

        GptOssForwardInputs in{};
        in.token_ids = d_tok.ptr;
        in.positions = d_pos.ptr;
        in.seq_ids = d_seq.ptr;
        in.swa_slot_ids = d_swa.ptr;
        in.cu_seqlens_q = d_cu.ptr;
        in.seq_lens = d_slen.ptr;
        in.block_table = d_bt.ptr;
        in.num_seqs = 1;
        in.total_tokens = plen;
        in.max_pages = max_pages;
        in.max_kv_len = plen;
        in.num_emit_seqs = 1;
        in.sampling.greedy = true;

        eng.forward_prefill(in, /*logits_out=*/nullptr, d_out_tok.ptr, stream);
        return d_out_tok.download(stream)[0];
    };

    // Pass A: Prefill + eager greedy decode on SWA slot 0 / KV page 0.
    std::vector<int32_t> eager_tokens;
    eager_tokens.reserve(static_cast<size_t>(kDecodeSteps + 1));
    int32_t tok = run_prefill_into(/*swa_slot=*/0, /*kv_page=*/0);
    expect(tok >= 0 && static_cast<size_t>(tok) < kGptOssVocabSize,
           "live smoke: eager prefill emitted out-of-vocab token");
    eager_tokens.push_back(tok);

    for (int step = 0; step < kDecodeSteps; ++step) {
        const int32_t pos = plen + step;
        const int32_t slen = pos + 1;
        std::vector<int32_t> h_bt(static_cast<size_t>(max_pages), 0);
        CUDA_OK(cudaMemcpyAsync(d_tok.ptr, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_pos.ptr, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const int32_t seq0 = 0;
        const int32_t swa0 = 0;
        const std::array<int32_t, 2> cu1 = {0, 1};
        CUDA_OK(cudaMemcpyAsync(d_seq.ptr, &seq0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_swa.ptr, &swa0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_cu.ptr, cu1.data(), 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_slen.ptr, &slen, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        d_bt.upload(h_bt, stream);

        GptOssForwardInputs in{};
        in.token_ids = d_tok.ptr;
        in.positions = d_pos.ptr;
        in.seq_ids = d_seq.ptr;
        in.swa_slot_ids = d_swa.ptr;
        in.cu_seqlens_q = d_cu.ptr;
        in.seq_lens = d_slen.ptr;
        in.block_table = d_bt.ptr;
        in.num_seqs = 1;
        in.total_tokens = 1;
        in.max_pages = max_pages;
        in.max_kv_len = slen;
        in.num_emit_seqs = 1;
        in.sampling.greedy = true;

        eng.forward_decode(in, /*logits_out=*/nullptr, d_out_tok.ptr, stream);
        tok = d_out_tok.download(stream)[0];
        expect(tok >= 0 && static_cast<size_t>(tok) < kGptOssVocabSize,
               "live smoke: eager decode emitted out-of-vocab token");
        eager_tokens.push_back(tok);
    }

    // Pass B: Prefill + CUDA Graph B=1 greedy decode on SWA slot 1 / KV page 1.
    // Stage throwaway slot 2 / page 2 before capture so slot 1 / page 1 remain untouched.
    {
        const int32_t cap_tok = 16;
        const int32_t cap_pos = 0;
        const int32_t cap_seq = 0;
        const int32_t cap_swa = 2;
        const int32_t cap_len = 1;
        std::vector<int32_t> cap_bt(static_cast<size_t>(max_pages), 2);
        CUDA_OK(cudaMemcpyAsync(io.token_ids, &cap_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.positions, &cap_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.seq_ids, &cap_seq, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.swa_slot_ids, &cap_swa, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.seq_lens, &cap_len, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.block_table, cap_bt.data(),
                                static_cast<size_t>(max_pages) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        expect(eng.capture_decode_graph(1, /*topk_mode=*/false),
               "live smoke: capture_decode_graph(1) failed");
        expect(eng.has_decode_graph(1, /*topk_mode=*/false),
               "live smoke: has_decode_graph(1) must be true");
    }

    std::vector<int32_t> graph_tokens;
    graph_tokens.reserve(static_cast<size_t>(kDecodeSteps + 1));
    int32_t gtok = run_prefill_into(/*swa_slot=*/1, /*kv_page=*/1);
    graph_tokens.push_back(gtok);

    std::vector<int32_t> graph_bt(static_cast<size_t>(max_pages), 1);
    for (int step = 0; step < kDecodeSteps; ++step) {
        const int32_t pos = plen + step;
        const int32_t slen = pos + 1;
        const int32_t seq0 = 0;
        const int32_t swa1 = 1;
        CUDA_OK(cudaMemcpyAsync(io.token_ids, &gtok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.positions, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.seq_ids, &seq0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.swa_slot_ids, &swa1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.seq_lens, &slen, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(io.block_table, graph_bt.data(),
                                static_cast<size_t>(max_pages) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
        eng.launch_decode_graph(1, /*topk_mode=*/false, stream);
        CUDA_OK(cudaMemcpyAsync(&gtok, io.out_token_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        graph_tokens.push_back(gtok);
    }

    size_t graph_mismatches = 0;
    for (size_t i = 0; i < eager_tokens.size(); ++i) {
        if (eager_tokens[i] != graph_tokens[i]) {
            ++graph_mismatches;
            std::cerr << "  [live smoke] step " << i << " eager=" << eager_tokens[i]
                      << " graph=" << graph_tokens[i] << "\n";
        }
    }
    expect(graph_mismatches == 0,
           "live smoke: CUDA Graph decode parity mismatches=" + std::to_string(graph_mismatches));
}

} // namespace

int main(int argc, char** argv) {
    try {
        {
            cudaStream_t stream = nullptr;
            CUDA_OK(cudaStreamCreate(&stream));

            cublasHandle_t blas = nullptr;
            CUBLAS_OK(cublasCreate(&blas));
            CUBLAS_OK(cublasSetStream(blas, stream));

            test_residual_add_rmsnorm_gpu(stream);
            test_qkv_prep_and_swa_commit_gpu(stream);
            test_gqa_decode_gpu(stream);
            test_gqa_prefill_gpu(stream);
            test_moe_router_topk_gpu(blas, stream);
            test_mxfp4_moe_gpu(stream);

            CUDA_OK(cudaStreamSynchronize(stream));
            CUBLAS_OK(cublasDestroy(blas));
            CUDA_OK(cudaStreamDestroy(stream));
        }

        // Optional live checkpoint smoke test when argv[1] or Q4_GPTOSS_MODEL_DIR is valid.
        std::filesystem::path model_dir;
        if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
            model_dir = std::filesystem::path(argv[1]);
        } else if (const char* env_dir = std::getenv("Q4_GPTOSS_MODEL_DIR");
                   env_dir != nullptr && env_dir[0] != '\0') {
            model_dir = std::filesystem::path(env_dir);
        }
        std::error_code ec;
        if (!model_dir.empty() &&
            std::filesystem::exists(model_dir / "config.json", ec) &&
            std::filesystem::exists(model_dir / "model.safetensors.index.json", ec)) {
            test_live_checkpoint_smoke(model_dir);
        } else {
            std::cout << "[SKIP] Live gpt-oss checkpoint smoke test "
                         "(pass valid model_dir as argv[1] or set Q4_GPTOSS_MODEL_DIR)\n";
        }

        if (g_failures != 0) {
            std::cerr << "[engine_gptoss_gpu_test] FAILED with " << g_failures << " failure(s).\n";
            return 1;
        }
        std::cout << "[PASS] engine_gptoss_gpu_test\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] engine_gptoss_gpu_test exception: " << ex.what() << "\n";
        return 1;
    }
}
