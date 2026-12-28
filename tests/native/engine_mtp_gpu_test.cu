#define Q4_ENGINE_IMPL_FUSED_STATE_COPY_KERNELS 1
#include "engine/models/qwen4/engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace q4::engine {
// Forward-declared ABI-matched launchers from gemm.cu and sampler.cu
// (avoids weights.hpp <-> hc.hpp symbol collisions).
void launch_lm_head_greedy_argmax_batched(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int32_t* out_token_ids,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms);

void launch_lm_head_topk_bf16_batched(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* out_vals,
    int32_t* out_ids,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    int top_k,
    cudaStream_t stream,
    int num_sms);

void launch_greedy_argmax_bf16(
    const __nv_bfloat16* logits,
    int32_t* out_token_ids,
    float* partial_vals,
    int32_t* partial_ids,
    int batch_size,
    int vocab_size,
    int blocks_per_row,
    cudaStream_t stream);

void launch_mtp_compact_topk_indices(
    const int32_t* src_indices,
    const int64_t* src_positions,
    const int32_t* row_indices,
    int32_t* dst_indices,
    int64_t* dst_positions,
    int num_rows,
    int topk_width,
    cudaStream_t stream);

void launch_sample_bf16_batched(
    const __nv_bfloat16* logits,
    int32_t* out_token_ids,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* uniform_us,
    int batch_size,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool allow_radix_fallback = true);

void launch_mtp_verify_stochastic_bf16(
    const __nv_bfloat16* logits,
    const int32_t* draft_tokens,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept,
    const double* u_sample,
    MtpVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int batch_stride = 0,
    bool allow_radix_fallback = true);

void launch_sample_from_topk_f32_batched(
    const float* topk_vals,
    const int32_t* topk_ids,
    int32_t* out_token_ids,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* uniform_us,
    int batch_size,
    int k_max,
    int vocab_size,
    cudaStream_t stream);

void launch_mtp_verify_stochastic_from_topk_f32(
    const float* topk_vals,
    const int32_t* topk_ids,
    const int32_t* draft_tokens,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept,
    const double* u_sample,
    MtpVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int k_max,
    int vocab_size,
    cudaStream_t stream,
    int batch_stride = 0);
} // namespace q4::engine

namespace {

int g_failures = 0;
std::size_t g_alloc_bytes = 0;
std::size_t g_peak_bytes = 0;
constexpr std::size_t kMaxVramBytes = 16ULL * 1024ULL * 1024ULL; // hard < 16 MiB cap

void check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::cerr << "[FAIL] CUDA error at line " << line << " (" << expr << "): "
                  << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

#define CHECK_CUDA(x) check_cuda((x), #x, __LINE__)

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

template <typename T>
struct GpuBuf {
    T* ptr = nullptr;
    std::size_t bytes = 0;

    explicit GpuBuf(std::size_t count) : bytes(count * sizeof(T)) {
        if (bytes == 0) return;
        if (g_alloc_bytes + bytes >= kMaxVramBytes) {
            std::cerr << "[FAIL] VRAM budget exceeded: " << (g_alloc_bytes + bytes)
                      << " >= " << kMaxVramBytes << " bytes\n";
            std::exit(1);
        }
        CHECK_CUDA(cudaMalloc(&ptr, bytes));
        g_alloc_bytes += bytes;
        g_peak_bytes = std::max(g_peak_bytes, g_alloc_bytes);
    }
    ~GpuBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            g_alloc_bytes -= bytes;
        }
    }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
};

int32_t cpu_lm_head_argmax_row(
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* w,
    int n,
    int k) {
    float best_val = -INFINITY;
    int32_t best_id = n;
    for (int row = 0; row < n; ++row) {
        float acc = 0.0f;
        const __nv_bfloat16* w_row = w + static_cast<std::size_t>(row) * k;
        for (int kk = 0; kk < k; ++kk) {
            acc = std::fma(__bfloat162float(x_row[kk]), __bfloat162float(w_row[kk]), acc);
        }
        const float logit = __bfloat162float(__float2bfloat16_rn(acc));
        if (logit > best_val || (logit == best_val && row < best_id)) {
            best_val = logit;
            best_id = row;
        }
    }
    return best_id;
}

// Replays mtp_verify_drafts_kernel 1,000x inside a CUDA Graph while overwriting
// the SAME fixed device buffers (draft_tokens, target_tokens, bonus_tokens)
// every iteration. Asserts 0 stale reads / 100% exact match.
void test_mtp_verify_greedy_graph_1000x(int batch_size, bool step_major, int iters) {
    constexpr int kDraftLen = 3;
    constexpr int kVocab = 248320;
    const int target_stride = step_major ? batch_size : 0;

    GpuBuf<int32_t> d_draft(static_cast<std::size_t>(batch_size) * kDraftLen);
    GpuBuf<int32_t> d_target(static_cast<std::size_t>(batch_size) * kDraftLen);
    GpuBuf<int32_t> d_bonus(static_cast<std::size_t>(batch_size));
    GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out(static_cast<std::size_t>(batch_size));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::vector<int32_t> h_draft(static_cast<std::size_t>(batch_size) * kDraftLen, 0);
    std::vector<int32_t> h_target(static_cast<std::size_t>(batch_size) * kDraftLen, 0);
    std::vector<int32_t> h_bonus(static_cast<std::size_t>(batch_size), 0);
    std::vector<q4::engine::MtpVerifyDeviceOutput> h_out(static_cast<std::size_t>(batch_size));

    CHECK_CUDA(cudaMemsetAsync(d_draft.ptr, 0, d_draft.bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(d_target.ptr, 0, d_target.bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(d_bonus.ptr, 0, d_bonus.bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    q4::engine::MtpVerifyParams vp{};
    vp.batch_size = batch_size;
    vp.draft_len = kDraftLen;
    vp.vocab_size = kVocab;
    vp.greedy = true;
    vp.draft_tokens = d_draft.ptr;
    vp.target_tokens = d_target.ptr;
    vp.bonus_tokens = d_bonus.ptr;
    vp.target_stride = target_stride;
    vp.out_results = d_out.ptr;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q4::engine::mtp_verify_drafts(vp, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    std::mt19937 rng(0xC0FFE000u + static_cast<uint32_t>(batch_size * 17 + (step_major ? 1 : 0)));
    int mismatches = 0;

    // Seed with comma-like duplicate patterns & flip accept lengths every iteration.
    for (int iter = 0; iter < iters; ++iter) {
        for (int b = 0; b < batch_size; ++b) {
            const int desired_acc = (iter + b) % (kDraftLen + 1);
            const int32_t base_tok = (iter % 3 == 0) ? 11 /* comma-like */ : static_cast<int32_t>(rng() % 50000u);
            for (int d = 0; d < kDraftLen; ++d) {
                const int32_t dtok = base_tok + d * 7 + (b & 3);
                const int32_t ttok = (d < desired_acc) ? dtok : (dtok + 1 + ((iter & 1) ? 11 : 3));
                h_draft[static_cast<std::size_t>(b) * kDraftLen + d] = dtok;
                if (step_major) {
                    h_target[static_cast<std::size_t>(d) * batch_size + b] = ttok;
                } else {
                    h_target[static_cast<std::size_t>(b) * kDraftLen + d] = ttok;
                }
            }
            h_bonus[static_cast<std::size_t>(b)] = 100000 + iter * 13 + b;
        }

        // Overwrite the SAME fixed device buffers used during graph capture.
        CHECK_CUDA(cudaMemcpyAsync(d_draft.ptr, h_draft.data(), d_draft.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_target.ptr, h_target.data(), d_target.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_bonus.ptr, h_bonus.data(), d_bonus.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (int b = 0; b < batch_size; ++b) {
            int32_t exp_acc = 0;
            while (exp_acc < kDraftLen) {
                const int32_t dt = h_draft[static_cast<std::size_t>(b) * kDraftLen + exp_acc];
                const int32_t tt = step_major
                    ? h_target[static_cast<std::size_t>(exp_acc) * batch_size + b]
                    : h_target[static_cast<std::size_t>(b) * kDraftLen + exp_acc];
                if (dt != tt) break;
                ++exp_acc;
            }
            const int32_t exp_emit = (exp_acc == kDraftLen)
                ? h_bonus[static_cast<std::size_t>(b)]
                : (step_major
                    ? h_target[static_cast<std::size_t>(exp_acc) * batch_size + b]
                    : h_target[static_cast<std::size_t>(b) * kDraftLen + exp_acc]);
            const auto& got = h_out[static_cast<std::size_t>(b)];
            bool ok = (got.drafted == kDraftLen) &&
                      (got.accepted == exp_acc) &&
                      (got.rejected == kDraftLen - exp_acc) &&
                      (got.needs_rollback == (exp_acc < kDraftLen ? 1 : 0)) &&
                      (got.emitted_token == exp_emit);
            for (int i = 0; i < exp_acc; ++i) {
                ok = ok && (got.committed_tokens[i] == h_draft[static_cast<std::size_t>(b) * kDraftLen + i]);
            }
            ok = ok && (got.committed_tokens[exp_acc] == exp_emit);
            if (!ok) {
                if (mismatches < 5) {
                    std::cerr << "[FAIL] verify greedy B=" << batch_size
                              << " stride=" << target_stride
                              << " iter=" << iter << " lane=" << b
                              << " got(acc=" << got.accepted << ",emit=" << got.emitted_token << ")"
                              << " exp(acc=" << exp_acc << ",emit=" << exp_emit << ")\n";
                }
                ++mismatches;
            }
        }
    }

    CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::cout << "[INFO] mtp_verify_drafts greedy CUDA Graph B=" << batch_size
              << " step_major=" << (step_major ? 1 : 0)
              << " iters=" << iters << " mismatches=" << mismatches << "\n";
    check_true(mismatches == 0, "mtp_verify_drafts greedy CUDA Graph had stale reads/mismatches");
}

// Replays stochastic mtp_verify_drafts_kernel inside a CUDA Graph over changing probs/uniforms.
void test_mtp_verify_stochastic_graph_200x() {
    constexpr int kBatch = 2;
    constexpr int kDraftLen = 3;
    constexpr int kVocab = 128;
    constexpr int kIters = 200;

    GpuBuf<int32_t> d_draft(kBatch * kDraftLen);
    GpuBuf<float> d_tp(kBatch * kDraftLen * kVocab);
    GpuBuf<float> d_dp(kBatch * kDraftLen * kVocab);
    GpuBuf<float> d_bp(kBatch * kVocab);
    GpuBuf<double> d_au(kBatch * kDraftLen);
    GpuBuf<double> d_ru(kBatch);
    GpuBuf<double> d_bu(kBatch);
    GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out(kBatch);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    q4::engine::MtpVerifyParams vp{};
    vp.batch_size = kBatch;
    vp.draft_len = kDraftLen;
    vp.vocab_size = kVocab;
    vp.greedy = false;
    vp.draft_tokens = d_draft.ptr;
    vp.target_probs = d_tp.ptr;
    vp.draft_probs = d_dp.ptr;
    vp.bonus_probs = d_bp.ptr;
    vp.accept_uniforms = d_au.ptr;
    vp.resample_uniforms = d_ru.ptr;
    vp.bonus_uniforms = d_bu.ptr;
    vp.out_results = d_out.ptr;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q4::engine::mtp_verify_drafts(vp, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    std::mt19937 rng(0x570C1234u);
    std::uniform_real_distribution<float> dist_w(0.01f, 1.0f);
    std::uniform_real_distribution<double> dist_u(0.0, 0.999999);

    std::vector<int32_t> h_draft(kBatch * kDraftLen);
    std::vector<float> h_tp(kBatch * kDraftLen * kVocab);
    std::vector<float> h_dp(kBatch * kDraftLen * kVocab);
    std::vector<float> h_bp(kBatch * kVocab);
    std::vector<double> h_au(kBatch * kDraftLen);
    std::vector<double> h_ru(kBatch);
    std::vector<double> h_bu(kBatch);
    std::vector<q4::engine::MtpVerifyDeviceOutput> h_out(kBatch);

    auto norm_row = [](float* row, int v, std::mt19937& g, std::uniform_real_distribution<float>& dw) {
        float s = 0.0f;
        for (int i = 0; i < v; ++i) {
            row[i] = dw(g);
            s += row[i];
        }
        for (int i = 0; i < v; ++i) row[i] /= s;
    };

    int mismatches = 0;
    for (int iter = 0; iter < kIters; ++iter) {
        for (int b = 0; b < kBatch; ++b) {
            for (int d = 0; d < kDraftLen; ++d) {
                h_draft[b * kDraftLen + d] = static_cast<int32_t>(rng() % kVocab);
                norm_row(&h_tp[(b * kDraftLen + d) * kVocab], kVocab, rng, dist_w);
                norm_row(&h_dp[(b * kDraftLen + d) * kVocab], kVocab, rng, dist_w);
                h_au[b * kDraftLen + d] = dist_u(rng);
            }
            norm_row(&h_bp[b * kVocab], kVocab, rng, dist_w);
            h_ru[b] = dist_u(rng);
            h_bu[b] = dist_u(rng);
        }

        CHECK_CUDA(cudaMemcpyAsync(d_draft.ptr, h_draft.data(), d_draft.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_tp.ptr, h_tp.data(), d_tp.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dp.ptr, h_dp.data(), d_dp.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_bp.ptr, h_bp.data(), d_bp.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_au.ptr, h_au.data(), d_au.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ru.ptr, h_ru.data(), d_ru.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_bu.ptr, h_bu.data(), d_bu.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (int b = 0; b < kBatch; ++b) {
            int acc = 0;
            while (acc < kDraftLen) {
                const int tok = h_draft[b * kDraftLen + acc];
                const double p = h_tp[(b * kDraftLen + acc) * kVocab + tok];
                const double q = h_dp[(b * kDraftLen + acc) * kVocab + tok];
                const double u = h_au[b * kDraftLen + acc];
                if (!((p > 0.0) && ((q <= 0.0) || (u * q <= p)))) break;
                ++acc;
            }
            const bool is_bonus = (acc == kDraftLen);
            const float* pr = is_bonus ? &h_bp[b * kVocab] : &h_tp[(b * kDraftLen + acc) * kVocab];
            const float* qr = is_bonus ? nullptr : &h_dp[(b * kDraftLen + acc) * kVocab];
            const double u = is_bonus ? h_bu[b] : h_ru[b];
            double z = 0.0;
            for (int v = 0; v < kVocab; ++v) {
                const double val = is_bonus ? std::max(0.0, static_cast<double>(pr[v]))
                                            : std::max(0.0, static_cast<double>(pr[v]) - static_cast<double>(qr[v]));
                z += val;
            }
            const double thresh = std::min(u * z, std::nextafter(z, 0.0));
            double run = 0.0;
            int emit = kVocab - 1;
            for (int v = 0; v < kVocab; ++v) {
                const double val = is_bonus ? std::max(0.0, static_cast<double>(pr[v]))
                                            : std::max(0.0, static_cast<double>(pr[v]) - static_cast<double>(qr[v]));
                if (val > 0.0) {
                    run += val;
                    if (run > thresh) {
                        emit = v;
                        break;
                    }
                }
            }
            const auto& got = h_out[b];
            if (got.accepted != acc || got.emitted_token != emit) {
                ++mismatches;
            }
        }
    }

    CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "[INFO] mtp_verify_drafts stochastic CUDA Graph B=" << kBatch
              << " iters=" << kIters << " mismatches=" << mismatches << "\n";
    check_true(mismatches == 0, "mtp_verify_drafts stochastic CUDA Graph mismatch");
}

// Tests fused launch_lm_head_greedy_argmax_batched for M in {1, 4, 5, 8, 12, 16}
// including CUDA Graph replay while overwriting fixed x buffer.
void test_lm_head_argmax_batched_graph() {
    constexpr int kN = 4096;
    constexpr int kK = 256;
    constexpr int kNumSms = 188;
    constexpr int kMaxM = 16;

    std::mt19937 rng(0x1234ABCDu);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(kN) * kK);
    for (auto& v : h_w) v = __float2bfloat16_rn(dist(rng));

    GpuBuf<__nv_bfloat16> d_w(h_w.size());
    GpuBuf<__nv_bfloat16> d_x(static_cast<std::size_t>(kMaxM) * kK);
    GpuBuf<int32_t> d_out(static_cast<std::size_t>(kMaxM));
    constexpr std::size_t kWsBytes = static_cast<std::size_t>(kMaxM) * 752u * (sizeof(float) + sizeof(int32_t)) + 1024u;
    GpuBuf<uint8_t> d_ws(kWsBytes);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaMemcpyAsync(d_w.ptr, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const std::array<int, 7> kMs = {1, 4, 5, 6, 8, 12, 16};
    int mismatches = 0;

    for (int m : kMs) {
        std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(m) * kK);
        std::vector<int32_t> h_out(static_cast<std::size_t>(m));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        q4::engine::launch_lm_head_greedy_argmax_batched(
            d_x.ptr, d_w.ptr, d_out.ptr, d_ws.ptr, kWsBytes, m, kN, kK, stream, kNumSms);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        const int iters = (m == 8 || m == 16) ? 16 : 4;
        for (int iter = 0; iter < iters; ++iter) {
            for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));
            CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x.data(), h_x.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, h_out.size() * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            for (int r = 0; r < m; ++r) {
                const int32_t exp_id = cpu_lm_head_argmax_row(
                    h_x.data() + static_cast<std::size_t>(r) * kK, h_w.data(), kN, kK);
                if (h_out[static_cast<std::size_t>(r)] != exp_id) {
                    if (mismatches < 5) {
                        std::cerr << "[FAIL] lm_head_argmax M=" << m << " iter=" << iter
                                  << " row=" << r << " got=" << h_out[r] << " exp=" << exp_id << "\n";
                    }
                    ++mismatches;
                }
            }
        }

        CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "[INFO] launch_lm_head_greedy_argmax_batched CUDA Graph M={1,4,5,8,12,16} mismatches="
              << mismatches << "\n";
    check_true(mismatches == 0, "launch_lm_head_greedy_argmax_batched mismatch");
}

// Tests sampler.cu's launch_greedy_argmax_bf16 under CUDA Graph replay overwriting fixed logits.
void test_sampler_greedy_argmax_graph_200x() {
    constexpr int kBatch = 4;
    constexpr int kVocab = 8192;
    constexpr int kBlocks = 32;
    constexpr int kIters = 200;

    GpuBuf<__nv_bfloat16> d_logits(kBatch * kVocab);
    GpuBuf<float> d_pvals(kBatch * kBlocks);
    GpuBuf<int32_t> d_pids(kBatch * kBlocks);
    GpuBuf<int32_t> d_out(kBatch);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q4::engine::launch_greedy_argmax_bf16(
        d_logits.ptr, d_out.ptr, d_pvals.ptr, d_pids.ptr, kBatch, kVocab, kBlocks, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    std::vector<__nv_bfloat16> h_logits(kBatch * kVocab, __float2bfloat16_rn(-1.0f));
    std::vector<int32_t> h_out(kBatch, -1);
    std::mt19937 rng(0xFEEDBAC0u);

    int mismatches = 0;
    for (int iter = 0; iter < kIters; ++iter) {
        std::fill(h_logits.begin(), h_logits.end(), __float2bfloat16_rn(-1.0f));
        std::array<int32_t, kBatch> expected{};
        for (int b = 0; b < kBatch; ++b) {
            const int32_t win = static_cast<int32_t>(rng() % kVocab);
            h_logits[static_cast<std::size_t>(b) * kVocab + win] = __float2bfloat16_rn(8.0f);
            // Force exact tie on a higher token ID every 5th iteration to verify lower-ID tie-break.
            if (iter % 5 == 0 && win + 1 < kVocab) {
                h_logits[static_cast<std::size_t>(b) * kVocab + win + 1] = __float2bfloat16_rn(8.0f);
            }
            expected[static_cast<std::size_t>(b)] = win;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), d_logits.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int b = 0; b < kBatch; ++b) {
            if (h_out[static_cast<std::size_t>(b)] != expected[static_cast<std::size_t>(b)]) {
                ++mismatches;
            }
        }
    }

    CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "[INFO] launch_greedy_argmax_bf16 CUDA Graph B=" << kBatch
              << " iters=" << kIters << " mismatches=" << mismatches << "\n";
    check_true(mismatches == 0, "launch_greedy_argmax_bf16 CUDA Graph mismatch");
}

// Mirrors engine.cu's snapshot_gdn_state_kernel / execute_state_copies slot indexing
// and coherent st.global.wb.v4.u32 store semantics at a compact < 16 MiB slice size.
__device__ __forceinline__ int32_t test_ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 test_ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void test_st_wb_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__global__ void test_mutate_and_snapshot_kernel(
    float* __restrict__ ssm_pool,
    uint16_t* __restrict__ conv_pool,
    const int32_t* __restrict__ state_indices,
    int snap_base,
    int snap_stride,
    int step,
    int iter,
    int ssm_vecs,
    int conv_vecs) {
    const int b = static_cast<int>(blockIdx.y);
    const int src_slot = test_ld_ca_s32(state_indices + b);
    const int dst_slot = snap_base + b * snap_stride + step;
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);

    uint4* s_src = reinterpret_cast<uint4*>(ssm_pool + static_cast<size_t>(src_slot) * ssm_vecs * 4u);
    uint4* s_dst = reinterpret_cast<uint4*>(ssm_pool + static_cast<size_t>(dst_slot) * ssm_vecs * 4u);
    for (int i = idx; i < ssm_vecs; i += stride) {
        // Strict IEEE FP32 per-step mutation (no TF32/E8M0).
        const uint4 prev = test_ld_ca_u4(s_src + i);
        float4 f;
        f.x = __uint_as_float(prev.x) + static_cast<float>((step + 1) * 0.25f + (iter & 7) * 0.125f);
        f.y = __uint_as_float(prev.y) - static_cast<float>((step + 1) * 0.5f + b * 0.0625f);
        f.z = __uint_as_float(prev.z) * 1.0f + static_cast<float>(step + 1);
        f.w = __uint_as_float(prev.w) + static_cast<float>(i & 15);
        const uint4 next = make_uint4(__float_as_uint(f.x), __float_as_uint(f.y),
                                      __float_as_uint(f.z), __float_as_uint(f.w));
        s_src[i] = next;
        if (step < snap_stride) {
            test_st_wb_u4(s_dst + i, next);
        }
    }

    uint4* c_src = reinterpret_cast<uint4*>(conv_pool + static_cast<size_t>(src_slot) * conv_vecs * 8u);
    uint4* c_dst = reinterpret_cast<uint4*>(conv_pool + static_cast<size_t>(dst_slot) * conv_vecs * 8u);
    for (int i = idx; i < conv_vecs; i += stride) {
        const uint4 prev = test_ld_ca_u4(c_src + i);
        const uint32_t tag = static_cast<uint32_t>(((iter & 0xFF) << 16) | ((b & 0xF) << 8) | (step & 0xFF));
        const uint4 next = make_uint4(prev.x ^ tag, prev.y + 1u, prev.z ^ (tag + i), prev.w + step + 1u);
        c_src[i] = next;
        if (step < snap_stride) {
            test_st_wb_u4(c_dst + i, next);
        }
    }
}

// Regression test verifying snapshot slot indexing, coherent st.global.wb stores,
// CUDA Graph replay over changing state_indices, B=1 <-> B=2 <-> B=3 (padded to 4) <-> B=4 <-> B=1
// transitions, and bit-exact rollback for all accepted in {0, 1, 2, 3}.
void test_mtp_snapshot_rollback_and_batch_transitions() {
    constexpr int kMaxRes = 8;
    constexpr int kMaxB = 4;
    constexpr int kK = 3;
    constexpr int kTotalSlots = kMaxRes + kMaxB * kK + 1; // 21
    constexpr int kPadSlot = kMaxRes - 1;                 // 7
    constexpr int kSsmVecs = 256;  // 1024 FP32 / slot (4 KiB)
    constexpr int kConvVecs = 128; // 1024 BF16 / slot (2 KiB)
    constexpr int kSsmElems = kSsmVecs * 4;
    constexpr int kConvElems = kConvVecs * 8;

    GpuBuf<float> d_ssm(static_cast<std::size_t>(kTotalSlots) * kSsmElems);
    GpuBuf<uint16_t> d_conv(static_cast<std::size_t>(kTotalSlots) * kConvElems);
    GpuBuf<int32_t> d_states(kMaxB);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Pre-capture graphs for B_cap in {1, 2, 4} matching engine.cu's MTP graph buckets.
    std::array<cudaGraph_t, 3> graphs{};
    std::array<cudaGraphExec_t, 3> execs{};
    const std::array<int, 3> kCaps = {1, 2, 4};
    for (std::size_t gi = 0; gi < kCaps.size(); ++gi) {
        const int b_cap = kCaps[gi];
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const dim3 grid(4u, static_cast<unsigned>(b_cap));
        for (int t = 0; t <= kK; ++t) {
            test_mutate_and_snapshot_kernel<<<grid, 64, 0, stream>>>(
                d_ssm.ptr, d_conv.ptr, d_states.ptr, kMaxRes, kK, t, 0, kSsmVecs, kConvVecs);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &graphs[gi]));
        CHECK_CUDA(cudaGraphInstantiate(&execs[gi], graphs[gi], nullptr, nullptr, 0));
    }

    // Exercise transitions: 1 -> 2 -> 3 (padded to 4) -> 4 -> 2 -> 1 -> 3 (padded to 4).
    const std::array<int, 7> kLiveSeq = {1, 2, 3, 4, 2, 1, 3};
    std::vector<float> h_ssm_init(static_cast<std::size_t>(kTotalSlots) * kSsmElems, 0.0f);
    std::vector<uint16_t> h_conv_init(static_cast<std::size_t>(kTotalSlots) * kConvElems, 0);
    std::vector<float> h_ssm_got(kSsmElems);
    std::vector<uint16_t> h_conv_got(kConvElems);
    std::vector<float> h_ssm_exp(kSsmElems);
    std::vector<uint16_t> h_conv_exp(kConvElems);
    std::mt19937 rng(0xBADC0DE1u);
    int mismatches = 0;

    for (std::size_t step_idx = 0; step_idx < kLiveSeq.size(); ++step_idx) {
        const int b_live = kLiveSeq[step_idx];
        const int gi = (b_live == 1) ? 0 : (b_live == 2 ? 1 : 2);
        const int b_cap = kCaps[gi];

        // Distinct non-identity slot mapping rotated every transition.
        std::array<int32_t, kMaxB> h_states{};
        for (int b = 0; b < b_cap; ++b) {
            h_states[b] = (b < b_live) ? ((static_cast<int>(step_idx) + b * 2) % (kMaxRes - 1)) : kPadSlot;
        }
        for (int s = 0; s < kTotalSlots; ++s) {
            for (int i = 0; i < kSsmElems; ++i) {
                h_ssm_init[static_cast<std::size_t>(s) * kSsmElems + i] =
                    static_cast<float>((rng() % 200) - 100) * 0.25f;
            }
            for (int i = 0; i < kConvElems; ++i) {
                h_conv_init[static_cast<std::size_t>(s) * kConvElems + i] =
                    static_cast<uint16_t>(rng() & 0xFFFFu);
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_ssm.ptr, h_ssm_init.data(), d_ssm.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_conv.ptr, h_conv_init.data(), d_conv.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_states.ptr, h_states.data(),
                                   static_cast<std::size_t>(b_cap) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));

        CHECK_CUDA(cudaGraphLaunch(execs[gi], stream));

        // Selective rollback per lane covering accepted={0,1,2,3} (skip D2D when accepted==3).
        for (int b = 0; b < b_live; ++b) {
            const int accepted = (static_cast<int>(step_idx) + b) % (kK + 1);
            if (accepted < kK) {
                const std::size_t snap_slot =
                    q4::engine::mtp_verify_snapshot_slot(kMaxRes, static_cast<std::size_t>(b),
                                                         static_cast<std::size_t>(accepted),
                                                         static_cast<std::size_t>(kK));
                const std::size_t dst_slot = static_cast<std::size_t>(h_states[b]);
                CHECK_CUDA(cudaMemcpyAsync(
                    d_ssm.ptr + dst_slot * kSsmElems,
                    d_ssm.ptr + snap_slot * kSsmElems,
                    static_cast<std::size_t>(kSsmElems) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(
                    d_conv.ptr + dst_slot * kConvElems,
                    d_conv.ptr + snap_slot * kConvElems,
                    static_cast<std::size_t>(kConvElems) * sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (int b = 0; b < b_live; ++b) {
            const int accepted = (static_cast<int>(step_idx) + b) % (kK + 1);
            const std::size_t slot = static_cast<std::size_t>(h_states[b]);
            CHECK_CUDA(cudaMemcpy(h_ssm_got.data(), d_ssm.ptr + slot * kSsmElems,
                                  static_cast<std::size_t>(kSsmElems) * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_conv_got.data(), d_conv.ptr + slot * kConvElems,
                                  static_cast<std::size_t>(kConvElems) * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost));

            std::memcpy(h_ssm_exp.data(), h_ssm_init.data() + slot * kSsmElems,
                        static_cast<std::size_t>(kSsmElems) * sizeof(float));
            std::memcpy(h_conv_exp.data(), h_conv_init.data() + slot * kConvElems,
                        static_cast<std::size_t>(kConvElems) * sizeof(uint16_t));
            for (int t = 0; t <= accepted; ++t) {
                for (int vi = 0; vi < kSsmVecs; ++vi) {
                    h_ssm_exp[vi * 4 + 0] += static_cast<float>((t + 1) * 0.25f);
                    h_ssm_exp[vi * 4 + 1] -= static_cast<float>((t + 1) * 0.5f + b * 0.0625f);
                    h_ssm_exp[vi * 4 + 2] += static_cast<float>(t + 1);
                    h_ssm_exp[vi * 4 + 3] += static_cast<float>(vi & 15);
                }
                for (int vi = 0; vi < kConvVecs; ++vi) {
                    uint32_t* p = reinterpret_cast<uint32_t*>(h_conv_exp.data() + vi * 8);
                    const uint32_t tag = static_cast<uint32_t>(((b & 0xF) << 8) | (t & 0xFF));
                    p[0] ^= tag;
                    p[1] += 1u;
                    p[2] ^= (tag + static_cast<uint32_t>(vi));
                    p[3] += static_cast<uint32_t>(t + 1);
                }
            }
            if (std::memcmp(h_ssm_got.data(), h_ssm_exp.data(),
                            static_cast<std::size_t>(kSsmElems) * sizeof(float)) != 0 ||
                std::memcmp(h_conv_got.data(), h_conv_exp.data(),
                            static_cast<std::size_t>(kConvElems) * sizeof(uint16_t)) != 0) {
                if (mismatches < 5) {
                    std::cerr << "[FAIL] snapshot rollback mismatch step=" << step_idx
                              << " b_live=" << b_live << " b_cap=" << b_cap
                              << " lane=" << b << " accepted=" << accepted << "\n";
                }
                ++mismatches;
            }
        }
    }

    for (std::size_t gi = 0; gi < kCaps.size(); ++gi) {
        CHECK_CUDA(cudaGraphExecDestroy(execs[gi]));
        CHECK_CUDA(cudaGraphDestroy(graphs[gi]));
    }
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::cout << "[INFO] mtp_snapshot_rollback B={1<->2<->3<->4} accepted={0,1,2,3} mismatches="
              << mismatches << "\n";
    check_true(mismatches == 0, "mtp_snapshot_rollback had mismatch across batch transitions");
}

// Regression test verifying coherent compact_topk_indices inside CUDA Graph replay.
void test_mtp_compact_topk_graph_100x() {
    constexpr int kMaxSrcRows = 16;
    constexpr int kMaxDstRows = 4;
    constexpr int kWidth = q4::engine::kMtpQsaTopKWidth; // 512

    GpuBuf<int32_t> d_src(kMaxSrcRows * kWidth);
    GpuBuf<int64_t> d_src_pos(kMaxSrcRows);
    GpuBuf<int32_t> d_row_idx(kMaxDstRows);
    GpuBuf<int32_t> d_dst(kMaxDstRows * kWidth);
    GpuBuf<int64_t> d_dst_pos(kMaxDstRows);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q4::engine::launch_mtp_compact_topk_indices(
        d_src.ptr, d_src_pos.ptr, d_row_idx.ptr,
        d_dst.ptr, d_dst_pos.ptr, kMaxDstRows, kWidth, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<int32_t> h_src(kMaxSrcRows * kWidth);
    std::vector<int64_t> h_src_pos(kMaxSrcRows);
    std::array<int32_t, kMaxDstRows> h_rows{};
    std::vector<int32_t> h_dst(kMaxDstRows * kWidth);
    std::array<int64_t, kMaxDstRows> h_dst_pos{};
    int mismatches = 0;

    for (int iter = 0; iter < 100; ++iter) {
        for (int r = 0; r < kMaxSrcRows; ++r) {
            h_src_pos[r] = iter * 100 + r;
            for (int c = 0; c < kWidth; ++c) {
                h_src[r * kWidth + c] = iter * 10000 + r * 100 + (c & 63);
            }
        }
        for (int b = 0; b < kMaxDstRows; ++b) {
            h_rows[b] = (iter + b * 3) % kMaxSrcRows;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_src.ptr, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_src_pos.ptr, h_src_pos.data(), d_src_pos.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_row_idx.ptr, h_rows.data(), d_row_idx.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_dst.data(), d_dst.ptr, d_dst.bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_dst_pos.data(), d_dst_pos.ptr, d_dst_pos.bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int b = 0; b < kMaxDstRows; ++b) {
            const int sr = h_rows[b];
            if (h_dst_pos[b] != h_src_pos[sr] ||
                std::memcmp(h_dst.data() + b * kWidth, h_src.data() + sr * kWidth,
                            static_cast<std::size_t>(kWidth) * sizeof(int32_t)) != 0) {
                ++mismatches;
            }
        }
    }

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "[INFO] launch_mtp_compact_topk_indices CUDA Graph iters=100 mismatches="
              << mismatches << "\n";
    check_true(mismatches == 0, "launch_mtp_compact_topk_indices CUDA Graph mismatch");
}

// Regression test verifying conv-only snapshot/rollback (matching engine.cu's
// snapshot_gdn_conv_state_kernel) and dirty-slot has_initial_states=0 isolation
// for QSA raw tail gathering (< 1 MiB VRAM).
__global__ void test_snapshot_gdn_conv_only_kernel(
    __nv_bfloat16* __restrict__ conv_pool,
    const int32_t* __restrict__ state_indices,
    int snap_base,
    int snap_stride,
    int step) {
    constexpr int kConvVecs = (8192 * 3) / 8; // 3,072 uint4 vectors (48 KiB)
    const int b = static_cast<int>(blockIdx.y);
    int32_t src_slot = 0;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(src_slot) : "l"(state_indices + b));
    if (src_slot < 0) return;
    const int dst_slot = snap_base + b * snap_stride + step;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const uint4* __restrict__ c_src = reinterpret_cast<const uint4*>(
        conv_pool + static_cast<std::size_t>(src_slot) * 8192u * 3u);
    uint4* __restrict__ c_dst = reinterpret_cast<uint4*>(
        conv_pool + static_cast<std::size_t>(dst_slot) * 8192u * 3u);
    for (int i = idx; i < kConvVecs; i += stride) {
        uint4 v;
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(c_src + i));
        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(c_dst + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
}

__global__ void test_gather_raw_tail_isolated_kernel(
    const __nv_bfloat16* __restrict__ pool_k,
    const int64_t* __restrict__ pool_pos,
    const int32_t* __restrict__ state_indices,
    const uint8_t* __restrict__ has_initial_states,
    __nv_bfloat16* __restrict__ dense_k,
    int64_t* __restrict__ dense_pos,
    int num_seqs,
    bool copy_pos) {
    const int seq = blockIdx.x;
    const int tid = threadIdx.x;
    if (seq >= num_seqs) return;
    int32_t slot = 0;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(slot) : "l"(state_indices + seq));
    uint32_t has_init_u = 1u;
    if (has_initial_states != nullptr) {
        asm volatile("ld.global.ca.u8 %0, [%1];\n" : "=r"(has_init_u) : "l"(has_initial_states + seq));
    }
    const bool has_init = (slot >= 0) && (has_init_u != 0u);
    uint4* dk = reinterpret_cast<uint4*>(
        dense_k + static_cast<std::size_t>(seq) * 4u * 128u);
    if (!has_init) {
        if (tid < 64) {
            dk[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (copy_pos && dense_pos != nullptr && tid < 12) {
            dense_pos[seq * 12 + tid] = 0;
        }
        return;
    }
    const uint4* sk = reinterpret_cast<const uint4*>(
        pool_k + static_cast<std::size_t>(slot) * 4u * 128u);
    if (tid < 64) {
        uint4 v;
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(sk + tid));
        dk[tid] = v;
    }
    if (copy_pos && pool_pos != nullptr && dense_pos != nullptr && tid < 12) {
        int64_t p = 0;
        asm volatile("ld.global.ca.s64 %0, [%1];\n" : "=l"(p) : "l"(pool_pos + slot * 12 + tid));
        dense_pos[seq * 12 + tid] = p;
    }
}

void test_gdn_conv_snapshot_and_raw_tail_isolation() {
    constexpr int kB = 4;
    constexpr int kSteps = 4;
    constexpr int kK = 3;
    constexpr int kConvElems = 8192 * 3;
    constexpr int kSnapBase = kB;
    constexpr int kTotalSlots = kB + kB * kK; // 16 slots * 48 KiB = 768 KiB

    GpuBuf<__nv_bfloat16> d_conv_pool(static_cast<std::size_t>(kTotalSlots) * kConvElems);
    GpuBuf<int32_t> d_state_idx(kB);
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::vector<int32_t> h_idx = {0, 1, 2, 3};
    CHECK_CUDA(cudaMemcpyAsync(d_state_idx.ptr, h_idx.data(), d_state_idx.bytes,
                               cudaMemcpyHostToDevice, stream));

    // Seed unique bit patterns per (lane, step) and snapshot steps 0..2.
    std::vector<std::vector<uint16_t>> golden(kK, std::vector<uint16_t>(static_cast<std::size_t>(kB) * kConvElems));
    std::vector<uint16_t> h_step(static_cast<std::size_t>(kB) * kConvElems);
    const dim3 conv_grid(12u, static_cast<unsigned>(kB));
    for (int t = 0; t < kSteps; ++t) {
        for (int b = 0; b < kB; ++b) {
            for (int i = 0; i < kConvElems; ++i) {
                h_step[static_cast<std::size_t>(b) * kConvElems + i] =
                    static_cast<uint16_t>(((t + 1) * 131 + b * 17 + i) & 0xFFFFu);
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_conv_pool.ptr, h_step.data(),
                                   h_step.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream));
        if (t < kSteps - 1) {
            golden[t] = h_step;
            test_snapshot_gdn_conv_only_kernel<<<conv_grid, 256, 0, stream>>>(
                d_conv_pool.ptr, d_state_idx.ptr, kSnapBase, kK, t);
            CHECK_CUDA(cudaGetLastError());
        }
    }

    std::vector<uint16_t> h_snap(static_cast<std::size_t>(kConvElems));
    int conv_mismatches = 0;
    for (int b = 0; b < kB; ++b) {
        for (int t = 0; t < kK; ++t) {
            const int slot = kSnapBase + b * kK + t;
            CHECK_CUDA(cudaMemcpyAsync(h_snap.data(),
                                       d_conv_pool.ptr + static_cast<std::size_t>(slot) * kConvElems,
                                       kConvElems * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (std::memcmp(h_snap.data(),
                            golden[t].data() + static_cast<std::size_t>(b) * kConvElems,
                            kConvElems * sizeof(uint16_t)) != 0) {
                ++conv_mismatches;
            }
        }
    }
    check_true(conv_mismatches == 0, "conv-only snapshot must match step state bit-exactly");

    // Verify gather_qsa_raw_tail isolation: dirty slot with has_initial_states=0 => all zeros.
    constexpr int kRawK = 4 * 128;
    constexpr int kRawPos = 4 * 3;
    GpuBuf<__nv_bfloat16> d_pool_k(static_cast<std::size_t>(kB) * kRawK);
    GpuBuf<int64_t> d_pool_pos(static_cast<std::size_t>(kB) * kRawPos);
    GpuBuf<__nv_bfloat16> d_dense_k(static_cast<std::size_t>(kB) * kRawK);
    GpuBuf<int64_t> d_dense_pos(static_cast<std::size_t>(kB) * kRawPos);
    GpuBuf<uint8_t> d_has_init(kB);

    std::vector<uint16_t> h_pool_k(static_cast<std::size_t>(kB) * kRawK, 0x3C3Cu);
    std::vector<int64_t> h_pool_pos(static_cast<std::size_t>(kB) * kRawPos, 987654LL);
    std::vector<uint8_t> h_has_init = {0u, 1u, 0u, 1u};
    std::vector<int32_t> h_raw_idx = {0, 1, 2, 3};

    CHECK_CUDA(cudaMemcpyAsync(d_pool_k.ptr, h_pool_k.data(), d_pool_k.bytes,
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_pool_pos.ptr, h_pool_pos.data(), d_pool_pos.bytes,
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemsetAsync(d_dense_k.ptr, 0x5A, d_dense_k.bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(d_dense_pos.ptr, 0x5A, d_dense_pos.bytes, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_has_init.ptr, h_has_init.data(), d_has_init.bytes,
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_state_idx.ptr, h_raw_idx.data(), d_state_idx.bytes,
                               cudaMemcpyHostToDevice, stream));

    test_gather_raw_tail_isolated_kernel<<<kB, 64, 0, stream>>>(
        d_pool_k.ptr, d_pool_pos.ptr, d_state_idx.ptr, d_has_init.ptr,
        d_dense_k.ptr, d_dense_pos.ptr, kB, true);
    CHECK_CUDA(cudaGetLastError());

    std::vector<uint16_t> h_out_k(static_cast<std::size_t>(kB) * kRawK);
    std::vector<int64_t> h_out_pos(static_cast<std::size_t>(kB) * kRawPos);
    CHECK_CUDA(cudaMemcpyAsync(h_out_k.data(), d_dense_k.ptr, d_dense_k.bytes,
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_out_pos.data(), d_dense_pos.ptr, d_dense_pos.bytes,
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int raw_mismatches = 0;
    for (int b = 0; b < kB; ++b) {
        const uint16_t exp_k = h_has_init[b] ? 0x3C3Cu : 0u;
        const int64_t exp_p = h_has_init[b] ? 987654LL : 0LL;
        for (int i = 0; i < kRawK; ++i) {
            if (h_out_k[b * kRawK + i] != exp_k) ++raw_mismatches;
        }
        for (int i = 0; i < kRawPos; ++i) {
            if (h_out_pos[b * kRawPos + i] != exp_p) ++raw_mismatches;
        }
    }
    check_true(raw_mismatches == 0,
               "gather_qsa_raw_tail must zero-fill dirty slots when has_initial_states==0");

    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "[INFO] conv_snapshot_mismatches=" << conv_mismatches
              << " raw_tail_isolation_mismatches=" << raw_mismatches << "\n";
}

__global__ void test_snapshot_ple_only_kernel(
    __nv_bfloat16* __restrict__ pool,
    const int32_t* __restrict__ state_indices,
    int snap_base,
    int snap_stride,
    int step) {
    constexpr int kPleVecs = (9 * 8192) / 8;
    const int b = static_cast<int>(blockIdx.y);
    int32_t src_slot = 0;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(src_slot) : "l"(state_indices + b));
    if (src_slot < 0) return;
    const int dst_slot = snap_base + b * snap_stride + step;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        pool + static_cast<std::size_t>(src_slot) * 9u * 8192u);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(
        pool + static_cast<std::size_t>(dst_slot) * 9u * 8192u);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < kPleVecs; i += stride) {
        uint4 v;
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i));
        test_st_wb_u4(dst + i, v);
    }
}

} // namespace

namespace q4::engine {
void launch_ple_dilated_conv_decode(
    const __nv_bfloat16* normed_x,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights,
    __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual,
    const int32_t* state_indices,
    const uint8_t* has_initial_states,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int null_state_id,
    cudaStream_t stream);
}

namespace {

void test_b1_mtp_ple_verify_snap_graph_10req() {
    // End-to-end CUDA Graph regression for B=1 MTP=3 PLE dilated-conv verify +
    // snapshot_ple_state + D2D rollback across 10 sequential requests with alternating
    // state slots {0, 1}, dirty snapshot slots, and accepted counts in {0, 1, 2, 3}.
    constexpr int kSteps = 4;
    constexpr int kSlots = 5; // 2 resident + 3 verify snapshots (~720 KiB)
    constexpr int kSnapBase = 2;
    constexpr std::size_t kPleElems = 9u * 8192u;
    constexpr int kChan = 8192;

    GpuBuf<__nv_bfloat16> d_ple_state(static_cast<std::size_t>(kSlots) * kPleElems);
    GpuBuf<__nv_bfloat16> d_normed(static_cast<std::size_t>(kSteps) * kChan);
    GpuBuf<__nv_bfloat16> d_outer(static_cast<std::size_t>(kSteps) * kChan);
    GpuBuf<__nv_bfloat16> d_gated_ms(static_cast<std::size_t>(kSteps) * kChan);
    GpuBuf<__nv_bfloat16> d_gated_ref(static_cast<std::size_t>(kSteps) * kChan);
    GpuBuf<__nv_bfloat16> d_cw(static_cast<std::size_t>(kChan) * 4u);
    GpuBuf<int32_t> d_idx(1);
    GpuBuf<uint8_t> d_hi(1);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::mt19937 rng(0x51A7BEEFu);
    auto rand_bf16 = [&]() -> __nv_bfloat16 {
        return __float2bfloat16_rn((static_cast<int>(rng() % 2001) - 1000) * 0.001f);
    };
    std::vector<__nv_bfloat16> h_cw(static_cast<std::size_t>(kChan) * 4u);
    for (auto& v : h_cw) v = rand_bf16();
    CHECK_CUDA(cudaMemcpyAsync(d_cw.ptr, h_cw.data(), d_cw.bytes,
                               cudaMemcpyHostToDevice, stream));
    const uint8_t one = 1u;
    const int32_t dummy_slot = 0;
    CHECK_CUDA(cudaMemcpyAsync(d_hi.ptr, &one, 1, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_idx.ptr, &dummy_slot, 4, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int t = 0; t < kSteps; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * kChan;
        q4::engine::launch_ple_dilated_conv_decode(
            d_normed.ptr + off, d_ple_state.ptr, d_cw.ptr,
            d_gated_ms.ptr + off, d_outer.ptr + off,
            d_idx.ptr, (t == 0) ? d_hi.ptr : nullptr, 1,
            static_cast<int64_t>(kPleElems), kChan, 1,
            kChan, 4, 3, -1, stream);
        if (t < kSteps - 1) {
            test_snapshot_ple_only_kernel<<<dim3(36u, 1u), 256, 0, stream>>>(
                d_ple_state.ptr, d_idx.ptr, kSnapBase, 3, t);
            CHECK_CUDA(cudaGetLastError());
        }
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint16_t> h_st0(kPleElems), h_st_ms(kPleElems), h_st_ref(kPleElems);
    std::vector<__nv_bfloat16> h_normed(static_cast<std::size_t>(kSteps) * kChan);
    std::vector<__nv_bfloat16> h_outer(static_cast<std::size_t>(kSteps) * kChan);
    std::vector<uint16_t> h_g_det(static_cast<std::size_t>(kSteps) * kChan);
    std::vector<uint16_t> h_g_ms(static_cast<std::size_t>(kSteps) * kChan);
    std::vector<uint16_t> h_g_ref(static_cast<std::size_t>(kSteps) * kChan);

    int det_mismatches = 0;
    int out_mismatches = 0;
    int st_mismatches = 0;
    for (int req = 0; req < 10; ++req) {
        const int32_t active_slot = req & 1;
        for (auto& v : h_st0) v = static_cast<uint16_t>(rng() & 0xFFFFu);
        for (int step_idx = 0; step_idx < 4; ++step_idx) {
            const int accepted = (req + step_idx) % 4;
            for (auto& v : h_normed) v = rand_bf16();
            for (auto& v : h_outer) v = rand_bf16();
            CHECK_CUDA(cudaMemcpyAsync(d_normed.ptr, h_normed.data(), d_normed.bytes,
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_outer.ptr, h_outer.data(), d_outer.bytes,
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx.ptr, &active_slot, 4,
                                       cudaMemcpyHostToDevice, stream));
            // Poison snapshot slots before every replay to catch stale-snap reads.
            CHECK_CUDA(cudaMemsetAsync(d_ple_state.ptr + kSnapBase * kPleElems, 0xDE,
                                       3u * kPleElems * sizeof(uint16_t), stream));

            // Replay 1 (determinism reference).
            CHECK_CUDA(cudaMemcpyAsync(d_ple_state.ptr + active_slot * kPleElems, h_st0.data(),
                                       kPleElems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_gated_ms.ptr, h_outer.data(), d_outer.bytes,
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_g_det.data(), d_gated_ms.ptr, d_gated_ms.bytes,
                                       cudaMemcpyDeviceToHost, stream));

            // Replay 2 + rollback.
            CHECK_CUDA(cudaMemcpyAsync(d_ple_state.ptr + active_slot * kPleElems, h_st0.data(),
                                       kPleElems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_gated_ms.ptr, h_outer.data(), d_outer.bytes,
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            if (accepted < 3) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_ple_state.ptr + active_slot * kPleElems,
                    d_ple_state.ptr + (kSnapBase + accepted) * kPleElems,
                    kPleElems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(h_g_ms.data(), d_gated_ms.ptr, d_gated_ms.bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_st_ms.data(), d_ple_state.ptr + active_slot * kPleElems,
                                       kPleElems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));

            // Sequential MTP=0 reference over [0..accepted].
            CHECK_CUDA(cudaMemcpyAsync(d_ple_state.ptr + active_slot * kPleElems, h_st0.data(),
                                       kPleElems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_gated_ref.ptr, h_outer.data(), d_outer.bytes,
                                       cudaMemcpyHostToDevice, stream));
            for (int t = 0; t <= accepted; ++t) {
                const std::size_t off = static_cast<std::size_t>(t) * kChan;
                q4::engine::launch_ple_dilated_conv_decode(
                    d_normed.ptr + off, d_ple_state.ptr, d_cw.ptr,
                    d_gated_ref.ptr + off, d_outer.ptr + off,
                    d_idx.ptr, (t == 0) ? d_hi.ptr : nullptr, 1,
                    static_cast<int64_t>(kPleElems), kChan, 1,
                    kChan, 4, 3, -1, stream);
            }
            CHECK_CUDA(cudaMemcpyAsync(h_g_ref.data(), d_gated_ref.ptr,
                                       static_cast<std::size_t>(accepted + 1) * kChan * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_st_ref.data(), d_ple_state.ptr + active_slot * kPleElems,
                                       kPleElems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            if (h_g_det != h_g_ms) ++det_mismatches;
            if (std::memcmp(h_g_ms.data(), h_g_ref.data(),
                            static_cast<std::size_t>(accepted + 1) * kChan * sizeof(uint16_t)) != 0) {
                ++out_mismatches;
            }
            if (h_st_ms != h_st_ref) ++st_mismatches;
            h_st0 = h_st_ms; // Chain state across steps within the request.
        }
    }
    check_true(det_mismatches == 0, "B=1 MTP PLE verify graph must be bit-deterministic across 10 reqs");
    check_true(out_mismatches == 0, "B=1 MTP PLE verify graph output must match sequential MTP=0");
    check_true(st_mismatches == 0, "B=1 MTP PLE verify snapshot rollback must match sequential MTP=0");
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "[INFO] ple_verify_snap_10req det=" << det_mismatches
              << " out=" << out_mismatches << " st=" << st_mismatches << "\n";
}

// Local CPU reference matching sampler.hpp::process_logits_cpu + probabilities_cpu + draw_from_probs_cpu.
std::size_t test_batched_sampler_ws_bytes(int max_rows, int vocab_size, bool include_radix) {
    auto align256 = [](std::size_t n) -> std::size_t { return (n + 255u) & ~std::size_t{255u}; };
    const int rows = std::max(max_rows, 1);
    const int vec_blocks = std::max(1, (vocab_size + 2047) / 2048);
    int target = 128;
    if (rows > 32) target = 16;
    else if (rows > 8) target = 32;
    else if (rows > 2) target = 64;
    const int budget_cap = std::max(1, 1024 / rows);
    const int bpr = std::max(1, std::min({target, vec_blocks, budget_cap}));
    const std::size_t max_blocks_total = std::max<std::size_t>(
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(bpr), 1024u);
    std::size_t off = 0;
    off += align256(max_blocks_total * 64u * sizeof(float));
    off += align256(max_blocks_total * 64u * sizeof(int32_t));
    off += align256(static_cast<std::size_t>(rows) * sizeof(uint8_t));
    off += align256(static_cast<std::size_t>(rows) * sizeof(int32_t));
    if (include_radix) {
        std::size_t r = 0;
        r += align256(static_cast<std::size_t>(vocab_size) * sizeof(float));
        r += align256(static_cast<std::size_t>(vocab_size) * sizeof(int32_t));
        r += align256(static_cast<std::size_t>(vocab_size) * sizeof(uint8_t));
        r += align256(128u * sizeof(float));
        r += align256(128u * sizeof(int32_t));
        r += align256(128u * sizeof(int32_t));
        r += align256(128u * sizeof(double));
        r += align256(256u * sizeof(uint32_t));
        r += align256(256u * sizeof(double));
        r += align256(128u);
        off += align256(r);
    }
    return off;
}

std::vector<double> cpu_target_probs_bf16(
    const __nv_bfloat16* row,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p) {
    std::vector<float> x(static_cast<std::size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        x[static_cast<std::size_t>(i)] = __bfloat162float(row[i]);
    }
    std::vector<double> probs(static_cast<std::size_t>(vocab_size), 0.0);
    if (temperature <= 0.0f) {
        float best = -INFINITY;
        int best_id = 0;
        for (int i = 0; i < vocab_size; ++i) {
            if (i == 0 || x[static_cast<std::size_t>(i)] > best) {
                best = x[static_cast<std::size_t>(i)];
                best_id = i;
            }
        }
        probs[static_cast<std::size_t>(best_id)] = 1.0;
        return probs;
    }
    if (temperature < 0.01f) temperature = 0.01f;
    if (temperature != 1.0f) {
        for (float& v : x) v /= temperature;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (top_k > 0 && top_k < vocab_size) {
        std::vector<float> cp(x);
        std::nth_element(cp.begin(), cp.begin() + (vocab_size - top_k), cp.end());
        const float thresh = cp[static_cast<std::size_t>(vocab_size - top_k)];
        if (std::isfinite(thresh)) {
            int n_above = 0;
            for (float v : x) if (v > thresh) ++n_above;
            int eq_keep = top_k - n_above;
            for (int i = 0; i < vocab_size; ++i) {
                if (x[static_cast<std::size_t>(i)] < thresh) {
                    x[static_cast<std::size_t>(i)] = neg_inf;
                } else if (x[static_cast<std::size_t>(i)] == thresh) {
                    if (eq_keep > 0) --eq_keep;
                    else x[static_cast<std::size_t>(i)] = neg_inf;
                }
            }
        }
    }
    if (top_p < 1.0f) {
        std::vector<int> order;
        order.reserve(static_cast<std::size_t>(vocab_size));
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isfinite(x[static_cast<std::size_t>(i)])) order.push_back(i);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return x[static_cast<std::size_t>(a)] > x[static_cast<std::size_t>(b)];
        });
        if (!order.empty()) {
            const double m = static_cast<double>(x[static_cast<std::size_t>(order[0])]);
            std::vector<double> cdf(order.size());
            double run = 0.0;
            for (std::size_t i = 0; i < order.size(); ++i) {
                run += std::exp(static_cast<double>(x[static_cast<std::size_t>(order[i])]) - m);
                cdf[i] = run;
            }
            const double cutoff = static_cast<double>(top_p) * run;
            std::size_t keep = order.size();
            for (std::size_t i = 0; i < order.size(); ++i) {
                if (cdf[i] >= cutoff) { keep = i + 1; break; }
            }
            for (std::size_t i = keep; i < order.size(); ++i) {
                x[static_cast<std::size_t>(order[i])] = neg_inf;
            }
        }
    }
    double max_v = -std::numeric_limits<double>::infinity();
    for (float v : x) if (std::isfinite(v)) max_v = std::max(max_v, static_cast<double>(v));
    double sum = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        if (std::isfinite(x[static_cast<std::size_t>(i)])) {
            probs[static_cast<std::size_t>(i)] = std::exp(static_cast<double>(x[static_cast<std::size_t>(i)]) - max_v);
            sum += probs[static_cast<std::size_t>(i)];
        }
    }
    for (double& p : probs) p /= sum;
    return probs;
}

int32_t cpu_draw_probs(const std::vector<double>& probs, double u) {
    double total = 0.0;
    int32_t last_nz = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) { total += probs[i]; last_nz = static_cast<int32_t>(i); }
    }
    const double target = std::min(u * total, std::nextafter(total, 0.0));
    double run = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            run += probs[i];
            if (run > target) return static_cast<int32_t>(i);
        }
    }
    return last_nz;
}

q4::engine::MtpVerifyDeviceOutput cpu_delta_verify_lane(
    const __nv_bfloat16* logits,
    int batch_stride,
    int lane,
    int draft_len,
    int vocab_size,
    const int32_t* lane_drafts,
    float temp,
    int top_k,
    float top_p,
    const double* lane_u_accept,
    const double* lane_u_sample) {
    q4::engine::MtpVerifyDeviceOutput out{};
    out.drafted = draft_len;
    int32_t accepted = 0;
    int32_t emitted = 0;
    for (int t = 0; t < draft_len; ++t) {
        const __nv_bfloat16* row = logits + static_cast<std::size_t>(t * batch_stride + lane) * vocab_size;
        const auto probs = cpu_target_probs_bf16(row, vocab_size, temp, top_k, top_p);
        const int32_t d = lane_drafts[t];
        if (temp <= 0.0f) {
            const int32_t argm = cpu_draw_probs(probs, 0.0);
            if (d == argm) {
                ++accepted;
                continue;
            }
            emitted = argm;
            break;
        }
        const double p_d = (d >= 0 && d < vocab_size) ? probs[static_cast<std::size_t>(d)] : 0.0;
        std::vector<double> res(probs);
        if (d >= 0 && d < vocab_size) res[static_cast<std::size_t>(d)] = 0.0;
        double res_sum = 0.0;
        for (double p : res) res_sum += p;
        if (lane_u_accept[t] < p_d || res_sum <= 1.0e-12) {
            ++accepted;
        } else {
            for (double& p : res) p /= res_sum;
            emitted = cpu_draw_probs(res, lane_u_sample[t]);
            break;
        }
    }
    if (accepted == draft_len) {
        const __nv_bfloat16* row = logits + static_cast<std::size_t>(draft_len * batch_stride + lane) * vocab_size;
        const auto probs = cpu_target_probs_bf16(row, vocab_size, temp, top_k, top_p);
        emitted = cpu_draw_probs(probs, lane_u_sample[draft_len]);
    }
    out.accepted = accepted;
    out.rejected = draft_len - accepted;
    out.needs_rollback = (accepted < draft_len) ? 1 : 0;
    out.emitted_token = emitted;
    for (int i = 0; i < accepted; ++i) out.committed_tokens[i] = lane_drafts[i];
    out.committed_tokens[accepted] = emitted;
    return out;
}

void test_fast_sm120_topk_sampler_parity_and_bench() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 1. Exhaustive exact match vs sample_bf16_cpu across top_k in {1, 5, 20, 64},
    //    top_p in {0.5, 0.95, 1.0}, temperature in {0.6, 1.0}, ties, and B in {1, 4, 16}.
    {
        constexpr int kV = 4099; // non-multiple of 8 to exercise aligned/unaligned + tail!
        const int top_ks[] = {1, 5, 20, 64};
        const float top_ps[] = {0.5f, 0.95f, 1.0f};
        const float temps[] = {0.6f, 1.0f};
        const int batches[] = {1, 4, 16};

        std::mt19937 rng(0x175A175Au);
        std::normal_distribution<float> norm(0.0f, 2.5f);
        std::uniform_real_distribution<double> udist(0.0, 0.999999);

        const std::size_t ws_bytes = test_batched_sampler_ws_bytes(16, kV, /*include_radix=*/true);
        GpuBuf<uint8_t> d_ws(ws_bytes);
        GpuBuf<__nv_bfloat16> d_logits(static_cast<std::size_t>(16) * kV);
        GpuBuf<int32_t> d_out(16);
        GpuBuf<float> d_temps(16);
        GpuBuf<int32_t> d_topks(16);
        GpuBuf<float> d_topps(16);
        GpuBuf<double> d_us(16);

        int total_checked = 0;
        int mismatches = 0;
        for (int B : batches) {
            std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(B) * kV);
            for (int r = 0; r < B; ++r) {
                for (int j = 0; j < kV; ++j) {
                    h_logits[static_cast<std::size_t>(r) * kV + j] = __float2bfloat16_rn(norm(rng));
                }
                // Inject dense exact ties near the top to stress lower-ID tie-breaking!
                const __nv_bfloat16 tie_hi = __float2bfloat16_rn(7.5f);
                const __nv_bfloat16 tie_mid = __float2bfloat16_rn(6.25f);
                for (int t = 0; t < 12; ++t) {
                    const int idx = ((r * 97 + t * 331) % (kV - 16)) + 8;
                    h_logits[static_cast<std::size_t>(r) * kV + idx] = (t < 4) ? tie_hi : tie_mid;
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(),
                                       h_logits.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyHostToDevice, stream));

            for (int tk : top_ks) {
                for (float tp : top_ps) {
                    for (float temp : temps) {
                        std::vector<float> h_t(static_cast<std::size_t>(B), temp);
                        std::vector<int32_t> h_k(static_cast<std::size_t>(B), tk);
                        std::vector<float> h_p(static_cast<std::size_t>(B), tp);
                        std::vector<double> h_u(static_cast<std::size_t>(B));
                        for (int r = 0; r < B; ++r) h_u[static_cast<std::size_t>(r)] = udist(rng);

                        CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_t.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_k.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_p.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_u.data(), B * sizeof(double), cudaMemcpyHostToDevice, stream));

                        q4::engine::launch_sample_bf16_batched(
                            d_logits.ptr, d_out.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                            B, kV, d_ws.ptr, ws_bytes, stream, /*allow_radix_fallback=*/false);
                        CHECK_CUDA(cudaGetLastError());

                        std::vector<int32_t> h_out(static_cast<std::size_t>(B));
                        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));

                        for (int r = 0; r < B; ++r) {
                            const auto probs = cpu_target_probs_bf16(
                                h_logits.data() + static_cast<std::size_t>(r) * kV, kV,
                                h_t[static_cast<std::size_t>(r)], h_k[static_cast<std::size_t>(r)],
                                h_p[static_cast<std::size_t>(r)]);
                            const int32_t exp_tok = cpu_draw_probs(probs, h_u[static_cast<std::size_t>(r)]);
                            if (h_out[static_cast<std::size_t>(r)] != exp_tok) {
                                ++mismatches;
                            }
                            ++total_checked;
                        }
                    }
                }
            }
        }

        // Also test mixed batch with greedy (temp<=0), fast top_k=20, and radix fallback (top_k=0 and top_k=80).
        {
            constexpr int B = 4;
            std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(B) * kV);
            for (auto& v : h_logits) v = __float2bfloat16_rn(norm(rng));
            std::vector<float> h_t = {0.0f, 1.0f, 0.8f, 1.0f};
            std::vector<int32_t> h_k = {0, 20, 0, 80};
            std::vector<float> h_p = {1.0f, 0.95f, 0.9f, 0.95f};
            std::vector<double> h_u = {0.5, 0.37, 0.61, 0.19};

            CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), h_logits.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_t.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_k.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_p.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_u.data(), B * sizeof(double), cudaMemcpyHostToDevice, stream));

            q4::engine::launch_sample_bf16_batched(
                d_logits.ptr, d_out.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                B, kV, d_ws.ptr, ws_bytes, stream, /*allow_radix_fallback=*/true);
            CHECK_CUDA(cudaGetLastError());

            std::vector<int32_t> h_out(B);
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int r = 0; r < B; ++r) {
                const auto probs = cpu_target_probs_bf16(
                    h_logits.data() + static_cast<std::size_t>(r) * kV, kV, h_t[r], h_k[r], h_p[r]);
                const int32_t exp_tok = cpu_draw_probs(probs, h_u[r]);
                if (h_out[r] != exp_tok) ++mismatches;
                ++total_checked;
            }
        }

        // Also test adversarial distributions for the register-cached compact-sort first pass:
        // (a) all-equal logits (triggers >512 candidate wave-flush fallback!),
        // (b) all -INF logits,
        // (c) mixed -0.0 / +0.0 / NaN / ties at top-K boundary,
        // (d) 600 exact ties at the maximum value (wave-flush fallback + exact tie-break by lowest index).
        {
            constexpr int B = 4;
            std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(B) * kV);
            // Row 0: all equal 3.5f
            for (int j = 0; j < kV; ++j) h_logits[0 * kV + j] = __float2bfloat16_rn(3.5f);
            // Row 1: all -INF
            for (int j = 0; j < kV; ++j) h_logits[1 * kV + j] = __float2bfloat16_rn(-INFINITY);
            // Row 2: -0.0 / +0.0 / NaN / few finite highs
            for (int j = 0; j < kV; ++j) {
                if ((j % 97) == 0) h_logits[2 * kV + j] = __float2bfloat16_rn(NAN);
                else if ((j & 1) == 0) h_logits[2 * kV + j] = __float2bfloat16_rn(-0.0f);
                else h_logits[2 * kV + j] = __float2bfloat16_rn(0.0f);
            }
            h_logits[2 * kV + 17] = __float2bfloat16_rn(5.0f);
            h_logits[2 * kV + 3100] = __float2bfloat16_rn(5.0f);
            h_logits[2 * kV + 5] = __float2bfloat16_rn(4.5f);
            // Row 3: 600 tied highs at 7.0f + background -2.0f (>512 candidates per block!)
            for (int j = 0; j < kV; ++j) {
                h_logits[3 * kV + j] = (j < 600) ? __float2bfloat16_rn(7.0f) : __float2bfloat16_rn(-2.0f);
            }

            std::vector<float> h_t = {1.0f, 1.0f, 0.8f, 1.0f};
            std::vector<int32_t> h_k = {20, 20, 1, 64};
            std::vector<float> h_p = {0.95f, 0.95f, 1.0f, 0.90f};
            std::vector<double> h_u = {0.42, 0.0, 0.77, 0.63};

            CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), h_logits.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_t.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_k.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_p.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_u.data(), B * sizeof(double), cudaMemcpyHostToDevice, stream));

            q4::engine::launch_sample_bf16_batched(
                d_logits.ptr, d_out.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                B, kV, d_ws.ptr, ws_bytes, stream, /*allow_radix_fallback=*/false);
            CHECK_CUDA(cudaGetLastError());

            std::vector<int32_t> h_out(B);
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int r = 0; r < B; ++r) {
                const auto probs = cpu_target_probs_bf16(
                    h_logits.data() + static_cast<std::size_t>(r) * kV, kV, h_t[r], h_k[r], h_p[r]);
                const int32_t exp_tok = cpu_draw_probs(probs, h_u[r]);
                if (h_out[r] != exp_tok) {
                    std::cerr << "[FAIL] adversarial fast_topk row=" << r
                              << " got=" << h_out[r] << " exp=" << exp_tok << "\n";
                    ++mismatches;
                }
                ++total_checked;
            }
        }

        check_true(mismatches == 0, "fast SM120 top-K/top-P batched sampler must match CPU bit-for-bit");
        std::cout << "[INFO] fast_sampler_parity checked=" << total_checked
                  << " mismatches=" << mismatches << "\n";
    }

    // 2. Full Qwen4 vocab (248,320) numerical match + SM120 latency benchmark for B=1, 4, 16 (strictly < 16 MiB).
    {
        constexpr int kFullV = 248320;
        constexpr int kMaxB = 16; // 16 * 248320 * 2 = 7.95 MiB; + fast ws (~520 KiB) < 9 MiB
        const std::size_t ws_bytes = test_batched_sampler_ws_bytes(kMaxB, kFullV, /*include_radix=*/false);
        GpuBuf<uint8_t> d_ws(ws_bytes);
        GpuBuf<__nv_bfloat16> d_logits(static_cast<std::size_t>(kMaxB) * kFullV);
        GpuBuf<int32_t> d_out(kMaxB);
        GpuBuf<float> d_temps(kMaxB);
        GpuBuf<int32_t> d_topks(kMaxB);
        GpuBuf<float> d_topps(kMaxB);
        GpuBuf<double> d_us(kMaxB);

        std::mt19937 rng(0x248320u);
        std::normal_distribution<float> norm(0.0f, 3.0f);
        std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(kMaxB) * kFullV);
        for (auto& v : h_logits) v = __float2bfloat16_rn(norm(rng));
        CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice, stream));

        std::vector<float> h_t(kMaxB, 1.0f);
        std::vector<int32_t> h_k(kMaxB, 20);
        std::vector<float> h_p(kMaxB, 0.95f);
        std::vector<double> h_u(kMaxB);
        for (int i = 0; i < kMaxB; ++i) h_u[i] = 0.05 + 0.055 * i;
        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_t.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_k.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_p.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_u.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));

        for (int B : {1, 4, 16}) {
            CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
            q4::engine::launch_sample_bf16_batched(
                d_logits.ptr, d_out.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                B, kFullV, d_ws.ptr, ws_bytes, stream, /*allow_radix_fallback=*/false);
            std::vector<int32_t> h_out(static_cast<std::size_t>(B));
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            int full_mm = 0;
            for (int r = 0; r < B; ++r) {
                const auto probs = cpu_target_probs_bf16(
                    h_logits.data() + static_cast<std::size_t>(r) * kFullV, kFullV, 1.0f, 20, 0.95f);
                if (h_out[r] != cpu_draw_probs(probs, h_u[r])) ++full_mm;
            }
            check_true(full_mm == 0, "full 248320-vocab fast sampler must match CPU bit-for-bit");

            // Benchmark steady-state GPU latency (50 warmups, 200 timed launches).
            for (int i = 0; i < 50; ++i) {
                q4::engine::launch_sample_bf16_batched(
                    d_logits.ptr, d_out.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                    B, kFullV, d_ws.ptr, ws_bytes, stream, /*allow_radix_fallback=*/false);
            }
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            constexpr int kIters = 200;
            for (int i = 0; i < kIters; ++i) {
                q4::engine::launch_sample_bf16_batched(
                    d_logits.ptr, d_out.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                    B, kFullV, d_ws.ptr, ws_bytes, stream, /*allow_radix_fallback=*/false);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us = (static_cast<double>(ms) * 1000.0) / kIters;
            std::cout << "[BENCH] launch_sample_bf16_batched(V=248320, B=" << B
                      << ", top_k=20, top_p=0.95): " << us << " us\n";
        }
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

void test_mtp_verify_stochastic_bf16_lossless_and_multilane() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 1. Statistical proof of exact lossless rejection sampling over 24,000 draws:
    //    temperature=1.0, top_k=20, top_p=0.95 with:
    //      - Lane 0: high-probability draft (top-1 token)
    //      - Lane 1: low-probability draft (10th token in top-20)
    //      - Lane 2: outside-support draft (p(d) == 0.0)
    //      - Lane 3: guaranteed accept on t=0..2 testing bonus step t=3 distribution
    {
        constexpr int kV = 256;
        constexpr int kB = 4;
        constexpr int kK = 3;
        constexpr int kSteps = kK + 1;
        constexpr int kNumDraws = 24000;

        std::mt19937 rng(0x570C4A57u);
        std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(kSteps * kB) * kV);
        for (int i = 0; i < kV; ++i) {
            // Smooth Zipf-like spectrum with ~15 tokens inside top_p=0.95 of top_k=20.
            float v = (i < 24) ? (4.0f - 0.22f * static_cast<float>(i)) : -8.0f;
            const __nv_bfloat16 bf = __float2bfloat16_rn(v);
            for (int t = 0; t < kSteps; ++t) {
                for (int b = 0; b < kB; ++b) {
                    // For lane 3 steps t=0..2 make token 0 have ~100% prob so bonus step t=3 is always reached.
                    if (b == 3 && t < kK) {
                        h_logits[static_cast<std::size_t>(t * kB + b) * kV + i] =
                            __float2bfloat16_rn(i == 0 ? 30.0f : -30.0f);
                    } else {
                        h_logits[static_cast<std::size_t>(t * kB + b) * kV + i] = bf;
                    }
                }
            }
        }

        const auto exact_p = cpu_target_probs_bf16(h_logits.data(), kV, 1.0f, 20, 0.95f);
        // Pick high-prob (token 0), low-prob (token 9), and outside-support (token 200) drafts.
        std::vector<int32_t> h_drafts = {
            0, 0, 0,       // lane 0: high-prob draft
            9, 9, 9,       // lane 1: low-prob draft
            200, 200, 200, // lane 2: outside-support draft (p(200) == 0)
            0, 0, 0,       // lane 3: always accepts t=0..2, samples bonus at t=3
        };
        std::vector<float> h_temps(kB, 1.0f);
        std::vector<int32_t> h_topks(kB, 20);
        std::vector<float> h_topps(kB, 0.95f);

        const std::size_t ws_bytes = test_batched_sampler_ws_bytes(kB * kSteps, kV, false);
        GpuBuf<uint8_t> d_ws(ws_bytes);
        GpuBuf<__nv_bfloat16> d_logits(h_logits.size());
        GpuBuf<int32_t> d_drafts(h_drafts.size());
        GpuBuf<float> d_temps(kB);
        GpuBuf<int32_t> d_topks(kB);
        GpuBuf<float> d_topps(kB);
        GpuBuf<double> d_ua(kB * kK);
        GpuBuf<double> d_us(kB * kSteps);
        GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out(kB);

        CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_drafts.ptr, h_drafts.data(), d_drafts.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_temps.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_topks.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_topps.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));

        // Batch 200 draws per sync? Keep simple: run 60 batches of B_stat=400? Even simpler:
        // launch 6000 iterations with kB=4 (or run 12000 draws in chunks of B=60 -> 200 launches!).
        // With B=60 (15 replicas of each of the 4 cases), 24,000 draws per case = 1600 launches (~40 ms)!
        constexpr int kRep = 16;
        constexpr int kStatB = kB * kRep; // 64 lanes (16 per case)
        constexpr int kIters = kNumDraws / kRep; // 1500 launches -> 24,000 draws per case!
        std::vector<__nv_bfloat16> h_stat_logits(static_cast<std::size_t>(kSteps * kStatB) * kV);
        std::vector<int32_t> h_stat_drafts(static_cast<std::size_t>(kStatB) * kK);
        std::vector<float> h_stat_t(kStatB, 1.0f);
        std::vector<int32_t> h_stat_k(kStatB, 20);
        std::vector<float> h_stat_p(kStatB, 0.95f);
        for (int rep = 0; rep < kRep; ++rep) {
            for (int c = 0; c < kB; ++c) {
                const int lane = rep * kB + c;
                for (int d = 0; d < kK; ++d) {
                    h_stat_drafts[lane * kK + d] = h_drafts[c * kK + d];
                }
                for (int t = 0; t < kSteps; ++t) {
                    std::memcpy(
                        h_stat_logits.data() + static_cast<std::size_t>(t * kStatB + lane) * kV,
                        h_logits.data() + static_cast<std::size_t>(t * kB + c) * kV,
                        static_cast<std::size_t>(kV) * sizeof(__nv_bfloat16));
                }
            }
        }

        const std::size_t sws_bytes = test_batched_sampler_ws_bytes(kStatB * kSteps, kV, false);
        GpuBuf<uint8_t> d_sws(sws_bytes);
        GpuBuf<__nv_bfloat16> d_slogits(h_stat_logits.size());
        GpuBuf<int32_t> d_sdrafts(h_stat_drafts.size());
        GpuBuf<float> d_stemps(kStatB);
        GpuBuf<int32_t> d_stopks(kStatB);
        GpuBuf<float> d_stopps(kStatB);
        GpuBuf<double> d_sua(kStatB * kK);
        GpuBuf<double> d_sus(kStatB * kSteps);
        GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_sout(kStatB);

        CHECK_CUDA(cudaMemcpyAsync(d_slogits.ptr, h_stat_logits.data(), d_slogits.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sdrafts.ptr, h_stat_drafts.data(), d_sdrafts.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_stemps.ptr, h_stat_t.data(), d_stemps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_stopks.ptr, h_stat_k.data(), d_stopks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_stopps.ptr, h_stat_p.data(), d_stopps.bytes, cudaMemcpyHostToDevice, stream));

        std::array<std::vector<int>, kB> counts;
        for (int c = 0; c < kB; ++c) counts[c].assign(kV, 0);
        std::vector<double> h_ua(kStatB * kK);
        std::vector<double> h_us(kStatB * kSteps);
        std::vector<q4::engine::MtpVerifyDeviceOutput> h_sout(kStatB);
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        int outside_support_accepts = 0;

        for (int iter = 0; iter < kIters; ++iter) {
            for (double& u : h_ua) {
                double v = udist(rng);
                u = (v >= 1.0) ? std::nextafter(1.0, 0.0) : v;
            }
            for (double& u : h_us) {
                double v = udist(rng);
                u = (v >= 1.0) ? std::nextafter(1.0, 0.0) : v;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_sua.ptr, h_ua.data(), d_sua.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_sus.ptr, h_us.data(), d_sus.bytes, cudaMemcpyHostToDevice, stream));
            q4::engine::launch_mtp_verify_stochastic_bf16(
                d_slogits.ptr, d_sdrafts.ptr, d_stemps.ptr, d_stopks.ptr, d_stopps.ptr,
                d_sua.ptr, d_sus.ptr, d_sout.ptr, kStatB, kK, kV,
                d_sws.ptr, sws_bytes, stream, kStatB, /*allow_radix_fallback=*/false);
            CHECK_CUDA(cudaMemcpyAsync(h_sout.data(), d_sout.ptr, d_sout.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            for (int rep = 0; rep < kRep; ++rep) {
                for (int c = 0; c < kB; ++c) {
                    const auto& r = h_sout[rep * kB + c];
                    if (c < 3) {
                        // First committed token committed_tokens[0] must follow exact target p(x)!
                        const int32_t tok0 = r.committed_tokens[0];
                        if (tok0 >= 0 && tok0 < kV) ++counts[c][tok0];
                        if (c == 2 && r.accepted > 0) ++outside_support_accepts;
                    } else {
                        // Lane 3 always accepts 3 drafts; bonus token emitted_token follows exact p(x)!
                        const int32_t bonus = r.emitted_token;
                        if (bonus >= 0 && bonus < kV) ++counts[c][bonus];
                    }
                }
            }
        }

        double max_abs_err = 0.0;
        for (int c = 0; c < kB; ++c) {
            double case_max_err = 0.0;
            for (int i = 0; i < kV; ++i) {
                const double emp = static_cast<double>(counts[c][i]) / static_cast<double>(kNumDraws);
                const double err = std::abs(emp - exact_p[i]);
                case_max_err = std::max(case_max_err, err);
                max_abs_err = std::max(max_abs_err, err);
            }
            std::cout << "[INFO] lossless_mtp_verify case=" << c
                      << " draws=" << kNumDraws << " max_abs_prob_err=" << case_max_err << "\n";
        }
        check_true(outside_support_accepts == 0, "outside-support draft must never be accepted");
        check_true(max_abs_err < 0.015,
                   "24,000-draw empirical MTP rejection sampling distribution must match exact p(x) within 0.015");
    }

    // 2. Multi-lane B=4 stochastic verify with 0xDE-poisoned workspace, mixed (temp, top_k, top_p)
    //    including greedy, fast top_k<=64, radix fallback (top_k=0), and padded stride (B_active=3, stride=4).
    {
        constexpr int kV = 4099;
        constexpr int kB = 4;
        constexpr int kK = 3;
        constexpr int kSteps = kK + 1;

        std::mt19937 rng(0xB4DE0001u);
        std::normal_distribution<float> norm(0.0f, 2.5f);
        std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(kSteps * kB) * kV);
        for (auto& v : h_logits) v = __float2bfloat16_rn(norm(rng));

        // Force realistic mix of draft tokens (some top-1, some top-5, some outside support).
        std::vector<int32_t> h_drafts(kB * kK);
        for (int b = 0; b < kB; ++b) {
            for (int t = 0; t < kK; ++t) {
                const __nv_bfloat16* row = h_logits.data() + static_cast<std::size_t>(t * kB + b) * kV;
                int best_id = 0;
                float best_v = -INFINITY;
                for (int j = 0; j < kV; ++j) {
                    const float fv = __bfloat162float(row[j]);
                    if (fv > best_v) { best_v = fv; best_id = j; }
                }
                h_drafts[b * kK + t] = (t == 2 && b == 1) ? ((best_id + 123) % kV) : best_id;
            }
        }

        std::vector<float> h_temps = {0.0f, 1.0f, 0.7f, 1.0f};
        std::vector<int32_t> h_topks = {0, 20, 64, 0}; // lane 0 greedy, 1&2 fast top-K, 3 radix fallback
        std::vector<float> h_topps = {1.0f, 0.95f, 0.85f, 0.90f};
        std::vector<double> h_ua = {
            0.1, 0.2, 0.3,
            0.01, 0.99, 0.5,
            0.05, 0.05, 0.95,
            0.02, 0.98, 0.5,
        };
        std::vector<double> h_us = {
            0.2, 0.3, 0.4, 0.5,
            0.11, 0.42, 0.73, 0.84,
            0.19, 0.28, 0.67, 0.91,
            0.15, 0.55, 0.65, 0.75,
        };

        const std::size_t ws_bytes = test_batched_sampler_ws_bytes(kB * kSteps, kV, /*include_radix=*/true);
        GpuBuf<uint8_t> d_ws(ws_bytes);
        GpuBuf<__nv_bfloat16> d_logits(h_logits.size());
        GpuBuf<int32_t> d_drafts(h_drafts.size());
        GpuBuf<float> d_temps(kB);
        GpuBuf<int32_t> d_topks(kB);
        GpuBuf<float> d_topps(kB);
        GpuBuf<double> d_ua(h_ua.size());
        GpuBuf<double> d_us(h_us.size());
        GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out(kB);

        CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_out.ptr, 0xDE, d_out.bytes, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_drafts.ptr, h_drafts.data(), d_drafts.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_temps.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_topks.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_topps.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ua.ptr, h_ua.data(), d_ua.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));

        q4::engine::launch_mtp_verify_stochastic_bf16(
            d_logits.ptr, d_drafts.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr,
            d_ua.ptr, d_us.ptr, d_out.ptr, kB, kK, kV,
            d_ws.ptr, ws_bytes, stream, kB, /*allow_radix_fallback=*/true);
        CHECK_CUDA(cudaGetLastError());

        std::vector<q4::engine::MtpVerifyDeviceOutput> h_out(kB);
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int mm = 0;
        for (int b = 0; b < kB; ++b) {
            const auto exp = cpu_delta_verify_lane(
                h_logits.data(), kB, b, kK, kV, h_drafts.data() + b * kK,
                h_temps[b], h_topks[b], h_topps[b], h_ua.data() + b * kK, h_us.data() + b * kSteps);
            if (std::memcmp(&h_out[b], &exp, sizeof(exp)) != 0) ++mm;
        }
        check_true(mm == 0, "B=4 mixed stochastic MTP verify with 0xDE workspace must match CPU bit-for-bit");

        // Padded stride check: active_batch_size=3, batch_stride=4 (fast path only).
        CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
        q4::engine::launch_mtp_verify_stochastic_bf16(
            d_logits.ptr, d_drafts.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr,
            d_ua.ptr, d_us.ptr, d_out.ptr, /*batch_size=*/3, kK, kV,
            d_ws.ptr, ws_bytes, stream, /*batch_stride=*/4, /*allow_radix_fallback=*/false);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, 3 * sizeof(q4::engine::MtpVerifyDeviceOutput),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int pad_mm = 0;
        for (int b = 0; b < 3; ++b) {
            const auto exp = cpu_delta_verify_lane(
                h_logits.data(), 4, b, kK, kV, h_drafts.data() + b * kK,
                h_temps[b], h_topks[b], h_topps[b], h_ua.data() + b * kK, h_us.data() + b * kSteps);
            if (std::memcmp(&h_out[b], &exp, sizeof(exp)) != 0) ++pad_mm;
        }
        check_true(pad_mm == 0, "padded stride=4 active=3 stochastic MTP verify must match CPU bit-for-bit");
        std::cout << "[INFO] multilane_b4_stoch_verify mismatches=" << mm
                  << " padded_stride_mismatches=" << pad_mm << "\n";
    }

    // 3. Full Qwen4 vocab (248,320) stochastic MTP=3 verify benchmark for B=1 and B=4 (< 16 MiB).
    {
        constexpr int kFullV = 248320;
        constexpr int kK = 3;
        constexpr int kSteps = kK + 1;
        constexpr int kMaxB = 4; // 4 * 4 = 16 rows * 248320 * 2 = 7.95 MiB < 16 MiB
        const std::size_t ws_bytes = test_batched_sampler_ws_bytes(kMaxB * kSteps, kFullV, false);
        GpuBuf<uint8_t> d_ws(ws_bytes);
        GpuBuf<__nv_bfloat16> d_logits(static_cast<std::size_t>(kMaxB * kSteps) * kFullV);
        GpuBuf<int32_t> d_drafts(kMaxB * kK);
        GpuBuf<float> d_temps(kMaxB);
        GpuBuf<int32_t> d_topks(kMaxB);
        GpuBuf<float> d_topps(kMaxB);
        GpuBuf<double> d_ua(kMaxB * kK);
        GpuBuf<double> d_us(kMaxB * kSteps);
        GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out(kMaxB);

        std::mt19937 rng(0x37B01234u);
        std::normal_distribution<float> norm(0.0f, 3.0f);
        std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(kMaxB * kSteps) * kFullV);
        for (auto& v : h_logits) v = __float2bfloat16_rn(norm(rng));
        std::vector<int32_t> h_drafts(kMaxB * kK, 42);
        std::vector<float> h_t(kMaxB, 1.0f);
        std::vector<int32_t> h_k(kMaxB, 20);
        std::vector<float> h_p(kMaxB, 0.95f);
        std::vector<double> h_ua(kMaxB * kK, 0.35);
        std::vector<double> h_us(kMaxB * kSteps, 0.55);

        CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_drafts.ptr, h_drafts.data(), d_drafts.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_t.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_k.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_p.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ua.ptr, h_ua.data(), d_ua.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        for (int B : {1, 4}) {
            for (int i = 0; i < 50; ++i) {
                q4::engine::launch_mtp_verify_stochastic_bf16(
                    d_logits.ptr, d_drafts.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr,
                    d_ua.ptr, d_us.ptr, d_out.ptr, B, kK, kFullV,
                    d_ws.ptr, ws_bytes, stream, B, /*allow_radix_fallback=*/false);
            }
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            constexpr int kIters = 200;
            for (int i = 0; i < kIters; ++i) {
                q4::engine::launch_mtp_verify_stochastic_bf16(
                    d_logits.ptr, d_drafts.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr,
                    d_ua.ptr, d_us.ptr, d_out.ptr, B, kK, kFullV,
                    d_ws.ptr, ws_bytes, stream, B, /*allow_radix_fallback=*/false);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us = (static_cast<double>(ms) * 1000.0) / kIters;
            std::cout << "[BENCH] launch_mtp_verify_stochastic_bf16(V=248320, B=" << B
                      << ", K=3, top_k=20, top_p=0.95): " << us << " us\n";
        }
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

// Tests draft-only W4A16 symmetric INT4 lm_head quantization + fused LDG.E.256 argmax:
// 1. Exact bit-for-bit match of GPU quantize_lm_head_int4 vs CPU reference (packed + FP32 scales).
// 2. Exact match of launch_mtp_draft_lm_head_int4_argmax vs CPU INT4 ref for B in {1,2,3,4,5,8,12,16}
//    inside CUDA Graph replay with fixed-buffer overwrites + exact lower-ID tie-breaking.
// 3. >99% top-1 agreement vs BF16 lm_head argmax across 256 hidden vectors.
// 4. SM120 latency & effective bandwidth benchmark (< 16 MiB VRAM).
void test_draft_lm_head_int4_quantize_argmax_and_bench() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 1 + 2 + 3. Exact match + >99% BF16 top-1 agreement (N=2048, K=2048 => ~10.2 MiB total).
    {
        constexpr int kN = 2048;
        constexpr int kK = static_cast<int>(q4::engine::kHidden); // 2048
        constexpr int kWordsPerRow = kK / 8;                      // 256
        constexpr int kGroupsPerRow = kK / 128;                   // 16
        constexpr int kMaxB = 16;

        std::mt19937 rng(0x1474BEEFu);
        std::normal_distribution<float> w_dist(0.0f, 0.08f);
        std::normal_distribution<float> x_dist(0.0f, 0.5f);

        std::vector<uint16_t> h_w_bits(static_cast<std::size_t>(kN) * kK);
        for (auto& v : h_w_bits) v = q4::engine::mtp_f32_to_bf16_bits(w_dist(rng));
        // Zero row 0 to exercise amax == 0 edge case.
        std::fill(h_w_bits.begin(), h_w_bits.begin() + kK, q4::engine::mtp_f32_to_bf16_bits(0.0f));

        std::vector<uint32_t> h_packed_ref(static_cast<std::size_t>(kN) * kWordsPerRow);
        std::vector<float> h_scales_ref(static_cast<std::size_t>(kN) * kGroupsPerRow);
        q4::engine::mtp_quantize_lm_head_int4_cpu(h_w_bits, h_packed_ref, h_scales_ref, kN, kK);

        GpuBuf<__nv_bfloat16> d_w_bf16(static_cast<std::size_t>(kN) * kK);
        GpuBuf<uint32_t> d_w_packed(static_cast<std::size_t>(kN) * kWordsPerRow);
        GpuBuf<float> d_w_scales(static_cast<std::size_t>(kN) * kGroupsPerRow);
        GpuBuf<__nv_bfloat16> d_x(static_cast<std::size_t>(kMaxB) * kK);
        GpuBuf<int32_t> d_out_int4(kMaxB);
        GpuBuf<int32_t> d_out_bf16(kMaxB);
        const std::size_t ws_bytes =
            std::max<std::size_t>(
                q4::engine::mtp_draft_lm_head_int4_workspace_bytes(kMaxB, 188),
                static_cast<std::size_t>(kMaxB) * 752u * (sizeof(float) + sizeof(int32_t)) + 1024u);
        GpuBuf<uint8_t> d_ws(ws_bytes);

        CHECK_CUDA(cudaMemcpyAsync(d_w_bf16.ptr, h_w_bits.data(), d_w_bf16.bytes,
                                   cudaMemcpyHostToDevice, stream));
        q4::engine::quantize_lm_head_int4(
            d_w_bf16.ptr, d_w_packed.ptr, d_w_scales.ptr, kN, kK, stream);
        CHECK_CUDA(cudaGetLastError());

        std::vector<uint32_t> h_packed_gpu(h_packed_ref.size());
        std::vector<float> h_scales_gpu(h_scales_ref.size());
        CHECK_CUDA(cudaMemcpyAsync(h_packed_gpu.data(), d_w_packed.ptr, d_w_packed.bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_scales_gpu.data(), d_w_scales.ptr, d_w_scales.bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int packed_mm = 0;
        int scale_mm = 0;
        for (std::size_t i = 0; i < h_packed_ref.size(); ++i) {
            if (h_packed_gpu[i] != h_packed_ref[i]) ++packed_mm;
        }
        for (std::size_t i = 0; i < h_scales_ref.size(); ++i) {
            if (std::memcmp(&h_scales_gpu[i], &h_scales_ref[i], sizeof(float)) != 0) ++scale_mm;
        }
        check_true(packed_mm == 0, "quantize_lm_head_int4 packed words must match CPU bit-for-bit");
        check_true(scale_mm == 0, "quantize_lm_head_int4 FP32 scales must match CPU bit-for-bit");

        // Exact match vs CPU INT4 reference across B in {1, 2, 3, 4, 5, 8, 12, 16} inside CUDA Graph.
        const std::array<int, 8> kBs = {1, 2, 3, 4, 5, 8, 12, 16};
        int argmax_mm = 0;
        for (int b : kBs) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_int4.ptr,
                d_ws.ptr, ws_bytes, b, kN, kK, stream, 188);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint16_t> h_x_bits(static_cast<std::size_t>(b) * kK);
            std::vector<int32_t> h_out_gpu(static_cast<std::size_t>(b));
            std::vector<int32_t> h_out_ref(static_cast<std::size_t>(b));
            for (int iter = 0; iter < 6; ++iter) {
                for (int r = 0; r < b; ++r) {
                    // Add a strong realistic projection along a random vocab row so top-1 is well-defined.
                    const int target_row = 1 + static_cast<int>(rng() % (kN - 1));
                    for (int j = 0; j < kK; ++j) {
                        const float wv = q4::engine::mtp_bf16_bits_to_f32(
                            h_w_bits[static_cast<std::size_t>(target_row) * kK + j]);
                        h_x_bits[static_cast<std::size_t>(r) * kK + j] =
                            q4::engine::mtp_f32_to_bf16_bits(wv * 4.0f + x_dist(rng) * 0.25f);
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x_bits.data(),
                                           h_x_bits.size() * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_out_gpu.data(), d_out_int4.ptr,
                                           static_cast<std::size_t>(b) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                q4::engine::mtp_draft_lm_head_int4_argmax_cpu(
                    h_x_bits, h_packed_ref, h_scales_ref, h_out_ref,
                    static_cast<std::size_t>(b), kN, kK);
                for (int r = 0; r < b; ++r) {
                    if (h_out_gpu[r] != h_out_ref[r]) ++argmax_mm;
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }
        check_true(argmax_mm == 0,
                   "launch_mtp_draft_lm_head_int4_argmax CUDA Graph must match CPU INT4 ref");

        // Odd-N / non-multiple-of-16 consistency check (exercises B=1 odd-n tail & B=2..8 MMA masking).
        {
            constexpr int kOddN = 1037;
            int odd_mm = 0;
            for (int b : kBs) {
                std::vector<uint16_t> h_x_odd(static_cast<std::size_t>(b) * kK);
                std::vector<int32_t> h_got(static_cast<std::size_t>(b));
                std::vector<int32_t> h_ref(static_cast<std::size_t>(b));
                for (int r = 0; r < b; ++r) {
                    // Force last row (kOddN - 1) to win on lane 0 to exercise exact odd-row tail!
                    const int target_row = (r == 0) ? (kOddN - 1) : (1 + ((r * 211 + b * 37) % (kOddN - 1)));
                    for (int j = 0; j < kK; ++j) {
                        const float wv = q4::engine::mtp_bf16_bits_to_f32(
                            h_w_bits[static_cast<std::size_t>(target_row) * kK + j]);
                        h_x_odd[static_cast<std::size_t>(r) * kK + j] =
                            q4::engine::mtp_f32_to_bf16_bits(wv * 4.5f + x_dist(rng) * 0.2f);
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x_odd.data(),
                                           h_x_odd.size() * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream));
                q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                    d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_int4.ptr,
                    d_ws.ptr, ws_bytes, b, kOddN, kK, stream, 188);
                CHECK_CUDA(cudaMemcpyAsync(h_got.data(), d_out_int4.ptr,
                                           static_cast<std::size_t>(b) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                q4::engine::mtp_draft_lm_head_int4_argmax_cpu(
                    h_x_odd, h_packed_ref, h_scales_ref, h_ref,
                    static_cast<std::size_t>(b), kOddN, kK);
                for (int r = 0; r < b; ++r) {
                    if (h_got[r] != h_ref[r]) ++odd_mm;
                }
            }
            std::cout << "[INFO] draft_lm_head_int4 odd_n=" << kOddN
                      << " B={1,2,3,4,5,8,12,16} mismatches=" << odd_mm << "\n";
            check_true(odd_mm == 0, "INT4 draft argmax odd-N parity mismatch");
        }

        // Exact lower-ID tie-breaking check: duplicate row 17 into row 1001 -> row 17 MUST win.
        {
            CHECK_CUDA(cudaMemcpyAsync(d_w_packed.ptr + 1001 * kWordsPerRow,
                                       d_w_packed.ptr + 17 * kWordsPerRow,
                                       kWordsPerRow * sizeof(uint32_t),
                                       cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_w_scales.ptr + 1001 * kGroupsPerRow,
                                       d_w_scales.ptr + 17 * kGroupsPerRow,
                                       kGroupsPerRow * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            std::vector<uint16_t> h_x_tie(static_cast<std::size_t>(4) * kK);
            for (int r = 0; r < 4; ++r) {
                for (int j = 0; j < kK; ++j) {
                    h_x_tie[static_cast<std::size_t>(r) * kK + j] = q4::engine::mtp_f32_to_bf16_bits(
                        q4::engine::mtp_bf16_bits_to_f32(h_w_bits[17 * kK + j]) * 10.0f);
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x_tie.data(), h_x_tie.size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream));
            // Verify tie-breaking for BOTH B=1 (2row) and B=4 (MMA)!
            q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_int4.ptr,
                d_ws.ptr, ws_bytes, 1, kN, kK, stream, 188);
            int32_t tie_winner_b1 = -1;
            CHECK_CUDA(cudaMemcpyAsync(&tie_winner_b1, d_out_int4.ptr, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            check_true(tie_winner_b1 == 17, "INT4 draft argmax B=1 tie-break must select lower token ID");

            q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_int4.ptr,
                d_ws.ptr, ws_bytes, 4, kN, kK, stream, 188);
            std::array<int32_t, 4> tie_winner_b4{-1, -1, -1, -1};
            CHECK_CUDA(cudaMemcpyAsync(tie_winner_b4.data(), d_out_int4.ptr, 4 * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int r = 0; r < 4; ++r) {
                check_true(tie_winner_b4[r] == 17, "INT4 draft argmax B=4 MMA tie-break must select lower token ID");
            }
            // Restore row 1001 for BF16 agreement test.
            q4::engine::quantize_lm_head_int4(
                d_w_bf16.ptr, d_w_packed.ptr, d_w_scales.ptr, kN, kK, stream);
        }

        // >99% top-1 agreement vs original BF16 lm_head across 256 realistic hidden states.
        constexpr int kTrials = 256;
        int agree = 0;
        std::vector<uint16_t> h_x_batch(static_cast<std::size_t>(kMaxB) * kK);
        std::vector<int32_t> h_int4(kMaxB), h_bf16(kMaxB);
        for (int t0 = 0; t0 < kTrials; t0 += kMaxB) {
            for (int r = 0; r < kMaxB; ++r) {
                const int target_row = 1 + ((t0 + r) * 131) % (kN - 1);
                const int runner_up = 1 + ((t0 + r) * 313 + 7) % (kN - 1);
                for (int j = 0; j < kK; ++j) {
                    const float w1 = q4::engine::mtp_bf16_bits_to_f32(
                        h_w_bits[static_cast<std::size_t>(target_row) * kK + j]);
                    const float w2 = q4::engine::mtp_bf16_bits_to_f32(
                        h_w_bits[static_cast<std::size_t>(runner_up) * kK + j]);
                    h_x_batch[static_cast<std::size_t>(r) * kK + j] =
                        q4::engine::mtp_f32_to_bf16_bits(w1 * 1.5f + w2 * 0.7f + x_dist(rng) * 0.15f);
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x_batch.data(),
                                       h_x_batch.size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream));
            q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_int4.ptr,
                d_ws.ptr, ws_bytes, kMaxB, kN, kK, stream, 188);
            q4::engine::launch_lm_head_greedy_argmax_batched(
                d_x.ptr, d_w_bf16.ptr, d_out_bf16.ptr,
                d_ws.ptr, ws_bytes, kMaxB, kN, kK, stream, 188);
            CHECK_CUDA(cudaMemcpyAsync(h_int4.data(), d_out_int4.ptr, kMaxB * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_bf16.data(), d_out_bf16.ptr, kMaxB * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int r = 0; r < kMaxB; ++r) {
                if (h_int4[r] == h_bf16[r]) ++agree;
            }
        }
        const double agree_pct = 100.0 * static_cast<double>(agree) / static_cast<double>(kTrials);
        std::cout << "[INFO] draft_lm_head_int4 packed_mm=" << packed_mm
                  << " scale_mm=" << scale_mm << " argmax_mm=" << argmax_mm
                  << " bf16_top1_agree=" << agree << "/" << kTrials
                  << " (" << agree_pct << "%)\n";
        check_true(agree_pct > 99.0, "INT4 draft lm_head top-1 agreement vs BF16 must exceed 99%");
    }

    // 4. SM120 latency & bandwidth microbenchmark strictly < 16 MiB VRAM (N=12288, K=2048 => 12.75 MiB).
    {
        constexpr int kBenchN = 12288;
        constexpr int kK = static_cast<int>(q4::engine::kHidden); // 2048
        constexpr int kMaxB = 16;
        GpuBuf<uint32_t> d_w_packed(static_cast<std::size_t>(kBenchN) * (kK / 8));
        GpuBuf<float> d_w_scales(static_cast<std::size_t>(kBenchN) * (kK / 128));
        GpuBuf<__nv_bfloat16> d_x(static_cast<std::size_t>(kMaxB) * kK);
        GpuBuf<int32_t> d_out(kMaxB);
        const std::size_t ws_bytes = q4::engine::mtp_draft_lm_head_int4_workspace_bytes(kMaxB, 188);
        GpuBuf<uint8_t> d_ws(ws_bytes);

        CHECK_CUDA(cudaMemsetAsync(d_w_packed.ptr, 0x89, d_w_packed.bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_w_scales.ptr, 0x3D, d_w_scales.bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_x.ptr, 0x3C, d_x.bytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        const double bytes_moved = static_cast<double>(d_w_packed.bytes + d_w_scales.bytes);
        const double full_vocab_bytes = static_cast<double>(q4::engine::kMtpDraftLmHeadTotalBytes);
        constexpr int kGraphRepeat = 20; // amortize graph launch overhead to measure steady-state kernel time

        for (int b : {1, 2, 4, 8, 16}) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < kGraphRepeat; ++r) {
                q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                    d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out.ptr,
                    d_ws.ptr, ws_bytes, b, kBenchN, kK, stream, 188);
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            for (int i = 0; i < 5; ++i) {
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
            }
            double best_us = 1e9;
            constexpr int kBursts = 6;
            constexpr int kIters = 10;
            for (int burst = 0; burst < kBursts; ++burst) {
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < kIters; ++i) {
                    CHECK_CUDA(cudaGraphLaunch(exec, stream));
                }
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                const double us = (static_cast<double>(ms) * 1000.0) / (kIters * kGraphRepeat);
                if (us < best_us) best_us = us;
            }
            const double us = best_us;
            const double gbps = (bytes_moved / 1e9) / (us / 1e6);
            const double est_full_us = (full_vocab_bytes / 1e9) / (gbps / 1e6);
            std::cout << "[BENCH] draft_lm_head_int4_argmax_graph(N=" << kBenchN << ", K=2048, B=" << b
                      << "): " << us << " us (" << gbps << " GB/s, full-248k est="
                      << est_full_us << " us)\n";
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }

        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    // 5. Direct head-to-head BF16 vs INT4 argmax comparison + quantize_lm_head_int4 startup benchmark
    //    at identical N=2560, K=2048 (BF16=10 MiB + INT4=2.66 MiB => ~12.8 MiB < 16 MiB).
    {
        constexpr int kCmpN = 2560;
        constexpr int kK = static_cast<int>(q4::engine::kHidden); // 2048
        constexpr int kGraphRepeat = 20;
        GpuBuf<__nv_bfloat16> d_bf16_w(static_cast<std::size_t>(kCmpN) * kK);
        GpuBuf<uint32_t> d_w_packed(static_cast<std::size_t>(kCmpN) * (kK / 8));
        GpuBuf<float> d_w_scales(static_cast<std::size_t>(kCmpN) * (kK / 128));
        GpuBuf<__nv_bfloat16> d_x(kK);
        GpuBuf<int32_t> d_out(1);
        const std::size_t ws_bytes = q4::engine::mtp_draft_lm_head_int4_workspace_bytes(1, 188);
        GpuBuf<uint8_t> d_ws(ws_bytes);

        CHECK_CUDA(cudaMemsetAsync(d_bf16_w.ptr, 0x3C, d_bf16_w.bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_x.ptr, 0x3C, d_x.bytes, stream));
        q4::engine::quantize_lm_head_int4(d_bf16_w.ptr, d_w_packed.ptr, d_w_scales.ptr, kCmpN, kK, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));

        // 5a. Startup quantization latency (extrapolated to full 248,320 vocab).
        for (int i = 0; i < 10; ++i) {
            q4::engine::quantize_lm_head_int4(d_bf16_w.ptr, d_w_packed.ptr, d_w_scales.ptr, kCmpN, kK, stream);
        }
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        constexpr int kQuantIters = 50;
        for (int i = 0; i < kQuantIters; ++i) {
            q4::engine::quantize_lm_head_int4(d_bf16_w.ptr, d_w_packed.ptr, d_w_scales.ptr, kCmpN, kK, stream);
        }
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_q = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_q, ev0, ev1));
        const double us_q = (static_cast<double>(ms_q) * 1000.0) / kQuantIters;
        const double est_full_quant_ms =
            (us_q * (static_cast<double>(q4::engine::kVocab) / static_cast<double>(kCmpN))) / 1000.0;
        std::cout << "[BENCH] quantize_lm_head_int4(N=" << kCmpN << ", K=2048): " << us_q
                  << " us (full-248k est=" << est_full_quant_ms << " ms)\n";

        // 5b. Head-to-head B=1 CUDA Graph replay: INT4 draft argmax vs BF16 target argmax.
        cudaGraph_t g_int4 = nullptr, g_bf16 = nullptr;
        cudaGraphExec_t e_int4 = nullptr, e_bf16 = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < kGraphRepeat; ++r) {
            q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out.ptr,
                d_ws.ptr, ws_bytes, 1, kCmpN, kK, stream, 188);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_int4));
        CHECK_CUDA(cudaGraphInstantiate(&e_int4, g_int4, nullptr, nullptr, 0));

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < kGraphRepeat; ++r) {
            q4::engine::launch_lm_head_greedy_argmax_batched(
                d_x.ptr, d_bf16_w.ptr, d_out.ptr,
                d_ws.ptr, ws_bytes, 1, kCmpN, kK, stream, 188);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_bf16));
        CHECK_CUDA(cudaGraphInstantiate(&e_bf16, g_bf16, nullptr, nullptr, 0));

        for (int i = 0; i < 5; ++i) {
            CHECK_CUDA(cudaGraphLaunch(e_int4, stream));
            CHECK_CUDA(cudaGraphLaunch(e_bf16, stream));
        }
        constexpr int kBursts = 6;
        constexpr int kIters = 10;
        double us_i4 = 1e9, us_bf = 1e9;
        for (int burst = 0; burst < kBursts; ++burst) {
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) CHECK_CUDA(cudaGraphLaunch(e_int4, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_i4 = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_i4, ev0, ev1));
            const double cur_i4 = (static_cast<double>(ms_i4) * 1000.0) / (kIters * kGraphRepeat);
            if (cur_i4 < us_i4) us_i4 = cur_i4;

            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) CHECK_CUDA(cudaGraphLaunch(e_bf16, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_bf = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_bf, ev0, ev1));
            const double cur_bf = (static_cast<double>(ms_bf) * 1000.0) / (kIters * kGraphRepeat);
            if (cur_bf < us_bf) us_bf = cur_bf;
        }
        std::cout << "[BENCH] head-to-head B=1 L2-hot (N=" << kCmpN << ", K=2048): INT4=" << us_i4
                  << " us vs BF16=" << us_bf << " us (ratio=" << (us_bf / us_i4) << "x)\n";

        CHECK_CUDA(cudaGraphExecDestroy(e_int4));
        CHECK_CUDA(cudaGraphDestroy(g_int4));
        CHECK_CUDA(cudaGraphExecDestroy(e_bf16));
        CHECK_CUDA(cudaGraphDestroy(g_bf16));
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

// Verifies K=4 and K=5 greedy (mtp_verify_drafts) and stochastic (launch_mtp_verify_stochastic_bf16)
// verification, including CUDA Graph replay and exact 44-byte MtpVerifyDeviceOutput match.
void test_mtp_k4_k5_greedy_and_stochastic_verify() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    for (int K : {4, 5}) {
        // 1. Greedy mtp_verify_drafts inside CUDA Graph for B=1 and B=4 (step-major).
        for (int B : {1, 4}) {
            const bool step_major = (B > 1);
            GpuBuf<int32_t> d_draft(static_cast<std::size_t>(B) * K);
            GpuBuf<int32_t> d_target(static_cast<std::size_t>(B) * K);
            GpuBuf<int32_t> d_bonus(static_cast<std::size_t>(B));
            GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out(static_cast<std::size_t>(B));

            q4::engine::MtpVerifyParams vp{};
            vp.batch_size = B;
            vp.draft_len = K;
            vp.vocab_size = static_cast<int>(q4::engine::kVocab);
            vp.greedy = true;
            vp.draft_tokens = d_draft.ptr;
            vp.target_tokens = d_target.ptr;
            vp.bonus_tokens = d_bonus.ptr;
            vp.target_stride = step_major ? B : 0;
            vp.out_results = d_out.ptr;

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            q4::engine::mtp_verify_drafts(vp, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<int32_t> h_draft(static_cast<std::size_t>(B) * K);
            std::vector<int32_t> h_target(static_cast<std::size_t>(B) * K);
            std::vector<int32_t> h_bonus(static_cast<std::size_t>(B));
            std::vector<q4::engine::MtpVerifyDeviceOutput> h_out(static_cast<std::size_t>(B));

            int greedy_mm = 0;
            for (int iter = 0; iter < 12; ++iter) {
                for (int b = 0; b < B; ++b) {
                    const int want_acc = (iter + b) % (K + 1);
                    for (int d = 0; d < K; ++d) {
                        const int32_t dt = 500 + iter * 17 + b * 100 + d;
                        const int32_t tt = (d < want_acc) ? dt : (dt + 9);
                        h_draft[static_cast<std::size_t>(b) * K + d] = dt;
                        if (step_major) h_target[static_cast<std::size_t>(d) * B + b] = tt;
                        else h_target[static_cast<std::size_t>(b) * K + d] = tt;
                    }
                    h_bonus[b] = 90000 + iter * 11 + b;
                }
                CHECK_CUDA(cudaMemcpyAsync(d_draft.ptr, h_draft.data(), d_draft.bytes,
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_target.ptr, h_target.data(), d_target.bytes,
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_bonus.ptr, h_bonus.data(), d_bonus.bytes,
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes,
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                for (int b = 0; b < B; ++b) {
                    const int exp_acc = (iter + b) % (K + 1);
                    const int32_t exp_emit = (exp_acc == K)
                        ? h_bonus[b]
                        : (step_major ? h_target[static_cast<std::size_t>(exp_acc) * B + b]
                                      : h_target[static_cast<std::size_t>(b) * K + exp_acc]);
                    const auto& g = h_out[b];
                    if (g.drafted != K || g.accepted != exp_acc || g.rejected != K - exp_acc ||
                        g.needs_rollback != (exp_acc < K ? 1 : 0) || g.emitted_token != exp_emit ||
                        g.committed_tokens[exp_acc] != exp_emit) {
                        ++greedy_mm;
                    }
                    for (int i = 0; i < exp_acc; ++i) {
                        if (g.committed_tokens[i] != h_draft[static_cast<std::size_t>(b) * K + i]) {
                            ++greedy_mm;
                        }
                    }
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
            check_true(greedy_mm == 0, "K=4/5 greedy mtp_verify_drafts CUDA Graph mismatch");
        }

        // 2. Stochastic launch_mtp_verify_stochastic_bf16 for K=4 and K=5 (fast top-K + radix + padded stride).
        {
            constexpr int kV = 4099;
            constexpr int kB = 4;
            const int kSteps = K + 1;

            std::mt19937 rng(0x570C4500u + static_cast<uint32_t>(K));
            std::normal_distribution<float> norm(0.0f, 2.5f);
            std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(kSteps * kB) * kV);
            for (auto& v : h_logits) v = __float2bfloat16_rn(norm(rng));

            std::vector<int32_t> h_drafts(static_cast<std::size_t>(kB) * K);
            for (int b = 0; b < kB; ++b) {
                for (int t = 0; t < K; ++t) {
                    const __nv_bfloat16* row = h_logits.data() + static_cast<std::size_t>(t * kB + b) * kV;
                    int best_id = 0;
                    float best_v = -INFINITY;
                    for (int j = 0; j < kV; ++j) {
                        const float fv = __bfloat162float(row[j]);
                        if (fv > best_v) { best_v = fv; best_id = j; }
                    }
                    // Force accept-4 / accept-5 / reject-mid patterns across lanes.
                    h_drafts[static_cast<std::size_t>(b) * K + t] =
                        (b == 1 && t == K - 1) ? ((best_id + 77) % kV) : best_id;
                }
            }

            std::vector<float> h_temps = {0.0f, 1.0f, 0.7f, 1.0f};
            std::vector<int32_t> h_topks = {0, 20, 64, 0}; // lane 0 greedy, 1&2 fast top-K, 3 radix
            std::vector<float> h_topps = {1.0f, 0.95f, 0.85f, 0.90f};
            std::vector<double> h_ua(static_cast<std::size_t>(kB) * K, 0.01);
            // Force lane 2 rejection at step 3, lane 3 full accept all K steps!
            h_ua[2 * K + 3] = 0.99;
            std::vector<double> h_us(static_cast<std::size_t>(kB) * kSteps);
            for (std::size_t i = 0; i < h_us.size(); ++i) {
                h_us[i] = 0.07 + 0.031 * static_cast<double>(i % 29);
            }

            const std::size_t ws_bytes = test_batched_sampler_ws_bytes(kB * kSteps, kV, true);
            GpuBuf<uint8_t> d_ws(ws_bytes);
            GpuBuf<__nv_bfloat16> d_logits(h_logits.size());
            GpuBuf<int32_t> d_drafts(h_drafts.size());
            GpuBuf<float> d_temps(kB);
            GpuBuf<int32_t> d_topks(kB);
            GpuBuf<float> d_topps(kB);
            GpuBuf<double> d_ua(h_ua.size());
            GpuBuf<double> d_us(h_us.size());
            GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out(kB);

            CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out.ptr, 0xDE, d_out.bytes, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_drafts.ptr, h_drafts.data(), d_drafts.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_temps.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_topks.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_topps.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ua.ptr, h_ua.data(), d_ua.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));

            q4::engine::launch_mtp_verify_stochastic_bf16(
                d_logits.ptr, d_drafts.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr,
                d_ua.ptr, d_us.ptr, d_out.ptr, kB, K, kV,
                d_ws.ptr, ws_bytes, stream, kB, /*allow_radix_fallback=*/true);
            CHECK_CUDA(cudaGetLastError());

            std::vector<q4::engine::MtpVerifyDeviceOutput> h_out(kB);
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            int stoch_mm = 0;
            for (int b = 0; b < kB; ++b) {
                const auto exp = cpu_delta_verify_lane(
                    h_logits.data(), kB, b, K, kV, h_drafts.data() + b * K,
                    h_temps[b], h_topks[b], h_topps[b],
                    h_ua.data() + b * K, h_us.data() + b * kSteps);
                if (std::memcmp(&h_out[b], &exp, sizeof(exp)) != 0) ++stoch_mm;
            }
            check_true(stoch_mm == 0,
                       "K=4/5 mixed stochastic MTP verify must match CPU bit-for-bit across all 44 bytes");

            // Padded stride check (active=3, stride=4).
            CHECK_CUDA(cudaMemsetAsync(d_ws.ptr, 0xDE, ws_bytes, stream));
            q4::engine::launch_mtp_verify_stochastic_bf16(
                d_logits.ptr, d_drafts.ptr, d_temps.ptr, d_topks.ptr, d_topps.ptr,
                d_ua.ptr, d_us.ptr, d_out.ptr, /*batch_size=*/3, K, kV,
                d_ws.ptr, ws_bytes, stream, /*batch_stride=*/4, /*allow_radix_fallback=*/false);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr,
                                       3 * sizeof(q4::engine::MtpVerifyDeviceOutput),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            int pad_mm = 0;
            for (int b = 0; b < 3; ++b) {
                const auto exp = cpu_delta_verify_lane(
                    h_logits.data(), 4, b, K, kV, h_drafts.data() + b * K,
                    h_temps[b], h_topks[b], h_topps[b],
                    h_ua.data() + b * K, h_us.data() + b * kSteps);
                if (std::memcmp(&h_out[b], &exp, sizeof(exp)) != 0) ++pad_mm;
            }
            check_true(pad_mm == 0, "K=4/5 padded stride stochastic MTP verify mismatch");
            std::cout << "[INFO] mtp_verify K=" << K << " stochastic_mm=" << stoch_mm
                      << " padded_mm=" << pad_mm << "\n";
        }
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

// ============================================================================
// Fused SM120 256-bit state copy & GPU-driven MTP verify rollback tests + bench
// (strictly < 16 MiB VRAM, testing ALL 5 pool types + MTP raw tail + CUDA Graph)
// ============================================================================
struct CompactStatePools {
    int total_slots = 0;
    int max_resident = 0;
    q4::engine::StateCopyLayout layout{};

    std::vector<std::unique_ptr<GpuBuf<uint32_t>>> gdn_ssm;
    std::vector<std::unique_ptr<GpuBuf<uint32_t>>> gdn_conv;
    std::unique_ptr<GpuBuf<uint32_t>> ple_conv;
    std::vector<std::unique_ptr<GpuBuf<uint32_t>>> qsa_raw_k;
    std::vector<std::unique_ptr<GpuBuf<uint32_t>>> qsa_raw_pos;
    std::unique_ptr<GpuBuf<uint32_t>> mtp_raw_k;
    std::unique_ptr<GpuBuf<uint32_t>> mtp_raw_pos;

    std::unique_ptr<GpuBuf<float*>> d_gdn_ssm_ptrs;
    std::unique_ptr<GpuBuf<q4::BF16*>> d_gdn_conv_ptrs;
    std::unique_ptr<GpuBuf<q4::BF16*>> d_qsa_raw_k_ptrs;
    std::unique_ptr<GpuBuf<int64_t*>> d_qsa_raw_pos_ptrs;

    std::array<float*, q4::engine::kGdnLayers> h_gdn_ssm_ptrs{};
    std::array<q4::BF16*, q4::engine::kGdnLayers> h_gdn_conv_ptrs{};
    std::array<q4::BF16*, q4::engine::kQsaLayers> h_qsa_raw_k_ptrs{};
    std::array<int64_t*, q4::engine::kQsaLayers> h_qsa_raw_pos_ptrs{};

    CompactStatePools(int tot_slots, int max_res, const q4::engine::StateCopyLayout& lay,
                      bool with_mtp_raw, cudaStream_t stream)
        : total_slots(tot_slots), max_resident(max_res), layout(lay) {
        const std::size_t ssm_u32 = static_cast<std::size_t>(tot_slots) * lay.ssm_vecs32 * 8u;
        const std::size_t conv_u32 = static_cast<std::size_t>(tot_slots) * lay.conv_vecs32 * 8u;
        const std::size_t ple_u32 = static_cast<std::size_t>(tot_slots) * lay.ple_vecs32 * 8u;
        const std::size_t rk_u32 = static_cast<std::size_t>(tot_slots) * lay.raw_k_vecs32 * 8u;
        const std::size_t rp_u32 = static_cast<std::size_t>(tot_slots) * lay.raw_pos_vecs32 * 8u;

        gdn_ssm.reserve(q4::engine::kGdnLayers);
        gdn_conv.reserve(q4::engine::kGdnLayers);
        for (std::size_t g = 0; g < q4::engine::kGdnLayers; ++g) {
            gdn_ssm.push_back(std::make_unique<GpuBuf<uint32_t>>(ssm_u32));
            gdn_conv.push_back(std::make_unique<GpuBuf<uint32_t>>(conv_u32));
            h_gdn_ssm_ptrs[g] = reinterpret_cast<float*>(gdn_ssm.back()->ptr);
            h_gdn_conv_ptrs[g] = reinterpret_cast<q4::BF16*>(gdn_conv.back()->ptr);
        }
        ple_conv = std::make_unique<GpuBuf<uint32_t>>(ple_u32);
        qsa_raw_k.reserve(q4::engine::kQsaLayers);
        qsa_raw_pos.reserve(q4::engine::kQsaLayers);
        for (std::size_t q = 0; q < q4::engine::kQsaLayers; ++q) {
            qsa_raw_k.push_back(std::make_unique<GpuBuf<uint32_t>>(rk_u32));
            qsa_raw_pos.push_back(std::make_unique<GpuBuf<uint32_t>>(rp_u32));
            h_qsa_raw_k_ptrs[q] = reinterpret_cast<q4::BF16*>(qsa_raw_k.back()->ptr);
            h_qsa_raw_pos_ptrs[q] = reinterpret_cast<int64_t*>(qsa_raw_pos.back()->ptr);
        }
        if (with_mtp_raw) {
            const std::size_t mrk_u32 = static_cast<std::size_t>(max_res) * lay.raw_k_vecs32 * 8u;
            const std::size_t mrp_u32 = static_cast<std::size_t>(max_res) * lay.raw_pos_vecs32 * 8u;
            mtp_raw_k = std::make_unique<GpuBuf<uint32_t>>(mrk_u32);
            mtp_raw_pos = std::make_unique<GpuBuf<uint32_t>>(mrp_u32);
        }

        d_gdn_ssm_ptrs = std::make_unique<GpuBuf<float*>>(q4::engine::kGdnLayers);
        d_gdn_conv_ptrs = std::make_unique<GpuBuf<q4::BF16*>>(q4::engine::kGdnLayers);
        d_qsa_raw_k_ptrs = std::make_unique<GpuBuf<q4::BF16*>>(q4::engine::kQsaLayers);
        d_qsa_raw_pos_ptrs = std::make_unique<GpuBuf<int64_t*>>(q4::engine::kQsaLayers);
        CHECK_CUDA(cudaMemcpyAsync(d_gdn_ssm_ptrs->ptr, h_gdn_ssm_ptrs.data(),
                                   d_gdn_ssm_ptrs->bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_gdn_conv_ptrs->ptr, h_gdn_conv_ptrs.data(),
                                   d_gdn_conv_ptrs->bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qsa_raw_k_ptrs->ptr, h_qsa_raw_k_ptrs.data(),
                                   d_qsa_raw_k_ptrs->bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qsa_raw_pos_ptrs->ptr, h_qsa_raw_pos_ptrs.data(),
                                   d_qsa_raw_pos_ptrs->bytes, cudaMemcpyHostToDevice, stream));
    }

    q4::engine::StateCopyPoolTable table(bool include_mtp_raw) const noexcept {
        q4::engine::StateCopyPoolTable t{};
        t.gdn_ssm_ptrs = d_gdn_ssm_ptrs->ptr;
        t.gdn_conv_ptrs = d_gdn_conv_ptrs->ptr;
        t.ple_conv_state = reinterpret_cast<q4::BF16*>(ple_conv->ptr);
        t.qsa_raw_k_ptrs = d_qsa_raw_k_ptrs->ptr;
        t.qsa_raw_pos_ptrs = d_qsa_raw_pos_ptrs->ptr;
        if (include_mtp_raw && mtp_raw_k && mtp_raw_pos) {
            t.mtp_raw_k = reinterpret_cast<q4::BF16*>(mtp_raw_k->ptr);
            t.mtp_raw_pos = reinterpret_cast<int64_t*>(mtp_raw_pos->ptr);
        }
        return t;
    }
};

uint32_t make_pool_word(uint32_t pool_tag, uint32_t layer, uint32_t slot, uint32_t word_idx, uint32_t salt) {
    uint32_t x = (pool_tag * 0x9E3779B9u) ^ (layer * 0x85EBCA6Bu) ^
                 (slot * 0xC2B2AE35u) ^ (word_idx * 0x27D4EB2Fu) ^ (salt * 0x165667B1u);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    return x;
}

void fill_all_pools(CompactStatePools& pools, uint32_t salt, cudaStream_t stream) {
    auto fill_buf = [&](GpuBuf<uint32_t>& buf, int n_slots, int vecs32, uint32_t tag, uint32_t layer) {
        const std::size_t per_slot = static_cast<std::size_t>(vecs32) * 8u;
        std::vector<uint32_t> h(static_cast<std::size_t>(n_slots) * per_slot);
        for (int s = 0; s < n_slots; ++s) {
            for (std::size_t w = 0; w < per_slot; ++w) {
                h[static_cast<std::size_t>(s) * per_slot + w] =
                    make_pool_word(tag, layer, static_cast<uint32_t>(s), static_cast<uint32_t>(w), salt);
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(buf.ptr, h.data(), buf.bytes, cudaMemcpyHostToDevice, stream));
    };
    for (std::size_t g = 0; g < q4::engine::kGdnLayers; ++g) {
        fill_buf(*pools.gdn_ssm[g], pools.total_slots, pools.layout.ssm_vecs32, 1u, static_cast<uint32_t>(g));
        fill_buf(*pools.gdn_conv[g], pools.total_slots, pools.layout.conv_vecs32, 2u, static_cast<uint32_t>(g));
    }
    fill_buf(*pools.ple_conv, pools.total_slots, pools.layout.ple_vecs32, 3u, 0u);
    for (std::size_t q = 0; q < q4::engine::kQsaLayers; ++q) {
        fill_buf(*pools.qsa_raw_k[q], pools.total_slots, pools.layout.raw_k_vecs32, 4u, static_cast<uint32_t>(q));
        fill_buf(*pools.qsa_raw_pos[q], pools.total_slots, pools.layout.raw_pos_vecs32, 5u, static_cast<uint32_t>(q));
    }
    if (pools.mtp_raw_k && pools.mtp_raw_pos) {
        fill_buf(*pools.mtp_raw_k, pools.max_resident, pools.layout.raw_k_vecs32, 6u, 0u);
        fill_buf(*pools.mtp_raw_pos, pools.max_resident, pools.layout.raw_pos_vecs32, 7u, 0u);
    }
}

void poison_slot_all_pools(CompactStatePools& pools, int slot, uint8_t poison_byte, cudaStream_t stream) {
    auto poison_one = [&](GpuBuf<uint32_t>& buf, int vecs32) {
        const std::size_t slot_bytes = static_cast<std::size_t>(vecs32) * 32u;
        CHECK_CUDA(cudaMemsetAsync(reinterpret_cast<uint8_t*>(buf.ptr) +
                                       static_cast<std::size_t>(slot) * slot_bytes,
                                   poison_byte, slot_bytes, stream));
    };
    for (std::size_t g = 0; g < q4::engine::kGdnLayers; ++g) {
        poison_one(*pools.gdn_ssm[g], pools.layout.ssm_vecs32);
        poison_one(*pools.gdn_conv[g], pools.layout.conv_vecs32);
    }
    poison_one(*pools.ple_conv, pools.layout.ple_vecs32);
    for (std::size_t q = 0; q < q4::engine::kQsaLayers; ++q) {
        poison_one(*pools.qsa_raw_k[q], pools.layout.raw_k_vecs32);
        poison_one(*pools.qsa_raw_pos[q], pools.layout.raw_pos_vecs32);
    }
    if (pools.mtp_raw_k && pools.mtp_raw_pos && slot < pools.max_resident) {
        poison_one(*pools.mtp_raw_k, pools.layout.raw_k_vecs32);
        poison_one(*pools.mtp_raw_pos, pools.layout.raw_pos_vecs32);
    }
}

// Verifies slot `check_slot` across all 81 (or 83) pools against either:
// - expected source slot `exp_src_slot` (from `fill_all_pools(salt)`), OR
// - `0xDE` poison byte if `exp_src_slot == -1`.
// `exp_mtp_src_slot` independently checks MTP raw tail (-1 => 0xDE poison, >=0 => pattern of that slot).
int verify_slot_exact(const CompactStatePools& pools, int check_slot, int exp_src_slot,
                      int exp_mtp_src_slot, uint32_t salt, bool check_mtp, cudaStream_t stream) {
    int mismatches = 0;
    auto check_buf = [&](const GpuBuf<uint32_t>& buf, int vecs32, uint32_t tag, uint32_t layer,
                         int expected_slot) {
        const std::size_t per_slot = static_cast<std::size_t>(vecs32) * 8u;
        std::vector<uint32_t> got(per_slot);
        CHECK_CUDA(cudaMemcpyAsync(got.data(), buf.ptr + static_cast<std::size_t>(check_slot) * per_slot,
                                   per_slot * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (std::size_t w = 0; w < per_slot; ++w) {
            const uint32_t exp = (expected_slot < 0)
                ? 0xDEDEDEDEu
                : make_pool_word(tag, layer, static_cast<uint32_t>(expected_slot),
                                 static_cast<uint32_t>(w), salt);
            if (got[w] != exp) {
                ++mismatches;
                break;
            }
        }
    };
    for (std::size_t g = 0; g < q4::engine::kGdnLayers; ++g) {
        check_buf(*pools.gdn_ssm[g], pools.layout.ssm_vecs32, 1u, static_cast<uint32_t>(g), exp_src_slot);
        check_buf(*pools.gdn_conv[g], pools.layout.conv_vecs32, 2u, static_cast<uint32_t>(g), exp_src_slot);
    }
    check_buf(*pools.ple_conv, pools.layout.ple_vecs32, 3u, 0u, exp_src_slot);
    for (std::size_t q = 0; q < q4::engine::kQsaLayers; ++q) {
        check_buf(*pools.qsa_raw_k[q], pools.layout.raw_k_vecs32, 4u, static_cast<uint32_t>(q), exp_src_slot);
        check_buf(*pools.qsa_raw_pos[q], pools.layout.raw_pos_vecs32, 5u, static_cast<uint32_t>(q), exp_src_slot);
    }
    if (check_mtp && pools.mtp_raw_k && pools.mtp_raw_pos && check_slot < pools.max_resident) {
        check_buf(*pools.mtp_raw_k, pools.layout.raw_k_vecs32, 6u, 0u, exp_mtp_src_slot);
        check_buf(*pools.mtp_raw_pos, pools.layout.raw_pos_vecs32, 7u, 0u, exp_mtp_src_slot);
    }
    return mismatches;
}

void test_fused_state_copy_and_mtp_verify_rollback() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // ---- Part 1: Bit-exactness of fused_state_copy_kernel & fused_mtp_verify_rollback_kernel ----
    {
        constexpr int kMaxRes = 16;
        constexpr int kMaxB = 8;
        constexpr int kSnapStride = 5; // supports both K=3 and K=5
        constexpr int kTotalSlots = kMaxRes + kMaxB * kSnapStride; // 56 slots (~4.8 MiB total)

        q4::engine::StateCopyLayout lay{};
        lay.ssm_vecs32 = 64;     // 2 KiB/layer * 30 = 60 KiB/slot
        lay.conv_vecs32 = 16;    // 512 B/layer * 30 = 15 KiB/slot
        lay.ple_vecs32 = 32;     // 1 KiB/slot
        lay.raw_k_vecs32 = 32;   // 1 KiB/layer * 10 = 10 KiB/slot (exact prod size)
        lay.raw_pos_vecs32 = 3;  // 96 B/layer * 10 = 960 B/slot (exact prod size)

        CompactStatePools pools(kTotalSlots, kMaxRes, lay, /*with_mtp_raw=*/true, stream);
        GpuBuf<q4::engine::DeviceStateCopyOp> d_ops(kMaxB);
        GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_verify(kMaxB);
        GpuBuf<int32_t> d_state_idx(kMaxB);
        GpuBuf<int32_t> d_active_b(1);

        // 1A. fused_state_copy_kernel: B=1 (inline), B=4, B=8, 0xDE-poisoned dsts,
        // testing BOTH resident->resident (copies MTP raw tail) AND snapshot->resident (preserves MTP raw tail).
        int copy_mm = 0;
        for (int B : {1, 4, 8}) {
            const uint32_t salt = 0x100u + static_cast<uint32_t>(B);
            fill_all_pools(pools, salt, stream);

            std::vector<q4::engine::DeviceStateCopyOp> h_ops(static_cast<std::size_t>(B));
            for (int i = 0; i < B; ++i) {
                const int dst = i;
                // Even lanes: resident->resident (src in [8..14] < kMaxRes, disjoint from dst in [0..7]);
                // odd lanes: snapshot->resident (src >= kMaxRes). Slot kMaxRes-1 (15) stays untouched.
                const int src = (i % 2 == 0) ? (8 + i) : (kMaxRes + i * kSnapStride + (i % 3));
                h_ops[static_cast<std::size_t>(i)] = q4::engine::DeviceStateCopyOp{src, dst};
                poison_slot_all_pools(pools, dst, 0xDE, stream);
            }
            if (B == 1) {
                q4::engine::launch_fused_state_copy(
                    pools.table(/*include_mtp_raw=*/true), lay, /*ops_dev=*/nullptr, 1,
                    h_ops[0].src_slot, h_ops[0].dst_slot, kMaxRes, stream);
            } else {
                CHECK_CUDA(cudaMemcpyAsync(d_ops.ptr, h_ops.data(),
                                           static_cast<std::size_t>(B) * sizeof(q4::engine::DeviceStateCopyOp),
                                           cudaMemcpyHostToDevice, stream));
                q4::engine::launch_fused_state_copy(
                    pools.table(/*include_mtp_raw=*/true), lay, d_ops.ptr, B, -1, -1, kMaxRes, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            for (int i = 0; i < B; ++i) {
                const int src = h_ops[static_cast<std::size_t>(i)].src_slot;
                const int dst = h_ops[static_cast<std::size_t>(i)].dst_slot;
                const int exp_mtp = (src < kMaxRes && dst < kMaxRes) ? src : -1 /* stays 0xDE */;
                copy_mm += verify_slot_exact(pools, dst, src, exp_mtp, salt, /*check_mtp=*/true, stream);
            }
            // Verify untouched resident slot 9 (never a dst) is intact.
            copy_mm += verify_slot_exact(pools, kMaxRes - 1, kMaxRes - 1, kMaxRes - 1, salt, true, stream);
        }
        std::cout << "[INFO] fused_state_copy_kernel B={1,4,8} all 5 pools + MTP guard mismatches="
                  << copy_mm << "\n";
        check_true(copy_mm == 0, "fused_state_copy_kernel bit-exact mismatch");

        // 1B. fused_mtp_verify_rollback_kernel: B=1, 4, 8 inside CUDA Graph replay,
        // covering accepted in {0..K} (K=3 and K=5), skip when accepted==K, padded active_b < B,
        // out-of-range accepted safety, and 0xDE-poisoned active slots.
        int rb_mm = 0;
        for (int K : {3, 5}) {
            for (int B : {1, 4, 8}) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                q4::engine::launch_fused_mtp_verify_rollback(
                    pools.table(/*include_mtp_raw=*/false), lay,
                    d_verify.ptr, d_state_idx.ptr,
                    (B > 1) ? d_active_b.ptr : nullptr,
                    B, K, kMaxRes, kSnapStride, stream);
                CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                const int num_iters = (B == 1) ? (K + 2) : 6; // covers all accepted in {0..K} + OOB
                for (int iter = 0; iter < num_iters; ++iter) {
                    const uint32_t salt = 0x5000u + static_cast<uint32_t>(K * 100 + B * 10 + iter);
                    fill_all_pools(pools, salt, stream);

                    // Test padded active_b < B on odd iterations for B > 1.
                    const int active_b = (B > 1 && (iter & 1)) ? (B - 2) : B;
                    const int pad_slot = kMaxRes - 1;
                    std::vector<int32_t> h_states(static_cast<std::size_t>(B));
                    std::vector<q4::engine::MtpVerifyDeviceOutput> h_ver(static_cast<std::size_t>(B));

                    for (int b = 0; b < B; ++b) {
                        if (b < active_b) {
                            // Distinct rotating non-identity state slot per lane (kMaxRes - 1 = 9 >= 8).
                            h_states[static_cast<std::size_t>(b)] = (b + iter) % (kMaxRes - 1);
                            // Cover accepted = 0..K AND test out-of-range accepted = K+1 on last iter of B=1.
                            const int acc = (B == 1 && iter == K + 1) ? (K + 1) : ((iter + b) % (K + 1));
                            h_ver[static_cast<std::size_t>(b)].drafted = K;
                            h_ver[static_cast<std::size_t>(b)].accepted = acc;
                            h_ver[static_cast<std::size_t>(b)].rejected = K - acc;
                            h_ver[static_cast<std::size_t>(b)].needs_rollback = (acc < K) ? 1 : 0;
                            poison_slot_all_pools(pools, h_states[static_cast<std::size_t>(b)], 0xDE, stream);
                        } else {
                            // Padded lanes share pad_slot and have accepted=0 -> MUST be skipped!
                            h_states[static_cast<std::size_t>(b)] = pad_slot;
                            h_ver[static_cast<std::size_t>(b)].drafted = K;
                            h_ver[static_cast<std::size_t>(b)].accepted = 0;
                            h_ver[static_cast<std::size_t>(b)].needs_rollback = 1;
                        }
                    }
                    if (active_b < B) {
                        poison_slot_all_pools(pools, pad_slot, 0xDE, stream);
                    }

                    CHECK_CUDA(cudaMemcpyAsync(d_state_idx.ptr, h_states.data(),
                                               static_cast<std::size_t>(B) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_verify.ptr, h_ver.data(),
                                               static_cast<std::size_t>(B) * sizeof(q4::engine::MtpVerifyDeviceOutput),
                                               cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_active_b.ptr, &active_b, sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));

                    CHECK_CUDA(cudaGraphLaunch(exec, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));

                    for (int b = 0; b < active_b; ++b) {
                        const int acc = h_ver[static_cast<std::size_t>(b)].accepted;
                        const int slot = h_states[static_cast<std::size_t>(b)];
                        const int exp_src = (acc >= 0 && acc < K)
                            ? (kMaxRes + b * kSnapStride + acc)
                            : -1 /* accepted == K or OOB => untouched 0xDE */;
                        // MTP raw tail is NEVER touched by verify rollback (always stays 0xDE).
                        rb_mm += verify_slot_exact(pools, slot, exp_src, -1, salt, true, stream);
                    }
                    if (active_b < B) {
                        // Padded lane's pad_slot must remain untouched 0xDE.
                        rb_mm += verify_slot_exact(pools, pad_slot, -1, -1, salt, true, stream);
                    }
                }

                CHECK_CUDA(cudaGraphExecDestroy(exec));
                CHECK_CUDA(cudaGraphDestroy(graph));
            }
        }
        std::cout << "[INFO] fused_mtp_verify_rollback_kernel CUDA Graph K={3,5} B={1,4,8} "
                     "accepted={0..K} + skip + padded mismatches="
                  << rb_mm << "\n";
        check_true(rb_mm == 0, "fused_mtp_verify_rollback_kernel bit-exact mismatch");

        // 1C. O(1) GDN SSM slot-map plumbing:
        //     - launch_mtp_verify_swap_gdn_ssm_slots maintains exact permutation across multi-cycle CUDA Graph replays
        //     - launch_resolve_gdn_ssm_indices resolves logical -> physical slots (clamping negative / OOB safely)
        //     - fused_state_copy_kernel with non-identity gdn_ssm_slot_map copies mapped SSM + logical Conv/PLE/QSA
        //     - launch_fused_mtp_verify_rollback(..., skip_gdn_ssm=true) leaves SSM untouched while rolling back Conv/PLE/QSA
        {
            GpuBuf<int32_t> d_slot_map(kTotalSlots);
            GpuBuf<int32_t> d_resolved(kMaxB);
            std::vector<int32_t> h_map_ref(kTotalSlots);
            for (int s = 0; s < kTotalSlots; ++s) h_map_ref[s] = s;
            CHECK_CUDA(cudaMemcpyAsync(d_slot_map.ptr, h_map_ref.data(), d_slot_map.bytes,
                                       cudaMemcpyHostToDevice, stream));

            constexpr int kB = 4;
            constexpr int kK = 3;
            cudaGraph_t swap_g = nullptr;
            cudaGraphExec_t swap_exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            q4::engine::launch_mtp_verify_swap_gdn_ssm_slots(
                d_slot_map.ptr, d_verify.ptr, d_state_idx.ptr, d_active_b.ptr,
                kB, kK, kMaxRes, kSnapStride, kTotalSlots, stream);
            q4::engine::launch_resolve_gdn_ssm_indices(
                d_state_idx.ptr, d_slot_map.ptr, d_resolved.ptr, kB, kTotalSlots, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &swap_g));
            CHECK_CUDA(cudaGraphInstantiate(&swap_exec, swap_g, nullptr, nullptr, 0));

            int map_mm = 0;
            for (int iter = 0; iter < 8; ++iter) {
                const int active_b = (iter & 1) ? 3 : 4;
                std::vector<int32_t> h_states(kB);
                std::vector<q4::engine::MtpVerifyDeviceOutput> h_ver(kB);
                for (int b = 0; b < kB; ++b) {
                    h_states[b] = (b < active_b) ? ((b + iter * 2) % (kMaxRes - 1)) : (kMaxRes - 1);
                    const int acc = (b < active_b) ? ((iter + b) % (kK + 1)) : 0;
                    h_ver[b].drafted = kK;
                    h_ver[b].accepted = acc;
                    h_ver[b].rejected = kK - acc;
                    h_ver[b].needs_rollback = (acc < kK) ? 1 : 0;
                }
                CHECK_CUDA(cudaMemcpyAsync(d_state_idx.ptr, h_states.data(),
                                           kB * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_verify.ptr, h_ver.data(),
                                           kB * sizeof(q4::engine::MtpVerifyDeviceOutput),
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_active_b.ptr, &active_b, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(swap_exec, stream));

                // Reference CPU swap.
                for (int b = 0; b < active_b; ++b) {
                    const int acc = h_ver[b].accepted;
                    if (acc >= 0 && acc < kK) {
                        const int dst_log = h_states[b];
                        const int snap_log = kMaxRes + b * kSnapStride + acc;
                        std::swap(h_map_ref[dst_log], h_map_ref[snap_log]);
                    }
                }
                std::vector<int32_t> h_map_got(kTotalSlots);
                std::vector<int32_t> h_res_got(kB);
                CHECK_CUDA(cudaMemcpyAsync(h_map_got.data(), d_slot_map.ptr, d_slot_map.bytes,
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_res_got.data(), d_resolved.ptr, kB * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                if (h_map_got != h_map_ref) ++map_mm;
                for (int b = 0; b < kB; ++b) {
                    if (h_res_got[b] != h_map_ref[h_states[b]]) ++map_mm;
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(swap_exec));
            CHECK_CUDA(cudaGraphDestroy(swap_g));

            // Verify skip_gdn_ssm=true leaves SSM untouched (0xDE) while rolling back Conv/PLE/QSA!
            const uint32_t salt = 0x7777u;
            fill_all_pools(pools, salt, stream);
            const int dst_slot = 2;
            const int acc = 1;
            const int snap_slot = kMaxRes + 0 * kSnapStride + acc;
            poison_slot_all_pools(pools, dst_slot, 0xDE, stream);
            int32_t h_st1 = dst_slot;
            q4::engine::MtpVerifyDeviceOutput h_v1{};
            h_v1.drafted = 3;
            h_v1.accepted = acc;
            h_v1.rejected = 2;
            h_v1.needs_rollback = 1;
            CHECK_CUDA(cudaMemcpyAsync(d_state_idx.ptr, &h_st1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_verify.ptr, &h_v1, sizeof(h_v1), cudaMemcpyHostToDevice, stream));
            auto tbl_mapped = pools.table(/*include_mtp_raw=*/false);
            tbl_mapped.gdn_ssm_slot_map = d_slot_map.ptr;
            q4::engine::launch_fused_mtp_verify_rollback(
                tbl_mapped, lay, d_verify.ptr, d_state_idx.ptr, nullptr, 1, 3,
                kMaxRes, kSnapStride, stream, /*skip_gdn_ssm=*/true);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // Check SSM stayed poisoned 0xDE at physical mapped slot and logical slot, while Conv/PLE/QSA matched snap_slot!
            const std::size_t ssm_b = static_cast<std::size_t>(lay.ssm_vecs32) * 32u;
            std::vector<uint8_t> h_ssm_check(ssm_b);
            CHECK_CUDA(cudaMemcpy(h_ssm_check.data(),
                                  reinterpret_cast<const uint8_t*>(pools.gdn_ssm[0]->ptr) +
                                      static_cast<std::size_t>(dst_slot) * ssm_b,
                                  ssm_b, cudaMemcpyDeviceToHost));
            for (uint8_t byte : h_ssm_check) {
                if (byte != 0xDEu) { ++map_mm; break; }
            }
            const std::size_t conv_b = static_cast<std::size_t>(lay.conv_vecs32) * 32u;
            std::vector<uint8_t> h_conv_got(conv_b), h_conv_exp(conv_b);
            CHECK_CUDA(cudaMemcpy(h_conv_got.data(),
                                  reinterpret_cast<const uint8_t*>(pools.gdn_conv[0]->ptr) +
                                      static_cast<std::size_t>(dst_slot) * conv_b,
                                  conv_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_conv_exp.data(),
                                  reinterpret_cast<const uint8_t*>(pools.gdn_conv[0]->ptr) +
                                      static_cast<std::size_t>(snap_slot) * conv_b,
                                  conv_b, cudaMemcpyDeviceToHost));
            if (h_conv_got != h_conv_exp) ++map_mm;

            // Verify fused_state_copy_kernel respects non-identity gdn_ssm_slot_map for SSM only.
            fill_all_pools(pools, salt + 1u, stream);
            const int cp_src = 4;
            const int cp_dst = 5;
            const int phys_src = h_map_ref[cp_src];
            const int phys_dst = h_map_ref[cp_dst];
            // Poison physical dst SSM slot to detect copy!
            CHECK_CUDA(cudaMemsetAsync(
                reinterpret_cast<uint8_t*>(pools.gdn_ssm[0]->ptr) + static_cast<std::size_t>(phys_dst) * ssm_b,
                0xA5, ssm_b, stream));
            q4::engine::launch_fused_state_copy(
                tbl_mapped, lay, nullptr, 1, cp_src, cp_dst, kMaxRes, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> h_ssm_src(ssm_b), h_ssm_dst(ssm_b);
            CHECK_CUDA(cudaMemcpy(h_ssm_src.data(),
                                  reinterpret_cast<const uint8_t*>(pools.gdn_ssm[0]->ptr) +
                                      static_cast<std::size_t>(phys_src) * ssm_b,
                                  ssm_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ssm_dst.data(),
                                  reinterpret_cast<const uint8_t*>(pools.gdn_ssm[0]->ptr) +
                                      static_cast<std::size_t>(phys_dst) * ssm_b,
                                  ssm_b, cudaMemcpyDeviceToHost));
            if (h_ssm_src != h_ssm_dst) ++map_mm;

            std::cout << "[INFO] gdn_ssm_slot_map swap+resolve+skip_gdn_ssm+mapped_copy mismatches="
                      << map_mm << "\n";
            check_true(map_mm == 0, "gdn_ssm_slot_map plumbing mismatch");
        }
    }

    // ---- Part 2: Latency Microbenchmark (< 16 MiB VRAM): fused 256-bit vs 81*B cudaMemcpyAsync ----
    {
        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));

        for (int B : {1, 4, 8, 16}) {
            // Keep total VRAM strictly ~8-9 MiB (< 16 MiB) for every B while exercising all 81 buffers.
            q4::engine::StateCopyLayout lay{};
            lay.ssm_vecs32 = 4096 / B;      // B=1: 128 KiB/layer; B=4: 32 KiB; B=8: 16 KiB
            lay.conv_vecs32 = 256 / B;      // B=1: 8 KiB/layer; B=4: 2 KiB; B=8: 1 KiB
            lay.ple_vecs32 = 512 / B;       // B=1: 16 KiB; B=4: 4 KiB; B=8: 2 KiB
            lay.raw_k_vecs32 = 32;          // 1 KiB/layer (exact prod size)
            lay.raw_pos_vecs32 = 3;         // 96 B/layer (exact prod size)

            const int total_slots = 2 * B;
            CompactStatePools pools(total_slots, B, lay, /*with_mtp_raw=*/false, stream);
            GpuBuf<q4::engine::DeviceStateCopyOp> d_ops(static_cast<std::size_t>(B));
            GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_ver_rb(static_cast<std::size_t>(B));
            GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_ver_skip(static_cast<std::size_t>(B));
            GpuBuf<int32_t> d_states(static_cast<std::size_t>(B));

            std::vector<q4::engine::DeviceStateCopyOp> h_ops(static_cast<std::size_t>(B));
            std::vector<q4::engine::MtpVerifyDeviceOutput> h_ver_rb(static_cast<std::size_t>(B));
            std::vector<q4::engine::MtpVerifyDeviceOutput> h_ver_skip(static_cast<std::size_t>(B));
            std::vector<int32_t> h_states(static_cast<std::size_t>(B));
            for (int b = 0; b < B; ++b) {
                h_ops[static_cast<std::size_t>(b)] = q4::engine::DeviceStateCopyOp{B + b, b};
                h_states[static_cast<std::size_t>(b)] = b;
                h_ver_rb[static_cast<std::size_t>(b)].drafted = 3;
                h_ver_rb[static_cast<std::size_t>(b)].accepted = 0;
                h_ver_rb[static_cast<std::size_t>(b)].needs_rollback = 1;
                h_ver_skip[static_cast<std::size_t>(b)].drafted = 3;
                h_ver_skip[static_cast<std::size_t>(b)].accepted = 3;
                h_ver_skip[static_cast<std::size_t>(b)].needs_rollback = 0;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_ops.ptr, h_ops.data(), d_ops.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_states.ptr, h_states.data(), d_states.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ver_rb.ptr, h_ver_rb.data(), d_ver_rb.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ver_skip.ptr, h_ver_skip.data(), d_ver_skip.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const std::size_t ssm_b = static_cast<std::size_t>(lay.ssm_vecs32) * 32u;
            const std::size_t conv_b = static_cast<std::size_t>(lay.conv_vecs32) * 32u;
            const std::size_t ple_b = static_cast<std::size_t>(lay.ple_vecs32) * 32u;
            const std::size_t rk_b = static_cast<std::size_t>(lay.raw_k_vecs32) * 32u;
            const std::size_t rp_b = static_cast<std::size_t>(lay.raw_pos_vecs32) * 32u;
            const std::size_t total_copy_bytes = static_cast<std::size_t>(B) *
                (q4::engine::kGdnLayers * (ssm_b + conv_b) + ple_b +
                 q4::engine::kQsaLayers * (rk_b + rp_b));

            auto run_81b_memcpy = [&]() {
                for (int b = 0; b < B; ++b) {
                    const std::size_t src = static_cast<std::size_t>(B + b);
                    const std::size_t dst = static_cast<std::size_t>(b);
                    for (std::size_t g = 0; g < q4::engine::kGdnLayers; ++g) {
                        CHECK_CUDA(cudaMemcpyAsync(
                            reinterpret_cast<uint8_t*>(pools.gdn_ssm[g]->ptr) + dst * ssm_b,
                            reinterpret_cast<uint8_t*>(pools.gdn_ssm[g]->ptr) + src * ssm_b,
                            ssm_b, cudaMemcpyDeviceToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(
                            reinterpret_cast<uint8_t*>(pools.gdn_conv[g]->ptr) + dst * conv_b,
                            reinterpret_cast<uint8_t*>(pools.gdn_conv[g]->ptr) + src * conv_b,
                            conv_b, cudaMemcpyDeviceToDevice, stream));
                    }
                    CHECK_CUDA(cudaMemcpyAsync(
                        reinterpret_cast<uint8_t*>(pools.ple_conv->ptr) + dst * ple_b,
                        reinterpret_cast<uint8_t*>(pools.ple_conv->ptr) + src * ple_b,
                        ple_b, cudaMemcpyDeviceToDevice, stream));
                    for (std::size_t q = 0; q < q4::engine::kQsaLayers; ++q) {
                        CHECK_CUDA(cudaMemcpyAsync(
                            reinterpret_cast<uint8_t*>(pools.qsa_raw_k[q]->ptr) + dst * rk_b,
                            reinterpret_cast<uint8_t*>(pools.qsa_raw_k[q]->ptr) + src * rk_b,
                            rk_b, cudaMemcpyDeviceToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(
                            reinterpret_cast<uint8_t*>(pools.qsa_raw_pos[q]->ptr) + dst * rp_b,
                            reinterpret_cast<uint8_t*>(pools.qsa_raw_pos[q]->ptr) + src * rp_b,
                            rp_b, cudaMemcpyDeviceToDevice, stream));
                    }
                }
            };

            const auto tbl = pools.table(false);
            constexpr int kWarmup = 10;
            constexpr int kIters = 50;

            // Warmup all paths.
            for (int i = 0; i < kWarmup; ++i) {
                run_81b_memcpy();
                q4::engine::launch_fused_state_copy(
                    tbl, lay, (B == 1) ? nullptr : d_ops.ptr, B,
                    (B == 1) ? B : -1, (B == 1) ? 0 : -1, B, stream);
                q4::engine::launch_fused_mtp_verify_rollback(
                    tbl, lay, d_ver_rb.ptr, d_states.ptr, nullptr, B, 3, B, 1, stream);
                q4::engine::launch_fused_mtp_verify_rollback(
                    tbl, lay, d_ver_skip.ptr, d_states.ptr, nullptr, B, 3, B, 1, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // 1. 81 * B serial cudaMemcpyAsync
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) run_81b_memcpy();
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_memcpy = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_memcpy, ev0, ev1));
            const double us_memcpy = (static_cast<double>(ms_memcpy) * 1000.0) / kIters;

            // 2. 1x fused_state_copy_kernel
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                q4::engine::launch_fused_state_copy(
                    tbl, lay, (B == 1) ? nullptr : d_ops.ptr, B,
                    (B == 1) ? B : -1, (B == 1) ? 0 : -1, B, stream);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_fused = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_fused, ev0, ev1));
            const double us_fused = (static_cast<double>(ms_fused) * 1000.0) / kIters;

            // 3. 1x fused_mtp_verify_rollback_kernel (full rollback)
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                q4::engine::launch_fused_mtp_verify_rollback(
                    tbl, lay, d_ver_rb.ptr, d_states.ptr, nullptr, B, 3, B, 1, stream);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_rb = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_rb, ev0, ev1));
            const double us_rb = (static_cast<double>(ms_rb) * 1000.0) / kIters;

            // 4. 1x fused_mtp_verify_rollback_kernel (all accepted==K GPU skip)
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                q4::engine::launch_fused_mtp_verify_rollback(
                    tbl, lay, d_ver_skip.ptr, d_states.ptr, nullptr, B, 3, B, 1, stream);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_skip = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_skip, ev0, ev1));
            const double us_skip = (static_cast<double>(ms_skip) * 1000.0) / kIters;

            // 5. 1x fused_mtp_verify_rollback_kernel with skip_gdn_ssm=true (O(1) SSM swap preview)
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                q4::engine::launch_fused_mtp_verify_rollback(
                    tbl, lay, d_ver_rb.ptr, d_states.ptr, nullptr, B, 3, B, 1, stream, /*skip_gdn_ssm=*/true);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_nossm = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_nossm, ev0, ev1));
            const double us_nossm = (static_cast<double>(ms_nossm) * 1000.0) / kIters;

            const double rw_gb = (2.0 * static_cast<double>(total_copy_bytes)) / 1.0e9;
            const double gbps_fused = rw_gb / (us_fused * 1.0e-6);
            std::cout << "[BENCH] state_copy B=" << B << " (" << (total_copy_bytes / 1024)
                      << " KiB across 81*B=" << (81 * B) << " bufs): "
                      << "81*B cudaMemcpyAsync=" << us_memcpy << " us vs "
                      << "fused_state_copy=" << us_fused << " us (" << (us_memcpy / us_fused)
                      << "x faster, " << gbps_fused << " GB/s) | "
                      << "fused_rollback=" << us_rb << " us | skip_gdn_ssm=" << us_nossm
                      << " us | skip(acc==K)=" << us_skip << " us\n";
        }

        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

// Tests SM120 1-pass 256-bit v8 launch_mtp_pre_fc_norms_split (2048/8192 fast path +
// generic small-dim fallback, CUDA Graph replay match vs CPU) and benchmarks
// launch_mtp_pre_fc_norms_split & launch_mtp_compact_topk_indices (< 2 MiB VRAM).
void test_mtp_pre_fc_norms_split_v8_and_compact_topk_bench() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::mt19937 rng(0x98EC0DE1u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. Production 2048/8192 v8 1-pass fast path under CUDA Graph replay across M={1,4,16}.
    {
        constexpr int kH = static_cast<int>(q4::engine::kHidden);   // 2048
        constexpr int kHC = static_cast<int>(q4::engine::kHcStreams); // 4
        constexpr int kHcDim = kH * kHC;                             // 8192
        constexpr int kMaxM = 16;
        constexpr float kEps = q4::engine::kMtpRmsNormEps;

        GpuBuf<__nv_bfloat16> d_emb(static_cast<std::size_t>(kMaxM) * kH);
        GpuBuf<__nv_bfloat16> d_hid(static_cast<std::size_t>(kMaxM) * kHcDim);
        GpuBuf<__nv_bfloat16> d_ew(kH);
        GpuBuf<__nv_bfloat16> d_hw(kHcDim);
        GpuBuf<__nv_bfloat16> d_eo(static_cast<std::size_t>(kMaxM) * kH);
        GpuBuf<__nv_bfloat16> d_ho(static_cast<std::size_t>(kMaxM) * kHcDim);

        std::vector<uint16_t> h_ew(kH), h_hw(kHcDim);
        for (auto& v : h_ew) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_hw) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng) * 0.2f);
        CHECK_CUDA(cudaMemcpyAsync(d_ew.ptr, h_ew.data(), d_ew.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_hw.ptr, h_hw.data(), d_hw.bytes, cudaMemcpyHostToDevice, stream));

        int max_ulp_e = 0;
        int max_ulp_h = 0;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));

        for (int M : {1, 4, 16}) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            q4::engine::launch_mtp_pre_fc_norms_split(
                d_emb.ptr, d_hid.ptr, d_ew.ptr, d_hw.ptr, d_eo.ptr, d_ho.ptr,
                M, kH, kHC, kEps, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &g));
            CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

            std::vector<uint16_t> h_emb(static_cast<std::size_t>(M) * kH);
            std::vector<uint16_t> h_hid(static_cast<std::size_t>(M) * kHcDim);
            std::vector<uint16_t> h_eo_got(h_emb.size()), h_ho_got(h_hid.size());
            std::vector<uint16_t> h_eo_ref(h_emb.size()), h_ho_ref(h_hid.size());

            // 8 graph replays with overwritten inputs to catch any stale cache / .CONSTANT bug.
            for (int iter = 0; iter < 8; ++iter) {
                for (auto& v : h_emb) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng));
                for (auto& v : h_hid) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng));
                CHECK_CUDA(cudaMemcpyAsync(d_emb.ptr, h_emb.data(), h_emb.size() * 2u,
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_hid.ptr, h_hid.data(), h_hid.size() * 2u,
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_eo_got.data(), d_eo.ptr, h_eo_got.size() * 2u,
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_ho_got.data(), d_ho.ptr, h_ho_got.size() * 2u,
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                q4::engine::mtp_pre_fc_norms_split_cpu(
                    h_emb, h_hid, h_ew, h_hw, h_eo_ref, h_ho_ref,
                    static_cast<std::size_t>(M), kH, kHC, kEps);
                for (std::size_t i = 0; i < h_eo_got.size(); ++i) {
                    const int d = std::abs(static_cast<int>(h_eo_got[i]) - static_cast<int>(h_eo_ref[i]));
                    if (d > max_ulp_e) max_ulp_e = d;
                }
                for (std::size_t i = 0; i < h_ho_got.size(); ++i) {
                    const int d = std::abs(static_cast<int>(h_ho_got[i]) - static_cast<int>(h_ho_ref[i]));
                    if (d > max_ulp_h) max_ulp_h = d;
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(g));

            // Microbenchmark steady-state graph kernel latency.
            constexpr int kRep = 50;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < kRep; ++r) {
                q4::engine::launch_mtp_pre_fc_norms_split(
                    d_emb.ptr, d_hid.ptr, d_ew.ptr, d_hw.ptr, d_eo.ptr, d_ho.ptr,
                    M, kH, kHC, kEps, stream);
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &g));
            CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < 10; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us = (static_cast<double>(ms) * 1000.0) / (10.0 * kRep);
            std::cout << "[BENCH] launch_mtp_pre_fc_norms_split_v8(M=" << M << "): " << us << " us\n";
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(g));
        }

        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
        std::cout << "[INFO] mtp_pre_fc_norms_split v8 CUDA Graph max_ulp_emb=" << max_ulp_e
                  << " max_ulp_hid=" << max_ulp_h << "\n";
        check_true(max_ulp_e <= 1 && max_ulp_h <= 1,
                   "mtp_pre_fc_norms_split v8 must match CPU within <= 1 BF16 ULP");
    }

    // 2. Generic fallback (non-2048 odd dimension: hidden_size=30, hc_count=4).
    {
        constexpr int kH = 30;
        constexpr int kHC = 4;
        constexpr int kM = 3;
        constexpr float kEps = q4::engine::kMtpRmsNormEps;
        GpuBuf<__nv_bfloat16> d_emb(kM * kH), d_hid(kM * kH * kHC);
        GpuBuf<__nv_bfloat16> d_ew(kH), d_hw(kH * kHC);
        GpuBuf<__nv_bfloat16> d_eo(kM * kH), d_ho(kM * kH * kHC);
        std::vector<uint16_t> h_emb(kM * kH), h_hid(kM * kH * kHC), h_ew(kH), h_hw(kH * kHC);
        for (auto& v : h_emb) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng));
        for (auto& v : h_hid) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng));
        for (auto& v : h_ew) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_hw) v = q4::engine::mtp_f32_to_bf16_bits(dist(rng) * 0.2f);
        CHECK_CUDA(cudaMemcpyAsync(d_emb.ptr, h_emb.data(), d_emb.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_hid.ptr, h_hid.data(), d_hid.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ew.ptr, h_ew.data(), d_ew.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_hw.ptr, h_hw.data(), d_hw.bytes, cudaMemcpyHostToDevice, stream));
        q4::engine::launch_mtp_pre_fc_norms_split(
            d_emb.ptr, d_hid.ptr, d_ew.ptr, d_hw.ptr, d_eo.ptr, d_ho.ptr,
            kM, kH, kHC, kEps, stream);
        std::vector<uint16_t> h_eo(h_emb.size()), h_ho(h_hid.size());
        std::vector<uint16_t> h_eo_ref(h_emb.size()), h_ho_ref(h_hid.size());
        CHECK_CUDA(cudaMemcpyAsync(h_eo.data(), d_eo.ptr, d_eo.bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_ho.data(), d_ho.ptr, d_ho.bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        q4::engine::mtp_pre_fc_norms_split_cpu(h_emb, h_hid, h_ew, h_hw, h_eo_ref, h_ho_ref, kM, kH, kHC, kEps);
        int max_ulp = 0;
        for (std::size_t i = 0; i < h_eo.size(); ++i)
            max_ulp = std::max(max_ulp, std::abs(static_cast<int>(h_eo[i]) - static_cast<int>(h_eo_ref[i])));
        for (std::size_t i = 0; i < h_ho.size(); ++i)
            max_ulp = std::max(max_ulp, std::abs(static_cast<int>(h_ho[i]) - static_cast<int>(h_ho_ref[i])));
        check_true(max_ulp <= 1, "mtp_pre_fc_norms_split generic fallback mismatch");
    }

    // 3. Benchmark launch_mtp_compact_topk_indices v8 across B={1,4,16}.
    {
        constexpr int kSrcRows = 64;
        constexpr int kMaxB = 16;
        constexpr int kW = q4::engine::kMtpQsaTopKWidth;
        GpuBuf<int32_t> d_src(kSrcRows * kW), d_dst(kMaxB * kW), d_rows(kMaxB);
        std::vector<int32_t> h_rows(kMaxB);
        for (int b = 0; b < kMaxB; ++b) h_rows[b] = b * 3;
        CHECK_CUDA(cudaMemcpyAsync(d_rows.ptr, h_rows.data(), d_rows.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_src.ptr, 0x11, d_src.bytes, stream));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        for (int B : {1, 4, 16}) {
            constexpr int kRep = 50;
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < kRep; ++r) {
                q4::engine::launch_mtp_compact_topk_indices(
                    d_src.ptr, nullptr, d_rows.ptr, d_dst.ptr, nullptr, B, kW, stream);
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &g));
            CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < 10; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us = (static_cast<double>(ms) * 1000.0) / (10.0 * kRep);
            std::cout << "[BENCH] launch_mtp_compact_topk_indices_v8(B=" << B << "): " << us << " us\n";
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(g));
        }
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

// End-to-end consistency & CUDA Graph verification of fused launch_lm_head_topk_bf16_batched
// paired with launch_sample_from_topk_f32_batched and launch_mtp_verify_stochastic_from_topk_f32
// vs full-vocab launch_sample_bf16_batched / launch_mtp_verify_stochastic_bf16 & CPU ref
// (including ties, greedy+stochastic mix, top_p truncation, and draft_tok outside top-K!).
void test_fused_lm_head_topk_and_direct_samplers() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    constexpr int kV = 4096;
    constexpr int kKDim = 128; // multiple of 64 -> exercises SM120 TC path
    constexpr int kCaptureTopK = 64;
    constexpr int kMaxM = 16;

    std::mt19937 rng(20261224u);
    std::normal_distribution<float> dist(0.0f, 0.45f);

    std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(kV) * kKDim);
    for (auto& v : h_w) v = __float2bfloat16_rn(dist(rng));
    // Inject exact ties across multiple token IDs to verify lower-ID tie-breaking.
    for (int kk = 0; kk < kKDim; ++kk) {
        h_w[static_cast<std::size_t>(17) * kKDim + kk] = h_w[static_cast<std::size_t>(5) * kKDim + kk];
        h_w[static_cast<std::size_t>(513) * kKDim + kk] = h_w[static_cast<std::size_t>(5) * kKDim + kk];
        h_w[static_cast<std::size_t>(2049) * kKDim + kk] = h_w[static_cast<std::size_t>(12) * kKDim + kk];
    }

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kMaxM) * kKDim);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));

    // Exact FP32-accumulated BF16-rounded logits reference for all kMaxM rows.
    std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(kMaxM) * kV);
    for (int r = 0; r < kMaxM; ++r) {
        for (int n = 0; n < kV; ++n) {
            float acc = 0.0f;
            for (int kk = 0; kk < kKDim; ++kk) {
                acc += __bfloat162float(h_x[static_cast<std::size_t>(r) * kKDim + kk]) *
                       __bfloat162float(h_w[static_cast<std::size_t>(n) * kKDim + kk]);
            }
            h_logits[static_cast<std::size_t>(r) * kV + n] = __float2bfloat16_rn(acc);
        }
    }

    auto plan_topk_ws = [&](int m, int tk) -> std::size_t {
        const std::size_t max_useful = (static_cast<std::size_t>(kV) + 63u) / 64u;
        const std::size_t grid_blocks = std::max<std::size_t>(1u, std::min<std::size_t>(max_useful, 188u * 3u));
        const std::size_t elems = static_cast<std::size_t>(m) * grid_blocks * static_cast<std::size_t>(tk);
        auto a256 = [](std::size_t b) { return (b + 255u) & ~std::size_t{255u}; };
        return a256(elems * sizeof(float)) + a256(elems * sizeof(int32_t));
    };

    const std::size_t topk_ws_bytes = plan_topk_ws(kMaxM, kCaptureTopK);
    const std::size_t full_ws_bytes = test_batched_sampler_ws_bytes(kMaxM, kV, /*radix=*/false);

    GpuBuf<__nv_bfloat16> d_x(h_x.size());
    GpuBuf<__nv_bfloat16> d_w(h_w.size());
    GpuBuf<__nv_bfloat16> d_logits(h_logits.size());
    GpuBuf<float> d_topk_vals(static_cast<std::size_t>(kMaxM) * kCaptureTopK);
    GpuBuf<int32_t> d_topk_ids(static_cast<std::size_t>(kMaxM) * kCaptureTopK);
    GpuBuf<uint8_t> d_topk_ws(topk_ws_bytes);
    GpuBuf<uint8_t> d_full_ws(full_ws_bytes);
    CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_w.ptr, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_logits.ptr, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice, stream));

    // 1. Batched stochastic decode consistency check: B in {1, 4, 8, 16}, CUDA Graph capture & replay.
    int decode_mismatches = 0;
    int decode_checked = 0;
    for (int B : {1, 4, 8, 16}) {
        std::vector<float> h_temps(B);
        std::vector<int32_t> h_topks(B);
        std::vector<float> h_topps(B);
        std::vector<double> h_us(B);
        const float temp_pool[6] = {0.0f, 0.005f, 0.7f, 1.0f, 1.4f, 0.35f};
        const int32_t k_pool[6] = {0, 1, 5, 20, 48, 64};
        const float p_pool[6] = {1.0f, 1.0f, 0.5f, 0.95f, 0.85f, 0.99f};
        for (int b = 0; b < B; ++b) {
            h_temps[b] = temp_pool[b % 6];
            h_topks[b] = (h_temps[b] <= 0.0f) ? 0 : k_pool[1 + (b % 5)];
            h_topps[b] = p_pool[b % 6];
        }

        GpuBuf<float> d_temps(B), d_topps(B);
        GpuBuf<int32_t> d_topks(B), d_out_topk(B), d_out_full(B);
        GpuBuf<double> d_us(B);
        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_temps.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_topks.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_topps.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));

        // Capture launch_lm_head_topk_bf16_batched in a CUDA Graph (exact engine topk_graph flow).
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        q4::engine::launch_lm_head_topk_bf16_batched(
            d_x.ptr, d_w.ptr, d_topk_vals.ptr, d_topk_ids.ptr,
            d_topk_ws.ptr, topk_ws_bytes, B, kV, kKDim, kCaptureTopK, stream, 188);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        const double u_sweep[8] = {0.0, 0.01, 0.13, 0.37, 0.5, 0.77, 0.94, 0.999999};
        for (double u_base : u_sweep) {
            for (int b = 0; b < B; ++b) {
                h_us[b] = std::fmod(u_base + 0.073 * static_cast<double>(b), 0.999999);
            }
            CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            q4::engine::launch_sample_from_topk_f32_batched(
                d_topk_vals.ptr, d_topk_ids.ptr, d_out_topk.ptr,
                d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                B, kCaptureTopK, kV, stream);
            q4::engine::launch_sample_bf16_batched(
                d_logits.ptr, d_out_full.ptr,
                d_temps.ptr, d_topks.ptr, d_topps.ptr, d_us.ptr,
                B, kV, d_full_ws.ptr, full_ws_bytes, stream, /*allow_radix_fallback=*/false);
            CHECK_CUDA(cudaGetLastError());

            std::vector<int32_t> h_out_topk(B), h_out_full(B);
            CHECK_CUDA(cudaMemcpyAsync(h_out_topk.data(), d_out_topk.ptr, d_out_topk.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_out_full.data(), d_out_full.ptr, d_out_full.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            for (int b = 0; b < B; ++b) {
                ++decode_checked;
                if (h_out_topk[b] != h_out_full[b]) {
                    ++decode_mismatches;
                }
            }
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    check_true(decode_mismatches == 0,
               "launch_sample_from_topk_f32_batched must match launch_sample_bf16_batched bit-for-bit");

    // 2. Stochastic MTP verify consistency check (including draft_tok OUTSIDE top-K, dropped by top-P,
    //    padded batch_stride, B=1 K=3, B=4 K=3 [M=16], and B=2 K=5 [M=12]).
    struct MtpCase {
        int active_b;
        int stride;
        int draft_len;
    };
    const MtpCase cases[] = {
        {1, 1, 3},
        {4, 4, 3},
        {3, 4, 3}, // padded stride!
        {2, 2, 5}, // MTP-5!
    };
    int mtp_mismatches = 0;
    int mtp_outside_topk_rejected = 0;
    int mtp_outside_topk_checked = 0;

    for (const auto& tc : cases) {
        const int B = tc.active_b;
        const int stride = tc.stride;
        const int K = tc.draft_len;
        const int steps = K + 1;
        const int M = stride * steps;

        // Compute top-64 via fused LM head inside a CUDA Graph.
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        q4::engine::launch_lm_head_topk_bf16_batched(
            d_x.ptr, d_w.ptr, d_topk_vals.ptr, d_topk_ids.ptr,
            d_topk_ws.ptr, topk_ws_bytes, M, kV, kKDim, kCaptureTopK, stream, 188);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));

        std::vector<int32_t> h_topk_ids(static_cast<std::size_t>(M) * kCaptureTopK);
        CHECK_CUDA(cudaMemcpyAsync(h_topk_ids.data(), d_topk_ids.ptr,
                                   h_topk_ids.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> h_temps(B);
        std::vector<int32_t> h_topks(B);
        std::vector<float> h_topps(B);
        for (int b = 0; b < B; ++b) {
            if (b == 0 && B > 1) {
                h_temps[b] = 0.0f; h_topks[b] = 0; h_topps[b] = 1.0f; // greedy lane
            } else if (b == 1 || B == 1) {
                h_temps[b] = 0.7f; h_topks[b] = 20; h_topps[b] = 0.95f;
            } else if (b == 2) {
                h_temps[b] = 1.0f; h_topks[b] = 10; h_topps[b] = 0.60f;
            } else {
                h_temps[b] = 0.85f; h_topks[b] = 64; h_topps[b] = 0.90f;
            }
        }

        // Helper to pick a token guaranteed OUTSIDE the row's top-64.
        auto find_outside_topk = [&](int src_row) -> int32_t {
            const int32_t* row_ids = h_topk_ids.data() + static_cast<std::size_t>(src_row) * kCaptureTopK;
            for (int32_t cand = kV - 1; cand >= 0; --cand) {
                bool in_topk = false;
                for (int i = 0; i < kCaptureTopK; ++i) {
                    if (row_ids[i] == cand) { in_topk = true; break; }
                }
                if (!in_topk) return cand;
            }
            return 0;
        };

        // Test 3 draft patterns: (0) top-1 drafts, (1) outside-top-K at step 0 with u_accept=0.0!,
        // (2) mixed top-3 + outside-top-K at step 1.
        for (int pat = 0; pat < 3; ++pat) {
            std::vector<int32_t> h_drafts(static_cast<std::size_t>(B) * K);
            std::vector<double> h_ua(static_cast<std::size_t>(B) * K);
            std::vector<double> h_us(static_cast<std::size_t>(B) * steps);
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < K; ++t) {
                    const int src_row = t * stride + b;
                    const int32_t* row_ids = h_topk_ids.data() + static_cast<std::size_t>(src_row) * kCaptureTopK;
                    if (pat == 0) {
                        h_drafts[static_cast<std::size_t>(b) * K + t] = row_ids[0];
                        h_ua[static_cast<std::size_t>(b) * K + t] = 0.01;
                    } else if (pat == 1) {
                        h_drafts[static_cast<std::size_t>(b) * K + t] =
                            (t == 0) ? find_outside_topk(src_row) : row_ids[0];
                        // Even with u_accept == 0.0, p(draft_tok) == 0.0 MUST reject!
                        h_ua[static_cast<std::size_t>(b) * K + t] = 0.0;
                    } else {
                        h_drafts[static_cast<std::size_t>(b) * K + t] =
                            (t == 1) ? find_outside_topk(src_row) : row_ids[std::min(2, kCaptureTopK - 1)];
                        h_ua[static_cast<std::size_t>(b) * K + t] = 0.02 + 0.15 * t;
                    }
                }
                for (int t = 0; t < steps; ++t) {
                    h_us[static_cast<std::size_t>(b) * steps + t] =
                        std::fmod(0.11 + 0.17 * b + 0.23 * t + 0.09 * pat, 0.999);
                }
            }

            GpuBuf<int32_t> d_drafts(h_drafts.size()), d_topks(B);
            GpuBuf<float> d_temps(B), d_topps(B);
            GpuBuf<double> d_ua(h_ua.size()), d_us(h_us.size());
            GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_out_topk(B), d_out_full(B);
            CHECK_CUDA(cudaMemcpyAsync(d_drafts.ptr, h_drafts.data(), d_drafts.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_temps.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_topks.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_topps.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ua.ptr, h_ua.data(), d_ua.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_topk.ptr, 0xCC, d_out_topk.bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_full.ptr, 0xCC, d_out_full.bytes, stream));

            q4::engine::launch_mtp_verify_stochastic_from_topk_f32(
                d_topk_vals.ptr, d_topk_ids.ptr, d_drafts.ptr,
                d_temps.ptr, d_topks.ptr, d_topps.ptr, d_ua.ptr, d_us.ptr,
                d_out_topk.ptr, B, K, kCaptureTopK, kV, stream, stride);
            q4::engine::launch_mtp_verify_stochastic_bf16(
                d_logits.ptr, d_drafts.ptr,
                d_temps.ptr, d_topks.ptr, d_topps.ptr, d_ua.ptr, d_us.ptr,
                d_out_full.ptr, B, K, kV, d_full_ws.ptr, full_ws_bytes,
                stream, stride, /*allow_radix_fallback=*/false);
            CHECK_CUDA(cudaGetLastError());

            std::vector<q4::engine::MtpVerifyDeviceOutput> h_out_topk(B), h_out_full(B);
            CHECK_CUDA(cudaMemcpyAsync(h_out_topk.data(), d_out_topk.ptr, d_out_topk.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_out_full.data(), d_out_full.ptr, d_out_full.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            for (int b = 0; b < B; ++b) {
                const auto exp = cpu_delta_verify_lane(
                    h_logits.data(), stride, b, K, kV, h_drafts.data() + b * K,
                    h_temps[b], h_topks[b], h_topps[b],
                    h_ua.data() + b * K, h_us.data() + b * steps);
                if (std::memcmp(&h_out_topk[b], &h_out_full[b], sizeof(exp)) != 0 ||
                    std::memcmp(&h_out_topk[b], &exp, sizeof(exp)) != 0) {
                    ++mtp_mismatches;
                }
                if (pat == 1) {
                    ++mtp_outside_topk_checked;
                    if (h_out_topk[b].accepted == 0 && h_out_topk[b].needs_rollback == 1) {
                        ++mtp_outside_topk_rejected;
                    }
                }
            }
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    check_true(mtp_mismatches == 0,
               "launch_mtp_verify_stochastic_from_topk_f32 must match full-vocab & CPU bit-for-bit");
    check_true(mtp_outside_topk_rejected == mtp_outside_topk_checked && mtp_outside_topk_checked > 0,
               "draft_tok outside exact top-K must be rejected with p==0.0 even when u_accept==0.0");

    std::cout << "[INFO] fused_lm_head_topk_samplers decode_checked=" << decode_checked
              << " decode_mm=" << decode_mismatches
              << " mtp_mm=" << mtp_mismatches
              << " outside_topk_rejected=" << mtp_outside_topk_rejected
              << "/" << mtp_outside_topk_checked << "\n";

    CHECK_CUDA(cudaStreamDestroy(stream));
}

__global__ void test_gpu_ple_fast_mod_kernel(
    const int64_t* __restrict__ keys,
    uint64_t d,
    uint64_t m_lo,
    uint64_t neg_bias,
    int32_t shift,
    int64_t* __restrict__ out_rem,
    int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int64_t key = keys[i];
    if (d == 1ull) {
        out_rem[i] = 0;
        return;
    }
    const uint64_t u = static_cast<uint64_t>(key);
    const uint64_t t = __umul64hi(u, m_lo);
    const uint64_t q = (t + ((u - t) >> 1)) >> shift;
    uint64_t r = u - q * d;
    if (key < 0) {
        r += neg_bias;
        if (r >= d) r -= d;
    }
    out_rem[i] = static_cast<int64_t>(r);
}

void test_gpu_ple_fast_mod_parity() {
    using u128 = unsigned __int128;
    const std::array<int64_t, 6> divisors = {1, 2, 1000003, 9999991, 10000019, 10000333};
    std::vector<int64_t> h_keys = {
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::min() + 1,
        -1000000000000000000LL,
        -10000020LL, -10000019LL, -10000018LL, -2LL, -1LL,
        0LL, 1LL, 2LL, 10000018LL, 10000019LL, 10000020LL,
        std::numeric_limits<int64_t>::max() - 1,
        std::numeric_limits<int64_t>::max(),
    };
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 4096; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        h_keys.push_back(static_cast<int64_t>(rng));
    }
    const int n = static_cast<int>(h_keys.size());
    int64_t* d_keys = nullptr;
    int64_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_keys, static_cast<size_t>(n) * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(n) * sizeof(int64_t)));
    CHECK_CUDA(cudaMemcpy(d_keys, h_keys.data(), static_cast<size_t>(n) * sizeof(int64_t),
                          cudaMemcpyHostToDevice));
    std::vector<int64_t> h_out(static_cast<size_t>(n));
    int mismatches = 0;
    for (int64_t div : divisors) {
        const uint64_t d = static_cast<uint64_t>(div);
        uint64_t m_lo = 0, neg_bias = 0;
        int32_t shift = 0;
        if (d > 1ull) {
            const int l = std::bit_width(d - 1ull);
            const u128 pow2 = static_cast<u128>(1) << (64 + l);
            const u128 m_hi = (pow2 + d - 1ull) / d;
            m_lo = static_cast<uint64_t>(m_hi);
            shift = static_cast<int32_t>(l - 1);
            const uint64_t two64_mod_d = static_cast<uint64_t>((static_cast<u128>(1) << 64) % d);
            neg_bias = (two64_mod_d == 0ull) ? 0ull : (d - two64_mod_d);
        }
        test_gpu_ple_fast_mod_kernel<<<(n + 255) / 256, 256>>>(
            d_keys, d, m_lo, neg_bias, shift, d_out, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(n) * sizeof(int64_t),
                              cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            const int64_t r = h_keys[static_cast<size_t>(i)] % div;
            const int64_t expected = (r < 0) ? (r + div) : r;
            if (h_out[static_cast<size_t>(i)] != expected) {
                ++mismatches;
            }
        }
    }
    CHECK_CUDA(cudaFree(d_keys));
    CHECK_CUDA(cudaFree(d_out));
    check_true(mismatches == 0, "GPU Hacker's Delight PLE fast signed mod must be bit-exact");
    std::cout << "[INFO] gpu_ple_fast_mod_parity checked=" << (divisors.size() * h_keys.size())
              << " mismatches=" << mismatches << "\n";
}

__global__ void test_b1_inline_draft_stage_kernel(
    const q4::engine::Q4Engine::MtpB1VerifyMetaSlab* __restrict__ meta,
    const int32_t* __restrict__ src_draft_tokens,
    int64_t* __restrict__ dst_token_ids,
    int32_t* __restrict__ dst_draft_tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int M = meta->total_tokens;
    const uint8_t use_inline = meta->use_inline_drafts;
    if (tid < M) {
        if (tid == 0) {
            dst_token_ids[0] = meta->pending_tok;
        } else {
            const int32_t dtok = use_inline
                                     ? meta->inline_draft_tokens[tid - 1]
                                     : src_draft_tokens[tid - 1];
            dst_token_ids[tid] = static_cast<int64_t>(dtok);
            dst_draft_tokens[tid - 1] = dtok;
        }
    }
}

void test_b1_k4_k5_snapshot_rollback_and_inline_staging() {
    // 1. Verify B=1 K=4,5 O(1) mapped SSM swap + fused rollback under configured mtp_depth=3
    //    (snap_stride=3, max_batch=1 => alloc_snaps = max(4, 6) = 6, dummy_slot = max_res + 5).
    constexpr int kMaxRes = 4;
    constexpr int kConfiguredK = 3;
    constexpr int kAllocSnaps = 6; // max(mtp_verify_snapshot_slot_count(1, 3), 6)
    constexpr int kTotalSlots = kMaxRes + kAllocSnaps; // 10
    constexpr int kDummySlot = kMaxRes + kAllocSnaps - 1; // 9 (must NEVER be overwritten by t=0..4)

    q4::engine::StateCopyLayout layout{};
    layout.ssm_vecs32 = 16;   // 512 B / slot
    layout.conv_vecs32 = 8;   // 256 B / slot
    layout.ple_vecs32 = 8;    // 256 B / slot
    layout.raw_k_vecs32 = 4;  // 128 B / slot
    layout.raw_pos_vecs32 = 3; // 96 B / slot

    const size_t ssm_slot_bytes = static_cast<size_t>(layout.ssm_vecs32) * 32u;
    const size_t conv_slot_bytes = static_cast<size_t>(layout.conv_vecs32) * 32u;
    const size_t ple_slot_bytes = static_cast<size_t>(layout.ple_vecs32) * 32u;
    const size_t rk_slot_bytes = static_cast<size_t>(layout.raw_k_vecs32) * 32u;
    const size_t rp_slot_bytes = static_cast<size_t>(layout.raw_pos_vecs32) * 32u;

    GpuBuf<uint8_t> d_ssm(q4::engine::kGdnLayers * kTotalSlots * ssm_slot_bytes);
    GpuBuf<uint8_t> d_conv(q4::engine::kGdnLayers * kTotalSlots * conv_slot_bytes);
    GpuBuf<uint8_t> d_ple(kTotalSlots * ple_slot_bytes);
    GpuBuf<uint8_t> d_rk(q4::engine::kQsaLayers * kTotalSlots * rk_slot_bytes);
    GpuBuf<uint8_t> d_rp(q4::engine::kQsaLayers * kTotalSlots * rp_slot_bytes);

    std::vector<float*> h_ssm_ptrs(q4::engine::kGdnLayers);
    std::vector<q4::BF16*> h_conv_ptrs(q4::engine::kGdnLayers);
    std::vector<q4::BF16*> h_rk_ptrs(q4::engine::kQsaLayers);
    std::vector<int64_t*> h_rp_ptrs(q4::engine::kQsaLayers);
    for (size_t g = 0; g < q4::engine::kGdnLayers; ++g) {
        h_ssm_ptrs[g] = reinterpret_cast<float*>(d_ssm.ptr + g * kTotalSlots * ssm_slot_bytes);
        h_conv_ptrs[g] = reinterpret_cast<q4::BF16*>(d_conv.ptr + g * kTotalSlots * conv_slot_bytes);
    }
    for (size_t q = 0; q < q4::engine::kQsaLayers; ++q) {
        h_rk_ptrs[q] = reinterpret_cast<q4::BF16*>(d_rk.ptr + q * kTotalSlots * rk_slot_bytes);
        h_rp_ptrs[q] = reinterpret_cast<int64_t*>(d_rp.ptr + q * kTotalSlots * rp_slot_bytes);
    }

    GpuBuf<float*> d_ssm_ptrs(q4::engine::kGdnLayers);
    GpuBuf<q4::BF16*> d_conv_ptrs(q4::engine::kGdnLayers);
    GpuBuf<q4::BF16*> d_rk_ptrs(q4::engine::kQsaLayers);
    GpuBuf<int64_t*> d_rp_ptrs(q4::engine::kQsaLayers);
    GpuBuf<int32_t> d_slot_map(kTotalSlots);
    GpuBuf<int32_t> d_state_idx(1);
    GpuBuf<q4::engine::MtpVerifyDeviceOutput> d_vres(1);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaMemcpyAsync(d_ssm_ptrs.ptr, h_ssm_ptrs.data(), d_ssm_ptrs.bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_conv_ptrs.ptr, h_conv_ptrs.data(), d_conv_ptrs.bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_rk_ptrs.ptr, h_rk_ptrs.data(), d_rk_ptrs.bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_rp_ptrs.ptr, h_rp_ptrs.data(), d_rp_ptrs.bytes, cudaMemcpyHostToDevice, stream));

    q4::engine::StateCopyPoolTable ptrs{};
    ptrs.gdn_ssm_ptrs = d_ssm_ptrs.ptr;
    ptrs.gdn_conv_ptrs = d_conv_ptrs.ptr;
    ptrs.ple_conv_state = reinterpret_cast<q4::BF16*>(d_ple.ptr);
    ptrs.qsa_raw_k_ptrs = d_rk_ptrs.ptr;
    ptrs.qsa_raw_pos_ptrs = d_rp_ptrs.ptr;
    ptrs.gdn_ssm_slot_map = d_slot_map.ptr;

    int rollback_mismatches = 0;
    int dummy_corrupted = 0;
    for (int K : {1, 2, 3, 4, 5}) {
        // Capture rollback graph for this K (mirrors Q4Engine::ensure_mtp_verify_b1_graph_captured).
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        q4::engine::launch_mtp_verify_swap_gdn_ssm_slots(
            d_slot_map.ptr, d_vres.ptr, d_state_idx.ptr, nullptr, 1, K, kMaxRes, kConfiguredK,
            kTotalSlots, stream);
        q4::engine::launch_fused_mtp_verify_rollback(
            ptrs, layout, d_vres.ptr, d_state_idx.ptr, nullptr, 1, K, kMaxRes, kConfiguredK,
            stream, /*skip_gdn_ssm=*/true);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        for (int acc = 0; acc <= K; ++acc) {
            std::vector<int32_t> h_map(kTotalSlots);
            for (int s = 0; s < kTotalSlots; ++s) h_map[s] = s;
            const int32_t active_slot = 2;
            std::vector<uint8_t> h_ple(kTotalSlots * ple_slot_bytes);
            for (int s = 0; s < kTotalSlots; ++s) {
                std::memset(h_ple.data() + s * ple_slot_bytes, static_cast<uint8_t>(0x30 + s), ple_slot_bytes);
            }
            q4::engine::MtpVerifyDeviceOutput hv{};
            hv.drafted = K;
            hv.accepted = acc;
            hv.rejected = K - acc;
            hv.needs_rollback = (acc < K) ? 1 : 0;

            CHECK_CUDA(cudaMemcpyAsync(d_slot_map.ptr, h_map.data(), d_slot_map.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ple.ptr, h_ple.data(), d_ple.bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_state_idx.ptr, &active_slot, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_vres.ptr, &hv, sizeof(hv), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));

            std::vector<int32_t> h_map_out(kTotalSlots);
            std::vector<uint8_t> h_ple_out(kTotalSlots * ple_slot_bytes);
            CHECK_CUDA(cudaMemcpyAsync(h_map_out.data(), d_slot_map.ptr, d_slot_map.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_ple_out.data(), d_ple.ptr, d_ple.bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const int expected_phys = (acc < K) ? (kMaxRes + acc) : active_slot;
            const uint8_t expected_ple_byte =
                static_cast<uint8_t>(0x30 + ((acc < K) ? (kMaxRes + acc) : active_slot));
            if (h_map_out[active_slot] != expected_phys) ++rollback_mismatches;
            for (size_t i = 0; i < ple_slot_bytes; ++i) {
                if (h_ple_out[active_slot * ple_slot_bytes + i] != expected_ple_byte) {
                    ++rollback_mismatches;
                    break;
                }
            }
            // Dummy slot (kDummySlot = 9) must remain untouched across ALL K in [1..5].
            if (h_map_out[kDummySlot] != kDummySlot) ++dummy_corrupted;
            for (size_t i = 0; i < ple_slot_bytes; ++i) {
                if (h_ple_out[kDummySlot * ple_slot_bytes + i] != static_cast<uint8_t>(0x30 + kDummySlot)) {
                    ++dummy_corrupted;
                    break;
                }
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    check_true(rollback_mismatches == 0,
               "B=1 K=1..5 mapped SSM swap + fused rollback must be bit-exact under mtp_depth=3");
    check_true(dummy_corrupted == 0,
               "B=1 dummy slot must never collide with K=4,5 snapshot slots t=0..4");

    // 2. Verify MtpB1VerifyMetaSlab inline draft staging (N-gram) vs device draft staging (MTP)
    //    across all K in {1, 2, 3, 4, 5}.
    GpuBuf<q4::engine::Q4Engine::MtpB1VerifyMetaSlab> d_meta(1);
    GpuBuf<int32_t> d_dev_drafts(q4::engine::kMtpMaxDraftSteps);
    GpuBuf<int64_t> d_tok_out(q4::engine::kMtpMaxDraftSteps + 1u);
    GpuBuf<int32_t> d_draft_out(q4::engine::kMtpMaxDraftSteps);

    int staging_mismatches = 0;
    for (int K = 1; K <= static_cast<int>(q4::engine::kMtpMaxDraftSteps); ++K) {
        for (int use_inline : {0, 1}) {
            q4::engine::Q4Engine::MtpB1VerifyMetaSlab hm{};
            hm.pending_tok = 42000 + K;
            hm.total_tokens = K + 1;
            hm.draft_len = K;
            hm.use_inline_drafts = static_cast<uint8_t>(use_inline);
            std::array<int32_t, q4::engine::kMtpMaxDraftSteps> dev_d{};
            for (int d = 0; d < K; ++d) {
                hm.inline_draft_tokens[d] = 70000 + K * 10 + d;
                dev_d[static_cast<size_t>(d)] = 80000 + K * 10 + d;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_meta.ptr, &hm, sizeof(hm), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dev_drafts.ptr, dev_d.data(), d_dev_drafts.bytes,
                                       cudaMemcpyHostToDevice, stream));
            test_b1_inline_draft_stage_kernel<<<1, 32, 0, stream>>>(
                d_meta.ptr, d_dev_drafts.ptr, d_tok_out.ptr, d_draft_out.ptr);
            std::array<int64_t, q4::engine::kMtpMaxDraftSteps + 1u> got_tok{};
            std::array<int32_t, q4::engine::kMtpMaxDraftSteps> got_d{};
            CHECK_CUDA(cudaMemcpyAsync(got_tok.data(), d_tok_out.ptr, d_tok_out.bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_d.data(), d_draft_out.ptr, d_draft_out.bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (got_tok[0] != hm.pending_tok) ++staging_mismatches;
            for (int d = 0; d < K; ++d) {
                const int32_t exp = use_inline ? hm.inline_draft_tokens[d] : dev_d[static_cast<size_t>(d)];
                if (got_tok[static_cast<size_t>(1 + d)] != static_cast<int64_t>(exp) ||
                    got_d[static_cast<size_t>(d)] != exp) {
                    ++staging_mismatches;
                }
            }
        }
    }
    check_true(staging_mismatches == 0,
               "MtpB1VerifyMetaSlab inline vs GPU draft staging must be bit-exact for K=1..5");
    std::cout << "[INFO] b1_k4_k5_snapshot_rollback_and_inline_staging rollback_mm="
              << rollback_mismatches << " dummy_corrupt=" << dummy_corrupted
              << " stage_mm=" << staging_mismatches << "\n";
    CHECK_CUDA(cudaStreamDestroy(stream));
}

// Tests single-pass draft-only INT4 lm_head Top-2 (B=1..4) vs brute-force CPU ref,
// exact lower-ID tie-breaking, CUDA Graph overwrite determinism, Audit #554 w_scales 8B
// alignment guard, and SM120 latency benchmark (< 16 MiB VRAM).
void test_draft_lm_head_int4_top2_and_bench() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 1. Exact match vs CPU INT4 Top-2 reference across B in {1, 2, 3, 4} inside CUDA Graph,
    //    plus odd-N, N=1, N=2, 3-way tie-breaking, and Audit #554 w_scales 8B alignment check.
    {
        constexpr int kN = 2048;
        constexpr int kK = static_cast<int>(q4::engine::kHidden); // 2048
        constexpr int kWordsPerRow = kK / 8;                      // 256
        constexpr int kGroupsPerRow = kK / 128;                   // 16
        constexpr int kMaxB = 4;

        std::mt19937 rng(0x7092BEEFu);
        std::normal_distribution<float> w_dist(0.0f, 0.08f);
        std::normal_distribution<float> x_dist(0.0f, 0.4f);

        std::vector<uint16_t> h_w_bits(static_cast<std::size_t>(kN) * kK);
        for (auto& v : h_w_bits) v = q4::engine::mtp_f32_to_bf16_bits(w_dist(rng));
        std::fill(h_w_bits.begin(), h_w_bits.begin() + kK, q4::engine::mtp_f32_to_bf16_bits(0.0f));

        std::vector<uint32_t> h_packed_ref(static_cast<std::size_t>(kN) * kWordsPerRow);
        std::vector<float> h_scales_ref(static_cast<std::size_t>(kN) * kGroupsPerRow);
        q4::engine::mtp_quantize_lm_head_int4_cpu(h_w_bits, h_packed_ref, h_scales_ref, kN, kK);

        GpuBuf<uint32_t> d_w_packed(h_packed_ref.size());
        GpuBuf<float> d_w_scales(h_scales_ref.size());
        GpuBuf<__nv_bfloat16> d_x(static_cast<std::size_t>(kMaxB) * kK);
        GpuBuf<int32_t> d_out_ids(static_cast<std::size_t>(kMaxB) * 2u);
        GpuBuf<float> d_out_logits(static_cast<std::size_t>(kMaxB) * 2u);
        const std::size_t ws_bytes = q4::engine::mtp_draft_lm_head_int4_top2_workspace_bytes(kMaxB, 188);
        GpuBuf<uint8_t> d_ws(ws_bytes);

        CHECK_CUDA(cudaMemcpyAsync(d_w_packed.ptr, h_packed_ref.data(), d_w_packed.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_w_scales.ptr, h_scales_ref.data(), d_w_scales.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Audit #554 check: misaligned w_scales (+1 float = +4 bytes) must throw invalid_argument.
        {
            bool caught_argmax = false;
            try {
                q4::engine::launch_mtp_draft_lm_head_int4_argmax(
                    d_x.ptr, d_w_packed.ptr, d_w_scales.ptr + 1, d_out_ids.ptr,
                    d_ws.ptr, ws_bytes, 1, kN, kK, stream, 188);
            } catch (const std::invalid_argument&) {
                caught_argmax = true;
            }
            check_true(caught_argmax,
                       "Audit #554: launch_mtp_draft_lm_head_int4_argmax must reject non-8B-aligned w_scales");

            bool caught_top2 = false;
            try {
                q4::engine::launch_mtp_draft_lm_head_int4_top2(
                    d_x.ptr, d_w_packed.ptr, d_w_scales.ptr + 1, d_out_ids.ptr, d_out_logits.ptr,
                    d_ws.ptr, ws_bytes, 1, kN, kK, stream, 188);
            } catch (const std::invalid_argument&) {
                caught_top2 = true;
            }
            check_true(caught_top2,
                       "launch_mtp_draft_lm_head_int4_top2 must reject non-8B-aligned w_scales");
        }

        // Exact match inside CUDA Graph with fixed-buffer overwrite across B in {1, 2, 3, 4}.
        int id_mm = 0;
        int logit_mm = 0;
        for (int b : {1, 2, 3, 4}) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            q4::engine::launch_mtp_draft_lm_head_int4_top2(
                d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_ids.ptr, d_out_logits.ptr,
                d_ws.ptr, ws_bytes, b, kN, kK, stream, 188);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint16_t> h_x_bits(static_cast<std::size_t>(b) * kK);
            std::vector<int32_t> h_ids_gpu(static_cast<std::size_t>(b) * 2u);
            std::vector<float> h_logits_gpu(static_cast<std::size_t>(b) * 2u);
            std::vector<int32_t> h_ids_ref(static_cast<std::size_t>(b) * 2u);
            std::vector<float> h_logits_ref(static_cast<std::size_t>(b) * 2u);

            for (int iter = 0; iter < 8; ++iter) {
                for (int r = 0; r < b; ++r) {
                    const int row0 = 1 + static_cast<int>(rng() % (kN - 1));
                    int row1 = 1 + static_cast<int>(rng() % (kN - 1));
                    if (row1 == row0) row1 = 1 + (row0 % (kN - 1));
                    for (int j = 0; j < kK; ++j) {
                        const float w0 = q4::engine::mtp_bf16_bits_to_f32(
                            h_w_bits[static_cast<std::size_t>(row0) * kK + j]);
                        const float w1 = q4::engine::mtp_bf16_bits_to_f32(
                            h_w_bits[static_cast<std::size_t>(row1) * kK + j]);
                        h_x_bits[static_cast<std::size_t>(r) * kK + j] =
                            q4::engine::mtp_f32_to_bf16_bits(w0 * 4.0f + w1 * 2.5f + x_dist(rng) * 0.2f);
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x_bits.data(),
                                           h_x_bits.size() * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_ids_gpu.data(), d_out_ids.ptr,
                                           h_ids_gpu.size() * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_logits_gpu.data(), d_out_logits.ptr,
                                           h_logits_gpu.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                q4::engine::mtp_draft_lm_head_int4_top2_cpu(
                    h_x_bits, h_packed_ref, h_scales_ref, h_ids_ref, h_logits_ref,
                    static_cast<std::size_t>(b), kN, kK);
                for (int i = 0; i < b * 2; ++i) {
                    if (h_ids_gpu[i] != h_ids_ref[i]) ++id_mm;
                    if (std::fabs(h_logits_gpu[i] - h_logits_ref[i]) > 1e-4f) ++logit_mm;
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }

        // Edge cases: odd N=1037, N=2, N=1, and nullable out_logits.
        int edge_mm = 0;
        for (int test_n : {1037, 2, 1}) {
            for (int b : {1, 2, 4}) {
                std::vector<uint16_t> h_x_e(static_cast<std::size_t>(b) * kK);
                for (int r = 0; r < b; ++r) {
                    const int row0 = (test_n == 1) ? 0 : (test_n - 1);
                    const int row1 = (test_n <= 2) ? 0 : (test_n - 2);
                    for (int j = 0; j < kK; ++j) {
                        const float w0 = q4::engine::mtp_bf16_bits_to_f32(
                            h_w_bits[static_cast<std::size_t>(row0) * kK + j]);
                        const float w1 = q4::engine::mtp_bf16_bits_to_f32(
                            h_w_bits[static_cast<std::size_t>(row1) * kK + j]);
                        h_x_e[static_cast<std::size_t>(r) * kK + j] =
                            q4::engine::mtp_f32_to_bf16_bits(w0 * 5.0f + w1 * 2.0f + 0.05f);
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x_e.data(), h_x_e.size() * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream));
                q4::engine::launch_mtp_draft_lm_head_int4_top2(
                    d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_ids.ptr, d_out_logits.ptr,
                    d_ws.ptr, ws_bytes, b, test_n, kK, stream, 188);
                std::vector<int32_t> got_ids(static_cast<std::size_t>(b) * 2u);
                std::vector<float> got_l(static_cast<std::size_t>(b) * 2u);
                std::vector<int32_t> ref_ids(static_cast<std::size_t>(b) * 2u);
                std::vector<float> ref_l(static_cast<std::size_t>(b) * 2u);
                CHECK_CUDA(cudaMemcpyAsync(got_ids.data(), d_out_ids.ptr,
                                           got_ids.size() * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(got_l.data(), d_out_logits.ptr,
                                           got_l.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                q4::engine::mtp_draft_lm_head_int4_top2_cpu(
                    h_x_e, h_packed_ref, h_scales_ref, ref_ids, ref_l,
                    static_cast<std::size_t>(b), static_cast<std::size_t>(test_n), kK);
                for (int i = 0; i < b * 2; ++i) {
                    if (got_ids[i] != ref_ids[i]) ++edge_mm;
                    if (ref_ids[i] >= 0 && std::fabs(got_l[i] - ref_l[i]) > 1e-4f) ++edge_mm;
                    if (ref_ids[i] < 0 && !(std::isinf(got_l[i]) && got_l[i] < 0.0f)) ++edge_mm;
                }
            }
        }
        // Nullable out_logits check.
        q4::engine::launch_mtp_draft_lm_head_int4_top2(
            d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_ids.ptr, nullptr,
            d_ws.ptr, ws_bytes, 1, kN, kK, stream, 188);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Exact lower-ID tie-breaking: 3-way tie on rows 17, 500, 1001 -> (17, 500) MUST win.
        CHECK_CUDA(cudaMemcpyAsync(d_w_packed.ptr + 500 * kWordsPerRow,
                                   d_w_packed.ptr + 17 * kWordsPerRow,
                                   kWordsPerRow * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_w_scales.ptr + 500 * kGroupsPerRow,
                                   d_w_scales.ptr + 17 * kGroupsPerRow,
                                   kGroupsPerRow * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_w_packed.ptr + 1001 * kWordsPerRow,
                                   d_w_packed.ptr + 17 * kWordsPerRow,
                                   kWordsPerRow * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_w_scales.ptr + 1001 * kGroupsPerRow,
                                   d_w_scales.ptr + 17 * kGroupsPerRow,
                                   kGroupsPerRow * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        std::vector<uint16_t> h_x_tie(static_cast<std::size_t>(kMaxB) * kK);
        for (int r = 0; r < kMaxB; ++r) {
            for (int j = 0; j < kK; ++j) {
                h_x_tie[static_cast<std::size_t>(r) * kK + j] = q4::engine::mtp_f32_to_bf16_bits(
                    q4::engine::mtp_bf16_bits_to_f32(h_w_bits[17 * kK + j]) * 10.0f);
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_x.ptr, h_x_tie.data(), h_x_tie.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream));
        int tie_mm = 0;
        for (int b : {1, 2, 3, 4}) {
            q4::engine::launch_mtp_draft_lm_head_int4_top2(
                d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_ids.ptr, d_out_logits.ptr,
                d_ws.ptr, ws_bytes, b, kN, kK, stream, 188);
            std::vector<int32_t> got(static_cast<std::size_t>(b) * 2u);
            std::vector<float> got_l(static_cast<std::size_t>(b) * 2u);
            CHECK_CUDA(cudaMemcpyAsync(got.data(), d_out_ids.ptr, got.size() * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_l.data(), d_out_logits.ptr, got_l.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int r = 0; r < b; ++r) {
                if (got[r * 2 + 0] != 17 || got[r * 2 + 1] != 500 ||
                    got_l[r * 2 + 0] != got_l[r * 2 + 1]) {
                    ++tie_mm;
                }
            }
        }

        std::cout << "[INFO] draft_lm_head_int4_top2 id_mm=" << id_mm
                  << " logit_mm=" << logit_mm << " edge_mm=" << edge_mm
                  << " tie_mm=" << tie_mm << "\n";
        check_true(id_mm == 0 && logit_mm == 0,
                   "launch_mtp_draft_lm_head_int4_top2 CUDA Graph must match CPU INT4 ref");
        check_true(edge_mm == 0, "launch_mtp_draft_lm_head_int4_top2 odd/small-N mismatch");
        check_true(tie_mm == 0, "launch_mtp_draft_lm_head_int4_top2 lower-ID tie-break mismatch");
    }

    // 2. SM120 latency & bandwidth microbenchmark strictly < 16 MiB VRAM (N=12288, K=2048 => 12.75 MiB).
    {
        constexpr int kBenchN = 12288;
        constexpr int kK = static_cast<int>(q4::engine::kHidden);
        constexpr int kMaxB = 4;
        GpuBuf<uint32_t> d_w_packed(static_cast<std::size_t>(kBenchN) * (kK / 8));
        GpuBuf<float> d_w_scales(static_cast<std::size_t>(kBenchN) * (kK / 128));
        GpuBuf<__nv_bfloat16> d_x(static_cast<std::size_t>(kMaxB) * kK);
        GpuBuf<int32_t> d_out_ids(static_cast<std::size_t>(kMaxB) * 2u);
        GpuBuf<float> d_out_logits(static_cast<std::size_t>(kMaxB) * 2u);
        const std::size_t ws_bytes = q4::engine::mtp_draft_lm_head_int4_top2_workspace_bytes(kMaxB, 188);
        GpuBuf<uint8_t> d_ws(ws_bytes);

        CHECK_CUDA(cudaMemsetAsync(d_w_packed.ptr, 0x89, d_w_packed.bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_w_scales.ptr, 0x3D, d_w_scales.bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_x.ptr, 0x3C, d_x.bytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        const double bytes_moved = static_cast<double>(d_w_packed.bytes + d_w_scales.bytes);
        const double full_vocab_bytes = static_cast<double>(q4::engine::kMtpDraftLmHeadTotalBytes);
        constexpr int kGraphRepeat = 20;

        for (int b : {1, 2, 4}) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < kGraphRepeat; ++r) {
                q4::engine::launch_mtp_draft_lm_head_int4_top2(
                    d_x.ptr, d_w_packed.ptr, d_w_scales.ptr, d_out_ids.ptr, d_out_logits.ptr,
                    d_ws.ptr, ws_bytes, b, kBenchN, kK, stream, 188);
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            double best_us = 1e9;
            for (int burst = 0; burst < 6; ++burst) {
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < 10; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                const double us = (static_cast<double>(ms) * 1000.0) / (10 * kGraphRepeat);
                if (us < best_us) best_us = us;
            }
            const double gbps = (bytes_moved / 1e9) / (best_us / 1e6);
            const double est_full_us = (full_vocab_bytes / 1e9) / (gbps / 1e6);
            std::cout << "[BENCH] draft_lm_head_int4_top2_graph(N=" << kBenchN << ", K=2048, B=" << b
                      << "): " << best_us << " us (" << gbps << " GB/s, full-248k est="
                      << est_full_us << " us)\n";
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

// Tests 2-branch tree greedy & exact SpecInfer lossless stochastic verification on GPU:
// 1. Greedy tree CUDA Graph 500x overwrite consistency check across K={0,1,3,4,5}, B={1,4,8}, seq & step-major.
// 2. Stochastic tree CUDA Graph 100x overwrite bit-exact match vs CPU ref (one-hot & general q_A, q_B,
//    mixed greedy/top-k/top-p, unsorted inputs, +Inf/NaN, padded stride).
// 3. GPU empirical Monte Carlo lossless distribution check (64,000 draws each for one-hot Top-2
//    and general SpecInfer (q_A, q_B): TV distance < 0.01, chi-square < 25).
// 4. Latency benchmarks for greedy & stochastic 2-branch tree verify (< 16 MiB VRAM).
void test_verify_tree_2branch_greedy_and_stochastic_gpu() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 1. Greedy 2-branch tree verify: CUDA Graph capture + overwrite replay.
    {
        int greedy_mm = 0;
        for (int K : {0, 1, 3, 5}) {
            const int steps = K + 1;
            for (int B : {1, 4, 8}) {
                for (int stride : {0, B, B + 2}) {
                    const int eff_stride = (stride == 0) ? 0 : stride;
                    const std::size_t t_elems = (eff_stride > 0)
                        ? static_cast<std::size_t>(steps) * eff_stride
                        : static_cast<std::size_t>(B) * steps;
                    GpuBuf<int32_t> d_da(std::max<std::size_t>(1u, static_cast<std::size_t>(B) * K));
                    GpuBuf<int32_t> d_db(std::max<std::size_t>(1u, static_cast<std::size_t>(B) * K));
                    GpuBuf<int32_t> d_ta(t_elems);
                    GpuBuf<int32_t> d_tb(t_elems);
                    GpuBuf<q4::engine::MtpTree2BranchVerifyDeviceOutput> d_out(B);

                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    q4::engine::launch_mtp_verify_tree_2branch_greedy(
                        d_da.ptr, d_db.ptr, d_ta.ptr, d_tb.ptr, d_out.ptr,
                        B, K, stream, eff_stride);
                    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                    std::vector<int32_t> h_da(std::max<std::size_t>(1u, static_cast<std::size_t>(B) * K));
                    std::vector<int32_t> h_db(std::max<std::size_t>(1u, static_cast<std::size_t>(B) * K));
                    std::vector<int32_t> h_ta(t_elems, 0);
                    std::vector<int32_t> h_tb(t_elems, 0);
                    std::vector<q4::engine::MtpTree2BranchVerifyDeviceOutput> h_out(B);

                    const int iters = (K == 3 && B == 4 && eff_stride == 4) ? 500 : 12;
                    for (int iter = 0; iter < iters; ++iter) {
                        for (int b = 0; b < B; ++b) {
                            const int mode = (iter + b) % (2 * K + 1);
                            for (int d = 0; d < K; ++d) {
                                h_da[b * K + d] = 1000 + iter * 13 + b * 31 + d;
                                h_db[b * K + d] = 5000 + iter * 17 + b * 37 + d;
                            }
                            auto set_t = [&](std::vector<int32_t>& tbl, int s, int32_t v) {
                                if (eff_stride > 0) tbl[static_cast<std::size_t>(s) * eff_stride + b] = v;
                                else tbl[static_cast<std::size_t>(b) * steps + s] = v;
                            };
                            if (K == 0 || mode == 0) {
                                // Both miss (or K=0).
                                const int32_t y0 = 90000 + iter * 7 + b;
                                set_t(h_ta, 0, y0);
                                set_t(h_tb, 0, y0);
                                for (int s = 1; s < steps; ++s) {
                                    set_t(h_ta, s, 80000 + s);
                                    set_t(h_tb, s, 81000 + s);
                                }
                            } else if (mode <= K) {
                                // Branch A wins with accepted_len = mode in [1..K].
                                for (int s = 0; s < mode; ++s) set_t(h_ta, s, h_da[b * K + s]);
                                set_t(h_ta, mode, 30000 + iter * 5 + b * 11 + mode);
                                for (int s = mode + 1; s < steps; ++s) set_t(h_ta, s, 39999);
                                set_t(h_tb, 0, h_da[b * K + 0]);
                                for (int s = 1; s < steps; ++s) set_t(h_tb, s, 49999);
                            } else {
                                // Branch B wins with accepted_len = (mode - K) in [1..K] after a[0] miss!
                                const int want_acc = mode - K;
                                set_t(h_ta, 0, h_db[b * K + 0]);
                                for (int s = 1; s < steps; ++s) set_t(h_ta, s, 59999);
                                for (int s = 0; s < want_acc; ++s) set_t(h_tb, s, h_db[b * K + s]);
                                set_t(h_tb, want_acc, 60000 + iter * 5 + b * 11 + want_acc);
                                for (int s = want_acc + 1; s < steps; ++s) set_t(h_tb, s, 69999);
                            }
                        }

                        CHECK_CUDA(cudaMemcpyAsync(d_da.ptr, h_da.data(), d_da.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_db.ptr, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_ta.ptr, h_ta.data(), d_ta.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_tb.ptr, h_tb.data(), d_tb.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaGraphLaunch(exec, stream));
                        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));

                        for (int b = 0; b < B; ++b) {
                            std::vector<int32_t> la(K), lb(K), ta(steps), tb(steps);
                            for (int d = 0; d < K; ++d) {
                                la[d] = h_da[b * K + d];
                                lb[d] = h_db[b * K + d];
                            }
                            for (int s = 0; s < steps; ++s) {
                                ta[s] = (eff_stride > 0) ? h_ta[static_cast<std::size_t>(s) * eff_stride + b]
                                                         : h_ta[static_cast<std::size_t>(b) * steps + s];
                                tb[s] = (eff_stride > 0) ? h_tb[static_cast<std::size_t>(s) * eff_stride + b]
                                                         : h_tb[static_cast<std::size_t>(b) * steps + s];
                            }
                            const auto exp = q4::engine::mtp_verify_tree_2branch_greedy_cpu(la, lb, ta, tb);
                            if (std::memcmp(&h_out[b], &exp, sizeof(exp)) != 0) ++greedy_mm;
                        }
                    }
                    CHECK_CUDA(cudaGraphExecDestroy(exec));
                    CHECK_CUDA(cudaGraphDestroy(graph));
                }
            }
        }
        std::cout << "[INFO] verify_tree_2branch_greedy CUDA Graph parity mismatches=" << greedy_mm << "\n";
        check_true(greedy_mm == 0, "launch_mtp_verify_tree_2branch_greedy CUDA Graph parity mismatch");
    }

    // 2. Stochastic 2-branch tree verify: bit-exact GPU vs CPU match inside CUDA Graph
    //    across mixed greedy/top-k/top-p, one-hot & explicit (q_A, q_B), unsorted logits, +Inf/NaN,
    //    K={0,1,3,5}, seq-major & padded step-major stride.
    {
        constexpr int kKMax = 32;
        constexpr int kV = 4096;
        int stoch_mm = 0;
        std::mt19937 rng(0x570C72EEu);
        std::normal_distribution<float> norm(0.0f, 2.0f);
        std::uniform_real_distribution<double> udist(0.0, 0.999999);

        for (int K : {0, 1, 3, 5}) {
            const int steps = K + 1;
            constexpr int kB = 4;
            for (int stride : {0, 6}) { // seq-major AND padded step-major (stride=6 > B=4)
                for (int use_explicit_q : {0, 1}) {
                    const int eff_b = (stride > 0) ? stride : kB;
                    const std::size_t t_rows = static_cast<std::size_t>(steps) * eff_b;
                    const std::size_t q_rows = std::max<std::size_t>(1u, static_cast<std::size_t>(K) * eff_b);

                    GpuBuf<float> d_va(t_rows * kKMax), d_vb(t_rows * kKMax);
                    GpuBuf<int32_t> d_ia(t_rows * kKMax), d_ib(t_rows * kKMax);
                    GpuBuf<int32_t> d_da(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    GpuBuf<int32_t> d_db(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    GpuBuf<float> d_qa(q_rows * kKMax), d_qb(q_rows * kKMax);
                    GpuBuf<float> d_temps(kB), d_topps(kB);
                    GpuBuf<int32_t> d_topks(kB);
                    GpuBuf<double> d_ua(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    GpuBuf<double> d_ub(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    GpuBuf<double> d_us(static_cast<std::size_t>(kB) * steps);
                    GpuBuf<q4::engine::MtpTree2BranchVerifyDeviceOutput> d_out(kB);

                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    q4::engine::launch_mtp_verify_tree_2branch_stochastic(
                        d_va.ptr, d_ia.ptr, d_vb.ptr, d_ib.ptr,
                        d_da.ptr, d_db.ptr,
                        use_explicit_q ? d_qa.ptr : nullptr,
                        use_explicit_q ? d_qb.ptr : nullptr,
                        d_temps.ptr, d_topks.ptr, d_topps.ptr,
                        d_ua.ptr, d_ub.ptr, d_us.ptr, d_out.ptr,
                        kB, K, kKMax, kV, stream, stride);
                    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                    std::vector<float> h_va(t_rows * kKMax), h_vb(t_rows * kKMax);
                    std::vector<int32_t> h_ia(t_rows * kKMax), h_ib(t_rows * kKMax);
                    std::vector<int32_t> h_da(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    std::vector<int32_t> h_db(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    std::vector<float> h_qa(q_rows * kKMax, 0.0f), h_qb(q_rows * kKMax, 0.0f);
                    std::vector<float> h_temps = {0.0f, 0.7f, 1.0f, 1.3f};
                    std::vector<int32_t> h_topks = {0, 12, 32, 8};
                    std::vector<float> h_topps = {1.0f, 0.90f, 0.85f, 0.95f};
                    std::vector<double> h_ua(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    std::vector<double> h_ub(std::max<std::size_t>(1u, static_cast<std::size_t>(kB) * K));
                    std::vector<double> h_us(static_cast<std::size_t>(kB) * steps);
                    std::vector<q4::engine::MtpTree2BranchVerifyDeviceOutput> h_out(kB);

                    CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_temps.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_topks.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_topps.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));

                    const int iters = (K == 3 && stride == 0) ? 50 : 8;
                    for (int iter = 0; iter < iters; ++iter) {
                        auto row_idx = [&](int b, int s) -> std::size_t {
                            return (stride > 0) ? (static_cast<std::size_t>(s) * stride + b)
                                                : (static_cast<std::size_t>(b) * steps + s);
                        };
                        auto q_row_idx = [&](int b, int s) -> std::size_t {
                            return (stride > 0) ? (static_cast<std::size_t>(s) * stride + b)
                                                : (static_cast<std::size_t>(b) * K + s);
                        };
                        for (int b = 0; b < kB; ++b) {
                            for (int s = 0; s < steps; ++s) {
                                const std::size_t ri = row_idx(b, s) * kKMax;
                                // Populate unique token IDs (deliberately unsorted on odd iters!).
                                std::vector<int32_t> perm(kKMax);
                                for (int j = 0; j < kKMax; ++j) perm[j] = ((iter * 19 + b * 53 + s * 7 + j * 11) % kV);
                                // Ensure uniqueness.
                                for (int j = 0; j < kKMax; ++j) perm[j] = (b * 200 + s * 35 + j) % kV;
                                if (iter & 1) std::reverse(perm.begin(), perm.end());
                                for (int j = 0; j < kKMax; ++j) {
                                    h_ia[ri + j] = perm[j];
                                    h_ib[ri + j] = (perm[j] + 1000) % kV;
                                    h_va[ri + j] = norm(rng);
                                    h_vb[ri + j] = norm(rng);
                                }
                                // Exercise tie-breaking & NaN/+Inf edge cases occasionally.
                                if (iter == 1 && b == 2 && s == 0) {
                                    h_va[ri + 0] = 3.0f;
                                    h_va[ri + 1] = 3.0f;
                                    h_va[ri + 2] = std::numeric_limits<float>::quiet_NaN();
                                }
                                if (s < K && use_explicit_q) {
                                    const std::size_t qi = q_row_idx(b, s) * kKMax;
                                    float sa = 0.0f, sb = 0.0f;
                                    for (int j = 0; j < kKMax; ++j) {
                                        h_qa[qi + j] = std::exp(norm(rng) * 0.5f);
                                        h_qb[qi + j] = std::exp(norm(rng) * 0.5f);
                                        sa += h_qa[qi + j];
                                        sb += h_qb[qi + j];
                                    }
                                    for (int j = 0; j < kKMax; ++j) {
                                        h_qa[qi + j] /= sa;
                                        h_qb[qi + j] /= sb;
                                    }
                                }
                            }
                            for (int s = 0; s < K; ++s) {
                                const std::size_t ri_a = row_idx(b, s) * kKMax;
                                const std::size_t ri_b = row_idx(b, s) * kKMax;
                                // Mix in-support and outside-support drafts.
                                h_da[b * K + s] = (iter % 4 == 0 && s == 0) ? (kV - 1) : h_ia[ri_a + (s % 3)];
                                h_db[b * K + s] = (s == 0) ? h_ia[ri_a + 1] : h_ib[ri_b + (s % 3)];
                                h_ua[b * K + s] = (iter % 4 == 0 && s == 0) ? 0.0 : udist(rng);
                                h_ub[b * K + s] = udist(rng);
                            }
                            for (int s = 0; s < steps; ++s) {
                                h_us[b * steps + s] = udist(rng);
                            }
                        }

                        CHECK_CUDA(cudaMemcpyAsync(d_va.ptr, h_va.data(), d_va.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_ia.ptr, h_ia.data(), d_ia.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_vb.ptr, h_vb.data(), d_vb.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_ib.ptr, h_ib.data(), d_ib.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_da.ptr, h_da.data(), d_da.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_db.ptr, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice, stream));
                        if (use_explicit_q) {
                            CHECK_CUDA(cudaMemcpyAsync(d_qa.ptr, h_qa.data(), d_qa.bytes, cudaMemcpyHostToDevice, stream));
                            CHECK_CUDA(cudaMemcpyAsync(d_qb.ptr, h_qb.data(), d_qb.bytes, cudaMemcpyHostToDevice, stream));
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_ua.ptr, h_ua.data(), d_ua.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_ub.ptr, h_ub.data(), d_ub.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemsetAsync(d_out.ptr, 0xCC, d_out.bytes, stream));

                        CHECK_CUDA(cudaGraphLaunch(exec, stream));
                        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));

                        for (int b = 0; b < kB; ++b) {
                            std::vector<float> va(steps * kKMax), vb(steps * kKMax);
                            std::vector<int32_t> ia(steps * kKMax), ib(steps * kKMax);
                            std::vector<float> qa(use_explicit_q ? K * kKMax : 0);
                            std::vector<float> qb(use_explicit_q ? K * kKMax : 0);
                            for (int s = 0; s < steps; ++s) {
                                const std::size_t src = row_idx(b, s) * kKMax;
                                std::copy_n(h_va.data() + src, kKMax, va.data() + s * kKMax);
                                std::copy_n(h_ia.data() + src, kKMax, ia.data() + s * kKMax);
                                std::copy_n(h_vb.data() + src, kKMax, vb.data() + s * kKMax);
                                std::copy_n(h_ib.data() + src, kKMax, ib.data() + s * kKMax);
                                if (s < K && use_explicit_q) {
                                    const std::size_t qsrc = q_row_idx(b, s) * kKMax;
                                    std::copy_n(h_qa.data() + qsrc, kKMax, qa.data() + s * kKMax);
                                    std::copy_n(h_qb.data() + qsrc, kKMax, qb.data() + s * kKMax);
                                }
                            }
                            std::vector<int32_t> da(K), db(K);
                            std::vector<double> ua(K), ub(K), us(steps);
                            for (int s = 0; s < K; ++s) {
                                da[s] = h_da[b * K + s];
                                db[s] = h_db[b * K + s];
                                ua[s] = h_ua[b * K + s];
                                ub[s] = h_ub[b * K + s];
                            }
                            for (int s = 0; s < steps; ++s) us[s] = h_us[b * steps + s];
                            const auto exp = q4::engine::mtp_verify_tree_2branch_stochastic_cpu(
                                da, db, va, ia, vb, ib, qa, qb,
                                h_temps[b], h_topks[b], h_topps[b],
                                ua, ub, us, kKMax, kV);
                            if (std::memcmp(&h_out[b], &exp, sizeof(exp)) != 0) ++stoch_mm;
                        }
                    }

                    CHECK_CUDA(cudaGraphExecDestroy(exec));
                    CHECK_CUDA(cudaGraphDestroy(graph));
                }
            }
        }
        std::cout << "[INFO] verify_tree_2branch_stochastic CUDA Graph bit-exact mismatches="
                  << stoch_mm << "\n";
        check_true(stoch_mm == 0,
                   "launch_mtp_verify_tree_2branch_stochastic CUDA Graph must match CPU bit-for-bit");
    }

    // 3. GPU Empirical Monte Carlo lossless check: 64,000 draws for BOTH deterministic Top-2 one-hot
    //    AND general SpecInfer (q_A, q_B) drafts -> TV distance < 0.01 & chi-square < 25.
    {
        constexpr int kV = 8;
        constexpr int kK = 1;
        constexpr int kSteps = kK + 1;
        constexpr int kBatch = 1024;
        constexpr int kRounds = 64; // 65,536 total draws!
        constexpr int kTotalDraws = kBatch * kRounds;

        const std::array<double, kV> target_p = {0.26, 0.20, 0.16, 0.12, 0.09, 0.07, 0.06, 0.04};
        std::array<float, kV> logits_f{};
        std::array<double, kV> exact_p{};
        double esum = 0.0;
        for (int i = 0; i < kV; ++i) logits_f[i] = static_cast<float>(std::log(target_p[i]));
        const double max_l = static_cast<double>(logits_f[0]);
        for (int i = 0; i < kV; ++i) {
            exact_p[i] = std::exp(static_cast<double>(logits_f[i]) - max_l);
            esum += exact_p[i];
        }
        for (int i = 0; i < kV; ++i) exact_p[i] /= esum;

        const std::vector<double> qa_d = {0.38, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05};
        const std::vector<double> qb_d = {0.08, 0.36, 0.18, 0.12, 0.08, 0.07, 0.06, 0.05};

        GpuBuf<float> d_va(kBatch * kSteps * kV), d_vb(kBatch * kSteps * kV);
        GpuBuf<int32_t> d_ia(kBatch * kSteps * kV), d_ib(kBatch * kSteps * kV);
        GpuBuf<int32_t> d_da(kBatch * kK), d_db(kBatch * kK);
        GpuBuf<float> d_qa(kBatch * kK * kV), d_qb(kBatch * kK * kV);
        GpuBuf<float> d_temps(kBatch), d_topps(kBatch);
        GpuBuf<int32_t> d_topks(kBatch);
        GpuBuf<double> d_ua(kBatch * kK), d_ub(kBatch * kK), d_us(kBatch * kSteps);
        GpuBuf<q4::engine::MtpTree2BranchVerifyDeviceOutput> d_out(kBatch);

        std::vector<float> h_va(kBatch * kSteps * kV), h_qa(kBatch * kK * kV), h_qb(kBatch * kK * kV);
        std::vector<int32_t> h_ia(kBatch * kSteps * kV);
        for (int b = 0; b < kBatch; ++b) {
            for (int s = 0; s < kSteps; ++s) {
                for (int i = 0; i < kV; ++i) {
                    h_va[(b * kSteps + s) * kV + i] = logits_f[i];
                    h_ia[(b * kSteps + s) * kV + i] = i;
                }
            }
            for (int i = 0; i < kV; ++i) {
                h_qa[b * kV + i] = static_cast<float>(qa_d[i]);
                h_qb[b * kV + i] = static_cast<float>(qb_d[i]);
            }
        }
        std::vector<float> h_t(kBatch, 1.0f), h_p(kBatch, 1.0f);
        std::vector<int32_t> h_k(kBatch, kV);
        CHECK_CUDA(cudaMemcpyAsync(d_va.ptr, h_va.data(), d_va.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_vb.ptr, h_va.data(), d_vb.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ia.ptr, h_ia.data(), d_ia.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ib.ptr, h_ia.data(), d_ib.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qa.ptr, h_qa.data(), d_qa.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qb.ptr, h_qb.data(), d_qb.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_t.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_k.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_p.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));

        std::mt19937_64 rng(0x69E059ECULL);
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        std::vector<int32_t> h_da(kBatch), h_db(kBatch);
        std::vector<double> h_ua(kBatch), h_ub(kBatch), h_us(kBatch * kSteps);
        std::vector<q4::engine::MtpTree2BranchVerifyDeviceOutput> h_out(kBatch);

        for (int mode = 0; mode < 2; ++mode) { // 0 = one-hot Top-2, 1 = general SpecInfer (q_A, q_B)
            std::array<int, kV> counts{};
            int acc_a = 0, acc_b = 0;
            for (int r = 0; r < kRounds; ++r) {
                for (int b = 0; b < kBatch; ++b) {
                    if (mode == 0) {
                        h_da[b] = 0;
                        h_db[b] = 1;
                    } else {
                        h_da[b] = q4::engine::mtp_draw_from_probs_cpu(
                            qa_d, std::min(udist(rng), std::nextafter(1.0, 0.0)));
                        h_db[b] = q4::engine::mtp_draw_from_probs_cpu(
                            qb_d, std::min(udist(rng), std::nextafter(1.0, 0.0)));
                    }
                    h_ua[b] = udist(rng);
                    h_ub[b] = udist(rng);
                    h_us[b * kSteps + 0] = udist(rng);
                    h_us[b * kSteps + 1] = udist(rng);
                }
                CHECK_CUDA(cudaMemcpyAsync(d_da.ptr, h_da.data(), d_da.bytes, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_db.ptr, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ua.ptr, h_ua.data(), d_ua.bytes, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ub.ptr, h_ub.data(), d_ub.bytes, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));

                q4::engine::launch_mtp_verify_tree_2branch_stochastic(
                    d_va.ptr, d_ia.ptr, d_vb.ptr, d_ib.ptr,
                    d_da.ptr, d_db.ptr,
                    (mode == 1) ? d_qa.ptr : nullptr,
                    (mode == 1) ? d_qb.ptr : nullptr,
                    d_temps.ptr, d_topks.ptr, d_topps.ptr,
                    d_ua.ptr, d_ub.ptr, d_us.ptr, d_out.ptr,
                    kBatch, kK, kV, kV, stream, 0);
                CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                for (int b = 0; b < kBatch; ++b) {
                    const int32_t tok = h_out[b].emitted_tokens[0];
                    if (tok >= 0 && tok < kV) ++counts[tok];
                    if (h_out[b].accepted_len == 1 && h_out[b].winning_branch == 0) ++acc_a;
                    else if (h_out[b].accepted_len == 1 && h_out[b].winning_branch == 1) ++acc_b;
                }
            }
            double tv = 0.0;
            double chi2 = 0.0;
            for (int i = 0; i < kV; ++i) {
                const double emp = static_cast<double>(counts[i]) / static_cast<double>(kTotalDraws);
                tv += 0.5 * std::fabs(emp - exact_p[i]);
                const double exp_c = exact_p[i] * static_cast<double>(kTotalDraws);
                const double diff = static_cast<double>(counts[i]) - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
            std::cout << "[INFO] gpu_specinfer_2branch_mc mode="
                      << (mode == 0 ? "onehot_top2" : "general_qAqB")
                      << " draws=" << kTotalDraws
                      << " accA=" << (static_cast<double>(acc_a) / kTotalDraws)
                      << " accB=" << (static_cast<double>(acc_b) / kTotalDraws)
                      << " TV=" << tv << " chi2=" << chi2 << "\n";
            check_true(tv < 0.01 && chi2 < 30.0,
                       "GPU SpecInfer 2-branch empirical distribution must match exact target p(x)");
            if (mode == 0) {
                check_true(std::fabs(static_cast<double>(acc_a) / kTotalDraws - exact_p[0]) < 0.01,
                           "GPU one-hot Top-2 Branch A accept rate must match p(a0)");
                check_true(std::fabs(static_cast<double>(acc_b) / kTotalDraws - exact_p[1]) < 0.01,
                           "GPU one-hot Top-2 Branch B accept rate must match p(b0)");
            }
        }
    }

    // 4. Latency benchmarks for launch_mtp_verify_tree_2branch_{greedy,stochastic} (B=1,4; K=3,5).
    {
        constexpr int kMaxB = 4;
        constexpr int kMaxK = 5;
        constexpr int kSteps = kMaxK + 1;
        constexpr int kKMax = 64;
        GpuBuf<int32_t> d_da(kMaxB * kMaxK), d_db(kMaxB * kMaxK);
        GpuBuf<int32_t> d_ta(kMaxB * kSteps), d_tb(kMaxB * kSteps);
        GpuBuf<float> d_va(kMaxB * kSteps * kKMax), d_vb(kMaxB * kSteps * kKMax);
        GpuBuf<int32_t> d_ia(kMaxB * kSteps * kKMax), d_ib(kMaxB * kSteps * kKMax);
        GpuBuf<float> d_temps(kMaxB), d_topps(kMaxB);
        GpuBuf<int32_t> d_topks(kMaxB);
        GpuBuf<double> d_ua(kMaxB * kMaxK), d_ub(kMaxB * kMaxK), d_us(kMaxB * kSteps);
        GpuBuf<q4::engine::MtpTree2BranchVerifyDeviceOutput> d_out(kMaxB);

        std::vector<float> h_va(kMaxB * kSteps * kKMax);
        std::vector<int32_t> h_ia(kMaxB * kSteps * kKMax);
        for (int r = 0; r < kMaxB * kSteps; ++r) {
            for (int j = 0; j < kKMax; ++j) {
                h_va[r * kKMax + j] = 10.0f - 0.1f * static_cast<float>(j);
                h_ia[r * kKMax + j] = j + 10;
            }
        }
        std::vector<int32_t> h_da(kMaxB * kMaxK, 10), h_db(kMaxB * kMaxK, 11);
        std::vector<int32_t> h_ta(kMaxB * kSteps, 11), h_tb(kMaxB * kSteps, 11);
        std::vector<float> h_t(kMaxB, 0.8f), h_p(kMaxB, 0.95f);
        std::vector<int32_t> h_k(kMaxB, 64);
        std::vector<double> h_ua(kMaxB * kMaxK, 0.99), h_ub(kMaxB * kMaxK, 0.01), h_us(kMaxB * kSteps, 0.5);

        CHECK_CUDA(cudaMemcpyAsync(d_da.ptr, h_da.data(), d_da.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_db.ptr, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ta.ptr, h_ta.data(), d_ta.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_tb.ptr, h_tb.data(), d_tb.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_va.ptr, h_va.data(), d_va.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_vb.ptr, h_va.data(), d_vb.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ia.ptr, h_ia.data(), d_ia.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ib.ptr, h_ia.data(), d_ib.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_temps.ptr, h_t.data(), d_temps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topks.ptr, h_k.data(), d_topks.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_topps.ptr, h_p.data(), d_topps.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ua.ptr, h_ua.data(), d_ua.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ub.ptr, h_ub.data(), d_ub.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_us.ptr, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        constexpr int kGraphRep = 50;

        for (int K : {3, 5}) {
            for (int B : {1, 4}) {
                // Greedy graph bench.
                cudaGraph_t gg = nullptr;
                cudaGraphExec_t ge = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                for (int r = 0; r < kGraphRep; ++r) {
                    q4::engine::launch_mtp_verify_tree_2branch_greedy(
                        d_da.ptr, d_db.ptr, d_ta.ptr, d_tb.ptr, d_out.ptr, B, K, stream, 0);
                }
                CHECK_CUDA(cudaStreamEndCapture(stream, &gg));
                CHECK_CUDA(cudaGraphInstantiate(&ge, gg, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(ge, stream));
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < 20; ++i) CHECK_CUDA(cudaGraphLaunch(ge, stream));
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms_g = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms_g, ev0, ev1));
                const double us_g = (static_cast<double>(ms_g) * 1000.0) / (20 * kGraphRep);
                CHECK_CUDA(cudaGraphExecDestroy(ge));
                CHECK_CUDA(cudaGraphDestroy(gg));

                // Stochastic graph bench (k_max=64, full-accept Branch B path).
                cudaGraph_t gs = nullptr;
                cudaGraphExec_t gse = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                for (int r = 0; r < kGraphRep; ++r) {
                    q4::engine::launch_mtp_verify_tree_2branch_stochastic(
                        d_va.ptr, d_ia.ptr, d_vb.ptr, d_ib.ptr,
                        d_da.ptr, d_db.ptr, nullptr, nullptr,
                        d_temps.ptr, d_topks.ptr, d_topps.ptr,
                        d_ua.ptr, d_ub.ptr, d_us.ptr, d_out.ptr,
                        B, K, kKMax, 248320, stream, 0);
                }
                CHECK_CUDA(cudaStreamEndCapture(stream, &gs));
                CHECK_CUDA(cudaGraphInstantiate(&gse, gs, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(gse, stream));
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < 20; ++i) CHECK_CUDA(cudaGraphLaunch(gse, stream));
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms_s = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms_s, ev0, ev1));
                const double us_s = (static_cast<double>(ms_s) * 1000.0) / (20 * kGraphRep);
                CHECK_CUDA(cudaGraphExecDestroy(gse));
                CHECK_CUDA(cudaGraphDestroy(gs));

                std::cout << "[BENCH] verify_tree_2branch(B=" << B << ", K=" << K
                          << "): greedy=" << us_g << " us, stochastic(k=64)=" << us_s << " us\n";
            }
        }
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
}

} // namespace

int main() {
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        std::cerr << "[FAIL] No CUDA device available\n";
        return 1;
    }
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::cout << "[INFO] Running engine_mtp_gpu_test on " << prop.name
              << " (SM" << prop.major << prop.minor << ")\n";

    test_mtp_verify_greedy_graph_1000x(/*batch_size=*/1, /*step_major=*/false, 1000);
    test_mtp_verify_greedy_graph_1000x(/*batch_size=*/4, /*step_major=*/true, 1000);
    test_mtp_verify_greedy_graph_1000x(/*batch_size=*/8, /*step_major=*/true, 1000);
    test_mtp_verify_stochastic_graph_200x();
    test_lm_head_argmax_batched_graph();
    test_sampler_greedy_argmax_graph_200x();
    test_mtp_snapshot_rollback_and_batch_transitions();
    test_mtp_compact_topk_graph_100x();
    test_gdn_conv_snapshot_and_raw_tail_isolation();
    test_b1_mtp_ple_verify_snap_graph_10req();
    test_fast_sm120_topk_sampler_parity_and_bench();
    test_mtp_verify_stochastic_bf16_lossless_and_multilane();
    test_draft_lm_head_int4_quantize_argmax_and_bench();
    test_mtp_pre_fc_norms_split_v8_and_compact_topk_bench();
    test_mtp_k4_k5_greedy_and_stochastic_verify();
    test_fused_state_copy_and_mtp_verify_rollback();
    test_fused_lm_head_topk_and_direct_samplers();
    test_gpu_ple_fast_mod_parity();
    test_b1_k4_k5_snapshot_rollback_and_inline_staging();
    test_draft_lm_head_int4_top2_and_bench();
    test_verify_tree_2branch_greedy_and_stochastic_gpu();

    std::cout << "[INFO] Peak VRAM allocated by test: "
              << (static_cast<double>(g_peak_bytes) / (1024.0 * 1024.0))
              << " MiB (limit < 16 MiB)\n";

    if (g_failures != 0) {
        std::cerr << "[FAIL] engine_mtp_gpu_test failed with " << g_failures << " error(s)\n";
        return 1;
    }
    std::cout << "[PASS] engine_mtp_gpu_test passed\n";
    return 0;
}
