// Pure-CPU unit tests for Layer-2 reusable MoE routing workspace sizing and
// reference gating math across TopKThenSoftmax, SoftmaxThenTopK, and
// SigmoidBiasTopK. Compiles with Q4_CUDA=OFF and runs with CUDA_VISIBLE_DEVICES=''.

#include "engine/ops/moe_routing.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace q4::engine;

// Independent double-precision reference for cross-checking moe_router_cpu().
void independent_router_ref(
    const std::vector<float>& x,
    const std::vector<float>& w,
    const std::vector<float>* bias,
    const std::vector<float>* corr_bias,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    MoeRoutingKind kind,
    bool norm_topk_prob,
    float routed_scaling_factor,
    std::vector<int32_t>& out_ids,
    std::vector<double>& out_weights) {
    out_ids.assign(static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k), -1);
    out_weights.assign(static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k), 0.0);

    for (int t = 0; t < num_tokens; ++t) {
        std::vector<double> logits(static_cast<size_t>(num_experts), 0.0);
        double max_logit = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < num_experts; ++e) {
            double acc = 0.0;
            for (int h = 0; h < hidden_size; ++h) {
                acc += static_cast<double>(x[static_cast<size_t>(t) * hidden_size + h]) *
                       static_cast<double>(w[static_cast<size_t>(e) * hidden_size + h]);
            }
            if (bias != nullptr) {
                acc += static_cast<double>((*bias)[static_cast<size_t>(e)]);
            }
            // Match FP32 logit quantization performed by moe_router_cpu.
            const double lf = static_cast<double>(static_cast<float>(acc));
            logits[static_cast<size_t>(e)] = lf;
            if (lf > max_logit) {
                max_logit = lf;
            }
        }

        std::vector<double> scores(static_cast<size_t>(num_experts), 0.0);
        std::vector<double> sel_scores(static_cast<size_t>(num_experts), 0.0);
        if (kind == MoeRoutingKind::TopKThenSoftmax) {
            scores = logits;
            sel_scores = logits;
        } else if (kind == MoeRoutingKind::SoftmaxThenTopK) {
            double sum_e = 0.0;
            for (int e = 0; e < num_experts; ++e) {
                scores[static_cast<size_t>(e)] = std::exp(logits[static_cast<size_t>(e)] - max_logit);
                sum_e += scores[static_cast<size_t>(e)];
            }
            for (int e = 0; e < num_experts; ++e) {
                scores[static_cast<size_t>(e)] /= sum_e;
                sel_scores[static_cast<size_t>(e)] = scores[static_cast<size_t>(e)];
            }
        } else {
            for (int e = 0; e < num_experts; ++e) {
                const double p = 1.0 / (1.0 + std::exp(-logits[static_cast<size_t>(e)]));
                scores[static_cast<size_t>(e)] = p;
                sel_scores[static_cast<size_t>(e)] =
                    p + (corr_bias != nullptr ? static_cast<double>((*corr_bias)[static_cast<size_t>(e)]) : 0.0);
            }
        }

        std::vector<int32_t> order(static_cast<size_t>(num_experts));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const double sa = sel_scores[static_cast<size_t>(a)];
            const double sb = sel_scores[static_cast<size_t>(b)];
            if (sa != sb) {
                return sa > sb;
            }
            return a < b;
        });

        for (int k = 0; k < top_k; ++k) {
            const int32_t eid = order[static_cast<size_t>(k)];
            out_ids[static_cast<size_t>(t) * top_k + k] = eid;
            out_weights[static_cast<size_t>(t) * top_k + k] = scores[static_cast<size_t>(eid)];
        }

        const size_t base = static_cast<size_t>(t) * top_k;
        if (kind == MoeRoutingKind::TopKThenSoftmax) {
            double m_top = out_weights[base];
            for (int k = 1; k < top_k; ++k) {
                m_top = std::max(m_top, out_weights[base + k]);
            }
            double sum_w = 0.0;
            for (int k = 0; k < top_k; ++k) {
                out_weights[base + k] = std::exp(out_weights[base + k] - m_top);
                sum_w += out_weights[base + k];
            }
            for (int k = 0; k < top_k; ++k) {
                out_weights[base + k] = (out_weights[base + k] / sum_w) * routed_scaling_factor;
            }
        } else if (norm_topk_prob) {
            double sum_w = 0.0;
            for (int k = 0; k < top_k; ++k) {
                sum_w += out_weights[base + k];
            }
            const double denom = sum_w > 1.0e-20 ? sum_w : 1.0e-20;
            for (int k = 0; k < top_k; ++k) {
                out_weights[base + k] = (out_weights[base + k] / denom) * routed_scaling_factor;
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                out_weights[base + k] *= routed_scaling_factor;
            }
        }
    }
}

void test_workspace_layout_and_bytes() {
    // Non-positive dimensions produce zero workspace.
    Q4_TEST_CHECK(moe_router_workspace_bytes(0, 128) == 0u);
    Q4_TEST_CHECK(moe_router_workspace_bytes(-4, 128) == 0u);
    Q4_TEST_CHECK(moe_router_workspace_bytes(16, 0) == 0u);
    Q4_TEST_CHECK(moe_router_workspace_bytes(16, -8) == 0u);

    // Alignment helper checks.
    Q4_TEST_CHECK(moe_router_align_up(0u, 256u) == 0u);
    Q4_TEST_CHECK(moe_router_align_up(1u, 256u) == 256u);
    Q4_TEST_CHECK(moe_router_align_up(256u, 256u) == 256u);
    Q4_TEST_CHECK(moe_router_align_up(257u, 256u) == 512u);

    // gpt-oss-120b decode shape: M=1, E=128 -> 512 bytes FP32 logits + 4 MiB default scratch.
    const MoeRouterWorkspaceLayout decode_layout =
        compute_moe_router_workspace_layout(1, 128);
    Q4_TEST_CHECK(decode_layout.logits_bf16_offset == 0u);
    Q4_TEST_CHECK(decode_layout.gemm_ws_offset == 512u);
    Q4_TEST_CHECK(decode_layout.gemm_ws_bytes == (size_t{4} << 20));
    Q4_TEST_CHECK(decode_layout.total_bytes == 512u + (size_t{4} << 20));
    Q4_TEST_CHECK(moe_router_workspace_bytes(1, 128) == decode_layout.total_bytes);

    // Non-256-aligned logits size rounds up gemm_ws_offset cleanly.
    const MoeRouterWorkspaceLayout unaligned_layout =
        compute_moe_router_workspace_layout(3, 17, 1000u);
    const size_t raw_logits_bytes = 3u * 17u * sizeof(float);
    Q4_TEST_CHECK(unaligned_layout.logits_bf16_offset == 0u);
    Q4_TEST_CHECK(unaligned_layout.gemm_ws_offset >= raw_logits_bytes);
    Q4_TEST_CHECK((unaligned_layout.gemm_ws_offset % 256u) == 0u);
    Q4_TEST_CHECK((unaligned_layout.gemm_ws_bytes % 256u) == 0u);
    Q4_TEST_CHECK(unaligned_layout.gemm_ws_bytes == 1024u);
    Q4_TEST_CHECK(unaligned_layout.total_bytes ==
                  unaligned_layout.gemm_ws_offset + unaligned_layout.gemm_ws_bytes);
    Q4_TEST_CHECK(moe_router_workspace_bytes(3, 17, 1000u) == unaligned_layout.total_bytes);

    // Prefill shape: M=4096, E=128 -> 2 MiB FP32 logits + 4 MiB scratch = 6 MiB.
    const size_t prefill_bytes = moe_router_workspace_bytes(4096, 128);
    Q4_TEST_CHECK(prefill_bytes == (size_t{6} << 20));
}

void test_input_validation_and_empty_noop() {
    // Zero tokens or zero top_k is a safe no-op.
    int32_t sentinel_id = 777;
    float sentinel_w = 123.5f;
    moe_router_cpu(
        nullptr, nullptr, nullptr, nullptr,
        &sentinel_id, &sentinel_w,
        0, 4, 8, 2, MoeRoutingKind::TopKThenSoftmax);
    moe_router_cpu(
        nullptr, nullptr, nullptr, nullptr,
        &sentinel_id, &sentinel_w,
        2, 4, 8, 0, MoeRoutingKind::SoftmaxThenTopK);
    Q4_TEST_CHECK(sentinel_id == 777);
    Q4_TEST_CHECK(sentinel_w == 123.5f);

    std::vector<float> x(4, 1.0f);
    std::vector<float> w(16, 1.0f);
    std::vector<int32_t> ids(2, 0);
    std::vector<float> weights(2, 0.0f);

    auto expect_invalid = [](auto fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        Q4_TEST_CHECK(threw);
    };

    expect_invalid([&] {
        moe_router_cpu(nullptr, w.data(), nullptr, nullptr, ids.data(), weights.data(),
                       1, 4, 4, 2, MoeRoutingKind::TopKThenSoftmax);
    });
    expect_invalid([&] {
        moe_router_cpu(x.data(), nullptr, nullptr, nullptr, ids.data(), weights.data(),
                       1, 4, 4, 2, MoeRoutingKind::TopKThenSoftmax);
    });
    expect_invalid([&] {
        moe_router_cpu(x.data(), w.data(), nullptr, nullptr, nullptr, weights.data(),
                       1, 4, 4, 2, MoeRoutingKind::TopKThenSoftmax);
    });
    expect_invalid([&] {
        moe_router_cpu(x.data(), w.data(), nullptr, nullptr, ids.data(), nullptr,
                       1, 4, 4, 2, MoeRoutingKind::TopKThenSoftmax);
    });
    expect_invalid([&] {
        moe_router_cpu(x.data(), w.data(), nullptr, nullptr, ids.data(), weights.data(),
                       1, 0, 4, 2, MoeRoutingKind::TopKThenSoftmax);
    });
    expect_invalid([&] {
        moe_router_cpu(x.data(), w.data(), nullptr, nullptr, ids.data(), weights.data(),
                       1, 4, 0, 2, MoeRoutingKind::TopKThenSoftmax);
    });
    expect_invalid([&] {
        moe_router_cpu(x.data(), w.data(), nullptr, nullptr, ids.data(), weights.data(),
                       1, 4, 4, 5, MoeRoutingKind::TopKThenSoftmax);
    });
}

void test_topk_then_softmax_analytical() {
    // Hidden size 1 with x = [1.0] so dot products equal weight entries directly.
    const std::vector<float> x = {1.0f};
    const std::vector<float> w_a = {1.0f, 3.0f, 2.0f, -5.0f, 0.5f};
    // Perturb non-Top-2 experts (indices 0, 3, 4); Top-2 softmax must be invariant!
    const std::vector<float> w_b = {1.5f, 3.0f, 2.0f, 1.9f, -10.0f};

    std::vector<int32_t> ids_a(2), ids_b(2);
    std::vector<float> wt_a(2), wt_b(2);

    moe_router_cpu(
        x.data(), w_a.data(), nullptr, nullptr,
        ids_a.data(), wt_a.data(),
        1, 1, 5, 2, MoeRoutingKind::TopKThenSoftmax, /*norm_topk_prob=*/true, 1.0f);
    moe_router_cpu(
        x.data(), w_b.data(), nullptr, nullptr,
        ids_b.data(), wt_b.data(),
        1, 1, 5, 2, MoeRoutingKind::TopKThenSoftmax, /*norm_topk_prob=*/false, 1.0f);

    Q4_TEST_CHECK(ids_a[0] == 1 && ids_a[1] == 2);
    Q4_TEST_CHECK(ids_b[0] == 1 && ids_b[1] == 2);

    const double exp0 = 1.0;
    const double exp1 = std::exp(-1.0);
    const double expected_w0 = exp0 / (exp0 + exp1);
    const double expected_w1 = exp1 / (exp0 + exp1);

    Q4_TEST_EXPECT_NEAR(wt_a[0], expected_w0, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_a[1], expected_w1, 1.0e-6);
    // Invariant to non-Top-K logits and to norm_topk_prob flag.
    Q4_TEST_EXPECT_NEAR(wt_b[0], wt_a[0], 1.0e-7);
    Q4_TEST_EXPECT_NEAR(wt_b[1], wt_a[1], 1.0e-7);

    // Optional bias shifts selection and logits, and routed_scaling_factor scales weights.
    const std::vector<float> bias = {4.0f, 0.0f, 0.0f, 10.0f, 0.0f};
    // Logits with bias: [5.0, 3.0, 2.0, 5.0, 0.5] -> top-2 are 0 and 3 (tie at 5.0, 0 < 3).
    const std::vector<float> ignored_corr = {0.0f, 0.0f, 0.0f, 0.0f, 100.0f};
    std::vector<int32_t> ids_bias(2);
    std::vector<float> wt_bias(2);
    moe_router_cpu(
        x.data(), w_a.data(), bias.data(), ignored_corr.data(),
        ids_bias.data(), wt_bias.data(),
        1, 1, 5, 2, MoeRoutingKind::TopKThenSoftmax, true, 2.5f);
    Q4_TEST_CHECK(ids_bias[0] == 0 && ids_bias[1] == 3);
    Q4_TEST_EXPECT_NEAR(wt_bias[0], 1.25, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_bias[1], 1.25, 1.0e-6);
}

void test_softmax_then_topk_analytical() {
    const std::vector<float> x = {1.0f};
    const std::vector<float> w = {0.0f, 2.0f, 1.0f, 2.0f};
    const std::vector<float> bias = {0.5f, 0.0f, 0.5f, 1.0f};
    // Logits with bias: [0.5, 2.0, 1.5, 3.0] -> order: 3 (3.0), 1 (2.0), 2 (1.5), 0 (0.5).

    std::vector<int32_t> ids_unnorm(2), ids_norm(2);
    std::vector<float> wt_unnorm(2), wt_norm(2);

    moe_router_cpu(
        x.data(), w.data(), bias.data(), nullptr,
        ids_unnorm.data(), wt_unnorm.data(),
        1, 1, 4, 2, MoeRoutingKind::SoftmaxThenTopK, /*norm_topk_prob=*/false, 2.0f);
    moe_router_cpu(
        x.data(), w.data(), bias.data(), nullptr,
        ids_norm.data(), wt_norm.data(),
        1, 1, 4, 2, MoeRoutingKind::SoftmaxThenTopK, /*norm_topk_prob=*/true, 2.0f);

    Q4_TEST_CHECK(ids_unnorm[0] == 3 && ids_unnorm[1] == 1);
    Q4_TEST_CHECK(ids_norm[0] == 3 && ids_norm[1] == 1);

    const double e0 = std::exp(0.5 - 3.0);
    const double e1 = std::exp(2.0 - 3.0);
    const double e2 = std::exp(1.5 - 3.0);
    const double e3 = std::exp(3.0 - 3.0);
    const double sum_all = e0 + e1 + e2 + e3;
    const double p3 = e3 / sum_all;
    const double p1 = e1 / sum_all;

    // Unnormalized preserves full-softmax probability mass (strictly < scale).
    Q4_TEST_EXPECT_NEAR(wt_unnorm[0], p3 * 2.0, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_unnorm[1], p1 * 2.0, 1.0e-6);
    Q4_TEST_CHECK(wt_unnorm[0] + wt_unnorm[1] < 2.0f);

    // Renormalized sums to routed_scaling_factor.
    const double top_sum = p3 + p1;
    Q4_TEST_EXPECT_NEAR(wt_norm[0], (p3 / top_sum) * 2.0, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_norm[1], (p1 / top_sum) * 2.0, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_norm[0] + wt_norm[1], 2.0, 1.0e-6);

    // Shift invariance for extreme positive/negative logits.
    const std::vector<float> w_shifted = {500.5f, 502.0f, 501.5f, 503.0f};
    std::vector<int32_t> ids_shift(2);
    std::vector<float> wt_shift(2);
    moe_router_cpu(
        x.data(), w_shifted.data(), nullptr, nullptr,
        ids_shift.data(), wt_shift.data(),
        1, 1, 4, 2, MoeRoutingKind::SoftmaxThenTopK, /*norm_topk_prob=*/false, 2.0f);
    Q4_TEST_CHECK(ids_shift[0] == 3 && ids_shift[1] == 1);
    Q4_TEST_EXPECT_NEAR(wt_shift[0], wt_unnorm[0], 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_shift[1], wt_unnorm[1], 1.0e-6);
}

void test_sigmoid_bias_topk_analytical() {
    const std::vector<float> x = {1.0f};
    const std::vector<float> w = {-1.0f, 2.0f, 0.0f, 1.0f};
    const std::vector<float> bias = {0.0f, 0.0f, 0.0f, 0.0f};
    // Unbiased probabilities p = sigmoid(w):
    //   e=0: ~0.26894, e=1: ~0.88080, e=2: 0.50000, e=3: ~0.73106
    // Apply correction bias that promotes e=0 above e=3 while leaving output weights unbiased.
    const std::vector<float> corr = {0.60f, 0.0f, 0.0f, -0.20f};
    // Selection scores p + corr:
    //   e=0: ~0.86894 (rank 2), e=1: ~0.88080 (rank 1), e=2: 0.50000, e=3: ~0.53106

    std::vector<int32_t> ids_unnorm(2), ids_norm(2), ids_nocorr(2);
    std::vector<float> wt_unnorm(2), wt_norm(2), wt_nocorr(2);

    moe_router_cpu(
        x.data(), w.data(), bias.data(), corr.data(),
        ids_unnorm.data(), wt_unnorm.data(),
        1, 1, 4, 2, MoeRoutingKind::SigmoidBiasTopK, /*norm_topk_prob=*/false, 1.5f);
    moe_router_cpu(
        x.data(), w.data(), bias.data(), corr.data(),
        ids_norm.data(), wt_norm.data(),
        1, 1, 4, 2, MoeRoutingKind::SigmoidBiasTopK, /*norm_topk_prob=*/true, 2.5f);
    moe_router_cpu(
        x.data(), w.data(), nullptr, nullptr,
        ids_nocorr.data(), wt_nocorr.data(),
        1, 1, 4, 2, MoeRoutingKind::SigmoidBiasTopK, /*norm_topk_prob=*/true, 1.0f);

    // Without correction bias, top-2 are e=1 and e=3.
    Q4_TEST_CHECK(ids_nocorr[0] == 1 && ids_nocorr[1] == 3);

    // With correction bias, top-2 are e=1 and e=0.
    Q4_TEST_CHECK(ids_unnorm[0] == 1 && ids_unnorm[1] == 0);
    Q4_TEST_CHECK(ids_norm[0] == 1 && ids_norm[1] == 0);

    const double p0 = 1.0 / (1.0 + std::exp(1.0));
    const double p1 = 1.0 / (1.0 + std::exp(-2.0));

    // Output weights must use UNBIASED p0 and p1, not p + corr.
    Q4_TEST_EXPECT_NEAR(wt_unnorm[0], p1 * 1.5, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_unnorm[1], p0 * 1.5, 1.0e-6);

    const double denom = p1 + p0;
    Q4_TEST_EXPECT_NEAR(wt_norm[0], (p1 / denom) * 2.5, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_norm[1], (p0 / denom) * 2.5, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_norm[0] + wt_norm[1], 2.5, 1.0e-6);

    // Extreme negative logits (p == 0.0f) must guard denominator against division by zero.
    const std::vector<float> w_neg = {-1000.0f, -1000.0f, -1000.0f};
    std::vector<int32_t> ids_zero(2);
    std::vector<float> wt_zero(2);
    moe_router_cpu(
        x.data(), w_neg.data(), nullptr, nullptr,
        ids_zero.data(), wt_zero.data(),
        1, 1, 3, 2, MoeRoutingKind::SigmoidBiasTopK, /*norm_topk_prob=*/true, 2.0f);
    Q4_TEST_CHECK(ids_zero[0] == 0 && ids_zero[1] == 1);
    Q4_TEST_CHECK(std::isfinite(wt_zero[0]) && std::isfinite(wt_zero[1]));
    Q4_TEST_EXPECT_NEAR(wt_zero[0], 0.0, 1.0e-12);
    Q4_TEST_EXPECT_NEAR(wt_zero[1], 0.0, 1.0e-12);
}

void test_deterministic_tie_breaking_all_modes() {
    const std::vector<float> x = {1.0f};

    // Case 1: All 8 experts exactly tied -> must pick [0, 1, 2, 3].
    const std::vector<float> w_all_tie(8, 1.25f);
    for (MoeRoutingKind kind : {
             MoeRoutingKind::TopKThenSoftmax,
             MoeRoutingKind::SoftmaxThenTopK,
             MoeRoutingKind::SigmoidBiasTopK}) {
        std::vector<int32_t> ids(4, -1);
        std::vector<float> wt(4, 0.0f);
        moe_router_cpu(
            x.data(), w_all_tie.data(), nullptr, nullptr,
            ids.data(), wt.data(),
            1, 1, 8, 4, kind, /*norm_topk_prob=*/true, 1.0f);
        Q4_TEST_CHECK(ids[0] == 0 && ids[1] == 1 && ids[2] == 2 && ids[3] == 3);
        for (int k = 0; k < 4; ++k) {
            Q4_TEST_EXPECT_NEAR(wt[static_cast<size_t>(k)], 0.25, 1.0e-6);
        }
    }

    // Case 2: Partial tie crossing the Top-4 boundary.
    // Unique top-2: e=7 (score 5.0), e=2 (score 4.0);
    // Five-way tie at score 2.0 across e={1, 3, 4, 6, 8} -> must pick 1, 3 (smallest indices).
    const std::vector<float> w_partial = {
        -1.0f, 2.0f, 4.0f, 2.0f, 2.0f, 0.0f, 2.0f, 5.0f, 2.0f};
    for (MoeRoutingKind kind : {
             MoeRoutingKind::TopKThenSoftmax,
             MoeRoutingKind::SoftmaxThenTopK,
             MoeRoutingKind::SigmoidBiasTopK}) {
        std::vector<int32_t> ids(4, -1);
        std::vector<float> wt(4, 0.0f);
        moe_router_cpu(
            x.data(), w_partial.data(), nullptr, nullptr,
            ids.data(), wt.data(),
            1, 1, 9, 4, kind, /*norm_topk_prob=*/true, 1.0f);
        Q4_TEST_CHECK(ids[0] == 7);
        Q4_TEST_CHECK(ids[1] == 2);
        Q4_TEST_CHECK(ids[2] == 1);
        Q4_TEST_CHECK(ids[3] == 3);
    }

    // Case 3: SigmoidBiasTopK tie induced specifically by e_score_correction_bias.
    const std::vector<float> w_sig = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> corr_tie = {0.1f, 0.3f, 0.3f, 0.3f};
    std::vector<int32_t> ids_sig(2, -1);
    std::vector<float> wt_sig(2, 0.0f);
    moe_router_cpu(
        x.data(), w_sig.data(), nullptr, corr_tie.data(),
        ids_sig.data(), wt_sig.data(),
        1, 1, 4, 2, MoeRoutingKind::SigmoidBiasTopK, /*norm_topk_prob=*/true, 1.0f);
    Q4_TEST_CHECK(ids_sig[0] == 1 && ids_sig[1] == 2);
    Q4_TEST_EXPECT_NEAR(wt_sig[0], 0.5, 1.0e-6);
    Q4_TEST_EXPECT_NEAR(wt_sig[1], 0.5, 1.0e-6);
}

void test_gpt_oss_120b_shape_and_randomized_cross_check() {
    // OpenAI gpt-oss-120b router shape: E = 128, top_k = 4, TopKThenSoftmax.
    // Use H = 2880 (exact gpt-oss-120b hidden size) with M = 3 tokens.
    constexpr int kM = 3;
    constexpr int kH = 2880;
    constexpr int kE = 128;
    constexpr int kTopK = 4;

    std::mt19937 rng(20261229u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> bias_dist(-0.5f, 0.5f);

    std::vector<float> x(static_cast<size_t>(kM) * kH);
    std::vector<float> w(static_cast<size_t>(kE) * kH);
    std::vector<float> bias(kE);
    std::vector<float> corr(kE);
    for (float& v : x) v = round_bf16_f32(dist(rng));
    for (float& v : w) v = round_bf16_f32(dist(rng));
    for (float& v : bias) v = round_bf16_f32(bias_dist(rng));
    for (float& v : corr) v = bias_dist(rng) * 0.1f;

    std::vector<int32_t> got_ids(static_cast<size_t>(kM) * kTopK, -1);
    std::vector<float> got_w(static_cast<size_t>(kM) * kTopK, 0.0f);
    std::vector<int32_t> ref_ids;
    std::vector<double> ref_w;

    moe_router_cpu(
        x.data(), w.data(), bias.data(), nullptr,
        got_ids.data(), got_w.data(),
        kM, kH, kE, kTopK, MoeRoutingKind::TopKThenSoftmax, /*norm_topk_prob=*/true, 1.0f);
    independent_router_ref(
        x, w, &bias, nullptr,
        kM, kH, kE, kTopK, MoeRoutingKind::TopKThenSoftmax, /*norm_topk_prob=*/true, 1.0f,
        ref_ids, ref_w);

    for (int t = 0; t < kM; ++t) {
        double sum_w = 0.0;
        for (int k = 0; k < kTopK; ++k) {
            const size_t idx = static_cast<size_t>(t) * kTopK + k;
            Q4_TEST_CHECK(got_ids[idx] == ref_ids[idx]);
            Q4_TEST_CHECK(got_ids[idx] >= 0 && got_ids[idx] < kE);
            Q4_TEST_EXPECT_NEAR(got_w[idx], ref_w[idx], 1.0e-6);
            // Selected probabilities must be non-increasing.
            if (k > 0) {
                Q4_TEST_CHECK(got_w[idx] <= got_w[idx - 1] + 1.0e-6f);
            }
            // All selected expert IDs for a token must be distinct.
            for (int prev = 0; prev < k; ++prev) {
                Q4_TEST_CHECK(got_ids[idx] != got_ids[static_cast<size_t>(t) * kTopK + prev]);
            }
            sum_w += static_cast<double>(got_w[idx]);
        }
        Q4_TEST_EXPECT_NEAR(sum_w, 1.0, 1.0e-6);
    }

    // Cross-check SoftmaxThenTopK and SigmoidBiasTopK on smaller hidden size for speed.
    constexpr int kSmallH = 64;
    std::vector<float> xs(static_cast<size_t>(kM) * kSmallH);
    std::vector<float> ws(static_cast<size_t>(kE) * kSmallH);
    for (float& v : xs) v = round_bf16_f32(dist(rng));
    for (float& v : ws) v = round_bf16_f32(dist(rng));

    for (MoeRoutingKind kind : {
             MoeRoutingKind::TopKThenSoftmax,
             MoeRoutingKind::SoftmaxThenTopK,
             MoeRoutingKind::SigmoidBiasTopK}) {
        for (bool norm : {false, true}) {
            const float scale = norm ? 2.5f : 0.75f;
            const std::vector<float>* c_ptr =
                (kind == MoeRoutingKind::SigmoidBiasTopK) ? &corr : nullptr;
            moe_router_cpu(
                xs.data(), ws.data(), bias.data(), c_ptr ? c_ptr->data() : nullptr,
                got_ids.data(), got_w.data(),
                kM, kSmallH, kE, kTopK, kind, norm, scale);
            independent_router_ref(
                xs, ws, &bias, c_ptr,
                kM, kSmallH, kE, kTopK, kind, norm, scale,
                ref_ids, ref_w);
            for (size_t i = 0; i < ref_ids.size(); ++i) {
                Q4_TEST_CHECK(got_ids[i] == ref_ids[i]);
                Q4_TEST_EXPECT_NEAR(got_w[i], ref_w[i], 1.0e-5);
            }
        }
    }
}

void test_boundary_shapes() {
    // E = 1, top_k = 1 across all 3 modes.
    const std::vector<float> x1 = {0.5f, -0.5f};
    const std::vector<float> w1 = {2.0f, 1.0f}; // dot = 0.5
    for (MoeRoutingKind kind : {
             MoeRoutingKind::TopKThenSoftmax,
             MoeRoutingKind::SoftmaxThenTopK,
             MoeRoutingKind::SigmoidBiasTopK}) {
        int32_t id = -1;
        float wt = 0.0f;
        moe_router_cpu(
            x1.data(), w1.data(), nullptr, nullptr,
            &id, &wt, 1, 2, 1, 1, kind, /*norm_topk_prob=*/true, 3.0f);
        Q4_TEST_CHECK(id == 0);
        Q4_TEST_EXPECT_NEAR(wt, 3.0, 1.0e-6);
    }

    // top_k == num_experts (E = 8, top_k = 8) across all 3 modes.
    const std::vector<float> x8 = {1.0f};
    const std::vector<float> w8 = {-3.0f, 1.5f, 0.0f, 4.0f, -1.0f, 2.5f, 1.5f, -0.5f};
    for (MoeRoutingKind kind : {
             MoeRoutingKind::TopKThenSoftmax,
             MoeRoutingKind::SoftmaxThenTopK,
             MoeRoutingKind::SigmoidBiasTopK}) {
        std::vector<int32_t> ids(8, -1);
        std::vector<float> wt(8, 0.0f);
        moe_router_cpu(
            x8.data(), w8.data(), nullptr, nullptr,
            ids.data(), wt.data(),
            1, 1, 8, 8, kind, /*norm_topk_prob=*/true, 1.0f);
        // Expected rank order: 3(4.0), 5(2.5), 1(1.5), 6(1.5), 2(0.0), 7(-0.5), 4(-1.0), 0(-3.0).
        const int32_t expected[8] = {3, 5, 1, 6, 2, 7, 4, 0};
        double sum_w = 0.0;
        for (int k = 0; k < 8; ++k) {
            Q4_TEST_CHECK(ids[static_cast<size_t>(k)] == expected[k]);
            sum_w += static_cast<double>(wt[static_cast<size_t>(k)]);
        }
        Q4_TEST_EXPECT_NEAR(sum_w, 1.0, 1.0e-6);
    }
}

} // namespace

int main(int argc, char** argv) {
    q4::test::TestRunner runner("engine_moe_routing_test", argc, argv);
    runner.add("workspace_layout_and_bytes", test_workspace_layout_and_bytes);
    runner.add("input_validation_and_empty_noop", test_input_validation_and_empty_noop);
    runner.add("topk_then_softmax_analytical", test_topk_then_softmax_analytical);
    runner.add("softmax_then_topk_analytical", test_softmax_then_topk_analytical);
    runner.add("sigmoid_bias_topk_analytical", test_sigmoid_bias_topk_analytical);
    runner.add("deterministic_tie_breaking_all_modes", test_deterministic_tie_breaking_all_modes);
    runner.add("gpt_oss_120b_shape_and_randomized_cross_check",
               test_gpt_oss_120b_shape_and_randomized_cross_check);
    runner.add("boundary_shapes", test_boundary_shapes);
    return runner.run_all();
}
