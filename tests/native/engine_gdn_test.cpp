#ifndef Q4_GDN_CPU_ONLY
#define Q4_GDN_CPU_ONLY
#endif
#include "engine/models/qwen4/gdn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace gdn = q4::engine;
namespace ref = q4::engine::gdn_ref;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        std::cerr << "[FAIL] size mismatch: " << a.size() << " vs " << b.size() << "\n";
        ++g_failures;
        return 1e30f;
    }
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::cerr << "[FAIL] non-finite value at index " << i << "\n";
            ++g_failures;
            return 1e30f;
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

std::vector<float> make_random_bf16(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = ref::bf16_round(dist(rng));
    return v;
}

// Check architecture constants and 30/10 GDN/QSA layer map.
void test_constants_and_layer_map() {
    int gdn_count = 0;
    for (int l = 0; l < 40; ++l) {
        const bool is_gdn = gdn::is_gdn_layer(l);
        check_true(is_gdn == ((l % 4) != 3), "layer % 4 != 3 map");
        if (is_gdn) ++gdn_count;
    }
    check_true(gdn_count == 30, "exactly 30 GDN layers");
    check_true(!gdn::is_gdn_layer(-1) && !gdn::is_gdn_layer(40), "out-of-range layers rejected");
    check_true(gdn::kGdnRecurrentStateBytes == 2u * 1024u * 1024u, "single-layer FP32 state is 2 MiB");
    check_true(gdn::kGdnAllLayersRecurrentStateBytes == 60u * 1024u * 1024u, "30-layer FP32 state is 60 MiB");
    check_true(gdn::kGdnConvStateBytes == 8192u * 3u * 2u, "BF16 conv state [8192,3] bytes");
    check_true(std::fabs(gdn::kGdnScale - (1.0f / std::sqrt(128.0f))) < 1e-7f, "scale == 128^-0.5");
    std::cout << "[PASS] test_constants_and_layer_map\n";
}

// Check BF16 IEEE round-to-nearest-even including ties and signed zero.
void test_bf16_rne() {
    check_true(ref::fp32_to_bf16_bits(0.0f) == 0x0000u, "+0 preserved");
    check_true(ref::fp32_to_bf16_bits(-0.0f) == 0x8000u, "-0 preserved");
    check_true(ref::bf16_round(1.0f) == 1.0f, "1.0 exact");
    // Halfway between 1.0 (0x3F80) and 1.0078125 (0x3F81) -> ties to even (0x3F80).
    check_true(ref::fp32_to_bf16_bits(1.00390625f) == 0x3F80u, "tie-to-even down");
    // Halfway between 1.0078125 (0x3F81) and 1.015625 (0x3F82) -> ties to even (0x3F82).
    check_true(ref::fp32_to_bf16_bits(1.01171875f) == 0x3F82u, "tie-to-even up");
    std::cout << "[PASS] test_bf16_rne\n";
}

// Check exp-gate g and beta sigmoid math across normal and extreme ranges.
void test_gate_g_beta_math() {
    // Normal values
    float g = 0.0f, beta = 0.0f;
    ref::compute_g_beta(0.0f, 0.0f, 0.0f, 0.0f, g, beta);
    check_true(std::fabs(beta - 0.5f) < 1e-6f, "sigmoid(0) == 0.5");
    check_true(std::fabs(g - std::exp(-std::log(2.0f))) < 1e-6f, "g(0,0,0) == 0.5");

    // Softplus threshold at x = 20 and above x = 20 (linear regime, no exp overflow)
    float g20 = 0.0f, g50 = 0.0f, b50 = 0.0f;
    ref::compute_g_beta(20.0f, 50.0f, -4.0f, 0.0f, g20, b50);
    const float expected_g20 = std::exp(-std::exp(-4.0f) * std::log1p(std::exp(20.0f)));
    check_true(std::fabs(g20 - expected_g20) < 1e-6f, "softplus at threshold 20");
    check_true(std::fabs(b50 - 1.0f) < 1e-6f, "sigmoid(50) == 1");

    ref::compute_g_beta(50.0f, -50.0f, -4.0f, 0.0f, g50, beta);
    const float expected_g50 = std::exp(-std::exp(-4.0f) * 50.0f);
    check_true(std::isfinite(g50) && std::fabs(g50 - expected_g50) < 1e-6f, "softplus linear > 20");
    check_true(std::isfinite(beta) && beta < 1e-10f, "sigmoid(-50) ~ 0");

    // Strong negative x
    float gneg = 0.0f;
    ref::compute_g_beta(-40.0f, 0.0f, 0.0f, 0.0f, gneg, beta);
    check_true(std::isfinite(gneg) && std::fabs(gneg - 1.0f) < 1e-6f, "g(-40) ~ 1");

    // Verify bounds for random grid
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> a_dist(-15.0f, 30.0f);
    std::uniform_real_distribution<float> b_dist(-12.0f, 12.0f);
    std::uniform_real_distribution<float> alog_dist(-6.0f, 2.0f);
    for (int i = 0; i < 1000; ++i) {
        ref::compute_g_beta(a_dist(rng), b_dist(rng), alog_dist(rng), 0.1f, g, beta);
        check_true(std::isfinite(g) && g >= 0.0f && g <= 1.0f, "g in [0,1]");
        check_true(std::isfinite(beta) && beta >= 0.0f && beta <= 1.0f, "beta in [0,1]");
    }
    std::cout << "[PASS] test_gate_g_beta_math\n";
}

// Check causal conv1d k=4 state shift for L=1,2,3,5, decode rounding, and Q/K L2-norm.
void test_conv1d_state_shift_and_norm() {
    std::mt19937 rng(123);
    const auto w = make_random_bf16(rng, gdn::kGdnConvDim * 4, 0.2f);
    const auto init_hist = make_random_bf16(rng, gdn::kGdnConvDim * 3, 0.3f);

    // 1. Decode shift step-by-step for 5 tokens.
    const auto xs = make_random_bf16(rng, 5 * gdn::kGdnConvDim, 0.3f);
    auto state = init_hist;
    std::vector<float> out(gdn::kGdnConvDim);

    for (int t = 0; t < 5; ++t) {
        ref::conv1d_step(
            xs.data() + std::size_t(t) * gdn::kGdnConvDim,
            state.data(), w.data(), out.data(), /*prefill=*/false);
        // Check exact shift invariant for every channel
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            const float exp0 = (t < 2) ? init_hist[c * 3 + t + 1] : xs[(t - 2) * gdn::kGdnConvDim + c];
            const float exp1 = (t < 1) ? init_hist[c * 3 + 2] : xs[(t - 1) * gdn::kGdnConvDim + c];
            const float exp2 = xs[t * gdn::kGdnConvDim + c];
            check_true(state[c * 3 + 0] == exp0 &&
                       state[c * 3 + 1] == exp1 &&
                       state[c * 3 + 2] == exp2, "conv state shift exact");
        }
        // Check exact BF16 output rounding
        if (t == 0) {
            for (int c = 0; c < 64; ++c) {
                float acc =
                    ref::bf16_round(init_hist[c * 3 + 0] * w[c * 4 + 0]) +
                    ref::bf16_round(init_hist[c * 3 + 1] * w[c * 4 + 1]) +
                    ref::bf16_round(init_hist[c * 3 + 2] * w[c * 4 + 2]) +
                    ref::bf16_round(xs[c] * w[c * 4 + 3]);
                const float exp_y = ref::bf16_round(ref::silu(acc));
                check_true(out[c] == exp_y, "decode conv1d exact BF16 product rounding");
            }
        }
    }

    // 2. Prefill with L=1, 2, 5 and verify Q/K L2-norm + final conv state matches decode shift.
    const auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
    const auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.3f);
    const auto ba = make_random_bf16(rng, 5 * gdn::kGdnBaDim, 0.5f);

    for (int L : {1, 2, 5}) {
        auto pre_state = init_hist;
        auto dec_state = init_hist;
        std::vector<float> q(L * gdn::kGdnQDim), k(L * gdn::kGdnKDim), v(L * gdn::kGdnVDim);
        std::vector<float> g(L * gdn::kGdnNumVHeads), beta(L * gdn::kGdnNumVHeads);

        ref::conv1d_prefill_seq(
            xs.data(), ba.data(), w.data(), a_log.data(), dt_bias.data(),
            pre_state.data(), L, /*has_initial_state=*/true,
            q.data(), k.data(), v.data(), g.data(), beta.data());

        for (int t = 0; t < L; ++t) {
            ref::conv1d_step(
                xs.data() + std::size_t(t) * gdn::kGdnConvDim,
                dec_state.data(), w.data(), out.data(), /*prefill=*/false);
        }
        check_true(max_abs_diff(pre_state, dec_state) == 0.0f, "prefill final conv state == decode state");

        // Verify Q and K heads are unit L2-norm (up to BF16 rounding).
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < gdn::kGdnNumQHeads; ++h) {
                float qsq = 0.0f, ksq = 0.0f;
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    const float qv = q[(t * gdn::kGdnNumQHeads + h) * gdn::kGdnHeadDim + d];
                    const float kv = k[(t * gdn::kGdnNumKHeads + h) * gdn::kGdnHeadDim + d];
                    qsq += qv * qv;
                    ksq += kv * kv;
                }
                check_true(std::fabs(std::sqrt(qsq) - 1.0f) < 5e-3f, "prefill Q L2-norm ~ 1");
                check_true(std::fabs(std::sqrt(ksq) - 1.0f) < 5e-3f, "prefill K L2-norm ~ 1");
            }
        }
    }

    // 3. Prefill with has_initial_state=false ignores stale state memory.
    std::vector<float> stale_state(gdn::kGdnConvStateElems, 99.0f);
    std::vector<float> zero_state(gdn::kGdnConvStateElems, 0.0f);
    std::vector<float> q1(gdn::kGdnQDim), k1(gdn::kGdnKDim), v1(gdn::kGdnVDim);
    std::vector<float> q2(gdn::kGdnQDim), k2(gdn::kGdnKDim), v2(gdn::kGdnVDim);
    std::vector<float> g1(gdn::kGdnNumVHeads), b1(gdn::kGdnNumVHeads);
    std::vector<float> g2(gdn::kGdnNumVHeads), b2(gdn::kGdnNumVHeads);
    ref::conv1d_prefill_seq(xs.data(), ba.data(), w.data(), a_log.data(), dt_bias.data(),
                            stale_state.data(), 1, false, q1.data(), k1.data(), v1.data(), g1.data(), b1.data());
    ref::conv1d_prefill_seq(xs.data(), ba.data(), w.data(), a_log.data(), dt_bias.data(),
                            zero_state.data(), 1, true, q2.data(), k2.data(), v2.data(), g2.data(), b2.data());
    check_true(max_abs_diff(q1, q2) == 0.0f && max_abs_diff(v1, v2) == 0.0f,
               "has_initial_state=false matches zero init");
    check_true(max_abs_diff(stale_state, zero_state) == 0.0f,
               "has_initial_state=false overwrites stale state");

    std::cout << "[PASS] test_conv1d_state_shift_and_norm\n";
}

// Check 64-row chunked WY prefill vs step-by-step recurrent decode equivalence.
// Tests lengths: 1, 17, 63, 64, 65, 130 (spanning multiple 64-row chunks).
// Also tests with non-zero initial FP32 recurrent state.
void test_recurrent_vs_chunked_prefill() {
    std::mt19937 rng(2026);
    const auto init_state = make_random_bf16(rng, gdn::kGdnRecurrentStateElems, 0.05f);

    for (int seq_len : {1, 17, 63, 64, 65, 130}) {
        // Generate L2-normalized Q/K and random V, plus realistic a_log/dt_bias/ba.
        std::vector<float> q(std::size_t(seq_len) * gdn::kGdnQDim);
        std::vector<float> k(std::size_t(seq_len) * gdn::kGdnKDim);
        auto v = make_random_bf16(rng, std::size_t(seq_len) * gdn::kGdnVDim, 0.3f);
        auto ba = make_random_bf16(rng, std::size_t(seq_len) * gdn::kGdnBaDim, 1.0f);
        auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
        auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.2f);
        // Bias a_log negative so decay is realistic (e.g. 0.5..0.99 per step)
        for (float& x : a_log) x = ref::bf16_round(x - 2.0f);

        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < gdn::kGdnNumQHeads; ++h) {
                float qsq = 0.0f, ksq = 0.0f;
                float* qp = q.data() + (std::size_t(t) * gdn::kGdnNumQHeads + h) * gdn::kGdnHeadDim;
                float* kp = k.data() + (std::size_t(t) * gdn::kGdnNumKHeads + h) * gdn::kGdnHeadDim;
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    qp[d] = nd(rng);
                    kp[d] = nd(rng);
                    qsq += qp[d] * qp[d];
                    ksq += kp[d] * kp[d];
                }
                const float qinv = 1.0f / std::sqrt(qsq + gdn::kGdnL2Eps);
                const float kinv = 1.0f / std::sqrt(ksq + gdn::kGdnL2Eps);
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    qp[d] = ref::bf16_round(qp[d] * qinv);
                    kp[d] = ref::bf16_round(kp[d] * kinv);
                }
            }
        }

        // Compute g and beta matching conv1d_prefill_kernel.
        std::vector<float> g(std::size_t(seq_len) * gdn::kGdnNumVHeads);
        std::vector<float> beta(std::size_t(seq_len) * gdn::kGdnNumVHeads);
        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < gdn::kGdnNumVHeads; ++h) {
                ref::compute_g_beta(
                    ba[std::size_t(t) * gdn::kGdnBaDim + gdn::kGdnNumVHeads + h],
                    ba[std::size_t(t) * gdn::kGdnBaDim + h],
                    a_log[h], dt_bias[h],
                    g[std::size_t(t) * gdn::kGdnNumVHeads + h],
                    beta[std::size_t(t) * gdn::kGdnNumVHeads + h]);
            }
        }

        // 1. Run 64-row chunked WY prefill.
        std::vector<float> chunk_state(gdn::kGdnRecurrentStateElems);
        std::vector<float> chunk_out(std::size_t(seq_len) * gdn::kGdnVDim);
        ref::chunked_prefill_seq(
            q.data(), k.data(), v.data(), g.data(), beta.data(),
            init_state.data(), seq_len,
            chunk_out.data(), chunk_state.data(), gdn::kGdnScale);

        // 2. Run step-by-step recurrent decode (with use_qk_l2norm=false since q/k
        //    are already L2-normalized to match prefill inputs).
        auto rec_state = init_state;
        std::vector<float> rec_out(std::size_t(seq_len) * gdn::kGdnVDim);
        std::vector<float> mixed(gdn::kGdnConvDim);
        for (int t = 0; t < seq_len; ++t) {
            std::copy_n(q.data() + std::size_t(t) * gdn::kGdnQDim, gdn::kGdnQDim, mixed.data());
            std::copy_n(k.data() + std::size_t(t) * gdn::kGdnKDim, gdn::kGdnKDim, mixed.data() + gdn::kGdnQDim);
            std::copy_n(v.data() + std::size_t(t) * gdn::kGdnVDim, gdn::kGdnVDim, mixed.data() + gdn::kGdnQDim + gdn::kGdnKDim);
            ref::recurrent_decode_step(
                mixed.data(), ba.data() + std::size_t(t) * gdn::kGdnBaDim,
                a_log.data(), dt_bias.data(),
                rec_state.data(),
                rec_out.data() + std::size_t(t) * gdn::kGdnVDim,
                gdn::kGdnScale, /*use_qk_l2norm=*/false);
        }

        const float state_err = max_abs_diff(chunk_state, rec_state);
        const float out_err = max_abs_diff(chunk_out, rec_out);
        std::cout << "  seq_len=" << std::setw(3) << seq_len
                  << " state_max_abs=" << std::scientific << std::setprecision(3) << state_err
                  << " core_max_abs=" << out_err << std::defaultfloat << "\n";
        check_true(state_err < 1e-4f, "chunked WY vs recurrent FP32 state max_abs < 1e-4");
        check_true(out_err < 1e-2f, "chunked WY vs recurrent BF16 core max_abs < 1e-2");
    }

    // Verify 16->32 head broadcast invariance: V heads 2*h and 2*h+1 share Q/K head h.
    {
        std::vector<float> zero_s(gdn::kGdnRecurrentStateElems, 0.0f);
        auto mixed = make_random_bf16(rng, gdn::kGdnConvDim, 0.3f);
        // Set V head 0 and V head 1 to identical values; same ba/a_log/dt_bias.
        for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
            mixed[gdn::kGdnQDim + gdn::kGdnKDim + gdn::kGdnHeadDim + d] =
                mixed[gdn::kGdnQDim + gdn::kGdnKDim + d];
        }
        std::vector<float> ba(gdn::kGdnBaDim, 0.25f);
        std::vector<float> a_log(gdn::kGdnNumVHeads, -2.0f);
        std::vector<float> dt_bias(gdn::kGdnNumVHeads, 0.1f);
        std::vector<float> out(gdn::kGdnVDim);
        ref::recurrent_decode_step(mixed.data(), ba.data(), a_log.data(), dt_bias.data(),
                                   zero_s.data(), out.data(), gdn::kGdnScale, true);
        for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
            check_true(out[d] == out[gdn::kGdnHeadDim + d], "16->32 head broadcast exact");
        }
    }

    // Verify parallel keys k_t = k with high beta stay numerically stable in WY inversion.
    {
        const int seq_len = 64;
        std::vector<float> q(std::size_t(seq_len) * gdn::kGdnQDim, 0.0f);
        std::vector<float> k(std::size_t(seq_len) * gdn::kGdnKDim, 0.0f);
        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < gdn::kGdnNumQHeads; ++h) {
                q[(std::size_t(t) * gdn::kGdnNumQHeads + h) * gdn::kGdnHeadDim] = 1.0f;
                k[(std::size_t(t) * gdn::kGdnNumKHeads + h) * gdn::kGdnHeadDim] = 1.0f;
            }
        }
        auto v = make_random_bf16(rng, std::size_t(seq_len) * gdn::kGdnVDim, 0.5f);
        std::vector<float> g(std::size_t(seq_len) * gdn::kGdnNumVHeads, 0.99f);
        std::vector<float> beta(std::size_t(seq_len) * gdn::kGdnNumVHeads, 0.99f);
        std::vector<float> chunk_s(gdn::kGdnRecurrentStateElems);
        std::vector<float> chunk_o(std::size_t(seq_len) * gdn::kGdnVDim);
        ref::chunked_prefill_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                 nullptr, seq_len, chunk_o.data(), chunk_s.data(), gdn::kGdnScale);
        // Compare against manual exact recurrence for head 0.
        std::vector<float> h_ref(gdn::kGdnHeadDim, 0.0f); // only k=0 is nonzero
        float max_e = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            for (int vv = 0; vv < gdn::kGdnHeadDim; ++vv) {
                h_ref[vv] *= 0.99f;
                const float err = v[std::size_t(t) * gdn::kGdnVDim + vv] - h_ref[vv];
                h_ref[vv] += 0.99f * err;
                const float o_ref = ref::bf16_round(h_ref[vv] * gdn::kGdnScale);
                max_e = std::max(max_e, std::fabs(chunk_o[std::size_t(t) * gdn::kGdnVDim + vv] - o_ref));
            }
        }
        check_true(max_e < 1e-2f, "parallel-key high-beta WY stability");
    }

    std::cout << "[PASS] test_recurrent_vs_chunked_prefill\n";
}

// Check chunked prefill continuation matches single-pass prefill.
void test_chunked_prefill_continuation() {
    std::mt19937 rng(777);
    const int L1 = 40, L2 = 55, total = L1 + L2;
    auto v = make_random_bf16(rng, std::size_t(total) * gdn::kGdnVDim, 0.3f);
    std::vector<float> q(std::size_t(total) * gdn::kGdnQDim);
    std::vector<float> k(std::size_t(total) * gdn::kGdnKDim);
    std::vector<float> g(std::size_t(total) * gdn::kGdnNumVHeads, 0.95f);
    std::vector<float> beta(std::size_t(total) * gdn::kGdnNumVHeads, 0.4f);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < total; ++t) {
        for (int h = 0; h < gdn::kGdnNumQHeads; ++h) {
            float qsq = 0.0f, ksq = 0.0f;
            float* qp = q.data() + (std::size_t(t) * gdn::kGdnNumQHeads + h) * gdn::kGdnHeadDim;
            float* kp = k.data() + (std::size_t(t) * gdn::kGdnNumKHeads + h) * gdn::kGdnHeadDim;
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                qp[d] = nd(rng); kp[d] = nd(rng);
                qsq += qp[d] * qp[d]; ksq += kp[d] * kp[d];
            }
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                qp[d] = ref::bf16_round(qp[d] / std::sqrt(qsq + gdn::kGdnL2Eps));
                kp[d] = ref::bf16_round(kp[d] / std::sqrt(ksq + gdn::kGdnL2Eps));
            }
        }
    }

    std::vector<float> full_s(gdn::kGdnRecurrentStateElems), full_o(std::size_t(total) * gdn::kGdnVDim);
    ref::chunked_prefill_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                             nullptr, total, full_o.data(), full_s.data());

    std::vector<float> s1(gdn::kGdnRecurrentStateElems), s2(gdn::kGdnRecurrentStateElems);
    std::vector<float> o1(std::size_t(L1) * gdn::kGdnVDim), o2(std::size_t(L2) * gdn::kGdnVDim);
    ref::chunked_prefill_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                             nullptr, L1, o1.data(), s1.data());
    ref::chunked_prefill_seq(
        q.data() + std::size_t(L1) * gdn::kGdnQDim,
        k.data() + std::size_t(L1) * gdn::kGdnKDim,
        v.data() + std::size_t(L1) * gdn::kGdnVDim,
        g.data() + std::size_t(L1) * gdn::kGdnNumVHeads,
        beta.data() + std::size_t(L1) * gdn::kGdnNumVHeads,
        s1.data(), L2, o2.data(), s2.data());

    check_true(max_abs_diff(full_s, s2) < 1e-4f, "split prefill continuation matches full prefill state");
    std::vector<float> combined = o1;
    combined.insert(combined.end(), o2.begin(), o2.end());
    check_true(max_abs_diff(full_o, combined) < 1e-2f, "split prefill continuation matches full prefill core");

    // Verify two-pass Context-Parallel (CP) WY decomposition matches single-pass
    // chunked prefill and recurrent decode across multiple 64-row chunks (95 tokens).
    std::vector<float> cp_s(gdn::kGdnRecurrentStateElems), cp_o(std::size_t(total) * gdn::kGdnVDim);
    ref::chunked_prefill_cp_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                nullptr, total, cp_o.data(), cp_s.data());
    const float cp_state_err = max_abs_diff(full_s, cp_s);
    const float cp_out_err = max_abs_diff(full_o, cp_o);
    std::cout << "  CP vs WY (seq_len=" << total << "): state_max_abs="
              << std::scientific << std::setprecision(3) << cp_state_err
              << " core_max_abs=" << cp_out_err << std::defaultfloat << "\n";
    check_true(cp_state_err < 1e-4f, "CP two-pass WY state matches single-pass WY < 1e-4");
    check_true(cp_out_err < 1e-2f, "CP two-pass WY core matches single-pass WY < 1e-2");
    std::cout << "[PASS] test_chunked_prefill_continuation\n";
}

// Check fused output RMSNorm + sigmoid gate (norm_before_gate=True, eps=1e-6,
// packed qkvz stride vs contiguous z stride).
void test_out_rmsnorm_gate() {
    std::mt19937 rng(999);
    const int N = 4;
    const auto core = make_random_bf16(rng, std::size_t(N) * gdn::kGdnVDim, 0.5f);
    const auto qkvz = make_random_bf16(rng, std::size_t(N) * gdn::kGdnQkvzDim, 0.5f);
    const auto norm_w = make_random_bf16(rng, gdn::kGdnHeadDim, 1.0f);

    // Extract contiguous z [N, 4096]
    std::vector<float> z_contig(std::size_t(N) * gdn::kGdnVDim);
    for (int t = 0; t < N; ++t) {
        std::copy_n(qkvz.data() + std::size_t(t) * gdn::kGdnQkvzDim + gdn::kGdnConvDim,
                    gdn::kGdnVDim, z_contig.data() + std::size_t(t) * gdn::kGdnVDim);
    }

    std::vector<float> out_contig(std::size_t(N) * gdn::kGdnVDim);
    std::vector<float> out_strided(std::size_t(N) * gdn::kGdnVDim);

    ref::out_rmsnorm_gate(core.data(), z_contig.data(), norm_w.data(), out_contig.data(), N,
                          gdn::kGdnVDim, gdn::kGdnNormEps);
    ref::out_rmsnorm_gate(core.data(), qkvz.data() + gdn::kGdnConvDim, norm_w.data(), out_strided.data(), N,
                          gdn::kGdnQkvzDim, gdn::kGdnNormEps);

    check_true(max_abs_diff(out_contig, out_strided) == 0.0f, "strided qkvz z slice exact match");

    // Verify norm_before_gate=True property: scaling core by positive c>0 leaves
    // normalized value invariant up to eps.
    std::vector<float> core_scaled(core.size());
    for (std::size_t i = 0; i < core.size(); ++i) core_scaled[i] = core[i] * 100.0f;
    std::vector<float> out_scaled(core.size());
    ref::out_rmsnorm_gate(core_scaled.data(), z_contig.data(), norm_w.data(), out_scaled.data(), N,
                          gdn::kGdnVDim, gdn::kGdnNormEps);
    const float scale_inv_err = max_abs_diff(out_contig, out_scaled);
    check_true(scale_inv_err < 2e-2f, "norm_before_gate scale invariance");

    // Verify zero core produces zero output regardless of z.
    std::vector<float> zero_core(std::size_t(N) * gdn::kGdnVDim, 0.0f);
    std::vector<float> out_zero(std::size_t(N) * gdn::kGdnVDim, 1.0f);
    ref::out_rmsnorm_gate(zero_core.data(), z_contig.data(), norm_w.data(), out_zero.data(), N,
                          gdn::kGdnVDim, gdn::kGdnNormEps);
    for (float x : out_zero) check_true(x == 0.0f, "zero core -> zero gated output");

    std::cout << "[PASS] test_out_rmsnorm_gate\n";
}

// Mirror of gdn_cp_chunk_local_kernel (Pass 1) for multi-sequence inputs.
void build_cp_local_intermediates(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* g_in,
    const float* beta_in,
    const std::vector<std::int32_t>& cu_seqlens,
    const std::vector<std::int32_t>& chunk_offsets,
    std::vector<float>& cp_g,
    std::vector<float>& cp_dh,
    std::vector<float>& cp_qeff,
    std::vector<float>& cp_olocal,
    float scale = gdn::kGdnScale) {
    constexpr int kC = gdn::kGdnChunkSize;
    constexpr int kD = gdn::kGdnHeadDim;
    const int num_seqs = static_cast<int>(cu_seqlens.size()) - 1;
    const int total_chunks = chunk_offsets.back();
    const int total_tokens = cu_seqlens.back();

    cp_g.assign(std::size_t(total_chunks) * gdn::kGdnNumVHeads * kD * kD, 0.0f);
    cp_dh.assign(std::size_t(total_chunks) * gdn::kGdnNumVHeads * kD * kD, 0.0f);
    cp_qeff.assign(std::size_t(total_tokens) * gdn::kGdnVDim, 0.0f);
    cp_olocal.assign(std::size_t(total_tokens) * gdn::kGdnVDim, 0.0f);

    std::array<float, kC> log_g{}, cp{}, gamma_end{}, beta{};
    std::vector<float> a_inv(kC * kC);
    std::vector<float> qk(kC * kC);
    std::vector<float> u_loc(kC * kD);
    std::vector<float> w_mat(kC * kD);

    for (int seq = 0; seq < num_seqs; ++seq) {
        const int seq_start = cu_seqlens[seq];
        const int seq_end = cu_seqlens[seq + 1];
        const int ch_begin = chunk_offsets[seq];
        const int ch_end = chunk_offsets[seq + 1];
        for (int ch = ch_begin; ch < ch_end; ++ch) {
            const int c_start = seq_start + (ch - ch_begin) * kC;
            const int c_len = std::min(kC, seq_end - c_start);
            if (c_len <= 0) continue;
            for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
                const int h_qk = h_v / gdn::kGdnGroupRatio;
                for (int t = 0; t < c_len; ++t) {
                    log_g[t] = std::log2(g_in[std::size_t(c_start + t) * gdn::kGdnNumVHeads + h_v] + gdn::kGdnLog2Eps);
                    beta[t] = beta_in[std::size_t(c_start + t) * gdn::kGdnNumVHeads + h_v];
                }
                for (int base = 0; base < c_len; base += 32) {
                    const int end = std::min(c_len, base + 32);
                    for (int t = base + 1; t < end; ++t) log_g[t] += log_g[t - 1];
                    if (base > 0) {
                        const float carry = log_g[base - 1];
                        for (int t = base; t < end; ++t) log_g[t] += carry;
                    }
                }
                for (int t = 0; t < c_len; ++t) {
                    cp[t] = std::exp2(log_g[t]);
                    gamma_end[t] = std::exp2(log_g[c_len - 1] - log_g[t]);
                }

                std::fill(a_inv.begin(), a_inv.end(), 0.0f);
                std::fill(qk.begin(), qk.end(), 0.0f);
                for (int i = 0; i < c_len; ++i) {
                    a_inv[i * kC + i] = 1.0f;
                    const float* ki = k_in + std::size_t(c_start + i) * gdn::kGdnKDim + h_qk * kD;
                    const float* qi = q_in + std::size_t(c_start + i) * gdn::kGdnQDim + h_qk * kD;
                    for (int j = 0; j <= i; ++j) {
                        const float* kj = k_in + std::size_t(c_start + j) * gdn::kGdnKDim + h_qk * kD;
                        const float gamma = std::exp2(log_g[i] - log_g[j]);
                        float qdot = 0.0f;
                        for (int d = 0; d < kD; ++d) qdot += qi[d] * kj[d];
                        qk[i * kC + j] = qdot * gamma;
                        if (j < i) {
                            float kdot = 0.0f;
                            for (int d = 0; d < kD; ++d) kdot += ki[d] * kj[d];
                            a_inv[i * kC + j] = beta[i] * gamma * kdot;
                        }
                    }
                }
                for (int i = 1; i < c_len; ++i) {
                    std::array<float, kC> row_vals{};
                    for (int j = 0; j < i; ++j) {
                        float val = -a_inv[i * kC + j];
                        for (int p = j + 1; p < i; ++p)
                            val -= a_inv[i * kC + p] * a_inv[p * kC + j];
                        row_vals[j] = val;
                    }
                    for (int j = 0; j < i; ++j) a_inv[i * kC + j] = row_vals[j];
                }

                for (int t = 0; t < c_len; ++t) {
                    for (int d = 0; d < kD; ++d) {
                        float acc_u = 0.0f, acc_w = 0.0f;
                        for (int s = 0; s <= t; ++s) {
                            const float a_ts = a_inv[t * kC + s];
                            const float vs = v_in[std::size_t(c_start + s) * gdn::kGdnVDim + h_v * kD + d];
                            const float ks = k_in[std::size_t(c_start + s) * gdn::kGdnKDim + h_qk * kD + d];
                            acc_u += a_ts * (beta[s] * vs);
                            acc_w += a_ts * (beta[s] * cp[s] * ks);
                        }
                        u_loc[t * kD + d] = acc_u;
                        w_mat[t * kD + d] = acc_w;
                    }
                }

                float* g_dst = cp_g.data() + (std::size_t(ch) * gdn::kGdnNumVHeads + h_v) * kD * kD;
                float* dh_dst = cp_dh.data() + (std::size_t(ch) * gdn::kGdnNumVHeads + h_v) * kD * kD;
                const float decay_end = cp[c_len - 1];
                for (int r = 0; r < kD; ++r) {
                    for (int c = 0; c < kD; ++c) {
                        float acc_g = (r == c) ? decay_end : 0.0f;
                        float acc_dh = 0.0f;
                        for (int s = 0; s < c_len; ++s) {
                            const float ks = k_in[std::size_t(c_start + s) * gdn::kGdnKDim + h_qk * kD + c];
                            const float ge = gamma_end[s];
                            acc_g -= (w_mat[s * kD + r] * ge) * ks;
                            acc_dh += (u_loc[s * kD + r] * ge) * ks;
                        }
                        g_dst[r * kD + c] = acc_g;
                        dh_dst[r * kD + c] = acc_dh;
                    }
                }

                for (int t = 0; t < c_len; ++t) {
                    const float* qt = q_in + std::size_t(c_start + t) * gdn::kGdnQDim + h_qk * kD;
                    float* oe = cp_olocal.data() + std::size_t(c_start + t) * gdn::kGdnVDim + h_v * kD;
                    float* qe = cp_qeff.data() + std::size_t(c_start + t) * gdn::kGdnVDim + h_v * kD;
                    for (int d = 0; d < kD; ++d) {
                        float acc_o = 0.0f, acc_qw = 0.0f;
                        for (int s = 0; s <= t; ++s) {
                            const float qk_ts = qk[t * kC + s];
                            acc_o += qk_ts * u_loc[s * kD + d];
                            acc_qw += qk_ts * w_mat[s * kD + d];
                        }
                        oe[d] = scale * acc_o;
                        qe[d] = scale * (cp[t] * qt[d] - acc_qw);
                    }
                }
            }
        }
    }
}

// Exact CPU mirror of the 32-row V-tiled gdn_cp_chunk_fixup_kernel:
// grid = (32, 4, num_seqs), smem_H[32][128] resident across all chunks,
// Step 1: token-tiled kTT=32 output fixup with 2x4 blocking + split-K=2,
// Step 2: double-buffered k-tiled kKT=16 strict FP32 state update with
// 4x4 register blocking (8 row-groups x 32 lanes, 16 FP32 accs/thread).
void cp_fixup_vtiled_cpu(
    const float* cp_g,
    const float* cp_dh,
    const float* cp_qeff,
    const float* cp_olocal,
    const float* initial_state,
    float* final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    float* out_core_bf16,
    float* out_core_fp32,
    std::int64_t slot_stride) {
    constexpr int kC = gdn::kGdnChunkSize;
    constexpr int kD = gdn::kGdnHeadDim;
    constexpr int kVT = 32;
    constexpr int kTT = 32;
    constexpr int kKT = 16;

    for (int seq = 0; seq < num_seqs; ++seq) {
        const std::int32_t slot = (cache_indices != nullptr) ? cache_indices[seq] : -1;
        if (slot < 0) continue;
        const std::int32_t seq_start = cu_seqlens[seq];
        const std::int32_t seq_end = cu_seqlens[seq + 1];
        if (seq_end <= seq_start) continue;
        const int ch_begin = chunk_offsets[seq];
        const int ch_end = chunk_offsets[seq + 1];
        if (ch_end <= ch_begin) continue;
        const bool has_init = ((has_initial_state == nullptr) || has_initial_state[seq]) &&
                              (initial_state != nullptr);

        for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
            for (int v_tile = 0; v_tile < kD / kVT; ++v_tile) {
                const int v_base = v_tile * kVT;
                const std::int64_t state_offset =
                    static_cast<std::int64_t>(slot) * slot_stride +
                    static_cast<std::int64_t>(h_v) * kD * kD +
                    static_cast<std::int64_t>(v_base) * kD;

                float smem_H[kVT][kD]{};
                if (has_init) {
                    std::copy_n(initial_state + state_offset, kVT * kD, &smem_H[0][0]);
                }

                for (int ch = ch_begin; ch < ch_end; ++ch) {
                    const int local_ch = ch - ch_begin;
                    const std::int32_t tok_base = seq_start + local_ch * kC;
                    const int c_len = std::min(kC, seq_end - tok_base);
                    if (c_len <= 0) continue;

                    // Step 1: token-tiled (kTT = 32) output fixup with 2x4 blocking + split-K=2
                    for (int t0 = 0; t0 < c_len; t0 += kTT) {
                        const int t_len = std::min(kTT, c_len - t0);
                        float smem_Q[kTT][kD]{};
                        for (int tl = 0; tl < t_len; ++tl) {
                            const std::int64_t q_row =
                                static_cast<std::int64_t>(tok_base + t0 + tl) * gdn::kGdnVDim + h_v * kD;
                            std::copy_n(cp_qeff + q_row, kD, smem_Q[tl]);
                        }
                        for (int t_grp = 0; t_grp < 16; ++t_grp) {
                            for (int v_grp = 0; v_grp < 8; ++v_grp) {
                                float acc_k[2][2][4]{};
                                for (int k_half = 0; k_half < 2; ++k_half) {
                                    const int k_begin = k_half * 64;
                                    for (int k = k_begin; k < k_begin + 64; ++k) {
                                        for (int ti = 0; ti < 2; ++ti) {
                                            const float qv = smem_Q[t_grp * 2 + ti][k];
                                            for (int vi = 0; vi < 4; ++vi) {
                                                const float hv = smem_H[v_grp + vi * 8][k];
                                                acc_k[k_half][ti][vi] =
                                                    std::fma(qv, hv, acc_k[k_half][ti][vi]);
                                            }
                                        }
                                    }
                                }
                                for (int ti = 0; ti < 2; ++ti) {
                                    const int t_local = t_grp * 2 + ti;
                                    if (t_local >= t_len) continue;
                                    for (int vi = 0; vi < 4; ++vi) {
                                        const int v_local = v_grp + vi * 8;
                                        const float dot = acc_k[0][ti][vi] + acc_k[1][ti][vi];
                                        const std::int64_t out_idx =
                                            static_cast<std::int64_t>(tok_base + t0 + t_local) * gdn::kGdnVDim +
                                            h_v * kD + v_base + v_local;
                                        const float val = cp_olocal[out_idx] + dot;
                                        if (out_core_fp32 != nullptr) out_core_fp32[out_idx] = val;
                                        out_core_bf16[out_idx] = ref::bf16_round(val);
                                    }
                                }
                            }
                        }
                    }

                    // Step 2: k-tiled (kKT = 16) double-buffered strict FP32 state update (4x4 blocking)
                    const std::size_t ch_head = static_cast<std::size_t>(ch) * gdn::kGdnNumVHeads + h_v;
                    const float* g_mat = cp_g + ch_head * (kD * kD);
                    const float* dh_mat = cp_dh + ch_head * (kD * kD) + static_cast<std::int64_t>(v_base) * kD;

                    float acc_buf[kVT][kD];
                    for (int v = 0; v < kVT; ++v) {
                        std::copy_n(dh_mat + v * kD, kD, acc_buf[v]);
                    }
                    float smem_G[2][kKT][kD]{};
                    for (int kt = 0; kt < kD / kKT; ++kt) {
                        const int cur = kt & 1;
                        const int k0 = kt * kKT;
                        std::copy_n(g_mat + static_cast<std::int64_t>(k0) * kD, kKT * kD, &smem_G[cur][0][0]);
                        for (int row_grp = 0; row_grp < 8; ++row_grp) {
                            const int vg = row_grp * 4;
                            for (int lane = 0; lane < 32; ++lane) {
                                float acc[4][4];
                                for (int rr = 0; rr < 4; ++rr) {
                                    for (int cc = 0; cc < 4; ++cc) {
                                        acc[rr][cc] = acc_buf[vg + rr][lane * 4 + cc];
                                    }
                                }
                                for (int k = 0; k < kKT; ++k) {
                                    for (int rr = 0; rr < 4; ++rr) {
                                        const float hk = smem_H[vg + rr][k0 + k];
                                        for (int cc = 0; cc < 4; ++cc) {
                                            acc[rr][cc] =
                                                std::fma(hk, smem_G[cur][k][lane * 4 + cc], acc[rr][cc]);
                                        }
                                    }
                                }
                                for (int rr = 0; rr < 4; ++rr) {
                                    for (int cc = 0; cc < 4; ++cc) {
                                        acc_buf[vg + rr][lane * 4 + cc] = acc[rr][cc];
                                    }
                                }
                            }
                        }
                    }
                    std::copy_n(&acc_buf[0][0], kVT * kD, &smem_H[0][0]);
                }

                std::copy_n(&smem_H[0][0], kVT * kD, final_state + state_offset);
            }
        }
    }
}

void test_cp_fixup_vtiled() {
    std::mt19937 rng(31415);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const auto gen_inputs = [&](int seq_len,
                                std::vector<float>& q,
                                std::vector<float>& k,
                                std::vector<float>& v,
                                std::vector<float>& ba,
                                std::vector<float>& a_log,
                                std::vector<float>& dt_bias,
                                std::vector<float>& g,
                                std::vector<float>& beta) {
        q.resize(std::size_t(seq_len) * gdn::kGdnQDim);
        k.resize(std::size_t(seq_len) * gdn::kGdnKDim);
        v = make_random_bf16(rng, std::size_t(seq_len) * gdn::kGdnVDim, 0.3f);
        ba = make_random_bf16(rng, std::size_t(seq_len) * gdn::kGdnBaDim, 0.8f);
        a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
        dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.2f);
        for (float& x : a_log) x = ref::bf16_round(x - 2.0f);

        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < gdn::kGdnNumQHeads; ++h) {
                float qsq = 0.0f, ksq = 0.0f;
                float* qp = q.data() + (std::size_t(t) * gdn::kGdnNumQHeads + h) * gdn::kGdnHeadDim;
                float* kp = k.data() + (std::size_t(t) * gdn::kGdnNumKHeads + h) * gdn::kGdnHeadDim;
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    qp[d] = nd(rng);
                    kp[d] = nd(rng);
                    qsq += qp[d] * qp[d];
                    ksq += kp[d] * kp[d];
                }
                const float qinv = 1.0f / std::sqrt(qsq + gdn::kGdnL2Eps);
                const float kinv = 1.0f / std::sqrt(ksq + gdn::kGdnL2Eps);
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    qp[d] = ref::bf16_round(qp[d] * qinv);
                    kp[d] = ref::bf16_round(kp[d] * kinv);
                }
            }
        }
        g.resize(std::size_t(seq_len) * gdn::kGdnNumVHeads);
        beta.resize(std::size_t(seq_len) * gdn::kGdnNumVHeads);
        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < gdn::kGdnNumVHeads; ++h) {
                ref::compute_g_beta(
                    ba[std::size_t(t) * gdn::kGdnBaDim + gdn::kGdnNumVHeads + h],
                    ba[std::size_t(t) * gdn::kGdnBaDim + h],
                    a_log[h], dt_bias[h],
                    g[std::size_t(t) * gdn::kGdnNumVHeads + h],
                    beta[std::size_t(t) * gdn::kGdnNumVHeads + h]);
            }
        }
    };

    // 1. Multi-chunk L=200 (64+64+64+8) with partial last chunk:
    //    test has_initial_state={true, false} and initial_state==final_state aliasing.
    {
        const int L = 200;
        std::vector<float> q, k, v, ba, a_log, dt_bias, g, beta;
        gen_inputs(L, q, k, v, ba, a_log, dt_bias, g, beta);
        const auto init_state = make_random_bf16(rng, gdn::kGdnRecurrentStateElems, 0.05f);

        std::vector<std::int32_t> cu_seqlens = {0, L};
        std::vector<std::int32_t> chunk_offsets = {0, (L + gdn::kGdnChunkSize - 1) / gdn::kGdnChunkSize};
        std::vector<float> cp_g, cp_dh, cp_qeff, cp_olocal;
        build_cp_local_intermediates(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                     cu_seqlens, chunk_offsets, cp_g, cp_dh, cp_qeff, cp_olocal);

        for (bool has_init : {true, false}) {
            const float* ref_init = has_init ? init_state.data() : nullptr;

            // Reference 1: gdn_ref::chunked_prefill_seq (WY)
            std::vector<float> wy_s(gdn::kGdnRecurrentStateElems);
            std::vector<float> wy_o(std::size_t(L) * gdn::kGdnVDim);
            ref::chunked_prefill_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                     ref_init, L, wy_o.data(), wy_s.data(), gdn::kGdnScale);

            // Reference 2: gdn_ref::chunked_prefill_cp_seq
            std::vector<float> cp_s(gdn::kGdnRecurrentStateElems);
            std::vector<float> cp_o(std::size_t(L) * gdn::kGdnVDim);
            ref::chunked_prefill_cp_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                        ref_init, L, cp_o.data(), cp_s.data(), gdn::kGdnScale);

            // Reference 3: gdn_ref::recurrent_decode_step
            std::vector<float> rec_s = has_init ? init_state
                                                : std::vector<float>(gdn::kGdnRecurrentStateElems, 0.0f);
            std::vector<float> rec_o(std::size_t(L) * gdn::kGdnVDim);
            std::vector<float> mixed(gdn::kGdnConvDim);
            for (int t = 0; t < L; ++t) {
                std::copy_n(q.data() + std::size_t(t) * gdn::kGdnQDim, gdn::kGdnQDim, mixed.data());
                std::copy_n(k.data() + std::size_t(t) * gdn::kGdnKDim, gdn::kGdnKDim, mixed.data() + gdn::kGdnQDim);
                std::copy_n(v.data() + std::size_t(t) * gdn::kGdnVDim, gdn::kGdnVDim, mixed.data() + gdn::kGdnQDim + gdn::kGdnKDim);
                ref::recurrent_decode_step(mixed.data(), ba.data() + std::size_t(t) * gdn::kGdnBaDim,
                                           a_log.data(), dt_bias.data(), rec_s.data(),
                                           rec_o.data() + std::size_t(t) * gdn::kGdnVDim,
                                           gdn::kGdnScale, /*use_qk_l2norm=*/false);
            }

            // V-tiled CP fixup (separate buffers; stale 99.0f when !has_init)
            const std::vector<float> stale_init =
                has_init ? init_state : std::vector<float>(gdn::kGdnRecurrentStateElems, 99.0f);
            std::vector<float> vt_s(gdn::kGdnRecurrentStateElems, -77.0f);
            std::vector<float> vt_o(std::size_t(L) * gdn::kGdnVDim, 0.0f);
            const std::int32_t cache_idx = 0;
            const bool has_init_flag = has_init;
            cp_fixup_vtiled_cpu(cp_g.data(), cp_dh.data(), cp_qeff.data(), cp_olocal.data(),
                                stale_init.data(), vt_s.data(),
                                cu_seqlens.data(), chunk_offsets.data(), &cache_idx, &has_init_flag,
                                1, vt_o.data(), nullptr,
                                static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));

            // V-tiled CP fixup with initial_state == final_state aliasing
            std::vector<float> alias_s = stale_init;
            std::vector<float> alias_o(std::size_t(L) * gdn::kGdnVDim, 0.0f);
            cp_fixup_vtiled_cpu(cp_g.data(), cp_dh.data(), cp_qeff.data(), cp_olocal.data(),
                                alias_s.data(), alias_s.data(),
                                cu_seqlens.data(), chunk_offsets.data(), &cache_idx, &has_init_flag,
                                1, alias_o.data(), nullptr,
                                static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));

            const float err_cp_s = max_abs_diff(vt_s, cp_s);
            const float err_wy_s = max_abs_diff(vt_s, wy_s);
            const float err_rec_s = max_abs_diff(vt_s, rec_s);
            const float err_alias_s = max_abs_diff(vt_s, alias_s);
            const float err_alias_o = max_abs_diff(vt_o, alias_o);
            const float err_wy_o = max_abs_diff(vt_o, wy_o);
            const float err_rec_o = max_abs_diff(vt_o, rec_o);

            std::cout << "  L=200 has_init=" << (has_init ? 1 : 0)
                      << " s_vs_cp=" << std::scientific << std::setprecision(3) << err_cp_s
                      << " s_vs_wy=" << err_wy_s
                      << " s_vs_rec=" << err_rec_s
                      << " alias_s=" << err_alias_s
                      << " wy_o=" << err_wy_o
                      << " rec_o=" << err_rec_o << std::defaultfloat << "\n";

            check_true(err_cp_s < 1e-5f, "V-tiled CP fixup state vs chunked_prefill_cp_seq < 1e-5");
            check_true(err_wy_s < 1e-5f, "V-tiled CP fixup state vs chunked_prefill_seq < 1e-5");
            check_true(err_rec_s < 1e-5f, "V-tiled CP fixup state vs recurrent_decode_step < 1e-5");
            check_true(err_alias_s == 0.0f && err_alias_o == 0.0f,
                       "V-tiled CP fixup initial_state==final_state alias exact match");
            check_true(err_wy_o < 1e-2f && err_rec_o < 1e-2f,
                       "V-tiled CP fixup BF16 out_core matches WY and recurrent");
        }
    }

    // 2. Multi-seq edge cases: empty seq (L=0), skipped slot (-1), L=1, L=17, L=64.
    {
        const std::vector<int> lens = {0, 17, 1, 64};
        const std::vector<std::int32_t> slots = {0, -1, 1, 0};
        const std::vector<bool> has_inits = {true, true, false, true};
        std::vector<std::int32_t> cu_seqlens = {0};
        std::vector<std::int32_t> chunk_offsets = {0};
        for (int len : lens) {
            cu_seqlens.push_back(cu_seqlens.back() + len);
            chunk_offsets.push_back(chunk_offsets.back() + (len + gdn::kGdnChunkSize - 1) / gdn::kGdnChunkSize);
        }
        const int total_tokens = cu_seqlens.back();
        std::vector<float> q, k, v, ba, a_log, dt_bias, g, beta;
        gen_inputs(total_tokens, q, k, v, ba, a_log, dt_bias, g, beta);

        std::vector<float> cp_g, cp_dh, cp_qeff, cp_olocal;
        build_cp_local_intermediates(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                     cu_seqlens, chunk_offsets, cp_g, cp_dh, cp_qeff, cp_olocal);

        const std::int64_t slot_stride = static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems);
        std::vector<float> state_buf(2 * gdn::kGdnRecurrentStateElems, 123.0f);
        auto init_slot0 = make_random_bf16(rng, gdn::kGdnRecurrentStateElems, 0.04f);
        std::copy_n(init_slot0.data(), gdn::kGdnRecurrentStateElems, state_buf.data());
        std::vector<float> out_buf(std::size_t(total_tokens) * gdn::kGdnVDim, -99.0f);

        // bool vector has packed bits; use plain bool array for pointer stability.
        const bool has_init_arr[4] = {has_inits[0], has_inits[1], has_inits[2], has_inits[3]};
        cp_fixup_vtiled_cpu(cp_g.data(), cp_dh.data(), cp_qeff.data(), cp_olocal.data(),
                            state_buf.data(), state_buf.data(),
                            cu_seqlens.data(), chunk_offsets.data(), slots.data(), has_init_arr,
                            4, out_buf.data(), nullptr, slot_stride);

        // Skipped seq (idx 1, slot=-1, tokens [0, 17)) must remain untouched (-99.0f).
        for (int i = 0; i < 17 * gdn::kGdnVDim; ++i) {
            check_true(out_buf[i] == -99.0f, "slot < 0 leaves out_core untouched");
        }

        // Seq 2 (L=1, slot=1, has_init=false) must match zero-init WY < 1e-5.
        std::vector<float> ref_s2(gdn::kGdnRecurrentStateElems), ref_o2(gdn::kGdnVDim);
        ref::chunked_prefill_seq(
            q.data() + std::size_t(17) * gdn::kGdnQDim,
            k.data() + std::size_t(17) * gdn::kGdnKDim,
            v.data() + std::size_t(17) * gdn::kGdnVDim,
            g.data() + std::size_t(17) * gdn::kGdnNumVHeads,
            beta.data() + std::size_t(17) * gdn::kGdnNumVHeads,
            nullptr, 1, ref_o2.data(), ref_s2.data(), gdn::kGdnScale);
        std::vector<float> got_s2(state_buf.begin() + slot_stride, state_buf.end());
        check_true(max_abs_diff(got_s2, ref_s2) < 1e-5f, "L=1 has_init=false aliased state < 1e-5");

        // Seq 3 (L=64, slot=0, has_init=true) must match WY with init_slot0 < 1e-5.
        std::vector<float> ref_s3(gdn::kGdnRecurrentStateElems), ref_o3(std::size_t(64) * gdn::kGdnVDim);
        ref::chunked_prefill_seq(
            q.data() + std::size_t(18) * gdn::kGdnQDim,
            k.data() + std::size_t(18) * gdn::kGdnKDim,
            v.data() + std::size_t(18) * gdn::kGdnVDim,
            g.data() + std::size_t(18) * gdn::kGdnNumVHeads,
            beta.data() + std::size_t(18) * gdn::kGdnNumVHeads,
            init_slot0.data(), 64, ref_o3.data(), ref_s3.data(), gdn::kGdnScale);
        std::vector<float> got_s3(state_buf.begin(), state_buf.begin() + slot_stride);
        check_true(max_abs_diff(got_s3, ref_s3) < 1e-5f, "L=64 has_init=true aliased state < 1e-5");
    }

    std::cout << "[PASS] test_cp_fixup_vtiled\n";
}

// Exact CPU mirror of multi-stripe gdn_conv1d_prefill_kernel +
// gdn_conv1d_prefill_writeback_state_kernel (grid=(65, 32, num_seqs)).
void conv1d_prefill_multistripe_cpu(
    const float* qkv,
    const float* ba,
    const float* conv_weight,
    const float* a_log,
    const float* dt_bias,
    float* conv_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    float* out_q,
    float* out_k,
    float* out_v,
    float* out_g,
    float* out_beta,
    std::int64_t qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride) {
    constexpr int kGridY = 32;
    constexpr std::int32_t kStripeTokens = 64;
    constexpr std::int32_t kWarpSubStripe = 16;
    constexpr std::int32_t kStrideTok = kGridY * kStripeTokens;

    auto load_tap = [&](std::int32_t p, std::int32_t start, std::int32_t slot,
                        bool has_init, std::int64_t state_base, int c) -> float {
        if (p >= start) {
            return qkv[static_cast<std::int64_t>(p) * qkv_stride + c];
        }
        if (slot >= 0 && has_init) {
            const std::int64_t tap = static_cast<std::int64_t>(p - (start - gdn::kGdnConvHist));
            return conv_state[state_base + tap * tap_stride];
        }
        return 0.0f;
    };

    // Pass 1: gdn_conv1d_prefill_kernel (read-only on conv_state)
    for (int seq = 0; seq < num_seqs; ++seq) {
        const std::int32_t start = cu_seqlens[seq];
        const std::int32_t end = cu_seqlens[seq + 1];
        if (end <= start) continue;

        const std::int32_t slot =
            (cache_indices != nullptr && conv_state != nullptr) ? cache_indices[seq] : -1;
        const bool has_init = (has_initial_state == nullptr) || has_initial_state[seq];

        for (int stripe_idx = 0; stripe_idx < kGridY; ++stripe_idx) {
            // head_blk == 64: g/beta
            for (int h = 0; h < gdn::kGdnNumVHeads; ++h) {
                for (std::int32_t tok_base = start + stripe_idx * kStripeTokens;
                     tok_base < end;
                     tok_base += kStrideTok) {
                    const std::int32_t tok_end = std::min(tok_base + kStripeTokens, end);
                    for (std::int32_t tok = tok_base; tok < tok_end; ++tok) {
                        const std::int64_t ba_base = static_cast<std::int64_t>(tok) * ba_stride;
                        const float b_f = ba[ba_base + h];
                        const float a_f = ba[ba_base + gdn::kGdnNumVHeads + h];
                        ref::compute_g_beta(
                            a_f, b_f, a_log[h], dt_bias[h],
                            out_g[static_cast<std::int64_t>(tok) * gdn::kGdnNumVHeads + h],
                            out_beta[static_cast<std::int64_t>(tok) * gdn::kGdnNumVHeads + h]);
                    }
                }
            }

            // head_blk in [0, 31]: Q/K with 4 warps x 32 lanes (4 dims/lane), 16-token sub-stripe
            for (int head_blk = 0; head_blk < gdn::kGdnNumQHeads + gdn::kGdnNumKHeads; ++head_blk) {
                const bool is_q = head_blk < gdn::kGdnNumQHeads;
                const int hk = head_blk - gdn::kGdnNumQHeads;
                for (std::int32_t tok_base = start + stripe_idx * kStripeTokens;
                     tok_base < end;
                     tok_base += kStrideTok) {
                    for (int warp_id = 0; warp_id < 4; ++warp_id) {
                        const std::int32_t w_start = tok_base + warp_id * kWarpSubStripe;
                        if (w_start >= end) continue;
                        const std::int32_t w_end = std::min(w_start + kWarpSubStripe, end);

                        float h0[gdn::kGdnHeadDim], h1[gdn::kGdnHeadDim], h2[gdn::kGdnHeadDim];
                        for (int lane = 0; lane < 32; ++lane) {
                            const int d_base = lane * 4;
                            for (int i = 0; i < 4; ++i) {
                                const int d = d_base + i;
                                const int c = head_blk * gdn::kGdnHeadDim + d;
                                const std::int64_t sb = (slot >= 0)
                                    ? (static_cast<std::int64_t>(slot) * slot_stride +
                                       static_cast<std::int64_t>(c) * ch_stride)
                                    : 0;
                                h0[d] = load_tap(w_start - 3, start, slot, has_init, sb, c);
                                h1[d] = load_tap(w_start - 2, start, slot, has_init, sb, c);
                                h2[d] = load_tap(w_start - 1, start, slot, has_init, sb, c);
                            }
                        }

                        for (std::int32_t tok = w_start; tok < w_end; ++tok) {
                            float val[gdn::kGdnHeadDim];
                            float total_sq = 0.0f;
                            for (int lane = 0; lane < 32; ++lane) {
                                const int d_base = lane * 4;
                                float lane_sq = 0.0f;
                                for (int i = 0; i < 4; ++i) {
                                    const int d = d_base + i;
                                    const int c = head_blk * gdn::kGdnHeadDim + d;
                                    const float x = qkv[static_cast<std::int64_t>(tok) * qkv_stride + c];
                                    const float acc =
                                        h0[d] * conv_weight[c * 4 + 0] +
                                        h1[d] * conv_weight[c * 4 + 1] +
                                        h2[d] * conv_weight[c * 4 + 2] +
                                        x * conv_weight[c * 4 + 3];
                                    val[d] = ref::silu(acc);
                                    lane_sq += val[d] * val[d];
                                    h0[d] = h1[d];
                                    h1[d] = h2[d];
                                    h2[d] = x;
                                }
                                total_sq += lane_sq;
                            }
                            const float inv = 1.0f / std::sqrt(total_sq + gdn::kGdnL2Eps);
                            if (is_q) {
                                float* dst = out_q + static_cast<std::int64_t>(tok) * gdn::kGdnQDim +
                                             head_blk * gdn::kGdnHeadDim;
                                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                                    dst[d] = ref::bf16_round(val[d] * inv);
                                }
                            } else {
                                float* dst = out_k + static_cast<std::int64_t>(tok) * gdn::kGdnKDim +
                                             hk * gdn::kGdnHeadDim;
                                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                                    dst[d] = ref::bf16_round(val[d] * inv);
                                }
                            }
                        }
                    }
                }
            }

            // head_blk in [32, 63]: V (128 threads x 1 channel)
            for (int head_blk = gdn::kGdnNumQHeads + gdn::kGdnNumKHeads; head_blk < 64; ++head_blk) {
                const int hv = head_blk - (gdn::kGdnNumQHeads + gdn::kGdnNumKHeads);
                for (std::int32_t tok_base = start + stripe_idx * kStripeTokens;
                     tok_base < end;
                     tok_base += kStrideTok) {
                    const std::int32_t tok_end = std::min(tok_base + kStripeTokens, end);
                    for (int tid = 0; tid < gdn::kGdnHeadDim; ++tid) {
                        const int c = head_blk * gdn::kGdnHeadDim + tid;
                        const std::int64_t sb = (slot >= 0)
                            ? (static_cast<std::int64_t>(slot) * slot_stride +
                               static_cast<std::int64_t>(c) * ch_stride)
                            : 0;
                        float h0 = load_tap(tok_base - 3, start, slot, has_init, sb, c);
                        float h1 = load_tap(tok_base - 2, start, slot, has_init, sb, c);
                        float h2 = load_tap(tok_base - 1, start, slot, has_init, sb, c);
                        for (std::int32_t tok = tok_base; tok < tok_end; ++tok) {
                            const float x = qkv[static_cast<std::int64_t>(tok) * qkv_stride + c];
                            const float acc =
                                h0 * conv_weight[c * 4 + 0] +
                                h1 * conv_weight[c * 4 + 1] +
                                h2 * conv_weight[c * 4 + 2] +
                                x * conv_weight[c * 4 + 3];
                            out_v[static_cast<std::int64_t>(tok) * gdn::kGdnVDim +
                                  hv * gdn::kGdnHeadDim + tid] = ref::bf16_round(ref::silu(acc));
                            h0 = h1;
                            h1 = h2;
                            h2 = x;
                        }
                    }
                }
            }
        }
    }

    // Pass 2: gdn_conv1d_prefill_writeback_state_kernel
    if (conv_state == nullptr || cache_indices == nullptr) return;
    for (int seq = 0; seq < num_seqs; ++seq) {
        const std::int32_t slot = cache_indices[seq];
        if (slot < 0) continue;
        const std::int32_t start = cu_seqlens[seq];
        const std::int32_t end = cu_seqlens[seq + 1];
        if (end <= start) continue;
        const bool has_init = (has_initial_state == nullptr) || has_initial_state[seq];
        const std::int32_t p0 = end - 3;
        const std::int32_t p1 = end - 2;
        const std::int32_t p2 = end - 1;
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            const std::int64_t sb =
                static_cast<std::int64_t>(slot) * slot_stride +
                static_cast<std::int64_t>(c) * ch_stride;
            float t0 = 0.0f;
            if (p0 >= start) {
                t0 = qkv[static_cast<std::int64_t>(p0) * qkv_stride + c];
            } else if (has_init) {
                t0 = conv_state[sb + static_cast<std::int64_t>(p0 - (start - gdn::kGdnConvHist)) * tap_stride];
            }
            float t1 = 0.0f;
            if (p1 >= start) {
                t1 = qkv[static_cast<std::int64_t>(p1) * qkv_stride + c];
            } else if (has_init) {
                t1 = conv_state[sb + static_cast<std::int64_t>(p1 - (start - gdn::kGdnConvHist)) * tap_stride];
            }
            const float t2 = qkv[static_cast<std::int64_t>(p2) * qkv_stride + c];
            conv_state[sb + 0 * tap_stride] = t0;
            conv_state[sb + 1 * tap_stride] = t1;
            conv_state[sb + 2 * tap_stride] = t2;
        }
    }
}

void test_conv1d_prefill_multistripe() {
    std::mt19937 rng(202606);
    const auto w = make_random_bf16(rng, gdn::kGdnConvDim * 4, 0.25f);
    const auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
    const auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.3f);
    const auto init_hist = make_random_bf16(rng, gdn::kGdnConvStateElems, 0.35f);

    // 1. Single-seq matrix: seq_len = 1, 2, 3, 64, 200 x has_init = {true, false} x slot = {0, -1}
    for (int L : {1, 2, 3, 64, 200}) {
        const auto qkv = make_random_bf16(rng, std::size_t(L) * gdn::kGdnConvDim, 0.3f);
        const auto ba = make_random_bf16(rng, std::size_t(L) * gdn::kGdnBaDim, 0.5f);
        const std::int32_t cu[2] = {0, L};

        for (bool has_init : {true, false}) {
            for (std::int32_t slot : {0, -1}) {
                // Reference
                std::vector<float> ref_state = (has_init && slot >= 0)
                    ? init_hist
                    : std::vector<float>(gdn::kGdnConvStateElems, 99.0f);
                std::vector<float> ref_q(std::size_t(L) * gdn::kGdnQDim);
                std::vector<float> ref_k(std::size_t(L) * gdn::kGdnKDim);
                std::vector<float> ref_v(std::size_t(L) * gdn::kGdnVDim);
                std::vector<float> ref_g(std::size_t(L) * gdn::kGdnNumVHeads);
                std::vector<float> ref_b(std::size_t(L) * gdn::kGdnNumVHeads);
                ref::conv1d_prefill_seq(
                    qkv.data(), ba.data(), w.data(), a_log.data(), dt_bias.data(),
                    ref_state.data(), L, (has_init && slot >= 0),
                    ref_q.data(), ref_k.data(), ref_v.data(), ref_g.data(), ref_b.data());

                // Multi-stripe mirror
                std::vector<float> got_state = has_init
                    ? init_hist
                    : std::vector<float>(gdn::kGdnConvStateElems, 99.0f);
                std::vector<float> expected_unchanged = got_state;
                std::vector<float> got_q(std::size_t(L) * gdn::kGdnQDim, -55.0f);
                std::vector<float> got_k(std::size_t(L) * gdn::kGdnKDim, -55.0f);
                std::vector<float> got_v(std::size_t(L) * gdn::kGdnVDim, -55.0f);
                std::vector<float> got_g(std::size_t(L) * gdn::kGdnNumVHeads, -55.0f);
                std::vector<float> got_b(std::size_t(L) * gdn::kGdnNumVHeads, -55.0f);
                const bool has_init_flag = has_init;
                conv1d_prefill_multistripe_cpu(
                    qkv.data(), ba.data(), w.data(), a_log.data(), dt_bias.data(),
                    got_state.data(), cu, &slot, &has_init_flag, 1,
                    got_q.data(), got_k.data(), got_v.data(), got_g.data(), got_b.data(),
                    gdn::kGdnConvDim, gdn::kGdnBaDim,
                    static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1);

                const float q_err = max_abs_diff(got_q, ref_q);
                const float k_err = max_abs_diff(got_k, ref_k);
                check_true(q_err <= 2e-3f, "conv1d multistripe Q matches ref (<= 1 BF16 ULP from FP32 norm reduction order)");
                check_true(k_err <= 2e-3f, "conv1d multistripe K matches ref (<= 1 BF16 ULP from FP32 norm reduction order)");
                check_true(max_abs_diff(got_v, ref_v) == 0.0f, "conv1d multistripe V bit-exact");
                check_true(max_abs_diff(got_g, ref_g) == 0.0f, "conv1d multistripe g bit-exact");
                check_true(max_abs_diff(got_b, ref_b) == 0.0f, "conv1d multistripe beta bit-exact");
                if (q_err > 0.0f || k_err > 0.0f) {
                    int diff_q = 0, diff_k = 0;
                    for (std::size_t i = 0; i < got_q.size(); ++i)
                        if (got_q[i] != ref_q[i]) ++diff_q;
                    for (std::size_t i = 0; i < got_k.size(); ++i)
                        if (got_k[i] != ref_k[i]) ++diff_k;
                    std::cout << "  L=" << L << " has_init=" << has_init << " slot=" << slot
                              << " q_err=" << q_err << " (" << diff_q << "/" << got_q.size() << ")"
                              << " k_err=" << k_err << " (" << diff_k << "/" << got_k.size() << ")\n";
                }
                if (slot >= 0) {
                    check_true(max_abs_diff(got_state, ref_state) == 0.0f,
                               "conv1d multistripe conv_state bit-exact");
                } else {
                    check_true(max_abs_diff(got_state, expected_unchanged) == 0.0f,
                               "conv1d multistripe slot<0 leaves conv_state untouched");
                }
            }
        }
    }

    // 2. Multi-seq batch (including empty seq, non-zero start, and transposed [slots, 3, 8192] layout)
    {
        const std::vector<int> lens = {0, 2, 200};
        const std::int32_t slots[3] = {0, 1, 0};
        const bool has_inits[3] = {true, false, true};
        std::int32_t cu[4] = {0, 0, 2, 202};
        const int total_tok = cu[3];
        const auto qkv = make_random_bf16(rng, std::size_t(total_tok) * gdn::kGdnConvDim, 0.3f);
        const auto ba = make_random_bf16(rng, std::size_t(total_tok) * gdn::kGdnBaDim, 0.5f);

        // Transposed state layout: [2, 3, 8192] -> ch_stride=1, tap_stride=8192.
        const std::int64_t slot_stride = static_cast<std::int64_t>(gdn::kGdnConvStateElems);
        std::vector<float> got_state(2 * gdn::kGdnConvStateElems, 77.0f);
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            for (int tap = 0; tap < 3; ++tap) {
                got_state[tap * gdn::kGdnConvDim + c] = init_hist[c * 3 + tap];
            }
        }
        std::vector<float> got_q(std::size_t(total_tok) * gdn::kGdnQDim, -1.0f);
        std::vector<float> got_k(std::size_t(total_tok) * gdn::kGdnKDim, -1.0f);
        std::vector<float> got_v(std::size_t(total_tok) * gdn::kGdnVDim, -1.0f);
        std::vector<float> got_g(std::size_t(total_tok) * gdn::kGdnNumVHeads, -1.0f);
        std::vector<float> got_b(std::size_t(total_tok) * gdn::kGdnNumVHeads, -1.0f);
        conv1d_prefill_multistripe_cpu(
            qkv.data(), ba.data(), w.data(), a_log.data(), dt_bias.data(),
            got_state.data(), cu, slots, has_inits, 3,
            got_q.data(), got_k.data(), got_v.data(), got_g.data(), got_b.data(),
            gdn::kGdnConvDim, gdn::kGdnBaDim,
            slot_stride, 1, gdn::kGdnConvDim);

        // Check seq 1 (L=2, slot=1, has_init=false) and seq 2 (L=200, slot=0, has_init=true)
        for (int s = 1; s < 3; ++s) {
            const int L = lens[s];
            const int off = cu[s];
            std::vector<float> rs = has_inits[s] ? init_hist
                                                 : std::vector<float>(gdn::kGdnConvStateElems, 77.0f);
            std::vector<float> rq(std::size_t(L) * gdn::kGdnQDim);
            std::vector<float> rk(std::size_t(L) * gdn::kGdnKDim);
            std::vector<float> rv(std::size_t(L) * gdn::kGdnVDim);
            std::vector<float> rg(std::size_t(L) * gdn::kGdnNumVHeads);
            std::vector<float> rb(std::size_t(L) * gdn::kGdnNumVHeads);
            ref::conv1d_prefill_seq(
                qkv.data() + std::size_t(off) * gdn::kGdnConvDim,
                ba.data() + std::size_t(off) * gdn::kGdnBaDim,
                w.data(), a_log.data(), dt_bias.data(),
                rs.data(), L, has_inits[s],
                rq.data(), rk.data(), rv.data(), rg.data(), rb.data());

            std::vector<float> gs(gdn::kGdnConvStateElems);
            const std::int64_t sbase = static_cast<std::int64_t>(slots[s]) * slot_stride;
            for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                for (int tap = 0; tap < 3; ++tap) {
                    gs[c * 3 + tap] = got_state[sbase + tap * gdn::kGdnConvDim + c];
                }
            }
            std::vector<float> gq(got_q.begin() + std::size_t(off) * gdn::kGdnQDim,
                                  got_q.begin() + std::size_t(off + L) * gdn::kGdnQDim);
            std::vector<float> gk(got_k.begin() + std::size_t(off) * gdn::kGdnKDim,
                                  got_k.begin() + std::size_t(off + L) * gdn::kGdnKDim);
            std::vector<float> gv(got_v.begin() + std::size_t(off) * gdn::kGdnVDim,
                                  got_v.begin() + std::size_t(off + L) * gdn::kGdnVDim);
            std::vector<float> gg(got_g.begin() + std::size_t(off) * gdn::kGdnNumVHeads,
                                  got_g.begin() + std::size_t(off + L) * gdn::kGdnNumVHeads);
            std::vector<float> gb(got_b.begin() + std::size_t(off) * gdn::kGdnNumVHeads,
                                  got_b.begin() + std::size_t(off + L) * gdn::kGdnNumVHeads);
            const float q_err = max_abs_diff(gq, rq);
            const float k_err = max_abs_diff(gk, rk);
            check_true(q_err <= 2e-3f && k_err <= 2e-3f &&
                       max_abs_diff(gv, rv) == 0.0f && max_abs_diff(gg, rg) == 0.0f &&
                       max_abs_diff(gb, rb) == 0.0f && max_abs_diff(gs, rs) == 0.0f,
                       "conv1d multistripe transposed multi-seq matches ref (V/g/beta/state bit-exact)");
        }
    }

    // 3. Multi-pass stripe wrap-around (L=2100 > 32 * 64 = 2048) on head 0 / channel 0..127 & V tail
    {
        const int L = 2100;
        const auto qkv = make_random_bf16(rng, std::size_t(L) * gdn::kGdnConvDim, 0.25f);
        const auto ba = make_random_bf16(rng, std::size_t(L) * gdn::kGdnBaDim, 0.5f);
        const std::int32_t cu[2] = {0, L};
        const std::int32_t slot = 0;
        const bool has_init = true;

        std::vector<float> got_state = init_hist;
        std::vector<float> got_q(std::size_t(L) * gdn::kGdnQDim);
        std::vector<float> got_k(std::size_t(L) * gdn::kGdnKDim);
        std::vector<float> got_v(std::size_t(L) * gdn::kGdnVDim);
        std::vector<float> got_g(std::size_t(L) * gdn::kGdnNumVHeads);
        std::vector<float> got_b(std::size_t(L) * gdn::kGdnNumVHeads);
        conv1d_prefill_multistripe_cpu(
            qkv.data(), ba.data(), w.data(), a_log.data(), dt_bias.data(),
            got_state.data(), cu, &slot, &has_init, 1,
            got_q.data(), got_k.data(), got_v.data(), got_g.data(), got_b.data(),
            gdn::kGdnConvDim, gdn::kGdnBaDim,
            static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1);

        // Verify wrap-around boundary tokens 2047..2051 and final state against decode step.
        std::vector<float> ref_state = init_hist;
        std::vector<float> tmp_out(gdn::kGdnConvDim);
        for (int t = 0; t < L; ++t) {
            ref::conv1d_step(
                qkv.data() + std::size_t(t) * gdn::kGdnConvDim,
                ref_state.data(), w.data(), tmp_out.data(), /*prefill=*/true);
            if (t >= 2047 && t <= 2051) {
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    check_true(got_q[std::size_t(t) * gdn::kGdnQDim + d] == tmp_out[d],
                               "stripe wrap-around Q bit-exact");
                    check_true(got_v[std::size_t(t) * gdn::kGdnVDim + d] ==
                               tmp_out[gdn::kGdnQDim + gdn::kGdnKDim + d],
                               "stripe wrap-around V bit-exact");
                }
            }
        }
        check_true(max_abs_diff(got_state, ref_state) == 0.0f,
                   "stripe wrap-around L=2100 final conv_state bit-exact");
    }

    std::cout << "[PASS] test_conv1d_prefill_multistripe\n";
}

// Mirror of tri_64x64_64x32_warp: paired complementary rows (t, 63-t) with
// shared ascending s-sweep (constant 260 FMAs per warp when c_len == 64).
void tri_64x64_64x32_warp_cpu(
    const float* smem_A,
    const float smem_tile[gdn::kGdnChunkSize][32],
    int warp_id,
    int lane,
    int c_len,
    float out_acc[8]) {
    constexpr int kC = gdn::kGdnChunkSize;
    const int r[8] = {
        warp_id, warp_id + 8, warp_id + 16, warp_id + 24,
        39 - warp_id, 47 - warp_id, 55 - warp_id, 63 - warp_id
    };
    std::fill_n(out_acc, 8, 0.0f);
    if (c_len == kC) {
        int s = 0;
        for (; s <= r[0]; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 0; i < 8; ++i) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
        }
        for (; s <= r[1]; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 1; i < 8; ++i) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
        }
        for (; s <= r[2]; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 2; i < 8; ++i) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
        }
        for (; s <= r[3]; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 3; i < 8; ++i) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
        }
        for (; s <= r[4]; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 4; i < 8; ++i) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
        }
        for (; s <= r[5]; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 5; i < 8; ++i) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
        }
        for (; s <= r[6]; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 6; i < 8; ++i) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
        }
        for (; s <= r[7]; ++s) {
            const float x = smem_tile[s][lane];
            out_acc[7] = std::fma(smem_A[r[7] * kC + s], x, out_acc[7]);
        }
    } else {
        for (int s = 0; s < c_len; ++s) {
            const float x = smem_tile[s][lane];
            for (int i = 0; i < 8; ++i) {
                if (s <= r[i]) out_acc[i] = std::fma(smem_A[r[i] * kC + s], x, out_acc[i]);
            }
        }
    }
}

// Exact CPU mirror of the kBD=32 tiled gdn_cp_chunk_local_kernel
// (smem_tile[64][32], paired triangular 64x64 @ 64x32 loops, 4x4 register blocking for dH_c and G_c).
void cp_chunk_local_tiled_cpu(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* g_in,
    const float* beta_in,
    const std::vector<std::int32_t>& cu_seqlens,
    const std::vector<std::int32_t>& chunk_offsets,
    std::vector<float>& cp_g,
    std::vector<float>& cp_dh,
    std::vector<float>& cp_u_tmp,
    std::vector<float>& cp_w_tmp,
    std::vector<float>& cp_qeff,
    std::vector<float>& cp_olocal,
    float scale = gdn::kGdnScale) {
    constexpr int kC = gdn::kGdnChunkSize;
    constexpr int kD = gdn::kGdnHeadDim;
    constexpr int kBD = 32;

    const int num_seqs = static_cast<int>(cu_seqlens.size()) - 1;
    const int total_chunks = chunk_offsets.back();
    const int total_tokens = cu_seqlens.back();

    cp_g.assign(std::size_t(total_chunks) * gdn::kGdnNumVHeads * kD * kD, 0.0f);
    cp_dh.assign(std::size_t(total_chunks) * gdn::kGdnNumVHeads * kD * kD, 0.0f);
    cp_u_tmp.assign(std::size_t(total_chunks) * gdn::kGdnNumVHeads * kC * kD, 0.0f);
    cp_w_tmp.assign(std::size_t(total_chunks) * gdn::kGdnNumVHeads * kC * kD, 0.0f);
    cp_qeff.assign(std::size_t(total_tokens) * gdn::kGdnVDim, 0.0f);
    cp_olocal.assign(std::size_t(total_tokens) * gdn::kGdnVDim, 0.0f);

    for (int global_chunk = 0; global_chunk < total_chunks; ++global_chunk) {
        int lo = 0, hi = num_seqs - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (chunk_offsets[mid] <= global_chunk) lo = mid;
            else hi = mid - 1;
        }
        const int seq = lo;
        const int local_chunk = global_chunk - chunk_offsets[seq];
        const int seq_start = cu_seqlens[seq];
        const int seq_end = cu_seqlens[seq + 1];
        const int tok_base = seq_start + local_chunk * kC;
        const int c_len = std::min(kC, seq_end - tok_base);
        if (c_len <= 0) continue;

        for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
            const int h_qk = h_v / gdn::kGdnGroupRatio;
            std::array<float, kC> log_g{}, cp{}, gamma_end{}, beta{};
            for (int t = 0; t < c_len; ++t) {
                log_g[t] = std::log2(g_in[std::size_t(tok_base + t) * gdn::kGdnNumVHeads + h_v] + gdn::kGdnLog2Eps);
                beta[t] = beta_in[std::size_t(tok_base + t) * gdn::kGdnNumVHeads + h_v];
            }
            for (int base = 0; base < c_len; base += 32) {
                const int end = std::min(c_len, base + 32);
                for (int t = base + 1; t < end; ++t) log_g[t] += log_g[t - 1];
                if (base > 0) {
                    const float carry = log_g[base - 1];
                    for (int t = base; t < end; ++t) log_g[t] += carry;
                }
            }
            for (int t = 0; t < c_len; ++t) {
                cp[t] = std::exp2(log_g[t]);
                gamma_end[t] = std::exp2(log_g[c_len - 1] - log_g[t]);
            }

            // smem_K[64][128]
            std::vector<float> smem_K(kC * kD, 0.0f);
            for (int t = 0; t < c_len; ++t) {
                std::copy_n(k_in + std::size_t(tok_base + t) * gdn::kGdnKDim + h_qk * kD,
                            kD, &smem_K[t * kD]);
            }

            // smem_A = A_inv
            std::vector<float> smem_A(kC * kC, 0.0f);
            for (int i = 0; i < c_len; ++i) {
                smem_A[i * kC + i] = 1.0f;
                for (int j = 0; j < i; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < kD; ++d) dot += smem_K[i * kD + d] * smem_K[j * kD + d];
                    smem_A[i * kC + j] = beta[i] * std::exp2(log_g[i] - log_g[j]) * dot;
                }
            }
            for (int i = 1; i < c_len; ++i) {
                std::array<float, kC> row_vals{};
                for (int j = 0; j < i; ++j) {
                    float val = -smem_A[i * kC + j];
                    for (int p = j + 1; p < i; ++p) val -= smem_A[i * kC + p] * smem_A[p * kC + j];
                    row_vals[j] = val;
                }
                for (int j = 0; j < i; ++j) smem_A[i * kC + j] = row_vals[j];
            }

            const std::size_t ch_head = static_cast<std::size_t>(global_chunk) * gdn::kGdnNumVHeads + h_v;
            float* u_dst = cp_u_tmp.data() + ch_head * (kC * kD);
            float* w_dst = cp_w_tmp.data() + ch_head * (kC * kD);
            float* g_dst = cp_g.data() + ch_head * (kD * kD);
            float* dh_dst = cp_dh.data() + ch_head * (kD * kD);
            const float decay_end = cp[c_len - 1];

            float smem_tile[kC][kBD];
            for (int d_base = 0; d_base < kD; d_base += kBD) {
                // U_tile + dH_c (paired triangular + 4x4 register blocking)
                for (int t = 0; t < kC; ++t) {
                    for (int lane = 0; lane < kBD; ++lane) {
                        smem_tile[t][lane] = (t < c_len)
                            ? beta[t] * v_in[std::size_t(tok_base + t) * gdn::kGdnVDim + h_v * kD + d_base + lane]
                            : 0.0f;
                    }
                }
                float u_tile[kC][kBD]{};
                for (int w = 0; w < 8; ++w) {
                    const int r[8] = {w, w + 8, w + 16, w + 24, 39 - w, 47 - w, 55 - w, 63 - w};
                    for (int lane = 0; lane < kBD; ++lane) {
                        float acc[8];
                        tri_64x64_64x32_warp_cpu(smem_A.data(), smem_tile, w, lane, c_len, acc);
                        for (int i = 0; i < 8; ++i) u_tile[r[i]][lane] = acc[i];
                    }
                }
                for (int t = 0; t < kC; ++t) {
                    for (int lane = 0; lane < kBD; ++lane) {
                        if (t < c_len) {
                            u_dst[t * kD + d_base + lane] = u_tile[t][lane];
                            smem_tile[t][lane] = u_tile[t][lane] * gamma_end[t];
                        } else {
                            smem_tile[t][lane] = 0.0f;
                        }
                    }
                }
                for (int warp_id = 0; warp_id < 8; ++warp_id) {
                    const int r_base = warp_id * 4;
                    for (int lane = 0; lane < 32; ++lane) {
                        float dh_acc[4][4]{};
                        for (int s = 0; s < c_len; ++s) {
                            for (int rr = 0; rr < 4; ++rr) {
                                const float u = smem_tile[s][r_base + rr];
                                for (int cc = 0; cc < 4; ++cc) {
                                    dh_acc[rr][cc] = std::fma(u, smem_K[s * kD + lane * 4 + cc], dh_acc[rr][cc]);
                                }
                            }
                        }
                        for (int rr = 0; rr < 4; ++rr) {
                            for (int cc = 0; cc < 4; ++cc) {
                                dh_dst[(d_base + r_base + rr) * kD + lane * 4 + cc] = dh_acc[rr][cc];
                            }
                        }
                    }
                }

                // W_tile + G_c (paired triangular + 4x4 register blocking)
                for (int t = 0; t < kC; ++t) {
                    for (int lane = 0; lane < kBD; ++lane) {
                        smem_tile[t][lane] = (t < c_len)
                            ? (beta[t] * cp[t]) * smem_K[t * kD + d_base + lane]
                            : 0.0f;
                    }
                }
                float w_tile[kC][kBD]{};
                for (int w = 0; w < 8; ++w) {
                    const int r[8] = {w, w + 8, w + 16, w + 24, 39 - w, 47 - w, 55 - w, 63 - w};
                    for (int lane = 0; lane < kBD; ++lane) {
                        float acc[8];
                        tri_64x64_64x32_warp_cpu(smem_A.data(), smem_tile, w, lane, c_len, acc);
                        for (int i = 0; i < 8; ++i) w_tile[r[i]][lane] = acc[i];
                    }
                }
                for (int t = 0; t < kC; ++t) {
                    for (int lane = 0; lane < kBD; ++lane) {
                        if (t < c_len) {
                            w_dst[t * kD + d_base + lane] = w_tile[t][lane];
                            smem_tile[t][lane] = w_tile[t][lane] * gamma_end[t];
                        } else {
                            smem_tile[t][lane] = 0.0f;
                        }
                    }
                }
                for (int warp_id = 0; warp_id < 8; ++warp_id) {
                    const int r_base = warp_id * 4;
                    for (int lane = 0; lane < 32; ++lane) {
                        float g_acc[4][4];
                        for (int rr = 0; rr < 4; ++rr) {
                            const int r = d_base + r_base + rr;
                            for (int cc = 0; cc < 4; ++cc) {
                                g_acc[rr][cc] = (r == lane * 4 + cc) ? decay_end : 0.0f;
                            }
                        }
                        for (int s = 0; s < c_len; ++s) {
                            for (int rr = 0; rr < 4; ++rr) {
                                const float w = smem_tile[s][r_base + rr];
                                for (int cc = 0; cc < 4; ++cc) {
                                    g_acc[rr][cc] = std::fma(-w, smem_K[s * kD + lane * 4 + cc], g_acc[rr][cc]);
                                }
                            }
                        }
                        for (int rr = 0; rr < 4; ++rr) {
                            for (int cc = 0; cc < 4; ++cc) {
                                g_dst[(d_base + r_base + rr) * kD + lane * 4 + cc] = g_acc[rr][cc];
                            }
                        }
                    }
                }
            }

            // Overwrite smem_A with gamma * (Q @ K^T)
            std::fill(smem_A.begin(), smem_A.end(), 0.0f);
            for (int i = 0; i < c_len; ++i) {
                const float* qi = q_in + std::size_t(tok_base + i) * gdn::kGdnQDim + h_qk * kD;
                for (int j = 0; j <= i; ++j) {
                    float qdot = 0.0f;
                    for (int d = 0; d < kD; ++d) qdot += qi[d] * smem_K[j * kD + d];
                    smem_A[i * kC + j] = std::exp2(log_g[i] - log_g[j]) * qdot;
                }
            }

            // Tiled O_local and Q_eff (paired triangular)
            const float* q_base = q_in + std::size_t(tok_base) * gdn::kGdnQDim + h_qk * kD;
            for (int d_base = 0; d_base < kD; d_base += kBD) {
                for (int t = 0; t < kC; ++t) {
                    for (int lane = 0; lane < kBD; ++lane) {
                        smem_tile[t][lane] = (t < c_len) ? u_dst[t * kD + d_base + lane] : 0.0f;
                    }
                }
                for (int w = 0; w < 8; ++w) {
                    const int r[8] = {w, w + 8, w + 16, w + 24, 39 - w, 47 - w, 55 - w, 63 - w};
                    for (int lane = 0; lane < kBD; ++lane) {
                        float acc_o[8];
                        tri_64x64_64x32_warp_cpu(smem_A.data(), smem_tile, w, lane, c_len, acc_o);
                        for (int i = 0; i < 8; ++i) {
                            const int t = r[i];
                            if (t < c_len) {
                                cp_olocal[std::size_t(tok_base + t) * gdn::kGdnVDim + h_v * kD + d_base + lane] =
                                    scale * acc_o[i];
                            }
                        }
                    }
                }
                for (int t = 0; t < kC; ++t) {
                    for (int lane = 0; lane < kBD; ++lane) {
                        smem_tile[t][lane] = (t < c_len) ? w_dst[t * kD + d_base + lane] : 0.0f;
                    }
                }
                for (int w = 0; w < 8; ++w) {
                    const int r[8] = {w, w + 8, w + 16, w + 24, 39 - w, 47 - w, 55 - w, 63 - w};
                    for (int lane = 0; lane < kBD; ++lane) {
                        float acc_qw[8];
                        tri_64x64_64x32_warp_cpu(smem_A.data(), smem_tile, w, lane, c_len, acc_qw);
                        for (int i = 0; i < 8; ++i) {
                            const int t = r[i];
                            if (t < c_len) {
                                const float qt_d = q_base[std::size_t(t) * gdn::kGdnQDim + d_base + lane];
                                cp_qeff[std::size_t(tok_base + t) * gdn::kGdnVDim + h_v * kD + d_base + lane] =
                                    scale * (cp[t] * qt_d - acc_qw[i]);
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_cp_chunk_local_tiled() {
    // Verify paired row assignment is a bijection on [0, 64) with constant 260 FMAs/warp.
    {
        std::array<int, gdn::kGdnChunkSize> seen{};
        for (int w = 0; w < 8; ++w) {
            const int r[8] = {w, w + 8, w + 16, w + 24, 39 - w, 47 - w, 55 - w, 63 - w};
            int fmas = 0;
            for (int i = 0; i < 8; ++i) {
                check_true(r[i] >= 0 && r[i] < gdn::kGdnChunkSize, "tri_r in [0, 64)");
                if (i > 0) check_true(r[i] > r[i - 1], "tri_r strictly ascending");
                seen[r[i]] += 1;
                fmas += r[i] + 1;
            }
            check_true(fmas == 260, "paired triangular warp executes exactly 260 FMAs");
        }
        for (int t = 0; t < gdn::kGdnChunkSize; ++t) {
            check_true(seen[t] == 1, "tri_r bijection covers every row exactly once");
        }
    }

    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int L : {1, 17, 33, 64, 200}) {
        std::vector<float> q(std::size_t(L) * gdn::kGdnQDim);
        std::vector<float> k(std::size_t(L) * gdn::kGdnKDim);
        auto v = make_random_bf16(rng, std::size_t(L) * gdn::kGdnVDim, 0.3f);
        auto ba = make_random_bf16(rng, std::size_t(L) * gdn::kGdnBaDim, 0.8f);
        auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
        auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.2f);
        for (float& x : a_log) x = ref::bf16_round(x - 2.0f);

        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < gdn::kGdnNumQHeads; ++h) {
                float qsq = 0.0f, ksq = 0.0f;
                float* qp = q.data() + (std::size_t(t) * gdn::kGdnNumQHeads + h) * gdn::kGdnHeadDim;
                float* kp = k.data() + (std::size_t(t) * gdn::kGdnNumKHeads + h) * gdn::kGdnHeadDim;
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    qp[d] = nd(rng); kp[d] = nd(rng);
                    qsq += qp[d] * qp[d]; ksq += kp[d] * kp[d];
                }
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    qp[d] = ref::bf16_round(qp[d] / std::sqrt(qsq + gdn::kGdnL2Eps));
                    kp[d] = ref::bf16_round(kp[d] / std::sqrt(ksq + gdn::kGdnL2Eps));
                }
            }
        }
        std::vector<float> g(std::size_t(L) * gdn::kGdnNumVHeads);
        std::vector<float> beta(std::size_t(L) * gdn::kGdnNumVHeads);
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < gdn::kGdnNumVHeads; ++h) {
                ref::compute_g_beta(
                    ba[std::size_t(t) * gdn::kGdnBaDim + gdn::kGdnNumVHeads + h],
                    ba[std::size_t(t) * gdn::kGdnBaDim + h],
                    a_log[h], dt_bias[h],
                    g[std::size_t(t) * gdn::kGdnNumVHeads + h],
                    beta[std::size_t(t) * gdn::kGdnNumVHeads + h]);
            }
        }

        const std::vector<std::int32_t> cu_seqlens = {0, L};
        const std::vector<std::int32_t> chunk_offsets = {0, (L + gdn::kGdnChunkSize - 1) / gdn::kGdnChunkSize};
        std::vector<float> ref_g, ref_dh, ref_qe, ref_ol;
        build_cp_local_intermediates(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                     cu_seqlens, chunk_offsets, ref_g, ref_dh, ref_qe, ref_ol);

        std::vector<float> got_g, got_dh, got_u, got_w, got_qe, got_ol;
        cp_chunk_local_tiled_cpu(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                 cu_seqlens, chunk_offsets,
                                 got_g, got_dh, got_u, got_w, got_qe, got_ol);

        const float err_g = max_abs_diff(got_g, ref_g);
        const float err_dh = max_abs_diff(got_dh, ref_dh);
        const float err_qe = max_abs_diff(got_qe, ref_qe);
        const float err_ol = max_abs_diff(got_ol, ref_ol);
        std::cout << "  local_tiled L=" << std::setw(3) << L
                  << " G=" << std::scientific << std::setprecision(3) << err_g
                  << " dH=" << err_dh << " Qeff=" << err_qe << " Oloc=" << err_ol
                  << std::defaultfloat << "\n";
        check_true(err_g < 1e-5f, "tiled CP local G max_abs < 1e-5");
        check_true(err_dh < 1e-5f, "tiled CP local dH max_abs < 1e-5");
        check_true(err_qe < 1e-5f, "tiled CP local Q_eff max_abs < 1e-5");
        check_true(err_ol < 1e-5f, "tiled CP local O_local max_abs < 1e-5");

        // End-to-end vs gdn_ref::chunked_prefill_cp_seq and gdn_ref::chunked_prefill_seq
        const auto init_state = make_random_bf16(rng, gdn::kGdnRecurrentStateElems, 0.05f);
        std::vector<float> vt_s(gdn::kGdnRecurrentStateElems), vt_o(std::size_t(L) * gdn::kGdnVDim);
        const std::int32_t slot = 0;
        const bool has_init = true;
        cp_fixup_vtiled_cpu(got_g.data(), got_dh.data(), got_qe.data(), got_ol.data(),
                            init_state.data(), vt_s.data(),
                            cu_seqlens.data(), chunk_offsets.data(), &slot, &has_init,
                            1, vt_o.data(), nullptr,
                            static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));

        std::vector<float> wy_s(gdn::kGdnRecurrentStateElems), wy_o(std::size_t(L) * gdn::kGdnVDim);
        ref::chunked_prefill_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                 init_state.data(), L, wy_o.data(), wy_s.data(), gdn::kGdnScale);
        std::vector<float> cp_s(gdn::kGdnRecurrentStateElems), cp_o(std::size_t(L) * gdn::kGdnVDim);
        ref::chunked_prefill_cp_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                    init_state.data(), L, cp_o.data(), cp_s.data(), gdn::kGdnScale);

        check_true(max_abs_diff(vt_s, cp_s) < 1e-5f, "tiled CP local+fixup state vs CP ref < 1e-5");
        check_true(max_abs_diff(vt_s, wy_s) < 1e-5f, "tiled CP local+fixup state vs WY ref < 1e-5");
        check_true(max_abs_diff(vt_o, cp_o) < 1e-2f, "tiled CP local+fixup BF16 out vs CP ref");
        check_true(max_abs_diff(vt_o, wy_o) < 1e-2f, "tiled CP local+fixup BF16 out vs WY ref");
    }

    std::cout << "[PASS] test_cp_chunk_local_tiled\n";
}

// Verify BF16 unpack, block-recursive triangular inverse, and triple-buffered async slot invariants:
// 1. Exhaustive 65,536-pattern bit-exactness of __byte_perm(p, 0, 0x1044/0x3244) BF16->FP32 unpack.
// 2. Block-recursive 64x64 unit lower-triangular inverse (4x16 -> 2x32 -> 1x64)
//    stability vs sequential row-by-row inverse on random and parallel-key high-beta matrices.
// 3. Triple-buffered G[3] cp.async slot schedule (kt = 0..7) non-aliasing and multi-chunk safety.
void test_bf16_unpack_triangular_inverse_and_async_slots() {
    // 1. Exhaustive BF16x2 byte_perm unpack check (all 65,536 bit patterns).
    {
        auto byte_perm_cpu = [](std::uint32_t x, std::uint32_t y, std::uint32_t sel) -> std::uint32_t {
            const std::uint8_t src[8] = {
                static_cast<std::uint8_t>(x & 0xffu),
                static_cast<std::uint8_t>((x >> 8) & 0xffu),
                static_cast<std::uint8_t>((x >> 16) & 0xffu),
                static_cast<std::uint8_t>((x >> 24) & 0xffu),
                static_cast<std::uint8_t>(y & 0xffu),
                static_cast<std::uint8_t>((y >> 8) & 0xffu),
                static_cast<std::uint8_t>((y >> 16) & 0xffu),
                static_cast<std::uint8_t>((y >> 24) & 0xffu),
            };
            std::uint32_t out = 0u;
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t idx = (sel >> (i * 4)) & 7u;
                out |= static_cast<std::uint32_t>(src[idx]) << (i * 8);
            }
            return out;
        };
        for (std::uint32_t b = 0; b < 65536u; ++b) {
            const std::uint32_t lo_packed = b;
            const std::uint32_t hi_packed = b << 16;
            const std::uint32_t expected = b << 16;
            check_true(byte_perm_cpu(lo_packed, 0u, 0x1044u) == expected,
                       "bf16x2_to_f2_fast lo lane bit-exact");
            check_true(byte_perm_cpu(hi_packed, 0u, 0x3244u) == expected,
                       "bf16x2_to_f2_fast hi lane bit-exact");
        }
    }

    // 2. Block-recursive 64x64 unit lower-triangular inverse vs sequential row-by-row.
    {
        constexpr int kC = gdn::kGdnChunkSize;
        constexpr int kD = gdn::kGdnHeadDim;

        auto inv_seq = [](std::vector<float> a) {
            for (int i = 1; i < kC; ++i) {
                std::array<float, kC> row{};
                for (int j = 0; j < i; ++j) {
                    float val = -a[i * kC + j];
                    for (int p = j + 1; p < i; ++p) {
                        val -= a[i * kC + p] * a[p * kC + j];
                    }
                    row[j] = val;
                }
                for (int j = 0; j < i; ++j) a[i * kC + j] = row[j];
            }
            return a;
        };

        auto inv_block_64 = [](std::vector<float> a) {
            // Step 1: four 16x16 diagonal blocks
            for (int b = 0; b < 4; ++b) {
                const int base = b * 16;
                for (int i = 1; i < 16; ++i) {
                    std::array<float, 16> row{};
                    for (int j = 0; j < i; ++j) {
                        float val = -a[(base + i) * kC + (base + j)];
                        for (int p = j + 1; p < i; ++p) {
                            val = std::fma(-a[(base + i) * kC + (base + p)],
                                           a[(base + p) * kC + (base + j)], val);
                        }
                        row[j] = val;
                    }
                    for (int j = 0; j < i; ++j) a[(base + i) * kC + (base + j)] = row[j];
                }
            }
            // Steps 2-3: two 32x32 off-diagonal blocks using smem_tile[32][16]
            float tile[32][16]{};
            for (int blk = 0; blk < 2; ++blk) {
                const int s = blk * 32;
                const int t_off = blk * 16;
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < 16; ++k) {
                            acc = std::fma(a[(s + 16 + r) * kC + (s + k)],
                                           a[(s + k) * kC + (s + c)], acc);
                        }
                        tile[t_off + r][c] = acc;
                    }
                }
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < 16; ++k) {
                            acc = std::fma(a[(s + 16 + r) * kC + (s + 16 + k)],
                                           tile[t_off + k][c], acc);
                        }
                        a[(s + 16 + r) * kC + (s + c)] = -acc;
                    }
                }
            }
            // Steps 4-5: 64x64 off-diagonal block using smem_tile[32][32]
            float tile32[32][32]{};
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        acc = std::fma(a[(32 + r) * kC + k], a[k * kC + c], acc);
                    }
                    tile32[r][c] = acc;
                }
            }
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        acc = std::fma(a[(32 + r) * kC + (32 + k)], tile32[k][c], acc);
                    }
                    a[(32 + r) * kC + c] = -acc;
                }
            }
            return a;
        };

        auto check_inv_case = [&](const char* label, const std::vector<float>& k_mat,
                                  float g_val, float beta_val, float tol) {
            std::array<float, kC> lg{};
            for (int t = 0; t < kC; ++t) {
                lg[t] = std::log2(g_val + gdn::kGdnLog2Eps);
                if (t > 0) lg[t] += lg[t - 1];
            }
            std::vector<float> a(kC * kC, 0.0f);
            for (int i = 0; i < kC; ++i) {
                a[i * kC + i] = 1.0f;
                for (int j = 0; j < i; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < kD; ++d) dot += k_mat[i * kD + d] * k_mat[j * kD + d];
                    a[i * kC + j] = beta_val * std::exp2(lg[i] - lg[j]) * dot;
                }
            }
            const auto b_seq = inv_seq(a);
            const auto b_blk = inv_block_64(a);
            const float err_vs_seq = max_abs_diff(b_blk, b_seq);

            // Check residual max|A @ B_blk - I| in double precision
            double max_res = 0.0;
            for (int i = 0; i < kC; ++i) {
                for (int j = 0; j < kC; ++j) {
                    double s = 0.0;
                    for (int p = 0; p < kC; ++p) {
                        s += static_cast<double>(a[i * kC + p]) * static_cast<double>(b_blk[p * kC + j]);
                    }
                    const double expect = (i == j) ? 1.0 : 0.0;
                    max_res = std::max(max_res, std::fabs(s - expect));
                }
            }
            std::cout << "  inv64 " << label
                      << " blk_vs_seq=" << std::scientific << std::setprecision(3) << err_vs_seq
                      << " max|AB-I|=" << max_res << std::defaultfloat << "\n";
            check_true(err_vs_seq < tol, "block-recursive 64x64 inverse matches sequential");
            check_true(max_res < tol, "block-recursive 64x64 inverse residual |AB-I| small");
        };

        std::mt19937 rng(10101);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> k_rand(kC * kD);
        for (int t = 0; t < kC; ++t) {
            float sq = 0.0f;
            for (int d = 0; d < kD; ++d) {
                const float x = nd(rng);
                k_rand[t * kD + d] = x;
                sq += x * x;
            }
            const float inv = 1.0f / std::sqrt(sq + gdn::kGdnL2Eps);
            for (int d = 0; d < kD; ++d) k_rand[t * kD + d] = ref::bf16_round(k_rand[t * kD + d] * inv);
        }
        std::vector<float> k_par(kC * kD, 0.0f);
        for (int t = 0; t < kC; ++t) k_par[t * kD] = 1.0f;

        check_inv_case("rand_b0.5_g0.95", k_rand, 0.95f, 0.50f, 1e-6f);
        check_inv_case("rand_b0.99_g0.99", k_rand, 0.99f, 0.99f, 1e-6f);
        check_inv_case("par_b0.99_g0.99", k_par, 0.99f, 0.99f, 1e-5f);
        check_inv_case("par_b0.999_g0.99", k_par, 0.99f, 0.999f, 1e-5f);
    }

    // 3. Verify G[2] double-buffer slot schedule for kNumKTiles = 8 (reverted from G[3]).
    {
        constexpr int kNumKTiles = 8;
        int owner[2] = {0, -1}; // tile currently in flight or resident per slot
        for (int kt = 0; kt < kNumKTiles; ++kt) {
            const int cur = kt & 1;
            const int next = cur ^ 1;
            check_true(owner[cur] == kt, "double-buffer cur slot matches kt");
            if (kt + 1 < kNumKTiles) {
                check_true(next != cur, "double-buffer prefetch does not alias cur");
                owner[next] = kt + 1;
            }
        }
        check_true(owner[(kNumKTiles - 1) & 1] == kNumKTiles - 1,
                   "double-buffer final slot holds last tile");
    }

    std::cout << "[PASS] test_bf16_unpack_triangular_inverse_and_async_slots\n";
}

// Verify stride-2 sparse FP32 SSM snapshots (should_snapshot_ssm_step) and exact
// 1-step odd rollback recomputation (recurrent_state_step_only) against full
// per-step snapshots across steps in {4, 8}, every accepted in [0, steps-1] plus -1,
// slot-map indirection, in-place aliasing, and use_qk_l2norm in {true, false}.
void test_stride2_snapshots_and_odd_rollback() {
    // 1. Verify should_snapshot_ssm_step across steps in {1, 2, 4, 6, 8}.
    {
        check_true(!ref::should_snapshot_ssm_step(0, 1, false), "steps=1 never snapshots (full)");
        check_true(!ref::should_snapshot_ssm_step(0, 1, true), "steps=1 never snapshots (stride2)");

        for (int steps : {2, 4, 6, 8}) {
            check_true(!ref::should_snapshot_ssm_step(-1, steps, false), "t=-1 never snapshots (full)");
            check_true(!ref::should_snapshot_ssm_step(-1, steps, true), "t=-1 never snapshots (stride2)");
            check_true(!ref::should_snapshot_ssm_step(steps - 1, steps, false), "t=steps-1 never snapshots (full)");
            check_true(!ref::should_snapshot_ssm_step(steps - 1, steps, true), "t=steps-1 never snapshots (stride2)");
            check_true(!ref::should_snapshot_ssm_step(steps, steps, false), "t=steps never snapshots (full)");
            check_true(!ref::should_snapshot_ssm_step(steps, steps, true), "t=steps never snapshots (stride2)");

            int full_cnt = 0;
            int stride2_cnt = 0;
            for (int t = 0; t < steps; ++t) {
                const bool exp_full = (t < steps - 1);
                const bool exp_s2 = (t < steps - 1) && ((t & 1) == 0);
                const bool got_full = ref::should_snapshot_ssm_step(t, steps, false);
                const bool got_s2 = ref::should_snapshot_ssm_step(t, steps, true);
                check_true(got_full == exp_full, "should_snapshot_ssm_step full matches t < steps - 1");
                check_true(got_s2 == exp_s2, "should_snapshot_ssm_step stride2 matches even t < steps - 1");
                if (got_full) ++full_cnt;
                if (got_s2) ++stride2_cnt;
            }
            check_true(full_cnt == steps - 1, "full snapshot count == steps - 1");
            check_true(stride2_cnt == steps / 2, "stride2 snapshot count == steps / 2 for even steps");
            if (steps == 8) {
                const std::size_t saved_snaps = static_cast<std::size_t>(full_cnt - stride2_cnt);
                check_true(saved_snaps == 3u, "steps=8 stride2 saves 3 of 7 snapshots");
                check_true(saved_snaps * gdn::kGdnAllLayersRecurrentStateBytes == 180ULL * 1024ULL * 1024ULL,
                           "steps=8 stride2 saves 180 MiB across 30 GDN layers");
            }
            if (steps == 4) {
                check_true(full_cnt - stride2_cnt == 1, "steps=4 stride2 saves 1 of 3 snapshots");
            }
        }
    }

    // 2. Full recurrence (conv1d + recurrent_decode_step) vs stride-2 snapshots +
    //    odd 1-step recompute (recurrent_state_step_only) for steps in {8, 4} and
    //    use_qk_l2norm in {true, false}, with slot-map indirection.
    constexpr float kPoison = -777.25f;
    constexpr std::size_t kStateElems = gdn::kGdnRecurrentStateElems;
    constexpr std::size_t kStateBytes = gdn::kGdnRecurrentStateBytes;
    const std::vector<float> poison_slot(kStateElems, kPoison);

    for (bool use_qk_l2norm : {true, false}) {
        for (int steps : {8, 4}) {
            std::mt19937 rng(20261225u + static_cast<unsigned>(steps * 17 + (use_qk_l2norm ? 1 : 0)));
            const auto conv_w = make_random_bf16(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f);
            const auto init_conv = make_random_bf16(rng, gdn::kGdnConvStateElems, 0.25f);
            const auto raw_qkv = make_random_bf16(rng, std::size_t(steps) * gdn::kGdnConvDim, 0.35f);
            const auto ba = make_random_bf16(rng, std::size_t(steps) * gdn::kGdnBaDim, 0.7f);
            auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
            for (float& x : a_log) x = ref::bf16_round(x - 1.5f);
            const auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.25f);

            std::normal_distribution<float> st_dist(0.0f, 0.05f);
            std::vector<float> init_ssm(kStateElems);
            for (float& x : init_ssm) x = st_dist(rng);

            // Reference run: full per-step snapshots (stride2 = false).
            std::vector<float> ref_conv = init_conv;
            std::vector<float> ref_ssm = init_ssm;
            std::vector<std::vector<float>> conv_qkv(steps, std::vector<float>(gdn::kGdnConvDim));
            std::vector<std::vector<float>> out_full(steps, std::vector<float>(gdn::kGdnVDim));
            std::vector<std::vector<float>> full_snaps(steps - 1, std::vector<float>(kStateElems));

            for (int t = 0; t < steps; ++t) {
                ref::conv1d_step(
                    raw_qkv.data() + std::size_t(t) * gdn::kGdnConvDim,
                    ref_conv.data(), conv_w.data(), conv_qkv[t].data(), /*prefill=*/false);
                ref::recurrent_decode_step(
                    conv_qkv[t].data(),
                    ba.data() + std::size_t(t) * gdn::kGdnBaDim,
                    a_log.data(), dt_bias.data(),
                    ref_ssm.data(), out_full[t].data(),
                    gdn::kGdnScale, use_qk_l2norm);
                if (ref::should_snapshot_ssm_step(t, steps, /*stride2_snapshots=*/false)) {
                    full_snaps[t] = ref_ssm;
                }
            }

            // Stride-2 slot-mapped simulation: logical 0 = active, logical 1..steps-1 = snap[t].
            const int num_slots = steps;
            const std::vector<int> base_slot_map =
                (steps == 8) ? std::vector<int>{5, 2, 7, 0, 4, 1, 6, 3}
                             : std::vector<int>{2, 0, 3, 1};
            std::vector<float> base_pool(std::size_t(num_slots) * kStateElems, kPoison);
            std::copy_n(init_ssm.data(), kStateElems,
                        base_pool.data() + std::size_t(base_slot_map[0]) * kStateElems);

            std::vector<float> s2_conv = init_conv;
            std::vector<float> s2_conv_out(gdn::kGdnConvDim);
            std::vector<std::vector<float>> out_s2(steps, std::vector<float>(gdn::kGdnVDim));

            for (int t = 0; t < steps; ++t) {
                ref::conv1d_step(
                    raw_qkv.data() + std::size_t(t) * gdn::kGdnConvDim,
                    s2_conv.data(), conv_w.data(), s2_conv_out.data(), /*prefill=*/false);
                float* act_ptr = base_pool.data() + std::size_t(base_slot_map[0]) * kStateElems;
                ref::recurrent_decode_step(
                    s2_conv_out.data(),
                    ba.data() + std::size_t(t) * gdn::kGdnBaDim,
                    a_log.data(), dt_bias.data(),
                    act_ptr, out_s2[t].data(),
                    gdn::kGdnScale, use_qk_l2norm);
                if (ref::should_snapshot_ssm_step(t, steps, /*stride2_snapshots=*/true)) {
                    const int phys_snap = base_slot_map[1 + t];
                    std::copy_n(act_ptr, kStateElems,
                                base_pool.data() + std::size_t(phys_snap) * kStateElems);
                }
            }

            // Verify stride-2 outputs, final active state, even snapshots, and untouched odd slots.
            for (int t = 0; t < steps; ++t) {
                check_true(std::memcmp(out_s2[t].data(), out_full[t].data(),
                                       gdn::kGdnVDim * sizeof(float)) == 0,
                           "stride2 core output bit-exact vs full");
            }
            {
                const float* act_ptr = base_pool.data() + std::size_t(base_slot_map[0]) * kStateElems;
                std::vector<float> act_vec(act_ptr, act_ptr + kStateElems);
                check_true(std::memcmp(act_vec.data(), ref_ssm.data(), kStateBytes) == 0 &&
                           max_abs_diff(act_vec, ref_ssm) == 0.0f,
                           "stride2 final active state bit-exact vs full");
            }
            for (int t = 0; t < steps - 1; ++t) {
                const int phys_snap = base_slot_map[1 + t];
                const float* snap_ptr = base_pool.data() + std::size_t(phys_snap) * kStateElems;
                std::vector<float> snap_vec(snap_ptr, snap_ptr + kStateElems);
                if ((t & 1) == 0) {
                    check_true(std::memcmp(snap_vec.data(), full_snaps[t].data(), kStateBytes) == 0 &&
                               max_abs_diff(snap_vec, full_snaps[t]) == 0.0f,
                               "stride2 even snapshot slot bit-exact vs full snapshot");
                } else {
                    check_true(std::memcmp(snap_vec.data(), poison_slot.data(), kStateBytes) == 0,
                               "stride2 odd snapshot slot untouched (retains sentinel poison)");
                }
            }

            // Test EVERY accepted in {0..steps-1} plus -1 (inactive lane).
            std::vector<int> accepted_cases;
            for (int a = 0; a < steps; ++a) accepted_cases.push_back(a);
            accepted_cases.push_back(-1);

            for (int accepted : accepted_cases) {
                std::vector<float> pool = base_pool;
                std::vector<int> slot_map = base_slot_map;

                if (accepted < 0 || accepted == steps - 1) {
                    // Inactive lane or all-accepted (no rollback): active slot untouched.
                    const float* act_ptr = pool.data() + std::size_t(slot_map[0]) * kStateElems;
                    std::vector<float> act_vec(act_ptr, act_ptr + kStateElems);
                    check_true(std::memcmp(act_vec.data(), ref_ssm.data(), kStateBytes) == 0 &&
                               max_abs_diff(act_vec, ref_ssm) == 0.0f,
                               "no-rollback / inactive lane keeps active state bit-exact");
                } else if ((accepted & 1) == 0) {
                    // Even rollback: O(1) slot-map pointer swap (zero data copy, no odd recompute).
                    std::swap(slot_map[0], slot_map[1 + accepted]);
                    const float* act_ptr = pool.data() + std::size_t(slot_map[0]) * kStateElems;
                    std::vector<float> act_vec(act_ptr, act_ptr + kStateElems);
                    check_true(std::memcmp(act_vec.data(), full_snaps[accepted].data(), kStateBytes) == 0 &&
                               max_abs_diff(act_vec, full_snaps[accepted]) == 0.0f,
                               "even rollback O(1) slot-map swap matches full snapshot bit-exact");
                } else {
                    // Odd rollback: 1-step exact recompute from even snapshot (accepted - 1) into active slot.
                    const int phys_src = slot_map[1 + (accepted - 1)];
                    const int phys_dst = slot_map[0];
                    const float* src_ptr = pool.data() + std::size_t(phys_src) * kStateElems;
                    float* dst_ptr = pool.data() + std::size_t(phys_dst) * kStateElems;

                    ref::recurrent_state_step_only(
                        conv_qkv[accepted].data(),
                        ba.data() + std::size_t(accepted) * gdn::kGdnBaDim,
                        a_log.data(), dt_bias.data(),
                        src_ptr, dst_ptr, use_qk_l2norm);

                    std::vector<float> dst_vec(dst_ptr, dst_ptr + kStateElems);
                    check_true(std::memcmp(dst_vec.data(), full_snaps[accepted].data(), kStateBytes) == 0 &&
                               max_abs_diff(dst_vec, full_snaps[accepted]) == 0.0f,
                               "odd rollback 1-step recompute matches full snapshot bit-exact (0-ULP)");

                    // Source even snapshot and skipped odd snapshot remain intact.
                    const float* odd_ptr = pool.data() + std::size_t(slot_map[1 + accepted]) * kStateElems;
                    check_true(std::memcmp(src_ptr, full_snaps[accepted - 1].data(), kStateBytes) == 0,
                               "odd rollback leaves even source snapshot untouched");
                    check_true(std::memcmp(odd_ptr, poison_slot.data(), kStateBytes) == 0,
                               "odd rollback leaves odd snapshot slot untouched (poison intact)");

                    // Verify in-place aliasing (src_state == dst_state) is also bit-exact.
                    std::vector<float> inplace_state(src_ptr, src_ptr + kStateElems);
                    ref::recurrent_state_step_only(
                        conv_qkv[accepted].data(),
                        ba.data() + std::size_t(accepted) * gdn::kGdnBaDim,
                        a_log.data(), dt_bias.data(),
                        inplace_state.data(), inplace_state.data(), use_qk_l2norm);
                    check_true(std::memcmp(inplace_state.data(), full_snaps[accepted].data(), kStateBytes) == 0 &&
                               max_abs_diff(inplace_state, full_snaps[accepted]) == 0.0f,
                               "recurrent_state_step_only in-place aliasing matches full snapshot bit-exact");
                }
            }
        }
    }

    std::cout << "[PASS] test_stride2_snapshots_and_odd_rollback\n";
}

// Verify Zero-Snapshot (kZeroOutOfPlace) and 1-Midpoint (kMidpointOutOfPlace) out-of-place
// verify + O(1) slot-map swap + exact k-step FP32 rollback recompute across all steps,
// all accepted values, multi-round continuous bijections, and B=4 lanes with slot=-1.
void test_zero_and_midpoint_out_of_place_verify_and_rollback() {
    // 1. Midpoint step schedule verification.
    check_true(gdn::gdn_verify_midpoint_step(1) == -1, "steps=1 midpoint == -1");
    check_true(gdn::gdn_verify_midpoint_step(2) == -1, "steps=2 midpoint == -1");
    check_true(gdn::gdn_verify_midpoint_step(3) == 1, "steps=3 midpoint == 1");
    check_true(gdn::gdn_verify_midpoint_step(4) == 1, "steps=4 midpoint == 1");
    check_true(gdn::gdn_verify_midpoint_step(5) == 2, "steps=5 midpoint == 2");
    check_true(gdn::gdn_verify_midpoint_step(6) == 2, "steps=6 midpoint == 2");
    check_true(gdn::gdn_verify_midpoint_step(7) == 3, "steps=7 midpoint == 3");
    check_true(gdn::gdn_verify_midpoint_step(8) == 3, "steps=8 midpoint == 3");

    constexpr float kPoison = -913.75f;
    constexpr std::size_t kStateElems = gdn::kGdnRecurrentStateElems;
    constexpr std::size_t kStateBytes = gdn::kGdnRecurrentStateBytes;
    const std::vector<float> poison_slot(kStateElems, kPoison);

    auto check_bijection = [&](const std::vector<std::int32_t>& smap) {
        std::vector<int> seen(smap.size(), 0);
        for (std::int32_t v : smap) {
            check_true(v >= 0 && v < static_cast<std::int32_t>(smap.size()), "slot_map value in range");
            if (v >= 0 && v < static_cast<std::int32_t>(smap.size())) {
                ++seen[static_cast<std::size_t>(v)];
            }
        }
        for (int c : seen) check_true(c == 1, "slot_map remains an exact bijection");
    };

    // 2. Exhaustive single-round check across modes {ZeroOutOfPlace, MidpointOutOfPlace},
    //    steps {1, 2, 3, 4, 6, 8}, use_qk_l2norm {true, false}, and EVERY accepted in [0..steps-1].
    for (gdn::GdnVerifySnapshotMode mode :
         {gdn::GdnVerifySnapshotMode::kZeroOutOfPlace,
          gdn::GdnVerifySnapshotMode::kMidpointOutOfPlace}) {
        for (bool use_qk_l2norm : {true, false}) {
            for (int steps : {1, 2, 3, 4, 6, 8}) {
                std::mt19937 rng(20261226u + static_cast<unsigned>(
                    static_cast<int>(mode) * 1009 + steps * 31 + (use_qk_l2norm ? 1 : 0)));
                const auto conv_qkv = make_random_bf16(rng, std::size_t(steps) * gdn::kGdnConvDim, 0.35f);
                const auto ba = make_random_bf16(rng, std::size_t(steps) * gdn::kGdnBaDim, 0.7f);
                auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
                for (float& x : a_log) x = ref::bf16_round(x - 1.5f);
                const auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.25f);

                std::normal_distribution<float> st_dist(0.0f, 0.05f);
                std::vector<float> init_ssm(kStateElems);
                for (float& x : init_ssm) x = st_dist(rng);

                // Ground-truth sequential states H_0..H_{steps-1} and outputs.
                std::vector<std::vector<float>> seq_states(steps, std::vector<float>(kStateElems));
                std::vector<float> seq_out(std::size_t(steps) * gdn::kGdnVDim);
                std::vector<float> cur_ref = init_ssm;
                for (int t = 0; t < steps; ++t) {
                    ref::recurrent_decode_step(
                        conv_qkv.data() + std::size_t(t) * gdn::kGdnConvDim,
                        ba.data() + std::size_t(t) * gdn::kGdnBaDim,
                        a_log.data(), dt_bias.data(),
                        cur_ref.data(),
                        seq_out.data() + std::size_t(t) * gdn::kGdnVDim,
                        gdn::kGdnScale, use_qk_l2norm);
                    seq_states[t] = cur_ref;
                }

                // 4-slot pool (logical 0 = active, logical 1 = snap+0 [S_next],
                // logical 2 = snap+1 [S_mid], logical 3 = sentinel [must stay poisoned!]).
                const std::vector<std::int32_t> init_map = {2, 0, 3, 1};
                const int mid_step =
                    (mode == gdn::GdnVerifySnapshotMode::kMidpointOutOfPlace)
                        ? gdn::gdn_verify_midpoint_step(steps)
                        : -1;

                for (int accepted = 0; accepted < steps; ++accepted) {
                    std::vector<float> pool(4 * kStateElems, kPoison);
                    std::vector<std::int32_t> smap = init_map;
                    std::copy_n(init_ssm.data(), kStateElems,
                                pool.data() + std::size_t(smap[0]) * kStateElems);
                    std::vector<float> got_out(std::size_t(steps) * gdn::kGdnVDim, 0.0f);

                    ref::verify_and_rollback_out_of_place_seq(
                        conv_qkv.data(), ba.data(), a_log.data(), dt_bias.data(),
                        pool.data(), smap.data(),
                        /*active_logical=*/0, /*snap_base_logical=*/1,
                        steps, accepted, mode, got_out.data(),
                        gdn::kGdnScale, use_qk_l2norm);

                    check_bijection(smap);
                    check_true(std::memcmp(got_out.data(), seq_out.data(),
                                           seq_out.size() * sizeof(float)) == 0,
                               "out-of-place verify outputs 0-ULP bit-exact vs sequential");

                    const float* act_ptr = pool.data() + std::size_t(smap[0]) * kStateElems;
                    check_true(std::memcmp(act_ptr, seq_states[accepted].data(), kStateBytes) == 0,
                               "out-of-place post-rollback active state 0-ULP bit-exact vs sequential");

                    // Sentinel slot logical 3 must NEVER be touched!
                    const float* sent_ptr = pool.data() + std::size_t(smap[3]) * kStateElems;
                    check_true(std::memcmp(sent_ptr, poison_slot.data(), kStateBytes) == 0,
                               "out-of-place verify never touches unused sentinel slot");

                    // In kZeroOutOfPlace, snap+1 (logical 2) must NEVER be touched (ZERO snapshots)!
                    if (mode == gdn::GdnVerifySnapshotMode::kZeroOutOfPlace || mid_step < 0) {
                        const float* mid_ptr = pool.data() + std::size_t(smap[2]) * kStateElems;
                        check_true(std::memcmp(mid_ptr, poison_slot.data(), kStateBytes) == 0,
                                   "kZeroOutOfPlace never writes midpoint slot (ZERO intermediate snapshots)");
                    }

                    // On full accept (accepted == steps - 1): L_act swapped with snap+0, so snap+0
                    // now points to untouched pre-verify H_{-1}!
                    if (accepted == steps - 1) {
                        const float* old_act_ptr = pool.data() + std::size_t(smap[1]) * kStateElems;
                        check_true(std::memcmp(old_act_ptr, init_ssm.data(), kStateBytes) == 0,
                                   "full accept O(1) swap preserves untouched H_{-1} in old slot");
                    }
                }
            }
        }
    }

    // 3. Multi-round continuous simulation (12 rounds x steps=8, B=4 lanes with 1 inactive lane)
    //    verifying slot-map bijection and 0-ULP FP32 state across both ZeroOutOfPlace and MidpointOutOfPlace.
    for (gdn::GdnVerifySnapshotMode mode :
         {gdn::GdnVerifySnapshotMode::kZeroOutOfPlace,
          gdn::GdnVerifySnapshotMode::kMidpointOutOfPlace}) {
        constexpr int kB = 4;
        constexpr int kSteps = 8;
        constexpr int kRounds = 12;
        constexpr int kSnapBase = 4;
        constexpr int kSnapStride = 2;
        constexpr int kTotalSlots = kSnapBase + kB * kSnapStride; // 12 slots

        std::mt19937 rng(987654u + static_cast<unsigned>(mode));
        auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : a_log) x = ref::bf16_round(x - 1.5f);
        const auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.25f);
        std::normal_distribution<float> st_dist(0.0f, 0.05f);

        std::vector<std::int32_t> smap(kTotalSlots);
        for (int i = 0; i < kTotalSlots; ++i) smap[i] = (i * 5 + 3) % kTotalSlots; // non-identity bijection
        check_bijection(smap);

        std::vector<float> pool(std::size_t(kTotalSlots) * kStateElems, kPoison);
        std::vector<std::vector<float>> seq_ref(kB, std::vector<float>(kStateElems, 0.0f));
        const std::array<std::int32_t, kB> state_idx = {0, 1, -1, 3}; // lane 2 inactive!

        for (int b = 0; b < kB; ++b) {
            if (state_idx[b] < 0) continue;
            for (float& x : seq_ref[b]) x = st_dist(rng);
            std::copy_n(seq_ref[b].data(), kStateElems,
                        pool.data() + std::size_t(smap[state_idx[b]]) * kStateElems);
        }

        const int acc_pattern[kRounds] = {7, 0, 3, 2, 6, 7, 1, 4, 5, 3, 7, 0};
        for (int r = 0; r < kRounds; ++r) {
            for (int b = 0; b < kB; ++b) {
                if (state_idx[b] < 0) continue;
                const auto qkv = make_random_bf16(rng, std::size_t(kSteps) * gdn::kGdnConvDim, 0.3f);
                const auto ba = make_random_bf16(rng, std::size_t(kSteps) * gdn::kGdnBaDim, 0.6f);
                const int accepted = acc_pattern[(r + b) % kRounds];

                ref::verify_and_rollback_out_of_place_seq(
                    qkv.data(), ba.data(), a_log.data(), dt_bias.data(),
                    pool.data(), smap.data(),
                    state_idx[b], kSnapBase + b * kSnapStride,
                    kSteps, accepted, mode, nullptr,
                    gdn::kGdnScale, /*use_qk_l2norm=*/true);

                for (int t = 0; t <= accepted; ++t) {
                    ref::recurrent_state_step_only(
                        qkv.data() + std::size_t(t) * gdn::kGdnConvDim,
                        ba.data() + std::size_t(t) * gdn::kGdnBaDim,
                        a_log.data(), dt_bias.data(),
                        seq_ref[b].data(), seq_ref[b].data(), /*use_qk_l2norm=*/true);
                }

                const float* act_ptr = pool.data() + std::size_t(smap[state_idx[b]]) * kStateElems;
                check_true(std::memcmp(act_ptr, seq_ref[b].data(), kStateBytes) == 0,
                           "multi-round out-of-place verify+rollback 0-ULP bit-exact vs sequential");
            }
            check_bijection(smap);
            // Inactive lane 2's logical slot (2) stays untouched poison.
            const float* dead_ptr = pool.data() + std::size_t(smap[2]) * kStateElems;
            check_true(std::memcmp(dead_ptr, poison_slot.data(), kStateBytes) == 0,
                       "multi-round inactive lane slot remains untouched");
        }
    }

    std::cout << "[PASS] test_zero_and_midpoint_out_of_place_verify_and_rollback\n";
}

// Verifies fused L2-staging RMSNorm*sigmoid(z) epilogue inside CP fixup:
// 1) For both Splits=5 ({26,26,26,26,24}) and Splits=4 ({32,32,32,32}), all V-splits
//    write disjoint out_core_staging columns and exactly the last split triggers
//    RMSNorm * sigmoid(z) per (chunk, head) -> 0-ULP bit-exact to unfused
//    cp_fixup + out_rmsnorm_gate for both packed QKVZ (z_row_stride=kGdnQkvzDim)
//    and dense Z (z_row_stride=kGdnVDim).
// 2) Matches gdn_ref::chunked_prefill_cp_seq + out_rmsnorm_gate across multi-chunk
//    L=135 (64+64+7 tail).
void test_cp_prefill_fused_norm_equivalence() {
    std::mt19937 rng(20261225);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int kL = 135; // 3 chunks: 64 + 64 + 7 tail
    constexpr int kChunks = (kL + gdn::kGdnChunkSize - 1) / gdn::kGdnChunkSize;

    std::vector<float> q(std::size_t(kL) * gdn::kGdnQDim);
    std::vector<float> k(std::size_t(kL) * gdn::kGdnKDim);
    auto v = make_random_bf16(rng, std::size_t(kL) * gdn::kGdnVDim, 0.25f);
    auto qkvz = make_random_bf16(rng, std::size_t(kL) * gdn::kGdnQkvzDim, 0.9f);
    auto nw = make_random_bf16(rng, gdn::kGdnHeadDim, 0.2f);
    for (float& x : nw) x = ref::bf16_round(x + 1.0f);
    auto init_s = make_random_bf16(rng, gdn::kGdnRecurrentStateElems, 0.04f);

    for (int t = 0; t < kL; ++t) {
        for (int h = 0; h < gdn::kGdnNumQHeads; ++h) {
            float qsq = 0.0f, ksq = 0.0f;
            float* qp = q.data() + (std::size_t(t) * gdn::kGdnNumQHeads + h) * gdn::kGdnHeadDim;
            float* kp = k.data() + (std::size_t(t) * gdn::kGdnNumKHeads + h) * gdn::kGdnHeadDim;
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                qp[d] = nd(rng);
                kp[d] = nd(rng);
                qsq += qp[d] * qp[d];
                ksq += kp[d] * kp[d];
            }
            const float qi = 1.0f / std::sqrt(qsq + gdn::kGdnL2Eps);
            const float ki = 1.0f / std::sqrt(ksq + gdn::kGdnL2Eps);
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                qp[d] = ref::bf16_round(qp[d] * qi);
                kp[d] = ref::bf16_round(kp[d] * ki);
            }
        }
    }
    std::uniform_real_distribution<float> gd(0.85f, 0.99f), bd(0.1f, 0.8f);
    std::vector<float> g(std::size_t(kL) * gdn::kGdnNumVHeads);
    std::vector<float> beta(std::size_t(kL) * gdn::kGdnNumVHeads);
    for (float& x : g) x = gd(rng);
    for (float& x : beta) x = bd(rng);

    std::vector<std::int32_t> cu = {0, kL};
    std::vector<std::int32_t> co = {0, kChunks};
    std::vector<float> cp_g, cp_dh, cp_qeff, cp_olocal;
    build_cp_local_intermediates(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                 cu, co, cp_g, cp_dh, cp_qeff, cp_olocal);

    const std::int32_t slot = 0;
    const bool has_init = true;
    std::vector<float> unfused_core(std::size_t(kL) * gdn::kGdnVDim, 0.0f);
    std::vector<float> unfused_state(gdn::kGdnRecurrentStateElems, 0.0f);
    cp_fixup_vtiled_cpu(cp_g.data(), cp_dh.data(), cp_qeff.data(), cp_olocal.data(),
                        init_s.data(), unfused_state.data(),
                        cu.data(), co.data(), &slot, &has_init, 1,
                        unfused_core.data(), nullptr,
                        static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));

    // Unfused reference: out_rmsnorm_gate with z sliced from packed QKVZ (z_row_stride = kGdnQkvzDim).
    std::vector<float> unfused_gated(std::size_t(kL) * gdn::kGdnVDim, 0.0f);
    ref::out_rmsnorm_gate(
        unfused_core.data(), qkvz.data() + gdn::kGdnConvDim, nw.data(),
        unfused_gated.data(), kL, gdn::kGdnQkvzDim, gdn::kGdnNormEps);

    // Simulate V-split staging + atomic done_count trigger for both Splits=5 and Splits=4.
    for (int splits : {5, 4}) {
        std::vector<float> staging(std::size_t(kL) * gdn::kGdnVDim, -777.0f);
        std::vector<float> fused_gated(std::size_t(kL) * gdn::kGdnVDim, -888.0f);
        std::vector<std::int32_t> done_count(std::size_t(kChunks) * gdn::kGdnNumVHeads, 0);
        std::vector<int> trigger_count(std::size_t(kChunks) * gdn::kGdnNumVHeads, 0);

        for (int ch = 0; ch < kChunks; ++ch) {
            const int tok_base = ch * gdn::kGdnChunkSize;
            const int c_len = std::min(gdn::kGdnChunkSize, kL - tok_base);
            for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
                for (int sp = 0; sp < splits; ++sp) {
                    const int v_base = (splits == 5) ? ((sp < 4) ? sp * 26 : 104) : (sp * 32);
                    const int v_len = (splits == 5) ? ((sp < 4) ? 26 : 24) : 32;
                    for (int t = 0; t < c_len; ++t) {
                        const std::size_t base =
                            (std::size_t(tok_base + t) * gdn::kGdnNumVHeads + h_v) * gdn::kGdnHeadDim + v_base;
                        std::copy_n(unfused_core.data() + base, v_len, staging.data() + base);
                    }
                    const std::size_t dc_idx = std::size_t(ch) * gdn::kGdnNumVHeads + h_v;
                    const std::int32_t prev = done_count[dc_idx]++;
                    if (prev == splits - 1) {
                        trigger_count[dc_idx]++;
                        for (int t = 0; t < c_len; ++t) {
                            const int tok = tok_base + t;
                            const float* cp = staging.data() +
                                (std::size_t(tok) * gdn::kGdnNumVHeads + h_v) * gdn::kGdnHeadDim;
                            const float* zp = qkvz.data() + std::size_t(tok) * gdn::kGdnQkvzDim +
                                gdn::kGdnConvDim + h_v * gdn::kGdnHeadDim;
                            float* op = fused_gated.data() +
                                (std::size_t(tok) * gdn::kGdnNumVHeads + h_v) * gdn::kGdnHeadDim;
                            float sq = 0.0f;
                            for (int d = 0; d < gdn::kGdnHeadDim; ++d) sq += cp[d] * cp[d];
                            const float inv = 1.0f / std::sqrt(sq / float(gdn::kGdnHeadDim) + gdn::kGdnNormEps);
                            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                                op[d] = ref::bf16_round(cp[d] * inv * nw[d] * ref::sigmoid(zp[d]));
                            }
                        }
                    }
                }
            }
        }
        for (int tc : trigger_count) {
            check_true(tc == 1, "fused_norm epilogue triggered exactly once per (chunk, head)");
        }
        check_true(std::memcmp(fused_gated.data(), unfused_gated.data(),
                               fused_gated.size() * sizeof(float)) == 0,
                   "fused CP prefill norm 0-ULP bit-exact vs unfused CP + out_rmsnorm_gate");
    }

    // Also verify end-to-end vs gdn_ref::chunked_prefill_cp_seq + out_rmsnorm_gate.
    std::vector<float> ref_core(std::size_t(kL) * gdn::kGdnVDim);
    std::vector<float> ref_state(gdn::kGdnRecurrentStateElems);
    ref::chunked_prefill_cp_seq(q.data(), k.data(), v.data(), g.data(), beta.data(),
                                init_s.data(), kL, ref_core.data(), ref_state.data(), gdn::kGdnScale);
    std::vector<float> ref_gated(std::size_t(kL) * gdn::kGdnVDim);
    ref::out_rmsnorm_gate(ref_core.data(), qkvz.data() + gdn::kGdnConvDim, nw.data(),
                          ref_gated.data(), kL, gdn::kGdnQkvzDim, gdn::kGdnNormEps);
    check_true(max_abs_diff(unfused_state, ref_state) < 1e-5f,
               "CP prefill fused-norm FP32 state matches chunked_prefill_cp_seq");
    check_true(max_abs_diff(unfused_gated, ref_gated) < 2e-2f,
               "CP prefill fused-norm BF16 gated output matches chunked_prefill_cp_seq + norm");

    std::cout << "[PASS] test_cp_prefill_fused_norm_equivalence\n";
}

// CPU unit tests for stripe planning and fused conv+SSM+norm:
// 1) Exhaustive verification of gdn_conv1d_prefill_stripes(num_seqs, total_tokens_hint)
//    including default/non-positive hints, warm-prefix short suffixes, multi-seq, and bounds/monotonicity.
// 2) Single-kernel fused conv1d + recurrent + out_rmsnorm_gate CPU equivalence:
//    - Disjoint conv_slot != ssm_slot
//    - Contiguous [slot, 8192, 3] and transposed [slot, 3, 8192] conv_state layouts
//    - Inactive lane (slot < 0) isolation
//    - Multi-step (4-step) autoregressive rollouts
void test_stripe_clamp_and_fused_conv_ssm_norm_cpu() {
    // 1) Compile-time & runtime stripe planner checks.
    static_assert(gdn::gdn_conv1d_prefill_stripes(1, 0) == 256);
    static_assert(gdn::gdn_conv1d_prefill_stripes(1, 1) == 1);
    static_assert(gdn::gdn_conv1d_prefill_stripes(1, 16) == 1);
    static_assert(gdn::gdn_conv1d_prefill_stripes(1, 17) == 2);
    static_assert(gdn::gdn_conv1d_prefill_stripes(1, 64) == 4);
    static_assert(gdn::gdn_conv1d_prefill_stripes(8, 4096) == 32);

    // Non-positive hints return default max stripes per num_seqs.
    const std::array<std::pair<int, int>, 5> default_cases = {{
        {1, 256}, {2, 128}, {3, 64}, {4, 64}, {8, 32},
    }};
    for (int hint : {0, -1, -64, -1024}) {
        for (const auto& [ns, expected] : default_cases) {
            check_true(gdn::gdn_conv1d_prefill_stripes(ns, hint) == expected,
                       "gdn_conv1d_prefill_stripes default for hint <= 0");
        }
    }

    // Warm-prefix short suffixes & multi-seq exact cases.
    struct StripeCase { int ns; int hint; int expected; };
    const std::array<StripeCase, 15> exact_cases = {{
        {1, 1, 1}, {1, 16, 1}, {1, 17, 2}, {1, 63, 4}, {1, 64, 4},
        {1, 4096, 256}, {1, 131072, 256},
        {2, 32, 1}, {2, 64, 2}, {2, 4096, 128},
        {4, 64, 1}, {4, 128, 2}, {4, 4096, 64},
        {8, 64, 1}, {8, 4096, 32},
    }};
    for (const auto& tc : exact_cases) {
        const int got = gdn::gdn_conv1d_prefill_stripes(tc.ns, tc.hint);
        if (got != tc.expected) {
            std::cerr << "[FAIL] gdn_conv1d_prefill_stripes(" << tc.ns << ", " << tc.hint
                      << ") = " << got << " != " << tc.expected << "\n";
            ++g_failures;
        }
    }

    // Bounds & monotonicity sweep across num_seqs and token hints.
    const std::array<int, 7> sweep_seqs = {1, 2, 3, 4, 5, 8, 16};
    const std::array<int, 17> sweep_hints = {
        1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 1024, 4096, 131072};
    for (int ns : sweep_seqs) {
        const int max_s = gdn::gdn_conv1d_prefill_stripes(ns, 0);
        int prev = 0;
        for (int hint : sweep_hints) {
            const int got = gdn::gdn_conv1d_prefill_stripes(ns, hint);
            check_true(got >= 1 && got <= max_s, "stripes clamped to [1, max_s]");
            check_true(got >= prev, "stripes monotonic non-decreasing in total_tokens_hint");
            prev = got;
        }
    }

    // 2) Fused conv1d + recurrent + out_rmsnorm_gate single-step CPU equivalence.
    auto fused_conv_ssm_norm_step = [](
        const float* qkvz_row,
        const float* ba_row,
        const float* conv_weight,
        const float* a_log,
        const float* dt_bias,
        const float* norm_weight,
        float* conv_pool,
        float* ssm_pool,
        std::int32_t conv_slot,
        std::int32_t ssm_slot,
        std::int64_t ch_stride,
        std::int64_t tap_stride,
        float* out_gated_row,
        float scale,
        float eps,
        bool use_qk_l2norm) {
        if (conv_slot < 0 || ssm_slot < 0) return;

        float* cs = conv_pool + std::size_t(conv_slot) * gdn::kGdnConvStateElems;
        std::array<float, gdn::kGdnConvDim> mixed{};
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            const std::int64_t base = std::int64_t(c) * ch_stride;
            const float h0 = cs[base + 0 * tap_stride];
            const float h1 = cs[base + 1 * tap_stride];
            const float h2 = cs[base + 2 * tap_stride];
            const float x = qkvz_row[c];
            const float w0 = conv_weight[c * 4 + 0];
            const float w1 = conv_weight[c * 4 + 1];
            const float w2 = conv_weight[c * 4 + 2];
            const float w3 = conv_weight[c * 4 + 3];
            const float acc = ref::bf16_round(h0 * w0) + ref::bf16_round(h1 * w1) +
                              ref::bf16_round(h2 * w2) + ref::bf16_round(x * w3);
            mixed[c] = ref::bf16_round(ref::silu(acc));
            cs[base + 0 * tap_stride] = h1;
            cs[base + 1 * tap_stride] = h2;
            cs[base + 2 * tap_stride] = x;
        }

        const float* z_row = qkvz_row + gdn::kGdnConvDim;
        float* ssm = ssm_pool + std::size_t(ssm_slot) * gdn::kGdnRecurrentStateElems;
        std::array<float, gdn::kGdnHeadDim> q{};
        std::array<float, gdn::kGdnHeadDim> k{};
        std::array<float, gdn::kGdnHeadDim> core{};
        for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
            const int h_qk = h_v / gdn::kGdnGroupRatio;
            const float* q_src = mixed.data() + h_qk * gdn::kGdnHeadDim;
            const float* k_src = mixed.data() + gdn::kGdnQDim + h_qk * gdn::kGdnHeadDim;
            const float* v_src = mixed.data() + gdn::kGdnQDim + gdn::kGdnKDim + h_v * gdn::kGdnHeadDim;
            float q_sq = 0.0f, k_sq = 0.0f;
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                q[d] = q_src[d];
                k[d] = k_src[d];
                q_sq += q[d] * q[d];
                k_sq += k[d] * k[d];
            }
            const float q_inv = use_qk_l2norm ? (1.0f / std::sqrt(q_sq + gdn::kGdnL2Eps)) : 1.0f;
            const float k_inv = use_qk_l2norm ? (1.0f / std::sqrt(k_sq + gdn::kGdnL2Eps)) : 1.0f;
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                q[d] = q[d] * q_inv * scale;
                k[d] = k[d] * k_inv;
            }
            float decay = 0.0f, beta = 0.0f;
            ref::compute_g_beta(
                ba_row[gdn::kGdnNumVHeads + h_v], ba_row[h_v],
                a_log[h_v], dt_bias[h_v], decay, beta);
            float* h_mat = ssm + std::size_t(h_v) * gdn::kGdnHeadDim * gdn::kGdnHeadDim;
            float sq = 0.0f;
            for (int v = 0; v < gdn::kGdnHeadDim; ++v) {
                float* row = h_mat + std::size_t(v) * gdn::kGdnHeadDim;
                float kv_mem = 0.0f;
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    row[d] *= decay;
                    kv_mem += row[d] * k[d];
                }
                const float delta = (v_src[v] - kv_mem) * beta;
                float out_v = 0.0f;
                for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                    row[d] += delta * k[d];
                    out_v += row[d] * q[d];
                }
                core[v] = out_v;
                sq += out_v * out_v;
            }
            const float inv = 1.0f / std::sqrt(sq / static_cast<float>(gdn::kGdnHeadDim) + eps);
            const float* z_h = z_row + h_v * gdn::kGdnHeadDim;
            float* o_h = out_gated_row + h_v * gdn::kGdnHeadDim;
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                o_h[d] = ref::bf16_round(core[d] * inv * norm_weight[d] * ref::sigmoid(z_h[d]));
            }
        }
    };

    constexpr int kB = 4;
    constexpr int kSlots = 4;
    constexpr int kSteps = 4;
    constexpr float kPoison = -98765.0f;
    // Disjoint logical conv vs physical ssm slots; lane 2 inactive (-1).
    const std::array<std::int32_t, kB> conv_idx = {2, 0, -1, 3};
    const std::array<std::int32_t, kB> ssm_idx = {1, 3, -1, 0};

    std::mt19937 rng(20260303u);
    std::normal_distribution<float> st_dist(0.0f, 0.04f);
    const auto conv_w = make_random_bf16(rng, std::size_t(gdn::kGdnConvDim) * 4, 0.25f);
    auto a_log = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.5f);
    for (float& x : a_log) x = ref::bf16_round(x - 1.5f);
    const auto dt_bias = make_random_bf16(rng, gdn::kGdnNumVHeads, 0.2f);
    auto norm_w = make_random_bf16(rng, gdn::kGdnHeadDim, 0.2f);
    for (float& x : norm_w) x = ref::bf16_round(x + 1.0f);

    const auto qkvz_steps = make_random_bf16(rng, std::size_t(kSteps) * kB * gdn::kGdnQkvzDim, 0.4f);
    const auto ba_steps = make_random_bf16(rng, std::size_t(kSteps) * kB * gdn::kGdnBaDim, 0.7f);

    std::vector<float> cs_init_contig(std::size_t(kSlots) * gdn::kGdnConvStateElems, kPoison);
    std::vector<float> ssm_init(std::size_t(kSlots) * gdn::kGdnRecurrentStateElems, kPoison);
    for (int b = 0; b < kB; ++b) {
        if (conv_idx[b] >= 0) {
            const auto r = make_random_bf16(rng, gdn::kGdnConvStateElems, 0.2f);
            std::copy_n(r.data(), gdn::kGdnConvStateElems,
                        cs_init_contig.data() + std::size_t(conv_idx[b]) * gdn::kGdnConvStateElems);
        }
        if (ssm_idx[b] >= 0) {
            float* dst = ssm_init.data() + std::size_t(ssm_idx[b]) * gdn::kGdnRecurrentStateElems;
            for (std::size_t i = 0; i < gdn::kGdnRecurrentStateElems; ++i) dst[i] = st_dist(rng);
        }
    }

    // Unfused baseline: ref::conv1d_step + ref::recurrent_decode_step + ref::out_rmsnorm_gate
    std::vector<float> ref_cs = cs_init_contig;
    std::vector<float> ref_ssm = ssm_init;
    std::vector<float> ref_out(std::size_t(kSteps) * kB * gdn::kGdnVDim, kPoison);
    std::vector<float> ref_mixed(gdn::kGdnConvDim);
    std::vector<float> ref_core(gdn::kGdnVDim);

    // Fused contiguous [slot, 8192, 3]
    std::vector<float> fus_cs_c = cs_init_contig;
    std::vector<float> fus_ssm_c = ssm_init;
    std::vector<float> fus_out_c(std::size_t(kSteps) * kB * gdn::kGdnVDim, kPoison);

    // Fused transposed [slot, 3, 8192]
    std::vector<float> fus_cs_t(std::size_t(kSlots) * gdn::kGdnConvStateElems, kPoison);
    for (int s = 0; s < kSlots; ++s) {
        const float* src = cs_init_contig.data() + std::size_t(s) * gdn::kGdnConvStateElems;
        float* dst = fus_cs_t.data() + std::size_t(s) * gdn::kGdnConvStateElems;
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            for (int tap = 0; tap < gdn::kGdnConvHist; ++tap) {
                dst[std::size_t(tap) * gdn::kGdnConvDim + c] = src[std::size_t(c) * gdn::kGdnConvHist + tap];
            }
        }
    }
    std::vector<float> fus_ssm_t = ssm_init;
    std::vector<float> fus_out_t(std::size_t(kSteps) * kB * gdn::kGdnVDim, kPoison);

    for (int t = 0; t < kSteps; ++t) {
        for (int b = 0; b < kB; ++b) {
            const float* qkvz_row = qkvz_steps.data() + (std::size_t(t) * kB + b) * gdn::kGdnQkvzDim;
            const float* ba_row = ba_steps.data() + (std::size_t(t) * kB + b) * gdn::kGdnBaDim;
            float* ref_o_row = ref_out.data() + (std::size_t(t) * kB + b) * gdn::kGdnVDim;
            float* fus_oc_row = fus_out_c.data() + (std::size_t(t) * kB + b) * gdn::kGdnVDim;
            float* fus_ot_row = fus_out_t.data() + (std::size_t(t) * kB + b) * gdn::kGdnVDim;

            if (conv_idx[b] >= 0 && ssm_idx[b] >= 0) {
                ref::conv1d_step(
                    qkvz_row,
                    ref_cs.data() + std::size_t(conv_idx[b]) * gdn::kGdnConvStateElems,
                    conv_w.data(), ref_mixed.data(), /*prefill=*/false);
                ref::recurrent_decode_step(
                    ref_mixed.data(), ba_row, a_log.data(), dt_bias.data(),
                    ref_ssm.data() + std::size_t(ssm_idx[b]) * gdn::kGdnRecurrentStateElems,
                    ref_core.data(), gdn::kGdnScale, /*use_qk_l2norm=*/true);
                ref::out_rmsnorm_gate(
                    ref_core.data(), qkvz_row + gdn::kGdnConvDim, norm_w.data(),
                    ref_o_row, 1, gdn::kGdnQkvzDim, gdn::kGdnNormEps);
            }

            fused_conv_ssm_norm_step(
                qkvz_row, ba_row, conv_w.data(), a_log.data(), dt_bias.data(), norm_w.data(),
                fus_cs_c.data(), fus_ssm_c.data(), conv_idx[b], ssm_idx[b],
                gdn::kGdnConvHist, 1, fus_oc_row, gdn::kGdnScale, gdn::kGdnNormEps, true);
            fused_conv_ssm_norm_step(
                qkvz_row, ba_row, conv_w.data(), a_log.data(), dt_bias.data(), norm_w.data(),
                fus_cs_t.data(), fus_ssm_t.data(), conv_idx[b], ssm_idx[b],
                1, gdn::kGdnConvDim, fus_ot_row, gdn::kGdnScale, gdn::kGdnNormEps, true);

            if (conv_idx[b] < 0 || ssm_idx[b] < 0) {
                for (int d = 0; d < gdn::kGdnVDim; ++d) {
                    check_true(fus_oc_row[d] == kPoison && fus_ot_row[d] == kPoison,
                               "inactive lane output remains untouched");
                }
            }
        }
    }

    // Conv state & SSM state: 0-ULP bit-exact vs unfused across all 4 steps!
    check_true(std::memcmp(fus_cs_c.data(), ref_cs.data(), ref_cs.size() * sizeof(float)) == 0,
               "fused contig conv_state 0-ULP bit-exact vs ref::conv1d_step");
    check_true(std::memcmp(fus_ssm_c.data(), ref_ssm.data(), ref_ssm.size() * sizeof(float)) == 0,
               "fused contig ssm_state 0-ULP bit-exact vs ref::recurrent_decode_step");
    check_true(std::memcmp(fus_ssm_t.data(), fus_ssm_c.data(), fus_ssm_c.size() * sizeof(float)) == 0,
               "fused transposed ssm_state 0-ULP bit-exact vs contiguous");
    check_true(std::memcmp(fus_out_t.data(), fus_out_c.data(), fus_out_c.size() * sizeof(float)) == 0,
               "fused transposed out_gated 0-ULP bit-exact vs contiguous");

    // Verify transposed conv_state matches contiguous logically across every slot (incl. untouched poison slot 1!).
    for (int s = 0; s < kSlots; ++s) {
        const float* ref_s = ref_cs.data() + std::size_t(s) * gdn::kGdnConvStateElems;
        const float* tr_s = fus_cs_t.data() + std::size_t(s) * gdn::kGdnConvStateElems;
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            for (int tap = 0; tap < gdn::kGdnConvHist; ++tap) {
                check_true(tr_s[std::size_t(tap) * gdn::kGdnConvDim + c] ==
                               ref_s[std::size_t(c) * gdn::kGdnConvHist + tap],
                           "transposed conv_state exact match vs contiguous");
            }
        }
    }

    // Verify untouched sentinel slots: conv slot 1 and ssm slot 2 never modified.
    for (std::size_t i = 0; i < gdn::kGdnConvStateElems; ++i) {
        check_true(fus_cs_c[std::size_t(1) * gdn::kGdnConvStateElems + i] == kPoison,
                   "unused conv slot 1 untouched");
    }
    for (std::size_t i = 0; i < gdn::kGdnRecurrentStateElems; ++i) {
        check_true(fus_ssm_c[std::size_t(2) * gdn::kGdnRecurrentStateElems + i] == kPoison,
                   "unused ssm slot 2 untouched");
    }

    // Fused out_gated uses FP32 core before RMSNorm; ref::recurrent_decode_step rounds core to BF16.
    const float out_err = max_abs_diff(fus_out_c, ref_out);
    check_true(out_err < 2e-2f,
               "fused out_gated matches unfused BF16-core ref within BF16 tolerance");

    std::cout << "[PASS] test_stripe_clamp_and_fused_conv_ssm_norm_cpu"
              << " (out_vs_bf16core_max=" << out_err << ")\n";
}

} // namespace

int main() {
    test_constants_and_layer_map();
    test_bf16_rne();
    test_gate_g_beta_math();
    test_conv1d_state_shift_and_norm();
    test_recurrent_vs_chunked_prefill();
    test_chunked_prefill_continuation();
    test_out_rmsnorm_gate();
    test_cp_fixup_vtiled();
    test_conv1d_prefill_multistripe();
    test_cp_chunk_local_tiled();
    test_bf16_unpack_triangular_inverse_and_async_slots();
    test_stride2_snapshots_and_odd_rollback();
    test_zero_and_midpoint_out_of_place_verify_and_rollback();
    test_cp_prefill_fused_norm_equivalence();
    test_stripe_clamp_and_fused_conv_ssm_norm_cpu();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s)\n";
        return 1;
    }
    std::cout << "ALL ENGINE_GDN_TEST CHECKS PASSED\n";
    return 0;
}
