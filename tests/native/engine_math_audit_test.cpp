// Q4Engine 纯 CPU 数学核对与审计回归测试套件。
// 使用相同的确定性 LCG 输入，将 C++ 主机端参考实现直接与 Python 计算的基准输出
// (q4engine/reference/{hc,ple,gdn,qsa,moe,sampling}.py) 进行比较，
// 并包含针对 ArenaPlanner/ArenaScope、safetensors 文件头解析的异常边界健壮性审查，
// 以及数值红线不变量检查（FP8 E4M3 128x128 + FP32 scale_inv、严格 FP32 累加、
// GDN IEEE FP32 递归、QSA NVFP4 + FP8 索引器）。
//
// Build/run with CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
// Split cleanly across translation parts via Q4_AUDIT_PART_{CORE,QSA,ENGINE} to
// avoid header symbol collisions without modifying any production header.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace audit_util {

inline int g_checks = 0;
inline int g_failures = 0;

inline void check(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define AUDIT_CHECK(expr) ::audit_util::check((expr), #expr, __LINE__)

template <class Ex, class Fn>
inline bool throws_ex(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const Ex&) {
        return true;
    } catch (...) {
        return false;
    }
}

#define AUDIT_THROWS(Ex, expr) \
    ::audit_util::check(::audit_util::throws_ex<Ex>([&]() { expr; }), "throws<" #Ex ">(" #expr ")", __LINE__)

// Identical deterministic LCG used to generate Python golden vectors.
struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed) : state(seed) {}
    float next_f32(float lo, float hi) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(state >> 40) / static_cast<double>(1ULL << 24);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

inline uint16_t f32_to_bf16_u16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_u16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline std::vector<uint16_t> lcg_bf16(uint64_t seed, size_t n, float lo, float hi) {
    Lcg rng(seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = f32_to_bf16_u16(rng.next_f32(lo, hi));
    }
    return out;
}

inline std::vector<float> lcg_f32(uint64_t seed, size_t n, float lo, float hi) {
    Lcg rng(seed);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = rng.next_f32(lo, hi);
    }
    return out;
}

inline uint64_t fnv1a_u16(const uint16_t* data, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < count * 2; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fnv1a_u8(const uint8_t* data, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < count; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool approx_eq(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol * (1.0f + std::fabs(b));
}

} // namespace audit_util

#if defined(Q4_AUDIT_PART_CORE)

#define Q4_GDN_CPU_ONLY 1
#include "engine/ops/gemm.hpp"
#include "engine/models/qwen4/gdn.hpp"
#include "engine/models/qwen4/hc.hpp"
#include "engine/models/qwen4/moe.hpp"
#include "engine/ops/sampler.hpp"

void run_audit_core() {
    using namespace q4::engine;
    using namespace audit_util;

    // ------------------------------------------------------------------------
    // 1. Hyper-Connection (hc.hpp vs q4engine/reference/hc.py)
    // ------------------------------------------------------------------------
    {
        auto res = lcg_bf16(101, 2 * 8192, -1.5f, 1.5f);
        auto routed = lcg_bf16(102, 2 * 2048, -1.5f, 1.5f);
        auto shared = lcg_bf16(103, 2 * 2048, -1.5f, 1.5f);
        auto sg = lcg_bf16(104, 2, -3.0f, 3.0f);
        auto inj = lcg_bf16(105, 2 * 4, -3.0f, 3.0f);
        auto hc_w = lcg_bf16(106, 8192, -0.5f, 0.5f);
        std::vector<uint16_t> comb(2 * 8192), nrm(2 * 8192);
        hc_combine_norm_cpu(res, routed, shared, sg, inj, hc_w, comb, nrm, 2);

        const uint16_t exp_comb[8] = {0x3f74, 0xbf93, 0x3fc2, 0x3e7a, 0x3fef, 0xbf38, 0xbe42, 0xbf8a};
        const uint16_t exp_norm[8] = {0x3f4d, 0xbf30, 0x3f3d, 0x3e2f, 0x3f3c, 0xbeb3, 0xbe01, 0xbf55};
        for (int i = 0; i < 8; ++i) {
            AUDIT_CHECK(comb[i] == exp_comb[i]);
            AUDIT_CHECK(nrm[i] == exp_norm[i]);
        }

        float comb_sum = 0.0f, norm_sum = 0.0f;
        for (size_t i = 0; i < comb.size(); ++i) {
            comb_sum += bf16_u16_to_f32(comb[i]);
            norm_sum += bf16_u16_to_f32(nrm[i]);
        }
        AUDIT_CHECK(approx_eq(comb_sum, 7.95823669e+00f, 1e-4f));
        AUDIT_CHECK(approx_eq(norm_sum, 6.22937775e+01f, 1e-4f));

        auto low_in = lcg_bf16(107, 2 * 256, -6.0f, 6.0f);
        std::vector<uint16_t> low_out(2 * 256);
        hc_silu_cpu(low_in, low_out, 2);
        AUDIT_CHECK(fnv1a_u16(low_out.data(), low_out.size()) == 0xdb7e62f4d9a3b373ULL);

        auto gate = lcg_bf16(108, 2 * 8192, -3.0f, 3.0f);
        std::vector<uint16_t> mix(2 * 2048);
        hc_gate_mix_cpu(nrm, gate, mix, 2);
        const uint16_t exp_mix[8] = {0xbe61, 0xbe0a, 0x3de6, 0xbd9e, 0x3e44, 0xbe56, 0x3e8c, 0x3d83};
        for (int i = 0; i < 8; ++i) {
            AUDIT_CHECK(mix[i] == exp_mix[i]);
        }
    }

    // ------------------------------------------------------------------------
    // 2. Layer-1 PLE Gate + Dilated Conv (hc.hpp vs q4engine/reference/ple.py)
    // ------------------------------------------------------------------------
    {
        auto p_key = lcg_bf16(201, 2 * 8192, -1.0f, 1.0f);
        auto p_val = lcg_bf16(202, 2 * 2048, -1.0f, 1.0f);
        auto p_hid = lcg_bf16(203, 2 * 8192, -1.0f, 1.0f);
        auto p_nk = lcg_bf16(204, 8192, -0.3f, 0.3f);
        auto p_nq = lcg_bf16(205, 8192, -0.3f, 0.3f);
        auto p_nc = lcg_bf16(206, 8192, -0.3f, 0.3f);
        std::vector<uint16_t> gated(2 * 8192), normed(2 * 8192);
        ple_gate_cpu(p_key, p_val, p_hid, p_nk, p_nq, p_nc, gated, normed, 2);
        const uint16_t exp_gated[8] = {0x3eb0, 0xbd59, 0xbe84, 0x3e7f, 0x3dbc, 0xbe2a, 0x3f22, 0x3e56};
        const uint16_t exp_normed[8] = {0x3f3b, 0xbddc, 0xbf2e, 0x3f38, 0x3e52, 0xbeb2, 0x4007, 0x3f10};
        for (int i = 0; i < 8; ++i) {
            AUDIT_CHECK(gated[i] == exp_gated[i]);
            AUDIT_CHECK(normed[i] == exp_normed[i]);
        }

        auto pc_x = lcg_bf16(210, 4 * 16, -1.0f, 1.0f);
        auto pc_w = lcg_bf16(211, 16 * 4, -0.5f, 0.5f);
        auto pc_st = lcg_bf16(212, 9 * 16, -1.0f, 1.0f);
        auto pc_gr = lcg_bf16(213, 4 * 16, -1.0f, 1.0f);
        auto pc_or = lcg_bf16(214, 4 * 16, -1.0f, 1.0f);
        ple_dilated_conv_cpu(pc_x, pc_w, pc_st, pc_gr, pc_or, 4, true, 16, 4, 3);
        AUDIT_CHECK(fnv1a_u16(pc_gr.data(), pc_gr.size()) == 0x1f13a0f0d5337d11ULL);
        AUDIT_CHECK(fnv1a_u16(pc_st.data(), pc_st.size()) == 0xe5c6dbb351cdcf8eULL);
    }

    // ------------------------------------------------------------------------
    // 3. GDN conv/g/beta/recurrent/out_norm (gdn.hpp vs q4engine/reference/gdn.py)
    // ------------------------------------------------------------------------
    {
        auto to_f32_vec = [](const std::vector<uint16_t>& v) {
            std::vector<float> o(v.size());
            for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_u16_to_f32(v[i]);
            return o;
        };
        auto to_bf16_vec = [](const std::vector<float>& v) {
            std::vector<uint16_t> o(v.size());
            for (size_t i = 0; i < v.size(); ++i) o[i] = f32_to_bf16_u16(v[i]);
            return o;
        };
        auto g_qkv = to_f32_vec(lcg_bf16(301, 8192, -1.0f, 1.0f));
        auto g_hist = to_f32_vec(lcg_bf16(302, 8192 * 3, -1.0f, 1.0f));
        auto g_kern = to_f32_vec(lcg_bf16(303, 8192 * 4, -0.5f, 0.5f));
        auto g_ba = to_f32_vec(lcg_bf16(304, 64, -2.0f, 2.0f));
        auto g_alog = to_f32_vec(lcg_bf16(305, 32, -2.0f, 0.5f));
        auto g_dt = to_f32_vec(lcg_bf16(306, 32, -1.0f, 1.0f));
        auto g_z = to_f32_vec(lcg_bf16(307, 4096, -2.0f, 2.0f));
        auto g_nw = to_f32_vec(lcg_bf16(308, 128, 0.5f, 1.5f));
        auto g_mat = lcg_f32(309, 32 * 128 * 128, -0.1f, 0.1f);

        const float exp_decay[6] = {
            0.761418879f, 0.855722368f, 0.201298088f, 0.575581968f, 0.727595806f, 0.901390254f
        };
        const float exp_beta[6] = {
            0.862467587f, 0.139396384f, 0.680029213f, 0.783988476f, 0.577018738f, 0.242205635f
        };
        for (int h = 0; h < 6; ++h) {
            float g = 0.0f, b = 0.0f;
            gdn_ref::compute_g_beta(g_ba[32 + h], g_ba[h], g_alog[h], g_dt[h], g, b);
            AUDIT_CHECK(approx_eq(g, exp_decay[h], 1e-6f));
            AUDIT_CHECK(approx_eq(b, exp_beta[h], 1e-6f));
        }

        // Decode conv + recurrent + out_rmsnorm_gate
        auto hist_d = g_hist;
        std::vector<float> merged_d(8192), core_d(4096), out_d(4096);
        gdn_ref::conv1d_step(g_qkv.data(), hist_d.data(), g_kern.data(), merged_d.data(), false);
        auto merged_d_u16 = to_bf16_vec(merged_d);
        AUDIT_CHECK(fnv1a_u16(merged_d_u16.data(), merged_d_u16.size()) == 0xfe6870fd0ee31db8ULL);

        auto g_mat_copy = g_mat;
        gdn_ref::recurrent_decode_step(
            merged_d.data(), g_ba.data(), g_alog.data(), g_dt.data(),
            g_mat.data(), core_d.data());
        auto core_d_u16 = to_bf16_vec(core_d);
        const uint16_t exp_core_head[8] = {0x3a23, 0xbb98, 0xbb19, 0xbbb9, 0xba86, 0x3c36, 0xba38, 0x3b04};
        for (int i = 0; i < 8; ++i) {
            AUDIT_CHECK(core_d_u16[i] == exp_core_head[i]);
        }
        double core_sum = 0.0;
        for (float v : core_d) core_sum += v;
        AUDIT_CHECK(approx_eq(static_cast<float>(core_sum), -0.00824039988f, 1e-4f));

        double state_sum = 0.0;
        for (float v : g_mat) state_sum += v;
        AUDIT_CHECK(approx_eq(static_cast<float>(state_sum), 1.19529358e+02f, 1e-4f));

        gdn_ref::out_rmsnorm_gate(core_d.data(), g_z.data(), g_nw.data(), out_d.data(), 1);
        auto out_d_u16 = to_bf16_vec(out_d);
        const uint16_t exp_out_head[8] = {0x3dba, 0xbe9d, 0xbefb, 0xbf85, 0xbdea, 0x3edf, 0xbdbc, 0x3de0};
        for (int i = 0; i < 8; ++i) {
            AUDIT_CHECK(out_d_u16[i] == exp_out_head[i]);
        }
        double out_sum = 0.0;
        for (float v : out_d) out_sum += v;
        AUDIT_CHECK(approx_eq(static_cast<float>(out_sum), -5.94890708f, 1e-4f));

        // Bit-exact determinism across repeated runs.
        std::vector<float> core_d2(4096), out_d2(4096);
        gdn_ref::recurrent_decode_step(
            merged_d.data(), g_ba.data(), g_alog.data(), g_dt.data(),
            g_mat_copy.data(), core_d2.data());
        gdn_ref::out_rmsnorm_gate(core_d2.data(), g_z.data(), g_nw.data(), out_d2.data(), 1);
        AUDIT_CHECK(g_mat == g_mat_copy);
        AUDIT_CHECK(core_d == core_d2);
        AUDIT_CHECK(out_d == out_d2);

        // Prefill conv + Q/K L2 norm + V BF16 round
        auto hist_p = g_hist;
        std::vector<float> pq(2048), pk(2048), pv(4096), pg(32), pb(32);
        gdn_ref::conv1d_prefill_seq(
            g_qkv.data(), g_ba.data(), g_kern.data(), g_alog.data(), g_dt.data(),
            hist_p.data(), 1, true, pq.data(), pk.data(), pv.data(), pg.data(), pb.data());
        auto pq_u16 = to_bf16_vec(pq), pk_u16 = to_bf16_vec(pk), pv_u16 = to_bf16_vec(pv);
        AUDIT_CHECK(fnv1a_u16(pq_u16.data(), pq_u16.size()) == 0x504e43b82fdb0ea3ULL);
        AUDIT_CHECK(fnv1a_u16(pk_u16.data(), pk_u16.size()) == 0xc54db659977a324cULL);
        AUDIT_CHECK(fnv1a_u16(pv_u16.data(), pv_u16.size()) == 0x57fed086c715ab48ULL);

        // --------------------------------------------------------------------
        // Red-Line Audit: GDN IEEE FP32 Recurrence & Softplus/L2 Stability
        // --------------------------------------------------------------------
        // Verify softplus_threshold20 continuity and extreme-input stability.
        {
            float g_hi = 0.0f, b_hi = 0.0f;
            gdn_ref::compute_g_beta(100.0f, 50.0f, 0.0f, 0.0f, g_hi, b_hi);
            AUDIT_CHECK(std::isfinite(g_hi) && g_hi >= 0.0f && g_hi < 1e-10f);
            AUDIT_CHECK(std::isfinite(b_hi) && b_hi <= 1.0f && b_hi > 0.999999f);

            float g_lo = 0.0f, b_lo = 0.0f;
            gdn_ref::compute_g_beta(-100.0f, -50.0f, 0.0f, 0.0f, g_lo, b_lo);
            AUDIT_CHECK(std::isfinite(g_lo) && approx_eq(g_lo, 1.0f, 1e-6f));
            AUDIT_CHECK(std::isfinite(b_lo) && b_lo >= 0.0f && b_lo < 1e-10f);

            const float sp_at_20 = gdn_ref::softplus_threshold20(20.0f);
            const float sp_above_20 = gdn_ref::softplus_threshold20(20.0001f);
            AUDIT_CHECK(std::fabs(sp_at_20 - sp_above_20) < 2e-4f);
        }

        // Verify zero Q/K vector L2 normalization never produces NaN/Inf.
        {
            std::vector<float> zero_qkv(8192, 0.0f);
            std::vector<float> zero_state(32 * 128 * 128, 0.25f);
            std::vector<float> zero_core(4096, 1.0f);
            gdn_ref::recurrent_decode_step(
                zero_qkv.data(), g_ba.data(), g_alog.data(), g_dt.data(),
                zero_state.data(), zero_core.data());
            bool all_zero_finite = true;
            for (float v : zero_core) {
                if (!std::isfinite(v) || v != 0.0f) {
                    all_zero_finite = false;
                    break;
                }
            }
            AUDIT_CHECK(all_zero_finite);
        }

        // Prove GDN state is maintained in true IEEE FP32 (not BF16-truncated)
        // across 16 steps of sub-BF16-ULP updates (1e-3 on top of 1.0, where BF16 ULP = 7.8125e-3).
        {
            std::vector<float> state_f32(32 * 128 * 128, 1.0f);
            std::vector<double> state_f64(32 * 128 * 128, 1.0);
            std::vector<float> ba_step(64, 0.0f);
            std::vector<float> alog_step(32, -8.0f);   // very slow decay (~0.9997)
            std::vector<float> dt_step(32, 0.0f);
            for (int h = 0; h < 32; ++h) {
                ba_step[h] = -5.0f;       // beta = sigmoid(-5) ~= 0.00669
                ba_step[32 + h] = -1.0f;
            }
            std::vector<float> step_qkv(8192, 0.0f);
            // Unit basis K along d=0, unit Q along d=0, V = 1.15 -> small delta ~= 0.001 per step.
            for (int h = 0; h < 16; ++h) {
                step_qkv[h * 128 + 0] = 1.0f;
                step_qkv[2048 + h * 128 + 0] = 1.0f;
            }
            for (int h = 0; h < 32; ++h) {
                for (int v = 0; v < 128; ++v) {
                    step_qkv[4096 + h * 128 + v] = 1.15f + 1e-4f * static_cast<float>(v);
                }
            }

            std::vector<float> core_step(4096);
            for (int t = 0; t < 16; ++t) {
                gdn_ref::recurrent_decode_step(
                    step_qkv.data(), ba_step.data(), alog_step.data(), dt_step.data(),
                    state_f32.data(), core_step.data(), kGdnScale, /*use_qk_l2norm=*/true);

                // Independent FP64 reference step on head 0, row v=0..15, col d=0.
                const double sp = std::log1p(std::exp(-1.0));
                const double decay64 = std::exp(-std::exp(-8.0) * sp);
                const double beta64 = 1.0 / (1.0 + std::exp(5.0));
                const double k0 = 1.0 / std::sqrt(1.0 + static_cast<double>(kGdnL2Eps));
                for (int v = 0; v < 16; ++v) {
                    double& s = state_f64[static_cast<size_t>(v) * 128 + 0];
                    s *= decay64;
                    const double kv_mem = s * k0;
                    const double v_val = 1.15 + 1e-4 * static_cast<double>(v);
                    const double delta = (v_val - kv_mem) * beta64;
                    s += delta * k0;
                }
            }

            int non_bf16_bits = 0;
            for (int v = 0; v < 16; ++v) {
                const float got = state_f32[static_cast<size_t>(v) * 128 + 0];
                const double ref = state_f64[static_cast<size_t>(v) * 128 + 0];
                // Must track FP64 within 2e-6 (BF16 truncation would fail by > 1e-2!).
                AUDIT_CHECK(std::fabs(static_cast<double>(got) - ref) < 2e-6);
                uint32_t bits = 0;
                std::memcpy(&bits, &got, sizeof(bits));
                if ((bits & 0xFFFFu) != 0u) ++non_bf16_bits;
            }
            AUDIT_CHECK(non_bf16_bits == 16);
        }
    }

    // ------------------------------------------------------------------------
    // 4. MoE router/FP8-128/SiLU/block_linear (moe.hpp vs reference/moe.py)
    //    + Red-Line Audit: FP8 E4M3 128x128 + FP32 scale_inv + strict FP32 accum
    // ------------------------------------------------------------------------
    {
        auto scores = lcg_f32(601, 2 * 256, -4.0f, 4.0f);
        scores[17] = 5.0f;
        scores[200] = 5.0f; // exact tie: 17 must precede 200
        int32_t ids[16];
        float wts[16];
        router_topk_host(scores.data(), 2, ids, wts);
        const int32_t exp_ids0[8] = {17, 200, 8, 94, 113, 88, 23, 229};
        const int32_t exp_ids1[8] = {212, 155, 50, 39, 154, 79, 58, 170};
        for (int r = 0; r < 8; ++r) {
            AUDIT_CHECK(ids[r] == exp_ids0[r]);
            AUDIT_CHECK(ids[8 + r] == exp_ids1[r]);
        }
        AUDIT_CHECK(approx_eq(wts[0], 0.246966109f, 1e-6f));
        AUDIT_CHECK(approx_eq(wts[1], 0.246966109f, 1e-6f));
        AUDIT_CHECK(approx_eq(wts[8], 0.132910296f, 1e-6f));
        // Softmax weights over Top-8 must sum to 1.0 in FP32.
        float wsum0 = 0.0f, wsum1 = 0.0f;
        for (int r = 0; r < 8; ++r) {
            wsum0 += wts[r];
            wsum1 += wts[8 + r];
        }
        AUDIT_CHECK(approx_eq(wsum0, 1.0f, 1e-6f));
        AUDIT_CHECK(approx_eq(wsum1, 1.0f, 1e-6f));

        auto mx = lcg_f32(602, 2 * 256, -3.0f, 3.0f);
        std::vector<uint8_t> qf(512), qs(512);
        std::vector<float> sf(4), ss(4);
        quantize_fp8_128_host(mx.data(), 2, 256, qf.data(), sf.data(), QuantMode::Fused);
        quantize_fp8_128_host(mx.data(), 2, 256, qs.data(), ss.data(), QuantMode::Separate);
        AUDIT_CHECK(fnv1a_u8(qf.data(), qf.size()) == 0x96766090ccb90934ULL);
        AUDIT_CHECK(fnv1a_u8(qs.data(), qs.size()) == 0x96766090ccb90934ULL);
        AUDIT_CHECK(approx_eq(sf[0], 0.00667272788f, 1e-7f));
        AUDIT_CHECK(approx_eq(ss[1], 0.00661397818f, 1e-7f));

        auto mgu_u16 = lcg_bf16(603, 1024, -4.0f, 4.0f);
        std::vector<float> mgu_f32(1024);
        for (size_t i = 0; i < 1024; ++i) mgu_f32[i] = bf16_u16_to_f32(mgu_u16[i]);
        std::vector<uint8_t> qh(512);
        std::vector<float> sh(4);
        silu_and_mul_quant_fp8_128_host(mgu_f32.data(), 1, 512, qh.data(), sh.data(), QuantMode::Fused);
        AUDIT_CHECK(fnv1a_u8(qh.data(), qh.size()) == 0x84052238c92d4f7bULL);
        AUDIT_CHECK(approx_eq(sh[0], 0.0244856812f, 1e-6f));

        std::vector<uint16_t> silu_out(512);
        silu_and_mul_bf16_host(mgu_u16.data(), 1, 512, silu_out.data());
        const uint16_t exp_silu[8] = {0xbef6, 0x40a7, 0xbf6b, 0x3eca, 0xbf12, 0x3eee, 0xbf5d, 0x3e8b};
        for (int i = 0; i < 8; ++i) AUDIT_CHECK(silu_out[i] == exp_silu[i]);

        auto mw_raw = lcg_f32(604, 128 * 256, -2.0f, 2.0f);
        std::vector<uint8_t> mw(mw_raw.size());
        for (size_t i = 0; i < mw_raw.size(); ++i) mw[i] = e4m3fn_encode_host(mw_raw[i]);
        auto mws = lcg_f32(605, 2, 0.05f, 0.25f);
        std::vector<float> bl(2 * 128);
        block_linear_fp8_host(qf.data(), sf.data(), 2, 256, mw.data(), mws.data(), 128, bl.data());
        float bl_sum = 0.0f;
        for (float v : bl) bl_sum += v;
        AUDIT_CHECK(approx_eq(bl_sum, -9.14384995e+01f, 1e-4f));
        AUDIT_CHECK(approx_eq(bl[0], 1.055899024f, 1e-5f));
        AUDIT_CHECK(approx_eq(bl[3], 14.65695953f, 1e-5f));

        // Red-Line: Exhaustive 256-codepoint E4M3FN audit.
        {
            AUDIT_CHECK(std::isnan(e4m3fn_decode_host(0x7Fu)));
            AUDIT_CHECK(std::isnan(e4m3fn_decode_host(0xFFu)));
            AUDIT_CHECK(e4m3fn_decode_host(0x7Eu) == 448.0f);
            AUDIT_CHECK(e4m3fn_decode_host(0xFEu) == -448.0f);
            AUDIT_CHECK(e4m3fn_decode_host(0x01u) == std::ldexp(1.0f, -9));
            AUDIT_CHECK(e4m3fn_decode_host(0x08u) == std::ldexp(1.0f, -6));
            AUDIT_CHECK(e4m3fn_encode_host(std::numeric_limits<float>::infinity()) == 0x7Eu);
            AUDIT_CHECK(e4m3fn_encode_host(-std::numeric_limits<float>::infinity()) == 0xFEu);
            AUDIT_CHECK(e4m3fn_encode_host(1000.0f) == 0x7Eu);
            AUDIT_CHECK(e4m3fn_encode_host(-1000.0f) == 0xFEu);

            for (uint32_t c = 0; c < 127u; ++c) {
                const float pos = e4m3fn_decode_host(static_cast<uint8_t>(c));
                const float neg = e4m3fn_decode_host(static_cast<uint8_t>(c | 0x80u));
                AUDIT_CHECK(std::isfinite(pos) && pos >= 0.0f);
                AUDIT_CHECK(neg == -pos);
                AUDIT_CHECK(e4m3fn_encode_host(pos) == static_cast<uint8_t>(c));
                if (c > 0) {
                    AUDIT_CHECK(e4m3fn_encode_host(neg) == static_cast<uint8_t>(c | 0x80u));
                    const float prev = e4m3fn_decode_host(static_cast<uint8_t>(c - 1u));
                    AUDIT_CHECK(pos > prev); // strict monotonicity
                    // Exact RNE midpoint tie-to-even check.
                    const float mid = 0.5f * (prev + pos);
                    const uint8_t enc_mid = e4m3fn_encode_host(mid);
                    const uint8_t exp_even = ((c - 1u) & 1u) == 0u
                        ? static_cast<uint8_t>(c - 1u)
                        : static_cast<uint8_t>(c);
                    AUDIT_CHECK(enc_mid == exp_even);
                }
            }
        }

        // Red-Line: 2x2 grid of 128x128 FP8 tiles with wide-dynamic-range FP32 scale_inv
        // verified against independent FP64 reference (proves full FP32 scale_inv precision).
        {
            constexpr int M = 2, N = 256, K = 256;
            auto x_f32 = lcg_f32(9101, M * K, -2.5f, 2.5f);
            std::vector<uint8_t> x_q(M * K);
            std::vector<float> x_s(M * (K / 128));
            quantize_fp8_128_host(x_f32.data(), M, K, x_q.data(), x_s.data(), QuantMode::Fused);

            auto w_raw = lcg_f32(9102, N * K, -3.0f, 3.0f);
            std::vector<uint8_t> w_q(N * K);
            for (size_t i = 0; i < w_q.size(); ++i) w_q[i] = e4m3fn_encode_host(w_raw[i]);
            // Non-BF16-representable FP32 scales across 6 orders of magnitude.
            const float w_scale_inv[4] = {1.234567e-4f, 0.7890123f, 3.1415927f, 127.654321f};
            std::vector<float> y(M * N, 0.0f);
            block_linear_fp8_host(x_q.data(), x_s.data(), M, K, w_q.data(), w_scale_inv, N, y.data());

            double max_rel_err = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    const int nb = n / 128;
                    double ref = 0.0;
                    for (int kb = 0; kb < K / 128; ++kb) {
                        double partial = 0.0;
                        for (int kk = 0; kk < 128; ++kk) {
                            const int k = kb * 128 + kk;
                            partial += static_cast<double>(e4m3fn_decode_host(x_q[m * K + k])) *
                                       static_cast<double>(e4m3fn_decode_host(w_q[n * K + k]));
                        }
                        ref += partial * static_cast<double>(x_s[m * 2 + kb]) *
                               static_cast<double>(w_scale_inv[nb * 2 + kb]);
                    }
                    const double rel = std::fabs(static_cast<double>(y[m * N + n]) - ref) /
                                       (1.0 + std::fabs(ref));
                    if (rel > max_rel_err) max_rel_err = rel;
                }
            }
            // BF16 scale_inv truncation would yield ~4e-3 error; FP32 must stay < 1e-5.
            AUDIT_CHECK(max_rel_err < 1e-5);
        }

        // Red-Line: Strict FP32 accumulation proof inside block_linear_fp8_host
        // (catastrophic cancellation +4096 + 64 - 4096 = 64.0f; BF16 accum would drop +64 to 0.0f).
        {
            constexpr int M = 1, N = 128, K = 256;
            std::vector<uint8_t> aq(M * K, e4m3fn_encode_host(0.0f));
            std::vector<uint8_t> wq(N * K, e4m3fn_encode_host(0.0f));
            const float as[2] = {1.0f, 1.0f};
            const float ws[2] = {1.0f, 1.0f};
            // k=0: 64 * 64 = +4096
            aq[0] = e4m3fn_encode_host(64.0f);
            wq[0] = e4m3fn_encode_host(64.0f);
            // k=1..127 and k=128: 128 terms of 0.5 * 1.0 = +64.0
            for (int k = 1; k <= 128; ++k) {
                aq[k] = e4m3fn_encode_host(0.5f);
                wq[k] = e4m3fn_encode_host(1.0f);
            }
            // k=129: -64 * 64 = -4096
            aq[129] = e4m3fn_encode_host(-64.0f);
            wq[129] = e4m3fn_encode_host(64.0f);

            std::vector<float> y(M * N, 0.0f);
            block_linear_fp8_host(aq.data(), as, M, K, wq.data(), ws, N, y.data());
            AUDIT_CHECK(y[0] == 64.0f);
        }

        // Zero-row & sub-floor activation quantization produces finite scales and zero NaNs.
        {
            std::vector<float> zrow(256, 0.0f);
            zrow[128] = 1e-20f;
            std::vector<uint8_t> zq(256);
            std::vector<float> zs(2);
            quantize_fp8_128_host(zrow.data(), 1, 256, zq.data(), zs.data(), QuantMode::Fused);
            AUDIT_CHECK(std::isfinite(zs[0]) && zs[0] > 0.0f);
            AUDIT_CHECK(std::isfinite(zs[1]) && zs[1] > 0.0f);
            for (uint8_t b : zq) AUDIT_CHECK((b & 0x7Fu) != 0x7Fu);
        }
    }

    // ------------------------------------------------------------------------
    // 5. GEMV + fused LM Head argmax (gemm.hpp) + strict FP32 accum proof
    // ------------------------------------------------------------------------
    {
        auto gx = lcg_bf16(801, 2 * 128, -1.5f, 1.5f);
        auto gw = lcg_bf16(802, 16 * 128, -1.0f, 1.0f);
        std::vector<uint16_t> gy(2 * 16);
        gemm_bf16_cpu(gx, gw, gy, 2, 16, 128);
        AUDIT_CHECK(fnv1a_u16(gy.data(), gy.size()) == 0xfcb085753f4cc724ULL);
        const uint16_t exp_gy[8] = {0x3f9c, 0x40b5, 0x40a1, 0x405d, 0x401f, 0x3fe9, 0x4103, 0xc0d4};
        for (int i = 0; i < 8; ++i) AUDIT_CHECK(gy[i] == exp_gy[i]);
        AUDIT_CHECK(lm_head_greedy_argmax_cpu(
            std::span<const uint16_t>(gx.data(), 128), gw, 16, 128) == 6);
        AUDIT_CHECK(lm_head_greedy_argmax_cpu(
            std::span<const uint16_t>(gx.data() + 128, 128), gw, 16, 128) == 12);

        // Strict FP32 accumulation proof in BF16 GEMM:
        // +4096 + 128*(0.5) - 4096 = 64.0f (BF16 accum would drop 0.5 against 4096 -> 0.0f).
        std::vector<uint16_t> ax(256, f32_to_bf16_u16(0.0f));
        std::vector<uint16_t> bw(256, f32_to_bf16_u16(0.0f));
        ax[0] = f32_to_bf16_u16(256.0f);
        bw[0] = f32_to_bf16_u16(16.0f);
        for (int k = 1; k <= 128; ++k) {
            ax[k] = f32_to_bf16_u16(0.5f);
            bw[k] = f32_to_bf16_u16(1.0f);
        }
        ax[129] = f32_to_bf16_u16(-256.0f);
        bw[129] = f32_to_bf16_u16(16.0f);
        std::vector<uint16_t> cy(1, 0);
        gemm_bf16_cpu(ax, bw, cy, 1, 1, 256);
        AUDIT_CHECK(bf16_u16_to_f32(cy[0]) == 64.0f);
    }

    // ------------------------------------------------------------------------
    // 6. Sampler (sampler.hpp vs q4engine/reference/sampling.py) + Audit checks
    // ------------------------------------------------------------------------
    {
        auto sl = lcg_f32(701, 64, -3.0f, 4.0f);
        sl[10] = 3.5f;
        sl[20] = 3.5f;
        sl[30] = 3.5f;
        const int32_t prompt[3] = {3, 10, 42};
        const int32_t out_ids[3] = {10, 10, 5};
        SamplingConfig cfg{};
        cfg.temperature = 0.8f;
        cfg.top_k = 12;
        cfg.top_p = 0.85f;
        cfg.min_p = 0.05f;
        cfg.repetition_penalty = 1.2f;
        cfg.frequency_penalty = 0.3f;
        cfg.presence_penalty = 0.1f;

        auto proc = process_logits_cpu(sl, cfg, prompt, out_ids);
        auto probs = probabilities_cpu(sl, cfg, prompt, out_ids);
        const int32_t exp_fin[10] = {0, 1, 6, 11, 20, 30, 41, 46, 51, 60};
        int n_fin = 0;
        double sum = 0.0;
        for (size_t i = 0; i < proc.size(); ++i) {
            sum += probs[i];
            if (std::isfinite(proc[i])) {
                AUDIT_CHECK(n_fin < 10 && static_cast<int32_t>(i) == exp_fin[n_fin]);
                ++n_fin;
            }
        }
        AUDIT_CHECK(n_fin == 10);
        AUDIT_CHECK(std::fabs(sum - 1.0) < 1e-12);
        AUDIT_CHECK(std::fabs(probs[51] - 0.15001153539213294) < 1e-6);
        AUDIT_CHECK(draw_from_probs_cpu(probs, 0.2) == 6);
        AUDIT_CHECK(draw_from_probs_cpu(probs, 0.7) == 46);

        // Audit finding m-2: verify exact plan_sampler_workspace tail size.
        const auto sws = plan_sampler_workspace(kQwen4VocabSize, kSamplerBlocksPerRow);
        const size_t tail_bytes = sws.total_bytes - sws.partial_vals_offset;
        AUDIT_CHECK(tail_bytes == 5888u); // 512+512+512+1024+1024+2048+256
    }
}

#elif defined(Q4_AUDIT_PART_QSA)

#include "engine/models/qwen4/qsa.hpp"

void run_audit_qsa() {
    using namespace q4::engine;
    using namespace audit_util;

    // 1. M-RoPE table vs q4engine/sm120/qsa_index.py:_rope()
    std::vector<uint16_t> rope(4097 * 64);
    build_mrope_table_cpu(4097, rope.data());
    const struct {
        int pos;
        uint16_t c[4];
        uint16_t s[4];
    } exp_rope[5] = {
        {0, {0x3f80, 0x3f80, 0x3f80, 0x3f80}, {0x0000, 0x0000, 0x0000, 0x0000}},
        {1, {0x3f0a, 0x3f53, 0x3f6f, 0x3f7a}, {0x3f57, 0x3f11, 0x3eb7, 0x3e60}},
        {7, {0x3f41, 0xbeed, 0xbf55, 0x3cd6}, {0x3f28, 0xbf63, 0x3f0d, 0x3f80}},
        {127, {0x3e6e, 0x3e63, 0xbf3c, 0xbf78}, {0x3f79, 0x3f7a, 0x3f2e, 0x3e7c}},
        {4096, {0x3f4e, 0x3f6e, 0x3f70, 0x3f1f}, {0xbf18, 0xbebc, 0x3eb2, 0xbf49}},
    };
    for (const auto& e : exp_rope) {
        for (int i = 0; i < 4; ++i) {
            AUDIT_CHECK(rope[e.pos * 64 + i] == e.c[i]);
            AUDIT_CHECK(rope[e.pos * 64 + 32 + i] == e.s[i]);
        }
    }

    // Verify M-RoPE (11, 11, 10) axis split.
    int cnt[3] = {0, 0, 0};
    for (int r = 0; r < 32; ++r) ++cnt[qsa_mrope_axis(r)];
    AUDIT_CHECK(cnt[0] == 11 && cnt[1] == 11 && cnt[2] == 10);

    // 2. NVFP4 pack/unpack vs q4engine/reference/qsa.py
    auto qv_u16 = lcg_bf16(401, 256, -3.0f, 3.0f);
    std::vector<float> qv(256);
    for (int i = 0; i < 256; ++i) qv[i] = bf16_u16_to_f32(qv_u16[i]);
    uint8_t packed[144];
    float unpacked[256];
    pack_nvfp4_row_cpu(qv.data(), packed);
    unpack_nvfp4_row_cpu(packed, unpacked);
    AUDIT_CHECK(fnv1a_u8(packed, 144) == 0x31e1bdad1744e35aULL);
    float unp_sum = 0.0f;
    for (float v : unpacked) unp_sum += v;
    AUDIT_CHECK(approx_eq(unp_sum, 22.34375f, 1e-5f));

    // ------------------------------------------------------------------------
    // Red-Line Audit: QSA NVFP4 E2M1 + E4M3FN group-16 exactness & boundaries
    // ------------------------------------------------------------------------
    {
        AUDIT_CHECK(kQsaNvfp4DataBytes == 128 && kQsaNvfp4ScaleBytes == 16);
        AUDIT_CHECK(kQsaNvfp4HalfBytes == 144 && kQsaNvfp4EntryBytes == 288);
        AUDIT_CHECK(kQsaMainKvPageBytes == 2112 * 2 * 288);

        // Exhaustive E4M3FN roundtrip in qsa.hpp.
        AUDIT_CHECK(std::isnan(e4m3fn_to_f32(0x7Fu)));
        AUDIT_CHECK(std::isnan(e4m3fn_to_f32(0xFFu)));
        AUDIT_CHECK(f32_to_e4m3fn(std::numeric_limits<float>::quiet_NaN()) == 0x7Fu);
        AUDIT_CHECK(f32_to_e4m3fn(std::numeric_limits<float>::infinity()) == 0x7Eu);
        AUDIT_CHECK(f32_to_e4m3fn(-std::numeric_limits<float>::infinity()) == 0xFEu);
        for (uint32_t c = 0; c < 127u; ++c) {
            const float pos = e4m3fn_to_f32(static_cast<uint8_t>(c));
            const float neg = e4m3fn_to_f32(static_cast<uint8_t>(c | 0x80u));
            AUDIT_CHECK(f32_to_e4m3fn(pos) == static_cast<uint8_t>(c));
            if (c > 0) {
                AUDIT_CHECK(f32_to_e4m3fn(neg) == static_cast<uint8_t>(c | 0x80u));
            }
        }

        // Exact lossless roundtrip for all 16 E2M1 levels scaled by exact E4M3FN scales
        // across independent 16-element groups.
        std::vector<float> exact_in(256, 0.0f);
        const float group_scales[16] = {
            0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f,
            0.125f, 0.75f, 1.5f, 3.0f, 6.0f, 12.0f, 24.0f, 48.0f
        };
        for (int g = 0; g < 16; ++g) {
            for (int i = 0; i < 16; ++i) {
                exact_in[g * 16 + i] = kE2M1Lut[i] * group_scales[g];
            }
        }
        uint8_t p_exact[144];
        float u_exact[256];
        pack_nvfp4_row_cpu(exact_in.data(), p_exact);
        unpack_nvfp4_row_cpu(p_exact, u_exact);
        for (int g = 0; g < 16; ++g) {
            AUDIT_CHECK(e4m3fn_to_f32(p_exact[128 + g]) == group_scales[g]);
            for (int i = 0; i < 16; ++i) {
                AUDIT_CHECK(u_exact[g * 16 + i] == exact_in[g * 16 + i]);
            }
        }

        // Group isolation, zero-group min-scale clamp, saturation, and NaN propagation.
        std::vector<float> edge_in(256, 0.0f);
        // Group 0: all zeros -> scale clamps to 2^-9 (0x01), unpacks to exact 0.0f.
        // Group 1: huge values -> saturates scale to 448.0 (0x7E), unpacks to +/-2688.0f.
        for (int i = 0; i < 16; ++i) edge_in[16 + i] = (i & 1) ? -10000.0f : 10000.0f;
        // Group 2: NaN element -> sf_byte == 0x7F.
        edge_in[32 + 5] = std::numeric_limits<float>::quiet_NaN();
        // Group 3: exact clean values must be completely unaffected by adjacent edge groups.
        for (int i = 0; i < 16; ++i) edge_in[48 + i] = kE2M1Lut[i] * 2.0f;

        uint8_t p_edge[144];
        float u_edge[256];
        pack_nvfp4_row_cpu(edge_in.data(), p_edge);
        unpack_nvfp4_row_cpu(p_edge, u_edge);
        AUDIT_CHECK(p_edge[128 + 0] == 0x01u);
        for (int i = 0; i < 16; ++i) AUDIT_CHECK(u_edge[i] == 0.0f);
        AUDIT_CHECK(p_edge[128 + 1] == 0x7Eu);
        for (int i = 0; i < 16; ++i) AUDIT_CHECK(u_edge[16 + i] == ((i & 1) ? -2688.0f : 2688.0f));
        AUDIT_CHECK(p_edge[128 + 2] == 0x7Fu);
        AUDIT_CHECK(e4m3fn_to_f32(p_edge[128 + 3]) == 2.0f);
        for (int i = 0; i < 16; ++i) AUDIT_CHECK(u_edge[48 + i] == kE2M1Lut[i] * 2.0f);
    }

    // 3. Indexer scoring vs q4engine/reference/qsa.py:index_scores()
    //    + Red-Line Audit: per-head ReLU before sum, FP32 accum, ordered-u32 monotonicity
    auto iq_raw = lcg_f32(402, 4 * 128, -2.0f, 2.0f);
    auto ik_raw = lcg_f32(403, 6 * 128, -2.0f, 2.0f);
    std::vector<uint8_t> iq_e4(4 * 128), ik_e4(6 * 128);
    for (size_t i = 0; i < iq_raw.size(); ++i) iq_e4[i] = f32_to_e4m3fn(iq_raw[i]);
    for (size_t i = 0; i < ik_raw.size(); ++i) ik_e4[i] = f32_to_e4m3fn(ik_raw[i]);
    float idx_scores[6];
    index_scores_cpu(6, iq_e4.data(), ik_e4.data(), idx_scores);
    const float exp_idx[6] = {
        0.619262695f, 22.4710693f, 26.0973511f, 53.1663818f, 64.7811432f, 1.73158264f
    };
    for (int i = 0; i < 6; ++i) AUDIT_CHECK(approx_eq(idx_scores[i], exp_idx[i], 1e-5f));

    // Verify per-head ReLU happens BEFORE summing across the 4 heads + strict FP32 accum.
    {
        std::vector<uint8_t> q_relu(4 * 128, f32_to_e4m3fn(0.0f));
        std::vector<uint8_t> k_relu(128, f32_to_e4m3fn(0.0f));
        // Head 0: +10.0, Head 1: -50.0 (clamped to 0), Head 2: +4.0, Head 3: -20.0 (clamped to 0)
        // Plus Head 0 cancellation test: +4096 (d=0) + 64*(0.5*1.0) (d=1..64) - 4096 (d=65) + 10 (d=66) = 42.0
        k_relu[0] = f32_to_e4m3fn(64.0f);
        q_relu[0 * 128 + 0] = f32_to_e4m3fn(64.0f);
        for (int d = 1; d <= 64; ++d) {
            k_relu[d] = f32_to_e4m3fn(1.0f);
            q_relu[0 * 128 + d] = f32_to_e4m3fn(0.5f);
        }
        k_relu[65] = f32_to_e4m3fn(64.0f);
        q_relu[0 * 128 + 65] = f32_to_e4m3fn(-64.0f);
        k_relu[66] = f32_to_e4m3fn(2.0f);
        q_relu[0 * 128 + 66] = f32_to_e4m3fn(5.0f);   // head 0 total = 42.0
        q_relu[1 * 128 + 66] = f32_to_e4m3fn(-25.0f); // head 1 total = -50.0 -> ReLU = 0.0
        q_relu[2 * 128 + 66] = f32_to_e4m3fn(2.0f);   // head 2 total = +4.0
        q_relu[3 * 128 + 66] = f32_to_e4m3fn(-10.0f); // head 3 total = -20.0 -> ReLU = 0.0
        float s_relu[1] = {-1.0f};
        index_scores_cpu(1, q_relu.data(), k_relu.data(), s_relu);
        AUDIT_CHECK(s_relu[0] == 46.0f);
    }

    // Verify float_to_ordered_u32_cpu strict monotonicity and NaN-lowest invariant.
    {
        const float vals[] = {
            -std::numeric_limits<float>::infinity(),
            -1e10f, -1.0f, -1e-20f, -0.0f, 0.0f, 1e-20f, 1.0f, 1e10f,
            std::numeric_limits<float>::infinity()
        };
        const uint32_t k_nan = float_to_ordered_u32_cpu(std::numeric_limits<float>::quiet_NaN());
        AUDIT_CHECK(k_nan == 0u);
        AUDIT_CHECK(float_to_ordered_u32_cpu(-0.0f) == float_to_ordered_u32_cpu(0.0f));
        for (size_t i = 0; i + 1 < std::size(vals); ++i) {
            const uint32_t a = float_to_ordered_u32_cpu(vals[i]);
            const uint32_t b = float_to_ordered_u32_cpu(vals[i + 1]);
            if (vals[i] == 0.0f && vals[i + 1] == 0.0f) {
                AUDIT_CHECK(a == b);
            } else {
                AUDIT_CHECK(a < b);
            }
        }
    }

    // Verify QSA geometry boundaries and out-of-range exceptions.
    {
        const auto g0 = qsa_geometry(0);
        AUDIT_CHECK(g0.visible_blocks == 0 && g0.tail_tokens == 1 && g0.attended_tokens == 1);
        const auto g3 = qsa_geometry(3);
        AUDIT_CHECK(g3.visible_blocks == 1 && g3.chosen_blocks == 1 && g3.tail_tokens == 0 && g3.attended_tokens == 4);
        const auto g2111 = qsa_geometry(2111);
        AUDIT_CHECK(g2111.page_index == 0 && g2111.page_offset == 2111 && g2111.chosen_blocks == 512);
        const auto g2112 = qsa_geometry(2112);
        AUDIT_CHECK(g2112.page_index == 1 && g2112.page_offset == 0 && g2112.tail_tokens == 1 && g2112.attended_tokens == 2049);
        const auto gmax = qsa_geometry(kQsaMaxContext - 1);
        AUDIT_CHECK(gmax.visible_blocks == 262144 && gmax.chosen_blocks == 512 && gmax.tail_tokens == 0);
        AUDIT_THROWS(std::out_of_range, (void)qsa_geometry(-1));
        AUDIT_THROWS(std::out_of_range, (void)qsa_geometry(kQsaMaxContext));
    }

    // 4. Sparse attention vs q4engine/reference/qsa.py:attention() + causal masking audit
    auto qa_q_u16 = lcg_bf16(404, 16 * 256, -1.0f, 1.0f);
    auto qa_g_u16 = lcg_bf16(405, 16 * 256, -2.0f, 2.0f);
    std::vector<float> qa_q(16 * 256), qa_g(16 * 256);
    for (size_t i = 0; i < qa_q.size(); ++i) {
        qa_q[i] = bf16_u16_to_f32(qa_q_u16[i]);
        qa_g[i] = bf16_u16_to_f32(qa_g_u16[i]);
    }
    std::vector<uint8_t> main_kv(kQsaMainKvPageBytes, 0);
    for (int t = 0; t < 11; ++t) {
        for (int h = 0; h < 2; ++h) {
            auto kk = lcg_bf16(500 + t * 10 + h * 2, 256, -1.5f, 1.5f);
            auto kv = lcg_bf16(500 + t * 10 + h * 2 + 1, 256, -1.5f, 1.5f);
            float kf[256], vf[256];
            for (int i = 0; i < 256; ++i) {
                kf[i] = bf16_u16_to_f32(kk[i]);
                vf[i] = bf16_u16_to_f32(kv[i]);
            }
            uint8_t* dst = main_kv.data() +
                           static_cast<size_t>(t) * 2 * kQsaNvfp4EntryBytes +
                           static_cast<size_t>(h) * kQsaNvfp4EntryBytes;
            pack_nvfp4_row_cpu(kf, dst);
            pack_nvfp4_row_cpu(vf, dst + kQsaNvfp4HalfBytes);
        }
    }
    int32_t block_table[1] = {0};
    int32_t sel[512];
    for (int i = 0; i < 512; ++i) sel[i] = -1;
    sel[0] = 0;
    sel[1] = 1;
    std::vector<float> qa_out(16 * 256);
    sparse_attn_cpu(10, qa_q.data(), qa_g.data(), main_kv.data(), 1, block_table, 1, sel, qa_out.data());
    std::vector<uint16_t> qa_out_u16(16 * 256);
    for (size_t i = 0; i < qa_out.size(); ++i) qa_out_u16[i] = f32_to_bf16_u16(qa_out[i]);
    AUDIT_CHECK(fnv1a_u16(qa_out_u16.data(), qa_out_u16.size()) == 0x3d46a66f754c89ceULL);
    const uint16_t exp_qa[8] = {0x3e80, 0xbb3e, 0xbda8, 0x3e93, 0x3de5, 0xbd13, 0x3d8a, 0x3e8d};
    for (int i = 0; i < 8; ++i) AUDIT_CHECK(qa_out_u16[i] == exp_qa[i]);

    // Causal masking check: fill future token slot t=11 (same tail block [8..11]) with NaN scales
    // and verify output at position=10 is bit-for-bit unchanged!
    for (int h = 0; h < 2; ++h) {
        uint8_t* fut = main_kv.data() +
                       static_cast<size_t>(11) * 2 * kQsaNvfp4EntryBytes +
                       static_cast<size_t>(h) * kQsaNvfp4EntryBytes;
        std::memset(fut, 0x7F, kQsaNvfp4EntryBytes);
    }
    std::vector<float> qa_out_causal(16 * 256);
    sparse_attn_cpu(10, qa_q.data(), qa_g.data(), main_kv.data(), 1, block_table, 1, sel, qa_out_causal.data());
    AUDIT_CHECK(qa_out_causal == qa_out);
}

#elif defined(Q4_AUDIT_PART_ENGINE)

#include "engine/models/qwen4/engine.hpp"

void run_audit_engine() {
    using namespace q4::engine;
    using namespace audit_util;

    // 1. Verify plan_qsa_index_chunks strictly bounds Arena usage for M=8192 & 1M context.
    for (size_t max_b : {size_t{1}, size_t{4}, size_t{8}, size_t{16}, size_t{32}}) {
        const auto p = plan_qsa_index_chunks(max_b, 8192, kMaxLength / 4u);
        AUDIT_CHECK(p.buffer_bytes <= p.reserved_bytes);
        AUDIT_CHECK(p.query_chunk_size * p.num_chunks >= 8192u);
        AUDIT_CHECK(p.query_chunk_size >= 1u);
    }

    // 2. Verify exact 40-layer weight budget byte totals against weights.tsv ground truth.
    const auto wb = calculate_weight_budget();
    AUDIT_CHECK(wb.dense_bf16_unaligned_bytes == 5650704642ULL);
    AUDIT_CHECK(wb.fp8_expert_weights_bytes == 32212254720ULL);
    AUDIT_CHECK(wb.fp32_expert_scales_bytes == 7864320ULL);
    AUDIT_CHECK(wb.ple_table_fp8_bytes == 20480458752ULL);

    // 3. Verify plan_engine_memory fits 96 GiB for both 1M single-seq and 128K x 32 presets.
    const auto p_1m = plan_engine_memory(make_1m_single_seq_config());
    AUDIT_CHECK(p_1m.fits_vram);
    AUDIT_CHECK(p_1m.supports_1m_single_seq);
    const auto p_32 = plan_engine_memory(make_128k_x32_config());
    AUDIT_CHECK(p_32.fits_vram);
    AUDIT_CHECK(p_32.supports_128k_x32);

    // ------------------------------------------------------------------------
    // 4. Hardened Arena / ArenaPlanner / ArenaScope Audit
    // ------------------------------------------------------------------------
    {
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        constexpr size_t kTopPow2 = size_t{1} << (sizeof(size_t) * 8 - 1);

        // Integer-overflow-safe round_up / align_up_checked.
        AUDIT_CHECK(round_up(0, 1) == 0);
        AUDIT_CHECK(round_up(kMax, 1) == kMax);
        AUDIT_CHECK(round_up(0, 256) == 0);
        AUDIT_CHECK(round_up(1, 256) == 256);
        AUDIT_CHECK(round_up(256, 256) == 256);
        AUDIT_CHECK(round_up(257, 256) == 512);
        AUDIT_CHECK(round_up(kMax - 255, 256) == (kMax & ~size_t{255}));
        AUDIT_CHECK(round_up(0, kTopPow2) == 0);
        AUDIT_CHECK(round_up(1, kTopPow2) == kTopPow2);
        AUDIT_CHECK(round_up(kTopPow2, kTopPow2) == kTopPow2);
        AUDIT_THROWS(std::overflow_error, (void)round_up(kMax - 254, 256));
        AUDIT_THROWS(std::overflow_error, (void)round_up(kMax, 256));
        AUDIT_THROWS(std::overflow_error, (void)round_up(kTopPow2 + 1, kTopPow2));
        AUDIT_THROWS(std::invalid_argument, (void)round_up(16, 0));
        AUDIT_THROWS(std::invalid_argument, (void)round_up(16, 3));
        AUDIT_THROWS(std::invalid_argument, (void)round_up(16, 300));
        AUDIT_THROWS(std::invalid_argument, (void)round_up(16, kMax));

        // Zero-byte allocation safety across empty, mid-offset, unaligned-tail, and full arenas.
        {
            ArenaPlanner zero_cap(0);
            AUDIT_CHECK(zero_cap.allocate(0) == 0);
            AUDIT_CHECK(zero_cap.used() == 0 && zero_cap.high_water_mark() == 0);
            AUDIT_CHECK(zero_cap.zero_byte_alloc_count() == 1);
            AUDIT_THROWS(std::invalid_argument, (void)zero_cap.allocate(0, 300));
            AUDIT_THROWS(std::overflow_error, (void)zero_cap.allocate(1));

            // Small unaligned capacity where align_up(offset_, 256) > capacity_.
            ArenaPlanner tight(200, 256);
            AUDIT_CHECK(tight.allocate(100) == 0);
            AUDIT_CHECK(tight.used() == 100 && tight.high_water_mark() == 100);
            const size_t z_off = tight.allocate(0);
            AUDIT_CHECK(z_off <= tight.capacity() && (z_off % 256) == 0);
            AUDIT_CHECK(tight.used() == 100 && tight.high_water_mark() == 100);
            AUDIT_CHECK(tight.allocate_array<double>(0) <= tight.capacity());
            AUDIT_CHECK(tight.zero_byte_alloc_count() == 2);
            AUDIT_THROWS(std::overflow_error, (void)tight.allocate(1)); // needs offset 256 > 200
            AUDIT_CHECK(tight.used() == 100 && tight.high_water_mark() == 100);

            // 100% full arena still handles 0-byte alloc safely.
            ArenaPlanner full(512, 256);
            AUDIT_CHECK(full.allocate(512) == 0);
            AUDIT_CHECK(full.remaining() == 0);
            AUDIT_CHECK(full.allocate(0) == 512);
            AUDIT_CHECK(full.used() == 512 && full.high_water_mark() == 512);
        }

        // Near-SIZE_MAX capacity wraparound & strong exception safety.
        {
            ArenaPlanner huge(kMax, 256);
            AUDIT_CHECK(huge.allocate(kMax - 10, 1) == 0);
            AUDIT_CHECK(huge.used() == kMax - 10);
            // Alignment to 256 from (SIZE_MAX - 10) must throw overflow_error, not wrap!
            AUDIT_THROWS(std::overflow_error, (void)huge.allocate(1, 256));
            AUDIT_CHECK(huge.used() == kMax - 10 && huge.high_water_mark() == kMax - 10);
            // Zero-byte alloc near SIZE_MAX must also not wrap or throw!
            AUDIT_CHECK(huge.allocate(0, 256) == 0);
            // Byte-addition overflow check.
            AUDIT_THROWS(std::overflow_error, (void)huge.allocate(11, 1));
            AUDIT_THROWS(std::overflow_error, (void)huge.allocate_array<double>(kMax / 8 + 1));
        }

        // allocate_array guarantees alignof(T) even with 1-byte default alignment.
        {
            ArenaPlanner byte_aligned(1024, 1);
            AUDIT_CHECK(byte_aligned.allocate(1) == 0);
            const size_t dbl_off = byte_aligned.allocate_array<double>(4);
            AUDIT_CHECK((dbl_off % alignof(double)) == 0 && dbl_off == alignof(double));
        }

        // High-water-mark tracking across scopes, failed allocs, reset, and reset_high_water_mark.
        {
            ArenaPlanner p(4096, 256);
            AUDIT_CHECK(p.allocate(100) == 0);
            AUDIT_CHECK(p.high_water_mark() == 100);
            {
                ArenaScope s1 = p.scope();
                AUDIT_CHECK(p.scope_depth() == 1 && p.has_active_scopes());
                AUDIT_CHECK(p.allocate(1024) == 256);
                AUDIT_CHECK(p.used() == 1280 && p.high_water_mark() == 1280);
                // Failed allocation must NOT change used() or high_water_mark().
                AUDIT_THROWS(std::overflow_error, (void)p.allocate(8192));
                AUDIT_CHECK(p.used() == 1280 && p.high_water_mark() == 1280);
                {
                    ArenaScope s2 = p.scope();
                    AUDIT_CHECK(p.scope_depth() == 2);
                    AUDIT_CHECK(p.allocate(512) == 1280);
                    AUDIT_CHECK(p.high_water_mark() == 1792);
                }
                AUDIT_CHECK(p.scope_depth() == 1 && p.used() == 1280 && p.high_water_mark() == 1792);
            }
            AUDIT_CHECK(p.scope_depth() == 0 && !p.has_active_scopes());
            AUDIT_CHECK(p.used() == 100 && p.high_water_mark() == 1792);
            AUDIT_CHECK(p.lifo_violations() == 0);
            // reset_high_water_mark resets to current used() (100), not 0!
            p.reset_high_water_mark();
            AUDIT_CHECK(p.high_water_mark() == 100);
            p.reset_all();
            AUDIT_CHECK(p.used() == 0 && p.high_water_mark() == 100);
            p.reset_high_water_mark();
            AUDIT_CHECK(p.high_water_mark() == 0);
        }

        // ArenaScope LIFO, double-close, move, dismiss, reset-guard, and depth-limit invariants.
        {
            ArenaPlanner p(4096, 256);
            // Explicit close + double-close rejection.
            {
                ArenaScope s1 = p.scope();
                AUDIT_CHECK(s1.active() && p.scope_depth() == 1);
                (void)p.allocate(128);
                // Move construction transfers ownership cleanly (no double-free).
                ArenaScope s1_moved = std::move(s1);
                AUDIT_CHECK(!s1.active() && s1_moved.active() && p.scope_depth() == 1);
                AUDIT_THROWS(std::logic_error, s1.close()); // moved-from cannot close
                s1_moved.close();
                AUDIT_CHECK(!s1_moved.active() && p.scope_depth() == 0 && p.used() == 0);
                AUDIT_THROWS(std::logic_error, s1_moved.close()); // double-close rejected!
            }
            AUDIT_CHECK(p.scope_depth() == 0 && p.lifo_violations() == 0);

            // Explicit out-of-order close throws LIFO violation without corrupting stack.
            {
                ArenaScope outer = p.scope();
                (void)p.allocate(256);
                ArenaScope inner = p.scope();
                (void)p.allocate(256);
                AUDIT_CHECK(p.used() == 512 && p.scope_depth() == 2);
                // Reset below active scope mark or reset_all while scoped must throw.
                AUDIT_THROWS(std::logic_error, p.reset(0));
                AUDIT_THROWS(std::logic_error, p.reset_all());
                // Out-of-order close of outer while inner is active throws std::logic_error.
                AUDIT_THROWS(std::logic_error, outer.close());
                AUDIT_CHECK(p.lifo_violations() == 1);
                AUDIT_CHECK(outer.active() && inner.active() && p.scope_depth() == 2 && p.used() == 512);
                // Now unwind in valid LIFO order.
                inner.close();
                AUDIT_CHECK(p.used() == 256 && p.scope_depth() == 1);
                outer.close();
                AUDIT_CHECK(p.used() == 0 && p.scope_depth() == 0);
            }

            // Out-of-order destructor unwind: records LIFO violation, protects inner live
            // allocations, and reclaims ALL bytes when inner exits (zero byte & scope leak).
            {
                ArenaPlanner p2(4096, 256);
                auto s_outer = std::make_unique<ArenaScope>(p2.scope());
                (void)p2.allocate(256);
                auto s_inner = std::make_unique<ArenaScope>(p2.scope());
                (void)p2.allocate(256);
                AUDIT_CHECK(p2.used() == 512 && p2.scope_depth() == 2);
                // Destroy outer BEFORE inner!
                s_outer.reset();
                AUDIT_CHECK(p2.lifo_violations() == 1);
                AUDIT_CHECK(p2.scope_depth() == 1);
                // Inner's live allocations must NOT be clobbered while inner is alive!
                AUDIT_CHECK(p2.used() == 512);
                // Now destroy inner -> propagates outer's mark (0), zero byte & scope leak!
                s_inner.reset();
                AUDIT_CHECK(p2.used() == 0 && p2.scope_depth() == 0);
            }

            // dismiss() keeps allocations and pops scope cleanly (zero scope leak).
            {
                ArenaPlanner p3(4096, 256);
                {
                    ArenaScope s = p3.scope();
                    (void)p3.allocate(300);
                    s.dismiss();
                    AUDIT_CHECK(!s.active() && p3.scope_depth() == 0);
                    AUDIT_THROWS(std::logic_error, s.close());
                }
                AUDIT_CHECK(p3.used() == 300 && p3.scope_depth() == 0 && p3.lifo_violations() == 0);
            }

            // Scope nesting depth overflow throws cleanly instead of buffer overrun.
            {
                ArenaPlanner p4(4096, 256);
                std::vector<ArenaScope> stack;
                stack.reserve(kMaxArenaScopeDepth);
                for (size_t i = 0; i < kMaxArenaScopeDepth; ++i) {
                    stack.push_back(p4.scope());
                }
                AUDIT_CHECK(p4.scope_depth() == kMaxArenaScopeDepth);
                AUDIT_THROWS(std::overflow_error, (void)p4.scope());
                while (!stack.empty()) {
                    stack.back().close();
                    stack.pop_back();
                }
                AUDIT_CHECK(p4.scope_depth() == 0 && p4.lifo_violations() == 0);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5. Adversarial Safetensors Header Audit (in-memory parser cross-check)
    // ------------------------------------------------------------------------
    {
        auto make_st = [](uint64_t hdr_len, std::string_view json, size_t data_bytes) {
            std::vector<std::byte> b(8 + json.size() + data_bytes, std::byte{0});
            for (size_t i = 0; i < 8; ++i) {
                b[i] = static_cast<std::byte>((hdr_len >> (8u * i)) & 0xFFu);
            }
            for (size_t i = 0; i < json.size(); ++i) {
                b[8 + i] = static_cast<std::byte>(static_cast<unsigned char>(json[i]));
            }
            return b;
        };

        // Valid FP8 + FP32 scale_inv safetensors header.
        const std::string ok_json =
            "{\"w\":{\"dtype\":\"F8_E4M3\",\"shape\":[128,128],\"data_offsets\":[0,16384]},"
            "\"w_scale_inv\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[16384,16388]}}";
        const auto ok_buf = make_st(ok_json.size(), ok_json, 16388);
        const auto parsed = q4::parse_safetensors_header(ok_buf, ok_buf.size());
        AUDIT_CHECK(parsed.tensors.size() == 2);
        AUDIT_CHECK(parsed.tensors.at("w").bytes == 16384);
        AUDIT_CHECK(parsed.tensors.at("w_scale_inv").bytes == 4);

        // Truncated, oversized header_len, offset overflow, overlap, duplicate key, bad UTF-8, bad dtype.
        const std::vector<std::byte> trunc_buf(5, std::byte{0});
        AUDIT_THROWS(std::runtime_error, (void)q4::parse_safetensors_header(trunc_buf, trunc_buf.size()));

        const auto huge_hdr = make_st(std::numeric_limits<uint64_t>::max() - 3u, "{}", 0);
        AUDIT_THROWS(std::runtime_error, (void)q4::parse_safetensors_header(huge_hdr, std::numeric_limits<size_t>::max()));

        const auto ovf_off = make_st(
            93, "{\"t\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[18446744073709551615,18446744073709551615]}}", 64);
        AUDIT_THROWS(std::runtime_error, (void)q4::parse_safetensors_header(ovf_off, std::numeric_limits<size_t>::max()));

        const std::string overlap_j =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
            "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[8,24]}}";
        const auto overlap_b = make_st(overlap_j.size(), overlap_j, 24);
        AUDIT_THROWS(std::runtime_error, (void)q4::parse_safetensors_header(overlap_b, overlap_b.size()));

        const std::string dup_j =
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},"
            "\"\\u0061\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}";
        const auto dup_b = make_st(dup_j.size(), dup_j, 2);
        AUDIT_THROWS(std::runtime_error, (void)q4::parse_safetensors_header(dup_b, dup_b.size()));

        const std::string bad_utf8 = "{\"a\xED\xA0\x80\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
        const auto utf8_b = make_st(bad_utf8.size(), bad_utf8, 1);
        AUDIT_THROWS(std::runtime_error, (void)q4::parse_safetensors_header(utf8_b, utf8_b.size()));

        const std::string bad_dtype = "{\"a\":{\"dtype\":\"FP8_BAD\",\"shape\":[1],\"data_offsets\":[0,1]}}";
        const auto dtype_b = make_st(bad_dtype.size(), bad_dtype, 1);
        AUDIT_THROWS(std::runtime_error, (void)q4::parse_safetensors_header(dtype_b, dtype_b.size()));
    }
}

#else

void run_audit_core();
void run_audit_qsa();
void run_audit_engine();

int main() {
    run_audit_core();
    run_audit_qsa();
    run_audit_engine();
    std::printf("engine_math_audit_test: %d checks, %d failures\n",
                audit_util::g_checks, audit_util::g_failures);
    return audit_util::g_failures == 0 ? 0 : 1;
}

#endif
