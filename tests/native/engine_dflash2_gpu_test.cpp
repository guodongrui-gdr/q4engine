#include "engine/core/cuda_graph_cache.hpp"
#include "engine/models/qwen4/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace q4::engine {
void launch_dflash2_selector_test(
    const DFlash2DraftParams& p, const q4::BF16* hp, const float* scores,
    const q4::BF16* pred, const q4::BF16* succ, cudaStream_t stream);
void launch_dflash_verify_topk_test(
    const float* vals, const int32_t* ids, const int32_t* drafts,
    const int32_t* candidates, const float* probs, const float* temps,
    const int32_t* ks, const float* ps, const double* accept, const double* sample,
    int batch, int len, int width, const int32_t* starts, DFlash2VerifyDeviceOutput* results,
    int32_t* counts, int32_t* accepted, int32_t* anchors, int32_t* prefixes, cudaStream_t stream,
    const int32_t* slots, int max_slots);
} // namespace q4::engine

namespace {

using namespace q4::engine;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("GPU TEST FAILED: " + msg);
}

void check_topk_verify(cudaStream_t stream) {
    constexpr int B = 4, L = 3, K = 64, N = kEngineDFlash2SelectorTopK;
    constexpr int S = 6, stride = kEngineDFlash2MaxDraftLen * N;
    struct Batch {
        float vals[(L + 1) * B * K]{}, temps[B]{0, 1, 1, 1}, ps[B]{1, 1, 1, 1};
        int32_t ids[(L + 1) * B * K], ks[B]{64, 33, 64, 4}, starts[B]{9, 17, 28, 50};
        int32_t drafts[B * L]{1000, 2001, 3000, 1132, 2132, 3132, 1263, 2263, 3263, 1303, 2303, 3303};
        int32_t candidates[B * L * N]{};
        float probs[B * L * N]{};
        int32_t slots[B]{}, slot_ids[S * stride]{};
        float slot_probs[S * stride]{};
        double accept[B * L], sample[B * (L + 1)];
        DFlash2VerifyDeviceOutput results[B];
        int32_t counts[B]{}, accepted[B]{}, anchors[B]{}, prefixes[B]{};
    } h{}, got{};
    // Equal logits. Each token encodes (step + 1, batch, rank) in decimal.
    for (int s = 0; s <= L; ++s)
        for (int b = 0; b < B; ++b)
            for (int i = 0; i < K; ++i)
                h.ids[(s * B + b) * K + i] = 1000 * (s + 1) + 100 * b + i;
    std::fill_n(h.accept, B * L, 0.375);
    std::fill_n(h.sample, B * (L + 1), 0.999);
    auto candidate = [&](int b, int s, int c, int id, float q) {
        const int i = (b * L + s) * N + c;
        h.candidates[i] = id;
        h.probs[i] = q;
    };
    for (int b = 0; b < B; ++b)
        for (int s = 0; s < L; ++s)
            candidate(b, s, N - 1, h.drafts[b * L + s], 1.f / 64);
    // First duplicate wins for the draft, even if invalid (batch 3).
    candidate(1, 0, 0, 1132, 1.f / 64);
    candidate(1, 0, N - 1, 1132, 0.5f);
    candidate(3, 0, 0, 1303, 1.25f);
    h.accept[3 * L] = 0.001;
    // r1 = 1/2. Of 62 positive residuals at step 1, draw index 31
    // (rank 32). Its first q is NaN, so the duplicate must be ignored.
    candidate(2, 0, N - 1, 1263, 1.f / 32);
    candidate(2, 1, 0, 2232, NAN);
    candidate(2, 1, 1, 2232, 0.25f);
    candidate(2, 1, 2, 2231, 0.25f);
    candidate(2, 1, N - 1, 2263, 0.5f);
    h.sample[2 * (L + 1) + 1] = 0.51;

    q4::Buffer<Batch> device(1);
    auto* d = device.ptr;
    struct Expected { int accepted, emitted; };
    constexpr Expected sparse[B]{{1, 2000}, {L, 4132}, {1, 2232}, {0, 1303}};
    constexpr Expected one_hot[B]{{1, 2000}, {0, 1131}, {0, 1262}, {1, 2302}};
    auto run = [&](Batch& output, int mode, bool direct) {
        Q4_CHECK(cudaMemcpyAsync(d, &h, sizeof(h), cudaMemcpyHostToDevice, stream));
        launch_dflash_verify_topk_test(d->vals, d->ids, d->drafts,
            mode == 1 ? nullptr : (direct ? d->slot_ids : d->candidates),
            mode == 2 ? nullptr : (direct ? d->slot_probs : d->probs),
            d->temps, d->ks, d->ps, d->accept, d->sample, B, L, K, d->starts,
            d->results, d->counts, d->accepted, d->anchors, d->prefixes, stream,
            direct ? d->slots : nullptr, direct ? S : 0);
        Q4_CHECK(cudaMemcpyAsync(&output, d, sizeof(output), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));
    };
    for (int mode = 0; mode < 3; ++mode) {
        run(got, mode, false);
        for (int b = 0; b < B; ++b) {
            const auto [n, token] = mode == 0 ? sparse[b] : one_hot[b];
            const auto& r = got.results[b];
            const auto where = "top-k verify mode " + std::to_string(mode) + " batch " + std::to_string(b);
            require(r.drafted == L && r.accepted == n && r.rejected == L - n &&
                    r.needs_rollback == (n < L) && r.emitted_token == token &&
                    got.counts[b] == n + 1 && got.accepted[b] == n && got.anchors[b] == token &&
                    got.prefixes[b] == h.starts[b] + n + 1, where + " state");
            for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i)
                require(r.committed_tokens[i] == (i < n ? h.drafts[b * L + i] : i == n ? token : 0),
                        where + " committed token " + std::to_string(i));
        }
    }
    // Reuse a padded slot table across reordered, repeated and invalid indices.
    // Invalid slots on lanes 1 and 2 must not clamp to their valid tables at 0 and S-1.
    constexpr int maps[][B]{{4, 0, S - 1, 2}, {S - 1, 2, S - 1, 0}, {4, -1, S, 2}};
    std::fill_n(h.slot_probs, S * stride, NAN);
    for (int b = 0; b < B; ++b) {
        const int dst = maps[0][b] * stride;
        std::copy_n(h.candidates + b * L * N, L * N, h.slot_ids + dst);
        std::copy_n(h.probs + b * L * N, L * N, h.slot_probs + dst);
    }
    Batch compact{};
    for (const auto& map : maps) {
        std::copy_n(map, B, h.slots);
        // Host equivalent of the gather operation, including zero-filled padding.
        for (int b = 0; b < B; ++b) {
            const int slot = map[b];
            const bool valid = slot >= 0 && slot < S;
            for (int i = 0; i < L * N; ++i) {
                h.candidates[b * L * N + i] = valid ? h.slot_ids[slot * stride + i] : 0;
                h.probs[b * L * N + i] = valid ? h.slot_probs[slot * stride + i] : 0.f;
            }
        }
        run(compact, 0, false);
        run(got, 0, true);
        require(std::memcmp(h.slot_ids, got.slot_ids, sizeof(h.slot_ids)) == 0 &&
                std::memcmp(h.slot_probs, got.slot_probs, sizeof(h.slot_probs)) == 0,
                "top-k verify changed slot inputs");
        for (int b = 0; b < B; ++b) {
            require(std::memcmp(&got.results[b], &compact.results[b], sizeof(got.results[b])) == 0 &&
                    got.counts[b] == compact.counts[b] && got.accepted[b] == compact.accepted[b] &&
                    got.anchors[b] == compact.anchors[b] && got.prefixes[b] == compact.prefixes[b],
                    "top-k verify batch " + std::to_string(b) + " slot " + std::to_string(map[b]));
        }
    }

    // Exact FP64 Block Verification reference matching dflash_verify_stochastic_from_topk_kernel
    // for any draft length gamma in [0..7], mixed greedy/stochastic lanes, and sparse/direct slots.
    auto verify_lane_cpu_ref = [&](const float* vals, const int32_t* ids, const int32_t* drafts,
                                   const int32_t* cands, const float* probs, float temp,
                                   int req_k, float top_p, const double* u_acc, const double* u_samp,
                                   int b, int batch_stride, int gamma, int k_max) {
        const int eff_k = (temp <= 0.0f) ? 1 : ((req_k > 0 && req_k < k_max) ? req_k : k_max);
        double p_tbl[kEngineDFlash2MaxBlockSize][64]{};
        int32_t id_tbl[kEngineDFlash2MaxBlockSize][64]{};
        int ak_tbl[kEngineDFlash2MaxBlockSize]{};
        float q_tbl[kEngineDFlash2MaxDraftLen][64]{};
        double draft_p[kEngineDFlash2MaxDraftLen]{};
        float draft_q[kEngineDFlash2MaxDraftLen]{};

        for (int s = 0; s <= gamma; ++s) {
            const size_t off = (static_cast<size_t>(s) * static_cast<size_t>(batch_stride) +
                                static_cast<size_t>(b)) * static_cast<size_t>(k_max);
            ak_tbl[s] = dflash_target_topk_row_cpu(
                std::span<const float>(vals + off, static_cast<size_t>(eff_k)),
                std::span<const int32_t>(ids + off, static_cast<size_t>(eff_k)),
                temp, top_p, p_tbl[s], id_tbl[s]);
            if (s < gamma) {
                const int32_t dtok = drafts[static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                            static_cast<size_t>(s)];
                const int ak = ak_tbl[s];
                double dp = 0.0;
                for (int i = 0; i < ak; ++i) {
                    if (id_tbl[s][i] == dtok) {
                        dp = p_tbl[s][i];
                        break;
                    }
                }
                draft_p[s] = dp;
                auto lookup_q = [&](int32_t tok) -> float {
                    if (!cands || !probs) return (tok == dtok) ? 1.0f : 0.0f;
                    const size_t row_base =
                        (static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                         static_cast<size_t>(s)) * static_cast<size_t>(N);
                    for (int c = 0; c < N; ++c) {
                        if (cands[row_base + static_cast<size_t>(c)] == tok) {
                            const float v = probs[row_base + static_cast<size_t>(c)];
                            return (std::isfinite(v) && v > 0.0f && v <= 1.0f) ? v : 0.0f;
                        }
                    }
                    return 0.0f;
                };
                draft_q[s] = lookup_q(dtok);
                for (int i = 0; i < ak; ++i) {
                    q_tbl[s][i] = lookup_q(id_tbl[s][i]);
                }
            }
        }

        auto clamp_u = [](double u) -> double {
            if (std::isnan(u) || u < 0.0) return 0.0;
            if (u >= 1.0) return 0.9999999999999999;
            return u;
        };
        auto residual_mass = [&](int row, double scale) -> double {
            double R = 0.0;
            for (int i = 0; i < ak_tbl[row]; ++i) {
                const double diff = scale * p_tbl[row][i] - static_cast<double>(q_tbl[row][i]);
                if (diff > 0.0) R += diff;
            }
            return R;
        };

        double r[kEngineDFlash2MaxBlockSize]{};
        r[0] = 1.0;
        for (int s = 1; s <= gamma; ++s) {
            const double qs = static_cast<double>(draft_q[s - 1]);
            r[s] = (qs > 0.0) ? std::fmin(r[s - 1] * (draft_p[s - 1] / qs), 1.0) : 0.0;
        }
        int k = 0;
        double residual_scale = 1.0;
        double cached_R = -1.0;
        for (int s = gamma; s >= 1; --s) {
            const double rs = r[s];
            const double coin = clamp_u(u_acc[static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                              static_cast<size_t>(s - 1)]);
            if (rs <= 0.0 || coin >= rs) continue;
            if (s == gamma) {
                k = gamma;
                residual_scale = rs;
                break;
            }
            if (rs >= 1.0) {
                k = s;
                residual_scale = 1.0;
                cached_R = -1.0;
                break;
            }
            const double R = residual_mass(s, rs);
            const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
            if (coin < accept_prob) {
                k = s;
                residual_scale = rs;
                cached_R = R;
                break;
            }
        }

        const double u_fin = clamp_u(u_samp[static_cast<size_t>(b) * static_cast<size_t>(gamma + 1) +
                                            static_cast<size_t>(k)]);
        auto sample_pure_p = [&]() -> int32_t {
            int32_t last_nz = id_tbl[k][0];
            double cdf = 0.0;
            for (int i = 0; i < ak_tbl[k]; ++i) {
                if (p_tbl[k][i] > 0.0) {
                    last_nz = id_tbl[k][i];
                    cdf += p_tbl[k][i];
                    if (cdf > u_fin) return last_nz;
                }
            }
            return last_nz;
        };
        int32_t emitted = id_tbl[k][0];
        if (k == gamma || temp <= 0.0f || eff_k <= 1) {
            emitted = sample_pure_p();
        } else {
            const double Z = (cached_R >= 0.0) ? cached_R : residual_mass(k, residual_scale);
            if (Z > 0.0) {
                const double thresh = u_fin * Z;
                int32_t last_nz = id_tbl[k][0];
                double cdf = 0.0;
                bool picked = false;
                for (int i = 0; i < ak_tbl[k]; ++i) {
                    const double wi = std::fmax(
                        residual_scale * p_tbl[k][i] - static_cast<double>(q_tbl[k][i]), 0.0);
                    if (wi > 0.0) {
                        last_nz = id_tbl[k][i];
                        cdf += wi;
                        if (cdf > thresh) {
                            emitted = last_nz;
                            picked = true;
                            break;
                        }
                    }
                }
                if (!picked) emitted = last_nz;
            } else {
                emitted = sample_pure_p();
            }
        }

        DFlash2VerifyDeviceOutput ref{};
        ref.drafted = gamma;
        ref.accepted = k;
        ref.rejected = gamma - k;
        ref.needs_rollback = (k < gamma) ? 1 : 0;
        ref.emitted_token = emitted;
        for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
            if (i < k) {
                ref.committed_tokens[i] =
                    drafts[static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                           static_cast<size_t>(i)];
            } else if (i == k) {
                ref.committed_tokens[i] = emitted;
            } else {
                ref.committed_tokens[i] = 0;
            }
        }
        return ref;
    };

    // Mixed-width / ragged draft-count boundary checks: gamma in {0, 1, 3, 7},
    // covering AR lanes (gamma=0), short tails (gamma=1), standard (gamma=3), and full (gamma=7).
    auto check_gamma_batch = [&](int batch_b, int gamma, bool use_direct_slots,
                                 const std::string& tag) {
        constexpr int kW = 64;
        constexpr int kSlots = 8;
        const int steps = gamma + 1;
        std::vector<float> vals(static_cast<size_t>(steps * batch_b * kW));
        std::vector<int32_t> ids(static_cast<size_t>(steps * batch_b * kW));
        std::vector<int32_t> drafts(static_cast<size_t>(std::max(1, batch_b * gamma)));
        std::vector<int32_t> cands(static_cast<size_t>(std::max(1, batch_b * gamma * N)), -1);
        std::vector<float> probs(static_cast<size_t>(std::max(1, batch_b * gamma * N)), 0.0f);
        std::vector<int32_t> slots(static_cast<size_t>(batch_b), 0);
        std::vector<int32_t> slot_ids(static_cast<size_t>(kSlots * stride), -1);
        std::vector<float> slot_probs(static_cast<size_t>(kSlots * stride), 0.0f);
        std::vector<float> temps(static_cast<size_t>(batch_b));
        std::vector<int32_t> ks(static_cast<size_t>(batch_b));
        std::vector<float> ps(static_cast<size_t>(batch_b));
        std::vector<int32_t> starts(static_cast<size_t>(batch_b));
        std::vector<double> u_acc(static_cast<size_t>(std::max(1, batch_b * gamma)));
        std::vector<double> u_samp(static_cast<size_t>(batch_b * steps));

        std::mt19937_64 rng(0xD5A20000ULL + static_cast<uint64_t>(gamma * 97 + batch_b * 13));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const float temp_pool[4] = {0.0f, 0.7f, 1.0f, 1.25f};
        const int32_t k_pool[4] = {64, 20, 32, 12};
        const float p_pool[4] = {1.0f, 0.95f, 0.85f, 0.55f};

        for (int b = 0; b < batch_b; ++b) {
            temps[static_cast<size_t>(b)] = temp_pool[b % 4];
            ks[static_cast<size_t>(b)] = k_pool[b % 4];
            ps[static_cast<size_t>(b)] = p_pool[b % 4];
            starts[static_cast<size_t>(b)] = 10 + 7 * b;
            slots[static_cast<size_t>(b)] = (b == batch_b - 1 && use_direct_slots) ? -1 : ((b * 3 + 1) % kSlots);
            for (int s = 0; s < steps; ++s) {
                const size_t off = (static_cast<size_t>(s) * static_cast<size_t>(batch_b) +
                                    static_cast<size_t>(b)) * static_cast<size_t>(kW);
                for (int i = 0; i < kW; ++i) {
                    ids[off + static_cast<size_t>(i)] = 500 * (s + 1) + 100 * b + i;
                    vals[off + static_cast<size_t>(i)] = 3.0f - 0.14f * static_cast<float>(i);
                }
                u_samp[static_cast<size_t>(b * steps + s)] = u01(rng);
            }
            for (int s = 0; s < gamma; ++s) {
                const int pick_rank = (b + s) % 5;
                const int32_t dtok = 500 * (s + 1) + 100 * b + pick_rank;
                drafts[static_cast<size_t>(b * gamma + s)] = dtok;
                u_acc[static_cast<size_t>(b * gamma + s)] = u01(rng);
                const size_t cb = static_cast<size_t>((b * gamma + s) * N);
                // Populate 4-entry sparse proposal summing to 1.0 on exact 2^-24 multiples.
                const float q4[4] = {0.5f, 0.25f, 0.125f, 0.125f};
                for (int c = 0; c < 4; ++c) {
                    const int32_t cid = 500 * (s + 1) + 100 * b + ((pick_rank + c) % 6);
                    cands[cb + static_cast<size_t>(c)] = cid;
                    probs[cb + static_cast<size_t>(c)] = q4[c];
                }
                const int sl = slots[static_cast<size_t>(b)];
                if (use_direct_slots && sl >= 0 && sl < kSlots) {
                    const size_t sb =
                        static_cast<size_t>(sl * stride + s * N);
                    std::copy_n(cands.data() + cb, N, slot_ids.data() + sb);
                    std::copy_n(probs.data() + cb, N, slot_probs.data() + sb);
                }
            }
        }
        // In direct-slot mode, zero out compact cands/probs for any invalid slot to match kernel contract.
        if (use_direct_slots && gamma > 0) {
            for (int b = 0; b < batch_b; ++b) {
                if (slots[static_cast<size_t>(b)] < 0 || slots[static_cast<size_t>(b)] >= kSlots) {
                    std::fill_n(cands.data() + static_cast<size_t>(b * gamma * N), gamma * N, 0);
                    std::fill_n(probs.data() + static_cast<size_t>(b * gamma * N), gamma * N, 0.0f);
                }
            }
        }

        q4::Buffer<float> d_vals(vals.size()), d_temps(temps.size()), d_ps(ps.size());
        q4::Buffer<int32_t> d_ids(ids.size()), d_drafts(drafts.size()), d_ks(ks.size()),
            d_starts(starts.size()), d_counts(batch_b), d_accepted(batch_b),
            d_anchors(batch_b), d_prefixes(batch_b);
        q4::Buffer<int32_t> d_cands(use_direct_slots ? slot_ids.size() : cands.size());
        q4::Buffer<float> d_probs(use_direct_slots ? slot_probs.size() : probs.size());
        q4::Buffer<int32_t> d_slots(slots.size());
        q4::Buffer<double> d_uacc(u_acc.size()), d_usamp(u_samp.size());
        q4::Buffer<DFlash2VerifyDeviceOutput> d_res(batch_b);

        Q4_CHECK(cudaMemcpyAsync(d_vals.ptr, vals.data(), d_vals.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_ids.ptr, ids.data(), d_ids.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_drafts.ptr, drafts.data(), d_drafts.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_temps.ptr, temps.data(), d_temps.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_ks.ptr, ks.data(), d_ks.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_ps.ptr, ps.data(), d_ps.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_starts.ptr, starts.data(), d_starts.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_uacc.ptr, u_acc.data(), d_uacc.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_usamp.ptr, u_samp.data(), d_usamp.bytes(), cudaMemcpyHostToDevice, stream));
        if (use_direct_slots) {
            Q4_CHECK(cudaMemcpyAsync(d_cands.ptr, slot_ids.data(), d_cands.bytes(), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_probs.ptr, slot_probs.data(), d_probs.bytes(), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_slots.ptr, slots.data(), d_slots.bytes(), cudaMemcpyHostToDevice, stream));
        } else {
            Q4_CHECK(cudaMemcpyAsync(d_cands.ptr, cands.data(), d_cands.bytes(), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_probs.ptr, probs.data(), d_probs.bytes(), cudaMemcpyHostToDevice, stream));
        }

        launch_dflash_verify_topk_test(
            d_vals.ptr, d_ids.ptr, d_drafts.ptr,
            gamma > 0 ? d_cands.ptr : nullptr,
            gamma > 0 ? d_probs.ptr : nullptr,
            d_temps.ptr, d_ks.ptr, d_ps.ptr, d_uacc.ptr, d_usamp.ptr,
            batch_b, gamma, kW, d_starts.ptr, d_res.ptr,
            d_counts.ptr, d_accepted.ptr, d_anchors.ptr, d_prefixes.ptr, stream,
            (use_direct_slots && gamma > 0) ? d_slots.ptr : nullptr,
            (use_direct_slots && gamma > 0) ? kSlots : 0);

        std::vector<DFlash2VerifyDeviceOutput> h_res(static_cast<size_t>(batch_b));
        std::vector<int32_t> h_counts(static_cast<size_t>(batch_b)),
            h_acc(static_cast<size_t>(batch_b)),
            h_anch(static_cast<size_t>(batch_b)),
            h_pref(static_cast<size_t>(batch_b));
        Q4_CHECK(cudaMemcpyAsync(h_res.data(), d_res.ptr, d_res.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(h_counts.data(), d_counts.ptr, d_counts.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(h_acc.data(), d_accepted.ptr, d_accepted.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(h_anch.data(), d_anchors.ptr, d_anchors.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(h_pref.data(), d_prefixes.ptr, d_prefixes.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));

        for (int b = 0; b < batch_b; ++b) {
            const auto ref = verify_lane_cpu_ref(
                vals.data(), ids.data(), drafts.data(),
                gamma > 0 ? cands.data() : nullptr,
                gamma > 0 ? probs.data() : nullptr,
                temps[static_cast<size_t>(b)], ks[static_cast<size_t>(b)],
                ps[static_cast<size_t>(b)], u_acc.data(), u_samp.data(),
                b, batch_b, gamma, kW);
            const auto& r = h_res[static_cast<size_t>(b)];
            const std::string where = tag + " lane=" + std::to_string(b);
            require(r.drafted == ref.drafted && r.accepted == ref.accepted &&
                        r.rejected == ref.rejected && r.needs_rollback == ref.needs_rollback &&
                        r.emitted_token == ref.emitted_token &&
                        h_counts[static_cast<size_t>(b)] == ref.accepted + 1 &&
                        h_acc[static_cast<size_t>(b)] == ref.accepted &&
                        h_anch[static_cast<size_t>(b)] == ref.emitted_token &&
                        h_pref[static_cast<size_t>(b)] == starts[static_cast<size_t>(b)] + ref.accepted + 1,
                    where + " mismatch vs FP64 Block Verification reference");
            for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
                require(r.committed_tokens[i] == ref.committed_tokens[i],
                        where + " committed_tokens[" + std::to_string(i) + "] mismatch");
            }
        }
    };

    check_gamma_batch(4, 0, false, "ar_gamma0_b4");
    check_gamma_batch(6, 1, false, "short_gamma1_b6_compact");
    check_gamma_batch(6, 1, true, "short_gamma1_b6_direct");
    check_gamma_batch(5, 3, true, "mid_gamma3_b5_direct");
    check_gamma_batch(4, 7, false, "full_gamma7_b4_compact");
    check_gamma_batch(4, 7, true, "full_gamma7_b4_direct");
    // Heterogeneous ragged-width per-lane check: gamma_b in {0, 1, 3, 7}.
    for (int g : {0, 1, 3, 7}) {
        check_gamma_batch(1, g, false, "ragged_lane_gamma" + std::to_string(g));
    }
    std::cout << "[PASS] DFlash2 top-k verification, sparse, one-hot, direct-slot, and mixed-width gamma={0,1,3,7}\n";
}

void check_top16_merge(cudaStream_t stream) {
    // A list from each of 16 warps must survive the first merge. The last
    // 52 lists also exercise the second pass over a 564-block draft head.
    constexpr int k = static_cast<int>(kDFlash2SelectorTopK);
    constexpr int rows = 20, blocks = 564, width = blocks * k;
    struct Entry { float score; int32_t id; };
    const auto better = [](Entry a, Entry b) {
        return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    std::vector<float> scores(rows * width), output(rows * k);
    std::vector<int32_t> ids(rows * width), output_ids(rows * k);
    std::vector<Entry> row(width), expected(rows * k);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            auto list = row.begin() + b * k;
            for (int j = 0; j < k; ++j) {
                int score = 0;  // Row 1 is all ties, resolved by ID.
                if (r == 0) score = (b < 512 && b % 32 == 7 ? 5000 + b : b) - j * 10000;
                if (r == 2) score = b * k - j;
                if (r == 3) score = (b * 37 + j * 11) % 29;
                if (r >= 4) score = (b / 32 == r - 4 ? 10000 : 0) + b - j * 1000;
                list[j] = {static_cast<float>(score), (b * k + j) * 101 % width};
            }
            std::sort(list, list + k, better);
        }
        for (int i = 0; i < width; ++i) {
            scores[r * width + i] = row[i].score;
            ids[r * width + i] = row[i].id;
        }
        std::partial_sort(row.begin(), row.begin() + k, row.end(), better);
        std::copy_n(row.begin(), k, expected.begin() + r * k);
    }
    q4::Buffer<float> d_scores(scores.size()), d_output(output.size());
    q4::Buffer<int32_t> d_ids(ids.size()), d_output_ids(output_ids.size());
    Q4_CHECK(cudaMemcpyAsync(d_scores.ptr, scores.data(), d_scores.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_ids.ptr, ids.data(), d_ids.bytes(), cudaMemcpyHostToDevice, stream));
    launch_dflash2_merge_top16(d_scores.ptr, d_ids.ptr, d_output.ptr, d_output_ids.ptr,
                               rows, blocks, stream);
    Q4_CHECK(cudaMemcpyAsync(output.data(), d_output.ptr, d_output.bytes(), cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaMemcpyAsync(output_ids.data(), d_output_ids.ptr, d_output_ids.bytes(), cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < rows * k; ++i) {
        require(output[i] == expected[i].score && output_ids[i] == expected[i].id,
                "draft Top-16 mismatch at row " + std::to_string(i / k) +
                ", rank " + std::to_string(i % k));
    }
    std::cout << "[PASS] DFlash2 Top-16 merge, " << rows * k << " scores and token IDs\n";
}

void check_draft_draw(const int32_t* ids, const float* q, double u, int32_t token) {
    double cdf = 0.0;
    int32_t drawn = -1;
    for (size_t i = 0; i < kDFlash2SelectorTopK; ++i) {
        require(std::find(ids, ids + i, ids[i]) == ids + i, "duplicate ID in draft top-k row");
        require(q[i] >= 0 && q[i] <= 1 && std::floor(q[i] * 0x1p24) == q[i] * 0x1p24,
                "draft mass is off the FP32 grid");
        const double left = cdf;
        cdf += q[i];
        if (left <= u && u < cdf) drawn = ids[i];
    }
    require(cdf == 1.0 && drawn == token, "GPU draft draw must match stored distribution");
}

void check_selector_nucleus(cudaStream_t stream) {
    constexpr int k = kDFlash2SelectorTopK, rank = kDFlash2SelectorRank, rows = 8 * 7;
    // Exact synthetic scores isolate the production selector from upstream GEMM rounding.
    std::vector<uint16_t> hp(rows * rank), pred(k * rank), succ(k * rank);
    std::vector<int32_t> anchors(8), ids(rows * k), tokens(rows);
    std::vector<float> scores(rows * k), temps(8, 1.0f), top_ps(8, 0.95f), probs(rows * k), ea(8);
    std::vector<double> uniforms(rows);
    q4::Buffer<q4::BF16> dh(hp.size()), dp(pred.size()), ds(succ.size());
    q4::Buffer<int32_t> da(8), di(ids.size()), dt(rows);
    q4::Buffer<float> dv(scores.size()), dtemp(8), dtop(8), dq(probs.size()), de(8);
    q4::Buffer<double> du(rows);
    for (int i = 0; i < k; ++i) {
        pred[i * rank] = (i & 1) ? 0x3f80 : 0;  // BF16 1 or 0
        succ[i * rank] = (i & 2) ? 0x3e00 : 0;  // BF16 1/8 or 0
    }
    for (int r = 0; r < rows; ++r) {
        hp[r * rank] = (r & 1) ? 0x3f80 : 0;
        uniforms[r] = (r % 3 == 0) ? 0.0 : (r % 3 == 1 ? 0.5 : std::nextafter(1.0, 0.0));
        for (int c = 0; c < k; ++c) {
            ids[r * k + c] = k - 1 - c;
            // Top-p=.95 retains the first 14 of 15 tied tail slots, regardless of token ID.
            scores[r * k + c] = r % 2 == 0 ? (c == 0 ? 2.0f : 0.0f)
                                            : -0.25f * ((c * 5 + r) % k);
        }
    }
    auto upload = [&](auto& device, const auto& host) {
        Q4_CHECK(cudaMemcpyAsync(device.ptr, host.data(), device.bytes(), cudaMemcpyHostToDevice, stream));
    };
    upload(dh, hp);
    upload(dp, pred);
    upload(ds, succ);
    upload(da, anchors);
    upload(di, ids);
    upload(dv, scores);
    upload(dtemp, temps);
    upload(dtop, top_ps);
    upload(du, uniforms);

    DFlash2DraftParams p{};
    p.greedy = false;
    p.anchor_token_ids = da.ptr;
    p.temperatures = dtemp.ptr;
    p.top_ps = dtop.ptr;
    p.selector_uniforms = du.ptr;
    p.out_cand_ids = di.ptr;
    p.out_draft_tokens = dt.ptr;
    p.out_draft_probs = dq.ptr;
    p.out_expected_accept = de.ptr;
    auto run = [&](int batch, int gamma) {
        p.batch_size = batch;
        p.block_size = gamma + 1;
        Q4_CHECK(cudaMemsetAsync(dq.ptr, 0xff, dq.bytes(), stream));
        Q4_CHECK(cudaMemsetAsync(dt.ptr, 0xff, dt.bytes(), stream));
        Q4_CHECK(cudaMemsetAsync(de.ptr, 0xff, de.bytes(), stream));
        launch_dflash2_selector_test(p, dh.ptr, dv.ptr, dp.ptr, ds.ptr, stream);
        Q4_CHECK(cudaMemcpyAsync(tokens.data(), dt.ptr, dt.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(probs.data(), dq.ptr, dq.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(ea.data(), de.ptr, de.bytes(), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));
    };
    for (int gamma : {1, 3, 7}) {
        for (int batch = 1; batch <= 8; ++batch) {
            run(batch, gamma);
            for (int b = 0; b < batch; ++b) {
                const int row = b * gamma;
                std::vector<int32_t> want(gamma);
                std::vector<float> q(gamma * k);
                float expected = 0;
                dflash2_candidate_selector_cpu(
                    std::span<const uint16_t>(hp).subspan(row * rank),
                    std::span<const int32_t>(ids).subspan(row * k),
                    std::span<const float>(scores).subspan(row * k), pred, succ, anchors[b],
                    gamma, false, temps[b], std::span<const double>(uniforms).subspan(row),
                    want, q, k, rank, k, top_ps[b], &expected);
                const auto label = "selector B=" + std::to_string(batch) + " gamma=" +
                                   std::to_string(gamma) + " lane=" + std::to_string(b);
                require(std::equal(want.begin(), want.end(), tokens.begin() + row), label + " token");
                require(std::equal(q.begin(), q.end(), probs.begin() + row * k), label + " distribution");
                require(ea[b] == expected, label + " expected accept");
                for (int r = row; r < row + gamma; ++r) {
                    if (r % 2 == 0) {
                        require(probs[r * k + 14] > 0 && probs[r * k + 15] == 0,
                                label + " nucleus tie must favor lower candidate index");
                    }
                    check_draft_draw(ids.data() + r * k, probs.data() + r * k, uniforms[r], tokens[r]);
                }
            }
        }
    }
    // Exact CDF boundaries with reversed IDs. Avoid sorting nonfinite softmax values.
    static_assert(k == 16);
    std::fill(hp.begin(), hp.end(), 0);
    std::fill_n(scores.begin(), 6 * k, 0.0f);
    std::fill_n(scores.begin() + 6 * k, 3 * k, -std::numeric_limits<float>::infinity());
    top_ps[0] = top_ps[2] = 0.5f;
    top_ps[1] = 1.0f;
    for (int r = 0; r < 9; r += 3) {
        uniforms[r] = std::nextafter(0.125, 0.0);
        uniforms[r + 1] = 0.125;
        uniforms[r + 2] = std::nextafter(0.125, 1.0);
    }
    upload(dh, hp);
    upload(dv, scores);
    upload(dtop, top_ps);
    upload(du, uniforms);
    run(3, 3);
    constexpr int32_t want[] = {15, 14, 14, 14, 13, 13, 15, 15, 15};
    constexpr int kept[] = {8, 16, 1};
    constexpr float accept[] = {73.0f / 512, 273.0f / 4096, 3.0f};
    for (int r = 0; r < 9; ++r) {
        const int n = kept[r / 3];
        require(tokens[r] == want[r], "selector CDF boundary row " + std::to_string(r));
        for (int c = 0; c < k; ++c) {
            require(probs[r * k + c] == (c < n ? 1.0f / n : 0.0f),
                    "selector exact mass row " + std::to_string(r));
        }
    }
    require(std::equal(ea.begin(), ea.begin() + 3, accept), "selector exact expected accept");

    // Mixed greedy + stochastic temperatures/top_ps across lanes at short tail gamma=1 and gamma=3.
    {
        const float mix_temps[4] = {0.0f, 0.7f, 1.0f, 1.25f};
        const float mix_top_ps[4] = {1.0f, 0.8f, 0.95f, 0.5f};
        for (int b = 0; b < 4; ++b) {
            temps[static_cast<size_t>(b)] = mix_temps[b];
            top_ps[static_cast<size_t>(b)] = mix_top_ps[b];
        }
        for (int r = 0; r < 12; ++r) {
            hp[static_cast<size_t>(r * rank)] = (r & 1) ? 0x3f80 : 0;
            uniforms[static_cast<size_t>(r)] = 0.17 * static_cast<double>((r % 5) + 1);
            for (int c = 0; c < k; ++c) {
                scores[static_cast<size_t>(r * k + c)] = 1.5f - 0.19f * static_cast<float>((c * 3 + r) % k);
            }
        }
        upload(dh, hp);
        upload(dv, scores);
        upload(dtemp, temps);
        upload(dtop, top_ps);
        upload(du, uniforms);
        for (int gamma : {1, 3}) {
            run(4, gamma);
            for (int b = 0; b < 4; ++b) {
                const int row = b * gamma;
                std::vector<int32_t> want(static_cast<size_t>(gamma));
                std::vector<float> q(static_cast<size_t>(gamma * k));
                float expected = 0.0f;
                const bool lane_greedy = !(temps[static_cast<size_t>(b)] > 0.0f);
                dflash2_candidate_selector_cpu(
                    std::span<const uint16_t>(hp).subspan(static_cast<size_t>(row * rank)),
                    std::span<const int32_t>(ids).subspan(static_cast<size_t>(row * k)),
                    std::span<const float>(scores).subspan(static_cast<size_t>(row * k)),
                    pred, succ, anchors[static_cast<size_t>(b)],
                    static_cast<size_t>(gamma), lane_greedy, temps[static_cast<size_t>(b)],
                    std::span<const double>(uniforms).subspan(static_cast<size_t>(row)),
                    want, q, k, rank, k, top_ps[static_cast<size_t>(b)], &expected);
                const auto label = "mixed-temp selector gamma=" + std::to_string(gamma) +
                                   " lane=" + std::to_string(b);
                require(std::equal(want.begin(), want.end(), tokens.begin() + row), label + " token");
                require(std::equal(q.begin(), q.end(), probs.begin() + row * k), label + " distribution");
                require(std::fabs(ea[static_cast<size_t>(b)] - expected) < 1e-5f, label + " expected accept");
                if (!lane_greedy) {
                    for (int r = row; r < row + gamma; ++r) {
                        check_draft_draw(ids.data() + r * k, probs.data() + r * k,
                                         uniforms[static_cast<size_t>(r)], tokens[static_cast<size_t>(r)]);
                    }
                }
            }
        }
    }
    std::cout << "[PASS] DFlash2 selector T=1 p=.95 B=1..8 gamma=1,3,7 + mixed-temp boundary\n";
}

void pread_all(int fd, size_t off, std::span<std::byte> out) {
    while (!out.empty()) {
        const ssize_t n = ::pread(fd, out.data(), out.size(), static_cast<off_t>(off));
        if (n <= 0) throw std::runtime_error("pread failed");
        out = out.subspan(static_cast<size_t>(n));
        off += static_cast<size_t>(n);
    }
}

std::vector<uint16_t> read_target_bf16_tensor(const std::filesystem::path& shard_path,
                                              const std::string& name) {
    const auto hdr = q4::read_safetensors_header(shard_path);
    const auto& tv = hdr.tensors.at(name);
    require(tv.dtype == "BF16", "expected BF16 target tensor: " + name);
    std::vector<uint16_t> buf(tv.bytes / 2u);
    const int fd = ::open(shard_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    require(fd >= 0, "failed to open " + shard_path.string());
    try {
        pread_all(fd, tv.offset,
                  std::as_writable_bytes(std::span<uint16_t>(buf)));
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    return buf;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--verify-only") {
            q4::Stream stream;
            check_topk_verify(stream);
            check_selector_nucleus(stream);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--merge-only") {
            q4::Stream stream;
            check_top16_merge(stream);
            return 0;
        }
        auto env_path = [](const char* name) -> std::filesystem::path {
            if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') {
                return std::filesystem::path(v);
            }
            return {};
        };
        const std::filesystem::path dflash_dir =
            (argc >= 2 && argv[1][0] != '\0') ? std::filesystem::path(argv[1])
                                              : env_path("Q4_DFLASH_MODEL_DIR");
        const std::filesystem::path target_model_dir =
            (argc >= 3 && argv[2][0] != '\0') ? std::filesystem::path(argv[2])
                                              : env_path("Q4_MODEL_DIR");
        const std::filesystem::path target_shard32 =
            target_model_dir.empty()
                ? std::filesystem::path{}
                : (target_model_dir / "model-00032-of-00033.safetensors");

        if (dflash_dir.empty() || target_shard32.empty() ||
            !std::filesystem::exists(resolve_dflash2_safetensors_path(dflash_dir)) ||
            !std::filesystem::exists(target_shard32)) {
            std::cout << "[SKIP] DFlash2 GPU test (set Q4_DFLASH_MODEL_DIR and Q4_MODEL_DIR, "
                         "or pass paths via CLI)\n";
            return 77;
        }

        q4::Stream stream;
        check_top16_merge(stream);
        check_selector_nucleus(stream);
        q4::Blas blas;
        blas.bind(stream);

        // 1. Load DFlash2 GPU model & shared target embed_tokens / lm_head.
        DFlash2Model model(dflash_dir.string(), /*max_kv_slots=*/16, /*max_batch_size=*/16, stream);
        const auto h_embed =
            read_target_bf16_tensor(target_shard32, "model.language_model.embed_tokens.weight");
        const auto h_lm_head =
            read_target_bf16_tensor(target_shard32, "lm_head.weight");

        q4::Buffer<q4::BF16> d_embed(h_embed.size());
        q4::Buffer<q4::BF16> d_lm_head(h_lm_head.size());
        Q4_CHECK(cudaMemcpyAsync(d_embed.ptr, h_embed.data(), d_embed.bytes(),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_lm_head.ptr, h_lm_head.data(), d_lm_head.bytes(),
                                 cudaMemcpyHostToDevice, stream));

        // 2. Build deterministic synthetic target_aux [P=4, 10240] BF16 (matching
        //    engine_dflash2_test.cpp & PyTorch reference vector) & test capture helper.
        constexpr int P = 4;
        constexpr int32_t kAnchor = 791;
        std::vector<uint16_t> h_aux(static_cast<size_t>(P) * kDFlash2TargetFeatureDim);
        for (size_t i = 0; i < h_aux.size(); ++i) {
            h_aux[i] = dflash2_f32_to_bf16_bits(std::sin(static_cast<float>(i) * 0.0013f) * 0.25f);
        }

        // Verify launch_dflash2_capture_layer assembles target_aux identically.
        q4::Buffer<q4::BF16> d_aux_captured(h_aux.size());
        q4::Buffer<q4::BF16> d_layer_in(static_cast<size_t>(P) * kDFlash2HiddenSize);
        for (int slot = 0; slot < 5; ++slot) {
            std::vector<uint16_t> h_slice(static_cast<size_t>(P) * kDFlash2HiddenSize);
            for (int t = 0; t < P; ++t) {
                std::copy_n(h_aux.data() + static_cast<size_t>(t) * kDFlash2TargetFeatureDim +
                                static_cast<size_t>(slot) * kDFlash2HiddenSize,
                            kDFlash2HiddenSize,
                            h_slice.data() + static_cast<size_t>(t) * kDFlash2HiddenSize);
            }
            Q4_CHECK(cudaMemcpyAsync(d_layer_in.ptr, h_slice.data(), d_layer_in.bytes(),
                                     cudaMemcpyHostToDevice, stream));
            launch_dflash2_capture_layer(d_layer_in.ptr, d_aux_captured.ptr, P, slot, stream);
        }

        // 3. Commit context KV on GPU (eager slot 0, and copy to slot 1).
        model.commit_context_kv(d_aux_captured.ptr, P, /*kv_slot=*/0, /*start_pos=*/0, blas.handle, stream);
        model.copy_kv_slot(0, 1, stream);

        // 4. Draft block (B=1, block_size=8, greedy) on GPU.
        q4::Buffer<int32_t> d_anchor(2);
        q4::Buffer<int32_t> d_slots(2);
        q4::Buffer<int32_t> d_prefix(2);
        q4::Buffer<int32_t> d_out_draft(14);
        q4::Buffer<int32_t> d_out_cands(14 * kDFlash2SelectorTopK);
        q4::Buffer<float> d_out_probs(14 * kDFlash2SelectorTopK);
        q4::Buffer<q4::BF16> d_out_hidden(16 * kDFlash2HiddenSize);

        const int32_t h_anchors[2] = {kAnchor, kAnchor};
        const int32_t h_slots[2] = {0, 1};
        const int32_t h_prefix[2] = {P, P};
        Q4_CHECK(cudaMemcpyAsync(d_anchor.ptr, h_anchors, sizeof(h_anchors), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_slots.ptr, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_prefix.ptr, h_prefix, sizeof(h_prefix), cudaMemcpyHostToDevice, stream));

        DFlash2DraftParams params{};
        params.target_embed_tokens = d_embed.ptr;
        params.target_lm_head = d_lm_head.ptr;
        params.anchor_token_ids = d_anchor.ptr;
        params.kv_slots = d_slots.ptr;
        params.prefix_lens = d_prefix.ptr;
        params.batch_size = 1;
        params.block_size = 8;
        params.greedy = true;
        params.out_draft_tokens = d_out_draft.ptr;
        params.out_cand_ids = d_out_cands.ptr;
        params.out_draft_probs = d_out_probs.ptr;
        params.out_final_hidden = d_out_hidden.ptr;

        model.draft_block(params, blas.handle, stream);
        stream.wait();

        std::vector<int32_t> gpu_draft(7);
        std::vector<uint16_t> gpu_hidden(8 * kDFlash2HiddenSize);
        Q4_CHECK(cudaMemcpy(gpu_draft.data(), d_out_draft.ptr, 7 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        Q4_CHECK(cudaMemcpy(gpu_hidden.data(), d_out_hidden.ptr,
                            gpu_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        // 5. Compare GPU final_hidden vs CPU FP32/BF16 reference, and verify 7/7 BIT-EXACT
        //    LM-head Top-16 + Low-Rank Candidate Selector exact match on GPU's own final_hidden.
        const auto cpu_w = load_dflash2_cpu_weights(dflash_dir);
        DFlash2CpuKvCache cpu_kv{};
        cpu_kv.init(cpu_w.cfg);
        dflash2_commit_context_cpu(cpu_w, cpu_kv, h_aux, P, 0);
        const auto cpu_res = dflash2_draft_block_cpu(
            cpu_w, cpu_kv, h_embed, /*target_lm_head=*/{}, kAnchor, P, 8, 0, true, 0.0f);

        double sum_abs = 0.0;
        double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
        float max_abs_diff = 0.0f;
        for (size_t i = 0; i < gpu_hidden.size(); ++i) {
            const float ga = dflash2_bf16_bits_to_f32(gpu_hidden[i]);
            const float ca = dflash2_bf16_bits_to_f32(cpu_res.final_hidden[i]);
            const float diff = std::fabs(ga - ca);
            if (diff > max_abs_diff) max_abs_diff = diff;
            sum_abs += diff;
            dot_ab += static_cast<double>(ga) * static_cast<double>(ca);
            norm_a += static_cast<double>(ga) * static_cast<double>(ga);
            norm_b += static_cast<double>(ca) * static_cast<double>(ca);
        }
        const double mean_abs_diff = sum_abs / static_cast<double>(gpu_hidden.size());
        const double cos_sim = dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-12);
        std::cout << "[PARITY] 5-layer final_hidden GPU vs CPU: cos_sim=" << cos_sim
                  << " mean_abs_diff=" << mean_abs_diff
                  << " max_abs_diff=" << max_abs_diff << "\n";
        // Note: DFlash2 real weights have ~1e4-1e6 residual channels where BF16 Tensor-Core vs
        // scalar-CPU reduction order shifts PyTorch CUDA vs CPU to cos_sim~0.972, mean_abs~0.213.
        require(cos_sim > 0.980, "GPU vs CPU final_hidden cosine similarity below 0.980");
        require(mean_abs_diff < 0.20, "GPU vs CPU final_hidden mean_abs_diff exceeded 0.20");

        // Exact 7/7 LM-head Top-16 + Low-Rank Selector check on gpu_hidden (zero 5-layer drift):
        std::vector<int32_t> gpu_cands(7u * kDFlash2SelectorTopK);
        Q4_CHECK(cudaMemcpy(gpu_cands.data(), d_out_cands.ptr,
                            gpu_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const auto gpu_pred_hidden = std::span<const uint16_t>(gpu_hidden)
                                         .subspan(kDFlash2HiddenSize, 7u * kDFlash2HiddenSize);
        std::vector<int32_t> cpu_cands(7u * kDFlash2SelectorTopK);
        std::vector<float> cpu_unary(7u * kDFlash2SelectorTopK);
        struct Cand {
            float val;
            int32_t id;
        };
        auto better = [](const Cand& a, const Cand& b) noexcept {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        };
        std::vector<Cand> top_buf(kDFlash2SelectorTopK);
        for (size_t e = 0; e < 7u; ++e) {
            const uint16_t* row_x = gpu_pred_hidden.data() + e * kDFlash2HiddenSize;
            size_t count = 0;
            for (size_t v = 0; v < kDFlash2VocabSize; ++v) {
                const uint16_t* row_w = h_lm_head.data() + v * kDFlash2HiddenSize;
                float acc = 0.0f;
                for (size_t d = 0; d < kDFlash2HiddenSize; ++d) {
                    acc += dflash2_bf16_bits_to_f32(row_x[d]) * dflash2_bf16_bits_to_f32(row_w[d]);
                }
                const Cand cand{dflash2_round_bf16_f32(acc), static_cast<int32_t>(v)};
                if (count < kDFlash2SelectorTopK) {
                    top_buf[count++] = cand;
                    for (size_t i = count - 1u; i > 0u && better(top_buf[i], top_buf[i - 1u]); --i) {
                        std::swap(top_buf[i], top_buf[i - 1u]);
                    }
                } else if (better(cand, top_buf[kDFlash2SelectorTopK - 1u])) {
                    top_buf[kDFlash2SelectorTopK - 1u] = cand;
                    for (size_t i = kDFlash2SelectorTopK - 1u; i > 0u && better(top_buf[i], top_buf[i - 1u]); --i) {
                        std::swap(top_buf[i], top_buf[i - 1u]);
                    }
                }
            }
            for (size_t c = 0; c < kDFlash2SelectorTopK; ++c) {
                cpu_unary[e * kDFlash2SelectorTopK + c] = top_buf[c].val;
                cpu_cands[e * kDFlash2SelectorTopK + c] = top_buf[c].id;
            }
        }
        std::vector<uint16_t> cpu_hp(7u * kDFlash2SelectorRank);
        dflash2_linear_bf16_cpu(gpu_pred_hidden, cpu_w.selector_hidden_proj, cpu_hp,
                                7u, kDFlash2SelectorRank, kDFlash2HiddenSize);
        std::vector<int32_t> cpu_sel_draft(7u);
        dflash2_candidate_selector_cpu(
            cpu_hp, cpu_cands, cpu_unary,
            cpu_w.selector_pred_codebook, cpu_w.selector_succ_codebook,
            kAnchor, 7u, /*greedy=*/true, 0.0f, {}, cpu_sel_draft, {});

        std::cout << "[PARITY] gpu_draft:";
        for (int32_t tok : gpu_draft) std::cout << " " << tok;
        std::cout << "\n[PARITY] cpu_sel_on_gpu_hidden:";
        for (int32_t tok : cpu_sel_draft) std::cout << " " << tok;
        std::cout << "\n";
        require(gpu_cands == cpu_cands, "GPU vs CPU LM-head Top-16 candidate IDs mismatch on gpu_hidden");
        require(gpu_draft == cpu_sel_draft, "GPU vs CPU 7/7 Low-Rank Selector draft tokens mismatch on gpu_hidden");

        // 6. Verify CUDA Graph capture & replay for commit_context_kv_device + draft_block.
        q4::Buffer<int32_t> d_num_tok(1);
        q4::Buffer<int32_t> d_slot_dev(1);
        q4::Buffer<int32_t> d_spos_dev(1);
        const int32_t one_n = 2, slot2 = 2, spos0 = 0;
        Q4_CHECK(cudaMemcpyAsync(d_num_tok.ptr, &one_n, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_slot_dev.ptr, &slot2, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_spos_dev.ptr, &spos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        stream.wait();

        // Warmup before capture
        model.commit_context_kv_device(d_aux_captured.ptr, P, d_num_tok.ptr, d_slot_dev.ptr,
                                       d_spos_dev.ptr, blas.handle, stream);
        model.draft_block(params, blas.handle, stream);
        stream.wait();

        cudaGraph_t graph{};
        cudaGraphExec_t graph_exec{};
        Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        model.commit_context_kv_device(d_aux_captured.ptr, P, d_num_tok.ptr, d_slot_dev.ptr,
                                       d_spos_dev.ptr, blas.handle, stream);
        model.draft_block(params, blas.handle, stream);
        Q4_CHECK(cudaStreamEndCapture(stream, &graph));
        Q4_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        // Replay & measure latency (commit+draft combined AND standalone draft_block).
        q4::Event ev_start, ev_stop;
        constexpr int kIters = 50;
        for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(graph_exec, stream));
        ev_start.record(stream);
        for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(graph_exec, stream));
        ev_stop.record(stream);
        const float commit_draft_ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);

        std::vector<int32_t> graph_draft(7);
        Q4_CHECK(cudaMemcpy(graph_draft.data(), d_out_draft.ptr, 7 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        require(graph_draft == gpu_draft, "CUDA Graph replay draft tokens diverged from eager");

        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);

        // Standalone draft_block CUDA Graph latency
        cudaGraph_t draft_graph{};
        cudaGraphExec_t draft_exec{};
        Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        model.draft_block(params, blas.handle, stream);
        Q4_CHECK(cudaStreamEndCapture(stream, &draft_graph));
        Q4_CHECK(cudaGraphInstantiate(&draft_exec, draft_graph, nullptr, nullptr, 0));
        for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(draft_exec, stream));
        ev_start.record(stream);
        for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(draft_exec, stream));
        ev_stop.record(stream);
        const float draft_only_ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);
        cudaGraphExecDestroy(draft_exec);
        cudaGraphDestroy(draft_graph);

        std::cout << "[PASS] DFlash2 GPU parity & CUDA Graph latency: "
                  << draft_only_ms << " ms/step (draft_only), "
                  << commit_draft_ms << " ms/step (commit+draft)\n";

        // 7. Draft-only W8A16 INT8 LM Head initialization, numerical match vs BF16, and CUDA Graph latency.
        require(!model.has_draft_lm_head_w8a16(),
                "has_draft_lm_head_w8a16() must be false before init_draft_lm_head_w8a16()");
        model.init_draft_lm_head_w8a16(d_lm_head.ptr, stream, /*force_w8=*/true);
        stream.wait();
        require(model.has_draft_lm_head_w8a16(),
                "has_draft_lm_head_w8a16() must be true after init_draft_lm_head_w8a16()");

        // Verify use_bf16_lm_head=true / draft_lm_head_mode=0 still reproduces BF16 gpu_draft bit-exact.
        DFlash2DraftParams bf16_forced_params = params;
        bf16_forced_params.use_bf16_lm_head = true;
        bf16_forced_params.draft_lm_head_mode = 0;
        model.draft_block(bf16_forced_params, blas.handle, stream);
        stream.wait();
        std::vector<int32_t> bf16_forced_draft(7);
        Q4_CHECK(cudaMemcpy(bf16_forced_draft.data(), d_out_draft.ptr,
                            7 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        require(bf16_forced_draft == gpu_draft,
                "use_bf16_lm_head=true diverged from baseline BF16 draft tokens");

        // Run explicit W8A16 mode (draft_lm_head_mode=1) -> uses W8A16 TC Top-16 kernel.
        DFlash2DraftParams w8_params = params;
        w8_params.use_bf16_lm_head = false;
        w8_params.draft_lm_head_mode = 1;
        model.draft_block(w8_params, blas.handle, stream);
        stream.wait();
        std::vector<int32_t> w8_draft(7);
        std::vector<int32_t> w8_cands(7u * kDFlash2SelectorTopK);
        Q4_CHECK(cudaMemcpy(w8_draft.data(), d_out_draft.ptr,
                            7 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        Q4_CHECK(cudaMemcpy(w8_cands.data(), d_out_cands.ptr,
                            w8_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::cout << "[PARITY] w8a16_draft:";
        for (int32_t tok : w8_draft) std::cout << " " << tok;
        std::cout << "\n";

        // Verify 112/112 BIT-EXACT GPU W8A16 Top-16 + 7/7 BIT-EXACT selector vs CPU W8A16 oracle on gpu_hidden.
        {
            std::vector<int8_t> cpu_w8(kDFlash2VocabSize * kDFlash2HiddenSize);
            std::vector<float> cpu_w8_scales(kDFlash2VocabSize);
            dflash2_quantize_lm_head_w8_cpu(h_lm_head, cpu_w8, cpu_w8_scales,
                                            kDFlash2VocabSize, kDFlash2HiddenSize);
            std::vector<float> cpu_w8_unary(7u * kDFlash2SelectorTopK);
            std::vector<int32_t> cpu_w8_cands(7u * kDFlash2SelectorTopK);
            dflash2_lm_head_w8_topk_cpu(gpu_pred_hidden, cpu_w8, cpu_w8_scales,
                                        cpu_w8_unary, cpu_w8_cands,
                                        7u, kDFlash2VocabSize, kDFlash2HiddenSize, kDFlash2SelectorTopK);
            require(w8_cands == cpu_w8_cands,
                    "GPU vs CPU W8A16 LM-head Top-16 candidate IDs mismatch on gpu_hidden");

            std::vector<int32_t> cpu_w8_draft(7u);
            dflash2_candidate_selector_cpu(
                cpu_hp, cpu_w8_cands, cpu_w8_unary,
                cpu_w.selector_pred_codebook, cpu_w.selector_succ_codebook,
                kAnchor, 7u, /*greedy=*/true, 0.0f, {}, cpu_w8_draft, {});
            require(w8_draft == cpu_w8_draft,
                    "GPU vs CPU W8A16 7/7 Low-Rank Selector draft tokens mismatch on gpu_hidden");

            int bf16_match = 0;
            for (int e = 0; e < 7; ++e) {
                if (w8_draft[static_cast<size_t>(e)] == gpu_draft[static_cast<size_t>(e)]) ++bf16_match;
            }
            std::cout << "[PARITY] W8A16 GPU vs CPU oracle: 112/112 exact cands, 7/7 exact draft; "
                      << "vs BF16 draft: " << bf16_match << "/7\n";
            require(bf16_match >= 6,
                    "W8A16 draft_block diverged from BF16 on more than 1 near-tie slot");

            // Use the batched hidden states as the CPU input. Changing the
            // upstream GEMM shape to B=1 can perturb near-tied candidates.
            auto check_wide_head = [&](int batch, int blk) {
                const int gamma = blk - 1;
                const size_t lane_ids = gamma * kDFlash2SelectorTopK;
                const size_t lane_hidden = blk * kDFlash2HiddenSize;
                std::vector<int32_t> anchors(batch, kAnchor), slots(batch), prefixes(batch, P);
                q4::Buffer<int32_t> da(batch), ds(batch), dp(batch), dt(batch * gamma), dc(batch * lane_ids);
                q4::Buffer<q4::BF16> dh(batch * lane_hidden);
                for (int b = 0; b < batch; ++b) {
                    slots[b] = 8 + b;
                    model.copy_kv_slot(0, slots[b], stream);
                }
                Q4_CHECK(cudaMemcpyAsync(da.ptr, anchors.data(), da.bytes(), cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(ds.ptr, slots.data(), ds.bytes(), cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(dp.ptr, prefixes.data(), dp.bytes(), cudaMemcpyHostToDevice, stream));
                auto p = w8_params;
                p.batch_size = batch;
                p.block_size = blk;
                p.draft_weights_w8_mode = 0;
                p.anchor_token_ids = da.ptr;
                p.kv_slots = ds.ptr;
                p.prefix_lens = dp.ptr;
                p.out_draft_tokens = dt.ptr;
                p.out_cand_ids = dc.ptr;
                p.out_draft_probs = nullptr;
                p.out_final_hidden = dh.ptr;
                model.draft_block(p, blas.handle, stream);
                std::vector<uint16_t> hidden(dh.count);
                std::vector<int32_t> ids(dc.count), tokens(dt.count);
                Q4_CHECK(cudaMemcpyAsync(hidden.data(), dh.ptr, dh.bytes(), cudaMemcpyDeviceToHost, stream));
                Q4_CHECK(cudaMemcpyAsync(ids.data(), dc.ptr, dc.bytes(), cudaMemcpyDeviceToHost, stream));
                Q4_CHECK(cudaMemcpyAsync(tokens.data(), dt.ptr, dt.bytes(), cudaMemcpyDeviceToHost, stream));
                stream.wait();

                // Identical lanes let us compute the full-vocabulary oracle once.
                const auto pred = std::span<const uint16_t>(hidden).subspan(
                    kDFlash2HiddenSize, gamma * kDFlash2HiddenSize);
                std::vector<int32_t> ref_ids(lane_ids), ref_tokens(gamma);
                std::vector<float> scores(lane_ids);
                std::vector<uint16_t> hp(gamma * kDFlash2SelectorRank);
                dflash2_lm_head_w8_topk_cpu(pred, cpu_w8, cpu_w8_scales, scores, ref_ids,
                                            gamma, kDFlash2VocabSize, kDFlash2HiddenSize);
                dflash2_linear_bf16_cpu(pred, cpu_w.selector_hidden_proj, hp,
                                        gamma, kDFlash2SelectorRank, kDFlash2HiddenSize);
                dflash2_candidate_selector_cpu(hp, ref_ids, scores, cpu_w.selector_pred_codebook,
                                               cpu_w.selector_succ_codebook, kAnchor, gamma, true,
                                               0.0f, {}, ref_tokens, {});
                for (int b = 0; b < batch; ++b) {
                    const auto label = "W8 G=" + std::to_string(batch * gamma) + " lane " + std::to_string(b);
                    require(std::equal(pred.begin(), pred.end(),
                                       hidden.begin() + b * lane_hidden + kDFlash2HiddenSize),
                            label + " hidden states differ between identical lanes");
                    require(std::equal(ref_ids.begin(), ref_ids.end(), ids.begin() + b * lane_ids),
                            label + " ordered candidates differ from CPU");
                    require(std::equal(ref_tokens.begin(), ref_tokens.end(), tokens.begin() + b * gamma),
                            label + " greedy drafts differ from CPU");
                }
                std::cout << "[PASS] W8 G=" << batch * gamma << " exact candidates=" << ids.size()
                          << " draft=" << tokens.size() << "\n";
            };
            check_wide_head(7, 4);  // 21 proposal rows
            check_wide_head(8, 4);  // 24
            check_wide_head(4, 8);  // 28
            check_wide_head(8, 5);  // 32
        }

        // W8A16 CUDA Graph capture & latency (commit+draft and standalone draft_only).
        model.commit_context_kv_device(d_aux_captured.ptr, P, d_num_tok.ptr, d_slot_dev.ptr,
                                       d_spos_dev.ptr, blas.handle, stream);
        model.draft_block(w8_params, blas.handle, stream);
        stream.wait();

        cudaGraph_t w8_graph{};
        cudaGraphExec_t w8_graph_exec{};
        Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        model.commit_context_kv_device(d_aux_captured.ptr, P, d_num_tok.ptr, d_slot_dev.ptr,
                                       d_spos_dev.ptr, blas.handle, stream);
        model.draft_block(w8_params, blas.handle, stream);
        Q4_CHECK(cudaStreamEndCapture(stream, &w8_graph));
        Q4_CHECK(cudaGraphInstantiate(&w8_graph_exec, w8_graph, nullptr, nullptr, 0));

        for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(w8_graph_exec, stream));
        ev_start.record(stream);
        for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(w8_graph_exec, stream));
        ev_stop.record(stream);
        const float w8_commit_draft_ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);

        std::vector<int32_t> w8_graph_draft(7);
        Q4_CHECK(cudaMemcpy(w8_graph_draft.data(), d_out_draft.ptr,
                            7 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        require(w8_graph_draft == w8_draft, "W8A16 CUDA Graph replay diverged from eager W8A16");
        cudaGraphExecDestroy(w8_graph_exec);
        cudaGraphDestroy(w8_graph);

        cudaGraph_t w8_draft_graph{};
        cudaGraphExec_t w8_draft_exec{};
        Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        model.draft_block(w8_params, blas.handle, stream);
        Q4_CHECK(cudaStreamEndCapture(stream, &w8_draft_graph));
        Q4_CHECK(cudaGraphInstantiate(&w8_draft_exec, w8_draft_graph, nullptr, nullptr, 0));
        for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(w8_draft_exec, stream));
        ev_start.record(stream);
        for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(w8_draft_exec, stream));
        ev_stop.record(stream);
        const float w8_draft_only_ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);
        cudaGraphExecDestroy(w8_draft_exec);
        cudaGraphDestroy(w8_draft_graph);

        std::cout << "[PASS] DFlash2 W8A16 parity & CUDA Graph latency: "
                  << w8_draft_only_ms << " ms/step (draft_only), "
                  << w8_commit_draft_ms << " ms/step (commit+draft)\n";

        // 8. Batched device-parameterized context KV commit (B=2, max_steps=4) vs sequential eager
        //    commit_context_kv, testing partial commit + ring wrap-around + negative-slot skip.
        {
            constexpr int kBatchB = 2;
            constexpr int kMaxSteps = 4;
            constexpr int kStart0 = 10;
            constexpr int kStart1 = static_cast<int>(kDFlash2SlidingWindow) - 1; // 2047 -> wraps to 0
            constexpr int kNtok0 = 4;
            constexpr int kNtok1 = 2; // partial commit (< max_steps)

            // Sync starting ring state so ref slots (0, 1) and batch slots (2, 3) begin identical.
            model.copy_kv_slot(0, 2, stream);
            model.copy_kv_slot(1, 3, stream);

            // Build distinct deterministic aux inputs for lane 0 and lane 1.
            std::vector<uint16_t> h_aux_lane0 = h_aux; // [4, 10240]
            std::vector<uint16_t> h_aux_lane1(static_cast<size_t>(kMaxSteps) * kDFlash2TargetFeatureDim);
            for (size_t i = 0; i < h_aux_lane1.size(); ++i) {
                h_aux_lane1[i] = dflash2_f32_to_bf16_bits(
                    std::cos(static_cast<float>(i) * 0.0017f) * 0.25f);
            }
            // Pack step-major [max_steps=4, B=2, 10240] (row = t * B + b).
            std::vector<uint16_t> h_step_major(
                static_cast<size_t>(kMaxSteps * kBatchB) * kDFlash2TargetFeatureDim);
            for (int t = 0; t < kMaxSteps; ++t) {
                std::copy_n(h_aux_lane0.data() + static_cast<size_t>(t) * kDFlash2TargetFeatureDim,
                            kDFlash2TargetFeatureDim,
                            h_step_major.data() +
                                static_cast<size_t>(t * kBatchB + 0) * kDFlash2TargetFeatureDim);
                std::copy_n(h_aux_lane1.data() + static_cast<size_t>(t) * kDFlash2TargetFeatureDim,
                            kDFlash2TargetFeatureDim,
                            h_step_major.data() +
                                static_cast<size_t>(t * kBatchB + 1) * kDFlash2TargetFeatureDim);
            }

            q4::Buffer<q4::BF16> d_aux_l0(h_aux_lane0.size());
            q4::Buffer<q4::BF16> d_aux_l1(h_aux_lane1.size());
            q4::Buffer<q4::BF16> d_step_major_aux(h_step_major.size());
            Q4_CHECK(cudaMemcpyAsync(d_aux_l0.ptr, h_aux_lane0.data(), d_aux_l0.bytes(),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_aux_l1.ptr, h_aux_lane1.data(), d_aux_l1.bytes(),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_step_major_aux.ptr, h_step_major.data(),
                                     d_step_major_aux.bytes(), cudaMemcpyHostToDevice, stream));

            // Sequential eager reference commits into slots 0 and 1.
            model.commit_context_kv(d_aux_l0.ptr, kNtok0, /*kv_slot=*/0, kStart0, blas.handle, stream);
            model.commit_context_kv(d_aux_l1.ptr, kNtok1, /*kv_slot=*/1, kStart1, blas.handle, stream);

            // Batched device commit into slots 2 and 3.
            q4::Buffer<int32_t> d_b_ntok(kBatchB);
            q4::Buffer<int32_t> d_b_slots(kBatchB);
            q4::Buffer<int32_t> d_b_spos(kBatchB);
            const int32_t h_b_ntok[kBatchB] = {kNtok0, kNtok1};
            const int32_t h_b_slots[kBatchB] = {2, 3};
            const int32_t h_b_spos[kBatchB] = {kStart0, kStart1};
            Q4_CHECK(cudaMemcpyAsync(d_b_ntok.ptr, h_b_ntok, sizeof(h_b_ntok),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_b_slots.ptr, h_b_slots, sizeof(h_b_slots),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_b_spos.ptr, h_b_spos, sizeof(h_b_spos),
                                     cudaMemcpyHostToDevice, stream));

            model.commit_context_kv_batch_device(
                d_step_major_aux.ptr, kBatchB, kMaxSteps,
                d_b_ntok.ptr, d_b_slots.ptr, d_b_spos.ptr, blas.handle, stream);
            stream.wait();

            auto compare_kv_slots = [&](int ref_slot, int batch_slot, int start_pos, int ntok) {
                std::vector<uint16_t> ref_k(kDFlash2KvHalfSlotElems), bat_k(kDFlash2KvHalfSlotElems);
                std::vector<uint16_t> ref_v(kDFlash2KvHalfSlotElems), bat_v(kDFlash2KvHalfSlotElems);
                const size_t bytes = kDFlash2KvHalfSlotElems * sizeof(uint16_t);
                Q4_CHECK(cudaMemcpy(ref_k.data(),
                                    model.k_cache() + static_cast<size_t>(ref_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(bat_k.data(),
                                    model.k_cache() + static_cast<size_t>(batch_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(ref_v.data(),
                                    model.v_cache() + static_cast<size_t>(ref_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(bat_v.data(),
                                    model.v_cache() + static_cast<size_t>(batch_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));

                std::vector<bool> written_pos(kDFlash2SlidingWindow, false);
                for (int t = 0; t < ntok; ++t) {
                    written_pos[static_cast<size_t>(start_pos + t) % kDFlash2SlidingWindow] = true;
                }

                double max_written_diff = 0.0;
                for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
                    for (size_t h = 0; h < kDFlash2NumKVHeads; ++h) {
                        for (size_t p = 0; p < kDFlash2SlidingWindow; ++p) {
                            const size_t base =
                                ((l * kDFlash2NumKVHeads + h) * kDFlash2SlidingWindow + p) *
                                kDFlash2HeadDim;
                            if (!written_pos[p]) {
                                for (size_t d = 0; d < kDFlash2HeadDim; ++d) {
                                    require(ref_k[base + d] == bat_k[base + d] &&
                                                ref_v[base + d] == bat_v[base + d],
                                            "commit_context_kv_batch_device corrupted untouched ring slot");
                                }
                            } else {
                                for (size_t d = 0; d < kDFlash2HeadDim; ++d) {
                                    const double rk = static_cast<double>(dflash2_bf16_bits_to_f32(ref_k[base + d]));
                                    const double bk = static_cast<double>(dflash2_bf16_bits_to_f32(bat_k[base + d]));
                                    const double rv = static_cast<double>(dflash2_bf16_bits_to_f32(ref_v[base + d]));
                                    const double bv = static_cast<double>(dflash2_bf16_bits_to_f32(bat_v[base + d]));
                                    const double dk = std::fabs(rk - bk);
                                    const double dv = std::fabs(rv - bv);
                                    require(dk <= 0.05 + 0.02 * std::fabs(rk),
                                            "commit_context_kv_batch_device K mismatch vs eager commit_context_kv");
                                    require(dv <= 0.05 + 0.02 * std::fabs(rv),
                                            "commit_context_kv_batch_device V mismatch vs eager commit_context_kv");
                                    if (dk > max_written_diff) max_written_diff = dk;
                                    if (dv > max_written_diff) max_written_diff = dv;
                                }
                            }
                        }
                    }
                }
                return max_written_diff;
            };

            const double diff0 = compare_kv_slots(0, 2, kStart0, kNtok0);
            const double diff1 = compare_kv_slots(1, 3, kStart1, kNtok1);

            // Also verify nullptr num_tokens_dev + negative kv_slot skip leaves skipped slot untouched.
            const int32_t h_skip_slots[kBatchB] = {2, -1};
            Q4_CHECK(cudaMemcpyAsync(d_b_slots.ptr, h_skip_slots, sizeof(h_skip_slots),
                                     cudaMemcpyHostToDevice, stream));
            model.commit_context_kv_batch_device(
                d_step_major_aux.ptr, kBatchB, /*max_steps=*/1,
                /*num_tokens_dev=*/nullptr, d_b_slots.ptr, d_b_spos.ptr, blas.handle, stream);
            stream.wait();
            (void)compare_kv_slots(1, 3, kStart1, kNtok1);

            std::cout << "[PASS] commit_context_kv_batch_device parity "
                      << "(lane0_max_diff=" << diff0 << ", lane1_max_diff=" << diff1 << ")\n";
        }

        // 9. DFlash2DraftParams extended options: top_ps, out_expected_accept, and
        //    aux_stream / aux_blas / fork_event / join_event overlap (eager + CUDA Graph).
        {
            // Restore clean context in slots 0 and 1 at prefix_len = P = 4.
            model.commit_context_kv(d_aux_captured.ptr, P, /*kv_slot=*/0, /*start_pos=*/0,
                                    blas.handle, stream);
            model.copy_kv_slot(0, 1, stream);

            q4::Stream aux_stream;
            q4::Blas aux_blas;
            aux_blas.bind(aux_stream);
            q4::Event fork_ev, join_ev;

            q4::Buffer<float> d_temps(2);
            q4::Buffer<float> d_top_ps(2);
            q4::Buffer<double> d_uniforms(14);
            q4::Buffer<float> d_exp_acc(2);

            const float h_temps[2] = {0.8f, 0.8f};
            const float h_top_ps[2] = {0.5f, 0.9f};
            const double h_uniforms[14] = {
                0.999999999999, 0.999999999999, 0.999999999999, 0.999999999999,
                0.999999999999, 0.999999999999, 0.999999999999,
                0.10, 0.30, 0.50, 0.70, 0.90, 0.999999999999, 0.00,
            };
            Q4_CHECK(cudaMemcpyAsync(d_temps.ptr, h_temps, sizeof(h_temps),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_top_ps.ptr, h_top_ps, sizeof(h_top_ps),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_uniforms.ptr, h_uniforms, sizeof(h_uniforms),
                                     cudaMemcpyHostToDevice, stream));

            // 9a. Greedy B=2 baseline vs aux_stream overlap + out_expected_accept + CUDA Graph capture.
            DFlash2DraftParams b2_base_params = w8_params;
            b2_base_params.batch_size = 2;
            b2_base_params.block_size = 8;
            b2_base_params.greedy = true;
            model.draft_block(b2_base_params, blas.handle, stream);
            stream.wait();
            std::vector<int32_t> b2_base_draft(14);
            Q4_CHECK(cudaMemcpy(b2_base_draft.data(), d_out_draft.ptr,
                                14 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int e = 0; e < 7; ++e) {
                require(b2_base_draft[e] == b2_base_draft[7 + e],
                        "B=2 identical slots must produce identical draft tokens");
            }

            DFlash2DraftParams ov_params = b2_base_params;
            ov_params.out_expected_accept = d_exp_acc.ptr;
            ov_params.aux_stream = aux_stream.handle;
            ov_params.aux_blas = aux_blas.handle;
            ov_params.fork_event = fork_ev.handle;
            ov_params.join_event = join_ev.handle;

            model.draft_block(ov_params, blas.handle, stream);
            stream.wait();

            std::vector<int32_t> ov_draft(14);
            std::vector<float> ov_exp_acc(2);
            Q4_CHECK(cudaMemcpy(ov_draft.data(), d_out_draft.ptr,
                                14 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(ov_exp_acc.data(), d_exp_acc.ptr,
                                2 * sizeof(float), cudaMemcpyDeviceToHost));
            require(ov_draft == b2_base_draft,
                    "aux_stream overlap greedy draft tokens diverged from B=2 baseline");
            for (int b = 0; b < 2; ++b) {
                require(std::isfinite(ov_exp_acc[b]) && ov_exp_acc[b] >= 0.0f &&
                            ov_exp_acc[b] <= 7.0f,
                        "greedy overlap out_expected_accept out of [0, 7]");
            }
            require(std::fabs(ov_exp_acc[0] - ov_exp_acc[1]) < 1e-5f,
                    "identical B=2 lanes must produce matching greedy out_expected_accept");

            // Capture & replay CUDA Graph with aux_stream fork/join overlap.
            cudaGraph_t ov_graph{};
            cudaGraphExec_t ov_exec{};
            Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            model.draft_block(ov_params, blas.handle, stream);
            Q4_CHECK(cudaStreamEndCapture(stream, &ov_graph));
            Q4_CHECK(cudaGraphInstantiate(&ov_exec, ov_graph, nullptr, nullptr, 0));
            Q4_CHECK(cudaGraphLaunch(ov_exec, stream));
            stream.wait();
            std::vector<int32_t> ov_graph_draft(14);
            Q4_CHECK(cudaMemcpy(ov_graph_draft.data(), d_out_draft.ptr,
                                14 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            require(ov_graph_draft == ov_draft,
                    "CUDA Graph replay with aux_stream overlap diverged from eager");
            cudaGraphExecDestroy(ov_exec);
            cudaGraphDestroy(ov_graph);

            // 9b. Stochastic B=2 with top_ps + out_expected_accept + aux_stream overlap.
            DFlash2DraftParams stoch_params = ov_params;
            stoch_params.greedy = false;
            stoch_params.temperatures = d_temps.ptr;
            stoch_params.top_ps = d_top_ps.ptr;
            stoch_params.selector_uniforms = d_uniforms.ptr;

            model.draft_block(stoch_params, blas.handle, stream);
            stream.wait();

            std::vector<int32_t> st_draft(14);
            std::vector<int32_t> st_cands(14 * kDFlash2SelectorTopK);
            std::vector<float> st_probs(14 * kDFlash2SelectorTopK);
            std::vector<float> st_exp_acc(2);
            Q4_CHECK(cudaMemcpy(st_draft.data(), d_out_draft.ptr,
                                st_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(st_cands.data(), d_out_cands.ptr,
                                st_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(st_probs.data(), d_out_probs.ptr,
                                st_probs.size() * sizeof(float), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(st_exp_acc.data(), d_exp_acc.ptr,
                                st_exp_acc.size() * sizeof(float), cudaMemcpyDeviceToHost));

            for (int b = 0; b < 2; ++b) {
                require(std::isfinite(st_exp_acc[b]) && st_exp_acc[b] >= 0.0f &&
                            st_exp_acc[b] <= 7.0f,
                        "stochastic out_expected_accept out of [0, 7]");
                double running = 1.0;
                double expected_ea = 0.0;
                for (int e = 0; e < 7; ++e) {
                    const size_t base = static_cast<size_t>(b * 7 + e) * kDFlash2SelectorTopK;
                    double sum_p = 0.0;
                    size_t chosen_c = kDFlash2SelectorTopK;
                    for (size_t c = 0; c < kDFlash2SelectorTopK; ++c) {
                        const float p = st_probs[base + c];
                        require(std::isfinite(p) && p >= 0.0f && p <= 1.0f,
                                "stochastic top_p draft_probs out of [0, 1]");
                        sum_p += static_cast<double>(p);
                        if (st_cands[base + c] == st_draft[b * 7 + e]) chosen_c = c;
                    }
                    check_draft_draw(st_cands.data() + base, st_probs.data() + base,
                                     h_uniforms[b * 7 + e], st_draft[b * 7 + e]);
                    require(sum_p == 1.0, "stochastic top_p out_draft_probs must sum to 1.0");
                    require(chosen_c < kDFlash2SelectorTopK,
                            "stochastic draft token missing from out_cand_ids");
                    require(st_probs[base + chosen_c] > 0.0f,
                            "GPU selector violated q[chosen] > 0 invariant under top_p!");
                    running *= static_cast<double>(st_probs[base + chosen_c]);
                    expected_ea += running;
                }
                require(std::fabs(static_cast<double>(st_exp_acc[b]) - expected_ea) < 1e-4,
                        "GPU stochastic out_expected_accept mismatch vs product-sum");
            }

            std::cout << "[PASS] DFlash2 top_ps + out_expected_accept + aux_stream overlap "
                      << "(greedy_ea=" << ov_exp_acc[0]
                      << ", stoch_ea0=" << st_exp_acc[0]
                      << ", stoch_ea1=" << st_exp_acc[1] << ")\n";
        }

        // 10. Post-Layer-36 Async Pre-Commit (precompute_context_kv + scatter_precomputed_kv_device)
        //     Numerical match (B=1 partial accept + B=2 step-major wrap-around + skip), CUDA Graph capture,
        //     and microsecond critical-path latency (scatter_only, scatter+draft B=1 blk=8/4 & B=2 blk=4).
        {
            q4::Stream precommit_stream;
            q4::Blas precommit_blas;
            precommit_blas.bind(precommit_stream);
            q4::Event pre_done_ev;

            // 10a. B=1 blk=4 (using h_aux [4, 10240]) partial accept = 2 at start_pos = 2047 (wraps!)
            model.copy_kv_slot(0, 2, stream);
            model.commit_context_kv(d_aux_captured.ptr, /*num_tokens=*/2, /*kv_slot=*/0,
                                    /*start_pos=*/2047, blas.handle, stream);

            q4::Buffer<int32_t> d_pc_spos(2);
            q4::Buffer<int32_t> d_pc_ntok(2);
            q4::Buffer<int32_t> d_pc_slots(2);
            const int32_t h_spos1[2] = {2047, 10};
            const int32_t h_ntok1[2] = {2, 3};
            const int32_t h_slot1[2] = {2, 3};
            Q4_CHECK(cudaMemcpyAsync(d_pc_spos.ptr, h_spos1, sizeof(h_spos1),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_pc_ntok.ptr, h_ntok1, sizeof(h_ntok1),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_pc_slots.ptr, h_slot1, sizeof(h_slot1),
                                     cudaMemcpyHostToDevice, stream));
            stream.wait();

            // Run step 1 (precompute) on dedicated precommit_stream, join on primary stream, run step 2 scatter.
            model.precompute_context_kv(d_aux_captured.ptr, /*batch_size=*/1, /*block_size=*/P,
                                        d_pc_spos.ptr, precommit_blas.handle, precommit_stream);
            pre_done_ev.record(precommit_stream);
            Q4_CHECK(cudaStreamWaitEvent(stream, pre_done_ev.handle, 0));
            model.scatter_precomputed_kv_device(/*batch_size=*/1, /*block_size=*/P,
                                                d_pc_ntok.ptr, d_pc_slots.ptr, d_pc_spos.ptr, stream);
            stream.wait();

            std::vector<uint16_t> ref_k(kDFlash2KvHalfSlotElems), pc_k(kDFlash2KvHalfSlotElems);
            std::vector<uint16_t> ref_v(kDFlash2KvHalfSlotElems), pc_v(kDFlash2KvHalfSlotElems);
            const size_t kv_bytes = kDFlash2KvHalfSlotElems * sizeof(uint16_t);
            Q4_CHECK(cudaMemcpy(ref_k.data(), model.k_cache(), kv_bytes, cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(pc_k.data(), model.k_cache() + 2u * kDFlash2KvHalfSlotElems,
                                kv_bytes, cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(ref_v.data(), model.v_cache(), kv_bytes, cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(pc_v.data(), model.v_cache() + 2u * kDFlash2KvHalfSlotElems,
                                kv_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kDFlash2KvHalfSlotElems; ++i) {
                const double rk = static_cast<double>(dflash2_bf16_bits_to_f32(ref_k[i]));
                const double pk = static_cast<double>(dflash2_bf16_bits_to_f32(pc_k[i]));
                const double rv = static_cast<double>(dflash2_bf16_bits_to_f32(ref_v[i]));
                const double pv = static_cast<double>(dflash2_bf16_bits_to_f32(pc_v[i]));
                require(std::fabs(rk - pk) <= 0.05 + 0.02 * std::fabs(rk),
                        "precompute+scatter B=1 K mismatch vs eager commit_context_kv");
                require(std::fabs(rv - pv) <= 0.05 + 0.02 * std::fabs(rv),
                        "precompute+scatter B=1 V mismatch vs eager commit_context_kv");
            }

            // 10b. Verify negative kv_slot skip leaves destination slot 100% unchanged.
            const int32_t h_skip_slot[2] = {-1, -1};
            Q4_CHECK(cudaMemcpyAsync(d_pc_slots.ptr, h_skip_slot, sizeof(h_skip_slot),
                                     cudaMemcpyHostToDevice, stream));
            model.scatter_precomputed_kv_device(/*batch_size=*/1, /*block_size=*/P,
                                                /*num_tokens_dev=*/nullptr, d_pc_slots.ptr,
                                                d_pc_spos.ptr, stream);
            stream.wait();
            std::vector<uint16_t> pc_k2(kDFlash2KvHalfSlotElems);
            Q4_CHECK(cudaMemcpy(pc_k2.data(), model.k_cache() + 2u * kDFlash2KvHalfSlotElems,
                                kv_bytes, cudaMemcpyDeviceToHost));
            require(pc_k2 == pc_k, "negative kv_slot in scatter_precomputed_kv_device mutated KV ring");

            // 10c. CUDA Graph capture & latency of standalone scatter (<3 us!) + (scatter + draft_block)
            Q4_CHECK(cudaMemcpyAsync(d_pc_slots.ptr, h_slot1, sizeof(h_slot1),
                                     cudaMemcpyHostToDevice, stream));
            stream.wait();

            auto bench_graph_ms = [&](auto&& fn) -> float {
                fn();
                stream.wait();
                cudaGraph_t g{};
                cudaGraphExec_t ge{};
                Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                fn();
                Q4_CHECK(cudaStreamEndCapture(stream, &g));
                Q4_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(ge, stream));
                ev_start.record(stream);
                for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(ge, stream));
                ev_stop.record(stream);
                const float ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(g);
                return ms;
            };

            const float scatter_only_ms = bench_graph_ms([&] {
                model.scatter_precomputed_kv_device(/*batch_size=*/1, /*block_size=*/8,
                                                    d_pc_ntok.ptr, d_pc_slots.ptr,
                                                    d_pc_spos.ptr, stream);
            });
            const float scatter_draft_b1_blk8_ms = bench_graph_ms([&] {
                model.scatter_precomputed_kv_device(/*batch_size=*/1, /*block_size=*/8,
                                                    d_pc_ntok.ptr, d_pc_slots.ptr,
                                                    d_pc_spos.ptr, stream);
                model.draft_block(w8_params, blas.handle, stream);
            });
            DFlash2DraftParams w8_b1_blk4 = w8_params;
            w8_b1_blk4.batch_size = 1;
            w8_b1_blk4.block_size = 4;
            const float draft_b1_blk4_ms = bench_graph_ms([&] {
                model.draft_block(w8_b1_blk4, blas.handle, stream);
            });
            DFlash2DraftParams w8_b2_blk4 = w8_params;
            w8_b2_blk4.batch_size = 2;
            w8_b2_blk4.block_size = 4;
            const float draft_b2_blk4_ms = bench_graph_ms([&] {
                model.draft_block(w8_b2_blk4, blas.handle, stream);
            });

            std::cout << "[PASS] Post-Layer-36 precompute+scatter parity & CUDA Graph latency: "
                      << "scatter_only=" << (scatter_only_ms * 1000.0f) << " us, "
                      << "scatter+draft(B1,blk8)=" << scatter_draft_b1_blk8_ms << " ms, "
                      << "draft(B1,blk4)=" << draft_b1_blk4_ms << " ms, "
                      << "draft(B2,blk4)=" << draft_b2_blk4_ms << " ms\n";
        }

        // Reusable CUDA Graph latency bench helper for Sections 11 & 12.
        auto bench_graph_ms = [&](auto&& fn) -> float {
            fn();
            stream.wait();
            cudaGraph_t g{};
            cudaGraphExec_t ge{};
            Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            fn();
            Q4_CHECK(cudaStreamEndCapture(stream, &g));
            Q4_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(ge, stream));
            ev_start.record(stream);
            for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(ge, stream));
            ev_stop.record(stream);
            const float ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
            return ms;
        };

        // Reusable hidden-state comparison metric helper (finite check + cos_sim + mean/max abs diff).
        struct HiddenParity {
            double cos_sim{};
            double mean_abs_diff{};
            float max_abs_diff{};
        };
        auto eval_hidden_parity = [&](std::span<const uint16_t> a,
                                      std::span<const uint16_t> b,
                                      const std::string& label) -> HiddenParity {
            require(a.size() == b.size() && !a.empty(), label + ": size mismatch");
            double sum_abs = 0.0;
            double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) {
                const float fa = dflash2_bf16_bits_to_f32(a[i]);
                const float fb = dflash2_bf16_bits_to_f32(b[i]);
                require(std::isfinite(fa) && std::isfinite(fb), label + ": non-finite hidden value");
                const float d = std::fabs(fa - fb);
                if (d > max_abs) max_abs = d;
                sum_abs += static_cast<double>(d);
                dot_ab += static_cast<double>(fa) * static_cast<double>(fb);
                norm_a += static_cast<double>(fa) * static_cast<double>(fa);
                norm_b += static_cast<double>(fb) * static_cast<double>(fb);
            }
            return HiddenParity{
                dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-12),
                sum_abs / static_cast<double>(a.size()),
                max_abs,
            };
        };

        // 11. Full-Window (P=2048 & P=2100 wrap-around) Tensor-Core Sliding-Window GQA Consistency Check
        //     + P=2048 W8A16 CUDA Graph Latency (draft_only & scatter+draft for B=1 blk=8 and blk=4).
        {
            constexpr int kP2048 = static_cast<int>(kDFlash2SlidingWindow); // 2048
            constexpr int kPWrapExtra = 52;
            constexpr int kP2100 = kP2048 + kPWrapExtra; // 2100 (wraps ring slots 0..51)
            constexpr size_t kBasisRows = 8;

            // Construct 8 distinct deterministic basis rows and tile across 2100 positions.
            // Every position still gets its own unique NeoX RoPE angle, while CPU reference KV
            // builds bit-identically to 2100-token dflash2_commit_context_cpu in <0.25 s!
            std::vector<uint16_t> h_basis_aux(kBasisRows * kDFlash2TargetFeatureDim);
            for (size_t b_i = 0; b_i < kBasisRows; ++b_i) {
                for (size_t d = 0; d < kDFlash2TargetFeatureDim; ++d) {
                    const float phase =
                        static_cast<float>(b_i * kDFlash2TargetFeatureDim + d) * 0.0011f +
                        static_cast<float>(b_i) * 0.37f;
                    h_basis_aux[b_i * kDFlash2TargetFeatureDim + d] =
                        dflash2_f32_to_bf16_bits(std::sin(phase) * 0.25f);
                }
            }
            std::vector<uint16_t> h_aux_2100(
                static_cast<size_t>(kP2100) * kDFlash2TargetFeatureDim);
            for (int t = 0; t < kP2100; ++t) {
                const size_t b_i = static_cast<size_t>(t) % kBasisRows;
                std::copy_n(h_basis_aux.data() + b_i * kDFlash2TargetFeatureDim,
                            kDFlash2TargetFeatureDim,
                            h_aux_2100.data() + static_cast<size_t>(t) * kDFlash2TargetFeatureDim);
            }

            // Precompute basis ctx_hidden & per-layer (k_normed, v) on CPU once.
            std::vector<uint16_t> cpu_fc(kBasisRows * kDFlash2HiddenSize);
            std::vector<uint16_t> cpu_ctx_h(kBasisRows * kDFlash2HiddenSize);
            dflash2_linear_bf16_cpu(h_basis_aux, cpu_w.fc_weight, cpu_fc,
                                    kBasisRows, kDFlash2HiddenSize, kDFlash2TargetFeatureDim);
            dflash2_rms_norm_cpu(cpu_fc, cpu_w.hidden_norm, cpu_ctx_h,
                                 kBasisRows, kDFlash2HiddenSize, kDFlash2RmsEps);

            constexpr size_t kKvDim = kDFlash2NumKVHeads * kDFlash2HeadDim;
            std::array<std::vector<uint16_t>, kDFlash2NumLayers> cpu_k_normed_basis;
            std::array<std::vector<uint16_t>, kDFlash2NumLayers> cpu_v_basis;
            for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
                std::vector<uint16_t> k_raw(kBasisRows * kKvDim);
                cpu_k_normed_basis[l].resize(kBasisRows * kKvDim);
                cpu_v_basis[l].resize(kBasisRows * kKvDim);
                dflash2_linear_bf16_cpu(cpu_ctx_h, cpu_w.layers[l].k_proj, k_raw,
                                        kBasisRows, kKvDim, kDFlash2HiddenSize);
                dflash2_linear_bf16_cpu(cpu_ctx_h, cpu_w.layers[l].v_proj, cpu_v_basis[l],
                                        kBasisRows, kKvDim, kDFlash2HiddenSize);
                dflash2_rms_norm_cpu(k_raw, cpu_w.layers[l].k_norm, cpu_k_normed_basis[l],
                                     kBasisRows * kDFlash2NumKVHeads, kDFlash2HeadDim, kDFlash2RmsEps);
            }

            auto cpu_commit_range = [&](DFlash2CpuKvCache& kv, int start_pos, int count) {
                const size_t layer_stride =
                    kDFlash2NumKVHeads * kDFlash2SlidingWindow * kDFlash2HeadDim;
                std::vector<uint16_t> k_in(static_cast<size_t>(count) * kKvDim);
                std::vector<uint16_t> k_rot(static_cast<size_t>(count) * kKvDim);
                std::vector<int32_t> pos(static_cast<size_t>(count));
                for (int t = 0; t < count; ++t) pos[static_cast<size_t>(t)] = start_pos + t;
                for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
                    for (int t = 0; t < count; ++t) {
                        const size_t b_i = static_cast<size_t>(start_pos + t) % kBasisRows;
                        std::copy_n(cpu_k_normed_basis[l].data() + b_i * kKvDim,
                                    kKvDim,
                                    k_in.data() + static_cast<size_t>(t) * kKvDim);
                    }
                    dflash2_rope_neox_cpu(k_in, pos, k_rot,
                                          static_cast<size_t>(count), kDFlash2NumKVHeads,
                                          kDFlash2HeadDim, kDFlash2RopeTheta);
                    for (int t = 0; t < count; ++t) {
                        const size_t b_i = static_cast<size_t>(start_pos + t) % kBasisRows;
                        const size_t ring_idx =
                            static_cast<size_t>(start_pos + t) % kDFlash2SlidingWindow;
                        for (size_t kvh = 0; kvh < kDFlash2NumKVHeads; ++kvh) {
                            const size_t dst =
                                l * layer_stride +
                                (kvh * kDFlash2SlidingWindow + ring_idx) * kDFlash2HeadDim;
                            const size_t k_src =
                                (static_cast<size_t>(t) * kDFlash2NumKVHeads + kvh) * kDFlash2HeadDim;
                            const size_t v_src =
                                (b_i * kDFlash2NumKVHeads + kvh) * kDFlash2HeadDim;
                            std::copy_n(k_rot.data() + k_src, kDFlash2HeadDim, kv.k_ring.data() + dst);
                            std::copy_n(cpu_v_basis[l].data() + v_src, kDFlash2HeadDim, kv.v_ring.data() + dst);
                        }
                    }
                }
            };

            // Upload all 2100 context rows to GPU; commit first 2048 into slot 0 (GPU + CPU).
            q4::Buffer<q4::BF16> d_aux_2100(h_aux_2100.size());
            Q4_CHECK(cudaMemcpyAsync(d_aux_2100.ptr, h_aux_2100.data(), d_aux_2100.bytes(),
                                     cudaMemcpyHostToDevice, stream));
            model.commit_context_kv(d_aux_2100.ptr, kP2048, /*kv_slot=*/0, /*start_pos=*/0,
                                    blas.handle, stream);
            stream.wait();

            DFlash2CpuKvCache cpu_kv_long{};
            cpu_kv_long.init(cpu_w.cfg);
            cpu_commit_range(cpu_kv_long, /*start_pos=*/0, kP2048);

            q4::Buffer<int32_t> d_s11_anchor(1);
            q4::Buffer<int32_t> d_s11_slot(1);
            q4::Buffer<int32_t> d_s11_prefix(1);
            q4::Buffer<int32_t> d_s11_vstart(1);
            q4::Buffer<int32_t> d_s11_draft(8);
            q4::Buffer<int32_t> d_s11_cands(8 * kDFlash2SelectorTopK);
            q4::Buffer<float> d_s11_probs(8 * kDFlash2SelectorTopK);
            q4::Buffer<q4::BF16> d_s11_hidden(8 * kDFlash2HiddenSize);

            const int32_t h_s11_anchor = kAnchor;
            const int32_t h_s11_slot0 = 0;
            Q4_CHECK(cudaMemcpyAsync(d_s11_anchor.ptr, &h_s11_anchor, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_s11_slot.ptr, &h_s11_slot0, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));

            auto run_s11_parity = [&](int prefix_len, int blk, int kv_valid_start,
                                      const std::string& tag,
                                      std::vector<uint16_t>* out_gpu_h = nullptr) -> HiddenParity {
                const int32_t h_p = prefix_len;
                const int32_t h_vs = kv_valid_start;
                Q4_CHECK(cudaMemcpyAsync(d_s11_prefix.ptr, &h_p, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(d_s11_vstart.ptr, &h_vs, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));

                DFlash2DraftParams p = w8_params;
                p.anchor_token_ids = d_s11_anchor.ptr;
                p.kv_slots = d_s11_slot.ptr;
                p.prefix_lens = d_s11_prefix.ptr;
                p.kv_valid_starts = (kv_valid_start > 0) ? d_s11_vstart.ptr : nullptr;
                p.batch_size = 1;
                p.block_size = blk;
                p.greedy = true;
                p.out_draft_tokens = d_s11_draft.ptr;
                p.out_cand_ids = d_s11_cands.ptr;
                p.out_draft_probs = d_s11_probs.ptr;
                p.out_final_hidden = d_s11_hidden.ptr;

                model.draft_block(p, blas.handle, stream);
                stream.wait();

                std::vector<uint16_t> gpu_h(static_cast<size_t>(blk) * kDFlash2HiddenSize);
                Q4_CHECK(cudaMemcpy(gpu_h.data(), d_s11_hidden.ptr,
                                    gpu_h.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                const auto cpu_r = dflash2_draft_block_cpu(
                    cpu_w, cpu_kv_long, h_embed, /*target_lm_head=*/{},
                    kAnchor, prefix_len, static_cast<size_t>(blk), kv_valid_start, true, 0.0f);
                const HiddenParity par = eval_hidden_parity(gpu_h, cpu_r.final_hidden, tag);
                require(par.cos_sim > 0.980,
                        tag + ": GPU vs CPU cos_sim below 0.980 (" + std::to_string(par.cos_sim) + ")");
                require(par.mean_abs_diff < 0.20,
                        tag + ": GPU vs CPU mean_abs_diff >= 0.20 (" + std::to_string(par.mean_abs_diff) + ")");
                if (out_gpu_h != nullptr) *out_gpu_h = std::move(gpu_h);
                return par;
            };

            // 11a. Exact full window P=2048 numerical check (blk=8, blk=4, plus kv_valid_start=1500).
            std::vector<uint16_t> gpu_h_2048_blk8;
            std::vector<uint16_t> gpu_h_2048_blk8_vs1500;
            const auto par_2048_b8 = run_s11_parity(kP2048, 8, 0, "P=2048 blk=8", &gpu_h_2048_blk8);
            const auto par_2048_b4 = run_s11_parity(kP2048, 4, 0, "P=2048 blk=4");
            const auto par_2048_vs = run_s11_parity(kP2048, 8, 1500, "P=2048 blk=8 vs=1500", &gpu_h_2048_blk8_vs1500);
            require(gpu_h_2048_blk8 != gpu_h_2048_blk8_vs1500,
                    "P=2048: kv_valid_start=1500 must mask context < 1500");

            // 11b. W8A16 CUDA Graph latency at P=2048 (B=1 blk=8 and B=1 blk=4; draft_only & scatter+draft).
            const int32_t h_p2048_val = kP2048;
            Q4_CHECK(cudaMemcpyAsync(d_s11_prefix.ptr, &h_p2048_val, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
            q4::Buffer<int32_t> d_s11_sc_ntok(1);
            q4::Buffer<int32_t> d_s11_sc_slot(1);
            q4::Buffer<int32_t> d_s11_sc_spos(1);
            const int32_t h_sc_ntok = 4;
            const int32_t h_sc_slot = 2; // scatter into slot 2 so slot 0 (P=2048) stays untouched
            const int32_t h_sc_spos = kP2048;
            Q4_CHECK(cudaMemcpyAsync(d_s11_sc_ntok.ptr, &h_sc_ntok, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_s11_sc_slot.ptr, &h_sc_slot, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_s11_sc_spos.ptr, &h_sc_spos, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
            // Populate precomputed staging buffer once so scatter reads valid staged KV.
            model.precompute_context_kv(d_aux_2100.ptr, /*batch_size=*/1, /*block_size=*/8,
                                        d_s11_sc_spos.ptr, blas.handle, stream);
            stream.wait();

            DFlash2DraftParams p2048_b1_blk8 = w8_params;
            p2048_b1_blk8.anchor_token_ids = d_s11_anchor.ptr;
            p2048_b1_blk8.kv_slots = d_s11_slot.ptr;
            p2048_b1_blk8.prefix_lens = d_s11_prefix.ptr;
            p2048_b1_blk8.batch_size = 1;
            p2048_b1_blk8.block_size = 8;
            p2048_b1_blk8.out_draft_tokens = d_s11_draft.ptr;
            p2048_b1_blk8.out_cand_ids = d_s11_cands.ptr;
            p2048_b1_blk8.out_draft_probs = d_s11_probs.ptr;
            p2048_b1_blk8.out_final_hidden = nullptr;

            DFlash2DraftParams p2048_b1_blk4 = p2048_b1_blk8;
            p2048_b1_blk4.block_size = 4;

            const float p2048_draft_b1_blk8_ms = bench_graph_ms([&] {
                model.draft_block(p2048_b1_blk8, blas.handle, stream);
            });
            const float p2048_scatter_draft_b1_blk8_ms = bench_graph_ms([&] {
                model.scatter_precomputed_kv_device(/*batch_size=*/1, /*block_size=*/8,
                                                    d_s11_sc_ntok.ptr, d_s11_sc_slot.ptr,
                                                    d_s11_sc_spos.ptr, stream);
                model.draft_block(p2048_b1_blk8, blas.handle, stream);
            });
            const float p2048_draft_b1_blk4_ms = bench_graph_ms([&] {
                model.draft_block(p2048_b1_blk4, blas.handle, stream);
            });
            const float p2048_scatter_draft_b1_blk4_ms = bench_graph_ms([&] {
                model.scatter_precomputed_kv_device(/*batch_size=*/1, /*block_size=*/4,
                                                    d_s11_sc_ntok.ptr, d_s11_sc_slot.ptr,
                                                    d_s11_sc_spos.ptr, stream);
                model.draft_block(p2048_b1_blk4, blas.handle, stream);
            });

            // 11c. Ring wrap-around P=2100 (commit 52 additional tokens at start_pos=2048 -> slots 0..51).
            model.commit_context_kv(
                d_aux_2100.ptr + static_cast<size_t>(kP2048) * kDFlash2TargetFeatureDim,
                kPWrapExtra, /*kv_slot=*/0, /*start_pos=*/kP2048, blas.handle, stream);
            stream.wait();
            cpu_commit_range(cpu_kv_long, /*start_pos=*/kP2048, kPWrapExtra);

            std::vector<uint16_t> gpu_h_2100_blk8;
            const auto par_2100_b8 = run_s11_parity(kP2100, 8, 0, "P=2100 wrap blk=8", &gpu_h_2100_blk8);
            const auto par_2100_b4 = run_s11_parity(kP2100, 4, 0, "P=2100 wrap blk=4");
            const auto par_2100_vs = run_s11_parity(kP2100, 8, 1500, "P=2100 wrap blk=8 vs=1500");
            require(gpu_h_2100_blk8 != gpu_h_2048_blk8,
                    "P=2100 ring wrap-around output must differ from P=2048");

            std::cout << "[PASS] Section 11 Full-Window (P=2048 & P=2100 wrap) GQA parity & P=2048 CUDA Graph latency: "
                      << "cos(2048/b8,2048/b4,2048/vs1500,2100/b8,2100/b4,2100/vs1500)=("
                      << par_2048_b8.cos_sim << "," << par_2048_b4.cos_sim << ","
                      << par_2048_vs.cos_sim << "," << par_2100_b8.cos_sim << ","
                      << par_2100_b4.cos_sim << "," << par_2100_vs.cos_sim << "), "
                      << "P=2048 draft(B1,blk8)=" << p2048_draft_b1_blk8_ms << " ms, "
                      << "scatter+draft(B1,blk8)=" << p2048_scatter_draft_b1_blk8_ms << " ms, "
                      << "draft(B1,blk4)=" << p2048_draft_b1_blk4_ms << " ms, "
                      << "scatter+draft(B1,blk4)=" << p2048_scatter_draft_b1_blk4_ms << " ms\n";
        }

        // 12. M = 9..16 (B=2 blk=8 and B=4 blk=4) Fused 5-Layer Consistency & CUDA Graph Latency
        //     + B=2 blk=4 Async Pre-Commit (precompute_context_kv on precommit_stream + scatter) Check.
        {
            // Restore clean P=4 context in slot 0 and copy slot 0 -> slots 1, 2, 3.
            model.commit_context_kv(d_aux_captured.ptr, P, /*kv_slot=*/0, /*start_pos=*/0,
                                    blas.handle, stream);
            model.copy_kv_slot(0, 1, stream);
            model.copy_kv_slot(0, 2, stream);
            model.copy_kv_slot(0, 3, stream);

            q4::Buffer<int32_t> d_s12_anchors(4);
            q4::Buffer<int32_t> d_s12_slots(4);
            q4::Buffer<int32_t> d_s12_prefix(4);
            q4::Buffer<int32_t> d_s12_draft(16);
            q4::Buffer<int32_t> d_s12_cands(16 * kDFlash2SelectorTopK);
            q4::Buffer<float> d_s12_probs(16 * kDFlash2SelectorTopK);
            q4::Buffer<q4::BF16> d_s12_hidden(16 * kDFlash2HiddenSize);

            const int32_t h_s12_anchors[4] = {kAnchor, kAnchor, kAnchor, kAnchor};
            const int32_t h_s12_slots[4] = {0, 1, 2, 3};
            const int32_t h_s12_prefix[4] = {P, P, P, P};
            Q4_CHECK(cudaMemcpyAsync(d_s12_anchors.ptr, h_s12_anchors, sizeof(h_s12_anchors),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_s12_slots.ptr, h_s12_slots, sizeof(h_s12_slots),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_s12_prefix.ptr, h_s12_prefix, sizeof(h_s12_prefix),
                                     cudaMemcpyHostToDevice, stream));

            auto make_s12_params = [&](int batch_size, int block_size, bool write_hidden) {
                DFlash2DraftParams p = w8_params;
                p.anchor_token_ids = d_s12_anchors.ptr;
                p.kv_slots = d_s12_slots.ptr;
                p.prefix_lens = d_s12_prefix.ptr;
                p.batch_size = batch_size;
                p.block_size = block_size;
                p.greedy = true;
                p.out_draft_tokens = d_s12_draft.ptr;
                p.out_cand_ids = d_s12_cands.ptr;
                p.out_draft_probs = d_s12_probs.ptr;
                p.out_final_hidden = write_hidden ? d_s12_hidden.ptr : nullptr;
                return p;
            };

            // 12a. B=1 blk=8 baseline vs B=2 blk=8 (M=16) numerical check.
            const auto p_b1_blk8 = make_s12_params(1, 8, true);
            model.draft_block(p_b1_blk8, blas.handle, stream);
            stream.wait();
            std::vector<int32_t> base_b1_blk8_draft(7);
            std::vector<uint16_t> base_b1_blk8_hidden(8 * kDFlash2HiddenSize);
            Q4_CHECK(cudaMemcpy(base_b1_blk8_draft.data(), d_s12_draft.ptr,
                                base_b1_blk8_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(base_b1_blk8_hidden.data(), d_s12_hidden.ptr,
                                base_b1_blk8_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            const auto p_b2_blk8 = make_s12_params(2, 8, true);
            model.draft_block(p_b2_blk8, blas.handle, stream);
            stream.wait();
            std::vector<int32_t> b2_blk8_draft(14);
            std::vector<uint16_t> b2_blk8_hidden(16 * kDFlash2HiddenSize);
            Q4_CHECK(cudaMemcpy(b2_blk8_draft.data(), d_s12_draft.ptr,
                                b2_blk8_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(b2_blk8_hidden.data(), d_s12_hidden.ptr,
                                b2_blk8_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            double b2_blk8_min_cos = 1.0;
            for (int b = 0; b < 2; ++b) {
                for (int e = 0; e < 7; ++e) {
                    require(b2_blk8_draft[static_cast<size_t>(b * 7 + e)] == base_b1_blk8_draft[static_cast<size_t>(e)],
                            "B=2 blk=8 lane " + std::to_string(b) + " draft token mismatch vs B=1 baseline");
                }
                const auto lane_h = std::span<const uint16_t>(b2_blk8_hidden)
                                        .subspan(static_cast<size_t>(b) * 8u * kDFlash2HiddenSize,
                                                 8u * kDFlash2HiddenSize);
                const auto par = eval_hidden_parity(lane_h, base_b1_blk8_hidden,
                                                    "B=2 blk=8 lane " + std::to_string(b));
                b2_blk8_min_cos = std::min(b2_blk8_min_cos, par.cos_sim);
                require(par.cos_sim > 0.999 && par.mean_abs_diff < 0.05,
                        "B=2 blk=8 final_hidden diverged from B=1 baseline");
                if (b > 0) {
                    const auto lane0_h = std::span<const uint16_t>(b2_blk8_hidden)
                                             .subspan(0u, 8u * kDFlash2HiddenSize);
                    require(std::equal(lane_h.begin(), lane_h.end(), lane0_h.begin()),
                            "B=2 blk=8 identical lanes must match bit-exact");
                }
            }

            // 12b. B=1 blk=4 baseline vs B=4 blk=4 (M=16) numerical check.
            const auto p_b1_blk4 = make_s12_params(1, 4, true);
            model.draft_block(p_b1_blk4, blas.handle, stream);
            stream.wait();
            std::vector<int32_t> base_b1_blk4_draft(3);
            std::vector<uint16_t> base_b1_blk4_hidden(4 * kDFlash2HiddenSize);
            Q4_CHECK(cudaMemcpy(base_b1_blk4_draft.data(), d_s12_draft.ptr,
                                base_b1_blk4_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(base_b1_blk4_hidden.data(), d_s12_hidden.ptr,
                                base_b1_blk4_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            const auto p_b4_blk4 = make_s12_params(4, 4, true);
            model.draft_block(p_b4_blk4, blas.handle, stream);
            stream.wait();
            std::vector<int32_t> b4_blk4_draft(12);
            std::vector<uint16_t> b4_blk4_hidden(16 * kDFlash2HiddenSize);
            Q4_CHECK(cudaMemcpy(b4_blk4_draft.data(), d_s12_draft.ptr,
                                b4_blk4_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(b4_blk4_hidden.data(), d_s12_hidden.ptr,
                                b4_blk4_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            double b4_blk4_min_cos = 1.0;
            for (int b = 0; b < 4; ++b) {
                for (int e = 0; e < 3; ++e) {
                    require(b4_blk4_draft[static_cast<size_t>(b * 3 + e)] == base_b1_blk4_draft[static_cast<size_t>(e)],
                            "B=4 blk=4 lane " + std::to_string(b) + " draft token mismatch vs B=1 baseline");
                }
                const auto lane_h = std::span<const uint16_t>(b4_blk4_hidden)
                                        .subspan(static_cast<size_t>(b) * 4u * kDFlash2HiddenSize,
                                                 4u * kDFlash2HiddenSize);
                const auto par = eval_hidden_parity(lane_h, base_b1_blk4_hidden,
                                                    "B=4 blk=4 lane " + std::to_string(b));
                b4_blk4_min_cos = std::min(b4_blk4_min_cos, par.cos_sim);
                require(par.cos_sim > 0.999 && par.mean_abs_diff < 0.05,
                        "B=4 blk=4 final_hidden diverged from B=1 baseline");
                if (b > 0) {
                    const auto lane0_h = std::span<const uint16_t>(b4_blk4_hidden)
                                             .subspan(0u, 4u * kDFlash2HiddenSize);
                    require(std::equal(lane_h.begin(), lane_h.end(), lane0_h.begin()),
                            "B=4 blk=4 identical lanes must match bit-exact");
                }
            }

            // 12c. W8A16 CUDA Graph draft_only latency for B=2 blk=8 (M=16) and B=4 blk=4 (M=16).
            const auto p_b2_blk8_bench = make_s12_params(2, 8, false);
            const auto p_b4_blk4_bench = make_s12_params(4, 4, false);
            const float draft_b2_blk8_ms = bench_graph_ms([&] {
                model.draft_block(p_b2_blk8_bench, blas.handle, stream);
            });
            std::vector<int32_t> b2_blk8_graph_draft(14);
            Q4_CHECK(cudaMemcpy(b2_blk8_graph_draft.data(), d_s12_draft.ptr,
                                b2_blk8_graph_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            require(b2_blk8_graph_draft == b2_blk8_draft,
                    "B=2 blk=8 CUDA Graph replay draft tokens diverged from eager");

            const float draft_b4_blk4_ms = bench_graph_ms([&] {
                model.draft_block(p_b4_blk4_bench, blas.handle, stream);
            });
            std::vector<int32_t> b4_blk4_graph_draft(12);
            Q4_CHECK(cudaMemcpy(b4_blk4_graph_draft.data(), d_s12_draft.ptr,
                                b4_blk4_graph_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            require(b4_blk4_graph_draft == b4_blk4_draft,
                    "B=4 blk=4 CUDA Graph replay draft tokens diverged from eager");

            // 12d. B=2 blk=4 step-major precompute_context_kv (on precommit_stream) +
            //      scatter_precomputed_kv_device (partial accept {4, 2} + ring wrap-around {2047, 10})
            //      numerical match vs eager commit_context_kv on both slots.
            q4::Stream precommit_stream;
            q4::Blas precommit_blas;
            precommit_blas.bind(precommit_stream);
            q4::Event pre_done_ev;

            constexpr int kPcB = 2;
            constexpr int kPcBlk = 4;
            constexpr int kPcSpos0 = static_cast<int>(kDFlash2SlidingWindow) - 1; // 2047 -> wraps 0,1,2
            constexpr int kPcSpos1 = 10;
            constexpr int kPcNtok0 = 4;
            constexpr int kPcNtok1 = 2; // partial accept (< kPcBlk)

            // Ensure ref slots (0, 1) and async pre-commit slots (2, 3) begin identical.
            model.copy_kv_slot(0, 2, stream);
            model.copy_kv_slot(1, 3, stream);

            std::vector<uint16_t> h_pc_l0 = h_aux; // [4, 10240]
            std::vector<uint16_t> h_pc_l1(static_cast<size_t>(kPcBlk) * kDFlash2TargetFeatureDim);
            for (size_t i = 0; i < h_pc_l1.size(); ++i) {
                h_pc_l1[i] = dflash2_f32_to_bf16_bits(
                    std::cos(static_cast<float>(i) * 0.0019f) * 0.25f);
            }
            // Pack step-major [block_size=4, batch_size=2, 10240] (row = t * B + b).
            std::vector<uint16_t> h_pc_step_major(
                static_cast<size_t>(kPcBlk * kPcB) * kDFlash2TargetFeatureDim);
            for (int t = 0; t < kPcBlk; ++t) {
                std::copy_n(h_pc_l0.data() + static_cast<size_t>(t) * kDFlash2TargetFeatureDim,
                            kDFlash2TargetFeatureDim,
                            h_pc_step_major.data() +
                                static_cast<size_t>(t * kPcB + 0) * kDFlash2TargetFeatureDim);
                std::copy_n(h_pc_l1.data() + static_cast<size_t>(t) * kDFlash2TargetFeatureDim,
                            kDFlash2TargetFeatureDim,
                            h_pc_step_major.data() +
                                static_cast<size_t>(t * kPcB + 1) * kDFlash2TargetFeatureDim);
            }

            q4::Buffer<q4::BF16> d_pc_l0(h_pc_l0.size());
            q4::Buffer<q4::BF16> d_pc_l1(h_pc_l1.size());
            q4::Buffer<q4::BF16> d_pc_step_major(h_pc_step_major.size());
            q4::Buffer<int32_t> d_pc_ntok(kPcB);
            q4::Buffer<int32_t> d_pc_slots(kPcB);
            q4::Buffer<int32_t> d_pc_spos(kPcB);

            const int32_t h_pc_ntok[kPcB] = {kPcNtok0, kPcNtok1};
            const int32_t h_pc_slots[kPcB] = {2, 3};
            const int32_t h_pc_spos[kPcB] = {kPcSpos0, kPcSpos1};
            Q4_CHECK(cudaMemcpyAsync(d_pc_l0.ptr, h_pc_l0.data(), d_pc_l0.bytes(),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_pc_l1.ptr, h_pc_l1.data(), d_pc_l1.bytes(),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_pc_step_major.ptr, h_pc_step_major.data(),
                                     d_pc_step_major.bytes(), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_pc_ntok.ptr, h_pc_ntok, sizeof(h_pc_ntok),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_pc_slots.ptr, h_pc_slots, sizeof(h_pc_slots),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_pc_spos.ptr, h_pc_spos, sizeof(h_pc_spos),
                                     cudaMemcpyHostToDevice, stream));

            // Eager references into slots 0 & 1.
            model.commit_context_kv(d_pc_l0.ptr, kPcNtok0, /*kv_slot=*/0, kPcSpos0,
                                    blas.handle, stream);
            model.commit_context_kv(d_pc_l1.ptr, kPcNtok1, /*kv_slot=*/1, kPcSpos1,
                                    blas.handle, stream);
            stream.wait();

            // Async step 1 (precompute) on precommit_stream -> event join -> step 2 scatter on primary stream.
            model.precompute_context_kv(d_pc_step_major.ptr, kPcB, kPcBlk,
                                        d_pc_spos.ptr, precommit_blas.handle, precommit_stream);
            pre_done_ev.record(precommit_stream);
            Q4_CHECK(cudaStreamWaitEvent(stream, pre_done_ev.handle, 0));
            model.scatter_precomputed_kv_device(kPcB, kPcBlk, d_pc_ntok.ptr,
                                                d_pc_slots.ptr, d_pc_spos.ptr, stream);
            stream.wait();

            auto verify_pc_slot = [&](int ref_slot, int pc_slot, int start_pos, int ntok) -> double {
                std::vector<uint16_t> rk(kDFlash2KvHalfSlotElems), pk(kDFlash2KvHalfSlotElems);
                std::vector<uint16_t> rv(kDFlash2KvHalfSlotElems), pv(kDFlash2KvHalfSlotElems);
                const size_t bytes = kDFlash2KvHalfSlotElems * sizeof(uint16_t);
                Q4_CHECK(cudaMemcpy(rk.data(),
                                    model.k_cache() + static_cast<size_t>(ref_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(pk.data(),
                                    model.k_cache() + static_cast<size_t>(pc_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(rv.data(),
                                    model.v_cache() + static_cast<size_t>(ref_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(pv.data(),
                                    model.v_cache() + static_cast<size_t>(pc_slot) * kDFlash2KvHalfSlotElems,
                                    bytes, cudaMemcpyDeviceToHost));

                std::vector<bool> written(kDFlash2SlidingWindow, false);
                for (int t = 0; t < ntok; ++t) {
                    written[static_cast<size_t>(start_pos + t) % kDFlash2SlidingWindow] = true;
                }
                double max_diff = 0.0;
                for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
                    for (size_t h = 0; h < kDFlash2NumKVHeads; ++h) {
                        for (size_t p = 0; p < kDFlash2SlidingWindow; ++p) {
                            const size_t base =
                                ((l * kDFlash2NumKVHeads + h) * kDFlash2SlidingWindow + p) *
                                kDFlash2HeadDim;
                            if (!written[p]) {
                                for (size_t d = 0; d < kDFlash2HeadDim; ++d) {
                                    require(rk[base + d] == pk[base + d] &&
                                                rv[base + d] == pv[base + d],
                                            "B=2 blk=4 precompute+scatter corrupted untouched ring slot");
                                }
                            } else {
                                for (size_t d = 0; d < kDFlash2HeadDim; ++d) {
                                    const double rkf = static_cast<double>(dflash2_bf16_bits_to_f32(rk[base + d]));
                                    const double pkf = static_cast<double>(dflash2_bf16_bits_to_f32(pk[base + d]));
                                    const double rvf = static_cast<double>(dflash2_bf16_bits_to_f32(rv[base + d]));
                                    const double pvf = static_cast<double>(dflash2_bf16_bits_to_f32(pv[base + d]));
                                    const double dk = std::fabs(rkf - pkf);
                                    const double dv = std::fabs(rvf - pvf);
                                    require(dk <= 0.05 + 0.02 * std::fabs(rkf),
                                            "B=2 blk=4 precompute+scatter K mismatch vs eager");
                                    require(dv <= 0.05 + 0.02 * std::fabs(rvf),
                                            "B=2 blk=4 precompute+scatter V mismatch vs eager");
                                    max_diff = std::max(max_diff, std::max(dk, dv));
                                }
                            }
                        }
                    }
                }
                return max_diff;
            };

            const double pc_diff0 = verify_pc_slot(0, 2, kPcSpos0, kPcNtok0);
            const double pc_diff1 = verify_pc_slot(1, 3, kPcSpos1, kPcNtok1);

            std::cout << "[PASS] Section 12 M=9..16 Fused 5-Layer & B=2 blk=4 Async Pre-Commit: "
                      << "cos_min(B2x8=" << b2_blk8_min_cos << ", B4x4=" << b4_blk4_min_cos << "), "
                      << "draft(B2,blk8)=" << draft_b2_blk8_ms << " ms, "
                      << "draft(B4,blk4)=" << draft_b4_blk4_ms << " ms, "
                      << "B2x4_precommit_diff=(" << pc_diff0 << "," << pc_diff1 << ")\n";
        }

        // Helper for Sections 13..15: env var guard (restores automatically when leaving scope).
        struct EnvGuard {
            const char* name;
            bool had_val;
            std::string old_val;
            explicit EnvGuard(const char* n) : name(n), had_val(false) {
                if (const char* v = std::getenv(name); v != nullptr) {
                    had_val = true;
                    old_val = v;
                }
            }
            ~EnvGuard() {
                if (had_val) {
                    ::setenv(name, old_val.c_str(), 1);
                } else {
                    ::unsetenv(name);
                }
            }
        };

        // Shared device buffers sized for up to B=16, M=32 across Sections 13, 14, and 15.
        constexpr int kMaxTestBatch = 16;
        constexpr int kMaxTestM = 32;
        q4::Buffer<int32_t> d_hi_anchors(kMaxTestBatch);
        q4::Buffer<int32_t> d_hi_slots(kMaxTestBatch);
        q4::Buffer<int32_t> d_hi_prefix(kMaxTestBatch);
        q4::Buffer<int32_t> d_hi_draft(kMaxTestM);
        q4::Buffer<int32_t> d_hi_cands(kMaxTestM * kDFlash2SelectorTopK);
        q4::Buffer<float> d_hi_probs(kMaxTestM * kDFlash2SelectorTopK);
        q4::Buffer<q4::BF16> d_hi_hidden(kMaxTestM * kDFlash2HiddenSize);

        std::vector<int32_t> h_hi_anchors(kMaxTestBatch, kAnchor);
        std::vector<int32_t> h_hi_slots(kMaxTestBatch);
        std::vector<int32_t> h_hi_prefix(kMaxTestBatch, P);
        for (int i = 0; i < kMaxTestBatch; ++i) h_hi_slots[static_cast<size_t>(i)] = i;
        Q4_CHECK(cudaMemcpyAsync(d_hi_anchors.ptr, h_hi_anchors.data(), d_hi_anchors.bytes(),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_hi_slots.ptr, h_hi_slots.data(), d_hi_slots.bytes(),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_hi_prefix.ptr, h_hi_prefix.data(), d_hi_prefix.bytes(),
                                 cudaMemcpyHostToDevice, stream));

        // Restore clean P=4 context in slot 0 and broadcast to slots 1..15.
        model.commit_context_kv(d_aux_captured.ptr, P, /*kv_slot=*/0, /*start_pos=*/0,
                                blas.handle, stream);
        for (int s = 1; s < kMaxTestBatch; ++s) {
            model.copy_kv_slot(0, s, stream);
        }
        stream.wait();

        auto make_hi_params = [&](int batch_size, int block_size,
                                  int lm_head_mode, int weights_w8_mode,
                                  bool write_hidden) {
            DFlash2DraftParams p = params;
            p.anchor_token_ids = d_hi_anchors.ptr;
            p.kv_slots = d_hi_slots.ptr;
            p.prefix_lens = d_hi_prefix.ptr;
            p.batch_size = batch_size;
            p.block_size = block_size;
            p.greedy = true;
            p.use_bf16_lm_head = (lm_head_mode == 0);
            p.draft_lm_head_mode = lm_head_mode;
            p.draft_weights_w8_mode = weights_w8_mode;
            p.out_draft_tokens = d_hi_draft.ptr;
            p.out_cand_ids = d_hi_cands.ptr;
            p.out_draft_probs = d_hi_probs.ptr;
            p.out_final_hidden = write_hidden ? d_hi_hidden.ptr : nullptr;
            return p;
        };

        auto set_recall_vs = [](const std::vector<int32_t>& got,
                                const std::vector<int32_t>& ref,
                                int slots,
                                int* out_exact_pos,
                                int* out_min_slot_recall,
                                int* out_total_recall) {
            int exact_pos = 0;
            int total_recall = 0;
            int min_slot = static_cast<int>(kDFlash2SelectorTopK);
            for (int e = 0; e < slots; ++e) {
                const size_t base = static_cast<size_t>(e) * kDFlash2SelectorTopK;
                int slot_rec = 0;
                for (size_t c = 0; c < kDFlash2SelectorTopK; ++c) {
                    const int32_t g = got[base + c];
                    if (g == ref[base + c]) ++exact_pos;
                    for (size_t r = 0; r < kDFlash2SelectorTopK; ++r) {
                        if (g == ref[base + r]) {
                            ++slot_rec;
                            break;
                        }
                    }
                }
                total_recall += slot_rec;
                if (slot_rec < min_slot) min_slot = slot_rec;
            }
            if (out_exact_pos) *out_exact_pos = exact_pos;
            if (out_min_slot_recall) *out_min_slot_recall = min_slot;
            if (out_total_recall) *out_total_recall = total_recall;
        };

        // 13. Draft-Only W4A16 INT4 LM Head Consistency, Recall & Single-Pass M<=32 Latency.
        {
            require(!model.has_draft_lm_head_w4a16(),
                    "has_draft_lm_head_w4a16() must be false before init_draft_lm_head_w4a16()");
            model.init_draft_lm_head_w4a16(d_lm_head.ptr, stream);
            stream.wait();
            require(model.has_draft_lm_head_w4a16(),
                    "has_draft_lm_head_w4a16() must be true after init_draft_lm_head_w4a16()");

            // 13a. Explicit W4A16 (draft_lm_head_mode=2) on B=1 blk=8 (G_rows=7, tests <8>).
            const auto p_w4_b1_blk8 = make_hi_params(1, 8, /*lm_head_mode=*/2, /*w8_mode=*/0, true);
            model.draft_block(p_w4_b1_blk8, blas.handle, stream);
            stream.wait();
            std::vector<int32_t> w4_draft(7);
            std::vector<int32_t> w4_cands(7u * kDFlash2SelectorTopK);
            Q4_CHECK(cudaMemcpy(w4_draft.data(), d_hi_draft.ptr,
                                w4_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(w4_cands.data(), d_hi_cands.ptr,
                                w4_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            // Compare GPU W4A16 cand_ids against CPU W4A16 oracle on gpu_pred_hidden.
            std::vector<uint32_t> cpu_w4_packed(kDFlash2VocabSize * kDFlash2DraftLmHeadW4PackedCols);
            std::vector<float> cpu_w4_scales(kDFlash2VocabSize * kDFlash2DraftLmHeadW4GroupsPerRow);
            dflash2_quantize_lm_head_w4_cpu(h_lm_head, cpu_w4_packed, cpu_w4_scales,
                                            kDFlash2VocabSize, kDFlash2HiddenSize);
            std::vector<float> cpu_w4_unary(7u * kDFlash2SelectorTopK);
            std::vector<int32_t> cpu_w4_cands(7u * kDFlash2SelectorTopK);
            dflash2_lm_head_w4_topk_cpu(gpu_pred_hidden, cpu_w4_packed, cpu_w4_scales,
                                        cpu_w4_unary, cpu_w4_cands,
                                        7u, kDFlash2VocabSize, kDFlash2HiddenSize,
                                        kDFlash2SelectorTopK);
            std::vector<int32_t> cpu_w4_draft(7u);
            dflash2_candidate_selector_cpu(
                cpu_hp, cpu_w4_cands, cpu_w4_unary,
                cpu_w.selector_pred_codebook, cpu_w.selector_succ_codebook,
                kAnchor, 7u, /*greedy=*/true, 0.0f, {}, cpu_w4_draft, {});

            int oracle_exact = 0, oracle_min_rec = 0, oracle_tot_rec = 0;
            set_recall_vs(w4_cands, cpu_w4_cands, 7, &oracle_exact, &oracle_min_rec, &oracle_tot_rec);
            int oracle_draft_match = 0;
            for (int e = 0; e < 7; ++e) {
                if (w4_draft[static_cast<size_t>(e)] == cpu_w4_draft[static_cast<size_t>(e)]) {
                    ++oracle_draft_match;
                }
            }

            // Recall & draft token agreement vs BF16 (gpu_cands/gpu_draft) & W8A16 (w8_cands/w8_draft).
            int bf16_exact = 0, bf16_min_rec = 0, bf16_tot_rec = 0;
            set_recall_vs(w4_cands, gpu_cands, 7, &bf16_exact, &bf16_min_rec, &bf16_tot_rec);
            int w8_exact = 0, w8_min_rec = 0, w8_tot_rec = 0;
            set_recall_vs(w4_cands, w8_cands, 7, &w8_exact, &w8_min_rec, &w8_tot_rec);
            int w4_vs_bf16_draft = 0, w4_vs_w8_draft = 0;
            for (int e = 0; e < 7; ++e) {
                if (w4_draft[static_cast<size_t>(e)] == gpu_draft[static_cast<size_t>(e)]) ++w4_vs_bf16_draft;
                if (w4_draft[static_cast<size_t>(e)] == w8_draft[static_cast<size_t>(e)]) ++w4_vs_w8_draft;
            }
            require(oracle_min_rec >= 15,
                    "GPU W4A16 vs CPU W4A16 oracle recall < 15/16 on at least one slot (min=" +
                        std::to_string(oracle_min_rec) + "/16)");

            // 13b. Env toggle check for draft_lm_head_mode=-1 with Q4_DFLASH_LM_HEAD_W4=1 vs 0.
            {
                EnvGuard env_w4("Q4_DFLASH_LM_HEAD_W4");
                std::vector<int32_t> env_draft(7);
                std::vector<int32_t> env_cands(7u * kDFlash2SelectorTopK);

                ::setenv("Q4_DFLASH_LM_HEAD_W4", "1", 1);
                const auto p_auto = make_hi_params(1, 8, /*lm_head_mode=*/-1, /*w8_mode=*/0, false);
                model.draft_block(p_auto, blas.handle, stream);
                stream.wait();
                Q4_CHECK(cudaMemcpy(env_draft.data(), d_hi_draft.ptr,
                                    env_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(env_cands.data(), d_hi_cands.ptr,
                                    env_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(env_cands == w4_cands && env_draft == w4_draft,
                        "Q4_DFLASH_LM_HEAD_W4=1 auto mode diverged from explicit draft_lm_head_mode=2");

                ::setenv("Q4_DFLASH_LM_HEAD_W4", "0", 1);
                model.draft_block(p_auto, blas.handle, stream);
                stream.wait();
                Q4_CHECK(cudaMemcpy(env_draft.data(), d_hi_draft.ptr,
                                    env_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(env_cands.data(), d_hi_cands.ptr,
                                    env_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(env_cands == w8_cands && env_draft == w8_draft,
                        "Q4_DFLASH_LM_HEAD_W4=0 auto mode diverged from explicit draft_lm_head_mode=1");
            }

            // 13c. CUDA Graph draft_block latency (us): W4A16 vs W8A16 across M=4..32.
            struct Shape {
                int b;
                int blk;
                const char* label;
            };
            const Shape shapes[] = {
                {1, 4, "M4(B1,blk4)"},
                {1, 8, "M8(B1,blk8)"},
                {4, 4, "M16(B4,blk4)"},
                {2, 8, "M16(B2,blk8)"},
                {6, 4, "M24(B6,blk4)"},
                {8, 4, "M32(B8,blk4)"},
                {4, 8, "M32(B4,blk8)"},
                {16, 2, "M32(B16,blk2)"},
            };

            std::cout << "[PASS] Section 13 W4A16 LM Head parity: "
                      << "oracle_exact=" << oracle_exact << "/112 "
                      << "(recall=" << oracle_tot_rec << "/112, min_slot=" << oracle_min_rec << "/16, "
                      << "draft=" << oracle_draft_match << "/7), "
                      << "vs_BF16(recall=" << bf16_tot_rec << "/112, min=" << bf16_min_rec
                      << "/16, exact=" << bf16_exact << "/112, draft=" << w4_vs_bf16_draft << "/7), "
                      << "vs_W8A16(recall=" << w8_tot_rec << "/112, min=" << w8_min_rec
                      << "/16, exact=" << w8_exact << "/112, draft=" << w4_vs_w8_draft << "/7)\n";
            std::cout << "[BENCH] Section 13 W4A16 vs W8A16 draft_block CUDA Graph latency (us):\n";
            for (const auto& s : shapes) {
                const auto pw4 = make_hi_params(s.b, s.blk, /*lm_head_mode=*/2, /*w8_mode=*/0, false);
                const auto pw8 = make_hi_params(s.b, s.blk, /*lm_head_mode=*/1, /*w8_mode=*/0, false);
                const float w4_us = bench_graph_ms([&] {
                    model.draft_block(pw4, blas.handle, stream);
                }) * 1000.0f;
                const float w8_us = bench_graph_ms([&] {
                    model.draft_block(pw8, blas.handle, stream);
                }) * 1000.0f;
                std::cout << "  " << s.label << ": W4A16=" << w4_us << " us, W8A16=" << w8_us
                          << " us, delta=" << (w4_us - w8_us) << " us"
                          << " (speedup=" << (w8_us / (w4_us + 1e-6f)) << "x)\n";
            }
        }

        // 14. BF16 5-layer numerical check across all three M ranges.
        {
            struct BatchCase {
                int b;
                int blk;
                const char* label;
            };
            const BatchCase cases[] = {
                {2, 4, "B2x4(M8)"},
                {4, 4, "B4x4(M16)"},
                {6, 4, "B6x4(M24)"},
                {8, 4, "B8x4(M32)"},
                {4, 8, "B4x8(M32)"},
                {16, 2, "B16x2(M32)"},
            };

            auto run_b1_base = [&](int blk, std::vector<int32_t>& out_draft,
                                   std::vector<uint16_t>& out_h) {
                const int gamma = blk - 1;
                const auto p1 = make_hi_params(1, blk, /*lm_head_mode=*/2, /*w8_mode=*/0, true);
                model.draft_block(p1, blas.handle, stream);
                stream.wait();
                out_draft.resize(static_cast<size_t>(gamma));
                out_h.resize(static_cast<size_t>(blk) * kDFlash2HiddenSize);
                Q4_CHECK(cudaMemcpy(out_draft.data(), d_hi_draft.ptr,
                                    out_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(out_h.data(), d_hi_hidden.ptr,
                                    out_h.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            };

            std::vector<int32_t> base_d2, base_d4, base_d8;
            std::vector<uint16_t> base_h2, base_h4, base_h8;
            run_b1_base(2, base_d2, base_h2);
            run_b1_base(4, base_d4, base_h4);
            run_b1_base(8, base_d8, base_h8);

            std::string summary;
            for (const auto& c : cases) {
                const int gamma = c.blk - 1;
                const auto& b_draft = (c.blk == 2) ? base_d2 : ((c.blk == 4) ? base_d4 : base_d8);
                const auto& b_hidden = (c.blk == 2) ? base_h2 : ((c.blk == 4) ? base_h4 : base_h8);

                const auto pb = make_hi_params(c.b, c.blk, /*lm_head_mode=*/2, /*w8_mode=*/0, true);
                const int m = c.b * c.blk;
                const bool check_replay = c.blk == 4;
                const size_t bytes = static_cast<size_t>(m) * kDFlash2HiddenSize * sizeof(uint16_t);
                if (check_replay) Q4_CHECK(cudaMemsetAsync(d_hi_hidden.ptr, 0xff, bytes, stream));
                model.draft_block(pb, blas.handle, stream);
                stream.wait();

                std::vector<int32_t> got_draft(static_cast<size_t>(c.b * gamma));
                std::vector<uint16_t> got_hidden(static_cast<size_t>(c.b * c.blk) * kDFlash2HiddenSize);
                Q4_CHECK(cudaMemcpy(got_draft.data(), d_hi_draft.ptr,
                                    got_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(got_hidden.data(), d_hi_hidden.ptr,
                                    got_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                double min_cos = 1.0;
                const size_t lane_elems = static_cast<size_t>(c.blk) * kDFlash2HiddenSize;
                const auto lane0_h = std::span<const uint16_t>(got_hidden).subspan(0u, lane_elems);
                for (int b = 0; b < c.b; ++b) {
                    for (int e = 0; e < gamma; ++e) {
                        require(got_draft[static_cast<size_t>(b * gamma + e)] ==
                                    b_draft[static_cast<size_t>(e)],
                                std::string(c.label) + " lane " + std::to_string(b) +
                                    " draft token mismatch vs B=1 baseline");
                    }
                    const auto lane_h = std::span<const uint16_t>(got_hidden)
                                            .subspan(static_cast<size_t>(b) * lane_elems, lane_elems);
                    const auto par = eval_hidden_parity(
                        lane_h, b_hidden, std::string(c.label) + " lane " + std::to_string(b));
                    min_cos = std::min(min_cos, par.cos_sim);
                    require(par.cos_sim > 0.999 && par.mean_abs_diff < 0.05,
                            std::string(c.label) + " final_hidden diverged from B=1 baseline (cos=" +
                                std::to_string(par.cos_sim) + ", mean_abs=" +
                                std::to_string(par.mean_abs_diff) + ")");
                    if (b > 0) {
                        require(std::equal(lane_h.begin(), lane_h.end(), lane0_h.begin()),
                                std::string(c.label) + " identical lanes must match bit-exact");
                    }
                }

                // Check each BF16 tile size with an untimed replay. Eager above already warmed up the path
                // and checked finite hidden values, so stale BF16 NaNs cannot compare equal.
                if (check_replay) {
                    std::vector<uint16_t> replay(got_hidden.size());
                    Q4_CHECK(cudaMemsetAsync(d_hi_hidden.ptr, 0xff, bytes, stream));
                    q4::engine::CudaGraphCaptureScope capture(stream);
                    model.draft_block(pb, blas.handle, stream);
                    auto exec = capture.end_and_instantiate();
                    exec.launch(stream);
                    stream.wait();
                    Q4_CHECK(cudaMemcpy(replay.data(), d_hi_hidden.ptr, bytes, cudaMemcpyDeviceToHost));
                    require(replay == got_hidden,
                            std::string(c.label) + " CUDA Graph final_hidden diverged from eager");
                }
                if (m <= 16) continue;  // Keep the original timing cases and no-hidden-write path.

                // CUDA Graph replay bit-exact vs eager.
                const auto pb_graph = make_hi_params(c.b, c.blk, /*lm_head_mode=*/2, /*w8_mode=*/0, false);
                const float g_us = bench_graph_ms([&] {
                    model.draft_block(pb_graph, blas.handle, stream);
                }) * 1000.0f;
                std::vector<int32_t> graph_draft(static_cast<size_t>(c.b * gamma));
                Q4_CHECK(cudaMemcpy(graph_draft.data(), d_hi_draft.ptr,
                                    graph_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(graph_draft == got_draft,
                        std::string(c.label) + " CUDA Graph replay draft tokens diverged from eager");

                if (!summary.empty()) summary += ", ";
                summary += std::string(c.label) + ":cos=" + std::to_string(min_cos) +
                           "@" + std::to_string(g_us) + "us";
            }

            std::cout << "[PASS] Section 14 BF16 graph hidden M=8/16/24/32, Fused 5-Layer TC Parity ("
                      << summary << ")\n";
        }

        // 15. Draft-Only W8A16 5-Layer Weights Toggle Consistency & Latency.
        {
            require(!model.has_draft_layers_w8a16(),
                    "has_draft_layers_w8a16() must be false before init_draft_layers_w8a16()");
            model.init_draft_layers_w8a16(stream);
            stream.wait();
            require(model.has_draft_layers_w8a16(),
                    "has_draft_layers_w8a16() must be true after init_draft_layers_w8a16()");

            struct LayerBenchCase {
                int b;
                int blk;
                const char* label;
            };
            const LayerBenchCase cases[] = {
                {1, 4, "M4(B1,blk4)"},
                {1, 8, "M8(B1,blk8)"},
                {4, 4, "M16(B4,blk4)"},
                {8, 4, "M32(B8,blk4)"},
            };

            std::vector<int32_t> ref_b1_blk8_bf16_draft;
            std::vector<int32_t> ref_b1_blk8_w8_draft;

            std::cout << "[BENCH] Section 15 Draft-Only W8A16 5-Layer Weights Parity & Latency (us):\n";
            for (const auto& c : cases) {
                const int gamma = c.blk - 1;
                const int m_rows = c.b * c.blk;
                const size_t draft_elems = static_cast<size_t>(c.b * gamma);
                const size_t hidden_elems = static_cast<size_t>(m_rows) * kDFlash2HiddenSize;

                const auto p_bf16 = make_hi_params(c.b, c.blk, /*lm_head_mode=*/2, /*w8_mode=*/0, true);
                const auto p_w8 = make_hi_params(c.b, c.blk, /*lm_head_mode=*/2, /*w8_mode=*/1, true);

                model.draft_block(p_bf16, blas.handle, stream);
                stream.wait();
                std::vector<int32_t> d_bf16_h(draft_elems);
                std::vector<uint16_t> h_bf16(hidden_elems);
                Q4_CHECK(cudaMemcpy(d_bf16_h.data(), d_hi_draft.ptr,
                                    draft_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(h_bf16.data(), d_hi_hidden.ptr,
                                    hidden_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                model.draft_block(p_w8, blas.handle, stream);
                stream.wait();
                std::vector<int32_t> d_w8_h(draft_elems);
                std::vector<uint16_t> h_w8(hidden_elems);
                Q4_CHECK(cudaMemcpy(d_w8_h.data(), d_hi_draft.ptr,
                                    draft_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(h_w8.data(), d_hi_hidden.ptr,
                                    hidden_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                const auto par = eval_hidden_parity(
                    h_w8, h_bf16, std::string("Section15 W8 layers ") + c.label);
                if (c.blk == 4) {
                    require(par.cos_sim > 0.995,
                            std::string("Section 15 W8A16 layers cos_sim <= 0.995 at ") + c.label +
                                " (cos=" + std::to_string(par.cos_sim) + ")");
                    if (c.b > 1) {
                        const size_t lane_elems = static_cast<size_t>(c.blk) * kDFlash2HiddenSize;
                        const auto lane0 = std::span<const uint16_t>(h_w8).subspan(0u, lane_elems);
                        for (int b = 1; b < c.b; ++b) {
                            const auto lane_b = std::span<const uint16_t>(h_w8)
                                                    .subspan(static_cast<size_t>(b) * lane_elems,
                                                             lane_elems);
                            require(std::equal(lane_b.begin(), lane_b.end(), lane0.begin()),
                                    std::string("Section 15 W8A16 identical lanes diverged at ") +
                                        c.label);
                        }
                    }
                } else {
                    // For P=4 blk=8, verify first 4 slots (anchor + 3 speculative slots) > 0.995
                    // and full 8-slot block > 0.85 (causal 10-hop conv amplifies 1% weight noise on tail MASKs).
                    const auto par_head4 = eval_hidden_parity(
                        std::span<const uint16_t>(h_w8).subspan(0u, 4u * kDFlash2HiddenSize),
                        std::span<const uint16_t>(h_bf16).subspan(0u, 4u * kDFlash2HiddenSize),
                        "Section15 W8 layers M8 head4");
                    require(par_head4.cos_sim > 0.995 && par.cos_sim > 0.85,
                            std::string("Section 15 W8A16 layers parity failed at ") + c.label +
                                " (head4_cos=" + std::to_string(par_head4.cos_sim) +
                                ", full_cos=" + std::to_string(par.cos_sim) + ")");
                }

                int matches = 0;
                for (size_t i = 0; i < draft_elems; ++i) {
                    if (d_w8_h[i] == d_bf16_h[i]) ++matches;
                }

                // CUDA Graph replay bit-exactness check for W8A16 layers.
                const auto p_bf16_bench = make_hi_params(c.b, c.blk, /*lm_head_mode=*/2, /*w8_mode=*/0, false);
                const auto p_w8_bench = make_hi_params(c.b, c.blk, /*lm_head_mode=*/2, /*w8_mode=*/1, false);
                const float bf16_us = bench_graph_ms([&] {
                    model.draft_block(p_bf16_bench, blas.handle, stream);
                }) * 1000.0f;
                const float w8_us = bench_graph_ms([&] {
                    model.draft_block(p_w8_bench, blas.handle, stream);
                }) * 1000.0f;

                std::vector<int32_t> g_w8_draft(draft_elems);
                Q4_CHECK(cudaMemcpy(g_w8_draft.data(), d_hi_draft.ptr,
                                    draft_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(g_w8_draft == d_w8_h,
                        std::string("Section 15 W8A16 layers CUDA Graph replay diverged at ") + c.label);

                if (c.b == 1 && c.blk == 8) {
                    ref_b1_blk8_bf16_draft = d_bf16_h;
                    ref_b1_blk8_w8_draft = d_w8_h;
                }

                std::cout << "  " << c.label << ": cos_sim=" << par.cos_sim
                          << " draft_match=" << matches << "/" << draft_elems
                          << " BF16_layers=" << bf16_us << " us"
                          << " W8_layers=" << w8_us << " us"
                          << " delta=" << (w8_us - bf16_us) << " us"
                          << " (speedup=" << (bf16_us / (w8_us + 1e-6f)) << "x)\n";
            }

            // Mode 2 (L1..L4 W8A16 + L0 BF16) high-precision consistency check on P=4 blk=8 (recovers full cos > 0.99!).
            std::vector<int32_t> ref_b1_blk8_w8m2_draft(7);
            {
                const auto p_bf16 = make_hi_params(1, 8, /*lm_head_mode=*/2, /*w8_mode=*/0, true);
                const auto p_m2 = make_hi_params(1, 8, /*lm_head_mode=*/2, /*w8_mode=*/2, true);
                model.draft_block(p_bf16, blas.handle, stream);
                stream.wait();
                std::vector<uint16_t> h_bf16(8u * kDFlash2HiddenSize);
                Q4_CHECK(cudaMemcpy(h_bf16.data(), d_hi_hidden.ptr,
                                    h_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                model.draft_block(p_m2, blas.handle, stream);
                stream.wait();
                std::vector<uint16_t> h_m2(8u * kDFlash2HiddenSize);
                Q4_CHECK(cudaMemcpy(h_m2.data(), d_hi_hidden.ptr,
                                    h_m2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                Q4_CHECK(cudaMemcpy(ref_b1_blk8_w8m2_draft.data(), d_hi_draft.ptr,
                                    ref_b1_blk8_w8m2_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                const auto par_m2 = eval_hidden_parity(h_m2, h_bf16, "Section15 W8 mode=2 M8");
                require(par_m2.cos_sim > 0.99,
                        "Section 15 W8A16 mode=2 (L1..L4 W8 + L0 BF16) M8 full cos_sim <= 0.99 (cos=" +
                            std::to_string(par_m2.cos_sim) + ")");
                const auto p_m2_bench = make_hi_params(1, 8, /*lm_head_mode=*/2, /*w8_mode=*/2, false);
                const float m2_us = bench_graph_ms([&] {
                    model.draft_block(p_m2_bench, blas.handle, stream);
                }) * 1000.0f;
                int m2_matches = 0;
                for (size_t i = 0; i < 7u; ++i) {
                    if (ref_b1_blk8_w8m2_draft[i] == ref_b1_blk8_bf16_draft[i]) ++m2_matches;
                }
                std::cout << "  M8(B1,blk8) mode=2 (L1..L4 W8 + L0 BF16): cos_sim=" << par_m2.cos_sim
                          << " draft_match=" << m2_matches << "/7"
                          << " W8_mode2=" << m2_us << " us\n";
            }

            // Env toggle check: Q4_DFLASH_DRAFT_W8=0|1|2 with draft_weights_w8_mode=-1.
            {
                EnvGuard env_dw8("Q4_DFLASH_DRAFT_W8");
                std::vector<int32_t> env_d(7);
                const auto p_auto = make_hi_params(1, 8, /*lm_head_mode=*/2, /*w8_mode=*/-1, false);

                ::setenv("Q4_DFLASH_DRAFT_W8", "1", 1);
                model.draft_block(p_auto, blas.handle, stream);
                stream.wait();
                Q4_CHECK(cudaMemcpy(env_d.data(), d_hi_draft.ptr,
                                    env_d.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(env_d == ref_b1_blk8_w8_draft,
                        "Q4_DFLASH_DRAFT_W8=1 auto mode diverged from explicit draft_weights_w8_mode=1");

                ::setenv("Q4_DFLASH_DRAFT_W8", "2", 1);
                model.draft_block(p_auto, blas.handle, stream);
                stream.wait();
                Q4_CHECK(cudaMemcpy(env_d.data(), d_hi_draft.ptr,
                                    env_d.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(env_d == ref_b1_blk8_w8m2_draft,
                        "Q4_DFLASH_DRAFT_W8=2 auto mode diverged from explicit draft_weights_w8_mode=2");

                ::setenv("Q4_DFLASH_DRAFT_W8", "0", 1);
                model.draft_block(p_auto, blas.handle, stream);
                stream.wait();
                Q4_CHECK(cudaMemcpy(env_d.data(), d_hi_draft.ptr,
                                    env_d.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(env_d == ref_b1_blk8_bf16_draft,
                        "Q4_DFLASH_DRAFT_W8=0 auto mode diverged from explicit draft_weights_w8_mode=0");
            }

            std::cout << "[PASS] Section 15 Draft-Only W8A16 5-Layer Weights Toggle Parity & Latency\n";
        }

        // ====================================================================
        // Section 13: B=1 2-Branch DFlash2 Tree Selector (blk=4 -> 2x3 drafts)
        //   Bit-exact match vs dflash2_candidate_selector_tree2_cpu (greedy +
        //   stochastic without-replacement) & CUDA Graph capture/replay latency!
        // ====================================================================
        {
            constexpr int kTreeBlk = 4;
            constexpr int kTreeGamma = kTreeBlk - 1;
            q4::Buffer<int32_t> d_ta(kTreeGamma);
            q4::Buffer<int32_t> d_tb(kTreeGamma);
            q4::Buffer<int32_t> d_tcands(kTreeGamma * kDFlash2SelectorTopK);
            q4::Buffer<float> d_tpa(kTreeGamma * kDFlash2SelectorTopK);
            q4::Buffer<float> d_tpb(kTreeGamma * kDFlash2SelectorTopK);
            q4::Buffer<q4::BF16> d_thid(kTreeBlk * kDFlash2HiddenSize);
            q4::Buffer<float> d_ttemp(1);
            q4::Buffer<float> d_ttopp(1);
            q4::Buffer<double> d_tua(kTreeGamma);
            q4::Buffer<double> d_tub(kTreeGamma);
            q4::Buffer<float> d_texp(1);

            DFlash2DraftParams tp{};
            tp.target_embed_tokens = d_embed.ptr;
            tp.target_lm_head = d_lm_head.ptr;
            tp.anchor_token_ids = d_anchor.ptr;
            tp.kv_slots = d_slots.ptr;
            tp.prefix_lens = d_prefix.ptr;
            tp.batch_size = 1;
            tp.block_size = kTreeBlk;
            tp.greedy = true;
            tp.use_bf16_lm_head = true;
            tp.out_draft_tokens = d_ta.ptr;
            tp.out_draft_tokens_b = d_tb.ptr;
            tp.out_cand_ids = d_tcands.ptr;
            tp.out_draft_probs = d_tpa.ptr;
            tp.out_draft_probs_b = d_tpb.ptr;
            tp.out_final_hidden = d_thid.ptr;
            tp.out_expected_accept = d_texp.ptr;

            model.draft_block(tp, blas.handle, stream);
            stream.wait();

            std::vector<int32_t> g_ta(kTreeGamma), g_tb(kTreeGamma);
            std::vector<int32_t> g_tcands(kTreeGamma * kDFlash2SelectorTopK);
            std::vector<uint16_t> g_thid(kTreeBlk * kDFlash2HiddenSize);
            Q4_CHECK(cudaMemcpy(g_ta.data(), d_ta.ptr, kTreeGamma * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(g_tb.data(), d_tb.ptr, kTreeGamma * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(g_tcands.data(), d_tcands.ptr, g_tcands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(g_thid.data(), d_thid.ptr, g_thid.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            require(g_ta[0] != g_tb[0], "GPU 2-branch greedy tree must emit distinct slot-0 tokens");

            // Exact CPU selector reference on GPU's own pred_hidden & unary logits
            const auto pred_h = std::span<const uint16_t>(g_thid)
                                    .subspan(kDFlash2HiddenSize, kTreeGamma * kDFlash2HiddenSize);
            std::vector<float> cpu_unary_t(kTreeGamma * kDFlash2SelectorTopK);
            for (size_t e = 0; e < kTreeGamma; ++e) {
                const uint16_t* rx = pred_h.data() + e * kDFlash2HiddenSize;
                for (size_t c = 0; c < kDFlash2SelectorTopK; ++c) {
                    const int32_t cid = g_tcands[e * kDFlash2SelectorTopK + c];
                    const uint16_t* rw = h_lm_head.data() + static_cast<size_t>(cid) * kDFlash2HiddenSize;
                    float acc = 0.0f;
                    for (size_t d = 0; d < kDFlash2HiddenSize; ++d) {
                        acc += dflash2_bf16_bits_to_f32(rx[d]) * dflash2_bf16_bits_to_f32(rw[d]);
                    }
                    cpu_unary_t[e * kDFlash2SelectorTopK + c] = dflash2_round_bf16_f32(acc);
                }
            }
            std::vector<uint16_t> cpu_hp_t(kTreeGamma * kDFlash2SelectorRank);
            dflash2_linear_bf16_cpu(pred_h, cpu_w.selector_hidden_proj, cpu_hp_t,
                                    kTreeGamma, kDFlash2SelectorRank, kDFlash2HiddenSize);
            std::vector<int32_t> c_ta(kTreeGamma), c_tb(kTreeGamma);
            dflash2_candidate_selector_tree2_cpu(
                cpu_hp_t, g_tcands, cpu_unary_t,
                cpu_w.selector_pred_codebook, cpu_w.selector_succ_codebook,
                kAnchor, kTreeGamma, /*greedy=*/true, 0.0f, {}, {}, c_ta, c_tb, {}, {});
            require(g_ta == c_ta && g_tb == c_tb,
                    "GPU vs CPU 2-branch greedy tree selector tokens mismatch");

            // Stochastic 2-branch consistency check
            const float h_temp = 0.8f;
            const float h_topp = 0.9f;
            const double h_ua[kTreeGamma] = {0.31, 0.57, 0.12};
            const double h_ub[kTreeGamma] = {0.64, 0.22, 0.81};
            Q4_CHECK(cudaMemcpyAsync(d_ttemp.ptr, &h_temp, sizeof(float), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_ttopp.ptr, &h_topp, sizeof(float), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_tua.ptr, h_ua, sizeof(h_ua), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_tub.ptr, h_ub, sizeof(h_ub), cudaMemcpyHostToDevice, stream));

            tp.greedy = false;
            tp.temperatures = d_ttemp.ptr;
            tp.top_ps = d_ttopp.ptr;
            tp.selector_uniforms = d_tua.ptr;
            tp.selector_uniforms_b = d_tub.ptr;
            model.draft_block(tp, blas.handle, stream);
            stream.wait();

            std::vector<float> g_tpa(kTreeGamma * kDFlash2SelectorTopK);
            std::vector<float> g_tpb(kTreeGamma * kDFlash2SelectorTopK);
            Q4_CHECK(cudaMemcpy(g_ta.data(), d_ta.ptr, kTreeGamma * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(g_tb.data(), d_tb.ptr, kTreeGamma * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(g_tpa.data(), d_tpa.ptr, g_tpa.size() * sizeof(float), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(g_tpb.data(), d_tpb.ptr, g_tpb.size() * sizeof(float), cudaMemcpyDeviceToHost));

            Q4_CHECK(cudaMemcpy(g_tcands.data(), d_tcands.ptr,
                                g_tcands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (size_t e = 0; e < kTreeGamma; ++e) {
                const size_t base = e * kDFlash2SelectorTopK;
                check_draft_draw(g_tcands.data() + base, g_tpa.data() + base, h_ua[e], g_ta[e]);
                check_draft_draw(g_tcands.data() + base, g_tpb.data() + base, h_ub[e], g_tb[e]);
            }
            std::vector<float> c_tpa(kTreeGamma * kDFlash2SelectorTopK);
            std::vector<float> c_tpb(kTreeGamma * kDFlash2SelectorTopK);
            dflash2_candidate_selector_tree2_cpu(
                cpu_hp_t, g_tcands, cpu_unary_t,
                cpu_w.selector_pred_codebook, cpu_w.selector_succ_codebook,
                kAnchor, kTreeGamma, /*greedy=*/false, h_temp,
                std::span<const double>(h_ua, kTreeGamma),
                std::span<const double>(h_ub, kTreeGamma),
                c_ta, c_tb, c_tpa, c_tpb,
                kDFlash2VocabSize, kDFlash2SelectorRank, kDFlash2SelectorTopK, h_topp, nullptr);
            require(g_ta == c_ta && g_tb == c_tb,
                    "GPU vs CPU 2-branch stochastic tree selector tokens mismatch");
            require(g_ta[0] != g_tb[0],
                    "GPU 2-branch stochastic tree must emit distinct slot-0 tokens");
            for (size_t i = 0; i < g_tpa.size(); ++i) {
                require(std::fabs(g_tpa[i] - c_tpa[i]) < 1e-4f &&
                            std::fabs(g_tpb[i] - c_tpb[i]) < 1e-4f,
                        "GPU vs CPU 2-branch stochastic tree selector probs mismatch");
            }

            // CUDA Graph capture & replay of W8A16 2-branch tree draft_block (blk=4)
            tp.greedy = true;
            tp.use_bf16_lm_head = false;
            tp.temperatures = nullptr;
            tp.top_ps = nullptr;
            tp.selector_uniforms = nullptr;
            tp.selector_uniforms_b = nullptr;
            tp.out_final_hidden = nullptr;
            model.draft_block(tp, blas.handle, stream);
            stream.wait();

            cudaGraph_t tg{};
            cudaGraphExec_t tg_exec{};
            Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            model.draft_block(tp, blas.handle, stream);
            Q4_CHECK(cudaStreamEndCapture(stream, &tg));
            Q4_CHECK(cudaGraphInstantiate(&tg_exec, tg, nullptr, nullptr, 0));
            for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(tg_exec, stream));
            ev_start.record(stream);
            for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(tg_exec, stream));
            ev_stop.record(stream);
            const float tree_draft_ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);
            cudaGraphExecDestroy(tg_exec);
            cudaGraphDestroy(tg);

            // 3-way zero-lag dynamic router (blk=8: A[0..6], B[0..2], {E_lin4, E_tree, E_lin8})
            q4::Buffer<int32_t> d_r3a(7);
            q4::Buffer<int32_t> d_r3b(3);
            q4::Buffer<float> d_r3ea(1);
            q4::Buffer<float> d_r3m(3);
            DFlash2DraftParams r3p = tp;
            r3p.block_size = 8;
            r3p.out_draft_tokens = d_r3a.ptr;
            r3p.out_draft_tokens_b = d_r3b.ptr;
            r3p.out_cand_ids = nullptr;
            r3p.out_draft_probs = nullptr;
            r3p.out_draft_probs_b = nullptr;
            r3p.out_expected_accept = d_r3ea.ptr;
            r3p.out_router_metrics = d_r3m.ptr;
            model.draft_block(r3p, blas.handle, stream);
            stream.wait();

            std::array<int32_t, 7> h_r3a{};
            std::array<int32_t, 3> h_r3b{};
            float h_r3ea = 0.0f;
            std::array<float, 3> h_r3m{};
            Q4_CHECK(cudaMemcpy(h_r3a.data(), d_r3a.ptr, sizeof(h_r3a), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(h_r3b.data(), d_r3b.ptr, sizeof(h_r3b), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(&h_r3ea, d_r3ea.ptr, sizeof(float), cudaMemcpyDeviceToHost));
            Q4_CHECK(cudaMemcpy(h_r3m.data(), d_r3m.ptr, sizeof(h_r3m), cudaMemcpyDeviceToHost));
            require(h_r3a[0] != h_r3b[0], "router3 blk=8 must emit distinct slot-0 A/B tokens");
            require(h_r3m[0] >= 0.0f && h_r3m[1] >= h_r3m[0] && h_r3m[2] >= h_r3m[0] &&
                        std::fabs(h_r3m[2] - h_r3ea) < 1e-5f,
                    "router3 blk=8 GPU metrics ordering/expected_accept mismatch");

            cudaGraph_t r3g{};
            cudaGraphExec_t r3g_exec{};
            Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            model.draft_block(r3p, blas.handle, stream);
            Q4_CHECK(cudaStreamEndCapture(stream, &r3g));
            Q4_CHECK(cudaGraphInstantiate(&r3g_exec, r3g, nullptr, nullptr, 0));
            for (int i = 0; i < 5; ++i) Q4_CHECK(cudaGraphLaunch(r3g_exec, stream));
            ev_start.record(stream);
            for (int i = 0; i < kIters; ++i) Q4_CHECK(cudaGraphLaunch(r3g_exec, stream));
            ev_stop.record(stream);
            const float r3_draft_ms = ev_stop.elapsed_ms(ev_start) / static_cast<float>(kIters);
            cudaGraphExecDestroy(r3g_exec);
            cudaGraphDestroy(r3g);

            std::cout << "[PASS] Section 13 B=1 2-Branch DFlash2 Tree Selector (blk=4) & Router3 (blk=8): "
                      << "greedy+stoch 3/3 bit-exact, draft_tree_blk4=" << tree_draft_ms
                      << " ms, draft_router3_blk8=" << r3_draft_ms
                      << " ms, m={" << h_r3m[0] << "," << h_r3m[1] << "," << h_r3m[2] << "}\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
