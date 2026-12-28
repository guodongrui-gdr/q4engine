// GPU numerical consistency checks, CUDA Graph capture/replay, and SM120 latency microbenchmark
// for Muse Glimmer 1.5 30B NVFP4 DFlash2-16 assistant.
//
// CLI flags:
//   [model_dir]   Optional path (default: $Q4_MUSE_DFLASH2_MODEL_DIR)
//   --bench       Run extended benchmark iterations.

#include "engine/models/muse/dflash2.hpp"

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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace q4::engine;

constexpr double kSm120BwRoofGBps = 1645.0;

void require(bool ok, const std::string& msg) {
    if (!ok) {
        throw std::runtime_error("GPU TEST FAILED: " + msg);
    }
}

void require_near(double got, double expected, double tol, const std::string& msg) {
    if (std::fabs(got - expected) > tol) {
        throw std::runtime_error("GPU TEST FAILED: " + msg +
                                 " (got=" + std::to_string(got) +
                                 ", expected=" + std::to_string(expected) + ")");
    }
}

double bf16_cosine(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    require(a.size() == b.size() && !a.empty(), "bf16_cosine shape mismatch");
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        const double va = muse_df_bf16_bits_to_f32(a[i]);
        const double vb = muse_df_bf16_bits_to_f32(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 0.0) ? (dot / denom) : 1.0;
}

float bf16_max_abs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    require(a.size() == b.size(), "bf16_max_abs shape mismatch");
    float mx = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        const float d = std::fabs(muse_df_bf16_bits_to_f32(a[i]) - muse_df_bf16_bits_to_f32(b[i]));
        mx = std::max(mx, d);
    }
    return mx;
}

void bf16_check_finite(const std::vector<uint16_t>& v, const std::string& label) {
    for (size_t i = 0u; i < v.size(); ++i) {
        require(std::isfinite(muse_df_bf16_bits_to_f32(v[i])),
                label + " non-finite at index " + std::to_string(i));
    }
}

std::vector<uint16_t> make_det_bf16(size_t count, float amp, float freq, float phase) {
    std::vector<uint16_t> buf(count);
    for (size_t i = 0u; i < count; ++i) {
        const float v = std::sin(static_cast<float>(i) * freq + phase) * amp;
        buf[i] = muse_df_f32_to_bf16_bits(v);
    }
    return buf;
}

struct KvSlotHost {
    std::vector<uint16_t> k;
    std::vector<uint16_t> v;
};

KvSlotHost download_kv_slot(const MuseDFlash2Model& model, int slot, cudaStream_t stream) {
    KvSlotHost h{};
    h.k.resize(kMuseDFlash2KvHalfSlotElems);
    h.v.resize(kMuseDFlash2KvHalfSlotElems);
    const size_t off = static_cast<size_t>(slot) * kMuseDFlash2KvHalfSlotElems;
    Q4_CHECK(cudaMemcpyAsync(h.k.data(), model.k_cache() + off,
                             kMuseDFlash2KvHalfSlotElems * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaMemcpyAsync(h.v.data(), model.v_cache() + off,
                             kMuseDFlash2KvHalfSlotElems * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaStreamSynchronize(stream));
    return h;
}

double kv_ring_pos_max_abs(const KvSlotHost& a,
                           const KvSlotHost& b,
                           int ring_start,
                           int count) {
    double mx = 0.0;
    for (size_t l = 0u; l < kMuseDFlash2Layers; ++l) {
        for (size_t h = 0u; h < kMuseDFlash2KvHeads; ++h) {
            for (int i = 0; i < count; ++i) {
                const size_t ring_pos = static_cast<size_t>(ring_start + i) % kMuseDFlash2SlidingWindow;
                const size_t base =
                    ((l * kMuseDFlash2KvHeads + h) * kMuseDFlash2SlidingWindow + ring_pos) *
                    kMuseDFlash2HeadDim;
                for (size_t d = 0u; d < kMuseDFlash2HeadDim; ++d) {
                    const double dk = std::fabs(
                        static_cast<double>(muse_df_bf16_bits_to_f32(a.k[base + d])) -
                        static_cast<double>(muse_df_bf16_bits_to_f32(b.k[base + d])));
                    const double dv = std::fabs(
                        static_cast<double>(muse_df_bf16_bits_to_f32(a.v[base + d])) -
                        static_cast<double>(muse_df_bf16_bits_to_f32(b.v[base + d])));
                    mx = std::max(mx, std::max(dk, dv));
                }
            }
        }
    }
    return mx;
}

size_t kv_ring_pos_diff_count(const KvSlotHost& a,
                              const KvSlotHost& b,
                              int ring_start,
                              int count) {
    size_t diffs = 0u;
    for (size_t l = 0u; l < kMuseDFlash2Layers; ++l) {
        for (size_t h = 0u; h < kMuseDFlash2KvHeads; ++h) {
            for (int i = 0; i < count; ++i) {
                const size_t ring_pos = static_cast<size_t>(ring_start + i) % kMuseDFlash2SlidingWindow;
                const size_t base =
                    ((l * kMuseDFlash2KvHeads + h) * kMuseDFlash2SlidingWindow + ring_pos) *
                    kMuseDFlash2HeadDim;
                for (size_t d = 0u; d < kMuseDFlash2HeadDim; ++d) {
                    if (a.k[base + d] != b.k[base + d]) {
                        ++diffs;
                    }
                    if (a.v[base + d] != b.v[base + d]) {
                        ++diffs;
                    }
                }
            }
        }
    }
    return diffs;
}

void require_kv_slot_zero(const KvSlotHost& kv, const std::string& label) {
    for (size_t i = 0u; i < kv.k.size(); ++i) {
        require(kv.k[i] == 0u, label + " k_cache non-zero at " + std::to_string(i));
    }
    for (size_t i = 0u; i < kv.v.size(); ++i) {
        require(kv.v[i] == 0u, label + " v_cache non-zero at " + std::to_string(i));
    }
}

struct SynthGpuNvfp4Weight {
    q4::Buffer<uint8_t> data;
    q4::Buffer<uint8_t> scale;
    q4::Buffer<uint8_t> scale_swizzled;
    q4::Buffer<float> scale_2_dev;
    float weight_scale_2 = 0.04f;
    size_t rows = 0;
    size_t cols = 0;

    SynthGpuNvfp4Weight(size_t r, size_t c, float s2, uint32_t seed, cudaStream_t stream)
        : data(r * (c / 2u)),
          scale(r * (c / static_cast<size_t>(kNvfp4BlockSize))),
          scale_swizzled(muse_sf_swizzled_bytes(r, c / static_cast<size_t>(kNvfp4BlockSize))),
          scale_2_dev(1u),
          weight_scale_2(s2),
          rows(r),
          cols(c) {
        // Fill fast deterministic pseudo-random bytes on host (avoid slow per-nibble RNG on 202048x6656).
        const size_t n_data = r * (c / 2u);
        const size_t n_scale = r * (c / static_cast<size_t>(kNvfp4BlockSize));
        std::vector<uint8_t> h_data(n_data);
        std::vector<uint8_t> h_scale(n_scale);
        uint32_t st = seed ^ 0x9E3779B9u;
        for (size_t i = 0u; i < n_data; ++i) {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            h_data[i] = static_cast<uint8_t>(st & 0xFFu);
        }
        // Valid positive finite E4M3FN scales in [0.5 .. 1.5] (0x30 .. 0x3C).
        for (size_t i = 0u; i < n_scale; ++i) {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            h_scale[i] = static_cast<uint8_t>(0x30u + (st % 13u));
        }
        Q4_CHECK(cudaMemcpyAsync(data.ptr, h_data.data(), data.bytes(),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(scale.ptr, h_scale.data(), scale.bytes(),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(scale_2_dev.ptr, &weight_scale_2, sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
        launch_swizzle_nvfp4_scales_128x4(
            scale.ptr, scale_swizzled.ptr, r, c / static_cast<size_t>(kNvfp4BlockSize), stream);
        Q4_CHECK(cudaStreamSynchronize(stream));
    }

    Nvfp4WeightView view() const noexcept {
        Nvfp4WeightView v{};
        v.data = data.ptr;
        v.scale = scale.ptr;
        v.scale_swizzled = scale_swizzled.ptr;
        v.weight_scale_2_dev = scale_2_dev.ptr;
        v.input_scale_dev = nullptr;
        v.weight_scale_2 = weight_scale_2;
        v.input_scale = 0.0f;
        v.rows = rows;
        v.cols = cols;
        return v;
    }

    size_t weight_bytes() const noexcept {
        return data.bytes() + scale.bytes();
    }
};

void test_capture_layer_parity(cudaStream_t stream) {
    constexpr int T = 16;
    const size_t aux_elems = static_cast<size_t>(T) * kMuseDFlash2FcInDim;
    const size_t slice_elems = static_cast<size_t>(T) * kMuseDFlash2Hidden;

    std::vector<uint16_t> h_expected(aux_elems, 0u);
    q4::Buffer<q4::BF16> d_aux(aux_elems);
    q4::Buffer<q4::BF16> d_slice(slice_elems);
    Q4_CHECK(cudaMemsetAsync(d_aux.ptr, 0, d_aux.bytes(), stream));

    for (int slot = 0; slot < 5; ++slot) {
        auto h_slice = make_det_bf16(slice_elems, 0.5f, 0.0017f, static_cast<float>(slot) * 1.1f);
        for (int t = 0; t < T; ++t) {
            std::copy_n(h_slice.data() + static_cast<size_t>(t) * kMuseDFlash2Hidden,
                        kMuseDFlash2Hidden,
                        h_expected.data() + static_cast<size_t>(t) * kMuseDFlash2FcInDim +
                            static_cast<size_t>(slot) * kMuseDFlash2Hidden);
        }
        Q4_CHECK(cudaMemcpyAsync(d_slice.ptr, h_slice.data(), d_slice.bytes(),
                                 cudaMemcpyHostToDevice, stream));
        launch_muse_dflash2_capture_layer(d_slice.ptr, d_aux.ptr, T, slot, stream);
    }

    std::vector<uint16_t> h_got(aux_elems, 0u);
    Q4_CHECK(cudaMemcpyAsync(h_got.data(), d_aux.ptr, d_aux.bytes(),
                             cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(h_got.data(), h_expected.data(), aux_elems * sizeof(uint16_t)) == 0,
            "launch_muse_dflash2_capture_layer must be 100% bit-exact");
    std::cout << "[PASS] Test 2: capture_layer_parity (5 slots x [16, 6656] bit-exact)\n";
}

void test_context_kv_commit_and_precommit_parity(MuseDFlash2Model& model,
                                                 cublasHandle_t blas,
                                                 cudaStream_t stream) {
    // Test both P = 37 and P = 2060 (ring wrap-around across 2048).
    for (const int P : {37, 2060}) {
        const int P_pad = ((P + 15) / 16) * 16;
        const auto h_aux = make_det_bf16(static_cast<size_t>(P) * kMuseDFlash2FcInDim,
                                         0.25f, 0.0007f, static_cast<float>(P) * 0.1f);
        q4::Buffer<q4::BF16> d_aux(static_cast<size_t>(P_pad) * kMuseDFlash2FcInDim);
        Q4_CHECK(cudaMemsetAsync(d_aux.ptr, 0, d_aux.bytes(), stream));
        Q4_CHECK(cudaMemcpyAsync(d_aux.ptr, h_aux.data(), h_aux.size() * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice, stream));

        for (int s = 0; s < 6; ++s) {
            model.reset_kv_slot(s, stream);
        }

        // Verify reset_kv_slot zeros the full 40 MiB slot.
        if (P == 37) {
            const auto z = download_kv_slot(model, 0, stream);
            require_kv_slot_zero(z, "reset_kv_slot(0)");
        }

        // Slot 0: host-parameterized eager commit_context_kv (auto-slices last 2048 if P > 2048).
        model.commit_context_kv(d_aux.ptr, P, /*kv_slot=*/0, /*start_pos=*/0, blas, stream);

        // Slot 1: chunked commit_context_kv_device (max_tokens = 16).
        // Slot 2: chunked commit_context_kv_batch_device (B = 1, max_steps = 16).
        // Slot 3: chunked precompute_context_kv + scatter_precomputed_kv_device (B = 1, max_steps = 16).
        q4::Buffer<int32_t> d_ntok(1);
        q4::Buffer<int32_t> d_slot1(1);
        q4::Buffer<int32_t> d_slot2(1);
        q4::Buffer<int32_t> d_slot3(1);
        q4::Buffer<int32_t> d_start(1);
        const int32_t s1 = 1, s2 = 2, s3 = 3;
        Q4_CHECK(cudaMemcpyAsync(d_slot1.ptr, &s1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_slot2.ptr, &s2, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_slot3.ptr, &s3, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        for (int pos = 0; pos < P; pos += 16) {
            const int32_t chunk = std::min(16, P - pos);
            const int32_t sp = pos;
            Q4_CHECK(cudaMemcpyAsync(d_ntok.ptr, &chunk, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(d_start.ptr, &sp, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            const q4::BF16* ptr = d_aux.ptr + static_cast<size_t>(pos) * kMuseDFlash2FcInDim;

            model.commit_context_kv_device(ptr, 16, d_ntok.ptr, d_slot1.ptr, d_start.ptr, blas, stream);
            model.commit_context_kv_batch_device(ptr, 1, 16, d_ntok.ptr, d_slot2.ptr, d_start.ptr, blas, stream);
            model.precompute_context_kv(ptr, 1, 16, d_start.ptr, blas, stream);
            model.scatter_precomputed_kv_device(1, 16, d_ntok.ptr, d_slot3.ptr, d_start.ptr, stream);
        }

        const auto kv0 = download_kv_slot(model, 0, stream);
        const auto kv1 = download_kv_slot(model, 1, stream);
        const auto kv2 = download_kv_slot(model, 2, stream);
        const auto kv3 = download_kv_slot(model, 3, stream);

        const int valid_start = std::max(0, P - static_cast<int>(kMuseDFlash2SlidingWindow));
        const int valid_count = P - valid_start;

        const double err_0_1 = kv_ring_pos_max_abs(kv0, kv1, valid_start, valid_count);
        const double err_1_2 = kv_ring_pos_max_abs(kv1, kv2, valid_start, valid_count);
        const double err_2_3 = kv_ring_pos_max_abs(kv2, kv3, valid_start, valid_count);
        const size_t diff_2_3 = kv_ring_pos_diff_count(kv2, kv3, valid_start, valid_count);

        // M=2048 vs M=16 TC reduction order can differ by 1-2 BF16 ULPs (e.g. 0.0625 at |v|~8..16).
        require(err_0_1 <= 0.125,
                "P=" + std::to_string(P) + " commit_context_kv vs device max_abs=" +
                    std::to_string(err_0_1));
        require(err_1_2 < 1.0e-3,
                "P=" + std::to_string(P) + " device vs batch_device max_abs=" +
                    std::to_string(err_1_2));
        require(err_2_3 < 1.0e-3,
                "P=" + std::to_string(P) + " batch_device vs precompute+scatter max_abs=" +
                    std::to_string(err_2_3));

        // Verify copy_kv_slot is 100% bit-exact.
        if (P == 37) {
            model.copy_kv_slot(3, 4, stream);
            const auto kv4 = download_kv_slot(model, 4, stream);
            require(kv_ring_pos_diff_count(kv3, kv4, 0, static_cast<int>(kMuseDFlash2SlidingWindow)) == 0u,
                    "copy_kv_slot must be 100% bit-exact");
        }

        std::cout << "[PASS] Test 3a: context_kv P=" << P
                  << " (err_0_1=" << err_0_1
                  << " err_1_2=" << err_1_2
                  << " err_2_3=" << err_2_3
                  << " diff_2_3=" << diff_2_3 << ")\n";
    }

    // Batched B=4 partial num_tokens + skipped kv_slot=-1 + ring wrap-around.
    {
        constexpr int B = 4;
        constexpr int MS = 8;
        const auto h_step = make_det_bf16(static_cast<size_t>(MS * B) * kMuseDFlash2FcInDim,
                                          0.2f, 0.0011f, 0.3f);
        q4::Buffer<q4::BF16> d_step(h_step.size());
        Q4_CHECK(cudaMemcpyAsync(d_step.ptr, h_step.data(), d_step.bytes(),
                                 cudaMemcpyHostToDevice, stream));

        const int32_t h_ntok[B] = {5, 0, 8, 3};
        const int32_t h_slot_a[B] = {0, 1, -1, 2};
        const int32_t h_slot_b[B] = {3, 4, -1, 5};
        const int32_t h_start[B] = {10, 20, 30, 2046}; // lane 3 wraps 2046, 2047, 0
        q4::Buffer<int32_t> d_ntok(B), d_slot_a(B), d_slot_b(B), d_start(B);
        Q4_CHECK(cudaMemcpyAsync(d_ntok.ptr, h_ntok, sizeof(h_ntok), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_slot_a.ptr, h_slot_a, sizeof(h_slot_a), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_slot_b.ptr, h_slot_b, sizeof(h_slot_b), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_start.ptr, h_start, sizeof(h_start), cudaMemcpyHostToDevice, stream));

        for (int s = 0; s < 6; ++s) {
            model.reset_kv_slot(s, stream);
        }
        model.commit_context_kv_batch_device(d_step.ptr, B, MS, d_ntok.ptr, d_slot_a.ptr, d_start.ptr,
                                             blas, stream);
        model.precompute_context_kv(d_step.ptr, B, MS, d_start.ptr, blas, stream);
        model.scatter_precomputed_kv_device(B, MS, d_ntok.ptr, d_slot_b.ptr, d_start.ptr, stream);

        const auto a0 = download_kv_slot(model, 0, stream);
        const auto a1 = download_kv_slot(model, 1, stream);
        const auto b0 = download_kv_slot(model, 3, stream);
        const auto b1 = download_kv_slot(model, 4, stream);
        const auto a2 = download_kv_slot(model, 2, stream);
        const auto b2 = download_kv_slot(model, 5, stream);
        require_kv_slot_zero(a1, "batched commit_context_kv_batch_device num_tokens=0 slot 1");
        require_kv_slot_zero(b1, "batched precompute+scatter num_tokens=0 slot 4");
        require(kv_ring_pos_max_abs(a0, b0, 10, 5) < 1.0e-3, "batched lane 0 parity");
        require(kv_ring_pos_max_abs(a2, b2, 2046, 3) < 1.0e-3, "batched lane 3 wrap parity");
        std::cout << "[PASS] Test 3b: batched B=4 partial/skip/wrap parity\n";
    }

    // Ragged flat seq-major commit vs precompute + scatter.
    {
        constexpr int B = 4;
        const int32_t h_cu[B + 1] = {0, 3, 10, 11, 16}; // lengths: 3, 7, 1, 5 (total=16)
        constexpr int kTotal = 16;
        const int32_t h_seq_ids[kTotal] = {0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3};
        const int32_t h_ntok[B] = {2, 5, 1, 4};
        const int32_t h_slot_a[B] = {0, 1, 2, 3};
        const int32_t h_slot_b[B] = {4, 5, 6, 7};
        const int32_t h_start[B] = {5, 100, 2047, 2046};

        const auto h_rag = make_det_bf16(static_cast<size_t>(kTotal) * kMuseDFlash2FcInDim,
                                         0.2f, 0.0013f, 0.7f);
        q4::Buffer<q4::BF16> d_rag(h_rag.size());
        q4::Buffer<int32_t> d_cu(B + 1), d_seq(kTotal), d_ntok(B), d_sa(B), d_sb(B), d_sp(B);
        Q4_CHECK(cudaMemcpyAsync(d_rag.ptr, h_rag.data(), d_rag.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_cu.ptr, h_cu, sizeof(h_cu), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_seq.ptr, h_seq_ids, sizeof(h_seq_ids), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_ntok.ptr, h_ntok, sizeof(h_ntok), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_sa.ptr, h_slot_a, sizeof(h_slot_a), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_sb.ptr, h_slot_b, sizeof(h_slot_b), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_sp.ptr, h_start, sizeof(h_start), cudaMemcpyHostToDevice, stream));

        for (int s = 0; s < 8; ++s) {
            model.reset_kv_slot(s, stream);
        }
        model.commit_context_kv_ragged_device(
            d_rag.ptr, kTotal, B, d_cu.ptr, d_seq.ptr, d_ntok.ptr, d_sa.ptr, d_sp.ptr, blas, stream);
        model.precompute_context_kv_ragged(
            d_rag.ptr, kTotal, B, d_cu.ptr, d_seq.ptr, d_sp.ptr, blas, stream);
        model.scatter_precomputed_kv_ragged_device(
            kTotal, B, d_cu.ptr, d_seq.ptr, d_ntok.ptr, d_sb.ptr, d_sp.ptr, stream);

        for (int b = 0; b < B; ++b) {
            const auto qa = download_kv_slot(model, h_slot_a[b], stream);
            const auto qb = download_kv_slot(model, h_slot_b[b], stream);
            const double err = kv_ring_pos_max_abs(qa, qb, h_start[b], h_ntok[b]);
            require(err < 1.0e-3, "ragged lane " + std::to_string(b) + " err=" + std::to_string(err));
        }
        std::cout << "[PASS] Test 3c: ragged commit vs precompute+scatter parity (4 lanes)\n";
    }
}

void test_draft_block_parity(MuseDFlash2Model& model,
                             const SynthGpuNvfp4Weight& embed_w,
                             const SynthGpuNvfp4Weight& lm_head_w,
                             cublasHandle_t blas,
                             cudaStream_t stream) {
    constexpr int P = 37;
    constexpr int BS = 16;
    constexpr int G = BS - 1;
    constexpr int K = static_cast<int>(kMuseDFlash2SelectorTopK);
    constexpr int kMaxB = 8;

    // Seed slot 0 with deterministic context and mirror to slots 1..7.
    const auto h_aux = make_det_bf16(static_cast<size_t>(P) * kMuseDFlash2FcInDim,
                                     0.22f, 0.0009f, 0.4f);
    q4::Buffer<q4::BF16> d_aux(h_aux.size());
    Q4_CHECK(cudaMemcpyAsync(d_aux.ptr, h_aux.data(), d_aux.bytes(), cudaMemcpyHostToDevice, stream));
    model.reset_kv_slot(0, stream);
    model.commit_context_kv(d_aux.ptr, P, 0, 0, blas, stream);
    for (int s = 1; s < kMaxB; ++s) {
        model.copy_kv_slot(0, s, stream);
    }

    q4::Buffer<int32_t> d_anchor(kMaxB), d_slots(kMaxB), d_prefix(kMaxB);
    q4::Buffer<float> d_temp(kMaxB), d_topp(kMaxB), d_exp_acc(kMaxB);
    q4::Buffer<double> d_unif(kMaxB * G);
    q4::Buffer<int32_t> d_draft(kMaxB * G), d_cands(kMaxB * G * K);
    q4::Buffer<float> d_probs(kMaxB * G * K);
    q4::Buffer<q4::BF16> d_hidden(kMaxB * BS * kMuseDFlash2Hidden);

    std::vector<int32_t> h_anchor(kMaxB, 791);
    std::vector<int32_t> h_slots(kMaxB);
    std::vector<int32_t> h_prefix(kMaxB, P);
    std::vector<float> h_temp(kMaxB, 1.0f);
    std::vector<float> h_topp(kMaxB, 0.95f);
    std::vector<double> h_unif(kMaxB * G);
    for (int b = 0; b < kMaxB; ++b) {
        h_slots[b] = b;
        for (int e = 0; e < G; ++e) {
            h_unif[static_cast<size_t>(b * G + e)] =
                std::fmod(0.17 + 0.13 * static_cast<double>(e) + 0.05 * static_cast<double>(b), 0.99);
        }
    }
    Q4_CHECK(cudaMemcpyAsync(d_anchor.ptr, h_anchor.data(), d_anchor.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_slots.ptr, h_slots.data(), d_slots.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_prefix.ptr, h_prefix.data(), d_prefix.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_temp.ptr, h_temp.data(), d_temp.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_topp.ptr, h_topp.data(), d_topp.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_unif.ptr, h_unif.data(), d_unif.bytes(), cudaMemcpyHostToDevice, stream));

    auto run_draft = [&](int bsz, bool greedy, bool is_causal,
                         cudaStream_t aux_s = nullptr, cublasHandle_t aux_b = nullptr,
                         cudaEvent_t ev_fork = nullptr, cudaEvent_t ev_join = nullptr) {
        MuseDFlash2DraftParams p{};
        p.target_embed_tokens = embed_w.view();
        p.target_lm_head = lm_head_w.view();
        p.embed_scale = 1.0f;
        p.lm_head_epilogue.output_multiplier = kMuseOutputMultiplier;
        p.lm_head_epilogue.logit_softcap = kMuseFinalLogitSoftcap;
        p.anchor_token_ids = d_anchor.ptr;
        p.kv_slots = d_slots.ptr;
        p.prefix_lens = d_prefix.ptr;
        p.batch_size = bsz;
        p.block_size = BS;
        p.is_causal = is_causal;
        p.greedy = greedy;
        p.temperatures = greedy ? nullptr : d_temp.ptr;
        p.top_ps = greedy ? nullptr : d_topp.ptr;
        p.selector_uniforms = greedy ? nullptr : d_unif.ptr;
        p.out_draft_tokens = d_draft.ptr;
        p.out_cand_ids = d_cands.ptr;
        p.out_draft_probs = d_probs.ptr;
        p.out_expected_accept = d_exp_acc.ptr;
        p.out_final_hidden = d_hidden.ptr;
        p.aux_stream = aux_s;
        p.aux_blas = aux_b;
        p.fork_event = ev_fork;
        p.join_event = ev_join;
        model.draft_block(p, blas, stream);
        Q4_CHECK(cudaStreamSynchronize(stream));
    };

    // Baseline B=1 greedy, is_causal=false.
    run_draft(1, true, false);
    std::vector<int32_t> b1_draft(G);
    std::vector<uint16_t> b1_hidden(static_cast<size_t>(BS) * kMuseDFlash2Hidden);
    Q4_CHECK(cudaMemcpy(b1_draft.data(), d_draft.ptr, G * sizeof(int32_t), cudaMemcpyDeviceToHost));
    Q4_CHECK(cudaMemcpy(b1_hidden.data(), d_hidden.ptr, b1_hidden.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));
    bf16_check_finite(b1_hidden, "B=1 greedy final_hidden");
    for (int e = 0; e < G; ++e) {
        require(b1_draft[e] >= 0 && static_cast<size_t>(b1_draft[e]) < kMuseDFlash2Vocab,
                "B=1 draft token out of vocab range");
    }

    // Batched B=2, 4, 8 greedy lane-for-lane numerical match against B=1.
    for (const int bsz : {2, 4, 8}) {
        run_draft(bsz, true, false);
        std::vector<int32_t> bx_draft(static_cast<size_t>(bsz * G));
        std::vector<uint16_t> bx_hidden(static_cast<size_t>(bsz * BS) * kMuseDFlash2Hidden);
        Q4_CHECK(cudaMemcpy(bx_draft.data(), d_draft.ptr, bx_draft.size() * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
        Q4_CHECK(cudaMemcpy(bx_hidden.data(), d_hidden.ptr, bx_hidden.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost));
        bf16_check_finite(bx_hidden, "B=" + std::to_string(bsz) + " final_hidden");

        const bool same_prec = (model.uses_mlp_w4a4(bsz) == model.uses_mlp_w4a4(1));
        const size_t lane_elems = static_cast<size_t>(BS) * kMuseDFlash2Hidden;
        std::vector<uint16_t> lane0_h(bx_hidden.begin(),
                                      bx_hidden.begin() + static_cast<std::ptrdiff_t>(lane_elems));
        for (int b = 0; b < bsz; ++b) {
            const size_t h_off = static_cast<size_t>(b) * lane_elems;
            std::vector<uint16_t> lane_h(bx_hidden.begin() + static_cast<std::ptrdiff_t>(h_off),
                                         bx_hidden.begin() + static_cast<std::ptrdiff_t>(h_off + lane_elems));
            if (b > 0) {
                require(lane_h == lane0_h,
                        "B=" + std::to_string(bsz) + " lane " + std::to_string(b) +
                            " hidden disagreement vs lane 0");
                for (int e = 0; e < G; ++e) {
                    require(bx_draft[static_cast<size_t>(b * G + e)] == bx_draft[static_cast<size_t>(e)],
                            "B=" + std::to_string(bsz) + " lane " + std::to_string(b) +
                                " draft disagreement vs lane 0 at e=" + std::to_string(e));
                }
            }
            const double cos_sim = bf16_cosine(b1_hidden, lane_h);
            if (same_prec) {
                require(cos_sim > 0.9995,
                        "B=" + std::to_string(bsz) + " lane " + std::to_string(b) +
                            " cosine=" + std::to_string(cos_sim));
                size_t exact_e = 0u;
                for (int e = 0; e < G; ++e) {
                    if (bx_draft[static_cast<size_t>(b * G + e)] == b1_draft[static_cast<size_t>(e)]) {
                        ++exact_e;
                    }
                }
                require(exact_e >= static_cast<size_t>(G - 1),
                        "B=" + std::to_string(bsz) + " lane " + std::to_string(b) +
                            " draft token agreement too low: " + std::to_string(exact_e) + "/" +
                            std::to_string(G));
            } else {
                // Cross-precision (B>=2 draft_mlp_dyn_tok W4A4 vs B=1 W4A16 on synthetic OOD weights;
                // real-weight cosine >=0.990 and >=14/15 exact draft tokens is enforced in Test 7).
                require(cos_sim > 0.90,
                        "B=" + std::to_string(bsz) + " lane " + std::to_string(b) +
                            " W4A4-vs-W4A16 cosine=" + std::to_string(cos_sim));
            }
        }
        std::cout << "[PASS] Test 4a: draft_block B=" << bsz
                  << " greedy lane-for-lane parity"
                  << (same_prec ? " vs B=1" : " (W4A4 dyn_tok)") << "\n";
    }

    // Verify is_causal=true runs cleanly and differs from is_causal=false.
    run_draft(1, true, true);
    std::vector<uint16_t> b1_causal_hidden(static_cast<size_t>(BS) * kMuseDFlash2Hidden);
    Q4_CHECK(cudaMemcpy(b1_causal_hidden.data(), d_hidden.ptr,
                        b1_causal_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    bf16_check_finite(b1_causal_hidden, "B=1 causal final_hidden");
    require(bf16_max_abs(b1_hidden, b1_causal_hidden) > 1.0e-3f,
            "is_causal=false and is_causal=true must produce distinct final_hidden");
    std::cout << "[PASS] Test 4b: draft_block is_causal=true distinct from bidirectional\n";

    // Stochastic mode (B=4, temp=1.0, top_p=0.95).
    run_draft(4, false, false);
    std::vector<int32_t> st_draft(static_cast<size_t>(4 * G));
    std::vector<int32_t> st_cands(static_cast<size_t>(4 * G * K));
    std::vector<float> st_probs(static_cast<size_t>(4 * G * K));
    std::vector<float> st_ea(4u);
    Q4_CHECK(cudaMemcpy(st_draft.data(), d_draft.ptr, st_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    Q4_CHECK(cudaMemcpy(st_cands.data(), d_cands.ptr, st_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    Q4_CHECK(cudaMemcpy(st_probs.data(), d_probs.ptr, st_probs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    Q4_CHECK(cudaMemcpy(st_ea.data(), d_exp_acc.ptr, st_ea.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int b = 0; b < 4; ++b) {
        require(std::isfinite(st_ea[static_cast<size_t>(b)]) &&
                    st_ea[static_cast<size_t>(b)] >= 0.0f &&
                    st_ea[static_cast<size_t>(b)] <= static_cast<float>(G),
                "expected_accept out of [0, 15]");
        for (int e = 0; e < G; ++e) {
            const int32_t tok = st_draft[static_cast<size_t>(b * G + e)];
            bool found = false;
            float sum_p = 0.0f;
            for (int c = 0; c < K; ++c) {
                const size_t idx = static_cast<size_t>((b * G + e) * K + c);
                const int32_t cid = st_cands[idx];
                require(cid >= 0 && static_cast<size_t>(cid) < kMuseDFlash2Vocab, "cand_id OOB");
                if (cid == tok) {
                    found = true;
                }
                const float pr = st_probs[idx];
                require(std::isfinite(pr) && pr >= 0.0f, "draft_prob invalid");
                sum_p += pr;
            }
            require(found, "stochastic draft token must appear in cand_ids");
            require_near(sum_p, 1.0, 1.0e-3, "stochastic draft_probs sum ~ 1.0");
        }
    }
    std::cout << "[PASS] Test 4c: draft_block stochastic B=4 (ea[0]=" << st_ea[0] << ")\n";

    // Dual-stream overlap consistency vs single-stream at B=4.
    run_draft(4, true, false);
    std::vector<int32_t> b4_single_draft(static_cast<size_t>(4 * G));
    std::vector<uint16_t> b4_single_hidden(static_cast<size_t>(4 * BS) * kMuseDFlash2Hidden);
    Q4_CHECK(cudaMemcpy(b4_single_draft.data(), d_draft.ptr, b4_single_draft.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));
    Q4_CHECK(cudaMemcpy(b4_single_hidden.data(), d_hidden.ptr, b4_single_hidden.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));

    q4::Stream aux_stream;
    q4::Blas aux_blas;
    aux_blas.bind(aux_stream);
    q4::Event fork_ev, join_ev;
    run_draft(4, true, false, aux_stream, aux_blas.handle, fork_ev.handle, join_ev.handle);
    std::vector<int32_t> ds_draft(static_cast<size_t>(4 * G));
    std::vector<uint16_t> ds_hidden(static_cast<size_t>(4 * BS) * kMuseDFlash2Hidden);
    Q4_CHECK(cudaMemcpy(ds_draft.data(), d_draft.ptr, ds_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    Q4_CHECK(cudaMemcpy(ds_hidden.data(), d_hidden.ptr, ds_hidden.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    require(ds_draft == b4_single_draft, "dual-stream B=4 draft tokens mismatch vs single-stream");
    const double ds_cos = bf16_cosine(b4_single_hidden, ds_hidden);
    require(ds_cos > 0.99999, "dual-stream cosine=" + std::to_string(ds_cos));
    std::cout << "[PASS] Test 4d: draft_block dual-stream overlap parity (cos=" << ds_cos << ")\n";
}

void test_cuda_graph_capture_and_replay(MuseDFlash2Model& model,
                                        const SynthGpuNvfp4Weight& embed_w,
                                        const SynthGpuNvfp4Weight& lm_head_w,
                                        cublasHandle_t blas,
                                        cudaStream_t stream) {
    constexpr int BS = 16;
    constexpr int G = BS - 1;
    constexpr int P_init = 20;
    constexpr int P_new = 36;

    for (const int B : {1, 4}) {
        // Prepare base KV cache in slot 0 and mirror to slots 0..B-1 (graph) and 4..4+B-1 (eager).
        const auto h_aux_init = make_det_bf16(static_cast<size_t>(P_init) * kMuseDFlash2FcInDim,
                                              0.2f, 0.0008f, 0.2f);
        const auto h_aux_step = make_det_bf16(static_cast<size_t>(BS * B) * kMuseDFlash2FcInDim,
                                              0.2f, 0.0012f, 0.9f);
        q4::Buffer<q4::BF16> d_aux_init(h_aux_init.size());
        q4::Buffer<q4::BF16> d_aux_step(h_aux_step.size());
        Q4_CHECK(cudaMemcpyAsync(d_aux_init.ptr, h_aux_init.data(), d_aux_init.bytes(),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_aux_step.ptr, h_aux_step.data(), d_aux_step.bytes(),
                                 cudaMemcpyHostToDevice, stream));

        model.reset_kv_slot(0, stream);
        model.commit_context_kv(d_aux_init.ptr, P_init, 0, 0, blas, stream);
        for (int s = 1; s < 8; ++s) {
            model.copy_kv_slot(0, s, stream);
        }

        q4::Buffer<int32_t> d_anchor(B), d_slots(B), d_prefix(B), d_draft_prefix(B), d_ntok(B);
        q4::Buffer<int32_t> d_draft(B * G);
        q4::Buffer<q4::BF16> d_hidden(B * BS * kMuseDFlash2Hidden);

        std::vector<int32_t> h_slots(static_cast<size_t>(B));
        std::vector<int32_t> h_ntok(static_cast<size_t>(B), BS);
        std::vector<int32_t> h_anchor_1(static_cast<size_t>(B), 123);
        std::vector<int32_t> h_prefix_1(static_cast<size_t>(B), P_init);
        std::vector<int32_t> h_dprefix_1(static_cast<size_t>(B), P_init + BS);
        for (int b = 0; b < B; ++b) {
            h_slots[static_cast<size_t>(b)] = b;
        }
        Q4_CHECK(cudaMemcpyAsync(d_slots.ptr, h_slots.data(), d_slots.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_ntok.ptr, h_ntok.data(), d_ntok.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_anchor.ptr, h_anchor_1.data(), d_anchor.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_prefix.ptr, h_prefix_1.data(), d_prefix.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_draft_prefix.ptr, h_dprefix_1.data(), d_draft_prefix.bytes(),
                                 cudaMemcpyHostToDevice, stream));

        MuseDFlash2DraftParams p{};
        p.target_embed_tokens = embed_w.view();
        p.target_lm_head = lm_head_w.view();
        p.embed_scale = 1.0f;
        p.lm_head_epilogue.output_multiplier = kMuseOutputMultiplier;
        p.lm_head_epilogue.logit_softcap = kMuseFinalLogitSoftcap;
        p.anchor_token_ids = d_anchor.ptr;
        p.kv_slots = d_slots.ptr;
        p.prefix_lens = d_draft_prefix.ptr;
        p.batch_size = B;
        p.block_size = BS;
        p.is_causal = false;
        p.greedy = true;
        p.out_draft_tokens = d_draft.ptr;
        p.out_final_hidden = d_hidden.ptr;

        // Warmup eagerly once before CUDA Graph capture.
        model.precompute_context_kv(d_aux_step.ptr, B, BS, d_prefix.ptr, blas, stream);
        model.scatter_precomputed_kv_device(B, BS, d_ntok.ptr, d_slots.ptr, d_prefix.ptr, stream);
        model.draft_block(p, blas, stream);
        Q4_CHECK(cudaStreamSynchronize(stream));

        // Capture full step: precompute + scatter + draft_block.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        model.precompute_context_kv(d_aux_step.ptr, B, BS, d_prefix.ptr, blas, stream);
        model.scatter_precomputed_kv_device(B, BS, d_ntok.ptr, d_slots.ptr, d_prefix.ptr, stream);
        model.draft_block(p, blas, stream);
        Q4_CHECK(cudaStreamEndCapture(stream, &graph));
        Q4_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Update device inputs to NEW anchors & prefix_lens and restore identical base KV state.
        std::vector<int32_t> h_anchor_2(static_cast<size_t>(B));
        std::vector<int32_t> h_prefix_2(static_cast<size_t>(B), P_new);
        std::vector<int32_t> h_dprefix_2(static_cast<size_t>(B), P_new + BS);
        for (int b = 0; b < B; ++b) {
            h_anchor_2[static_cast<size_t>(b)] = 4096 + b * 17;
        }
        for (int b = 0; b < B; ++b) {
            model.copy_kv_slot(4 + b, b, stream);
        }
        Q4_CHECK(cudaMemcpyAsync(d_anchor.ptr, h_anchor_2.data(), d_anchor.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_prefix.ptr, h_prefix_2.data(), d_prefix.bytes(), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(d_draft_prefix.ptr, h_dprefix_2.data(), d_draft_prefix.bytes(),
                                 cudaMemcpyHostToDevice, stream));

        // Graph replay.
        Q4_CHECK(cudaGraphLaunch(exec, stream));
        std::vector<int32_t> gr_draft(static_cast<size_t>(B * G));
        std::vector<uint16_t> gr_hidden(static_cast<size_t>(B * BS) * kMuseDFlash2Hidden);
        Q4_CHECK(cudaMemcpyAsync(gr_draft.data(), d_draft.ptr, gr_draft.size() * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(gr_hidden.data(), d_hidden.ptr, gr_hidden.size() * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));

        // Eager reference starting from identical base KV state.
        for (int b = 0; b < B; ++b) {
            model.copy_kv_slot(4 + b, b, stream);
        }
        model.precompute_context_kv(d_aux_step.ptr, B, BS, d_prefix.ptr, blas, stream);
        model.scatter_precomputed_kv_device(B, BS, d_ntok.ptr, d_slots.ptr, d_prefix.ptr, stream);
        model.draft_block(p, blas, stream);
        std::vector<int32_t> eg_draft(static_cast<size_t>(B * G));
        std::vector<uint16_t> eg_hidden(static_cast<size_t>(B * BS) * kMuseDFlash2Hidden);
        Q4_CHECK(cudaMemcpyAsync(eg_draft.data(), d_draft.ptr, eg_draft.size() * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(eg_hidden.data(), d_hidden.ptr, eg_hidden.size() * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));

        Q4_CHECK(cudaGraphExecDestroy(exec));
        Q4_CHECK(cudaGraphDestroy(graph));

        require(gr_draft == eg_draft,
                "CUDA Graph B=" + std::to_string(B) + " draft_tokens mismatch vs eager");
        const double cos_sim = bf16_cosine(gr_hidden, eg_hidden);
        const float max_abs = bf16_max_abs(gr_hidden, eg_hidden);
        require(cos_sim > 0.99999 && max_abs < 1.0e-2f,
                "CUDA Graph B=" + std::to_string(B) + " hidden mismatch cos=" +
                    std::to_string(cos_sim) + " max_abs=" + std::to_string(max_abs));
        std::cout << "[PASS] Test 5: cuda_graph_capture_and_replay B=" << B
                  << " (exact draft_tokens, cos=" << cos_sim << ", max_abs=" << max_abs << ")\n";
    }
}

template <typename Fn>
double bench_graph_us(Fn&& body, cudaStream_t stream, int warmup, int iters) {
    body();
    Q4_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    Q4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    body();
    Q4_CHECK(cudaStreamEndCapture(stream, &graph));
    Q4_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < warmup; ++i) {
        Q4_CHECK(cudaGraphLaunch(exec, stream));
    }
    Q4_CHECK(cudaStreamSynchronize(stream));

    q4::Event ev_s, ev_e;
    ev_s.record(stream);
    for (int i = 0; i < iters; ++i) {
        Q4_CHECK(cudaGraphLaunch(exec, stream));
    }
    ev_e.record(stream);
    const double total_ms = static_cast<double>(ev_e.elapsed_ms(ev_s));

    Q4_CHECK(cudaGraphExecDestroy(exec));
    Q4_CHECK(cudaGraphDestroy(graph));
    return (total_ms * 1000.0) / static_cast<double>(iters);
}

void run_latency_microbench(MuseDFlash2Model& model,
                            const SynthGpuNvfp4Weight& embed_w,
                            const SynthGpuNvfp4Weight& lm_head_w,
                            cublasHandle_t blas,
                            cudaStream_t stream,
                            bool extended) {
    const int warmup = extended ? 10 : 3;
    const int iters = extended ? 50 : 12;
    constexpr int BS = 16;
    constexpr int G = BS - 1;
    constexpr int kMaxB = 8;

    const auto h_aux = make_det_bf16(static_cast<size_t>(BS) * kMuseDFlash2FcInDim, 0.2f, 0.001f, 0.0f);
    q4::Buffer<q4::BF16> d_aux(h_aux.size());
    Q4_CHECK(cudaMemcpyAsync(d_aux.ptr, h_aux.data(), d_aux.bytes(), cudaMemcpyHostToDevice, stream));

    q4::Buffer<int32_t> d_ntok(kMaxB), d_slots(kMaxB), d_prefix(kMaxB), d_anchor(kMaxB);
    q4::Buffer<int32_t> d_draft(kMaxB * G);
    std::vector<int32_t> h_ntok(kMaxB, BS);
    std::vector<int32_t> h_slots(kMaxB);
    std::vector<int32_t> h_prefix(kMaxB, 256);
    std::vector<int32_t> h_anchor(kMaxB, 791);
    for (int b = 0; b < kMaxB; ++b) {
        h_slots[static_cast<size_t>(b)] = b;
    }
    Q4_CHECK(cudaMemcpyAsync(d_ntok.ptr, h_ntok.data(), d_ntok.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_slots.ptr, h_slots.data(), d_slots.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_prefix.ptr, h_prefix.data(), d_prefix.bytes(), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_anchor.ptr, h_anchor.data(), d_anchor.bytes(), cudaMemcpyHostToDevice, stream));

    const double commit_us = bench_graph_us([&]() {
        model.commit_context_kv_device(d_aux.ptr, BS, d_ntok.ptr, d_slots.ptr, d_prefix.ptr, blas, stream);
    }, stream, warmup, iters);

    const double precommit_us = bench_graph_us([&]() {
        model.precompute_context_kv(d_aux.ptr, 1, BS, d_prefix.ptr, blas, stream);
        model.scatter_precomputed_kv_device(1, BS, d_ntok.ptr, d_slots.ptr, d_prefix.ptr, stream);
    }, stream, warmup, iters);

    // Count active dense weights read once per draft_block (excluding commit-only fc,
    // duplicate scale layouts, and sparse-gather codebooks).
    constexpr size_t h = kMuseDFlash2Hidden;
    constexpr size_t nvfp4_elems = h * (kMuseDFlash2QkvRows + kMuseDFlash2QRows +
                                        kMuseDFlash2GateUpRows + kMuseDFlash2Intermediate);
    constexpr size_t layer_bytes = (nvfp4_elems / 16u) * 9u +
                                   2u * h * kMuseDFlash2ConvProjRows * sizeof(uint16_t);
    const double draft_bytes_gb = static_cast<double>(
        kMuseDFlash2Layers * layer_bytes +
        h * kMuseDFlash2SelectorRank * sizeof(uint16_t) +
        lm_head_w.weight_bytes()) / 1.0e9;

    std::cout << "[BENCH] SM120 CUDA-Graph latency (roof=" << kSm120BwRoofGBps << " GB/s, "
              << "draft_w=" << std::fixed << std::setprecision(3) << draft_bytes_gb << " GB)\n";
    std::cout << "  commit_context_kv_device (M=16, B=1): "
              << std::setprecision(1) << commit_us << " us\n";
    std::cout << "  precompute+scatter       (M=16, B=1): "
              << std::setprecision(1) << precommit_us << " us\n";

    for (const int bsz : {1, 2, 4, 8}) {
        MuseDFlash2DraftParams p{};
        p.target_embed_tokens = embed_w.view();
        p.target_lm_head = lm_head_w.view();
        p.embed_scale = 1.0f;
        p.lm_head_epilogue.output_multiplier = kMuseOutputMultiplier;
        p.lm_head_epilogue.logit_softcap = kMuseFinalLogitSoftcap;
        p.anchor_token_ids = d_anchor.ptr;
        p.kv_slots = d_slots.ptr;
        p.prefix_lens = d_prefix.ptr;
        p.batch_size = bsz;
        p.block_size = BS;
        p.is_causal = false;
        p.greedy = true;
        p.out_draft_tokens = d_draft.ptr;
        const double us = bench_graph_us([&]() {
            model.draft_block(p, blas, stream);
        }, stream, warmup, iters);
        const double ms = us / 1000.0;
        const double eff_gbps = draft_bytes_gb / (ms / 1000.0);
        std::cout << "  draft_block (block=16, B=" << bsz << "): "
                  << std::setprecision(1) << us << " us ("
                  << std::setprecision(3) << ms << " ms, eff="
                  << std::setprecision(1) << eff_gbps << " GB/s, "
                  << std::setprecision(1) << (100.0 * eff_gbps / kSm120BwRoofGBps)
                  << "% of SM120 roof)\n";
    }
}

struct RealGpuNvfp4Weight {
    q4::Buffer<uint8_t> data;
    q4::Buffer<uint8_t> scale;
    q4::Buffer<uint8_t> scale_swizzled;
    q4::Buffer<float> scale_2_dev;
    float weight_scale_2 = 1.0f;
    size_t rows = 0;
    size_t cols = 0;

    RealGpuNvfp4Weight(const q4::SafetensorsHeader& hdr,
                       const MmapShardPool& pool,
                       const std::string& prefix,
                       cudaStream_t stream)
        : data(hdr.tensors.at(prefix + ".weight").bytes),
          scale(hdr.tensors.at(prefix + ".weight_scale").bytes),
          scale_swizzled(muse_sf_swizzled_bytes(
              hdr.tensors.at(prefix + ".weight").shape.at(0),
              hdr.tensors.at(prefix + ".weight").shape.at(1) * 2u /
                  static_cast<size_t>(kNvfp4BlockSize))),
          scale_2_dev(1u) {
        const auto& tv_w = hdr.tensors.at(prefix + ".weight");
        const auto& tv_s = hdr.tensors.at(prefix + ".weight_scale");
        const auto& tv_s2 = hdr.tensors.at(prefix + ".weight_scale_2");
        require(tv_w.shape.size() == 2u && tv_s.shape.size() == 2u,
                prefix + " unexpected tensor rank");
        rows = tv_w.shape[0];
        const size_t packed_cols = tv_w.shape[1];
        cols = packed_cols * 2u;
        const size_t scale_cols = cols / static_cast<size_t>(kNvfp4BlockSize);
        require(tv_s.shape[0] == rows && tv_s.shape[1] == scale_cols,
                prefix + " weight_scale shape mismatch");
        require(tv_s2.bytes == sizeof(float), prefix + " weight_scale_2 must be F32 scalar");

        const auto sp_w = pool.span_at(0u, tv_w.offset, tv_w.bytes);
        const auto sp_s = pool.span_at(0u, tv_s.offset, tv_s.bytes);
        const auto sp_s2 = pool.span_at(0u, tv_s2.offset, tv_s2.bytes);

        std::memcpy(&weight_scale_2, sp_s2.data(), sizeof(float));
        require(std::isfinite(weight_scale_2) && weight_scale_2 > 0.0f,
                prefix + " invalid weight_scale_2");

        Q4_CHECK(cudaMemcpyAsync(data.ptr, sp_w.data(), tv_w.bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(scale.ptr, sp_s.data(), tv_s.bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(scale_2_dev.ptr, &weight_scale_2, sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
        launch_swizzle_nvfp4_scales_128x4(
            scale.ptr, scale_swizzled.ptr, rows, scale_cols, stream);
        Q4_CHECK(cudaStreamSynchronize(stream));
    }

    RealGpuNvfp4Weight(const RealGpuNvfp4Weight&) = delete;
    RealGpuNvfp4Weight& operator=(const RealGpuNvfp4Weight&) = delete;

    Nvfp4WeightView view() const noexcept {
        Nvfp4WeightView v{};
        v.data = data.ptr;
        v.scale = scale.ptr;
        v.scale_swizzled = scale_swizzled.ptr;
        v.weight_scale_2_dev = scale_2_dev.ptr;
        v.input_scale_dev = nullptr;
        v.weight_scale_2 = weight_scale_2;
        v.input_scale = 0.0f;
        v.rows = rows;
        v.cols = cols;
        return v;
    }
};

void test_live_golden_parity(MuseDFlash2Model& model,
                             cublasHandle_t blas,
                             cudaStream_t stream) {
    const char* reference = std::getenv("Q4_MUSE_DFLASH2_GOLDEN");
    const std::filesystem::path golden_path(reference ? reference : "");
    const char* env_muse_main = std::getenv("Q4_MUSE_MODEL_DIR");
    const std::filesystem::path shard_path =
        (env_muse_main != nullptr && env_muse_main[0] != '\0')
            ? (std::filesystem::path(env_muse_main) / "model-00001-of-00005.safetensors")
            : std::filesystem::path{};
    if (!std::filesystem::exists(golden_path) || shard_path.empty() ||
        !std::filesystem::exists(shard_path)) {
        std::cout << "[SKIP] Test 7: live_golden_parity ("
                  << golden_path << " or Q4_MUSE_MODEL_DIR shard absent)\n";
        return;
    }

    std::ifstream in(golden_path, std::ios::binary);
    require(static_cast<bool>(in), "failed to open " + golden_path.string());

    char magic[8]{};
    uint32_t version = 0u, prefix_len = 0u, block_size = 0u, top_k = 0u;
    int32_t anchor_id = -1;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&prefix_len), sizeof(prefix_len));
    in.read(reinterpret_cast<char*>(&block_size), sizeof(block_size));
    in.read(reinterpret_cast<char*>(&top_k), sizeof(top_k));
    in.read(reinterpret_cast<char*>(&anchor_id), sizeof(anchor_id));
    require(static_cast<bool>(in), "golden header read failed");
    require(std::memcmp(magic, "MDF2GLD1", 8) == 0, "golden magic mismatch");
    require(version == 1u && block_size == 16u && top_k == 16u && prefix_len > 0u,
            "golden metadata mismatch");

    const size_t gamma = static_cast<size_t>(block_size - 1u);
    std::vector<uint16_t> h_target_aux(static_cast<size_t>(prefix_len) * kMuseDFlash2FcInDim);
    std::vector<float> ref_final_h(static_cast<size_t>(block_size) * kMuseDFlash2Hidden);
    std::vector<int32_t> ref_cand_ids(gamma * top_k);
    std::vector<float> ref_unary_logits(gamma * top_k);
    std::vector<int32_t> ref_draft_tokens(gamma);

    in.read(reinterpret_cast<char*>(h_target_aux.data()),
            static_cast<std::streamsize>(h_target_aux.size() * sizeof(uint16_t)));
    in.read(reinterpret_cast<char*>(ref_final_h.data()),
            static_cast<std::streamsize>(ref_final_h.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(ref_cand_ids.data()),
            static_cast<std::streamsize>(ref_cand_ids.size() * sizeof(int32_t)));
    in.read(reinterpret_cast<char*>(ref_unary_logits.data()),
            static_cast<std::streamsize>(ref_unary_logits.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(ref_draft_tokens.data()),
            static_cast<std::streamsize>(ref_draft_tokens.size() * sizeof(int32_t)));
    require(static_cast<bool>(in), "golden payload read failed");

    const auto hdr = q4::read_safetensors_header(shard_path);
    MmapShardPool pool(std::vector<std::filesystem::path>{shard_path}, /*enable_readahead=*/true);
    const RealGpuNvfp4Weight real_embed(hdr, pool, "model.language_model.embed_tokens", stream);
    const RealGpuNvfp4Weight real_lm_head(hdr, pool, "lm_head", stream);

    q4::Buffer<q4::BF16> d_aux(h_target_aux.size());
    constexpr int kMaxB = 8;
    q4::Buffer<int32_t> d_anchor(kMaxB), d_slot(kMaxB), d_prefix(kMaxB);
    q4::Buffer<int32_t> d_out_draft(static_cast<size_t>(kMaxB) * gamma);
    q4::Buffer<int32_t> d_out_cands(static_cast<size_t>(kMaxB) * gamma * top_k);
    q4::Buffer<q4::BF16> d_out_hidden(static_cast<size_t>(kMaxB) * ref_final_h.size());

    const int32_t plen_i32 = static_cast<int32_t>(prefix_len);
    const std::vector<int32_t> h_anchors(kMaxB, anchor_id);
    const std::vector<int32_t> h_prefixes(kMaxB, plen_i32);
    Q4_CHECK(cudaMemcpyAsync(d_aux.ptr, h_target_aux.data(), d_aux.bytes(),
                             cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(d_anchor.ptr, h_anchors.data(), d_anchor.bytes(),
                             cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemsetAsync(d_slot.ptr, 0, d_slot.bytes(), stream));
    Q4_CHECK(cudaMemcpyAsync(d_prefix.ptr, h_prefixes.data(), d_prefix.bytes(),
                             cudaMemcpyHostToDevice, stream));

    model.reset_kv_slot(0, stream);
    model.commit_context_kv(d_aux.ptr, plen_i32, 0, 0, blas, stream);

    MuseDFlash2DraftParams p{};
    p.target_embed_tokens = real_embed.view();
    p.target_lm_head = real_lm_head.view();
    p.embed_scale = 1.0f;
    p.lm_head_epilogue.output_multiplier = 1.0f;
    p.lm_head_epilogue.logit_softcap = 0.0f;
    p.anchor_token_ids = d_anchor.ptr;
    p.kv_slots = d_slot.ptr;
    p.prefix_lens = d_prefix.ptr;
    p.block_size = static_cast<int>(block_size);
    p.is_causal = false;
    p.greedy = true;
    p.out_draft_tokens = d_out_draft.ptr;
    p.out_cand_ids = d_out_cands.ptr;
    p.out_final_hidden = d_out_hidden.ptr;

    for (const int bsz : {1, 2, 4, 8}) {
        p.batch_size = bsz;
        model.draft_block(p, blas, stream);

        std::vector<uint16_t> gpu_h_bf16(static_cast<size_t>(bsz) * ref_final_h.size());
        std::vector<int32_t> gpu_draft(static_cast<size_t>(bsz) * gamma);
        std::vector<int32_t> gpu_cands(static_cast<size_t>(bsz) * gamma * top_k);
        Q4_CHECK(cudaMemcpyAsync(gpu_h_bf16.data(), d_out_hidden.ptr,
                                 gpu_h_bf16.size() * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(gpu_draft.data(), d_out_draft.ptr,
                                 gpu_draft.size() * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(gpu_cands.data(), d_out_cands.ptr,
                                 gpu_cands.size() * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));

        for (int b = 1; b < bsz; ++b) {
            require(std::equal(gpu_draft.begin(), gpu_draft.begin() + static_cast<std::ptrdiff_t>(gamma),
                               gpu_draft.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * gamma)),
                    "Test 7 B=" + std::to_string(bsz) + " lane " + std::to_string(b) + " draft disagreement");
            require(std::equal(gpu_h_bf16.begin(),
                               gpu_h_bf16.begin() + static_cast<std::ptrdiff_t>(ref_final_h.size()),
                               gpu_h_bf16.begin() +
                                   static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * ref_final_h.size())),
                    "Test 7 B=" + std::to_string(bsz) + " lane " + std::to_string(b) + " hidden disagreement");
        }

        double dot = 0.0, ng = 0.0, nr = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0u; i < ref_final_h.size(); ++i) {
            const float gv = muse_df_bf16_bits_to_f32(gpu_h_bf16[i]);
            const float rv = ref_final_h[i];
            dot += static_cast<double>(gv) * static_cast<double>(rv);
            ng += static_cast<double>(gv) * static_cast<double>(gv);
            nr += static_cast<double>(rv) * static_cast<double>(rv);
            max_abs = std::max(max_abs, std::fabs(gv - rv));
        }
        const double denom = std::sqrt(ng) * std::sqrt(nr);
        const double cos_sim = (denom > 0.0) ? (dot / denom) : 0.0;

        size_t exact_matches = 0u;
        size_t top1_cand_matches = 0u;
        for (size_t e = 0u; e < gamma; ++e) {
            if (gpu_draft[e] == ref_draft_tokens[e]) {
                ++exact_matches;
            }
            if (gpu_cands[e * top_k] == ref_cand_ids[e * top_k]) {
                ++top1_cand_matches;
            }
        }

        const bool is_w4a4 = model.uses_mlp_w4a4(bsz);
        const double min_cos = is_w4a4 ? 0.990 : 0.999;
        std::cout << "[INFO] Test 7 golden B=" << bsz << (is_w4a4 ? " [W4A4-dyn]" : " [W4A16]")
                  << ": cos=" << std::fixed << std::setprecision(6) << cos_sim
                  << " max_abs=" << std::setprecision(4) << max_abs
                  << " top1_cand=" << top1_cand_matches << "/" << gamma
                  << " draft_tokens=" << exact_matches << "/" << gamma << "\n";
        require(cos_sim > min_cos,
                "golden B=" + std::to_string(bsz) + " final_h cosine too low: " + std::to_string(cos_sim));
        require(exact_matches >= 14u,
                "golden B=" + std::to_string(bsz) + " draft token parity too low: " +
                    std::to_string(exact_matches) + "/15");
        std::cout << "[PASS] Test 7: live_golden_parity B=" << bsz << " (" << exact_matches << "/"
                  << gamma << " exact, cos=" << std::setprecision(6) << cos_sim << ")\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path model_dir;
        if (const char* env_dir = std::getenv("Q4_MUSE_DFLASH2_MODEL_DIR");
            env_dir != nullptr && env_dir[0] != '\0') {
            model_dir = env_dir;
        }
        bool extended_bench = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--bench") {
                extended_bench = true;
            } else if (!arg.empty() && arg[0] != '-') {
                model_dir = arg;
            }
        }

        if (model_dir.empty() || !std::filesystem::exists(model_dir)) {
            std::cout << "[SKIP] engine_muse_dflash2_gpu_test ("
                      << (model_dir.empty() ? std::string("Q4_MUSE_DFLASH2_MODEL_DIR unset")
                                            : model_dir.string() + " absent")
                      << ")\n";
            return 77;
        }

        q4::Stream stream;
        q4::Blas blas;
        blas.bind(stream);

        // Test 1: Real Checkpoint Load + Budget + Cold-Start Time Target.
        MuseDFlash2Model model(model_dir.string(), /*max_kv_slots=*/8, /*max_batch_size=*/8, stream);
        require(model.validation().checked_tensors == 153u,
                "expected 153 checked tensors, got " +
                    std::to_string(model.validation().checked_tensors));
        require(model.max_kv_slots() == 8u, "max_kv_slots == 8");
        require(model.max_batch_size() == 8u, "max_batch_size == 8");
        require(model.budget().kv_cache_bytes == 8u * kMuseDFlash2KvSlotBytes,
                "budget kv_cache_bytes mismatch");
        std::cout << "[PROFILE] " << model.load_profile().format_text() << "\n";
        require(model.load_profile().total_ms < 3000.0,
                "cold-start SLA violated: total_ms=" + std::to_string(model.load_profile().total_ms));
        std::cout << "[PASS] Test 1: real_checkpoint_load (checked=153, total_ms="
                  << std::fixed << std::setprecision(1) << model.load_profile().total_ms << ")\n";

        // Test 2: capture_layer numerical consistency check.
        test_capture_layer_parity(stream);

        // Test 3: Context KV commit & two-step pre-commit/scatter consistency check.
        test_context_kv_commit_and_precommit_parity(model, blas.handle, stream);

        // Scope synthetic NVFP4 weights so VRAM is released before loading real shard weights in Test 7.
        {
            // Deterministic synthetic NVFP4 target embed_tokens & lm_head ([202048, 6656]).
            SynthGpuNvfp4Weight embed_w(kMuseDFlash2Vocab, kMuseDFlash2Hidden, 0.04f, 12345u, stream);
            SynthGpuNvfp4Weight lm_head_w(kMuseDFlash2Vocab, kMuseDFlash2Hidden, 0.04f, 67890u, stream);

            // Test 4: draft_block consistency check (B=1,2,4,8, greedy & stochastic, causal & bidirectional, dual-stream).
            test_draft_block_parity(model, embed_w, lm_head_w, blas.handle, stream);

            // Test 5: CUDA Graph capture & replay (B=1, B=4).
            test_cuda_graph_capture_and_replay(model, embed_w, lm_head_w, blas.handle, stream);

            // Test 6: SM120 latency microbenchmark.
            run_latency_microbench(model, embed_w, lm_head_w, blas.handle, stream, extended_bench);
        }

        // Test 7: Live real-weight standalone reference check (Q4_MUSE_DFLASH2_GOLDEN).
        test_live_golden_parity(model, blas.handle, stream);

        std::cout << "[ALL PASS] engine_muse_dflash2_gpu_test\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
