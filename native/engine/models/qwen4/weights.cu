#include "engine/models/qwen4/weights.hpp"
#include "engine/core/fast_loader.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define Q4_WEIGHTS_X86_SIMD 1
#else
#define Q4_WEIGHTS_X86_SIMD 0
#endif

namespace q4::engine {
namespace {

#if Q4_WEIGHTS_X86_SIMD
inline bool weights_cpu_has_avx2() noexcept {
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return supported;
}

__attribute__((target("avx2")))
FiniteCheckResult check_bf16_finite_avx2(const uint16_t* data, size_t n) noexcept {
    const __m256i exp_mask = _mm256_set1_epi16(static_cast<short>(0x7F80));
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 0));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 16));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 48));
        const __m256i b0 = _mm256_cmpeq_epi16(_mm256_and_si256(v0, exp_mask), exp_mask);
        const __m256i b1 = _mm256_cmpeq_epi16(_mm256_and_si256(v1, exp_mask), exp_mask);
        const __m256i b2 = _mm256_cmpeq_epi16(_mm256_and_si256(v2, exp_mask), exp_mask);
        const __m256i b3 = _mm256_cmpeq_epi16(_mm256_and_si256(v3, exp_mask), exp_mask);
        const __m256i any = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
        if (_mm256_movemask_epi8(any) != 0) [[unlikely]] {
            for (size_t j = i; j < i + 64; ++j) {
                if ((data[j] & 0x7F80u) == 0x7F80u) {
                    return {false, j, data[j]};
                }
            }
        }
    }
    for (; i < n; ++i) {
        if ((data[i] & 0x7F80u) == 0x7F80u) [[unlikely]] {
            return {false, i, data[i]};
        }
    }
    return {true, 0, 0};
}

__attribute__((target("avx2")))
FiniteCheckResult check_fp32_scales_avx2(const float* data, size_t n, bool require_positive) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i inf_bits = _mm256_set1_epi32(0x7F800000);
    size_t i = 0;

    if (require_positive) {
        for (; i + 32 <= n; i += 32) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 0));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 8));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 16));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 24));
            // Exact for all IEEE-754 FP32 bit patterns: finite && > 0 iff 0 < (int32)bits < 0x7F800000.
            const __m256i ok0 = _mm256_and_si256(_mm256_cmpgt_epi32(v0, zero), _mm256_cmpgt_epi32(inf_bits, v0));
            const __m256i ok1 = _mm256_and_si256(_mm256_cmpgt_epi32(v1, zero), _mm256_cmpgt_epi32(inf_bits, v1));
            const __m256i ok2 = _mm256_and_si256(_mm256_cmpgt_epi32(v2, zero), _mm256_cmpgt_epi32(inf_bits, v2));
            const __m256i ok3 = _mm256_and_si256(_mm256_cmpgt_epi32(v3, zero), _mm256_cmpgt_epi32(inf_bits, v3));
            const __m256i all_ok = _mm256_and_si256(_mm256_and_si256(ok0, ok1), _mm256_and_si256(ok2, ok3));
            if (_mm256_movemask_epi8(all_ok) != -1) [[unlikely]] {
                for (size_t j = i; j < i + 32; ++j) {
                    const uint32_t bits = std::bit_cast<uint32_t>(data[j]);
                    if ((bits - 1u) >= 0x7F7FFFFFu) {
                        return {false, j, bits};
                    }
                }
            }
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 0));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 8));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 16));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 24));
            const __m256i b0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, inf_bits), inf_bits);
            const __m256i b1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, inf_bits), inf_bits);
            const __m256i b2 = _mm256_cmpeq_epi32(_mm256_and_si256(v2, inf_bits), inf_bits);
            const __m256i b3 = _mm256_cmpeq_epi32(_mm256_and_si256(v3, inf_bits), inf_bits);
            const __m256i any = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
            if (_mm256_movemask_epi8(any) != 0) [[unlikely]] {
                for (size_t j = i; j < i + 32; ++j) {
                    const uint32_t bits = std::bit_cast<uint32_t>(data[j]);
                    if ((bits & 0x7F800000u) == 0x7F800000u) {
                        return {false, j, bits};
                    }
                }
            }
        }
    }

    for (; i < n; ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(data[i]);
        const bool bad = require_positive
            ? ((bits - 1u) >= 0x7F7FFFFFu)
            : ((bits & 0x7F800000u) == 0x7F800000u);
        if (bad) [[unlikely]] {
            return {false, i, bits};
        }
    }
    return {true, 0, 0};
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
__attribute__((target("avx2")))
void nt_memcpy_avx2(void* __restrict__ dst, const void* __restrict__ src, size_t n) noexcept {
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    const size_t mis = reinterpret_cast<uintptr_t>(d) & 31u;
    if (mis != 0 && n >= 32) {
        const size_t head = 32u - mis;
        std::memcpy(d, s, head);
        d += head;
        s += head;
        n -= head;
    }
    while (n >= 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 0));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
        d += 128;
        s += 128;
        n -= 128;
    }
    while (n >= 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
        d += 32;
        s += 32;
        n -= 32;
    }
    if (n > 0) std::memcpy(d, s, n);
    _mm_sfence();
}
#endif
#endif

std::string format_shape(const std::vector<size_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

void append_hc_specs(std::vector<TensorSpec>& out, const std::string& pfx) {
    out.push_back({pfx + "hc_norm.weight", "BF16", {kHcDim}});
    out.push_back({pfx + "input_mix_weight_down.weight", "BF16", {kHcRank, kHcDim}});
    out.push_back({pfx + "block_inject_weight.weight", "BF16", {kHcInjectRows, kHcDim}});
    out.push_back({pfx + "input_mix_weight_up.weight", "BF16", {kHcDim, kHcRank}});
}

void append_expert_specs(std::vector<TensorSpec>& out, const std::string& mlp_pfx) {
    constexpr const char* kNames[3] = {"gate", "up", "down"};
    for (size_t e = 0; e < kExperts; ++e) {
        for (int op = 0; op < 3; ++op) {
            const size_t n = op == 2 ? kHidden : kExpertIntermediate;
            const size_t k = op == 2 ? kExpertIntermediate : kHidden;
            std::string key = mlp_pfx + "experts." + std::to_string(e) + "." +
                              kNames[op] + "_proj.weight";
            out.push_back({key, "F8_E4M3", {n, k}});
            out.push_back({key + "_scale_inv", "F32", {n / kFp8Block, k / kFp8Block}});
        }
    }
}

void append_ple_dense_specs(std::vector<TensorSpec>& out) {
    const std::string pfx = layer_prefix(kPleLayer) + "ple.";
    out.push_back({pfx + "key_proj.weight", "BF16", {kPleKeyRows, kHidden}});
    out.push_back({pfx + "value_proj.weight", "BF16", {kPleValueRows, kHidden}});
    out.push_back({pfx + "norm_key.weight", "BF16", {kHcDim}});
    out.push_back({pfx + "norm_query.weight", "BF16", {kHcDim}});
    out.push_back({pfx + "norm_conv.weight", "BF16", {kHcDim}});
    out.push_back({pfx + "conv1d.weight", "BF16", {kHcDim, 1, kPleConvK}});
    out.push_back({pfx + "ple_embedding.ngram_embedding.weight_scale", "BF16", {1}});
}

size_t bf16_bytes(size_t elems) noexcept {
    return elems * 2;
}

HcOffsets plan_hc(ArenaPlanner& dense) {
    HcOffsets off{};
    off.norm = dense.allocate(bf16_bytes(kHcDim));
    off.packed_down_inject = dense.allocate(bf16_bytes(kHcPackedRows * kHcDim));
    off.up = dense.allocate(bf16_bytes(kHcDim * kHcRank));
    return off;
}

} // namespace

bool is_forbidden_scale_dtype(std::string_view dtype) noexcept {
    if (dtype.empty()) return false;
    // Lowercase ASCII copy on stack (dtype names are short, e.g. <= 32 chars).
    std::array<char, 64> lower{};
    const size_t n = std::min(dtype.size(), lower.size());
    for (size_t i = 0; i < n; ++i) {
        lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(dtype[i])));
    }
    const std::string_view sv(lower.data(), n);
    return sv.find("e8m0") != std::string_view::npos ||
           sv.find("mxfp") != std::string_view::npos;
}

size_t checked_expected_bytes(const TensorSpec& spec) {
    const size_t itemsize = dtype_itemsize(spec.dtype);
    if (itemsize == 0) {
        throw std::runtime_error("unsupported expected dtype for " + spec.name + ": " + spec.dtype);
    }
    if (spec.shape.empty()) {
        throw std::runtime_error("empty expected shape for " + spec.name);
    }
    size_t elems = 1;
    for (size_t d : spec.shape) {
        if (d == 0) {
            throw std::runtime_error("zero-sized expected dimension for " + spec.name);
        }
        if (elems > std::numeric_limits<size_t>::max() / d) {
            throw std::overflow_error("tensor element count overflow for " + spec.name);
        }
        elems *= d;
    }
    if (elems > std::numeric_limits<size_t>::max() / itemsize) {
        throw std::overflow_error("tensor byte size overflow for " + spec.name);
    }
    return elems * itemsize;
}

void validate_tensor_view(std::string_view name,
                          const q4::TensorView& tv,
                          const TensorSpec& spec) {
    // 1. Strict red-line guard FIRST: unconditionally reject E8M0 / UE8M0 / MXFP dtypes.
    if (is_forbidden_scale_dtype(tv.dtype) || is_forbidden_scale_dtype(spec.dtype)) {
        throw std::runtime_error(
            "forbidden E8M0/UE8M0 dtype detected for " + std::string(name) +
            " (got dtype=" + tv.dtype + ", expected dtype=" + spec.dtype + ")");
    }
    // 2. Reject unknown/unsupported dtypes.
    if (dtype_itemsize(tv.dtype) == 0) {
        throw std::runtime_error(
            "unsupported tensor dtype for " + std::string(name) + " (got dtype=" + tv.dtype + ")");
    }
    // 3. Exact dtype match.
    if (tv.dtype != spec.dtype) {
        throw std::runtime_error(
            "checkpoint dtype mismatch for " + std::string(name) +
            " (got dtype=" + tv.dtype + ", expected dtype=" + spec.dtype + ")");
    }
    // 4. Exact shape match.
    if (tv.shape != spec.shape) {
        throw std::runtime_error(
            "checkpoint shape mismatch for " + std::string(name) +
            " (got shape=" + format_shape(tv.shape) +
            ", expected shape=" + format_shape(spec.shape) + ")");
    }
    // 5. Exact byte size check (explicitly distinguish truncated vs oversized tensors).
    const size_t expected = checked_expected_bytes(spec);
    if (tv.bytes < expected) {
        throw std::runtime_error(
            "truncated tensor " + std::string(name) +
            " (got " + std::to_string(tv.bytes) + " bytes, expected " +
            std::to_string(expected) + " bytes)");
    }
    if (tv.bytes > expected) {
        throw std::runtime_error(
            "oversized tensor " + std::string(name) +
            " (got " + std::to_string(tv.bytes) + " bytes, expected " +
            std::to_string(expected) + " bytes)");
    }
}

FiniteCheckResult check_bf16_finite(std::span<const uint16_t> values) noexcept {
    if (values.empty()) return {true, 0, 0};
#if Q4_WEIGHTS_X86_SIMD
    if (weights_cpu_has_avx2()) {
        return check_bf16_finite_avx2(values.data(), values.size());
    }
#endif
    for (size_t i = 0; i < values.size(); ++i) {
        if ((values[i] & 0x7F80u) == 0x7F80u) [[unlikely]] {
            return {false, i, values[i]};
        }
    }
    return {true, 0, 0};
}

FiniteCheckResult check_fp32_scales(std::span<const float> scales,
                                    bool require_positive) noexcept {
    if (scales.empty()) return {true, 0, 0};
#if Q4_WEIGHTS_X86_SIMD
    if (weights_cpu_has_avx2()) {
        return check_fp32_scales_avx2(scales.data(), scales.size(), require_positive);
    }
#endif
    for (size_t i = 0; i < scales.size(); ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(scales[i]);
        const bool bad = require_positive
            ? ((bits - 1u) >= 0x7F7FFFFFu)
            : ((bits & 0x7F800000u) == 0x7F800000u);
        if (bad) [[unlikely]] {
            return {false, i, bits};
        }
    }
    return {true, 0, 0};
}

void validate_bf16_finite_or_throw(std::span<const uint16_t> values,
                                   std::string_view tensor_name) {
    const auto res = check_bf16_finite(values);
    if (!res.ok) {
        char hex[16];
        std::snprintf(hex, sizeof(hex), "0x%04x", res.bad_bits & 0xFFFFu);
        throw std::runtime_error(
            "non-finite BF16 value (NaN/Inf) in " + std::string(tensor_name) +
            " at index " + std::to_string(res.first_bad_index) + " (bits=" + hex + ")");
    }
}

void validate_fp32_scales_or_throw(std::span<const float> scales,
                                   std::string_view tensor_name,
                                   bool require_positive) {
    const auto res = check_fp32_scales(scales, require_positive);
    if (!res.ok) {
        char hex[16];
        std::snprintf(hex, sizeof(hex), "0x%08x", res.bad_bits);
        throw std::runtime_error(
            "invalid FP32 scale_inv in " + std::string(tensor_name) +
            " at index " + std::to_string(res.first_bad_index) + " (bits=" + hex + ")");
    }
}

std::string layer_prefix(size_t layer) {
    if (layer >= kLayers) {
        throw std::out_of_range("layer index out of range: " + std::to_string(layer));
    }
    return "model.language_model.layers." + std::to_string(layer) + ".";
}

std::vector<TensorSpec> expected_global_specs() {
    constexpr std::string_view kFinalHc = "model.language_model.hyper_connection_mixer.";
    return {
        {"model.language_model.embed_tokens.weight", "BF16", {kVocab, kHidden}},
        {std::string(kFinalHc) + "hc_norm.weight", "BF16", {kHcDim}},
        {std::string(kFinalHc) + "input_mix_weight_down.weight", "BF16", {kHcRank, kHcDim}},
        {std::string(kFinalHc) + "input_mix_weight_up.weight", "BF16", {kHcDim, kHcRank}},
        {"lm_head.weight", "BF16", {kVocab, kHidden}},
    };
}

std::vector<TensorSpec> expected_layer_specs(size_t layer, bool include_experts) {
    const std::string pfx = layer_prefix(layer);
    std::vector<TensorSpec> out;
    out.reserve(include_experts ? 1569 : 33);

    append_hc_specs(out, pfx + "attn_hyper_connection.");
    append_hc_specs(out, pfx + "mlp_hyper_connection.");

    if (is_gdn_layer(layer)) {
        const std::string attn = pfx + "linear_attn.";
        out.push_back({attn + "in_proj_qkv.weight", "BF16", {kGdnQkvRows, kHidden}});
        out.push_back({attn + "in_proj_z.weight", "BF16", {kGdnZRows, kHidden}});
        out.push_back({attn + "in_proj_b.weight", "BF16", {kGdnHeads, kHidden}});
        out.push_back({attn + "in_proj_a.weight", "BF16", {kGdnHeads, kHidden}});
        out.push_back({attn + "out_proj.weight", "BF16", {kHidden, kGdnOutCols}});
        out.push_back({attn + "conv1d.weight", "BF16", {kGdnQkvRows, 1, kGdnConvK}});
        out.push_back({attn + "A_log", "BF16", {kGdnHeads}});
        out.push_back({attn + "dt_bias", "BF16", {kGdnHeads}});
        out.push_back({attn + "norm.weight", "BF16", {kGdnHeadDim}});
    } else {
        const std::string attn = pfx + "self_attn.";
        out.push_back({attn + "q_proj.weight", "BF16", {kQsaQRows, kHidden}});
        out.push_back({attn + "k_proj.weight", "BF16", {kQsaKRows, kHidden}});
        out.push_back({attn + "v_proj.weight", "BF16", {kQsaVRows, kHidden}});
        out.push_back({attn + "indexer.index_qk_proj.weight", "BF16", {kQsaIdxRows, kHidden}});
        out.push_back({attn + "o_proj.weight", "BF16", {kHidden, kQsaOCols}});
        out.push_back({attn + "q_norm.weight", "BF16", {kQsaHeadDim}});
        out.push_back({attn + "k_norm.weight", "BF16", {kQsaHeadDim}});
        out.push_back({attn + "indexer.q_layernorm.weight", "BF16", {kQsaIdxHeadDim}});
        out.push_back({attn + "indexer.k_layernorm.weight", "BF16", {kQsaIdxHeadDim}});
    }

    const std::string mlp = pfx + "mlp.";
    out.push_back({mlp + "gate.weight", "BF16", {kExperts, kHidden}});
    out.push_back({mlp + "shared_expert_gate.weight", "BF16", {1, kHidden}});
    out.push_back({mlp + "shared_expert.gate_proj.weight", "BF16", {kExpertIntermediate, kHidden}});
    out.push_back({mlp + "shared_expert.up_proj.weight", "BF16", {kExpertIntermediate, kHidden}});
    out.push_back({mlp + "shared_expert.down_proj.weight", "BF16", {kHidden, kExpertIntermediate}});

    if (layer == kPleLayer) {
        append_ple_dense_specs(out);
    }

    if (include_experts) {
        append_expert_specs(out, mlp);
    }
    return out;
}

std::vector<TensorSpec> expected_ple_table_specs() {
    const std::string pfx = layer_prefix(kPleLayer) + "ple.ple_embedding.";
    std::vector<TensorSpec> out;
    out.reserve(3 + kPleShards);
    out.push_back({pfx + "layer_multipliers", "I64", {3}});
    out.push_back({pfx + "ngram_heads_vocab_sizes", "I64", {kPleHeads}});
    out.push_back({pfx + "ngram_heads_offsets", "I64", {kPleHeads}});
    for (size_t s = 0; s < kPleShards; ++s) {
        out.push_back({pfx + "ngram_embedding.shard_" + std::to_string(s) + ".weight",
                       "F8_E4M3",
                       {kPleRowsPerShard, kPleHeadWidth}});
    }
    return out;
}

std::vector<TensorSpec> expected_all_text_specs(bool include_experts, bool include_ple_table) {
    std::vector<TensorSpec> out = expected_global_specs();
    for (size_t i = 0; i < kLayers; ++i) {
        auto layer_specs = expected_layer_specs(i, include_experts);
        out.insert(out.end(), layer_specs.begin(), layer_specs.end());
    }
    if (include_ple_table) {
        auto ple_specs = expected_ple_table_specs();
        out.insert(out.end(), ple_specs.begin(), ple_specs.end());
    }
    return out;
}

ValidationReport validate_checkpoint_layout(const q4::Model& model,
                                            bool check_experts,
                                            bool check_ple_table) {
    ValidationReport report{};
    const auto specs = expected_all_text_specs(check_experts, check_ple_table);
    for (const auto& spec : specs) {
        const auto& tv = model.at(spec.name);
        validate_tensor_view(spec.name, tv, spec);
        ++report.checked_tensors;
        if (spec.dtype == "BF16") {
            report.bf16_bytes += tv.bytes;
        } else if (spec.dtype == "F8_E4M3") {
            if (spec.name.find(".ple.ple_embedding.ngram_embedding.shard_") != std::string::npos) {
                report.ple_table_bytes += tv.bytes;
            } else {
                report.fp8_expert_bytes += tv.bytes;
            }
        } else if (spec.dtype == "F32") {
            report.fp32_scale_bytes += tv.bytes;
        } else {
            report.other_bytes += tv.bytes;
        }
    }
    return report;
}

WeightPoolLayout plan_weight_pools(bool include_experts, size_t alignment) {
    constexpr size_t kLargeCap = size_t(1) << 40; // 1 TiB planner ceiling
    ArenaPlanner dense(kLargeCap, alignment);
    ArenaPlanner experts(kLargeCap, alignment);
    ArenaPlanner scales(kLargeCap, alignment);

    WeightPoolLayout layout{};
    layout.embed_tokens = dense.allocate(bf16_bytes(kVocab * kHidden));
    layout.lm_head = dense.allocate(bf16_bytes(kVocab * kHidden));

    layout.final_hc.norm = dense.allocate(bf16_bytes(kHcDim));
    layout.final_hc.down = dense.allocate(bf16_bytes(kHcRank * kHcDim));
    layout.final_hc.up = dense.allocate(bf16_bytes(kHcDim * kHcRank));

    layout.ple.kv_proj = dense.allocate(bf16_bytes(kPleKvRows * kHidden));
    layout.ple.norm_key = dense.allocate(bf16_bytes(kHcDim));
    layout.ple.norm_query = dense.allocate(bf16_bytes(kHcDim));
    layout.ple.norm_conv = dense.allocate(bf16_bytes(kHcDim));
    layout.ple.conv1d = dense.allocate(bf16_bytes(kHcDim * kPleConvK));
    layout.ple.weight_scale = dense.allocate(bf16_bytes(1));

    for (size_t i = 0; i < kLayers; ++i) {
        auto& l = layout.layers[i];
        l.attn_hc = plan_hc(dense);
        l.mlp_hc = plan_hc(dense);

        if (is_gdn_layer(i)) {
            l.gdn.in_proj_qkvzba = dense.allocate(bf16_bytes(kGdnQkvzbaRows * kHidden));
            l.gdn.in_proj_qkvz = l.gdn.in_proj_qkvzba;
            l.gdn.in_proj_ba = l.gdn.in_proj_qkvzba + bf16_bytes(kGdnQkvzRows * kHidden);
            l.gdn.out_proj = dense.allocate(bf16_bytes(kHidden * kGdnOutCols));
            l.gdn.conv1d = dense.allocate(bf16_bytes(kGdnQkvRows * kGdnConvK));
            l.gdn.a_log = dense.allocate(bf16_bytes(kGdnHeads));
            l.gdn.dt_bias = dense.allocate(bf16_bytes(kGdnHeads));
            l.gdn.norm = dense.allocate(bf16_bytes(kGdnHeadDim));
        } else {
            l.qsa.qkv_idx_proj = dense.allocate(bf16_bytes(kQsaQkvIdxRows * kHidden));
            l.qsa.o_proj = dense.allocate(bf16_bytes(kHidden * kQsaOCols));
            l.qsa.q_norm = dense.allocate(bf16_bytes(kQsaHeadDim));
            l.qsa.k_norm = dense.allocate(bf16_bytes(kQsaHeadDim));
            l.qsa.indexer_q_norm = dense.allocate(bf16_bytes(kQsaIdxHeadDim));
            l.qsa.indexer_k_norm = dense.allocate(bf16_bytes(kQsaIdxHeadDim));
        }

        l.mlp.router = dense.allocate(bf16_bytes(kExperts * kHidden));
        l.mlp.shared_expert_gate = dense.allocate(bf16_bytes(kHidden));
        l.mlp.shared_expert_gate_up = dense.allocate(bf16_bytes(kExpertGateUpRows * kHidden));
        l.mlp.shared_expert_down = dense.allocate(bf16_bytes(kHidden * kExpertIntermediate));

        if (include_experts) {
            l.mlp.w13 = experts.allocate(kExpertW13LayerBytes);
            l.mlp.w2 = experts.allocate(kExpertW2LayerBytes);
            l.mlp.w13_scale_inv = scales.allocate(kExpertW13ScaleLayerElems * sizeof(float));
            l.mlp.w2_scale_inv = scales.allocate(kExpertW2ScaleLayerElems * sizeof(float));
        }
    }

    layout.dense_bf16_bytes = dense.used();
    layout.fp8_expert_bytes = experts.used();
    layout.fp32_scale_bytes = scales.used();
    return layout;
}

WeightBudget calculate_weight_budget(const LoadOptions& opts) {
    WeightBudget b{};
    b.embed_tokens_bytes = bf16_bytes(kVocab * kHidden);
    b.lm_head_bytes = bf16_bytes(kVocab * kHidden);
    b.final_hc_bytes = bf16_bytes(kHcDim + kHcRank * kHcDim + kHcDim * kHcRank);

    const size_t hc_unpadded_bytes =
        bf16_bytes(kHcDim + kHcRank * kHcDim + kHcInjectRows * kHcDim + kHcDim * kHcRank);
    const size_t per_hc_pad_bytes = bf16_bytes(kHcPadRows * kHcDim);
    b.hc_padding_bytes = (2 * kLayers) * per_hc_pad_bytes;

    const size_t per_gdn_bytes =
        bf16_bytes(kGdnQkvzRows * kHidden + kGdnBaRows * kHidden + kHidden * kGdnOutCols +
                   kGdnQkvRows * kGdnConvK + kGdnHeads + kGdnHeads + kGdnHeadDim);
    b.gdn_layers_dense_bytes = kGdnLayers * (2 * hc_unpadded_bytes + per_gdn_bytes);

    const size_t per_qsa_bytes =
        bf16_bytes(kQsaQkvIdxRows * kHidden + kHidden * kQsaOCols +
                   2 * kQsaHeadDim + 2 * kQsaIdxHeadDim);
    b.qsa_layers_dense_bytes = kQsaLayers * (2 * hc_unpadded_bytes + per_qsa_bytes);

    const size_t per_mlp_dense_bytes =
        bf16_bytes(kExperts * kHidden + kHidden +
                   kExpertGateUpRows * kHidden + kHidden * kExpertIntermediate);
    b.mlp_dense_bytes = kLayers * per_mlp_dense_bytes;

    b.ple_dense_bytes =
        bf16_bytes(kPleKvRows * kHidden + 3 * kHcDim + kHcDim * kPleConvK + 1);

    b.dense_bf16_unaligned_bytes =
        b.embed_tokens_bytes + b.lm_head_bytes + b.final_hc_bytes +
        b.gdn_layers_dense_bytes + b.qsa_layers_dense_bytes +
        b.mlp_dense_bytes + b.ple_dense_bytes;

    const auto layout = plan_weight_pools(opts.load_experts, kArenaAlignment);
    b.dense_bf16_aligned_bytes = layout.dense_bf16_bytes;

    if (opts.load_experts) {
        b.fp8_expert_weights_bytes =
            kLayers * (kExpertW13LayerBytes + kExpertW2LayerBytes);
        b.fp8_expert_weights_aligned_bytes = layout.fp8_expert_bytes;
        b.fp32_expert_scales_bytes =
            kLayers * (kExpertW13ScaleLayerElems + kExpertW2ScaleLayerElems) * sizeof(float);
        b.fp32_expert_scales_aligned_bytes = layout.fp32_scale_bytes;
    }

    b.ple_table_fp8_bytes = kPleShards * kPleRowsPerShard * kPleHeadWidth;
    b.ple_metadata_bytes = (3 + kPleHeads + kPleHeads) * sizeof(int64_t);

    if (opts.ple_max_staging_tokens > 0) {
        const size_t staging_bytes = opts.ple_max_staging_tokens * kPleEmbedDim;
        b.ple_staging_host_bytes = staging_bytes;
        b.ple_staging_device_bytes = staging_bytes;
    }
    b.scratch_arena_bytes = opts.scratch_arena_bytes;
    b.ple_table_on_gpu = opts.ple_table_on_gpu;
    b.pin_full_ple_table = opts.pin_full_ple_table;
    return b;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace {

inline void streaming_host_copy(void* __restrict__ dst,
                                const void* __restrict__ src,
                                size_t n,
                                bool use_nontemporal) noexcept {
#if Q4_WEIGHTS_X86_SIMD
    if (use_nontemporal && n >= (64u << 10) && weights_cpu_has_avx2()) {
        nt_memcpy_avx2(dst, src, n);
        return;
    }
#else
    (void)use_nontemporal;
#endif
    std::memcpy(dst, src, n);
}

// THP-backed pinned host staging buffer: mmap + MADV_HUGEPAGE + MADV_WILLNEED +
// cudaHostRegister, with fallback to cudaHostAlloc.
struct PinnedStaging {
    std::byte* ptr{};
    size_t bytes{};
    size_t map_bytes{};
    bool registered_mmap{};
    CudaPinnedBuffer<std::byte> fallback_{};

    PinnedStaging(size_t n, bool enable_readahead) : bytes(n) {
        if (n == 0) throw std::invalid_argument("staging buffer size must be positive");
#if defined(__linux__)
        if (enable_readahead) {
            const long raw_page = sysconf(_SC_PAGESIZE);
            const size_t page = (raw_page > 0) ? static_cast<size_t>(raw_page) : size_t(4096);
            map_bytes = (n + page - 1u) & ~(page - 1u);
            void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
                if (map_bytes >= (2u << 20)) {
                    (void)madvise(p, map_bytes, MADV_HUGEPAGE);
                }
#endif
                (void)madvise(p, map_bytes, MADV_WILLNEED);
                // Pre-fault pages once up front so cudaHostRegister + first H2D avoid minor faults.
                char* c = static_cast<char*>(p);
                for (size_t off = 0; off < map_bytes; off += page) {
                    c[off] = 0;
                }
                if (cudaHostRegister(p, map_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    ptr = static_cast<std::byte*>(p);
                    registered_mmap = true;
                    return;
                }
                // Clear sticky CUDA error before falling back to cudaHostAlloc so a
                // subsequent Q4_CHECK(cudaGetLastError()) is never poisoned.
                (void)cudaGetLastError();
                munmap(p, map_bytes);
                map_bytes = 0;
            }
        }
#else
        (void)enable_readahead;
#endif
        fallback_.allocate(n, cudaHostAllocDefault);
        ptr = fallback_.get();
    }

    ~PinnedStaging() {
#if defined(__linux__)
        if (registered_mmap && ptr != nullptr) {
            (void)cudaHostUnregister(ptr);
            munmap(ptr, map_bytes);
        }
#endif
    }
    PinnedStaging(const PinnedStaging&) = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;
};

// Optional read-only mmap + madvise(MADV_WILLNEED | MADV_SEQUENTIAL) shard reader.
// Cross-verified against q4::Model extents and sample bytes per shard; falls back
// transparently to q4::Model::read() if model_dir is absent or any shard fails checks.
class ShardReader {
public:
    static constexpr size_t kMaxShards = 33;

    ShardReader(const q4::Model& model,
                const std::filesystem::path& model_dir,
                bool enable_readahead)
        : model_(model), enable_readahead_(enable_readahead) {
        (void)model_dir;
#if defined(__linux__)
        if (model_dir.empty()) return;
        std::error_code ec;
        if (!std::filesystem::is_directory(model_dir, ec)) return;

        for (size_t s = 0; s < kMaxShards; ++s) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "model-%05zu-of-%05zu.safetensors",
                          s + 1u, kMaxShards);
            const auto path = model_dir / fname;
            const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
            if (fd < 0) continue;
            struct stat st{};
            if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
                close(fd);
                continue;
            }
            const size_t fsize = static_cast<size_t>(st.st_size);
            void* base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
            if (base == MAP_FAILED) {
                close(fd);
                continue;
            }
            if (enable_readahead_) {
                (void)madvise(base, fsize, MADV_SEQUENTIAL);
                (void)posix_fadvise(fd, 0, static_cast<off_t>(fsize), POSIX_FADV_SEQUENTIAL);
            }
            shards_[s] = {fd, static_cast<const std::byte*>(base), fsize, false, false};
        }
#endif
    }

    ~ShardReader() {
#if defined(__linux__)
        for (auto& sh : shards_) {
            if (sh.base != nullptr) {
                munmap(const_cast<std::byte*>(sh.base), sh.size);
            }
            if (sh.fd >= 0) {
                close(sh.fd);
            }
        }
#endif
    }

    ShardReader(const ShardReader&) = delete;
    ShardReader& operator=(const ShardReader&) = delete;

    // Cross-verifies shard `tv.shard` against `model_.read()` once using sample tensor `name`.
    void verify_shard_with_sample(const std::string& name, const q4::TensorView& tv) {
#if defined(__linux__)
        if (tv.shard >= kMaxShards) return;
        auto& sh = shards_[tv.shard];
        if (sh.base == nullptr || sh.checked) return;
        sh.checked = true;
        if (tv.offset > sh.size || tv.bytes > sh.size - tv.offset) {
            return;
        }
        const size_t probe_len = std::min<size_t>(64u, tv.bytes);
        if (probe_len == 0) {
            sh.verified = true;
            return;
        }
        std::array<std::byte, 64> ref{};
        model_.read(name, 0, std::span<std::byte>(ref.data(), probe_len));
        if (std::memcmp(ref.data(), sh.base + tv.offset, probe_len) == 0) {
            sh.verified = true;
        }
#else
        (void)name;
        (void)tv;
#endif
    }

    // Issues asynchronous OS read-ahead (madvise(MADV_WILLNEED)) on a verified shard range.
    void advise_willneed(size_t shard, size_t file_offset, size_t len) const noexcept {
#if defined(__linux__)
        if (!enable_readahead_ || shard >= kMaxShards || len == 0) return;
        const auto& sh = shards_[shard];
        if (!sh.verified || sh.base == nullptr || file_offset >= sh.size) return;
        const size_t clamped = std::min(len, sh.size - file_offset);
        const long raw_page = sysconf(_SC_PAGESIZE);
        const size_t page = (raw_page > 0) ? static_cast<size_t>(raw_page) : size_t(4096);
        const size_t aligned_off = file_offset & ~(page - 1u);
        const size_t aligned_len = std::min(
            sh.size - aligned_off,
            ((file_offset - aligned_off) + clamped + page - 1u) & ~(page - 1u));
        (void)madvise(const_cast<std::byte*>(sh.base + aligned_off), aligned_len, MADV_WILLNEED);
#else
        (void)shard;
        (void)file_offset;
        (void)len;
#endif
    }

    void read_slice(const std::string& name,
                    const q4::TensorView& tv,
                    size_t offset,
                    std::span<std::byte> out,
                    bool use_nontemporal) const {
#if defined(__linux__)
        if (tv.shard < kMaxShards) {
            const auto& sh = shards_[tv.shard];
            if (sh.verified &&
                offset <= tv.bytes &&
                out.size() <= tv.bytes - offset &&
                tv.offset + offset + out.size() <= sh.size) {
                streaming_host_copy(out.data(), sh.base + tv.offset + offset,
                                    out.size(), use_nontemporal);
                return;
            }
        }
#else
        (void)tv;
        (void)use_nontemporal;
#endif
        model_.read(name, offset, out);
    }

private:
#if defined(__linux__)
    struct MappedShard {
        int fd{-1};
        const std::byte* base{nullptr};
        size_t size{0};
        bool checked{false};
        bool verified{false};
    };
    std::array<MappedShard, kMaxShards> shards_{};
#endif
    const q4::Model& model_;
    bool enable_readahead_{true};
};

void validate_load_options(const LoadOptions& opts) {
    if (opts.num_threads == 0) {
        throw std::invalid_argument("LoadOptions::num_threads must be >= 1");
    }
    if (opts.io_chunk_bytes < 4096 || (opts.io_chunk_bytes % kArenaAlignment) != 0) {
        throw std::invalid_argument(
            "LoadOptions::io_chunk_bytes must be >= 4096 and a multiple of 256");
    }
    if (opts.pin_full_ple_table) {
        throw std::invalid_argument(
            "EngineWeights does not implement pin_full_ple_table; "
            "it is supported for budget calculation only");
    }
}

__device__ __forceinline__ int64_t w_ld_ca_s64(const int64_t* ptr) {
    int64_t v;
    asm volatile("ld.global.ca.s64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
    return v;
}

__global__ void ple_gpu_gather_rows_kernel(const uint8_t* __restrict__ table,
                                           const int64_t* __restrict__ ids,
                                           uint8_t* __restrict__ out_raw,
                                           int num_rows) {
    constexpr int kWarpsPerBlock = 4;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= num_rows) return;

    // Coherent L1/L2 load: `ids` is overwritten asynchronously on each gather call.
    const int64_t id = w_ld_ca_s64(ids + row);
    if (lane < 8) {
        uint4* __restrict__ dst =
            reinterpret_cast<uint4*>(out_raw + static_cast<size_t>(row) * kPleHeadWidth);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (id >= 0 && static_cast<size_t>(id) < kPleTotalRows) {
            const uint4* __restrict__ src =
                reinterpret_cast<const uint4*>(table + static_cast<size_t>(id) * kPleHeadWidth);
            v = __ldg(src + lane);
        }
        dst[lane] = v;
    }
}

// 3 槽固定内存环缓冲区，配合单条非阻塞 CUDA 流和轻量 CudaEvent 标记管理传输槽位：
// 既支持把多个小稠密张量合并打包，也支持大块权重与批量专家的无空等流水线拷贝。
struct RingBufferedWorker {
    static constexpr size_t kSlots = 3;

    std::array<std::unique_ptr<PinnedStaging>, kSlots> staging{};
    std::array<CudaEvent, kSlots> events{};
    std::array<bool, kSlots> in_flight{};
    std::shared_ptr<q4::Stream> stream;
    size_t slot_bytes{};
    size_t slot{0};
    size_t cursor{0};
    bool slot_open{false};

    RingBufferedWorker(size_t staging_bytes, bool enable_readahead,
                       std::shared_ptr<q4::Stream> copy_stream)
        : stream(std::move(copy_stream)), slot_bytes(staging_bytes) {
        for (size_t s = 0; s < kSlots; ++s) {
            staging[s] = std::make_unique<PinnedStaging>(staging_bytes, enable_readahead);
            events[s] = CudaEvent::create(cudaEventDisableTiming);
        }
    }

    ~RingBufferedWorker() {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(*stream);
        }
    }

    RingBufferedWorker(const RingBufferedWorker&) = delete;
    RingBufferedWorker& operator=(const RingBufferedWorker&) = delete;

    cudaStream_t cuda_stream() const noexcept { return *stream; }

    void open_current_slot() {
        if (slot_open) return;
        if (in_flight[slot]) {
            events[slot].synchronize();
            in_flight[slot] = false;
        }
        slot_open = true;
        cursor = 0;
    }

    // 在当前临时传输槽位内预留 `need` 字节（合并打包多个小张量）；仅当槽位写满时才提交并切换到下一槽。
    std::byte* reserve_coalesced(size_t need) {
        if (need > slot_bytes) {
            throw std::invalid_argument("coalesced reservation exceeds staging slot size");
        }
        const size_t aligned = (cursor + 63u) & ~size_t(63u);
        if (slot_open && aligned + need > slot_bytes) {
            commit_and_advance();
        }
        open_current_slot();
        const size_t start = (cursor + 63u) & ~size_t(63u);
        cursor = start + need;
        return staging[slot]->ptr + start;
    }

    // Acquires a clean full slot for a large chunk or batched expert block.
    std::byte* acquire_fresh_slot() {
        if (slot_open && cursor > 0) {
            commit_and_advance();
        }
        open_current_slot();
        return staging[slot]->ptr;
    }

    void mark_slot_used(size_t used_bytes) noexcept {
        cursor = used_bytes;
    }

    void commit_and_advance() {
        if (!slot_open || cursor == 0) {
            slot_open = false;
            cursor = 0;
            return;
        }
        events[slot].record(*stream);
        in_flight[slot] = true;
        slot = (slot + 1u) % kSlots;
        slot_open = false;
        cursor = 0;
    }

    void flush() {
        commit_and_advance();
        for (size_t s = 0; s < kSlots; ++s) {
            if (in_flight[s]) {
                events[s].synchronize();
                in_flight[s] = false;
            }
        }
    }
};

struct CopyJob {
    std::string name;
    std::byte* dst{};
    size_t expected_bytes{};
};

struct CopyChunkTask {
    size_t job_idx{};
    size_t tensor_offset{};
    size_t chunk_bytes{};
    size_t shard{};
    size_t file_offset{};
    const q4::TensorView* tv{};
};

void push_hc_jobs(std::vector<CopyJob>& jobs,
                  const std::string& pfx,
                  const HcWeights& dst,
                  q4::Stream& zero_stream) {
    jobs.push_back({pfx + "hc_norm.weight",
                    reinterpret_cast<std::byte*>(dst.norm),
                    bf16_bytes(kHcDim)});
    jobs.push_back({pfx + "input_mix_weight_down.weight",
                    reinterpret_cast<std::byte*>(dst.packed_down_inject),
                    bf16_bytes(kHcRank * kHcDim)});
    jobs.push_back({pfx + "block_inject_weight.weight",
                    reinterpret_cast<std::byte*>(dst.packed_down_inject + kHcRank * kHcDim),
                    bf16_bytes(kHcInjectRows * kHcDim)});
    jobs.push_back({pfx + "input_mix_weight_up.weight",
                    reinterpret_cast<std::byte*>(dst.up),
                    bf16_bytes(kHcDim * kHcRank)});
    // Zero the 12 trailing padding rows in packed_down_inject ([260..271, 8192]).
    auto* pad_ptr = dst.packed_down_inject + (kHcRank + kHcInjectRows) * kHcDim;
    Q4_CHECK(cudaMemsetAsync(pad_ptr, 0, bf16_bytes(kHcPadRows * kHcDim), zero_stream));
}

template <class T>
T* pool_ptr(std::byte* base, size_t offset) noexcept {
    return reinterpret_cast<T*>(base + offset);
}

void run_parallel_tasks(size_t num_threads,
                        size_t task_count,
                        const std::function<void(size_t thread_id, size_t task_idx)>& fn) {
    if (task_count == 0) return;
    const size_t workers = std::max<size_t>(1, std::min(num_threads, task_count));
    std::atomic<size_t> next{0};
    std::mutex err_mu;
    std::exception_ptr first_err;

    auto worker = [&](size_t tid) {
        try {
            for (;;) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= task_count) break;
                fn(tid, idx);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (!first_err) first_err = std::current_exception();
        }
    };

    if (workers == 1) {
        worker(0);
    } else {
        struct ThreadJoinGuard {
            std::vector<std::thread>& threads;
            std::atomic<size_t>& next;
            size_t task_count;
            ~ThreadJoinGuard() noexcept {
                next.store(task_count, std::memory_order_relaxed);
                for (auto& th : threads) {
                    if (th.joinable()) th.join();
                }
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(workers);
        ThreadJoinGuard guard{threads, next, task_count};
        for (size_t t = 0; t < workers; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    if (first_err) std::rethrow_exception(first_err);
}

} // namespace

PleStagingBuffer::PleStagingBuffer(size_t max_tokens)
    : max_tokens_(max_tokens) {
    if (max_tokens_ == 0) {
        throw std::invalid_argument("PLE staging max_tokens must be positive");
    }
    if (max_tokens_ > std::numeric_limits<size_t>::max() / kPleEmbedDim) {
        throw std::overflow_error("PLE staging buffer size overflow");
    }
    const size_t total = max_tokens_ * kPleEmbedDim;
    host_raw_.allocate(total, cudaHostAllocDefault);
    device_raw_.allocate(total);
    ngram_ids_.resize(max_tokens_ * kPleHeads);
}

PleStagingBuffer::~PleStagingBuffer() = default;

size_t PleStagingBuffer::lookup_and_stage_async(const q4::PleTable& table,
                                                std::span<const int64_t> tokens,
                                                q4::PleTable::History prior,
                                                q4::PleTable::History& next_prior,
                                                cudaStream_t stream) {
    if (tokens.empty() || tokens.size() > max_tokens_) {
        throw std::invalid_argument("PLE staging token count out of bounds");
    }
    const size_t id_count = tokens.size() * kPleHeads;
    auto ids_view = std::span<int64_t>(ngram_ids_.data(), id_count);
    next_prior = table.ids(tokens, ids_view, prior);

    const size_t raw_bytes = tokens.size() * kPleEmbedDim;
    auto host_view = std::span<std::uint8_t>(host_raw_.get(), raw_bytes);
    const size_t physical_reads = table.lookup(ids_view, host_view);

    Q4_CHECK(cudaMemcpyAsync(device_raw_.get(), host_raw_.get(), raw_bytes,
                             cudaMemcpyHostToDevice, stream));
    return physical_reads;
}

EngineWeights::EngineWeights(const q4::Model& model, const LoadOptions& opts)
    : validation_((validate_load_options(opts),
                   validate_checkpoint_layout(model, opts.load_experts, /*check_ple_table=*/true))),
      budget_(calculate_weight_budget(opts)),
      layout_(plan_weight_pools(opts.load_experts, kArenaAlignment)),
      ple_table_(model),
      ple_staging_(opts.ple_max_staging_tokens) {

    dense_bf16_pool_.allocate(layout_.dense_bf16_bytes);
    if (opts.load_experts) {
        fp8_expert_pool_.allocate(layout_.fp8_expert_bytes);
        fp32_scale_pool_.allocate(layout_.fp32_scale_bytes);
    }
    if (opts.ple_table_on_gpu) {
        constexpr size_t kPleTableBytes = kPleShards * kPleRowsPerShard * kPleHeadWidth;
        static_assert(kPleTableBytes == 20480458752ULL,
                      "unexpected raw FP8 PLE table byte size");
        ple_table_gpu_.allocate(kPleTableBytes);
        if (opts.ple_max_staging_tokens > 0) {
            if (opts.ple_max_staging_tokens > std::numeric_limits<size_t>::max() / kPleHeads) {
                throw std::overflow_error("PLE staging ID buffer size overflow");
            }
            ple_ids_cap_ = opts.ple_max_staging_tokens * kPleHeads;
            ple_ids_dev_.allocate(ple_ids_cap_);
            ple_ids_host_.allocate(ple_ids_cap_, cudaHostAllocDefault);
        }
    }

    // Bind non-owning device pointers into our contiguous 256-byte-aligned pools.
    std::byte* const dense_base = dense_bf16_pool_.get();
    std::byte* const expert_base = fp8_expert_pool_.get();
    std::byte* const scale_base = fp32_scale_pool_.get();

    embed_tokens_ = pool_ptr<q4::BF16>(dense_base, layout_.embed_tokens);
    lm_head_ = pool_ptr<q4::BF16>(dense_base, layout_.lm_head);
    final_hc_.norm = pool_ptr<q4::BF16>(dense_base, layout_.final_hc.norm);
    final_hc_.down = pool_ptr<q4::BF16>(dense_base, layout_.final_hc.down);
    final_hc_.up = pool_ptr<q4::BF16>(dense_base, layout_.final_hc.up);

    ple_dense_.kv_proj = pool_ptr<q4::BF16>(dense_base, layout_.ple.kv_proj);
    ple_dense_.norm_key = pool_ptr<q4::BF16>(dense_base, layout_.ple.norm_key);
    ple_dense_.norm_query = pool_ptr<q4::BF16>(dense_base, layout_.ple.norm_query);
    ple_dense_.norm_conv = pool_ptr<q4::BF16>(dense_base, layout_.ple.norm_conv);
    ple_dense_.conv1d = pool_ptr<q4::BF16>(dense_base, layout_.ple.conv1d);
    ple_dense_.weight_scale = pool_ptr<q4::BF16>(dense_base, layout_.ple.weight_scale);
    ple_dense_.weight_scale_bits = ple_table_.scale_bits();

    for (size_t i = 0; i < kLayers; ++i) {
        const auto& lo = layout_.layers[i];
        auto& lw = layers_[i];
        lw.layer_index = i;
        lw.is_qsa = is_qsa_layer(i);

        lw.attn_hc = {
            pool_ptr<q4::BF16>(dense_base, lo.attn_hc.norm),
            pool_ptr<q4::BF16>(dense_base, lo.attn_hc.packed_down_inject),
            pool_ptr<q4::BF16>(dense_base, lo.attn_hc.up),
        };
        lw.mlp_hc = {
            pool_ptr<q4::BF16>(dense_base, lo.mlp_hc.norm),
            pool_ptr<q4::BF16>(dense_base, lo.mlp_hc.packed_down_inject),
            pool_ptr<q4::BF16>(dense_base, lo.mlp_hc.up),
        };

        if (lw.is_qsa) {
            lw.qsa = {
                pool_ptr<q4::BF16>(dense_base, lo.qsa.qkv_idx_proj),
                pool_ptr<q4::BF16>(dense_base, lo.qsa.o_proj),
                pool_ptr<q4::BF16>(dense_base, lo.qsa.q_norm),
                pool_ptr<q4::BF16>(dense_base, lo.qsa.k_norm),
                pool_ptr<q4::BF16>(dense_base, lo.qsa.indexer_q_norm),
                pool_ptr<q4::BF16>(dense_base, lo.qsa.indexer_k_norm),
            };
        } else {
            lw.gdn = {
                pool_ptr<q4::BF16>(dense_base, lo.gdn.in_proj_qkvz),
                pool_ptr<q4::BF16>(dense_base, lo.gdn.in_proj_ba),
                pool_ptr<q4::BF16>(dense_base, lo.gdn.out_proj),
                pool_ptr<q4::BF16>(dense_base, lo.gdn.conv1d),
                pool_ptr<q4::BF16>(dense_base, lo.gdn.a_log),
                pool_ptr<q4::BF16>(dense_base, lo.gdn.dt_bias),
                pool_ptr<q4::BF16>(dense_base, lo.gdn.norm),
                pool_ptr<q4::BF16>(dense_base, lo.gdn.in_proj_qkvzba),
            };
        }

        lw.mlp.router = pool_ptr<q4::BF16>(dense_base, lo.mlp.router);
        lw.mlp.shared_expert_gate =
            pool_ptr<q4::BF16>(dense_base, lo.mlp.shared_expert_gate);
        lw.mlp.shared_expert_gate_up =
            pool_ptr<q4::BF16>(dense_base, lo.mlp.shared_expert_gate_up);
        lw.mlp.shared_expert_down =
            pool_ptr<q4::BF16>(dense_base, lo.mlp.shared_expert_down);

        if (opts.load_experts) {
            lw.mlp.experts = {
                pool_ptr<std::uint8_t>(expert_base, lo.mlp.w13),
                pool_ptr<float>(scale_base, lo.mlp.w13_scale_inv),
                pool_ptr<std::uint8_t>(expert_base, lo.mlp.w2),
                pool_ptr<float>(scale_base, lo.mlp.w2_scale_inv),
            };
            layer_experts_[i] = lw.mlp.experts;
        }
    }

    ShardReader reader(model, opts.model_dir, opts.enable_readahead);
    q4::Stream init_stream;
    std::vector<CopyJob> jobs;
    jobs.reserve(900);

    jobs.push_back({"model.language_model.embed_tokens.weight",
                    reinterpret_cast<std::byte*>(embed_tokens_),
                    bf16_bytes(kVocab * kHidden)});
    jobs.push_back({"lm_head.weight",
                    reinterpret_cast<std::byte*>(lm_head_),
                    bf16_bytes(kVocab * kHidden)});
    jobs.push_back({"model.language_model.hyper_connection_mixer.hc_norm.weight",
                    reinterpret_cast<std::byte*>(final_hc_.norm),
                    bf16_bytes(kHcDim)});
    jobs.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                    reinterpret_cast<std::byte*>(final_hc_.down),
                    bf16_bytes(kHcRank * kHcDim)});
    jobs.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                    reinterpret_cast<std::byte*>(final_hc_.up),
                    bf16_bytes(kHcDim * kHcRank)});

    {
        const std::string ple_pfx = layer_prefix(kPleLayer) + "ple.";
        jobs.push_back({ple_pfx + "key_proj.weight",
                        reinterpret_cast<std::byte*>(ple_dense_.kv_proj),
                        bf16_bytes(kPleKeyRows * kHidden)});
        jobs.push_back({ple_pfx + "value_proj.weight",
                        reinterpret_cast<std::byte*>(ple_dense_.kv_proj + kPleKeyRows * kHidden),
                        bf16_bytes(kPleValueRows * kHidden)});
        jobs.push_back({ple_pfx + "norm_key.weight",
                        reinterpret_cast<std::byte*>(ple_dense_.norm_key),
                        bf16_bytes(kHcDim)});
        jobs.push_back({ple_pfx + "norm_query.weight",
                        reinterpret_cast<std::byte*>(ple_dense_.norm_query),
                        bf16_bytes(kHcDim)});
        jobs.push_back({ple_pfx + "norm_conv.weight",
                        reinterpret_cast<std::byte*>(ple_dense_.norm_conv),
                        bf16_bytes(kHcDim)});
        jobs.push_back({ple_pfx + "conv1d.weight",
                        reinterpret_cast<std::byte*>(ple_dense_.conv1d),
                        bf16_bytes(kHcDim * kPleConvK)});
        jobs.push_back({ple_pfx + "ple_embedding.ngram_embedding.weight_scale",
                        reinterpret_cast<std::byte*>(ple_dense_.weight_scale),
                        bf16_bytes(1)});
    }

    for (size_t i = 0; i < kLayers; ++i) {
        const std::string pfx = layer_prefix(i);
        const auto& lw = layers_[i];
        push_hc_jobs(jobs, pfx + "attn_hyper_connection.", lw.attn_hc, init_stream);
        push_hc_jobs(jobs, pfx + "mlp_hyper_connection.", lw.mlp_hc, init_stream);

        if (lw.is_qsa) {
            const std::string a = pfx + "self_attn.";
            size_t off = 0;
            jobs.push_back({a + "q_proj.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.qkv_idx_proj + off),
                            bf16_bytes(kQsaQRows * kHidden)});
            off += kQsaQRows * kHidden;
            jobs.push_back({a + "k_proj.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.qkv_idx_proj + off),
                            bf16_bytes(kQsaKRows * kHidden)});
            off += kQsaKRows * kHidden;
            jobs.push_back({a + "v_proj.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.qkv_idx_proj + off),
                            bf16_bytes(kQsaVRows * kHidden)});
            off += kQsaVRows * kHidden;
            jobs.push_back({a + "indexer.index_qk_proj.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.qkv_idx_proj + off),
                            bf16_bytes(kQsaIdxRows * kHidden)});
            jobs.push_back({a + "o_proj.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.o_proj),
                            bf16_bytes(kHidden * kQsaOCols)});
            jobs.push_back({a + "q_norm.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.q_norm),
                            bf16_bytes(kQsaHeadDim)});
            jobs.push_back({a + "k_norm.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.k_norm),
                            bf16_bytes(kQsaHeadDim)});
            jobs.push_back({a + "indexer.q_layernorm.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.indexer_q_norm),
                            bf16_bytes(kQsaIdxHeadDim)});
            jobs.push_back({a + "indexer.k_layernorm.weight",
                            reinterpret_cast<std::byte*>(lw.qsa.indexer_k_norm),
                            bf16_bytes(kQsaIdxHeadDim)});
        } else {
            const std::string a = pfx + "linear_attn.";
            jobs.push_back({a + "in_proj_qkv.weight",
                            reinterpret_cast<std::byte*>(lw.gdn.in_proj_qkvz),
                            bf16_bytes(kGdnQkvRows * kHidden)});
            jobs.push_back({a + "in_proj_z.weight",
                            reinterpret_cast<std::byte*>(lw.gdn.in_proj_qkvz + kGdnQkvRows * kHidden),
                            bf16_bytes(kGdnZRows * kHidden)});
            jobs.push_back({a + "in_proj_b.weight",
                            reinterpret_cast<std::byte*>(lw.gdn.in_proj_ba),
                            bf16_bytes(kGdnHeads * kHidden)});
            jobs.push_back({a + "in_proj_a.weight",
                            reinterpret_cast<std::byte*>(lw.gdn.in_proj_ba + kGdnHeads * kHidden),
                            bf16_bytes(kGdnHeads * kHidden)});
            jobs.push_back({a + "out_proj.weight",
                            reinterpret_cast<std::byte*>(lw.gdn.out_proj),
                            bf16_bytes(kHidden * kGdnOutCols)});
            jobs.push_back({a + "conv1d.weight",
                            reinterpret_cast<std::byte*>(lw.gdn.conv1d),
                            bf16_bytes(kGdnQkvRows * kGdnConvK)});
            jobs.push_back({a + "A_log",
                            reinterpret_cast<std::byte*>(lw.gdn.a_log),
                            bf16_bytes(kGdnHeads)});
            jobs.push_back({a + "dt_bias",
                            reinterpret_cast<std::byte*>(lw.gdn.dt_bias),
                            bf16_bytes(kGdnHeads)});
            jobs.push_back({a + "norm.weight",
                            reinterpret_cast<std::byte*>(lw.gdn.norm),
                            bf16_bytes(kGdnHeadDim)});
        }

        const std::string m = pfx + "mlp.";
        jobs.push_back({m + "gate.weight",
                        reinterpret_cast<std::byte*>(lw.mlp.router),
                        bf16_bytes(kExperts * kHidden)});
        jobs.push_back({m + "shared_expert_gate.weight",
                        reinterpret_cast<std::byte*>(lw.mlp.shared_expert_gate),
                        bf16_bytes(kHidden)});
        jobs.push_back({m + "shared_expert.gate_proj.weight",
                        reinterpret_cast<std::byte*>(lw.mlp.shared_expert_gate_up),
                        bf16_bytes(kExpertIntermediate * kHidden)});
        jobs.push_back({m + "shared_expert.up_proj.weight",
                        reinterpret_cast<std::byte*>(
                            lw.mlp.shared_expert_gate_up + kExpertIntermediate * kHidden),
                        bf16_bytes(kExpertIntermediate * kHidden)});
        jobs.push_back({m + "shared_expert.down_proj.weight",
                        reinterpret_cast<std::byte*>(lw.mlp.shared_expert_down),
                        bf16_bytes(kHidden * kExpertIntermediate)});
    }

    // Complete padding memsets before parallel H2D uploads.
    init_stream.wait();

    const auto tuning = loader_tuning_from_env();
    StartupTimer transfer_timer;
    const size_t workers = tuning.threads ? tuning.threads : std::max<size_t>(1, opts.num_threads);
    const size_t streams = tuning.streams ? std::min(tuning.streams, workers) : workers;
    constexpr size_t kMatBytes = q4::Expert::matrix; // 1 MiB
    constexpr size_t kExpertBytes = 3u * kMatBytes;  // 3 MiB
    constexpr size_t kScaleElems = q4::Expert::groups; // 64 floats
    constexpr size_t kScaleBytes = kScaleElems * sizeof(float); // 256 B
    constexpr size_t kLayerScaleBytes = kExperts * 3u * kScaleBytes; // 192 KiB

    const size_t min_staging = opts.load_experts
        ? std::max<size_t>(kExpertBytes, kLayerScaleBytes)
        : size_t(4096);
    const size_t staging_bytes = std::max(
        tuning.chunk_bytes ? tuning.chunk_bytes : opts.io_chunk_bytes, min_staging);
    const size_t ahead_count = tuning.readahead_bytes
        ? std::max<size_t>(1, tuning.readahead_bytes / staging_bytes) : 2u;

    std::vector<std::unique_ptr<RingBufferedWorker>> io_workers;
    io_workers.reserve(workers);
    for (size_t t = 0; t < workers; ++t) {
        // Every reader owns its staging slots and events, even when streams are shared.
        auto stream = t < streams ? std::make_shared<q4::Stream>() : io_workers[t % streams]->stream;
        io_workers.push_back(std::make_unique<RingBufferedWorker>(
            staging_bytes, opts.enable_readahead, std::move(stream)));
    }

    // 第一步：按分片磁盘偏移排序、切分大块并合并上传 BF16 稠密权重。
    {
        std::vector<CopyChunkTask> dense_chunks;
        dense_chunks.reserve(jobs.size() + 256);
        for (size_t j = 0; j < jobs.size(); ++j) {
            const auto& tv = model.at(jobs[j].name);
            if (tv.bytes != jobs[j].expected_bytes) {
                throw std::runtime_error("tensor byte mismatch during load: " + jobs[j].name);
            }
            reader.verify_shard_with_sample(jobs[j].name, tv);
            for (size_t off = 0; off < tv.bytes; off += staging_bytes) {
                const size_t chunk = std::min(tv.bytes - off, staging_bytes);
                dense_chunks.push_back({j, off, chunk, tv.shard, tv.offset + off, &tv});
            }
        }
        std::sort(dense_chunks.begin(), dense_chunks.end(),
                  [](const CopyChunkTask& a, const CopyChunkTask& b) {
                      if (a.shard != b.shard) return a.shard < b.shard;
                      return a.file_offset < b.file_offset;
                  });

        const bool use_nt = !opts.validate_dense_bf16;
        run_parallel_tasks(workers, dense_chunks.size(), [&](size_t tid, size_t idx) {
            const auto& task = dense_chunks[idx];
            const auto& job = jobs[task.job_idx];
            auto& worker = *io_workers[tid];

            // Issue read-ahead a few chunks ahead in sequential shard order.
            if (idx + ahead_count < dense_chunks.size()) {
                const auto& ahead = dense_chunks[idx + ahead_count];
                reader.advise_willneed(ahead.shard, ahead.file_offset, ahead.chunk_bytes);
            }

            std::byte* host_buf = nullptr;
            if (task.chunk_bytes <= staging_bytes / 2u) {
                host_buf = worker.reserve_coalesced(task.chunk_bytes);
            } else {
                host_buf = worker.acquire_fresh_slot();
                worker.mark_slot_used(task.chunk_bytes);
            }

            reader.read_slice(job.name, *task.tv, task.tensor_offset,
                              std::span<std::byte>(host_buf, task.chunk_bytes), use_nt);
            if (opts.validate_dense_bf16) {
                validate_bf16_finite_or_throw(
                    std::span<const uint16_t>(
                        reinterpret_cast<const uint16_t*>(host_buf),
                        task.chunk_bytes / sizeof(uint16_t)),
                    job.name);
            }
            Q4_CHECK(cudaMemcpyAsync(job.dst + task.tensor_offset, host_buf,
                                     task.chunk_bytes, cudaMemcpyHostToDevice,
                                     worker.cuda_stream()));
            if (task.chunk_bytes > staging_bytes / 2u) {
                worker.commit_and_advance();
            }
        });
        // 提交剩余已合并打包的小稠密张量（无需完全等待队列排空）。
        for (auto& w : io_workers) w->commit_and_advance();
    }

    // 第二步：并行加载全部 40 层 × 256 个原生 FP8 路由专家及其 FP32 缩放因子。
    // 先按磁盘顺序读取每层所有专家的缩放因子（down、gate、up），
    // 通过 SIMD 校验为合法 FP32，每层只发 2 次 DMA 传输；
    // 再按磁盘顺序分批打包连续 K 个专家的权重进临时缓冲，
    // 每批只发 2 次大块连续 DMA 传输。
    // 逐字节原样拷贝，不做任何 8 位指数重编码或数值修改。
    if (opts.load_experts) {
        struct LayerScaleTask {
            size_t layer_idx;
            size_t shard;
            size_t file_offset;
        };
        std::vector<LayerScaleTask> scale_tasks;
        scale_tasks.reserve(kLayers);
        for (size_t l = 0; l < kLayers; ++l) {
            const std::string probe = q4::expert_name(static_cast<int>(l), 0, 2) + "_scale_inv";
            const auto& tv = model.at(probe);
            reader.verify_shard_with_sample(probe, tv);
            scale_tasks.push_back({l, tv.shard, tv.offset});
        }
        std::sort(scale_tasks.begin(), scale_tasks.end(),
                  [](const LayerScaleTask& a, const LayerScaleTask& b) {
                      if (a.shard != b.shard) return a.shard < b.shard;
                      return a.file_offset < b.file_offset;
                  });

        run_parallel_tasks(workers, scale_tasks.size(), [&](size_t tid, size_t idx) {
            const auto& stask = scale_tasks[idx];
            const size_t layer_idx = stask.layer_idx;
            const auto& eg = layer_experts_[layer_idx];
            auto& worker = *io_workers[tid];

            if (idx + ahead_count < scale_tasks.size()) {
                const auto& ahead = scale_tasks[idx + ahead_count];
                reader.advise_willneed(ahead.shard, ahead.file_offset, kLayerScaleBytes);
            }

            std::byte* host_base = worker.reserve_coalesced(kLayerScaleBytes);
            constexpr size_t kW13LayerScaleBytes = kExperts * 2u * kScaleBytes; // 128 KiB
            constexpr size_t kW2LayerScaleBytes = kExperts * kScaleBytes;       // 64 KiB
            std::byte* host_s13 = host_base;
            std::byte* host_s2 = host_base + kW13LayerScaleBytes;

            const std::string layer_exp_pfx = layer_prefix(layer_idx) + "mlp.experts.";
            std::string key;
            key.reserve(layer_exp_pfx.size() + 36u);
            for (size_t e = 0; e < kExperts; ++e) {
                const std::string e_str = std::to_string(e);
                // Disk order: down, gate, up.
                key.assign(layer_exp_pfx);
                key.append(e_str);
                key.append(".down_proj.weight_scale_inv");
                reader.read_slice(key, model.at(key), 0,
                                  std::span<std::byte>(host_s2 + e * kScaleBytes, kScaleBytes),
                                  /*use_nontemporal=*/false);

                key.assign(layer_exp_pfx);
                key.append(e_str);
                key.append(".gate_proj.weight_scale_inv");
                reader.read_slice(key, model.at(key), 0,
                                  std::span<std::byte>(host_s13 + e * 2u * kScaleBytes, kScaleBytes),
                                  /*use_nontemporal=*/false);

                key.assign(layer_exp_pfx);
                key.append(e_str);
                key.append(".up_proj.weight_scale_inv");
                reader.read_slice(key, model.at(key), 0,
                                  std::span<std::byte>(host_s13 + e * 2u * kScaleBytes + kScaleBytes, kScaleBytes),
                                  /*use_nontemporal=*/false);
            }

            if (opts.validate_scales) {
                const std::string layer_tag = "layer." + std::to_string(layer_idx) + ".mlp.experts.scale_inv";
                validate_fp32_scales_or_throw(
                    std::span<const float>(reinterpret_cast<const float*>(host_s13),
                                           kExpertW13ScaleLayerElems),
                    layer_tag + ".w13",
                    /*require_positive=*/true);
                validate_fp32_scales_or_throw(
                    std::span<const float>(reinterpret_cast<const float*>(host_s2),
                                           kExpertW2ScaleLayerElems),
                    layer_tag + ".w2",
                    /*require_positive=*/true);
            }

            Q4_CHECK(cudaMemcpyAsync(eg.w13_scale_inv, host_s13, kW13LayerScaleBytes,
                                     cudaMemcpyHostToDevice, worker.cuda_stream()));
            Q4_CHECK(cudaMemcpyAsync(eg.w2_scale_inv, host_s2, kW2LayerScaleBytes,
                                     cudaMemcpyHostToDevice, worker.cuda_stream()));
        });
        for (auto& w : io_workers) w->commit_and_advance();

        // 分批按磁盘顺序流式加载 FP8 专家权重。
        const size_t batch_k = std::max<size_t>(1u, staging_bytes / kExpertBytes);
        struct ExpertBatchTask {
            size_t layer_idx;
            size_t exp_start;
            size_t exp_count;
            size_t shard;
            size_t file_offset;
        };
        std::vector<ExpertBatchTask> weight_tasks;
        weight_tasks.reserve(kLayers * ((kExperts + batch_k - 1u) / batch_k));
        for (size_t l = 0; l < kLayers; ++l) {
            for (size_t e = 0; e < kExperts; e += batch_k) {
                const size_t cnt = std::min(batch_k, kExperts - e);
                const std::string probe = q4::expert_name(static_cast<int>(l), static_cast<int>(e), 2);
                const auto& tv = model.at(probe);
                reader.verify_shard_with_sample(probe, tv);
                weight_tasks.push_back({l, e, cnt, tv.shard, tv.offset});
            }
        }
        std::sort(weight_tasks.begin(), weight_tasks.end(),
                  [](const ExpertBatchTask& a, const ExpertBatchTask& b) {
                      if (a.shard != b.shard) return a.shard < b.shard;
                      return a.file_offset < b.file_offset;
                  });

        run_parallel_tasks(workers, weight_tasks.size(), [&](size_t tid, size_t idx) {
            const auto& bt = weight_tasks[idx];
            const auto& eg = layer_experts_[bt.layer_idx];
            auto& worker = *io_workers[tid];

            if (idx + ahead_count < weight_tasks.size()) {
                const auto& ahead = weight_tasks[idx + ahead_count];
                reader.advise_willneed(ahead.shard, ahead.file_offset,
                                       ahead.exp_count * kExpertBytes);
            }

            std::byte* host_base = worker.acquire_fresh_slot();
            const size_t w13_bytes = bt.exp_count * 2u * kMatBytes;
            const size_t w2_bytes = bt.exp_count * kMatBytes;
            std::byte* host_w13 = host_base;
            std::byte* host_w2 = host_base + w13_bytes;

            const std::string layer_exp_pfx = layer_prefix(bt.layer_idx) + "mlp.experts.";
            std::string key;
            key.reserve(layer_exp_pfx.size() + 28u);

            for (size_t j = 0; j < bt.exp_count; ++j) {
                const std::string e_str = std::to_string(bt.exp_start + j);
                // Disk order: down, gate, up (strictly forward monotonic within shard).
                key.assign(layer_exp_pfx);
                key.append(e_str);
                key.append(".down_proj.weight");
                reader.read_slice(key, model.at(key), 0,
                                  std::span<std::byte>(host_w2 + j * kMatBytes, kMatBytes),
                                  /*use_nontemporal=*/true);

                key.assign(layer_exp_pfx);
                key.append(e_str);
                key.append(".gate_proj.weight");
                reader.read_slice(key, model.at(key), 0,
                                  std::span<std::byte>(host_w13 + j * 2u * kMatBytes, kMatBytes),
                                  /*use_nontemporal=*/true);

                key.assign(layer_exp_pfx);
                key.append(e_str);
                key.append(".up_proj.weight");
                reader.read_slice(key, model.at(key), 0,
                                  std::span<std::byte>(host_w13 + j * 2u * kMatBytes + kMatBytes, kMatBytes),
                                  /*use_nontemporal=*/true);
            }

            auto* dst_w13 = eg.w13 + bt.exp_start * kExpertW13PerExpertBytes;
            auto* dst_w2 = eg.w2 + bt.exp_start * kExpertW2PerExpertBytes;
            Q4_CHECK(cudaMemcpyAsync(dst_w13, host_w13, w13_bytes,
                                     cudaMemcpyHostToDevice, worker.cuda_stream()));
            Q4_CHECK(cudaMemcpyAsync(dst_w2, host_w2, w2_bytes,
                                     cudaMemcpyHostToDevice, worker.cuda_stream()));
            worker.mark_slot_used(w13_bytes + w2_bytes);
            worker.commit_and_advance();
        });
    }

    // 第三步（可选）：按分片排序并切分大块，通过环形传输工作线程将全部 128 个原始 FP8 查表分片原样加载到显存（不做任何 8 位指数重编码）。
    if (opts.ple_table_on_gpu) {
        constexpr size_t kPleShardBytes = kPleRowsPerShard * kPleHeadWidth;
        const std::string shard_pfx =
            layer_prefix(kPleLayer) + "ple.ple_embedding.ngram_embedding.shard_";
        std::vector<std::string> shard_names(kPleShards);
        std::vector<CopyChunkTask> ple_chunks;
        ple_chunks.reserve(kPleShards * ((kPleShardBytes + staging_bytes - 1u) / staging_bytes));
        for (size_t s = 0; s < kPleShards; ++s) {
            shard_names[s] = shard_pfx + std::to_string(s) + ".weight";
            const auto& tv = model.at(shard_names[s]);
            if (tv.bytes != kPleShardBytes) {
                throw std::runtime_error("PLE shard byte mismatch during load: " + shard_names[s]);
            }
            reader.verify_shard_with_sample(shard_names[s], tv);
            for (size_t off = 0; off < kPleShardBytes; off += staging_bytes) {
                const size_t chunk = std::min(kPleShardBytes - off, staging_bytes);
                ple_chunks.push_back({s, off, chunk, tv.shard, tv.offset + off, &tv});
            }
        }
        std::sort(ple_chunks.begin(), ple_chunks.end(),
                  [](const CopyChunkTask& a, const CopyChunkTask& b) {
                      if (a.shard != b.shard) return a.shard < b.shard;
                      return a.file_offset < b.file_offset;
                  });

        run_parallel_tasks(workers, ple_chunks.size(), [&](size_t tid, size_t idx) {
            const auto& task = ple_chunks[idx];
            auto& worker = *io_workers[tid];

            if (idx + ahead_count < ple_chunks.size()) {
                const auto& ahead = ple_chunks[idx + ahead_count];
                reader.advise_willneed(ahead.shard, ahead.file_offset, ahead.chunk_bytes);
            }

            std::byte* host_buf = worker.acquire_fresh_slot();
            reader.read_slice(shard_names[task.job_idx], *task.tv, task.tensor_offset,
                              std::span<std::byte>(host_buf, task.chunk_bytes),
                              /*use_nontemporal=*/true);
            std::byte* dst = reinterpret_cast<std::byte*>(
                ple_table_gpu_.get() + task.job_idx * kPleShardBytes + task.tensor_offset);
            Q4_CHECK(cudaMemcpyAsync(dst, host_buf, task.chunk_bytes,
                                     cudaMemcpyHostToDevice, worker.cuda_stream()));
            worker.mark_slot_used(task.chunk_bytes);
            worker.commit_and_advance();
        });
    }

    // 统一等待全部异步主机到显存传输完成。
    for (auto& w : io_workers) w->flush();
    if (tuning.profile) {
        std::fprintf(stderr,
                     "Qwen4 weight transfer threads=%zu streams=%zu staging_bytes=%zu "
                     "readahead_tasks=%zu elapsed_ms=%.1f\n",
                     workers, streams, staging_bytes, ahead_count, transfer_timer.elapsed_ms());
    }
}

void EngineWeights::stage_ple_ids_gpu_async(std::span<const int64_t> ids, cudaStream_t stream) {
    if (!ple_table_on_gpu()) {
        throw std::logic_error("stage_ple_ids_gpu_async requires ple_table_on_gpu=true");
    }
    if (ids.empty() || ids.size() > ple_ids_cap_ || (ids.size() % kPleHeads) != 0) {
        throw std::invalid_argument("PLE GPU gather ID count out of bounds or unaligned");
    }
    if (ids.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("PLE GPU gather row count exceeds int32 range");
    }
    const size_t id_bytes = ids.size() * sizeof(int64_t);
    std::memcpy(ple_ids_host_.get(), ids.data(), id_bytes);
    Q4_CHECK(cudaMemcpyAsync(ple_ids_dev_.get(), ple_ids_host_.get(), id_bytes,
                             cudaMemcpyHostToDevice, stream));
    const int num_rows = static_cast<int>(ids.size());
    constexpr int kWarpsPerBlock = 4;
    const int blocks = (num_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    ple_gpu_gather_rows_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        ple_table_gpu_.get(), ple_ids_dev_.get(), ple_staging_.device_raw(), num_rows);
    Q4_CHECK_CUDA_LAUNCH();
}

EngineWeights::~EngineWeights() = default;

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
