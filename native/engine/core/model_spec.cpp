#include "engine/core/model_spec.hpp"
#include "engine/core/json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace q4::engine {

namespace {

constexpr unsigned char ascii_tolower(unsigned char c) noexcept {
    return (c >= static_cast<unsigned char>('A') && c <= static_cast<unsigned char>('Z'))
               ? static_cast<unsigned char>(c + ('a' - 'A'))
               : c;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_tolower(static_cast<unsigned char>(a[i])) !=
            ascii_tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool read_text_file(const std::filesystem::path& path, std::string& out, std::string* error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error != nullptr) {
            *error = "failed to open file: " + path.string();
        }
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        if (error != nullptr) {
            *error = "failed to read file: " + path.string();
        }
        return false;
    }
    out = oss.str();
    return true;
}

void dedup_append_eos(std::vector<int32_t>& eos, int32_t tok) {
    if (tok < 0) return;
    if (std::find(eos.begin(), eos.end(), tok) == eos.end()) {
        eos.push_back(tok);
    }
}

bool get_size_field(const json::Value& obj, std::string_view key, size_t& out) noexcept {
    const json::Value* v = obj.find(key);
    if (v == nullptr) return false;
    if (const int64_t* iv = v->as_int()) {
        if (*iv < 0) return false;
        out = static_cast<size_t>(*iv);
        return true;
    }
    const double* d = v->as_double();
    if (d == nullptr || !std::isfinite(*d) || *d < 0.0) return false;
    if (*d >= 18446744073709551616.0) return false;
    if (*d <= 9223372036854774784.0) {
        out = static_cast<size_t>(std::llround(*d));
    } else {
        out = static_cast<size_t>(std::round(*d));
    }
    return true;
}

bool get_i32_field(const json::Value& obj, std::string_view key, int32_t& out) noexcept {
    const json::Value* v = obj.find(key);
    if (v == nullptr) return false;
    if (const int64_t* iv = v->as_int()) {
        if (*iv < std::numeric_limits<int32_t>::min() ||
            *iv > std::numeric_limits<int32_t>::max()) {
            return false;
        }
        out = static_cast<int32_t>(*iv);
        return true;
    }
    const double* d = v->as_double();
    if (d == nullptr || !std::isfinite(*d)) return false;
    if (*d < static_cast<double>(std::numeric_limits<int32_t>::min()) - 0.5 ||
        *d > static_cast<double>(std::numeric_limits<int32_t>::max()) + 0.5) {
        return false;
    }
    const long long ll = std::llround(*d);
    if (ll < std::numeric_limits<int32_t>::min() || ll > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(ll);
    return true;
}

bool get_string_field(const json::Value& obj, std::string_view key, std::string& out) {
    const json::Value* v = obj.find(key);
    if (v == nullptr) return false;
    const std::string* s = v->as_string();
    if (s == nullptr) return false;
    out = *s;
    return true;
}

bool get_bool_field(const json::Value& obj, std::string_view key, bool& out) noexcept {
    const json::Value* v = obj.find(key);
    if (v == nullptr) return false;
    const bool* b = v->as_bool();
    if (b == nullptr) return false;
    out = *b;
    return true;
}

bool get_double_field(const json::Value& obj, std::string_view key, double& out) noexcept {
    const json::Value* v = obj.find(key);
    if (v == nullptr) return false;
    const auto d = v->to_double();
    if (!d.has_value() || !std::isfinite(*d)) return false;
    out = *d;
    return true;
}

bool get_size_array_field(const json::Value& obj,
                          std::string_view key,
                          std::vector<size_t>& out) {
    const json::Value* v = obj.find(key);
    if (v == nullptr) return false;
    const auto* arr = v->as_array();
    if (arr == nullptr) return false;
    std::vector<size_t> parsed;
    parsed.reserve(arr->size());
    for (const auto& elem : *arr) {
        if (const int64_t* iv = elem.as_int()) {
            if (*iv < 0) continue;
            parsed.push_back(static_cast<size_t>(*iv));
        } else if (const double* d = elem.as_double();
                   d != nullptr && std::isfinite(*d) && *d >= 0.0) {
            parsed.push_back(static_cast<size_t>(std::llround(*d)));
        }
    }
    out = std::move(parsed);
    return true;
}

bool extract_nonneg_i32(const json::Value& v, int32_t& out) noexcept {
    if (const int64_t* iv = v.as_int()) {
        if (*iv < 0 || *iv > std::numeric_limits<int32_t>::max()) return false;
        out = static_cast<int32_t>(*iv);
        return true;
    }
    if (const double* d = v.as_double(); d != nullptr && std::isfinite(*d)) {
        if (*d < -0.5 || *d > static_cast<double>(std::numeric_limits<int32_t>::max()) + 0.5) {
            return false;
        }
        const long long ll = std::llround(*d);
        if (ll >= 0 && ll <= std::numeric_limits<int32_t>::max()) {
            out = static_cast<int32_t>(ll);
            return true;
        }
    }
    return false;
}

void extract_eos_token_ids(const json::Value& obj, std::vector<int32_t>& out, bool clear_first) {
    const json::Value* v = obj.find("eos_token_id");
    if (v == nullptr) return;
    int32_t single_id = -1;
    if (extract_nonneg_i32(*v, single_id)) {
        if (clear_first) out.clear();
        dedup_append_eos(out, single_id);
    } else if (const auto* arr = v->as_array()) {
        std::vector<int32_t> parsed;
        for (const auto& elem : *arr) {
            int32_t id = -1;
            if (extract_nonneg_i32(elem, id)) {
                dedup_append_eos(parsed, id);
            }
        }
        if (!parsed.empty()) {
            if (clear_first) {
                out = std::move(parsed);
            } else {
                for (int32_t id : parsed) dedup_append_eos(out, id);
            }
        }
    }
}

void derive_session_geometry(ModelSpec& spec) noexcept {
    constexpr size_t kPurePageTokens = 256;
    const size_t max_ctx = spec.max_position_embeddings > 0 ? spec.max_position_embeddings : 131072;
    switch (spec.arch) {
        case ModelArchitecture::Qwen4Moe:
            spec.session_geometry = SessionGeometrySpec::qwen4_default(max_ctx);
            break;
        case ModelArchitecture::MuseGlimmer: {
            const size_t global_layers =
                spec.num_global_attention_layers > 0 ? spec.num_global_attention_layers : 13;
            const size_t kv_heads = spec.num_key_value_heads > 0 ? spec.num_key_value_heads : 2;
            const size_t hdim = spec.head_dim > 0 ? spec.head_dim : 128;
            const size_t page_bytes = kPurePageTokens * global_layers * 2u * kv_heads * hdim * 2u;
            spec.session_geometry = SessionGeometrySpec::pure_attention(
                kPurePageTokens, page_bytes, max_ctx);
            if (spec.estimated_weight_vram_bytes == 0) {
                if (spec.num_hidden_layers == 52 && spec.hidden_size == 6656 &&
                    spec.intermediate_size == 19968 && spec.vocab_size == 202048) {
                    spec.estimated_weight_vram_bytes = 15670316280ULL;
                } else {
                    const size_t embed = spec.vocab_size * spec.hidden_size;
                    const size_t attn = spec.num_hidden_layers * spec.hidden_size *
                                        ((2u * spec.num_attention_heads + 2u * kv_heads) * hdim +
                                         spec.num_attention_heads * hdim);
                    const size_t mlp = spec.num_hidden_layers * 3u * spec.hidden_size *
                                       spec.intermediate_size;
                    // Approximate NVFP4 (~0.5625 bytes/param including FP8 block scales).
                    spec.estimated_weight_vram_bytes =
                        static_cast<size_t>(static_cast<double>(2u * embed + attn + mlp) * 0.5625);
                }
            }
            break;
        }
        case ModelArchitecture::Hy41Flash: {
            const size_t global_layers =
                spec.num_global_attention_layers > 0 ? spec.num_global_attention_layers : 12;
            const size_t kv_dim =
                (spec.mla.kv_lora_rank + spec.mla.qk_rope_head_dim) > 0
                    ? (spec.mla.kv_lora_rank + spec.mla.qk_rope_head_dim)
                    : 576u;
            // 每 256 个 token 一页，BF16 压缩 MLA KV 缓存（576 维 * 2 字节 * 全局稀疏层数）。
            const size_t page_bytes = kPurePageTokens * global_layers * kv_dim * 2u;
            spec.session_geometry = SessionGeometrySpec::pure_attention(
                kPurePageTokens, page_bytes, max_ctx);
            if (spec.estimated_weight_vram_bytes == 0) {
                // Hy4.1-flash-INT4 常驻 GPU 权重约 82.6 GiB（Engram 大表留驻主机内存映射）。
                spec.estimated_weight_vram_bytes = 88691073024ULL;
            }
            break;
        }
        case ModelArchitecture::GptOss: {
            const size_t fallback_global =
                spec.num_hidden_layers >= 2 ? (spec.num_hidden_layers / 2u)
                                            : (spec.num_hidden_layers > 0 ? 1u : 18u);
            const size_t global_layers =
                spec.num_global_attention_layers > 0 ? spec.num_global_attention_layers
                                                     : fallback_global;
            const size_t kv_heads = spec.num_key_value_heads > 0 ? spec.num_key_value_heads : 8u;
            const size_t hdim = spec.head_dim > 0 ? spec.head_dim : 64u;
            // BF16 full-attention KV cache per 256-token page (9,437,184 B for 120B).
            const size_t page_bytes = kPurePageTokens * global_layers * 2u * kv_heads * hdim * 2u;
            spec.session_geometry = SessionGeometrySpec::pure_attention(
                kPurePageTokens, page_bytes, max_ctx);
            if (spec.estimated_weight_vram_bytes == 0) {
                const size_t moe_inter = spec.moe.moe_intermediate_size > 0
                                             ? spec.moe.moe_intermediate_size
                                             : spec.intermediate_size;
                if (spec.num_hidden_layers == 36 && spec.moe.n_routed_experts == 128 &&
                    spec.hidden_size == 2880 && spec.intermediate_size == 2880 &&
                    spec.vocab_size == 201088) {
                    spec.estimated_weight_vram_bytes = 65248815744ULL;
                } else {
                    const size_t num_layers =
                        spec.num_hidden_layers > 0 ? spec.num_hidden_layers : 36u;
                    const size_t attn_heads =
                        spec.num_attention_heads > 0 ? spec.num_attention_heads : 64u;
                    const size_t num_experts =
                        spec.moe.n_routed_experts > 0 ? spec.moe.n_routed_experts : 1u;
                    // Embeddings, lm_head, attention, routers, and MoE biases are stored in BF16;
                    // routed expert projections use MXFP4 (0.5 bytes/weight + 1 scale byte / 32).
                    const size_t bf16_embed = 2u * spec.vocab_size * spec.hidden_size * 2u;
                    const size_t bf16_attn =
                        num_layers * spec.hidden_size * (2u * attn_heads + 2u * kv_heads) * hdim *
                        2u;
                    const size_t bf16_router = num_layers * spec.hidden_size * num_experts * 2u;
                    const size_t bf16_moe_bias =
                        num_layers * num_experts * (2u * moe_inter + spec.hidden_size) * 2u;
                    const double mxfp4_moe =
                        static_cast<double>(num_layers) * static_cast<double>(num_experts) * 3.0 *
                        static_cast<double>(spec.hidden_size) * static_cast<double>(moe_inter) *
                        (17.0 / 32.0);
                    spec.estimated_weight_vram_bytes =
                        bf16_embed + bf16_attn + bf16_router + bf16_moe_bias +
                        static_cast<size_t>(mxfp4_moe);
                }
            }
            break;
        }
        case ModelArchitecture::GenericDense:
        case ModelArchitecture::GenericMoe:
        case ModelArchitecture::Unknown: {
            const size_t kv_layers = spec.num_hidden_layers > 0 ? spec.num_hidden_layers : 1;
            const size_t kv_heads = spec.num_key_value_heads > 0 ? spec.num_key_value_heads : 1;
            const size_t hdim = spec.head_dim > 0 ? spec.head_dim : 128;
            const size_t page_bytes = kPurePageTokens * kv_layers * 2u * kv_heads * hdim * 2u;
            spec.session_geometry = SessionGeometrySpec::pure_attention(
                kPurePageTokens, page_bytes, max_ctx);
            if (spec.estimated_weight_vram_bytes == 0) {
                const size_t embed = spec.vocab_size * spec.hidden_size;
                const size_t attn = kv_layers * spec.hidden_size *
                                    (2u * spec.num_attention_heads + 2u * kv_heads) * hdim;
                const size_t mlp = kv_layers * 3u * spec.hidden_size * spec.intermediate_size;
                spec.estimated_weight_vram_bytes = (2u * embed + attn + mlp) * 2u; // BF16 estimate
            }
            break;
        }
    }
}

void apply_architecture_override(ModelSpec& spec, ModelArchitecture arch) {
    if (arch == ModelArchitecture::Unknown) return;
    spec.arch = arch;
    if (arch == ModelArchitecture::Qwen4Moe) {
        spec.model_type = "qwen4_moe";
        if (spec.architecture_class.empty()) {
            spec.architecture_class = "Qwen4MoeForConditionalGeneration";
        }
    } else if (arch == ModelArchitecture::MuseGlimmer) {
        spec.model_type = "muse_glimmer";
        if (spec.architecture_class.empty()) {
            spec.architecture_class = "MuseGlimmerForConditionalGeneration";
        }
    } else if (arch == ModelArchitecture::Hy41Flash) {
        spec.model_type = "hy_v4_flash";
        if (spec.architecture_class.empty()) {
            spec.architecture_class = "HYV4FlashForConditionalGeneration";
        }
    } else if (arch == ModelArchitecture::GptOss) {
        spec.model_type = "gpt_oss";
        if (spec.architecture_class.empty()) {
            spec.architecture_class = "GptOssForCausalLM";
        }
    } else if (arch == ModelArchitecture::GenericDense) {
        if (spec.model_type.empty() || spec.model_type == "qwen4_moe") {
            spec.model_type = "generic_dense";
        }
    } else if (arch == ModelArchitecture::GenericMoe) {
        if (spec.model_type.empty() || spec.model_type == "qwen4_moe") {
            spec.model_type = "generic_moe";
        }
    }
    derive_session_geometry(spec);
}

} // namespace

std::string_view model_architecture_name(ModelArchitecture arch) noexcept {
    switch (arch) {
        case ModelArchitecture::Qwen4Moe: return "qwen4_moe";
        case ModelArchitecture::MuseGlimmer: return "muse_glimmer";
        case ModelArchitecture::Hy41Flash: return "hy_v4_flash";
        case ModelArchitecture::GptOss: return "gpt_oss";
        case ModelArchitecture::GenericDense: return "generic_dense";
        case ModelArchitecture::GenericMoe: return "generic_moe";
        case ModelArchitecture::Unknown: return "unknown";
    }
    return "unknown";
}

ModelArchitecture parse_model_architecture(std::string_view name) noexcept {
    if (ascii_iequals(name, "qwen4_moe") ||
        ascii_iequals(name, "qwen4_moe_text") ||
        ascii_iequals(name, "qwen4") ||
        ascii_iequals(name, "qwen4moeforconditionalgeneration") ||
        ascii_iequals(name, "qwen4moeforcausallm")) {
        return ModelArchitecture::Qwen4Moe;
    }
    if (ascii_iequals(name, "muse_glimmer") ||
        ascii_iequals(name, "muse_glimmer_text") ||
        ascii_iequals(name, "museglimmer") ||
        ascii_iequals(name, "museglimmerforconditionalgeneration") ||
        ascii_iequals(name, "museglimmerforcausallm")) {
        return ModelArchitecture::MuseGlimmer;
    }
    if (ascii_iequals(name, "hy_v4_flash") ||
        ascii_iequals(name, "hy41_flash") ||
        ascii_iequals(name, "hy41") ||
        ascii_iequals(name, "hyv4flashforconditionalgeneration") ||
        ascii_iequals(name, "hyv4flashforcausallm")) {
        return ModelArchitecture::Hy41Flash;
    }
    if (ascii_iequals(name, "gpt_oss") ||
        ascii_iequals(name, "gpt-oss") ||
        ascii_iequals(name, "gpt_oss_120b") ||
        ascii_iequals(name, "gpt-oss-120b") ||
        ascii_iequals(name, "gpt-oss-20b") ||
        ascii_iequals(name, "gpt_oss_20b") ||
        ascii_iequals(name, "gptoss") ||
        ascii_iequals(name, "gptossforcausallm")) {
        return ModelArchitecture::GptOss;
    }
    if (ascii_iequals(name, "generic_moe") ||
        ascii_iequals(name, "qwen3_moe") ||
        ascii_iequals(name, "qwen2_moe") ||
        ascii_iequals(name, "deepseek_v3") ||
        ascii_iequals(name, "deepseek_v2") ||
        ascii_iequals(name, "mixtral") ||
        ascii_iequals(name, "qwen3moeforcausallm") ||
        ascii_iequals(name, "mixtralforcausallm")) {
        return ModelArchitecture::GenericMoe;
    }
    if (ascii_iequals(name, "generic_dense") ||
        ascii_iequals(name, "llama") ||
        ascii_iequals(name, "qwen3") ||
        ascii_iequals(name, "qwen2") ||
        ascii_iequals(name, "mistral") ||
        ascii_iequals(name, "gemma") ||
        ascii_iequals(name, "gemma2") ||
        ascii_iequals(name, "gemma3") ||
        ascii_iequals(name, "llamaforcausallm") ||
        ascii_iequals(name, "qwen3forcausallm") ||
        ascii_iequals(name, "qwen2forcausallm")) {
        return ModelArchitecture::GenericDense;
    }
    return ModelArchitecture::Unknown;
}

SessionGeometrySpec SessionGeometrySpec::qwen4_default(size_t max_context) noexcept {
    SessionGeometrySpec g{};
    g.page_tokens = 2112;
    g.compress_ratio = 4;
    g.max_context_tokens = max_context > 0 ? max_context : 1048576;
    g.kv_page_bytes = 12840960;
    g.resident_state_bytes = 64544976;
    g.vllm_align_tokens = 2176;
    g.uses_resident_states = true;
    return g;
}

SessionGeometrySpec SessionGeometrySpec::pure_attention(size_t page_tokens,
                                                        size_t kv_page_bytes,
                                                        size_t max_context_tokens) noexcept {
    SessionGeometrySpec g{};
    g.page_tokens = page_tokens > 0 ? page_tokens : 256;
    g.compress_ratio = 1;
    g.max_context_tokens = max_context_tokens > 0 ? max_context_tokens : 131072;
    g.kv_page_bytes = kv_page_bytes;
    g.resident_state_bytes = 0;
    g.vllm_align_tokens = g.page_tokens;
    g.uses_resident_states = false;
    return g;
}

ModelSpec ModelSpec::qwen4_35b_a3b_fp8() {
    ModelSpec s{};
    s.arch = ModelArchitecture::Qwen4Moe;
    s.model_type = "qwen4_moe";
    s.architecture_class = "Qwen4MoeForConditionalGeneration";
    s.vocab_size = 248320;
    s.hidden_size = 2048;
    s.intermediate_size = 512;
    s.num_hidden_layers = 40;
    s.num_attention_heads = 16;
    s.num_key_value_heads = 2;
    s.head_dim = 256;
    s.max_position_embeddings = 1048576;
    s.sliding_window = 0;
    s.num_global_attention_layers = 10;
    s.num_sliding_attention_layers = 0;
    s.num_linear_attention_layers = 30;
    s.bos_token_id = 248044;
    s.eos_token_ids = {248044, 248046};
    s.quant_method = "fp8";
    s.quant_algo = "FP8_E4M3_BLOCK128";
    s.estimated_weight_vram_bytes = 0;
    s.session_geometry = SessionGeometrySpec::qwen4_default(1048576);
    return s;
}

ModelSpec ModelSpec::muse_glimmer_1_5_30b_nvfp4() {
    ModelSpec s{};
    s.arch = ModelArchitecture::MuseGlimmer;
    s.model_type = "muse_glimmer";
    s.architecture_class = "MuseGlimmerForConditionalGeneration";
    s.vocab_size = 202048;
    s.hidden_size = 6656;
    s.intermediate_size = 19968;
    s.num_hidden_layers = 52;
    s.num_attention_heads = 32;
    s.num_key_value_heads = 2;
    s.head_dim = 128;
    s.max_position_embeddings = 1048576;
    s.sliding_window = 2048;
    s.num_global_attention_layers = 13;
    s.num_sliding_attention_layers = 39;
    s.num_linear_attention_layers = 0;
    s.bos_token_id = 200000;
    s.eos_token_ids = {200001, 200008};
    s.quant_method = "modelopt";
    s.quant_algo = "MIXED_PRECISION";
    s.estimated_weight_vram_bytes = 15670316280ULL;
    // BF16 global KV per 256-token page: 256 * 13 * 2 * 2 * 128 * 2 = 3,407,872 B.
    s.session_geometry = SessionGeometrySpec::pure_attention(256, 3407872ULL, 1048576);
    return s;
}

ModelSpec ModelSpec::hy41_flash_int4() {
    ModelSpec s{};
    s.arch = ModelArchitecture::Hy41Flash;
    s.model_type = "hy_v4_flash";
    s.architecture_class = "HYV4FlashForConditionalGeneration";
    s.vocab_size = 120832;
    s.hidden_size = 3072;
    s.intermediate_size = 13824;
    s.num_hidden_layers = 42;
    s.num_attention_heads = 32;
    s.num_key_value_heads = 32;
    s.head_dim = 64;
    s.max_position_embeddings = 1048576;
    s.sliding_window = 512;
    s.num_global_attention_layers = 12;
    s.num_sliding_attention_layers = 30;
    s.num_linear_attention_layers = 0;
    s.bos_token_id = 120000;
    s.eos_token_ids.assign(1, 120025);
    s.quant_method = "compressed-tensors";
    s.quant_algo = "mixed-precision";
    s.estimated_weight_vram_bytes = 88691073024ULL;
    // BF16 压缩 MLA 全局 KV 每 256-token 页：256 * 12 * 576 * 2 = 3,538,944 字节。
    s.session_geometry = SessionGeometrySpec::pure_attention(256, 3538944ULL, 1048576);

    s.vision.enabled = true;
    s.vision.num_hidden_layers = 27;
    s.vision.hidden_size = 1152;
    s.vision.intermediate_size = 4304;
    s.vision.num_attention_heads = 16;
    s.vision.out_hidden_size = 3072;
    s.vision.patch_size = 16;
    s.vision.spatial_merge_size = 2;
    s.vision.max_image_size = 2048;
    s.vision.min_image_size = 512;
    s.vision.rms_norm_eps = 1.0e-5;
    s.vision.image_start_token_id = 120118;
    s.vision.image_end_token_id = 120119;
    s.vision.image_token_id = 120120;
    s.vision.image_newline_token_id = 120121;
    s.vision.video_start_token_id = 120122;
    s.vision.video_end_token_id = 120123;
    s.vision.video_token_id = 120124;

    s.mla.enabled = true;
    s.mla.gated_mla = true;
    s.mla.learnable_sink = true;
    s.mla.use_dsa = true;
    s.mla.use_compressed_indexer = true;
    s.mla.q_lora_rank = 1024;
    s.mla.kv_lora_rank = 512;
    s.mla.qk_nope_head_dim = 192;
    s.mla.qk_rope_head_dim = 64;
    s.mla.qk_head_dim = 256;
    s.mla.v_head_dim = 256;
    s.mla.swa_num_attention_heads = 64;
    s.mla.indexer_num_heads = 16;
    s.mla.indexer_head_dim = 128;
    s.mla.indexer_compress_ratio = 4;
    s.mla.indexer_group_topk = 512;
    s.mla.indexer_candidate_topk = 2048;
    s.mla.rope_theta_sparse = 10000000.0;
    s.mla.rope_theta_swa = 10000.0;

    s.moe.n_routed_experts = 512;
    s.moe.n_shared_experts = 1;
    s.moe.num_experts_per_tok = 16;
    s.moe.moe_intermediate_size = 1536;
    s.moe.routed_expert_hidden_size = 1536;
    s.moe.first_k_dense_replace = 1;
    s.moe.routed_scaling_factor = 3.998;
    s.moe.swiglu_limit = 10.0;
    s.moe.router_use_sigmoid = true;
    s.moe.router_enable_expert_bias = true;
    s.moe.norm_topk_prob = true;

    s.ihc.enabled = true;
    s.ihc.hc_mult = 4;
    s.ihc.hc_magnitude = 2.0;
    s.ihc.hc_eps = 1.0e-6;

    s.engram.enabled = true;
    s.engram.layer_ids = {2, 12, 22, 32};
    s.engram.max_ngram_size = 3;
    s.engram.n_embed_per_ngram = 768;
    s.engram.n_head_per_ngram = 8;
    s.engram.pad_id = 120002;
    s.engram.fp8_embedding = false;

    s.dfly.enabled = true;
    s.dfly.num_hidden_layers = 5;
    s.dfly.intermediate_size = 9216;
    s.dfly.block_size = 8;
    s.dfly.mask_token_id = 120009;
    s.dfly.has_own_lm_head = true;
    s.dfly.use_mtp_fuse012 = true;
    s.dfly.enable_logit_correction = true;
    s.dfly.enable_confidence_head = true;
    s.dfly.logit_correction_intermediate_size = 3072;
    s.dfly.logit_correction_rank = 128;
    s.dfly.logit_correction_num_slots = 7;
    s.dfly.target_kv_layers = {25, 29, 33, 37, 41};
    s.dfly.target_index_layers = {25, 29, 33, 37, 41};
    return s;
}

ModelSpec ModelSpec::gpt_oss_120b_mxfp4() {
    ModelSpec s{};
    s.arch = ModelArchitecture::GptOss;
    s.model_type = "gpt_oss";
    s.architecture_class = "GptOssForCausalLM";
    s.vocab_size = 201088;
    s.hidden_size = 2880;
    s.intermediate_size = 2880;
    s.num_hidden_layers = 36;
    s.num_attention_heads = 64;
    s.num_key_value_heads = 8;
    s.head_dim = 64;
    s.max_position_embeddings = 131072;
    s.sliding_window = 128;
    s.num_global_attention_layers = 18;
    s.num_sliding_attention_layers = 18;
    s.num_linear_attention_layers = 0;
    s.bos_token_id = 199998;
    s.eos_token_ids = {200002, 199999, 200012};
    s.quant_method = "mxfp4";
    s.estimated_weight_vram_bytes = 65248815744ULL;
    // BF16 global KV per 256-token page: 256 * 18 * 2 * 8 * 64 * 2 = 9,437,184 B.
    s.session_geometry = SessionGeometrySpec::pure_attention(256, 9437184ULL, 131072);

    s.moe.n_routed_experts = 128;
    s.moe.n_shared_experts = 0;
    s.moe.num_experts_per_tok = 4;
    s.moe.moe_intermediate_size = 2880;
    s.moe.swiglu_limit = 7.0;
    return s;
}

std::vector<std::string> load_safetensors_index_shards(const std::filesystem::path& path) {
    std::string text, error;
    if (!read_text_file(path, text, &error)) throw std::runtime_error(error);
    json::Value root;
    if (!json::parse(text, root, &error, /*max_depth=*/128, /*reject_duplicate_keys=*/true)) {
        throw std::runtime_error(path.string() + ": " + error);
    }
    const auto* weights = root.find("weight_map");
    const auto* entries = weights ? weights->as_object() : nullptr;
    if (!entries || entries->empty()) {
        throw std::runtime_error(path.string() + ": expected nonempty weight_map object");
    }
    std::set<std::string> names;
    for (const auto& [tensor, value] : *entries) {
        const auto* name = value.as_string();
        if (!name || !name->ends_with(".safetensors") ||
            name->find_first_of("/\\") != std::string::npos ||
            name->find('\0') != std::string::npos) {
            throw std::runtime_error(path.string() + ": invalid shard name for " + tensor);
        }
        names.insert(*name);
    }
    return {names.begin(), names.end()};
}

bool parse_model_spec_from_json(std::string_view config_json,
                                ModelSpec& out,
                                std::string* error) {
    json::Value root;
    std::string parse_err;
    if (!json::parse(config_json, root, &parse_err)) {
        if (error != nullptr) *error = "config.json parse error: " + parse_err;
        return false;
    }
    if (!root.is_object()) {
        if (error != nullptr) *error = "config.json root must be a JSON object";
        return false;
    }

    const json::Value* text_cfg_ptr = root.find("text_config");
    const json::Value& text_cfg =
        (text_cfg_ptr != nullptr && text_cfg_ptr->is_object()) ? *text_cfg_ptr : root;

    ModelSpec spec{};
    spec.arch = ModelArchitecture::Unknown;
    spec.model_type.clear();
    spec.architecture_class.clear();
    spec.eos_token_ids.clear();
    spec.estimated_weight_vram_bytes = 0;

    (void)get_string_field(root, "model_type", spec.model_type);
    if (spec.model_type.empty()) {
        (void)get_string_field(text_cfg, "model_type", spec.model_type);
    }

    if (const json::Value* archs = root.find("architectures"); archs != nullptr && archs->is_array()) {
        const auto* arr = archs->as_array();
        if (arr != nullptr && !arr->empty()) {
            if (const std::string* cls = (*arr)[0].as_string()) {
                spec.architecture_class = *cls;
            }
        }
    }

    spec.arch = parse_model_architecture(spec.model_type);
    if (spec.arch == ModelArchitecture::Unknown) {
        spec.arch = parse_model_architecture(spec.architecture_class);
    }
    if (spec.arch == ModelArchitecture::Unknown) {
        if (const json::Value* archs = root.find("architectures");
            archs != nullptr && archs->is_array()) {
            for (const auto& elem : *archs->as_array()) {
                if (const std::string* cls = elem.as_string()) {
                    const ModelArchitecture parsed = parse_model_architecture(*cls);
                    if (parsed != ModelArchitecture::Unknown) {
                        spec.arch = parsed;
                        spec.architecture_class = *cls;
                        break;
                    }
                }
            }
        }
    }
    if (spec.arch == ModelArchitecture::Unknown) {
        std::string text_type;
        if (get_string_field(text_cfg, "model_type", text_type)) {
            spec.arch = parse_model_architecture(text_type);
            if (spec.model_type.empty()) spec.model_type = text_type;
        }
    }

    // Seed defaults from architecture presets before overriding with explicit JSON fields.
    if (spec.arch == ModelArchitecture::Qwen4Moe) {
        const std::string mtype = spec.model_type;
        const std::string acls = spec.architecture_class;
        spec = ModelSpec::qwen4_35b_a3b_fp8();
        if (!mtype.empty()) spec.model_type = mtype;
        if (!acls.empty()) spec.architecture_class = acls;
    } else if (spec.arch == ModelArchitecture::MuseGlimmer) {
        const std::string mtype = spec.model_type;
        const std::string acls = spec.architecture_class;
        spec = ModelSpec::muse_glimmer_1_5_30b_nvfp4();
        if (!mtype.empty()) spec.model_type = mtype;
        if (!acls.empty()) spec.architecture_class = acls;
        spec.estimated_weight_vram_bytes = 0; // re-evaluate after reading actual dims
    } else if (spec.arch == ModelArchitecture::Hy41Flash) {
        const std::string mtype = spec.model_type;
        const std::string acls = spec.architecture_class;
        spec = ModelSpec::hy41_flash_int4();
        if (!mtype.empty()) spec.model_type = mtype;
        if (!acls.empty()) spec.architecture_class = acls;
        spec.estimated_weight_vram_bytes = 0; // 读完实际配置后再重新计算预算
    } else if (spec.arch == ModelArchitecture::GptOss) {
        const std::string mtype = spec.model_type;
        const std::string acls = spec.architecture_class;
        spec = ModelSpec::gpt_oss_120b_mxfp4();
        if (!mtype.empty()) spec.model_type = mtype;
        if (!acls.empty()) spec.architecture_class = acls;
        spec.estimated_weight_vram_bytes = 0; // re-evaluate after reading actual dimensions
    } else {
        spec.vocab_size = 0;
        spec.hidden_size = 0;
        spec.intermediate_size = 0;
        spec.num_hidden_layers = 0;
        spec.num_attention_heads = 0;
        spec.num_key_value_heads = 0;
        spec.head_dim = 0;
        spec.max_position_embeddings = 131072;
        spec.num_global_attention_layers = 0;
        spec.num_sliding_attention_layers = 0;
        spec.num_linear_attention_layers = 0;
        spec.bos_token_id = 1;
        spec.eos_token_ids.clear();
    }

    (void)get_size_field(text_cfg, "vocab_size", spec.vocab_size);
    (void)get_size_field(text_cfg, "hidden_size", spec.hidden_size);
    if (!get_size_field(text_cfg, "intermediate_size", spec.intermediate_size)) {
        (void)get_size_field(text_cfg, "moe_intermediate_size", spec.intermediate_size);
    }
    (void)get_size_field(text_cfg, "num_hidden_layers", spec.num_hidden_layers);
    (void)get_size_field(text_cfg, "num_attention_heads", spec.num_attention_heads);
    if (!get_size_field(text_cfg, "num_key_value_heads", spec.num_key_value_heads)) {
        spec.num_key_value_heads = spec.num_attention_heads;
    }
    if (!get_size_field(text_cfg, "head_dim", spec.head_dim)) {
        if (spec.num_attention_heads > 0 && spec.hidden_size > 0 &&
            (spec.hidden_size % spec.num_attention_heads) == 0) {
            spec.head_dim = spec.hidden_size / spec.num_attention_heads;
        }
    }
    (void)get_size_field(text_cfg, "max_position_embeddings", spec.max_position_embeddings);
    (void)get_size_field(text_cfg, "sliding_window", spec.sliding_window);
    (void)get_i32_field(text_cfg, "bos_token_id", spec.bos_token_id);

    const bool had_text_eos = text_cfg.find("eos_token_id") != nullptr;
    if (had_text_eos) {
        extract_eos_token_ids(text_cfg, spec.eos_token_ids, /*clear_first=*/true);
    } else if (root.find("eos_token_id") != nullptr) {
        extract_eos_token_ids(root, spec.eos_token_ids, /*clear_first=*/true);
    }
    if (spec.arch == ModelArchitecture::Qwen4Moe) {
        // Keep Qwen4 <|im_end|> stop token if config.json only lists <|endoftext|>.
        dedup_append_eos(spec.eos_token_ids, 248046);
    }

    // Count layer types if explicitly listed.
    if (const json::Value* lt = text_cfg.find("layer_types"); lt != nullptr && lt->is_array()) {
        size_t full_cnt = 0;
        size_t sliding_cnt = 0;
        size_t linear_cnt = 0;
        for (const auto& item : *lt->as_array()) {
            const std::string* s = item.as_string();
            if (s == nullptr) continue;
            if (ascii_iequals(*s, "full_attention") ||
                ascii_iequals(*s, "global_attention") ||
                ascii_iequals(*s, "deepseek_sparse_attention")) {
                ++full_cnt;
            } else if (ascii_iequals(*s, "sliding_attention") ||
                       ascii_iequals(*s, "local_attention")) {
                ++sliding_cnt;
            } else if (ascii_iequals(*s, "linear_attention")) {
                ++linear_cnt;
            }
        }
        if (full_cnt + sliding_cnt + linear_cnt > 0) {
            spec.num_global_attention_layers = full_cnt;
            spec.num_sliding_attention_layers = sliding_cnt;
            spec.num_linear_attention_layers = linear_cnt;
        }
    } else if (spec.arch == ModelArchitecture::GptOss) {
        if (spec.num_hidden_layers > 0 &&
            (spec.num_global_attention_layers + spec.num_sliding_attention_layers) !=
                spec.num_hidden_layers) {
            spec.num_global_attention_layers = spec.num_hidden_layers / 2u;
            spec.num_sliding_attention_layers =
                spec.num_hidden_layers - spec.num_global_attention_layers;
            spec.num_linear_attention_layers = 0;
        }
    } else if (spec.arch == ModelArchitecture::GenericDense ||
               spec.arch == ModelArchitecture::GenericMoe) {
        spec.num_global_attention_layers = spec.num_hidden_layers;
        spec.num_sliding_attention_layers = 0;
        spec.num_linear_attention_layers = 0;
    }

    if (const json::Value* qc = root.find("quantization_config"); qc != nullptr && qc->is_object()) {
        (void)get_string_field(*qc, "quant_method", spec.quant_method);
        if (!get_string_field(*qc, "quant_algo", spec.quant_algo)) {
            (void)get_string_field(*qc, "format", spec.quant_algo);
        }
    } else if (const json::Value* tqc = text_cfg.find("quantization_config");
               tqc != nullptr && tqc->is_object()) {
        (void)get_string_field(*tqc, "quant_method", spec.quant_method);
        if (!get_string_field(*tqc, "quant_algo", spec.quant_algo)) {
            (void)get_string_field(*tqc, "format", spec.quant_algo);
        }
    }

    // 解析视觉编码器配置与多模态特殊 token ID。
    if (const json::Value* vc = root.find("vision_config"); vc != nullptr && vc->is_object()) {
        spec.vision.enabled = true;
        (void)get_size_field(*vc, "num_hidden_layers", spec.vision.num_hidden_layers);
        (void)get_size_field(*vc, "hidden_size", spec.vision.hidden_size);
        (void)get_size_field(*vc, "intermediate_size", spec.vision.intermediate_size);
        (void)get_size_field(*vc, "num_attention_heads", spec.vision.num_attention_heads);
        if (!get_size_field(*vc, "out_hidden_size", spec.vision.out_hidden_size)) {
            (void)get_size_field(*vc, "text_hidden_size", spec.vision.out_hidden_size);
        }
        (void)get_size_field(*vc, "patch_size", spec.vision.patch_size);
        (void)get_size_field(*vc, "spatial_merge_size", spec.vision.spatial_merge_size);
        (void)get_size_field(*vc, "max_image_size", spec.vision.max_image_size);
        (void)get_size_field(*vc, "min_image_size", spec.vision.min_image_size);
        (void)get_double_field(*vc, "rms_norm_eps", spec.vision.rms_norm_eps);
    }
    (void)get_size_field(root, "spatial_merge_size", spec.vision.spatial_merge_size);
    if (!get_i32_field(root, "image_start_token_id", spec.vision.image_start_token_id)) {
        (void)get_i32_field(root, "vision_start_token_id", spec.vision.image_start_token_id);
    }
    (void)get_i32_field(root, "image_end_token_id", spec.vision.image_end_token_id);
    (void)get_i32_field(root, "image_token_id", spec.vision.image_token_id);
    (void)get_i32_field(root, "image_newline_token_id", spec.vision.image_newline_token_id);
    (void)get_i32_field(root, "video_start_token_id", spec.vision.video_start_token_id);
    (void)get_i32_field(root, "video_end_token_id", spec.vision.video_end_token_id);
    (void)get_i32_field(root, "video_token_id", spec.vision.video_token_id);

    // 解析 MLA / 压缩稀疏索引器配置。
    (void)get_bool_field(text_cfg, "use_mla", spec.mla.enabled);
    (void)get_bool_field(text_cfg, "gated_mla", spec.mla.gated_mla);
    (void)get_bool_field(text_cfg, "learnable_sink", spec.mla.learnable_sink);
    (void)get_bool_field(text_cfg, "use_dsa", spec.mla.use_dsa);
    (void)get_bool_field(text_cfg, "use_compressed_indexer", spec.mla.use_compressed_indexer);
    (void)get_size_field(text_cfg, "q_lora_rank", spec.mla.q_lora_rank);
    (void)get_size_field(text_cfg, "kv_lora_rank", spec.mla.kv_lora_rank);
    if (spec.mla.kv_lora_rank > 0 && text_cfg.find("use_mla") == nullptr) {
        spec.mla.enabled = true;
    }
    (void)get_size_field(text_cfg, "qk_nope_head_dim", spec.mla.qk_nope_head_dim);
    (void)get_size_field(text_cfg, "qk_rope_head_dim", spec.mla.qk_rope_head_dim);
    (void)get_size_field(text_cfg, "qk_head_dim", spec.mla.qk_head_dim);
    (void)get_size_field(text_cfg, "v_head_dim", spec.mla.v_head_dim);
    (void)get_size_field(text_cfg, "swa_num_attention_heads", spec.mla.swa_num_attention_heads);
    if (!get_size_field(text_cfg, "compressed_indexer_num_attention_heads",
                        spec.mla.indexer_num_heads)) {
        (void)get_size_field(text_cfg, "index_n_heads", spec.mla.indexer_num_heads);
    }
    if (!get_size_field(text_cfg, "compressed_indexer_head_dim", spec.mla.indexer_head_dim)) {
        (void)get_size_field(text_cfg, "index_head_dim", spec.mla.indexer_head_dim);
    }
    (void)get_size_field(text_cfg, "compressed_indexer_compress_ratio",
                         spec.mla.indexer_compress_ratio);
    (void)get_size_field(text_cfg, "compressed_indexer_group_topk", spec.mla.indexer_group_topk);
    if (!get_size_field(text_cfg, "compressed_indexer_candidate_topk",
                        spec.mla.indexer_candidate_topk)) {
        (void)get_size_field(text_cfg, "index_topk", spec.mla.indexer_candidate_topk);
    }
    if (const json::Value* rp = text_cfg.find("rope_parameters"); rp != nullptr && rp->is_object()) {
        if (const json::Value* dsa_rp = rp->find("deepseek_sparse_attention");
            dsa_rp != nullptr && dsa_rp->is_object()) {
            (void)get_double_field(*dsa_rp, "rope_theta", spec.mla.rope_theta_sparse);
        }
        if (const json::Value* swa_rp = rp->find("sliding_attention");
            swa_rp != nullptr && swa_rp->is_object()) {
            (void)get_double_field(*swa_rp, "rope_theta", spec.mla.rope_theta_swa);
        }
    }

    // 解析 MoE 路由与专家配置。
    if (!get_size_field(text_cfg, "n_routed_experts", spec.moe.n_routed_experts)) {
        if (!get_size_field(text_cfg, "num_experts", spec.moe.n_routed_experts)) {
            (void)get_size_field(text_cfg, "num_local_experts", spec.moe.n_routed_experts);
        }
    }
    (void)get_size_field(text_cfg, "n_shared_experts", spec.moe.n_shared_experts);
    if (!get_size_field(text_cfg, "num_experts_per_tok", spec.moe.num_experts_per_tok)) {
        (void)get_size_field(text_cfg, "experts_per_token", spec.moe.num_experts_per_tok);
    }
    if (!get_size_field(text_cfg, "moe_intermediate_size", spec.moe.moe_intermediate_size) &&
        spec.arch == ModelArchitecture::GptOss && spec.intermediate_size > 0) {
        spec.moe.moe_intermediate_size = spec.intermediate_size;
    }
    (void)get_size_field(text_cfg, "routed_expert_hidden_size", spec.moe.routed_expert_hidden_size);
    (void)get_size_field(text_cfg, "first_k_dense_replace", spec.moe.first_k_dense_replace);
    (void)get_double_field(text_cfg, "routed_scaling_factor", spec.moe.routed_scaling_factor);
    (void)get_double_field(text_cfg, "swiglu_limit", spec.moe.swiglu_limit);
    (void)get_bool_field(text_cfg, "moe_router_use_sigmoid", spec.moe.router_use_sigmoid);
    (void)get_bool_field(text_cfg, "moe_router_enable_expert_bias",
                         spec.moe.router_enable_expert_bias);
    (void)get_bool_field(text_cfg, "norm_topk_prob", spec.moe.norm_topk_prob);

    // 解析多路残差超连接（iHC）配置。
    (void)get_bool_field(text_cfg, "enable_ihc", spec.ihc.enabled);
    (void)get_size_field(text_cfg, "hc_mult", spec.ihc.hc_mult);
    (void)get_double_field(text_cfg, "hc_magnitude", spec.ihc.hc_magnitude);
    (void)get_double_field(text_cfg, "hc_eps", spec.ihc.hc_eps);

    // 解析 Engram 词表级 N-gram 查表配置。
    if (get_size_array_field(text_cfg, "engram_layer_ids", spec.engram.layer_ids)) {
        spec.engram.enabled = !spec.engram.layer_ids.empty();
    }
    (void)get_size_field(text_cfg, "engram_max_ngram_size", spec.engram.max_ngram_size);
    (void)get_size_field(text_cfg, "engram_n_embed_per_ngram", spec.engram.n_embed_per_ngram);
    (void)get_size_field(text_cfg, "engram_n_head_per_ngram", spec.engram.n_head_per_ngram);
    (void)get_i32_field(text_cfg, "engram_pad_id", spec.engram.pad_id);
    (void)get_bool_field(text_cfg, "engram_fp8_embedding", spec.engram.fp8_embedding);

    // 解析 DFly2.1 投机草稿模型配置（优先读取顶层，缺失时回退 text_config）。
    const auto read_dfly_size = [&](std::string_view key, size_t& dst) {
        if (!get_size_field(root, key, dst)) {
            (void)get_size_field(text_cfg, key, dst);
        }
    };
    const auto read_dfly_bool = [&](std::string_view key, bool& dst) {
        if (!get_bool_field(root, key, dst)) {
            (void)get_bool_field(text_cfg, key, dst);
        }
    };
    const auto read_dfly_i32 = [&](std::string_view key, int32_t& dst) {
        if (!get_i32_field(root, key, dst)) {
            (void)get_i32_field(text_cfg, key, dst);
        }
    };
    const auto read_dfly_arr = [&](std::string_view key, std::vector<size_t>& dst) {
        if (!get_size_array_field(root, key, dst)) {
            (void)get_size_array_field(text_cfg, key, dst);
        }
    };
    read_dfly_size("dfly_num_hidden_layers", spec.dfly.num_hidden_layers);
    read_dfly_size("dfly_intermediate_size", spec.dfly.intermediate_size);
    read_dfly_size("dfly_block_size", spec.dfly.block_size);
    read_dfly_i32("dfly_mask_token_id", spec.dfly.mask_token_id);
    read_dfly_bool("dfly_has_own_lm_head", spec.dfly.has_own_lm_head);
    read_dfly_bool("dfly_use_mtp_fuse012", spec.dfly.use_mtp_fuse012);
    read_dfly_bool("dfly_enable_logit_correction", spec.dfly.enable_logit_correction);
    read_dfly_bool("dfly_enable_confidence_head", spec.dfly.enable_confidence_head);
    read_dfly_size("dfly_logit_correction_intermediate_size",
                   spec.dfly.logit_correction_intermediate_size);
    read_dfly_size("dfly_logit_correction_rank", spec.dfly.logit_correction_rank);
    read_dfly_size("dfly_logit_correction_num_slots", spec.dfly.logit_correction_num_slots);
    read_dfly_arr("dfly_target_kv_layers", spec.dfly.target_kv_layers);
    read_dfly_arr("dfly_target_index_layer", spec.dfly.target_index_layers);
    if (spec.dfly.num_hidden_layers > 0) {
        spec.dfly.enabled = true;
    } else if (root.find("dfly_num_hidden_layers") != nullptr ||
               text_cfg.find("dfly_num_hidden_layers") != nullptr) {
        spec.dfly.enabled = false;
    }

    if (spec.arch == ModelArchitecture::Unknown) {
        size_t num_experts = 0;
        if (get_size_field(text_cfg, "num_experts", num_experts) && num_experts > 1) {
            spec.arch = ModelArchitecture::GenericMoe;
        } else if (get_size_field(text_cfg, "num_local_experts", num_experts) && num_experts > 1) {
            spec.arch = ModelArchitecture::GenericMoe;
        } else if (spec.num_hidden_layers > 0 && spec.hidden_size > 0) {
            spec.arch = ModelArchitecture::GenericDense;
        }
    }
    if (spec.model_type.empty()) {
        spec.model_type = std::string(model_architecture_name(spec.arch));
    }

    if (spec.arch == ModelArchitecture::Unknown || spec.hidden_size == 0 ||
        spec.num_hidden_layers == 0 || spec.vocab_size == 0) {
        if (error != nullptr) {
            *error = "config.json missing required model architecture dimensions";
        }
        return false;
    }

    derive_session_geometry(spec);
    out = std::move(spec);
    return true;
}

bool load_model_spec_from_dir(const std::filesystem::path& model_dir,
                              ModelSpec& out,
                              std::string* error) {
    const std::filesystem::path cfg_path = model_dir / "config.json";
    std::string cfg_text;
    if (!read_text_file(cfg_path, cfg_text, error)) {
        return false;
    }
    ModelSpec spec;
    if (!parse_model_spec_from_json(cfg_text, spec, error)) {
        return false;
    }
    spec.model_dir = model_dir.string();

    // Optionally merge generation_config.json eos_token_id and bos_token_id
    // (for example Muse Glimmer [200001, 200008] or gpt-oss [200002, 199999, 200012]).
    const std::filesystem::path gen_path = model_dir / "generation_config.json";
    if (std::filesystem::exists(gen_path)) {
        std::string gen_text;
        if (read_text_file(gen_path, gen_text, nullptr)) {
            json::Value gen_root;
            if (json::parse(gen_text, gen_root) && gen_root.is_object()) {
                extract_eos_token_ids(gen_root, spec.eos_token_ids, /*clear_first=*/false);
                int32_t gen_bos = -1;
                if (get_i32_field(gen_root, "bos_token_id", gen_bos) && gen_bos >= 0) {
                    spec.bos_token_id = gen_bos;
                }
            }
        }
    }

    out = std::move(spec);
    return true;
}

ModelSpec resolve_model_spec(const std::filesystem::path& model_dir,
                             std::string_view architecture_override,
                             std::string* warning) {
    ModelSpec spec = ModelSpec::qwen4_35b_a3b_fp8();
    const bool has_config = !model_dir.empty() && std::filesystem::exists(model_dir / "config.json");
    if (has_config) {
        std::string err;
        if (!load_model_spec_from_dir(model_dir, spec, &err)) {
            if (warning != nullptr) {
                *warning = "failed to load model spec from " + model_dir.string() + ": " + err +
                           "; falling back to qwen4_moe defaults";
            }
            spec = ModelSpec::qwen4_35b_a3b_fp8();
            spec.model_dir = model_dir.string();
        }
    } else {
        spec.model_dir = model_dir.string();
    }

    if (!architecture_override.empty()) {
        const ModelArchitecture ov = parse_model_architecture(architecture_override);
        if (ov != ModelArchitecture::Unknown) {
            if (!has_config && ov == ModelArchitecture::MuseGlimmer) {
                spec = ModelSpec::muse_glimmer_1_5_30b_nvfp4();
                spec.model_dir = model_dir.string();
            } else if (!has_config && ov == ModelArchitecture::Hy41Flash) {
                spec = ModelSpec::hy41_flash_int4();
                spec.model_dir = model_dir.string();
            } else if (!has_config && ov == ModelArchitecture::GptOss) {
                spec = ModelSpec::gpt_oss_120b_mxfp4();
                spec.model_dir = model_dir.string();
            } else {
                apply_architecture_override(spec, ov);
            }
        } else if (warning != nullptr) {
            *warning = "unknown architecture override '" + std::string(architecture_override) + "'";
        }
    }
    return spec;
}

std::filesystem::path resolve_tokenizer_json_path(const std::filesystem::path& model_dir) {
    if (std::filesystem::is_regular_file(model_dir)) {
        return model_dir;
    }
    const std::filesystem::path direct = model_dir / "tokenizer.json";
    if (std::filesystem::exists(direct)) {
        return direct;
    }
    const std::filesystem::path compat = model_dir / "tokenizer-compat" / "tokenizer.json";
    if (std::filesystem::exists(compat)) {
        return compat;
    }
    return direct;
}

} // namespace q4::engine
