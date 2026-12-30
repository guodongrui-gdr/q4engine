#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace q4::engine {

enum class ModelArchitecture {
    Unknown = 0,
    Qwen4Moe,
    MuseGlimmer,
    Hy41Flash,
    GptOss,
    GenericDense,
    GenericMoe,
};

std::string_view model_architecture_name(ModelArchitecture arch) noexcept;
ModelArchitecture parse_model_architecture(std::string_view name) noexcept;

// Runtime KV/state geometry descriptor consumed by SessionPool and budget calculators.
struct SessionGeometrySpec {
    size_t page_tokens = 2112;
    size_t compress_ratio = 4;
    size_t max_context_tokens = 1048576;
    size_t kv_page_bytes = 12840960;
    size_t resident_state_bytes = 64544976;
    size_t vllm_align_tokens = 2176;
    bool uses_resident_states = true;

    static SessionGeometrySpec qwen4_default(size_t max_context = 1048576) noexcept;
    static SessionGeometrySpec pure_attention(size_t page_tokens,
                                              size_t kv_page_bytes,
                                              size_t max_context_tokens = 131072) noexcept;
};

// 视觉编码器与多模态占位 token 配置（非多模态模型保持 enabled=false）。
struct VisionSpec {
    bool enabled = false;
    size_t num_hidden_layers = 0;
    size_t hidden_size = 0;
    size_t intermediate_size = 0;
    size_t num_attention_heads = 0;
    size_t out_hidden_size = 0;
    size_t patch_size = 16;
    size_t spatial_merge_size = 2;
    size_t max_image_size = 2048;
    size_t min_image_size = 512;
    double rms_norm_eps = 1.0e-5;
    int32_t image_start_token_id = -1;
    int32_t image_end_token_id = -1;
    int32_t image_token_id = -1;
    int32_t image_newline_token_id = -1;
    int32_t video_start_token_id = -1;
    int32_t video_end_token_id = -1;
    int32_t video_token_id = -1;
};

// MLA（多头潜变量注意力）与压缩稀疏索引器配置。
struct MlaSpec {
    bool enabled = false;
    bool gated_mla = false;
    bool learnable_sink = false;
    bool use_dsa = false;
    bool use_compressed_indexer = false;
    size_t q_lora_rank = 0;
    size_t kv_lora_rank = 0;
    size_t qk_nope_head_dim = 0;
    size_t qk_rope_head_dim = 0;
    size_t qk_head_dim = 0;
    size_t v_head_dim = 0;
    size_t swa_num_attention_heads = 0;
    size_t indexer_num_heads = 0;
    size_t indexer_head_dim = 0;
    size_t indexer_compress_ratio = 0;
    size_t indexer_group_topk = 0;
    size_t indexer_candidate_topk = 0;
    double rope_theta_sparse = 0.0;
    double rope_theta_swa = 0.0;
};

// MoE 路由与共享专家配置。
struct MoeSpec {
    size_t n_routed_experts = 0;
    size_t n_shared_experts = 0;
    size_t num_experts_per_tok = 0;
    size_t moe_intermediate_size = 0;
    size_t routed_expert_hidden_size = 0;
    size_t first_k_dense_replace = 0;
    double routed_scaling_factor = 1.0;
    double swiglu_limit = 0.0;
    bool router_use_sigmoid = false;
    bool router_enable_expert_bias = false;
    bool norm_topk_prob = false;
};

// 多路残差超连接（iHC）配置。
struct IhcSpec {
    bool enabled = false;
    size_t hc_mult = 1;
    double hc_magnitude = 1.0;
    double hc_eps = 1.0e-6;
};

// Engram 词表级 N-gram 查表配置。
struct EngramSpec {
    bool enabled = false;
    std::vector<size_t> layer_ids{};
    size_t max_ngram_size = 0;
    size_t n_embed_per_ngram = 0;
    size_t n_head_per_ngram = 0;
    int32_t pad_id = -1;
    bool fp8_embedding = false;
};

// DFly2.1 投机草稿模型配置。
struct DflySpec {
    bool enabled = false;
    size_t num_hidden_layers = 0;
    size_t intermediate_size = 0;
    size_t block_size = 0;
    int32_t mask_token_id = -1;
    bool has_own_lm_head = false;
    bool use_mtp_fuse012 = false;
    bool enable_logit_correction = false;
    bool enable_confidence_head = false;
    size_t logit_correction_intermediate_size = 0;
    size_t logit_correction_rank = 0;
    size_t logit_correction_num_slots = 0;
    std::vector<size_t> target_kv_layers{};
    std::vector<size_t> target_index_layers{};
};

struct ModelSpec {
    ModelArchitecture arch = ModelArchitecture::Qwen4Moe;
    std::string model_type = "qwen4_moe";
    std::string architecture_class = "Qwen4MoeForConditionalGeneration";
    std::string model_dir;

    size_t vocab_size = 248320;
    size_t hidden_size = 2048;
    size_t intermediate_size = 512;
    size_t num_hidden_layers = 40;
    size_t num_attention_heads = 16;
    size_t num_key_value_heads = 2;
    size_t head_dim = 256;
    size_t max_position_embeddings = 1048576;
    size_t sliding_window = 0;

    size_t num_global_attention_layers = 10;
    size_t num_sliding_attention_layers = 0;
    size_t num_linear_attention_layers = 30;

    int32_t bos_token_id = 248044;
    std::vector<int32_t> eos_token_ids = {248044, 248046};

    std::string quant_method;
    std::string quant_algo;

    // Estimated resident weight VRAM in bytes (0 => use architecture-specific calculator).
    size_t estimated_weight_vram_bytes = 0;

    SessionGeometrySpec session_geometry = SessionGeometrySpec::qwen4_default();

    VisionSpec vision{};
    MlaSpec mla{};
    MoeSpec moe{};
    IhcSpec ihc{};
    EngramSpec engram{};
    DflySpec dfly{};

    static ModelSpec qwen4_35b_a3b_fp8();
    static ModelSpec muse_glimmer_1_5_30b_nvfp4();
    static ModelSpec hy41_flash_int4();
    static ModelSpec gpt_oss_120b_mxfp4();
};

// Parse HuggingFace config.json contents into ModelSpec.
// Supports nested text_config, quantization_config, architectures, layer_types,
// and scalar or array eos_token_id.
bool parse_model_spec_from_json(std::string_view config_json,
                                ModelSpec& out,
                                std::string* error = nullptr);

// Return the sorted unique filenames in an HF safetensors index. An existing
// but unreadable or malformed index is an error, never a directory scan.
std::vector<std::string> load_safetensors_index_shards(const std::filesystem::path& path);

// Load ModelSpec from <model_dir>/config.json and merge eos_token_id and
// bos_token_id from <model_dir>/generation_config.json when present.
bool load_model_spec_from_dir(const std::filesystem::path& model_dir,
                              ModelSpec& out,
                              std::string* error = nullptr);

// Resolve ModelSpec from model_dir with optional architecture override.
// Falls back gracefully to ModelSpec::qwen4_35b_a3b_fp8() if model_dir or
// config.json does not exist, allowing dry runs without model files.
ModelSpec resolve_model_spec(const std::filesystem::path& model_dir,
                             std::string_view architecture_override = {},
                             std::string* warning = nullptr);

// Resolve tokenizer.json path across standard HF layout (<dir>/tokenizer.json)
// and Qwen4 compat layout (<dir>/tokenizer-compat/tokenizer.json).
std::filesystem::path resolve_tokenizer_json_path(const std::filesystem::path& model_dir);

} // namespace q4::engine
