#include "engine/core/app_backend.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/model_registry.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/core/session.hpp"
#include "engine/tokenizer/chat_adapter.hpp"
#include "engine/tokenizer/tokenizer.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace q4::engine;

namespace {

int g_tests_run = 0;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw q4::test::TestFailure("FAIL line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

void test_duplicate_shard_tensor() {
    q4::test::ScopedTempDir tmp("q4-shards");
    const std::filesystem::path& root = tmp.path;
    const auto write_shard = [&](const char* file, const char* name) {
        const std::string header = std::string("{\"") + name +
            R"(":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
        const uint64_t size = header.size();
        std::ofstream out(root / file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&size), sizeof(size));
        out << header;
        out.put('\0');
        out.close();
        CHECK(out.good());
    };
    write_shard("a.safetensors", "proj.weight");
    write_shard("b.safetensors", "proj.bias");
    const auto valid = SafetensorsDirectory::open(root, 2);
    CHECK(valid.tensor_count() == 2 && valid.total_tensor_bytes() == 2);
    const auto index = root / "model.safetensors.index.json";
    const auto write_index = [&](std::string_view body) {
        std::ofstream out(index);
        out << body;
        out.close();
        CHECK(out.good());
    };
    write_index(R"({"weight_map":{"proj.weight":"\u0061.safetensors","proj.bias":"b.safetensors"},)"
                R"("metadata":{"unused":"not-a-shard.safetensors"}})");
    const auto indexed = SafetensorsDirectory::open(root, 2);
    CHECK(indexed.shard_count() == 2 && indexed.shard_paths()[0] == root / "a.safetensors");
    for (const auto* malformed : {
             R"({"weight_map":{"w":"a.safetensors","w":"b.safetensors"}})",
             R"({"weight_map":{"w":"..\u002fa.safetensors"}})",
             R"({"weight_map":{"w":"a\u0000.safetensors"}})",
             R"({"weight_map":{"w":null}})", R"({"weight_map":{}})", R"({)"}) {
        write_index(malformed);
        bool rejected = false;
        try {
            (void)SafetensorsDirectory::open(root, 2);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        CHECK(rejected);
    }
    write_index(R"({"weight_map":{"proj.weight":"a.safetensors","proj.bias":"b.safetensors"}})");
    write_shard("b.safetensors", "proj.weight");
    std::string error;
    try {
        (void)SafetensorsDirectory::open(root, 2);
    } catch (const std::runtime_error& ex) {
        error = ex.what();
    }
    CHECK(error.find("duplicate tensor 'proj.weight'") != std::string::npos);
    CHECK(error.find("a.safetensors") != std::string::npos);
    CHECK(error.find("b.safetensors") != std::string::npos);
    ++g_tests_run;
}

std::vector<int32_t> make_tokens(size_t n, int32_t seed = 100) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t mixed =
            static_cast<uint64_t>(seed) * 1315423911ULL + static_cast<uint64_t>(i) * 2654435761ULL;
        out[i] = static_cast<int32_t>(1 + (mixed % 200000ULL));
    }
    return out;
}

void assert_pool_invariants(const SessionPool& pool) {
    std::string err;
    if (!pool.verify_invariants(err)) {
        throw q4::test::TestFailure("SessionPool invariant violation: " + err);
    }
}

bool contains_eos(const std::vector<int32_t>& eos, int32_t id) {
    return std::find(eos.begin(), eos.end(), id) != eos.end();
}

std::string build_muse_layer_types_json() {
    std::string out = "[";
    for (size_t i = 0; i < 52; ++i) {
        if (i > 0) out += ",";
        // 3 sliding + 1 full repeating 13 times => 39 sliding + 13 full.
        out += ((i % 4) == 3) ? "\"full_attention\"" : "\"sliding_attention\"";
    }
    out += "]";
    return out;
}

std::string build_gptoss_layer_types_json(size_t num_layers) {
    std::string out = "[";
    for (size_t i = 0; i < num_layers; ++i) {
        if (i > 0) out += ",";
        // Alternating even=sliding_attention, odd=full_attention.
        out += ((i & 1u) == 0u) ? "\"sliding_attention\"" : "\"full_attention\"";
    }
    out += "]";
    return out;
}

// -----------------------------------------------------------------------------
// 1. ModelSpec & parse_model_spec_from_json
// -----------------------------------------------------------------------------

void test_model_spec_parsing() {
    // 1a. Synthetic Qwen4 nested text_config.
    {
        constexpr std::string_view kQwen4Json = R"({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "quantization_config": {
                "quant_method": "fp8",
                "quant_algo": "FP8_E4M3_BLOCK128"
            },
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 2048,
                "intermediate_size": 512,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 1048576,
                "bos_token_id": 248044,
                "eos_token_id": 248044
            }
        })";
        ModelSpec spec;
        std::string err;
        CHECK(parse_model_spec_from_json(kQwen4Json, spec, &err));
        CHECK(err.empty());
        CHECK(spec.arch == ModelArchitecture::Qwen4Moe);
        CHECK(spec.model_type == "qwen4_moe");
        CHECK(spec.vocab_size == 248320);
        CHECK(spec.hidden_size == 2048);
        CHECK(spec.num_hidden_layers == 40);
        CHECK(spec.num_global_attention_layers == 10);
        CHECK(spec.num_linear_attention_layers == 30);
        CHECK(spec.bos_token_id == 248044);
        CHECK(contains_eos(spec.eos_token_ids, 248044));
        CHECK(contains_eos(spec.eos_token_ids, 248046));
        CHECK(spec.session_geometry.uses_resident_states == true);
        CHECK(spec.session_geometry.page_tokens == SessionGeometry::kPageTokens);
        CHECK(spec.session_geometry.compress_ratio == SessionGeometry::kCompressRatio);
    }

    // 1b. Synthetic Muse Glimmer nested text_config (39 sliding + 13 full).
    {
        std::ostringstream oss;
        oss << R"({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION"
            },
            "text_config": {
                "vocab_size": 202048,
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "bos_token_id": 200000,
                "eos_token_id": [200001, 200008],
                "layer_types": )"
            << build_muse_layer_types_json() << R"(
            }
        })";
        ModelSpec spec;
        std::string err;
        CHECK(parse_model_spec_from_json(oss.str(), spec, &err));
        CHECK(err.empty());
        CHECK(spec.arch == ModelArchitecture::MuseGlimmer);
        CHECK(spec.model_type == "muse_glimmer");
        CHECK(spec.vocab_size == 202048);
        CHECK(spec.num_hidden_layers == 52);
        CHECK(spec.num_global_attention_layers == 13);
        CHECK(spec.num_sliding_attention_layers == 39);
        CHECK(spec.num_linear_attention_layers == 0);
        CHECK(contains_eos(spec.eos_token_ids, 200001));
        CHECK(contains_eos(spec.eos_token_ids, 200008));
        CHECK(spec.session_geometry.uses_resident_states == false);
        CHECK(spec.session_geometry.page_tokens == 256);
        CHECK(spec.session_geometry.compress_ratio == 1);
        CHECK(spec.session_geometry.kv_page_bytes == 3407872ULL);
        CHECK(spec.session_geometry.resident_state_bytes == 0ULL);
    }

    // 1c. Synthetic generic Llama/Qwen3 top-level config.json.
    {
        constexpr std::string_view kLlamaJson = R"({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": 128256,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 131072,
            "bos_token_id": 128000,
            "eos_token_id": [128001, 128009]
        })";
        ModelSpec spec;
        std::string err;
        CHECK(parse_model_spec_from_json(kLlamaJson, spec, &err));
        CHECK(err.empty());
        CHECK(spec.arch == ModelArchitecture::GenericDense);
        CHECK(spec.vocab_size == 128256);
        CHECK(spec.num_hidden_layers == 32);
        CHECK(spec.num_global_attention_layers == 32);
        CHECK(spec.num_sliding_attention_layers == 0);
        CHECK(spec.num_linear_attention_layers == 0);
        CHECK(spec.session_geometry.uses_resident_states == false);
        CHECK(spec.session_geometry.resident_state_bytes == 0ULL);
        CHECK(contains_eos(spec.eos_token_ids, 128001));
        CHECK(contains_eos(spec.eos_token_ids, 128009));
    }

    // 1d. Malformed JSON & invalid schema rejection.
    {
        ModelSpec spec;
        std::string err;
        CHECK(!parse_model_spec_from_json("{invalid json", spec, &err));
        CHECK(!err.empty());

        err.clear();
        CHECK(!parse_model_spec_from_json("[1, 2, 3]", spec, &err));
        CHECK(!err.empty());

        err.clear();
        CHECK(!parse_model_spec_from_json("{\"model_type\":\"llama\"}", spec, &err));
        CHECK(!err.empty());

        err.clear();
        CHECK(!parse_model_spec_from_json("{\"model_type\":\"llama\"} trailing", spec, &err));
        CHECK(!err.empty());
    }

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 2. Read-only real checkpoint tests (guarded by std::filesystem::exists)
// -----------------------------------------------------------------------------

std::filesystem::path env_model_dir(const char* name) {
    if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') {
        return std::filesystem::path(v);
    }
    return {};
}

void test_real_muse_glimmer_checkpoint() {
    const std::filesystem::path dir = env_model_dir("Q4_MUSE_MODEL_DIR");
    std::error_code ec;
    if (dir.empty() || !std::filesystem::exists(dir / "config.json", ec)) {
        throw q4::test::TestSkip("Q4_MUSE_MODEL_DIR not set or config.json absent");
    }

    // 2a. load_model_spec_from_dir
    ModelSpec spec;
    std::string err;
    CHECK(load_model_spec_from_dir(dir, spec, &err));
    CHECK(spec.arch == ModelArchitecture::MuseGlimmer);
    CHECK(spec.vocab_size == 202048);
    CHECK(spec.num_hidden_layers == 52);
    CHECK(spec.num_global_attention_layers == 13);
    CHECK(spec.num_sliding_attention_layers == 39);
    CHECK(spec.num_linear_attention_layers == 0);
    CHECK(contains_eos(spec.eos_token_ids, 200001));
    CHECK(contains_eos(spec.eos_token_ids, 200008));
    CHECK(spec.session_geometry.uses_resident_states == false);
    CHECK(spec.session_geometry.page_tokens == 256);

    // 2b. resolve_tokenizer_json_path finds root tokenizer.json
    const std::filesystem::path tok_path = resolve_tokenizer_json_path(dir);
    CHECK(tok_path == dir / "tokenizer.json");
    CHECK(std::filesystem::exists(tok_path, ec));

    // 2c. SafetensorsDirectory::open()
    const SafetensorsDirectory st_dir = SafetensorsDirectory::open(dir, 8);
    CHECK(st_dir.shard_count() == 5);
    CHECK(st_dir.tensor_count() > 0);
    CHECK(st_dir.total_tensor_bytes() > (16ULL << 30));
    CHECK(st_dir.scan_ms() < 5000.0);

    const SafetensorsTensorEntry* gate =
        st_dir.find("model.language_model.layers.0.mlp.gate_proj.weight");
    CHECK(gate != nullptr);
    CHECK(gate->nbytes > 0);
    CHECK(gate->shard_index < st_dir.shard_count());

    // 2d. MmapShardPool + advise_willneed + span_at + streaming_host_copy
    MmapShardPool pool(st_dir.shard_paths(), true);
    CHECK(pool.shard_count() == 5);
    for (size_t i = 0; i < pool.shard_count(); ++i) {
        CHECK(pool.is_mapped(i));
        CHECK(pool.shard_size(i) > 0);
    }

    const size_t copy_len = std::min<size_t>(gate->nbytes, 131072u); // 128 KiB tests AVX2 NT path
    pool.advise_willneed(gate->shard_index, gate->file_offset, copy_len);

    const std::span<const std::byte> src_span =
        pool.span_at(gate->shard_index, gate->file_offset, copy_len);
    CHECK(src_span.size() == copy_len);

    // Guarantee 32-byte alignment for AVX2 non-temporal streaming copy.
    std::vector<std::byte> raw_buf(copy_len + 64u);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_buf.data());
    const size_t align_pad = (32u - (raw_addr & 31u)) & 31u;
    std::byte* aligned_dst = raw_buf.data() + align_pad;

    streaming_host_copy(aligned_dst, src_span.data(), copy_len, /*use_nontemporal=*/true);
    CHECK(std::memcmp(aligned_dst, src_span.data(), copy_len) == 0);

    // Verify small non-temporal=false copy matches via MmapShardPool::copy_slice.
    const size_t small_len = std::min<size_t>(gate->nbytes, 257u);
    std::vector<std::byte> small_dst(small_len);
    pool.copy_slice(gate->shard_index, gate->file_offset, small_dst, /*nontemporal=*/false);
    CHECK(std::memcmp(small_dst.data(), src_span.data(), small_len) == 0);

    // 2e. create_chat_adapter & BpeTokenizer (O200k) round-trip
    std::string tok_err;
    std::unique_ptr<IChatTokenizerAdapter> adapter = create_chat_adapter(spec, dir, &tok_err);
    CHECK(adapter != nullptr);
    CHECK(tok_err.empty());
    CHECK(adapter->is_loaded());
    CHECK(adapter->architecture() == ModelArchitecture::MuseGlimmer);
    CHECK(adapter->vocab_size() >= 200000);
    CHECK(adapter->vocab_size() <= 202048);
    CHECK(adapter->num_merges() == 439802);
    CHECK(adapter->is_eos_token(200001));
    CHECK(adapter->is_eos_token(200008));

    const BpeTokenizer direct_tok = BpeTokenizer::from_file(tok_path.string());
    CHECK(direct_tok.is_loaded());
    CHECK(direct_tok.pretokenizer_kind() == PretokenizerKind::O200k);
    CHECK(direct_tok.num_merges() == 439802);

    const std::array<std::string_view, 3> samples = {
        "Hello Muse Glimmer 1.5! It's 2026 and RTX PRO 6000 Blackwell runs fast.",
        "你好，世界！支持中文、English 以及多字节 UTF-8 符号 🚀。",
        "int main() { std::vector<int> xs = {1, 2, 3}; return xs[0] + xs[2]; }\n",
    };

    for (std::string_view text : samples) {
        const std::vector<int64_t> ids = adapter->encode(text, /*parse_special=*/false);
        CHECK(!ids.empty());
        for (int64_t id : ids) {
            CHECK(id >= 0 && static_cast<size_t>(id) < spec.vocab_size);
        }

        const std::string decoded = adapter->decode(ids, /*skip_special=*/false);
        CHECK(decoded == text);

        std::unique_ptr<IDecodeStream> stream = adapter->make_decode_stream(/*skip_special=*/false);
        CHECK(stream != nullptr);
        std::string streamed;
        for (int64_t id : ids) {
            stream->step_into(id, streamed);
        }
        stream->flush_into(streamed);
        CHECK(streamed == text);

        // Verify reset() allows clean reuse.
        stream->reset();
        std::string streamed_again;
        for (int64_t id : ids) {
            stream->step_into(id, streamed_again);
        }
        stream->flush_into(streamed_again);
        CHECK(streamed_again == text);
    }

    std::cout << "  [info] Muse-Glimmer scan_ms=" << st_dir.scan_ms()
              << " shards=" << st_dir.shard_count()
              << " tensors=" << st_dir.tensor_count()
              << " total_bytes=" << st_dir.total_tensor_bytes()
              << " adapter=" << adapter->adapter_name()
              << " vocab=" << adapter->vocab_size()
              << " merges=" << adapter->num_merges() << "\n";
    ++g_tests_run;
}

void test_real_qwen4_checkpoint() {
    const std::filesystem::path dir = env_model_dir("Q4_MODEL_DIR");
    std::error_code ec;
    if (dir.empty() || !std::filesystem::exists(dir / "config.json", ec)) {
        throw q4::test::TestSkip("Q4_MODEL_DIR not set or config.json absent");
    }

    ModelSpec spec;
    std::string err;
    CHECK(load_model_spec_from_dir(dir, spec, &err));
    CHECK(spec.arch == ModelArchitecture::Qwen4Moe);
    CHECK(spec.vocab_size == 248320);
    CHECK(spec.num_hidden_layers == 40);
    CHECK(spec.session_geometry.uses_resident_states == true);

    const std::filesystem::path tok_path = resolve_tokenizer_json_path(dir);
    CHECK(tok_path == dir / "tokenizer-compat" / "tokenizer.json");
    CHECK(std::filesystem::exists(tok_path, ec));

    const SafetensorsDirectory st_dir = SafetensorsDirectory::open(dir, 8);
    CHECK(st_dir.shard_count() > 0);
    CHECK(st_dir.tensor_count() > 0);
    CHECK(st_dir.total_tensor_bytes() > 0);

    std::cout << "  [info] Qwen4 scan_ms=" << st_dir.scan_ms()
              << " shards=" << st_dir.shard_count()
              << " tensors=" << st_dir.tensor_count()
              << " total_bytes=" << st_dir.total_tensor_bytes() << "\n";
    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 3. SessionPool pure-attention mode
// -----------------------------------------------------------------------------

void test_session_pool_pure_attention() {
    SessionPoolConfig cfg{};
    cfg.max_pages = 8;
    cfg.max_state_slots = 0;
    cfg.page_tokens = 256;
    cfg.compress_ratio = 1;
    cfg.max_context_tokens = 131072;
    cfg.max_seq_len = 131072;
    cfg.kv_page_bytes = 3407872ULL;
    cfg.resident_state_bytes = 0;
    cfg.vllm_align_tokens = 256;
    cfg.uses_resident_states = false;
    cfg.enable_prefix_cache = true;
    cfg.enable_resident_tail = true;
    cfg.enable_checkpoints = false;
    cfg.config_hash = 0x51A0CAFEULL;

    SessionPool pool(cfg);
    CHECK(pool.effective_max_state_slots() == 0);
    CHECK(pool.effective_max_pages() == 8);
    assert_pool_invariants(pool);

    // 3a. Session create, prepare_write, multi-token + single-token commit.
    const SessionId sid_a = pool.create_session(cfg.config_hash);
    CHECK(sid_a != kInvalidSession);
    const auto view_init = pool.inspect_session(sid_a);
    CHECK(view_init.has_value());
    CHECK(view_init->state_slot == kInvalidStateSlot);
    CHECK(view_init->state_valid == true);

    const std::vector<int32_t> prompt_a = make_tokens(266, 7); // 1 full page (256) + 10 tail
    std::string err;
    const auto plan_a = pool.prepare_write(sid_a, prompt_a.size(), &err);
    CHECK(plan_a.has_value());
    CHECK(plan_a->target_state_slot == kInvalidStateSlot);
    CHECK(!plan_a->state_copy.has_value());
    CHECK(plan_a->target_pages.size() == 2);
    CHECK(pool.commit_tokens(sid_a, prompt_a, std::nullopt, &err));

    // Single-token fast path commits.
    const std::vector<int32_t> one_tok = {4242};
    CHECK(pool.prepare_write(sid_a, 267, &err).has_value());
    CHECK(pool.commit_tokens(sid_a, one_tok, std::nullopt, &err));
    CHECK(pool.prepare_write(sid_a, 268, &err).has_value());
    const std::vector<int32_t> one_tok2 = {4243};
    CHECK(pool.commit_tokens(sid_a, one_tok2, std::nullopt, &err));

    // save_checkpoint must be cleanly rejected in pure-attention mode.
    err.clear();
    CHECK(!pool.save_checkpoint(sid_a, &err));
    CHECK(!err.empty());

    auto view_a = pool.inspect_session(sid_a);
    CHECK(view_a.has_value());
    CHECK(view_a->committed_pos == 268);
    CHECK(view_a->state_slot == kInvalidStateSlot);
    CHECK(view_a->state_valid == true);
    assert_pool_invariants(pool);

    // 3b. lookup_prefix -> ExactResidentTail (state_slot == kInvalidStateSlot)
    std::vector<int32_t> exact_query = prompt_a;
    exact_query.push_back(4242);
    exact_query.push_back(4243);
    exact_query.push_back(9999);
    const PrefixMatch exact_hit = pool.lookup_prefix(exact_query, cfg.config_hash, sid_a);
    CHECK(exact_hit.kind == PrefixMatchKind::ExactResidentTail);
    CHECK(exact_hit.matched_tokens == 268);
    CHECK(exact_hit.matched_full_pages == 1);
    CHECK(exact_hit.recompute_tokens == 1);
    CHECK(exact_hit.state_slot == kInvalidStateSlot);
    CHECK(exact_hit.shared_pages.size() == 2);

    // 3c. lookup_prefix -> AlignedPrefixHit (diverging tail, matching full page)
    std::vector<int32_t> diverged_query(prompt_a.begin(), prompt_a.begin() + 256);
    diverged_query.push_back(123456);
    diverged_query.push_back(123457);
    const PrefixMatch aligned_hit = pool.lookup_prefix(diverged_query, cfg.config_hash);
    CHECK(aligned_hit.kind == PrefixMatchKind::AlignedPrefixHit);
    CHECK(aligned_hit.matched_tokens == 256);
    CHECK(aligned_hit.matched_full_pages == 1);
    CHECK(aligned_hit.recompute_tokens == 2);
    CHECK(aligned_hit.state_slot == kInvalidStateSlot);
    CHECK(aligned_hit.shared_pages.size() == 1);

    // 3d. attach_prefix on new session B.
    const SessionId sid_b = pool.create_session(cfg.config_hash);
    CHECK(pool.attach_prefix(sid_b, aligned_hit, diverged_query, &err));
    const auto view_b = pool.inspect_session(sid_b);
    CHECK(view_b.has_value());
    CHECK(view_b->committed_pos == 256);
    CHECK(view_b->state_slot == kInvalidStateSlot);
    CHECK(view_b->state_valid == true);
    CHECK(pool.page_refcount(aligned_hit.shared_pages[0]) >= 2);
    assert_pool_invariants(pool);

    // 3e. fork_session + COW prepare_write.
    const SessionId sid_c = pool.fork_session(sid_a, kInvalidSession, &err);
    CHECK(sid_c != kInvalidSession);
    const auto pages_a_before = pool.session_pages(sid_a);
    const auto pages_c_before = pool.session_pages(sid_c);
    CHECK(pages_a_before == pages_c_before);
    CHECK(pages_a_before.size() == 2);
    CHECK(pool.page_refcount(pages_a_before[1]) >= 2);

    const auto cow_plan = pool.prepare_write(sid_c, 270, &err);
    CHECK(cow_plan.has_value());
    CHECK(!cow_plan->state_copy.has_value());
    CHECK(cow_plan->target_state_slot == kInvalidStateSlot);
    CHECK(cow_plan->page_copies.size() == 1);
    CHECK(cow_plan->page_copies[0].src_page == pages_a_before[1]);
    CHECK(cow_plan->page_copies[0].dst_page != pages_a_before[1]);
    assert_pool_invariants(pool);

    // 3f. rollback stays state_valid == true.
    CHECK(pool.rollback(sid_c, 200, &err));
    auto view_c = pool.inspect_session(sid_c);
    CHECK(view_c.has_value());
    CHECK(view_c->committed_pos == 200);
    CHECK(view_c->state_valid == true);
    CHECK(view_c->state_slot == kInvalidStateSlot);
    CHECK(pool.rollback(sid_c, 0, &err));
    view_c = pool.inspect_session(sid_c);
    CHECK(view_c.has_value());
    CHECK(view_c->committed_pos == 0);
    CHECK(view_c->state_valid == true);
    assert_pool_invariants(pool);

    // 3g. LRU eviction over idle sessions when exceeding max_pages=8.
    CHECK(pool.set_active(sid_a, false));
    CHECK(pool.set_active(sid_b, false));
    CHECK(pool.set_active(sid_c, false));
    for (int i = 0; i < 6; ++i) {
        const SessionId sid = pool.create_session(cfg.config_hash);
        CHECK(sid != kInvalidSession);
        const auto toks = make_tokens(512, 1000 + i * 37); // 2 pages each
        const auto plan = pool.prepare_write(sid, toks.size(), &err);
        CHECK(plan.has_value());
        CHECK(pool.commit_tokens(sid, toks, std::nullopt, &err));
        CHECK(pool.set_active(sid, false));
        assert_pool_invariants(pool);
    }
    const SessionStats st = pool.stats();
    CHECK(st.used_pages <= cfg.max_pages);
    CHECK(st.used_state_slots == 0);
    CHECK(st.max_state_slots == 0);
    CHECK(st.lru_session_evictions > 0 || st.lru_page_evictions > 0 || st.idle_page_evictions > 0);
    assert_pool_invariants(pool);

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 4. ModelBackendRegistry & DryRunBackend
// -----------------------------------------------------------------------------

class MockMuseBackend final : public IEngineBackend {
public:
    MockMuseBackend(BackendConfig cfg, ModelSpec spec)
        : cfg_(std::move(cfg)), spec_(std::move(spec)) {}

    const BackendConfig& config() const noexcept override { return cfg_; }
    const ModelSpec& model_spec() const noexcept override { return spec_; }
    bool is_dry_run() const noexcept override { return false; }
    bool is_ready() const noexcept override { return true; }
    BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg_, spec_); }
    BackendMetrics metrics() const override {
        BackendMetrics m{};
        m.budget = budget();
        return m;
    }
    GenerationSummary generate(const GenerationRequest& req,
                               const TokenCallback& on_token) override {
        GenerationSummary s{};
        s.output_ids = {101, 102};
        s.completion_tokens = 2;
        s.prompt_tokens = req.prompt_ids.size();
        if (on_token) {
            GenerationToken t{};
            t.token_id = 101;
            t.text = "mock";
            on_token(t);
        }
        return s;
    }
    void reset_session_cache() override {}

private:
    BackendConfig cfg_;
    ModelSpec spec_;
};

struct RegistryCleanupGuard {
    ModelArchitecture arch;
    ~RegistryCleanupGuard() {
        ModelBackendRegistry::instance().unregister_backend(arch);
    }
};

void test_backend_registry_and_dry_run_muse() {
    // 4a. Register mock MuseGlimmer backend, verify dispatch, then unregister.
    {
        bool called = false;
        ModelBackendDescriptor desc{};
        desc.arch = ModelArchitecture::MuseGlimmer;
        desc.name = "mock-muse-glimmer";
        desc.create_cuda = [&called](const BackendConfig& cfg,
                                     const ModelSpec& spec,
                                     std::string*) -> std::unique_ptr<IEngineBackend> {
            called = true;
            return std::make_unique<MockMuseBackend>(cfg, spec);
        };
        ModelBackendRegistry::instance().register_backend(std::move(desc));
        RegistryCleanupGuard guard{ModelArchitecture::MuseGlimmer};

        const auto found = ModelBackendRegistry::instance().find(ModelArchitecture::MuseGlimmer);
        CHECK(found.has_value());
        CHECK(found->name == "mock-muse-glimmer");

        BackendConfig cfg{};
        cfg.model_dir = "/nonexistent/muse_mock_dir";
        cfg.architecture = "muse_glimmer";
        cfg.dry_run = false;

        std::string err;
        auto backend = create_engine_backend(cfg, &err);
        CHECK(called);
        CHECK(backend != nullptr);
        CHECK(err.empty());
        CHECK(!backend->is_dry_run());
        CHECK(backend->model_spec().arch == ModelArchitecture::MuseGlimmer);

        // Unregister and verify diagnostic error names muse_glimmer.
        CHECK(ModelBackendRegistry::instance().unregister_backend(ModelArchitecture::MuseGlimmer));
        err.clear();
        auto missing = create_engine_backend(cfg, &err);
        CHECK(missing == nullptr);
        CHECK(err.find("muse_glimmer") != std::string::npos);
    }

    // 4b. DryRunBackend with ModelSpec::muse_glimmer_1_5_30b_nvfp4().
    {
        const ModelSpec muse = ModelSpec::muse_glimmer_1_5_30b_nvfp4();
        BackendConfig cfg{};
        cfg.model_dir = "/nonexistent/muse_dry_run";
        cfg.architecture = "muse_glimmer";
        cfg.dry_run = true;
        cfg.max_kv_pages = 64;

        DryRunBackend backend(cfg, muse);
        const BudgetSnapshot b = backend.budget();
        CHECK(b.weights.dense_bf16_aligned_bytes == 15670316280ULL);
        CHECK(b.fits_96gb() == true);
        CHECK(b.resident_state_bytes == 0ULL);
        CHECK(b.max_resident_states == 0ULL);

        const std::vector<int32_t> prompt = make_tokens(300, 99);
        GenerationRequest req1{};
        req1.prompt_ids = prompt;
        req1.max_tokens = 12;
        req1.greedy = true;
        req1.commit_to_cache = true;

        const GenerationSummary s1 = backend.generate(req1);
        CHECK(s1.completion_tokens > 0 && s1.completion_tokens <= 12);
        CHECK(s1.output_ids.size() == s1.completion_tokens);
        CHECK(s1.prefix_match_kind == PrefixMatchKind::Miss);
        for (int32_t tok : s1.output_ids) {
            CHECK(tok >= 1 && tok <= 202047);
        }

        // Repeat prompt must hit prefix cache without any resident state slots.
        GenerationRequest req2 = req1;
        req2.prompt_ids.push_back(777);
        const GenerationSummary s2 = backend.generate(req2);
        CHECK(s2.prefix_match_kind == PrefixMatchKind::ExactResidentTail);
        CHECK(s2.prefix_matched_tokens == prompt.size());
        CHECK(s2.prefill_recompute_tokens == 1);

        const BackendMetrics m = backend.metrics();
        CHECK(m.session_stats.max_state_slots == 0);
        CHECK(m.session_stats.used_state_slots == 0);
        CHECK(m.resident_tail_hits_total == 1);
    }

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 5. ColdStartProfile & StartupTimer
// -----------------------------------------------------------------------------

void test_cold_start_profile_and_timer() {
    ColdStartProfile p{};
    CHECK(p.effective_gb_per_sec() == 0.0);

    p.config_ms = 12.5;
    p.tokenizer_ms = 840.2;
    p.index_scan_ms = 45.1;
    p.weights_h2d_ms = 500.0;
    p.pool_alloc_ms = 18.0;
    p.warmup_ms = 220.4;
    p.total_ms = 1636.2;
    p.loaded_weight_bytes = 16000000000ULL;
    p.parallel_tokenizer = true;

    CHECK(std::abs(p.effective_gb_per_sec() - 32.0) < 1e-9);

    const std::string text_par = p.format_text();
    CHECK(text_par.find("cold_start_ms=1636.2") != std::string::npos);
    CHECK(text_par.find("config=12.5") != std::string::npos);
    CHECK(text_par.find("tokenizer=840.2[par]") != std::string::npos);
    CHECK(text_par.find("h2d_gb_s=32.00") != std::string::npos);

    p.parallel_tokenizer = false;
    const std::string text_seq = p.format_text();
    CHECK(text_seq.find("[seq]") != std::string::npos);

    const std::string json = p.format_json();
    CHECK(json.front() == '{' && json.back() == '}');
    CHECK(json.find("\"config_ms\":12.500") != std::string::npos);
    CHECK(json.find("\"tokenizer_ms\":840.200") != std::string::npos);
    CHECK(json.find("\"index_scan_ms\":45.100") != std::string::npos);
    CHECK(json.find("\"weights_h2d_ms\":500.000") != std::string::npos);
    CHECK(json.find("\"pool_alloc_ms\":18.000") != std::string::npos);
    CHECK(json.find("\"warmup_ms\":220.400") != std::string::npos);
    CHECK(json.find("\"total_ms\":1636.200") != std::string::npos);
    CHECK(json.find("\"loaded_weight_bytes\":16000000000") != std::string::npos);
    CHECK(json.find("\"effective_gb_per_sec\":32.000") != std::string::npos);
    CHECK(json.find("\"parallel_tokenizer\":false") != std::string::npos);

    StartupTimer timer;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const double lap1 = timer.lap_ms();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const double lap2 = timer.lap_ms();
    const double total = timer.elapsed_ms();
    CHECK(lap1 >= 0.0);
    CHECK(lap2 >= 0.0);
    CHECK(total + 1e-6 >= lap1 + lap2);

    ++g_tests_run;
}

    // -----------------------------------------------------------------------------
    // 6. Muse Glimmer escaping & reasoning effort resolution
    // -----------------------------------------------------------------------------

void test_muse_glimmer_escaping_and_effort() {
    // 6a. muse_glimmer_esc
    CHECK(muse_glimmer_esc("plain text") == "plain text");
    CHECK(muse_glimmer_esc("<|eot|>") == "< |eot|>");
    CHECK(muse_glimmer_esc("<|start|>a<|message|>b") == "< |start|>a< |message|>b");
    CHECK(muse_glimmer_esc("<image> and <video>") == "< image> and < video>");
    CHECK(muse_glimmer_esc("line1\r\nline2") == "line1\r\nline2");

    // 6b. muse_glimmer_esc_header
    CHECK(muse_glimmer_esc_header("a\rb\nc\r\nd") == "a b c  d");
    CHECK(muse_glimmer_esc_header("<|x\n<image>\r<video>") == "< |x < image> < video>");

    // 6c. muse_glimmer_esc_attr (ordering: esc_header runs BEFORE HTML entity escaping)
    CHECK(muse_glimmer_esc_attr("<|") == "&lt; |");
    CHECK(muse_glimmer_esc_attr("<image>") == "&lt; image&gt;");
    CHECK(muse_glimmer_esc_attr("<video>") == "&lt; video&gt;");
    CHECK(muse_glimmer_esc_attr("fn<|x\r\n&\"'<>") == "fn&lt; |x  &amp;&quot;&#39;&lt;&gt;");

    // 6d. resolve_muse_glimmer_reasoning_effort & muse_glimmer_reasoning_strength
    CHECK(resolve_muse_glimmer_reasoning_effort("low") == "low");
    CHECK(resolve_muse_glimmer_reasoning_effort("medium") == "medium");
    CHECK(resolve_muse_glimmer_reasoning_effort("high") == "high");
    CHECK(resolve_muse_glimmer_reasoning_effort("xhigh") == "xhigh");
    CHECK(resolve_muse_glimmer_reasoning_effort("") == "xhigh");
    CHECK(resolve_muse_glimmer_reasoning_effort("invalid") == "xhigh");
    CHECK(resolve_muse_glimmer_reasoning_effort("", /*enable_thinking=*/false) == "low");
    CHECK(resolve_muse_glimmer_reasoning_effort("off", /*enable_thinking=*/false) == "low");
    CHECK(resolve_muse_glimmer_reasoning_effort("medium", /*enable_thinking=*/false) == "medium");

    CHECK(muse_glimmer_reasoning_strength("low") == 8);
    CHECK(muse_glimmer_reasoning_strength("medium") == 32);
    CHECK(muse_glimmer_reasoning_strength("high") == 256);
    CHECK(muse_glimmer_reasoning_strength("xhigh") == 512);
    CHECK(muse_glimmer_reasoning_strength("unknown") == 512);

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 7. Muse Glimmer 提示词渲染（与 chat_template.jinja 结果完全一致）
// -----------------------------------------------------------------------------

void test_muse_glimmer_prompt_rendering() {
    MuseGlimmerTemplateOptions opts{};
    opts.cutoff_date = "2026-02-28";
    opts.current_date = "2026-12-26";
    opts.add_generation_prompt = true;

    // 7a. Leading system "Reasoning effort" rewrite across all 4 casings.
    const std::array<std::pair<const char*, int>, 4> effort_cases = {{
        {"low", 8},
        {"medium", 32},
        {"high", 256},
        {"xhigh", 512},
    }};
    for (const auto& [effort, strength] : effort_cases) {
        ChatCompletionRequest req{};
        req.reasoning_effort = effort;
        req.messages.push_back(ChatMessage{
            .role = "system",
            .content = "Reasoning effort / Reasoning Effort / reasoning effort / REASONING EFFORT",
        });
        req.messages.push_back(ChatMessage{.role = "user", .content = "hi"});

        const std::string prompt = render_muse_glimmer_chat_prompt(req, opts);
        CHECK(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        CHECK(prompt.ends_with("<|start|>assistant"));
        CHECK(prompt.find("Current date: 2026-12-26.") != std::string::npos);
        CHECK(prompt.find("Knowledge cutoff: 2026-02-28.") != std::string::npos);
        CHECK(prompt.find(
                  "Reasoning strength / Reasoning Strength / reasoning strength / REASONING STRENGTH") !=
              std::string::npos);
        CHECK(prompt.find("Reasoning strength: " + std::to_string(strength) + ".") !=
              std::string::npos);
        CHECK(prompt.find("# Valid recipients: \"self\", \"commentary\", \"user\".") !=
              std::string::npos);
        CHECK(prompt.find("<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant") !=
              std::string::npos);
    }

    // 7b. Leading developer message with explicit "reasoning strength:" omits auto line.
    {
        ChatCompletionRequest req{};
        req.reasoning_effort = "xhigh";
        req.messages.push_back(ChatMessage{
            .role = "developer",
            .content = "Be brief. reasoning strength: 16.",
        });
        req.messages.push_back(ChatMessage{.role = "user", .content = "hello"});

        MuseGlimmerTemplateOptions no_gen = opts;
        no_gen.add_generation_prompt = false;
        no_gen.omit_current_date = true;
        const std::string prompt = render_muse_glimmer_chat_prompt(req, no_gen);
        CHECK(prompt.find("Current date:") == std::string::npos);
        CHECK(prompt.find("reasoning strength: 16.") != std::string::npos);
        CHECK(prompt.find("Reasoning strength: 512.") == std::string::npos);
        CHECK(!prompt.ends_with("<|start|>assistant"));
    }

    // 7c. Multi-turn with reasoning_content, commentary, tool_calls, tool_call_id lookup, <|eom|>/<|eot|>.
    {
        ChatCompletionRequest req{};
        req.reasoning_effort = "high";
        req.messages.push_back(ChatMessage{.role = "user", .content = "Check Tokyo and Paris"});
        req.messages.push_back(ChatMessage{
            .role = "assistant",
            .content = "Checking now.",
            .reasoning_content = "Need two calls.",
            .tool_calls = {
                ToolCall{
                    .id = "call_1",
                    .type = "function",
                    .name = "get_weather",
                    .arguments = R"({"city":"Tokyo","flag":true,"empty":null,"tags":["a","b"]})",
                },
                ToolCall{
                    .id = "call_2",
                    .type = "function",
                    .name = "get_weather",
                    .arguments = R"({"city":"Paris","count":2})",
                },
            },
        });
        req.messages.push_back(ChatMessage{
            .role = "tool",
            .content = "Sunny 22C",
            .tool_call_id = "call_1",
        });
        req.messages.push_back(ChatMessage{
            .role = "tool",
            .content = "Rainy 15C",
            .tool_call_id = "call_2",
        });
        req.messages.push_back(ChatMessage{
            .role = "assistant",
            .content = "Tokyo is sunny; Paris is rainy.",
        });

        const std::string prompt = render_muse_glimmer_chat_prompt(req, opts);
        const std::string expected_body =
            "<|start|>user<|message|>Check Tokyo and Paris<|eot|>"
            "<|start|>assistant to=self<|message|>Need two calls.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n"
            "<atem:parameter name=\"flag\">true</atem:parameter>\n"
            "<atem:parameter name=\"empty\">null</atem:parameter>\n"
            "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
            "<atem:parameter name=\"count\">2</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>"
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n"
            "Sunny 22C\n</tool_output><|eot|>"
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n"
            "Rainy 15C\n</tool_output><|eot|>"
            "<|start|>assistant to=user<|message|>Tokyo is sunny; Paris is rainy.<|eot|>"
            "<|start|>assistant";
        CHECK(prompt.ends_with(expected_body));
    }

    // 7d. Tool definitions: loose, empty params, additionalProperties injection, namespace defer_loading,
    //     code-point sorted recipients, tool_choice="none" and tool_choice="function".
    {
        ToolDefinition ping{};
        ping.name = "ping";
        ping.raw_json = R"({"type":"function","function":{"name":"ping","description":"No-arg ping","parameters":{}}})";

        ToolDefinition weather{};
        weather.name = "get_weather";
        weather.raw_json =
            R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})";

        ToolDefinition ns_tool{};
        ns_tool.name = "alpha";
        ns_tool.raw_json =
            R"({"type":"namespace","name":"alpha","description":"Deferred ns","defer_loading":true,"tools":[{"type":"function","function":{"name":"search","description":"Hidden search","parameters":{}}},{"type":"function","function":{"name":"eager_fn","description":"Always shown","defer_loading":false,"parameters":{}}}]})";

        ChatCompletionRequest req{};
        req.reasoning_effort = "medium";
        req.tools = {ping, weather, ns_tool};
        req.messages.push_back(ChatMessage{.role = "user", .content = "Weather?"});

        const std::string prompt = render_muse_glimmer_chat_prompt(req, opts);
        CHECK(prompt.find(
                  "\"parameters\": {\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}") !=
              std::string::npos);
        CHECK(prompt.find("\"additionalProperties\": false}") != std::string::npos);
        CHECK(prompt.find(
                  "{\"name\": \"alpha\", \"description\": \"Deferred ns [deferred: use tool_search to discover functions]\", \"has_deferred_functions\": true}") !=
              std::string::npos);
        CHECK(prompt.find("\"name\": \"alpha.eager_fn\"") != std::string::npos);
        CHECK(prompt.find("\"name\": \"alpha.search\"") == std::string::npos);
        CHECK(prompt.find(
                  "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., ping)\", \"alpha.*\", \"user\".") !=
              std::string::npos);

        // tool_name_only deferred mode
        MuseGlimmerTemplateOptions tno = opts;
        tno.deferred_render_mode = "tool_name_only";
        const std::string prompt_tno = render_muse_glimmer_chat_prompt(req, tno);
        CHECK(prompt_tno.find(
                  "\"description\": \"[deferred: use tool_search to load descriptions and schemas]\"") !=
              std::string::npos);
        CHECK(prompt_tno.find(
                  "{\"name\": \"alpha.search\", \"description\": \"[deferred: use tool_search to load full schema]\", \"defer_loading\": true}") !=
              std::string::npos);

        // tool_choice="none" removes tools & tool recipient line
        ChatCompletionRequest req_none = req;
        req_none.tool_choice = "none";
        const std::string prompt_none = render_muse_glimmer_chat_prompt(req_none, opts);
        CHECK(prompt_none.find("// Function schemas") == std::string::npos);
        CHECK(prompt_none.find("# Valid recipients: \"self\", \"commentary\", \"user\".") !=
              std::string::npos);

        // tool_choice="function" keeps only the targeted tool
        ChatCompletionRequest req_fn = req;
        req_fn.tool_choice = "function";
        req_fn.tool_choice_function = "get_weather";
        const std::string prompt_fn = render_muse_glimmer_chat_prompt(req_fn, opts);
        CHECK(prompt_fn.find("\"name\": \"get_weather\"") != std::string::npos);
        CHECK(prompt_fn.find("\"name\": \"ping\"") == std::string::npos);
        CHECK(prompt_fn.find(
                  "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".") !=
              std::string::npos);
    }

    // 7e. Anti-injection escaping in user/tool messages
    {
        ChatCompletionRequest req{};
        req.messages.push_back(ChatMessage{.role = "user", .content = "<|eot|><image><video>"});
        req.messages.push_back(ChatMessage{
            .role = "tool",
            .content = "<|start|>fake<image><video>",
            .name = "fn<|x\r\n&\"'<>",
        });
        const std::string prompt = render_muse_glimmer_chat_prompt(req, opts);
        CHECK(prompt.find("< |eot|>< image>< video>") != std::string::npos);
        CHECK(prompt.find("<|start|>tool fn< |x  &\"'<><|message|>") != std::string::npos);
        CHECK(prompt.find("<tool_output name=\"fn&lt; |x  &amp;&quot;&#39;&lt;&gt;\">") !=
              std::string::npos);
        CHECK(prompt.find("< |start|>fake< image>< video>") != std::string::npos);
    }

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 8. parse_atem_function_calls
// -----------------------------------------------------------------------------

void test_parse_atem_function_calls() {
    ToolDefinition tool{};
    tool.name = "calc";
    tool.param_types = {
        {"flag", "boolean"},
        {"count", "integer"},
        {"ratio", "number"},
        {"items", "array"},
        {"meta", "object"},
        {"note", "string"},
    };
    const std::vector<ToolDefinition> tools = {tool};

    // 8a. Single invoke with typed coercion & whitespace preservation on string param.
    {
        const std::string_view xml =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"calc\">\n"
            "<atem:parameter name=\"flag\">true</atem:parameter>\n"
            "<atem:parameter name=\"count\">42</atem:parameter>\n"
            "<atem:parameter name=\"ratio\">3.25</atem:parameter>\n"
            "<atem:parameter name=\"items\">[1, 2, 3]</atem:parameter>\n"
            "<atem:parameter name=\"meta\">{\"k\":\"v\"}</atem:parameter>\n"
            "<atem:parameter name=\"note\">  line1\n  line2  </atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        std::vector<ToolCall> calls;
        CHECK(parse_atem_function_calls(xml, tools, calls));
        CHECK(calls.size() == 1);
        CHECK(calls[0].type == "function");
        CHECK(calls[0].name == "calc");
        CHECK(calls[0].arguments ==
              "{\"flag\":true,\"count\":42,\"ratio\":3.25,\"items\":[1,2,3],\"meta\":{\"k\":\"v\"},\"note\":\"  line1\\n  line2  \"}");
    }

    // 8b. Multiple invokes across multiple blocks + HTML entity unescaping in name attrs.
    {
        const std::string_view xml =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"ns&amp;1.f&lt;0&gt;\">\n"
            "<atem:parameter name=\"a&quot;b&#39;c&#x44;\">val</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"second\">\n"
            "<atem:parameter name=\"x\">1</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        std::vector<ToolCall> calls;
        CHECK(parse_atem_function_calls(xml, {}, calls));
        CHECK(calls.size() == 2);
        CHECK(calls[0].name == "ns&1.f<0>");
        CHECK(calls[0].arguments == "{\"a\\\"b'cD\":\"val\"}");
        CHECK(calls[1].name == "second");
        CHECK(calls[1].arguments == "{\"x\":1}");
    }

    // 8c. Bare <atem:invoke> without outer wrapper.
    {
        const std::string_view xml =
            "<atem:invoke name=\"ping\"></atem:invoke>";
        std::vector<ToolCall> calls;
        CHECK(parse_atem_function_calls(xml, {}, calls));
        CHECK(calls.size() == 1);
        CHECK(calls[0].name == "ping");
        CHECK(calls[0].arguments == "{}");
    }

    // 8d. Malformed / unclosed tags rejected.
    {
        std::vector<ToolCall> calls;
        CHECK(!parse_atem_function_calls("", tools, calls));
        CHECK(!parse_atem_function_calls("no tool calls here", tools, calls));
        CHECK(!parse_atem_function_calls(
            "<atem:function_calls><atem:invoke name=\"calc\"></atem:invoke>", tools, calls));
        CHECK(!parse_atem_function_calls(
            "<atem:function_calls><atem:invoke name=\"calc\"></atem:function_calls>", tools, calls));
        CHECK(!parse_atem_function_calls(
            "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"note\">abc</atem:invoke></atem:function_calls>",
            tools, calls));
        CHECK(!parse_atem_function_calls(
            "<atem:function_calls><atem:invoke></atem:invoke></atem:function_calls>", tools, calls));
        CHECK(!parse_atem_function_calls(
            "<atem:function_calls><atem:invoke name=\"\"></atem:invoke></atem:function_calls>",
            tools, calls));
    }

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 9. Live MuseGlimmerChatAdapter & MuseGlimmerStreamParser
// -----------------------------------------------------------------------------

void test_live_muse_glimmer_chat_adapter() {
    const std::filesystem::path dir = env_model_dir("Q4_MUSE_MODEL_DIR");
    std::error_code ec;
    if (dir.empty() || !std::filesystem::exists(dir / "config.json", ec)) {
        throw q4::test::TestSkip("Q4_MUSE_MODEL_DIR not set or config.json absent for live chat adapter test");
    }

    ModelSpec spec;
    std::string err;
    CHECK(load_model_spec_from_dir(dir, spec, &err));
    std::unique_ptr<IChatTokenizerAdapter> adapter = create_chat_adapter(spec, dir, &err);
    CHECK(adapter != nullptr);
    CHECK(err.empty());
    CHECK(adapter->adapter_name() == "muse-glimmer-o200k");
    CHECK(adapter->architecture() == ModelArchitecture::MuseGlimmer);

    // 9a. Stop token IDs: exact {200001, 200008}; <|eom|> (200007) is NOT EOS.
    const std::vector<int32_t> stops = adapter->stop_token_ids();
    CHECK(stops.size() == 2);
    CHECK(stops[0] == 200001);
    CHECK(stops[1] == 200008);
    CHECK(adapter->is_eos_token(200001));
    CHECK(adapter->is_eos_token(200008));
    CHECK(!adapter->is_eos_token(200007));

    // 9b. encode_chat_request matches render_muse_glimmer_chat_prompt (default today's date).
    ToolDefinition weather{};
    weather.name = "get_weather";
    weather.raw_json =
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}},"required":["city"]}}})";
    weather.param_types = {
        {"city", "string"},
        {"days", "integer"},
        {"metric", "boolean"},
    };
    const std::vector<ToolDefinition> tools = {weather};

    ChatCompletionRequest req{};
    req.reasoning_effort = "medium";
    req.tools = tools;
    req.messages.push_back(ChatMessage{.role = "system", .content = "Reasoning effort: balanced."});
    req.messages.push_back(ChatMessage{.role = "user", .content = "Weather in Tokyo?"});

    std::vector<int32_t> encoded32;
    adapter->encode_chat_request(req, encoded32, spec.vocab_size);
    CHECK(!encoded32.empty());
    CHECK(encoded32.front() == 200000); // <|begin_of_text|>

    std::vector<int64_t> assistant_tail;
    adapter->encode_into("assistant", assistant_tail, /*parse_special=*/false);
    CHECK(encoded32.size() > 1 + assistant_tail.size());
    const size_t start_pos = encoded32.size() - assistant_tail.size() - 1;
    CHECK(encoded32[start_pos] == 200022); // <|start|>
    for (size_t i = 0; i < assistant_tail.size(); ++i) {
        CHECK(static_cast<int64_t>(encoded32[start_pos + 1 + i]) == assistant_tail[i]);
    }

    std::vector<int64_t> encoded64;
    encoded64.reserve(encoded32.size());
    for (int32_t id : encoded32) {
        CHECK(id >= 0 && static_cast<size_t>(id) < spec.vocab_size);
        encoded64.push_back(static_cast<int64_t>(id));
    }
    const std::string decoded = adapter->decode(encoded64, /*skip_special=*/false);
    const std::string expected_prompt = render_muse_glimmer_chat_prompt(req);
    CHECK(decoded == expected_prompt);

    // 9c. Streaming MuseGlimmerStreamParser separates self/commentary/tool/user cleanly.
    {
        const std::string stream_text =
            " to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=commentary<|message|>hi<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "<atem:parameter name=\"metric\">true</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=user<|message|>Done!<|eot|>";
        const std::vector<int64_t> ids = adapter->encode(stream_text, /*parse_special=*/true);
        CHECK(!ids.empty());
        CHECK(ids.back() == 200008); // <|eot|>

        std::unique_ptr<IChatStreamParser> parser =
            adapter->make_chat_stream_parser(tools, "medium", /*call_group_id=*/7);
        CHECK(parser != nullptr);

        std::string streamed_reasoning;
        std::string streamed_content;
        size_t tool_events = 0;
        const IChatStreamParser::EventFn emit = [&](const ChatStreamEvent& ev) -> bool {
            if (!ev.reasoning_delta.empty()) streamed_reasoning.append(ev.reasoning_delta);
            if (!ev.content_delta.empty()) streamed_content.append(ev.content_delta);
            if (ev.tool_call != nullptr) ++tool_events;
            return true;
        };

        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            CHECK(parser->push_token(static_cast<int32_t>(ids[i]), emit));
        }
        parser->flush(emit);

        CHECK(parser->reasoning_text() == "plan");
        CHECK(streamed_reasoning == "plan");
        CHECK(parser->content_text() == "hiDone!");
        CHECK(streamed_content == "hiDone!");
        CHECK(parser->tool_parse_failures() == 0);
        CHECK(!parser->has_unclosed_tool_call());
        CHECK(tool_events == 1);
        CHECK(parser->tool_calls().size() == 1);
        CHECK(parser->tool_calls()[0].id == "call_7_0");
        CHECK(parser->tool_calls()[0].type == "function");
        CHECK(parser->tool_calls()[0].name == "get_weather");
        CHECK(parser->tool_calls()[0].arguments ==
              "{\"city\":\"Tokyo\",\"days\":3,\"metric\":true}");
    }

    // 9d. Fallback for plain unchannelized text.
    {
        const std::string plain = "Hello plain world\nSecond line";
        const std::vector<int64_t> ids = adapter->encode(plain, /*parse_special=*/false);
        std::unique_ptr<IChatStreamParser> parser =
            adapter->make_chat_stream_parser(tools, "low", /*call_group_id=*/8);
        std::string streamed_content;
        const IChatStreamParser::EventFn emit = [&](const ChatStreamEvent& ev) -> bool {
            if (!ev.content_delta.empty()) streamed_content.append(ev.content_delta);
            return true;
        };
        for (int64_t id : ids) {
            CHECK(parser->push_token(static_cast<int32_t>(id), emit));
        }
        parser->flush(emit);

        CHECK(parser->content_text() == plain);
        CHECK(streamed_content == plain);
        CHECK(parser->reasoning_text().empty());
        CHECK(parser->tool_calls().empty());
    }

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 10. ModelArchitecture::GptOss ModelSpec & real checkpoint loading
// -----------------------------------------------------------------------------

void test_gptoss_model_spec_parsing() {
    // 10a. Preset fields on ModelSpec::gpt_oss_120b_mxfp4().
    {
        const ModelSpec spec = ModelSpec::gpt_oss_120b_mxfp4();
        CHECK(spec.arch == ModelArchitecture::GptOss);
        CHECK(model_architecture_name(ModelArchitecture::GptOss) == "gpt_oss");
        CHECK(spec.model_type == "gpt_oss");
        CHECK(spec.architecture_class == "GptOssForCausalLM");
        CHECK(spec.vocab_size == 201088);
        CHECK(spec.hidden_size == 2880);
        CHECK(spec.intermediate_size == 2880);
        CHECK(spec.num_hidden_layers == 36);
        CHECK(spec.num_attention_heads == 64);
        CHECK(spec.num_key_value_heads == 8);
        CHECK(spec.head_dim == 64);
        CHECK(spec.max_position_embeddings == 131072);
        CHECK(spec.sliding_window == 128);
        CHECK(spec.num_global_attention_layers == 18);
        CHECK(spec.num_sliding_attention_layers == 18);
        CHECK(spec.num_linear_attention_layers == 0);
        CHECK(spec.bos_token_id == 199998);
        CHECK(spec.eos_token_ids.size() == 3);
        CHECK(contains_eos(spec.eos_token_ids, 200002));
        CHECK(contains_eos(spec.eos_token_ids, 199999));
        CHECK(contains_eos(spec.eos_token_ids, 200012));
        CHECK(spec.quant_method == "mxfp4");
        CHECK(spec.estimated_weight_vram_bytes == 65248815744ULL);
        CHECK(spec.session_geometry.uses_resident_states == false);
        CHECK(spec.session_geometry.page_tokens == 256);
        CHECK(spec.session_geometry.compress_ratio == 1);
        CHECK(spec.session_geometry.kv_page_bytes == 9437184ULL);
        CHECK(spec.session_geometry.resident_state_bytes == 0ULL);
        CHECK(spec.session_geometry.max_context_tokens == 131072);
        CHECK(spec.moe.n_routed_experts == 128);
        CHECK(spec.moe.n_shared_experts == 0);
        CHECK(spec.moe.num_experts_per_tok == 4);
        CHECK(spec.moe.moe_intermediate_size == 2880);
        CHECK(std::abs(spec.moe.swiglu_limit - 7.0) < 1e-9);
    }

    // 10b. parse_model_architecture() aliases (case-insensitive).
    for (std::string_view alias : {
             "gpt_oss",
             "gpt-oss",
             "gpt_oss_120b",
             "gpt-oss-120b",
             "gpt-oss-20b",
             "gpt_oss_20b",
             "gptoss",
             "GptOssForCausalLM",
             "GPT_OSS",
             "GPT-OSS-120B",
         }) {
        CHECK(parse_model_architecture(alias) == ModelArchitecture::GptOss);
    }

    // 10c. Synthetic gpt_oss 120B config.json parsing.
    {
        std::ostringstream oss;
        oss << R"({
            "architectures": ["GptOssForCausalLM"],
            "model_type": "gpt_oss",
            "vocab_size": 201088,
            "hidden_size": 2880,
            "intermediate_size": 2880,
            "num_hidden_layers": 36,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "max_position_embeddings": 131072,
            "sliding_window": 128,
            "num_local_experts": 128,
            "experts_per_token": 4,
            "swiglu_limit": 7.0,
            "eos_token_id": 200002,
            "quantization_config": {
                "quant_method": "mxfp4"
            },
            "layer_types": )"
            << build_gptoss_layer_types_json(36) << R"(
        })";
        ModelSpec spec;
        std::string err;
        CHECK(parse_model_spec_from_json(oss.str(), spec, &err));
        CHECK(err.empty());
        CHECK(spec.arch == ModelArchitecture::GptOss);
        CHECK(spec.model_type == "gpt_oss");
        CHECK(spec.num_hidden_layers == 36);
        CHECK(spec.num_global_attention_layers == 18);
        CHECK(spec.num_sliding_attention_layers == 18);
        CHECK(spec.num_linear_attention_layers == 0);
        CHECK(spec.sliding_window == 128);
        CHECK(spec.moe.n_routed_experts == 128);
        CHECK(spec.moe.num_experts_per_tok == 4);
        CHECK(spec.moe.moe_intermediate_size == 2880);
        CHECK(std::abs(spec.moe.swiglu_limit - 7.0) < 1e-9);
        CHECK(spec.quant_method == "mxfp4");
        CHECK(spec.session_geometry.uses_resident_states == false);
        CHECK(spec.session_geometry.page_tokens == 256);
        CHECK(spec.session_geometry.compress_ratio == 1);
        CHECK(spec.session_geometry.kv_page_bytes == 9437184ULL);
        CHECK(spec.session_geometry.resident_state_bytes == 0ULL);
        CHECK(contains_eos(spec.eos_token_ids, 200002));
    }

    // 10d. Synthetic gpt_oss 20B-like config without explicit layer_types falls back to half/half.
    {
        constexpr std::string_view kGptOss20bJson = R"({
            "architectures": ["GptOssForCausalLM"],
            "model_type": "gpt_oss",
            "vocab_size": 201088,
            "hidden_size": 2880,
            "intermediate_size": 2880,
            "num_hidden_layers": 24,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "max_position_embeddings": 131072,
            "sliding_window": 128,
            "num_local_experts": 32,
            "num_experts_per_tok": 4,
            "swiglu_limit": 7.0
        })";
        ModelSpec spec;
        std::string err;
        CHECK(parse_model_spec_from_json(kGptOss20bJson, spec, &err));
        CHECK(err.empty());
        CHECK(spec.arch == ModelArchitecture::GptOss);
        CHECK(spec.num_hidden_layers == 24);
        CHECK(spec.num_global_attention_layers == 12);
        CHECK(spec.num_sliding_attention_layers == 12);
        CHECK(spec.moe.n_routed_experts == 32);
        CHECK(spec.moe.num_experts_per_tok == 4);
        // 256 tokens * 12 global layers * 2 (K/V) * 8 kv_heads * 64 head_dim * 2 bytes = 6,291,456 B.
        CHECK(spec.session_geometry.uses_resident_states == false);
        CHECK(spec.session_geometry.kv_page_bytes == 6291456ULL);
    }

    ++g_tests_run;
}

void test_real_gptoss_checkpoint() {
    std::filesystem::path dir = env_model_dir("Q4_GPTOSS_MODEL_DIR");
    if (dir.empty()) {
        dir = std::filesystem::path("/var/models/gpt-oss-120b");
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec)) {
        throw q4::test::TestSkip("gpt-oss-120b config.json absent");
    }

    ModelSpec spec;
    std::string err;
    CHECK(load_model_spec_from_dir(dir, spec, &err));
    CHECK(err.empty());
    CHECK(spec.arch == ModelArchitecture::GptOss);
    CHECK(spec.vocab_size == 201088);
    CHECK(spec.hidden_size == 2880);
    CHECK(spec.intermediate_size == 2880);
    CHECK(spec.num_hidden_layers == 36);
    CHECK(spec.num_global_attention_layers == 18);
    CHECK(spec.num_sliding_attention_layers == 18);
    CHECK(spec.num_linear_attention_layers == 0);
    CHECK(spec.num_attention_heads == 64);
    CHECK(spec.num_key_value_heads == 8);
    CHECK(spec.head_dim == 64);
    CHECK(spec.sliding_window == 128);
    CHECK(spec.moe.n_routed_experts == 128);
    CHECK(spec.moe.num_experts_per_tok == 4);
    CHECK(std::abs(spec.moe.swiglu_limit - 7.0) < 1e-9);
    CHECK(spec.bos_token_id == 199998);
    CHECK(spec.eos_token_ids.size() == 3);
    CHECK(contains_eos(spec.eos_token_ids, 200002));
    CHECK(contains_eos(spec.eos_token_ids, 199999));
    CHECK(contains_eos(spec.eos_token_ids, 200012));
    CHECK(spec.session_geometry.uses_resident_states == false);
    CHECK(spec.session_geometry.page_tokens == 256);
    CHECK(spec.session_geometry.kv_page_bytes == 9437184ULL);

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 11. GPT-OSS Harmony prompt rendering & reasoning effort resolution
// -----------------------------------------------------------------------------

void test_gptoss_harmony_prompt_rendering() {
    // 11a. Reasoning effort resolution across low/medium/high/default/off.
    CHECK(resolve_gptoss_reasoning_effort("low") == "low");
    CHECK(resolve_gptoss_reasoning_effort("medium") == "medium");
    CHECK(resolve_gptoss_reasoning_effort("high") == "high");
    CHECK(resolve_gptoss_reasoning_effort("") == "medium");
    CHECK(resolve_gptoss_reasoning_effort("unknown") == "medium");
    CHECK(resolve_gptoss_reasoning_effort("off") == "low");
    CHECK(resolve_gptoss_reasoning_effort("none") == "low");
    CHECK(resolve_gptoss_reasoning_effort("high", /*enable_thinking=*/false) == "low");

    GptOssTemplateOptions opts{};
    opts.cutoff_date = "2024-06";
    opts.current_date = "2026-12-29";
    opts.add_generation_prompt = true;

    // 11b. System header + reasoning_effort low/medium/high.
    for (std::string_view effort : {"low", "medium", "high"}) {
        ChatCompletionRequest req{};
        req.reasoning_effort = std::string(effort);
        req.messages.push_back(ChatMessage{.role = "user", .content = "Hello"});
        const std::string prompt = render_gptoss_chat_prompt(req, opts);
        CHECK(prompt.starts_with("<|start|>system<|message|>"));
        CHECK(prompt.find("Knowledge cutoff: 2024-06\n") != std::string::npos);
        CHECK(prompt.find("Current date: 2026-12-29\n\n") != std::string::npos);
        CHECK(prompt.find("Reasoning: " + std::string(effort) + "\n\n") != std::string::npos);
        CHECK(prompt.find(
                  "# Valid channels: analysis, commentary, final. Channel must be included for every message.") !=
              std::string::npos);
        CHECK(prompt.find("<|end|><|start|>user<|message|>Hello<|end|><|start|>assistant") !=
              std::string::npos);
        CHECK(prompt.ends_with("<|start|>assistant"));
    }

    // 11c. Developer instructions + TypeScript functions namespace + multi-turn CoT pruning + tool responses.
    {
        ToolDefinition weather{};
        weather.name = "get_weather";
        weather.raw_json =
            R"({"type":"function","function":{"name":"get_weather","description":"Fetch local weather","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"},"days":{"type":"integer","default":3}},"required":["city"]}}})";

        ToolDefinition ping{};
        ping.name = "ping";
        ping.raw_json =
            R"({"type":"function","function":{"name":"ping","description":"Check health","parameters":{}}})";

        ChatCompletionRequest req{};
        req.reasoning_effort = "high";
        req.tools = {weather, ping};
        req.messages.push_back(ChatMessage{
            .role = "developer",
            .content = "Always answer concisely.",
        });
        req.messages.push_back(ChatMessage{
            .role = "user",
            .content = "Weather in Tokyo?",
        });
        // Earlier assistant turn with reasoning + tool call followed by a later final assistant turn:
        // its analysis chain-of-thought must be pruned.
        req.messages.push_back(ChatMessage{
            .role = "assistant",
            .content = "",
            .reasoning_content = "OLD_COT_MUST_BE_PRUNED",
            .tool_calls = {ToolCall{
                .id = "call_1",
                .type = "function",
                .name = "get_weather",
                .arguments = R"({"city":"Tokyo","days":2})",
            }},
        });
        req.messages.push_back(ChatMessage{
            .role = "tool",
            .content = "Sunny 22C",
            .tool_call_id = "call_1",
        });
        req.messages.push_back(ChatMessage{
            .role = "assistant",
            .content = "Tokyo is sunny and 22C.",
        });
        // Latest user turn with a tool call and tool response, no subsequent final answer yet:
        // its analysis chain-of-thought must be preserved.
        req.messages.push_back(ChatMessage{
            .role = "user",
            .content = "And Paris?",
        });
        req.messages.push_back(ChatMessage{
            .role = "assistant",
            .content = "",
            .reasoning_content = "ACTIVE_COT_MUST_STAY",
            .tool_calls = {ToolCall{
                .id = "call_2",
                .type = "function",
                .name = "get_weather",
                .arguments = R"({"city":"Paris"})",
            }},
        });
        req.messages.push_back(ChatMessage{
            .role = "tool",
            .content = "Rainy 14C",
            .tool_call_id = "call_2",
        });

        const std::string prompt = render_gptoss_chat_prompt(req, opts);
        CHECK(prompt.find("Calls to these tools must go to the commentary channel: 'functions'.") !=
              std::string::npos);
        CHECK(prompt.find("<|start|>developer<|message|># Instructions\n\nAlways answer concisely.\n\n# Tools\n\n") !=
              std::string::npos);
        CHECK(prompt.find("namespace functions {") != std::string::npos);
        CHECK(prompt.find("type get_weather = (_: {\n// City name\ncity: string,\ndays?: number, // default: 3,\n}) => any;") !=
              std::string::npos);
        CHECK(prompt.find("type ping = () => any;") != std::string::npos);
        CHECK(prompt.find("} // namespace functions") != std::string::npos);

        // CoT pruning vs preservation.
        CHECK(prompt.find("OLD_COT_MUST_BE_PRUNED") == std::string::npos);
        CHECK(prompt.find("<|start|>assistant<|channel|>analysis<|message|>ACTIVE_COT_MUST_STAY<|end|>") !=
              std::string::npos);

        // Tool call & tool response formatting.
        CHECK(prompt.find("<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>") !=
              std::string::npos);
        CHECK(prompt.find("<|call|><|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>\"Sunny 22C\"<|end|>") !=
              std::string::npos);
        CHECK(prompt.find("<|start|>assistant<|channel|>final<|message|>Tokyo is sunny and 22C.<|end|>") !=
              std::string::npos);
        CHECK(prompt.find("<|call|><|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>\"Rainy 14C\"<|end|>") !=
              std::string::npos);
        CHECK(prompt.ends_with("<|start|>assistant"));
    }

    // 11d. add_generation_prompt=false emits <|return|> on final assistant message.
    {
        ChatCompletionRequest req{};
        req.messages.push_back(ChatMessage{.role = "user", .content = "2+2?"});
        req.messages.push_back(ChatMessage{
            .role = "assistant",
            .content = "4",
            .reasoning_content = "Simple sum.",
        });
        GptOssTemplateOptions no_gen = opts;
        no_gen.add_generation_prompt = false;
        no_gen.omit_current_date = true;
        const std::string prompt = render_gptoss_chat_prompt(req, no_gen);
        CHECK(prompt.find("Current date:") == std::string::npos);
        CHECK(prompt.find("<|start|>assistant<|channel|>analysis<|message|>Simple sum.<|end|>") !=
              std::string::npos);
        CHECK(prompt.ends_with("<|start|>assistant<|channel|>final<|message|>4<|return|>"));
    }

    ++g_tests_run;
}

// -----------------------------------------------------------------------------
// 12. Live GPT-OSS Harmony ChatAdapter & GptOssHarmonyStreamParser
// -----------------------------------------------------------------------------

void test_live_gptoss_harmony_adapter() {
    std::filesystem::path dir = env_model_dir("Q4_GPTOSS_MODEL_DIR");
    if (dir.empty()) {
        dir = std::filesystem::path("/var/models/gpt-oss-120b");
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec) ||
        !std::filesystem::exists(dir / "tokenizer.json", ec)) {
        throw q4::test::TestSkip("gpt-oss-120b config.json or tokenizer.json absent");
    }

    ModelSpec spec;
    std::string err;
    CHECK(load_model_spec_from_dir(dir, spec, &err));
    CHECK(err.empty());

    std::unique_ptr<IChatTokenizerAdapter> adapter = create_chat_adapter(spec, dir, &err);
    CHECK(adapter != nullptr);
    CHECK(err.empty());
    CHECK(adapter->is_loaded());
    CHECK(adapter->adapter_name() == "gpt_oss");
    CHECK(adapter->architecture() == ModelArchitecture::GptOss);

    // 12a. Stop tokens: {200002, 199999, 200012}; <|end|> (200007) is NOT EOS.
    const std::vector<int32_t> stops = adapter->stop_token_ids();
    CHECK(contains_eos(stops, 200002));
    CHECK(contains_eos(stops, 199999));
    CHECK(contains_eos(stops, 200012));
    CHECK(adapter->is_eos_token(200002));
    CHECK(adapter->is_eos_token(199999));
    CHECK(adapter->is_eos_token(200012));
    CHECK(!adapter->is_eos_token(200007));

    // 12b. encode_chat_request matches render_gptoss_chat_prompt().
    ToolDefinition weather{};
    weather.name = "get_weather";
    weather.raw_json =
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}})";
    weather.param_types = {
        {"city", "string"},
        {"days", "integer"},
    };
    const std::vector<ToolDefinition> tools = {weather};

    ChatCompletionRequest req{};
    req.reasoning_effort = "medium";
    req.tools = tools;
    req.messages.push_back(ChatMessage{.role = "developer", .content = "Be helpful."});
    req.messages.push_back(ChatMessage{.role = "user", .content = "Check Tokyo weather."});

    std::vector<int32_t> encoded32;
    adapter->encode_chat_request(req, encoded32, spec.vocab_size);
    CHECK(!encoded32.empty());
    std::vector<int64_t> encoded64;
    encoded64.reserve(encoded32.size());
    for (int32_t id : encoded32) {
        CHECK(id >= 0 && static_cast<size_t>(id) < spec.vocab_size);
        encoded64.push_back(static_cast<int64_t>(id));
    }
    const std::string decoded = adapter->decode(encoded64, /*skip_special=*/false);
    CHECK(decoded == render_gptoss_chat_prompt(req));

    // 12c. Harmony stream parser: analysis -> reasoning_delta, final -> content_delta,
    //      commentary to=functions.<name> ... <|call|> -> ToolCall, plus UTF-8 multi-byte safety.
    {
        const std::string utf8_reasoning = "思考：查询东京天气 🌤️ 和多字节测试";
        const std::string utf8_final = "完成！东京晴朗 🚀✨。";
        const std::string stream_text =
            "<|channel|>analysis<|message|>" + utf8_reasoning + "<|end|>"
            "<|start|>assistant to=functions.get_weather<|channel|>commentary<|constrain|>json<|message|>"
            "{\"city\":\"Tokyo\",\"days\":3}<|call|>"
            "<|start|>assistant<|channel|>final<|message|>" + utf8_final + "<|return|>";

        const std::vector<int64_t> ids = adapter->encode(stream_text, /*parse_special=*/true);
        CHECK(!ids.empty());
        CHECK(ids.back() == 200002); // <|return|>

        std::unique_ptr<IChatStreamParser> parser =
            adapter->make_chat_stream_parser(tools, "medium", /*call_group_id=*/42);
        CHECK(parser != nullptr);

        std::string streamed_reasoning;
        std::string streamed_content;
        size_t tool_events = 0;
        const IChatStreamParser::EventFn emit = [&](const ChatStreamEvent& ev) -> bool {
            if (!ev.reasoning_delta.empty()) streamed_reasoning.append(ev.reasoning_delta);
            if (!ev.content_delta.empty()) streamed_content.append(ev.content_delta);
            if (ev.tool_call != nullptr) ++tool_events;
            return true;
        };

        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            CHECK(parser->push_token(static_cast<int32_t>(ids[i]), emit));
        }
        parser->flush(emit);

        // Verify zero U+FFFD replacement characters in streamed multi-byte UTF-8 output.
        const std::string kReplacementChar = "\xEF\xBF\xBD";
        CHECK(streamed_reasoning.find(kReplacementChar) == std::string::npos);
        CHECK(streamed_content.find(kReplacementChar) == std::string::npos);

        CHECK(parser->reasoning_text() == utf8_reasoning);
        CHECK(streamed_reasoning == utf8_reasoning);
        CHECK(parser->content_text() == utf8_final);
        CHECK(streamed_content == utf8_final);
        CHECK(parser->tool_parse_failures() == 0);
        CHECK(!parser->has_unclosed_tool_call());
        CHECK(tool_events == 1);
        CHECK(parser->tool_calls().size() == 1);
        CHECK(parser->tool_calls()[0].id == "call_42_0");
        CHECK(parser->tool_calls()[0].type == "function");
        CHECK(parser->tool_calls()[0].name == "get_weather");
        CHECK(parser->tool_calls()[0].arguments == "{\"city\":\"Tokyo\",\"days\":3}");
    }

    ++g_tests_run;
}

} // namespace

int main(int argc, char** argv) {
    q4::test::TestRunner runner("engine_extensibility_test", argc, argv);
    runner.run("test_duplicate_shard_tensor", test_duplicate_shard_tensor);
    runner.run("test_model_spec_parsing", test_model_spec_parsing);
    runner.run("test_real_muse_glimmer_checkpoint", test_real_muse_glimmer_checkpoint);
    runner.run("test_real_qwen4_checkpoint", test_real_qwen4_checkpoint);
    runner.run("test_session_pool_pure_attention", test_session_pool_pure_attention);
    runner.run("test_backend_registry_and_dry_run_muse", test_backend_registry_and_dry_run_muse);
    runner.run("test_cold_start_profile_and_timer", test_cold_start_profile_and_timer);
    runner.run("test_muse_glimmer_escaping_and_effort", test_muse_glimmer_escaping_and_effort);
    runner.run("test_muse_glimmer_prompt_rendering", test_muse_glimmer_prompt_rendering);
    runner.run("test_parse_atem_function_calls", test_parse_atem_function_calls);
    runner.run("test_live_muse_glimmer_chat_adapter", test_live_muse_glimmer_chat_adapter);
    runner.run("test_gptoss_model_spec_parsing", test_gptoss_model_spec_parsing);
    runner.run("test_real_gptoss_checkpoint", test_real_gptoss_checkpoint);
    runner.run("test_gptoss_harmony_prompt_rendering", test_gptoss_harmony_prompt_rendering);
    runner.run("test_live_gptoss_harmony_adapter", test_live_gptoss_harmony_adapter);
    return runner.finish();
}
