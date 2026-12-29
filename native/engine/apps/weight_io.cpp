// Replay Hy4.1 weight reads into ordinary host memory without initializing CUDA.
#include "engine/core/fast_loader.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>

namespace {

using namespace q4::engine;
constexpr size_t MiB = 1u << 20;

struct Options {
    std::filesystem::path model;
    size_t sample = 1536 * MiB;
    size_t start = 0;
    size_t shards = 12;
    size_t threads = 12;
    size_t chunk = 16 * MiB;
    bool direct = false;
    bool full = false;
};

Options parse(int argc, char** argv) {
    Options opts;
    bool bounded = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--help") {
            std::cout << "q4_weight_io --model DIR [--threads 12] [--chunk-mib 16] [--direct]\n"
                         "  [--sample-mib 1536 --start-mib 0 --shards 12 | --full-hy41]\n"
                         "Full mode reads all Hy4.1 device tensors, excluding host Engram tables.\n"
                         "Split the sample evenly across expert shards, starting at the "
                         "same offset in each tensor. Threads range from 1 to 32, chunks "
                         "from 1 to 64 MiB.\n";
            std::exit(0);
        }
        if (key == "--full-hy41") {
            opts.full = true;
            continue;
        }
        if (key == "--sample-mib" || key == "--start-mib" || key == "--shards") bounded = true;
        if (key == "--direct") {
            opts.direct = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(key));
        const std::string_view value = argv[i];
        auto number = [&](size_t low, size_t high) {
            size_t n = 0;
            auto end = value.data() + value.size();
            auto [p, ec] = std::from_chars(value.data(), end, n);
            if (ec != std::errc{} || p != end || n < low || n > high) {
                throw std::invalid_argument("Invalid value for " + std::string(key));
            }
            return n;
        };
        if (key == "--model") opts.model = value;
        else if (key == "--sample-mib") opts.sample = number(1, 65536) * MiB;
        else if (key == "--start-mib") opts.start = number(0, 65536) * MiB;
        else if (key == "--threads") opts.threads = number(1, 32);
        else if (key == "--shards") opts.shards = number(1, 128);
        else if (key == "--chunk-mib") opts.chunk = number(1, 64) * MiB;
        else throw std::invalid_argument("Unknown option " + std::string(key));
    }
    if (opts.model.empty()) throw std::invalid_argument("--model DIR is required");
    if (opts.full && bounded) throw std::invalid_argument("Full mode cannot take sample options");
    return opts;
}

std::optional<uint64_t> storage_read_bytes() {
    std::ifstream io("/proc/self/io");
    std::string key;
    uint64_t n;
    while (io >> key >> n) {
        if (key == "read_bytes:") return n;
    }
    return std::nullopt;
}

void run(const Options& opts) {
    const auto dir = SafetensorsDirectory::open(opts.model);
    struct Range { size_t shard, offset, bytes; };
    std::vector<Range> reads;
    size_t host_tables = 0;
    for (const auto& [name, t] : dir.tensors()) {
        if (name.ends_with(".engram_layer.multi_head_embedding.embedding.weight")) {
            ++host_tables;
            continue;
        }
        if (name.ends_with(".engram_layer.lookup_table") || name.ends_with(".weight_shape")) continue;
        if (opts.full || (name.starts_with("model.layers.") &&
                          name.ends_with(".mlp.experts.gate_up_proj_packed") && t.nbytes >= 512 * MiB)) {
            reads.push_back({t.shard_index, t.file_offset, t.nbytes});
        }
    }
    if (opts.full && host_tables != 4) {
        throw std::invalid_argument("Expected a Hy4.1 checkpoint with four host Engram tables");
    }
    std::sort(reads.begin(), reads.end(), [](auto a, auto b) {
        return a.shard == b.shard ? a.offset < b.offset : a.shard < b.shard;
    });
    if (!opts.full) {
        reads.erase(std::unique(reads.begin(), reads.end(), [](auto a, auto b) {
            return a.shard == b.shard;
        }), reads.end());
        if (reads.size() < opts.shards) throw std::invalid_argument("Too few Hy4.1 expert shards");
        reads.resize(opts.shards);
        const size_t slice = opts.sample / opts.shards;
        for (auto& r : reads) {
            if (opts.start > r.bytes || slice > r.bytes - opts.start) {
                throw std::invalid_argument("Sample exceeds the selected expert tensor");
            }
            r.offset += opts.start;
            r.bytes = slice;
        }
    }
    std::vector<std::filesystem::path> paths;
    size_t bytes = 0;
    size_t previous = SIZE_MAX;
    for (auto& r : reads) {
        if (r.shard != previous) {
            previous = r.shard;
            paths.push_back(dir.shard_paths().at(r.shard));
        }
        r.shard = paths.size() - 1;
        if (r.bytes > SIZE_MAX - bytes) throw std::overflow_error("Weight byte count overflow");
        bytes += r.bytes;
    }
    if (bytes == 0) throw std::invalid_argument("Empty weight selection");
    MmapShardPool pool(paths, true, false);
    WeightReader reader(pool, opts.direct);
    const size_t workers = std::min(opts.threads, reads.size());
    const size_t stride = (reader.slot_bytes(opts.chunk) + 4095) & ~size_t{4095};
    std::unique_ptr<void, decltype(&std::free)> staging(
        std::aligned_alloc(4096, workers * stride), std::free);
    if (!staging) throw std::bad_alloc();
    std::memset(staging.get(), 0, workers * stride);

    std::atomic<size_t> next{0};
    std::vector<std::future<WeightReadStats>> tasks;
    const auto before = storage_read_bytes();
    const auto cpu = std::clock();
    StartupTimer timer;
    for (size_t w = 0; w < workers; ++w) {
        tasks.emplace_back(std::async(std::launch::async, [&, w] {
            std::span slot(static_cast<std::byte*>(staging.get()) + w * stride, stride);
            WeightReadStats stats{};
            for (;;) {
                // Match the loader's tensor scheduling, including short final chunks.
                const size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= reads.size()) break;
                const auto& r = reads[index];
                for (size_t pos = 0; pos < r.bytes; pos += opts.chunk) {
                    const size_t n = std::min(r.bytes - pos, opts.chunk);
                    const auto data = reader.read(r.shard, r.offset + pos, n, slot, &stats);
                    if (data.size() != n) throw std::runtime_error("Short weight read");
                }
            }
            return stats;
        }));
    }

    WeightReadStats total{};
    for (auto& task : tasks) {
        const auto s = task.get();
        total.direct_bytes += s.direct_bytes;
        total.buffered_bytes += s.buffered_bytes;
        total.direct_reads += s.direct_reads;
        total.buffered_reads += s.buffered_reads;
        total.direct_fallbacks += s.direct_fallbacks;
        total.pread_ms += s.pread_ms;
        total.evict_ms += s.evict_ms;
    }
    const double ms = timer.elapsed_ms();
    const double cpu_ms = (std::clock() - cpu) * 1000.0 / CLOCKS_PER_SEC;
    const auto after = storage_read_bytes();
    if (total.direct_bytes + total.buffered_bytes != bytes) {
        throw std::runtime_error("Weight reader byte count mismatch");
    }
    std::cout << R"({"direct_requested":)" << (opts.direct ? "true" : "false")
              << R"(,"shards":)" << paths.size() << R"(,"tensors":)" << reads.size()
              << R"(,"threads":)" << workers << R"(,"chunk_mib":)" << opts.chunk / MiB
              << R"(,"start_mib":)" << opts.start / MiB << R"(,"bytes":)" << bytes
              << R"(,"elapsed_ms":)" << ms << R"(,"cpu_ms":)" << cpu_ms
              << R"(,"gb_s":)" << bytes / (ms * 1e6)
              << R"(,"worker_pread_ms_sum":)" << total.pread_ms
              << R"(,"worker_evict_ms_sum":)" << total.evict_ms
              << R"(,"direct_bytes":)" << total.direct_bytes
              << R"(,"buffered_bytes":)" << total.buffered_bytes
              << R"(,"direct_fallbacks":)" << total.direct_fallbacks
              << R"(,"direct_reads":)" << total.direct_reads
              << R"(,"buffered_reads":)" << total.buffered_reads
              << R"(,"read_bytes":)" << (before && after && *after >= *before
                                           ? std::to_string(*after - *before) : "null") << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "q4_weight_io: " << e.what() << '\n';
        return 1;
    }
}
