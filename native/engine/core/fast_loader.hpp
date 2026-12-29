#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// Zero leaves the model loader default unchanged.
struct LoaderTuning {
    size_t threads = 0;
    size_t streams = 0;
    size_t chunk_bytes = 0;
    size_t readahead_bytes = 0;
    bool profile = false;
    bool direct_io = false;
};

LoaderTuning loader_tuning_from_env();

struct ColdStartProfile {
    double config_ms = 0.0;
    double tokenizer_ms = 0.0;
    double index_scan_ms = 0.0;
    double weights_h2d_ms = 0.0;
    double pool_alloc_ms = 0.0;
    double warmup_ms = 0.0;
    double total_ms = 0.0;
    size_t loaded_weight_bytes = 0;
    bool parallel_tokenizer = false;

    double effective_gb_per_sec() const noexcept {
        if (weights_h2d_ms <= 0.0 || loaded_weight_bytes == 0) {
            return 0.0;
        }
        return (static_cast<double>(loaded_weight_bytes) / 1.0e9) / (weights_h2d_ms / 1000.0);
    }

    std::string format_text() const;
    std::string format_json() const;
};

class StartupTimer {
public:
    StartupTimer() noexcept
        : start_(std::chrono::steady_clock::now()), last_(start_) {}

    double elapsed_ms() const noexcept {
        const auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

    double lap_ms() noexcept {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
        return ms;
    }

private:
    std::chrono::steady_clock::time_point start_;
    std::chrono::steady_clock::time_point last_;
};

struct SafetensorsTensorEntry {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    size_t shard_index = 0;
    size_t file_offset = 0; // absolute byte offset inside shard file (includes header)
    size_t nbytes = 0;
};

// Generic safetensors directory scanner:
//   - Discovers shards via model.safetensors.index.json, single model.safetensors,
//     or sorted model-*-of-*.safetensors (zero weights.tsv dependency).
//   - Parses all shard headers in parallel using q4::read_safetensors_header().
class SafetensorsDirectory {
public:
    static SafetensorsDirectory open(const std::filesystem::path& model_dir,
                                     size_t num_threads = 8);

    const std::filesystem::path& model_dir() const noexcept { return model_dir_; }
    const std::vector<std::filesystem::path>& shard_paths() const noexcept { return shard_paths_; }
    size_t shard_count() const noexcept { return shard_paths_.size(); }
    size_t tensor_count() const noexcept { return tensors_.size(); }
    size_t total_tensor_bytes() const noexcept { return total_tensor_bytes_; }
    double scan_ms() const noexcept { return scan_ms_; }

    const SafetensorsTensorEntry* find(std::string_view name) const noexcept;
    const std::map<std::string, SafetensorsTensorEntry, std::less<>>& tensors() const noexcept {
        return tensors_;
    }

private:
    std::filesystem::path model_dir_;
    std::vector<std::filesystem::path> shard_paths_;
    std::map<std::string, SafetensorsTensorEntry, std::less<>> tensors_;
    size_t total_tensor_bytes_ = 0;
    double scan_ms_ = 0.0;
};

// Shared high-bandwidth host memory copy (non-temporal streaming stores on large transfers).
void streaming_host_copy(void* __restrict__ dst,
                         const void* __restrict__ src,
                         size_t n,
                         bool use_nontemporal) noexcept;

// Accumulated by one reader thread. Byte counts exclude direct-I/O padding.
struct WeightReadStats {
    size_t direct_bytes = 0;
    size_t buffered_bytes = 0;
    size_t direct_reads = 0;
    size_t buffered_reads = 0;
    size_t direct_fallbacks = 0;
    double pread_ms = 0.0;
    double evict_ms = 0.0;
};

// RAII read-only mmap pool over an arbitrary number of shard files (no fixed shard limit).
// Applies MADV_SEQUENTIAL + posix_fadvise(POSIX_FADV_SEQUENTIAL) on Linux.
class MmapShardPool {
public:
    MmapShardPool() = default;
    MmapShardPool(const std::vector<std::filesystem::path>& shard_paths,
                  bool enable_readahead = true,
                  bool use_mmap = true);
    ~MmapShardPool();

    MmapShardPool(const MmapShardPool&) = delete;
    MmapShardPool& operator=(const MmapShardPool&) = delete;
    MmapShardPool(MmapShardPool&& other) noexcept;
    MmapShardPool& operator=(MmapShardPool&& other) noexcept;

    size_t shard_count() const noexcept { return shards_.size(); }
    size_t shard_size(size_t shard_idx) const noexcept;
    bool is_mapped(size_t shard_idx) const noexcept;
    bool has_fd(size_t shard_idx) const noexcept;

    // Request read-ahead with madvise for mappings or posix_fadvise for pread.
    void advise_willneed(size_t shard_idx, size_t file_offset, size_t len) const noexcept;

    // Bounds-checked zero-copy view into a mapped shard (requires use_mmap=true).
    std::span<const std::byte> span_at(size_t shard_idx, size_t file_offset, size_t len) const;

    // Read a bounded slice through the buffered file descriptor.
    void pread_slice(size_t shard_idx,
                     size_t file_offset,
                     std::span<std::byte> dst,
                     WeightReadStats* stats = nullptr) const;

    // Copy a verified slice from a shard into dst (uses pread when opened with use_mmap=false).
    void copy_slice(size_t shard_idx,
                    size_t file_offset,
                    std::span<std::byte> dst,
                    bool nontemporal = true) const;

private:
    friend class WeightReader;
    struct MappedShard {
        int fd = -1;
        const std::byte* base = nullptr;
        size_t size = 0;
        mutable bool read_once = false;
    };

    std::vector<MappedShard> shards_;
    bool enable_readahead_ = true;
};

// Share across workers while the pool stays alive. Each read returns the
// exact payload inside a caller-owned staging slot, possibly at a nonzero offset.
class WeightReader {
public:
    WeightReader(const MmapShardPool& pool, bool direct_io);
    ~WeightReader();
    WeightReader(const WeightReader&) = delete;
    WeightReader& operator=(const WeightReader&) = delete;

    size_t slot_bytes(size_t chunk) const;
    std::span<const std::byte> read(size_t shard, size_t offset, size_t bytes,
                                    std::span<std::byte> slot, WeightReadStats* stats = nullptr) const;
private:
    const MmapShardPool& pool_;
    std::vector<int> direct_fds_;
};

struct H2DTransferItem {
    size_t shard_index = 0;
    size_t file_offset = 0;
    size_t nbytes = 0;
    void* dst_device = nullptr;
};

// Validate the complete transfer before scheduling any copies. A zero chunk
// size retains one work item per tensor.
std::vector<H2DTransferItem> plan_weight_transfers(const MmapShardPool& shards,
                                                   std::span<const H2DTransferItem> items,
                                                   size_t split_bytes, size_t& total_bytes);

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Minimal RAII non-blocking CUDA stream handle shared across loaders
// (compatibility wrapper backed by CudaStream).
struct ScopedStream {
    CudaStream stream;
    cudaStream_t handle = nullptr;
    ScopedStream();
    ~ScopedStream() noexcept = default;
    ScopedStream(const ScopedStream&) = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
};

// THP-backed pinned host staging buffer: mmap(MAP_ANONYMOUS) + MADV_HUGEPAGE +
// MADV_WILLNEED + cudaHostRegister, with fallback to CudaPinnedBuffer.
class ThpPinnedBuffer {
public:
    explicit ThpPinnedBuffer(size_t bytes, bool enable_readahead = true);
    ~ThpPinnedBuffer();

    ThpPinnedBuffer(const ThpPinnedBuffer&) = delete;
    ThpPinnedBuffer& operator=(const ThpPinnedBuffer&) = delete;

    std::byte* data() noexcept { return ptr_; }
    const std::byte* data() const noexcept { return ptr_; }

private:
    std::byte* ptr_ = nullptr;
    size_t map_bytes_ = 0;
    bool registered_mmap_ = false;
    CudaPinnedBuffer<std::byte> fallback_pinned_{};
};

struct FastH2DOptions {
    size_t num_threads = 12;
    size_t num_streams = 2;
    size_t chunk_bytes = 16u << 20; // 16 MiB per staging slot
    bool enable_readahead = true;
    bool nontemporal_copy = true;
    bool prefer_pread = false; // Read via pread directly into THP pinned ring (zero mmap/munmap)
};

struct FastH2DStats {
    size_t total_bytes = 0;
    double elapsed_ms = 0.0;
};

// Stream an arbitrary list of shard slices directly into device allocations using
// (shard_index, file_offset) sorting, lookahead madvise(MADV_WILLNEED), per-worker
// double-buffered ThpPinnedBuffer rings, and non-timing CUDA event synchronization.
FastH2DStats stream_shards_to_device(const MmapShardPool& shards,
                                     std::span<const H2DTransferItem> items,
                                     const FastH2DOptions& opts = {});

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
