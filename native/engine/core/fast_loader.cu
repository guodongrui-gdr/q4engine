#include "engine/core/fast_loader.hpp"
#include "engine/core/model_spec.hpp"

#include "model.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) && (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include <cuda_runtime.h>
#endif

namespace q4::engine {

LoaderTuning loader_tuning_from_env() {
    auto read = [](const char* name, size_t limit) -> size_t {
        const char* raw = std::getenv(name);
        if (!raw || !*raw) return 0;
        size_t n = 0;
        const char* end = raw + std::strlen(raw);
        auto [ptr, error] = std::from_chars(raw, end, n);
        if (error != std::errc{} || ptr != end || n > limit) {
            throw std::invalid_argument(std::string(name) + " must be between 0 and " +
                                        std::to_string(limit));
        }
        return n;
    };
    return {read("Q4_LOAD_THREADS", 32), read("Q4_LOAD_STREAMS", 16),
            read("Q4_LOAD_CHUNK_MIB", 64) << 20,
            read("Q4_LOAD_READAHEAD_MIB", 512) << 20, read("Q4_LOAD_PROFILE", 1) != 0,
            read("Q4_LOAD_DIRECT", 1) != 0};
}

namespace {

std::vector<std::filesystem::path> discover_safetensors_shards(
    const std::filesystem::path& model_dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(model_dir, ec)) {
        throw std::runtime_error("SafetensorsDirectory: model_dir is not a directory: " +
                                 model_dir.string());
    }

    // 1. Prefer model.safetensors.index.json when present.
    const std::filesystem::path idx_path = model_dir / "model.safetensors.index.json";
    if (std::filesystem::exists(idx_path)) {
        const auto names = load_safetensors_index_shards(idx_path);
        std::vector<std::filesystem::path> paths;
        paths.reserve(names.size());
        for (const auto& name : names) paths.push_back(model_dir / name);
        return paths;
    }

    // 2. Single-shard model.safetensors.
    const std::filesystem::path single = model_dir / "model.safetensors";
    if (std::filesystem::is_regular_file(single, ec)) {
        return {single};
    }

    // 3. Fallback: sorted *.safetensors files inside model_dir.
    std::vector<std::filesystem::path> found;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() == ".safetensors") {
            found.push_back(entry.path());
        }
    }
    std::sort(found.begin(), found.end());
    if (found.empty()) {
        throw std::runtime_error("SafetensorsDirectory: no .safetensors files found in " +
                                 model_dir.string());
    }
    return found;
}

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>* stop_flag = nullptr;
    bool cancel_on_exit = true;

    ~ThreadJoinGuard() noexcept {
        if (cancel_on_exit && stop_flag != nullptr) {
            stop_flag->store(true, std::memory_order_release);
        }
        for (auto& t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
};

constexpr size_t kDirectAlignment = 4096;
constexpr size_t kDirectMinBytes = 1u << 20;

} // namespace

// -----------------------------------------------------------------------------
// ColdStartProfile
// -----------------------------------------------------------------------------

std::string ColdStartProfile::format_text() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1)
       << "cold_start_ms=" << total_ms
       << " (config=" << config_ms
       << ", tokenizer=" << tokenizer_ms << (parallel_tokenizer ? "[par]" : "[seq]")
       << ", index_scan=" << index_scan_ms
       << ", weights_h2d=" << weights_h2d_ms
       << ", pool_alloc=" << pool_alloc_ms
       << ", warmup=" << warmup_ms;
    if (loaded_weight_bytes > 0 && weights_h2d_ms > 0.0) {
        os << std::setprecision(2)
           << ", h2d_gb_s=" << effective_gb_per_sec();
    }
    os << ")";
    return os.str();
}

std::string ColdStartProfile::format_json() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"config_ms\":" << config_ms
       << ",\"tokenizer_ms\":" << tokenizer_ms
       << ",\"index_scan_ms\":" << index_scan_ms
       << ",\"weights_h2d_ms\":" << weights_h2d_ms
       << ",\"pool_alloc_ms\":" << pool_alloc_ms
       << ",\"warmup_ms\":" << warmup_ms
       << ",\"total_ms\":" << total_ms
       << ",\"loaded_weight_bytes\":" << loaded_weight_bytes
       << ",\"effective_gb_per_sec\":" << effective_gb_per_sec()
       << ",\"parallel_tokenizer\":" << (parallel_tokenizer ? "true" : "false")
       << "}";
    return os.str();
}

// -----------------------------------------------------------------------------
// streaming_host_copy
// -----------------------------------------------------------------------------

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace {

__attribute__((target("avx2")))
void streaming_host_copy_avx2(void* __restrict__ dst,
                              const void* __restrict__ src,
                              size_t n) noexcept {
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    size_t off = 0;
    const size_t vec_end = n & ~size_t{127u};
    for (; off < vec_end; off += 128u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + off));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + off + 32u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + off + 64u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + off + 96u));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + off), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + off + 32u), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + off + 64u), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + off + 96u), v3);
    }
    _mm_sfence();
    if (off < n) {
        std::memcpy(d + off, s + off, n - off);
    }
}

bool host_supports_avx2() noexcept {
#if defined(__AVX2__)
    return true;
#else
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return supported;
#endif
}

} // namespace
#endif

void streaming_host_copy(void* __restrict__ dst,
                         const void* __restrict__ src,
                         size_t n,
                         bool use_nontemporal) noexcept {
    if (n == 0) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (use_nontemporal && n >= 65536u &&
        (reinterpret_cast<uintptr_t>(dst) & 31u) == 0u &&
        host_supports_avx2()) {
        streaming_host_copy_avx2(dst, src, n);
        return;
    }
#else
    (void)use_nontemporal;
#endif
    std::memcpy(dst, src, n);
}

// -----------------------------------------------------------------------------
// SafetensorsDirectory
// -----------------------------------------------------------------------------

SafetensorsDirectory SafetensorsDirectory::open(const std::filesystem::path& model_dir,
                                                size_t num_threads) {
    StartupTimer timer;
    SafetensorsDirectory dir;
    dir.model_dir_ = model_dir;
    dir.shard_paths_ = discover_safetensors_shards(model_dir);

    const size_t n_shards = dir.shard_paths_.size();
    std::vector<q4::SafetensorsHeader> headers(n_shards);
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> stop{false};
    std::mutex err_mu;
    std::exception_ptr first_err;

    const size_t workers = std::max<size_t>(1u, std::min(num_threads > 0 ? num_threads : 1u, n_shards));
    {
        std::vector<std::thread> pool;
        pool.reserve(workers);
        ThreadJoinGuard join_guard{pool, &stop};
        for (size_t w = 0; w < workers; ++w) {
            pool.emplace_back([&]() {
                while (!stop.load(std::memory_order_acquire)) {
                    const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= n_shards) break;
                    try {
                        // Follow symlinks (HF Hub snapshot -> ../../blobs/*), matching MmapShardPool;
                        // read_safetensors_header still enforces S_ISREG via fstat().
                        headers[idx] = q4::read_safetensors_header(
                            dir.shard_paths_[idx],
                            idx,
                            q4::kMaxSafetensorsHeaderBytes,
                            /*follow_symlinks=*/true);
                    } catch (...) {
                        stop.store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> lock(err_mu);
                        if (!first_err) first_err = std::current_exception();
                        break;
                    }
                }
            });
        }
        join_guard.cancel_on_exit = false;
    }
    if (first_err) std::rethrow_exception(first_err);

    for (size_t s = 0; s < n_shards; ++s) {
        for (const auto& [name, tv] : headers[s].tensors) {
            const auto [it, inserted] = dir.tensors_.try_emplace(name);
            if (!inserted) {
                throw std::runtime_error(
                    "SafetensorsDirectory: duplicate tensor '" + name + "' in shards " +
                    dir.shard_paths_[it->second.shard_index].string() + " and " +
                    dir.shard_paths_[s].string());
            }
            auto& entry = it->second;
            entry.name = name;
            entry.dtype = tv.dtype;
            entry.shape = tv.shape;
            entry.shard_index = s;
            entry.file_offset = tv.offset;
            entry.nbytes = tv.bytes;
            dir.total_tensor_bytes_ += tv.bytes;
        }
    }
    dir.scan_ms_ = timer.elapsed_ms();
    return dir;
}

const SafetensorsTensorEntry* SafetensorsDirectory::find(std::string_view name) const noexcept {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

// -----------------------------------------------------------------------------
// MmapShardPool
// -----------------------------------------------------------------------------

MmapShardPool::MmapShardPool(const std::vector<std::filesystem::path>& shard_paths,
                             bool enable_readahead,
                             bool use_mmap)
    : enable_readahead_(enable_readahead) {
    shards_.resize(shard_paths.size());
#if defined(__linux__)
    auto cleanup_shards = [&]() noexcept {
        for (auto& sh : shards_) {
            if (sh.base != nullptr) {
                (void)::munmap(const_cast<std::byte*>(sh.base), sh.size);
                sh.base = nullptr;
            }
            if (sh.fd >= 0) {
                ::close(sh.fd);
                sh.fd = -1;
            }
            sh.size = 0;
        }
    };

    for (size_t i = 0; i < shard_paths.size(); ++i) {
        // Follow symlinks (standard HuggingFace Hub snapshot directories symlink to ../../blobs/*),
        // then strictly validate that the target is a regular non-empty file via fstat().
        const int fd = ::open(shard_paths[i].c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            const int err = errno;
            cleanup_shards();
            throw std::runtime_error("MmapShardPool: open failed for '" +
                                     shard_paths[i].string() + "': " +
                                     std::strerror(err) + " (errno=" +
                                     std::to_string(err) + ")");
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int err = errno;
            ::close(fd);
            cleanup_shards();
            throw std::runtime_error("MmapShardPool: fstat failed for '" +
                                     shard_paths[i].string() + "': " +
                                     std::strerror(err) + " (errno=" +
                                     std::to_string(err) + ")");
        }
        if (!S_ISREG(st.st_mode)) {
            ::close(fd);
            cleanup_shards();
            throw std::runtime_error("MmapShardPool: shard is not a regular file: '" +
                                     shard_paths[i].string() + "'");
        }
        if (st.st_size <= 0) {
            ::close(fd);
            cleanup_shards();
            throw std::runtime_error("MmapShardPool: shard is empty: '" +
                                     shard_paths[i].string() + "'");
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        if (!use_mmap) {
            if (enable_readahead_) {
                (void)::posix_fadvise(fd, 0, static_cast<off_t>(fsize), POSIX_FADV_SEQUENTIAL);
            }
            shards_[i] = MappedShard{fd, nullptr, fsize};
            continue;
        }
        void* base = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            const int err = errno;
            ::close(fd);
            cleanup_shards();
            throw std::runtime_error("MmapShardPool: mmap failed for '" +
                                     shard_paths[i].string() + "' (" +
                                     std::to_string(fsize) + " bytes): " +
                                     std::strerror(err) + " (errno=" +
                                     std::to_string(err) + ")");
        }
        if (enable_readahead_) {
            (void)::madvise(base, fsize, MADV_SEQUENTIAL);
            (void)::posix_fadvise(fd, 0, static_cast<off_t>(fsize), POSIX_FADV_SEQUENTIAL);
        }
        shards_[i] = MappedShard{fd, static_cast<const std::byte*>(base), fsize};
    }
#else
    (void)shard_paths;
    (void)use_mmap;
#endif
}

MmapShardPool::~MmapShardPool() {
#if defined(__linux__)
    for (auto& sh : shards_) {
        if (sh.base != nullptr) {
            (void)::munmap(const_cast<std::byte*>(sh.base), sh.size);
        }
        if (sh.fd >= 0) {
            if (sh.base == nullptr && sh.read_once) {
                (void)::posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            ::close(sh.fd);
        }
    }
#endif
}

MmapShardPool::MmapShardPool(MmapShardPool&& other) noexcept
    : shards_(std::move(other.shards_)),
      enable_readahead_(other.enable_readahead_) {
    other.shards_.clear();
}

MmapShardPool& MmapShardPool::operator=(MmapShardPool&& other) noexcept {
    if (this != &other) {
#if defined(__linux__)
        for (auto& sh : shards_) {
            if (sh.base != nullptr) {
                (void)::munmap(const_cast<std::byte*>(sh.base), sh.size);
            }
            if (sh.fd >= 0) {
                if (sh.base == nullptr && sh.read_once) {
                    (void)::posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
                }
                ::close(sh.fd);
            }
        }
#endif
        shards_ = std::move(other.shards_);
        enable_readahead_ = other.enable_readahead_;
        other.shards_.clear();
    }
    return *this;
}

size_t MmapShardPool::shard_size(size_t shard_idx) const noexcept {
    return shard_idx < shards_.size() ? shards_[shard_idx].size : 0u;
}

bool MmapShardPool::is_mapped(size_t shard_idx) const noexcept {
    return shard_idx < shards_.size() && shards_[shard_idx].base != nullptr;
}

bool MmapShardPool::has_fd(size_t shard_idx) const noexcept {
    return shard_idx < shards_.size() && shards_[shard_idx].fd >= 0;
}

void MmapShardPool::advise_willneed(size_t shard_idx,
                                    size_t file_offset,
                                    size_t len) const noexcept {
#if defined(__linux__)
    if (shard_idx >= shards_.size() || len == 0) return;
    const auto& sh = shards_[shard_idx];
    if (file_offset >= sh.size) return;
    const size_t clamped = std::min(len, sh.size - file_offset);
    if (sh.base == nullptr) {
        if (sh.fd >= 0) {
            (void)::posix_fadvise(sh.fd, static_cast<off_t>(file_offset),
                                  static_cast<off_t>(clamped), POSIX_FADV_WILLNEED);
        }
        return;
    }
    static const size_t page = []() noexcept -> size_t {
        const long raw_page = ::sysconf(_SC_PAGESIZE);
        return raw_page > 0 ? static_cast<size_t>(raw_page) : size_t{4096};
    }();
    const size_t aligned_off = file_offset & ~(page - 1u);
    const size_t aligned_len = std::min(
        sh.size - aligned_off,
        ((file_offset - aligned_off) + clamped + page - 1u) & ~(page - 1u));
    (void)::madvise(const_cast<std::byte*>(sh.base + aligned_off), aligned_len, MADV_WILLNEED);
#else
    (void)shard_idx;
    (void)file_offset;
    (void)len;
#endif
}

std::span<const std::byte> MmapShardPool::span_at(size_t shard_idx,
                                                  size_t file_offset,
                                                  size_t len) const {
    if (shard_idx >= shards_.size() || shards_[shard_idx].base == nullptr) {
        throw std::out_of_range("MmapShardPool: shard not mapped");
    }
    const auto& sh = shards_[shard_idx];
    if (file_offset > sh.size || len > sh.size - file_offset) {
        throw std::out_of_range("MmapShardPool: slice out of bounds");
    }
    return {sh.base + file_offset, len};
}

void MmapShardPool::pread_slice(size_t shard_idx,
                                size_t file_offset,
                                std::span<std::byte> dst,
                                WeightReadStats* stats) const {
    if (shard_idx >= shards_.size() || shards_[shard_idx].fd < 0) {
        throw std::out_of_range("MmapShardPool: shard fd not open");
    }
    const auto& sh = shards_[shard_idx];
    if (file_offset > sh.size || dst.size() > sh.size - file_offset) {
        throw std::out_of_range("MmapShardPool: pread slice out of bounds");
    }
#if defined(__linux__)
    using Clock = std::chrono::steady_clock;
    const auto start = stats ? Clock::now() : Clock::time_point{};
    size_t done = 0;
    while (done < dst.size()) {
        const ssize_t n = ::pread(
            sh.fd,
            dst.data() + done,
            dst.size() - done,
            static_cast<off_t>(file_offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("MmapShardPool: pread failed: " +
                                     std::string(std::strerror(errno)));
        }
        if (n == 0) {
            throw std::runtime_error("MmapShardPool: unexpected EOF during pread");
        }
        done += static_cast<size_t>(n);
    }
    if (stats) {
        stats->pread_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        stats->buffered_bytes += done;
        ++stats->buffered_reads;
    }
    if (sh.base == nullptr) {
        // Only the owning pool checks this flag after all readers have joined.
        std::atomic_ref<bool>(sh.read_once).store(true, std::memory_order_relaxed);
        // Immediately drop read-once non-mmap shard pages from the Linux host page cache
        // so streaming GPU weights to VRAM does not evict host-mapped Engram tables.
        if (dst.size() >= 65536u) {
            const auto before = stats ? Clock::now() : Clock::time_point{};
            (void)::posix_fadvise(
                sh.fd,
                static_cast<off_t>(file_offset),
                static_cast<off_t>(dst.size()),
                POSIX_FADV_DONTNEED);
            if (stats) {
                stats->evict_ms += std::chrono::duration<double, std::milli>(Clock::now() - before).count();
            }
        }
    }
#else
    const auto src = span_at(shard_idx, file_offset, dst.size());
    std::memcpy(dst.data(), src.data(), dst.size());
#endif
}

void MmapShardPool::copy_slice(size_t shard_idx,
                               size_t file_offset,
                               std::span<std::byte> dst,
                               bool nontemporal) const {
    if (!is_mapped(shard_idx) && has_fd(shard_idx)) {
        pread_slice(shard_idx, file_offset, dst);
        return;
    }
    const auto src = span_at(shard_idx, file_offset, dst.size());
    streaming_host_copy(dst.data(), src.data(), dst.size(), nontemporal);
}

WeightReader::WeightReader(const MmapShardPool& pool, bool direct_io) : pool_(pool) {
#if defined(__linux__) && defined(O_DIRECT)
    if (!direct_io) return;
    direct_fds_.resize(pool.shard_count(), -1);
    for (size_t i = 0; i < pool.shard_count(); ++i) {
        const auto& sh = pool.shards_[i];
        if (sh.base || sh.size < kDirectMinBytes) continue;
        // Reopen the same inode independently. Setting O_DIRECT on a duplicated
        // descriptor would also change the original descriptor for metadata reads.
        char path[64];
        std::snprintf(path, sizeof(path), "/proc/self/fd/%d", sh.fd);
        direct_fds_[i] = ::open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    }
#else
    (void)direct_io;
#endif
}

WeightReader::~WeightReader() {
#if defined(__linux__)
    for (const int fd : direct_fds_) {
        if (fd >= 0) ::close(fd);
    }
#endif
}

size_t WeightReader::slot_bytes(size_t chunk) const {
    if (direct_fds_.empty() || chunk < kDirectMinBytes) return chunk;
    if (chunk > SIZE_MAX - 3 * kDirectAlignment) throw std::overflow_error("weight slot too large");
    // Allow for aligning the staging pointer and rounding both ends of the file range.
    return ((chunk + kDirectAlignment - 1) / kDirectAlignment + 2) * kDirectAlignment;
}

std::span<const std::byte> WeightReader::read(size_t shard, size_t offset, size_t bytes,
                                              std::span<std::byte> slot, WeightReadStats* stats) const {
    if (shard >= pool_.shard_count() || offset > pool_.shard_size(shard) ||
        bytes > pool_.shard_size(shard) - offset || bytes > slot.size()) {
        throw std::out_of_range("weight read exceeds shard or staging slot");
    }
#if defined(__linux__) && defined(O_DIRECT)
    if (!direct_fds_.empty() && bytes >= kDirectMinBytes && !pool_.is_mapped(shard)) {
        const size_t prefix = offset % kDirectAlignment;
        const size_t wanted = prefix + bytes;
        const size_t rounded = (wanted + kDirectAlignment - 1) / kDirectAlignment * kDirectAlignment;
        size_t space = slot.size();
        void* ptr = slot.data();
        const int fd = direct_fds_[shard];
        if (fd >= 0 && std::align(kDirectAlignment, rounded, ptr, space)) {
            using Clock = std::chrono::steady_clock;
            const auto start = stats ? Clock::now() : Clock::time_point{};
            ssize_t n;
            do {
                n = ::pread(fd, ptr, rounded, static_cast<off_t>(offset - prefix));
            } while (n < 0 && errno == EINTR);
            const int error = errno;
            if (stats) {
                stats->pread_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
            // A short read at EOF is valid if only the trailing padding is missing.
            if (n >= 0 && static_cast<size_t>(n) >= wanted) {
                if (stats) {
                    ++stats->direct_reads;
                    stats->direct_bytes += bytes;
                }
                return {static_cast<const std::byte*>(ptr) + prefix, bytes};
            }
            if (n < 0 && error != EINVAL && error != EOPNOTSUPP && error != EFAULT) {
                throw std::runtime_error("Direct weight read failed: " + std::string(std::strerror(error)));
            }
        }
        if (stats) ++stats->direct_fallbacks;
    }
#endif
    pool_.pread_slice(shard, offset, slot.first(bytes), stats);
    return slot.first(bytes);
}

std::vector<H2DTransferItem> plan_weight_transfers(const MmapShardPool& shards,
                                                   std::span<const H2DTransferItem> items,
                                                   size_t split_bytes, size_t& total_bytes) {
    // Sort copies by (shard_index, file_offset) for optimal sequential page-cache / NVMe reads.
    std::vector<H2DTransferItem> sorted(items.begin(), items.end());
    std::sort(sorted.begin(), sorted.end(), [](const H2DTransferItem& a, const H2DTransferItem& b) {
        if (a.shard_index != b.shard_index) return a.shard_index < b.shard_index;
        return a.file_offset < b.file_offset;
    });

    total_bytes = 0;
    for (const auto& it : sorted) {
        if (it.shard_index >= shards.shard_count() || it.nbytes > SIZE_MAX - total_bytes ||
            it.file_offset > shards.shard_size(it.shard_index) ||
            it.nbytes > shards.shard_size(it.shard_index) - it.file_offset ||
            (it.nbytes && !it.dst_device)) {
            throw std::invalid_argument("invalid weight transfer range");
        }
        total_bytes += it.nbytes;
    }
    // Assign successive chunks of large tensors to different readers. Keep
    // the original tensor scheduling until the operator opts into lookahead.
    if (split_bytes) {
        std::vector<H2DTransferItem> chunks;
        for (const auto& it : sorted) {
            for (size_t pos = 0; pos < it.nbytes;) {
                const size_t bytes = std::min(split_bytes, it.nbytes - pos);
                chunks.push_back({it.shard_index, it.file_offset + pos, bytes,
                                  static_cast<std::byte*>(it.dst_device) + pos});
                pos += bytes;
            }
        }
        sorted.swap(chunks);
    }
    return sorted;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// -----------------------------------------------------------------------------
// ScopedStream & ThpPinnedBuffer
// -----------------------------------------------------------------------------

ScopedStream::ScopedStream()
    : stream(CudaStream::create(cudaStreamNonBlocking)),
      handle(stream.get()) {}

ThpPinnedBuffer::ThpPinnedBuffer(size_t bytes, bool enable_readahead) {
    if (bytes == 0) {
        throw std::invalid_argument("ThpPinnedBuffer size must be positive");
    }
#if defined(__linux__)
    if (enable_readahead) {
        const long raw_page = ::sysconf(_SC_PAGESIZE);
        const size_t page = raw_page > 0 ? static_cast<size_t>(raw_page) : size_t{4096};
        map_bytes_ = (bytes + page - 1u) & ~(page - 1u);
        void* p = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            if (map_bytes_ >= (2u << 20)) {
                (void)::madvise(p, map_bytes_, MADV_HUGEPAGE);
            }
#endif
            (void)::madvise(p, map_bytes_, MADV_WILLNEED);
            char* c = static_cast<char*>(p);
            for (size_t off = 0; off < map_bytes_; off += page) {
                c[off] = 0;
            }
            if (cudaHostRegister(p, map_bytes_, cudaHostRegisterDefault) == cudaSuccess) {
                ptr_ = static_cast<std::byte*>(p);
                registered_mmap_ = true;
                return;
            }
            (void)cudaGetLastError();
            (void)::munmap(p, map_bytes_);
            map_bytes_ = 0;
        }
    }
#else
    (void)enable_readahead;
#endif
    fallback_pinned_.allocate(bytes, cudaHostAllocDefault);
    ptr_ = fallback_pinned_.data();
}

ThpPinnedBuffer::~ThpPinnedBuffer() {
    if (registered_mmap_ && ptr_ != nullptr) {
        (void)cudaHostUnregister(ptr_);
#if defined(__linux__)
        (void)::munmap(ptr_, map_bytes_);
#endif
        ptr_ = nullptr;
        registered_mmap_ = false;
    }
}

// -----------------------------------------------------------------------------
// stream_shards_to_device
// -----------------------------------------------------------------------------

FastH2DStats stream_shards_to_device(const MmapShardPool& shards,
                                     std::span<const H2DTransferItem> items,
                                     const FastH2DOptions& opts) {
    FastH2DStats stats{};
    if (items.empty()) return stats;

    StartupTimer timer;

    const auto tuning = loader_tuning_from_env();
    const size_t chunk = tuning.chunk_bytes ? tuning.chunk_bytes : std::max<size_t>(4096, opts.chunk_bytes);
    const size_t num_streams = tuning.streams ? tuning.streams : std::max<size_t>(1, opts.num_streams);
    const size_t threads = tuning.threads ? tuning.threads : std::max<size_t>(1, opts.num_threads);
    // Keep tensor scheduling for direct I/O and skip page-cache prefetch.
    const bool direct = tuning.direct_io && opts.prefer_pread;
    const size_t readahead = direct ? 0 : tuning.readahead_bytes;
    WeightReader reader(shards, direct);
    const size_t stride = reader.slot_bytes(chunk);
    size_t total_bytes = 0;
    auto sorted = plan_weight_transfers(shards, items, readahead ? chunk : 0, total_bytes);
    if (sorted.empty()) return stats;
    const size_t workers = std::min(threads, sorted.size());
    if (stride > SIZE_MAX / 2 / workers) throw std::overflow_error("staging arena too large");
    const size_t lookahead = readahead / chunk;
    auto prefetch = [&](size_t i) {
        if (i < sorted.size()) {
            const auto& it = sorted[i];
            shards.advise_willneed(it.shard_index, it.file_offset,
                                   std::min(it.nbytes, readahead));
        }
    };
    const size_t ahead_count = readahead ? std::max<size_t>(1, lookahead) : 0;
    for (size_t i = 0; i < std::min(sorted.size(), ahead_count); ++i) prefetch(i);
    struct Timing : WeightReadStats { double read_ms = 0, wait_ms = 0; };
    std::vector<Timing> timings(workers);

    const bool any_mapped = [&]() noexcept {
        for (size_t i = 0; i < shards.shard_count(); ++i) {
            if (shards.is_mapped(i)) return true;
        }
        return false;
    }();
    const bool use_mmap_willneed = !ahead_count && opts.enable_readahead && !opts.prefer_pread && any_mapped;

    // Issue initial read-ahead window across the first few items for mmap mode.
    if (use_mmap_willneed) {
        const size_t prefetch_n = std::min<size_t>(sorted.size(), workers * 2u);
        for (size_t i = 0; i < prefetch_n; ++i) {
            if (shards.is_mapped(sorted[i].shard_index)) {
                shards.advise_willneed(sorted[i].shard_index, sorted[i].file_offset, sorted[i].nbytes);
            }
        }
    }

    // Single contiguous THP pinned staging buffer pool for all workers (1 mmap + 1 cudaHostRegister,
    // avoiding per-worker registration lock contention and cutting ring setup/teardown overhead).
    ThpPinnedBuffer staging_arena(workers * 2u * stride, opts.enable_readahead);

    std::atomic<size_t> next_item{0};
    std::atomic<bool> failed{false};
    std::vector<std::mutex> stream_mus(num_streams);
    std::mutex err_mu;
    std::exception_ptr first_err;

    std::vector<CudaStream> streams;
    streams.reserve(num_streams);
    for (size_t s = 0; s < num_streams; ++s) {
        streams.push_back(CudaStream::create(cudaStreamNonBlocking));
    }

    // Drain any in-flight H2D copies before staging_arena is unregistered/unmapped,
    // even if worker thread creation throws partway.
    struct StreamDrainGuard {
        std::vector<CudaStream>& streams;
        bool armed = true;
        ~StreamDrainGuard() noexcept {
            if (!armed) return;
            for (auto& st : streams) {
                if (st) (void)cudaStreamSynchronize(st.get());
            }
        }
    } drain_guard{streams};

    {
        std::vector<std::thread> pool;
        pool.reserve(workers);
        ThreadJoinGuard join_guard{pool, &failed};

        for (size_t w = 0; w < workers; ++w) {
            pool.emplace_back([&, w]() {
                try {
                    // Double-buffered THP pinned staging slices from the shared buffer pool.
                    std::byte* bufs[2] = {
                        staging_arena.data() + (w * 2u) * stride,
                        staging_arena.data() + (w * 2u + 1u) * stride,
                    };
                    CudaEvent ev0 = CudaEvent::create(cudaEventDisableTiming);
                    CudaEvent ev1 = CudaEvent::create(cudaEventDisableTiming);
                    cudaEvent_t evs[2] = {ev0.get(), ev1.get()};
                    bool slot_pending[2] = {false, false};
                    size_t slot = 0;
                    auto wait_slot = [&](size_t i) {
                        const double begin = tuning.profile ? timer.elapsed_ms() : 0.0;
                        Q4_CHECK(cudaEventSynchronize(evs[i]));
                        if (tuning.profile) timings[w].wait_ms += timer.elapsed_ms() - begin;
                    };
                    const size_t sidx = w % num_streams;
                    cudaStream_t stream = streams[sidx].get();

                    while (!failed.load(std::memory_order_acquire)) {
                        const size_t idx = next_item.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= sorted.size()) break;

                        if (ahead_count) prefetch(idx + ahead_count);
                        // Sliding lookahead advise (mmap mode only; pread uses POSIX_FADV_SEQUENTIAL).
                        if (use_mmap_willneed) {
                            const size_t ahead = idx + workers;
                            if (ahead < sorted.size() && shards.is_mapped(sorted[ahead].shard_index)) {
                                shards.advise_willneed(sorted[ahead].shard_index,
                                                       sorted[ahead].file_offset,
                                                       sorted[ahead].nbytes);
                            }
                        }

                        const H2DTransferItem& item = sorted[idx];
                        const bool do_pread =
                            (opts.prefer_pread && shards.has_fd(item.shard_index)) ||
                            (!shards.is_mapped(item.shard_index) && shards.has_fd(item.shard_index));
                        size_t off = 0;
                        while (off < item.nbytes && !failed.load(std::memory_order_acquire)) {
                            const size_t step = std::min(chunk, item.nbytes - off);
                            if (slot_pending[slot]) {
                                wait_slot(slot);
                                slot_pending[slot] = false;
                            }
                            const double begin = tuning.profile ? timer.elapsed_ms() : 0.0;
                            const std::byte* source = bufs[slot];
                            if (do_pread) {
                                source = reader.read(item.shard_index, item.file_offset + off, step,
                                                     {bufs[slot], stride},
                                                     tuning.profile ? &timings[w] : nullptr).data();
                            } else {
                                shards.copy_slice(
                                    item.shard_index,
                                    item.file_offset + off,
                                    std::span<std::byte>(bufs[slot], step),
                                    opts.nontemporal_copy);
                            }
                            if (tuning.profile) timings[w].read_ms += timer.elapsed_ms() - begin;
                            if (failed.load(std::memory_order_acquire)) {
                                break;
                            }
                            {
                                std::lock_guard<std::mutex> lock(stream_mus[sidx]);
                                Q4_CHECK(cudaMemcpyAsync(
                                    static_cast<std::byte*>(item.dst_device) + off,
                                    source,
                                    step,
                                    cudaMemcpyHostToDevice,
                                    stream));
                                Q4_CHECK(cudaEventRecord(evs[slot], stream));
                            }
                            slot_pending[slot] = true;
                            slot ^= 1u;
                            off += step;
                        }
                    }

                    for (size_t s = 0; s < 2; ++s) {
                        if (slot_pending[s]) {
                            wait_slot(s);
                        }
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        join_guard.cancel_on_exit = false;
    }

    if (first_err) {
        std::rethrow_exception(first_err);
    }

    for (auto& st : streams) {
        Q4_CHECK(cudaStreamSynchronize(st.get()));
    }
    drain_guard.armed = false;

    stats.total_bytes = total_bytes;
    stats.elapsed_ms = timer.elapsed_ms();
    if (tuning.profile) {
        Timing sum;
        for (const auto& t : timings) {
            sum.read_ms += t.read_ms;
            sum.wait_ms += t.wait_ms;
            sum.pread_ms += t.pread_ms;
            sum.evict_ms += t.evict_ms;
            sum.direct_bytes += t.direct_bytes;
            sum.buffered_bytes += t.buffered_bytes;
            sum.direct_fallbacks += t.direct_fallbacks;
        }
        std::fprintf(stderr, "FastH2D threads=%zu streams=%zu chunk_bytes=%zu read_ahead_bytes=%zu "
                     "total_ms=%.2f worker_read_ms_sum=%.2f worker_copy_wait_ms_sum=%.2f "
                     "worker_pread_ms_sum=%.2f worker_evict_ms_sum=%.2f direct_bytes=%zu "
                     "buffered_bytes=%zu direct_fallbacks=%zu\n",
                     workers, num_streams, chunk, readahead, stats.elapsed_ms, sum.read_ms,
                     sum.wait_ms, sum.pread_ms, sum.evict_ms, sum.direct_bytes, sum.buffered_bytes,
                     sum.direct_fallbacks);
    }
    return stats;
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
