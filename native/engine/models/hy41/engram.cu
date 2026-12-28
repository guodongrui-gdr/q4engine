#include "engine/models/hy41/engram.hpp"

#include "engine/ops/gemm.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_device.hpp"
#include "engine/ops/sm120_primitives.cuh"
#endif

namespace q4::engine::hy41 {

namespace {

constexpr size_t kWorkspaceAlign = 256;
constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8MinScale = 1.0e-12f;
constexpr float kGateAbsMin = 1.0e-6f;
constexpr float kInvSqrtHiddenSize = 0.018042195912175807f; // 1 / sqrt(3072)

// Small-batch Split-D parameters for hidden_size = 3072:
// 6 chunks of 512 BF16 elements (64 uint4 vectors = 2 uint4 per thread in a 32-lane warp).
constexpr size_t kEngramSplitDMaxTokens = 8;
constexpr size_t kEngramSplitDChunks = 6;
constexpr size_t kEngramSplitDTokenFloats = 80; // 13 * 6 = 78 floats padded to 80 (320 bytes)
constexpr size_t kMaxPoolWorkers = 32;
constexpr size_t kSortedGatherMinTokens = 4;
constexpr size_t kSortedGatherBlockCap = 256;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Policy for pipeline-issued madvise(MADV_WILLNEED) read-ahead hints:
// - Q4_HY41_ENGRAM_MADVISE=0|off|false : never issue per-step madvise in pipeline/staging.
// - Q4_HY41_ENGRAM_MADVISE=1|on|true   : always issue madvise in pipeline/staging.
// - Unset / auto (default)             : disabled; rely on parallel worker threads faulting
//   distinct mmap pages concurrently without extra madvise syscall or mmap_lock overhead.
// Note: direct calls to prefetch_engram_rows() always issue madvise regardless of this policy.
inline bool engram_pipeline_should_madvise(size_t num_tokens) noexcept {
    (void)num_tokens;
    static const int mode = []() noexcept -> int {
        const char* env = std::getenv("Q4_HY41_ENGRAM_MADVISE");
        if (env == nullptr || env[0] == '\0') {
            return 0; // direct parallel page faults with zero madvise syscall overhead
        }
        const std::string_view sv(env);
        if (sv == "1" || sv == "on" || sv == "ON" || sv == "true" || sv == "TRUE") {
            return 1;
        }
        return 0;
    }();
    return mode == 1;
}

inline size_t os_page_size() noexcept {
#if defined(__linux__)
    static const size_t page = []() noexcept -> size_t {
        const long raw = ::sysconf(_SC_PAGESIZE);
        return raw > 0 ? static_cast<size_t>(raw) : size_t{4096};
    }();
    return page;
#else
    return size_t{4096};
#endif
}

// Disable Linux default 128 KiB sequential mmap readahead (MADV_NORMAL) on random-access
// Engram tables so each cold page fault reads 4 KiB instead of 128 KiB (eliminating 32x
// NVMe read amplification and 32x page-cache pollution). Safe no-op for non-mmap tables.
inline void advise_engram_table_random(const Hy41EngramHostTable& table) noexcept {
#if defined(__linux__) && defined(MADV_RANDOM)
    if (table.mmap_pool == nullptr || table.data == nullptr ||
        table.num_rows == 0u || table.head_dim == 0u) {
        return;
    }
    const size_t row_bytes = table.head_dim * sizeof(uint16_t);
    if (table.num_rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return;
    }
    const size_t byte_len = table.num_rows * row_bytes;
    const size_t page = os_page_size();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(table.data);
    const uintptr_t aligned = addr & ~(static_cast<uintptr_t>(page) - 1u);
    const size_t aligned_len = byte_len + static_cast<size_t>(addr - aligned);
    (void)::madvise(reinterpret_cast<void*>(aligned), aligned_len, MADV_RANDOM);
#else
    (void)table;
#endif
}

inline uint64_t euclidean_mod_pos(int64_t x, uint64_t modulus) noexcept {
    if (x >= 0) {
        return static_cast<uint64_t>(x) % modulus;
    }
    const int64_t m = static_cast<int64_t>(modulus);
    int64_t r = x % m;
    if (r < 0) {
        r += m;
    }
    return static_cast<uint64_t>(r);
}

// IEEE round-to-nearest-even saturating FP32 -> FP8 E4M3FN conversion.
// Bit-exact with SM89+/SM120 cvt.rn.satfinite.e4m3x2.f32.
inline uint8_t f32_to_fp8_e4m3fn_cpu(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return 0x7Fu; // NaN
    }
    if (abs_bits >= 0x43E00000u) { // >= 448.0f or +Inf
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_bits == 0u) {
        return sign;
    }
    const int exp_f = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
    const uint32_t frac = abs_bits & 0x7FFFFFu;
    if (exp_f < -6) {
        // Subnormal values: m * 2^-9, m in [0..7].
        const int shift = 14 - exp_f;
        if (shift > 24) {
            return sign;
        }
        const uint32_t mant24 = frac | 0x800000u;
        uint32_t q = mant24 >> shift;
        const uint32_t rem = mant24 & ((uint32_t{1} << shift) - 1u);
        const uint32_t half = uint32_t{1} << (shift - 1);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        if (q >= 8u) {
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | q);
    }
    uint32_t q = frac >> 20;
    const uint32_t rem = frac & 0xFFFFFu;
    constexpr uint32_t kHalf = 0x80000u;
    if (rem > kHalf || (rem == kHalf && (q & 1u) != 0u)) {
        ++q;
    }
    int e4 = exp_f + 7;
    if (q >= 8u) {
        q = 0u;
        ++e4;
    }
    if (e4 > 15 || (e4 == 15 && q >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | q);
}

inline size_t checked_embed_elements(size_t num_tokens) {
    if (num_tokens > std::numeric_limits<size_t>::max() / Hy41Config::kEngramEmbedDim) {
        throw std::overflow_error("Hy41Engram: token count overflow");
    }
    return num_tokens * Hy41Config::kEngramEmbedDim;
}

inline const uint16_t* resolve_head_norm_ptr(const Hy41EngramHostLayerWeights& w,
                                             size_t head_idx) noexcept {
    if (w.lookup_per_head_norms[head_idx] != nullptr) {
        return w.lookup_per_head_norms[head_idx];
    }
    if (w.lookup_per_head_norms_packed != nullptr) {
        return w.lookup_per_head_norms_packed + head_idx * Hy41Config::kEngramHeadDim;
    }
    return nullptr;
}

inline const uint16_t* resolve_stream_weight_ptr(
    const std::array<const uint16_t*, Hy41Config::kHcMult>& arr,
    const uint16_t* packed,
    size_t stream_idx,
    size_t stride) noexcept {
    if (arr[stream_idx] != nullptr) {
        return arr[stream_idx];
    }
    if (packed != nullptr) {
        return packed + stream_idx * stride;
    }
    return nullptr;
}

// ============================================================================
// Persistent two-priority CPU worker thread pool (reused by gather & pipeline)
// ============================================================================

class EngramThreadPool {
public:
    explicit EngramThreadPool(size_t initial_workers = 0) {
        if (initial_workers > 0) {
            ensure_workers(initial_workers);
        }
    }

    ~EngramThreadPool() noexcept {
        shutdown();
    }

    EngramThreadPool(const EngramThreadPool&) = delete;
    EngramThreadPool& operator=(const EngramThreadPool&) = delete;

    void ensure_workers(size_t target) {
        const size_t capped = std::min(target, kMaxPoolWorkers);
        std::lock_guard<std::mutex> lk(mtx_);
        if (stopped_) {
            return;
        }
        while (workers_.size() < capped) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    void enqueue_batch(std::vector<std::pair<std::function<void()>, bool>>& tasks) {
        if (tasks.empty()) {
            return;
        }
        const size_t count = tasks.size();
        size_t num_workers = 0u;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stopped_) {
                throw std::runtime_error("EngramThreadPool: pool is stopped");
            }
            num_workers = workers_.size();
            for (auto& item : tasks) {
                if (item.second) {
                    high_q_.push_back(std::move(item.first));
                } else {
                    normal_q_.push_back(std::move(item.first));
                }
            }
            queued_count_.fetch_add(count, std::memory_order_release);
        }
        if (count == 1u) {
            cv_.notify_one();
        } else if (count >= num_workers) {
            cv_.notify_all();
        } else {
            // Wake only as many parked workers as there are newly enqueued tasks so warm
            // small batches (e.g. B=1) do not trigger a thundering herd on idle threads.
            for (size_t i = 0u; i < count; ++i) {
                cv_.notify_one();
            }
        }
    }

    void shutdown() noexcept {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stopped_) {
                return;
            }
            stopped_ = true;
            stopped_atomic_.store(true, std::memory_order_release);
            to_join.swap(workers_);
        }
        cv_.notify_all();
        for (std::thread& th : to_join) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

private:
    void worker_loop() noexcept {
        for (;;) {
            // Brief spin for bursty chunk arrivals before parking on the condition variable
            // so idle workers still consume zero CPU between decode steps.
            if (queued_count_.load(std::memory_order_acquire) == 0u &&
                !stopped_atomic_.load(std::memory_order_acquire)) {
                const auto spin_deadline =
                    std::chrono::steady_clock::now() + std::chrono::microseconds(8);
                while (queued_count_.load(std::memory_order_acquire) == 0u &&
                       !stopped_atomic_.load(std::memory_order_acquire)) {
                    if (std::chrono::steady_clock::now() >= spin_deadline) {
                        break;
                    }
                    for (int i = 0; i < 16; ++i) {
                        cpu_relax();
                    }
                }
            }

            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this]() {
                    return stopped_ || !high_q_.empty() || !normal_q_.empty();
                });
                if (!high_q_.empty()) {
                    task = std::move(high_q_.front());
                    high_q_.pop_front();
                    queued_count_.fetch_sub(1u, std::memory_order_relaxed);
                } else if (!normal_q_.empty()) {
                    task = std::move(normal_q_.front());
                    normal_q_.pop_front();
                    queued_count_.fetch_sub(1u, std::memory_order_relaxed);
                } else if (stopped_) {
                    return;
                }
            }
            if (task) {
                task();
            }
        }
    }

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> high_q_;
    std::deque<std::function<void()>> normal_q_;
    std::vector<std::thread> workers_;
    std::atomic<size_t> queued_count_{0};
    std::atomic<bool> stopped_atomic_{false};
    bool stopped_ = false;
};

EngramThreadPool& shared_engram_gather_pool() {
    static EngramThreadPool pool(0);
    return pool;
}

// Prefetch all 3 cachelines (+0, +64, +128) of one 192-byte BF16 head row.
inline void prefetch_engram_row_3cl(const uint16_t* table_data,
                                    uint64_t row_idx,
                                    size_t num_rows) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (row_idx < num_rows) [[likely]] {
        const auto* p = reinterpret_cast<const char*>(
            table_data + row_idx * Hy41Config::kEngramHeadDim);
        __builtin_prefetch(p, 0, 0);
        __builtin_prefetch(p + 64, 0, 0);
        __builtin_prefetch(p + 128, 0, 0);
    }
#else
    (void)table_data;
    (void)row_idx;
    (void)num_rows;
#endif
}

// Gather tokens [t_begin, t_end) from table into dst_bf16 with inline bounds validation
// and 2-head-ahead 3-cacheline prefetching. Returns false if any active row index is out of range.
inline bool gather_engram_range_cpu(const Hy41EngramHostTable& table,
                                    const uint64_t* rows,
                                    const uint8_t* ple_mask,
                                    uint16_t* dst_bf16,
                                    size_t t_begin,
                                    size_t t_end) noexcept {
    constexpr size_t kHeadDim = Hy41Config::kEngramHeadDim;
    constexpr size_t kTotalHeads = Hy41Config::kEngramTotalHeads;
    constexpr size_t kHeadBytes = kHeadDim * sizeof(uint16_t);
    constexpr size_t kTokenBytes = Hy41Config::kEngramEmbedDim * sizeof(uint16_t);
    const uint16_t* table_data = table.data;
    const size_t num_rows = table.num_rows;

    for (size_t t = t_begin; t < t_end; ++t) {
        uint16_t* dst_tok = dst_bf16 + t * Hy41Config::kEngramEmbedDim;
        if (ple_mask != nullptr && ple_mask[t] == 0u) {
            std::memset(dst_tok, 0, kTokenBytes);
            continue;
        }
        const uint64_t* tok_rows = rows + t * kTotalHeads;
        // Prime the first two heads before entering the copy loop.
        prefetch_engram_row_3cl(table_data, tok_rows[0], num_rows);
        prefetch_engram_row_3cl(table_data, tok_rows[1], num_rows);
        for (size_t h = 0; h < kTotalHeads; ++h) {
            if (h + 2u < kTotalHeads) {
                prefetch_engram_row_3cl(table_data, tok_rows[h + 2u], num_rows);
            }
            const uint64_t r = tok_rows[h];
            if (r >= num_rows) [[unlikely]] {
                return false;
            }
            const uint16_t* src = table_data + r * kHeadDim;
            std::memcpy(dst_tok + h * kHeadDim, src, kHeadBytes);
        }
    }
    return true;
}

// Gather a head range [h_begin, h_end) for a single token index (used to split small batches
// across disjoint 8-head half-tokens with zero false sharing).
inline bool gather_engram_head_range_cpu(const Hy41EngramHostTable& table,
                                         const uint64_t* rows,
                                         const uint8_t* ple_mask,
                                         uint16_t* dst_bf16,
                                         size_t token_idx,
                                         size_t h_begin,
                                         size_t h_end) noexcept {
    constexpr size_t kHeadDim = Hy41Config::kEngramHeadDim;
    constexpr size_t kTotalHeads = Hy41Config::kEngramTotalHeads;
    constexpr size_t kHeadBytes = kHeadDim * sizeof(uint16_t);
    uint16_t* dst_tok = dst_bf16 + token_idx * Hy41Config::kEngramEmbedDim;
    if (ple_mask != nullptr && ple_mask[token_idx] == 0u) {
        std::memset(dst_tok + h_begin * kHeadDim, 0, (h_end - h_begin) * kHeadBytes);
        return true;
    }
    const uint16_t* table_data = table.data;
    const size_t num_rows = table.num_rows;
    const uint64_t* tok_rows = rows + token_idx * kTotalHeads;
    if (h_begin < h_end) {
        prefetch_engram_row_3cl(table_data, tok_rows[h_begin], num_rows);
    }
    if (h_begin + 1u < h_end) {
        prefetch_engram_row_3cl(table_data, tok_rows[h_begin + 1u], num_rows);
    }
    for (size_t h = h_begin; h < h_end; ++h) {
        if (h + 2u < h_end) {
            prefetch_engram_row_3cl(table_data, tok_rows[h + 2u], num_rows);
        }
        const uint64_t r = tok_rows[h];
        if (r >= num_rows) [[unlikely]] {
            return false;
        }
        std::memcpy(dst_tok + h * kHeadDim, table_data + r * kHeadDim, kHeadBytes);
    }
    return true;
}

// Gather half-token units [u_begin, u_end) where u = token_idx * 2 + half (half in {0, 1}).
// Each half-token covers 8 heads = 1,536 bytes (exact 24 cache lines), so adjacent workers
// write disjoint cache lines with zero false sharing.
inline bool gather_engram_half_range_cpu(const Hy41EngramHostTable& table,
                                         const uint64_t* rows,
                                         const uint8_t* ple_mask,
                                         uint16_t* dst_bf16,
                                         size_t u_begin,
                                         size_t u_end) noexcept {
    constexpr size_t kHalfHeads = Hy41Config::kEngramHeadsPerOrder; // 8
    for (size_t u = u_begin; u < u_end; ++u) {
        const size_t t = u >> 1;
        const size_t h_begin = (u & 1u) * kHalfHeads;
        if (!gather_engram_head_range_cpu(
                table, rows, ple_mask, dst_bf16, t, h_begin, h_begin + kHalfHeads)) {
            return false;
        }
    }
    return true;
}

struct SortedEngramRow {
    uint64_t row;
    uint32_t tok;
};

inline void sort_engram_rows(SortedEngramRow* begin, size_t n) noexcept {
    if (n <= 16u) {
        for (size_t i = 1u; i < n; ++i) {
            const SortedEngramRow key = begin[i];
            size_t j = i;
            while (j > 0u && begin[j - 1u].row > key.row) {
                begin[j] = begin[j - 1u];
                --j;
            }
            begin[j] = key;
        }
    } else {
        std::sort(begin, begin + n,
                  [](const SortedEngramRow& a, const SortedEngramRow& b) noexcept {
                      return a.row < b.row;
                  });
    }
}

// Head-major sorted-offset gather for chunks with >= 4 tokens:
// processes sub-blocks of up to 256 tokens strictly on stack (zero heap allocation),
// iterating head 0..15 with row offsets sorted ascending inside each head so duplicate
// n-grams hit L1 cache and mmap faults advance monotonically across the table.
inline bool gather_engram_range_sorted_cpu(const Hy41EngramHostTable& table,
                                           const uint64_t* rows,
                                           const uint8_t* ple_mask,
                                           uint16_t* dst_bf16,
                                           size_t t_begin,
                                           size_t t_end) noexcept {
    const size_t total = (t_end > t_begin) ? (t_end - t_begin) : size_t{0};
    if (total < kSortedGatherMinTokens) {
        return gather_engram_range_cpu(table, rows, ple_mask, dst_bf16, t_begin, t_end);
    }

    constexpr size_t kHeadDim = Hy41Config::kEngramHeadDim;
    constexpr size_t kTotalHeads = Hy41Config::kEngramTotalHeads;
    constexpr size_t kHeadBytes = kHeadDim * sizeof(uint16_t);
    constexpr size_t kTokenBytes = Hy41Config::kEngramEmbedDim * sizeof(uint16_t);
    const uint16_t* table_data = table.data;
    const size_t num_rows = table.num_rows;

    std::array<uint32_t, kSortedGatherBlockCap> active_toks{};
    std::array<SortedEngramRow, kSortedGatherBlockCap> entries{};

    for (size_t blk_begin = t_begin; blk_begin < t_end; blk_begin += kSortedGatherBlockCap) {
        const size_t blk_end = std::min(t_end, blk_begin + kSortedGatherBlockCap);
        size_t num_active = 0u;
        for (size_t t = blk_begin; t < blk_end; ++t) {
            if (ple_mask != nullptr && ple_mask[t] == 0u) {
                std::memset(dst_bf16 + t * Hy41Config::kEngramEmbedDim, 0, kTokenBytes);
            } else {
                active_toks[num_active++] = static_cast<uint32_t>(t);
            }
        }
        if (num_active == 0u) {
            continue;
        }

        for (size_t h = 0u; h < kTotalHeads; ++h) {
            for (size_t i = 0u; i < num_active; ++i) {
                const uint32_t tok = active_toks[i];
                const uint64_t r = rows[static_cast<size_t>(tok) * kTotalHeads + h];
                if (r >= num_rows) [[unlikely]] {
                    return false;
                }
                entries[i] = SortedEngramRow{r, tok};
            }
            sort_engram_rows(entries.data(), num_active);

            prefetch_engram_row_3cl(table_data, entries[0].row, num_rows);
            if (num_active > 1u) {
                prefetch_engram_row_3cl(table_data, entries[1].row, num_rows);
            }
            const size_t h_off = h * kHeadDim;
            for (size_t i = 0u; i < num_active; ++i) {
                if (i + 2u < num_active && entries[i + 2u].row != entries[i + 1u].row) {
                    prefetch_engram_row_3cl(table_data, entries[i + 2u].row, num_rows);
                }
                const uint16_t* src = table_data + entries[i].row * kHeadDim;
                uint16_t* dst =
                    dst_bf16 +
                    static_cast<size_t>(entries[i].tok) * Hy41Config::kEngramEmbedDim +
                    h_off;
                std::memcpy(dst, src, kHeadBytes);
            }
        }
    }
    return true;
}

// Gather whole-token wave slice [w_begin, w_end) in [B, block_len] Verify layout for
// positions [t_begin, t_begin + new_slots).
inline bool gather_engram_strided_wave_cpu(const Hy41EngramHostTable& table,
                                           const uint64_t* rows,
                                           const uint8_t* ple_mask,
                                           uint16_t* dst_bf16,
                                           size_t block_len,
                                           size_t t_begin,
                                           size_t new_slots,
                                           size_t w_begin,
                                           size_t w_end) noexcept {
    for (size_t w = w_begin; w < w_end; ++w) {
        const size_t b = w / new_slots;
        const size_t t_pos = t_begin + (w % new_slots);
        const size_t tok_idx = b * block_len + t_pos;
        if (!gather_engram_range_cpu(table, rows, ple_mask, dst_bf16, tok_idx, tok_idx + 1u)) {
            return false;
        }
    }
    return true;
}

// Gather half-token wave slice [u_begin, u_end) where u = w * 2 + half (half in {0, 1}),
// each unit covering 8 heads (1,536 bytes = 24 exact cache lines) in [B, block_len] layout.
inline bool gather_engram_strided_wave_half_cpu(const Hy41EngramHostTable& table,
                                                const uint64_t* rows,
                                                const uint8_t* ple_mask,
                                                uint16_t* dst_bf16,
                                                size_t block_len,
                                                size_t t_begin,
                                                size_t new_slots,
                                                size_t u_begin,
                                                size_t u_end) noexcept {
    constexpr size_t kHalfHeads = Hy41Config::kEngramHeadsPerOrder; // 8
    for (size_t u = u_begin; u < u_end; ++u) {
        const size_t w = u >> 1;
        const size_t h_begin = (u & 1u) * kHalfHeads;
        const size_t b = w / new_slots;
        const size_t t_pos = t_begin + (w % new_slots);
        const size_t tok_idx = b * block_len + t_pos;
        if (!gather_engram_head_range_cpu(
                table, rows, ple_mask, dst_bf16, tok_idx, h_begin, h_begin + kHalfHeads)) {
            return false;
        }
    }
    return true;
}

// Issue madvise(MADV_WILLNEED) hints with stack-local page deduplication (zero heap alloc).
// When ple_mask is non-empty and matches num_tokens, masked tokens are skipped completely.
void prefetch_engram_rows_dedup(const Hy41EngramHostTable& table,
                                std::span<const uint64_t> rows,
                                std::span<const uint8_t> ple_mask) noexcept {
    if (table.mmap_pool == nullptr || rows.empty() || table.num_rows == 0) {
        return;
    }
    const size_t row_bytes = table.head_dim * sizeof(uint16_t);
    if (row_bytes == 0) {
        return;
    }
    const size_t page = os_page_size();
    const size_t page_mask = ~(page - 1u);

    // Direct-mapped cache of recently advised aligned page offsets.
    // Collisions only cause harmless repeat hints and never drop an un-advised page.
    constexpr size_t kSeenMask = 1023u;
    std::array<size_t, kSeenMask + 1u> seen;
    seen.fill(std::numeric_limits<size_t>::max());

    auto hash_page = [](size_t aligned_off) noexcept -> size_t {
        return ((aligned_off >> 12) ^ (aligned_off >> 22)) & kSeenMask;
    };

    auto advise_row = [&](uint64_t r) noexcept {
        if (r >= table.num_rows) {
            return;
        }
        const size_t byte_off = table.file_offset + static_cast<size_t>(r) * row_bytes;
        const size_t p0 = byte_off & page_mask;
        const size_t p1 = (byte_off + row_bytes - 1u) & page_mask;
        const size_t s0 = hash_page(p0);
        const bool new0 = (seen[s0] != p0);
        if (p0 == p1) {
            if (!new0) {
                return;
            }
            seen[s0] = p0;
            table.mmap_pool->advise_willneed(table.mmap_shard_idx, p0, page);
            return;
        }
        const size_t s1 = hash_page(p1);
        const bool new1 = (seen[s1] != p1);
        if (new0 && new1) {
            seen[s0] = p0;
            seen[s1] = p1;
            table.mmap_pool->advise_willneed(table.mmap_shard_idx, p0, page * 2u);
        } else if (new0) {
            seen[s0] = p0;
            table.mmap_pool->advise_willneed(table.mmap_shard_idx, p0, page);
        } else if (new1) {
            seen[s1] = p1;
            table.mmap_pool->advise_willneed(table.mmap_shard_idx, p1, page);
        }
    };

    const bool has_valid_mask =
        !ple_mask.empty() &&
        rows.size() == ple_mask.size() * Hy41Config::kEngramTotalHeads;
    if (has_valid_mask) {
        const size_t num_tokens = ple_mask.size();
        for (size_t t = 0; t < num_tokens; ++t) {
            if (ple_mask[t] == 0u) {
                continue;
            }
            const uint64_t* tok_rows = rows.data() + t * Hy41Config::kEngramTotalHeads;
            for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
                advise_row(tok_rows[h]);
            }
        }
    } else {
        for (uint64_t r : rows) {
            advise_row(r);
        }
    }
}

// Compute 16 head row indices for a single token triple into out_rows[16].
inline void compute_slot_rows_for_token(size_t slot,
                                        int64_t c0,
                                        int64_t c1,
                                        int64_t c2,
                                        uint64_t* out_rows) noexcept {
    const auto& multipliers = Hy41Config::kEngramMultipliers[slot];
    const auto& primes = Hy41Config::kEngramHeadPrimes[slot];
    const auto head_offsets = compute_engram_head_offsets(slot);
    const uint64_t m0 = static_cast<uint64_t>(c0) * static_cast<uint64_t>(multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(c1) * static_cast<uint64_t>(multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(c2) * static_cast<uint64_t>(multipliers[2]);

    const int64_t mix2 = static_cast<int64_t>(m0 ^ m1);
    const int64_t mix3 = static_cast<int64_t>(m0 ^ m1 ^ m2);

    for (size_t h = 0; h < Hy41Config::kEngramHeadsPerOrder; ++h) {
        out_rows[h] = head_offsets[h] + euclidean_mod_pos(mix2, primes[h]);
    }
    for (size_t h = Hy41Config::kEngramHeadsPerOrder; h < Hy41Config::kEngramTotalHeads; ++h) {
        out_rows[h] = head_offsets[h] + euclidean_mod_pos(mix3, primes[h]);
    }
}

// Compute 8 head row indices for one half-token (half == 0: bigrams 0..7; half == 1: trigrams 8..15).
inline void compute_slot_half_rows_for_token(size_t slot,
                                             int64_t c0,
                                             int64_t c1,
                                             int64_t c2,
                                             size_t half,
                                             uint64_t* out_half_rows) noexcept {
    constexpr size_t kHalfHeads = Hy41Config::kEngramHeadsPerOrder; // 8
    const auto& multipliers = Hy41Config::kEngramMultipliers[slot];
    const auto& primes = Hy41Config::kEngramHeadPrimes[slot];
    const auto head_offsets = compute_engram_head_offsets(slot);
    const uint64_t m0 = static_cast<uint64_t>(c0) * static_cast<uint64_t>(multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(c1) * static_cast<uint64_t>(multipliers[1]);

    if (half == 0u) {
        const int64_t mix2 = static_cast<int64_t>(m0 ^ m1);
        for (size_t h = 0u; h < kHalfHeads; ++h) {
            out_half_rows[h] = head_offsets[h] + euclidean_mod_pos(mix2, primes[h]);
        }
    } else {
        const uint64_t m2 = static_cast<uint64_t>(c2) * static_cast<uint64_t>(multipliers[2]);
        const int64_t mix3 = static_cast<int64_t>(m0 ^ m1 ^ m2);
        for (size_t h = 0u; h < kHalfHeads; ++h) {
            const size_t gh = h + kHalfHeads;
            out_half_rows[h] = head_offsets[gh] + euclidean_mod_pos(mix3, primes[gh]);
        }
    }
}

// Fused hash + gather for half-token units [u_begin, u_end) (u = token_idx * 2 + half).
// Keeps row indices in stack registers (zero slot.rows traffic) and writes disjoint
// 1,536-byte (24 cache-line) output slices.
inline bool hash_and_gather_half_range_cpu(size_t slot,
                                           const Hy41EngramHostTable& table,
                                           const int64_t* comp_t0,
                                           const int64_t* comp_t1,
                                           const int64_t* comp_t2,
                                           const uint8_t* ple_mask,
                                           uint16_t* dst_bf16,
                                           size_t u_begin,
                                           size_t u_end,
                                           bool do_madvise) noexcept {
    constexpr size_t kHeadDim = Hy41Config::kEngramHeadDim;
    constexpr size_t kHalfHeads = Hy41Config::kEngramHeadsPerOrder; // 8
    constexpr size_t kHeadBytes = kHeadDim * sizeof(uint16_t);
    const uint16_t* table_data = table.data;
    const size_t num_rows = table.num_rows;

    std::array<uint64_t, kHalfHeads> half_rows{};
    for (size_t u = u_begin; u < u_end; ++u) {
        const size_t t = u >> 1;
        const size_t half = u & 1u;
        const size_t h_begin = half * kHalfHeads;
        uint16_t* dst_half =
            dst_bf16 + t * Hy41Config::kEngramEmbedDim + h_begin * kHeadDim;
        if (ple_mask != nullptr && ple_mask[t] == 0u) {
            std::memset(dst_half, 0, kHalfHeads * kHeadBytes);
            continue;
        }
        compute_slot_half_rows_for_token(
            slot, comp_t0[t], comp_t1[t], comp_t2[t], half, half_rows.data());
        if (do_madvise) {
            prefetch_engram_rows_dedup(table, half_rows, {});
        }
        prefetch_engram_row_3cl(table_data, half_rows[0], num_rows);
        prefetch_engram_row_3cl(table_data, half_rows[1], num_rows);
        for (size_t h = 0u; h < kHalfHeads; ++h) {
            if (h + 2u < kHalfHeads) {
                prefetch_engram_row_3cl(table_data, half_rows[h + 2u], num_rows);
            }
            const uint64_t r = half_rows[h];
            if (r >= num_rows) [[unlikely]] {
                return false;
            }
            std::memcpy(dst_half + h * kHeadDim, table_data + r * kHeadDim, kHeadBytes);
        }
    }
    return true;
}

// Fused parallel hash + gather for whole-token slice [t_begin, t_end).
// For chunks with >= 4 tokens, uses stack-local head-major sorted-offset gathering for
// ascending file offsets and L1 reuse on duplicate n-grams.
inline bool hash_and_gather_range_cpu(size_t slot,
                                      const Hy41EngramHostTable& table,
                                      const int64_t* comp_t0,
                                      const int64_t* comp_t1,
                                      const int64_t* comp_t2,
                                      const uint8_t* ple_mask,
                                      uint64_t* scratch_rows,
                                      uint16_t* dst_bf16,
                                      size_t t_begin,
                                      size_t t_end,
                                      bool do_madvise) noexcept {
    constexpr size_t kHeadDim = Hy41Config::kEngramHeadDim;
    constexpr size_t kTotalHeads = Hy41Config::kEngramTotalHeads;
    constexpr size_t kHeadBytes = kHeadDim * sizeof(uint16_t);
    constexpr size_t kTokenBytes = Hy41Config::kEngramEmbedDim * sizeof(uint16_t);
    const size_t count = (t_end > t_begin) ? (t_end - t_begin) : size_t{0};
    if (count == 0u) {
        return true;
    }

    if (do_madvise && scratch_rows != nullptr) {
        for (size_t t = t_begin; t < t_end; ++t) {
            compute_slot_rows_for_token(
                slot, comp_t0[t], comp_t1[t], comp_t2[t],
                scratch_rows + t * kTotalHeads);
        }
        prefetch_engram_rows_dedup(
            table,
            std::span<const uint64_t>(scratch_rows + t_begin * kTotalHeads, count * kTotalHeads),
            (ple_mask != nullptr) ? std::span<const uint8_t>(ple_mask + t_begin, count)
                                  : std::span<const uint8_t>{});
        return gather_engram_range_sorted_cpu(
            table, scratch_rows, ple_mask, dst_bf16, t_begin, t_end);
    }

    const uint16_t* table_data = table.data;
    const size_t num_rows = table.num_rows;

    if (count < kSortedGatherMinTokens) {
        std::array<uint64_t, kTotalHeads> tok_rows{};
        for (size_t t = t_begin; t < t_end; ++t) {
            uint16_t* dst_tok = dst_bf16 + t * Hy41Config::kEngramEmbedDim;
            if (ple_mask != nullptr && ple_mask[t] == 0u) {
                std::memset(dst_tok, 0, kTokenBytes);
                continue;
            }
            compute_slot_rows_for_token(
                slot, comp_t0[t], comp_t1[t], comp_t2[t], tok_rows.data());
            prefetch_engram_row_3cl(table_data, tok_rows[0], num_rows);
            prefetch_engram_row_3cl(table_data, tok_rows[1], num_rows);
            for (size_t h = 0u; h < kTotalHeads; ++h) {
                if (h + 2u < kTotalHeads) {
                    prefetch_engram_row_3cl(table_data, tok_rows[h + 2u], num_rows);
                }
                const uint64_t r = tok_rows[h];
                if (r >= num_rows) [[unlikely]] {
                    return false;
                }
                std::memcpy(dst_tok + h * kHeadDim, table_data + r * kHeadDim, kHeadBytes);
            }
        }
        return true;
    }

    const auto& multipliers = Hy41Config::kEngramMultipliers[slot];
    const auto& primes = Hy41Config::kEngramHeadPrimes[slot];
    const auto head_offsets = compute_engram_head_offsets(slot);

    std::array<uint32_t, kSortedGatherBlockCap> active_toks{};
    std::array<int64_t, kSortedGatherBlockCap> mix2_buf{};
    std::array<int64_t, kSortedGatherBlockCap> mix3_buf{};
    std::array<SortedEngramRow, kSortedGatherBlockCap> entries{};

    for (size_t blk_begin = t_begin; blk_begin < t_end; blk_begin += kSortedGatherBlockCap) {
        const size_t blk_end = std::min(t_end, blk_begin + kSortedGatherBlockCap);
        size_t num_active = 0u;
        for (size_t t = blk_begin; t < blk_end; ++t) {
            if (ple_mask != nullptr && ple_mask[t] == 0u) {
                std::memset(dst_bf16 + t * Hy41Config::kEngramEmbedDim, 0, kTokenBytes);
            } else {
                const uint64_t m0 =
                    static_cast<uint64_t>(comp_t0[t]) * static_cast<uint64_t>(multipliers[0]);
                const uint64_t m1 =
                    static_cast<uint64_t>(comp_t1[t]) * static_cast<uint64_t>(multipliers[1]);
                const uint64_t m2 =
                    static_cast<uint64_t>(comp_t2[t]) * static_cast<uint64_t>(multipliers[2]);
                active_toks[num_active] = static_cast<uint32_t>(t);
                mix2_buf[num_active] = static_cast<int64_t>(m0 ^ m1);
                mix3_buf[num_active] = static_cast<int64_t>(m0 ^ m1 ^ m2);
                ++num_active;
            }
        }
        if (num_active == 0u) {
            continue;
        }

        for (size_t h = 0u; h < kTotalHeads; ++h) {
            const int64_t* mix_src =
                (h < Hy41Config::kEngramHeadsPerOrder) ? mix2_buf.data() : mix3_buf.data();
            const uint64_t prime_h = primes[h];
            const uint64_t base_h = head_offsets[h];
            for (size_t i = 0u; i < num_active; ++i) {
                const uint64_t r = base_h + euclidean_mod_pos(mix_src[i], prime_h);
                if (r >= num_rows) [[unlikely]] {
                    return false;
                }
                entries[i] = SortedEngramRow{r, active_toks[i]};
            }
            sort_engram_rows(entries.data(), num_active);

            prefetch_engram_row_3cl(table_data, entries[0].row, num_rows);
            if (num_active > 1u) {
                prefetch_engram_row_3cl(table_data, entries[1].row, num_rows);
            }
            const size_t h_off = h * kHeadDim;
            for (size_t i = 0u; i < num_active; ++i) {
                if (i + 2u < num_active && entries[i + 2u].row != entries[i + 1u].row) {
                    prefetch_engram_row_3cl(table_data, entries[i + 2u].row, num_rows);
                }
                const uint16_t* src = table_data + entries[i].row * kHeadDim;
                uint16_t* dst =
                    dst_bf16 +
                    static_cast<size_t>(entries[i].tok) * Hy41Config::kEngramEmbedDim +
                    h_off;
                std::memcpy(dst, src, kHeadBytes);
            }
        }
    }
    return true;
}

#if defined(__CUDACC__)

// ============================================================================
// Device-side math and 128-bit vectorized BF16 helpers (zero libdevice calls)
// ============================================================================

__device__ __forceinline__ float bf16_lo_f32(uint32_t pair_bits) noexcept {
    return __uint_as_float(pair_bits << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t pair_bits) noexcept {
    return __uint_as_float(pair_bits & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) noexcept {
    const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
    uint32_t bits = 0u;
    memcpy(&bits, &packed, sizeof(bits));
    return bits;
}

// Fast reciprocal with one Newton-Raphson step (~0.5-1 ULP FP32, zero function call).
__device__ __forceinline__ float fast_rcp_f32(float x) noexcept {
    float y = 0.0f;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    y = fmaf(y, fmaf(-x, y, 1.0f), y);
    return y;
}

// Fast positive square root via hardware SFU (zero function call).
__device__ __forceinline__ float fast_sqrt_pos_f32(float x) noexcept {
    float y = 0.0f;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Overflow-free sigmoid using -|g| * log2(e) <= 0 so ex2 stays in [0, 1].
__device__ __forceinline__ float fast_sigmoid_f32(float g) noexcept {
    constexpr float kNegLog2E = -1.4426950408889634074f;
    float e = 0.0f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(fabsf(g) * kNegLog2E));
    const float inv_denom = fast_rcp_f32(1.0f + e);
    return (g >= 0.0f) ? inv_denom : (e * inv_denom);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn_dev(float v) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t packed = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(packed)
        : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    const uint32_t bits = __float_as_uint(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return 0x7Fu;
    }
    if (abs_bits >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_bits == 0u) {
        return sign;
    }
    const int exp_f = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
    const uint32_t frac = abs_bits & 0x7FFFFFu;
    if (exp_f < -6) {
        const int shift = 14 - exp_f;
        if (shift > 24) {
            return sign;
        }
        const uint32_t mant24 = frac | 0x800000u;
        uint32_t q = mant24 >> shift;
        const uint32_t rem = mant24 & ((uint32_t{1} << shift) - 1u);
        const uint32_t half = uint32_t{1} << (shift - 1);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        if (q >= 8u) {
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | q);
    }
    uint32_t q = frac >> 20;
    const uint32_t rem = frac & 0xFFFFFu;
    constexpr uint32_t kHalf = 0x80000u;
    if (rem > kHalf || (rem == kHalf && (q & 1u) != 0u)) {
        ++q;
    }
    int e4 = exp_f + 7;
    if (q >= 8u) {
        q = 0u;
        ++e4;
    }
    if (e4 > 15 || (e4 == 15 && q >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | q);
#endif
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32_dev(uint8_t raw) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return cvt_e4m3_to_f32_dev(raw);
#else
    const uint32_t sign = (raw >> 7) & 1u;
    const uint32_t exp = (raw >> 3) & 0xFu;
    const uint32_t mant = raw & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return __uint_as_float((sign << 31) | 0x7FC00000u);
    }
    const float val = (exp == 0u)
                          ? ldexpf(static_cast<float>(mant), -9)
                          : ldexpf(1.0f + static_cast<float>(mant) * 0.125f,
                                   static_cast<int>(exp) - 7);
    return sign ? -val : val;
#endif
}

__device__ __forceinline__ float fp8_round_trip_elem_dev(float v,
                                                         float scale,
                                                         float inv_scale) noexcept {
    const float clamped = fminf(fmaxf(v * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    const float dequant = fp8_e4m3fn_to_f32_dev(f32_to_fp8_e4m3fn_dev(clamped));
    return __bfloat162float(__float2bfloat16_rn(dequant * scale));
}

__device__ __forceinline__ void accum_kq_pair(uint32_t k_pair,
                                              uint32_t b_pair,
                                              bool has_bias,
                                              uint32_t q_pair,
                                              uint32_t nk_pair,
                                              uint32_t nq_pair,
                                              float& sum_k2,
                                              float& sum_q2,
                                              float& sum_dot) noexcept {
    float k0 = bf16_lo_f32(k_pair);
    float k1 = bf16_hi_f32(k_pair);
    if (has_bias) {
        k0 += bf16_lo_f32(b_pair);
        k1 += bf16_hi_f32(b_pair);
    }
    const float q0 = bf16_lo_f32(q_pair);
    const float q1 = bf16_hi_f32(q_pair);
    const float wk0 = bf16_lo_f32(nk_pair);
    const float wk1 = bf16_hi_f32(nk_pair);
    const float wq0 = bf16_lo_f32(nq_pair);
    const float wq1 = bf16_hi_f32(nq_pair);

    sum_k2 = fmaf(k0, k0, sum_k2);
    sum_k2 = fmaf(k1, k1, sum_k2);
    sum_q2 = fmaf(q0, q0, sum_q2);
    sum_q2 = fmaf(q1, q1, sum_q2);
    sum_dot = fmaf(k0 * wk0, q0 * wq0, sum_dot);
    sum_dot = fmaf(k1 * wk1, q1 * wq1, sum_dot);
}

__device__ __forceinline__ void accum_kq_u4(uint4 k_u4,
                                            uint4 b_u4,
                                            bool has_bias,
                                            uint4 q_u4,
                                            uint4 nk_u4,
                                            uint4 nq_u4,
                                            float& sum_k2,
                                            float& sum_q2,
                                            float& sum_dot) noexcept {
    accum_kq_pair(k_u4.x, b_u4.x, has_bias, q_u4.x, nk_u4.x, nq_u4.x, sum_k2, sum_q2, sum_dot);
    accum_kq_pair(k_u4.y, b_u4.y, has_bias, q_u4.y, nk_u4.y, nq_u4.y, sum_k2, sum_q2, sum_dot);
    accum_kq_pair(k_u4.z, b_u4.z, has_bias, q_u4.z, nk_u4.z, nq_u4.z, sum_k2, sum_q2, sum_dot);
    accum_kq_pair(k_u4.w, b_u4.w, has_bias, q_u4.w, nk_u4.w, nq_u4.w, sum_k2, sum_q2, sum_dot);
}

__device__ __forceinline__ float unpack_val_u4(uint4 v_u4,
                                               uint4 b_u4,
                                               bool has_bias,
                                               float& v0, float& v1,
                                               float& v2, float& v3,
                                               float& v4, float& v5,
                                               float& v6, float& v7) noexcept {
    v0 = bf16_lo_f32(v_u4.x);
    v1 = bf16_hi_f32(v_u4.x);
    v2 = bf16_lo_f32(v_u4.y);
    v3 = bf16_hi_f32(v_u4.y);
    v4 = bf16_lo_f32(v_u4.z);
    v5 = bf16_hi_f32(v_u4.z);
    v6 = bf16_lo_f32(v_u4.w);
    v7 = bf16_hi_f32(v_u4.w);
    if (has_bias) {
        v0 += bf16_lo_f32(b_u4.x);
        v1 += bf16_hi_f32(b_u4.x);
        v2 += bf16_lo_f32(b_u4.y);
        v3 += bf16_hi_f32(b_u4.y);
        v4 += bf16_lo_f32(b_u4.z);
        v5 += bf16_hi_f32(b_u4.z);
        v6 += bf16_lo_f32(b_u4.w);
        v7 += bf16_hi_f32(b_u4.w);
    }
    float s = v0 * v0;
    s = fmaf(v1, v1, s);
    s = fmaf(v2, v2, s);
    s = fmaf(v3, v3, s);
    s = fmaf(v4, v4, s);
    s = fmaf(v5, v5, s);
    s = fmaf(v6, v6, s);
    s = fmaf(v7, v7, s);
    return s;
}

__device__ __forceinline__ uint4 fuse_stream_u4(uint4 x_u4,
                                                uint4 s_u4,
                                                float alpha,
                                                float vm0, float vm1,
                                                float vm2, float vm3,
                                                float vm4, float vm5,
                                                float vm6, float vm7) noexcept {
    uint4 out;
    out.x = pack_bf16x2_rn(
        fmaf(alpha + bf16_lo_f32(s_u4.x), vm0, bf16_lo_f32(x_u4.x)),
        fmaf(alpha + bf16_hi_f32(s_u4.x), vm1, bf16_hi_f32(x_u4.x)));
    out.y = pack_bf16x2_rn(
        fmaf(alpha + bf16_lo_f32(s_u4.y), vm2, bf16_lo_f32(x_u4.y)),
        fmaf(alpha + bf16_hi_f32(s_u4.y), vm3, bf16_hi_f32(x_u4.y)));
    out.z = pack_bf16x2_rn(
        fmaf(alpha + bf16_lo_f32(s_u4.z), vm4, bf16_lo_f32(x_u4.z)),
        fmaf(alpha + bf16_hi_f32(s_u4.z), vm5, bf16_hi_f32(x_u4.z)));
    out.w = pack_bf16x2_rn(
        fmaf(alpha + bf16_lo_f32(s_u4.w), vm6, bf16_lo_f32(x_u4.w)),
        fmaf(alpha + bf16_hi_f32(s_u4.w), vm7, bf16_hi_f32(x_u4.w)));
    return out;
}

__device__ __forceinline__ void apply_value_to_four_streams_u4(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    float inv_rms_v,
    uint4 pg_u4,
    float alpha0, float alpha1, float alpha2, float alpha3,
    const uint4* __restrict__ hc_scales_u4,
    uint4* __restrict__ hidden_tok_u4,
    size_t u4_idx) noexcept {
    constexpr size_t kHiddenU4 = Hy41Config::kHiddenSize / 8u; // 384
    const float vm0 = bf16_lo_f32(pg_u4.x) * (v0 * inv_rms_v);
    const float vm1 = bf16_hi_f32(pg_u4.x) * (v1 * inv_rms_v);
    const float vm2 = bf16_lo_f32(pg_u4.y) * (v2 * inv_rms_v);
    const float vm3 = bf16_hi_f32(pg_u4.y) * (v3 * inv_rms_v);
    const float vm4 = bf16_lo_f32(pg_u4.z) * (v4 * inv_rms_v);
    const float vm5 = bf16_hi_f32(pg_u4.z) * (v5 * inv_rms_v);
    const float vm6 = bf16_lo_f32(pg_u4.w) * (v6 * inv_rms_v);
    const float vm7 = bf16_hi_f32(pg_u4.w) * (v7 * inv_rms_v);

    const uint4 s0 = hc_scales_u4[0u * kHiddenU4 + u4_idx];
    const uint4 s1 = hc_scales_u4[1u * kHiddenU4 + u4_idx];
    const uint4 s2 = hc_scales_u4[2u * kHiddenU4 + u4_idx];
    const uint4 s3 = hc_scales_u4[3u * kHiddenU4 + u4_idx];

    uint4* x0 = hidden_tok_u4 + 0u * kHiddenU4 + u4_idx;
    uint4* x1 = hidden_tok_u4 + 1u * kHiddenU4 + u4_idx;
    uint4* x2 = hidden_tok_u4 + 2u * kHiddenU4 + u4_idx;
    uint4* x3 = hidden_tok_u4 + 3u * kHiddenU4 + u4_idx;

    *x0 = fuse_stream_u4(*x0, s0, alpha0, vm0, vm1, vm2, vm3, vm4, vm5, vm6, vm7);
    *x1 = fuse_stream_u4(*x1, s1, alpha1, vm0, vm1, vm2, vm3, vm4, vm5, vm6, vm7);
    *x2 = fuse_stream_u4(*x2, s2, alpha2, vm0, vm1, vm2, vm3, vm4, vm5, vm6, vm7);
    *x3 = fuse_stream_u4(*x3, s3, alpha3, vm0, vm1, vm2, vm3, vm4, vm5, vm6, vm7);
}

__device__ __forceinline__ float compute_gate_alpha(float sum_k2,
                                                    float sum_q2,
                                                    float sum_dot,
                                                    float rms_eps) noexcept {
    constexpr float kInvHidden = 1.0f / static_cast<float>(Hy41Config::kHiddenSize);
    const float inv_rms_k = rsqrtf(sum_k2 * kInvHidden + rms_eps);
    const float inv_rms_q = rsqrtf(sum_q2 * kInvHidden + rms_eps);
    const float s = (sum_dot * inv_rms_k * inv_rms_q) * kInvSqrtHiddenSize;
    const float sign_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = sign_s * fast_sqrt_pos_f32(fmaxf(fabsf(s), kGateAbsMin));
    return fast_sigmoid_f32(g);
}

// ============================================================================
// Kernel 1: Per-head RMSNorm (head_dim = 96) + optional FP8 E4M3FN round-trip
// ============================================================================

// One warp (32 lanes) owns one (token, head) vector: 3 scalar elements per lane, zero local arrays.
template <bool kEnableFp8RoundTrip>
__global__ void __launch_bounds__(128) hy41_engram_head_norm_kernel(
    const __nv_bfloat16* __restrict__ gathered_bf16,
    const __nv_bfloat16* __restrict__ head_norm_weights,
    const uint8_t* __restrict__ ple_mask,
    __nv_bfloat16* __restrict__ out_normed,
    size_t num_tokens,
    float rms_eps) {
    pdl_wait_primary();

    const size_t warp_idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
         static_cast<size_t>(threadIdx.x)) >> 5;
    if (warp_idx < num_tokens * Hy41Config::kEngramTotalHeads) {
        const unsigned lane = threadIdx.x & 31u;
        const size_t token_idx = warp_idx >> 4;
        const size_t head_idx = warp_idx & 15u;
        const size_t out_base = warp_idx * Hy41Config::kEngramHeadDim;
        const size_t i0 = static_cast<size_t>(lane);
        const size_t i1 = i0 + 32u;
        const size_t i2 = i0 + 64u;

        if (ple_mask != nullptr && ple_mask[token_idx] == 0u) {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
            out_normed[out_base + i0] = zero_bf16;
            out_normed[out_base + i1] = zero_bf16;
            out_normed[out_base + i2] = zero_bf16;
        } else {
            float v0 = __bfloat162float(gathered_bf16[out_base + i0]);
            float v1 = __bfloat162float(gathered_bf16[out_base + i1]);
            float v2 = __bfloat162float(gathered_bf16[out_base + i2]);

            if constexpr (kEnableFp8RoundTrip) {
                constexpr float kInvFp8E4M3Max = 1.0f / kFp8E4M3Max;
                const float local_max = fmaxf(fabsf(v0), fmaxf(fabsf(v1), fabsf(v2)));
                const float amax = warp_reduce_max_f32(local_max);
                const float scale = fmaxf(amax, kFp8MinScale) * kInvFp8E4M3Max;
                const float inv_scale = fast_rcp_f32(scale);
                v0 = fp8_round_trip_elem_dev(v0, scale, inv_scale);
                v1 = fp8_round_trip_elem_dev(v1, scale, inv_scale);
                v2 = fp8_round_trip_elem_dev(v2, scale, inv_scale);
            }

            const float sum_sq = warp_reduce_sum_f32(fmaf(v0, v0, fmaf(v1, v1, v2 * v2)));
            constexpr float kInvHeadDim = 1.0f / static_cast<float>(Hy41Config::kEngramHeadDim);
            const float inv_rms = rsqrtf(sum_sq * kInvHeadDim + rms_eps);

            const size_t w_base = head_idx * Hy41Config::kEngramHeadDim;
            const float w0 = __bfloat162float(head_norm_weights[w_base + i0]);
            const float w1 = __bfloat162float(head_norm_weights[w_base + i1]);
            const float w2 = __bfloat162float(head_norm_weights[w_base + i2]);

            out_normed[out_base + i0] = __float2bfloat16_rn(v0 * inv_rms * w0);
            out_normed[out_base + i1] = __float2bfloat16_rn(v1 * inv_rms * w1);
            out_normed[out_base + i2] = __float2bfloat16_rn(v2 * inv_rms * w2);
        }
    }

    pdl_trigger_launch();
}

// ============================================================================
// Small-batch (T <= 8) Split-D kernels (6 chunks x 512 BF16, 1 warp/CTA, 0 sync)
// ============================================================================

// Stage 1: Grid = (T, 5, 6), Block = 32 (1 warp per 512-element chunk, 2 uint4/lane).
// blockIdx.y in 0..3 accumulates key/query partial sums (k2, q2, dot) for stream c;
// blockIdx.y == 4 accumulates value partial sum (v2).
__global__ void __launch_bounds__(32) hy41_engram_splitd_stage1_kernel(
    const __nv_bfloat16* __restrict__ keys_raw,
    const __nv_bfloat16* __restrict__ key_proj_biases,
    const __nv_bfloat16* __restrict__ val_raw,
    const __nv_bfloat16* __restrict__ value_proj_bias,
    const __nv_bfloat16* __restrict__ hidden_streams,
    const __nv_bfloat16* __restrict__ norm_key_weights,
    const __nv_bfloat16* __restrict__ norm_query_weights,
    const uint8_t* __restrict__ ple_mask,
    float* __restrict__ splitd_partials,
    size_t key_row_stride,
    size_t val_row_stride) {
    pdl_wait_primary();

    const size_t token_idx = static_cast<size_t>(blockIdx.x);
    if (ple_mask == nullptr || ple_mask[token_idx] != 0u) {
        const unsigned kind = blockIdx.y;
        const unsigned chunk = blockIdx.z;
        const unsigned lane = threadIdx.x;
        constexpr size_t kChunkU4 = (Hy41Config::kHiddenSize / kEngramSplitDChunks) / 8u; // 64
        const size_t u4_a = static_cast<size_t>(chunk) * kChunkU4 + static_cast<size_t>(lane);
        const size_t u4_b = u4_a + 32u;

        float* tok_partials = splitd_partials + token_idx * kEngramSplitDTokenFloats;

        if (kind < Hy41Config::kHcMult) {
            const size_t stream_idx = static_cast<size_t>(kind);
            const size_t key_offset =
                token_idx * key_row_stride + stream_idx * Hy41Config::kHiddenSize;
            const size_t query_offset =
                (token_idx * Hy41Config::kHcMult + stream_idx) * Hy41Config::kHiddenSize;
            const size_t weight_offset = stream_idx * Hy41Config::kHiddenSize;

            const auto* key_u4 = reinterpret_cast<const uint4*>(keys_raw + key_offset);
            const auto* bias_u4 = (key_proj_biases != nullptr)
                                      ? reinterpret_cast<const uint4*>(key_proj_biases + weight_offset)
                                      : nullptr;
            const auto* query_u4 = reinterpret_cast<const uint4*>(hidden_streams + query_offset);
            const auto* nk_u4 = reinterpret_cast<const uint4*>(norm_key_weights + weight_offset);
            const auto* nq_u4 = reinterpret_cast<const uint4*>(norm_query_weights + weight_offset);
            const bool has_bias = (bias_u4 != nullptr);
            const uint4 zero_u4{0u, 0u, 0u, 0u};

            float sum_k2 = 0.0f;
            float sum_q2 = 0.0f;
            float sum_dot = 0.0f;
            accum_kq_u4(key_u4[u4_a], has_bias ? bias_u4[u4_a] : zero_u4, has_bias,
                        query_u4[u4_a], nk_u4[u4_a], nq_u4[u4_a],
                        sum_k2, sum_q2, sum_dot);
            accum_kq_u4(key_u4[u4_b], has_bias ? bias_u4[u4_b] : zero_u4, has_bias,
                        query_u4[u4_b], nk_u4[u4_b], nq_u4[u4_b],
                        sum_k2, sum_q2, sum_dot);

            sum_k2 = warp_reduce_sum_f32(sum_k2);
            sum_q2 = warp_reduce_sum_f32(sum_q2);
            sum_dot = warp_reduce_sum_f32(sum_dot);
            if (lane == 0u) {
                tok_partials[stream_idx * kEngramSplitDChunks + chunk] = sum_k2;
                tok_partials[(4u + stream_idx) * kEngramSplitDChunks + chunk] = sum_q2;
                tok_partials[(8u + stream_idx) * kEngramSplitDChunks + chunk] = sum_dot;
            }
        } else {
            const auto* val_u4 =
                reinterpret_cast<const uint4*>(val_raw + token_idx * val_row_stride);
            const auto* bias_u4 = (value_proj_bias != nullptr)
                                      ? reinterpret_cast<const uint4*>(value_proj_bias)
                                      : nullptr;
            const bool has_bias = (bias_u4 != nullptr);
            const uint4 zero_u4{0u, 0u, 0u, 0u};

            float v0, v1, v2, v3, v4, v5, v6, v7;
            float sum_v2 = unpack_val_u4(val_u4[u4_a], has_bias ? bias_u4[u4_a] : zero_u4,
                                         has_bias, v0, v1, v2, v3, v4, v5, v6, v7);
            sum_v2 += unpack_val_u4(val_u4[u4_b], has_bias ? bias_u4[u4_b] : zero_u4,
                                    has_bias, v0, v1, v2, v3, v4, v5, v6, v7);
            sum_v2 = warp_reduce_sum_f32(sum_v2);
            if (lane == 0u) {
                tok_partials[12u * kEngramSplitDChunks + chunk] = sum_v2;
            }
        }
    }

    pdl_trigger_launch();
}

// Stage 2: Grid = (T, 6), Block = 32 (1 warp per 512-element chunk, zero __syncthreads()).
// Reduces the 6 deterministic partials in warp registers to compute exact alpha[0..3] and
// inv_rms_v, then updates all 4 hidden streams in place via 128-bit vectorized loads/stores.
__global__ void __launch_bounds__(32) hy41_engram_splitd_stage2_kernel(
    const __nv_bfloat16* __restrict__ val_raw,
    const __nv_bfloat16* __restrict__ value_proj_bias,
    const __nv_bfloat16* __restrict__ unified_pre_gamma,
    const __nv_bfloat16* __restrict__ unified_per_hc_scales,
    const float* __restrict__ splitd_partials,
    const uint8_t* __restrict__ ple_mask,
    __nv_bfloat16* __restrict__ hidden_streams_inout,
    float rms_eps,
    size_t val_row_stride) {
    pdl_wait_primary();

    const size_t token_idx = static_cast<size_t>(blockIdx.x);
    if (ple_mask == nullptr || ple_mask[token_idx] != 0u) {
        const unsigned chunk = blockIdx.y;
        const unsigned lane = threadIdx.x;
        const float* tok_partials = splitd_partials + token_idx * kEngramSplitDTokenFloats;

        // Partition the 32 lanes into 4 sub-warps of 8 lanes: sub-warp c reduces stream c + v2.
        const unsigned sub = lane >> 3; // 0..3
        const unsigned j = lane & 7u;   // 0..7
        float k2 = (j < kEngramSplitDChunks)
                       ? tok_partials[sub * kEngramSplitDChunks + j]
                       : 0.0f;
        float q2 = (j < kEngramSplitDChunks)
                       ? tok_partials[(4u + sub) * kEngramSplitDChunks + j]
                       : 0.0f;
        float dt = (j < kEngramSplitDChunks)
                       ? tok_partials[(8u + sub) * kEngramSplitDChunks + j]
                       : 0.0f;
        float v2 = (j < kEngramSplitDChunks)
                       ? tok_partials[12u * kEngramSplitDChunks + j]
                       : 0.0f;

        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, off, 8);
            q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, off, 8);
            dt += __shfl_xor_sync(0xFFFFFFFFu, dt, off, 8);
            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off, 8);
        }

        const float alpha_my = compute_gate_alpha(k2, q2, dt, rms_eps);
        const float alpha0 = __shfl_sync(0xFFFFFFFFu, alpha_my, 0);
        const float alpha1 = __shfl_sync(0xFFFFFFFFu, alpha_my, 8);
        const float alpha2 = __shfl_sync(0xFFFFFFFFu, alpha_my, 16);
        const float alpha3 = __shfl_sync(0xFFFFFFFFu, alpha_my, 24);
        constexpr float kInvHidden = 1.0f / static_cast<float>(Hy41Config::kHiddenSize);
        const float inv_rms_v = rsqrtf(v2 * kInvHidden + rms_eps);

        constexpr size_t kChunkU4 = (Hy41Config::kHiddenSize / kEngramSplitDChunks) / 8u; // 64
        const size_t u4_a = static_cast<size_t>(chunk) * kChunkU4 + static_cast<size_t>(lane);
        const size_t u4_b = u4_a + 32u;

        const auto* val_u4 =
            reinterpret_cast<const uint4*>(val_raw + token_idx * val_row_stride);
        const auto* bias_u4 = (value_proj_bias != nullptr)
                                  ? reinterpret_cast<const uint4*>(value_proj_bias)
                                  : nullptr;
        const auto* pg_u4 = reinterpret_cast<const uint4*>(unified_pre_gamma);
        const auto* hc_scales_u4 = reinterpret_cast<const uint4*>(unified_per_hc_scales);
        auto* hidden_tok_u4 =
            reinterpret_cast<uint4*>(hidden_streams_inout + token_idx * Hy41Config::kHcFlatDim);
        const bool has_bias = (bias_u4 != nullptr);
        const uint4 zero_u4{0u, 0u, 0u, 0u};

        float v0, v1, v2s, v3, v4, v5, v6, v7;
        (void)unpack_val_u4(val_u4[u4_a], has_bias ? bias_u4[u4_a] : zero_u4, has_bias,
                            v0, v1, v2s, v3, v4, v5, v6, v7);
        apply_value_to_four_streams_u4(v0, v1, v2s, v3, v4, v5, v6, v7,
                                       inv_rms_v, pg_u4[u4_a],
                                       alpha0, alpha1, alpha2, alpha3,
                                       hc_scales_u4, hidden_tok_u4, u4_a);

        (void)unpack_val_u4(val_u4[u4_b], has_bias ? bias_u4[u4_b] : zero_u4, has_bias,
                            v0, v1, v2s, v3, v4, v5, v6, v7);
        apply_value_to_four_streams_u4(v0, v1, v2s, v3, v4, v5, v6, v7,
                                       inv_rms_v, pg_u4[u4_b],
                                       alpha0, alpha1, alpha2, alpha3,
                                       hc_scales_u4, hidden_tok_u4, u4_b);
    }

    pdl_trigger_launch();
}

// ============================================================================
// Large-batch (T > 8) vectorized 192-thread kernels (16 BF16 = 2 uint4/thread)
// ============================================================================

// Gate kernel: Grid = (T, 4), Block = 192 (6 warps). Single vectorized pass over 3072 BF16.
__global__ void __launch_bounds__(192) hy41_engram_gate_vec_kernel(
    const __nv_bfloat16* __restrict__ keys_raw,
    const __nv_bfloat16* __restrict__ key_proj_biases,
    const __nv_bfloat16* __restrict__ hidden_streams,
    const __nv_bfloat16* __restrict__ norm_key_weights,
    const __nv_bfloat16* __restrict__ norm_query_weights,
    const uint8_t* __restrict__ ple_mask,
    float* __restrict__ out_gates_alpha,
    float rms_eps,
    size_t key_row_stride) {
    pdl_wait_primary();

    const size_t token_idx = static_cast<size_t>(blockIdx.x);
    const size_t stream_idx = static_cast<size_t>(blockIdx.y);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp_id = tid >> 5;

    if (ple_mask != nullptr && ple_mask[token_idx] == 0u) {
        if (tid == 0u) {
            out_gates_alpha[token_idx * Hy41Config::kHcMult + stream_idx] = 0.0f;
        }
    } else {
        const size_t key_offset =
            token_idx * key_row_stride + stream_idx * Hy41Config::kHiddenSize;
        const size_t query_offset =
            (token_idx * Hy41Config::kHcMult + stream_idx) * Hy41Config::kHiddenSize;
        const size_t weight_offset = stream_idx * Hy41Config::kHiddenSize;

        const auto* key_u4 = reinterpret_cast<const uint4*>(keys_raw + key_offset);
        const auto* bias_u4 = (key_proj_biases != nullptr)
                                  ? reinterpret_cast<const uint4*>(key_proj_biases + weight_offset)
                                  : nullptr;
        const auto* query_u4 = reinterpret_cast<const uint4*>(hidden_streams + query_offset);
        const auto* nk_u4 = reinterpret_cast<const uint4*>(norm_key_weights + weight_offset);
        const auto* nq_u4 = reinterpret_cast<const uint4*>(norm_query_weights + weight_offset);
        const bool has_bias = (bias_u4 != nullptr);
        const uint4 zero_u4{0u, 0u, 0u, 0u};

        const size_t u4_a = static_cast<size_t>(tid);
        const size_t u4_b = u4_a + 192u;

        float sum_k2 = 0.0f;
        float sum_q2 = 0.0f;
        float sum_dot = 0.0f;
        accum_kq_u4(key_u4[u4_a], has_bias ? bias_u4[u4_a] : zero_u4, has_bias,
                    query_u4[u4_a], nk_u4[u4_a], nq_u4[u4_a],
                    sum_k2, sum_q2, sum_dot);
        accum_kq_u4(key_u4[u4_b], has_bias ? bias_u4[u4_b] : zero_u4, has_bias,
                    query_u4[u4_b], nk_u4[u4_b], nq_u4[u4_b],
                    sum_k2, sum_q2, sum_dot);

        sum_k2 = warp_reduce_sum_f32(sum_k2);
        sum_q2 = warp_reduce_sum_f32(sum_q2);
        sum_dot = warp_reduce_sum_f32(sum_dot);

        __shared__ float smem_k2[6];
        __shared__ float smem_q2[6];
        __shared__ float smem_dot[6];
        if (lane == 0u) {
            smem_k2[warp_id] = sum_k2;
            smem_q2[warp_id] = sum_q2;
            smem_dot[warp_id] = sum_dot;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float k2 = (lane < 6u) ? smem_k2[lane] : 0.0f;
            float q2 = (lane < 6u) ? smem_q2[lane] : 0.0f;
            float dt = (lane < 6u) ? smem_dot[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, off, 8);
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, off, 8);
                dt += __shfl_xor_sync(0xFFFFFFFFu, dt, off, 8);
            }
            if (lane == 0u) {
                out_gates_alpha[token_idx * Hy41Config::kHcMult + stream_idx] =
                    compute_gate_alpha(k2, q2, dt, rms_eps);
            }
        }
    }

    pdl_trigger_launch();
}

// Value fuse kernel: Grid = (T), Block = 192 (6 warps).
// Holds all 16 scalar value elements per thread in registers so val_raw + bias are read only once.
__global__ void __launch_bounds__(192) hy41_engram_value_fuse_vec_kernel(
    const __nv_bfloat16* __restrict__ val_raw,
    const __nv_bfloat16* __restrict__ value_proj_bias,
    const __nv_bfloat16* __restrict__ unified_pre_gamma,
    const __nv_bfloat16* __restrict__ unified_per_hc_scales,
    const float* __restrict__ gates_alpha,
    const uint8_t* __restrict__ ple_mask,
    __nv_bfloat16* __restrict__ hidden_streams_inout,
    float rms_eps,
    size_t val_row_stride) {
    pdl_wait_primary();

    const size_t token_idx = static_cast<size_t>(blockIdx.x);
    if (ple_mask == nullptr || ple_mask[token_idx] != 0u) {
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const unsigned warp_id = tid >> 5;
        const size_t u4_a = static_cast<size_t>(tid);
        const size_t u4_b = u4_a + 192u;

        const auto* val_u4 =
            reinterpret_cast<const uint4*>(val_raw + token_idx * val_row_stride);
        const auto* bias_u4 = (value_proj_bias != nullptr)
                                  ? reinterpret_cast<const uint4*>(value_proj_bias)
                                  : nullptr;
        const bool has_bias = (bias_u4 != nullptr);
        const uint4 zero_u4{0u, 0u, 0u, 0u};

        // Single pass over val_raw + bias: keep all 16 values in explicit scalar registers.
        float va0, va1, va2, va3, va4, va5, va6, va7;
        float vb0, vb1, vb2, vb3, vb4, vb5, vb6, vb7;
        float sum_v2 = unpack_val_u4(val_u4[u4_a], has_bias ? bias_u4[u4_a] : zero_u4, has_bias,
                                     va0, va1, va2, va3, va4, va5, va6, va7);
        sum_v2 += unpack_val_u4(val_u4[u4_b], has_bias ? bias_u4[u4_b] : zero_u4, has_bias,
                                vb0, vb1, vb2, vb3, vb4, vb5, vb6, vb7);
        sum_v2 = warp_reduce_sum_f32(sum_v2);

        __shared__ float smem_v2[6];
        if (lane == 0u) {
            smem_v2[warp_id] = sum_v2;
        }
        __syncthreads();

        const unsigned j = lane & 7u;
        float total_v2 = (j < 6u) ? smem_v2[j] : 0.0f;
        total_v2 += __shfl_xor_sync(0xFFFFFFFFu, total_v2, 4, 8);
        total_v2 += __shfl_xor_sync(0xFFFFFFFFu, total_v2, 2, 8);
        total_v2 += __shfl_xor_sync(0xFFFFFFFFu, total_v2, 1, 8);
        constexpr float kInvHidden = 1.0f / static_cast<float>(Hy41Config::kHiddenSize);
        const float inv_rms_v = rsqrtf(total_v2 * kInvHidden + rms_eps);

        const float* alpha_row = gates_alpha + token_idx * Hy41Config::kHcMult;
        const float alpha0 = alpha_row[0];
        const float alpha1 = alpha_row[1];
        const float alpha2 = alpha_row[2];
        const float alpha3 = alpha_row[3];

        const auto* pg_u4 = reinterpret_cast<const uint4*>(unified_pre_gamma);
        const auto* hc_scales_u4 = reinterpret_cast<const uint4*>(unified_per_hc_scales);
        auto* hidden_tok_u4 =
            reinterpret_cast<uint4*>(hidden_streams_inout + token_idx * Hy41Config::kHcFlatDim);

        apply_value_to_four_streams_u4(va0, va1, va2, va3, va4, va5, va6, va7,
                                       inv_rms_v, pg_u4[u4_a],
                                       alpha0, alpha1, alpha2, alpha3,
                                       hc_scales_u4, hidden_tok_u4, u4_a);
        apply_value_to_four_streams_u4(vb0, vb1, vb2, vb3, vb4, vb5, vb6, vb7,
                                       inv_rms_v, pg_u4[u4_b],
                                       alpha0, alpha1, alpha2, alpha3,
                                       hc_scales_u4, hidden_tok_u4, u4_b);
    }

    pdl_trigger_launch();
}

#endif // defined(__CUDACC__)

} // namespace

// ============================================================================
// Pure-CPU N-gram hashing and mask
// ============================================================================

void compute_engram_hash_rows_into(size_t slot,
                                   std::span<const int32_t> token_ids,
                                   std::span<const int32_t> doc_offsets,
                                   std::span<const int32_t> lookup_table,
                                   std::span<uint64_t> out_rows,
                                   std::span<uint8_t> out_mask,
                                   int32_t prev_token_1,
                                   int32_t prev_token_2) {
    if (slot >= Hy41Config::kNumEngramLayers) {
        throw std::invalid_argument(
            "compute_engram_hash_rows: slot must be in [0, 3]");
    }
    const size_t num_tokens = token_ids.size();
    if (!doc_offsets.empty() && doc_offsets.size() != num_tokens) {
        throw std::invalid_argument(
            "compute_engram_hash_rows: doc_offsets size must match token_ids size");
    }
    if (out_rows.size() < num_tokens * Hy41Config::kEngramTotalHeads) {
        throw std::invalid_argument(
            "compute_engram_hash_rows: out_rows buffer too small");
    }
    if (out_mask.size() < num_tokens) {
        throw std::invalid_argument(
            "compute_engram_hash_rows: out_mask buffer too small");
    }
    if (num_tokens == 0) {
        return;
    }
    if (lookup_table.size() <= static_cast<size_t>(Hy41Config::kEngramPadId)) {
        throw std::invalid_argument(
            "compute_engram_hash_rows: lookup_table size must exceed kEngramPadId");
    }

    const auto& multipliers = Hy41Config::kEngramMultipliers[slot];
    const auto& primes = Hy41Config::kEngramHeadPrimes[slot];
    const auto head_offsets = compute_engram_head_offsets(slot);
    const size_t table_size = lookup_table.size();
    const int32_t pad_compressed =
        lookup_table[static_cast<size_t>(Hy41Config::kEngramPadId)];
    const bool has_doc_offsets = !doc_offsets.empty();

    auto compress = [&](int32_t tok) noexcept -> int64_t {
        if (tok >= 0 && static_cast<size_t>(tok) < table_size) {
            return static_cast<int64_t>(lookup_table[static_cast<size_t>(tok)]);
        }
        return static_cast<int64_t>(pad_compressed);
    };

    for (size_t t = 0; t < num_tokens; ++t) {
        const int32_t tok0 = token_ids[t];
        const int64_t doc_pos =
            has_doc_offsets ? static_cast<int64_t>(doc_offsets[t]) : static_cast<int64_t>(t);

        int32_t tok1 = Hy41Config::kEngramPadId;
        if (doc_pos >= 1) {
            tok1 = (t >= 1) ? token_ids[t - 1] : prev_token_1;
        }

        int32_t tok2 = Hy41Config::kEngramPadId;
        if (doc_pos >= 2) {
            if (t >= 2) {
                tok2 = token_ids[t - 2];
            } else if (t == 1) {
                tok2 = prev_token_1;
            } else {
                tok2 = prev_token_2;
            }
        }

        const uint64_t m0 =
            static_cast<uint64_t>(compress(tok0)) * static_cast<uint64_t>(multipliers[0]);
        const uint64_t m1 =
            static_cast<uint64_t>(compress(tok1)) * static_cast<uint64_t>(multipliers[1]);
        const uint64_t m2 =
            static_cast<uint64_t>(compress(tok2)) * static_cast<uint64_t>(multipliers[2]);

        const int64_t mix2 = static_cast<int64_t>(m0 ^ m1);
        const int64_t mix3 = static_cast<int64_t>(m0 ^ m1 ^ m2);

        uint64_t* dst = out_rows.data() + t * Hy41Config::kEngramTotalHeads;
        for (size_t h = 0; h < Hy41Config::kEngramHeadsPerOrder; ++h) {
            dst[h] = head_offsets[h] + euclidean_mod_pos(mix2, primes[h]);
        }
        for (size_t h = Hy41Config::kEngramHeadsPerOrder; h < Hy41Config::kEngramTotalHeads; ++h) {
            dst[h] = head_offsets[h] + euclidean_mod_pos(mix3, primes[h]);
        }

        out_mask[t] = (tok0 != Hy41Config::kImagePadTokenId &&
                       tok0 != Hy41Config::kVideoPadTokenId &&
                       tok0 != Hy41Config::kEngramPadId)
                          ? uint8_t{1}
                          : uint8_t{0};
    }
}

Hy41EngramHashOutput compute_engram_hash_rows(size_t slot,
                                              std::span<const int32_t> token_ids,
                                              std::span<const int32_t> doc_offsets,
                                              std::span<const int32_t> lookup_table,
                                              int32_t prev_token_1,
                                              int32_t prev_token_2) {
    Hy41EngramHashOutput out{};
    const size_t num_tokens = token_ids.size();
    out.num_tokens = num_tokens;
    out.rows.resize(num_tokens * Hy41Config::kEngramTotalHeads);
    out.ple_mask.resize(num_tokens);
    compute_engram_hash_rows_into(slot,
                                  token_ids,
                                  doc_offsets,
                                  lookup_table,
                                  out.rows,
                                  out.ple_mask,
                                  prev_token_1,
                                  prev_token_2);
    return out;
}

// ============================================================================
// Native 16-bit BF16 mmap prefetch, persistent-pool CPU gather, and H2D staging
// ============================================================================

size_t default_engram_gather_threads() noexcept {
    static const size_t cached = []() noexcept -> size_t {
        if (const char* env = std::getenv("Q4_HY41_ENGRAM_THREADS");
            env != nullptr && env[0] != '\0') {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(env, &end, 10);
            if (end != env && *end == '\0' && parsed >= 1ul) {
                return std::min<size_t>(static_cast<size_t>(parsed), kMaxPoolWorkers);
            }
        }
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t half = (hw > 0u) ? static_cast<size_t>(hw / 2u) : size_t{8};
        return std::min<size_t>(16u, std::max<size_t>(4u, half));
    }();
    return cached;
}

void prefetch_engram_rows(const Hy41EngramHostTable& table,
                          std::span<const uint64_t> rows) noexcept {
    prefetch_engram_rows_dedup(table, rows, {});
}

void gather_engram_bf16_cpu(const Hy41EngramHostTable& table,
                            std::span<const uint64_t> rows,
                            std::span<const uint8_t> ple_mask,
                            uint16_t* dst_bf16,
                            size_t num_threads) {
    if ((rows.size() % Hy41Config::kEngramTotalHeads) != 0) {
        throw std::invalid_argument(
            "gather_engram_bf16_cpu: rows size must be a multiple of 16");
    }
    const size_t num_tokens = rows.size() / Hy41Config::kEngramTotalHeads;
    if (num_tokens == 0) {
        return;
    }
    if (!table.valid()) {
        throw std::invalid_argument(
            "gather_engram_bf16_cpu: host Engram table is not valid");
    }
    if (dst_bf16 == nullptr) {
        throw std::invalid_argument(
            "gather_engram_bf16_cpu: dst_bf16 must not be null");
    }
    if (!ple_mask.empty() && ple_mask.size() != num_tokens) {
        throw std::invalid_argument(
            "gather_engram_bf16_cpu: ple_mask size must match num_tokens");
    }

    const uint8_t* mask_ptr = ple_mask.empty() ? nullptr : ple_mask.data();
    const uint64_t* rows_ptr = rows.data();
    const size_t max_threads = std::min(num_threads, kMaxPoolWorkers);

    // Keep M == 1 on the fast single-thread inline path so warm single-token lookups incur
    // zero thread wakeup overhead.
    if (max_threads <= 1u || num_tokens < 2u) {
        const bool ok = gather_engram_range_sorted_cpu(
            table, rows_ptr, mask_ptr, dst_bf16, 0u, num_tokens);
        if (!ok) {
            throw std::out_of_range(
                "gather_engram_bf16_cpu: row index exceeds table.num_rows");
        }
        return;
    }

    // When num_tokens < max_threads (e.g. M=8 with 16 threads), split by disjoint 8-head
    // half-tokens (1,536 bytes = 24 exact cache lines) so NVMe runs at up to QD = min(T*2, max_threads).
    const bool split_half = (num_tokens < max_threads);
    const size_t total_units = split_half ? (num_tokens * 2u) : num_tokens;
    const size_t workers = std::min(max_threads, total_units);

    auto& pool = shared_engram_gather_pool();
    pool.ensure_workers(workers - 1u);

    std::mutex done_mtx;
    std::condition_variable done_cv;
    std::atomic<size_t> remaining{workers - 1u};
    bool done_flag = false;
    std::atomic<bool> fully_done{false};
    std::atomic<bool> out_of_range{false};

    // Wait for all dispatched tasks to finish touching stack state before returning or unwinding.
    struct WaitGuard {
        std::mutex& mtx;
        std::condition_variable& cv;
        bool& flag;
        std::atomic<bool>& done_pub;
        ~WaitGuard() noexcept {
            if (!done_pub.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return flag; });
                lk.unlock();
                while (!done_pub.load(std::memory_order_acquire)) {
                    cpu_relax();
                }
            }
        }
    } guard{done_mtx, done_cv, done_flag, fully_done};

    std::vector<std::pair<std::function<void()>, bool>> tasks;
    tasks.reserve(workers - 1u);
    for (size_t w = 1u; w < workers; ++w) {
        const size_t u_begin = (w * total_units) / workers;
        const size_t u_end = ((w + 1u) * total_units) / workers;
        tasks.emplace_back(
            [&, split_half, u_begin, u_end]() noexcept {
                const bool ok =
                    split_half
                        ? gather_engram_half_range_cpu(
                              table, rows_ptr, mask_ptr, dst_bf16, u_begin, u_end)
                        : gather_engram_range_sorted_cpu(
                              table, rows_ptr, mask_ptr, dst_bf16, u_begin, u_end);
                if (!ok) {
                    out_of_range.store(true, std::memory_order_relaxed);
                }
                if (remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    {
                        std::lock_guard<std::mutex> lk(done_mtx);
                        done_flag = true;
                    }
                    done_cv.notify_one();
                    fully_done.store(true, std::memory_order_release);
                }
            },
            /*high_priority=*/true);
    }

    try {
        pool.enqueue_batch(tasks);
    } catch (...) {
        done_flag = true;
        fully_done.store(true, std::memory_order_release);
        throw;
    }

    const size_t u0_end = total_units / workers;
    const bool ok0 =
        split_half
            ? gather_engram_half_range_cpu(table, rows_ptr, mask_ptr, dst_bf16, 0u, u0_end)
            : gather_engram_range_sorted_cpu(table, rows_ptr, mask_ptr, dst_bf16, 0u, u0_end);
    if (!ok0) {
        out_of_range.store(true, std::memory_order_relaxed);
    }

    if (!fully_done.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(done_mtx);
        done_cv.wait(lk, [&]() { return done_flag; });
        lk.unlock();
        while (!fully_done.load(std::memory_order_acquire)) {
            cpu_relax();
        }
    }

    if (out_of_range.load(std::memory_order_relaxed)) {
        throw std::out_of_range(
            "gather_engram_bf16_cpu: row index exceeds table.num_rows");
    }
}

void Hy41EngramStaging::ensure_capacity(size_t max_tokens) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (!ready_event_) {
        ready_event_ = CudaEvent::create(cudaEventDisableTiming);
    }
#endif
    if (max_tokens == 0 || max_tokens <= capacity_tokens_) {
        return;
    }
    const size_t embed_elems = checked_embed_elements(max_tokens);
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    CudaPinnedBuffer<uint16_t> new_host_bf16(embed_elems);
    CudaPinnedBuffer<uint8_t> new_host_mask(max_tokens);
    CudaDeviceBuffer<__nv_bfloat16> new_dev_bf16(embed_elems);
    CudaDeviceBuffer<uint8_t> new_dev_mask(max_tokens);

    host_bf16_ = std::move(new_host_bf16);
    host_mask_ = std::move(new_host_mask);
    dev_bf16_ = std::move(new_dev_bf16);
    dev_mask_ = std::move(new_dev_mask);
#else
    std::vector<uint16_t> new_host_bf16(embed_elems);
    std::vector<uint8_t> new_host_mask(max_tokens);
    host_bf16_ = std::move(new_host_bf16);
    host_mask_ = std::move(new_host_mask);
#endif
    capacity_tokens_ = max_tokens;
}

void Hy41EngramStaging::reset() noexcept {
    capacity_tokens_ = 0;
    last_num_tokens_ = 0;
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    host_bf16_.reset();
    host_mask_.reset();
    dev_bf16_.reset();
    dev_mask_.reset();
    ready_event_.reset();
#else
    host_bf16_.clear();
    host_mask_.clear();
#endif
}

void Hy41EngramStaging::prefetch_and_gather_host(const Hy41EngramHostTable& table,
                                                 std::span<const uint64_t> rows,
                                                 std::span<const uint8_t> ple_mask,
                                                 size_t num_threads) {
    if ((rows.size() % Hy41Config::kEngramTotalHeads) != 0) {
        throw std::invalid_argument(
            "Hy41EngramStaging::prefetch_and_gather_host: rows size must be a multiple of 16");
    }
    const size_t num_tokens = rows.size() / Hy41Config::kEngramTotalHeads;
    if (!ple_mask.empty() && ple_mask.size() != num_tokens) {
        throw std::invalid_argument(
            "Hy41EngramStaging::prefetch_and_gather_host: ple_mask size mismatch");
    }
    last_num_tokens_ = num_tokens;
    if (num_tokens == 0) {
        return;
    }
    ensure_capacity(num_tokens);
    if (engram_pipeline_should_madvise(num_tokens)) {
        prefetch_engram_rows_dedup(table, rows, ple_mask);
    }
    gather_engram_bf16_cpu(table, rows, ple_mask, host_bf16_.data(), num_threads);
    if (!ple_mask.empty()) {
        std::memcpy(host_mask_.data(), ple_mask.data(), num_tokens * sizeof(uint8_t));
    } else {
        std::memset(host_mask_.data(), 1, num_tokens * sizeof(uint8_t));
    }
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void Hy41EngramStaging::prefetch_and_gather_async(const Hy41EngramHostTable& table,
                                                  std::span<const uint64_t> rows,
                                                  std::span<const uint8_t> ple_mask,
                                                  cudaStream_t transfer_stream,
                                                  size_t num_threads) {
    if ((rows.size() % Hy41Config::kEngramTotalHeads) != 0) {
        throw std::invalid_argument(
            "Hy41EngramStaging::prefetch_and_gather_async: rows size must be a multiple of 16");
    }
    const size_t num_tokens = rows.size() / Hy41Config::kEngramTotalHeads;
    if (!ple_mask.empty() && ple_mask.size() != num_tokens) {
        throw std::invalid_argument(
            "Hy41EngramStaging::prefetch_and_gather_async: ple_mask size mismatch");
    }
    last_num_tokens_ = num_tokens;
    if (num_tokens == 0) {
        if (ready_event_) {
            Q4_CHECK(cudaEventRecord(ready_event_.get(), transfer_stream));
        }
        return;
    }

    ensure_capacity(num_tokens);
    if (engram_pipeline_should_madvise(num_tokens)) {
        prefetch_engram_rows_dedup(table, rows, ple_mask);
    }
    gather_engram_bf16_cpu(table, rows, ple_mask, host_bf16_.data(), num_threads);
    if (!ple_mask.empty()) {
        std::memcpy(host_mask_.data(), ple_mask.data(), num_tokens * sizeof(uint8_t));
    } else {
        std::memset(host_mask_.data(), 1, num_tokens * sizeof(uint8_t));
    }

    const size_t embed_bytes =
        num_tokens * Hy41Config::kEngramEmbedDim * sizeof(uint16_t);
    const size_t mask_bytes = num_tokens * sizeof(uint8_t);
    Q4_CHECK(cudaMemcpyAsync(dev_bf16_.data(),
                             host_bf16_.data(),
                             embed_bytes,
                             cudaMemcpyHostToDevice,
                             transfer_stream));
    Q4_CHECK(cudaMemcpyAsync(dev_mask_.data(),
                             host_mask_.data(),
                             mask_bytes,
                             cudaMemcpyHostToDevice,
                             transfer_stream));
    Q4_CHECK(cudaEventRecord(ready_event_.get(), transfer_stream));
}

void Hy41EngramStaging::prefetch_and_gather_async(const Hy41EngramHostTable& table,
                                                  const Hy41EngramHashOutput& hash_output,
                                                  cudaStream_t transfer_stream,
                                                  size_t num_threads) {
    prefetch_and_gather_async(
        table, hash_output.rows, hash_output.ple_mask, transfer_stream, num_threads);
}

void Hy41EngramStaging::wait_on_stream(cudaStream_t compute_stream) const {
    if (ready_event_) {
        Q4_CHECK(cudaStreamWaitEvent(compute_stream, ready_event_.get(), 0));
    }
}

void Hy41EngramStaging::synchronize_ready() const {
    if (ready_event_) {
        Q4_CHECK(cudaEventSynchronize(ready_event_.get()));
    }
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// ============================================================================
// Asynchronous 2-bank double-buffered, 4-slot Hy41EngramPipeline
// ============================================================================

struct Hy41EngramPipeline::Impl {
    static constexpr size_t kNumBanks = 2;
    static constexpr size_t kNumSlots = Hy41Config::kNumEngramLayers;

    struct SlotState {
        std::vector<uint64_t> rows{};
        std::vector<uint16_t> host_bf16_vec{};
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        CudaPinnedBuffer<uint16_t> host_bf16_pinned{};
        CudaDeviceBuffer<__nv_bfloat16> dev_bf16{};
        CudaDeviceBuffer<uint8_t> dev_mask{};
        CudaEvent h2d_event{};
        bool h2d_recorded = false;
#endif
        std::mutex mtx{};
        std::condition_variable cv{};
        std::atomic<size_t> remaining_tasks{0};
        std::atomic<bool> completed{true};
        std::atomic<bool> has_error{false};
        bool done = true;
        std::exception_ptr error{};

        [[nodiscard]] uint16_t* host_bf16_ptr(bool use_cuda) noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            if (use_cuda) {
                return host_bf16_pinned.data();
            }
#else
            (void)use_cuda;
#endif
            return host_bf16_vec.empty() ? nullptr : host_bf16_vec.data();
        }

        [[nodiscard]] const uint16_t* host_bf16_ptr(bool use_cuda) const noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            if (use_cuda) {
                return host_bf16_pinned.data();
            }
#else
            (void)use_cuda;
#endif
            return host_bf16_vec.empty() ? nullptr : host_bf16_vec.data();
        }
    };

    struct Bank {
        size_t capacity_tokens = 0;
        size_t num_tokens = 0;
        bool all_active = false;
        std::atomic<bool> streaming_cancel{false};
        std::array<Hy41EngramHostTable, kNumSlots> tables{};
        std::vector<int64_t> comp_t0{};
        std::vector<int64_t> comp_t1{};
        std::vector<int64_t> comp_t2{};
        std::vector<uint8_t> host_mask_vec{};
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        CudaPinnedBuffer<uint8_t> host_mask_pinned{};
#endif
        // Per-sequence rolling state for incremental DFly2.1 streaming submissions.
        std::vector<int32_t> stream_anchor_toks{};
        std::vector<int32_t> stream_start_pos{};
        std::vector<int32_t> stream_last1{};
        std::vector<int32_t> stream_last2{};
        bool stream_has_start_pos = false;
        std::array<SlotState, kNumSlots> slots{};

        [[nodiscard]] uint8_t* host_mask_ptr(bool use_cuda) noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            if (use_cuda) {
                return host_mask_pinned.data();
            }
#else
            (void)use_cuda;
#endif
            return host_mask_vec.empty() ? nullptr : host_mask_vec.data();
        }

        [[nodiscard]] const uint8_t* host_mask_ptr(bool use_cuda) const noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            if (use_cuda) {
                return host_mask_pinned.data();
            }
#else
            (void)use_cuda;
#endif
            return host_mask_vec.empty() ? nullptr : host_mask_vec.data();
        }
    };

    static size_t resolve_pool_threads(size_t requested) noexcept {
        const size_t effective =
            (requested == 0u) ? default_engram_gather_threads() : requested;
        return std::max<size_t>(1u, std::min(effective, kMaxPoolWorkers));
    }

    explicit Impl(size_t num_threads)
        : num_threads_(resolve_pool_threads(num_threads)),
          use_cuda_buffers_(detect_cuda_available()),
          pool_(num_threads_) {}

    ~Impl() noexcept {
        // Abort any active streaming poller before stopping workers so teardown never blocks.
        cancel_streaming();
        pool_.shutdown();
        drain_cuda_events_noexcept();
    }

    static bool detect_cuda_available() noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        return !is_cuda_visible_devices_empty();
#else
        return false;
#endif
    }

    static void complete_slot_tasks(SlotState& slot,
                                    size_t count,
                                    std::exception_ptr err = nullptr) noexcept {
        if (err) {
            std::lock_guard<std::mutex> lk(slot.mtx);
            if (!slot.error) {
                slot.error = std::move(err);
            }
            slot.has_error.store(true, std::memory_order_release);
        }
        if (count == 0u) {
            return;
        }
        if (slot.remaining_tasks.fetch_sub(count, std::memory_order_acq_rel) == count) {
            {
                std::lock_guard<std::mutex> lk(slot.mtx);
                slot.done = true;
            }
            slot.cv.notify_all();
            // Publish full completion AFTER unlocking mtx and notifying cv so callers
            // observing completed==true cannot race with mtx/cv/done on bank reuse or reset.
            slot.completed.store(true, std::memory_order_release);
        }
    }

    static void wait_slot_tasks_noexcept(SlotState& slot) noexcept {
        // Fast path 1: already complete (zero mutex lock, zero futex syscall).
        if (slot.completed.load(std::memory_order_acquire)) {
            return;
        }
        // Fast path 2: short ~15 us atomic spin so warm gathers avoid futex wakeup latency.
        const auto spin_deadline =
            std::chrono::steady_clock::now() + std::chrono::microseconds(15);
        while (!slot.completed.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= spin_deadline) {
                break;
            }
            for (int i = 0; i < 32; ++i) {
                cpu_relax();
            }
        }
        if (slot.completed.load(std::memory_order_acquire)) {
            return;
        }
        {
            std::unique_lock<std::mutex> lk(slot.mtx);
            slot.cv.wait(lk, [&]() { return slot.done; });
        }
        // Ensure the last worker has finished notify_all() and no longer touches slot.
        while (!slot.completed.load(std::memory_order_acquire)) {
            cpu_relax();
        }
    }

    void cancel_streaming() noexcept {
        for (auto& bank : banks_) {
            bank.streaming_cancel.store(true, std::memory_order_release);
        }
    }

    void wait_aux_tasks_noexcept() noexcept {
        std::unique_lock<std::mutex> lk(aux_mtx_);
        aux_cv_.wait(lk, [this]() {
            return aux_tasks_.load(std::memory_order_acquire) == 0u;
        });
    }

    void drain_cuda_events_noexcept() noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        if (!use_cuda_buffers_) {
            return;
        }
        for (auto& bank : banks_) {
            for (auto& s : bank.slots) {
                if (s.h2d_recorded && s.h2d_event) {
                    const cudaError_t q = cudaEventQuery(s.h2d_event.get());
                    if (q == cudaErrorNotReady) {
                        (void)cudaEventSynchronize(s.h2d_event.get());
                    }
                    s.h2d_recorded = false;
                }
            }
        }
#endif
    }

    void wait_bank_idle(Bank& bank, bool sync_cuda_events) {
        for (size_t s = 0; s < kNumSlots; ++s) {
            auto& slot = bank.slots[s];
            wait_slot_tasks_noexcept(slot);
            slot.error = nullptr;
            slot.has_error.store(false, std::memory_order_relaxed);
        }
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        if (sync_cuda_events && use_cuda_buffers_) {
            for (size_t s = 0; s < kNumSlots; ++s) {
                auto& slot = bank.slots[s];
                if (slot.h2d_recorded && slot.h2d_event) {
                    // Non-blocking fast path: skip cudaEventSynchronize when the prior step's
                    // H2D copy on this bank has already completed.
                    const cudaError_t q = cudaEventQuery(slot.h2d_event.get());
                    if (q == cudaSuccess) {
                        slot.h2d_recorded = false;
                    } else if (q == cudaErrorNotReady) {
                        Q4_CHECK(cudaEventSynchronize(slot.h2d_event.get()));
                        slot.h2d_recorded = false;
                    } else {
                        slot.h2d_recorded = false;
                        Q4_CHECK(q);
                    }
                }
            }
        }
#else
        (void)sync_cuda_events;
#endif
    }

    void wait_bank_idle_noexcept(Bank& bank) noexcept {
        for (size_t s = 0; s < kNumSlots; ++s) {
            auto& slot = bank.slots[s];
            wait_slot_tasks_noexcept(slot);
            slot.error = nullptr;
            slot.has_error.store(false, std::memory_order_relaxed);
        }
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        if (use_cuda_buffers_) {
            for (size_t s = 0; s < kNumSlots; ++s) {
                auto& slot = bank.slots[s];
                if (slot.h2d_recorded && slot.h2d_event) {
                    const cudaError_t q = cudaEventQuery(slot.h2d_event.get());
                    if (q == cudaErrorNotReady) {
                        (void)cudaEventSynchronize(slot.h2d_event.get());
                    }
                    slot.h2d_recorded = false;
                }
            }
        }
#endif
    }

    void ensure_bank_capacity(Bank& bank, size_t max_tokens) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        if (use_cuda_buffers_) {
            for (auto& slot : bank.slots) {
                if (!slot.h2d_event) {
                    slot.h2d_event = CudaEvent::create(cudaEventDisableTiming);
                }
            }
        }
#endif
        if (max_tokens == 0 || max_tokens <= bank.capacity_tokens) {
            return;
        }
        const size_t embed_elems = checked_embed_elements(max_tokens);
        const size_t row_elems = max_tokens * Hy41Config::kEngramTotalHeads;

        bank.comp_t0.resize(max_tokens);
        bank.comp_t1.resize(max_tokens);
        bank.comp_t2.resize(max_tokens);

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        if (use_cuda_buffers_) {
            CudaPinnedBuffer<uint8_t> new_mask(max_tokens);
            std::array<CudaPinnedBuffer<uint16_t>, kNumSlots> new_host_bf16{};
            std::array<CudaDeviceBuffer<__nv_bfloat16>, kNumSlots> new_dev_bf16{};
            std::array<CudaDeviceBuffer<uint8_t>, kNumSlots> new_dev_mask{};
            for (size_t s = 0; s < kNumSlots; ++s) {
                new_host_bf16[s].allocate(embed_elems);
                new_dev_bf16[s].allocate(embed_elems);
                new_dev_mask[s].allocate(max_tokens);
                bank.slots[s].rows.resize(row_elems);
            }
            bank.host_mask_pinned = std::move(new_mask);
            for (size_t s = 0; s < kNumSlots; ++s) {
                bank.slots[s].host_bf16_pinned = std::move(new_host_bf16[s]);
                bank.slots[s].dev_bf16 = std::move(new_dev_bf16[s]);
                bank.slots[s].dev_mask = std::move(new_dev_mask[s]);
            }
            bank.capacity_tokens = max_tokens;
            return;
        }
#endif
        bank.host_mask_vec.resize(max_tokens);
        for (size_t s = 0; s < kNumSlots; ++s) {
            bank.slots[s].rows.resize(row_elems);
            bank.slots[s].host_bf16_vec.resize(embed_elems);
        }
        bank.capacity_tokens = max_tokens;
    }

    void ensure_capacity(size_t max_tokens) {
        for (auto& bank : banks_) {
            wait_bank_idle(bank, true);
            ensure_bank_capacity(bank, max_tokens);
        }
    }

    void ensure_tables_advised_random(
        const std::array<Hy41EngramHostTable, kNumSlots>& tables) noexcept {
        for (size_t s = 0u; s < kNumSlots; ++s) {
            if (tables[s].mmap_pool != nullptr && tables[s].data != advised_random_ptrs_[s]) {
                advise_engram_table_random(tables[s]);
                advised_random_ptrs_[s] = tables[s].data;
            }
        }
    }

    void reset() noexcept {
        cancel_streaming();
        wait_aux_tasks_noexcept();
        advised_random_ptrs_.fill(nullptr);
        for (auto& bank : banks_) {
            wait_bank_idle_noexcept(bank);
            bank.capacity_tokens = 0;
            bank.num_tokens = 0;
            bank.all_active = false;
            bank.streaming_cancel.store(false, std::memory_order_relaxed);
            bank.comp_t0.clear();
            bank.comp_t1.clear();
            bank.comp_t2.clear();
            bank.host_mask_vec.clear();
            bank.stream_anchor_toks.clear();
            bank.stream_start_pos.clear();
            bank.stream_last1.clear();
            bank.stream_last2.clear();
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            bank.host_mask_pinned.reset();
#endif
            for (auto& slot : bank.slots) {
                slot.rows.clear();
                slot.host_bf16_vec.clear();
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
                slot.host_bf16_pinned.reset();
                slot.dev_bf16.reset();
                slot.dev_mask.reset();
                slot.h2d_event.reset();
                slot.h2d_recorded = false;
#endif
                slot.error = nullptr;
                slot.has_error.store(false, std::memory_order_relaxed);
                slot.remaining_tasks.store(0u, std::memory_order_relaxed);
                slot.completed.store(true, std::memory_order_relaxed);
                slot.done = true;
            }
        }
        has_submission_ = false;
        active_bank_ = 1;
    }

    void dispatch_bank_tasks(size_t bank_idx) {
        Bank& bank = banks_[bank_idx];
        const size_t num_tokens = bank.num_tokens;
        if (num_tokens == 0) {
            for (size_t s = 0; s < kNumSlots; ++s) {
                auto& slot = bank.slots[s];
                std::lock_guard<std::mutex> lk(slot.mtx);
                slot.remaining_tasks.store(0u, std::memory_order_release);
                slot.done = true;
                slot.completed.store(true, std::memory_order_release);
                slot.has_error.store(false, std::memory_order_relaxed);
                slot.error = nullptr;
            }
            return;
        }

        const bool do_madvise = engram_pipeline_should_madvise(num_tokens);
        const bool split_m1_slot0_heads = (num_tokens == 1u && num_threads_ >= 6u);
        const bool split_half_tokens = (num_tokens >= 2u && num_tokens < num_threads_);

        // Adaptive per-slot task decomposition:
        // - M == 1: keep 1-2 tasks for Slot 0 + 1 each for Slots 1..3 so selective wakeup
        // only wakes 4-5 threads.
        // - 2 <= M < num_threads_: split across (token, head_half) pairs up to min(num_threads_, M*2)
        //   so B=8 AR (M=8) drives full QD=16 concurrent mmap faults.
        // - M >= num_threads_: split across num_threads_ balanced token chunks with fused
        //   parallel hashing and head-major sorted-offset gathering.
        std::array<size_t, kNumSlots> gather_chunks{};
        if (num_tokens == 1u) {
            gather_chunks.fill(size_t{1});
            if (split_m1_slot0_heads) {
                gather_chunks[0] = 2u;
            }
        } else if (split_half_tokens) {
            const size_t chunks = std::min(num_threads_, num_tokens * 2u);
            gather_chunks.fill(chunks);
        } else {
            gather_chunks.fill(num_threads_);
        }

        size_t total_tasks = 0u;
        for (size_t s = 0u; s < kNumSlots; ++s) {
            auto& slot = bank.slots[s];
            std::lock_guard<std::mutex> lk(slot.mtx);
            slot.remaining_tasks.store(gather_chunks[s], std::memory_order_release);
            slot.done = false;
            slot.completed.store(false, std::memory_order_release);
            slot.has_error.store(false, std::memory_order_relaxed);
            slot.error = nullptr;
            total_tasks += gather_chunks[s];
        }

        std::vector<std::pair<std::function<void()>, bool>> initial_tasks;
        initial_tasks.reserve(total_tasks);

        // Enqueue all Slot 0 chunks (high priority) followed by Slot 1, Slot 2, Slot 3
        // chunks (normal priority, FIFO slot order) in a single batch so workers finishing
        // Slot 0 immediately drive I/O for Slots 1..3 in parallel with GPU Layers 1..30.
        for (size_t s = 0u; s < kNumSlots; ++s) {
            const bool high_prio = (s == 0u);
            const size_t chunks = gather_chunks[s];
            const bool use_half = split_half_tokens || (s == 0u && split_m1_slot0_heads);

            if (use_half) {
                const size_t total_units = num_tokens * 2u;
                for (size_t c = 0u; c < chunks; ++c) {
                    const size_t u_begin = (c * total_units) / chunks;
                    const size_t u_end = ((c + 1u) * total_units) / chunks;
                    initial_tasks.emplace_back(
                        [this, bank_idx, s, u_begin, u_end, do_madvise]() noexcept {
                            Bank& gb = banks_[bank_idx];
                            SlotState& gslot = gb.slots[s];
                            const uint8_t* gm =
                                gb.all_active ? nullptr : gb.host_mask_ptr(use_cuda_buffers_);
                            const bool ok = hash_and_gather_half_range_cpu(
                                s,
                                gb.tables[s],
                                gb.comp_t0.data(),
                                gb.comp_t1.data(),
                                gb.comp_t2.data(),
                                gm,
                                gslot.host_bf16_ptr(use_cuda_buffers_),
                                u_begin,
                                u_end,
                                do_madvise);
                            std::exception_ptr err;
                            if (!ok) {
                                err = std::make_exception_ptr(std::out_of_range(
                                    "Hy41EngramPipeline: row index exceeds table.num_rows"));
                            }
                            complete_slot_tasks(gslot, 1u, std::move(err));
                        },
                        high_prio);
                }
            } else {
                for (size_t c = 0u; c < chunks; ++c) {
                    const size_t t_begin = (c * num_tokens) / chunks;
                    const size_t t_end = ((c + 1u) * num_tokens) / chunks;
                    initial_tasks.emplace_back(
                        [this, bank_idx, s, t_begin, t_end, do_madvise]() noexcept {
                            Bank& gb = banks_[bank_idx];
                            SlotState& gslot = gb.slots[s];
                            const uint8_t* gm =
                                gb.all_active ? nullptr : gb.host_mask_ptr(use_cuda_buffers_);
                            const bool ok = hash_and_gather_range_cpu(
                                s,
                                gb.tables[s],
                                gb.comp_t0.data(),
                                gb.comp_t1.data(),
                                gb.comp_t2.data(),
                                gm,
                                gslot.rows.data(),
                                gslot.host_bf16_ptr(use_cuda_buffers_),
                                t_begin,
                                t_end,
                                do_madvise);
                            std::exception_ptr err;
                            if (!ok) {
                                err = std::make_exception_ptr(std::out_of_range(
                                    "Hy41EngramPipeline: row index exceeds table.num_rows"));
                            }
                            complete_slot_tasks(gslot, 1u, std::move(err));
                        },
                        high_prio);
                }
            }
        }

        try {
            pool_.enqueue_batch(initial_tasks);
        } catch (...) {
            const auto err = std::current_exception();
            for (size_t s = 0u; s < kNumSlots; ++s) {
                auto& slot = bank.slots[s];
                const size_t rem = slot.remaining_tasks.load(std::memory_order_acquire);
                complete_slot_tasks(slot, rem, err);
            }
            throw;
        }
    }

    void submit_single(
        const std::array<Hy41EngramHostTable, kNumSlots>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> token_ids,
        std::span<const int32_t> doc_offsets,
        int32_t prev_token_1,
        int32_t prev_token_2) {
        const size_t num_tokens = token_ids.size();
        if (!doc_offsets.empty() && doc_offsets.size() != num_tokens) {
            throw std::invalid_argument(
                "Hy41EngramPipeline::submit_layers: doc_offsets size must match token_ids size");
        }
        if (num_tokens > 0) {
            if (lookup_table.size() <= static_cast<size_t>(Hy41Config::kEngramPadId)) {
                throw std::invalid_argument(
                    "Hy41EngramPipeline::submit_layers: lookup_table size must exceed kEngramPadId");
            }
            for (size_t s = 0; s < kNumSlots; ++s) {
                if (!tables[s].valid()) {
                    throw std::invalid_argument(
                        "Hy41EngramPipeline::submit_layers: host Engram table is not valid");
                }
            }
        }

        const size_t next_bank_idx = (active_bank_ + 1u) & 1u;
        Bank& bank = banks_[next_bank_idx];
        wait_bank_idle(bank, true);
        ensure_bank_capacity(bank, num_tokens);
        if (num_tokens > 0) {
            ensure_tables_advised_random(tables);
        }

        bank.num_tokens = num_tokens;
        bank.tables = tables;
        if (num_tokens == 0) {
            bank.all_active = true;
            active_bank_ = next_bank_idx;
            has_submission_ = true;
            dispatch_bank_tasks(next_bank_idx);
            return;
        }

        const size_t table_size = lookup_table.size();
        const int32_t pad_compressed =
            lookup_table[static_cast<size_t>(Hy41Config::kEngramPadId)];
        const bool has_doc_offsets = !doc_offsets.empty();
        auto compress = [&](int32_t tok) noexcept -> int64_t {
            if (tok >= 0 && static_cast<size_t>(tok) < table_size) {
                return static_cast<int64_t>(lookup_table[static_cast<size_t>(tok)]);
            }
            return static_cast<int64_t>(pad_compressed);
        };

        uint8_t* mask_dst = bank.host_mask_ptr(use_cuda_buffers_);
        bool all_active = true;
        for (size_t t = 0; t < num_tokens; ++t) {
            const int32_t tok0 = token_ids[t];
            const int64_t doc_pos =
                has_doc_offsets ? static_cast<int64_t>(doc_offsets[t]) : static_cast<int64_t>(t);

            int32_t tok1 = Hy41Config::kEngramPadId;
            if (doc_pos >= 1) {
                tok1 = (t >= 1) ? token_ids[t - 1] : prev_token_1;
            }
            int32_t tok2 = Hy41Config::kEngramPadId;
            if (doc_pos >= 2) {
                if (t >= 2) {
                    tok2 = token_ids[t - 2];
                } else if (t == 1) {
                    tok2 = prev_token_1;
                } else {
                    tok2 = prev_token_2;
                }
            }

            bank.comp_t0[t] = compress(tok0);
            bank.comp_t1[t] = compress(tok1);
            bank.comp_t2[t] = compress(tok2);

            const uint8_t active = (tok0 != Hy41Config::kImagePadTokenId &&
                                    tok0 != Hy41Config::kVideoPadTokenId &&
                                    tok0 != Hy41Config::kEngramPadId)
                                       ? uint8_t{1}
                                       : uint8_t{0};
            mask_dst[t] = active;
            all_active = all_active && (active != 0u);
        }

        bank.all_active = all_active;
        active_bank_ = next_bank_idx;
        has_submission_ = true;
        dispatch_bank_tasks(next_bank_idx);
    }

    void submit_batched(
        const std::array<Hy41EngramHostTable, kNumSlots>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> token_ids,
        std::span<const int32_t> seq_ids,
        std::span<const int32_t> doc_offsets,
        std::span<const int32_t> prev_token_1_per_seq,
        std::span<const int32_t> prev_token_2_per_seq) {
        const size_t num_tokens = token_ids.size();
        if (seq_ids.size() != num_tokens) {
            throw std::invalid_argument(
                "Hy41EngramPipeline::submit_layers: seq_ids size must match token_ids size");
        }
        if (!doc_offsets.empty() && doc_offsets.size() != num_tokens) {
            throw std::invalid_argument(
                "Hy41EngramPipeline::submit_layers: doc_offsets size must match token_ids size");
        }

        size_t num_seqs = 0;
        if (num_tokens > 0) {
            if (lookup_table.size() <= static_cast<size_t>(Hy41Config::kEngramPadId)) {
                throw std::invalid_argument(
                    "Hy41EngramPipeline::submit_layers: lookup_table size must exceed kEngramPadId");
            }
            for (size_t s = 0; s < kNumSlots; ++s) {
                if (!tables[s].valid()) {
                    throw std::invalid_argument(
                        "Hy41EngramPipeline::submit_layers: host Engram table is not valid");
                }
            }
            int32_t max_seq_id = -1;
            for (size_t t = 0; t < num_tokens; ++t) {
                const int32_t sid = seq_ids[t];
                if (sid < 0) {
                    throw std::invalid_argument(
                        "Hy41EngramPipeline::submit_layers: seq_ids must be non-negative");
                }
                const size_t su = static_cast<size_t>(sid);
                if (!prev_token_1_per_seq.empty() && su >= prev_token_1_per_seq.size()) {
                    throw std::invalid_argument(
                        "Hy41EngramPipeline::submit_layers: seq_id exceeds prev_token_1_per_seq");
                }
                if (!prev_token_2_per_seq.empty() && su >= prev_token_2_per_seq.size()) {
                    throw std::invalid_argument(
                        "Hy41EngramPipeline::submit_layers: seq_id exceeds prev_token_2_per_seq");
                }
                max_seq_id = std::max(max_seq_id, sid);
            }
            num_seqs = static_cast<size_t>(max_seq_id) + 1u;
        }

        const size_t next_bank_idx = (active_bank_ + 1u) & 1u;
        Bank& bank = banks_[next_bank_idx];
        wait_bank_idle(bank, true);
        ensure_bank_capacity(bank, num_tokens);
        if (num_tokens > 0) {
            ensure_tables_advised_random(tables);
        }

        bank.num_tokens = num_tokens;
        bank.tables = tables;
        if (num_tokens == 0) {
            bank.all_active = true;
            active_bank_ = next_bank_idx;
            has_submission_ = true;
            dispatch_bank_tasks(next_bank_idx);
            return;
        }

        const size_t table_size = lookup_table.size();
        const int32_t pad_compressed =
            lookup_table[static_cast<size_t>(Hy41Config::kEngramPadId)];
        const bool has_doc_offsets = !doc_offsets.empty();
        auto compress = [&](int32_t tok) noexcept -> int64_t {
            if (tok >= 0 && static_cast<size_t>(tok) < table_size) {
                return static_cast<int64_t>(lookup_table[static_cast<size_t>(tok)]);
            }
            return static_cast<int64_t>(pad_compressed);
        };

        // Track per-sequence rolling (prev_1, prev_2, local_pos) so N-gram lookback never crosses
        // sequence boundaries even when tokens from multiple sequences are packed or interleaved.
        seq_last1_.assign(num_seqs, Hy41Config::kEngramPadId);
        seq_last2_.assign(num_seqs, Hy41Config::kEngramPadId);
        seq_pos_.assign(num_seqs, int64_t{0});
        for (size_t s = 0; s < num_seqs; ++s) {
            if (s < prev_token_1_per_seq.size()) {
                seq_last1_[s] = prev_token_1_per_seq[s];
            }
            if (s < prev_token_2_per_seq.size()) {
                seq_last2_[s] = prev_token_2_per_seq[s];
            }
        }

        uint8_t* mask_dst = bank.host_mask_ptr(use_cuda_buffers_);
        bool all_active = true;
        for (size_t t = 0; t < num_tokens; ++t) {
            const size_t s = static_cast<size_t>(seq_ids[t]);
            const int32_t tok0 = token_ids[t];
            const int64_t doc_pos =
                has_doc_offsets ? static_cast<int64_t>(doc_offsets[t]) : seq_pos_[s];
            const int32_t tok1 = (doc_pos >= 1) ? seq_last1_[s] : Hy41Config::kEngramPadId;
            const int32_t tok2 = (doc_pos >= 2) ? seq_last2_[s] : Hy41Config::kEngramPadId;

            bank.comp_t0[t] = compress(tok0);
            bank.comp_t1[t] = compress(tok1);
            bank.comp_t2[t] = compress(tok2);

            const uint8_t active = (tok0 != Hy41Config::kImagePadTokenId &&
                                    tok0 != Hy41Config::kVideoPadTokenId &&
                                    tok0 != Hy41Config::kEngramPadId)
                                       ? uint8_t{1}
                                       : uint8_t{0};
            mask_dst[t] = active;
            all_active = all_active && (active != 0u);

            seq_last2_[s] = seq_last1_[s];
            seq_last1_[s] = tok0;
            ++seq_pos_[s];
        }

        bank.all_active = all_active;
        active_bank_ = next_bank_idx;
        has_submission_ = true;
        dispatch_bank_tasks(next_bank_idx);
    }

    void submit_dfly2_streaming(
        const std::array<Hy41EngramHostTable, kNumSlots>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> anchor_token_ids,
        std::span<const int32_t> start_positions,
        std::span<const int32_t> prev_token_1_per_seq,
        std::span<const int32_t> prev_token_2_per_seq,
        const Hy41EngramDfly2StreamingDesc& desc) {
        const size_t B = anchor_token_ids.size();
        const size_t S = desc.num_draft_slots;
        if (!start_positions.empty() && start_positions.size() != B) {
            throw std::invalid_argument(
                "Hy41EngramPipeline::submit_dfly2_streaming: start_positions size mismatch");
        }
        if (!prev_token_1_per_seq.empty() && prev_token_1_per_seq.size() < B) {
            throw std::invalid_argument(
                "Hy41EngramPipeline::submit_dfly2_streaming: prev_token_1_per_seq too small");
        }
        if (!prev_token_2_per_seq.empty() && prev_token_2_per_seq.size() < B) {
            throw std::invalid_argument(
                "Hy41EngramPipeline::submit_dfly2_streaming: prev_token_2_per_seq too small");
        }
        if (B > 0u) {
            if (lookup_table.size() <= static_cast<size_t>(Hy41Config::kEngramPadId)) {
                throw std::invalid_argument(
                    "Hy41EngramPipeline::submit_dfly2_streaming: lookup_table too small");
            }
            for (size_t s = 0; s < kNumSlots; ++s) {
                if (!tables[s].valid()) {
                    throw std::invalid_argument(
                        "Hy41EngramPipeline::submit_dfly2_streaming: host Engram table is not valid");
                }
            }
            if (S > 0u &&
                (desc.mapped_draft_tokens == nullptr || desc.mapped_draft_ready_slot == nullptr)) {
                throw std::invalid_argument(
                    "Hy41EngramPipeline::submit_dfly2_streaming: mapped draft pointers must not be null");
            }
        }

        if (B == 0u) {
            submit_single(tables, lookup_table, {}, {},
                          Hy41Config::kEngramPadId, Hy41Config::kEngramPadId);
            return;
        }
        if (S == 0u) {
            std::vector<int32_t> sids(B);
            for (size_t b = 0; b < B; ++b) {
                sids[b] = static_cast<int32_t>(b);
            }
            submit_batched(tables, lookup_table, anchor_token_ids, sids, start_positions,
                           prev_token_1_per_seq, prev_token_2_per_seq);
            return;
        }

        const size_t block_len = S + 1u;
        const size_t total_tokens = B * block_len;
        const size_t draft_stride = (desc.draft_stride > 0u) ? desc.draft_stride : S;
        if (draft_stride < S) {
            throw std::invalid_argument(
                "Hy41EngramPipeline::submit_dfly2_streaming: draft_stride < num_draft_slots");
        }

        const size_t next_bank_idx = (active_bank_ + 1u) & 1u;
        Bank& bank = banks_[next_bank_idx];
        wait_bank_idle(bank, true);
        ensure_bank_capacity(bank, total_tokens);
        ensure_tables_advised_random(tables);

        bank.num_tokens = total_tokens;
        bank.tables = tables;
        bank.all_active = true;
        bank.streaming_cancel.store(false, std::memory_order_release);

        bank.stream_anchor_toks.assign(anchor_token_ids.begin(), anchor_token_ids.end());
        bank.stream_has_start_pos = !start_positions.empty();
        if (bank.stream_has_start_pos) {
            bank.stream_start_pos.assign(start_positions.begin(), start_positions.end());
        } else {
            bank.stream_start_pos.assign(B, int32_t{0});
        }
        bank.stream_last1.assign(B, Hy41Config::kEngramPadId);
        bank.stream_last2.assign(B, Hy41Config::kEngramPadId);
        for (size_t b = 0; b < B; ++b) {
            if (b < prev_token_1_per_seq.size()) {
                bank.stream_last1[b] = prev_token_1_per_seq[b];
            }
            if (b < prev_token_2_per_seq.size()) {
                bank.stream_last2[b] = prev_token_2_per_seq[b];
            }
        }

        const int32_t* lut_ptr = lookup_table.data();
        const size_t lut_size = lookup_table.size();
        const int32_t pad_compressed = lut_ptr[static_cast<size_t>(Hy41Config::kEngramPadId)];
        auto compress_tok = [lut_ptr, lut_size, pad_compressed](int32_t tok) noexcept -> int64_t {
            if (tok >= 0 && static_cast<size_t>(tok) < lut_size) {
                return static_cast<int64_t>(lut_ptr[static_cast<size_t>(tok)]);
            }
            return static_cast<int64_t>(pad_compressed);
        };

        // Immediately hash all B anchor tokens (t = 0) across Slots 0..3 so anchor gather
        // overlaps GPU Draft from the very first microsecond.
        uint8_t* mask_dst = bank.host_mask_ptr(use_cuda_buffers_);
        bool anchors_all_active = true;
        for (size_t b = 0; b < B; ++b) {
            const size_t idx = b * block_len;
            const int32_t tok0 = bank.stream_anchor_toks[b];
            const int64_t doc_pos = static_cast<int64_t>(bank.stream_start_pos[b]);
            const int32_t tok1 = (doc_pos >= 1) ? bank.stream_last1[b] : Hy41Config::kEngramPadId;
            const int32_t tok2 = (doc_pos >= 2) ? bank.stream_last2[b] : Hy41Config::kEngramPadId;

            const int64_t c0 = compress_tok(tok0);
            const int64_t c1 = compress_tok(tok1);
            const int64_t c2 = compress_tok(tok2);
            bank.comp_t0[idx] = c0;
            bank.comp_t1[idx] = c1;
            bank.comp_t2[idx] = c2;

            const uint8_t active = (tok0 != Hy41Config::kImagePadTokenId &&
                                    tok0 != Hy41Config::kVideoPadTokenId &&
                                    tok0 != Hy41Config::kEngramPadId)
                                       ? uint8_t{1}
                                       : uint8_t{0};
            mask_dst[idx] = active;
            anchors_all_active = anchors_all_active && (active != 0u);

            for (size_t s = 0; s < kNumSlots; ++s) {
                compute_slot_rows_for_token(
                    s, c0, c1, c2,
                    bank.slots[s].rows.data() + idx * Hy41Config::kEngramTotalHeads);
            }

            bank.stream_last2[b] = bank.stream_last1[b];
            bank.stream_last1[b] = tok0;
        }

        // Adaptive wave parallelism for streaming DFly2.1 gathers:
        // - Keep B == 1 at 1 task/slot (zero extra wakeups on warm B=1).
        // - For B >= 2, split Slot 0 across up to avail_workers (= num_threads_ - 1) using
        //   disjoint 8-head half-tokens when new_tokens < avail_workers (so B=8 drives QD=15
        //   on Slot 0 during Draft!) and whole-token chunks for Slots 1..3.
        const bool single_worker = (num_threads_ <= 1u);
        const size_t avail_workers = single_worker ? size_t{0} : (num_threads_ - 1u);

        auto streaming_wave_chunks = [avail_workers](size_t new_tokens, bool is_slot0) noexcept -> size_t {
            if (avail_workers <= 1u || new_tokens <= 1u) {
                return size_t{1};
            }
            if (is_slot0) {
                if (new_tokens < avail_workers) {
                    return std::min(avail_workers, new_tokens * 2u);
                }
                return avail_workers;
            }
            return std::min(avail_workers, new_tokens);
        };

        auto append_streaming_wave_tasks =
            [this, avail_workers](
                std::vector<std::pair<std::function<void()>, bool>>& out_tasks,
                size_t bank_idx_arg,
                size_t slot_idx,
                size_t batch_size,
                size_t blk_len,
                size_t t_begin,
                size_t new_slots,
                size_t chunks,
                bool high_prio) {
                const size_t new_tokens = batch_size * new_slots;
                const bool use_half =
                    high_prio && (chunks > 1u) && (new_tokens > 1u) && (new_tokens < avail_workers);
                if (use_half) {
                    const size_t total_units = new_tokens * 2u;
                    for (size_t c = 0u; c < chunks; ++c) {
                        const size_t u_begin = (c * total_units) / chunks;
                        const size_t u_end = ((c + 1u) * total_units) / chunks;
                        out_tasks.emplace_back(
                            [this, bank_idx_arg, slot_idx, blk_len, t_begin, new_slots,
                             u_begin, u_end]() noexcept {
                                Bank& b_ref = banks_[bank_idx_arg];
                                SlotState& gslot = b_ref.slots[slot_idx];
                                const bool ok = gather_engram_strided_wave_half_cpu(
                                    b_ref.tables[slot_idx],
                                    gslot.rows.data(),
                                    b_ref.host_mask_ptr(use_cuda_buffers_),
                                    gslot.host_bf16_ptr(use_cuda_buffers_),
                                    blk_len, t_begin, new_slots, u_begin, u_end);
                                std::exception_ptr err;
                                if (!ok) {
                                    err = std::make_exception_ptr(std::out_of_range(
                                        "Hy41EngramPipeline: row index exceeds table.num_rows"));
                                }
                                complete_slot_tasks(gslot, 1u, std::move(err));
                            },
                            high_prio);
                    }
                } else {
                    for (size_t c = 0u; c < chunks; ++c) {
                        const size_t w_begin = (c * new_tokens) / chunks;
                        const size_t w_end = ((c + 1u) * new_tokens) / chunks;
                        out_tasks.emplace_back(
                            [this, bank_idx_arg, slot_idx, blk_len, t_begin, new_slots,
                             w_begin, w_end]() noexcept {
                                Bank& b_ref = banks_[bank_idx_arg];
                                SlotState& gslot = b_ref.slots[slot_idx];
                                const bool ok = gather_engram_strided_wave_cpu(
                                    b_ref.tables[slot_idx],
                                    gslot.rows.data(),
                                    b_ref.host_mask_ptr(use_cuda_buffers_),
                                    gslot.host_bf16_ptr(use_cuda_buffers_),
                                    blk_len, t_begin, new_slots, w_begin, w_end);
                                std::exception_ptr err;
                                if (!ok) {
                                    err = std::make_exception_ptr(std::out_of_range(
                                        "Hy41EngramPipeline: row index exceeds table.num_rows"));
                                }
                                complete_slot_tasks(gslot, 1u, std::move(err));
                            },
                            high_prio);
                    }
                }
            };

        const size_t anchor_slot0_chunks = streaming_wave_chunks(B, /*is_slot0=*/true);
        const size_t anchor_s123_chunks = streaming_wave_chunks(B, /*is_slot0=*/false);
        for (size_t s = 0; s < kNumSlots; ++s) {
            auto& slot = bank.slots[s];
            const size_t init_tasks = 1u /* streaming coordinator sentinel */ +
                                      ((s == 0u) ? anchor_slot0_chunks : anchor_s123_chunks);
            std::lock_guard<std::mutex> lk(slot.mtx);
            slot.remaining_tasks.store(init_tasks, std::memory_order_release);
            slot.done = false;
            slot.completed.store(false, std::memory_order_release);
            slot.has_error.store(false, std::memory_order_relaxed);
            slot.error = nullptr;
        }

        active_bank_ = next_bank_idx;
        has_submission_ = true;

        std::vector<std::pair<std::function<void()>, bool>> initial_tasks;
        initial_tasks.reserve(1u + anchor_slot0_chunks + (kNumSlots - 1u) * anchor_s123_chunks);

        auto coordinator_task =
            [this, next_bank_idx, B, S, block_len, draft_stride, desc,
             lut_ptr, lut_size, pad_compressed, anchors_all_active,
             single_worker, streaming_wave_chunks,
             append_streaming_wave_tasks]() noexcept {
                Bank& gb = banks_[next_bank_idx];
                uint8_t* gmask = gb.host_mask_ptr(use_cuda_buffers_);
                bool all_active = anchors_all_active;

                auto compress = [lut_ptr, lut_size, pad_compressed](int32_t tok) noexcept -> int64_t {
                    if (tok >= 0 && static_cast<size_t>(tok) < lut_size) {
                        return static_cast<int64_t>(lut_ptr[static_cast<size_t>(tok)]);
                    }
                    return static_cast<int64_t>(pad_compressed);
                };

                auto load_ready = [&]() noexcept -> int32_t {
#if defined(__GNUC__) || defined(__clang__)
                    return __atomic_load_n(
                        const_cast<const int32_t*>(desc.mapped_draft_ready_slot),
                        __ATOMIC_ACQUIRE);
#else
                    std::atomic_thread_fence(std::memory_order_acquire);
                    return *desc.mapped_draft_ready_slot;
#endif
                };

                auto load_relaxed = [](const volatile int32_t* p) noexcept -> int32_t {
#if defined(__GNUC__) || defined(__clang__)
                    return __atomic_load_n(const_cast<const int32_t*>(p), __ATOMIC_RELAXED);
#else
                    return *p;
#endif
                };

                const auto start_tp = std::chrono::steady_clock::now();
                auto last_progress_tp = start_tp;
                size_t next_k = 0u;
                std::exception_ptr coord_err{};
                uint32_t idle_iters = 0u;

                while (next_k < S) {
                    if (gb.streaming_cancel.load(std::memory_order_acquire)) {
                        coord_err = std::make_exception_ptr(std::runtime_error(
                            "Hy41EngramPipeline::submit_dfly2_streaming: cancelled"));
                        break;
                    }

                    const int32_t raw_ready = load_ready();
                    const int64_t delta =
                        static_cast<int64_t>(raw_ready) - static_cast<int64_t>(desc.ready_slot_base);
                    if (delta <= static_cast<int64_t>(next_k)) {
                        ++idle_iters;
                        if ((idle_iters & 63u) == 0u) {
                            const auto now = std::chrono::steady_clock::now();
                            if (desc.poll_timeout_ms > 0u) {
                                const auto elapsed_ms =
                                    std::chrono::duration_cast<std::chrono::milliseconds>(
                                        now - start_tp)
                                        .count();
                                if (elapsed_ms >= static_cast<int64_t>(desc.poll_timeout_ms)) {
                                    coord_err = std::make_exception_ptr(std::runtime_error(
                                        "Hy41EngramPipeline::submit_dfly2_streaming: poll timeout"));
                                    break;
                                }
                            }
                            const auto idle_us =
                                std::chrono::duration_cast<std::chrono::microseconds>(
                                    now - last_progress_tp)
                                    .count();
                            if (idle_us >= 5000) {
                                std::this_thread::sleep_for(std::chrono::microseconds(10));
                            } else if (idle_us >= 500) {
                                std::this_thread::yield();
                            }
                        } else {
                            for (int p = 0; p < 16; ++p) {
                                cpu_relax();
                            }
                        }
                        continue;
                    }

                    const size_t new_end =
                        std::min<size_t>(S, static_cast<size_t>(delta));
                    const size_t t_begin = next_k + 1u;
                    const size_t new_slots = new_end - next_k;
                    const size_t new_tokens = B * new_slots;

                    // Decode newly arrived draft slots [next_k, new_end) and compute Slot 0 hashes first.
                    for (size_t k = next_k; k < new_end; ++k) {
                        const size_t t_pos = k + 1u;
                        for (size_t b = 0; b < B; ++b) {
                            int32_t tok0 = load_relaxed(
                                desc.mapped_draft_tokens + b * draft_stride + k);
                            if (desc.mapped_draft_counts != nullptr) {
                                const int32_t dcnt = load_relaxed(desc.mapped_draft_counts + b);
                                if (static_cast<int32_t>(k) >= dcnt) {
                                    tok0 = gb.stream_anchor_toks[b];
                                }
                            }
                            if (tok0 < 0) {
                                tok0 = gb.stream_anchor_toks[b];
                            }

                            const size_t idx = b * block_len + t_pos;
                            const int64_t doc_pos =
                                static_cast<int64_t>(gb.stream_start_pos[b]) +
                                static_cast<int64_t>(t_pos);
                            const int32_t tok1 =
                                (doc_pos >= 1) ? gb.stream_last1[b] : Hy41Config::kEngramPadId;
                            const int32_t tok2 =
                                (doc_pos >= 2) ? gb.stream_last2[b] : Hy41Config::kEngramPadId;

                            const int64_t c0 = compress(tok0);
                            const int64_t c1 = compress(tok1);
                            const int64_t c2 = compress(tok2);
                            gb.comp_t0[idx] = c0;
                            gb.comp_t1[idx] = c1;
                            gb.comp_t2[idx] = c2;

                            const uint8_t active = (tok0 != Hy41Config::kImagePadTokenId &&
                                                    tok0 != Hy41Config::kVideoPadTokenId &&
                                                    tok0 != Hy41Config::kEngramPadId)
                                                       ? uint8_t{1}
                                                       : uint8_t{0};
                            gmask[idx] = active;
                            all_active = all_active && (active != 0u);

                            compute_slot_rows_for_token(
                                0u, c0, c1, c2,
                                gb.slots[0].rows.data() + idx * Hy41Config::kEngramTotalHeads);

                            gb.stream_last2[b] = gb.stream_last1[b];
                            gb.stream_last1[b] = tok0;
                        }
                    }

                    // Dispatch Slot 0 immediately across up to avail_workers threads (high priority)
                    // before hashing Slots 1..3.
                    if (single_worker) {
                        const bool ok0 = gather_engram_strided_wave_cpu(
                            gb.tables[0],
                            gb.slots[0].rows.data(),
                            gmask,
                            gb.slots[0].host_bf16_ptr(use_cuda_buffers_),
                            block_len, t_begin, new_slots, 0u, new_tokens);
                        if (!ok0 && !coord_err) {
                            coord_err = std::make_exception_ptr(std::out_of_range(
                                "Hy41EngramPipeline: row index exceeds table.num_rows"));
                        }
                    } else {
                        const size_t s0_chunks = streaming_wave_chunks(new_tokens, /*is_slot0=*/true);
                        gb.slots[0].remaining_tasks.fetch_add(s0_chunks, std::memory_order_acq_rel);
                        std::vector<std::pair<std::function<void()>, bool>> s0_tasks;
                        s0_tasks.reserve(s0_chunks);
                        append_streaming_wave_tasks(
                            s0_tasks, next_bank_idx, 0u, B, block_len, t_begin, new_slots,
                            s0_chunks, /*high_prio=*/true);
                        try {
                            pool_.enqueue_batch(s0_tasks);
                        } catch (...) {
                            complete_slot_tasks(gb.slots[0], s0_chunks, std::current_exception());
                            coord_err = std::current_exception();
                            break;
                        }
                    }

                    // Hash and dispatch Slots 1..3 for [t_begin, t_begin + new_slots).
                    for (size_t s = 1u; s < kNumSlots; ++s) {
                        uint64_t* rows_s = gb.slots[s].rows.data();
                        for (size_t k = next_k; k < new_end; ++k) {
                            const size_t t_pos = k + 1u;
                            for (size_t b = 0; b < B; ++b) {
                                const size_t idx = b * block_len + t_pos;
                                compute_slot_rows_for_token(
                                    s,
                                    gb.comp_t0[idx],
                                    gb.comp_t1[idx],
                                    gb.comp_t2[idx],
                                    rows_s + idx * Hy41Config::kEngramTotalHeads);
                            }
                        }
                    }

                    if (single_worker) {
                        for (size_t s = 1u; s < kNumSlots; ++s) {
                            const bool ok = gather_engram_strided_wave_cpu(
                                gb.tables[s],
                                gb.slots[s].rows.data(),
                                gmask,
                                gb.slots[s].host_bf16_ptr(use_cuda_buffers_),
                                block_len, t_begin, new_slots, 0u, new_tokens);
                            if (!ok && !coord_err) {
                                coord_err = std::make_exception_ptr(std::out_of_range(
                                    "Hy41EngramPipeline: row index exceeds table.num_rows"));
                            }
                        }
                    } else {
                        const size_t s123_chunks =
                            streaming_wave_chunks(new_tokens, /*is_slot0=*/false);
                        std::vector<std::pair<std::function<void()>, bool>> s123_tasks;
                        s123_tasks.reserve((kNumSlots - 1u) * s123_chunks);
                        for (size_t s = 1u; s < kNumSlots; ++s) {
                            gb.slots[s].remaining_tasks.fetch_add(
                                s123_chunks, std::memory_order_acq_rel);
                            append_streaming_wave_tasks(
                                s123_tasks, next_bank_idx, s, B, block_len, t_begin, new_slots,
                                s123_chunks, /*high_prio=*/false);
                        }
                        try {
                            pool_.enqueue_batch(s123_tasks);
                        } catch (...) {
                            const auto err = std::current_exception();
                            for (size_t s = 1u; s < kNumSlots; ++s) {
                                complete_slot_tasks(gb.slots[s], s123_chunks, err);
                            }
                            coord_err = err;
                            break;
                        }
                    }

                    next_k = new_end;
                    idle_iters = 0u;
                    last_progress_tp = std::chrono::steady_clock::now();
                }

                // Finalize all_active BEFORE releasing the coordinator sentinel on any slot
                // so wait_slot_host / wait_and_h2d_async observes the exact final value.
                gb.all_active = all_active;
                for (size_t s = 0u; s < kNumSlots; ++s) {
                    complete_slot_tasks(gb.slots[s], 1u, coord_err);
                }
            };

        if (single_worker) {
            // Single worker: run Slot 0 anchor gather before entering the polling coordinator.
            append_streaming_wave_tasks(
                initial_tasks, next_bank_idx, 0u, B, block_len, 0u, 1u,
                anchor_slot0_chunks, /*high_prio=*/true);
            initial_tasks.emplace_back(std::move(coordinator_task), /*high_priority=*/true);
        } else {
            // Multi-worker: start polling immediately on 1 worker while all other workers
            // gather Slot 0 anchors in parallel at high priority.
            initial_tasks.emplace_back(std::move(coordinator_task), /*high_priority=*/true);
            append_streaming_wave_tasks(
                initial_tasks, next_bank_idx, 0u, B, block_len, 0u, 1u,
                anchor_slot0_chunks, /*high_prio=*/true);
        }

        // Anchor gather tasks for Slots 1..3 (normal priority, FIFO slot order).
        for (size_t s = 1u; s < kNumSlots; ++s) {
            append_streaming_wave_tasks(
                initial_tasks, next_bank_idx, s, B, block_len, 0u, 1u,
                anchor_s123_chunks, /*high_prio=*/false);
        }

        try {
            pool_.enqueue_batch(initial_tasks);
        } catch (...) {
            const auto err = std::current_exception();
            for (size_t s = 0u; s < kNumSlots; ++s) {
                auto& slot = bank.slots[s];
                const size_t rem = slot.remaining_tasks.load(std::memory_order_acquire);
                complete_slot_tasks(slot, rem, err);
            }
            throw;
        }
    }

    void prefetch_anchor_tokens(
        const std::array<Hy41EngramHostTable, kNumSlots>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> anchor_token_ids,
        std::span<const int32_t> start_positions,
        std::span<const int32_t> prev_token_1_per_seq,
        std::span<const int32_t> prev_token_2_per_seq) {
        const size_t B = anchor_token_ids.size();
        if (B == 0u || lookup_table.size() <= static_cast<size_t>(Hy41Config::kEngramPadId)) {
            return;
        }
        for (size_t s = 0; s < kNumSlots; ++s) {
            if (!tables[s].valid()) {
                return;
            }
        }
        ensure_tables_advised_random(tables);

        const size_t lut_size = lookup_table.size();
        const int32_t pad_compressed =
            lookup_table[static_cast<size_t>(Hy41Config::kEngramPadId)];
        auto compress = [&](int32_t tok) noexcept -> int64_t {
            if (tok >= 0 && static_cast<size_t>(tok) < lut_size) {
                return static_cast<int64_t>(lookup_table[static_cast<size_t>(tok)]);
            }
            return static_cast<int64_t>(pad_compressed);
        };

        auto c0 = std::make_shared<std::vector<int64_t>>();
        auto c1 = std::make_shared<std::vector<int64_t>>();
        auto c2 = std::make_shared<std::vector<int64_t>>();
        c0->reserve(B);
        c1->reserve(B);
        c2->reserve(B);

        for (size_t b = 0; b < B; ++b) {
            const int32_t tok0 = anchor_token_ids[b];
            if (tok0 == Hy41Config::kImagePadTokenId ||
                tok0 == Hy41Config::kVideoPadTokenId ||
                tok0 == Hy41Config::kEngramPadId) {
                continue;
            }
            const int64_t doc_pos =
                (b < start_positions.size()) ? static_cast<int64_t>(start_positions[b]) : int64_t{0};
            const int32_t p1 =
                (b < prev_token_1_per_seq.size()) ? prev_token_1_per_seq[b] : Hy41Config::kEngramPadId;
            const int32_t p2 =
                (b < prev_token_2_per_seq.size()) ? prev_token_2_per_seq[b] : Hy41Config::kEngramPadId;
            const int32_t tok1 = (doc_pos >= 1) ? p1 : Hy41Config::kEngramPadId;
            const int32_t tok2 = (doc_pos >= 2) ? p2 : Hy41Config::kEngramPadId;
            c0->push_back(compress(tok0));
            c1->push_back(compress(tok1));
            c2->push_back(compress(tok2));
        }
        if (c0->empty()) {
            return;
        }

        const size_t active_n = c0->size();
        const size_t slot0_chunks =
            (active_n >= 4u && num_threads_ >= 8u)
                ? std::min<size_t>(num_threads_ / 2u, active_n)
                : size_t{1};
        const size_t total_aux = slot0_chunks + (kNumSlots - 1u);
        aux_tasks_.fetch_add(total_aux, std::memory_order_acq_rel);
        std::vector<std::pair<std::function<void()>, bool>> tasks;
        tasks.reserve(total_aux);

        auto append_touch = [&](size_t s, size_t i_begin, size_t i_end, bool high_prio) {
            const Hy41EngramHostTable tbl = tables[s];
            tasks.emplace_back(
                [this, s, tbl, c0, c1, c2, i_begin, i_end]() noexcept {
                    std::array<uint64_t, Hy41Config::kEngramTotalHeads> tok_rows{};
                    uint32_t touch_sink = 0u;
                    for (size_t i = i_begin; i < i_end; ++i) {
                        compute_slot_rows_for_token(
                            s, (*c0)[i], (*c1)[i], (*c2)[i], tok_rows.data());
                        for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
                            const uint64_t r = tok_rows[h];
                            if (r < tbl.num_rows) {
                                const uint16_t* row = tbl.data + r * Hy41Config::kEngramHeadDim;
                                // Touch first and last cacheline of the 192-byte row to fault it
                                // into Linux page cache / L3 while GPU Draft runs.
                                touch_sink ^= row[0];
                                touch_sink ^= row[Hy41Config::kEngramHeadDim - 1u];
                            }
                        }
                    }
                    volatile uint32_t keep = touch_sink;
                    (void)keep;
                    if (aux_tasks_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                        std::lock_guard<std::mutex> lk(aux_mtx_);
                        aux_cv_.notify_all();
                    }
                },
                high_prio);
        };

        for (size_t c = 0u; c < slot0_chunks; ++c) {
            const size_t i_begin = (c * active_n) / slot0_chunks;
            const size_t i_end = ((c + 1u) * active_n) / slot0_chunks;
            append_touch(0u, i_begin, i_end, /*high_prio=*/true);
        }
        for (size_t s = 1u; s < kNumSlots; ++s) {
            append_touch(s, 0u, active_n, /*high_prio=*/false);
        }
        try {
            pool_.enqueue_batch(tasks);
        } catch (...) {
            if (aux_tasks_.fetch_sub(total_aux, std::memory_order_acq_rel) == total_aux) {
                std::lock_guard<std::mutex> lk(aux_mtx_);
                aux_cv_.notify_all();
            }
        }
    }

    void wait_slot_host(size_t slot_idx) {
        if (slot_idx >= kNumSlots) {
            throw std::out_of_range("Hy41EngramPipeline::wait_slot_host: slot must be in [0, 3]");
        }
        if (!has_submission_) {
            return;
        }
        auto& slot = banks_[active_bank_].slots[slot_idx];
        wait_slot_tasks_noexcept(slot);
        if (slot.has_error.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(slot.mtx);
            if (slot.error) {
                std::rethrow_exception(slot.error);
            }
        }
    }

    [[nodiscard]] const uint16_t* slot_host_bf16(size_t slot_idx) const noexcept {
        if (!has_submission_ || slot_idx >= kNumSlots) {
            return nullptr;
        }
        const auto& bank = banks_[active_bank_];
        if (bank.num_tokens == 0) {
            return nullptr;
        }
        return bank.slots[slot_idx].host_bf16_ptr(use_cuda_buffers_);
    }

    [[nodiscard]] const uint8_t* slot_host_mask(size_t slot_idx) const noexcept {
        if (!has_submission_ || slot_idx >= kNumSlots) {
            return nullptr;
        }
        const auto& bank = banks_[active_bank_];
        if (bank.num_tokens == 0) {
            return nullptr;
        }
        return bank.host_mask_ptr(use_cuda_buffers_);
    }

    [[nodiscard]] size_t slot_num_tokens(size_t slot_idx) const noexcept {
        if (!has_submission_ || slot_idx >= kNumSlots) {
            return 0;
        }
        return banks_[active_bank_].num_tokens;
    }

    [[nodiscard]] bool slot_all_active(size_t slot_idx) const noexcept {
        if (!has_submission_ || slot_idx >= kNumSlots) {
            return false;
        }
        return banks_[active_bank_].all_active;
    }

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    [[nodiscard]] Hy41EngramSlotView wait_and_h2d_async(size_t slot_idx,
                                                        cudaStream_t compute_stream,
                                                        cudaStream_t transfer_stream) {
        wait_slot_host(slot_idx);
        if (!has_submission_) {
            return Hy41EngramSlotView{};
        }
        Bank& bank = banks_[active_bank_];
        if (bank.num_tokens == 0) {
            return Hy41EngramSlotView{nullptr, nullptr, 0, true};
        }
        if (!use_cuda_buffers_) {
            throw std::runtime_error(
                "Hy41EngramPipeline::wait_and_h2d_async: CUDA device is unavailable");
        }
        SlotState& slot = bank.slots[slot_idx];
        cudaStream_t xfer_stream =
            (transfer_stream != nullptr) ? transfer_stream : compute_stream;

        const size_t embed_bytes =
            bank.num_tokens * Hy41Config::kEngramEmbedDim * sizeof(uint16_t);
        Q4_CHECK(cudaMemcpyAsync(slot.dev_bf16.data(),
                                 slot.host_bf16_pinned.data(),
                                 embed_bytes,
                                 cudaMemcpyHostToDevice,
                                 xfer_stream));

        const uint8_t* dev_mask_ptr = nullptr;
        if (!bank.all_active) {
            const size_t mask_bytes = bank.num_tokens * sizeof(uint8_t);
            Q4_CHECK(cudaMemcpyAsync(slot.dev_mask.data(),
                                     bank.host_mask_pinned.data(),
                                     mask_bytes,
                                     cudaMemcpyHostToDevice,
                                     xfer_stream));
            dev_mask_ptr = slot.dev_mask.data();
        }

        Q4_CHECK(cudaEventRecord(slot.h2d_event.get(), xfer_stream));
        slot.h2d_recorded = true;
        if (transfer_stream != nullptr && transfer_stream != compute_stream) {
            Q4_CHECK(cudaStreamWaitEvent(compute_stream, slot.h2d_event.get(), 0));
        }

        return Hy41EngramSlotView{
            slot.dev_bf16.data(),
            dev_mask_ptr,
            bank.num_tokens,
            bank.all_active,
        };
    }
#endif

    size_t num_threads_ = 16;
    bool use_cuda_buffers_ = false;
    bool has_submission_ = false;
    size_t active_bank_ = 1; // First submit_layers picks bank 0.
    std::array<const uint16_t*, kNumSlots> advised_random_ptrs_{};
    std::array<Bank, kNumBanks> banks_{};
    std::vector<int32_t> seq_last1_{};
    std::vector<int32_t> seq_last2_{};
    std::vector<int64_t> seq_pos_{};
    std::mutex aux_mtx_{};
    std::condition_variable aux_cv_{};
    std::atomic<size_t> aux_tasks_{0};
    EngramThreadPool pool_;
};

Hy41EngramPipeline::Hy41EngramPipeline(size_t num_threads)
    : impl_(std::make_unique<Impl>(num_threads)) {}

Hy41EngramPipeline::~Hy41EngramPipeline() noexcept = default;
Hy41EngramPipeline::Hy41EngramPipeline(Hy41EngramPipeline&&) noexcept = default;
Hy41EngramPipeline& Hy41EngramPipeline::operator=(Hy41EngramPipeline&&) noexcept = default;

void Hy41EngramPipeline::ensure_capacity(size_t max_tokens) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>(default_engram_gather_threads());
    }
    impl_->ensure_capacity(max_tokens);
}

void Hy41EngramPipeline::reset() noexcept {
    if (impl_) {
        impl_->reset();
    }
}

void Hy41EngramPipeline::submit_layers(
    const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
    std::span<const int32_t> lookup_table,
    std::span<const int32_t> token_ids,
    std::span<const int32_t> doc_offsets,
    int32_t prev_token_1,
    int32_t prev_token_2) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>(default_engram_gather_threads());
    }
    impl_->submit_single(tables, lookup_table, token_ids, doc_offsets, prev_token_1, prev_token_2);
}

void Hy41EngramPipeline::submit_layers(
    const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
    std::span<const int32_t> lookup_table,
    std::span<const int32_t> token_ids,
    std::span<const int32_t> seq_ids,
    std::span<const int32_t> doc_offsets,
    std::span<const int32_t> prev_token_1_per_seq,
    std::span<const int32_t> prev_token_2_per_seq) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>(default_engram_gather_threads());
    }
    impl_->submit_batched(
        tables, lookup_table, token_ids, seq_ids, doc_offsets,
        prev_token_1_per_seq, prev_token_2_per_seq);
}

void Hy41EngramPipeline::submit_dfly2_streaming(
    const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
    std::span<const int32_t> lookup_table,
    std::span<const int32_t> anchor_token_ids,
    std::span<const int32_t> start_positions,
    std::span<const int32_t> prev_token_1_per_seq,
    std::span<const int32_t> prev_token_2_per_seq,
    const Hy41EngramDfly2StreamingDesc& desc) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>(default_engram_gather_threads());
    }
    impl_->submit_dfly2_streaming(
        tables, lookup_table, anchor_token_ids, start_positions,
        prev_token_1_per_seq, prev_token_2_per_seq, desc);
}

void Hy41EngramPipeline::prefetch_anchor_tokens(
    const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
    std::span<const int32_t> lookup_table,
    std::span<const int32_t> anchor_token_ids,
    std::span<const int32_t> start_positions,
    std::span<const int32_t> prev_token_1_per_seq,
    std::span<const int32_t> prev_token_2_per_seq) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>(default_engram_gather_threads());
    }
    impl_->prefetch_anchor_tokens(
        tables, lookup_table, anchor_token_ids, start_positions,
        prev_token_1_per_seq, prev_token_2_per_seq);
}

void Hy41EngramPipeline::cancel_streaming() noexcept {
    if (impl_) {
        impl_->cancel_streaming();
    }
}

void Hy41EngramPipeline::wait_slot_host(size_t slot) {
    if (!impl_) {
        if (slot >= Hy41Config::kNumEngramLayers) {
            throw std::out_of_range("Hy41EngramPipeline::wait_slot_host: slot must be in [0, 3]");
        }
        return;
    }
    impl_->wait_slot_host(slot);
}

const uint16_t* Hy41EngramPipeline::slot_host_bf16(size_t slot) const noexcept {
    return impl_ ? impl_->slot_host_bf16(slot) : nullptr;
}

const uint8_t* Hy41EngramPipeline::slot_host_mask(size_t slot) const noexcept {
    return impl_ ? impl_->slot_host_mask(slot) : nullptr;
}

size_t Hy41EngramPipeline::slot_num_tokens(size_t slot) const noexcept {
    return impl_ ? impl_->slot_num_tokens(slot) : size_t{0};
}

bool Hy41EngramPipeline::slot_all_active(size_t slot) const noexcept {
    return impl_ ? impl_->slot_all_active(slot) : false;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
Hy41EngramSlotView Hy41EngramPipeline::wait_and_h2d_async(size_t slot,
                                                          cudaStream_t compute_stream,
                                                          cudaStream_t transfer_stream) {
    if (!impl_) {
        if (slot >= Hy41Config::kNumEngramLayers) {
            throw std::out_of_range(
                "Hy41EngramPipeline::wait_and_h2d_async: slot must be in [0, 3]");
        }
        return Hy41EngramSlotView{};
    }
    return impl_->wait_and_h2d_async(slot, compute_stream, transfer_stream);
}
#endif

// ============================================================================
// Workspace sizing, GPU forward launcher, and pure-CPU reference forward
// ============================================================================

size_t hy41_engram_workspace_bytes(size_t num_tokens) noexcept {
    if (num_tokens == 0) {
        return 0;
    }
    const size_t normed_bytes =
        align_up_bytes(num_tokens * Hy41Config::kEngramEmbedDim * sizeof(uint16_t),
                       kWorkspaceAlign);
    const size_t val_bytes =
        align_up_bytes(num_tokens * Hy41Config::kHiddenSize * sizeof(uint16_t),
                       kWorkspaceAlign);
    const size_t keys_bytes =
        align_up_bytes(num_tokens * Hy41Config::kHcFlatDim * sizeof(uint16_t),
                       kWorkspaceAlign);
    const size_t reduction_bytes =
        (num_tokens <= kEngramSplitDMaxTokens)
            ? align_up_bytes(num_tokens * kEngramSplitDTokenFloats * sizeof(float),
                             kWorkspaceAlign)
            : align_up_bytes(num_tokens * Hy41Config::kHcMult * sizeof(float),
                             kWorkspaceAlign);
    const size_t gemm_ws_bytes =
        (num_tokens >= static_cast<size_t>(kLtMinM)) ? kLtMaxWorkspaceBytes : size_t{0};
    return normed_bytes + val_bytes + keys_bytes + reduction_bytes + gemm_ws_bytes;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void launch_hy41_engram_forward(cublasHandle_t blas,
                                const Hy41EngramLayerWeights& w,
                                const __nv_bfloat16* gathered_bf16,
                                const uint8_t* ple_mask_dev,
                                __nv_bfloat16* hidden_streams_inout,
                                size_t num_tokens,
                                void* workspace,
                                size_t workspace_bytes,
                                cudaStream_t stream,
                                const Hy41EngramOptions& opts) {
    if (num_tokens == 0) {
        return;
    }
    if (num_tokens > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "launch_hy41_engram_forward: num_tokens exceeds int range");
    }
    if (gathered_bf16 == nullptr || hidden_streams_inout == nullptr) {
        throw std::invalid_argument(
            "launch_hy41_engram_forward: input/output device pointers must not be null");
    }
    if (w.lookup_per_head_norms_packed == nullptr ||
        w.value_proj_weight == nullptr ||
        w.key_proj_weights_packed == nullptr ||
        w.norm_key_weights_packed == nullptr ||
        w.norm_query_weights_packed == nullptr ||
        w.unified_pre_gamma == nullptr ||
        w.unified_per_hc_scales_packed == nullptr) {
        throw std::invalid_argument(
            "launch_hy41_engram_forward: required packed Engram layer weights are null");
    }

    const size_t required_bytes = hy41_engram_workspace_bytes(num_tokens);
    if (workspace == nullptr || workspace_bytes < required_bytes) {
        throw std::invalid_argument(
            "launch_hy41_engram_forward: workspace buffer is null or smaller than required");
    }

#if !defined(__CUDACC__)
    (void)blas;
    (void)ple_mask_dev;
    (void)stream;
    (void)opts;
    throw std::runtime_error(
        "launch_hy41_engram_forward requires compilation with a CUDA device compiler");
#else
    const size_t normed_bytes =
        align_up_bytes(num_tokens * Hy41Config::kEngramEmbedDim * sizeof(__nv_bfloat16),
                       kWorkspaceAlign);
    const size_t val_bytes =
        align_up_bytes(num_tokens * Hy41Config::kHiddenSize * sizeof(__nv_bfloat16),
                       kWorkspaceAlign);
    const size_t keys_bytes =
        align_up_bytes(num_tokens * Hy41Config::kHcFlatDim * sizeof(__nv_bfloat16),
                       kWorkspaceAlign);
    const bool use_split_d = (num_tokens <= kEngramSplitDMaxTokens);
    const size_t reduction_bytes =
        use_split_d
            ? align_up_bytes(num_tokens * kEngramSplitDTokenFloats * sizeof(float),
                             kWorkspaceAlign)
            : align_up_bytes(num_tokens * Hy41Config::kHcMult * sizeof(float),
                             kWorkspaceAlign);
    const size_t fixed_bytes = normed_bytes + val_bytes + keys_bytes + reduction_bytes;

    auto* ws_base = static_cast<std::byte*>(workspace);
    auto* normed_embed = reinterpret_cast<__nv_bfloat16*>(ws_base);

    // Fuse keys [12288, 1536] and value [3072, 1536] into a single [15360, 1536] GEMM for
    // ALL batch sizes T >= 1 whenever the two weight matrices are contiguous in VRAM.
    const bool fuse_kv_keys_first =
        (w.value_proj_weight ==
         w.key_proj_weights_packed + Hy41Config::kHcFlatDim * Hy41Config::kEngramEmbedDim);
    const bool fuse_kv_val_first =
        !fuse_kv_keys_first &&
        (w.key_proj_weights_packed ==
         w.value_proj_weight + Hy41Config::kHiddenSize * Hy41Config::kEngramEmbedDim);

    constexpr size_t kFusedKvStride = Hy41Config::kHcFlatDim + Hy41Config::kHiddenSize;
    __nv_bfloat16* val_raw = nullptr;
    __nv_bfloat16* keys_raw = nullptr;
    size_t key_row_stride = Hy41Config::kHcFlatDim;
    size_t val_row_stride = Hy41Config::kHiddenSize;
    if (fuse_kv_keys_first) {
        keys_raw = reinterpret_cast<__nv_bfloat16*>(ws_base + normed_bytes);
        val_raw = keys_raw + Hy41Config::kHcFlatDim;
        key_row_stride = kFusedKvStride;
        val_row_stride = kFusedKvStride;
    } else if (fuse_kv_val_first) {
        val_raw = reinterpret_cast<__nv_bfloat16*>(ws_base + normed_bytes);
        keys_raw = val_raw + Hy41Config::kHiddenSize;
        key_row_stride = kFusedKvStride;
        val_row_stride = kFusedKvStride;
    } else {
        val_raw = reinterpret_cast<__nv_bfloat16*>(ws_base + normed_bytes);
        keys_raw = reinterpret_cast<__nv_bfloat16*>(ws_base + normed_bytes + val_bytes);
    }

    auto* reduction_buf =
        reinterpret_cast<float*>(ws_base + normed_bytes + val_bytes + keys_bytes);
    const size_t gemm_ws_bytes =
        (workspace_bytes > fixed_bytes) ? (workspace_bytes - fixed_bytes) : size_t{0};
    void* gemm_ws = (gemm_ws_bytes > 0) ? static_cast<void*>(ws_base + fixed_bytes) : nullptr;

    // Step 1: Optional per-vector FP8 round-trip + per-head RMSNorm -> [T, 1536] BF16.
    const size_t total_warps = num_tokens * Hy41Config::kEngramTotalHeads;
    const unsigned warps_per_block = (num_tokens < 32u) ? 1u : 4u;
    const unsigned block_threads = warps_per_block * 32u;
    const unsigned grid_blocks =
        static_cast<unsigned>((total_warps + warps_per_block - 1u) / warps_per_block);

    if (opts.enable_fp8_round_trip) {
        launch_pdl_kernel_ex(hy41_engram_head_norm_kernel<true>,
                             dim3(grid_blocks),
                             dim3(block_threads),
                             stream,
                             gathered_bf16,
                             w.lookup_per_head_norms_packed,
                             ple_mask_dev,
                             normed_embed,
                             num_tokens,
                             opts.rms_eps);
    } else {
        launch_pdl_kernel_ex(hy41_engram_head_norm_kernel<false>,
                             dim3(grid_blocks),
                             dim3(block_threads),
                             stream,
                             gathered_bf16,
                             w.lookup_per_head_norms_packed,
                             ple_mask_dev,
                             normed_embed,
                             num_tokens,
                             opts.rms_eps);
    }

    // Step 2: Strict-FP32 BF16 GEMM projections for all 4 keys [T, 4*3072] and shared value [T, 3072].
    const int m = static_cast<int>(num_tokens);
    constexpr int kFusedKvDim = static_cast<int>(kFusedKvStride);
    if (fuse_kv_keys_first) {
        gemm_bf16_pdl(blas,
                      normed_embed,
                      w.key_proj_weights_packed,
                      keys_raw,
                      m,
                      kFusedKvDim,
                      static_cast<int>(Hy41Config::kEngramEmbedDim),
                      gemm_ws,
                      gemm_ws_bytes,
                      stream,
                      /*pdl_wait=*/true,
                      /*pdl_trigger=*/true);
    } else if (fuse_kv_val_first) {
        gemm_bf16_pdl(blas,
                      normed_embed,
                      w.value_proj_weight,
                      val_raw,
                      m,
                      kFusedKvDim,
                      static_cast<int>(Hy41Config::kEngramEmbedDim),
                      gemm_ws,
                      gemm_ws_bytes,
                      stream,
                      /*pdl_wait=*/true,
                      /*pdl_trigger=*/true);
    } else {
        gemm_bf16_pdl(blas,
                      normed_embed,
                      w.key_proj_weights_packed,
                      keys_raw,
                      m,
                      static_cast<int>(Hy41Config::kHcFlatDim),
                      static_cast<int>(Hy41Config::kEngramEmbedDim),
                      gemm_ws,
                      gemm_ws_bytes,
                      stream,
                      /*pdl_wait=*/true,
                      /*pdl_trigger=*/false);

        gemm_bf16_pdl(blas,
                      normed_embed,
                      w.value_proj_weight,
                      val_raw,
                      m,
                      static_cast<int>(Hy41Config::kHiddenSize),
                      static_cast<int>(Hy41Config::kEngramEmbedDim),
                      gemm_ws,
                      gemm_ws_bytes,
                      stream,
                      /*pdl_wait=*/false,
                      /*pdl_trigger=*/true);
    }

    // Step 3: Gate + value normalization + 4-stream residual addition.
    if (use_split_d) {
        const dim3 stage1_grid(static_cast<unsigned>(num_tokens),
                               static_cast<unsigned>(Hy41Config::kHcMult + 1u),
                               static_cast<unsigned>(kEngramSplitDChunks));
        launch_pdl_kernel_ex(hy41_engram_splitd_stage1_kernel,
                             stage1_grid,
                             dim3(32u),
                             stream,
                             keys_raw,
                             w.key_proj_biases_packed,
                             val_raw,
                             w.value_proj_bias,
                             hidden_streams_inout,
                             w.norm_key_weights_packed,
                             w.norm_query_weights_packed,
                             ple_mask_dev,
                             reduction_buf,
                             key_row_stride,
                             val_row_stride);

        const dim3 stage2_grid(static_cast<unsigned>(num_tokens),
                               static_cast<unsigned>(kEngramSplitDChunks));
        launch_pdl_kernel_ex(hy41_engram_splitd_stage2_kernel,
                             stage2_grid,
                             dim3(32u),
                             stream,
                             val_raw,
                             w.value_proj_bias,
                             w.unified_pre_gamma,
                             w.unified_per_hc_scales_packed,
                             reduction_buf,
                             ple_mask_dev,
                             hidden_streams_inout,
                             opts.rms_eps,
                             val_row_stride);
    } else {
        const dim3 gate_grid(static_cast<unsigned>(num_tokens),
                             static_cast<unsigned>(Hy41Config::kHcMult));
        launch_pdl_kernel_ex(hy41_engram_gate_vec_kernel,
                             gate_grid,
                             dim3(192u),
                             stream,
                             keys_raw,
                             w.key_proj_biases_packed,
                             hidden_streams_inout,
                             w.norm_key_weights_packed,
                             w.norm_query_weights_packed,
                             ple_mask_dev,
                             reduction_buf,
                             opts.rms_eps,
                             key_row_stride);

        launch_pdl_kernel_ex(hy41_engram_value_fuse_vec_kernel,
                             dim3(static_cast<unsigned>(num_tokens)),
                             dim3(192u),
                             stream,
                             val_raw,
                             w.value_proj_bias,
                             w.unified_pre_gamma,
                             w.unified_per_hc_scales_packed,
                             reduction_buf,
                             ple_mask_dev,
                             hidden_streams_inout,
                             opts.rms_eps,
                             val_row_stride);
    }
#endif
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void engram_forward_cpu(const Hy41EngramHostLayerWeights& w,
                        const uint16_t* gathered_bf16,
                        const uint8_t* ple_mask,
                        uint16_t* hidden_streams_inout,
                        size_t num_tokens,
                        const Hy41EngramOptions& opts) {
    if (num_tokens == 0) {
        return;
    }
    if (gathered_bf16 == nullptr || hidden_streams_inout == nullptr) {
        throw std::invalid_argument(
            "engram_forward_cpu: gathered_bf16 and hidden_streams_inout must not be null");
    }
    if (w.value_proj_weight == nullptr || w.unified_pre_gamma == nullptr) {
        throw std::invalid_argument(
            "engram_forward_cpu: value_proj_weight and unified_pre_gamma must not be null");
    }

    std::array<const uint16_t*, Hy41Config::kEngramTotalHeads> head_norms{};
    for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
        head_norms[h] = resolve_head_norm_ptr(w, h);
        if (head_norms[h] == nullptr) {
            throw std::invalid_argument(
                "engram_forward_cpu: missing lookup_per_head_norms weight");
        }
    }

    constexpr size_t kEmbedDim = Hy41Config::kEngramEmbedDim;
    constexpr size_t kHeadDim = Hy41Config::kEngramHeadDim;
    constexpr size_t kHidden = Hy41Config::kHiddenSize;
    constexpr size_t kHc = Hy41Config::kHcMult;

    std::array<const uint16_t*, kHc> key_weights{};
    std::array<const uint16_t*, kHc> key_biases{};
    std::array<const uint16_t*, kHc> norm_keys{};
    std::array<const uint16_t*, kHc> norm_queries{};
    std::array<const uint16_t*, kHc> hc_scales{};
    for (size_t c = 0; c < kHc; ++c) {
        key_weights[c] = resolve_stream_weight_ptr(
            w.key_proj_weights, w.key_proj_weights_packed, c, kHidden * kEmbedDim);
        key_biases[c] = resolve_stream_weight_ptr(
            w.key_proj_biases, w.key_proj_biases_packed, c, kHidden);
        norm_keys[c] = resolve_stream_weight_ptr(
            w.norm_key_weights, w.norm_key_weights_packed, c, kHidden);
        norm_queries[c] = resolve_stream_weight_ptr(
            w.norm_query_weights, w.norm_query_weights_packed, c, kHidden);
        hc_scales[c] = resolve_stream_weight_ptr(
            w.unified_per_hc_scales, w.unified_per_hc_scales_packed, c, kHidden);
        if (key_weights[c] == nullptr || norm_keys[c] == nullptr ||
            norm_queries[c] == nullptr || hc_scales[c] == nullptr) {
            throw std::invalid_argument(
                "engram_forward_cpu: missing per-stream Engram projection/norm/scale weight");
        }
    }

    std::vector<float> head_buf(kHeadDim);
    std::vector<float> normed_embed(kEmbedDim);
    std::vector<float> key_vec(kHidden);
    std::vector<float> val_vec(kHidden);
    std::vector<float> v_main(kHidden);

    for (size_t t = 0; t < num_tokens; ++t) {
        if (ple_mask != nullptr && ple_mask[t] == 0u) {
            continue;
        }

        // Step 1: Optional per-vector FP8 E4M3FN round-trip + per-head RMSNorm -> [1536] BF16.
        const uint16_t* tok_gathered = gathered_bf16 + t * kEmbedDim;
        for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
            const uint16_t* h_in = tok_gathered + h * kHeadDim;
            for (size_t i = 0; i < kHeadDim; ++i) {
                head_buf[i] = bf16_bits_to_f32(h_in[i]);
            }
            if (opts.enable_fp8_round_trip) {
                float amax = 0.0f;
                for (size_t i = 0; i < kHeadDim; ++i) {
                    amax = std::max(amax, std::abs(head_buf[i]));
                }
                const float scale = std::max(amax, kFp8MinScale) / kFp8E4M3Max;
                for (size_t i = 0; i < kHeadDim; ++i) {
                    const float clamped =
                        std::clamp(head_buf[i] / scale, -kFp8E4M3Max, kFp8E4M3Max);
                    const float dequant = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn_cpu(clamped));
                    head_buf[i] = round_bf16_f32(dequant * scale);
                }
            }

            float sum_sq = 0.0f;
            for (size_t i = 0; i < kHeadDim; ++i) {
                sum_sq += head_buf[i] * head_buf[i];
            }
            const float inv_rms =
                1.0f / std::sqrt(sum_sq / static_cast<float>(kHeadDim) + opts.rms_eps);
            const uint16_t* h_norm_w = head_norms[h];
            for (size_t i = 0; i < kHeadDim; ++i) {
                const float val = head_buf[i] * inv_rms * bf16_bits_to_f32(h_norm_w[i]);
                normed_embed[h * kHeadDim + i] = round_bf16_f32(val);
            }
        }

        // Step 2 & 3A: Key projections + key/query RMSNorm + gated sigmoid alpha[c].
        uint16_t* x_tok = hidden_streams_inout + t * Hy41Config::kHcFlatDim;
        std::array<float, kHc> alphas{};

        for (size_t c = 0; c < kHc; ++c) {
            const uint16_t* kw_mat = key_weights[c];
            const uint16_t* kb = key_biases[c];
            const uint16_t* x_stream = x_tok + c * kHidden;

            float sum_k2 = 0.0f;
            float sum_q2 = 0.0f;
            for (size_t d = 0; d < kHidden; ++d) {
                const uint16_t* kw_row = kw_mat + d * kEmbedDim;
                float acc = 0.0f;
                for (size_t k = 0; k < kEmbedDim; ++k) {
                    acc += normed_embed[k] * bf16_bits_to_f32(kw_row[k]);
                }
                float k_val = round_bf16_f32(acc);
                if (kb != nullptr) {
                    k_val += bf16_bits_to_f32(kb[d]);
                }
                key_vec[d] = k_val;
                sum_k2 += k_val * k_val;

                const float q_val = bf16_bits_to_f32(x_stream[d]);
                sum_q2 += q_val * q_val;
            }

            const float inv_rms_k =
                1.0f / std::sqrt(sum_k2 / static_cast<float>(kHidden) + opts.rms_eps);
            const float inv_rms_q =
                1.0f / std::sqrt(sum_q2 / static_cast<float>(kHidden) + opts.rms_eps);

            float dot = 0.0f;
            const uint16_t* nk_w = norm_keys[c];
            const uint16_t* nq_w = norm_queries[c];
            for (size_t d = 0; d < kHidden; ++d) {
                const float nk = key_vec[d] * inv_rms_k * bf16_bits_to_f32(nk_w[d]);
                const float nq =
                    bf16_bits_to_f32(x_stream[d]) * inv_rms_q * bf16_bits_to_f32(nq_w[d]);
                dot += nk * nq;
            }

            const float s = dot * kInvSqrtHiddenSize;
            const float sign_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float g = sign_s * std::sqrt(std::max(std::abs(s), kGateAbsMin));
            alphas[c] = sigmoid_f32(g);
        }

        // Step 2 & 3B: Value projection + unweighted RMSNorm + pre_gamma + residual add.
        float sum_v2 = 0.0f;
        for (size_t d = 0; d < kHidden; ++d) {
            const uint16_t* vw_row = w.value_proj_weight + d * kEmbedDim;
            float acc = 0.0f;
            for (size_t k = 0; k < kEmbedDim; ++k) {
                acc += normed_embed[k] * bf16_bits_to_f32(vw_row[k]);
            }
            float v_val = round_bf16_f32(acc);
            if (w.value_proj_bias != nullptr) {
                v_val += bf16_bits_to_f32(w.value_proj_bias[d]);
            }
            val_vec[d] = v_val;
            sum_v2 += v_val * v_val;
        }

        const float inv_rms_v =
            1.0f / std::sqrt(sum_v2 / static_cast<float>(kHidden) + opts.rms_eps);
        for (size_t d = 0; d < kHidden; ++d) {
            v_main[d] = bf16_bits_to_f32(w.unified_pre_gamma[d]) * (val_vec[d] * inv_rms_v);
        }

        for (size_t c = 0; c < kHc; ++c) {
            uint16_t* x_stream = x_tok + c * kHidden;
            const uint16_t* sc = hc_scales[c];
            const float alpha_c = alphas[c];
            for (size_t d = 0; d < kHidden; ++d) {
                const float x_old = bf16_bits_to_f32(x_stream[d]);
                const float s_cd = bf16_bits_to_f32(sc[d]);
                const float x_new = x_old + (alpha_c + s_cd) * v_main[d];
                x_stream[d] = f32_to_bf16_bits(x_new);
            }
        }
    }
}

} // namespace q4::engine::hy41
