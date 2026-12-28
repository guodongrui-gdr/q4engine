#include "ple.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define Q4_PLE_X86_SIMD 1
#else
#define Q4_PLE_X86_SIMD 0
#endif

namespace q4 {
namespace {
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr char prefix[] = "model.language_model.layers.1.ple.ple_embedding.";

// The index binds offsets, types and shapes. Also bind the four small payloads
// controlling row selection and dequantization without scanning any table.
template <class T, size_t N>
void load(const Model& model, const char* suffix, std::span<T, N> dest,
          std::string_view dtype, std::string_view digest) {
    std::string name = std::string(prefix) + suffix;
    const auto& t = model.at(name);
    if (t.dtype != dtype || t.shape != std::vector<size_t>{N} || t.bytes != dest.size_bytes())
        throw std::runtime_error("unexpected PLE constant layout: " + name);
    auto raw = std::as_writable_bytes(dest);
    model.read(name, 0, raw);
    if (sha256(raw) != digest)
        throw std::runtime_error("changed PLE constant: " + name);
}

inline void validate_token(int64_t x) {
    if (static_cast<uint64_t>(x) >= static_cast<uint64_t>(Shape::vocab))
        throw std::out_of_range("token outside Qwen4 vocabulary");
}

__extension__ using u128 = unsigned __int128;

#if Q4_PLE_X86_SIMD
inline bool cpu_has_avx2() noexcept {
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return supported;
}

inline bool cpu_has_bmi2() noexcept {
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("bmi2") != 0;
    }();
    return supported;
}

__attribute__((target("avx2")))
inline void copy_row_128_avx2_inline(uint8_t* __restrict__ dst,
                                     const uint8_t* __restrict__ src) noexcept {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 0));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 96));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 64), v2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 96), v3);
}

__attribute__((target("avx2")))
void copy_row_128_avx2(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src) noexcept {
    copy_row_128_avx2_inline(dst, src);
}
#endif

inline void copy_row_128(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src) noexcept {
#if Q4_PLE_X86_SIMD
    if (cpu_has_avx2()) {
        copy_row_128_avx2(dst, src);
        return;
    }
#endif
    std::memcpy(dst, src, PleTable::width);
}

inline void prefetch_read(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 1);
#else
    (void)p;
#endif
}

template <class HM>
inline int64_t fast_head_id_gt1(uint64_t u, uint64_t neg_mask, const HM& hm) noexcept {
    const uint64_t t = static_cast<uint64_t>((static_cast<u128>(u) * hm.m_lo) >> 64);
    const uint64_t q = (t + ((u - t) >> 1)) >> hm.shift;
    uint64_t r = u - q * hm.d;
    r += (hm.neg_bias & neg_mask);
    if (r >= hm.d) r -= hm.d;
    return static_cast<int64_t>(hm.offset) + static_cast<int64_t>(r);
}

template <class HM>
inline int64_t fast_head_id_any(uint64_t u, uint64_t neg_mask, const HM& hm) noexcept {
    if (hm.d == 1) [[unlikely]] return static_cast<int64_t>(hm.offset);
    return fast_head_id_gt1(u, neg_mask, hm);
}

#if Q4_PLE_X86_SIMD
// 按字段连续存放的向量，便于 AVX2 每次并行计算 4 个头的有符号欧氏取模
// Valid whenever every head divisor satisfies 2^20 <= d < 2^24.
struct alignas(32) HeadModVec {
    double inv_d[PleTable::heads];
    uint64_t d[PleTable::heads];
    int64_t bias_minus_d[PleTable::heads];
    int64_t offset[PleTable::heads];
};

__attribute__((target("avx2")))
inline __m256i avx2_mod4_euclid(__m256i u,
                                __m256d inv_d,
                                __m256i d,
                                __m256i bias_minus_d,
                                __m256i offset) noexcept {
    const __m256d two52 = _mm256_set1_pd(4503599627370496.0);
    const __m256i two52_bits = _mm256_set1_epi64x(0x4330000000000000LL);
    const __m256i lo26_mask = _mm256_set1_epi64x(0x03FFFFFFLL);
    const __m256i zero = _mm256_setzero_si256();

    // Step 1: reduce u_hi = u >> 26 (< 2^38 < 2^52).
    const __m256i u_hi = _mm256_srli_epi64(u, 26);
    const __m256d u_hi_d = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(u_hi, two52_bits)), two52);
    const __m256d q0_d = _mm256_mul_pd(u_hi_d, inv_d);
    const __m256i q0 = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(q0_d, two52)), two52_bits);
    __m256i r0 = _mm256_sub_epi64(u_hi, _mm256_mul_epu32(q0, d));
    r0 = _mm256_add_epi64(r0, _mm256_and_si256(_mm256_cmpgt_epi64(zero, r0), d));

    // Step 2: combine s1 = (r0 << 26) | (u & 0x03FFFFFF) (< d * 2^26 < 2^50 < 2^52).
    const __m256i s1 = _mm256_or_si256(_mm256_slli_epi64(r0, 26), _mm256_and_si256(u, lo26_mask));
    const __m256d s1_d = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(s1, two52_bits)), two52);
    const __m256d q1_d = _mm256_mul_pd(s1_d, inv_d);
    const __m256i q1 = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(q1_d, two52)), two52_bits);
    __m256i r1 = _mm256_sub_epi64(s1, _mm256_mul_epu32(q1, d));
    r1 = _mm256_add_epi64(r1, _mm256_and_si256(_mm256_cmpgt_epi64(zero, r1), d));

    // Step 3: apply (-2^63 mod d) bias and wrap into [0, d - 1], then add head offset.
    __m256i r = _mm256_add_epi64(r1, bias_minus_d);
    r = _mm256_add_epi64(r, _mm256_and_si256(_mm256_cmpgt_epi64(zero, r), d));
    return _mm256_add_epi64(r, offset);
}

__attribute__((target("avx2")))
PleTable::History compute_ids_avx2(std::span<const int64_t> tokens,
                                   int64_t* __restrict__ dst,
                                   PleTable::History prior,
                                   const std::array<uint64_t, 3>& multipliers,
                                   const HeadModVec& hv) {
    const auto [a, b, c] = multipliers;
    const __m256i sign_flip = _mm256_set1_epi64x(static_cast<int64_t>(1ULL << 63));

    const __m256d inv0 = _mm256_load_pd(hv.inv_d + 0);
    const __m256d inv1 = _mm256_load_pd(hv.inv_d + 4);
    const __m256d inv2 = _mm256_load_pd(hv.inv_d + 8);
    const __m256d inv3 = _mm256_load_pd(hv.inv_d + 12);

    const __m256i d0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.d + 0));
    const __m256i d1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.d + 4));
    const __m256i d2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.d + 8));
    const __m256i d3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.d + 12));

    const __m256i bd0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.bias_minus_d + 0));
    const __m256i bd1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.bias_minus_d + 4));
    const __m256i bd2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.bias_minus_d + 8));
    const __m256i bd3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.bias_minus_d + 12));

    const __m256i off0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.offset + 0));
    const __m256i off1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.offset + 4));
    const __m256i off2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.offset + 8));
    const __m256i off3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.offset + 12));

    for (int64_t x : tokens) {
        validate_token(x);
        const uint64_t pair =
            static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prior[1]) * b;
        const int64_t older = (prior[1] == PleTable::eos) ? PleTable::eos : prior[0];
        const uint64_t triple = pair ^ static_cast<uint64_t>(older) * c;

        const __m256i u_pair = _mm256_xor_si256(_mm256_set1_epi64x(std::bit_cast<int64_t>(pair)), sign_flip);
        const __m256i u_triple = _mm256_xor_si256(_mm256_set1_epi64x(std::bit_cast<int64_t>(triple)), sign_flip);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0),
                            avx2_mod4_euclid(u_pair, inv0, d0, bd0, off0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4),
                            avx2_mod4_euclid(u_pair, inv1, d1, bd1, off1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8),
                            avx2_mod4_euclid(u_triple, inv2, d2, bd2, off2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 12),
                            avx2_mod4_euclid(u_triple, inv3, d3, bd3, off3));
        dst += PleTable::heads;
        prior = {prior[1], x};
    }
    return prior;
}

template <class HM>
__attribute__((target("bmi2")))
PleTable::History compute_ids_gt1_bmi2(std::span<const int64_t> tokens,
                                       int64_t* __restrict__ dst,
                                       PleTable::History prior,
                                       const std::array<uint64_t, 3>& multipliers,
                                       const HM* __restrict__ hm) {
    const auto [a, b, c] = multipliers;
    for (int64_t x : tokens) {
        validate_token(x);
        const uint64_t pair =
            static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prior[1]) * b;
        const int64_t older = (prior[1] == PleTable::eos) ? PleTable::eos : prior[0];
        const uint64_t triple = pair ^ static_cast<uint64_t>(older) * c;
        const uint64_t neg_pair = static_cast<uint64_t>(std::bit_cast<int64_t>(pair) >> 63);
        const uint64_t neg_triple = static_cast<uint64_t>(std::bit_cast<int64_t>(triple) >> 63);
        for (size_t h = 0; h < PleTable::heads / 2; ++h) {
            dst[h] = fast_head_id_gt1(pair, neg_pair, hm[h]);
        }
        for (size_t h = PleTable::heads / 2; h < PleTable::heads; ++h) {
            dst[h] = fast_head_id_gt1(triple, neg_triple, hm[h]);
        }
        dst += PleTable::heads;
        prior = {prior[1], x};
    }
    return prior;
}
#endif

template <class HM>
HM make_head_mod(int64_t divisor, int64_t offset) {
    HM hm{};
    if (divisor <= 0) {
        throw std::runtime_error("PLE head divisor must be positive");
    }
    if (offset < 0 || static_cast<uint64_t>(offset) > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("PLE head offset out of u32 range");
    }
    const uint64_t d = static_cast<uint64_t>(divisor);
    hm.d = d;
    hm.offset = static_cast<uint32_t>(offset);
    if (d == 1) {
        return hm;
    }
    // Hacker's Delight unsigned magic multiplier for arbitrary d in [2, 2^63 - 1]:
    // l = ceil(log2(d)) in [1, 63], m_hi = ceil(2^(64+l) / d) = 2^64 + m_lo.
    const int l = std::bit_width(d - 1);
    const u128 pow2 = static_cast<u128>(1) << (64 + l);
    const u128 m_hi = (pow2 + d - 1) / d;
    hm.m_lo = static_cast<uint64_t>(m_hi); // low 64 bits (m_hi - 2^64)
    hm.shift = static_cast<int32_t>(l - 1);
    const uint64_t two64_mod_d =
        static_cast<uint64_t>((static_cast<u128>(1) << 64) % d);
    hm.neg_bias = (two64_mod_d == 0) ? 0 : (d - two64_mod_d);
    // Sanity-verify exactness against signed remainder on critical boundaries.
    const std::array<int64_t, 11> probes = {
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::min() + 1,
        -divisor - 1, -divisor, -divisor + 1, -1, 0, 1, divisor - 1, divisor,
        std::numeric_limits<int64_t>::max(),
    };
    for (int64_t k : probes) {
        const int64_t r = k % divisor;
        const int64_t expected = offset + (r < 0 ? r + divisor : r);
        const uint64_t neg_mask = static_cast<uint64_t>(k >> 63);
        if (fast_head_id_gt1(static_cast<uint64_t>(k), neg_mask, hm) != expected) {
            throw std::runtime_error("PLE fast divider verification failed");
        }
    }
    return hm;
}

struct ReadEntry {
    uint32_t row;
    uint32_t slot;
};

struct MissJob {
    uint32_t row;
    uint32_t begin; // index into head-bucketed ReadEntry array
    uint32_t end;   // exclusive index (end - begin >= 1)
};

inline void insertion_sort_reads(ReadEntry* data, size_t n) noexcept {
    for (size_t i = 1; i < n; ++i) {
        const ReadEntry key = data[i];
        size_t j = i;
        while (j > 0 && data[j - 1].row > key.row) {
            data[j] = data[j - 1];
            --j;
        }
        data[j] = key;
    }
}

// Split tag/data 4-way set-associative row cache for immutable read-only PLE rows.
// - 16384 sets x 4 ways = 65536 rows (~8.25 MiB host RAM, L3-resident, zero VRAM)
// - tags_: 16384 x 16 B = 256 KiB (L2-resident; cold misses never pull 128B payloads)
// - data_: 65536 x 128 B = 8.0 MiB (64B-aligned for AVX2 copies)
// - Eliminates conflict thrashing up through T=2048 prefill batches while keeping
//   host memory at ~0.04% of the 20.48 GB PLE table.
// - Batch reader-writer lock: 1 atomic acquire/release per lookup batch (ZERO per-row
//   atomics), wait-free non-blocking try-locks so concurrent callers never stall.
class RowCache {
public:
    static constexpr size_t kSets = 16384;
    static constexpr size_t kWays = 4;
    static constexpr size_t kSlots = kSets * kWays;
    static constexpr uint32_t kWriterBit = 1u << 31;
    static constexpr uint32_t kEmptyRow = UINT32_MAX;

    struct alignas(16) TagSet {
        uint32_t row[kWays];
    };
    struct alignas(64) RowBytes {
        uint8_t bytes[PleTable::width];
    };
    static_assert(sizeof(TagSet) == 16);
    static_assert(sizeof(RowBytes) == PleTable::width);

    RowCache() : tags_(kSets, TagSet{{kEmptyRow, kEmptyRow, kEmptyRow, kEmptyRow}}), data_(kSlots) {}

    static inline uint32_t set_of(uint32_t row) noexcept {
        return (row * 2654435761u) >> (32 - 14);
    }

    static inline int find_way(const TagSet& ts, uint32_t row) noexcept {
#if Q4_PLE_X86_SIMD
        const __m128i tags = _mm_load_si128(reinterpret_cast<const __m128i*>(ts.row));
        const __m128i cmp = _mm_cmpeq_epi32(tags, _mm_set1_epi32(static_cast<int>(row)));
        const int mask = _mm_movemask_epi8(cmp);
        return (mask != 0) ? (__builtin_ctz(static_cast<unsigned>(mask)) >> 2) : -1;
#else
        for (size_t w = 0; w < kWays; ++w) {
            if (ts.row[w] == row) return static_cast<int>(w);
        }
        return -1;
#endif
    }

    // Non-blocking shared read batch guard (zero per-row atomics while held).
    class ReadGuard {
    public:
        explicit ReadGuard(const RowCache& cache) noexcept : cache_(cache) {
            uint32_t cur = cache_.rw_state_.load(std::memory_order_relaxed);
            while ((cur & kWriterBit) == 0u) {
                if (cache_.rw_state_.compare_exchange_weak(
                        cur, cur + 1u,
                        std::memory_order_acquire, std::memory_order_relaxed)) {
                    locked_ = true;
                    return;
                }
            }
        }
        ~ReadGuard() noexcept { release(); }
        ReadGuard(const ReadGuard&) = delete;
        ReadGuard& operator=(const ReadGuard&) = delete;

        bool active() const noexcept { return locked_; }

        void release() noexcept {
            if (locked_) {
                cache_.rw_state_.fetch_sub(1u, std::memory_order_release);
                locked_ = false;
            }
        }

        // Prefetch the L2-resident tag line (avoids pulling cold 128B payloads).
        inline void prefetch_tag(uint32_t row) const noexcept {
            prefetch_read(&cache_.tags_[set_of(row)]);
        }

        // Prefetch tag line and the first way's 128B row lines to hide L3 latency on hits.
        inline void prefetch_row(uint32_t row) const noexcept {
            const uint32_t s = set_of(row);
            prefetch_read(&cache_.tags_[s]);
            const uint8_t* p = cache_.data_[static_cast<size_t>(s) * kWays].bytes;
            prefetch_read(p);
            prefetch_read(p + 64);
        }

        // Return cached 128B row pointer and unique slot index in [0, kSlots),
        // or nullptr on miss.
        inline const uint8_t* find(uint32_t row, uint32_t* slot_idx_out = nullptr) const noexcept {
            const uint32_t s = set_of(row);
            const int way = find_way(cache_.tags_[s], row);
            if (way < 0) return nullptr;
            const size_t slot = static_cast<size_t>(s) * kWays + static_cast<size_t>(way);
            if (slot_idx_out) *slot_idx_out = static_cast<uint32_t>(slot);
            return cache_.data_[slot].bytes;
        }

        inline bool read(uint32_t row, uint8_t* dst) const noexcept {
            const uint8_t* src = find(row);
            if (!src) return false;
            copy_row_128(dst, src);
            return true;
        }

    private:
        const RowCache& cache_;
        bool locked_{false};
    };

    // Non-blocking exclusive write batch guard (skips caching if contended).
    class WriteGuard {
    public:
        explicit WriteGuard(const RowCache& cache) noexcept : cache_(cache) {
            uint32_t expected = 0u;
            locked_ = cache_.rw_state_.compare_exchange_strong(
                expected, kWriterBit,
                std::memory_order_acquire, std::memory_order_relaxed);
        }
        ~WriteGuard() noexcept {
            if (locked_) {
                cache_.rw_state_.store(0u, std::memory_order_release);
            }
        }
        WriteGuard(const WriteGuard&) = delete;
        WriteGuard& operator=(const WriteGuard&) = delete;

        bool active() const noexcept { return locked_; }

        inline void insert(uint32_t row, const uint8_t* src) const noexcept {
            const uint32_t s = set_of(row);
            TagSet& ts = cache_.tags_[s];
            if (find_way(ts, row) >= 0) return;
            size_t way = kWays;
            for (size_t w = 0; w < kWays; ++w) {
                if (ts.row[w] == kEmptyRow) {
                    way = w;
                    break;
                }
            }
            if (way == kWays) {
                // Deterministic pseudo-random/clock replacement across 4 ways.
                way = (cache_.evict_clock_++ ^ row) & (kWays - 1u);
            }
            copy_row_128(cache_.data_[static_cast<size_t>(s) * kWays + way].bytes, src);
            ts.row[way] = row;
        }

#if Q4_PLE_X86_SIMD
        __attribute__((target("avx2")))
        void insert_batch_avx2(const uint32_t* rows,
                               const uint8_t* const* srcs,
                               size_t count) const noexcept {
            for (size_t i = 0; i < count; ++i) {
                const uint32_t row = rows[i];
                const uint32_t s = set_of(row);
                TagSet& ts = cache_.tags_[s];
                if (find_way(ts, row) >= 0) continue;
                size_t way = kWays;
                for (size_t w = 0; w < kWays; ++w) {
                    if (ts.row[w] == kEmptyRow) {
                        way = w;
                        break;
                    }
                }
                if (way == kWays) {
                    way = (cache_.evict_clock_++ ^ row) & (kWays - 1u);
                }
                copy_row_128_avx2_inline(
                    cache_.data_[static_cast<size_t>(s) * kWays + way].bytes, srcs[i]);
                ts.row[way] = row;
            }
        }
#endif

    private:
        const RowCache& cache_;
        bool locked_{false};
    };

private:
    mutable std::atomic<uint32_t> rw_state_{0};
    mutable uint32_t evict_clock_{0};
    mutable std::vector<TagSet> tags_;
    mutable std::vector<RowBytes> data_;
};

// Lightweight lazy-initialized worker pool owned per PleTable instance.
// Zero background threads are spawned unless a medium/large cold-miss batch arrives,
// and all threads join cleanly in ~PleTable().
class ColdReadPool {
public:
    static constexpr size_t kMinMissesForParallel = 48;

    ColdReadPool() = default;
    ~ColdReadPool() { shutdown(); }

    ColdReadPool(const ColdReadPool&) = delete;
    ColdReadPool& operator=(const ColdReadPool&) = delete;

    template <class Fn>
    bool try_parallel_for(size_t count, Fn&& fn) {
        if (count < kMinMissesForParallel) return false;
        std::unique_lock<std::mutex> run_lock(run_mu_, std::try_to_lock);
        if (!run_lock.owns_lock()) {
            // Another thread is already driving the pool; execute directly on caller.
            return false;
        }
        ensure_started();
        if (workers_.empty()) return false;

        const size_t active_workers = std::min(workers_.size(), std::max<size_t>(1u, count / 16u));
        if (active_workers == 0) return false;

        using FnT = std::remove_reference_t<Fn>;
        job_count_ = count;
        job_next_.store(0, std::memory_order_relaxed);
        job_ctx_ = &fn;
        job_fn_ = [](void* ctx, size_t idx) { (*static_cast<FnT*>(ctx))(idx); };
        first_err_ = nullptr;
        remaining_.store(active_workers, std::memory_order_release);

        {
            std::lock_guard<std::mutex> lk(mu_);
            active_workers_ = active_workers;
            ++generation_;
        }
        cv_.notify_all();

        // Caller participates as thread 0 to minimize wakeup latency.
        run_slice();

        // Wait for active workers to finish this generation.
        {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        job_fn_ = nullptr;
        job_ctx_ = nullptr;
        if (first_err_) {
            std::exception_ptr err = first_err_;
            first_err_ = nullptr;
            std::rethrow_exception(err);
        }
        return true;
    }

private:
    void ensure_started() {
        if (started_) return;
        started_ = true;
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_workers = (hw > 1) ? std::min<size_t>(7u, hw - 1u) : 0u;
        workers_.reserve(n_workers);
        for (size_t i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    void run_slice() {
        constexpr size_t kChunk = 8;
        try {
            for (;;) {
                const size_t start = job_next_.fetch_add(kChunk, std::memory_order_relaxed);
                if (start >= job_count_) break;
                const size_t end = std::min(start + kChunk, job_count_);
                for (size_t i = start; i < end; ++i) {
                    job_fn_(job_ctx_, i);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!first_err_) first_err_ = std::current_exception();
        }
    }

    void worker_loop(size_t worker_idx) {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
                if (worker_idx >= active_workers_) continue;
            }
            run_slice();
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_one();
            }
        }
    }

    void shutdown() {
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        started_ = false;
    }

    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::mutex err_mu_;

    std::vector<std::thread> workers_;
    bool started_{false};
    bool stop_{false};
    uint64_t generation_{0};
    size_t active_workers_{0};
    size_t job_count_{0};
    std::atomic<size_t> job_next_{0};
    std::atomic<size_t> remaining_{0};
    void (*job_fn_)(void*, size_t){nullptr};
    void* job_ctx_{nullptr};
    std::exception_ptr first_err_{};
};

#if Q4_PLE_X86_SIMD
__attribute__((target("avx2")))
bool check_head_mod_group_avx2(const HeadModVec& hv,
                               const std::array<int64_t, PleTable::heads>& sizes,
                               const std::array<int64_t, PleTable::heads>& offsets,
                               size_t g,
                               int64_t k) noexcept {
    const __m256i sign_flip = _mm256_set1_epi64x(static_cast<int64_t>(1ULL << 63));
    const size_t base = g * 4;
    const __m256i u = _mm256_xor_si256(_mm256_set1_epi64x(k), sign_flip);
    const __m256i got_v = avx2_mod4_euclid(
        u,
        _mm256_load_pd(hv.inv_d + base),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.d + base)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.bias_minus_d + base)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(hv.offset + base)));
    alignas(32) int64_t got[4]{};
    _mm256_store_si256(reinterpret_cast<__m256i*>(got), got_v);
    for (size_t lane = 0; lane < 4; ++lane) {
        const int64_t d = sizes[base + lane];
        const int64_t r = k % d;
        const int64_t expected = offsets[base + lane] + (r < 0 ? r + d : r);
        if (got[lane] != expected) return false;
    }
    return true;
}

__attribute__((target("avx2")))
bool verify_head_mod_vec_avx2(const HeadModVec& hv,
                              const std::array<int64_t, PleTable::heads>& sizes,
                              const std::array<int64_t, PleTable::heads>& offsets) noexcept {
    constexpr std::array<int64_t, 8> fixed_probes = {
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::min() + 1,
        -1, 0, 1,
        std::numeric_limits<int64_t>::max() - 1,
        std::numeric_limits<int64_t>::max(),
        static_cast<int64_t>(0x5555555555555555LL),
    };
    for (size_t g = 0; g < PleTable::heads / 4; ++g) {
        for (int64_t k : fixed_probes) {
            if (!check_head_mod_group_avx2(hv, sizes, offsets, g, k)) return false;
        }
        // Probe near multiples of each divisor in group.
        for (size_t lane = 0; lane < 4; ++lane) {
            const int64_t d = sizes[g * 4 + lane];
            for (int64_t k : {-d - 1, -d, -d + 1, d - 1, d, d + 1,
                              d / 2, d / 2 + 1, -d / 2, -d / 2 - 1}) {
                if (!check_head_mod_group_avx2(hv, sizes, offsets, g, k)) return false;
            }
        }
        // Deterministic pseudo-random 64-bit signed probes.
        uint64_t rng = 0x9e3779b97f4a7c15ULL ^ g;
        for (int p = 0; p < 128; ++p) {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if (!check_head_mod_group_avx2(hv, sizes, offsets, g, std::bit_cast<int64_t>(rng))) {
                return false;
            }
        }
    }
    return true;
}

__attribute__((target("avx2")))
void copy_miss_dups_avx2(uint8_t* __restrict__ raw_base,
                         const uint8_t* __restrict__ first_dst,
                         const ReadEntry* __restrict__ entries,
                         uint32_t begin,
                         uint32_t end) noexcept {
    for (uint32_t k = begin + 1; k < end; ++k) {
        copy_row_128_avx2_inline(raw_base + static_cast<size_t>(entries[k].slot) * PleTable::width,
                                 first_dst);
    }
}

__attribute__((target("avx2")))
size_t sort_and_probe_buckets_avx2(const RowCache::ReadGuard& rg,
                                   ReadEntry* __restrict__ buckets,
                                   size_t num_tokens,
                                   size_t bucket_stride,
                                   uint8_t* __restrict__ raw_base,
                                   MissJob* __restrict__ misses,
                                   size_t& miss_count) noexcept {
    size_t distinct_count = 0;

    for (size_t h = 0; h < PleTable::heads; ++h) {
        const uint32_t b_off = static_cast<uint32_t>(h * bucket_stride);
        ReadEntry* const b = buckets + b_off;

        if (num_tokens == 2) {
            if (b[0].row > b[1].row) std::swap(b[0], b[1]);
        } else if (num_tokens <= 32) {
            insertion_sort_reads(b, num_tokens);
        } else {
            std::sort(b, b + num_tokens, [](const ReadEntry& a, const ReadEntry& c) {
                return a.row < c.row;
            });
        }

        const size_t pre_init = std::min<size_t>(4u, num_tokens);
        for (size_t p = 0; p < pre_init; ++p) rg.prefetch_row(b[p].row);

        size_t i = 0;
        while (i < num_tokens) {
            const uint32_t row = b[i].row;
            size_t j = i + 1;
            while (j < num_tokens && b[j].row == row) {
                ++j;
            }
            if (j + 3 < num_tokens) {
                rg.prefetch_row(b[j + 3].row);
            }

            ++distinct_count;
            if (const uint8_t* src = rg.find(row)) {
                for (size_t k = i; k < j; ++k) {
                    copy_row_128_avx2_inline(
                        raw_base + static_cast<size_t>(b[k].slot) * PleTable::width, src);
                }
            } else {
                misses[miss_count++] = {
                    row,
                    b_off + static_cast<uint32_t>(i),
                    b_off + static_cast<uint32_t>(j),
                };
            }
            i = j;
        }
    }
    return distinct_count;
}

__attribute__((target("avx2")))
size_t linear_probe_tokens_avx2(const RowCache::ReadGuard& rg,
                                std::span<const int64_t> indices,
                                const std::array<int64_t, PleTable::heads>& offsets,
                                const std::array<int64_t, PleTable::heads>& sizes,
                                size_t num_tokens,
                                uint8_t* __restrict__ raw_base,
                                uint64_t* __restrict__ seen_bits,
                                std::vector<ReadEntry>& misses_out,
                                size_t& distinct_hits_out) {
    constexpr size_t kBitWords = RowCache::kSlots / 64;
    std::memset(seen_bits, 0, kBitWords * sizeof(uint64_t));

    size_t distinct_hits = 0;
    misses_out.clear();

    for (size_t t = 0; t < num_tokens; ++t) {
        const size_t base = t * PleTable::heads;
        uint32_t rows[PleTable::heads];
        // Validate all 16 IDs for this token and prefetch first half's tags+data.
        for (size_t h = 0; h < PleTable::heads; ++h) {
            const int64_t id = indices[base + h];
            if (static_cast<uint64_t>(id) - static_cast<uint64_t>(offsets[h])
                >= static_cast<uint64_t>(sizes[h]))
                throw std::out_of_range("wrong PLE head, row or padding");
            rows[h] = static_cast<uint32_t>(id);
        }
        for (size_t h = 0; h < 8; ++h) {
            rg.prefetch_row(rows[h]);
        }
        uint8_t* dst = raw_base + base * PleTable::width;
        for (size_t h = 0; h < PleTable::heads; ++h) {
            if (h + 8 < PleTable::heads) {
                rg.prefetch_row(rows[h + 8]);
            }
            uint32_t slot_idx = 0;
            if (const uint8_t* src = rg.find(rows[h], &slot_idx)) {
                // 100% sequential 128B store to raw_base.
                copy_row_128_avx2_inline(dst, src);
                const size_t w = slot_idx >> 6;
                const uint64_t bit = uint64_t(1) << (slot_idx & 63u);
                const uint64_t prev = seen_bits[w];
                if ((prev & bit) == 0u) {
                    seen_bits[w] = prev | bit;
                    ++distinct_hits;
                }
            } else {
                misses_out.push_back({rows[h], static_cast<uint32_t>(base + h)});
            }
            dst += PleTable::width;
        }
    }

    distinct_hits_out = distinct_hits;
    return misses_out.size();
}

__attribute__((target("avx2")))
size_t lookup_single_token_avx2(const RowCache::ReadGuard& rg,
                                const std::array<uint32_t, PleTable::heads>& rows,
                                uint8_t* __restrict__ raw_base,
                                std::array<uint8_t, PleTable::heads>& miss_heads) noexcept {
    // Single pass with tag+data prefetch 4 ahead and inlined AVX2 128B row copies.
    for (size_t p = 0; p < 4; ++p) rg.prefetch_row(rows[p]);
    size_t miss_count = 0;
    for (size_t h = 0; h < PleTable::heads; ++h) {
        if (h + 4 < PleTable::heads) rg.prefetch_row(rows[h + 4]);
        if (const uint8_t* src = rg.find(rows[h])) {
            copy_row_128_avx2_inline(raw_base + h * PleTable::width, src);
        } else {
            miss_heads[miss_count++] = static_cast<uint8_t>(h);
        }
    }
    return miss_count;
}
#endif

} // namespace

struct PleTable::Impl {
    RowCache cache;
    ColdReadPool pool;
#if Q4_PLE_X86_SIMD
    HeadModVec head_mod_vec{};
    bool ids_avx2_ok{false};
#endif
};

PleTable::PleTable(const Model& model) : model_(model), impl_(std::make_unique<Impl>()) {
    load(model, "layer_multipliers", std::span(multipliers_), "I64",
         "37349930c3c77bf4927b2afb6b50f30c404f42f00f5790bda96e7d9589c26477");
    load(model, "ngram_heads_vocab_sizes", std::span(sizes_), "I64",
         "491adc84e55953eca90b778d21ddab93178f75089f8584dbee91fb23b459d239");
    load(model, "ngram_heads_offsets", std::span(offsets_), "I64",
         "087bca59211bf15b41f5d865fa5abd10745e06943c250eaa6758ec860514cff0");
    load(model, "ngram_embedding.weight_scale", std::span<uint16_t, 1>(&scale_, 1), "BF16",
         "86867519c33460e24ca22b9dbb96625a015b5f6e3b560dc1d46be240b01e6853");
    int64_t end = 0;
    all_divisors_gt1_ = true;
    bool all_in_avx2_range = true;
    for (size_t i = 0; i < heads; ++i) {
        if (sizes_[i] <= 0 || offsets_[i] != end)
            throw std::runtime_error("invalid PLE partitions");
        if (sizes_[i] == 1) all_divisors_gt1_ = false;
        if (sizes_[i] < (1LL << 20) || sizes_[i] >= (1LL << 24)) all_in_avx2_range = false;
        head_mod_[i] = make_head_mod<HeadMod>(sizes_[i], offsets_[i]);
        end += sizes_[i];
    }
    if ((end + 511) / 512 * 512 != int64_t(rows_per_shard * shards))
        throw std::runtime_error("invalid PLE padding");
    for (size_t i = 0; i < shards; ++i) {
        names_[i] = std::string(prefix) + "ngram_embedding.shard_" + std::to_string(i) + ".weight";
        const auto& t = model.at(names_[i]);
        if (t.dtype != "F8_E4M3" || t.shape != std::vector<size_t>{rows_per_shard, width}
            || t.bytes != rows_per_shard * width)
            throw std::runtime_error("invalid PLE array: " + names_[i]);
    }

#if Q4_PLE_X86_SIMD
    if (all_in_avx2_range && cpu_has_avx2()) {
        for (size_t i = 0; i < heads; ++i) {
            const uint64_t d = static_cast<uint64_t>(sizes_[i]);
            const uint64_t two63_mod_d =
                static_cast<uint64_t>((static_cast<u128>(1) << 63) % d);
            const uint64_t bias = (two63_mod_d == 0) ? 0 : (d - two63_mod_d);
            impl_->head_mod_vec.inv_d[i] = 1.0 / static_cast<double>(d);
            impl_->head_mod_vec.d[i] = d;
            impl_->head_mod_vec.bias_minus_d[i] =
                static_cast<int64_t>(bias) - static_cast<int64_t>(d);
            impl_->head_mod_vec.offset[i] = offsets_[i];
        }
        impl_->ids_avx2_ok = verify_head_mod_vec_avx2(impl_->head_mod_vec, sizes_, offsets_);
    } else {
        (void)all_in_avx2_range;
    }
#else
    (void)all_in_avx2_range;
#endif
}

PleTable::~PleTable() = default;

PleTable::History PleTable::ids(std::span<const int64_t> tokens, std::span<int64_t> out,
                                History prior) const {
    if (tokens.size() > Shape::max_length || out.size() != tokens.size() * heads)
        throw std::invalid_argument("invalid PLE index dimensions");
    validate_token(prior[0]);
    validate_token(prior[1]);
    if (tokens.empty()) return prior;

    const HeadMod* __restrict__ hm = head_mod_.data();
    int64_t* __restrict__ dst = out.data();

    if (all_divisors_gt1_) [[likely]] {
#if Q4_PLE_X86_SIMD
        if (impl_->ids_avx2_ok && tokens.size() >= 2) {
            return compute_ids_avx2(tokens, dst, prior, multipliers_, impl_->head_mod_vec);
        }
        if (cpu_has_bmi2()) {
            return compute_ids_gt1_bmi2(tokens, dst, prior, multipliers_, hm);
        }
#endif
        const auto [a, b, c] = multipliers_;
        for (int64_t x : tokens) {
            validate_token(x);
            const uint64_t pair =
                static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prior[1]) * b;
            const int64_t older = (prior[1] == eos) ? eos : prior[0];
            const uint64_t triple = pair ^ static_cast<uint64_t>(older) * c;
            const uint64_t neg_pair = static_cast<uint64_t>(std::bit_cast<int64_t>(pair) >> 63);
            const uint64_t neg_triple = static_cast<uint64_t>(std::bit_cast<int64_t>(triple) >> 63);
            for (size_t h = 0; h < heads / 2; ++h) {
                dst[h] = fast_head_id_gt1(pair, neg_pair, hm[h]);
            }
            for (size_t h = heads / 2; h < heads; ++h) {
                dst[h] = fast_head_id_gt1(triple, neg_triple, hm[h]);
            }
            dst += heads;
            prior = {prior[1], x};
        }
    } else {
        const auto [a, b, c] = multipliers_;
        for (int64_t x : tokens) {
            validate_token(x);
            const uint64_t pair =
                static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prior[1]) * b;
            const int64_t older = (prior[1] == eos) ? eos : prior[0];
            const uint64_t triple = pair ^ static_cast<uint64_t>(older) * c;
            const uint64_t neg_pair = static_cast<uint64_t>(std::bit_cast<int64_t>(pair) >> 63);
            const uint64_t neg_triple = static_cast<uint64_t>(std::bit_cast<int64_t>(triple) >> 63);
            for (size_t h = 0; h < heads / 2; ++h) {
                dst[h] = fast_head_id_any(pair, neg_pair, hm[h]);
            }
            for (size_t h = heads / 2; h < heads; ++h) {
                dst[h] = fast_head_id_any(triple, neg_triple, hm[h]);
            }
            dst += heads;
            prior = {prior[1], x};
        }
    }
    return prior;
}

size_t PleTable::lookup(std::span<const int64_t> indices, std::span<uint8_t> raw) const {
    const size_t n = indices.size();
    if (n > chunk_limit * heads || (n % heads) != 0 || raw.size() != n * width)
        throw std::invalid_argument("invalid PLE gather dimensions");
    if (n == 0) return 0;

    uint8_t* const raw_base = raw.data();
    const RowCache& cache = impl_->cache;
#if Q4_PLE_X86_SIMD
    const bool use_avx2 = cpu_has_avx2();
#else
    const bool use_avx2 = false;
#endif

    // Single-token fast path: offsets_ are strictly increasing and disjoint across
    // heads, so all 16 row IDs are guaranteed distinct and strictly sorted.
    if (n == heads) {
        std::array<uint32_t, heads> rows{};
        for (size_t h = 0; h < heads; ++h) {
            const int64_t id = indices[h];
            if (static_cast<uint64_t>(id) - static_cast<uint64_t>(offsets_[h])
                >= static_cast<uint64_t>(sizes_[h]))
                throw std::out_of_range("wrong PLE head, row or padding");
            rows[h] = static_cast<uint32_t>(id);
        }

        std::array<uint8_t, heads> miss_heads{};
        size_t miss_count = 0;

        {
            RowCache::ReadGuard rg(cache);
            if (rg.active()) {
#if Q4_PLE_X86_SIMD
                if (use_avx2) {
                    miss_count = lookup_single_token_avx2(rg, rows, raw_base, miss_heads);
                } else
#endif
                {
                    for (size_t h = 0; h < heads; ++h) rg.prefetch_tag(rows[h]);
                    for (size_t h = 0; h < heads; ++h) {
                        if (!rg.read(rows[h], raw_base + h * width)) {
                            miss_heads[miss_count++] = static_cast<uint8_t>(h);
                        }
                    }
                }
            } else {
                for (size_t h = 0; h < heads; ++h) {
                    miss_heads[miss_count++] = static_cast<uint8_t>(h);
                }
            }
        }

        if (miss_count == 0) {
            return heads;
        }

        std::array<uint32_t, heads> miss_rows{};
        std::array<const uint8_t*, heads> miss_srcs{};
        for (size_t m = 0; m < miss_count; ++m) {
            const size_t h = miss_heads[m];
            const uint32_t id = rows[h];
            uint8_t* const dst = raw_base + h * width;
            model_.read(names_[id / rows_per_shard],
                        static_cast<size_t>(id % rows_per_shard) * width,
                        std::as_writable_bytes(std::span<uint8_t, width>(dst, width)));
            miss_rows[m] = id;
            miss_srcs[m] = dst;
        }

        {
            RowCache::WriteGuard wg(cache);
            if (wg.active()) {
#if Q4_PLE_X86_SIMD
                if (use_avx2) {
                    wg.insert_batch_avx2(miss_rows.data(), miss_srcs.data(), miss_count);
                } else
#endif
                {
                    for (size_t m = 0; m < miss_count; ++m) {
                        wg.insert(miss_rows[m], miss_srcs[m]);
                    }
                }
            }
        }
        return heads;
    }

    const size_t num_tokens = n / heads;

#if Q4_PLE_X86_SIMD
    // Zero-sort linear-scan fast path:
    // - Streams raw_base 100% sequentially on cache hits (zero scatter writes)
    // - Tracks exact distinct_hits via an L1D-resident 8 KiB slot bitset (zero collisions)
    // - Only buckets, sorts, and deduplicates actual cache misses.
    if (use_avx2) {
        thread_local struct {
            alignas(64) std::array<uint64_t, RowCache::kSlots / 64> seen_bits{};
            std::vector<ReadEntry> misses;
            std::vector<ReadEntry> miss_buckets;
            std::vector<MissJob> miss_jobs;
        } tls;

        // Bound resident thread_local scratch capacity after large cold prefill spikes
        // so threads do not retain multi-MiB peak buffers indefinitely.
        constexpr size_t kMaxResidentTlsEntries = 4096;
        struct TlsCapGuard {
            decltype(tls)& t;
            ~TlsCapGuard() noexcept {
                if (t.misses.capacity() > kMaxResidentTlsEntries) {
                    std::vector<ReadEntry>().swap(t.misses);
                }
                if (t.miss_buckets.capacity() > kMaxResidentTlsEntries) {
                    std::vector<ReadEntry>().swap(t.miss_buckets);
                }
                if (t.miss_jobs.capacity() > kMaxResidentTlsEntries) {
                    std::vector<MissJob>().swap(t.miss_jobs);
                }
            }
        } tls_cap_guard{tls};

        size_t distinct_hits = 0;
        size_t raw_miss_count = 0;
        bool cache_readable = false;
        {
            RowCache::ReadGuard rg(cache);
            cache_readable = rg.active();
            if (cache_readable) {
                raw_miss_count = linear_probe_tokens_avx2(
                    rg, indices, offsets_, sizes_, num_tokens, raw_base,
                    tls.seen_bits.data(), tls.misses, distinct_hits);
            }
        }

        if (cache_readable && raw_miss_count == 0) {
            return distinct_hits;
        }

        if (cache_readable) {
            // Only misses need head-bucketing, sorting, deduplication, and model_.read.
            std::array<size_t, heads> counts{};
            for (size_t i = 0; i < raw_miss_count; ++i) {
                ++counts[tls.misses[i].slot & (heads - 1u)];
            }
            std::array<size_t, heads> head_begin{};
            std::array<size_t, heads> head_cursor{};
            size_t total = 0;
            for (size_t h = 0; h < heads; ++h) {
                head_begin[h] = total;
                head_cursor[h] = total;
                total += counts[h];
            }

            tls.miss_buckets.resize(total);
            for (size_t i = 0; i < raw_miss_count; ++i) {
                const ReadEntry e = tls.misses[i];
                const size_t h = e.slot & (heads - 1u);
                tls.miss_buckets[head_cursor[h]++] = e;
            }

            tls.miss_jobs.clear();
            for (size_t h = 0; h < heads; ++h) {
                const size_t cnt = counts[h];
                if (cnt == 0) continue;
                const uint32_t b_off = static_cast<uint32_t>(head_begin[h]);
                ReadEntry* const b = tls.miss_buckets.data() + b_off;
                if (cnt == 2) {
                    if (b[0].row > b[1].row) std::swap(b[0], b[1]);
                } else if (cnt <= 32) {
                    insertion_sort_reads(b, cnt);
                } else if (cnt > 32) {
                    std::sort(b, b + cnt, [](const ReadEntry& a, const ReadEntry& c) {
                        return a.row < c.row;
                    });
                }
                size_t i = 0;
                while (i < cnt) {
                    const uint32_t row = b[i].row;
                    size_t j = i + 1;
                    while (j < cnt && b[j].row == row) ++j;
                    tls.miss_jobs.push_back({
                        row,
                        b_off + static_cast<uint32_t>(i),
                        b_off + static_cast<uint32_t>(j),
                    });
                    i = j;
                }
            }

            const size_t distinct_misses = tls.miss_jobs.size();
            const ReadEntry* const miss_buckets_ptr = tls.miss_buckets.data();
            const MissJob* const miss_jobs_ptr = tls.miss_jobs.data();
            auto process_miss = [&](size_t m) {
                const MissJob& job = miss_jobs_ptr[m];
                const uint32_t row = job.row;
                uint8_t* const first_dst =
                    raw_base + static_cast<size_t>(miss_buckets_ptr[job.begin].slot) * width;
                model_.read(names_[row / rows_per_shard],
                            static_cast<size_t>(row % rows_per_shard) * width,
                            std::as_writable_bytes(std::span<uint8_t, width>(first_dst, width)));
                if (job.begin + 1 < job.end) {
                    copy_miss_dups_avx2(raw_base, first_dst, miss_buckets_ptr,
                                        job.begin, job.end);
                }
            };

            if (!impl_->pool.try_parallel_for(distinct_misses, process_miss)) {
                for (size_t m = 0; m < distinct_misses; ++m) {
                    process_miss(m);
                }
            }

            {
                RowCache::WriteGuard wg(cache);
                if (wg.active()) {
                    constexpr size_t kInsBatch = 64;
                    uint32_t rows_b[kInsBatch];
                    const uint8_t* srcs_b[kInsBatch];
                    size_t m = 0;
                    while (m < distinct_misses) {
                        const size_t cnt = std::min(kInsBatch, distinct_misses - m);
                        for (size_t k = 0; k < cnt; ++k) {
                            const MissJob& job = tls.miss_jobs[m + k];
                            rows_b[k] = job.row;
                            srcs_b[k] =
                                raw_base + static_cast<size_t>(tls.miss_buckets[job.begin].slot) * width;
                        }
                        wg.insert_batch_avx2(rows_b, srcs_b, cnt);
                        m += cnt;
                    }
                }
            }
            return distinct_hits + distinct_misses;
        }
    }
#endif

    // Odd multiple of 8 entries (64 bytes) avoids power-of-2 / 4K-aliasing L1D set
    // conflicts when scattering 16 head buckets per token.
    const size_t bucket_stride = ((num_tokens + 7u) & ~size_t(7u)) + 8u;
    const size_t total_bucket_entries = heads * bucket_stride;

    // Head-bucketed O(n) partition: each head occupies a strictly disjoint row range,
    // so sorting and deduplication run on 16 independent L1-resident buckets.
    auto execute_bucketed = [&](ReadEntry* buckets) -> size_t {
        for (size_t t = 0; t < num_tokens; ++t) {
            const size_t base = t * heads;
            for (size_t h = 0; h < heads; ++h) {
                const int64_t id = indices[base + h];
                if (static_cast<uint64_t>(id) - static_cast<uint64_t>(offsets_[h])
                    >= static_cast<uint64_t>(sizes_[h]))
                    throw std::out_of_range("wrong PLE head, row or padding");
                buckets[h * bucket_stride + t] = {
                    static_cast<uint32_t>(id),
                    static_cast<uint32_t>(base + h),
                };
            }
        }

        constexpr size_t kStackMisses = 4096;
        std::array<MissJob, kStackMisses> stack_misses;
        std::vector<MissJob> heap_misses;
        MissJob* misses = stack_misses.data();
        size_t miss_count = 0;
        if (n > kStackMisses) {
            heap_misses.resize(n);
            misses = heap_misses.data();
        }

        size_t distinct_count = 0;

        {
            RowCache::ReadGuard rg(cache);
            const bool cache_readable = rg.active();
#if Q4_PLE_X86_SIMD
            if (cache_readable && use_avx2) {
                distinct_count = sort_and_probe_buckets_avx2(
                    rg, buckets, num_tokens, bucket_stride, raw_base, misses, miss_count);
            } else
#endif
            {
                for (size_t h = 0; h < heads; ++h) {
                    const uint32_t b_off = static_cast<uint32_t>(h * bucket_stride);
                    ReadEntry* const b = buckets + b_off;

                    if (num_tokens == 2) {
                        if (b[0].row > b[1].row) std::swap(b[0], b[1]);
                    } else if (num_tokens <= 32) {
                        insertion_sort_reads(b, num_tokens);
                    } else {
                        std::sort(b, b + num_tokens, [](const ReadEntry& a, const ReadEntry& c) {
                            return a.row < c.row;
                        });
                    }

                    if (cache_readable) {
                        const size_t pre_init = std::min<size_t>(4u, num_tokens);
                        for (size_t p = 0; p < pre_init; ++p) rg.prefetch_tag(b[p].row);
                    }

                    size_t i = 0;
                    while (i < num_tokens) {
                        const uint32_t row = b[i].row;
                        size_t j = i + 1;
                        while (j < num_tokens && b[j].row == row) {
                            ++j;
                        }
                        if (cache_readable && j + 3 < num_tokens) {
                            rg.prefetch_tag(b[j + 3].row);
                        }

                        ++distinct_count;
                        uint8_t* const first_dst = raw_base + static_cast<size_t>(b[i].slot) * width;
                        if (cache_readable && rg.read(row, first_dst)) {
                            for (size_t k = i + 1; k < j; ++k) {
                                copy_row_128(raw_base + static_cast<size_t>(b[k].slot) * width, first_dst);
                            }
                        } else {
                            misses[miss_count++] = {
                                row,
                                b_off + static_cast<uint32_t>(i),
                                b_off + static_cast<uint32_t>(j),
                            };
                        }
                        i = j;
                    }
                }
            }
        }

        if (miss_count == 0) {
            return distinct_count;
        }

        auto process_miss = [&](size_t m) {
            const MissJob& job = misses[m];
            const uint32_t row = job.row;
            uint8_t* const first_dst =
                raw_base + static_cast<size_t>(buckets[job.begin].slot) * width;
            model_.read(names_[row / rows_per_shard],
                        static_cast<size_t>(row % rows_per_shard) * width,
                        std::as_writable_bytes(std::span<uint8_t, width>(first_dst, width)));
#if Q4_PLE_X86_SIMD
            if (use_avx2 && job.begin + 1 < job.end) {
                copy_miss_dups_avx2(raw_base, first_dst, buckets, job.begin, job.end);
            } else
#endif
            {
                for (uint32_t k = job.begin + 1; k < job.end; ++k) {
                    copy_row_128(raw_base + static_cast<size_t>(buckets[k].slot) * width, first_dst);
                }
            }
        };

        if (!impl_->pool.try_parallel_for(miss_count, process_miss)) {
            for (size_t m = 0; m < miss_count; ++m) {
                process_miss(m);
            }
        }

        // Batch-populate the row cache with one lock acquire/release (non-blocking).
        {
            RowCache::WriteGuard wg(cache);
            if (wg.active()) {
#if Q4_PLE_X86_SIMD
                if (use_avx2) {
                    constexpr size_t kInsBatch = 64;
                    uint32_t rows_b[kInsBatch];
                    const uint8_t* srcs_b[kInsBatch];
                    size_t m = 0;
                    while (m < miss_count) {
                        const size_t cnt = std::min(kInsBatch, miss_count - m);
                        for (size_t k = 0; k < cnt; ++k) {
                            const MissJob& job = misses[m + k];
                            rows_b[k] = job.row;
                            srcs_b[k] =
                                raw_base + static_cast<size_t>(buckets[job.begin].slot) * width;
                        }
                        wg.insert_batch_avx2(rows_b, srcs_b, cnt);
                        m += cnt;
                    }
                } else
#endif
                {
                    for (size_t m = 0; m < miss_count; ++m) {
                        const MissJob& job = misses[m];
                        const uint8_t* const src =
                            raw_base + static_cast<size_t>(buckets[job.begin].slot) * width;
                        wg.insert(job.row, src);
                    }
                }
            }
        }

        return distinct_count;
    };

    // Stack fast path covers up to 256 tokens (16 * 264 = 4224 entries ~= 33 KiB) with zero heap allocation.
    constexpr size_t kStackEntries = 4224;
    if (total_bucket_entries <= kStackEntries) {
        std::array<ReadEntry, kStackEntries> stack_buckets;
        return execute_bucketed(stack_buckets.data());
    }

    std::vector<ReadEntry> heap_buckets(total_bucket_entries);
    return execute_bucketed(heap_buckets.data());
}
} // namespace q4
