#pragma once

#include "model.hpp"
#include <array>
#include <cstdint>
#include <memory>

namespace q4 {

// PLE embedding for text layer 1. The caller owns the read-only Model.
// History is the unmasked previous two IDs in chronological order.
class PleTable {
public:
    static constexpr size_t heads = 16, width = 128, shards = 128;
    static constexpr size_t rows_per_shard = 1250028, chunk_limit = 16384;
    static constexpr int64_t eos = 248044;
    using History = std::array<int64_t, 2>;
    static constexpr History initial{eos, eos};

    explicit PleTable(const Model& model);
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;
    PleTable(Model&&) = delete;
    uint16_t scale_bits() const noexcept { return scale_; }

    // One absolute row ID per [token,head]. May cover the full context.
    [[nodiscard]] History ids(std::span<const int64_t> tokens,
                              std::span<int64_t> out, History prior = initial) const;
    // Reads each distinct row once per chunk. The output has the same order
    // and multiplicities as indices. Returns the number of distinct row reads.
    [[nodiscard]] size_t lookup(std::span<const int64_t> indices,
                                std::span<uint8_t> raw) const;

private:
    struct alignas(32) HeadMod {
        uint64_t d = 1;
        uint64_t m_lo = 0;
        uint64_t neg_bias = 0;
        uint32_t offset = 0;
        int32_t shift = 0;
    };

    struct Impl;

    const Model& model_;
    std::array<uint64_t, 3> multipliers_{};
    std::array<int64_t, heads> sizes_{}, offsets_{};
    std::array<HeadMod, heads> head_mod_{};
    std::array<std::string, shards> names_;
    uint16_t scale_{};
    bool all_divisors_gt1_{false};
    std::unique_ptr<Impl> impl_;
};

} // namespace q4
