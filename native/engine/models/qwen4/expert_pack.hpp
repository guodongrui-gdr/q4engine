#pragma once
#include "model.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace q4 {
// One expert. Official [N,K] E4M3 and [N/128,K/128] FP32 layouts.
// Each 1 MiB matrix and the scale area start at a 256-byte boundary.
struct alignas(256) Expert {
    static constexpr int width = 512, hidden = 2048, block = 128;
    static constexpr int matrix = width * hidden, groups = matrix / (block * block);
    std::uint8_t weights[3][matrix];
    float scales[3][groups];
};
static_assert(alignof(Expert) == 256);
static_assert(sizeof(Expert) == 3146496);
static_assert(sizeof(Expert) % 256 == 0);
static_assert(offsetof(Expert, weights) == 0);
static_assert(offsetof(Expert, scales) == 3 * Expert::matrix);

inline std::string expert_name(int layer, int expert, int operation) {
    if (layer<0 || layer>=40 || expert<0 || expert>=256 || operation<0 || operation>=3)
        throw std::invalid_argument("invalid expert address");
    constexpr const char* names[]={"gate","up","down"};
    return "model.language_model.layers."+std::to_string(layer)+".mlp.experts."+
        std::to_string(expert)+"."+names[operation]+"_proj.weight";
}

inline void read_expert(const Model& model, int layer, int id, Expert& dst) {
    if (reinterpret_cast<std::uintptr_t>(&dst) % alignof(Expert) != 0)
        throw std::invalid_argument("unaligned expert destination");
    for (int op=0; op<3; ++op) {
        const size_t k=op==2?512:2048, n=op==2?2048:512;
        const auto name=expert_name(layer,id,op);
        const std::string skey=name+"_scale_inv";
        const auto& w=model.at(name);
        const auto& s=model.at(skey);
        if (w.dtype!="F8_E4M3" || w.shape!=std::vector<size_t>{n,k} ||
            s.dtype!="F32" || s.shape!=std::vector<size_t>{n/128,k/128} ||
            w.bytes!=sizeof(dst.weights[op]) || s.bytes!=sizeof(dst.scales[op]))
            throw std::invalid_argument("wrong expert geometry");
        model.read(name,0,std::as_writable_bytes(std::span(dst.weights[op])));
        model.read(skey,0,std::as_writable_bytes(std::span(dst.scales[op])));
        // 一次用 64 位整数并行检查 8 个字节是否为 E4M3 NaN（(b & 0x7f) == 0x7f）：
        // 每个掩码后的字节都在 [0x00, 0x7f] 内，加 0x01 不会跨字节进位，
        // 且当且仅当该字节低 7 位全为 1 时，第 7 位（0x80）会被置 1。
        static_assert(Expert::matrix % sizeof(std::uint64_t) == 0);
        const std::uint8_t* bytes = dst.weights[op];
        for (std::size_t off = 0; off < sizeof(dst.weights[op]); off += sizeof(std::uint64_t)) {
            std::uint64_t word = 0;
            std::memcpy(&word, bytes + off, sizeof(word));
            const std::uint64_t masked = word & 0x7f7f7f7f7f7f7f7full;
            const std::uint64_t has_nan =
                (masked + 0x0101010101010101ull) & 0x8080808080808080ull;
            if (has_nan != 0ull)
                throw std::invalid_argument("nonfinite expert E4M3 weight");
        }
        for (float v:dst.scales[op])
            if (!(std::isfinite(v) && v>0)) throw std::invalid_argument("invalid expert scale");
    }
}
} // namespace q4
