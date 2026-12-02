#pragma once

#include "core/host/math.h"
#include "seppia/arch.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head::pruned {

inline constexpr int k_hidden = arch::k_hidden;
inline constexpr int k_max_rows = 8;
inline constexpr int k_words_per_plane = k_hidden / 32;
inline constexpr int k_pass1_ctas = 164;
inline constexpr std::size_t k_align_bytes = 256;

static_assert(k_hidden == 2304 && (k_hidden % 256) == 0);
static_assert(k_words_per_plane == 72 && (k_words_per_plane % 8) == 0);

struct IndexBytes {
    std::size_t plane01_bytes = 0;
    std::size_t plane2_bytes = 0;
    std::size_t plane3_bytes = 0;
    std::size_t meta01_bytes = 0;
    std::size_t meta23_bytes = 0;
    std::size_t total_bytes = 0;
};

struct Index {
    uint32_t* plane01 = nullptr;
    uint32_t* plane2 = nullptr;
    uint32_t* plane3 = nullptr;
    float* meta01 = nullptr;
    float* meta23 = nullptr;
    int rows = 0;
    int cols = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
};

struct Stats {
    uint32_t surv2_rows = 0;
    uint32_t surv3_rows = 0;
    uint32_t surv4_rows = 0;
    uint32_t total_rows = 0;
};

static_assert(std::is_trivially_copyable_v<IndexBytes>);
static_assert(std::is_trivially_copyable_v<Index>);
static_assert(std::is_trivially_copyable_v<Workspace>);
static_assert(std::is_trivially_copyable_v<Stats>);

constexpr IndexBytes index_bytes(int rows, int cols = k_hidden) noexcept {
    if (rows <= 0 || cols != k_hidden) return IndexBytes{};
    const std::size_t v = static_cast<std::size_t>(rows);
    const std::size_t p1 = math::align_up(v * k_words_per_plane * sizeof(uint32_t), k_align_bytes);
    const std::size_t p01 = math::align_up(v * 2 * k_words_per_plane * sizeof(uint32_t), k_align_bytes);
    const std::size_t m4 = math::align_up(v * 4 * sizeof(float), k_align_bytes);
    return IndexBytes{p01, p1, p1, m4, m4, p01 + 2 * p1 + 2 * m4};
}

inline constexpr std::size_t k_header_bytes = math::align_up(
    sizeof(float) * (2 * k_max_rows + k_max_rows + k_max_rows * k_pass1_ctas) +
        sizeof(uint64_t) * k_max_rows +
        sizeof(int32_t) * (k_max_rows * k_pass1_ctas) +
        sizeof(uint32_t) * 16,
    k_align_bytes);

constexpr std::size_t workspace_bytes(int max_m, int rows) noexcept {
    if (max_m <= 0 || max_m > k_max_rows || rows <= 0) return 0;
    const std::size_t v = static_cast<std::size_t>(rows);
    const std::size_t est =
        math::align_up(static_cast<std::size_t>(max_m) * v * sizeof(float), k_align_bytes);
    const std::size_t surv_rows = math::align_up(3 * v * sizeof(int32_t), k_align_bytes);
    const std::size_t surv_masks = math::align_up(3 * v * sizeof(uint8_t), k_align_bytes);
    return k_header_bytes + est + surv_rows + surv_masks;
}

inline Index bind_index(void* base, std::size_t bytes, int rows, int cols = k_hidden) noexcept {
    const IndexBytes b = index_bytes(rows, cols);
    if (!base || b.total_bytes == 0 || bytes < b.total_bytes) return Index{};
    auto* p = static_cast<uint8_t*>(base);
    Index idx{};
    idx.plane01 = reinterpret_cast<uint32_t*>(p);
    p += b.plane01_bytes;
    idx.plane2 = reinterpret_cast<uint32_t*>(p);
    p += b.plane2_bytes;
    idx.plane3 = reinterpret_cast<uint32_t*>(p);
    p += b.plane3_bytes;
    idx.meta01 = reinterpret_cast<float*>(p);
    p += b.meta01_bytes;
    idx.meta23 = reinterpret_cast<float*>(p);
    idx.rows = rows;
    idx.cols = cols;
    return idx;
}

void build(const weights::Dense& w, const Index& idx, Stream stream);

void argmax(const void* x_bf16, int m, const weights::Dense& w, const Index& idx, int32_t* out,
            const Workspace& ws, Stream stream, Stats* stats_dev = nullptr);

}  // namespace seppia::kernels::head::pruned
