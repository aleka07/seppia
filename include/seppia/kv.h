#pragma once

#include "seppia/arch.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace seppia::kv {

enum class Format : uint8_t {
    bf16,
    fp8,
    int8,
    k8v4,
    int4,
    fp4,
};

inline constexpr auto k_format_names = std::to_array<std::pair<std::string_view, Format>>({
    {"bf16", Format::bf16},
    {"fp8", Format::fp8},
    {"int8", Format::int8},
    {"k8v4", Format::k8v4},
    {"int4", Format::int4},
    {"fp4", Format::fp4},
});

// Storage geometry per (block_tokens x 1 KV head) in block-major [block][kv_head] order.
// - k8v4 & int4 V blocks are 1024 B (scale-free: V is RMS-normed before FWHT rotation, v'' / sqrt(128)).
// - int8 K/V blocks are 2080 B (2048 B codes + 32 B FP16 per-token scales).
// - fp4 K/V blocks are 1152 B (1024 B E2M1 nibbles + 128 B E4M3 group-16 scales).
// - aux_block_bytes reserves space for optional residual streams (e.g. 1-bit QJL signs).
// - is_hw_fp8_required is false for fp8 because sm_86 executes exact software E4M3 decode.
struct Spec {
    Format format = Format::int8;
    bool is_low_bit = false;
    bool has_rotation = false;
    bool is_hw_fp8_required = false;
    int block_tokens = 1;
    std::size_t k_block_bytes = 0;
    std::size_t v_block_bytes = 0;
    std::size_t aux_block_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<Spec>);

constexpr Spec spec(Format fmt) noexcept {
    switch (fmt) {
        case Format::bf16: return {fmt, false, false, false, 1,  256,  256, 0};
        case Format::fp8:  return {fmt, false, false, false, 1,  128,  128, 0};
        case Format::int8: return {fmt, true,  true,  false, 16, 2080, 2080, 0};
        case Format::k8v4: return {fmt, true,  true,  false, 16, 2080, 1024, 0};
        case Format::fp4:  return {fmt, true,  true,  false, 16, 1152, 1152, 0};
        case Format::int4: return {fmt, true,  true,  false, 16, 1056, 1024, 0};
    }
    return Spec{fmt, false, false, false, 1, 0, 0, 0};
}

// 16-byte alignment on K, V, and aux guarantees uint4 vectorized kernel loads on every block boundary.
static_assert([]() constexpr noexcept {
    for (const auto& [name, fmt] : k_format_names) {
        (void)name;
        const Spec s = spec(fmt);
        if (s.block_tokens <= 0 || s.k_block_bytes % 16 != 0 ||
            s.v_block_bytes % 16 != 0 || s.aux_block_bytes % 16 != 0) {
            return false;
        }
    }
    return true;
}());

constexpr bool is_low_bit(Format fmt) noexcept { return spec(fmt).is_low_bit; }

constexpr std::size_t blocks(Format fmt, int tokens) noexcept {
    if (tokens <= 0) return 0;
    const auto bt = static_cast<std::size_t>(spec(fmt).block_tokens);
    return (static_cast<std::size_t>(tokens) + bt - 1) / bt;
}

constexpr std::size_t k_bytes(Format fmt, int tokens) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(arch::k_kv_heads) * spec(fmt).k_block_bytes;
}

constexpr std::size_t v_bytes(Format fmt, int tokens) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(arch::k_kv_heads) * spec(fmt).v_block_bytes;
}

constexpr std::size_t aux_bytes(Format fmt, int tokens) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(arch::k_kv_heads) * spec(fmt).aux_block_bytes;
}

constexpr std::size_t visit_bytes(Format fmt, int tokens) noexcept {
    return k_bytes(fmt, tokens) + v_bytes(fmt, tokens) + aux_bytes(fmt, tokens);
}

constexpr std::size_t total_bytes(Format fmt, int tokens) noexcept {
    return static_cast<std::size_t>(arch::k_full_visits) * visit_bytes(fmt, tokens);
}

// Block-major [block][kv_head] non-owning device view of all 8 full-attention KV caches.
// Prefix [0, n) is contiguous from offset 0; every non-null k[i], v[i], and aux[i] base pointer
// must be >=16-byte aligned for uint4 vectorized loads. Plain arrays stay unconditionally NVCC-safe.
struct CacheView {
    void* k[arch::k_full_visits]{};
    void* v[arch::k_full_visits]{};
    void* aux[arch::k_full_visits]{};
    int capacity_tokens = 0;
    Format format = Format::int8;
};
static_assert(std::is_trivially_copyable_v<CacheView>);

constexpr std::string_view name_of(Format fmt) noexcept { return lookup_name(k_format_names, fmt); }
constexpr std::optional<Format> parse(std::string_view s) noexcept { return lookup_value(k_format_names, s); }

}  // namespace seppia::kv
