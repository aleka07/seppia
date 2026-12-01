#pragma once

// [Agent] Seam 2 (KV format): single source of truth for full-attention KV cache layouts,
// hardware requirements, byte sizing, and codec metadata. Adding a format (e.g. TurboQuant)
// edits only this enum/table plus its codec files under src/kernels/attn/ and its L0 oracle test.

#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace seppia {

enum class KvFormat : uint8_t {
    bf16,
    fp8,
    int8,
    k8v4,
    int4,
    fp4,
};

inline constexpr std::array<std::pair<std::string_view, KvFormat>, 6> kv_format_names{{
    {"bf16", KvFormat::bf16},
    {"fp8", KvFormat::fp8},
    {"int8", KvFormat::int8},
    {"k8v4", KvFormat::k8v4},
    {"int4", KvFormat::int4},
    {"fp4", KvFormat::fp4},
}};

// [Agent] Storage geometry per (block_positions x 1 KV head).
// aux_block_bytes reserves space for optional residual streams (e.g. 1-bit QJL signs).
// is_hw_fp8_required drives is_supported(KvFormat, DeviceFacts) automatically with zero src/gpu/ edits.
// Note: KvFormat::fp8 has exact SW E4M3 decode on sm_86 so is_hw_fp8_required is false.
struct KvFormatSpec {
    KvFormat format = KvFormat::int8;
    bool is_low_bit = false;
    bool has_rotation = false;
    bool is_hw_fp8_required = false;
    int block_positions = 1;
    size_t k_block_bytes = 0;
    size_t v_block_bytes = 0;
    size_t aux_block_bytes = 0;
};

constexpr KvFormatSpec kv_spec(KvFormat fmt) noexcept {
    switch (fmt) {
        case KvFormat::bf16: return {fmt, false, false, false, 1,  256,  256, 0};
        case KvFormat::fp8:  return {fmt, false, false, false, 1,  128,  128, 0};
        case KvFormat::int8: return {fmt, true,  true,  false, 16, 2080, 2080, 0};
        case KvFormat::k8v4: return {fmt, true,  true,  false, 16, 2080, 1024, 0};
        case KvFormat::fp4:  return {fmt, true,  true,  false, 16, 1152, 1152, 0};
        case KvFormat::int4: return {fmt, true,  true,  false, 16, 1056, 1024, 0};
    }
    return KvFormatSpec{fmt, false, false, false, 1, 0, 0, 0};
}

constexpr bool is_low_bit(KvFormat fmt) noexcept {
    return kv_spec(fmt).is_low_bit;
}

constexpr size_t kv_blocks(KvFormat fmt, int positions) noexcept {
    if (positions <= 0) return 0;
    const size_t bp = static_cast<size_t>(kv_spec(fmt).block_positions);
    return (static_cast<size_t>(positions) + bp - 1) / bp;
}

constexpr size_t kv_k_bytes(KvFormat fmt, int positions) noexcept {
    return kv_blocks(fmt, positions) * static_cast<size_t>(kKvHeads) * kv_spec(fmt).k_block_bytes;
}

constexpr size_t kv_v_bytes(KvFormat fmt, int positions) noexcept {
    return kv_blocks(fmt, positions) * static_cast<size_t>(kKvHeads) * kv_spec(fmt).v_block_bytes;
}

constexpr size_t kv_aux_bytes(KvFormat fmt, int positions) noexcept {
    return kv_blocks(fmt, positions) * static_cast<size_t>(kKvHeads) * kv_spec(fmt).aux_block_bytes;
}

constexpr size_t kv_visit_bytes(KvFormat fmt, int positions) noexcept {
    return kv_k_bytes(fmt, positions) + kv_v_bytes(fmt, positions) + kv_aux_bytes(fmt, positions);
}

constexpr size_t kv_total_bytes(KvFormat fmt, int positions) noexcept {
    return static_cast<size_t>(kKvFullVisits) * kv_visit_bytes(fmt, positions);
}

// [Agent] Non-owning device view of all 8 full-attention KV caches.
// Each visit lays out k[i], v[i], and optional aux[i] independently so KvTier packs
// separate K, V, and (if non-null) aux DeviceSpans without assuming contiguous interleaving.
struct KvCacheView {
    std::array<void*, kKvFullVisits> k{};
    std::array<void*, kKvFullVisits> v{};
    std::array<void*, kKvFullVisits> aux{};  // null when aux_block_bytes == 0
    int capacity_positions = 0;
    KvFormat format = KvFormat::int8;
};

constexpr std::string_view kv_format_name(KvFormat fmt) noexcept {
    for (const auto& [name, val] : kv_format_names) {
        if (val == fmt) return name;
    }
    return "unknown";
}

constexpr std::optional<KvFormat> parse_kv_format(std::string_view s) noexcept {
    for (const auto& [name, val] : kv_format_names) {
        if (name == s) return val;
    }
    return std::nullopt;
}

}  // namespace seppia
