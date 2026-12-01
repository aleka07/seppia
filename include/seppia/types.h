#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

struct CUstream_st;

namespace seppia {

using Stream = CUstream_st*;

// Contiguous or 2D-strided device memory span.
// stride_bytes == 0 means tightly packed (equivalent to stride_bytes == row_bytes).
// packed_bytes() returns payload bytes copied across `rows`, ignoring inter-row stride padding.
template <class Ptr>
struct BasicDeviceSpan {
    Ptr ptr = nullptr;
    std::size_t row_bytes = 0;
    std::size_t stride_bytes = 0;
    std::size_t rows = 0;

    constexpr std::size_t effective_stride_bytes() const noexcept {
        return stride_bytes == 0 ? row_bytes : stride_bytes;
    }

    constexpr std::size_t packed_bytes() const noexcept { return row_bytes * rows; }

    template <class OtherPtr>
        requires(std::is_same_v<Ptr, const void*> && std::is_same_v<OtherPtr, void*>)
    constexpr BasicDeviceSpan(BasicDeviceSpan<OtherPtr> other) noexcept
        : ptr(other.ptr),
          row_bytes(other.row_bytes),
          stride_bytes(other.stride_bytes),
          rows(other.rows) {}

    constexpr BasicDeviceSpan() noexcept = default;
    constexpr BasicDeviceSpan(Ptr p, std::size_t rb, std::size_t sb = 0, std::size_t r = 1) noexcept
        : ptr(p), row_bytes(rb), stride_bytes(sb), rows(r) {}
};

using DeviceSpan = BasicDeviceSpan<void*>;
using ConstDeviceSpan = BasicDeviceSpan<const void*>;

static_assert(std::is_trivially_copyable_v<DeviceSpan>);
static_assert(std::is_trivially_copyable_v<ConstDeviceSpan>);

template <class Enum, std::size_t N>
constexpr std::string_view lookup_name(
    const std::array<std::pair<std::string_view, Enum>, N>& table, Enum val) noexcept {
    for (const auto& [name, entry] : table) {
        if (entry == val) return name;
    }
    return "unknown";
}

template <class Enum, std::size_t N>
constexpr std::optional<Enum> lookup_value(
    const std::array<std::pair<std::string_view, Enum>, N>& table, std::string_view key) noexcept {
    for (const auto& [name, entry] : table) {
        if (name == key) return entry;
    }
    return std::nullopt;
}

}  // namespace seppia
