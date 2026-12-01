#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::kernels::draft {

inline constexpr std::size_t k_shortlist_capacity = 65536;

#if defined(SEPPIA_HAS_EMBEDDED_SHORTLIST)
std::span<const uint32_t> shortlist_ranks() noexcept;
#else
inline std::span<const uint32_t> shortlist_ranks() noexcept { return {}; }
#endif

}  // namespace seppia::kernels::draft
