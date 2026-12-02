#include "kernels/draft/shortlist.h"

#include <array>
#include <cstring>

namespace seppia::kernels::draft {
namespace {

constexpr uint8_t k_shortlist_bytes[] = {
#embed "draft_shortlist.bin"
};

static_assert(sizeof(k_shortlist_bytes) == k_shortlist_capacity * sizeof(uint32_t));

std::array<uint32_t, k_shortlist_capacity> decode_shortlist() noexcept {
    std::array<uint32_t, k_shortlist_capacity> out{};
    std::memcpy(out.data(), k_shortlist_bytes, sizeof(k_shortlist_bytes));
    return out;
}

}  // namespace

std::span<const uint32_t> shortlist_ranks() noexcept {
    static const std::array<uint32_t, k_shortlist_capacity> ranks = decode_shortlist();
    return ranks;
}

}  // namespace seppia::kernels::draft
