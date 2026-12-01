#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace seppia::draft {

inline constexpr int32_t k_image_placeholder_token_id = 200054;

constexpr int32_t sanitize_token_id(int32_t token_id) noexcept {
    return token_id < 0 ? k_image_placeholder_token_id : token_id;
}

inline bool has_negative_tokens(std::span<const int32_t> tokens) noexcept {
    for (int32_t id : tokens) {
        if (id < 0) return true;
    }
    return false;
}

inline void sanitize_tokens(std::span<const int32_t> src, std::vector<int32_t>& dst) {
    dst.resize(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = sanitize_token_id(src[i]);
    }
}

}  // namespace seppia::draft
