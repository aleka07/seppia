#pragma once

#include "seppia/weights.h"

#include <bit>
#include <cstdint>

namespace seppia {

inline float bf16_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

inline uint16_t f32_to_bf16(float value) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float f16_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        uint32_t e = 127 - 14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }
    if (exp == 31) {
        const uint32_t nan_payload = mant ? (0x00400000u | (mant << 13)) : 0u;
        return std::bit_cast<float>(sign | 0x7F800000u | nan_payload);
    }
    return std::bit_cast<float>(sign | ((exp + (127 - 15)) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16(float value) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u >= 0x7F800000u) {
        if (abs_u > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((u >> 13) & 0x03FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half = uint32_t{1} << (shift - 1u);
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t rounded = (mant + (half - 1u) + lsb) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }

    if (abs_u > 0x477FEFFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    const uint32_t exp = (abs_u >> 23) - (127u - 15u);
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t bias = 0x0FFFu + ((mant >> 13) & 1u);
    const uint32_t combined = (exp << 23) + mant + bias;
    return static_cast<uint16_t>(sign | (combined >> 13));
}

inline float fp8_e4m3_to_f32(uint8_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = (bits >> 3) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;

    if (exp == 15 && mant == 7) {
        return std::bit_cast<float>(sign | 0x7FC00000u);
    }
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        uint32_t e = 127 - 6;
        while ((m & 0x08u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x07u;
        return std::bit_cast<float>(sign | (e << 23) | (m << 20));
    }
    return std::bit_cast<float>(sign | ((exp + (127 - 7)) << 23) | (mant << 20));
}

}  // namespace seppia
