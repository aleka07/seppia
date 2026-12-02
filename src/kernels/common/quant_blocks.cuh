#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define SEPPIA_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_HD inline
#endif

namespace seppia::kernels {

inline constexpr int k_qk_q4_0 = 32;
inline constexpr int k_qk_q5_0 = 32;
inline constexpr int k_qk_q8_0 = 32;
inline constexpr int k_qk_q4_k = 256;
inline constexpr int k_qk_q5_k = 256;
inline constexpr int k_qk_q6_k = 256;
inline constexpr int k_qk_iq4_nl = 32;
inline constexpr int k_qk_iq4_xs = 256;
inline constexpr int k_qk_mxfp4 = 32;
inline constexpr int k_qk_nvfp4 = 64;

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ5_0 {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_0) == 22);

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136);

struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == 17);

struct BlockNVFP4Ggml {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNVFP4Ggml) == 36);
using BlockNvfp4Ggml = BlockNVFP4Ggml;

SEPPIA_HD uint16_t load_u16_unaligned(const void* ptr) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

SEPPIA_HD uint32_t load_u32_unaligned(const void* ptr) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

template <class BlockT>
SEPPIA_HD BlockT load_block_unaligned(const void* base, std::size_t block_idx) {
    BlockT blk{};
    const auto* src = static_cast<const uint8_t*>(base) + block_idx * sizeof(BlockT);
    std::memcpy(&blk, src, sizeof(BlockT));
    return blk;
}

SEPPIA_HD float quant_f16_to_f32(uint16_t bits) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(bits));
#else
    const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
#endif
}

SEPPIA_HD float quant_e8m0_to_f32_half(uint8_t bits) {
    const uint32_t f32 = (bits < 2u) ? (0x00200000u << bits) : (static_cast<uint32_t>(bits - 1u) << 23);
#ifdef __CUDA_ARCH__
    return __uint_as_float(f32);
#else
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
#endif
}

SEPPIA_HD float quant_ue4m3_to_f32(uint8_t bits) {
    const uint8_t mag = bits & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t exp = (mag >> 3) & 0x0Fu;
    const uint32_t mant = mag & 0x07u;
    if (exp == 0) return static_cast<float>(mant) * (1.0f / 512.0f);
    const uint32_t f32 = ((exp + 120u) << 23) | (mant << 20);
#ifdef __CUDA_ARCH__
    return __uint_as_float(f32);
#else
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
#endif
}

SEPPIA_HD int8_t iq4nl_value(uint8_t idx) {
    constexpr uint64_t k_lo = 0xF6EADDCFBFAD9881ULL;
    constexpr uint64_t k_hi = 0x7159453526190D01ULL;
    const uint8_t u = idx & 0x0Fu;
    const uint64_t w = (u & 8u) ? k_hi : k_lo;
    return static_cast<int8_t>((w >> (8u * (u & 7u))) & 0xFFu);
}

SEPPIA_HD int8_t mxfp4_value(uint8_t idx) {
    constexpr uint64_t k_mag = 0x0C08060403020100ULL;
    const uint8_t u = idx & 0x0Fu;
    const int8_t m = static_cast<int8_t>((k_mag >> (8u * (u & 7u))) & 0xFFu);
    return (u & 8u) ? static_cast<int8_t>(-m) : m;
}

SEPPIA_HD float e2m1_value(uint8_t idx) {
    constexpr uint64_t k_mag = 0x0C08060403020100ULL;
    const uint8_t u = idx & 0x0Fu;
    const float v = static_cast<float>((k_mag >> (8u * (u & 7u))) & 0xFFu) * 0.5f;
    return (u & 8u) ? -v : v;
}

SEPPIA_HD void decode_k4_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = scales[j] & 63u;
        m = scales[j + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

SEPPIA_HD void dequant_block(const BlockQ4_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(static_cast<int>(blk.qs[j] & 0x0Fu) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(blk.qs[j] >> 4) - 8) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ5_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const uint32_t qh = load_u32_unaligned(blk.qh);
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
        out[j] = static_cast<float>(static_cast<int>((blk.qs[j] & 0x0Fu) | xh0) - 16) * d;
        out[j + 16] = static_cast<float>(static_cast<int>((blk.qs[j] >> 4) | xh1) - 16) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ8_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 32; ++j) {
        out[j] = static_cast<float>(blk.qs[j]) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ4_K& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const float dmin = quant_f16_to_f32(blk.dmin);
    const uint8_t* q = blk.qs;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(is + 0, blk.scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        decode_k4_scale_min(is + 1, blk.scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            out[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
            out[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
        }
        q += 32;
        is += 2;
    }
}

SEPPIA_HD void dequant_block(const BlockQ5_K& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const float dmin = quant_f16_to_f32(blk.dmin);
    const uint8_t* ql = blk.qs;
    int is = 0;
    uint8_t u1 = 1;
    uint8_t u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(is + 0, blk.scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        decode_k4_scale_min(is + 1, blk.scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            const int hi0 = (blk.qh[l] & u1) ? 16 : 0;
            const int hi1 = (blk.qh[l] & u2) ? 16 : 0;
            out[j + l] = d1 * static_cast<float>((ql[l] & 0x0Fu) + hi0) - m1;
            out[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + hi1) - m2;
        }
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2);
        u2 = static_cast<uint8_t>(u2 << 2);
    }
}

SEPPIA_HD void dequant_block(const BlockQ6_K& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const uint8_t* ql = blk.ql;
    const uint8_t* qh = blk.qh;
    const int8_t* sc = blk.scales;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            out[n + l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            out[n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            out[n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            out[n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

SEPPIA_HD void dequant_block(const BlockIQ4_NL& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>(iq4nl_value(blk.qs[j] & 0x0Fu));
        out[j + 16] = d * static_cast<float>(iq4nl_value(blk.qs[j] >> 4));
    }
}

SEPPIA_HD void dequant_block(const BlockIQ4_XS& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>(((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                        (((blk.scales_h >> (2 * ib)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* q = blk.qs + ib * 16;
        float* yb = out + ib * 32;
        for (int j = 0; j < 16; ++j) {
            yb[j] = dl * static_cast<float>(iq4nl_value(q[j] & 0x0Fu));
            yb[j + 16] = dl * static_cast<float>(iq4nl_value(q[j] >> 4));
        }
    }
}

SEPPIA_HD void dequant_block(const BlockMXFP4& blk, float* out) {
    const float d = quant_e8m0_to_f32_half(blk.e);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(mxfp4_value(blk.qs[j] & 0x0Fu)) * d;
        out[j + 16] = static_cast<float>(mxfp4_value(blk.qs[j] >> 4)) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockNVFP4Ggml& blk, float* out, float global_scale = 1.0f) {
    for (int sb = 0; sb < 4; ++sb) {
        const float scale = quant_ue4m3_to_f32(blk.d[sb]);
        const uint8_t* q = blk.qs + sb * 8;
        float* ys = out + sb * 16;
        for (int j = 0; j < 8; ++j) {
            ys[j] = (e2m1_value(q[j] & 0x0Fu) * scale) * global_scale;
            ys[j + 8] = (e2m1_value(q[j] >> 4) * scale) * global_scale;
        }
    }
}

}  // namespace seppia::kernels

#undef SEPPIA_HD
