#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {

namespace detail {

__device__ __forceinline__ void pack_f32x8_to_bf16x2(const float (&w)[8],
                                                     uint32_t (&out_bf16x2)[4]) {
    out_bf16x2[0] = pack_bf16x2(w[0], w[1]);
    out_bf16x2[1] = pack_bf16x2(w[2], w[3]);
    out_bf16x2[2] = pack_bf16x2(w[4], w[5]);
    out_bf16x2[3] = pack_bf16x2(w[6], w[7]);
}

__device__ __forceinline__ float dot_f32x8_bf16x2(const float (&w)[8],
                                                  const uint32_t (&x_bf16x2)[4]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = fmaf(w[2 * i + 0], bf16_lo_to_f32(x_bf16x2[i]), acc);
        acc = fmaf(w[2 * i + 1], bf16_hi_to_f32(x_bf16x2[i]), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_bf16x2_bf16x2(const uint32_t (&w_bf16x2)[4],
                                                   const uint32_t (&x_bf16x2)[4]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf16_lo_to_f32(w_bf16x2[i]), bf16_lo_to_f32(x_bf16x2[i]), acc);
        acc = fmaf(bf16_hi_to_f32(w_bf16x2[i]), bf16_hi_to_f32(x_bf16x2[i]), acc);
    }
    return acc;
}

// Bit-places E4M3 into BF16 (val * 2^-120, subnormals preserved); FMA by 2^120 (+ -0.0) is exact.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_perm(uint32_t word, uint32_t perm) {
    const uint32_t w = __byte_perm(word, 0u, perm);
    const uint32_t b = ((w << 4) & 0x07F007F0u) | ((w << 8) & 0x80008000u);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(b), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ uint32_t e4m3_lo_to_bf16x2(uint32_t word) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    return fp8x::e4m3x2_to_bf16x2(word & 0xFFFFu);
#else
    return e4m3x2_to_bf16x2_perm(word, 0x4140u);
#endif
}

__device__ __forceinline__ uint32_t e4m3_hi_to_bf16x2(uint32_t word) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    return fp8x::e4m3x2_to_bf16x2(word >> 16);
#else
    return e4m3x2_to_bf16x2_perm(word, 0x4342u);
#endif
}

__device__ __forceinline__ void unpack_e4m3_x16_fast(const uint4& v, float (&out)[16]) {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = e4m3_lo_to_bf16x2(words[i]);
        const uint32_t hi = e4m3_hi_to_bf16x2(words[i]);
        out[4 * i + 0] = bf16_lo_to_f32(lo);
        out[4 * i + 1] = bf16_hi_to_f32(lo);
        out[4 * i + 2] = bf16_lo_to_f32(hi);
        out[4 * i + 3] = bf16_hi_to_f32(hi);
    }
}

}  // namespace detail

template <weights::DenseFormat Fmt>
struct WeightTile;

template <>
struct WeightTile<weights::DenseFormat::bf16> {
    static constexpr int k_block_k = 8;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        uint4 raw;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const auto* base = static_cast<const uint16_t*>(w.data);
        const std::size_t off = static_cast<std::size_t>(phys_row) * w.cols +
                                static_cast<std::size_t>(block_idx) * 8;
        return BlockState{__ldg(reinterpret_cast<const uint4*>(base + off))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        (void)sub_k;
        unpack_bf16x8(st.raw, out);
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        (void)sub_k;
        out_bf16x2[0] = st.raw.x;
        out_bf16x2[1] = st.raw.y;
        out_bf16x2[2] = st.raw.z;
        out_bf16x2[3] = st.raw.w;
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        (void)sub_k;
        const uint32_t wv[4] = {st.raw.x, st.raw.y, st.raw.z, st.raw.w};
        return detail::dot_bf16x2_bf16x2(wv, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::fp8> {
    static constexpr int k_block_k = 16;
    static constexpr bool k_has_row_scale = true;

    struct BlockState {
        uint4 raw;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense& w, int phys_row) {
        return __ldg(static_cast<const float*>(w.scales) + phys_row);
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const auto* base = static_cast<const uint8_t*>(w.data);
        const std::size_t off = static_cast<std::size_t>(phys_row) * w.cols +
                                static_cast<std::size_t>(block_idx) * 16;
        return BlockState{__ldg(reinterpret_cast<const uint4*>(base + off))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const uint32_t w0 = sub_k == 0 ? st.raw.x : st.raw.z;
        const uint32_t w1 = sub_k == 0 ? st.raw.y : st.raw.w;
        fp8x::unpack_e4m3x4(w0, out + 0);
        fp8x::unpack_e4m3x4(w1, out + 4);
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        const uint32_t w0 = sub_k == 0 ? st.raw.x : st.raw.z;
        const uint32_t w1 = sub_k == 0 ? st.raw.y : st.raw.w;
        out_bf16x2[0] = detail::e4m3_lo_to_bf16x2(w0);
        out_bf16x2[1] = detail::e4m3_hi_to_bf16x2(w0);
        out_bf16x2[2] = detail::e4m3_lo_to_bf16x2(w1);
        out_bf16x2[3] = detail::e4m3_hi_to_bf16x2(w1);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::int8> {
    static constexpr int k_block_k = 16;
    static constexpr bool k_has_row_scale = true;

    struct BlockState {
        uint4 raw;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense& w, int phys_row) {
        return __ldg(static_cast<const float*>(w.scales) + phys_row) * k_int8_sm_unit;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const auto* base = static_cast<const uint8_t*>(w.data);
        const std::size_t off = static_cast<std::size_t>(phys_row) * w.cols +
                                static_cast<std::size_t>(block_idx) * 16;
        return BlockState{__ldg(reinterpret_cast<const uint4*>(base + off))};
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        const uint32_t w0 = sub_k == 0 ? st.raw.x : st.raw.z;
        const uint32_t w1 = sub_k == 0 ? st.raw.y : st.raw.w;
        out_bf16x2[0] = i8_sm_lo_to_bf16x2(w0);
        out_bf16x2[1] = i8_sm_hi_to_bf16x2(w0);
        out_bf16x2[2] = i8_sm_lo_to_bf16x2(w1);
        out_bf16x2[3] = i8_sm_hi_to_bf16x2(w1);
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        uint32_t bf[4];
        decode8(st, sub_k, bf);
        out[0] = bf16_lo_to_f32(bf[0]);
        out[1] = bf16_hi_to_f32(bf[0]);
        out[2] = bf16_lo_to_f32(bf[1]);
        out[3] = bf16_hi_to_f32(bf[1]);
        out[4] = bf16_lo_to_f32(bf[2]);
        out[5] = bf16_hi_to_f32(bf[2]);
        out[6] = bf16_lo_to_f32(bf[3]);
        out[7] = bf16_hi_to_f32(bf[3]);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        uint32_t bf[4];
        decode8(st, sub_k, bf);
        return detail::dot_bf16x2_bf16x2(bf, x_bf16x2);
    }
};

// GPTQ INT4 (group_elems == 128): byte-only loads for packed 4-bit zeros handle odd ceil_div(groups, 2) row strides.
template <>
struct WeightTile<weights::DenseFormat::int4> {
    static constexpr int k_block_k = 128;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint32_t* words;
        float scale;
        float neg_zero_scale;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const int num_groups = w.cols / 128;
        const auto* qwords = static_cast<const uint32_t*>(w.data);
        const auto* scales_h = static_cast<const uint16_t*>(w.scales);
        const float scale = quant_f16_to_f32(
            __ldg(scales_h + static_cast<std::size_t>(phys_row) * num_groups + block_idx));
        float zero = 8.0f;
        if (w.zeros != nullptr) {
            const auto* zbytes = static_cast<const uint8_t*>(w.zeros);
            const std::size_t zstride = static_cast<std::size_t>((num_groups + 1) / 2);
            const uint8_t zb = __ldg(zbytes + static_cast<std::size_t>(phys_row) * zstride +
                                     static_cast<std::size_t>(block_idx >> 1));
            const uint8_t zn = (block_idx & 1) ? static_cast<uint8_t>(zb >> 4)
                                               : static_cast<uint8_t>(zb & 0x0Fu);
            zero = static_cast<float>(zn);
        }
        const std::size_t word_off = static_cast<std::size_t>(phys_row) * (w.cols / 8) +
                                     static_cast<std::size_t>(block_idx) * 16;
        return BlockState{qwords + word_off, scale, -zero * scale};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const uint32_t word = __ldg(st.words + (sub_k >> 3));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = (word >> (4 * i)) & 0x0Fu;
            out[i] = fmaf(static_cast<float>(q), st.scale, st.neg_zero_scale);
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q4_0> {
    static constexpr int k_block_k = k_qk_q4_0;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* qs;
        float d;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockQ4_0);
        return BlockState{ptr + 2, quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const bool hi = sub_k >= 16;
        const int base = hi ? (sub_k - 16) : sub_k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(st.qs + base + i);
            const int q = hi ? static_cast<int>(b >> 4) : static_cast<int>(b & 0x0Fu);
            out[i] = static_cast<float>(q - 8) * st.d;
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q5_0> {
    static constexpr int k_block_k = k_qk_q5_0;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* qs;
        uint32_t qh;
        float d;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockQ5_0);
        return BlockState{ptr + 6, load_u32_unaligned(ptr + 2),
                          quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const bool hi = sub_k >= 16;
        const int base = hi ? (sub_k - 16) : sub_k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = base + i;
            const uint8_t b = __ldg(st.qs + j);
            const uint8_t xh = hi ? static_cast<uint8_t>((st.qh >> (j + 12)) & 0x10u)
                                  : static_cast<uint8_t>(((st.qh >> j) << 4) & 0x10u);
            const uint8_t nib = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
            out[i] = static_cast<float>(static_cast<int>(nib | xh) - 16) * st.d;
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q8_0> {
    static constexpr int k_block_k = k_qk_q8_0;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const int8_t* qs;
        float d;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockQ8_0);
        return BlockState{reinterpret_cast<const int8_t*>(ptr + 2),
                          quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<float>(__ldg(st.qs + sub_k + i)) * st.d;
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q4_k> {
    static constexpr int k_block_k = k_qk_q4_k;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* qs;
        const uint8_t* scales;
        float d;
        float dmin;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockQ4_K);
        return BlockState{ptr + 16, ptr + 4, quant_f16_to_f32(load_u16_unaligned(ptr)),
                          quant_f16_to_f32(load_u16_unaligned(ptr + 2))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int chunk64 = sub_k >> 6;
        const int half32 = (sub_k >> 5) & 1;
        const int off32 = sub_k & 31;
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(chunk64 * 2 + half32, st.scales, sc, m);
        const float ds = st.d * static_cast<float>(sc);
        const float ms = st.dmin * static_cast<float>(m);
        const uint8_t* q = st.qs + chunk64 * 32 + off32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(q + i);
            const uint8_t nib = half32 ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
            out[i] = ds * static_cast<float>(nib) - ms;
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q5_k> {
    static constexpr int k_block_k = k_qk_q5_k;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* qh;
        const uint8_t* qs;
        const uint8_t* scales;
        float d;
        float dmin;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockQ5_K);
        return BlockState{ptr + 16, ptr + 48, ptr + 4, quant_f16_to_f32(load_u16_unaligned(ptr)),
                          quant_f16_to_f32(load_u16_unaligned(ptr + 2))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int chunk64 = sub_k >> 6;
        const int half32 = (sub_k >> 5) & 1;
        const int off32 = sub_k & 31;
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(chunk64 * 2 + half32, st.scales, sc, m);
        const float ds = st.d * static_cast<float>(sc);
        const float ms = st.dmin * static_cast<float>(m);
        const uint8_t ubit = static_cast<uint8_t>(1u << (chunk64 * 2 + half32));
        const uint8_t* ql = st.qs + chunk64 * 32 + off32;
        const uint8_t* qh = st.qh + off32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(ql + i);
            const int lo = half32 ? static_cast<int>(b >> 4) : static_cast<int>(b & 0x0Fu);
            const int hi = (__ldg(qh + i) & ubit) ? 16 : 0;
            out[i] = ds * static_cast<float>(lo + hi) - ms;
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q6_k> {
    static constexpr int k_block_k = k_qk_q6_k;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* blk;
        float d;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockQ6_K);
        return BlockState{ptr, quant_f16_to_f32(load_u16_unaligned(ptr + 208))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int half128 = sub_k >> 7;
        const int quad32 = (sub_k >> 5) & 3;
        const int l0 = sub_k & 31;
        const uint8_t* ql = st.blk + half128 * 64 + ((quad32 & 1) ? 32 : 0) + l0;
        const uint8_t* qh = st.blk + 128 + half128 * 32 + l0;
        const auto* sc_ptr = reinterpret_cast<const int8_t*>(st.blk + 192) + half128 * 8;
        const int is = l0 >> 4;
        const float ds = st.d * static_cast<float>(__ldg(sc_ptr + is + 2 * quad32));
        const int qh_shift = 2 * quad32;
        const bool hi_nib = quad32 >= 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t lb = __ldg(ql + i);
            const uint8_t low4 = hi_nib ? static_cast<uint8_t>(lb >> 4) : static_cast<uint8_t>(lb & 0x0Fu);
            const uint8_t hi2 = static_cast<uint8_t>((__ldg(qh + i) >> qh_shift) & 3u);
            const int q = static_cast<int>(low4 | (hi2 << 4)) - 32;
            out[i] = ds * static_cast<float>(q);
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::iq4_nl> {
    static constexpr int k_block_k = k_qk_iq4_nl;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* qs;
        float d;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockIQ4_NL);
        return BlockState{ptr + 2, quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const bool hi = sub_k >= 16;
        const int base = hi ? (sub_k - 16) : sub_k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(st.qs + base + i);
            const uint8_t nib = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
            out[i] = st.d * static_cast<float>(iq4nl_value(nib));
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::iq4_xs> {
    static constexpr int k_block_k = k_qk_iq4_xs;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* qs;
        uint32_t scales_l;
        uint16_t scales_h;
        float d;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockIQ4_XS);
        return BlockState{ptr + 8, load_u32_unaligned(ptr + 4), load_u16_unaligned(ptr + 2),
                          quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int ib = sub_k >> 5;
        const int rem = sub_k & 31;
        const int ls = static_cast<int>(((st.scales_l >> (4 * ib)) & 0x0Fu) |
                                        (((st.scales_h >> (2 * ib)) & 3u) << 4));
        const float dl = st.d * static_cast<float>(ls - 32);
        const bool hi = rem >= 16;
        const uint8_t* q = st.qs + ib * 16 + (hi ? (rem - 16) : rem);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(q + i);
            const uint8_t nib = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
            out[i] = dl * static_cast<float>(iq4nl_value(nib));
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::mxfp4> {
    static constexpr int k_block_k = k_qk_mxfp4;
    static constexpr bool k_has_row_scale = false;

    struct BlockState {
        const uint8_t* qs;
        float d;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t idx =
            static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
        const auto* ptr = static_cast<const uint8_t*>(w.data) + idx * sizeof(BlockMXFP4);
        return BlockState{ptr + 1, quant_e8m0_to_f32_half(__ldg(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const bool hi = sub_k >= 16;
        const int base = hi ? (sub_k - 16) : sub_k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(st.qs + base + i);
            const uint8_t nib = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
            out[i] = static_cast<float>(mxfp4_value(nib)) * st.d;
        }
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

}  // namespace seppia::kernels::dense
