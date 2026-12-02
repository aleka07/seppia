#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::detail {

inline constexpr int k_h = arch::k_hidden;
inline constexpr int k_i = arch::k_inter;
inline constexpr int k_topk = arch::k_top_k;
inline constexpr int k_max_m = k_max_decode_m;
inline constexpr int k_tile = k_tile_rows_decode;
inline constexpr int k_up_warps = k_h / 128;
inline constexpr int k_up_slot_div = 4;
inline constexpr int k_down_groups = k_i / 128;
inline constexpr int k_down_par = 2;
inline constexpr int k_down_warps = k_down_groups * k_down_par;
inline constexpr int k_split_warps = k_down_groups;
inline constexpr int k_split_slot_div = 4;

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ void f16x2_from_e2m1x4(uint32_t w, uint32_t (&h)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
}
#endif

struct Nvfp4Lut {
    uint32_t l0;
    uint32_t l1;
    uint32_t h0;
    uint32_t h1;
};

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ Nvfp4Lut make_nvfp4_lut(float s, float f) {
    const float a = s * f;
    const float b = (1.5f * s) * f;
    const uint32_t w0 = pack_bf16x2_rn(0.0f, 0.5f * a);
    const uint32_t w1 = pack_bf16x2_rn(a, b);
    const uint32_t w2 = pack_bf16x2_rn(2.0f * a, 2.0f * b);
    const uint32_t w3 = pack_bf16x2_rn(4.0f * a, 4.0f * b);
    return Nvfp4Lut{prmt(w0, w1, 0x6420), prmt(w2, w3, 0x6420),
                    prmt(w0, w1, 0x7531), prmt(w2, w3, 0x7531)};
}

// Masking to 0x77777777 prevents prmt sign-extension; sign nibbles XOR bit 15 of BF16 high bytes.
__device__ __forceinline__ void lut_word(uint32_t w, const Nvfp4Lut& t, uint32_t* o) {
    const uint32_t sel = w & 0x77777777u;
    const uint32_t lo03 = prmt(t.l0, t.l1, sel);
    const uint32_t lo47 = prmt(t.l0, t.l1, sel >> 16);
    uint32_t hi03 = prmt(t.h0, t.h1, sel);
    uint32_t hi47 = prmt(t.h0, t.h1, sel >> 16);
    const uint32_t x03 = prmt(w, 0u, 0x1100);
    const uint32_t x47 = prmt(w, 0u, 0x3322);
    hi03 ^= ((x03 << 4) & 0x00800080u) | (x03 & 0x80008000u);
    hi47 ^= ((x47 << 4) & 0x00800080u) | (x47 & 0x80008000u);
    o[0] = prmt(lo03, hi03, 0x5140);
    o[1] = prmt(lo03, hi03, 0x7362);
    o[2] = prmt(lo47, hi47, 0x5140);
    o[3] = prmt(lo47, hi47, 0x7362);
}

template <int k_fmt>
struct FastChunk;

template <>
struct FastChunk<0> {
    uint4 q;
    uint16_t s;
};

template <>
struct FastChunk<1> {
    uint4 q0;
    uint4 q1;
    uint8_t s;
};

template <int k_fmt>
struct FastLayout {
    __host__ __device__ static constexpr int code_bytes(int k) { return k_fmt == 0 ? k / 2 : k; }
    __host__ __device__ static constexpr int scale_bytes(int k) { return k_fmt == 0 ? k / 16 : k / 32; }
};

template <int k_fmt, l2::Evict E>
__device__ __forceinline__ FastChunk<k_fmt> load_fast_chunk(const uint8_t* codes,
                                                            const uint8_t* scales, int c,
                                                            uint64_t pol) {
    FastChunk<k_fmt> ch;
    if constexpr (k_fmt == 0) {
        ch.q = l2::ld_stream_256b<E>(codes + 16 * c, pol);
        ch.s = l2::ld_u16_hinted<E>(scales + 2 * c, pol);
    } else {
        ch.q0 = l2::ld_stream_256b<E>(codes + 32 * c, pol);
        ch.q1 = l2::ld_stream_256b<E>(codes + 32 * c + 16, pol);
        ch.s = l2::ld_u8_hinted<E>(scales + c, pol);
    }
    return ch;
}

__device__ __forceinline__ void decode_fast_chunk(const FastChunk<0>& ch, float factor,
                                                  uint32_t (&o)[16]) {
    const uint32_t s2 = fp8x::e4m3x2_to_f16x2(ch.s);
    const __half2 sc = *reinterpret_cast<const __half2*>(&s2);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    const __half2 slo = __low2half2(sc);
    const __half2 shi = __high2half2(sc);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        f16x2_from_e2m1x4(words[w], h);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), w < 2 ? slo : shi);
            const float2 v = __half22float2(cs);
            o[4 * w + b] = pack_bf16x2(v.x * factor, v.y * factor);
        }
    }
#else
    const float2 sf = __half22float2(sc);
    const Nvfp4Lut tlo = make_nvfp4_lut(sf.x, factor);
    const Nvfp4Lut thi = make_nvfp4_lut(sf.y, factor);
    lut_word(ch.q.x, tlo, o);
    lut_word(ch.q.y, tlo, o + 4);
    lut_word(ch.q.z, thi, o + 8);
    lut_word(ch.q.w, thi, o + 12);
#endif
}

__device__ __forceinline__ void decode_fast_chunk(const FastChunk<1>& ch, float /*factor*/,
                                                  uint32_t (&o)[16]) {
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    // E4M3 fields placed in BF16 read as code*2^-120; multiplying by 2^120 then 2^(s-127) is exact.
    const __nv_bfloat162 up = __bfloat162bfloat162(__ushort_as_bfloat16(static_cast<uint16_t>(247u << 7)));
    const __nv_bfloat162 sc2 = __bfloat162bfloat162(__ushort_as_bfloat16(
        ch.s ? static_cast<uint16_t>(static_cast<uint32_t>(ch.s) << 7) : static_cast<uint16_t>(0x0040u)));
#pragma unroll
    for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t t = prmt(words[w], 0u, hh ? 0x4342u : 0x4140u);
            const uint32_t b = ((t << 4) & 0x07F007F0u) | ((t << 8) & 0x80008000u);
            const __nv_bfloat162 v =
                __hmul2(__hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), up), sc2);
            o[2 * w + hh] = *reinterpret_cast<const uint32_t*>(&v);
        }
    }
}

template <int k_fmt>
struct FastFrag {
    FastChunk<k_fmt> r0;
    FastChunk<k_fmt> r1;
    uint32_t x[16];
    float factor;
};

template <int k_fmt, int k_k, l2::Evict E>
__device__ __forceinline__ void load_fast_w(FastFrag<k_fmt>& f, const uint8_t* codes0,
                                            const uint8_t* scales0, const uint8_t* codes1,
                                            const uint8_t* scales1, int c, float factor,
                                            uint64_t pol) {
    (void)k_k;
    f.r0 = load_fast_chunk<k_fmt, E>(codes0, scales0, c, pol);
    f.r1 = load_fast_chunk<k_fmt, E>(codes1, scales1, c, pol);
    f.factor = factor;
}

template <int k_fmt>
__device__ __forceinline__ void load_fast_x(FastFrag<k_fmt>& f, const uint16_t* xrow, int c) {
    if (xrow != nullptr) {
        const auto* xp = reinterpret_cast<const uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = pdl_load_dep_u4(xp + 16 * v);
            f.x[4 * v + 0] = q.x;
            f.x[4 * v + 1] = q.y;
            f.x[4 * v + 2] = q.z;
            f.x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0;
    }
}

template <int k_fmt>
__device__ __forceinline__ void mma_fast_frag(const FastFrag<k_fmt>& f, float (&d)[4]) {
    uint32_t a[16];
    uint32_t b[16];
    decode_fast_chunk(f.r0, f.factor, a);
    decode_fast_chunk(f.r1, f.factor, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t am[4] = {a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1]};
        mma_m16n8k16_bf16(d, am, f.x[2 * i], f.x[2 * i + 1]);
    }
}

__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lo == e);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, hi == e);
    return static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
}

__device__ __forceinline__ float softcapped_swiglu(float gate_f32, float up_f32) {
    const float gate = round_bf16(gate_f32);
    const float up = round_bf16(up_f32);
    const float sig = 1.0f / (1.0f + expf(-gate));
    return __fmul_rn(__fmul_rn(tanhf(gate * 0.25f) * 4.0f, sig), tanhf(up * 0.04f) * 25.0f);
}

__host__ __device__ constexpr int expert_block_qk(weights::ExpertFormat fmt) noexcept {
    switch (fmt) {
        case weights::ExpertFormat::nvfp4:  return 16;
        case weights::ExpertFormat::mxfp8:  return 32;
        case weights::ExpertFormat::bf16:   return 1;
        case weights::ExpertFormat::fp8:    return 1;
        case weights::ExpertFormat::int8:   return 1;
        case weights::ExpertFormat::q4_0:   return 32;
        case weights::ExpertFormat::q5_0:   return 32;
        case weights::ExpertFormat::q8_0:   return 32;
        case weights::ExpertFormat::q4_k:   return 256;
        case weights::ExpertFormat::q5_k:   return 256;
        case weights::ExpertFormat::q6_k:   return 256;
        case weights::ExpertFormat::iq4_nl: return 32;
        case weights::ExpertFormat::iq4_xs: return 256;
        case weights::ExpertFormat::mxfp4:  return 32;
    }
    return 1;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(weights::ExpertFormat fmt,
                                                           int cols) noexcept {
    const auto c = static_cast<std::size_t>(cols);
    switch (fmt) {
        case weights::ExpertFormat::nvfp4:  return c / 2;
        case weights::ExpertFormat::mxfp8:  return c;
        case weights::ExpertFormat::bf16:   return c * 2;
        case weights::ExpertFormat::fp8:    return c;
        case weights::ExpertFormat::int8:   return c;
        case weights::ExpertFormat::q4_0:   return (c / 32) * sizeof(BlockQ4_0);
        case weights::ExpertFormat::q5_0:   return (c / 32) * sizeof(BlockQ5_0);
        case weights::ExpertFormat::q8_0:   return (c / 32) * sizeof(BlockQ8_0);
        case weights::ExpertFormat::q4_k:   return (c / 256) * sizeof(BlockQ4_K);
        case weights::ExpertFormat::q5_k:   return (c / 256) * sizeof(BlockQ5_K);
        case weights::ExpertFormat::q6_k:   return (c / 256) * sizeof(BlockQ6_K);
        case weights::ExpertFormat::iq4_nl: return (c / 32) * sizeof(BlockIQ4_NL);
        case weights::ExpertFormat::iq4_xs: return (c / 256) * sizeof(BlockIQ4_XS);
        case weights::ExpertFormat::mxfp4:  return (c / 32) * sizeof(BlockMXFP4);
    }
    return 0;
}

template <weights::ExpertFormat k_fmt>
__device__ __forceinline__ void decode_row_chunk32(const uint8_t* row_data, const void* scales,
                                                   const float* factors, int expert_idx,
                                                   std::size_t global_row, int k_cols, int chunk32,
                                                   uint32_t (&out_bf16x2)[16]) {
    if constexpr (k_fmt == weights::ExpertFormat::nvfp4) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 16);
        FastChunk<0> ch;
        ch.q = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 16);
        ch.s = load_u16_unaligned(sc_row + static_cast<std::size_t>(chunk32) * 2);
        decode_fast_chunk(ch, factors[expert_idx], out_bf16x2);
    } else if constexpr (k_fmt == weights::ExpertFormat::mxfp8) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 32);
        FastChunk<1> ch;
        ch.q0 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        ch.q1 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32 + 16);
        ch.s = sc_row[chunk32];
        decode_fast_chunk(ch, 1.0f, out_bf16x2);
    } else if constexpr (k_fmt == weights::ExpertFormat::bf16) {
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 q = src[i];
            out_bf16x2[4 * i + 0] = q.x;
            out_bf16x2[4 * i + 1] = q.y;
            out_bf16x2[4 * i + 2] = q.z;
            out_bf16x2[4 * i + 3] = q.w;
        }
    } else if constexpr (k_fmt == weights::ExpertFormat::fp8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        const uint4 q0 = src[0];
        const uint4 q1 = src[1];
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float2 lo = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            const float2 hi = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
            out_bf16x2[2 * w + 0] = pack_bf16x2(lo.x * sc, lo.y * sc);
            out_bf16x2[2 * w + 1] = pack_bf16x2(hi.x * sc, hi.y * sc);
        }
    } else if constexpr (k_fmt == weights::ExpertFormat::int8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const int8_t*>(row_data + static_cast<std::size_t>(chunk32) * 32);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(static_cast<float>(src[2 * i]) * sc,
                                        static_cast<float>(src[2 * i + 1]) * sc);
        }
    } else {
        float vals[32];
        if constexpr (k_fmt == weights::ExpertFormat::q4_0) {
            const BlockQ4_0 blk = load_block_unaligned<BlockQ4_0>(row_data, static_cast<std::size_t>(chunk32));
            dequant_block(blk, vals);
        } else if constexpr (k_fmt == weights::ExpertFormat::q5_0) {
            const BlockQ5_0 blk = load_block_unaligned<BlockQ5_0>(row_data, static_cast<std::size_t>(chunk32));
            dequant_block(blk, vals);
        } else if constexpr (k_fmt == weights::ExpertFormat::q8_0) {
            const BlockQ8_0 blk = load_block_unaligned<BlockQ8_0>(row_data, static_cast<std::size_t>(chunk32));
            dequant_block(blk, vals);
        } else if constexpr (k_fmt == weights::ExpertFormat::iq4_nl) {
            const BlockIQ4_NL blk = load_block_unaligned<BlockIQ4_NL>(row_data, static_cast<std::size_t>(chunk32));
            dequant_block(blk, vals);
        } else if constexpr (k_fmt == weights::ExpertFormat::mxfp4) {
            const BlockMXFP4 blk = load_block_unaligned<BlockMXFP4>(row_data, static_cast<std::size_t>(chunk32));
            dequant_block(blk, vals);
        } else if constexpr (k_fmt == weights::ExpertFormat::q4_k) {
            const int sb = chunk32 >> 3;
            const int sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ4_K);
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const float dmin = quant_f16_to_f32(load_u16_unaligned(blk + 2));
            uint8_t sc = 0;
            uint8_t m = 0;
            decode_k4_scale_min(sub, blk + 4, sc, m);
            const float d_sub = d * static_cast<float>(sc);
            const float m_sub = dmin * static_cast<float>(m);
            const uint8_t* q = blk + 16 + (sub >> 1) * 32;
            const bool hi_nib = (sub & 1) != 0;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const uint8_t qv = hi_nib ? static_cast<uint8_t>(q[l] >> 4)
                                          : static_cast<uint8_t>(q[l] & 0x0Fu);
                vals[l] = d_sub * static_cast<float>(qv) - m_sub;
            }
        } else if constexpr (k_fmt == weights::ExpertFormat::q5_k) {
            const int sb = chunk32 >> 3;
            const int sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const float dmin = quant_f16_to_f32(load_u16_unaligned(blk + 2));
            uint8_t sc = 0;
            uint8_t m = 0;
            decode_k4_scale_min(sub, blk + 4, sc, m);
            const float d_sub = d * static_cast<float>(sc);
            const float m_sub = dmin * static_cast<float>(m);
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48 + (sub >> 1) * 32;
            const bool hi_nib = (sub & 1) != 0;
            const uint8_t u_mask = static_cast<uint8_t>(1u << sub);
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int lo = hi_nib ? static_cast<int>(ql[l] >> 4)
                                      : static_cast<int>(ql[l] & 0x0Fu);
                const int hi = (qh[l] & u_mask) ? 16 : 0;
                vals[l] = d_sub * static_cast<float>(lo + hi) - m_sub;
            }
        } else if constexpr (k_fmt == weights::ExpertFormat::q6_k) {
            const int sb = chunk32 >> 3;
            const int sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
            const int half = sub >> 2;
            const int q_idx = sub & 3;
            const uint8_t* ql = blk + half * 64 + ((q_idx & 1) ? 32 : 0);
            const uint8_t* qh = blk + 128 + half * 32;
            const auto* sc_base = reinterpret_cast<const int8_t*>(blk + 192) + half * 8 + q_idx * 2;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk + 208));
            const bool hi_nib = q_idx >= 2;
            const int qh_shift = q_idx * 2;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const uint8_t lo4 = hi_nib ? static_cast<uint8_t>(ql[l] >> 4)
                                           : static_cast<uint8_t>(ql[l] & 0x0Fu);
                const uint8_t hi2 = static_cast<uint8_t>((qh[l] >> qh_shift) & 3u);
                const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
                vals[l] = d * static_cast<float>(sc_base[is]) * static_cast<float>(q);
            }
        } else if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
            const int sb = chunk32 >> 3;
            const int ib = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint16_t scales_h = load_u16_unaligned(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = blk + 8 + ib * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                vals[j] = dl * static_cast<float>(iq4nl_value(q[j] & 0x0Fu));
                vals[j + 16] = dl * static_cast<float>(iq4nl_value(q[j] >> 4));
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(vals[2 * i], vals[2 * i + 1]);
        }
    }
}


template <int k_fmt, bool k_split, bool k_loop, l2::Evict E, bool k_sm120a>
__global__ void __launch_bounds__(k_up_warps * 32)
moe_up_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                   const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                   const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    (void)k_sm120a;
    constexpr int k_k = k_h;
    constexpr int k_r = 2 * k_i;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint64_t pol = l2::policy<E>();

    auto run = [&](int e, uint64_t mask) {
        const std::size_t row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                                         : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
        const std::size_t row1 = k_split ? (row0 + k_i) : (row0 + 8);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, k_k, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                                   ws + row1 * k_sb, 4 * warp + t, k_fmt == 0 ? wfactor[e] : 1.0f,
                                   pol);
        load_fast_x(f, on ? x + static_cast<std::size_t>(g) * k_k : nullptr, 4 * warp + t);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);

#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < 32) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ww = 0; ww < k_up_warps; ++ww) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            }
            tile_out[g][2 * t] = s[0];
            tile_out[g][2 * t + 1] = s[1];
            tile_out[g + 8][2 * t] = s[2];
            tile_out[g + 8][2 * t + 1] = s[3];
        }
        __syncthreads();
        if (threadIdx.x < (k_tile / 2) * k_max_m) {
            const int p = threadIdx.x & 7;
            const int n = threadIdx.x >> 3;
            uint32_t kmask = n < m ? static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu) : 0u;
            if (kmask != 0u) {
                const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
                const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
                const uint16_t ab = f32_to_bf16_bits(softcapped_swiglu(gate, up));
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1;
                    out[(static_cast<std::size_t>(n) * k_topk + k) * k_i + tile * 8 + p] = ab;
                }
            }
        }
    };

    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
        run(e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) run(e, mask);
        }
    }
}

__device__ __forceinline__ void apply_down_epilogue(int tile, int m,
                                                    const float (&sbuf)[k_max_m][k_tile],
                                                    const float* __restrict__ conv_w,
                                                    float* __restrict__ conv_state,
                                                    float* __restrict__ out,
                                                    float* __restrict__ conv_hist) {
    if (threadIdx.x >= k_tile) return;
    const int ch = tile * k_tile + threadIdx.x;
    if (conv_w == nullptr) {
#pragma unroll
        for (int mm = 0; mm < k_max_m; ++mm) {
            if (mm < m) out[static_cast<std::size_t>(mm) * k_h + ch] = sbuf[mm][threadIdx.x];
        }
        return;
    }

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    float ext[k_max_m + 3];
    ext[0] = pdl_load_dep_f32(conv_state + ch);
    ext[1] = pdl_load_dep_f32(conv_state + k_h + ch);
    ext[2] = pdl_load_dep_f32(conv_state + 2 * k_h + ch);
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) ext[mm + 3] = mm < m ? sbuf[mm][threadIdx.x] : 0.0f;
    constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) {
            float acc = __fmul_rn(cw.x, ext[mm]);
            acc = __fadd_rn(acc, __fmul_rn(cw.y, ext[mm + 1]));
            acc = __fadd_rn(acc, __fmul_rn(cw.z, ext[mm + 2]));
            acc = __fadd_rn(acc, __fmul_rn(cw.w, ext[mm + 3]));
            out[static_cast<std::size_t>(mm) * k_h + ch] =
                __fmul_rn(__fadd_rn(acc, ext[mm + 3]), k_inv_sqrt5);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * k_h + ch] = ext[mm + 3];
        }
    }
    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float v = ext[j];
#pragma unroll
        for (int mm = 1; mm <= k_max_m; ++mm) v = mm <= m ? ext[mm + j] : v;
        conv_state[j * k_h + ch] = v;
    }
}

__device__ __forceinline__ std::size_t down_y_offset(int tile, int slot, int r, int n, int m) {
    return ((static_cast<std::size_t>(tile) * (k_topk * m) + slot) * k_tile + r) * m + n;
}

template <int k_fmt, l2::Evict E, bool k_sm120a>
__global__ void __launch_bounds__(k_down_warps * 32)
moe_down_fused_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           int m, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ out,
                           float* __restrict__ conv_hist) {
    (void)k_sm120a;
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float part[k_down_warps][32][4];
    __shared__ float ybuf[k_topk * k_max_m][k_tile][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ unsigned long long umask[k_topk * k_max_m];
    __shared__ uint8_t slot_u[k_topk * k_max_m];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_tile];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    if (warp == 0) {
        // idx is read before pdl_wait because router completed before moe_up triggered dependents.
        const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
        const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
        uint64_t remaining = nslots == 64 ? ~0ULL : ((1ULL << nslots) - 1ULL);
        int u = 0;
        for (; remaining != 0ULL; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) {
                uexp[u] = e;
                umask[u] = mask;
            }
            if ((mask >> lane) & 1ULL) slot_u[lane] = static_cast<uint8_t>(u);
            if ((mask >> (lane + 32)) & 1ULL) slot_u[lane + 32] = static_cast<uint8_t>(u);
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int u_count = nuniq;
    const int p = warp / k_down_groups;
    const int c = 4 * (warp % k_down_groups) + t;
    auto xrow = [&](int u) -> const uint16_t* {
        const uint32_t kmask = g < m ? static_cast<uint32_t>((umask[u] >> (8 * g)) & 0xFFu) : 0u;
        return kmask != 0u
                   ? act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * k_k
                   : nullptr;
    };
    const uint64_t wpol = l2::policy<E>();
    auto load = [&](int u, FastFrag<k_fmt>& f) {
        const int e = uexp[u];
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        load_fast_w<k_fmt, k_k, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                                   ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, wpol);
    };

    FastFrag<k_fmt> nxt;
    if (p < u_count) load(p, nxt);
    pdl_wait();
    if (p < u_count) load_fast_x(nxt, xrow(p), c);

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const FastFrag<k_fmt> cur = nxt;
        const int u = base + p;
        if (u + k_down_par < u_count) {
            load(u + k_down_par, nxt);
            load_fast_x(nxt, xrow(u + k_down_par), c);
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) mma_fast_frag(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < k_down_par * 32 && base + (threadIdx.x >> 5) < u_count) {
            const int pp = threadIdx.x >> 5;
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < k_down_groups; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[pp * k_down_groups + j][lane][v];
            }
            float (&y)[k_tile][k_max_m] = ybuf[base + pp];
            y[g][2 * t] = round_bf16(s[0]);
            y[g][2 * t + 1] = round_bf16(s[1]);
            y[g + 8][2 * t] = round_bf16(s[2]);
            y[g + 8][2 * t + 1] = round_bf16(s[3]);
        }
        __syncthreads();
    }
    pdl_trigger();

    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[slot_u[sl]][r][n]));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue(tile, m, sbuf, conv_w, conv_state, out, conv_hist);
}

template <int k_fmt, bool k_loop, l2::Evict E, bool k_sm120a>
__global__ void __launch_bounds__(k_split_warps * 32)
moe_down_split_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           int m, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ out,
                           float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                           uint32_t* __restrict__ arrived) {
    (void)k_sm120a;
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float part[k_split_warps][32][4];
    __shared__ int first[k_topk * k_max_m + arch::k_experts];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const int c = 4 * warp + t;
    const uint64_t wpol = l2::policy<E>();

    auto run = [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, k_k, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                                   ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, wpol);
        load_fast_x(f,
                    kmask != 0u
                        ? act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * k_k
                        : nullptr,
                    c);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < k_split_warps; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[j][lane][v];
            }
            if (2 * t < m) {
                down_y[down_y_offset(tile, slot, g, 2 * t, m)] = f32_to_bf16_bits(s[0]);
                down_y[down_y_offset(tile, slot, g + 8, 2 * t, m)] = f32_to_bf16_bits(s[2]);
            }
            if (2 * t + 1 < m) {
                down_y[down_y_offset(tile, slot, g, 2 * t + 1, m)] = f32_to_bf16_bits(s[1]);
                down_y[down_y_offset(tile, slot, g + 8, 2 * t + 1, m)] = f32_to_bf16_bits(s[3]);
            }
        }
        __syncthreads();
    };

    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 == slot) run(slot, e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) run(slot, e, mask);
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) arrived[tile] = 0u;
    if (warp == 0) {
        for (int i = lane; i < arch::k_experts; i += 32) first[i] = k_topk * k_max_m;
        __syncwarp();
        if (lo >= 0) atomicMin(&first[lo], lane);
        if (hi >= 0) atomicMin(&first[hi], lane + 32);
        __syncwarp();
        if (lo >= 0) first[arch::k_experts + lane] = first[lo];
        if (hi >= 0) first[arch::k_experts + lane + 32] = first[hi];
    }
    __syncthreads();
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const uint16_t y = __ldcg(&down_y[down_y_offset(tile, first[arch::k_experts + sl], r, n, m)]);
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), bf16_bits_to_f32(y)));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue(tile, m, sbuf, conv_w, conv_state, out, conv_hist);
}

__device__ __forceinline__ void compact_unique_warp0(const int32_t* __restrict__ idx, int nslots,
                                                     int* uexp, uint64_t* umask, int* nuniq,
                                                     uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    if (nslots <= 32) {
        const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
        if (first_lo) {
            const int u = __popc(b_lo & ((1u << lane) - 1u));
            uexp[u] = lo;
            umask[u] = static_cast<uint64_t>(m_lo);
        }
        if (lane == 0) *nuniq = __popc(b_lo);
        return;
    }
    reinterpret_cast<uint32_t*>(first_lo_slot)[lane] = 0xFFFFFFFFu;
    hi_for_lo[lane] = 0u;
    __syncwarp();
    if (first_lo) first_lo_slot[lo] = static_cast<uint8_t>(lane);
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    const uint8_t prev = (hi >= 0) ? first_lo_slot[hi] : 0xFFu;
    if (first_hi_local && prev != 0xFFu) hi_for_lo[prev] = m_hi;
    __syncwarp();
    const bool first_hi = first_hi_local && (prev == 0xFFu);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(hi_for_lo[lane]) << 32);
    }
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int k_fmt>
struct FastWeights {
    FastChunk<k_fmt> r0;
    FastChunk<k_fmt> r1;
    float factor;
};

template <int k_fmt>
__device__ __forceinline__ void mma_fast_weights(const FastWeights<k_fmt>& fw,
                                                 const uint16_t* xrow, int c, float (&d)[4]) {
    uint32_t x[16];
    if (xrow != nullptr) {
        const auto* xp = reinterpret_cast<const uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = pdl_load_dep_u4(xp + 16 * v);
            x[4 * v + 0] = q.x;
            x[4 * v + 1] = q.y;
            x[4 * v + 2] = q.z;
            x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
    uint32_t a[16];
    uint32_t b[16];
    decode_fast_chunk(fw.r0, fw.factor, a);
    decode_fast_chunk(fw.r1, fw.factor, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t am[4] = {a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1]};
        mma_m16n8k16_bf16(d, am, x[2 * i], x[2 * i + 1]);
    }
}

template <int k_fmt, bool k_split, bool k_m1, l2::Evict E>
__global__ void __launch_bounds__(k_up_warps * 32)
moe_up_compact_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    constexpr int k_k = k_h;
    constexpr int k_r = 2 * k_i;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[arch::k_experts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    if constexpr (k_m1) {
        const int u = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + u);
        const std::size_t row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                                         : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
        const std::size_t row1 = k_split ? (row0 + k_i) : (row0 + 8);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, k_k, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                                   ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
        load_fast_x(f, g == 0 ? x : nullptr, c);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
        if (t == 0) {
            red[warp][g][0] = d[0];
            red[warp][g][2] = d[2];
        }
        __syncthreads();
        if (warp != 0) return;
        if (lane < k_tile) {
            const int r = lane & 7;
            const int hi = lane >> 3;
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < k_up_warps; ++ww) s += red[ww][r][hi ? 2 : 0];
            tile_out[lane][0] = s;
        }
        __syncwarp();
        if (lane < 8) {
            const float gate = k_split ? tile_out[lane][0] : tile_out[2 * lane][0];
            const float up = k_split ? tile_out[lane + 8][0] : tile_out[2 * lane + 1][0];
            out[static_cast<std::size_t>(u) * k_i + tile * 8 + lane] =
                f32_to_bf16_bits(softcapped_swiglu(gate, up));
        }
        return;
    }

    const int nslots = m * k_topk;
    if (warp == 0) compact_unique_warp0(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                                         : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
        const std::size_t row1 = k_split ? (row0 + k_i) : (row0 + 8);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, k_k, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                                   ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
        load_fast_x(f, on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr, c);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ww = 0; ww < k_up_warps; ++ww) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            }
            tile_out[g][2 * t] = s[0];
            tile_out[g][2 * t + 1] = s[1];
            tile_out[g + 8][2 * t] = s[2];
            tile_out[g + 8][2 * t + 1] = s[3];
            __syncwarp();
            for (int idx2 = lane; idx2 < 8 * m; idx2 += 32) {
                const int p = idx2 & 7;
                const int n = idx2 >> 3;
                uint32_t kmask = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
                if (kmask != 0u) {
                    const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
                    const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
                    const uint16_t ab = f32_to_bf16_bits(softcapped_swiglu(gate, up));
                    while (kmask != 0u) {
                        const int k = __ffs(kmask) - 1;
                        kmask &= kmask - 1u;
                        out[(static_cast<std::size_t>(n) * k_topk + k) * k_i + tile * 8 + p] = ab;
                    }
                }
            }
        }
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <int k_fmt, bool k_m1, l2::Evict E>
__global__ void __launch_bounds__(k_split_warps * 32, 3)
moe_down_fused_compact_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);

    __shared__ float part[2][k_split_warps][32][4];
    __shared__ uint16_t yslot[k_m1 ? 1 : k_max_m][k_topk][k_tile];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[arch::k_experts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = k_m1 ? k_topk : m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
        if (!k_m1 && lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
        if constexpr (k_m1) {
            if (lane < k_topk) {
                uexp[lane] = pdl_load_dep_i32(idx + lane);
                umask[lane] = 1ULL << lane;
            }
            if (lane == 0) nuniq = k_topk;
        } else {
            compact_unique_warp0(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
        }
    }
    __syncthreads();
    const int u_count = k_m1 ? k_topk : nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        const int e = uexp[u];
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        fw.r0 = load_fast_chunk<k_fmt, E>(w + row0 * k_cb, ws + row0 * k_sb, c, wpol);
        fw.r1 = load_fast_chunk<k_fmt, E>(w + row1 * k_cb, ws + row1 * k_sb, c, wpol);
        fw.factor = (k_fmt == 0) ? wfactor[e] : 1.0f;
    };

    FastWeights<k_fmt> nxt;
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow;
        if constexpr (k_m1) {
            xrow = g == 0 ? (act + static_cast<std::size_t>(u) * k_k) : nullptr;
        } else {
            const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
            xrow = kmask != 0u
                       ? (act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * k_k)
                       : nullptr;
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
        if constexpr (k_m1) {
            if (t == 0) {
                part[buf][warp][g][0] = d[0];
                part[buf][warp][g][2] = d[2];
            }
        } else {
#pragma unroll
            for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        }
        __syncthreads();
        if (warp == 0) {
            if constexpr (k_m1) {
                if (lane < k_tile) {
                    const int r = lane & 7;
                    const int hi = lane >> 3;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < k_split_warps; ++j) s += part[buf][j][r][hi ? 2 : 0];
                    yslot[0][u][lane] = f32_to_bf16_bits(s);
                }
            } else {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < k_split_warps; ++j) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += part[buf][j][lane][v];
                }
                const int n0 = 2 * t;
                const int n1 = 2 * t + 1;
                if (n0 < m) {
                    uint32_t km = static_cast<uint32_t>((mask >> (8 * n0)) & 0xFFu);
                    if (km != 0u) {
                        const uint16_t b0 = f32_to_bf16_bits(s[0]);
                        const uint16_t b2 = f32_to_bf16_bits(s[2]);
                        while (km != 0u) {
                            const int k = __ffs(km) - 1;
                            km &= km - 1u;
                            yslot[n0][k][g] = b0;
                            yslot[n0][k][g + 8] = b2;
                        }
                    }
                }
                if (n1 < m) {
                    uint32_t km = static_cast<uint32_t>((mask >> (8 * n1)) & 0xFFu);
                    if (km != 0u) {
                        const uint16_t b1 = f32_to_bf16_bits(s[1]);
                        const uint16_t b3 = f32_to_bf16_bits(s[3]);
                        while (km != 0u) {
                            const int k = __ffs(km) - 1;
                            km &= km - 1u;
                            yslot[n1][k][g] = b1;
                            yslot[n1][k][g + 8] = b3;
                        }
                    }
                }
            }
        }
    }
    pdl_trigger();
    if (warp != 0) return;
    __syncwarp();
    const int total_out = (k_m1 ? 1 : m) * k_tile;
    for (int i = lane; i < total_out; i += 32) {
        const int r = i & (k_tile - 1);
        const int n = i >> 4;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            s = __fadd_rn(s, __fmul_rn(swts[n * k_topk + k], bf16_bits_to_f32(yslot[n][k][r])));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncwarp();
    apply_down_epilogue(tile, k_m1 ? 1 : m, sbuf, conv_w, conv_state, out, conv_hist);
}

#ifdef SEPPIA_HAS_SM120A
void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
             uint16_t* out_bf16, dim3 grid, bool split, bool loop, bool evict_first,
             bool enable_pdl, Stream stream);

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const Workspace& ws, bool use_split,
               bool evict_first, bool enable_pdl, Stream stream);
#endif

}  // namespace seppia::kernels::moe::detail
