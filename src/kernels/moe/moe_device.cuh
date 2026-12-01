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

#if __CUDA_ARCH__ >= 1000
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

__device__ __forceinline__ Nvfp4Lut make_nvfp4_lut(float s, float f) {
    const float a = s * f;
    const float b = (1.5f * s) * f;
    const uint32_t w0 = pack_bf16x2(0.0f * a, 0.5f * a);
    const uint32_t w1 = pack_bf16x2(a, b);
    const uint32_t w2 = pack_bf16x2(2.0f * a, 2.0f * b);
    const uint32_t w3 = pack_bf16x2(4.0f * a, 4.0f * b);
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
#if __CUDA_ARCH__ >= 1000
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
#if __CUDA_ARCH__ < 890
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
#else
    const float sc =
        ch.s ? __uint_as_float(static_cast<uint32_t>(ch.s) << 23) : __uint_as_float(0x00400000u);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t h2 = fp8x::e4m3x2_to_f16x2(static_cast<uint16_t>(words[w] >> (16 * hh)));
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            o[2 * w + hh] = pack_bf16x2(v.x * sc, v.y * sc);
        }
    }
#endif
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

}  // namespace seppia::kernels::moe::detail
