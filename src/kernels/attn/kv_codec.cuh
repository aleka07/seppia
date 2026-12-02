#pragma once

#include "kernels/attn/common.cuh"
#include "seppia/kv.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_lb_blk = 16;

namespace kvf {

__device__ __forceinline__ uint16_t f2h(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t x = u & 0x7FFFFFFFu;
    if (x >= 0x7F800000u) return static_cast<uint16_t>(s | (x > 0x7F800000u ? 0x7FFFu : 0x7C00u));
    if (x >= 0x477FF000u) return static_cast<uint16_t>(s | 0x7C00u);
    if (x < 0x38800000u) {
        if (x <= 0x33000000u) return static_cast<uint16_t>(s);
        const uint32_t e = x >> 23;
        const uint32_t m = (x & 0x7FFFFFu) | 0x800000u;
        const uint32_t sh = 126u - e;
        uint32_t q = m >> sh;
        const uint32_t r = m & ((1u << sh) - 1u);
        const uint32_t h = 1u << (sh - 1u);
        q += (r > h || (r == h && (q & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(s | q);
    }
    uint32_t q = (x - 0x38000000u) >> 13;
    const uint32_t r = x & 0x1FFFu;
    q += (r > 0x1000u || (r == 0x1000u && (q & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(s | q);
}

__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

namespace i4 {
inline constexpr float k_step = 0.3352f;
inline constexpr int k_k_bytes = k_lb_blk * k_d / 2 + k_lb_blk * 2;
inline constexpr int k_v_bytes = k_lb_blk * k_d / 2;

__device__ __forceinline__ constexpr int k_word(int j, int kk, int t4) {
    return ((j & 7) * 4 + t4) * 8 + kk * 2 + (j >> 3);
}

__device__ __forceinline__ constexpr int k_scale_off(int j) {
    return k_lb_blk * k_d / 2 + 2 * ((j & 7) * 2 + (j >> 3));
}

__device__ __forceinline__ constexpr int v_byte(int j, int d) {
    const int dt = d >> 4;
    const int gid = d & 7;
    return ((gid * 4 + ((j & 7) >> 1)) * 8 + dt) * 4 + (j & 1) * 2 + (j >> 3);
}

__device__ __forceinline__ int code_of(float x) {
    const float t = x * (1.0f / k_step);
    int n = static_cast<int>(t >= 0.0f ? t : t - 1.0f) + 8;
    if (t < 0.0f && static_cast<float>(static_cast<int>(t)) == t) n += 1;
    return clampi(n, 0, 15);
}
}  // namespace i4

namespace i8 {
inline constexpr int k_bytes = k_lb_blk * k_d + k_lb_blk * 2;
inline constexpr uint16_t k_v_scale_cap = 0x4000u;

__device__ __forceinline__ uint16_t scale_of(float amax) {
    return f2h(__fdiv_rn(amax, 127.0f));
}

__device__ __forceinline__ int code_of(float x, float s) {
    return s > 0.0f ? clampi(__float2int_rn(__fdiv_rn(x, s)), -127, 127) : 0;
}

__device__ __forceinline__ constexpr int k_byte(int j, int d) {
    const int ks = d >> 4;
    const int sl = d & 15;
    const int lane = (j & 7) * 4 + ((sl & 7) >> 1);
    return (lane * 16 + ks * 2 + (j >> 3)) * 4 + (sl & 1) + ((sl >> 3) << 1);
}

__device__ __forceinline__ constexpr int k_scale_off(int j) {
    return k_lb_blk * k_d + 4 * (j & 7) + 2 * (j >> 3);
}

__device__ __forceinline__ constexpr int v_byte(int j, int d) {
    const int dt = d >> 4;
    const int r = d & 15;
    const int lane = (r & 7) * 4 + ((j & 7) >> 1);
    return (lane * 16 + dt * 2 + (r >> 3)) * 4 + (j & 1) + ((j >> 3) << 1);
}

__device__ __forceinline__ constexpr int v_scale_off(int j) {
    return k_lb_blk * k_d + 8 * ((j & 7) >> 1) + 2 * ((j & 1) + 2 * (j >> 3));
}
}  // namespace i8

namespace f4 {
inline constexpr int k_bytes = k_lb_blk * k_d / 2 + k_lb_blk * k_d / 16;
inline constexpr float k_unit = 16.0f;
inline constexpr uint16_t k_v_scale_cap = 0x7B80u;

__device__ __forceinline__ uint8_t scale_of(float amax) {
    if (!(amax > 0.0f)) return 0;
    const uint32_t u = __float_as_uint(__fmul_rn(__fdiv_rn(amax, 6.0f), 1024.0f));
    int e = static_cast<int>(u >> 23) - 127;
    uint32_t r = (u & 0x7FFFFFu) >> 20;
    const uint32_t rem = u & 0xFFFFFu;
    r += (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) ? 1u : 0u;
    if (r == 8u) {
        r = 0u;
        ++e;
    }
    if (e < -6) return static_cast<uint8_t>(9u << 3);
    if (e > 15) return static_cast<uint8_t>((30u << 3) | 7u);
    return static_cast<uint8_t>((static_cast<uint32_t>(e + 15) << 3) | r);
}

__device__ __forceinline__ float scale_val(uint8_t b) {
    return h2f(static_cast<uint16_t>(b << 7)) * (1.0f / 1024.0f);
}

__device__ __forceinline__ int mag_of(float t) {
    return static_cast<int>(t > 0.25f) + static_cast<int>(t >= 0.75f) +
           static_cast<int>(t > 1.25f) + static_cast<int>(t >= 1.75f) +
           static_cast<int>(t > 2.5f) + static_cast<int>(t >= 3.5f) +
           static_cast<int>(t > 5.0f);
}

__device__ __forceinline__ int code_of(float x, float s) {
    const float ax = __uint_as_float(__float_as_uint(x) & 0x7FFFFFFFu);
    return static_cast<int>((__float_as_uint(x) >> 28) & 8u) |
           (s > 0.0f ? mag_of(__fdiv_rn(ax, s)) : 0);
}

__device__ __forceinline__ constexpr int k_scale_off(int j, int g) {
    return k_lb_blk * k_d / 2 + 16 * (j & 7) + 8 * (j >> 3) + g;
}

__device__ __forceinline__ constexpr int v_scale_off(int j, int g) {
    return k_lb_blk * k_d / 2 + 32 * ((j & 7) >> 1) + 4 * g + (j & 1) + 2 * (j >> 3);
}
}  // namespace f4

}  // namespace kvf

__device__ __forceinline__ __half2 h2_of(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ uint32_t u_of(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    return u_of(__hmul2(h2_of(a), h2_of(b)));
}

__device__ __forceinline__ uint32_t vclamp_u(uint32_t s, uint32_t cap2) {
    return u_of(__hmin2(h2_of(s & 0x7FFF7FFFu), h2_of(cap2)));
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint4 ld_blk16(const char* p, uint64_t pol) {
    if constexpr (Global) {
        return l2::ld_kv<E>(p, pol);
    } else {
        return *reinterpret_cast<const uint4*>(p);
    }
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint32_t ld_blk4(const char* p, uint64_t pol) {
    if constexpr (Global) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t v;
        if constexpr (l2::k_hinted<E>) {
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                         : "=r"(v)
                         : "l"(p), "l"(pol)
                         : "memory");
        } else {
            asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];"
                         : "=r"(v)
                         : "l"(p)
                         : "memory");
        }
        return v;
#else
        (void)pol;
        return *reinterpret_cast<const uint32_t*>(p);
#endif
    } else {
        (void)pol;
        return *reinterpret_cast<const uint32_t*>(p);
    }
}

template <int Offset>
__device__ __forceinline__ void put_u4(uint32_t* w, uint4 v) {
    w[Offset + 0] = v.x;
    w[Offset + 1] = v.y;
    w[Offset + 2] = v.z;
    w[Offset + 3] = v.w;
}

// Decodes 8 int4 nibbles to 4 FP16 pairs holding (n - 8) via 1024.0 mantissa OR; +0.5 offset folds into Qsum/l.
__device__ __forceinline__ void dq4(uint32_t w, uint32_t (&h)[4]) {
    constexpr uint32_t k_ex = 0x64006400u;
    const __half2 sub = h2_of(0x64086408u);
    const __half2 mul = h2_of(0x2C002C00u);
    const __half2 add = h2_of(0xD480D480u);
    uint32_t lo = lop3_and_or(w, 0x000F000Fu, k_ex);
    uint32_t hi = lop3_and_or(w, 0x00F000F0u, k_ex);
    h[0] = u_of(__hsub2(h2_of(lo), sub));
    h[1] = u_of(__hfma2(h2_of(hi), mul, add));
    w >>= 8;
    lo = lop3_and_or(w, 0x000F000Fu, k_ex);
    hi = lop3_and_or(w, 0x00F000F0u, k_ex);
    h[2] = u_of(__hsub2(h2_of(lo), sub));
    h[3] = u_of(__hfma2(h2_of(hi), mul, add));
}

// Places E2M1 sign/magnitude directly into FP16 bits [15, 11:9] (= exact value * 2^-14).
__device__ __forceinline__ void e2m1x8(uint32_t w, uint32_t (&h)[4]) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const uint32_t q = w << (12 - 4 * n);
        h[n] = (q & 0x80008000u) | ((q >> 3) & 0x0E000E00u);
    }
}

__device__ __forceinline__ uint32_t sbcast_fp4(uint32_t w, int b) {
    return __byte_perm(w, 0u, 0x0404u | (b << 4) | (b << 12)) >> 1;
}

__device__ __forceinline__ uint32_t i8_lo_f16x2(uint32_t w) {
    return u_of(__hsub2(h2_of(__byte_perm(w, 0x64646464u, 0x4140u)), h2_of(0x64806480u)));
}

__device__ __forceinline__ uint32_t i8_hi_f16x2(uint32_t w) {
    return u_of(__hsub2(h2_of(__byte_perm(w, 0x64646464u, 0x4342u)), h2_of(0x64806480u)));
}

__device__ __forceinline__ void pack_k4_shfl(uint32_t nibs4, int lane, int j, char* k_blk) {
    const int kk = lane >> 2;
    const int t4 = lane & 3;
    const int base_lane = 8 * kk + (t4 >> 1);
    const int sh_lo = (t4 & 1) * 8;
    const uint32_t q0 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 0) >> sh_lo;
    const uint32_t q1 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 2) >> sh_lo;
    const uint32_t q2 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 4) >> sh_lo;
    const uint32_t q3 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 6) >> sh_lo;
    if (lane < 16) {
        const uint32_t w = (q0 & 0xFu) | ((q1 & 0xFu) << 4) | ((q2 & 0xFu) << 8) |
                           ((q3 & 0xFu) << 12) | (((q0 >> 4) & 0xFu) << 16) |
                           (((q1 >> 4) & 0xFu) << 20) | (((q2 >> 4) & 0xFu) << 24) |
                           (((q3 >> 4) & 0xFu) << 28);
        reinterpret_cast<uint32_t*>(k_blk)[kvf::i4::k_word(j, kk, t4)] = w;
    }
}

__device__ __forceinline__ void pack_v4_shfl(uint32_t nibs4, int lane, int j, char* v_blk) {
    const uint32_t hi_nibs = __shfl_xor_sync(0xFFFFFFFFu, nibs4, 2);
    if ((lane & 2) == 0) {
        const int d0 = 4 * lane;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint8_t lo = static_cast<uint8_t>((nibs4 >> (4 * e)) & 0xFu);
            const uint8_t hi = static_cast<uint8_t>((hi_nibs >> (4 * e)) & 0xFu);
            v_blk[kvf::i4::v_byte(j, d0 + e)] = static_cast<char>(lo | (hi << 4));
        }
    }
}

__device__ __forceinline__ void pack_k8_shfl(const float (&y)[4], int lane, int j, char* k_blk) {
    float a = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    a = warp_reduce_max(a);
    const uint16_t s = kvf::i8::scale_of(a);
    const float sf = kvf::h2f(s);
    uint32_t c[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) c[e] = static_cast<uint32_t>(kvf::i8::code_of(y[e], sf) + 128);
    const uint32_t pair0 = c[0] | (c[1] << 8);
    const uint32_t pair1 = c[2] | (c[3] << 8);
    const int ks = lane >> 2;
    const int t4 = lane & 3;
    const int src0 = 4 * ks + (t4 >> 1);
    const uint32_t p0_lo = __shfl_sync(0xFFFFFFFFu, pair0, src0);
    const uint32_t p1_lo = __shfl_sync(0xFFFFFFFFu, pair1, src0);
    const uint32_t p0_hi = __shfl_sync(0xFFFFFFFFu, pair0, src0 + 2);
    const uint32_t p1_hi = __shfl_sync(0xFFFFFFFFu, pair1, src0 + 2);
    const uint32_t lo_w = (t4 & 1) ? p1_lo : p0_lo;
    const uint32_t hi_w = (t4 & 1) ? p1_hi : p0_hi;
    const int d = 16 * ks + 2 * t4;
    *reinterpret_cast<uint32_t*>(k_blk + kvf::i8::k_byte(j, d)) = lo_w | (hi_w << 16);
    if (lane == 0) *reinterpret_cast<uint16_t*>(k_blk + kvf::i8::k_scale_off(j)) = s;
}

__device__ __forceinline__ void copy_k4_slot(const char* src_blk, int js, char* dst_blk, int jd,
                                             int lane) {
    if (lane < 16) {
        const int kk = lane >> 2;
        const int t4 = lane & 3;
        reinterpret_cast<uint32_t*>(dst_blk)[kvf::i4::k_word(jd, kk, t4)] =
            reinterpret_cast<const uint32_t*>(src_blk)[kvf::i4::k_word(js, kk, t4)];
    }
}

__device__ __forceinline__ void copy_v4_slot(const char* src_blk, int js, char* dst_blk, int jd,
                                             int lane) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int pr = lane + 32 * i;
        const int d = 16 * (pr >> 3) + (pr & 7);
        dst_blk[kvf::i4::v_byte(jd, d)] = src_blk[kvf::i4::v_byte(js, d)];
    }
}

__device__ __forceinline__ void pack_v8_shfl(const float (&y)[4], int lane, int j, char* v_blk) {
    float a = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    a = warp_reduce_max(a);
    const uint16_t s = kvf::i8::scale_of(a);
    const float sf = kvf::h2f(s);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int d = 4 * lane + e;
        v_blk[kvf::i8::v_byte(j, d)] = static_cast<char>(kvf::i8::code_of(y[e], sf) + 128);
    }
    if (lane == 0) *reinterpret_cast<uint16_t*>(v_blk + kvf::i8::v_scale_off(j)) = s;
}

template <bool IsKey>
__device__ __forceinline__ uint32_t encode_fp4_nibs(const float (&y)[4], int lane, int j,
                                                    char* blk) {
    float a = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
    const uint8_t b = kvf::f4::scale_of(a);
    const float sf = kvf::f4::scale_val(b);
    uint32_t nibs4 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        nibs4 |= static_cast<uint32_t>(kvf::f4::code_of(y[e], sf)) << (4 * e);
    }
    if ((lane & 3) == 0) {
        blk[IsKey ? kvf::f4::k_scale_off(j, lane >> 2) : kvf::f4::v_scale_off(j, lane >> 2)] =
            static_cast<char>(b);
    }
    return nibs4;
}

struct K4Regs {
    static constexpr int k_k_data_chunks = 64;
    static constexpr int k_k_lane_chunks = 2;
    uint32_t k[8];
    uint32_t ks;

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_k(const char* kb, int lane, uint64_t pol) {
        put_u4<0>(k, ld_blk16<Global, E>(kb + 32 * lane, pol));
        put_u4<4>(k, ld_blk16<Global, E>(kb + 32 * lane + 16, pol));
        ks = ld_blk4<Global, E>(kb + k_lb_blk * k_d / 2 + 4 * (lane >> 2), pol);
    }

    __device__ __forceinline__ void k_frags(int kk, uint32_t (&a0)[4], uint32_t (&a1)[4]) const {
        uint32_t g[4], h[4];
        dq4(k[2 * kk], g);
        dq4(k[2 * kk + 1], h);
        a0[0] = g[0]; a0[1] = h[0]; a0[2] = g[1]; a0[3] = h[1];
        a1[0] = g[2]; a1[1] = h[2]; a1[2] = g[3]; a1[3] = h[3];
    }

    __device__ __forceinline__ static void k_frags_smem(const char* kb, int lane, int kk,
                                                        uint32_t (&a0)[4], uint32_t (&a1)[4]) {
        const uint2 v = *reinterpret_cast<const uint2*>(
            kb + ((kk >> 1) * 32 + lane) * 16 + (kk & 1) * 8);
        uint32_t g[4], h[4];
        dq4(v.x, g);
        dq4(v.y, h);
        a0[0] = g[0]; a0[1] = h[0]; a0[2] = g[1]; a0[3] = h[1];
        a1[0] = g[2]; a1[1] = h[2]; a1[2] = g[3]; a1[3] = h[3];
    }

    __device__ __forceinline__ static float2 k_scale_smem(const char* kb, int lane) {
        return __half22float2(
            h2_of(*reinterpret_cast<const uint32_t*>(kb + k_lb_blk * k_d / 2 + 4 * (lane >> 2))));
    }

    __device__ __forceinline__ float2 k_scale() const { return __half22float2(h2_of(ks)); }
};

struct K8Regs {
    static constexpr int k_k_data_chunks = 128;
    static constexpr int k_k_lane_chunks = 4;
    uint32_t k[16];
    uint32_t ks;

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_k(const char* kb, int lane, uint64_t pol) {
        put_u4<0>(k, ld_blk16<Global, E>(kb + 64 * lane, pol));
        put_u4<4>(k, ld_blk16<Global, E>(kb + 64 * lane + 16, pol));
        put_u4<8>(k, ld_blk16<Global, E>(kb + 64 * lane + 32, pol));
        put_u4<12>(k, ld_blk16<Global, E>(kb + 64 * lane + 48, pol));
        ks = ld_blk4<Global, E>(kb + kvf::i8::k_scale_off(lane >> 2), pol);
    }

    __device__ __forceinline__ void k_frags(int kk, uint32_t (&a0)[4], uint32_t (&a1)[4]) const {
        a0[0] = i8_lo_f16x2(k[4 * kk + 0]);
        a0[1] = i8_lo_f16x2(k[4 * kk + 1]);
        a0[2] = i8_hi_f16x2(k[4 * kk + 0]);
        a0[3] = i8_hi_f16x2(k[4 * kk + 1]);
        a1[0] = i8_lo_f16x2(k[4 * kk + 2]);
        a1[1] = i8_lo_f16x2(k[4 * kk + 3]);
        a1[2] = i8_hi_f16x2(k[4 * kk + 2]);
        a1[3] = i8_hi_f16x2(k[4 * kk + 3]);
    }

    __device__ __forceinline__ static void k_frags_smem(const char* kb, int lane, int kk,
                                                        uint32_t (&a0)[4], uint32_t (&a1)[4]) {
        const uint4 v = *reinterpret_cast<const uint4*>(kb + (kk * 32 + lane) * 16);
        a0[0] = i8_lo_f16x2(v.x);
        a0[1] = i8_lo_f16x2(v.y);
        a0[2] = i8_hi_f16x2(v.x);
        a0[3] = i8_hi_f16x2(v.y);
        a1[0] = i8_lo_f16x2(v.z);
        a1[1] = i8_lo_f16x2(v.w);
        a1[2] = i8_hi_f16x2(v.z);
        a1[3] = i8_hi_f16x2(v.w);
    }

    __device__ __forceinline__ static float2 k_scale_smem(const char* kb, int lane) {
        return __half22float2(
            h2_of(*reinterpret_cast<const uint32_t*>(kb + kvf::i8::k_scale_off(lane >> 2))));
    }

    __device__ __forceinline__ float2 k_scale() const { return __half22float2(h2_of(ks)); }
};

struct KFRegs {
    static constexpr int k_k_data_chunks = 64;
    static constexpr int k_k_lane_chunks = 2;
    uint32_t k[8];
    uint32_t ks[4];

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_k(const char* kb, int lane, uint64_t pol) {
        put_u4<0>(k, ld_blk16<Global, E>(kb + 32 * lane, pol));
        put_u4<4>(k, ld_blk16<Global, E>(kb + 32 * lane + 16, pol));
        put_u4<0>(ks, ld_blk16<Global, E>(kb + kvf::f4::k_scale_off(lane >> 2, 0), pol));
    }

    __device__ __forceinline__ void k_frags(int kk, uint32_t (&a0)[4], uint32_t (&a1)[4]) const {
        uint32_t g[4], h[4];
        e2m1x8(k[2 * kk], g);
        e2m1x8(k[2 * kk + 1], h);
        const int w = kk >> 1;
        const int b = 2 * (kk & 1);
        const uint32_t sg0 = sbcast_fp4(ks[w], b);
        const uint32_t sg1 = sbcast_fp4(ks[w], b + 1);
        const uint32_t sh0 = sbcast_fp4(ks[2 + w], b);
        const uint32_t sh1 = sbcast_fp4(ks[2 + w], b + 1);
        a0[0] = hmul2_u(g[0], sg0); a0[1] = hmul2_u(h[0], sh0);
        a0[2] = hmul2_u(g[1], sg0); a0[3] = hmul2_u(h[1], sh0);
        a1[0] = hmul2_u(g[2], sg1); a1[1] = hmul2_u(h[2], sh1);
        a1[2] = hmul2_u(g[3], sg1); a1[3] = hmul2_u(h[3], sh1);
    }

    __device__ __forceinline__ static void k_frags_smem(const char* kb, int lane, int kk,
                                                        uint32_t (&a0)[4], uint32_t (&a1)[4]) {
        const uint2 v = *reinterpret_cast<const uint2*>(
            kb + ((kk >> 1) * 32 + lane) * 16 + (kk & 1) * 8);
        const uint4 ksv = *reinterpret_cast<const uint4*>(kb + kvf::f4::k_scale_off(lane >> 2, 0));
        const uint32_t ksa[4] = {ksv.x, ksv.y, ksv.z, ksv.w};
        uint32_t g[4], h[4];
        e2m1x8(v.x, g);
        e2m1x8(v.y, h);
        const int w = kk >> 1;
        const int b = 2 * (kk & 1);
        const uint32_t sg0 = sbcast_fp4(ksa[w], b);
        const uint32_t sg1 = sbcast_fp4(ksa[w], b + 1);
        const uint32_t sh0 = sbcast_fp4(ksa[2 + w], b);
        const uint32_t sh1 = sbcast_fp4(ksa[2 + w], b + 1);
        a0[0] = hmul2_u(g[0], sg0); a0[1] = hmul2_u(h[0], sh0);
        a0[2] = hmul2_u(g[1], sg0); a0[3] = hmul2_u(h[1], sh0);
        a1[0] = hmul2_u(g[2], sg1); a1[1] = hmul2_u(h[2], sh1);
        a1[2] = hmul2_u(g[3], sg1); a1[3] = hmul2_u(h[3], sh1);
    }

    __device__ __forceinline__ static float2 k_scale_smem(const char*, int) {
        return make_float2(1.0f, 1.0f);
    }

    __device__ __forceinline__ float2 k_scale() const { return make_float2(1.0f, 1.0f); }
};

struct V4Regs {
    static constexpr int k_v_data_chunks = 64;
    static constexpr int k_v_lane_chunks = 2;
    uint32_t v[8];

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_v(const char* vb, int lane, uint64_t pol) {
        put_u4<0>(v, ld_blk16<Global, E>(vb + 32 * lane, pol));
        put_u4<4>(v, ld_blk16<Global, E>(vb + 32 * lane + 16, pol));
    }

    __device__ __forceinline__ void v_frag(int dt, uint32_t (&a)[4]) const { dq4(v[dt], a); }

    __device__ __forceinline__ static void v_half_smem(const char* vb, int lane, int half,
                                                       uint4* dst_stride32) {
        const uint4 raw = *reinterpret_cast<const uint4*>(vb + (half * 32 + lane) * 16);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t a[4];
            dq4(w[e], a);
            dst_stride32[e * 32] = make_uint4(a[0], a[1], a[2], a[3]);
        }
    }
};

struct V8Regs {
    static constexpr int k_v_data_chunks = 128;
    static constexpr int k_v_lane_chunks = 4;
    uint32_t v[16];
    uint32_t vs[2];

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_v(const char* vb, int lane, uint64_t pol) {
        put_u4<0>(v, ld_blk16<Global, E>(vb + 64 * lane, pol));
        put_u4<4>(v, ld_blk16<Global, E>(vb + 64 * lane + 16, pol));
        put_u4<8>(v, ld_blk16<Global, E>(vb + 64 * lane + 32, pol));
        put_u4<12>(v, ld_blk16<Global, E>(vb + 64 * lane + 48, pol));
        const uint2 s = *reinterpret_cast<const uint2*>(vb + kvf::i8::v_scale_off(2 * (lane & 3)));
        vs[0] = s.x;
        vs[1] = s.y;
    }

    __device__ __forceinline__ void v_frag(int dt, uint32_t (&a)[4]) const {
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::i8::k_v_scale_cap) * 0x10001u;
        const uint32_t s0 = vclamp_u(vs[0], k_cap);
        const uint32_t s1 = vclamp_u(vs[1], k_cap);
        a[0] = hmul2_u(i8_lo_f16x2(v[2 * dt]), s0);
        a[1] = hmul2_u(i8_lo_f16x2(v[2 * dt + 1]), s0);
        a[2] = hmul2_u(i8_hi_f16x2(v[2 * dt]), s1);
        a[3] = hmul2_u(i8_hi_f16x2(v[2 * dt + 1]), s1);
    }

    __device__ __forceinline__ static void v_half_smem(const char* vb, int lane, int half,
                                                       uint4* dst_stride32) {
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::i8::k_v_scale_cap) * 0x10001u;
        const uint2 s = *reinterpret_cast<const uint2*>(vb + kvf::i8::v_scale_off(2 * (lane & 3)));
        const uint32_t s0 = vclamp_u(s.x, k_cap);
        const uint32_t s1 = vclamp_u(s.y, k_cap);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 raw = *reinterpret_cast<const uint4*>(vb + ((2 * half + i) * 32 + lane) * 16);
            dst_stride32[(2 * i) * 32] = make_uint4(
                hmul2_u(i8_lo_f16x2(raw.x), s0), hmul2_u(i8_lo_f16x2(raw.y), s0),
                hmul2_u(i8_hi_f16x2(raw.x), s1), hmul2_u(i8_hi_f16x2(raw.y), s1));
            dst_stride32[(2 * i + 1) * 32] = make_uint4(
                hmul2_u(i8_lo_f16x2(raw.z), s0), hmul2_u(i8_lo_f16x2(raw.w), s0),
                hmul2_u(i8_hi_f16x2(raw.z), s1), hmul2_u(i8_hi_f16x2(raw.w), s1));
        }
    }
};

struct VFRegs {
    static constexpr int k_v_data_chunks = 64;
    static constexpr int k_v_lane_chunks = 2;
    uint32_t v[8];
    uint32_t vs[8];

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_v(const char* vb, int lane, uint64_t pol) {
        put_u4<0>(v, ld_blk16<Global, E>(vb + 32 * lane, pol));
        put_u4<4>(v, ld_blk16<Global, E>(vb + 32 * lane + 16, pol));
        put_u4<0>(vs, ld_blk16<Global, E>(vb + kvf::f4::v_scale_off(2 * (lane & 3), 0), pol));
        put_u4<4>(vs, ld_blk16<Global, E>(vb + kvf::f4::v_scale_off(2 * (lane & 3), 4), pol));
    }

    __device__ __forceinline__ void v_frag(int dt, uint32_t (&a)[4]) const {
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::f4::k_v_scale_cap) * 0x10001u;
        uint32_t h[4];
        e2m1x8(v[dt], h);
        const uint32_t s0 = vclamp_u(__byte_perm(vs[dt], 0u, 0x1404u) >> 1, k_cap);
        const uint32_t s1 = vclamp_u(__byte_perm(vs[dt], 0u, 0x3424u) >> 1, k_cap);
        a[0] = hmul2_u(h[0], s0);
        a[1] = hmul2_u(h[1], s0);
        a[2] = hmul2_u(h[2], s1);
        a[3] = hmul2_u(h[3], s1);
    }

    __device__ __forceinline__ static void v_half_smem(const char* vb, int lane, int half,
                                                       uint4* dst_stride32) {
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::f4::k_v_scale_cap) * 0x10001u;
        const uint4 raw = *reinterpret_cast<const uint4*>(vb + (half * 32 + lane) * 16);
        const uint4 vsv = *reinterpret_cast<const uint4*>(
            vb + kvf::f4::v_scale_off(2 * (lane & 3), 4 * half));
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        const uint32_t sv[4] = {vsv.x, vsv.y, vsv.z, vsv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t h[4];
            e2m1x8(w[e], h);
            const uint32_t s0 = vclamp_u(__byte_perm(sv[e], 0u, 0x1404u) >> 1, k_cap);
            const uint32_t s1 = vclamp_u(__byte_perm(sv[e], 0u, 0x3424u) >> 1, k_cap);
            dst_stride32[e * 32] = make_uint4(hmul2_u(h[0], s0), hmul2_u(h[1], s0),
                                              hmul2_u(h[2], s1), hmul2_u(h[3], s1));
        }
    }
};

template <class KRegs, class VRegs>
struct BlockPair : KRegs, VRegs {
    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load(const char* kb, const char* vb, int lane, uint64_t pol) {
        KRegs::template load_k<Global, E>(kb, lane, pol);
        VRegs::template load_v<Global, E>(vb, lane, pol);
    }
};

template <kv::Format Fmt>
struct KvCodec;

template <>
struct KvCodec<kv::Format::int8> {
    static constexpr std::size_t k_key_block_bytes = kv::spec(kv::Format::int8).k_block_bytes;
    static constexpr std::size_t k_val_block_bytes = kv::spec(kv::Format::int8).v_block_bytes;
    static constexpr std::size_t k_aux_block_bytes = kv::spec(kv::Format::int8).aux_block_bytes;
    static constexpr float k_key_offset = 0.0f;
    static constexpr float k_val_offset = 0.0f;
    static constexpr float k_score_scale = k_q_scale / 128.0f;
    static constexpr float k_out_scale = 1.0f / 128.0f;
    using BlockRegs = BlockPair<K8Regs, V8Regs>;

    __device__ __forceinline__ static void pack_k_warp(const float (&k_reg)[4], int lane,
                                                       int pos_in_blk, void* k_blk, void* aux_blk) {
        (void)aux_blk;
        float y[4] = {k_reg[0], k_reg[1], k_reg[2], k_reg[3]};
        rotate_row(y, lane);
        pack_k8_shfl(y, lane, pos_in_blk, static_cast<char*>(k_blk));
    }

    __device__ __forceinline__ static void pack_v_warp(const float (&v_reg)[4], int lane,
                                                       int pos_in_blk, void* v_blk) {
        float y[4] = {v_reg[0], v_reg[1], v_reg[2], v_reg[3]};
        rotate_row(y, lane);
        pack_v8_shfl(y, lane, pos_in_blk, static_cast<char*>(v_blk));
    }

    __device__ __forceinline__ static void copy_k_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        const auto* sb = static_cast<const char*>(src_blk);
        auto* db = static_cast<char*>(dst_blk);
        const int d = 16 * (lane >> 2) + 2 * (lane & 3);
        *reinterpret_cast<uint32_t*>(db + kvf::i8::k_byte(jd, d)) =
            *reinterpret_cast<const uint32_t*>(sb + kvf::i8::k_byte(js, d));
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(db + kvf::i8::k_scale_off(jd)) =
                *reinterpret_cast<const uint16_t*>(sb + kvf::i8::k_scale_off(js));
        }
    }

    __device__ __forceinline__ static void copy_v_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        const auto* sb = static_cast<const char*>(src_blk);
        auto* db = static_cast<char*>(dst_blk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            db[kvf::i8::v_byte(jd, 4 * lane + e)] = sb[kvf::i8::v_byte(js, 4 * lane + e)];
        }
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(db + kvf::i8::v_scale_off(jd)) =
                *reinterpret_cast<const uint16_t*>(sb + kvf::i8::v_scale_off(js));
        }
    }

    __device__ __forceinline__ static void load_k_scales(const void* k_blk, int n_half, int lane,
                                                         float& scale0, float& scale1) {
        (void)n_half;
        const auto* kb = static_cast<const char*>(k_blk);
        const uint32_t ks = *reinterpret_cast<const uint32_t*>(kb + kvf::i8::k_scale_off(lane >> 2));
        const float2 s = __half22float2(h2_of(ks));
        scale0 = s.x;
        scale1 = s.y;
    }

    __device__ __forceinline__ static void load_k_frag(const void* k_blk, int n_half, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        const auto* kb = static_cast<const char*>(k_blk);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(
            kb + (lane * 16 + k_slice * 2 + (n_half & 1)) * 4);
        b_frag[0] = i8_lo_f16x2(w);
        b_frag[1] = i8_hi_f16x2(w);
    }

    __device__ __forceinline__ static void project_q_row(const float (&q_reg)[4], int lane,
                                                         float (&q_proj_out)[4]) {
        (void)lane;
#pragma unroll
        for (int e = 0; e < 4; ++e) q_proj_out[e] = q_reg[e];
    }

    __device__ __forceinline__ static void load_aux_scales(const void* aux_blk, int n_half,
                                                           int lane, float& r0, float& r1) {
        (void)aux_blk; (void)n_half; (void)lane;
        r0 = 0.0f;
        r1 = 0.0f;
    }

    __device__ __forceinline__ static void load_aux_frag(const void* aux_blk, int n_half,
                                                         int k_slice, int lane,
                                                         uint32_t (&b_frag)[2]) {
        (void)aux_blk; (void)n_half; (void)k_slice; (void)lane;
        b_frag[0] = 0u;
        b_frag[1] = 0u;
    }

    __device__ __forceinline__ static void load_v_frag(const void* v_blk, int d_slice, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        (void)k_slice;
        const auto* vb = static_cast<const char*>(v_blk);
        const int dt = d_slice >> 1;
        const int dh = d_slice & 1;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(vb + (lane * 16 + 2 * dt + dh) * 4);
        const uint2 s = *reinterpret_cast<const uint2*>(vb + kvf::i8::v_scale_off(2 * (lane & 3)));
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::i8::k_v_scale_cap) * 0x10001u;
        b_frag[0] = hmul2_u(i8_lo_f16x2(w), vclamp_u(s.x, k_cap));
        b_frag[1] = hmul2_u(i8_hi_f16x2(w), vclamp_u(s.y, k_cap));
    }
};

template <>
struct KvCodec<kv::Format::k8v4> {
    static constexpr std::size_t k_key_block_bytes = kv::spec(kv::Format::k8v4).k_block_bytes;
    static constexpr std::size_t k_val_block_bytes = kv::spec(kv::Format::k8v4).v_block_bytes;
    static constexpr std::size_t k_aux_block_bytes = kv::spec(kv::Format::k8v4).aux_block_bytes;
    static constexpr float k_key_offset = 0.0f;
    static constexpr float k_val_offset = 0.5f;
    static constexpr float k_score_scale = k_q_scale / 128.0f;
    static constexpr float k_out_scale = kvf::i4::k_step * k_rsqrt_d;
    using BlockRegs = BlockPair<K8Regs, V4Regs>;

    __device__ __forceinline__ static void pack_k_warp(const float (&k_reg)[4], int lane,
                                                       int pos_in_blk, void* k_blk, void* aux_blk) {
        KvCodec<kv::Format::int8>::pack_k_warp(k_reg, lane, pos_in_blk, k_blk, aux_blk);
    }

    __device__ __forceinline__ static void pack_v_warp(const float (&v_reg)[4], int lane,
                                                       int pos_in_blk, void* v_blk) {
        float y[4] = {v_reg[0], v_reg[1], v_reg[2], v_reg[3]};
        rotate_row(y, lane);
        uint32_t nibs4 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            nibs4 |= static_cast<uint32_t>(kvf::i4::code_of(y[e] * k_rsqrt_d)) << (4 * e);
        }
        pack_v4_shfl(nibs4, lane, pos_in_blk, static_cast<char*>(v_blk));
    }

    __device__ __forceinline__ static void copy_k_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        KvCodec<kv::Format::int8>::copy_k_slot(src_blk, js, dst_blk, jd, lane);
    }

    __device__ __forceinline__ static void copy_v_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        copy_v4_slot(static_cast<const char*>(src_blk), js, static_cast<char*>(dst_blk), jd, lane);
    }

    __device__ __forceinline__ static void load_k_scales(const void* k_blk, int n_half, int lane,
                                                         float& scale0, float& scale1) {
        KvCodec<kv::Format::int8>::load_k_scales(k_blk, n_half, lane, scale0, scale1);
    }

    __device__ __forceinline__ static void load_k_frag(const void* k_blk, int n_half, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        KvCodec<kv::Format::int8>::load_k_frag(k_blk, n_half, k_slice, lane, b_frag);
    }

    __device__ __forceinline__ static void project_q_row(const float (&q_reg)[4], int lane,
                                                         float (&q_proj_out)[4]) {
        (void)lane;
#pragma unroll
        for (int e = 0; e < 4; ++e) q_proj_out[e] = q_reg[e];
    }

    __device__ __forceinline__ static void load_aux_scales(const void* aux_blk, int n_half,
                                                           int lane, float& r0, float& r1) {
        (void)aux_blk; (void)n_half; (void)lane;
        r0 = 0.0f;
        r1 = 0.0f;
    }

    __device__ __forceinline__ static void load_aux_frag(const void* aux_blk, int n_half,
                                                         int k_slice, int lane,
                                                         uint32_t (&b_frag)[2]) {
        (void)aux_blk; (void)n_half; (void)k_slice; (void)lane;
        b_frag[0] = 0u;
        b_frag[1] = 0u;
    }

    __device__ __forceinline__ static void load_v_frag(const void* v_blk, int d_slice, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        (void)k_slice;
        const auto* vb = static_cast<const char*>(v_blk);
        const int dt = d_slice >> 1;
        const int dh = d_slice & 1;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(vb + (lane * 8 + dt) * 4);
        uint32_t h[4];
        dq4(w, h);
        b_frag[0] = h[dh];
        b_frag[1] = h[2 + dh];
    }
};

template <>
struct KvCodec<kv::Format::int4> {
    static constexpr std::size_t k_key_block_bytes = kv::spec(kv::Format::int4).k_block_bytes;
    static constexpr std::size_t k_val_block_bytes = kv::spec(kv::Format::int4).v_block_bytes;
    static constexpr std::size_t k_aux_block_bytes = kv::spec(kv::Format::int4).aux_block_bytes;
    static constexpr float k_key_offset = 0.5f;
    static constexpr float k_val_offset = 0.5f;
    static constexpr float k_score_scale = k_q_scale / 128.0f;
    static constexpr float k_out_scale = kvf::i4::k_step * k_rsqrt_d;
    using BlockRegs = BlockPair<K4Regs, V4Regs>;

    __device__ __forceinline__ static void pack_k_warp(const float (&k_reg)[4], int lane,
                                                       int pos_in_blk, void* k_blk, void* aux_blk) {
        (void)aux_blk;
        float y[4] = {k_reg[0], k_reg[1], k_reg[2], k_reg[3]};
        const float norm = sqrtf(warp_reduce_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]));
        rotate_row(y, lane);
        const float inv = norm > 0.0f ? (1.0f / norm) : 0.0f;
        float num = 0.0f;
        float den = 0.0f;
        uint32_t nibs4 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int n = kvf::i4::code_of(y[e] * inv);
            nibs4 |= static_cast<uint32_t>(n) << (4 * e);
            const float c = static_cast<float>(n) - 7.5f;
            num = fmaf(y[e], c, num);
            den = fmaf(c, c, den);
        }
        num = warp_reduce_sum(num);
        den = warp_reduce_sum(den);
        auto* kb = static_cast<char*>(k_blk);
        pack_k4_shfl(nibs4, lane, pos_in_blk, kb);
        if (lane == 16) {
            *reinterpret_cast<__half*>(kb + kvf::i4::k_scale_off(pos_in_blk)) = __float2half_rn(num / den);
        }
    }

    __device__ __forceinline__ static void pack_v_warp(const float (&v_reg)[4], int lane,
                                                       int pos_in_blk, void* v_blk) {
        KvCodec<kv::Format::k8v4>::pack_v_warp(v_reg, lane, pos_in_blk, v_blk);
    }

    __device__ __forceinline__ static void copy_k_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        const auto* sb = static_cast<const char*>(src_blk);
        auto* db = static_cast<char*>(dst_blk);
        copy_k4_slot(sb, js, db, jd, lane);
        if (lane == 16) {
            *reinterpret_cast<__half*>(db + kvf::i4::k_scale_off(jd)) =
                *reinterpret_cast<const __half*>(sb + kvf::i4::k_scale_off(js));
        }
    }

    __device__ __forceinline__ static void copy_v_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        copy_v4_slot(static_cast<const char*>(src_blk), js, static_cast<char*>(dst_blk), jd, lane);
    }

    __device__ __forceinline__ static void load_k_scales(const void* k_blk, int n_half, int lane,
                                                         float& scale0, float& scale1) {
        (void)n_half;
        const auto* kb = static_cast<const char*>(k_blk);
        const uint32_t ks = *reinterpret_cast<const uint32_t*>(kb + k_lb_blk * k_d / 2 + 4 * (lane >> 2));
        const float2 s = __half22float2(h2_of(ks));
        scale0 = s.x;
        scale1 = s.y;
    }

    __device__ __forceinline__ static void load_k_frag(const void* k_blk, int n_half, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        const auto* kb = static_cast<const char*>(k_blk);
        const int kk = k_slice >> 1;
        const int half_k = k_slice & 1;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(
            kb + (lane * 8 + 2 * kk + (n_half & 1)) * 4);
        uint32_t h[4];
        dq4(w, h);
        b_frag[0] = h[2 * half_k + 0];
        b_frag[1] = h[2 * half_k + 1];
    }

    __device__ __forceinline__ static void project_q_row(const float (&q_reg)[4], int lane,
                                                         float (&q_proj_out)[4]) {
        (void)lane;
#pragma unroll
        for (int e = 0; e < 4; ++e) q_proj_out[e] = q_reg[e];
    }

    __device__ __forceinline__ static void load_aux_scales(const void* aux_blk, int n_half,
                                                           int lane, float& r0, float& r1) {
        (void)aux_blk; (void)n_half; (void)lane;
        r0 = 0.0f;
        r1 = 0.0f;
    }

    __device__ __forceinline__ static void load_aux_frag(const void* aux_blk, int n_half,
                                                         int k_slice, int lane,
                                                         uint32_t (&b_frag)[2]) {
        (void)aux_blk; (void)n_half; (void)k_slice; (void)lane;
        b_frag[0] = 0u;
        b_frag[1] = 0u;
    }

    __device__ __forceinline__ static void load_v_frag(const void* v_blk, int d_slice, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        KvCodec<kv::Format::k8v4>::load_v_frag(v_blk, d_slice, k_slice, lane, b_frag);
    }
};

template <>
struct KvCodec<kv::Format::fp4> {
    static constexpr std::size_t k_key_block_bytes = kv::spec(kv::Format::fp4).k_block_bytes;
    static constexpr std::size_t k_val_block_bytes = kv::spec(kv::Format::fp4).v_block_bytes;
    static constexpr std::size_t k_aux_block_bytes = kv::spec(kv::Format::fp4).aux_block_bytes;
    static constexpr float k_key_offset = 0.0f;
    static constexpr float k_val_offset = 0.0f;
    // Folding the power-of-two factor 16 into score_scale keeps load_k_scales() == 1.0f bit-exact.
    static constexpr float k_score_scale = kvf::f4::k_unit * (k_q_scale / 128.0f);
    static constexpr float k_out_scale = kvf::f4::k_unit / 128.0f;
    using BlockRegs = BlockPair<KFRegs, VFRegs>;

    __device__ __forceinline__ static void pack_k_warp(const float (&k_reg)[4], int lane,
                                                       int pos_in_blk, void* k_blk, void* aux_blk) {
        (void)aux_blk;
        float y[4] = {k_reg[0], k_reg[1], k_reg[2], k_reg[3]};
        rotate_row(y, lane);
        auto* kb = static_cast<char*>(k_blk);
        const uint32_t nibs4 = encode_fp4_nibs<true>(y, lane, pos_in_blk, kb);
        pack_k4_shfl(nibs4, lane, pos_in_blk, kb);
    }

    __device__ __forceinline__ static void pack_v_warp(const float (&v_reg)[4], int lane,
                                                       int pos_in_blk, void* v_blk) {
        float y[4] = {v_reg[0], v_reg[1], v_reg[2], v_reg[3]};
        rotate_row(y, lane);
        auto* vb = static_cast<char*>(v_blk);
        const uint32_t nibs4 = encode_fp4_nibs<false>(y, lane, pos_in_blk, vb);
        pack_v4_shfl(nibs4, lane, pos_in_blk, vb);
    }

    __device__ __forceinline__ static void copy_k_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        const auto* sb = static_cast<const char*>(src_blk);
        auto* db = static_cast<char*>(dst_blk);
        copy_k4_slot(sb, js, db, jd, lane);
        if (lane < 2) {
            reinterpret_cast<uint32_t*>(db + kvf::f4::k_scale_off(jd, 0))[lane] =
                reinterpret_cast<const uint32_t*>(sb + kvf::f4::k_scale_off(js, 0))[lane];
        }
    }

    __device__ __forceinline__ static void copy_v_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        const auto* sb = static_cast<const char*>(src_blk);
        auto* db = static_cast<char*>(dst_blk);
        copy_v4_slot(sb, js, db, jd, lane);
        if (lane < 8) db[kvf::f4::v_scale_off(jd, lane)] = sb[kvf::f4::v_scale_off(js, lane)];
    }

    __device__ __forceinline__ static void load_k_scales(const void* k_blk, int n_half, int lane,
                                                         float& scale0, float& scale1) {
        (void)k_blk; (void)n_half; (void)lane;
        scale0 = 1.0f;
        scale1 = 1.0f;
    }

    __device__ __forceinline__ static void load_k_frag(const void* k_blk, int n_half, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        const auto* kb = static_cast<const char*>(k_blk);
        const int kk = k_slice >> 1;
        const int half_k = k_slice & 1;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(
            kb + (lane * 8 + 2 * kk + (n_half & 1)) * 4);
        uint32_t h[4];
        e2m1x8(w, h);
        const uint8_t sb = static_cast<uint8_t>(
            kb[kvf::f4::k_scale_off((lane >> 2) + (n_half & 1) * 8, k_slice)]);
        const uint32_t sc = sbcast_fp4(static_cast<uint32_t>(sb), 0);
        b_frag[0] = hmul2_u(h[2 * half_k + 0], sc);
        b_frag[1] = hmul2_u(h[2 * half_k + 1], sc);
    }

    __device__ __forceinline__ static void project_q_row(const float (&q_reg)[4], int lane,
                                                         float (&q_proj_out)[4]) {
        (void)lane;
#pragma unroll
        for (int e = 0; e < 4; ++e) q_proj_out[e] = q_reg[e];
    }

    __device__ __forceinline__ static void load_aux_scales(const void* aux_blk, int n_half,
                                                           int lane, float& r0, float& r1) {
        (void)aux_blk; (void)n_half; (void)lane;
        r0 = 0.0f;
        r1 = 0.0f;
    }

    __device__ __forceinline__ static void load_aux_frag(const void* aux_blk, int n_half,
                                                         int k_slice, int lane,
                                                         uint32_t (&b_frag)[2]) {
        (void)aux_blk; (void)n_half; (void)k_slice; (void)lane;
        b_frag[0] = 0u;
        b_frag[1] = 0u;
    }

    __device__ __forceinline__ static void load_v_frag(const void* v_blk, int d_slice, int k_slice,
                                                       int lane, uint32_t (&b_frag)[2]) {
        (void)k_slice;
        const auto* vb = static_cast<const char*>(v_blk);
        const int dt = d_slice >> 1;
        const int dh = d_slice & 1;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(vb + (lane * 8 + dt) * 4);
        const uint32_t sv = *reinterpret_cast<const uint32_t*>(
            vb + kvf::f4::v_scale_off(2 * (lane & 3), dt));
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::f4::k_v_scale_cap) * 0x10001u;
        uint32_t h[4];
        e2m1x8(w, h);
        const uint32_t s0 = vclamp_u(__byte_perm(sv, 0u, 0x1404u) >> 1, k_cap);
        const uint32_t s1 = vclamp_u(__byte_perm(sv, 0u, 0x3424u) >> 1, k_cap);
        b_frag[0] = hmul2_u(h[dh], s0);
        b_frag[1] = hmul2_u(h[2 + dh], s1);
    }
};

template <class Codec>
__device__ __forceinline__ float koff_of(float qsum) {
    if constexpr (Codec::k_key_offset != 0.0f) return qsum * Codec::k_key_offset;
    return 0.0f;
}

template <class Codec>
__device__ __forceinline__ float voff_add(float acc, float l) {
    if constexpr (Codec::k_val_offset != 0.0f) return acc + Codec::k_val_offset * l;
    return acc;
}

__device__ __forceinline__ float store_f16_row(const float (&x)[4], __half* row, int lane) {
    float qs = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const __half h = __float2half_rn(x[e]);
        row[4 * lane + e] = h;
        qs += __half2float(h);
    }
    return warp_reduce_sum(qs);
}

template <int Ntn>
struct LbSoft {
    float qsum[Ntn][2];
    float m[Ntn][2];
    float l[Ntn][2];
    float acc[8][Ntn][4];

    template <class QsFn>
    __device__ __forceinline__ void init(QsFn&& qsum_of, int lane) {
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                qsum[nn][h] = qsum_of(8 * nn + 2 * (lane & 3) + h);
                m[nn][h] = k_neg_init;
                l[nn][h] = 0.0f;
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[dt][nn][v] = 0.0f;
        }
    }
};

template <class Codec, int Ntn, class QFragFn, class FixFn>
__device__ __forceinline__ void attend_lb_block(const typename Codec::BlockRegs& r,
                                                QFragFn&& qfrag, FixFn&& fix, LbSoft<Ntn>& st,
                                                int lane) {
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    float s[Ntn][4];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) s[nn][0] = s[nn][1] = s[nn][2] = s[nn][3] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t a0[4], a1[4];
        r.k_frags(kk, a0, a1);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(s[nn], a0, qfrag(nn, 2 * kk, 0), qfrag(nn, 2 * kk, 1));
            mma_m16n8k16_f16(s[nn], a1, qfrag(nn, 2 * kk + 1, 0), qfrag(nn, 2 * kk + 1, 1));
        }
    }
    const float2 ks_raw = r.k_scale();
    const float ks0 = ks_raw.x * Codec::k_score_scale;
    const float ks1 = ks_raw.y * Codec::k_score_scale;
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int key = gid + (v >> 1) * 8;
            const int row = 8 * nn + 2 * t4 + (v & 1);
            float sc = s[nn][v];
            if constexpr (Codec::k_key_offset != 0.0f) sc += st.qsum[nn][v & 1];
            s[nn][v] = fix(key, row, sc * ((v >> 1) ? ks1 : ks0));
        }
    }
    bool grow = false;
    float fac[Ntn][2];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mx = fmaxf(s[nn][h], s[nn][h + 2]);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            const float mn = fmaxf(st.m[nn][h], mx);
            fac[nn][h] = ex2_approx_ftz(st.m[nn][h] - mn);
            grow |= (mn > st.m[nn][h]);
            st.m[nn][h] = mn;
            st.l[nn][h] *= fac[nn][h];
        }
    }
    if (__any_sync(0xFFFFFFFFu, grow)) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
#pragma unroll
            for (int nn = 0; nn < Ntn; ++nn)
#pragma unroll
                for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] *= fac[nn][v & 1];
    }
    uint32_t pb[Ntn][2];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
        const uint32_t p01 = pack_f16x2(ex2_approx_ftz(s[nn][0] - st.m[nn][0]),
                                        ex2_approx_ftz(s[nn][1] - st.m[nn][1]));
        const uint32_t p23 = pack_f16x2(ex2_approx_ftz(s[nn][2] - st.m[nn][0]),
                                        ex2_approx_ftz(s[nn][3] - st.m[nn][1]));
        const float2 f01 = unpack_f16x2(p01);
        const float2 f23 = unpack_f16x2(p23);
        st.l[nn][0] += f01.x + f23.x;
        st.l[nn][1] += f01.y + f23.y;
        pb[nn][0] = movmatrix_x1(p01);
        pb[nn][1] = movmatrix_x1(p23);
    }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        uint32_t a[4];
        r.v_frag(dt, a);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) mma_m16n8k16_f16(st.acc[dt][nn], a, pb[nn][0], pb[nn][1]);
    }
}

template <class Codec, class GateFn>
__device__ __forceinline__ void write_lb_row(float (&x)[4], __nv_bfloat16* out,
                                             GateFn&& gate_logit, int lane) {
    unrotate_row(x, lane);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int dim = 4 * lane + e;
        y[e] = round_bf16(x[e] * Codec::k_out_scale) *
               (1.0f / (1.0f + ex2_approx_ftz(-gate_logit(dim) * k_log2e)));
    }
    reinterpret_cast<uint2*>(out)[lane] = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
}

template <class Fn>
void dispatch_lb_format(kv::Format fmt, Fn&& fn) {
    switch (fmt) {
        case kv::Format::int8: fn(KvCodec<kv::Format::int8>{}); return;
        case kv::Format::k8v4: fn(KvCodec<kv::Format::k8v4>{}); return;
        case kv::Format::int4: fn(KvCodec<kv::Format::int4>{}); return;
        case kv::Format::fp4:  fn(KvCodec<kv::Format::fp4>{}); return;
        default: SEPPIA_CHECK(false, "attn: not a low-bit KV format");
    }
}

}  // namespace seppia::kernels::attn::detail
