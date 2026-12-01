#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels {

inline constexpr float k_int8_sm_unit = 64.0f;

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16_bits(lo)) |
           (static_cast<uint32_t>(f32_to_bf16_bits(hi)) << 16);
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
    out[0] = bf16_lo_to_f32(v.x);
    out[1] = bf16_hi_to_f32(v.x);
    out[2] = bf16_lo_to_f32(v.y);
    out[3] = bf16_hi_to_f32(v.y);
    out[4] = bf16_lo_to_f32(v.z);
    out[5] = bf16_hi_to_f32(v.z);
    out[6] = bf16_lo_to_f32(v.w);
    out[7] = bf16_hi_to_f32(v.w);
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 unpack_f16x2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

// Sign-magnitude INT8 bytes masked into BF16 subnormals (|q|*2^-133); FMA by 2^127 (+ -0.0) yields exact q*2^-6.
__device__ __forceinline__ uint32_t i8_sm_lo_to_bf16x2(uint32_t word) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;"
        : "=r"(r)
        : "r"(word & 0x807F807Fu), "r"(0x7F007F00u), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ uint32_t i8_sm_hi_to_bf16x2(uint32_t word) {
    return i8_sm_lo_to_bf16x2(__funnelshift_l(word, word, 8));
}

__device__ __forceinline__ void unpack_i8_sm_x16(const uint4& v, float (&out)[16]) {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = i8_sm_lo_to_bf16x2(words[i]);
        const uint32_t hi = i8_sm_hi_to_bf16x2(words[i]);
        out[4 * i + 0] = bf16_lo_to_f32(lo);
        out[4 * i + 1] = bf16_hi_to_f32(lo);
        out[4 * i + 2] = bf16_lo_to_f32(hi);
        out[4 * i + 3] = bf16_hi_to_f32(hi);
    }
}

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {
    return __dp4a(static_cast<int>(a), static_cast<int>(b), acc);
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <int k_lanes>
__device__ __forceinline__ uint32_t lane_group_mask() {
    static_assert(k_lanes == 16 || k_lanes == 32);
    return k_lanes == 32 ? 0xFFFFFFFFu : (0xFFFFu << (threadIdx.x & 16));
}

template <int k_lanes>
__device__ __forceinline__ float group_reduce_sum(float v) {
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int offset = k_lanes / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(mask, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
    return group_reduce_sum<16>(v);
}

__device__ __forceinline__ uint32_t float_order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t pack_argmax(float score, uint32_t index) {
    return (static_cast<uint64_t>(float_order_key(score)) << 32) | (0xFFFFFFFFu - index);
}

__device__ __forceinline__ uint32_t unpack_argmax_index(uint64_t packed) {
    return 0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFu);
}

}  // namespace seppia::kernels
