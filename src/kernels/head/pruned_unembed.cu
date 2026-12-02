#include "kernels/head/pruned_unembed.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::head::pruned {
namespace {

constexpr int k_k_steps = k_words_per_plane / 4;
constexpr int k_seed_top = 32;
constexpr float k_tau_lloyd2 = 0.9816f;
constexpr float k_bound_eps = 2e-3f;
constexpr float k_softcap = 30.0f;
constexpr float k_softcap_inv = 1.0f / 30.0f;
constexpr float k_softcap_safe_v = 249.0f;

static_assert(k_k_steps == 18 && k_k_steps * 4 == k_words_per_plane);

struct alignas(256) ScratchHeader {
    float h_norm[k_max_rows];
    float thresh_raw[k_max_rows];
    unsigned long long best_packed[k_max_rows];
    float cta_cand_est[k_max_rows][k_pass1_ctas];
    int32_t cta_cand_row[k_max_rows][k_pass1_ctas];
    uint32_t surv2_count;
    uint32_t surv3_count;
    uint32_t surv4_count;
    uint32_t done_ctas;
};

struct ScratchView {
    ScratchHeader* hdr;
    float* est;
    int32_t* surv2_rows;
    int32_t* surv3_rows;
    int32_t* surv4_rows;
    uint8_t* surv2_masks;
    uint8_t* surv3_masks;
    uint8_t* surv4_masks;
};

ScratchView bind_scratch(const Workspace& ws, int max_m, int rows) {
    auto* p = static_cast<uint8_t*>(ws.scratch);
    const std::size_t v = static_cast<std::size_t>(rows);
    ScratchView sv{};
    sv.hdr = reinterpret_cast<ScratchHeader*>(p);
    p += math::align_up(sizeof(ScratchHeader), k_align_bytes);
    sv.est = reinterpret_cast<float*>(p);
    p += math::align_up(static_cast<std::size_t>(max_m) * v * sizeof(float), k_align_bytes);
    sv.surv2_rows = reinterpret_cast<int32_t*>(p);
    sv.surv3_rows = sv.surv2_rows + v;
    sv.surv4_rows = sv.surv3_rows + v;
    p += math::align_up(3 * v * sizeof(int32_t), k_align_bytes);
    sv.surv2_masks = p;
    sv.surv3_masks = sv.surv2_masks + v;
    sv.surv4_masks = sv.surv3_masks + v;
    return sv;
}

__device__ __forceinline__ uint2 ld_u2_stream(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    if constexpr (l2::k_hinted<l2::Evict::first>) {
        // Streaming L1-bypass + L2 evict_first keeps est_buf/meta hot in L2 across passes.
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(r.x), "=r"(r.y) : "l"(ptr), "l"(pol));
    } else {
        asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
            : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t ld_u32_stream(const uint32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    if constexpr (l2::k_hinted<l2::Evict::first>) {
        // Streaming L1-bypass + L2 evict_first keeps est_buf/meta hot in L2 across passes.
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
            : "=r"(r) : "l"(ptr), "l"(pol));
    } else {
        asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
            : "=r"(r) : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t bits2_to_bf16x2(uint32_t w, int shift) {
    const uint32_t inv = ~(w >> shift);
    return 0x3F803F80u | ((inv & 1u) << 15) | ((inv & 2u) << 30);
}

__device__ __forceinline__ float softcap_logit(float v) {
    const float r = tanhf(round_bf16(v) * k_softcap_inv) * k_softcap;
    return (r == 0.0f) ? 0.0f : r;
}

__device__ __forceinline__ float bf16_prev(float x) {
    const uint16_t b = f32_to_bf16_bits(x);
    if ((b & 0x7FFFu) == 0u) return -__uint_as_float(0x00800000u);
    const uint16_t prev =
        (b & 0x8000u) ? static_cast<uint16_t>(b + 1u) : static_cast<uint16_t>(b - 1u);
    return bf16_bits_to_f32(prev);
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ float exact_dot_row_g16(const uint8_t* __restrict__ w_data,
                                                   const float* __restrict__ w_scales, int row,
                                                   const __nv_bfloat16* __restrict__ x_m, int gl) {
    constexpr std::size_t k_elem_bytes = (Fmt == weights::DenseFormat::bf16) ? 2 : 1;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(k_hidden) * k_elem_bytes;
    const uint8_t* wr = w_data + static_cast<std::size_t>(row) * k_row_bytes;
    float acc = 0.0f;

    if constexpr (Fmt == weights::DenseFormat::bf16) {
        constexpr int k_iters = k_hidden / (16 * 8);
#pragma unroll 1
        for (int it = 0; it < k_iters; ++it) {
            const int q = it * 16 + gl;
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr) + q);
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_m) + q);
            float wf[8], xf[8];
            unpack_bf16x8(wv, wf);
            unpack_bf16x8(xv, xf);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
        }
        return group_reduce_sum<16>(acc);
    } else {
        constexpr int k_iters = k_hidden / (16 * 16);
#pragma unroll 1
        for (int it = 0; it < k_iters; ++it) {
            const int q = it * 16 + gl;
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr) + q);
            const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x_m) + 2 * q);
            const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x_m) + 2 * q + 1);
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float wf[4];
                if constexpr (Fmt == weights::DenseFormat::fp8) {
                    fp8x::unpack_e4m3x4(ww[g], wf);
                } else {
                    const uint32_t lo = i8_sm_lo_to_bf16x2(ww[g]);
                    const uint32_t hi = i8_sm_hi_to_bf16x2(ww[g]);
                    wf[0] = bf16_lo_to_f32(lo);
                    wf[1] = bf16_hi_to_f32(lo);
                    wf[2] = bf16_lo_to_f32(hi);
                    wf[3] = bf16_hi_to_f32(hi);
                }
                acc = fmaf(wf[0], bf16_lo_to_f32(xw[2 * g]), acc);
                acc = fmaf(wf[1], bf16_hi_to_f32(xw[2 * g]), acc);
                acc = fmaf(wf[2], bf16_lo_to_f32(xw[2 * g + 1]), acc);
                acc = fmaf(wf[3], bf16_hi_to_f32(xw[2 * g + 1]), acc);
            }
        }
        const float sc = __ldg(w_scales + row) * ((Fmt == weights::DenseFormat::int8) ? k_int8_sm_unit : 1.0f);
        return group_reduce_sum<16>(acc) * sc;
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
build_index_kernel(const uint8_t* __restrict__ w_data, const float* __restrict__ w_scales, int rows,
                   uint2* __restrict__ plane01, uint32_t* __restrict__ plane2,
                   uint32_t* __restrict__ plane3, float4* __restrict__ meta01,
                   float4* __restrict__ meta23) {
    __shared__ float row_w[4][k_hidden];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= rows) return;

    float* rw = row_w[warp];
    constexpr std::size_t k_elem_bytes = (Fmt == weights::DenseFormat::bf16) ? 2 : 1;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(k_hidden) * k_elem_bytes;
    const uint8_t* wr = w_data + static_cast<std::size_t>(r) * k_row_bytes;
    const float scale = (Fmt == weights::DenseFormat::bf16) ? 1.0f : (__ldg(w_scales + r) * ((Fmt == weights::DenseFormat::int8) ? k_int8_sm_unit : 1.0f));

    float sum_sq = 0.0f;
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        const auto* wr4 = reinterpret_cast<const uint4*>(wr);
        for (int q = lane; q < k_hidden / 8; q += 32) {
            float wf[8];
            unpack_bf16x8(__ldg(wr4 + q), wf);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                rw[q * 8 + j] = wf[j];
                sum_sq = fmaf(wf[j], wf[j], sum_sq);
            }
        }
    } else {
        const auto* wr4 = reinterpret_cast<const uint4*>(wr);
        for (int q = lane; q < k_hidden / 16; q += 32) {
            float wf[16];
            if constexpr (Fmt == weights::DenseFormat::fp8) {
                fp8x::unpack_e4m3x16(__ldg(wr4 + q), wf);
            } else {
                unpack_i8_sm_x16(__ldg(wr4 + q), wf);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v = wf[j] * scale;
                rw[q * 16 + j] = v;
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
    }
    __syncwarp();

    const float rms = sqrtf(warp_reduce_sum(sum_sq) * (1.0f / static_cast<float>(k_hidden)));
    const float tau = k_tau_lloyd2 * rms;

    float c_sum = 0.0f;
    float d0_sum = 0.0f;
    float d1_sum = 0.0f;
    uint2* p01_row = plane01 + static_cast<std::size_t>(r) * k_words_per_plane;
    for (int k = 0; k < k_words_per_plane; ++k) {
        const float v = rw[k * 32 + lane];
        const bool b0 = (v >= 0.0f);
        const bool b1 = (b0 == (fabsf(v) >= tau));
        const float s0 = b0 ? 1.0f : -1.0f;
        const float s1 = b1 ? 1.0f : -1.0f;
        c_sum = fmaf(s0, s1, c_sum);
        d0_sum = fmaf(v, s0, d0_sum);
        d1_sum = fmaf(v, s1, d1_sum);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, b0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, b1);
        if (lane == 0) p01_row[k] = make_uint2(m0, m1);
    }

    const double c = static_cast<double>(warp_reduce_sum(c_sum));
    const double d0 = static_cast<double>(warp_reduce_sum(d0_sum));
    const double d1 = static_cast<double>(warp_reduce_sum(d1_sum));
    const double nd = static_cast<double>(k_hidden);
    const double det = nd * nd - c * c;
    float a0 = 0.0f;
    float a1 = 0.0f;
    if (det > 1e-6) {
        a0 = static_cast<float>((nd * d0 - c * d1) / det);
        a1 = static_cast<float>((nd * d1 - c * d0) / det);
    } else {
        a0 = static_cast<float>(d0 / nd);
        a1 = 0.0f;
    }

    float r2_sq = 0.0f;
    float abs_r2 = 0.0f;
    uint32_t* p2_row = plane2 + static_cast<std::size_t>(r) * k_words_per_plane;
    for (int k = 0; k < k_words_per_plane; ++k) {
        const float v = rw[k * 32 + lane];
        const bool b0 = (v >= 0.0f);
        const bool b1 = (b0 == (fabsf(v) >= tau));
        const float w2 = (b0 ? a0 : -a0) + (b1 ? a1 : -a1);
        const float res2 = v - w2;
        rw[k * 32 + lane] = res2;
        r2_sq = fmaf(res2, res2, r2_sq);
        abs_r2 += fabsf(res2);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, res2 >= 0.0f);
        if (lane == 0) p2_row[k] = m2;
    }

    const float r2 = sqrtf(warp_reduce_sum(r2_sq));
    const float a2 = warp_reduce_sum(abs_r2) * (1.0f / static_cast<float>(k_hidden));

    float r3_sq = 0.0f;
    float abs_r3 = 0.0f;
    uint32_t* p3_row = plane3 + static_cast<std::size_t>(r) * k_words_per_plane;
    for (int k = 0; k < k_words_per_plane; ++k) {
        const float res2 = rw[k * 32 + lane];
        const float res3 = res2 - (res2 >= 0.0f ? a2 : -a2);
        rw[k * 32 + lane] = res3;
        r3_sq = fmaf(res3, res3, r3_sq);
        abs_r3 += fabsf(res3);
        const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, res3 >= 0.0f);
        if (lane == 0) p3_row[k] = m3;
    }

    const float r3 = sqrtf(warp_reduce_sum(r3_sq));
    const float a3 = warp_reduce_sum(abs_r3) * (1.0f / static_cast<float>(k_hidden));

    float r4_sq = 0.0f;
    for (int k = 0; k < k_words_per_plane; ++k) {
        const float res3 = rw[k * 32 + lane];
        const float res4 = res3 - (res3 >= 0.0f ? a3 : -a3);
        r4_sq = fmaf(res4, res4, r4_sq);
    }
    const float r4 = sqrtf(warp_reduce_sum(r4_sq));

    if (lane == 0) {
        meta01[r] = make_float4(a0, a1, r2, 0.0f);
        meta23[r] = make_float4(a2, r3, a3, r4);
    }
}

__global__ void __launch_bounds__(256)
prep_query_kernel(const __nv_bfloat16* __restrict__ x_bf16, int m_count,
                  ScratchHeader* __restrict__ hdr) {
    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int m = 0; m < m_count; ++m) {
        const auto* xm4 =
            reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(m) * k_hidden);
        float s = 0.0f;
        for (int q = threadIdx.x; q < k_hidden / 8; q += 256) {
            float xf[8];
            unpack_bf16x8(__ldg(xm4 + q), xf);
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(xf[j], xf[j], s);
        }
        s = warp_reduce_sum(s);
        if (lane == 0) warp_sums[warp] = s;
        __syncthreads();
        if (warp == 0) {
            const float tot = warp_reduce_sum(lane < 8 ? warp_sums[lane] : 0.0f);
            if (lane == 0) {
                hdr->h_norm[m] = sqrtf(tot);
                hdr->best_packed[m] = 0ull;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        hdr->surv2_count = 0u;
        hdr->surv3_count = 0u;
        hdr->surv4_count = 0u;
        hdr->done_ctas = 0u;
    }
}

__global__ void __launch_bounds__(256)
pass1_plane01_mma_kernel(const __nv_bfloat16* __restrict__ x_bf16, int m_count,
                         const uint2* __restrict__ plane01, const float4* __restrict__ meta01,
                         int rows, ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf) {
    __shared__ float warp_e[k_max_rows][8];
    __shared__ int32_t warp_r[k_max_rows][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    const bool lx = (g < m_count);
    const uint64_t pol = l2::policy<l2::Evict::first>();

    float best_e0 = -CUDART_INF_F;
    int32_t best_r0 = -1;
    float best_e1 = -CUDART_INF_F;
    int32_t best_r1 = -1;

    const int step_rows = static_cast<int>(gridDim.x) * 128;
    for (int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 16; r0 < rows; r0 += step_rows) {
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool la = (ra < rows);
        const bool lb = (rb < rows);
        const uint2* pa = plane01 + static_cast<std::size_t>(la ? ra : 0) * k_words_per_plane;
        const uint2* pb = plane01 + static_cast<std::size_t>(lb ? rb : 0) * k_words_per_plane;
        const __nv_bfloat16* xp0 =
            x_bf16 + static_cast<std::size_t>(lx ? g : 0) * k_hidden + t * 32;

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (int sb = 0; sb < k_k_steps; sb += 3) {
            uint2 wa_v[3], wb_v[3];
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int w_off = (sb + u) * 4 + t;
                wa_v[u] = la ? ld_u2_stream(pa + w_off, pol) : make_uint2(0u, 0u);
                wb_v[u] = lb ? ld_u2_stream(pb + w_off, pol) : make_uint2(0u, 0u);
            }
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const uint2 wa = wa_v[u];
                const uint2 wb = wb_v[u];
                const auto* xp4 = reinterpret_cast<const uint4*>(xp0 + (sb + u) * 128);
#pragma unroll
                for (int hc = 0; hc < 2; ++hc) {
                    const uint4 x0 = lx ? __ldg(xp4 + 2 * hc) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 x1 = lx ? __ldg(xp4 + 2 * hc + 1) : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    const int bbase = hc * 16;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t af0[4] = {
                            bits2_to_bf16x2(wa.x, bbase + 4 * s),
                            bits2_to_bf16x2(wb.x, bbase + 4 * s),
                            bits2_to_bf16x2(wa.x, bbase + 4 * s + 2),
                            bits2_to_bf16x2(wb.x, bbase + 4 * s + 2),
                        };
                        mma_m16n8k16_bf16(c0, af0, xw[2 * s], xw[2 * s + 1]);
                        const uint32_t af1[4] = {
                            bits2_to_bf16x2(wa.y, bbase + 4 * s),
                            bits2_to_bf16x2(wb.y, bbase + 4 * s),
                            bits2_to_bf16x2(wa.y, bbase + 4 * s + 2),
                            bits2_to_bf16x2(wb.y, bbase + 4 * s + 2),
                        };
                        mma_m16n8k16_bf16(c1, af1, xw[2 * s], xw[2 * s + 1]);
                    }
                }
            }
        }

        if (la) {
            const float4 ma = __ldg(meta01 + ra);
            if (m0 < m_count) {
                const float e = fmaf(ma.x, c0[0], ma.y * c1[0]);
                est_buf[static_cast<std::size_t>(m0) * rows + ra] = e;
                if (e > best_e0) {
                    best_e0 = e;
                    best_r0 = ra;
                }
            }
            if (m1 < m_count) {
                const float e = fmaf(ma.x, c0[1], ma.y * c1[1]);
                est_buf[static_cast<std::size_t>(m1) * rows + ra] = e;
                if (e > best_e1) {
                    best_e1 = e;
                    best_r1 = ra;
                }
            }
        }
        if (lb) {
            const float4 mb = __ldg(meta01 + rb);
            if (m0 < m_count) {
                const float e = fmaf(mb.x, c0[2], mb.y * c1[2]);
                est_buf[static_cast<std::size_t>(m0) * rows + rb] = e;
                if (e > best_e0) {
                    best_e0 = e;
                    best_r0 = rb;
                }
            }
            if (m1 < m_count) {
                const float e = fmaf(mb.x, c0[3], mb.y * c1[3]);
                est_buf[static_cast<std::size_t>(m1) * rows + rb] = e;
                if (e > best_e1) {
                    best_e1 = e;
                    best_r1 = rb;
                }
            }
        }
    }

#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, best_e0, off);
        const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, best_r0, off);
        if (ov0 > best_e0 || (ov0 == best_e0 && oi0 >= 0 && (best_r0 < 0 || oi0 < best_r0))) {
            best_e0 = ov0;
            best_r0 = oi0;
        }
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, best_e1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, best_r1, off);
        if (ov1 > best_e1 || (ov1 == best_e1 && oi1 >= 0 && (best_r1 < 0 || oi1 < best_r1))) {
            best_e1 = ov1;
            best_r1 = oi1;
        }
    }

    if (g == 0) {
        if (m0 < m_count) {
            warp_e[m0][warp] = best_e0;
            warp_r[m0][warp] = best_r0;
        }
        if (m1 < m_count) {
            warp_e[m1][warp] = best_e1;
            warp_r[m1][warp] = best_r1;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < m_count) {
        const int m = lane;
        float be = -CUDART_INF_F;
        int32_t br = -1;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float v = warp_e[m][w];
            const int32_t r = warp_r[m][w];
            if (v > be || (v == be && r >= 0 && (br < 0 || r < br))) {
                be = v;
                br = r;
            }
        }
        hdr->cta_cand_est[m][blockIdx.x] = be;
        hdr->cta_cand_row[m][blockIdx.x] = br;
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256)
seed_exact_kernel(const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ w_data,
                  const float* __restrict__ w_scales, int rows, ScratchHeader* __restrict__ hdr) {
    __shared__ float cand_est[k_pass1_ctas];
    __shared__ int32_t cand_row[k_pass1_ctas];
    __shared__ int32_t sel_rows[k_seed_top];
    __shared__ unsigned long long seed_packed[k_seed_top];
    __shared__ float seed_raw[k_seed_top];

    const int m = static_cast<int>(blockIdx.x);
    if (threadIdx.x < k_pass1_ctas) {
        cand_est[threadIdx.x] = hdr->cta_cand_est[m][threadIdx.x];
        cand_row[threadIdx.x] = hdr->cta_cand_row[m][threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int picked = 0;
        sel_rows[picked++] = 0;
        for (int k = 0; k < k_seed_top - 1; ++k) {
            float bv = -CUDART_INF_F;
            int best_j = -1;
            for (int j = 0; j < k_pass1_ctas; ++j) {
                if (cand_row[j] > 0 && cand_est[j] > bv) {
                    bv = cand_est[j];
                    best_j = j;
                }
            }
            if (best_j < 0) break;
            sel_rows[picked++] = cand_row[best_j];
            cand_row[best_j] = -1;
        }
        for (int k = picked; k < k_seed_top; ++k) sel_rows[k] = -1;
    }
    __syncthreads();

    const int g16 = threadIdx.x >> 4;
    const int gl = threadIdx.x & 15;
    const __nv_bfloat16* x_m = x_bf16 + static_cast<std::size_t>(m) * k_hidden;

    for (int s = g16; s < k_seed_top; s += 16) {
        const int r = sel_rows[s];
        if (r >= 0 && r < rows) {
            const float raw_v = exact_dot_row_g16<Fmt>(w_data, w_scales, r, x_m, gl);
            if (gl == 0) {
                const float lg = softcap_logit(raw_v);
                seed_packed[s] = pack_argmax(lg, static_cast<uint32_t>(r));
                seed_raw[s] = raw_v;
            }
        } else if (gl == 0) {
            seed_packed[s] = 0ull;
            seed_raw[s] = -CUDART_INF_F;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        unsigned long long bp = 0ull;
        float br = -CUDART_INF_F;
        for (int s = 0; s < k_seed_top; ++s) {
            if (seed_packed[s] > bp) {
                bp = seed_packed[s];
                br = seed_raw[s];
            }
        }
        hdr->best_packed[m] = bp;
        const float hn = hdr->h_norm[m];
        if (hn == 0.0f) {
            hdr->thresh_raw[m] = 1e30f;
        } else {
            const float v_floor = fminf(bf16_prev(round_bf16(br)), k_softcap_safe_v);
            hdr->thresh_raw[m] = v_floor - k_bound_eps * hn;
        }
    }
}

__global__ void __launch_bounds__(256)
filter2_kernel(const float4* __restrict__ meta01, const float* __restrict__ est_buf, int m_count,
               int rows, ScratchHeader* __restrict__ hdr, int32_t* __restrict__ surv2_rows,
               uint8_t* __restrict__ surv2_masks) {
    __shared__ float thr[k_max_rows];
    __shared__ float hn[k_max_rows];
    if (static_cast<int>(threadIdx.x) < m_count) {
        thr[threadIdx.x] = hdr->thresh_raw[threadIdx.x];
        hn[threadIdx.x] = hdr->h_norm[threadIdx.x];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int stride = static_cast<int>(gridDim.x) * 256;
    const int base0 = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;

    for (int r = base0; r < rows; r += stride) {
        const float r2 = __ldg(&meta01[r].z);
        uint32_t mask = 0u;
        for (int m = 0; m < m_count; ++m) {
            const float e = est_buf[static_cast<std::size_t>(m) * rows + r];
            if (fmaf(r2, hn[m], e) >= thr[m]) mask |= (1u << m);
        }
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, mask != 0u);
        if (active == 0u) continue;
        const int count = __popc(active);
        uint32_t warp_off = 0u;
        if (lane == 0) warp_off = atomicAdd(&hdr->surv2_count, static_cast<uint32_t>(count));
        warp_off = __shfl_sync(0xFFFFFFFFu, warp_off, 0);
        if (mask != 0u) {
            const uint32_t pos =
                warp_off + static_cast<uint32_t>(__popc(active & ((1u << lane) - 1u)));
            surv2_rows[pos] = r;
            surv2_masks[pos] = static_cast<uint8_t>(mask);
        }
    }
}

template <int Stage>
__global__ void __launch_bounds__(256)
refine_plane_mma_kernel(const __nv_bfloat16* __restrict__ x_bf16, int m_count,
                        const uint32_t* __restrict__ plane, const float4* __restrict__ meta23,
                        int rows, ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf,
                        const int32_t* __restrict__ in_rows, const uint8_t* __restrict__ in_masks,
                        int32_t* __restrict__ out_rows, uint8_t* __restrict__ out_masks) {
    const uint32_t n_in = (Stage == 2) ? hdr->surv2_count : hdr->surv3_count;
    if (n_in == 0u) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    const bool lx = (g < m_count);
    const float hn0 = (m0 < m_count) ? hdr->h_norm[m0] : 0.0f;
    const float hn1 = (m1 < m_count) ? hdr->h_norm[m1] : 0.0f;
    const float thr0 = (m0 < m_count) ? hdr->thresh_raw[m0] : 1e30f;
    const float thr1 = (m1 < m_count) ? hdr->thresh_raw[m1] : 1e30f;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint32_t step_rows = static_cast<uint32_t>(gridDim.x) * 128u;
    for (uint32_t idx0 = (static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(warp)) * 16u;
         idx0 < n_in; idx0 += step_rows) {
        const uint32_t ia = idx0 + static_cast<uint32_t>(g);
        const uint32_t ib = idx0 + static_cast<uint32_t>(g + 8);
        const bool la = (ia < n_in);
        const bool lb = (ib < n_in);
        const int ra = la ? in_rows[ia] : 0;
        const int rb = lb ? in_rows[ib] : 0;
        const uint32_t ima = la ? static_cast<uint32_t>(in_masks[ia]) : 0u;
        const uint32_t imb = lb ? static_cast<uint32_t>(in_masks[ib]) : 0u;

        const uint32_t* pa = plane + static_cast<std::size_t>(ra) * k_words_per_plane;
        const uint32_t* pb = plane + static_cast<std::size_t>(rb) * k_words_per_plane;
        const __nv_bfloat16* xp0 =
            x_bf16 + static_cast<std::size_t>(lx ? g : 0) * k_hidden + t * 32;

        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int sb = 0; sb < k_k_steps; sb += 3) {
            uint32_t wa_v[3], wb_v[3];
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int w_off = (sb + u) * 4 + t;
                wa_v[u] = la ? ld_u32_stream(pa + w_off, pol) : 0u;
                wb_v[u] = lb ? ld_u32_stream(pb + w_off, pol) : 0u;
            }
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const uint32_t wa = wa_v[u];
                const uint32_t wb = wb_v[u];
                const auto* xp4 = reinterpret_cast<const uint4*>(xp0 + (sb + u) * 128);
#pragma unroll
                for (int hc = 0; hc < 2; ++hc) {
                    const uint4 x0 = lx ? __ldg(xp4 + 2 * hc) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 x1 = lx ? __ldg(xp4 + 2 * hc + 1) : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    const int bbase = hc * 16;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t af[4] = {
                            bits2_to_bf16x2(wa, bbase + 4 * s),
                            bits2_to_bf16x2(wb, bbase + 4 * s),
                            bits2_to_bf16x2(wa, bbase + 4 * s + 2),
                            bits2_to_bf16x2(wb, bbase + 4 * s + 2),
                        };
                        mma_m16n8k16_bf16(c, af, xw[2 * s], xw[2 * s + 1]);
                    }
                }
            }
        }

        uint32_t oma = 0u;
        if (la) {
            const float4 m23 = __ldg(meta23 + ra);
            const float alpha = (Stage == 2) ? m23.x : m23.z;
            const float rad = (Stage == 2) ? m23.y : m23.w;
            if (m0 < m_count && (ima & (1u << m0))) {
                float* ep = est_buf + static_cast<std::size_t>(m0) * rows + ra;
                const float en = fmaf(alpha, c[0], *ep);
                *ep = en;
                if (fmaf(rad, hn0, en) >= thr0) oma |= (1u << m0);
            }
            if (m1 < m_count && (ima & (1u << m1))) {
                float* ep = est_buf + static_cast<std::size_t>(m1) * rows + ra;
                const float en = fmaf(alpha, c[1], *ep);
                *ep = en;
                if (fmaf(rad, hn1, en) >= thr1) oma |= (1u << m1);
            }
        }
        uint32_t omb = 0u;
        if (lb) {
            const float4 m23 = __ldg(meta23 + rb);
            const float alpha = (Stage == 2) ? m23.x : m23.z;
            const float rad = (Stage == 2) ? m23.y : m23.w;
            if (m0 < m_count && (imb & (1u << m0))) {
                float* ep = est_buf + static_cast<std::size_t>(m0) * rows + rb;
                const float en = fmaf(alpha, c[2], *ep);
                *ep = en;
                if (fmaf(rad, hn0, en) >= thr0) omb |= (1u << m0);
            }
            if (m1 < m_count && (imb & (1u << m1))) {
                float* ep = est_buf + static_cast<std::size_t>(m1) * rows + rb;
                const float en = fmaf(alpha, c[3], *ep);
                *ep = en;
                if (fmaf(rad, hn1, en) >= thr1) omb |= (1u << m1);
            }
        }

        oma |= __shfl_xor_sync(0xFFFFFFFFu, oma, 1);
        oma |= __shfl_xor_sync(0xFFFFFFFFu, oma, 2);
        omb |= __shfl_xor_sync(0xFFFFFFFFu, omb, 1);
        omb |= __shfl_xor_sync(0xFFFFFFFFu, omb, 2);

        if (t == 0) {
            uint32_t* cnt = (Stage == 2) ? &hdr->surv3_count : &hdr->surv4_count;
            if (la && oma != 0u) {
                const uint32_t pos = atomicAdd(cnt, 1u);
                out_rows[pos] = ra;
                out_masks[pos] = static_cast<uint8_t>(oma);
            }
            if (lb && omb != 0u) {
                const uint32_t pos = atomicAdd(cnt, 1u);
                out_rows[pos] = rb;
                out_masks[pos] = static_cast<uint8_t>(omb);
            }
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256)
verify_finalize_kernel(const __nv_bfloat16* __restrict__ x_bf16, int m_count,
                       const uint8_t* __restrict__ w_data, const float* __restrict__ w_scales,
                       int rows, ScratchHeader* __restrict__ hdr,
                       const int32_t* __restrict__ surv4_rows,
                       const uint8_t* __restrict__ surv4_masks, int32_t* __restrict__ out,
                       Stats* __restrict__ stats_dev) {
    __shared__ bool is_last;
    const uint32_t n4 = hdr->surv4_count;
    const int g16 = threadIdx.x >> 4;
    const int gl = threadIdx.x & 15;
    const uint32_t total_g16 = static_cast<uint32_t>(gridDim.x) * 16u;

    for (uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 16u + static_cast<uint32_t>(g16);
         idx < n4; idx += total_g16) {
        const int r = surv4_rows[idx];
        const uint32_t mask = static_cast<uint32_t>(surv4_masks[idx]);
#pragma unroll 1
        for (int m = 0; m < m_count; ++m) {
            if (mask & (1u << m)) {
                const __nv_bfloat16* x_m = x_bf16 + static_cast<std::size_t>(m) * k_hidden;
                const float raw_v = exact_dot_row_g16<Fmt>(w_data, w_scales, r, x_m, gl);
                if (gl == 0) {
                    const float lg = softcap_logit(raw_v);
                    atomicMax(&hdr->best_packed[m], pack_argmax(lg, static_cast<uint32_t>(r)));
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t done = atomicAdd(&hdr->done_ctas, 1u);
        is_last = (done + 1u == gridDim.x);
    }
    __syncthreads();
    if (!is_last) return;

    if (static_cast<int>(threadIdx.x) < m_count) {
        const int m = static_cast<int>(threadIdx.x);
        out[m] = static_cast<int32_t>(unpack_argmax_index(hdr->best_packed[m]));
    }
    if (threadIdx.x == 0 && stats_dev != nullptr) {
        stats_dev->surv2_rows = hdr->surv2_count;
        stats_dev->surv3_rows = hdr->surv3_count;
        stats_dev->surv4_rows = hdr->surv4_count;
        stats_dev->total_rows = static_cast<uint32_t>(rows);
    }
}

template <weights::DenseFormat Fmt>
void launch_pipeline(const __nv_bfloat16* x_bf16, int m, const weights::Dense& w, const Index& idx,
                     int32_t* out, const ScratchView& sv, Stream stream, Stats* stats_dev) {
    const int rows = idx.rows;
    const auto* w_data = static_cast<const uint8_t*>(w.data);
    const auto* w_scales = static_cast<const float*>(w.scales);
    const auto* p01 = reinterpret_cast<const uint2*>(idx.plane01);
    const auto* m01 = reinterpret_cast<const float4*>(idx.meta01);
    const auto* m23 = reinterpret_cast<const float4*>(idx.meta23);

    prep_query_kernel<<<1, 256, 0, stream>>>(x_bf16, m, sv.hdr);
    CUDA_CHECK(cudaGetLastError());

    pass1_plane01_mma_kernel<<<k_pass1_ctas, 256, 0, stream>>>(x_bf16, m, p01, m01, rows, sv.hdr,
                                                               sv.est);
    CUDA_CHECK(cudaGetLastError());

    seed_exact_kernel<Fmt><<<static_cast<unsigned>(m), 256, 0, stream>>>(x_bf16, w_data, w_scales,
                                                                         rows, sv.hdr);
    CUDA_CHECK(cudaGetLastError());

    const unsigned filter_grid =
        static_cast<unsigned>(std::min(k_pass1_ctas, (rows + 255) / 256));
    filter2_kernel<<<filter_grid, 256, 0, stream>>>(m01, sv.est, m, rows, sv.hdr, sv.surv2_rows,
                                                    sv.surv2_masks);
    CUDA_CHECK(cudaGetLastError());

    refine_plane_mma_kernel<2><<<k_pass1_ctas, 256, 0, stream>>>(
        x_bf16, m, idx.plane2, m23, rows, sv.hdr, sv.est, sv.surv2_rows, sv.surv2_masks,
        sv.surv3_rows, sv.surv3_masks);
    CUDA_CHECK(cudaGetLastError());

    refine_plane_mma_kernel<3><<<k_pass1_ctas, 256, 0, stream>>>(
        x_bf16, m, idx.plane3, m23, rows, sv.hdr, sv.est, sv.surv3_rows, sv.surv3_masks,
        sv.surv4_rows, sv.surv4_masks);
    CUDA_CHECK(cudaGetLastError());

    verify_finalize_kernel<Fmt><<<k_pass1_ctas, 256, 0, stream>>>(
        x_bf16, m, w_data, w_scales, rows, sv.hdr, sv.surv4_rows, sv.surv4_masks, out, stats_dev);
    CUDA_CHECK(cudaGetLastError());
}

void validate_weights(const weights::Dense& w) {
    SEPPIA_CHECK(w.data != nullptr && w.rows > 0 && w.cols == k_hidden && w.row_map == nullptr,
                 "head::pruned: unsupported weight descriptor");
    if (w.format == weights::DenseFormat::int8 || w.format == weights::DenseFormat::fp8) {
        SEPPIA_CHECK(w.scales != nullptr, "head::pruned: int8/fp8 weights require scales");
    } else {
        SEPPIA_CHECK(w.format == weights::DenseFormat::bf16 && w.scales == nullptr,
                     "head::pruned: format must be int8, fp8, or bf16");
    }
}

void validate_index(const Index& idx, int rows) {
    SEPPIA_CHECK(idx.plane01 && idx.plane2 && idx.plane3 && idx.meta01 && idx.meta23,
                 "head::pruned: null index pointer");
    SEPPIA_CHECK(idx.rows == rows && idx.cols == k_hidden, "head::pruned: index shape mismatch");
}

}  // namespace

void build(const weights::Dense& w, const Index& idx, Stream stream) {
    validate_weights(w);
    validate_index(idx, w.rows);
    const unsigned grid = static_cast<unsigned>((w.rows + 3) / 4);
    const auto* w_data = static_cast<const uint8_t*>(w.data);
    const auto* w_scales = static_cast<const float*>(w.scales);
    auto* p01 = reinterpret_cast<uint2*>(idx.plane01);
    auto* m01 = reinterpret_cast<float4*>(idx.meta01);
    auto* m23 = reinterpret_cast<float4*>(idx.meta23);

    switch (w.format) {
        case weights::DenseFormat::int8:
            build_index_kernel<weights::DenseFormat::int8><<<grid, 128, 0, stream>>>(
                w_data, w_scales, w.rows, p01, idx.plane2, idx.plane3, m01, m23);
            break;
        case weights::DenseFormat::fp8:
            build_index_kernel<weights::DenseFormat::fp8><<<grid, 128, 0, stream>>>(
                w_data, w_scales, w.rows, p01, idx.plane2, idx.plane3, m01, m23);
            break;
        case weights::DenseFormat::bf16:
            build_index_kernel<weights::DenseFormat::bf16><<<grid, 128, 0, stream>>>(
                w_data, w_scales, w.rows, p01, idx.plane2, idx.plane3, m01, m23);
            break;
        default:
            SEPPIA_CHECK(false, "head::pruned::build: unsupported format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void argmax(const void* x_bf16, int m, const weights::Dense& w, const Index& idx, int32_t* out,
            const Workspace& ws, Stream stream, Stats* stats_dev) {
    SEPPIA_CHECK(x_bf16 && out && ws.scratch, "head::pruned::argmax: null argument");
    SEPPIA_CHECK(m >= 1 && m <= k_max_rows, "head::pruned::argmax: m must be in 1..8");
    validate_weights(w);
    validate_index(idx, w.rows);
    SEPPIA_CHECK(ws.scratch_bytes >= workspace_bytes(m, w.rows),
                 "head::pruned::argmax: workspace too small");

    const ScratchView sv = bind_scratch(ws, m, w.rows);
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);

    switch (w.format) {
        case weights::DenseFormat::int8:
            launch_pipeline<weights::DenseFormat::int8>(x, m, w, idx, out, sv, stream, stats_dev);
            break;
        case weights::DenseFormat::fp8:
            launch_pipeline<weights::DenseFormat::fp8>(x, m, w, idx, out, sv, stream, stats_dev);
            break;
        case weights::DenseFormat::bf16:
            launch_pipeline<weights::DenseFormat::bf16>(x, m, w, idx, out, sv, stream, stats_dev);
            break;
        default:
            SEPPIA_CHECK(false, "head::pruned::argmax: unsupported format");
    }
}

}  // namespace seppia::kernels::head::pruned
