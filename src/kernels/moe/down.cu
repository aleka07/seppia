#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

__device__ __forceinline__ void apply_down_epilogue(int tile, int m, const float (&sbuf)[k_max_m][k_tile],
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

template <int k_fmt, l2::Evict E>
__global__ void __launch_bounds__(k_down_warps * 32)
moe_down_fused_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           int m, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ out,
                           float* __restrict__ conv_hist) {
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

__device__ __forceinline__ std::size_t down_y_offset(int tile, int slot, int r, int n, int m) {
    return ((static_cast<std::size_t>(tile) * (k_topk * m) + slot) * k_tile + r) * m + n;
}

template <int k_fmt, bool k_loop, l2::Evict E>
__global__ void __launch_bounds__(k_split_warps * 32)
moe_down_split_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           int m, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ out,
                           float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                           uint32_t* __restrict__ arrived) {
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

template <weights::ExpertFormat k_fmt>
__global__ void __launch_bounds__(k_down_warps * 32)
moe_down_fused_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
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

    pdl_wait();
    const int u_count = nuniq;
    const int p = warp / k_down_groups;
    const int c = 4 * (warp % k_down_groups) + t;

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const int u = base + p;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) {
            const int e = uexp[u];
            const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
            const std::size_t row1 = row0 + 8;
            uint32_t a0[16];
            uint32_t a1[16];
            decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
            decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

            const uint32_t kmask = g < m ? static_cast<uint32_t>((umask[u] >> (8 * g)) & 0xFFu) : 0u;
            uint32_t xv[16];
            if (kmask != 0u) {
                const auto* xp = reinterpret_cast<const uint8_t*>(
                    act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * k_k + 32 * c);
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const uint4 q = pdl_load_dep_u4(xp + 16 * v);
                    xv[4 * v + 0] = q.x;
                    xv[4 * v + 1] = q.y;
                    xv[4 * v + 2] = q.z;
                    xv[4 * v + 3] = q.w;
                }
            } else {
#pragma unroll
                for (int v = 0; v < 16; ++v) xv[v] = 0;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
                mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
            }
        }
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

template <weights::ExpertFormat k_fmt, bool k_loop>
__global__ void __launch_bounds__(k_split_warps * 32)
moe_down_split_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                              uint32_t* __restrict__ arrived) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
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

    auto run = [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

        const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
        uint32_t xv[16];
        if (kmask != 0u) {
            const auto* xp = reinterpret_cast<const uint8_t*>(
                act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * k_k + 32 * c);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 q = pdl_load_dep_u4(xp + 16 * v);
                xv[4 * v + 0] = q.x;
                xv[4 * v + 1] = q.y;
                xv[4 * v + 2] = q.z;
                xv[4 * v + 3] = q.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0;
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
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

template <int k_fmt>
void launch_down_fast(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                      const weights::Expert& expert, const float* conv_w, float* conv_state,
                      float* out, float* conv_hist, const Workspace& ws, bool use_split,
                      bool evict_first, bool enable_pdl, Stream stream) {
    auto* w = static_cast<const uint8_t*>(expert.w2);
    auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;
    if (!use_split) {
        if (evict_first) {
            CUDA_CHECK(pdl_launch(moe_down_fused_fast_kernel<k_fmt, l2::Evict::first>,
                                  dim3(k_down_tiles), dim3(k_down_warps * 32), 0, stream,
                                  enable_pdl, act, idx, wts, w, sc, wf, m, conv_w, conv_state, out,
                                  conv_hist));
        } else {
            CUDA_CHECK(pdl_launch(moe_down_fused_fast_kernel<k_fmt, l2::Evict::none>,
                                  dim3(k_down_tiles), dim3(k_down_warps * 32), 0, stream,
                                  enable_pdl, act, idx, wts, w, sc, wf, m, conv_w, conv_state, out,
                                  conv_hist));
        }
        return;
    }
    const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
    const bool loop = gy < m * k_topk;
    auto* down_y = static_cast<uint16_t*>(ws.scratch);
    if (evict_first) {
        auto fn = loop ? moe_down_split_fast_kernel<k_fmt, true, l2::Evict::first>
                       : moe_down_split_fast_kernel<k_fmt, false, l2::Evict::first>;
        CUDA_CHECK(pdl_launch(fn, dim3(k_down_tiles, gy), dim3(k_split_warps * 32), 0, stream,
                              false, act, idx, wts, w, sc, wf, m, conv_w, conv_state, out,
                              conv_hist, down_y, ws.counters));
    } else {
        auto fn = loop ? moe_down_split_fast_kernel<k_fmt, true, l2::Evict::none>
                       : moe_down_split_fast_kernel<k_fmt, false, l2::Evict::none>;
        CUDA_CHECK(pdl_launch(fn, dim3(k_down_tiles, gy), dim3(k_split_warps * 32), 0, stream,
                              false, act, idx, wts, w, sc, wf, m, conv_w, conv_state, out,
                              conv_hist, down_y, ws.counters));
    }
}

template <weights::ExpertFormat k_fmt>
void launch_down_generic(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                         const weights::Expert& expert, const float* conv_w, float* conv_state,
                         float* out, float* conv_hist, const Workspace& ws, bool use_split,
                         bool enable_pdl, Stream stream) {
    auto* w = static_cast<const uint8_t*>(expert.w2);
    if (!use_split) {
        CUDA_CHECK(pdl_launch(moe_down_fused_generic_kernel<k_fmt>, dim3(k_down_tiles),
                              dim3(k_down_warps * 32), 0, stream, enable_pdl, act, idx, wts, w,
                              expert.w2_scale, expert.w2_factor, m, conv_w, conv_state, out,
                              conv_hist));
        return;
    }
    const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
    const bool loop = gy < m * k_topk;
    auto fn = loop ? moe_down_split_generic_kernel<k_fmt, true>
                   : moe_down_split_generic_kernel<k_fmt, false>;
    CUDA_CHECK(pdl_launch(fn, dim3(k_down_tiles, gy), dim3(k_split_warps * 32), 0, stream, false,
                          act, idx, wts, w, expert.w2_scale, expert.w2_factor, m, conv_w,
                          conv_state, out, conv_hist, static_cast<uint16_t*>(ws.scratch),
                          ws.counters));
}

}  // namespace

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const weights::Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::down: m must be in 1..8");
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr &&
                     expert.w2 != nullptr && out_f32 != nullptr,
                 "moe::down: null argument");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::down: conv_w and conv_state must both be null or both non-null");
    if (conv_w == nullptr) {
        SEPPIA_CHECK(conv_hist_f32 == nullptr, "moe::down: conv_hist_f32 requires conv_w");
    }

    const weights::ExpertFormat fmt = expert.w2_format;
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                     "moe::down: nvfp4 requires w2_scale and w2_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: mxfp8 requires w2_scale");
    }
    SEPPIA_CHECK(k_i % expert_block_qk(fmt) == 0,
                 "moe::down: inter dim 1152 is not divisible by expert w2 block size");

    bool use_split = false;
    if (fmt == weights::ExpertFormat::nvfp4) {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k;
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        use_split = paths.moe_down_mxfp8 == gpu::MoeDownPath::split_k;
    } else {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k && ws.scratch != nullptr &&
                    ws.counters != nullptr;
    }

    if (use_split) {
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= decode_scratch_bytes(m),
                     "moe::down: split_k requires workspace scratch");
        SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= decode_counter_bytes(m),
                     "moe::down: split_k requires workspace counters");
    }

    const bool enable_pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl;
    const bool evict_first =
        paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first;

    switch (fmt) {
        case weights::ExpertFormat::nvfp4:
            launch_down_fast<0>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                conv_hist_f32, ws, use_split, evict_first, enable_pdl, stream);
            return;
        case weights::ExpertFormat::mxfp8:
            launch_down_fast<1>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                conv_hist_f32, ws, use_split, evict_first, enable_pdl, stream);
            return;
        case weights::ExpertFormat::bf16:
            launch_down_generic<weights::ExpertFormat::bf16>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::fp8:
            launch_down_generic<weights::ExpertFormat::fp8>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::int8:
            launch_down_generic<weights::ExpertFormat::int8>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::q4_0:
            launch_down_generic<weights::ExpertFormat::q4_0>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::q5_0:
            launch_down_generic<weights::ExpertFormat::q5_0>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::q8_0:
            launch_down_generic<weights::ExpertFormat::q8_0>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::iq4_nl:
            launch_down_generic<weights::ExpertFormat::iq4_nl>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::mxfp4:
            launch_down_generic<weights::ExpertFormat::mxfp4>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, use_split, enable_pdl, stream);
            return;
        case weights::ExpertFormat::q4_k:
        case weights::ExpertFormat::q5_k:
        case weights::ExpertFormat::q6_k:
        case weights::ExpertFormat::iq4_xs:
            SEPPIA_UNREACHABLE();
    }
}

}  // namespace seppia::kernels::moe
