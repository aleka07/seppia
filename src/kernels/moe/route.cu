#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

constexpr int k_experts = arch::k_experts;
constexpr int k_topk = arch::k_top_k;
constexpr int k_hidden = arch::k_hidden;

__global__ void topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                            int tokens, int32_t* __restrict__ idx, float* __restrict__ wts,
                            int32_t* __restrict__ counts) {
    const int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= tokens) return;

    float sc[4];
    float key[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane + 32 * i;
        sc[i] = 1.0f / (1.0f + expf(-logits[static_cast<std::size_t>(t) * k_experts + e]));
        key[i] = sc[i] + bias[e];
    }

    int sel_e[k_topk];
    float sel_s[k_topk];
#pragma unroll
    for (int k = 0; k < k_topk; ++k) {
        float best = -INFINITY;
        int be = k_experts;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (key[i] > best) {
                best = key[i];
                be = lane + 32 * i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        sel_e[k] = be;
        float s_be = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (lane + 32 * i == be) {
                s_be = sc[i];
                key[i] = -INFINITY;
            }
        }
        sel_s[k] = __shfl_sync(0xFFFFFFFFu, s_be, be & 31);
    }

    if (lane == 0) {
        float sum = sel_s[0];
#pragma unroll
        for (int k = 1; k < k_topk; ++k) sum += sel_s[k];
        const float den = sum + 1e-20f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            idx[static_cast<std::size_t>(t) * k_topk + k] = sel_e[k];
            wts[static_cast<std::size_t>(t) * k_topk + k] = sel_s[k] / den * 8.0f;
            if (counts != nullptr) atomicAdd(counts + sel_e[k], 1);
        }
    }
}

__global__ void __launch_bounds__(1024)
route_kernel(const int32_t* __restrict__ idx, int tokens, int tr, RouteWork w) {
    __shared__ int sh_counts[k_experts];
    __shared__ int offs[k_experts];
    __shared__ int tile0[k_experts + 1];
    __shared__ int cursor[k_experts];

    const int tid = threadIdx.x;
    if (tid < k_experts) {
        sh_counts[tid] = 0;
        cursor[tid] = 0;
    }
    __syncthreads();

    const int total_pairs = tokens * k_topk;
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        atomicAdd(&sh_counts[idx[p]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int o = 0;
        int tl = 0;
        for (int e = 0; e < k_experts; ++e) {
            const int c = sh_counts[e];
            offs[e] = o;
            tile0[e] = tl;
            o += c;
            tl += (c + tr - 1) / tr;
        }
        tile0[k_experts] = tl;
        *w.tiles_n = tl;
    }
    if (tid < k_experts && w.counts != nullptr) {
        w.counts[tid] = sh_counts[tid];
    }
    __syncthreads();

    if (tid < k_experts) {
        const int c = sh_counts[tid];
        for (int i = 0; i * tr < c; ++i) {
            w.tiles[tile0[tid] + i] = TileDesc{tid, offs[tid] + i * tr, min(tr, c - i * tr), 0};
        }
    }
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        const int e = idx[p];
        const int pos = offs[e] + atomicAdd(&cursor[e], 1);
        w.pair_token[pos] = p / k_topk;
        w.pair_dst[pos] = p;
    }
}

__global__ void __launch_bounds__(k_hidden / 8)
combine_kernel(const uint4* __restrict__ down, const float* __restrict__ wts,
               uint4* __restrict__ out) {
    const int t = blockIdx.x;
    const int c = threadIdx.x;
    float acc[8];
#pragma unroll
    for (int k = 0; k < k_topk; ++k) {
        const uint4 d = down[(static_cast<std::size_t>(t) * k_topk + k) * (k_hidden / 8) + c];
        const float wk = __ldg(wts + static_cast<std::size_t>(t) * k_topk + k);
        const float p[8] = {
            __fmul_rn(bf16_lo_to_f32(d.x), wk), __fmul_rn(bf16_hi_to_f32(d.x), wk),
            __fmul_rn(bf16_lo_to_f32(d.y), wk), __fmul_rn(bf16_hi_to_f32(d.y), wk),
            __fmul_rn(bf16_lo_to_f32(d.z), wk), __fmul_rn(bf16_hi_to_f32(d.z), wk),
            __fmul_rn(bf16_lo_to_f32(d.w), wk), __fmul_rn(bf16_hi_to_f32(d.w), wk),
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = k == 0 ? p[i] : __fadd_rn(acc[i], p[i]);
    }
    out[static_cast<std::size_t>(t) * (k_hidden / 8) + c] = make_uint4(
        pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
        pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
}

}  // namespace

void topk(const float* logits_f32, const float* bias_f32, int tokens, int32_t* idx, float* wts,
          int32_t* counts, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::topk: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(logits_f32 != nullptr && bias_f32 != nullptr && idx != nullptr && wts != nullptr,
                 "moe::topk: null pointer");
    if (counts != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<std::size_t>(k_experts) * sizeof(int32_t),
                                   stream));
    }
    topk_kernel<<<static_cast<unsigned>((tokens + 7) / 8), 256, 0, stream>>>(
        logits_f32, bias_f32, tokens, idx, wts, counts);
    CUDA_CHECK(cudaGetLastError());
}

void route(const int32_t* idx, int tokens, const RouteWork& work, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::route: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(idx != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     work.pair_token != nullptr && work.pair_dst != nullptr,
                 "moe::route: null pointer");
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, "moe::route: tile_rows must be 32 or 128");
    const int need_tiles = (tokens * k_topk + tr - 1) / tr + k_experts;
    SEPPIA_CHECK(work.max_tiles == 0 || work.max_tiles >= need_tiles,
                 "moe::route: work.tiles capacity too small");
    route_kernel<<<1, 1024, 0, stream>>>(idx, tokens, tr, work);
    CUDA_CHECK(cudaGetLastError());
}

void combine(const uint16_t* down_bf16, const float* wts, int tokens, uint16_t* out_bf16,
             Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::combine: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(down_bf16 != nullptr && wts != nullptr && out_bf16 != nullptr,
                 "moe::combine: null pointer");
    combine_kernel<<<static_cast<unsigned>(tokens), k_hidden / 8, 0, stream>>>(
        reinterpret_cast<const uint4*>(down_bf16), wts, reinterpret_cast<uint4*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
