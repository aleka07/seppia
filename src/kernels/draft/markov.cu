#include "kernels/draft/draft.h"

#include "core/host/check.h"
#include "kernels/draft/device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::draft {
namespace {

constexpr int k_topk_threads = 256;
constexpr int k_gather_threads = k_candidates;
constexpr int k_pre_cols = k_rnn_in - 2 * k_rank;
constexpr int k_pre_chunks = k_pre_cols / 8;
constexpr int k_pre_per_lane = k_pre_chunks / 32;
constexpr int k_pre_threads = 128;

static_assert(k_candidates == 1024 && k_topk_slices == 32);
static_assert(k_pre_chunks % 32 == 0);

struct TopkItem {
    float val;
    int32_t idx;
};

struct TopkRowWs {
    uint32_t total_hi[256];
    uint32_t total_lo[256];
    int32_t count_gt[k_topk_slices];
    int32_t count_tie[k_topk_slices];
    TopkItem above[k_topk_slices][k_candidates];
    TopkItem ties[k_topk_slices][k_candidates];
};

static_assert(sizeof(TopkRowWs) == k_topk_row_ws_bytes);

__device__ __forceinline__ uint32_t key16(float v) {
    return float_order_key(v) >> 16;
}

__device__ __forceinline__ int resolve_cols(int cols, const int32_t* active_cols_dev) {
    if (active_cols_dev == nullptr) return cols;
    const int n = *active_cols_dev;
    return n >= k_candidates && n < cols ? n : cols;
}

__device__ __forceinline__ void slice_range(int cols, int s, int& begin, int& end) {
    const int per = (cols + k_topk_slices - 1) / k_topk_slices;
    begin = min(cols, s * per);
    end = min(cols, begin + per);
}

__device__ __forceinline__ int count_above(int c, int* warp_tot) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int k_num_warps = k_topk_threads / 32;
    int v = c;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int u = __shfl_down_sync(0xFFFFFFFFu, v, offset);
        if (lane + offset < 32) v += u;
    }
    if (lane == 0) warp_tot[warp] = v;
    __syncthreads();
    int above = v - c;
    for (int w = warp + 1; w < k_num_warps; ++w) above += warp_tot[w];
    __syncthreads();
    return above;
}

__device__ __forceinline__ void select_bin(const uint32_t* hist, int k, int above0, int* sh_bin,
                                           int* sh_above, int* warp_tot) {
    const int c = static_cast<int>(hist[threadIdx.x]);
    const int above = above0 + count_above(c, warp_tot);
    if (above < k && above + c >= k) {
        *sh_bin = threadIdx.x;
        *sh_above = above;
    }
    __syncthreads();
}

__device__ __forceinline__ void select_threshold(const TopkRowWs& w, uint32_t& thresh, int& n_gt,
                                                 int* sh_bin, int* sh_above, int* warp_tot) {
    select_bin(w.total_hi, k_candidates, 0, sh_bin, sh_above, warp_tot);
    const uint32_t b1 = static_cast<uint32_t>(*sh_bin);
    const int above1 = *sh_above;
    __syncthreads();
    select_bin(w.total_lo, k_candidates, above1, sh_bin, sh_above, warp_tot);
    thresh = (b1 << 8) | static_cast<uint32_t>(*sh_bin);
    n_gt = *sh_above;
}

__global__ void __launch_bounds__(k_topk_threads)
    topk_hist_hi_kernel(const float* base, int cols, const int32_t* active_cols_dev,
                        TopkRowWs* ws) {
    __shared__ uint32_t hist[256];
    pdl_trigger();
    hist[threadIdx.x] = 0;
    pdl_wait();
    __syncthreads();
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const float* x = base + std::size_t(row) * cols;
    const int active = resolve_cols(cols, active_cols_dev);
    int begin = 0;
    int end = 0;
    slice_range(active, s, begin, end);
    const int vec_begin = (begin + 3) & ~3;
    const int vec_end = end & ~3;
    for (int i = begin + threadIdx.x; i < min(vec_begin, end); i += k_topk_threads) {
        atomicAdd(&hist[key16(x[i]) >> 8], 1u);
    }
    const auto* x4 = reinterpret_cast<const float4*>(x);
    for (int i4 = (vec_begin >> 2) + threadIdx.x; i4 < (vec_end >> 2); i4 += k_topk_threads) {
        const float4 v = x4[i4];
        atomicAdd(&hist[key16(v.x) >> 8], 1u);
        atomicAdd(&hist[key16(v.y) >> 8], 1u);
        atomicAdd(&hist[key16(v.z) >> 8], 1u);
        atomicAdd(&hist[key16(v.w) >> 8], 1u);
    }
    for (int i = max(vec_end, begin) + threadIdx.x; i < end; i += k_topk_threads) {
        atomicAdd(&hist[key16(x[i]) >> 8], 1u);
    }
    __syncthreads();
    if (hist[threadIdx.x] != 0) atomicAdd(&ws[row].total_hi[threadIdx.x], hist[threadIdx.x]);
}

__global__ void __launch_bounds__(k_topk_threads)
    topk_hist_lo_kernel(const float* base, int cols, const int32_t* active_cols_dev,
                        TopkRowWs* ws) {
    __shared__ uint32_t hist[256];
    __shared__ int sh_bin;
    __shared__ int sh_above;
    __shared__ int warp_tot[k_topk_threads / 32];
    pdl_trigger();
    hist[threadIdx.x] = 0;
    pdl_wait();
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    TopkRowWs& w = ws[row];
    select_bin(w.total_hi, k_candidates, 0, &sh_bin, &sh_above, warp_tot);
    const uint32_t b1 = static_cast<uint32_t>(sh_bin);
    const float* x = base + std::size_t(row) * cols;
    const int active = resolve_cols(cols, active_cols_dev);
    int begin = 0;
    int end = 0;
    slice_range(active, s, begin, end);
    const int vec_begin = (begin + 3) & ~3;
    const int vec_end = end & ~3;
    auto push = [&](float v) {
        const uint32_t k = key16(v);
        if ((k >> 8) == b1) atomicAdd(&hist[k & 255], 1u);
    };
    for (int i = begin + threadIdx.x; i < min(vec_begin, end); i += k_topk_threads) push(x[i]);
    const auto* x4 = reinterpret_cast<const float4*>(x);
    for (int i4 = (vec_begin >> 2) + threadIdx.x; i4 < (vec_end >> 2); i4 += k_topk_threads) {
        const float4 v = x4[i4];
        push(v.x);
        push(v.y);
        push(v.z);
        push(v.w);
    }
    for (int i = max(vec_end, begin) + threadIdx.x; i < end; i += k_topk_threads) push(x[i]);
    __syncthreads();
    if (hist[threadIdx.x] != 0) atomicAdd(&w.total_lo[threadIdx.x], hist[threadIdx.x]);
}

__global__ void __launch_bounds__(k_topk_threads)
    topk_collect_kernel(const float* base, int cols, const int32_t* active_cols_dev,
                        TopkRowWs* ws) {
    __shared__ int sh_bin;
    __shared__ int sh_above;
    __shared__ int warp_tot[k_topk_threads / 32];
    __shared__ uint32_t warp_cnt[k_topk_threads / 32];
    pdl_trigger();
    pdl_wait();
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    TopkRowWs& w = ws[row];
    uint32_t thresh = 0;
    int n_gt = 0;
    select_threshold(w, thresh, n_gt, &sh_bin, &sh_above, warp_tot);
    const float* x = base + std::size_t(row) * cols;
    const int active = resolve_cols(cols, active_cols_dev);
    int begin = 0;
    int end = 0;
    slice_range(active, s, begin, end);
    int n_above = 0;
    int n_tie = 0;
    for (int i0 = begin; i0 < end; i0 += k_topk_threads) {
        const int i = i0 + threadIdx.x;
        float v = 0.0f;
        uint32_t k = 0;
        if (i < end) {
            v = x[i];
            k = key16(v);
        }
        const bool gt = i < end && k > thresh;
        const bool tie = i < end && k == thresh;
        const uint32_t bg = __ballot_sync(0xFFFFFFFFu, gt);
        const uint32_t bt = __ballot_sync(0xFFFFFFFFu, tie);
        if (lane == 0) {
            warp_cnt[warp] = static_cast<uint32_t>(__popc(bg)) |
                             (static_cast<uint32_t>(__popc(bt)) << 16);
        }
        __syncthreads();
        int rg = n_above + __popc(bg & ((1u << lane) - 1u));
        int rt = n_tie + __popc(bt & ((1u << lane) - 1u));
#pragma unroll
        for (int u = 0; u < k_topk_threads / 32; ++u) {
            const uint32_t c = warp_cnt[u];
            if (u < warp) {
                rg += static_cast<int>(c & 0xFFFFu);
                rt += static_cast<int>(c >> 16);
            }
            n_above += static_cast<int>(c & 0xFFFFu);
            n_tie += static_cast<int>(c >> 16);
        }
        if (gt) w.above[s][rg] = TopkItem{v, i};
        if (tie && rt < k_candidates) w.ties[s][rt] = TopkItem{v, i};
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        w.count_gt[s] = n_above;
        w.count_tie[s] = min(n_tie, k_candidates);
    }
}

__global__ void __launch_bounds__(k_gather_threads)
    topk_gather_kernel(TopkRowWs* ws, const int32_t* row_to_token, float* cand_val,
                       int32_t* cand_idx, int32_t* cand_row) {
    __shared__ int pre_gt[k_topk_slices + 1];
    __shared__ int pre_tie[k_topk_slices + 1];
    pdl_trigger();
    pdl_wait();
    const int tid = threadIdx.x;
    TopkRowWs& w = ws[blockIdx.x];
    if (tid < k_topk_slices) {
        int cg = w.count_gt[tid];
        int ct = w.count_tie[tid];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int ug = __shfl_up_sync(0xFFFFFFFFu, cg, offset);
            const int ut = __shfl_up_sync(0xFFFFFFFFu, ct, offset);
            if (tid >= offset) {
                cg += ug;
                ct += ut;
            }
        }
        pre_gt[tid + 1] = cg;
        pre_tie[tid + 1] = ct;
        if (tid == 0) {
            pre_gt[0] = 0;
            pre_tie[0] = 0;
        }
    }
    if (tid < 256) {
        w.total_hi[tid] = 0;
        w.total_lo[tid] = 0;
    }
    __syncthreads();
    const int n_gt = pre_gt[k_topk_slices];
    const bool above = tid < n_gt;
    const int* pre = above ? pre_gt : pre_tie;
    const int j = above ? tid : tid - n_gt;
    int s = 0;
#pragma unroll
    for (int step = k_topk_slices / 2; step > 0; step >>= 1) {
        if (pre[s + step] <= j) s += step;
    }
    const TopkItem item = above ? w.above[s][j - pre[s]] : w.ties[s][j - pre[s]];
    const std::size_t at = std::size_t(blockIdx.x) * k_candidates + tid;
    cand_val[at] = item.val;
    cand_idx[at] = row_to_token != nullptr ? row_to_token[item.idx] : item.idx;
    cand_row[at] = item.idx;
}

__global__ void __launch_bounds__(k_pre_threads)
    markov_pre_kernel(const uint16_t* __restrict__ rnn_w, const uint16_t* h, const uint16_t* f_rnn,
                      float* part) {
    pdl_trigger();
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const uint16_t* wr = rnn_w + std::size_t(row) * k_rnn_in + 2 * k_rank;
    uint4 wv[k_pre_per_lane];
#pragma unroll
    for (int j = 0; j < k_pre_per_lane; ++j) wv[j] = ld_weight_cg(wr + 8 * (lane + 32 * j));
    pdl_wait();
    float acc[k_gamma];
#pragma unroll
    for (int i = 0; i < k_gamma; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < k_pre_per_lane; ++j) {
        const int col = 8 * (lane + 32 * j);
        float w[8];
        unpack_bf16x8(wv[j], w);
        if (col < k_hidden) {
#pragma unroll
            for (int i = 0; i < k_gamma; ++i) {
                float z[8];
                unpack_bf16x8(*reinterpret_cast<const uint4*>(h + std::size_t(i) * k_hidden + col),
                              z);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i] = fmaf(w[e], z[e], acc[i]);
            }
        } else {
            float z[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(f_rnn + (col - k_hidden)), z);
            float s = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) s = fmaf(w[e], z[e], s);
#pragma unroll
            for (int i = 0; i < k_gamma; ++i) acc[i] += s;
        }
    }
#pragma unroll
    for (int i = 0; i < k_gamma; ++i) {
        const float t = warp_reduce_sum(acc[i]);
        if (lane == 0) part[i * k_rnn_out + row] = t;
    }
}

__device__ __forceinline__ const uint16_t* step_prev_row(int step, const uint64_t* picks,
                                                         const int32_t* cand_row,
                                                         const uint16_t* w1_rows,
                                                         const uint16_t* w1_anchor,
                                                         const int32_t* tok_to_row,
                                                         const Params* p) {
    if (step == 0) {
        if (tok_to_row != nullptr) {
            const int32_t r = tok_to_row[p->anchor];
            if (r >= 0) return w1_rows + std::size_t(r) * k_rank;
        }
        return w1_anchor + std::size_t(p->anchor) * k_rank;
    }
    const int prev_pick = static_cast<int>(unpack_argmax_index(picks[step - 1]));
    return w1_rows + std::size_t(cand_row[(step - 1) * k_candidates + prev_pick]) * k_rank;
}

__device__ __forceinline__ void eval_markov_step_warp(int step, int j, int lane,
                                                      const uint16_t* __restrict__ rnn_w,
                                                      const uint16_t* __restrict__ rnn_b,
                                                      const uint16_t* w1, const float* part,
                                                      uint16_t* state, uint16_t* latent) {
    float z0[8];
    float z1[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(state + std::size_t(step) * k_rank + 8 * lane),
                  z0);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(w1 + 8 * lane), z1);
    float raw[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int row = g * k_rank + j;
        const uint16_t* wr = rnn_w + std::size_t(row) * k_rnn_in;
        float w0[8];
        float wv1[8];
        unpack_bf16x8(ld_weight_cg(wr + 8 * lane), w0);
        unpack_bf16x8(ld_weight_cg(wr + k_rank + 8 * lane), wv1);
        float acc = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc = fmaf(w0[e], z0[e], fmaf(wv1[e], z1[e], acc));
        acc = warp_reduce_sum(acc);
        raw[g] = round_bf16(
            __fadd_rn(round_bf16(acc + part[step * k_rnn_out + row]), bf16_bits_to_f32(rnn_b[row])));
    }
    if (lane == 0) {
        const float gate = round_bf16(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-raw[0]))));
        const float cell = round_bf16(tanhf(raw[1]));
        const float s = bf16_bits_to_f32(state[std::size_t(step) * k_rank + j]);
        const float gs = round_bf16(__fmul_rn(gate, s));
        const float om = round_bf16(__fsub_rn(1.0f, gate));
        const float oc = round_bf16(__fmul_rn(om, cell));
        state[std::size_t(step + 1) * k_rank + j] = f32_to_bf16_bits(__fadd_rn(gs, oc));
        latent[j] = f32_to_bf16_bits(tanhf(raw[2]));
    }
}

template <bool k_is_int8>
__device__ __forceinline__ uint64_t eval_markov_logit_warp(
    int step, int k, int lane, const void* __restrict__ fold_w,
    const float* __restrict__ fold_scales, const uint16_t* __restrict__ fold_b,
    const float* cand_val, int fold_row, const uint16_t* latent, const Params* p,
    float* cand_logits) {
    const int at = step * k_candidates + k;
    float w[8];
    float l[8];
    if constexpr (k_is_int8) {
        const uint2 q = *reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(fold_w) + std::size_t(fold_row) * k_rank + 8 * lane);
        const uint32_t lo0 = i8_sm_lo_to_bf16x2(q.x);
        const uint32_t hi0 = i8_sm_hi_to_bf16x2(q.x);
        const uint32_t lo1 = i8_sm_lo_to_bf16x2(q.y);
        const uint32_t hi1 = i8_sm_hi_to_bf16x2(q.y);
        w[0] = bf16_lo_to_f32(lo0);
        w[1] = bf16_hi_to_f32(lo0);
        w[2] = bf16_lo_to_f32(hi0);
        w[3] = bf16_hi_to_f32(hi0);
        w[4] = bf16_lo_to_f32(lo1);
        w[5] = bf16_hi_to_f32(lo1);
        w[6] = bf16_lo_to_f32(hi1);
        w[7] = bf16_hi_to_f32(hi1);
    } else {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(fold_w) +
                                                      std::size_t(fold_row) * k_rank + 8 * lane),
                      w);
    }
    unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 8 * lane), l);
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc = fmaf(w[e], l[e], acc);
    acc = warp_reduce_sum(acc);
    if constexpr (k_is_int8) acc *= fold_scales[fold_row] * k_int8_sm_unit;
    if (lane == 0) {
        const float bias = round_bf16(__fadd_rn(bf16_bits_to_f32(fold_b[fold_row]), round_bf16(acc)));
        const float t = round_bf16(__fadd_rn(cand_val[at], bias));
        const float logit = round_bf16(__fmul_rn(30.0f, tanhf(__fdiv_rn(t, 30.0f))));
        cand_logits[at] = logit;
        const float temp = p->temperature;
        float score = logit;
        if (temp > 0.0f) {
            score = __fadd_rn(__fdiv_rn(logit, fmaxf(temp, 1e-6f)),
                              gumbel(p->seed, p->draws, static_cast<uint32_t>(step),
                                     static_cast<uint32_t>(k)));
        }
        return pack_argmax(score, static_cast<uint32_t>(k));
    }
    return 0ull;
}

__global__ void __launch_bounds__(256)
    markov_step_kernel(int step, const uint16_t* __restrict__ rnn_w,
                       const uint16_t* __restrict__ rnn_b, const uint16_t* w1_rows,
                       const uint16_t* w1_anchor, const float* part, const uint64_t* picks,
                       const int32_t* cand_row, const Params* p, uint16_t* state,
                       uint16_t* latent) {
    pdl_trigger();
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    pdl_wait();
    const uint16_t* w1 = step_prev_row(step, picks, cand_row, w1_rows, w1_anchor, nullptr, p);
    eval_markov_step_warp(step, j, lane, rnn_w, rnn_b, w1, part, state, latent);
}

template <bool k_is_int8>
__global__ void __launch_bounds__(256)
    markov_logits_kernel(int step, const void* __restrict__ fold_w,
                         const float* __restrict__ fold_scales,
                         const uint16_t* __restrict__ fold_b, const float* cand_val,
                         const int32_t* cand_idx, const uint16_t* latent, const Params* p,
                         float* cand_logits, uint64_t* picks) {
    pdl_trigger();
    pdl_wait();
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int c = cand_idx[step * k_candidates + k];
    const uint64_t pk = eval_markov_logit_warp<k_is_int8>(step, k, lane, fold_w, fold_scales,
                                                          fold_b, cand_val, c, latent, p,
                                                          cand_logits);
    if (lane == 0) {
        atomicMax(reinterpret_cast<unsigned long long*>(&picks[step]),
                  static_cast<unsigned long long>(pk));
    }
}

__global__ void __launch_bounds__(k_candidates)
    markov_finish_kernel(const int32_t* cand_idx, const float* cand_logits, const uint64_t* picks,
                         int32_t* prev_cand, float* draft_logits, int logits_stride_elems,
                         int32_t* tokens, float* confidences, float* qstats, Params* p) {
    __shared__ float scratch[33];
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x;
    const int t = threadIdx.x;
    const int at = i * k_candidates + t;
    float* row = draft_logits + std::size_t(i) * logits_stride_elems;
    row[prev_cand[at]] = -INFINITY;
    __syncthreads();
    const int c = cand_idx[at];
    const float l = cand_logits[at];
    row[c] = l;
    prev_cand[at] = c;
    const float m = block_reduce_max(l, scratch);
    const float s = block_reduce_sum(expf(l - m), scratch);
    const float temp = p->temperature;
    float qm = 0.0f;
    float qs = 0.0f;
    if (temp > 0.0f) {
        const float x = __fdiv_rn(l, temp);
        qm = block_reduce_max(x, scratch);
        qs = block_reduce_sum(expf(__fsub_rn(x, qm)), scratch);
    }
    if (t == 0) {
        confidences[i] = 1.0f / s;
        qstats[2 * i] = qm;
        qstats[2 * i + 1] = qs;
        const int best_k = static_cast<int>(unpack_argmax_index(picks[i]));
        tokens[i] = cand_idx[i * k_candidates + best_k];
        if (i == 0) {
            p->draws += 1;
            p->round_start = p->pos;
        }
    }
}

// Acquire/release PTX grid barrier publishes state/latent/picks across CTAs without L2 atomic polling.
__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void grid_barrier(uint32_t* bar, uint32_t expected, uint32_t& gen) {
    __syncthreads();
    ++gen;
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&bar[0], 1u) + 1u == expected) {
            bar[0] = 0u;
            __threadfence();
            st_release_u32(&bar[1], gen);
        } else {
            while (ld_acquire_u32(&bar[1]) != gen) {}
        }
    }
    __syncthreads();
}

template <bool k_is_int8>
__global__ void __launch_bounds__(256, 2)
    markov_decode_kernel(const uint16_t* __restrict__ rnn_w, const uint16_t* __restrict__ rnn_b,
                         const uint16_t* __restrict__ w1_rows,
                         const uint16_t* __restrict__ w1_anchor,
                         const int32_t* __restrict__ tok_to_row, const float* __restrict__ part,
                         const void* __restrict__ fold_w, const float* __restrict__ fold_scales,
                         const uint16_t* __restrict__ fold_b, const float* __restrict__ cand_val,
                         const int32_t* __restrict__ cand_idx,
                         const int32_t* __restrict__ cand_row, uint16_t* state, uint16_t* latent,
                         float* cand_logits, uint64_t* picks, int32_t* prev_cand,
                         float* draft_logits, int logits_stride_elems, int32_t* tokens,
                         float* confidences, float* qstats, Params* p, uint32_t* bar,
                         float t4_over_t2, float t8_over_t2) {
    __shared__ uint64_t sh_pick[8];
    __shared__ float scratch[33];
    __shared__ uint32_t sh_gen;

    pdl_trigger();
    pdl_wait();

    if (threadIdx.x == 0) sh_gen = ld_acquire_u32(&bar[1]);
    if (blockIdx.x == 0 && threadIdx.x < k_gamma) picks[threadIdx.x] = 0ull;
    __syncthreads();
    uint32_t gen = sh_gen;

    const int warp_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_id = static_cast<int>(blockIdx.x) * 8 + warp_local;
    const int total_warps = static_cast<int>(gridDim.x) * 8;

    uint4 wa_reg[3];
    uint4 wb_reg[3];
    float rb_reg[3];
    if (warp_id < k_rank) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int row = g * k_rank + warp_id;
            const uint16_t* wr = rnn_w + std::size_t(row) * k_rnn_in;
            wa_reg[g] = ld_weight_cg(wr + 8 * lane);
            wb_reg[g] = ld_weight_cg(wr + k_rank + 8 * lane);
            rb_reg[g] = bf16_bits_to_f32(rnn_b[row]);
        }
    }

    for (int step = 0; step < k_gamma; ++step) {
        if (warp_id < k_rank) {
            const uint16_t* w1 =
                step_prev_row(step, picks, cand_row, w1_rows, w1_anchor, tok_to_row, p);
            float z0[8];
            float z1[8];
            unpack_bf16x8(
                *reinterpret_cast<const uint4*>(state + std::size_t(step) * k_rank + 8 * lane), z0);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(w1 + 8 * lane), z1);
            float raw[3];
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int row = g * k_rank + warp_id;
                float w0[8];
                float wv1[8];
                unpack_bf16x8(wa_reg[g], w0);
                unpack_bf16x8(wb_reg[g], wv1);
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(w0[e], z0[e], fmaf(wv1[e], z1[e], acc));
                acc = warp_reduce_sum(acc);
                raw[g] = round_bf16(__fadd_rn(round_bf16(acc + part[step * k_rnn_out + row]),
                                              rb_reg[g]));
            }
            if (lane == 0) {
                const float gate = round_bf16(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-raw[0]))));
                const float cell = round_bf16(tanhf(raw[1]));
                const float s = bf16_bits_to_f32(state[std::size_t(step) * k_rank + warp_id]);
                const float gs = round_bf16(__fmul_rn(gate, s));
                const float om = round_bf16(__fsub_rn(1.0f, gate));
                const float oc = round_bf16(__fmul_rn(om, cell));
                state[std::size_t(step + 1) * k_rank + warp_id] =
                    f32_to_bf16_bits(__fadd_rn(gs, oc));
                latent[warp_id] = f32_to_bf16_bits(tanhf(raw[2]));
            }
        }
        grid_barrier(bar, gridDim.x, gen);

        uint64_t best = 0ull;
        for (int k = warp_id; k < k_candidates; k += total_warps) {
            const int fold_row = cand_row[step * k_candidates + k];
            const uint64_t pk = eval_markov_logit_warp<k_is_int8>(
                step, k, lane, fold_w, fold_scales, fold_b, cand_val, fold_row, latent, p,
                cand_logits);
            if (lane == 0 && pk > best) best = pk;
        }
        if (lane == 0) sh_pick[warp_local] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            uint64_t cta_best = sh_pick[0];
#pragma unroll
            for (int u = 1; u < 8; ++u) {
                if (sh_pick[u] > cta_best) cta_best = sh_pick[u];
            }
            if (cta_best != 0ull) {
                atomicMax(reinterpret_cast<unsigned long long*>(&picks[step]),
                          static_cast<unsigned long long>(cta_best));
            }
        }
        grid_barrier(bar, gridDim.x, gen);
    }

    if (static_cast<int>(blockIdx.x) < k_gamma) {
        const int i = static_cast<int>(blockIdx.x);
        const int t = threadIdx.x;
        float* row = draft_logits + std::size_t(i) * logits_stride_elems;
        constexpr int k_per = k_candidates / 256;
#pragma unroll
        for (int m = 0; m < k_per; ++m) {
            const int at = i * k_candidates + m * 256 + t;
            row[prev_cand[at]] = -INFINITY;
        }
        __syncthreads();
        float lv[k_per];
        float max_l = -INFINITY;
#pragma unroll
        for (int m = 0; m < k_per; ++m) {
            const int at = i * k_candidates + m * 256 + t;
            const int c = cand_idx[at];
            const float l = cand_logits[at];
            row[c] = l;
            prev_cand[at] = c;
            lv[m] = l;
            max_l = fmaxf(max_l, l);
        }
        const float m_all = block_reduce_max(max_l, scratch);
        float sum_e = 0.0f;
#pragma unroll
        for (int m = 0; m < k_per; ++m) sum_e += expf(lv[m] - m_all);
        const float s_all = block_reduce_sum(sum_e, scratch);

        const float temp = p->temperature;
        float qm = 0.0f;
        float qs = 0.0f;
        if (temp > 0.0f) {
            float qmax = -INFINITY;
            float xv[k_per];
#pragma unroll
            for (int m = 0; m < k_per; ++m) {
                xv[m] = __fdiv_rn(lv[m], temp);
                qmax = fmaxf(qmax, xv[m]);
            }
            qm = block_reduce_max(qmax, scratch);
            float qsum = 0.0f;
#pragma unroll
            for (int m = 0; m < k_per; ++m) qsum += expf(__fsub_rn(xv[m], qm));
            qs = block_reduce_sum(qsum, scratch);
        }
        if (t == 0) {
            const float prob = 1.0f / s_all;
            if (t4_over_t2 > 0.0f && t8_over_t2 > 0.0f) {
                reinterpret_cast<float*>(bar + 2)[i] = prob;
            } else {
                confidences[i] = prob;
            }
            qstats[2 * i] = qm;
            qstats[2 * i + 1] = qs;
            const int best_k = static_cast<int>(unpack_argmax_index(picks[i]));
            tokens[i] = cand_idx[i * k_candidates + best_k];
            if (i == 0 && !(t4_over_t2 > 0.0f && t8_over_t2 > 0.0f)) {
                p->draws += 1;
                p->round_start = p->pos;
            }
        }
    }

    if (t4_over_t2 > 0.0f && t8_over_t2 > 0.0f) {
        grid_barrier(bar, gridDim.x, gen);
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            const float* probs = reinterpret_cast<const float*>(bar + 2);
            float prod = 1.0f;
            float e2 = 1.0f;
            float e4 = 1.0f;
            float e8 = 1.0f;
#pragma unroll
            for (int i = 0; i < k_gamma; ++i) {
                prod *= probs[i];
                if (i < 1) e2 += prod;
                if (i < 3) e4 += prod;
                e8 += prod;
            }
            const float tps2 = e2;
            const float tps4 = e4 / t4_over_t2;
            const float tps8 = e8 / t8_over_t2;
            int lead = 0;
            if (tps8 >= tps4 && tps8 >= tps2) {
                lead = k_gamma;
            } else if (tps4 >= tps2) {
                lead = 2;
            }
#pragma unroll
            for (int i = 0; i < k_gamma; ++i) confidences[i] = i < lead ? 1.0f : 0.0f;
            p->draws += 1;
            p->round_start = p->pos;
        }
    }
}

}  // namespace

void topk_candidates(const float* base_f32, int rows, int cols, const int32_t* row_to_token,
                     float* cand_val, int32_t* cand_idx, int32_t* cand_row, void* topk_state,
                     Stream stream, bool enable_pdl, const int32_t* active_cols_dev) {
    SEPPIA_CHECK(cols >= k_candidates, "draft::topk_candidates: cols must be >= 1024");
    if (rows <= 0) return;
    SEPPIA_CHECK(base_f32 != nullptr && cand_val != nullptr && cand_idx != nullptr &&
                     cand_row != nullptr && topk_state != nullptr,
                 "draft::topk_candidates: null pointer");
    auto* ws = static_cast<TopkRowWs*>(topk_state);
    const dim3 grid(k_topk_slices, rows);
    launch_pdl(topk_hist_hi_kernel, grid, dim3(k_topk_threads), stream, enable_pdl, base_f32, cols,
               active_cols_dev, ws);
    launch_pdl(topk_hist_lo_kernel, grid, dim3(k_topk_threads), stream, enable_pdl, base_f32, cols,
               active_cols_dev, ws);
    launch_pdl(topk_collect_kernel, grid, dim3(k_topk_threads), stream, enable_pdl, base_f32, cols,
               active_cols_dev, ws);
    launch_pdl(topk_gather_kernel, dim3(rows), dim3(k_gather_threads), stream, enable_pdl, ws,
               row_to_token, cand_val, cand_idx, cand_row);
}

void markov_pre(const uint16_t* rnn_w_bf16, const uint16_t* h_bf16, const uint16_t* f_rnn_bf16,
                float* part_f32, Stream stream, bool enable_pdl) {
    require_aligned16(rnn_w_bf16, "draft::markov_pre: rnn_w_bf16 must be 16B-aligned");
    require_aligned16(h_bf16, "draft::markov_pre: h_bf16 must be 16B-aligned");
    require_aligned16(f_rnn_bf16, "draft::markov_pre: f_rnn_bf16 must be 16B-aligned");
    SEPPIA_CHECK(part_f32 != nullptr, "draft::markov_pre: null part_f32");
    launch_pdl(markov_pre_kernel, dim3(k_rnn_out * 32 / k_pre_threads), dim3(k_pre_threads), stream,
               enable_pdl, rnn_w_bf16, h_bf16, f_rnn_bf16, part_f32);
}

void markov_step(int step, const uint16_t* rnn_w_bf16, const uint16_t* rnn_b_bf16,
                 const uint16_t* w1_rows_bf16, const uint16_t* w1_anchor_bf16,
                 const float* part_f32, const uint64_t* picks, const int32_t* cand_row,
                 const Params* p, uint16_t* state_bf16, uint16_t* latent_bf16, Stream stream,
                 bool enable_pdl) {
    SEPPIA_CHECK(step >= 0 && step < k_gamma, "draft::markov_step: step out of range");
    require_aligned16(rnn_w_bf16, "draft::markov_step: rnn_w_bf16 must be 16B-aligned");
    require_aligned16(w1_rows_bf16, "draft::markov_step: w1_rows_bf16 must be 16B-aligned");
    require_aligned16(w1_anchor_bf16, "draft::markov_step: w1_anchor_bf16 must be 16B-aligned");
    require_aligned16(state_bf16, "draft::markov_step: state_bf16 must be 16B-aligned");
    SEPPIA_CHECK(rnn_b_bf16 != nullptr && part_f32 != nullptr && picks != nullptr &&
                     cand_row != nullptr && p != nullptr && latent_bf16 != nullptr,
                 "draft::markov_step: null pointer");
    launch_pdl(markov_step_kernel, dim3(k_rank * 32 / 256), dim3(256), stream, enable_pdl, step,
               rnn_w_bf16, rnn_b_bf16, w1_rows_bf16, w1_anchor_bf16, part_f32, picks, cand_row, p,
               state_bf16, latent_bf16);
}

void markov_logits(int step, const void* fold_w, const float* fold_scales,
                   const uint16_t* fold_b_bf16, const float* cand_val, const int32_t* cand_idx,
                   const uint16_t* latent_bf16, const Params* p, float* cand_logits,
                   uint64_t* picks, Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(step >= 0 && step < k_gamma, "draft::markov_logits: step out of range");
    require_aligned16(fold_w, "draft::markov_logits: fold_w must be 16B-aligned");
    require_aligned16(latent_bf16, "draft::markov_logits: latent_bf16 must be 16B-aligned");
    SEPPIA_CHECK(fold_b_bf16 != nullptr && cand_val != nullptr && cand_idx != nullptr &&
                     p != nullptr && cand_logits != nullptr && picks != nullptr,
                 "draft::markov_logits: null pointer");
    const dim3 grid(k_candidates * 32 / 256);
    const dim3 block(256);
    if (fold_scales != nullptr) {
        launch_pdl(markov_logits_kernel<true>, grid, block, stream, enable_pdl, step, fold_w,
                   fold_scales, fold_b_bf16, cand_val, cand_idx, latent_bf16, p, cand_logits,
                   picks);
    } else {
        launch_pdl(markov_logits_kernel<false>, grid, block, stream, enable_pdl, step, fold_w,
                   fold_scales, fold_b_bf16, cand_val, cand_idx, latent_bf16, p, cand_logits,
                   picks);
    }
}

void markov_finish(const int32_t* cand_idx, const float* cand_logits, const uint64_t* picks,
                   int32_t* prev_cand, float* draft_logits, int logits_stride_elems,
                   int32_t* tokens, float* confidences, float* qstats, Params* p, Stream stream,
                   bool enable_pdl) {
    SEPPIA_CHECK(logits_stride_elems >= k_candidates && (logits_stride_elems % 4) == 0,
                 "draft::markov_finish: logits_stride_elems must be >= 1024 and 16B-aligned (% 4 == 0)");
    require_aligned16(draft_logits, "draft::markov_finish: draft_logits must be 16B-aligned");
    SEPPIA_CHECK(cand_idx != nullptr && cand_logits != nullptr && picks != nullptr &&
                     prev_cand != nullptr && tokens != nullptr && confidences != nullptr &&
                     qstats != nullptr && p != nullptr,
                 "draft::markov_finish: null pointer");
    launch_pdl(markov_finish_kernel, dim3(k_gamma), dim3(k_candidates), stream, enable_pdl,
               cand_idx, cand_logits, picks, prev_cand, draft_logits, logits_stride_elems, tokens,
               confidences, qstats, p);
}

void markov_decode(const uint16_t* rnn_w_bf16, const uint16_t* rnn_b_bf16,
                   const uint16_t* w1_rows_bf16, const uint16_t* w1_anchor_bf16,
                   const int32_t* tok_to_row, const float* part_f32, const void* fold_w,
                   const float* fold_scales, const uint16_t* fold_b_bf16, const float* cand_val,
                   const int32_t* cand_idx, const int32_t* cand_row, uint16_t* state_bf16,
                   uint16_t* latent_bf16, float* cand_logits, uint64_t* picks, int32_t* prev_cand,
                   float* draft_logits, int logits_stride_elems, int32_t* tokens,
                   float* confidences, float* qstats, Params* p, uint32_t* barrier_ws,
                   int grid_ctas, float t4_over_t2, float t8_over_t2, Stream stream,
                   bool enable_pdl) {
    SEPPIA_CHECK(grid_ctas >= 32 && grid_ctas <= 128 && (grid_ctas % 32) == 0,
                 "draft::markov_decode: grid_ctas must be a multiple of 32 in [32, 128]");
    SEPPIA_CHECK(logits_stride_elems >= k_candidates && (logits_stride_elems % 4) == 0,
                 "draft::markov_decode: logits_stride_elems must be >= 1024 and 16B-aligned");
    require_aligned16(rnn_w_bf16, "draft::markov_decode: rnn_w_bf16 must be 16B-aligned");
    require_aligned16(w1_rows_bf16, "draft::markov_decode: w1_rows_bf16 must be 16B-aligned");
    require_aligned16(w1_anchor_bf16, "draft::markov_decode: w1_anchor_bf16 must be 16B-aligned");
    require_aligned16(state_bf16, "draft::markov_decode: state_bf16 must be 16B-aligned");
    require_aligned16(fold_w, "draft::markov_decode: fold_w must be 16B-aligned");
    require_aligned16(latent_bf16, "draft::markov_decode: latent_bf16 must be 16B-aligned");
    require_aligned16(draft_logits, "draft::markov_decode: draft_logits must be 16B-aligned");
    SEPPIA_CHECK(rnn_b_bf16 != nullptr && part_f32 != nullptr && fold_b_bf16 != nullptr &&
                     cand_val != nullptr && cand_idx != nullptr && cand_row != nullptr &&
                     cand_logits != nullptr && picks != nullptr && prev_cand != nullptr &&
                     tokens != nullptr && confidences != nullptr && qstats != nullptr &&
                     p != nullptr && barrier_ws != nullptr,
                 "draft::markov_decode: null pointer");
    const dim3 grid(static_cast<unsigned>(grid_ctas));
    const dim3 block(256);
    if (fold_scales != nullptr) {
        launch_pdl(markov_decode_kernel<true>, grid, block, stream, enable_pdl, rnn_w_bf16,
                   rnn_b_bf16, w1_rows_bf16, w1_anchor_bf16, tok_to_row, part_f32, fold_w,
                   fold_scales, fold_b_bf16, cand_val, cand_idx, cand_row, state_bf16, latent_bf16,
                   cand_logits, picks, prev_cand, draft_logits, logits_stride_elems, tokens,
                   confidences, qstats, p, barrier_ws, t4_over_t2, t8_over_t2);
    } else {
        launch_pdl(markov_decode_kernel<false>, grid, block, stream, enable_pdl, rnn_w_bf16,
                   rnn_b_bf16, w1_rows_bf16, w1_anchor_bf16, tok_to_row, part_f32, fold_w,
                   fold_scales, fold_b_bf16, cand_val, cand_idx, cand_row, state_bf16, latent_bf16,
                   cand_logits, picks, prev_cand, draft_logits, logits_stride_elems, tokens,
                   confidences, qstats, p, barrier_ws, t4_over_t2, t8_over_t2);
    }
}

}  // namespace seppia::kernels::draft
