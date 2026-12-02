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

__device__ __forceinline__ float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float unpack_argmax_score(uint64_t packed) {
    const uint32_t k = static_cast<uint32_t>(packed >> 32);
    return __uint_as_float((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}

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
    const int vec_begin = (begin + 3) & ~3;
    const int vec_end = end & ~3;
    auto push_scalar = [&](int i, bool active_i) {
        float v = 0.0f;
        uint32_t k = 0;
        if (active_i) {
            v = x[i];
            k = key16(v);
        }
        const bool gt = active_i && k > thresh;
        const bool tie = active_i && k == thresh;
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
    };
    if (begin < vec_begin) {
        const int i = begin + threadIdx.x;
        push_scalar(i, i < min(vec_begin, end));
    }
    const auto* x4 = reinterpret_cast<const float4*>(x);
    for (int i4_0 = vec_begin >> 2; i4_0 < (vec_end >> 2); i4_0 += k_topk_threads) {
        const int i4 = i4_0 + threadIdx.x;
        const bool live = i4 < (vec_end >> 2);
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t gt_bits = 0;
        uint32_t tie_bits = 0;
        if (live) {
            const float4 v4 = x4[i4];
            vals[0] = v4.x;
            vals[1] = v4.y;
            vals[2] = v4.z;
            vals[3] = v4.w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t k = key16(vals[e]);
                if (k > thresh) gt_bits |= (1u << e);
                else if (k == thresh) tie_bits |= (1u << e);
            }
        }
        int cg = __popc(gt_bits);
        int ct = __popc(tie_bits);
        int rg_w = cg;
        int rt_w = ct;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int ug = __shfl_up_sync(0xFFFFFFFFu, rg_w, off);
            const int ut = __shfl_up_sync(0xFFFFFFFFu, rt_w, off);
            if (lane >= off) {
                rg_w += ug;
                rt_w += ut;
            }
        }
        if (lane == 31) {
            warp_cnt[warp] = static_cast<uint32_t>(rg_w) | (static_cast<uint32_t>(rt_w) << 16);
        }
        __syncthreads();
        int rg = n_above + (rg_w - cg);
        int rt = n_tie + (rt_w - ct);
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
        if (gt_bits != 0u) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if ((gt_bits >> e) & 1u) w.above[s][rg++] = TopkItem{vals[e], (i4 << 2) + e};
            }
        }
        if (tie_bits != 0u) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (((tie_bits >> e) & 1u) && rt < k_candidates) {
                    w.ties[s][rt++] = TopkItem{vals[e], (i4 << 2) + e};
                }
            }
        }
        __syncthreads();
    }
    if (vec_end < end) {
        const int i = max(vec_end, begin) + threadIdx.x;
        push_scalar(i, i < end);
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
    const float* cand_val, int fold_row, const float (&l)[8], const Params* p,
    float* cand_logits) {
    const int at = step * k_candidates + k;
    float w[8];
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
    float l_reg[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 8 * lane), l_reg);
    const uint64_t pk = eval_markov_logit_warp<k_is_int8>(step, k, lane, fold_w, fold_scales,
                                                          fold_b, cand_val, c, l_reg, p,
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

// Acquire/release PTX grid barrier publishes state/latent/picks across CTAs without __threadfence().
__device__ __forceinline__ uint32_t atom_acq_rel_add_u32(uint32_t* ptr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(val)
                 : "memory");
    return old;
}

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
        if (atom_acq_rel_add_u32(&bar[0], 1u) + 1u == expected) {
            bar[0] = 0u;
            st_release_u32(&bar[1], gen);
        } else {
            while (ld_acquire_u32(&bar[1]) != gen) {
                asm volatile("nanosleep.u32 32;");
            }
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
                         float min_confidence) {
    __shared__ uint64_t sh_pick[16];
    __shared__ float scratch[33];
    __shared__ uint32_t sh_gen;

    pdl_trigger();
    pdl_wait();

    float* sum_buf = reinterpret_cast<float*>(bar + 4);
    if (threadIdx.x == 0) sh_gen = ld_acquire_u32(&bar[1]);
    if (blockIdx.x == 0 && threadIdx.x < k_gamma) {
        picks[threadIdx.x] = 0ull;
        sum_buf[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    uint32_t gen = sh_gen;

    const int warp_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_ctas = static_cast<int>(gridDim.x);
    const int rnn_per_cta = (k_rank + n_ctas - 1) / n_ctas;
    const int rnn_row = static_cast<int>(blockIdx.x) * rnn_per_cta + warp_local;
    const bool do_rnn = warp_local < rnn_per_cta && rnn_row < k_rank;
    const float temp = p->temperature;
    const bool is_greedy = temp <= 0.0f;

    uint4 wa_reg[3];
    uint4 wb_reg[3];
    float rb_reg[3];
    if (do_rnn) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int row = g * k_rank + rnn_row;
            const uint16_t* wr = rnn_w + std::size_t(row) * k_rnn_in;
            wa_reg[g] = ld_weight_cg(wr + 8 * lane);
            wb_reg[g] = ld_weight_cg(wr + k_rank + 8 * lane);
            rb_reg[g] = bf16_bits_to_f32(rnn_b[row]);
        }
    }

    for (int step = 0; step < k_gamma; ++step) {
        if (do_rnn) {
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
                const int row = g * k_rank + rnn_row;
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
                const float gate = round_bf16(__fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-raw[0]))));
                const float cell = round_bf16(tanh_approx(raw[1]));
                const float s = bf16_bits_to_f32(state[std::size_t(step) * k_rank + rnn_row]);
                const float gs = round_bf16(__fmul_rn(gate, s));
                const float om = round_bf16(__fsub_rn(1.0f, gate));
                const float oc = round_bf16(__fmul_rn(om, cell));
                state[std::size_t(step + 1) * k_rank + rnn_row] =
                    f32_to_bf16_bits(__fadd_rn(gs, oc));
                latent[rnn_row] = f32_to_bf16_bits(tanh_approx(raw[2]));
            }
        }
        grid_barrier(bar, gridDim.x, gen);

        const bool store_logit = !is_greedy || (step == k_gamma - 1);
        float m_local = -INFINITY;
        float l_local = 0.0f;
        uint64_t best = 0ull;

        auto push_local_softmax = [&](float logit) {
            if (logit > m_local) {
                l_local = m_local == -INFINITY ? 1.0f : (l_local * __expf(m_local - logit) + 1.0f);
                m_local = logit;
            } else {
                l_local += __expf(logit - m_local);
            }
        };

        if constexpr (k_is_int8) {
            const int hw_local = threadIdx.x >> 4;
            const int hlane = threadIdx.x & 15;
            float l_reg[16];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 16 * hlane),
                          reinterpret_cast<float (&)[8]>(l_reg[0]));
            unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 16 * hlane + 8),
                          reinterpret_cast<float (&)[8]>(l_reg[8]));
            for (int k = static_cast<int>(blockIdx.x) + hw_local * n_ctas; k < k_candidates;
                 k += n_ctas * 16) {
                const int at = step * k_candidates + k;
                const int fold_row = __ldg(cand_row + at);
                const uint4 q = __ldg(reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(fold_w) + std::size_t(fold_row) * k_rank +
                    16 * hlane));
                float w[16];
                unpack_i8_sm_x16(q, w);
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 16; ++e) acc = fmaf(w[e], l_reg[e], acc);
                acc = half_warp_reduce_sum(acc) * __ldg(fold_scales + fold_row) * k_int8_sm_unit;
                if (hlane == 0) {
                    const float bias = round_bf16(
                        __fadd_rn(bf16_bits_to_f32(__ldg(fold_b + fold_row)), round_bf16(acc)));
                    const float t = round_bf16(__fadd_rn(__ldg(cand_val + at), bias));
                    const float logit =
                        round_bf16(__fmul_rn(30.0f, tanh_approx(__fdiv_rn(t, 30.0f))));
                    if (store_logit) {
                        cand_logits[at] = logit;
                    } else {
                        push_local_softmax(logit);
                    }
                    float score = logit;
                    if (!is_greedy) {
                        score = __fadd_rn(__fdiv_rn(logit, fmaxf(temp, 1e-6f)),
                                          gumbel(p->seed, p->draws, static_cast<uint32_t>(step),
                                                 static_cast<uint32_t>(k)));
                    }
                    const uint64_t pk = pack_argmax(score, static_cast<uint32_t>(k));
                    if (pk > best) best = pk;
                }
            }
            if (hlane == 0) sh_pick[hw_local] = best;
            __syncthreads();
            if (threadIdx.x == 0) {
                uint64_t cta_best = sh_pick[0];
#pragma unroll
                for (int u = 1; u < 16; ++u) {
                    if (sh_pick[u] > cta_best) cta_best = sh_pick[u];
                }
                if (cta_best != 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&picks[step]),
                              static_cast<unsigned long long>(cta_best));
                }
            }
        } else {
            float l_reg[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 8 * lane), l_reg);
            for (int k = static_cast<int>(blockIdx.x) + warp_local * n_ctas; k < k_candidates;
                 k += n_ctas * 8) {
                const int at = step * k_candidates + k;
                const int fold_row = __ldg(cand_row + at);
                float w[8];
                unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(
                                  static_cast<const uint16_t*>(fold_w) +
                                  std::size_t(fold_row) * k_rank + 8 * lane)),
                              w);
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(w[e], l_reg[e], acc);
                acc = warp_reduce_sum(acc);
                if (lane == 0) {
                    const float bias = round_bf16(
                        __fadd_rn(bf16_bits_to_f32(__ldg(fold_b + fold_row)), round_bf16(acc)));
                    const float t = round_bf16(__fadd_rn(__ldg(cand_val + at), bias));
                    const float logit =
                        round_bf16(__fmul_rn(30.0f, tanh_approx(__fdiv_rn(t, 30.0f))));
                    if (store_logit) {
                        cand_logits[at] = logit;
                    } else {
                        push_local_softmax(logit);
                    }
                    float score = logit;
                    if (!is_greedy) {
                        score = __fadd_rn(__fdiv_rn(logit, fmaxf(temp, 1e-6f)),
                                          gumbel(p->seed, p->draws, static_cast<uint32_t>(step),
                                                 static_cast<uint32_t>(k)));
                    }
                    const uint64_t pk = pack_argmax(score, static_cast<uint32_t>(k));
                    if (pk > best) best = pk;
                }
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
        }
        grid_barrier(bar, gridDim.x, gen);

        if (is_greedy && step < k_gamma - 1) {
            constexpr int k_groups = k_is_int8 ? 16 : 8;
            const int g_local = k_is_int8 ? (threadIdx.x >> 4) : warp_local;
            const int g_lane = k_is_int8 ? (threadIdx.x & 15) : lane;
            if (g_lane == 0) {
                const float m_all = unpack_argmax_score(picks[step]);
                scratch[g_local] =
                    m_local == -INFINITY ? 0.0f : (l_local * __expf(m_local - m_all));
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float cta_sum = 0.0f;
#pragma unroll
                for (int u = 0; u < k_groups; ++u) cta_sum += scratch[u];
                if (cta_sum != 0.0f) atomicAdd(&sum_buf[step], cta_sum);
            }
        }
    }

    if (is_greedy) {
        if (blockIdx.x == 0) {
            const int t = threadIdx.x;
            constexpr int k_per = k_candidates / 256;
            const float m_last = unpack_argmax_score(picks[k_gamma - 1]);
            float sum_e = 0.0f;
#pragma unroll
            for (int m = 0; m < k_per; ++m) {
                const int at = (k_gamma - 1) * k_candidates + m * 256 + t;
                sum_e += __expf(cand_logits[at] - m_last);
            }
            const float s_last = block_reduce_sum(sum_e, scratch);
            if (t < k_gamma) {
                const float s_all = t < k_gamma - 1 ? sum_buf[t] : s_last;
                const float prob = 1.0f / s_all;
                confidences[t] =
                    min_confidence >= 0.0f ? (prob > min_confidence ? 1.0f : 0.0f) : prob;
                qstats[2 * t] = 0.0f;
                qstats[2 * t + 1] = 0.0f;
                const int best_k = static_cast<int>(unpack_argmax_index(picks[t]));
                tokens[t] = cand_idx[t * k_candidates + best_k];
                if (t == 0) {
                    p->draws += 1;
                    p->round_start = p->pos;
                }
            }
        }
        return;
    }

    if (static_cast<int>(blockIdx.x) < k_gamma) {
        const int i = static_cast<int>(blockIdx.x);
        const int t = threadIdx.x;
        constexpr int k_per = k_candidates / 256;
        float lv[k_per];
        float max_l = -INFINITY;
        float* row = draft_logits + std::size_t(i) * logits_stride_elems;
#pragma unroll
        for (int m = 0; m < k_per; ++m) {
            const int at = i * k_candidates + m * 256 + t;
            row[prev_cand[at]] = -INFINITY;
        }
        __syncthreads();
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
        float qmax = -INFINITY;
        float xv[k_per];
#pragma unroll
        for (int m = 0; m < k_per; ++m) {
            xv[m] = __fdiv_rn(lv[m], temp);
            qmax = fmaxf(qmax, xv[m]);
        }
        const float qm = block_reduce_max(qmax, scratch);
        float qsum = 0.0f;
#pragma unroll
        for (int m = 0; m < k_per; ++m) qsum += expf(__fsub_rn(xv[m], qm));
        const float qs = block_reduce_sum(qsum, scratch);
        if (t == 0) {
            const float prob = 1.0f / s_all;
            confidences[i] = min_confidence >= 0.0f ? (prob > min_confidence ? 1.0f : 0.0f) : prob;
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
}

__device__ __forceinline__ uint32_t gpu_mix64_to_bucket(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x = x ^ (x >> 31);
    return static_cast<uint32_t>(x) & (k_gpu_suffix_buckets - 1);
}

__device__ __forceinline__ uint32_t gpu_hash3(int32_t a, int32_t b, int32_t c) {
    const uint64_t ab =
        (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    return gpu_mix64_to_bucket(ab ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x9e3779b97f4a7c15ull));
}

__device__ __forceinline__ uint32_t gpu_hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    const uint64_t ab =
        (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    const uint64_t cd =
        (static_cast<uint64_t>(static_cast<uint32_t>(c)) << 32) | static_cast<uint32_t>(d);
    return gpu_mix64_to_bucket(ab ^ (cd * 0xbf58476d1ce4e5b9ull));
}

__device__ __forceinline__ unsigned long long pack_suffix_entry(uint32_t gen, int32_t pos) {
    return (static_cast<unsigned long long>(gen) << 32) | static_cast<uint32_t>(pos);
}

__device__ __forceinline__ void gpu_slot_insert(GpuSuffixSlot& slot, int32_t pos, uint32_t gen) {
    const unsigned long long packed = pack_suffix_entry(gen, pos);
    const unsigned long long cur0 = slot.entry[0];
    if (cur0 == packed) return;
    if (packed > cur0) {
        slot.entry[1] = cur0;
        slot.entry[0] = packed;
    } else if (packed > slot.entry[1]) {
        slot.entry[1] = packed;
    }
}

__device__ __forceinline__ void gpu_slot_insert_atomic(GpuSuffixSlot& slot, int32_t pos,
                                                       uint32_t gen) {
    const unsigned long long packed = pack_suffix_entry(gen, pos);
    const unsigned long long prev = atomicMax(&slot.entry[0], packed);
    if (prev > packed) {
        atomicMax(&slot.entry[1], packed);
    } else if (prev < packed && static_cast<uint32_t>(prev >> 32) == gen) {
        atomicMax(&slot.entry[1], prev);
    }
}

__device__ __forceinline__ void resolve_suffix_range(const int32_t* meta, int32_t start_pos,
                                                     bool reset_meta, int32_t& end_pos,
                                                     int32_t& origin) {
    end_pos = reset_meta ? start_pos : meta[0];
    origin = reset_meta ? start_pos : meta[1];
    if (end_pos <= origin || start_pos < origin || start_pos > end_pos) {
        origin = start_pos;
        end_pos = start_pos;
    } else if (start_pos < end_pos) {
        end_pos = start_pos;
    }
}

template <bool Atomic>
__device__ __forceinline__ void gpu_index_pos(const GpuSuffixState& st, int32_t pos, int32_t lo,
                                              uint32_t gen) {
    constexpr int32_t k_mask = k_gpu_suffix_cap - 1;
    if (pos - 2 < lo) return;
    const int32_t t0 = st.hist[pos & k_mask];
    const int32_t t1 = st.hist[(pos - 1) & k_mask];
    const int32_t t2 = st.hist[(pos - 2) & k_mask];
    auto insert = [&](GpuSuffixSlot& slot) {
        if constexpr (Atomic) gpu_slot_insert_atomic(slot, pos, gen);
        else gpu_slot_insert(slot, pos, gen);
    };
    insert(st.tab3[gpu_hash3(t2, t1, t0)]);
    if (pos - 3 >= lo) {
        const int32_t t3 = st.hist[(pos - 3) & k_mask];
        insert(st.tab4[gpu_hash4(t3, t2, t1, t0)]);
    }
}

__device__ __forceinline__ void gpu_append_range(const GpuSuffixState& st, const int32_t* src,
                                                 int count, int start_pos, uint32_t gen,
                                                 bool reset_meta) {
    constexpr int32_t k_mask = k_gpu_suffix_cap - 1;
    int32_t end_pos = 0;
    int32_t origin = 0;
    resolve_suffix_range(st.meta, start_pos, reset_meta, end_pos, origin);
    for (int i = 0; i < count; ++i) {
        const int32_t pos = end_pos;
        st.hist[pos & k_mask] = src[i];
        end_pos = pos + 1;
        const int32_t lo = max(origin, end_pos - k_gpu_suffix_cap);
        gpu_index_pos<false>(st, pos, lo, gen);
    }
    st.meta[0] = end_pos;
    st.meta[1] = origin;
}

__global__ void __launch_bounds__(256)
    suffix_update_bulk_kernel(GpuSuffixState st, const int32_t* __restrict__ tokens_dev, int count,
                              int start_pos, uint32_t gen, bool reset_meta) {
    __shared__ int32_t sh_base;
    __shared__ int32_t sh_origin;
    constexpr int32_t k_mask = k_gpu_suffix_cap - 1;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int32_t end_pos = 0;
        int32_t origin = 0;
        resolve_suffix_range(st.meta, start_pos, reset_meta, end_pos, origin);
        sh_base = end_pos;
        sh_origin = origin;
        st.meta[0] = end_pos + count;
        st.meta[1] = origin;
    }
    __syncthreads();
    const int32_t base = sh_base;
    const int32_t lo = max(sh_origin, base + count - k_gpu_suffix_cap);
    for (int i = tid; i < count; i += 256) {
        st.hist[(base + i) & k_mask] = tokens_dev[i];
    }
    __syncthreads();
    for (int i = tid; i < count; i += 256) gpu_index_pos<true>(st, base + i, lo, gen);
}

__device__ __forceinline__ int gpu_probe_chain(const GpuSuffixState& st, uint32_t gen,
                                               int32_t end_pos, int32_t lo, const int32_t* ctx,
                                               int ctx_len, int max_avail, int32_t* out_toks,
                                               int& out_ml) {
    constexpr int32_t k_mask = k_gpu_suffix_cap - 1;
    out_ml = 0;
    if (ctx_len < 3 || end_pos - lo < 4) return 0;
    const int32_t w3 = ctx[ctx_len - 1];
    const int32_t w2 = ctx[ctx_len - 2];
    const int32_t w1 = ctx[ctx_len - 3];
    const int32_t w0 = ctx_len >= 4 ? ctx[ctx_len - 4] : -1;

    int best_ml = 0;
    int32_t best_p = -1;
    auto check_slot = [&](const GpuSuffixSlot& sl) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const unsigned long long e = sl.entry[s];
            if (static_cast<uint32_t>(e >> 32) != gen) continue;
            const int32_t p = static_cast<int32_t>(static_cast<uint32_t>(e));
            if (p < lo + 2 || p >= end_pos - 1) continue;
            if (st.hist[p & k_mask] != w3 || st.hist[(p - 1) & k_mask] != w2 ||
                st.hist[(p - 2) & k_mask] != w1) {
                continue;
            }
            int ml = 3;
            while (ml < ctx_len && p - ml >= lo &&
                   st.hist[(p - ml) & k_mask] == ctx[ctx_len - 1 - ml]) {
                ++ml;
            }
            if (ml > best_ml || (ml == best_ml && p > best_p)) {
                best_ml = ml;
                best_p = p;
            }
        }
    };

    if (w0 >= 0) check_slot(st.tab4[gpu_hash4(w0, w1, w2, w3)]);
    check_slot(st.tab3[gpu_hash3(w1, w2, w3)]);
    if (best_ml < 3 || best_p < 0) return 0;

    const int avail = min(max_avail, end_pos - 1 - best_p);
    for (int j = 0; j < avail; ++j) {
        out_toks[j] = st.hist[(best_p + 1 + j) & k_mask];
    }
    out_ml = best_ml;
    return avail;
}

__device__ __forceinline__ bool apply_match_at(int k, int ml, int avail, bool verified,
                                               const int32_t* s_ptr, int nn_free_end, float hi_th,
                                               bool binary_conf, int32_t* dt, float* dc,
                                               bool& changed) {
    if (avail <= 0) return false;
    int agree = 0;
    while (agree < avail && dt[k + agree] == s_ptr[agree]) ++agree;
    const int eff_ml = ml + agree;
    if (ml >= 3 && eff_ml >= 4 && (ml >= 4 || verified)) {
        for (int j = 0; j < agree; ++j) {
            if (ml + j + 1 >= 4 && dc[k + j] <= hi_th) {
                dc[k + j] = 1.0f;
                changed = true;
            }
        }
    }
    if (agree >= avail) return false;

    const int pos_d = k + agree;
    const float p_div = dc[pos_d];
    const bool nn_high = p_div > hi_th;
    auto overwrite = [&](int end, bool set_conf) {
        for (int i = pos_d; i < end; ++i) {
            dt[i] = s_ptr[i - k];
            if (set_conf) dc[i] = 1.0f;
        }
        if (set_conf) {
            for (int i = end; i < k_gamma; ++i) dc[i] = 0.0f;
        }
        changed = true;
        return true;
    };
    if (eff_ml >= 5 && (ml >= 4 || agree >= 2) &&
        (binary_conf ? !nn_high : (p_div < (ml >= 4 ? 0.88f : 0.80f)))) {
        return overwrite(min(k_gamma, k + avail), true);
    }
    if (eff_ml == 4 && !nn_high) {
        if (ml >= 4 || verified) {
            const int end = min(max(nn_free_end, 3), k + avail);
            if (end > pos_d) return overwrite(end, true);
        } else if (pos_d < nn_free_end) {
            return overwrite(min(nn_free_end, k + avail), false);
        }
    }
    if (eff_ml == 3 && ml == 3 && pos_d < nn_free_end && !binary_conf && p_div < 0.50f) {
        return overwrite(min(nn_free_end, k + avail), false);
    }
    return false;
}

__global__ void __launch_bounds__(32)
    hybrid_merge_kernel(GpuSuffixState st, SmallTokens small, uint32_t gen, SuffixCandidate cand,
                        bool do_merge, const Params* p, int32_t* tokens, float* confidences,
                        float min_confidence) {
    __shared__ int32_t sh_small[k_block_tokens];
    __shared__ int32_t sh_cand[k_gamma];
    __shared__ int32_t dt[k_gamma];
    __shared__ float dc[k_gamma];
    __shared__ int32_t ctx[16];
    __shared__ int32_t probe_toks[k_gamma];

    pdl_trigger();
    pdl_wait();
    if (threadIdx.x != 0) return;

    if (small.count > 0) {
#pragma unroll
        for (int i = 0; i < k_block_tokens; ++i) sh_small[i] = small.tokens[i];
        gpu_append_range(st, sh_small, min(small.count, k_block_tokens), small.start_pos, gen,
                         false);
    }

    if (!do_merge || p->temperature > 0.0f) return;

    for (int i = 0; i < k_gamma; ++i) {
        dt[i] = tokens[i];
        dc[i] = confidences[i];
    }
    const bool binary_conf = min_confidence >= 0.0f;
    const float hi_th = binary_conf ? 0.5f : 0.8f;

    int nn_lead = 0;
    while (nn_lead < k_gamma && dc[nn_lead] > hi_th) ++nn_lead;
    const int nn_free_end = nn_lead <= 1 ? 1 : (nn_lead <= 3 ? 3 : k_gamma);

#pragma unroll
    for (int i = 0; i < k_gamma; ++i) sh_cand[i] = cand.tokens[i];

    constexpr int32_t k_mask = k_gpu_suffix_cap - 1;
    const int32_t end_pos = st.meta[0];
    const int32_t lo = max(st.meta[1], end_pos - k_gpu_suffix_cap);
    const int init_ctx = min(8, end_pos - lo);
    for (int i = 0; i < init_ctx; ++i) {
        ctx[i] = st.hist[(end_pos - init_ctx + i) & k_mask];
    }
    int ctx_len = init_ctx;

    const bool verified = cand.allow_upgrade != 0;
    bool changed = false;
    for (int k = 0; k < k_gamma; ++k) {
        int ml = 0;
        int avail = 0;
        const int32_t* s_ptr = probe_toks;
        if (k == 0 && cand.count > 0) {
            ml = cand.match_len;
            avail = min(cand.count, k_gamma);
            s_ptr = sh_cand;
        } else if (k > 0) {
            avail = gpu_probe_chain(st, gen, end_pos, lo, ctx, ctx_len, k_gamma - k, probe_toks, ml);
        }
        if (apply_match_at(k, ml, avail, verified, s_ptr, nn_free_end, hi_th, binary_conf, dt, dc,
                           changed)) {
            break;
        }
        if (dc[k] <= hi_th) break;
        if (ctx_len < 15) {
            ctx[ctx_len++] = dt[k];
        } else {
            for (int i = 0; i < 14; ++i) ctx[i] = ctx[i + 1];
            ctx[14] = dt[k];
        }
    }

    if (!changed && !binary_conf) {
        if (nn_lead == 2 && dc[0] * dc[1] * (1.0f + dc[2]) < 0.84f) {
            dc[1] = 0.0f;
            changed = true;
        } else if (nn_lead == 4) {
            const float tail = 1.0f + dc[4] * (1.0f + dc[5] * (1.0f + dc[6]));
            if (dc[0] * dc[1] * dc[2] * dc[3] * tail < 0.62f) {
                dc[3] = 0.0f;
                changed = true;
            }
        }
    }

    if (changed) {
        for (int i = 0; i < k_gamma; ++i) {
            tokens[i] = dt[i];
            confidences[i] = dc[i];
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
                   int grid_ctas, Stream stream, bool enable_pdl, float min_confidence) {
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
                   confidences, qstats, p, barrier_ws, min_confidence);
    } else {
        launch_pdl(markov_decode_kernel<false>, grid, block, stream, enable_pdl, rnn_w_bf16,
                   rnn_b_bf16, w1_rows_bf16, w1_anchor_bf16, tok_to_row, part_f32, fold_w,
                   fold_scales, fold_b_bf16, cand_val, cand_idx, cand_row, state_bf16, latent_bf16,
                   cand_logits, picks, prev_cand, draft_logits, logits_stride_elems, tokens,
                   confidences, qstats, p, barrier_ws, min_confidence);
    }
}

void suffix_update_bulk(const GpuSuffixState& st, const int32_t* tokens_dev, int count,
                        int start_pos, uint32_t gen, bool reset_meta, Stream stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(st.hist != nullptr && st.tab4 != nullptr && st.tab3 != nullptr &&
                     st.meta != nullptr && tokens_dev != nullptr,
                 "draft::suffix_update_bulk: null pointer");
    suffix_update_bulk_kernel<<<1, 256, 0, stream>>>(st, tokens_dev, count, start_pos, gen,
                                                    reset_meta);
    CUDA_CHECK(cudaGetLastError());
}

void hybrid_merge(const GpuSuffixState& st, const SmallTokens& small, uint32_t gen,
                  const SuffixCandidate& cand, bool do_merge, const Params* p, int32_t* tokens,
                  float* confidences, float min_confidence, Stream stream, bool enable_pdl) {
    if (small.count <= 0 && !do_merge) return;
    SEPPIA_CHECK(st.hist != nullptr && st.tab4 != nullptr && st.tab3 != nullptr &&
                     st.meta != nullptr && p != nullptr && tokens != nullptr &&
                     confidences != nullptr,
                 "draft::hybrid_merge: null pointer");
    launch_pdl(hybrid_merge_kernel, dim3(1), dim3(32), stream, enable_pdl, st, small, gen, cand,
               do_merge, p, tokens, confidences, min_confidence);
}

}  // namespace seppia::kernels::draft
