#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/head/head_device.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::head {
namespace {

using namespace detail;

constexpr int k_res_threads = 256;
constexpr int k_res_per = 4;
constexpr int k_res_span = k_res_threads * k_res_per;
static_assert(k_res_span == k_residual_span);

__host__ __device__ __forceinline__ int residual_blocks(int vocab) {
    return (vocab + k_res_span - 1) / k_res_span;
}

__global__ void __launch_bounds__(k_block)
argmax_single_cta_kernel(const float* __restrict__ logits, int vocab, int64_t stride,
                         int32_t* __restrict__ out) {
    __shared__ Reduce red;
    const float* row = logits + static_cast<int64_t>(blockIdx.x) * stride;
    const auto* row4 = reinterpret_cast<const float4*>(row);
    const int v4 = vocab >> 2;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int q = threadIdx.x; q < v4; q += k_block) {
        const float4 f = row4[q];
        const int base = q << 2;
        update_best(f.x, base + 0, bv, bi);
        update_best(f.y, base + 1, bv, bi);
        update_best(f.z, base + 2, bv, bi);
        update_best(f.w, base + 3, bv, bi);
    }
    const int tail_v = (v4 << 2) + threadIdx.x;
    if (tail_v < vocab) update_best(row[tail_v], tail_v, bv, bi);
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) out[blockIdx.x] = best == INT_MAX ? 0 : best;
}

__device__ __forceinline__ void finalize_part_argmax(int r, int b, int parts, float bv, int bi,
                                                     FastReduce& red,
                                                     SelectPartials* __restrict__ part,
                                                     uint32_t* __restrict__ done,
                                                     int32_t* __restrict__ out) {
    fast_argmax(bv, bi, red);
    if (threadIdx.x == 0) {
        part->v[r][b] = bv;
        part->i[r][b] = bi;
    }
    if (!finish_nparts(&done[r], parts, red)) return;
    bv = -CUDART_INF_F;
    bi = INT_MAX;
    if (threadIdx.x < parts) {
        bv = const_cast<volatile float&>(part->v[r][threadIdx.x]);
        bi = const_cast<volatile int32_t&>(part->i[r][threadIdx.x]);
    }
    fast_argmax(bv, bi, red);
    if (threadIdx.x == 0) {
        out[r] = bi == INT_MAX ? 0 : bi;
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
argmax_fast_kernel(const float* __restrict__ logits, int vocab, int64_t stride, int parts,
                   SelectPartials* __restrict__ part, uint32_t* __restrict__ done,
                   int32_t* __restrict__ out) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = logits + static_cast<int64_t>(r) * stride;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for_each_part(row, vocab, parts, b, [&](float x, int idx) { update_best(x, idx, bv, bi); });
    finalize_part_argmax(r, b, parts, bv, bi, red, part, done, out);
}

enum class SelectScore { gumbel_logit, gumbel_prob };

template <SelectScore k_score>
__global__ void __launch_bounds__(k_fast)
select_gumbel_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                     float softcap, float inv_softcap, float inv_t, unsigned long long seed,
                     unsigned long long counter, const uint64_t* __restrict__ seed_dev,
                     const uint64_t* __restrict__ counter_dev, SelectPartials* __restrict__ part,
                     uint32_t* __restrict__ done, int32_t* __restrict__ out,
                     const uint32_t* __restrict__ thr) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const bool has_thr = (thr != nullptr);
    const uint32_t thr_r = has_thr ? thr[r] : 0u;
    const unsigned long long eff_seed =
        seed_dev != nullptr ? static_cast<unsigned long long>(*seed_dev) : seed;
    const unsigned long long eff_counter =
        counter_dev != nullptr ? static_cast<unsigned long long>(*counter_dev) : counter;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;

    for_each_part(row, vocab, parts, b, [&](float x, int v) {
        float s = 0.0f;
        if constexpr (k_score == SelectScore::gumbel_logit) {
            const float z = transform_logit(x, softcap, inv_softcap, inv_t);
            if (has_thr && float_order_key(z) < thr_r) return;
            s = __fadd_rn(z, gumbel(eff_seed, eff_counter, static_cast<uint32_t>(r),
                                    static_cast<uint32_t>(v)));
        } else {
            if (!(x > 0.0f)) return;
            s = __fadd_rn(logf(x), gumbel(eff_seed, eff_counter, static_cast<uint32_t>(r),
                                          static_cast<uint32_t>(v)));
        }
        update_best(s, v, bv, bi);
    });
    finalize_part_argmax(r, b, parts, bv, bi, red, part, done, out);
}

__global__ void uniform_kernel(int n, unsigned long long seed, unsigned long long counter,
                               const uint64_t* __restrict__ seed_dev,
                               const uint64_t* __restrict__ counter_dev,
                               float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned long long eff_seed =
            seed_dev != nullptr ? static_cast<unsigned long long>(*seed_dev) : seed;
        const unsigned long long eff_counter =
            counter_dev != nullptr ? static_cast<unsigned long long>(*counter_dev) : counter;
        out[i] = static_cast<float>(
                     random_bits(eff_seed, eff_counter, 0xFFFFFFFFu, static_cast<uint32_t>(i))) *
                 (1.0f / 16777216.0f);
    }
}

__global__ void greedy_accept_kernel(const int32_t* __restrict__ target,
                                     const int32_t* __restrict__ drafts,
                                     const int32_t* __restrict__ count_dev, int n_cap,
                                     AcceptResult* __restrict__ out) {
    const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
    int acc = 0;
    while (acc < n && drafts[acc] == target[acc]) ++acc;
    out->accepted = acc;
    out->next = target[acc];
}

__device__ __forceinline__ float res_block_sum(float v, float* smem) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < k_res_threads / 32; ++w) s += smem[w];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float q_of(const float* draft_logits, int64_t draft_stride, int r, int x,
                                      float temperature, const float* qstats) {
    const float s = __fdiv_rn(draft_logits[static_cast<std::size_t>(r) * draft_stride + x], temperature);
    return __fdiv_rn(expf(__fsub_rn(s, qstats[2 * r])), qstats[2 * r + 1]);
}

template <bool Dist>
__global__ void __launch_bounds__(k_res_threads)
residual_kernel(const float* __restrict__ p, const float* __restrict__ draft_logits, int vocab,
                int64_t draft_stride, const int32_t* __restrict__ drafts,
                const int32_t* __restrict__ count_dev, int n_cap, float temperature,
                const float* __restrict__ qstats, const float* __restrict__ u,
                float* __restrict__ ws_sum, float* __restrict__ resid,
                AcceptResult* __restrict__ out) {
    __shared__ int sh_acc;
    __shared__ int sh_aux;
    __shared__ float scratch[k_res_threads / 32];
    if (threadIdx.x == 0) {
        const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
        int acc = 0;
        for (; acc < n; ++acc) {
            const int d = drafts[acc];
            const float pd = p[static_cast<std::size_t>(acc) * vocab + d];
            const float lhs = Dist ? __fmul_rn(u[acc], q_of(draft_logits, draft_stride, acc, d,
                                                            temperature, qstats))
                                   : u[acc];
            if (!(lhs < pd)) break;
        }
        sh_acc = acc;
        sh_aux = Dist ? n : (acc < n ? drafts[acc] : -1);
        if (blockIdx.x == 0) out->accepted = acc;
    }
    __syncthreads();

    const int a = sh_acc;
    const float* pa = p + static_cast<std::size_t>(a) * vocab;
    const float* da = (Dist && a < sh_aux)
                          ? (draft_logits + static_cast<std::size_t>(a) * draft_stride)
                          : nullptr;
    const float qm = (Dist && a < sh_aux) ? qstats[2 * a] : 0.0f;
    const float qs = (Dist && a < sh_aux) ? qstats[2 * a + 1] : 1.0f;
    float s = 0.0f;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x >= vocab) break;
        const float px = pa[x];
        float w = px;
        if constexpr (Dist) {
            if (a < sh_aux) {
                w = fmaxf(__fsub_rn(px, __fdiv_rn(expf(__fsub_rn(__fdiv_rn(da[x], temperature), qm)), qs)),
                          0.0f);
            }
        } else if (x == sh_aux) {
            w = 0.0f;
        }
        resid[x] = w;
        s += w;
    }
    s = res_block_sum(s, scratch);
    if (threadIdx.x == 0) ws_sum[blockIdx.x] = s;
}

__global__ void __launch_bounds__(k_res_threads)
residual_fallback_kernel(const float* __restrict__ p, int vocab, const float* __restrict__ ws_sum,
                         float* __restrict__ resid, const AcceptResult* __restrict__ out) {
    __shared__ float scratch[k_res_threads / 32];
    float s = 0.0f;
    const int nblocks = residual_blocks(vocab);
    for (int b = threadIdx.x; b < nblocks; b += k_res_threads) s += ws_sum[b];
    if (res_block_sum(s, scratch) > 0.0f) return;
    const float* pa = p + static_cast<std::size_t>(out->accepted) * vocab;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x < vocab) resid[x] = pa[x];
    }
}

constexpr int k_compact_max_k = 32;
constexpr unsigned long long k_top_p_ambig_tol = 4096ULL;  // ~3.7e-9 of 2^40 mass

// Prepare certified top-k probabilities for one row from top-(k+1) sorted logits.
// Returns false (setting *tie_fallback = 1) if any nonfinite value, kth-key tie, or top-p boundary
// ambiguity exists. Must be called by a full warp (32 lanes).
__device__ bool prepare_compact_row_warp(const int32_t* __restrict__ ids_row,
                                         const float* __restrict__ vals_row, int top_k,
                                         float softcap, float inv_softcap, float inv_t, float top_p,
                                         float* sm_z, float* sm_e, uint32_t* sm_keys,
                                         int32_t* sm_ids_out, float* sm_probs_out,
                                         uint32_t* sm_eff_thr_out, int* sm_bad_out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    bool lane_bad = false;
    if (lane < top_k) {
        const float v = vals_row[lane];
        const float z = transform_logit(v, softcap, inv_softcap, inv_t);
        if (!isfinite(v) || !isfinite(z)) lane_bad = true;
        sm_z[lane] = z;
        sm_keys[lane] = float_order_key(z);
        sm_ids_out[lane] = ids_row[lane];
    }
    if (lane == 0) {
        const float v_extra = vals_row[top_k];
        const float z_extra = transform_logit(v_extra, softcap, inv_softcap, inv_t);
        if (!isfinite(v_extra) || !isfinite(z_extra)) lane_bad = true;
        sm_z[top_k] = z_extra;
        sm_keys[top_k] = float_order_key(z_extra);
    }
    __syncwarp();

    const bool any_bad = (__ballot_sync(0xFFFFFFFFu, lane_bad) != 0u);
    if (any_bad) {
        if (lane == 0) *sm_bad_out = 1;
        __syncwarp();
        return false;
    }

    if (lane == 0) {
        // Strict inequality on transformed FP32 keys guarantees zero omitted kth-key ties.
        if (sm_keys[top_k - 1] <= sm_keys[top_k]) {
            *sm_bad_out = 1;
        } else {
            *sm_bad_out = 0;
        }
    }
    __syncwarp();
    if (*sm_bad_out != 0) return false;

    const float zmax = sm_z[0];
    const float ev = (lane < top_k) ? expf(sm_z[lane] - zmax) : 0.0f;
    if (lane < top_k) sm_e[lane] = ev;
    const float sum = warp_reduce_sum(ev);
    if (!(sum > 0.0f) || !isfinite(sum)) {
        if (lane == 0) *sm_bad_out = 1;
        __syncwarp();
        return false;
    }
    const float inv_sum = 1.0f / sum;

    if (lane == 0) {
        uint32_t eff_thr = sm_keys[top_k - 1];
        bool cut = false;
        if (top_p < 1.0f) {
            const unsigned long long limit =
                static_cast<unsigned long long>(static_cast<double>(top_p) * k_mass_one);
            unsigned long long above = 0ULL;
            int j = 0;
            while (j < top_k) {
                const uint32_t cur_k = sm_keys[j];
                unsigned long long bin_m = 0ULL;
                while (j < top_k && sm_keys[j] == cur_k) {
                    const double p_j = static_cast<double>(sm_e[j] * inv_sum);
                    bin_m += static_cast<unsigned long long>(p_j * k_mass_one);
                    ++j;
                }
                const unsigned long long next_above = above + bin_m;
                const unsigned long long diff =
                    (next_above >= limit) ? (next_above - limit) : (limit - next_above);
                if (diff <= k_top_p_ambig_tol) {
                    *sm_bad_out = 1;
                    break;
                }
                if (next_above > limit) {
                    eff_thr = cur_k;
                    cut = true;
                    break;
                }
                above = next_above;
            }
        }
        *sm_eff_thr_out = eff_thr;
        sm_z[top_k] = cut ? 1.0f : 0.0f;
    }
    __syncwarp();
    if (*sm_bad_out != 0) return false;

    if (sm_probs_out != nullptr) {
        const uint32_t eff_thr = *sm_eff_thr_out;
        const bool cut = (sm_z[top_k] != 0.0f);
        const bool keep = (lane < top_k) && (sm_keys[lane] >= eff_thr);
        const float raw_p = keep ? (ev / sum) : 0.0f;
        const float kept = cut ? warp_reduce_sum(raw_p) : 1.0f;
        if (!(kept > 0.0f) || !isfinite(kept)) {
            if (lane == 0) *sm_bad_out = 1;
            __syncwarp();
            return false;
        }
        if (lane < top_k) {
            sm_probs_out[lane] = keep ? (raw_p / kept) : 0.0f;
        }
    }
    __syncwarp();
    return true;
}

__global__ void __launch_bounds__(32)
sample_from_topk_kernel(const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_vals,
                        int top_k, float softcap, float inv_softcap, float inv_t, float top_p,
                        unsigned long long seed, unsigned long long counter,
                        int32_t* __restrict__ out, int32_t* __restrict__ tie_fallback_dev) {
    __shared__ float sm_z[k_compact_max_k + 1];
    __shared__ float sm_e[k_compact_max_k];
    __shared__ uint32_t sm_keys[k_compact_max_k + 1];
    __shared__ int32_t sm_ids[k_compact_max_k];
    __shared__ uint32_t sm_eff_thr;
    __shared__ int sm_bad;

    const int lane = static_cast<int>(threadIdx.x);
    if (!prepare_compact_row_warp(topk_ids, topk_vals, top_k, softcap, inv_softcap, inv_t, top_p,
                                  sm_z, sm_e, sm_keys, sm_ids, nullptr, &sm_eff_thr, &sm_bad)) {
        if (lane == 0) *tie_fallback_dev = 1;
        return;
    }

    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    if (lane < top_k && sm_keys[lane] >= sm_eff_thr) {
        const int32_t id = sm_ids[lane];
        const float score =
            __fadd_rn(sm_z[lane], gumbel(seed, counter, 0u, static_cast<uint32_t>(id)));
        bv = score;
        bi = id;
    }
    warp_argmax(bv, bi);
    if (lane == 0) {
        out[0] = (bi == INT_MAX) ? 0 : bi;
        *tie_fallback_dev = 0;
    }
}

__global__ void __launch_bounds__(32)
verify_accept_from_topk_kernel(const int32_t* __restrict__ topk_ids,
                               const float* __restrict__ topk_vals, int m, int top_k,
                               int stride_elems, const int32_t* __restrict__ drafts,
                               const int32_t* __restrict__ count_dev, int n_cap, float softcap,
                               float inv_softcap, float inv_t, float top_p, unsigned long long seed,
                               unsigned long long u_counter, unsigned long long g_counter,
                               AcceptResult* __restrict__ out,
                               int32_t* __restrict__ tie_fallback_dev) {
    __shared__ float sm_z[k_compact_max_k + 1];
    __shared__ float sm_e[k_compact_max_k];
    __shared__ uint32_t sm_keys[k_compact_max_k + 1];
    __shared__ int32_t sm_ids[k_fast_max_rows][k_compact_max_k];
    __shared__ float sm_probs[k_fast_max_rows][k_compact_max_k];
    __shared__ uint32_t sm_eff_thr;
    __shared__ int sm_bad;
    __shared__ int sm_acc;
    __shared__ int sm_reject_tok;

    const int lane = static_cast<int>(threadIdx.x);
    for (int r = 0; r < m; ++r) {
        const int32_t* ids_row = topk_ids + static_cast<std::size_t>(r) * stride_elems;
        const float* vals_row = topk_vals + static_cast<std::size_t>(r) * stride_elems;
        if (!prepare_compact_row_warp(ids_row, vals_row, top_k, softcap, inv_softcap, inv_t, top_p,
                                      sm_z, sm_e, sm_keys, sm_ids[r], sm_probs[r], &sm_eff_thr,
                                      &sm_bad)) {
            if (lane == 0) *tie_fallback_dev = 1;
            return;
        }
    }

    if (lane == 0) {
        const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
        int acc = 0;
        for (; acc < n; ++acc) {
            const int32_t d = drafts[acc];
            float pd = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                if (sm_ids[acc][j] == d) {
                    pd = sm_probs[acc][j];
                    break;
                }
            }
            const float u =
                static_cast<float>(random_bits(seed, u_counter, 0xFFFFFFFFu,
                                               static_cast<uint32_t>(acc))) *
                (1.0f / 16777216.0f);
            if (!(u < pd)) break;
        }
        sm_acc = acc;
        sm_reject_tok = (acc < n) ? drafts[acc] : -1;
        out->accepted = acc;
    }
    __syncwarp();

    const int a = sm_acc;
    const int32_t reject_tok = sm_reject_tok;
    const float pa = (lane < top_k) ? sm_probs[a][lane] : 0.0f;
    const int32_t id = (lane < top_k) ? sm_ids[a][lane] : INT_MAX;
    float w = (lane < top_k && id != reject_tok) ? pa : 0.0f;
    const float w_sum = warp_reduce_sum(w);
    if (!(w_sum > 0.0f)) w = pa;

    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    if (lane < top_k && w > 0.0f) {
        bv = __fadd_rn(logf(w), gumbel(seed, g_counter, 0u, static_cast<uint32_t>(id)));
        bi = id;
    }
    warp_argmax(bv, bi);
    if (lane == 0) {
        out->next = (bi == INT_MAX) ? 0 : bi;
        *tie_fallback_dev = 0;
    }
}

}  // namespace

namespace detail {

void launch_select_gumbel_logit(const float* logits, int rows, int vocab, int64_t stride,
                                float softcap, float inv_t, unsigned long long seed,
                                unsigned long long counter, const uint32_t* thr,
                                const WorkspaceView& ws, int32_t* out, Stream stream) {
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    select_gumbel_kernel<SelectScore::gumbel_logit>
        <<<dim3(static_cast<unsigned>(k_fast_parts), static_cast<unsigned>(rows)), k_fast, 0,
           stream>>>(logits, vocab, stride, k_fast_parts, softcap, inv_softcap, inv_t, seed, counter,
                     nullptr, nullptr, ws.select, ws.select_done, out, thr);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail

void argmax(const float* logits, int rows, int vocab, int64_t logits_stride_elems, int32_t* out,
            const Workspace& ws, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::argmax: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(logits != nullptr && out != nullptr, "head::argmax: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0,
                 "head::argmax: logits must be 16-byte aligned");
    SEPPIA_CHECK((logits_stride_elems % 4) == 0,
                 "head::argmax: logits_stride_elems must be a multiple of 4");
    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace(ws, rows);
        const int parts = fast_parts_for(rows);
        argmax_fast_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)),
                             k_fast, 0, stream>>>(
            logits, vocab, logits_stride_elems, parts, wv.select, wv.select_done, out);
    } else {
        argmax_single_cta_kernel<<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
            logits, vocab, logits_stride_elems, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void uniform(int n, SamplerRng& rng, float* out, Stream stream) {
    SEPPIA_CHECK(n >= 0 && (n == 0 || out != nullptr), "head::uniform: invalid arguments");
    if (n == 0) return;
    uniform_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        n, rng.seed, rng.counter++, nullptr, nullptr, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_greedy(const int32_t* target_argmax, int m, const draft::Proposal& proposal,
                          AcceptResult* out, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows,
                 "head::verify_accept_greedy: m must be in 1..8");
    SEPPIA_CHECK(target_argmax != nullptr && out != nullptr,
                 "head::verify_accept_greedy: null pointer");
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept_greedy: proposal.tokens_dev required when m > 1");
    }
    greedy_accept_kernel<<<1, 1, 0, stream>>>(target_argmax, proposal.tokens_dev,
                                              proposal.count_dev, n_cap, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept(const float* target_logits, int m, int vocab, int64_t target_stride_elems,
                   const draft::Proposal& proposal, const SamplingParams& params, SamplerRng& rng,
                   const VerifyScratch& scratch, AcceptResult* out, const Workspace& ws,
                   Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows, "head::verify_accept: m must be in 1..8");
    SEPPIA_CHECK(vocab > 0 && target_stride_elems >= vocab, "head::verify_accept: invalid vocab");
    SEPPIA_CHECK(target_logits != nullptr && out != nullptr, "head::verify_accept: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(target_logits) & 15u) == 0,
                 "head::verify_accept: target_logits must be 16-byte aligned");
    SEPPIA_CHECK((target_stride_elems % 4) == 0,
                 "head::verify_accept: target_stride_elems must be a multiple of 4");

    const WorkspaceView wv = bind_workspace(ws, m);
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept: proposal.tokens_dev required when m > 1");
    }

    if (params.temperature <= 0.0f || scratch.forced_target_dev != nullptr) {
        argmax(target_logits, m, vocab, target_stride_elems, wv.verify->target_argmax, ws, stream);
        const int32_t* tgt = scratch.forced_target_dev != nullptr ? scratch.forced_target_dev
                                                                  : wv.verify->target_argmax;
        greedy_accept_kernel<<<1, 1, 0, stream>>>(tgt, proposal.tokens_dev, proposal.count_dev,
                                                  n_cap, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(scratch.probs_f32 != nullptr && scratch.resid_f32 != nullptr,
                 "head::verify_accept: sampled mode requires scratch.probs_f32 and resid_f32");
    SEPPIA_CHECK(residual_blocks(vocab) <= k_max_residual_blocks,
                 "head::verify_accept: vocab exceeds residual workspace capacity");

    sampling_probs(target_logits, m, vocab, target_stride_elems, params, scratch.probs_f32, ws,
                   stream);
    if (n_cap > 0) uniform(n_cap, rng, wv.verify->uniforms, stream);

    const unsigned blocks = static_cast<unsigned>(residual_blocks(vocab));
    if (proposal.mode == draft::Mode::distribution) {
        if (n_cap > 0) {
            SEPPIA_CHECK(proposal.logits_dev != nullptr,
                         "head::verify_accept: distribution mode requires proposal.logits_dev");
            SEPPIA_CHECK(proposal.logits_stride_elems >= vocab &&
                             (proposal.logits_stride_elems % 4) == 0,
                         "head::verify_accept: invalid proposal.logits_stride_elems");
        }
        const float* qstats = scratch.draft_qstats_f32;
        if (qstats == nullptr && n_cap > 0) {
            launch_qstats(proposal.logits_dev, n_cap, vocab, proposal.logits_stride_elems,
                          params.temperature, wv, wv.verify->qstats, stream);
            qstats = wv.verify->qstats;
        }
        residual_kernel<true><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, proposal.logits_dev, vocab, proposal.logits_stride_elems,
            proposal.tokens_dev, proposal.count_dev, n_cap, params.temperature, qstats,
            wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
    } else {
        residual_kernel<false><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, nullptr, vocab, 0, proposal.tokens_dev, proposal.count_dev, n_cap,
            0.0f, nullptr, wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
    }
    CUDA_CHECK(cudaGetLastError());

    residual_fallback_kernel<<<blocks, k_res_threads, 0, stream>>>(
        scratch.probs_f32, vocab, wv.verify->residual_ws, scratch.resid_f32, out);
    CUDA_CHECK(cudaGetLastError());

    select_gumbel_kernel<SelectScore::gumbel_prob>
        <<<dim3(static_cast<unsigned>(k_fast_parts), 1u), k_fast, 0, stream>>>(
            scratch.resid_f32, vocab, vocab, k_fast_parts, 0.0f, 0.0f, 1.0f, rng.seed,
            rng.counter++, nullptr, nullptr, wv.select, wv.select_done, &out->next, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_dev_rng(const float* target_logits, int m, int vocab,
                           int64_t target_stride_elems, const draft::Proposal& proposal,
                           const SamplingParams& params, const DeviceRng& rng_dev,
                           const VerifyScratch& scratch, AcceptResult* out, const Workspace& ws,
                           Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows, "head::verify_accept_dev_rng: m must be in 1..8");
    SEPPIA_CHECK(vocab > 0 && target_stride_elems >= vocab,
                 "head::verify_accept_dev_rng: invalid vocab");
    SEPPIA_CHECK(target_logits != nullptr && out != nullptr,
                 "head::verify_accept_dev_rng: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(target_logits) & 15u) == 0,
                 "head::verify_accept_dev_rng: target_logits must be 16-byte aligned");
    SEPPIA_CHECK((target_stride_elems % 4) == 0,
                 "head::verify_accept_dev_rng: target_stride_elems must be a multiple of 4");

    const WorkspaceView wv = bind_workspace(ws, m);
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept_dev_rng: proposal.tokens_dev required when m > 1");
    }

    if (params.temperature <= 0.0f || scratch.forced_target_dev != nullptr) {
        argmax(target_logits, m, vocab, target_stride_elems, wv.verify->target_argmax, ws, stream);
        const int32_t* tgt = scratch.forced_target_dev != nullptr ? scratch.forced_target_dev
                                                                  : wv.verify->target_argmax;
        greedy_accept_kernel<<<1, 1, 0, stream>>>(tgt, proposal.tokens_dev, proposal.count_dev,
                                                  n_cap, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(scratch.probs_f32 != nullptr && scratch.resid_f32 != nullptr,
                 "head::verify_accept_dev_rng: sampled mode requires probs_f32 and resid_f32");
    SEPPIA_CHECK(rng_dev.seed_dev != nullptr && rng_dev.u_counter_dev != nullptr &&
                     rng_dev.g_counter_dev != nullptr,
                 "head::verify_accept_dev_rng: null device rng pointers");
    SEPPIA_CHECK(residual_blocks(vocab) <= k_max_residual_blocks,
                 "head::verify_accept_dev_rng: vocab exceeds residual workspace capacity");

    sampling_probs(target_logits, m, vocab, target_stride_elems, params, scratch.probs_f32, ws,
                   stream);
    if (n_cap > 0) {
        uniform_kernel<<<static_cast<unsigned>((n_cap + 255) / 256), 256, 0, stream>>>(
            n_cap, 0ULL, 0ULL, rng_dev.seed_dev, rng_dev.u_counter_dev, wv.verify->uniforms);
        CUDA_CHECK(cudaGetLastError());
    }

    const unsigned blocks = static_cast<unsigned>(residual_blocks(vocab));
    if (proposal.mode == draft::Mode::distribution) {
        if (n_cap > 0) {
            SEPPIA_CHECK(proposal.logits_dev != nullptr,
                         "head::verify_accept_dev_rng: distribution mode requires logits_dev");
            SEPPIA_CHECK(proposal.logits_stride_elems >= vocab &&
                             (proposal.logits_stride_elems % 4) == 0,
                         "head::verify_accept_dev_rng: invalid logits_stride_elems");
        }
        const float* qstats = scratch.draft_qstats_f32;
        if (qstats == nullptr && n_cap > 0) {
            launch_qstats(proposal.logits_dev, n_cap, vocab, proposal.logits_stride_elems,
                          params.temperature, wv, wv.verify->qstats, stream);
            qstats = wv.verify->qstats;
        }
        residual_kernel<true><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, proposal.logits_dev, vocab, proposal.logits_stride_elems,
            proposal.tokens_dev, proposal.count_dev, n_cap, params.temperature, qstats,
            wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
    } else {
        residual_kernel<false><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, nullptr, vocab, 0, proposal.tokens_dev, proposal.count_dev, n_cap,
            0.0f, nullptr, wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
    }
    CUDA_CHECK(cudaGetLastError());

    residual_fallback_kernel<<<blocks, k_res_threads, 0, stream>>>(
        scratch.probs_f32, vocab, wv.verify->residual_ws, scratch.resid_f32, out);
    CUDA_CHECK(cudaGetLastError());

    select_gumbel_kernel<SelectScore::gumbel_prob>
        <<<dim3(static_cast<unsigned>(k_fast_parts), 1u), k_fast, 0, stream>>>(
            scratch.resid_f32, vocab, vocab, k_fast_parts, 0.0f, 0.0f, 1.0f, 0ULL, 0ULL,
            rng_dev.seed_dev, rng_dev.g_counter_dev, wv.select, wv.select_done, &out->next,
            nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void sample_from_topk(const int32_t* topk_ids, const float* topk_vals, int top_k, int stride_elems,
                      const SamplingParams& params, SamplerRng& rng, int32_t* out,
                      int32_t* tie_fallback_dev, Stream stream) {
    SEPPIA_CHECK(topk_ids && topk_vals && out && tie_fallback_dev,
                 "head::sample_from_topk: null pointer");
    SEPPIA_CHECK(top_k >= 1 && top_k <= k_compact_max_k && stride_elems >= top_k + 1,
                 "head::sample_from_topk: invalid top_k or stride");
    SEPPIA_CHECK(params.temperature > 0.0f, "head::sample_from_topk: temperature must be > 0");
    const float inv_t = 1.0f / params.temperature;
    const float softcap = params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    sample_from_topk_kernel<<<1u, 32u, 0, stream>>>(topk_ids, topk_vals, top_k, softcap,
                                                    inv_softcap, inv_t, params.top_p, rng.seed,
                                                    rng.counter++, out, tie_fallback_dev);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_from_topk(const int32_t* topk_ids, const float* topk_vals, int m, int top_k,
                             int stride_elems, const draft::Proposal& proposal,
                             const SamplingParams& params, SamplerRng& rng, AcceptResult* out,
                             int32_t* tie_fallback_dev, Stream stream) {
    SEPPIA_CHECK(topk_ids && topk_vals && out && tie_fallback_dev,
                 "head::verify_accept_from_topk: null pointer");
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows, "head::verify_accept_from_topk: m must be 1..8");
    SEPPIA_CHECK(top_k >= 1 && top_k <= k_compact_max_k && stride_elems >= top_k + 1,
                 "head::verify_accept_from_topk: invalid top_k or stride");
    SEPPIA_CHECK(params.temperature > 0.0f,
                 "head::verify_accept_from_topk: temperature must be > 0");
    SEPPIA_CHECK(proposal.mode == draft::Mode::greedy_only,
                 "head::verify_accept_from_topk: requires greedy_only (point-mass) proposal mode");
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept_from_topk: proposal.tokens_dev required when m > 1");
    }
    const float inv_t = 1.0f / params.temperature;
    const float softcap = params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    const unsigned long long u_counter = (n_cap > 0) ? (rng.counter++) : 0ULL;
    const unsigned long long g_counter = rng.counter++;
    verify_accept_from_topk_kernel<<<1u, 32u, 0, stream>>>(
        topk_ids, topk_vals, m, top_k, stride_elems, proposal.tokens_dev, proposal.count_dev, n_cap,
        softcap, inv_softcap, inv_t, params.top_p, rng.seed, u_counter, g_counter, out,
        tie_fallback_dev);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
