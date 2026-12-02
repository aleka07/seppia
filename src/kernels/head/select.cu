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

__host__ __device__ __forceinline__ int fast_parts_for(int rows) {
    return rows <= 1 ? 128 : (rows <= 2 ? 64 : 32);
}

__device__ __forceinline__ void check_vec4(const float4& q, int base_idx, float& bv, int& bi) {
    if (better(q.x, base_idx + 0, bv, bi)) {
        bv = q.x;
        bi = base_idx + 0;
    }
    if (better(q.y, base_idx + 1, bv, bi)) {
        bv = q.y;
        bi = base_idx + 1;
    }
    if (better(q.z, base_idx + 2, bv, bi)) {
        bv = q.z;
        bi = base_idx + 2;
    }
    if (better(q.w, base_idx + 3, bv, bi)) {
        bv = q.w;
        bi = base_idx + 3;
    }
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
        check_vec4(row4[q], q << 2, bv, bi);
    }
    const int tail_v = (v4 << 2) + threadIdx.x;
    if (tail_v < vocab) {
        const float x = row[tail_v];
        if (better(x, tail_v, bv, bi)) {
            bv = x;
            bi = tail_v;
        }
    }
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) out[blockIdx.x] = best == INT_MAX ? 0 : best;
}

__global__ void __launch_bounds__(k_fast)
argmax_fast_kernel(const float* __restrict__ logits, int vocab, int64_t stride, int parts,
                   SelectPartials* __restrict__ part, uint32_t* __restrict__ done,
                   int32_t* __restrict__ out) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = logits + static_cast<int64_t>(r) * stride;
    const auto* row4 = reinterpret_cast<const float4*>(row);
    const int v4 = vocab >> 2;
    const int chunk4 = (v4 + parts - 1) / parts;
    const int q0 = b * chunk4;
    const int q1 = min(v4, (b + 1) * chunk4);

    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int q = q0 + threadIdx.x; q < q1; q += k_fast) {
        check_vec4(row4[q], q << 2, bv, bi);
    }
    if (b == parts - 1) {
        const int tail_v = (v4 << 2) + threadIdx.x;
        if (tail_v < vocab) {
            const float x = row[tail_v];
            if (better(x, tail_v, bv, bi)) {
                bv = x;
                bi = tail_v;
            }
        }
    }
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

enum class SelectScore { gumbel_logit, gumbel_prob };

template <SelectScore k_score>
__device__ __forceinline__ void eval_gumbel_elem(float x, int v, int r, float softcap,
                                                 float inv_softcap, float inv_t,
                                                 unsigned long long seed,
                                                 unsigned long long counter, bool has_thr,
                                                 uint32_t thr_r, float& bv, int& bi) {
    float s = 0.0f;
    if constexpr (k_score == SelectScore::gumbel_logit) {
        const float z = transform_logit(x, softcap, inv_softcap, inv_t);
        if (has_thr && fkey(z) < thr_r) return;
        s = __fadd_rn(z, gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
    } else {
        if (!(x > 0.0f)) return;
        s = __fadd_rn(logf(x),
                      gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
    }
    if (better(s, v, bv, bi)) {
        bv = s;
        bi = v;
    }
}

template <SelectScore k_score>
__global__ void __launch_bounds__(k_fast)
select_gumbel_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                     float softcap, float inv_softcap, float inv_t, unsigned long long seed,
                     unsigned long long counter, SelectPartials* __restrict__ part,
                     uint32_t* __restrict__ done, int32_t* __restrict__ out,
                     const uint32_t* __restrict__ thr) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const bool has_thr = (thr != nullptr);
    const uint32_t thr_r = has_thr ? thr[r] : 0u;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;

    if ((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0) {
        const auto* row4 = reinterpret_cast<const float4*>(row);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = b * chunk4;
        const int q1 = min(v4, (b + 1) * chunk4);
        for (int q = q0 + threadIdx.x; q < q1; q += k_fast) {
            const float4 f = row4[q];
            const int base = q << 2;
            eval_gumbel_elem<k_score>(f.x, base + 0, r, softcap, inv_softcap, inv_t, seed, counter,
                                      has_thr, thr_r, bv, bi);
            eval_gumbel_elem<k_score>(f.y, base + 1, r, softcap, inv_softcap, inv_t, seed, counter,
                                      has_thr, thr_r, bv, bi);
            eval_gumbel_elem<k_score>(f.z, base + 2, r, softcap, inv_softcap, inv_t, seed, counter,
                                      has_thr, thr_r, bv, bi);
            eval_gumbel_elem<k_score>(f.w, base + 3, r, softcap, inv_softcap, inv_t, seed, counter,
                                      has_thr, thr_r, bv, bi);
        }
        if (b == parts - 1) {
            const int tail_v = (v4 << 2) + threadIdx.x;
            if (tail_v < vocab) {
                eval_gumbel_elem<k_score>(row[tail_v], tail_v, r, softcap, inv_softcap, inv_t, seed,
                                          counter, has_thr, thr_r, bv, bi);
            }
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v1 = min(vocab, (b + 1) * chunk);
        for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) {
            eval_gumbel_elem<k_score>(row[v], v, r, softcap, inv_softcap, inv_t, seed, counter,
                                      has_thr, thr_r, bv, bi);
        }
    }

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

__global__ void __launch_bounds__(k_block)
multinomial_kernel(const float* __restrict__ probs, int vocab, int64_t stride,
                   unsigned long long seed, unsigned long long counter,
                   int32_t* __restrict__ out) {
    __shared__ Reduce red;
    const int r = blockIdx.x;
    const float* row = probs + static_cast<int64_t>(r) * stride;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int v = threadIdx.x; v < vocab; v += k_block) {
        const float p = row[v];
        if (p > 0.0f) {
            const float score =
                __fadd_rn(logf(p),
                          gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
            if (better(score, v, bv, bi)) {
                bv = score;
                bi = v;
            }
        }
    }
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) out[r] = best == INT_MAX ? 0 : best;
}

__global__ void uniform_kernel(int n, unsigned long long seed, unsigned long long counter,
                               float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = static_cast<float>(random_bits(seed, counter, 0xFFFFFFFFu, static_cast<uint32_t>(i))) *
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
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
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

__global__ void __launch_bounds__(k_res_threads)
residual_distribution_kernel(const float* __restrict__ p, const float* __restrict__ draft_logits,
                             int vocab, int64_t draft_stride, const int32_t* __restrict__ drafts,
                             const int32_t* __restrict__ count_dev, int n_cap, float temperature,
                             const float* __restrict__ qstats, const float* __restrict__ u,
                             float* __restrict__ ws_sum, float* __restrict__ resid,
                             AcceptResult* __restrict__ out) {
    __shared__ int sh_acc;
    __shared__ int sh_n;
    __shared__ float scratch[k_res_threads / 32];
    if (threadIdx.x == 0) {
        const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
        int acc = 0;
        for (; acc < n; ++acc) {
            const int d = drafts[acc];
            const float qd = q_of(draft_logits, draft_stride, acc, d, temperature, qstats);
            const float pd = p[static_cast<std::size_t>(acc) * vocab + d];
            if (!(__fmul_rn(u[acc], qd) < pd)) break;
        }
        sh_acc = acc;
        sh_n = n;
        if (blockIdx.x == 0) out->accepted = acc;
    }
    __syncthreads();

    const int a = sh_acc;
    const int n = sh_n;
    const float* pa = p + static_cast<std::size_t>(a) * vocab;
    const float* da = (a < n) ? (draft_logits + static_cast<std::size_t>(a) * draft_stride) : nullptr;
    const float qm = (a < n) ? qstats[2 * a] : 0.0f;
    const float qs = (a < n) ? qstats[2 * a + 1] : 1.0f;
    float s = 0.0f;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x >= vocab) break;
        const float px = pa[x];
        const float w = (a < n) ? fmaxf(__fsub_rn(px, __fdiv_rn(expf(__fsub_rn(__fdiv_rn(da[x], temperature), qm)), qs)),
                                        0.0f)
                                : px;
        resid[x] = w;
        s += w;
    }
    s = res_block_sum(s, scratch);
    if (threadIdx.x == 0) ws_sum[blockIdx.x] = s;
}

__global__ void __launch_bounds__(k_res_threads)
residual_point_mass_kernel(const float* __restrict__ p, int vocab,
                           const int32_t* __restrict__ drafts,
                           const int32_t* __restrict__ count_dev, int n_cap,
                           const float* __restrict__ u, float* __restrict__ ws_sum,
                           float* __restrict__ resid, AcceptResult* __restrict__ out) {
    __shared__ int sh_acc;
    __shared__ int sh_rej_tok;
    __shared__ float scratch[k_res_threads / 32];
    if (threadIdx.x == 0) {
        const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
        int acc = 0;
        for (; acc < n; ++acc) {
            const int d = drafts[acc];
            const float pd = p[static_cast<std::size_t>(acc) * vocab + d];
            if (!(u[acc] < pd)) break;
        }
        sh_acc = acc;
        sh_rej_tok = acc < n ? drafts[acc] : -1;
        if (blockIdx.x == 0) out->accepted = acc;
    }
    __syncthreads();

    const int a = sh_acc;
    const int rej = sh_rej_tok;
    const float* pa = p + static_cast<std::size_t>(a) * vocab;
    float s = 0.0f;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x >= vocab) break;
        const float w = (x == rej) ? 0.0f : pa[x];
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

}  // namespace

namespace detail {

void launch_select_gumbel_logit(const float* logits, int rows, int vocab, int64_t stride,
                                float softcap, float inv_t, unsigned long long seed,
                                unsigned long long counter, const uint32_t* thr,
                                const WorkspaceView& ws, int32_t* out, Stream stream) {
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    const int parts = k_fast_parts;
    select_gumbel_kernel<SelectScore::gumbel_logit>
        <<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)), k_fast, 0, stream>>>(
            logits, vocab, stride, parts, softcap, inv_softcap, inv_t, seed, counter, ws.select,
            ws.select_done, out, thr);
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

void sample_from_probs(const float* probs, int rows, int vocab, int64_t probs_stride_elems,
                       SamplerRng& rng, int32_t* out, const Workspace& ws, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && probs_stride_elems >= vocab,
                 "head::sample_from_probs: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(probs != nullptr && out != nullptr, "head::sample_from_probs: null pointer");
    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace(ws, rows);
        const int parts = k_fast_parts;
        select_gumbel_kernel<SelectScore::gumbel_prob>
            <<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)), k_fast, 0, stream>>>(
                probs, vocab, probs_stride_elems, parts, 0.0f, 0.0f, 1.0f, rng.seed, rng.counter++,
                wv.select, wv.select_done, out, nullptr);
    } else {
        multinomial_kernel<<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
            probs, vocab, probs_stride_elems, rng.seed, rng.counter++, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void uniform(int n, SamplerRng& rng, float* out, Stream stream) {
    SEPPIA_CHECK(n >= 0 && (n == 0 || out != nullptr), "head::uniform: invalid arguments");
    if (n == 0) return;
    uniform_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        n, rng.seed, rng.counter++, out);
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

    const bool greedy = params.temperature <= 0.0f || scratch.forced_target_dev != nullptr;
    if (greedy) {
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
        residual_distribution_kernel<<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, proposal.logits_dev, vocab, proposal.logits_stride_elems,
            proposal.tokens_dev, proposal.count_dev, n_cap, params.temperature, qstats,
            wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
        CUDA_CHECK(cudaGetLastError());
    } else {
        residual_point_mass_kernel<<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, vocab, proposal.tokens_dev, proposal.count_dev, n_cap,
            wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
        CUDA_CHECK(cudaGetLastError());
    }

    residual_fallback_kernel<<<blocks, k_res_threads, 0, stream>>>(
        scratch.probs_f32, vocab, wv.verify->residual_ws, scratch.resid_f32, out);
    CUDA_CHECK(cudaGetLastError());

    sample_from_probs(scratch.resid_f32, 1, vocab, vocab, rng, &out->next, ws, stream);
}

}  // namespace seppia::kernels::head
