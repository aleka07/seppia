#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/head/head_device.cuh"

#include <cstdint>

namespace seppia::kernels::head {
namespace {

using namespace detail;

struct SingleSelect {
    uint32_t hist[256];
    unsigned long long mass[256];
    uint32_t prefix;
    int nocut;
};

__device__ __forceinline__ unsigned long long fixed_mass(float p) {
    return static_cast<unsigned long long>(static_cast<double>(p) * k_mass_one);
}

__device__ __forceinline__ uint32_t pass_mask(int shift) {
    return shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
}

__device__ uint32_t kth_key_single(const float* row, int vocab, float softcap, float inv_softcap,
                                   float inv_t, int k, SingleSelect& s) {
    uint32_t prefix = 0;
    uint32_t mask = 0;
    int remaining = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += k_block) s.hist[b] = 0;
        __syncthreads();
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const uint32_t key = fkey(transform_logit(row[v], softcap, inv_softcap, inv_t));
            if ((key & mask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            for (; b > 0; --b) {
                if (static_cast<int>(s.hist[b]) >= remaining) break;
                remaining -= static_cast<int>(s.hist[b]);
            }
            s.prefix = prefix | (static_cast<uint32_t>(b) << shift);
        }
        __syncthreads();
        prefix = s.prefix;
        mask |= 0xFFu << shift;
    }
    return prefix;
}

__device__ uint32_t top_p_key_single(const float* row, int vocab, float softcap, float inv_softcap,
                                     float inv_t, uint32_t kth, float zmax, float inv_sum,
                                     unsigned long long limit, SingleSelect& s) {
    uint32_t prefix = 0;
    uint32_t mask = 0;
    unsigned long long above = 0;
    if (threadIdx.x == 0) s.nocut = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += k_block) s.mass[b] = 0;
        __syncthreads();
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
            const uint32_t key = fkey(z);
            if (key >= kth && (key & mask) == prefix) {
                const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
                if (q != 0ULL) atomicAdd(&s.mass[(key >> shift) & 255u], q);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            bool hit = false;
            for (; b >= 0; --b) {
                if (above + s.mass[b] > limit) {
                    hit = true;
                    break;
                }
                above += s.mass[b];
            }
            if (!hit) {
                s.nocut = 1;
                b = 0;
            }
            s.prefix = prefix | (static_cast<uint32_t>(b) << shift);
        }
        __syncthreads();
        if (s.nocut != 0) return kth;
        prefix = s.prefix;
        mask |= 0xFFu << shift;
    }
    return prefix;
}

template <int k_mode>
__global__ void __launch_bounds__(k_block)
dist_single_cta_kernel(const float* __restrict__ logits, int vocab, int64_t stride, float softcap,
                       float inv_softcap, float inv_t, int top_k, float top_p,
                       unsigned long long seed, unsigned long long counter,
                       int32_t* __restrict__ out, float* __restrict__ probs) {
    __shared__ Reduce red;
    __shared__ SingleSelect sel;
    const int r = blockIdx.x;
    const float* row = logits + static_cast<int64_t>(r) * stride;

    const uint32_t kth =
        (top_k > 0 && top_k < vocab) ? kth_key_single(row, vocab, softcap, inv_softcap, inv_t, top_k, sel) : 0u;

    float mx = -CUDART_INF_F;
    for (int v = threadIdx.x; v < vocab; v += k_block) {
        mx = fmaxf(mx, transform_logit(row[v], softcap, inv_softcap, inv_t));
    }
    const float zmax = block_max(mx, red);

    float s = 0.0f;
    for (int v = threadIdx.x; v < vocab; v += k_block) {
        const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
        if (fkey(z) >= kth) s += expf(z - zmax);
    }
    const float sum = block_sum(s, red);
    const float inv_sum = 1.0f / sum;

    uint32_t thr = kth;
    bool cut = false;
    if (top_p < 1.0f) {
        const unsigned long long limit =
            static_cast<unsigned long long>(static_cast<double>(top_p) * k_mass_one);
        thr = top_p_key_single(row, vocab, softcap, inv_softcap, inv_t, kth, zmax, inv_sum, limit, sel);
        cut = sel.nocut == 0;
    }

    if constexpr (k_mode == 0) {
        float bv = -CUDART_INF_F;
        int bi = INT_MAX;
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
            if (fkey(z) >= thr) {
                const float score =
                    __fadd_rn(z, gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
                if (better(score, v, bv, bi)) {
                    bv = score;
                    bi = v;
                }
            }
        }
        const int best = block_argmax(bv, bi, red);
        if (threadIdx.x == 0) out[r] = best == INT_MAX ? 0 : best;
    } else {
        float* pr = probs + static_cast<int64_t>(r) * vocab;
        if (cut) {
            float k = 0.0f;
            for (int v = threadIdx.x; v < vocab; v += k_block) {
                const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
                if (fkey(z) >= thr) k += expf(z - zmax) / sum;
            }
            const float kept = block_sum(k, red);
            for (int v = threadIdx.x; v < vocab; v += k_block) {
                const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
                pr[v] = fkey(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.0f;
            }
        } else {
            for (int v = threadIdx.x; v < vocab; v += k_block) {
                const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
                pr[v] = fkey(z) >= kth ? expf(z - zmax) / sum : 0.0f;
            }
        }
    }
}

__global__ void __launch_bounds__(k_fast)
softmax_stats_kernel(const float* __restrict__ in, int vocab, int64_t stride, float softcap,
                     float inv_softcap, float inv_t, bool use_div_temp, float temperature,
                     SoftmaxPartials* __restrict__ part, uint32_t* __restrict__ done,
                     float* __restrict__ qstats_out) {
    __shared__ FastReduce red;
    __shared__ float bmax;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const int chunk = (vocab + k_fast_parts - 1) / k_fast_parts;
    const int v0 = b * chunk;
    const int v1 = min(vocab, (b + 1) * chunk);

    auto load_z = [&](int v) -> float {
        if (use_div_temp) return __fdiv_rn(row[v], temperature);
        return transform_logit(row[v], softcap, inv_softcap, inv_t);
    };

    float m = -CUDART_INF_F;
    for (int v = v0 + threadIdx.x; v < v1; v += k_fast) m = fmaxf(m, load_z(v));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float x = red.f[0];
        for (int w = 1; w < k_fast_warps; ++w) x = fmaxf(x, red.f[w]);
        bmax = x;
    }
    __syncthreads();
    m = bmax;
    float s = 0.0f;
    if (m > -CUDART_INF_F) {
        for (int v = v0 + threadIdx.x; v < v1; v += k_fast) s += expf(load_z(v) - m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float x = 0.0f;
        for (int w = 0; w < k_fast_warps; ++w) x += red.f[w];
        part->m[r][b] = m;
        part->s[r][b] = x;
    }
    if (!finish_part(&done[r], red)) return;
    const float mk = const_cast<volatile float&>(part->m[r][threadIdx.x]);
    const float sk = const_cast<volatile float&>(part->s[r][threadIdx.x]);
    const float zmax = fast_max(mk, red);
    const float sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.0f, red);
    if (threadIdx.x == 0) {
        part->zmax[r] = zmax;
        part->sum[r] = sum;
        if (qstats_out != nullptr) {
            qstats_out[2 * r] = zmax;
            qstats_out[2 * r + 1] = sum;
        }
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
softmax_write_kernel(const float* __restrict__ in, int vocab, int64_t stride, float softcap,
                     float inv_softcap, float inv_t, const SoftmaxPartials* __restrict__ part,
                     float* __restrict__ probs) {
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    float* pr = probs + static_cast<int64_t>(r) * vocab;
    const float zmax = part->zmax[r];
    const float sum = part->sum[r];
    const int chunk = (vocab + k_fast_parts - 1) / k_fast_parts;
    const int v1 = min(vocab, (b + 1) * chunk);
    for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) {
        pr[v] = expf(transform_logit(row[v], softcap, inv_softcap, inv_t) - zmax) / sum;
    }
}

__global__ void __launch_bounds__(256)
trunc_init_kernel(int top_k, TruncState* __restrict__ st) {
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    st->hist[r][i] = 0u;
    st->mass[r][i] = 0ULL;
    if (i == 0) {
        st->prefix[r] = 0u;
        st->remaining[r] = top_k;
        st->above[r] = 0ULL;
        st->kth[r] = 0u;
        st->thr[r] = 0u;
        st->nocut[r] = 0;
        st->kept[r] = 1.0f;
    }
}

__global__ void __launch_bounds__(k_fast)
kth_pass_kernel(const float* __restrict__ in, int vocab, int64_t stride, float softcap,
                float inv_softcap, float inv_t, int shift, TruncState* __restrict__ st,
                uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    __shared__ uint32_t h[256];
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    h[threadIdx.x] = 0u;
    __syncthreads();

    const uint32_t prefix = st->prefix[r];
    const uint32_t mask = pass_mask(shift);
    const int chunk = (vocab + k_fast_parts - 1) / k_fast_parts;
    const int v1 = min(vocab, (b + 1) * chunk);
    uint32_t run_bin = 256u;
    uint32_t run = 0u;
    for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) {
        const uint32_t key = fkey(transform_logit(row[v], softcap, inv_softcap, inv_t));
        if ((key & mask) != prefix) continue;
        const uint32_t bin = (key >> shift) & 255u;
        if (bin != run_bin) {
            if (run != 0u) atomicAdd(&h[run_bin], run);
            run_bin = bin;
            run = 0u;
        }
        ++run;
    }
    if (run != 0u) atomicAdd(&h[run_bin], run);
    __syncthreads();
    if (h[threadIdx.x] != 0u) atomicAdd(&st->hist[r][threadIdx.x], h[threadIdx.x]);
    if (!finish_part(&done[r], red)) return;

    h[threadIdx.x] = const_cast<volatile uint32_t&>(st->hist[r][threadIdx.x]);
    st->hist[r][threadIdx.x] = 0u;
    __syncthreads();
    if (threadIdx.x == 0) {
        int rem = st->remaining[r];
        int d = 255;
        for (; d > 0; --d) {
            const int c = static_cast<int>(h[d]);
            if (c >= rem) break;
            rem -= c;
        }
        const uint32_t p = prefix | (static_cast<uint32_t>(d) << shift);
        st->remaining[r] = rem;
        st->prefix[r] = p;
        if (shift == 0) {
            st->kth[r] = p;
            st->thr[r] = p;
        }
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
trunc_stats_kernel(const float* __restrict__ in, int vocab, int64_t stride, float softcap,
                   float inv_softcap, float inv_t, TruncState* __restrict__ st,
                   uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    __shared__ float bmax;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const uint32_t kth = st->kth[r];
    const int chunk = (vocab + k_fast_parts - 1) / k_fast_parts;
    const int v0 = b * chunk;
    const int v1 = min(vocab, (b + 1) * chunk);

    float m = -CUDART_INF_F;
    for (int v = v0 + threadIdx.x; v < v1; v += k_fast) {
        m = fmaxf(m, transform_logit(row[v], softcap, inv_softcap, inv_t));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float x = red.f[0];
        for (int w = 1; w < k_fast_warps; ++w) x = fmaxf(x, red.f[w]);
        bmax = x;
    }
    __syncthreads();
    m = bmax;
    float s = 0.0f;
    if (m > -CUDART_INF_F) {
        for (int v = v0 + threadIdx.x; v < v1; v += k_fast) {
            const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
            if (fkey(z) >= kth) s += expf(z - m);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float x = 0.0f;
        for (int w = 0; w < k_fast_warps; ++w) x += red.f[w];
        st->m[r][b] = m;
        st->s[r][b] = x;
    }
    if (!finish_part(&done[r], red)) return;
    const float mk = const_cast<volatile float&>(st->m[r][threadIdx.x]);
    const float sk = const_cast<volatile float&>(st->s[r][threadIdx.x]);
    const float zmax = fast_max(mk, red);
    const float sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.0f, red);
    if (threadIdx.x == 0) {
        st->zmax[r] = zmax;
        st->sum[r] = sum;
        st->prefix[r] = 0u;
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
mass_pass_kernel(const float* __restrict__ in, int vocab, int64_t stride, float softcap,
                 float inv_softcap, float inv_t, int shift, unsigned long long limit,
                 TruncState* __restrict__ st, uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    __shared__ unsigned long long h[256];
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    if (st->nocut[r] != 0) return;
    const float* row = in + static_cast<int64_t>(r) * stride;
    h[threadIdx.x] = 0ULL;
    __syncthreads();

    const uint32_t prefix = st->prefix[r];
    const uint32_t mask = pass_mask(shift);
    const uint32_t kth = st->kth[r];
    const float zmax = st->zmax[r];
    const float inv_sum = 1.0f / st->sum[r];
    const int chunk = (vocab + k_fast_parts - 1) / k_fast_parts;
    const int v1 = min(vocab, (b + 1) * chunk);
    uint32_t run_bin = 256u;
    unsigned long long run = 0ULL;
    for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) {
        const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
        const uint32_t key = fkey(z);
        if (key < kth || (key & mask) != prefix) continue;
        const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
        if (q == 0ULL) continue;
        const uint32_t bin = (key >> shift) & 255u;
        if (bin != run_bin) {
            if (run != 0ULL) atomicAdd(&h[run_bin], run);
            run_bin = bin;
            run = 0ULL;
        }
        run += q;
    }
    if (run != 0ULL) atomicAdd(&h[run_bin], run);
    __syncthreads();
    if (h[threadIdx.x] != 0ULL) atomicAdd(&st->mass[r][threadIdx.x], h[threadIdx.x]);
    if (!finish_part(&done[r], red)) return;

    h[threadIdx.x] = const_cast<volatile unsigned long long&>(st->mass[r][threadIdx.x]);
    st->mass[r][threadIdx.x] = 0ULL;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long above = st->above[r];
        int d = 255;
        bool hit = false;
        for (; d >= 0; --d) {
            if (above + h[d] > limit) {
                hit = true;
                break;
            }
            above += h[d];
        }
        st->above[r] = above;
        if (!hit) {
            st->nocut[r] = 1;
            st->thr[r] = kth;
        } else {
            const uint32_t p = prefix | (static_cast<uint32_t>(d) << shift);
            st->prefix[r] = p;
            if (shift == 0) st->thr[r] = p;
        }
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
trunc_kept_kernel(const float* __restrict__ in, int vocab, int64_t stride, float softcap,
                  float inv_softcap, float inv_t, TruncState* __restrict__ st,
                  uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    if (st->nocut[r] != 0) return;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const uint32_t thr = st->thr[r];
    const float zmax = st->zmax[r];
    const float sum = st->sum[r];
    const int chunk = (vocab + k_fast_parts - 1) / k_fast_parts;
    const int v1 = min(vocab, (b + 1) * chunk);
    float k = 0.0f;
    for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) {
        const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
        if (fkey(z) >= thr) k += expf(z - zmax) / sum;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) k += __shfl_xor_sync(0xFFFFFFFFu, k, o);
    if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = k;
    __syncthreads();
    if (threadIdx.x == 0) {
        float x = 0.0f;
        for (int w = 0; w < k_fast_warps; ++w) x += red.f[w];
        st->s[r][b] = x;
    }
    if (!finish_part(&done[r], red)) return;
    const float kept = fast_sum(const_cast<volatile float&>(st->s[r][threadIdx.x]), red);
    if (threadIdx.x == 0) {
        st->kept[r] = kept;
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
trunc_write_kernel(const float* __restrict__ in, int vocab, int64_t stride, float softcap,
                   float inv_softcap, float inv_t, const TruncState* __restrict__ st,
                   float* __restrict__ probs) {
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    float* pr = probs + static_cast<int64_t>(r) * vocab;
    const uint32_t thr = st->thr[r];
    const float zmax = st->zmax[r];
    const float sum = st->sum[r];
    const float kept = st->kept[r];
    const int chunk = (vocab + k_fast_parts - 1) / k_fast_parts;
    const int v1 = min(vocab, (b + 1) * chunk);
    for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) {
        const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
        pr[v] = fkey(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.0f;
    }
}

bool top_k_active(const SamplingParams& p, int vocab) noexcept {
    return p.top_k > 0 && p.top_k < vocab;
}

bool plain_sampling(const SamplingParams& p, int vocab) noexcept {
    return !top_k_active(p, vocab) && p.top_p >= 1.0f;
}

void launch_truncation(const float* in, int rows, int vocab, int64_t stride, float softcap,
                       float inv_t, const SamplingParams& p, const WorkspaceView& wv,
                       Stream stream) {
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    const dim3 grid(k_fast_parts, static_cast<unsigned>(rows));
    trunc_init_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        top_k_active(p, vocab) ? p.top_k : 0, wv.trunc);
    CUDA_CHECK(cudaGetLastError());
    if (top_k_active(p, vocab)) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            kth_pass_kernel<<<grid, k_fast, 0, stream>>>(in, vocab, stride, softcap, inv_softcap,
                                                         inv_t, shift, wv.trunc, wv.trunc_done);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    trunc_stats_kernel<<<grid, k_fast, 0, stream>>>(in, vocab, stride, softcap, inv_softcap, inv_t,
                                                    wv.trunc, wv.trunc_done);
    CUDA_CHECK(cudaGetLastError());
    if (p.top_p < 1.0f) {
        const unsigned long long limit =
            static_cast<unsigned long long>(static_cast<double>(p.top_p) * k_mass_one);
        for (int shift = 24; shift >= 0; shift -= 8) {
            mass_pass_kernel<<<grid, k_fast, 0, stream>>>(in, vocab, stride, softcap, inv_softcap,
                                                          inv_t, shift, limit, wv.trunc,
                                                          wv.trunc_done);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

}  // namespace

namespace detail {

void launch_qstats(const float* draft_logits, int rows, int vocab, int64_t stride,
                   float temperature, const WorkspaceView& ws, float* qstats_out, Stream stream) {
    softmax_stats_kernel<<<dim3(k_fast_parts, static_cast<unsigned>(rows)), k_fast, 0, stream>>>(
        draft_logits, vocab, stride, 0.0f, 0.0f, 1.0f / temperature, true, temperature, ws.softmax,
        ws.softmax_done, qstats_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail

void sampling_probs(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
                    const SamplingParams& params, float* probs, const Workspace& ws,
                    Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::sampling_probs: invalid dimensions");
    SEPPIA_CHECK(params.temperature > 0.0f, "head::sampling_probs: temperature must be > 0");
    if (rows == 0) return;
    SEPPIA_CHECK(logits != nullptr && probs != nullptr, "head::sampling_probs: null pointer");

    const float inv_t = 1.0f / params.temperature;
    const float softcap = params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;

    if (rows <= k_fast_max_rows && plain_sampling(params, vocab)) {
        const WorkspaceView wv = bind_workspace(ws, rows);
        const dim3 grid(k_fast_parts, static_cast<unsigned>(rows));
        softmax_stats_kernel<<<grid, k_fast, 0, stream>>>(
            logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, false,
            params.temperature, wv.softmax, wv.softmax_done, nullptr);
        CUDA_CHECK(cudaGetLastError());
        softmax_write_kernel<<<grid, k_fast, 0, stream>>>(
            logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, wv.softmax, probs);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace(ws, rows);
        launch_truncation(logits, rows, vocab, logits_stride_elems, softcap, inv_t, params, wv,
                          stream);
        const dim3 grid(k_fast_parts, static_cast<unsigned>(rows));
        if (params.top_p < 1.0f) {
            trunc_kept_kernel<<<grid, k_fast, 0, stream>>>(
                logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, wv.trunc,
                wv.trunc_done);
            CUDA_CHECK(cudaGetLastError());
        }
        trunc_write_kernel<<<grid, k_fast, 0, stream>>>(
            logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, wv.trunc, probs);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    dist_single_cta_kernel<1><<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
        logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, params.top_k, params.top_p,
        0ULL, 0ULL, nullptr, probs);
    CUDA_CHECK(cudaGetLastError());
}

void sample(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
            const SamplingParams& params, SamplerRng& rng, int32_t* out, const Workspace& ws,
            Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::sample: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(logits != nullptr && out != nullptr, "head::sample: null pointer");
    if (params.temperature <= 0.0f || params.top_k == 1) {
        argmax(logits, rows, vocab, logits_stride_elems, out, ws, stream);
        return;
    }

    const float inv_t = 1.0f / params.temperature;
    const float softcap = params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;

    if (rows <= k_fast_max_rows && plain_sampling(params, vocab)) {
        const WorkspaceView wv = bind_workspace(ws, rows);
        launch_select_gumbel_logit(logits, rows, vocab, logits_stride_elems, softcap, inv_t,
                                   rng.seed, rng.counter++, nullptr, wv, out, stream);
        return;
    }
    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace(ws, rows);
        launch_truncation(logits, rows, vocab, logits_stride_elems, softcap, inv_t, params, wv,
                          stream);
        launch_select_gumbel_logit(logits, rows, vocab, logits_stride_elems, softcap, inv_t,
                                   rng.seed, rng.counter++, wv.trunc->thr, wv, out, stream);
        return;
    }
    dist_single_cta_kernel<0><<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
        logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, params.top_k, params.top_p,
        rng.seed, rng.counter++, out, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
