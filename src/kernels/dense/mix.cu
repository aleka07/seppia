#include "kernels/dense/reduce.cuh"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_ref_w = k_h / 4 / 32;
constexpr int k_mix_t = 192;
constexpr int k_mix_w = k_mix_t / 32;
constexpr int k_mix_v = k_ref_w / k_mix_w;
static_assert(k_mix_t % 32 == 0 && k_mix_v * k_mix_w == k_ref_w);

struct MixKernelArgs {
    const float* const* blocks;
    const float* base;
    const float* write;
    edit::Visit visit;
    float* partial;
    const float* queries;
    const float* norm_w;
    __nv_bfloat16* out_bf16;
    float* out_f32;
    __nv_bfloat16* new_bf16;
    int64_t new_bf16_stride;
    __nv_bfloat16* out_copy;
    int64_t out_copy_stride;
    MixRowCopy copies[2];
    int m;
    uint32_t zero_opaque;
};

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Explicit FMA order matches reference kernel rounding bit-for-bit on output RMS norms.
__device__ __forceinline__ float sumsq4(float4 a) {
    return __fmaf_rn(a.w, a.w, __fmaf_rn(a.z, a.z, __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y))));
}

__device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

template <int N>
__device__ __forceinline__ void mix_sum_part(float (&v)[N], float* scratch, int u) {
    constexpr int k_s = block_sum_slots<N>();
    const int lane = threadIdx.x & 31;
    const int rw = (threadIdx.x >> 5) + u * k_mix_w;
    if constexpr (k_s == N) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = group_reduce_sum<32>(v[i]);
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < N; ++i) scratch[rw * N + i] = v[i];
        }
    } else {
        scratch[rw * 32 + lane] = reduce_scatter<32, N>(v);
    }
}

template <int N>
__device__ __forceinline__ void mix_sum_total(float (&out)[N], const float* scratch) {
    constexpr int k_s = block_sum_slots<N>();
    __syncthreads();
    const int lane = threadIdx.x & 31;
    float s = 0.0f;
    if (lane < N) {
#pragma unroll
        for (int w = 0; w < k_ref_w; ++w) s += scratch[w * k_s + lane];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = __shfl_sync(0xFFFFFFFFu, s, i);
}

template <int Ns, int Q, bool HasCopies>
__device__ __forceinline__ void mix_token(const MixKernelArgs& a, int m, float* red1, float* red2,
                                          float* red3) {
    constexpr bool k_skip = (Ns == 1 && Q == 1);
    constexpr int k_nv = Ns + Q * Ns;
    const int t = threadIdx.x;
    const std::size_t row = static_cast<std::size_t>(m) * k_h;
    auto ld4 = [](const float* p) { return *reinterpret_cast<const float4*>(p); };
    auto ch = [t](int u) { return 4 * (t + u * k_mix_t); };

    const bool has_abl = a.visit.has_ablation() && a.visit.ablation_dir != nullptr;
    const bool has_det = has_abl && a.visit.ablation == edit::AblationKind::detected &&
                         a.visit.ablation_detector != nullptr;
    const bool has_steer = a.visit.has_steer();

    float4 s[Ns][k_mix_v], q[Q][k_mix_v], r4[k_mix_v], dt4[k_mix_v], st4[k_mix_v], g4[Q][k_mix_v];
    const float* bp[Ns > 1 ? Ns - 1 : 1];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) bp[i] = a.blocks[i];

    float aw = 0.0f, ac = 0.0f, alo = 0.0f, atau = 0.0f;
#pragma unroll
    for (int u = 0; u < k_mix_v; ++u) {
        if constexpr (!k_skip) {
#pragma unroll
            for (int j = 0; j < Q; ++j) q[j][u] = ld4(a.queries + static_cast<std::size_t>(j) * k_h + ch(u));
        }
        r4[u] = has_abl ? ld4(a.visit.ablation_dir + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        dt4[u] = has_det ? ld4(a.visit.ablation_detector + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st4[u] = has_steer ? ld4(a.visit.steer_vec + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a.out_bf16) {
#pragma unroll
            for (int j = 0; j < Q; ++j) g4[j][u] = ld4(a.norm_w + static_cast<std::size_t>(j) * k_h + ch(u));
        }
    }
    if (has_abl) {
        const float4 ap = __ldg(reinterpret_cast<const float4*>(a.visit.ablation_params));
        aw = ap.x;
        ac = ap.y;
        alo = ap.z;
        atau = ap.w;
    }

    pdl_wait_fenced(a.zero_opaque);
    pdl_launch_dependents();

    constexpr int k_cpt = 2;
    uint4 cv[2][k_cpt];
    if constexpr (HasCopies) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const MixRowCopy& cp = a.copies[c];
            if (!cp.dst) continue;
            const float* src = cp.src + m * cp.src_stride;
#pragma unroll
            for (int j = 0; j < k_cpt; ++j) {
                if (t + j * k_mix_t < cp.cols / 4) cv[c][j] = pdl_load_dep_u4(src + 4 * (t + j * k_mix_t));
            }
        }
    }

    float4 nw[k_mix_v], y[k_mix_v];
#pragma unroll
    for (int u = 0; u < k_mix_v; ++u) {
#pragma unroll
        for (int i = 0; i < Ns - 1; ++i) s[i][u] = ld4(bp[i] + row + ch(u));
        nw[u] = a.base ? ld4(a.base + row + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a.write) y[u] = ld4(a.write + row + ch(u));
    }

    if constexpr (HasCopies) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const MixRowCopy& cp = a.copies[c];
            if (!cp.dst) continue;
            const auto* src = reinterpret_cast<const float4*>(cp.src + m * cp.src_stride);
            auto* dst = reinterpret_cast<float4*>(cp.dst + m * cp.dst_stride);
#pragma unroll
            for (int j = 0; j < k_cpt; ++j) {
                if (t + j * k_mix_t < cp.cols / 4) *reinterpret_cast<uint4*>(dst + t + j * k_mix_t) = cv[c][j];
            }
            for (int k = t + k_cpt * k_mix_t; k < cp.cols / 4; k += k_mix_t) dst[k] = src[k];
        }
    }

    if (a.write) {
        if (has_abl) {
            float coeff = 0.0f;
            if (has_det) {
#pragma unroll
                for (int u = 0; u < k_mix_v; ++u) {
                    float d[2] = {dot4(y[u], r4[u]), dot4(y[u], dt4[u])};
                    mix_sum_part(d, red1, u);
                }
                float d[2];
                mix_sum_total(d, red1);
                coeff = (d[1] > atau) ? (aw * fmaxf(d[0] - ac, alo)) : 0.0f;
            } else {
#pragma unroll
                for (int u = 0; u < k_mix_v; ++u) {
                    float d[1] = {dot4(y[u], r4[u])};
                    mix_sum_part(d, red1, u);
                }
                float d[1];
                mix_sum_total(d, red1);
                coeff = aw * fmaxf(d[0] - ac, alo);
            }
#pragma unroll
            for (int u = 0; u < k_mix_v; ++u) {
                const float4 r = r4[u];
                y[u] = make_float4(y[u].x - coeff * r.x, y[u].y - coeff * r.y,
                                   y[u].z - coeff * r.z, y[u].w - coeff * r.w);
            }
        }
#pragma unroll
        for (int u = 0; u < k_mix_v; ++u) {
            if (a.base) {
                nw[u] = make_float4(nw[u].x + y[u].x, nw[u].y + y[u].y,
                                    nw[u].z + y[u].z, nw[u].w + y[u].w);
            } else {
                nw[u] = y[u];
            }
        }
    }

    if (has_steer) {
        const float sa = a.visit.steer_alpha;
#pragma unroll
        for (int u = 0; u < k_mix_v; ++u) {
            nw[u] = make_float4(nw[u].x + sa * st4[u].x, nw[u].y + sa * st4[u].y,
                                nw[u].z + sa * st4[u].z, nw[u].w + sa * st4[u].w);
        }
    }

#pragma unroll
    for (int u = 0; u < k_mix_v; ++u) {
        if (a.partial) *reinterpret_cast<float4*>(a.partial + row + ch(u)) = nw[u];
        if (a.new_bf16) store_bf16x4(a.new_bf16 + m * a.new_bf16_stride + ch(u), nw[u]);
    }

    if constexpr (k_skip) {
#pragma unroll
        for (int u = 0; u < k_mix_v; ++u) {
            float ss[1] = {sumsq4(nw[u])};
            mix_sum_part(ss, red3, u);
        }
        float ss[1];
        mix_sum_total(ss, red3);
        const float rinv = rsqrtf(ss[0] / k_h + k_eps);
#pragma unroll
        for (int u = 0; u < k_mix_v; ++u) {
            if (a.out_f32) *reinterpret_cast<float4*>(a.out_f32 + row + ch(u)) = nw[u];
            if (a.out_bf16) {
                const float4 g = g4[0][u];
                const float4 n = scale4(nw[u], rinv);
                const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                store_bf16x4(a.out_bf16 + row + ch(u), o);
                if (a.out_copy) store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
            }
        }
        return;
    } else {
#pragma unroll
        for (int u = 0; u < k_mix_v; ++u) {
            s[Ns - 1][u] = nw[u];
            float p[k_nv];
#pragma unroll
            for (int i = 0; i < Ns; ++i) {
                p[i] = dot4(s[i][u], s[i][u]);
#pragma unroll
                for (int j = 0; j < Q; ++j) p[Ns + j * Ns + i] = dot4(q[j][u], s[i][u]);
            }
            mix_sum_part(p, red2, u);
        }
        float v[k_nv];
        mix_sum_total(v, red2);

        float rinv[Ns];
#pragma unroll
        for (int i = 0; i < Ns; ++i) {
            rinv[i] = rsqrtf(v[i] / k_h + k_eps);
#pragma unroll
            for (int u = 0; u < k_mix_v; ++u) s[i][u] = scale4(s[i][u], rinv[i]);
        }
        constexpr float k_inv_sqrt_h = 1.0f / 48.0f;
        float4 mixed[Q][k_mix_v];
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            float lg[Ns];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < Ns; ++i) {
                lg[i] = v[Ns + j * Ns + i] * rinv[i] * k_inv_sqrt_h;
                mx = fmaxf(mx, lg[i]);
            }
            float den = 0.0f;
#pragma unroll
            for (int i = 0; i < Ns; ++i) {
                lg[i] = expf(lg[i] - mx);
                den += lg[i];
            }
#pragma unroll
            for (int u = 0; u < k_mix_v; ++u) {
                float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int i = 0; i < Ns; ++i) {
                    const float pr = lg[i] / den;
                    o = make_float4(o.x + pr * s[i][u].x, o.y + pr * s[i][u].y,
                                    o.z + pr * s[i][u].z, o.w + pr * s[i][u].w);
                }
                mixed[j][u] = o;
            }
        }
        if (a.out_f32) {
#pragma unroll
            for (int j = 0; j < Q; ++j)
#pragma unroll
                for (int u = 0; u < k_mix_v; ++u) {
                    *reinterpret_cast<float4*>(a.out_f32 + static_cast<std::size_t>(j) * a.m * k_h +
                                               row + ch(u)) = mixed[j][u];
                }
        }
        if (!a.out_bf16) return;
#pragma unroll
        for (int u = 0; u < k_mix_v; ++u) {
            float p[Q];
#pragma unroll
            for (int j = 0; j < Q; ++j) p[j] = sumsq4(mixed[j][u]);
            mix_sum_part(p, red3, u);
        }
        float ms[Q];
        mix_sum_total(ms, red3);
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            const float r = rsqrtf(ms[j] / k_h + k_eps);
#pragma unroll
            for (int u = 0; u < k_mix_v; ++u) {
                const float4 g = g4[j][u];
                const float4 n = scale4(mixed[j][u], r);
                const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                store_bf16x4(a.out_bf16 + static_cast<std::size_t>(j) * a.m * k_h + row + ch(u), o);
                if (j == 0 && a.out_copy) store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
            }
        }
    }
}

template <int Ns, int Q, bool HasCopies>
__global__ void __launch_bounds__(k_mix_t) mix_kernel(MixKernelArgs a) {
    __shared__ float red1[k_ref_w * block_sum_slots<2>()];
    __shared__ float red2[k_ref_w * block_sum_slots<Ns + Q * Ns>()];
    __shared__ float red3[k_ref_w * block_sum_slots<Q>()];
    mix_token<Ns, Q, HasCopies>(a, static_cast<int>(blockIdx.x), red1, red2, red3);
}

template <int Ns, int Q>
__global__ void __launch_bounds__(k_mix_t) mix_pair_kernel(MixKernelArgs a, MixKernelArgs b) {
    __shared__ float red1[k_ref_w * block_sum_slots<2>()];
    __shared__ float red2[k_ref_w * 32];
    __shared__ float red3[k_ref_w * k_max_mix_queries];
    if (static_cast<int>(blockIdx.x) < a.m) {
        mix_token<Ns, Q, false>(a, static_cast<int>(blockIdx.x), red1, red2, red3);
    } else {
        mix_token<2, 4, false>(b, static_cast<int>(blockIdx.x) - a.m, red1, red2, red3);
    }
}

template <int Ns, int Q>
void launch_mix_ns_q(int m, const MixKernelArgs& a, bool use_pdl, Stream stream) {
    if (a.copies[0].dst || a.copies[1].dst) {
        launch_dense(mix_kernel<Ns, Q, true>, dim3(static_cast<unsigned>(m)), k_mix_t, 0, 1, false,
                     use_pdl, stream, a);
    } else {
        launch_dense(mix_kernel<Ns, Q, false>, dim3(static_cast<unsigned>(m)), k_mix_t, 0, 1, false,
                     use_pdl, stream, a);
    }
}

template <int Ns>
void launch_mix_q(int q, int m, const MixKernelArgs& a, bool use_pdl, Stream stream) {
    switch (q) {
        case 1: launch_mix_ns_q<Ns, 1>(m, a, use_pdl, stream); break;
        case 2: launch_mix_ns_q<Ns, 2>(m, a, use_pdl, stream); break;
        case 3: launch_mix_ns_q<Ns, 3>(m, a, use_pdl, stream); break;
        case 4: launch_mix_ns_q<Ns, 4>(m, a, use_pdl, stream); break;
        default: SEPPIA_CHECK(false, "dense::mix: queries_count must be in 1..4");
    }
}

template <int Ns>
void launch_pair_q(int q, int m, const MixKernelArgs& a, const MixKernelArgs& b, bool use_pdl,
                   Stream stream) {
    switch (q) {
        case 1:
            launch_dense(mix_pair_kernel<Ns, 1>, dim3(static_cast<unsigned>(2 * m)), k_mix_t, 0, 1,
                         false, use_pdl, stream, a, b);
            break;
        case 3:
            launch_dense(mix_pair_kernel<Ns, 3>, dim3(static_cast<unsigned>(2 * m)), k_mix_t, 0, 1,
                         false, use_pdl, stream, a, b);
            break;
        default:
            SEPPIA_CHECK(false, "dense::mix_pair: primary queries_count must be 1 or 3");
    }
}

MixKernelArgs validate_mix_args(const Mix& p) {
    SEPPIA_CHECK(p.base || p.write, "dense::mix: requires base and/or write");
    SEPPIA_CHECK(p.m >= 1, "dense::mix: m must be >= 1");
    SEPPIA_CHECK(p.nblocks >= 0 && p.nblocks <= k_max_mix_blocks, "dense::mix: nblocks in 0..5");
    SEPPIA_CHECK(p.nblocks == 0 || p.blocks != nullptr, "dense::mix: blocks required");
    SEPPIA_CHECK(p.queries_count >= 1 && p.queries_count <= k_max_mix_queries,
                 "dense::mix: queries_count in 1..4");

    MixKernelArgs a{};
    a.blocks = p.nblocks > 0 ? p.blocks : nullptr;
    a.base = p.base;
    a.write = p.write;
    a.visit = p.visit;
    if (a.visit.has_ablation()) {
        SEPPIA_CHECK(a.visit.ablation_dir != nullptr && a.visit.ablation_params != nullptr,
                     "dense::mix: ablation requires ablation_dir and ablation_params");
        if (a.visit.ablation == edit::AblationKind::detected) {
            SEPPIA_CHECK(a.visit.ablation_detector != nullptr,
                         "dense::mix: detected ablation requires ablation_detector");
        }
    }
    a.partial = p.partial_out;
    const bool skip = (p.nblocks == 0 && p.queries_count == 1);
    a.queries = p.queries;
    SEPPIA_CHECK(skip || a.queries != nullptr, "dense::mix: queries required");
    a.out_f32 = p.out_f32;
    a.out_bf16 = static_cast<__nv_bfloat16*>(p.out_bf16);
    a.norm_w = a.out_bf16 ? p.norm_w : nullptr;
    SEPPIA_CHECK(!a.out_bf16 || a.norm_w != nullptr, "dense::mix: norm_w required with out_bf16");
    a.new_bf16 = static_cast<__nv_bfloat16*>(p.new_bf16);
    a.new_bf16_stride = p.new_bf16_stride;
    a.out_copy = static_cast<__nv_bfloat16*>(p.out_copy);
    a.out_copy_stride = p.out_copy_stride;
    SEPPIA_CHECK((a.new_bf16_stride % 4 == 0) && (a.out_copy_stride % 4 == 0),
                 "dense::mix: bf16 copy strides must be multiples of 4");
    SEPPIA_CHECK(!a.out_copy || (a.out_bf16 && p.queries_count == 1),
                 "dense::mix: out_copy requires out_bf16 and queries_count == 1");
    for (int c = 0; c < 2; ++c) {
        a.copies[c] = p.copies[c];
        SEPPIA_CHECK(!a.copies[c].dst ||
                         (a.copies[c].src && (a.copies[c].cols % 4 == 0) &&
                          (a.copies[c].src_stride % 4 == 0) && (a.copies[c].dst_stride % 4 == 0)),
                     "dense::mix: row copies require 16-byte alignment");
    }
    SEPPIA_CHECK(a.out_f32 || a.out_bf16 || a.partial || a.new_bf16, "dense::mix: no output");
    a.m = p.m;
    a.zero_opaque = 0u;
    return a;
}

// Explicit __fadd_rn/__fmul_rn and ATen BW = 512 / last_pow2(M) tree preserve bit-exact embed RMS norm.
template <int Bw>
__global__ void __launch_bounds__(Bw) embed_bf16_kernel(const int64_t* __restrict__ tokens,
                                                        const __nv_bfloat16* __restrict__ table,
                                                        const float* __restrict__ norm_w,
                                                        float* __restrict__ out) {
    constexpr int k_nv = k_h / 4;
    constexpr int k_per = (k_nv + Bw - 1) / Bw;
    __shared__ float part[Bw];
    __shared__ float rinv_s;
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    float4 g[k_per];
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) g[k] = *reinterpret_cast<const float4*>(norm_w + 4 * (t + k * Bw));
    }
    pdl_wait();
    pdl_launch_dependents();
    const int64_t tok = pdl_load_dep_i64(tokens + m);
    const __nv_bfloat16* row = table + static_cast<std::size_t>(tok) * k_h;
    float4 v[k_per];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) {
            const uint2 u = *reinterpret_cast<const uint2*>(row + 4 * (t + k * Bw));
            v[k] = make_float4(bf16_lo_to_f32(u.x), bf16_hi_to_f32(u.x),
                               bf16_lo_to_f32(u.y), bf16_hi_to_f32(u.y));
            acc[0] = __fadd_rn(acc[0], __fmul_rn(v[k].x, v[k].x));
            acc[1] = __fadd_rn(acc[1], __fmul_rn(v[k].y, v[k].y));
            acc[2] = __fadd_rn(acc[2], __fmul_rn(v[k].z, v[k].z));
            acc[3] = __fadd_rn(acc[3], __fmul_rn(v[k].w, v[k].w));
        }
    }
    float s = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    if constexpr (Bw > 32) {
        part[t] = s;
#pragma unroll
        for (int o = Bw / 2; o >= 32; o >>= 1) {
            __syncthreads();
            if (t < o) {
                s = __fadd_rn(s, part[t + o]);
                part[t] = s;
            }
        }
        __syncthreads();
    }
    if (t < 32) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xFFFFFFFFu, s, o));
        if (t == 0) rinv_s = rsqrtf(__fadd_rn(__fmul_rn(s, 1.0f / k_h), k_eps));
    }
    __syncthreads();
    const float rinv = rinv_s;
    float* o = out + static_cast<std::size_t>(m) * k_h;
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) {
            const float4 x = v[k];
            const float4 w = g[k];
            *reinterpret_cast<float4*>(o + 4 * (t + k * Bw)) = make_float4(
                round_bf16(__fmul_rn(__fmul_rn(x.x, rinv), w.x)),
                round_bf16(__fmul_rn(__fmul_rn(x.y, rinv), w.y)),
                round_bf16(__fmul_rn(__fmul_rn(x.z, rinv), w.z)),
                round_bf16(__fmul_rn(__fmul_rn(x.w, rinv), w.w)));
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256) embed_quant_kernel(const int64_t* __restrict__ tokens,
                                                          weights::Dense table,
                                                          const float* __restrict__ norm_w,
                                                          float* __restrict__ out) {
    using Tile = WeightTile<Fmt>;
    __shared__ float row_buf[k_h];
    __shared__ float warp_ss[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    pdl_wait();
    pdl_launch_dependents();
    const int tok = static_cast<int>(pdl_load_dep_i64(tokens + m));
    const float rscale = Tile::load_row_scale(table, tok);

    float ss = 0.0f;
    for (int col = tid * 8; col < k_h; col += 256 * 8) {
        const typename Tile::BlockState st =
            Tile::load_block(table, tok, col / Tile::k_block_k);
        float w[8];
        Tile::decode8_f32(st, col % Tile::k_block_k, w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = round_bf16(w[j] * rscale);
            row_buf[col + j] = val;
            ss = __fadd_rn(ss, __fmul_rn(val, val));
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    float total_ss = 0.0f;
    if (warp == 0) {
        float v = lane < 8 ? warp_ss[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) warp_ss[0] = rsqrtf(__fadd_rn(__fmul_rn(v, 1.0f / k_h), k_eps));
    }
    __syncthreads();
    total_ss = warp_ss[0];
    float* dst = out + static_cast<std::size_t>(m) * k_h;
    for (int col = tid * 4; col < k_h; col += 256 * 4) {
        const float4 x = *reinterpret_cast<const float4*>(row_buf + col);
        const float4 nw = *reinterpret_cast<const float4*>(norm_w + col);
        *reinterpret_cast<float4*>(dst + col) = make_float4(
            round_bf16(__fmul_rn(__fmul_rn(x.x, total_ss), nw.x)),
            round_bf16(__fmul_rn(__fmul_rn(x.y, total_ss), nw.y)),
            round_bf16(__fmul_rn(__fmul_rn(x.z, total_ss), nw.z)),
            round_bf16(__fmul_rn(__fmul_rn(x.w, total_ss), nw.w)));
    }
}

}  // namespace

void mix(const Mix& args, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    switch (args.nblocks + 1) {
        case 1: launch_mix_q<1>(args.queries_count, args.m, a, use_pdl, stream); break;
        case 2: launch_mix_q<2>(args.queries_count, args.m, a, use_pdl, stream); break;
        case 3: launch_mix_q<3>(args.queries_count, args.m, a, use_pdl, stream); break;
        case 4: launch_mix_q<4>(args.queries_count, args.m, a, use_pdl, stream); break;
        case 5: launch_mix_q<5>(args.queries_count, args.m, a, use_pdl, stream); break;
        case 6: launch_mix_q<6>(args.queries_count, args.m, a, use_pdl, stream); break;
        default: SEPPIA_CHECK(false, "dense::mix: invalid nblocks");
    }
}

void mix_pair(const Mix& primary, const Mix& msg, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(primary);
    const MixKernelArgs b = validate_mix_args(msg);
    SEPPIA_CHECK(msg.nblocks == 1 && msg.queries_count == 4,
                 "dense::mix_pair: msg must have nblocks == 1 and queries_count == 4");
    SEPPIA_CHECK(primary.m == msg.m, "dense::mix_pair: primary.m must equal msg.m");
    SEPPIA_CHECK(!a.copies[0].dst && !a.copies[1].dst && !b.copies[0].dst && !b.copies[1].dst,
                 "dense::mix_pair: row copies not allowed");
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    switch (primary.nblocks + 1) {
        case 2: launch_pair_q<2>(primary.queries_count, primary.m, a, b, use_pdl, stream); break;
        case 3: launch_pair_q<3>(primary.queries_count, primary.m, a, b, use_pdl, stream); break;
        case 4: launch_pair_q<4>(primary.queries_count, primary.m, a, b, use_pdl, stream); break;
        case 5: launch_pair_q<5>(primary.queries_count, primary.m, a, b, use_pdl, stream); break;
        default: SEPPIA_CHECK(false, "dense::mix_pair: primary nblocks must be in 1..4");
    }
}

void embed(const int64_t* tokens, int m, const void* table_bf16, const float* norm_w, float* out,
           const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && tokens && table_bf16 && norm_w && out, "dense::embed: invalid argument");
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    const auto* tbl = static_cast<const __nv_bfloat16*>(table_bf16);
    if (m == 1) {
        launch_dense(embed_bf16_kernel<512>, dim3(static_cast<unsigned>(m)), 512, 0, 1, false,
                     use_pdl, stream, tokens, tbl, norm_w, out);
    } else if (m < 4) {
        launch_dense(embed_bf16_kernel<256>, dim3(static_cast<unsigned>(m)), 256, 0, 1, false,
                     use_pdl, stream, tokens, tbl, norm_w, out);
    } else if (m < 8) {
        launch_dense(embed_bf16_kernel<128>, dim3(static_cast<unsigned>(m)), 128, 0, 1, false,
                     use_pdl, stream, tokens, tbl, norm_w, out);
    } else {
        launch_dense(embed_bf16_kernel<64>, dim3(static_cast<unsigned>(m)), 64, 0, 1, false,
                     use_pdl, stream, tokens, tbl, norm_w, out);
    }
}

void embed(const int64_t* tokens, int m, const weights::Dense& table, const float* norm_w,
           float* out, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && tokens && table.data && table.cols == k_h && norm_w && out,
                 "dense::embed(Dense): invalid argument");
    if (table.format == weights::DenseFormat::bf16) {
        embed(tokens, m, table.data, norm_w, out, paths, stream);
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    const dim3 grid(static_cast<unsigned>(m));
    switch (table.format) {
        case weights::DenseFormat::fp8:
            launch_dense(embed_quant_kernel<weights::DenseFormat::fp8>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::int8:
            launch_dense(embed_quant_kernel<weights::DenseFormat::int8>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::int4:
            SEPPIA_CHECK(table.group_elems == 128 && table.scales != nullptr, "dense::embed int4: requires group_elems == 128");
            launch_dense(embed_quant_kernel<weights::DenseFormat::int4>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::q4_0:
            launch_dense(embed_quant_kernel<weights::DenseFormat::q4_0>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::q5_0:
            launch_dense(embed_quant_kernel<weights::DenseFormat::q5_0>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::q8_0:
            launch_dense(embed_quant_kernel<weights::DenseFormat::q8_0>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::q4_k:
            launch_dense(embed_quant_kernel<weights::DenseFormat::q4_k>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::q5_k:
            launch_dense(embed_quant_kernel<weights::DenseFormat::q5_k>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::q6_k:
            launch_dense(embed_quant_kernel<weights::DenseFormat::q6_k>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::iq4_nl:
            launch_dense(embed_quant_kernel<weights::DenseFormat::iq4_nl>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::iq4_xs:
            launch_dense(embed_quant_kernel<weights::DenseFormat::iq4_xs>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        case weights::DenseFormat::mxfp4:
            launch_dense(embed_quant_kernel<weights::DenseFormat::mxfp4>, grid, 256, 0, 1, false, use_pdl, stream, tokens, table, norm_w, out);
            break;
        default:
            SEPPIA_CHECK(false, "dense::embed(Dense): unsupported format");
    }
}

}  // namespace seppia::kernels::dense
