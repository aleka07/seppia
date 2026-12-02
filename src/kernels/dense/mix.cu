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

constexpr int k_experts = arch::k_experts;
constexpr int k_topk = arch::k_top_k;
constexpr int k_l2_nw = 9;
constexpr int k_l2_nt = 32 * k_l2_nw;
constexpr int k_l2_grps = k_l2_nt / 8;
static_assert(k_h % k_l2_nt == 0 && k_h / k_l2_nt == 8);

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

struct GateL2Args {
    const float* h;
    bool h_shared;
    const float* msg;
    const __nv_bfloat16* w_down;
    const __nv_bfloat16* w_forget;
    const __nv_bfloat16* w_gain;
    const float* norm_w;
    __nv_bfloat16* out_bf16;
    float* out_f32;
    float* ws_down;
    float* ws_ss;
    uint32_t zero_opaque;
};

struct RouterL2Args {
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    const float* bias;
    int* idx;
    float* wts;
    float* ws_logits;
    uint32_t zero_opaque;
};

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Explicit FMA order matches reference kernel rounding bit-for-bit on output RMS norms.
__device__ __forceinline__ float sumsq4(float4 a) {
    return __fmaf_rn(a.w, a.w, __fmaf_rn(a.z, a.z, __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y))));
}

__device__ __forceinline__ float sumsq4_fma(float4 v) {
    return fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
}

__device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

template <bool Sync192>
__device__ __forceinline__ void sync_mix() {
    if constexpr (Sync192) {
        // Named barrier 1 synchronizes only the 192 producer threads inside a 288-thread fused block.
        asm volatile("bar.sync 1, 192;" ::: "memory");
    } else {
        __syncthreads();
    }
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

template <int N, bool Sync192 = false>
__device__ __forceinline__ void mix_sum_total(float (&out)[N], const float* scratch) {
    constexpr int k_s = block_sum_slots<N>();
    sync_mix<Sync192>();
    const int lane = threadIdx.x & 31;
    float s = 0.0f;
    if (lane < N) {
#pragma unroll
        for (int w = 0; w < k_ref_w; ++w) s += scratch[w * k_s + lane];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = __shfl_sync(0xFFFFFFFFu, s, i);
}

template <int Ns, int Q, bool HasCopies, bool Sync192 = false, bool HasOutBf16 = true,
          bool WriteNormBf16 = false>
__device__ __forceinline__ void mix_token(const MixKernelArgs& a, int m, float* red1, float* red2,
                                          float* red3, __nv_bfloat16* norm_bf16_dst = nullptr,
                                          std::size_t norm_bf16_slab_stride = 0,
                                          int norm_bf16_max_q = Q) {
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

    float4 s[Ns][k_mix_v], q[Q][k_mix_v], r4[k_mix_v];
    float4 g4[HasOutBf16 ? Q : 1][HasOutBf16 ? k_mix_v : 1];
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
        if constexpr (HasOutBf16) {
            if (a.out_bf16) {
#pragma unroll
                for (int j = 0; j < Q; ++j) g4[j][u] = ld4(a.norm_w + static_cast<std::size_t>(j) * k_h + ch(u));
            }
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
    if constexpr (!Sync192) pdl_launch_dependents();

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
                    const float4 dt = ld4(a.visit.ablation_detector + ch(u));
                    float d[2] = {dot4(y[u], r4[u]), dot4(y[u], dt)};
                    mix_sum_part(d, red1, u);
                }
                float d[2];
                mix_sum_total<2, Sync192>(d, red1);
                coeff = (d[1] > atau) ? (aw * fmaxf(d[0] - ac, alo)) : 0.0f;
            } else {
#pragma unroll
                for (int u = 0; u < k_mix_v; ++u) {
                    float d[1] = {dot4(y[u], r4[u])};
                    mix_sum_part(d, red1, u);
                }
                float d[1];
                mix_sum_total<1, Sync192>(d, red1);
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
            const float4 st = ld4(a.visit.steer_vec + ch(u));
            nw[u] = make_float4(nw[u].x + sa * st.x, nw[u].y + sa * st.y,
                                nw[u].z + sa * st.z, nw[u].w + sa * st.w);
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
        mix_sum_total<1, Sync192>(ss, red3);
        const float rinv = rsqrtf(ss[0] / k_h + k_eps);
#pragma unroll
        for (int u = 0; u < k_mix_v; ++u) {
            if (a.out_f32) *reinterpret_cast<float4*>(a.out_f32 + row + ch(u)) = nw[u];
            if constexpr (HasOutBf16) {
                if (a.out_bf16) {
                    const float4 g = g4[0][u];
                    const float4 n = scale4(nw[u], rinv);
                    const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                    store_bf16x4(a.out_bf16 + row + ch(u), o);
                    if (a.out_copy) store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
                }
            }
            if constexpr (WriteNormBf16) {
                store_bf16x4(norm_bf16_dst + row + ch(u), scale4(nw[u], rinv));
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
        mix_sum_total<k_nv, Sync192>(v, red2);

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
        if constexpr (HasOutBf16 || WriteNormBf16) {
            if constexpr (HasOutBf16 && !WriteNormBf16) {
                if (!a.out_bf16) return;
            }
#pragma unroll
            for (int u = 0; u < k_mix_v; ++u) {
                float p[Q];
#pragma unroll
                for (int j = 0; j < Q; ++j) p[j] = sumsq4(mixed[j][u]);
                mix_sum_part(p, red3, u);
            }
            float ms[Q];
            mix_sum_total<Q, Sync192>(ms, red3);
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                const float r = rsqrtf(ms[j] / k_h + k_eps);
                if constexpr (HasOutBf16) {
#pragma unroll
                    for (int u = 0; u < k_mix_v; ++u) {
                        const float4 g = g4[j][u];
                        const float4 n = scale4(mixed[j][u], r);
                        const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                        store_bf16x4(a.out_bf16 + static_cast<std::size_t>(j) * a.m * k_h + row + ch(u), o);
                        if (j == 0 && a.out_copy) store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
                    }
                }
                if constexpr (WriteNormBf16) {
                    if (j < norm_bf16_max_q) {
#pragma unroll
                        for (int u = 0; u < k_mix_v; ++u) {
                            store_bf16x4(norm_bf16_dst + static_cast<std::size_t>(j) * norm_bf16_slab_stride +
                                             row + ch(u),
                                         scale4(mixed[j][u], r));
                        }
                    }
                }
            }
        }
    }
}

template <int N>
__device__ __forceinline__ void reduce_to_smem(const float (&in)[N], float* red, int warp, int lane) {
    if constexpr (N < 6) {
        float vals[N];
#pragma unroll
        for (int i = 0; i < N; ++i) vals[i] = group_reduce_sum<32>(in[i]);
        if (lane < N) {
            float mine = vals[0];
#pragma unroll
            for (int i = 1; i < N; ++i) mine = (lane == i) ? vals[i] : mine;
            red[warp * 32 + lane] = mine;
        }
    } else {
        const float part = reduce_scatter<32, N>(in);
        if (lane < pow2_ceil(N)) red[warp * 32 + lane] = part;
    }
    __syncthreads();
}

template <int M>
__device__ __forceinline__ float reduce_scatter_8(const float (&in)[M]) {
    constexpr int P = pow2_ceil(M);
    static_assert(P <= 8);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    float t[P];
#pragma unroll
    for (int i = 0; i < P; ++i) t[i] = i < M ? in[i] : 0.0f;
#pragma unroll
    for (int o = 4; o >= P; o >>= 1) {
#pragma unroll
        for (int i = 0; i < P; ++i) t[i] += __shfl_xor_sync(0xFFFFFFFFu, t[i], o);
    }
    transpose_stage<P / 2>(t, 0xFFFFFFFFu, sub);
    return t[0];
}

template <int M>
__device__ __forceinline__ float dot_gall_reduce8(const uint4& u,
                                                  const float (&gall)[M][k_gate_rank], int sub) {
    float w[8];
    unpack_bf16x8(u, w);
    float d[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float4 g0 = *reinterpret_cast<const float4*>(&gall[m][sub * 8]);
        const float4 g1 = *reinterpret_cast<const float4*>(&gall[m][sub * 8 + 4]);
        d[m] = fmaf(w[0], g0.x,
                    fmaf(w[1], g0.y,
                         fmaf(w[2], g0.z,
                              fmaf(w[3], g0.w,
                                   fmaf(w[4], g1.x,
                                        fmaf(w[5], g1.y, fmaf(w[6], g1.z, w[7] * g1.w)))))));
    }
    return reduce_scatter_8<M>(d);
}

template <int B>
__host__ __device__ constexpr int gate_counter_base() noexcept {
    if constexpr (B == 64) return 8;
    if constexpr (B == 32) return 16;
    return 24;
}

template <int Cl>
__host__ __device__ constexpr int router_counter_slot() noexcept {
    if constexpr (Cl == 128) return 1;
    if constexpr (Cl == 64) return 2;
    if constexpr (Cl == 32) return 3;
    return 4;
}

template <int B>
__device__ __forceinline__ bool barrier_arrive_mono(uint32_t* cnt, uint32_t& target) {
    static_assert((B & (B - 1)) == 0);
    __syncthreads();
    bool is_last = false;
    if (threadIdx.x == 0) {
        uint32_t ticket;
        // Release-acquire orders prior CTA writes and identifies the B-th arriver.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt)
                     : "memory");
        target = (ticket & ~static_cast<uint32_t>(B - 1)) + static_cast<uint32_t>(B);
        is_last = (ticket + 1u == target);
    }
    return is_last;
}

__device__ __forceinline__ void barrier_wait(uint32_t* cnt, uint32_t target) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        do {
            // Acquire scope orders subsequent cross-CTA reads after all arrivals.
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(cnt) : "memory");
        } while (static_cast<int32_t>(cur - target) < 0);
    }
    __syncthreads();
}

__device__ __forceinline__ void wait_producers(uint32_t* cnt_prod, uint32_t expected) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        do {
            // Acquire scope makes all producer stores visible in L2 before consumer loads.
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(cnt_prod) : "memory");
        } while (cur < expected);
    }
    __syncthreads();
}

template <int Cl>
__device__ __forceinline__ bool arrive_last_cta_mono(uint32_t* cnt, uint32_t& s_last) {
    static_assert((Cl & (Cl - 1)) == 0);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders all prior ws_logits stores before last-CTA reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt)
                     : "memory");
        s_last = ((ticket & static_cast<uint32_t>(Cl - 1)) == static_cast<uint32_t>(Cl - 1)) ? 1u : 0u;
    }
    __syncthreads();
    return s_last != 0u;
}

template <bool GlobalCg>
__device__ __forceinline__ void warp_select_top8(int m, const float* __restrict__ logits,
                                                 const float* __restrict__ bias,
                                                 int* __restrict__ idx, float* __restrict__ wts) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float s[4];
    uint64_t k[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int e = r * 32 + lane;
        const float l = GlobalCg ? __ldcg(logits + e) : logits[e];
        const float b = __ldg(bias + e);
        s[r] = 1.0f / (1.0f + expf(-l));
        const uint32_t o = float_order_key(s[r] + b + 0.0f);
        k[r] = (static_cast<uint64_t>(o) << 7) | static_cast<uint64_t>(k_experts - 1 - e);
    }

    int sel_e = 0;
    float sel_s = 0.0f;
#pragma unroll
    for (int rank = 0; rank < k_topk; ++rank) {
        uint64_t best = k[0] > k[1] ? k[0] : k[1];
        const uint64_t b23 = k[2] > k[3] ? k[2] : k[3];
        if (b23 > best) best = b23;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            if (other > best) best = other;
        }
        const int win_e = (k_experts - 1) - static_cast<int>(best & 127u);
        const int win_lane = win_e & 31;
        const int win_slot = win_e >> 5;
        float my_s = s[0];
        if (win_slot == 1) my_s = s[1];
        else if (win_slot == 2) my_s = s[2];
        else if (win_slot == 3) my_s = s[3];
        if (lane == win_lane) {
            if (win_slot == 0) k[0] = 0ULL;
            else if (win_slot == 1) k[1] = 0ULL;
            else if (win_slot == 2) k[2] = 0ULL;
            else k[3] = 0ULL;
        }
        const float win_s = __shfl_sync(0xFFFFFFFFu, my_s, win_lane);
        if (lane == rank) {
            sel_e = win_e;
            sel_s = win_s;
        }
    }

    if (lane < k_topk) {
        float sum = sel_s;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFu, sum, off);
        idx[m * k_topk + lane] = sel_e;
        wts[m * k_topk + lane] = sel_s / (sum + 1e-20f) * 8.0f;
    }
}

template <int Cl, int M, bool UseCgX>
__device__ __forceinline__ void router_dot_finish(const RouterL2Args& rt, int rank,
                                                  const float (&wf)[k_experts / Cl][8], float* red,
                                                  uint32_t* cnt_rt, uint32_t& s_last,
                                                  uint32_t* cnt_prod_to_reset) {
    constexpr int k_rpc = k_experts / Cl;
    constexpr int k_n = k_rpc * M;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int col = t * 8;
    const int e0 = rank * k_rpc;

    float acc[k_n];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const auto* xp = reinterpret_cast<const uint4*>(rt.x + static_cast<std::size_t>(m) * k_h + col);
        const uint4 xv = UseCgX ? __ldcg(xp) : *xp;
        float xf[8];
        unpack_bf16x8(xv, xf);
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaf(wf[r][j], xf[j], a);
            acc[r * M + m] = a;
        }
    }

    reduce_to_smem<k_n>(acc, red, warp, lane);
    if (t < k_n) {
        float s = 0.0f;
#pragma unroll
        for (int widx = 0; widx < k_l2_nw; ++widx) s += red[widx * 32 + t];
        const int r = t / M;
        const int m = t % M;
        __stcg(rt.ws_logits + m * k_experts + e0 + r, s);
    }

    if (!arrive_last_cta_mono<Cl>(cnt_rt, s_last)) return;
    if (cnt_prod_to_reset && t == 0) *cnt_prod_to_reset = 0u;
    pdl_launch_dependents();

    if (warp < M) {
        warp_select_top8<true>(warp, rt.ws_logits + warp * k_experts, rt.bias, rt.idx, rt.wts);
    }
}

template <int B, int M, bool PreNormBf16, bool FuseRouter>
__device__ __forceinline__ void gates_l2_body(const GateL2Args& a, int g, int rank,
                                              const __nv_bfloat16* xh_bf16_g,
                                              const __nv_bfloat16* xm_bf16_g, float* ws_ss_g,
                                              uint32_t* cnt_down, uint32_t* cnt_ss,
                                              uint32_t* cnt_prod, uint32_t expected_prod,
                                              uint32_t* cnt_gate_done, const RouterL2Args* rt,
                                              uint32_t* cnt_xm, uint32_t* cnt_rt,
                                              float (&gall)[M][k_gate_rank], float* red,
                                              float (&sh_h)[M][(k_h / B) + 1],
                                              float (&sh_m)[M][(k_h / B) + 1],
                                              float (&s_rinv)[M], uint32_t& s_last) {
    constexpr int k_rpc = k_gate_rank / B;
    constexpr int k_cpc = k_h / B;
    constexpr int k_c_iters = k_cpc / k_l2_grps;
    constexpr int k_n = k_rpc * M;
    static_assert(k_rpc * B == k_gate_rank && k_c_iters * k_l2_grps == k_cpc);
    static_assert(k_rpc == 1 || k_rpc == 2 || k_rpc == 4);

    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int sub = t & 7;
    const int grp = t >> 3;
    const int col = t * 8;
    const int c_base = rank * k_cpc;

    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

    uint4 wdh[k_rpc], wdm[k_rpc];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) {
        const __nv_bfloat16* wr =
            a.w_down + (static_cast<std::size_t>(g) * k_gate_rank + rank * k_rpc + r) * 2 * k_h;
        wdh[r] = l2::ld_stream<l2::Evict::none>(wr + col, 0);
        wdm[r] = l2::ld_stream<l2::Evict::none>(wr + k_h + col, 0);
    }

    constexpr int k_pf = k_c_iters <= 2 ? k_c_iters : 1;
    uint4 uf_pf[k_pf], ug_pf[k_pf];
    constexpr int k_r_rpc = FuseRouter ? (k_experts / B) : 1;
    uint4 wrv[k_r_rpc];
    if constexpr (PreNormBf16) {
#pragma unroll
        for (int it = 0; it < k_pf; ++it) {
            const int c = c_base + it * k_l2_grps + grp;
            const std::size_t woff = (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
            uf_pf[it] = l2::ld_stream<l2::Evict::none>(a.w_forget + woff, 0);
            ug_pf[it] = l2::ld_stream<l2::Evict::none>(a.w_gain + woff, 0);
        }
        if constexpr (FuseRouter) {
            const int e0 = rank * k_r_rpc;
#pragma unroll
            for (int r = 0; r < k_r_rpc; ++r) {
                wrv[r] = l2::ld_stream<l2::Evict::none>(
                    rt->w + static_cast<std::size_t>(e0 + r) * k_h + col, 0);
            }
        }
    }

    float wfh[k_rpc <= 2 ? k_rpc : 1][8];
    float wfm[k_rpc <= 2 ? k_rpc : 1][8];
    if constexpr (k_rpc <= 2) {
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            unpack_bf16x8(wdh[r], wfh[r]);
            unpack_bf16x8(wdm[r], wfm[r]);
        }
    }

    if constexpr (PreNormBf16) {
        wait_producers(cnt_prod, expected_prod);
        float acc[k_n];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
            float xh[8], xm[8];
            unpack_bf16x8(__ldcg(reinterpret_cast<const uint4*>(xh_bf16_g + off)), xh);
            unpack_bf16x8(__ldcg(reinterpret_cast<const uint4*>(xm_bf16_g + off)), xm);
#pragma unroll
            for (int r = 0; r < k_rpc; ++r) {
                float a_val = 0.0f;
                if constexpr (k_rpc <= 2) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) a_val = fmaf(wfh[r][e], xh[e], fmaf(wfm[r][e], xm[e], a_val));
                } else {
                    float th[8], tm[8];
                    unpack_bf16x8(wdh[r], th);
                    unpack_bf16x8(wdm[r], tm);
#pragma unroll
                    for (int e = 0; e < 8; ++e) a_val = fmaf(th[e], xh[e], fmaf(tm[e], xm[e], a_val));
                }
                acc[r * M + m] = a_val;
            }
        }
        reduce_to_smem<k_n>(acc, red, warp, lane);
        if (t < k_n) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < k_l2_nw; ++w) s += red[w * 32 + t];
            const int r = t / M;
            const int m = t % M;
            __stcg(a.ws_down + (static_cast<std::size_t>(g) * M + m) * k_gate_rank + rank * k_rpc + r,
                   round_bf16(s));
        }
    } else {
        pdl_wait_fenced(a.zero_opaque);
        pdl_launch_dependents();
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m > 0) __syncthreads();
            const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
            const float4 h0 = *reinterpret_cast<const float4*>(hg + off);
            const float4 h1 = *reinterpret_cast<const float4*>(hg + off + 4);
            const float4 m0 = *reinterpret_cast<const float4*>(mg + off);
            const float4 m1 = *reinterpret_cast<const float4*>(mg + off + 4);
            const float ss[2] = {sumsq4_fma(h0) + sumsq4_fma(h1), sumsq4_fma(m0) + sumsq4_fma(m1)};
            reduce_to_smem<2>(ss, red, warp, lane);
            float sh = 0.0f, sm = 0.0f;
#pragma unroll
            for (int w = 0; w < k_l2_nw; ++w) {
                sh += red[w * 32 + 0];
                sm += red[w * 32 + 1];
            }
            const float rh = rsqrtf(sh / k_h + k_eps);
            const float rm = rsqrtf(sm / k_h + k_eps);
            const float xh[8] = {
                round_bf16(h0.x * rh), round_bf16(h0.y * rh),
                round_bf16(h0.z * rh), round_bf16(h0.w * rh),
                round_bf16(h1.x * rh), round_bf16(h1.y * rh),
                round_bf16(h1.z * rh), round_bf16(h1.w * rh),
            };
            const float xm[8] = {
                round_bf16(m0.x * rm), round_bf16(m0.y * rm),
                round_bf16(m0.z * rm), round_bf16(m0.w * rm),
                round_bf16(m1.x * rm), round_bf16(m1.y * rm),
                round_bf16(m1.z * rm), round_bf16(m1.w * rm),
            };
            float acc[k_rpc];
#pragma unroll
            for (int r = 0; r < k_rpc; ++r) {
                float a_val = 0.0f;
                if constexpr (k_rpc <= 2) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) a_val = fmaf(wfh[r][e], xh[e], fmaf(wfm[r][e], xm[e], a_val));
                } else {
                    float th[8], tm[8];
                    unpack_bf16x8(wdh[r], th);
                    unpack_bf16x8(wdm[r], tm);
#pragma unroll
                    for (int e = 0; e < 8; ++e) a_val = fmaf(th[e], xh[e], fmaf(tm[e], xm[e], a_val));
                }
                acc[r] = a_val;
            }
            __syncthreads();
            reduce_to_smem<k_rpc>(acc, red, warp, lane);
            if (t < k_rpc) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < k_l2_nw; ++w) s += red[w * 32 + t];
                __stcg(a.ws_down + (static_cast<std::size_t>(g) * M + m) * k_gate_rank + rank * k_rpc + t,
                       round_bf16(s));
            }
        }
    }

    uint32_t target = 0u;
    const bool last_down = barrier_arrive_mono<B>(cnt_down, target);
    if constexpr (PreNormBf16) {
        if (last_down) {
            if (cnt_gate_done) {
                uint32_t gt;
                // Acq-rel ensures all 3 gates completed cnt_down before resetting shared producer counter.
                asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                             : "=r"(gt)
                             : "l"(cnt_gate_done)
                             : "memory");
                if (gt == 2u) {
                    *cnt_prod = 0u;
                    *cnt_gate_done = 0u;
                }
            } else {
                *cnt_prod = 0u;
            }
        }
    }

    if constexpr (!PreNormBf16) {
#pragma unroll
        for (int it = 0; it < k_pf; ++it) {
            const int c = c_base + it * k_l2_grps + grp;
            const std::size_t woff = (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
            uf_pf[it] = l2::ld_stream<l2::Evict::none>(a.w_forget + woff, 0);
            ug_pf[it] = l2::ld_stream<l2::Evict::none>(a.w_gain + woff, 0);
        }
    }

    for (int k = t; k < M * k_cpc; k += k_l2_nt) {
        const int m = k / k_cpc;
        const int dc = k % k_cpc;
        const std::size_t idx = static_cast<std::size_t>(m) * k_h + c_base + dc;
        sh_h[m][dc] = PreNormBf16 ? __ldcg(hg + idx) : hg[idx];
        sh_m[m][dc] = PreNormBf16 ? __ldcg(mg + idx) : mg[idx];
    }

    barrier_wait(cnt_down, target);

    const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
    for (int k = t; k < M * k_gate_rank; k += k_l2_nt) {
        gall[k / k_gate_rank][k % k_gate_rank] = __ldcg(down_src + k);
    }
    __syncthreads();

    float my_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < k_c_iters; ++it) {
        const int dc = it * k_l2_grps + grp;
        const int c = c_base + dc;
        const std::size_t woff = (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
        const uint4 uf = it < k_pf ? uf_pf[it] : l2::ld_stream<l2::Evict::none>(a.w_forget + woff, 0);
        const uint4 ug = it < k_pf ? ug_pf[it] : l2::ld_stream<l2::Evict::none>(a.w_gain + woff, 0);

        const float my_df = dot_gall_reduce8<M>(uf, gall, sub);
        const float my_dg = dot_gall_reduce8<M>(ug, gall, sub);

        if (sub < M) {
            const float gv = (1.0f - tanhf(my_df)) * sh_h[sub][dc] + tanhf(my_dg) * sh_m[sub][dc];
            sh_h[sub][dc] = gv;
            my_sq = fmaf(gv, gv, my_sq);
        }
    }

    my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, 8);
    my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, 16);
    if (lane < M) red[warp * 8 + lane] = my_sq;
    __syncthreads();
    if (t < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < k_l2_nw; ++w) s += red[w * 8 + t];
        __stcg(ws_ss_g + rank * M + t, s);
    }

    (void)barrier_arrive_mono<B>(cnt_ss, target);

    if (t < k_cpc) sh_m[0][t] = __ldg(a.norm_w + static_cast<std::size_t>(g) * k_h + c_base + t);

    barrier_wait(cnt_ss, target);

    if (warp < M) {
        float s = 0.0f;
#pragma unroll
        for (int d = lane; d < B; d += 32) s += __ldcg(ws_ss_g + d * M + warp);
        s = warp_reduce_sum(s);
        if (lane == 0) s_rinv[warp] = rsqrtf(s / k_h + k_eps);
    }
    __syncthreads();

    if constexpr (!FuseRouter) {
        if constexpr (PreNormBf16) pdl_launch_dependents();
    }

    for (int k = t; k < M * k_cpc; k += k_l2_nt) {
        const int m = k / k_cpc;
        const int dc = k % k_cpc;
        const float gv = sh_h[m][dc];
        const std::size_t out_idx = (static_cast<std::size_t>(g) * M + m) * k_h + c_base + dc;
        if (a.out_f32) a.out_f32[out_idx] = gv;
        a.out_bf16[out_idx] = __float2bfloat16_rn(gv * s_rinv[m] * sh_m[0][dc]);
    }

    if constexpr (FuseRouter) {
        (void)barrier_arrive_mono<B>(cnt_xm, target);
        float wf[k_r_rpc][8];
#pragma unroll
        for (int r = 0; r < k_r_rpc; ++r) unpack_bf16x8(wrv[r], wf[r]);
        barrier_wait(cnt_xm, target);
        router_dot_finish<B, M, true>(*rt, rank, wf, red, cnt_rt, s_last, nullptr);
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
        mix_token<Ns, Q, false, false, false, false>(a, static_cast<int>(blockIdx.x), red1, red2, red3);
    } else {
        mix_token<2, 4, false, false, false, false>(b, static_cast<int>(blockIdx.x) - a.m, red1, red2, red3);
    }
}

template <int Cl, int M>
__global__ void __launch_bounds__(k_l2_nt)
router_fast_kernel(RouterL2Args rt, uint32_t* __restrict__ cnt_rt) {
    constexpr int k_rpc = k_experts / Cl;
    static_assert(k_rpc * Cl == k_experts && (k_rpc == 1 || k_rpc == 2 || k_rpc == 4));

    __shared__ float red[k_l2_nw * 32];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int col = t * 8;
    const int e0 = rank * k_rpc;

    uint4 wv[k_rpc];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) {
        wv[r] = l2::ld_stream<l2::Evict::none>(rt.w + static_cast<std::size_t>(e0 + r) * k_h + col, 0);
    }

    pdl_wait_fenced(rt.zero_opaque);

    float wf[k_rpc][8];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) unpack_bf16x8(wv[r], wf[r]);

    router_dot_finish<Cl, M, false>(rt, rank, wf, red, cnt_rt, s_last, nullptr);
}

template <int B, int M>
__global__ void __launch_bounds__(k_l2_nt)
gates_l2_fused_kernel(GateL2Args a, uint32_t* __restrict__ counters) {
    constexpr int k_cpc_pad = (k_h / B) + 1;
    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ float red[k_l2_nw * 32];
    __shared__ float sh_h[M][k_cpc_pad];
    __shared__ float sh_m[M][k_cpc_pad];
    __shared__ float s_rinv[M];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x) % B;
    const int g = static_cast<int>(blockIdx.x) / B;
    uint32_t* cnt_down = counters + gate_counter_base<B>() + 2 * g;
    float* ws_ss_g = a.ws_ss + static_cast<std::size_t>(g) * B * M;

    gates_l2_body<B, M, false, false>(a, g, rank, nullptr, nullptr, ws_ss_g, cnt_down, cnt_down + 1,
                                      nullptr, 0u, nullptr, nullptr, nullptr, nullptr, gall, red,
                                      sh_h, sh_m, s_rinv, s_last);
}

template <int Ns, int Cl, int M>
__global__ void __launch_bounds__(k_l2_nt)
mix_router_kernel(MixKernelArgs ma, RouterL2Args rt, uint32_t* __restrict__ counters) {
    constexpr int k_rpc = k_experts / Cl;
    __shared__ union {
        struct {
            float red1[k_ref_w * block_sum_slots<2>()];
            float red2[k_ref_w * block_sum_slots<Ns + Ns>()];
            float red3[k_ref_w * block_sum_slots<1>()];
        } mix;
        struct {
            float red[k_l2_nw * 32];
            uint32_t s_last;
        } rt;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    uint32_t* cnt_prod = counters + 32;
    uint32_t* cnt_rt = counters + 33;

    if (bid < M) {
        if (t >= k_mix_t) return;
        mix_token<Ns, 1, true, true, true, false>(ma, bid, smem.mix.red1, smem.mix.red2, smem.mix.red3);
        sync_mix<true>();
        if (t == 0) {
            // Release atomic flushes producer b.xm stores to L2 for router consumers.
            asm volatile("atom.add.release.gpu.global.u32 _, [%0], 1;" :: "l"(cnt_prod) : "memory");
        }
        return;
    }

    const int rank = bid - M;
    const int col = t * 8;
    const int e0 = rank * k_rpc;

    uint4 wv[k_rpc];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) {
        wv[r] = l2::ld_stream<l2::Evict::none>(rt.w + static_cast<std::size_t>(e0 + r) * k_h + col, 0);
    }
    float wf[k_rpc][8];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) unpack_bf16x8(wv[r], wf[r]);

    wait_producers(cnt_prod, static_cast<uint32_t>(M));
    router_dot_finish<Cl, M, true>(rt, rank, wf, smem.rt.red, cnt_rt, smem.rt.s_last, cnt_prod);
}

template <int Ns, int Q, int B, int M>
__global__ void __launch_bounds__(k_l2_nt)
mix_pair_gates_kernel(MixKernelArgs ma, MixKernelArgs mb, GateL2Args ga,
                      __nv_bfloat16* __restrict__ ws_norm, uint32_t* __restrict__ counters) {
    constexpr int k_cpc_pad = (k_h / B) + 1;
    __shared__ union {
        struct {
            float red1[k_ref_w * block_sum_slots<2>()];
            float red2[k_ref_w * 32];
            float red3[k_ref_w * k_max_mix_queries];
        } mix;
        struct {
            __align__(16) float gall[M][k_gate_rank];
            float red[k_l2_nw * 32];
            float sh_h[M][k_cpc_pad];
            float sh_m[M][k_cpc_pad];
            float s_rinv[M];
            uint32_t s_last;
        } gate;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const std::size_t slab = static_cast<std::size_t>(M) * k_h;
    uint32_t* cnt_prod = counters + 34;
    uint32_t* cnt_gate_done = counters + 35;

    if (bid < 2 * M) {
        if (t >= k_mix_t) return;
        if (bid < M) {
            const std::size_t h_stride = (Q == 1) ? slab : 2 * slab;
            mix_token<Ns, Q, false, true, false, true>(ma, bid, smem.mix.red1, smem.mix.red2,
                                                       smem.mix.red3, ws_norm, h_stride, Q);
        } else {
            __nv_bfloat16* m_dst = ws_norm + slab;
            const std::size_t m_stride = (Q == 1) ? slab : 2 * slab;
            mix_token<2, 4, false, true, false, true>(mb, bid - M, smem.mix.red1, smem.mix.red2,
                                                      smem.mix.red3, m_dst, m_stride, 3);
        }
        sync_mix<true>();
        if (t == 0) {
            // Release atomic flushes mixf/msgs/ws_norm stores to L2 for gate consumers.
            asm volatile("atom.add.release.gpu.global.u32 _, [%0], 1;" :: "l"(cnt_prod) : "memory");
        }
        return;
    }

    const int cid = bid - 2 * M;
    const int rank = cid % B;
    const int g = cid / B;
    uint32_t* cnt_down = counters + 36 + 2 * g;

    const __nv_bfloat16* xh_g =
        (Q == 1) ? ws_norm : (ws_norm + static_cast<std::size_t>(2 * g) * slab);
    const __nv_bfloat16* xm_g =
        (Q == 1) ? (ws_norm + static_cast<std::size_t>(1 + g) * slab)
                 : (ws_norm + static_cast<std::size_t>(2 * g + 1) * slab);
    float* ws_ss_g = (Q == 1)
                         ? (reinterpret_cast<float*>(ws_norm + 4 * slab) + static_cast<std::size_t>(g) * B * M)
                         : reinterpret_cast<float*>(ws_norm + static_cast<std::size_t>(2 * g) * slab);

    gates_l2_body<B, M, true, false>(ga, g, rank, xh_g, xm_g, ws_ss_g, cnt_down, cnt_down + 1,
                                     cnt_prod, static_cast<uint32_t>(2 * M), cnt_gate_done, nullptr,
                                     nullptr, nullptr, smem.gate.gall, smem.gate.red, smem.gate.sh_h,
                                     smem.gate.sh_m, smem.gate.s_rinv, smem.gate.s_last);
}

template <int Ns, int B, int M>
__global__ void __launch_bounds__(k_l2_nt)
mix_gate_router_kernel(MixKernelArgs ma, GateL2Args ga, RouterL2Args rt,
                       __nv_bfloat16* __restrict__ ws_norm, uint32_t* __restrict__ counters) {
    constexpr int k_cpc_pad = (k_h / B) + 1;
    __shared__ union {
        struct {
            float red1[k_ref_w * block_sum_slots<2>()];
            float red2[k_ref_w * block_sum_slots<Ns + Ns>()];
            float red3[k_ref_w * block_sum_slots<1>()];
        } mix;
        struct {
            __align__(16) float gall[M][k_gate_rank];
            float red[k_l2_nw * 32];
            float sh_h[M][k_cpc_pad];
            float sh_m[M][k_cpc_pad];
            float s_rinv[M];
            uint32_t s_last;
        } gate;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const std::size_t slab = static_cast<std::size_t>(M) * k_h;
    uint32_t* cnt_prod = counters + 42;

    if (bid < M) {
        if (t >= k_mix_t) return;
        mix_token<Ns, 1, true, true, false, true>(ma, bid, smem.mix.red1, smem.mix.red2,
                                                  smem.mix.red3, ws_norm, slab, 1);
        sync_mix<true>();
        if (t == 0) {
            asm volatile("atom.add.release.gpu.global.u32 _, [%0], 1;" :: "l"(cnt_prod) : "memory");
        }
        return;
    }

    if (bid < 2 * M) {
        const int m = bid - M;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int col = t * 8;
        pdl_wait_fenced(ga.zero_opaque);
        const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
        const float4 m0 = *reinterpret_cast<const float4*>(ga.msg + off);
        const float4 m1 = *reinterpret_cast<const float4*>(ga.msg + off + 4);
        const float ss[1] = {sumsq4_fma(m0) + sumsq4_fma(m1)};
        reduce_to_smem<1>(ss, smem.gate.red, warp, lane);
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < k_l2_nw; ++w) s += smem.gate.red[w * 32];
        const float rm = rsqrtf(s / k_h + k_eps);
        __nv_bfloat16* dst = ws_norm + slab + off;
        store_bf16x4(dst, scale4(m0, rm));
        store_bf16x4(dst + 4, scale4(m1, rm));
        __syncthreads();
        if (t == 0) {
            asm volatile("atom.add.release.gpu.global.u32 _, [%0], 1;" :: "l"(cnt_prod) : "memory");
        }
        return;
    }

    const int rank = bid - 2 * M;
    float* ws_ss_g = reinterpret_cast<float*>(ws_norm + 2 * slab);
    gates_l2_body<B, M, true, true>(ga, 0, rank, ws_norm, ws_norm + slab, ws_ss_g, counters + 43,
                                    counters + 44, cnt_prod, static_cast<uint32_t>(2 * M), nullptr,
                                    &rt, counters + 45, counters + 46, smem.gate.gall,
                                    smem.gate.red, smem.gate.sh_h, smem.gate.sh_m,
                                    smem.gate.s_rinv, smem.gate.s_last);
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

GateL2Args make_gate_l2_args(const Gates& args) {
    auto* base = static_cast<uint8_t*>(args.workspace.scratch);
    GateL2Args a{};
    a.h = args.h;
    a.h_shared = args.h_shared;
    a.msg = args.msg;
    a.w_down = static_cast<const __nv_bfloat16*>(args.w_down);
    a.w_forget = static_cast<const __nv_bfloat16*>(args.w_forget);
    a.w_gain = static_cast<const __nv_bfloat16*>(args.w_gain);
    a.norm_w = args.norm_w;
    a.out_bf16 = static_cast<__nv_bfloat16*>(args.out_bf16);
    a.out_f32 = args.out_f32;
    a.ws_down = reinterpret_cast<float*>(base);
    a.ws_ss = reinterpret_cast<float*>(base + gates_down_bytes(args.m));
    a.zero_opaque = 0u;
    return a;
}

RouterL2Args make_router_l2_args(const Router& args) {
    RouterL2Args rt{};
    rt.x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    rt.w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    rt.bias = args.bias;
    rt.idx = args.idx;
    rt.wts = args.wts;
    rt.ws_logits = static_cast<float*>(args.workspace.scratch);
    rt.zero_opaque = 0u;
    return rt;
}

template <int M>
void launch_mix_router_m(int ns, const MixKernelArgs& ma, const RouterL2Args& rt, uint32_t* counters,
                         bool use_pdl, Stream stream) {
    constexpr int k_cl = 32;
    const dim3 grid(static_cast<unsigned>(M + k_cl));
    switch (ns) {
        case 1: launch_dense(mix_router_kernel<1, k_cl, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, rt, counters); break;
        case 2: launch_dense(mix_router_kernel<2, k_cl, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, rt, counters); break;
        case 3: launch_dense(mix_router_kernel<3, k_cl, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, rt, counters); break;
        case 4: launch_dense(mix_router_kernel<4, k_cl, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, rt, counters); break;
        case 5: launch_dense(mix_router_kernel<5, k_cl, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, rt, counters); break;
        case 6: launch_dense(mix_router_kernel<6, k_cl, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, rt, counters); break;
        default: SEPPIA_CHECK(false, "dense::mix_router: invalid nblocks");
    }
}

template <int Ns, int M>
void launch_mix_pair_gates_ns_m(int q, const MixKernelArgs& ma, const MixKernelArgs& mb,
                                const GateL2Args& ga, __nv_bfloat16* ws_norm, uint32_t* counters,
                                bool use_pdl, Stream stream) {
    constexpr int k_b = 32;
    const dim3 grid(static_cast<unsigned>(2 * M + 3 * k_b));
    if (q == 1) {
        launch_dense(mix_pair_gates_kernel<Ns, 1, k_b, M>, grid, k_l2_nt, 0, 1, false, use_pdl,
                     stream, ma, mb, ga, ws_norm, counters);
    } else {
        launch_dense(mix_pair_gates_kernel<Ns, 3, k_b, M>, grid, k_l2_nt, 0, 1, false, use_pdl,
                     stream, ma, mb, ga, ws_norm, counters);
    }
}

template <int M>
void launch_mix_pair_gates_m(int ns, int q, const MixKernelArgs& ma, const MixKernelArgs& mb,
                             const GateL2Args& ga, __nv_bfloat16* ws_norm, uint32_t* counters,
                             bool use_pdl, Stream stream) {
    switch (ns) {
        case 2: launch_mix_pair_gates_ns_m<2, M>(q, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        case 3: launch_mix_pair_gates_ns_m<3, M>(q, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        case 4: launch_mix_pair_gates_ns_m<4, M>(q, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        case 5: launch_mix_pair_gates_ns_m<5, M>(q, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        default: SEPPIA_CHECK(false, "dense::mix_pair_gates: invalid nblocks");
    }
}

template <int M>
void launch_mix_gate_router_m(int ns, const MixKernelArgs& ma, const GateL2Args& ga,
                              const RouterL2Args& rt, __nv_bfloat16* ws_norm, uint32_t* counters,
                              bool use_pdl, Stream stream) {
    constexpr int k_b = 64;
    const dim3 grid(static_cast<unsigned>(2 * M + k_b));
    switch (ns) {
        case 2: launch_dense(mix_gate_router_kernel<2, k_b, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, ga, rt, ws_norm, counters); break;
        case 3: launch_dense(mix_gate_router_kernel<3, k_b, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, ga, rt, ws_norm, counters); break;
        case 4: launch_dense(mix_gate_router_kernel<4, k_b, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, ga, rt, ws_norm, counters); break;
        case 5: launch_dense(mix_gate_router_kernel<5, k_b, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, ga, rt, ws_norm, counters); break;
        case 6: launch_dense(mix_gate_router_kernel<6, k_b, M>, grid, k_l2_nt, 0, 1, false, use_pdl, stream, ma, ga, rt, ws_norm, counters); break;
        default: SEPPIA_CHECK(false, "dense::mix_gate_router: invalid nblocks");
    }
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
    if (warp == 0) {
        float v = lane < 8 ? warp_ss[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) warp_ss[0] = rsqrtf(__fadd_rn(__fmul_rn(v, 1.0f / k_h), k_eps));
    }
    __syncthreads();
    const float total_ss = warp_ss[0];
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

namespace detail {

void launch_router_fast_l2(const Router& args, bool use_pdl, Stream stream) {
    const RouterL2Args rt = make_router_l2_args(args);
    uint32_t* cnt_rt = args.workspace.counters + router_counter_slot<32>();
    auto go = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        launch_dense(router_fast_kernel<32, MM>, dim3(32u), k_l2_nt, 0, 1, false, use_pdl, stream,
                     rt, cnt_rt);
    };
    switch (args.m) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        case 6: go(std::integral_constant<int, 6>{}); break;
        case 7: go(std::integral_constant<int, 7>{}); break;
        case 8: go(std::integral_constant<int, 8>{}); break;
        default: SEPPIA_CHECK(false, "dense::router: m must be in 1..8");
    }
}

void launch_gates_l2_fused(const Gates& args, int l2_b, bool use_pdl, Stream stream) {
    const GateL2Args a = make_gate_l2_args(args);
    uint32_t* counters = args.workspace.counters;
    auto go = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        if (l2_b == 64) {
            launch_dense(gates_l2_fused_kernel<64, MM>, dim3(static_cast<unsigned>(args.num_gates * 64)),
                         k_l2_nt, 0, 1, false, use_pdl, stream, a, counters);
        } else if (l2_b == 32) {
            launch_dense(gates_l2_fused_kernel<32, MM>, dim3(static_cast<unsigned>(args.num_gates * 32)),
                         k_l2_nt, 0, 1, false, use_pdl, stream, a, counters);
        } else {
            launch_dense(gates_l2_fused_kernel<16, MM>, dim3(static_cast<unsigned>(args.num_gates * 16)),
                         k_l2_nt, 0, 1, false, use_pdl, stream, a, counters);
        }
    };
    switch (args.m) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        case 6: go(std::integral_constant<int, 6>{}); break;
        case 7: go(std::integral_constant<int, 7>{}); break;
        case 8: go(std::integral_constant<int, 8>{}); break;
        default: SEPPIA_CHECK(false, "dense::gates: m must be in 1..8");
    }
}

}  // namespace detail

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

void mix_router(const Mix& mix_args, const Router& router_args, const gpu::Facts& facts,
                const gpu::Paths& paths, Stream stream) {
    gpu::GatesRouterPath mode = paths.gates_router;
    if (mode == gpu::GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        mode = gpu::GatesRouterPath::non_coop;
    }
    if (mode == gpu::GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        mode = gpu::GatesRouterPath::non_coop;
    }

    const bool fast_m = (mix_args.m == 1 || mix_args.m == 2 || mix_args.m == 4 || mix_args.m == 8);
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && fast_m &&
        mix_args.m == router_args.m && mix_args.queries_count == 1 &&
        mix_args.out_bf16 != nullptr && mix_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= mix_args.m + 32 &&
        router_args.workspace.scratch != nullptr &&
        router_args.workspace.scratch_bytes >= router_logits_bytes(mix_args.m) &&
        router_args.workspace.counters != nullptr &&
        router_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const RouterL2Args rt = make_router_l2_args(router_args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = router_args.workspace.counters;
    switch (mix_args.m) {
        case 1: launch_mix_router_m<1>(ns, ma, rt, counters, use_pdl, stream); break;
        case 2: launch_mix_router_m<2>(ns, ma, rt, counters, use_pdl, stream); break;
        case 4: launch_mix_router_m<4>(ns, ma, rt, counters, use_pdl, stream); break;
        case 8: launch_mix_router_m<8>(ns, ma, rt, counters, use_pdl, stream); break;
        default: break;
    }
}

void mix_pair_gates(const Mix& primary, const Mix& msg, const Gates& gate_args,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    gpu::GatesRouterPath mode = paths.gates_router;
    if (mode == gpu::GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        mode = gpu::GatesRouterPath::non_coop;
    }
    if (mode == gpu::GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        mode = gpu::GatesRouterPath::non_coop;
    }

    const int m = primary.m;
    const bool fast_m = (m == 1 || m == 2 || m == 4 || m == 8);
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && fast_m &&
        msg.m == m && gate_args.m == m && gate_args.num_gates == 3 &&
        (primary.queries_count == 1 || primary.queries_count == 3) &&
        gate_args.h_shared == (primary.queries_count == 1) &&
        primary.nblocks >= 1 && primary.nblocks <= 4 &&
        msg.nblocks == 1 && msg.queries_count == 4 &&
        primary.out_bf16 == nullptr && msg.out_bf16 == nullptr &&
        primary.out_f32 == gate_args.h && msg.out_f32 == gate_args.msg &&
        facts.sms >= 2 * m + 96 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix_pair(primary, msg, paths, stream);
        gates(gate_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(primary);
    const MixKernelArgs mb = validate_mix_args(msg);
    const GateL2Args ga = make_gate_l2_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const int ns = primary.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    switch (m) {
        case 1: launch_mix_pair_gates_m<1>(ns, primary.queries_count, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        case 2: launch_mix_pair_gates_m<2>(ns, primary.queries_count, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        case 4: launch_mix_pair_gates_m<4>(ns, primary.queries_count, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        case 8: launch_mix_pair_gates_m<8>(ns, primary.queries_count, ma, mb, ga, ws_norm, counters, use_pdl, stream); break;
        default: break;
    }
}

void mix_gate_router(const Mix& mix_args, const Gates& gate_args, const Router& router_args,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    gpu::GatesRouterPath mode = paths.gates_router;
    if (mode == gpu::GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        mode = gpu::GatesRouterPath::non_coop;
    }
    if (mode == gpu::GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        mode = gpu::GatesRouterPath::non_coop;
    }

    const int m = mix_args.m;
    const bool fast_m = (m == 1 || m == 2 || m == 4 || m == 8);
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && fast_m &&
        gate_args.m == m && router_args.m == m && gate_args.num_gates == 1 &&
        mix_args.queries_count == 1 && mix_args.nblocks >= 1 && mix_args.nblocks <= 5 &&
        mix_args.out_bf16 == nullptr && mix_args.out_f32 == gate_args.h &&
        gate_args.out_bf16 != nullptr && gate_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= 2 * m + 64 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        gates(gate_args, facts, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const GateL2Args ga = make_gate_l2_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    RouterL2Args rt = make_router_l2_args(router_args);
    rt.ws_logits = ga.ws_down;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    switch (m) {
        case 1: launch_mix_gate_router_m<1>(ns, ma, ga, rt, ws_norm, counters, use_pdl, stream); break;
        case 2: launch_mix_gate_router_m<2>(ns, ma, ga, rt, ws_norm, counters, use_pdl, stream); break;
        case 4: launch_mix_gate_router_m<4>(ns, ma, ga, rt, ws_norm, counters, use_pdl, stream); break;
        case 8: launch_mix_gate_router_m<8>(ns, ma, ga, rt, ws_norm, counters, use_pdl, stream); break;
        default: break;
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
