#include "kernels/attn/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_od = k_d / k_cs;
constexpr int k_u = 1;
constexpr int k_kw = 8;

__device__ __forceinline__ uint32_t atomic_add_acq_rel(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    return atomicAdd(addr, val);
#endif
}

struct M1Params {
    const float* proj;
    int proj_cols;
    int64_t cap;
    int log_scaling;
    const float* q_scale;
    const float* r_scale;
    const float* rel_proj;
    const float* k_conv;
    const float* v_conv;
    float* conv_k;
    float* conv_v;
    void* k_cache;
    void* v_cache;
    int64_t* kpos;
    const int64_t* pos;
    uint32_t* counters;
    float* part;
    __nv_bfloat16* out;
    uint32_t zero_opaque;
    int cs;
    int use_cluster;
};

struct M1Smem {
    static constexpr int k_rows = k_gqa;
    static constexpr int k_q = 0;
    static constexpr int k_qs = k_q + k_gqa * k_d;
    static constexpr int k_rel = k_qs + k_gqa * k_d;
    static constexpr int k_rs = k_rel + k_gqa * k_rel_dim;
    static constexpr int k_st = k_rs + k_gqa * k_rel_dim;
    static constexpr int k_x = k_st + 3 * 2 * k_d;
    static constexpr int k_w = k_x + 2 * k_d;
    static constexpr int k_dyn = k_w + 2 * k_d * 4;
    static constexpr int k_nkf = k_dyn + 2 * 4;
    static constexpr int k_stage_end = k_nkf + 2 * k_d;

    static constexpr int k_red_o = 0;
    static constexpr int k_red_ml = k_red_o + k_nw * k_gqa * k_d;
    static constexpr int k_merge_end = k_red_ml + k_nw * k_gqa * 2;
    static constexpr int k_union_end = k_stage_end > k_merge_end ? k_stage_end : k_merge_end;

    static constexpr int k_gate = (k_union_end + 3) & ~3;
    static constexpr int k_sink = k_gate + k_rows * k_od;
    static constexpr int k_nkv = (k_sink + k_rows + 3) & ~3;
    static constexpr int k_relp0 = k_nkv + k_d;
    static constexpr int k_nst = k_relp0 + k_rel_dim * 8;
    static constexpr int k_end = k_nst + 3 * 2 * k_d;
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(k_end) * sizeof(float);
};

__device__ __forceinline__ void unpack8_kv(uint4 u, float (&f)[8]) {
    unpack_bf16x8(u, f);
}

__device__ __forceinline__ void unpack8_kv(uint2 u, float (&f)[8]) {
    fp8x::unpack_e4m3x4(u.x, f + 0);
    fp8x::unpack_e4m3x4(u.y, f + 4);
}

template <class KvVec>
struct M1Buf {
    KvVec k[k_u];
    KvVec v[k_u];
    int kp[k_u];
    int dp[k_u];
    float rp[k_u];
};

template <bool Full, bool F8, l2::Evict Evict>
__global__ void __launch_bounds__(k_nt, 2) decode_m1_kernel(const M1Params p) {
    static_assert(Full || !F8);
    using CacheT = std::conditional_t<F8, __nv_fp8_storage_t, __nv_bfloat16>;
    using KvVec = std::conditional_t<F8, uint2, uint4>;
    using L = M1Smem;

    extern __shared__ __align__(16) float sm[];
    auto* s_nkv = reinterpret_cast<__nv_bfloat16(*)[1][k_d]>(sm + L::k_nkv);

    const int g = blockIdx.y;
    const int rank = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int c = lane & 15;
    const int p0 = static_cast<int>(pdl_load_dep_i64(p.pos));
    if (Full && p0 + 1 > p.cap) return;
    const int old_end = Full ? p0 : (p0 < k_window ? p0 : k_window);
    constexpr int k_step = k_kw * 2 * k_u;
    constexpr int k_tile = 2 * k_step;
    const int ntiles = (old_end + k_tile - 1) / k_tile;
    const int cs = p.use_cluster ? p.cs : max(1, min(p.cs, ntiles <= 1 ? 1 : ntiles));
    if (rank >= cs) return;
    const bool owner = (rank == 0);
    const int proj_cols = p.proj_cols;
    auto* const kc = static_cast<CacheT*>(p.k_cache);
    auto* const vc = static_cast<CacheT*>(p.v_cache);

    for (int i = tid; i < k_gqa * k_d / 4; i += k_nt) {
        cp_ca16(sm + L::k_qs + 4 * i, p.q_scale + g * k_gqa * k_d + 4 * i);
    }
    for (int i = tid; i < k_gqa * k_rel_dim / 4; i += k_nt) {
        cp_ca16(sm + L::k_rs + 4 * i, p.r_scale + g * k_gqa * k_rel_dim + 4 * i);
    }
    if (owner) {
        for (int i = tid; i < 2 * k_d; i += k_nt) {
            const int kv = i / k_d;
            const int q = i % k_d;
            const float* w = kv ? p.v_conv : p.k_conv;
            cp_ca16(sm + L::k_w + 4 * i,
                    Full ? (w + (q / (k_d / 4)) * k_conv_c + g * k_d + 4 * (q % (k_d / 4)))
                         : (w + (g * k_d + q) * 4));
        }
        for (int i = tid; i < k_rel_dim * 2; i += k_nt) {
            cp_ca16(sm + L::k_relp0 + 4 * i, p.rel_proj + (i / 2) * k_rel_extent + 4 * (i % 2));
        }
    }

    const int stride = cs * k_tile;
    const int c0 = rank * k_tile;
    const uint64_t kvpol = l2::policy<Evict>();

    auto load_kv = [&](M1Buf<KvVec>& b, int base) {
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int j = base + (warp * k_u + u) * 2 + half;
            b.k[u] = KvVec{};
            b.v[u] = KvVec{};
            b.kp[u] = -1;
            if (j < old_end) {
                const std::size_t off = (static_cast<std::size_t>(j) * k_hkv + g) * k_d + c * 8;
                if constexpr (F8) {
                    b.k[u] = ld_kv8<Evict>(kc + off, kvpol);
                    b.v[u] = ld_kv8<Evict>(vc + off, kvpol);
                } else {
                    b.k[u] = l2::ld_kv<Evict>(kc + off, kvpol);
                    b.v[u] = l2::ld_kv<Evict>(vc + off, kvpol);
                }
                b.kp[u] = Full ? j : static_cast<int>(pdl_load_dep_i64(p.kpos + j));
            }
        }
    };
    auto load_rp = [&](M1Buf<KvVec>& b, int base) {
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int j = base + (warp * k_u + u) * 2 + half;
            b.dp[u] = Full ? (p0 - j) : (1 + ((p0 - 1 - j) & (k_window - 1)));
            b.rp[u] = (j < old_end && b.dp[u] < k_rel_extent)
                          ? __ldg(p.rel_proj + c * k_rel_extent + b.dp[u])
                          : 0.0f;
        }
    };
    auto load_pair = [&](M1Buf<KvVec>& b, int base) {
        load_kv(b, base);
        load_rp(b, base);
    };

    M1Buf<KvVec> buf_a{}, buf_b{};
    if (c0 < old_end) load_kv(buf_a, c0);
    if (c0 + k_step < old_end) load_kv(buf_b, c0 + k_step);
    if (c0 < old_end) load_rp(buf_a, c0);
    if (c0 + k_step < old_end) load_rp(buf_b, c0 + k_step);

    pdl_wait_fenced(p.zero_opaque);

    for (int i = tid; i < k_gqa * k_d / 4; i += k_nt) {
        cp_ca16(sm + L::k_q + 4 * i, p.proj + g * k_gqa * k_d + 4 * i);
    }
    for (int i = tid; i < k_gqa * k_rel_dim / 4; i += k_nt) {
        cp_ca16(sm + L::k_rel + 4 * i, p.proj + k_off_rel + g * k_gqa * k_rel_dim + 4 * i);
    }
#if __CUDA_ARCH__ >= 900
    if (p.use_cluster) {
        for (int i = tid; i < k_gqa * k_od / 4; i += k_nt) {
            const int row = i / (k_od / 4);
            const int part_i = i % (k_od / 4);
            cp_ca16(sm + L::k_gate + 4 * i,
                    p.proj + k_off_gate + (g * k_gqa + row) * k_d + rank * k_od + 4 * part_i);
        }
    }
#endif
    for (int i = tid; i < k_gqa; i += k_nt) {
        cp_ca4(sm + L::k_sink + i, p.proj + k_off_sink + g * k_gqa + i);
    }
    if (owner) {
        for (int i = tid; i < 3 * 2 * k_d / 4; i += k_nt) {
            const int j = i / (2 * k_d / 4);
            const int kv = (i / (k_d / 4)) % 2;
            const int q = i % (k_d / 4);
            cp_ca16(sm + L::k_st + 4 * i, (kv ? p.conv_v : p.conv_k) + j * k_conv_c + g * k_d + 4 * q);
        }
        for (int i = tid; i < 2 * k_d / 4; i += k_nt) {
            const int kv = (i / (k_d / 4)) % 2;
            const int q = i % (k_d / 4);
            cp_ca16(sm + L::k_x + 4 * i, p.proj + (kv ? k_off_v : k_off_k) + g * k_d + 4 * q);
        }
        if constexpr (Full) {
            for (int i = tid; i < 2; i += k_nt) {
                cp_ca16(sm + L::k_dyn + 4 * i, p.proj + (i ? k_off_vdyn : k_off_kdyn) + g * 4);
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    if (warp < 2 * k_gqa) {
        const int i = warp % k_gqa;
        const float tau = log_scale_tau(p0, p.log_scaling != 0);
        if (warp < k_gqa) {
            auto* qa = reinterpret_cast<float4*>(sm + L::k_q + i * k_d) + lane;
            float x[4];
            q_post(x, *qa, reinterpret_cast<const float4*>(sm + L::k_qs + i * k_d)[lane], tau,
                   p.log_scaling != 0);
            *qa = make_float4(x[0] * k_q_scale, x[1] * k_q_scale, x[2] * k_q_scale, x[3] * k_q_scale);
        } else {
            float* ra = sm + L::k_rel + i * k_rel_dim + c;
            const float y = rel_post(*ra * sm[L::k_rs + i * k_rel_dim + c], tau, p.log_scaling != 0);
            __syncwarp();
            if (half == 0) *ra = y;
        }
    } else if (owner) {
        const int kv = warp - 2 * k_gqa;
        const float* const st_s = sm + L::k_st;
        const float* const x_s = sm + L::k_x;
        const float* const w_s = sm + L::k_w;
        const float* const dyn_s = sm + L::k_dyn;
        float* const nst_s = sm + L::k_nst;
        float yf[4];
        // Explicit __fadd_rn / __fmul_rn prevents FMA contraction so conv matches PyTorch bit-for-bit.
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int ch = 4 * lane + e;
            float tap[4];
            tap[0] = st_s[(0 * 2 + kv) * k_d + ch];
            tap[1] = st_s[(1 * 2 + kv) * k_d + ch];
            tap[2] = st_s[(2 * 2 + kv) * k_d + ch];
            tap[3] = x_s[kv * k_d + ch];
            float y;
            if constexpr (Full) {
                float o = 0.0f;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    o = __fadd_rn(o, __fmul_rn(__fadd_rn(w_s[(kv * 4 + lag) * k_d + ch],
                                                         dyn_s[kv * 4 + lag]),
                                               tap[3 - lag]));
                }
                y = __fmul_rn(__fadd_rn(o, tap[3]), k_inv_3);
            } else {
                const float* wc = w_s + (kv * k_d + ch) * 4;
                float o = __fmul_rn(wc[0], tap[0]);
#pragma unroll
                for (int j = 1; j < 4; ++j) o = __fadd_rn(o, __fmul_rn(wc[j], tap[j]));
                y = __fmul_rn(__fadd_rn(o, tap[3]), k_inv_sqrt5);
            }
            yf[e] = round_bf16(y);
            nst_s[(0 * 2 + kv) * k_d + ch] = tap[1];
            nst_s[(1 * 2 + kv) * k_d + ch] = tap[2];
            nst_s[(2 * 2 + kv) * k_d + ch] = tap[3];
        }
        const float ss = warp_reduce_sum(yf[0] * yf[0] + yf[1] * yf[1] + yf[2] * yf[2] + yf[3] * yf[3]);
        const float f = kv_norm_factor(ss, kv == 1);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            yf[e] *= f;
            if constexpr (F8) yf[e] = fp8x::e4m3_round(round_bf16(yf[e]));
        }
        reinterpret_cast<uint2*>(&s_nkv[kv][0][0])[lane] =
            make_uint2(pack_bf16x2(yf[0], yf[1]), pack_bf16x2(yf[2], yf[3]));
    }
    __syncthreads();

    float qv[k_gqa][8];
    float relv[k_gqa];
#pragma unroll
    for (int i = 0; i < k_gqa; ++i) {
        const auto* qa = reinterpret_cast<const float4*>(sm + L::k_q + i * k_d + c * 8);
        const float4 a0 = qa[0];
        const float4 a1 = qa[1];
        qv[i][0] = a0.x; qv[i][1] = a0.y; qv[i][2] = a0.z; qv[i][3] = a0.w;
        qv[i][4] = a1.x; qv[i][5] = a1.y; qv[i][6] = a1.z; qv[i][7] = a1.w;
        relv[i] = sm[L::k_rel + i * k_rel_dim + c];
    }

    float mrun[k_gqa];
    float lrun[k_gqa];
    float acc[k_gqa][8];
#pragma unroll
    for (int i = 0; i < k_gqa; ++i) {
        mrun[i] = k_neg_init;
        lrun[i] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
    }

    auto compute = [&](const auto& b, bool is_new) {
        float s[k_u][k_gqa];
        bool valid[k_u];
        bool need[k_u];
        int dist[k_u];
        bool any_need = false;
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int kp = b.kp[u];
            const int d = p0 - kp;
            const bool ok = kp >= 0 && d >= 0 && (is_new || (kp < p0 && (Full || d < k_window)));
            valid[u] = ok;
            need[u] = ok && d < k_rel_extent;
            dist[u] = d;
            any_need |= need[u];
            float kf[8];
            unpack8_kv(b.k[u], kf);
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                float t = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) t = fmaf(qv[i][e], kf[e], t);
                s[u][i] = half_warp_reduce_sum(t);
            }
        }
        if (__any_sync(0xFFFFFFFFu, any_need)) {
#pragma unroll
            for (int u = 0; u < k_u; ++u) {
                float rp = b.rp[u];
                if (need[u] && dist[u] != b.dp[u]) {
                    rp = is_new ? sm[L::k_relp0 + c * 8 + dist[u]]
                                : __ldg(p.rel_proj + c * k_rel_extent + dist[u]);
                }
#pragma unroll
                for (int i = 0; i < k_gqa; ++i) {
                    const float bias = half_warp_reduce_sum(relv[i] * rp);
                    if (need[u]) s[u][i] = fmaf(round_bf16(bias), k_log2e, s[u][i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            float mx = mrun[i];
#pragma unroll
            for (int u = 0; u < k_u; ++u) {
                if (!valid[u]) s[u][i] = -INFINITY;
                mx = fmaxf(mx, s[u][i]);
            }
            const float sc = exp2f(mrun[i] - mx);
            mrun[i] = mx;
            lrun[i] *= sc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][e] *= sc;
        }
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            float vf[8];
            using VecT = std::decay_t<decltype(b.v[0])>;
            unpack8_kv(valid[u] ? b.v[u] : VecT{}, vf);
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                const float pu = exp2f(s[u][i] - mrun[i]);
                lrun[i] += pu;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e]);
            }
        }
    };

    if (owner && warp == 0) {
        M1Buf<uint4> own{};
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int m2 = u * 2 + half;
            own.k[u] = make_uint4(0u, 0u, 0u, 0u);
            own.v[u] = make_uint4(0u, 0u, 0u, 0u);
            own.kp[u] = -1;
            own.dp[u] = -1;
            own.rp[u] = 0.0f;
            if (m2 == 0) {
                own.k[u] = *reinterpret_cast<const uint4*>(&s_nkv[0][0][c * 8]);
                own.v[u] = *reinterpret_cast<const uint4*>(&s_nkv[1][0][c * 8]);
                own.kp[u] = p0;
            }
        }
        compute(own, true);
    }

    for (int base = c0; base < old_end; base += stride) {
        compute(buf_a, false);
        if (base + stride < old_end) load_pair(buf_a, base + stride);
        if (base + k_step < old_end) {
            compute(buf_b, false);
            if (base + stride + k_step < old_end) load_pair(buf_b, base + stride + k_step);
        }
    }

#pragma unroll
    for (int i = 0; i < k_gqa; ++i) {
        const float mo = __shfl_xor_sync(0xFFFFFFFFu, mrun[i], 16);
        const float lo = __shfl_xor_sync(0xFFFFFFFFu, lrun[i], 16);
        const float mx = fmaxf(mrun[i], mo);
        const float f1 = exp2f(mrun[i] - mx);
        const float f2 = exp2f(mo - mx);
        lrun[i] = lrun[i] * f1 + lo * f2;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc[i][e] = acc[i][e] * f1 + __shfl_xor_sync(0xFFFFFFFFu, acc[i][e], 16) * f2;
        }
        mrun[i] = mx;
    }

    float* red_o = sm + L::k_red_o;
    float* red_ml = sm + L::k_red_ml;
    __syncthreads();
    if (half == 0) {
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            auto* dst = reinterpret_cast<float4*>(red_o + (warp * k_gqa + i) * k_d + c * 8);
            dst[0] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            dst[1] = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            if (c == 0) {
                red_ml[(warp * k_gqa + i) * 2 + 0] = mrun[i];
                red_ml[(warp * k_gqa + i) * 2 + 1] = lrun[i];
            }
        }
    }
    __syncthreads();

    auto owner_writes = [&]() {
        for (int idx = tid; idx < 2 * 16; idx += k_nt) {
            const int kv = idx / 16;
            const int c8 = idx % 16;
            const int row = Full ? p0 : (p0 & (k_window - 1));
            const uint4 u = reinterpret_cast<const uint4*>(&s_nkv[kv][0][0])[c8];
            CacheT* const dst = (kv ? vc : kc) + (static_cast<std::size_t>(row) * k_hkv + g) * k_d;
            if constexpr (F8) {
                float f[8];
                unpack_bf16x8(u, f);
                reinterpret_cast<uint2*>(dst)[c8] = make_uint2(
                    fp8x::f32x4_to_e4m3x4(f[0], f[1], f[2], f[3]),
                    fp8x::f32x4_to_e4m3x4(f[4], f[5], f[6], f[7]));
            } else {
                reinterpret_cast<uint4*>(dst)[c8] = u;
            }
        }
        for (int idx = tid; idx < 3 * 2 * k_d; idx += k_nt) {
            const int i = idx / (2 * k_d);
            const int kv = (idx / k_d) % 2;
            const int ch = idx % k_d;
            (kv ? p.conv_v : p.conv_k)[i * k_conv_c + g * k_d + ch] = sm[L::k_nst + idx];
        }
        if (!Full && g == 0 && tid == 0) p.kpos[p0 & (k_window - 1)] = p0;
    };

    if (cs == 1) {
        for (int idx = tid; idx < k_gqa * (k_d / 4); idx += k_nt) {
            const int row = idx / (k_d / 4);
            const int d4 = idx % (k_d / 4);
            const float sink = sm[L::k_sink + row] * k_log2e;
            float mx = sink;
#pragma unroll
            for (int k = 0; k < k_kw; ++k) mx = fmaxf(mx, red_ml[(k * k_gqa + row) * 2]);
            float l = exp2f(sink - mx);
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int k = 0; k < k_kw; ++k) {
                const int w = k * k_gqa + row;
                const float f = exp2f(red_ml[w * 2] - mx);
                l += red_ml[w * 2 + 1] * f;
                const float4 a = reinterpret_cast<const float4*>(red_o + w * k_d)[d4];
                o.x += a.x * f; o.y += a.y * f; o.z += a.z * f; o.w += a.w * f;
            }
            const float inv_l = 1.0f / l;
            const int hq = g * k_gqa + row;
            const float4 gl = __ldcg(reinterpret_cast<const float4*>(
                p.proj + k_off_gate + hq * k_d + 4 * d4));
            const float y0 = round_bf16(o.x * inv_l) * (1.0f / (1.0f + expf(-gl.x)));
            const float y1 = round_bf16(o.y * inv_l) * (1.0f / (1.0f + expf(-gl.y)));
            const float y2 = round_bf16(o.z * inv_l) * (1.0f / (1.0f + expf(-gl.z)));
            const float y3 = round_bf16(o.w * inv_l) * (1.0f / (1.0f + expf(-gl.w)));
            reinterpret_cast<uint2*>(p.out + hq * k_d)[d4] =
                make_uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));
        }
        owner_writes();
        pdl_launch_dependents();
        return;
    }

    float* part = p.part + static_cast<std::size_t>(g * cs + rank) * k_gqa * k_pstr;
    for (int idx = tid; idx < k_gqa * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        float mx = k_neg_init;
#pragma unroll
        for (int k = 0; k < k_kw; ++k) mx = fmaxf(mx, red_ml[(k * k_gqa + row) * 2]);
        float l = 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < k_kw; ++k) {
            const int w = k * k_gqa + row;
            const float f = exp2f(red_ml[w * 2] - mx);
            l += red_ml[w * 2 + 1] * f;
            const float4 a = reinterpret_cast<const float4*>(red_o + w * k_d)[d4];
            o.x += a.x * f; o.y += a.y * f; o.z += a.z * f; o.w += a.w * f;
        }
        __stcg(reinterpret_cast<float4*>(part + row * k_pstr) + d4, o);
        if (d4 == 0) __stcg(reinterpret_cast<float2*>(part + row * k_pstr + k_d), make_float2(mx, l));
    }

#if __CUDA_ARCH__ >= 900
    if (p.use_cluster) {
        asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (tid < k_gqa * k_od) {
            const int row = tid / k_od;
            const int dim = rank * k_od + tid % k_od;
            const float* src = p.part + static_cast<std::size_t>(g * cs) * k_gqa * k_pstr + row * k_pstr;
            float2 ml[k_cs];
            float ov[k_cs];
#pragma unroll
            for (int q = 0; q < k_cs; ++q) {
                ml[q] = __ldcg(reinterpret_cast<const float2*>(src + q * k_gqa * k_pstr + k_d));
                ov[q] = __ldcg(src + q * k_gqa * k_pstr + dim);
            }
            const float sink = sm[L::k_sink + row] * k_log2e;
            float mx = sink;
#pragma unroll
            for (int q = 0; q < k_cs; ++q) mx = fmaxf(mx, ml[q].x);
            float l = exp2f(sink - mx);
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < k_cs; ++q) {
                const float f = exp2f(ml[q].x - mx);
                l += ml[q].y * f;
                a += ov[q] * f;
            }
            const float gate = 1.0f / (1.0f + expf(-sm[L::k_gate + tid]));
            p.out[(g * k_gqa + row) * k_d + dim] = __float2bfloat16_rn(round_bf16(a / l) * gate);
        }
        if (owner) owner_writes();
        pdl_launch_dependents();
        return;
    }
#endif

    __shared__ uint32_t s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomic_add_acq_rel(p.counters + 1 + g, 1u) == static_cast<uint32_t>(cs - 1)) ? 1u : 0u;
    __syncthreads();
    if (!s_last) {
        if (owner) owner_writes();
        return;
    }
    if (tid == 0) p.counters[1 + g] = 0u;

    float* const w_merge = red_ml;
    if (tid < k_gqa) {
        const int row = tid;
        const float* const src = p.part + static_cast<std::size_t>(g * cs) * k_gqa * k_pstr + row * k_pstr;
        const float sink = sm[L::k_sink + row] * k_log2e;
        float mx = sink;
        for (int q = 0; q < cs; ++q) mx = fmaxf(mx, __ldcg(src + q * k_gqa * k_pstr + k_d));
        float l = exp2f(sink - mx);
        float* const wr = w_merge + row * k_cs;
        for (int q = 0; q < cs; ++q) {
            const float2 ql = __ldcg(reinterpret_cast<const float2*>(src + q * k_gqa * k_pstr + k_d));
            const float f = exp2f(ql.x - mx);
            wr[q] = f;
            l += ql.y * f;
        }
        const float inv_l = 1.0f / l;
        for (int q = 0; q < cs; ++q) wr[q] *= inv_l;
    }
    __syncthreads();

    if (tid < k_gqa * (k_d / 4)) {
        const int row = tid / (k_d / 4);
        const int d4 = tid % (k_d / 4);
        const float* const wr = w_merge + row * k_cs;
        const float* const src = p.part + static_cast<std::size_t>(g * cs) * k_gqa * k_pstr + row * k_pstr;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int q = 0; q < cs; ++q) {
            const float f = wr[q];
            const float4 a = __ldcg(reinterpret_cast<const float4*>(src + q * k_gqa * k_pstr) + d4);
            o.x = fmaf(a.x, f, o.x);
            o.y = fmaf(a.y, f, o.y);
            o.z = fmaf(a.z, f, o.z);
            o.w = fmaf(a.w, f, o.w);
        }
        const int hq = g * k_gqa + row;
        const float4 gl = __ldcg(reinterpret_cast<const float4*>(
            p.proj + k_off_gate + hq * k_d + 4 * d4));
        const float y0 = round_bf16(o.x) * (1.0f / (1.0f + expf(-gl.x)));
        const float y1 = round_bf16(o.y) * (1.0f / (1.0f + expf(-gl.y)));
        const float y2 = round_bf16(o.z) * (1.0f / (1.0f + expf(-gl.z)));
        const float y3 = round_bf16(o.w) * (1.0f / (1.0f + expf(-gl.w)));
        reinterpret_cast<uint2*>(p.out + hq * k_d)[d4] =
            make_uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));
    }
    pdl_launch_dependents();
    if (owner) owner_writes();
    (void)proj_cols;
}

template <bool Full, bool F8, l2::Evict Evict>
void launch_m1(const M1Params& p, bool use_cluster, bool use_pdl, cudaStream_t stream) {
    auto fn = decode_m1_kernel<Full, F8, Evict>;
    static bool smem_attr_set = false;
    static bool cluster_attr_set = false;
    if (!smem_attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(M1Smem::k_bytes)));
        smem_attr_set = true;
    }
    if (use_cluster && !cluster_attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        cluster_attr_set = true;
    }
    cudaLaunchAttribute attrs[2]{};
    const cudaLaunchConfig_t cfg =
        make_attn_launch_config(M1Smem::k_bytes, stream, attrs, p.cs, use_cluster, use_pdl);
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, p));
}

}  // namespace

void decode_m1(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const bool full = (args.window == 0);
    const bool fp8 = (args.format == kv::Format::fp8);
    const bool use_cluster = (paths.attn == gpu::AttnPath::cluster_reduce) && facts.has_clusters;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;

    M1Params p{};
    p.proj = args.proj;
    p.proj_cols = full ? k_proj_cols_full : k_proj_cols_sliding;
    p.cap = args.cache_rows;
    p.log_scaling = args.log_scaling ? 1 : 0;
    p.q_scale = args.q_scale;
    p.r_scale = args.r_scale;
    p.rel_proj = args.rel_proj;
    p.k_conv = args.k_conv;
    p.v_conv = args.v_conv;
    p.conv_k = args.conv_k_state;
    p.conv_v = args.conv_v_state;
    p.k_cache = args.k_cache;
    p.v_cache = args.v_cache;
    p.kpos = full ? nullptr : args.kpos;
    p.pos = args.pos;
    p.counters = args.workspace.counters;
    p.part = static_cast<float*>(args.workspace.scratch);
    p.out = static_cast<__nv_bfloat16*>(args.out);
    p.zero_opaque = 0u;
    p.cs = use_cluster ? k_cs : std::max(1, std::min(k_cs, facts.sms > 0 ? (facts.sms * 2 / k_hkv) : k_cs));
    p.use_cluster = use_cluster ? 1 : 0;

    auto dispatch = [&](auto full_c, auto fp8_c) {
        constexpr bool k_full = decltype(full_c)::value;
        constexpr bool k_fp8 = decltype(fp8_c)::value;
        if (use_l2) {
            launch_m1<k_full, k_fp8, l2::Evict::first>(p, use_cluster, use_pdl, stream);
        } else {
            launch_m1<k_full, k_fp8, l2::Evict::none>(p, use_cluster, use_pdl, stream);
        }
    };

    if (full) {
        if (fp8) dispatch(std::true_type{}, std::true_type{});
        else dispatch(std::true_type{}, std::false_type{});
    } else {
        launch_m1<false, false, l2::Evict::none>(p, use_cluster, use_pdl, stream);
    }
}

}  // namespace seppia::kernels::attn::detail
