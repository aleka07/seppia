#include "kernels/attn/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_dch = k_d / 8;
constexpr int k_bk = k_prefill_key_tile;
constexpr int k_br = k_prefill_block_rows;
constexpr float k_p_scale = 32768.0f;
constexpr float k_p_unscale = 1.0f / 32768.0f;
constexpr int k_bias_w = k_bk + 8;
constexpr int k_bias_ch = k_bias_w / 8;

struct PrefillSmem {
    uint16_t k[2][k_bk * k_d];
    uint16_t v[2][k_bk * k_d];
    uint16_t bias[k_nw][16][k_bias_w];
    int kpos[2][k_bk];
    int4 bounds[k_prefill_max_tiles];
    int list[k_prefill_max_tiles];
    int nlist;
};

__device__ __forceinline__ int bias_window(int qpos, int kmax) {
    return min(max((qpos - kmax) & ~7, 0), k_rel_extent - k_bias_w);
}

__device__ __forceinline__ uint32_t bf16x2_to_half2(uint32_t u) {
    return pack_f16x2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
}

template <bool Fp8>
struct KvTileRegs {
    static constexpr int k_n = Fp8 ? 2 : 4;
    uint4 k[k_n];
    uint4 v[k_n];
    int kp;
};

template <bool Fp8, bool Explicit>
__device__ __forceinline__ void load_prefill_tile(const Prefill& p, int g, int j0,
                                                  KvTileRegs<Fp8>& r) {
    const int tid = threadIdx.x;
    if constexpr (Fp8) {
        const auto* k_ptr = static_cast<const uint8_t*>(p.k);
        const auto* v_ptr = static_cast<const uint8_t*>(p.v);
#pragma unroll
        for (int i = 0; i < KvTileRegs<Fp8>::k_n; ++i) {
            const int id = tid + i * k_nt;
            const int row = id >> 3;
            const int c = id & 7;
            const int j = j0 + row;
            if (j < p.kv_len) {
                const std::size_t off = static_cast<std::size_t>(j) * k_conv_c + g * k_d + c * 16;
                r.k[i] = __ldg(reinterpret_cast<const uint4*>(k_ptr + off));
                r.v[i] = __ldg(reinterpret_cast<const uint4*>(v_ptr + off));
            } else {
                r.k[i] = make_uint4(0u, 0u, 0u, 0u);
                r.v[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        const auto* k_ptr = static_cast<const uint16_t*>(p.k);
        const auto* v_ptr = static_cast<const uint16_t*>(p.v);
#pragma unroll
        for (int i = 0; i < KvTileRegs<Fp8>::k_n; ++i) {
            const int id = tid + i * k_nt;
            const int row = id >> 4;
            const int c = id & 15;
            const int j = j0 + row;
            if (j < p.kv_len) {
                const std::size_t off = static_cast<std::size_t>(j) * k_conv_c + g * k_d + c * 8;
                r.k[i] = __ldg(reinterpret_cast<const uint4*>(k_ptr + off));
                r.v[i] = __ldg(reinterpret_cast<const uint4*>(v_ptr + off));
            } else {
                r.k[i] = make_uint4(0u, 0u, 0u, 0u);
                r.v[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    if constexpr (Explicit) {
        if (tid < k_bk) r.kp = __ldg(p.kpos + j0 + tid);
    }
}

template <bool Fp8, bool Explicit>
__device__ __forceinline__ void store_prefill_tile(PrefillSmem& s, int buf,
                                                   const KvTileRegs<Fp8>& r) {
    const int tid = threadIdx.x;
    if constexpr (Fp8) {
#pragma unroll
        for (int i = 0; i < KvTileRegs<Fp8>::k_n; ++i) {
            const int id = tid + i * k_nt;
            const int row = id >> 3;
            const int c = id & 7;
            const uint32_t kw[4] = {r.k[i].x, r.k[i].y, r.k[i].z, r.k[i].w};
            const uint32_t vw[4] = {r.v[i].x, r.v[i].y, r.v[i].z, r.v[i].w};
            uint4 k0, k1, v0, v1;
            k0.x = fp8x::e4m3x2_to_bf16x2(kw[0] & 0xFFFFu);
            k0.y = fp8x::e4m3x2_to_bf16x2(kw[0] >> 16);
            k0.z = fp8x::e4m3x2_to_bf16x2(kw[1] & 0xFFFFu);
            k0.w = fp8x::e4m3x2_to_bf16x2(kw[1] >> 16);
            k1.x = fp8x::e4m3x2_to_bf16x2(kw[2] & 0xFFFFu);
            k1.y = fp8x::e4m3x2_to_bf16x2(kw[2] >> 16);
            k1.z = fp8x::e4m3x2_to_bf16x2(kw[3] & 0xFFFFu);
            k1.w = fp8x::e4m3x2_to_bf16x2(kw[3] >> 16);
            v0.x = fp8x::e4m3x2_to_f16x2(vw[0] & 0xFFFFu);
            v0.y = fp8x::e4m3x2_to_f16x2(vw[0] >> 16);
            v0.z = fp8x::e4m3x2_to_f16x2(vw[1] & 0xFFFFu);
            v0.w = fp8x::e4m3x2_to_f16x2(vw[1] >> 16);
            v1.x = fp8x::e4m3x2_to_f16x2(vw[2] & 0xFFFFu);
            v1.y = fp8x::e4m3x2_to_f16x2(vw[2] >> 16);
            v1.z = fp8x::e4m3x2_to_f16x2(vw[3] & 0xFFFFu);
            v1.w = fp8x::e4m3x2_to_f16x2(vw[3] >> 16);
            *reinterpret_cast<uint4*>(&s.k[buf][swizzle_chunk<k_dch>(row, 2 * c)]) = k0;
            *reinterpret_cast<uint4*>(&s.k[buf][swizzle_chunk<k_dch>(row, 2 * c + 1)]) = k1;
            *reinterpret_cast<uint4*>(&s.v[buf][swizzle_chunk<k_dch>(row, 2 * c)]) = v0;
            *reinterpret_cast<uint4*>(&s.v[buf][swizzle_chunk<k_dch>(row, 2 * c + 1)]) = v1;
        }
    } else {
#pragma unroll
        for (int i = 0; i < KvTileRegs<Fp8>::k_n; ++i) {
            const int id = tid + i * k_nt;
            const int row = id >> 4;
            const int c = id & 15;
            *reinterpret_cast<uint4*>(&s.k[buf][swizzle_chunk<k_dch>(row, c)]) = r.k[i];
            const uint4 v = make_uint4(bf16x2_to_half2(r.v[i].x), bf16x2_to_half2(r.v[i].y),
                                       bf16x2_to_half2(r.v[i].z), bf16x2_to_half2(r.v[i].w));
            *reinterpret_cast<uint4*>(&s.v[buf][swizzle_chunk<k_dch>(row, c)]) = v;
        }
    }
    if constexpr (Explicit) {
        if (tid < k_bk) s.kpos[buf][tid] = r.kp;
    }
}

template <bool Fp8, bool Explicit>
__global__ void __launch_bounds__(k_nt, 1) prefill_attn_kernel(const Prefill p) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto& s = *reinterpret_cast<PrefillSmem*>(smem_raw);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = blockIdx.y;
    const int rows = k_gqa * p.tokens;
    const int r0 = (gridDim.x - 1 - blockIdx.x) * k_br;

    {
        uint16_t* stage = &s.k[0][0];
        const auto* q_ptr = static_cast<const uint16_t*>(p.q);
#pragma unroll
        for (int i = 0; i < (k_br * k_dch) / k_nt; ++i) {
            const int id = tid + i * k_nt;
            const int r = id >> 4;
            const int c = id & 15;
            const int row_idx = min(r0 + r, rows - 1);
            const int t = row_idx / k_gqa;
            const int h = g * k_gqa + (row_idx % k_gqa);
            cp_async16(stage + swizzle_chunk<k_dch>(r, c),
                       q_ptr + (static_cast<std::size_t>(t) * k_hq + h) * k_d + c * 8);
        }
        cp_async_commit();
    }

    int qpos[2];
    const uint16_t* relp[2];
    const auto* rel_ptr = static_cast<const uint16_t*>(p.rel);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_idx = min(r0 + warp * 16 + (lane >> 2) + r * 8, rows - 1);
        const int t = row_idx / k_gqa;
        const int h = g * k_gqa + (row_idx % k_gqa);
        qpos[r] = p.pos0 + t;
        relp[r] = rel_ptr + (static_cast<std::size_t>(t) * k_hq + h) * k_rel_extent;
    }
    const int qmin = p.pos0 + r0 / k_gqa;
    const int qmax = p.pos0 + min(r0 + k_br - 1, rows - 1) / k_gqa;

    int first = 0;
    int ntiles = 0;
    if constexpr (Explicit) {
        const auto* bounds = static_cast<const int4*>(p.bounds);
        const int total = (p.kv_len + k_bk - 1) / k_bk;
        if (tid < total) s.bounds[tid] = bounds[tid];
        __syncthreads();
        if (tid == 0) {
            int n = 0;
            for (int i = 0; i < total; ++i) {
                const int4 b = s.bounds[i];
                const bool reach = (b.w != 0) && (qmax - b.x >= 0) &&
                                   (p.window == 0 || qmin - b.y < p.window);
                if (reach) s.list[n++] = i;
            }
            s.nlist = n;
        }
    } else {
        const int lo = p.window ? max(0, qmin - p.window + 1) : 0;
        const int hi = min(qmax, p.kv_len - 1);
        first = lo / k_bk;
        ntiles = hi >= lo ? (hi / k_bk - first + 1) : 0;
    }
    cp_async_wait<0>();
    __syncthreads();
    if constexpr (Explicit) ntiles = s.nlist;

    uint32_t qf[k_dch / 2][4];
#pragma unroll
    for (int kk = 0; kk < k_dch / 2; ++kk) {
        ldmatrix_x4(qf[kk], &s.k[0][0] + swizzle_chunk<k_dch>(warp * 16 + (lane & 15),
                                                              kk * 2 + (lane >> 4)));
    }
    __syncthreads();

    auto tile_at = [&](int i) { return Explicit ? s.list[i] : (first + i); };
    auto tile_span = [&](int kt, int& kmin, int& kmax, bool& allv) {
        if constexpr (Explicit) {
            const int4 b = s.bounds[kt];
            kmin = b.x;
            kmax = b.y;
            allv = (b.z != 0);
        } else {
            kmin = kt * k_bk;
            kmax = min(kt * k_bk + k_bk - 1, p.kv_len - 1);
            allv = (kt * k_bk + k_bk <= p.kv_len);
        }
    };
    auto bias_staged = [&](int kmin, int kmax) {
        return (qmin - kmax < k_rel_extent) && (kmax - kmin < k_bk);
    };
    auto stage_bias = [&](int kt) {
        int kmin, kmax;
        bool allv;
        tile_span(kt, kmin, kmax, allv);
        if (!bias_staged(kmin, kmax)) return;
        for (int j = lane; j < 16 * k_bias_ch; j += 32) {
            const int rr = j / k_bias_ch;
            const int c = j - rr * k_bias_ch;
            const int row_idx = min(r0 + warp * 16 + rr, rows - 1);
            const int t = row_idx / k_gqa;
            const int h = g * k_gqa + (row_idx % k_gqa);
            cp_async16(&s.bias[warp][rr][c * 8],
                       rel_ptr + (static_cast<std::size_t>(t) * k_hq + h) * k_rel_extent +
                           bias_window(p.pos0 + t, kmax) + c * 8);
        }
        cp_async_commit();
    };

    float o[k_d / 8][4];
#pragma unroll
    for (int i = 0; i < k_d / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    KvTileRegs<Fp8> regs{};
    if (ntiles > 0) {
        load_prefill_tile<Fp8, Explicit>(p, g, tile_at(0) * k_bk, regs);
        store_prefill_tile<Fp8, Explicit>(s, 0, regs);
        stage_bias(tile_at(0));
    }
    __syncthreads();

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int kt = tile_at(i);
        const int buf = i & 1;
        if (i + 1 < ntiles) load_prefill_tile<Fp8, Explicit>(p, g, tile_at(i + 1) * k_bk, regs);

        int kmin, kmax;
        bool allv;
        tile_span(kt, kmin, kmax, allv);
        const int dmin = qmin - kmax;
        const int dmax = qmax - kmin;
        const bool need_mask = !(allv && dmin >= 0 && (p.window == 0 || dmax < p.window));
        const bool need_bias = dmin < k_rel_extent;

        float sc[k_bk / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_bk / 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        const uint16_t* ks = s.k[buf];
#pragma unroll
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t b[k_bk / 16][4];
#pragma unroll
            for (int np = 0; np < k_bk / 16; ++np) {
                ldmatrix_x4(b[np], ks + swizzle_chunk<k_dch>(np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                             kk * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int np = 0; np < k_bk / 16; ++np) {
                mma_m16n8k16_bf16(sc[2 * np], qf[kk], b[np][0], b[np][1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qf[kk], b[np][2], b[np][3]);
            }
        }
        if (i + 1 < ntiles) store_prefill_tile<Fp8, Explicit>(s, buf ^ 1, regs);

        const bool staged = need_bias && bias_staged(kmin, kmax);
        int ws[2] = {0, 0};
        if (staged) {
            ws[0] = bias_window(qpos[0], kmax);
            ws[1] = bias_window(qpos[1], kmax);
            cp_async_wait<0>();
            __syncwarp();
        }
        const uint16_t* sb[2] = {&s.bias[warp][lane >> 2][0], &s.bias[warp][(lane >> 2) + 8][0]};
        float rmax[2] = {m[0], m[1]};
#pragma unroll
        for (int nt = 0; nt < k_bk / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1;
                const int jl = nt * 8 + (lane & 3) * 2 + (e & 1);
                float x = sc[nt][e] * k_rsqrt_d;
                if (need_mask || need_bias) {
                    const int kp = Explicit ? s.kpos[buf][jl] : (kt * k_bk + jl);
                    const int d = qpos[r] - kp;
                    const bool ok = kp >= 0 && d >= 0 && (p.window == 0 || d < p.window) &&
                                    (Explicit || kp < p.kv_len);
                    if (need_bias && ok && d < k_rel_extent) {
                        x += bf16_bits_to_f32(staged ? sb[r][d - ws[r]] : __ldg(relp[r] + d));
                    }
                    x = ok ? (x * k_log2e) : -INFINITY;
                } else {
                    x *= k_log2e;
                }
                sc[nt][e] = x;
                rmax[r] = fmaxf(rmax[r], x);
            }
        }
        if (i + 1 < ntiles) {
            __syncwarp();
            stage_bias(tile_at(i + 1));
        }

        float mref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
            alpha[r] = exp2f(m[r] - mref[r]);
            m[r] = rmax[r];
            l[r] *= alpha[r];
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_d / 8; ++dt) {
                o[dt][0] *= alpha[0]; o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1]; o[dt][3] *= alpha[1];
            }
        }
#pragma unroll
        for (int nt = 0; nt < k_bk / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float pv = ex2_approx_ftz(sc[nt][e] - mref[e >> 1]);
                l[e >> 1] += pv;
                sc[nt][e] = pv * k_p_scale;
            }
        }

        const uint16_t* vs = s.v[buf];
#pragma unroll
        for (int kk = 0; kk < k_bk / 16; ++kk) {
            const uint32_t a[4] = {
                pack_f16x2(sc[2 * kk][0], sc[2 * kk][1]),
                pack_f16x2(sc[2 * kk][2], sc[2 * kk][3]),
                pack_f16x2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                pack_f16x2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]),
            };
#pragma unroll
            for (int dq = 0; dq < k_d / 32; ++dq) {
                uint32_t b[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    ldmatrix_x4_trans(
                        b[h], vs + swizzle_chunk<k_dch>(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                        (2 * dq + h) * 2 + (lane >> 4)));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    mma_m16n8k16_f16(o[2 * (2 * dq + h)], a, b[h][0], b[h][1]);
                    mma_m16n8k16_f16(o[2 * (2 * dq + h) + 1], a, b[h][2], b[h][3]);
                }
            }
        }
        __syncthreads();
    }

    const auto* proj = static_cast<const uint16_t*>(p.proj);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float lr = l[r];
        lr += __shfl_xor_sync(0xFFFFFFFFu, lr, 1);
        lr += __shfl_xor_sync(0xFFFFFFFFu, lr, 2);
        const int row_idx = r0 + warp * 16 + (lane >> 2) + r * 8;
        if (row_idx >= rows) continue;
        const int t = row_idx / k_gqa;
        const int h = g * k_gqa + (row_idx % k_gqa);
        const uint16_t* prow = proj + static_cast<std::size_t>(t) * p.proj_ld;
        const float lse = (m[r] + log2f(lr)) * k_ln2;
        const float factor = 1.0f / (1.0f + expf(-(lse - bf16_bits_to_f32(prow[k_off_sink + h]))));
        auto* out = static_cast<uint16_t*>(p.out) + (static_cast<std::size_t>(t) * k_hq + h) * k_d;
#pragma unroll
        for (int dt = 0; dt < k_d / 8; ++dt) {
            const int col = dt * 8 + (lane & 3) * 2;
            const uint32_t gw = *reinterpret_cast<const uint32_t*>(prow + k_off_gate + h * k_d + col);
            const float g0 = bf16_lo_to_f32(gw);
            const float g1 = bf16_hi_to_f32(gw);
            const float a0 = round_bf16(o[dt][2 * r] * k_p_unscale / lr * factor);
            const float a1 = round_bf16(o[dt][2 * r + 1] * k_p_unscale / lr * factor);
            const float s0 = 1.0f / (1.0f + expf(-g0));
            const float s1 = 1.0f / (1.0f + expf(-g1));
            *reinterpret_cast<uint32_t*>(out + col) = pack_bf16x2(a0 * s0, a1 * s1);
        }
    }
}

template <bool Fp8, bool Explicit>
void launch_prefill_std(const Prefill& p, cudaStream_t stream) {
    static const bool attr_ok = [] {
        CUDA_CHECK(cudaFuncSetAttribute(prefill_attn_kernel<Fp8, Explicit>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(sizeof(PrefillSmem))));
        return true;
    }();
    (void)attr_ok;
    const dim3 grid(static_cast<unsigned>((k_gqa * p.tokens + k_br - 1) / k_br),
                    static_cast<unsigned>(k_hkv));
    prefill_attn_kernel<Fp8, Explicit><<<grid, k_nt, sizeof(PrefillSmem), stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ float prep_clip_factor(float sumsq, float threshold) {
    return fminf((1.0f / (sqrtf(sumsq) + 1e-6f)) * threshold, 1.0f);
}

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float (&f)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    f[0] = bf16_lo_to_f32(u.x);
    f[1] = bf16_hi_to_f32(u.x);
    f[2] = bf16_lo_to_f32(u.y);
    f[3] = bf16_hi_to_f32(u.y);
}

__device__ __forceinline__ void store_bf16x4(uint16_t* p, const float (&f)[4]) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]));
}

__global__ void __launch_bounds__(256) prep_kernel(const Prep p) {
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const auto* row = static_cast<const uint16_t*>(p.proj) + static_cast<std::size_t>(t) * p.proj_ld;
    const float tau = log_scale_tau(p.pos0 + t, true);

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int h = warp + 8 * i;
        const int d = lane * 4;
        float x[4];
        load_bf16x4(row + h * k_d + d, x);
        const float4 sc = *reinterpret_cast<const float4*>(p.q_scale + h * k_d + d);
        x[0] *= sc.x; x[1] *= sc.y; x[2] *= sc.z; x[3] *= sc.w;
        const float f = prep_clip_factor(
            warp_reduce_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), k_clip_qk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = round_bf16(x[j] * f);
            if (p.full) x[j] = round_bf16(x[j] * tau);
        }
        store_bf16x4(static_cast<uint16_t*>(p.q_out) + (static_cast<std::size_t>(t) * k_hq + h) * k_d + d, x);
    }

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int h = warp + 8 * i;
        const int j = lane & 15;
        float x = bf16_bits_to_f32(row[k_off_rel + h * k_rel_dim + j]) * p.r_scale[h * k_rel_dim + j];
        const float ss = half_warp_reduce_sum(x * x);
        x = round_bf16(x * prep_clip_factor(ss, k_clip_rel));
        if (p.full) x = round_bf16(x * tau);
        if (lane < 16) {
            static_cast<uint16_t*>(p.rel_out)[(static_cast<std::size_t>(t) * k_hq + h) * k_rel_dim + j] =
                f32_to_bf16_bits(x);
        }
    }

    const int c = warp * k_d + lane * 4;
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const int off = kv == 0 ? k_off_k : k_off_v;
        const float* state = kv == 0 ? p.conv_k_state : p.conv_v_state;
        const float* wt = kv == 0 ? p.k_conv : p.v_conv;
        float ext[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int src = t - 3 + j;
            if (src >= 0) {
                load_bf16x4(static_cast<const uint16_t*>(p.proj) + static_cast<std::size_t>(src) * p.proj_ld + off + c,
                            ext[j]);
            } else {
                const float4 s4 = *reinterpret_cast<const float4*>(state + (3 + src) * k_conv_c + c);
                ext[j][0] = s4.x; ext[j][1] = s4.y; ext[j][2] = s4.z; ext[j][3] = s4.w;
            }
        }
        float y[4];
        if (p.full) {
            const int dyn_off = kv == 0 ? k_off_kdyn : k_off_vdyn;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int lag = 0; lag < 4; ++lag) {
                const float dyn = bf16_bits_to_f32(row[dyn_off + warp * 4 + lag]);
                const float4 sw = *reinterpret_cast<const float4*>(wt + lag * k_conv_c + c);
                const float swv[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc[q] = __fadd_rn(acc[q], __fmul_rn(__fadd_rn(swv[q], dyn), ext[3 - lag][q]));
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) y[q] = round_bf16(__fmul_rn(__fadd_rn(acc[q], ext[3][q]), k_inv_3));
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 w4 = *reinterpret_cast<const float4*>(wt + static_cast<std::size_t>(c + q) * 4);
                float acc = __fmul_rn(w4.x, ext[0][q]);
                acc = __fadd_rn(acc, __fmul_rn(w4.y, ext[1][q]));
                acc = __fadd_rn(acc, __fmul_rn(w4.z, ext[2][q]));
                acc = __fadd_rn(acc, __fmul_rn(w4.w, ext[3][q]));
                y[q] = round_bf16(__fmul_rn(__fadd_rn(acc, ext[3][q]), k_inv_sqrt5));
            }
        }
        const float ss = warp_reduce_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
        if (kv == 0) {
            const float f = prep_clip_factor(ss, k_clip_qk);
#pragma unroll
            for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * f);
        } else {
            const float r = rsqrtf(ss * (1.0f / k_d) + 1e-6f);
#pragma unroll
            for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * r);
        }
        void* dst = kv == 0 ? p.k_out : p.v_out;
        if (p.out_fp8) {
            const uint32_t b = static_cast<uint32_t>(fp8x::f32x2_to_e4m3x2(y[0], y[1])) |
                               (static_cast<uint32_t>(fp8x::f32x2_to_e4m3x2(y[2], y[3])) << 16);
            *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(dst) +
                                         static_cast<std::size_t>(t) * k_conv_c + c) = b;
        } else {
            store_bf16x4(static_cast<uint16_t*>(dst) + static_cast<std::size_t>(t) * k_conv_c + c, y);
        }
    }
}

__global__ void __launch_bounds__(256) rel_logits_kernel(const uint16_t* __restrict__ rel,
                                                         const float* __restrict__ rel_proj,
                                                         int tokens, int tpb,
                                                         uint16_t* __restrict__ out) {
    const int d = threadIdx.x * 4;
    float rp[k_rel_dim][4];
#pragma unroll
    for (int j = 0; j < k_rel_dim; ++j) {
        const float4 v = *reinterpret_cast<const float4*>(rel_proj + j * k_rel_extent + d);
        rp[j][0] = round_bf16(v.x);
        rp[j][1] = round_bf16(v.y);
        rp[j][2] = round_bf16(v.z);
        rp[j][3] = round_bf16(v.w);
    }
    const int t1 = min(tokens, (static_cast<int>(blockIdx.x) + 1) * tpb);
    for (int t = static_cast<int>(blockIdx.x) * tpb; t < t1; ++t) {
        const auto* r4 = reinterpret_cast<const uint4*>(
            rel + (static_cast<std::size_t>(t) * k_hq + blockIdx.y * 8) * k_rel_dim);
        uint4 rv[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) rv[i] = __ldg(r4 + i);
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const uint32_t w[8] = {
                rv[2 * hh].x, rv[2 * hh].y, rv[2 * hh].z, rv[2 * hh].w,
                rv[2 * hh + 1].x, rv[2 * hh + 1].y, rv[2 * hh + 1].z, rv[2 * hh + 1].w,
            };
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < k_rel_dim; ++j) {
                const float x = (j & 1) ? bf16_hi_to_f32(w[j >> 1]) : bf16_lo_to_f32(w[j >> 1]);
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[q] = fmaf(x, rp[j][q], acc[q]);
            }
            store_bf16x4(out + (static_cast<std::size_t>(t) * k_hq + blockIdx.y * 8 + hh) * k_rel_extent + d,
                         acc);
        }
    }
}

constexpr int k_row_vecs = k_conv_c * 2 / 16;

__global__ void ring_gather_kernel(const uint4* __restrict__ k_ring,
                                   const uint4* __restrict__ v_ring,
                                   const int64_t* __restrict__ ring_pos, int pos0, int tokens,
                                   uint4* __restrict__ k_rows, uint4* __restrict__ v_rows,
                                   int* __restrict__ kpos, int kpos_rows) {
    const int i = blockIdx.x;
    const int slot = (pos0 + i) & (k_rel_extent - 1);
    k_rows[static_cast<std::size_t>(i) * k_row_vecs + threadIdx.x] =
        k_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x];
    v_rows[static_cast<std::size_t>(i) * k_row_vecs + threadIdx.x] =
        v_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x];
    if (threadIdx.x == 0) kpos[i] = static_cast<int>(ring_pos[slot]);
    for (int r = k_rel_extent + i * k_row_vecs + threadIdx.x; r < kpos_rows;
         r += gridDim.x * k_row_vecs) {
        kpos[r] = (r - k_rel_extent < tokens) ? (pos0 + r - k_rel_extent) : -1;
    }
}

__global__ void ring_update_kernel(const uint4* __restrict__ k_rows,
                                   const uint4* __restrict__ v_rows, int pos0, int tokens,
                                   uint4* __restrict__ k_ring, uint4* __restrict__ v_ring,
                                   int64_t* __restrict__ ring_pos) {
    const int n = min(tokens, k_rel_extent);
    const int c = tokens - n + static_cast<int>(blockIdx.x);
    const int pos = pos0 + c;
    const int slot = pos & (k_rel_extent - 1);
    k_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x] =
        k_rows[static_cast<std::size_t>(k_rel_extent + c) * k_row_vecs + threadIdx.x];
    v_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x] =
        v_rows[static_cast<std::size_t>(k_rel_extent + c) * k_row_vecs + threadIdx.x];
    if (threadIdx.x == 0) ring_pos[slot] = pos;
}

__global__ void bounds_kernel(const int* __restrict__ kpos, int kv_len,
                              int4* __restrict__ bounds) {
    const int tile = blockIdx.x;
    const int lane = threadIdx.x;
    int lo = INT_MAX;
    int hi = INT_MIN;
    int valid = 0;
#pragma unroll
    for (int i = 0; i < k_bk / 32; ++i) {
        const int j = tile * k_bk + i * 32 + lane;
        const int kp = j < kv_len ? kpos[j] : -1;
        if (kp >= 0) {
            lo = min(lo, kp);
            hi = max(hi, kp);
            ++valid;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, o));
        valid += __shfl_xor_sync(0xFFFFFFFFu, valid, o);
    }
    if (lane == 0) bounds[tile] = make_int4(lo, hi, valid == k_bk ? 1 : 0, valid > 0 ? 1 : 0);
}

}  // namespace

void prefill_std(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths,
                 Stream stream) {
    (void)facts;
    (void)paths;
    const bool expl = args.kpos != nullptr;
    const bool fp8 = args.format == kv::Format::fp8;
    if (fp8) {
        if (expl) launch_prefill_std<true, true>(args, stream);
        else launch_prefill_std<true, false>(args, stream);
    } else {
        if (expl) launch_prefill_std<false, true>(args, stream);
        else launch_prefill_std<false, false>(args, stream);
    }
}

void prep_impl(const Prep& args, Stream stream) {
    prep_kernel<<<static_cast<unsigned>(args.tokens), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void rel_logits_impl(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                     Stream stream) {
    const int tpb = std::min(16, std::max(1, tokens / 128));
    rel_logits_kernel<<<dim3(static_cast<unsigned>((tokens + tpb - 1) / tpb),
                             static_cast<unsigned>(k_hq / 8)),
                        256, 0, stream>>>(static_cast<const uint16_t*>(rel_bf16), rel_proj, tokens,
                                          tpb, static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void ring_gather_impl(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                      int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                      int kpos_rows, Stream stream) {
    ring_gather_kernel<<<k_rel_extent, k_row_vecs, 0, stream>>>(
        static_cast<const uint4*>(k_ring_bf16), static_cast<const uint4*>(v_ring_bf16), ring_pos,
        pos0, tokens, static_cast<uint4*>(k_rows_bf16), static_cast<uint4*>(v_rows_bf16), kpos,
        kpos_rows);
    CUDA_CHECK(cudaGetLastError());
}

void ring_update_impl(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                      void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream) {
    if (tokens <= 0) return;
    ring_update_kernel<<<static_cast<unsigned>(std::min(tokens, k_rel_extent)), k_row_vecs, 0,
                         stream>>>(static_cast<const uint4*>(k_rows_bf16),
                                   static_cast<const uint4*>(v_rows_bf16), pos0, tokens,
                                   static_cast<uint4*>(k_ring_bf16),
                                   static_cast<uint4*>(v_ring_bf16), ring_pos);
    CUDA_CHECK(cudaGetLastError());
}

void key_tile_bounds_impl(const int* kpos, int kv_len, void* bounds_int4, Stream stream) {
    if (kv_len <= 0) return;
    bounds_kernel<<<static_cast<unsigned>((kv_len + k_bk - 1) / k_bk), 32, 0, stream>>>(
        kpos, kv_len, static_cast<int4*>(bounds_int4));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail
