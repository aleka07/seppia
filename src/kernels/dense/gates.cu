#include "kernels/dense/reduce.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace cg = cooperative_groups;

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_l2_nw = 9;
constexpr int k_l2_nt = 32 * k_l2_nw;
constexpr int k_l2_grps = k_l2_nt / 8;
static_assert(k_h % k_l2_nt == 0 && k_h / k_l2_nt == 8);

struct GateKernelArgs {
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
    float* ws_gated;
    uint32_t zero_opaque;
};

template <int Cl>
struct GateCfg {
    static constexpr int k_rpc = k_gate_rank / Cl;
    static constexpr int k_nw = 2 * k_rpc;
    static constexpr int k_nt = 32 * k_nw;
    static constexpr int k_cpc = k_h / Cl;
    static constexpr int k_row = k_gate_rank * 2;
    static constexpr int k_rs = k_row + 16;
    static constexpr int k_slice = k_cpc * k_rs;
    static constexpr int k_smem = 2 * k_slice;
    static constexpr int k_xmax = 4;
    static_assert(k_cpc <= k_nt && k_row % 16 == 0 && k_rpc == 4);
};

template <int B>
__host__ __device__ constexpr int counter_slot_base() noexcept {
    if constexpr (B == 64) return 8;
    if constexpr (B == 32) return 16;
    return 24;
}

template <int B>
__device__ __forceinline__ void barrier_arrive(uint32_t* cnt, uint32_t& target) {
    static_assert((B & (B - 1)) == 0);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t ticket;
        // Release scope orders prior ws_down/ws_ss stores before arrival visibility.
        asm volatile("atom.add.release.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt)
                     : "memory");
        target = (ticket & ~static_cast<uint32_t>(B - 1)) + static_cast<uint32_t>(B);
    }
}

__device__ __forceinline__ void barrier_wait(uint32_t* cnt, uint32_t target) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        do {
            // Acquire scope orders subsequent cross-CTA reads after all arrivals.
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(cur)
                         : "l"(cnt)
                         : "memory");
        } while (static_cast<int32_t>(cur - target) < 0);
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

__device__ __forceinline__ float sumsq4_fma(float4 v) {
    return fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
}

template <int B, int M>
__global__ void __launch_bounds__(k_l2_nt)
gates_l2_fused_kernel(GateKernelArgs a, uint32_t* __restrict__ counters) {
    constexpr int k_rpc = k_gate_rank / B;
    constexpr int k_cpc = k_h / B;
    constexpr int k_c_iters = k_cpc / k_l2_grps;
    static_assert(k_rpc * B == k_gate_rank && k_c_iters * k_l2_grps == k_cpc);
    static_assert(k_rpc == 1 || k_rpc == 2 || k_rpc == 4);

    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ float red[k_l2_nw * 32];
    __shared__ float s_r[2];
    __shared__ float s_rinv[M];

    const int rank = static_cast<int>(blockIdx.x) % B;
    const int g = static_cast<int>(blockIdx.x) / B;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int sub = t & 7;
    const int grp = t >> 3;
    const int col = t * 8;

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

    pdl_wait_fenced(a.zero_opaque);
    pdl_launch_dependents();

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
        const float4 h0 = *reinterpret_cast<const float4*>(hg + off);
        const float4 h1 = *reinterpret_cast<const float4*>(hg + off + 4);
        const float4 m0 = *reinterpret_cast<const float4*>(mg + off);
        const float4 m1 = *reinterpret_cast<const float4*>(mg + off + 4);
        const float ss[2] = {sumsq4_fma(h0) + sumsq4_fma(h1), sumsq4_fma(m0) + sumsq4_fma(m1)};
        reduce_to_smem<2>(ss, red, warp, lane);
        if (t < 2) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < k_l2_nw; ++w) s += red[w * 32 + t];
            s_r[t] = rsqrtf(s / k_h + k_eps);
        }
        __syncthreads();
        const float rh = s_r[0];
        const float rm = s_r[1];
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
            float wfh[8], wfm[8];
            unpack_bf16x8(wdh[r], wfh);
            unpack_bf16x8(wdm[r], wfm);
            float a_val = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) a_val = fmaf(wfh[e], xh[e], fmaf(wfm[e], xm[e], a_val));
            acc[r] = a_val;
        }
        reduce_to_smem<k_rpc>(acc, red, warp, lane);
        if (t < k_rpc) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < k_l2_nw; ++w) s += red[w * 32 + t];
            a.ws_down[(static_cast<std::size_t>(g) * M + m) * k_gate_rank + rank * k_rpc + t] =
                round_bf16(s);
        }
        if (m + 1 < M) __syncthreads();
    }

    uint32_t* cnt_down = counters + counter_slot_base<B>() + 2 * g;
    uint32_t* cnt_ss = cnt_down + 1;
    uint32_t target = 0u;
    barrier_arrive<B>(cnt_down, target);

    const int c0 = rank * k_cpc + grp;
    const std::size_t woff0 = (static_cast<std::size_t>(g) * k_h + c0) * k_gate_rank + sub * 8;
    const uint4 uf0 = l2::ld_stream<l2::Evict::none>(a.w_forget + woff0, 0);
    const uint4 ug0 = l2::ld_stream<l2::Evict::none>(a.w_gain + woff0, 0);

    barrier_wait(cnt_down, target);

    const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
    for (int k = t; k < M * k_gate_rank; k += k_l2_nt) {
        gall[k / k_gate_rank][k % k_gate_rank] = __ldcg(down_src + k);
    }
    __syncthreads();

    float g0_val = 0.0f, g1_val = 0.0f, g2_val = 0.0f, g3_val = 0.0f;
    float my_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < k_c_iters; ++it) {
        const int c = rank * k_cpc + it * k_l2_grps + grp;
        const std::size_t woff = (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
        const uint4 uf = it == 0 ? uf0 : l2::ld_stream<l2::Evict::none>(a.w_forget + woff, 0);
        const uint4 ug = it == 0 ? ug0 : l2::ld_stream<l2::Evict::none>(a.w_gain + woff, 0);

        float wf[8];
        unpack_bf16x8(uf, wf);
        float df[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 g0 = *reinterpret_cast<const float4*>(&gall[m][sub * 8]);
            const float4 g1 = *reinterpret_cast<const float4*>(&gall[m][sub * 8 + 4]);
            df[m] = fmaf(wf[0], g0.x,
                         fmaf(wf[1], g0.y,
                              fmaf(wf[2], g0.z,
                                   fmaf(wf[3], g0.w,
                                        fmaf(wf[4], g1.x,
                                             fmaf(wf[5], g1.y, fmaf(wf[6], g1.z, wf[7] * g1.w)))))));
        }
        const float my_df = reduce_scatter_8<M>(df);

        float wg[8];
        unpack_bf16x8(ug, wg);
        float dg[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 g0 = *reinterpret_cast<const float4*>(&gall[m][sub * 8]);
            const float4 g1 = *reinterpret_cast<const float4*>(&gall[m][sub * 8 + 4]);
            dg[m] = fmaf(wg[0], g0.x,
                         fmaf(wg[1], g0.y,
                              fmaf(wg[2], g0.z,
                                   fmaf(wg[3], g0.w,
                                        fmaf(wg[4], g1.x,
                                             fmaf(wg[5], g1.y, fmaf(wg[6], g1.z, wg[7] * g1.w)))))));
        }
        const float my_dg = reduce_scatter_8<M>(dg);

        if (sub < M) {
            const float hv = hg[static_cast<std::size_t>(sub) * k_h + c];
            const float mv = mg[static_cast<std::size_t>(sub) * k_h + c];
            const float gv = (1.0f - tanhf(my_df)) * hv + tanhf(my_dg) * mv;
            if (it == 0) g0_val = gv;
            else if (it == 1) g1_val = gv;
            else if (it == 2) g2_val = gv;
            else g3_val = gv;
            my_sq = fmaf(gv, gv, my_sq);
            if (a.out_f32) a.out_f32[(static_cast<std::size_t>(g) * M + sub) * k_h + c] = gv;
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
        a.ws_ss[(static_cast<std::size_t>(g) * B + rank) * M + t] = s;
    }

    barrier_arrive<B>(cnt_ss, target);
    barrier_wait(cnt_ss, target);

    if (warp < M) {
        const float* ss_src = a.ws_ss + static_cast<std::size_t>(g) * B * M;
        float s = 0.0f;
#pragma unroll
        for (int d = lane; d < B; d += 32) s += __ldcg(ss_src + d * M + warp);
        s = warp_reduce_sum(s);
        if (lane == 0) s_rinv[warp] = rsqrtf(s / k_h + k_eps);
    }
    __syncthreads();

    if (sub < M) {
        const float rinv = s_rinv[sub];
#pragma unroll
        for (int it = 0; it < k_c_iters; ++it) {
            const int c = rank * k_cpc + it * k_l2_grps + grp;
            const float nw = __ldg(a.norm_w + static_cast<std::size_t>(g) * k_h + c);
            const float gv = it == 0 ? g0_val : (it == 1 ? g1_val : (it == 2 ? g2_val : g3_val));
            a.out_bf16[(static_cast<std::size_t>(g) * M + sub) * k_h + c] =
                __float2bfloat16_rn(gv * rinv * nw);
        }
    }
}

template <int Cl, int M>
__global__ void __launch_bounds__(GateCfg<Cl>::k_nt) gates_down_kernel(GateKernelArgs a) {
    using C = GateCfg<Cl>;
    constexpr int k_dch = k_h / (8 * 32);
    constexpr int k_xpt = k_h / C::k_nt;
    constexpr int k_xg = M < C::k_xmax ? M : C::k_xmax;
    __shared__ __align__(16) __nv_bfloat16 xs[M == 1 ? 2 : k_xg][2 * k_h];
    __shared__ __align__(16) float part[M][2][C::k_rpc];
    __shared__ float red2[C::k_nw * 32];

    const int rank = static_cast<int>(blockIdx.x) % Cl;
    const int g = static_cast<int>(blockIdx.x) / Cl;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int rl = warp >> 1;
    const int half = warp & 1;
    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

    uint4 wv[k_dch];
    const __nv_bfloat16* wr =
        a.w_down + (static_cast<std::size_t>(g) * k_gate_rank + rank * C::k_rpc + rl) * 2 * k_h +
        half * k_h;
#pragma unroll
    for (int i = 0; i < k_dch; ++i) {
        wv[i] = l2::ld_stream<l2::Evict::none>(wr + (i * 32 + lane) * 8, 0);
    }

    pdl_wait_fenced(a.zero_opaque);
    pdl_launch_dependents();

#pragma unroll
    for (int m0 = 0; m0 < M; m0 += k_xg) {
        if (m0 > 0) __syncthreads();
        float xh[k_xg][k_xpt], xm[k_xg][k_xpt], ss[2 * k_xg];
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            float sh = 0.0f;
            float sm = 0.0f;
            if (m < M) {
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xh[j][k] = hg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    xm[j][k] = mg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    sh = fmaf(xh[j][k], xh[j][k], sh);
                    sm = fmaf(xm[j][k], xm[j][k], sm);
                }
            }
            ss[2 * j] = sh;
            ss[2 * j + 1] = sm;
        }
        block_sum_bcast<2 * k_xg, C::k_nw>(ss, red2);
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            if (m0 + j < M) {
                const float rh = rsqrtf(ss[2 * j] / k_h + k_eps);
                const float rm = rsqrtf(ss[2 * j + 1] / k_h + k_eps);
                __nv_bfloat16* xb = xs[j];
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xb[k * C::k_nt + t] = __float2bfloat16_rn(xh[j][k] * rh);
                    xb[k_h + k * C::k_nt + t] = __float2bfloat16_rn(xm[j][k] * rm);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            if (m < M) {
                const __nv_bfloat16* xb = xs[j];
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < k_dch; ++i) {
                    float wf[8], xf[8];
                    unpack_bf16x8(wv[i], wf);
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(&xb[half * k_h + (i * 32 + lane) * 8]),
                                  xf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(wf[e], xf[e], acc);
                }
                acc = group_reduce_sum<32>(acc);
                if (lane == 0) part[m][half][rl] = acc;
            }
        }
    }
    __syncthreads();

    if (t < M) {
        const float4 p0 = *reinterpret_cast<const float4*>(&part[t][0][0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&part[t][1][0]);
        float* dst = a.ws_down + (static_cast<std::size_t>(g) * M + t) * k_gate_rank + rank * C::k_rpc;
        *reinterpret_cast<float4*>(dst) = make_float4(
            round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
            round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
    }
}

template <int Cl, int M>
__global__ void __launch_bounds__(GateCfg<Cl>::k_nt) gates_fg_kernel(GateKernelArgs a) {
    using C = GateCfg<Cl>;
    extern __shared__ __align__(16) uint8_t fg[];
    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ float red[C::k_nw * 32];

    const int rank = static_cast<int>(blockIdx.x) % Cl;
    const int g = static_cast<int>(blockIdx.x) / Cl;
    const int t = static_cast<int>(threadIdx.x);

    {
        const auto* fsrc = reinterpret_cast<const uint8_t*>(a.w_forget) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        const auto* gsrc = reinterpret_cast<const uint8_t*>(a.w_gain) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        constexpr int k_rch = C::k_row / 16;
        for (int k = t; k < C::k_cpc * k_rch; k += C::k_nt) {
            const int dst = (k / k_rch) * C::k_rs + (k % k_rch) * 16;
            l2::cp_async16<l2::Evict::none>(fg + dst, fsrc + static_cast<std::size_t>(k) * 16, 0);
            l2::cp_async16<l2::Evict::none>(fg + C::k_slice + dst,
                                            gsrc + static_cast<std::size_t>(k) * 16, 0);
        }
        cp_async_commit();
    }

    pdl_wait_fenced(a.zero_opaque);
    pdl_launch_dependents();

    const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
    for (int k = t; k < M * k_gate_rank; k += C::k_nt) {
        gall[k / k_gate_rank][k % k_gate_rank] = __ldcg(down_src + k);
    }

    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;
    const int c = rank * C::k_cpc + t;
    const bool own = t < C::k_cpc;
    float hv[M], mv[M];
#pragma unroll
    for (int m = 0; m < M; ++m) hv[m] = mv[m] = 0.0f;
    if (own) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = hg[static_cast<std::size_t>(m) * k_h + c];
            mv[m] = mg[static_cast<std::size_t>(m) * k_h + c];
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    float sq[M];
#pragma unroll
    for (int m = 0; m < M; ++m) sq[m] = 0.0f;
    float* gated_dst = a.out_f32 ? a.out_f32 : a.ws_gated;

    if (own) {
        constexpr int k_epc = 8;
        const uint8_t* fr = fg + t * C::k_rs;
        const uint8_t* gr = fg + C::k_slice + t * C::k_rs;
        float df[M], dg[M];
#pragma unroll
        for (int m = 0; m < M; ++m) df[m] = dg[m] = 0.0f;
#pragma unroll 4
        for (int k = 0; k < k_gate_rank / k_epc; ++k) {
            const uint4 uf = *reinterpret_cast<const uint4*>(fr + k * 16);
            const uint4 ug = *reinterpret_cast<const uint4*>(gr + k * 16);
            float wf[k_epc], wg[k_epc];
            unpack_bf16x8(uf, wf);
            unpack_bf16x8(ug, wg);
#pragma unroll
            for (int m = 0; m < M; ++m) {
#pragma unroll
                for (int e = 0; e < k_epc; e += 4) {
                    const float4 gv = *reinterpret_cast<const float4*>(&gall[m][k * k_epc + e]);
                    df[m] = fmaf(wf[e], gv.x,
                                 fmaf(wf[e + 1], gv.y, fmaf(wf[e + 2], gv.z, fmaf(wf[e + 3], gv.w, df[m]))));
                    dg[m] = fmaf(wg[e], gv.x,
                                 fmaf(wg[e + 1], gv.y, fmaf(wg[e + 2], gv.z, fmaf(wg[e + 3], gv.w, dg[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = (1.0f - tanhf(df[m])) * hv[m] + tanhf(dg[m]) * mv[m];
            sq[m] = hv[m] * hv[m];
            gated_dst[(static_cast<std::size_t>(g) * M + m) * k_h + c] = hv[m];
        }
    }

    block_sum_bcast<M, C::k_nw>(sq, red);
    if (t == 0) {
        float* ss_dst = a.ws_ss + (static_cast<std::size_t>(g) * Cl + rank) * M;
#pragma unroll
        for (int m = 0; m < M; ++m) ss_dst[m] = sq[m];
    }
}

template <int Cl, int M>
__global__ void __launch_bounds__(GateCfg<Cl>::k_nt) gates_norm_kernel(GateKernelArgs a) {
    using C = GateCfg<Cl>;
    const int rank = static_cast<int>(blockIdx.x) % Cl;
    const int g = static_cast<int>(blockIdx.x) / Cl;
    const int t = static_cast<int>(threadIdx.x);
    if (t >= C::k_cpc) return;

    const int c = rank * C::k_cpc + t;
    const float nw = __ldg(a.norm_w + static_cast<std::size_t>(g) * k_h + c);
    pdl_wait_fenced(a.zero_opaque);
    pdl_launch_dependents();

    const float* gated_src = a.out_f32 ? a.out_f32 : a.ws_gated;
    const float* ss_src = a.ws_ss + static_cast<std::size_t>(g) * Cl * M;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float ss = 0.0f;
#pragma unroll
        for (int d = 0; d < Cl; ++d) ss += __ldcg(ss_src + d * M + m);
        const float hv = __ldcg(gated_src + (static_cast<std::size_t>(g) * M + m) * k_h + c);
        a.out_bf16[(static_cast<std::size_t>(g) * M + m) * k_h + c] =
            __float2bfloat16_rn(hv * rsqrtf(ss / k_h + k_eps) * nw);
    }
}

template <int Cl, int M, bool UseCluster>
__global__ void __launch_bounds__(GateCfg<Cl>::k_nt) gates_fused_kernel(GateKernelArgs a) {
    using C = GateCfg<Cl>;
    constexpr int k_dch = k_h / (8 * 32);
    constexpr int k_xpt = k_h / C::k_nt;
    constexpr int k_mq = (M + 3) / 4;
    constexpr int k_xg = M < C::k_xmax ? M : C::k_xmax;
    extern __shared__ __align__(16) uint8_t fg[];
    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ __align__(16) __nv_bfloat16 xs[M == 1 ? 2 : k_xg][2 * k_h];
    __shared__ __align__(16) float part[M][2][C::k_rpc];
    __shared__ __align__(16) float ssall[Cl][4 * k_mq];
    __shared__ float red[C::k_nw * 32], red2[C::k_nw * 32];
#if __CUDA_ARCH__ >= 900
    __shared__ __align__(8) uint64_t mbar[2];
#endif

    const int rank = static_cast<int>(blockIdx.x) % Cl;
    const int g = static_cast<int>(blockIdx.x) / Cl;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int rl = warp >> 1;
    const int half = warp & 1;
    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

#if __CUDA_ARCH__ >= 900
    const uint32_t mb_g = smem_addr(&mbar[0]);
    const uint32_t mb_s = smem_addr(&mbar[1]);
    if constexpr (UseCluster) {
        if (t == 0) {
            dsmem_mb_init(mb_g);
            dsmem_mb_init(mb_s);
            dsmem_fence_mb_init();
            dsmem_mb_expect(mb_g, 16u * Cl * M);
            dsmem_mb_expect(mb_s, 16u * Cl * k_mq);
        }
        cluster_arrive_relaxed();
    }
#endif

    {
        const auto* fsrc = reinterpret_cast<const uint8_t*>(a.w_forget) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        const auto* gsrc = reinterpret_cast<const uint8_t*>(a.w_gain) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        constexpr int k_rch = C::k_row / 16;
        for (int k = t; k < C::k_cpc * k_rch; k += C::k_nt) {
            const int dst = (k / k_rch) * C::k_rs + (k % k_rch) * 16;
            l2::cp_async16<l2::Evict::none>(fg + dst, fsrc + static_cast<std::size_t>(k) * 16, 0);
            l2::cp_async16<l2::Evict::none>(fg + C::k_slice + dst,
                                            gsrc + static_cast<std::size_t>(k) * 16, 0);
        }
        cp_async_commit();
    }

    uint4 wv[k_dch];
    {
        const __nv_bfloat16* wr =
            a.w_down + (static_cast<std::size_t>(g) * k_gate_rank + rank * C::k_rpc + rl) * 2 * k_h +
            half * k_h;
#pragma unroll
        for (int i = 0; i < k_dch; ++i) {
            wv[i] = l2::ld_stream<l2::Evict::none>(wr + (i * 32 + lane) * 8, 0);
        }
    }

    pdl_wait_fenced(a.zero_opaque);
    pdl_launch_dependents();

#pragma unroll
    for (int m0 = 0; m0 < M; m0 += k_xg) {
        if (m0 > 0) __syncthreads();
        float xh[k_xg][k_xpt], xm[k_xg][k_xpt], ss[2 * k_xg];
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            float sh = 0.0f;
            float sm = 0.0f;
            if (m < M) {
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xh[j][k] = hg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    xm[j][k] = mg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    sh = fmaf(xh[j][k], xh[j][k], sh);
                    sm = fmaf(xm[j][k], xm[j][k], sm);
                }
            }
            ss[2 * j] = sh;
            ss[2 * j + 1] = sm;
        }
        block_sum_bcast<2 * k_xg, C::k_nw>(ss, red2);
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            if (m0 + j < M) {
                const float rh = rsqrtf(ss[2 * j] / k_h + k_eps);
                const float rm = rsqrtf(ss[2 * j + 1] / k_h + k_eps);
                __nv_bfloat16* xb = xs[j];
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xb[k * C::k_nt + t] = __float2bfloat16_rn(xh[j][k] * rh);
                    xb[k_h + k * C::k_nt + t] = __float2bfloat16_rn(xm[j][k] * rm);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            if (m < M) {
                const __nv_bfloat16* xb = xs[j];
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < k_dch; ++i) {
                    float wf[8], xf[8];
                    unpack_bf16x8(wv[i], wf);
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(&xb[half * k_h + (i * 32 + lane) * 8]),
                                  xf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(wf[e], xf[e], acc);
                }
                acc = group_reduce_sum<32>(acc);
                if (lane == 0) part[m][half][rl] = acc;
            }
        }
    }
    __syncthreads();

    if constexpr (UseCluster) {
#if __CUDA_ARCH__ >= 900
        cluster_wait();
        if (t < M * Cl) {
            const int m = t % M;
            const int d = t / M;
            const float4 p0 = *reinterpret_cast<const float4*>(&part[m][0][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&part[m][1][0]);
            const float4 v = make_float4(round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
                                         round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
            dsmem_st_async4(dsmem_remote(smem_addr(&gall[m][rank * C::k_rpc]), d), v,
                            dsmem_remote(mb_g, d));
        }
#endif
    } else {
        if (t < M) {
            const float4 p0 = *reinterpret_cast<const float4*>(&part[t][0][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&part[t][1][0]);
            float* dst = a.ws_down + (static_cast<std::size_t>(g) * M + t) * k_gate_rank + rank * C::k_rpc;
            *reinterpret_cast<float4*>(dst) = make_float4(
                round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
                round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
        }
    }

    const int c = rank * C::k_cpc + t;
    const bool own = t < C::k_cpc;
    float hv[M], mv[M];
    float nw = 0.0f;
#pragma unroll
    for (int m = 0; m < M; ++m) hv[m] = mv[m] = 0.0f;
    if (own) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = hg[static_cast<std::size_t>(m) * k_h + c];
            mv[m] = mg[static_cast<std::size_t>(m) * k_h + c];
        }
        nw = a.norm_w[static_cast<std::size_t>(g) * k_h + c];
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    if constexpr (UseCluster) {
#if __CUDA_ARCH__ >= 900
        __syncthreads();
        dsmem_mb_wait(mb_g);
#endif
    } else {
        cg::this_grid().sync();
        const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
        for (int k = t; k < M * k_gate_rank; k += C::k_nt) {
            gall[k / k_gate_rank][k % k_gate_rank] = __ldcg(down_src + k);
        }
        __syncthreads();
    }

    float sq[M];
#pragma unroll
    for (int m = 0; m < M; ++m) sq[m] = 0.0f;
    if (own) {
        constexpr int k_epc = 8;
        const uint8_t* fr = fg + t * C::k_rs;
        const uint8_t* gr = fg + C::k_slice + t * C::k_rs;
        float df[M], dg[M];
#pragma unroll
        for (int m = 0; m < M; ++m) df[m] = dg[m] = 0.0f;
#pragma unroll 4
        for (int k = 0; k < k_gate_rank / k_epc; ++k) {
            const uint4 uf = *reinterpret_cast<const uint4*>(fr + k * 16);
            const uint4 ug = *reinterpret_cast<const uint4*>(gr + k * 16);
            float wf[k_epc], wg[k_epc];
            unpack_bf16x8(uf, wf);
            unpack_bf16x8(ug, wg);
#pragma unroll
            for (int m = 0; m < M; ++m) {
#pragma unroll
                for (int e = 0; e < k_epc; e += 4) {
                    const float4 gv = *reinterpret_cast<const float4*>(&gall[m][k * k_epc + e]);
                    df[m] = fmaf(wf[e], gv.x,
                                 fmaf(wf[e + 1], gv.y, fmaf(wf[e + 2], gv.z, fmaf(wf[e + 3], gv.w, df[m]))));
                    dg[m] = fmaf(wg[e], gv.x,
                                 fmaf(wg[e + 1], gv.y, fmaf(wg[e + 2], gv.z, fmaf(wg[e + 3], gv.w, dg[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = (1.0f - tanhf(df[m])) * hv[m] + tanhf(dg[m]) * mv[m];
            sq[m] = hv[m] * hv[m];
            if (a.out_f32) a.out_f32[(static_cast<std::size_t>(g) * M + m) * k_h + c] = hv[m];
        }
    }

    block_sum_bcast<M, C::k_nw>(sq, red);
    if constexpr (UseCluster) {
#if __CUDA_ARCH__ >= 900
        if (t < Cl) {
            float r[4 * k_mq] = {};
#pragma unroll
            for (int m = 0; m < M; ++m) r[m] = sq[m];
#pragma unroll
            for (int q = 0; q < k_mq; ++q) {
                dsmem_st_async4(dsmem_remote(smem_addr(&ssall[rank][4 * q]), t),
                                make_float4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]),
                                dsmem_remote(mb_s, t));
            }
        }
        dsmem_mb_wait(mb_s);
#endif
    } else {
        if (t == 0) {
            float* ss_dst = a.ws_ss + (static_cast<std::size_t>(g) * Cl + rank) * M;
#pragma unroll
            for (int m = 0; m < M; ++m) ss_dst[m] = sq[m];
        }
        cg::this_grid().sync();
        const float* ss_src = a.ws_ss + static_cast<std::size_t>(g) * Cl * M;
        if (t < Cl * M) ssall[t / M][t % M] = __ldcg(ss_src + t);
        __syncthreads();
    }

    if (own) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
#pragma unroll
            for (int d = 0; d < Cl; ++d) ss += ssall[d][m];
            a.out_bf16[(static_cast<std::size_t>(g) * M + m) * k_h + c] =
                __float2bfloat16_rn(hv[m] * rsqrtf(ss / k_h + k_eps) * nw);
        }
    }
}

template <int M>
void launch_gates_m(int num_gates, int l2_b, const GateKernelArgs& a, uint32_t* counters,
                    gpu::GatesRouterPath mode, bool use_pdl, Stream stream) {
    using C = GateCfg<k_cl>;
    const dim3 grid(static_cast<unsigned>(num_gates * k_cl));
    if (mode == gpu::GatesRouterPath::cluster_reduce) {
        launch_dense(gates_fused_kernel<k_cl, M, true>, grid, C::k_nt, C::k_smem, k_cl, false,
                     use_pdl, stream, a);
    } else if (mode == gpu::GatesRouterPath::coop_grid) {
        launch_dense(gates_fused_kernel<k_cl, M, false>, grid, C::k_nt, C::k_smem, 1, true,
                     use_pdl, stream, a);
    } else if (l2_b == 64) {
        launch_dense(gates_l2_fused_kernel<64, M>, dim3(static_cast<unsigned>(num_gates * 64)),
                     k_l2_nt, 0, 1, false, use_pdl, stream, a, counters);
    } else if (l2_b == 32) {
        launch_dense(gates_l2_fused_kernel<32, M>, dim3(static_cast<unsigned>(num_gates * 32)),
                     k_l2_nt, 0, 1, false, use_pdl, stream, a, counters);
    } else if (l2_b == 16) {
        launch_dense(gates_l2_fused_kernel<16, M>, dim3(static_cast<unsigned>(num_gates * 16)),
                     k_l2_nt, 0, 1, false, use_pdl, stream, a, counters);
    } else {
        launch_dense(gates_down_kernel<k_cl, M>, grid, C::k_nt, 0, 1, false, use_pdl, stream, a);
        launch_dense(gates_fg_kernel<k_cl, M>, grid, C::k_nt, C::k_smem, 1, false, use_pdl, stream, a);
        launch_dense(gates_norm_kernel<k_cl, M>, grid, C::k_nt, 0, 1, false, use_pdl, stream, a);
    }
}

int pick_l2_blocks(int num_gates, int m, const Workspace& ws, const gpu::Facts& facts) {
    if (ws.counters == nullptr || ws.counter_bytes < dense_counter_bytes()) return 0;
    const auto fit = [&](int b) {
        const std::size_t ss_bytes =
            static_cast<std::size_t>(num_gates) * static_cast<std::size_t>(b) * m * sizeof(float);
        return facts.sms >= num_gates * b &&
               ws.scratch_bytes >= gates_down_bytes(m) + ss_bytes;
    };
    if (num_gates == 1 && fit(64)) return 64;
    if (fit(32)) return 32;
    if (fit(16)) return 16;
    return 0;
}

}  // namespace

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths, int max_m) {
    (void)facts;
    (void)paths;
    SEPPIA_CHECK(max_m >= 1 && max_m <= k_max_decode_m,
                 "dense::workspace_bytes: max_m must be in 1..8");
    return WorkspaceBytes{dense_scratch_bytes(max_m), dense_counter_bytes()};
}

void gates(const Gates& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.num_gates >= 1 && args.num_gates <= k_max_gates &&
                     args.m >= 1 && args.m <= k_max_decode_m,
                 "dense::gates: num_gates in 1..3, m in 1..8");
    SEPPIA_CHECK(args.h && args.msg && args.w_down && args.w_forget && args.w_gain &&
                     args.norm_w && args.out_bf16,
                 "dense::gates: null argument");

    gpu::GatesRouterPath mode = paths.gates_router;
    if (mode == gpu::GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        mode = gpu::GatesRouterPath::non_coop;
    }
    if (mode == gpu::GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        mode = gpu::GatesRouterPath::non_coop;
    }

    const int l2_b =
        (mode == gpu::GatesRouterPath::non_coop)
            ? pick_l2_blocks(args.num_gates, args.m, args.workspace, facts)
            : 0;

    const std::size_t need_scratch =
        gates_down_bytes(args.m) + gates_ss_bytes(args.m) +
        (mode == gpu::GatesRouterPath::non_coop && l2_b == 0 && args.out_f32 == nullptr
             ? gates_gated_bytes(args.m)
             : std::size_t{0});
    if (mode != gpu::GatesRouterPath::cluster_reduce) {
        SEPPIA_CHECK(args.workspace.scratch != nullptr && args.workspace.scratch_bytes >= need_scratch,
                     "dense::gates: workspace.scratch too small");
    }

    auto* base = static_cast<uint8_t*>(args.workspace.scratch);
    GateKernelArgs a{};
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
    a.ws_gated = reinterpret_cast<float*>(base + gates_down_bytes(args.m) + gates_ss_bytes(args.m));
    a.zero_opaque = 0u;

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    switch (args.m) {
        case 1: launch_gates_m<1>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        case 2: launch_gates_m<2>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        case 3: launch_gates_m<3>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        case 4: launch_gates_m<4>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        case 5: launch_gates_m<5>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        case 6: launch_gates_m<6>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        case 7: launch_gates_m<7>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        case 8: launch_gates_m<8>(args.num_gates, l2_b, a, args.workspace.counters, mode, use_pdl, stream); break;
        default: SEPPIA_CHECK(false, "dense::gates: m must be in 1..8");
    }
}

}  // namespace seppia::kernels::dense
