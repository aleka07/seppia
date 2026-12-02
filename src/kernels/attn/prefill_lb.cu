#include "kernels/attn/kv_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_pf_rows = k_nw * 16;
constexpr int k_pf_stage = 4;

template <class Codec>
constexpr bool k_use_i8_qk = (Codec::k_key_block_bytes == kvf::i8::k_bytes);

template <class Codec>
struct PfLbSmem {
    static constexpr int k_blkb =
        static_cast<int>(Codec::k_key_block_bytes + Codec::k_val_block_bytes);
    static constexpr int k_stg_slots = k_use_i8_qk<Codec> ? 3 : 2;
    static constexpr int k_nfrag = k_use_i8_qk<Codec> ? 8 : 16;
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_qis = k_d + 16;
    static constexpr int k_qh = 0;
    static constexpr int k_stg = 0;
    static constexpr int k_qsum = k_use_i8_qk<Codec> ? (k_nw * 16 * k_qis) : (2 * k_nw * 16 * k_qhs);
    static constexpr int k_dec = ((k_stg_slots * k_pf_stage * k_blkb) + 15) & ~15;
    static constexpr int k_dks = k_dec + 2 * k_pf_stage * k_nfrag * 32 * 16;
    static constexpr int k_ob = 0;
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(std::max({
        k_qsum + 4 * k_nw * 16,
        k_dks + (k_use_i8_qk<Codec> ? 0 : (2 * k_pf_stage * 32 * 8)),
        4 * k_nw * 16 * k_d,
    }));
};

__device__ __forceinline__ void mma_u4_f16(float (&c)[4], const uint4& a, uint32_t b0,
                                           uint32_t b1) {
    const uint32_t r[4] = {a.x, a.y, a.z, a.w};
    mma_m16n8k16_f16(c, r, b0, b1);
}

__device__ __forceinline__ int8_t f32_to_s8(float x) {
    const int v = __float2int_rn(x);
    return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

template <class Codec>
__device__ __forceinline__ void decode_v_half(const char* vb, int lane, int half, uint4* o) {
    if constexpr (Codec::k_val_block_bytes == kvf::i4::k_v_bytes) {
        uint32_t v[4];
        put_u4<0>(v, ld_blk16<false>(vb + 32 * lane + half * 16, 0));
        const int dt0 = half * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t a[4];
            dq4(v[i], a);
            o[(dt0 + i) * 32] = make_uint4(a[0], a[1], a[2], a[3]);
        }
    } else {
        uint32_t v[8];
        const int off = half * 32;
        put_u4<0>(v, ld_blk16<false>(vb + 64 * lane + off, 0));
        put_u4<4>(v, ld_blk16<false>(vb + 64 * lane + off + 16, 0));
        const uint2 s = *reinterpret_cast<const uint2*>(vb + kvf::i8::v_scale_off(2 * (lane & 3)));
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::i8::k_v_scale_cap) * 0x10001u;
        const uint32_t s0 = vclamp_u(s.x, k_cap);
        const uint32_t s1 = vclamp_u(s.y, k_cap);
        const int dt0 = half * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[(dt0 + i) * 32] = make_uint4(hmul2_u(i8_lo_f16x2(v[2 * i]), s0),
                                           hmul2_u(i8_lo_f16x2(v[2 * i + 1]), s0),
                                           hmul2_u(i8_hi_f16x2(v[2 * i]), s1),
                                           hmul2_u(i8_hi_f16x2(v[2 * i + 1]), s1));
        }
    }
}

template <class Codec, bool FusedRel>
__global__ void __launch_bounds__(k_nt, 1) lb_prefill_kernel(const Prefill p) {
    using L = PfLbSmem<Codec>;
    using Regs = typename Codec::BlockRegs;
    constexpr bool k_i8_qk = k_use_i8_qk<Codec>;
    constexpr int k_blkb = L::k_blkb;
    constexpr int k_nfrag = L::k_nfrag;
    constexpr int k_kb = static_cast<int>(Codec::k_key_block_bytes);
    constexpr int k_vb = static_cast<int>(Codec::k_val_block_bytes);

    extern __shared__ __align__(16) char smc[];
    const int g = blockIdx.y;
    const int tile = gridDim.x - 1 - blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int rows = k_gqa * p.tokens;
    const int r0 = tile * k_pf_rows;
    const int rw = r0 + 16 * warp;
    const auto* const kc = static_cast<const char*>(p.k);
    const auto* const vc = static_cast<const char*>(p.v);
    const auto* const q_ptr = static_cast<const __nv_bfloat16*>(p.q);

    auto* const qsm = reinterpret_cast<float*>(smc + L::k_qsum) + warp * 16;
    uint32_t qb_f16[k_i8_qk ? 1 : 2][k_i8_qk ? 1 : 8][2];
    uint32_t qb_i8[k_i8_qk ? 2 : 1][k_i8_qk ? 4 : 1][2];
    float qsc_i8[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    if constexpr (k_i8_qk) {
        auto* const qi = reinterpret_cast<int8_t*>(smc + L::k_qh) + warp * 16 * L::k_qis;
        for (int r = 0; r < 16; ++r) {
            const int row_idx = rw + r;
            float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (row_idx < rows) {
                const uint2 u = *reinterpret_cast<const uint2*>(
                    q_ptr + (static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa)) * k_d +
                    4 * lane);
                x[0] = bf16_lo_to_f32(u.x);
                x[1] = bf16_hi_to_f32(u.x);
                x[2] = bf16_lo_to_f32(u.y);
                x[3] = bf16_hi_to_f32(u.y);
            }
            rotate_row(x, lane);
            const float amax = warp_reduce_max(
                fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t* dst = qi + r * L::k_qis + 4 * lane;
#pragma unroll
            for (int e = 0; e < 4; ++e) dst[e] = f32_to_s8(x[e] * inv);
            if (lane == 0) qsm[r] = (amax * (1.0f / 127.0f)) * Codec::k_score_scale;
        }
        __syncwarp();
        // Match K8Regs byte permutation {16*ks + 2*t4 + {0,1,8,9}} so m16n8k32.s8 consumes raw K8 with XOR 0x80.
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            const int8_t* qr = qi + (8 * nn + gid) * L::k_qis;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d0 = 16 * (2 * kk) + 2 * t4;
                const int d1 = 16 * (2 * kk + 1) + 2 * t4;
                qb_i8[nn][kk][0] = pack_s8x4(qr[d0], qr[d0 + 1], qr[d0 + 8], qr[d0 + 9]);
                qb_i8[nn][kk][1] = pack_s8x4(qr[d1], qr[d1 + 1], qr[d1 + 8], qr[d1 + 9]);
            }
            qsc_i8[nn][0] = qsm[8 * nn + 2 * t4];
            qsc_i8[nn][1] = qsm[8 * nn + 2 * t4 + 1];
        }
    } else {
        auto* const qh = reinterpret_cast<__half*>(smc + L::k_qh) + warp * 16 * L::k_qhs;
        for (int r = 0; r < 16; ++r) {
            const int row_idx = rw + r;
            float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (row_idx < rows) {
                const uint2 u = *reinterpret_cast<const uint2*>(
                    q_ptr + (static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa)) * k_d +
                    4 * lane);
                x[0] = bf16_lo_to_f32(u.x);
                x[1] = bf16_hi_to_f32(u.x);
                x[2] = bf16_lo_to_f32(u.y);
                x[3] = bf16_hi_to_f32(u.y);
            }
            rotate_row(x, lane);
            const float qs = store_f16_row(x, qh + r * L::k_qhs, lane);
            if (lane == 0) qsm[r] = qs;
        }
        __syncwarp();
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
            for (int ks = 0; ks < 8; ++ks)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    qb_f16[nn][ks][h] = *reinterpret_cast<const uint32_t*>(
                        qh + (8 * nn + gid) * L::k_qhs + 16 * ks + 2 * t4 + 8 * h);
                }
    }
    LbSoft<2> st;
    st.init([&](int row) { return koff_of<Codec>(qsm[row]); }, lane);
    __syncthreads();

    const int t_hi = min(p.tokens - 1, (r0 + k_pf_rows - 1) / k_gqa);
    const int nb = (p.pos0 + t_hi + 1 + k_lb_blk - 1) / k_lb_blk;
    const int ng = (nb + k_pf_stage - 1) / k_pf_stage;
    constexpr int k_cpb = k_nt / k_pf_stage;
    const int ibb = tid / k_cpb;
    const int ic = tid % k_cpb;

    auto issue = [&](int stage, int grp) {
        const int b = grp * k_pf_stage + ibb;
        if (b < nb) {
            char* const dst = smc + L::k_stg + (static_cast<std::size_t>(stage) * k_pf_stage + ibb) * k_blkb;
            const char* const ksrc = kc + (static_cast<std::size_t>(b) * k_hkv + g) * k_kb;
            const char* const vsrc = vc + (static_cast<std::size_t>(b) * k_hkv + g) * k_vb;
#pragma unroll
            for (int c = ic; c < k_blkb / 16; c += k_cpb) {
                cp_async16(dst + 16 * c,
                           c < k_kb / 16 ? (ksrc + 16 * c) : (vsrc + 16 * (c - k_kb / 16)));
            }
        }
        cp_async_commit();
    };

    auto* const dec = reinterpret_cast<uint4*>(smc + L::k_dec) + lane;
    auto* const dks = reinterpret_cast<float2*>(smc + L::k_dks) + lane;
    const auto* const rel = static_cast<const uint16_t*>(p.rel);
    const auto* const rp = static_cast<const float*>(p.aux);
    auto fix = [&](int kbase, int key, int row, float sc) {
        const int row_idx = rw + row;
        const int t = row_idx / k_gqa;
        const int d = p.pos0 + t - (kbase + key);
        const bool ok = row_idx < rows && d >= 0;
        if (ok && d < k_rel_extent) {
            const std::size_t h_idx = static_cast<std::size_t>(t) * k_hq + g * k_gqa + (row_idx % k_gqa);
            float rb;
            if constexpr (FusedRel) {
                const uint4* r4 = reinterpret_cast<const uint4*>(rel + h_idx * k_rel_dim);
                const uint4 v0 = __ldg(r4 + 0);
                const uint4 v1 = __ldg(r4 + 1);
                const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < k_rel_dim; ++j) {
                    const float x = (j & 1) ? bf16_hi_to_f32(w[j >> 1]) : bf16_lo_to_f32(w[j >> 1]);
                    acc = fmaf(x, round_bf16(__ldg(rp + j * k_rel_extent + d)), acc);
                }
                rb = round_bf16(acc);
            } else {
                rb = bf16_bits_to_f32(rel[h_idx * k_rel_extent + d]);
            }
            sc = fmaf(rb, k_log2e, sc);
        }
        return ok ? sc : -INFINITY;
    };
    const bool real_rows = (rw + 16 <= rows);
    const int far_lim = p.pos0 + rw / k_gqa - k_rel_extent - (k_lb_blk - 1);

    auto decode_stage = [&](int grp) {
        const int bb = warp >> 1;
        if (grp * k_pf_stage + bb >= nb) return;
        const int stg_idx = k_i8_qk ? (grp % 3) : (grp & 1);
        const char* blk = smc + L::k_stg + (static_cast<std::size_t>(stg_idx) * k_pf_stage + bb) * k_blkb;
        uint4* const o = dec + ((grp & 1) * k_pf_stage + bb) * k_nfrag * 32;
        if constexpr (k_i8_qk) {
            decode_v_half<Codec>(blk + k_kb, lane, warp & 1, o);
        } else {
            Regs r;
            if ((warp & 1) == 0) {
                r.template load_k<false>(blk, lane, 0);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a0[4], a1[4];
                    r.k_frags(kk, a0, a1);
                    o[(2 * kk) * 32] = make_uint4(a0[0], a0[1], a0[2], a0[3]);
                    o[(2 * kk + 1) * 32] = make_uint4(a1[0], a1[1], a1[2], a1[3]);
                }
                dks[((grp & 1) * k_pf_stage + bb) * 32] = r.k_scale();
            } else {
                r.template load_v<false>(blk + k_kb, lane, 0);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    uint32_t a[4];
                    r.v_frag(dt, a);
                    o[(8 + dt) * 32] = make_uint4(a[0], a[1], a[2], a[3]);
                }
            }
        }
    };

    if (ng > 0) issue(0, 0);
    if (ng > 1) issue(1, 1);
    if (ng > 1) cp_async_wait<1>();
    else if (ng > 0) cp_async_wait<0>();
    __syncthreads();
    if (ng > 0) decode_stage(0);

#pragma unroll 1
    for (int grp = 0; grp < ng; ++grp) {
        cp_async_wait<0>();
        __syncthreads();
        if (grp + 2 < ng) issue(k_i8_qk ? ((grp + 2) % 3) : (grp & 1), grp + 2);
        const uint4* const dcur = dec + (grp & 1) * k_pf_stage * k_nfrag * 32;
        const int nv = min(k_pf_stage, nb - grp * k_pf_stage);

        float s[k_pf_stage][2][4];
        float mgrp[2][2] = {{st.m[0][0], st.m[0][1]}, {st.m[1][0], st.m[1][1]}};

        if constexpr (k_i8_qk) {
            const char* const stg_cur =
                smc + L::k_stg + static_cast<std::size_t>(grp % 3) * k_pf_stage * k_blkb;
            int32_t si[k_pf_stage][2][4];
#pragma unroll
            for (int bb = 0; bb < k_pf_stage; ++bb)
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) si[bb][nn][0] = si[bb][nn][1] = si[bb][nn][2] = si[bb][nn][3] = 0;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint4 raw[k_pf_stage];
#pragma unroll
                for (int bb = 0; bb < k_pf_stage; ++bb) {
                    raw[bb] = ld_blk16<false>(stg_cur + bb * k_blkb + 64 * lane + 16 * kk, 0);
                }
#pragma unroll
                for (int bb = 0; bb < k_pf_stage; ++bb) {
                    const uint32_t a[4] = {
                        raw[bb].x ^ 0x80808080u,
                        raw[bb].y ^ 0x80808080u,
                        raw[bb].z ^ 0x80808080u,
                        raw[bb].w ^ 0x80808080u,
                    };
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        mma_m16n8k32_s8(si[bb][nn], a, qb_i8[nn][kk][0], qb_i8[nn][kk][1]);
                    }
                }
            }
            if (grp + 1 < ng) decode_stage(grp + 1);
#pragma unroll
            for (int bb = 0; bb < k_pf_stage; ++bb) {
                const int kbase = (grp * k_pf_stage + bb) * k_lb_blk;
                const uint32_t ksu = ld_blk4<false>(stg_cur + bb * k_blkb + kvf::i8::k_scale_off(gid), 0);
                const float2 ks = __half22float2(h2_of(ksu));
#pragma unroll
                for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        s[bb][nn][v] = static_cast<float>(si[bb][nn][v]) *
                                       (qsc_i8[nn][v & 1] * ((v >> 1) ? ks.y : ks.x));
                    }
                if (!(real_rows && kbase <= far_lim)) {
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            s[bb][nn][v] = fix(kbase, gid + (v >> 1) * 8, 8 * nn + 2 * t4 + (v & 1), s[bb][nn][v]);
                        }
                }
                if (bb < nv) {
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            mgrp[nn][h] = fmaxf(mgrp[nn][h], fmaxf(s[bb][nn][h], s[bb][nn][h + 2]));
                        }
                }
            }
        } else {
            const float2* const kcur = dks + (grp & 1) * k_pf_stage * 32;
#pragma unroll
            for (int bb = 0; bb < k_pf_stage; ++bb)
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) s[bb][nn][0] = s[bb][nn][1] = s[bb][nn][2] = s[bb][nn][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint4 a[k_pf_stage];
#pragma unroll
                    for (int bb = 0; bb < k_pf_stage; ++bb) a[bb] = dcur[(bb * k_nfrag + 2 * kk + j) * 32];
#pragma unroll
                    for (int bb = 0; bb < k_pf_stage; ++bb)
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) {
                            mma_u4_f16(s[bb][nn], a[bb], qb_f16[nn][2 * kk + j][0], qb_f16[nn][2 * kk + j][1]);
                        }
                }
            if (grp + 1 < ng) decode_stage(grp + 1);
#pragma unroll
            for (int bb = 0; bb < k_pf_stage; ++bb) {
                const int kbase = (grp * k_pf_stage + bb) * k_lb_blk;
                const float2 ks = kcur[bb * 32];
#pragma unroll
                for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        float sc = s[bb][nn][v];
                        if constexpr (Codec::k_key_offset != 0.0f) sc += st.qsum[nn][v & 1];
                        s[bb][nn][v] = sc * ((v >> 1) ? ks.y : ks.x) * Codec::k_score_scale;
                    }
                if (!(real_rows && kbase <= far_lim)) {
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            s[bb][nn][v] = fix(kbase, gid + (v >> 1) * 8, 8 * nn + 2 * t4 + (v & 1), s[bb][nn][v]);
                        }
                }
                if (bb < nv) {
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            mgrp[nn][h] = fmaxf(mgrp[nn][h], fmaxf(s[bb][nn][h], s[bb][nn][h + 2]));
                        }
                }
            }
        }

        bool grow = false;
        float fac[2][2];
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mn = mgrp[nn][h];
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) mn = fmaxf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
                fac[nn][h] = exp2f(st.m[nn][h] - mn);
                grow |= (mn > st.m[nn][h]);
                st.m[nn][h] = mn;
                st.l[nn][h] *= fac[nn][h];
            }
        if (__any_sync(0xFFFFFFFFu, grow)) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] *= fac[nn][v & 1];
        }

        constexpr int k_v_off = k_i8_qk ? 0 : 8;
#pragma unroll
        for (int bb = 0; bb < k_pf_stage; ++bb) {
            if (bb >= nv) break;
            uint32_t pb[2][2];
#pragma unroll
            for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                for (int k8 = 0; k8 < 2; ++k8) {
                    const __half h0 = __float2half_rn(ex2_approx_ftz(s[bb][nn][2 * k8] - st.m[nn][0]));
                    const __half h1 = __float2half_rn(ex2_approx_ftz(s[bb][nn][2 * k8 + 1] - st.m[nn][1]));
                    st.l[nn][0] += __half2float(h0);
                    st.l[nn][1] += __half2float(h1);
                    pb[nn][k8] = movmatrix_x1(u_of(__halves2half2(h0, h1)));
                }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint4 a = dcur[(bb * k_nfrag + k_v_off + dt) * 32];
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) mma_u4_f16(st.acc[dt][nn], a, pb[nn][0], pb[nn][1]);
            }
        }
    }
    __syncthreads();

    auto* const ob = reinterpret_cast<float*>(smc + L::k_ob) + warp * 16 * k_d;
    const auto* const proj = static_cast<const uint16_t*>(p.proj);
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[nn][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            const int row = 8 * nn + 2 * t4 + h;
            const int row_idx = rw + row;
            const float den = l + (row_idx < rows
                                       ? exp2f(bf16_bits_to_f32(proj[static_cast<std::size_t>(row_idx / k_gqa) * p.proj_ld +
                                                                     k_off_sink + g * k_gqa + (row_idx % k_gqa)]) *
                                                   k_log2e -
                                               st.m[nn][h])
                                       : 0.0f);
            const float inv = 1.0f / den;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                ob[row * k_d + 16 * dt + gid] = voff_add<Codec>(st.acc[dt][nn][h], l) * inv;
                ob[row * k_d + 16 * dt + gid + 8] = voff_add<Codec>(st.acc[dt][nn][h + 2], l) * inv;
            }
        }
    __syncwarp();
    for (int r = 0; r < 16 && rw + r < rows; ++r) {
        const int row_idx = rw + r;
        const int t = row_idx / k_gqa;
        const int hq = g * k_gqa + (row_idx % k_gqa);
        float x[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] = ob[r * k_d + 4 * lane + e];
        write_lb_row<Codec>(
            x, static_cast<__nv_bfloat16*>(p.out) + (static_cast<std::size_t>(t) * k_hq + hq) * k_d,
            [&](int dim) {
                return bf16_bits_to_f32(proj[static_cast<std::size_t>(t) * p.proj_ld + k_off_gate + hq * k_d + dim]);
            },
            lane);
    }
}

template <class Codec, bool FusedRel>
void launch_prefill_lb(const Prefill& args, cudaStream_t stream) {
    static const bool attr_ok = [] {
        CUDA_CHECK(cudaFuncSetAttribute(lb_prefill_kernel<Codec, FusedRel>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(PfLbSmem<Codec>::k_bytes)));
        return true;
    }();
    (void)attr_ok;
    const dim3 grid(static_cast<unsigned>((k_gqa * args.tokens + k_pf_rows - 1) / k_pf_rows),
                    static_cast<unsigned>(k_hkv));
    lb_prefill_kernel<Codec, FusedRel><<<grid, k_nt, PfLbSmem<Codec>::k_bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void prefill_lb(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths,
                Stream stream) {
    (void)facts;
    (void)paths;
    dispatch_lb_format(args.format, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        if (Codec::k_aux_block_bytes == 0 && args.aux != nullptr) {
            launch_prefill_lb<Codec, true>(args, stream);
        } else {
            launch_prefill_lb<Codec, false>(args, stream);
        }
    });
}

}  // namespace seppia::kernels::attn::detail
