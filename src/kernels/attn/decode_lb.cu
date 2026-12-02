#include "kernels/attn/kv_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

struct LbParams {
    const float* proj;
    int64_t cap;
    const float* q_scale;
    const float* r_scale;
    const float* rel_proj;
    const float* k_conv;
    const float* v_conv;
    float* conv_k;
    float* conv_v;
    char* k_cache;
    char* v_cache;
    char* aux_cache;
    const int64_t* pos;
    uint32_t* counters;
    float* part;
    __nv_bfloat16* out;
    uint32_t zero_opaque;
    const uint8_t* tree_mask;
    const int8_t* pos_delta;
};

template <int M, class Codec>
struct LbSmem {
    static constexpr int k_rows = k_gqa * M;
    static constexpr int k_nrp = ((k_rows + 7) / 8) * 8;
    static constexpr int k_ntn = k_nrp / 8;

    static constexpr int k_q = 0;
    static constexpr int k_qs = k_q + 4 * M * k_gqa * k_d;
    static constexpr int k_rel = k_qs + 4 * k_gqa * k_d;
    static constexpr int k_rs = k_rel + 4 * M * k_gqa * k_rel_dim;
    static constexpr int k_st = k_rs + 4 * k_gqa * k_rel_dim;
    static constexpr int k_x = k_st + 4 * 3 * 2 * k_d;
    static constexpr int k_w = k_x + 4 * M * 2 * k_d;
    static constexpr int k_dyn = k_w + 4 * 2 * 4 * k_d;
    static constexpr int k_nkf = k_dyn + 4 * M * 2 * 4;
    static constexpr int k_stage_end = k_nkf + 4 * 2 * M * k_d;

    static constexpr int k_red = 0;
    static constexpr int k_red_end = 4 * 4 * k_nrp * k_d;
    static constexpr int k_u_end = ((k_stage_end > k_red_end ? k_stage_end : k_red_end) + 15) & ~15;

    static constexpr int k_qh = k_u_end;
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_reld = k_qh + 2 * k_nrp * k_qhs;
    static constexpr int k_qsum = k_reld + 4 * k_nrp * k_rel_dim;
    static constexpr int k_sink = k_qsum + 4 * k_nrp;
    static constexpr int k_ml = ((k_sink + 4 * k_rows) + 15) & ~15;
    static constexpr int k_nst = k_ml + 8 * k_nw * k_nrp;
    static constexpr int k_kimg = k_nst + 4 * 3 * 2 * k_d;
    static constexpr int k_vimg = k_kimg + static_cast<int>(Codec::k_key_block_bytes);
    static constexpr int k_end = k_vimg + static_cast<int>(Codec::k_val_block_bytes);
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(k_end);
    static_assert(static_cast<std::size_t>(k_rows) * k_max_splits * sizeof(float) <=
                  static_cast<std::size_t>(k_sink - k_qh));
};

template <int M, class Codec>
constexpr int lb_min_blocks() {
    return (M > 2 || sizeof(typename Codec::BlockRegs) > 100) ? 1 : 2;
}

// Explicit __fadd_rn / __fmul_rn prevents FMA contraction; reads st/x directly from SMEM to avoid local array spills.
template <int M>
__device__ __forceinline__ void owner_conv_tree_full(const float* st, const float* x, const float* w,
                                                     const float* dyn, float* nkf, int tid,
                                                     uint64_t tmask_pack) {
    for (int idx = tid; idx < 2 * k_d; idx += k_nt) {
        const int kv = idx / k_d;
        const int ch = idx % k_d;
        auto load_e = [&](int s) -> float {
            return (s < 3) ? st[(s * 2 + kv) * k_d + ch]
                           : x[((s - 3) * 2 + kv) * k_d + ch];
        };
#pragma unroll
        for (int m = 0; m < M; ++m) {
            uint32_t anc =
                static_cast<uint32_t>((tmask_pack >> (m * 8)) & 0xFFu) & ((1u << m) - 1u);
            const int i0 = 3 + m;
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            if (anc != 0u) {
                const int p1 = 31 - __clz(anc);
                i1 = 3 + p1;
                anc ^= (1u << p1);
                if (anc != 0u) {
                    const int p2 = 31 - __clz(anc);
                    i2 = 3 + p2;
                    anc ^= (1u << p2);
                    if (anc != 0u) {
                        i3 = 3 + (31 - __clz(anc));
                    } else {
                        i3 = 2;
                    }
                } else {
                    i2 = 2;
                    i3 = 1;
                }
            }
            const float v0 = load_e(i0);
            const float v1 = load_e(i1);
            const float v2 = load_e(i2);
            const float v3 = load_e(i3);
            const float* wk = w + kv * 4 * k_d + ch;
            const float* dk = dyn + (m * 2 + kv) * 4;
            float o = __fmul_rn(__fadd_rn(wk[0 * k_d], dk[0]), v0);
            o = __fadd_rn(o, __fmul_rn(__fadd_rn(wk[1 * k_d], dk[1]), v1));
            o = __fadd_rn(o, __fmul_rn(__fadd_rn(wk[2 * k_d], dk[2]), v2));
            o = __fadd_rn(o, __fmul_rn(__fadd_rn(wk[3 * k_d], dk[3]), v3));
            nkf[(kv * M + m) * k_d + ch] = round_bf16(__fmul_rn(__fadd_rn(o, v0), k_inv_3));
        }
    }
}

template <int M, class Codec, l2::Evict Evict, bool Tree>
__global__ void __launch_bounds__(k_nt, lb_min_blocks<M, Codec>()) lb_decode_kernel(const LbParams p) {
    using L = LbSmem<M, Codec>;
    using Regs = typename Codec::BlockRegs;
    constexpr int k_rows = L::k_rows;
    constexpr int k_nrp = L::k_nrp;
    constexpr int k_ntn = L::k_ntn;

    extern __shared__ __align__(16) char smc[];
    auto f32 = [&](int off) { return reinterpret_cast<float*>(smc + off); };

    const int g = blockIdx.y;
    const int rank = blockIdx.x;
    const int cs = gridDim.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int p0 = static_cast<int>(pdl_load_dep_i64(p.pos));
    if (p0 + M > p.cap) return;
    const int nb = (p0 + k_lb_blk - 1) / k_lb_blk;
    const int active_cs = (nb <= 64) ? 1 : min(cs, (nb + 15) / 16);
    if (rank >= active_cs) return;
    const bool owner = (rank == 0);
    const uint64_t pol = l2::policy<Evict>();

    for (int i = tid; i < k_gqa * k_d / 4; i += k_nt) {
        cp_ca16(f32(L::k_qs) + 4 * i, p.q_scale + g * k_gqa * k_d + 4 * i);
    }
    for (int i = tid; i < k_gqa * k_rel_dim / 4; i += k_nt) {
        cp_ca16(f32(L::k_rs) + 4 * i, p.r_scale + g * k_gqa * k_rel_dim + 4 * i);
    }
    if (owner) {
        for (int i = tid; i < 2 * k_d; i += k_nt) {
            const int kv = i / k_d;
            const int q = i % k_d;
            cp_ca16(f32(L::k_w) + 4 * i,
                    (kv ? p.v_conv : p.k_conv) + (q / (k_d / 4)) * k_conv_c + g * k_d + 4 * (q % (k_d / 4)));
        }
    }

    pdl_wait_fenced(p.zero_opaque);

    for (int i = tid; i < M * k_gqa * k_d / 4; i += k_nt) {
        cp_ca16(f32(L::k_q) + 4 * i,
                p.proj + static_cast<std::size_t>(i / (k_gqa * k_d / 4)) * k_proj_cols_full +
                    g * k_gqa * k_d + 4 * (i % (k_gqa * k_d / 4)));
    }
    for (int i = tid; i < M * k_gqa * k_rel_dim / 4; i += k_nt) {
        cp_ca16(f32(L::k_rel) + 4 * i,
                p.proj + static_cast<std::size_t>(i / (k_gqa * k_rel_dim / 4)) * k_proj_cols_full +
                    k_off_rel + g * k_gqa * k_rel_dim + 4 * (i % (k_gqa * k_rel_dim / 4)));
    }
    for (int i = tid; i < k_rows; i += k_nt) {
        cp_ca4(f32(L::k_sink) + i,
               p.proj + static_cast<std::size_t>(i / k_gqa) * k_proj_cols_full + k_off_sink +
                   g * k_gqa + (i % k_gqa));
    }
    if (owner) {
        for (int i = tid; i < 3 * 2 * k_d / 4; i += k_nt) {
            const int j = i / (2 * k_d / 4);
            const int kv = (i / (k_d / 4)) % 2;
            const int q = i % (k_d / 4);
            cp_ca16(f32(L::k_st) + 4 * i, (kv ? p.conv_v : p.conv_k) + j * k_conv_c + g * k_d + 4 * q);
        }
        for (int i = tid; i < M * 2 * k_d / 4; i += k_nt) {
            const int m = i / (2 * k_d / 4);
            const int kv = (i / (k_d / 4)) % 2;
            const int q = i % (k_d / 4);
            cp_ca16(f32(L::k_x) + 4 * i,
                    p.proj + static_cast<std::size_t>(m) * k_proj_cols_full +
                        (kv ? k_off_v : k_off_k) + g * k_d + 4 * q);
        }
        for (int i = tid; i < M * 2; i += k_nt) {
            cp_ca16(f32(L::k_dyn) + 4 * i,
                    p.proj + static_cast<std::size_t>(i / 2) * k_proj_cols_full +
                        ((i % 2) ? k_off_vdyn : k_off_kdyn) + g * 4);
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    const int stride = active_cs * k_nw;
    int b = rank * k_nw + warp;
    Regs cur, nxt;
    auto blk_k = [&](int bi) { return p.k_cache + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_key_block_bytes; };
    auto blk_v = [&](int bi) { return p.v_cache + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_val_block_bytes; };
    if (b < nb) cur.template load<true, Evict>(blk_k(b), blk_v(b), lane, pol);

    uint64_t tmask_pack = 0xFF7F3F1F0F070301ULL;
    uint64_t pdelta_pack = 0x0706050403020100ULL;
    if constexpr (Tree) {
        tmask_pack = 0ULL;
        pdelta_pack = 0ULL;
#pragma unroll
        for (int i = 0; i < M; ++i) {
            tmask_pack |= static_cast<uint64_t>(__ldg(p.tree_mask + i)) << (8 * i);
            pdelta_pack |=
                static_cast<uint64_t>(static_cast<uint8_t>(__ldg(p.pos_delta + i))) << (8 * i);
        }
    }
    auto tree_mask_of = [&](int idx) -> uint32_t {
        return static_cast<uint32_t>((tmask_pack >> (idx * 8)) & 0xFFu);
    };
    auto pos_delta_of = [&](int idx) -> int {
        if constexpr (Tree) {
            return static_cast<int>(static_cast<int8_t>((pdelta_pack >> (idx * 8)) & 0xFFu));
        } else {
            return idx;
        }
    };
    auto tau_of = [&](int t) { return log_scale_tau(p0 + pos_delta_of(t), true); };
    auto* const qh = reinterpret_cast<__half*>(smc + L::k_qh);
    for (int row = warp; row < k_nrp; row += k_nw) {
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row < k_rows) {
            q_post(x, reinterpret_cast<const float4*>(f32(L::k_q) + row * k_d)[lane],
                   reinterpret_cast<const float4*>(f32(L::k_qs) + (row % k_gqa) * k_d)[lane],
                   tau_of(row / k_gqa), true);
        }
        rotate_row(x, lane);
        const float qs = store_f16_row(x, qh + row * L::k_qhs, lane);
        if (lane == 0) f32(L::k_qsum)[row] = qs;
    }
    for (int rr = warp * 2 + (lane >> 4); rr < k_nrp; rr += 2 * k_nw) {
        const int c = lane & 15;
        const int row = min(rr, k_rows - 1);
        const float y = rel_post(f32(L::k_rel)[row * k_rel_dim + c] *
                                     f32(L::k_rs)[(row % k_gqa) * k_rel_dim + c],
                                 tau_of(row / k_gqa), true);
        f32(L::k_reld)[rr * k_rel_dim + c] = rr < k_rows ? y : 0.0f;
    }

    char* const kimg = smc + L::k_kimg;
    char* const vimg = smc + L::k_vimg;
    if (owner) {
        float* nkf = f32(L::k_nkf);
        if constexpr (Tree) {
            owner_conv_tree_full<M>(f32(L::k_st), f32(L::k_x), f32(L::k_w), f32(L::k_dyn), nkf,
                                    tid, tmask_pack);
        } else {
            owner_conv<M, true>(f32(L::k_st), f32(L::k_x), f32(L::k_w), f32(L::k_dyn), nkf,
                                f32(L::k_nst), tid);
        }
        __syncthreads();
        for (int pr = warp; pr < 2 * M; pr += k_nw) {
            const int kv = pr / M;
            const int m = pr % M;
            const float4 xv = reinterpret_cast<const float4*>(nkf + pr * k_d)[lane];
            const float f = kv_norm_factor(
                warp_reduce_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w), kv == 1);
            const float y[4] = {round_bf16(xv.x * f), round_bf16(xv.y * f),
                                round_bf16(xv.z * f), round_bf16(xv.w * f)};
            if (kv == 0) {
                Codec::pack_k_warp(y, lane, m, kimg, nullptr);
            } else {
                Codec::pack_v_warp(y, lane, m, vimg);
            }
        }
    }
    __syncthreads();

    uint32_t qb[k_ntn == 1 ? 8 : 1][2];
    if constexpr (k_ntn == 1) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qb[ks][0] = *reinterpret_cast<const uint32_t*>(qh + gid * L::k_qhs + 16 * ks + 2 * t4);
            qb[ks][1] = *reinterpret_cast<const uint32_t*>(qh + gid * L::k_qhs + 16 * ks + 2 * t4 + 8);
        }
    }
    auto qfrag = [&](int nn, int ks, int h) {
        if constexpr (k_ntn == 1) return qb[ks][h];
        return *reinterpret_cast<const uint32_t*>(qh + (8 * nn + gid) * L::k_qhs + 16 * ks + 2 * t4 + 8 * h);
    };

    LbSoft<k_ntn> st;
    st.init([&](int row) { return koff_of<Codec>(f32(L::k_qsum)[row]); }, lane);

    auto consume = [&](const Regs& r, int kbase, bool own) {
        const bool near = own || (p0 - kbase - (k_lb_blk - 1) < k_rel_extent);
        attend_lb_block<Codec, k_ntn>(
            r, qfrag,
            [&](int key, int row, float sc) {
                const int t = row / k_gqa;
                int d;
                bool ok;
                if constexpr (Tree) {
                    const int dt = pos_delta_of(t);
                    if (own) {
                        const bool valid_key = (key < M);
                        d = valid_key ? (dt - pos_delta_of(key)) : -1;
                        ok = row < k_rows && valid_key &&
                             (((tree_mask_of(t) >> key) & 1u) != 0u) && d >= 0;
                    } else {
                        d = p0 + dt - (kbase + key);
                        ok = row < k_rows && (kbase + key < p0);
                    }
                } else {
                    d = own ? (t - key) : (p0 + t - (kbase + key));
                    ok = row < k_rows && (own ? (key <= t) : (kbase + key < p0));
                }
                if (near && ok && d < k_rel_extent) {
                    const float* rl = f32(L::k_reld) + row * k_rel_dim;
                    float bsum = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_rel_dim; ++k) {
                        bsum = fmaf(rl[k], __ldg(p.rel_proj + k * k_rel_extent + d), bsum);
                    }
                    sc = fmaf(round_bf16(bsum), k_log2e, sc);
                }
                return ok ? sc : -INFINITY;
            },
            st, lane);
    };

    if (owner && warp == k_nw - 1) {
        Regs own;
        own.template load<false, Evict>(kimg, vimg, lane, pol);
        consume(own, 0, true);
    }

    const int nb_far = (p0 > k_rel_extent + k_lb_blk - 1) ? ((p0 - k_rel_extent) / k_lb_blk) : 0;
#pragma unroll 1
    for (; b < nb_far; b += stride) {
        if (b + stride < nb) {
            nxt.template load<true, Evict>(blk_k(b + stride), blk_v(b + stride), lane, pol);
        }
        attend_lb_block<Codec, k_ntn>(
            cur, qfrag,
            [&](int, int row, float sc) {
                return (k_rows == k_nrp || row < k_rows) ? sc : -INFINITY;
            },
            st, lane);
        cur = nxt;
    }

#pragma unroll 1
    for (; b < nb; b += stride) {
        if (b + stride < nb) {
            nxt.template load<true, Evict>(blk_k(b + stride), blk_v(b + stride), lane, pol);
        }
        consume(cur, b * k_lb_blk, false);
        cur = nxt;
    }

#pragma unroll
    for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[nn][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            st.l[nn][h] = l;
        }
    auto* const ml = reinterpret_cast<float2*>(smc + L::k_ml);
    if (gid == 0) {
#pragma unroll
        for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                ml[warp * k_nrp + 8 * nn + 2 * t4 + h] = make_float2(st.m[nn][h], st.l[nn][h]);
            }
    }
    __syncthreads();

    float bm[k_ntn][2], bl[k_ntn][2];
#pragma unroll
    for (int nn = 0; nn < k_ntn; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = 8 * nn + 2 * t4 + h;
            float mx = k_neg_init;
#pragma unroll
            for (int w = 0; w < k_nw; ++w) mx = fmaxf(mx, ml[w * k_nrp + row].x);
            float l = 0.0f;
#pragma unroll
            for (int w = 0; w < k_nw; ++w) l += ml[w * k_nrp + row].y * ex2_approx_ftz(ml[w * k_nrp + row].x - mx);
            bm[nn][h] = mx;
            bl[nn][h] = l;
            const float f = ex2_approx_ftz(st.m[nn][h] - mx);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                st.acc[dt][nn][h] = voff_add<Codec>(st.acc[dt][nn][h], st.l[nn][h]) * f;
                st.acc[dt][nn][h + 2] = voff_add<Codec>(st.acc[dt][nn][h + 2], st.l[nn][h]) * f;
            }
        }
    }

    float* const red = f32(L::k_red);
    auto red_at = [&](int buf, int nn, int v, int dt) {
        const int row = 8 * nn + 2 * t4 + (v & 1);
        const int dim = 16 * dt + gid + (v >> 1) * 8;
        return red + (buf * k_nrp + row) * k_d + dim;
    };
#pragma unroll
    for (int h = k_nw / 2; h >= 1; h >>= 1) {
        if (warp >= h && warp < 2 * h) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) *red_at(warp - h, nn, v, dt) = st.acc[dt][nn][v];
        }
        __syncthreads();
        if (warp < h) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] += *red_at(warp, nn, v, dt);
        }
        __syncthreads();
    }

    auto owner_writes = [&]() {
        for (int m = warp; m < M; m += k_nw) {
            const int pos = p0 + m;
            Codec::copy_k_slot(kimg, m, blk_k(pos / k_lb_blk), pos % k_lb_blk, lane);
            Codec::copy_v_slot(vimg, m, blk_v(pos / k_lb_blk), pos % k_lb_blk, lane);
        }
        if constexpr (!Tree) {
            for (int idx = tid; idx < 3 * 2 * k_d; idx += k_nt) {
                const int i = idx / (2 * k_d);
                const int kv = (idx / k_d) % 2;
                const int ch = idx % k_d;
                (kv ? p.conv_v : p.conv_k)[i * k_conv_c + g * k_d + ch] = f32(L::k_nst)[idx];
            }
        }
    };

    if (active_cs == 1) {
        if (warp == 0) {
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = 8 * nn + 2 * t4 + h;
                    if (row < k_rows) {
                        const float sink = f32(L::k_sink)[row] * k_log2e;
                        const float mx = fmaxf(sink, bm[nn][h]);
                        const float f = ex2_approx_ftz(bm[nn][h] - mx);
                        const float inv_l = 1.0f / (ex2_approx_ftz(sink - mx) + bl[nn][h] * f);
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            red[row * k_d + 16 * dt + gid] = st.acc[dt][nn][h] * f * inv_l;
                            red[row * k_d + 16 * dt + gid + 8] = st.acc[dt][nn][h + 2] * f * inv_l;
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int row = warp; row < k_rows; row += k_nw) {
            float x[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] = red[row * k_d + 4 * lane + e];
            const std::size_t h = static_cast<std::size_t>(row / k_gqa) * k_hq + g * k_gqa + (row % k_gqa);
            write_lb_row<Codec>(
                x, p.out + h * k_d,
                [&](int dim) {
                    return __ldcg(p.proj + static_cast<std::size_t>(row / k_gqa) * k_proj_cols_full +
                                  k_off_gate + (g * k_gqa + (row % k_gqa)) * k_d + dim);
                },
                lane);
        }
        pdl_launch_dependents();
        owner_writes();
        return;
    }

    float* part = p.part + static_cast<std::size_t>(g * active_cs + rank) * k_rows * k_pstr;
    if (warp == 0) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int row = 8 * nn + 2 * t4 + (v & 1);
                    const int dim = 16 * dt + gid + (v >> 1) * 8;
                    if (row < k_rows) red[row * k_d + dim] = st.acc[dt][nn][v];
                }
        if (gid == 0) {
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = 8 * nn + 2 * t4 + h;
                    if (row < k_rows) {
                        __stcg(reinterpret_cast<float2*>(part + row * k_pstr + k_d),
                               make_float2(bm[nn][h], bl[nn][h]));
                    }
                }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        __stcg(reinterpret_cast<float4*>(part + row * k_pstr) + d4,
               reinterpret_cast<const float4*>(red + row * k_d)[d4]);
    }

    __shared__ uint32_t s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomic_add_acq_rel(p.counters + 1 + g, 1u) == static_cast<uint32_t>(active_cs - 1)) ? 1u : 0u;
    __syncthreads();
    if (!s_last) {
        if (owner) owner_writes();
        return;
    }
    if (tid == 0) p.counters[1 + g] = 0u;

    float* const w_merge = f32(L::k_qh);
    for (int row = tid; row < k_rows; row += k_nt) {
        const float* src = p.part + static_cast<std::size_t>(g * active_cs) * k_rows * k_pstr + row * k_pstr;
        const float sink = f32(L::k_sink)[row] * k_log2e;
        float mx = sink;
        for (int q = 0; q < active_cs; ++q) {
            mx = fmaxf(mx, __ldcg(src + q * k_rows * k_pstr + k_d));
        }
        float l = ex2_approx_ftz(sink - mx);
        float* const wr = w_merge + row * k_max_splits;
        for (int q = 0; q < active_cs; ++q) {
            const float2 ql = __ldcg(reinterpret_cast<const float2*>(src + q * k_rows * k_pstr + k_d));
            const float f = ex2_approx_ftz(ql.x - mx);
            wr[q] = f;
            l += ql.y * f;
        }
        const float inv_l = 1.0f / l;
        for (int q = 0; q < active_cs; ++q) wr[q] *= inv_l;
    }
    __syncthreads();

    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        const float* const wr = w_merge + row * k_max_splits;
        const float* const src = p.part + static_cast<std::size_t>(g * active_cs) * k_rows * k_pstr + row * k_pstr;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int q = 0; q < active_cs; ++q) {
            const float f = wr[q];
            const float4 v = __ldcg(reinterpret_cast<const float4*>(src + q * k_rows * k_pstr) + d4);
            a.x = fmaf(v.x, f, a.x);
            a.y = fmaf(v.y, f, a.y);
            a.z = fmaf(v.z, f, a.z);
            a.w = fmaf(v.w, f, a.w);
        }
        reinterpret_cast<float4*>(red + row * k_d)[d4] = a;
    }
    __syncthreads();
    for (int row = warp; row < k_rows; row += k_nw) {
        float x[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] = red[row * k_d + 4 * lane + e];
        const std::size_t h = static_cast<std::size_t>(row / k_gqa) * k_hq + g * k_gqa + (row % k_gqa);
        write_lb_row<Codec>(
            x, p.out + h * k_d,
            [&](int dim) {
                return __ldcg(p.proj + static_cast<std::size_t>(row / k_gqa) * k_proj_cols_full +
                              k_off_gate + (g * k_gqa + (row % k_gqa)) * k_d + dim);
            },
            lane);
    }
    pdl_launch_dependents();
    if (owner) owner_writes();
}

template <class Codec>
__global__ void __launch_bounds__(k_nt) pack_lb_kernel(const __nv_bfloat16* __restrict__ k,
                                                       const __nv_bfloat16* __restrict__ v,
                                                       int tokens, int64_t pos0,
                                                       char* __restrict__ kc,
                                                       char* __restrict__ vc,
                                                       char* __restrict__ auxc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * k_nw + warp;
    if (item >= tokens * k_hkv) return;
    const int t = item / k_hkv;
    const int g = item % k_hkv;
    const int64_t pos = pos0 + t;
    const int64_t bi = pos / k_lb_blk;
    const int slot = static_cast<int>(pos % k_lb_blk);

    const std::size_t src_off = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + 4 * lane;
    float yk[4], yv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        yk[e] = __bfloat162float(k[src_off + e]);
        yv[e] = __bfloat162float(v[src_off + e]);
    }
    char* const k_blk = kc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_key_block_bytes;
    char* const v_blk = vc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_val_block_bytes;
    char* const a_blk = (Codec::k_aux_block_bytes > 0 && auxc != nullptr)
                            ? (auxc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_aux_block_bytes)
                            : nullptr;
    Codec::pack_k_warp(yk, lane, slot, k_blk, a_blk);
    Codec::pack_v_warp(yv, lane, slot, v_blk);
}

__global__ void __launch_bounds__(256) pack_bf16_kernel(const uint4* __restrict__ k,
                                                        const uint4* __restrict__ v,
                                                        int tokens, int64_t pos0,
                                                        uint4* __restrict__ kc,
                                                        uint4* __restrict__ vc) {
    constexpr int k_vecs_per_tok = (k_hkv * k_d) / 8;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * k_vecs_per_tok;
    if (idx >= total) return;
    const std::size_t dst = static_cast<std::size_t>(pos0) * k_vecs_per_tok + idx;
    kc[dst] = k[idx];
    vc[dst] = v[idx];
}

__global__ void __launch_bounds__(256) pack_fp8_kernel(const uint4* __restrict__ k,
                                                       const uint4* __restrict__ v,
                                                       int tokens, int64_t pos0,
                                                       uint2* __restrict__ kc,
                                                       uint2* __restrict__ vc) {
    constexpr int k_vecs_per_tok = (k_hkv * k_d) / 8;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * k_vecs_per_tok;
    if (idx >= total) return;
    float fk[8], fv[8];
    unpack_bf16x8(k[idx], fk);
    unpack_bf16x8(v[idx], fv);
    const std::size_t dst = static_cast<std::size_t>(pos0) * k_vecs_per_tok + idx;
    kc[dst] = make_uint2(fp8x::f32x4_to_e4m3x4(fk[0], fk[1], fk[2], fk[3]),
                         fp8x::f32x4_to_e4m3x4(fk[4], fk[5], fk[6], fk[7]));
    vc[dst] = make_uint2(fp8x::f32x4_to_e4m3x4(fv[0], fv[1], fv[2], fv[3]),
                         fp8x::f32x4_to_e4m3x4(fv[4], fv[5], fv[6], fv[7]));
}

template <int M, class Codec, l2::Evict Evict, bool Tree>
void launch_lb_impl(const LbParams& p, const gpu::Facts& facts, bool use_pdl, cudaStream_t stream) {
    auto fn = lb_decode_kernel<M, Codec, Evict, Tree>;
    constexpr std::size_t k_smem = LbSmem<M, Codec>::k_bytes;
    static const int per_sm_cached = [&] {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(k_smem)));
        int per_sm = 1;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, k_nt, k_smem));
        return std::max(1, per_sm);
    }();
    const int cs = std::max(1, std::min(k_max_splits,
                                        (facts.sms > 0 ? facts.sms : 80) * per_sm_cached / k_hkv));
    cudaLaunchAttribute attrs[2]{};
    const cudaLaunchConfig_t cfg = make_attn_launch_config(k_smem, stream, attrs, cs, false, use_pdl);
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, p));
}

template <class Codec, l2::Evict Evict, bool Tree>
void launch_lb_m(int m, const LbParams& p, const gpu::Facts& facts, bool use_pdl, cudaStream_t stream) {
    switch (m) {
        case 1: launch_lb_impl<1, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        case 2: launch_lb_impl<2, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        case 3: launch_lb_impl<3, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        case 4: launch_lb_impl<4, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        case 5: launch_lb_impl<5, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        case 6: launch_lb_impl<6, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        case 7: launch_lb_impl<7, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        case 8: launch_lb_impl<8, Codec, Evict, Tree>(p, facts, use_pdl, stream); break;
        default: SEPPIA_CHECK(false, "attn::decode_lb: m must be in 1..8");
    }
}

constexpr int k_vecs_per_tok = (k_hkv * k_d) / 8;

template <class VecT>
__global__ void __launch_bounds__(k_vecs_per_tok)
compact_full_vec_kernel(VecT* __restrict__ kc, VecT* __restrict__ vc, int64_t pos0,
                        const int64_t* __restrict__ pos_dev, int path_len, uint64_t path_pack) {
    const int c = threadIdx.x;
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0;
    for (int k = 0; k < path_len; ++k) {
        const int s = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
        if (s == k) continue;
        const std::size_t src = static_cast<std::size_t>(p0 + s) * k_vecs_per_tok + c;
        const std::size_t dst = static_cast<std::size_t>(p0 + k) * k_vecs_per_tok + c;
        kc[dst] = kc[src];
        vc[dst] = vc[src];
    }
}

template <class Codec>
__global__ void __launch_bounds__(k_hkv * 32)
compact_lb_kernel(char* __restrict__ kc, char* __restrict__ vc, int64_t pos0,
                  const int64_t* __restrict__ pos_dev, int path_len, uint64_t path_pack) {
    const int g = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0;
    auto blk_k = [&](int64_t bi) {
        return kc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_key_block_bytes;
    };
    auto blk_v = [&](int64_t bi) {
        return vc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_val_block_bytes;
    };
    for (int k = 0; k < path_len; ++k) {
        const int s = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
        if (s == k) continue;
        const int64_t sp = p0 + s;
        const int64_t dp = p0 + k;
        Codec::copy_k_slot(blk_k(sp / k_lb_blk), static_cast<int>(sp % k_lb_blk),
                           blk_k(dp / k_lb_blk), static_cast<int>(dp % k_lb_blk), lane);
        Codec::copy_v_slot(blk_v(sp / k_lb_blk), static_cast<int>(sp % k_lb_blk),
                           blk_v(dp / k_lb_blk), static_cast<int>(dp % k_lb_blk), lane);
        __syncwarp();
    }
}

__global__ void __launch_bounds__(k_vecs_per_tok)
compact_ring_kernel(uint4* __restrict__ k_ring, uint4* __restrict__ v_ring,
                    int64_t* __restrict__ kpos, const uint4* __restrict__ bk_k,
                    const uint4* __restrict__ bk_v, const int64_t* __restrict__ bk_pos,
                    int64_t pos0, const int64_t* __restrict__ pos_dev, int m, int path_len,
                    uint64_t path_pack) {
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0;
    uint4* const kr = k_ring + static_cast<std::size_t>(r) * k_window * k_vecs_per_tok;
    uint4* const vr = v_ring + static_cast<std::size_t>(r) * k_window * k_vecs_per_tok;
    for (int k = 0; k < path_len; ++k) {
        const int s = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
        if (s == k) continue;
        const std::size_t src = static_cast<std::size_t>((p0 + s) & (k_window - 1)) * k_vecs_per_tok + c;
        const std::size_t dst = static_cast<std::size_t>((p0 + k) & (k_window - 1)) * k_vecs_per_tok + c;
        kr[dst] = kr[src];
        vr[dst] = vr[src];
    }
    if (bk_k != nullptr) {
        const uint4* const bk = bk_k + static_cast<std::size_t>(r) * k_max_decode_m * k_vecs_per_tok;
        const uint4* const bv = bk_v + static_cast<std::size_t>(r) * k_max_decode_m * k_vecs_per_tok;
        for (int row = path_len; row < m; ++row) {
            const std::size_t dst = static_cast<std::size_t>((p0 + row) & (k_window - 1)) * k_vecs_per_tok + c;
            kr[dst] = bk[static_cast<std::size_t>(row) * k_vecs_per_tok + c];
            vr[dst] = bv[static_cast<std::size_t>(row) * k_vecs_per_tok + c];
        }
    }
    if (c == 0 && kpos != nullptr) {
        int64_t* const kp = kpos + static_cast<std::size_t>(r) * k_window;
        for (int k = 0; k < path_len; ++k) {
            kp[(p0 + k) & (k_window - 1)] = p0 + k;
        }
        for (int row = path_len; row < m; ++row) {
            kp[(p0 + row) & (k_window - 1)] =
                bk_pos != nullptr ? bk_pos[static_cast<std::size_t>(r) * k_max_decode_m + row] : int64_t{-1};
        }
    }
}

}  // namespace

void decode_lb(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.log_scaling, "attn::decode_lb requires log_scaling=true");
    SEPPIA_CHECK((args.tree_mask == nullptr) == (args.pos_delta == nullptr),
                 "attn::decode_lb: tree_mask and pos_delta must both be null or both non-null");
    const bool use_tree = (args.tree_mask != nullptr);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;

    LbParams p{};
    p.proj = args.proj;
    p.cap = args.cache_rows;
    p.q_scale = args.q_scale;
    p.r_scale = args.r_scale;
    p.rel_proj = args.rel_proj;
    p.k_conv = args.k_conv;
    p.v_conv = args.v_conv;
    p.conv_k = args.conv_k_state;
    p.conv_v = args.conv_v_state;
    p.k_cache = static_cast<char*>(args.k_cache);
    p.v_cache = static_cast<char*>(args.v_cache);
    p.aux_cache = static_cast<char*>(args.aux_cache);
    p.pos = args.pos;
    p.counters = args.workspace.counters;
    p.part = static_cast<float*>(args.workspace.scratch);
    p.out = static_cast<__nv_bfloat16*>(args.out);
    p.zero_opaque = 0u;
    p.tree_mask = args.tree_mask;
    p.pos_delta = args.pos_delta;

    dispatch_lb_format(args.format, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        if (use_tree) {
            if (use_l2) launch_lb_m<Codec, l2::Evict::first, true>(args.m, p, facts, use_pdl, stream);
            else launch_lb_m<Codec, l2::Evict::none, true>(args.m, p, facts, use_pdl, stream);
        } else {
            if (use_l2) launch_lb_m<Codec, l2::Evict::first, false>(args.m, p, facts, use_pdl, stream);
            else launch_lb_m<Codec, l2::Evict::none, false>(args.m, p, facts, use_pdl, stream);
        }
    });
}

void pack_kv_impl(const PackKv& args, Stream stream) {
    if (args.tokens <= 0) return;
    if (args.format == kv::Format::bf16) {
        const std::size_t total = static_cast<std::size_t>(args.tokens) * (k_hkv * k_d / 8);
        pack_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint4*>(args.k), static_cast<const uint4*>(args.v), args.tokens,
            args.pos0, static_cast<uint4*>(args.k_cache), static_cast<uint4*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (args.format == kv::Format::fp8) {
        const std::size_t total = static_cast<std::size_t>(args.tokens) * (k_hkv * k_d / 8);
        pack_fp8_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint4*>(args.k), static_cast<const uint4*>(args.v), args.tokens,
            args.pos0, static_cast<uint2*>(args.k_cache), static_cast<uint2*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    dispatch_lb_format(args.format, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        const int blocks = (args.tokens * k_hkv + k_nw - 1) / k_nw;
        pack_lb_kernel<Codec><<<blocks, k_nt, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args.k), static_cast<const __nv_bfloat16*>(args.v),
            args.tokens, args.pos0, static_cast<char*>(args.k_cache),
            static_cast<char*>(args.v_cache), static_cast<char*>(args.aux_cache));
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace seppia::kernels::attn::detail

namespace seppia::kernels::attn {

void compact_kv(const CompactKv& args, Stream stream) {
    SEPPIA_CHECK(args.window == 0 || args.window == k_window,
                 "attn::compact_kv: window must be 0 or 1024");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "attn::compact_kv: m out of range");
    SEPPIA_CHECK(args.path_len >= 1 && args.path_len <= args.m,
                 "attn::compact_kv: path_len out of range");
    SEPPIA_CHECK(args.k_cache && args.v_cache, "attn::compact_kv: null cache pointer");
    SEPPIA_CHECK((args.backup_k == nullptr) == (args.backup_v == nullptr),
                 "attn::compact_kv: backup_k and backup_v must both be null or both non-null");
    uint64_t path_pack = 0ULL;
    bool identity = true;
    for (int k = 0; k < args.path_len; ++k) {
        SEPPIA_CHECK(args.path[k] < args.m, "attn::compact_kv: path index out of range");
        SEPPIA_CHECK(k == 0 || args.path[k] > args.path[k - 1],
                     "attn::compact_kv: path must be strictly increasing");
        if (args.path[k] != k) identity = false;
        path_pack |= static_cast<uint64_t>(args.path[k]) << (8 * k);
    }

    if (args.window == k_window) {
        SEPPIA_CHECK(args.format == kv::Format::bf16, "attn::compact_kv: sliding must be bf16");
        SEPPIA_CHECK(args.num_rings >= 1, "attn::compact_kv: num_rings must be positive");
        if (identity && args.path_len == args.m) return;
        detail::compact_ring_kernel<<<static_cast<unsigned>(args.num_rings), detail::k_vecs_per_tok,
                                      0, stream>>>(
            static_cast<uint4*>(args.k_cache), static_cast<uint4*>(args.v_cache), args.kpos,
            static_cast<const uint4*>(args.backup_k), static_cast<const uint4*>(args.backup_v),
            args.backup_pos, args.pos0, args.pos, args.m, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (identity) return;
    if (args.format == kv::Format::bf16) {
        detail::compact_full_vec_kernel<uint4><<<1, detail::k_vecs_per_tok, 0, stream>>>(
            static_cast<uint4*>(args.k_cache), static_cast<uint4*>(args.v_cache), args.pos0,
            args.pos, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (args.format == kv::Format::fp8) {
        detail::compact_full_vec_kernel<uint2><<<1, detail::k_vecs_per_tok, 0, stream>>>(
            static_cast<uint2*>(args.k_cache), static_cast<uint2*>(args.v_cache), args.pos0,
            args.pos, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    detail::dispatch_lb_format(args.format, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        detail::compact_lb_kernel<Codec><<<1, detail::k_hkv * 32, 0, stream>>>(
            static_cast<char*>(args.k_cache), static_cast<char*>(args.v_cache), args.pos0,
            args.pos, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace seppia::kernels::attn
