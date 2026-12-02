#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

enum class WgemmMode { up, down };

constexpr int k_fmt_nvfp4 = 0;
constexpr int k_fmt_mxfp8 = 1;
constexpr int k_tn = 128;
constexpr int k_bk = 64;
constexpr int k_as = 3;
constexpr int k_nt = 256;
constexpr int k_kch = k_bk / 8;

__constant__ float k_wgemm_e2m1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

template <int k_fmt, int k_k, int k_tm>
struct WgemmCfg {
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wk = k_fmt == k_fmt_nvfp4 ? 128 : 64;
    static constexpr int k_r = k_wk / k_bk;
    static constexpr int k_kc = k_k / k_wk;
    static constexpr int k_ws =
        k_tm <= 32 ? (k_fmt == k_fmt_nvfp4 ? 6 : 7) : (k_fmt == k_fmt_nvfp4 ? 3 : 4);
    static_assert(k_r * (k_ws - 1) >= k_as);
    static constexpr int k_wcode_bytes = k_fmt == k_fmt_nvfp4 ? k_wk / 2 : k_wk;
    static constexpr int k_wstride_bytes = k_wcode_bytes + 16;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_a_bytes = k_tm * k_bk * 2;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_nvfp4 ? 0 : k_tn * k_scale_row_bytes;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_off_tbl = (k_off_sc + k_sc_bytes + 31) / 32 * 32;
    static constexpr int k_smem = k_off_tbl + (k_fmt == k_fmt_nvfp4 ? 256 * 16 * 2 : 0);
    static_assert(k_k % k_wk == 0 && k_smem <= 101376);
};

struct WgemmArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const uint16_t* a = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
};

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ uint32_t ring_step(uint32_t off, uint32_t size, uint32_t count) {
    return off + size == size * count ? 0u : off + size;
}

template <int k_mt, int k_tm, class After>
__device__ __forceinline__ void mma_step(float (&acc)[k_tm / 16][2][4], uint32_t a_addr,
                                         const uint32_t (&a_off)[k_bk / 16],
                                         const uint32_t (&b)[k_bk / 16][2][2], After&& after) {
#pragma unroll
    for (int kk = 0; kk < k_bk / 16; ++kk) {
        uint32_t a[k_mt][4];
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            ldmatrix_x4(a[mt], a_addr + a_off[kk] + static_cast<uint32_t>(mt * 16 * k_bk * 2));
        }
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            mma_m16n8k16_bf16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_m16n8k16_bf16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

template <int k_fmt, WgemmMode k_mode, int k_k, int k_tm>
__global__ void __launch_bounds__(k_nt, 1) wgemm_fast_kernel(const WgemmArgs g) {
    constexpr int k_ks = k_k / k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * k_i : k_h;
    using C = WgemmCfg<k_fmt, k_k, k_tm>;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
    const unsigned char* tbl = smem + C::k_off_tbl;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    constexpr int k_ntiles_n = k_ne / k_tn;
    const int tile_idx = blockIdx.x / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n0 = (blockIdx.x % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint16_t* arow[k_tm / 32];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (k_mode == WgemmMode::up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_k;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * k_k;
        }
    }

    const uint16_t* asrc[k_tm / 32];
    uint32_t adst[k_tm / 32];
    int asz[k_tm / 32];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int ch = tid & 7;
        asrc[i] = arow[i] + ch * 8;
        adst[i] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(r, ch));
        asz[i] = r < n ? 16 : 0;
    }
    const uint32_t a_smem_addr = smem_addr(a_smem);
    auto load_a = [&](uint32_t stage) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            cp_async16(a_smem_addr + stage + adst[i], asrc[i], asz[i]);
            asrc[i] += k_bk;
        }
    };

    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc[k_tn * k_cpr / k_nt];
    uint32_t wdst[k_tn * k_cpr / k_nt];
#pragma unroll
    for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
        const int id = tid + i * k_nt;
        const int row = id / k_cpr;
        const int ch = id % k_cpr;
        wsrc[i] = code_tile + static_cast<int64_t>(row) * C::k_code_row_bytes + ch * 16;
        wdst[i] = static_cast<uint32_t>(row * C::k_wstride_bytes + ch * 16);
    }
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;
    auto load_w = [&](uint32_t slot) {
        unsigned char* ws = w_smem + slot;
#pragma unroll
        for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
            cp_async16(ws + wdst[i], wsrc[i]);
            wsrc[i] += C::k_wcode_bytes;
        }
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                ssrc += C::k_wk / 16;
            }
        }
    };


    for (int id = tid; id < C::k_sc_bytes / 4; id += k_nt) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::k_scale_row_bytes) * static_cast<int64_t>(C::k_scale_row_bytes) +
                      (id * 4) % C::k_scale_row_bytes);
    }
#pragma unroll
    for (int j = 0; j < C::k_ws - 1; ++j) {
        if (j < C::k_kc) load_w(static_cast<uint32_t>(j * C::k_w_bytes));
    }
#pragma unroll
    for (int j = 0; j < k_as - 1; ++j) {
        load_a(static_cast<uint32_t>(j * C::k_a_bytes));
        cp_async_commit();
    }

    const int c = lane & 3;
    const float factor = k_fmt == k_fmt_nvfp4 ? __ldg(g.factors + e) : 1.0f;
    if constexpr (k_fmt == k_fmt_nvfp4) {
        const float s = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(tid)).x;
        uint4 w[2];
        auto* wv = reinterpret_cast<uint32_t*>(w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wv[j] = pack_bf16x2((k_wgemm_e2m1[2 * j] * s) * factor,
                                (k_wgemm_e2m1[2 * j + 1] * s) * factor);
        }
        auto* dst = reinterpret_cast<uint4*>(smem + C::k_off_tbl + tid * 32);
        dst[0] = w[0];
        dst[1] = w[1];
    }

    const uint32_t sel_c = static_cast<uint32_t>(c) | (static_cast<uint32_t>(c + 4) << 4);
    const int mact = min((n + 15) / 16, k_tm / 16);
    float acc[k_tm / 16][2][4];
#pragma unroll
    for (int a = 0; a < k_tm / 16; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
    }

    using Scales = std::conditional_t<k_fmt == k_fmt_nvfp4, uint32_t[2], float[2][4]>;
    auto scales_of = [&](int ks, uint32_t slot, int part, Scales& sc) __attribute__((always_inline)) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            if constexpr (k_fmt == k_fmt_nvfp4) {
                sc[nt] = *reinterpret_cast<const uint32_t*>(w_smem + slot + row * C::k_wstride_bytes +
                                                            C::k_wcode_bytes + part * 4);
            } else {
                const uint8_t* ms = sc_smem + row * C::k_scale_row_bytes + ks * 2;
                sc[nt][0] = sc[nt][1] = exp2f(static_cast<float>(ms[0]) - 127.0f);
                sc[nt][2] = sc[nt][3] = exp2f(static_cast<float>(ms[1]) - 127.0f);
            }
        }
    };
    auto decode = [&](uint32_t slot, int part, int kk, const Scales& sc,
                      uint32_t (&b)[k_bk / 16][2][2]) __attribute__((always_inline)) {
        const unsigned char* ws = w_smem + slot;
        const int kc = part * k_bk + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            if constexpr (k_fmt == k_fmt_nvfp4) {
                const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::k_wstride_bytes + kc / 2);
                const uint32_t v = __byte_perm(wd.x, wd.y, sel_c);
                const uint32_t sb = ((sc[nt] >> (8 * kk)) & 0xFFu) << 5;
                const uint32_t t0 = *reinterpret_cast<const uint16_t*>(tbl + (((v << 1) & 0x1Eu) | sb));
                const uint32_t t1 = *reinterpret_cast<const uint16_t*>(tbl + (((v >> 3) & 0x1Eu) | sb));
                const uint32_t t2 = *reinterpret_cast<const uint16_t*>(tbl + (((v >> 7) & 0x1Eu) | sb));
                const uint32_t t3 = *reinterpret_cast<const uint16_t*>(tbl + (((v >> 11) & 0x1Eu) | sb));
                b[kk][nt][0] = __byte_perm(t0, t1, 0x5410);
                b[kk][nt][1] = __byte_perm(t2, t3, 0x5410);
            } else {
                const float s = sc[nt][kk];
                const uint4 q = *reinterpret_cast<const uint4*>(ws + row * C::k_wstride_bytes + kc);
                const uint32_t w0 = (c >> 1) ? q.y : q.x;
                const uint32_t w1 = (c >> 1) ? q.w : q.z;
                const float2 f0 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(w0 >> (16 * (c & 1))));
                const float2 f1 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(w1 >> (16 * (c & 1))));
                b[kk][nt][0] = pack_bf16x2(f0.x * s, f0.y * s);
                b[kk][nt][1] = pack_bf16x2(f1.x * s, f1.y * s);
            }
            // Fence keeps decoded B fragments in registers across interleaved MMA issue.
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };

    uint32_t b0[k_bk / 16][2][2];
    uint32_t b1[k_bk / 16][2][2];
    static_assert(k_ks % 2 == 0 && (C::k_r == 1 || C::k_r == 2) && k_ks > k_as);
    uint32_t a_off[k_bk / 16];
#pragma unroll
    for (int kk = 0; kk < k_bk / 16; ++kk) {
        a_off[kk] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, kk * 2 + (lane >> 4)));
    }
    uint32_t a_rd = 0;
    uint32_t a_wr = static_cast<uint32_t>((k_as - 1) * C::k_a_bytes);
    uint32_t w_rd = 0;
    uint32_t w_wr = static_cast<uint32_t>((C::k_ws - 1) * C::k_w_bytes);

    // Force-inline prevents fragment arrays from spilling to local stack frames on sm_86 MXFP8.
    auto kloop = [&](auto mt_c) __attribute__((always_inline)) {
        constexpr int k_mt = decltype(mt_c)::value;
        auto step = [&](int ks, auto par_c, auto dec_c, auto first_c, auto tail_c,
                        uint32_t (&bc)[k_bk / 16][2][2], uint32_t (&bn)[k_bk / 16][2][2])
                        __attribute__((always_inline)) {
            constexpr int k_part = decltype(par_c)::value % C::k_r;
            constexpr int k_part_n = (decltype(par_c)::value + 1) % C::k_r;
            constexpr bool k_dec = decltype(dec_c)::value;
            cp_async_wait<k_as - 2>();
            __syncthreads();
            if (k_part == 0 && ks / C::k_r + C::k_ws - 1 < C::k_kc) {
                load_w(w_wr);
                w_wr = ring_step(w_wr, C::k_w_bytes, C::k_ws);
            }
            if constexpr (!decltype(tail_c)::value) load_a(a_wr);
            cp_async_commit();
            a_wr = ring_step(a_wr, C::k_a_bytes, k_as);
            if constexpr (decltype(first_c)::value) {
                Scales sc0;
                scales_of(0, 0, 0, sc0);
#pragma unroll
                for (int kk = 0; kk < k_bk / 16; ++kk) decode(0, 0, kk, sc0, bc);
            }
            const uint32_t w_nx = k_part_n == 0 ? ring_step(w_rd, C::k_w_bytes, C::k_ws) : w_rd;
            Scales scn;
            if constexpr (k_dec) scales_of(ks + 1, w_nx, k_part_n, scn);
            mma_step<k_mt, k_tm>(acc, a_smem_addr + a_rd, a_off, bc, [&](int kk) {
                if constexpr (k_dec) decode(w_nx, k_part_n, kk, scn, bn);
            });
            a_rd = ring_step(a_rd, C::k_a_bytes, k_as);
            w_rd = w_nx;
        };
        using T0 = std::integral_constant<int, 0>;
        using T1 = std::integral_constant<int, 1>;
        using Y = std::true_type;
        using N = std::false_type;
        step(0, T0{}, Y{}, Y{}, N{}, b0, b1);
        step(1, T1{}, Y{}, N{}, N{}, b1, b0);
#pragma unroll 1
        for (int ks = 2; ks < k_ks - 2; ks += 2) {
            step(ks, T0{}, Y{}, N{}, N{}, b0, b1);
            step(ks + 1, T1{}, Y{}, N{}, N{}, b1, b0);
        }
        step(k_ks - 2, T0{}, Y{}, N{}, Y{}, b0, b1);
        step(k_ks - 1, T1{}, N{}, N{}, Y{}, b1, b0);
    };

    switch (mact) {
        case 1: if constexpr (1 <= k_tm / 16) kloop(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (2 <= k_tm / 16) kloop(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (3 <= k_tm / 16) kloop(std::integral_constant<int, 3>{}); break;
        case 4: if constexpr (4 <= k_tm / 16) kloop(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (5 <= k_tm / 16) kloop(std::integral_constant<int, 5>{}); break;
        case 6: if constexpr (6 <= k_tm / 16) kloop(std::integral_constant<int, 6>{}); break;
        case 7: if constexpr (7 <= k_tm / 16) kloop(std::integral_constant<int, 7>{}); break;
        default: kloop(std::integral_constant<int, k_tm / 16>{}); break;
    }
    cp_async_wait<0>();

#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half];
                const float c1 = acc[mt][nt][2 * half + 1];
                if constexpr (k_mode == WgemmMode::up) {
                    g.out[static_cast<std::size_t>(pb + row) * k_i + (n0 + cl) / 2] =
                        f32_to_bf16_bits(softcapped_swiglu(c0, c1));
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * k_h + n0 +
                                                 cl) = pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <weights::ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_k, int k_tm>
__global__ void __launch_bounds__(k_nt) wgemm_generic_kernel(const WgemmArgs g) {
    constexpr int k_ks = k_k / k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * k_i : k_h;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);

    __shared__ __align__(128) uint16_t a_smem[k_tm * k_bk];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int tile_idx = blockIdx.x / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n_tile = blockIdx.x % k_ntiles_n;
    const int n0 = n_tile * k_tn;
    const int mact = min((n + 15) / 16, k_tm / 16);

    std::size_t global_row[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int row = 0;
        if constexpr (k_mode == WgemmMode::up && k_split) {
            const int pair_row = n_tile * 64 + warp * 8 + (lane >> 2);
            row = nt == 0 ? pair_row : (k_i + pair_row);
        } else {
            row = n0 + warp * 16 + nt * 8 + (lane >> 2);
        }
        global_row[nt] = static_cast<std::size_t>(e) * k_ne + row;
    }

    const uint16_t* arow[k_tm / 32];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (k_mode == WgemmMode::up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_k;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * k_k;
        }
    }

    uint32_t a_off[k_bk / 16];
#pragma unroll
    for (int kk = 0; kk < k_bk / 16; ++kk) {
        a_off[kk] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, kk * 2 + (lane >> 4)));
    }
    const uint32_t a_smem_addr = smem_addr(a_smem);

    float acc[k_tm / 16][2][4];
#pragma unroll
    for (int a = 0; a < k_tm / 16; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
    }

    for (int ks = 0; ks < k_ks; ++ks) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int ch = tid & 7;
            auto* dst = reinterpret_cast<uint4*>(a_smem + swizzle_chunk<k_kch>(r, ch));
            if (r < n) {
                *dst = *reinterpret_cast<const uint4*>(arow[i] + ks * k_bk + ch * 8);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int chunk32 = ks * 2 + sub;
            uint32_t w16[2][16];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                decode_row_chunk32<k_fmt>(g.codes + global_row[nt] * k_rb, g.scales, g.factors, e,
                                          global_row[nt], k_k, chunk32, w16[nt]);
            }
            auto sel4 = [c](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
                return c == 0 ? v0 : (c == 1 ? v1 : (c == 2 ? v2 : v3));
            };
#pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                const int kk = sub * 2 + sk;
                const uint32_t b00 =
                    sel4(w16[0][sk * 8 + 0], w16[0][sk * 8 + 1], w16[0][sk * 8 + 2], w16[0][sk * 8 + 3]);
                const uint32_t b01 =
                    sel4(w16[0][sk * 8 + 4], w16[0][sk * 8 + 5], w16[0][sk * 8 + 6], w16[0][sk * 8 + 7]);
                const uint32_t b10 =
                    sel4(w16[1][sk * 8 + 0], w16[1][sk * 8 + 1], w16[1][sk * 8 + 2], w16[1][sk * 8 + 3]);
                const uint32_t b11 =
                    sel4(w16[1][sk * 8 + 4], w16[1][sk * 8 + 5], w16[1][sk * 8 + 6], w16[1][sk * 8 + 7]);
#pragma unroll
                for (int mt = 0; mt < k_tm / 16; ++mt) {
                    if (mt >= mact) break;
                    uint32_t a_frag[4];
                    ldmatrix_x4(a_frag, a_smem_addr + a_off[kk] +
                                            static_cast<uint32_t>(mt * 16 * k_bk * 2));
                    mma_m16n8k16_bf16(acc[mt][0], a_frag, b00, b01);
                    mma_m16n8k16_bf16(acc[mt][1], a_frag, b10, b11);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int pair_base = n_tile * 64 + warp * 8 + c * 2;
                const float g0 = acc[mt][0][2 * half];
                const float u0 = acc[mt][1][2 * half];
                const float g1 = acc[mt][0][2 * half + 1];
                const float u1 = acc[mt][1][2 * half + 1];
                uint16_t* dst = g.out + static_cast<std::size_t>(pb + row) * k_i + pair_base;
                dst[0] = f32_to_bf16_bits(softcapped_swiglu(g0, u0));
                dst[1] = f32_to_bf16_bits(softcapped_swiglu(g1, u1));
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half];
                    const float c1 = acc[mt][nt][2 * half + 1];
                    if constexpr (k_mode == WgemmMode::up) {
                        g.out[static_cast<std::size_t>(pb + row) * k_i + (n0 + cl) / 2] =
                            f32_to_bf16_bits(softcapped_swiglu(c0, c1));
                    } else {
                        const int dst = g.w.pair_dst[pb + row];
                        *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * k_h +
                                                     n0 + cl) = pack_bf16x2(c0, c1);
                    }
                }
            }
        }
    }
}

template <int k_fmt, int k_k>
struct Wgemm64Cfg {
    static constexpr int k_tm = 64;
    static constexpr int k_as64 = 2;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wk = k_fmt == k_fmt_nvfp4 ? 128 : 64;
    static constexpr int k_r = k_wk / k_bk;
    static constexpr int k_kc = k_k / k_wk;
    static constexpr int k_ws = 2;
    static constexpr int k_wcode_bytes = k_fmt == k_fmt_nvfp4 ? k_wk / 2 : k_wk;
    static constexpr int k_wstride_bytes = k_wcode_bytes + 16;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_a_bytes = k_tm * k_bk * 2;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_nvfp4 ? 0 : k_tn * k_scale_row_bytes;
    static constexpr int k_off_w = k_as64 * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_off_tbl = (k_off_sc + k_sc_bytes + 31) / 32 * 32;
    static constexpr int k_smem = k_off_tbl + (k_fmt == k_fmt_nvfp4 ? 256 * 16 * 2 : 0);
    static_assert(k_k % k_wk == 0 && k_smem <= 49152);
};

template <int k_fmt, int k_k>
__global__ void __launch_bounds__(k_nt, 2) wgemm_down_sm89_64_kernel(const WgemmArgs g) {
    constexpr int k_tm = 64;
    constexpr int k_ks = k_k / k_bk;
    constexpr int k_ne = k_h;
    using C = Wgemm64Cfg<k_fmt, k_k>;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
    const unsigned char* tbl = smem + C::k_off_tbl;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    constexpr int k_ntiles_n = k_ne / k_tn;
    const int m_half = blockIdx.x & 1;
    const int blk = blockIdx.x >> 1;
    const int tile_idx = blk / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int m0 = m_half * k_tm;
    if (m0 >= tile.pairs) return;
    const int e = tile.expert;
    const int pb = tile.pair_begin + m0;
    const int n = min(k_tm, tile.pairs - m0);
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint16_t* asrc[2];
    uint32_t adst[2];
    int asz[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int ch = tid & 7;
        const int rr = r < n ? r : 0;
        const uint16_t* arow = g.a + static_cast<std::size_t>(pb + rr) * k_k;
        asrc[i] = arow + ch * 8;
        adst[i] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(r, ch));
        asz[i] = r < n ? 16 : 0;
    }
    const uint32_t a_smem_addr = smem_addr(a_smem);
    auto load_a = [&](uint32_t stage) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async16(a_smem_addr + stage + adst[i], asrc[i], asz[i]);
            asrc[i] += k_bk;
        }
    };

    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc[k_tn * k_cpr / k_nt];
    uint32_t wdst[k_tn * k_cpr / k_nt];
#pragma unroll
    for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
        const int id = tid + i * k_nt;
        const int row = id / k_cpr;
        const int ch = id % k_cpr;
        wsrc[i] = code_tile + static_cast<int64_t>(row) * C::k_code_row_bytes + ch * 16;
        wdst[i] = static_cast<uint32_t>(row * C::k_wstride_bytes + ch * 16);
    }
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;
    auto load_w = [&](uint32_t slot) __attribute__((always_inline)) {
        unsigned char* ws = w_smem + slot;
#pragma unroll
        for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
            cp_async16(ws + wdst[i], wsrc[i]);
            wsrc[i] += C::k_wcode_bytes;
        }
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                ssrc += C::k_wk / 16;
            }
        }
    };

    for (int id = tid; id < C::k_sc_bytes / 4; id += k_nt) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::k_scale_row_bytes) * static_cast<int64_t>(C::k_scale_row_bytes) +
                      (id * 4) % C::k_scale_row_bytes);
    }
    load_w(0u);
    load_a(0u);
    cp_async_commit();

    const int c = lane & 3;
    const float factor = k_fmt == k_fmt_nvfp4 ? __ldg(g.factors + e) : 1.0f;
    if constexpr (k_fmt == k_fmt_nvfp4) {
        const float s = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(tid)).x;
        uint4 w[2];
        auto* wv = reinterpret_cast<uint32_t*>(w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wv[j] = pack_bf16x2((k_wgemm_e2m1[2 * j] * s) * factor,
                                (k_wgemm_e2m1[2 * j + 1] * s) * factor);
        }
        auto* dst = reinterpret_cast<uint4*>(smem + C::k_off_tbl + tid * 32);
        dst[0] = w[0];
        dst[1] = w[1];
    }

    const uint32_t sel_c = static_cast<uint32_t>(c) | (static_cast<uint32_t>(c + 4) << 4);
    const int mact = min((n + 15) / 16, 4);
    float acc[4][2][4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
    }

    using Scales = std::conditional_t<k_fmt == k_fmt_nvfp4, uint32_t[2], __nv_bfloat162[2][2]>;
    auto scales_of = [&](int ks, uint32_t slot, int part, Scales& sc) __attribute__((always_inline)) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            if constexpr (k_fmt == k_fmt_nvfp4) {
                sc[nt] = *reinterpret_cast<const uint32_t*>(w_smem + slot + row * C::k_wstride_bytes +
                                                            C::k_wcode_bytes + part * 4);
            } else {
                const uint8_t* ms = sc_smem + row * C::k_scale_row_bytes + ks * 2;
                const uint8_t s0 = ms[0];
                const uint8_t s1 = ms[1];
                sc[nt][0] = __bfloat162bfloat162(__ushort_as_bfloat16(
                    s0 ? static_cast<uint16_t>(static_cast<uint32_t>(s0) << 7) : static_cast<uint16_t>(0x0040u)));
                sc[nt][1] = __bfloat162bfloat162(__ushort_as_bfloat16(
                    s1 ? static_cast<uint16_t>(static_cast<uint32_t>(s1) << 7) : static_cast<uint16_t>(0x0040u)));
            }
        }
    };
    auto decode_one = [&](uint32_t slot, int part, int kk, const Scales& sc,
                          uint32_t (&b)[2][2]) __attribute__((always_inline)) {
        const unsigned char* ws = w_smem + slot;
        const int kc = part * k_bk + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            if constexpr (k_fmt == k_fmt_nvfp4) {
                const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::k_wstride_bytes + kc / 2);
                const uint32_t v = __byte_perm(wd.x, wd.y, sel_c);
                const uint32_t sb = ((sc[nt] >> (8 * kk)) & 0xFFu) << 5;
                const uint32_t t0 = *reinterpret_cast<const uint16_t*>(tbl + (((v << 1) & 0x1Eu) | sb));
                const uint32_t t1 = *reinterpret_cast<const uint16_t*>(tbl + (((v >> 3) & 0x1Eu) | sb));
                const uint32_t t2 = *reinterpret_cast<const uint16_t*>(tbl + (((v >> 7) & 0x1Eu) | sb));
                const uint32_t t3 = *reinterpret_cast<const uint16_t*>(tbl + (((v >> 11) & 0x1Eu) | sb));
                b[nt][0] = __byte_perm(t0, t1, 0x5410);
                b[nt][1] = __byte_perm(t2, t3, 0x5410);
            } else {
                const __nv_bfloat162 s = sc[nt][kk >> 1];
                const uint4 q = *reinterpret_cast<const uint4*>(ws + row * C::k_wstride_bytes + kc);
                const uint32_t w0 = (c >> 1) ? q.y : q.x;
                const uint32_t w1 = (c >> 1) ? q.w : q.z;
                const int sh = 16 * (c & 1);
                b[nt][0] = mxfp8_pair_bf16x2(w0 >> sh, 0x4140u, s);
                b[nt][1] = mxfp8_pair_bf16x2(w1 >> sh, 0x4140u, s);
            }
            asm volatile("" : "+r"(b[nt][0]), "+r"(b[nt][1]));
        }
    };

    uint32_t a_off[k_bk / 16];
#pragma unroll
    for (int kk = 0; kk < k_bk / 16; ++kk) {
        a_off[kk] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, kk * 2 + (lane >> 4)));
    }

    auto kloop = [&](auto mt_c) __attribute__((always_inline)) {
        constexpr int k_mt = decltype(mt_c)::value;
        uint32_t a_rd = 0;
        uint32_t w_rd = 0;
        cp_async_wait<0>();
        __syncthreads();

        for (int ks = 0; ks < k_ks; ++ks) {
            const uint32_t a_wr = a_rd ^ static_cast<uint32_t>(C::k_a_bytes);
            const uint32_t w_wr = w_rd ^ static_cast<uint32_t>(C::k_w_bytes);
            const int part = ks % C::k_r;
            if (ks + 1 < k_ks) {
                load_a(a_wr);
                if (part == 0 && (ks / C::k_r) + 1 < C::k_kc) load_w(w_wr);
                cp_async_commit();
            }
            Scales sc;
            scales_of(ks, w_rd, part, sc);
            uint32_t bc[2][2];
            uint32_t bn[2][2];
            decode_one(w_rd, part, 0, sc, bc);
            const uint32_t a_stage = a_smem_addr + a_rd;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t a[k_mt][4];
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    ldmatrix_x4(a[mt], a_stage + a_off[kk] + static_cast<uint32_t>(mt * 16 * k_bk * 2));
                }
                if (kk < 3) decode_one(w_rd, part, kk + 1, sc, (kk & 1) ? bc : bn);
                const auto& cur = (kk & 1) ? bn : bc;
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    mma_m16n8k16_bf16(acc[mt][0], a[mt], cur[0][0], cur[0][1]);
                    mma_m16n8k16_bf16(acc[mt][1], a[mt], cur[1][0], cur[1][1]);
                }
            }
            if (ks + 1 < k_ks) {
                cp_async_wait<0>();
                __syncthreads();
                a_rd = a_wr;
                if ((ks + 1) % C::k_r == 0) w_rd = w_wr;
            }
        }
    };

    switch (mact) {
        case 1: kloop(std::integral_constant<int, 1>{}); break;
        case 2: kloop(std::integral_constant<int, 2>{}); break;
        case 3: kloop(std::integral_constant<int, 3>{}); break;
        default: kloop(std::integral_constant<int, 4>{}); break;
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half];
                const float c1 = acc[mt][nt][2 * half + 1];
                const int dst = g.w.pair_dst[pb + row];
                *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * k_h + n0 +
                                             cl) = pack_bf16x2(c0, c1);
            }
        }
    }
}

struct TileSpan {
    int expert = 0;
    int pair_begin = 0;
    int pairs = 0;
    bool active = false;
};

__device__ __forceinline__ TileSpan resolve_paired_tile(const RouteWork& w, int tile_idx, int tr) {
    const int tiles_n = *w.tiles_n;
    if (tile_idx >= tiles_n) return {};
    const TileDesc t0 = w.tiles[tile_idx];
    int run_pos = 0;
    int cur_pb = t0.pair_begin;
    for (int prev = tile_idx - 1; prev >= 0; --prev) {
        const TileDesc tp = w.tiles[prev];
        if (tp.expert != t0.expert || tp.pair_begin + tp.pairs != cur_pb) break;
        cur_pb = tp.pair_begin;
        ++run_pos;
    }
    if ((run_pos & 1) != 0) return {};
    int pairs = t0.pairs;
    if (tile_idx + 1 < tiles_n) {
        const TileDesc t1 = w.tiles[tile_idx + 1];
        if (t1.expert == t0.expert && t1.pair_begin == t0.pair_begin + t0.pairs &&
            pairs + t1.pairs <= 2 * tr) {
            pairs += t1.pairs;
        }
    }
    return TileSpan{t0.expert, t0.pair_begin, pairs, true};
}

template <int k_fmt, int k_k, int k_tm>
struct WgemmSmallCfg {
    static constexpr int k_as2 = 2;
    static constexpr int k_ws = k_fmt == k_fmt_nvfp4 ? 2 : 3;
    static constexpr int k_min_blocks = (k_tm <= 32 && k_fmt == k_fmt_nvfp4) ? 3 : 2;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wk = k_fmt == k_fmt_nvfp4 ? 128 : 64;
    static constexpr int k_wcode_bytes = k_fmt == k_fmt_nvfp4 ? k_wk / 2 : k_wk;
    static constexpr int k_wstride_bytes = k_wcode_bytes + 16;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_a_bytes = k_tm * k_bk * 2;
    static constexpr int k_off_w = k_as2 * k_a_bytes;
    static constexpr int k_smem = k_off_w + k_ws * k_w_bytes;
    static_assert(k_k % k_wk == 0 && k_smem <= 49152);
};

template <int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_pair>
__global__ void __launch_bounds__(k_nt, WgemmSmallCfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_small_kernel(const WgemmArgs g) {
    constexpr int k_ks = k_k / k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * k_i : k_h;
    constexpr int k_ntiles_n = k_ne / k_tn;
    using C = WgemmSmallCfg<k_fmt, k_k, k_tm>;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;
    const int base_lane = lane & ~3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / k_ntiles_n;
    int e = 0;
    int pb = 0;
    int n = 0;
    if constexpr (k_pair) {
        const TileSpan sp = resolve_paired_tile(g.w, tile_idx, 32);
        if (!sp.active) return;
        e = sp.expert;
        pb = sp.pair_begin;
        n = sp.pairs;
    } else {
        if (tile_idx >= *g.w.tiles_n) return;
        const TileDesc td = g.w.tiles[tile_idx];
        e = td.expert;
        pb = td.pair_begin;
        n = td.pairs;
    }
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint16_t* asrc[k_tm / 32];
    uint32_t adst[k_tm / 32];
    int asz[k_tm / 32];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int ch = tid & 7;
        const int rr = r < n ? r : 0;
        const uint16_t* arow = k_mode == WgemmMode::up
                                   ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_k)
                                   : (g.a + static_cast<std::size_t>(pb + rr) * k_k);
        asrc[i] = arow + ch * 8;
        adst[i] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(r, ch));
        asz[i] = r < n ? 16 : 0;
    }
    const uint32_t a_smem_addr = smem_addr(a_smem);
    auto load_a = [&](uint32_t stage) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            cp_async16(a_smem_addr + stage + adst[i], asrc[i], asz[i]);
            asrc[i] += k_bk;
        }
    };

    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc[k_tn * k_cpr / k_nt];
    uint32_t wdst[k_tn * k_cpr / k_nt];
#pragma unroll
    for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
        const int id = tid + i * k_nt;
        const int row = id / k_cpr;
        const int ch = id % k_cpr;
        wsrc[i] = code_tile + static_cast<int64_t>(row) * C::k_code_row_bytes + ch * 16;
        wdst[i] = static_cast<uint32_t>(row * C::k_wstride_bytes + ch * 16);
    }
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;
    auto load_w = [&](uint32_t slot) __attribute__((always_inline)) {
        unsigned char* ws = w_smem + slot;
#pragma unroll
        for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
            cp_async16(ws + wdst[i], wsrc[i]);
            wsrc[i] += C::k_wcode_bytes;
        }
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                ssrc += C::k_wk / 16;
            }
        }
    };

    load_w(0u);
    load_a(0u);
    cp_async_commit();
    if constexpr (k_fmt == k_fmt_mxfp8) {
        load_w(static_cast<uint32_t>(C::k_w_bytes));
        cp_async_commit();
    }

    const float factor = k_fmt == k_fmt_nvfp4 ? __ldg(g.factors + e) : 1.0f;
    const float m_lo = c == 0 ? 0.0f : (c == 1 ? 1.0f : (c == 2 ? 2.0f : 4.0f));
    const float m_hi = c == 0 ? 0.5f : (c == 1 ? 1.5f : (c == 2 ? 3.0f : 6.0f));
    const uint32_t sel_c = static_cast<uint32_t>(c) | (static_cast<uint32_t>(c + 4) << 4);

    const int mact = min((n + 15) / 16, k_tm / 16);
    float acc[k_tm / 16][2][4];
#pragma unroll
    for (int a = 0; a < k_tm / 16; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
    }

    uint32_t a_off[k_bk / 16];
#pragma unroll
    for (int kk = 0; kk < k_bk / 16; ++kk) {
        a_off[kk] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, kk * 2 + (lane >> 4)));
    }

    using Scales = std::conditional_t<k_fmt == k_fmt_nvfp4, float[2][4], float[2][2]>;
    auto scales_of = [&](int ks, const unsigned char* ws, int part, Scales& sc)
                         __attribute__((always_inline)) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            if constexpr (k_fmt == k_fmt_nvfp4) {
                const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                    ws + row * C::k_wstride_bytes + C::k_wcode_bytes + part * 4);
                const float2 f01 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(raw & 0xFFFFu));
                const float2 f23 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(raw >> 16));
                sc[nt][0] = f01.x;
                sc[nt][1] = f01.y;
                sc[nt][2] = f23.x;
                sc[nt][3] = f23.y;
            } else {
                const uint16_t ms = __ldg(reinterpret_cast<const uint16_t*>(
                    scale_tile + static_cast<int64_t>(row) * C::k_scale_row_bytes + ks * 2));
                const uint8_t s0 = static_cast<uint8_t>(ms & 0xFFu);
                const uint8_t s1 = static_cast<uint8_t>(ms >> 8);
                sc[nt][0] = __uint_as_float(s0 ? (static_cast<uint32_t>(s0) << 23) : 0x00400000u);
                sc[nt][1] = __uint_as_float(s1 ? (static_cast<uint32_t>(s1) << 23) : 0x00400000u);
            }
        }
    };

    auto decode_one = [&](const unsigned char* ws, int part, int kk, const Scales& sc,
                          uint32_t (&b)[2][2]) __attribute__((always_inline)) {
        const int kc = part * k_bk + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            if constexpr (k_fmt == k_fmt_nvfp4) {
                const float s = sc[nt][kk];
                const uint32_t wc = pack_bf16x2_rn((m_lo * s) * factor, (m_hi * s) * factor);
                const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, wc, base_lane | 0);
                const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, wc, base_lane | 1);
                const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, wc, base_lane | 2);
                const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, wc, base_lane | 3);
                const uint32_t l0 = prmt(w0, w1, 0x6420u);
                const uint32_t l1 = prmt(w2, w3, 0x6420u);
                const uint32_t h0 = prmt(w0, w1, 0x7531u);
                const uint32_t h1 = prmt(w2, w3, 0x7531u);
                const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::k_wstride_bytes + kc / 2);
                const uint32_t v = __byte_perm(wd.x, wd.y, sel_c);
                const uint32_t sel = v & 0x7777u;
                const uint32_t lo = prmt(l0, l1, sel);
                uint32_t hi = prmt(h0, h1, sel);
                const uint32_t sg = prmt(v, 0u, 0x1100u);
                hi ^= ((sg << 4) & 0x00800080u) | (sg & 0x80008000u);
                b[nt][0] = prmt(lo, hi, 0x5140u);
                b[nt][1] = prmt(lo, hi, 0x7362u);
            } else {
                const float s = sc[nt][kk >> 1];
                const uint4 q = *reinterpret_cast<const uint4*>(ws + row * C::k_wstride_bytes + kc);
                const uint32_t w0 = (c >> 1) ? q.y : q.x;
                const uint32_t w1 = (c >> 1) ? q.w : q.z;
                const float2 f0 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(w0 >> (16 * (c & 1))));
                const float2 f1 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(w1 >> (16 * (c & 1))));
                b[nt][0] = pack_bf16x2_rn(f0.x * s, f0.y * s);
                b[nt][1] = pack_bf16x2_rn(f1.x * s, f1.y * s);
            }
            // Fence keeps decoded B fragments in registers across interleaved MMA issue.
            asm volatile("" : "+r"(b[nt][0]), "+r"(b[nt][1]));
        }
    };

    auto kloop = [&](auto mt_c) __attribute__((always_inline)) {
        constexpr int k_mt = decltype(mt_c)::value;
        auto run_slice = [&](int ks, uint32_t a_stage, const unsigned char* ws, int part)
                             __attribute__((always_inline)) {
            Scales sc;
            scales_of(ks, ws, part, sc);
            uint32_t bc[2][2];
            uint32_t bn[2][2];
            decode_one(ws, part, 0, sc, bc);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t a[k_mt][4];
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    ldmatrix_x4(a[mt], a_stage + a_off[kk] + static_cast<uint32_t>(mt * 16 * k_bk * 2));
                }
                if (kk < 3) decode_one(ws, part, kk + 1, sc, (kk & 1) ? bc : bn);
                const auto& cur = (kk & 1) ? bn : bc;
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    mma_m16n8k16_bf16(acc[mt][0], a[mt], cur[0][0], cur[0][1]);
                    mma_m16n8k16_bf16(acc[mt][1], a[mt], cur[1][0], cur[1][1]);
                }
            }
        };

        if constexpr (k_fmt == k_fmt_nvfp4) {
            constexpr int k_kc = k_k / C::k_wk;
            cp_async_wait<0>();
            __syncthreads();
            uint32_t w_rd = 0u;
#pragma unroll 1
            for (int kc = 0; kc < k_kc; ++kc) {
                const uint32_t w_wr = w_rd ^ static_cast<uint32_t>(C::k_w_bytes);
                const bool has_next_w = kc + 1 < k_kc;
                load_a(static_cast<uint32_t>(C::k_a_bytes));
                cp_async_commit();
                if (has_next_w) {
                    load_w(w_wr);
                    cp_async_commit();
                }
                run_slice(kc * 2, a_smem_addr, w_smem + w_rd, 0);
                if (has_next_w) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();

                if (has_next_w) {
                    load_a(0u);
                    cp_async_commit();
                }
                run_slice(kc * 2 + 1, a_smem_addr + static_cast<uint32_t>(C::k_a_bytes),
                          w_smem + w_rd, 1);
                if (has_next_w) {
                    cp_async_wait<0>();
                    __syncthreads();
                    w_rd = w_wr;
                }
            }
        } else {
            cp_async_wait<1>();
            __syncthreads();
            uint32_t a_rd = 0u;
            uint32_t w_rd = 0u;
            uint32_t w_wr = static_cast<uint32_t>(2 * C::k_w_bytes);
#pragma unroll 1
            for (int ks = 0; ks < k_ks; ++ks) {
                const uint32_t a_wr = a_rd ^ static_cast<uint32_t>(C::k_a_bytes);
                if (ks + 1 < k_ks) {
                    load_a(a_wr);
                    cp_async_commit();
                }
                if (ks + 2 < k_ks) {
                    load_w(w_wr);
                    w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), 3u);
                    cp_async_commit();
                }
                run_slice(ks, a_smem_addr + a_rd, w_smem + w_rd, 0);
                if (ks + 1 < k_ks) {
                    if (ks + 2 < k_ks) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    a_rd = a_wr;
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), 3u);
                }
            }
        }
    };

    switch (mact) {
        case 1: if constexpr (1 <= k_tm / 16) kloop(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (2 <= k_tm / 16) kloop(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (3 <= k_tm / 16) kloop(std::integral_constant<int, 3>{}); break;
        default: kloop(std::integral_constant<int, k_tm / 16>{}); break;
    }

#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half];
                const float c1 = acc[mt][nt][2 * half + 1];
                if constexpr (k_mode == WgemmMode::up) {
                    g.out[static_cast<std::size_t>(pb + row) * k_i + (n0 + cl) / 2] =
                        f32_to_bf16_bits(softcapped_swiglu(c0, c1));
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * k_h + n0 +
                                                 cl) = pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_pair>
void launch_small(const WgemmArgs& g, int grid, Stream stream) {
    constexpr int k_smem = WgemmSmallCfg<k_fmt, k_k, k_tm>::k_smem;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_small_kernel<k_fmt, k_mode, k_k, k_tm, k_pair>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
    CUDA_CHECK(attr);
    wgemm_small_kernel<k_fmt, k_mode, k_k, k_tm, k_pair>
        <<<static_cast<unsigned>(grid), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <int k_fmt, int k_k>
void launch_down_sm89_64(const WgemmArgs& g, int grid, Stream stream) {
    constexpr int k_smem = Wgemm64Cfg<k_fmt, k_k>::k_smem;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_down_sm89_64_kernel<k_fmt, k_k>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        k_smem);
    CUDA_CHECK(attr);
    wgemm_down_sm89_64_kernel<k_fmt, k_k><<<static_cast<unsigned>(grid * 2), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <int k_fmt, WgemmMode k_mode, int k_k, int k_tm>
void launch_fast(const WgemmArgs& g, int grid, Stream stream) {
    constexpr int k_smem = WgemmCfg<k_fmt, k_k, k_tm>::k_smem;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_fast_kernel<k_fmt, k_mode, k_k, k_tm>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        k_smem);
    CUDA_CHECK(attr);
    wgemm_fast_kernel<k_fmt, k_mode, k_k, k_tm><<<static_cast<unsigned>(grid), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <weights::ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_k>
void launch_generic(const WgemmArgs& g, int tr, int grid, Stream stream) {
    if (tr == 32) {
        wgemm_generic_kernel<k_fmt, k_mode, k_split, k_k, 32>
            <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
    } else {
        wgemm_generic_kernel<k_fmt, k_mode, k_split, k_k, 128>
            <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <WgemmMode k_mode, int k_k>
void dispatch_generic(weights::ExpertFormat fmt, bool split, const WgemmArgs& g, int tr, int grid,
                      Stream stream) {
    auto run_fmt = [&](auto fmt_tag) {
        constexpr weights::ExpertFormat k_f = decltype(fmt_tag)::value;
        if constexpr (k_k % expert_block_qk(k_f) == 0) {
            if (split) launch_generic<k_f, k_mode, true, k_k>(g, tr, grid, stream);
            else launch_generic<k_f, k_mode, false, k_k>(g, tr, grid, stream);
        } else {
            SEPPIA_UNREACHABLE();
        }
    };
    switch (fmt) {
        case weights::ExpertFormat::nvfp4:  run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::nvfp4>{}); break;
        case weights::ExpertFormat::mxfp8:  run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::mxfp8>{}); break;
        case weights::ExpertFormat::bf16:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::bf16>{}); break;
        case weights::ExpertFormat::fp8:    run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::fp8>{}); break;
        case weights::ExpertFormat::int8:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::int8>{}); break;
        case weights::ExpertFormat::q4_0:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q4_0>{}); break;
        case weights::ExpertFormat::q5_0:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q5_0>{}); break;
        case weights::ExpertFormat::q8_0:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q8_0>{}); break;
        case weights::ExpertFormat::q4_k:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q4_k>{}); break;
        case weights::ExpertFormat::q5_k:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q5_k>{}); break;
        case weights::ExpertFormat::q6_k:   run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q6_k>{}); break;
        case weights::ExpertFormat::iq4_nl: run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::iq4_nl>{}); break;
        case weights::ExpertFormat::iq4_xs: run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::iq4_xs>{}); break;
        case weights::ExpertFormat::mxfp4:  run_fmt(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::mxfp4>{}); break;
    }
}

bool fast_smem_fits(const gpu::Facts& facts, int smem_bytes) noexcept {
    return facts.smem_block_optin_bytes == 0 || facts.smem_block_optin_bytes >= smem_bytes;
}

template <WgemmMode k_mode, int k_k>
bool try_launch_fast(weights::ExpertFormat fmt, const WgemmArgs& g, int tokens, int tr, int grid,
                     const gpu::Facts& facts, Stream stream) {
    auto try_fmt = [&](auto fmt_c) -> bool {
        constexpr int k_fmt = decltype(fmt_c)::value;
        if constexpr (k_mode == WgemmMode::down) {
            if (facts.has_fp8 && tr == 128 && fast_smem_fits(facts, Wgemm64Cfg<k_fmt, k_k>::k_smem)) {
                launch_down_sm89_64<k_fmt, k_k>(g, grid, stream);
                return true;
            }
        }
        if (tr == 32) {
            if (tokens <= 320 && fast_smem_fits(facts, WgemmSmallCfg<k_fmt, k_k, 32>::k_smem)) {
                launch_small<k_fmt, k_mode, k_k, 32, false>(g, grid, stream);
                return true;
            }
            if (fast_smem_fits(facts, WgemmSmallCfg<k_fmt, k_k, 64>::k_smem)) {
                launch_small<k_fmt, k_mode, k_k, 64, true>(g, grid, stream);
                return true;
            }
        }
        const int need_smem =
            tr == 32 ? WgemmCfg<k_fmt, k_k, 32>::k_smem : WgemmCfg<k_fmt, k_k, 128>::k_smem;
        if (!fast_smem_fits(facts, need_smem)) return false;
        if (tr == 32) launch_fast<k_fmt, k_mode, k_k, 32>(g, grid, stream);
        else launch_fast<k_fmt, k_mode, k_k, 128>(g, grid, stream);
        return true;
    };
    if (fmt == weights::ExpertFormat::nvfp4) return try_fmt(std::integral_constant<int, k_fmt_nvfp4>{});
    if (fmt == weights::ExpertFormat::mxfp8) return try_fmt(std::integral_constant<int, k_fmt_mxfp8>{});
    return false;
}


// 4 packed E2M1 nibbles -> 4 scaled E4M3 bytes via 1 prmt.b32 magnitude LUT + sign scatter.
__device__ __forceinline__ uint32_t e2m1x4_lut_e4m3x4(uint32_t u16, uint32_t lut_lo,
                                                      uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t s = prmt(u16, 0u, 0x1100u);
    return mag | ((s << 4) & 0x00800080u) | (s & 0x80008000u);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 e4m3, b=2x4 e4m3.
__device__ __forceinline__ void mma_m16n8k32_e4m3_z(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    const float z = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return __uint_as_float(s ? (static_cast<uint32_t>(s) << 23) : 0x00400000u);
}

__device__ __forceinline__ uint32_t f32x4_to_i8x4(float a, float b, float c, float d,
                                                  float inv_s) {
    auto cvt = [inv_s](float v) __attribute__((always_inline)) -> uint32_t {
        const int q = min(127, max(-127, __float2int_rn(v * inv_s)));
        return static_cast<uint32_t>(q) & 0xFFu;
    };
    return cvt(a) | (cvt(b) << 8) | (cvt(c) << 16) | (cvt(d) << 24);
}

// Positive E4M3 byte (0x00..0x7E) -> exact FP32 on INT32/FP32 pipes (zero HMUL2/HADD2/subnormals).
__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + 0x3C000000u);
    const float sub = __uint_as_float(0x3C800000u | (u << 20)) - __uint_as_float(0x3C800000u);
    return u >= 8u ? norm : sub;
}

// |t| <= 128*127*120 = 1,950,720 < 2^22: adding 0x4B400000 (1.5*2^23) is bit-exact via IADD3+FADD (no XU I2FP).
__device__ __forceinline__ float s32_to_f32_fast(int32_t t) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(t)) - 12582912.0f;
}

// m*r in [0, 120]: FFMA(m, r, 1.5*2^23) rounds-to-nearest-even into byte 0; prmt packs without XU F2I.
__device__ __forceinline__ uint32_t e2m1_lut_u8x4(float m0, float m1, float m2, float m3,
                                                  float r) {
    const uint32_t u0 = __float_as_uint(fmaf(m0, r, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(m1, r, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(m2, r, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(m3, r, 12582912.0f));
    return prmt(prmt(u0, u1, 0x0040u), prmt(u2, u3, 0x0040u), 0x5410u);
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t max_u8x4(uint32_t x) {
    const uint32_t a = max(x & 0xFFu, (x >> 8) & 0xFFu);
    const uint32_t b = max((x >> 16) & 0xFFu, x >> 24);
    return max(a, b);
}

// 4 packed E2M1 nibbles -> 4 s8 via magnitude prmt LUT + borrow-free two's-complement negate (mag in [0,120]).
__device__ __forceinline__ uint32_t e2m1x4_lut_s8x4(uint32_t u16, uint32_t lut_lo,
                                                    uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t neg = (0x80808080u - mag) ^ 0x80808080u;
    const uint32_t smask = prmt(0x0000FF00u, 0u, (u16 >> 3) & 0x1111u);
    return (mag & ~smask) | (neg & smask);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8_z(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

template <bool k_is_fp8, int k_cols, int k_lanes>
__global__ void __launch_bounds__(256)
quantize_8bit_row_kernel(const uint16_t* __restrict__ x, int rows, uint8_t* __restrict__ out,
                         float* __restrict__ scales) {
    static_assert(k_cols % (8 * k_lanes) == 0);
    constexpr int k_u4 = k_cols / (8 * k_lanes);
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (k_lanes - 1);
    const int row = static_cast<int>(blockIdx.x) * (256 / k_lanes) + (tid / k_lanes);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * k_cols);
    uint4 buf[k_u4];
    __nv_bfloat162 vmax = __float2bfloat162_rn(0.0f);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        const uint4 v = __ldg(xr + i * k_lanes + lane);
        buf[i] = v;
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w)));
    }
    const float2 fm = __bfloat1622float2(vmax);
    float amax = fmaxf(fm.x, fm.y);
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int off = k_lanes / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    }
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * k_cols);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        float f[8];
        unpack_bf16x8(buf[i], f);
        if constexpr (k_is_fp8) {
            qr[i * k_lanes + lane] = make_uint2(
                fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
        } else {
            qr[i * k_lanes + lane] = make_uint2(
                f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
        }
    }
}

template <bool k_is_fp8>
__global__ void __launch_bounds__(256)
quantize_8bit_generic_kernel(const uint16_t* __restrict__ x, int rows, int cols,
                             uint8_t* __restrict__ out, float* __restrict__ scales) {
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * cols);
    const int cols8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * cols);
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
        if constexpr (k_is_fp8) {
            qr[i] = make_uint2(
                fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
        } else {
            qr[i] = make_uint2(
                f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
        }
    }
}

struct WgemmFp8Args {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const uint8_t* a_fp8 = nullptr;
    const float* a_scales = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
};

template <int k_fmt, int k_k, int k_tm>
struct WgemmFp8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 3;
    static constexpr int k_ws = k_fmt == k_fmt_nvfp4 ? 3 : 4;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wcode_bytes = 64;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_nvfp4 ? 0 : k_tn * k_scale_row_bytes;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_smem_bytes = k_off_sc + k_sc_bytes;
    static_assert(k_k % k_bk == 0 && k_scale_row_bytes % 4 == 0 && k_smem_bytes <= 101376);
};

template <int k_fmt, WgemmMode k_mode, int k_k, int k_tm>
__global__ void __launch_bounds__(k_nt, WgemmFp8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_fp8_kernel(const WgemmFp8Args g) {
    using C = WgemmFp8Cfg<k_fmt, k_k, k_tm>;
    constexpr int k_ks = k_k / C::k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * k_i : k_h;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr bool k_expert_loop = k_tm >= 128;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / k_ntiles_n;
    const int tiles_n = *g.w.tiles_n;
    if (tile_idx >= tiles_n) return;
    const TileDesc tile0 = g.w.tiles[tile_idx];
    const int e = tile0.expert;
    if constexpr (k_expert_loop) {
        if (tile_idx > 0 && g.w.tiles[tile_idx - 1].expert == e) return;
    }
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* const wsrc_base =
        code_tile + static_cast<int64_t>(tid / k_cpr) * C::k_code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 = static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* const ssrc_base = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;


    if constexpr (k_fmt == k_fmt_mxfp8) {
        for (int id = tid; id < C::k_sc_bytes / 4; id += k_nt) {
            const int row = (id * 4) / C::k_scale_row_bytes;
            const int col = (id * 4) % C::k_scale_row_bytes;
            cp_async4(sc_smem + id * 4,
                      scale_tile + static_cast<int64_t>(row) * C::k_scale_row_bytes + col);
        }
    }

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;
    const float factor = k_fmt == k_fmt_nvfp4 ? (__ldg(g.factors + e) * (1.0f / 64.0f)) : 1.0f;

    const int tile_end = [&]() {
        if constexpr (!k_expert_loop) {
            return tile_idx + 1;
        } else {
            int end = tile_idx + 1;
            while (end < tiles_n && g.w.tiles[end].expert == e) ++end;
            return end;
        }
    }();

    for (int ti = tile_idx; ti < tile_end; ++ti) {
        const TileDesc tile = ti == tile_idx ? tile0 : g.w.tiles[ti];
        const int pb = tile.pair_begin;
        const int n = tile.pairs;

        const uint8_t* asrc[k_tm / 32];
        int asz[k_tm / 32];
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int rr = r < n ? r : 0;
            const uint8_t* arow = k_mode == WgemmMode::up
                                      ? (g.a_fp8 + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_k)
                                      : (g.a_fp8 + static_cast<std::size_t>(pb + rr) * k_k);
            asrc[i] = arow + (tid & 7) * 16;
            asz[i] = r < n ? 16 : 0;
        }
        auto load_a = [&](uint32_t stage) __attribute__((always_inline)) {
#pragma unroll
            for (int i = 0; i < k_tm / 32; ++i) {
                cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * 32 * C::k_bk),
                           asrc[i], asz[i]);
                asrc[i] += C::k_bk;
            }
        };

        const uint8_t* wsrc0 = wsrc_base;
        const uint8_t* ssrc = ssrc_base;
        auto load_w = [&](uint32_t slot) __attribute__((always_inline)) {
            unsigned char* ws = w_smem + slot;
            cp_async16(ws + wdst0, wsrc0);
            cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * C::k_wstride_bytes),
                       wsrc0 + static_cast<int64_t>(64) * C::k_code_row_bytes);
            wsrc0 += C::k_wcode_bytes;
            if constexpr (k_fmt == k_fmt_nvfp4) {
                if (tid < k_tn) {
                    cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                    ssrc += 8;
                }
            }
        };

        if constexpr (k_fmt == k_fmt_mxfp8) {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            cp_async_commit();
            load_w(static_cast<uint32_t>(2 * C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        } else {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        }

        const int mact = min((n + 15) / 16, k_tm / 16);
        float acc[k_tm / 16][2][4];
#pragma unroll
        for (int a = 0; a < k_tm / 16; ++a) {
#pragma unroll
            for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
        }

        auto kloop = [&](auto mt_c) __attribute__((always_inline)) {
            constexpr int k_mt = decltype(mt_c)::value;
            uint32_t a_rd = 0u;
            uint32_t w_rd = 0u;
            uint32_t a_wr = static_cast<uint32_t>(2 * C::k_a_bytes);
            uint32_t w_wr = static_cast<uint32_t>(k_fmt == k_fmt_nvfp4 ? (2 * C::k_w_bytes) : (3 * C::k_w_bytes));

#pragma unroll 1
            for (int ks = 0; ks < k_ks; ++ks) {
                if constexpr (k_fmt == k_fmt_nvfp4) {
                    cp_async_wait<1>();
                    __syncthreads();
                    if (ks + 2 < k_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    const unsigned char* ws = w_smem + w_rd;
                    auto decode_nv = [&](int kk, uint32_t (&b0)[2], uint32_t (&b1)[2])
                                         __attribute__((always_inline)) {
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int row = warp * 16 + nt * 8 + (lane >> 2);
                            const uint16_t sb = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const float2 sf = fp8x::e4m3x2_to_f32x2(sb);
                            const float smax = fmaxf(sf.x, sf.y);
                            const float inv = smax > 0.0f ? (64.0f * __frcp_rn(smax)) : 0.0f;
                            const float r = ((c & 2) ? sf.y : sf.x) * inv;
                            const uint32_t lut =
                                fp8x::f32x4_to_e4m3x4(lut_m0 * r, lut_m1 * r, lut_m2 * r, lut_m3 * r);
                            const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                            const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                            const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                            const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                            const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                            const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                            b0[nt] = e2m1x4_lut_e4m3x4(u0, l0_lo, l0_hi);
                            b1[nt] = e2m1x4_lut_e4m3x4(u1, l1_lo, l1_hi);
                        }
                    };
                    uint32_t b0_a[2], b1_a[2], b0_b[2], b1_b[2];
                    decode_nv(0, b0_a, b1_a);
                    auto run_kk = [&](auto kk_c, const uint32_t (&bc0)[2], const uint32_t (&bc1)[2],
                                      uint32_t (&bn0)[2], uint32_t (&bn1)[2])
                                      __attribute__((always_inline)) {
                        constexpr int kk = decltype(kk_c)::value;
                        float2 sm[2];
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int col0 = warp * 16 + nt * 8 + c * 2;
                            const uint32_t s0 = *reinterpret_cast<const uint16_t*>(
                                ws + col0 * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const uint32_t s1 = *reinterpret_cast<const uint16_t*>(
                                ws + (col0 + 1) * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const uint32_t m0 = max(s0 & 0xFFu, s0 >> 8);
                            const uint32_t m1 = max(s1 & 0xFFu, s1 >> 8);
                            sm[nt] = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(m0 | (m1 << 8)));
                        }
                        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                        uint32_t a0[4], a1[4];
                        ldmatrix_x4(a0, a_kk);
                        constexpr int k_mid = k_mt / 2;
#pragma unroll
                        for (int mt = 0; mt < k_mt; ++mt) {
                            uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                            uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                            if (mt + 1 < k_mt) {
                                ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                            }
                            if constexpr (kk < 3) {
                                if (mt == k_mid) decode_nv(kk + 1, bn0, bn1);
                            }
                            float t0[4], t1[4];
                            mma_m16n8k32_e4m3_z(t0, ac, bc0[0], bc1[0]);
                            mma_m16n8k32_e4m3_z(t1, ac, bc0[1], bc1[1]);
                            acc[mt][0][0] = fmaf(t0[0], sm[0].x, acc[mt][0][0]);
                            acc[mt][0][1] = fmaf(t0[1], sm[0].y, acc[mt][0][1]);
                            acc[mt][0][2] = fmaf(t0[2], sm[0].x, acc[mt][0][2]);
                            acc[mt][0][3] = fmaf(t0[3], sm[0].y, acc[mt][0][3]);
                            acc[mt][1][0] = fmaf(t1[0], sm[1].x, acc[mt][1][0]);
                            acc[mt][1][1] = fmaf(t1[1], sm[1].y, acc[mt][1][1]);
                            acc[mt][1][2] = fmaf(t1[2], sm[1].x, acc[mt][1][2]);
                            acc[mt][1][3] = fmaf(t1[3], sm[1].y, acc[mt][1][3]);
                        }
                    };
                    run_kk(std::integral_constant<int, 0>{}, b0_a, b1_a, b0_b, b1_b);
                    run_kk(std::integral_constant<int, 1>{}, b0_b, b1_b, b0_a, b1_a);
                    run_kk(std::integral_constant<int, 2>{}, b0_a, b1_a, b0_b, b1_b);
                    run_kk(std::integral_constant<int, 3>{}, b0_b, b1_b, b0_a, b1_a);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                } else {
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    auto run_half = [&](int sub, const unsigned char* ws) __attribute__((always_inline)) {
#pragma unroll 1
                        for (int lkk = 0; lkk < 2; ++lkk) {
                            const int kk = sub * 2 + lkk;
                            uint32_t b0[2], b1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int row = warp * 16 + nt * 8 + (lane >> 2);
                                b0[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + c * 4);
                                b1[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + 16 + c * 4);
                            }
                            float s0[2], s1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int col0 = warp * 16 + nt * 8 + c * 2;
                                s0[nt] = e8m0_to_f32(sc_smem[col0 * C::k_scale_row_bytes + ks * 4 + kk]);
                                s1[nt] = e8m0_to_f32(sc_smem[(col0 + 1) * C::k_scale_row_bytes + ks * 4 + kk]);
                            }
                            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                            uint32_t a0[4], a1[4];
                            ldmatrix_x4(a0, a_kk);
#pragma unroll
                            for (int mt = 0; mt < k_mt; ++mt) {
                                uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                                if (mt + 1 < k_mt) {
                                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                                }
                                float t0[4], t1[4];
                                mma_m16n8k32_e4m3_z(t0, ac, b0[0], b1[0]);
                                mma_m16n8k32_e4m3_z(t1, ac, b0[1], b1[1]);
                                acc[mt][0][0] = fmaf(t0[0], s0[0], acc[mt][0][0]);
                                acc[mt][0][1] = fmaf(t0[1], s1[0], acc[mt][0][1]);
                                acc[mt][0][2] = fmaf(t0[2], s0[0], acc[mt][0][2]);
                                acc[mt][0][3] = fmaf(t0[3], s1[0], acc[mt][0][3]);
                                acc[mt][1][0] = fmaf(t1[0], s0[1], acc[mt][1][0]);
                                acc[mt][1][1] = fmaf(t1[1], s1[1], acc[mt][1][1]);
                                acc[mt][1][2] = fmaf(t1[2], s0[1], acc[mt][1][2]);
                                acc[mt][1][3] = fmaf(t1[3], s1[1], acc[mt][1][3]);
                            }
                        }
                    };
                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 1 < k_ks) {
                        load_w(w_wr);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(0, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 2 < k_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(1, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                }
            }
            cp_async_wait<0>();
        };

        switch (mact) {
            case 1: if constexpr (1 <= k_tm / 16) kloop(std::integral_constant<int, 1>{}); break;
            case 2: if constexpr (2 <= k_tm / 16) kloop(std::integral_constant<int, 2>{}); break;
            case 3: if constexpr (3 <= k_tm / 16) kloop(std::integral_constant<int, 3>{}); break;
            case 4: if constexpr (4 <= k_tm / 16) kloop(std::integral_constant<int, 4>{}); break;
            case 5: if constexpr (5 <= k_tm / 16) kloop(std::integral_constant<int, 5>{}); break;
            case 6: if constexpr (6 <= k_tm / 16) kloop(std::integral_constant<int, 6>{}); break;
            case 7: if constexpr (7 <= k_tm / 16) kloop(std::integral_constant<int, 7>{}); break;
            default: kloop(std::integral_constant<int, k_tm / 16>{}); break;
        }

#pragma unroll
        for (int mt = 0; mt < k_tm / 16; ++mt) {
            if (mt >= mact) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + (lane >> 2) + half * 8;
                if (row >= n) continue;
                const float xs = k_mode == WgemmMode::up
                                     ? __ldg(g.a_scales + g.w.pair_token[pb + row])
                                     : __ldg(g.a_scales + (pb + row));
                const float row_scale = xs * factor;
                const int dst = k_mode == WgemmMode::down ? g.w.pair_dst[pb + row] : 0;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half] * row_scale;
                    const float c1 = acc[mt][nt][2 * half + 1] * row_scale;
                    if constexpr (k_mode == WgemmMode::up) {
                        g.out[static_cast<std::size_t>(pb + row) * k_i + (n0 + cl) / 2] =
                            f32_to_bf16_bits(softcapped_swiglu(c0, c1));
                    } else {
                        *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * k_h + n0 +
                                                     cl) = pack_bf16x2(c0, c1);
                    }
                }
            }
        }
        if constexpr (k_expert_loop) {
            if (ti + 1 < tile_end) __syncthreads();
        }
    }
}

template <int k_fmt, WgemmMode k_mode, int k_k, int k_tm>
void launch_fp8(const WgemmFp8Args& g, int grid, Stream stream) {
    constexpr int k_smem = WgemmFp8Cfg<k_fmt, k_k, k_tm>::k_smem_bytes;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_fp8_kernel<k_fmt, k_mode, k_k, k_tm>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
    CUDA_CHECK(attr);
    wgemm_fp8_kernel<k_fmt, k_mode, k_k, k_tm><<<static_cast<unsigned>(grid), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <WgemmMode k_mode, int k_k>
void dispatch_fp8(weights::ExpertFormat fmt, const WgemmFp8Args& g, int tr, int grid,
                  Stream stream) {
    auto run = [&](auto fmt_c) {
        constexpr int k_fmt = decltype(fmt_c)::value;
        if (tr == 32) launch_fp8<k_fmt, k_mode, k_k, 32>(g, grid, stream);
        else launch_fp8<k_fmt, k_mode, k_k, 128>(g, grid, stream);
    };
    if (fmt == weights::ExpertFormat::nvfp4) run(std::integral_constant<int, k_fmt_nvfp4>{});
    else if (fmt == weights::ExpertFormat::mxfp8) run(std::integral_constant<int, k_fmt_mxfp8>{});
    else SEPPIA_UNREACHABLE();
}

}  // namespace

void wgemm_gate_up(const weights::Expert& expert, const uint16_t* x_bf16, int tokens,
                   const RouteWork& work, uint16_t* act_bf16, const gpu::Facts& facts,
                   Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::wgemm_gate_up: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(expert.w13 != nullptr && x_bf16 != nullptr && act_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr,
                 "moe::wgemm_gate_up: null pointer");
    const weights::ExpertFormat fmt = expert.w13_format;
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w13_scale != nullptr && expert.w13_factor != nullptr,
                     "moe::wgemm_gate_up: nvfp4 requires w13_scale and w13_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::wgemm_gate_up: mxfp8 requires w13_scale");
    }
    SEPPIA_CHECK(k_h % expert_block_qk(fmt) == 0,
                 "moe::wgemm_gate_up: hidden dim not divisible by block size");

    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, "moe::wgemm_gate_up: tile_rows must be 32 or 128");
    const int row_tiles = (tokens * k_topk + tr - 1) / tr + arch::k_experts;
    const int grid = (2 * k_i / k_tn) * row_tiles;
    const bool split = expert.gate_up == weights::GateUpLayout::split;

    WgemmArgs g{};
    g.codes = static_cast<const uint8_t*>(expert.w13);
    g.scales = expert.w13_scale;
    g.factors = expert.w13_factor;
    g.a = x_bf16;
    g.w = work;
    g.out = act_bf16;

    if (!split && try_launch_fast<WgemmMode::up, k_h>(fmt, g, tokens, tr, grid, facts, stream)) return;

    dispatch_generic<WgemmMode::up, k_h>(fmt, split, g, tr, grid, stream);
}

void wgemm_down(const weights::Expert& expert, const uint16_t* act_bf16, int tokens,
                const RouteWork& work, uint16_t* down_bf16, const gpu::Facts& facts,
                Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::wgemm_down: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(expert.w2 != nullptr && act_bf16 != nullptr && down_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr && work.pair_dst != nullptr,
                 "moe::wgemm_down: null pointer");
    const weights::ExpertFormat fmt = expert.w2_format;
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                     "moe::wgemm_down: nvfp4 requires w2_scale and w2_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::wgemm_down: mxfp8 requires w2_scale");
    }
    SEPPIA_CHECK(k_i % expert_block_qk(fmt) == 0,
                 "moe::wgemm_down: inter dim 1152 is not divisible by expert w2 block size");

    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, "moe::wgemm_down: tile_rows must be 32 or 128");
    const int row_tiles = (tokens * k_topk + tr - 1) / tr + arch::k_experts;
    const int grid = (k_h / k_tn) * row_tiles;

    WgemmArgs g{};
    g.codes = static_cast<const uint8_t*>(expert.w2);
    g.scales = expert.w2_scale;
    g.factors = expert.w2_factor;
    g.a = act_bf16;
    g.w = work;
    g.out = down_bf16;

    if (try_launch_fast<WgemmMode::down, k_i>(fmt, g, tokens, tr, grid, facts, stream)) return;

    dispatch_generic<WgemmMode::down, k_i>(fmt, false, g, tr, grid, stream);
}


namespace {

int fp8_max_smem_bytes(weights::ExpertFormat format, bool is_up) noexcept {
    if (format == weights::ExpertFormat::nvfp4) {
        return is_up ? WgemmFp8Cfg<k_fmt_nvfp4, k_h, 128>::k_smem_bytes
                     : WgemmFp8Cfg<k_fmt_nvfp4, k_i, 128>::k_smem_bytes;
    }
    return is_up ? WgemmFp8Cfg<k_fmt_mxfp8, k_h, 128>::k_smem_bytes
                 : WgemmFp8Cfg<k_fmt_mxfp8, k_i, 128>::k_smem_bytes;
}

template <WgemmMode k_mode, int k_k>
void run_wgemm_fp8(const void* codes, const void* scales, const float* factors,
                   weights::ExpertFormat fmt, weights::GateUpLayout layout, const uint8_t* a_fp8,
                   const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                   const gpu::Facts& facts, Stream stream, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_fp8_supported(fmt, layout, k_is_up, facts), tag);
    SEPPIA_CHECK(codes != nullptr && a_fp8 != nullptr && a_scales != nullptr &&
                     out_bf16 != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factors != nullptr, tag);
    } else {
        SEPPIA_CHECK(scales != nullptr, tag);
    }
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const int row_tiles = (tokens * k_topk + tr - 1) / tr + arch::k_experts;
    constexpr int k_ne = k_is_up ? 2 * k_i : k_h;
    const int grid = (k_ne / k_tn) * row_tiles;

    WgemmFp8Args g{};
    g.codes = static_cast<const uint8_t*>(codes);
    g.scales = scales;
    g.factors = factors;
    g.a_fp8 = a_fp8;
    g.a_scales = a_scales;
    g.w = work;
    g.out = out_bf16;
    dispatch_fp8<k_mode, k_k>(fmt, g, tr, grid, stream);
}

}  // namespace

bool wgemm_fp8_supported(weights::ExpertFormat format, weights::GateUpLayout layout,
                         bool is_up, const gpu::Facts& facts) noexcept {
    if (!facts.has_fp8) return false;
    if (is_up && layout != weights::GateUpLayout::interleaved) return false;
    if (format != weights::ExpertFormat::nvfp4 && format != weights::ExpertFormat::mxfp8) return false;
    return fast_smem_fits(facts, fp8_max_smem_bytes(format, is_up));
}

namespace {

struct WgemmInt8Args {
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
    const float* factors = nullptr;
    const int8_t* a_i8 = nullptr;
    const float* a_scales = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
};

template <int k_k, int k_tm>
struct WgemmInt8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 3;
    static constexpr int k_ws = 3;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_k / 2;
    static constexpr int k_scale_row_bytes = k_k / 16;
    static constexpr int k_wcode_bytes = 64;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_k % k_bk == 0 && k_scale_row_bytes % 8 == 0 && k_smem_bytes <= 101376);
};

template <WgemmMode k_mode, int k_k, int k_tm>
__global__ void __launch_bounds__(k_nt, WgemmInt8Cfg<k_k, k_tm>::k_min_blocks)
wgemm_int8_nvfp4_kernel(const WgemmInt8Args g) {
    using C = WgemmInt8Cfg<k_k, k_tm>;
    constexpr int k_ks = k_k / C::k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * k_i : k_h;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr float k_e2m1_int_scale = 20.0f;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        g.scales + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc0 =
        code_tile + static_cast<int64_t>(tid / k_cpr) * C::k_code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 = static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;
    const float factor = __ldg(g.factors + e) * (1.0f / k_e2m1_int_scale);

    const int8_t* asrc[k_tm / 32];
    int asz[k_tm / 32];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        const int8_t* arow = k_mode == WgemmMode::up
                                 ? (g.a_i8 + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_k)
                                 : (g.a_i8 + static_cast<std::size_t>(pb + rr) * k_k);
        asrc[i] = arow + (tid & 7) * 16;
        asz[i] = r < n ? 16 : 0;
    }
    auto load_a = [&](uint32_t stage) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * 32 * C::k_bk),
                       asrc[i], asz[i]);
            asrc[i] += C::k_bk;
        }
    };
    auto load_w = [&](uint32_t slot) __attribute__((always_inline)) {
        unsigned char* ws = w_smem + slot;
        cp_async16(ws + wdst0, wsrc0);
        cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * C::k_wstride_bytes),
                   wsrc0 + static_cast<int64_t>(64) * C::k_code_row_bytes);
        wsrc0 += C::k_wcode_bytes;
        if (tid < k_tn) {
            cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
            ssrc += 8;
        }
    };

    load_w(0u);
    load_a(0u);
    cp_async_commit();
    load_w(static_cast<uint32_t>(C::k_w_bytes));
    load_a(static_cast<uint32_t>(C::k_a_bytes));
    cp_async_commit();

    const int mact = min((n + 15) / 16, k_tm / 16);
    float acc[k_tm / 16][2][4];
#pragma unroll
    for (int a = 0; a < k_tm / 16; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
    }

    auto kloop = [&](auto mt_c) __attribute__((always_inline)) {
        constexpr int k_mt = decltype(mt_c)::value;
        uint32_t a_rd = 0u;
        uint32_t w_rd = 0u;
        uint32_t a_wr = static_cast<uint32_t>(2 * C::k_a_bytes);
        uint32_t w_wr = static_cast<uint32_t>(2 * C::k_w_bytes);

#pragma unroll 1
        for (int ks = 0; ks < k_ks; ++ks) {
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 2 < k_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            const uint32_t a_stage = a_smem_addr + a_rd;
            const unsigned char* ws = w_smem + w_rd;

            uint2 row_s8[2];
            float row_inv[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const uint2 s8 = *reinterpret_cast<const uint2*>(
                    ws + row * C::k_wstride_bytes + C::k_wcode_bytes);
                row_s8[nt] = s8;
                const uint32_t sm_byte = max(max_u8x4(s8.x), max_u8x4(s8.y));
                const float smax = e4m3_pos_to_f32(sm_byte);
                row_inv[nt] = smax > 0.0f ? (k_e2m1_int_scale * rcp_approx(smax)) : 0.0f;
            }

            auto decode_nv = [&](int kk, uint32_t (&b0)[2], uint32_t (&b1)[2])
                                 __attribute__((always_inline)) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int row = warp * 16 + nt * 8 + (lane >> 2);
                    const uint32_t sw = (kk < 2) ? row_s8[nt].x : row_s8[nt].y;
                    const uint32_t shift = ((kk & 1) * 16) + ((c & 2) ? 8 : 0);
                    const uint32_t sb_cur = (sw >> shift) & 0xFFu;
                    const float r = e4m3_pos_to_f32(sb_cur) * row_inv[nt];
                    const uint32_t lut =
                        e2m1_lut_u8x4(lut_m0, lut_m1, lut_m2, lut_m3, r);
                    const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                    const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                    const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                    const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                    const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                        ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                    const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                        ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                    b0[nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                    b1[nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
                }
            };

            int32_t tacc[k_mt][2][4];
            uint32_t b0_a[2], b1_a[2], b0_b[2], b1_b[2];
            decode_nv(0, b0_a, b1_a);
            auto run_kk = [&](auto kk_c, const uint32_t (&bc0)[2], const uint32_t (&bc1)[2],
                              uint32_t (&bn0)[2], uint32_t (&bn1)[2])
                              __attribute__((always_inline)) {
                constexpr int kk = decltype(kk_c)::value;
                const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                uint32_t a0[4], a1[4];
                ldmatrix_x4(a0, a_kk);
                constexpr int k_mid = k_mt / 2;
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                    uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                    if (mt + 1 < k_mt) {
                        ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                    }
                    if constexpr (kk < 3) {
                        if (mt == k_mid) decode_nv(kk + 1, bn0, bn1);
                    }
                    if constexpr (kk == 0) {
                        mma_m16n8k32_s8_z(tacc[mt][0], ac, bc0[0], bc1[0]);
                        mma_m16n8k32_s8_z(tacc[mt][1], ac, bc0[1], bc1[1]);
                    } else {
                        mma_m16n8k32_s8(tacc[mt][0], ac, bc0[0], bc1[0]);
                        mma_m16n8k32_s8(tacc[mt][1], ac, bc0[1], bc1[1]);
                    }
                }
            };
            run_kk(std::integral_constant<int, 0>{}, b0_a, b1_a, b0_b, b1_b);
            run_kk(std::integral_constant<int, 1>{}, b0_b, b1_b, b0_a, b1_a);
            run_kk(std::integral_constant<int, 2>{}, b0_a, b1_a, b0_b, b1_b);
            run_kk(std::integral_constant<int, 3>{}, b0_b, b1_b, b0_a, b1_a);

            float2 sm[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = warp * 16 + nt * 8 + c * 2;
                const uint2 s0 = *reinterpret_cast<const uint2*>(
                    ws + col0 * C::k_wstride_bytes + C::k_wcode_bytes);
                const uint2 s1 = *reinterpret_cast<const uint2*>(
                    ws + (col0 + 1) * C::k_wstride_bytes + C::k_wcode_bytes);
                sm[nt] = make_float2(e4m3_pos_to_f32(max(max_u8x4(s0.x), max_u8x4(s0.y))),
                                     e4m3_pos_to_f32(max(max_u8x4(s1.x), max_u8x4(s1.y))));
            }
#pragma unroll
            for (int mt = 0; mt < k_mt; ++mt) {
                acc[mt][0][0] = fmaf(s32_to_f32_fast(tacc[mt][0][0]), sm[0].x, acc[mt][0][0]);
                acc[mt][0][1] = fmaf(s32_to_f32_fast(tacc[mt][0][1]), sm[0].y, acc[mt][0][1]);
                acc[mt][0][2] = fmaf(s32_to_f32_fast(tacc[mt][0][2]), sm[0].x, acc[mt][0][2]);
                acc[mt][0][3] = fmaf(s32_to_f32_fast(tacc[mt][0][3]), sm[0].y, acc[mt][0][3]);
                acc[mt][1][0] = fmaf(s32_to_f32_fast(tacc[mt][1][0]), sm[1].x, acc[mt][1][0]);
                acc[mt][1][1] = fmaf(s32_to_f32_fast(tacc[mt][1][1]), sm[1].y, acc[mt][1][1]);
                acc[mt][1][2] = fmaf(s32_to_f32_fast(tacc[mt][1][2]), sm[1].x, acc[mt][1][2]);
                acc[mt][1][3] = fmaf(s32_to_f32_fast(tacc[mt][1][3]), sm[1].y, acc[mt][1][3]);
            }

            a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
        }
        cp_async_wait<0>();
    };

    switch (mact) {
        case 1: if constexpr (1 <= k_tm / 16) kloop(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (2 <= k_tm / 16) kloop(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (3 <= k_tm / 16) kloop(std::integral_constant<int, 3>{}); break;
        case 4: if constexpr (4 <= k_tm / 16) kloop(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (5 <= k_tm / 16) kloop(std::integral_constant<int, 5>{}); break;
        case 6: if constexpr (6 <= k_tm / 16) kloop(std::integral_constant<int, 6>{}); break;
        case 7: if constexpr (7 <= k_tm / 16) kloop(std::integral_constant<int, 7>{}); break;
        default: kloop(std::integral_constant<int, k_tm / 16>{}); break;
    }

#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            const float xs = k_mode == WgemmMode::up
                                 ? __ldg(g.a_scales + g.w.pair_token[pb + row])
                                 : __ldg(g.a_scales + (pb + row));
            const float row_scale = xs * factor;
            const int dst = k_mode == WgemmMode::down ? g.w.pair_dst[pb + row] : 0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * row_scale;
                const float c1 = acc[mt][nt][2 * half + 1] * row_scale;
                if constexpr (k_mode == WgemmMode::up) {
                    g.out[static_cast<std::size_t>(pb + row) * k_i + (n0 + cl) / 2] =
                        f32_to_bf16_bits(softcapped_swiglu(c0, c1));
                } else {
                    *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * k_h + n0 +
                                                 cl) = pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <WgemmMode k_mode, int k_k, int k_tm>
void launch_int8(const WgemmInt8Args& g, int grid, Stream stream) {
    constexpr int k_smem = WgemmInt8Cfg<k_k, k_tm>::k_smem_bytes;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_int8_nvfp4_kernel<k_mode, k_k, k_tm>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
    CUDA_CHECK(attr);
    wgemm_int8_nvfp4_kernel<k_mode, k_k, k_tm>
        <<<static_cast<unsigned>(grid), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

int int8_max_smem_bytes(bool is_up) noexcept {
    return is_up ? WgemmInt8Cfg<k_h, 128>::k_smem_bytes : WgemmInt8Cfg<k_i, 128>::k_smem_bytes;
}

template <bool k_is_fp8>
void launch_quantize_8bit(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_8bit,
                          float* out_scales, Stream stream, const char* shape_tag,
                          const char* null_tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0), shape_tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_8bit != nullptr && out_scales != nullptr, null_tag);
    if (cols == k_h) {
        quantize_8bit_row_kernel<k_is_fp8, k_h, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == k_i) {
        quantize_8bit_row_kernel<k_is_fp8, k_i, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else {
        quantize_8bit_generic_kernel<k_is_fp8>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, cols,
                                                                        out_8bit, out_scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <WgemmMode k_mode, int k_k>
void run_wgemm_int8(const void* codes, const void* scales, const float* factors,
                    weights::ExpertFormat fmt, weights::GateUpLayout layout, const int8_t* a_i8,
                    const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    const gpu::Facts& facts, Stream stream, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_supported(fmt, layout, k_is_up, facts), tag);
    SEPPIA_CHECK(codes != nullptr && scales != nullptr && factors != nullptr && a_i8 != nullptr &&
                     a_scales != nullptr && out_bf16 != nullptr && work.tiles_n != nullptr &&
                     work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const int row_tiles = (tokens * k_topk + tr - 1) / tr + arch::k_experts;
    constexpr int k_ne = k_is_up ? 2 * k_i : k_h;
    const int grid = (k_ne / k_tn) * row_tiles;

    WgemmInt8Args g{};
    g.codes = static_cast<const uint8_t*>(codes);
    g.scales = static_cast<const uint8_t*>(scales);
    g.factors = factors;
    g.a_i8 = a_i8;
    g.a_scales = a_scales;
    g.w = work;
    g.out = out_bf16;
    if (tr == 32) launch_int8<k_mode, k_k, 32>(g, grid, stream);
    else launch_int8<k_mode, k_k, 128>(g, grid, stream);
}

}  // namespace

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                  float* out_scales, Stream stream) {
    launch_quantize_8bit<true>(x_bf16, rows, cols, out_fp8, out_scales, stream,
                               "moe::quantize_fp8: invalid shape",
                               "moe::quantize_fp8: null pointer");
}

void wgemm_gate_up_fp8(const weights::Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const gpu::Facts& facts, Stream stream) {
    run_wgemm_fp8<WgemmMode::up, k_h>(expert.w13, expert.w13_scale, expert.w13_factor,
                                      expert.w13_format, expert.gate_up, x_fp8, x_scales, tokens,
                                      work, act_bf16, facts, stream,
                                      "moe::wgemm_gate_up_fp8: invalid arguments");
}

void wgemm_down_fp8(const weights::Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const gpu::Facts& facts, Stream stream) {
    run_wgemm_fp8<WgemmMode::down, k_i>(expert.w2, expert.w2_scale, expert.w2_factor,
                                        expert.w2_format, weights::GateUpLayout::interleaved,
                                        act_fp8, act_scales, tokens, work, down_bf16, facts, stream,
                                        "moe::wgemm_down_fp8: invalid arguments");
}

bool wgemm_int8_supported(weights::ExpertFormat format, weights::GateUpLayout layout,
                          bool is_up, const gpu::Facts& facts) noexcept {
    if (facts.cc() < 80) return false;
    if (is_up && layout != weights::GateUpLayout::interleaved) return false;
    if (format != weights::ExpertFormat::nvfp4) return false;
    return fast_smem_fits(facts, int8_max_smem_bytes(is_up));
}

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                   float* out_scales, Stream stream) {
    launch_quantize_8bit<false>(x_bf16, rows, cols, reinterpret_cast<uint8_t*>(out_i8), out_scales,
                                stream, "moe::quantize_int8: invalid shape",
                                "moe::quantize_int8: null pointer");
}

void wgemm_gate_up_int8(const weights::Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const gpu::Facts& facts, Stream stream) {
    run_wgemm_int8<WgemmMode::up, k_h>(expert.w13, expert.w13_scale, expert.w13_factor,
                                       expert.w13_format, expert.gate_up, x_i8, x_scales, tokens,
                                       work, act_bf16, facts, stream,
                                       "moe::wgemm_gate_up_int8: invalid arguments");
}

void wgemm_down_int8(const weights::Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const gpu::Facts& facts, Stream stream) {
    run_wgemm_int8<WgemmMode::down, k_i>(expert.w2, expert.w2_scale, expert.w2_factor,
                                         expert.w2_format, weights::GateUpLayout::interleaved,
                                         act_i8, act_scales, tokens, work, down_bf16, facts, stream,
                                         "moe::wgemm_down_int8: invalid arguments");
}

}  // namespace seppia::kernels::moe
