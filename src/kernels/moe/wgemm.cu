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
    static constexpr int k_code_row = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wk = k_fmt == k_fmt_nvfp4 ? 128 : 64;
    static constexpr int k_r = k_wk / k_bk;
    static constexpr int k_kc = k_k / k_wk;
    static constexpr int k_ws =
        k_tm <= 32 ? (k_fmt == k_fmt_nvfp4 ? 6 : 7) : (k_fmt == k_fmt_nvfp4 ? 3 : 4);
    static_assert(k_r * (k_ws - 1) >= k_as);
    static constexpr int k_wcode = k_fmt == k_fmt_nvfp4 ? k_wk / 2 : k_wk;
    static constexpr int k_wstride = k_wcode + 16;
    static constexpr int k_w_bytes = k_tn * k_wstride;
    static constexpr int k_a_bytes = k_tm * k_bk * 2;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_nvfp4 ? 0 : k_tn * k_scale_row;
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
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row;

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

    constexpr int k_cpr = C::k_wcode / 16;
    const uint8_t* wsrc[k_tn * k_cpr / k_nt];
    uint32_t wdst[k_tn * k_cpr / k_nt];
#pragma unroll
    for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
        const int id = tid + i * k_nt;
        const int row = id / k_cpr;
        const int ch = id % k_cpr;
        wsrc[i] = code_tile + static_cast<int64_t>(row) * C::k_code_row + ch * 16;
        wdst[i] = static_cast<uint32_t>(row * C::k_wstride + ch * 16);
    }
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row;
    auto load_w = [&](uint32_t slot) {
        unsigned char* ws = w_smem + slot;
#pragma unroll
        for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
            cp_async16(ws + wdst[i], wsrc[i]);
            wsrc[i] += C::k_wcode;
        }
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                cp_async8(ws + tid * C::k_wstride + C::k_wcode, ssrc);
                ssrc += C::k_wk / 16;
            }
        }
    };
    auto ring = [](uint32_t off, uint32_t size, uint32_t count) {
        return off + size == size * count ? 0u : off + size;
    };

    for (int id = tid; id < C::k_sc_bytes / 4; id += k_nt) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::k_scale_row) * static_cast<int64_t>(C::k_scale_row) +
                      (id * 4) % C::k_scale_row);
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
                sc[nt] = *reinterpret_cast<const uint32_t*>(w_smem + slot + row * C::k_wstride +
                                                            C::k_wcode + part * 4);
            } else {
                const uint8_t* ms = sc_smem + row * C::k_scale_row + ks * 2;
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
                const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::k_wstride + kc / 2);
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
                const uint4 q = *reinterpret_cast<const uint4*>(ws + row * C::k_wstride + kc);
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
                w_wr = ring(w_wr, C::k_w_bytes, C::k_ws);
            }
            if constexpr (!decltype(tail_c)::value) load_a(a_wr);
            cp_async_commit();
            a_wr = ring(a_wr, C::k_a_bytes, k_as);
            if constexpr (decltype(first_c)::value) {
                Scales sc0;
                scales_of(0, 0, 0, sc0);
#pragma unroll
                for (int kk = 0; kk < k_bk / 16; ++kk) decode(0, 0, kk, sc0, bc);
            }
            const uint32_t w_nx = k_part_n == 0 ? ring(w_rd, C::k_w_bytes, C::k_ws) : w_rd;
            Scales scn;
            if constexpr (k_dec) scales_of(ks + 1, w_nx, k_part_n, scn);
            mma_step<k_mt, k_tm>(acc, a_smem_addr + a_rd, a_off, bc, [&](int kk) {
                if constexpr (k_dec) decode(w_nx, k_part_n, kk, scn, bn);
            });
            a_rd = ring(a_rd, C::k_a_bytes, k_as);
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
    static constexpr int k_code_row = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wk = k_fmt == k_fmt_nvfp4 ? 128 : 64;
    static constexpr int k_r = k_wk / k_bk;
    static constexpr int k_kc = k_k / k_wk;
    static constexpr int k_ws = 2;
    static constexpr int k_wcode = k_fmt == k_fmt_nvfp4 ? k_wk / 2 : k_wk;
    static constexpr int k_wstride = k_wcode + 16;
    static constexpr int k_w_bytes = k_tn * k_wstride;
    static constexpr int k_a_bytes = k_tm * k_bk * 2;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_nvfp4 ? 0 : k_tn * k_scale_row;
    static constexpr int k_off_w = k_as64 * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_off_tbl = (k_off_sc + k_sc_bytes + 31) / 32 * 32;
    static constexpr int k_smem = k_off_tbl + (k_fmt == k_fmt_nvfp4 ? 256 * 16 * 2 : 0);
    static_assert(k_k % k_wk == 0 && k_smem <= 49152);
};

__device__ __forceinline__ uint32_t mxfp8_pair_bf16x2(uint32_t u16, __nv_bfloat162 sc2) {
    // E4M3 fields placed in BF16 read as code*2^-120; *2^120 then *2^(s-127) is exact.
    const uint32_t t = prmt(u16, 0u, 0x4140u);
    const uint32_t b = ((t << 4) & 0x07F007F0u) | ((t << 8) & 0x80008000u);
    const __nv_bfloat162 up =
        __bfloat162bfloat162(__ushort_as_bfloat16(static_cast<uint16_t>(247u << 7)));
    const __nv_bfloat162 v =
        __hmul2(__hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), up), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
}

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
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row;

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

    constexpr int k_cpr = C::k_wcode / 16;
    const uint8_t* wsrc[k_tn * k_cpr / k_nt];
    uint32_t wdst[k_tn * k_cpr / k_nt];
#pragma unroll
    for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
        const int id = tid + i * k_nt;
        const int row = id / k_cpr;
        const int ch = id % k_cpr;
        wsrc[i] = code_tile + static_cast<int64_t>(row) * C::k_code_row + ch * 16;
        wdst[i] = static_cast<uint32_t>(row * C::k_wstride + ch * 16);
    }
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row;
    auto load_w = [&](uint32_t slot) __attribute__((always_inline)) {
        unsigned char* ws = w_smem + slot;
#pragma unroll
        for (int i = 0; i < k_tn * k_cpr / k_nt; ++i) {
            cp_async16(ws + wdst[i], wsrc[i]);
            wsrc[i] += C::k_wcode;
        }
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                cp_async8(ws + tid * C::k_wstride + C::k_wcode, ssrc);
                ssrc += C::k_wk / 16;
            }
        }
    };

    for (int id = tid; id < C::k_sc_bytes / 4; id += k_nt) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::k_scale_row) * static_cast<int64_t>(C::k_scale_row) +
                      (id * 4) % C::k_scale_row);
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
                sc[nt] = *reinterpret_cast<const uint32_t*>(w_smem + slot + row * C::k_wstride +
                                                            C::k_wcode + part * 4);
            } else {
                const uint8_t* ms = sc_smem + row * C::k_scale_row + ks * 2;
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
                const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::k_wstride + kc / 2);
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
                const uint4 q = *reinterpret_cast<const uint4*>(ws + row * C::k_wstride + kc);
                const uint32_t w0 = (c >> 1) ? q.y : q.x;
                const uint32_t w1 = (c >> 1) ? q.w : q.z;
                const int sh = 16 * (c & 1);
                b[nt][0] = mxfp8_pair_bf16x2(w0 >> sh, s);
                b[nt][1] = mxfp8_pair_bf16x2(w1 >> sh, s);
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
bool try_launch_fast(weights::ExpertFormat fmt, const WgemmArgs& g, int tr, int grid,
                     const gpu::Facts& facts, Stream stream) {
    auto try_fmt = [&](auto fmt_c) -> bool {
        constexpr int k_fmt = decltype(fmt_c)::value;
        if constexpr (k_mode == WgemmMode::down) {
            if (facts.has_fp8 && tr == 128 && fast_smem_fits(facts, Wgemm64Cfg<k_fmt, k_k>::k_smem)) {
                launch_down_sm89_64<k_fmt, k_k>(g, grid, stream);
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

    if (!split && try_launch_fast<WgemmMode::up, k_h>(fmt, g, tr, grid, facts, stream)) return;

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

    if (try_launch_fast<WgemmMode::down, k_i>(fmt, g, tr, grid, facts, stream)) return;

    dispatch_generic<WgemmMode::down, k_i>(fmt, false, g, tr, grid, stream);
}

}  // namespace seppia::kernels::moe
