#include "kernels/dense/reduce.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace cg = cooperative_groups;

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_experts = arch::k_experts;
constexpr int k_topk = arch::k_top_k;
constexpr int k_fast_nw = 9;
constexpr int k_fast_nt = 32 * k_fast_nw;
static_assert(k_h % k_fast_nt == 0 && k_h / k_fast_nt == 8);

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
        if (win_slot == 1) {
            my_s = s[1];
        } else if (win_slot == 2) {
            my_s = s[2];
        } else if (win_slot == 3) {
            my_s = s[3];
        }
        if (lane == win_lane) {
            if (win_slot == 0) {
                k[0] = 0ULL;
            } else if (win_slot == 1) {
                k[1] = 0ULL;
            } else if (win_slot == 2) {
                k[2] = 0ULL;
            } else {
                k[3] = 0ULL;
            }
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


template <int Cl>
__global__ void __launch_bounds__(32 * k_experts / Cl)
router_m1_warp_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                      const float* __restrict__ bias, int* __restrict__ idx, float* __restrict__ wts,
                      float* __restrict__ ws_logits, uint32_t* __restrict__ counters,
                      uint32_t zero_opaque) {
    constexpr int k_rpc = k_experts / Cl;
    constexpr int k_ch = k_h / (8 * 32);
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = rank * k_rpc + warp;

    const auto* wr = reinterpret_cast<const uint8_t*>(w + static_cast<std::size_t>(row) * k_h);
    uint4 wv[k_ch];
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        wv[i] = l2::ld_stream<l2::Evict::none>(wr + (static_cast<std::size_t>(i) * 32 + lane) * 16, 0);
    }

    pdl_wait_fenced(zero_opaque);

    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        const int col = (i * 32 + lane) * 8;
        float wf[8], xf[8];
        unpack_bf16x8(wv[i], wf);
        unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(x + col)), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
    }
    acc = group_reduce_sum<32>(acc);
    if (lane == 0) __stcg(ws_logits + row, acc);
    __syncthreads();

    if (t == 0) {
        uint32_t ticket;
        // Release scope flushes ws_logits stores before signaling last-CTA arrival.
        asm volatile("atom.add.release.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(counters)
                     : "memory");
        s_last = (ticket == static_cast<uint32_t>(Cl - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;

    if (t == 0) {
        // Acquire-release fence orders subsequent __ldcg reads after all CTA arrivals.
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        counters[0] = 0u;
    }
    __syncthreads();
    pdl_launch_dependents();

    if (warp == 0) warp_select_top8<true>(0, ws_logits, bias, idx, wts);
}

template <int Cl, int M>
__global__ void __launch_bounds__(k_fast_nt)
router_fast_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                   const float* __restrict__ bias, int* __restrict__ idx, float* __restrict__ wts,
                   float* __restrict__ ws_logits, uint32_t* __restrict__ counters,
                   uint32_t zero_opaque) {
    constexpr int k_rpc = k_experts / Cl;
    static_assert(k_rpc * Cl == k_experts && (k_rpc == 1 || k_rpc == 2));

    __shared__ float red[k_fast_nw * 32];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int col = t * 8;
    const int e0 = rank * k_rpc;

    uint4 wv[k_rpc];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) {
        wv[r] = l2::ld_stream<l2::Evict::none>(w + static_cast<std::size_t>(e0 + r) * k_h + col, 0);
    }

    pdl_wait_fenced(zero_opaque);

    float wf[k_rpc][8];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) unpack_bf16x8(wv[r], wf[r]);

    constexpr int k_n = k_rpc * M;
    float acc[k_n];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const uint4 xv =
            *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(m) * k_h + col);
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

    if constexpr (k_n < 6) {
#pragma unroll
        for (int i = 0; i < k_n; ++i) acc[i] = group_reduce_sum<32>(acc[i]);
        if (lane < k_n) {
            float mine = acc[0];
#pragma unroll
            for (int i = 1; i < k_n; ++i) mine = (lane == i) ? acc[i] : mine;
            red[warp * 32 + lane] = mine;
        }
    } else {
        const float part = reduce_scatter<32, k_n>(acc);
        if (lane < pow2_ceil(k_n)) red[warp * 32 + lane] = part;
    }
    __syncthreads();

    if (t < k_n) {
        float s = 0.0f;
#pragma unroll
        for (int widx = 0; widx < k_fast_nw; ++widx) s += red[widx * 32 + t];
        const int r = t / M;
        const int m = t % M;
        __stcg(ws_logits + m * k_experts + e0 + r, s);
    }
    __syncthreads();

    if (t == 0) {
        uint32_t ticket;
        // Release scope flushes ws_logits stores before signaling last-CTA arrival.
        asm volatile("atom.add.release.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(counters)
                     : "memory");
        s_last = (ticket == static_cast<uint32_t>(Cl - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;

    if (t == 0) {
        // Acquire-release fence orders subsequent __ldcg reads after all CTA arrivals.
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        counters[0] = 0u;
    }
    __syncthreads();
    pdl_launch_dependents();

    if (warp < M) {
        warp_select_top8<true>(warp, ws_logits + warp * k_experts, bias, idx, wts);
    }
}

enum class RouterSync : uint8_t {
    coop_grid,
    cluster_reduce,
};

template <int Cl, int M, RouterSync Mode>
__global__ void __launch_bounds__(32 * k_experts / Cl)
router_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
              const float* __restrict__ bias, int* __restrict__ idx, float* __restrict__ wts,
              float* __restrict__ ws_logits, uint32_t zero_opaque) {
    constexpr int k_rpc = k_experts / Cl;
    constexpr int k_nt = 32 * k_rpc;
    constexpr int k_epc = 8;
    constexpr int k_ch = k_h / (k_epc * 32);

    __shared__ __align__(16) __nv_bfloat16 xs[M][k_h];
    __shared__ __align__(16) float logits[k_experts];
#if __CUDA_ARCH__ >= 900
    __shared__ __align__(8) uint64_t mbar;
#endif
    __shared__ __align__(16) float part[M][k_rpc];

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = rank * k_rpc + warp;

#if __CUDA_ARCH__ >= 900
    const uint32_t logits_u = smem_addr(logits);
    const uint32_t mb = smem_addr(&mbar);
    if constexpr (Mode == RouterSync::cluster_reduce) {
        if (t == 0) {
            dsmem_mb_init(mb);
            dsmem_fence_mb_init();
            if (rank < M) dsmem_mb_expect(mb, 4u * k_experts);
        }
        cluster_arrive_relaxed();
    }
#endif

    const auto* wr = reinterpret_cast<const uint8_t*>(w + static_cast<std::size_t>(row) * k_h);
    uint4 wv[k_ch];
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        wv[i] = l2::ld_stream<l2::Evict::none>(wr + (static_cast<std::size_t>(i) * 32 + lane) * 16, 0);
    }

    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    for (int k = t; k < M * k_h / 8; k += k_nt) {
        cp_async16(&xs[0][0] + k * 8, x + static_cast<std::size_t>(k) * 8);
    }
    cp_async_commit();
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        const int col = (i * 32 + lane) * k_epc;
        float wf[k_epc], xf[k_epc];
        unpack_bf16x8(wv[i], wf);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[m][col]), xf);
            float a = acc[m];
#pragma unroll
            for (int j = 0; j < k_epc; ++j) a = fmaf(wf[j], xf[j], a);
            acc[m] = a;
        }
    }
    const float logit = reduce_scatter<32, M>(acc);
    if (lane < M) part[lane][warp] = logit;
    __syncthreads();

    if constexpr (Mode == RouterSync::cluster_reduce) {
#if __CUDA_ARCH__ >= 900
        cluster_wait();
        if (t < M * (k_rpc / 4)) {
            const int tok = t % M;
            const int grp = t / M;
            dsmem_st_async4(dsmem_remote(logits_u + 4u * (rank * k_rpc + grp * 4), tok),
                            *reinterpret_cast<const float4*>(&part[tok][grp * 4]),
                            dsmem_remote(mb, tok));
        }
        if (rank >= M) return;
        dsmem_mb_wait(mb);
        if (warp == 0) warp_select_top8<false>(rank, logits, bias, idx, wts);
#endif
    } else {
        if (t < M * k_rpc) {
            const int tok = t % M;
            const int r = t / M;
            ws_logits[tok * k_experts + rank * k_rpc + r] = part[tok][r];
        }
        cg::this_grid().sync();
        if (rank >= M) return;
        for (int e = t; e < k_experts; e += k_nt) logits[e] = __ldcg(ws_logits + rank * k_experts + e);
        __syncthreads();
        if (warp == 0) warp_select_top8<false>(rank, logits, bias, idx, wts);
    }
}

template <int Cl>
void launch_router_fast(const Router& args, bool use_pdl, Stream stream) {
    auto* x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    auto* w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    auto* ws_logits = static_cast<float*>(args.workspace.scratch);
    uint32_t* counters = args.workspace.counters;

    auto go = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        launch_dense(router_fast_kernel<Cl, MM>, dim3(static_cast<unsigned>(Cl)), k_fast_nt, 0, 1,
                     false, use_pdl, stream, x, w, args.bias, args.idx, args.wts, ws_logits,
                     counters, 0u);
    };
    switch (args.m) {
        case 1:
            launch_dense(router_m1_warp_kernel<16>, dim3(16u), 32 * k_experts / 16, 0, 1, false,
                         use_pdl, stream, x, w, args.bias, args.idx, args.wts, ws_logits, counters,
                         0u);
            break;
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

template <int Cl, RouterSync Mode>
void launch_router_sync(const Router& args, bool use_pdl, Stream stream) {
    auto* x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    auto* w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    auto* ws_logits = static_cast<float*>(args.workspace.scratch);
    const int cluster_dim = (Mode == RouterSync::cluster_reduce) ? Cl : 1;
    const bool coop = (Mode == RouterSync::coop_grid);

    auto go = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        launch_dense(router_kernel<Cl, MM, Mode>, dim3(static_cast<unsigned>(Cl)),
                     32 * k_experts / Cl, 0, cluster_dim, coop, use_pdl, stream, x, w, args.bias,
                     args.idx, args.wts, ws_logits, 0u);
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

int pick_cluster_size_16_or_8() {
    static const int cl = [] {
        auto k = router_kernel<16, 8, RouterSync::cluster_reduce>;
        if (cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
            (void)cudaGetLastError();
            return 8;
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(16);
        cfg.blockDim = dim3(32 * k_experts / 16);
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 16;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int n = 0;
        if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
            (void)cudaGetLastError();
            n = 0;
        }
        return n > 0 ? 16 : 8;
    }();
    return cl;
}

}  // namespace

void router(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "dense::router: m must be in 1..8");
    SEPPIA_CHECK(args.x_bf16 && args.w_bf16 && args.bias && args.idx && args.wts,
                 "dense::router: null argument");

    gpu::GatesRouterPath mode = paths.gates_router;
    if (mode == gpu::GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        mode = gpu::GatesRouterPath::non_coop;
    }
    if (mode == gpu::GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        mode = gpu::GatesRouterPath::non_coop;
    }

    if (mode != gpu::GatesRouterPath::cluster_reduce) {
        SEPPIA_CHECK(args.workspace.scratch != nullptr &&
                         args.workspace.scratch_bytes >= router_logits_bytes(args.m),
                     "dense::router: workspace.scratch too small");
    }
    if (mode == gpu::GatesRouterPath::non_coop) {
        SEPPIA_CHECK(args.workspace.counters != nullptr &&
                         args.workspace.counter_bytes >= dense_counter_bytes(),
                     "dense::router: workspace.counters too small");
    }

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    if (mode == gpu::GatesRouterPath::cluster_reduce) {
        if (pick_cluster_size_16_or_8() == 16) {
            launch_router_sync<16, RouterSync::cluster_reduce>(args, use_pdl, stream);
        } else {
            launch_router_sync<8, RouterSync::cluster_reduce>(args, use_pdl, stream);
        }
    } else if (mode == gpu::GatesRouterPath::coop_grid) {
        launch_router_sync<16, RouterSync::coop_grid>(args, use_pdl, stream);
    } else {
        launch_router_fast<64>(args, use_pdl, stream);
    }
}

}  // namespace seppia::kernels::dense
