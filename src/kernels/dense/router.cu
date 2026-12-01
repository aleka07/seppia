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

template <int Nt>
__device__ __forceinline__ void select_top8_token(int t, int m, float bias_t,
                                                  const float* logits,
                                                  uint64_t (&keys)[k_experts], int (&cnt)[Nt],
                                                  float (&sel_s)[k_topk], int (&sel_e)[k_topk],
                                                  int* __restrict__ idx, float* __restrict__ wts) {
    float s = 0.0f;
    if (t < k_experts) {
        s = 1.0f / (1.0f + expf(-logits[t]));
        const uint32_t u = __float_as_uint(s + bias_t + 0.0f);
        const uint32_t o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        keys[t] = (static_cast<uint64_t>(o) << 7) | static_cast<uint64_t>(k_experts - 1 - t);
    }
    __syncthreads();
    {
        constexpr int k_parts = Nt / k_experts;
        constexpr int k_w = k_experts / k_parts;
        const int e = t % k_experts;
        const int part = t / k_experts;
        const uint64_t mine = keys[e];
        int c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < k_w; j += 4)
#pragma unroll
            for (int k = 0; k < 4; ++k) c[k] += (keys[part * k_w + j + k] > mine);
        cnt[t] = c[0] + c[1] + c[2] + c[3];
    }
    __syncthreads();
    if (t < k_experts) {
        int r = 0;
#pragma unroll
        for (int p = 0; p < Nt / k_experts; ++p) r += cnt[p * k_experts + t];
        if (r < k_topk) {
            sel_e[r] = t;
            sel_s[r] = s;
        }
    }
    __syncthreads();
    if (t < k_topk) {
        const float my_s = sel_s[t];
        float sum = my_s;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFu, sum, o);
        idx[m * k_topk + t] = sel_e[t];
        wts[m * k_topk + t] = my_s / (sum + 1e-20f) * 8.0f;
    }
}

enum class RouterSync : uint8_t {
    non_coop,
    coop_grid,
    cluster_reduce,
};

template <int Cl, int M, RouterSync Mode>
__global__ void __launch_bounds__(32 * k_experts / Cl)
router_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
              const float* __restrict__ bias, int* __restrict__ idx, float* __restrict__ wts,
              float* __restrict__ ws_logits, uint32_t* __restrict__ counters, uint32_t zero_opaque) {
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
    __shared__ uint64_t keys[k_experts];
    __shared__ int cnt[k_nt];
    __shared__ float sel_s[k_topk];
    __shared__ int sel_e[k_topk];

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
    const float b = t < k_experts ? __ldg(bias + t) : 0.0f;

    pdl_wait_fenced(zero_opaque);
    if constexpr (Mode != RouterSync::non_coop) {
        pdl_launch_dependents();
    }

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
        select_top8_token<k_nt>(t, rank, b, logits, keys, cnt, sel_s, sel_e, idx, wts);
#endif
    } else if constexpr (Mode == RouterSync::coop_grid) {
        if (t < M * k_rpc) {
            const int tok = t % M;
            const int r = t / M;
            ws_logits[tok * k_experts + rank * k_rpc + r] = part[tok][r];
        }
        cg::this_grid().sync();
        if (rank >= M) return;
        for (int e = t; e < k_experts; e += k_nt) logits[e] = __ldcg(ws_logits + rank * k_experts + e);
        __syncthreads();
        select_top8_token<k_nt>(t, rank, b, logits, keys, cnt, sel_s, sel_e, idx, wts);
    } else {
        if (t < M * k_rpc) {
            const int tok = t % M;
            const int r = t / M;
            __stcg(ws_logits + tok * k_experts + rank * k_rpc + r, part[tok][r]);
        }
        __shared__ uint32_t s_last;
        __threadfence();
        __syncthreads();
        if (t == 0) s_last = (atomicAdd(counters, 1u) == static_cast<uint32_t>(Cl - 1)) ? 1u : 0u;
        __syncthreads();
        if (!s_last) return;
        __threadfence();
        if (t == 0) counters[0] = 0u;
        __syncthreads();
        pdl_launch_dependents();

#pragma unroll
        for (int m = 0; m < M; ++m) {
            for (int e = t; e < k_experts; e += k_nt) logits[e] = __ldcg(ws_logits + m * k_experts + e);
            __syncthreads();
            select_top8_token<k_nt>(t, m, b, logits, keys, cnt, sel_s, sel_e, idx, wts);
            if (m + 1 < M) __syncthreads();
        }
    }
}

template <int Cl, RouterSync Mode>
void launch_router_mode(const Router& args, bool use_pdl, Stream stream) {
    auto* x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    auto* w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    auto* ws_logits = static_cast<float*>(args.workspace.scratch);
    uint32_t* counters = args.workspace.counters;
    const int cluster_dim = (Mode == RouterSync::cluster_reduce) ? Cl : 1;
    const bool coop = (Mode == RouterSync::coop_grid);

    auto go = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        launch_dense(router_kernel<Cl, MM, Mode>, dim3(static_cast<unsigned>(Cl)),
                     32 * k_experts / Cl, 0, cluster_dim, coop, use_pdl, stream, x, w, args.bias,
                     args.idx, args.wts, ws_logits, counters, 0u);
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
            launch_router_mode<16, RouterSync::cluster_reduce>(args, use_pdl, stream);
        } else {
            launch_router_mode<8, RouterSync::cluster_reduce>(args, use_pdl, stream);
        }
    } else if (mode == gpu::GatesRouterPath::coop_grid) {
        launch_router_mode<16, RouterSync::coop_grid>(args, use_pdl, stream);
    } else {
        launch_router_mode<16, RouterSync::non_coop>(args, use_pdl, stream);
    }
}

}  // namespace seppia::kernels::dense
