#pragma once

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace seppia::kernels::dense::detail {

inline constexpr int k_h = arch::k_hidden;
inline constexpr float k_eps = 1e-6f;
inline constexpr int k_cl = 16;

constexpr std::size_t gates_down_bytes(int max_m) noexcept {
    return math::align_up(static_cast<std::size_t>(k_max_gates) * max_m * k_gate_rank * sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t gates_ss_bytes(int max_m) noexcept {
    return math::align_up(static_cast<std::size_t>(k_max_gates) * k_cl * max_m * sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t gates_gated_bytes(int max_m) noexcept {
    return math::align_up(static_cast<std::size_t>(k_max_gates) * max_m * k_h * sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t router_logits_bytes(int max_m) noexcept {
    return math::align_up(static_cast<std::size_t>(max_m) * arch::k_experts * sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t dense_scratch_bytes(int max_m) noexcept {
    const std::size_t g_bytes =
        gates_down_bytes(max_m) + gates_ss_bytes(max_m) + gates_gated_bytes(max_m);
    const std::size_t r_bytes = router_logits_bytes(max_m);
    return g_bytes > r_bytes ? g_bytes : r_bytes;
}

constexpr std::size_t dense_counter_bytes() noexcept {
    return std::size_t{256};
}

__host__ __device__ constexpr int pow2_ceil(int n) noexcept {
    return n <= 1 ? 1 : 2 * pow2_ceil((n + 1) / 2);
}

// Recursive template stages prevent nvcc from spilling t[P] to local memory when P >= 16.
template <int O, int P>
__device__ __forceinline__ void transpose_stage(float (&t)[P], uint32_t mask, int lane) {
    if constexpr (O >= 1) {
        const bool up = (lane & O) != 0;
#pragma unroll
        for (int i = 0; i < O; ++i) {
            const float send = up ? t[i] : t[i + O];
            const float keep = up ? t[i + O] : t[i];
            t[i] = keep + __shfl_xor_sync(mask, send, O);
        }
        transpose_stage<O / 2>(t, mask, lane);
    }
}

template <int Lanes, int N>
__device__ __forceinline__ float reduce_scatter(const float (&in)[N]) {
    constexpr int P = pow2_ceil(N);
    static_assert(P <= Lanes);
    const uint32_t mask = lane_group_mask<Lanes>();
    const int lane = threadIdx.x & 31;
    float t[P];
#pragma unroll
    for (int i = 0; i < P; ++i) t[i] = i < N ? in[i] : 0.0f;
#pragma unroll
    for (int o = Lanes / 2; o >= P; o >>= 1) {
#pragma unroll
        for (int i = 0; i < P; ++i) t[i] += __shfl_xor_sync(mask, t[i], o);
    }
    transpose_stage<P / 2>(t, mask, lane);
    return t[0];
}

template <int N>
__host__ __device__ constexpr int block_sum_slots() noexcept {
    return N < 6 ? N : 32;
}

template <int N, int Nw>
__device__ __forceinline__ void block_sum_bcast(float (&v)[N], float* scratch) {
    static_assert(N <= 32);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if constexpr (N < 6) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = group_reduce_sum<32>(v[i]);
        if (lane < N) {
            float mine = v[0];
#pragma unroll
            for (int i = 1; i < N; ++i) mine = (lane == i) ? v[i] : mine;
            scratch[warp * 32 + lane] = mine;
        }
    } else {
        const float part = reduce_scatter<32, N>(v);
        if (lane < pow2_ceil(N)) scratch[warp * 32 + lane] = part;
    }
    __syncthreads();
    float s = 0.0f;
    if (lane < N) {
#pragma unroll
        for (int w = 0; w < Nw; ++w) s += scratch[w * 32 + lane];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = __shfl_sync(0xFFFFFFFFu, s, i);
}

#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t dsmem_remote(uint32_t addr, int rank) {
    uint32_t o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(addr), "r"(rank));
    return o;
}

__device__ __forceinline__ void dsmem_st_async4(uint32_t addr, float4 v, uint32_t mb) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(addr), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)),
                    "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)), "r"(mb)
                 : "memory");
}

__device__ __forceinline__ void dsmem_mb_init(uint32_t mb) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
}

__device__ __forceinline__ void dsmem_fence_mb_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void dsmem_mb_expect(uint32_t mb, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(bytes) : "memory");
}

__device__ __forceinline__ void dsmem_mb_wait(uint32_t mb) {
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}"
                 :: "r"(mb)
                 : "memory");
}
#endif

template <class... KArgs, class... Args>
void launch_dense(void (*kernel)(KArgs...), dim3 grid, int block, std::size_t smem_bytes,
                  int cluster_dim, bool coop, bool use_pdl, cudaStream_t stream, Args&&... args) {
    if (cluster_dim > 8) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
    if (smem_bytes > 0) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem_bytes)));
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(static_cast<unsigned>(block));
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    int n = 0;
    if (cluster_dim > 1) {
        attrs[n].id = cudaLaunchAttributeClusterDimension;
        attrs[n].val.clusterDim.x = static_cast<unsigned>(cluster_dim);
        attrs[n].val.clusterDim.y = 1;
        attrs[n].val.clusterDim.z = 1;
        ++n;
    } else if (coop) {
        attrs[n].id = cudaLaunchAttributeCooperative;
        attrs[n].val.cooperative = 1;
        ++n;
    }
    if (use_pdl) {
        attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[n].val.programmaticStreamSerializationAllowed = 1;
        ++n;
    }
    cfg.attrs = n > 0 ? attrs : nullptr;
    cfg.numAttrs = n;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
}

}  // namespace seppia::kernels::dense::detail
