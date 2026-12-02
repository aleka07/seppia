#include "kernels/draft/draft.h"

#include "core/host/check.h"
#include "kernels/draft/device.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::draft {
namespace {

constexpr int k_fold_rows = 32;
constexpr int k_fold_k = 16;
constexpr int k_fold_threads = k_rank;
constexpr int k_small_splitk = 8;
static_assert(k_hidden % k_fold_k == 0 && k_hidden % k_small_splitk == 0);

__device__ __forceinline__ float load_unembed_f32(const void* unembed, const float* scales,
                                                  int row, int k) {
    if (scales == nullptr) {
        return bf16_bits_to_f32(
            static_cast<const uint16_t*>(unembed)[std::size_t(row) * k_hidden + k]);
    }
    const uint8_t q = static_cast<const uint8_t*>(unembed)[std::size_t(row) * k_hidden + k];
    const float f = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(q)).x;
    return round_bf16(__fmul_rn(f, scales[row]));
}

__global__ void __launch_bounds__(k_fold_threads)
    fold_w_bulk_kernel(const void* __restrict__ unembed, const float* __restrict__ scales, int rows,
                       const uint16_t* __restrict__ hw, uint16_t* __restrict__ fold_w) {
    __shared__ float us[k_fold_rows][k_fold_k];
    __shared__ float hs[k_fold_k][k_rank];
    const int r0 = blockIdx.x * k_fold_rows;
    const int t = threadIdx.x;
    float acc[k_fold_rows];
#pragma unroll
    for (int r = 0; r < k_fold_rows; ++r) acc[r] = 0.0f;
    for (int k0 = 0; k0 < k_hidden; k0 += k_fold_k) {
        for (int idx = t; idx < k_fold_rows * k_fold_k; idx += k_fold_threads) {
            const int r = idx / k_fold_k;
            const int k = idx % k_fold_k;
            us[r][k] = r0 + r < rows ? load_unembed_f32(unembed, scales, r0 + r, k0 + k) : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < k_fold_k; ++k) {
            hs[k][t] = bf16_bits_to_f32(hw[std::size_t(k0 + k) * k_rank + t]);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < k_fold_k; ++k) {
            const float h = hs[k][t];
#pragma unroll
            for (int r = 0; r < k_fold_rows; ++r) acc[r] = fmaf(us[r][k], h, acc[r]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < k_fold_rows; ++r) {
        if (r0 + r < rows) fold_w[std::size_t(r0 + r) * k_rank + t] = f32_to_bf16_bits(acc[r]);
    }
}

__global__ void __launch_bounds__(256)
    fold_w_small_kernel(const void* __restrict__ unembed, const float* __restrict__ scales,
                        const uint16_t* __restrict__ hw, uint16_t* __restrict__ fold_w) {
    __shared__ float red[k_small_splitk][32];
    const int row = blockIdx.x;
    const int col = blockIdx.y * 32 + (threadIdx.x & 31);
    const int warp = threadIdx.x >> 5;
    const int k_per = k_hidden / k_small_splitk;
    const int k0 = warp * k_per;
    float acc = 0.0f;
    for (int k = k0; k < k0 + k_per; ++k) {
        acc = fmaf(load_unembed_f32(unembed, scales, row, k),
                   bf16_bits_to_f32(hw[std::size_t(k) * k_rank + col]), acc);
    }
    red[warp][threadIdx.x & 31] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < k_small_splitk; ++w) sum += red[w][threadIdx.x & 31];
        fold_w[std::size_t(row) * k_rank + col] = f32_to_bf16_bits(sum);
    }
}

__global__ void __launch_bounds__(256)
    fold_b_kernel(const void* __restrict__ unembed, const float* __restrict__ scales, int rows,
                  const uint16_t* __restrict__ hb, uint16_t* __restrict__ fold_b) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int k = lane; k < k_hidden; k += 32) {
        acc = fmaf(load_unembed_f32(unembed, scales, row, k), bf16_bits_to_f32(hb[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) fold_b[row] = f32_to_bf16_bits(acc);
}

}  // namespace

void fold_head(const void* unembed, const float* unembed_scales, int rows,
               const uint16_t* hw_bf16, const uint16_t* hb_bf16, uint16_t* fold_w_bf16,
               uint16_t* fold_b_bf16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(unembed != nullptr && hw_bf16 != nullptr && hb_bf16 != nullptr &&
                     fold_w_bf16 != nullptr && fold_b_bf16 != nullptr,
                 "draft::fold_head: null pointer");
    if (rows <= 32) {
        fold_w_small_kernel<<<dim3(static_cast<unsigned>(rows), k_rank / 32), 256, 0, stream>>>(
            unembed, unembed_scales, hw_bf16, fold_w_bf16);
    } else {
        const unsigned w_blocks =
            static_cast<unsigned>((std::size_t(rows) + k_fold_rows - 1) / k_fold_rows);
        fold_w_bulk_kernel<<<w_blocks, k_fold_threads, 0, stream>>>(unembed, unembed_scales, rows,
                                                                    hw_bf16, fold_w_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
    const unsigned b_blocks = static_cast<unsigned>((std::size_t(rows) * 32 + 255) / 256);
    fold_b_kernel<<<b_blocks, 256, 0, stream>>>(unembed, unembed_scales, rows, hb_bf16, fold_b_bf16);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::draft
