#include "kernels/draft/draft.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/draft/device.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::draft {
namespace {

constexpr int k_fold_rows = 32;
constexpr int k_fold_k = 16;
constexpr int k_fold_threads = k_rank;
static_assert(k_hidden % k_fold_k == 0);

__device__ __forceinline__ double load_unembed_f64(const void* unembed, const float* scales,
                                                   int row, int k) {
    if (scales == nullptr) {
        return static_cast<double>(
            bf16_bits_to_f32(static_cast<const uint16_t*>(unembed)[std::size_t(row) * k_hidden + k]));
    }
    const uint8_t q = static_cast<const uint8_t*>(unembed)[std::size_t(row) * k_hidden + k];
    const float f = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(q)).x;
    return static_cast<double>(round_bf16(__fmul_rn(f, scales[row])));
}

__device__ __forceinline__ uint16_t f64_to_bf16_bits(double x) {
    return f32_to_bf16_bits(__double2float_rn(x));
}

__global__ void __launch_bounds__(k_fold_threads)
    fold_w_kernel(const void* __restrict__ unembed, const float* __restrict__ scales, int rows,
                  const uint16_t* __restrict__ hw, uint16_t* __restrict__ fold_w) {
    __shared__ double us[k_fold_rows][k_fold_k];
    __shared__ double hs[k_fold_k][k_rank];
    const int r0 = blockIdx.x * k_fold_rows;
    const int t = threadIdx.x;
    double acc[k_fold_rows];
#pragma unroll
    for (int r = 0; r < k_fold_rows; ++r) acc[r] = 0.0;
    for (int k0 = 0; k0 < k_hidden; k0 += k_fold_k) {
        for (int idx = t; idx < k_fold_rows * k_fold_k; idx += k_fold_threads) {
            const int r = idx / k_fold_k;
            const int k = idx % k_fold_k;
            us[r][k] = r0 + r < rows ? load_unembed_f64(unembed, scales, r0 + r, k0 + k) : 0.0;
        }
#pragma unroll
        for (int k = 0; k < k_fold_k; ++k) {
            hs[k][t] = static_cast<double>(bf16_bits_to_f32(hw[std::size_t(k0 + k) * k_rank + t]));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < k_fold_k; ++k) {
            const double h = hs[k][t];
#pragma unroll
            for (int r = 0; r < k_fold_rows; ++r) acc[r] = fma(us[r][k], h, acc[r]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < k_fold_rows; ++r) {
        if (r0 + r < rows) fold_w[std::size_t(r0 + r) * k_rank + t] = f64_to_bf16_bits(acc[r]);
    }
}

__global__ void __launch_bounds__(256)
    fold_b_kernel(const void* __restrict__ unembed, const float* __restrict__ scales, int rows,
                  const uint16_t* __restrict__ hb, uint16_t* __restrict__ fold_b) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    double acc = 0.0;
    for (int k = lane; k < k_hidden; k += 32) {
        acc = fma(load_unembed_f64(unembed, scales, row, k),
                  static_cast<double>(bf16_bits_to_f32(hb[k])), acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) fold_b[row] = f64_to_bf16_bits(acc);
}

}  // namespace

void fold_head(const void* unembed, const float* unembed_scales, int rows,
               const uint16_t* hw_bf16, const uint16_t* hb_bf16, uint16_t* fold_w_bf16,
               uint16_t* fold_b_bf16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(unembed != nullptr && hw_bf16 != nullptr && hb_bf16 != nullptr &&
                     fold_w_bf16 != nullptr && fold_b_bf16 != nullptr,
                 "draft::fold_head: null pointer");
    const unsigned w_blocks =
        static_cast<unsigned>((std::size_t(rows) + k_fold_rows - 1) / k_fold_rows);
    const unsigned b_blocks = static_cast<unsigned>((std::size_t(rows) * 32 + 255) / 256);
    fold_w_kernel<<<w_blocks, k_fold_threads, 0, stream>>>(unembed, unembed_scales, rows, hw_bf16,
                                                           fold_w_bf16);
    CUDA_CHECK(cudaGetLastError());
    fold_b_kernel<<<b_blocks, 256, 0, stream>>>(unembed, unembed_scales, rows, hb_bf16, fold_b_bf16);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::draft
