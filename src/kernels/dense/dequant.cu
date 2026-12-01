#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::dense {
namespace {

__global__ void __launch_bounds__(256) fp8_rows_kernel(const __nv_bfloat16* __restrict__ w,
                                                       int rows, int cols,
                                                       __nv_fp8_storage_t* __restrict__ q,
                                                       float* __restrict__ scales) {
    const int lane = threadIdx.x & 31;
    const int row = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x)) >>
                    5;
    if (row >= rows) return;
    const __nv_bfloat16* wr = w + static_cast<std::size_t>(row) * cols;
    float amax = 0.0f;
    for (int k = lane; k < cols; k += 32) amax = fmaxf(amax, fabsf(__bfloat162float(wr[k])));
    amax = warp_reduce_max(amax);
    const float s = amax / 448.0f;
    if (lane == 0) scales[row] = s;
    for (int k = lane; k < cols; k += 32) {
        q[static_cast<std::size_t>(row) * cols + k] =
            s > 0.0f ? __nv_cvt_float_to_fp8(__bfloat162float(wr[k]) / s, __NV_SATFINITE, __NV_E4M3)
                     : 0;
    }
}

// Sign-magnitude word layout [m0|s2, m3|s0, m1|s3, m2|s1] pairs with i8_sm_{lo,hi}_to_bf16x2.
__global__ void __launch_bounds__(256) int8_rows_kernel(const __nv_bfloat16* __restrict__ w,
                                                        int rows, int cols,
                                                        uint32_t* __restrict__ q,
                                                        float* __restrict__ scales) {
    const int lane = threadIdx.x & 31;
    const int row = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x)) >>
                    5;
    if (row >= rows) return;
    const __nv_bfloat16* wr = w + static_cast<std::size_t>(row) * cols;
    float amax = 0.0f;
    for (int k = lane; k < cols; k += 32) amax = fmaxf(amax, fabsf(__bfloat162float(wr[k])));
    amax = warp_reduce_max(amax);
    const float s = amax / 127.0f;
    if (lane == 0) scales[row] = s;
    for (int k4 = lane; k4 < cols / 4; k4 += 32) {
        uint32_t m[4], g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = s > 0.0f ? rintf(__bfloat162float(wr[4 * k4 + j]) / s) : 0.0f;
            m[j] = static_cast<uint32_t>(fminf(fabsf(v), 127.0f));
            g[j] = v < 0.0f ? 0x80u : 0u;
        }
        q[static_cast<std::size_t>(row) * (cols / 4) + k4] =
            (m[0] | g[2]) | ((m[3] | g[0]) << 8) | ((m[1] | g[3]) << 16) | ((m[2] | g[1]) << 24);
    }
}

__global__ void __launch_bounds__(256) dequant_fp8_rows_kernel(const uint4* __restrict__ q,
                                                               const float* __restrict__ scales,
                                                               const int32_t* __restrict__ row_map,
                                                               int cols, int64_t total16,
                                                               __nv_bfloat16* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total16) return;
    const int64_t row = (i * 16) / cols;
    const int64_t col16 = (i * 16) % cols;
    const int64_t phys_row = row_map ? static_cast<int64_t>(__ldg(row_map + row)) : row;
    const float s = __ldg(scales + phys_row);
    const uint4 u = __ldg(q + phys_row * (cols / 16) + col16 / 16);
    float f[16];
    fp8x::unpack_e4m3x16(u, f);
    uint4* dst = reinterpret_cast<uint4*>(out + i * 16);
    dst[0] = make_uint4(pack_bf16x2(f[0] * s, f[1] * s), pack_bf16x2(f[2] * s, f[3] * s),
                        pack_bf16x2(f[4] * s, f[5] * s), pack_bf16x2(f[6] * s, f[7] * s));
    dst[1] = make_uint4(pack_bf16x2(f[8] * s, f[9] * s), pack_bf16x2(f[10] * s, f[11] * s),
                        pack_bf16x2(f[12] * s, f[13] * s), pack_bf16x2(f[14] * s, f[15] * s));
}

__global__ void __launch_bounds__(256) dequant_int8_rows_kernel(const uint4* __restrict__ q,
                                                                const float* __restrict__ scales,
                                                                const int32_t* __restrict__ row_map,
                                                                int cols, int64_t total16,
                                                                __nv_bfloat16* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total16) return;
    const int64_t row = (i * 16) / cols;
    const int64_t col16 = (i * 16) % cols;
    const int64_t phys_row = row_map ? static_cast<int64_t>(__ldg(row_map + row)) : row;
    const float s = __ldg(scales + phys_row) * k_int8_sm_unit;
    const uint4 u = __ldg(q + phys_row * (cols / 16) + col16 / 16);
    float f[16];
    unpack_i8_sm_x16(u, f);
    uint4* dst = reinterpret_cast<uint4*>(out + i * 16);
    dst[0] = make_uint4(pack_bf16x2(f[0] * s, f[1] * s), pack_bf16x2(f[2] * s, f[3] * s),
                        pack_bf16x2(f[4] * s, f[5] * s), pack_bf16x2(f[6] * s, f[7] * s));
    dst[1] = make_uint4(pack_bf16x2(f[8] * s, f[9] * s), pack_bf16x2(f[10] * s, f[11] * s),
                        pack_bf16x2(f[12] * s, f[13] * s), pack_bf16x2(f[14] * s, f[15] * s));
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256) dequant_tile_rows_kernel(weights::Dense w, int64_t total8,
                                                                uint4* __restrict__ out_u4) {
    using Tile = WeightTile<Fmt>;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total8) return;
    const int cols8 = w.cols / 8;
    const int row = static_cast<int>(i / cols8);
    const int col = static_cast<int>((i % cols8) * 8);
    const int phys_row = w.row_map ? __ldg(w.row_map + row) : row;
    const typename Tile::BlockState st = Tile::load_block(w, phys_row, col / Tile::k_block_k);
    uint32_t bf[4];
    Tile::decode8(st, col % Tile::k_block_k, bf);
    out_u4[i] = make_uint4(bf[0], bf[1], bf[2], bf[3]);
}

}  // namespace

void dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(w.rows >= 0 && w.cols > 0 && (w.cols % 8 == 0), "dense::dequant_rows: bad shape");
    if (w.rows == 0) return;
    SEPPIA_CHECK(w.data != nullptr && out_bf16 != nullptr, "dense::dequant_rows: null pointer");

    if (w.format == weights::DenseFormat::fp8) {
        SEPPIA_CHECK(w.scales != nullptr && (w.cols % 16 == 0), "dense::dequant_rows fp8: bad layout");
        const int64_t total16 = static_cast<int64_t>(w.rows) * (w.cols / 16);
        dequant_fp8_rows_kernel<<<static_cast<unsigned>((total16 + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint4*>(w.data), static_cast<const float*>(w.scales), w.row_map,
            w.cols, total16, static_cast<__nv_bfloat16*>(out_bf16));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (w.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(w.scales != nullptr && (w.cols % 16 == 0), "dense::dequant_rows int8: bad layout");
        const int64_t total16 = static_cast<int64_t>(w.rows) * (w.cols / 16);
        dequant_int8_rows_kernel<<<static_cast<unsigned>((total16 + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint4*>(w.data), static_cast<const float*>(w.scales), w.row_map,
            w.cols, total16, static_cast<__nv_bfloat16*>(out_bf16));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t total8 = static_cast<int64_t>(w.rows) * (w.cols / 8);
    const unsigned grid = static_cast<unsigned>((total8 + 255) / 256);
    auto* dst = static_cast<uint4*>(out_bf16);

    switch (w.format) {
        case weights::DenseFormat::bf16:
            dequant_tile_rows_kernel<weights::DenseFormat::bf16><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::int4:
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr && (w.cols % 128 == 0),
                         "dense::dequant_rows int4: requires group_elems == 128 and cols % 128 == 0");
            dequant_tile_rows_kernel<weights::DenseFormat::int4><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::q4_0:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense::dequant_rows q4_0: cols % 32 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::q4_0><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::q5_0:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense::dequant_rows q5_0: cols % 32 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::q5_0><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::q8_0:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense::dequant_rows q8_0: cols % 32 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::q8_0><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::q4_k:
            SEPPIA_CHECK((w.cols % 256) == 0, "dense::dequant_rows q4_k: cols % 256 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::q4_k><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::q5_k:
            SEPPIA_CHECK((w.cols % 256) == 0, "dense::dequant_rows q5_k: cols % 256 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::q5_k><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::q6_k:
            SEPPIA_CHECK((w.cols % 256) == 0, "dense::dequant_rows q6_k: cols % 256 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::q6_k><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::iq4_nl:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense::dequant_rows iq4_nl: cols % 32 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::iq4_nl><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::iq4_xs:
            SEPPIA_CHECK((w.cols % 256) == 0, "dense::dequant_rows iq4_xs: cols % 256 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::iq4_xs><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        case weights::DenseFormat::mxfp4:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense::dequant_rows mxfp4: cols % 32 != 0");
            dequant_tile_rows_kernel<weights::DenseFormat::mxfp4><<<grid, 256, 0, stream>>>(w, total8, dst);
            break;
        default:
            SEPPIA_CHECK(false, "dense::dequant_rows: unsupported format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void quantize_fp8_rows(const void* w_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                       Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0, "dense::quantize_fp8_rows: bad shape");
    if (rows == 0) return;
    SEPPIA_CHECK(w_bf16 && out_fp8 && out_scales, "dense::quantize_fp8_rows: null pointer");
    fp8_rows_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_bf16), rows, cols,
        static_cast<__nv_fp8_storage_t*>(out_fp8), out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_int8_rows(const void* w_bf16, int rows, int cols, void* out_int8, float* out_scales,
                        Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0),
                 "dense::quantize_int8_rows: cols must be a multiple of 16");
    if (rows == 0) return;
    SEPPIA_CHECK(w_bf16 && out_int8 && out_scales, "dense::quantize_int8_rows: null pointer");
    int8_rows_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_bf16), rows, cols, static_cast<uint32_t*>(out_int8),
        out_scales);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
