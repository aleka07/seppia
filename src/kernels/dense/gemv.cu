#include "kernels/dense/reduce.cuh"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_mma_u_bf16 = 3;
constexpr int k_mma_u_q = 3;
constexpr int k_proj_splitk = 6;
constexpr int k_conv_splitk = 8;
constexpr int k_head_splitk = 6;

void validate_dense(const weights::Dense& w, int expected_k, bool allow_row_map) {
    SEPPIA_CHECK(w.data != nullptr && w.rows > 0 && w.cols > 0, "dense: empty weight matrix");
    SEPPIA_CHECK(expected_k <= 0 || w.cols == expected_k, "dense: unexpected weight cols");
    SEPPIA_CHECK(allow_row_map || w.row_map == nullptr, "dense: row_map not supported for this op");
    switch (w.format) {
        case weights::DenseFormat::bf16:
            SEPPIA_CHECK(w.scales == nullptr && (w.cols % 8 == 0), "dense bf16: bad layout");
            break;
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::int8:
            SEPPIA_CHECK(w.scales != nullptr && (w.cols % 16 == 0), "dense fp8/int8: bad layout");
            break;
        case weights::DenseFormat::int4:
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr && (w.cols % 128 == 0),
                         "dense int4: requires group_elems == 128 and cols % 128 == 0");
            break;
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense 32-block quant: cols % 32 != 0");
            break;
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            SEPPIA_CHECK((w.cols % 256) == 0, "dense 256-block quant: cols % 256 != 0");
            break;
    }
}

// On sm_90+ PDL, memory-clobber loads keep dependent activation reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_x_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void pdl_fence_and_launch(uint32_t zero_opaque) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();
#else
    (void)zero_opaque;
#endif
}

template <int M>
struct ProjEpi {
    static constexpr int k_inputs = 3;
    static constexpr bool k_scatter = true;
    const __nv_bfloat16* xin;
    const int* segments;
    int nseg;
    int rows;
    float* out;

    __device__ __forceinline__ int input_of(int row) const {
        for (int s = 0; s < nseg; ++s) {
            const int b = __ldg(segments + 3 * s);
            const int e = __ldg(segments + 3 * s + 1);
            if (row >= b && row < e) return __ldg(segments + 3 * s + 2);
        }
        return -1;
    }

    __device__ __forceinline__ const __nv_bfloat16* x_of(int i) const {
        return xin + static_cast<std::size_t>(i) * M * k_h;
    }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        out[static_cast<std::size_t>(m) * rows + row] = round_bf16(v);
    }
};

template <int M>
struct HeadEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    const __nv_bfloat16* x;
    int vocab;
    float* out;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        out[static_cast<std::size_t>(m) * vocab + row] = tanhf(round_bf16(v) / 30.0f) * 30.0f;
    }
};

template <int M>
struct GemvEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    const __nv_bfloat16* x;
    int rows;
    float* out;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        out[static_cast<std::size_t>(m) * rows + row] = round_bf16(v);
    }
};

template <int M>
struct ConvEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = false;
    const __nv_bfloat16* x;
    const float* conv_w;
    float* state;
    float* out;
    float* hist;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void load_ext(int c, const float (&acc)[M],
                                             float (&ext)[M + 3]) const {
#pragma unroll
        for (int j = 0; j < 3; ++j) ext[j] = state[j * k_h + c];
#pragma unroll
        for (int m = 0; m < M; ++m) ext[3 + m] = round_bf16(acc[m]);
    }

    __device__ __forceinline__ void emit_token_w(int c, int m, float4 cw,
                                                 const float (&ext)[M + 3]) const {
        const float s = cw.x * ext[m] + cw.y * ext[m + 1] + cw.z * ext[m + 2] + cw.w * ext[m + 3];
        out[static_cast<std::size_t>(m) * k_h + c] = (s + ext[m + 3]) * (1.0f / sqrtf(5.0f));
        if (hist) hist[static_cast<std::size_t>(m) * k_h + c] = ext[m + 3];
    }

    __device__ __forceinline__ void store(int c, const float (&acc)[M], int gl,
                                          uint32_t mask) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (gl == m) emit_token_w(c, m, cw, ext);
        }
        __syncwarp(mask);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (gl == 8 + j) state[j * k_h + c] = ext[M + j];
        }
    }

    __device__ __forceinline__ void store_row(int c, const float (&acc)[M]) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) emit_token_w(c, m, cw, ext);
#pragma unroll
        for (int j = 0; j < 3; ++j) state[j * k_h + c] = ext[M + j];
    }
};

template <weights::DenseFormat Fmt>
__device__ __forceinline__ float native_row_scale(const float* scales, std::size_t wrow) {
    if constexpr (Fmt == weights::DenseFormat::bf16) return 1.0f;
    else if constexpr (Fmt == weights::DenseFormat::fp8) return __ldg(scales + wrow);
    else return __ldg(scales + wrow) * k_int8_sm_unit;
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void mma_step_dep(float (&c)[4], const uint4& av, const uint4& bv,
                                             const uint4 (&xv)[Fmt != weights::DenseFormat::bf16 ? 2 : 1],
                                             uint32_t dep) {
    if constexpr (Fmt == weights::DenseFormat::int8) {
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t xw[8] = {xv[0].x, xv[0].y, xv[0].z, xv[0].w,
                                xv[1].x, xv[1].y, xv[1].z, xv[1].w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t af[4] = {i8_sm_lo_to_bf16x2(aw[s]), i8_sm_lo_to_bf16x2(bw[s]),
                                    i8_sm_hi_to_bf16x2(aw[s]), i8_sm_hi_to_bf16x2(bw[s])};
            mma_m16n8k16_bf16(c, af, xw[2 * s] ^ dep, xw[2 * s + 1]);
        }
    } else if constexpr (Fmt == weights::DenseFormat::fp8) {
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t xw[8] = {xv[0].x, xv[0].y, xv[0].z, xv[0].w,
                                xv[1].x, xv[1].y, xv[1].z, xv[1].w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t af[4] = {
                fp8x::e4m3x2_to_bf16x2(aw[s]), fp8x::e4m3x2_to_bf16x2(bw[s]),
                fp8x::e4m3x2_to_bf16x2(aw[s] >> 16), fp8x::e4m3x2_to_bf16x2(bw[s] >> 16),
            };
            mma_m16n8k16_bf16(c, af, xw[2 * s] ^ dep, xw[2 * s + 1]);
        }
    } else {
        const uint32_t af0[4] = {av.x, bv.x, av.y, bv.y};
        const uint32_t af1[4] = {av.z, bv.z, av.w, bv.w};
        mma_m16n8k16_bf16(c, af0, xv[0].x ^ dep, xv[0].y);
        mma_m16n8k16_bf16(c, af1, xv[0].z ^ dep, xv[0].w);
    }
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int Block, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(Block) gemv_vec_kernel(const uint8_t* __restrict__ w,
                                                         const float* __restrict__ scales, int rows,
                                                         uint32_t zero_opaque, Epi epi,
                                                         const int32_t* __restrict__ row_map) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (k_epc * Lanes);
    static_assert(K % (k_epc * Lanes) == 0);
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * (Fmt != weights::DenseFormat::bf16 ? 1 : 2);

    const int gl = threadIdx.x % Lanes;
    const int row = (static_cast<int>(blockIdx.x) * Block + static_cast<int>(threadIdx.x)) / Lanes;
    if (row >= rows) return;
    const int in = epi.input_of(row);
    if (in < 0) return;
    const __nv_bfloat16* x = epi.x_of(in);

    const std::size_t wrow = Gather ? static_cast<std::size_t>(__ldg(row_map + row))
                                    : static_cast<std::size_t>(row);
    const uint8_t* wr = w + wrow * k_row_bytes + static_cast<std::size_t>(gl) * 16;
    const uint64_t wpol = l2::policy<Evict>();
    uint4 wv[k_ch];
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        wv[i] = l2::ld_stream<Evict>(wr + static_cast<std::size_t>(i) * Lanes * 16, wpol);
    }
    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        const int col = (i * Lanes + gl) * k_epc;
        float wf[k_epc];
        if constexpr (Fmt == weights::DenseFormat::fp8) {
            fp8x::unpack_e4m3x16(wv[i], wf);
        } else if constexpr (Fmt == weights::DenseFormat::int8) {
            unpack_i8_sm_x16(wv[i], wf);
        } else {
            unpack_bf16x8(wv[i], wf);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = x + static_cast<std::size_t>(m) * K + col;
            if constexpr (k_epc == 16) {
                float xf_lo[8], xf_hi[8];
                unpack_bf16x8(load_x_u4(xm), xf_lo);
                unpack_bf16x8(load_x_u4(xm + 8), xf_hi);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[m] = fmaf(wf[j], xf_lo[j], acc[m]);
                    acc[m] = fmaf(wf[8 + j], xf_hi[j], acc[m]);
                }
            } else {
                float xf[8];
                unpack_bf16x8(load_x_u4(xm), xf);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[m] = fmaf(wf[j], xf[j], acc[m]);
            }
        }
    }

    const float scale = native_row_scale<Fmt>(scales, wrow);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = group_reduce_sum<Lanes>(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (gl == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, gl, lane_group_mask<Lanes>());
    }
}

template <weights::DenseFormat Fmt, int K, int M, int SplitK, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK)
gemv_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_x_vecs = k_cpl / 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;
    // Stride 17 avoids 2-way bank conflicts during MMA store and epilogue coalesced read.
    __shared__ float cs[SplitK][8][17];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? epi.input_of(ra) : -1;
    const int ib = rb < rows ? epi.input_of(rb) : -1;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    auto wrow = [&](int r) {
        return Gather ? static_cast<std::size_t>(__ldg(row_map + r)) : static_cast<std::size_t>(r);
    };
    const std::size_t wra = (Gather && ia >= 0) ? wrow(ra) : static_cast<std::size_t>(ra);
    const std::size_t wrb = (Gather && ib >= 0) ? wrow(rb) : static_cast<std::size_t>(rb);

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);

    const int in0 = (Epi::k_inputs == 1) ? 0 : __shfl_sync(0xFFFFFFFFu, ia, 0);
    const bool uniform_valid =
        (Epi::k_inputs == 1) ? (r0 + 16 <= rows)
                             : ((in0 >= 0) && __all_sync(0xFFFFFFFFu, ia == in0 && ib == in0));

    if (uniform_valid) {
        const uint8_t* wa = w + wra * k_row_bytes + c0_bytes;
        const uint8_t* wb = w + wrb * k_row_bytes + c0_bytes;
        const __nv_bfloat16* xp = epi.x_of(in0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
#pragma unroll 1
        for (int jb = 0; jb < k_nj; jb += U) {
            uint4 a_vec[U], b_vec[U], x_vec[U][k_x_vecs];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
                a_vec[u] = l2::ld_stream<Evict>(wa + off, wpol);
                b_vec[u] = l2::ld_stream<Evict>(wb + off, wpol);
            }
            if (jb == 0) pdl_fence_and_launch(zero_opaque);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
#pragma unroll
                for (int h = 0; h < k_x_vecs; ++h) {
                    x_vec[u][h] = lx ? load_x_u4(xp + xoff + 8 * h) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            // Opaque dependency keeps all U weight loads issued before the first MMA of the batch.
            uint32_t dep = 0;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                dep ^= a_vec[u].x ^ a_vec[u].w ^ b_vec[u].x ^ b_vec[u].w;
#pragma unroll
                for (int h = 0; h < k_x_vecs; ++h) dep ^= x_vec[u][h].x;
            }
            dep &= zero_opaque;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                mma_step_dep<Fmt>(c, a_vec[u], b_vec[u], x_vec[u], dep);
            }
        }
    } else {
        bool waited = false;
        auto run_pred = [&](int cur) {
            const bool la = (ia == cur);
            const bool lb = (ib == cur);
            const uint8_t* wa = w + (la ? wra : 0) * k_row_bytes + c0_bytes;
            const uint8_t* wb = w + (lb ? wrb : 0) * k_row_bytes + c0_bytes;
            const __nv_bfloat16* xp = epi.x_of(cur) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
#pragma unroll 1
            for (int jb = 0; jb < k_nj; jb += U) {
                uint4 a_vec[U], b_vec[U], x_vec[U][k_x_vecs];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
                    a_vec[u] = la ? l2::ld_stream<Evict>(wa + off, wpol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                    b_vec[u] = lb ? l2::ld_stream<Evict>(wb + off, wpol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                }
                if (!waited) {
                    pdl_fence_and_launch(zero_opaque);
                    waited = true;
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
#pragma unroll
                    for (int h = 0; h < k_x_vecs; ++h) {
                        x_vec[u][h] = lx ? load_x_u4(xp + xoff + 8 * h)
                                         : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                uint32_t dep = 0;
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    dep ^= a_vec[u].x ^ a_vec[u].w ^ b_vec[u].x ^ b_vec[u].w;
#pragma unroll
                    for (int h = 0; h < k_x_vecs; ++h) dep ^= x_vec[u][h].x;
                }
                dep &= zero_opaque;
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    mma_step_dep<Fmt>(c, a_vec[u], b_vec[u], x_vec[u], dep);
                }
            }
        };
        if constexpr (Epi::k_inputs == 1) {
            run_pred(0);
        } else {
#pragma unroll 1
            for (int i = 0; i < Epi::k_inputs; ++i) {
                if (__any_sync(0xFFFFFFFFu, ia == i || ib == i)) run_pred(i);
            }
        }
    }

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    cs[warp][2 * t][g + 8] = c[2];
    cs[warp][2 * t + 1][g + 8] = c[3];
    __syncthreads();

    auto total = [&](int r, int m) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
        return s;
    };
    if constexpr (Epi::k_scatter) {
        for (int k = threadIdx.x; k < 16 * M; k += 32 * SplitK) {
            const int m = k >> 4;
            const int r = k & 15;
            const int row = r0 + r;
            if (row < rows && (uniform_valid || epi.input_of(row) >= 0)) {
                epi.store1(row, m, total(r, m) * native_row_scale<Fmt>(scales, wrow(row)));
            }
        }
    } else {
        const int r = threadIdx.x;
        const int row = r0 + r;
        if (r < 16 && row < rows) {
            const float scale = native_row_scale<Fmt>(scales, wrow(row));
            float y[M];
#pragma unroll
            for (int m = 0; m < M; ++m) y[m] = total(r, m) * scale;
            epi.store_row(row, y);
        }
    }
}

template <weights::DenseFormat Fmt, int K, int NTile, int SplitK, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(NTile * SplitK * 32)
gemv_wo_m1_splitk_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                         uint32_t zero_opaque, Epi epi) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (SplitK * 32 * k_epc);
    static_assert(K % (SplitK * 32 * k_epc) == 0);
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    __shared__ float sm[NTile][SplitK];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp / SplitK;
    const int sk = warp % SplitK;
    const int row = static_cast<int>(blockIdx.x) * NTile + lr;
    const uint64_t wpol = l2::policy<Evict>();

    const std::size_t c_base = static_cast<std::size_t>(sk * k_ch * 32 + lane) * 16;
    const uint8_t* wr = w + static_cast<std::size_t>(row) * k_row_bytes + c_base;
    uint4 wv[k_ch];
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        wv[i] = l2::ld_stream<Evict>(wr + static_cast<std::size_t>(i) * 512, wpol);
    }
    pdl_fence_and_launch(zero_opaque);

    float acc = 0.0f;
    const __nv_bfloat16* xbase = epi.x_of(0);
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        float wf[k_epc];
        if constexpr (Fmt == weights::DenseFormat::fp8) {
            fp8x::unpack_e4m3x16(wv[i], wf);
        } else if constexpr (Fmt == weights::DenseFormat::int8) {
            unpack_i8_sm_x16(wv[i], wf);
        } else {
            unpack_bf16x8(wv[i], wf);
        }
        const int col = ((sk * k_ch + i) * 32 + lane) * k_epc;
        const __nv_bfloat16* xm = xbase + col;
        if constexpr (k_epc == 16) {
            float xf_lo[8], xf_hi[8];
            unpack_bf16x8(load_x_u4(xm), xf_lo);
            unpack_bf16x8(load_x_u4(xm + 8), xf_hi);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(wf[j], xf_lo[j], acc);
                acc = fmaf(wf[8 + j], xf_hi[j], acc);
            }
        } else {
            float xf[8];
            unpack_bf16x8(load_x_u4(xm), xf);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
        }
    }

    const float part = warp_reduce_sum(acc);
    if (lane == 0) sm[lr][sk] = part;
    __syncthreads();

    if (threadIdx.x < NTile) {
        const int r = threadIdx.x;
        const int out_row = static_cast<int>(blockIdx.x) * NTile + r;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < SplitK; ++k) s += sm[r][k];
        float y[1] = {s * native_row_scale<Fmt>(scales, static_cast<std::size_t>(out_row))};
        epi.store_row(out_row, y);
    }
}

template <weights::DenseFormat Fmt, int K, int M, int SplitK, int U, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK)
gemv_wo_mma9_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                    uint32_t zero_opaque, Epi epi) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_x_vecs = k_cpl / 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;
    __shared__ float cs[SplitK][8][10];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 9;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const uint8_t* wa = w + static_cast<std::size_t>(r0 + g) * k_row_bytes + c0_bytes;
    const uint8_t* wb = w + static_cast<std::size_t>(r0 + 8) * k_row_bytes + c0_bytes;
    const bool lx = (g < M);
    const bool has_b = (g == 0);
    const __nv_bfloat16* xp = epi.x_of(0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
    const uint64_t wpol = l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int jb = 0; jb < k_nj; jb += U) {
        uint4 a_vec[U], b_vec[U], x_vec[U][k_x_vecs];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
            a_vec[u] = l2::ld_stream<Evict>(wa + off, wpol);
            b_vec[u] = has_b ? l2::ld_stream<Evict>(wb + off, wpol) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (jb == 0) pdl_fence_and_launch(zero_opaque);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
#pragma unroll
            for (int h = 0; h < k_x_vecs; ++h) {
                x_vec[u][h] = lx ? load_x_u4(xp + xoff + 8 * h) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        uint32_t dep = 0;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            dep ^= a_vec[u].x ^ a_vec[u].w ^ b_vec[u].x;
#pragma unroll
            for (int h = 0; h < k_x_vecs; ++h) dep ^= x_vec[u][h].x;
        }
        dep &= zero_opaque;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            mma_step_dep<Fmt>(c, a_vec[u], b_vec[u], x_vec[u], dep);
        }
    }

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    if (has_b) {
        cs[warp][2 * t][8] = c[2];
        cs[warp][2 * t + 1][8] = c[3];
    }
    __syncthreads();

    if (threadIdx.x < 9) {
        const int r = threadIdx.x;
        const int row = r0 + r;
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(row));
        float y[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
            y[m] = s * scale;
        }
        epi.store_row(row, y);
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather>
__global__ void __launch_bounds__(256) gemv_tile_kernel(weights::Dense w, uint32_t zero_opaque,
                                                        Epi epi) {
    using Tile = WeightTile<Fmt>;
    const int lane = threadIdx.x & 31;
    const int row = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x)) >>
                    5;
    if (row >= w.rows) return;
    const int in = epi.input_of(row);
    if (in < 0) return;

    const int phys_row = Gather ? __ldg(w.row_map + row) : row;
    const float rscale = Tile::load_row_scale(w, phys_row);
    const __nv_bfloat16* x_base = epi.x_of(in);
    const int cols = w.cols;

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int col = lane * 8; col < cols; col += 256) {
        const int block_idx = col / Tile::k_block_k;
        const int sub_k = col % Tile::k_block_k;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, block_idx);
        if constexpr (M == 1) {
            const uint4 xv = load_x_u4(x_base + col);
            const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
            acc[0] += Tile::dot8(st, sub_k, xb);
        } else {
            float wf[8];
            Tile::decode8_f32(st, sub_k, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = load_x_u4(x_base + static_cast<std::size_t>(m) * cols + col);
                const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
                acc[m] += detail::dot_f32x8_bf16x2(wf, xb);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = warp_reduce_sum(acc[m]) * rscale;

    if constexpr (Epi::k_scatter) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, acc[m]);
        }
    } else {
        epi.store(row, acc, lane, 0xFFFFFFFFu);
    }
}

bool prefer_int8_m1_tc(const gpu::Facts& facts, const gpu::Paths& paths, bool allow_tc_hint) {
    if (paths.dense_m1 == gpu::DenseM1Path::tensor_core) return true;
    if (!allow_tc_hint || facts.sms <= 0 || facts.sm_clock_khz <= 0 || facts.mem_bw_gbps == 0) {
        return false;
    }
    const double issue_per_s = 4.0 * static_cast<double>(facts.sms) * facts.sm_clock_khz * 1e3;
    const double bytes_per_s = static_cast<double>(facts.mem_bw_gbps) * 1e9;
    return issue_per_s < bytes_per_s;
}

bool is_wave_balanced(int rows, int n_tile, const gpu::Facts& facts) {
    if (rows <= 0 || facts.sms <= 0 || (rows % n_tile) != 0) return false;
    const int ctas_tile = rows / n_tile;
    const int ctas_16 = (rows + 15) / 16;
    return (ctas_tile % facts.sms) == 0 && (ctas_16 % facts.sms) != 0;
}

template <int M, class Epi, bool Gather>
void launch_tile_format(const weights::Dense& w, bool use_pdl, cudaStream_t stream, Epi epi) {
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    auto run = [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        launch_dense(gemv_tile_kernel<k_fmt, M, Epi, Gather>, grid, 256, 0, 1, false, use_pdl,
                     stream, w, 0u, epi);
    };
    switch (w.format) {
        case weights::DenseFormat::int4:   run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::int4>{}); break;
        case weights::DenseFormat::q4_0:   run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q4_0>{}); break;
        case weights::DenseFormat::q5_0:   run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q5_0>{}); break;
        case weights::DenseFormat::q8_0:   run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q8_0>{}); break;
        case weights::DenseFormat::q4_k:   run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q4_k>{}); break;
        case weights::DenseFormat::q5_k:   run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q5_k>{}); break;
        case weights::DenseFormat::q6_k:   run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q6_k>{}); break;
        case weights::DenseFormat::iq4_nl: run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::iq4_nl>{}); break;
        case weights::DenseFormat::iq4_xs: run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::iq4_xs>{}); break;
        case weights::DenseFormat::mxfp4:  run(std::integral_constant<weights::DenseFormat, weights::DenseFormat::mxfp4>{}); break;
        default: SEPPIA_CHECK(false, "dense: unexpected format in tile dispatch");
    }
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool Gather,
          bool AllowInt8TcHint, class Make>
void dispatch_gemv_impl(const weights::Dense& w, int m, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream, Make make) {
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    const int32_t* rm = w.row_map;
    const int rows = w.rows;

    auto go = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        auto epi = make(std::integral_constant<int, MM>{});
        using E = decltype(epi);

        if (w.format != weights::DenseFormat::bf16 && w.format != weights::DenseFormat::fp8 &&
            w.format != weights::DenseFormat::int8) {
            launch_tile_format<MM, E, Gather>(w, use_pdl, stream, epi);
            return;
        }

        auto launch_with_evict = [&](auto evict_tag) {
            constexpr l2::Evict k_evict = decltype(evict_tag)::value;
            constexpr bool k_is_wo = !Gather && !E::k_scatter && (K == 3072);
            if constexpr (k_is_wo) {
                if constexpr (MM == 1) {
                    if (is_wave_balanced(rows, 6, facts)) {
                        const dim3 grid(static_cast<unsigned>(rows / 6));
                        if (w.format == weights::DenseFormat::fp8) {
                            launch_dense(gemv_wo_m1_splitk_kernel<weights::DenseFormat::fp8, K, 6, 2, E, k_evict>,
                                         grid, 6 * 2 * 32, 0, 1, false, use_pdl, stream, wp, sc, 0u, epi);
                        } else if (w.format == weights::DenseFormat::int8) {
                            launch_dense(gemv_wo_m1_splitk_kernel<weights::DenseFormat::int8, K, 6, 2, E, k_evict>,
                                         grid, 6 * 2 * 32, 0, 1, false, use_pdl, stream, wp, sc, 0u, epi);
                        } else {
                            launch_dense(gemv_wo_m1_splitk_kernel<weights::DenseFormat::bf16, K, 6, 2, E, k_evict>,
                                         grid, 6 * 2 * 32, 0, 1, false, use_pdl, stream, wp, sc, 0u, epi);
                        }
                        return;
                    }
                } else {
                    if (is_wave_balanced(rows, 9, facts)) {
                        const dim3 grid(static_cast<unsigned>(rows / 9));
                        if (w.format == weights::DenseFormat::fp8) {
                            launch_dense(gemv_wo_mma9_kernel<weights::DenseFormat::fp8, K, MM, 8, 3, E, k_evict>,
                                         grid, 8 * 32, 0, 1, false, use_pdl, stream, wp, sc, 0u, epi);
                        } else if (w.format == weights::DenseFormat::int8) {
                            launch_dense(gemv_wo_mma9_kernel<weights::DenseFormat::int8, K, MM, 8, 3, E, k_evict>,
                                         grid, 8 * 32, 0, 1, false, use_pdl, stream, wp, sc, 0u, epi);
                        } else {
                            launch_dense(gemv_wo_mma9_kernel<weights::DenseFormat::bf16, K, MM, 8, 3, E, k_evict>,
                                         grid, 8 * 32, 0, 1, false, use_pdl, stream, wp, sc, 0u, epi);
                        }
                        return;
                    }
                }
            }

            constexpr bool k_vec_proj = (E::k_inputs > 1) && (K == 2304) && (Block == 256) && (MM == 2);
            if constexpr (k_vec_proj) {
                if (w.format == weights::DenseFormat::int8 &&
                    !prefer_int8_m1_tc(facts, paths, AllowInt8TcHint)) {
                    constexpr int k_b = Block > 0 ? Block : 256;
                    launch_dense(gemv_vec_kernel<weights::DenseFormat::int8, K, MM, 16, k_b, E, Gather, k_evict>,
                                 dim3(static_cast<unsigned>((rows * 16 + k_b - 1) / k_b)), k_b, 0, 1,
                                 false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    return;
                }
            }

            if constexpr (MM == 1 && Block > 0) {
                const bool force_tc = (paths.dense_m1 == gpu::DenseM1Path::tensor_core);
                constexpr int B = Block > 0 ? Block : 32;
                if (w.format == weights::DenseFormat::fp8) {
                    if (force_tc) {
                        launch_dense(gemv_mma_kernel<weights::DenseFormat::fp8, K, MM, SplitK, Uq, E, Gather, k_evict>,
                                     dim3(static_cast<unsigned>((rows + 15) / 16)), 32 * SplitK, 0, 1,
                                     false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    } else {
                        launch_dense(gemv_vec_kernel<weights::DenseFormat::fp8, K, MM, 16, B, E, Gather, k_evict>,
                                     dim3(static_cast<unsigned>((rows * 16 + B - 1) / B)), B, 0, 1,
                                     false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    }
                } else if (w.format == weights::DenseFormat::int8) {
                    if (prefer_int8_m1_tc(facts, paths, AllowInt8TcHint)) {
                        launch_dense(gemv_mma_kernel<weights::DenseFormat::int8, K, MM, SplitK, Uq, E, Gather, k_evict>,
                                     dim3(static_cast<unsigned>((rows + 15) / 16)), 32 * SplitK, 0, 1,
                                     false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    } else {
                        launch_dense(gemv_vec_kernel<weights::DenseFormat::int8, K, MM, 16, B, E, Gather, k_evict>,
                                     dim3(static_cast<unsigned>((rows * 16 + B - 1) / B)), B, 0, 1,
                                     false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    }
                } else {
                    if (force_tc) {
                        launch_dense(gemv_mma_kernel<weights::DenseFormat::bf16, K, MM, SplitK, k_mma_u_bf16, E, Gather, k_evict>,
                                     dim3(static_cast<unsigned>((rows + 15) / 16)), 32 * SplitK, 0, 1,
                                     false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    } else {
                        launch_dense(gemv_vec_kernel<weights::DenseFormat::bf16, K, MM, 32, B, E, Gather, k_evict>,
                                     dim3(static_cast<unsigned>((rows * 32 + B - 1) / B)), B, 0, 1,
                                     false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    }
                }
            } else {
                const dim3 blocks(static_cast<unsigned>((rows + 15) / 16));
                if (w.format == weights::DenseFormat::fp8) {
                    launch_dense(gemv_mma_kernel<weights::DenseFormat::fp8, K, MM, SplitK, Uq, E, Gather, k_evict>,
                                 blocks, 32 * SplitK, 0, 1, false, use_pdl, stream, wp, sc, rows,
                                 0u, epi, rm);
                } else if (w.format == weights::DenseFormat::int8) {
                    launch_dense(gemv_mma_kernel<weights::DenseFormat::int8, K, MM, SplitK, Uq, E, Gather, k_evict>,
                                 blocks, 32 * SplitK, 0, 1, false, use_pdl, stream, wp, sc, rows,
                                 0u, epi, rm);
                } else {
                    launch_dense(gemv_mma_kernel<weights::DenseFormat::bf16, K, MM, SplitK, k_mma_u_bf16, E, Gather, k_evict>,
                                 blocks, 32 * SplitK, 0, 1, false, use_pdl, stream, wp, sc, rows,
                                 0u, epi, rm);
                }
            }
        };

        if (use_l2) launch_with_evict(std::integral_constant<l2::Evict, l2::Evict::first>{});
        else launch_with_evict(std::integral_constant<l2::Evict, l2::Evict::none>{});
    };

    switch (m) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        case 6: go(std::integral_constant<int, 6>{}); break;
        case 7: go(std::integral_constant<int, 7>{}); break;
        case 8: go(std::integral_constant<int, 8>{}); break;
        default: SEPPIA_CHECK(false, "dense: m must be in 1..8");
    }
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool AllowInt8TcHint,
          class Make>
void dispatch_gemv(const weights::Dense& w, int m, const gpu::Facts& facts,
                   const gpu::Paths& paths, Stream stream, Make make) {
    if (w.row_map != nullptr) {
        dispatch_gemv_impl<K, Block, SplitK, Uq, Epi, true, AllowInt8TcHint>(w, m, facts, paths,
                                                                            stream, make);
    } else {
        dispatch_gemv_impl<K, Block, SplitK, Uq, Epi, false, AllowInt8TcHint>(w, m, facts, paths,
                                                                             stream, make);
    }
}

}  // namespace

void proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments, int nseg,
          float* out, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(xin_bf16 && segments && out && nseg > 0, "dense::proj: invalid argument");
    validate_dense(w, k_h, true);
    auto make = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        return ProjEpi<MM>{static_cast<const __nv_bfloat16*>(xin_bf16), segments, nseg, w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_proj_splitk, k_mma_u_q, ProjEpi, true>(w, m, facts, paths, stream,
                                                                     make);
}

void proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
               float* conv_state, float* out, float* conv_hist, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && conv_w && conv_state && out, "dense::proj_conv: null argument");
    SEPPIA_CHECK(w.rows == k_h, "dense::proj_conv: w.rows must be 2304");
    validate_dense(w, 3072, false);
    dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvEpi, false, false>(
        w, m, facts, paths, stream, [&](auto mc) {
            constexpr int MM = decltype(mc)::value;
            return ConvEpi<MM>{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state, out,
                               conv_hist};
        });
}

void head(const void* x_bf16, int m, const weights::Dense& w, float* out, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && out, "dense::head: null argument");
    validate_dense(w, k_h, true);
    auto make = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        return HeadEpi<MM>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_head_splitk, k_mma_u_q, HeadEpi, false>(w, m, facts, paths, stream,
                                                                      make);
}

void gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out,
          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && out, "dense::gemv: null argument");
    validate_dense(w, k, true);
    auto make = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        return GemvEpi<MM>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out};
    };
    if (k == 2304) {
        dispatch_gemv<2304, 256, k_proj_splitk, k_mma_u_q, GemvEpi, false>(w, m, facts, paths,
                                                                           stream, make);
    } else if (k == 3072) {
        dispatch_gemv<3072, 32, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 9216) {
        dispatch_gemv<9216, 0, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else {
        SEPPIA_CHECK(w.format != weights::DenseFormat::bf16 &&
                         w.format != weights::DenseFormat::fp8 &&
                         w.format != weights::DenseFormat::int8,
                     "dense::gemv: native formats require k in {2304, 3072, 9216}");
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        auto run_generic = [&](auto mc) {
            constexpr int MM = decltype(mc)::value;
            auto epi = make(mc);
            if (w.row_map != nullptr) launch_tile_format<MM, decltype(epi), true>(w, use_pdl, stream, epi);
            else launch_tile_format<MM, decltype(epi), false>(w, use_pdl, stream, epi);
        };
        switch (m) {
            case 1: run_generic(std::integral_constant<int, 1>{}); break;
            case 2: run_generic(std::integral_constant<int, 2>{}); break;
            case 3: run_generic(std::integral_constant<int, 3>{}); break;
            case 4: run_generic(std::integral_constant<int, 4>{}); break;
            case 5: run_generic(std::integral_constant<int, 5>{}); break;
            case 6: run_generic(std::integral_constant<int, 6>{}); break;
            case 7: run_generic(std::integral_constant<int, 7>{}); break;
            case 8: run_generic(std::integral_constant<int, 8>{}); break;
            default: SEPPIA_CHECK(false, "dense::gemv: m must be in 1..8");
        }
    }
}

}  // namespace seppia::kernels::dense
