#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <int k_fmt, bool k_split, bool k_loop, l2::Evict E>
__global__ void __launch_bounds__(k_up_warps * 32)
moe_up_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                   const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                   const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    constexpr int k_k = k_h;
    constexpr int k_r = 2 * k_i;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint64_t pol = l2::policy<E>();

    auto run = [&](int e, uint64_t mask) {
        const std::size_t row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                                         : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
        const std::size_t row1 = k_split ? (row0 + k_i) : (row0 + 8);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, k_k, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                                   ws + row1 * k_sb, 4 * warp + t, k_fmt == 0 ? wfactor[e] : 1.0f,
                                   pol);
        load_fast_x(f, on ? x + static_cast<std::size_t>(g) * k_k : nullptr, 4 * warp + t);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);

#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < 32) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ww = 0; ww < k_up_warps; ++ww) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            }
            tile_out[g][2 * t] = s[0];
            tile_out[g][2 * t + 1] = s[1];
            tile_out[g + 8][2 * t] = s[2];
            tile_out[g + 8][2 * t + 1] = s[3];
        }
        __syncthreads();
        if (threadIdx.x < (k_tile / 2) * k_max_m) {
            const int p = threadIdx.x & 7;
            const int n = threadIdx.x >> 3;
            uint32_t kmask = n < m ? static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu) : 0u;
            if (kmask != 0u) {
                const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
                const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
                const uint16_t ab = f32_to_bf16_bits(softcapped_swiglu(gate, up));
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1;
                    out[(static_cast<std::size_t>(n) * k_topk + k) * k_i + tile * 8 + p] = ab;
                }
            }
        }
    };

    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
        run(e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) run(e, mask);
        }
    }
}

template <weights::ExpertFormat k_fmt, bool k_split, bool k_loop>
__global__ void __launch_bounds__(k_up_warps * 32)
moe_up_generic_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const void* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    constexpr int k_k = k_h;
    constexpr int k_r = 2 * k_i;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float red[k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int chunk = 4 * warp + t;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;

    auto run = [&](int e, uint64_t mask) {
        const std::size_t row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                                         : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
        const std::size_t row1 = k_split ? (row0 + k_i) : (row0 + 8);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);

        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, chunk, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, chunk, a1);

        uint32_t xv[16];
        if (on) {
            const auto* xp = reinterpret_cast<const uint8_t*>(x + static_cast<std::size_t>(g) * k_k + 32 * chunk);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 q = pdl_load_dep_u4(xp + 16 * v);
                xv[4 * v + 0] = q.x;
                xv[4 * v + 1] = q.y;
                xv[4 * v + 2] = q.z;
                xv[4 * v + 3] = q.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0;
        }

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }

#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < 32) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ww = 0; ww < k_up_warps; ++ww) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            }
            tile_out[g][2 * t] = s[0];
            tile_out[g][2 * t + 1] = s[1];
            tile_out[g + 8][2 * t] = s[2];
            tile_out[g + 8][2 * t + 1] = s[3];
        }
        __syncthreads();
        if (threadIdx.x < (k_tile / 2) * k_max_m) {
            const int p = threadIdx.x & 7;
            const int n = threadIdx.x >> 3;
            uint32_t kmask = n < m ? static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu) : 0u;
            if (kmask != 0u) {
                const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
                const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
                const uint16_t ab = f32_to_bf16_bits(softcapped_swiglu(gate, up));
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1;
                    out[(static_cast<std::size_t>(n) * k_topk + k) * k_i + tile * 8 + p] = ab;
                }
            }
        }
    };

    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
        run(e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) run(e, mask);
        }
    }
}

template <int k_fmt, bool k_split, bool k_loop>
void launch_up_fast(const uint16_t* x, int m, const int32_t* idx, const weights::Expert& expert,
                    uint16_t* out, dim3 grid, bool evict_first, bool enable_pdl, Stream stream) {
    auto* w = static_cast<const uint8_t*>(expert.w13);
    auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = k_fmt == 0 ? expert.w13_factor : nullptr;
    if (evict_first) {
        CUDA_CHECK(pdl_launch(moe_up_fast_kernel<k_fmt, k_split, k_loop, l2::Evict::first>, grid,
                              dim3(k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                              out));
    } else {
        CUDA_CHECK(pdl_launch(moe_up_fast_kernel<k_fmt, k_split, k_loop, l2::Evict::none>, grid,
                              dim3(k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                              out));
    }
}

template <weights::ExpertFormat k_fmt>
void launch_up_generic(const uint16_t* x, int m, const int32_t* idx, const weights::Expert& expert,
                       uint16_t* out, dim3 grid, bool split, bool loop, bool enable_pdl,
                       Stream stream) {
    auto* w = static_cast<const uint8_t*>(expert.w13);
    auto fn = split ? (loop ? moe_up_generic_kernel<k_fmt, true, true>
                            : moe_up_generic_kernel<k_fmt, true, false>)
                    : (loop ? moe_up_generic_kernel<k_fmt, false, true>
                            : moe_up_generic_kernel<k_fmt, false, false>);
    CUDA_CHECK(pdl_launch(fn, grid, dim3(k_up_warps * 32), 0, stream, enable_pdl, x, idx, w,
                          expert.w13_scale, expert.w13_factor, m, out));
}

__constant__ float k_e2m1_const[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__global__ void dequant_nvfp4_kernel(const uint8_t* __restrict__ codes,
                                     const __nv_fp8_e4m3* __restrict__ scales,
                                     const float* __restrict__ factor,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t e = experts[slot];
    const int64_t src = e * blocks_per_expert + within;
    const float scale = static_cast<float>(scales[src]);
    const float f = factor[e];
    const uint2 c = *reinterpret_cast<const uint2*>(codes + src * 8);
    const uint32_t w[2] = {c.x, c.y};
    alignas(16) uint16_t v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t byte = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
        v[2 * i] = f32_to_bf16_bits((k_e2m1_const[byte & 0xFu] * scale) * f);
        v[2 * i + 1] = f32_to_bf16_bits((k_e2m1_const[byte >> 4] * scale) * f);
    }
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 16);
    dst[0] = reinterpret_cast<const uint4*>(v)[0];
    dst[1] = reinterpret_cast<const uint4*>(v)[1];
}

__global__ void dequant_mxfp8_kernel(const __nv_fp8_e4m3* __restrict__ codes,
                                     const uint8_t* __restrict__ scales,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t src = static_cast<int64_t>(experts[slot]) * blocks_per_expert + within;
    const float s = exp2f(static_cast<float>(scales[src]) - 127.0f);
    const auto* c = reinterpret_cast<const uint4*>(codes + src * 32);
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 32);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint4 raw = c[q];
        const auto* f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        alignas(16) uint16_t v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = f32_to_bf16_bits(static_cast<float>(f[i]) * s);
        dst[2 * q] = reinterpret_cast<const uint4*>(v)[0];
        dst[2 * q + 1] = reinterpret_cast<const uint4*>(v)[1];
    }
}

template <weights::ExpertFormat k_fmt>
__global__ void dequant_chunk32_kernel(const uint8_t* __restrict__ codes,
                                       const void* __restrict__ scales,
                                       const float* __restrict__ factor,
                                       const int32_t* __restrict__ experts, int rows, int cols,
                                       uint16_t* __restrict__ out, int64_t total_chunks) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;
    const int chunks_per_row = cols / 32;
    const int64_t chunks_per_expert = static_cast<int64_t>(rows) * chunks_per_row;
    const int64_t slot = idx / chunks_per_expert;
    const int64_t rem = idx % chunks_per_expert;
    const int row = static_cast<int>(rem / chunks_per_row);
    const int chunk = static_cast<int>(rem % chunks_per_row);
    const int e = experts[slot];
    const std::size_t global_row = static_cast<std::size_t>(e) * rows + row;
    const std::size_t rb = expert_row_bytes(k_fmt, cols);

    uint32_t packed[16];
    decode_row_chunk32<k_fmt>(codes + global_row * rb, scales, factor, e, global_row, cols, chunk,
                              packed);
    auto* dst = reinterpret_cast<uint4*>(out + idx * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = make_uint4(packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]);
    }
}

}  // namespace

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
        uint16_t* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::up: m must be in 1..8");
    SEPPIA_CHECK(x_bf16 != nullptr && idx != nullptr && expert.w13 != nullptr && out_bf16 != nullptr,
                 "moe::up: null argument");
    const weights::ExpertFormat fmt = expert.w13_format;
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w13_scale != nullptr && expert.w13_factor != nullptr,
                     "moe::up: nvfp4 requires w13_scale and w13_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::up: mxfp8 requires w13_scale");
    }
    SEPPIA_CHECK(k_h % expert_block_qk(fmt) == 0, "moe::up: hidden dim not divisible by block size");

    const bool split = expert.gate_up == weights::GateUpLayout::split;
    const bool enable_pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl;
    const bool evict_first = paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first;
    const int gy = facts.has_clusters ? m * k_topk : std::max(k_topk, m * k_topk / k_up_slot_div);
    const dim3 grid(2 * k_i / k_tile, gy);
    const bool loop = gy < m * k_topk;

    if (fmt == weights::ExpertFormat::nvfp4) {
        if (split) {
            if (loop) launch_up_fast<0, true, true>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
            else launch_up_fast<0, true, false>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
        } else {
            if (loop) launch_up_fast<0, false, true>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
            else launch_up_fast<0, false, false>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
        }
        return;
    }
    if (fmt == weights::ExpertFormat::mxfp8) {
        if (split) {
            if (loop) launch_up_fast<1, true, true>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
            else launch_up_fast<1, true, false>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
        } else {
            if (loop) launch_up_fast<1, false, true>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
            else launch_up_fast<1, false, false>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
        }
        return;
    }

    switch (fmt) {
        case weights::ExpertFormat::bf16:   launch_up_generic<weights::ExpertFormat::bf16>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::fp8:    launch_up_generic<weights::ExpertFormat::fp8>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::int8:   launch_up_generic<weights::ExpertFormat::int8>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::q4_0:   launch_up_generic<weights::ExpertFormat::q4_0>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::q5_0:   launch_up_generic<weights::ExpertFormat::q5_0>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::q8_0:   launch_up_generic<weights::ExpertFormat::q8_0>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::q4_k:   launch_up_generic<weights::ExpertFormat::q4_k>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::q5_k:   launch_up_generic<weights::ExpertFormat::q5_k>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::q6_k:   launch_up_generic<weights::ExpertFormat::q6_k>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::iq4_nl: launch_up_generic<weights::ExpertFormat::iq4_nl>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::iq4_xs: launch_up_generic<weights::ExpertFormat::iq4_xs>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::mxfp4:  launch_up_generic<weights::ExpertFormat::mxfp4>(x_bf16, m, idx, expert, out_bf16, grid, split, loop, enable_pdl, stream); break;
        case weights::ExpertFormat::nvfp4:
        case weights::ExpertFormat::mxfp8:  SEPPIA_UNREACHABLE();
    }
}

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols,
                     weights::ExpertFormat format, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(n >= 0 && rows > 0 && cols > 0, "moe::dequant_experts: invalid dimensions");
    if (n == 0) return;
    SEPPIA_CHECK(codes != nullptr && experts != nullptr && out_bf16 != nullptr,
                 "moe::dequant_experts: null pointer");
    SEPPIA_CHECK(cols % expert_block_qk(format) == 0,
                 "moe::dequant_experts: cols not divisible by block size");
    constexpr int k_threads = 256;

    if (format == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factor != nullptr,
                     "moe::dequant_experts: nvfp4 requires scales and factor");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 16);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        const int64_t grid = (total + k_threads - 1) / k_threads;
        dequant_nvfp4_kernel<<<static_cast<unsigned>(grid), k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor,
            experts, out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (format == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(scales != nullptr, "moe::dequant_experts: mxfp8 requires scales");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 32);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        const int64_t grid = (total + k_threads - 1) / k_threads;
        dequant_mxfp8_kernel<<<static_cast<unsigned>(grid), k_threads, 0, stream>>>(
            static_cast<const __nv_fp8_e4m3*>(codes), static_cast<const uint8_t*>(scales), experts,
            out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(cols % 32 == 0, "moe::dequant_experts: cols must be divisible by 32");
    const int64_t total_chunks = static_cast<int64_t>(n) * rows * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_chunks + k_threads - 1) / k_threads);
    auto* c = static_cast<const uint8_t*>(codes);
    switch (format) {
        case weights::ExpertFormat::bf16:   dequant_chunk32_kernel<weights::ExpertFormat::bf16><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::fp8:    dequant_chunk32_kernel<weights::ExpertFormat::fp8><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::int8:   dequant_chunk32_kernel<weights::ExpertFormat::int8><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::q4_0:   dequant_chunk32_kernel<weights::ExpertFormat::q4_0><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::q5_0:   dequant_chunk32_kernel<weights::ExpertFormat::q5_0><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::q8_0:   dequant_chunk32_kernel<weights::ExpertFormat::q8_0><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::q4_k:   dequant_chunk32_kernel<weights::ExpertFormat::q4_k><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::q5_k:   dequant_chunk32_kernel<weights::ExpertFormat::q5_k><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::q6_k:   dequant_chunk32_kernel<weights::ExpertFormat::q6_k><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::iq4_nl: dequant_chunk32_kernel<weights::ExpertFormat::iq4_nl><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::iq4_xs: dequant_chunk32_kernel<weights::ExpertFormat::iq4_xs><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::mxfp4:  dequant_chunk32_kernel<weights::ExpertFormat::mxfp4><<<grid, k_threads, 0, stream>>>(c, scales, factor, experts, rows, cols, out_bf16, total_chunks); break;
        case weights::ExpertFormat::nvfp4:
        case weights::ExpertFormat::mxfp8:  SEPPIA_UNREACHABLE();
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
