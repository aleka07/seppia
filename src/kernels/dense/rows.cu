#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_h = arch::k_hidden;
constexpr float k_eps = 1e-6f;
constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
constexpr int k_conv_rows = 16;
constexpr int k_row_t = k_h / 4;
constexpr int k_row_w = k_row_t / 32;
constexpr int k_gi_warps = 4;

__device__ __forceinline__ float dot4_r(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ void store_bf16x4_u16(uint16_t* p, float a, float b, float c, float d) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(a, b), pack_bf16x2(c, d));
}

__global__ void __launch_bounds__(256) rms_norm_kernel(const float* __restrict__ x,
                                                       const float* __restrict__ norm_w, int cols,
                                                       uint16_t* __restrict__ out_bf16,
                                                       float* __restrict__ out_f32) {
    __shared__ float warp_ss[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + static_cast<std::size_t>(row) * cols;

    float ss = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float v = xr[c];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? warp_ss[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) warp_ss[0] = rsqrtf(tot / static_cast<float>(cols) + k_eps);
    }
    __syncthreads();
    const float rinv = warp_ss[0];
    uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<std::size_t>(row) * cols) : nullptr;
    float* of = out_f32 ? (out_f32 + static_cast<std::size_t>(row) * cols) : nullptr;
    for (int c = tid; c < cols; c += 256) {
        const float w = norm_w ? norm_w[c] : 1.0f;
        const float y = xr[c] * rinv * w;
        if (ob) ob[c] = f32_to_bf16_bits(y);
        if (of) of[c] = y;
    }
}

__global__ void static_conv_kernel(const uint16_t* __restrict__ x, int ld, int tokens, int cols,
                                   const float* __restrict__ w, const float* __restrict__ state,
                                   float* __restrict__ out) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (c >= cols) return;
    const int t0 = static_cast<int>(blockIdx.y) * k_conv_rows;
    const int t1 = min(tokens, t0 + k_conv_rows);
    const float4 w4 = *reinterpret_cast<const float4*>(w + static_cast<std::size_t>(c) * 4);
    auto in = [&](int src) {
        return src >= 0 ? bf16_bits_to_f32(x[static_cast<std::size_t>(src) * ld + c])
                        : state[(3 + src) * cols + c];
    };
    float e0 = in(t0 - 3);
    float e1 = in(t0 - 2);
    float e2 = in(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const float e3 = bf16_bits_to_f32(x[static_cast<std::size_t>(t) * ld + c]);
        float acc = __fmul_rn(w4.x, e0);
        acc = __fadd_rn(acc, __fmul_rn(w4.y, e1));
        acc = __fadd_rn(acc, __fmul_rn(w4.z, e2));
        acc = __fadd_rn(acc, __fmul_rn(w4.w, e3));
        out[static_cast<std::size_t>(t) * cols + c] = __fmul_rn(__fadd_rn(acc, e3), k_inv_sqrt5);
        e0 = e1;
        e1 = e2;
        e2 = e3;
    }
}

__global__ void conv_state_kernel(float* __restrict__ state, const uint16_t* __restrict__ x, int ld,
                                  int tokens, int cols) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (c >= cols) return;
    for (int i = 0; i < 3; ++i) {
        const int src = tokens - 3 + i;
        state[i * cols + c] = src >= 0 ? bf16_bits_to_f32(x[static_cast<std::size_t>(src) * ld + c])
                                       : state[(3 + src) * cols + c];
    }
}

__global__ void __launch_bounds__(k_gi_warps * 32)
gate_inputs_kernel(const GateRows rows, int num_gates, int tokens, uint16_t* __restrict__ gin) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * k_gi_warps + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= num_gates * tokens) return;
    const int g = row / tokens;
    const int t = row - g * tokens;
    const float* hg = g == 0 ? rows.h[0] : (g == 1 ? rows.h[1] : rows.h[2]);
    const float* mg = g == 0 ? rows.msg[0] : (g == 1 ? rows.msg[1] : rows.msg[2]);
    const auto* hp = reinterpret_cast<const float4*>(hg + static_cast<std::size_t>(t) * k_h);
    const auto* mp = reinterpret_cast<const float4*>(mg + static_cast<std::size_t>(t) * k_h);
    float4 h[k_row_w], m[k_row_w];
#pragma unroll
    for (int w = 0; w < k_row_w; ++w) {
        h[w] = hp[w * 32 + lane];
        m[w] = mp[w * 32 + lane];
    }
    float sh = 0.0f;
    float sm = 0.0f;
#pragma unroll
    for (int w = 0; w < k_row_w; ++w) {
        sh += warp_reduce_sum(dot4_r(h[w], h[w]));
        sm += warp_reduce_sum(dot4_r(m[w], m[w]));
    }
    const float rh = rsqrtf(sh * (1.0f / k_h) + k_eps);
    const float rm = rsqrtf(sm * (1.0f / k_h) + k_eps);
    uint16_t* o = gin + static_cast<std::size_t>(row) * 2 * k_h;
#pragma unroll
    for (int w = 0; w < k_row_w; ++w) {
        const int c = (w * 32 + lane) * 4;
        store_bf16x4_u16(o + c, h[w].x * rh, h[w].y * rh, h[w].z * rh, h[w].w * rh);
        store_bf16x4_u16(o + k_h + c, m[w].x * rm, m[w].y * rm, m[w].z * rm, m[w].w * rm);
    }
}

__global__ void __launch_bounds__(k_row_t)
gate_apply_kernel(const float* __restrict__ h, const float* __restrict__ msg,
                  const float* __restrict__ f, const float* __restrict__ gn,
                  const float* __restrict__ norm_w, uint16_t* __restrict__ out) {
    __shared__ float red[k_row_w];
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_h + threadIdx.x * 4;
    const float4 h4 = *reinterpret_cast<const float4*>(h + off);
    const float4 m4 = *reinterpret_cast<const float4*>(msg + off);
    const float4 f4 = *reinterpret_cast<const float4*>(f + off);
    const float4 g4 = *reinterpret_cast<const float4*>(gn + off);
    const float hv[4] = {h4.x, h4.y, h4.z, h4.w};
    const float mv[4] = {m4.x, m4.y, m4.z, m4.w};
    const float fv[4] = {f4.x, f4.y, f4.z, f4.w};
    const float gv[4] = {g4.x, g4.y, g4.z, g4.w};
    float y[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[i])), hv[i]),
                         __fmul_rn(tanhf(gv[i]), mv[i]));
        ss += y[i] * y[i];
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < k_row_w; ++w) tot += red[w];
    const float r = rsqrtf(tot * (1.0f / k_h) + k_eps);
    const float4 w4 = *reinterpret_cast<const float4*>(norm_w + threadIdx.x * 4);
    store_bf16x4_u16(out + off, y[0] * r * w4.x, y[1] * r * w4.y, y[2] * r * w4.z, y[3] * r * w4.w);
}

__global__ void __launch_bounds__(256) split_qkv_kernel(const uint16_t* __restrict__ proj,
                                                        int proj_ld, int tokens,
                                                        uint16_t* __restrict__ q_out,
                                                        uint16_t* __restrict__ k_out,
                                                        uint16_t* __restrict__ v_out) {
    constexpr int k_q_dim = arch::k_q_heads * arch::k_head_dim;
    constexpr int k_kv_dim = arch::k_kv_heads * arch::k_head_dim;
    constexpr int k_off_k = 6552;
    constexpr int k_off_v = 7576;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const uint16_t* row = proj + static_cast<std::size_t>(t) * proj_ld;
    for (int i = static_cast<int>(threadIdx.x); i < k_q_dim / 8; i += 256) {
        if (q_out) {
            reinterpret_cast<uint4*>(q_out + static_cast<std::size_t>(t) * k_q_dim)[i] =
                reinterpret_cast<const uint4*>(row)[i];
        }
    }
    for (int i = static_cast<int>(threadIdx.x); i < k_kv_dim / 8; i += 256) {
        if (k_out) {
            reinterpret_cast<uint4*>(k_out + static_cast<std::size_t>(t) * k_kv_dim)[i] =
                reinterpret_cast<const uint4*>(row + k_off_k)[i];
        }
        if (v_out) {
            reinterpret_cast<uint4*>(v_out + static_cast<std::size_t>(t) * k_kv_dim)[i] =
                reinterpret_cast<const uint4*>(row + k_off_v)[i];
        }
    }
}

__global__ void __launch_bounds__(256) add_bias_copy_kernel(const float* __restrict__ src,
                                                            const float* __restrict__ bias,
                                                            int rows, int cols, int src_ld,
                                                            int dst_ld, float* __restrict__ dst) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    const float v = src[static_cast<std::size_t>(r) * src_ld + c];
    dst[static_cast<std::size_t>(r) * dst_ld + c] = bias ? (v + __ldg(bias + c)) : v;
}

__global__ void widen_kernel(const int32_t* __restrict__ in, int tokens, int64_t* __restrict__ out,
                             int32_t negative_as) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i < tokens) out[i] = in[i] < 0 ? negative_as : in[i];
}

__global__ void __launch_bounds__(k_row_t) put_rows_kernel(const uint16_t* __restrict__ src,
                                                           float* __restrict__ dst) {
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_h + threadIdx.x * 4;
    const uint16_t* s = src + off;
    *reinterpret_cast<float4*>(dst + off) =
        make_float4(bf16_bits_to_f32(s[0]), bf16_bits_to_f32(s[1]),
                    bf16_bits_to_f32(s[2]), bf16_bits_to_f32(s[3]));
}

__global__ void __launch_bounds__(k_row_t) tap_kernel(const float* __restrict__ x,
                                                      uint16_t* __restrict__ out, int64_t stride) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const float4 v = *reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * k_h + c);
    store_bf16x4_u16(out + static_cast<std::size_t>(t) * stride + c, v.x, v.y, v.z, v.w);
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256) head_logits_kernel(const uint16_t* __restrict__ x,
                                                          weights::Dense w,
                                                          float* __restrict__ out) {
    using Tile = WeightTile<Fmt>;
    __shared__ uint32_t xs[k_h / 2];
    for (int i = static_cast<int>(threadIdx.x); i < k_h / 2; i += 256) {
        xs[i] = reinterpret_cast<const uint32_t*>(x)[i];
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= w.rows) return;
    const int phys_row = w.row_map ? __ldg(w.row_map + row) : row;
    const float rscale = Tile::load_row_scale(w, phys_row);

    float acc = 0.0f;
    for (int col = lane * 8; col < k_h; col += 256) {
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, col / Tile::k_block_k);
        const uint32_t xb[4] = {xs[col / 2 + 0], xs[col / 2 + 1], xs[col / 2 + 2], xs[col / 2 + 3]};
        if constexpr (Fmt == weights::DenseFormat::fp8 || Fmt == weights::DenseFormat::int8) {
            float wf[8];
            Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(round_bf16(wf[2 * j + 0] * rscale), bf16_lo_to_f32(xb[j]), acc);
                acc = fmaf(round_bf16(wf[2 * j + 1] * rscale), bf16_hi_to_f32(xb[j]), acc);
            }
        } else {
            acc += Tile::dot8(st, col % Tile::k_block_k, xb);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = tanhf(round_bf16(acc) * (1.0f / 30.0f)) * 30.0f;
}

}  // namespace

void rms_norm(const float* x, const float* norm_w, int rows, int cols, void* out_bf16,
              float* out_f32, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && x && (out_bf16 || out_f32),
                 "dense::rms_norm: invalid argument");
    if (rows == 0) return;
    rms_norm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        x, norm_w, cols, static_cast<uint16_t*>(out_bf16), out_f32);
    CUDA_CHECK(cudaGetLastError());
}

void static_conv(const void* x_bf16, int ld, int tokens, int cols, const float* w,
                 const float* state, float* out, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && cols > 0 && ld >= cols && x_bf16 && w && state && out,
                 "dense::static_conv: invalid argument");
    if (tokens == 0) return;
    const dim3 grid(static_cast<unsigned>((cols + 127) / 128),
                    static_cast<unsigned>((tokens + k_conv_rows - 1) / k_conv_rows));
    static_conv_kernel<<<grid, 128, 0, stream>>>(static_cast<const uint16_t*>(x_bf16), ld, tokens,
                                                 cols, w, state, out);
    CUDA_CHECK(cudaGetLastError());
}

void conv_state_update(float* state, const void* x_bf16, int ld, int tokens, int cols,
                       Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && cols > 0 && ld >= cols && state && x_bf16,
                 "dense::conv_state_update: invalid argument");
    if (tokens == 0) return;
    conv_state_kernel<<<static_cast<unsigned>((cols + 127) / 128), 128, 0, stream>>>(
        state, static_cast<const uint16_t*>(x_bf16), ld, tokens, cols);
    CUDA_CHECK(cudaGetLastError());
}

void gate_inputs(const GateRows& rows, int num_gates, int tokens, void* gin_bf16, Stream stream) {
    SEPPIA_CHECK(num_gates >= 1 && num_gates <= k_max_gates && tokens >= 0 && gin_bf16,
                 "dense::gate_inputs: invalid argument");
    if (tokens == 0) return;
    gate_inputs_kernel<<<static_cast<unsigned>((num_gates * tokens + k_gi_warps - 1) / k_gi_warps),
                         k_gi_warps * 32, 0, stream>>>(rows, num_gates, tokens,
                                                       static_cast<uint16_t*>(gin_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void gate_apply(const float* h, const float* msg, const float* f, const float* g,
                const float* norm_w, int tokens, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && h && msg && f && g && norm_w && out_bf16,
                 "dense::gate_apply: invalid argument");
    if (tokens == 0) return;
    gate_apply_kernel<<<static_cast<unsigned>(tokens), k_row_t, 0, stream>>>(
        h, msg, f, g, norm_w, static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void block_residual_prefill(const Mix& args, Stream stream) {
    gpu::Paths paths{};
    paths.pdl = gpu::PdlMode::off;
    mix(args, paths, stream);
}

void split_qkv(const void* proj_bf16, int proj_ld, int tokens, void* q_bf16, void* k_bf16,
               void* v_bf16, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && proj_ld >= 8600 && proj_bf16,
                 "dense::split_qkv: invalid argument");
    if (tokens == 0) return;
    split_qkv_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<const uint16_t*>(proj_bf16), proj_ld, tokens,
        static_cast<uint16_t*>(q_bf16), static_cast<uint16_t*>(k_bf16),
        static_cast<uint16_t*>(v_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void add_bias_copy(const float* src, const float* bias, int rows, int cols, int src_ld, int dst_ld,
                   float* dst, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && src_ld >= cols && dst_ld >= cols && src && dst,
                 "dense::add_bias_copy: invalid argument");
    if (rows == 0) return;
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    add_bias_copy_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        src, bias, rows, cols, src_ld, dst_ld, dst);
    CUDA_CHECK(cudaGetLastError());
}

void widen_ids(const int32_t* in, int tokens, int64_t* out, int32_t negative_as, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && in && out, "dense::widen_ids: invalid argument");
    if (tokens == 0) return;
    widen_kernel<<<static_cast<unsigned>((tokens + 255) / 256), 256, 0, stream>>>(
        in, tokens, out, negative_as);
    CUDA_CHECK(cudaGetLastError());
}

void put_rows(const void* src_bf16, int count, float* dst, Stream stream) {
    SEPPIA_CHECK(count >= 0 && (count == 0 || (src_bf16 && dst)),
                 "dense::put_rows: invalid argument");
    if (count == 0) return;
    put_rows_kernel<<<static_cast<unsigned>(count), k_row_t, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), dst);
    CUDA_CHECK(cudaGetLastError());
}

void store_tap(const float* x, int tokens, void* out_bf16, int64_t out_stride, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && x && out_bf16 && out_stride >= k_h,
                 "dense::store_tap: invalid argument");
    if (tokens == 0) return;
    tap_kernel<<<static_cast<unsigned>(tokens), k_row_t, 0, stream>>>(
        x, static_cast<uint16_t*>(out_bf16), out_stride);
    CUDA_CHECK(cudaGetLastError());
}

void head_logits(const void* x_bf16, const weights::Dense& w, float* out, Stream stream) {
    SEPPIA_CHECK(x_bf16 && w.data && w.rows > 0 && w.cols == k_h && out,
                 "dense::head_logits: invalid argument");
    const auto* xs = static_cast<const uint16_t*>(x_bf16);
    const unsigned grid = static_cast<unsigned>((w.rows + 7) / 8);
    switch (w.format) {
        case weights::DenseFormat::bf16:
            head_logits_kernel<weights::DenseFormat::bf16><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::fp8:
            SEPPIA_CHECK(w.scales != nullptr, "dense::head_logits fp8: scales required");
            head_logits_kernel<weights::DenseFormat::fp8><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::int8:
            SEPPIA_CHECK(w.scales != nullptr, "dense::head_logits int8: scales required");
            head_logits_kernel<weights::DenseFormat::int8><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::int4:
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr,
                         "dense::head_logits int4: requires group_elems == 128");
            head_logits_kernel<weights::DenseFormat::int4><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::q4_0:
            head_logits_kernel<weights::DenseFormat::q4_0><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::q5_0:
            head_logits_kernel<weights::DenseFormat::q5_0><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::q8_0:
            head_logits_kernel<weights::DenseFormat::q8_0><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::q4_k:
            head_logits_kernel<weights::DenseFormat::q4_k><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::q5_k:
            head_logits_kernel<weights::DenseFormat::q5_k><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::q6_k:
            head_logits_kernel<weights::DenseFormat::q6_k><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::iq4_nl:
            head_logits_kernel<weights::DenseFormat::iq4_nl><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::iq4_xs:
            head_logits_kernel<weights::DenseFormat::iq4_xs><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        case weights::DenseFormat::mxfp4:
            head_logits_kernel<weights::DenseFormat::mxfp4><<<grid, 256, 0, stream>>>(xs, w, out);
            break;
        default:
            SEPPIA_CHECK(false, "dense::head_logits: unsupported format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
