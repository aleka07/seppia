#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/blas/blas.h"
#include "kernels/common/convert.cuh"
#include "kernels/vision/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::vision {
namespace {

constexpr int k_row_threads = 256;
constexpr int k_elem_threads = 256;

__device__ __forceinline__ float block_sum(float v, float* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < k_row_threads / 32; ++w) total += smem[w];
    __syncthreads();
    return total;
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    double total = 0.0;
#pragma unroll
    for (int w = 0; w < k_row_threads / 32; ++w) total += smem[w];
    __syncthreads();
    return total;
}

__device__ __forceinline__ void patch_position(int p, int cols, int& row, int& col) {
    const int tile = p >> 2;
    const int in = p & 3;
    row = (tile / cols) * 2 + (in >> 1);
    col = (tile % cols) * 2 + (in & 1);
}

__global__ void patchify_kernel(const uint8_t* __restrict__ rgb, int height, int width, int cols,
                                int patches, uint16_t* __restrict__ out, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int p = static_cast<int>(i / k_patch_dim);
    const int e = static_cast<int>(i % k_patch_dim);
    if (p >= patches) {
        out[i] = 0;
        return;
    }
    int row = 0;
    int col = 0;
    patch_position(p, cols, row, col);
    const int y = row * k_patch + e / (k_patch * 3);
    const int x = col * k_patch + (e / 3) % k_patch;
    const int c = e % 3;
    const float v = (y < height && x < width)
                        ? static_cast<float>(rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c])
                        : -1.0f;
    out[i] = f32_to_bf16_bits(__fdiv_rn(__fsub_rn(v, 127.5f), 127.5f));
}

__device__ __forceinline__ void axis_taps(int index, int size, int& t0, int& t1, float& w1) {
    const float src = __fsub_rn(
        __fdiv_rn(__fmul_rn(__fadd_rn(static_cast<float>(index), 0.5f), static_cast<float>(k_pos_grid)),
                  static_cast<float>(size)),
        0.5f);
    const float low = floorf(src);
    w1 = __fsub_rn(src, low);
    const int l = static_cast<int>(low);
    t0 = min(max(l, 0), k_pos_grid - 1);
    t1 = min(max(l + 1, 0), k_pos_grid - 1);
}

__global__ void __launch_bounds__(k_row_threads)
embed_kernel(const float* __restrict__ patches, const float* __restrict__ pos_table,
             const float* __restrict__ cls, int rows, int cols, float* __restrict__ h) {
    const int token = blockIdx.x;
    const int c = threadIdx.x * 4;
    const int seq = 1 + 4 * rows * cols;
    auto* out = reinterpret_cast<float4*>(h + static_cast<std::size_t>(token) * k_hidden + c);
    if (token >= seq) {
        *out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    if (token == 0) {
        *out = *reinterpret_cast<const float4*>(cls + c);
        return;
    }
    const int p = token - 1;
    int row = 0;
    int col = 0;
    patch_position(p, cols, row, col);
    int r0 = 0;
    int r1 = 0;
    int c0 = 0;
    int c1 = 0;
    float wr = 0.0f;
    float wc = 0.0f;
    axis_taps(row, rows * 2, r0, r1, wr);
    axis_taps(col, cols * 2, c0, c1, wc);
    const float w00 = __fmul_rn(1.0f - wr, 1.0f - wc);
    const float w01 = __fmul_rn(1.0f - wr, wc);
    const float w10 = __fmul_rn(wr, 1.0f - wc);
    const float w11 = __fmul_rn(wr, wc);
    auto entry = [&](int r, int cc) {
        return *reinterpret_cast<const float4*>(
            pos_table + static_cast<std::size_t>(r * k_pos_grid + cc) * k_hidden + c);
    };
    const float4 a = entry(r0, c0);
    const float4 b = entry(r0, c1);
    const float4 d = entry(r1, c0);
    const float4 e = entry(r1, c1);
    const float4 x = *reinterpret_cast<const float4*>(patches + static_cast<std::size_t>(p) * k_hidden + c);
    auto blend = [&](float xa, float pa, float pb, float pd, float pe) {
        return xa + (((pa * w00 + pb * w01) + pd * w10) + pe * w11);
    };
    *out = make_float4(blend(x.x, a.x, b.x, d.x, e.x), blend(x.y, a.y, b.y, d.y, e.y),
                       blend(x.z, a.z, b.z, d.z, e.z), blend(x.w, a.w, b.w, d.w, e.w));
}

__global__ void __launch_bounds__(k_row_threads)
layernorm_kernel(const float* x, const float* __restrict__ w, const float* __restrict__ b,
                 void* out, bool out_fp32) {
    __shared__ double smem[k_row_threads / 32];
    const int c = threadIdx.x * 4;
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_hidden + c;
    const float4 v = *reinterpret_cast<const float4*>(x + off);
    const double mean =
        block_sum_f64((static_cast<double>(v.x) + static_cast<double>(v.y)) +
                          (static_cast<double>(v.z) + static_cast<double>(v.w)),
                      smem) *
        (1.0 / k_hidden);
    const double d0 = static_cast<double>(v.x) - mean;
    const double d1 = static_cast<double>(v.y) - mean;
    const double d2 = static_cast<double>(v.z) - mean;
    const double d3 = static_cast<double>(v.w) - mean;
    const double var =
        block_sum_f64((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3), smem) * (1.0 / k_hidden);
    const double r = 1.0 / sqrt(var + static_cast<double>(k_ln_eps));
    const float4 w4 = *reinterpret_cast<const float4*>(w + c);
    const float4 b4 = *reinterpret_cast<const float4*>(b + c);
    const float y0 = static_cast<float>(d0 * r * static_cast<double>(w4.x) + static_cast<double>(b4.x));
    const float y1 = static_cast<float>(d1 * r * static_cast<double>(w4.y) + static_cast<double>(b4.y));
    const float y2 = static_cast<float>(d2 * r * static_cast<double>(w4.z) + static_cast<double>(b4.z));
    const float y3 = static_cast<float>(d3 * r * static_cast<double>(w4.w) + static_cast<double>(b4.w));
    if (out_fp32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + off) = make_float4(y0, y1, y2, y3);
    } else {
        auto* o = static_cast<uint16_t*>(out) + off;
        o[0] = f32_to_bf16_bits(y0);
        o[1] = f32_to_bf16_bits(y1);
        o[2] = f32_to_bf16_bits(y2);
        o[3] = f32_to_bf16_bits(y3);
    }
}

__global__ void __launch_bounds__(k_row_threads)
qkv_post_kernel(const float* __restrict__ qkv, const float* __restrict__ bias,
                const float* __restrict__ inv_freq, int cols, int seq_valid, int seq_padded,
                uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ vt) {
    const int token = blockIdx.x;
    const bool valid = token < seq_valid;
    float pos_row = 0.0f;
    float pos_col = 0.0f;
    if (valid && token > 0) {
        int row = 0;
        int col = 0;
        patch_position(token - 1, cols, row, col);
        pos_row = static_cast<float>(row + 1);
        pos_col = static_cast<float>(col + 1);
    }
    const float* x = qkv + static_cast<std::size_t>(token) * (3 * k_hidden);
    for (int pair = threadIdx.x; pair < k_hidden / 2; pair += k_row_threads) {
        const int head = pair / (k_head_dim / 2);
        const int j = pair % (k_head_dim / 2);
        const int c = head * k_head_dim + 2 * j;
        const std::size_t qk = (static_cast<std::size_t>(head) * seq_padded + token) * k_head_dim + 2 * j;
        const std::size_t v0 = (static_cast<std::size_t>(head) * k_head_dim + 2 * j) * seq_padded + token;
        if (!valid) {
            q[qk] = q[qk + 1] = k[qk] = k[qk + 1] = 0;
            vt[v0] = vt[v0 + seq_padded] = 0;
            continue;
        }
        const float angle = __fmul_rn(j < k_rope_freqs ? pos_col : pos_row, inv_freq[j % k_rope_freqs]);
        float sn = 0.0f;
        float cs = 0.0f;
        sincosf(angle, &sn, &cs);
        const float qa = x[c] + bias[c];
        const float qb = x[c + 1] + bias[c + 1];
        const float ka = x[k_hidden + c] + bias[k_hidden + c];
        const float kb = x[k_hidden + c + 1] + bias[k_hidden + c + 1];
        q[qk] = f32_to_bf16_bits(__fadd_rn(__fmul_rn(qa, cs), __fmul_rn(-qb, sn)));
        q[qk + 1] = f32_to_bf16_bits(__fadd_rn(__fmul_rn(qb, cs), __fmul_rn(qa, sn)));
        k[qk] = f32_to_bf16_bits(__fadd_rn(__fmul_rn(ka, cs), __fmul_rn(-kb, sn)));
        k[qk + 1] = f32_to_bf16_bits(__fadd_rn(__fmul_rn(kb, cs), __fmul_rn(ka, sn)));
        vt[v0] = f32_to_bf16_bits(x[2 * k_hidden + c] + bias[2 * k_hidden + c]);
        vt[v0 + seq_padded] = f32_to_bf16_bits(x[2 * k_hidden + c + 1] + bias[2 * k_hidden + c + 1]);
    }
}

__global__ void __launch_bounds__(k_row_threads)
softmax_kernel(const float* __restrict__ scores, int ld, int seq_valid, float scale,
               uint16_t* __restrict__ p) {
    __shared__ float smem[k_row_threads / 32];
    __shared__ float s_max[k_row_threads / 32];
    const float* row = scores + static_cast<std::size_t>(blockIdx.x) * ld;
    uint16_t* out = p + static_cast<std::size_t>(blockIdx.x) * ld;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < seq_valid; c += k_row_threads) m = fmaxf(m, row[c] * scale);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = m;
    __syncthreads();
    m = s_max[0];
#pragma unroll
    for (int w = 1; w < k_row_threads / 32; ++w) m = fmaxf(m, s_max[w]);
    __syncthreads();
    float sum = 0.0f;
    for (int c = threadIdx.x; c < seq_valid; c += k_row_threads) sum += expf(row[c] * scale - m);
    const float inv = 1.0f / block_sum(sum, smem);
    for (int c = threadIdx.x; c < ld; c += k_row_threads) {
        out[c] = c < seq_valid ? f32_to_bf16_bits(expf(row[c] * scale - m) * inv) : 0;
    }
}

__global__ void bias_act_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                int64_t total, int cols, bool gelu, uint16_t* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = x[i];
    if (bias != nullptr) v += bias[i % cols];
    if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    out[i] = f32_to_bf16_bits(v);
}

__global__ void __launch_bounds__(k_row_threads)
residual_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                const float* __restrict__ gamma, float* __restrict__ h) {
    const int c = threadIdx.x * 4;
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_hidden + c;
    const float4 v = *reinterpret_cast<const float4*>(y + off);
    const float4 b = *reinterpret_cast<const float4*>(bias + c);
    const float4 g = *reinterpret_cast<const float4*>(gamma + c);
    auto* out = reinterpret_cast<float4*>(h + off);
    const float4 r = *out;
    *out = make_float4(r.x + g.x * (v.x + b.x), r.y + g.y * (v.y + b.y),
                       r.z + g.z * (v.z + b.z), r.w + g.w * (v.w + b.w));
}

__global__ void merge_kernel(const float* __restrict__ h, int64_t valid, int64_t total,
                             uint16_t* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = i < valid ? f32_to_bf16_bits(h[k_hidden + i]) : 0;
}

unsigned blocks_for(int64_t n) noexcept {
    return static_cast<unsigned>((n + k_elem_threads - 1) / k_elem_threads);
}

}  // namespace

void patchify(const uint8_t* rgb, int height, int width, int rows, int cols, uint16_t* out_bf16,
              int out_rows, Stream stream) {
    SEPPIA_CHECK(height > 0 && width > 0 && rows > 0 && cols > 0 && out_rows >= 4 * rows * cols,
                 "vision::patchify: invalid dimensions");
    SEPPIA_CHECK(rgb != nullptr && out_bf16 != nullptr, "vision::patchify: null pointer");
    const int64_t total = static_cast<int64_t>(out_rows) * k_patch_dim;
    patchify_kernel<<<blocks_for(total), k_elem_threads, 0, stream>>>(
        rgb, height, width, cols, 4 * rows * cols, out_bf16, total);
    CUDA_CHECK(cudaGetLastError());
}

void embed_assemble(const float* patches_f32, const float* pos_table_f32, const float* cls_f32,
                    int rows, int cols, float* h_f32, int out_rows, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && out_rows >= 1 + 4 * rows * cols,
                 "vision::embed_assemble: invalid dimensions");
    SEPPIA_CHECK(patches_f32 != nullptr && pos_table_f32 != nullptr && cls_f32 != nullptr &&
                     h_f32 != nullptr,
                 "vision::embed_assemble: null pointer");
    embed_kernel<<<static_cast<unsigned>(out_rows), k_row_threads, 0, stream>>>(
        patches_f32, pos_table_f32, cls_f32, rows, cols, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void layernorm(const float* x_f32, const float* w_f32, const float* b_f32, int rows, void* out,
               bool out_fp32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "vision::layernorm: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && w_f32 != nullptr && b_f32 != nullptr && out != nullptr,
                 "vision::layernorm: null pointer");
    layernorm_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        x_f32, w_f32, b_f32, out, out_fp32);
    CUDA_CHECK(cudaGetLastError());
}

void qkv_post(const float* qkv_f32, const float* bias_f32, const float* inv_freq_f32, int rows,
              int cols, int seq_padded, uint16_t* q_bf16, uint16_t* k_bf16, uint16_t* vt_bf16,
              Stream stream) {
    const int seq_valid = 1 + 4 * rows * cols;
    SEPPIA_CHECK(rows > 0 && cols > 0 && seq_padded >= seq_valid,
                 "vision::qkv_post: invalid dimensions");
    SEPPIA_CHECK(qkv_f32 != nullptr && bias_f32 != nullptr && inv_freq_f32 != nullptr &&
                     q_bf16 != nullptr && k_bf16 != nullptr && vt_bf16 != nullptr,
                 "vision::qkv_post: null pointer");
    qkv_post_kernel<<<static_cast<unsigned>(seq_padded), k_row_threads, 0, stream>>>(
        qkv_f32, bias_f32, inv_freq_f32, cols, seq_valid, seq_padded, q_bf16, k_bf16, vt_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void softmax_rows(const float* scores_f32, int rows, int ld_elems, int seq_valid, float scale,
                  uint16_t* p_bf16, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && ld_elems > 0 && seq_valid > 0 && seq_valid <= ld_elems,
                 "vision::softmax_rows: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(scores_f32 != nullptr && p_bf16 != nullptr, "vision::softmax_rows: null pointer");
    softmax_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        scores_f32, ld_elems, seq_valid, scale, p_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void bias_act(const float* x_f32, const float* bias_f32, int64_t rows, int cols, bool gelu,
              uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0, "vision::bias_act: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && out_bf16 != nullptr, "vision::bias_act: null pointer");
    const int64_t total = rows * cols;
    bias_act_kernel<<<blocks_for(total), k_elem_threads, 0, stream>>>(
        x_f32, bias_f32, total, cols, gelu, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void bias_scale_residual(const float* y_f32, const float* bias_f32, const float* gamma_f32,
                         int rows, float* h_f32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "vision::bias_scale_residual: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(y_f32 != nullptr && bias_f32 != nullptr && gamma_f32 != nullptr &&
                     h_f32 != nullptr,
                 "vision::bias_scale_residual: null pointer");
    residual_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        y_f32, bias_f32, gamma_f32, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void merge_rows(const float* h_f32, int tiles, int out_rows, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(tiles >= 0 && out_rows >= tiles, "vision::merge_rows: invalid dimensions");
    if (out_rows == 0) return;
    SEPPIA_CHECK(h_f32 != nullptr && out_bf16 != nullptr, "vision::merge_rows: null pointer");
    const int64_t total = static_cast<int64_t>(out_rows) * k_merged;
    merge_kernel<<<blocks_for(total), k_elem_threads, 0, stream>>>(
        h_f32, static_cast<int64_t>(tiles) * k_merged, total, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16(const uint16_t* x_bf16, int ldx, const uint16_t* w_bf16, int ldw, void* y, int ldy,
               bool y_f32, int m, int n, int k, const BlasScratch& blas, Stream stream) {
    blas::bf16_gemm(x_bf16, ldx, w_bf16, ldw, y, ldy, y_f32, m, n, k, blas.workspace,
                    blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
}

void attention_block(float* h_f32, int rows, int cols, int seq_padded,
                     const AttentionWeights& weights, const AttentionScratch& scratch,
                     const BlasScratch& blas, Stream stream) {
    const int seq_valid = 1 + 4 * rows * cols;
    const int qc = scratch.query_chunk > 0 ? scratch.query_chunk : seq_padded;
    SEPPIA_CHECK(rows > 0 && cols > 0 && seq_padded >= seq_valid && qc > 0,
                 "vision::attention_block: invalid dimensions");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.wqkv_bf16 != nullptr && weights.bqkv != nullptr &&
                     weights.wo_bf16 != nullptr && weights.bo != nullptr &&
                     weights.ls_gamma != nullptr && weights.inv_freq != nullptr &&
                     scratch.xb_bf16 != nullptr && scratch.qkv_f32 != nullptr &&
                     scratch.q_bf16 != nullptr && scratch.k_bf16 != nullptr &&
                     scratch.vt_bf16 != nullptr && scratch.scores_f32 != nullptr &&
                     scratch.probs_bf16 != nullptr && scratch.attn_bf16 != nullptr &&
                     scratch.y_f32 != nullptr,
                 "vision::attention_block: null pointer");

    layernorm(h_f32, weights.ln_w, weights.ln_b, seq_padded, scratch.xb_bf16, false, stream);
    gemm_bf16(scratch.xb_bf16, k_hidden, weights.wqkv_bf16, k_hidden, scratch.qkv_f32, 3 * k_hidden,
              true, seq_padded, 3 * k_hidden, k_hidden, blas, stream);
    qkv_post(scratch.qkv_f32, weights.bqkv, weights.inv_freq, rows, cols, seq_padded,
             scratch.q_bf16, scratch.k_bf16, scratch.vt_bf16, stream);

    const float scale = 1.0f / std::sqrt(static_cast<float>(k_head_dim));
    for (int head = 0; head < k_heads; ++head) {
        const uint16_t* qh =
            scratch.q_bf16 + static_cast<std::size_t>(head) * seq_padded * k_head_dim;
        const uint16_t* kh =
            scratch.k_bf16 + static_cast<std::size_t>(head) * seq_padded * k_head_dim;
        const uint16_t* vth =
            scratch.vt_bf16 + static_cast<std::size_t>(head) * k_head_dim * seq_padded;
        for (int q0 = 0; q0 < seq_padded; q0 += qc) {
            const int q_len = std::min(qc, seq_padded - q0);
            gemm_bf16(qh + static_cast<std::size_t>(q0) * k_head_dim, k_head_dim, kh, k_head_dim,
                      scratch.scores_f32, seq_padded, true, q_len, seq_padded, k_head_dim, blas,
                      stream);
            softmax_rows(scratch.scores_f32, q_len, seq_padded, seq_valid, scale,
                         scratch.probs_bf16, stream);
            gemm_bf16(scratch.probs_bf16, seq_padded, vth, seq_padded,
                      scratch.attn_bf16 + static_cast<std::size_t>(q0) * k_hidden +
                          head * k_head_dim,
                      k_hidden, false, q_len, k_head_dim, seq_padded, blas, stream);
        }
    }

    gemm_bf16(scratch.attn_bf16, k_hidden, weights.wo_bf16, k_hidden, scratch.y_f32, k_hidden, true,
              seq_padded, k_hidden, k_hidden, blas, stream);
    bias_scale_residual(scratch.y_f32, weights.bo, weights.ls_gamma, seq_padded, h_f32, stream);
}

void mlp_block(float* h_f32, int seq_padded, const MlpWeights& weights, const MlpScratch& scratch,
               const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(seq_padded > 0, "vision::mlp_block: seq_padded must be > 0");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.fc_bf16 != nullptr && weights.bfc != nullptr &&
                     weights.proj_bf16 != nullptr && weights.bproj != nullptr &&
                     weights.ls_gamma != nullptr && scratch.xb_bf16 != nullptr &&
                     scratch.hidden_f32 != nullptr && scratch.act_bf16 != nullptr &&
                     scratch.y_f32 != nullptr,
                 "vision::mlp_block: null pointer");
    layernorm(h_f32, weights.ln_w, weights.ln_b, seq_padded, scratch.xb_bf16, false, stream);
    gemm_bf16(scratch.xb_bf16, k_hidden, weights.fc_bf16, k_hidden, scratch.hidden_f32, k_mlp_dim,
              true, seq_padded, k_mlp_dim, k_hidden, blas, stream);
    bias_act(scratch.hidden_f32, weights.bfc, seq_padded, k_mlp_dim, true, scratch.act_bf16, stream);
    gemm_bf16(scratch.act_bf16, k_mlp_dim, weights.proj_bf16, k_mlp_dim, scratch.y_f32, k_hidden,
              true, seq_padded, k_hidden, k_mlp_dim, blas, stream);
    bias_scale_residual(scratch.y_f32, weights.bproj, weights.ls_gamma, seq_padded, h_f32, stream);
}

void merge_project(const float* h_f32, int tiles, int tiles_padded, const uint16_t* proj_in_bf16,
                   const uint16_t* proj_out_bf16, float* tmp_f32, uint16_t* tmp_bf16,
                   uint16_t* out_bf16, const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(tiles > 0 && tiles_padded >= tiles, "vision::merge_project: invalid tile counts");
    SEPPIA_CHECK(h_f32 != nullptr && proj_in_bf16 != nullptr && proj_out_bf16 != nullptr &&
                     tmp_f32 != nullptr && tmp_bf16 != nullptr && out_bf16 != nullptr,
                 "vision::merge_project: null pointer");
    merge_rows(h_f32, tiles, tiles_padded, tmp_bf16, stream);
    gemm_bf16(tmp_bf16, k_merged, proj_in_bf16, k_merged, tmp_f32, k_merged, true, tiles_padded,
              k_merged, k_merged, blas, stream);
    bias_act(tmp_f32, nullptr, tiles_padded, k_merged, true, tmp_bf16, stream);
    gemm_bf16(tmp_bf16, k_merged, proj_out_bf16, k_merged, out_bf16, arch::k_hidden, false,
              tiles_padded, arch::k_hidden, k_merged, blas, stream);
}

}  // namespace seppia::kernels::vision
