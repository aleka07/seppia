#include "kernels/draft/draft.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/blas/blas.h"
#include "kernels/draft/device.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::draft {
namespace {

constexpr int k_row_threads = k_hidden / 8;
static_assert(k_hidden % 8 == 0 && k_row_threads % 32 == 0);

__device__ __forceinline__ float rms_scale(const float (&x)[8], float* scratch) {
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
    const float total = block_reduce_sum(ss, scratch);
    return rsqrtf(total / static_cast<float>(k_hidden) + k_eps);
}

__device__ __forceinline__ uint4 rms_norm(const float (&x)[8], const uint4& wv, float* scratch) {
    const float rs = rms_scale(x, scratch);
    float w[8];
    float y[8];
    unpack_bf16x8(wv, w);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = __fmul_rn(__fmul_rn(x[j], rs), w[j]);
    return pack_bf16x8(y);
}

__device__ __forceinline__ uint4 mix_row(const uint16_t* taps, int col, const float (&a)[4],
                                         const uint4& wv, float* scratch) {
    uint4 fv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fv[j] = *reinterpret_cast<const uint4*>(taps + std::size_t(j) * k_hidden + col);
    }
    float m[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float x[8];
        unpack_bf16x8(fv[j], x);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m[i] = j == 0 ? __fmul_rn(x[i], a[0]) : __fadd_rn(m[i], __fmul_rn(x[i], a[j]));
        }
    }
    return rms_norm(m, wv, scratch);
}

__device__ __forceinline__ void load_alpha_row(const uint16_t* alpha, int part, float (&a)[4]) {
    const uint4 v = ld_weight_cg(alpha + 8 * (part >> 1));
    float f[8];
    unpack_bf16x8(v, f);
    const bool hi = (part & 1) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = hi ? f[4 + j] : f[j];
}

__device__ __forceinline__ float norm_rope_head(float x, const uint16_t* __restrict__ weight,
                                                int pos, float* scratch, float* pair) {
    const int d = threadIdx.x;
    const float ss = block_reduce_sum(x * x, scratch);
    const float rs = rsqrtf(ss / static_cast<float>(k_head_dim) + k_eps);
    const float y = round_bf16(__fmul_rn(__fmul_rn(x, rs), bf16_bits_to_f32(weight[d])));
    pair[d] = y;
    __syncthreads();
    const int half = k_head_dim / 2;
    const int i = d & (half - 1);
    const float inv =
        powf(k_rope_theta, (-static_cast<float>(i) * 2.0f) / static_cast<float>(k_head_dim));
    const float ang = __fmul_rn(static_cast<float>(pos), inv);
    float s = 0.0f;
    float c = 0.0f;
    sincosf(ang, &s, &c);
    const float x1 = pair[i];
    const float x2 = pair[i + half];
    const float o = d < half ? __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s))
                             : __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
    __syncthreads();
    return round_bf16(o);
}

__global__ void set_inputs_kernel(Params* p, int32_t anchor, int32_t pos, float temperature) {
    p->anchor = anchor;
    p->pos = pos;
    p->round_start = pos;
    p->temperature = temperature;
}

__global__ void set_commit_start_kernel(Params* p, int32_t start) {
    p->start = start;
}

__global__ void set_seed_kernel(Params* p, uint64_t seed) {
    p->seed = seed;
    p->draws = 0;
}

__global__ void set_commit_kernel(Params* p, const uint16_t* taps, int rows, int32_t start) {
    p->commit_taps_bf16 = taps;
    p->commit_rows = rows;
    p->start = start;
}

__global__ void __launch_bounds__(k_row_threads)
    mix_rmsnorm_kernel(const uint16_t* taps, const uint16_t* __restrict__ alpha,
                       const uint16_t* __restrict__ weight, uint16_t* out) {
    __shared__ float scratch[33];
    pdl_trigger();
    const int row = blockIdx.x;
    const int col = 8 * threadIdx.x;
    const uint4 wv = ld_weight_cg(weight + col);
    const float a[4] = {bf16_bits_to_f32(alpha[0]), bf16_bits_to_f32(alpha[1]),
                        bf16_bits_to_f32(alpha[2]), bf16_bits_to_f32(alpha[3])};
    pdl_wait();
    *reinterpret_cast<uint4*>(out + std::size_t(row) * k_hidden + col) =
        mix_row(taps + std::size_t(row) * 4 * k_hidden, col, a, wv, scratch);
}

__global__ void __launch_bounds__(k_head_dim)
    ctx_kv_store_kernel(const uint16_t* kv, const Params* p, int row0, int keep_from,
                        const uint16_t* __restrict__ k_norm, void* k_cache, void* v_cache,
                        bool is_fp8, int ring_slots, int32_t* ctx_pos) {
    __shared__ float scratch[33];
    __shared__ float pair[k_head_dim];
    pdl_trigger();
    pdl_wait();
    const int r = keep_from + blockIdx.x;
    const int g = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = p->start + row0 + r;
    const int slot = pos % ring_slots;
    const uint16_t* row = kv + std::size_t(r) * 2 * k_kv_dim;
    const float k = norm_rope_head(bf16_bits_to_f32(row[g * k_head_dim + d]), k_norm, pos,
                                   scratch, pair);
    const std::size_t at = (std::size_t(slot) * k_kv_heads + g) * k_head_dim + d;
    store_cache(k_cache, at, k, is_fp8);
    store_cache(v_cache, at, bf16_bits_to_f32(row[k_kv_dim + g * k_head_dim + d]), is_fp8);
    if (ctx_pos != nullptr && g == 0 && d == 0) ctx_pos[slot] = pos;
}

struct RowWeights {
    const uint16_t* alpha;
    const uint16_t* f_norm;
    const uint16_t* embed;
    const float* embed_norm;
    const uint16_t* mask_embed;
    const uint16_t* in_norm;
};

struct RowOutputs {
    uint16_t* xin;
    uint16_t* f_rnn;
    uint16_t* res;
    uint16_t* xn;
    uint64_t* picks;
};

template <bool k_round>
__global__ void __launch_bounds__(k_row_threads)
    round_rows_kernel(Params* p, RoundInputs in, RowWeights w, CtxLayers layers, RowOutputs out,
                      int part0) {
    __shared__ float scratch[33];
    pdl_trigger();
    const int r = blockIdx.x;
    const int part = part0 + blockIdx.y;
    const int col = 8 * threadIdx.x;
    const uint16_t* norm = part == 0   ? layers.ctx_norm_bf16[0]
                           : part == 1 ? layers.ctx_norm_bf16[1]
                           : part == 2 ? layers.ctx_norm_bf16[2]
                           : part == 3 ? w.f_norm
                                       : w.in_norm;
    const uint4 wv = ld_weight_cg(norm + col);
    uint4 aux[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (part == 4) {
        if (r == 0) {
            aux[0] = ld_weight_cg(w.embed_norm + col);
            aux[1] = ld_weight_cg(w.embed_norm + col + 4);
        } else {
            aux[0] = ld_weight_cg(w.mask_embed + col);
        }
    } else {
        load_alpha_row(w.alpha, part, a);
    }
    pdl_wait();

    int n = 0;
    int anchor = 0;
    const uint16_t* taps = nullptr;
    if constexpr (k_round) {
        const int width = *in.width_dev;
        const int start = p->round_start;
        n = *in.accepted_dev + 1;
        taps = in.taps_bf16[0];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            if (i < in.num_widths && in.widths[i] == width) taps = in.taps_bf16[i];
        }
        anchor = p->temperature > 0.0f ? *in.next_sampled_dev : *in.next_greedy_dev;
        if (r == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            p->commit_taps_bf16 = taps;
            p->commit_rows = n;
            p->start = start;
            p->anchor = anchor;
            p->pos = start + n;
        }
    } else {
        n = p->commit_rows;
        taps = p->commit_taps_bf16;
        anchor = p->anchor;
    }

    if (part == 4) {
        float x[8];
        if (r == 0) {
            float v[8];
            unpack_bf16x8(
                *reinterpret_cast<const uint4*>(w.embed + std::size_t(anchor) * k_hidden + col), v);
            const float rs = rms_scale(v, scratch);
            const float en[8] = {__uint_as_float(aux[0].x), __uint_as_float(aux[0].y),
                                 __uint_as_float(aux[0].z), __uint_as_float(aux[0].w),
                                 __uint_as_float(aux[1].x), __uint_as_float(aux[1].y),
                                 __uint_as_float(aux[1].z), __uint_as_float(aux[1].w)};
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = round_bf16(__fmul_rn(__fmul_rn(v[j], rs), en[j]));
        } else {
            unpack_bf16x8(aux[0], x);
        }
        *reinterpret_cast<uint4*>(out.res + std::size_t(r) * k_hidden + col) = pack_bf16x8(x);
        *reinterpret_cast<uint4*>(out.xn + std::size_t(r) * k_hidden + col) =
            rms_norm(x, wv, scratch);
        if (r == 0 && threadIdx.x < k_gamma) out.picks[threadIdx.x] = 0ull;
        return;
    }

    const uint16_t* row_taps = taps + std::size_t(r) * 4 * k_hidden;
    if (part == 3) {
        if (r == n - 1) {
            *reinterpret_cast<uint4*>(out.f_rnn + col) = mix_row(row_taps, col, a, wv, scratch);
        }
        return;
    }
    uint4* dst = reinterpret_cast<uint4*>(
        out.xin + (std::size_t(part) * k_block_tokens + r) * k_hidden + col);
    if (r >= n) {
        *dst = make_uint4(0, 0, 0, 0);
        return;
    }
    *dst = mix_row(row_taps, col, a, wv, scratch);
}

__global__ void __launch_bounds__(k_head_dim)
    commit_store_kernel(const float* kv, const Params* p, CtxLayers layers) {
    __shared__ float scratch[33];
    __shared__ float pair[k_head_dim];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int l = blockIdx.z;
    const int d = threadIdx.x;
    if (r >= p->commit_rows) return;
    const int pos = p->start + r;
    const int slot = pos % layers.ring_slots[l];
    const float* row = kv + std::size_t(r) * k_layers * 2 * k_kv_dim + std::size_t(l) * 2 * k_kv_dim;
    const float k = norm_rope_head(row[g * k_head_dim + d], layers.k_norm_ctx_bf16[l], pos, scratch,
                                   pair);
    const std::size_t at = (std::size_t(slot) * k_kv_heads + g) * k_head_dim + d;
    store_cache(layers.k_cache[l], at, k, layers.is_fp8[l]);
    store_cache(layers.v_cache[l], at, row[k_kv_dim + g * k_head_dim + d], layers.is_fp8[l]);
    if (layers.ctx_pos[l] != nullptr && g == 0 && d == 0) layers.ctx_pos[l][slot] = pos;
}

__global__ void __launch_bounds__(k_head_dim)
    qkv_rope_kernel(const float* qkv, const uint16_t* __restrict__ q_norm,
                    const uint16_t* __restrict__ k_norm, const Params* p, uint16_t* q_out,
                    void* k_cache, void* v_cache, bool is_fp8, bool is_local, int ctx_slots) {
    __shared__ float scratch[33];
    __shared__ float pair[k_head_dim];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = p->pos + r;
    const float* row = qkv + std::size_t(r) * k_qkv_rows;
    const int slot = is_local ? (k_window + r) : (pos % ctx_slots);
    if (h < k_q_heads) {
        const float q = norm_rope_head(row[h * k_head_dim + d], q_norm, pos, scratch, pair);
        q_out[(std::size_t(r) * k_q_heads + h) * k_head_dim + d] = f32_to_bf16_bits(q);
    } else if (h < k_q_heads + k_kv_heads) {
        const int g = h - k_q_heads;
        const float k =
            norm_rope_head(row[k_q_dim + g * k_head_dim + d], k_norm, pos, scratch, pair);
        store_cache(k_cache, (std::size_t(slot) * k_kv_heads + g) * k_head_dim + d, k, is_fp8);
    } else {
        const int g = h - k_q_heads - k_kv_heads;
        store_cache(v_cache, (std::size_t(slot) * k_kv_heads + g) * k_head_dim + d,
                    row[k_q_dim + k_kv_dim + g * k_head_dim + d], is_fp8);
    }
}

__global__ void __launch_bounds__(k_row_threads)
    add_rmsnorm_kernel(uint16_t* res, const float* delta, const uint16_t* __restrict__ weight,
                       uint16_t* xn) {
    __shared__ float scratch[33];
    pdl_trigger();
    const std::size_t at = std::size_t(blockIdx.x) * k_hidden + 8 * threadIdx.x;
    const uint4 wv = ld_weight_cg(weight + 8 * threadIdx.x);
    pdl_wait();
    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(res + at), x);
    const float4 d0 = *reinterpret_cast<const float4*>(delta + at);
    const float4 d1 = *reinterpret_cast<const float4*>(delta + at + 4);
    const float d[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = round_bf16(__fadd_rn(x[j], d[j]));
    *reinterpret_cast<uint4*>(res + at) = pack_bf16x8(x);
    *reinterpret_cast<uint4*>(xn + at) = rms_norm(x, wv, scratch);
}

__global__ void silu_mul_kernel(const float* gu, int rows, int inter_cols, uint16_t* out) {
    pdl_trigger();
    pdl_wait();
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(rows) * inter_cols;
    if (idx >= total) return;
    const std::size_t row = idx / inter_cols;
    const std::size_t col = idx % inter_cols;
    const float g = gu[row * 2 * inter_cols + col];
    const float u = gu[row * 2 * inter_cols + inter_cols + col];
    const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    out[idx] = f32_to_bf16_bits(__fmul_rn(s, u));
}

__global__ void fill_f32_kernel(float* dst, std::size_t elems, float value) {
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elems;
         i += stride) {
        dst[i] = value;
    }
}

__global__ void scatter_tok_rows_kernel(const int32_t* __restrict__ ids, int row0, int count,
                                        int32_t* __restrict__ tok_to_row) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) tok_to_row[ids[i]] = row0 + i;
}

__global__ void clear_tok_rows_kernel(const int32_t* __restrict__ ids, int count,
                                      int32_t* __restrict__ tok_to_row) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) tok_to_row[ids[i]] = -1;
}

// 4-bit offset-binary nibbles masked into BF16 [128..143]; adding -136 yields exact [-8..+7] BF16x2.
__device__ __forceinline__ uint32_t i4_pair_to_bf16x2(uint32_t word, int shift) {
    const uint32_t u = lop3_and_or(word >> shift, 0x000F000Fu, 0x43004300u);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(u), "r"(0x3F803F80u), "r"(0xC308C308u));
    return r;
}

__device__ __forceinline__ void mma_i4_group64(float (&c)[4], uint32_t ax, uint32_t ay,
                                               uint32_t bx, uint32_t by, const uint4& x0,
                                               const uint4& x1, float sa, float sb) {
    float gc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t af0[4] = {i4_pair_to_bf16x2(ax, 0), i4_pair_to_bf16x2(bx, 0),
                             i4_pair_to_bf16x2(ax, 4), i4_pair_to_bf16x2(bx, 4)};
    mma_m16n8k16_bf16(gc, af0, x0.x, x0.y);
    const uint32_t af1[4] = {i4_pair_to_bf16x2(ax, 8), i4_pair_to_bf16x2(bx, 8),
                             i4_pair_to_bf16x2(ax, 12), i4_pair_to_bf16x2(bx, 12)};
    mma_m16n8k16_bf16(gc, af1, x0.z, x0.w);
    const uint32_t af2[4] = {i4_pair_to_bf16x2(ay, 0), i4_pair_to_bf16x2(by, 0),
                             i4_pair_to_bf16x2(ay, 4), i4_pair_to_bf16x2(by, 4)};
    mma_m16n8k16_bf16(gc, af2, x1.x, x1.y);
    const uint32_t af3[4] = {i4_pair_to_bf16x2(ay, 8), i4_pair_to_bf16x2(by, 8),
                             i4_pair_to_bf16x2(ay, 12), i4_pair_to_bf16x2(by, 12)};
    mma_m16n8k16_bf16(gc, af3, x1.z, x1.w);
    c[0] = fmaf(sa, gc[0], c[0]);
    c[1] = fmaf(sa, gc[1], c[1]);
    c[2] = fmaf(sb, gc[2], c[2]);
    c[3] = fmaf(sb, gc[3], c[3]);
}

__global__ void __launch_bounds__(256)
    quantize_int4_g64_kernel(const uint16_t* __restrict__ src, int rows, int cols,
                             uint32_t* __restrict__ nibbles, uint16_t* __restrict__ scales_f16) {
    const int pairs_per_row = cols / 128;
    const int global_pair = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int lane16 = threadIdx.x & 15;
    const int row = global_pair / pairs_per_row;
    const int pair = global_pair % pairs_per_row;
    if (row >= rows) return;

    const int half_id = lane16 >> 3;
    const int w_idx = lane16 & 7;
    const int col = pair * 128 + half_id * 64 + w_idx * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(src + std::size_t(row) * cols + col);
    float f[8];
    unpack_bf16x8(v, f);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    const __half sh = __float2half_rn(amax / 7.0f);
    const float scale = __half2float(sh);
    const float inv_s = scale > 0.0f ? (1.0f / scale) : 0.0f;

    uint32_t u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = min(7, max(-8, __float2int_rn(f[i] * inv_s)));
        u[i] = static_cast<uint32_t>(q + 8);
    }
    const uint32_t word = u[0] | (u[2] << 4) | (u[4] << 8) | (u[6] << 12) | (u[1] << 16) |
                          (u[3] << 20) | (u[5] << 24) | (u[7] << 28);

    const int t = w_idx >> 1;
    const int sub = w_idx & 1;
    const std::size_t dst_word =
        (std::size_t(row) * pairs_per_row + pair) * 16 + 4 * t + 2 * half_id + sub;
    nibbles[dst_word] = word;
    if (w_idx == 0) {
        scales_f16[std::size_t(row) * (cols / 64) + 2 * pair + half_id] = __half_as_ushort(sh);
    }
}

__global__ void __launch_bounds__(256)
    dequant_int4_g64_rows_kernel(const uint32_t* __restrict__ nibbles,
                                 const uint16_t* __restrict__ scales_f16, int row0, int count,
                                 int cols, uint16_t* __restrict__ dst) {
    const int pairs_per_row = cols / 128;
    const int global_pair = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int lane16 = threadIdx.x & 15;
    const int r = global_pair / pairs_per_row;
    const int pair = global_pair % pairs_per_row;
    if (r >= count) return;

    const int row = row0 + r;
    const int half_id = lane16 >> 3;
    const int w_idx = lane16 & 7;
    const int t = w_idx >> 1;
    const int sub = w_idx & 1;
    const std::size_t src_word =
        (std::size_t(row) * pairs_per_row + pair) * 16 + 4 * t + 2 * half_id + sub;
    const uint32_t word = nibbles[src_word];
    const float scale =
        __half2float(__ushort_as_half(scales_f16[std::size_t(row) * (cols / 64) + 2 * pair + half_id]));

    float out[8];
    out[0] = (static_cast<int>(word & 0xFu) - 8) * scale;
    out[2] = (static_cast<int>((word >> 4) & 0xFu) - 8) * scale;
    out[4] = (static_cast<int>((word >> 8) & 0xFu) - 8) * scale;
    out[6] = (static_cast<int>((word >> 12) & 0xFu) - 8) * scale;
    out[1] = (static_cast<int>((word >> 16) & 0xFu) - 8) * scale;
    out[3] = (static_cast<int>((word >> 20) & 0xFu) - 8) * scale;
    out[5] = (static_cast<int>((word >> 24) & 0xFu) - 8) * scale;
    out[7] = (static_cast<int>((word >> 28) & 0xFu) - 8) * scale;

    const int col = pair * 128 + half_id * 64 + w_idx * 8;
    *reinterpret_cast<uint4*>(dst + std::size_t(r) * cols + col) = pack_bf16x8(out);
}

template <int K, int SplitK, int XInputs>
__global__ void __launch_bounds__(32 * SplitK)
    gemv_int4_g64_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ nibbles,
                         const uint16_t* __restrict__ scales_f16, int rows,
                         float* __restrict__ out) {
    constexpr int k_pairs = K / 128;
    constexpr int k_pairs_per_warp = k_pairs / SplitK;
    static_assert(K % 128 == 0 && k_pairs % SplitK == 0);
    constexpr std::size_t k_row_bytes = std::size_t(K) / 2;
    constexpr int k_groups = K / 64;

    __shared__ float cs[SplitK][16][8];

    pdl_trigger();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;

    int x_idx = 0;
    if constexpr (XInputs > 1) {
        x_idx = r0 / (rows / XInputs);
    }
    const uint16_t* xg = x + (std::size_t(x_idx) * k_block_tokens + g) * K;
    const uint8_t* wa = nibbles + std::size_t(ra) * k_row_bytes;
    const uint8_t* wb = nibbles + std::size_t(rb) * k_row_bytes;
    const uint32_t* sa_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(ra) * k_groups);
    const uint32_t* sb_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(rb) * k_groups);

    const uint64_t wpol = l2::policy<l2::Evict::first>();
    const int p0 = warp * k_pairs_per_warp;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    pdl_wait();
#pragma unroll
    for (int pi = 0; pi < k_pairs_per_warp; ++pi) {
        const int pair = p0 + pi;
        const std::size_t boff = std::size_t(pair) * 64 + 16 * t;
        const uint4 av = l2::ld_stream<l2::Evict::first>(wa + boff, wpol);
        const uint4 bv = l2::ld_stream<l2::Evict::first>(wb + boff, wpol);
        const float2 sa = unpack_f16x2(__ldg(sa_ptr + pair));
        const float2 sb = unpack_f16x2(__ldg(sb_ptr + pair));

        const int k0 = pair * 128 + 16 * t;
        const uint4 x0 = *reinterpret_cast<const uint4*>(xg + k0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xg + k0 + 8);
        const uint4 x2 = *reinterpret_cast<const uint4*>(xg + k0 + 64);
        const uint4 x3 = *reinterpret_cast<const uint4*>(xg + k0 + 72);

        mma_i4_group64(c, av.x, av.y, bv.x, bv.y, x0, x1, sa.x, sb.x);
        mma_i4_group64(c, av.z, av.w, bv.z, bv.w, x2, x3, sa.y, sb.y);
    }

    cs[warp][g][2 * t] = c[0];
    cs[warp][g][2 * t + 1] = c[1];
    cs[warp][g + 8][2 * t] = c[2];
    cs[warp][g + 8][2 * t + 1] = c[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        const int m = threadIdx.x >> 4;
        const int r = threadIdx.x & 15;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) sum += cs[w][r][m];
        out[std::size_t(m) * rows + r0 + r] = sum;
    }
}

template <int K, int SplitK>
__global__ void __launch_bounds__(32 * SplitK)
    gemv_int4_g64_silu_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ nibbles,
                              const uint16_t* __restrict__ scales_f16, int inter,
                              uint16_t* __restrict__ act_bf16) {
    constexpr int k_pairs = K / 128;
    constexpr int k_pairs_per_warp = k_pairs / SplitK;
    static_assert(K % 128 == 0 && k_pairs % SplitK == 0);
    constexpr std::size_t k_row_bytes = std::size_t(K) / 2;
    constexpr int k_groups = K / 64;

    __shared__ float cs_g[SplitK][16][8];
    __shared__ float cs_u[SplitK][16][8];

    pdl_trigger();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ua = ra + inter;
    const int ub = rb + inter;

    const uint16_t* xg = x + std::size_t(g) * K;
    const uint8_t* wga = nibbles + std::size_t(ra) * k_row_bytes;
    const uint8_t* wgb = nibbles + std::size_t(rb) * k_row_bytes;
    const uint8_t* wua = nibbles + std::size_t(ua) * k_row_bytes;
    const uint8_t* wub = nibbles + std::size_t(ub) * k_row_bytes;
    const uint32_t* sga_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(ra) * k_groups);
    const uint32_t* sgb_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(rb) * k_groups);
    const uint32_t* sua_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(ua) * k_groups);
    const uint32_t* sub_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(ub) * k_groups);

    const uint64_t wpol = l2::policy<l2::Evict::first>();
    const int p0 = warp * k_pairs_per_warp;
    float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    pdl_wait();
#pragma unroll
    for (int pi = 0; pi < k_pairs_per_warp; ++pi) {
        const int pair = p0 + pi;
        const std::size_t boff = std::size_t(pair) * 64 + 16 * t;
        const int k0 = pair * 128 + 16 * t;
        const uint4 x0 = *reinterpret_cast<const uint4*>(xg + k0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xg + k0 + 8);
        const uint4 x2 = *reinterpret_cast<const uint4*>(xg + k0 + 64);
        const uint4 x3 = *reinterpret_cast<const uint4*>(xg + k0 + 72);

        const uint4 gva = l2::ld_stream<l2::Evict::first>(wga + boff, wpol);
        const uint4 gvb = l2::ld_stream<l2::Evict::first>(wgb + boff, wpol);
        const float2 sga = unpack_f16x2(__ldg(sga_ptr + pair));
        const float2 sgb = unpack_f16x2(__ldg(sgb_ptr + pair));
        mma_i4_group64(cg, gva.x, gva.y, gvb.x, gvb.y, x0, x1, sga.x, sgb.x);
        mma_i4_group64(cg, gva.z, gva.w, gvb.z, gvb.w, x2, x3, sga.y, sgb.y);

        const uint4 uva = l2::ld_stream<l2::Evict::first>(wua + boff, wpol);
        const uint4 uvb = l2::ld_stream<l2::Evict::first>(wub + boff, wpol);
        const float2 sua = unpack_f16x2(__ldg(sua_ptr + pair));
        const float2 sub = unpack_f16x2(__ldg(sub_ptr + pair));
        mma_i4_group64(cu, uva.x, uva.y, uvb.x, uvb.y, x0, x1, sua.x, sub.x);
        mma_i4_group64(cu, uva.z, uva.w, uvb.z, uvb.w, x2, x3, sua.y, sub.y);
    }

    cs_g[warp][g][2 * t] = cg[0];
    cs_g[warp][g][2 * t + 1] = cg[1];
    cs_g[warp][g + 8][2 * t] = cg[2];
    cs_g[warp][g + 8][2 * t + 1] = cg[3];
    cs_u[warp][g][2 * t] = cu[0];
    cs_u[warp][g][2 * t + 1] = cu[1];
    cs_u[warp][g + 8][2 * t] = cu[2];
    cs_u[warp][g + 8][2 * t + 1] = cu[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        const int m = threadIdx.x >> 4;
        const int r = threadIdx.x & 15;
        float sg = 0.0f;
        float su = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) {
            sg += cs_g[w][r][m];
            su += cs_u[w][r][m];
        }
        const float y = (sg / (1.0f + expf(-sg))) * su;
        act_bf16[std::size_t(m) * inter + r0 + r] = f32_to_bf16_bits(y);
    }
}

template <int K, int SplitK>
__global__ void __launch_bounds__(32 * SplitK)
    gemv_int4_g64_m7_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ nibbles,
                            const uint16_t* __restrict__ scales_f16,
                            const int32_t* __restrict__ active_rows_dev, int max_rows,
                            int out_stride_cols, float* __restrict__ out) {
    constexpr int k_pairs = K / 128;
    constexpr int k_pairs_per_warp = k_pairs / SplitK;
    static_assert(K % 128 == 0 && k_pairs % SplitK == 0);
    constexpr std::size_t k_row_bytes = std::size_t(K) / 2;
    constexpr int k_groups = K / 64;

    __shared__ float cs[SplitK][16][8];

    pdl_trigger();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;

    pdl_wait();
    const int active = active_rows_dev != nullptr ? min(*active_rows_dev, max_rows) : max_rows;
    if (r0 >= active) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int gx = g < k_gamma ? g : 0;
    const uint16_t* xg = x + std::size_t(gx) * K;
    const uint8_t* wa = nibbles + std::size_t(ra) * k_row_bytes;
    const uint8_t* wb = nibbles + std::size_t(rb) * k_row_bytes;
    const uint32_t* sa_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(ra) * k_groups);
    const uint32_t* sb_ptr =
        reinterpret_cast<const uint32_t*>(scales_f16 + std::size_t(rb) * k_groups);

    const uint64_t wpol = l2::policy<l2::Evict::first>();
    const int p0 = warp * k_pairs_per_warp;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int pi = 0; pi < k_pairs_per_warp; ++pi) {
        const int pair = p0 + pi;
        const std::size_t boff = std::size_t(pair) * 64 + 16 * t;
        const uint4 av = l2::ld_stream<l2::Evict::first>(wa + boff, wpol);
        const uint4 bv = l2::ld_stream<l2::Evict::first>(wb + boff, wpol);
        const float2 sa = unpack_f16x2(__ldg(sa_ptr + pair));
        const float2 sb = unpack_f16x2(__ldg(sb_ptr + pair));

        const int k0 = pair * 128 + 16 * t;
        const uint4 x0 = *reinterpret_cast<const uint4*>(xg + k0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xg + k0 + 8);
        const uint4 x2 = *reinterpret_cast<const uint4*>(xg + k0 + 64);
        const uint4 x3 = *reinterpret_cast<const uint4*>(xg + k0 + 72);

        mma_i4_group64(c, av.x, av.y, bv.x, bv.y, x0, x1, sa.x, sb.x);
        mma_i4_group64(c, av.z, av.w, bv.z, bv.w, x2, x3, sa.y, sb.y);
    }

    cs[warp][g][2 * t] = c[0];
    cs[warp][g][2 * t + 1] = c[1];
    cs[warp][g + 8][2 * t] = c[2];
    cs[warp][g + 8][2 * t + 1] = c[3];
    __syncthreads();

    if (threadIdx.x < k_gamma * 16) {
        const int m = threadIdx.x >> 4;
        const int r = threadIdx.x & 15;
        if (r0 + r < active) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SplitK; ++w) sum += cs[w][r][m];
            out[std::size_t(m) * out_stride_cols + r0 + r] = sum;
        }
    }
}

}  // namespace

void set_inputs(Params* p, int32_t anchor, int32_t pos, float temperature, Stream stream) {
    SEPPIA_CHECK(p != nullptr, "draft::set_inputs: null params");
    set_inputs_kernel<<<1, 1, 0, stream>>>(p, anchor, pos, temperature);
    CUDA_CHECK(cudaGetLastError());
}

void set_commit_start(Params* p, int32_t start, Stream stream) {
    SEPPIA_CHECK(p != nullptr, "draft::set_commit_start: null params");
    set_commit_start_kernel<<<1, 1, 0, stream>>>(p, start);
    CUDA_CHECK(cudaGetLastError());
}

void set_seed(Params* p, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(p != nullptr, "draft::set_seed: null params");
    set_seed_kernel<<<1, 1, 0, stream>>>(p, seed);
    CUDA_CHECK(cudaGetLastError());
}

void set_commit(Params* p, const uint16_t* taps_bf16, int rows, int32_t start, Stream stream) {
    SEPPIA_CHECK(p != nullptr, "draft::set_commit: null params");
    SEPPIA_CHECK(rows >= 1 && rows <= k_block_tokens, "draft::set_commit: rows must be in 1..8");
    require_aligned16(taps_bf16, "draft::set_commit: taps_bf16 must be 16B-aligned");
    set_commit_kernel<<<1, 1, 0, stream>>>(p, taps_bf16, rows, start);
    CUDA_CHECK(cudaGetLastError());
}

void mix_rmsnorm(const uint16_t* taps_bf16, int rows, const uint16_t* alpha_bf16,
                 const uint16_t* weight_bf16, uint16_t* out_bf16, Stream stream, bool enable_pdl) {
    if (rows <= 0) return;
    require_aligned16(taps_bf16, "draft::mix_rmsnorm: taps_bf16 must be 16B-aligned");
    require_aligned16(weight_bf16, "draft::mix_rmsnorm: weight_bf16 must be 16B-aligned");
    require_aligned16(out_bf16, "draft::mix_rmsnorm: out_bf16 must be 16B-aligned");
    SEPPIA_CHECK(alpha_bf16 != nullptr, "draft::mix_rmsnorm: null alpha_bf16");
    launch_pdl(mix_rmsnorm_kernel, dim3(rows), dim3(k_row_threads), stream, enable_pdl, taps_bf16,
               alpha_bf16, weight_bf16, out_bf16);
}

void ctx_kv_store(const uint16_t* kv_bf16, int rows, const Params* p, int row0, int keep_from,
                  const uint16_t* k_norm_bf16, void* k_cache, void* v_cache, bool is_fp8,
                  int ring_slots, int32_t* ctx_pos, Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(keep_from >= 0 && ring_slots > 0, "draft::ctx_kv_store: invalid keep_from/ring_slots");
    if (rows - keep_from <= 0) return;
    SEPPIA_CHECK(kv_bf16 != nullptr && p != nullptr && k_norm_bf16 != nullptr &&
                     k_cache != nullptr && v_cache != nullptr,
                 "draft::ctx_kv_store: null pointer");
    launch_pdl(ctx_kv_store_kernel, dim3(rows - keep_from, k_kv_heads), dim3(k_head_dim), stream,
               enable_pdl, kv_bf16, p, row0, keep_from, k_norm_bf16, k_cache, v_cache, is_fp8,
               ring_slots, ctx_pos);
}

void commit_mix(const Params* p, const uint16_t* alpha_bf16, const CtxLayers& layers,
                const uint16_t* f_norm_bf16, uint16_t* xin_bf16, uint16_t* f_rnn_bf16,
                Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(p != nullptr, "draft::commit_mix: null params");
    require_aligned16(alpha_bf16, "draft::commit_mix: alpha_bf16 must be 16B-aligned");
    require_aligned16(f_norm_bf16, "draft::commit_mix: f_norm_bf16 must be 16B-aligned");
    require_aligned16(xin_bf16, "draft::commit_mix: xin_bf16 must be 16B-aligned");
    require_aligned16(f_rnn_bf16, "draft::commit_mix: f_rnn_bf16 must be 16B-aligned");
    for (int l = 0; l < k_layers; ++l) {
        require_aligned16(layers.ctx_norm_bf16[l], "draft::commit_mix: ctx_norm must be 16B-aligned");
    }
    const RowWeights w{alpha_bf16, f_norm_bf16, nullptr, nullptr, nullptr, nullptr};
    const RowOutputs out{xin_bf16, f_rnn_bf16, nullptr, nullptr, nullptr};
    launch_pdl(round_rows_kernel<false>, dim3(k_block_tokens, 4), dim3(k_row_threads), stream,
               enable_pdl, const_cast<Params*>(p), RoundInputs{}, w, layers, out, 0);
}

void commit_store(const float* kv_f32, const Params* p, const CtxLayers& layers, Stream stream,
                  bool enable_pdl) {
    SEPPIA_CHECK(kv_f32 != nullptr && p != nullptr, "draft::commit_store: null pointer");
    for (int l = 0; l < k_layers; ++l) {
        SEPPIA_CHECK(layers.ring_slots[l] >= k_block_tokens,
                     "draft::commit_store: ring_slots must hold a block");
        SEPPIA_CHECK(layers.k_norm_ctx_bf16[l] != nullptr && layers.k_cache[l] != nullptr &&
                         layers.v_cache[l] != nullptr,
                     "draft::commit_store: null layer pointer");
    }
    launch_pdl(commit_store_kernel, dim3(k_block_tokens, k_kv_heads, k_layers), dim3(k_head_dim),
               stream, enable_pdl, kv_f32, p, layers);
}

void embed_block(const uint16_t* embed_bf16, const float* embed_norm_f32,
                 const uint16_t* mask_embed_bf16, const uint16_t* in_norm_bf16, const Params* p,
                 uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks, Stream stream,
                 bool enable_pdl) {
    SEPPIA_CHECK(p != nullptr && picks != nullptr, "draft::embed_block: null params/picks");
    require_aligned16(embed_bf16, "draft::embed_block: embed_bf16 must be 16B-aligned");
    require_aligned16(embed_norm_f32, "draft::embed_block: embed_norm_f32 must be 16B-aligned");
    require_aligned16(mask_embed_bf16, "draft::embed_block: mask_embed_bf16 must be 16B-aligned");
    require_aligned16(in_norm_bf16, "draft::embed_block: in_norm_bf16 must be 16B-aligned");
    require_aligned16(res_bf16, "draft::embed_block: res_bf16 must be 16B-aligned");
    require_aligned16(xn_bf16, "draft::embed_block: xn_bf16 must be 16B-aligned");
    const RowWeights w{nullptr, nullptr, embed_bf16, embed_norm_f32, mask_embed_bf16, in_norm_bf16};
    const RowOutputs out{nullptr, nullptr, res_bf16, xn_bf16, picks};
    launch_pdl(round_rows_kernel<false>, dim3(k_block_tokens, 1), dim3(k_row_threads), stream,
               enable_pdl, const_cast<Params*>(p), RoundInputs{}, w, CtxLayers{}, out, 4);
}

void round_begin(Params* p, const RoundInputs& in, const uint16_t* alpha_bf16,
                 const CtxLayers& layers, const uint16_t* f_norm_bf16, const uint16_t* embed_bf16,
                 const float* embed_norm_f32, const uint16_t* mask_embed_bf16,
                 const uint16_t* in_norm_bf16, uint16_t* xin_bf16, uint16_t* f_rnn_bf16,
                 uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks, Stream stream,
                 bool enable_pdl) {
    SEPPIA_CHECK(p != nullptr && picks != nullptr, "draft::round_begin: null params/picks");
    SEPPIA_CHECK(in.num_widths >= 1 && in.num_widths <= 3 && in.width_dev != nullptr &&
                     in.accepted_dev != nullptr && in.next_greedy_dev != nullptr &&
                     in.next_sampled_dev != nullptr,
                 "draft::round_begin: incomplete RoundInputs");
    for (int i = 0; i < in.num_widths; ++i) {
        require_aligned16(in.taps_bf16[i], "draft::round_begin: taps_bf16 must be 16B-aligned");
    }
    for (int l = 0; l < k_layers; ++l) {
        require_aligned16(layers.ctx_norm_bf16[l], "draft::round_begin: ctx_norm must be 16B-aligned");
    }
    require_aligned16(alpha_bf16, "draft::round_begin: alpha_bf16 must be 16B-aligned");
    require_aligned16(f_norm_bf16, "draft::round_begin: f_norm_bf16 must be 16B-aligned");
    require_aligned16(embed_bf16, "draft::round_begin: embed_bf16 must be 16B-aligned");
    require_aligned16(embed_norm_f32, "draft::round_begin: embed_norm_f32 must be 16B-aligned");
    require_aligned16(mask_embed_bf16, "draft::round_begin: mask_embed_bf16 must be 16B-aligned");
    require_aligned16(in_norm_bf16, "draft::round_begin: in_norm_bf16 must be 16B-aligned");
    require_aligned16(xin_bf16, "draft::round_begin: xin_bf16 must be 16B-aligned");
    require_aligned16(f_rnn_bf16, "draft::round_begin: f_rnn_bf16 must be 16B-aligned");
    require_aligned16(res_bf16, "draft::round_begin: res_bf16 must be 16B-aligned");
    require_aligned16(xn_bf16, "draft::round_begin: xn_bf16 must be 16B-aligned");
    const RowWeights w{alpha_bf16, f_norm_bf16, embed_bf16, embed_norm_f32, mask_embed_bf16,
                       in_norm_bf16};
    const RowOutputs out{xin_bf16, f_rnn_bf16, res_bf16, xn_bf16, picks};
    launch_pdl(round_rows_kernel<true>, dim3(k_block_tokens, 5), dim3(k_row_threads), stream,
               enable_pdl, p, in, w, layers, out, 0);
}

void qkv_rope(const float* qkv_f32, const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
              const Params* p, uint16_t* q_out_bf16, void* k_cache, void* v_cache, bool is_fp8,
              bool is_local, int ctx_slots, Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(qkv_f32 != nullptr && q_norm_bf16 != nullptr && k_norm_bf16 != nullptr &&
                     p != nullptr && q_out_bf16 != nullptr && k_cache != nullptr &&
                     v_cache != nullptr,
                 "draft::qkv_rope: null pointer");
    SEPPIA_CHECK(is_local || ctx_slots >= k_block_tokens, "draft::qkv_rope: ctx_slots too small");
    launch_pdl(qkv_rope_kernel, dim3(k_block_tokens, k_q_heads + 2 * k_kv_heads), dim3(k_head_dim),
               stream, enable_pdl, qkv_f32, q_norm_bf16, k_norm_bf16, p, q_out_bf16, k_cache,
               v_cache, is_fp8, is_local, ctx_slots);
}

void add_rmsnorm(uint16_t* res_bf16, const float* delta_f32, const uint16_t* weight_bf16,
                 uint16_t* xn_bf16, int rows, Stream stream, bool enable_pdl) {
    if (rows <= 0) return;
    require_aligned16(res_bf16, "draft::add_rmsnorm: res_bf16 must be 16B-aligned");
    require_aligned16(delta_f32, "draft::add_rmsnorm: delta_f32 must be 16B-aligned");
    require_aligned16(weight_bf16, "draft::add_rmsnorm: weight_bf16 must be 16B-aligned");
    require_aligned16(xn_bf16, "draft::add_rmsnorm: xn_bf16 must be 16B-aligned");
    launch_pdl(add_rmsnorm_kernel, dim3(rows), dim3(k_row_threads), stream, enable_pdl, res_bf16,
               delta_f32, weight_bf16, xn_bf16);
}

void silu_mul(const float* gu_f32, int rows, int inter_cols, uint16_t* out_bf16, Stream stream,
              bool enable_pdl) {
    if (rows <= 0 || inter_cols <= 0) return;
    SEPPIA_CHECK(gu_f32 != nullptr && out_bf16 != nullptr, "draft::silu_mul: null pointer");
    const std::size_t total = std::size_t(rows) * inter_cols;
    launch_pdl(silu_mul_kernel, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), stream,
               enable_pdl, gu_f32, rows, inter_cols, out_bf16);
}

void fill_f32(float* dst, std::size_t elems, float value, Stream stream) {
    if (elems == 0) return;
    SEPPIA_CHECK(dst != nullptr, "draft::fill_f32: null dst");
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>((elems + 255) / 256, 4096));
    fill_f32_kernel<<<blocks, 256, 0, stream>>>(dst, elems, value);
    CUDA_CHECK(cudaGetLastError());
}

void bf16_gemm(const uint16_t* a_bf16, int rows, const uint16_t* w_bf16, int out_cols, int in_cols,
               uint16_t* c_bf16, void* blas_workspace, std::size_t blas_workspace_bytes,
               Stream stream) {
    if (rows <= 0 || out_cols <= 0 || in_cols <= 0) return;
    SEPPIA_CHECK(a_bf16 != nullptr && w_bf16 != nullptr && c_bf16 != nullptr,
                 "draft::bf16_gemm: null matrix pointer");
    blas::bf16_gemm(a_bf16, in_cols, w_bf16, in_cols, c_bf16, out_cols, false, rows, out_cols,
                    in_cols, blas_workspace, blas_workspace_bytes, stream);
}

void scatter_tok_rows(const int32_t* ids, int row0, int count, int32_t* tok_to_row, Stream stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(ids != nullptr && tok_to_row != nullptr, "draft::scatter_tok_rows: null pointer");
    scatter_tok_rows_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        ids, row0, count, tok_to_row);
    CUDA_CHECK(cudaGetLastError());
}

void clear_tok_rows(const int32_t* ids, int count, int32_t* tok_to_row, Stream stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(ids != nullptr && tok_to_row != nullptr, "draft::clear_tok_rows: null pointer");
    clear_tok_rows_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        ids, count, tok_to_row);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_int4_g64(const uint16_t* src_bf16, int rows, int cols, void* nibbles,
                       uint16_t* scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0, "draft::quantize_int4_g64: cols must be % 128");
    require_aligned16(src_bf16, "draft::quantize_int4_g64: src_bf16 must be 16B-aligned");
    require_aligned16(nibbles, "draft::quantize_int4_g64: nibbles must be 16B-aligned");
    SEPPIA_CHECK(scales_f16 != nullptr, "draft::quantize_int4_g64: null scales_f16");
    const std::size_t total_pairs = std::size_t(rows) * static_cast<std::size_t>(cols / 128);
    const unsigned blocks = static_cast<unsigned>((total_pairs + 15) / 16);
    quantize_int4_g64_kernel<<<blocks, 256, 0, stream>>>(
        src_bf16, rows, cols, static_cast<uint32_t*>(nibbles), scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_int4_g64_at(const uint16_t* src_bf16, int dst_row, int count, int cols,
                          const Int4Matrix& dst, Stream stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(dst_row >= 0 && dst_row + count <= dst.rows && cols == dst.cols,
                 "draft::quantize_int4_g64_at: bad slice");
    auto* nib = static_cast<uint8_t*>(dst.nibbles) + std::size_t(dst_row) * (cols / 2);
    auto* sc = dst.scales_f16 + std::size_t(dst_row) * (cols / k_int4_group);
    quantize_int4_g64(src_bf16, count, cols, nib, sc, stream);
}

void dequant_int4_g64_rows(const Int4Matrix& w, int row0, int count, uint16_t* dst_bf16,
                           Stream stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(row0 >= 0 && row0 + count <= w.rows && (w.cols % 128) == 0,
                 "draft::dequant_int4_g64_rows: bad slice");
    require_aligned16(w.nibbles, "draft::dequant_int4_g64_rows: nibbles must be 16B-aligned");
    require_aligned16(dst_bf16, "draft::dequant_int4_g64_rows: dst_bf16 must be 16B-aligned");
    SEPPIA_CHECK(w.scales_f16 != nullptr, "draft::dequant_int4_g64_rows: null scales_f16");
    const std::size_t total_pairs = std::size_t(count) * static_cast<std::size_t>(w.cols / 128);
    const unsigned blocks = static_cast<unsigned>((total_pairs + 15) / 16);
    dequant_int4_g64_rows_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const uint32_t*>(w.nibbles), w.scales_f16, row0, count, w.cols, dst_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_int4_g64(const uint16_t* x_bf16, const Int4Matrix& w, float* out_f32, int x_inputs,
                   Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(w.rows > 0 && (w.rows % 16) == 0 && (w.cols % 128) == 0,
                 "draft::gemv_int4_g64: bad matrix shape");
    SEPPIA_CHECK(x_inputs == 1 || (x_inputs == 3 && (w.rows % 48) == 0),
                 "draft::gemv_int4_g64: unsupported x_inputs");
    require_aligned16(x_bf16, "draft::gemv_int4_g64: x_bf16 must be 16B-aligned");
    require_aligned16(w.nibbles, "draft::gemv_int4_g64: nibbles must be 16B-aligned");
    SEPPIA_CHECK(w.scales_f16 != nullptr && out_f32 != nullptr, "draft::gemv_int4_g64: null ptr");
    const dim3 grid(static_cast<unsigned>(w.rows / 16));
    const auto* nib = static_cast<const uint8_t*>(w.nibbles);
    if (w.cols == 2304 && x_inputs == 1) {
        launch_pdl(gemv_int4_g64_kernel<2304, 6, 1>, grid, dim3(192), stream, enable_pdl, x_bf16,
                   nib, w.scales_f16, w.rows, out_f32);
    } else if (w.cols == 2304 && x_inputs == 3) {
        launch_pdl(gemv_int4_g64_kernel<2304, 6, 3>, grid, dim3(192), stream, enable_pdl, x_bf16,
                   nib, w.scales_f16, w.rows, out_f32);
    } else if (w.cols == 3072 && x_inputs == 1) {
        launch_pdl(gemv_int4_g64_kernel<3072, 8, 1>, grid, dim3(256), stream, enable_pdl, x_bf16,
                   nib, w.scales_f16, w.rows, out_f32);
    } else if (w.cols == 9216 && x_inputs == 1) {
        launch_pdl(gemv_int4_g64_kernel<9216, 12, 1>, grid, dim3(384), stream, enable_pdl, x_bf16,
                   nib, w.scales_f16, w.rows, out_f32);
    } else {
        SEPPIA_CHECK(false, "draft::gemv_int4_g64: unsupported K dimension");
    }
}

void gemv_int4_g64_silu(const uint16_t* x_bf16, const Int4Matrix& gate_up, uint16_t* act_bf16,
                        Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(gate_up.rows > 0 && (gate_up.rows % 32) == 0 && gate_up.cols == k_hidden,
                 "draft::gemv_int4_g64_silu: bad gate_up shape");
    require_aligned16(x_bf16, "draft::gemv_int4_g64_silu: x_bf16 must be 16B-aligned");
    require_aligned16(gate_up.nibbles, "draft::gemv_int4_g64_silu: nibbles must be 16B-aligned");
    SEPPIA_CHECK(gate_up.scales_f16 != nullptr && act_bf16 != nullptr,
                 "draft::gemv_int4_g64_silu: null ptr");
    const int inter = gate_up.rows / 2;
    launch_pdl(gemv_int4_g64_silu_kernel<k_hidden, 6>, dim3(static_cast<unsigned>(inter / 16)),
               dim3(192), stream, enable_pdl, x_bf16, static_cast<const uint8_t*>(gate_up.nibbles),
               gate_up.scales_f16, inter, act_bf16);
}

void gemv_int4_g64_m7(const uint16_t* x_bf16, const Int4Matrix& w, const int32_t* active_rows_dev,
                      int out_stride_cols, float* out_f32, Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(w.rows > 0 && (w.rows % 16) == 0 && w.cols == k_hidden &&
                     out_stride_cols > 0 && out_stride_cols <= w.rows,
                 "draft::gemv_int4_g64_m7: bad matrix shape");
    require_aligned16(x_bf16, "draft::gemv_int4_g64_m7: x_bf16 must be 16B-aligned");
    require_aligned16(w.nibbles, "draft::gemv_int4_g64_m7: nibbles must be 16B-aligned");
    SEPPIA_CHECK(w.scales_f16 != nullptr && out_f32 != nullptr, "draft::gemv_int4_g64_m7: null ptr");
    launch_pdl(gemv_int4_g64_m7_kernel<k_hidden, 6>, dim3(static_cast<unsigned>(w.rows / 16)),
               dim3(192), stream, enable_pdl, x_bf16, static_cast<const uint8_t*>(w.nibbles),
               w.scales_f16, active_rows_dev, out_stride_cols, out_stride_cols, out_f32);
}

}  // namespace seppia::kernels::draft
