#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/control/control.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace seppia::kernels::control {
namespace {

constexpr int k_threads = 256;
constexpr int k_row_vec = k_conv_row_floats / 4;
constexpr int k_conv_vecs = arch::k_visits * k_row_vec;
constexpr int k_ring_vec = (k_kv_dim * 2) / 16;

struct ConvAt {
    int t;
    int v;
    int c;
    int cols;
};

__device__ __forceinline__ ConvAt conv_at(int q) {
    const int v = q / k_row_vec;
    const int c = q % k_row_vec;
    constexpr int k_k4 = k_kv_dim / 4;
    constexpr int k_h4 = arch::k_hidden / 4;
    if (c < k_k4) return {0, v, c, k_k4};
    if (c < 2 * k_k4) return {1, v, c - k_k4, k_k4};
    if (c < 2 * k_k4 + k_h4) return {2, v, c - 2 * k_k4, k_h4};
    return {3, v, c - 2 * k_k4 - k_h4, k_h4};
}

template <class Ptr>
__device__ __forceinline__ Ptr pick4(Ptr const (&p)[4], int t) {
    return t == 0 ? p[0] : (t == 1 ? p[1] : (t == 2 ? p[2] : p[3]));
}

__device__ __forceinline__ float4* conv_row(float* const (&conv)[4], const ConvAt& a, int row) {
    return reinterpret_cast<float4*>(pick4(conv, a.t)) +
           (static_cast<std::size_t>(a.v) * 3 + row) * a.cols + a.c;
}

__device__ __forceinline__ uint4* ring_row(uint16_t* ring, int r, int slot) {
    return reinterpret_cast<uint4*>(
        ring + (static_cast<std::size_t>(r) * k_sliding_window + slot) * k_kv_dim);
}

unsigned blocks_for(int64_t items) noexcept {
    return static_cast<unsigned>((items + k_threads - 1) / k_threads);
}

bool is_aligned(const void* ptr, std::size_t align_bytes) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (align_bytes - 1u)) == 0u;
}

struct StepInputs {
    int64_t tokens[k_max_decode_rows];
    int64_t pos;
    int m;
};

struct HistPtrs {
    const float* p[4];
};

__global__ void __launch_bounds__(k_threads)
f32_to_bf16_rows_kernel(const float* __restrict__ src, int rows, int cols,
                        uint16_t* __restrict__ dst, int64_t dst_stride) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(rows) * cols) return;
    const int64_t r = i / cols;
    const int64_t c = i % cols;
    dst[r * dst_stride + c] = f32_to_bf16_bits(src[i]);
}

__global__ void __launch_bounds__(k_threads)
f32_to_bf16_rows_vec4_kernel(const float4* __restrict__ src, int cols4,
                             uint2* __restrict__ dst, int64_t dst_stride4) {
    const int c4 = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c4 >= cols4) return;
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const float4 v = __ldg(src + r * cols4 + c4);
    dst[r * dst_stride4 + c4] = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__global__ void __launch_bounds__(k_threads)
copy_taps_bf16_kernel(const uint16_t* __restrict__ src, int rows, int cols,
                      int64_t src_stride, uint16_t* __restrict__ dst,
                      int64_t dst_stride) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(rows) * cols) return;
    const int64_t r = i / cols;
    const int64_t c = i % cols;
    dst[r * dst_stride + c] = src[r * src_stride + c];
}

__global__ void __launch_bounds__(k_threads)
copy_taps_bf16_vec8_kernel(const uint4* __restrict__ src, int cols8, int64_t src_stride8,
                           uint4* __restrict__ dst, int64_t dst_stride8) {
    const int c8 = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c8 >= cols8) return;
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    dst[r * dst_stride8 + c8] = __ldg(src + r * src_stride8 + c8);
}

__global__ void set_step_inputs_kernel(StepInputs in, int64_t* __restrict__ token,
                                       int64_t* __restrict__ pos) {
    const int i = threadIdx.x;
    if (i < in.m) {
        int64_t v = 0;
#pragma unroll
        for (int k = 0; k < k_max_decode_rows; ++k) {
            if (k == i) v = in.tokens[k];
        }
        token[i] = v;
    }
    if (i == 0) *pos = in.pos;
}

__global__ void update_token_slot_kernel(const int32_t* __restrict__ token_src, int slot_index,
                                         int64_t* __restrict__ token) {
    token[slot_index] = static_cast<int64_t>(*token_src);
}

__global__ void __launch_bounds__(k_threads)
chain_advance_kernel(const int32_t* __restrict__ sampled,
                     int64_t* __restrict__ token, int64_t* __restrict__ pos,
                     int position, volatile int32_t* host_token, StatePtrs st,
                     StepUndo undo) {
    const int i = blockIdx.x * k_threads + threadIdx.x;
    if (i == 0) {
        const int32_t t = *sampled;
        *token = static_cast<int64_t>(t);
        *pos = static_cast<int64_t>(position);
        if (host_token != nullptr) *host_token = t;
    }
    const int slot = position % k_sliding_window;
    if (i < k_conv_vecs) {
        const ConvAt a = conv_at(i);
        reinterpret_cast<float4*>(undo.conv)[i] = *conv_row(st.conv, a, 0);
        return;
    }
    int j = i - k_conv_vecs;
    if (j < arch::k_sliding_visits * 2 * k_ring_vec) {
        const int r = j / (2 * k_ring_vec);
        const int k = j % (2 * k_ring_vec);
        if (k < k_ring_vec) {
            reinterpret_cast<uint4*>(undo.k)[r * k_ring_vec + k] = ring_row(st.k_ring, r, slot)[k];
        } else {
            reinterpret_cast<uint4*>(undo.v)[r * k_ring_vec + k - k_ring_vec] =
                ring_row(st.v_ring, r, slot)[k - k_ring_vec];
        }
        return;
    }
    j -= arch::k_sliding_visits * 2 * k_ring_vec;
    if (j < arch::k_sliding_visits) {
        undo.pos[j] = st.ring_pos[static_cast<std::size_t>(j) * k_sliding_window + slot];
    }
}

__global__ void __launch_bounds__(k_threads)
chain_undo_kernel(StatePtrs st, StepUndo undo, int position) {
    const int i = blockIdx.x * k_threads + threadIdx.x;
    const int slot = position % k_sliding_window;
    if (i < k_conv_vecs) {
        const ConvAt a = conv_at(i);
        float4* r0 = conv_row(st.conv, a, 0);
        float4* r1 = conv_row(st.conv, a, 1);
        float4* r2 = conv_row(st.conv, a, 2);
        const float4 x0 = *r0;
        const float4 x1 = *r1;
        *r2 = x1;
        *r1 = x0;
        *r0 = reinterpret_cast<const float4*>(undo.conv)[i];
        return;
    }
    int j = i - k_conv_vecs;
    if (j < arch::k_sliding_visits * 2 * k_ring_vec) {
        const int r = j / (2 * k_ring_vec);
        const int k = j % (2 * k_ring_vec);
        if (k < k_ring_vec) {
            ring_row(st.k_ring, r, slot)[k] =
                reinterpret_cast<const uint4*>(undo.k)[r * k_ring_vec + k];
        } else {
            ring_row(st.v_ring, r, slot)[k - k_ring_vec] =
                reinterpret_cast<const uint4*>(undo.v)[r * k_ring_vec + k - k_ring_vec];
        }
        return;
    }
    j -= arch::k_sliding_visits * 2 * k_ring_vec;
    if (j < arch::k_sliding_visits) {
        st.ring_pos[static_cast<std::size_t>(j) * k_sliding_window + slot] = undo.pos[j];
    }
}

__global__ void __launch_bounds__(k_threads)
verify_save_kernel(StatePtrs st, VerifyBackup bk,
                   const int64_t* __restrict__ pos_dev, int pos_host, int m) {
    const int i = blockIdx.x * k_threads + threadIdx.x;
    if (i < 2 * k_conv_vecs) {
        const int row = 1 + i / k_conv_vecs;
        const ConvAt a = conv_at(i % k_conv_vecs);
        *conv_row(bk.conv, a, row) = *conv_row(st.conv, a, row);
        return;
    }
    const int p = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos_host;
    int j = i - 2 * k_conv_vecs;
    const int per_ring = m * 2 * k_ring_vec;
    if (j < arch::k_sliding_visits * per_ring) {
        const int r = j / per_ring;
        const int k = j % per_ring;
        const int row = k / (2 * k_ring_vec);
        const int c = k % (2 * k_ring_vec);
        const int slot = (p + row) % k_sliding_window;
        const std::size_t b = (static_cast<std::size_t>(r) * k_max_decode_rows + row) * k_ring_vec;
        if (c < k_ring_vec) {
            reinterpret_cast<uint4*>(bk.k)[b + c] = ring_row(st.k_ring, r, slot)[c];
        } else {
            reinterpret_cast<uint4*>(bk.v)[b + c - k_ring_vec] =
                ring_row(st.v_ring, r, slot)[c - k_ring_vec];
        }
        return;
    }
    j -= arch::k_sliding_visits * per_ring;
    if (j < arch::k_sliding_visits * m) {
        const int r = j / m;
        const int row = j % m;
        bk.pos[r * k_max_decode_rows + row] =
            st.ring_pos[static_cast<std::size_t>(r) * k_sliding_window + (p + row) % k_sliding_window];
    }
}

__global__ void __launch_bounds__(k_threads)
verify_rollback_kernel(StatePtrs st, VerifyBackup bk, HistPtrs hist,
                       const int64_t* __restrict__ pos_dev, int pos_host,
                       const int32_t* __restrict__ accepted_dev, int commit_host,
                       int m) {
    const int commit = accepted_dev != nullptr ? (*accepted_dev + 1) : commit_host;
    if (commit >= m) return;
    const int i = blockIdx.x * k_threads + threadIdx.x;
    if (i < 3 * k_conv_vecs) {
        const int j = i / k_conv_vecs;
        const int src = commit + j;
        const ConvAt a = conv_at(i % k_conv_vecs);
        const float4 x = src < 3
                             ? *conv_row(bk.conv, a, src)
                             : reinterpret_cast<const float4*>(
                                   pick4(hist.p, a.t))[(static_cast<std::size_t>(a.v) * m + src - 3) * a.cols + a.c];
        *conv_row(st.conv, a, j) = x;
        return;
    }
    const int p = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos_host;
    int j = i - 3 * k_conv_vecs;
    const int per_ring = m * 2 * k_ring_vec;
    if (j < arch::k_sliding_visits * per_ring) {
        const int r = j / per_ring;
        const int k = j % per_ring;
        const int row = k / (2 * k_ring_vec);
        const int c = k % (2 * k_ring_vec);
        if (row < commit) return;
        const int slot = (p + row) % k_sliding_window;
        const std::size_t b = (static_cast<std::size_t>(r) * k_max_decode_rows + row) * k_ring_vec;
        if (c < k_ring_vec) {
            ring_row(st.k_ring, r, slot)[c] = reinterpret_cast<const uint4*>(bk.k)[b + c];
        } else {
            ring_row(st.v_ring, r, slot)[c - k_ring_vec] =
                reinterpret_cast<const uint4*>(bk.v)[b + c - k_ring_vec];
        }
        return;
    }
    j -= arch::k_sliding_visits * per_ring;
    if (j < arch::k_sliding_visits * m) {
        const int r = j / m;
        const int row = j % m;
        if (row >= commit) {
            st.ring_pos[static_cast<std::size_t>(r) * k_sliding_window +
                        (p + row) % k_sliding_window] = bk.pos[r * k_max_decode_rows + row];
        }
    }
}

__device__ __forceinline__ unsigned width_index(const Widths& widths, int m) {
    unsigned idx = 0;
    while (static_cast<int>(idx) < widths.n && widths.w[idx] != m) ++idx;
    return idx;
}

__global__ void verify_select_kernel(const float* __restrict__ conf,
                                     const int32_t* __restrict__ drafts,
                                     const int32_t* __restrict__ count_dev, int max_drafts,
                                     float threshold, Widths widths, int64_t* __restrict__ token,
                                     int32_t* __restrict__ m_out, ConditionalHandle handle) {
    const int avail = count_dev != nullptr ? min(max(*count_dev, 0), max_drafts) : max_drafts;
    const int i = threadIdx.x;
    if (i < max_drafts) token[1 + i] = i < avail ? static_cast<int64_t>(drafts[i]) : 0;
    if (i == 0) {
        int lead = 0;
        if (conf != nullptr) {
            while (lead < avail && conf[lead] > threshold) ++lead;
        } else {
            lead = avail;
        }
        int m = widths.w[widths.n - 1];
        for (int k = widths.n - 1; k >= 0; --k) {
            if (widths.w[k] >= lead + 1) m = widths.w[k];
        }
        *m_out = m;
#if CUDART_VERSION >= 12080
        static_assert(sizeof(ConditionalHandle) == sizeof(cudaGraphConditionalHandle));
        if (handle != 0) {
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(handle),
                                    width_index(widths, m));
        }
#else
        (void)handle;
#endif
    }
}

#if CUDART_VERSION >= 12080
__global__ void width_select_kernel(const int32_t* __restrict__ m, Widths widths,
                                    cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, width_index(widths, *m));
}

__global__ void set_conditional_kernel(const int32_t* __restrict__ value,
                                       cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, static_cast<unsigned>(*value));
}
#endif

__global__ void verify_publish_kernel(const int32_t* __restrict__ m,
                                      const int32_t* __restrict__ accepted,
                                      const int32_t* __restrict__ next,
                                      const int64_t* __restrict__ token,
                                      volatile VerifyRecord* rec) {
    const int i = threadIdx.x;
    if (i < k_max_draft_tokens) rec->drafts[i] = static_cast<int32_t>(token[1 + i]);
    if (i == 0) {
        rec->m = *m;
        rec->accepted = *accepted;
        if (next != nullptr) rec->next = *next;
    }
}

const StatePtrs& checked_state(const StatePtrs& st) {
    for (float* c : st.conv) SEPPIA_CHECK(c != nullptr, "control: null conv state");
    SEPPIA_CHECK(st.k_ring != nullptr && st.v_ring != nullptr && st.ring_pos != nullptr,
                 "control: null sliding ring");
    return st;
}

}  // namespace

void f32_to_bf16_rows(const float* src, int rows, int cols, uint16_t* dst_bf16,
                      int64_t dst_stride_elems, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0 && dst_stride_elems >= cols,
                 "control::f32_to_bf16_rows: invalid dimensions");
    const int64_t n = static_cast<int64_t>(rows) * cols;
    if (n == 0) return;
    SEPPIA_CHECK(src != nullptr && dst_bf16 != nullptr, "control::f32_to_bf16_rows: null pointer");
    if ((cols & 3) == 0 && (dst_stride_elems & 3) == 0 &&
        is_aligned(src, 16) && is_aligned(dst_bf16, 8)) {
        const int cols4 = cols >> 2;
        const dim3 grid(blocks_for(cols4), static_cast<unsigned>(rows));
        f32_to_bf16_rows_vec4_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const float4*>(src), cols4, reinterpret_cast<uint2*>(dst_bf16),
            dst_stride_elems >> 2);
    } else {
        f32_to_bf16_rows_kernel<<<blocks_for(n), k_threads, 0, stream>>>(src, rows, cols, dst_bf16,
                                                                         dst_stride_elems);
    }
    CUDA_CHECK(cudaGetLastError());
}

void copy_taps_bf16(const uint16_t* src_bf16, int rows, int cols, int64_t src_stride_elems,
                    uint16_t* dst_bf16, int64_t dst_stride_elems, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0 && src_stride_elems >= cols && dst_stride_elems >= cols,
                 "control::copy_taps_bf16: invalid dimensions");
    const int64_t n = static_cast<int64_t>(rows) * cols;
    if (n == 0) return;
    SEPPIA_CHECK(src_bf16 != nullptr && dst_bf16 != nullptr,
                 "control::copy_taps_bf16: null pointer");
    if ((cols & 7) == 0 && (src_stride_elems & 7) == 0 && (dst_stride_elems & 7) == 0 &&
        is_aligned(src_bf16, 16) && is_aligned(dst_bf16, 16)) {
        const int cols8 = cols >> 3;
        const dim3 grid(blocks_for(cols8), static_cast<unsigned>(rows));
        copy_taps_bf16_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src_bf16), cols8, src_stride_elems >> 3,
            reinterpret_cast<uint4*>(dst_bf16), dst_stride_elems >> 3);
    } else {
        copy_taps_bf16_kernel<<<blocks_for(n), k_threads, 0, stream>>>(
            src_bf16, rows, cols, src_stride_elems, dst_bf16, dst_stride_elems);
    }
    CUDA_CHECK(cudaGetLastError());
}

void set_step_inputs(const int32_t* tokens_host, int m, int position, int64_t* token_dev,
                     int64_t* pos_dev, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_rows, "control::set_step_inputs: m out of range");
    SEPPIA_CHECK(tokens_host != nullptr && token_dev != nullptr && pos_dev != nullptr,
                 "control::set_step_inputs: null pointer");
    StepInputs in{};
    for (int i = 0; i < m; ++i) in.tokens[i] = static_cast<int64_t>(tokens_host[i]);
    in.pos = static_cast<int64_t>(position);
    in.m = m;
    set_step_inputs_kernel<<<1, 32, 0, stream>>>(in, token_dev, pos_dev);
    CUDA_CHECK(cudaGetLastError());
}

void update_token_slot(const int32_t* token_src_dev, int slot_index, int64_t* token_dev,
                       Stream stream) {
    SEPPIA_CHECK(slot_index >= 0 && slot_index < k_max_decode_rows,
                 "control::update_token_slot: slot_index out of range");
    SEPPIA_CHECK(token_src_dev != nullptr && token_dev != nullptr,
                 "control::update_token_slot: null pointer");
    update_token_slot_kernel<<<1, 1, 0, stream>>>(token_src_dev, slot_index, token_dev);
    CUDA_CHECK(cudaGetLastError());
}

void chain_advance(const int32_t* sampled_dev, int64_t* token_dev, int64_t* pos_dev, int position,
                   int32_t* host_token_mapped, const StatePtrs& state, const StepUndo& undo,
                   Stream stream) {
    SEPPIA_CHECK(sampled_dev != nullptr && token_dev != nullptr && pos_dev != nullptr &&
                     undo.conv != nullptr && undo.k != nullptr && undo.v != nullptr &&
                     undo.pos != nullptr,
                 "control::chain_advance: null pointer");
    const int64_t items = k_conv_vecs + arch::k_sliding_visits * (2 * k_ring_vec + 1);
    chain_advance_kernel<<<blocks_for(items), k_threads, 0, stream>>>(
        sampled_dev, token_dev, pos_dev, position, host_token_mapped, checked_state(state), undo);
    CUDA_CHECK(cudaGetLastError());
}

void chain_undo(const StatePtrs& state, const StepUndo& undo, int position, Stream stream) {
    SEPPIA_CHECK(undo.conv != nullptr && undo.k != nullptr && undo.v != nullptr &&
                     undo.pos != nullptr,
                 "control::chain_undo: null pointer");
    const int64_t items = k_conv_vecs + arch::k_sliding_visits * (2 * k_ring_vec + 1);
    chain_undo_kernel<<<blocks_for(items), k_threads, 0, stream>>>(checked_state(state), undo,
                                                                   position);
    CUDA_CHECK(cudaGetLastError());
}

void verify_save(const StatePtrs& state, const VerifyBackup& backup, const int64_t* pos_dev,
                 int pos_host, int m, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_rows, "control::verify_save: m out of range");
    for (float* c : backup.conv) SEPPIA_CHECK(c != nullptr, "control::verify_save: null conv");
    SEPPIA_CHECK(backup.k != nullptr && backup.v != nullptr && backup.pos != nullptr,
                 "control::verify_save: null backup ring");
    const int64_t items =
        2LL * k_conv_vecs + static_cast<int64_t>(arch::k_sliding_visits) * m * (2 * k_ring_vec + 1);
    verify_save_kernel<<<blocks_for(items), k_threads, 0, stream>>>(
        checked_state(state), backup, pos_dev, pos_host, m);
    CUDA_CHECK(cudaGetLastError());
}

void verify_rollback(const StatePtrs& state, const VerifyBackup& backup,
                     const float* const hist[4], const int64_t* pos_dev, int pos_host,
                     const int32_t* accepted_dev, int commit_host, int m, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_rows, "control::verify_rollback: m out of range");
    SEPPIA_CHECK(accepted_dev != nullptr || (commit_host >= 1 && commit_host <= m),
                 "control::verify_rollback: commit out of range");
    for (int i = 0; i < 4; ++i) {
        SEPPIA_CHECK(backup.conv[i] != nullptr && hist[i] != nullptr,
                     "control::verify_rollback: null conv/hist");
    }
    SEPPIA_CHECK(backup.k != nullptr && backup.v != nullptr && backup.pos != nullptr,
                 "control::verify_rollback: null backup ring");
    const int64_t items =
        3LL * k_conv_vecs + static_cast<int64_t>(arch::k_sliding_visits) * m * (2 * k_ring_vec + 1);
    const HistPtrs h{{hist[0], hist[1], hist[2], hist[3]}};
    verify_rollback_kernel<<<blocks_for(items), k_threads, 0, stream>>>(
        checked_state(state), backup, h, pos_dev, pos_host, accepted_dev, commit_host, m);
    CUDA_CHECK(cudaGetLastError());
}

void verify_select(const float* conf_dev, const int32_t* drafts_dev, const int32_t* count_dev,
                   int max_draft_tokens, float threshold, const Widths& widths, int64_t* token_dev,
                   int32_t* m_out_dev, ConditionalHandle handle, Stream stream) {
    SEPPIA_CHECK(widths.n >= 1 && widths.n <= 3, "control::verify_select: 1 to 3 widths required");
    SEPPIA_CHECK(max_draft_tokens >= 1 && max_draft_tokens <= k_max_draft_tokens,
                 "control::verify_select: max_draft_tokens out of range");
    SEPPIA_CHECK(drafts_dev != nullptr && token_dev != nullptr && m_out_dev != nullptr,
                 "control::verify_select: null pointer");
#if CUDART_VERSION < 12080
    if (handle != 0) {
        throw std::runtime_error("control::verify_select: CUDA 12.8+ required for conditional handle");
    }
#endif
    verify_select_kernel<<<1, 32, 0, stream>>>(conf_dev, drafts_dev, count_dev, max_draft_tokens,
                                               threshold, widths, token_dev, m_out_dev, handle);
    CUDA_CHECK(cudaGetLastError());
}

void width_select(const int32_t* m_dev, const Widths& widths, ConditionalHandle handle,
                  Stream stream) {
    SEPPIA_CHECK(widths.n >= 1 && widths.n <= 3, "control::width_select: 1 to 3 widths required");
    SEPPIA_CHECK(m_dev != nullptr && handle != 0, "control::width_select: null argument");
#if CUDART_VERSION >= 12080
    width_select_kernel<<<1, 1, 0, stream>>>(m_dev, widths,
                                             static_cast<cudaGraphConditionalHandle>(handle));
    CUDA_CHECK(cudaGetLastError());
#else
    (void)stream;
    throw std::runtime_error("control::width_select: CUDA 12.8+ required for conditional handle");
#endif
}

void set_conditional(const int32_t* value_dev, ConditionalHandle handle, Stream stream) {
    SEPPIA_CHECK(value_dev != nullptr && handle != 0, "control::set_conditional: null argument");
#if CUDART_VERSION >= 12080
    set_conditional_kernel<<<1, 1, 0, stream>>>(value_dev,
                                                static_cast<cudaGraphConditionalHandle>(handle));
    CUDA_CHECK(cudaGetLastError());
#else
    (void)stream;
    throw std::runtime_error("control::set_conditional: CUDA 12.8+ required for conditional handle");
#endif
}

void verify_publish(const int32_t* m_dev, const int32_t* accepted_dev, const int32_t* next_dev,
                    const int64_t* token_dev, VerifyRecord* rec_mapped, Stream stream) {
    SEPPIA_CHECK(m_dev != nullptr && accepted_dev != nullptr && token_dev != nullptr &&
                     rec_mapped != nullptr,
                 "control::verify_publish: null pointer");
    verify_publish_kernel<<<1, 32, 0, stream>>>(m_dev, accepted_dev, next_dev, token_dev,
                                                rec_mapped);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::control
