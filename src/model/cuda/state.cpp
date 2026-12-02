#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "model/cuda/data.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace seppia::model {
namespace {

constexpr std::size_t k_ckpt_align = 256;

struct CheckpointPart {
    void* ptr = nullptr;
    std::size_t bytes = 0;
};

std::array<CheckpointPart, 7> checkpoint_parts(const State& st) noexcept {
    constexpr std::size_t k_ring_bytes =
        static_cast<std::size_t>(arch::k_sliding_visits) * k_window * k_kv_dim * sizeof(uint16_t);
    constexpr std::size_t k_pos_bytes =
        static_cast<std::size_t>(arch::k_sliding_visits) * k_window * sizeof(int64_t);
    constexpr std::size_t k_conv_kv_bytes =
        static_cast<std::size_t>(arch::k_visits) * (k_conv_k - 1) * k_kv_dim * sizeof(float);
    constexpr std::size_t k_conv_h_bytes =
        static_cast<std::size_t>(arch::k_visits) * (k_conv_k - 1) * k_hidden * sizeof(float);
    return {{
        {st.k_ring, k_ring_bytes},
        {st.v_ring, k_ring_bytes},
        {st.ring_pos, k_pos_bytes},
        {st.conv_k, k_conv_kv_bytes},
        {st.conv_v, k_conv_kv_bytes},
        {st.conv_attn, k_conv_h_bytes},
        {st.conv_mlp, k_conv_h_bytes},
    }};
}

}  // namespace

kernels::control::StatePtrs State::control_ptrs() const noexcept {
    kernels::control::StatePtrs p{};
    p.conv[0] = conv_k;
    p.conv[1] = conv_v;
    p.conv[2] = conv_attn;
    p.conv[3] = conv_mlp;
    p.k_ring = k_ring;
    p.v_ring = v_ring;
    p.ring_pos = ring_pos;
    return p;
}

kv::CacheView State::kv_cache_view() const noexcept {
    kv::CacheView view{};
    for (int i = 0; i < arch::k_full_visits; ++i) {
        view.k[i] = k_full[static_cast<std::size_t>(i)];
        view.v[i] = v_full[static_cast<std::size_t>(i)];
        view.aux[i] = aux_full[static_cast<std::size_t>(i)];
    }
    view.capacity_tokens = max_ctx_tokens;
    view.format = kv_format;
    return view;
}

void State::map_ctx(int fitted_ctx_tokens, Stream stream) {
    SEPPIA_CHECK(fitted_ctx_tokens >= 16 && fitted_ctx_tokens <= cap_ctx_tokens,
                 "State::map_ctx: fitted_ctx_tokens out of [16, cap_ctx_tokens]");
    const std::size_t kb = kv::k_bytes(kv_format, fitted_ctx_tokens);
    const std::size_t vb = kv::v_bytes(kv_format, fitted_ctx_tokens);
    const std::size_t ab = kv::aux_bytes(kv_format, fitted_ctx_tokens);

    for (int i = 0; i < arch::k_full_visits; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        const std::size_t prev_k = k_heaps[idx].mapped_bytes();
        const std::size_t prev_v = v_heaps[idx].mapped_bytes();
        k_heaps[idx].grow(kb);
        v_heaps[idx].grow(vb);
        if (k_heaps[idx].mapped_bytes() > prev_k) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(k_full[idx]) + prev_k, 0,
                                       k_heaps[idx].mapped_bytes() - prev_k, stream));
        }
        if (v_heaps[idx].mapped_bytes() > prev_v) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(v_full[idx]) + prev_v, 0,
                                       v_heaps[idx].mapped_bytes() - prev_v, stream));
        }
        if (ab > 0) {
            const std::size_t prev_a = aux_heaps[idx].mapped_bytes();
            aux_heaps[idx].grow(ab);
            if (aux_heaps[idx].mapped_bytes() > prev_a) {
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(aux_full[idx]) + prev_a, 0,
                                           aux_heaps[idx].mapped_bytes() - prev_a, stream));
            }
        }
    }
    max_ctx_tokens = fitted_ctx_tokens;
}

std::size_t State::checkpoint_bytes() const noexcept {
    std::size_t total = 0;
    for (const CheckpointPart& part : checkpoint_parts(*this)) {
        total += math::align_up(part.bytes, k_ckpt_align);
    }
    return total;
}

std::size_t State::full_rows_bytes(int tokens) const {
    if (tokens < 0 || tokens > max_ctx_tokens) {
        throw std::invalid_argument("full_rows_bytes: tokens " + std::to_string(tokens) +
                                    " outside [0, " + std::to_string(max_ctx_tokens) + "]");
    }
    return kv::total_bytes(kv_format, tokens);
}

void State::save_checkpoint(void* dst_dev, Stream stream) const {
    SEPPIA_CHECK(dst_dev != nullptr, "State::save_checkpoint: null dst");
    auto* p = static_cast<std::byte*>(dst_dev);
    for (const CheckpointPart& part : checkpoint_parts(*this)) {
        CUDA_CHECK(cudaMemcpyAsync(p, part.ptr, part.bytes, cudaMemcpyDeviceToDevice, stream));
        p += math::align_up(part.bytes, k_ckpt_align);
    }
}

void State::restore_checkpoint(const void* src_dev, Stream stream) {
    SEPPIA_CHECK(src_dev != nullptr, "State::restore_checkpoint: null src");
    const auto* p = static_cast<const std::byte*>(src_dev);
    for (const CheckpointPart& part : checkpoint_parts(*this)) {
        CUDA_CHECK(cudaMemcpyAsync(part.ptr, p, part.bytes, cudaMemcpyDeviceToDevice, stream));
        p += math::align_up(part.bytes, k_ckpt_align);
    }
}

std::vector<ConstDeviceSpan> State::park_read_spans(const void* ckpt_dev, int tokens) const {
    SEPPIA_CHECK(ckpt_dev != nullptr, "park_read_spans: null checkpoint");
    if (tokens < 0 || tokens > max_ctx_tokens) {
        throw std::invalid_argument("park_read_spans: tokens out of range");
    }
    std::vector<ConstDeviceSpan> spans;
    spans.reserve(1 + static_cast<std::size_t>(arch::k_full_visits) * 3);
    spans.emplace_back(ckpt_dev, checkpoint_bytes(), 0, 1);
    if (tokens > 0) {
        const std::size_t kb = kv::k_bytes(kv_format, tokens);
        const std::size_t vb = kv::v_bytes(kv_format, tokens);
        const std::size_t ab = kv::aux_bytes(kv_format, tokens);
        for (int i = 0; i < arch::k_full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            spans.emplace_back(k_full[idx], kb, 0, 1);
            spans.emplace_back(v_full[idx], vb, 0, 1);
            if (ab > 0) spans.emplace_back(aux_full[idx], ab, 0, 1);
        }
    }
    return spans;
}

std::vector<DeviceSpan> State::park_write_spans(void* ckpt_dev, int tokens) {
    SEPPIA_CHECK(ckpt_dev != nullptr, "park_write_spans: null checkpoint");
    if (tokens < 0 || tokens > max_ctx_tokens) {
        throw std::invalid_argument("park_write_spans: tokens out of range");
    }
    std::vector<DeviceSpan> spans;
    spans.reserve(1 + static_cast<std::size_t>(arch::k_full_visits) * 3);
    spans.emplace_back(ckpt_dev, checkpoint_bytes(), 0, 1);
    if (tokens > 0) {
        const std::size_t kb = kv::k_bytes(kv_format, tokens);
        const std::size_t vb = kv::v_bytes(kv_format, tokens);
        const std::size_t ab = kv::aux_bytes(kv_format, tokens);
        for (int i = 0; i < arch::k_full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            spans.emplace_back(k_full[idx], kb, 0, 1);
            spans.emplace_back(v_full[idx], vb, 0, 1);
            if (ab > 0) spans.emplace_back(aux_full[idx], ab, 0, 1);
        }
    }
    return spans;
}

std::unique_ptr<State> make_state(int cap_ctx_tokens, kv::Format kv_format, Stream stream) {
    if (cap_ctx_tokens < 16 || cap_ctx_tokens > (1 << 30)) {
        throw std::invalid_argument("make_state: cap_ctx_tokens must be in 16..2^30");
    }
#ifdef NDEBUG
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 0));
#endif
    auto st = std::make_unique<State>();
    st->cap_ctx_tokens = cap_ctx_tokens;
    st->max_ctx_tokens = 0;
    st->kv_format = kv_format;
    st->length = 0;

    constexpr std::size_t k_ring_bytes =
        static_cast<std::size_t>(arch::k_sliding_visits) * k_window * k_kv_dim * sizeof(uint16_t);
    constexpr std::size_t k_pos_bytes =
        static_cast<std::size_t>(arch::k_sliding_visits) * k_window * sizeof(int64_t);
    constexpr std::size_t k_conv_kv_bytes =
        static_cast<std::size_t>(arch::k_visits) * (k_conv_k - 1) * k_kv_dim * sizeof(float);
    constexpr std::size_t k_conv_h_bytes =
        static_cast<std::size_t>(arch::k_visits) * (k_conv_k - 1) * k_hidden * sizeof(float);

    const std::size_t fixed_total =
        math::align_up(k_ring_bytes, 256) * 2 + math::align_up(k_pos_bytes, 256) +
        math::align_up(k_conv_kv_bytes, 256) * 2 + math::align_up(k_conv_h_bytes, 256) * 2;
    st->fixed_heap.reserve(fixed_total);

    st->k_ring = static_cast<uint16_t*>(st->fixed_heap.alloc(k_ring_bytes, 256));
    st->v_ring = static_cast<uint16_t*>(st->fixed_heap.alloc(k_ring_bytes, 256));
    st->ring_pos = static_cast<int64_t*>(st->fixed_heap.alloc(k_pos_bytes, 256));
    st->conv_k = static_cast<float*>(st->fixed_heap.alloc(k_conv_kv_bytes, 256));
    st->conv_v = static_cast<float*>(st->fixed_heap.alloc(k_conv_kv_bytes, 256));
    st->conv_attn = static_cast<float*>(st->fixed_heap.alloc(k_conv_h_bytes, 256));
    st->conv_mlp = static_cast<float*>(st->fixed_heap.alloc(k_conv_h_bytes, 256));

    CUDA_CHECK(cudaMemsetAsync(st->k_ring, 0, k_ring_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(st->v_ring, 0, k_ring_bytes, stream));
    reset_state(*st, stream);

    const std::size_t k_cap_bytes = kv::k_bytes(kv_format, cap_ctx_tokens);
    const std::size_t v_cap_bytes = kv::v_bytes(kv_format, cap_ctx_tokens);
    const std::size_t aux_cap_bytes = kv::aux_bytes(kv_format, cap_ctx_tokens);
    for (int i = 0; i < arch::k_full_visits; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        st->k_heaps[idx].reserve(k_cap_bytes);
        st->k_full[idx] = st->k_heaps[idx].reserve_slice(k_cap_bytes, 256);
        st->v_heaps[idx].reserve(v_cap_bytes);
        st->v_full[idx] = st->v_heaps[idx].reserve_slice(v_cap_bytes, 256);
        if (aux_cap_bytes > 0) {
            st->aux_heaps[idx].reserve(aux_cap_bytes);
            st->aux_full[idx] = st->aux_heaps[idx].reserve_slice(aux_cap_bytes, 256);
        }
    }
    return st;
}

void reset_state(State& state, Stream stream) {
    constexpr std::size_t k_pos_bytes =
        static_cast<std::size_t>(arch::k_sliding_visits) * k_window * sizeof(int64_t);
    constexpr std::size_t k_conv_kv_bytes =
        static_cast<std::size_t>(arch::k_visits) * (k_conv_k - 1) * k_kv_dim * sizeof(float);
    constexpr std::size_t k_conv_h_bytes =
        static_cast<std::size_t>(arch::k_visits) * (k_conv_k - 1) * k_hidden * sizeof(float);

    CUDA_CHECK(cudaMemsetAsync(state.ring_pos, 0xFF, k_pos_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(state.conv_k, 0, k_conv_kv_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(state.conv_v, 0, k_conv_kv_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(state.conv_attn, 0, k_conv_h_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(state.conv_mlp, 0, k_conv_h_bytes, stream));
    state.length = 0;
}

}  // namespace seppia::model
