#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL)
#error "down_120a.cu must be compiled with sm_120a"
#endif

#include "core/cuda/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

template <int k_fmt>
void launch_down_120a(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                      const weights::Expert& expert, const float* conv_w, float* conv_state,
                      float* out, float* conv_hist, const Workspace& ws, bool use_split,
                      bool evict_first, bool enable_pdl, Stream stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;
    auto launch_evict = [&](auto evict_c) {
        constexpr l2::Evict k_evict = decltype(evict_c)::value;
        if (!use_split) {
            CUDA_CHECK(pdl_launch(moe_down_fused_fast_kernel<k_fmt, k_evict, true>,
                                  dim3(k_down_tiles), dim3(k_down_warps * 32), 0, stream,
                                  enable_pdl, act, idx, wts, w, sc, wf, m, conv_w, conv_state,
                                  out, conv_hist));
            return;
        }
        const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
        const bool loop = gy < m * k_topk;
        auto fn = loop ? moe_down_split_fast_kernel<k_fmt, true, k_evict, true>
                       : moe_down_split_fast_kernel<k_fmt, false, k_evict, true>;
        CUDA_CHECK(pdl_launch(fn, dim3(k_down_tiles, gy), dim3(k_split_warps * 32), 0, stream,
                              false, act, idx, wts, w, sc, wf, m, conv_w, conv_state, out,
                              conv_hist, static_cast<uint16_t*>(ws.scratch), ws.counters));
    };
    if (evict_first) launch_evict(std::integral_constant<l2::Evict, l2::Evict::first>{});
    else launch_evict(std::integral_constant<l2::Evict, l2::Evict::none>{});
}

}  // namespace

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const Workspace& ws, bool use_split,
               bool evict_first, bool enable_pdl, Stream stream) {
    if (expert.w2_format == weights::ExpertFormat::nvfp4) {
        launch_down_120a<0>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                            conv_hist_f32, ws, use_split, evict_first, enable_pdl, stream);
    } else {
        launch_down_120a<1>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                            conv_hist_f32, ws, use_split, evict_first, enable_pdl, stream);
    }
}

}  // namespace seppia::kernels::moe::detail
