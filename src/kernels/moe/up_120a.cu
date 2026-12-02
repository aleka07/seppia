#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL)
#error "up_120a.cu must be compiled with sm_120a"
#endif

#include "core/cuda/check.h"
#include "kernels/moe/moe_device.cuh"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

template <int k_fmt, bool k_split, bool k_loop>
void launch_up_120a(const uint16_t* x, int m, const int32_t* idx, const weights::Expert& expert,
                    uint16_t* out, dim3 grid, bool evict_first, bool enable_pdl, Stream stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = k_fmt == 0 ? expert.w13_factor : nullptr;
    if (evict_first) {
        CUDA_CHECK(pdl_launch(moe_up_fast_kernel<k_fmt, k_split, k_loop, l2::Evict::first, true>,
                              grid, dim3(k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws,
                              wf, m, out));
    } else {
        CUDA_CHECK(pdl_launch(moe_up_fast_kernel<k_fmt, k_split, k_loop, l2::Evict::none, true>,
                              grid, dim3(k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws,
                              wf, m, out));
    }
}

}  // namespace

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
             uint16_t* out_bf16, dim3 grid, bool split, bool loop, bool evict_first,
             bool enable_pdl, Stream stream) {
    auto dispatch = [&](auto fmt_c) {
        constexpr int k_fmt = decltype(fmt_c)::value;
        if (split) {
            if (loop) launch_up_120a<k_fmt, true, true>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
            else launch_up_120a<k_fmt, true, false>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
        } else {
            if (loop) launch_up_120a<k_fmt, false, true>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
            else launch_up_120a<k_fmt, false, false>(x_bf16, m, idx, expert, out_bf16, grid, evict_first, enable_pdl, stream);
        }
    };
    if (expert.w13_format == weights::ExpertFormat::nvfp4) {
        dispatch(std::integral_constant<int, 0>{});
    } else {
        dispatch(std::integral_constant<int, 1>{});
    }
}

}  // namespace seppia::kernels::moe::detail
