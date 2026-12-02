#include "engine/cuda/validate.h"

#include "core/cuda/check.h"
#include "engine/host/options.h"
#include "model/cuda/data.h"
#include "model/cuda/runtime.h"
#include "seppia/arch.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace seppia::validate {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{512} << 20;
constexpr int k_min_fitted_ctx_tokens = 16;

}  // namespace

LogitsSession::LogitsSession(const Options& options) {
    CUDA_CHECK(cudaSetDevice(options.device_index));

    const gpu::Facts facts = gpu::read(options.device_index);
    const ResolvedOptions resolved = resolve_options(options, facts);

#ifdef NDEBUG
    (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

    edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr);

    model::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.facts = facts;
    cfg.profile = resolved.profile;
    cfg.policy = resolved.weight_policy;
    cfg.max_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.cap_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    cfg.use_pruned_unembed = false;
    cfg.enable_spec = false;

    runtime_ = std::make_unique<model::Runtime>(cfg, std::move(edit_plan));

    int fitted_ctx = resolved.profile.ctx.tokens;
    if (resolved.profile.ctx.mode == gpu::CtxMode::auto_fit) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        fitted_ctx = gpu::fit_ctx(free_bytes, k_auto_fit_margin_bytes,
                                  resolved.profile.precision.kv, resolved.profile.ctx.tokens);
        if (fitted_ctx < k_min_fitted_ctx_tokens) {
            throw std::runtime_error(
                "validate::LogitsSession: insufficient free VRAM to fit minimum context");
        }
    }
    runtime_->finalize_ctx_and_graphs(fitted_ctx);
}

LogitsSession::~LogitsSession() noexcept {
    if (runtime_) cuda::drain_teardown(runtime_->stream());
}

std::vector<float> LogitsSession::prefill_logits(std::span<const int32_t> ids) {
    if (ids.empty()) {
        throw std::invalid_argument("validate::LogitsSession::prefill_logits: empty prompt");
    }
    if (static_cast<int>(ids.size()) > runtime_->max_ctx_tokens()) {
        throw std::invalid_argument(
            "validate::LogitsSession::prefill_logits: prompt exceeds max_ctx_tokens");
    }
    runtime_->reset_state();
    const model::PrefillRequest req{
        .tokens = ids,
        .images = {},
        .start_pos = 0,
        .record_taps = false,
        .cancel = {},
    };
    const model::PrefillResult res = runtime_->prefill(req, nullptr);
    std::vector<float> out(static_cast<std::size_t>(arch::k_vocab_unpadded));
    runtime_->copy_logits_to_host(res.last_logits_dev, out);
    return out;
}

std::vector<float> LogitsSession::decode_logits(int32_t token, int pos) {
    if (pos < 0 || pos >= runtime_->max_ctx_tokens()) {
        throw std::invalid_argument("validate::LogitsSession::decode_logits: pos out of range");
    }
    const float* logits_dev = runtime_->decode_logits(token, pos);
    std::vector<float> out(static_cast<std::size_t>(arch::k_vocab_unpadded));
    runtime_->copy_logits_to_host(logits_dev, out);
    return out;
}

}  // namespace seppia::validate
