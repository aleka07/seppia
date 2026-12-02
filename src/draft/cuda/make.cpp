#include "draft/cuda/dspark.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "draft/host/shared.h"
#include "seppia/draft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace seppia::draft {
namespace {

constexpr int k_ngram_search_window = 32768;

class NgramDrafter final : public Drafter {
  public:
    NgramDrafter(const Settings& settings, int max_ctx_tokens, Stream stream)
        : min_n_(std::max(1, settings.ngram_min_tokens)),
          max_n_(std::max(min_n_, settings.ngram_max_tokens)),
          max_tokens_(std::clamp(settings.max_tokens, 1, kernels::draft::k_gamma)),
          max_ctx_tokens_(std::max(max_ctx_tokens, 16)),
          tokens_dev_(static_cast<std::size_t>(max_tokens_) * sizeof(int32_t)),
          count_dev_(sizeof(int32_t)),
          upload_done_(cuda::Event::create(cudaEventDisableTiming)),
          last_stream_(stream) {
        const std::size_t stage_bytes = static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t);
        stage_pinned_ = cuda::try_pin(stage_bytes);
        if (!stage_pinned_.has_value()) {
            stage_fallback_.resize(static_cast<std::size_t>(max_tokens_ + 1), 0);
            perf::state().note("ngram_pageable_stage",
                               "host RAM tight; ngram staging fell back to pageable RAM");
        }
        tokens_dev_.zero_async(stream);
        count_dev_.zero_async(stream);
        history_.reserve(static_cast<std::size_t>(max_ctx_tokens_));
        checkpoint_history_.reserve(static_cast<std::size_t>(max_ctx_tokens_));

        uint64_t fp = math::fnv1a64("seppia.draft.ngram.v1");
        fp = math::hash_combine(fp, static_cast<uint64_t>(Kind::ngram));
        fp = math::hash_combine(fp, static_cast<uint64_t>(min_n_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(max_n_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
        fingerprint_hash_ = fp;
    }

    ~NgramDrafter() noexcept override {
        if (upload_inflight_) upload_done_.sync_noexcept();
        cuda::drain_teardown(last_stream_);
    }

    Kind kind() const noexcept override { return Kind::ngram; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }

    Proposal proposal_buffers() const noexcept override { return make_proposal(-1); }

    void reset(Stream stream) override {
        last_stream_ = stream;
        history_.clear();
        has_pending_anchor_ = false;
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        (void)taps_bf16_dev;
        last_stream_ = stream;
        SEPPIA_CHECK(start_token_pos >= 0, "draft::ngram::note_prompt: negative start_token_pos");
        if (static_cast<std::size_t>(start_token_pos) < history_.size()) {
            history_.resize(static_cast<std::size_t>(start_token_pos));
        }
        for (int32_t id : tokens) {
            if (static_cast<int>(history_.size()) >= max_ctx_tokens_) break;
            history_.push_back(sanitize_token_id(id));
        }
        has_pending_anchor_ = false;
    }

    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override {
        (void)token_pos;
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        pending_anchor_ = sanitize_token_id(anchor_token);
        has_pending_anchor_ = true;
        return match_and_upload(pending_anchor_, stream);
    }

    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override {
        (void)verified_tokens_dev;
        (void)verified_taps_bf16_dev;
        (void)first_verified_pos;
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        SEPPIA_CHECK(!verified_tokens.empty(), "draft::ngram::advance: verified_tokens is empty");
        if (has_pending_anchor_ && static_cast<int>(history_.size()) < max_ctx_tokens_) {
            history_.push_back(pending_anchor_);
        }
        for (std::size_t i = 0; i + 1 < verified_tokens.size(); ++i) {
            if (static_cast<int>(history_.size()) >= max_ctx_tokens_) break;
            history_.push_back(sanitize_token_id(verified_tokens[i]));
        }
        pending_anchor_ = sanitize_token_id(verified_tokens.back());
        has_pending_anchor_ = true;
        return match_and_upload(pending_anchor_, stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        (void)accepted_tokens_dev;
        (void)verified_taps_bf16_dev;
        (void)first_accepted_pos;
        last_stream_ = stream;
        if (has_pending_anchor_ && static_cast<int>(history_.size()) < max_ctx_tokens_) {
            history_.push_back(pending_anchor_);
        }
        for (int32_t id : accepted_tokens) {
            if (static_cast<int>(history_.size()) >= max_ctx_tokens_) break;
            history_.push_back(sanitize_token_id(id));
        }
        has_pending_anchor_ = false;
    }

    void save_checkpoint(Stream stream) override {
        last_stream_ = stream;
        checkpoint_history_ = history_;
    }

    void restore_checkpoint(Stream stream) override {
        last_stream_ = stream;
        history_ = checkpoint_history_;
        has_pending_anchor_ = false;
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override {
        return checkpoint_history_;
    }

    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        last_stream_ = stream;
        checkpoint_history_.assign(ctx_tokens.begin(), ctx_tokens.end());
    }

  private:
    Proposal make_proposal(int host_count) const noexcept {
        return Proposal{
            .mode = Mode::greedy_only,
            .tokens_dev = static_cast<const int32_t*>(tokens_dev_.data()),
            .logits_dev = nullptr,
            .confidences_dev = nullptr,
            .count_dev = static_cast<const int32_t*>(count_dev_.data()),
            .logits_stride_elems = 0,
            .max_tokens = max_tokens_,
            .host_count = host_count,
        };
    }

    Proposal match_and_upload(int32_t anchor, Stream stream) {
        const int hlen = static_cast<int>(history_.size());
        const int total = hlen + 1;
        auto token_at = [&](int idx) noexcept -> int32_t {
            return idx == hlen ? anchor : history_[static_cast<std::size_t>(idx)];
        };

        std::array<int32_t, kernels::draft::k_gamma> matched{};
        int count = 0;

        const int hi_n = std::min(max_n_, total - 1);
        const int search_lo = std::max(0, hlen - k_ngram_search_window);
        for (int n = hi_n; n >= min_n_ && count == 0; --n) {
            const int last_start = hlen - n;
            for (int i = last_start; i >= search_lo; --i) {
                bool eq = true;
                for (int k = 0; k < n; ++k) {
                    if (history_[static_cast<std::size_t>(i + k)] != token_at(total - n + k)) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    const int avail = std::min(max_tokens_, hlen - (i + n));
                    for (int k = 0; k < avail; ++k) {
                        matched[static_cast<std::size_t>(k)] =
                            history_[static_cast<std::size_t>(i + n + k)];
                    }
                    count = avail;
                    break;
                }
            }
        }

        if (upload_inflight_) {
            upload_done_.sync();
            upload_inflight_ = false;
        }
        int32_t* stage = stage_pinned_.has_value()
                             ? reinterpret_cast<int32_t*>(stage_pinned_->data())
                             : stage_fallback_.data();
        stage[0] = count;
        if (count > 0) {
            std::memcpy(stage + 1, matched.data(), static_cast<std::size_t>(count) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(tokens_dev_.data(), stage + 1,
                                       static_cast<std::size_t>(count) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(count_dev_.data(), stage, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        upload_done_.record(stream);
        upload_inflight_ = true;
        return make_proposal(count);
    }

    int min_n_ = 3;
    int max_n_ = 6;
    int max_tokens_ = kernels::draft::k_gamma;
    int max_ctx_tokens_ = 0;
    uint64_t fingerprint_hash_ = 0;
    cuda::DeviceBuffer tokens_dev_;
    cuda::DeviceBuffer count_dev_;
    std::optional<cuda::PinnedHost> stage_pinned_;
    std::vector<int32_t> stage_fallback_;
    cuda::Event upload_done_;
    bool upload_inflight_ = false;
    Stream last_stream_ = nullptr;
    std::vector<int32_t> history_;
    std::vector<int32_t> checkpoint_history_;
    int32_t pending_anchor_ = 0;
    bool has_pending_anchor_ = false;
};

}  // namespace

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream) {
    switch (kind) {
        case Kind::none:
            return nullptr;
        case Kind::dspark:
            if (shared_weights == nullptr) {
                throw std::invalid_argument("draft::make: dspark requires non-null shared_weights");
            }
            return std::make_unique<Dspark>(settings, facts, use_cuda_graphs, model_path,
                                            *shared_weights, max_ctx_tokens, stream);
        case Kind::ngram:
            return std::make_unique<NgramDrafter>(settings, max_ctx_tokens, stream);
    }
    throw std::invalid_argument("draft::make: unknown drafter kind");
}

}  // namespace seppia::draft
