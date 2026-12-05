#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/log.h"
#include "core/host/perf.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    return p;
}

}  // namespace

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    for (int i = 0; i < m; ++i) {
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        state_->host_tokens_pinned[i] = tokens[static_cast<std::size_t>(i)];
    }
    state_->host_pos_pinned[0] = static_cast<int64_t>(position);
    state_->host_pos_pinned[1] = static_cast<int64_t>(position) + state_->rope_pos_delta;
    state_->last_set_m = m;
    state_->cur_pos = position;

    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_.get()));
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    if (can_use_pruned_head()) {
        (void)run_decode_impl(1, true, false, false, HeadMode::pruned_argmax, 0);
        return;
    }
    const float* logits = run_decode_impl(1, true, false);
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                              state_->decode_scratch.capacity_bytes(), stream_.get());
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    flush_deferred_gdn_if_pending();
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
    return logits;
}

void Qwen4Runtime::rollback_recurrent_to(int accepted_idx) {
    SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m - 1,
                 "qwen4: invalid rollback snapshot index");
    kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
                                           state_->rollback_regions_count,
                                           state_->rollback_total_ctas, accepted_idx, stream_.get());
}

void Qwen4Runtime::flush_deferred_gdn(int slot, int commit_count) {
    if (!deferred_gdn_ || state_->gdn_replay_log == nullptr || state_->dev_gdn_rec_ptrs == nullptr ||
        state_->num_gdn <= 0 || commit_count <= 0) {
        state_->gdn_pending_commit = false;
        state_->gdn_pending_count = 0;
        return;
    }
    kernels::gdn::HeadMap hm = kernels::gdn::HeadMap::grouped;
    for (const LayerWeights& lw : weights_->layers) {
        if (!lw.full_attn) {
            hm = lw.gdn.head_map;
            break;
        }
    }
    const kernels::gdn::Shape shape{
        .k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model_.rms_norm_eps,
        .head_map = hm,
    };
    kernels::gdn::flush_deferred_batched(
        shape, state_->dev_gdn_rec_ptrs, state_->num_gdn, state_->gdn_replay_log,
        state_->gdn_replay_layer_bytes, state_->gdn_replay_slot_bytes, k_max_decode_m, slot,
        commit_count, state_->dev_gdn_ctrl, stream_.get());
    state_->gdn_pending_commit = false;
    state_->gdn_pending_count = 0;
    state_->gdn_log_slot = 0;
}

void Qwen4Runtime::flush_deferred_gdn_if_pending() {
    if (state_->gdn_pending_commit && state_->gdn_pending_count > 0) {
        flush_deferred_gdn(state_->gdn_log_slot, state_->gdn_pending_count);
    } else if (state_->gdn_pending_commit) {
        state_->gdn_pending_commit = false;
        state_->gdn_pending_count = 0;
        if (state_->dev_gdn_ctrl != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->dev_gdn_ctrl, 0, sizeof(kernels::gdn::DeferredCtrl),
                                       stream_.get()));
        }
    }
}

void Qwen4Runtime::commit_accepted(int round_pos, int keep_acc, int k_draft, bool terminal) {
    if (keep_acc < k_draft) {
        rollback_recurrent_to(keep_acc);
        if (m2_qsa_fix_ && state_->dev_qsa_k_tail_ptrs != nullptr &&
            state_->qsa_tail_snap != nullptr && state_->qsa_k_raw_snap != nullptr) {
            const int idx_ratio =
                model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
            kernels::attn::QsaCommitTailBatched cb{};
            cb.k_raw_tail_ptrs = state_->dev_qsa_k_tail_ptrs;
            cb.prev_tail_snap = state_->qsa_tail_snap;
            cb.k_raw_snap = state_->qsa_k_raw_snap;
            cb.num_layers = state_->num_full;
            cb.compress_ratio = idx_ratio;
            cb.max_tokens = k_max_decode_m;
            cb.pos0 = static_cast<int64_t>(round_pos);
            cb.committed_tokens = keep_acc + 1;
            kernels::attn::qsa_commit_tail_batched(cb, stream_.get());
        }
    }
    if (deferred_gdn_ && state_->gdn_replay_log != nullptr) {
        const int new_slot = state_->gdn_log_slot ^ 1;
        const int commit_count = keep_acc + 1;
        if (terminal) {
            flush_deferred_gdn(new_slot, commit_count);
        } else {
            state_->gdn_log_slot = new_slot;
            state_->gdn_pending_commit = true;
            state_->gdn_pending_count = commit_count;
        }
    }
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};

    auto select_token = [&](const float* logits_dev, int gen_idx) -> int32_t {
        if (static_cast<std::size_t>(gen_idx) < sampling.forced.size()) {
            return sampling.forced[static_cast<std::size_t>(gen_idx)];
        }
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {logits_dev, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {logits_dev, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());
        return *state_->host_out_token_pinned;
    };

    const bool no_forced = sampling.forced.empty();
    const bool use_pruned_argmax =
        no_forced && can_use_pruned_head() &&
        (sampler.params.temperature <= 0.0f || sampler.params.top_k == 1);
    const bool use_pruned_topk =
        !use_pruned_argmax && no_forced && can_use_pruned_topk() &&
        (sampler.params.temperature > 0.0f) &&
        (sampler.params.top_k >= 2 && sampler.params.top_k <= 32) &&
        (sampler.params.top_k < model_.vocab_size);

    const float* logits = first_logits_dev;
    int pos = start_pos;
    stats.finish = FinishReason::length;
    bool pruned_step_pending = false;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        int32_t tok = 0;
        if (!pruned_step_pending) {
            tok = select_token(logits, step);
        } else if (use_pruned_argmax) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());
            tok = *state_->host_out_token_pinned;
        } else {
            const int tk = sampler.params.top_k;
            const kernels::head::SamplerRng rng_before = rng;
            kernels::head::sample_from_topk(state_->dev_topk_ids, state_->dev_topk_vals, tk, tk + 1,
                                            sampler.params, rng, state_->dev_argmax,
                                            state_->dev_tie_fallback, stream_.get());
            CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->host_tie_fallback_pinned, state_->dev_tie_fallback,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());
            if (*state_->host_tie_fallback_pinned != 0) {
                rng = rng_before;
                nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                          state_->decode_scratch.capacity_bytes(), stream_.get());
                make_lm_head().forward(c, {state_->dev_final_h, 1, model_.hidden},
                                       {state_->dev_logits, 1, model_.vocab_size});
                tok = select_token(state_->dev_logits, step);
            } else {
                tok = *state_->host_out_token_pinned;
            }
        }
        ++stats.generated_tokens;
        ++stats.rounds;

        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            if (!on_tokens(emitted)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
        }
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        if (use_pruned_argmax || use_pruned_topk) {
            flush_deferred_gdn_if_pending();
            if (pos < static_cast<int>(state_->token_history.size())) {
                state_->token_history.resize(static_cast<std::size_t>(pos));
            }
            const std::array<int32_t, 1> tarr{tok};
            set_inputs(tarr, pos);
            (void)run_decode_impl(1, true, false, false,
                                  use_pruned_argmax ? HeadMode::pruned_argmax
                                                    : HeadMode::pruned_topk,
                                  use_pruned_topk ? sampler.params.top_k : 0);
            state_->token_history.push_back(tok);
            state_->cur_pos = pos + 1;
            pruned_step_pending = true;
        } else {
            logits = decode_logits(tok, pos);
            pruned_step_pending = false;
        }
        ++pos;
    }

    return stats;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    if (!sampling.forced.empty() || state_->gdn_conv_snap.empty()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel);
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};

    auto sample_first = [&](const float* logits_dev) -> int32_t {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {logits_dev, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {logits_dev, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());
        return *state_->host_out_token_pinned;
    };

    int32_t anchor = sample_first(first_logits_dev);
    ++stats.generated_tokens;
    if (on_tokens) {
        const std::array<int32_t, 1> emitted{anchor};
        if (!on_tokens(emitted)) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }

    int pos = start_pos;
    if (pos >= state_->max_ctx) {
        stats.finish = FinishReason::ctx_limit;
        return stats;
    }

    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    const uint16_t* const taps_dev =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                      : (drafter.has_taps() ? state_->dev_taps : nullptr);

    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), stream_.get());
    std::array<int32_t, k_max_decode_m> batch_tokens{};
    std::array<int32_t, k_max_decode_m> committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            flush_deferred_gdn_if_pending();
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            flush_deferred_gdn_if_pending();
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        int max_k = std::min({prop.max_tokens, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
        if (max_draft_override_ >= 0) max_k = std::min(max_k, max_draft_override_);
        const bool can_1sync =
            gpu_ple_1sync_ && !weights_->embed_on_host &&
            (!state_->has_ple || state_->ple_gpu_enabled) && prop.host_count >= 0;
        const int round_pos = pos;
        int k_draft = 0;

#if CUDART_VERSION >= 12080
        const bool want_pruned =
            (can_use_pruned_head() && sampler.params.temperature <= 0.0f) ||
            (can_use_pruned_topk() && sampler.params.temperature > 0.0f &&
             sampler.params.top_k >= 1 && sampler.params.top_k <= 32 &&
             sampler.params.top_k < model_.vocab_size && prop.mode == draft::Mode::greedy_only);
        const bool use_switch =
            adaptive_width_mode_ > 0 && graphs_enabled_ && cfg_.facts.has_graph_conditionals &&
            !switch_capture_failed_ && can_1sync && !want_pruned && max_draft_override_ < 0 &&
            max_k >= 0 && prop.tokens_dev != nullptr && prop.confidences_dev != nullptr &&
            state_->dev_switch_params != nullptr && state_->host_selected_k_pinned != nullptr;

        if (use_switch) {
            const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
            const int idx_ratio =
                model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
            // Neon-B2 boundary guard: select sparse switch whenever any possible branch width
            // 1..max_k+1 crosses idx_budget=2048.
            const bool sparse_qsa =
                (round_pos + max_k + 1) > idx_budget && (idx_budget / idx_ratio) > 0;
            const int sidx = sparse_qsa ? 1 : 0;

            if (switch_prop_tokens_dev_ != prop.tokens_dev ||
                switch_prop_conf_dev_ != prop.confidences_dev ||
                switch_prop_count_dev_ != prop.count_dev) {
                clear_switch_graphs();
                switch_prop_tokens_dev_ = prop.tokens_dev;
                switch_prop_conf_dev_ = prop.confidences_dev;
                switch_prop_count_dev_ = prop.count_dev;
            }

            const kernels_q4::AdaptiveWidthPolicy pol = make_adaptive_policy(sparse_qsa);
            const bool is_greedy = (sampler.params.temperature <= 0.0f);
            AcceptSwitchKey akey{};
            akey.is_greedy = is_greedy;
            if (!is_greedy) {
                akey.temp_bits = std::bit_cast<uint32_t>(sampler.params.temperature);
                akey.top_k = sampler.params.top_k;
                akey.top_p_bits = std::bit_cast<uint32_t>(sampler.params.top_p);
                akey.softcap_bits = std::bit_cast<uint32_t>(sampler.params.softcap);
            }

            cuda::Graph* accept_graph = nullptr;
            for (auto& e : accept_switch_cache_) {
                if (e.key == akey) {
                    e.last_use = ++accept_switch_clock_;
                    accept_graph = &e.graph;
                    break;
                }
            }

            bool switch_ok = true;
            try {
                if (!verify_switch_graphs_[static_cast<std::size_t>(sidx)].is_ready()) {
                    std::size_t free_before = 0, total_mem = 0;
                    (void)cudaMemGetInfo(&free_before, &total_mem);
                    int32_t* const gdn_ctrl_i32 =
                        (deferred_gdn_ && state_->dev_gdn_ctrl != nullptr)
                            ? reinterpret_cast<int32_t*>(state_->dev_gdn_ctrl)
                            : nullptr;
                    verify_switch_graphs_[static_cast<std::size_t>(sidx)] =
                        cuda::Graph::capture_switch(
                            stream_.get(), stream_.get(), pol.num_branches,
                            [&](Stream s, cuda::Graph::ConditionalHandle h) {
                                kernels_q4::select_adaptive_width_and_prepare(
                                    state_->dev_switch_params, prop.confidences_dev,
                                    prop.tokens_dev, prop.count_dev, pol, state_->dev_tokens,
                                    state_->dev_pos, gdn_ctrl_i32,
                                    (state_->has_ple && state_->ple_gpu_enabled)
                                        ? state_->dev_ple_prev_tokens
                                        : nullptr,
                                    static_cast<uint64_t>(h), s);
                            },
                            [&](Stream s, int br) {
                                const int bm = pol.branch_widths[br];
                                nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                                          state_->decode_scratch.capacity_bytes(),
                                                          s);
                                emit_decode_full(c, bm, /*record_snapshots=*/true, sparse_qsa,
                                                 HeadMode::full, 0);
                            });
                    std::size_t free_after = 0;
                    (void)cudaMemGetInfo(&free_after, &total_mem);
                    const double delta_mib =
                        static_cast<double>(static_cast<std::ptrdiff_t>(free_before) -
                                            static_cast<std::ptrdiff_t>(free_after)) /
                        (1024.0 * 1024.0);
                    char msg[192];
                    std::snprintf(msg, sizeof(msg),
                                  "qwen4: captured adaptive Switch(%d) %s graph (gamma=%.2f, "
                                  "vram_delta=%.1f MiB, free=%.1f MiB)",
                                  pol.num_branches, sparse_qsa ? "sparse" : "dense", pol.gamma,
                                  delta_mib, static_cast<double>(free_after) / (1024.0 * 1024.0));
                    log::info(msg);
                }

                if (accept_graph == nullptr) {
                    const kernels::head::DeviceRng drng{
                        &state_->dev_switch_params->rng_seed,
                        &state_->dev_switch_params->rng_u_counter,
                        &state_->dev_switch_params->rng_g_counter,
                    };
                    cuda::Graph g = cuda::Graph::capture_switch(
                        stream_.get(), stream_.get(), pol.num_branches,
                        [&](Stream s, cuda::Graph::ConditionalHandle h) {
                            kernels_q4::set_switch_conditional_from_branch(
                                state_->dev_switch_params, static_cast<uint64_t>(h), s);
                        },
                        [&](Stream s, int br) {
                            const int bm = pol.branch_widths[br];
                            draft::Proposal bp = prop;
                            bp.max_tokens = bm - 1;
                            bp.host_count = bm - 1;
                            bp.count_dev = nullptr;
                            kernels::head::verify_accept_dev_rng(
                                state_->dev_logits, bm, model_.vocab_size, model_.vocab_size, bp,
                                sampler.params, drng, vsc, state_->dev_accept, hws, s);
                        });
                    constexpr std::size_t k_max_accept_graphs = 4;
                    if (accept_switch_cache_.size() >= k_max_accept_graphs) {
                        auto victim = std::min_element(
                            accept_switch_cache_.begin(), accept_switch_cache_.end(),
                            [](const AcceptSwitchEntry& a, const AcceptSwitchEntry& b) {
                                return a.last_use < b.last_use;
                            });
                        accept_switch_cache_.erase(victim);
                    }
                    accept_switch_cache_.push_back(
                        AcceptSwitchEntry{akey, std::move(g), ++accept_switch_clock_});
                    accept_graph = &accept_switch_cache_.back().graph;
                }
            } catch (const std::exception& e) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "qwen4: Switch(%d) capture failed (%s), falling back to fixed width",
                              pol.num_branches, e.what());
                log::warn(msg);
                clear_switch_graphs();
                switch_capture_failed_ = true;
                switch_ok = false;
            }

            if (switch_ok && accept_graph != nullptr) {
                int32_t prev_p[4] = {-1, -1, -1, -1};
                int n_prev = 0;
                if (state_->has_ple && state_->ple_gpu_enabled &&
                    state_->dev_ple_prev_tokens != nullptr) {
                    n_prev = std::clamp(weights_->ple_table.params().ngram_size - 1, 0,
                                        k_max_ple_ngram);
                    const int hist_len = static_cast<int>(state_->token_history.size());
                    const int take = std::min(n_prev, hist_len);
                    for (int i = 0; i < take; ++i) {
                        prev_p[n_prev - take + i] =
                            state_->token_history[static_cast<std::size_t>(hist_len - take + i)];
                    }
                }
                const int32_t gdn_pending =
                    state_->gdn_pending_commit ? state_->gdn_pending_count : 0;
                const int32_t force_k =
                    force_width_seq_.empty()
                        ? -1
                        : (force_width_seq_[static_cast<std::size_t>(stats.rounds) %
                                            force_width_seq_.size()] -
                           1);
                const uint64_t u_ctr = is_greedy ? 0ULL : (rng.counter++);
                const uint64_t g_ctr = is_greedy ? 0ULL : (rng.counter++);

                kernels_q4::set_verify_switch_params(
                    state_->dev_switch_params, anchor, max_k, static_cast<int64_t>(round_pos),
                    static_cast<int64_t>(round_pos) + state_->rope_pos_delta, gdn_pending,
                    state_->gdn_log_slot, prev_p[0], prev_p[1], prev_p[2], prev_p[3], n_prev,
                    force_k, rng.seed, u_ctr, g_ctr, stream_.get());

                verify_switch_graphs_[static_cast<std::size_t>(sidx)].launch(stream_.get());
                accept_graph->launch(stream_.get());
                perf::state().spec_graph.hit(true, nullptr);

                if (state_->has_ple) {
                    state_->ple_consumed_event.record(stream_.get());
                    state_->ple_dev_in_use = true;
                }

                if (max_k > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        state_->host_draft_tokens_pinned, prop.tokens_dev,
                        static_cast<std::size_t>(max_k) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                        stream_.get()));
                }
                CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                           sizeof(kernels::head::AcceptResult),
                                           cudaMemcpyDeviceToHost, stream_.get()));
                CUDA_CHECK(cudaMemcpyAsync(state_->host_selected_k_pinned,
                                           &state_->dev_switch_params->selected_k, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_.get()));
                cuda::sync_download(stream_.get());

                k_draft = std::clamp(*state_->host_selected_k_pinned, 0, max_k);
                state_->last_set_m = k_draft + 1;
                state_->cur_pos = round_pos;

                batch_tokens[0] = anchor;
                for (int i = 0; i < k_draft; ++i) {
                    batch_tokens[static_cast<std::size_t>(i + 1)] =
                        state_->host_draft_tokens_pinned[i];
                }

                const int accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
                const int32_t next_tok = state_->host_accept_pinned->next;

                for (int i = 0; i < accepted; ++i) {
                    committed[static_cast<std::size_t>(i)] = state_->host_draft_tokens_pinned[i];
                }
                committed[static_cast<std::size_t>(accepted)] = next_tok;

                const int round_len = accepted + 1;
                bool hit_stop = false;
                int emit_n = 0;
                for (int i = 0; i < round_len; ++i) {
                    if (stats.generated_tokens + emit_n >= max_new_tokens) break;
                    ++emit_n;
                    if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                        hit_stop = true;
                        break;
                    }
                }
                stats.rounds += 1;
                stats.accepted_tokens += accepted;
                stats.generated_tokens += emit_n;

                const std::span<const int32_t> emit_span(committed.data(),
                                                         static_cast<std::size_t>(emit_n));
                const bool pre_cancel = cancel.is_requested();
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
                const bool pre_terminal = pre_cancel || hit_stop || hit_len || hit_ctx;

                if (!pre_terminal) {
                    commit_accepted(round_pos, accepted, k_draft, /*terminal=*/false);
                    for (int i = 0; i <= accepted; ++i) {
                        state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
                    }
                    pos = round_pos + accepted + 1;
                    state_->cur_pos = pos;
                    anchor = next_tok;
                    prop = drafter.advance(
                        std::span<const int32_t>(committed.data(),
                                                 static_cast<std::size_t>(round_len)),
                        nullptr, taps_dev, round_pos + 1, sampler.params.temperature,
                        next_draft_seed(), stream_.get());
                    if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
                        flush_deferred_gdn_if_pending();
                        stats.finish = FinishReason::cancelled;
                        break;
                    }
                    continue;
                }

                bool hit_cancel = pre_cancel;
                if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
                    hit_cancel = true;
                }
                const bool terminal = hit_cancel || hit_stop || hit_len || hit_ctx;
                const int keep_acc = terminal ? std::max(0, emit_n - 1) : accepted;

                commit_accepted(round_pos, keep_acc, k_draft, terminal);
                for (int i = 0; i <= keep_acc; ++i) {
                    state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
                }
                pos = round_pos + keep_acc + 1;
                state_->cur_pos = pos;

                if (terminal) {
                    drafter.finish_round(
                        std::span<const int32_t>(committed.data(),
                                                 static_cast<std::size_t>(keep_acc)),
                        nullptr, taps_dev, round_pos + 1, stream_.get());
                    if (hit_cancel) stats.finish = FinishReason::cancelled;
                    else if (hit_stop) stats.finish = FinishReason::stop;
                    else if (hit_len) stats.finish = FinishReason::length;
                    else stats.finish = FinishReason::ctx_limit;
                    break;
                }

                anchor = next_tok;
                prop = drafter.advance(
                    std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
                    nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(),
                    stream_.get());
                continue;
            }
        }
#endif
        if (max_k > 0 && prop.tokens_dev != nullptr) {
            if (prop.host_count >= 0) {
                k_draft = std::min(prop.host_count, max_k);
                if (k_draft > 0 && !can_1sync) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        state_->host_draft_tokens_pinned, prop.tokens_dev,
                        static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream_.get()));
                    cuda::sync_download(stream_.get());
                }
            } else {
                if (prop.count_dev != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_count_pinned, prop.count_dev,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost,
                                               stream_.get()));
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->host_draft_tokens_pinned, prop.tokens_dev,
                    static_cast<std::size_t>(max_k) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                    stream_.get()));
                cuda::sync_download(stream_.get());
                const int dev_k =
                    prop.count_dev != nullptr ? *state_->host_draft_count_pinned : max_k;
                k_draft = std::clamp(dev_k, 0, max_k);
            }
        }

        if (k_draft == 0) {
            flush_deferred_gdn_if_pending();
            const float* logits = decode_logits(anchor, round_pos);
            pos = round_pos + 1;
            const int32_t next_tok = sample_first(logits);
            ++stats.generated_tokens;
            ++stats.rounds;
            bool hit_cancel = false;
            if (on_tokens) {
                const std::array<int32_t, 1> emitted{next_tok};
                if (!on_tokens(emitted)) hit_cancel = true;
            }
            const bool hit_stop = is_stop_token(next_tok, stop_ids);
            const bool hit_len = stats.generated_tokens >= max_new_tokens;
            const bool hit_ctx = pos >= state_->max_ctx;
            if (hit_cancel || hit_stop || hit_len || hit_ctx || cancel.is_requested()) {
                drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, stream_.get());
                if (hit_cancel || cancel.is_requested()) stats.finish = FinishReason::cancelled;
                else if (hit_stop) stats.finish = FinishReason::stop;
                else if (hit_len) stats.finish = FinishReason::length;
                else stats.finish = FinishReason::ctx_limit;
                break;
            }
            const std::array<int32_t, 1> verified{next_tok};
            anchor = next_tok;
            prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                   sampler.params.temperature, next_draft_seed(), stream_.get());
            continue;
        }

        const int m = k_draft + 1;
        const bool use_pruned_argmax =
            can_use_pruned_head() && (sampler.params.temperature <= 0.0f);
        const bool use_pruned_topk =
            !use_pruned_argmax && can_use_pruned_topk() && (sampler.params.temperature > 0.0f) &&
            (sampler.params.top_k >= 1 && sampler.params.top_k <= 32) &&
            (sampler.params.top_k < model_.vocab_size) && (prop.mode == draft::Mode::greedy_only);
        const HeadMode head_mode = use_pruned_argmax
                                       ? HeadMode::pruned_argmax
                                       : (use_pruned_topk ? HeadMode::pruned_topk : HeadMode::full);
        const int head_top_k = use_pruned_topk ? sampler.params.top_k : 0;

        const float* logits = nullptr;
        if (can_1sync) {
            int32_t prev_p[4] = {-1, -1, -1, -1};
            int n_prev = 0;
            if (state_->has_ple && state_->ple_gpu_enabled &&
                state_->dev_ple_prev_tokens != nullptr) {
                n_prev =
                    std::clamp(weights_->ple_table.params().ngram_size - 1, 0, k_max_ple_ngram);
                const int hist_len = static_cast<int>(state_->token_history.size());
                const int take = std::min(n_prev, hist_len);
                for (int i = 0; i < take; ++i) {
                    prev_p[n_prev - take + i] =
                        state_->token_history[static_cast<std::size_t>(hist_len - take + i)];
                }
            }
            int32_t* const gdn_ctrl_i32 =
                (deferred_gdn_ && state_->dev_gdn_ctrl != nullptr)
                    ? reinterpret_cast<int32_t*>(state_->dev_gdn_ctrl)
                    : nullptr;
            const int32_t gdn_pending =
                state_->gdn_pending_commit ? state_->gdn_pending_count : 0;
            kernels_q4::prepare_verify_inputs(
                state_->dev_tokens, anchor, prop.tokens_dev, k_draft, state_->dev_pos,
                static_cast<int64_t>(round_pos),
                static_cast<int64_t>(round_pos) + state_->rope_pos_delta, gdn_ctrl_i32,
                gdn_pending, state_->gdn_log_slot,
                n_prev > 0 ? state_->dev_ple_prev_tokens : nullptr, prev_p[0], prev_p[1],
                prev_p[2], prev_p[3], n_prev, stream_.get());
            state_->last_set_m = m;
            state_->cur_pos = round_pos;
            logits = run_decode_impl(m, true, true, /*inputs_on_device=*/true, head_mode, head_top_k);
        } else {
            batch_tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] = state_->host_draft_tokens_pinned[i];
            }
            set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                       round_pos);
            logits =
                run_decode_impl(m, true, true, /*inputs_on_device=*/false, head_mode, head_top_k);
        }

        draft::Proposal clipped = prop;
        clipped.max_tokens = k_draft;
        clipped.host_count = k_draft;
        const kernels::head::SamplerRng rng_before = rng;
        if (head_mode == HeadMode::pruned_argmax) {
            kernels::head::verify_accept_greedy(state_->dev_argmax, m, clipped, state_->dev_accept,
                                                stream_.get());
        } else if (head_mode == HeadMode::pruned_topk) {
            kernels::head::verify_accept_from_topk(
                state_->dev_topk_ids, state_->dev_topk_vals, m, head_top_k, head_top_k + 1, clipped,
                sampler.params, rng, state_->dev_accept, state_->dev_tie_fallback, stream_.get());
        } else {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng, state_->dev_accept,
                           model_.vocab_size, vsc, hws);
        }
        if (can_1sync) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->host_draft_tokens_pinned, prop.tokens_dev,
                static_cast<std::size_t>(k_draft) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                stream_.get()));
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                   sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                   stream_.get()));
        if (head_mode == HeadMode::pruned_topk) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_tie_fallback_pinned, state_->dev_tie_fallback,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
        }
        cuda::sync_download(stream_.get());

        if (head_mode == HeadMode::pruned_topk && *state_->host_tie_fallback_pinned != 0) {
            rng = rng_before;
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            make_lm_head().forward(c, {state_->dev_final_h, m, model_.hidden},
                                   {state_->dev_logits, m, model_.vocab_size});
            sampler.verify(c, {state_->dev_logits, m, model_.vocab_size}, clipped, rng,
                           state_->dev_accept, model_.vocab_size, vsc, hws);
            CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       stream_.get()));
            cuda::sync_download(stream_.get());
        }

        if (can_1sync) {
            batch_tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] = state_->host_draft_tokens_pinned[i];
            }
        }

        const int accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
        const int32_t next_tok = state_->host_accept_pinned->next;

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = state_->host_draft_tokens_pinned[i];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;

        const int round_len = accepted + 1;
        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.rounds += 1;
        stats.accepted_tokens += accepted;
        stats.generated_tokens += emit_n;

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        const bool pre_cancel = cancel.is_requested();
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool pre_terminal = pre_cancel || hit_stop || hit_len || hit_ctx;

        if (!pre_terminal && can_1sync) {
            commit_accepted(round_pos, accepted, k_draft, /*terminal=*/false);
            for (int i = 0; i <= accepted; ++i) {
                state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
            }
            pos = round_pos + accepted + 1;
            state_->cur_pos = pos;
            anchor = next_tok;
            prop = drafter.advance(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
                nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(),
                stream_.get());
            if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
                flush_deferred_gdn_if_pending();
                stats.finish = FinishReason::cancelled;
                break;
            }
            continue;
        }

        bool hit_cancel = pre_cancel;
        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            hit_cancel = true;
        }
        const bool terminal = hit_cancel || hit_stop || hit_len || hit_ctx;
        const int keep_acc = terminal ? std::max(0, emit_n - 1) : accepted;

        commit_accepted(round_pos, keep_acc, k_draft, terminal);
        for (int i = 0; i <= keep_acc; ++i) {
            state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;

        if (terminal) {
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, stream_.get());
            if (hit_cancel) stats.finish = FinishReason::cancelled;
            else if (hit_stop) stats.finish = FinishReason::stop;
            else if (hit_len) stats.finish = FinishReason::length;
            else stats.finish = FinishReason::ctx_limit;
            break;
        }

        anchor = next_tok;
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());
    }

    flush_deferred_gdn_if_pending();
    return stats;
}

}  // namespace seppia::models::qwen4
