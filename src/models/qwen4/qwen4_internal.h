#pragma once

#include "core/cuda/arena.h"
#include "core/cuda/graph.h"
#include "core/cuda/heap.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/vision.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <condition_variable>
#include <cstddef>
#include <initializer_list>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <variant>
#include <vector>

namespace seppia::models::qwen4 {

struct HcWeights {
    const float* norm = nullptr;
    weights::Dense down{};
    weights::Dense up{};
    weights::Dense inject{};
    weights::Dense down_inject{};

    bool has_merged_down_inject() const noexcept { return down_inject.data != nullptr; }
    bool has_inject() const noexcept { return down_inject.data != nullptr || inject.data != nullptr; }
};

struct GdnWeights {
    weights::Dense qkv{};
    weights::Dense z{};
    weights::Dense qkv_z{};
    weights::Dense b{};
    weights::Dense a{};
    weights::Dense ba{};
    const float* conv_w = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* norm_w = nullptr;
    weights::Dense out{};
    bool a_is_neg_exp = false;
    kernels::gdn::HeadMap head_map = kernels::gdn::HeadMap::grouped;
};

struct QsaWeights {
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense qkv{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    weights::Dense idx_q{};
    weights::Dense idx_k{};
    weights::Dense idx_qk{};
    const float* idx_q_norm = nullptr;
    const float* idx_k_norm = nullptr;
};

struct PleWeights {
    weights::Dense key{};
    weights::Dense value{};
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const float* conv_w = nullptr;

    bool valid() const noexcept { return key.data != nullptr && value.data != nullptr; }
};

struct MoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    weights::Expert experts{};
    kernels::moe::cache::Table cache{};
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Dense shared_gate_inp{};
};

struct LayerWeights {
    int idx = 0;
    bool full_attn = false;
    bool has_ple = false;
    HcWeights hc_attn{};
    HcWeights hc_mlp{};
    GdnWeights gdn{};
    QsaWeights qsa{};
    PleWeights ple{};
    MoeWeights moe{};
};

struct Weights {
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    std::vector<cuda::PinnedHost> moe_pinned;
    int moe_host_layers = 0;
    std::size_t moe_host_bytes = 0;
    weights::Dense embed{};
    bool embed_on_host = false;

    HcWeights hc_head{};
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;

    struct PleDevShard {
        const std::byte* dev_data = nullptr;
        uint64_t row_begin = 0;
        uint64_t row_count = 0;
    };
    PleHostTable ple_table;
    std::vector<cuda::MappedHost> ple_mapped_slabs;
    std::vector<PleDevShard> ple_dev_shards;
    bool has_ple_table = false;
    bool has_mtp_tensors = false;

    weights::Policy resolved_policy{};
    uint64_t hash = 0;
};

enum class HeadMode : uint8_t {
    full = 0,
    pruned_argmax = 1,
    pruned_topk = 2,
};

struct GraphKey {
    int m = 1;
    bool snapshots = false;
    bool sparse_qsa = false;
    HeadMode head_mode = HeadMode::full;
    int top_k = 0;
    bool operator==(const GraphKey&) const noexcept = default;
};

struct State {
    kv::Format kv_fmt = kv::Format::fp8;
    int max_ctx = 0;
    int max_qsa_blocks = 0;
    int num_full = 0;
    int num_gdn = 0;
    bool has_ple = false;

    cuda::Arena kv_arena;
    void* kv_k[kv::k_max_full_visits]{};
    void* kv_v[kv::k_max_full_visits]{};
    void* kv_aux[kv::k_max_full_visits]{};
    void* kv_k_sink[kv::k_max_full_visits]{};
    void* kv_v_sink[kv::k_max_full_visits]{};
    void* kv_k_win[kv::k_max_full_visits]{};
    void* kv_v_win[kv::k_max_full_visits]{};

    cuda::Arena qsa_arena;
    float* qsa_k_tail[kv::k_max_full_visits]{};
    uint8_t* qsa_k_pool[kv::k_max_full_visits]{};

    cuda::Arena gdn_arena;
    std::vector<float*> gdn_conv;
    std::vector<float*> gdn_rec;

    cuda::Arena ple_state_arena;
    float* ple_conv = nullptr;

    cuda::Arena snap_arena;
    std::vector<float*> gdn_conv_snap;
    std::vector<__half*> gdn_rec_snap;
    float* ple_conv_snap = nullptr;
    kernels_q4::RollbackRegion* dev_rollback_regions = nullptr;
    int rollback_regions_count = 0;
    int rollback_total_ctas = 0;

    cuda::Arena checkpoint_arena;
    void* ckpt_gdn = nullptr;
    void* ckpt_ple = nullptr;
    void* ckpt_qsa_tail = nullptr;
    float* ckpt_logits = nullptr;
    std::size_t ckpt_bytes = 0;

    cuda::Arena fixed_io_arena;
    int32_t* dev_tokens = nullptr;
    int64_t* dev_pos = nullptr;
    __nv_bfloat16* dev_embed_stage = nullptr;
    __nv_bfloat16* dev_hc_mid = nullptr;
    __nv_bfloat16* dev_final_h = nullptr;
    float* dev_logits = nullptr;
    int32_t* dev_argmax = nullptr;
    int32_t* dev_topk_ids = nullptr;
    float* dev_topk_vals = nullptr;
    int32_t* dev_tie_fallback = nullptr;
    kernels::head::AcceptResult* dev_accept = nullptr;
    void* head_scratch = nullptr;
    std::size_t head_scratch_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;
    float* verify_probs = nullptr;
    float* verify_resid = nullptr;
    int32_t* dev_prop_tokens = nullptr;
    uint16_t* dev_taps = nullptr;
    void* moe_scratch = nullptr;
    std::size_t moe_scratch_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    void* router_scratch = nullptr;
    std::size_t router_scratch_bytes = 0;
    uint32_t* router_counters = nullptr;
    std::size_t router_counter_bytes = 0;
    float* qsa_tail_snap = nullptr;
    uint16_t* qsa_k_raw_snap = nullptr;
    float** dev_qsa_k_tail_ptrs = nullptr;
    void* gdn_replay_log = nullptr;
    std::size_t gdn_replay_layer_bytes = 0;
    std::size_t gdn_replay_slot_bytes = 0;
    float** dev_gdn_rec_ptrs = nullptr;
    kernels::gdn::DeferredCtrl* dev_gdn_ctrl = nullptr;
    bool gdn_pending_commit = false;
    int gdn_pending_count = 0;
    int gdn_log_slot = 0;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_scratch;

    cuda::DeviceBuffer pruned_index_buf;
    cuda::DeviceBuffer pruned_ws_buf;
    kernels::head::pruned::Index pruned_index{};
    kernels::head::pruned::Workspace pruned_ws{};
    bool pruned_ready = false;

    cuda::OwnedStream aux_stream;
    cuda::Event fork_event;
    cuda::Event join_event;

    cuda::OwnedStream ple_copy_stream;
    cuda::Event ple_ready_event;
    cuda::Event ple_consumed_event;
    cuda::Event ple_fork_event;
    cuda::Event ple_join_event;
    int32_t* dev_ple_prev_tokens = nullptr;
    kernels_q4::VerifySwitchParams* dev_switch_params = nullptr;
    kernels_q4::PleGpuDesc ple_gpu_desc{};
    bool ple_gpu_enabled = false;
    std::array<cuda::Event, 2> ple_host_done;
    std::array<bool, 2> ple_host_in_flight = {false, false};
    bool ple_dev_in_use = false;
    std::array<cuda::PinnedHost, 2> ple_host_ring;
    cuda::DeviceBuffer ple_dev_raw;
    int ple_ring_slot = 0;
    int ple_max_stage_tokens = 0;
    std::size_t ple_row_bytes = 0;
    std::vector<int32_t> ple_row_ids;
    std::vector<int32_t> ple_pretouch_ids;
    bool ple_pretouch_checked = false;
    bool ple_pretouch_enabled = true;

    struct PlePretouchWorker {
        std::thread thread;
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int32_t> rows;
        const PleHostTable* table = nullptr;
        uint64_t pending_seq = 0;
        uint64_t done_seq = 0;
        bool stop = false;

        PlePretouchWorker() = default;
        ~PlePretouchWorker() noexcept { shutdown(); }
        PlePretouchWorker(const PlePretouchWorker&) = delete;
        PlePretouchWorker& operator=(const PlePretouchWorker&) = delete;

        void submit(const PleHostTable* tbl, std::span<const int32_t> ids);
        void shutdown() noexcept;
    } ple_pretouch;

    cuda::PinnedHost io_pinned;
    int32_t* host_tokens_pinned = nullptr;
    int64_t* host_pos_pinned = nullptr;
    int32_t* host_out_token_pinned = nullptr;
    kernels::head::AcceptResult* host_accept_pinned = nullptr;
    int32_t* host_draft_count_pinned = nullptr;
    int32_t* host_draft_tokens_pinned = nullptr;
    kernels::gdn::DeferredCtrl* host_gdn_ctrl_pinned = nullptr;
    int32_t* host_tie_fallback_pinned = nullptr;
    int32_t* host_selected_k_pinned = nullptr;

    std::vector<int32_t> token_history;
    std::vector<int32_t> ckpt_token_history;
    int cur_pos = 0;
    int ckpt_pos = 0;
    int64_t rope_pos_delta = 0;
    int64_t ckpt_rope_pos_delta = 0;
    int last_set_m = 1;
    std::array<int32_t, k_max_decode_m> last_set_tokens{};
};

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

class Qwen4Runtime final : public ModelRuntime {
  public:
    Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Qwen4Runtime() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "qwen4"; }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    int vision_tile_px() const noexcept override { return vk::k_tile; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override;
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    void finalize_ctx_and_graphs(int fitted_ctx_tokens) override;
    void reset_state() override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel) override;
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel) override;

    std::size_t checkpoint_bytes() const noexcept override { return state_->ckpt_bytes; }
    std::size_t full_rows_bytes(int tokens) const noexcept override;
    void save_device_checkpoint() override;
    void restore_device_checkpoint() override;
    std::vector<int32_t> checkpoint_metadata() const override;
    bool adopt_device_checkpoint(std::span<const int32_t> metadata,
                                 std::span<const int32_t> tokens) override;
    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override;
    std::vector<DeviceSpan> park_write_spans(int tokens) override;
    const float* checkpoint_logits_dev() const noexcept override { return state_->ckpt_logits; }

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

  private:
    friend class MtpDrafter;

    nn::Linear make_linear(const weights::Dense& w) const noexcept;
    nn::LmHead make_lm_head() const noexcept;
    struct QuantAct {
        const void* data = nullptr;
        const float* scales = nullptr;
        int rows = 0;
        int m_pad = 0;
        int cols = 0;
        bool is_fp8 = false;
        bool active = false;
        bool valid() const noexcept { return active; }
    };

    int prefill_chunk_cap() const noexcept;
    QuantAct prepare_prefill_act(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                                 std::initializer_list<const weights::Dense*> ws) const;
    void run_linear_bf16(nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x,
                         nn::Tensor<__nv_bfloat16> out,
                         const QuantAct* prefill_act = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                              nn::Tensor<const __nv_bfloat16> x,
                                              const QuantAct* prefill_act = nullptr) const;
    void run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                  nn::Tensor<const __nv_bfloat16> x,
                                  nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                  const QuantAct* prefill_act = nullptr, int q8_slot = 0) const;
    nn::Tensor<__nv_bfloat16> run_linear_bf16_prepared(
        nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
        const QuantAct* prefill_act = nullptr, int q8_slot = 0) const;
    const float* next_layer_norm_w(int layer_idx, int end_layer,
                                   bool fuse_head_norm) const noexcept;
    bool next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                int tokens) const noexcept;

    void allocate_state(int ctx_tokens);
    void allocate_scratch();
    void stage_ple_async(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens);
    void pretouch_ple_async(std::span<const int32_t> tokens,
                            std::span<const int32_t> prev_tokens);
    void stage_embed_if_host(std::span<const int32_t> tokens);

    nn::Tensor<__nv_bfloat16> run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                         nn::Tensor<const __nv_bfloat16> hc_state,
                                         nn::Tensor<const __nv_bfloat16> pre_normed,
                                         float* inject_out, bool xn_q8_ready, bool emit_x_q8,
                                         uint16_t* taps, int num_taps, int tap_slot,
                                         bool& x_q8_ready,
                                         nn::Tensor<__nv_bfloat16> out_override = {}) const;
    void run_ple_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<__nv_bfloat16> hc_state,
                       int tokens, bool record_snapshots) const;
    nn::Tensor<__nv_bfloat16> run_gdn_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_idx,
                                            nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                            bool is_prefill, bool record_snapshots) const;
    nn::Tensor<__nv_bfloat16> run_qsa_layer(nn::Ctx& c, const LayerWeights& lw, int full_idx,
                                            nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                            int pos0, const int64_t* pos_dev,
                                            const int32_t* mrope_thw, bool is_prefill,
                                            bool sparse_qsa, bool record_snapshots) const;
    void run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                             bool x_q8_ready, nn::Tensor<__nv_bfloat16> hc_state,
                             const float* inject_w, const float* next_norm_w,
                             nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                             bool& next_hc_q8_ready, bool is_prefill) const;
    void run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                   nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid, bool& hc_q8_valid,
                   const float* next_norm_w, bool want_next_hc_q8, int pos0,
                   const int64_t* pos_dev, const int32_t* mrope_thw, bool is_prefill,
                   bool sparse_qsa, bool record_snapshots, uint16_t* taps_out) const;

    void emit_decode_full(nn::Ctx& c, int m, bool record_snapshots, bool sparse_qsa = true,
                          HeadMode head_mode = HeadMode::full, int top_k = 0) const;
    const float* run_decode_impl(int m, bool allow_graph, bool record_snapshots,
                                 bool inputs_on_device = false,
                                 HeadMode head_mode = HeadMode::full, int top_k = 0);
    bool can_use_pruned_head() const noexcept {
        return pruned_head_mode_ > 0 && state_ != nullptr && state_->pruned_ready;
    }
    bool can_use_pruned_topk() const noexcept {
        return pruned_head_mode_ >= 2 && state_ != nullptr && state_->pruned_ready;
    }
    void sync_ple_prev_tokens_from_history() const;
    void rollback_recurrent_to(int accepted_idx);
    void flush_deferred_gdn(int slot, int commit_count);
    void flush_deferred_gdn_if_pending();
    void commit_accepted(int round_pos, int keep_acc, int k_draft, bool terminal);
    void seal_step_all_layers(int m) const;
    void clear_switch_graphs() noexcept;
    kernels_q4::AdaptiveWidthPolicy make_adaptive_policy(bool sparse_qsa) const noexcept;

    struct AcceptSwitchKey {
        bool is_greedy = true;
        uint32_t temp_bits = 0;
        int top_k = 0;
        uint32_t top_p_bits = 0;
        uint32_t softcap_bits = 0;
        bool operator==(const AcceptSwitchKey&) const noexcept = default;
    };
    struct AcceptSwitchEntry {
        AcceptSwitchKey key{};
        cuda::Graph graph;
        uint64_t last_use = 0;
    };

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    edit::Plan edit_plan_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_raw_hc_ = false;
    model::GraphCache<GraphKey, std::monostate, 32> graphs_;
    std::vector<int> verify_widths_;
    bool graphs_enabled_ = true;
    bool m2_qsa_fix_ = true;
    bool deferred_gdn_ = true;
    bool gpu_ple_1sync_ = true;
    int pruned_head_mode_ = 0;
    int adaptive_width_mode_ = 1;
    float adaptive_gamma_ = 1.25f;
    int max_draft_override_ = -1;
    std::vector<int> force_width_seq_;
    std::array<cuda::Graph, 2> verify_switch_graphs_;
    std::vector<AcceptSwitchEntry> accept_switch_cache_;
    uint64_t accept_switch_clock_ = 0;
    const int32_t* switch_prop_tokens_dev_ = nullptr;
    const float* switch_prop_conf_dev_ = nullptr;
    const int32_t* switch_prop_count_dev_ = nullptr;
    bool switch_capture_failed_ = false;
};

}  // namespace seppia::models::qwen4
