#pragma once

#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream);

bool grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream,
                           int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                       std::size_t count, cudaStream_t stream);

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream);

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream);

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream);

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope,
                       cudaStream_t stream);

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream);

void gdn_conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                             const float* state_in, float* state_out, __nv_bfloat16* out,
                             int tokens, int channels, int conv_k, cudaStream_t stream,
                             float* state_snapshots = nullptr, int commit_tokens = -1,
                             int snap_tokens = -1);

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp = false);

void gdn_rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                        int z_row_stride, const float* weight, int tokens,
                                        int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                        cudaStream_t stream);

bool gdn_rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                           int z_row_stride, const float* weight, int tokens,
                                           int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                           int32_t* q8_qs, float* q8_ds, cudaStream_t stream);

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream);

void scale_i32_to_bf16_unpad(const int32_t* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                             const float* row_scales, const float* col_scales, int rows, int cols,
                             cudaStream_t stream);

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream);

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream,
                                 float* state_snapshots = nullptr, int commit_tokens = -1,
                                 int snap_tokens = -1);

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream);

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream);

inline constexpr int k_rollback_cta_elems = 8192;

struct RollbackRegion {
    const void* snap_base = nullptr;
    float* dst = nullptr;
    std::size_t elems = 0;
    uint32_t cta_begin = 0;
    uint32_t cta_end = 0;
    bool is_f16 = false;
};
static_assert(std::is_trivially_copyable_v<RollbackRegion>);
static_assert(!std::is_polymorphic_v<RollbackRegion>);

void rollback_recurrent_batched(const RollbackRegion* dev_regions, int num_regions, int total_ctas,
                                int accepted_idx, cudaStream_t stream);

inline constexpr int k_max_ple_gpu_shards = 16;

struct PleGpuDesc {
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int n_heads = 16;
    int eos_token_id = 248044;
    int fallback_token_id = 248056;
    int num_shards = 0;
    std::size_t row_bytes = 0;
    uint64_t total_rows = 0;
    uint64_t multipliers[4]{};
    uint32_t head_vocab_sizes[32]{};
    uint32_t head_offsets[32]{};
    const uint8_t* shard_dev_ptrs[k_max_ple_gpu_shards]{};
    uint64_t shard_row_begin[k_max_ple_gpu_shards]{};
    uint64_t shard_row_end[k_max_ple_gpu_shards]{};
};
static_assert(std::is_trivially_copyable_v<PleGpuDesc>);
static_assert(!std::is_polymorphic_v<PleGpuDesc>);

void ple_hash_gather_gpu(const PleGpuDesc& desc, const int32_t* dev_tokens, int tokens,
                         const int32_t* dev_prev_tokens, void* dev_out_raw, cudaStream_t stream);

void set_ple_prev_tokens(int32_t* dev_prev_tokens, int32_t p0, int32_t p1, int32_t p2, int32_t p3,
                         int n_prev, cudaStream_t stream);

void prepare_verify_inputs(int32_t* dev_tokens, int32_t anchor, const int32_t* draft_tokens_dev,
                           int k_draft, int64_t* dev_pos, int64_t pos0, int64_t rope_pos0,
                           int32_t* dev_gdn_ctrl_i32, int32_t gdn_pending, int32_t gdn_read_slot,
                           int32_t* dev_ple_prev, int32_t prev0, int32_t prev1, int32_t prev2,
                           int32_t prev3, int n_prev, cudaStream_t stream);

struct alignas(16) VerifySwitchParams {
    int32_t anchor;
    int32_t max_k;
    int32_t gdn_pending;
    int32_t gdn_read_slot;
    int64_t pos0;
    int64_t rope_pos0;
    int32_t ple_prev[4];
    int32_t n_prev;
    int32_t selected_k;
    int32_t selected_branch;
    int32_t force_k;
    uint64_t rng_seed;
    uint64_t rng_u_counter;
    uint64_t rng_g_counter;
};

struct AdaptiveWidthPolicy {
    int num_branches;
    int branch_widths[8];
    float cost_ms[8];
    float gamma;
};

void set_verify_switch_params(VerifySwitchParams* dst, int32_t anchor, int32_t max_k,
                              int64_t pos0, int64_t rope_pos0, int32_t gdn_pending,
                              int32_t gdn_read_slot, int32_t prev0, int32_t prev1, int32_t prev2,
                              int32_t prev3, int32_t n_prev, int32_t force_k, uint64_t rng_seed,
                              uint64_t rng_u_counter, uint64_t rng_g_counter, cudaStream_t stream);

void select_adaptive_width_and_prepare(VerifySwitchParams* swp, const float* conf_dev,
                                       const int32_t* draft_tokens_dev,
                                       const int32_t* draft_count_dev,
                                       const AdaptiveWidthPolicy& policy, int32_t* dev_tokens,
                                       int64_t* dev_pos, int32_t* dev_gdn_ctrl_i32,
                                       int32_t* dev_ple_prev, uint64_t cond_handle,
                                       cudaStream_t stream);

void set_switch_conditional_from_branch(const VerifySwitchParams* swp, uint64_t cond_handle,
                                        cudaStream_t stream);

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream);

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream);

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream);

}  // namespace seppia::models::qwen4::kernels_q4
