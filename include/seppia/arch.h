#pragma once

namespace seppia::arch {

// Inkling-2-Mini (inkling2_loop) compile-time architecture geometry.
// Physical layers [k_loop_start, k_loop_end) (half-open [6, 18)) execute k_loop_passes times.
inline constexpr int k_layers = 24;
inline constexpr int k_loop_start = 6;
inline constexpr int k_loop_end = 18;
inline constexpr int k_loop_passes = 3;
inline constexpr int k_visits = 48;
inline constexpr int k_full_visits = 8;
inline constexpr int k_sliding_visits = 40;
inline constexpr int k_hidden = 2304;
inline constexpr int k_q_heads = 24;
inline constexpr int k_kv_heads = 8;
inline constexpr int k_head_dim = 128;
inline constexpr int k_inter = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_top_k = 8;
inline constexpr int k_vocab_padded = 201024;
inline constexpr int k_vocab_unpadded = 200058;

}  // namespace seppia::arch
