#pragma once

// Kernel-safe per-visit activation edit descriptor (zero <filesystem> or <memory>).
// Host-only edit settings, Plan owner, and load() live in include/seppia/edit.h.

#include <cstdint>
#include <type_traits>

namespace seppia::edit {

enum class AblationKind : uint8_t {
    none,
    plain,
    gated,
    detected,
};

// Per-visit device pointers fused inside dense::mix (pointers ordered first -> 40 B, zero interior padding):
//   new = base + write - abl_term(ablation, ablation_dir, ablation_detector, ablation_params)
//         + steer_alpha * steer_vec
// ablation_params layout (4 floats = 16 B): [weight, offset, floor, detector_threshold].
// Every vector pointer inside edit::load()'s packed buffer is 16-byte aligned for float4 loads.
struct Visit {
    const float* ablation_dir = nullptr;
    const float* ablation_detector = nullptr;
    const float* ablation_params = nullptr;
    const float* steer_vec = nullptr;
    float steer_alpha = 0.0f;
    AblationKind ablation = AblationKind::none;

#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr bool has_ablation() const noexcept { return ablation != AblationKind::none; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr bool has_steer() const noexcept { return steer_vec != nullptr && steer_alpha != 0.0f; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr bool is_active() const noexcept { return has_ablation() || has_steer(); }
};

static_assert(std::is_trivially_copyable_v<Visit>);
static_assert(sizeof(Visit) <= 40);

}  // namespace seppia::edit
