#pragma once

// [Agent] Seam 6 (activation edits): concrete move-only owner for directional ablation
// (--ablation) and additive steering vectors (--steer FILE) applied inside dense::mix with
// zero extra memory reads when inactive. Adding a new edit loader touches only src/edit/.

#include "seppia/types.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

namespace seppia {

enum class AblationKind : uint8_t {
    none,      // abl_dir == abl_det == abl_params == nullptr
    plain,     // abl_dir, abl_params non-null; abl_det == nullptr
    gated,     // abl_dir, abl_params non-null; abl_det == nullptr
    detected,  // abl_dir, abl_det, abl_params all non-null
};

enum class EditKind : uint8_t {
    none,
    ablation,
    steer,
    combined,
};

struct EditSettings {
    std::optional<std::filesystem::path> ablation_path;
    std::optional<std::filesystem::path> steer_path;
    float steer_scale = 1.0f;  // global multiplier alpha applied to steering vectors
};

// [Agent] Per-visit device pointers consumed directly by dense::mix:
//   new = base + write - abl_term(ablation, abl_dir, abl_det, abl_params) + steer_alpha * steer_vec
// Null pointers short-circuit at zero bandwidth cost (bit-identical when unused).
struct VisitEdit {
    AblationKind ablation = AblationKind::none;
    const float* abl_dir = nullptr;     // [kHidden] unit direction
    const float* abl_det = nullptr;     // [kHidden] detector direction (detected mode only)
    const float* abl_params = nullptr;  // [4] device fp32: {w, offset, floor, threshold}
    const float* steer_vec = nullptr;   // [kHidden] steering vector
    float steer_alpha = 0.0f;

    constexpr bool has_ablation() const noexcept { return ablation != AblationKind::none; }
    constexpr bool has_steer() const noexcept { return steer_vec != nullptr && steer_alpha != 0.0f; }
    constexpr bool is_active() const noexcept { return has_ablation() || has_steer(); }
};

// [Agent] Concrete move-only owner (no pointless virtual wrapper).
// `device_owner` frees the single packed GPU allocation on destruction; null when inactive.
struct ActivationEdits {
    EditKind kind = EditKind::none;
    uint64_t fingerprint_hash = 0;
    std::array<VisitEdit, kTotalVisits> attn{};
    std::array<VisitEdit, kTotalVisits> mlp{};
    std::unique_ptr<void, void (*)(void*)> device_owner{nullptr, +[](void*) {}};

    bool is_active() const noexcept { return kind != EditKind::none; }
};

// Loads ablation and/or steering safetensors into one packed GPU allocation on `stream`.
// Normalizes kind = EditKind::none whenever no visit is active (e.g. steer_scale == 0.0f).
ActivationEdits load_edits(const EditSettings& settings, StreamHandle stream);

}  // namespace seppia
