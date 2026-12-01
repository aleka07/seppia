#pragma once

// [Agent] Seam 1 (GPU profile): single source of truth for hardware capability queries,
// per-GPU kernel path dispatch, serving profile defaults, and --max-ctx auto sizing.
// read_device() lives in src/gpu/device.cu so src/core/cuda/ never depends upward on this seam.

#include "seppia/kv_format.h"
#include "seppia/types.h"
#include "seppia/weight_format.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace seppia {

// Forward declaration to avoid pulling drafter.h into gpu_profile.h.
enum class DrafterKind : uint8_t;

struct DeviceFacts {
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    int sms = 0;
    int smem_per_sm = 0;
    int smem_per_block = 0;
    int sm_clock_khz = 0;
    int cuda_runtime_version = 0;
    size_t l2_bytes = 0;
    size_t vram_bytes = 0;
    size_t mem_bw_gbps = 0;
    bool has_fp8 = false;            // cc >= 8.9 (hardware E4M3 convert + FP8 TC)
    bool has_clusters = false;       // cc >= 9.0 (thread-block clusters + DSMEM)
    bool has_pdl = false;            // cc >= 9.0 (programmatic dependent launch)
    bool has_l2_evict_first = false; // cc >= 8.0 and CUDA runtime >= 12.4

    constexpr int cc() const noexcept { return cc_major * 10 + cc_minor; }
};

enum class Support : uint8_t {
    tested,
    untested,
};

enum class ProfileKind : uint8_t {
    auto_pick,
    rtx_3090,
    rtx_4090,
    rtx_5090,
    none,
};

inline constexpr std::array<std::pair<std::string_view, ProfileKind>, 5> profile_kind_names{{
    {"auto", ProfileKind::auto_pick},
    {"3090", ProfileKind::rtx_3090},
    {"4090", ProfileKind::rtx_4090},
    {"5090", ProfileKind::rtx_5090},
    {"none", ProfileKind::none},
}};

enum class CtxMode : uint8_t {
    fixed,
    auto_fit,
};

// [Agent] Unambiguous context limit: either fixed token budget or auto-fit capped at `tokens`.
struct CtxLimit {
    CtxMode mode = CtxMode::fixed;
    int tokens = 65536;

    constexpr bool operator==(const CtxLimit&) const noexcept = default;
};

// [Agent] Hardware-feature-named kernel paths. When two GPUs measure different winners,
// both paths stay in the codebase and pick_profile() selects by DeviceFacts.
enum class AttnPath : uint8_t { ampere_atomic, hopper_cluster };
enum class DenseM1Path : uint8_t { cuda_core, tensor_core };
enum class MoeDownPath : uint8_t { fused_144, split_k };
enum class PrefillGemmPath : uint8_t { heuristic, ada_algo21 };
enum class SlidingPrefillPath : uint8_t { whole_chunk, split_1024_l2 };
enum class GatesRouterPath : uint8_t { coop_grid, non_coop, hopper_cluster };
enum class L2HintMode : uint8_t { off, evict_first };

struct KernelPaths {
    AttnPath attn = AttnPath::ampere_atomic;
    DenseM1Path dense_m1 = DenseM1Path::cuda_core;
    MoeDownPath moe_down_nvfp4 = MoeDownPath::split_k;
    MoeDownPath moe_down_mxfp8 = MoeDownPath::fused_144;
    PrefillGemmPath prefill_gemm = PrefillGemmPath::heuristic;
    SlidingPrefillPath sliding_prefill = SlidingPrefillPath::whole_chunk;
    GatesRouterPath gates_router = GatesRouterPath::coop_grid;
    L2HintMode l2_hints = L2HintMode::off;

    constexpr bool operator==(const KernelPaths&) const noexcept = default;
};

// [Agent] 1-to-1 mirror of KernelPaths with std::optional fields so adding a path never drifts.
struct KernelPathOverrides {
    std::optional<AttnPath> attn;
    std::optional<DenseM1Path> dense_m1;
    std::optional<MoeDownPath> moe_down_nvfp4;
    std::optional<MoeDownPath> moe_down_mxfp8;
    std::optional<PrefillGemmPath> prefill_gemm;
    std::optional<SlidingPrefillPath> sliding_prefill;
    std::optional<GatesRouterPath> gates_router;
    std::optional<L2HintMode> l2_hints;
};

struct Precision {
    DenseFormat dense = DenseFormat::bf16;
    ExpertFormat experts = ExpertFormat::nvfp4;
    KvFormat kv = KvFormat::int8;
    KernelPaths paths{};

    constexpr bool operator==(const Precision&) const noexcept = default;
};

// [Agent] Profile-owned CLI/config overrides only. Non-profile knobs (drafter threshold,
// tier budget, layer policy, activation edits) live exclusively in their owning seam structs.
struct ProfileOverrides {
    std::optional<DenseFormat> dense;
    std::optional<KvFormat> kv;
    std::optional<CtxLimit> ctx;
    std::optional<int> prefill_chunk;
    std::optional<DrafterKind> drafter;
    std::optional<bool> is_embed_host;
    std::optional<bool> has_vision;
    KernelPathOverrides paths{};
};

struct Profile {
    Support support = Support::untested;
    Precision precision{};
    CtxLimit ctx{};
    int prefill_chunk = 2048;
    DrafterKind drafter{};
    bool is_embed_host = false;
    bool has_vision = true;
};

// Implemented in src/gpu/device.cu (CUDA build only).
DeviceFacts read_device(int device = 0);

// Pure functions (CPU-testable with synthetic DeviceFacts).
// New KV/Dense/Expert formats are supported automatically unless they require missing HW features.
bool is_supported(KvFormat fmt, const DeviceFacts& facts) noexcept;
bool is_supported(DenseFormat fmt, const DeviceFacts& facts) noexcept;
bool is_supported(ExpertFormat fmt, const DeviceFacts& facts) noexcept;
bool is_supported(const KernelPaths& paths, const DeviceFacts& facts) noexcept;

// Throws std::invalid_argument if an explicit override is unsupported on `facts`.
Profile pick_profile(const DeviceFacts& facts, ProfileKind kind,
                     const ProfileOverrides& overrides = {});

// Canonical precision class string keying L0 bit-lock hashes and L1 goldens.
std::string precision_name(const Precision& p);

// Compute largest safe max_ctx fitting inside free VRAM minus safety margin, capped at `cap_max_ctx`.
int fit_max_ctx(size_t free_vram_bytes, size_t safety_margin_bytes,
                KvFormat kv, int cap_max_ctx = 512000) noexcept;

constexpr std::string_view profile_kind_name(ProfileKind kind) noexcept {
    for (const auto& [name, val] : profile_kind_names) {
        if (val == kind) return name;
    }
    return "unknown";
}

constexpr std::optional<ProfileKind> parse_profile_kind(std::string_view s) noexcept {
    for (const auto& [name, val] : profile_kind_names) {
        if (name == s) return val;
    }
    return std::nullopt;
}

}  // namespace seppia
