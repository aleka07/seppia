#pragma once

// [Agent] Public engine boundary used by src/cli/, src/serve/, and tests.
// EngineOptions composes every seam's settings with ZERO duplicated fields or defaults:
// profile-owned knobs live in ProfileOverrides; non-profile seam knobs live in their seam structs.

#include "seppia/activation_edit.h"
#include "seppia/drafter.h"
#include "seppia/gpu_profile.h"
#include "seppia/kv_format.h"
#include "seppia/kv_tier.h"
#include "seppia/types.h"
#include "seppia/weight_format.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia {

struct Sampling {
    float temperature = 1.0f;
    float top_p = 1.0f;
    std::optional<int> top_k;          // nullopt = disabled
    std::optional<uint64_t> seed;
    std::span<const int32_t> forced;   // teacher-forced benchmark replay tokens
};

struct PromptImage {
    int pos = 0;
    int height = 0;
    int width = 0;
    std::shared_ptr<const std::vector<uint8_t>> rgb;
};

struct Prompt {
    std::span<const int32_t> ids;
    std::span<const PromptImage> images;
};

enum class ReuseMode : uint8_t {
    none,
    extend,
    checkpoint,
    parked,
};

struct GenerateStats {
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int generated_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    double ttft_seconds = 0.0;
    int spec_rounds = 0;
    int spec_accepted = 0;
    ReuseMode reuse = ReuseMode::none;
};

// [Agent] Snapshot exposed by GET /v1/stats and the locked startup ochre banner.
// Zero CUDA types so src/serve/ stays 100% CUDA-free.
struct LiveStats {
    std::string model_id;
    std::string gpu_name;
    int gpu_sm = 0;
    size_t vram_used_bytes = 0;
    size_t vram_total_bytes = 0;
    double ready_seconds = 0.0;
    std::string dense_summary;   // e.g. "int8", "bf16", or "mixed (0-5,18-23:int8 6-17:bf16)"
    KvFormat kv_format = KvFormat::int8;
    size_t kv_bytes = 0;
    int max_ctx = 0;
    int used_ctx = 0;
    int prefill_chunk = 0;
    DrafterKind drafter = DrafterKind::none;
    float drafter_threshold = 0.0f;
    bool has_vision = false;
    TierStats parking{};
    GenerateStats last_request{};
};

// [Agent] Complete engine configuration with zero duplicate fields:
//   - profile + overrides: GPU-selected defaults (dense, kv, ctx, prefill_chunk, drafter, embed_host, vision, paths)
//   - layer_policy: optional per-layer / GPTQ overrides layered on top of profile.dense
//   - drafter / kv_tier / edits: non-profile seam knobs owned strictly by those seams
struct EngineOptions {
    std::filesystem::path model_path;                   // HF safetensors dir OR standalone .gguf
    std::optional<std::filesystem::path> mmproj_path;   // optional mmproj-*.gguf vision sidecar
    ProfileKind profile = ProfileKind::auto_pick;
    ProfileOverrides overrides{};
    LayerPolicyOverrides layer_policy{};
    DrafterSettings drafter{};
    TierSettings kv_tier{};
    EditSettings edits{};
};

// [Agent] Public runtime boundary implemented by SeppiaEngine (GPU) and FakeEngine (CPU tests).
class Engine {
  public:
    virtual ~Engine() = default;

    virtual std::string_view model_id() const noexcept = 0;
    virtual int max_ctx() const noexcept = 0;
    virtual bool has_vision() const noexcept = 0;
    virtual LiveStats live_stats() const = 0;

    // One request at a time. Emits sampled tokens via on_tokens; stops on stop_ids,
    // max_new_tokens, or when on_tokens returns false (cancellation).
    virtual GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens) = 0;
};

std::unique_ptr<Engine> open_engine(const EngineOptions& options);

}  // namespace seppia
