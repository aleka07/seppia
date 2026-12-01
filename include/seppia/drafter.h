#pragma once

// [Agent] Seam 4 (drafter): speculative decoding propose -> verify -> advance contract.
// Supports DSpark (tap-based, distribution logits) and zero-weight drafters such as n-gram
// prompt lookup (has_taps == false, DraftMode::greedy_only) with zero edits outside src/draft/.

#include "seppia/types.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {

enum class DrafterKind : uint8_t {
    none,
    dspark,
    ngram,
};

inline constexpr std::array<std::pair<std::string_view, DrafterKind>, 3> drafter_kind_names{{
    {"none", DrafterKind::none},
    {"dspark", DrafterKind::dspark},
    {"ngram", DrafterKind::ngram},
}};

enum class DraftMode : uint8_t {
    distribution,  // logits_dev [count, V] and confidences_dev [count] are non-null
    greedy_only,   // logits_dev is nullptr; confidences_dev may be nullptr (SpecLoop uses greedy accept)
};

// [Agent] Non-profile drafter knobs (DrafterKind itself is resolved by Profile).
struct DrafterSettings {
    float threshold = 0.8f;                           // adaptive verify-width confidence threshold
    std::optional<std::filesystem::path> weights_path; // nullopt = auto-detect mtp.safetensors / dspark-*.gguf
    int max_draft = 7;                                // DSpark gamma = 7
    int ngram_min = 3;
    int ngram_max = 6;
};

struct DraftProposal {
    DraftMode mode = DraftMode::greedy_only;
    const int32_t* tokens_dev = nullptr;       // [count] device int32
    const float* logits_dev = nullptr;         // [count, V] device fp32 when mode == distribution
    const float* confidences_dev = nullptr;    // [count] device fp32 in [0, 1], or nullptr in greedy_only
    int count = 0;                             // <= max_draft()
};

// [Agent] Small concrete drafter seam interface. Implementations own their weights, caches,
// and CUDA graphs (if any). Zero heap allocations or pageable copies inside draft()/advance().
class Drafter {
  public:
    virtual ~Drafter() = default;

    virtual DrafterKind kind() const noexcept = 0;
    virtual bool has_taps() const noexcept = 0;
    virtual int max_draft() const noexcept = 0;
    virtual int context_length() const noexcept = 0;

    virtual void reset(StreamHandle stream) = 0;

    // Feed newly prefilled prompt tokens and (when has_taps()) their [n, 4, H] BF16 taps.
    virtual void note_prompt(std::span<const int32_t> tokens, const void* taps_dev,
                             int start_pos, StreamHandle stream) = 0;

    // Propose up to max_draft() tokens following `anchor_token` at `pos`.
    virtual DraftProposal draft(int32_t anchor_token, int pos, float temperature,
                                uint64_t seed, StreamHandle stream) = 0;

    // Commit verified tokens (accepted draft tokens + bonus token) and draft the next round.
    virtual DraftProposal advance(std::span<const int32_t> accepted_tokens,
                                  const void* accepted_taps_dev, int new_pos,
                                  float temperature, uint64_t seed, StreamHandle stream) = 0;

    // Device-local prompt checkpointing and host/disk parking integration.
    virtual void save_checkpoint(StreamHandle stream) = 0;
    virtual void restore_checkpoint(StreamHandle stream) = 0;
    virtual std::vector<ConstDeviceSpan> checkpoint_read_regions() const = 0;
    virtual std::vector<DeviceSpan> checkpoint_write_regions() = 0;
    virtual std::span<const int32_t> context_tokens() const noexcept = 0;
    virtual void adopt_checkpoint(std::span<const int32_t> ctx_tokens,
                                  StreamHandle stream) = 0;
};

constexpr std::string_view drafter_kind_name(DrafterKind kind) noexcept {
    for (const auto& [name, val] : drafter_kind_names) {
        if (val == kind) return name;
    }
    return "unknown";
}

constexpr std::optional<DrafterKind> parse_drafter_kind(std::string_view s) noexcept {
    for (const auto& [name, val] : drafter_kind_names) {
        if (name == s) return val;
    }
    return std::nullopt;
}

// Forward declaration for DSpark shared target weights (embed, embed_norm, unembed).
struct SharedDraftWeights;

// [Agent] Single seam constructor in src/draft/make_drafter.cpp. Returns nullptr for DrafterKind::none.
// Zero-weight drafters (ngram) ignore `shared_weights` and `model_path` and preallocate for `max_ctx`.
std::unique_ptr<Drafter> make_drafter(DrafterKind kind, const DrafterSettings& settings,
                                      const std::filesystem::path& model_path,
                                      const SharedDraftWeights* shared_weights,
                                      int max_ctx, StreamHandle stream);

}  // namespace seppia
