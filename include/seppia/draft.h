#pragma once

#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::draft {

enum class Kind : uint8_t {
    none,
    dspark,
    ngram,
};

inline constexpr auto k_kind_names = std::to_array<std::pair<std::string_view, Kind>>({
    {"none", Kind::none},
    {"dspark", Kind::dspark},
    {"ngram", Kind::ngram},
});

// distribution: logits_dev [max_tokens, logits_stride_elems] and confidences_dev [max_tokens] are non-null.
// greedy_only: logits_dev is nullptr and confidences_dev may be nullptr.
//   At temperature == 0, verifier accepts matching argmax tokens directly.
//   At temperature > 0, verifier runs point-mass rejection (q(d_i) = 1: accept w.p. p(d_i), else resample
//   from renormalized p \ {d_i}) or falls back to plain decode — never silently skipping rejection.
enum class Mode : uint8_t {
    distribution,
    greedy_only,
};

struct Settings {
    float min_confidence = 0.8f;
    std::optional<std::filesystem::path> weights_path;
    int max_tokens = 7;
    int ngram_min_tokens = 3;
    int ngram_max_tokens = 6;
};

// Lifetime invariant: tokens_dev, logits_dev, confidences_dev, and count_dev are fixed-address
// for Drafter's lifetime so captured verify/accept CUDA graphs never hold stale pointers.
// - count_dev == nullptr implies exact proposed count == max_tokens.
// - host_count >= 0 gives a sync-free exact count for CPU drafters (e.g. ngram miss == 0) in non-graph fallback;
//   -1 means count lives only on GPU in count_dev.
// - logits_stride_elems MUST be a multiple of 4 (e.g. arch::k_vocab_padded = 201024 or 200064)
//   so every row of logits_dev is 16-byte aligned for float4 scans.
struct Proposal {
    Mode mode = Mode::greedy_only;
    const int32_t* tokens_dev = nullptr;
    const float* logits_dev = nullptr;
    const float* confidences_dev = nullptr;
    const int32_t* count_dev = nullptr;
    int logits_stride_elems = 0;
    int max_tokens = 0;
    int host_count = -1;
};

// Target model weights shared read-only by DSpark (saves ~216 MiB VRAM); ignored by zero-weight drafters.
struct SharedWeights {
    weights::Dense embed{};
    const float* embed_norm_dev = nullptr;
    weights::Dense unembed{};
};

class Drafter {
  public:
    virtual ~Drafter() = default;

    virtual Kind kind() const noexcept = 0;
    virtual bool has_taps() const noexcept = 0;
    virtual int max_tokens() const noexcept = 0;
    virtual uint64_t fingerprint_hash() const noexcept = 0;
    // Returns fixed-address device buffers + mode + logits_stride_elems for CUDA graph capture before propose().
    virtual Proposal proposal_buffers() const noexcept = 0;

    virtual void reset(Stream stream) = 0;

    // taps_bf16_dev: [tokens.size(), 4, arch::k_hidden] BF16 raw bits when has_taps(), else nullptr.
    // Callers sanitize negative content-hash image token IDs back to a valid vocab ID before note_prompt().
    virtual void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) = 0;

    virtual Proposal propose(int32_t anchor_token, int token_pos, float temperature,
                             uint64_t seed, Stream stream) = 0;

    // Commit verified tokens [d_1..d_a, bonus] and propose the next round.
    // - first_verified_pos is the sequence position of verified_tokens[0] (P + 1, after anchor at P).
    // - verified_taps_bf16_dev[i] (when has_taps()) is the target hidden tap produced at position
    //   (first_verified_pos - 1 + i) == (P + i), matching target verify inputs [anchor, d_1..d_a].
    // - verified_tokens_dev stays on GPU to avoid host-device bounce in DSpark; CPU drafters read verified_tokens.
    virtual Proposal advance(std::span<const int32_t> verified_tokens,
                             const int32_t* verified_tokens_dev,
                             const uint16_t* verified_taps_bf16_dev,
                             int first_verified_pos, float temperature,
                             uint64_t seed, Stream stream) = 0;

    // Finalize the terminal verified round when decode stops without proposing again
    // (before save_checkpoint() / tier::Store::park() or next-turn ReuseMode::extend).
    // - accepted_tokens: [d_1..d_a] (length a >= 0; excludes any unmaterialized bonus/stop token).
    // - verified_taps_bf16_dev (when has_taps()): [a + 1, 4, arch::k_hidden] taps at [P .. P + a].
    //   Commits (taps[i], accepted_tokens[i]) for 0 <= i < a and latches taps[a] as the pending tap.
    virtual void finish_round(std::span<const int32_t> accepted_tokens,
                              const int32_t* accepted_tokens_dev,
                              const uint16_t* verified_taps_bf16_dev,
                              int first_accepted_pos, Stream stream) = 0;

    // Checkpoint contract: checkpoint_{read,write}_spans() alias the saved checkpoint buffer, and
    // context_tokens() returns the saved checkpoint's context tokens (matching checkpoint_read_spans()).
    // Callers invoke save_checkpoint(stream) before tier::Store::park() and adopt_checkpoint() after restore().
    virtual void save_checkpoint(Stream stream) = 0;
    virtual void restore_checkpoint(Stream stream) = 0;
    virtual std::vector<ConstDeviceSpan> checkpoint_read_spans() const = 0;
    virtual std::vector<DeviceSpan> checkpoint_write_spans() = 0;
    virtual std::span<const int32_t> context_tokens() const noexcept = 0;
    virtual void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) = 0;
};

constexpr std::string_view name_of(Kind kind) noexcept { return lookup_name(k_kind_names, kind); }
constexpr std::optional<Kind> parse(std::string_view s) noexcept { return lookup_value(k_kind_names, s); }

// Returns nullptr when kind == Kind::none. Under CtxMode::auto_fit, call before gpu::fit_ctx()
// so drafter VRAM is excluded from free_vram_bytes.
std::unique_ptr<Drafter> make(Kind kind, const Settings& settings,
                              const gpu::Facts& facts, bool use_cuda_graphs,
                              const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights,
                              int max_ctx_tokens, Stream stream);

}  // namespace seppia::draft
