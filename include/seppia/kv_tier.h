#pragma once

// [Agent] Seam 3 (KV storage tier): parks and restores displaced conversation snapshots
// across GPU VRAM <-> pinned host RAM <-> optional persistent NVMe disk.
// Adding a disk tier implements KvTier in src/kv_tier/disk_tier.{h,cpp} with zero edits elsewhere.

#include "seppia/kv_format.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia {

enum class TierKind : uint8_t {
    host_ram,
    disk,
    host_and_disk,
};

enum class HostBudgetMode : uint8_t {
    auto_size,  // min(max(2 * max_ctx_snapshot, min(RAM / 4, 32 GiB)), RAM / 2)
    fixed_mb,
    disabled,
};

// [Agent] Read-only GPU regions for park() and mutable GPU regions for restore().
// Separate spans cover target checkpoint, drafter checkpoint regions, last logits,
// and the 8 full-attention K, V, and (if non-null) aux streams (count=1 per visit pointer).
struct ParkSnapshot {
    std::vector<ConstDeviceSpan> regions;

    size_t total_bytes() const noexcept {
        size_t sum = 0;
        for (const auto& r : regions) sum += r.total_bytes();
        return sum;
    }
};

struct RestoreSnapshot {
    std::vector<DeviceSpan> regions;

    size_t total_bytes() const noexcept {
        size_t sum = 0;
        for (const auto& r : regions) sum += r.total_bytes();
        return sum;
    }
};

// [Agent] Hash fingerprint persisted with disk snapshots so server restarts never restore
// stale KV from a different model, edit, drafter layout, KV format, or binary version.
struct TierFingerprint {
    uint64_t model_hash = 0;
    uint64_t edit_hash = 0;
    uint64_t drafter_hash = 0;
    KvFormat kv_format = KvFormat::int8;
    uint32_t layout_version = 1;

    constexpr bool operator==(const TierFingerprint&) const noexcept = default;
};

// Caller-provided metadata when parking a conversation (tier assigns id & LRU sequence).
struct ParkedEntry {
    std::vector<int32_t> tokens;
    std::vector<int32_t> drafter_context;
    size_t payload_bytes = 0;
};

// Stored metadata returned by get_meta().
struct ParkedMeta {
    uint64_t id = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> drafter_context;
    size_t payload_bytes = 0;
    TierKind resident_tier = TierKind::host_ram;
};

struct PrefixMatch {
    uint64_t id = 0;
    int matched_tokens = 0;
    TierKind tier = TierKind::host_ram;
};

struct TierUsage {
    int slots_used = 0;
    size_t bytes_used = 0;
    size_t bytes_budget = 0;
};

struct TierStats {
    std::optional<TierUsage> host;
    std::optional<TierUsage> disk;
};

struct TierSettings {
    HostBudgetMode host_mode = HostBudgetMode::auto_size;
    size_t host_mb = 0;                              // used only when host_mode == fixed_mb
    std::optional<std::filesystem::path> disk_dir;   // nullopt = no disk tier
    std::optional<size_t> disk_mb;                   // nullopt = auto min(free/2, max(8*full, 64 GiB))
    int min_tokens = 256;                            // never park prompts shorter than this
};

// [Agent] Small concrete seam interface for KV storage tiers.
// Stream contract: park() and restore() enqueue GPU DMA copies asynchronously on `stream`;
// callers keep device buffers valid until `stream` reaches the next work/sync point.
// Disk I/O inside DiskTier synchronizes its own staging copy before writing/returning.
class KvTier {
  public:
    virtual ~KvTier() = default;

    virtual TierKind kind() const noexcept = 0;
    virtual std::optional<PrefixMatch> find_best_prefix(std::span<const int32_t> prompt,
                                                        int min_tokens) const = 0;
    virtual std::optional<ParkedMeta> get_meta(uint64_t id) const = 0;

    // Assigns a monotonic ID and returns it on success, or nullopt if payload exceeds budget.
    virtual std::optional<uint64_t> park(const ParkedEntry& entry, const ParkSnapshot& src,
                                         StreamHandle stream) = 0;
    virtual bool restore(uint64_t id, const RestoreSnapshot& dst, StreamHandle stream) = 0;

    // Flat byte-blob park/restore used when HostRamTier spills evicted entries to DiskTier.
    virtual std::optional<uint64_t> park_bytes(const ParkedEntry& entry,
                                               std::span<const std::byte> blob) = 0;
    virtual bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) = 0;

    virtual void remove(uint64_t id) = 0;
    virtual void clear() = 0;
    virtual TierStats stats() const = 0;
};

// Construct the configured tier (nullptr if both host and disk tiers are disabled).
// When both host_ram and disk_dir are enabled, returns a HostRamTier spilling into DiskTier.
std::unique_ptr<KvTier> make_kv_tier(const TierSettings& settings,
                                     const TierFingerprint& fingerprint,
                                     size_t max_ctx_snapshot_bytes);

}  // namespace seppia
