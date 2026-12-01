#pragma once

#include "seppia/kv.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::tier {

enum class Kind : uint8_t {
    host_ram,
    disk,
    host_and_disk,
};

// Concrete resident location of one stored entry (never host_and_disk).
enum class Location : uint8_t {
    host_ram,
    disk,
};

enum class HostMode : uint8_t {
    auto_size,
    fixed_bytes,
    disabled,
};

// Persisted field-by-field (never raw memcpy — struct contains padding) so restarts never restore KV
// across incompatible model/policy/edit/drafter/KV layouts.
struct Fingerprint {
    uint64_t model_hash = 0;
    uint64_t policy_hash = 0;
    uint64_t edit_hash = 0;
    uint64_t drafter_hash = 0;
    kv::Format kv_format = kv::Format::int8;
    uint32_t layout_version = 1;

    constexpr bool operator==(const Fingerprint&) const noexcept = default;
};

struct Entry {
    std::vector<int32_t> tokens;
    std::vector<int32_t> drafter_context;
};

struct Meta {
    uint64_t id = 0;
    Entry entry;
    std::size_t payload_bytes = 0;
    Location resident = Location::host_ram;
};

struct PrefixMatch {
    uint64_t id = 0;
    int matched_tokens = 0;
    Location resident = Location::host_ram;
};

struct Usage {
    int slots_used = 0;
    std::size_t used_bytes = 0;
    std::size_t budget_bytes = 0;
};

struct Stats {
    std::optional<Usage> host;
    std::optional<Usage> disk;
};

struct Settings {
    HostMode host_mode = HostMode::auto_size;
    std::size_t host_budget_bytes = 0;
    std::optional<std::filesystem::path> disk_dir;
    std::optional<std::size_t> disk_budget_bytes;
    int min_park_tokens = 256;
};

// Stream, DMA fence, span validation, and prefix contract:
// - park() (D2H) validates each span has effective_stride_bytes() >= row_bytes, enqueues GPU DMA
//   asynchronously on `stream`, and records a per-entry completion event on `stream`.
// - restore() (H2D) validates dst total packed_bytes() == meta->payload_bytes and stride >= row_bytes,
//   waits on the entry's prior event via cudaStreamWaitEvent(stream, event, 0) (closes cross-stream
//   D2H->H2D races), enqueues H2D on `stream`, and re-records the per-entry event on `stream`.
// - restore_bytes(), remove(), clear(), eviction, spill-to-disk, and ~Store() synchronize that event
//   before reading on CPU, reusing, or freeing any pinned slab.
// - find_prefix() matches ONLY when the entire stored entry.tokens is a strict prefix of `prompt`
//   (min_tokens <= entry.tokens.size() < prompt.size()) so sliding rings & conv states stay exact.
// - stats() is safe to call concurrently from the HTTP /v1/stats thread.
class Store {
  public:
    virtual ~Store() = default;

    virtual Kind kind() const noexcept = 0;
    virtual std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                                   int min_tokens) const = 0;
    virtual std::shared_ptr<const Meta> meta(uint64_t id) const = 0;

    virtual std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                         Stream stream) = 0;
    virtual bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) = 0;

    virtual std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob) = 0;
    virtual bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) = 0;

    virtual void remove(uint64_t id) = 0;
    virtual void clear() = 0;
    virtual Stats stats() const = 0;
};

// Returns nullptr when both host_ram (HostMode::disabled) and disk (disk_dir == nullopt) are disabled.
std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes);

}  // namespace seppia::tier
