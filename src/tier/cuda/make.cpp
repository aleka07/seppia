#include "seppia/tier.h"

#include "core/host/os.h"
#include "core/host/perf.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

namespace seppia::tier {

std::unique_ptr<Store> make_host_ram(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier);

std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes) {
    (void)fingerprint;
    if (settings.host_mode == HostMode::disabled && !settings.disk_dir) return nullptr;

    std::size_t host_budget_bytes = 0;
    if (settings.host_mode == HostMode::fixed_bytes) {
        host_budget_bytes = settings.host_budget_bytes;
    } else if (settings.host_mode == HostMode::auto_size) {
        constexpr std::size_t k_fallback_ram_bytes = std::size_t{16} << 30;
        constexpr std::size_t k_32_gib = std::size_t{32} << 30;
        const std::size_t ram =
            os::ram_total_bytes() > 0 ? os::ram_total_bytes() : k_fallback_ram_bytes;
        const std::size_t half_ram = ram / 2;
        const std::size_t quarter_cap = std::min(ram / 4, k_32_gib);
        const std::size_t two_full =
            full_snapshot_bytes > std::numeric_limits<std::size_t>::max() / 2
                ? half_ram
                : 2 * full_snapshot_bytes;
        host_budget_bytes = std::min(std::max(two_full, quarter_cap), half_ram);
    }

    if (host_budget_bytes == 0) return nullptr;

    try {
        return make_host_ram(host_budget_bytes, nullptr);
    } catch (const std::exception&) {
        if (settings.host_mode == HostMode::fixed_bytes) throw;
        perf::state().note("tier_host_disabled", "auto host KV parking disabled (unable to pin RAM)");
        return nullptr;
    }
}

}  // namespace seppia::tier
