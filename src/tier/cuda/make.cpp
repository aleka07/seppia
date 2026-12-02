#include "seppia/tier.h"

#include "core/cuda/check.h"
#include "core/host/os.h"
#include "core/host/perf.h"
#include "tier/host/disk.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::tier {

std::unique_ptr<Store> make_host_ram(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier);

namespace {

template <class SpanT>
std::size_t validate_spans(std::span<const SpanT> spans, const char* op) {
    std::size_t total_bytes = 0;
    for (const SpanT& s : spans) {
        if (s.effective_stride_bytes() < s.row_bytes) {
            throw std::invalid_argument(std::string("tier::CudaDisk::") + op +
                                        ": stride_bytes < row_bytes");
        }
        if (s.rows > 0 && s.row_bytes > std::numeric_limits<std::size_t>::max() / s.rows) {
            throw std::invalid_argument(std::string("tier::CudaDisk::") + op +
                                        ": span byte count overflow");
        }
        const std::size_t packed = s.packed_bytes();
        if (packed > 0 && s.ptr == nullptr) {
            throw std::invalid_argument(std::string("tier::CudaDisk::") + op +
                                        ": non-empty span has null pointer");
        }
        if (packed > std::numeric_limits<std::size_t>::max() - total_bytes) {
            throw std::invalid_argument(std::string("tier::CudaDisk::") + op +
                                        ": total span bytes overflow");
        }
        total_bytes += packed;
    }
    return total_bytes;
}

class CudaDisk final : public Store {
  public:
    explicit CudaDisk(std::unique_ptr<Store> inner) : inner_(std::move(inner)) {}

    Kind kind() const noexcept override { return inner_->kind(); }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                           int min_tokens) const override {
        return inner_->find_prefix(prompt, min_tokens);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override { return inner_->meta(id); }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream) override {
        const std::size_t total_bytes = validate_spans(src, "park");
        std::vector<std::byte> host(total_bytes);
        std::byte* dst = host.data();
        for (const ConstDeviceSpan& s : src) {
            const std::size_t packed = s.packed_bytes();
            if (packed == 0) continue;
            if (s.rows == 1 || s.effective_stride_bytes() == s.row_bytes) {
                CUDA_CHECK(cudaMemcpyAsync(dst, s.ptr, packed, cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(dst, s.row_bytes, s.ptr, s.effective_stride_bytes(),
                                             s.row_bytes, s.rows, cudaMemcpyDeviceToHost, stream));
            }
            dst += packed;
        }
        if (total_bytes > 0) cuda::sync_download(stream);
        return inner_->park_bytes(std::move(entry), host);
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "restore");
        const auto m = inner_->meta(id);
        if (!m) return false;
        if (dst_bytes != m->payload_bytes) {
            throw std::invalid_argument("tier::CudaDisk::restore: dst bytes mismatch payload_bytes");
        }

        std::vector<std::byte> host(dst_bytes);
        if (!inner_->restore_bytes(id, host)) return false;

        const std::byte* src = host.data();
        for (const DeviceSpan& s : dst) {
            const std::size_t packed = s.packed_bytes();
            if (packed == 0) continue;
            if (s.rows == 1 || s.effective_stride_bytes() == s.row_bytes) {
                CUDA_CHECK(cudaMemcpyAsync(s.ptr, src, packed, cudaMemcpyHostToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(s.ptr, s.effective_stride_bytes(), src, s.row_bytes,
                                             s.row_bytes, s.rows, cudaMemcpyHostToDevice, stream));
            }
            src += packed;
        }
        if (dst_bytes > 0) cuda::sync_setup(stream);
        return true;
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob) override {
        return inner_->park_bytes(std::move(entry), blob);
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        return inner_->restore_bytes(id, out_blob);
    }

    void remove(uint64_t id) override { inner_->remove(id); }
    void clear() override { inner_->clear(); }
    Stats stats() const override { return inner_->stats(); }

  private:
    std::unique_ptr<Store> inner_;
};

}

std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes) {
    const bool has_disk = settings.disk_dir.has_value() && !settings.disk_dir->empty() &&
                          settings.disk_budget_bytes.has_value() && *settings.disk_budget_bytes > 0;
    if (settings.host_mode == HostMode::disabled && !has_disk) return nullptr;

    auto make_disk_tier = [&]() -> std::unique_ptr<Store> {
        if (!has_disk) return nullptr;
        return std::make_unique<CudaDisk>(
            disk::open(*settings.disk_dir, *settings.disk_budget_bytes, fingerprint));
    };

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

    if (host_budget_bytes == 0) return make_disk_tier();

    try {
        return make_host_ram(host_budget_bytes, make_disk_tier());
    } catch (const std::exception&) {
        if (settings.host_mode == HostMode::fixed_bytes) throw;
        perf::state().note("tier_host_disabled", "auto host KV parking disabled (unable to pin RAM)");
        return make_disk_tier();
    }
}

}
