#include "seppia/edit.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "edit/host/parser.h"

#include <cstddef>
#include <memory>
#include <utility>

namespace seppia::edit {
namespace {

const float* resolve_ptr(const std::byte* base, std::size_t offset) noexcept {
    if (offset == k_no_offset) return nullptr;
    return reinterpret_cast<const float*>(base + offset);
}

void delete_device_buffer(void* p) { delete static_cast<cuda::DeviceBuffer*>(p); }

}  // namespace

Plan load(const Settings& settings, Stream stream) {
    const ParsedPlan parsed = parse(settings);
    Plan plan{};
    if (parsed.kind == Kind::none || parsed.blob.empty()) return plan;

    std::unique_ptr<void, void (*)(void*)> owner(new cuda::DeviceBuffer(parsed.blob.size()),
                                                 &delete_device_buffer);
    auto* buf = static_cast<cuda::DeviceBuffer*>(owner.get());
    buf->copy_from_host_async(parsed.blob.data(), parsed.blob.size(), stream);
    cuda::sync_setup(stream);

    const auto* base = static_cast<const std::byte*>(buf->data());
    auto populate = [&](const std::array<VisitOffsets, arch::k_visits>& src,
                        std::array<Visit, arch::k_visits>& dst) {
        for (std::size_t v = 0; v < static_cast<std::size_t>(arch::k_visits); ++v) {
            dst[v].ablation_dir = resolve_ptr(base, src[v].ablation_dir_off);
            dst[v].ablation_detector = resolve_ptr(base, src[v].ablation_detector_off);
            dst[v].ablation_params = resolve_ptr(base, src[v].ablation_params_off);
            dst[v].steer_vec = resolve_ptr(base, src[v].steer_vec_off);
            dst[v].steer_alpha = src[v].steer_alpha;
            dst[v].ablation = src[v].ablation;
        }
    };

    plan.kind = parsed.kind;
    plan.hash = parsed.hash;
    populate(parsed.attn, plan.attn);
    populate(parsed.mlp, plan.mlp);
    plan.device_owner = std::move(owner);
    return plan;
}

}  // namespace seppia::edit
