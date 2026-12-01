#pragma once

#include "seppia/arch.h"
#include "seppia/edit_visit.h"
#include "seppia/types.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

namespace seppia::edit {

enum class Kind : uint8_t {
    none,
    ablation,
    steer,
    combined,
};

inline constexpr auto k_kind_names = std::to_array<std::pair<std::string_view, Kind>>({
    {"none", Kind::none},
    {"ablation", Kind::ablation},
    {"steer", Kind::steer},
    {"combined", Kind::combined},
});

constexpr std::string_view name_of(Kind kind) noexcept { return lookup_name(k_kind_names, kind); }

struct Settings {
    std::optional<std::filesystem::path> ablation_path;
    std::optional<std::filesystem::path> steer_path;
    float steer_scale = 1.0f;
};

// Concrete move-only owner; explicit move clears moved-from pointers so they can never dangle.
struct Plan {
    Kind kind = Kind::none;
    uint64_t hash = 0;
    std::array<Visit, arch::k_visits> attn{};
    std::array<Visit, arch::k_visits> mlp{};
    std::unique_ptr<void, void (*)(void*)> device_owner{nullptr, +[](void*) {}};

    Plan() noexcept = default;
    ~Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;

    Plan(Plan&& other) noexcept
        : kind(std::exchange(other.kind, Kind::none)),
          hash(std::exchange(other.hash, 0)),
          attn(std::exchange(other.attn, {})),
          mlp(std::exchange(other.mlp, {})),
          device_owner(std::move(other.device_owner)) {}

    Plan& operator=(Plan&& other) noexcept {
        if (this != &other) {
            kind = std::exchange(other.kind, Kind::none);
            hash = std::exchange(other.hash, 0);
            attn = std::exchange(other.attn, {});
            mlp = std::exchange(other.mlp, {});
            device_owner = std::move(other.device_owner);
        }
        return *this;
    }

    bool is_active() const noexcept { return kind != Kind::none; }
};

Plan load(const Settings& settings, Stream stream);

}  // namespace seppia::edit
