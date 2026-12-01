#pragma once

#include "seppia/arch.h"
#include "seppia/weights.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace seppia::weights {

struct LayerOverrides {
    std::array<std::optional<DenseFormat>, arch::k_layers> dense{};
    std::array<std::optional<DenseFormat>, arch::k_layers> wproj{};
    std::array<std::optional<DenseFormat>, arch::k_layers> wo{};
    std::optional<DenseFormat> head;
    std::optional<DenseFormat> embed;
    std::optional<std::filesystem::path> quant_override_dir;
};

struct Policy {
    std::array<DenseFormat, arch::k_layers> wproj{};
    std::array<DenseFormat, arch::k_layers> wo{};
    std::array<ExpertFormat, arch::k_layers> w13_expert{};
    std::array<ExpertFormat, arch::k_layers> w2_expert{};
    DenseFormat head = DenseFormat::bf16;
    DenseFormat embed = DenseFormat::bf16;
    bool is_embed_host = false;
    std::optional<std::filesystem::path> quant_override_dir;

    bool operator==(const Policy&) const = default;
};

LayerOverrides parse_overrides(std::string_view spec);

// Populates wproj/wo/head/embed and Safetensors default experts. Checkpoint loaders (GGUF and
// Safetensors MXFP8) overwrite actual per-tensor formats before calling hash().
Policy resolve(DenseFormat base_dense, bool is_embed_host,
               const LayerOverrides& overrides);
std::string summarize(const Policy& policy);
// Hashes output-affecting weight formats and quant_override_dir->native() (excludes is_embed_host placement).
uint64_t hash(const Policy& policy) noexcept;

}  // namespace seppia::weights
