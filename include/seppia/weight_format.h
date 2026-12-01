#pragma once

// [Agent] Seam 5 (weight format & container): unified descriptors for dense matrices, MoE
// experts (separate w13/w2 formats for mixed GGUF Q4_K_M), per-layer policies, and container
// storage types (Safetensors + GGUF v3). Adding a quant or container edits only src/core/host/,
// src/model/{name_map,weights}.cpp, and src/kernels/{dense,moe}/; prefill/decoder/serve stay untouched.

#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <utility>

namespace seppia {

enum class ContainerKind : uint8_t {
    safetensors,
    gguf,
};

enum class StorageType : uint8_t {
    f32,
    f16,
    bf16,
    fp8_e4m3,
    u8,
    i8,
    i32,
    i64,
    q4_0,
    q5_0,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    nvfp4_ggml,
};

enum class DenseFormat : uint8_t {
    bf16,
    fp8,
    int8,
    int4,
    q4_0,
    q5_0,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
};

inline constexpr std::array<std::pair<std::string_view, DenseFormat>, 13> dense_format_names{{
    {"bf16", DenseFormat::bf16},
    {"fp8", DenseFormat::fp8},
    {"int8", DenseFormat::int8},
    {"int4", DenseFormat::int4},
    {"q4_0", DenseFormat::q4_0},
    {"q5_0", DenseFormat::q5_0},
    {"q8_0", DenseFormat::q8_0},
    {"q4_k", DenseFormat::q4_k},
    {"q5_k", DenseFormat::q5_k},
    {"q6_k", DenseFormat::q6_k},
    {"iq4_nl", DenseFormat::iq4_nl},
    {"iq4_xs", DenseFormat::iq4_xs},
    {"mxfp4", DenseFormat::mxfp4},
}};

enum class ExpertFormat : uint8_t {
    nvfp4,
    mxfp8,
    bf16,
    fp8,
    int8,
    q4_0,
    q5_0,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
};

inline constexpr std::array<std::pair<std::string_view, ExpertFormat>, 14> expert_format_names{{
    {"nvfp4", ExpertFormat::nvfp4},
    {"mxfp8", ExpertFormat::mxfp8},
    {"bf16", ExpertFormat::bf16},
    {"fp8", ExpertFormat::fp8},
    {"int8", ExpertFormat::int8},
    {"q4_0", ExpertFormat::q4_0},
    {"q5_0", ExpertFormat::q5_0},
    {"q8_0", ExpertFormat::q8_0},
    {"q4_k", ExpertFormat::q4_k},
    {"q5_k", ExpertFormat::q5_k},
    {"q6_k", ExpertFormat::q6_k},
    {"iq4_nl", ExpertFormat::iq4_nl},
    {"iq4_xs", ExpertFormat::iq4_xs},
    {"mxfp4", ExpertFormat::mxfp4},
}};

enum class GateUpLayout : uint8_t {
    interleaved,  // even row 2i = gate i, odd row 2i+1 = up i (safetensors & re-ordered NVFP4)
    split,        // contiguous [gate 0..I-1 | up 0..I-1] (GGUF K-quant experts)
};

// [Agent] Optional per-layer overrides parsed from --layer-policy (e.g.
// "0-5:int8,6-17:bf16,18-23:int8,head:int8"). Precedence at load:
//   1. Profile default dense format fills all layers + head.
//   2. Any non-nullopt entry in LayerPolicyOverrides overrides that layer/head/embed.
//   3. For heterogeneous GGUFs, each tensor's native ggml type is kept unless quantized on load.
struct LayerPolicyOverrides {
    std::array<std::optional<DenseFormat>, kPhysicalLayers> dense{};
    std::optional<DenseFormat> head;
    std::optional<DenseFormat> embed;
    std::optional<std::filesystem::path> quant_override_dir;  // optional external GPTQ INT4 dir
};

// [Agent] Resolved per-layer dense & expert format plan after combining profile, overrides,
// and checkpoint metadata. One resolved source of truth passed to load_weights().
struct WeightPolicy {
    std::array<DenseFormat, kPhysicalLayers> dense{};
    std::array<ExpertFormat, kPhysicalLayers> w13_expert{};
    std::array<ExpertFormat, kPhysicalLayers> w2_expert{};
    DenseFormat head = DenseFormat::bf16;
    DenseFormat embed = DenseFormat::bf16;
    bool is_embed_host = false;
    std::optional<std::filesystem::path> quant_override_dir;

    bool operator==(const WeightPolicy&) const = default;
};

// [Agent] Runtime descriptor for one dense matrix (wproj, wo, unembed, or drafter).
// Format is always explicit; scales/zeros/group_size are null/nullopt when unused.
struct DenseWeight {
    const void* data = nullptr;
    const void* scales = nullptr;      // fp32[rows] for fp8/int8; fp16[rows, cols/g] for int4
    const void* zeros = nullptr;       // optional packed 4-bit group zeros for asymmetric int4
    const int32_t* row_map = nullptr;  // optional shortlist indirection
    int rows = 0;
    int cols = 0;
    std::optional<int> group_size;     // e.g. 128 for GPTQ INT4; nullopt for per-row or ggml blocks
    DenseFormat format = DenseFormat::bf16;
};

// [Agent] Runtime descriptor for one layer's 128 routed MoE experts.
// w13_format and w2_format are independent so GGUF Q4_K_M (w13=Q4_K, w2=Q5_0/Q8_0) fits natively.
struct ExpertWeight {
    const void* w13 = nullptr;
    const void* w13_scale = nullptr;
    const float* w13_factor = nullptr;
    const void* w2 = nullptr;
    const void* w2_scale = nullptr;
    const float* w2_factor = nullptr;
    ExpertFormat w13_format = ExpertFormat::nvfp4;
    ExpertFormat w2_format = ExpertFormat::nvfp4;
    GateUpLayout gate_up = GateUpLayout::interleaved;
};

constexpr std::string_view dense_format_name(DenseFormat fmt) noexcept {
    for (const auto& [name, val] : dense_format_names) {
        if (val == fmt) return name;
    }
    return "unknown";
}

constexpr std::optional<DenseFormat> parse_dense_format(std::string_view s) noexcept {
    for (const auto& [name, val] : dense_format_names) {
        if (name == s) return val;
    }
    return std::nullopt;
}

constexpr std::string_view expert_format_name(ExpertFormat fmt) noexcept {
    for (const auto& [name, val] : expert_format_names) {
        if (val == fmt) return name;
    }
    return "unknown";
}

constexpr std::optional<ExpertFormat> parse_expert_format(std::string_view s) noexcept {
    for (const auto& [name, val] : expert_format_names) {
        if (name == s) return val;
    }
    return std::nullopt;
}

// Parse "0-5:int8,6-17:bf16,18-23:int8,head:int8" into LayerPolicyOverrides.
// Throws std::invalid_argument on malformed syntax or out-of-range layer index.
LayerPolicyOverrides parse_layer_policy(std::string_view spec);

// Resolve uniform base format + optional layer overrides into a complete WeightPolicy.
WeightPolicy resolve_weight_policy(DenseFormat base_dense, bool is_embed_host,
                                   const LayerPolicyOverrides& overrides) noexcept;

// Exact storage bytes for `n_elements` of `type`, or nullopt if `n_elements` does not divide block size.
constexpr std::optional<size_t> storage_type_bytes(StorageType type, size_t n_elements) noexcept {
    size_t qk = 1;
    size_t block_bytes = 0;
    switch (type) {
        case StorageType::f32:        qk = 1;   block_bytes = 4;   break;
        case StorageType::f16:        qk = 1;   block_bytes = 2;   break;
        case StorageType::bf16:       qk = 1;   block_bytes = 2;   break;
        case StorageType::fp8_e4m3:   qk = 1;   block_bytes = 1;   break;
        case StorageType::u8:         qk = 1;   block_bytes = 1;   break;
        case StorageType::i8:         qk = 1;   block_bytes = 1;   break;
        case StorageType::i32:        qk = 1;   block_bytes = 4;   break;
        case StorageType::i64:        qk = 1;   block_bytes = 8;   break;
        case StorageType::q4_0:       qk = 32;  block_bytes = 18;  break;
        case StorageType::q5_0:       qk = 32;  block_bytes = 22;  break;
        case StorageType::q8_0:       qk = 32;  block_bytes = 34;  break;
        case StorageType::q4_k:       qk = 256; block_bytes = 144; break;
        case StorageType::q5_k:       qk = 256; block_bytes = 176; break;
        case StorageType::q6_k:       qk = 256; block_bytes = 210; break;
        case StorageType::iq4_nl:     qk = 32;  block_bytes = 18;  break;
        case StorageType::iq4_xs:     qk = 256; block_bytes = 136; break;
        case StorageType::mxfp4:      qk = 32;  block_bytes = 17;  break;
        case StorageType::nvfp4_ggml: qk = 64;  block_bytes = 36;  break;
    }
    if (block_bytes == 0 || (n_elements % qk) != 0) return std::nullopt;
    return (n_elements / qk) * block_bytes;
}

}  // namespace seppia
