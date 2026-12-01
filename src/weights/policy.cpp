#include "seppia/weights_policy.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::weights {
namespace {

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::string ascii_lower(std::string_view s) {
    std::string out(s.size(), '\0');
    for (std::size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

int parse_layer_index(std::string_view token, std::string_view full_entry) {
    if (token.empty()) {
        throw std::invalid_argument("weights::parse_overrides: empty layer index in '" +
                                    std::string(full_entry) + "'");
    }
    int value = -1;
    const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (ec != std::errc{} || ptr != token.data() + token.size() || value < 0 ||
        value >= arch::k_layers) {
        throw std::invalid_argument("weights::parse_overrides: layer index out of range in '" +
                                    std::string(full_entry) + "'");
    }
    return value;
}

std::pair<int, int> parse_layer_range(std::string_view range_sv, std::string_view full_entry) {
    if (range_sv.empty()) return {0, arch::k_layers - 1};
    const std::size_t dash = range_sv.find('-');
    if (dash == std::string_view::npos) {
        const int idx = parse_layer_index(range_sv, full_entry);
        return {idx, idx};
    }
    const int lo = parse_layer_index(range_sv.substr(0, dash), full_entry);
    const int hi = parse_layer_index(range_sv.substr(dash + 1), full_entry);
    if (lo > hi) {
        throw std::invalid_argument("weights::parse_overrides: inverted layer range in '" +
                                    std::string(full_entry) + "'");
    }
    return {lo, hi};
}

void append_runs(std::string& out, std::string_view prefix,
                 const std::array<DenseFormat, arch::k_layers>& formats) {
    int i = 0;
    while (i < arch::k_layers) {
        int j = i + 1;
        while (j < arch::k_layers && formats[static_cast<std::size_t>(j)] ==
                                         formats[static_cast<std::size_t>(i)]) {
            ++j;
        }
        if (!out.empty()) out.push_back(',');
        out.append(prefix);
        out.append(std::to_string(i));
        if (j - 1 > i) {
            out.push_back('-');
            out.append(std::to_string(j - 1));
        }
        out.push_back(':');
        out.append(name_of(formats[static_cast<std::size_t>(i)]));
        i = j;
    }
}

uint64_t fnv1a_byte(uint64_t h, uint8_t b) noexcept {
    constexpr uint64_t k_prime = 1099511628211ULL;
    return (h ^ static_cast<uint64_t>(b)) * k_prime;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

LayerOverrides parse_overrides(std::string_view spec) {
    LayerOverrides out{};
    spec = trim_ascii(spec);
    if (spec.empty()) return out;

    std::size_t pos = 0;
    while (pos <= spec.size()) {
        const std::size_t comma = spec.find(',', pos);
        const std::string_view raw_entry =
            comma == std::string_view::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
        const std::string_view entry = trim_ascii(raw_entry);
        if (entry.empty()) {
            throw std::invalid_argument("weights::parse_overrides: empty entry in '" +
                                        std::string(spec) + "'");
        }
        const std::size_t colon = entry.find(':');
        if (colon == std::string_view::npos || colon == 0 || colon + 1 >= entry.size()) {
            throw std::invalid_argument("weights::parse_overrides: expected target:format in '" +
                                        std::string(entry) + "'");
        }
        const std::string target = ascii_lower(trim_ascii(entry.substr(0, colon)));
        const std::string fmt_str = ascii_lower(trim_ascii(entry.substr(colon + 1)));
        const auto fmt = parse_dense(fmt_str);
        if (!fmt) {
            throw std::invalid_argument("weights::parse_overrides: unknown dense format '" +
                                        fmt_str + "'");
        }

        if (target == "all") {
            out.dense.fill(*fmt);
            out.head = *fmt;
        } else if (target == "head") {
            out.head = *fmt;
        } else if (target == "embed") {
            out.embed = *fmt;
        } else if (target.starts_with("wproj")) {
            const auto [lo, hi] = parse_layer_range(std::string_view(target).substr(5), entry);
            for (int i = lo; i <= hi; ++i) out.wproj[static_cast<std::size_t>(i)] = *fmt;
        } else if (target.starts_with("wo")) {
            const auto [lo, hi] = parse_layer_range(std::string_view(target).substr(2), entry);
            for (int i = lo; i <= hi; ++i) out.wo[static_cast<std::size_t>(i)] = *fmt;
        } else if (target.size() >= 2 && target[0] == 'l') {
            const auto [lo, hi] = parse_layer_range(std::string_view(target).substr(1), entry);
            for (int i = lo; i <= hi; ++i) out.dense[static_cast<std::size_t>(i)] = *fmt;
        } else {
            throw std::invalid_argument("weights::parse_overrides: unknown target '" + target +
                                        "'");
        }

        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

Policy resolve(DenseFormat base_dense, bool is_embed_host, const LayerOverrides& overrides) {
    Policy policy{};
    for (std::size_t i = 0; i < static_cast<std::size_t>(arch::k_layers); ++i) {
        const DenseFormat layer_dense = overrides.dense[i].value_or(base_dense);
        policy.wproj[i] = overrides.wproj[i].value_or(layer_dense);
        policy.wo[i] = overrides.wo[i].value_or(layer_dense);
        policy.w13_expert[i] = ExpertFormat::nvfp4;
        policy.w2_expert[i] = ExpertFormat::nvfp4;
    }
    policy.head = overrides.head.value_or(base_dense);
    policy.embed = overrides.embed.value_or(DenseFormat::bf16);
    policy.is_embed_host = is_embed_host;
    policy.quant_override_dir = overrides.quant_override_dir;
    return policy;
}

std::string summarize(const Policy& policy) {
    const DenseFormat first = policy.wproj[0];
    bool all_same_proj = true;
    bool wproj_equals_wo = true;
    for (std::size_t i = 0; i < static_cast<std::size_t>(arch::k_layers); ++i) {
        if (policy.wproj[i] != policy.wo[i]) wproj_equals_wo = false;
        if (policy.wproj[i] != first || policy.wo[i] != first) all_same_proj = false;
    }

    if (all_same_proj && policy.head == first && policy.embed == DenseFormat::bf16) {
        return std::string(name_of(first));
    }

    std::string out;
    if (wproj_equals_wo) {
        append_runs(out, "L", policy.wproj);
    } else {
        append_runs(out, "wproj", policy.wproj);
        append_runs(out, "wo", policy.wo);
    }
    if (!out.empty()) out.push_back(',');
    out.append("head:");
    out.append(name_of(policy.head));
    if (policy.embed != DenseFormat::bf16) {
        out.append(",embed:");
        out.append(name_of(policy.embed));
    }
    return out;
}

uint64_t hash(const Policy& policy) noexcept {
    constexpr uint64_t k_offset_basis = 14695981039346656037ULL;
    uint64_t h = k_offset_basis;
    for (DenseFormat f : policy.wproj) h = fnv1a_byte(h, static_cast<uint8_t>(f));
    for (DenseFormat f : policy.wo) h = fnv1a_byte(h, static_cast<uint8_t>(f));
    for (ExpertFormat f : policy.w13_expert) h = fnv1a_byte(h, static_cast<uint8_t>(f));
    for (ExpertFormat f : policy.w2_expert) h = fnv1a_byte(h, static_cast<uint8_t>(f));
    h = fnv1a_byte(h, static_cast<uint8_t>(policy.head));
    h = fnv1a_byte(h, static_cast<uint8_t>(policy.embed));
    h = fnv1a_byte(h, static_cast<uint8_t>(policy.quant_override_dir.has_value() ? 1 : 0));
    if (policy.quant_override_dir) {
        const auto& native = policy.quant_override_dir->native();
        const auto* bytes = reinterpret_cast<const uint8_t*>(native.data());
        const std::size_t n = native.size() * sizeof(std::filesystem::path::value_type);
        for (std::size_t i = 0; i < n; ++i) h = fnv1a_byte(h, bytes[i]);
    }
    return splitmix64(h);
}

}  // namespace seppia::weights
