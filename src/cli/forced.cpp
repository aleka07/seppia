#include "cli/forced.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::cli {

std::vector<ForcedItem> load_forced_items(const std::filesystem::path& path, int skip, int limit) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open forced file: " + path.string());
    std::vector<ForcedItem> out;
    int index = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        if (index++ < skip) continue;
        const auto j = nlohmann::json::parse(line);
        out.push_back(ForcedItem{
            j.at("name").get<std::string>(),
            j.at("prompt").get<std::vector<int32_t>>(),
            j.at("output").get<std::vector<int32_t>>(),
        });
        if (limit > 0 && static_cast<int>(out.size()) >= limit) break;
    }
    return out;
}

std::string run_forced(Engine& engine, const std::filesystem::path& path, double temperature,
                       int skip, int items, const std::filesystem::path& trace_path,
                       int free_seed) {
    const std::vector<ForcedItem> list = load_forced_items(path, skip, items);
    const bool is_free = free_seed >= 0;

    long total_items = 0;
    long total_tokens = 0;
    long total_rounds = 0;
    long total_accepted = 0;
    double total_decode_s = 0.0;
    nlohmann::ordered_json per_item = nlohmann::ordered_json::object();

    for (const ForcedItem& it : list) {
        if (it.output.size() < 2) continue;
        Sampling sampling;
        sampling.temperature = static_cast<float>(temperature);
        sampling.seed = is_free ? static_cast<uint64_t>(free_seed) : uint64_t{0};
        if (!is_free) sampling.forced = it.output;

        const Prompt prompt{it.prompt, {}};
        const GenerateStats st = engine.generate(
            prompt, static_cast<int>(it.output.size()), sampling, {},
            [](std::span<const int32_t>) { return true; });

        const long decode_tokens = std::max<long>(0, st.generated_tokens - 1);
        const double tok_s = st.decode_s > 0.0 ? static_cast<double>(decode_tokens) / st.decode_s : 0.0;
        std::printf("%-28s %6ld tok  %7.1f tok/s", it.name.c_str(), decode_tokens, tok_s);
        if (st.spec_rounds > 0) {
            const double tpv = static_cast<double>(st.spec_accepted_tokens + st.spec_rounds) /
                               static_cast<double>(st.spec_rounds);
            std::printf("  %5.2f tok/verify", tpv);
        }
        std::printf("\n");
        std::fflush(stdout);

        nlohmann::ordered_json item_json;
        item_json["tokens"] = decode_tokens;
        item_json["decode_s"] = st.decode_s;
        item_json["tok_s"] = tok_s;
        if (st.spec_rounds > 0) {
            item_json["rounds"] = st.spec_rounds;
            item_json["accepted_tokens"] = st.spec_accepted_tokens;
            item_json["tokens_per_verify"] =
                static_cast<double>(st.spec_accepted_tokens + st.spec_rounds) /
                static_cast<double>(st.spec_rounds);
        }
        per_item[it.name] = item_json;

        if (!trace_path.empty()) {
            nlohmann::ordered_json row = item_json;
            row["item"] = it.name;
            if (is_free) row["free_seed"] = free_seed;
            std::ofstream(trace_path, std::ios::app) << row.dump() << "\n";
        }

        ++total_items;
        total_tokens += decode_tokens;
        total_decode_s += st.decode_s;
        total_rounds += st.spec_rounds;
        total_accepted += st.spec_accepted_tokens;
    }

    const double total_tok_s = total_decode_s > 0.0 ? static_cast<double>(total_tokens) / total_decode_s : 0.0;
    std::printf("%-28s %6ld tok  %7.1f tok/s", "TOTAL", total_tokens, total_tok_s);
    if (total_rounds > 0) {
        const double tpv = static_cast<double>(total_accepted + total_rounds) / static_cast<double>(total_rounds);
        std::printf("  %5.2f tok/verify", tpv);
    }
    std::printf("\n");
    std::fflush(stdout);

    nlohmann::ordered_json summary;
    summary["file"] = path.string();
    summary["items"] = total_items;
    if (is_free) {
        summary["free_seed"] = free_seed;
        summary["temperature"] = temperature;
    }
    summary["total"]["tokens"] = total_tokens;
    summary["total"]["tok_s"] = total_tok_s;
    if (total_rounds > 0) {
        summary["total"]["rounds"] = total_rounds;
        summary["total"]["accepted_tokens"] = total_accepted;
        summary["total"]["tokens_per_verify"] =
            static_cast<double>(total_accepted + total_rounds) / static_cast<double>(total_rounds);
    }
    summary["per_item"] = std::move(per_item);
    return summary.dump();
}

}  // namespace seppia::cli
