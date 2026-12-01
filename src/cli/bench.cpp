#include "cli/args.h"
#include "cli/commands.h"
#include "cli/forced.h"
#include "seppia/engine.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace seppia::cli {
namespace {

const std::vector<std::pair<std::string, std::string>> k_bench_prompts = {
    {"chat", "Explain how a hash map handles collisions, with a short Python example."},
    {"code", "Write a Python module implementing an LRU cache with O(1) get/put, type hints and unit tests."},
};

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return n % 2 == 1 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

}  // namespace

int bench(int argc, char** argv) {
    EngineFlags ef;
    int tokens = 512;
    int runs = 3;
    int long_prompt = 0;
    int forced_items = 0;
    int forced_skip = 0;
    int forced_free = -1;
    double temperature = 0.0;
    std::string effort = "low";
    std::string forced;
    std::string forced_trace;

    ArgParser ap("seppia bench", "End-to-end prefill and decode throughput benchmark.");
    add_engine_flags(ap, ef);
    ap.option("--tokens", "N", "maximum tokens generated per run (default: 512)", &tokens);
    ap.option("--runs", "N", "repetitions per prompt (default: 3)", &runs);
    ap.option("--effort", "LEVEL", "reasoning effort (default: low)", &effort);
    ap.option("--temperature", "F", "sampling temperature (default: 0.0)", &temperature);
    ap.option("--long-prompt", "N", "also time prefill of a synthetic N-token prompt", &long_prompt);
    ap.option("--forced", "FILE", "JSONL file for teacher-forced replay", &forced);
    ap.option("--forced-items", "N", "replay at most N items from --forced", &forced_items);
    ap.option("--forced-skip", "N", "skip first N items from --forced", &forced_skip);
    ap.option("--forced-trace", "FILE", "append per-item JSONL trace to FILE", &forced_trace);
    ap.option("--forced-free", "SEED", "sample freely from --forced prompts with SEED", &forced_free);
    ap.parse(argc, argv);

    try {
        const Options options = build_engine_options(ap, ef);
        if (options.model_path.empty()) {
            std::cerr << ap.usage() << "seppia bench: error: MODEL path is required\n";
            return 2;
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto engine = open_engine(options);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const LiveStats live = engine->live_stats();
        std::printf("load+capture %.1fs, GPU %.2f GB (%s)\n", load_s,
                    static_cast<double>(live.vram_used_bytes) / 1e9, live.gpu_name.c_str());
        std::fflush(stdout);

        if (!forced.empty()) {
            const std::string out = run_forced(*engine, forced, temperature, forced_skip, forced_items,
                                               forced_trace, forced_free);
            std::printf("%s\n", out.c_str());
            return 0;
        }

        const text::ChatFormat fmt = text::ChatFormat::load(options.model_path);
        const text::Tokenizer& tok = fmt.tokenizer();
        const std::vector<int32_t> stop = fmt.stop_ids();

        nlohmann::ordered_json report = nlohmann::ordered_json::object();
        for (const auto& [name, prompt_text] : k_bench_prompts) {
            text::ChatOptions chat_opts;
            chat_opts.reasoning_effort = effort;
            const nlohmann::ordered_json messages =
                nlohmann::ordered_json::array({{{"role", "user"}, {"content", prompt_text}}});
            const std::vector<int32_t> ids = fmt.render(messages, nlohmann::ordered_json(), chat_opts).ids;

            std::vector<double> rates;
            GenerateStats last{};
            for (int r = 0; r < runs; ++r) {
                std::vector<int32_t> out_ids;
                Sampling sampling;
                sampling.temperature = static_cast<float>(temperature);
                sampling.seed = static_cast<uint64_t>(r);
                last = engine->generate(
                    Prompt{ids, {}}, tokens, sampling, stop,
                    [&](std::span<const int32_t> chunk) {
                        out_ids.insert(out_ids.end(), chunk.begin(), chunk.end());
                        return true;
                    });
                const double tok_s =
                    last.decode_s > 0.0 ? static_cast<double>(std::max(0, last.generated_tokens - 1)) / last.decode_s : 0.0;
                rates.push_back(tok_s);
                if (r == 0) {
                    if (out_ids.size() > 120) out_ids.resize(120);
                    std::printf("--- %s: %s\n", name.c_str(), tok.decode_lossy(out_ids).c_str());
                    std::fflush(stdout);
                }
            }

            const double med = median(rates);
            nlohmann::ordered_json entry;
            entry["decode_tok_s"] = med;
            entry["runs"] = rates;
            if (last.spec_rounds > 0) {
                entry["spec"] = {
                    {"rounds", last.spec_rounds},
                    {"accepted_tokens", last.spec_accepted_tokens},
                    {"tokens_per_verify",
                     static_cast<double>(last.spec_accepted_tokens + last.spec_rounds) /
                         static_cast<double>(last.spec_rounds)},
                };
            }
            report[name] = std::move(entry);

            std::printf("%s: decode %.1f tok/s", name.c_str(), med);
            if (last.spec_rounds > 0) {
                std::printf(", %.2f tok/verify",
                            static_cast<double>(last.spec_accepted_tokens + last.spec_rounds) /
                                static_cast<double>(last.spec_rounds));
            }
            std::printf("\n");
            std::fflush(stdout);
        }

        if (long_prompt > 0) {
            std::ifstream in(__FILE__, std::ios::binary);
            std::ostringstream ss;
            ss << in.rdbuf();
            const std::vector<int32_t> once = tok.encode(ss.str(), true);
            std::vector<int32_t> ids;
            while (static_cast<int>(ids.size()) < long_prompt && !once.empty()) {
                ids.insert(ids.end(), once.begin(), once.end());
            }
            ids.resize(std::min<std::size_t>(ids.size(), static_cast<std::size_t>(long_prompt)));
            Sampling greedy;
            greedy.temperature = 0.0f;
            const GenerateStats st = engine->generate(
                Prompt{ids, {}}, 1, greedy, {}, [](std::span<const int32_t>) { return true; });
            const double tok_s = st.prefill_s > 0.0 ? static_cast<double>(ids.size()) / st.prefill_s : 0.0;
            report["prefill"] = {{"tokens", ids.size()}, {"tok_s", tok_s}};
            std::printf("prefill %zu tokens: %.0f tok/s\n", ids.size(), tok_s);
            std::fflush(stdout);
        }

        std::printf("%s\n", report.dump().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia bench: %s\n", e.what());
        return 1;
    }
}

}  // namespace seppia::cli
