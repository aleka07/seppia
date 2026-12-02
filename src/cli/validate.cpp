#include "cli/args.h"
#include "cli/commands.h"
#include "engine/cuda/validate.h"
#include "seppia/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::cli {
namespace {

struct StageMetrics {
    double kl = 0.0;
    double max_diff = 0.0;
    bool top1 = false;
};

struct Totals {
    int stages = 0;
    int top1 = 0;
    double max_kl = 0.0;
    double sum_kl = 0.0;

    void add(const StageMetrics& s) {
        ++stages;
        top1 += s.top1 ? 1 : 0;
        sum_kl += s.kl;
        max_kl = std::max(max_kl, s.kl);
    }
};

constexpr double k_gap_edges[5] = {0.1, 0.25, 0.5, 1.0, 2.0};

struct Gaps {
    std::size_t tokens = 0;
    std::size_t other = 0;
    std::size_t over[5]{};
    std::size_t over_margin = 0;
    double max = 0.0;
};

nlohmann::json load_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return nlohmann::json::parse(in);
}

StageMetrics compare_logits(const nlohmann::json& golden, const std::vector<float>& logits) {
    double mx = -INFINITY;
    int arg = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > mx) {
            mx = logits[i];
            arg = static_cast<int>(i);
        }
    }
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v) - mx);
    const double lse_c = mx + std::log(sum_exp);
    const double lse_g = golden.at("logsumexp").get<double>();
    const auto& ids = golden.at("top_ids");
    const auto& vals = golden.at("top_logits");

    StageMetrics st;
    double p_in = 0.0;
    double q_in = 0.0;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        const int id = ids[k].get<int>();
        const double lp = vals[k].get<double>() - lse_g;
        const double lq = static_cast<double>(logits[static_cast<std::size_t>(id)]) - lse_c;
        const double p = std::exp(lp);
        st.kl += p * (lp - lq);
        p_in += p;
        q_in += std::exp(lq);
        st.max_diff = std::max(st.max_diff,
                               std::fabs(vals[k].get<double>() - static_cast<double>(logits[static_cast<std::size_t>(id)])));
    }
    const double p_rem = std::max(0.0, 1.0 - p_in);
    const double q_rem = std::max(1e-30, 1.0 - q_in);
    if (p_rem > 0.0) st.kl += p_rem * std::log(p_rem / q_rem);
    st.top1 = arg == ids[0].get<int>();
    return st;
}

bool matches_filter(const std::string& name, const std::string& filter) {
    if (filter.empty()) return true;
    for (std::size_t b = 0; b <= filter.size();) {
        const std::size_t e = std::min(filter.find(',', b), filter.size());
        if (e > b && name.find(filter.substr(b, e - b)) != std::string::npos) return true;
        b = e + 1;
    }
    return false;
}

void run_pieces(const Options& opt, const std::vector<nlohmann::json>& cases, Totals& tot) {
    validate::LogitsSession session(opt);
    for (const auto& c : cases) {
        const std::string name = c.at("name").get<std::string>();
        const std::vector<int32_t> ids = c.at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<float> pre_logits = session.prefill_logits(ids);
        const StageMetrics pre = compare_logits(c.at("prefill"), pre_logits);
        tot.add(pre);
        std::printf("%-22s prefill (%5zu tokens): KL %.3e  top1 %s  max|dlogit| %.4f\n",
                    name.c_str(), ids.size(), pre.kl, pre.top1 ? "ok" : "MISS", pre.max_diff);

        double sum_kl = 0.0;
        double max_kl = 0.0;
        double max_diff = 0.0;
        int agree = 0;
        int steps = 0;
        for (const auto& step : c.at("decode")) {
            const std::vector<float> dec_logits = session.decode_logits(
                step.at("input_token").get<int32_t>(), step.at("pos").get<int>());
            const StageMetrics s = compare_logits(step, dec_logits);
            tot.add(s);
            sum_kl += s.kl;
            max_kl = std::max(max_kl, s.kl);
            max_diff = std::max(max_diff, s.max_diff);
            agree += s.top1 ? 1 : 0;
            ++steps;
        }
        std::printf("%-22s decode  (%2d steps):     KL mean %.3e max %.3e  top1 %d/%d  max|dlogit| %.4f\n",
                    name.c_str(), steps, steps ? sum_kl / steps : 0.0, max_kl, agree, steps, max_diff);
    }
}

void run_generate(const Options& opt, const std::vector<nlohmann::json>& cases, Totals& tot) {
    for (const auto& c : cases) {
        auto engine = open_engine(opt);
        const std::string name = c.at("name").get<std::string>();
        const std::vector<int32_t> ids = c.at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<int32_t> want = c.at("greedy_tokens").get<std::vector<int32_t>>();
        std::vector<int32_t> got;
        Sampling greedy;
        greedy.temperature = 0.0f;
        const GenerateStats st = engine->generate(
            Prompt{ids, {}}, static_cast<int>(want.size()), greedy, {},
            [&](std::span<const int32_t> chunk) {
                got.insert(got.end(), chunk.begin(), chunk.end());
                return true;
            });
        std::size_t match = 0;
        while (match < want.size() && match < got.size() && want[match] == got[match]) ++match;
        StageMetrics s;
        s.top1 = match == want.size();
        tot.add(s);
        std::printf("%-22s generate: %zu/%zu greedy tokens match  (prefill %.3f s, decode %.3f s, %d tokens)\n",
                    name.c_str(), match, want.size(), st.prefill_s, st.decode_s, st.generated_tokens);
    }
}

void run_path(Options opt, const std::vector<nlohmann::json>& cases, int path_tokens, bool with_spec,
              double tie_margin, double max_gap_rate, Totals& tot, Gaps& gaps) {
    std::size_t longest = 0;
    for (const auto& c : cases) longest = std::max(longest, c.at("prompt_ids").size());
    const int needed = static_cast<int>(((longest + static_cast<std::size_t>(path_tokens) + 64 + 4095) / 4096) * 4096);
    const int cur = opt.overrides.ctx.has_value() ? opt.overrides.ctx->tokens : 8192;
    opt.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, std::max(cur, needed)};

    std::vector<std::vector<int32_t>> emitted(cases.size());
    for (std::size_t i = 0; i < cases.size(); ++i) {
        Options run_opt = opt;
        run_opt.overrides.drafter = with_spec ? draft::Kind::dspark : draft::Kind::none;
        auto engine = open_engine(run_opt);
        Sampling greedy;
        greedy.temperature = 0.0f;
        const std::vector<int32_t> ids = cases[i].at("prompt_ids").get<std::vector<int32_t>>();
        const GenerateStats st = engine->generate(
            Prompt{ids, {}}, path_tokens, greedy, {},
            [&](std::span<const int32_t> chunk) {
                emitted[i].insert(emitted[i].end(), chunk.begin(), chunk.end());
                return true;
            });
        const std::string name = cases[i].at("name").get<std::string>();
        std::printf("%-22s generated %zu tokens at %.1f tok/s%s\n", name.c_str(), emitted[i].size(),
                    st.decode_s > 0.0 ? static_cast<double>(st.generated_tokens) / st.decode_s : 0.0,
                    with_spec ? (", " + std::to_string(st.spec_rounds) + " rounds").c_str() : "");
    }

    opt.overrides.drafter = draft::Kind::none;
    validate::LogitsSession session(opt);
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const std::string name = cases[i].at("name").get<std::string>();
        const std::vector<int32_t> ids = cases[i].at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<int32_t>& out = emitted[i];
        std::vector<float> logits = session.prefill_logits(ids);

        int other = 0;
        int first = -1;
        double worst = 0.0;
        for (std::size_t k = 0; k < out.size(); ++k) {
            if (k > 0) {
                logits = session.decode_logits(out[k - 1], static_cast<int>(ids.size() + k - 1));
            }
            const int best = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (best == out[k]) continue;
            ++other;
            if (first < 0) first = static_cast<int>(k);
            const double gap = static_cast<double>(logits[static_cast<std::size_t>(best)]) -
                               static_cast<double>(logits[static_cast<std::size_t>(out[k])]);
            worst = std::max(worst, gap);
            for (int e = 0; e < 5; ++e) {
                if (gap > k_gap_edges[e]) ++gaps.over[e];
            }
            if (gap > tie_margin) ++gaps.over_margin;
        }
        gaps.tokens += out.size();
        gaps.other += static_cast<std::size_t>(other);
        gaps.max = std::max(gaps.max, worst);

        StageMetrics s;
        const bool margin_ok = max_gap_rate >= 0.0 || worst <= (with_spec ? tie_margin : 0.0);
        s.top1 = static_cast<int>(out.size()) == path_tokens && margin_ok &&
                 other <= (with_spec ? path_tokens / 20 : 0);
        s.max_diff = worst;
        tot.add(s);
        std::printf("%-22s path: %zu tokens, %d not plain argmax (first at %d), largest gap %.4f logits  %s\n",
                    name.c_str(), out.size(), other, first, worst, s.top1 ? "ok" : "FAIL");
    }
}

}  // namespace

int validate(int argc, char** argv) {
    EngineFlags ef;
    std::string golden = "tests/golden/model";
    std::string cases_filter;
    bool generate_mode = false;
    int path_tokens = 0;
    double tie_margin = 0.5;
    double max_gap_rate = -1.0;
    double max_kl = 0.25;
    double max_mean_kl = 0.01;
    double min_top1 = 0.95;

    ArgParser ap("seppia validate", "Validate logits and greedy generation against golden outputs.");
    add_engine_flags(ap, ef);
    ap.option("--golden", "DIR", "golden directory containing manifest.json", &golden);
    ap.option("--cases", "SUBSTR", "comma-separated case name substrings", &cases_filter);
    ap.flag("--generate", "compare full Engine::generate() greedy tokens", &generate_mode);
    ap.option("--path", "N", "validate N-token greedy path against width-1 logits", &path_tokens);
    ap.option("--tie-margin", "X", "allowed logit gap on --path (default: 0.5)", &tie_margin);
    ap.option("--max-gap-rate", "R", "allowed gaps per 10,000 tokens above --tie-margin", &max_gap_rate);
    ap.option("--max-kl", "X", "per-stage KL limit (default: 0.25)", &max_kl);
    ap.option("--max-mean-kl", "X", "mean KL limit (default: 0.01)", &max_mean_kl);
    ap.option("--min-top1", "F", "minimum top-1 agreement (default: 0.95)", &min_top1);
    ap.parse(argc, argv);

    try {
        Options base = build_engine_options(ap, ef);
        if (base.model_path.empty()) {
            std::cerr << ap.usage() << "seppia validate: error: MODEL path is required\n";
            return 2;
        }
        const std::filesystem::path golden_dir(golden);
        if (!base.edit.ablation_path.has_value()) {
            const std::filesystem::path fallback_ablation = golden_dir / "ablation.safetensors";
            if (std::filesystem::exists(fallback_ablation)) base.edit.ablation_path = fallback_ablation;
        }

        const nlohmann::json manifest = load_json(golden_dir / "manifest.json");
        std::map<std::pair<bool, bool>, std::vector<nlohmann::json>> groups;
        for (const auto& c : manifest.at("cases")) {
            const std::string name = c.at("name").get<std::string>();
            if (!matches_filter(name, cases_filter)) continue;
            groups[{c.at("ablated").get<bool>(), c.at("kv_fp8").get<bool>()}].push_back(
                load_json(golden_dir / c.at("file").get<std::string>()));
        }
        if (groups.empty()) {
            std::printf("no golden cases selected\n");
            return 1;
        }

        Totals tot;
        Gaps gaps;
        const bool with_spec = ef.spec || (ap.given("--drafter") && ef.drafter != "none");
        for (const auto& [key, cases] : groups) {
            Options opt = base;
            opt.preset = gpu::Preset::none;
            if (!key.first) opt.edit.ablation_path.reset();
            opt.overrides.kv = key.second ? kv::Format::fp8 : kv::Format::bf16;
            if (!base.overrides.dense.has_value()) {
                opt.overrides.dense = manifest.value("dense_fp8", true)
                                          ? weights::DenseFormat::fp8
                                          : weights::DenseFormat::bf16;
            }
            if (!ap.given("--ctx")) {
                opt.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, manifest.value("max_ctx", 8192)};
            }
            if (!ap.given("--prefill-chunk")) {
                opt.overrides.prefill_chunk_tokens = manifest.value("prefill_chunk", 2048);
            }
            opt.overrides.has_vision = false;
            opt.overrides.drafter = (generate_mode && with_spec) ? draft::Kind::dspark : draft::Kind::none;

            std::printf("== %s model, %s full-attention KV\n",
                        key.first ? "abliterated" : "original", key.second ? "FP8" : "BF16");
            if (path_tokens > 0) {
                run_path(opt, cases, path_tokens, with_spec, tie_margin, max_gap_rate, tot, gaps);
            } else if (generate_mode) {
                run_generate(opt, cases, tot);
            } else {
                run_pieces(opt, cases, tot);
            }
        }

        const double top1 = tot.stages > 0 ? static_cast<double>(tot.top1) / tot.stages : 0.0;
        const double mean_kl = tot.stages > 0 ? tot.sum_kl / tot.stages : 0.0;
        const bool skip_kl = generate_mode || path_tokens > 0;
        bool ok = (skip_kl || (tot.max_kl <= max_kl && mean_kl <= max_mean_kl)) &&
                  top1 >= (path_tokens > 0 ? 1.0 : min_top1);
        if (path_tokens > 0) {
            const double rate = gaps.tokens > 0
                                    ? 1e4 * static_cast<double>(gaps.over_margin) / static_cast<double>(gaps.tokens)
                                    : 0.0;
            std::printf("gaps: %zu tokens, %zu not plain argmax; above 0.1/0.25/0.5/1/2: %zu/%zu/%zu/%zu/%zu; max %.4f; rate %.2f/10k",
                        gaps.tokens, gaps.other, gaps.over[0], gaps.over[1], gaps.over[2], gaps.over[3], gaps.over[4],
                        gaps.max, rate);
            if (max_gap_rate >= 0.0) {
                ok = ok && rate <= max_gap_rate;
                std::printf(" (limit %.2f)", max_gap_rate);
            }
            std::printf("\n");
        }
        std::printf("%s: %d stages, top1 %.3f, KL mean %.3e max %.3e\n",
                    ok ? "PASS" : "FAIL", tot.stages, top1, mean_kl, tot.max_kl);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia validate: %s\n", e.what());
        return 1;
    }
}

}  // namespace seppia::cli
