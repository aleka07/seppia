#include "l1_common.h"

#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    std::unique_ptr<Engine> spec_engine;
    try {
        Options opt = make_base_options(*model_path, 4096, true, false);
        opt.overrides.drafter = draft::Kind::dspark;
        spec_engine = open_engine(opt);
    } catch (const std::exception& e) {
        std::printf("SKIP: DSpark drafter unavailable (%s)\n", e.what());
        return seppia::test::k_skip_code;
    }
    if (spec_engine->live_stats().drafter != draft::Kind::dspark) {
        std::printf("SKIP: model opened without DSpark drafter\n");
        return seppia::test::k_skip_code;
    }

    return seppia::test::run("model_drafter", [&] {
        const std::vector<int32_t> prompt = make_random_ids(501, 128);
        const std::vector<int32_t> suffix = make_random_ids(502, 24);
        const Sampling greedy = greedy_sampling();

        const GenOut spec1 = run_generate(*spec_engine, prompt, 32, greedy);
        SEPPIA_TEST_EQ(spec1.tokens.size(), std::size_t{32});
        SEPPIA_TEST_EQ(spec1.stats.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(spec1.stats.spec_rounds > 0);

        // Next turn extending full Turn-1 conversation exercises finish_round() + ReuseMode::extend
        std::vector<int32_t> follow = prompt;
        follow.insert(follow.end(), spec1.tokens.begin(), spec1.tokens.end());
        follow.insert(follow.end(), suffix.begin(), suffix.end());
        const GenOut spec2 = run_generate(*spec_engine, follow, 16, greedy);
        SEPPIA_TEST_EQ(spec2.tokens.size(), std::size_t{16});
        SEPPIA_TEST_EQ(spec2.stats.reuse, ReuseMode::extend);
        SEPPIA_TEST_CHECK(spec2.stats.reused_tokens >= static_cast<int>(prompt.size()));
        spec_engine.reset();

        Options plain_opt = make_base_options(*model_path, 4096, true, false);
        plain_opt.overrides.drafter = draft::Kind::none;
        auto plain_engine = open_engine(plain_opt);
        const GenOut plain1 = run_generate(*plain_engine, prompt, 32, greedy);
        const GenOut plain2 = run_generate(*plain_engine, follow, 16, greedy);

        SEPPIA_TEST_CHECK(spec1.tokens == plain1.tokens);
        SEPPIA_TEST_CHECK(spec2.tokens == plain2.tokens);
        std::printf("PASS model_drafter: DSpark == plain greedy (%d rounds, next-turn reuse=%s)\n",
                    spec1.stats.spec_rounds, std::string(name_of(spec2.stats.reuse)).c_str());
    });
}
