#include "l1_common.h"

#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    return seppia::test::run("model_reuse", [&] {
        Options opt = make_base_options(*model_path, 4096, true, false);
        opt.overrides.prefill_chunk_tokens = 512;
        opt.tier.host_mode = tier::HostMode::fixed_bytes;
        opt.tier.host_budget_bytes = std::size_t{2048} << 20;
        opt.tier.min_park_tokens = 256;
        auto engine = open_engine(opt);

        const std::vector<int32_t> prompt_a = make_random_ids(201, 600);
        const std::vector<int32_t> prompt_b = make_random_ids(202, 400);
        const std::vector<int32_t> prompt_other = make_random_ids(203, 128);
        const std::vector<int32_t> suffix = make_random_ids(204, 24);
        const Sampling greedy = greedy_sampling();

        // Reference: fresh ReuseMode::none on prompt_a, then follow_a with ReuseMode::none
        const GenOut ref_a = run_generate(*engine, prompt_a, 16, greedy);
        SEPPIA_TEST_EQ(ref_a.stats.reuse, ReuseMode::none);
        SEPPIA_TEST_EQ(ref_a.tokens.size(), std::size_t{16});

        std::vector<int32_t> follow_a = prompt_a;
        follow_a.insert(follow_a.end(), ref_a.tokens.begin(), ref_a.tokens.begin() + 2);
        follow_a.insert(follow_a.end(), suffix.begin(), suffix.end());

        // Strict extension of prompt_a (ReuseMode::extend)
        (void)run_generate(*engine, prompt_other, 4, greedy);
        (void)run_generate(*engine, prompt_a, 0, greedy);
        const GenOut ext_out = run_generate(*engine, follow_a, 24, greedy);
        SEPPIA_TEST_EQ(ext_out.stats.reuse, ReuseMode::extend);
        SEPPIA_TEST_EQ(ext_out.stats.reused_tokens, static_cast<int>(prompt_a.size()));

        // Checkpoint restore (ReuseMode::checkpoint): decode moved past prompt_a, then follow_a rewinds to checkpoint
        (void)run_generate(*engine, prompt_other, 4, greedy);
        const GenOut gen_a = run_generate(*engine, prompt_a, 32, greedy);
        SEPPIA_TEST_EQ(gen_a.tokens.size(), std::size_t{32});
        const GenOut ckpt_out = run_generate(*engine, follow_a, 24, greedy);
        SEPPIA_TEST_EQ(ckpt_out.stats.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(ckpt_out.stats.reused_tokens, static_cast<int>(prompt_a.size()));
        SEPPIA_TEST_CHECK(ckpt_out.tokens == ext_out.tokens);

        // Fresh ReuseMode::none baseline for follow_a (clear state via prompt_other with no matching prefix)
        (void)run_generate(*engine, prompt_other, 4, greedy);
        opt.tier.host_mode = tier::HostMode::disabled;
        engine.reset();
        auto fresh_engine = open_engine(opt);
        const GenOut none_out = run_generate(*fresh_engine, follow_a, 24, greedy);
        SEPPIA_TEST_EQ(none_out.stats.reuse, ReuseMode::none);
        SEPPIA_TEST_CHECK(none_out.tokens == ext_out.tokens);
        SEPPIA_TEST_CHECK(none_out.tokens == ckpt_out.tokens);
        fresh_engine.reset();

        // Parked host-RAM reuse (ReuseMode::parked): A -> B (parks A) -> follow_a (restores A)
        opt.tier.host_mode = tier::HostMode::fixed_bytes;
        auto park_engine = open_engine(opt);
        const GenOut pa = run_generate(*park_engine, prompt_a, 16, greedy);
        SEPPIA_TEST_CHECK(pa.tokens == ref_a.tokens);
        (void)run_generate(*park_engine, prompt_b, 8, greedy);
        const GenOut park_out = run_generate(*park_engine, follow_a, 24, greedy);
        SEPPIA_TEST_EQ(park_out.stats.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(park_out.stats.reused_tokens, static_cast<int>(prompt_a.size()));
        SEPPIA_TEST_CHECK(park_out.tokens == none_out.tokens);

        std::printf("PASS model_reuse: none == extend == checkpoint == parked (%zu tokens)\n",
                    none_out.tokens.size());
    });
}
