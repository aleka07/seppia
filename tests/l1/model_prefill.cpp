#include "l1_common.h"

#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    return seppia::test::run("model_prefill", [&] {
        const std::vector<int32_t> prompt = make_random_ids(401, 1500);
        const Sampling greedy = greedy_sampling();

        GenOut out_512, out_2048;
        {
            Options opt = make_base_options(*model_path, 4096, true, false);
            opt.overrides.prefill_chunk_tokens = 512;
            auto engine = open_engine(opt);
            out_512 = run_generate(*engine, prompt, 16, greedy);
        }
        {
            Options opt = make_base_options(*model_path, 4096, true, false);
            opt.overrides.prefill_chunk_tokens = 2048;
            auto engine = open_engine(opt);
            out_2048 = run_generate(*engine, prompt, 16, greedy);
        }

        SEPPIA_TEST_EQ(out_512.tokens.size(), std::size_t{16});
        SEPPIA_TEST_EQ(out_2048.tokens.size(), std::size_t{16});
        SEPPIA_TEST_EQ(out_512.tokens[0], out_2048.tokens[0]);
        SEPPIA_TEST_CHECK(out_512.tokens == out_2048.tokens);
        std::printf("PASS model_prefill: chunk 512 vs 2048 matched (%zu tokens)\n",
                    out_512.tokens.size());
    });
}
