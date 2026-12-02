#include "l1_common.h"

#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    return seppia::test::run("model_decode_graph", [&] {
        const std::vector<int32_t> p1 = make_random_ids(301, 48);
        const std::vector<int32_t> p2 = make_random_ids(302, 256);
        const Sampling greedy = greedy_sampling();

        GenOut eager1, eager2;
        {
            Options opt = make_base_options(*model_path, 4096, false, false);
            auto engine = open_engine(opt);
            eager1 = run_generate(*engine, p1, 32, greedy);
            eager2 = run_generate(*engine, p2, 32, greedy);
        }

        GenOut graph1, graph2;
        {
            Options opt = make_base_options(*model_path, 4096, true, false);
            auto engine = open_engine(opt);
            graph1 = run_generate(*engine, p1, 32, greedy);
            graph2 = run_generate(*engine, p2, 32, greedy);
        }

        SEPPIA_TEST_EQ(eager1.tokens.size(), std::size_t{32});
        SEPPIA_TEST_EQ(eager2.tokens.size(), std::size_t{32});
        SEPPIA_TEST_CHECK(eager1.tokens == graph1.tokens);
        SEPPIA_TEST_CHECK(eager2.tokens == graph2.tokens);
        std::printf("PASS model_decode_graph: eager == CUDA graph bit-identical (%zu + %zu tokens)\n",
                    graph1.tokens.size(), graph2.tokens.size());
    });
}
