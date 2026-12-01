#include "seppia/weights_policy.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return EXIT_FAILURE;                                                              \
        }                                                                                     \
    } while (0)

template <class Fn>
bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

}  // namespace

int main() {
    using namespace seppia;
    using namespace seppia::weights;

    {
        const LayerOverrides empty = parse_overrides("   ");
        const Policy p = resolve(DenseFormat::int8, false, empty);
        for (int i = 0; i < arch::k_layers; ++i) {
            CHECK(p.wproj[i] == DenseFormat::int8);
            CHECK(p.wo[i] == DenseFormat::int8);
            CHECK(p.w13_expert[i] == ExpertFormat::nvfp4);
            CHECK(p.w2_expert[i] == ExpertFormat::nvfp4);
        }
        CHECK(p.head == DenseFormat::int8);
        CHECK(p.embed == DenseFormat::bf16);
        CHECK(!p.is_embed_host);
        CHECK(summarize(p) == "int8");
    }

    {
        const LayerOverrides ov =
            parse_overrides("L0-5:bf16,L6-17:int8,head:bf16,embed:int8,wproj0-5:fp8,wo0-5:int4");
        const Policy p = resolve(DenseFormat::q4_k, true, ov);
        for (int i = 0; i <= 5; ++i) {
            CHECK(p.wproj[i] == DenseFormat::fp8);
            CHECK(p.wo[i] == DenseFormat::int4);
        }
        for (int i = 6; i <= 17; ++i) {
            CHECK(p.wproj[i] == DenseFormat::int8);
            CHECK(p.wo[i] == DenseFormat::int8);
        }
        for (int i = 18; i < arch::k_layers; ++i) {
            CHECK(p.wproj[i] == DenseFormat::q4_k);
            CHECK(p.wo[i] == DenseFormat::q4_k);
        }
        CHECK(p.head == DenseFormat::bf16);
        CHECK(p.embed == DenseFormat::int8);
        CHECK(p.is_embed_host);

        const std::string s = summarize(p);
        CHECK(s.find("wproj0-5:fp8") != std::string::npos);
        CHECK(s.find("wo0-5:int4") != std::string::npos);
        CHECK(s.find("head:bf16") != std::string::npos);
        CHECK(s.find("embed:int8") != std::string::npos);
    }

    {
        const LayerOverrides ov = parse_overrides("all:int4,L3:fp8");
        const Policy p = resolve(DenseFormat::bf16, false, ov);
        CHECK(p.wproj[3] == DenseFormat::fp8);
        CHECK(p.wo[3] == DenseFormat::fp8);
        CHECK(p.wproj[0] == DenseFormat::int4);
        CHECK(p.head == DenseFormat::int4);
        CHECK(p.embed == DenseFormat::bf16);
    }

    {
        LayerOverrides ov = parse_overrides("L0-5:bf16,L6-17:int8");
        const Policy host_off = resolve(DenseFormat::fp8, false, ov);
        const Policy host_on = resolve(DenseFormat::fp8, true, ov);
        CHECK(hash(host_off) == hash(host_on));

        Policy diff_wo = host_off;
        diff_wo.wo[0] = DenseFormat::int4;
        CHECK(hash(host_off) != hash(diff_wo));

        Policy diff_expert = host_off;
        diff_expert.w2_expert[12] = ExpertFormat::q6_k;
        CHECK(hash(host_off) != hash(diff_expert));

        Policy diff_dir = host_off;
        diff_dir.quant_override_dir = "/tmp/gptq_int4";
        CHECK(hash(host_off) != hash(diff_dir));
    }

    CHECK(throws_invalid_arg([] { (void)parse_overrides("L0-24:bf16"); }));
    CHECK(throws_invalid_arg([] { (void)parse_overrides("L5-2:bf16"); }));
    CHECK(throws_invalid_arg([] { (void)parse_overrides("L0:bogus"); }));
    CHECK(throws_invalid_arg([] { (void)parse_overrides("foo:bf16"); }));
    CHECK(throws_invalid_arg([] { (void)parse_overrides("L0:"); }));
    CHECK(throws_invalid_arg([] { (void)parse_overrides("L0:bf16,"); }));

    std::puts("weights_policy: PASS");
    return EXIT_SUCCESS;
}
