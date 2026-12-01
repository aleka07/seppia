#include "seppia/gpu.h"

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

seppia::gpu::Facts make_3090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.l2_bytes = 6ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = false;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_4090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 9;
    f.sms = 128;
    f.l2_bytes = 72ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_5090(bool sm120a) {
    seppia::gpu::Facts f{};
    f.cc_major = 12;
    f.cc_minor = 0;
    f.sms = 170;
    f.l2_bytes = 96ULL << 20;
    f.vram_bytes = 32ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = sm120a;
    return f;
}

}  // namespace

int main() {
    using namespace seppia;
    using namespace seppia::gpu;

    const Facts f3090 = make_3090();
    const Facts f4090 = make_4090();
    const Facts f5090 = make_5090(true);
    const Facts f5090_no120a = make_5090(false);

    CHECK(is_supported(kv::Format::fp8, f3090));
    CHECK(is_supported(weights::DenseFormat::fp8, f3090));
    CHECK(is_supported(weights::ExpertFormat::nvfp4, f3090));

    {
        const Profile p = pick(f3090, Preset::auto_pick);
        CHECK(p.support == Support::tested);
        CHECK(p.precision.dense == weights::DenseFormat::int8);
        CHECK(p.precision.kv == kv::Format::k8v4);
        CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        CHECK(p.prefill_chunk_tokens == 2048);
        CHECK(p.drafter == draft::Kind::dspark);
        CHECK(p.is_embed_host);
        CHECK(!p.has_vision);
        CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        CHECK(is_supported(p.precision.paths, f3090));
    }

    {
        const Profile p = pick(f4090, Preset::auto_pick);
        CHECK(p.support == Support::tested);
        CHECK(p.precision.dense == weights::DenseFormat::int8);
        CHECK(p.precision.kv == kv::Format::k8v4);
        CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        CHECK(p.prefill_chunk_tokens == 2048);
        CHECK(p.drafter == draft::Kind::dspark);
        CHECK(p.is_embed_host);
        CHECK(!p.has_vision);
        CHECK(p.precision.paths.sliding_prefill == SlidingPrefillPath::split_1024_l2);
        CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::pinned_algo);
        CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        CHECK(is_supported(p.precision.paths, f4090));
    }

    {
        const Profile p = pick(f5090, Preset::auto_pick);
        CHECK(p.support == Support::tested);
        CHECK(p.precision.dense == weights::DenseFormat::fp8);
        CHECK(p.precision.kv == kv::Format::fp8);
        CHECK(p.ctx == (CtxLimit{CtxMode::fixed, 262144}));
        CHECK(p.prefill_chunk_tokens == 3072);
        CHECK(p.drafter == draft::Kind::dspark);
        CHECK(!p.is_embed_host);
        CHECK(p.has_vision);
        CHECK(p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a);
        CHECK(p.precision.paths.pdl == PdlMode::on);
        CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        CHECK(is_supported(p.precision.paths, f5090));

        const Profile p_no120a = pick(f5090_no120a, Preset::auto_pick);
        CHECK(p_no120a.precision.paths.moe_mma == MoeMmaPath::bf16_dequant);
    }

    {
        const Profile p3090_none = pick(f3090, Preset::none);
        CHECK(p3090_none.precision.dense == weights::DenseFormat::bf16);
        CHECK(p3090_none.precision.kv == kv::Format::int8);
        CHECK(p3090_none.ctx == (CtxLimit{CtxMode::fixed, 65536}));
        CHECK(p3090_none.has_vision);

        const Profile p4090_none = pick(f4090, Preset::none);
        CHECK(p4090_none.precision.kv == kv::Format::fp8);
        CHECK(p4090_none.has_vision);
    }

    {
        Facts h100{};
        h100.cc_major = 9;
        h100.cc_minor = 0;
        h100.sms = 132;
        h100.vram_bytes = 80ULL << 30;
        h100.has_fp8 = true;
        h100.has_clusters = true;
        h100.has_pdl = true;
        h100.has_l2_evict_first = true;
        h100.has_coop_launch = true;
        const Profile p = pick(h100, Preset::auto_pick);
        CHECK(p.support == Support::untested);
        CHECK(is_supported(p.precision.paths, h100));
    }

    {
        Overrides bad_pdl{};
        bad_pdl.paths.pdl = PdlMode::on;
        CHECK(throws_invalid_arg([&] { (void)pick(f3090, Preset::rtx_3090, bad_pdl); }));

        Overrides bad_cluster{};
        bad_cluster.paths.attn = AttnPath::cluster_reduce;
        CHECK(throws_invalid_arg([&] { (void)pick(f5090, Preset::rtx_5090, bad_cluster); }));

        Overrides bad_mma{};
        bad_mma.paths.moe_mma = MoeMmaPath::block_scaled_120a;
        CHECK(throws_invalid_arg([&] { (void)pick(f4090, Preset::rtx_4090, bad_mma); }));
    }

    {
        const std::size_t one_block = kv::total_bytes(kv::Format::k8v4, 16);
        CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 512000) == 160);
        CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 159) == 159);
        CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 161) == 160);
        CHECK(fit_ctx(1024, 2048, kv::Format::k8v4, 512000) == 0);
        const int fitted = fit_ctx(6ULL << 30, 512ULL << 20, kv::Format::k8v4, 512000);
        CHECK(fitted > 0 && fitted <= 512000);
        CHECK(kv::total_bytes(kv::Format::k8v4, fitted) <= (6ULL << 30) - (512ULL << 20));
    }

    {
        Precision pr{};
        pr.dense = weights::DenseFormat::q4_k;
        pr.w13_expert = weights::ExpertFormat::q4_k;
        pr.w2_expert = weights::ExpertFormat::q6_k;
        pr.kv = kv::Format::k8v4;
        const std::string desc = describe(pr);
        CHECK(desc.find("q4_k/q6_k") != std::string::npos);
        CHECK(desc.find("k8v4") != std::string::npos);
    }

    std::puts("gpu_profile: PASS");
    return EXIT_SUCCESS;
}
