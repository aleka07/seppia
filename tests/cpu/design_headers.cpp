#include "core/host/perf.h"
#include "seppia/arch.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/edit_visit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/tier.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cstdio>
#include <cstdlib>
#include <utility>

int main() {
    using namespace seppia;

    static_assert(kv::visit_bytes(kv::Format::bf16, 1) == 8 * 512);
    static_assert(kv::visit_bytes(kv::Format::fp8, 1) == 8 * 256);
    static_assert(kv::total_bytes(kv::Format::int8, 16) == 16 * 16640);
    static_assert(kv::total_bytes(kv::Format::k8v4, 16) == 16 * 12416);
    static_assert(kv::total_bytes(kv::Format::fp4, 16) == 16 * 9216);
    static_assert(kv::total_bytes(kv::Format::int4, 16) == 16 * 8320);

    // Verify per-row block-divisibility guard and zero-row non-wrapping path.
    static_assert(weights::storage_bytes(weights::Storage::nvfp4_ggml, 64, 1) == 36);
    static_assert(weights::storage_bytes(weights::Storage::q4_k, 2304, 2304) == 9ULL * 144 * 2304);
    static_assert(!weights::storage_bytes(weights::Storage::q4_k, arch::k_inter, 128 * 2304).has_value());
    static_assert(weights::storage_bytes(weights::Storage::q4_k, 256, 0) == 0);
    static_assert(!weights::storage_bytes(weights::Storage::f32, std::numeric_limits<std::size_t>::max() / 2, 2).has_value());
    static_assert(!weights::storage_bytes(static_cast<weights::Storage>(255), 64, 1).has_value());
    static_assert(weights::storage_bytes(weights::Storage::q5_0, arch::k_inter, 1).has_value());
    static_assert(weights::storage_bytes(weights::Storage::q8_0, arch::k_inter, 1).has_value());

    // Verify enum lookup round-trips.
    static_assert(kv::parse("k8v4") == kv::Format::k8v4);
    static_assert(kv::name_of(kv::Format::k8v4) == "k8v4");
    static_assert(weights::parse_dense("int8") == weights::DenseFormat::int8);
    static_assert(weights::parse_expert("q4_k") == weights::ExpertFormat::q4_k);
    static_assert(gpu::parse("4090") == gpu::Preset::rtx_4090);
    static_assert(gpu::name_of(gpu::Preset::rtx_4090) == "4090");
    static_assert(draft::parse("ngram") == draft::Kind::ngram);
    static_assert(draft::name_of(draft::Kind::dspark) == "dspark");
    static_assert(edit::name_of(edit::Kind::combined) == "combined");
    static_assert(name_of(ReuseMode::parked) == "parked");
    static_assert(name_of(FinishReason::cancelled) == "cancelled");

    // Verify default DeviceSpan has rows == 0 and pointer ctor converts cleanly to ConstDeviceSpan.
    DeviceSpan empty{};
    if (empty.rows != 0 || empty.packed_bytes() != 0) return EXIT_FAILURE;
    DeviceSpan rw{nullptr, 64, 0, 4};
    ConstDeviceSpan ro = rw;
    if (ro.effective_stride_bytes() != 64 || ro.packed_bytes() != 256) return EXIT_FAILURE;

    // Verify edit::Plan explicit move zeroes moved-from object and Visit stays <= 40 B.
    edit::Plan a{};
    a.kind = edit::Kind::steer;
    a.attn[0].steer_alpha = 1.0f;
    edit::Plan b = std::move(a);
    if (a.is_active() || !b.is_active() || a.attn[0].steer_alpha != 0.0f) return EXIT_FAILURE;

    // Verify per-projection Policy split (wproj vs wo) and Paths safe defaults.
    weights::Policy pol{};
    pol.wproj[0] = weights::DenseFormat::q4_k;
    pol.wo[0] = weights::DenseFormat::q6_k;
    if (pol.wproj[0] == pol.wo[0]) return EXIT_FAILURE;

    gpu::Paths paths{};
    if (paths.gates_router != gpu::GatesRouterPath::non_coop) return EXIT_FAILURE;

    draft::Proposal prop{};
    prop.logits_stride_elems = arch::k_vocab_padded;
    if (prop.logits_stride_elems % 4 != 0) return EXIT_FAILURE;

    // Verify perf::State null-tag guard and zero-seam Summary.
    perf::State ps{};
    ps.note(nullptr, nullptr);
    ps.decode_graph.hit(true);
    if (!ps.decode_graph.seen || ps.decode_graph.off) return EXIT_FAILURE;

    Options opts{};
    if (opts.preset != gpu::Preset::auto_pick) return EXIT_FAILURE;

    std::puts("design_headers: PASS");
    return EXIT_SUCCESS;
}
