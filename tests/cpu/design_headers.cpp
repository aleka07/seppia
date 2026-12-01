// [Agent] CPU-only design gate: every public header in include/seppia/ must compile
// cleanly under -Wall -Wextra -Werror with zero CUDA headers included.

#include "seppia/activation_edit.h"
#include "seppia/drafter.h"
#include "seppia/engine.h"
#include "seppia/gpu_profile.h"
#include "seppia/kv_format.h"
#include "seppia/kv_tier.h"
#include "seppia/types.h"
#include "seppia/weight_format.h"

#include <cstdio>
#include <cstdlib>

int main() {
    // Verify constexpr KV format byte sizing matches DESIGN.md §5.2 invariants.
    static_assert(seppia::kv_visit_bytes(seppia::KvFormat::bf16, 1) == 8 * 512);
    static_assert(seppia::kv_visit_bytes(seppia::KvFormat::fp8, 1) == 8 * 256);
    static_assert(seppia::kv_total_bytes(seppia::KvFormat::int8, 16) == 16 * 16640);
    static_assert(seppia::kv_total_bytes(seppia::KvFormat::k8v4, 16) == 16 * 12416);
    static_assert(seppia::kv_total_bytes(seppia::KvFormat::fp4, 16) == 16 * 9216);
    static_assert(seppia::kv_total_bytes(seppia::KvFormat::int4, 16) == 16 * 8320);

    // Verify constexpr GGUF & storage type byte sizing.
    static_assert(seppia::storage_type_bytes(seppia::StorageType::nvfp4_ggml, 64) == 36);
    static_assert(seppia::storage_type_bytes(seppia::StorageType::q4_k, 256) == 144);
    static_assert(seppia::storage_type_bytes(seppia::StorageType::q6_k, 256) == 210);
    static_assert(seppia::storage_type_bytes(seppia::StorageType::q8_0, 32) == 34);
    static_assert(!seppia::storage_type_bytes(seppia::StorageType::q4_k, 1152).has_value());

    // Verify enum name/parse round-trips.
    static_assert(seppia::parse_kv_format("k8v4") == seppia::KvFormat::k8v4);
    static_assert(seppia::parse_dense_format("int8") == seppia::DenseFormat::int8);
    static_assert(seppia::parse_expert_format("q4_k") == seppia::ExpertFormat::q4_k);
    static_assert(seppia::parse_profile_kind("4090") == seppia::ProfileKind::rtx_4090);
    static_assert(seppia::profile_kind_name(seppia::ProfileKind::rtx_4090) == "4090");
    static_assert(seppia::parse_drafter_kind("ngram") == seppia::DrafterKind::ngram);
    static_assert(seppia::drafter_kind_name(seppia::DrafterKind::dspark) == "dspark");

    seppia::EngineOptions opts{};
    seppia::ActivationEdits edits{};
    if (edits.is_active()) return EXIT_FAILURE;
    if (opts.profile != seppia::ProfileKind::auto_pick) return EXIT_FAILURE;

    std::puts("design_headers: PASS");
    return EXIT_SUCCESS;
}
