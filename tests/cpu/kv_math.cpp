#include "seppia/kv.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace {

using namespace seppia;

void test_specs_and_alignment() {
    static_assert(std::is_trivially_copyable_v<kv::Spec>);
    static_assert(std::is_trivially_copyable_v<kv::CacheView>);
    static_assert(kv::k_format_names.size() == 6);

    for (const auto& [name, fmt] : kv::k_format_names) {
        const kv::Spec s = kv::spec(fmt);
        SEPPIA_TEST_CHECK(s.format == fmt);
        SEPPIA_TEST_CHECK(s.block_tokens > 0);
        SEPPIA_TEST_CHECK(s.k_block_bytes > 0);
        SEPPIA_TEST_CHECK(s.v_block_bytes > 0);
        SEPPIA_TEST_CHECK(s.k_block_bytes % 16 == 0);
        SEPPIA_TEST_CHECK(s.v_block_bytes % 16 == 0);
        SEPPIA_TEST_CHECK(s.aux_block_bytes % 16 == 0);
        SEPPIA_TEST_CHECK(!s.is_hw_fp8_required);
        SEPPIA_TEST_CHECK(kv::is_low_bit(fmt) == s.is_low_bit);
        SEPPIA_TEST_CHECK(kv::name_of(fmt) == name);
        SEPPIA_TEST_CHECK(kv::parse(name) == fmt);
    }

    SEPPIA_TEST_CHECK(!kv::parse("tq3").has_value());
    SEPPIA_TEST_CHECK(!kv::parse("").has_value());
    SEPPIA_TEST_CHECK(kv::name_of(static_cast<kv::Format>(255)) == "unknown");

    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::bf16).is_low_bit);
    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::bf16).has_rotation);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::bf16).block_tokens == 1);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::bf16).k_block_bytes == 256);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::bf16).v_block_bytes == 256);

    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::fp8).is_low_bit);
    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::fp8).has_rotation);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp8).block_tokens == 1);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp8).k_block_bytes == 128);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp8).v_block_bytes == 128);

    for (kv::Format fmt : {kv::Format::int8, kv::Format::k8v4, kv::Format::int4, kv::Format::fp4}) {
        SEPPIA_TEST_CHECK(kv::spec(fmt).is_low_bit);
        SEPPIA_TEST_CHECK(kv::spec(fmt).has_rotation);
        SEPPIA_TEST_CHECK(kv::spec(fmt).block_tokens == 16);
    }
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int8).k_block_bytes == 2080);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int8).v_block_bytes == 2080);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::k8v4).k_block_bytes == 2080);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::k8v4).v_block_bytes == 1024);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int4).k_block_bytes == 1056);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int4).v_block_bytes == 1024);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp4).k_block_bytes == 1152);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp4).v_block_bytes == 1152);
}

void test_block_boundaries() {
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        SEPPIA_TEST_CHECK(kv::blocks(fmt, -16) == 0);
        SEPPIA_TEST_CHECK(kv::blocks(fmt, -1) == 0);
        SEPPIA_TEST_CHECK(kv::blocks(fmt, 0) == 0);
        SEPPIA_TEST_CHECK(kv::total_bytes(fmt, 0) == 0);
        SEPPIA_TEST_CHECK(kv::total_bytes(fmt, -1) == 0);
    }

    for (int n : {1, 2, 15, 16, 17, 31, 32, 33, 1024}) {
        SEPPIA_TEST_CHECK(kv::blocks(kv::Format::bf16, n) == static_cast<std::size_t>(n));
        SEPPIA_TEST_CHECK(kv::blocks(kv::Format::fp8, n) == static_cast<std::size_t>(n));
        const std::size_t want_lb = static_cast<std::size_t>((n + 15) / 16);
        for (kv::Format fmt : {kv::Format::int8, kv::Format::k8v4, kv::Format::int4, kv::Format::fp4}) {
            SEPPIA_TEST_CHECK(kv::blocks(fmt, n) == want_lb);
            SEPPIA_TEST_CHECK(kv::k_bytes(fmt, n) % 16 == 0);
            SEPPIA_TEST_CHECK(kv::v_bytes(fmt, n) % 16 == 0);
            SEPPIA_TEST_CHECK(kv::aux_bytes(fmt, n) == 0);
            SEPPIA_TEST_CHECK(kv::visit_bytes(fmt, n) == kv::k_bytes(fmt, n) + kv::v_bytes(fmt, n) + kv::aux_bytes(fmt, n));
            SEPPIA_TEST_CHECK(kv::total_bytes(fmt, n) == static_cast<std::size_t>(arch::k_full_visits) * kv::visit_bytes(fmt, n));
        }
    }

    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 1) == kv::total_bytes(kv::Format::k8v4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 17) == 2 * kv::total_bytes(kv::Format::k8v4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 32) == 2 * kv::total_bytes(kv::Format::k8v4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 33) == 3 * kv::total_bytes(kv::Format::k8v4, 16));
}

void test_512k_context_sizing() {
    constexpr int k_ctx_512k = 512000;
    constexpr std::size_t k_u32_max = std::numeric_limits<uint32_t>::max();

    const std::size_t bf16_total = kv::total_bytes(kv::Format::bf16, k_ctx_512k);
    const std::size_t fp8_total = kv::total_bytes(kv::Format::fp8, k_ctx_512k);
    const std::size_t int8_total = kv::total_bytes(kv::Format::int8, k_ctx_512k);
    const std::size_t k8v4_total = kv::total_bytes(kv::Format::k8v4, k_ctx_512k);
    const std::size_t fp4_total = kv::total_bytes(kv::Format::fp4, k_ctx_512k);
    const std::size_t int4_total = kv::total_bytes(kv::Format::int4, k_ctx_512k);

    SEPPIA_TEST_CHECK(bf16_total == 8ULL * 512000ULL * 8ULL * 512ULL);
    SEPPIA_TEST_CHECK(fp8_total == 8ULL * 512000ULL * 8ULL * 256ULL);
    SEPPIA_TEST_CHECK(int8_total == 8ULL * 32000ULL * 8ULL * 4160ULL);
    SEPPIA_TEST_CHECK(k8v4_total == 8ULL * 32000ULL * 8ULL * 3104ULL);
    SEPPIA_TEST_CHECK(fp4_total == 8ULL * 32000ULL * 8ULL * 2304ULL);
    SEPPIA_TEST_CHECK(int4_total == 8ULL * 32000ULL * 8ULL * 2080ULL);

    SEPPIA_TEST_CHECK(bf16_total > k_u32_max);
    SEPPIA_TEST_CHECK(fp8_total > k_u32_max);
    SEPPIA_TEST_CHECK(int8_total > k_u32_max);
    SEPPIA_TEST_CHECK(k8v4_total > k_u32_max);
    SEPPIA_TEST_CHECK(fp4_total > k_u32_max);
    SEPPIA_TEST_CHECK(int4_total == 4259840000ULL);
    SEPPIA_TEST_CHECK(bf16_total > int8_total && int8_total > fp8_total);
    SEPPIA_TEST_CHECK(fp8_total > k8v4_total && k8v4_total > fp4_total && fp4_total > int4_total);

    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::fp8, 262144) == 8ULL * 262144ULL * 8ULL * 256ULL);
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::int8, 65536) == 8ULL * 4096ULL * 8ULL * 4160ULL);

    kv::CacheView view{};
    SEPPIA_TEST_CHECK(view.capacity_tokens == 0);
    SEPPIA_TEST_CHECK(view.format == kv::Format::int8);
    for (int i = 0; i < arch::k_full_visits; ++i) {
        SEPPIA_TEST_CHECK(view.k[i] == nullptr);
        SEPPIA_TEST_CHECK(view.v[i] == nullptr);
        SEPPIA_TEST_CHECK(view.aux[i] == nullptr);
    }
}

}  // namespace

int main() {
    return seppia::test::run("kv_math", [] {
        test_specs_and_alignment();
        test_block_boundaries();
        test_512k_context_sizing();
    });
}
