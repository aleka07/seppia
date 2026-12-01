#include "tier/host/slab.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return EXIT_FAILURE;                                                              \
        }                                                                                     \
    } while (0)

seppia::tier::Entry make_entry(std::initializer_list<int32_t> toks) {
    return seppia::tier::Entry{std::vector<int32_t>(toks), {}};
}

}  // namespace

int main() {
    using namespace seppia::tier;

    Slab slab(1024, 256);

    const auto a = slab.alloc(make_entry({1, 2, 3}), 200);
    CHECK(a.has_value());
    CHECK(a->offset_bytes == 0);
    CHECK(a->aligned_bytes == 256);

    const auto b = slab.alloc(make_entry({10, 20, 30}), 256);
    CHECK(b.has_value());
    CHECK(b->offset_bytes == 256);

    const auto c = slab.alloc(make_entry({100, 200, 300}), 256);
    CHECK(c.has_value());
    CHECK(c->offset_bytes == 512);
    CHECK(slab.usage().slots_used == 3);
    CHECK(slab.usage().used_bytes == 768);

    const auto freed_b = slab.free(b->id);
    CHECK(freed_b.has_value());
    CHECK(freed_b->id == b->id);

    const auto d = slab.alloc(make_entry({40, 50, 60}), 200);
    CHECK(d.has_value());
    CHECK(d->offset_bytes == 256);

    {
        const std::vector<int32_t> exact_prompt = {1, 2, 3};
        CHECK(!slab.find_prefix(exact_prompt, 2).has_value());

        const std::vector<int32_t> ext_prompt = {1, 2, 3, 4};
        const auto m = slab.find_prefix(ext_prompt, 2);
        CHECK(m.has_value());
        CHECK(m->id == a->id);
        CHECK(m->matched_tokens == 3);

        CHECK(!slab.find_prefix(ext_prompt, 4).has_value());
    }

    {
        std::vector<SlabEvicted> evicted;
        const auto a_ext = slab.alloc(make_entry({1, 2, 3, 4, 5}), 256, &evicted);
        CHECK(a_ext.has_value());
        CHECK(evicted.size() == 1);
        CHECK(evicted[0].id == a->id);
        CHECK(evicted[0].superseded);
        CHECK(slab.meta(a->id) == nullptr);
        CHECK(a_ext->offset_bytes == 0);
    }

    {
        const auto m_c = slab.meta(c->id);
        CHECK(m_c != nullptr);
        slab.touch(c->id);

        std::vector<SlabEvicted> evicted;
        const auto big = slab.alloc(make_entry({7, 8, 9}), 512, &evicted);
        CHECK(big.has_value());
        CHECK(!evicted.empty());
        CHECK(evicted[0].id == d->id);
        CHECK(!evicted[0].superseded);
        CHECK(slab.meta(c->id) != nullptr);
    }

    {
        const Usage before = slab.usage();
        CHECK(!slab.alloc(make_entry({9, 9, 9}), 2048).has_value());
        CHECK(slab.usage().slots_used == before.slots_used);
        CHECK(slab.usage().used_bytes == before.used_bytes);
    }

    const auto all_cleared = slab.clear();
    CHECK(!all_cleared.empty());
    CHECK(slab.usage().slots_used == 0);
    CHECK(slab.usage().used_bytes == 0);

    std::puts("tier_host: PASS");
    return EXIT_SUCCESS;
}
