#include "l1_common.h"

#include "core/host/math.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "../../third_party/stb/stb_image.h"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

std::filesystem::path find_fixtures_dir() {
    const std::filesystem::path from_file =
        std::filesystem::path(__FILE__).parent_path().parent_path() / "golden" / "vision" / "fixtures";
    if (std::filesystem::exists(from_file)) return from_file;
    const std::filesystem::path from_cwd =
        std::filesystem::current_path() / "tests" / "golden" / "vision" / "fixtures";
    if (std::filesystem::exists(from_cwd)) return from_cwd;
    return std::filesystem::current_path().parent_path() / "tests" / "golden" / "vision" / "fixtures";
}

PromptImage load_png_fixture(const std::filesystem::path& path, int token_pos) {
    int w = 0, h = 0, ch = 0;
    stbi_uc* pixels = stbi_load(path.string().c_str(), &w, &h, &ch, 3);
    SEPPIA_TEST_CHECK(pixels != nullptr && w > 0 && h > 0);
    auto rgb = std::make_shared<std::vector<uint8_t>>(pixels, pixels + static_cast<std::size_t>(w) * h * 3);
    stbi_image_free(pixels);
    return PromptImage{token_pos, h, w, std::move(rgb)};
}

int32_t image_token_id(uint64_t hash, int index) noexcept {
    const uint64_t mixed = math::splitmix64(hash ^ static_cast<uint64_t>(index));
    const uint32_t lo = static_cast<uint32_t>(mixed);
    return -static_cast<int32_t>((lo & 0x7FFFFFFEu) | 1u);
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    Options opt = make_base_options(*model_path, 4096, true, true);
    opt.overrides.has_vision = std::nullopt;  // allow auto-detect
    auto engine = open_engine(opt);
    if (!engine->has_vision()) {
        std::printf("SKIP: loaded model has no vision encoder\n");
        return seppia::test::k_skip_code;
    }

    return seppia::test::run("model_vision", [&] {
        const std::filesystem::path fixtures = find_fixtures_dir();
        const std::filesystem::path red_path = fixtures / "solid_red_40x40.png";
        SEPPIA_TEST_CHECK(std::filesystem::exists(red_path));

        const int image_pos = 16;
        PromptImage img = load_png_fixture(red_path, image_pos);
        const int tile_rows = (img.height_px + 39) / 40;
        const int tile_cols = (img.width_px + 39) / 40;
        const int img_tokens = tile_rows * tile_cols;
        const uint64_t img_hash = math::fnv1a64(img.rgb->data(), img.rgb->size());

        std::vector<int32_t> prompt = make_random_ids(601, image_pos);
        for (int k = 0; k < img_tokens; ++k) prompt.push_back(image_token_id(img_hash, k));
        const auto tail = make_random_ids(602, 16);
        prompt.insert(prompt.end(), tail.begin(), tail.end());

        const std::vector<PromptImage> images = {img};
        const Sampling greedy = greedy_sampling();
        const GenOut out1 = run_generate(*engine, prompt, 16, greedy, images);
        SEPPIA_TEST_EQ(out1.tokens.size(), std::size_t{16});

        // Re-running identical multimodal prompt reuses state and gives identical greedy tokens
        const GenOut out2 = run_generate(*engine, prompt, 16, greedy, images);
        SEPPIA_TEST_CHECK(out1.tokens == out2.tokens);
        SEPPIA_TEST_CHECK(out2.stats.reuse != ReuseMode::none);

        std::printf("PASS model_vision: %dx%d fixture (%d image tokens, reuse=%s)\n",
                    img.width_px, img.height_px, img_tokens,
                    std::string(name_of(out2.stats.reuse)).c_str());
    });
}
