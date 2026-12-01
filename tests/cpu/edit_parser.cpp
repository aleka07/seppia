#include "edit/host/parser.h"

#include "core/host/convert.h"
#include "core/host/safetensors.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return EXIT_FAILURE;                                                              \
        }                                                                                     \
    } while (0)

std::span<const std::byte> as_bytes(const std::vector<float>& v) {
    return {reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(float)};
}

std::span<const std::byte> as_bytes(const std::vector<uint16_t>& v) {
    return {reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(uint16_t)};
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        path = std::filesystem::temp_directory_path() / "seppia_edit_parser_test";
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

}  // namespace

int main() {
    using namespace seppia;
    using namespace seppia::edit;

    TempDir tmp;
    constexpr std::size_t k_v = static_cast<std::size_t>(arch::k_visits);
    constexpr std::size_t k_h = static_cast<std::size_t>(arch::k_hidden);

    {
        const ParsedPlan p = parse(Settings{});
        CHECK(p.kind == Kind::none);
        CHECK(p.hash == 0);
        CHECK(p.blob.empty());
    }

    const std::filesystem::path plain_path = tmp.path / "plain.safetensors";
    {
        std::vector<float> attn_dirs(k_v * k_h, 0.0f);
        std::vector<float> mlp_dirs(k_v * k_h, 0.0f);
        attn_dirs[0] = 3.0f;
        attn_dirs[1] = 4.0f;
        std::vector<float> attn_w(k_v, 0.0f);
        std::vector<float> mlp_w(k_v, 0.0f);
        attn_w[0] = 0.75f;

        std::vector<safetensors::WriteTensor> tensors = {
            {"attn_dirs", weights::Storage::f32, {arch::k_visits, arch::k_hidden}, as_bytes(attn_dirs)},
            {"mlp_dirs", weights::Storage::f32, {arch::k_visits, arch::k_hidden}, as_bytes(mlp_dirs)},
            {"attn_w", weights::Storage::f32, {arch::k_visits}, as_bytes(attn_w)},
            {"mlp_w", weights::Storage::f32, {arch::k_visits}, as_bytes(mlp_w)},
        };
        safetensors::write_file(plain_path, tensors);

        Settings s{};
        s.ablation_path = plain_path;
        const ParsedPlan p = parse(s);
        CHECK(p.kind == Kind::ablation);
        CHECK(p.hash != 0);
        CHECK(p.attn[0].ablation == AblationKind::plain);
        CHECK(!p.attn[1].is_active());
        CHECK(p.attn[0].ablation_params_off % 16 == 0);
        CHECK(p.attn[0].ablation_dir_off % 16 == 0);
        CHECK(p.attn[0].ablation_detector_off == k_no_offset);

        const auto* params =
            reinterpret_cast<const float*>(p.blob.data() + p.attn[0].ablation_params_off);
        CHECK(std::fabs(params[0] - 0.75f) < 1e-6f);
        CHECK(params[1] == 0.0f);
        CHECK(params[2] == -std::numeric_limits<float>::max());
        CHECK(params[3] == 0.0f);

        const auto* dir = reinterpret_cast<const float*>(p.blob.data() + p.attn[0].ablation_dir_off);
        CHECK(std::fabs(dir[0] - 0.6f) < 1e-6f);
        CHECK(std::fabs(dir[1] - 0.8f) < 1e-6f);
    }

    const std::filesystem::path det_path = tmp.path / "detected.safetensors";
    {
        std::vector<float> dirs(k_v * k_h, 0.0f);
        dirs[2 * k_h + 0] = 2.0f;
        std::vector<float> det(k_v * k_h, 0.0f);
        det[2 * k_h + 0] = 5.0f;
        std::vector<float> weight(k_v, 0.0f);
        std::vector<float> offset(k_v, 0.0f);
        std::vector<float> thresh(k_v, 0.0f);
        weight[2] = 1.25f;
        offset[2] = 0.5f;
        thresh[2] = 0.25f;
        std::vector<float> gate = {1.0f};
        std::vector<float> zeros_v(k_v, 0.0f);

        std::vector<safetensors::WriteTensor> tensors = {
            {"attn_dirs", weights::Storage::f32, {arch::k_visits, arch::k_hidden}, as_bytes(dirs)},
            {"mlp_dirs", weights::Storage::f32, {arch::k_visits, arch::k_hidden}, as_bytes(dirs)},
            {"attn_weight", weights::Storage::f32, {arch::k_visits}, as_bytes(weight)},
            {"mlp_weight", weights::Storage::f32, {arch::k_visits}, as_bytes(zeros_v)},
            {"attn_offset", weights::Storage::f32, {arch::k_visits}, as_bytes(offset)},
            {"mlp_offset", weights::Storage::f32, {arch::k_visits}, as_bytes(zeros_v)},
            {"attn_det", weights::Storage::f32, {arch::k_visits, arch::k_hidden}, as_bytes(det)},
            {"mlp_det", weights::Storage::f32, {arch::k_visits, arch::k_hidden}, as_bytes(det)},
            {"attn_threshold", weights::Storage::f32, {arch::k_visits}, as_bytes(thresh)},
            {"mlp_threshold", weights::Storage::f32, {arch::k_visits}, as_bytes(zeros_v)},
            {"gate", weights::Storage::f32, {1}, as_bytes(gate)},
        };
        safetensors::write_file(det_path, tensors);

        Settings s{};
        s.ablation_path = det_path;
        const ParsedPlan p = parse(s);
        CHECK(p.kind == Kind::ablation);
        CHECK(p.attn[2].ablation == AblationKind::detected);
        CHECK(p.attn[2].ablation_detector_off != k_no_offset);
        CHECK(p.attn[2].ablation_detector_off % 16 == 0);

        const auto* params =
            reinterpret_cast<const float*>(p.blob.data() + p.attn[2].ablation_params_off);
        CHECK(std::fabs(params[0] - 1.25f) < 1e-6f);
        CHECK(std::fabs(params[1] - 0.5f) < 1e-6f);
        CHECK(params[2] == 0.0f);
        CHECK(std::fabs(params[3] - 0.25f) < 1e-6f);

        const auto* det_ptr =
            reinterpret_cast<const float*>(p.blob.data() + p.attn[2].ablation_detector_off);
        CHECK(std::fabs(det_ptr[0] - 5.0f) < 1e-6f);
    }

    const std::filesystem::path steer_path = tmp.path / "steer.safetensors";
    {
        std::vector<uint16_t> mlp_vecs(k_v * k_h, f32_to_bf16(0.0f));
        mlp_vecs[10 * k_h + 3] = f32_to_bf16(2.5f);
        std::vector<float> mlp_alpha(k_v, 0.0f);
        mlp_alpha[10] = 0.4f;

        std::vector<safetensors::WriteTensor> tensors = {
            {"mlp_vecs", weights::Storage::bf16, {arch::k_visits, arch::k_hidden}, as_bytes(mlp_vecs)},
            {"mlp_alpha", weights::Storage::f32, {arch::k_visits}, as_bytes(mlp_alpha)},
        };
        safetensors::write_file(steer_path, tensors);

        Settings s_zero{};
        s_zero.steer_path = steer_path;
        s_zero.steer_scale = 0.0f;
        const ParsedPlan p_zero = parse(s_zero);
        CHECK(p_zero.kind == Kind::none);
        CHECK(p_zero.hash == 0);
        CHECK(p_zero.blob.empty());
        CHECK(p_zero.mlp[10].steer_vec_off == k_no_offset);

        Settings s_active{};
        s_active.steer_path = steer_path;
        s_active.steer_scale = 2.0f;
        const ParsedPlan p_steer = parse(s_active);
        CHECK(p_steer.kind == Kind::steer);
        CHECK(p_steer.mlp[10].has_steer());
        CHECK(p_steer.mlp[10].steer_vec_off % 16 == 0);
        CHECK(std::fabs(p_steer.mlp[10].steer_alpha - 0.8f) < 1e-6f);
        const auto* vec = reinterpret_cast<const float*>(p_steer.blob.data() + p_steer.mlp[10].steer_vec_off);
        CHECK(std::fabs(vec[3] - 2.5f) < 1e-6f);

        Settings s_combo{};
        s_combo.ablation_path = plain_path;
        s_combo.steer_path = steer_path;
        s_combo.steer_scale = 2.0f;
        const ParsedPlan p_combo1 = parse(s_combo);
        const ParsedPlan p_combo2 = parse(s_combo);
        CHECK(p_combo1.kind == Kind::combined);
        CHECK(p_combo1.hash == p_combo2.hash);
        CHECK(p_combo1.hash != p_steer.hash);
    }

    std::puts("edit_parser: PASS");
    return EXIT_SUCCESS;
}
