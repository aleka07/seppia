#pragma once

#include "core/cuda/heap.h"
#include "core/cuda/memory.h"
#include "kernels/vision/vision.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>

namespace seppia::model {

struct VisionLayer {
    const float* ln1_w = nullptr;
    const float* ln1_b = nullptr;
    const float* ln2_w = nullptr;
    const float* ln2_b = nullptr;
    const float* ls1 = nullptr;
    const float* ls2 = nullptr;
    const uint16_t* wqkv = nullptr;
    const float* bqkv = nullptr;
    const uint16_t* wo = nullptr;
    const float* bo = nullptr;
    const uint16_t* fc = nullptr;
    const float* bfc = nullptr;
    const uint16_t* proj = nullptr;
    const float* bproj = nullptr;
};

struct VisionWeights {
    cuda::Heap heap;
    const uint16_t* patch_w = nullptr;
    const float* pos = nullptr;
    const float* cls = nullptr;
    const float* ln_pre_w = nullptr;
    const float* ln_pre_b = nullptr;
    std::array<VisionLayer, kernels::vision::k_layers> layers{};
    const uint16_t* proj_in = nullptr;
    const uint16_t* proj_out = nullptr;
    const float* inv_freq = nullptr;
    std::size_t weight_bytes = 0;
};

bool has_vision_weights(const std::filesystem::path& path);

VisionWeights load_vision_weights(const std::filesystem::path& path, Stream stream);

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                  const gpu::Paths& paths, Stream stream);

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px);

    static constexpr int padded_tokens(int tokens) noexcept {
        return (tokens + 15) / 16 * 16;
    }

    std::size_t workspace_bytes(int height_px, int width_px) const noexcept;
    std::size_t weight_bytes() const noexcept { return weights_.weight_bytes; }
    void set_score_bytes(std::size_t bytes) noexcept { score_bytes_ = bytes; }

    std::function<void(int stage, const float* h_dev, int tokens)> observer;

  private:
    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    VisionWeights weights_;
    std::size_t score_bytes_ = std::size_t{256} << 20;
};

}  // namespace seppia::model
