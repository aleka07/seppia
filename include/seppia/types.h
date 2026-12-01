#pragma once

// [Agent] Shared leaf vocabulary for public seam headers: opaque CUDA stream handle,
// const-correct device memory spans, and Inkling-2-Mini compile-time model constants.
// Contains zero CUDA headers so every seam compiles cleanly on CPU-only builds.

#include <cstddef>
#include <cstdint>

struct CUstream_st;

namespace seppia {

using StreamHandle = CUstream_st*;

// [Agent] Inkling-2-Mini (`inkling2_loop`) compile-time architecture constants.
inline constexpr int kPhysicalLayers = 24;
inline constexpr int kLoopStart = 6;
inline constexpr int kLoopEnd = 18;
inline constexpr int kLoopPasses = 3;
inline constexpr int kTotalVisits = 48;
inline constexpr int kKvFullVisits = 8;
inline constexpr int kKvSlidingVisits = 40;
inline constexpr int kHidden = 2304;
inline constexpr int kQueryHeads = 24;
inline constexpr int kKvHeads = 8;
inline constexpr int kKvHeadDim = 128;
inline constexpr int kInter = 1152;
inline constexpr int kExperts = 128;
inline constexpr int kTopK = 8;
inline constexpr int kVocabPadded = 201024;
inline constexpr int kVocabUnpadded = 200058;

// [Agent] Contiguous or 2D-strided mutable device region (used for restore targets).
struct DeviceSpan {
    void* ptr = nullptr;
    size_t bytes = 0;
    size_t stride = 0;
    size_t count = 1;

    constexpr size_t total_bytes() const noexcept { return bytes * count; }
};

// [Agent] Read-only counterpart of DeviceSpan (used for park sources & checkpoint views).
struct ConstDeviceSpan {
    const void* ptr = nullptr;
    size_t bytes = 0;
    size_t stride = 0;
    size_t count = 1;

    constexpr size_t total_bytes() const noexcept { return bytes * count; }
};

}  // namespace seppia
