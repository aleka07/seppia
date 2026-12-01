#include "core/cuda/arena.h"

#include "core/cuda/check.h"

#include <cuda_runtime.h>

#include <utility>

namespace seppia::cuda {

Arena::Arena(std::size_t bytes) { resize(bytes); }

Arena::Arena(const layout::Placement& placement) { resize(placement.total_bytes); }

Arena::~Arena() noexcept { release(); }

Arena::Arena(Arena&& other) noexcept
    : base_(std::exchange(other.base_, nullptr)),
      capacity_bytes_(std::exchange(other.capacity_bytes_, 0)) {}

Arena& Arena::operator=(Arena&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, nullptr);
        capacity_bytes_ = std::exchange(other.capacity_bytes_, 0);
    }
    return *this;
}

void Arena::resize(std::size_t bytes) {
    if (bytes == capacity_bytes_) return;
    release();
    if (bytes == 0) return;
    void* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    base_ = static_cast<std::byte*>(ptr);
    capacity_bytes_ = bytes;
}

void Arena::resize(const layout::Placement& placement) { resize(placement.total_bytes); }

bool Arena::try_resize(std::size_t bytes) {
    if (bytes == capacity_bytes_) return true;
    release();
    if (bytes == 0) return true;
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            return false;
        }
        CUDA_CHECK(err);
    }
    base_ = static_cast<std::byte*>(ptr);
    capacity_bytes_ = bytes;
    return true;
}

void Arena::release() noexcept {
    if (base_ != nullptr) {
        (void)cudaFree(base_);
        base_ = nullptr;
    }
    capacity_bytes_ = 0;
}

}  // namespace seppia::cuda
