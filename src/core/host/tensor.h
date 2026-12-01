#pragma once

#include "seppia/weights.h"

#include <cstddef>
#include <initializer_list>
#include <span>

namespace seppia {

struct Tensor {
    void* data = nullptr;
    weights::Storage storage = weights::Storage::bf16;
    int ne[4] = {1, 1, 1, 1};
    int ndim = 0;

    Tensor() noexcept = default;
    Tensor(void* data, weights::Storage storage, std::initializer_list<int> shape);
    Tensor(void* data, weights::Storage storage, std::span<const int> shape);

    std::size_t numel() const;
    std::size_t bytes() const;

    template <class T>
    T* ptr() const noexcept {
        return static_cast<T*>(data);
    }
};

}  // namespace seppia
