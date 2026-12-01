#include "core/host/tensor.h"

#include <limits>
#include <stdexcept>

namespace seppia {
namespace {

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("tensor: element count overflow");
    }
    return a * b;
}

}  // namespace

Tensor::Tensor(void* data_in, weights::Storage storage_in, std::initializer_list<int> shape)
    : Tensor(data_in, storage_in, std::span<const int>(shape.begin(), shape.size())) {}

Tensor::Tensor(void* data_in, weights::Storage storage_in, std::span<const int> shape)
    : data(data_in), storage(storage_in), ndim(static_cast<int>(shape.size())) {
    if (shape.empty() || shape.size() > 4) {
        throw std::invalid_argument("tensor: rank must be in [1, 4]");
    }
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) throw std::invalid_argument("tensor: dimensions must be positive");
        ne[i] = shape[i];
    }
    for (std::size_t i = shape.size(); i < 4; ++i) ne[i] = 1;
}

std::size_t Tensor::numel() const {
    if (ndim == 0) return 0;
    if (ndim < 0 || ndim > 4) throw std::invalid_argument("tensor: invalid ndim");
    std::size_t total = 1;
    for (int i = 0; i < ndim; ++i) {
        if (ne[i] <= 0) throw std::invalid_argument("tensor: dimensions must be positive");
        total = checked_mul(total, static_cast<std::size_t>(ne[i]));
    }
    return total;
}

std::size_t Tensor::bytes() const {
    if (ndim == 0) return 0;
    if (ndim < 0 || ndim > 4) throw std::invalid_argument("tensor: invalid ndim");
    for (int i = 0; i < ndim; ++i) {
        if (ne[i] <= 0) throw std::invalid_argument("tensor: dimensions must be positive");
    }
    std::size_t rows = 1;
    for (int i = 1; i < ndim; ++i) {
        rows = checked_mul(rows, static_cast<std::size_t>(ne[i]));
    }
    const auto total = weights::storage_bytes(storage, static_cast<std::size_t>(ne[0]), rows);
    if (!total) {
        throw std::runtime_error("tensor: incompatible shape or overflow for storage type");
    }
    return *total;
}

}  // namespace seppia
