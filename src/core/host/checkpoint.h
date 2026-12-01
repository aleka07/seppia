#pragma once

#include "core/host/gguf.h"
#include "core/host/safetensors.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::checkpoint {

struct TensorInfo {
    std::string name;
    weights::Storage storage = weights::Storage::bf16;
    std::vector<int64_t> shape;
    const std::byte* data = nullptr;
    uint64_t file_offset = 0;
    std::size_t bytes = 0;
    std::filesystem::path file_path;
};

class Bundle {
  public:
    explicit Bundle(const std::filesystem::path& path);
    Bundle(const Bundle&) = delete;
    Bundle& operator=(const Bundle&) = delete;
    Bundle(Bundle&&) noexcept = default;
    Bundle& operator=(Bundle&&) noexcept = default;

    weights::Container container() const noexcept { return container_; }
    const std::filesystem::path& path() const noexcept { return path_; }
    std::size_t size() const noexcept { return tensors_.size(); }
    std::vector<std::string_view> names() const;

    const TensorInfo* find(std::string_view name) const noexcept;
    const TensorInfo& require(std::string_view name) const;
    bool contains(std::string_view name) const noexcept { return find(name) != nullptr; }

    void read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const;
    std::vector<std::byte> read_bytes(std::string_view name) const;
    std::vector<float> read_f32(std::string_view name) const;

    const gguf::File* gguf() const noexcept { return gguf_.get(); }
    const safetensors::Bundle* safetensors() const noexcept { return safetensors_.get(); }

  private:
    std::filesystem::path path_;
    weights::Container container_ = weights::Container::safetensors;
    std::unique_ptr<safetensors::Bundle> safetensors_;
    std::unique_ptr<gguf::File> gguf_;
    std::vector<TensorInfo> tensors_;
    safetensors::StringMap<std::size_t> index_;
};

}  // namespace seppia::checkpoint
