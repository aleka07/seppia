#include "core/host/checkpoint.h"

#include "core/host/parse.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace seppia::checkpoint {
namespace {

bool is_gguf_file(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (!fs::is_regular_file(path)) return false;
    if (parse::ascii_lower(path.extension().string()) == ".gguf") return true;
    std::ifstream in(path, std::ios::binary);
    char magic[4]{};
    return in.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0;
}

}  // namespace

Bundle::Bundle(const std::filesystem::path& path) : path_(path) {
    if (is_gguf_file(path)) {
        container_ = weights::Container::gguf;
        gguf_ = std::make_unique<gguf::File>(path);
        tensors_.reserve(gguf_->tensors().size());
        index_.reserve(gguf_->tensors().size());
        for (const gguf::TensorInfo& t : gguf_->tensors()) {
            TensorInfo info;
            info.name = t.name;
            info.storage = t.storage;
            info.shape = t.ne;
            info.data = t.data;
            info.file_offset = t.file_offset;
            info.bytes = t.bytes;
            info.file_path = gguf_->path();
            index_.emplace(info.name, tensors_.size());
            tensors_.push_back(std::move(info));
        }
        return;
    }

    container_ = weights::Container::safetensors;
    safetensors_ = std::make_unique<safetensors::Bundle>(path);
    const std::vector<std::string> all_names = safetensors_->names();
    tensors_.reserve(all_names.size());
    index_.reserve(all_names.size());
    for (const std::string& name : all_names) {
        const safetensors::Entry entry = safetensors_->require(name);
        if (!entry->storage) continue;
        TensorInfo info;
        info.name = entry->name;
        info.storage = *entry->storage;
        info.shape = entry->shape;
        info.data = entry->data;
        info.file_offset = entry->file_offset;
        info.bytes = entry->bytes;
        info.file_path = entry.file->path();
        index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
    }
}

std::vector<std::string_view> Bundle::names() const {
    std::vector<std::string_view> out;
    out.reserve(tensors_.size());
    for (const TensorInfo& t : tensors_) out.push_back(t.name);
    return out;
}

const TensorInfo* Bundle::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& Bundle::require(std::string_view name) const {
    const TensorInfo* t = find(name);
    if (!t) {
        throw std::runtime_error("checkpoint " + path_.string() + ": missing tensor " +
                                 std::string(name));
    }
    return *t;
}

void Bundle::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const TensorInfo& t = require(name);
    if (dst_bytes != t.bytes) {
        throw std::runtime_error("checkpoint " + path_.string() + ": tensor " + std::string(name) +
                                 " size mismatch (got " + std::to_string(dst_bytes) + ", need " +
                                 std::to_string(t.bytes) + ")");
    }
    if (t.bytes > 0) std::memcpy(dst, t.data, t.bytes);
}

std::vector<std::byte> Bundle::read_bytes(std::string_view name) const {
    const TensorInfo& t = require(name);
    std::vector<std::byte> out(t.bytes);
    if (t.bytes > 0) std::memcpy(out.data(), t.data, t.bytes);
    return out;
}

std::vector<float> Bundle::read_f32(std::string_view name) const {
    if (gguf_) return gguf_->read_f32(name);
    return safetensors_->read_f32(name);
}

}  // namespace seppia::checkpoint
