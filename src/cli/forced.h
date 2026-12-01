#pragma once

#include "seppia/engine.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace seppia::cli {

struct ForcedItem {
    std::string name;
    std::vector<int32_t> prompt;
    std::vector<int32_t> output;
};

std::vector<ForcedItem> load_forced_items(const std::filesystem::path& path, int skip, int limit);

std::string run_forced(Engine& engine, const std::filesystem::path& path, double temperature,
                       int skip, int items, const std::filesystem::path& trace_path,
                       int free_seed = -1);

}  // namespace seppia::cli
