#pragma once

#include <cstdint>
#include <string_view>

namespace seppia::log {

enum class Level : uint8_t {
    trace,
    debug,
    info,
    warn,
    error,
    off,
};

void init(Level level = Level::info);
void set_level(Level level);
void emit(std::string_view word, std::string_view fields = {});
void info(std::string_view msg);
void warn(std::string_view msg);
void error(std::string_view msg);

}  // namespace seppia::log
