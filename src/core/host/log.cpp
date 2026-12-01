#include "core/host/log.h"

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <cstdio>
#include <mutex>
#include <string>

namespace seppia::log {
namespace {

spdlog::level::level_enum to_spdlog(Level level) noexcept {
    switch (level) {
        case Level::trace: return spdlog::level::trace;
        case Level::debug: return spdlog::level::debug;
        case Level::info:  return spdlog::level::info;
        case Level::warn:  return spdlog::level::warn;
        case Level::error: return spdlog::level::err;
        case Level::off:   return spdlog::level::off;
    }
    return spdlog::level::info;
}

}  // namespace

void init(Level level) {
    static std::once_flag once;
    std::call_once(once, [] {
        auto logger = spdlog::stderr_color_mt("seppia");
        logger->set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
        spdlog::set_default_logger(std::move(logger));
    });
    set_level(level);
}

void set_level(Level level) { spdlog::set_level(to_spdlog(level)); }

void emit(std::string_view word, std::string_view fields) {
    std::string line(word);
    if (!fields.empty()) {
        line += ' ';
        line += fields;
    }
    line += '\n';
    std::fwrite(line.data(), 1, line.size(), stderr);
}

void info(std::string_view msg) { spdlog::info("{}", msg); }
void warn(std::string_view msg) { spdlog::warn("{}", msg); }
void error(std::string_view msg) { spdlog::error("{}", msg); }

}  // namespace seppia::log
