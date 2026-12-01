#pragma once

#include "seppia/engine.h"

#include <string>
#include <string_view>

namespace seppia::cli {

std::string format_banner(const LiveStats& stats, std::string_view url, bool is_tty);
void print_banner(const LiveStats& stats, std::string_view url, bool is_tty);

}  // namespace seppia::cli
