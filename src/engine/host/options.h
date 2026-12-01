#pragma once

#include "seppia/engine.h"

#include <string_view>

namespace seppia {

struct ResolvedOptions {
    Options options{};
    gpu::Profile profile{};
    weights::Policy weight_policy{};
};

gpu::CtxLimit parse_ctx_limit(std::string_view spec);
void parse_host_budget(std::string_view spec, tier::Settings& tier);

Options options_from_env(Options base = {});
void validate_options(const Options& options);
ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts);

}  // namespace seppia
