#pragma once

// [Agent] Zero-overhead per-request fast-path telemetry ([seppia:perf]) and optional NVTX3
// stage ranges, ported 1:1 from tela (src/core/perf.h). 100% CUDA-free (lives in core/host).

#include "seppia/engine.h"

#include <cstddef>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define SEPPIA_HAS_NVTX 1
#define NVTX_AS_SYSTEM_HEADER
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace seppia::perf {

struct Gate {
    bool seen = false;
    bool off = false;
    bool warn_off = false;
    const char* reason = nullptr;

    void hit(bool active, const char* off_reason = nullptr, bool is_warn = true) noexcept {
        seen = true;
        if (!active && (!off || (is_warn && !warn_off))) {
            off = true;
            warn_off = is_warn;
            reason = off_reason ? off_reason : "unknown";
        }
    }
};

struct State {
    Gate decode_graph;
    Gate spec_graph;
    Gate l2_hints;
    Gate prefill_gemm_pin;
    Gate sliding_l2_split;
    mutable std::mutex notes_mu;
    std::unordered_map<std::string_view, std::pair<std::size_t, const char*>> notes;

    void reset();
    void note(const char* tag, const char* reason);  // fallback-only audit note (zero cost on fast path)
    void emit(KvFormat kv_fmt, const GenerateStats& stats) const;
};

State& state();

struct Range {
#ifdef SEPPIA_HAS_NVTX
    explicit Range(const char* name) noexcept { nvtxRangePushA(name); }
    ~Range() noexcept { nvtxRangePop(); }
#else
    explicit Range(const char*) noexcept {}
#endif
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
};

}  // namespace seppia::perf
