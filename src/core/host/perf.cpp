// [Agent] Structured [seppia:perf] telemetry output for every generation request (ported 1:1 from tela).
#include "core/host/perf.h"

#include <cstdio>
#include <string>

namespace seppia::perf {
namespace {

std::string format_gate(const Gate& g) {
    if (!g.seen) return "N/A";
    if (!g.off) return "ON";
    return std::string("OFF(") + (g.reason ? g.reason : "unknown") + ")";
}

const char* reuse_name(ReuseMode m) noexcept {
    switch (m) {
        case ReuseMode::none: return "none";
        case ReuseMode::extend: return "extend";
        case ReuseMode::checkpoint: return "checkpoint";
        case ReuseMode::parked: return "parked";
    }
    return "unknown";
}

void write_stderr(std::string_view line) {
    std::string out(line);
    out += '\n';
    std::fwrite(out.data(), 1, out.size(), stderr);
}

}  // namespace

State& state() {
    static State s;
    return s;
}

void State::reset() {
    decode_graph = spec_graph = l2_hints = prefill_gemm_pin = sliding_l2_split = {};
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
}

void State::note(const char* tag, const char* reason) {
    std::lock_guard<std::mutex> lk(notes_mu);
    auto& entry = notes[tag];
    ++entry.first;
    if (!entry.second) entry.second = reason;
}

void State::emit(KvFormat kv_fmt, const GenerateStats& stats) const {
    const double accept = stats.spec_rounds > 0
                              ? static_cast<double>(stats.spec_accepted) / static_cast<double>(stats.spec_rounds)
                              : 0.0;
    const double total_s = stats.prefill_seconds + stats.decode_seconds;
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "[seppia:perf] decode_graph=%s spec_graph=%s l2_hints=%s prefill_gemm_pin=%s sliding_l2_split=%s "
        "kv_format=%.*s reuse=%s reused=%d prefilled=%d generated=%d accept=%.2f/rnd "
        "prefill=%.3fs decode=%.3fs ttft=%.3fs total=%.3fs",
        format_gate(decode_graph).c_str(), format_gate(spec_graph).c_str(), format_gate(l2_hints).c_str(),
        format_gate(prefill_gemm_pin).c_str(), format_gate(sliding_l2_split).c_str(),
        static_cast<int>(kv_format_name(kv_fmt).size()), kv_format_name(kv_fmt).data(),
        reuse_name(stats.reuse), stats.reused_tokens, stats.prompt_tokens - stats.reused_tokens,
        stats.generated_tokens, accept, stats.prefill_seconds, stats.decode_seconds, stats.ttft_seconds, total_s);
    write_stderr(buf);

    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    const std::pair<const char*, const Gate*> gates[] = {
        {"decode_graph", &decode_graph},
        {"spec_graph", &spec_graph},
        {"l2_hints", &l2_hints},
        {"prefill_gemm_pin", &prefill_gemm_pin},
        {"sliding_l2_split", &sliding_l2_split},
    };
    for (const auto& [name, g] : gates) {
        if (g->warn_off) {
            add_warn(std::string(name) + "=OFF(" + (g->reason ? g->reason : "unknown") + ")");
        }
    }
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        for (const auto& [tag, info] : notes) {
            add_warn(std::string(tag) + "(x" + std::to_string(info.first) + ": " +
                     (info.second ? info.second : "fallback") + ")");
        }
    }
    if (!warns.empty()) write_stderr("[seppia:perf:warn] " + warns);
}

}  // namespace seppia::perf
