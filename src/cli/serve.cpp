#include "cli/args.h"
#include "cli/banner.h"
#include "cli/commands.h"
#include "core/host/log.h"
#include "core/host/os.h"
#include "core/host/parse.h"
#include "engine/host/fake.h"
#include "image/image.h"
#include "seppia/engine.h"
#include "serve/http.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace seppia::cli {
namespace {

int g_stop_pipe[2] = {-1, -1};

void on_signal(int) noexcept {
    const char c = 's';
    if (g_stop_pipe[1] >= 0) (void)!::write(g_stop_pipe[1], &c, 1);
}

std::optional<log::Level> parse_log_level(std::string_view raw) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(raw));
    if (lower == "trace") return log::Level::trace;
    if (lower == "debug") return log::Level::debug;
    if (lower == "info") return log::Level::info;
    if (lower == "warn" || lower == "warning") return log::Level::warn;
    if (lower == "error") return log::Level::error;
    if (lower == "off") return log::Level::off;
    return std::nullopt;
}

int tokenizer_max_length(const std::filesystem::path& model_path) {
    if (!std::filesystem::is_directory(model_path)) return 65536;
    std::ifstream in(model_path / "tokenizer_config.json");
    if (!in) return 65536;
    try {
        const auto cfg = nlohmann::json::parse(in);
        if (const auto it = cfg.find("model_max_length"); it != cfg.end() && it->is_number()) {
            return static_cast<int>(std::min<double>(it->get<double>(), 1048576.0));
        }
    } catch (const nlohmann::json::exception&) {
    }
    return 65536;
}

Sampling generation_defaults(const std::filesystem::path& model_path) {
    Sampling s;
    if (!std::filesystem::is_directory(model_path)) return s;
    std::ifstream in(model_path / "generation_config.json");
    if (!in) return s;
    try {
        const auto cfg = nlohmann::json::parse(in);
        if (const auto it = cfg.find("temperature"); it != cfg.end() && it->is_number()) {
            s.temperature = it->get<float>();
        }
        if (const auto it = cfg.find("top_p"); it != cfg.end() && it->is_number()) {
            s.top_p = it->get<float>();
        }
        if (const auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) {
            const int k = it->get<int>();
            if (k > 0) s.top_k = k;
        }
    } catch (const nlohmann::json::exception&) {
    }
    return s;
}

std::vector<int32_t> fake_echo_reply(const text::Tokenizer& tok, const Prompt& prompt) {
    const std::string decoded = tok.decode(prompt.ids);
    const std::string open = std::string(text::k_message_user) + std::string(text::k_content_text);
    std::string last_user;
    for (std::size_t pos = 0;;) {
        const std::size_t a = decoded.find(open, pos);
        if (a == std::string::npos) break;
        const std::size_t b = decoded.find(text::k_end_message, a + open.size());
        if (b == std::string::npos) break;
        last_user = decoded.substr(a + open.size(), b - a - open.size());
        pos = b + text::k_end_message.size();
    }
    const std::string no_think = std::string(text::k_message_model) + std::string(text::k_content_text);
    std::string reply;
    if (decoded.ends_with(no_think)) {
        reply = "You said: " + last_user;
        reply.append(text::k_end_message).append(text::k_end_sampling);
    } else {
        reply.append(text::k_message_model).append(text::k_content_thinking);
        reply.append("Thinking about: ").append(last_user).append(text::k_end_message);
        reply.append(text::k_message_model).append(text::k_content_text);
        reply.append("You said: ").append(last_user).append(text::k_end_message).append(text::k_end_sampling);
    }
    return tok.encode(reply, true);
}

}  // namespace

int serve(int argc, char** argv) {
    EngineFlags ef;
    std::string host = "127.0.0.1";
    std::string model_id;
    std::string log_level = "INFO";
    int port = 8003;
    int max_queue = 4;
    int max_model_len = 0;
    int image_max_tokens = 4096;
    int max_images = 16;
    int max_image_tokens = 32768;
    double fake_delay = 0.02;
    double temperature = -1.0;
    double top_p = -1.0;
    int top_k = -1;
    bool fake = false;
    bool no_banner = false;

    ArgParser ap("seppia serve", "OpenAI-compatible HTTP/SSE server and offline sepia chat UI.");
    add_engine_flags(ap, ef);
    ap.option("--host", "ADDR", "address to bind (default: 127.0.0.1)", &host);
    ap.option("--port", "PORT", "port to listen on (default: 8003)", &port);
    ap.option("--max-queue", "N", "waiting requests allowed behind active job (default: 4)", &max_queue);
    ap.option("--max-model-len", "N", "override API context limit", &max_model_len);
    ap.option("--model-id", "NAME", "model name reported by API", &model_id);
    ap.flag("--fake", "serve deterministic CPU FakeEngine", &fake);
    ap.option("--fake-delay", "SEC", "per-token delay for --fake (default: 0.02)", &fake_delay);
    ap.option("--log-level", "LEVEL", "TRACE, DEBUG, INFO, WARN, ERROR, OFF (default: INFO)", &log_level);
    ap.flag("--no-banner", "suppress startup banner", &no_banner);
    ap.option("--temperature", "F", "default sampling temperature [0, 2]", &temperature);
    ap.option("--top-p", "F", "default nucleus sampling top_p (0, 1]", &top_p);
    ap.option("--top-k", "N", "default top_k (0 = off)", &top_k);
    ap.option("--image-max-tokens", "N", "max tokens (40x40 tiles) per single image (default: 4096)", &image_max_tokens);
    ap.option("--max-images", "N", "max images per request; extras omitted with a note (default: 16)", &max_images);
    ap.option("--max-image-tokens", "N", "max total image tokens across all images in a request (default: 32768)", &max_image_tokens);
    ap.parse(argc, argv);

    if (image_max_tokens < 1 || image_max_tokens > image::k_max_tokens || max_images < 0 || max_image_tokens < 0) {
        std::cerr << "seppia serve: error: invalid image limits\n";
        return 2;
    }
    if (ap.given("--temperature") && (temperature < 0.0 || temperature > 2.0)) {
        std::cerr << "seppia serve: error: --temperature must be in [0, 2]\n";
        return 2;
    }
    if (ap.given("--top-p") && (top_p <= 0.0 || top_p > 1.0)) {
        std::cerr << "seppia serve: error: --top-p must be in (0, 1]\n";
        return 2;
    }
    if (max_queue < 0 || port < 0 || port > 65535) {
        std::cerr << "seppia serve: error: invalid --port or --max-queue\n";
        return 2;
    }

    const auto parsed_level = parse_log_level(log_level);
    if (!parsed_level.has_value()) {
        std::cerr << "seppia serve: error: unknown --log-level '" << log_level << "'\n";
        return 2;
    }
    log::init(*parsed_level);
    std::signal(SIGPIPE, SIG_IGN);

    try {
        const Options options = build_engine_options(ap, ef);
        if (options.model_path.empty()) {
            std::cerr << ap.usage() << "seppia serve: error: MODEL path is required\n";
            return 2;
        }

        const auto t_start = std::chrono::steady_clock::now();
        const text::ChatFormat fmt = text::ChatFormat::load(options.model_path);

        std::unique_ptr<Engine> engine;
        if (fake) {
            FakeConfig cfg;
            cfg.model_id = model_id.empty() ? "inkling-2-mini-fake" : model_id;
            cfg.max_ctx_tokens = options.overrides.ctx.has_value()
                                     ? options.overrides.ctx->tokens
                                     : tokenizer_max_length(options.model_path);
            cfg.has_vision = options.overrides.has_vision.value_or(true);
            cfg.token_delay_s = std::max(0.0, fake_delay);
            cfg.responder = [&fmt](const Prompt& p) { return fake_echo_reply(fmt.tokenizer(), p); };
            engine = std::make_unique<FakeEngine>(std::move(cfg));
        } else {
            engine = open_engine(options);
        }

        serve::ServerOptions srv_opts;
        srv_opts.max_queue = max_queue;
        srv_opts.max_model_len = max_model_len;
        srv_opts.model_id = model_id;
        srv_opts.sampling = generation_defaults(options.model_path);
        if (ap.given("--temperature")) srv_opts.sampling.temperature = static_cast<float>(temperature);
        if (ap.given("--top-p")) srv_opts.sampling.top_p = static_cast<float>(top_p);
        if (ap.given("--top-k")) {
            srv_opts.sampling.top_k = top_k > 0 ? std::optional<int>(top_k) : std::nullopt;
        }
        srv_opts.images.enabled = engine->has_vision();
        srv_opts.images.limits.max_tokens = image_max_tokens;
        srv_opts.images.max_images = max_images;
        srv_opts.images.max_total_tokens = max_image_tokens;

        serve::Server server(*engine, fmt, srv_opts);
        if (!server.bind(host, port)) {
            log::error("cannot bind " + host + ":" + std::to_string(port));
            return 1;
        }

        if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        LiveStats stats = engine->live_stats();
        if (stats.model_id.empty()) stats.model_id = server.model_id();
        if (stats.ready_s <= 0.0) {
            stats.ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        }
        const std::string url = "http://" + host + ":" + std::to_string(server.port());
        if (!no_banner) print_banner(stats, url, os::is_tty_stdout());

        bool listened = true;
        std::thread listener([&] {
            listened = server.listen();
            on_signal(0);
        });

        char ch = 0;
        while (::read(g_stop_pipe[0], &ch, 1) < 0 && errno == EINTR) {
        }
        server.stop();
        listener.join();
        ::close(g_stop_pipe[0]);
        ::close(g_stop_pipe[1]);
        g_stop_pipe[0] = g_stop_pipe[1] = -1;

        if (!listened) {
            log::error("listen failed on " + host + ":" + std::to_string(server.port()));
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        log::error(e.what());
        return 1;
    }
}

}  // namespace seppia::cli
