#pragma once

#include "seppia/engine.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace seppia::model {
class Runtime;
}

namespace seppia::validate {

class LogitsSession {
  public:
    explicit LogitsSession(const Options& options);
    ~LogitsSession() noexcept;

    LogitsSession(const LogitsSession&) = delete;
    LogitsSession& operator=(const LogitsSession&) = delete;

    std::vector<float> prefill_logits(std::span<const int32_t> ids);
    std::vector<float> decode_logits(int32_t token, int pos);

  private:
    std::unique_ptr<model::Runtime> runtime_;
};

}  // namespace seppia::validate
