#include "draft/cuda/dspark.h"

#include "core/cuda/check.h"
#include "core/cuda/uploader.h"
#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "core/host/parse.h"
#include "core/host/perf.h"
#include "draft/host/shared.h"
#include "kernels/dense/dense.h"
#include "kernels/draft/shortlist.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::draft {
namespace {

namespace kd = kernels::draft;
namespace kdense = kernels::dense;

constexpr int k_hidden = kd::k_hidden;
constexpr int k_local_slots = kd::k_window + kd::k_block_tokens;
constexpr int k_commit_piece = 512;
constexpr int k_fold_slice_rows = 4096;
constexpr int k_note_stage_tokens = 1024;
constexpr bool k_global_fp8 = true;
constexpr std::size_t k_global_slot_bytes = std::size_t(kd::k_kv_dim) * (k_global_fp8 ? 1 : 2);
constexpr std::size_t k_local_ring_bytes = std::size_t(kd::k_window) * kd::k_kv_dim * 2;
constexpr std::size_t k_checkpoint_head_bytes =
    4 * k_local_ring_bytes + 2 * std::size_t(kd::k_window) * sizeof(int32_t) +
    std::size_t(k_hidden) * sizeof(uint16_t);
constexpr std::size_t k_blas_ws_bytes = std::size_t{4} << 20;
constexpr std::size_t k_heap_va_reserve_bytes = std::size_t{2} << 30;
constexpr int k_special_token_begin = 199990;

constexpr std::size_t k_note_ids_off = 0;
constexpr std::size_t k_note_ids_bytes = std::size_t(k_note_stage_tokens) * sizeof(int32_t);
constexpr std::size_t k_note_seg_off = math::align_up(k_note_ids_off + k_note_ids_bytes, 256);
constexpr std::size_t k_note_seg_bytes = 256;
constexpr std::size_t k_note_w1_off = math::align_up(k_note_seg_off + k_note_seg_bytes, 256);
constexpr std::size_t k_note_w1_bytes =
    std::size_t(k_note_stage_tokens) * kd::k_rank * sizeof(uint16_t);
constexpr std::size_t k_note_stage_bytes = math::align_up(k_note_w1_off + k_note_w1_bytes, 256);

constexpr bool is_local_layer(int layer) noexcept { return layer != 1; }

std::filesystem::path find_dspark_in_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    const fs::path mtp = dir / "mtp.safetensors";
    if (fs::is_regular_file(mtp)) return mtp;

    std::vector<fs::path> ggufs;
    std::error_code ec;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string lower = parse::ascii_lower(entry.path().filename().string());
        if (lower.starts_with("dspark-") && lower.ends_with(".gguf")) {
            ggufs.push_back(entry.path());
        }
    }
    if (!ggufs.empty()) {
        std::sort(ggufs.begin(), ggufs.end());
        return ggufs.front();
    }
    return {};
}

std::filesystem::path resolve_weights_file(const Settings& settings,
                                           const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (settings.weights_path.has_value()) {
        const fs::path& explicit_path = *settings.weights_path;
        if (fs::is_directory(explicit_path)) {
            if (fs::path found = find_dspark_in_dir(explicit_path); !found.empty()) return found;
            throw std::runtime_error("draft::dspark: no mtp.safetensors or dspark-*.gguf in " +
                                     explicit_path.string());
        }
        if (!fs::is_regular_file(explicit_path)) {
            throw std::runtime_error("draft::dspark: weights file not found: " +
                                     explicit_path.string());
        }
        return explicit_path;
    }

    const fs::path search_dir =
        fs::is_directory(model_path) ? model_path : model_path.parent_path();
    if (!search_dir.empty()) {
        if (fs::path found = find_dspark_in_dir(search_dir); !found.empty()) return found;
    }
    throw std::runtime_error("draft::dspark: cannot find mtp.safetensors or dspark-*.gguf near " +
                             model_path.string());
}

bool shape_matches(const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& info,
                   const std::vector<int64_t>& expected_row_major) {
    if (info.shape.size() != expected_row_major.size()) return false;
    if (bundle.container() == weights::Container::gguf && info.shape.size() == 2) {
        return info.shape[0] == expected_row_major[1] && info.shape[1] == expected_row_major[0];
    }
    return info.shape == expected_row_major;
}

int64_t tensor_rows(const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& info) {
    SEPPIA_CHECK(info.shape.size() == 2, "draft::dspark: expected 2D tensor");
    return bundle.container() == weights::Container::gguf ? info.shape[1] : info.shape[0];
}

int64_t tensor_cols(const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& info) {
    SEPPIA_CHECK(info.shape.size() == 2, "draft::dspark: expected 2D tensor");
    return bundle.container() == weights::Container::gguf ? info.shape[0] : info.shape[1];
}

void stage_bf16_upload(const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& info,
                       void* dst_dev, std::vector<cuda::UploadSlice>& slices,
                       std::vector<std::vector<uint16_t>>& converted_host) {
    if (info.storage == weights::Storage::bf16) {
        slices.push_back(cuda::UploadSlice{
            info.file_path,
            info.file_offset,
            info.bytes,
            dst_dev,
            info.data,
        });
        return;
    }
    const std::vector<float> values = bundle.read_f32(info.name);
    std::vector<uint16_t> bf16(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        bf16[i] = f32_to_bf16(values[i]);
    }
    converted_host.push_back(std::move(bf16));
    const std::vector<uint16_t>& owned = converted_host.back();
    slices.push_back(cuda::UploadSlice{
        {},
        0,
        owned.size() * sizeof(uint16_t),
        dst_dev,
        reinterpret_cast<const std::byte*>(owned.data()),
    });
}

void copy_small_host_pinned(void* dst_dev, const void* src_host, std::size_t bytes, Stream stream) {
    if (bytes == 0) return;
    if (std::optional<cuda::PinnedHost> stage = cuda::try_pin(bytes)) {
        std::memcpy(stage->data(), src_host, bytes);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, stage->data(), bytes, cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);
}

}  // namespace

Dspark::Dspark(const Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
               const std::filesystem::path& model_path, const SharedWeights& shared_weights,
               int max_ctx_tokens, Stream stream)
    : facts_(facts),
      use_cuda_graphs_(use_cuda_graphs),
      ctx_(std::min(max_ctx_tokens, k_draft_ctx)),
      max_tokens_(std::clamp(settings.max_tokens, 1, k_gamma)),
      shared_(shared_weights),
      last_stream_(stream) {
    SEPPIA_CHECK(max_ctx_tokens >= 2 * k_block, "draft::dspark: max_ctx_tokens must be >= 16");
    SEPPIA_CHECK(shared_.embed.data != nullptr && shared_.embed_norm_dev != nullptr &&
                     shared_.unembed.data != nullptr,
                 "draft::dspark: missing shared target weights");
    SEPPIA_CHECK(shared_.embed.format == weights::DenseFormat::bf16 &&
                     shared_.embed.cols == k_hidden,
                 "draft::dspark: shared embed must be BF16 [vocab, 2304]");
    SEPPIA_CHECK(shared_.unembed.cols == k_hidden &&
                     shared_.unembed.rows >= kd::k_candidates &&
                     shared_.unembed.rows <= k_logits_stride_elems,
                 "draft::dspark: shared unembed has invalid dimensions");

    vocab_ = shared_.unembed.rows;
    compact_vram_ = shared_.unembed.format != weights::DenseFormat::bf16 &&
                    shared_.unembed.format != weights::DenseFormat::fp8;
    paths_.l2_hints =
        facts_.has_l2_evict_first ? gpu::L2HintMode::evict_first : gpu::L2HintMode::off;
    paths_.pdl = facts_.has_pdl ? gpu::PdlMode::on : gpu::PdlMode::off;
    enable_pdl_ = paths_.pdl == gpu::PdlMode::on;

    heap_.reserve(k_heap_va_reserve_bytes);
    const std::filesystem::path weights_file = resolve_weights_file(settings, model_path);
    load_weights(weights_file, stream);
    init_scratch_and_shortlist(stream);
    if (use_cuda_graphs_) {
        capture_graphs(stream);
    } else {
        reset(stream);
        cuda::sync_setup(stream);
    }
}

Dspark::~Dspark() noexcept {
    if (note_inflight_) note_done_.sync_noexcept();
    cuda::drain_teardown(last_stream_);
}

void Dspark::load_weights(const std::filesystem::path& weights_file, Stream stream) {
    const checkpoint::Bundle bundle(weights_file);
    cuda::Uploader uploader(std::size_t{16} << 20, 4);

    uint64_t fp = math::fnv1a64("seppia.draft.dspark.v1");
    fp = math::hash_combine(fp, static_cast<uint64_t>(Kind::dspark));
    fp = math::hash_combine(fp, math::fnv1a64(weights_file.filename().string()));
    std::error_code fs_ec;
    fp = math::hash_combine(fp, static_cast<uint64_t>(std::filesystem::file_size(weights_file, fs_ec)));
    fp = math::hash_combine(fp, static_cast<uint64_t>(bundle.size()));
    for (std::string_view name : bundle.names()) {
        const checkpoint::TensorInfo& t = bundle.require(name);
        fp = math::hash_combine(fp, math::fnv1a64(name));
        fp = math::hash_combine(fp, static_cast<uint64_t>(t.bytes));
        fp = math::hash_combine(fp, static_cast<uint64_t>(t.storage));
    }

    const checkpoint::TensorInfo& gate0 = bundle.require("layers.0.mlp.gate_proj.weight");
    inter_ = static_cast<int>(tensor_rows(bundle, gate0));
    SEPPIA_CHECK(inter_ > 0 && tensor_cols(bundle, gate0) == k_hidden,
                 "draft::dspark: invalid layers.0.mlp.gate_proj.weight shape");

    const auto require_checked = [&](const std::string& name,
                                     const std::vector<int64_t>& shape) -> const checkpoint::TensorInfo& {
        const checkpoint::TensorInfo& t = bundle.require(name);
        if (!shape_matches(bundle, t, shape)) {
            throw std::runtime_error("draft::dspark: unexpected shape for " + name);
        }
        return t;
    };

    const auto persist_bf16 =
        [&](std::initializer_list<std::pair<std::string, std::vector<int64_t>>> parts)
        -> const uint16_t* {
        std::size_t total_elems = 0;
        for (const auto& [name, shape] : parts) {
            (void)require_checked(name, shape);
            std::size_t elems = 1;
            for (int64_t d : shape) elems *= static_cast<std::size_t>(d);
            total_elems += elems;
        }
        auto* dst = static_cast<uint16_t*>(heap_.alloc(total_elems * sizeof(uint16_t)));
        std::vector<cuda::UploadSlice> slices;
        std::vector<std::vector<uint16_t>> converted;
        std::size_t elem_off = 0;
        for (const auto& [name, shape] : parts) {
            const checkpoint::TensorInfo& t = bundle.require(name);
            stage_bf16_upload(bundle, t, dst + elem_off, slices, converted);
            std::size_t elems = 1;
            for (int64_t d : shape) elems *= static_cast<std::size_t>(d);
            elem_off += elems;
        }
        uploader.upload(slices, stream);
        return dst;
    };

    {
        (void)require_checked("fuse_weight", {4, 4});
        const std::vector<float> fw = bundle.read_f32("fuse_weight");
        std::array<uint16_t, 16> alpha_host{};
        for (int r = 0; r < 4; ++r) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < 4; ++c) mx = std::max(mx, fw[std::size_t(r) * 4 + c]);
            float ex[4]{};
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                ex[c] = std::exp(fw[std::size_t(r) * 4 + c] - mx);
                sum += ex[c];
            }
            for (int c = 0; c < 4; ++c) {
                alpha_host[std::size_t(r) * 4 + c] = f32_to_bf16(ex[c] / sum);
            }
        }
        auto* d_alpha = static_cast<uint16_t*>(heap_.alloc(sizeof(alpha_host)));
        copy_small_host_pinned(d_alpha, alpha_host.data(), sizeof(alpha_host), stream);
        alpha_ = d_alpha;
    }

    const std::size_t cat_rows_bytes = std::size_t(2) * inter_ * k_hidden * sizeof(uint16_t);
    const std::size_t fold_stage_bytes =
        std::size_t(k_fold_slice_rows) * (k_hidden + kd::k_rank) * sizeof(uint16_t);
    const std::size_t qkv_stage_bytes =
        std::size_t(3) * 2 * kd::k_kv_dim * k_hidden * sizeof(uint16_t);
    cuda::DeviceBuffer cat(std::max({cat_rows_bytes, fold_stage_bytes, qkv_stage_bytes}));

    const auto quantize_fp8_cat =
        [&](std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t cols = k_hidden) {
            int64_t rows = 0;
            std::vector<cuda::UploadSlice> slices;
            std::vector<std::vector<uint16_t>> converted;
            auto* base = static_cast<uint16_t*>(cat.data());
            for (const auto& [name, r] : parts) {
                const checkpoint::TensorInfo& t = require_checked(name, {r, cols});
                stage_bf16_upload(bundle, t, base + std::size_t(rows) * static_cast<std::size_t>(cols),
                                  slices, converted);
                rows += r;
            }
            uploader.upload(slices, stream);
            void* q = heap_.alloc(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
            auto* scales = static_cast<float*>(heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float)));
            kdense::quantize_fp8_rows(base, static_cast<int>(rows), static_cast<int>(cols), q, scales,
                                      stream);
            return weights::Dense{
                q, scales, nullptr, nullptr, static_cast<int>(rows), static_cast<int>(cols), 0,
                weights::DenseFormat::fp8,
            };
        };

    {
        auto kv_name = [](int l, const char* x) {
            return "layers." + std::to_string(l) + ".self_attn." + x + "_proj_ctx.weight";
        };
        const std::vector<int64_t> kv_shape{kd::k_kv_dim, k_hidden};
        if (!compact_vram_) {
            const uint16_t* all = persist_bf16({
                {kv_name(0, "k"), kv_shape},
                {kv_name(0, "v"), kv_shape},
                {kv_name(1, "k"), kv_shape},
                {kv_name(1, "v"), kv_shape},
                {kv_name(2, "k"), kv_shape},
                {kv_name(2, "v"), kv_shape},
            });
            for (int l = 0; l < kd::k_layers; ++l) {
                layers_[static_cast<std::size_t>(l)].wkv_ctx =
                    all + std::size_t(l) * 2 * kd::k_kv_dim * k_hidden;
            }
        }
        wkv_all_ = quantize_fp8_cat({
            {kv_name(0, "k"), kd::k_kv_dim},
            {kv_name(0, "v"), kd::k_kv_dim},
            {kv_name(1, "k"), kd::k_kv_dim},
            {kv_name(1, "v"), kd::k_kv_dim},
            {kv_name(2, "k"), kd::k_kv_dim},
            {kv_name(2, "v"), kd::k_kv_dim},
        });
    }

    for (int l = 0; l < kd::k_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const std::string a = p + "self_attn.";
        Layer& L = layers_[static_cast<std::size_t>(l)];
        L.in_norm = persist_bf16({{p + "input_layernorm.weight", {k_hidden}}});
        L.post_norm = persist_bf16({{p + "post_attention_layernorm.weight", {k_hidden}}});
        L.ctx_norm = persist_bf16({{p + "dflare_norm.weight", {k_hidden}}});
        L.q_norm = persist_bf16({{a + "q_norm.weight", {kd::k_head_dim}}});
        L.k_norm = persist_bf16({{a + "k_norm.weight", {kd::k_head_dim}}});
        L.k_norm_ctx = persist_bf16({{a + "k_norm_ctx.weight", {kd::k_head_dim}}});
        L.qkv = quantize_fp8_cat({
            {a + "q_proj.weight", kd::k_q_dim},
            {a + "k_proj.weight", kd::k_kv_dim},
            {a + "v_proj.weight", kd::k_kv_dim},
        });
        L.gate_up = quantize_fp8_cat({
            {p + "mlp.gate_proj.weight", inter_},
            {p + "mlp.up_proj.weight", inter_},
        });
        L.wo = quantize_fp8_cat({{a + "o_proj.weight", k_hidden}}, kd::k_q_dim);
        L.w_down = quantize_fp8_cat({{p + "mlp.down_proj.weight", k_hidden}}, inter_);
    }

    final_norm_ = persist_bf16({{"norm.weight", {k_hidden}}});
    mask_embed_ = persist_bf16({{"mask_embed", {k_hidden}}});

    const std::string mh = "markov_head.";
    {
        const checkpoint::TensorInfo& w1 = bundle.require(mh + "markov_w1.weight");
        SEPPIA_CHECK(w1.shape.size() == 2 && tensor_cols(bundle, w1) == kd::k_rank &&
                         tensor_rows(bundle, w1) >= vocab_,
                     "draft::dspark: invalid markov_w1.weight shape");
        const std::size_t w1_bytes = std::size_t(vocab_) * kd::k_rank * sizeof(uint16_t);
        std::optional<cuda::MappedHost> mapped = cuda::try_map(w1_bytes);
        if (!mapped.has_value()) {
            throw std::runtime_error("draft::dspark: unable to map markov_w1 within host RAM budget");
        }
        w1_host_ = std::move(*mapped);
        if (w1.storage == weights::Storage::bf16) {
            std::memcpy(w1_host_.data(), w1.data, w1_bytes);
        } else {
            const std::vector<float> vals = bundle.read_f32(w1.name);
            auto* dst = static_cast<uint16_t*>(w1_host_.data());
            const std::size_t n_elems = std::size_t(vocab_) * kd::k_rank;
            for (std::size_t i = 0; i < n_elems; ++i) dst[i] = f32_to_bf16(vals[i]);
        }
    }

    rnn_w_ = persist_bf16({{mh + "rnn_proj.weight", {kd::k_rnn_out, kd::k_rnn_in}}});
    rnn_b_ = persist_bf16({{mh + "rnn_proj.bias", {kd::k_rnn_out}}});
    f_norm_ = persist_bf16({{mh + "dflare_norm.weight", {k_hidden}}});

    fold_b_ = static_cast<uint16_t*>(heap_.alloc(std::size_t(vocab_) * sizeof(uint16_t)));
    const uint16_t* hw = persist_bf16({{mh + "hidden_out.weight", {k_hidden, kd::k_rank}}});
    const uint16_t* hb = persist_bf16({{mh + "hidden_out.bias", {k_hidden}}});

    if (shared_.unembed.format == weights::DenseFormat::bf16) {
        fold_w_ = heap_.alloc(std::size_t(vocab_) * kd::k_rank * sizeof(uint16_t));
        kd::fold_head(shared_.unembed.data, nullptr, vocab_, hw, hb,
                      static_cast<uint16_t*>(fold_w_), fold_b_, stream);
    } else if (shared_.unembed.format == weights::DenseFormat::fp8) {
        fold_w_ = heap_.alloc(std::size_t(vocab_) * kd::k_rank * sizeof(uint16_t));
        kd::fold_head(shared_.unembed.data, static_cast<const float*>(shared_.unembed.scales),
                      vocab_, hw, hb, static_cast<uint16_t*>(fold_w_), fold_b_, stream);
    } else {
        fold_w_ = heap_.alloc(std::size_t(vocab_) * kd::k_rank);
        fold_s_ = static_cast<float*>(heap_.alloc(std::size_t(vocab_) * sizeof(float)));
        cuda::DeviceBuffer slice_map_dev(std::size_t(k_fold_slice_rows) * sizeof(int32_t));
        std::vector<int32_t> slice_ids(static_cast<std::size_t>(k_fold_slice_rows));
        auto* u_bf16 = static_cast<uint16_t*>(cat.data());
        auto* f16 = u_bf16 + std::size_t(k_fold_slice_rows) * k_hidden;
        for (int r = 0; r < vocab_; r += k_fold_slice_rows) {
            const int n = std::min(k_fold_slice_rows, vocab_ - r);
            for (int i = 0; i < n; ++i) slice_ids[static_cast<std::size_t>(i)] = r + i;
            copy_small_host_pinned(slice_map_dev.data(), slice_ids.data(),
                                   std::size_t(n) * sizeof(int32_t), stream);
            weights::Dense slice = shared_.unembed;
            slice.rows = n;
            slice.row_map = static_cast<const int32_t*>(slice_map_dev.data());
            kdense::dequant_rows(slice, u_bf16, stream);
            kd::fold_head(u_bf16, nullptr, n, hw, hb, f16, fold_b_ + r, stream);
            kdense::quantize_int8_rows(
                f16, n, kd::k_rank,
                static_cast<uint8_t*>(fold_w_) + std::size_t(r) * kd::k_rank, fold_s_ + r, stream);
        }
    }

    cuda::sync_setup(stream);

    fp = math::hash_combine(fp, static_cast<uint64_t>(ctx_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(inter_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(vocab_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(k_global_fp8 ? 1 : 0));
    fp = math::hash_combine(fp, static_cast<uint64_t>(checkpoint_total_bytes()));
    fingerprint_hash_ = fp;
}

void Dspark::init_scratch_and_shortlist(Stream stream) {
    auto alloc_bf16 = [&](std::size_t n) {
        return static_cast<uint16_t*>(heap_.alloc(n * sizeof(uint16_t)));
    };
    auto alloc_f32 = [&](std::size_t n) {
        return static_cast<float*>(heap_.alloc(n * sizeof(float)));
    };
    auto alloc_i32 = [&](std::size_t n) {
        return static_cast<int32_t*>(heap_.alloc(n * sizeof(int32_t)));
    };

    note_done_ = cuda::Event::create(cudaEventDisableTiming);
    note_stage_pinned_ = cuda::try_pin(k_note_stage_bytes);
    if (!note_stage_pinned_.has_value()) {
        note_stage_fallback_.resize(k_note_stage_bytes);
        perf::state().note("dspark_pageable_stage",
                           "host RAM tight; DSpark note_prompt staging fell back to pageable RAM");
    }
    add_scratch_.reserve(static_cast<std::size_t>(k_context_rows));
    short_extra_.reserve(static_cast<std::size_t>(k_context_rows));
    checkpoint_extra_.reserve(static_cast<std::size_t>(k_context_rows));

    params_ = static_cast<kd::Params*>(heap_.alloc(sizeof(kd::Params)));
    CUDA_CHECK(cudaMemsetAsync(params_, 0, sizeof(kd::Params), stream));

    res_ = alloc_bf16(std::size_t(k_block) * k_hidden);
    xn_ = alloc_bf16(std::size_t(k_block) * k_hidden);
    q_ = alloc_bf16(std::size_t(k_block) * kd::k_q_dim);
    attn_o_ = alloc_bf16(std::size_t(k_block) * kd::k_q_dim);
    delta_ = alloc_f32(std::size_t(k_block) * k_hidden);
    act_ = alloc_bf16(std::size_t(k_block) * inter_);
    f_rnn_ = alloc_bf16(k_hidden);
    state_ = alloc_bf16(std::size_t(k_gamma + 1) * kd::k_rank);
    latent_ = alloc_bf16(kd::k_rank);
    qkv_out_ = alloc_f32(std::size_t(k_block) * kd::k_qkv_rows);
    gu_out_ = alloc_f32(std::size_t(k_block) * 2 * inter_);

    attn_ws_ = alloc_f32(
        std::max(kd::attention_workspace_floats(k_local_slots), kd::attention_workspace_floats(ctx_)));
    const std::size_t topk_bytes = kd::topk_workspace_bytes(k_gamma);
    topk_ws_ = heap_.alloc(topk_bytes);
    CUDA_CHECK(cudaMemsetAsync(topk_ws_, 0, topk_bytes, stream));

    cand_val_ = alloc_f32(std::size_t(k_gamma) * kd::k_candidates);
    cand_logits_ = alloc_f32(std::size_t(k_gamma) * kd::k_candidates);
    part_ = alloc_f32(std::size_t(k_gamma) * kd::k_rnn_out);
    cand_idx_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    cand_row_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    prev_cand_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    picks_ = static_cast<uint64_t*>(heap_.alloc(std::size_t(k_gamma) * sizeof(uint64_t)));

    draft_logits_ = alloc_f32(std::size_t(k_gamma) * k_logits_stride_elems);
    conf_ = alloc_f32(k_gamma);
    qstats_ = alloc_f32(2 * k_gamma);
    tokens_ = alloc_i32(k_gamma);

    warm_taps_ = alloc_bf16(std::size_t(k_block) * 4 * k_hidden);
    commit_xin_ = alloc_bf16(std::size_t(kd::k_layers) * k_block * k_hidden);
    commit_kv_ = alloc_f32(std::size_t(k_block) * kd::k_layers * 2 * kd::k_kv_dim);
    ctx_c_ = alloc_bf16(std::size_t(k_commit_piece) * k_hidden);
    ctx_kv_ = alloc_bf16(std::size_t(k_commit_piece) * 2 * kd::k_kv_dim);
    blas_ws_ = heap_.alloc(k_blas_ws_bytes);
    if (compact_vram_) {
        wkv_tmp_ = alloc_bf16(std::size_t(2) * kd::k_kv_dim * k_hidden);
    }

    CUDA_CHECK(cudaMemsetAsync(warm_taps_, 0, std::size_t(k_block) * 4 * k_hidden * sizeof(uint16_t), stream));
    CUDA_CHECK(cudaMemsetAsync(state_, 0, std::size_t(k_gamma + 1) * kd::k_rank * sizeof(uint16_t), stream));
    CUDA_CHECK(cudaMemsetAsync(prev_cand_, 0, std::size_t(k_gamma) * kd::k_candidates * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(f_rnn_, 0, std::size_t(k_hidden) * sizeof(uint16_t), stream));
    kd::fill_f32(draft_logits_, std::size_t(k_gamma) * k_logits_stride_elems,
                 -std::numeric_limits<float>::infinity(), stream);

    const auto make_segments = [&](std::initializer_list<int> rows_list) {
        std::vector<int> host;
        int begin = 0;
        int input = 0;
        for (int r : rows_list) {
            host.push_back(begin);
            host.push_back(begin + r);
            host.push_back(input++);
            begin += r;
        }
        int* d = alloc_i32(host.size());
        copy_small_host_pinned(d, host.data(), host.size() * sizeof(int), stream);
        return d;
    };

    seg_qkv_ = make_segments({kd::k_qkv_rows});
    seg_gate_up_ = make_segments({2 * inter_});
    seg_kv_ = make_segments({2 * kd::k_kv_dim, 2 * kd::k_kv_dim, 2 * kd::k_kv_dim});

    short_in_.assign(static_cast<std::size_t>(vocab_), 0);
    int taken = 0;
    const int target_shortlist = std::min(k_shortlist_rows, vocab_);
    for (uint32_t tok : kd::shortlist_ranks()) {
        if (taken >= target_shortlist) break;
        if (tok < static_cast<uint32_t>(vocab_) && !short_in_[tok]) {
            short_in_[tok] = 1;
            ++taken;
        }
    }
    for (int tok = 0; tok < vocab_ && taken < target_shortlist; ++tok) {
        if (!short_in_[static_cast<std::size_t>(tok)]) {
            short_in_[static_cast<std::size_t>(tok)] = 1;
            ++taken;
        }
    }
    for (int tok = k_special_token_begin; tok < vocab_; ++tok) {
        short_in_[static_cast<std::size_t>(tok)] = 1;
    }

    std::vector<int32_t> initial_ids;
    initial_ids.reserve(static_cast<std::size_t>(target_shortlist + 1024));
    for (int tok = 0; tok < vocab_; ++tok) {
        if (short_in_[static_cast<std::size_t>(tok)]) initial_ids.push_back(tok);
    }
    short_k_ = static_cast<int>(initial_ids.size());
    const int short_rows = short_k_ + k_context_rows;
    fingerprint_hash_ = math::hash_combine(fingerprint_hash_, static_cast<uint64_t>(short_k_));
    fingerprint_hash_ = math::hash_combine(
        fingerprint_hash_,
        math::fnv1a64(initial_ids.data(), initial_ids.size() * sizeof(int32_t)));

    base_ = alloc_f32(std::size_t(k_gamma) * short_rows);
    short_map_ = alloc_i32(static_cast<std::size_t>(short_rows));
    w1_rows_ = alloc_bf16(std::size_t(short_rows) * kd::k_rank);
    CUDA_CHECK(cudaMemsetAsync(short_map_, 0, std::size_t(short_rows) * sizeof(int32_t), stream));
    seg_short_ = make_segments({short_k_});
    upload_w1_and_map(initial_ids, 0, short_k_, stream);

    short_head_ = shared_.unembed;
    short_head_.rows = short_rows;
    short_head_.row_map = short_map_;
    kd::fill_f32(base_, std::size_t(k_gamma) * short_rows, -std::numeric_limits<float>::infinity(),
                 stream);

    for (int l = 0; l < kd::k_layers; ++l) {
        Layer& L = layers_[static_cast<std::size_t>(l)];
        const bool local = is_local_layer(l);
        const std::size_t kv_bytes =
            local ? std::size_t(k_local_slots) * kd::k_kv_dim * sizeof(uint16_t)
                  : std::size_t(ctx_) * k_global_slot_bytes;
        L.k_ctx = heap_.alloc(kv_bytes);
        L.v_ctx = heap_.alloc(kv_bytes);
        CUDA_CHECK(cudaMemsetAsync(L.k_ctx, 0, kv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(L.v_ctx, 0, kv_bytes, stream));
        L.ctx_pos = local ? alloc_i32(kd::k_window) : nullptr;
        ctx_layers_.ctx_norm_bf16[l] = L.ctx_norm;
        ctx_layers_.k_norm_ctx_bf16[l] = L.k_norm_ctx;
        ctx_layers_.k_cache[l] = L.k_ctx;
        ctx_layers_.v_cache[l] = L.v_ctx;
        ctx_layers_.is_fp8[l] = !local && k_global_fp8;
        ctx_layers_.ctx_pos[l] = L.ctx_pos;
        ctx_layers_.ring_slots[l] = local ? kd::k_window : ctx_;
    }

    const std::size_t ckpt_bytes = checkpoint_total_bytes();
    checkpoint_buf_ = static_cast<std::byte*>(heap_.alloc(ckpt_bytes));
    CUDA_CHECK(cudaMemsetAsync(checkpoint_buf_, 0, ckpt_bytes, stream));
}

void Dspark::capture_graphs(Stream stream) {
    std::vector<int> buckets;
    for (int b = 1024; b < ctx_; b *= 2) buckets.push_back(b);
    buckets.push_back(ctx_);

    kd::set_inputs(params_, 0, 0, 0.0f, stream);
    kd::set_commit(params_, warm_taps_, k_block, 0, stream);
    for (int b : buckets) run_draft(b, stream);
    run_small_commit(stream);
    cuda::sync_setup(stream);

    for (int b : buckets) {
        cuda::Graph g;
        g.capture(stream, [&] { run_draft(b, stream); });
        g.instantiate(stream);
        draft_graphs_.emplace(b, std::move(g));
    }
    commit_graph_.capture(stream, [&] { run_small_commit(stream); });
    commit_graph_.instantiate(stream);

    reset(stream);
    cuda::sync_setup(stream);
}

Proposal Dspark::proposal_buffers() const noexcept { return make_proposal(); }

Proposal Dspark::make_proposal() const noexcept {
    return Proposal{
        .mode = Mode::distribution,
        .tokens_dev = tokens_,
        .logits_dev = draft_logits_,
        .confidences_dev = conf_,
        .count_dev = nullptr,
        .logits_stride_elems = k_logits_stride_elems,
        .max_tokens = max_tokens_,
        .host_count = -1,
    };
}

void Dspark::reset(Stream stream) {
    last_stream_ = stream;
    for (const Layer& L : layers_) {
        if (L.ctx_pos != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(L.ctx_pos, 0xff,
                                       std::size_t(kd::k_window) * sizeof(int32_t), stream));
        }
    }
    length_ = 0;
    has_seed_ = false;
    set_context_rows(0, stream);
}

void Dspark::ensure_seed(uint64_t seed, Stream stream) {
    if (!has_seed_ || active_seed_ != seed) {
        kd::set_seed(params_, seed, stream);
        active_seed_ = seed;
        has_seed_ = true;
    }
}

void Dspark::upload_w1_and_map(std::span<const int32_t> ids, int row, int new_total_rows,
                               Stream stream) {
    if (ids.empty()) return;
    std::byte* stage_base = note_stage_pinned_.has_value()
                                ? note_stage_pinned_->data()
                                : note_stage_fallback_.data();
    auto* stage_ids = reinterpret_cast<int32_t*>(stage_base + k_note_ids_off);
    auto* stage_seg = reinterpret_cast<int32_t*>(stage_base + k_note_seg_off);
    auto* stage_w1 = reinterpret_cast<uint16_t*>(stage_base + k_note_w1_off);
    const auto* w1_all = static_cast<const uint16_t*>(w1_host_.data());

    std::size_t off = 0;
    while (off < ids.size()) {
        if (note_inflight_) {
            note_done_.sync();
            note_inflight_ = false;
        }
        const std::size_t take = std::min<std::size_t>(k_note_stage_tokens, ids.size() - off);
        for (std::size_t i = 0; i < take; ++i) {
            const int32_t tok = ids[off + i];
            stage_ids[i] = tok;
            std::memcpy(stage_w1 + i * kd::k_rank, w1_all + std::size_t(tok) * kd::k_rank,
                        kd::k_rank * sizeof(uint16_t));
        }
        const std::size_t dst_row = std::size_t(row) + off;
        CUDA_CHECK(cudaMemcpyAsync(short_map_ + dst_row, stage_ids, take * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(w1_rows_ + dst_row * kd::k_rank, stage_w1,
                                   take * kd::k_rank * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                   stream));
        if (off + take == ids.size()) {
            stage_seg[0] = 0;
            stage_seg[1] = new_total_rows;
            stage_seg[2] = 0;
            CUDA_CHECK(cudaMemcpyAsync(seg_short_, stage_seg, 3 * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        note_done_.record(stream);
        note_inflight_ = true;
        off += take;
    }
}

void Dspark::set_context_rows(int rows, Stream stream) {
    if (rows >= short_extra_count_) return;
    for (std::size_t i = static_cast<std::size_t>(rows); i < short_extra_.size(); ++i) {
        short_in_[static_cast<std::size_t>(short_extra_[i])] = 0;
    }
    short_extra_.resize(static_cast<std::size_t>(rows));
    short_extra_count_ = rows;

    if (note_inflight_) {
        note_done_.sync();
        note_inflight_ = false;
    }
    std::byte* stage_base = note_stage_pinned_.has_value()
                                ? note_stage_pinned_->data()
                                : note_stage_fallback_.data();
    auto* stage_seg = reinterpret_cast<int32_t*>(stage_base + k_note_seg_off);
    stage_seg[0] = 0;
    stage_seg[1] = short_k_ + rows;
    stage_seg[2] = 0;
    CUDA_CHECK(cudaMemcpyAsync(seg_short_, stage_seg, 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                               stream));
    note_done_.record(stream);
    note_inflight_ = true;

    for (int i = 0; i < k_gamma; ++i) {
        kd::fill_f32(base_ + std::size_t(i) * short_head_.rows + short_k_ + rows,
                     static_cast<std::size_t>(k_context_rows - rows),
                     -std::numeric_limits<float>::infinity(), stream);
    }
}

void Dspark::note_tokens(std::span<const int32_t> tokens, Stream stream) {
    add_scratch_.clear();
    for (int32_t raw : tokens) {
        const int32_t tok = sanitize_token_id(raw);
        if (tok >= 0 && tok < vocab_ && !short_in_[static_cast<std::size_t>(tok)] &&
            short_extra_count_ + static_cast<int>(add_scratch_.size()) < k_context_rows) {
            short_in_[static_cast<std::size_t>(tok)] = 1;
            add_scratch_.push_back(tok);
        }
    }
    if (add_scratch_.empty()) return;
    const int row = short_k_ + short_extra_count_;
    short_extra_.insert(short_extra_.end(), add_scratch_.begin(), add_scratch_.end());
    short_extra_count_ += static_cast<int>(add_scratch_.size());
    upload_w1_and_map(add_scratch_, row, short_k_ + short_extra_count_, stream);
}

void Dspark::mark_global_written(int begin_pos, int end_pos) noexcept {
    if (!has_checkpoint_ || checkpoint_clobbered_ || end_pos <= begin_pos) return;
    const int live = std::min(checkpoint_length_, ctx_);
    checkpoint_clobbered_ = end_pos - begin_pos >= ctx_ || (begin_pos % ctx_) < live ||
                            (begin_pos / ctx_) != ((end_pos - 1) / ctx_);
}

int Dspark::bucket_for(int pos) const noexcept {
    for (const auto& [b, g] : draft_graphs_) {
        (void)g;
        if (b >= pos + k_block) return b;
    }
    return ctx_;
}

std::size_t Dspark::checkpoint_total_bytes() const noexcept {
    return k_checkpoint_head_bytes + 2 * std::size_t(ctx_) * k_global_slot_bytes;
}

void Dspark::run_commit_piece(const uint16_t* taps_bf16_dev, int rows, int row0,
                              bool is_last_piece, Stream stream) {
    for (int l = 0; l < kd::k_layers; ++l) {
        const Layer& L = layers_[static_cast<std::size_t>(l)];
        kd::mix_rmsnorm(taps_bf16_dev, rows, alpha_ + 4 * l, L.ctx_norm, ctx_c_, stream,
                        enable_pdl_);
        const uint16_t* wkv = L.wkv_ctx;
        if (wkv == nullptr) {
            const std::size_t r0 = std::size_t(l) * 2 * kd::k_kv_dim;
            weights::Dense slice = wkv_all_;
            slice.data = static_cast<const uint8_t*>(wkv_all_.data) + r0 * k_hidden;
            slice.scales = static_cast<const float*>(wkv_all_.scales) + r0;
            slice.rows = 2 * kd::k_kv_dim;
            kdense::dequant_rows(slice, wkv_tmp_, stream);
            wkv = wkv_tmp_;
        }
        kd::bf16_gemm(ctx_c_, rows, wkv, 2 * kd::k_kv_dim, k_hidden, ctx_kv_, blas_ws_,
                      k_blas_ws_bytes, stream);
        const int ring_slots = is_local_layer(l) ? kd::k_window : ctx_;
        kd::ctx_kv_store(ctx_kv_, rows, params_, row0, rows - std::min(rows, ring_slots),
                         L.k_norm_ctx, L.k_ctx, L.v_ctx, !is_local_layer(l) && k_global_fp8,
                         ring_slots, L.ctx_pos, stream, enable_pdl_);
    }
    if (is_last_piece) {
        kd::mix_rmsnorm(taps_bf16_dev + std::size_t(rows - 1) * 4 * k_hidden, 1, alpha_ + 12,
                        f_norm_, f_rnn_, stream, enable_pdl_);
    }
}

void Dspark::run_small_commit(Stream stream) {
    kd::commit_mix(params_, alpha_, ctx_layers_, f_norm_, commit_xin_, f_rnn_, stream, enable_pdl_);
    kdense::proj(commit_xin_, k_block, wkv_all_, seg_kv_, 3, commit_kv_, facts_, paths_, stream);
    kd::commit_store(commit_kv_, params_, ctx_layers_, stream, enable_pdl_);
}

void Dspark::commit_taps(const uint16_t* taps_bf16_dev, int rows, int start_pos, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(taps_bf16_dev != nullptr && start_pos >= 0,
                 "draft::dspark: invalid taps pointer or start_pos");
    if (rows <= k_block) {
        kd::set_commit(params_, taps_bf16_dev, rows, start_pos, stream);
        if (commit_graph_.is_ready()) {
            commit_graph_.launch(stream);
        } else {
            run_small_commit(stream);
        }
    } else {
        kd::set_commit_start(params_, start_pos, stream);
        for (int r0 = 0; r0 < rows; r0 += k_commit_piece) {
            const int take = std::min(k_commit_piece, rows - r0);
            run_commit_piece(taps_bf16_dev + std::size_t(r0) * 4 * k_hidden, take, r0,
                             r0 + take == rows, stream);
        }
    }
    mark_global_written(start_pos, start_pos + rows);
    length_ = start_pos + rows;
}

void Dspark::run_draft(int bucket, Stream stream) {
    kd::embed_block(static_cast<const uint16_t*>(shared_.embed.data), shared_.embed_norm_dev,
                    mask_embed_, layers_[0].in_norm, params_, res_, xn_, picks_, stream,
                    enable_pdl_);
    run_layers(bucket, stream);
}

void Dspark::run_layers(int bucket, Stream stream) {
    for (int l = 0; l < kd::k_layers; ++l) {
        const Layer& L = layers_[static_cast<std::size_t>(l)];
        const bool local = is_local_layer(l);
        kdense::proj(xn_, k_block, L.qkv, seg_qkv_, 1, qkv_out_, facts_, paths_, stream);
        kd::qkv_rope(qkv_out_, L.q_norm, L.k_norm, params_, q_, L.k_ctx, L.v_ctx,
                     !local && k_global_fp8, local, ctx_, stream, enable_pdl_);
        kd::block_attention(q_, L.k_ctx, L.v_ctx, local ? k_local_slots : bucket, L.ctx_pos,
                            !local && k_global_fp8, params_, attn_ws_, attn_o_, stream,
                            enable_pdl_);
        kdense::gemv(attn_o_, k_block, kd::k_q_dim, L.wo, delta_, facts_, paths_, stream);
        kd::add_rmsnorm(res_, delta_, L.post_norm, xn_, k_block, stream, enable_pdl_);
        kdense::proj(xn_, k_block, L.gate_up, seg_gate_up_, 1, gu_out_, facts_, paths_, stream);
        kd::silu_mul(gu_out_, k_block, inter_, act_, stream, enable_pdl_);
        kdense::gemv(act_, k_block, inter_, L.w_down, delta_, facts_, paths_, stream);
        kd::add_rmsnorm(res_, delta_, l < 2 ? layers_[static_cast<std::size_t>(l + 1)].in_norm : final_norm_,
                        xn_, k_block, stream, enable_pdl_);
    }
    const uint16_t* h = xn_ + k_hidden;
    kdense::proj(h, k_gamma, short_head_, seg_short_, 1, base_, facts_, paths_, stream);
    kd::topk_candidates(base_, k_gamma, short_head_.rows, short_map_, cand_val_, cand_idx_,
                        cand_row_, topk_ws_, stream, enable_pdl_);
    kd::markov_pre(rnn_w_, h, f_rnn_, part_, stream, enable_pdl_);
    const auto* w1_anchor = static_cast<const uint16_t*>(w1_host_.device_ptr());
    for (int i = 0; i < k_gamma; ++i) {
        kd::markov_step(i, rnn_w_, rnn_b_, w1_rows_, w1_anchor, part_, picks_, cand_row_, params_,
                        state_, latent_, stream, enable_pdl_);
        kd::markov_logits(i, fold_w_, fold_s_, fold_b_, cand_val_, cand_idx_, latent_, params_,
                          cand_logits_, picks_, stream, enable_pdl_);
    }
    kd::markov_finish(cand_idx_, cand_logits_, picks_, prev_cand_, draft_logits_,
                      k_logits_stride_elems, tokens_, conf_, qstats_, params_, stream, enable_pdl_);
}

void Dspark::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                         int start_token_pos, Stream stream) {
    last_stream_ = stream;
    if (tokens.empty()) return;
    note_tokens(tokens, stream);
    commit_taps(taps_bf16_dev, static_cast<int>(tokens.size()), start_token_pos, stream);
}

Proposal Dspark::propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                         Stream stream) {
    last_stream_ = stream;
    const int32_t safe_anchor = sanitize_token_id(anchor_token);
    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < vocab_,
                 "draft::dspark::propose: anchor out of range");
    SEPPIA_CHECK(token_pos >= 0, "draft::dspark::propose: negative token_pos");
    ensure_seed(seed, stream);
    kd::set_inputs(params_, safe_anchor, token_pos, temperature, stream);
    mark_global_written(token_pos, token_pos + k_block);
    const int bucket = bucket_for(token_pos);
    if (const auto it = draft_graphs_.find(bucket); it != draft_graphs_.end()) {
        it->second.launch(stream);
    } else {
        run_draft(bucket, stream);
    }
    return make_proposal();
}

Proposal Dspark::advance(std::span<const int32_t> verified_tokens,
                         const int32_t* verified_tokens_dev,
                         const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                         float temperature, uint64_t seed, Stream stream) {
    last_stream_ = stream;
    SEPPIA_CHECK(!verified_tokens.empty(), "draft::dspark::advance: verified_tokens is empty");
    SEPPIA_CHECK(first_verified_pos >= 1, "draft::dspark::advance: first_verified_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "draft::dspark::advance: null verified taps");

    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;

    note_tokens(verified_tokens, stream);
    ensure_seed(seed, stream);
    commit_taps(verified_taps_bf16_dev, commit_rows, commit_start, stream);

    if (verified_tokens_dev != nullptr) {
        kd::set_inputs(params_, 0, next_pos, temperature, stream);
        CUDA_CHECK(cudaMemcpyAsync(&params_->anchor, verified_tokens_dev + (commit_rows - 1),
                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    } else {
        const int32_t safe_anchor = sanitize_token_id(verified_tokens.back());
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < vocab_,
                     "draft::dspark::advance: anchor out of range");
        kd::set_inputs(params_, safe_anchor, next_pos, temperature, stream);
    }

    mark_global_written(next_pos, next_pos + k_block);
    const int bucket = bucket_for(next_pos);
    if (const auto it = draft_graphs_.find(bucket); it != draft_graphs_.end()) {
        it->second.launch(stream);
    } else {
        run_draft(bucket, stream);
    }
    return make_proposal();
}

void Dspark::finish_round(std::span<const int32_t> accepted_tokens,
                          const int32_t* accepted_tokens_dev,
                          const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                          Stream stream) {
    (void)accepted_tokens_dev;
    last_stream_ = stream;
    SEPPIA_CHECK(first_accepted_pos >= 1,
                 "draft::dspark::finish_round: first_accepted_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr,
                 "draft::dspark::finish_round: null verified taps");
    if (!accepted_tokens.empty()) note_tokens(accepted_tokens, stream);
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    const int commit_start = first_accepted_pos - 1;
    commit_taps(verified_taps_bf16_dev, commit_rows, commit_start, stream);
}

void Dspark::save_checkpoint(Stream stream) {
    last_stream_ = stream;
    std::size_t off = 0;
    auto copy_d2d = [&](const void* src, std::size_t bytes) {
        if (bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(checkpoint_buf_ + off, src, bytes, cudaMemcpyDeviceToDevice,
                                       stream));
        }
        off += bytes;
    };
    for (int l : {0, 2}) {
        copy_d2d(layers_[static_cast<std::size_t>(l)].k_ctx, k_local_ring_bytes);
        copy_d2d(layers_[static_cast<std::size_t>(l)].v_ctx, k_local_ring_bytes);
    }
    for (int l : {0, 2}) {
        copy_d2d(layers_[static_cast<std::size_t>(l)].ctx_pos,
                 std::size_t(kd::k_window) * sizeof(int32_t));
    }
    copy_d2d(f_rnn_, std::size_t(k_hidden) * sizeof(uint16_t));
    const std::size_t live = std::size_t(std::min(length_, ctx_)) * k_global_slot_bytes;
    if (live > 0) {
        CUDA_CHECK(cudaMemcpyAsync(checkpoint_buf_ + off, layers_[1].k_ctx, live,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(checkpoint_buf_ + off + std::size_t(ctx_) * k_global_slot_bytes,
                                   layers_[1].v_ctx, live, cudaMemcpyDeviceToDevice, stream));
    }
    has_checkpoint_ = true;
    checkpoint_length_ = length_;
    checkpoint_clobbered_ = false;
    checkpoint_extra_ = short_extra_;
}

void Dspark::restore_checkpoint(Stream stream) {
    last_stream_ = stream;
    SEPPIA_CHECK(has_checkpoint_, "draft::dspark::restore_checkpoint: no saved checkpoint");
    std::size_t off = 0;
    auto copy_d2d = [&](void* dst, std::size_t bytes) {
        if (bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst, checkpoint_buf_ + off, bytes, cudaMemcpyDeviceToDevice,
                                       stream));
        }
        off += bytes;
    };
    for (int l : {0, 2}) {
        copy_d2d(layers_[static_cast<std::size_t>(l)].k_ctx, k_local_ring_bytes);
        copy_d2d(layers_[static_cast<std::size_t>(l)].v_ctx, k_local_ring_bytes);
    }
    for (int l : {0, 2}) {
        copy_d2d(layers_[static_cast<std::size_t>(l)].ctx_pos,
                 std::size_t(kd::k_window) * sizeof(int32_t));
    }
    copy_d2d(f_rnn_, std::size_t(k_hidden) * sizeof(uint16_t));
    if (checkpoint_clobbered_) {
        const std::size_t live =
            std::size_t(std::min(checkpoint_length_, ctx_)) * k_global_slot_bytes;
        if (live > 0) {
            CUDA_CHECK(cudaMemcpyAsync(layers_[1].k_ctx, checkpoint_buf_ + off, live,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(
                layers_[1].v_ctx, checkpoint_buf_ + off + std::size_t(ctx_) * k_global_slot_bytes,
                live, cudaMemcpyDeviceToDevice, stream));
        }
    }
    length_ = checkpoint_length_;
    checkpoint_clobbered_ = false;
    has_seed_ = false;

    const bool is_prefix =
        short_extra_.size() >= checkpoint_extra_.size() &&
        std::equal(checkpoint_extra_.begin(), checkpoint_extra_.end(), short_extra_.begin());
    set_context_rows(is_prefix ? static_cast<int>(checkpoint_extra_.size()) : 0, stream);
    if (!is_prefix && !checkpoint_extra_.empty()) {
        note_tokens(checkpoint_extra_, stream);
    }
}

std::vector<ConstDeviceSpan> Dspark::checkpoint_read_spans() const {
    return {ConstDeviceSpan{checkpoint_buf_, checkpoint_total_bytes(), 0, 1}};
}

std::vector<DeviceSpan> Dspark::checkpoint_write_spans() {
    return {DeviceSpan{checkpoint_buf_, checkpoint_total_bytes(), 0, 1}};
}

std::span<const int32_t> Dspark::context_tokens() const noexcept { return checkpoint_extra_; }

void Dspark::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    last_stream_ = stream;
    has_checkpoint_ = true;
    checkpoint_length_ = ctx_;
    checkpoint_clobbered_ = true;
    checkpoint_extra_.assign(ctx_tokens.begin(), ctx_tokens.end());
}

}  // namespace seppia::draft
