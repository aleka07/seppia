#include "model/cuda/vision.h"

#include "core/cuda/check.h"
#include "core/cuda/uploader.h"
#include "core/host/bump.h"
#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/math.h"
#include "kernels/blas/blas.h"
#include "seppia/arch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::model {
namespace {

namespace vk = kernels::vision;

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t w = 0;
    std::memcpy(&w, &f, 4);
    if ((w & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((w >> 16) | 0x40u);
    return static_cast<uint16_t>((w + 0x7FFFu + ((w >> 16) & 1u)) >> 16);
}

const checkpoint::TensorInfo* find_first(const checkpoint::Bundle& b,
                                         std::initializer_list<std::string_view> names) noexcept {
    for (std::string_view n : names) {
        if (const auto* t = b.find(n)) return t;
    }
    return nullptr;
}

const checkpoint::TensorInfo& require_first(const checkpoint::Bundle& b,
                                            std::initializer_list<std::string_view> names) {
    if (const auto* t = find_first(b, names)) return *t;
    std::string joined;
    for (std::string_view n : names) {
        if (!joined.empty()) joined += " | ";
        joined += n;
    }
    throw std::runtime_error("vision weights: missing tensor (" + joined + ")");
}

class VisionLoader {
  public:
    VisionLoader(const checkpoint::Bundle& bundle, cuda::Heap& heap, Stream stream)
        : bundle_(bundle), heap_(heap), stream_(stream) {}

    void* alloc(std::size_t bytes) { return heap_.alloc(bytes, 256); }

    std::vector<float> read_f32(std::initializer_list<std::string_view> names,
                                std::size_t expected_numel) const {
        const auto& t = require_first(bundle_, names);
        std::vector<float> v = bundle_.read_f32(t.name);
        if (v.size() != expected_numel) {
            throw std::runtime_error("vision weights: " + t.name + " numel mismatch");
        }
        return v;
    }

    const float* upload_f32(const std::vector<float>& vals) {
        void* d = alloc(vals.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(d, vals.data(), vals.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_));
        cuda::sync_setup(stream_);
        return static_cast<const float*>(d);
    }

    const float* f32(std::initializer_list<std::string_view> names, std::size_t expected_numel) {
        return upload_f32(read_f32(names, expected_numel));
    }

    void queue_bf16(std::initializer_list<std::string_view> names, std::size_t rows,
                    std::size_t cols, void* dst) {
        const auto& t = require_first(bundle_, names);
        const std::size_t need_elems = rows * cols;
        if (t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == need_elems * sizeof(uint16_t),
                         "vision weights: BF16 matrix size mismatch");
            cuda::UploadSlice slice{};
            slice.path = t.file_path;
            slice.file_offset_bytes = t.file_offset;
            slice.size_bytes = t.bytes;
            slice.dst_dev = dst;
            slice.mapped_src = t.data;
            pending_.push_back(std::move(slice));
            return;
        }
        const std::vector<float> fvals = bundle_.read_f32(t.name);
        SEPPIA_CHECK(fvals.size() == need_elems, "vision weights: matrix numel mismatch");
        std::vector<uint16_t> bf(need_elems);
        for (std::size_t i = 0; i < need_elems; ++i) bf[i] = f32_to_bf16(fvals[i]);
        CUDA_CHECK(cudaMemcpyAsync(dst, bf.data(), need_elems * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream_));
        cuda::sync_setup(stream_);
    }

    const uint16_t* matrix(std::initializer_list<std::string_view> names, std::size_t rows,
                           std::size_t cols) {
        void* d = alloc(rows * cols * sizeof(uint16_t));
        queue_bf16(names, rows, cols, d);
        return static_cast<const uint16_t*>(d);
    }

    void flush() {
        if (!pending_.empty()) {
            cuda::Uploader uploader(std::size_t{16} << 20, 4);
            uploader.upload(pending_, stream_);
            pending_.clear();
        }
        cuda::sync_setup(stream_);
    }

  private:
    const checkpoint::Bundle& bundle_;
    cuda::Heap& heap_;
    Stream stream_ = nullptr;
    std::vector<cuda::UploadSlice> pending_;
};

struct VisionLayout {
    int rows = 0;
    int cols = 0;
    int n_tiles = 0;
    int seq_valid = 0;
    int seq_padded = 0;
    int tiles_padded = 0;
    int query_chunk = 0;

    std::size_t pixels_off = 0;
    std::size_t h_off = 0;
    std::size_t xb_off = 0;
    std::size_t big32_off = 0;
    std::size_t big16_off = 0;
    std::size_t attn_off = 0;
    std::size_t y_off = 0;
    std::size_t scores_off = 0;
    std::size_t probs_off = 0;
    std::size_t blas_off = 0;
    std::size_t total_bytes = 0;
};

VisionLayout plan_layout(int height_px, int width_px, std::size_t score_bytes) noexcept {
    VisionLayout l{};
    l.rows = math::ceil_div(height_px, vk::k_tile);
    l.cols = math::ceil_div(width_px, vk::k_tile);
    l.n_tiles = l.rows * l.cols;
    l.seq_valid = 4 * l.n_tiles + 1;
    l.seq_padded = math::align_up(l.seq_valid, 64);
    l.tiles_padded = VisionEncoder::padded_tokens(l.n_tiles);
    const std::size_t sp = static_cast<std::size_t>(l.seq_padded);
    const std::size_t qc_raw = (score_bytes / (sp * 6)) / 64 * 64;
    l.query_chunk = static_cast<int>(std::clamp<std::size_t>(qc_raw, 64, sp));

    Bump b = Bump::measure();
    l.pixels_off = b.offset;
    b.alloc<uint8_t>(static_cast<std::size_t>(height_px) * width_px * 3);
    l.h_off = math::align_up(b.offset, 256);
    b.alloc<float>(sp * vk::k_hidden);
    l.xb_off = math::align_up(b.offset, 256);
    b.alloc<uint16_t>(sp * vk::k_hidden);
    l.big32_off = math::align_up(b.offset, 256);
    b.alloc<float>(sp * vk::k_mlp_dim);
    l.big16_off = math::align_up(b.offset, 256);
    b.alloc<uint16_t>(sp * vk::k_mlp_dim);
    l.attn_off = math::align_up(b.offset, 256);
    b.alloc<uint16_t>(sp * vk::k_hidden);
    l.y_off = math::align_up(b.offset, 256);
    b.alloc<float>(sp * vk::k_hidden);
    l.scores_off = math::align_up(b.offset, 256);
    b.alloc<float>(static_cast<std::size_t>(l.query_chunk) * sp);
    l.probs_off = math::align_up(b.offset, 256);
    b.alloc<uint16_t>(static_cast<std::size_t>(l.query_chunk) * sp);
    l.blas_off = math::align_up(b.offset, 256);
    b.alloc<std::byte>(kernels::blas::k_default_workspace_bytes);
    l.total_bytes = b.used_bytes(256);
    return l;
}

}  // namespace

bool has_vision_weights(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    const checkpoint::Bundle b(path);
    return find_first(b, {"model.visual.proj_out.weight", "mm.proj_out.weight", "mm.2.weight"}) !=
           nullptr;
}

VisionWeights load_vision_weights(const std::filesystem::path& path, Stream stream) {
    const checkpoint::Bundle bundle(path);
    if (find_first(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight",
                            "mm.2.weight"}) == nullptr) {
        throw std::runtime_error("vision weights: no vision tower in " + path.string());
    }

    constexpr std::size_t k_h = vk::k_hidden;
    VisionWeights w;
    VisionLoader ld(bundle, w.heap, stream);

    w.patch_w = ld.matrix(
        {"model.visual.backbone.embeddings.patch_embedding.weight", "v.patch_embd.weight"},
        k_h, vk::k_patch_dim);
    w.pos = ld.f32({"model.visual.backbone.embeddings.position_embedding",
                    "v.position_embd.weight", "v.position_embd"},
                   static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h);

    std::vector<float> cls =
        ld.read_f32({"model.visual.backbone.embeddings.class_embedding", "v.class_embd"}, k_h);
    const std::vector<float> cls_pos = ld.read_f32(
        {"model.visual.backbone.embeddings.cls_position_embedding", "v.cls_position_embd"}, k_h);
    for (std::size_t c = 0; c < k_h; ++c) cls[c] += cls_pos[c];
    w.cls = ld.upload_f32(cls);

    w.ln_pre_w =
        ld.f32({"model.visual.backbone.ln_pre.weight", "v.pre_ln.weight"}, k_h);
    w.ln_pre_b = ld.f32({"model.visual.backbone.ln_pre.bias", "v.pre_ln.bias"}, k_h);

    for (int i = 0; i < vk::k_layers; ++i) {
        const std::string sp = "model.visual.backbone.layers." + std::to_string(i) + ".";
        const std::string gp = "v.blk." + std::to_string(i) + ".";
        VisionLayer& l = w.layers[static_cast<std::size_t>(i)];
        l.ln1_w = ld.f32({sp + "ln_1.weight", gp + "ln1.weight"}, k_h);
        l.ln1_b = ld.f32({sp + "ln_1.bias", gp + "ln1.bias"}, k_h);
        l.ln2_w = ld.f32({sp + "ln_2.weight", gp + "ln2.weight"}, k_h);
        l.ln2_b = ld.f32({sp + "ln_2.bias", gp + "ln2.bias"}, k_h);
        l.ls1 = ld.f32({sp + "ls_1.gamma", gp + "ls1.gamma", gp + "ls_1.gamma"}, k_h);
        l.ls2 = ld.f32({sp + "ls_2.gamma", gp + "ls2.gamma", gp + "ls_2.gamma"}, k_h);

        auto* wqkv = static_cast<uint16_t*>(ld.alloc(3 * k_h * k_h * sizeof(uint16_t)));
        std::vector<float> bqkv;
        bqkv.reserve(3 * k_h);
        const std::array<std::pair<const char*, const char*>, 3> qkv_names = {
            std::pair{"q_proj", "attn_q"},
            std::pair{"k_proj", "attn_k"},
            std::pair{"v_proj", "attn_v"},
        };
        for (int part = 0; part < 3; ++part) {
            const auto [sn, gn] = qkv_names[static_cast<std::size_t>(part)];
            ld.queue_bf16({sp + "self_attn." + sn + ".weight", gp + gn + ".weight"}, k_h, k_h,
                          wqkv + static_cast<std::size_t>(part) * k_h * k_h);
            const std::vector<float> b =
                ld.read_f32({sp + "self_attn." + sn + ".bias", gp + gn + ".bias"}, k_h);
            bqkv.insert(bqkv.end(), b.begin(), b.end());
        }
        l.wqkv = wqkv;
        l.bqkv = ld.upload_f32(bqkv);

        l.wo = ld.matrix({sp + "self_attn.out_proj.weight", gp + "attn_out.weight"}, k_h, k_h);
        l.bo = ld.f32({sp + "self_attn.out_proj.bias", gp + "attn_out.bias"}, k_h);
        l.fc = ld.matrix({sp + "mlp.c_fc.weight", gp + "ffn_up.weight"}, vk::k_mlp_dim, k_h);
        l.bfc = ld.f32({sp + "mlp.c_fc.bias", gp + "ffn_up.bias"}, vk::k_mlp_dim);
        l.proj = ld.matrix({sp + "mlp.c_proj.weight", gp + "ffn_down.weight"}, k_h, vk::k_mlp_dim);
        l.bproj = ld.f32({sp + "mlp.c_proj.bias", gp + "ffn_down.bias"}, k_h);
    }

    w.proj_in = ld.matrix({"model.visual.proj_in.weight", "mm.proj_in.weight", "mm.0.weight"},
                          vk::k_merged, vk::k_merged);
    w.proj_out = ld.matrix({"model.visual.proj_out.weight", "mm.proj_out.weight", "mm.2.weight"},
                           arch::k_hidden, vk::k_merged);

    std::vector<float> inv_freq(vk::k_rope_freqs);
    for (int i = 0; i < vk::k_rope_freqs; ++i) {
        inv_freq[static_cast<std::size_t>(i)] =
            1.0f / std::pow(10000.0f, static_cast<float>(2 * i) /
                                          static_cast<float>(2 * vk::k_rope_freqs));
    }
    w.inv_freq = ld.upload_f32(inv_freq);

    ld.flush();
    w.weight_bytes = w.heap.mapped_bytes();
    return w;
}

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                             const gpu::Paths& paths, Stream stream)
    : stream_(stream), facts_(facts), paths_(paths), weights_(load_vision_weights(path, stream)) {}

std::size_t VisionEncoder::workspace_bytes(int height_px, int width_px) const noexcept {
    if (height_px < 1 || width_px < 1) return 0;
    return plan_layout(height_px, width_px, score_bytes_).total_bytes;
}

cuda::DeviceBuffer VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "VisionEncoder::encode: invalid image");
    const VisionLayout l = plan_layout(height_px, width_px, score_bytes_);
    const int sp = l.seq_padded;
    const VisionWeights& w = weights_;

    cuda::DeviceBuffer out(static_cast<std::size_t>(l.tiles_padded) * arch::k_hidden *
                           sizeof(uint16_t));
    cuda::DeviceBuffer work(l.total_bytes);

    auto at = [&](std::size_t off) -> std::byte* {
        return static_cast<std::byte*>(work.data()) + off;
    };
    auto* pixels = reinterpret_cast<uint8_t*>(at(l.pixels_off));
    auto* h = reinterpret_cast<float*>(at(l.h_off));
    auto* xb = reinterpret_cast<uint16_t*>(at(l.xb_off));
    auto* big32 = reinterpret_cast<float*>(at(l.big32_off));
    auto* big16 = reinterpret_cast<uint16_t*>(at(l.big16_off));
    auto* attn = reinterpret_cast<uint16_t*>(at(l.attn_off));
    auto* y = reinterpret_cast<float*>(at(l.y_off));
    auto* scores = reinterpret_cast<float*>(at(l.scores_off));
    auto* probs = reinterpret_cast<uint16_t*>(at(l.probs_off));

    vk::BlasScratch blas{};
    blas.workspace = at(l.blas_off);
    blas.workspace_bytes = kernels::blas::k_default_workspace_bytes;
    blas.gemm_path = paths_.prefill_gemm;
    blas.sms = facts_.sms;

    CUDA_CHECK(cudaMemcpyAsync(pixels, rgb,
                               static_cast<std::size_t>(height_px) * width_px * 3,
                               cudaMemcpyHostToDevice, stream_));
    vk::patchify(pixels, height_px, width_px, l.rows, l.cols, big16, sp, stream_);
    vk::gemm_bf16(big16, vk::k_patch_dim, w.patch_w, vk::k_patch_dim, y, vk::k_hidden, true, sp,
                  vk::k_hidden, vk::k_patch_dim, blas, stream_);
    vk::embed_assemble(y, w.pos, w.cls, l.rows, l.cols, h, sp, stream_);
    if (observer) observer(-1, h, l.seq_valid);
    vk::layernorm(h, w.ln_pre_w, w.ln_pre_b, sp, h, true, stream_);

    uint16_t* q = big16;
    uint16_t* k = q + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim;
    uint16_t* vt = k + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim;

    for (int i = 0; i < vk::k_layers; ++i) {
        const VisionLayer& vl = w.layers[static_cast<std::size_t>(i)];
        vk::AttentionWeights aw{vl.ln1_w, vl.ln1_b, vl.wqkv, vl.bqkv,
                                vl.wo,    vl.bo,    vl.ls1,  w.inv_freq};
        vk::AttentionScratch as{xb, big32, q, k, vt, scores, probs, attn, y, l.query_chunk};
        vk::attention_block(h, l.rows, l.cols, sp, aw, as, blas, stream_);

        vk::MlpWeights mw{vl.ln2_w, vl.ln2_b, vl.fc, vl.bfc, vl.proj, vl.bproj, vl.ls2};
        vk::MlpScratch ms{xb, big32, big16, y};
        vk::mlp_block(h, sp, mw, ms, blas, stream_);

        if (observer) observer(i, h, l.seq_valid);
    }

    vk::merge_project(h, l.n_tiles, l.tiles_padded, w.proj_in, w.proj_out, big32, big16,
                      static_cast<uint16_t*>(out.data()), blas, stream_);
    cuda::sync_setup(stream_);
    return out;
}

}  // namespace seppia::model
