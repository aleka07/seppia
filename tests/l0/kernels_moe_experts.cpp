#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "model/host/nvfp4_reorder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <optional>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;
namespace kq = seppia::kernels;

namespace {

constexpr int k_h = arch::k_hidden;
constexpr int k_i = arch::k_inter;
constexpr int k_topk = arch::k_top_k;
constexpr int k_e_total = arch::k_experts;
constexpr int k_e_alloc = 10;

double softcap(double x, double c) noexcept { return std::tanh(x / c) * c; }

double swiglu_vals(double gr, double ur) noexcept {
    return softcap(gr, 4.0) / (1.0 + std::exp(-gr)) * softcap(ur, 25.0);
}

double swiglu_ref(double g, double u) noexcept {
    const double gr = rbf(g);
    const double ur = rbf(u);
    return softcap(gr, 4.0) / (1.0 + std::exp(-gr)) * softcap(ur, 25.0);
}

struct ExpertMatrix {
    int rows = 0;
    int cols = 0;
    weights::ExpertFormat fmt = weights::ExpertFormat::nvfp4;
    std::vector<float> decoded;  // [k_e_alloc, rows, cols]
    std::optional<DeviceArray<uint8_t>> codes;
    std::optional<DeviceArray<uint8_t>> scales;
    std::optional<DeviceArray<float>> factor;
};

ExpertMatrix make_expert_matrix(Rng& rng, int rows, int cols, weights::ExpertFormat fmt, double sd) {
    ExpertMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    const std::size_t n = static_cast<std::size_t>(k_e_alloc) * rows * cols;
    m.decoded.resize(n);

    if (fmt == weights::ExpertFormat::nvfp4) {
        std::vector<uint8_t> codes(n / 2), scales(n / 16);
        std::vector<float> factor(k_e_total, 0.0f);
        for (uint8_t& c : codes) c = static_cast<uint8_t>(rng.next());
        for (uint8_t& s : scales) s = f32_to_e4m3(static_cast<float>(rng.uniform(16.0, 448.0)));
        for (int e = 0; e < k_e_alloc; ++e) {
            factor[e] = static_cast<float>(rng.uniform(0.5, 1.5) * (sd / 0.03) * 0.002 / 448.0 * 64.0);
        }
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                model::dequant_nvfp4_native_row_f32(
                    &codes[row_idx * (cols / 2)], &scales[row_idx * (cols / 16)], cols,
                    &m.decoded[row_idx * cols], factor[e]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
        m.factor.emplace(factor);
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        std::vector<uint8_t> codes(n), scales(n / 32);
        for (uint8_t& c : codes) {
            c = static_cast<uint8_t>(rng.next());
            if ((c & 0x7Fu) == 0x7Fu) c ^= 1u;
        }
        for (uint8_t& s : scales) s = static_cast<uint8_t>(112 + (rng.next() % 6));
        for (std::size_t i = 0; i < n; ++i) {
            m.decoded[i] = round_bf16_f32(
                fp8_e4m3_to_f32(codes[i]) * std::ldexp(1.0f, static_cast<int>(scales[i / 32]) - 127));
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
    } else if (fmt == weights::ExpertFormat::bf16) {
        std::vector<float> vals = randn_bf16(rng, n, sd);
        m.decoded = vals;
        const auto bf = to_bf16(vals);
        std::vector<uint8_t> raw(bf.size() * 2);
        std::memcpy(raw.data(), bf.data(), raw.size());
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::q4_k) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q4_k, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ4_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 8.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q4_k, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else {  // q8_0
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q8_0, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockQ8_0 blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    for (int j = 0; j < 32; ++j) {
                        blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                    }
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q8_0, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    }
    return m;
}

weights::Expert make_expert_desc(const ExpertMatrix& w13, const ExpertMatrix& w2,
                                 weights::GateUpLayout layout) {
    weights::Expert e{};
    e.w13 = w13.codes->get();
    e.w13_scale = w13.scales ? w13.scales->get() : nullptr;
    e.w13_factor = w13.factor ? w13.factor->get() : nullptr;
    e.w2 = w2.codes->get();
    e.w2_scale = w2.scales ? w2.scales->get() : nullptr;
    e.w2_factor = w2.factor ? w2.factor->get() : nullptr;
    e.w13_format = w13.fmt;
    e.w2_format = w2.fmt;
    e.gate_up = layout;
    return e;
}

std::vector<int32_t> make_routing(Rng& rng, int m) {
    std::vector<int32_t> idx;
    for (int i = 0; i < m; ++i) {
        std::vector<int> p(k_e_alloc);
        std::iota(p.begin(), p.end(), 0);
        for (int k = k_e_alloc - 1; k > 0; --k) {
            std::swap(p[k], p[rng.next() % static_cast<uint64_t>(k + 1)]);
        }
        idx.insert(idx.end(), p.begin(), p.begin() + k_topk);
    }
    return idx;
}

bool test_dequant(const GpuContext& ctx, const ExpertMatrix& w) {
    if (w.fmt != weights::ExpertFormat::nvfp4 && w.fmt != weights::ExpertFormat::mxfp8) return true;
    const std::vector<int32_t> experts = {k_e_alloc - 1, 0, 3};
    DeviceArray<int32_t> de(experts);
    DeviceArray<uint16_t> out(experts.size() * w.rows * w.cols);
    moe::dequant_experts(w.codes->get(), w.scales->get(), w.factor ? w.factor->get() : nullptr,
                         de.get(), static_cast<int>(experts.size()), w.rows, w.cols, w.fmt,
                         out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    std::size_t bad = 0;
    for (std::size_t s = 0; s < experts.size(); ++s) {
        for (std::size_t i = 0; i < static_cast<std::size_t>(w.rows) * w.cols; ++i) {
            const float want = w.decoded[static_cast<std::size_t>(experts[s]) * w.rows * w.cols + i];
            if (got[s * w.rows * w.cols + i] != want) ++bad;
        }
    }
    std::printf("%s dequant_experts %.*s [%d, %d]: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL",
                static_cast<int>(weights::name_of(w.fmt).size()), weights::name_of(w.fmt).data(),
                w.rows, w.cols, bad);
    return bad == 0;
}

bool test_decode_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                         const ExpertMatrix& w2, weights::GateUpLayout layout, int m,
                         gpu::MoeDownPath down_path) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_h, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x)), dact(static_cast<std::size_t>(m) * k_topk * k_i);
    DeviceArray<int32_t> didx(idx);

    moe::up(dx.get(), m, didx.get(), ex, dact.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const bool split = (layout == weights::GateUpLayout::split);
    const auto got_act = bf16_download(dact);
    std::vector<double> ref_act(static_cast<std::size_t>(m) * k_topk * k_i), rnd_act(ref_act.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < k_topk; ++k) {
            const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
            for (int i = 0; i < k_i; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + gr) * k_h];
                const float* urow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + ur) * k_h];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < k_h; ++h) {
                    const double xv = x[static_cast<std::size_t>(mi) * k_h + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const std::size_t o = (static_cast<std::size_t>(mi) * k_topk + k) * k_i + i;
                const auto [g0, g1] = bf16_tie_pair(g);
                const auto [u0, u1] = bf16_tie_pair(u);
                const double base = swiglu_ref(g, u);
                double best = base;
                double best_d = std::fabs(static_cast<double>(got_act[o]) - base);
                for (double gv : {g0, g1}) {
                    for (double uv : {u0, u1}) {
                        const double cand = swiglu_vals(gv, uv);
                        const double d = std::fabs(static_cast<double>(got_act[o]) - cand);
                        if (d < best_d) {
                            best_d = d;
                            best = cand;
                        }
                    }
                }
                ref_act[o] = best;
                rnd_act[o] = rbf(base);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "moe::up %.*s/%s M=%d",
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "interleaved", m);
    bool ok = OracleCheck{what, 1.0 / 64.0, 2e-3, 0.02}(got_act, ref_act, &rnd_act);

    const std::vector<float> act2 = randn_bf16(rng, static_cast<std::size_t>(m) * k_topk * k_i, 0.5);
    std::vector<float> wts(static_cast<std::size_t>(m) * k_topk);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
    const std::vector<float> cw = randn(rng, static_cast<std::size_t>(k_h) * 4, 0.5);
    const std::vector<float> st0 = randn_bf16(rng, static_cast<std::size_t>(3) * k_h, 0.3);

    DeviceArray<uint16_t> dact2(to_bf16(act2));
    DeviceArray<float> dwts(wts), dcw(cw), dst(st0), dout(static_cast<std::size_t>(m) * k_h),
        dhist(static_cast<std::size_t>(m) * k_h);

    gpu::Paths p = ctx.paths;
    p.moe_down_nvfp4 = down_path;
    p.moe_down_mxfp8 = down_path;
    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, p, 8, 256);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};

    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, dcw.get(), dst.get(), dout.get(),
              dhist.get(), ws, ctx.facts, p, ctx.stream.get());
    ctx.sync();

    const auto got_hist = dhist.download();
    const auto got_out = dout.download();
    const auto got_st = dst.download();

    std::vector<double> ref_hist(got_hist.size()), rnd_hist(got_hist.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < k_h; ++c) {
            double sum = 0.0;
            double sum_lo = 0.0;
            double sum_hi = 0.0;
            for (int k = 0; k < k_topk; ++k) {
                const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
                const float* row = &w2.decoded[(static_cast<std::size_t>(e) * k_h + c) * k_i];
                double y = 0.0;
                for (int i = 0; i < k_i; ++i) {
                    y += static_cast<double>(row[i]) * act2[(static_cast<std::size_t>(mi) * k_topk + k) * k_i + i];
                }
                const double w = static_cast<double>(wts[static_cast<std::size_t>(mi) * k_topk + k]);
                const auto [y0, y1] = bf16_tie_pair(y);
                sum += w * rbf(y);
                sum_lo += std::min(w * y0, w * y1);
                sum_hi += std::max(w * y0, w * y1);
            }
            const std::size_t o = static_cast<std::size_t>(mi) * k_h + c;
            ref_hist[o] = std::clamp(static_cast<double>(got_hist[o]), sum_lo, sum_hi);
            rnd_hist[o] = rbf(sum);
        }
    }
    std::snprintf(what, sizeof(what), "moe::down %.*s M=%d (%s)",
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), m,
                  down_path == gpu::MoeDownPath::split_k ? "split_k" : "persistent");
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-4, 0.02}(got_hist, ref_hist, &rnd_hist);

    std::vector<double> ref_out(got_out.size()), ref_st(got_st.size());
    for (int c = 0; c < k_h; ++c) {
        std::vector<double> ext(m + 3);
        for (int j = 0; j < 3; ++j) ext[j] = st0[static_cast<std::size_t>(j) * k_h + c];
        for (int mi = 0; mi < m; ++mi) ext[3 + mi] = got_hist[static_cast<std::size_t>(mi) * k_h + c];
        for (int mi = 0; mi < m; ++mi) {
            double a = 0.0;
            for (int j = 0; j < 4; ++j) a += static_cast<double>(cw[static_cast<std::size_t>(c) * 4 + j]) * ext[mi + j];
            ref_out[static_cast<std::size_t>(mi) * k_h + c] = (a + ext[mi + 3]) / std::sqrt(5.0);
        }
        for (int j = 0; j < 3; ++j) ref_st[static_cast<std::size_t>(j) * k_h + c] = ext[m + j];
    }
    double big = 0.0;
    for (float v : got_hist) big = std::max(big, static_cast<double>(std::fabs(v)));
    for (float v : st0) big = std::max(big, static_cast<double>(std::fabs(v)));
    ok &= OracleCheck{"moe::down conv_out", 1e-5, 4e-7 * big + 1e-6, 1.0}(got_out, ref_out);
    ok &= OracleCheck{"moe::down conv_state", 0.0, 0.0, 0.0}(got_st, ref_st);
    return ok;
}

bool test_prefill_moe(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                      const ExpertMatrix& w2, weights::GateUpLayout layout, int tokens) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_e_total);
    std::vector<float> bias(k_e_total);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_e_total; ++e) {
        bias[e] = (e < k_e_alloc) ? static_cast<float>(rng.uniform(-0.1, 0.1)) : -1e30f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_h, 1.0);

    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_e_total);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * k_i),
        d_down(static_cast<std::size_t>(tokens) * k_topk * k_h),
        d_out(static_cast<std::size_t>(tokens) * k_h);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens);

    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get());
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), ctx.facts, ctx.stream.get());
    moe::wgemm_down(ex, d_act.get(), tokens, work, d_down.get(), ctx.facts, ctx.stream.get());
    moe::combine(d_down.get(), d_wts.get(), tokens, d_out.get(), ctx.stream.get());
    ctx.sync();

    const auto idx = d_idx.download();
    const auto wts = d_wts.download();
    bool ok = true;

    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(k_e_total);
        std::iota(order.begin(), order.end(), 0);
        std::vector<double> s(k_e_total);
        for (int e = 0; e < k_e_total; ++e) {
            s[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[static_cast<std::size_t>(t) * k_e_total + e])));
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
        double sum = 0.0;
        for (int k = 0; k < k_topk; ++k) sum += s[order[k]];
        for (int k = 0; k < k_topk; ++k) {
            if (idx[static_cast<std::size_t>(t) * k_topk + k] != order[k]) ok = false;
            const double ref_w = s[order[k]] / (sum + 1e-20) * 8.0;
            if (std::fabs(wts[static_cast<std::size_t>(t) * k_topk + k] - ref_w) > 1e-5 * ref_w + 1e-7) ok = false;
        }
    }

    int nt = 0;
    CUDA_CHECK(cudaMemcpy(&nt, work.tiles_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<moe::TileDesc> tiles(static_cast<std::size_t>(nt));
    if (nt > 0) CUDA_CHECK(cudaMemcpy(tiles.data(), work.tiles, tiles.size() * sizeof(moe::TileDesc), cudaMemcpyDeviceToHost));
    std::vector<int32_t> ptok(static_cast<std::size_t>(tokens) * k_topk), pdst(static_cast<std::size_t>(tokens) * k_topk);
    CUDA_CHECK(cudaMemcpy(ptok.data(), work.pair_token, ptok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int> seen(static_cast<std::size_t>(tokens) * k_topk, 0);
    int covered = 0;
    for (const auto& tl : tiles) {
        covered += tl.pairs;
        if (tl.pairs <= 0 || tl.pairs > work.tile_rows) ok = false;
        for (int r = 0; r < tl.pairs; ++r) {
            const int pp = tl.pair_begin + r;
            const int dst = pdst[pp];
            if (dst / k_topk != ptok[pp] || idx[dst] != tl.expert) ok = false;
            ++seen[dst];
        }
    }
    for (int v : seen) if (v != 1) ok = false;
    if (covered != tokens * k_topk) ok = false;

    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);
    const auto out_g = bf16_download(d_out);

    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * k_topk);
    for (int pp = 0; pp < tokens * k_topk; ++pp) pos_of[pdst[pp]] = pp;

    const bool split = (layout == weights::GateUpLayout::split);
    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d;
    for (int t = 0; t < tokens; t += 17) {
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k;
            const int e = idx[dst];
            const int pp = pos_of[dst];
            for (int i = 0; i < k_i; i += 19) {
                double g = 0.0, u = 0.0;
                const int gr = split ? i : (2 * i);
                const int ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + gr) * k_h];
                const float* urow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + ur) * k_h];
                for (int c = 0; c < k_h; ++c) {
                    const double xv = x[static_cast<std::size_t>(t) * k_h + c];
                    g += static_cast<double>(grow[c]) * xv;
                    u += static_cast<double>(urow[c]) * xv;
                }
                ref_a.push_back(swiglu_ref(g, u));
                got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_i + i]);
            }
            for (int n = 0; n < k_h; n += 31) {
                double acc = 0.0;
                const float* drow = &w2.decoded[(static_cast<std::size_t>(e) * k_h + n) * k_i];
                for (int c = 0; c < k_i; ++c) {
                    acc += static_cast<double>(drow[c]) * act_g[static_cast<std::size_t>(pp) * k_i + c];
                }
                ref_d.push_back(acc);
                got_d.push_back(down_g[static_cast<std::size_t>(dst) * k_h + n]);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up %.*s/%s T=%d",
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "interleaved", tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3, 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down %.*s T=%d",
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3, 1.0}(got_d, ref_d);

    std::vector<double> ref_comb(static_cast<std::size_t>(tokens) * k_h);
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < k_h; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < k_topk; ++k) {
                const float p = down_g[(static_cast<std::size_t>(t) * k_topk + k) * k_h + c] *
                                wts[static_cast<std::size_t>(t) * k_topk + k];
                acc = (k == 0) ? p : (acc + p);
            }
            ref_comb[static_cast<std::size_t>(t) * k_h + c] = rbf(acc);
        }
    }
    ok &= OracleCheck{"moe::combine", 0.0, 0.0, 0.0}(out_g, ref_comb);
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_experts", [] {
        GpuContext ctx;
        Rng rng(1152);
        bool ok = true;

        const ExpertMatrix w13_nv = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w2_nv = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w13_mx = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::mxfp8, 0.03);
        const ExpertMatrix w2_mx = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::mxfp8, 0.03);
        const ExpertMatrix w13_bf = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::bf16, 0.03);
        const ExpertMatrix w2_bf = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::bf16, 0.03);
        const ExpertMatrix w13_q4k = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::q4_k, 0.03);
        const ExpertMatrix w2_q80 = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::q8_0, 0.03);

        ok &= test_dequant(ctx, w13_nv);
        ok &= test_dequant(ctx, w2_nv);
        ok &= test_dequant(ctx, w13_mx);
        ok &= test_dequant(ctx, w2_mx);

        for (int m : {1, 3, 8}) {
            ok &= test_decode_up_down(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, m,
                                      gpu::MoeDownPath::split_k);
            ok &= test_decode_up_down(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, m,
                                      gpu::MoeDownPath::fused_persistent);
        }
        ok &= test_decode_up_down(ctx, rng, w13_bf, w2_bf, weights::GateUpLayout::interleaved, 3,
                                  gpu::MoeDownPath::fused_persistent);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::interleaved, 3,
                                  gpu::MoeDownPath::split_k);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::split, 3,
                                  gpu::MoeDownPath::fused_persistent);

        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 9);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 200);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 600);
        ok &= test_prefill_moe(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, 200);
        ok &= test_prefill_moe(ctx, rng, w13_bf, w2_bf, weights::GateUpLayout::interleaved, 64);
        ok &= test_prefill_moe(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::interleaved, 64);
        ok &= test_prefill_moe(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::split, 64);

        SEPPIA_TEST_CHECK(ok);
    });
}
