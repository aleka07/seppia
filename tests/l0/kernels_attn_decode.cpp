#include "l0_common.h"

#include "kernels/attn/attn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

namespace {

constexpr int k_hq = arch::k_q_heads;
constexpr int k_hkv = arch::k_kv_heads;
constexpr int k_d = arch::k_head_dim;
constexpr int k_drel = attn::k_rel_dim;
constexpr int k_ext = attn::k_rel_extent;
constexpr int k_win = attn::k_window;
constexpr int k_c = k_hkv * k_d;
constexpr int k_cap = 10016;

constexpr int k_off_gate = 3072;
constexpr int k_off_rel = 6144;
constexpr int k_off_sink = 6528;
constexpr int k_off_k = 6552;
constexpr int k_off_v = 7576;
constexpr int k_off_kdyn = 8600;
constexpr int k_off_vdyn = 8632;

constexpr double k_qk_clip = 22.627416997969522;
constexpr double k_rel_clip = 8.0;

void clip_rows(std::vector<double>& x, int rows, int n, double t) {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += x[static_cast<std::size_t>(r) * n + i] * x[static_cast<std::size_t>(r) * n + i];
        const double f = std::min(1.0, t / (std::sqrt(ss) + 1e-6));
        for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(r) * n + i] *= f;
    }
}

float stored_val(float x, bool fp8) { return fp8 ? fp8_e4m3_to_f32(f32_to_e4m3(x)) : x; }

struct KvCacheHost {
    std::vector<float> k;
    std::vector<float> v;
    DeviceArray<uint8_t> dk;
    DeviceArray<uint8_t> dv;
};

KvCacheHost make_cache(Rng& rng, int rows, bool fp8) {
    KvCacheHost c;
    c.k.resize(static_cast<std::size_t>(rows) * k_c);
    c.v.resize(c.k.size());
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_hkv; ++g) {
            std::vector<double> kv(k_d), vv(k_d);
            const double scale = rng.uniform(0.5, 3.5);
            double ss = 0.0, sv = 0.0;
            for (int d = 0; d < k_d; ++d) {
                kv[d] = rng.normal() * scale;
                ss += kv[d] * kv[d];
                vv[d] = rng.normal();
                sv += vv[d] * vv[d];
            }
            const double fk = std::min(1.0, k_qk_clip / (std::sqrt(ss) + 1e-6));
            const double fv = 1.0 / std::sqrt(sv / k_d + 1e-6);
            for (int d = 0; d < k_d; ++d) {
                c.k[(static_cast<std::size_t>(r) * k_hkv + g) * k_d + d] =
                    stored_val(round_bf16_f32(static_cast<float>(kv[d] * fk)), fp8);
                c.v[(static_cast<std::size_t>(r) * k_hkv + g) * k_d + d] =
                    stored_val(round_bf16_f32(static_cast<float>(vv[d] * fv)), fp8);
            }
        }
    }
    auto pack_bytes = [&](const std::vector<float>& x) {
        std::vector<uint8_t> b(x.size() * (fp8 ? 1 : 2));
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (fp8) {
                b[i] = f32_to_e4m3(x[i]);
            } else {
                const uint16_t h = f32_to_bf16(x[i]);
                std::memcpy(&b[2 * i], &h, 2);
            }
        }
        return b;
    };
    c.dk = DeviceArray<uint8_t>(pack_bytes(c.k));
    c.dv = DeviceArray<uint8_t>(pack_bytes(c.v));
    return c;
}

std::vector<float> download_cache_vals(const DeviceArray<uint8_t>& d, bool fp8) {
    const auto b = d.download();
    std::vector<float> out(b.size() / (fp8 ? 1 : 2));
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (fp8) {
            out[i] = fp8_e4m3_to_f32(b[i]);
        } else {
            uint16_t h = 0;
            std::memcpy(&h, &b[2 * i], 2);
            out[i] = bf16_to_f32(h);
        }
    }
    return out;
}

struct Case {
    std::string name;
    bool full = false;
    bool fp8 = false;
    int m = 1;
    int p0 = 0;
    int override_sms = 0;  // 0 = use ctx.facts, 4 = single-split writethrough, 128 = multi-split
    std::vector<int64_t> kpos;
};

bool run_case(const GpuContext& ctx, Rng& rng, const Case& cs) {
    const int m = cs.m;
    const int p0 = cs.p0;
    const bool full = cs.full;
    const bool fp8 = cs.fp8;
    const int r_cols = full ? attn::k_proj_cols_full : attn::k_proj_cols_sliding;
    const int rows = full ? k_cap : k_win;

    std::vector<float> proj(static_cast<std::size_t>(m) * r_cols);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < r_cols; ++r) {
            double s = 1.0;
            if (r >= k_off_rel && r < k_off_sink) s = 3.0;
            else if (r >= k_off_sink && r < k_off_k) s = 2.0;
            else if (r >= k_off_kdyn) s = 0.3;
            proj[static_cast<std::size_t>(mi) * r_cols + r] = round_bf16_f32(static_cast<float>(rng.normal() * s));
        }
    }
    std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
    std::vector<float> r_scale = randn(rng, k_hq * k_drel, 0.3, 1.0);
    for (float& v : q_scale) v = round_bf16_f32(v);
    for (float& v : r_scale) v = round_bf16_f32(v);
    const std::vector<float> rel_proj = randn_bf16(rng, k_drel * k_ext, 0.5);
    const std::vector<float> kconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> vconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> ck0 = randn_bf16(rng, 3 * k_c, 1.0);
    const std::vector<float> cv0 = randn_bf16(rng, 3 * k_c, 1.0);

    KvCacheHost cache = make_cache(rng, rows, fp8);
    DeviceArray<float> dproj(proj), dqs(q_scale), drs(r_scale), drp(rel_proj), dkc(kconv), dvc(vconv),
        dck(ck0), dcv(cv0);
    std::vector<int64_t> kpos = cs.kpos;
    if (full) kpos.assign(1, 0);
    DeviceArray<int64_t> dkpos(kpos), dpos(std::vector<int64_t>{p0});
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(m) * k_hq * k_d);

    gpu::Facts facts = ctx.facts;
    gpu::Paths paths = ctx.paths;
    if (cs.override_sms > 0) {
        facts.sms = cs.override_sms;
        paths.attn = gpu::AttnPath::atomic_reduce;
    }
    const kv::Format fmt = fp8 ? kv::Format::fp8 : kv::Format::bf16;
    const attn::WorkspaceBytes wb = attn::workspace_bytes(facts, paths, 8, rows, fmt);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));

    attn::Decode a{};
    a.proj = dproj.get();
    a.m = m;
    a.q_scale = dqs.get();
    a.r_scale = drs.get();
    a.rel_proj = drp.get();
    a.k_conv = dkc.get();
    a.v_conv = dvc.get();
    a.conv_k_state = dck.get();
    a.conv_v_state = dcv.get();
    a.k_cache = cache.dk.get();
    a.v_cache = cache.dv.get();
    a.format = fmt;
    a.cache_rows = rows;
    a.kpos = full ? nullptr : dkpos.get();
    a.pos = dpos.get();
    a.window = full ? 0 : k_win;
    a.log_scaling = full;
    a.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    a.out = dout.get();

    attn::decode(a, facts, paths, ctx.stream.get());
    ctx.sync();
    const auto out_first = dout.download();

    // FP64 oracle
    std::vector<double> q(static_cast<std::size_t>(m) * k_hq * k_d),
        rl(static_cast<std::size_t>(m) * k_hq * k_ext);
    for (int mi = 0; mi < m; ++mi) {
        const int p = p0 + mi;
        const double tau = 1.0 + 0.1 * std::log(std::max((p + 1) / 8192.0, 1.0));
        std::vector<double> qm(k_hq * k_d), rm(k_hq * k_drel);
        for (int i = 0; i < k_hq * k_d; ++i) qm[i] = proj[static_cast<std::size_t>(mi) * r_cols + i] * q_scale[i];
        for (int i = 0; i < k_hq * k_drel; ++i) rm[i] = proj[static_cast<std::size_t>(mi) * r_cols + k_off_rel + i] * r_scale[i];
        clip_rows(qm, k_hq, k_d, k_qk_clip);
        clip_rows(rm, k_hq, k_drel, k_rel_clip);
        for (double& v : qm) v = full ? rbf(rbf(v) * tau) : rbf(v);
        for (double& v : rm) v = full ? rbf(rbf(v) * tau) : rbf(v);
        std::copy(qm.begin(), qm.end(), q.begin() + static_cast<std::ptrdiff_t>(mi) * k_hq * k_d);
        for (int h = 0; h < k_hq; ++h) {
            for (int d = 0; d < k_ext; ++d) {
                double s = 0.0;
                for (int j = 0; j < k_drel; ++j) {
                    s += rm[static_cast<std::size_t>(h) * k_drel + j] * rbf(rel_proj[static_cast<std::size_t>(j) * k_ext + d]);
                }
                rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + d] = rbf(s);
            }
        }
    }

    std::vector<double> nk(static_cast<std::size_t>(m) * k_c), nv(static_cast<std::size_t>(m) * k_c);
    std::vector<float> want_ck(3 * k_c), want_cv(3 * k_c);
    for (int kv = 0; kv < 2; ++kv) {
        const auto& st = kv ? cv0 : ck0;
        const auto& w = kv ? vconv : kconv;
        const int off = kv ? k_off_v : k_off_k;
        const int offd = kv ? k_off_vdyn : k_off_kdyn;
        auto& o = kv ? nv : nk;
        for (int c = 0; c < k_c; ++c) {
            std::vector<double> ext(m + 3);
            for (int j = 0; j < 3; ++j) ext[j] = st[static_cast<std::size_t>(j) * k_c + c];
            for (int mi = 0; mi < m; ++mi) ext[3 + mi] = proj[static_cast<std::size_t>(mi) * r_cols + off + c];
            for (int mi = 0; mi < m; ++mi) {
                double s = 0.0;
                if (full) {
                    for (int lag = 0; lag < 4; ++lag) {
                        s += (static_cast<double>(w[static_cast<std::size_t>(lag) * k_c + c]) +
                              proj[static_cast<std::size_t>(mi) * r_cols + offd + (c / k_d) * 4 + lag]) *
                             ext[mi + 3 - lag];
                    }
                    o[static_cast<std::size_t>(mi) * k_c + c] = rbf((s + ext[mi + 3]) / 3.0);
                } else {
                    for (int j = 0; j < 4; ++j) s += static_cast<double>(w[static_cast<std::size_t>(c) * 4 + j]) * ext[mi + j];
                    o[static_cast<std::size_t>(mi) * k_c + c] = rbf((s + ext[mi + 3]) / std::sqrt(5.0));
                }
            }
            for (int j = 0; j < 3; ++j) (kv ? want_cv : want_ck)[static_cast<std::size_t>(j) * k_c + c] = static_cast<float>(ext[m + j]);
        }
    }
    clip_rows(nk, m * k_hkv, k_d, k_qk_clip);
    for (int r = 0; r < m * k_hkv; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_d; ++d) ss += nv[static_cast<std::size_t>(r) * k_d + d] * nv[static_cast<std::size_t>(r) * k_d + d];
        const double rv = 1.0 / std::sqrt(ss / k_d + 1e-6);
        for (int d = 0; d < k_d; ++d) nv[static_cast<std::size_t>(r) * k_d + d] *= rv;
    }
    for (double& v : nk) v = stored_val(static_cast<float>(rbf(v)), fp8);
    for (double& v : nv) v = stored_val(static_cast<float>(rbf(v)), fp8);

    std::vector<double> exact(static_cast<std::size_t>(m) * k_hq * k_d), spec(exact.size());
    std::vector<float> nkf(nk.size()), nvf(nv.size());
    for (std::size_t i = 0; i < nkf.size(); ++i) {
        nkf[i] = static_cast<float>(nk[i]);
        nvf[i] = static_cast<float>(nv[i]);
    }
    for (int mi = 0; mi < m; ++mi) {
        const int p = p0 + mi;
        std::vector<const float*> ok_k, ok_v;
        std::vector<int> dist;
        for (int r = 0; r < rows; ++r) {
            const int64_t kp = full ? r : kpos[r];
            if (full ? (kp >= p0) : (kp < 0 || kp >= p0 || p - kp >= k_win)) continue;
            ok_k.push_back(&cache.k[static_cast<std::size_t>(r) * k_c]);
            ok_v.push_back(&cache.v[static_cast<std::size_t>(r) * k_c]);
            dist.push_back(static_cast<int>(p - kp));
        }
        for (int i = 0; i <= mi; ++i) {
            ok_k.push_back(&nkf[static_cast<std::size_t>(i) * k_c]);
            ok_v.push_back(&nvf[static_cast<std::size_t>(i) * k_c]);
            dist.push_back(mi - i);
        }
        for (int h = 0; h < k_hq; ++h) {
            const int g = h / 3;
            const double* qh = &q[(static_cast<std::size_t>(mi) * k_hq + h) * k_d];
            std::vector<double> s(ok_k.size());
            double mx = proj[static_cast<std::size_t>(mi) * r_cols + k_off_sink + h];
            for (std::size_t j = 0; j < ok_k.size(); ++j) {
                double d = 0.0;
                for (int e = 0; e < k_d; ++e) d += qh[e] * ok_k[j][g * k_d + e];
                s[j] = d / std::sqrt(128.0) + (dist[j] < k_ext ? rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + dist[j]] : 0.0);
                mx = std::max(mx, s[j]);
            }
            double den = std::exp(proj[static_cast<std::size_t>(mi) * r_cols + k_off_sink + h] - mx);
            std::vector<double> o(k_d, 0.0);
            for (std::size_t j = 0; j < ok_k.size(); ++j) {
                const double e = std::exp(s[j] - mx);
                den += e;
                for (int d = 0; d < k_d; ++d) o[d] += e * ok_v[j][g * k_d + d];
            }
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(mi) * k_hq + h) * k_d + d;
                const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(proj[static_cast<std::size_t>(mi) * r_cols + k_off_gate + h * k_d + d])));
                exact[i] = o[d] / den * gate;
                spec[i] = rbf(rbf(o[d] / den) * gate);
            }
        }
    }

    bool ok = OracleCheck{(cs.name + " out").c_str(), 1.0 / 128.0, 2e-3, 0.02}(
        bf16_to_f32_vec(out_first), exact, &spec);
    const auto gk = download_cache_vals(cache.dk, fp8);
    const auto gv = download_cache_vals(cache.dv, fp8);
    std::vector<float> rk, rv;
    std::vector<double> wk, wv;
    for (int mi = 0; mi < m; ++mi) {
        const int row = full ? (p0 + mi) : ((p0 + mi) % k_win);
        for (int c = 0; c < k_c; ++c) {
            rk.push_back(gk[static_cast<std::size_t>(row) * k_c + c]);
            wk.push_back(nk[static_cast<std::size_t>(mi) * k_c + c]);
            rv.push_back(gv[static_cast<std::size_t>(row) * k_c + c]);
            wv.push_back(nv[static_cast<std::size_t>(mi) * k_c + c]);
        }
    }
    const double ulp = fp8 ? (1.0 / 8.0) : (1.0 / 128.0);
    ok &= OracleCheck{(cs.name + " new_k").c_str(), ulp, 1e-6, 2e-3}(rk, wk, &wk);
    ok &= OracleCheck{(cs.name + " new_v").c_str(), ulp, 1e-6, 2e-3}(rv, wv, &wv);
    std::vector<double> sk(want_ck.begin(), want_ck.end()), sv(want_cv.begin(), want_cv.end());
    ok &= OracleCheck{(cs.name + " ck").c_str(), 0.0, 0.0, 0.0}(dck.download(), sk);
    ok &= OracleCheck{(cs.name + " cv").c_str(), 0.0, 0.0, 0.0}(dcv.download(), sv);

    if (!full) {
        const auto got_kp = dkpos.download();
        std::size_t bad = 0;
        for (int mi = 0; mi < m; ++mi) {
            if (got_kp[static_cast<std::size_t>(p0 + mi) % k_win] != p0 + mi) ++bad;
        }
        ok &= (bad == 0);
    } else {
        const std::size_t rb = static_cast<std::size_t>(k_c) * (fp8 ? 1 : 2);
        std::vector<uint8_t> kb = cache.dk.download(), vb = cache.dv.download();
        for (std::size_t i = static_cast<std::size_t>(p0) * rb; i < kb.size(); ++i) {
            kb[i] = static_cast<uint8_t>(rng.next());
            vb[i] = static_cast<uint8_t>(rng.next());
        }
        cache.dk.upload(kb);
        cache.dv.upload(vb);
        dck.upload(ck0);
        dcv.upload(cv0);
        attn::decode(a, facts, paths, ctx.stream.get());
        ctx.sync();
        const auto again = dout.download();
        ok &= (again == out_first);
    }
    return ok;
}

std::vector<int64_t> make_ring(const std::string& kind, int& p0) {
    std::vector<int64_t> kpos(k_win, -1);
    if (kind == "empty") {
        p0 = 0;
    } else if (kind == "partial") {
        p0 = 500;
        for (int s = 0; s < p0; ++s) kpos[s] = s;
    } else {
        p0 = 50000 + 37;
        for (int s = 0; s < k_win; ++s) {
            kpos[s] = p0 - 1 - (((p0 - 1 - s) % k_win + k_win) % k_win);
        }
        if (kind == "stale") {
            for (int i = 0; i < 6; ++i) kpos[(p0 + i) % k_win] = p0 + i;
        }
    }
    return kpos;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_attn_decode", [] {
        GpuContext ctx;
        Rng rng(4242);
        bool ok = true;

        for (const char* kind : {"empty", "partial", "wrapped", "stale"}) {
            for (int m : {1, 2, 4, 8}) {
                Case c;
                c.full = false;
                c.fp8 = false;
                c.m = m;
                c.kpos = make_ring(kind, c.p0);
                c.name = std::string("sliding ") + kind + " M=" + std::to_string(m);
                ok &= run_case(ctx, rng, c);
            }
        }

        for (bool fp8 : {false, true}) {
            for (int p0 : {0, 3000, 4637, 9000}) {
                for (int m : {1, 2, 4, 8}) {
                    Case c;
                    c.full = true;
                    c.fp8 = fp8;
                    c.m = m;
                    c.p0 = p0;
                    c.name = std::string("full ") + (fp8 ? "fp8" : "bf16") + " p0=" +
                             std::to_string(p0) + " M=" + std::to_string(m);
                    ok &= run_case(ctx, rng, c);
                }
            }
        }

        // Single-split writethrough (sms=4 -> cs=1) vs multi-split (sms=128 -> cs=16) for M=1
        for (bool full : {false, true}) {
            for (bool fp8 : {false, true}) {
                if (!full && fp8) continue;
                for (int sms : {4, 128}) {
                    Case c;
                    c.full = full;
                    c.fp8 = fp8;
                    c.m = 1;
                    c.override_sms = sms;
                    if (full) c.p0 = 3000;
                    else c.kpos = make_ring("wrapped", c.p0);
                    c.name = std::string(full ? "full " : "sliding ") + (fp8 ? "fp8 " : "bf16 ") +
                             (sms == 4 ? "single-split" : "multi-split");
                    ok &= run_case(ctx, rng, c);
                }
            }
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
