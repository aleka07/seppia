#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <weights::ExpertFormat k_fmt, bool Tree = false>
__global__ void __launch_bounds__(k_down_warps * 32)
moe_down_fused_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[k_down_warps][32][4];
    __shared__ float ybuf[k_topk * k_max_m][k_tile][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ unsigned long long umask[k_topk * k_max_m];
    __shared__ uint8_t slot_u[k_topk * k_max_m];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_tile];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    if (warp == 0) {
        const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
        const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
        uint64_t remaining = nslots == 64 ? ~0ULL : ((1ULL << nslots) - 1ULL);
        int u = 0;
        for (; remaining != 0ULL; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) {
                uexp[u] = e;
                umask[u] = mask;
            }
            if ((mask >> lane) & 1ULL) slot_u[lane] = static_cast<uint8_t>(u);
            if ((mask >> (lane + 32)) & 1ULL) slot_u[lane + 32] = static_cast<uint8_t>(u);
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    pdl_wait();
    const int u_count = nuniq;
    const int p = warp / k_down_groups;
    const int c = 4 * (warp % k_down_groups) + t;

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const int u = base + p;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) {
            const int e = uexp[u];
            const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
            const std::size_t row1 = row0 + 8;
            uint32_t a0[16];
            uint32_t a1[16];
            decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
            decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

            const uint32_t kmask = g < m ? static_cast<uint32_t>((umask[u] >> (8 * g)) & 0xFFu) : 0u;
            uint32_t xv[16];
            if (kmask != 0u) {
                const auto* xp = reinterpret_cast<const uint8_t*>(
                    act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * k_k + 32 * c);
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const uint4 q = pdl_load_dep_u4(xp + 16 * v);
                    xv[4 * v + 0] = q.x;
                    xv[4 * v + 1] = q.y;
                    xv[4 * v + 2] = q.z;
                    xv[4 * v + 3] = q.w;
                }
            } else {
#pragma unroll
                for (int v = 0; v < 16; ++v) xv[v] = 0;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
                mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
            }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < k_down_par * 32 && base + (threadIdx.x >> 5) < u_count) {
            const int pp = threadIdx.x >> 5;
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < k_down_groups; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[pp * k_down_groups + j][lane][v];
            }
            float (&y)[k_tile][k_max_m] = ybuf[base + pp];
            y[g][2 * t] = round_bf16(s[0]);
            y[g][2 * t + 1] = round_bf16(s[1]);
            y[g + 8][2 * t] = round_bf16(s[2]);
            y[g + 8][2 * t + 1] = round_bf16(s[3]);
        }
        __syncthreads();
    }
    pdl_trigger();

    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[slot_u[sl]][r][n]));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <weights::ExpertFormat k_fmt, bool k_loop, bool Tree = false>
__global__ void __launch_bounds__(k_split_warps * 32)
moe_down_split_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                              uint32_t* __restrict__ arrived,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[k_split_warps][32][4];
    __shared__ int first[k_topk * k_max_m + arch::k_experts];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const int c = 4 * warp + t;

    auto run = [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

        const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
        uint32_t xv[16];
        if (kmask != 0u) {
            const auto* xp = reinterpret_cast<const uint8_t*>(
                act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * k_k + 32 * c);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 q = pdl_load_dep_u4(xp + 16 * v);
                xv[4 * v + 0] = q.x;
                xv[4 * v + 1] = q.y;
                xv[4 * v + 2] = q.z;
                xv[4 * v + 3] = q.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0;
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < k_split_warps; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[j][lane][v];
            }
            if (2 * t < m) {
                down_y[down_y_offset(tile, slot, g, 2 * t, m)] = f32_to_bf16_bits(s[0]);
                down_y[down_y_offset(tile, slot, g + 8, 2 * t, m)] = f32_to_bf16_bits(s[2]);
            }
            if (2 * t + 1 < m) {
                down_y[down_y_offset(tile, slot, g, 2 * t + 1, m)] = f32_to_bf16_bits(s[1]);
                down_y[down_y_offset(tile, slot, g + 8, 2 * t + 1, m)] = f32_to_bf16_bits(s[3]);
            }
        }
        __syncthreads();
    };

    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 == slot) run(slot, e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) run(slot, e, mask);
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) arrived[tile] = 0u;
    if (warp == 0) {
        for (int i = lane; i < arch::k_experts; i += 32) first[i] = k_topk * k_max_m;
        __syncwarp();
        if (lo >= 0) atomicMin(&first[lo], lane);
        if (hi >= 0) atomicMin(&first[hi], lane + 32);
        __syncwarp();
        if (lo >= 0) first[arch::k_experts + lane] = first[lo];
        if (hi >= 0) first[arch::k_experts + lane + 32] = first[hi];
    }
    __syncthreads();
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const uint16_t y = __ldcg(&down_y[down_y_offset(tile, first[arch::k_experts + sl], r, n, m)]);
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), bf16_bits_to_f32(y)));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int k_fmt, bool Tree>
void launch_down_fast(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                      const weights::Expert& expert, const float* conv_w, float* conv_state,
                      float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                      const gpu::Facts& facts, bool evict_first, bool enable_pdl, Stream stream) {
    auto* w = static_cast<const uint8_t*>(expert.w2);
    auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;
    const bool small_sm_grid = facts.sms > 0 && facts.sms < 100;
    auto launch_evict = [&](auto evict_c) {
        constexpr l2::Evict k_evict = decltype(evict_c)::value;
        if (m == 1) {
            if constexpr (k_fmt == 0) {
                auto* fn = small_sm_grid ? moe_down_m1_stream4_kernel<k_evict, true>
                                         : moe_down_m1_stream4_kernel<k_evict, false>;
                CUDA_CHECK(pdl_launch(fn, dim3(k_h / 4), dim3(128), 0, stream, enable_pdl, act, idx,
                                      wts, w, sc, wf, conv_w, conv_state, out, conv_hist));
            } else {
                if (small_sm_grid) {
                    CUDA_CHECK(pdl_launch(moe_down_m1_stream2_mxfp8_kernel<k_evict>, dim3(k_h / 2),
                                          dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc,
                                          conv_w, conv_state, out, conv_hist));
                } else {
                    CUDA_CHECK(pdl_launch(moe_down_m1_warp_kernel<1, k_evict>, dim3(k_h / 8),
                                          dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts,
                                          w, sc, wf, conv_w, conv_state, out, conv_hist));
                }
            }
            return;
        }
        if (small_sm_grid) {
            if constexpr (k_fmt == 0) {
                if (m >= 5) {
                    const int grid_n = std::max(k_down_tiles + 1, 2 * facts.sms);
                    const int max_sharers = (grid_n + k_down_tiles - 1) / k_down_tiles + 1;
                    const std::size_t need_scratch_bytes =
                        static_cast<std::size_t>(k_down_tiles) *
                        static_cast<std::size_t>(max_sharers) * static_cast<std::size_t>(m) *
                        static_cast<std::size_t>(k_tile) * sizeof(float);
                    const std::size_t need_counter_bytes =
                        static_cast<std::size_t>(k_down_tiles) * sizeof(uint32_t);
                    if (ws.scratch != nullptr && ws.counters != nullptr &&
                        ws.scratch_bytes >= need_scratch_bytes &&
                        ws.counter_bytes >= need_counter_bytes) {
                        CUDA_CHECK(pdl_launch(moe_down_16_4wred_kernel<0, true, k_evict, Tree>,
                                              dim3(grid_n), dim3(k_split_warps * 32), 0, stream,
                                              false, act, idx, wts, w, sc, wf, m, conv_w,
                                              conv_state, out, conv_hist,
                                              static_cast<float*>(ws.scratch), ws.counters,
                                              max_sharers, tree_mask));
                        return;
                    }
                }
                CUDA_CHECK(pdl_launch(moe_down_fused16_direct_kernel<0, k_evict, Tree>,
                                      dim3(k_down_tiles), dim3(k_split_warps * 32), 0, stream,
                                      enable_pdl, act, idx, wts, w, sc, wf, m, conv_w, conv_state,
                                      out, conv_hist, tree_mask));
            } else {
                CUDA_CHECK(pdl_launch(moe_down_16_4wred_kernel<1, false, k_evict, Tree>,
                                      dim3(k_down_tiles), dim3(k_split_warps * 32), 0, stream,
                                      enable_pdl, act, idx, wts, w, sc, wf, m, conv_w, conv_state,
                                      out, conv_hist, nullptr, nullptr, 1, tree_mask));
            }
            return;
        }
        if (facts.sms > 0 && facts.sms < 160) {
            CUDA_CHECK(pdl_launch(moe_down_fused8_compact_kernel<k_fmt, k_evict, Tree>, dim3(k_h / 8),
                                  dim3(k_split_warps * 32), 0, stream, enable_pdl, act, idx, wts,
                                  w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
            return;
        }
        CUDA_CHECK(pdl_launch(moe_down_fused_compact_kernel<k_fmt, false, k_evict, Tree>,
                              dim3(k_down_tiles), dim3(k_split_warps * 32), 0, stream, enable_pdl,
                              act, idx, wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist,
                              tree_mask));
    };
    if (evict_first) launch_evict(std::integral_constant<l2::Evict, l2::Evict::first>{});
    else launch_evict(std::integral_constant<l2::Evict, l2::Evict::none>{});
}

template <weights::ExpertFormat k_fmt, bool Tree>
void launch_down_generic(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                         const weights::Expert& expert, const float* conv_w, float* conv_state,
                         float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                         bool use_split, bool enable_pdl, Stream stream) {
    auto* w = static_cast<const uint8_t*>(expert.w2);
    if (!use_split) {
        CUDA_CHECK(pdl_launch(moe_down_fused_generic_kernel<k_fmt, Tree>, dim3(k_down_tiles),
                              dim3(k_down_warps * 32), 0, stream, enable_pdl, act, idx, wts, w,
                              expert.w2_scale, expert.w2_factor, m, conv_w, conv_state, out,
                              conv_hist, tree_mask));
        return;
    }
    const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
    const bool loop = gy < m * k_topk;
    auto fn = loop ? moe_down_split_generic_kernel<k_fmt, true, Tree>
                   : moe_down_split_generic_kernel<k_fmt, false, Tree>;
    CUDA_CHECK(pdl_launch(fn, dim3(k_down_tiles, gy), dim3(k_split_warps * 32), 0, stream, false,
                          act, idx, wts, w, expert.w2_scale, expert.w2_factor, m, conv_w,
                          conv_state, out, conv_hist, static_cast<uint16_t*>(ws.scratch),
                          ws.counters, tree_mask));
}

void down_impl(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::down: m must be in 1..8");
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr &&
                     expert.w2 != nullptr && out_f32 != nullptr,
                 "moe::down: null argument");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::down: conv_w and conv_state must both be null or both non-null");
    if (conv_w == nullptr) {
        SEPPIA_CHECK(conv_hist_f32 == nullptr, "moe::down: conv_hist_f32 requires conv_w");
    }

    const weights::ExpertFormat fmt = expert.w2_format;
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                     "moe::down: nvfp4 requires w2_scale and w2_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: mxfp8 requires w2_scale");
    }
    SEPPIA_CHECK(k_i % expert_block_qk(fmt) == 0,
                 "moe::down: inter dim 1152 is not divisible by expert w2 block size");

    bool use_split = false;
    if (fmt == weights::ExpertFormat::nvfp4) {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k;
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        use_split = paths.moe_down_mxfp8 == gpu::MoeDownPath::split_k;
    } else {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k && ws.scratch != nullptr &&
                    ws.counters != nullptr;
    }

    if (use_split) {
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= decode_scratch_bytes(m),
                     "moe::down: split_k requires workspace scratch");
        SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= decode_counter_bytes(m),
                     "moe::down: split_k requires workspace counters");
    }

    const bool enable_pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl;
    const bool evict_first =
        paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first;

    const bool use_tree = (tree_mask != nullptr && m > 1);
    auto run_generic = [&](auto fmt_tag) {
        if (use_tree) {
            launch_down_generic<decltype(fmt_tag)::value, true>(
                act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                tree_mask, ws, use_split, enable_pdl, stream);
        } else {
            launch_down_generic<decltype(fmt_tag)::value, false>(
                act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                nullptr, ws, use_split, enable_pdl, stream);
        }
    };
#ifdef SEPPIA_HAS_SM120A
    if (!use_tree && paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a &&
        facts.has_block_scaled_mma &&
        (fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp8)) {
        detail::down_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                          conv_hist_f32, ws, use_split, evict_first, enable_pdl, stream);
        return;
    }
#endif
    switch (fmt) {
        case weights::ExpertFormat::nvfp4:
            if (use_tree) {
                launch_down_fast<0, true>(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                          out_f32, conv_hist_f32, tree_mask, ws, facts,
                                          evict_first, enable_pdl, stream);
            } else {
                launch_down_fast<0, false>(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                           out_f32, conv_hist_f32, nullptr, ws, facts,
                                           evict_first, enable_pdl, stream);
            }
            return;
        case weights::ExpertFormat::mxfp8:
            if (use_tree) {
                launch_down_fast<1, true>(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                          out_f32, conv_hist_f32, tree_mask, ws, facts,
                                          evict_first, enable_pdl, stream);
            } else {
                launch_down_fast<1, false>(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                           out_f32, conv_hist_f32, nullptr, ws, facts,
                                           evict_first, enable_pdl, stream);
            }
            return;
        case weights::ExpertFormat::bf16:   run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::bf16>{}); return;
        case weights::ExpertFormat::fp8:    run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::fp8>{}); return;
        case weights::ExpertFormat::int8:   run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::int8>{}); return;
        case weights::ExpertFormat::q4_0:   run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q4_0>{}); return;
        case weights::ExpertFormat::q5_0:   run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q5_0>{}); return;
        case weights::ExpertFormat::q8_0:   run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q8_0>{}); return;
        case weights::ExpertFormat::iq4_nl: run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::iq4_nl>{}); return;
        case weights::ExpertFormat::mxfp4:  run_generic(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::mxfp4>{}); return;
        case weights::ExpertFormat::q4_k:
        case weights::ExpertFormat::q5_k:
        case weights::ExpertFormat::q6_k:
        case weights::ExpertFormat::iq4_xs:
            SEPPIA_UNREACHABLE();
    }
}

}  // namespace

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const weights::Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream) {
    down_impl(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, nullptr,
              ws, facts, paths, stream);
}

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
               const Workspace& ws, const gpu::Facts& facts, const gpu::Paths& paths,
               Stream stream) {
    down_impl(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask,
              ws, facts, paths, stream);
}

}  // namespace seppia::kernels::moe
