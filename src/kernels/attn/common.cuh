#pragma once

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/attn/attn.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_hq = arch::k_q_heads;
inline constexpr int k_hkv = arch::k_kv_heads;
inline constexpr int k_d = arch::k_head_dim;
inline constexpr int k_conv_c = k_hkv * k_d;
inline constexpr int k_off_gate = 3072;
inline constexpr int k_off_rel = 6144;
inline constexpr int k_off_sink = 6528;
inline constexpr int k_off_k = 6552;
inline constexpr int k_off_v = 7576;
inline constexpr int k_off_kdyn = 8600;
inline constexpr int k_off_vdyn = 8632;
inline constexpr int k_cs = 16;
inline constexpr int k_nt = 256;
inline constexpr int k_nw = k_nt / 32;
inline constexpr int k_pstr = k_d + 4;

inline constexpr float k_clip_qk = 22.627416997969522f;
inline constexpr float k_clip_rel = 8.0f;
inline constexpr float k_log2e = 1.4426950408889634f;
inline constexpr float k_ln2 = 0.6931471805599453f;
inline constexpr float k_rsqrt_d = 0.08838834764831845f;
inline constexpr float k_q_scale = k_rsqrt_d * k_log2e;
inline constexpr float k_neg_init = -1e30f;
inline constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;

__device__ __forceinline__ uint32_t atomic_add_acq_rel(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    return atomicAdd(addr, val);
#endif
}
inline constexpr float k_inv_3 = 1.0f / 3.0f;

__host__ __device__ constexpr std::size_t part_bytes(int max_m) noexcept {
    return static_cast<std::size_t>(k_hkv) * k_max_splits * k_gqa * max_m * k_pstr * sizeof(float);
}

inline constexpr uint64_t k_sign_lo = math::splitmix64(0x534841444B560001ULL);
inline constexpr uint64_t k_sign_hi = math::splitmix64(0x534841444B560002ULL);

__host__ __device__ __forceinline__ constexpr float fwht_sign(int d) noexcept {
    return (((d < 64 ? k_sign_lo : k_sign_hi) >> (d & 63)) & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht128(float (&x)[4], int lane) {
    const float a = x[0] + x[1];
    const float b = x[0] - x[1];
    const float c = x[2] + x[3];
    const float d = x[2] - x[3];
    x[0] = a + c;
    x[1] = b + d;
    x[2] = a - c;
    x[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool up = (lane & m) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, x[e], m);
            x[e] = up ? (o - x[e]) : (x[e] + o);
        }
    }
}

__device__ __forceinline__ void rotate_row(float (&x)[4], int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= fwht_sign(4 * lane + e);
    fwht128(x, lane);
}

__device__ __forceinline__ void unrotate_row(float (&x)[4], int lane) {
    fwht128(x, lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= fwht_sign(4 * lane + e);
}

__device__ __forceinline__ float clip_factor(float ss, float threshold) {
    const float norm = ss > 0.0f ? ss * rsqrtf(ss) : 0.0f;
    return fminf(1.0f, __fdividef(threshold, norm + 1e-6f));
}

__device__ __forceinline__ float log_scale_tau(int pos, bool log_scaling) {
    return log_scaling ? (1.0f + 0.1f * logf(fmaxf(static_cast<float>(pos + 1) * (1.0f / 8192.0f), 1.0f))) : 1.0f;
}

__device__ __forceinline__ void q_post(float (&x)[4], float4 a, float4 s, float tau, bool log_scaling) {
    x[0] = a.x * s.x;
    x[1] = a.y * s.y;
    x[2] = a.z * s.z;
    x[3] = a.w * s.w;
    const float f = clip_factor(warp_reduce_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), k_clip_qk);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        x[e] = round_bf16(x[e] * f);
        if (log_scaling) x[e] = round_bf16(x[e] * tau);
    }
}

__device__ __forceinline__ float rel_post(float r, float tau, bool log_scaling) {
    float y = round_bf16(r * clip_factor(half_warp_reduce_sum(r * r), k_clip_rel));
    if (log_scaling) y = round_bf16(y * tau);
    return y;
}

__device__ __forceinline__ float kv_norm_factor(float ss, bool is_value) {
    return is_value ? rsqrtf(ss / static_cast<float>(k_d) + 1e-6f) : clip_factor(ss, k_clip_qk);
}

__device__ __forceinline__ void cp_ca16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(smem_addr(dst)), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void cp_ca4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr(dst)), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void cp_ca4_z(void* dst, const void* src, bool pred) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(pred ? 4 : 0)
                 : "memory");
}

template <l2::Evict E>
__device__ __forceinline__ void cp_cg16_z(void* dst, const void* src, bool pred, uint64_t pol) {
    const uint32_t addr = smem_addr(dst);
    const int bytes = pred ? 16 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (l2::k_hinted<E>) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                     :: "r"(addr), "l"(src), "r"(bytes), "l"(pol)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(addr), "l"(src), "r"(bytes)
                     : "memory");
    }
#else
    (void)pol;
    *static_cast<uint4*>(dst) = pred ? *static_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint2 ld_kv8(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    if constexpr (l2::k_hinted<E>) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    } else {
        asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(ptr)
                     : "memory");
    }
    return v;
#else
    (void)pol;
    return *static_cast<const uint2*>(ptr);
#endif
}

// Explicit __fadd_rn / __fmul_rn prevents FMA contraction so conv matches PyTorch bit-for-bit.
template <int M, bool Full>
__device__ __forceinline__ void owner_conv(const float* st, const float* x, const float* w,
                                           const float* dyn, float* nkf, float* nst, int tid) {
    for (int idx = tid; idx < 2 * k_d; idx += k_nt) {
        const int kv = idx / k_d;
        const int ch = idx % k_d;
        float e[3 + M];
#pragma unroll
        for (int j = 0; j < 3; ++j) e[j] = st[(j * 2 + kv) * k_d + ch];
#pragma unroll
        for (int m = 0; m < M; ++m) e[3 + m] = x[(m * 2 + kv) * k_d + ch];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float y;
            if constexpr (Full) {
                float o = 0.0f;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    o = __fadd_rn(o, __fmul_rn(__fadd_rn(w[(kv * 4 + lag) * k_d + ch],
                                                         dyn[(m * 2 + kv) * 4 + lag]),
                                               e[m + 3 - lag]));
                }
                y = __fmul_rn(__fadd_rn(o, e[m + 3]), k_inv_3);
            } else {
                const float* wc = w + (kv * k_d + ch) * 4;
                float o = __fmul_rn(wc[0], e[m]);
#pragma unroll
                for (int j = 1; j < 4; ++j) o = __fadd_rn(o, __fmul_rn(wc[j], e[m + j]));
                y = __fmul_rn(__fadd_rn(o, e[m + 3]), k_inv_sqrt5);
            }
            nkf[(kv * M + m) * k_d + ch] = round_bf16(y);
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) nst[(i * 2 + kv) * k_d + ch] = e[M + i];
    }
}

struct TreePack {
    uint64_t mask_bits = 0xFF7F3F1F0F070301ULL;
    uint64_t delta_bits = 0x0706050403020100ULL;

    template <int M, bool Tree>
    __device__ __forceinline__ static TreePack load(const uint8_t* tree_mask,
                                                    const int8_t* pos_delta) {
        TreePack tp{};
        if constexpr (Tree) {
            tp.mask_bits = 0ULL;
            tp.delta_bits = 0ULL;
#pragma unroll
            for (int i = 0; i < M; ++i) {
                tp.mask_bits |= static_cast<uint64_t>(__ldg(tree_mask + i)) << (8 * i);
                tp.delta_bits |=
                    static_cast<uint64_t>(static_cast<uint8_t>(__ldg(pos_delta + i))) << (8 * i);
            }
        }
        return tp;
    }

    __device__ __forceinline__ uint32_t mask(int idx) const {
        return static_cast<uint32_t>((mask_bits >> (idx * 8)) & 0xFFu);
    }

    template <bool Tree>
    __device__ __forceinline__ int delta(int idx) const {
        if constexpr (Tree) {
            return static_cast<int>(static_cast<int8_t>((delta_bits >> (idx * 8)) & 0xFFu));
        } else {
            return idx;
        }
    }
};

// Explicit __fadd_rn / __fmul_rn prevents FMA contraction; reads st/x directly from SMEM to avoid local array spills.
template <int M, bool Full>
__device__ __forceinline__ void owner_conv_tree(const float* st, const float* x, const float* w,
                                                const float* dyn, float* nkf, int tid,
                                                uint64_t tmask_pack) {
    for (int idx = tid; idx < 2 * k_d; idx += k_nt) {
        const int kv = idx / k_d;
        const int ch = idx % k_d;
        auto load_e = [&](int s) -> float {
            return (s < 3) ? st[(s * 2 + kv) * k_d + ch]
                           : x[((s - 3) * 2 + kv) * k_d + ch];
        };
#pragma unroll
        for (int m = 0; m < M; ++m) {
            uint32_t anc =
                static_cast<uint32_t>((tmask_pack >> (m * 8)) & 0xFFu) & ((1u << m) - 1u);
            const int i0 = 3 + m;
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            if (anc != 0u) {
                const int p1 = 31 - __clz(anc);
                i1 = 3 + p1;
                anc ^= (1u << p1);
                if (anc != 0u) {
                    const int p2 = 31 - __clz(anc);
                    i2 = 3 + p2;
                    anc ^= (1u << p2);
                    i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
                } else {
                    i2 = 2;
                    i3 = 1;
                }
            }
            const float v0 = load_e(i0);
            const float v1 = load_e(i1);
            const float v2 = load_e(i2);
            const float v3 = load_e(i3);
            float y;
            if constexpr (Full) {
                const float* wk = w + kv * 4 * k_d + ch;
                const float* dk = dyn + (m * 2 + kv) * 4;
                float o = __fmul_rn(__fadd_rn(wk[0 * k_d], dk[0]), v0);
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(wk[1 * k_d], dk[1]), v1));
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(wk[2 * k_d], dk[2]), v2));
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(wk[3 * k_d], dk[3]), v3));
                y = __fmul_rn(__fadd_rn(o, v0), k_inv_3);
            } else {
                const float* wc = w + (kv * k_d + ch) * 4;
                float o = __fmul_rn(wc[0], v3);
                o = __fadd_rn(o, __fmul_rn(wc[1], v2));
                o = __fadd_rn(o, __fmul_rn(wc[2], v1));
                o = __fadd_rn(o, __fmul_rn(wc[3], v0));
                y = __fmul_rn(__fadd_rn(o, v0), k_inv_sqrt5);
            }
            nkf[(kv * M + m) * k_d + ch] = round_bf16(y);
        }
    }
}

__device__ __forceinline__ float sigmoid_fast(float x) {
    return 1.0f / (1.0f + ex2_approx_ftz(-x * k_log2e));
}

__device__ __forceinline__ void merge_split_weights_16(const float* src, int row_stride, int cs,
                                                       int q, float sink, float* dst_row) {
    const float2 ql = (q < cs)
                          ? __ldcg(reinterpret_cast<const float2*>(
                                src + static_cast<std::size_t>(q) * row_stride + k_d))
                          : make_float2(k_neg_init, 0.0f);
    float mx = fmaxf(sink, ql.x);
    const uint32_t mask = lane_group_mask<16>();
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, o));
    const float f = (q < cs) ? ex2_approx_ftz(ql.x - mx) : 0.0f;
    const float l = ex2_approx_ftz(sink - mx) + group_reduce_sum<16>(ql.y * f);
    if (q < cs) dst_row[q] = f * __fdividef(1.0f, l);
}

inline cudaLaunchConfig_t make_attn_launch_config(std::size_t smem, cudaStream_t stream,
                                                  cudaLaunchAttribute* attrs, int cs,
                                                  bool use_cluster, bool use_pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(cs), static_cast<unsigned>(k_hkv));
    cfg.blockDim = dim3(k_nt);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    int n = 0;
    if (use_cluster) {
        attrs[n].id = cudaLaunchAttributeClusterDimension;
        attrs[n].val.clusterDim.x = k_cs;
        attrs[n].val.clusterDim.y = 1;
        attrs[n].val.clusterDim.z = 1;
        ++n;
    }
    if (use_pdl) {
        attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[n].val.programmaticStreamSerializationAllowed = 1;
        ++n;
    }
    cfg.attrs = n > 0 ? attrs : nullptr;
    cfg.numAttrs = n;
    return cfg;
}

struct DecodeBaseParams {
    const float* proj;
    int64_t cap;
    int log_scaling;
    const float* q_scale;
    const float* r_scale;
    const float* rel_proj;
    const float* k_conv;
    const float* v_conv;
    float* conv_k;
    float* conv_v;
    void* k_cache;
    void* v_cache;
    int64_t* kpos;
    const int64_t* pos;
    uint32_t* counters;
    float* part;
    __nv_bfloat16* out;
    uint32_t zero_opaque;
    int cs;
    int use_cluster;
};

inline void fill_decode_base(DecodeBaseParams& p, const Decode& args, bool full, int cs,
                             bool use_cluster) noexcept {
    p.proj = args.proj;
    p.cap = args.cache_rows;
    p.log_scaling = args.log_scaling ? 1 : 0;
    p.q_scale = args.q_scale;
    p.r_scale = args.r_scale;
    p.rel_proj = args.rel_proj;
    p.k_conv = args.k_conv;
    p.v_conv = args.v_conv;
    p.conv_k = args.conv_k_state;
    p.conv_v = args.conv_v_state;
    p.k_cache = args.k_cache;
    p.v_cache = args.v_cache;
    p.kpos = full ? nullptr : args.kpos;
    p.pos = args.pos;
    p.counters = args.workspace.counters;
    p.part = static_cast<float*>(args.workspace.scratch);
    p.out = static_cast<__nv_bfloat16*>(args.out);
    p.zero_opaque = 0u;
    p.cs = cs;
    p.use_cluster = use_cluster ? 1 : 0;
}

void decode_m1(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_tc(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_lb(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void pack_kv_impl(const PackKv& args, Stream stream);
void prefill_std(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void prefill_lb(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void prep_impl(const Prep& args, Stream stream);
void rel_logits_impl(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                     Stream stream);
void ring_gather_impl(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                      int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                      int kpos_rows, Stream stream);
void ring_update_impl(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                      void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream);
void key_tile_bounds_impl(const int* kpos, int kv_len, void* bounds_int4, Stream stream);

}  // namespace seppia::kernels::attn::detail
