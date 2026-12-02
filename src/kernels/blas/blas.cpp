#include "kernels/blas/blas.h"

#include "core/cuda/check.h"
#include "core/host/perf.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace seppia::kernels::blas {
namespace {

inline constexpr std::size_t k_max_cached_algos = 1024;
inline constexpr int k_pinned_algo_id = 21;
inline constexpr int k_pinned_min_k = 1024;
inline constexpr int k_fp8_heuristic_candidates = 16;

int device_cc(int device) {
    static int cache[16] = {};
    if (device >= 0 && device < 16 && cache[device] != 0) return cache[device];
    int major = 0;
    int minor = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    const int cc = major * 10 + minor;
    if (device >= 0 && device < 16) cache[device] = cc;
    return cc;
}

struct Int8Pin {
    uint32_t tile = 0;
    uint32_t stages = 0;
    bool valid = false;
};

int64_t tile_grid_count(int m, int n, int tm, int tn) noexcept {
    return static_cast<int64_t>((m + tm - 1) / tm) * static_cast<int64_t>((n + tn - 1) / tn);
}

Int8Pin pick_sm86_int8_pin(const Gemm& g) noexcept {
    if (!g.trans_w || g.trans_x || g.batches != 1 || g.bias != nullptr || g.beta != 0.0f) {
        return {};
    }
    if (g.k < k_pinned_min_k) return {};
    if (g.ab_type != CUDA_R_8I || g.cd_type != CUDA_R_32I || g.compute != CUBLAS_COMPUTE_32I) {
        return {};
    }
    const int64_t half_sms = static_cast<int64_t>(g.sms / 2);
    if (g.m >= 256 && g.n >= 256 && (g.sms <= 0 || tile_grid_count(g.m, g.n, 128, 128) > half_sms)) {
        return {CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_64x5, true};
    }
    if (g.m >= 128 && g.n >= 128 && (g.sms <= 0 || tile_grid_count(g.m, g.n, 128, 64) > half_sms)) {
        return {CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_64x6, true};
    }
    if (g.m >= 128 && (g.sms <= 0 || tile_grid_count(g.m, g.n, 64, 64) >= half_sms)) {
        return {CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_128x5, true};
    }
    return {};
}

struct Descs {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t w = nullptr;
    cublasLtMatrixLayout_t x = nullptr;
    cublasLtMatrixLayout_t y = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    Descs() = default;
    Descs(const Descs&) = delete;
    Descs& operator=(const Descs&) = delete;

    Descs(Descs&& o) noexcept
        : op(std::exchange(o.op, nullptr)),
          w(std::exchange(o.w, nullptr)),
          x(std::exchange(o.x, nullptr)),
          y(std::exchange(o.y, nullptr)),
          pref(std::exchange(o.pref, nullptr)) {}

    Descs& operator=(Descs&& o) noexcept {
        if (this != &o) {
            reset();
            op = std::exchange(o.op, nullptr);
            w = std::exchange(o.w, nullptr);
            x = std::exchange(o.x, nullptr);
            y = std::exchange(o.y, nullptr);
            pref = std::exchange(o.pref, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
        if (y != nullptr) cublasLtMatrixLayoutDestroy(y);
        if (x != nullptr) cublasLtMatrixLayoutDestroy(x);
        if (w != nullptr) cublasLtMatrixLayoutDestroy(w);
        if (op != nullptr) cublasLtMatmulDescDestroy(op);
        pref = nullptr;
        y = nullptr;
        x = nullptr;
        w = nullptr;
        op = nullptr;
    }

    ~Descs() { reset(); }
};

struct AlgoKey {
    int device = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int batches = 1;
    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    int64_t stride_x = 0;
    int64_t stride_y = 0;
    int ab_type = 0;
    int cd_type = 0;
    int compute = 0;
    uint32_t min_align_bytes = 0;
    std::size_t workspace_bytes = 0;
    bool trans_w = true;
    bool trans_x = false;
    bool has_bias = false;
    bool has_beta = false;
    bool strict_f32_reduction = false;
    bool fast_accum = false;
    bool want_pinned = false;

    bool operator==(const AlgoKey&) const = default;
};

struct AlgoKeyHash {
    std::size_t operator()(const AlgoKey& a) const noexcept {
        std::size_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix(static_cast<uint64_t>(a.device));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(a.m)) |
            (static_cast<uint64_t>(static_cast<uint32_t>(a.n)) << 32));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(a.k)) |
            (static_cast<uint64_t>(static_cast<uint32_t>(a.batches)) << 32));
        mix(static_cast<uint64_t>(a.ldw));
        mix(static_cast<uint64_t>(a.ldx));
        mix(static_cast<uint64_t>(a.ldy));
        mix(static_cast<uint64_t>(a.stride_x));
        mix(static_cast<uint64_t>(a.stride_y));
        mix((static_cast<uint64_t>(a.ab_type) << 16) | (static_cast<uint64_t>(a.cd_type) << 8) |
            static_cast<uint64_t>(a.compute));
        const uint64_t flags = (static_cast<uint64_t>(a.min_align_bytes) << 7) |
                               (static_cast<uint64_t>(a.trans_w) << 6) |
                               (static_cast<uint64_t>(a.trans_x) << 5) |
                               (static_cast<uint64_t>(a.has_bias) << 4) |
                               (static_cast<uint64_t>(a.has_beta) << 3) |
                               (static_cast<uint64_t>(a.strict_f32_reduction) << 2) |
                               (static_cast<uint64_t>(a.fast_accum) << 1) |
                               static_cast<uint64_t>(a.want_pinned);
        mix(flags);
        mix(static_cast<uint64_t>(a.workspace_bytes));
        return h;
    }
};

struct CachedAlgo {
    bool found = false;
    bool used_pinned = false;
    cublasLtMatmulAlgo_t algo{};
    Descs descs{};
};

bool try_pinned_algo(cublasLtHandle_t h, const Descs& d, cublasComputeType_t compute,
                     cudaDataType scale_type, cudaDataType ab_type, cudaDataType cd_type,
                     uint32_t tile, uint32_t stages, std::size_t ws_bytes,
                     cublasLtMatmulAlgo_t& out_algo) {
    if (cublasLtMatmulAlgoInit(h, compute, scale_type, ab_type, ab_type, cd_type, cd_type,
                               k_pinned_algo_id, &out_algo) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const uint32_t splitk = 1;
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
    const uint32_t swizzle = 0;
    const uint32_t custom = 0;
    if (cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                                             sizeof(tile)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages,
                                             sizeof(stages)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk,
                                             sizeof(splitk)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                             &reduction, sizeof(reduction)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                                             &swizzle, sizeof(swizzle)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom,
                                             sizeof(custom)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    cublasLtMatmulHeuristicResult_t check_res{};
    return cublasLtMatmulAlgoCheck(h, d.op, d.w, d.x, d.y, d.y, &out_algo, &check_res) ==
               CUBLAS_STATUS_SUCCESS &&
           check_res.workspaceSize <= ws_bytes;
}

bool qualifies_for_pinned(const Gemm& g) noexcept {
    if (g.gemm_path != gpu::PrefillGemmPath::pinned_algo) return false;
    if (!g.trans_w || g.trans_x || g.batches != 1 || g.bias != nullptr || g.beta != 0.0f) {
        return false;
    }
    if (g.k < k_pinned_min_k) return false;
    const bool is_bf16 =
        g.ab_type == CUDA_R_16BF && g.cd_type == CUDA_R_16BF && g.compute == CUBLAS_COMPUTE_32F;
    const bool is_int8 =
        g.ab_type == CUDA_R_8I && g.cd_type == CUDA_R_32I && g.compute == CUBLAS_COMPUTE_32I;
    const bool is_fp8 =
        g.ab_type == CUDA_R_8F_E4M3 &&
        (g.cd_type == CUDA_R_16BF || g.cd_type == CUDA_R_32F) &&
        g.compute == CUBLAS_COMPUTE_32F;
    if (!is_bf16 && !is_int8 && !is_fp8) return false;
    if (is_fp8) return g.m >= 128 && g.n >= 256;
    const int64_t tiles = static_cast<int64_t>((g.m + 127) / 128) * static_cast<int64_t>((g.n + 127) / 128);
    return g.sms <= 0 || tiles > static_cast<int64_t>(g.sms / 2);
}

void resolve_lds(const Gemm& g, int64_t& ldw, int64_t& ldx, int64_t& ldy) noexcept {
    const int w_rows = g.trans_w ? g.k : g.n;
    const int x_rows = g.trans_x ? g.m : g.k;
    ldw = g.ldw > 0 ? g.ldw : w_rows;
    ldx = g.ldx > 0 ? g.ldx : x_rows;
    ldy = g.ldy > 0 ? g.ldy : g.n;
}

void build_descs(const Gemm& g, Descs& d, int64_t ldw, int64_t ldx, int64_t ldy) {
    const cudaDataType scale_type = g.compute == CUBLAS_COMPUTE_32I ? CUDA_R_32I : CUDA_R_32F;
    check(cublasLtMatmulDescCreate(&d.op, g.compute, scale_type), "cublasLtMatmulDescCreate");
    const cublasOperation_t op_w = g.trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_x = g.trans_x ? CUBLAS_OP_T : CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_w, sizeof(op_w)), "TRANSA");
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_x, sizeof(op_x)), "TRANSB");
    if (g.ab_type == CUDA_R_8F_E4M3) {
        const int8_t fa = g.fast_accum ? 1 : 0;
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)),
              "FAST_ACCUM");
    }
    if (g.bias != nullptr) {
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)),
              "EPILOGUE");
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &g.cd_type,
                                             sizeof(g.cd_type)),
              "BIAS_DATA_TYPE");
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &g.bias, sizeof(g.bias)),
              "BIAS_POINTER");
    }

    auto make_layout = [&](cublasLtMatrixLayout_t* out, cudaDataType dtype, int rows, int cols, int64_t ld,
                           int64_t stride) {
        check(cublasLtMatrixLayoutCreate(out, dtype, rows, cols, ld), "cublasLtMatrixLayoutCreate");
        if (g.batches > 1) {
            check(cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &g.batches,
                                                   sizeof(g.batches)),
                  "BATCH_COUNT");
            check(cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                                                   sizeof(stride)),
                  "BATCH_OFFSET");
        }
    };

    const int w_rows = g.trans_w ? g.k : g.n;
    const int w_cols = g.trans_w ? g.n : g.k;
    const int x_rows = g.trans_x ? g.m : g.k;
    const int x_cols = g.trans_x ? g.k : g.m;

    make_layout(&d.w, g.ab_type, w_rows, w_cols, ldw, 0);
    make_layout(&d.x, g.ab_type, x_rows, x_cols, ldx, g.stride_x);
    make_layout(&d.y, g.cd_type, g.n, g.m, ldy, g.stride_y);
}

bool pick_fp8_tile_candidate(const cublasLtMatmulHeuristicResult_t* picks, int found,
                             std::size_t ws_bytes, cublasLtMatmulAlgo_t& out_algo) {
    for (int i = 0; i < found; ++i) {
        if (picks[i].workspaceSize > ws_bytes) continue;
        uint32_t tile = 0;
        uint32_t stages = 0;
        std::size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&picks[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                 &tile, sizeof(tile), &sz) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigGetAttribute(&picks[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                 &stages, sizeof(stages), &sz) !=
                CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        if (tile == CUBLASLT_MATMUL_TILE_128x128 && stages == CUBLASLT_MATMUL_STAGES_64x3) {
            out_algo = picks[i].algo;
            return true;
        }
    }
    return false;
}

CachedAlgo select_algo(const Gemm& g, Descs& d, std::size_t ws_bytes, bool want_pinned, int cc) {
    CachedAlgo entry{};
    if (want_pinned && g.ab_type == CUDA_R_16BF) {
        if (try_pinned_algo(handle(), d, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                            CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x5, ws_bytes,
                            entry.algo)) {
            entry.found = true;
            entry.used_pinned = true;
            return entry;
        }
        perf::state().prefill_gemm_pin.hit(false, "algo_check_rejected");
    } else if (want_pinned && g.ab_type == CUDA_R_8I) {
        uint32_t tile = CUBLASLT_MATMUL_TILE_128x128;
        uint32_t stages = CUBLASLT_MATMUL_STAGES_64x5;
        if (cc == 86) {
            const Int8Pin pin = pick_sm86_int8_pin(g);
            if (pin.valid) {
                tile = pin.tile;
                stages = pin.stages;
            }
        }
        if (try_pinned_algo(handle(), d, CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_32I,
                            tile, stages, ws_bytes, entry.algo)) {
            entry.found = true;
            entry.used_pinned = true;
            return entry;
        }
    }

    check(cublasLtMatmulPreferenceCreate(&d.pref), "cublasLtMatmulPreferenceCreate");
    if (ws_bytes > 0) {
        check(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &ws_bytes, sizeof(ws_bytes)),
              "PREF_WORKSPACE");
    }
    if (g.strict_f32_reduction) {
        const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        check(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                   &reduction, sizeof(reduction)),
              "PREF_REDUCTION");
    }
    if (g.min_align_bytes > 0) {
        for (const auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
            check(cublasLtMatmulPreferenceSetAttribute(d.pref, attr, &g.min_align_bytes,
                                                       sizeof(g.min_align_bytes)),
                  "PREF_ALIGNMENT");
        }
    }
    const bool scan_fp8 = want_pinned && g.ab_type == CUDA_R_8F_E4M3;
    const int req_count = scan_fp8 ? k_fp8_heuristic_candidates : 1;
    cublasLtMatmulHeuristicResult_t picks[k_fp8_heuristic_candidates]{};
    int found = 0;
    const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(handle(), d.op, d.w, d.x, d.y, d.y,
                                                             d.pref, req_count, picks, &found);
    entry.found = (st == CUBLAS_STATUS_SUCCESS && found > 0);
    if (entry.found) {
        if (scan_fp8 && pick_fp8_tile_candidate(picks, found, ws_bytes, entry.algo)) {
            entry.used_pinned = true;
        } else {
            entry.algo = picks[0].algo;
        }
    }
    return entry;
}

}  // namespace

void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLASLt ") + what + " failed with status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

cublasLtHandle_t handle() {
    struct SharedHandle {
        cublasLtHandle_t value = nullptr;
        SharedHandle() { check(cublasLtCreate(&value), "cublasLtCreate"); }
        ~SharedHandle() {
            if (value != nullptr) cublasLtDestroy(value);
        }
    };
    static const SharedHandle shared;
    return shared.value;
}

bool try_gemm(const Gemm& g, Stream stream) {
    if (g.m == 0 || g.n == 0 || g.k == 0) return true;
    if (g.m < 0 || g.n < 0 || g.k < 0 || g.batches <= 0) {
        throw std::invalid_argument("blas::try_gemm: negative dims or non-positive batches");
    }
    if (g.w == nullptr || g.x == nullptr || g.y == nullptr) {
        throw std::invalid_argument("blas::try_gemm: null matrix pointer");
    }

    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    resolve_lds(g, ldw, ldx, ldy);

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const int cc = device_cc(device);
    const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
    const bool want_pinned =
        qualifies_for_pinned(g) || (cc == 86 && pick_sm86_int8_pin(g).valid);
    const AlgoKey key{device,
                      g.m,
                      g.n,
                      g.k,
                      g.batches,
                      ldw,
                      ldx,
                      ldy,
                      g.stride_x,
                      g.stride_y,
                      static_cast<int>(g.ab_type),
                      static_cast<int>(g.cd_type),
                      static_cast<int>(g.compute),
                      g.min_align_bytes,
                      ws_bytes,
                      g.trans_w,
                      g.trans_x,
                      g.bias != nullptr,
                      g.beta != 0.0f,
                      g.strict_f32_reduction,
                      g.fast_accum,
                      want_pinned};

    thread_local std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;
    Descs transient_descs;
    auto it = algo_cache.find(key);
    if (it == algo_cache.end()) {
        Descs built;
        build_descs(g, built, ldw, ldx, ldy);
        CachedAlgo entry = select_algo(g, built, ws_bytes, want_pinned, cc);
        if (g.bias == nullptr && entry.found) {
            if (built.pref != nullptr) {
                cublasLtMatmulPreferenceDestroy(built.pref);
                built.pref = nullptr;
            }
            entry.descs = std::move(built);
        } else {
            transient_descs = std::move(built);
        }
        if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
        it = algo_cache.emplace(key, std::move(entry)).first;
    } else if (g.bias != nullptr && it->second.found) {
        build_descs(g, transient_descs, ldw, ldx, ldy);
    }

    const CachedAlgo& entry = it->second;
    if (!entry.found) return false;
    if (want_pinned && entry.used_pinned) perf::state().prefill_gemm_pin.hit(true);

    const Descs& d = g.bias == nullptr ? entry.descs : transient_descs;
    const int32_t alpha_i = static_cast<int32_t>(g.alpha);
    const int32_t beta_i = static_cast<int32_t>(g.beta);
    const void* alpha_ptr =
        g.compute == CUBLAS_COMPUTE_32I ? static_cast<const void*>(&alpha_i) : &g.alpha;
    const void* beta_ptr =
        g.compute == CUBLAS_COMPUTE_32I ? static_cast<const void*>(&beta_i) : &g.beta;

    check(cublasLtMatmul(handle(), d.op, alpha_ptr, g.w, d.w, g.x, d.x, beta_ptr, g.y, d.y, g.y,
                         d.y, &entry.algo, g.workspace, ws_bytes, stream),
          "cublasLtMatmul");
    return true;
}

void gemm(const Gemm& g, Stream stream) {
    if (!try_gemm(g, stream)) {
        throw std::runtime_error("blas::gemm: cuBLASLt has no algorithm for " + std::to_string(g.m) +
                                 " x " + std::to_string(g.n) + " x " + std::to_string(g.k));
    }
}

void bf16_gemm(const void* x, int ldx, const void* w, int ldw, void* y, int ldy, bool y_f32,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path, int sms) {
    gemm(Gemm{.w = w,
              .x = x,
              .y = y,
              .m = m,
              .n = n,
              .k = k,
              .ab_type = CUDA_R_16BF,
              .cd_type = y_f32 ? CUDA_R_32F : CUDA_R_16BF,
              .compute = CUBLAS_COMPUTE_32F,
              .ldw = ldw,
              .ldx = ldx,
              .ldy = ldy,
              .workspace = workspace,
              .workspace_bytes = workspace_bytes,
              .trans_w = true,
              .trans_x = false,
              .strict_f32_reduction = true,
              .gemm_path = path,
              .sms = sms},
         stream);
}

bool fp8_gemm(const void* x_fp8, int ldx, const void* w_fp8, int ldw, void* y, int ldy, bool y_f32,
              int m, int n, int k, bool fast_accum, void* workspace, std::size_t workspace_bytes,
              Stream stream, gpu::PrefillGemmPath path, int sms) {
    return try_gemm(Gemm{.w = w_fp8,
                         .x = x_fp8,
                         .y = y,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = CUDA_R_8F_E4M3,
                         .cd_type = y_f32 ? CUDA_R_32F : CUDA_R_16BF,
                         .compute = CUBLAS_COMPUTE_32F,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .trans_w = true,
                         .trans_x = false,
                         .fast_accum = fast_accum,
                         .gemm_path = path,
                         .sms = sms},
                    stream);
}

bool int8_gemm(const void* x_i8, int ldx, const void* w_i8, int ldw, int32_t* y_i32, int ldy,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path, int sms) {
    return try_gemm(Gemm{.w = w_i8,
                         .x = x_i8,
                         .y = y_i32,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = CUDA_R_8I,
                         .cd_type = CUDA_R_32I,
                         .compute = CUBLAS_COMPUTE_32I,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .trans_w = true,
                         .trans_x = false,
                         .gemm_path = path,
                         .sms = sms},
                    stream);
}

void f32_gemm(bool trans_x, bool trans_w, int m, int n, int k, float alpha, const float* x,
              int ldx, const float* w, int ldw, float beta, float* y, int ldy, bool use_tf32,
              void* workspace, std::size_t workspace_bytes, Stream stream) {
    gemm(Gemm{.w = w,
              .x = x,
              .y = y,
              .m = m,
              .n = n,
              .k = k,
              .ab_type = CUDA_R_32F,
              .cd_type = CUDA_R_32F,
              .compute = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
              .ldw = ldw,
              .ldx = ldx,
              .ldy = ldy,
              .alpha = alpha,
              .beta = beta,
              .workspace = workspace,
              .workspace_bytes = workspace_bytes,
              .trans_w = trans_w,
              .trans_x = trans_x},
         stream);
}

}  // namespace seppia::kernels::blas
