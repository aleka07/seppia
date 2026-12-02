#include "kernels/blas/blas.h"

#include "core/cuda/check.h"
#include "core/host/perf.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace seppia::kernels::blas {
namespace {

inline constexpr std::size_t k_max_cached_algos = 1024;
inline constexpr int k_ada_pinned_algo_id = 21;
inline constexpr int k_ada_pinned_min_k = 1024;

struct Descs {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t w = nullptr;
    cublasLtMatrixLayout_t x = nullptr;
    cublasLtMatrixLayout_t y = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    Descs() = default;
    Descs(const Descs&) = delete;
    Descs& operator=(const Descs&) = delete;

    ~Descs() {
        if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
        if (y != nullptr) cublasLtMatrixLayoutDestroy(y);
        if (x != nullptr) cublasLtMatrixLayoutDestroy(x);
        if (w != nullptr) cublasLtMatrixLayoutDestroy(w);
        if (op != nullptr) cublasLtMatmulDescDestroy(op);
    }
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
        const uint64_t flags = (static_cast<uint64_t>(a.min_align_bytes) << 6) |
                               (static_cast<uint64_t>(a.trans_w) << 5) |
                               (static_cast<uint64_t>(a.trans_x) << 4) |
                               (static_cast<uint64_t>(a.has_bias) << 3) |
                               (static_cast<uint64_t>(a.has_beta) << 2) |
                               (static_cast<uint64_t>(a.strict_f32_reduction) << 1) |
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
};

bool try_pinned_bf16_algo(cublasLtHandle_t h, const Descs& d, std::size_t ws_bytes,
                          cublasLtMatmulAlgo_t& out_algo) {
    if (cublasLtMatmulAlgoInit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                               CUDA_R_16BF, CUDA_R_16BF, k_ada_pinned_algo_id, &out_algo) !=
        CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const uint32_t tile = CUBLASLT_MATMUL_TILE_128x128;
    const uint32_t stages = CUBLASLT_MATMUL_STAGES_32x5;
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
    if (g.ab_type != CUDA_R_16BF || g.cd_type != CUDA_R_16BF || g.compute != CUBLAS_COMPUTE_32F) {
        return false;
    }
    if (!g.trans_w || g.trans_x || g.batches != 1 || g.bias != nullptr || g.beta != 0.0f) {
        return false;
    }
    if (g.k < k_ada_pinned_min_k) return false;
    const int64_t tiles = static_cast<int64_t>((g.m + 127) / 128) * static_cast<int64_t>((g.n + 127) / 128);
    return g.sms <= 0 || tiles > static_cast<int64_t>(g.sms / 2);
}

void build_descs(const Gemm& g, Descs& d, int64_t& ldw, int64_t& ldx, int64_t& ldy) {
    check(cublasLtMatmulDescCreate(&d.op, g.compute, CUDA_R_32F), "cublasLtMatmulDescCreate");
    const cublasOperation_t op_w = g.trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_x = g.trans_x ? CUBLAS_OP_T : CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_w, sizeof(op_w)), "TRANSA");
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_x, sizeof(op_x)), "TRANSB");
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
    ldw = g.ldw > 0 ? g.ldw : w_rows;
    ldx = g.ldx > 0 ? g.ldx : x_rows;
    ldy = g.ldy > 0 ? g.ldy : g.n;

    make_layout(&d.w, g.ab_type, w_rows, w_cols, ldw, 0);
    make_layout(&d.x, g.ab_type, x_rows, x_cols, ldx, g.stride_x);
    make_layout(&d.y, g.cd_type, g.n, g.m, ldy, g.stride_y);
}

CachedAlgo select_algo(const Gemm& g, Descs& d, std::size_t ws_bytes, bool want_pinned) {
    CachedAlgo entry{};
    if (want_pinned) {
        if (try_pinned_bf16_algo(handle(), d, ws_bytes, entry.algo)) {
            entry.found = true;
            entry.used_pinned = true;
            return entry;
        }
        perf::state().prefill_gemm_pin.hit(false, "algo_check_rejected");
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
    cublasLtMatmulHeuristicResult_t pick{};
    int found = 0;
    const cublasStatus_t st =
        cublasLtMatmulAlgoGetHeuristic(handle(), d.op, d.w, d.x, d.y, d.y, d.pref, 1, &pick, &found);
    entry.found = (st == CUBLAS_STATUS_SUCCESS && found > 0);
    if (entry.found) entry.algo = pick.algo;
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

    Descs d;
    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    build_descs(g, d, ldw, ldx, ldy);

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
    const bool want_pinned = qualifies_for_pinned(g);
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
                      want_pinned};

    thread_local std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;
    CachedAlgo entry{};
    if (const auto it = algo_cache.find(key); it != algo_cache.end()) {
        entry = it->second;
    } else {
        entry = select_algo(g, d, ws_bytes, want_pinned);
        if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
        algo_cache.emplace(key, entry);
    }
    if (!entry.found) return false;
    if (want_pinned && entry.used_pinned) perf::state().prefill_gemm_pin.hit(true);

    check(cublasLtMatmul(handle(), d.op, &g.alpha, g.w, d.w, g.x, d.x, &g.beta, g.y, d.y, g.y, d.y,
                         &entry.algo, g.workspace, ws_bytes, stream),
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
