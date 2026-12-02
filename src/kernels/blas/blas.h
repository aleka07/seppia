#pragma once

#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::weights {
struct Dense;
}

namespace seppia::kernels::blas {

inline constexpr std::size_t k_default_workspace_bytes = std::size_t{32} << 20;

void check(cublasStatus_t status, const char* what);
cublasLtHandle_t handle();

struct Gemm {
    const void* w = nullptr;
    const void* x = nullptr;
    void* y = nullptr;
    const void* bias = nullptr;
    int m = 0;
    int n = 0;
    int k = 0;
    cudaDataType ab_type = CUDA_R_16BF;
    cudaDataType cd_type = CUDA_R_16BF;
    cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    int64_t stride_x = 0;
    int64_t stride_y = 0;
    int batches = 1;
    float alpha = 1.0f;
    float beta = 0.0f;
    uint32_t min_align_bytes = 0;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    bool trans_w = true;
    bool trans_x = false;
    bool strict_f32_reduction = false;
    bool fast_accum = false;
    gpu::PrefillGemmPath gemm_path = gpu::PrefillGemmPath::heuristic;
    int sms = 0;
};

bool try_gemm(const Gemm& g, Stream stream);
void gemm(const Gemm& g, Stream stream);

void bf16_gemm(const void* x, int ldx, const void* w, int ldw, void* y, int ldy, bool y_f32,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic, int sms = 0);

bool fp8_gemm(const void* x_fp8, int ldx, const void* w_fp8, int ldw, void* y, int ldy, bool y_f32,
              int m, int n, int k, bool fast_accum, void* workspace, std::size_t workspace_bytes,
              Stream stream, gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic,
              int sms = 0);

bool int8_gemm(const void* x_i8, int ldx, const void* w_i8, int ldw, int32_t* y_i32, int ldy,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic, int sms = 0);

void f32_gemm(bool trans_x, bool trans_w, int m, int n, int k, float alpha, const float* x,
              int ldx, const float* w, int ldw, float beta, float* y, int ldy, bool use_tf32,
              void* workspace, std::size_t workspace_bytes, Stream stream);

}  // namespace seppia::kernels::blas

namespace seppia::kernels::dense {

void quantize_act_fp8(const void* x_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                      Stream stream);

void quantize_act_int8(const void* x_bf16, int slots, int slot_rows, int slot_stride, int cols,
                       int8_t* out_i8, float* out_scales, Stream stream);

void scale_bf16_rows_cols(void* y_bf16, int ldy, const float* row_scales, const float* col_scales,
                          int rows, int cols, Stream stream);

void scale_wproj_bf16(void* proj_bf16, int ldy, const float* row_scales, int row_stride,
                      const float* col_scales, int rows, int cols, Stream stream);

void scale_i32_to_bf16(const int32_t* src_i32, int src_ld, void* dst_bf16, int dst_ld,
                       const float* row_scales, const float* col_scales, int rows, int cols,
                       Stream stream);

void unpack_int8_rows(const weights::Dense& w, int8_t* out_i8, int pad_rows, Stream stream);

void unpack_int8_to_fp8(const weights::Dense& w, void* out_fp8, Stream stream);

}  // namespace seppia::kernels::dense
