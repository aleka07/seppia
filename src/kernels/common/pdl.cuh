#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace seppia::kernels {

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
    pdl_launch_dependents();
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Opaque zero trip bound prevents ptxas from sinking independent weight LDGs past griddepcontrol.wait.
__device__ __forceinline__ void pdl_wait_fenced(uint32_t zero_opaque) {
#pragma unroll 1
    for (uint32_t i = 0; i <= zero_opaque; ++i) {
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

// Strips kernel-parameter __restrict__ provenance so loads are not lowered to read-only ld.global.nc.
template <class T>
__device__ __forceinline__ T* pdl_coherent(T* ptr) {
    asm("" : "+l"(ptr));
    return ptr;
}

__device__ __forceinline__ int pdl_load_settled(const int* ptr) {
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// Volatile memory-clobber loads prevent ptxas from hoisting dependent activation/state reads above pdl_wait.
__device__ __forceinline__ uint4 pdl_load_dep_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ int pdl_load_dep_i32(const int* ptr) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ int64_t pdl_load_dep_i64(const int64_t* ptr) {
    long long v;
    asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<int64_t>(v);
}

template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem_bytes,
                       cudaStream_t stream, bool enable_pdl, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    if (enable_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

}  // namespace seppia::kernels
