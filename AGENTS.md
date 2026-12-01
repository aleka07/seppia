# `seppia` Agent Instructions

## Coding Style & Performance Engineering

Before editing `src/`, `include/`, or `tests/`, follow both core engineering guides (plus [DESIGN.md](DESIGN.md)):
- **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, zero-stutter naming (`namespace = noun`, 1–2 word verb, units last, `k_...` constants), RAII GPU resources, three-tier assertions, and 3-category comment/unslop discipline.
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — runtime `[seppia:perf]` telemetry, static `perf_lint` CI rules, and Nsight Systems profiling.

## Performance Engineering & Verification Tools

Every PR touching `src/` or `include/` must pass CPU tests, verify runtime `[seppia:perf]` telemetry on GPU, and pass static perf-lint.

### 1. Static Perf-Lint (`scripts/perf_lint.py`)

```bash
# CI gate (default & --strict) — fails (exit 1) on ANY violation (zero baseline, zero exemptions)
python3 scripts/perf_lint.py

# Full breakdown by rule and file (exits 0)
python3 scripts/perf_lint.py --report
```

**Red flags (blocked unless refactored into `core/cuda` semantic helpers; reserve `// perf-lint-ok:` strictly for irreducible raw `cudaDeviceSynchronize` barriers):**
- `cudaDeviceSynchronize()` anywhere in `src/` or `include/`.
- Hot-loop `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, or `cudaMallocManaged()` in `src/model/`, `src/kernels/`, `src/draft/`, `src/tier/`, `src/edit/`, or `src/engine/cuda/`.
- Uncached `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp`.
- Uncached `getenv()` / `std::getenv()` anywhere in `src/` or `include/` outside `src/cli/` and `src/engine/host/options.cpp`.
- Mutable `__device__` global mailboxes (`static __device__`, `__device__ static`, or anonymous-namespace `__device__` arrays) in `src/kernels/` (use caller-owned Arena workspace pointers instead).
- Unbounded `PinnedHost` / `MappedHost` / `cudaHostRegister` / `cudaHostAlloc` / `cudaMallocHost` allocations without checking `ram_available_bytes` / `ram_total_bytes` / `budget`.

**Review requirement (enforced by runtime `[seppia:perf]` + code review):**
- Never add silent fast-path fallbacks (graph bypass, non-fused path, pageable copy) without `perf::state().note(...)`.

### 2. Runtime Fast-Path Telemetry (`[seppia:perf]`)

Printed automatically to `stderr` at the end of every generation request:

```text
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.20/rnd prefill=0.040s decode=0.880s ttft=0.050s total=0.920s
```

**Red flags to investigate immediately:**
- `decode_graph=OFF(<reason>)` or `spec_graph=OFF(<reason>)` — decode fell out of CUDA Graph replay into eager kernel launches.
- `l2_hints=OFF(<reason>)` on CUDA 12.4+ / `sm_86+` where L2 evict-first is supported.
- Unexpected `reuse=none` on a multi-turn conversation that should hit `extend`, `checkpoint`, or `parked`.
- Any `[seppia:perf:warn]` line (including `perf::state().note(...)` fallback alerts such as `pageable_h2d`, `uncached_lt`, or `dequant_fallback`).

### 3. 1-Command Nsight Systems Profiler (`scripts/profile_nsys.sh`)

```bash
./scripts/profile_nsys.sh -o /tmp/seppia_profile -- \
  ./build/seppia bench /path/to/Inkling-2-Mini --spec --tokens 128 --runs 1
```

**Red flags in `nsys stats` / GUI timeline:**
- GPU idle gaps **> 50 us** inside decode or **> 5 ms** between prefill chunks (CPU sync stalls, pageable H2D/D2H copies, or `cudaStreamSynchronize` barriers).
- `nvtx_sum`: `decode_round` significantly larger than `verify_graph + draft_advance`, or unexpected spikes in `prefill_chunk` / `kv_restore`.
- `cuda_gpu_kern_sum`: naive/unfused fallback kernels or cooperative-grid stalls climbing into the top 10.
- `cuda_gpu_mem_time_sum`: large unexpected `Host-to-Device` or `Device-to-Host` copy stalls during decode steps.
