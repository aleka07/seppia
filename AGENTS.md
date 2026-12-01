# `seppia` Agent Instructions

## Coding Style & Performance Engineering

Before editing `src/`, `include/`, or `tests/`, follow both core engineering guides (plus [DESIGN.md](DESIGN.md) and [DESIGN-RULES.md](DESIGN-RULES.md)):
- **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, zero-stutter naming (`namespace = noun`, 1–2 word verb, units last, `k_...` constants), RAII GPU resources, three-tier assertions, and 3-category comment/unslop discipline.
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — runtime `[seppia:perf]` telemetry, static `perf_lint` CI rules, and Nsight Systems profiling.

## Performance Engineering & Verification Tools

Every PR touching `src/` or `include/` must pass CPU tests, verify runtime `[seppia:perf]` telemetry on GPU, and pass static perf-lint.

### 1. Static Perf-Lint (`scripts/perf_lint.py`)

```bash
# Inspect all known performance debt (exits 0)
python3 scripts/perf_lint.py --report

# Strict CI gate — fails (exit 1) on any NEW un-annotated violation
python3 scripts/perf_lint.py --strict

# Update baseline after fixing existing debt (target: 0 entries in seppia!)
python3 scripts/perf_lint.py --update-baseline
```

**Red flags (blocked by `--strict` unless justified with `// perf-lint: allow (<reason>)` or `// perf-lint-ok: <reason>`):**
- `cudaDeviceSynchronize()` anywhere in `src/`.
- Hot-loop `cudaStreamSynchronize()`, `cudaMalloc()`, or `cudaFree()` in `src/model/`, `src/kernels/`, `src/draft/`, `src/kv_tier/`, or `src/edit/`.
- Uncached `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/prefill/gemm.cpp` or `src/kernels/draft/gemm.cpp`.
- Uncached `std::getenv()` inside `src/model/`, `src/kernels/`, `src/draft/`, `src/kv_tier/`, `src/gpu/`, or `src/core/`.
- Mutable static `__device__` global mailboxes in `src/kernels/` (use caller-owned Arena workspace pointers instead).
- Unbounded `Pinned` / `cudaHostRegister` allocations without checking available host RAM.
- Unlogged fast-path fallbacks (graph bypass, non-fused path, pageable copy) without `perf::state().note(...)`.

### 2. Runtime Fast-Path Telemetry (`[seppia:perf]`)

Printed automatically to `stderr` at the end of every generation request:

```text
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.20/rnd prefill=0.040s decode=0.880s ttft=0.050s total=0.920s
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
