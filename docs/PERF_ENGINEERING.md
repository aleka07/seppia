# Performance Engineering & Observability

`seppia` ships three lightweight tools (ported 1:1 from `tela`) so silent fast-path fallbacks, CUDA graph drops, GPU pipeline stalls, and pageable copy traps never go unnoticed:

1. **Runtime `[seppia:perf]` telemetry + NVTX3 ranges** — printed automatically on every generation request.
2. **Static `scripts/perf_lint.py`** — sub-second CI/local analyzer catching hot-path syncs, allocs, static device mailboxes, uncached cuBLASLt calls, and `std::getenv` leaks.
3. **1-command `scripts/profile_nsys.sh`** — NVIDIA Nsight Systems timeline capture + plain-English summary tables.

---

## 1. Runtime Fast-Path Telemetry (`[seppia:perf]`)

Every generation request writes one structured summary line to `stderr`:

```text
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.2/tok prefill=0.04s decode=0.88s ttft=0.05s total=0.92s
```

### Fields

| Field | Meaning |
|---|---|
| `decode_graph`, `spec_graph`, `l2_hints`, `prefill_gemm_pin`, `sliding_l2_split` | Fast-path gates: `ON`, `OFF(<reason>)`, or `N/A`. |
| `kv_format` | Active full-attention KV format (`bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`). |
| `reuse`, `reused`, `prefilled` | Prefix cache hit mode (`extend`, `checkpoint`, `parked`, `none`) and token counts. |
| `generated`, `accept` | Output tokens and average accepted tokens per speculative round. |
| `prefill`, `decode`, `ttft`, `total` | Wall-clock stage durations in seconds (lower is better). |

Whenever any fast-path gate unexpectedly drops to `OFF` or a fallback note fires, `seppia` emits a `[seppia:perf:warn]` line explaining why.

### Adding a New Fallback Hook

Include `"core/host/perf.h"` and add one line on the slow path (zero cost on the fast path):

```cpp
#include "core/host/perf.h"

seppia::perf::state().note("my_fallback_tag", "plain-English reason this slow path ran");
```

### NVTX3 Ranges

When `<nvtx3/nvToolsExt.h>` is present at build time (standard CUDA Toolkit, header-only), `seppia::perf::Range` automatically labels `prefill_chunk`, `decode_step`, `verify_graph`, `draft_advance`, `kv_park`, `kv_restore`, and `vision_encode` in Nsight Systems timelines with zero overhead when no profiler is attached.

---

## 2. Static Perf-Lint (`scripts/perf_lint.py`)

Stdlib-only Python static analyzer scanning `src/` and `include/` in < 0.2 s.

```bash
# List all findings with file:line (exits 0)
python3 scripts/perf_lint.py --report

# CI gate: fail (exit 1) on any NEW un-baselined, un-annotated violation
python3 scripts/perf_lint.py --strict

# Refresh baseline after fixing debt (target: 0 entries in seppia!)
python3 scripts/perf_lint.py --update-baseline
```

### Rules Checked

- `device-sync`: `cudaDeviceSynchronize()` anywhere in `src/`.
- `hot-path-sync-alloc`: `cudaStreamSynchronize()`, `cudaMalloc()`, or `cudaFree()` in runtime hot-path files (`src/model/`, `src/kernels/`, `src/draft/`, `src/kv_tier/`, `src/edit/`).
- `uncached-lt-heuristic`: `cublasLtMatmulAlgoGetHeuristic()` outside cached GEMM plan modules.
- `hot-getenv`: uncached `std::getenv()` below `src/cli/` and `src/engine/options.cpp`.
- `static-device-mailbox`: mutable static `__device__` global arrays in `src/kernels/` (must come from caller-owned Arena workspace).
- `unbounded-pin`: `Pinned` / `cudaHostRegister` without checking host memory budget.
- `silent-fallback`: unlogged fast-path bypasses without nearby `perf::state()`.

### Annotating Justified Exceptions

If a flagged line is genuinely required (for example, a one-time init sync or intentional transient vision workspace release), place a reason on the same line or the line directly above it:

```cpp
CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint: allow (final host download before return)
// or: // perf-lint-ok: transient vision scratch released between requests to save 850 MiB VRAM
```

GitHub Actions runs `python3 scripts/perf_lint.py --strict` automatically on every PR touching `src/` or `include/` via `.github/workflows/perf-lint.yml`.

---

## 3. 1-Command Nsight Systems Profiler (`scripts/profile_nsys.sh`)

Wraps any `seppia` command with `nsys profile` (`cuda,nvtx,osrt` + CUDA memory tracking) and prints summary tables for GPU kernels, H2D/D2H memory copy stalls, and NVTX stages:

```bash
# Install Nsight Systems CLI on Debian/Ubuntu if not present
sudo apt install nsight-systems-cli

# Profile a quick bench run (with DSpark drafter ON)
scripts/profile_nsys.sh -o /tmp/seppia_bench -- \
  ./build/seppia bench /path/to/Inkling-2-Mini --spec --tokens 128 --runs 1
```

### Reading the Output

1. **`nvtx_sum`** — Wall time spent in `prefill_chunk`, `verify_graph`, `draft_advance`, `kv_park`, `kv_restore`, and `vision_encode`.
2. **`cuda_gpu_kern_sum`** — Top GPU kernels by total time (`%`). Watch for cooperative-grid stalls, tail-wave GEMVs, or unfused fallback kernels climbing into the top 10.
3. **`cuda_gpu_mem_time_sum`** — Host↔Device copy stalls (`HtoD`, `DtoH`). Unexpected transfers during decode point to pageable RAM copies or missing pinned staging.
4. Open `<output>.nsys-rep` in the Nsight Systems GUI to inspect GPU idle bubbles visually.
