# Seppia C++20 / CUDA Coding Style

Seppia is a pure C++20/CUDA inference engine (`core/`, `gpu/`, `kernels/`, `kv_tier/`, `draft/`, `edit/`, `model/`, `engine/`, `text/`, `image/`, `serve/`, `cli/`).
This guide distills proven systems discipline from **TigerBeetle `TIGER_STYLE`** (explicit bounds, assertions, units), **Go / Rust / Abseil** (zero-stutter naming), and **FlashInfer / llama.cpp / vLLM** (RAII GPU resources, zero hot-loop stalls). Ported 1:1 from `tela`'s `docs/CODING_STYLE.md`.

---

## 1. Architecture, Headers & Control Flow

- **Flat, data-oriented structs.** Prefer plain value structs (`DeviceFacts`, `Slot`, `DenseWeight`, `ExpertWeight`, `Bump`) over class hierarchies. Zero virtual dispatch or RTTI on inference hot paths.
- **No wrapper classes, no `utils/` dumps.** Put shared helpers in the owning module (`core/host/`, `core/cuda/`, `kernels/common/{pdl,mma,convert,fp8x,l2}.cuh`, `kernels/dense/weight_tile.cuh`). Deduplicate before adding a second copy.
- **Keep `.h` NVCC-free.** Put host interfaces in `.h` (compiled by `g++`/`clang++`, tested in `cpu-tests`) and `__device__` / PTX templates in `.cuh` (included only by `.cu`).
- **Explicit bounds everywhere.** Every arena, ring, cache, KV tier, and loop carries an explicit byte or count bound (`Bump::limit`, `bytes_budget`, `max_ctx`, `k_max_*`). Zero unbounded host or VRAM allocations inside decode or prefill loops.
- **Short functions (~60 lines max).** Split by execution phase (validate → plan → launch), not arbitrary one-line wrappers.
- **Runtime hardware dispatch, device-only ISA guards.** Select kernels, tiles, and precision at runtime from `DeviceFacts` (`cc`, `sms`, `l2_bytes`, `smem_per_sm`, `vram_bytes`, `has_fp8`, `has_clusters`, `has_pdl`, `has_l2_evict_first`) — never `#ifdef` per GPU model in host code. `#if __CUDA_ARCH__ >= 890` is allowed **only** inside low-level `.cu`/`.cuh` PTX/intrinsic leaves to gate instructions an older SM cannot assemble.

## 2. Naming, Types & Units (Zero Stutter)

- **Namespace = noun, function = 1–2 word verb.** Never repeat the module or type name, never use vague verbs (`put`, `place`, `do_work`), and never write opaque booleans (`fast_lagged`).
- **Avoid `std::` / C collisions.** Keep 1-word verbs as methods (`heap.trim()`, `graph.launch()`) or sub-namespace-qualified calls (`arena::pack_slots()`, `kv::visit_bytes()`, `gpu::pick_profile()`). Never put bare `move`, `swap`, `copy`, `open`, `close`, or `free` in root namespace. `extern "C"` ABI symbols always keep the flat prefix (`seppia_*`).
- **Units last, descending significance (`TIGER_STYLE`).** Attach `_bytes`, `_ms`, `_rows`, `_elems`, `_mb`, `_tokens` when units are non-obvious, qualifiers last (`vram_bytes_max`, `step_ms`, `slot_stride_bytes`, `workspace_bytes`, `ctx_tokens_max`).
- **Signed dims, 64-bit byte math.** Use `int` for tensor dimensions, sequence positions, and loop indices (`rows`, `cols`, `heads`, `visit`); promote to `std::size_t` before multiplying for byte offsets (`std::size_t(rows) * cols * sizeof(T)`) to prevent 32-bit overflow on 512K-context KV caches or padded vocab tables.
- **Casing:** `PascalCase` types/enums, `snake_case` functions/variables/enum values, `member_` trailing underscore for private fields, `k_...` for `constexpr` constants.

```cpp
// BAD (real patterns to eliminate)
bool fast_lagged = false;                        // needs a comment to decode
Placement place(std::span<const Slot> slots);    // vague verb in root namespace
void ResidencyManagerEnsureVramBudget(size_t s); // Java stutter + unitless `s`

// GOOD (zero stutter, explicit units, self-documenting)
bool reuse_kv_stats = false;
Placement arena::pack_slots(std::span<const Slot> slots, std::size_t align_bytes = 256);
void kv_tier::evict_to_fit(std::size_t need_bytes);
```

## 3. CUDA & Hot-Loop Discipline

- **RAII owns every GPU resource.** Use `Heap`, `Arena`, `Bump`, `DeviceBuffer`, `PinnedHostBuffer`, `MappedHostBuffer`, `CudaGraph`, or local RAII cuBLASLt descriptor guards with deleted copy and explicit move. No paired raw `cudaMalloc` / `cudaFree` in engine or kernel code.
- **Zero stalls, pageable copies, or allocations in hot loops.** Never call `cudaDeviceSynchronize`, `cudaMalloc`, `cudaFree`, `std::vector` reallocations, pageable `cudaMemcpyAsync`, `std::map` lookups, or uncached `cublasLtMatmulAlgoGetHeuristic` per decode step or per prefill visit. Pass non-owning views (`std::span<const T>`, raw pointers + counts).
- **Zero mutable static `__device__` mailboxes.** Pass caller-owned Arena workspace pointers into kernels instead of global `__device__` scratch arrays.
- **Cache cuBLASLt plans.** Never recreate descriptors and re-query heuristics inside per-chunk prefill or drafter GEMMs:
  ```cpp
  // BAD (re-runs heuristic on every GEMM call)
  cublasLtMatmulAlgoGetHeuristic(blas_handle(), d.op, d.w, d.x, d.y, d.y, d.pref, 1, &pick, &found);

  // GOOD (keyed cache by {m, n, k, dtype, bias, batches}; O(1) lookup on hot path)
  const BlasPlan& plan = blas_plan_cache().get_or_build(g);
  check_blas(cublasLtMatmul(blas_handle(), plan.op, &alpha, g.w, plan.w, g.x, plan.x,
                            &g.beta, g.y, plan.y, g.y, plan.y, &plan.algo, g.workspace, g.workspace_bytes, stream),
             "cublasLtMatmul");
  ```
- **Check every CUDA call and kernel launch.** Wrap CUDA runtime APIs in `CUDA_CHECK(...)` and cuBLASLt calls in `check_blas(...)`. After `<<<...>>>` launches, call `CUDA_CHECK(cudaGetLastError())` — it is asynchronous (zero GPU sync) and catches invalid grid/SMEM configs immediately. Never swallow `cudaGetLastError()`.
- **Explicit `// perf-lint-ok:` guards.** `scripts/perf_lint.py --strict` enforces the sync/alloc/mailbox/getenv ban strictly on `src/` (`tests/` and `tools/` are exempt). Any unavoidable cold-path sync/alloc (VMM teardown, startup weight load, deliberate transient vision scratch release) must state why on the same line:
  ```cpp
  // BAD (unchecked sync, invisible to audit)
  cudaDeviceSynchronize();

  // GOOD (checked + auditable cold-path guard)
  CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: cold VMM teardown before cuMemUnmap
  ```
- **Zero silent fallbacks — emit `[seppia:perf]` once.** Every degraded path (CUDA graph bypass, L2 hint disabled, pageable copy, cuBLASLt fallback, KV park eviction) must emit one structured `[seppia:perf]` / `perf::state().note(...)` entry stating reason and impact. Latch per request (`bool` flag) or per process (`std::call_once`) so inner loops never spam stderr.
- **Pack scratch with `Arena` + `Bump`, not raw `cudaMalloc` lists:**
  ```cpp
  // BAD (120 separate cudaMalloc calls for decode buffers)
  CUDA_CHECK(cudaMalloc(&d_q_, std::size_t(m) * k_q_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_k_, std::size_t(m) * k_kv_dim * sizeof(float)));

  // GOOD (single RAII Arena + Bump::over layout, zero leaks, exact peak bytes)
  Bump b = Bump::over(arena_.at(0), arena_.capacity_bytes());
  d_q_ = b.alloc<float>(std::size_t(m) * k_q_dim);
  d_k_ = b.alloc<float>(std::size_t(m) * k_kv_dim);
  ```
- **Device kernel hygiene.** Mark non-aliasing pointers `__restrict__`, pass tile/head dims as `template <int ...>` constants, use vectorized loads (`float4`, `uint4`), and never use STL containers on device.

## 4. Safety, Assertions & Error Contract

- **Three-tier assertions (strict on host, zero overhead in release kernels):**
  1. **Compile-time (`static_assert`):** Struct sizes (`BlockNvfp4Ggml == 36`, ggml K-quant blocks), alignments, tile divisibility, and warp counts — host and device.
  2. **Host boundaries (always on):** Check non-null pointers, positive dims, alignment, file bounds (GGUF/Safetensors offsets), and non-overlapping workspaces *before* kernel launch (assert both expected positive range and negative boundary space). Costs nanoseconds on CPU, zero GPU registers.
  3. **Device hot loops:** **Zero** runtime `assert()` in Release `__global__`/`__device__` kernels (injects `__assertfail` branches, register spills, and occupancy drops). Gate device-side invariant traps strictly behind `#ifndef NDEBUG`.
- **Error propagation:**
  - Runtime / CUDA / I/O / invalid-input errors throw `std::runtime_error` (or `std::invalid_argument` for CLI/option validation); never throw from destructors (`noexcept`) or across `extern "C"`.
  - Corrupted internal engine invariants fail fast immediately — never proceed with dangling or overlapping device memory.
- **Test oracle discipline:** Derive numeric tolerances strictly from measured FP64/FP32 oracles and measured logit ties (never loosen bars to pass), and prove every new test once by breaking the code it guards.

## 5. Comments & Pre-Merge Unslop

- **Delete every comment that restates C++ or drifts from code.** Names and types explain *what*.
- **Keep ONLY three categories of comments (1–3 lines, verified against the code below):**
  1. **Mandatory hardware / PTX / compiler invariants:** Every `asm volatile`, PDL fenced wait (`pdl_wait_fenced` preventing ptxas sinking `LDG` below `ACQBULK`), MMA fragment lane map (`m16n8k16`/`m16n8k32`), SMEM bank-conflict swizzle, and `cp.async` pipeline depth **must** state the invariant and what breaks if removed:
     ```cpp
     // KEEP (pdl.cuh: opaque trip bound prevents ptxas from sinking weight LDGs past ACQBULK)
     for (int i = 0; i < zero_opaque; ++i) { ... }

     // KEEP (mma.cuh: MMA m16n8k16 fragment lane layout)
     // d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
     asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ...");
     ```
  2. **Non-obvious math or model contracts:** e.g., GGUF NVFP4 nibble order (`low=j, high=j+8` → `low=2i, high=2i+1`) and `ffn_gate_up_exps` even/odd row interleave, `inkling2_loop` 48-visit block-residual indices, or softcap BF16 rounding points.
  3. **Lint guards:** `// perf-lint-ok: <reason>`.
- **Pre-merge `unslop` checklist:** Before merging, audit your diff for: (1) stale/restating comments, (2) vague or stuttering names, (3) unchecked CUDA/cuBLAS calls or unguarded sync/allocs, (4) silent fallbacks missing `[seppia:perf]`, (5) duplicated kernel/host boilerplate, and (6) net LOC reduction where possible.
