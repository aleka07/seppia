# Seppia · C++ / CUDA design rules

Goal: simple, auditable, semantically meaningful code with as little overhead as possible. Concrete code everywhere,
plus six clean seams and one public engine boundary. Modeled on `tela` (`DESIGN-RULES.md`) and `unslop`.

## 1. Structure
- Every folder and file has one job, stated in one line. Calls go one way:
  `cli → serve → engine → model → {gpu, kv_tier, draft, edit} → kernels → core`. No cycles.
- `src/text` and `src/image` are CUDA-free libraries called by `engine` and `serve` (never by `model` or `kernels`).
- `src/core/host` knows nothing about Inkling-2-Mini (container parsers are model-agnostic; Inkling name maps live in `src/model/`).
- A file reads top to bottom: types and options first, then small functions in call order, then the public entry point.
- Split a file only when it does two separate jobs, never just to make it shorter.
- Sources and tests are discovered by CMake glob (`CONFIGURE_DEPENDS`); adding a variant or test never edits `CMakeLists.txt`.

## 2. Public Boundary & Six Seams (the only abstractions allowed)
- All public headers live in `include/seppia/` and MUST compile on pure CPU with `-Wall -Wextra -Werror` and zero CUDA headers.
- Shared leaf vocabulary (`StreamHandle`, `DeviceSpan`, `ConstDeviceSpan`, model constants) lives in `include/seppia/types.h` so seams never include each other needlessly.
- Public runtime boundary: `include/seppia/engine.h` (`Engine`, `EngineOptions`, `LiveStats`, `open_engine()`).
- The six seams (the only abstractions allowed without an explicit design revision):
  1. **GPU profile** (`include/seppia/gpu_profile.h`) — `DeviceFacts`, pure `pick_profile()`, `is_supported()`, `fit_max_ctx()`.
  2. **KV format** (`include/seppia/kv_format.h`) — `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, TurboQuant/QJL.
  3. **KV storage tier** (`include/seppia/kv_tier.h`) — GPU VRAM → pinned host RAM parking → optional NVMe disk.
  4. **Drafter** (`include/seppia/drafter.h`) — `none`, `dspark`, `ngram` prompt-lookup.
  5. **Weight format & container** (`include/seppia/weight_format.h`) — Safetensors + GGUF v3, dense & expert quant formats, per-layer policy.
  6. **Activation edits** (`include/seppia/activation_edit.h`) — concrete move-only `ActivationEdits` for ablation and steering vectors.
- Adding a variant = one new file set + its test, with zero edits outside the seam. If a change leaks outside, fix the seam.
- No registries, factories, plugin loading, manager/service/handler classes, deep virtual hierarchies, or write-through layers.

## 3. Concrete everywhere else
- One model (`inkling2_loop`: Inkling-2-Mini / Caveling-2-Mini). Direct calls. No forwarding wrappers.
- No `utils` dumps: a helper lives in the file that uses it until a second file needs it.
- No duplicates: one constant, one enum name table, one `CUDA_CHECK`, one `bf16_to_f32`, one `align_up`, one `truthy`.
- No `std::getenv` below `src/cli/` and `src/engine/options.cpp`.

## 4. Names
- One word per concept across code, docs, logs, and flags (`prefill`, `decode`, `draft`, `verify`, `park`, `restore`, `quantize`, `dequantize`, `ablate`, `steer`, `max_ctx`).
- Functions are `verb` or `verb_noun` (two words normal, three the limit); types are nouns; booleans start with `is_` or `has_`.
- The file is the context: inside `kernels/dense/` nothing is prefixed `dense_`; inside `core/` nothing knows about Inkling.
- Enums instead of `bool + nullable pointer`. `std::optional` instead of sentinel values (`-1`, `0`, `""`). Return values instead of out-params where clean.
- One namespace (`seppia`) and one prefix (`SEPPIA_*`) everywhere.

## 5. Memory, streams, and CUDA graphs
- Engine-lifetime weights live in `Heap` (CUDA VMM, 2 MiB chunks); request/prefill scratch lives in `Arena` (`Slots` + `place()` or dual-pass `Bump::measure()`/`Bump::over()`).
- Allocate at start-up; **nothing heap-allocates, syncs, or issues pageable `cudaMemcpyAsync` in the decode loop**.
- Decode steps stay 100% CUDA-graph-capturable: GPU-resident step state (`pos`, `seq_len`, conditional switches), fixed `Heap`/`Arena` VAs, pre-cached cuBLASLt plans.
- Zero static `__device__` mutable global mailboxes: pass caller-owned workspace pointers from `Arena`.
- Every CUDA call goes through `CUDA_CHECK`; every kernel launch checks `cudaGetLastError()`.

## 6. Kernels and per-GPU paths
- Same math unless a change explicitly says otherwise; bit-exact against the reference build is the default gate.
- Per-GPU paths are picked at start-up from `DeviceFacts` in `seppia::pick_profile()`, never scattered across `generator.cpp`/`gemm.cpp`/kernels; when two GPUs disagree, keep both paths.
- Architecture-specific sources needing `sm_120a` live in `*_120a.cu` isolated object libraries.
- Every kernel has an FP64/FP32 CPU oracle test + bit-lock hash per `seppia::Precision`.

## 7. Comments & Coding Style
- Follow [docs/CODING_STYLE.md](docs/CODING_STYLE.md) (`TIGER_STYLE` bounds/units/assertions, zero-stutter `namespace = noun` + 1–2 word verb naming, `k_...` constants, RAII GPU resources).
- Delete every comment that restates C++ or drifts from code. Keep ONLY three verified categories (1–3 lines): (1) mandatory hardware/PTX/compiler invariants, (2) non-obvious math or model contracts, and (3) `// perf-lint-ok: <reason>` guards. No `[Agent]` prefix boilerplate, no benchmark numbers, and no lab IDs.

## 8. Tests & before merge
- Split `core_host` (100% CUDA-free) from `core_cuda` so CPU tests compile and pass without a GPU.
- Every test links only the library it tests (never over-link everything against `engine`).
- Prove each test by breaking the code it guards once. Tolerances come strictly from measured evidence.
- Before every merge: fresh `unslop` review reporting LOC before/after, CPU + GPU gates on every supported GPU (3090 + 4090). Bloat is a defect.
