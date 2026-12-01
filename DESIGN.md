# Seppia · Architecture & Design

**Seppia** is a standalone, zero-Python C++20/CUDA inference engine built from scratch for **Inkling-2-Mini** (and drop-in fine-tunes such as **Caveling-2-Mini**), single-stream, engineered to hit hardware ceilings on 24–32 GB NVIDIA GPUs (**RTX 3090 `sm_86`**, **RTX 4090 `sm_89`**, **RTX 5090 `sm_120a`**).

It loads both **Hugging Face Safetensors** directories and **community GGUF v3** files (`seppia serve MODEL`), serves an OpenAI-compatible HTTP/SSE API with a built-in sepia chat UI and live stats (`GET /`, `GET /v1/stats`), and enforces [docs/CODING_STYLE.md](docs/CODING_STYLE.md). All public symbols live in namespace `seppia`.

---

## 1. What Seppia Is

- **Model (`inkling2_loop`):** 24 physical layers executed as 48 logical visits (`0..5`, `6..17` × 3 passes with cross-pass message gates, `18..23`), `H = 2304`, 24 Q heads / 8 KV heads × `D = 128` (GQA 3:1), no RoPE (relative bias `d_rel = 16`, `rel_extent = 1024`, log scaling on full layers), 8 full-attention visits (`l ∈ {5, 11, 17, 23}`) + 40 sliding-window visits (`window = 1024`), 128 MoE experts top-8 (`I = 1152`), unpadded vocab `200,058` (`201,024` padded rows), optional DSpark 3-layer drafter (`gamma = 7`), optional 23-layer ViT vision tower (`40×40` px/token).
- **Workload:** single active stream + bounded FIFO queue; up to **512,000 tokens** on one 24 GB card (`INT8` dense + `k8v4` KV + DSpark + host-RAM conversation parking).
- **Design philosophy:** concrete everywhere except **six clean, CPU-compilable seams** (`include/seppia/*.h`) and one public runtime boundary (`include/seppia/engine.h`).

---

## 2. Module Map (Strictly One-Way Dependency DAG)

Calls go strictly downward. Each folder builds one static library via `seppia_library()` (globbed with `CONFIGURE_DEPENDS`; `*_120a.cu` isolated when `120` is enabled).

```text
src/cli       (one `seppia` binary: serve | bench | validate, ArgParser, locked ochre banner)
   │
src/serve     (HTTP/SSE server, OpenAI JSON protocol, embedded chat `/` + `GET /v1/stats`)
   │
src/engine    (EngineOptions, FIFO Scheduler, SeppiaEngine + FakeEngine, bench/validate drivers)
   ├── src/text     (CUDA-free BPE tokenizer, Jinja templates, O(1) StreamParser, pyjson, GGUF meta loader)
   ├── src/image    (CUDA-free PNG/JPEG/GIF/BMP/WebP decode, checkerboard composite, box resize, pixel hash)
   │
src/model     (Inkling-2-Mini concrete runtime: name_map, weights, state, decoder, prefill, spec, vision)
   ├── src/gpu      (Seam 1: device.cu read_device(), pure pick_profile(), is_supported(), fit_max_ctx())
   ├── src/kv_tier  (Seam 3: HostRamTier <-> optional DiskTier spill chain)
   ├── src/draft    (Seam 4: DsparkDrafter + optional NgramDrafter)
   ├── src/edit     (Seam 6: ablation + steering safetensors loaders)
   │
src/kernels   (raw pointers + sizes + stream + Path; never allocate or sync; zero static __device__ mailboxes)
   ├── common/      (unified pdl.cuh, mma.cuh, convert.cuh, fp8x.cuh, l2.cuh)
   ├── attn/        (Seam 2: BF16/FP8 decode + ALL low-bit KV decode & prefill_attend codecs)
   ├── dense/       (Seam 5: WeightTile<Fmt> decode GEMV/proj/head + dequant_rows() for prefill + mix/gates/router)
   ├── moe/         (Seam 5: moe_up, moe_down, AND prefill grouped wgemm.cu for ALL expert formats)
   ├── prefill/     (cached cuBLASLt BF16 Gemm, BF16/FP8 FlashAttention, format-agnostic row ops)
   ├── draft/       (DSpark block, attention, markov, accept, fold)
   ├── head/        (vectorized argmax, top-k/top-p radix sampling, Gumbel-max)
   └── vision/      (ViT patchify, 2D RoPE, LayerNorm, GELU, tile merge)
   │
src/core
   ├── host/   (100% CUDA-free, model-agnostic: dtype, tensor, parse, log, math, os, safetensors, gguf v3, checkpoint)
   └── cuda/   (CUDA-only: check, Heap VMM, Arena + Slots/place, Bump, Pinned/Mapped host, CudaGraph, DeviceUploader)
```

| Folder | One-line job | May call |
|---|---|---|
| `src/core/host` | Model-agnostic CUDA-free types, parsing, logging, safetensors & GGUF v3 zero-copy readers | stdlib, `nlohmann/json` |
| `src/core/cuda` | VMM `Heap`, lifetime-packed `Arena`/`Bump`, pinned/mapped host buffers, `CudaGraph`, `DeviceUploader` | `core/host`, CUDA runtime/driver |
| `src/gpu` | `read_device()` (CUDA) + pure `pick_profile()`, `is_supported()`, `fit_max_ctx()` (CPU) | `core/cuda` (in `device.cu`), `core/host` |
| `src/text` | o200k byte-BPE tokenizer (transparent `string_view` lookup), Jinja templates, O(1) `StreamParser`, `pyjson` | `core/host`, `utf8proc`, `llama-jinja` |
| `src/image` | Image decode (`stb`/`libwebp`), alpha checkerboard, box-filter resize, content-hash token IDs | `core/host`, `stb`, `libwebp` |
| `src/kernels/*` | Pure GPU compute primitives with caller-owned workspaces and explicit `KernelPaths` | `core/cuda`, `cuBLASLt` |
| `src/kv_tier` | Park/restore/evict conversation KV + checkpoints across pinned host RAM and optional NVMe disk | `core/cuda` |
| `src/draft` | Speculative proposal & commit implementations (`DsparkDrafter`, `NgramDrafter`) | `core/cuda`, `kernels/draft`, `kernels/dense` |
| `src/edit` | Load & pack per-visit ablation and steering-vector device buffers | `core/cuda` |
| `src/model` | Inkling-2-Mini `name_map`, `nvfp4_reorder`, `Weights`, `State`, `Runtime`, `Decoder`, `Prefiller`, `SpecLoop`, `VisionEncoder` | `core/cuda`, `gpu`, `kv_tier`, `draft`, `edit`, `kernels/*` |
| `src/engine` | Single `EngineOptions`, FIFO `Scheduler`, `SeppiaEngine`, `FakeEngine`, `bench`/`validate` helpers | `model`, `text`, `image`, `gpu` |
| `src/serve` | HTTP/SSE transport, OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, `/v1/stats`, embedded chat `/` | `engine`, `text`, `image`, `httplib` |
| `src/cli` | Unified `seppia` entrypoint (`serve`, `bench`, `validate`), `ArgParser`, startup ochre banner | `serve`, `engine` |

---

## 3. Life of a Request

1. **HTTP / CLI (`src/serve/`):** `POST /v1/chat/completions` validates OpenAI JSON, decodes any base64 `data:` images (`src/image/`), renders Jinja template via `ChatFormat` (4-entry incremental render cache; loads tokenizer from `tokenizer.json` or embedded GGUF `tokenizer.ggml.*` metadata), replaces `<|unused_200054|>` with negative content-hash image token IDs, and **moves** `prompt_ids` into a `Job`.
2. **Scheduler (`src/engine/`):** Enqueues `Job` into bounded FIFO (`active + waiting <= 1 + max_queue`, else HTTP `503 Retry-After: 1`). Single worker thread runs one `Job` at a time and checks lock-free cancellation between token batches.
3. **Prefix Reuse & KV Tiering (`src/model/generator.cpp` + `src/kv_tier/`):**
   - Priority order: (a) `Parked` (strictly longer match `>= min_tokens` in `KvTier` → park live, restore best), (b) `Extend` (live state is strict prefix), (c) `Checkpoint` (last post-prefill device checkpoint is prefix), (d) `None` (park live, reset).
4. **Chunked Prefill (`src/model/prefill.cpp`):** Processes remaining suffix in `prefill_chunk` slices. Encodes images entering the chunk (`VisionEncoder::encode`, transient VRAM released after chunk), overwrites `B0` rows, runs 48 visits (calling `dense::dequant_rows()` for non-BF16 dense weights, `moe::wgemm_*()` for routed experts, `attn::prefill_attend()` for low-bit KV or `prefill::attention()` for BF16/FP8 KV), writes KV caches + optional drafter taps, saves device checkpoint (in `Prefiller` idle scratch) and last logits.
5. **Decode / Speculative Loop (`src/model/runtime.cpp`, `src/model/spec.cpp`):**
   - **Plain (`DrafterKind::none`):** Pipelined width-1 CUDA graph double-buffered in mapped host RAM.
   - **Speculative (`dspark` / `ngram`):** Width `{2, 4, 8}` CUDA graphs with history + optional taps (`has_taps()`), conditional switch verify/accept graphs (`DraftMode::greedy_only` skips draft-logit rejection sampling), and drafter `draft()`/`advance()`. One host sync per round; zero heap allocs and zero pageable copies in the loop.
6. **Streaming Response (`src/serve/`):** Emitted tokens feed `StreamParser::feed(tok, deltas)` (O(1) pending-UTF-8 byte buffer) and stream SSE chunks, updating `LiveStats` for `GET /v1/stats`.

---

## 4. Memory Map

All engine-lifetime and decode-lifetime memory is allocated at start-up. **Zero allocations inside the decode loop.**

| Region | Owner | Backing Primitive | Lifetime | Notes |
|---|---|---|---|---|
| LLM Weights (`wproj`, `wo`, `experts`, `unembed`, norms, gates, router) | `Model::weights` | `Heap` (CUDA VMM, 2 MiB chunks) | Engine | Single VA range; sliced `unembed` quantization (72 MiB staging); `--embed-host` reads 883 MiB directly into `MappedHostBuffer` (no double copy) |
| Full-attention KV caches (8 visits: `k[8]`, `v[8]`, optional `aux[8]`) + 40 sliding rings + 48 conv states | `Model::state` | `Heap` (VMM) | Engine | Sized from `CtxLimit` (`fixed` or `auto_fit` via `fit_max_ctx()` after weights + graphs + warm-up peak) |
| Decode width buffers (`M ∈ {1, 2, 4, 8}`) + kernel workspaces | `Runtime` | `Arena` (1 carved allocation) | Engine | Replaces 120+ individual `cudaMalloc`s and all ~2.4 MB of static `__device__` mailboxes |
| Prefill scratch + prompt device checkpoint + drafter commit scratch | `Prefiller` | `Heap` + `Arena` (`Slots`/`place()`) | Engine | Visit-lifetime aliasing; front idle scratch hosts ~300 MB prompt checkpoint + 36 MB drafter commit scratch |
| DSpark Drafter weights & context rings | `DsparkDrafter` | `Heap` + `MappedHostBuffer` (`markov_w1`) | Engine | Shares `embed`/`embed_norm`/`unembed` via `row_map`; preallocated pinned staging for `note_prompt()` |
| Activation edits (ablation + steering) | `ActivationEdits` | Single packed device buffer | Engine | Zero VRAM when inactive |
| Vision tower weights + per-image workspace | `VisionEncoder` | `Heap` (609 MiB) + transient `DeviceBuffer` | Engine / per-image | Transient scratch (up to 850 MiB) released on return |
| Parked conversations (host RAM + optional NVMe disk) | `KvTier` | `PinnedHostBuffer` (2 MiB hugepages) + optional NVMe files | Engine / persistent | Auto host budget `min(max(2×full, min(RAM/4, 32 GiB)), RAM/2)`; auto disk budget `min(free/2, max(8×full, 64 GiB))` |
| CUDA thread stack | `Runtime` | `cudaDeviceSetLimit(cudaLimitStackSize, 0)` | Engine | Saves ~123 MiB idle stack reservation on 3090/4090 |

---

## 5. The Six Seams

Every seam is one CPU-compilable header in `include/seppia/`. Zero registries, factories, or dynamic plugins; all choices resolve once at start-up.

### 5.1 GPU Profile (`include/seppia/gpu_profile.h`)
- **Contract:** `DeviceFacts` (incl. `has_fp8`, `has_clusters`, `has_pdl`, `has_l2_evict_first`), `KernelPaths` + `KernelPathOverrides`, `Precision`, `ProfileOverrides`, `Profile`, `read_device()` (in `src/gpu/device.cu`), pure `pick_profile()`, `is_supported()`, `fit_max_ctx()`.
- **Support rule:** `is_supported(KvFormat, facts)` checks `!kv_spec(fmt).is_hw_fp8_required || facts.has_fp8` (note: `KvFormat::fp8` runs on `sm_86` via exact software E4M3 decode, while `pick_profile()` defaults `none` to `fp8` on `has_fp8` and `int8` below); `is_supported(DenseFormat/ExpertFormat, facts)` returns `true` for all formats. Adding a new KV or weight format therefore requires **0 edits in `src/gpu/`**.
- **Serving profiles:** `3090` (`sm_86`, 24 GB) & `4090` (`sm_89`, 24 GB): `int8` dense, `k8v4` KV, `CtxMode::auto_fit` (cap `512,000`), `prefill_chunk = 2048`, `DrafterKind::dspark`, `is_embed_host = true`, `has_vision = false`. `5090` (`sm_120a`, 32 GB): `fp8` dense, `fp8` KV, `CtxMode::fixed` (`262,144`, tested default), `prefill_chunk = 3072`, `DrafterKind::dspark`, `is_embed_host = false`, `has_vision = true`. `none`: `bf16` dense, `sm >= 89 ? fp8 : int8` KV, `65,536` ctx, `has_vision = true`.

### 5.2 KV Format (`include/seppia/kv_format.h`)
- **Contract:** `KvFormat` + `kv_format_names[]`, `KvFormatSpec` (`is_low_bit`, `has_rotation`, `is_fp8_hw`, `block_positions`, `k_block_bytes`, `v_block_bytes`, `aux_block_bytes`), `kv_spec()`, `kv_k_bytes()`, `kv_v_bytes()`, `kv_aux_bytes()`, `kv_visit_bytes()`, `kv_total_bytes()`, `KvCacheView` (`k[8]`, `v[8]`, `aux[8]`).
- **Ownership rule (critical):** **ALL low-bit KV readers — BOTH decode (`attn_decode_lb`) AND prefill (`prefill_attend`) AND packing (`pack_rows`) — live inside `src/kernels/attn/`** and dispatch through `src/kernels/attn/dispatch.cu`. `src/kernels/prefill/attention.cu` handles BF16/FP8 only and is NEVER edited for a new low-bit KV format.
- **Internal codec contract (`src/kernels/attn/kv_codec.cuh`):** Each low-bit format defines a `Codec` struct with:
  - `static constexpr size_t K_BLK_BYTES, V_BLK_BYTES, AUX_BLK_BYTES;`
  - `__device__ static void pack_k(const float* k_rot_128, int pos_in_blk, void* k_blk, void* aux_blk);`
  - `__device__ static void pack_v(const float* v_rot_128, int pos_in_blk, void* v_blk);`
  - `__device__ static void load_k_frag(const void* k_blk, int k_tile, uint32_t (&b_frag)[2], float& k_scale);`
  - `__device__ static float k_aux_score(const void* aux_blk, const float* q_rot_128, int pos_in_blk);` (returns `0.f` when `AUX_BLK_BYTES == 0`; computes 1-bit QJL sign residual inner product when non-zero)
  - `__device__ static void load_v_frag(const void* v_blk, int d_tile, uint32_t (&b_frag)[2]);`
- **State & KvTier layout:** `State` allocates separate `k[8]`, `v[8]`, and (when `aux_block_bytes > 0`) `aux[8]` buffers sized via `kv_{k,v,aux}_bytes(fmt, max_ctx)`. `KvTier` receives separate `ConstDeviceSpan`/`DeviceSpan` entries for each non-null `k[i]`, `v[i]`, `aux[i]` automatically.
- **Add a new format (e.g. TurboQuant `tq3` / `tq3_qjl`):** Edit `include/seppia/kv_format.h` (enum + `kv_spec()`), add `src/kernels/attn/kv_turboquant.{cuh,cu}`, register in `src/kernels/attn/dispatch.cu`, add `tests/l0/kernels_kv_turboquant.cpp`. **0 files outside Seam 2.**

### 5.3 KV Storage Tier (`include/seppia/kv_tier.h`)
- **Contract:** `KvTier` (`kind`, `find_best_prefix`, `get_meta`, `park`, `restore`, `park_bytes`, `restore_bytes`, `remove`, `clear`, `stats`), `ParkSnapshot` / `RestoreSnapshot`, `TierFingerprint`, `TierSettings` (`HostBudgetMode`, `host_mb`, `disk_dir`, `disk_mb`, `min_tokens`), `make_kv_tier()`.
- **Today:** `HostRamTier` (`src/kv_tier/host_tier.{h,cpp}`): 2 MiB hugepage pinned arena, first-fit gap allocator, LRU eviction, optional `std::unique_ptr<KvTier> spill_tier` constructor argument (flushes evicted/shutdown entries via `park_bytes()`).
- **Add NVMe disk tier:** Add `src/kv_tier/disk_tier.{h,cpp}` (manifest scan filtered by `TierFingerprint`, `O_DIRECT`/`pread`/`pwrite`, auto budget `min(free/2, max(8*full, 64 GiB))` when `disk_mb == nullopt`), wire in `src/kv_tier/make_tier.cpp`, add `tests/cpu/kv_tier_disk.cpp`. **0 files outside Seam 3.**

### 5.4 Drafter (`include/seppia/drafter.h`)
- **Contract:** `DrafterKind` (`none`, `dspark`, `ngram`), `DraftMode` (`distribution`, `greedy_only`), `DrafterSettings`, `DraftProposal`, `Drafter` interface (`has_taps`, `max_draft`, `context_length`, `reset`, `note_prompt`, `draft` → `DraftProposal`, `advance` → `DraftProposal`, `save_checkpoint`, `restore_checkpoint`, `checkpoint_read_regions`, `checkpoint_write_regions`, `context_tokens`, `adopt_checkpoint`), and `make_drafter(...)` (in `src/draft/make_drafter.cpp`).
- **Today:** `DsparkDrafter` (`src/draft/dspark.{h,cpp}`) and `none`. CLI already wires `--drafter`, `--ngram-min`, `--ngram-max` into `EngineOptions`.
- **Add n-gram drafter:** Add `src/draft/ngram.{h,cpp}` (`has_taps() == false`, `DraftMode::greedy_only`, `confidences_dev = nullptr`, preallocated for `max_ctx`), add `case DrafterKind::ngram:` in `src/draft/make_drafter.cpp`, add `tests/cpu/draft_ngram.cpp`. **0 files outside Seam 4.**

### 5.5 Weight Format & Container (`include/seppia/weight_format.h`)
- **Contract:** `ContainerKind` (`safetensors`, `gguf`), `StorageType` (all FP/INT + ggml K/IQ/MXFP4/NVFP4 types), `DenseFormat`, `ExpertFormat`, `GateUpLayout` (`interleaved`, `split`), `LayerPolicyOverrides`, `WeightPolicy` (independent `dense[24]`, `w13_expert[24]`, `w2_expert[24]`, `head`, `embed`), `DenseWeight`, `ExpertWeight` (independent `w13_format` and `w2_format`).
- **Precedence:** (1) `Profile::precision.dense` fills all 24 layers + `head` (`embed` stays `bf16` unless GGUF/policy sets it); (2) `parse_layer_policy()` overrides specified layers/head/embed; (3) for heterogeneous GGUFs, each tensor's native ggml type is preserved (or re-ordered for NVFP4).
- **Ownership rule (critical):**
  - **ALL dense decode GEMVs AND `dequant_rows(const DenseWeight&, void* out_bf16, StreamHandle)` live in `src/kernels/dense/`.** `Prefiller` always calls `dense::dequant_rows()` for non-BF16 dense matrices — `src/kernels/prefill/` NEVER switches on `DenseFormat`.
  - **ALL MoE expert kernels — decode `moe_up`/`moe_down` AND prefill grouped `wgemm_gate_up`/`wgemm_down` — live in `src/kernels/moe/`.** `src/kernels/prefill/` NEVER switches on `ExpertFormat`.
  - **Model-agnostic containers** live in `src/core/host/` (`safetensors.{h,cpp}`, `gguf.{h,cpp}`, `checkpoint.{h,cpp}`); **Inkling-2-Mini schema, `inkling2_loop` validation, old `inkling2` rejection, tensor name map, and NVFP4 re-order** live in `src/model/{name_map,nvfp4_reorder,weights}.cpp`.
  - **Standalone GGUF tokenizer:** `src/text/` reads `tokenizer.ggml.{tokens,merges,token_type}` and `tokenizer.chat_template` directly from `core/host/gguf.h` whenever `model_path` is a `.gguf` file without adjacent `tokenizer.json`.
- **Internal `WeightTile<Fmt>` contract (`src/kernels/dense/weight_tile.cuh`):**
  - `static constexpr int BLOCK_K;` (1 for BF16/FP8/INT8, 32 for Q8_0/Q5_0/MXFP4, 128 for GPTQ INT4, 256 for Q4_K/Q6_K)
  - `__device__ static void load_bf16x2(const DenseWeight& w, int row, int k_col, uint32_t (&out_bf16x2)[4]);`
  - `__device__ static float dot8(const DenseWeight& w, int row, int k_col, const uint32_t (&x_bf16x2)[4]);`
- **GPTQ INT4 device convention (`DenseFormat::int4`, `desc_act == false`):** `quant_override_dir` holds safetensors with canonical Inkling keys (`layers.N.attn.wproj.{qweight,scales,qzeros}`, `layers.N.attn.wo.{qweight,scales,qzeros}`, optional `unembed.*` falling back to profile `head` if omitted). `weights.cpp` repacks GPTQ `[K/8, N]` int32 (AutoGPTQ v1 `z + 1` zero offset decoded at load) into row-major `data = uint32_t[rows, cols/8]`, `scales = half[rows, cols/group_size]`, optional `zeros = uint8_t[rows, cols/(2*group_size)]` (`group_size = 128`).
- **GGUF v3 & native NVFP4 device convention:**
  - Native NVFP4 experts (`ExpertFormat::nvfp4`, `GateUpLayout::interleaved`): `w13` `u8[128, 2304, 1152]` (low nibble = `2i`, high = `2i+1`; even row `2p` = gate, odd `2p+1` = up), `w13_scale` `e4m3[128, 2304, 144]`, `w13_factor` `f32[128]`; `w2` `u8[128, 2304, 576]`, `w2_scale` `e4m3[128, 2304, 72]`, `w2_factor` `f32[128]`.
  - GGUF NVFP4 (`ggml_type = 40`, 36 B / 64 vals = `uint8 d[4]` + `uint8 qs[32]`, sub-block byte `j` holds `low = j, high = j+8`, per-expert `<name>.scale` `f32[128]`, `ffn_gate_up_exps` split `[0..1151 | 1152..2303]`): `nvfp4_reorder` re-orders nibbles + interleaves rows into bit-identical native NVFP4 at load.
  - GGUF K-quant experts (`Q4_K`/`Q5_0`/`Q6_K`/`Q8_0`): stored natively with `GateUpLayout::split` (`w13_format` independent of `w2_format`, e.g. `w13=q4_k`, `w2=q5_0` or `q8_0`).
  - Quantized `embed` (`Q8_0`/`Q4_K`/`Q6_K`): dequantized per row on the fly in `dense::embed` (or host-side row dequant when `is_embed_host == true`).
- **Adding INT4 GPTQ, per-layer policy, or GGUF K-quants:** **0 files outside Seam 5.**

### 5.6 Activation Edits (`include/seppia/activation_edit.h`)
- **Contract:** Concrete move-only `ActivationEdits` (`kind`, `fingerprint_hash`, `attn[48]`, `mlp[48]`, `device_owner`), `VisitEdit` (`AblationKind`, `abl_dir`, `abl_det`, `abl_params`, `steer_vec`, `steer_alpha`), `EditSettings`, `load_edits()` (implemented in `src/edit/load_edits.cpp`).
- **On-disk `--steer FILE` schema (safetensors, matching `--ablation FILE`):**
  - Optional `attn_vecs` (`F32` or `BF16` `[48, 2304]`) + `attn_alpha` (`F32[48]`); optional `mlp_vecs` (`F32`/`BF16` `[48, 2304]`) + `mlp_alpha` (`F32[48]`). Any visit with `alpha == 0` has `steer_vec = nullptr` (zero runtime read). Effective multiplier is `file_alpha[v] * settings.steer_scale`; if all visits are inactive, `load_edits()` normalizes `kind = EditKind::none`.
- **Add a new edit loader:** Edit only `src/edit/`. **0 files outside Seam 6.**

---

## 6. What Stays Concrete (and Why)

- **One model (`inkling2_loop`):** geometry constants in `include/seppia/types.h` are `constexpr` so kernels specialize tile sizes, warp counts, and register layouts at compile time.
- **Direct calls inside `model/`:** `decoder.cpp`, `prefill.cpp`, `runtime.cpp`, and `spec.cpp` call kernel launchers directly with zero indirection.
- **Single compute stream (`cudaStream_t`):** one stream per `SeppiaEngine`; `KvTier` uses stream-ordered async DMA.

---

## 7. Glossary (One Word Everywhere)

| Term | Meaning |
|---|---|
| `visit` | One of the 48 logical layer executions (`0..5`, `6..17` × 3, `18..23`) |
| `prefill` | Processing prompt tokens in chunks (`prefill_chunk`) to populate KV caches and last logits |
| `decode` | Generating 1 token (plain) or `M ∈ {2,4,8}` verify tokens (speculative) inside a CUDA graph |
| `draft` / `verify` / `commit` | Proposing candidate tokens / verifying `M` tokens in one target step / committing accepted context |
| `checkpoint` | Fast device snapshot of sliding rings, conv states, drafter context, and last logits right after prefill |
| `park` / `restore` | Moving a displaced conversation's checkpoint + full KV `[0, n)` to `KvTier` (host RAM / disk) and back |
| `quantize` / `dequantize` | Encoding weights or KV into a low-bit format / decoding back to BF16/FP32 |
| `ablate` / `steer` | Projecting out a direction / adding `α·v` to a visit's attention or MLP write inside `mix` |
| `profile` | GPU-selected defaults (`auto`, `3090`, `4090`, `5090`, `none`) resolved by `pick_profile()` |
| `path` | Hardware-feature-named kernel implementation (`KernelPaths`) chosen from `DeviceFacts` |
| `precision` | Complete numerics class (`Precision`) keying bit-lock hashes and goldens |
| `max_ctx` | Maximum sequence length in tokens (resolved from `CtxLimit`) |

---

## 8. Testing & Verification Contract

| Tier | Folder / Command | Runs on | Gate |
|---|---|---|---|
| **CPU** | `tests/cpu/<target>_<name>.cpp` (`ctest -L cpu`) | **CPU only** (Mac / Linux, zero GPU) | `design_headers` (`-Wall -Wextra -Werror`), `core_gguf` (model-agnostic v3 parser), `model_name_map` (`inkling2_loop` validation + old `inkling2` rejection + name bijection), `model_nvfp4_reorder` (bit-exact NVFP4 + K-quant ref dequants), `core_safetensors`, `core_arena_place`, `gpu_profile` (pure `pick_profile` + `fit_max_ctx`), `kv_format_math`, `text_*`, `image_*`, `serve_scheduler`, `serve_stats_http` |
| **L0** | `tests/l0/kernels_<name>.cpp` (`ctest -L l0`) | GPU (<2 GB VRAM, synthetic) | Every kernel vs FP64 CPU oracle (`-fno-fast-math -ffp-contract=off`) + bit-lock hash per `Precision` |
| **L1** | `tests/l1/model_<name>.cpp` (`ctest -L l1`) | GPU + model weights | Teacher-forced layer/block/prefill/drafter/vision parity + **eager vs CUDA-graph bit-identity** |
| **L2** | `seppia validate` | GPU + model weights | Full-model golden KL/top-1 + greedy continuation + long-path gap check; tie margins only from measured evidence |
| **Perf-Lint** | `scripts/perf_lint.py` | CPU (CI) | Static check banning decode-loop allocs/syncs/pageable copies/static `__device__` mailboxes |

See `docs/roadmap.md` for the multi-round GPU optimization plan.
