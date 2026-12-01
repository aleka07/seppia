# Seppia · GPU Profiling & 3-Round Optimization Roadmap

Executed strictly under `research-lab` rules once GPUs are free (zero overlapping file claims per round; every lever gated on BOTH RTX 3090 `sm_86` and RTX 4090 `sm_89` with L0 FP64 oracles, bit-lock hashes, L2 goldens, `perf_lint --strict`, `[seppia:perf]`, and `unslop` LOC audit before merge).

## Round 0 · Hardware Ceilings & Baseline Profile (Before Optimization)
- **Measurement student (`S0-01`)** on RTX 3090 (`sm_86`, 82 SMs, 6 MB L2) and RTX 4090 (`sm_89`, 128 SMs, 72 MB L2):
  1. Measure real device-to-device memory bandwidth (`GB/s`) and GEMM throughput (BF16 `4096³`/`8192³`, INT8, FP8 on 4090).
  2. Calibrate A/A noise spread (3 runs in one window; record SM clocks, power limit, temperature).
  3. Compute exact first-principles ceilings from Inkling-2-Mini tensor sizes (decode bytes/token with and without DSpark, prefill FLOPs/token, TTFT & startup floors, KV capacity per format at 24 GB) into `docs/ceilings.md`.
  4. Capture `nsys` stage timeline (`scripts/profile_nsys.sh`) + `ncu` kernel attribution for ported `seppia` baseline (confirming bit-exact parity with Round 5 `ingine` `c0ab4d2` + host-side speedups from our passive-mode unslop fixes).

## Round 1 · Decode Ceiling (4 Parallel Students, Zero File Overlap)
| Student | Exclusive File Claim | Target & First-Principles Lever |
|---|---|---|
| `S1-01` | `src/kernels/moe/up.cu`, `src/kernels/moe/down.cu` | Re-tile `moe::up` (82/128-SM 100% occupancy on 3090/4090, 0 register spills via `__launch_bounds__`), register-direct NVFP4/INT4 unpack straight into MMA fragments (no SMEM unpack roundtrip), fused K-tiled persistent `moe::down`, BF16-pipe MXFP8 on `sm_89` |
| `S1-02` | `src/kernels/dense/gates.cu`, `src/kernels/dense/router.cu` | Non-coop L2-resident warp-radix router & MMA forget/gain eliminating ~240 `cg::this_grid().sync()` barriers/token on `sm_86`/`sm_89` and unlocking CUDA 12.8 conditional `SWITCH` graph capture |
| `S1-03` | `src/kernels/dense/gemv.cu`, `src/kernels/dense/weight_tile.cuh`, `src/kernels/common/fp8x.cuh` | Tail-wave `SPLITK` tuning for 82/128 SMs, fast `sm_89` BF16-FMA FP8 convert, `llama.cpp`-style `Q8_1` + `__dp4a` fused `WeightTile` decode GEMV for GGUF `Q8_0`/`Q4_K`/`Q5_0`/`Q6_K` |
| `S1-04` | `src/kernels/common/l2.cuh`, `src/kernels/control/ops.cu`, `src/kernels/vision/vision.cu` | SASS-verify `L2::evict_first` on RTX 4090 (72 MB L2 residency for sliding KV + activations), CUDA 12.8 conditional `SWITCH` graph verify/accept, vectorized `vision.cu` |

## Round 2 · Attention, Long-Context & Residual (4 Parallel Students, Zero File Overlap)
| Student | Exclusive File Claim | Target & First-Principles Lever |
|---|---|---|
| `S2-01` | `src/kernels/attn/prefill.cu` | `cp.async` swizzled SMEM freeing 32 regs/thread + FlashDecoding split-KV prefill for long-context incremental prompts + RTX 4090 `sliding_l2_split` |
| `S2-02` | `src/kernels/attn/kv_codec.cuh`, `src/kernels/attn/decode_lb.cu`, `src/kernels/attn/prefill_lb.cu`, `src/kernels/attn/kv_turboquant.{cuh,cu}` | `movmatrix` P transpose (saves 9.2 KB SMEM + 2 syncs/block), FlashInfer-style split-K writethrough when `splits == 1`, 2-CTA/SM `M=1` `int8`/`fp4`, TurboQuant 3-bit + MMA-aligned QJL 1-bit residual KV codec |
| `S2-03` | `src/kernels/attn/decode_m1.cu`, `src/kernels/attn/decode_tc.cu` | Fast `sm_89` NaN-safe `expand_v`, FlashInfer SM-matched split-K (82/128 SMs) + writethrough for short/sliding contexts, vectorized pre-`sm_90` merge (`float4`/`uint2`), single-pass scaled PV MMA for `M > 1` |
| `S2-04` | `src/kernels/dense/mix.cu` | Break 1-SM bottleneck across 97 calls/token via multi-CTA channel-split `mix` for `NS >= 4` + hoist `inv_den` |

## Round 3 · Prefill MoE/Dense, Drafter, Head & Overlap Spec Loop (4 Parallel Students, Zero File Overlap)
| Student | Exclusive File Claim | Target & First-Principles Lever |
|---|---|---|
| `S3-01` | `src/kernels/moe/wgemm.cu`, `src/kernels/moe/route.cu` | Register `prmt` NVFP4 LUT (zero SMEM bank conflicts, frees 8 KB SMEM), fast MXFP8 decode, fused `moe_combine + static_conv + conv_state_update`, GGUF K-quant expert decode/prefill |
| `S3-02` | `src/kernels/draft/*`, `src/model/cuda/spec.cpp` | Fast INT8 `markov_logits`, `__constant__` RoPE `inv_freq`, fused radix top-1024, `movmatrix` draft attention, and SGLang/vLLM-style 1-round-ahead overlap (CPU `StreamParser`/SSE streaming of round `R-1` overlapped with GPU verify+advance of round `R`) |
| `S3-03` | `src/kernels/blas/blas.cpp`, `src/kernels/dense/rows.cu`, `src/kernels/dense/dequant.cu` | Pinned `sm_86`/`sm_89` cuBLASLt algos, native `sm_89` FP8 TC prefill (skipping `dequant_rows`), 1-warp-per-row `gate_apply`, fused `static_conv` |
| `S3-04` | `src/kernels/head/*` | `float4` scans (enabled by 16B-aligned `logits_stride_elems`), 16-bit monotonic softcap radix `top_k` (11→5 launches), fused greedy block-argmax |

## Post-Round-3 Integration & Competitor Benchmark Gate
- Full `llm-serving-bench v3.4` (drafter ON + bare-metal drafter OFF at 4K/32K/230K/500K, `>= 3` repeats with bootstrap 95% CIs, loop detector, peak VRAM) on both RTX 3090 and RTX 4090 against:
  - Baseline `ingine` `c0ab4d2`
  - `llama.cpp b12622+` on the **exact same GGUF files** (`Caveling-2-Mini-NVFP4.gguf`, `Q4_K_M`, `bartowski`, `unsloth`)
  - `vLLM` and `strata` at matched context windows.
