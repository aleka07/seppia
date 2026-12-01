# Seppia · GPU Profiling & 3-Round Optimization Roadmap

Executed strictly under `research-lab` rules once GPUs are free (zero overlapping file claims per round; every lever gated on BOTH RTX 3090 `sm_86` and RTX 4090 `sm_89` with L0 FP64 oracles, bit-lock hashes, L2 goldens, and `unslop` LOC audit before merge).

## Round 0 · Hardware Ceilings & Baseline Profile (Before Optimization)
- **Measurement student (`S0-01`)** on RTX 3090 and RTX 4090:
  1. Measure real device-to-device memory bandwidth (`GB/s`) and GEMM throughput (BF16 `4096³`/`8192³`, INT8, FP8 on 4090).
  2. Calibrate A/A noise spread (3 runs in one window; record SM clocks, power limit, temperature).
  3. Compute exact first-principles ceilings from Inkling-2-Mini tensor sizes (decode bytes/token with and without DSpark, prefill FLOPs/token, TTFT & startup floors, KV capacity per format at 24 GB) into `docs/ceilings.md`.
  4. Capture `nsys` stage timeline + `ncu` kernel attribution for ported `seppia` baseline (confirming bit-exact parity with Round 5 `ingine` `c0ab4d2` + host-side speedups from our passive-mode unslop fixes!).

## Round 1 · Decode Ceiling (4 Parallel Students, Zero File Overlap)
| Student | Exclusive File Claim | Target & First-Principles Lever |
|---|---|---|
| `S1-01` | `src/kernels/moe/moe_up.cu`, `src/kernels/moe/moe_down.cu` | Re-tile `moe_up` (9/6-warp 100% occupancy on 3090/4090), caller-owned workspace replacing 2.36 MB static `g_down_y`, fused K-tiled `moe_down`, BF16-pipe MXFP8 on `sm_89` |
| `S1-02` | `src/kernels/dense/gates.cu`, `src/kernels/dense/router.cu` | Eliminate ~240 `cg::this_grid().sync()` cooperative barriers/token on pre-`sm_90`; L2-resident warp-radix router & MMA forget/gain |
| `S1-03` | `src/kernels/dense/gemv.cu`, `src/kernels/common/fp8x.cuh`, `src/kernels/dense/gguf_dense.cu` | Tail-wave `SPLITK` tuning for 82/128 SMs, fast `sm_89` BF16-FMA FP8 convert, fused GGUF `Q8_0`/`Q4_K`/`Q5_0`/`Q6_K` `WeightTile` decode kernels |
| `S1-04` | `src/kernels/common/l2.cuh`, `src/model/model_kernels.cu`, `src/kernels/vision/vision.cu` | Unlock & SASS-verify `L2::evict_first` on CUDA 12.4+ (`sm_86`/`sm_89`), verify conditional CUDA graph capture post-cooperative-grid removal, vectorize `vision.cu` |

## Round 2 · Attention, Long-Context & Residual (4 Parallel Students, Zero File Overlap)
| Student | Exclusive File Claim | Target & First-Principles Lever |
|---|---|---|
| `S2-01` | `src/kernels/prefill/attention.cu` | `cp.async` swizzled SMEM freeing 32 regs/thread + FlashDecoding split-KV prefill for long-context incremental prompts |
| `S2-02` | `src/kernels/attn/attn_lb.cuh`, `src/kernels/attn/attn_lb.cu`, `src/kernels/attn/attn_lb_prefill.cu`, `src/kernels/attn/kv_turboquant.{cuh,cu}` | `movmatrix` P transpose (saves 9.2 KB SMEM + 2 syncs/block), 1-pass L2 merge, 2-CTA/SM M=1 `int8`/`fp4`, TurboQuant 3-bit + optional QJL 1-bit residual KV codec |
| `S2-03` | `src/kernels/attn/attn_decode_m1.cu`, `src/kernels/attn/attn_decode_tc.cu` | Fast `sm_89` NaN-safe `expand_v`, vectorized pre-`sm_90` merge (`float4`/`uint2`), benchmark single-pass scaled PV MMA for M>1 |
| `S2-04` | `src/kernels/dense/mix.cu` | Break 1-SM bottleneck across 97 calls/token via multi-CTA channel-split `mix` for `NS >= 4` + hoist `inv_den` |

## Round 3 · Prefill MoE/Dense, Drafter, Head & GGUF Benchmark (4 Parallel Students, Zero File Overlap)
| Student | Exclusive File Claim | Target & First-Principles Lever |
|---|---|---|
| `S3-01` | `src/kernels/moe/wgemm.cu`, `src/kernels/moe/gguf_moe.cu`, `src/kernels/prefill/moe_route.cu` | Register `prmt` NVFP4 LUT (zero SMEM bank conflicts, frees 8 KB SMEM), fast MXFP8 decode, fused `moe_combine + static_conv + conv_state_update`, GGUF K-quant expert decode/prefill |
| `S3-02` | `src/kernels/draft/*` | Fast INT8 `markov_logits`, `__constant__` RoPE `inv_freq`, fused radix top-1024 & Markov launch reduction, `movmatrix` draft attention |
| `S3-03` | `src/kernels/prefill/gemm.cpp`, `src/kernels/prefill/rows.cu`, `src/kernels/dense/dequant.cu` | Cached cuBLASLt plans, native `sm_89` FP8 TC prefill (skipping `dequant_rows`), 1-warp-per-row `gate_apply`, fused `static_conv` |
| `S3-04` | `src/kernels/head/head.{h,cu}` | `float4` scans, 16-bit monotonic softcap radix `top_k` (11→5 launches), fused greedy block-argmax |

## Post-Round-3 Integration & Competitor Benchmark Gate
- Full `llm-serving-bench v3.4` (drafter ON + bare-metal drafter OFF at 4K/32K/230K/500K, `>= 3` repeats with bootstrap 95% CIs, loop detector, peak VRAM) on both RTX 3090 and RTX 4090 against:
  - Baseline `ingine` `c0ab4d2`
  - `llama.cpp b12622+` on the **exact same GGUF files** (`Caveling-2-Mini-NVFP4.gguf`, `Q4_K_M`, `bartowski`, `unsloth`)
  - `vLLM` and `strata` at matched context windows.
