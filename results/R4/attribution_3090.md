# Round-4 Kernel Attribution & Round-5 Live-Wiring Targets (RTX 3090 `sm_86`)

> **Author:** `S4-09` (The Hanging Judge)  
> **Commit:** `83b117d` (`round-4-silicon-ceiling`)  
> **Hardware:** NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 6 MiB L2, 350 W, 936.2 GB/s theoretical GDDR6X)  
> **Profiling Method:** Steady-state `nsys` (`2026.3.2`) `CUPTI_ACTIVITY_KIND_KERNEL` windows with `--profile 3090 --no-cuda-graphs --ctx 32768`, isolated from model load and warmup (`plain_w1` over 238 steady decode steps; `spec_dspark` over 122 steady verify+draft rounds; `prefill_32k` over 14 full 2048-token chunks). All temporary profiles in `/tmp/r4_3090_prof` were deleted after parsing.  
> **RTX 4090 Status:** `workstation-4090-remote` remained occupied by an external Python workload (`21–24 GiB` VRAM), so RTX 4090 stacked L1 + `bench-v3` + `nsys` attribution runs in Round 5 once the GPU clears.

---

## 1. Round-3 to Round-4 End-to-End Progress (RTX 3090 `llm-serving-bench v3.3`)

Every Round-4 gate passed on RTX 3090: `0` `perf_lint` violations, `22/22` CPU, `10/10` L0 (including `kernels_pruned_unembed` and 22 Tree-Spec L0 cases in `kernels_attn_decode`), and `5/5` L1 + `1` skip (`model_vision`). Pinning `sm_86` INT8 cuBLASLt algorithm 21 in `S4-05` eliminated the prior `sm_86` chunking determinism tie in `model_prefill`.

| Workload | R1 (3090) | R3 (`51bf11f`) | R4 (`83b117d`) | Delta (R3 -> R4) | `ingine` 3090 Ref | Delta vs `ingine` |
|---|---:|---:|---:|---:|---:|---:|
| Plain `w=1` (70 short+code) | 143.9 tok/s | 150.5 tok/s | **152.2 tok/s** | **+1.1%** | — | — |
| DSpark Short+Code (`low`) | 204.1 tok/s | 212.3 tok/s | **224.4 tok/s** | **+5.7%** | 221.2 tok/s | **+1.5%** |
| DSpark Short+Code (`high`) | — | 216.8 tok/s | **227.0 tok/s** | **+4.7%** | 221.2 tok/s | **+2.6%** |
| DSpark Agent (`low` / `high`) | — | 227.4 / 246.7 | **218.9 / 250.5** | -3.7% / **+1.5%** | 271.9 tok/s | -7.9% (`high`) |
| Long 4K prefill / decode | — | 5,824 / 230.9 | **5,741 / 246.8** | -1.4% / **+6.9%** | 5,190 / 224.1 | **+10.6%** / **+10.1%** |
| Long 32K prefill / decode | — | 5,257 / 236.4 | **5,219 / 245.4** | -0.7% / **+3.8%** | 4,863 / 216.1 | **+7.3%** / **+13.6%** |
| Long 224K prefill / decode | — | 3,163 / 184.5 | **3,116 / 169.0** | -1.5% / -8.4% | 3,044 / 160.2 | **+2.4%** / **+5.5%** |
| Long 500K prefill / decode (`23.78 GiB`, `B` ok) | — | 2,017 / 129.5 | **1,995 / 141.6** | -1.1% / **+9.4%** | 2,012 / 102.8 | -0.9% / **+37.8%** |

---

## 2. Bare-Metal Decode (`w = 1`, `INT8 + k8v4`, Eager `--no-cuda-graphs`)

- **Steady-State Step (`N = 238` steps, `365` calls/step):** GPU sum **`6,329.8 us/step`** (`158.0 tok/s` pure GPU; eager wall `6,615.8 us/step` = `151.2 tok/s`, launch gap `286.1 us`). With CUDA graphs enabled in untraced `bench-v3`, overall short+code reaches **`152.2 tok/s`** (`mt_bench` `156.6 tok/s`).
- **Bandwidth Utilization:** Reading `~4,021 MB` of active weights and KV per step takes `6,329.8 us`, achieving **`635.2 GB/s`** effective GPU bandwidth (`67.8%` of the 936.2 GB/s theoretical spec). Dense `unembed` reaches **`887.2 GB/s`** (`94.8%` of theoretical spec), confirming full memory saturation.

| Kernel | Calls | R4 (`us`) | `%` GPU | Active MB | Eff. BW (`GB/s`) | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| `moe_up_compact` (NVFP4, L0..19) | 44.0 | **1,362.9** | 21.5% | 1,051.1 | 771.2 | Highest decode cost; nibble/scale unpack on 82 SMs |
| `gemv_vec` (`wproj`, 40 sliding + 8 full) | 48.0 | **1,215.1** | 19.2% | 953.9 | 785.0 | Near practical 3090 read ceiling (`S4-01` wave dispatch) |
| **Fused Control (`mix` + `gates` + `router`)** | **121.0** | **1,056.7** | **16.7%** | ~204.1 | *fused* | `mix_gate_router` 348.0 + `mix_router` 236.3 + `gates_l2` 227.3 + `mix_pair` 126.9 + `mix` 118.2 |
| `moe_down_m1_stream4` (NVFP4, L0..19) | 44.0 | **869.6** | 13.7% | 525.5 | 604.3 | `S4-02` pipelined `m=1`; 6 MiB L2 limits reuse vs 4090 |
| `gemv_vec` (`unembed`) | 1.0 | **523.0** | 8.3% | 464.0 | **887.2** | Saturated GDDR6X; wire `S4-07` pruned unembed in R5 |
| `gemv_wo_vec` (`wo`) | 48.0 | **487.6** | 7.7% | 340.2 | 697.7 | `S4-01` 82-SM wave alignment active |
| `decode_m1` (sliding `W=1024`) | 40.0 | **353.5** | 5.6% | — | *latency* | `8.8 us`/call at short context |
| `moe_up_compact` (MXFP8, L20..23) | 4.0 | **229.3** | 3.6% | 175.2 | 764.1 | Near 3090 GDDR6X ceiling for MXFP8 |
| `moe_down_m1_stream2_mxfp8` (MXFP8) | 4.0 | **117.3** | 1.9% | 87.6 | 746.8 | Clean zero-atomic MXFP8 down |
| `lb_decode<k8v4>` (full attn) | 8.0 | **103.0** | 1.6% | — | *latency* | `12.9 us`/call at short context |
| Misc (`chain_advance`, `embed`, `argmax`) | 3.0 | **11.9** | 0.2% | — | — | Negligible control overhead |
| **TOTAL (`w = 1` Decode)** | **365.0** | **6,329.8** | **100%** | **~4,021** | **635.2** | **Eager wall `6,615.8 us`; graphed `bench-v3` `152.2 tok/s`** |

---

## 3. Speculative Decode (`w = 2 / 4 / 8`, DSpark ON, Eager `--no-cuda-graphs`)

Across `122` steady-state verify+draft rounds (`412` launches/round on `code`), width distribution is **`69.7%` `w=2`** (`85` rounds, GPU **`8,622.5 us`**), **`18.9%` `w=4`** (`23` rounds, GPU **`11,024.0 us`**), and **`11.5%` `w=8`** (`14` rounds, GPU **`14,308.6 us`**). Weighted mean GPU round time is **`9,727.8 us`**.

| Kernel / Subsystem | Calls@`w=8` | `w=2` (`us`) | `w=4` (`us`) | `w=8` (`us`) | `%` of `w=8` | Notes |
|---|---:|---:|---:|---:|---:|---|
| `moe_up_compact_w9` (NVFP4, L0..19) | 44.0 | 2,189.9 | 3,288.0 | **4,724.8** | 33.0% | Largest verify cost; duplicate experts across `w=8` tokens |
| `moe_down` (NVFP4: `fused16_direct` @ `w=2/4`, `16_4wred` @ `w=8`) | 44.0 | 1,261.7 | 1,928.1 | **2,743.9** | 19.2% | `S4-02` 16-row MMA + Stream-K active |
| **Fused Control (`mix` + `gates` + `router`)** | **121.0** | **1,200.2** | **1,360.5** | **1,598.7** | **11.2%** | `gates_l2` 544.3 + `mix_gate_router` 492.0 + `mix_router` 306.7 + `mix_pair` 131.1 + `mix` 124.6 |
| `wproj` (`gemv_vec` @ `w=2`, `gemv_mma` @ `w=4/8`) | 48.0 | 1,350.5 | 1,339.6 | **1,491.6** | 10.4% | `S4-01` wave-aligned `sm_86` dispatch |
| `decode_tc` (sliding spec attn) | 40.0 | 496.4 | 595.4 | **770.2** | 5.4% | `S4-06` 8-node tree mask compiled & ready |
| `moe_up_compact` (MXFP8, L20..23) | 4.0 | 336.8 | 526.7 | **721.6** | 5.0% | 4 MXFP8 MoE layers |
| `wo` (`gemv_wo_mma`) | 48.0 | 517.6 | 521.0 | **573.7** | 4.0% | `S4-01` wave-aligned `wo` |
| `unembed` (`gemv_vec` @ `w=2`, `gemv_mma` @ `w=4/8`) | 1.0 | 534.2 | 548.8 | **559.7** | 3.9% | Full 200K dense GEMV; wire `S4-07` pruned unembed in R5 |
| **DSpark Drafter (`S4-04`)** | **41.0** | **417.0** | **421.1** | **422.5** | **3.0%** | INT4 body `242.8` + `markov` `53.9` + `attn` `44.8` + `topk` `15.7` + `norm/rope/merge` `65.3` (`fold_head` `39.5 us`) |
| `moe_down` (MXFP8, L20..23) | 4.0 | 175.1 | 273.0 | **369.0** | 2.6% | Zero-atomic MXFP8 down |
| `lb_decode<k8v4>` (full spec attn) | 8.0 | 133.4 | 206.5 | **307.5** | 2.1% | `S4-06` 8-node tree mask compiled & ready |
| Misc (`embed`, `verify`, `rollback`, `argmax`, `accept`) | 9.0 | 29.2 | 34.2 | **43.3** | 0.3% | Control glue |
| **Pure Verify + Draft GPU Sum** | **412.0** | **8,622.5** | **11,024.0** | **14,308.6** | **100%** | **Eager wall `8.98 / 12.35 / 14.69 ms`** |

---

## 4. Prefill (`32K`, `14 x 2048`-Token Chunks, `INT8 + k8v4`)

- **Clean Chunk Time (`N = 14` chunks, `1,995` calls/chunk):** GPU sum **`367.12 ms/chunk`**, wall **`368.99 ms/chunk`** (`5,550.4 tok/s` steady chunk throughput; `bench-v3` 3-run mean `5,219 tok/s` including tail chunk; host/launch gap `1.86 ms/chunk` = `0.5%`).

| Kernel / Subsystem | Calls/Chunk | R4 (`us`) | `%` GPU | Diagnosis |
|---|---:|---:|---:|---|
| `moe::wgemm_Up` (NVFP4, L0..19) | 44.0 | **114,434.8** | 31.2% | **#1 prefill bottleneck:** BF16-dequant MMA on `sm_86` (no native FP8 TC) |
| `moe::wgemm_Down` (NVFP4, L0..19) | 44.0 | **62,079.6** | 16.9% | **#2 prefill bottleneck:** `S4-03` multi-CTA small-M helps tails; bulk is BF16 TC bound |
| `lb_prefill<k8v4>` (full attn) | 8.0 | **46,600.4** | 12.7% | Scales with KV depth; dominant at 224K/500K |
| `INT8 TC Dense GEMM` (`cuBLASLt sm_86` pinned algo 21) | 236.0 | **29,948.8** | 8.2% | `S4-05` pinned `sm_86` algo 21; fixed `model_prefill` L1 determinism |
| `prefill_attn` (sliding `W=1024`) | 40.0 | **23,208.5** | 6.3% | Whole-chunk sliding attention |
| `moe::wgemm` (MXFP8 Up + Down, L20..23) | 8.0 | **18,240.2** | 5.0% | `11,725.1` Up + `6,515.1` Down |
| `mix_prefill + mix_pair_prefill` | 97.0 | **17,627.5** | 4.8% | Elementwise residual mix over `[2048, 2304]` slabs |
| `gate_apply + gate_inputs` | 144.0 | **15,388.9** | 4.2% | Elementwise looped controller gates |
| `BF16 GEMMs` (gates/router) | 336.0 | **10,218.6** | 2.8% | Small router/gate GEMMs |
| `scale_i32_to_bf16` | 236.0 | **7,770.7** | 2.1% | `S4-05` vectorized INT32 epilogue rescale |
| `moe::combine` | 48.0 | **4,718.8** | 1.3% | Top-8 expert reduction |
| `static_conv` + `moe::prep` + `quantize_act_8bit` + `moe::route` | 288.0 | **11,333.9** | 3.1% | `static_conv` 3,478 + `prep` 3,458 + `quant` 2,855 + `route` 1,543 |
| Misc (`topk`, `ring`, `conv_state`, `kv`, `embed`) | 466.0 | **5,550.9** | 1.5% | Small glue kernels |
| **TOTAL (per 2048-tok Chunk)** | **1,995.0** | **367,121.6** | **100%** | **`53.1%` MoE `wgemm` + `19.0%` Attention + `10.3%` Elementwise** |

---

## 5. Top Round-5 Live-Wiring & Attack Targets

Round 4 built and L0-verified two major algorithmic engines (`S4-06` Tree-Spec and `S4-07` Exact Cauchy-Schwarz Pruned Unembed) plus the persistent `sm_89` FP8 `wgemm` (`S4-03`). Round 5 wires them live and unlocks the next throughput tier on both GPUs:

| Rank | Target | Status After R4 | Measured Cost Attacked (3090) | Expected R5 Gain |
|---:|---|---|---|---|
| **#1** | **Wire `S4-07` Exact Pruned Unembed Live (`w=1..8`)** | L0 `10/10` exact (`kernels_pruned_unembed`) | `unembed` = `523 us` (`w=1`, `8.3%`) / `560 us` (`w=8`, `3.9%`) | **`-380 to -450 us/step`** (`+6.5%` bare `w=1`, `+3–5%` DSpark) with bit-exact greedy argmax |
| **#2** | **Wire `S4-06` 8-Node Tree-Spec Drafting Live** | L0 `22/22` mask + KV/conv compaction verified | `69.7%` of rounds still stop at linear `w=2` (`2.37–2.43 tok/v`) | **`+0.6 to +1.2 tok/verify`** by branching top-2 uncertain nodes within the same `w=8` verify budget |
| **#3** | **RTX 4090 Stacked Bench + `S4-03` Persistent FP8 `wgemm` Attribution** | Built & L0-verified; deferred while external ComfyUI holds 4090 | 4090 `moe::wgemm` + `S4-04` DSpark v2 + `S4-01..05` stack unmeasured on 4090 | Establish stacked R4/R5 4090 baseline as soon as 4090 clears |
| **#4** | **Cross-Token Expert-Deduplicated `moe_up` / `moe_down` (`w=4/8`)** | Active kernels process duplicate experts per token | `moe_up + moe_down` = `7,469 us` (`52.2%` of `w=8` round!) | **`-1,500 to -2,200 us/round`** at `w=8` by grouping active `(tok, slot)` pairs by `expert_id` |
| **#5** | **INT8 Tensor-Core `moe::wgemm` on `sm_86` + Fused Prefill Elementwise** | `sm_86` MoE prefill uses BF16 TC (`53.1%` of 32K chunk) | `194.8 ms/chunk` MoE `wgemm` + `37.7 ms/chunk` `mix+gates+combine` | **`-50 to -80 ms/chunk`** (`+15–25%` 3090 prefill across 4K–500K) |
