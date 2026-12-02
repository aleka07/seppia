# Round-2 Kernel Attribution & Top-6 Round-3 Attack Targets (RTX 4090 `sm_89`)

> **Author:** `S2-09` (The Hanging Judge) · **Hardware:** NVIDIA GeForce RTX 4090 (`sm_89`, 128 SMs, 72 MiB L2, 400 W)  
> **Reference Ceilings ([`docs/ceilings.md`](../../docs/ceilings.md)):** GDDR6X Read `959.60 GB/s` · L2 (`<=64 MiB`) `5,036.7 GB/s` · INT8 TC `675.8 TOPS` · FP8 TC `639.8 TFLOPS` (`513.3` real-shape) · BF16 TC `329.9 TFLOPS` (`242.4` real-shape).  
> **Profiling Method:** Steady-state `nsys` (`2026.3.2`) `CUPTI_ACTIVITY_KIND_KERNEL` windows strictly isolated from model load, warmup, and prompt boundaries (`plain_w1` with `--cuda-graph-trace=node` over 122 steady-state decode steps; `spec_dspark` eager `--no-cuda-graphs` over 91 clean verify rounds; `prefill_32k` over the final 14 full `2048`-token chunks).

---

## 1. Bare-Metal Decode (`w = 1`, `int8 + k8v4`, CUDA Graph ON)

- **Steady-State Step (`nsys`):** `5,196.5 -> 5,083.6 us/step` (**`-112.9 us`**, **`+2.22%`**, `192.44 -> 196.71 tok/s`; `bench-v3` 70-prompt short+code: `186.81 -> 194.04 tok/s`, **`+3.87%`**, `+9.02%` vs R0).
- **Kernel Launches & Graph Gap:** `437 -> 341` launches/step (**`-96` launches**, `-22.0%` via `mix_pair_gates`, `mix_gate_router`, and `mix_router` fusion); graph replay gap `23.7 -> 19.8 us` (`0.39%` of step).
- **Roofline Utilization:** `4,020.6 MB / 959.6 GB/s = 4,190 us` floor (`238.7 tok/s`). R2 reaches **`82.4%`** of the GDDR6X ceiling (`790.9 GB/s` effective, up from `80.6%` in R1 and `75.7%` in R0), cutting non-floor overhead from `1,007 -> 894 us/step`.

| Kernel | Calls | R1 (`us`) | R2 (`us`) | Delta (`us`) | `%` Step | Exact MB | R2 BW (`GB/s`) | `%` Ceiling | Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `moe_up_compact` (NVFP4, L0..19) | 44.0 | 1,192.5 | **1,193.5** | +1.0 | 23.5% | 1,051.1 | 880.7 | **91.8%** | Near GDDR6X floor; nibble/scale unpack overhead |
| `gemv_vec` (`wproj`) | 48.0 | 1,068.1 | **1,068.9** | +0.8 | 21.0% | 953.9 | 892.4 | **93.0%** | Near GDDR6X floor; INT4 dense cuts bytes 2x (`-477 MB`) |
| `moe_down_m1_stream6` (NVFP4, was `fused_compact`) | 44.0 | 686.3 | **647.7** | **-38.6** | 12.7% | 525.5 | 811.3 | **84.5%** | **Biggest MoE `w=1` win (`-5.6%`)**; `+4.7%` BW headroom gain |
| `gemv_vec` (`unembed`) | 1.0 | 482.5 | **482.4** | -0.1 | 9.5% | 464.0 | 961.9 | **100.2%** | Saturated GDDR6X; only shortlist or INT4 cuts this |
| `gemv_wo_vec` (`wo`, was `m1_splitk`) | 48.0 | 420.4 | **418.3** | -2.1 | 8.2% | 340.2 | 813.3 | **84.8%** | Clean 1-pass vector path; `-45 us` left to 95% |
| `decode_m1` (sliding `W=1024`) | 40.0 | 244.3 | **243.6** | -0.7 | 4.8% | ~10-168 | *latency* | *latency* | Already single-split writethrough (`6.1 us`/call) |
| **Fused Control (`mix` + `gates` + `router`)** | **97.0** | 718.7 | **653.5** | **-65.2** | **12.9%** | ~204.1 | *fused* | *fused* | **`-96` launches (`193 -> 97`), `-9.1%`**, fixed `router_m1` (`+48.5 us`) |
| &nbsp;&nbsp;`mix_gate_router` | 24.0 | *(split)* | 225.6 | — | 4.4% | — | — | — | Fused loop MLP `mix + gates + router` |
| &nbsp;&nbsp;`mix_pair_gates` | 24.0 | *(split)* | 224.0 | — | 4.4% | — | — | — | Fused loop attn `mix_pair + 3-way gates` |
| &nbsp;&nbsp;`mix_router` | 24.0 | *(split)* | 134.4 | — | 2.6% | — | — | — | Fused non-loop MLP `mix + router` |
| &nbsp;&nbsp;`mix_kernel` | 25.0 | *(split)* | 69.5 | — | 1.4% | — | — | — | Non-loop attn `mix` + final norm |
| `moe_up_compact` (MXFP8, L20..23) | 4.0 | 191.7 | **191.6** | -0.1 | 3.8% | 175.2 | 914.4 | **95.3%** | Saturated GDDR6X for MXFP8 |
| `moe_down_m1_warp` (MXFP8, was `split_fast`) | 4.0 | 103.8 | **99.8** | **-4.0** | 2.0% | 87.6 | 878.1 | **91.5%** | Zero-atomic warp down (`+3.6%` BW) |
| `lb_decode<k8v4>` (full attn) | 8.0 | 57.3 | **57.1** | -0.2 | 1.1% | ~2-51 | *latency* | *latency* | `7.1 us`/call at short ctx |
| Graph gap + misc (`embed`/`argmax`/`advance`) | 3.0 | 31.0 | **27.2** | **-3.8** | 0.5% | — | — | — | `19.8 us` graph gap (`0.39%`) + `7.4 us` misc |
| **TOTAL (`w = 1` Decode)** | **341** | **5,196.5** | **5,083.6** | **-112.9** | **100%** | **~4,021** | **790.9** | **82.4%** | **`+2.22%` steady-state (`196.7 tok/s`); `894 us` above floor** |

---

## 2. Speculative Decode (`w = 2 / 4 / 8`, DSpark ON, Eager `--no-cuda-graphs`)

- **Round Latency & Launch Reduction (`483 -> 387` launches/round, `-96` launches):**
  - **`w = 2`** (`63/91` = `69.2%`, down from `79.4%` in R1): GPU sum `7,019 -> 6,902 us` (**`-117 us`**, `-1.7%`; eager wall `7,331 -> 7,157 us`, `-174 us`).
  - **`w = 4`** (`22/91` = `24.2%`, up from `14.4%` in R1): GPU sum `8,962 -> 8,855 us` (**`-107 us`**, `-1.2%`; eager wall `9,287 -> 9,122 us`, `-165 us`).
  - **`w = 8`** (`6/91` = `6.6%`, up from `6.2%` in R1): GPU sum `12,324 -> 12,173 us` (**`-151 us`**, `-1.2%`; eager wall `12,643 -> 12,422 us`, `-221 us`). With CUDA graphs ON + `S2-01` `round_begin`/advance graph overlap, `w = 8` is now **`~11.9 ms/round`**.
- **Accounting Note on DSpark Shortlist Head (`96.9 us`):** In R1's `nsys` aggregation, DSpark's batched 7-row shortlist LM-head call (`gemv_mma_kernel<M=7>`, `96.9 us`) was bucketed inside `wproj`. Separating it explicitly below shows true `wproj` dropped **`-24 us`** at `w=8` (`1,167 -> 1,143 us`, fixing the R1 `gemv_mma` spill/wave regression to `87.0%` GDDR6X ceiling) while total DSpark drafter cost is `363.0 us/rnd` (`266.1 us` INT4 body + `96.9 us` shortlist head).
- **Why `bench-v3` `short+code` is `283.1` (`low`) / `287.0` (`high`) tok/s (Agent `321.2` `high`), not `500 tok/s` yet:**
  - `69.2%` of steady-state smoke rounds still abort at `w = 2`, and `bench-v3` acceptance remains `2.29-2.32 tok/verify` (`short+code`) / `2.82 tok/verify` (`agent --effort high`).
  - MoE `up + down` now consumes **`8,124 us/rnd` (`66.7%` of the entire `w=8` round!)** because each of the `w = 8` tokens independently streams its top-8 experts from GDDR6X without cross-token expert deduplication (`~6.7 GB` read vs `~3.8 GB` deduplicated).

| Subsystem / Kernel | Calls | R2 Avg (`us`) | `w=2` (`us`) | `w=4` (`us`) | R1 `w=8` (`us`) | R2 `w=8` (`us`) | `w=8` Delta | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `moe_up_compact` (NVFP4) | 44.0 | 2,326.7 | 1,914.7 | 2,880.6 | 4,534.6 | **4,621.0** | +86.4 | **#1 `w=8` bottleneck (`38.0%` of round)**; zero cross-token dedup |
| `moe_down_fused8_compact` (NVFP4) | 44.0 | 1,223.1 | 1,012.6 | 1,507.6 | 2,350.9 | **2,391.0** | +40.1 | **#2 `w=8` bottleneck (`19.6%` of round)**; zero cross-token dedup |
| `wproj` (`gemv_vec` @ `w=2`, `gemv_mma` @ `w=4/8`) | 48.0 | 1,106.4 | 1,086.4 | 1,153.5 | 1,167.2* | **1,143.2** | **-24.0** | Fixed R1 `gemv_mma` regression (`834 GB/s`, `87.0%` ceiling) |
| **Fused Control (`mix` + `gates` + `router`)** | **97.0** | 763.9 | 731.3 | 805.1 | 1,165.2 | **955.5** | **-209.7** | **#1 R2 verify win (`-18.0%`, `-96` launches)** |
| `moe_up_compact` (MXFP8, L20..23) | 4.0 | 370.9 | 300.2 | 473.6 | 752.2 | **737.2** | **-15.0** | 4 suffix layers = `6.1%` of `w=8` round |
| `unembed` (`gemv_vec` @ `w=2`, `gemv_mma_nosync` @ `w=4/8`) | 1.0 | 489.8 | 486.6 | 496.6 | 509.6 | **499.0** | **-10.6** | `930 GB/s` (`96.9%` ceiling); still unpruned 201K vocab |
| `decode_tc` (sliding spec attn) | 40.0 | 359.5 | 338.6 | 384.5 | 485.5 | **487.8** | +2.3 | Stable at `12.2 us`/call at `w=8` |
| `wo` (`gemv_wo_vec` @ `w=2`, `gemv_wo_mma6` @ `w=4/8`) | 48.0 | 431.0 | 429.4 | 433.2 | 451.3 | **440.8** | **-10.5** | `772 GB/s` (`80.4%` ceiling) |
| `moe_down_fused8_compact` (MXFP8) | 4.0 | 192.1 | 156.8 | 243.3 | 384.6 | **374.8** | **-9.8** | Zero-atomic fused MXFP8 down (was `split_fast`) |
| **DSpark Drafter** (INT4 + Markov + 7-row Shortlist Head) | 41.0 | **362.0** | 362.1 | 361.3 | 365.3* | **363.0** | -2.3 | `266.1 us` INT4 body + `96.9 us` shortlist head (`M=7`) |
| `lb_decode<k8v4>` (full spec attn) | 8.0 | 75.9 | 63.6 | 94.8 | 131.7 | **136.2** | +4.5 | Slight prompt-depth variance |
| Misc (`embed`, `verify_*`, `rollback`, `argmax`) | 8.0 | 20.5 | 19.9 | 21.3 | 26.2 | **23.5** | -2.7 | Vectorized head + rollback |
| **Pure Verify + Draft GPU Sum** | **387** | **7,721.7** | **6,901.9** | **8,855.2** | **12,324.3** | **12,173.2** | **-151.1** | **Eager wall `12.42 ms` (`-221 us`); graphed `~11.9 ms`** |

*\*R1 `wproj` (`1,264.1 us`) split into true `wproj` (`1,167.2 us`) + DSpark `M=7` shortlist head (`96.9 us`) for apples-to-apples comparison.*

---

## 3. Prefill (`32K`, `14 x 2048`-Token Chunks, `int8 + k8v4`)

- **Clean GPU Wall (`nsys`):** `174.30 -> 160.91 ms/chunk` (**`-13.40 ms/chunk`**, **`+8.33%`**, `11,750 -> 12,728 tok/s`; `bench-v3` 3-run mean `11,551 -> 12,297 tok/s`, **`+6.46%`**, **`+14.19%` faster than `ingine` `10,769 tok/s`**).
- **Roofline Utilization:** **`57.8%`** of 32K BF16 real-shape ceiling (`22,026 tok/s`), **`30.2%`** of FP8-Hybrid ceiling (`42,160 tok/s`).
- **Launches per Chunk:** `2,083 -> 1,931` (**`-152` launches**: `-88` `rel_logits` fused into attention, `-40` whole-chunk sliding, `-24` `mix_pair`).
- **S2-06 Parity Note:** `S2-06`'s INT8-Q `lb_prefill` path caused `15-19x` L0 `OracleCheck` failure (`~0.045` softmax output error) and L1 `model_prefill` chunk-512 vs chunk-2048 mismatch; `S2-09` (`0b45e00`) dropped the lossy INT8-Q branch while preserving fused `rel_bias` and 4-block group-max softmax (`-1.14 ms/chunk` with 100% L0 + L1 parity).

| Kernel / Subsystem | Calls/Chunk | R1 (`us`) | R2 (`us`) | Delta (`us`) | `%` Chunk | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| `moe::wgemm_fast<NVFP4, Up>` | 44.0 | 44,519 | **46,203** | +1,684 | 28.7% | **#1 prefill bottleneck:** BF16-dequant MMA (`~160 TF`, `25%` FP8 TC) |
| `moe::wgemm_down_sm89<NVFP4>` (was `wgemm_fast`) | 44.0 | 25,172 | **22,698** | **-2,474** | 14.1% | **2-CTA/SM pipelined `sm_89` down (`-9.8%`)**; still BF16 MMA |
| `lb_prefill<k8v4>` (full attn, fused rel) | 8.0 | 16,883 | **15,740** | **-1,143** | 9.8% | **`-6.8%`** via fused `rel_bias` + 4-block group-max softmax |
| `mix` + `mix_pair` | 97.0 | 13,633 | **13,323** | -310 | 8.3% | `-24` launches via `mix_pair`; still `13.3 ms` unfused elementwise |
| `gate_apply` + `gate_inputs` | 144.0 | 11,774 | **12,357** | +583 | 7.7% | Unfused elementwise gates (`12.4 ms/chunk`) |
| FP8 TC Dense GEMM (`sm89_xmma_e4m3`) | 168.0 | 11,573 | **11,963** | +390 | 7.4% | Native FP8 TC (`~430 TF` eff.) |
| **`prefill_attn` (sliding `W=1024`, fused rel)** | **40.0** | **21,316*** | **9,329** | **-11,987** | **5.8%** | **#1 R2 prefill win (`-56.2%`, 2.29x faster!)**; `rel_logits` gone |
| Small BF16 GEMMs (gates/router) | 336.0 | 6,239 | **6,236** | -3 | 3.9% | Router + looped controller GEMMs |
| `moe::wgemm<MXFP8, Up+Down>` | 8.0 | 7,301 | **7,217** | -84 | 4.5% | `Up 4,796` + `Down 2,421 us`; still BF16-dequant MMA |
| `unpack_int8` + `quantize_act_fp8` + `scale_bf16` | 288.0 | 5,104 | **4,993** | -111 | 3.1% | Dense weight-format conversion glue |
| `moe::combine` (`uint4`) | 48.0 | 3,976 | **3,959** | -17 | 2.5% | Top-8 MoE reduction (`3.96 ms/chunk`) |
| Misc (`prep`, `conv`, `route`, `topk`, `splitK`, gap) | ~666 | 6,811 | **6,888** | +77 | 4.3% | `1,468 us` host/launch gap + small glue kernels |
| **TOTAL (per 2048-tok Chunk)** | **1,931** | **174,301** | **160,906** | **-13,395** | **100%** | **`47.3%` MoE BF16 `wgemm` + `18.5%` Elementwise + `15.6%` Attn** |

*\*R1 sliding attention (`16,606 us`) + `rel_logits` (`4,710 us`) = `21,316 us` (`168` launches) -> R2 `9,329 us` (`40` launches).*

---

## 4. Top-6 Round-3 Attack Targets (Pushing Decode to `500 tok/s` & Prefill Past `17K tok/s`)

Round 2 pushed bare-metal `w=1` decode to **`82.4%`** of the 4090 GDDR6X ceiling (`196.7 tok/s` steady-state, `194.0 tok/s` bench-v3), cut `w=8` graphed rounds to **`~11.9 ms`** (`-96` launches), and lifted 32K prefill to **`12,297 tok/s`** (**`+14.2%`** over `ingine`). Breaking **`500 tok/s`** decode and **`17K+ tok/s`** 32K prefill now comes down to six high-leverage silicon targets:

| Rank | Target & Owned Files | Measured R2 Cost | Recoverable Gain | Impact Toward `500 tok/s` & 4090 Ceiling |
|---:|---|---|---|---|
| **#1** | **Native FP8 TC `moe::wgemm` (`moe_mma=ON` on `sm_89`, Up + Down)** (`src/kernels/moe/wgemm.cu`) | **`76,118 us/chunk`** (**`47.3%`** of entire 32K prefill) still running BF16-dequant MMA (`~155 TF` vs `513 TF` real-shape FP8 TC) | **`-35 to -45 ms/chunk`** (online NVFP4/MXFP8 -> E4M3 nibble unpack into `mma.m16n8k32.e4m3` + activation FP8 quant) | **Single biggest prefill lever (`+30-40%`):** lifts 32K prefill `12.3K -> 16.5-18K tok/s` (`~42%` FP8-Hybrid ceiling) and slashes 224K/500K TTFT |
| **#2** | **DSpark Acceptance & Cost-Aware Width Policy (`w=2/4/8` + FP8 Drafter / Tree Verify)** (`src/draft/cuda/dspark.cpp`, `src/model/cuda/spec.cpp`, `src/kernels/draft/`) | `69.2%` of rounds still stop at `w=2`; `2.29-2.32` short+code / `2.82` high-effort agent `tok/verify`; `363 us/rnd` drafter (`97 us` shortlist head) | **`+1.2 to +2.5 tok/verify`** (cost-aware width gate tuned to `w=2:6.9ms / w=4:8.9ms / w=8:11.9ms`, audit INT4 vs FP8 drafter KL loss, multi-branch tree verify) | **Single biggest decode lever (`+100-180 tok/s`):** lifts `short+code` `287 -> 390-460 tok/s` and `agent/code` past **`500 tok/s`** |
| **#3** | **True Cross-Token Expert-Deduplicated MoE (`moe_up` + `moe_down` at `w=4/8`)** (`src/kernels/moe/{up.cu,down.cu,moe_device.cuh}`) | **`8,124 us/rnd`** (**`66.7%`** of entire `w=8` round!): `moe_up` `5,358 us` + `moe_down` `2,766 us` stream duplicate experts per token | **`-1,800 to -2,600 us/rnd`** at `w=8` (group `(tok, slot)` pairs by `expert_id`, read each unique active expert ONCE into registers/SMEM and run small-M MMA) | **Cuts `w=8` round `11.9 -> ~9.5 ms`** (`+25%` on every `w=8` verify round) — clears `500 tok/s` at just `E[a] = 4.75 tok/verify` |
| **#4** | **INT4 Dense Weights (`wproj` + `wo`) + Shortlist-Pruned Verify `unembed`** (`src/kernels/dense/{gemv.cu,weight_tile.cuh}`, `src/model/cuda/spec.cpp`) | `wproj + wo + unembed` = **`2,083 us/rnd`** at `w=8` (`17.1%`) and **`1,970 us/step`** at `w=1` (`38.8%`!) | **`-900 to -1,150 us/rnd`** (INT4 `wproj+wo` halves `1,294 -> 647 MB` = `-674 us`; shortlist-pruned verify `unembed` cuts `499 -> ~120 us`) | Lifts bare-metal `w=1` **`197 -> 235+ tok/s`** and drops `w=8` floor another `-1.0 ms` (`9.5 -> ~8.5 ms`) |
| **#5** | **Fuse Prefill Elementwise (`mix` + `gate_inputs` + `gate_apply` + `moe::combine`)** (`src/model/cuda/prefill.cpp`, `src/kernels/dense/{mix.cu,gates.cu}`) | **`29,639 us/chunk`** (**`18.4%`** of 32K prefill): `mix 13.3 ms + gates 12.4 ms + combine 4.0 ms` streaming full FP32 `[2048, 2304]` slabs to GDDR6X | **`-14 to -18 ms/chunk`** (tile-fused `mix+gates` and epilogue-fused `wgemm_down + combine`) | Pushes 32K prefill past **`20K tok/s`** once paired with #1 (`~48%` FP8-Hybrid ceiling) |
| **#6** | **Native FP8 Dense Weight Storage + Eliminate `unpack/quant/scale` Prefill Glue** (`src/weights/`, `src/kernels/dense/{dequant.cu,rows.cu}`) | **`4,993 us/chunk`** (`3.1%`, `288` launches) converting INT8 dense weights to FP8 every chunk + `quantize_act_fp8` + `scale_bf16` | **`-3.5 to -4.5 ms/chunk`** (`288 -> 96` launches) + zero VRAM regression (FP8 = 1 byte/weight, identical to INT8, preserving `512K` ctx fit!) | Direct `+3%` prefill win and cleaner single-format `sm_89` dense pipeline |
