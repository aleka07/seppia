# Round-1 Kernel Attribution & Top-6 Round-2 Attack Targets (RTX 4090 `sm_89`)

> **Author:** `S1-08` (The Hanging Judge) · **Hardware:** NVIDIA GeForce RTX 4090 (`sm_89`, 128 SMs, 72 MiB L2, 400 W)  
> **Reference Ceilings ([`docs/ceilings.md`](../../docs/ceilings.md)):** GDDR6X Read `959.60 GB/s` · L2 (`<=64 MiB`) `5,036.7 GB/s` · INT8 TC `675.8 TOPS` · FP8 TC `639.8 TFLOPS` (`513.3` real-shape) · BF16 TC `329.9 TFLOPS` (`242.4` real-shape).  
> **Profiling Method:** Steady-state `nsys` (`2026.3.2`) `CUPTI_ACTIVITY_KIND_KERNEL` windows strictly isolated from model load, warmup, and prompt boundaries (`plain_w1` with `--cuda-graph-trace=node` over 58 steady-state decode steps; `spec_dspark` eager `--no-cuda-graphs` over 97 clean verify rounds; `prefill_32k` over 14 full `2048`-token chunks).

---

## 1. Bare-Metal Decode (`w = 1`, `int8 + k8v4`, CUDA Graph ON)

- **Steady-State Step (`nsys`):** `5,536.9 -> 5,196.5 us/step` (**`-340.4 us`**, **`+6.55%`**, `180.6 -> 192.44 tok/s`; `bench-v3` 70-prompt short+code: `177.99 -> 186.81 tok/s`, `+4.96%`).
- **Kernel Launches & Graph Gap:** `533 -> 437` launches/step (`-96` launches via L2-fused gates); graph replay gap `28.6 -> 23.7 us` (`0.46%` of step).
- **Roofline Utilization:** `4,020.6 MB / 959.6 GB/s = 4,190 us` floor (`238.7 tok/s`). R1 reaches **`80.6%`** of the GDDR6X ceiling (`773.7 GB/s` effective, up from `75.7%` in R0), cutting non-floor overhead from `1,347 -> 1,007 us/step`.

| Kernel | Calls | R0 (`us`) | R1 (`us`) | Delta (`us`) | `%` Step | Exact MB | R1 BW (`GB/s`) | `%` Ceiling | Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `moe_up_compact` (NVFP4, L0..19) | 44.0 | 1,204.6 | **1,192.5** | -12.1 | 22.9% | 1,051.1 | 881.4 | **91.9%** | Near GDDR6X floor; nibble/scale unpack overhead |
| `gemv_vec` (`wproj`) | 48.0 | 1,074.2 | **1,068.1** | -6.1 | 20.6% | 953.9 | 893.1 | **93.1%** | Near GDDR6X floor; INT4 dense cuts bytes 2x |
| `moe_down_fused_compact` (NVFP4) | 44.0 | 722.8 | **686.3** | **-36.5** | 13.2% | 525.5 | 765.7 | **79.8%** | 1-sync compact cut `-36.5 us`; still `-115 us` from 95% BW |
| `gemv_vec` (`unembed`) | 1.0 | 486.1 | **482.5** | -3.6 | 9.3% | 464.0 | 961.7 | **100.2%** | Saturated GDDR6X; only shortlist/INT4 cuts this |
| `gemv_wo_m1_splitk` (`wo`) | 48.0 | 431.6 | **420.4** | -11.2 | 8.1% | 340.2 | 809.2 | **84.3%** | Improved from `82.1% -> 84.3%`; `-48 us` left to 95% |
| `gates_l2_fused` (was 3 kernels) | 48.0 | 331.6 | **258.0** | **-73.6** | 5.0% | ~170.0 | 658.9 | 68.7% | 144 -> 48 launches (`-22.2%`); L2-resident fusion worked |
| `decode_m1` (sliding `W=1024`) | 40.0 | 458.0 | **244.3** | **-213.7** | 4.7% | ~10-168 | *latency* | *latency* | **Biggest `w=1` win (`-46.7%`)** via single-split writethrough |
| `router_m1_warp` | 48.0 | 157.1 | **205.6** | **+48.5** | 4.0% | 14.1 | 68.6 | 7.1% | **Regression (`+30.9%`):** `4.28` vs `3.27 us`/call; revert `w=1` dispatch |
| `moe_up_compact` (MXFP8, L20..23) | 4.0 | 193.1 | **191.7** | -1.4 | 3.7% | 175.2 | 913.9 | **95.2%** | Saturated GDDR6X for MXFP8 |
| `mix_kernel` + `mix_pair_kernel` | 97.0 | 226.4 | **255.1** | +28.7 | 4.9% | ~20.0 | *latency* | *latency* | 97 tiny `2.6 us` launches/step; prime fusion target |
| `moe_down_split_fast` (MXFP8) | 4.0 | 104.2 | **103.8** | -0.4 | 2.0% | 87.6 | 843.9 | 87.9% | 4 suffix layers still on split-K path |
| `lb_decode<k8v4>` (full attn) | 8.0 | 82.2 | **57.3** | **-24.9** | 1.1% | ~2-51 | *latency* | *latency* | `-30.3%` at short ctx; register-direct P-transpose |
| Graph gap + misc (`embed`/`argmax`) | 3.0 | 65.0 | **31.0** | **-34.0** | 0.6% | - | - | - | `23.7 us` graph gap (`0.46%`) + `7.3 us` misc |
| **TOTAL (`w = 1` Decode)** | **437** | **5,536.9** | **5,196.5** | **-340.4** | **100%** | **~4,021** | **773.7** | **80.6%** | **`+6.55%` steady-state; `1,007 us` left above GDDR6X floor** |

---

## 2. Speculative Decode (`w = 2 / 4 / 8`, DSpark ON, Eager `--no-cuda-graphs`)

- **Round Latency Breakthrough (`w = 8` cut by `-1.94 ms/round`):**
  - **`w = 2`** (`77/97` = `79.4%`): GPU sum `7,620 -> 7,019 us` (**`-601 us`**, `-7.9%`; eager wall `7,331 us`).
  - **`w = 4`** (`14/97` = `14.4%`): GPU sum `9,724 -> 8,962 us` (**`-762 us`**, `-7.8%`; eager wall `9,287 us`).
  - **`w = 8`** (`6/97` = `6.2%`): GPU sum `14,265 -> 12,324 us` (**`-1,941 us`**, **`-13.6%`**; eager wall `12,643 us`; `483` launches vs `596` in R0). With CUDA graphs ON, `w = 8` is already **`~12.0 ms/round`**.
- **Why `bench-v3` `short+code` is `274.9 tok/s` (not `350+` yet):**
  - `79.4%` of steady-state rounds still execute at `w = 2` (`2.34 tok/verify` short+code vs `2.32` in R0; `2.44` agent vs `2.56` in R0).
  - Although `S1-01` embedded the real 65K corpus-frequency `draft_shortlist.bin`, two factors capped acceptance: (a) `k_shortlist_rows` remains `32,768` and `use_int4_` quantized the drafter from FP8 to INT4 (`g64`), trading slight draft accuracy for `-295 us` speed and `500K` VRAM fit, and (b) `spec.cpp` still uses a static per-token confidence gate `k_default_spec_threshold = 0.8f`. At Round-1 latencies, upgrading `w=2 -> w=4` costs only `+1.94 ms` (`+27.7%`), and `w=4 -> w=8` costs only `+3.36 ms` (`+37.5%`), so `0.8f` aborts far too aggressively.

| Subsystem / Kernel | Calls | R1 Avg (`us`) | `w=2` (`us`) | `w=4` (`us`) | R0 `w=8` (`us`) | R1 `w=8` (`us`) | `w=8` Delta | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `moe_up_compact` (NVFP4) | 44.0 | 2,211.7 | 1,918.1 | 2,831.0 | 4,594.6 | **4,534.6** | -60.0 | **#1 `w=8` bottleneck (`36.8%` of round)** |
| `moe_down_fused_compact` (NVFP4) | 44.0 | 1,179.1 | 1,030.2 | 1,495.6 | 2,443.5 | **2,350.9** | **-92.6** | **#2 `w=8` bottleneck (`19.1%` of round)** |
| `wproj` (`gemv_vec` @ `w=2`, `gemv_mma` @ `w=4/8`) | 48.0 | 1,203.5 | 1,188.1 | 1,262.3 | 1,198.0 | **1,264.1** | **+66.1** | **Regression in `gemv_mma` (`755 GB/s`, `78.6%` ceil)** |
| `moe_up_compact` (MXFP8, L20..23) | 4.0 | 351.0 | 298.6 | 467.4 | 793.7 | **752.2** | -41.5 | 4 suffix layers = `14.2%` of total MoE Up at `w=8` |
| `gates_l2_fused` | 48.0 | 343.7 | 304.4 | 427.7 | 760.6 | **652.3** | **-108.3** | 144 -> 48 launches (`-14.2%` at `w=8`) |
| `gemv_mma` (`unembed`) | 1.0 | 506.9 | 505.9 | 511.0 | 502.0 | **509.6** | +7.6 | Reads all 201K rows (`911 GB/s`); unpruned |
| `decode_tc` (sliding spec attn) | 40.0 | 358.2 | 340.8 | 399.6 | 678.8 | **485.5** | **-193.3** | **`-28.5%` at `w=8`** via writethrough + merge |
| `gemv_wo_mma9` (`wo`) | 48.0 | 437.1 | 436.2 | 436.1 | 456.3 | **451.3** | -5.0 | `754 GB/s` (`78.6%` ceiling) |
| `moe_down_split_fast` (MXFP8) | 4.0 | 186.0 | 159.6 | 246.0 | 403.6 | **384.6** | -19.0 | 4 suffix layers still on split-K |
| `mix` + `mix_pair` | 97.0 | 285.3 | 284.6 | 289.7 | 410.0 | **286.1** | **-123.9** | `-30.2%` at `w=8`, still 97 tiny launches |
| **DSpark Drafter** (INT4 + Markov) | 40.0 | **266.3** | 266.1 | 267.0 | 563.7 | **268.4** | **-295.3** | **`-52.4%` (`-295 us/rnd`)**, beat `317 us` FP8 floor |
| `router_fast` | 48.0 | 205.4 | 202.7 | 210.9 | 525.0 | **226.8** | **-298.2** | **`-56.8%` (`-298 us/rnd`)** at `w=8` |
| `lb_decode<k8v4>` (full spec attn) | 8.0 | 72.8 | 64.2 | 94.9 | 236.9 | **131.7** | **-105.2** | **`-44.4%` at `w=8`**; lifted 224K decode `+14.3%` |
| Misc (`embed`, `verify_*`, `argmax`) | 8.0 | 20.4 | 19.6 | 22.5 | - | **26.2** | - | - |
| **Pure Verify + Draft GPU Sum** | **483** | **7,627.6** | **7,019.0** | **8,961.7** | **14,265** | **12,324.3** | **-1,940.7** | **`w=8` graphed is now `~12.0 ms` (`500 tok/s` contour)** |

---

## 3. Prefill (`32K`, `14 x 2048`-Token Chunks, `int8 + k8v4`)

- **Clean GPU Wall (`nsys`):** `181.69 -> 174.30 ms/chunk` (`11,181 -> 11,750 tok/s`, **`+5.09%`**; `bench-v3` 3-run mean `11,094 -> 11,551 tok/s`, `+4.12%`, **`+7.26%` faster than `ingine` `10,769 tok/s`**).
- **Roofline Utilization:** **`53.3%`** of 32K BF16 real-shape ceiling (`22,026 tok/s`), **`27.9%`** of FP8-Hybrid ceiling (`42,160 tok/s`).
- **Native FP8 TC Dense Impact (`S1-06`):** Dense `wproj/wo` GEMMs fell **`44.9%`** (`20,999 -> 11,573 us/chunk`). After subtracting the 3 new conversion/scaling kernels (`unpack_int8_to_fp8` `2,185` + `quantize_act_fp8` `1,618` + `scale_bf16` `1,302` = `5,105 us`), net dense prefill dropped **`-7,616 us/chunk` (`-31.3%`)** vs R0 `24,294 us` (`cutlass BF16` + `dequant_8bit_rows`).

| Kernel / Subsystem | Calls/Chunk | R0 (`us`) | R1 (`us`) | Delta (`us`) | `%` Chunk | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| `moe::wgemm_fast<NVFP4, Up>` | 44.0 | 44,096 | **44,519** | +423 | 25.5% | **#1 prefill bottleneck:** BF16-dequant MMA (`~166 TF`, `26%` FP8 TC) |
| `moe::wgemm_fast<NVFP4, Down>` | 44.0 | 24,903 | **25,172** | +269 | 14.4% | **#2 prefill bottleneck:** BF16-dequant MMA (`~147 TF`, `23%` FP8 TC) |
| `lb_prefill<k8v4>` (full attn) | 8.0 | 18,705 | **16,883** | -1,822 | 9.7% | Linear with KV depth; dominant by 224K-500K |
| `prefill_attn` (sliding `W=1024`) | 80.0 | 16,540 | **16,606** | +66 | 9.5% | `~68 TF` eff. (`21%` BF16 TC); rel-bias + online softmax |
| `mix_kernel` (looped core) | 121.0 | 12,500 | **13,633** | +1,133 | 7.8% | Unfused elementwise residual mixing (`13.6 ms/chunk`) |
| **FP8 TC Dense GEMM** (`sm89_xmma_e4m3`, was BF16) | 168.0 | 20,999 | **11,573** | **-9,426** | 6.6% | **`-44.9%` GEMM time** via native FP8 TC (`~445 TF` eff.) |
| `gate_apply` + `gate_inputs` | 144.0 | 11,776 | **11,774** | -2 | 6.8% | Unfused elementwise gates (`11.8 ms/chunk`) |
| `moe::wgemm_fast<MXFP8, Up+Down>` | 8.0 | 6,926 | **7,301** | +375 | 4.2% | 4 suffix layers running BF16-dequant MMA instead of FP8 TC |
| Small BF16 GEMMs (gates/router) | 336.0 | 5,695 | **6,239** | +544 | 3.6% | Router + looped controller GEMMs |
| `unpack_int8_to_fp8` + `quantize_act_fp8` + `scale_bf16` | 288.0 | 3,295 | **5,104** | +1,809 | 2.9% | Replaces R0 `dequant_8bit_rows`; eliminated with native FP8 storage |
| `rel_logits` (sliding bias) | 88.0 | 4,698 | **4,710** | +12 | 2.7% | Unfused relative-position logit materialization |
| `moe::combine` | 48.0 | 3,975 | **3,976** | +1 | 2.3% | Unfused top-8 MoE output weighted reduction |
| Misc (`prep`, `conv`, `route`, `topk`, `splitKreduce`, gap) | ~706 | 7,586 | **6,811** | -775 | 3.9% | `1,526 us` host/launch gap + small glue kernels |
| **TOTAL (per 2048-tok Chunk)** | **2,083** | **181,694** | **174,301** | **-7,393** | **100%** | **`44.2%` MoE BF16 `wgemm` + `21.9%` Attn + `16.9%` Elementwise** |

---

## 4. Top-6 Round-2 Attack Targets (Exact Path to Clear `500 tok/s`)

Round 1 already pushed `w = 8` graphed round latency to **`~12.0 ms`** (`12.32 ms` eager GPU sum, down `-1.94 ms` from R0). Clearing **`500 tok/s`** (`2.00 ms/tok` at 4K) requires two coordinated levers:
1. **Lift acceptance and stop aborting 79% of rounds at `w=2`:** Pushing `E[a]` from `2.34 -> 5.0-6.0 tok/verify` on `w=8` rounds (`12.0 -> ~10.0 ms`) yields **`500-600 tok/s`**.
2. **Cut another `-1.8 to -2.5 ms/round` off `w=8` (`12.0 -> ~9.8 ms`)** so `500 tok/s` clears even at `E[a] = 4.9 tok/verify`.

| Rank | Target & Owned Files | Measured R1 Cost | Recoverable Gain | Impact Toward `500 tok/s` |
|---:|---|---|---|---|
| **#1** | **Fix DSpark Acceptance & Cost-Aware Width Gate (`w=2/4/8`) + Audit FP8 vs INT4 Drafter & Agent Parity** (`src/draft/cuda/dspark.cpp`, `src/model/cuda/spec.cpp`, `src/kernels/control/`) | `79.4%` of rounds abort at `w=2`; `2.34` short+code / `2.44` agent `tok/verify` (agent `262` vs `ingine` `337`) | **`+1.2 to +2.5 tok/verify`** (cost-aware width selector + 65K shortlist + FP8-vs-INT4 accuracy audit + multi-turn agent cache parity) | **`+90 to +170 tok/s` immediately** (`275 -> 370-445 tok/s` short+code; agent `262 -> 360+`; code `320 -> 450+`) - single largest lever |
| **#2** | **INT4 Dense (`wproj` + `wo`) + Shortlist-Pruned Verify `unembed` + Fix `gemv_mma` (`+66 us`) & `router_m1` (`+48.5 us`) Regressions** (`src/kernels/dense/{gemv.cu,router.cu,weight_tile.cuh}`) | `wproj + wo + unembed` = **`2,225 us/rnd`** at `w=8` (`18.1%` of round); `gemv_mma` regressed `+66 us`, `router_m1` regressed `+48.5 us` | **`-1,000 to -1,350 us/rnd`** (INT4 dense `-647 MB` = `-674 us`; pruned verify `unembed` `-380 us`; `gemv_mma` fix `-66 us`; `w=1` router fix `-48.5 us`) | Drops `w=8` floor `12.0 -> ~10.7 ms` (`+12%` on every spec round) and lifts `w=1` bare-metal `192 -> 215+ tok/s` |
| **#3** | **True Expert-Deduplicated `moe_up` + Fused `moe_down` (NVFP4 + MXFP8)** (`src/kernels/moe/{up.cu,down.cu,moe_device.cuh}`) | MoE `up + down` = **`8,022 us/rnd`** (`65.1%` of `w=8` round); `moe_down` NVFP4 still `79.8%` BW in `w=1` | **`-700 to -1,100 us/rnd`** at `w=8` (zero-redundant expert weight read across `w` tokens + persistent fused MXFP8 down + wider K-tile) | Cuts `w=8` floor `10.7 -> ~9.7 ms` - **`500 tok/s` achieved at `E[a] >= 4.85 tok/verify`** |
| **#4** | **Fuse `mix` + `mix_pair` + `gates_l2_fused` + `router_fast`** (`src/kernels/dense/{mix.cu,gates.cu,router.cu}`) | **`1,165 us/rnd`** at `w=8` (`193` launches/rnd: `gates 652 + mix 286 + router 227 us`); **`719 us`** in `w=1` | **`-350 to -500 us/rnd`** at `w=8` / **`-200 us`** in `w=1` (cut ~145 tiny launches/step) | Direct latency cut across `w=1/2/4/8` and tighter CUDA Graph footprint |
| **#5** | **Native FP8 TC `moe::wgemm` (`moe_mma=ON` on `sm_89`)** (`src/kernels/moe/wgemm.cu`) | **`76,992 us/chunk`** (**`44.2%`** of entire 32K prefill) running BF16-dequant MMA (`~160 TF` vs `513 TF` FP8 TC) | **`-35 to -45 ms/chunk`** (`11.6K -> 15-16K tok/s` at 32K prefill, `+30-40%` faster TTFT) | Unlocks FP8 TC on NVFP4/MXFP8 MoE prefill - biggest prefill lever by 3x |
| **#6** | **Fuse Prefill Elementwise (`mix` + `gates` + `combine`) + Native FP8 Weight Storage** (`src/model/cuda/prefill.cpp`, `src/kernels/dense/{mix.cu,rows.cu}`) | **`29.4 ms/chunk`** unfused elementwise (`16.9%`) + **`5.1 ms/chunk`** `unpack/quant/scale` glue (`2.9%`) | **`-15 to -20 ms/chunk`** (`15.5K -> 18-20K tok/s` at 32K prefill) | Pushes 32K prefill to `~45%` of FP8-Hybrid silicon ceiling and cuts short/agent TTFT |
