# Round-0 Kernel Attribution & Top-6 Round-1 Attack Targets (RTX 4090 `sm_89`)

> **Author:** `S0-08` (Round-0 Integrator & The Roofline Physicist, Part 2) · **Hardware:** NVIDIA GeForce RTX 4090 (`sm_89`, 128 SMs, 72 MiB L2, 400 W)  
> **Reference Ceilings (`docs/ceilings.md`):** GDDR6X Read **`959.60 GB/s`** · L2 (`<=64 MiB`) **`5,036.7 GB/s`** · INT8 TC **`675.8 TOPS`** · FP8 TC **`639.8 TFLOPS`** (`513.3` real-shape) · BF16 TC **`329.9 TFLOPS`** (`242.4` real-shape).  
> **Profiling Method:** Steady-state `nsys` (`2026.3.2`) `cuda_gpu_trace` windows strictly isolated from model load, warmup, and prompt prefill (`plain_w1` with `--cuda-graph-trace=node` over 60 steady-state decode steps; `dspark_w8` eager over 60 steady-state verify rounds; `prefill_4k` 2×2048 chunks; `prefill_32k` 16×2048 chunks), combined with exact first-principles byte/FLOP roofline attribution from `docs/ceilings.md`.  
> **Note on `ncu` & CUDA 13.4 Graph Trace:** `nsys --cuda-graph-trace=node` succeeded cleanly on plain decode (`28.6 µs` graph launch overhead = `0.5%`), while CUPTI graph-node injection on multi-graph DSpark hit `cudaErrorIllegalAddress` (clean outside `nsys`), so DSpark per-kernel timings come from `--no-cuda-graphs` (`4.4%` eager gap). Targeted `ncu` kernel-replay stalled on 24 GiB VRAM save/restore and caused a host SSH timeout; hardware bottleneck classifications below pair exact `nsys` kernel timings with measured `docs/ceilings.md` DRAM/L2/TC ceilings.

---

## 1. Bare-Metal Decode (`w = 1`, `int8 + k8v4`, CUDA Graph ON)

- **Measured Steady-State Step:** **`5,536.9 µs/step`** (`180.6 tok/s`; `bench-v3` 70-prompt short+code: **`178.0 tok/s`**, `5.62 ms/tok`), `533` kernel calls/step.
- **CUDA Graph Launch Gap:** **`28.6 µs/step`** (**`0.5%`**) — graph capture already eliminates eager launch overhead.
- **Gap to Silicon Roofline (`4,020.6 MB / 959.6 GB/s = 4,190 µs/step`):** **`1,347 µs/step`** (`75.7%` of GDDR6X ceiling; consistent across 4K/32K/224K depths: `1.45 / 1.44 / 1.63 ms` fixed overhead above GDDR6X floor).

| Kernel | Calls/Step | `µs`/Step | `%` Step | Exact Bytes (`MB`) | Achieved BW (`GB/s`) | `%` of 4090 Ceiling (`959.6 GB/s`) | Primary Bottleneck / Stall Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---|
| `moe_up_fast_kernel` (NVFP4, layers 0..19) | 44.0 | **1,204.6** | 21.87% | 1,051.1 | **872.6** | **90.9%** | Near GDDR6X roof; NVFP4 nibble/scale unpack + tail waves |
| `gemv_m1_kernel<INT8,2304,ProjEpi>` (`wproj`) | 48.0 | **1,074.2** | 19.50% | 953.9 | **888.0** | **92.5%** | Near GDDR6X roof; INT8→FP32 dequant + 48× small launches |
| `moe_down_split_fast_kernel` (NVFP4, layers 0..19) | 44.0 | **722.8** | 13.12% | 525.5 | **727.0** | **75.8%** | **Split-K reduction + atomic/partial writeback overhead (`-175 µs` to 95%)** |
| `gemv_m1_kernel<INT8,2304,HeadEpi>` (`unembed`) | 1.0 | **486.1** | 8.82% | 464.0 | **954.5** | **99.5%** | **Saturated GDDR6X (`99.5%`) — only algorithmic reduction (shortlist/INT4) cuts this** |
| `decode_m1_kernel` (sliding attn, `W=1024`) | 40.0 | **458.0** | 8.31% | ~10–168 | *latency* | *latency-bound* | **Fixed `11.45 µs`/call kernel launch + KV-split/reduction latency at short ctx (`-220 µs`)** |
| `gemv_m1_kernel<INT8,3072,ConvEpi>` (`wo`) | 48.0 | **431.6** | 7.84% | 340.2 | **788.2** | **82.1%** | **128-SM tail-wave quantization (`2304/16 = 144` CTAs = 1.125 waves on 128 SMs!)** |
| `moe_up_fast_kernel` (MXFP8, layers 20..23) | 4.0 | **193.1** | 3.51% | 175.2 | **907.2** | **94.5%** | Near GDDR6X roof; MXFP8 weight size is `1.83×` NVFP4 |
| `router_kernel` (non-coop) | 48.0 | **157.1** | 2.85% | 14.1 | 89.8 | 9.4% | **Latency & block-reduction bound (`3.27 µs × 48`); fuse with `gates_norm`/pre-MoE** |
| `gates_down_kernel` + `gates_fg` + `gates_norm` | 144.0 | **331.6** | 6.02% | ~170 | 512.7 | 53.4% | **3 separate launches × 48 visits (`6.9 µs`/visit); fuse into 1 persistent/single-pass kernel** |
| `moe_down_split_fast_kernel` (MXFP8, layers 20..23) | 4.0 | **104.2** | 1.89% | 87.6 | **840.6** | **87.6%** | Split-K reduction tail on 128 SMs |
| `lb_decode_kernel<k8v4>` (full attn) | 8.0 | **82.2** | 1.49% | ~2–51 | *latency* | *latency-bound* | `10.28 µs`/call at short ctx; scales with `k8v4` KV at 32K–224K (`+3.1 ms` at 224K) |
| `mix_kernel` + `mix_pair_kernel` (looped core) | 101.0 | **226.4** | 4.11% | ~20 | *latency* | *latency-bound* | **101 tiny `2.2–3.2 µs` elementwise launches/step — prime fusion target** |
| Graph launch gap + misc (`embed`, `widen`, `argmax`) | ~19 | **65.0** | 1.18% | — | — | — | `28.6 µs` graph gap (`0.5%`) + tiny host/tail kernels |
| **TOTAL (`w=1` Decode)** | **533.0** | **5,536.9** | **100.0%** | **~4,021** | **726.2 eff.** | **75.7%** | **1,347 µs/step overhead split: ~715 µs tiny control/mix/router + ~300 µs attn latency + ~330 µs MoE-down/wo BW gap** |

---

## 2. Speculative Decode (`w = 2 / 4 / 8` DSpark ON, `int8 + k8v4`)

- **Critical Discovery — Verify-Width Distribution (60 steady-state `code` rounds):**
  - **`w = 2`: `41/60` rounds (`68.3%`)** · `7,620 µs` kernel sum (`8,011 µs` eager wall)
  - **`w = 4`: `15/60` rounds (`25.0%`)** · `9,724 µs` kernel sum (`10,110 µs` eager wall)
  - **`w = 8`: `4/60` rounds (`6.7%`)** · `14,265 µs` pure verify+draft kernel sum (`14.27 ms`)
- **Why `68.3%` of rounds abort at `w=2` (Root Cause of `257.2` vs `289.2 tok/s` `ingine` & `256.1` vs `337.1` Agent):**
  - Our `src/kernels/draft/shortlist.cpp` overlaps only **`50.7%` (`16,613 / 32,768`)** with `ingine`'s real corpus-frequency `draft_shortlist.bin` (missing `130` of `ingine`'s top-1,000 and `2,934` of top-10,000 tokens). When the true next token is absent from the 32K shortlist, DSpark confidence drops below `0.8` after 1–2 tokens, locking rounds into `w=2` (`2.32 tok/verify` overall, `1.80` MT-Bench, `2.56` Agent).
- **Amortization Physics Verified:** Dense `wproj` (`1,187 µs`), `wo` (`452 µs`), `unembed` (`493 µs`), and DSpark Drafter (`561 µs`) are **100% invariant** across `w=2, 4, 8`. Only **MoE `up + down`** scales steeply with `w`: `3,454 µs` (`w=2`) → `5,165 µs` (`w=4`) → **`8,236 µs` (`w=8`, `57.7%` of round!)**.

| Subsystem / Kernel | Calls/Rnd | Avg Rnd (`µs`) | `%` Avg | `w=2` (`µs`) | `w=4` (`µs`) | `w=8` (`µs`) | Achieved BW / Ceiling Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `moe_up_fast_kernel` (NVFP4, spec) | 44.0 | **2,331.3** | 25.8% | 1,912.9 | 2,871.5 | **4,594.6** | **#1 spec bottleneck (`~32.2%` of `w=8` round)**; scales with unique experts `E_unique(w)` |
| `moe_down_split_fast_kernel` (NVFP4, spec) | 44.0 | **1,285.6** | 14.2% | 1,071.5 | 1,561.9 | **2,443.5** | **#2 spec bottleneck (`~17.1%` of `w=8`)**; split-K reduction + BF16 dequant overhead |
| `gemv_mma_kernel<INT8,2304,ProjEpi>` (`wproj`) | 48.0 | **1,187.1** | 13.1% | 1,187.1 | 1,184.1 | **1,198.0** | `803 GB/s` (`83.7%` ceiling) — `113 µs` slower than `gemv_m1` (`1,074 µs`) |
| **DSpark Drafter** (`3×FP8` + `wkv` + Markov) | 58.2 | **561.1** | 6.2% | 561.1 | 560.6 | **563.7** | `541 GB/s` eff. vs `317 µs` ceiling (`56.4%`) — `244 µs` small-kernel / Markov overhead |
| `gemv_mma_kernel<INT8,2304,HeadEpi>` (`unembed`) | 1.0 | **493.7** | 5.5% | 493.0 | 493.4 | **502.0** | `940 GB/s` (`98.0%` ceiling); reads all `201K` rows for all `w` tokens (no shortlist pruning!) |
| `decode_tc_kernel` (sliding spec attn) | 40.0 | **489.0** | 5.4% | 455.9 | 528.9 | **678.8** | Latency-bound at short ctx (`11.4–17.0 µs`/call) |
| `gates_{down,fg,norm}` (spec) | 144.0 | **474.0** | 5.2% | 406.4 | 582.4 | **760.6** | Scales linearly with `w`; 144 tiny launches/round |
| `gemv_mma_kernel<INT8,3072,ConvEpi>` (`wo`) | 48.0 | **451.5** | 5.0% | 451.5 | 450.3 | **456.3** | `753 GB/s` (`78.5%` ceiling) — 128-SM tail wave |
| `moe_up_fast_kernel` (MXFP8, spec) | 4.0 | **384.4** | 4.3% | 308.3 | 483.2 | **793.7** | **198 µs/layer at `w=8`!** 4 MXFP8 layers = `17.3%` of all MoE up |
| `mix_kernel` (looped core, spec) | 99.0 | **295.0** | 3.3% | 286.8 | 286.7 | **410.0** | 99 tiny launches/round |
| `router_kernel` (spec) | 48.0 | **250.4** | 2.8% | 205.4 | 300.3 | **525.0** | Scales from `4.3 µs` (`w=2`) to `10.9 µs` (`w=8`) per visit |
| `moe_down_split_fast_kernel` (MXFP8, spec) | 4.0 | **199.2** | 2.2% | 161.4 | 247.9 | **403.6** | Split-K reduction overhead on 4 MXFP8 layers |
| `lb_decode_kernel<k8v4>` (full spec attn) | 8.0 | **122.1** | 1.4% | 100.0 | 151.8 | **236.9** | Scales with `w` and context depth (`224K`: `193.1 tok/s`) |
| **Pure Verify + Draft Kernel Sum** | **~596** | **8,524** | **100%** | **7,620** | **9,724** | **14,265** | **At `w=8` (`14.27 ms`), `E[a]=6.0` gives `420 tok/s`; hitting `500 tok/s` needs `<= 12.0 ms` (`-2.27 ms/round`)** |

---

## 3. Prefill (`4K` & `32K`, Chunk = `2048` Tokens, `int8 + k8v4`)

- **Clean GPU Wall Throughput (`nsys`):**
  - **4K (`2×2048` chunks):** `335.50 ms` (**`12,209 tok/s`**) = `48.1%` of BF16 real-shape ceiling (`25,407 tok/s`), **`23.5%` of FP8-Hybrid ceiling (`51,868 tok/s`)**.
  - **32K (`16×2048` chunks):** `2,930.65 ms` (**`11,181 tok/s`**; `bench-v3` 3-run mean **`11,094 ± 31 tok/s`**, `+3.0%` faster than `ingine` `10,769 tok/s`) = `50.4%` of BF16 real-shape (`22,026 tok/s`), **`26.3%` of FP8-Hybrid ceiling (`42,160 tok/s`)**.

| Kernel | Calls/Chunk | 4K (`µs`/Chunk) | 4K `%` | 32K (`µs`/Chunk) | 32K `%` | Achieved Compute / Bottleneck Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| `moe::wgemm_fast_kernel<NVFP4, Up>` | 44.0 | **43,439** | 26.2% | **44,096** | 24.3% | **~168 TFLOPS eff. (`51%` BF16 TC / `26%` FP8 TC)** — BF16 dequant in-loop (`moe_mma=OFF`) |
| `moe::wgemm_fast_kernel<NVFP4, Down>` | 44.0 | **24,582** | 14.8% | **24,903** | 13.7% | **~149 TFLOPS eff. (`45%` BF16 TC)** — BF16 dequant + epilogue scatter |
| `cutlass_80_s16816gemm_bf16_128x128` (`wproj`/`wo`) | 152.0 | **20,702** | 12.5% | **20,999** | 11.6% | **`~245 TFLOPS` BF16 TC (`100%` BF16 real-shape, but `48%` of FP8 TC `513 TFLOPS`!)** |
| `lb_prefill_kernel<k8v4>` (full attn) | 8.0 | **5,357** | 3.2% | **18,705** | 10.3% | Scales linearly with KV depth (`0.67 ms` @ 4K → `2.34 ms` @ 32K; dominant by 224K) |
| `prefill_attn_kernel` (sliding `W=1024`) | 80.0 | **15,150** | 9.1% | **16,540** | 9.1% | `~68 TFLOPS` eff. (`21%` BF16 TC) — `split_1024_l2` rel-bias + online softmax overhead |
| `gate_apply_kernel` + `gate_inputs_kernel` | 144.0 | **11,784** | 7.1% | **11,776** | 6.5% | **Memory-BW bound unfused elementwise gates (`11.8 ms/chunk`!)** |
| `mix_kernel` (all variants, looped core) | ~105.0 | **12,500** | 7.5% | **12,500** | 6.9% | **Unfused residual/controller mixing (`12.5 ms/chunk`)** |
| `moe::wgemm_fast_kernel<MXFP8, Up+Down>` | 8.0 | **6,975** | 4.2% | **6,926** | 3.8% | `4` MXFP8 suffix layers running BF16 dequant MMA instead of native FP8 TC |
| `rel_logits_kernel` (sliding rel-pos bias) | 88.0 | **4,733** | 2.9% | **4,698** | 2.6% | Unfused relative-position logit materialization before FlashAttention |
| `moe::combine_kernel` | 48.0 | **3,979** | 2.4% | **3,975** | 2.2% | Unfused top-8 MoE output weighted reduction (`3.98 ms/chunk`) |
| `dequant_8bit_rows_kernel` (`INT8→BF16`) | 96.0 | **3,286** | 2.0% | **3,295** | 1.8% | **Pure waste eliminated by native FP8/INT8 TC GEMMs!** |
| `ampere_s16816gemm` + `cutlass 64x64` (small GEMMs) | 288.0 | **5,668** | 3.4% | **5,695** | 3.1% | Router + looped controller GEMMs in BF16 |
| **TOTAL (per 2048-tok Chunk)** | **1,908** | **165,835** | **100%** | **181,694** | **100%** | **40.5% MoE BF16-dequant WGEMM + 19.8% unfused elementwise + 19.4% Attn + 16.5% BF16 Dense** |

---

## 4. Top-6 Round-1 Attack Targets (Ranked by Recoverable Path to `500 tok/s`)

To reach **`500 tok/s`** (`2.00 ms/tok` at 4K ctx), `docs/ceilings.md` proves we need **both** higher acceptance (`E[a] >= 5.5–6.0`) **and** round latency `T_round <= 11.5–12.0 ms` at `w=8` (currently `14.27 ms` eager / `~13.8 ms` graphed at `w=8`, and `8.0 ms` at `w=2` with only `2.32 tok/verify`).

| Rank | Target & Owned Files | Measured Cost (R0) | Recoverable Savings | Expected Impact Toward `500 tok/s` |
|---:|---|---|---|---|
| **#1** | **Restore Corpus-Frequency 65K DSpark Shortlist + Dynamic Confidence Gate** (`src/kernels/draft/shortlist.cpp`, `src/draft/cuda/dspark.cpp`) | `68.3%` of rounds abort at `w=2`; only **`2.32 tok/verify`** short+code (`257.2 tok/s`), `2.56` agent (`256.1 tok/s`) due to `50.7%` shortlist overlap with `ingine` | **`+0.8 to +1.5 tok/verify`** (shifting distribution from `w=2` to `w=4..8`) | **`+40 to +90 tok/s` immediately** (`257 → ~310–350 tok/s` short+code; agent `256 → ~340+ tok/s`) — single biggest lever before touching any math! |
| **#2** | **Re-tile & Register-Direct `moe_up` + Fused Persistent `moe_down`** (`src/kernels/moe/{up.cu,down.cu,moe_device.cuh}`) | **`2,225 µs/step`** (`40.4%`) in `w=1`; **`4,200 µs/rnd`** (`49.3%`) avg spec; **`8,236 µs/rnd`** (`57.7%`) at `w=8`! (`moe_down` only `75.8%` BW in `w=1`) | **`-250 µs` (`w=1`) / `-900 to -1,400 µs` (`w=8`)** via zero-SMEM NVFP4 unpack + fused K-tiled `moe_down` + exact single-read expert dedup across `w` tokens | Unlocks `w=8` round floor from `14.3 ms → ~12.9 ms` and pushes bare-metal `w=1` from `180 → ~189 tok/s` |
| **#3** | **Fuse `gates_{down,fg,norm}` + `router_kernel` + `mix_kernel` + `decode_m1` Tail Latency** (`src/kernels/dense/{gates.cu,router.cu,mix.cu}`, `src/kernels/attn/decode_m1.cu`) | **`715 µs/step`** (`13.0%`) in `w=1` (`293` tiny launches/step!) and **`1,696 µs/rnd`** at `w=8` (`gates 761 + router 525 + mix 410 µs`) | **`-450 µs` (`w=1`) / `-900 µs` (`w=8`)** by fusing 3 gate passes + router + looped mix into 1–2 L2-resident kernels | Cuts `w=1` step by `8.1%` (`+16 tok/s` bare-metal) and shaves **`-0.9 ms`** off every `w=8` verify round! |
| **#4** | **INT4 Dense + Shortlist-Pruned Verify `unembed` + 128-SM `wo` Split-K** (`src/kernels/dense/{gemv.cu,weight_tile.cuh}`) | `wproj + wo + unembed` = **`1,992 µs/step`** (`w=1`) and **`2,156 µs/rnd`** (`w=8`); `wo` hits `78.5%` BW (144 CTAs on 128 SMs); `unembed` reads all `201K` rows (`493 µs`) | **`-600 to -1,050 µs/round`** (`wo` split-K: `-85 µs`; INT4 dense `-853 MB` = `-889 µs`; pruned verify `unembed`: `-380 µs`) | Cuts non-MoE verify floor from `6.0 ms → ~4.8 ms`, directly clearing the `<= 12.0 ms` `500 tok/s` physics contour! |
| **#5** | **Optimize DSpark Drafter (`561 → ~330 µs/rnd`) & 500K Auto-Fit VRAM Trim (`-300 MiB`)** (`src/draft/cuda/dspark.cpp`, `src/kernels/draft/*.cu`) | DSpark takes **`561 µs/rnd`** (`56.4%` of `317 µs` ceiling) across `58` tiny launches; `auto_fit` caps at `ctx=473,936` (`500K` = `"does not fit"`) | **`-220 µs/round`** + **`+30K ctx`** (unlocking `500K` fit with DSpark ON!) | Directly improves every spec round (`+3–4%` tok/s) AND restores `500K` full-context parity on 24 GiB 4090 |
| **#6** | **Prefill FP8 TC Dense + Fused Elementwise + Fast NVFP4 `wgemm`** (`src/kernels/moe/wgemm.cu`, `src/kernels/blas/blas.cpp`, `src/kernels/dense/gates.cu`) | `32K` prefill = **`11,094 tok/s`** (`26.3%` of FP8-Hybrid ceiling): `40.5%` BF16-dequant `wgemm` + `19.8%` unfused `gates/mix/combine` + `16.5%` BF16 dense (`dequant`+cuBLAS) | **`-45 to -65 ms/chunk`** (`11.1K → 16–20K tok/s` at 32K prefill, `+50–80%` faster TTFT!) | Eliminates `dequant_8bit_rows` (`3.3 ms`), doubles dense GEMM to `513 TFLOPS` FP8 TC (`-10 ms`), and fuses `gates/mix/combine` (`-15 ms`) |
