# Seppia · Research Program Plan

## Program Goal
Complete **4 full `research-lab` optimization rounds** (Round 0 baseline + PR, then Rounds 1–4) pushing `seppia` on **RTX 4090 (`sm_89`)** toward **`500 tok/s`** — zero tricks, 100% golden/oracle parity, pure math, and maximal kernel + 72 MB L2 / HBM memory utilization.

- **Target Hardware:** RTX 4090 (`workstation-4090-remote`, `sm_89`, 128 SMs, 72 MB L2, 24 GiB GDDR6X).
- **Off-Limits Hardware:** RTX 3090 (`workstation-remote`) is **STRICTLY OFF-LIMITS / DO NOT USE**.
- **Lab Constitution:** [briefs/HOUSE.md](briefs/HOUSE.md) · **Queue & Claims:** [SCHEDULE.md](SCHEDULE.md) · **Event Log:** [LOG.md](LOG.md).

---

## Current Round · Round 0 — First Working Engine, Ceilings, Parity, `unslop` & PR
**Round 0 Goal:** Ship the first working, bit-exact, super-fast `seppia` binary on RTX 4090 (`sm_89`), measure raw silicon ceilings + `docs/ceilings.md` + baseline `nsys`/`ncu` attribution, lock CPU/L0/L1/L2 (330 golden stages)/GGUF parity, run full `unslop` (`0` `perf_lint` violations), and open the **Round 0 PR**.

| Line | Persona | Brief | Exclusive Claims | Status |
|---|---|---|---|---|
| `S0-01` | **The Roofline Physicist** | [briefs/R0/S0-01.md](briefs/R0/S0-01.md) | `docs/ceilings.md`, `results/S0-01/*` | Ready (awaiting 4090 green light) |
| `S0-02` | **The Bit-Exact Warden** | [briefs/R0/S0-02.md](briefs/R0/S0-02.md) | `results/S0-02/*` | Ready (awaiting 4090 green light) |
| `S0-03` | **The Butcher** | [briefs/R0/S0-03.md](briefs/R0/S0-03.md) | `unslop` audit + Round 0 PR | Queued after `S0-01` + `S0-02` |

---

## Baseline (RTX 4090 · `workstation-4090-remote`)
*Populated by `S0-01` (ceilings, A/A spread, untraced baseline timings, `nsys`/`ncu` attribution) and `S0-02` (bit-lock hashes, 330-stage L2 goldens, GGUF parity) upon completion of Round 0.*

| Metric | Theoretical Ceiling | Seppia Baseline (`R0`) | % of Ceiling | A/A Spread | Source |
|---|---:|---:|---:|---:|---|
| Raw GDDR6X D2D BW | 1,008 GB/s (nominal) | TBD | TBD | TBD | `results/S0-01/` |
| 72 MB L2 Resident BW | TBD | TBD | TBD | TBD | `results/S0-01/` |
| BF16 / INT8 / FP8 TC TFLOPS | TBD | TBD | TBD | TBD | `results/S0-01/` |
| Bare-Metal Decode 4K (`tok/s`) | TBD (`docs/ceilings.md`) | TBD | TBD | TBD | `results/S0-01/` |
| Speculative Decode 4K (`tok/s`) | TBD (`docs/ceilings.md`) | TBD | TBD | TBD | `results/S0-01/` |
| Prefill 4K / 32K (`tok/s`) | TBD (`docs/ceilings.md`) | TBD | TBD | TBD | `results/S0-01/` |
| Long-Context 230K / 500K (`tok/s`, Peak VRAM) | TBD (`docs/ceilings.md`) | TBD | TBD | TBD | `results/S0-01/` |
| Correctness (`cpu` / `l0` / `l1` / `l2` 330 stages / `perf_lint`) | 100% pass, 0 violations | Wave 1 `e0ea500`: 19/19 CPU, 0 lint | — | 0 (exact) | `results/S0-02/` |

---

## Planned Subsequent Rounds (Gated on Round 0 Ceilings & Attribution)
Full technical details in [docs/roadmap.md](docs/roadmap.md), scoped strictly to RTX 4090 (`sm_89`):

- **Round 1 · Decode Ceiling (4 non-overlapping lines):**
  - `S1-01` (**The PTX Plumber**): `src/kernels/moe/{up,down}.cu` — 128-SM occupancy, 0 register spills, register-direct NVFP4/INT4 unpack into MMA fragments, fused K-tiled persistent `moe::down`, BF16-pipe MXFP8 on `sm_89`.
  - `S1-02` (**The Graph Surgeon**): `src/kernels/dense/{gates,router}.cu` — non-coop L2-resident warp-radix router & MMA forget/gain eliminating ~240 `cg::this_grid().sync()` barriers/token and unlocking CUDA 12.8 conditional `SWITCH` graphs.
  - `S1-03` (**The Quant Blacksmith**): `src/kernels/dense/{gemv.cu,weight_tile.cuh}`, `src/kernels/common/fp8x.cuh` — 128-SM tail-wave `SPLITK`, fast `sm_89` BF16-FMA FP8 convert, `Q8_1` + `__dp4a` fused GGUF decode GEMV.
  - `S1-04` (**The Graph Surgeon** / **The Quant Blacksmith**): `src/kernels/common/l2.cuh`, `src/kernels/control/ops.cu`, `src/kernels/vision/vision.cu` — SASS-verified `L2::evict_first` for 72 MB L2 KV residency, CUDA 12.8 `SWITCH` verify/accept, vectorized `vision.cu`.
  - Round 1 Close: **The Butcher** (`unslop` & style audit) + **The Hanging Judge** (stack, full test tiers, interleaved A/B/A/B `bench-v3`, fresh `nsys`/`ncu` attribution).

- **Round 2 · Attention, Long-Context (230K/500K) & Residual (4 non-overlapping lines):**
  - `S2-01` (**The Wave Scheduler**): `src/kernels/attn/prefill.cu` — `cp.async` swizzled SMEM + FlashDecoding split-KV prefill + RTX 4090 `sliding_l2_split`.
  - `S2-02` (**The Wave Scheduler**): `src/kernels/attn/{kv_codec.cuh,decode_lb.cu,prefill_lb.cu,kv_turboquant.{cuh,cu}}` — `movmatrix` P transpose, split-K writethrough when `splits == 1`, 2-CTA/SM `M=1`, TurboQuant 3-bit + QJL 1-bit residual KV.
  - `S2-03` (**The Wave Scheduler**): `src/kernels/attn/{decode_m1,decode_tc}.cu` — fast `sm_89` NaN-safe `expand_v`, 128-SM split-K + writethrough, vectorized merge, single-pass scaled PV MMA for `M > 1`.
  - `S2-04` (**The PTX Plumber**): `src/kernels/dense/mix.cu` — multi-CTA channel-split `mix` breaking 1-SM bottleneck across 97 calls/token + hoisted `inv_den`.

- **Round 3 · Prefill MoE/Dense, Drafter, Head & Speculative Overlap (4 non-overlapping lines):**
  - `S3-01` (**The PTX Plumber**): `src/kernels/moe/{wgemm,route}.cu` — register `prmt` NVFP4 LUT, fast MXFP8 decode, fused `moe_combine + static_conv`, GGUF K-quant expert prefill.
  - `S3-02` (**The Graph Surgeon**): `src/kernels/draft/*`, `src/model/cuda/spec.cpp` — fast INT8 `markov_logits`, `__constant__` RoPE `inv_freq`, fused radix top-1024, `movmatrix` draft attention, 1-round-ahead CPU/GPU speculative overlap.
  - `S3-03` (**The Quant Blacksmith**): `src/kernels/blas/blas.cpp`, `src/kernels/dense/{rows,dequant}.cu` — pinned `sm_89` cuBLASLt algos, native `sm_89` FP8 TC prefill, 1-warp-per-row `gate_apply`, fused `static_conv`.
  - `S3-04` (**The Wave Scheduler**): `src/kernels/head/*` — `float4` scans over 16B-aligned `logits_stride_elems`, 16-bit monotonic softcap radix `top_k` (11→5 launches), fused greedy block-argmax.
  - Round 3 Close: **The Butcher** (`unslop`) + **The Hanging Judge** (full gate + A/B/A/B + fresh `nsys`/`ncu` + Round 3 PR).

- **Round 4 · Final 500 tok/s Silicon-Ceiling Push (driven strictly by Round 3's fresh `nsys`/`ncu` attribution):**
  - `S4-01..S4-04`: Attack the remaining top 3–4 microsecond gaps between Round 3 and `docs/ceilings.md` (MonoMoE weight-major persistent mega-kernel fusion, 72 MB L2 looped-layer `[6, 18)` pinning, PolyGraph single max-grid CUDA Graph, BitDecoding L2-swizzled 4-bit KV, and remaining launch/sync bubbles).
  - Round 4 Close: **The Butcher** (final whole-repo `unslop` + `0` `perf_lint` violations) + **The Hanging Judge** (final full `bench-v3` + GGUF + quality gate + final PR).

---

## Proven Levers
*(None yet — Round 0 baseline pending.)*

## Failed Levers (With Measured Reason)
*(None yet.)*

## Parked Ideas
- `sm_120a` block-scaled MMA paths (`*_120a.cu`) — parked until an RTX 5090 host is allocated; keep runtime dispatch intact via `gpu::Facts::has_block_scaled_mma`.
- NVMe disk KV tier (`src/tier/host/disk.{h,cpp}`) — parked until core decode/prefill/long-context hits RTX 4090 ceilings.
- N-gram CPU drafter (`src/draft/host/ngram.{h,cpp}`) — parked as a Round 3+ side quest for zero-VRAM speculative decode.
