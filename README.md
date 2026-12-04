<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="sfumato seppia: bare-metal C++20 and CUDA LLM inference engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA LLM inference for Qwen4-35B-A3B and Inkling-2-Mini
</h3>

<p align="center">
| <a href="#about"><b>Why seppia</b></a> | <a href="#run-qwen4-35b-a3b-in-60-seconds"><b>Quickstart &amp; 1M Context</b></a> | <a href="#qwen4-n-gram-table-ple-000-gib-vram"><b>0 GB VRAM N-Gram</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#build"><b>Build</b></a> | <a href="#documentation"><b>Docs</b></a> |
</p>

---

> [!WARNING]
> **Super early beta.** `seppia` is under active development. Expect rough edges and breaking CLI changes.

## About

**You should not need a $30,000 datacenter GPU or a Python stack to run frontier MoEs at hardware speed.**

`seppia` is a zero-Python, single-binary C++20 and CUDA inference engine for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). It fits **1,048,576 (1M) native context** on a single 24 GiB GPU with [SealKV](https://arxiv.org/abs/2612.02036), streams Qwen4's 20B n-gram table from host RAM at **0.00 GiB VRAM**, accelerates decoding with native [DFlash2](https://github.com/z-lab/dflash) and [DSpark](https://arxiv.org/abs/2607.05147), and ships an OpenAI-compatible server with a built-in chat UI. Native Linux and Windows builds for RTX 3090 (`sm_86`), RTX 4090 (`sm_89`), and Blackwell (`sm_120a`). Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

<p align="center">
  <img alt="seppia streaming Inkling-2-Mini at 455.5 tok/s in 1x real-time on RTX 4090" src="docs/assets/seppia-demo-455tps.gif" width="100%">
</p>

<p align="center">
  <sub>1x real-time capture on one RTX 4090: 460 tokens in 1.01 s at 455.5 tok/s, 40 ms time-to-first-token, 21.5 GiB VRAM, 500K context. <a href="docs/assets/seppia-demo-455tps.mp4">Full 60 FPS MP4</a>.</sub>
</p>

---

## Run Qwen4-35B-A3B in 60 Seconds

### 1. Build (or grab a [Release binary](https://github.com/sfumato-ai/seppia/releases))

Requires CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.4+ (`12.8+` for Blackwell `sm_120a`).

```bash
git clone https://github.com/sfumato-ai/seppia.git && cd seppia
cmake --preset sm89 && cmake --build --preset sm89 -j   # presets: sm86 (3090), sm89 (4090), sm120 (5090/PRO 6000)
```

### 2. Download weights + optional `DFlash2` drafter

- **Model (`31 GB` on disk = `20 GB` weights + `11 GB` n-gram table):** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- **`DFlash2` speculative drafter (`754 MB`, optional):** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./Qwen4-35B-A3B/UD-IQ4_XS
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B/DFlash2
```

### 3. Run

*(Swap `sm89` for `sm86` on RTX 3090 or `sm120` on Blackwell.)*

**1M (`1,048,576`) native context on one 24 GiB GPU — plain (`22.0 GiB` VRAM):**

```bash
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter none --quant kv=seal2 --embed-host --ctx 1048576 --port 8003
```

**1M (`1,048,576`) native context + `DFlash2` speculative decoding (`23.0 GiB` VRAM):**

```bash
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --ctx 1048576 --port 8003
```

**Fast `262K` context + `DFlash2` (`19.9 GiB` VRAM, extra headroom):**

```bash
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --ctx 262144 --port 8003
```

Open `http://127.0.0.1:8003` for the built-in chat UI or point any OpenAI-compatible client at `http://127.0.0.1:8003/v1`.

### Run Inkling-2-Mini

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini

# Native DSpark + SealKV (512K context, 18.7 GiB VRAM)
./build/sm89/seppia serve ./Inkling-2-Mini --drafter hybrid --quant kv=seal2,dense=int8 --ctx 524288 --port 8003

# DFlash2 drafter (262K context, 18.9 GiB VRAM)
./build/sm89/seppia serve ./Inkling-2-Mini --drafter dflash2 --drafter-path ./Inkling-2-Mini-DFlash2 \
  --quant kv=seal2,dense=int8 --ctx 262144 --port 8003
```

---

## Qwen4 N-Gram Table (PLE): `0.00 GiB` VRAM

Qwen4-35B-A3B ships with a **20.5B-parameter per-layer n-gram embedding table** (`11 GB` in shard 2).

- **VRAM:** `0.00 GiB`. It stays off the GPU completely.
- **Host RAM:** `~11 GB` of system RAM via read-only hugepage `mmap` with zero startup copy. Active rows stream over PCIe overlapped behind layer 0 (`0.005 ms` GPU cost).
- **Setup:** Automatic. Keep `00001-of-00002.gguf` and `00002-of-00002.gguf` in the same folder and pass shard 1 to `seppia`. To load shard 2 from another path, pass `--ple-path /path/to/ple.gguf`.

---

## Benchmarks

- **Dataset:** [`Francesco/llm-serving-bench`](https://huggingface.co/datasets/Francesco/llm-serving-bench) (`v3.3`)
- **Runner code:** [`src/cli/bench.cpp`](src/cli/bench.cpp) and [`src/cli/bench_suite.cpp`](src/cli/bench_suite.cpp) — reproduce with `./build/sm89/seppia bench MODEL --suite short` or `--suite code`

<p align="center">
  <img src="docs/assets/fig_seppia_vs_sglang.png" alt="seppia on 1x RTX 4090 vs SGLang on 1x H200 and Qwen4 1M Native Context" width="100%">
</p>

All `seppia` runs below were measured on idle local **RTX 4090 (`24 GiB`, `sm_89`)** and **RTX 3090 (`24 GiB`, `sm_86`, `300 W`)** GPUs with `tokens=256`, `temperature=0.0`, `kv=seal2`, and CUDA Graphs enabled.

*Metric key: **tok/s** = decode throughput in tokens per second (higher is better); values in parentheses are accepted tokens per verify step (**tok/verify**, higher is better).*

### Qwen4-35B-A3B (`UD-IQ4_XS`, `kv=seal2`, `--embed-host`, `0.00 GiB` N-Gram VRAM)

#### RTX 4090 (24 GiB)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 18.9 GiB | 8.4 s | 183.1 tok/s | 184.3 tok/s | 182.3 tok/s | 182.8 tok/s |
| `DFlash2` (`--effort none`) | 19.9 GiB | 9.2 s | 154.9 tok/s (1.90) | 173.6 tok/s (2.25) | **280.7 tok/s** (3.60) | **307.3 tok/s** (3.86) |
| `DFlash2` (`--effort low`) | 19.9 GiB | 9.7 s | **185.2 tok/s** (2.28) | 177.7 tok/s (2.22) | — | **338.9 tok/s** (4.23) |

With `--ctx 1048576` (QSA sparse prefill + `seal2`), `seppia` boots in `7.8 s` using `22.0 GiB` VRAM (`23.0 GiB` with `DFlash2`), passes **`2/2` needle recall** at `1,009,499` and `1,009,494` tokens (`25%` and `75%` depth), and decodes at **`97.5–100.9 tok/s`** at full 1M depth.

#### RTX 3090 (24 GiB, 300 W)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 19.2 GiB | 4.8 s | **123.3 tok/s** | **122.1 tok/s** | 121.0 tok/s | 120.5 tok/s |
| `DFlash2` (`--effort none`) | 20.2 GiB | 5.0 s | 71.8 tok/s (1.91) | 80.1 tok/s (2.26) | **129.0 tok/s** (3.53) | **130.7 tok/s** (3.59) |

At `--ctx 1048576`, RTX 3090 boots in `4.8 s` using `22.4 GiB` VRAM (`118.5–122.3 tok/s` short-prompt decode).

### Inkling-2-Mini (`NVFP4 + MXFP8`, `kv=seal2,dense=int8`, `ctx=262,144`)

#### RTX 4090 (24 GiB)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 18.3 GiB | 6.3 s | 208.6 tok/s | 208.1 tok/s | 206.3 tok/s | 208.0 tok/s |
| `DSpark` (`--drafter hybrid`) | 18.7 GiB | 4.7 s | **248.3 tok/s** (1.82) | 308.8 tok/s (2.59) | 310.6 tok/s (2.47) | 331.1 tok/s (2.81) |
| `DFlash2` (`--drafter dflash2`) | 18.9 GiB | 4.5 s | 239.4 tok/s (2.99) | **388.5 tok/s** (4.99) | **328.4 tok/s** (4.10) | **407.4 tok/s** (5.17) |

#### RTX 3090 (24 GiB, 300 W)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 18.6 GiB | 17.1 s | 162.7 tok/s | 161.1 tok/s | 159.2 tok/s | 159.5 tok/s |
| `DSpark` (`--drafter hybrid`) | 19.0 GiB | 8.5 s | **198.6 tok/s** (1.85) | **237.2 tok/s** (2.55) | **241.0 tok/s** (2.50) | **255.4 tok/s** (2.80) |

On RTX 4090, `Inkling-2-Mini` with `seal2` + Hybrid `DSpark` + `int8` Vision fits `1,048,576` tokens in `22.4 GiB` (`108.5 tok/s` at 802K depth), and plain `seal2` reaches **`1,400,000`** tokens in `23.4 GiB`. See [docs/sealkv.md](docs/sealkv.md) for full curves and KL fidelity tables.

---

## Build

```bash
cmake --preset dev && cmake --build --preset dev -j    # multi-arch sm_86 + sm_89 + sm_120 -> ./build/dev/seppia
cmake --workflow --preset cpu-tests                    # CPU unit tests, no GPU needed
```

Every `sm_86` and `sm_89` kernel is verified at zero register spills (`STACK:0 LOCAL:0`) via `cuobjdump`.

CLI commands: `seppia serve`, `seppia bench`, `seppia validate`, and `seppia suffix-build`. Run `seppia <cmd> --help` for full quantization, KV parking, NVMe spill, and vision streaming flags.

## Documentation

- [Architecture Design](DESIGN.md) · [Module Map](docs/MODULES.md) · [SealKV Benchmarks](docs/sealkv.md) · [Roofline Ceilings](docs/ceilings.md) · [Perf Engineering](docs/PERF_ENGINEERING.md) · [Coding Style](docs/CODING_STYLE.md)

## References

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2](https://github.com/z-lab/dflash) · [DSpark](https://arxiv.org/abs/2607.05147) · [SuffixDecoding](https://arxiv.org/abs/2411.04975)
- [SealKV](https://arxiv.org/abs/2612.02036) · [TurboQuant](https://arxiv.org/abs/2504.19874) · [FlashAttention-2](https://arxiv.org/abs/2307.08691) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [llm-serving-bench](https://huggingface.co/datasets/Francesco/llm-serving-bench) · [tela](https://github.com/sfumato-ai/tela)

Built by Sfumato AI at [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia).
