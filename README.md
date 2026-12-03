<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="seppia: bare-metal C++20 and CUDA inference engine for Inkling-2-Mini" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA inference engine for Inkling-2-Mini
</h3>

<p align="center">
| <a href="#build"><b>Build</b></a> | <a href="#usage"><b>Usage</b></a> | <a href="#modes-and-caches"><b>Modes &amp; Caches</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#quality"><b>Quality</b></a> | <a href="#documentation"><b>Docs</b></a> | <a href="#references"><b>References</b></a> |
</p>

---

`seppia` is a single-binary C++20 and CUDA inference engine for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with zero Python runtime dependencies. It runs on RTX 3090, RTX 4090, and RTX 5090, and fits up to 1,000,256 context tokens on a single 24 GB GPU.

Three commands are built into the binary. `seppia serve` runs an OpenAI-compatible HTTP/SSE server and embedded chat UI. `seppia bench` runs throughput sweeps and `llm-serving-bench v3.3`. `seppia validate` verifies full-vocabulary logits, greedy paths, and speculative invariance against BF16.

Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

## Highlights

- Zero register spills across all 3,010 compiled `sm_89` kernels with `STACK:0 LOCAL:0` verified via `cuobjdump`.
- OpenAI-compatible `/v1/chat/completions` streaming server, multi-turn GPU KV prefix reuse, and embedded web UI.
- Native [DSpark](https://arxiv.org/abs/2607.05147) speculative decoding with CUDA 12.8 conditional switch graphs, 8-node tree verification, and custom `--drafter-path` loading.
- [TurboQuant](https://arxiv.org/abs/2504.19874) Gaussian Lloyd-Max KV codecs: `tq4` matches `int4` decode speed with 15.0% lower KL drift from BF16, and `tq3` fits 1,000,256 context tokens in 22.97 GiB VRAM with `--drafter none`.
- Pinned-host streaming vision tower using 0.00 MiB of permanent VRAM, running 512K context, DSpark, and vision together on a 24 GB GPU.
- On-disk quantized dense weight cache, pinned host-RAM KV parking, and optional NVMe KV spill.

## Build

Requirements: CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.4+, or CUDA 12.8+ for conditional graph capture. Python is only used by optional test and quality-gate scripts, never by the engine binary.

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia

# Single-architecture build: sm86 for RTX 3090, sm89 for RTX 4090, sm120 for RTX 5090
cmake --preset sm89
cmake --build --preset sm89 -j

# Multi-architecture build for sm_86, sm_89, and sm_120
cmake --preset dev
cmake --build --preset dev -j

# CPU unit tests without CUDA or a GPU
cmake --workflow --preset cpu-tests
```

Download the base checkpoint from Hugging Face:

```bash
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini
```

### Supported GPUs and Profile Defaults

| GPU | Arch | CMake Preset | Default Dense / KV | Default Context | Default Drafter | Embed Host | Default Vision |
|---|---|---|---|---:|---|---|---|
| RTX 3090 | `sm_86` | `sm86` | `int8` / `k8v4` | `auto` up to `512,000` | `dspark` | on | off |
| RTX 4090 | `sm_89` | `sm89` | `int8` / `k8v4` | `auto` up to `512,000` | `dspark` | on | off |
| RTX 5090 | `sm_120` | `sm120` | `fp8` / `fp8` | `262,144` | `dspark` | off | on |

## Usage

### Serve

Start the OpenAI-compatible server and built-in chat UI on port `8003`:

```bash
# RTX 4090 overriding KV cache to TurboQuant tq4 with DSpark enabled
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --spec

# Load custom DSpark drafter weights with zero-VRAM vision enabled
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4,vision=int8 \
  --spec \
  --drafter-path /path/to/best_mtp.safetensors \
  --vision

# 1M context on a single 24 GB GPU using 3-bit TurboQuant KV cache
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=tq3 \
  --drafter none \
  --ctx 1000256

# Serve a GGUF checkpoint with an optional vision mmproj sidecar
./build/sm89/seppia serve ./inkling-2-mini-q4_k.gguf \
  --vision \
  --vision-path ./mmproj-inkling-2-mini.gguf
```

Query the running server with any OpenAI client or `curl`:

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Write a minimal CUDA vector add kernel."}],
    "max_tokens": 256
  }'
```

### Benchmark and Validate

```bash
# Run llm-serving-bench v3.3; prompt files auto-download on first run
./build/sm89/seppia bench ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --spec \
  --suite v3

# Run plain long-context sweep at 4K, 32K, 224K, and 500K
./build/sm89/seppia bench ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --drafter none \
  --suite long \
  --lengths 4K,32K,224K,500K

# Direct C++ logit verification against a recorded BF16 reference
./build/sm89/seppia validate ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --compare-logits ./ref_bf16.bin

# Optional Python wrapper running full KL, Top-1, answer, and 4K/32K recall checks via seppia validate
python3 scripts/quality_gate.py \
  --binary ./build/sm89/seppia \
  --model ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --with-long
```

## Modes and Caches

### Serving Modes, Drafters, and KV Codecs

| Mode | CLI Flags | KV Size | 512K VRAM on 4090 | Best For |
|---|---|---:|---:|---|
| Plain decode, high fidelity | `--quant dense=int8,kv=k8v4 --drafter none` | `12.125 KiB/tok` | `23,587 MiB` | Baseline without speculation |
| Plain decode, TurboQuant 4-bit | `--quant dense=int8,kv=tq4 --drafter none` | `8.125 KiB/tok` | `21,587 MiB` | Long context, lower KL than `int4` |
| Plain decode, TurboQuant 3-bit | `--quant dense=int8,kv=tq3 --drafter none` | `6.125 KiB/tok` | `20,595 MiB` | Fastest 500K plain decode and 1M context |
| Native 1M context on 24 GB | `--quant dense=int8,kv=tq3 --drafter none --ctx 1000256` | `6.125 KiB/tok` | `23,523 MiB` at 1M | Maximum context on one 24 GB GPU |
| Stock DSpark, default 4090 | `--quant dense=int8,kv=k8v4 --spec` | `12.125 KiB/tok` | `23,839 MiB` | Default balanced serving |
| Stock DSpark + TurboQuant 4-bit | `--quant dense=int8,kv=tq4 --spec` | `8.125 KiB/tok` | `22,083 MiB` | Fast short and 500K serving, saves 1.7 GiB vs k8v4 |
| Custom DSpark + TurboQuant 4-bit | `--quant dense=int8,kv=tq4 --spec --drafter-path <mtp>` | `8.125 KiB/tok` | `22,083 MiB` | Domain-tuned drafter checkpoints |
| Multimodal with vision | `--quant dense=int8,kv=tq4,vision=int8 --spec --vision` | `8.125 KiB/tok` | `22,083 MiB` static | Images + 512K context + DSpark on 24 GB |
| N-gram lookup drafter | `--drafter ngram` | per KV codec | `0 MiB` draft | Zero-weight verbatim prompt matching |

### Memory Tiers and Caches

| Cache or Tier | CLI Flag | Storage | Role |
|---|---|---|---|
| Quantized dense weight cache | `--qcache-dir DIR`, `--no-qcache` | Local disk | Skips re-quantizing dense weights on boot; 1.50x faster startup on warm hit |
| GPU KV prefix reuse | Enabled automatically | GPU VRAM | Reuses matching prompt prefixes across turns; 84.0% reuse on 24-turn Agent suite |
| Pinned host-RAM KV parking | `--kv-host-budget SIZE\|auto\|off` | Pinned host RAM | Parks inactive conversation KV caches off GPU; controlled by `--min-park-tokens` |
| NVMe disk KV spill | `--kv-disk-dir DIR --kv-disk-budget SIZE` | Local NVMe | Optional cold tier for evicted parked KV sessions keyed by model and KV format |
| Host-pinned embedding table | `--embed-host`, `--no-embed-host` | Pinned host RAM | Keeps the BF16 token embedding table off VRAM on 24 GB GPUs |
| Streaming vision weights | `--vision --quant vision=int8` | Pinned host RAM | 2-stage ping-pong streaming keeps permanent vision VRAM at 0.00 MiB |

### Per-Component Quantization Formats

| Component | Supported `--quant` Formats | Notes |
|---|---|---|
| `dense` | `bf16`, `fp8`, `int8`, `int4`, `q4_0`, `q5_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`, `mxfp4` | Default `int8` on 3090 and 4090, `fp8` on 5090 |
| `kv` | `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3` | `tq4` and `tq3` apply Gaussian Lloyd-Max over signed FWHT-128 |
| `vision` | `auto`, `bf16`, `fp8`, `int8` | 128-group W8A16 streaming encoder with FP32 TwoSum LayerNorm |

Run `seppia <command> --help` for the complete flag reference.

## Benchmarks

All numbers below were measured on an idle NVIDIA RTX 4090 running `Inkling-2-Mini` with `dense=int8` and CUDA Graphs active. Metric key: `tok/s` is tokens per second, higher is better; `TTFT` is time to first token, lower is better.

### Short, Code, and Agent Throughput

Measured with `llm-serving-bench v3.3` at `ctx=512000`.

| Configuration | Workload | Decode tok/s | Median or Follow-up TTFT |
|---|---|---:|---:|
| Plain decode, `--drafter none`, `k8v4` | Short + Code, 80 prompts | `207.0` | `44.2 ms` |
| Stock DSpark, `k8v4`, low effort | Short + Code, 80 prompts | `295.0` | `44.6 ms` |
| Stock DSpark, `k8v4`, high effort | Short + Code, 80 prompts | `296.7` | `44.6 ms` |
| Stock DSpark, `k8v4`, low effort | HumanEval, 20 prompts | `352.9` | `47.6 ms` |
| Stock DSpark, `k8v4`, high effort | Agent, 3 sessions, 24 turns | `335.3` | `78.8 ms` follow-up |
| Stock DSpark, `tq4`, low effort | Short + Code, 80 prompts | `308.7` | `44.4 ms` |
| Stock DSpark, `tq4`, low effort | HumanEval, 20 prompts | `369.1` | `47.6 ms` |
| Stock DSpark, `tq4`, low effort | Agent, 3 sessions, 24 turns | `336.2` | `80.6 ms` follow-up |
| Custom 10K Claude-Code DSpark, `tq4`, low effort | Short + Code, 80 prompts | `318.9` | `44.4 ms` |
| Custom 10K Claude-Code DSpark, `tq4`, low effort | HumanEval, 20 prompts | `382.1` | `47.6 ms` |
| Custom 10K Claude-Code DSpark, `tq4`, low effort | Math reasoning, 10 prompts | `390.1` | `40.2 ms` |
| Custom 10K Claude-Code DSpark, `tq4`, low effort | Agent, 3 sessions, 24 turns | `344.2` | `80.5 ms` follow-up |

### Long Context Scaling with Stock DSpark

Measured with `llm-serving-bench v3.3` using `dense=int8`, `kv=k8v4`, `ctx=512000`, and stock DSpark:

| Window | Prompt Tokens | Prefill tok/s | Decode tok/s | Follow-up TTFT | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `4K` | `1,993` | `12,903` | `329.7` | `56.1 ms` | `23,839 MiB` |
| `32K` | `28,958` | `12,494` | `324.3` | `73.6 ms` | `23,839 MiB` |
| `224K` | `226,740` | `8,154` | `229.2` | `184.1 ms` | `23,839 MiB` |
| `500K` | `501,469` | `5,434` | `173.1` | `294.4 ms` | `23,839 MiB` |

### TurboQuant KV Codec Scaling

Plain decode comparison using `--drafter none`, `ctx=512000`, and `runs=1` across `k8v4`, `int4`, `tq4`, and `tq3`, plus native `1M` context allocation on `tq3` and 500K DSpark throughput:

| Metric | `k8v4` | `int4` | `tq4` | `tq3` |
|---|---:|---:|---:|---:|
| KV footprint per token | `12.125 KiB` | `8.125 KiB` | `8.125 KiB` | `6.125 KiB` |
| 4K plain decode | `201.5 tok/s` | `201.8 tok/s` | `201.7 tok/s` | `203.8 tok/s` |
| 32K plain decode | `188.6 tok/s` | `192.8 tok/s` | `192.9 tok/s` | `196.8 tok/s` |
| 224K plain decode | `127.0 tok/s` | `145.1 tok/s` | `145.0 tok/s` | `157.0 tok/s` |
| 500K plain decode | `87.3 tok/s` | `107.6 tok/s` | `107.6 tok/s` | `122.3 tok/s` |
| 500K plain prefill | `5,500 tok/s` | `5,346 tok/s` | `5,167 tok/s` | `5,393 tok/s` |
| 500K DSpark decode | `135.3 tok/s` | `192.0 tok/s` | `251.0 tok/s` | `167.3 tok/s` |
| Peak VRAM at 512K plain | `23,587 MiB` | `21,587 MiB` | `21,587 MiB` | `20,595 MiB` |
| Peak VRAM at 512K DSpark | `23,839 MiB` | `22,083 MiB` | `22,083 MiB` | `21,091 MiB` |
| 1M ctx decode at 802K depth | OOM | OOM | OOM | `98.1 tok/s` in `23,523 MiB` |

At 500K plain decode, `tq4` is 23.2% faster than `k8v4` while freeing 2,000 MiB of VRAM, and `tq3` is 40.0% faster than `k8v4` while freeing 2,992 MiB. `tq4` prefill at 500K is 3.3% slower than `int4` because of register table lookups in compute-bound prefill. The 1M `tq3` run allocated `ctx=1,000,256` natively in VRAM with zero host parking and measured `3,932 tok/s` prefill and `98.1 tok/s` decode at 801,758 prompt tokens, which is the maximum length of `long.jsonl`.

### Vision Tower

With `--vision --quant vision=int8`, the vision encoder streams 128-group W8A16 weights from pinned host RAM using single-launch [FlashAttention-2](https://arxiv.org/abs/2307.08691) and FP32 TwoSum LayerNorm. On RTX 4090, static vision VRAM drops from 610 MiB to 0.00 MiB, and encoding runs 2.07x to 4.83x faster than BF16 at 0.9993 to 0.9999 cosine similarity. Running 512K context with `k8v4`, DSpark, and `vision=int8` together fits in 23,837 to 24,007 MiB.

## Quality

Full-vocabulary logit fidelity and long-context needle recall against unquantized BF16 across the 200,058-token vocabulary on RTX 4090 with `dense=int8`, measured by `scripts/quality_gate.py`. Lower KL divergence is closer to BF16. Higher Top-1 agreement and cosine similarity are better.

| KV Format | Mean KL | Max Stage KL | Top-1 Agreement | Cosine | Exact Answers | 4K & 32K Recall |
|---|---:|---:|---:|---:|---:|---:|
| `k8v4` | `0.00199` | `0.02889` | `98.15%` | `0.999814` | `8/8` | `2/2` |
| `int4` | `0.00327` | `0.04741` | `98.15%` | `0.999704` | `8/8` | `2/2` |
| `tq4` | `0.00278` | `0.04552` | `100.00%` | `0.999731` | `8/8` | `2/2` |
| `tq3` | `0.01205` | `0.10262` | `96.30%` | `0.999462` | `8/8` | `2/2` |
| Gate bar | `<= 0.02` | `<= 0.25` | `>= 92%` | `>= 0.995` | `8/8` | `2/2` |

`tq4` cuts Mean KL by 15.0% relative to `int4` at the same memory footprint and matches BF16 Top-1 on 54 of 54 checked steps. The table above reports Check 1 quantization fidelity and Check 3 long-context recall; Check 2 speculative invariance shows 1 to 3 preexisting `dense=int8` tie-margin flips across all four KV codecs.

## Documentation

- [Architecture Design](DESIGN.md)
- [Module Map](docs/MODULES.md)
- [Hardware Roofline Ceilings](docs/ceilings.md)
- [Performance Engineering & `perf_lint`](docs/PERF_ENGINEERING.md)
- [Coding Style](docs/CODING_STYLE.md)

## References

| Work | Link | Role in `seppia` |
|---|---|---|
| Inkling-2-Mini | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Target MoE multimodal model and DSpark drafter |
| TurboQuant | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | Rotated Gaussian Lloyd-Max `tq4` and `tq3` KV codecs |
| DSpark | [arXiv:2607.05147](https://arxiv.org/abs/2607.05147) | Semi-autoregressive parallel block drafter with Markov head |
| FlashAttention-2 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Single-launch tiled attention for prefill and vision encoder |
| SuffixDecoding | [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Reference design for next-round hybrid suffix tree speculation |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF container format compatibility |
| tela | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) | Sibling C++20 and CUDA video and image inference engine |

## License

Built by Sfumato AI at [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia). Repository license terms are pending public release; Inkling-2-Mini model weights remain subject to their upstream Thinking Machines license.
