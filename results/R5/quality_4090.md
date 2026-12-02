# Seppia Quality Gate Report — **FAIL**

- **Binary**: `/home/lurenss/inkling-lab/seppia/build-4090/seppia` | **Model**: `/home/lurenss/inkling-lab/Inkling-2-Mini` | **GPU**: `NVIDIA GeForce RTX 4090` | **Runtime**: `51.6s`

| Gate Check | Metric | Plain-English Meaning | Measured | Threshold | Status |
|---|---|---|---:|---:|:---:|
| 1. Quant Fidelity (int8+k8v4 vs BF16) | Mean KL Divergence | Average logit distribution distance from unquantized BF16 (lower = closer; 0.0000 = identical) | 0.00199 | <= 0.0200 | **PASS** |
| 1. Quant Fidelity (int8+k8v4 vs BF16) | Max Stage KL Divergence | Worst single-step logit drift from BF16 across prefill + decode (lower = better) | 0.02889 | <= 0.2500 | **PASS** |
| 1. Quant Fidelity (int8+k8v4 vs BF16) | Top-1 Greedy Agreement | Share of prefill + decode steps picking the exact same argmax token as BF16 (higher = better; 100% = identical) | 98.15% (53/54) | >= 92.0% | **PASS** |
| 1. Quant Fidelity (int8+k8v4 vs BF16) | Logit RMSE / Cosine | Full-vocab (200K tokens) root-mean-square error (lower = better) and cosine similarity (higher = better; 1.000000 = identical) | RMSE 0.3357 / cos 0.999814 | cos >= 0.9950 | **PASS** |
| 1. Greedy Quality (int8+k8v4 vs BF16) | Exact Answer Accuracy | Deterministic math, code-exec, reasoning, factual & multi-turn tasks solved right (higher = better; 100% = all correct) | 8/8 (BF16: 8/8) | >= 100% | **PASS** |
| 1. Greedy Quality (int8+k8v4 vs BF16) | Greedy Token Overlap vs BF16 | Multi-token greedy sequence agreement with unquantized BF16 (higher = closer; 100% = identical) | 50.7% | informational | **PASS** |
| 1. Quant Fidelity (fp8+k8v4 vs BF16) | Mean KL Divergence | Average logit distribution distance from unquantized BF16 (lower = closer; 0.0000 = identical) | 0.00174 | <= 0.0200 | **PASS** |
| 1. Quant Fidelity (fp8+k8v4 vs BF16) | Max Stage KL Divergence | Worst single-step logit drift from BF16 across prefill + decode (lower = better) | 0.03470 | <= 0.2500 | **PASS** |
| 1. Quant Fidelity (fp8+k8v4 vs BF16) | Top-1 Greedy Agreement | Share of prefill + decode steps picking the exact same argmax token as BF16 (higher = better; 100% = identical) | 100.00% (54/54) | >= 92.0% | **PASS** |
| 1. Quant Fidelity (fp8+k8v4 vs BF16) | Logit RMSE / Cosine | Full-vocab (200K tokens) root-mean-square error (lower = better) and cosine similarity (higher = better; 1.000000 = identical) | RMSE 0.4275 / cos 0.999743 | cos >= 0.9950 | **PASS** |
| 1. Greedy Quality (fp8+k8v4 vs BF16) | Exact Answer Accuracy | Deterministic math, code-exec, reasoning, factual & multi-turn tasks solved right (higher = better; 100% = all correct) | 8/8 (BF16: 8/8) | >= 100% | **PASS** |
| 1. Greedy Quality (fp8+k8v4 vs BF16) | Greedy Token Overlap vs BF16 | Multi-token greedy sequence agreement with unquantized BF16 (higher = closer; 100% = identical) | 77.6% | informational | **PASS** |
| 2. Speculative Invariance (dspark vs M=1) | Width-1 Argmax Path Invariance | Every speculative token replayed through M=1 logits has 0 violations above BF16 tie margin (100.0% / 0 violations required) | 99.85% (1 > 0.25 margin, 8/649 ties, max_gap 0.5005) | 0 violations, max_gap <= 0.25 | **FAIL** |
| 2. Speculative Invariance (dspark vs none) | Final Answer & Content Identity | Exact final answer correctness and text identity between speculative and plain greedy decode (100% required) | 8/8 ok, 8/8 exact content (2.70 tok/verify) | 8/8 ok & exact | **PASS** |
| 2. Speculative Invariance (dspark vs none) | Direct Free-Run Token Identity | Raw token-ID match without tie-margin forgiveness; M=1 GEMV vs M>1 verify BF16 rounding can flip near-ties (100% if --strict-bit-exact) | 70.92% (196 diffs / 674 tok) | informational (guarded by Width-1 Path) | **PASS** |
| 2. Runtime Fast-Path Health | Perf Fallback Warnings | Count of [seppia:perf:warn] fallback alerts emitted on stderr (lower = better; 0 required) | 0 | 0 | **PASS** |
| 3. Long-Context Sanity (4K,32K) | Exact Needle Recall | Hidden passkey recall at target context depths under KV quantization (higher = better; 100% ok required) | 2/2 ok | 2/2 ok | **PASS** |

## Per-Prompt Breakdown (Greedy Quality & Speculative Invariance)

| Prompt | Category | BF16 Answer | Candidate Answer | Spec Answer | BF16 Overlap | Direct Spec Diffs | Width-1 Path Violations (>margin) / Max Gap |
|---|---|---:|---:|---:|---:|---:|---:|
| `math_arith` | math | ok | ok | ok | 11.1% | 11/66 | 0/66 (gap 0.0723) |
| `math_algebra` | math | ok | ok | ok | 100.0% | 0/45 | 0/45 (gap 0.0000) |
| `reasoning_order` | reasoning | ok | ok | ok | 18.0% | 0/50 | 0/50 (gap 0.0000) |
| `factual_capital` | factual | ok | ok | ok | 100.0% | 0/39 | 0/39 (gap 0.0000) |
| `code_fib` | code | ok | ok | ok | 10.6% | 130/148 | 0/148 (gap 0.0850) |
| `code_palindrome` | code | ok | ok | ok | 100.0% | 0/86 | 0/86 (gap 0.0000) |
| `multiturn_recall` | multi-turn | ok | ok | ok | 27.9% | 2/104 | 1/104 (gap 0.5005) |
| `multiturn_prefix` | multi-turn | ok | ok | ok | 38.2% | 53/136 | 0/111 (gap 0.1290) |

## Long-Context Needle Recall

| Window | Prompt Tokens | Prefill tok/s | TTFT ms | Recall |
|---|---:|---:|---:|:---:|
| 4K | 3867 | 10302 | 375.4 | **ok** |
| 32K | 33856 | 12577 | 2691.9 | **ok** |
