# Seppia · Machine Schedule & Exclusive File Claims

> **HARD OFF-LIMITS NOTICE:** RTX 3090 (`workstation-remote`) is **STRICTLY OFF-LIMITS / DO NOT USE**. No queue exists for `workstation-remote`. All GPU holds run exclusively on RTX 4090 (`workstation-4090-remote`) under `~/inkling-lab/gpu.lock` after verifying 0 other compute processes via `nvidia-smi`.

---

## Hold Queue · RTX 4090 (`workstation-4090-remote`, `~/inkling-lab/gpu.lock`)

| # | ID | Hold Description & Stated Length | Status |
|---:|---|---|---|
| 1 | `S0-02` | Release `sm_89` build verify (CPU build cores) + L0 FP64 oracles + bit-lock + L1 eager-vs-graph, 15 min | QUEUED (pending CUDA wave completion) |
| 2 | `S0-02` | L2 `seppia validate` 330 golden stages (`Inkling-2-Mini`) + GGUF parity (`caveling-2-mini`) + `quality`, 15 min | QUEUED (pending Hold #1) |
| 3 | `S0-01` | Raw RTX 4090 ceilings (D2D GDDR6X BW, 72 MB L2 BW, BF16/INT8/FP8 TC TFLOPS) + A/A noise calibration (3x untraced), 15 min | QUEUED (pending Hold #1) |
| 4 | `S0-01` | Untraced `seppia` baseline matrix (`bench-v3`: 4K/32K/230K/500K, drafter OFF & ON), 15 min | QUEUED (pending Hold #3) |
| 5 | `S0-01` | `scripts/profile_nsys.sh` timeline + `ncu` top-kernel roofline attribution, 15 min | QUEUED (pending Hold #4) |

---

## Exclusive File Claims (Zero Overlap Enforced)

| ID | Exclusive Files Claimed | Since |
|---|---|---|
| `S0-01` | `docs/ceilings.md`, `results/S0-01/*` | Round 0 init |
| `S0-02` | `results/S0-02/*` (read-only on `src/`, `include/`, `tests/`) | Round 0 init |
