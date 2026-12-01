#!/usr/bin/env python3
"""Static performance & correctness linter for seppia (src/ & include/).

Ported 1:1 from tela's perf_lint.py and extended for LLM decode invariants:
catches GPU syncs/allocs in hot paths, uncached cuBLASLt heuristics, hot-path
std::getenv, mutable static __device__ mailboxes, and unbounded pinned RAM
allocations. Stdlib-only, runs in <0.5s.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
DEFAULT_BASELINE = Path(__file__).resolve().parent / "perf_lint_baseline.json"

ALLOW_RE = re.compile(r"//\s*(?:perf-lint:\s*allow\s*\(([^)]+)\)|perf-lint-ok:\s*(.+))")
STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')

HOT_DIRS = ("src/model/", "src/kernels/", "src/draft/", "src/kv_tier/", "src/edit/")
HOT_SYNC_EXCLUDES = {
    "src/model/weights.cpp",  # one-time startup weight load
    "src/model/vision.cpp",   # one-time vision weight load + deliberate transient scratch release
    "src/edit/load_edits.cpp",
}
GETENV_ALLOWED_PREFIXES = ("src/cli/", "src/engine/options.cpp")
LT_ALLOWED_FILES = {"src/kernels/prefill/gemm.cpp", "src/kernels/draft/gemm.cpp"}

DEVICE_SYNC_RE = re.compile(r"\bcudaDeviceSynchronize\s*\(")
HOT_SYNC_ALLOC_RE = re.compile(r"\b(cudaStreamSynchronize|cudaMalloc|cudaFree)\s*\(")
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\bstd::getenv\s*\(")
STATIC_DEV_MAILBOX_RE = re.compile(r"\bstatic\s+__device__\s+(?!const\b|constexpr\b)")
UNBOUNDED_PIN_RE = re.compile(
    r"(?:\bPinned(?:HostBuffer)?(?:\s+\w+)?\s*\(|\bmake_unique\s*<\s*Pinned(?:HostBuffer)?\s*>\s*\(|\bcudaHostRegister\s*\()"
)


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    rule: str
    message: str
    code: str

    def key(self) -> tuple[str, str, str]:
        return (self.file, self.rule, self.code)


def normalize_code(line: str) -> str:
    return " ".join(line.split())


def strip_line_comment_and_strings(line: str) -> str:
    idx = line.find("//")
    no_comment = line if idx == -1 else line[:idx]
    return STRING_LIT_RE.sub('""', no_comment)


def is_allowed(lines: list[str], idx: int) -> bool:
    for j in (idx, idx - 1):
        if 0 <= j < len(lines):
            m = ALLOW_RE.search(lines[j])
            if m and ((m.group(1) and m.group(1).strip()) or (m.group(2) and m.group(2).strip())):
                return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    lo = max(0, idx - window)
    hi = min(len(lines), idx + window + 1)
    return any(any(tok in lines[j] for tok in tokens) for j in range(lo, hi))


def scan_file(path: Path) -> list[Finding]:
    rel = path.relative_to(ROOT).as_posix()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    findings: list[Finding] = []
    in_block_comment = False
    is_hot_dir = rel.startswith(HOT_DIRS)
    is_hot_sync = is_hot_dir and rel not in HOT_SYNC_EXCLUDES
    is_getenv_forbidden = not rel.startswith(GETENV_ALLOWED_PREFIXES)
    is_kernel_dir = rel.startswith("src/kernels/")
    is_pin_checked = rel.startswith(("src/model/", "src/draft/", "src/kv_tier/"))

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_block_comment = True
            continue
        if stripped.startswith("//") or not stripped:
            continue

        code_only = strip_line_comment_and_strings(raw)
        if not code_only.strip():
            continue

        if is_allowed(lines, idx):
            continue

        norm = normalize_code(code_only)

        # 1a. Global device sync anywhere in src/
        if DEVICE_SYNC_RE.search(code_only):
            findings.append(
                Finding(rel, idx + 1, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams", norm)
            )

        # 1b. Stream sync / raw malloc / free in runtime hot-path files
        if is_hot_sync:
            m = HOT_SYNC_ALLOC_RE.search(code_only)
            if m:
                findings.append(
                    Finding(rel, idx + 1, "hot-path-sync-alloc", f"{m.group(1)}() inside hot-path file", norm)
                )

        # 1c. Uncached cuBLASLt heuristic outside cached plan modules
        if rel not in LT_ALLOWED_FILES and LT_HEURISTIC_RE.search(code_only):
            findings.append(
                Finding(rel, idx + 1, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside cached GEMM plan", norm)
            )

        # 1d. Uncached std::getenv() below cli/options
        if is_getenv_forbidden and HOT_GETENV_RE.search(code_only):
            findings.append(
                Finding(rel, idx + 1, "hot-getenv", "std::getenv() below src/cli/ or src/engine/options.cpp", norm)
            )

        # 1e. Mutable static __device__ global mailboxes in kernels
        if is_kernel_dir and STATIC_DEV_MAILBOX_RE.search(code_only):
            findings.append(
                Finding(rel, idx + 1, "static-device-mailbox", "mutable static __device__ global mailbox (use caller Arena workspace)", norm)
            )

        # 1f. Unbounded pinned host allocations without checking host memory budget
        if is_pin_checked and UNBOUNDED_PIN_RE.search(code_only):
            if not has_nearby(lines, idx, ("host_mem_available_bytes", "budget", "try_pin"), window=25):
                findings.append(
                    Finding(rel, idx + 1, "unbounded-pin", "Pinned host allocation without memory-budget check", norm)
                )

    return findings


def scan_tree(src_root: Path) -> list[Finding]:
    if not src_root.exists():
        return []
    findings: list[Finding] = []
    for path in sorted(src_root.rglob("*")):
        if path.suffix in {".cpp", ".cu", ".h", ".cuh"} and path.is_file():
            findings.extend(scan_file(path))
    return findings


def load_baseline(path: Path) -> Counter[tuple[str, str, str]]:
    if not path.exists():
        return Counter()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Counter((e["file"], e["rule"], e["code"]) for e in raw)


def save_baseline(path: Path, findings: list[Finding]) -> None:
    entries = [{"file": f.file, "rule": f.rule, "code": f.code} for f in findings]
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def filter_new(findings: list[Finding], baseline: Counter[tuple[str, str, str]]) -> list[Finding]:
    remaining = Counter(baseline)
    new_findings: list[Finding] = []
    for f in findings:
        k = f.key()
        if remaining[k] > 0:
            remaining[k] -= 1
        else:
            new_findings.append(f)
    return new_findings


def print_findings(findings: list[Finding], header: str) -> None:
    by_rule = Counter(f.rule for f in findings)
    print(f"{header}: {len(findings)} finding(s)")
    for rule, count in sorted(by_rule.items()):
        print(f"  - {rule}: {count}")
    for f in findings:
        print(f"{f.file}:{f.line}: [{f.rule}] {f.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static performance & correctness linter for seppia src/")
    parser.add_argument("--report", action="store_true", help="List all findings (known debt + new) and exit 0")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any NEW un-baselined finding")
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline file in --strict mode")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="Path to baseline JSON")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON")
    args = parser.parse_args(argv)

    findings = scan_tree(SRC_ROOT)

    if args.update_baseline:
        save_baseline(args.baseline, findings)
        print(f"Updated baseline {args.baseline.relative_to(ROOT)} with {len(findings)} entries.")
        return 0

    if args.strict:
        baseline = Counter() if args.no_baseline else load_baseline(args.baseline)
        new_findings = filter_new(findings, baseline)
        if new_findings:
            print_findings(new_findings, "perf-lint STRICT FAILED (new un-annotated violations)")
            print("\nFix the issue or justify with `// perf-lint: allow (<reason>)`.")
            return 1
        print(f"perf-lint STRICT OK (0 new violations; {len(findings)} baselined known-debt items).")
        return 0

    print_findings(findings, "perf-lint report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
