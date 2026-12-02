#!/usr/bin/env python3
"""Seppia quality gate: BF16 logit fidelity, greedy accuracy, speculative invariance, long-context recall."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PromptCase:
    name: str
    category: str
    messages: list[dict[str, str]]
    kind: str
    expected: str = ""
    code_entry: str = ""
    code_tests: str = ""
    max_tokens: int = 256
    in_quick: bool = True
    in_logits: bool = True


PROMPT_SUITE: list[PromptCase] = [
    PromptCase(
        name="math_arith",
        category="math",
        messages=[{"role": "user", "content": "Compute 37 * 43 + 19. Reply with only the final integer."}],
        kind="number",
        expected="1610",
        max_tokens=256,
        in_quick=True,
        in_logits=True,
    ),
    PromptCase(
        name="math_algebra",
        category="math",
        messages=[{"role": "user", "content": "If 3x + 7 = 52, what is x? Reply with only the final integer."}],
        kind="number",
        expected="15",
        max_tokens=256,
        in_quick=False,
        in_logits=True,
    ),
    PromptCase(
        name="reasoning_order",
        category="reasoning",
        messages=[{
            "role": "user",
            "content": "Alice is taller than Bob. Carol is shorter than Bob. Who is the tallest? Reply with only the name.",
        }],
        kind="substring_ci",
        expected="alice",
        max_tokens=256,
        in_quick=True,
        in_logits=True,
    ),
    PromptCase(
        name="factual_capital",
        category="factual",
        messages=[{"role": "user", "content": "What is the capital city of Japan? Reply with only the city name."}],
        kind="substring_ci",
        expected="tokyo",
        max_tokens=256,
        in_quick=False,
        in_logits=True,
    ),
    PromptCase(
        name="code_fib",
        category="code",
        messages=[{
            "role": "user",
            "content": "Write a Python function `def fib(n):` that returns the n-th Fibonacci number with fib(0)=0 and fib(1)=1. Put only the function in a ```python code block.",
        }],
        kind="code",
        code_entry="fib",
        code_tests="assert fib(0) == 0\nassert fib(1) == 1\nassert fib(2) == 1\nassert fib(10) == 55\n",
        max_tokens=256,
        in_quick=True,
        in_logits=True,
    ),
    PromptCase(
        name="code_palindrome",
        category="code",
        messages=[{
            "role": "user",
            "content": "Write a Python function `def is_palindrome(s):` returning True if string s reads the same forwards and backwards (case-sensitive), else False. Put only the function in a ```python code block.",
        }],
        kind="code",
        code_entry="is_palindrome",
        code_tests='assert is_palindrome("racecar") is True\nassert is_palindrome("hello") is False\nassert is_palindrome("") is True\n',
        max_tokens=256,
        in_quick=False,
        in_logits=False,
    ),
    PromptCase(
        name="multiturn_recall",
        category="multi-turn",
        messages=[
            {"role": "user", "content": "Store this reference ID: AMBER-7429. Reply with only OK."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What was the exact reference ID I gave you? Reply with only the ID."},
        ],
        kind="substring",
        expected="AMBER-7429",
        max_tokens=256,
        in_quick=True,
        in_logits=True,
    ),
    PromptCase(
        name="multiturn_prefix",
        category="multi-turn",
        messages=[
            {"role": "user", "content": "Store this reference ID: AMBER-7429. Reply with only OK."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What is the word before the hyphen in the reference ID? Reply with only that word."},
        ],
        kind="substring_ci",
        expected="amber",
        max_tokens=256,
        in_quick=False,
        in_logits=False,
    ),
]

FILLER_SENTENCES: list[str] = [
    "Station log entry {i}: barometer steady at 1013 hPa while coastal fog clears over sector {s}.",
    "Archival note {i}: cargo manifest lists twelve crates of optical lenses bound for depot {s}.",
    "Telemetry digest {i}: coolant loop pressure held nominal across all four manifolds in bay {s}.",
    "Field report {i}: surveyor recorded sandstone strata dipping fourteen degrees north of ridge {s}.",
    "Maintenance bulletin {i}: bearing lubrication cycle completed without thermal drift on turbine {s}.",
    "Dispatch summary {i}: ferry schedule shifted twenty minutes due to spring tide near pier {s}.",
]


@dataclass
class PerfSummary:
    warnings: list[str] = field(default_factory=list)
    decode_graph_states: list[str] = field(default_factory=list)
    spec_graph_states: list[str] = field(default_factory=list)
    kv_formats: list[str] = field(default_factory=list)
    accept_rates: list[float] = field(default_factory=list)


def parse_perf_stderr(stderr_text: str) -> PerfSummary:
    out = PerfSummary()
    for line in stderr_text.splitlines():
        if "[seppia:perf:warn]" in line:
            out.warnings.append(line.strip())
        elif "[seppia:perf]" in line:
            m = re.search(r"decode_graph=(\S+)", line)
            if m:
                out.decode_graph_states.append(m.group(1))
            m = re.search(r"spec_graph=(\S+)", line)
            if m:
                out.spec_graph_states.append(m.group(1))
            m = re.search(r"kv_format=(\S+)", line)
            if m:
                out.kv_formats.append(m.group(1))
            m = re.search(r"accept=([0-9.]+)/rnd", line)
            if m:
                out.accept_rates.append(float(m.group(1)))
    return out


def parse_length_label(label: str) -> tuple[str, int]:
    s = label.strip().upper()
    if s.endswith("K"):
        return s, int(s[:-1]) * 1024
    val = int(s)
    if val % 1024 == 0:
        return f"{val // 1024}K", val
    return str(val), val


def detect_binary(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"seppia binary not found: {p}")
        return p
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "build-r5" / "seppia",
        repo_root / "build-3090" / "seppia",
        repo_root / "build" / "sm86" / "seppia",
        repo_root / "build" / "dev" / "seppia",
        repo_root / "build" / "seppia",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("no seppia binary found; pass --binary PATH")


def binary_capabilities(binary: Path) -> dict[str, bool]:
    res = subprocess.run([str(binary), "validate", "--help"], capture_output=True, text=True, check=False)
    help_text = res.stdout + "\n" + res.stderr
    return {
        "record_logits": "--record-logits" in help_text and "--compare-logits" in help_text,
        "gen_tokens": "--gen-tokens" in help_text,
        "verify_path": "--verify-path" in help_text,
    }


def run_cmd(cmd: list[str], timeout_s: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)


def has_text_defect(text: str) -> str | None:
    if not text.strip():
        return "empty"
    if "\ufffd" in text or "<|" in text:
        return "junk"
    if len(text) > 800 and (len(zlib.compress(text.encode("utf-8"))) / len(text.encode("utf-8"))) < 0.10:
        return "loop"
    for period in range(2, 80):
        if len(text) > 6 * period and len(set(text[-period:])) > 1 and text.endswith(text[-period:] * 6):
            return "loop"
    return None


def grade_code(case: PromptCase, text: str) -> tuple[bool, str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = next((b for b in blocks if f"def {case.code_entry}" in b), blocks[0] if blocks else text)
    program = f"{code}\n\n{case.code_tests}"
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "check.py"
        script.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(script)], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if r.returncode == 0:
        return True, "ok"
    err = r.stderr.strip().splitlines()
    return False, (err[-1][:160] if err else f"rc={r.returncode}")


def grade_answer(case: PromptCase, content: str, raw_text: str = "") -> tuple[bool, str]:
    text = content.strip() if content.strip() else raw_text.strip()
    defect = has_text_defect(text)
    if defect:
        return False, defect
    if case.kind == "number":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        nums = re.findall(r"-?\d[\d,]*", lines[-1]) if lines else []
        got = nums[-1].replace(",", "") if nums else ""
        if got == case.expected:
            return True, "ok"
        all_nums = [n.replace(",", "") for n in re.findall(r"-?\d[\d,]*", text)]
        return (case.expected in all_nums[-2:]), f"got={got or text[:40]!r}"
    if case.kind == "substring_ci":
        ok = case.expected.lower() in text.lower()
        return ok, "ok" if ok else f"missing={case.expected!r}"
    if case.kind == "substring":
        ok = case.expected in text
        return ok, "ok" if ok else f"missing={case.expected!r}"
    if case.kind == "code":
        return grade_code(case, text)
    return False, f"unknown kind {case.kind}"


def token_agreement_ratio(ref_ids: list[int], cand_ids: list[int]) -> tuple[float, int, int]:
    if not ref_ids and not cand_ids:
        return 1.0, 0, 0
    total = max(len(ref_ids), len(cand_ids))
    shared = min(len(ref_ids), len(cand_ids))
    matches = sum(1 for i in range(shared) if ref_ids[i] == cand_ids[i])
    return matches / total, matches, total


def text_agreement_ratio(ref_text: str, cand_text: str) -> float:
    ref_toks = re.findall(r"\S+", ref_text)
    cand_toks = re.findall(r"\S+", cand_text)
    if not ref_toks and not cand_toks:
        return 1.0
    total = max(len(ref_toks), len(cand_toks))
    shared = min(len(ref_toks), len(cand_toks))
    return sum(1 for i in range(shared) if ref_toks[i] == cand_toks[i]) / total


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_via_serve(
    binary: Path,
    model: Path,
    engine_args: list[str],
    prompt_items: list[dict[str, Any]],
    effort: str,
    timeout_s: int = 300,
) -> tuple[list[dict[str, Any]], PerfSummary]:
    port = free_port()
    cmd = [
        str(binary),
        "serve",
        str(model),
        *engine_args,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-banner",
        "--log-level",
        "ERROR",
        "--temperature",
        "0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    health_url = f"http://127.0.0.1:{port}/health"
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    results: list[dict[str, Any]] = []
    try:
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        if not ready:
            proc.terminate()
            _, err = proc.communicate(timeout=15)
            raise RuntimeError(f"seppia serve failed to start (rc={proc.returncode}): {err[-600:]}")

        for item in prompt_items:
            body = json.dumps({
                "model": "seppia",
                "messages": item["messages"],
                "temperature": 0.0,
                "seed": 0,
                "max_tokens": int(item["max_tokens"]),
                "reasoning_effort": item.get("effort", effort),
            }).encode("utf-8")
            req = urllib.request.Request(chat_url, data=body, headers={"Content-Type": "application/json"})
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed_s = time.monotonic() - t0
            msg = data["choices"][0]["message"]
            usage = data.get("usage", {})
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            results.append({
                "name": item["name"],
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "generated_tokens": int(usage.get("completion_tokens", 0)),
                "token_ids": [],
                "content": content,
                "reasoning": reasoning,
                "raw_text": f"{reasoning}\n{content}".strip(),
                "elapsed_s": elapsed_s,
            })
    finally:
        proc.terminate()
        try:
            _, stderr_text = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr_text = proc.communicate(timeout=15)
    return results, parse_perf_stderr(stderr_text)


def run_gen_batch(
    binary: Path,
    model: Path,
    engine_args: list[str],
    prompt_items: list[dict[str, Any]],
    effort: str,
    work_dir: Path,
    tag: str,
    use_validate_gen: bool,
) -> tuple[list[dict[str, Any]], PerfSummary, dict[str, Any], Path | None]:
    if not use_validate_gen:
        items, perf = run_via_serve(binary, model, engine_args, prompt_items, effort)
        return items, perf, {"mode": "serve_http"}, None

    prompts_file = work_dir / f"{tag}_prompts.json"
    out_file = work_dir / f"{tag}_gen.json"
    prompts_file.write_text(json.dumps(prompt_items, indent=2), encoding="utf-8")
    max_cap = max(int(it["max_tokens"]) for it in prompt_items)
    cmd = [
        str(binary),
        "validate",
        str(model),
        *engine_args,
        "--prompts",
        str(prompts_file),
        "--gen-tokens",
        str(max_cap),
        "--effort",
        effort,
        "--temperature",
        "0",
        "--json",
        str(out_file),
    ]
    res = run_cmd(cmd)
    if res.returncode != 0:
        raise RuntimeError(
            f"validate --gen-tokens failed ({tag}, rc={res.returncode}):\n{res.stderr[-800:]}\n{res.stdout[-400:]}"
        )
    doc = json.loads(out_file.read_text(encoding="utf-8"))
    return doc["items"], parse_perf_stderr(res.stderr), {
        "mode": "validate_token_ids",
        "model_id": doc.get("model_id", ""),
        "gpu_name": doc.get("gpu_name", ""),
        "max_ctx_tokens": doc.get("max_ctx_tokens", 0),
    }, out_file


def build_needle_prompt(label: str, target_tokens: int) -> tuple[dict[str, Any], str]:
    passkey = f"COBALT-{target_tokens % 10000:04d}-{label}"
    needle = f"CRITICAL ARCHIVE RECORD: The vault verification passkey for sector {label} is {passkey}."
    target_prompt_tokens = max(512, target_tokens - 512)
    target_chars = int(target_prompt_tokens * 3.85)

    lines: list[str] = []
    char_count = 0
    idx = 0
    inserted = False
    while char_count < target_chars:
        if not inserted and char_count >= target_chars // 2:
            lines.append(needle)
            char_count += len(needle) + 1
            inserted = True
        sent = FILLER_SENTENCES[idx % len(FILLER_SENTENCES)].format(i=idx + 1, s=f"{label}-{(idx * 7) % 97:02d}")
        lines.append(sent)
        char_count += len(sent) + 1
        idx += 1
    if not inserted:
        lines.append(needle)

    question = (
        "Read the log archive below carefully.\n\n"
        + "\n".join(lines)
        + f"\n\nQuestion: What is the exact vault verification passkey for sector {label}? Reply with only the passkey."
    )
    item = {
        "name": f"needle_{label}",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 128,
        "effort": "low",
    }
    return item, passkey


def evaluate_candidate(
    label: str,
    binary: Path,
    model: Path,
    profile: str,
    dense_fmt: str,
    kv_fmt: str,
    ctx_tokens: int,
    extra_args: list[str],
    effort: str,
    work_dir: Path,
    caps: dict[str, bool],
    bf16_logits_path: Path | None,
    bf16_gen_items: list[dict[str, Any]],
    cases: list[PromptCase],
    thresholds: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]], PerfSummary]:
    base_args = [
        "--profile",
        profile,
        "--dense",
        dense_fmt,
        "--kv",
        kv_fmt,
        "--drafter",
        "none",
        "--ctx",
        str(ctx_tokens),
        "--embed-host",
        "--no-vision",
        *extra_args,
    ]
    logit_report: dict[str, Any] | None = None
    if caps["record_logits"] and bf16_logits_path is not None:
        out_json = work_dir / f"logits_{label}.json"
        cmd = [
            str(binary),
            "validate",
            str(model),
            *base_args,
            "--compare-logits",
            str(bf16_logits_path),
            "--max-kl",
            str(thresholds["max_stage_kl"]),
            "--max-mean-kl",
            str(thresholds["max_mean_kl"]),
            "--min-top1",
            str(thresholds["min_top1"]),
            "--json",
            str(out_json),
        ]
        res = run_cmd(cmd)
        if not out_json.is_file():
            raise RuntimeError(f"validate --compare-logits failed ({label}, rc={res.returncode}):\n{res.stderr[-800:]}")
        logit_report = json.loads(out_json.read_text(encoding="utf-8"))

    prompt_items = [{"name": c.name, "messages": c.messages, "max_tokens": c.max_tokens} for c in cases]
    cand_items, cand_perf, meta, _ = run_gen_batch(
        binary, model, base_args, prompt_items, effort, work_dir, f"cand_{label}", caps["gen_tokens"]
    )

    bf16_by_name = {it["name"]: it for it in bf16_gen_items}
    cand_by_name = {it["name"]: it for it in cand_items}
    answer_rows: list[dict[str, Any]] = []
    bf16_correct = 0
    cand_correct = 0
    agree_sum = 0.0
    for c in cases:
        b = bf16_by_name[c.name]
        x = cand_by_name[c.name]
        b_ok, b_why = grade_answer(c, b["content"], b["raw_text"])
        x_ok, x_why = grade_answer(c, x["content"], x["raw_text"])
        bf16_correct += int(b_ok)
        cand_correct += int(x_ok)
        if b["token_ids"] and x["token_ids"]:
            agree, _, _ = token_agreement_ratio(b["token_ids"], x["token_ids"])
        else:
            agree = text_agreement_ratio(b["raw_text"], x["raw_text"])
        agree_sum += agree
        answer_rows.append({
            "name": c.name,
            "category": c.category,
            "bf16_ok": b_ok,
            "bf16_note": b_why,
            "cand_ok": x_ok,
            "cand_note": x_why,
            "bf16_agree": agree,
            "cand_tokens": len(x["token_ids"]) or x["generated_tokens"],
        })

    n = len(cases)
    mean_agree = agree_sum / n if n else 1.0
    summary = {
        "label": label,
        "dense": dense_fmt,
        "kv": kv_fmt,
        "meta": meta,
        "logits": logit_report,
        "answers_passed": cand_correct,
        "answers_total": n,
        "answer_rate": cand_correct / n if n else 1.0,
        "bf16_answers_passed": bf16_correct,
        "mean_bf16_agreement": mean_agree,
        "per_case": answer_rows,
        "perf_warnings": cand_perf.warnings,
    }
    return summary, cand_items, cand_perf


def format_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    overall = "PASS" if report["pass"] else "FAIL"
    lines.append(f"# Seppia Quality Gate Report — **{overall}**")
    lines.append("")
    lines.append(
        f"- **Binary**: `{report['binary']}` | **Model**: `{report['model']}` | "
        f"**GPU**: `{report.get('gpu_name') or 'unknown'}` | **Runtime**: `{report['elapsed_s']:.1f}s`"
    )
    lines.append("")
    lines.append("| Gate Check | Metric | Plain-English Meaning | Measured | Threshold | Status |")
    lines.append("|---|---|---|---:|---:|:---:|")

    for row in report["checks"]:
        badge = "PASS" if row["pass"] else "FAIL"
        lines.append(
            f"| {row['group']} | {row['metric']} | {row['meaning']} | "
            f"{row['measured']} | {row['threshold']} | **{badge}** |"
        )

    lines.append("")
    lines.append("## Per-Prompt Breakdown (Greedy Quality & Speculative Invariance)")
    lines.append("")
    lines.append(
        "| Prompt | Category | BF16 Answer | Candidate Answer | Spec Answer | "
        "BF16 Overlap | Direct Spec Diffs | Width-1 Path Violations (>margin) / Max Gap |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    spec_by_name = {r["name"]: r for r in report["spec_invariance"]["per_case"]}
    vp = report["spec_invariance"].get("path_verify") or {}
    vp_by_name = {r["name"]: r for r in vp.get("cases", [])}
    primary = report["candidates"][0]
    for r in primary["per_case"]:
        sp = spec_by_name.get(r["name"], {})
        vr = vp_by_name.get(r["name"])
        diffs = sp.get("token_diffs", 0)
        tot = sp.get("total_tokens", 0)
        b_s = "ok" if r["bf16_ok"] else f"FAIL ({r['bf16_note']})"
        c_s = "ok" if r["cand_ok"] else f"FAIL ({r['cand_note']})"
        s_s = "ok" if sp.get("answer_ok", False) else f"FAIL ({sp.get('answer_note', '')})"
        v_s = f"{vr['over_margin']}/{vr['tokens']} (gap {vr['max_gap']:.4f})" if vr else "-"
        lines.append(
            f"| `{r['name']}` | {r['category']} | {b_s} | {c_s} | {s_s} | "
            f"{r['bf16_agree'] * 100.0:.1f}% | {diffs}/{tot} | {v_s} |"
        )

    long_rep = report.get("long_context")
    if long_rep and long_rep.get("windows"):
        lines.append("")
        lines.append("## Long-Context Needle Recall")
        lines.append("")
        lines.append("| Window | Prompt Tokens | Prefill tok/s | TTFT ms | Recall |")
        lines.append("|---|---:|---:|---:|:---:|")
        for w in long_rep["windows"]:
            pf = f"{w['prefill_tok_s']:.0f}" if w.get("prefill_tok_s") else "-"
            ttft = f"{w['ttft_ms']:.1f}" if w.get("ttft_ms") else "-"
            st = "**ok**" if w["ok"] else f"**FAIL** ({w.get('note', '')})"
            lines.append(f"| {w['label']} | {w['prompt_tokens']} | {pf} | {ttft} | {st} |")

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Seppia quality gate against pure unquantized BF16.")
    p.add_argument("--binary", help="Path to seppia executable (auto-detected if omitted).")
    p.add_argument("--model", "--model-dir", dest="model", required=True, help="Path to model checkpoint directory or GGUF.")
    p.add_argument("--profile", default="auto", choices=["auto", "3090", "4090", "5090", "none"])
    p.add_argument("--dense", default="int8", help="Primary candidate dense weight format (default: int8).")
    p.add_argument("--kv", default="k8v4", help="Candidate KV cache format (default: k8v4).")
    p.add_argument("--extra-dense", default="", help="Optional comma-separated extra dense formats (e.g. fp8 on sm_89).")
    p.add_argument("--spec-drafter", default="dspark", choices=["dspark", "ngram"], help="Speculative drafter for Check 2.")
    p.add_argument("--candidate-extra-args", default="", help="Extra CLI args forwarded to candidate runs.")
    p.add_argument("--spec-extra-args", default="", help="Extra CLI args forwarded to speculative run.")
    p.add_argument("--effort", default="low", help="Reasoning effort level (default: low).")
    p.add_argument("--ctx", type=int, default=4096, help="Context size for Checks 1 & 2 (default: 4096).")
    p.add_argument("--decode-steps", type=int, default=8, help="Decode steps per prompt for logit KL (default: 8).")
    p.add_argument("--max-tokens", type=int, default=0, help="Override max_tokens cap for greedy prompts.")
    p.add_argument("--quick", action="store_true", help="Fast subset (4 prompts, 4 decode steps, 4K needle only).")
    p.add_argument("--with-long", action="store_true", default=True, help="Run long-context needle sanity (default: on).")
    p.add_argument("--no-long", dest="with_long", action="store_false", help="Skip long-context needle check.")
    p.add_argument("--full-long", action="store_true", help="Run full 4K,32K,224K,500K long-context needle recall.")
    p.add_argument("--long-lengths", default="", help="Comma-separated long-context lengths (e.g. 4K,32K).")
    p.add_argument("--long-ctx", default="auto", help="Context limit for long-context check (default: auto).")
    p.add_argument("--ref-cache", default="", help="Optional cache directory for BF16 reference logits/outputs.")
    p.add_argument("--work-dir", default="", help="Scratch directory for temp files.")
    p.add_argument("--json", dest="json_out", default="", help="Write JSON report to PATH.")
    p.add_argument("--markdown", dest="markdown_out", default="", help="Write Markdown table report to PATH.")
    p.add_argument("--max-mean-kl", type=float, default=0.02, help="Max allowed Mean KL vs BF16 (default: 0.02).")
    p.add_argument("--max-stage-kl", type=float, default=0.25, help="Max allowed single-stage KL vs BF16 (default: 0.25).")
    p.add_argument("--min-top1", type=float, default=0.92, help="Min allowed Top-1 agreement vs BF16 (default: 0.92).")
    p.add_argument("--min-cosine", type=float, default=0.995, help="Min allowed full-logit cosine vs BF16 (default: 0.995).")
    p.add_argument("--min-answer-rate", type=float, default=1.0, help="Min exact-answer pass rate (default: 1.0).")
    p.add_argument("--tie-margin", type=float, default=0.25, help="Allowed width-1 logit gap for BF16 M=1 vs M>1 ties (default: 0.25).")
    p.add_argument("--strict-bit-exact", action="store_true", help="Require 0 raw token diffs between dspark and none.")
    return p


def main(argv: list[str] | None = None) -> int:
    t_start = time.monotonic()
    args = build_parser().parse_args(argv)
    binary = detect_binary(args.binary)
    model = Path(args.model).expanduser().resolve()
    if not model.exists():
        print(f"quality_gate: model path not found: {model}", file=sys.stderr)
        return 2

    caps = binary_capabilities(binary)
    cases = [c for c in PROMPT_SUITE if (not args.quick or c.in_quick)]
    if args.max_tokens > 0:
        cases = [PromptCase(**{**c.__dict__, "max_tokens": args.max_tokens}) for c in cases]
    logit_cases = [c for c in cases if c.in_logits]
    decode_steps = 4 if args.quick else args.decode_steps
    cand_extra = shlex.split(args.candidate_extra_args)
    spec_extra = shlex.split(args.spec_extra_args)

    thresholds = {
        "max_mean_kl": args.max_mean_kl,
        "max_stage_kl": args.max_stage_kl,
        "min_top1": args.min_top1,
        "min_cosine": args.min_cosine,
        "min_answer_rate": args.min_answer_rate,
        "tie_margin": args.tie_margin,
    }

    repo_root = Path(__file__).resolve().parent.parent
    base_work = Path(args.work_dir) if args.work_dir else (repo_root / ".cache" / "quality_gate")
    base_work.mkdir(parents=True, exist_ok=True)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="run_", dir=str(base_work))
    work_dir = Path(tmp_ctx.name)

    try:
        bf16_args = [
            "--profile",
            args.profile,
            "--dense",
            "bf16",
            "--kv",
            "bf16",
            "--drafter",
            "none",
            "--ctx",
            str(args.ctx),
            "--embed-host",
            "--no-vision",
        ]

        ref_sig = hashlib.sha256(
            json.dumps({
                "model": str(model),
                "effort": args.effort,
                "decode_steps": decode_steps,
                "cases": [(c.name, c.messages, c.max_tokens) for c in cases],
            }, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        cache_dir = Path(args.ref_cache) if args.ref_cache else None
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

        bf16_logits_path: Path | None = None
        if caps["record_logits"]:
            target_logits = (cache_dir / f"bf16_logits_{ref_sig}.bin") if cache_dir else (work_dir / "bf16_logits.bin")
            if not target_logits.is_file():
                logit_prompts_file = work_dir / "logit_prompts.json"
                logit_prompts_file.write_text(
                    json.dumps([{"name": c.name, "messages": c.messages} for c in logit_cases], indent=2),
                    encoding="utf-8",
                )
                rec_cmd = [
                    str(binary),
                    "validate",
                    str(model),
                    *bf16_args,
                    "--prompts",
                    str(logit_prompts_file),
                    "--decode-steps",
                    str(decode_steps),
                    "--effort",
                    args.effort,
                    "--record-logits",
                    str(target_logits),
                ]
                res = run_cmd(rec_cmd)
                if res.returncode != 0:
                    raise RuntimeError(f"BF16 --record-logits failed (rc={res.returncode}):\n{res.stderr[-800:]}")
            bf16_logits_path = target_logits

        bf16_gen_cache = (cache_dir / f"bf16_gen_{ref_sig}.json") if cache_dir else None
        prompt_items = [{"name": c.name, "messages": c.messages, "max_tokens": c.max_tokens} for c in cases]
        gpu_name = ""
        if bf16_gen_cache and bf16_gen_cache.is_file():
            cached = json.loads(bf16_gen_cache.read_text(encoding="utf-8"))
            bf16_gen_items = cached["items"]
            gpu_name = cached.get("gpu_name", "")
        else:
            bf16_gen_items, _, bf16_meta, _ = run_gen_batch(
                binary, model, bf16_args, prompt_items, args.effort, work_dir, "bf16", caps["gen_tokens"]
            )
            gpu_name = bf16_meta.get("gpu_name", "")
            if bf16_gen_cache:
                bf16_gen_cache.write_text(
                    json.dumps({"gpu_name": gpu_name, "items": bf16_gen_items}, indent=2), encoding="utf-8"
                )

        dense_targets = [args.dense] + [d.strip() for d in args.extra_dense.split(",") if d.strip()]
        candidates: list[dict[str, Any]] = []
        primary_none_items: list[dict[str, Any]] = []
        all_perf_warnings: list[str] = []

        for idx, d_fmt in enumerate(dense_targets):
            tag = f"{d_fmt}_{args.kv}"
            summary, items, perf = evaluate_candidate(
                tag,
                binary,
                model,
                args.profile,
                d_fmt,
                args.kv,
                args.ctx,
                cand_extra,
                args.effort,
                work_dir,
                caps,
                bf16_logits_path,
                bf16_gen_items,
                cases,
                thresholds,
            )
            if not gpu_name and summary["meta"].get("gpu_name"):
                gpu_name = summary["meta"]["gpu_name"]
            all_perf_warnings.extend(perf.warnings)
            candidates.append(summary)
            if idx == 0:
                primary_none_items = items

        spec_args = [
            "--profile",
            args.profile,
            "--dense",
            args.dense,
            "--kv",
            args.kv,
            "--drafter",
            args.spec_drafter,
            "--ctx",
            str(args.ctx),
            "--embed-host",
            "--no-vision",
            *cand_extra,
            *spec_extra,
        ]
        spec_items, spec_perf, _, spec_gen_file = run_gen_batch(
            binary, model, spec_args, prompt_items, args.effort, work_dir, "spec", caps["gen_tokens"]
        )
        all_perf_warnings.extend(spec_perf.warnings)

        path_verify_report: dict[str, Any] | None = None
        if caps["verify_path"] and spec_gen_file is not None:
            vp_json = work_dir / "spec_path_verify.json"
            vp_cmd = [
                str(binary),
                "validate",
                str(model),
                "--profile",
                args.profile,
                "--dense",
                args.dense,
                "--kv",
                args.kv,
                "--drafter",
                "none",
                "--ctx",
                str(args.ctx),
                "--embed-host",
                "--no-vision",
                *cand_extra,
                "--verify-path",
                str(spec_gen_file),
                "--tie-margin",
                str(args.tie_margin),
                "--json",
                str(vp_json),
            ]
            vp_res = run_cmd(vp_cmd)
            if not vp_json.is_file():
                raise RuntimeError(f"validate --verify-path failed (rc={vp_res.returncode}):\n{vp_res.stderr[-800:]}")
            path_verify_report = json.loads(vp_json.read_text(encoding="utf-8"))

        none_by_name = {it["name"]: it for it in primary_none_items}
        spec_by_name = {it["name"]: it for it in spec_items}
        spec_rows: list[dict[str, Any]] = []
        total_spec_tokens = 0
        total_spec_diffs = 0
        total_spec_rounds = 0
        total_spec_accepted = 0
        spec_answers_ok = 0
        spec_content_exact = 0
        for c in cases:
            a = none_by_name[c.name]
            b = spec_by_name[c.name]
            if a["token_ids"] and b["token_ids"]:
                _, matches, tot = token_agreement_ratio(a["token_ids"], b["token_ids"])
                diffs = tot - matches
                exact = a["token_ids"] == b["token_ids"]
            else:
                tot = max(a["generated_tokens"], b["generated_tokens"], 1)
                exact = a["raw_text"] == b["raw_text"]
                diffs = 0 if exact else tot
            ans_ok, ans_note = grade_answer(c, b["content"], b["raw_text"])
            content_same = a["content"].strip() == b["content"].strip()
            spec_answers_ok += int(ans_ok)
            spec_content_exact += int(content_same)
            total_spec_tokens += tot
            total_spec_diffs += diffs
            total_spec_rounds += int(b.get("spec_rounds", 0))
            total_spec_accepted += int(b.get("spec_accepted_tokens", 0))
            spec_rows.append({
                "name": c.name,
                "exact": exact,
                "content_exact": content_same,
                "answer_ok": ans_ok,
                "answer_note": ans_note,
                "token_diffs": diffs,
                "total_tokens": tot,
                "spec_rounds": int(b.get("spec_rounds", 0)),
                "spec_accepted_tokens": int(b.get("spec_accepted_tokens", 0)),
            })

        spec_match_rate = 1.0 - (total_spec_diffs / total_spec_tokens) if total_spec_tokens else 1.0
        avg_tpv = (
            (total_spec_accepted + total_spec_rounds) / total_spec_rounds
            if total_spec_rounds > 0
            else (sum(spec_perf.accept_rates) / len(spec_perf.accept_rates) if spec_perf.accept_rates else 0.0)
        )
        spec_report = {
            "drafter": args.spec_drafter,
            "mode": "token_ids" if caps["gen_tokens"] else "text_fallback",
            "total_tokens": total_spec_tokens,
            "token_diffs": total_spec_diffs,
            "exact_rate": spec_match_rate,
            "answers_ok": spec_answers_ok,
            "answers_total": len(cases),
            "content_exact_prompts": spec_content_exact,
            "avg_tokens_per_verify": avg_tpv,
            "spec_graph_states": spec_perf.spec_graph_states,
            "decode_graph_states": spec_perf.decode_graph_states,
            "path_verify": path_verify_report,
            "per_case": spec_rows,
        }

        long_report: dict[str, Any] = {"enabled": False, "windows": []}
        if args.with_long:
            if args.long_lengths:
                raw_lens = [s.strip() for s in args.long_lengths.split(",") if s.strip()]
            elif args.full_long:
                raw_lens = ["4K", "32K", "224K", "500K"]
            elif args.quick:
                raw_lens = ["4K"]
            else:
                raw_lens = ["4K", "32K"]

            parsed_lens = [parse_length_label(x) for x in raw_lens]
            max_len = max(tok for _, tok in parsed_lens)
            long_ctx_val = args.long_ctx
            if long_ctx_val == "auto" and max_len <= 65536:
                long_ctx_val = str(max(max_len + 4096, 40960))

            needle_items: list[dict[str, Any]] = []
            passkeys: dict[str, str] = {}
            labels_map: dict[str, tuple[str, int]] = {}
            for lbl, tok in parsed_lens:
                it, key = build_needle_prompt(lbl, tok)
                needle_items.append(it)
                passkeys[it["name"]] = key
                labels_map[it["name"]] = (lbl, tok)

            long_args = [
                "--profile",
                args.profile,
                "--dense",
                args.dense,
                "--kv",
                args.kv,
                "--drafter",
                args.spec_drafter,
                "--ctx",
                long_ctx_val,
                "--embed-host",
                "--no-vision",
                *cand_extra,
                *spec_extra,
            ]
            long_out, long_perf, _, _ = run_gen_batch(
                binary, model, long_args, needle_items, args.effort, work_dir, "long", caps["gen_tokens"]
            )
            all_perf_warnings.extend(long_perf.warnings)
            windows_out: list[dict[str, Any]] = []
            for row in long_out:
                key = passkeys[row["name"]]
                lbl, target_tok = labels_map[row["name"]]
                hay = row["content"] if row["content"].strip() else row["raw_text"]
                ok = key in hay
                prefill_s = float(row.get("prefill_s", 0.0))
                ptok = int(row.get("prompt_tokens", 0))
                windows_out.append({
                    "label": lbl,
                    "target_tokens": target_tok,
                    "prompt_tokens": ptok,
                    "prefill_tok_s": (ptok / prefill_s) if prefill_s > 0.0 else 0.0,
                    "ttft_ms": float(row.get("ttft_s", 0.0)) * 1000.0,
                    "expected": key,
                    "ok": ok,
                    "note": "ok" if ok else f"got={hay.strip()[:60]!r}",
                })
            long_report = {"enabled": True, "windows": windows_out}

        checks: list[dict[str, Any]] = []
        for cand in candidates:
            tag = f"{cand['dense']}+{cand['kv']}"
            lr = cand["logits"]
            if lr is not None:
                checks.append({
                    "group": f"1. Quant Fidelity ({tag} vs BF16)",
                    "metric": "Mean KL Divergence",
                    "meaning": "Average logit distribution distance from unquantized BF16 (lower = closer; 0.0000 = identical)",
                    "measured": f"{lr['mean_kl']:.5f}",
                    "threshold": f"<= {args.max_mean_kl:.4f}",
                    "pass": lr["mean_kl"] <= args.max_mean_kl,
                })
                checks.append({
                    "group": f"1. Quant Fidelity ({tag} vs BF16)",
                    "metric": "Max Stage KL Divergence",
                    "meaning": "Worst single-step logit drift from BF16 across prefill + decode (lower = better)",
                    "measured": f"{lr['max_kl']:.5f}",
                    "threshold": f"<= {args.max_stage_kl:.4f}",
                    "pass": lr["max_kl"] <= args.max_stage_kl,
                })
                checks.append({
                    "group": f"1. Quant Fidelity ({tag} vs BF16)",
                    "metric": "Top-1 Greedy Agreement",
                    "meaning": "Share of prefill + decode steps picking the exact same argmax token as BF16 (higher = better; 100% = identical)",
                    "measured": f"{lr['top1_rate'] * 100.0:.2f}% ({lr['top1_matches']}/{lr['stages']})",
                    "threshold": f">= {args.min_top1 * 100.0:.1f}%",
                    "pass": lr["top1_rate"] >= args.min_top1,
                })
                checks.append({
                    "group": f"1. Quant Fidelity ({tag} vs BF16)",
                    "metric": "Logit RMSE / Cosine",
                    "meaning": "Full-vocab (200K tokens) root-mean-square error (lower = better) and cosine similarity (higher = better; 1.000000 = identical)",
                    "measured": f"RMSE {lr['mean_rmse']:.4f} / cos {lr['mean_cosine']:.6f}",
                    "threshold": f"cos >= {args.min_cosine:.4f}",
                    "pass": lr["mean_cosine"] >= args.min_cosine,
                })
            else:
                checks.append({
                    "group": f"1. Quant Fidelity ({tag} vs BF16)",
                    "metric": "Full-Vocab Logit KL",
                    "meaning": "Requires seppia validate --record-logits binary hook (not present in this binary)",
                    "measured": "N/A (legacy binary)",
                    "threshold": "hook required",
                    "pass": True,
                })

            checks.append({
                "group": f"1. Greedy Quality ({tag} vs BF16)",
                "metric": "Exact Answer Accuracy",
                "meaning": "Deterministic math, code-exec, reasoning, factual & multi-turn tasks solved right (higher = better; 100% = all correct)",
                "measured": f"{cand['answers_passed']}/{cand['answers_total']} (BF16: {cand['bf16_answers_passed']}/{cand['answers_total']})",
                "threshold": f">= {args.min_answer_rate * 100.0:.0f}%",
                "pass": cand["answer_rate"] >= args.min_answer_rate,
            })
            checks.append({
                "group": f"1. Greedy Quality ({tag} vs BF16)",
                "metric": "Greedy Token Overlap vs BF16",
                "meaning": "Multi-token greedy sequence agreement with unquantized BF16 (higher = closer; 100% = identical)",
                "measured": f"{cand['mean_bf16_agreement'] * 100.0:.1f}%",
                "threshold": "informational",
                "pass": True,
            })

        if path_verify_report is not None:
            vp_tok = int(path_verify_report["tokens"])
            vp_over = int(path_verify_report["over_margin"])
            vp_non = int(path_verify_report["non_argmax"])
            vp_gap = float(path_verify_report["max_gap"])
            vp_valid = 100.0 * (vp_tok - vp_over) / vp_tok if vp_tok else 100.0
            checks.append({
                "group": f"2. Speculative Invariance ({args.spec_drafter} vs M=1)",
                "metric": "Width-1 Argmax Path Invariance",
                "meaning": "Every speculative token replayed through M=1 logits has 0 violations above BF16 tie margin (100.0% / 0 violations required)",
                "measured": f"{vp_valid:.2f}% ({vp_over} > {args.tie_margin:.2f} margin, {vp_non}/{vp_tok} ties, max_gap {vp_gap:.4f})",
                "threshold": f"0 violations, max_gap <= {args.tie_margin:.2f}",
                "pass": vp_over == 0 and vp_gap <= args.tie_margin,
            })

        checks.append({
            "group": f"2. Speculative Invariance ({args.spec_drafter} vs none)",
            "metric": "Final Answer & Content Identity",
            "meaning": "Exact final answer correctness and text identity between speculative and plain greedy decode (100% required)",
            "measured": (
                f"{spec_answers_ok}/{len(cases)} ok, {spec_content_exact}/{len(cases)} exact content "
                f"({avg_tpv:.2f} tok/verify)"
            ),
            "threshold": f"{len(cases)}/{len(cases)} ok & exact",
            "pass": spec_answers_ok == len(cases) and spec_content_exact == len(cases),
        })

        checks.append({
            "group": f"2. Speculative Invariance ({args.spec_drafter} vs none)",
            "metric": "Direct Free-Run Token Identity",
            "meaning": "Raw token-ID match without tie-margin forgiveness; M=1 GEMV vs M>1 verify BF16 rounding can flip near-ties (100% if --strict-bit-exact)",
            "measured": f"{spec_match_rate * 100.0:.2f}% ({total_spec_diffs} diffs / {total_spec_tokens} tok)",
            "threshold": "0 diffs" if args.strict_bit_exact else "informational (guarded by Width-1 Path)",
            "pass": (total_spec_diffs == 0) if args.strict_bit_exact else True,
        })

        checks.append({
            "group": "2. Runtime Fast-Path Health",
            "metric": "Perf Fallback Warnings",
            "meaning": "Count of [seppia:perf:warn] fallback alerts emitted on stderr (lower = better; 0 required)",
            "measured": str(len(all_perf_warnings)),
            "threshold": "0",
            "pass": len(all_perf_warnings) == 0,
        })

        if long_report["enabled"]:
            wins = long_report["windows"]
            n_ok = sum(1 for w in wins if w["ok"])
            lbls = ",".join(w["label"] for w in wins)
            checks.append({
                "group": f"3. Long-Context Sanity ({lbls})",
                "metric": "Exact Needle Recall",
                "meaning": "Hidden passkey recall at target context depths under KV quantization (higher = better; 100% ok required)",
                "measured": f"{n_ok}/{len(wins)} ok",
                "threshold": f"{len(wins)}/{len(wins)} ok",
                "pass": n_ok == len(wins),
            })

        overall_pass = all(c["pass"] for c in checks)
        elapsed_s = time.monotonic() - t_start
        report = {
            "pass": overall_pass,
            "elapsed_s": elapsed_s,
            "binary": str(binary),
            "model": str(model),
            "gpu_name": gpu_name,
            "profile": args.profile,
            "capabilities": caps,
            "thresholds": thresholds,
            "checks": checks,
            "candidates": candidates,
            "spec_invariance": spec_report,
            "long_context": long_report,
            "perf_warnings": all_perf_warnings,
        }

        md = format_markdown(report)
        print(md)

        if args.json_out:
            p = Path(args.json_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.markdown_out:
            p = Path(args.markdown_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(md, encoding="utf-8")

        return 0 if overall_pass else 1
    finally:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
