"""Deep reasoning + Salivo compiler eval (pass@1 / pass@k).

Tests three categories that scripts/eval_cieri.py does not cover:
  1. Multi-step logic, math & algorithmic reasoning
  2. Debugging & edge-case analysis
  3. Salivo code generation verified by real `sf check` (supports SALIVO_BACKEND=kiln)

Usage:
    python scripts/eval_reasoning.py --samples 3 --k 3 [--kiln] [--no-think]
    python scripts/eval_reasoning.py --dry-run   # verify harness & sandbox without loading the model
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "cieri"))

from sandbox import sandboxed_check_salivo  # noqa: E402

SALIVO_BLOCK_RE = re.compile(r"```(?:salivo|sal)?\s*\n(.*?)```", re.S)


def extract_answer(text: str) -> str:
    """Return final answer after </think> and last tool result, stripped of <note> tags."""
    text = text.split("</think>")[-1].split("</tool_result>")[-1]
    return re.sub(r"<note>.*?</note>", "", text, flags=re.S).strip()


def extract_think(text: str) -> str:
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    return m.group(1).strip() if m else ""


def extract_salivo_code(answer: str) -> str:
    # The LAST complete program: when the harness auto-fixes or repairs code, the verified version comes after the draft
    for block in reversed(SALIVO_BLOCK_RE.findall(answer)):
        if "func " in block and ("><" in block or "module " in block):
            return block.strip()
    m = SALIVO_BLOCK_RE.search(answer)
    if m:
        return m.group(1).strip()
    # Fallback: detect bare unfenced Salivo code (e.g. starting with `module ...;` or `><salivo.`)
    bare = re.search(r"(?:^|\n)((?:module\s+[\w.]+;\s*)?><salivo\.[^\n]+[\s\S]*)", answer)
    if bare and "func " in bare.group(1):
        return bare.group(1).strip()
    return ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (HumanEval)."""
    if n < k or k <= 0:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def check_salivo_compile(answer: str, use_kiln: bool = False, required_tokens=()) -> tuple[bool, str]:
    code = extract_salivo_code(answer)
    if not code:
        return False, "no Salivo code block found"
    for tok in required_tokens:
        if tok not in code:
            return False, f"missing required token: {tok}"
    prev_backend = os.environ.get("SALIVO_BACKEND")
    try:
        if use_kiln:
            os.environ["SALIVO_BACKEND"] = "kiln"
        res = sandboxed_check_salivo(code)
    finally:
        if use_kiln:
            if prev_backend is None:
                os.environ.pop("SALIVO_BACKEND", None)
            else:
                os.environ["SALIVO_BACKEND"] = prev_backend
    if res["status"] == "OK":
        return True, "OK"
    return False, f"{res['status']}: {res['message'][:160]}"


def _num_match(answer: str, expected: str) -> tuple[bool, str]:
    cleaned = answer.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return False, f"no number in {answer[:80]!r}"
    # Require the final number to match (prevents false positives when prose repeats prompt digits like "5 machines")
    ok = nums[-1] == expected
    return ok, f"got {nums[-1]} (expected {expected})"


def _all_match(answer: str, terms: list[str]) -> tuple[bool, str]:
    low = answer.lower()
    missing = [t for t in terms if t.lower() not in low]
    return (not missing), ("OK" if not missing else f"missing: {missing}")


# ---------------------------------------------------------------------------
# Eval suite
# ---------------------------------------------------------------------------
# Each item: (id, category, prompt, check_fn(answer, use_kiln) -> (ok, detail))
CASES = [
    # --- Category 1: Multi-step logic & math reasoning ---
    (
        "logic-bat-ball",
        "reasoning",
        "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost in cents? Reply with the number only after thinking.",
        lambda a, _k: _num_match(a, "5"),
    ),
    (
        "logic-widgets",
        "reasoning",
        "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets? End with just the number.",
        lambda a, _k: _num_match(a, "5"),
    ),
    (
        "logic-lily-pad",
        "reasoning",
        "A patch of lily pads doubles in size every day. If it takes 48 days to cover the entire lake, on what day does it cover half the lake? End with just the number.",
        lambda a, _k: _num_match(a, "47"),
    ),
    (
        "logic-rate-meet",
        "reasoning",
        "Two trains are 300 km apart heading toward each other at 60 km/h and 90 km/h. How many hours until they meet? End with just the number.",
        lambda a, _k: _num_match(a, "2"),
    ),
    (
        "logic-mod-cycle",
        "reasoning",
        "What is 7^4 mod 10? Show your steps and end with just the digit.",
        lambda a, _k: _num_match(a, "1"),
    ),
    (
        "logic-pigeonhole",
        "reasoning",
        "A drawer has 10 black socks and 10 white socks. In the dark, what is the minimum number of socks you must pull to guarantee a matching pair? End with just the number.",
        lambda a, _k: _num_match(a, "3"),
    ),
    (
        "algo-bsearch-steps",
        "reasoning",
        "In the worst case, what is the minimum number of comparisons needed for binary search on a sorted array of 1024 distinct elements? End with just the number.",
        lambda a, _k: _num_match(a, "10"),
    ),
    # --- Category 2: Debugging & architecture reasoning ---
    (
        "debug-binary-mid",
        "debugging",
        "A C/Salivo binary search computes `mid = (low + high) / 2` with 32-bit signed ints. What bug can happen for very large arrays and how do you fix it?",
        lambda a, _k: _all_match(a, ["overflow", "low + (high - low)"]),
    ),
    (
        "debug-salivo-import",
        "debugging",
        "This Salivo snippet fails to compile:\n```salivo\nmodule app.main;\n><salivo.std.core, salivo.std.collections;\npub func main() -> int { outln(\"hi\"); return 0; }\n```\nExplain the import syntax bug and show the corrected import line.",
        lambda a, _k: _all_match(a, ["><salivo.std.core::{", "outln"]),
    ),
    (
        "debug-raii-drop",
        "debugging",
        "In Salivo, what trait provides deterministic cleanup when a struct goes out of scope, and what method signature does it require?",
        lambda a, _k: _all_match(a, ["Drop", "func drop(self)"]),
    ),
    (
        "debug-type-law",
        "debugging",
        "Why is `pub struct tcp_client_config { int port; }` invalid under Salivo's type naming rules? Give the corrected struct name.",
        lambda a, _k: _all_match(a, ["TcpClientConfig", "underscore"]),
    ),
    # --- Category 3: Salivo compiler pass@1 / pass@k ---
    (
        "salivo-sum-vec",
        "salivo_compile",
        "Write a complete Salivo program that creates a `Vec<int>` with values 10, 20, 30, computes their sum in a loop, and prints the sum.",
        lambda a, k: check_salivo_compile(a, k, required_tokens=["vecNew", "push", "pub func main() -> int"]),
    ),
    (
        "salivo-point-struct",
        "salivo_compile",
        "Write a complete Salivo program with a `pub struct Point { int x; int y; }`, a function `manhattan(p: Point) -> int` returning |x|+|y|, and a `main()` that prints the result.",
        lambda a, k: check_salivo_compile(a, k, required_tokens=["struct Point", "func manhattan", "pub func main() -> int"]),
    ),
    (
        "salivo-drop-guard",
        "salivo_compile",
        "Write a complete Salivo program defining a `pub struct ResourceGuard { int id; }` with `impl Drop for ResourceGuard` printing when released, and instantiate it in `main()`.",
        lambda a, k: check_salivo_compile(a, k, required_tokens=["struct ResourceGuard", "Drop", "func drop(self)"]),
    ),
    (
        "salivo-fib-iter",
        "salivo_compile",
        "Write a complete Salivo program with an iterative function `fib(n: int) -> int` and print `fib(10)` in `main()`.",
        lambda a, k: check_salivo_compile(a, k, required_tokens=["func fib", "pub func main() -> int"]),
    ),
    (
        "salivo-enum-match",
        "salivo_compile",
        "Write a complete Salivo program defining `pub enum Mode { Fast, Slow }` and a function that handles both variants and returns an `int`, called from `main()`.",
        lambda a, k: check_salivo_compile(a, k, required_tokens=["enum Mode", "Fast", "Slow", "pub func main() -> int"]),
    ),
]


def run_dry(use_kiln: bool = False):
    """Sanity-check the harness and Salivo compiler sandbox without loading the LLM."""
    print(f"[dry-run] Checking {len(CASES)} eval cases (kiln={use_kiln})...")
    ok, detail = check_salivo_compile(
        "```salivo\nmodule eval.dryrun;\n\n><salivo.std.core::{outln};\n\npub func main() -> int {\n    outln(\"eval ok\");\n    return 0;\n}\n```",
        use_kiln=use_kiln,
        required_tokens=["pub func main() -> int"],
    )
    print(f"[dry-run] Sandbox sf check result: ok={ok}, detail={detail}")
    assert abs(pass_at_k(3, 1, 1) - (1 / 3)) < 1e-6
    assert abs(pass_at_k(3, 1, 3) - 1.0) < 1e-6
    assert abs(pass_at_k(3, 0, 3) - 0.0) < 1e-6
    print("[dry-run] pass@k math verified. Harness ready.")


def run_eval(samples: int, k: int, think: bool, temperature: float, use_kiln: bool, categories: set[str] | None, model_gguf: str = "", lora_gguf: str = ""):
    if model_gguf:
        os.environ["CIERI_MODEL_PATH"] = str(Path(model_gguf).resolve())
    if lora_gguf:
        os.environ["CIERI_LORA_PATH"] = str(Path(lora_gguf).resolve())
    import engine_server as es

    es.load_model()
    selected = [c for c in CASES if not categories or c[1] in categories]
    results = []
    by_cat: dict[str, list[dict]] = {}
    t0 = time.time()

    for cid, cat, prompt, check_fn in selected:
        passed_count = 0
        think_lens = []
        details = []
        for s_idx in range(samples):
            raw = "".join(es.generate([{"role": "user", "content": prompt}], think=think, temperature=temperature))
            ans = extract_answer(raw)
            th = extract_think(raw)
            think_lens.append(len(th))
            ok, detail = check_fn(ans, use_kiln)
            passed_count += int(ok)
            details.append({"sample": s_idx, "ok": ok, "detail": detail, "think_chars": len(th), "answer_preview": ans[:160]})
            mark = "PASS" if ok else "FAIL"
            print(f"  [{cat}] {cid} #{s_idx + 1}/{samples}: {mark} ({detail})")

        p1 = pass_at_k(samples, passed_count, 1)
        pk = pass_at_k(samples, passed_count, min(k, samples))
        rec = {
            "id": cid,
            "category": cat,
            "passed": passed_count,
            "samples": samples,
            "pass@1": round(p1, 4),
            f"pass@{min(k, samples)}": round(pk, 4),
            "avg_think_chars": round(sum(think_lens) / max(1, len(think_lens)), 1),
            "details": details,
        }
        results.append(rec)
        by_cat.setdefault(cat, []).append(rec)

    elapsed = round(time.time() - t0, 1)
    print("\n=== Reasoning & Compiler Eval Summary ===")
    k_key = f"pass@{min(k, samples)}"
    summary = {"elapsed_s": elapsed, "samples": samples, "k": min(k, samples), "think": think, "kiln": use_kiln, "categories": {}}
    for cat, items in by_cat.items():
        avg_p1 = sum(i["pass@1"] for i in items) / len(items)
        avg_pk = sum(i[k_key] for i in items) / len(items)
        summary["categories"][cat] = {"count": len(items), "pass@1": round(avg_p1, 4), k_key: round(avg_pk, 4)}
        print(f"  {cat:16s}  pass@1={avg_p1:.1%}  {k_key}={avg_pk:.1%}  (n={len(items)})")

    overall_p1 = sum(r["pass@1"] for r in results) / max(1, len(results))
    overall_pk = sum(r[k_key] for r in results) / max(1, len(results))
    summary["overall"] = {"pass@1": round(overall_p1, 4), k_key: round(overall_pk, 4)}
    print(f"  {'OVERALL':16s}  pass@1={overall_p1:.1%}  {k_key}={overall_pk:.1%}  ({elapsed}s)")

    out_path = BASE_DIR / ".cache" / "eval_reasoning_report.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--kiln", action="store_true", help="Run sf check with SALIVO_BACKEND=kiln")
    ap.add_argument("--model-gguf", default="", help="Optional path to a specific GGUF model file (overrides CIERI_MODEL_PATH)")
    ap.add_argument("--lora-gguf", default="", help="Optional path to a GGUF LoRA adapter (overrides CIERI_LORA_PATH)")
    ap.add_argument("--category", action="append", help="Filter categories (reasoning, debugging, salivo_compile)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        run_dry(use_kiln=args.kiln)
    else:
        run_eval(args.samples, args.k, not args.no_think, args.temperature, args.kiln, set(args.category) if args.category else None, model_gguf=args.model_gguf, lora_gguf=args.lora_gguf)
