"""Clean, deduplicate, and syntax-normalize Cieri CoT SFT datasets.

Fixes the three biggest data-quality bugs found in the training corpus:
  1. Removes near-duplicate template spam (e.g. `(Production Variant #0001..0600)` sharing identical code/thinking).
  2. Fixes contradictory Salivo import syntax inside <think> traces (`><salivo.std.a, salivo.std.b;` -> canonical `><salivo.std.mod::{...};`).
  3. Optionally filters Salivo code blocks through `sf check` (with optional `SALIVO_BACKEND=kiln`).

Usage:
    python scripts/clean_cot_datasets.py
    python scripts/clean_cot_datasets.py --verify --kiln --max-per-code 1
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
sys.path.insert(0, str(BASE_DIR / "cieri"))

SOURCE_FILES = [
    "cieri_advanced_dsa_sft.jsonl",
    "smart_ai_expert_sft.jsonl",
    "cieri_mastery_cot_sft.jsonl",
    "cieri_cycle2_architectures_cot.jsonl",
    "cieri_deep_cot_longform.jsonl",
]

OUT_FILE = DATASETS_DIR / "cieri_clean_cot_sft.jsonl"

# Matches contradictory multi-module comma imports inside <think> prose: ><salivo.std.core, salivo.std.net;
BAD_IMPORT_RE = re.compile(r"><salivo\.std\.[a-z_]+(?:\s*,\s*salivo\.std\.[a-z_]+)+;")
VARIANT_TAG_RE = re.compile(r"\s*\(Production Variant #\d+\)\s*$", re.I)
CODE_BLOCK_RE = re.compile(r"```(?:salivo|sal)?\s*\n(.*?)```", re.S)


def fix_bad_import_syntax(text: str) -> tuple[str, int]:
    """Replace contradictory comma-separated >< imports with canonical per-module syntax."""
    count = 0

    def _repl(match: re.Match) -> str:
        nonlocal count
        count += 1
        mods = re.findall(r"salivo\.std\.[a-z_]+", match.group(0))
        return " ".join(f"><{m}::{{...}};" for m in mods)

    return BAD_IMPORT_RE.sub(_repl, text), count


def normalize_for_dedup(text: str) -> str:
    """Normalize numbered module names and whitespace so template clones hash identically."""
    s = re.sub(r"module\s+[\w.]+\s*;", "module X;", text)
    s = VARIANT_TAG_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8", errors="ignore")).hexdigest()


def extract_salivo_code(answer: str) -> str:
    for block in CODE_BLOCK_RE.findall(answer):
        if "func " in block and ("><" in block or "module " in block):
            return block.strip()
    return ""


def clean_datasets(verify: bool = False, use_kiln: bool = False, max_per_code: int = 1, max_chars: int = 12000, workers: int = 8, out_file: Path | None = None):
    if verify:
        from sandbox import sandboxed_check_salivo
        if use_kiln:
            os.environ["SALIVO_BACKEND"] = "kiln"

    target_out = out_file or (DATASETS_DIR / "cieri_clean_verified_cot_sft.jsonl" if verify else OUT_FILE)

    # Import canonical system prompt from engine_server without loading the GPU model
    engine_src = (BASE_DIR / "cieri" / "engine_server.py").read_text(encoding="utf-8")
    m = re.search(r'CIERI_SYSTEM_PROMPT\s*=\s*"""(.*?)"""', engine_src, re.S)
    system_prompt = m.group(1) if m else ""

    seen_code_counts: dict[str, int] = {}
    seen_prompt_ans: set[str] = set()
    candidates = []
    stats = {
        "total_read": 0,
        "dropped_bad_json": 0,
        "dropped_empty": 0,
        "dropped_too_long": 0,
        "dropped_dup_exact": 0,
        "dropped_dup_code": 0,
        "dropped_compile_fail": 0,
        "fixed_imports": 0,
        "kept": 0,
        "by_source": {},
    }

    for fname in SOURCE_FILES:
        path = DATASETS_DIR / fname
        if not path.exists():
            print(f"[skip] {fname} not found")
            continue
        src_cand = 0
        src_read = 0
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                stats["total_read"] += 1
                src_read += 1
                try:
                    obj = json.loads(line)
                    msgs = obj.get("messages", [])
                except Exception:
                    stats["dropped_bad_json"] += 1
                    continue
                if len(msgs) < 2:
                    stats["dropped_empty"] += 1
                    continue

                user_msg = next((x["content"] for x in msgs if x.get("role") == "user"), "")
                asst_msg = msgs[-1].get("content", "")
                if not user_msg.strip() or not asst_msg.strip():
                    stats["dropped_empty"] += 1
                    continue

                # Clean user prompt variant tags and fix contradictory import syntax
                user_clean = VARIANT_TAG_RE.sub("", user_msg).strip()
                asst_clean, n_fixed = fix_bad_import_syntax(asst_msg)
                stats["fixed_imports"] += n_fixed

                if len(asst_clean) > max_chars:
                    stats["dropped_too_long"] += 1
                    continue

                # Deduplicate exact (prompt, answer) pairs
                pa_key = content_hash(user_clean + "\n||\n" + asst_clean)
                if pa_key in seen_prompt_ans:
                    stats["dropped_dup_exact"] += 1
                    continue

                # Deduplicate cloned code blocks (the main source of template spam)
                code = extract_salivo_code(asst_clean)
                if code:
                    code_key = content_hash(code)
                    if seen_code_counts.get(code_key, 0) >= max_per_code:
                        stats["dropped_dup_code"] += 1
                        continue
                    seen_code_counts[code_key] = seen_code_counts.get(code_key, 0) + 1

                seen_prompt_ans.add(pa_key)
                out_msgs = []
                if system_prompt:
                    out_msgs.append({"role": "system", "content": system_prompt})
                out_msgs.append({"role": "user", "content": user_clean})
                out_msgs.append({"role": "assistant", "content": asst_clean})
                candidates.append(({"messages": out_msgs, "source": fname}, code))
                src_cand += 1

        stats["by_source"][fname] = {"read": src_read, "dedup_kept": src_cand}
        print(f"  {fname:38s} read={src_read:5d} -> dedup={src_cand:4d}")

    if verify:
        t0 = time.time()
        to_check = [(idx, code) for idx, (_, code) in enumerate(candidates) if code]
        print(f"\n[verify] Checking {len(to_check)} Salivo snippets in parallel (workers={workers}, kiln={use_kiln})...")
        ok_map: dict[int, bool] = {}

        def _check_one(item):
            idx, code = item
            res = sandboxed_check_salivo(code, timeout=15)
            return idx, (res["status"] == "OK")

        done = 0
        passed = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_check_one, item) for item in to_check]
            for fut in as_completed(futs):
                idx, ok = fut.result()
                ok_map[idx] = ok
                done += 1
                passed += int(ok)
                if done % 100 == 0 or done == len(to_check):
                    print(f"  [verify] {done}/{len(to_check)} checked (pass={passed}, fail={done - passed}, {time.time() - t0:.1f}s)")

        kept = []
        for idx, (row, code) in enumerate(candidates):
            if code and not ok_map.get(idx, False):
                stats["dropped_compile_fail"] += 1
                continue
            kept.append(row)
    else:
        kept = [row for row, _ in candidates]

    stats["kept"] = len(kept)

    with open(target_out, "w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n=== Clean CoT Dataset Summary ===")
    print(f"  Total read:           {stats['total_read']}")
    print(f"  Fixed bad >< imports: {stats['fixed_imports']}")
    print(f"  Dropped exact dups:   {stats['dropped_dup_exact']}")
    print(f"  Dropped cloned code:  {stats['dropped_dup_code']}")
    print(f"  Dropped compile fail: {stats['dropped_compile_fail']}")
    print(f"  Final clean samples:  {stats['kept']} -> {target_out}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Compile-check Salivo blocks via sf check")
    ap.add_argument("--kiln", action="store_true", help="Use SALIVO_BACKEND=kiln when --verify is set")
    ap.add_argument("--workers", type=int, default=8, help="Parallel compiler workers for --verify")
    ap.add_argument("--max-per-code", type=int, default=1, help="Max samples allowed to share the same normalized code")
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--out", default="", help="Optional output JSONL path")
    args = ap.parse_args()
    clean_datasets(
        verify=args.verify,
        use_kiln=args.kiln,
        max_per_code=args.max_per_code,
        max_chars=args.max_chars,
        workers=args.workers,
        out_file=Path(args.out) if args.out else None,
    )
