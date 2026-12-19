"""Build a balanced 70/30 reasoning + Kiln-verified Salivo SFT dataset.

Prevents the catastrophic forgetting observed when training on 100% Salivo templates:
  - ~70% general step-by-step math reasoning (openai/gsm8k), code reasoning
    (iamtarun/python_code_instructions_18k_alpaca), and core debugging/format/chat examples.
  - ~30% unique, Kiln-verified Salivo examples sampled from
    datasets/cieri_clean_verified_cot_sft.jsonl.

Uses the Hugging Face Datasets Server REST API with Python stdlib (no extra deps).

Usage:
    python scripts/build_balanced_cot_dataset.py [--total 2000] [--salivo-ratio 0.30] [--seed 42]
"""
import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
SALIVO_SRC = DATASETS_DIR / "cieri_clean_verified_cot_sft.jsonl"
OUT_FILE = DATASETS_DIR / "cieri_balanced_70_30_sft.jsonl"

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def load_system_prompt() -> str:
    src = (BASE_DIR / "cieri" / "engine_server.py").read_text(encoding="utf-8")
    m = re.search(r'CIERI_SYSTEM_PROMPT\s*=\s*"""(.*?)"""', src, re.S)
    return m.group(1) if m else ""


def fetch_hf_rows(dataset: str, config: str, split: str, target_count: int, page_size: int = 100) -> list[dict]:
    rows = []
    offset = 0
    while len(rows) < target_count:
        length = min(page_size, target_count - len(rows))
        params = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        })
        url = f"{HF_ROWS_URL}?{params}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Cieri-Dataset-Builder/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[warn] HF fetch failed for {dataset} offset={offset}: {e}")
            break
        batch = data.get("rows", [])
        if not batch:
            break
        for item in batch:
            if isinstance(item, dict) and "row" in item:
                rows.append(item["row"])
        offset += len(batch)
        time.sleep(0.15)
    print(f"[hf] Fetched {len(rows)} rows from {dataset} ({split})")
    return rows


def gsm8k_to_sample(row: dict, system_prompt: str) -> dict | None:
    q = str(row.get("question", "")).strip()
    a = str(row.get("answer", "")).strip()
    if not q or "####" not in a:
        return None
    reasoning, final = a.rsplit("####", 1)
    reasoning = re.sub(r"<<[^>]*>>", "", reasoning).strip()
    final = final.strip()
    if not reasoning or not final:
        return None
    asst = f"<think>\n{reasoning}\n</think>\n\n{final}"
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q},
            {"role": "assistant", "content": asst},
        ],
        "source": "openai/gsm8k",
    }


def code_to_sample(row: dict, system_prompt: str) -> dict | None:
    instr = str(row.get("instruction", "")).strip()
    inp = str(row.get("input", "")).strip()
    out = str(row.get("output", "")).strip()
    if not instr or not out or len(out) > 2500:
        return None
    user = f"{instr}\n\n{inp}".strip() if inp else instr
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user},
            {"role": "assistant", "content": out},
        ],
        "source": "iamtarun/python_code_instructions_18k_alpaca",
    }


def curated_anchors(system_prompt: str) -> list[dict]:
    """High-signal anti-forgetting anchors: short format, debugging, no-tool chat, Salivo core laws."""
    pairs = [
        (
            "Reply with only the word YES.",
            "YES",
        ),
        (
            "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost in cents?",
            "<think>\nLet the ball cost x cents. Then the bat costs x + 100 cents.\nTogether: x + (x + 100) = 110 -> 2x = 10 -> x = 5 cents.\nCheck: ball = 5c, bat = 105c, sum = 110c.\n</think>\n\n5",
        ),
        (
            "Why is `mid = (low + high) / 2` risky for 32-bit signed ints in binary search, and how do you fix it?",
            "<think>\nIf low and high are both large positive 32-bit signed integers, low + high can exceed INT32_MAX (2,147,483,647) and trigger signed integer overflow.\nUsing low + (high - low) / 2 avoids overflowing because high - low stays within range when high >= low.\n</think>\n\n`low + high` can overflow a 32-bit signed integer when both bounds are large. Compute `mid = low + (high - low) / 2` instead.",
        ),
        (
            "Where are dynamic vector helpers (`Vec`, `vecNew`, `push`, `get`) imported from in Salivo?",
            "Import them from `salivo.std.collections`, never `salivo.std.core`:\n\n```salivo\n><salivo.std.collections::{Vec, vecNew, push, get, veclen};\n```",
        ),
        (
            "Is `abs` in `salivo.std.core` or `salivo.std.math`?",
            "`abs` is in `salivo.std.math`, not `salivo.std.core`:\n\n```salivo\n><salivo.std.math::{abs};\n```",
        ),
        (
            "Why is `pub struct tcp_client_config { int port; }` invalid in Salivo?",
            "Salivo enforces the zero-underscore PascalCase type naming law: struct, enum, and trait names cannot contain underscores. Use `pub struct TcpClientConfig { int port; }` instead.",
        ),
        (
            "How do you write stream imports for multiple Salivo modules?",
            "Use one import statement per module naming the exact symbols you use:\n\n```salivo\n><salivo.std.core::{outln};\n><salivo.std.collections::{Vec, vecNew, push};\n```",
        ),
        (
            "What is the minimal complete Salivo program?",
            "```salivo\nmodule app.main;\n\n><salivo.std.core::{outln};\n\npub func main() -> int {\n    outln(\"Hello, Salivo!\");\n    return 0;\n}\n```",
        ),
        (
            "How do you build and verify a Salivo app with the Kiln backend?",
            "Run `SALIVO_BACKEND=kiln sf build app.sal` (or `sf run app.sal`). Kiln also supports capability checks (`--deny net,process`, `--caps app.caps`), memory budgets (`--budget app.json`), machine-code verification (`--certify`), and instruction bounds (`--sla N`).",
        ),
        (
            "Hi! How are you?",
            "Hey! I'm doing great and running locally on your GPU. What would you like to build, debug, or explore today?",
        ),
    ]
    return [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": u},
                {"role": "assistant", "content": a},
            ],
            "source": "curated_anchor",
        }
        for u, a in pairs
    ]


def build(total: int = 2000, salivo_ratio: float = 0.30, seed: int = 42, offline: bool = False):
    rng = random.Random(seed)
    system_prompt = load_system_prompt()

    salivo_target = int(total * salivo_ratio)
    general_target = total - salivo_target

    # 1. Load Kiln-verified Salivo samples
    salivo_pool = []
    if SALIVO_SRC.exists():
        with open(SALIVO_SRC, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if obj.get("messages"):
                        obj["messages"][0]["content"] = system_prompt
                        salivo_pool.append({"messages": obj["messages"], "source": obj.get("source", "salivo_verified")})
                except Exception:
                    continue
    rng.shuffle(salivo_pool)
    salivo_selected = salivo_pool[:salivo_target]

    # 2. Anchors (repeated gently to stabilize format/laws without overfitting)
    anchors = curated_anchors(system_prompt) * 3

    # 3. General reasoning (math + code)
    general_samples = list(anchors)
    if not offline:
        rem = max(0, general_target - len(general_samples))
        math_target = int(rem * 0.65)
        code_target = rem - math_target

        gsm_raw = fetch_hf_rows("openai/gsm8k", "main", "train", int(math_target * 1.15))
        gsm_parsed = [s for r in gsm_raw if (s := gsm8k_to_sample(r, system_prompt))]
        rng.shuffle(gsm_parsed)
        general_samples.extend(gsm_parsed[:math_target])

        code_raw = fetch_hf_rows("iamtarun/python_code_instructions_18k_alpaca", "default", "train", int(code_target * 1.25))
        code_parsed = [s for r in code_raw if (s := code_to_sample(r, system_prompt))]
        rng.shuffle(code_parsed)
        general_samples.extend(code_parsed[:code_target])

    combined = general_samples + salivo_selected
    rng.shuffle(combined)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_src: dict[str, int] = {}
    for row in combined:
        src = row.get("source", "unknown")
        by_src[src] = by_src.get(src, 0) + 1

    print("\n=== Balanced 70/30 CoT Dataset Summary ===")
    for k, v in sorted(by_src.items(), key=lambda x: -x[1]):
        print(f"  {k:46s} {v:5d} ({v / max(1, len(combined)):.1%})")
    print(f"  {'TOTAL':46s} {len(combined):5d} -> {OUT_FILE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=2000)
    ap.add_argument("--salivo-ratio", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    build(total=args.total, salivo_ratio=args.salivo_ratio, seed=args.seed, offline=args.offline)
