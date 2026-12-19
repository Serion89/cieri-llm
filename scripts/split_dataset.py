"""Stratified 70% train / 10% validation / 20% test split for JSONL SFT datasets.

Preserves source proportions (GSM8K, code, Kiln-verified Salivo, anchors) across all three splits.

Usage:
    python scripts/split_dataset.py [--input datasets/cieri_balanced_70_30_sft.jsonl] [--seed 42]
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"


def split_dataset(input_path: Path, train_ratio=0.70, val_ratio=0.10, test_ratio=0.20, seed=42):
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Ratios must sum to 1.0"
    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = defaultdict(list)

    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            by_source[obj.get("source", "unknown")].append(obj)

    train_rows, val_rows, test_rows = [], [], []
    for src, rows in sorted(by_source.items()):
        rng.shuffle(rows)
        n = len(rows)
        n_val = max(1, round(n * val_ratio)) if n >= 10 else 0
        n_test = max(1, round(n * test_ratio)) if n >= 5 else 0
        n_train = max(0, n - n_val - n_test)
        train_rows.extend(rows[:n_train])
        val_rows.extend(rows[n_train:n_train + n_val])
        test_rows.extend(rows[n_train + n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    stem = input_path.stem.replace("_sft", "")
    out_train = input_path.parent / f"{stem}_train.jsonl"
    out_val = input_path.parent / f"{stem}_val.jsonl"
    out_test = input_path.parent / f"{stem}_test.jsonl"

    for p, rows in ((out_train, train_rows), (out_val, val_rows), (out_test, test_rows)):
        with open(p, "w", encoding="utf-8") as out:
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = len(train_rows) + len(val_rows) + len(test_rows)
    print(f"=== Stratified Split ({input_path.name}, seed={seed}) ===")
    print(f"  train: {len(train_rows):5d} ({len(train_rows) / max(1, total):.1%}) -> {out_train}")
    print(f"  val:   {len(val_rows):5d} ({len(val_rows) / max(1, total):.1%}) -> {out_val}")
    print(f"  test:  {len(test_rows):5d} ({len(test_rows) / max(1, total):.1%}) -> {out_test}")
    print(f"  total: {total:5d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DATASETS_DIR / "cieri_balanced_70_30_sft.jsonl"))
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.10)
    ap.add_argument("--test", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    split_dataset(Path(args.input), args.train, args.val, args.test, args.seed)
