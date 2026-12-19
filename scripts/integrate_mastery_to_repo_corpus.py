#!/usr/bin/env python3
"""
Integrates the 36 verified Advanced Mastery Salivo files into:
1. corpus/to_train_llm_from_scratch/ (gen_dsa_trees_heaps, gen_dsa_graphs_networks, etc.)
2. corpus/smart_ai_expert_code/ (16_advanced_trees_and_heaps, etc.)
3. datasets/pretrain_corpus.jsonl (for immediate pretraining ingestion)
"""

import json
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MASTERY_DIR = BASE_DIR / "corpus" / "advanced_mastery_corpus"
TRAIN_DIR = BASE_DIR / "corpus" / "to_train_llm_from_scratch"
EXPERT_DIR = BASE_DIR / "corpus" / "smart_ai_expert_code"
PRETRAIN_FILE = BASE_DIR / "datasets" / "pretrain_corpus.jsonl"

FOLDER_MAPPING = {
    "01_trees_and_heaps": {
        "train": "gen_dsa_trees_heaps",
        "expert": "16_advanced_trees_and_heaps",
    },
    "02_graphs_and_networks": {
        "train": "gen_dsa_graphs_networks",
        "expert": "17_graph_algorithms",
    },
    "03_advanced_dp": {
        "train": "gen_dsa_advanced_dp",
        "expert": "18_dynamic_programming",
    },
    "04_systems_and_allocators": {
        "train": "gen_systems_allocators",
        "expert": "19_systems_allocators",
    },
    "05_strings_and_parsers": {
        "train": "gen_strings_parsers",
        "expert": "20_parsers_and_strings",
    },
    "06_crypto_and_protocols": {
        "train": "gen_crypto_wire",
        "expert": "21_wire_protocols_and_crypto",
    },
}

def main():
    print(">> Integrating Advanced Mastery files into repo corpus...")
    
    total_integrated = 0
    new_pretrain_entries = []

    for category, mapping in FOLDER_MAPPING.items():
        src_cat_dir = MASTERY_DIR / category
        if not src_cat_dir.exists():
            continue

        train_dest = TRAIN_DIR / mapping["train"]
        expert_dest = EXPERT_DIR / mapping["expert"]

        train_dest.mkdir(parents=True, exist_ok=True)
        expert_dest.mkdir(parents=True, exist_ok=True)

        for sal_file in sorted(src_cat_dir.glob("*.sal")):
            # 1. Copy to to_train_llm_from_scratch
            dest1 = train_dest / sal_file.name
            shutil.copy2(sal_file, dest1)

            # 2. Copy to smart_ai_expert_code
            dest2 = expert_dest / sal_file.name
            shutil.copy2(sal_file, dest2)

            # 3. Prepare for pretrain corpus
            rel1 = str(dest1.relative_to(BASE_DIR)).replace("\\", "/")
            code_text = sal_file.read_text(encoding="utf-8")
            new_pretrain_entries.append({"id": rel1, "text": code_text})

            total_integrated += 1
            print(f"Integrated: {sal_file.name} -> {mapping['train']} & {mapping['expert']}")

    # Append to pretrain_corpus.jsonl if exists
    if PRETRAIN_FILE.exists():
        with open(PRETRAIN_FILE, "a", encoding="utf-8") as f:
            for entry in new_pretrain_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"Appended {len(new_pretrain_entries)} entries to {PRETRAIN_FILE}")

    print(f"\n[Success] Integrated all {total_integrated} verified Salivo modules into the repo corpus!")

if __name__ == "__main__":
    main()
