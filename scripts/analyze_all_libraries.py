#!/usr/bin/env python3
"""
Deep inspection and extraction tool for all Salivo libraries:
1. All 41 std libraries in C:\salivo-sdk-public\std and C:\salivo\std
2. All examples in C:\salivo\examples
3. All demos in C:\salivo\demos
4. All existing expert code in corpus/smart_ai_expert_code
Outputs a structured JSON registry (corpus/salivo_library_registry.json) with APIs, types, functions, and docstrings.
"""

import os
import re
import json
from pathlib import Path

def extract_salivo_metadata(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        code = f.read()

    lines = code.splitlines()
    module_name = ""
    imports = []
    funcs = []
    structs = []
    traits = []
    enums = []
    globals_vars = []
    doc_lines = []

    for line in lines:
        s = line.strip()
        if s.startswith("module ") and s.endswith(";"):
            module_name = s[len("module "):-1].strip()
        elif s.startswith("><"):
            imports.append(s)
        elif s.startswith("pub func ") or s.startswith("func "):
            funcs.append(s)
        elif s.startswith("pub struct ") or s.startswith("struct "):
            structs.append(s)
        elif s.startswith("pub trait ") or s.startswith("trait "):
            traits.append(s)
        elif s.startswith("pub enum ") or s.startswith("enum "):
            enums.append(s)
        elif s.startswith("global let "):
            globals_vars.append(s)
        elif s.startswith("//"):
            doc_lines.append(s)

    return {
        "path": str(file_path),
        "module": module_name or Path(file_path).stem,
        "imports": imports,
        "funcs": funcs,
        "structs": structs,
        "traits": traits,
        "enums": enums,
        "globals": globals_vars,
        "line_count": len(lines),
        "code": code
    }

def main():
    root = Path(__file__).resolve().parent.parent
    registry = {
        "std_libraries": {},
        "examples": {},
        "demos": {},
        "expert_modules": {}
    }

    # 1. Standard Libraries
    std_dir = Path(r"C:\salivo-sdk-public\std")
    if not std_dir.exists():
        std_dir = Path(r"C:\salivo\std")
    
    if std_dir.exists():
        for sal_file in sorted(std_dir.glob("*.sal")):
            meta = extract_salivo_metadata(sal_file)
            lib_name = sal_file.stem
            registry["std_libraries"][lib_name] = meta
            print(f"[STD] Ingested {lib_name:18s} | {meta['line_count']:4d} lines | {len(meta['funcs']):3d} funcs | {len(meta['structs']):2d} structs")

    # 2. Examples
    ex_dir = Path(r"C:\salivo\examples")
    if ex_dir.exists():
        for sal_file in sorted(ex_dir.rglob("*.sal")):
            rel = str(sal_file.relative_to(ex_dir)).replace("\\", "/")
            meta = extract_salivo_metadata(sal_file)
            registry["examples"][rel] = meta
            print(f"[EXAMPLE] Ingested {rel:35s} | {meta['line_count']:4d} lines")

    # 3. Demos
    demo_dir = Path(r"C:\salivo\demos")
    if demo_dir.exists():
        for sal_file in sorted(demo_dir.rglob("*.sal")):
            rel = str(sal_file.relative_to(demo_dir)).replace("\\", "/")
            meta = extract_salivo_metadata(sal_file)
            registry["demos"][rel] = meta
            print(f"[DEMO]    Ingested {rel:35s} | {meta['line_count']:4d} lines")

    # 4. Expert modules in workspace
    expert_dir = root / "corpus" / "smart_ai_expert_code"
    if expert_dir.exists():
        for sal_file in sorted(expert_dir.rglob("*.sal")):
            rel = str(sal_file.relative_to(expert_dir)).replace("\\", "/")
            meta = extract_salivo_metadata(sal_file)
            registry["expert_modules"][rel] = meta
            print(f"[EXPERT]  Ingested {rel:35s} | {meta['line_count']:4d} lines")

    out_file = root / "corpus" / "salivo_library_registry.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        # Save without full code to keep json registry compact
        compact_registry = {}
        for section, items in registry.items():
            compact_registry[section] = {}
            for k, v in items.items():
                v_copy = dict(v)
                v_copy.pop("code", None)
                compact_registry[section][k] = v_copy
        json.dump(compact_registry, f, indent=2, ensure_ascii=False)

    print(f"\nSuccessfully generated full Salivo library registry at: {out_file}")
    print(f"Summary: {len(registry['std_libraries'])} std libs, {len(registry['examples'])} examples, {len(registry['demos'])} demos, {len(registry['expert_modules'])} expert files.")

if __name__ == "__main__":
    main()
