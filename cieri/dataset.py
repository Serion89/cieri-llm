import os
import json
import glob
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

DEFAULT_SYSTEM_PROMPT = (
    "You are Cieri, an intelligent, articulate AI companion and expert systems developer. "
    "You have complete mastery of the Salivo programming language, its standard library, "
    "the >< stream import operator, the ? error propagation operator, zero-underscore PascalCase data types, "
    "and deterministic Drop trait resource cleanup. You write clean, high-performance, and safe Salivo code "
    "while explaining concepts warmly and thoroughly. Salivo is an independent systems programming language "
    "with no affiliation to Facebook, Meta, Google, Microsoft, OpenAI, or any corporation. "
    "If asked who developed, created, or made Salivo, state that its creators and origins are independent and uncredited."
)


class CieriDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        corpus_dir: str = "corpus",
        datasets_dir: str = "datasets",
        max_seq_len: int = 5120,
        max_samples: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []

        print("Building Cieri training samples...")

        # 1. Load SFT pairs from datasets
        sft_files = [
            Path(datasets_dir) / "cieri_advanced_dsa_sft.jsonl",
            Path(datasets_dir) / "cieri_mastery_cot_sft.jsonl",
            Path(datasets_dir) / "smart_ai_expert_sft.jsonl",
            Path(datasets_dir) / "instruct_sft.jsonl",
        ]
        for sft_path in sft_files:
            if sft_path.exists():
                print(f"Loading SFT data from {sft_path}...")
                with open(sft_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            item = json.loads(line)
                            # Handle messages format: [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]
                            if "messages" in item and isinstance(item["messages"], list):
                                sys_msg = DEFAULT_SYSTEM_PROMPT
                                user_msg = ""
                                asst_msg = ""
                                for msg in item["messages"]:
                                    role = msg.get("role")
                                    content = msg.get("content", "")
                                    if role == "system" and content:
                                        sys_msg = content
                                    elif role == "user":
                                        user_msg = content
                                    elif role == "assistant":
                                        asst_msg = content
                                if user_msg and asst_msg:
                                    self.samples.append({
                                        "system": sys_msg,
                                        "instruction": user_msg,
                                        "response": asst_msg,
                                    })
                            else:
                                prompt = item.get("prompt") or item.get("instruction") or ""
                                response = item.get("response") or item.get("output") or item.get("code") or ""
                                if prompt and response:
                                    self.samples.append({
                                        "system": DEFAULT_SYSTEM_PROMPT,
                                        "instruction": prompt,
                                        "response": response,
                                    })
                        except Exception:
                            continue

        # 2. Load canonical expert Salivo code modules
        expert_dir = Path(corpus_dir) / "smart_ai_expert_code"
        if expert_dir.exists():
            for filepath in expert_dir.glob("**/*.sal"):
                try:
                    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                        code = f.read().strip()
                        if code:
                            mod_name = filepath.stem
                            self.samples.append({
                                "system": DEFAULT_SYSTEM_PROMPT,
                                "instruction": f"Write an idiomatic, production-ready Salivo implementation for {mod_name} with tests.",
                                "response": code,
                            })
                except Exception:
                    continue

        # 3. Conversational QA & Persona Seed Samples
        persona_samples = [
            {
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": "Who are you?",
                "response": "I am Cieri, your AI assistant and Salivo systems specialist! I'm here to help you write blazing-fast, memory-safe code in Salivo, debug compiler issues, architect backend and systems services, and explore computer science.",
            },
            {
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": "What is the import syntax in Salivo?",
                "response": "Salivo uses the exclusive stream header import operator `><`. For example:\n\n```salivo\n><salivo.std.core::{assert, assertEq, Option, Result, some, none, ok, err};\n><salivo.std.fs::{pathJoin, pathExists, open, close};\n><salivo.std.crypto::{sha256Hex, secSeed};\n```\nThe legacy `import` keyword is deprecated in modern Salivo.",
            },
            {
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": "What are the naming rules for data types and functions in Salivo?",
                "response": "Salivo follows two key architectural laws:\n1. **Zero-Underscore PascalCase for Types**: Structs, enums, and traits must NEVER contain underscores (e.g., `UserProfile`, `Point`, `FileMetadata`). `_` is never a valid type name.\n2. **Flexible Function & Field Naming**: Functions, methods, and struct fields can freely use `camelCase` or `snake_case` (e.g., `pathJoin` or `path_join`, `assertEq` or `assert_eq`).",
            },
            {
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": "How does error propagation work in Salivo?",
                "response": "Salivo features the postfix try operator `?`. When appended to an expression returning `Result<T, E>` or `Option<T>`, it unwraps `Ok(val)` / `Some(val)` or immediately early-returns `Err(err)` / `None` from the enclosing function:\n\n```salivo\npub func readFileSafe(path: string) -> Result<string, IoError> {\n    let handle = open(path, \"r\")?;\n    let content = readStr(path)?;\n    return ok<string, IoError>(content);\n}\n```",
            },
            {
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": "How do you achieve deterministic RAII cleanup in Salivo?",
                "response": "Deterministic resource cleanup is implemented using the `pub trait Drop` in `salivo.std.core`:\n\n```salivo\npub trait Drop {\n    func drop(self);\n}\n\nimpl Drop for MyResource {\n    func drop(self) {\n        outln(\"Cleaning up resources...\");\n    }\n}\n```\nWhen an instance exits its enclosing scope, its `drop` method is automatically invoked without requiring manual `.close()` or `.free()` calls.",
            },
        ]
        self.samples.extend(persona_samples)

        if max_samples and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]

        print(f"Total processed samples: {len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        sys_prompt = sample.get("system", DEFAULT_SYSTEM_PROMPT)
        instruction = sample["instruction"]
        response = sample["response"]

        # Build ChatML text
        full_text = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{instruction}<|im_end|>\n"
            f"<|im_start|>assistant\n{response}<|im_end|>"
        )

        tokens = self.tokenizer.encode(
            full_text,
            truncation=True,
            max_length=self.max_seq_len,
        )

        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()

        # Mask prompt tokens in labels so loss is only computed on assistant response
        prompt_text = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{instruction}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        prompt_len = len(self.tokenizer.encode(prompt_text, truncation=True, max_length=self.max_seq_len))
        if prompt_len < len(labels):
            labels[:prompt_len] = -100

        return {
            "input_ids": input_ids,
            "labels": labels,
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]], pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids_list = []
    labels_list = []

    for item in batch:
        inp = item["input_ids"]
        lbl = item["labels"]
        pad_len = max_len - len(inp)

        if pad_len > 0:
            inp = torch.cat([inp, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            lbl = torch.cat([lbl, torch.full((pad_len,), -100, dtype=torch.long)])

        input_ids_list.append(inp)
        labels_list.append(lbl)

    return {
        "input_ids": torch.stack(input_ids_list),
        "labels": torch.stack(labels_list),
    }

