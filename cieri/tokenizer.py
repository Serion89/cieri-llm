import os
import glob
from pathlib import Path
from typing import List, Generator

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers, processors
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "<|pad|>",         # 0
    "<|bos|>",         # 1
    "<|eos|>",         # 2
    "<|unk|>",         # 3
    "<|im_start|>",     # 4
    "<|im_end|>",       # 5
    "<|fim_prefix|>",   # 6
    "<|fim_middle|>",   # 7
    "<|fim_suffix|>",   # 8
    "<|system|>",       # 9
    "<|user|>",         # 10
    "<|assistant|>",    # 11
]

SALIVO_KEYWORDS = [
    "><", "->", "=>", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=",
    "func", "pubfunc", "pub", "mut", "let", "global", "const",
    "struct", "enum", "trait", "impl", "Drop", "drop", "self",
    "match", "while", "for", "if", "else", "return", "continue", "break",
    "outln", "out", "panic", "assert", "assertEq", "assertStrEq",
    "$\"", ":trim", ":upper", ":lower", ":int", ":str", ":float", ":len",
    "Option", "Result", "some", "none", "ok", "err",
    "salivo.std.core", "salivo.std.fs", "salivo.std.crypto", "salivo.std.strings",
    "salivo.std.collections", "salivo.std.sync", "salivo.std.time", "salivo.std.math",
    "salivo.std.mem", "salivo.std.net", "salivoweb", "salivosqlite"
]

CONVERSATIONAL_SEED_TEXTS = [
    "Hello! I am Cieri, your AI coding assistant and Salivo systems specialist. How can I help you build today?",
    "Salivo uses stream imports with the >< operator, such as: ><salivo.std.core::{assert, assertEq};",
    "In Salivo, all data types strictly use clean PascalCase with zero underscores, while functions and fields support camelCase or snake_case.",
    "The postfix try operator '?' unwraps Result::Ok or early-returns Result::Err from the enclosing function.",
    "Deterministic resource cleanup in Salivo is implemented via the pub trait Drop { func drop(self); } interface.",
    "Let me review your code. Here is the optimized Salivo implementation with proper memory safety and zero leaks:",
    "Can you explain how memory allocation works in salivo.std.mem?",
    "Here is an in-memory SQL database query engine written in idiomatic Salivo:",
    "I'm happy to help! Let's write a high-throughput HTTP REST server using salivoweb.",
    "Here is a fast sorting algorithm with benchmark tests in Salivo.",
]


def batch_iterator(corpus_dir: str, batch_size: int = 1000) -> Generator[List[str], None, None]:
    batch = []
    # 1. Add conversational seed texts
    batch.extend(CONVERSATIONAL_SEED_TEXTS)

    # 2. Iterate through all Salivo corpus files
    corpus_path = Path(corpus_dir)
    pattern = str(corpus_path / "**" / "*.sal")
    
    # Prioritize expert code first, then sampled generated modules
    files = glob.glob(pattern, recursive=True)
    print(f"Found {len(files)} Salivo code files for tokenizer training...")

    # Limit to first 6,000 files for fast, highly representative BPE training
    for filepath in files[:6000]:
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().strip()
                if content:
                    batch.append(content)
                    if len(batch) >= batch_size:
                        yield batch
                        batch = []
        except Exception:
            continue

    # Also include datasets if present
    datasets_dir = Path("datasets")
    if datasets_dir.exists():
        for jsonl_file in datasets_dir.glob("*.jsonl"):
            try:
                with open(jsonl_file, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.strip():
                            batch.append(line.strip())
                            if len(batch) >= batch_size:
                                yield batch
                                batch = []
            except Exception:
                continue

    if batch:
        yield batch


def train_cieri_tokenizer(
    corpus_dir: str = "corpus",
    save_dir: str = "cieri_tokenizer",
    vocab_size: int = 32768,
):
    print("Training Cieri BPE Tokenizer with ByteFallback...")
    os.makedirs(save_dir, exist_ok=True)

    # BPE Model with ByteFallback (no <unk> token on unknown bytes)
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>", byte_fallback=True))

    # Pre-tokenizer: ByteLevel with regex splitting (GPT-4 / Llama style)
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=True)
    ])

    # Decoder: ByteLevel
    tokenizer.decoder = decoders.ByteLevel()

    # Trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS + SALIVO_KEYWORDS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # Train
    tokenizer.train_from_iterator(batch_iterator(corpus_dir), trainer=trainer)

    # Post-processor for ByteLevel
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    # Save native tokenizer.json
    raw_path = os.path.join(save_dir, "tokenizer.json")
    tokenizer.save(raw_path)
    print(f"Native tokenizer saved to: {raw_path}")

    # Wrap in HuggingFace PreTrainedTokenizerFast
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
    )
    fast_tokenizer.save_pretrained(save_dir)
    print(f"Cieri HuggingFace tokenizer saved to: {save_dir}")
    print(f"Vocabulary Size: {fast_tokenizer.vocab_size}")
    return fast_tokenizer


if __name__ == "__main__":
    train_cieri_tokenizer()
