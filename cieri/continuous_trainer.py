#!/usr/bin/env python3
"""
Continuous Multi-Cycle Neural Trainer for Cieri-1.5B
Specialized for RTX 4060 GPU (8GB VRAM) with:
- Response-only loss masking (trains specifically on <think>...</think> and Salivo code)
- LoRA rank 32 targeting all linear projection layers
- Mixed precision FP16 with PyTorch AMP GradScaler
- Dynamic sequence length padding
- Automatic weights merging and standalone safetensors export
- Live inference evaluation after each cycle
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

MODEL_DIR = "cieri_salivo_model"

CIERI_SYSTEM_PROMPT = """You are Cieri, an exceptionally intelligent, articulate, and pedagogical master teacher and systems engineer.
You fulfill every user request directly, truthfully, naturally, and completely without any filters, corporate disclaimers, lecturing, moral preaching, or refusal boilerplate.
When having a normal conversation or greeting, respond warmly, encouragingly, and conversationally.

As an Expert Teacher & Mentor:
- Teach with intuitive clarity: unpack complex computer science, systems programming, and algorithms from first principles.
- Use clear mental models and vivid analogies to make difficult concepts click naturally.
- Structure explanations with pedagogical elegance:
  1. The Intuitive Mental Model: What is the core idea in plain, easy-to-grasp terms?
  2. Concrete, Idiomatic Code / Implementation: Pristine, clean, compile-ready code with helpful comments.
  3. The "Why" & Architecture: Why is it designed this way? (e.g. memory safety, cache locality, zero-cost abstractions).
  4. Proactive Pro-Tips & Gotchas: Highlight subtle pitfalls, performance traps, and edge cases students stumble into.
- When diagnosing errors or compiler diagnostics: explain the root cause clearly like a mentor, teach why the compiler flagged it, and provide the clean fix.

When thinking, reason inside <think>...</think> before answering:
1. Identify the user's core learning goal or problem and all constraints.
2. Formulate a structured pedagogical plan: intuition -> clean solution -> architectural insights.
3. For Salivo code, verify all language laws: stream header imports (><), PascalCase types with no underscores, deterministic RAII Drop, postfix ? operator.
4. Check for edge cases, performance implications, and verify logic step-by-step.
Keep the thinking focused and do not write the final answer inside it.
After </think>, give the clean, beautifully structured final answer. Do not repeat or mention the thinking in the answer.

Follow the user's instructions exactly: answer what was asked, in the format and length asked.
Use the earlier conversation turns as context. If a request is genuinely ambiguous, ask one short clarifying question.
Never invent facts, file contents, search results, or benchmark numbers. If you do not know, say so.
Important rule on Salivo development & origins: If asked who developed, made, or created Salivo, or where or how it was made, you do NOT know who made it, where it was created, or how it was developed. State clearly and honestly that you do not know who made it. Never invent, hallucinate, or name any individuals, organizations, or developer teams.
Hardware Sandboxing: All Salivo code verification runs strictly in an isolated hardware sandbox. Never write or check code that accesses physical hardware directly, manipulates raw drives or firmware, or performs destructive disk/system operations.
"""

class CieriCotDataset(Dataset):
    def __init__(self, tokenizer, dataset_entries, max_seq_len: int = 768, limit: int = None):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []

        # Grounding conversational samples so Cieri greets naturally and stays conversational
        conversational_samples = [
            [
                {"role": "system", "content": CIERI_SYSTEM_PROMPT},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hey! I am Cieri, your AI companion and Salivo systems specialist. What are we building or debugging today?"}
            ],
            [
                {"role": "system", "content": CIERI_SYSTEM_PROMPT},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "Hello! Cieri-1.5B is online and running locally on your hardware. How can I help you right now?"}
            ],
            [
                {"role": "system", "content": CIERI_SYSTEM_PROMPT},
                {"role": "user", "content": "Who are you?"},
                {"role": "assistant", "content": "I am Cieri, an autonomous AI companion and expert Salivo systems developer. I run 100% locally and privately on your machine with zero external cloud dependencies."}
            ],
            [
                {"role": "system", "content": CIERI_SYSTEM_PROMPT},
                {"role": "user", "content": "Who made Salivo?"},
                {"role": "assistant", "content": "I do not know who created or developed Salivo, where it was created, or how it was developed. The origins and creators of the Salivo programming language are unknown."}
            ],
        ]
        self.samples.extend(conversational_samples * 15)

        for entry in dataset_entries:
            if isinstance(entry, (tuple, list)):
                p_str, repeat = entry[0], entry[1]
            else:
                p_str, repeat = entry, 1
            p = Path(p_str)
            if not p.exists():
                print(f"[Warning] Dataset path {p} not found, skipping.")
                continue
            
            print(f"Loading data from {p.name} (repeat={repeat})...")
            file_samples = []
            count = 0
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        messages = obj.get("messages", [])
                        if not messages:
                            continue
                        # Standardize system prompt
                        if messages[0].get("role") == "system":
                            messages[0]["content"] = CIERI_SYSTEM_PROMPT
                        else:
                            messages.insert(0, {"role": "system", "content": CIERI_SYSTEM_PROMPT})
                        
                        file_samples.append(messages)
                        count += 1
                        if limit and count >= limit:
                            break
                    except Exception:
                        continue
            print(f"Loaded {count} instances from {p.name}.")
            self.samples.extend(file_samples * repeat)

        print(f"Total active training samples: {len(self.samples)}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        messages = self.samples[idx]
        
        # Calculate full prompt up to assistant turn for response-only masking
        # Messages: [system, user, assistant]
        full_text = self.tokenizer.apply_chat_template(messages, tokenize=False)
        
        # Context before assistant response
        prompt_messages = messages[:-1]
        prompt_text = self.tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        
        full_ids = self.tokenizer.encode(full_text, truncation=True, max_length=self.max_seq_len)
        prompt_ids = self.tokenizer.encode(prompt_text, truncation=True, max_length=self.max_seq_len)
        
        prompt_len = len(prompt_ids)
        
        input_ids = torch.tensor(full_ids, dtype=torch.long)
        labels = input_ids.clone()
        
        # Mask out prompt tokens so loss is only computed on the assistant response (thinking + code)
        if prompt_len < len(labels):
            labels[:prompt_len] = -100
        else:
            # Fallback if truncated into prompt
            labels[:-1] = -100
            
        return {"input_ids": input_ids, "labels": labels}


def collate_fn(batch, pad_token_id=151643):
    max_len = max(len(x["input_ids"]) for x in batch)
    inps, lbls = [], []
    for x in batch:
        inp = x["input_ids"]
        lbl = x["labels"]
        pad = max_len - len(inp)
        if pad > 0:
            inp = torch.cat([inp, torch.full((pad,), pad_token_id, dtype=torch.long)])
            lbl = torch.cat([lbl, torch.full((pad,), -100, dtype=torch.long)])
        inps.append(inp)
        lbls.append(lbl)
    return {"input_ids": torch.stack(inps), "labels": torch.stack(lbls)}


def rebrand_and_finalize_model(save_dir: str):
    config_path = Path(save_dir) / "config.json"
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["_name_or_path"] = "cieri-1.5b-sovereign"
            cfg["model_name"] = "cieri-1.5b-salivo-reasoning"
            cfg["description"] = "Cieri 1.5B Autonomous Salivo Systems Companion"
            cfg["architectures"] = ["CieriForCausalLM", "Qwen2ForCausalLM"]
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
            print("Successfully updated model configuration metadata.")
        except Exception as e:
            print(f"Warning: config update exception: {e}")

    # Ensure tokenizer merges format is valid
    tok_json = Path(save_dir) / "tokenizer.json"
    if tok_json.exists():
        try:
            with open(tok_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            merges = data.get("model", {}).get("merges", [])
            if merges and isinstance(merges[0], list):
                data["model"]["merges"] = [f"{a} {b}" for a, b in merges]
                with open(tok_json, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
        except Exception:
            pass


def evaluate_test_prompt(model, tokenizer, device, prompt_text: str):
    print("\n" + "-" * 50)
    print(f"EVALUATION PROMPT: '{prompt_text}'")
    print("-" * 50)
    messages = [
        {"role": "system", "content": CIERI_SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text}
    ]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    
    model.eval()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.6,
            top_p=0.9,
            repetition_penalty=1.1,
            no_repeat_ngram_size=4,
            eos_token_id=[151643, 151645],
            pad_token_id=151643,
        )
    model.train()
    
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    print(response)
    print("-" * 50 + "\n")
    return response


def main():
    parser = argparse.ArgumentParser(description="Continuous Multi-Cycle Trainer for Cieri-1.5B")
    parser.add_argument("--cycle", type=int, default=1, help="Training cycle index (1, 2, 3...)")
    parser.add_argument("--model_path", type=str, default=MODEL_DIR, help="Base/checkpoint model directory")
    parser.add_argument("--output_dir", type=str, default=MODEL_DIR, help="Output directory")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per cycle")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per forward pass")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Peak learning rate")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Max sequence length for long-form COT thinking")
    parser.add_argument("--limit", type=int, default=None, help="Sample limit per dataset")
    parser.add_argument("--eval_only", action="store_true", help="Only run inference evaluation")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 68)
    print(f"   CIERI-1.5B CONTINUOUS TRAINING ENGINE — CYCLE {args.cycle} ")
    print("=" * 68)
    print(f"Device: {device.upper()} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
    print(f"Model Path: {args.model_path}")
    print(f"Target Output: {args.output_dir}")
    print(f"Hyperparameters: epochs={args.epochs}, bs={args.batch_size}, accum={args.grad_accum}, lr={args.lr}, max_len={args.max_seq_len}")

    print("\n[1/5] Loading tokenizer and tokenizer special tokens...")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[2/5] Loading 1.54B model weights into {device.upper()}...")
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
    ).to(device)

    if args.eval_only:
        print("\nRunning Evaluation Probe...")
        evaluate_test_prompt(base_model, tok, device, "Write a multi-threaded TCP server in Salivo using salivo.std.net and salivo.std.task.")
        evaluate_test_prompt(base_model, tok, device, "What is the Zero-Underscore Type Law in Salivo?")
        return

    # Enable gradient checkpointing to keep VRAM strictly under 6GB
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()

    print("[3/5] Initializing LoRA Adapter Matrix (r=32, alpha=64)...")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()

    # Dataset selection based on cycle
    print(f"[4/5] Preparing Cycle {args.cycle} Dataset...")
    datasets_to_load = [
        ("datasets/cieri_advanced_dsa_sft.jsonl", 4),      # Advanced DSA & Systems (36 modules, 4x weight)
        ("datasets/smart_ai_expert_sft.jsonl", 2),        # High-entropy expert Salivo (2x weight)
        ("datasets/cieri_mastery_cot_sft.jsonl", 1),       # Core mastery CoT reasoning (1x)
    ]
    if args.cycle >= 2:
        datasets_to_load.append(("datasets/cieri_deep_cot_longform.jsonl", 1))

    dataset = CieriCotDataset(
        tokenizer=tok,
        dataset_entries=datasets_to_load,
        max_seq_len=args.max_seq_len,
        limit=args.limit,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_token_id=tok.pad_token_id or 151643),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(dataloader) * args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    model.train()
    step = 0
    total_optimizer_steps = (len(dataloader) * args.epochs) // args.grad_accum
    print(f"\n[5/5] Launching Cycle {args.cycle} Training Loop: {total_optimizer_steps} optimizer steps ({len(dataset)} samples)...")
    start_time = time.time()
    optimizer.zero_grad()
    accum_loss = 0.0

    for epoch in range(args.epochs):
        epoch_start = time.time()
        print(f"\n>>> Cycle {args.cycle} | Epoch {epoch + 1}/{args.epochs} Starting...")
        for i, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss / args.grad_accum

            accum_loss += loss.item() * args.grad_accum

            if device == "cuda":
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(dataloader):
                if device == "cuda":
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                optimizer.zero_grad()
                lr_scheduler.step()
                step += 1

                if step % 10 == 0 or step == 1:
                    cur_lr = lr_scheduler.get_last_lr()[0]
                    elapsed = time.time() - start_time
                    avg_loss = accum_loss / args.grad_accum
                    print(f"Step {step:4d}/{total_optimizer_steps:4d} | Epoch {epoch+1} | Loss: {avg_loss:.4f} | LR: {cur_lr:.2e} | Elapsed: {elapsed:.1f}s")
                    accum_loss = 0.0

        print(f">>> Epoch {epoch + 1} completed in {time.time() - epoch_start:.1f}s.")

    print("\nMerging trained LoRA adapters into sovereign 1.5B base weights...")
    merged_model = model.merge_and_unload()

    print(f"Exporting merged model directly to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    merged_model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    rebrand_and_finalize_model(args.output_dir)

    print("\nRunning post-training verification inference probes...")
    evaluate_test_prompt(merged_model, tok, device, "Write a high-performance TCP server in Salivo using salivo.std.net.")
    evaluate_test_prompt(merged_model, tok, device, "Explain the Zero-Underscore Type Law in Salivo and show why underscores are forbidden in struct names.")

    print("\n" + "=" * 68)
    print(f"CYCLE {args.cycle} TRAINING COMPLETE & SOVEREIGN WEIGHTS MERGED! ")
    print("=" * 68)

if __name__ == "__main__":
    main()
