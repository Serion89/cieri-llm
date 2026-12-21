#!/usr/bin/env python3
"""Memory-efficient QLoRA / LoRA trainer for Cieri (1.5B, 7B, or 8B) on RTX 4060 8GB VRAM.

Features:
  - Uses clean, deduplicated datasets/cieri_clean_cot_sft.jsonl by default.
  - Supports 4-bit NF4 QLoRA (when `bitsandbytes` is installed) for 7B/8B models on 8GB VRAM,
    with automatic fp16 LoRA fallback for 1.5B or non-bitsandbytes environments.
  - Optional `--kiln-verify` filters Salivo code examples through `SALIVO_BACKEND=kiln sf check`
    before training so the model only learns from compiler-verified code.
  - Reads CIERI_SYSTEM_PROMPT directly from engine_server.py to prevent train/serve drift.
  - Gradient checkpointing + response-only loss masking + max_seq_len=2048 default.
  - Optional `--export-quant` (e.g. iq4_xs, q4_k_m, q3_k_m, q6_k) runs GGUF export after merge.

Usage examples:
    # 1.5B clean retrain (works right now without bitsandbytes):
    python cieri/train_qlora.py --model cieri_salivo_model --epochs 2 --export-quant q6_k

    # 7B/8B ultra-efficient QLoRA (install bitsandbytes first: `pip install bitsandbytes`):
    python cieri/train_qlora.py --model Qwen/Qwen2.5-Coder-7B-Instruct --qlora --max-seq-len 2048 --export-quant iq4_xs

    # Filter training examples through Kiln compiler backend first:
    python cieri/train_qlora.py --model cieri_salivo_model --kiln-verify --epochs 2
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "cieri"))
sys.path.insert(0, str(BASE_DIR / "scripts"))

DEFAULT_DATASET = BASE_DIR / "datasets" / "cieri_clean_cot_sft.jsonl"
DEFAULT_OUTPUT = BASE_DIR / "cieri_salivo_model"
SALIVO_BLOCK_RE = re.compile(r"```(?:salivo|sal)?\s*\n(.*?)```", re.S)


COMPACT_SYSTEM_PROMPT = (
    "You are Cieri, an expert systems engineer and Salivo developer. "
    "Reason clearly inside <think>...</think> before answering hard questions, then give the clean final answer. "
    "For Salivo: use one stream import per module (><salivo.std.mod::{...};), PascalCase zero-underscore types, "
    "pub func main() -> int, impl Drop for cleanup, and postfix ?. "
    "Follow the user's format instructions exactly and never invent facts."
)


def load_system_prompt(compact: bool = False, serve_prompt: bool = False) -> str:
    if serve_prompt:
        src = (BASE_DIR / "cieri" / "engine_server.py").read_text(encoding="utf-8")
        import ast
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "COMPACT_CHAT_PROMPT":
                        val = ast.literal_eval(node.value)
                        if isinstance(val, str) and val.strip():
                            return val
        raise RuntimeError("Could not locate COMPACT_CHAT_PROMPT in cieri/engine_server.py")
    if compact:
        return COMPACT_SYSTEM_PROMPT
    src = (BASE_DIR / "cieri" / "engine_server.py").read_text(encoding="utf-8")
    m = re.search(r'CIERI_SYSTEM_PROMPT\s*=\s*"""(.*?)"""', src, re.S)
    if not m:
        raise RuntimeError("Could not locate CIERI_SYSTEM_PROMPT in cieri/engine_server.py")
    return m.group(1)


def has_bitsandbytes() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except ImportError:
        return False


def kiln_filter_samples(samples: list[list[dict]], timeout: int = 10) -> list[list[dict]]:
    """Keep samples whose Salivo code passes `SALIVO_BACKEND=kiln sf check` (or non-code samples)."""
    from sandbox import sandboxed_check_salivo

    prev = os.environ.get("SALIVO_BACKEND")
    os.environ["SALIVO_BACKEND"] = "kiln"
    kept, checked, dropped = [], 0, 0
    try:
        for msgs in samples:
            asst = msgs[-1].get("content", "")
            blocks = [b.strip() for b in SALIVO_BLOCK_RE.findall(asst) if "func " in b and ("><" in b or "module " in b)]
            if not blocks:
                kept.append(msgs)
                continue
            checked += 1
            ok = True
            for code in blocks[:1]:
                res = sandboxed_check_salivo(code, timeout=timeout)
                if res["status"] != "OK":
                    ok = False
                    break
            if ok:
                kept.append(msgs)
            else:
                dropped += 1
    finally:
        if prev is None:
            os.environ.pop("SALIVO_BACKEND", None)
        else:
            os.environ["SALIVO_BACKEND"] = prev
    print(f"[kiln-verify] checked={checked}, kept={len(kept)}, dropped_compile_fail={dropped}")
    return kept


def load_messages(dataset_path: Path, system_prompt: str, limit: int | None = None, kiln_verify: bool = False):
    samples = []
    with open(dataset_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                msgs = obj.get("messages", [])
            except Exception:
                continue
            if len(msgs) < 2:
                continue
            cleaned = [dict(m) for m in msgs]
            if cleaned[0].get("role") == "system":
                cleaned[0]["content"] = system_prompt
            else:
                cleaned.insert(0, {"role": "system", "content": system_prompt})
            samples.append(cleaned)
            if limit and len(samples) >= limit:
                break
    print(f"[data] Loaded {len(samples)} samples from {dataset_path}")
    if kiln_verify:
        samples = kiln_filter_samples(samples)
    return samples


def train(args):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    system_prompt = load_system_prompt(compact=args.compact_system, serve_prompt=args.serve_prompt)
    raw_samples = load_messages(Path(args.dataset), system_prompt, limit=args.limit, kiln_verify=args.kiln_verify)
    if not raw_samples:
        raise RuntimeError("No training samples available after filtering.")
    val_samples = load_messages(Path(args.val_dataset), system_prompt, kiln_verify=False) if args.val_dataset else []

    use_qlora = args.qlora
    if use_qlora and not has_bitsandbytes():
        print("[warn] --qlora requested but `bitsandbytes` is not installed.")
        print("       Install with: pip install bitsandbytes")
        print("       Falling back to fp16 LoRA (use 1.5B-3B models unless bitsandbytes is installed).")
        use_qlora = False

    if args.dry_run:
        print(f"[dry-run] model={args.model} qlora={use_qlora} seq_len={args.max_seq_len} samples={len(raw_samples)} export={args.export_quant}")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    class MaskedChatDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            msgs = self.items[idx]
            full_text = tokenizer.apply_chat_template(msgs, tokenize=False)
            prompt_text = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full_ids = tokenizer.encode(full_text, truncation=True, max_length=args.max_seq_len)
            prompt_ids = tokenizer.encode(prompt_text, truncation=True, max_length=args.max_seq_len)
            input_ids = torch.tensor(full_ids, dtype=torch.long)
            labels = input_ids.clone()
            prompt_len = min(len(prompt_ids), len(labels) - 1)
            labels[:prompt_len] = -100
            if (labels != -100).sum().item() == 0:
                raise RuntimeError(f"Sample {idx} has 0 unmasked target tokens (prompt_len={len(prompt_ids)}, max_seq_len={args.max_seq_len}). Use --compact-system or increase --max-seq-len.")
            return {"input_ids": input_ids, "labels": labels}

    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, labels, attn = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad_n = max_len - n
            input_ids.append(torch.cat([x["input_ids"], torch.full((pad_n,), pad_id, dtype=torch.long)]))
            labels.append(torch.cat([x["labels"], torch.full((pad_n,), -100, dtype=torch.long)]))
            attn.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad_n, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(attn),
        }

    load_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if use_qlora:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        print(f"[model] Loading {args.model} in 4-bit NF4 QLoRA...")
    else:
        load_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        print(f"[model] Loading {args.model} in fp16/bf16 LoRA...")

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    if use_qlora:
        # Keep norms and Qwen2's 152k-vocab lm_head in bf16/fp16 (saves ~1.5 GB VRAM vs prepare_model_for_kbit_training)
        for p in model.parameters():
            p.requires_grad = False
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.resume_adapter:
        print(f"[model] Resuming LoRA adapter from {args.resume_adapter} (start_step={args.start_step})...", flush=True)
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    loader = DataLoader(MaskedChatDataset(raw_samples), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(MaskedChatDataset(val_samples), batch_size=1, shuffle=False, collate_fn=collate) if val_samples else None
    if use_qlora:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_steps = max(1, (len(loader) * args.epochs) // args.grad_accum)
    warmup_steps = max(1, int(total_steps * 0.05))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: min(1.0, (s + 1) / warmup_steps)
        if s < warmup_steps
        else max(0.1, 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    print(f"[train] epochs={args.epochs} bs={args.batch_size} accum={args.grad_accum} est_opt_steps={total_steps} warmup={warmup_steps}", flush=True)
    model.train()
    t0 = time.time()
    step = max(0, int(args.start_step))
    if step > 0:
        scheduler.last_epoch = step
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    def eval_val_loss():
        if not val_loader:
            return None
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for vb in val_loader:
                vb = {k: v.to(model.device) for k, v in vb.items()}
                total += model(**vb).loss.item()
                n += 1
        model.train()
        return total / max(1, n)

    skip_batches = step * args.grad_accum
    stop_triggered = False
    for epoch in range(args.epochs):
        if stop_triggered:
            break
        running_loss = 0.0
        running_count = 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            if epoch == 0 and i < skip_batches:
                continue
            batch = {k: v.to(model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += out.loss.item()
            running_count += 1
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    avg = running_loss / max(1, running_count)
                    cur_lr = scheduler.get_last_lr()[0]
                    print(f"  epoch {epoch + 1}/{args.epochs} step {step}/{total_steps} loss={avg:.4f} lr={cur_lr:.2e} elapsed={time.time() - t0:.1f}s", flush=True)
                    running_loss = 0.0
                    running_count = 0
                    if args.stop_loss > 0 and step >= args.min_steps and avg <= args.stop_loss:
                        print(f"  [early-stop] avg loss {avg:.4f} <= {args.stop_loss:.4f} at step {step}; stopping before overfitting.", flush=True)
                        stop_triggered = True
                        break
                if args.save_every > 0 and step % args.save_every == 0:
                    snap = ckpt_dir / f"lora_step_{step}"
                    model.save_pretrained(snap)
                    vl = eval_val_loss()
                    vl_msg = f" val_loss={vl:.4f}" if vl is not None else ""
                    print(f"  [ckpt] saved adapter snapshot to {snap}{vl_msg}", flush=True)

    if args.save_adapter_only:
        adapter_dir = out_dir / "lora_adapter"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        print(f"[save] Saved LoRA adapter to {adapter_dir}")
    elif use_qlora:
        adapter_dir = out_dir / "lora_adapter"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        print(f"[save] Saved 4-bit QLoRA adapter to {adapter_dir}.")
        print("[save] Note: merging a 4-bit base directly degrades precision; merge adapter on fp16 base when RAM allows.")
    else:
        print(f"[save] Merging LoRA weights and saving standalone model to {out_dir}...")
        merged = model.merge_and_unload()
        merged.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)

    if args.export_quant and not args.save_adapter_only and not use_qlora:
        from export_gguf import export
        print(f"[export] Exporting quantized GGUF ({args.export_quant})...")
        export(args.export_quant, model_dir=out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_OUTPUT), help="Base HF model ID or local path")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--val-dataset", default="", help="Optional held-out validation JSONL evaluated at checkpoints")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--qlora", action="store_true", help="Use 4-bit NF4 QLoRA (requires bitsandbytes)")
    ap.add_argument("--kiln-verify", action="store_true", help="Filter Salivo code via SALIVO_BACKEND=kiln sf check")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=50, help="Save LoRA adapter snapshot every N optimizer steps (0 disables)")
    ap.add_argument("--resume-adapter", default="", help="Path to saved LoRA adapter checkpoint to resume from")
    ap.add_argument("--start-step", type=int, default=0, help="Optimizer step to resume from (paired with --resume-adapter)")
    ap.add_argument("--stop-loss", type=float, default=0.0, help="Early-stop when rolling avg loss <= target (prevents overfitting)")
    ap.add_argument("--min-steps", type=int, default=30, help="Minimum steps before --stop-loss can trigger")
    ap.add_argument("--save-adapter-only", action="store_true")
    ap.add_argument("--compact-system", action="store_true", help="Use compact ~75-token system prompt so full <think>+code fits in max_seq_len=768")
    ap.add_argument("--serve-prompt", action="store_true", help="Use exact COMPACT_CHAT_PROMPT from cieri/engine_server.py (zero train/serve drift)")
    ap.add_argument("--export-quant", default="", choices=["", "q8_0", "q6_k", "q4_k_m", "q4_k_s", "iq4_xs", "q3_k_m", "q3_k_s", "q2_k"])
    ap.add_argument("--dry-run", action="store_true")
    train(ap.parse_args())
