import os
import sys
import time
import math
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

from cieri.config import CieriConfig
from cieri.model import CieriForCausalLM
from cieri.dataset import CieriDataset, collate_fn


def get_lr_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr: float, max_lr: float):
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        decayed = (1.0 - min_lr / max_lr) * cosine_decay + min_lr / max_lr
        return decayed
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_cieri(
    tokenizer_dir: str = "cieri_tokenizer",
    checkpoint_dir: str = "checkpoints",
    epochs: int = 3,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 5e-4,
    min_learning_rate: float = 5e-5,
    warmup_steps: int = 50,
    max_seq_len: int = 5120,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_steps: int = 500,
):
    print("=" * 60)
    print("      Starting Training Pipeline for Cieri-200M")
    print("=" * 60)

    os.makedirs(checkpoint_dir, exist_ok=True)

    # 1. Load Tokenizer
    print(f"Loading tokenizer from {tokenizer_dir}...")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    print(f"Vocab size: {tokenizer.vocab_size}")

    # 2. Initialize Model
    config = CieriConfig(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=max_seq_len,
    )
    print("Initializing Cieri model architecture...")
    model = CieriForCausalLM(config).to(device)
    params = model.count_parameters()
    print(f"Total Parameters: {params['total_millions']}M ({params['backbone_millions']}M backbone)")

    # 3. Load Dataset
    dataset = CieriDataset(tokenizer, max_seq_len=max_seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_token_id=config.pad_token_id),
        pin_memory=(device == "cuda"),
    )

    # 4. Optimizer & Scaler
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    total_training_steps = min(max_steps, len(dataloader) * epochs // gradient_accumulation_steps)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_training_steps, min_learning_rate, learning_rate)

    print(f"Training on device: {device} | Total target steps: {total_training_steps}")
    print(f"Effective Batch Size: {batch_size * gradient_accumulation_steps}")

    # 5. Training Loop
    model.train()
    step = 0
    running_loss = 0.0
    start_time = time.time()
    total_tokens_processed = 0

    for epoch in range(epochs):
        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            total_tokens_processed += input_ids.numel()

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs["loss"] / gradient_accumulation_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * gradient_accumulation_steps

            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

                step += 1
                if step % 10 == 0 or step == 1:
                    elapsed = time.time() - start_time
                    tok_per_sec = total_tokens_processed / max(1e-5, elapsed)
                    current_lr = scheduler.get_last_lr()[0]
                    avg_loss = running_loss / 10 if step > 1 else running_loss
                    running_loss = 0.0
                    print(
                        f"Step {step:4d}/{total_training_steps:4d} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Throughput: {tok_per_sec:.0f} tok/s"
                    )

                if step % 100 == 0 or step == total_training_steps:
                    ckpt_path = os.path.join(checkpoint_dir, f"cieri_step_{step}.pt")
                    torch.save({
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "config": config,
                    }, ckpt_path)
                    print(f"Saved checkpoint to {ckpt_path}")

                if step >= total_training_steps:
                    break

        if step >= total_training_steps:
            break

    # Save final model
    final_path = os.path.join(checkpoint_dir, "cieri_final.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
    }, final_path)
    print("=" * 60)
    print(f"Training Complete! Final Cieri model saved to: {final_path}")
    print("=" * 60)
    return model, config


if __name__ == "__main__":
    train_cieri()
