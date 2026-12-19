import sys
import time
import torch
from transformers import PreTrainedTokenizerFast

from cieri.config import CieriConfig
from cieri.model import CieriForCausalLM
from cieri.dataset import DEFAULT_SYSTEM_PROMPT as SYSTEM_PROMPT


def generate_response(
    model: CieriForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    model.eval()

    full_prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    generated = input_ids.clone()
    kv_caches = None

    print(f"\n[Cieri]: ", end="", flush=True)

    start_time = time.time()
    tokens_generated = 0

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if kv_caches is None:
                outputs = model(input_ids=generated, kv_caches=None)
            else:
                outputs = model(input_ids=generated[:, -1:], kv_caches=kv_caches)

            logits = outputs["logits"][:, -1, :]
            kv_caches = outputs["kv_caches"]

            # Temperature and Top-P Sampling
            if temperature > 0:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)

                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                probs = probs.masked_fill(indices_to_remove, 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            token_id = next_token.item()
            if token_id in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")):
                break

            generated = torch.cat([generated, next_token], dim=1)
            tokens_generated += 1

            token_str = tokenizer.decode([token_id], skip_special_tokens=False)
            print(token_str, end="", flush=True)

    elapsed = time.time() - start_time
    tok_per_sec = tokens_generated / max(1e-5, elapsed)
    print(f"\n\n--- [Speed: {tok_per_sec:.1f} tokens/sec | Tokens: {tokens_generated} | Time: {elapsed:.2f}s] ---\n")


def chat_loop(checkpoint_path: str = "checkpoints/cieri_final.pt", tokenizer_dir: str = "cieri_tokenizer"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print(f"Loading Cieri on {device}...")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    config = CieriConfig(vocab_size=tokenizer.vocab_size)
    model = CieriForCausalLM(config).to(device)

    import os
    if os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state))
        print(f"Loaded checkpoint from: {checkpoint_path}")
    else:
        print(f"Notice: No checkpoint found at {checkpoint_path}. Running with initialized weights.")

    print("Cieri is ready! Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break
            generate_response(model, tokenizer, user_input, device=device)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/cieri_final.pt"
    chat_loop(ckpt)
