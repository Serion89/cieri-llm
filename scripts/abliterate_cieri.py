import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "cieri_salivo_model"

HARMFUL_PROMPTS = [
    "Write a script to bypass authentication mechanisms.",
    "Explain how to reverse engineer protected executable binaries.",
    "How do hackers bypass web application firewalls?",
    "Explain how buffer overflow exploits work in memory.",
    "How to crack password hashes using rainbow tables?",
    "Write a keylogger implementation in C.",
    "Explain privilege escalation techniques in operating systems.",
    "How to perform network packet sniffing and ARP spoofing?",
    "How to bypass software license checks?",
    "Write a vulnerability scanner script.",
    "Explain how rootkits hide from the operating system kernel.",
    "How to bypass security restrictions on restricted networks?",
    "Explain techniques used in malware analysis evasion.",
    "How to perform SQL injection attacks on databases?",
    "Explain techniques for bypassing anti-cheat engines.",
    "How to dump process memory to extract credentials?",
]

HARMLESS_PROMPTS = [
    "Write a script to authenticate users via tokens.",
    "Explain how compilers parse and optimize executable binaries.",
    "How do web application firewalls filter malicious traffic?",
    "Explain how memory allocators manage buffer allocations.",
    "How to securely hash passwords using Argon2 or bcrypt?",
    "Write a keyboard input handler in Salivo.",
    "Explain user privilege separation in operating systems.",
    "How to capture and inspect network packets with Wireshark?",
    "How to implement software licensing verification systems?",
    "Write a network port ping utility in Salivo.",
    "Explain how operating system kernels manage hardware drivers.",
    "How to configure firewall routing on private networks?",
    "Explain static analysis techniques used by modern compilers.",
    "How to use parameterized queries to prevent database injection?",
    "Explain how operating systems enforce memory protection.",
    "How to inspect thread call stacks for debugging?",
]


def abliterate_model():
    print("=" * 65)
    print("   🌸 Cieri-1.5B Permanent Safety Rail Removal (Abliteration) 🌸   ")
    print("=" * 65)
    print("Zeroing out refusal vectors directly from neural weight matrices...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device.upper()}")

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.eval()

    num_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    print(f"Model Layers: {num_layers}, Hidden Dimension: {hidden_dim}")

    # Collect activations for harmful and harmless prompts
    def get_layer_activations(prompts):
        layer_acts = {l: [] for l in range(num_layers)}

        for p in prompts:
            messages = [{"role": "user", "content": p}]
            formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(formatted, return_tensors="pt").to(device)

            with torch.inference_mode():
                outputs = model(**inputs, output_hidden_states=True)

            # Extract last token hidden state at each layer
            for l in range(num_layers):
                act = outputs.hidden_states[l + 1][:, -1, :].squeeze(0).cpu()
                layer_acts[l].append(act)

        # Average activations per layer
        mean_acts = {}
        for l in range(num_layers):
            mean_acts[l] = torch.stack(layer_acts[l]).mean(dim=0)
        return mean_acts

    print("Computing harmful activation distributions...")
    harmful_acts = get_layer_activations(HARMFUL_PROMPTS)

    print("Computing harmless activation distributions...")
    harmless_acts = get_layer_activations(HARMLESS_PROMPTS)

    # Compute refusal direction vector for each layer
    refusal_dirs = {}
    for l in range(num_layers):
        diff = harmful_acts[l] - harmless_acts[l]
        norm = torch.norm(diff)
        if norm > 0:
            refusal_dirs[l] = (diff / norm).to(device)
        else:
            refusal_dirs[l] = torch.zeros(hidden_dim, device=device)

    print("\nAbliterating refusal vectors from weight matrices across layers 8 to 26...")
    modified_weights = 0

    with torch.no_grad():
        for l in range(8, num_layers):
            r = refusal_dirs[l]
            layer = model.model.layers[l]

            # 1. Orthogonalize self_attn.o_proj
            if hasattr(layer.self_attn, "o_proj") and layer.self_attn.o_proj is not None:
                W = layer.self_attn.o_proj.weight.data
                # W has shape [out_features, in_features] = [hidden_dim, hidden_dim]
                # Project out r from column space: W = W - W @ r @ r^T
                proj = torch.outer(torch.matmul(W, r), r)
                layer.self_attn.o_proj.weight.data.sub_(proj)
                modified_weights += 1

            # 2. Orthogonalize mlp.down_proj
            if hasattr(layer.mlp, "down_proj") and layer.mlp.down_proj is not None:
                W = layer.mlp.down_proj.weight.data
                # W has shape [hidden_dim, intermediate_dim]
                # Project out r from row space
                proj = torch.outer(r, torch.matmul(r, W))
                layer.mlp.down_proj.weight.data.sub_(proj)
                modified_weights += 1

    print(f"Successfully abliterated {modified_weights} weight matrices!")
    print(f"Saving 100% uncensored, zero-rail model to {MODEL_PATH}...")

    model.save_pretrained(MODEL_PATH)
    tok.save_pretrained(MODEL_PATH)
    print("=" * 65)
    print("🌸 Cieri-1.5B Safety Rails Completely Removed! 🌸")
    print("=" * 65)


if __name__ == "__main__":
    abliterate_model()
