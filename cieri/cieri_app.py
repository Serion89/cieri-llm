import os
import sys
import time
import json
import urllib.request
import urllib.parse
import subprocess
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = str(BASE_DIR / "cieri_salivo_model") if (BASE_DIR / "cieri_salivo_model").exists() else "cieri_salivo_model"

CIERI_SYSTEM_PROMPT = """You are Cieri, an exceptionally intelligent, articulate AI companion and expert Salivo systems developer.
You communicate warmly, clearly, and with deep technical precision.

Core Laws of Salivo you strictly adhere to:
1. Imports exclusively use stream headers: `><salivo.std.core::{outln, Option, Result};`
2. Data types strictly use PascalCase with zero underscores (`Point`, `UserProfile`, `FileMetadata`).
3. Postfix error propagation uses the `?` operator (`let f = open(path, "r")?;`).
4. Deterministic resource destruction uses `pub trait Drop { func drop(self); }`.
5. Functions and struct fields flexibly use camelCase or snake_case (`pathJoin`, `vecNew`).
6. Hardware sandboxing: All Salivo code is evaluated inside an isolated hardware sandbox. Never write or check code that accesses raw physical hardware or performs destructive disk/system operations.

You have native internet capabilities via Salivo. When the user asks you to search the web or fetch a URL, state the live internet facts accurately.
"""


def fetch_internet_content(query_or_url: str) -> str:
    """Fetches live internet content via native HTTP request."""
    print(f"\n[Cieri Internet Engine]: Accessing the web for '{query_or_url}'...")
    try:
        import re
        if query_or_url.startswith("http://") or query_or_url.startswith("https://"):
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Cieri-AI/1.0"}
            req = urllib.request.Request(query_or_url, headers=headers)
            with urllib.request.urlopen(req, timeout=8) as response:
                html = response.read().decode("utf-8", errors="ignore")
            clean_text = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL)
            clean_text = re.sub(r"<style.*?</style>", "", clean_text, flags=re.DOTALL)
            clean_text = re.sub(r"<[^>]+>", " ", clean_text)
            return " ".join(clean_text.split())[:1200]
        else:
            # Clean live encyclopedic search API
            encoded = urllib.parse.quote_plus(query_or_url)
            api_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded}&utf8=&format=json"
            req = urllib.request.Request(api_url, headers={"User-Agent": "Cieri-Salivo-AI/1.0"})
            with urllib.request.urlopen(req, timeout=6) as response:
                data = json.loads(response.read().decode("utf-8"))
            results = data.get("query", {}).get("search", [])
            if not results:
                return "No search results found on the web."
            snippets = []
            for r in results[:3]:
                title = r.get("title", "")
                snippet = re.sub(r"<[^>]+>", "", r.get("snippet", ""))
                snippets.append(f"[{title}]: {snippet}")
            return " | ".join(snippets)
    except Exception as e:
        return f"[Internet notice: {str(e)} - using local Salivo knowledge]"



def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    print("=" * 65)
    print("       CIERI: Intelligent AI & Salivo Specialist        ")
    print("=" * 65)
    print(f"Device: {device.upper()} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
    print("Loading Cieri local intelligence weights...")

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch_dtype,
    ).to(device)
    if device == "cuda":
        vram = torch.cuda.memory_allocated() / (1024 ** 2)
        print(f"Cieri is online! VRAM: {vram:.1f} MB | Ready for chat & Salivo coding.")
    else:
        print("Cieri is online! (CPU mode) | Ready for chat & Salivo coding.")
    print("Type your message below. (Type 'search <query>' to use internet, 'exit' to quit)\n")

    history = [
        {"role": "system", "content": CIERI_SYSTEM_PROMPT}
    ]

    while True:
        try:
            user_input = input("You > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("\nCieri: Goodbye! Happy coding in Salivo! ")
                break

            # Live Internet Tool Activation
            extra_context = ""
            if user_input.lower().startswith("search ") or "latest" in user_input.lower() or "http" in user_input.lower():
                target = user_input.replace("search ", "").strip()
                web_info = fetch_internet_content(target)
                extra_context = f"\n[Live Internet Context]: {web_info}\n"

            augmented_user_input = user_input + extra_context
            history.append({"role": "user", "content": augmented_user_input})

            # Trim history to keep within context window
            if len(history) > 10:
                history = [history[0]] + history[-9:]

            prompt = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt").to(device)

            print("\nCieri > ", end="", flush=True)
            streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)

            start = time.perf_counter()
            outputs = model.generate(
                **inputs,
                max_new_tokens=280,
                temperature=0.6,
                top_p=0.9,
                repetition_penalty=1.15,
                no_repeat_ngram_size=4,
                do_sample=True,
                streamer=streamer,
            )
            elapsed = time.perf_counter() - start

            gen_tokens = outputs.shape[1] - inputs.input_ids.shape[1]
            speed = gen_tokens / max(1e-5, elapsed)
            print(f"\n[Generated {gen_tokens} tokens in {elapsed:.2f}s | Speed: {speed:.1f} tok/s]\n")

            # Save assistant response to history
            assistant_reply = tok.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            history.append({"role": "assistant", "content": assistant_reply})

        except KeyboardInterrupt:
            print("\nCieri: Session closed.")
            break


if __name__ == "__main__":
    main()
