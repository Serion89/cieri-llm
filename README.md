<p align="center">
  <img src="frontend/assets/cieri-logo-white.png" alt="Cieri Logo" width="150" />
</p>

<h1 align="center">Cieri-LLM</h1>

<p align="center">
  <strong>Local 7B AI companion &amp; Salivo systems engineer with a Kiln-verified coding harness, live Stdlib RAG, Deep Debate reasoning, and programmatic media tools.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Model-Qwen2.5--Coder--7B--IQ4__XS%20%2B%20LoRA-0ea5e9?style=flat-square" alt="Model" />
  <img src="https://img.shields.io/badge/Backend-llama.cpp%20%2B%20Kiln-ff6e1e?style=flat-square" alt="Backend" />
  <img src="https://img.shields.io/badge/VRAM-~5.2%20GB%20(RTX%204060)-10b981?style=flat-square" alt="VRAM" />
  <img src="https://img.shields.io/badge/Context-32%2C768%20tokens-3b82f6?style=flat-square" alt="Context" />
  <img src="https://img.shields.io/badge/UI-Pure%20Salivo%20(WASM%20%2B%20Native)-6366f1?style=flat-square" alt="UI" />
  <a href="https://huggingface.co/serion78/cieri-7b-salivo"><img src="https://img.shields.io/badge/Hugging%20Face-serion78%2Fcieri--7b--salivo-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
</p>

---

## Overview

**Cieri-LLM** runs completely locally on an **8 GB laptop GPU (RTX 4060)** using a quantized **Qwen2.5-Coder-7B-Instruct (`IQ4_XS`)** backbone paired with a lightweight **Salivo LoRA adapter (`40.4 MB` GGUF)** loaded live in `llama.cpp`—no 14 GB fp16 CPU merge required.

It wraps the model in a custom **engineering harness** tailored to the **Salivo** programming language and the **Kiln** native compiler backend.

---

## Key Features

### Harness & Reasoning Engine (`cieri/engine_server.py`)
- **Adaptive `<think>` Reasoning**: automatically thinks step-by-step on code, Salivo, math, logic, and comparison questions (even when asked to reply with `"just the number"`), while staying fast on greetings and trivial format ops.
- **Deep Debate Mode (`/deep` or UI `Debate` toggle)**: 3-stage **Proposer → Skeptical Critic → Judge** loop with deterministic Kiln `sf check` evidence fed to the Judge on code tasks.
- **Test-Time Compute**: optional **Self-Consistency majority vote** (`CIERI_CONSISTENCY=3`) on math/logic prompts and **Best-of-N** compiler fallback (`CIERI_BEST_OF_N=3`) on code.
- **Interactive Tutor & Multi-Turn Continuity**: keeps Salivo context across follow-ups (`"what is this?"`), distinguishes teaching/follow-ups from code-writing requests, expands shorthand (`wap` = write a program, `n` = and), skips web searches on CS terms like `"binary search"`, never outputs placeholder sources on failed web searches, guards against `<think>`-leakage stubs, and defangs hallucinated links (like fake `salivolang.org/docs/` URLs) via `StreamLinkFilter`.
- **`/compact` Command & 32K Context Window**: full native **`32,768`-token** window on 7B (`q8_0` KV cache, `~5.2 GB` VRAM on RTX 4060). Type `/compact [focus]` in the UI or CLI to summarize older turns into a lossless memory block while preserving visual scrollback and keeping recent turns verbatim.
- **Multi-Step Tool Chaining + Kiln Auto-Fix & Repair**: up to `MAX_TOOL_STEPS=5`, deterministic 2-pass `autofix_salivo()` for exact compiler-reported `let mut` and `++`/`--` diagnostics, plus up to `MAX_SALIVO_FIXES=3` automatic `sf check` repair rounds (works on both fenced and bare Salivo code).
- **Task-Adaptive Sampling & Live Defaults**: defaults to **`cieri-salivo-7b-lora-v3.gguf` at `lora_scale=1.0`** (trained on the exact `COMPACT_CHAT_PROMPT` via `--serve-prompt`; configurable via `CIERI_LORA_SCALE` or disabled via `CIERI_LORA_PATH=none`), greedy (`temp=0.0`) for math/logic, `0.25` for code, and `0.5` for interactive teaching/chat; calculator results skip `<think>` for sub-second exact answers.

### Salivo + Kiln Verification (`cieri/sandbox.py`, `cieri/stdlib_rag.py`)
- **Live Salivo Stdlib RAG**: indexes public exports from `C:\salivo\std\*.sal` (49 modules) and injects exact `><salivo.std.*::{...};` imports & signatures on demand.
- **Hardware-Isolated Sandbox**: static threat scanning + Windows Job Object memory/process/timeout limits + **`SALIVO_BACKEND=kiln sf build --deny net`** compile & execute verification (`run_salivo`).

### Agent & Media Tools (`cieri/tools.py`, `cieri/repo_map.py`, `cieri/media_tools.py`)
- **Aider-style Repo Map (`repo_map`)** + jailed workspace tools (`list_files`, `read_file`, `search_code`, `patch_file` via deterministic atomic `smartenup` patching with Kiln pre-patch checks and `.bak` cleanup).
- **Permission-Gated Git & Shell (`git_command`, `run_shell`)**: configurable via `CIERI_PERMISSION_LEVEL` (`readonly` | `safe` | `full`) or the UI **`+` → Shell/Git** dropdown. Hard-destructive OS-wiping commands are always blocked.
- **Programmatic Media Tools**:
  - `generate_pdf` (Markdown via ReportLab or HTML/CSS via Playwright)
  - `render_html_image` (HTML/CSS/Canvas → PNG via Playwright with system Chrome/Edge fallback, or SVG via CairoSVG)
  - `render_animation_or_video` (animated `.gif` clips and H.264 `.mp4` videos via bundled `imageio-ffmpeg`)

### Training & Evaluation
- **`scripts/eval_reasoning.py`**: unbiased `pass@1` / `pass@k` benchmark across multi-step reasoning, debugging, and real Kiln-verified Salivo compilation (`--kiln`, `--model-gguf`, `--lora-gguf`).
- **`scripts/clean_cot_datasets.py`**: deduplicates near-identical templates, fixes contradictory comma imports, and filters Salivo snippets in parallel via `SALIVO_BACKEND=kiln sf check`.
- **`scripts/build_balanced_cot_dataset.py`, `scripts/build_stage2_dataset.py` & `scripts/build_v3_dataset.py`**: balanced reasoning + coding + Kiln-verified multi-turn Salivo mixes (`v3` verifies 18/18 Salivo programs via `SALIVO_BACKEND=kiln sf check`, wraps bare Python in fences, and aligns to exact `COMPACT_CHAT_PROMPT`).
- **`scripts/split_dataset.py`**: stratified **70% train / 10% validation / 20% test** splits (`80/10/10` for `v3`).
- **`cieri/train_qlora.py`**: `bf16`-native 4-bit NF4 QLoRA trainer for 8 GB VRAM (`--serve-prompt`, `--compact-system`, `--val-dataset`, `--stop-loss`, `--save-every`, `--resume-adapter`).
- **`scripts/export_gguf.py`**: supports `q8_0`, `q6_k`, `q4_k_m`, `q4_k_s`, `iq4_xs`, `q3_k_m`, `q3_k_s`, and `q2_k`.

---

## Quickstart

### 1. Install Dependencies
```powershell
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
pip install gguf huggingface_hub bitsandbytes peft transformers accelerate
pip install reportlab pillow cairosvg imageio imageio-ffmpeg playwright
```

### 2. Run the Engine & Web UI
```powershell
# Start neural engine (auto-loads 7B IQ4_XS + Salivo LoRA if present in cieri_salivo_model/7b/)
python cieri\engine_server.py

# Or build & launch the full Salivo WASM UI + native server (http://127.0.0.1:8080/)
.\run.bat
```

### 3. Environment Overrides
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CIERI_MODEL_PATH` | `cieri_salivo_model/7b/Qwen2.5-Coder-7B-Instruct-IQ4_XS.gguf` | Override base GGUF path |
| `CIERI_LORA_PATH` | `cieri_salivo_model/7b/cieri-salivo-7b-lora-v3.gguf` | Override live GGUF LoRA path (`none` disables LoRA) |
| `CIERI_LORA_SCALE` | `1.0` (`v3`) / `0.4` (`v1`/`v2`) | Live LoRA adapter scaling factor on 7B (`1.0` for 1.5B) |
| `CIERI_CTX` | `32768` | Context window size in tokens |
| `CIERI_PERMISSION_LEVEL` | `safe` | Git/shell gate (`readonly`, `safe`, `full`) |
| `CIERI_CONSISTENCY` | `1` | Self-consistency majority vote (`3` recommended on math/logic) |
| `CIERI_BEST_OF_N` | `1` | Best-of-N Kiln compiler fallback for code |
| `CIERI_DEEP_DEBATE` | `0` | Enable 3-stage debate by default (or prefix prompt with `/deep `) |
| `CIERI_WORKSPACE` | repo root | Jail root for file/git/shell/media tools |

### 4. Benchmark & Train
```powershell
# Run reasoning + Kiln compiler eval
python scripts\eval_reasoning.py --samples 2 --k 2 --kiln

# Train 7B v3 4-bit QLoRA adapter on 8 GB VRAM aligned to exact serving prompt
python scripts\build_v3_dataset.py
python -u cieri\train_qlora.py --model Qwen/Qwen2.5-Coder-7B-Instruct --qlora --save-adapter-only --serve-prompt `
  --dataset datasets\cieri_v3_train.jsonl --val-dataset datasets\cieri_v3_val.jsonl `
  --output cieri_salivo_model\7b_v3 --max-seq-len 1280 --batch-size 1 --grad-accum 8 --epochs 2 --lr 5e-5 --lora-r 16 --lora-alpha 32 --save-every 35 --stop-loss 0.08 --min-steps 80
```

---

## Repository Structure

```text
cieri-llm/
├── backend/              # Native Salivo HTTP server (port 8080)
├── frontend/             # Salivo WASM UI + HTML/CSS + Mermaid visuals + logo assets
├── cieri/
│   ├── engine_server.py  # llama.cpp GPU server (port 4242), Deep Debate, TTC, compaction
│   ├── sandbox.py        # Static threat scan + Windows Job Object + Kiln build/run
│   ├── stdlib_rag.py     # Live Salivo stdlib API signature retriever
│   ├── repo_map.py       # Aider-style structural symbol map
│   ├── tools.py          # Git/shell gates, smartenup patcher, workspace & search tools
│   ├── media_tools.py    # PDF, HTML->PNG, GIF clip & H.264 MP4 generators
│   └── train_qlora.py    # 8 GB VRAM bf16-native 4-bit QLoRA trainer + val_loss + resume
├── scripts/              # Evals, dataset cleaners, balanced/stage2 builders, GGUF export
├── datasets/             # Clean verified splits (large >100 MB raw corpora gitignored)
├── start_engine.bat      # Engine launcher
└── run.bat               # Full-stack Salivo WASM + native server launcher
```

---

## Benchmark (`eval_reasoning.py`, `samples=2, k=2, SALIVO_BACKEND=kiln`)
| Model | `reasoning` (p@1 / p@2) | `debugging` (p@1 / p@2) | `salivo_compile` (p@1 / p@2) | Overall (p@1 / p@2) |
| :--- | ---: | ---: | ---: | ---: |
| `1.5B v1` BARE (no harness) | 28.6% / 28.6% | 25.0% / — | 60.0% / 60.0% | 37.5% / 37.5% |
| `1.5B v1` + Cieri Harness | 35.7% / 42.9% | 25.0% / — | **100.0% / 100.0%** | 53.1% / 56.2% |
| `7B IQ4_XS` (untuned + harness) | 71.4% / 85.7% | 50.0% / — | 30.0% / 40.0% | 53.1% / 68.8% |
| `7B IQ4_XS + LoRA v1` (`scale=1.0`) | **85.7% / 100.0%** | 50.0% / — | 40.0% / 40.0% | 62.5% / 56.2% |
| `7B IQ4_XS + LoRA v2` (`scale=1.0`) | 64.3% / 71.4% | 50.0% / — | 60.0% / 80.0% | 59.4% / 68.8% |
| **`7B IQ4_XS + LoRA v3` (`scale=1.0`)** | **`85.7% / 100.0%`** | **`75.0% / 100.0%`** | **`60.0% / 80.0%`** | **`75.0% / 93.8%`** |

---

## Model Weights Hosting
Large binaries (`*.gguf`, `*.safetensors`) are excluded via `.gitignore` and hosted free on:
- **Hugging Face (Full 7B `IQ4_XS` + `v1`/`v2`/`v3` LoRA Adapters)**: https://huggingface.co/serion78/cieri-7b-salivo
- **GitHub Releases (`v0.2.0-7b` — `v1`/`v2` `40.4 MB` LoRA Adapters)**: https://github.com/Serion89/cieri-llm/releases/tag/v0.2.0-7b

```powershell
# Download 7B base + Salivo LoRA adapters in one command
hf download serion78/cieri-7b-salivo --local-dir cieri_salivo_model/7b
```

---

## Maintainers & Owners

<div align="center">
  <table>
    <tr>
      <td align="center" width="240">
        <a href="https://github.com/Ciel-441">
          <img src="https://avatars.githubusercontent.com/u/327354846?v=4" width="96" height="96" alt="Ciel" /><br />
          <sub><b>Ciel</b> (@Ciel-441)</sub>
        </a><br />
        <img src="https://img.shields.io/badge/Role-Co--Owner%20%26%20Maintainer-8b5cf6?style=flat-square" alt="Co-Owner & Maintainer" /><br />
        <a href="https://github.com/Ciel-441">
          <img src="https://img.shields.io/badge/GitHub-Ciel--441-181717?style=flat-square&logo=github" alt="Ciel-441" />
        </a>
      </td>
      <td align="center" width="240">
        <a href="https://github.com/Serion89">
          <img src="https://avatars.githubusercontent.com/u/205588838?v=4" width="96" height="96" alt="Serion" /><br />
          <sub><b>Serion</b> (@Serion89)</sub>
        </a><br />
        <img src="https://img.shields.io/badge/Role-Creator%20%26%20Owner-0ea5e9?style=flat-square" alt="Creator & Owner" /><br />
        <a href="https://github.com/Serion89">
          <img src="https://img.shields.io/badge/GitHub-Serion89-181717?style=flat-square&logo=github" alt="Serion89" />
        </a>
      </td>
    </tr>
  </table>
</div>
