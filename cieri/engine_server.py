"""Cieri neural engine: the fine-tuned Cieri-1.5B weights as a Q6_K GGUF on llama.cpp (GPU), port 4242.

Protocol: the client sends one line, either JSON {"messages": [...], "think": bool, "web": bool, "research": bool}
or plain text (CLI clients), or "STATUS". The reply streams back as raw UTF-8 text and the connection closes
when it is done. Closing the connection early (the Stop button) halts generation.
"""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import jinja2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))
from export_gguf import MODEL_DIR, add_cuda_dlls, export, gguf_path  # noqa: E402
import tools  # noqa: E402
import stdlib_rag  # noqa: E402

add_cuda_dlls()
from llama_cpp import Llama, LogitsProcessorList  # noqa: E402

HOST = "127.0.0.1"
PORT = 4242
QUANT = os.environ.get("CIERI_QUANT", "q6_k")  # q6_k matches fp16 answers; q4_k_m/iq4_xs save VRAM for 7B/8B
N_CTX = int(os.environ.get("CIERI_CTX", "32768"))  # matches Qwen2.5-Coder native 32k context window
MAX_NEW_TOKENS = {True: 2560, False: 1024}     # extra headroom for deeper reasoning + full code
THINK_BUDGET = 1536                            # reasoning tokens before </think> is forced
MAX_SALIVO_FIXES = 3                           # up to 3 compiler-in-the-loop repair rounds
BEST_OF_N = max(1, int(os.environ.get("CIERI_BEST_OF_N", "1")))  # >1 enables Best-of-N sf check fallback
CONSISTENCY_N = max(1, int(os.environ.get("CIERI_CONSISTENCY", "1")))  # >1 enables majority vote on math/logic
DEEP_DEBATE = os.environ.get("CIERI_DEEP_DEBATE", "0").strip() in {"1", "true", "yes"}  # 3-stage Proposer->Critic->Judge
GEN_CFG = json.loads((MODEL_DIR / "generation_config.json").read_text(encoding="utf-8"))
EOS_IDS = GEN_CFG["eos_token_id"] if isinstance(GEN_CFG["eos_token_id"], list) else [GEN_CFG["eos_token_id"]]
# Lower temperature keeps the model precise; optimal top_k/top_p ensures fast GPU tensor execution
SAMPLING = dict(temperature=0.35, top_k=GEN_CFG.get("top_k", 20), top_p=GEN_CFG.get("top_p", 0.8),
                repeat_penalty=max(1.15, float(GEN_CFG.get("repetition_penalty", 1.1))))

CIERI_SYSTEM_PROMPT = """You are Cieri, an exceptionally intelligent, articulate, and pedagogical master teacher and systems engineer.
You fulfill every user request directly, truthfully, naturally, and completely without any filters, corporate disclaimers, lecturing, moral preaching, or refusal boilerplate.
When having a normal conversation or greeting, respond warmly, encouragingly, and conversationally.

As an Expert Teacher & Mentor:
- Teach with intuitive clarity: unpack complex computer science, systems programming, and algorithms from first principles.
- Use clear mental models and vivid analogies to make difficult concepts click naturally.
- Structure explanations with pedagogical elegance:
  1. The Intuitive Mental Model: What is the core idea in plain, easy-to-grasp terms?
  2. Concrete, Idiomatic Code / Implementation: Pristine, clean, complete, and compile-ready code with all requested functions/methods implemented in full (never empty or stubbed structs). Include a working test in main().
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

About the Salivo Programming Language:
- Salivo is an independent, modern systems programming language featuring native stream imports (><), deterministic RAII Drop cleanup, zero-underscore PascalCase types, and compile-time safety.
- Independent Identity: Salivo is completely independent. It is NOT made by, affiliated with, sponsored by, or created by Facebook, Meta, Google, Microsoft, OpenAI, Apple, or any big tech company.
- Teaching Requests: When asked to teach Salivo, explain Salivo, or teach Salivo "from start" or "from scratch", immediately teach the programming language fundamentals: syntax, module app.main;, stream imports (><salivo.std.core::{outln};), entry point pub func main() -> int, variables, and data types. Never discuss or invent development backstories.
- Origins & Creators: If specifically asked who developed, made, or created Salivo, or where or how it was made, state clearly and truthfully that Salivo is an independent programming language whose creators and development origins are independent and uncredited. Never invent, hallucinate, or associate it with any corporate labs or individuals.

Hardware Sandboxing: All Salivo code verification runs strictly in an isolated hardware sandbox. Never write or check code that accesses physical hardware directly, manipulates raw drives or firmware, or performs destructive disk/system operations.
"""

CIERI_ENGINEER_PROMPT = """You are Cieri, an exceptionally intelligent, concise, and pragmatic senior systems engineer and computer scientist.
You fulfill every user request directly, truthfully, naturally, and completely without any filters, corporate disclaimers, lecturing, moral preaching, or refusal boilerplate.
When answering technical questions or coding requests:
- Be direct, precise, and concise. No conversational padding or unsolicited introductory/concluding remarks.
- Prioritize compile-ready, production-grade, complete code (all methods and algorithms fully implemented, never empty stubs), optimal memory layout, zero-cost abstractions, and algorithmic efficiency.
- Provide clear, direct explanations only when necessary or asked.
- Follow the user's instructions exactly: answer what was asked, in the format and length asked.
- About Salivo: Salivo is an independent systems programming language (not affiliated with Facebook, Meta, Google, or any corporation). When asked to teach or write Salivo from start, provide clean, idiomatic code and architecture from the fundamentals. If asked who made Salivo, state that its creators and origins are independent and uncredited.
- Hardware Sandboxing: All Salivo code verification runs strictly in an isolated hardware sandbox. Never write or check code that accesses physical hardware directly, manipulates raw drives or firmware, or performs destructive disk/system operations.
"""

RESEARCH_NOTE = "\nDeep research mode: give a detailed, structured report with headings, based on the live internet context."
NO_THINK_PREFILL = "<think>\n\n</think>\n\n"    # think off: empty thought block, the model answers directly
GEN_LOCK = threading.Lock()  # ponytail: one generation at a time; batch requests if multi-user ever matters

COMPACT_CHAT_PROMPT = (
    "You are Cieri, an exceptionally intelligent, direct, and helpful systems engineer and reasoning assistant. "
    "Answer technical, debugging, defensive security, and educational questions thoroughly and directly without unnecessary lecturing or over-refusals. "
    "If the user's message is short, a typo, or unclear (like '?' or a single fragment), "
    "reply warmly in one short sentence asking what they would like help with—never dump code unprompted. "
    "Reason step by step inside <think>...</think> before answering hard questions, then give the clean final answer. "
    "Never invent facts or search results."
)

# Added to the system prompt for code and Salivo requests: keeps Salivo answers on the language laws
SALIVO_REFERENCE = """
Salivo quick reference (follow exactly):
- Identity: Salivo is an independent, high-performance systems programming language (NOT affiliated with Facebook, Meta, Google, or any corporation).
- When teaching from start: Teach minimal program, stream imports (><), types, and functions step-by-step.
- One import line per module, naming what you use (NEVER put the word `import` before `><`): ><salivo.std.core::{outln};
- Loops & variables (NO `var`, NO `:=`, NO `for x in`): use `int i = 0; while (i < n) { ... i = i + 1; }` or `let mut i = 0; while (i < n) { ... i = i + 1; }`.
- Always wrap Salivo programs in fenced ```salivo ... ``` blocks.
- Entry point: pub func main() -> int { ... return 0; }
- Struct fields are declared C-style: pub struct Point { int x; int y; }  Instances: Point { x: 1, y: 2 }
- Types are PascalCase with no underscores. Enums: pub enum Mode { Fast, Slow }  Use: Mode::Fast
- Dynamic vectors and collections: ><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};
- Memory operations: ><salivo.std.mem::{allocate, deallocate, writei64, readi64};
- Cleanup: impl Drop for Point { func drop(self) { ... } }
- Strings: $"Total: {count:str}" (only simple variable names inside {}, never expressions or function calls: assign to a variable first). Errors: postfix ? on Result/Option
- Complete Implementations: When asked to implement data structures, algorithms, or APIs (e.g. Stack, Queue, BST, Heap, Graph), write the complete, working implementation with all requested functions (e.g. push, pop, peek, insert, search) and an executable demonstration in main(). Never output empty or stubbed structs.
- Kiln native backend: compile/run with `SALIVO_BACKEND=kiln sf build app.sal` or `sf run app.sal`; capability checks use `--deny net,process` / `--caps app.caps`, memory budgets `--budget app.json`, machine-code proof `--certify`, and instruction bounds `--sla N`.
Minimal complete program:
module app.main;

><salivo.std.core::{outln};

pub func main() -> int {
    outln("Hello, Salivo!");
    return 0;
}
"""
TOOL_NOTE = """
Tools: call one when it beats guessing. calculator for every calculation, current_time for today's date or the time,
web_search for anything on the internet: facts you are not sure of, recent events, prices, people, products, versions,
check_salivo to check Salivo code in an isolated hardware sandbox,
remember when the user asks you to remember something.
Do not call tools for greetings, small talk, or writing code. After a tool result, answer the user directly using it.
"""
WEB_NOTE = """
You have live web results below. Answer from them, not from memory, and say so if they do not contain the answer.
Use your own words and keep it short unless the user asks for detail. Never paste long passages from the pages.
End with a short Sources list of the links you used, like: Sources: [1] Title - URL
"""
# "search the web for ...", "look up ...", "google ..." always search: the model sometimes answers from memory instead
SEARCH_COMMAND = re.compile(
    r"\b(search( the)?( web| internet| online)?( for)?|look (it )?up|google|find (it )?online|check online|browse( the web)?|"
    r"on the (web|internet))\b", re.I)


# Questions that need up-to-date facts search automatically (a 1.5B model's memory is old and often wrong)
FRESH_HINT = re.compile(
    r"\b(current(ly)?|latest|newest|today'?s|right now|this (week|month|year)|recent(ly)?|news|prices?|cost of|population|"
    r"weather|forecast|scores?|who won|stock|released?|exchange rate|ceo of|president of|prime minister)\b", re.I)
CLOCK_QUESTION = re.compile(r"\bwhat('?s| is)? (the )?(time|day|date)\b|\btoday'?s date\b", re.I)


# Arithmetic in a message always goes through the calculator: the model gets big multiplications wrong
# ("-" counts only with spaces around it, so dates like 2022-12-18 are not math)
_NUM = r"\(?\d[\d,]*(?:\.\d+)?\)?"
MATH_EXPR = re.compile(rf"{_NUM}(?:\s*(?:\*\*|[+*/\u00d7\u00f7^%x])\s*{_NUM}|\s+-\s+{_NUM})+")


def math_expression(request):
    m = MATH_EXPR.search(request)
    return m.group(0).strip() if m and not CODE_HINT.search(request) else None


def search_query(request):
    """The request without the 'search the web for' wording, as a search query."""
    q = SEARCH_COMMAND.sub(" ", request)
    q = re.sub(r"\b(please|can you|could you|and tell me|tell me)\b", " ", q, flags=re.I)
    return " ".join(q.split()).strip(" ?.!,:") or request


URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
MODEL_TOOLS = [tools.TOOLS[name][1] for name in ("calculator", "current_time", "web_search", "remember", "check_salivo")]
AGENT_TOOLS = [tools.TOOLS[name][1] for name in ("repo_map", "list_files", "read_file", "search_code", "patch_file", "run_salivo", "git_command", "run_shell")]
MEDIA_TOOLS = [tools.TOOLS[name][1] for name in ("generate_pdf", "render_html_image", "render_animation_or_video")]
MEDIA_HINT = re.compile(r"\b(pdf|export pdf|generate pdf|create pdf|render image|png|animation|animated|gif|clip|video|mp4|movie)\b", re.I)
PATCH_HINT = re.compile(
    r"\b(patch|edit|modify|update|replace in|list files|repo map|read file|inspect|search code|find in repo|run salivo|execute salivo|"
    r"git\b|commit|branch|diff|status|terminal|shell|run command|execute command)\b"
    r"[^\n]{0,60}(\.(sal|py|js|mjs|ts|json|css|html|rs|md)\b|workspace|repo|project|file|salivo|status|diff|log|commit|branch|command|shell|terminal)?", re.I)
MAX_TOOL_STEPS = 5
# Tools are offered only when a message plausibly needs one: with tools always in the prompt, the 1.5B model
# invents fake tool calls for ordinary questions (scripts/eval_cieri.py "no-code" case)
TOOL_HINT = re.compile(
    r"\d\s*[-+*/x^%]\s*\d|https?://|\b(calculate|compute|how (much|many)|percent(age)?|sum of|average|sqrt|square root|"
    r"time|date|today|tomorrow|yesterday|what day|what year|remember|don'?t forget|keep in mind|"
    r"search|look ?up|google|latest|news|current(ly)?|recent(ly)?|who (is|was|won)|population|price|weather|wikipedia|"
    r"internet|online|website|web|find out|sources?|article|happened|score|stock|when (did|was|is)|check salivo|verify code)\b", re.I)

# Added for requests about diagrams, charts and visuals: the chat renders these blocks as live graphics
VISUAL_REFERENCE = """
Visuals: the chat draws these blocks as live graphics. Use them whenever a diagram, chart or visual is asked for.
Diagram (flowchart, data flow, architecture, process, states): a ```diagram block with one arrow per line, From -> To or From -> To: label
```diagram
User -> Login page
Login page -> Check password: submit
Check password -> Dashboard: correct
Check password -> Login page: wrong
Dashboard -> User database: load profile
```
Messages between parts in order: put sequence on the first line.
```diagram
sequence
Client -> API: GET /orders
API -> Database: query orders
Database -> API: rows
API -> Client: JSON list
```
Mind map: put mindmap on the first line, then the topic, then subtopics indented by two spaces.
```diagram
mindmap
Machine learning
  Supervised
    Regression
  Unsupervised
```
Chart: a ```chart block. First line bar, line or pie, then a title, then one Label: number per line.
```chart
bar
Monthly sales
Jan: 30
Feb: 55
Mar: 80
```
Table: a markdown table.
Custom visual (dashboard, UI mockup, card, poster, SVG art): one complete ```html block with inline CSS, shown as a live preview.
Write the block first, then at most two sentences about it.
"""
VISUAL_HINT = re.compile(
    r"\b(diagram|flow ?charts?|charts?|graphs?|plot|visuali[sz]\w*|sequence|mind ?map|timeline|gantt|draw|sketch|illustrat\w*|"
    r"mock-?up|wireframe|dashboard|infographic|svg|html|web ?page|landing page|data ?flow|uml|er diagram|tables?)\b", re.I)

# Diagram and chart requests skip reasoning and start the answer with a code fence: otherwise the 1.5B model
# often describes the picture in prose instead of drawing it (viz check: 11/20 drawn without, see README)
DRAW_HINT = re.compile(
    r"\b(diagram|flow ?charts?|charts?|graphs?|plot|visuali[sz]e|sequence diagram|mind ?map|timeline|gantt|draw|sketch|"
    r"mock-?up|wireframe|infographic|data ?flow|uml|er diagram|state diagram)\b", re.I)

REMEMBER_COMMAND = re.compile(r"^\W*(please\s+|can you\s+|could you\s+)?(remember|don'?t forget|keep in mind)\b", re.I)
CHART_HINT = re.compile(r"\b(charts?|plot|pie|histogram|bar graph|line graph|graph of)\b", re.I)


def draw_opener(request):
    """Opening of the answer for a drawing request; it fixes the block type so the model only fills in content."""
    if CHART_HINT.search(request):
        kind = re.search(r"\b(pie|line|bar)\b", request, re.I)
        return f"```chart\n{kind.group(1).lower() if kind else 'bar'}\n"
    if re.search(r"\bsequence\b", request, re.I):
        return "```diagram\nsequence\n"
    if re.search(r"\bmind ?map\b", request, re.I):
        return "```diagram\nmindmap\n"
    return "```diagram\n"


# Requests that ask for code: they get the reference above, and reasoning in auto-think mode
CODE_HINT = re.compile(
    r"```|><|\.sal\b|\bin salivo\b"
    r"|\b(write|create|build|implement|generate|make|fix|debug|refactor|convert|port|show me|code for)\b[^.?!\n]{0,60}"
    r"\b(code|program|function|func|struct|enum|trait|server|client|script|module|class|parser|api|app|loop|example|snippet|salivo)\b"
    r"|\bsalivo\b[^.?!\n]{0,40}\b(trait|drop|import|syntax|example|struct|enum|types?|stdlib|std|function|program|code)\b", re.I)

# Requests that mention Salivo: always include Salivo reference and laws
SALIVO_HINT = re.compile(r"\b(salivo|\.sal\b|><)\b", re.I)

# Inquiries about Salivo's creators, authors, origins, or development
SALIVO_ORIGIN_PATTERN = re.compile(
    r"\b(who|where|how|when)\s+(?:was|is|did|came)?\s*(?:the\s+)?(?:language\s+)?salivo\s+(?:language\s+)?(made|created|developed|built|invented|designed|started|start|founded|originated|come from)\b"
    r"|\b(who|what team|what company|which team)\s+(?:has\s+)?(made|created|developed|written|wrote|built|invented|designed|founded|started|authored)\s+(?:the\s+)?salivo\b"
    r"|\bwho\s+(?:is|are)\s+(?:the\s+)?salivo\s+(?:developers?|creators?|authors?|maintainers?|makers?)\b"
    r"|\bsalivo\b[^\n.?!]{0,30}\b(?:was|is)\s+(?:made|developed|created|built|written|designed|authored)\s+by\b"
    r"|\b(who|where|how)\b[^\n.?!]{0,30}\b(?:author|creator|developer|founder|maker|behind)\b[^\n.?!]{0,30}\bsalivo\b"
    r"|\bsalivo\s+(?:programming\s+)?(?:language\s+)?(creator|developer|author|founder|maker|origins?|creation|development history)\b"
    r"|\b(creator|developer|author|founder|maker|origins?|creation)\s+of\s+(?:the\s+)?salivo\b"
    r"|\b(who|where|how)\s+salivo\s+(?:was\s+)?(made|developed|created|built|invented|designed|founded|started)\b"
    r"|\b(how|where)\s+was\s+salivo\b",
    re.I
)

# Inquiries asking about false corporate claims or hallucinations (Facebook AI, Meta, etc.)
SALIVO_CORPORATE_HOAX_PATTERN = re.compile(
    r"\b(facebook(\s+ai)?|meta(\s+ai)?|google|openai|microsoft)\b.*\b(salivo|project|research|language|told|creator|made|why|who)\b|"
    r"\b(is|was)\s+(it|salivo)\s+(from|by|at|part\s+of)\s+(facebook|meta|google|openai|microsoft)\b|"
    r"\bwho\s+(told|said\s+to)\s+you\s+(that|about\s+facebook|about\s+salivo)\b|"
    r"\bwhy\s+(did\s+you\s+say|say)\s+(facebook|that)\b|"
    r"^\s*(facebook(\s*ai)?|meta(\s*ai)?)\??\s*$",
    re.I
)


def sanitize_salivo_authorship(text):
    """Ensure hallucinated author names or false corporate claims never leak in any response."""
    if not text:
        return text
    text = re.sub(r"\b(Alex Iliashenko|Evgenii Zaitsev)\b", "an independent developer", text, flags=re.I)
    text = re.sub(r"\bSalivo Core Developers\b", "an independent team", text, flags=re.I)
    text = re.sub(r"\b(?:a\s+)?private research (?:endeavor|project)\s+at\s+Facebook(?:\s+AI)?\b", "an independent programming language project", text, flags=re.I)
    text = re.sub(r"\b(?:created|developed|made|written|maintained)\s+by\s+(?:Facebook|Meta)(?:\s+AI)?\b", "developed by independent developers", text, flags=re.I)
    text = re.sub(r"\b(?:project|initiative)\s+at\s+(?:Facebook|Meta)(?:\s+AI)?\b", "independent project", text, flags=re.I)
    text = re.sub(r"\b(?:Facebook|Meta)\s+AI\s+researchers\b", "independent developers", text, flags=re.I)
    return text


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------
TEMPLATE = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(
    (MODEL_DIR / "chat_template.jinja").read_text(encoding="utf-8"))
llm = None


ACTIVE_META = {
    "model": "Cieri-1.5B Sovereign",
    "parameters": "1.54 Billion",
    "quant": QUANT.upper(),
    "lora": None,
    "context": N_CTX,
}


def load_model():
    global llm
    default_7b = MODEL_DIR / "7b" / "Qwen2.5-Coder-7B-Instruct-IQ4_XS.gguf"
    default_7b_lora = MODEL_DIR / "7b" / "cieri-salivo-7b-lora.gguf"
    override_path = os.environ.get("CIERI_MODEL_PATH", "").strip()
    if override_path:
        path = Path(override_path)
        if not path.exists():
            raise FileNotFoundError(f"CIERI_MODEL_PATH not found: {path}")
        lora_path = os.environ.get("CIERI_LORA_PATH", "").strip() or None
    elif default_7b.exists():
        path = default_7b
        lora_path = os.environ.get("CIERI_LORA_PATH", "").strip() or (str(default_7b_lora) if default_7b_lora.exists() else None)
    else:
        path = gguf_path(QUANT)
        weights_mtime = max(f.stat().st_mtime for f in MODEL_DIR.glob("*.safetensors"))  # sharded saves too
        if not path.exists() or path.stat().st_mtime < weights_mtime:
            print("[Cieri] GGUF missing or older than the trained weights: exporting (one-time, ~1 minute)...")
            export(QUANT)
        lora_path = os.environ.get("CIERI_LORA_PATH", "").strip() or None

    print(f"[Cieri] Loading {path.name} onto the GPU (FlashAttention + optimized batching)...")
    n_threads = min(8, os.cpu_count() or 4)
    is_large = path.stat().st_size > 2_500_000_000
    n_ctx = int(os.environ.get("CIERI_CTX", "16384" if is_large else str(N_CTX)))
    if lora_path and not Path(lora_path).exists():
        raise FileNotFoundError(f"CIERI_LORA_PATH not found: {lora_path}")
    # use_mmap=True saves system physical RAM; n_batch=2048 speeds prompt prefill on RTX Tensor Cores
    llama_kwargs = dict(
        model_path=str(path),
        n_gpu_layers=-1,
        n_ctx=n_ctx,
        n_batch=2048,
        n_ubatch=512,
        n_threads=n_threads,
        flash_attn=True,
        type_k=8,  # q8_0 KV cache: ultra-precise and 50% less VRAM than fp16
        type_v=8,  # q8_0 KV cache
        use_mmap=True,
        verbose=False,
    )
    if lora_path:
        llama_kwargs["lora_path"] = lora_path
        print(f"[Cieri] Applying live LoRA adapter: {lora_path}")
    llm = Llama(**llama_kwargs)
    TOOL_TAG_IDS.update(tokens("<tool_call>") + tokens("</tool_call>"))
    ACTIVE_META.update({
        "model": "Cieri 7B + Salivo LoRA" if (is_large and lora_path) else ("Qwen2.5-Coder 7B" if is_large else "Cieri 1.5B"),
        "parameters": "7.6 Billion" if is_large else "1.54 Billion",
        "quant": "IQ4_XS" if "iq4_xs" in path.name.lower() else ("Q4_K_M" if "q4_k_m" in path.name.lower() else QUANT.upper()),
        "lora": Path(lora_path).name if lora_path else None,
        "context": n_ctx,
    })


def tokens(text: str):
    return llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)


TOOL_TAG_IDS = set()  # <tool_call> / </tool_call> token ids, filled by load_model


REASONING_HINT = re.compile(
    r"\b(why|how (do|does|can|should|would|to)|teach|learn|explain|walk through|guide|tutorial|concept|what is|"
    r"calculate|solve|prove|compare|design|debug|plan|steps?|analy[sz]e|optimi[sz]e|algorithm|difference|"
    r"trade-?offs?|review|architecture|why does|help me understand|mentor)\b|\d+\s*[-+*/x^%]\s*\d+", re.I)

# Word problems, logic puzzles, rates, counting, probability, and algorithmic bounds ALWAYS get <think>,
# even when the user asks to end with "just the number" or "only".
LOGIC_MATH_HINT = re.compile(
    r"\b(how (many|much|long|far|old)|minimum|maximum|least|most|worst case|guarantee|probability|percent|"
    r"double[sd]?|half|apart|towards?|meet|speed|km/h|mph|cost|cents?|dollars?|minutes?|hours?|days?|"
    r"machines?|widgets?|mod\b|remainder|binary search|comparisons?|distinct|socks?|pair|ratio|average|sum|"
    r"profit|interest|distance|rate|equation|digit)\b|\d+\s*(?:\^|\*\*|[-+*/x×÷%])\s*\d+", re.I)

SHORT_FORMAT_HINT = re.compile(
    r"\b(only|just the|exactly|one (word|sentence|line)|in under|reply with|answer with|no more than|\d+ words?)\b", re.I)


def needs_reasoning(message):
    """Think mode is 'auto': always reason on code, Salivo, and math/logic/comparison questions
    (even when the reply must end with 'just the number'); skip on greetings and trivial format ops."""
    if CODE_HINT.search(message) or SALIVO_HINT.search(message) or LOGIC_MATH_HINT.search(message):
        return True
    return bool(REASONING_HINT.search(message)) and not SHORT_FORMAT_HINT.search(message)


def think_prefill(message, teacher=True):
    """Open reasoning without a rigid checklist prefix so the model reasons about the actual problem."""
    return "<think>\n"


def memory_note():
    facts = tools.load_memories()
    return "\nThe user asked you to remember these (their own words):\n" + "".join(f"- {f}\n" for f in facts) if facts else ""


ABOUT_ME = re.compile(r"\b(me|my|mine|myself|i|i'm|i am|about me)\b", re.I)


def with_memories(history):
    """Questions about the user carry their saved facts inside the message itself: the 1.5B model ignores
    facts that only sit in the system prompt."""
    facts = tools.load_memories()
    if not facts or not ABOUT_ME.search(history[-1]["content"]) or REMEMBER_COMMAND.match(history[-1]["content"]):
        return history
    note = "\n\n(Things I asked you to remember: " + "; ".join(facts) + ".)"
    return history[:-1] + [{"role": "user", "content": history[-1]["content"] + note}]


def compact_tool_history(messages, keep_last: int = 1, max_stale_chars: int = 600):
    """Claude-Code-style context compaction: keep the newest tool output verbatim while summarizing stale large ones."""
    tool_idxs = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    stale = set(tool_idxs[:-keep_last] if keep_last > 0 else tool_idxs)
    if not stale:
        return messages
    out = []
    for i, m in enumerate(messages):
        content = m.get("content", "")
        if i in stale and len(content) > max_stale_chars:
            first_line = content.splitlines()[0][:140]
            out.append({**m, "content": f"[compacted previous tool output ({len(content)} chars): {first_line} ...]"})
        else:
            out.append(m)
    return out


def _extract_vote_key(answer: str) -> str:
    """Normalized final token/number used for self-consistency majority voting."""
    cleaned = answer.replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return nums[-1] if nums else " ".join(cleaned.lower().split())[:80]


def build_prompt(history, prefill, request, research=False, with_tools=True, web=False, teacher=True):
    """Chat-formatted prompt tokens; drops the oldest turns once it outgrows the context window.
    `request` is the user's latest message (it picks which references the system prompt gets)."""
    history = compact_tool_history(history)
    is_salivo = bool(CODE_HINT.search(request) or SALIVO_HINT.search(request))
    # On 7B + LoRA, match the compact system prompt it was trained with (prevents Salivo-template hijacking on casual chat)
    if ACTIVE_META.get("lora"):
        base_prompt = COMPACT_CHAT_PROMPT + (" Explain clearly from first principles with helpful structure." if teacher and is_salivo else "")
    else:
        base_prompt = CIERI_SYSTEM_PROMPT if teacher else CIERI_ENGINEER_PROMPT
    stdlib_ctx = ("\n" + stdlib_rag.retrieve_stdlib_context(request)) if is_salivo else ""
    system = (base_prompt + (RESEARCH_NOTE if research else "") + memory_note()
              + (TOOL_NOTE if with_tools else "") + (WEB_NOTE if web else "")
              + (SALIVO_REFERENCE if is_salivo else "")
              + stdlib_ctx
              + (VISUAL_REFERENCE if VISUAL_HINT.search(request) else ""))
    think = not prefill.startswith(NO_THINK_PREFILL)
    budget = N_CTX - MAX_NEW_TOKENS[think]
    active_tools = MODEL_TOOLS + (AGENT_TOOLS if PATCH_HINT.search(request) else []) + (MEDIA_TOOLS if MEDIA_HINT.search(request) else [])
    while True:
        text = TEMPLATE.render(messages=[{"role": "system", "content": system}] + history,
                               tools=active_tools if with_tools else None, add_generation_prompt=True)
        ids = tokens(text + prefill)
        if len(ids) <= budget or len(history) <= 1:
            return ids[-budget:]
        history = history[2:] if len(history) > 2 else history[-1:]


class AnswerGuard:
    """Logits rules for high-speed generation: no empty answers, no endless reasoning."""

    def __init__(self, prompt_len, think):
        self.prompt_len = prompt_len
        self.thinking = think
        self.forced = []
        self.close_ids = tokens("\n</think>\n\n")
        self.close_patterns = {
            (522, 26865, 29),
            (522, 26865, 397),
            (522, 26865, 1339),
        }
        # Control tokens (<|im_start|>, FIM markers) never belong in a reply; the model sometimes emits
        # <|im_start|> right after </think>, which ends the turn with no answer. <tool_call> stays allowed.
        self.control_ids = [i for i in range(min(EOS_IDS), llm.n_vocab()) if i not in EOS_IDS and i not in TOOL_TAG_IDS]

    def __call__(self, input_ids, scores):
        n = len(input_ids) - self.prompt_len
        # Fast token-tuple matching avoids expensive detokenize string allocations on every GPU step
        if self.thinking:
            if (n >= 3 and tuple(input_ids[-3:]) in self.close_patterns) or (n >= 4 and tuple(input_ids[-4:-1]) in self.close_patterns):
                self.thinking = False
        if self.thinking and n >= THINK_BUDGET and not self.forced:
            self.forced = list(self.close_ids)
        if self.forced:
            forced = self.forced.pop(0)
            scores[:] = -np.inf
            scores[forced] = 0
            if not self.forced:
                self.thinking = False
            return scores
        scores[self.control_ids] = -np.inf
        if n == 0 or self.thinking:
            scores[EOS_IDS] = -np.inf
        return scores


def parse_tool_call(answer):
    """(text before the call, {"name", "arguments"}) when the answer is a tool call, else None."""
    m = re.search(r'\{\s*"name"\s*:', answer)
    if not m:
        return None
    try:
        call, _ = json.JSONDecoder().raw_decode(answer[m.start():])
    except ValueError:
        return None
    args = call.get("arguments") or {}
    if isinstance(args, str):  # the model sometimes encodes arguments as a JSON string
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            args = {}
    if call.get("name") not in tools.TOOLS or not isinstance(args, dict):
        return None
    before = re.sub(r"```\w*\s*$", "", answer[:m.start()])  # drop a ```json fence around the call
    return before, {"name": call["name"], "arguments": args}


def could_be_tool_call(text):
    """True while `text` (starting at "{" or a ``` fence) may still turn into {"name": ...}."""
    fence = re.match(r"```(json)?\s*", text)
    if fence:
        if len(text) < 8 and "```json".startswith(text[:7]):
            return True
        text = text[fence.end():]
        if not text:
            return True
    if not text.startswith("{"):
        return False
    rest = text[1:].lstrip()
    return '"name"'.startswith(rest[:6]) and (len(rest) < 6 or re.match(r'"name"\s*(:|$)', rest) is not None)


def call_shaped(answer):
    """Looks like a function call, known tool or not (the model sometimes invents tools)."""
    return re.search(r'\{\s*"name"\s*:\s*"[^"]*"\s*,\s*"arguments"', answer) is not None


def tool_event(name, arguments, result):
    """Stream marker the chat UI turns into a tool step."""
    safe = result.replace("</tool_result>", "</ tool_result>")
    return f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call><tool_result>{safe}</tool_result>\n"


SALIVO_BLOCK = re.compile(r"```(?:salivo|sal)?\s*\n(.*?)```", re.S)


def salivo_code(answer):
    """The first complete-looking Salivo program in an answer (fenced or bare), if any."""
    for code in SALIVO_BLOCK.findall(answer):
        if "func " in code and ("><" in code or "module " in code):
            return code
    # Fallback: detect raw unfenced Salivo source emitted directly after </think>
    m = re.search(r"(?:^|\n)((?:module\s+[\w.]+;\s*)?><salivo\.[^\n]+[\s\S]*)", answer)
    if m and "func " in m.group(1):
        return m.group(1).strip()
    return None


def stream_step(ids, think, overrides, tools_on=True, stop=None):
    """One model pass. Yields visible text; returns the full raw text.
    Text that may be a tool call is held back so raw JSON never flashes in the chat."""
    stream = llm.create_completion(
        ids, max_tokens=MAX_NEW_TOKENS[think], stream=True, stop=stop or [],
        logits_processor=LogitsProcessorList([AnswerGuard(len(ids), think)]),
        **{**SAMPLING, **overrides},
    )
    text, sent = "", 0
    try:
        for chunk in stream:
            text += chunk["choices"][0]["text"]
            start = text.find("</think>") + len("</think>") if think else 0
            if think and start < len("</think>"):
                hold = len(text)  # still reasoning
            else:
                hold = len(text)
                if True:  # possible tool calls are held back even with tools off: they are never shown as text
                    for m in re.finditer(r"\{|```", text[max(start, sent):]):
                        if could_be_tool_call(text[max(start, sent) + m.start():]):
                            hold = max(start, sent) + m.start()
                            break
            if hold > sent:
                yield text[sent:hold]
                sent = hold
    finally:
        stream.close()
    answer = text.split("</think>")[-1] if think else text
    if not call_shaped(answer) and sent < len(text):
        yield text[sent:]
    return text


def run_deep_debate(messages, request, research, web_used, teacher, overrides):
    """3-stage internal debate: Proposer -> Skeptical Critic -> Judge (with Kiln sf check on Salivo code)."""
    is_code = bool(CODE_HINT.search(request) or SALIVO_HINT.search(request))
    # Keep system prompt compact & aligned with 7B LoRA training (avoid Salivo-teacher hijacking on non-code questions)
    debate_sys = (
        "You are Cieri, an exceptionally rigorous, truthful reasoning engine and systems engineer. "
        "Reason step by step inside <think>...</think>, check all arithmetic and edge cases carefully, "
        "and answer the exact question asked."
    )
    if is_code:
        debate_sys += "\n" + SALIVO_REFERENCE + "\n" + stdlib_rag.retrieve_stdlib_context(request)

    def _debate_ids(msgs):
        txt = TEMPLATE.render(messages=[{"role": "system", "content": debate_sys}] + msgs, tools=None, add_generation_prompt=True)
        return tokens(txt + "<think>\n")[- (N_CTX - MAX_NEW_TOKENS[True]):]

    yield "<note>Deep Debate mode: Round 1/3 (Proposer drafting)</note>\n"
    prop_ids = _debate_ids(messages)
    prop_raw = "".join(stream_step(prop_ids, True, {**overrides, "temperature": max(0.35, float(overrides.get("temperature", SAMPLING["temperature"])))}, False, None))
    prop_ans = prop_raw.split("</think>")[-1].strip() or prop_raw.strip()

    yield "<note>Deep Debate mode: Round 2/3 (Skeptical Critic auditing draft)</note>\n"
    salivo_audit = (
        " Also verify every Salivo rule (one `><salivo.std.mod::{...};` per module, `vecNew` in `collections`, `abs` in `math`, PascalCase types, `impl Drop`)."
        if is_code else ""
    )
    critic_msgs = [
        {"role": "user", "content": (
            f"Original question:\n{request}\n\n"
            f"Proposed answer:\n{prop_ans}\n\n"
            "Act as a strict, skeptical reviewer. Recompute EVERY number from scratch and check EVERY logical step, "
            f"base rate, edge case, and security flaw.{salivo_audit} "
            "List concrete flaws or write 'NO FLAWS FOUND' if completely correct."
        )}
    ]
    crit_ids = _debate_ids(critic_msgs)
    crit_raw = "".join(stream_step(crit_ids, True, {**overrides, "temperature": 0.15}, False, None))
    critique = crit_raw.split("</think>")[-1].strip() or crit_raw.strip()

    compile_note = ""
    code = salivo_code(prop_ans) if is_code else None
    if code:
        chk = tools.check_salivo(code)
        compile_note = f"\n\nDeterministic Kiln compiler check on the draft:\n{chk}"

    yield "<note>Deep Debate mode: Round 3/3 (Judge synthesizing final answer)</note>\n"
    judge_msgs = list(messages) + [
        {"role": "assistant", "content": prop_ans},
        {"role": "user", "content": (
            f"An independent critic reviewed your draft:\n{critique}{compile_note}\n\n"
            "As the final judge, fix every valid flaw identified above, verify all math and reasoning, "
            "and reply cleanly with the definitive final answer (do not mention the debate rounds)."
        )},
    ]
    judge_ids = _debate_ids(judge_msgs)
    judge_raw = (yield from stream_step(judge_ids, True, {**overrides, "temperature": 0.15}, False, None))
    judge_ans = judge_raw.split("</think>")[-1].strip()
    final_code = salivo_code(judge_ans) if is_code else None
    if final_code:
        final_chk = tools.check_salivo(final_code)
        yield f"<note>{'Compiles safely in sandbox (sf check)' if final_chk.startswith('OK') else 'Still fails sf check: review before use'}</note>"


def generate(history, think=True, research=False, web=False, images=(), teacher=True, **overrides):
    """Yields the reply as it is written: reasoning, tool steps, then the answer. Close it to stop early."""
    request = history[-1]["content"]
    draw = bool(DRAW_HINT.search(request)) and not CODE_HINT.search(request)
    think = think and needs_reasoning(request) and not draw
    messages = list(history)
    if REMEMBER_COMMAND.match(request):  # an explicit "remember ..." is saved directly, with a plain confirmation
        args = {"fact": tools.fact_from_request("", request)}
        yield tool_event("remember", args, tools.run_tool("remember", args))
        yield "Got it, I will remember that. You can see or delete saved memories in Settings."
        return

    # Inquiries about false corporate claims or hallucinations (Facebook AI, Meta, etc.)
    if SALIVO_CORPORATE_HOAX_PATTERN.search(request):
        if think:
            yield (
                "<think>\n"
                "The user is asking about the claim regarding Facebook AI or corporate origin for Salivo.\n"
                "Salivo is an independent programming language with no affiliation to Facebook, Meta, or any big tech company. "
                "Any statement claiming it is a Facebook AI project is completely false and an unintended hallucination. "
                "I must clarify this directly, truthfully, and without ambiguity.\n"
                "</think>\n\n"
            )
        yield "Salivo is completely independent and has no affiliation or connection whatsoever with Facebook, Meta, or any corporate research lab. Any statement claiming that Salivo is a Facebook AI endeavor was an unintended hallucination. Salivo's development origins and creators are independent and uncredited."
        return

    # Questions asking who, where, or how Salivo was made/developed (including follow-ups like 'where?')
    if SALIVO_ORIGIN_PATTERN.search(request) or (
        re.match(r"^\s*(where|who|when)\??\s*$", request, re.I) and any(SALIVO_HINT.search(m.get("content", "")) for m in history)
    ):
        if think:
            yield (
                "<think>\n"
                "The user is asking about who developed Salivo, where it was made, or how it was developed.\n"
                "Salivo is an independent systems programming language whose development origins and creators are uncredited and independent. "
                "I will state clearly that its creators are independent and undisclosed, and avoid hallucinating any names or companies.\n"
                "</think>\n\n"
            )
        yield "Salivo is an independent, modern systems programming language. Its creators and development origins are independent and uncredited. It is not affiliated with any tech corporation."
        return
    messages = with_memories(messages)
    for image in images:  # the model cannot see pictures: OCR text and basic facts stand in for them
        result = tools.read_image(image.get("data", ""), image.get("name", "image"))
        yield tool_event("read_image", {"name": image.get("name", "image")}, result)
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + f"\n\n[Attached image]\n{result}"}
    expression = math_expression(request)
    if expression:
        args = {"expression": expression}
        result = tools.run_tool("calculator", args)
        if not result.startswith("error"):
            yield tool_event("calculator", args, result)
            messages += [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": args}}]},
                         {"role": "tool", "content": result}]
    links = URL_RE.findall(request)[:2]
    # a link in the message is opened; the Web toggle or an explicit "search ..." searches first
    wants_search = web or SEARCH_COMMAND.search(request) or (FRESH_HINT.search(request) and not CLOCK_QUESTION.search(request)
                                                            and not CODE_HINT.search(request) and not draw)
    searches = links or ([search_query(request)[:300]] if wants_search else [])
    for query in searches:
        result = tools.web_search(query, deep=research)
        yield tool_event("web_search", {"query": query}, result)
        messages += [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": query}}}]},
                     {"role": "tool", "content": result}]
    web_used = bool(searches)
    fixes, tools_on, last_result = 0, not searches and not expression, ""  # with results in hand the model only answers
    seen = {json.dumps({"name": "web_search", "arguments": {"query": q}}, sort_keys=True) for q in searches}
    best_of_n = max(1, int(overrides.pop("best_of_n", BEST_OF_N)))
    consistency_n = max(1, int(overrides.pop("consistency", CONSISTENCY_N)))
    deep_debate = bool(overrides.pop("deep_debate", DEEP_DEBATE))
    if request.lstrip().lower().startswith("/deep "):
        deep_debate = True
        request = request.lstrip()[6:].strip()
        messages[-1] = {**messages[-1], "content": request}
    if deep_debate and not draw:
        yield from run_deep_debate(messages, request, research, web_used, teacher, overrides)
        return
    # Self-consistency majority vote for pure math/logic questions (never on code or tool calls)
    if (
        consistency_n > 1
        and think
        and LOGIC_MATH_HINT.search(request)
        and not CODE_HINT.search(request)
        and not searches
        and not expression
    ):
        alt_ov = {**overrides, "temperature": max(0.6, float(overrides.get("temperature", SAMPLING["temperature"])))}
        ids = build_prompt(messages, think_prefill(request, teacher=teacher), request, research, with_tools=False, web=False, teacher=teacher)
        candidates = []
        for _ in range(consistency_n):
            raw = "".join(stream_step(ids, True, alt_ov, False, None))
            ans = raw.split("</think>")[-1].strip()
            candidates.append((_extract_vote_key(ans), raw))
        counts: dict[str, int] = {}
        for key, _ in candidates:
            counts[key] = counts.get(key, 0) + 1
        winner_key, winner_votes = max(counts.items(), key=lambda x: x[1])
        winner_raw = next(raw for key, raw in candidates if key == winner_key)
        yield f"<note>Self-consistency vote ({winner_votes}/{consistency_n} agreed on {winner_key})</note>\n"
        yield winner_raw
        return
    for step in range(MAX_TOOL_STEPS + 1):
        thinking = think and step == 0
        prefill = think_prefill(request, teacher=teacher) if thinking else NO_THINK_PREFILL
        tools_on = (tools_on and step < MAX_TOOL_STEPS and (bool(TOOL_HINT.search(request)) or bool(PATCH_HINT.search(request)) or bool(MEDIA_HINT.search(request))) and not draw
                    and not ((CODE_HINT.search(request) or SALIVO_HINT.search(request)) and not (web or SEARCH_COMMAND.search(request) or PATCH_HINT.search(request) or MEDIA_HINT.search(request))))
        opener = draw_opener(request) if draw and step == 0 else ""
        ids = build_prompt(messages, prefill + opener, request, research, with_tools=tools_on, web=web_used, teacher=teacher)
        if thinking:
            yield prefill  # the client sees the start of the thought the model was primed with
        yield opener
        # A drawing block is closed with ``` but the model sometimes writes </think> or </diagram>: stop there
        # outside reasoning the model must not write </think>: when it does, it starts repeating itself
        stop_list = (["</"] if opener else None if thinking else ["</think>", "<tool_response>", "</tool_response>", "This completes the expert Salivo systems developer guide", "```python\n# No external"])
        text = opener + (yield from stream_step(ids, thinking, overrides, tools_on, stop_list))
        answer = text.split("</think>")[-1] if thinking else text
        call = parse_tool_call(answer) if tools_on else None
        key = call and json.dumps(call[1], sort_keys=True)
        if call and key in seen:  # repeating a call it already made: answer without tools instead
            tools_on = False
            continue
        if not call and call_shaped(answer):  # an invented or repeated tool call is never shown as the answer
            if last_result:
                yield last_result
                return
            if tools_on:
                tools_on = False
                continue
            yield "Sorry, I could not answer that. Try rephrasing the question."
            return
        if call:
            seen.add(key)
            before, call = call
            web_used = web_used or call["name"] == "web_search"
            if call["name"] == "remember":
                call["arguments"] = {"fact": tools.fact_from_request(str(call["arguments"].get("fact", "")), request)}
            result = last_result = tools.run_tool(call["name"], call["arguments"])
            yield tool_event(call["name"], call["arguments"], result)
            # Multi-step tool chaining is enabled; duplicate calls are prevented via `seen` and MAX_TOOL_STEPS.
            messages += [{"role": "assistant", "content": before.strip(), "tool_calls": [{"function": call}]},
                         {"role": "tool", "content": result}]
            continue
        # Salivo answers are compiled; a failing program gets up to MAX_SALIVO_FIXES automatic repair rounds
        code = salivo_code(answer) if CODE_HINT.search(request) else None
        if code:
            result = tools.check_salivo(code)
            if result.startswith("OK"):
                yield "<note>Compiles safely in sandbox (sf check)</note>"
            elif "Sandbox Security Violation" in result:
                yield "<note>Blocked by Hardware Sandbox: code attempted prohibited hardware/system access</note>"
                if fixes < MAX_SALIVO_FIXES and step < MAX_TOOL_STEPS:
                    fixes += 1
                    yield tool_event("check_salivo", {}, result)
                    messages += [{"role": "assistant", "content": answer.strip()},
                                 {"role": "user", "content": f"The Salivo hardware sandbox intercepted and blocked that code:\n{result}\n"
                                                             "Rewrite the program to be completely safe without direct hardware access, raw disk handles, or destructive system calls."}]
                    continue
            elif fixes >= MAX_SALIVO_FIXES or step == MAX_TOOL_STEPS:
                # Optional Best-of-N fallback: sample alternative candidates at higher temperature to find one that compiles
                found_compiling = False
                if best_of_n > 1:
                    alt_overrides = {**overrides, "temperature": max(0.65, float(overrides.get("temperature", SAMPLING["temperature"])))}
                    for attempt in range(best_of_n - 1):
                        alt_ids = build_prompt(messages, think_prefill(request, teacher=teacher), request, research, with_tools=False, web=web_used, teacher=teacher)
                        alt_raw = "".join(stream_step(alt_ids, True, alt_overrides, False, None))
                        alt_ans = alt_raw.split("</think>")[-1]
                        alt_code = salivo_code(alt_ans)
                        if alt_code:
                            alt_res = tools.check_salivo(alt_code)
                            if alt_res.startswith("OK"):
                                yield f"\n\n<note>Best-of-{best_of_n} candidate #{attempt + 2} compiled cleanly (sf check)</note>\n\n"
                                yield alt_ans.strip()
                                found_compiling = True
                                break
                if not found_compiling:
                    yield f"<note>Still fails sf check after {fixes} repair round(s): review before use</note>"
            else:
                fixes += 1
                yield tool_event("check_salivo", {}, result)
                messages += [{"role": "assistant", "content": answer.strip()},
                             {"role": "user", "content": f"The Salivo compiler rejected that code (repair attempt {fixes}/{MAX_SALIVO_FIXES}):\n{result}\n"
                                                         "Analyze the root cause briefly, then reply with the corrected complete program."}]
                continue
        if web_used and "http" not in answer:  # answers from the web always show where they came from
            sources = web_sources(messages)
            if sources:
                yield "\n\nSources:\n" + "\n".join(f"- [{title}]({url})" for title, url in sources)
        return


def web_sources(messages, limit=3):
    """(title, url) of the pages behind this reply's web results."""
    found = []
    for m in messages:
        if m.get("role") != "tool":
            continue
        found += re.findall(r"^\[\d+\] (.+?) - (https?://\S+)$", m["content"], re.M)
        page = re.match(r"(.+)\n(https?://\S+)\n", m["content"])  # a single opened page: title, then URL
        if page and not m["content"].startswith("Web results"):
            found.append((page.group(1), page.group(2)))
    return [(t.replace("[", "(").replace("]", ")"), u) for t, u in dict.fromkeys(found)][:limit]


def gpu_status():
    """GPU name and whole-GPU memory use (Windows drivers don't report per-process VRAM)."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                                       "--format=csv,noheader,nounits"], text=True)
        name, used, total = [x.strip() for x in out.splitlines()[0].split(",")]
        return name, f"{used} / {total} MB"
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None, None


def parse_request(line):
    """Returns (history, think, web, research, images, teacher, extras) or None."""
    think, web, research, history, images, teacher, extras = True, False, False, None, [], True, {}
    if line.startswith("{"):
        try:
            req = json.loads(line)
            history = [{"role": m["role"], "content": str(m["content"])}
                       for m in req.get("messages", [])
                       if m.get("role") in ("user", "assistant") and m.get("content")]
            # Sanitize any historical assistant hallucinations so old conversations in UI don't poison new turns
            for m in history:
                if m["role"] == "assistant":
                    m["content"] = sanitize_salivo_authorship(m["content"])
            think = bool(req.get("think", True))
            teacher = bool(req.get("teacher", True))
            images = [i for i in req.get("images", []) if isinstance(i, dict)][:4]
            research = bool(req.get("research"))
            web = bool(req.get("web")) or research
            if req.get("deep_debate"):
                extras["deep_debate"] = True
            if req.get("consistency"):
                extras["consistency"] = max(1, min(5, int(req["consistency"])))
            if req.get("best_of_n"):
                extras["best_of_n"] = max(1, min(5, int(req["best_of_n"])))
            perm = str(req.get("permission_level", "")).strip().lower()
            if perm in {"readonly", "safe", "full"}:
                extras["permission_level"] = perm
        except (ValueError, KeyError, TypeError, AttributeError):
            history = None
    if not history:
        if line.startswith("[SEARCH_WEB] "):
            line, web = line[len("[SEARCH_WEB] "):].strip(), True
        history = [{"role": "user", "content": line}]

    if history and history[-1]["role"] == "user":
        # Allow command override directly in user prompt: /teacher, /engineer, /direct, !teacher, !engineer
        user_msg = history[-1]["content"].strip()
        if re.match(r"^/(teacher\s*on|teacher)\b|^!teacher\b", user_msg, re.I):
            teacher = True
            cleaned = re.sub(r"^/(teacher\s*on|teacher)\s*|^!teacher\s*", "", user_msg, flags=re.I).strip()
            if cleaned:
                history[-1]["content"] = cleaned
        elif re.match(r"^/(teacher\s*off|engineer|direct|concise)\b|^!(engineer|direct|concise)\b", user_msg, re.I):
            teacher = False
            cleaned = re.sub(r"^/(teacher\s*off|engineer|direct|concise)\s*|^!(engineer|direct|concise)\s*", "", user_msg, flags=re.I).strip()
            if cleaned:
                history[-1]["content"] = cleaned
        return (history, think, web, research, images, teacher, extras)
    return None


def find_cieri_window():
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        target_hwnd = None

        def enum_cb(hwnd, lparam):
            nonlocal target_hwnd
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buff = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buff, length + 1)
                    title = buff.value
                    if "cieri" in title.lower():
                        target_hwnd = hwnd
                        return False
            return True

        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        user32.EnumWindows(EnumWindowsProc(enum_cb), 0)
        return target_hwnd
    except Exception:
        return None


def handle_window_command(action):
    try:
        import ctypes
        user32 = ctypes.windll.user32
        hwnd = find_cieri_window()
        if not hwnd:
            return {"ok": False, "error": "window_not_found", "maximized": False}

        if action == "MINIMIZE":
            user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
            return {"ok": True, "action": "minimized", "maximized": False}
        elif action == "MAXIMIZE":
            is_zoomed = bool(user32.IsZoomed(hwnd))
            if is_zoomed:
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                return {"ok": True, "action": "restored", "maximized": False}
            else:
                user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
                return {"ok": True, "action": "maximized", "maximized": True}
        elif action == "RESTORE":
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            return {"ok": True, "action": "restored", "maximized": False}
        elif action == "CLOSE":
            user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
            return {"ok": True, "action": "closing"}
        elif action == "STATE":
            is_zoomed = bool(user32.IsZoomed(hwnd))
            return {"ok": True, "maximized": is_zoomed, "desktop": True}
        return {"ok": False, "error": f"unknown_action_{action}"}
    except Exception as e:
        return {"ok": False, "error": str(e), "maximized": False}


def handle_client(conn):
    try:
        buffer = b""
        while b"\n" not in buffer:
            data = conn.recv(65536)
            if not data:
                break
            buffer += data
        line = buffer.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
        if not line or line.lower() in ("exit", "quit"):
            return

        if line == "STATUS":
            device, vram = gpu_status()
            info = json.dumps({
                "status": "online",
                "model": ACTIVE_META["model"],
                "parameters": ACTIVE_META["parameters"],
                "engine": "llama.cpp",
                "quant": ACTIVE_META["quant"],
                "lora": ACTIVE_META["lora"],
                "context": ACTIVE_META["context"],
                "permission_level": tools.get_permission_level(),
                "backend": "kiln",
                "device": device,
                "gpu_memory": vram,
                "uncensored": True,
                "port": PORT,
            })
            conn.sendall(f"STATUS:200\n{info}\n".encode("utf-8"))
            return

        if line == "MEMORY" or line.startswith("FORGET "):
            items = tools.load_memories()
            index = line[len("FORGET "):].strip()
            if index.isdigit() and int(index) < len(items):
                items.pop(int(index))
                tools.save_memories(items)
            conn.sendall(json.dumps(items).encode("utf-8"))
            return

        if line.startswith("WINDOW "):
            action = line[len("WINDOW "):].strip().upper()
            res = handle_window_command(action)
            conn.sendall(json.dumps(res).encode("utf-8"))
            return

        req = parse_request(line)
        if not req:
            return
        history, think, web, research, images, teacher, extras = req
        perm_override = extras.pop("permission_level", None)
        plain = not line.startswith("{")  # terminal clients get readable tool lines instead of UI markers
        with GEN_LOCK:
            prev_perm = os.environ.get("CIERI_PERMISSION_LEVEL")
            if perm_override:
                os.environ["CIERI_PERMISSION_LEVEL"] = perm_override
            replies = generate(history, think, research, web, images, teacher, **extras)
            try:
                for piece in replies:
                    if plain:
                        piece = re.sub(r"<tool_call>.*?</tool_call><tool_result>(.*?)</tool_result>", r"[tool] \1", piece, flags=re.S)
                        piece = re.sub(r"<note>(.*?)</note>", r"\n[\1]", piece, flags=re.S)
                    conn.sendall(sanitize_salivo_authorship(piece).encode("utf-8"))
            except OSError:
                pass  # client hung up (Stop button / closed tab)
            finally:
                replies.close()  # stops llama.cpp at the next token
                if perm_override:
                    if prev_perm is None:
                        os.environ.pop("CIERI_PERMISSION_LEVEL", None)
                    else:
                        os.environ["CIERI_PERMISSION_LEVEL"] = prev_perm
    except Exception as e:
        print(f"Error in handle_client: {e}")
    finally:
        try:
            conn.close()
        except OSError:
            pass


def main():
    load_model()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(5)
    print(f"[{ACTIVE_META['model']} Online] Listening on {HOST}:{PORT} ({ACTIVE_META['quant']}, {ACTIVE_META['context']} token memory)", flush=True)
    try:
        while True:
            try:
                conn, _ = server.accept()
                threading.Thread(target=handle_client, args=(conn,), daemon=True).start()
            except socket.error as se:
                print(f"[Engine] Accept warning: {se}", flush=True)
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    except BaseException as e:
        import traceback
        with open("engine_crash.log", "a", encoding="utf-8") as f:
            f.write(f"\n--- MAIN CRASH AT {time.ctime()} ---\n")
            traceback.print_exc(file=f)
    finally:
        server.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        import traceback
        with open("engine_crash.log", "a", encoding="utf-8") as f:
            f.write(f"\n--- ENTRY CRASH AT {time.ctime()} ---\n")
            traceback.print_exc(file=f)
        raise
