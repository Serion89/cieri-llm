"""Cieri neural engine on llama.cpp (GPU), port 4242: Qwen2.5-Coder-7B IQ4_XS + the Salivo LoRA when present,
else the fine-tuned Cieri-1.5B GGUF.

Protocol: the client sends one line, either JSON {"messages": [...], "think": bool, "web": bool, "research": bool}
or plain text (CLI clients), or "STATUS". The reply streams back as raw UTF-8 text and the connection closes
when it is done. Closing the connection early (the Stop button) halts generation. HTTP requests are refused,
so a web page cannot drive the engine directly.

Salivo code the user asked for is verified, not just generated: sf check, then (for a program with main) a
Kiln build and a sandboxed run (cieri/sandbox.py). Compiler and runtime failures go back to the model with
stdlib-aware hints for up to MAX_SALIVO_FIXES repair rounds.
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
AUTO_RUN = os.environ.get("CIERI_AUTO_RUN", "1").strip().lower() not in {"0", "false", "no", "off"}  # run verified programs
MAX_REQUEST_BYTES = 16 * 1024 * 1024  # one request line (history + up to 4 images)
GEN_CFG = json.loads((MODEL_DIR / "generation_config.json").read_text(encoding="utf-8"))
EOS_IDS = GEN_CFG["eos_token_id"] if isinstance(GEN_CFG["eos_token_id"], list) else [GEN_CFG["eos_token_id"]]
# Lower temperature keeps the model precise; optimal top_k/top_p ensures fast GPU tensor execution
SAMPLING = dict(temperature=0.35, top_k=GEN_CFG.get("top_k", 20), top_p=GEN_CFG.get("top_p", 0.85),
                repeat_penalty=max(1.12, float(GEN_CFG.get("repetition_penalty", 1.1))))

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
    "You are Cieri, a sharp, warm, and genuinely interactive AI tutor, systems engineer, and reasoning partner. "
    "Talk naturally like a smart mentor working alongside the user—not a code-dumping script.\n"
    "- Continuity: Remember what YOU wrote in earlier turns. When the user asks follow-ups like 'what is this?', "
    "'explain that', 'why?', or 'how does it work?', directly explain your own previous message in plain English—"
    "never say 'the code you provided' when you wrote it, and never copy-paste the code block verbatim.\n"
    "- Teaching & questions: Lead with clear intuition, explain code examples line by line, never reply with ONLY a code block, "
    "and close with one brief, natural next-step suggestion or question so the conversation keeps moving.\n"
    "- Casual chat: For greetings or small talk, reply warmly and concisely without dumping code. "
    "If a message is tiny or ambiguous (like '?'), ask in one short sentence what they'd like help with.\n"
    "- Formatting & honesty: Wrap all code in fenced blocks (e.g. ```salivo ... ```) using plain ASCII `->` (never Unicode `→`). "
    "Understand casual shorthand/typos cleanly (e.g. 'wap' = write a program, 'n' = and). "
    "Never invent facts, search results, download links, or GitHub URLs.\n"
    "- Thinking: Keep <think>...</think> brief (a few concise lines). NEVER write code or the final answer inside <think>—"
    "always write your full explanation and any code AFTER </think>."
)

TEACHER_NOTE = (
    "\nTeacher mode is ON: teach interactively from first principles. Start with the plain-English mental model, "
    "show a small concrete example in a fenced code block (with ASCII `->`), explain the key lines clearly right below it, "
    "point out one useful tip or common mistake, and end with a short follow-up prompt (e.g. offering the next concept or a quick try-it exercise)."
)

FOLLOWUP_NOTE = (
    "\nFollow-up turn: The user is asking about your immediately preceding message in this conversation "
    "(ignore minor trailing typos like `?>` or `??`). Answer their question directly in plain English—"
    "break down what you just showed instead of repeating the whole code block verbatim, never talk as if the user pasted it, "
    "and do not ask them to clarify what they mean."
)

# Concise Salivo language notes (NO verbatim Hello World block to prevent lazy copy-paste loops)
SALIVO_BRIEF = """
Salivo language notes (follow accurately; do NOT copy-paste this list verbatim):
- Salivo is a standalone systems programming language with its own standard library (`salivo.std.*`).
- Files start with a module header like `module app.main;`.
- One stream import per module naming the type and every symbol you call (NEVER write `import` before `><`): `><salivo.std.core::{outln};`.
- Entry point: `pub func main() -> int { ... return 0; }`.
- Variables and loops (NO `var`, NO `:=`, NO `for x in range(...)`): use `let mut i = 0; while (i < n) { ... i = i + 1; }` or `int i = 0; while (i < n) { ... i = i + 1; }`.
- Structs use C-style fields (`pub struct Point { int x; int y; }`, instances `Point { x: 1, y: 2 }`) and PascalCase names with NO underscores. Enums: `pub enum Mode { Fast, Slow }` (no `;` after the closing brace of any enum/struct/trait/impl), used as `Mode::Fast`.
- Dynamic vectors live in `salivo.std.collections` — ALWAYS import `Vec` AND every helper you call together: `><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};`. Declare them typed: `let mut v: Vec<int> = vecNew();`. Important: `push` takes `Vec` by value and RETURNS the updated `Vec`, so always write `v = push(v, 10);` (never `push(&mut v, 10);`). Read elements into a typed binding: `let x: int = get(v, i);` (an untyped `let x = get(v, i);` passes sf check but does not build).
- Math helpers like `abs` live in `salivo.std.math` (`><salivo.std.math::{abs};`), not `core`.
- String interpolation uses `$"Total: {count:str}"` (only simple variable names inside `{}`; assign expressions to a variable first). `outln` prints strings.
- Cleanup uses `impl Drop for T { func drop(self) { ... } }`. Errors use postfix `?` on `Result`/`Option`.
- Always wrap Salivo code in fenced ```salivo ... ``` blocks.
- Kiln backend CLI: `SALIVO_BACKEND=kiln sf build app.sal` or `sf run app.sal`. Do not mention GitHub pages, download links, or install steps unless asked.
- Never output markdown links or invent documentation URLs (there is no `salivolang.org` website). Only include URLs copied verbatim from live web search results.
"""

SALIVO_CODE_RULES = (
    "\nWhen writing runnable Salivo code: output a complete, compile-ready program in a fenced ```salivo ... ``` block "
    "with all requested functions/methods fully implemented (never empty stubs) and a working `pub func main() -> int` test. "
    "Import every stdlib type and function you use (for example `><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};` — "
    "omitting `Vec`, `get`, or `veclen` causes a `Type mismatch: expected 'Vec<T>'` error). Do NOT import unused symbols like `array`. "
    "NO `++` or `--` operators (write `i = i + 1;` or `i += 1;`). "
    "Declare every reassigned variable or loop counter as `let mut` (e.g. `let mut i = 0; let mut sum = 0;`), "
    "and prefer `while` loops (`let mut i = 0; while (i < n) { ... i = i + 1; }`) over `for (let i = ...)` loops. "
    "Assign `v = push(v, x);`, print integers with `let val: int = get(v, i); outln($\"{val:str}\");` (always type a `get` binding), "
    "use no `for ... in`, no `&mut`, no `var`, no `:=`, "
    "and follow the code with a brief, clear explanation of how it works."
)

# Backwards-compatible alias for any external callers importing SALIVO_REFERENCE
SALIVO_REFERENCE = SALIVO_BRIEF + SALIVO_CODE_RULES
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
End with a short Sources list using only the actual URLs returned above (never output placeholder text or invent URLs).
"""
# Explicit web-search phrasing only — never match bare "search" in CS terms like "binary search" or "search tree"
ALGO_SEARCH_HINT = re.compile(
    r"\b(binary|linear|interpolation|exponential|jump|ternary|depth[- ]?first|breadth[- ]?first|bfs|dfs|a\*|grid|tree|graph|"
    r"string|substring|pattern|regex|beam|tabu|hash|array|list|vec(?:tor)?|sorted|heuristic|uniform[- ]?cost)\s+search\b"
    r"|\bsearch\s+(tree|algorithm|in\s+(an?|the)\s+(array|list|vec(?:tor)?|graph|tree|string|matrix|sorted))\b", re.I)
SEARCH_COMMAND = re.compile(
    r"\b(search\s+(the\s+)?(web|internet|online)(\s+for)?|search\s+for\b|web\s+search|"
    r"look\s+(it\s+|this\s+|that\s+)?up(\s+online)?|google\b|find\s+(it\s+)?online|check\s+online|"
    r"browse(\s+the\s+web)?|on\s+the\s+(web|internet))\b", re.I)


def is_web_search_command(request):
    """True only when the user actually asked to search the internet, not for CS algorithms like 'binary search'."""
    if not SEARCH_COMMAND.search(request):
        return False
    # If the only 'search' phrase is an algorithm name and there's no explicit web/online/google cue, skip web search
    if ALGO_SEARCH_HINT.search(request) and not re.search(r"\b(web|internet|online|google|browse|look\s+up)\b", request, re.I):
        return False
    return True


def is_web_search_ok(result: str) -> bool:
    """True when web_search returned actual results instead of an HTTP/network error or empty message."""
    if not result:
        return False
    head = result.lstrip().lower()
    return not (head.startswith("web search failed:") or head.startswith("no search results found"))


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
    """The request stripped of search-command and filler phrasing (including common typos like 'soruces')."""
    q = SEARCH_COMMAND.sub(" ", request)
    q = re.sub(
        r"\b(please|can you|could you|and tell me|tell me|give me|show me|find|online|extract|summarize|summari[sz]e|"
        r"information|info|details|about|and\s+(?:sources?|soruces?|links?|urls?|refs?|references?)|"
        r"with\s+(?:sources?|soruces?|links?|urls?)|sources?|soruces?|links?|urls?)\b",
        " ", q, flags=re.I,
    )
    q = re.sub(r"\bfor\b", " ", q, count=1, flags=re.I) if q.lstrip().lower().startswith("for ") else q
    return " ".join(q.split()).strip(" ?.!,:") or request


URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
MODEL_TOOLS = [tools.TOOLS[name][1] for name in ("calculator", "current_time", "web_search", "remember", "check_salivo")]
AGENT_TOOLS = [tools.TOOLS[name][1] for name in ("repo_map", "list_files", "read_file", "search_code", "patch_file", "write_file", "run_salivo", "git_command", "run_shell")]
MEDIA_TOOLS = [tools.TOOLS[name][1] for name in ("generate_pdf", "render_html_image", "render_animation_or_video")]
MEDIA_HINT = re.compile(r"\b(pdf|export pdf|generate pdf|create pdf|render image|png|animation|animated|gif|clip|video|mp4|movie)\b", re.I)
PATCH_HINT = re.compile(
    r"\b(patch|edit|modify|update|replace in|list files|repo map|read file|inspect|search code|find in repo|run salivo|execute salivo|"
    r"create (a |the |new )?file|write (a |the |new |to )?file|new file|save (it |this )?(to|as)|"
    r"git\b|commit|branch|diff|status|terminal|shell|run command|execute command)\b"
    r"[^\n]{0,60}(\.(sal|py|js|mjs|ts|json|css|html|rs|md)\b|workspace|repo|project|file|salivo|status|diff|log|commit|branch|command|shell|terminal)?", re.I)
MAX_TOOL_STEPS = 5
# Tools are offered only when a message plausibly needs one: with tools always in the prompt, the 1.5B model
# invents fake tool calls for ordinary questions (scripts/eval_cieri.py "no-code" case)
TOOL_HINT = re.compile(
    r"\d\s*[-+*/x^%]\s*\d|https?://|\b(calculate|compute|how (much|many)|percent(age)?|sum of|average|sqrt|square root|"
    r"time|date|today|tomorrow|yesterday|what day|what year|remember|don'?t forget|keep in mind|"
    r"web search|search (the )?(web|internet|online)|look ?up|google|latest|news|current(ly)?|recent(ly)?|"
    r"who (is|was|won)|population|price|weather|wikipedia|"
    r"internet|online|website|find out|sources?|article|happened|score|stock|when (did|was|is)|check salivo|verify code)\b", re.I)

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


# Requests that explicitly ask to write/build/fix code (includes CS shorthand like "wap" = write a program)
WRITE_CODE_HINT = re.compile(
    r"\bwap\b|\bwrite\s+a\s+prog(ram)?\b"
    r"|\b(write|create|build|implement|generate|fix|debug|refactor|convert|port|code for)\b[^.?!\n]{0,60}"
    r"\b(code|program|function|func|struct|enum|trait|server|client|script|module|class|parser|api|app|loop|example|snippet|salivo|array|list|vec|sort|search|tree|graph|stack|queue|heap|hash|algo(rithm)?)\b"
    r"|\b(complete|runnable|working)\s+salivo\b", re.I)

TEACH_HINT = re.compile(
    r"\b(teach|learn|explain|walk (me )?through|guide|tutorial|intro(duction)?|overview|basics?|from scratch|from start|from basic|"
    r"beginner|what is|what does|what are|how does|how do|why does|why is|difference between|line by line|break (it|that|this) down|"
    r"help me understand|show me how)\b", re.I)

FOLLOWUP_HINT = re.compile(
    r"^\W*(what is (this|that|it)|what'?s (this|that|it)|what does (this|that|it) do|explain( (this|that|it))?|"
    r"how does (this|that|it) work|why|why not|break (this|that|it) down|line by line|elaborate|more detail|"
    r"tell me more|continue|go on|next|what next|and then|keep going)\W*$", re.I)

# Requests that ask for code: they get the reference above, and reasoning in auto-think mode
CODE_HINT = re.compile(
    r"```|><|\.sal\b|\bin salivo\b|\bwap\b|\bwrite\s+a\s+prog(ram)?\b"
    r"|\b(binary|linear|depth[- ]?first|breadth[- ]?first)\s+search\b|\bsort\s+(an?|the)\s+(array|list|vec(?:tor)?)\b"
    r"|\b(write|create|build|implement|generate|make|fix|debug|refactor|convert|port|show me|code for)\b[^.?!\n]{0,60}"
    r"\b(code|program|function|func|struct|enum|trait|server|client|script|module|class|parser|api|app|loop|example|snippet|salivo|array|list|vec|sort|search|tree|graph|stack|queue|heap|hash|algo(rithm)?)\b"
    r"|\bsalivo\b[^.?!\n]{0,40}\b(trait|drop|import|syntax|example|struct|enum|types?|stdlib|std|function|program|code)\b", re.I)

# Requests that mention Salivo: always include Salivo reference and laws
SALIVO_HINT = re.compile(r"\b(salivo|\.sal\b|><)\b", re.I)


OTHER_LANG_HINT = re.compile(
    r"\b(python|py|java|javascript|js|typescript|ts|golang|rust|ruby|php|kotlin|swift|csharp|bash|shell|sql|html|css|in go|in c)\b|\b(c\+\+|c#|cpp)(?!\w)", re.I)


def salivo_in_context(request, history):
    """True if the latest request or recent turns involve Salivo (unless another language is explicitly requested)."""
    if SALIVO_HINT.search(request):
        return True
    if OTHER_LANG_HINT.search(request):
        return False
    if CODE_HINT.search(request):
        return True
    if history and len(history) > 1:
        return any(SALIVO_HINT.search(m.get("content", "")) for m in history[-5:-1])
    return False


def is_followup(request, history):
    """True if the user is sending a short follow-up referring to the previous assistant message."""
    if not history or len(history) < 2:
        return False
    if FOLLOWUP_HINT.match(request.strip()):
        return True
    stripped = request.strip()
    return len(stripped) <= 40 and stripped.endswith("?") and bool(re.search(r"\b(this|that|it|those|these)\b", stripped, re.I))


def sampling_for(request, history, overrides):
    """Task-adaptive sampling: crisp for math/code, natural and non-repetitive for teaching and conversation."""
    merged = dict(SAMPLING)
    has_prev_asst = any(m.get("role") == "assistant" and str(m.get("content", "")).strip() for m in history[:-1])
    writing_code = bool(WRITE_CODE_HINT.search(request)) and not bool(TEACH_HINT.search(request))
    if "temperature" not in overrides:
        if LOGIC_MATH_HINT.search(request) and not TEACH_HINT.search(request):
            merged["temperature"] = 0.0
        elif writing_code:
            merged["temperature"] = 0.25
        else:
            merged["temperature"] = 0.55 if has_prev_asst else 0.5
    if has_prev_asst and not writing_code and "presence_penalty" not in overrides:
        merged["presence_penalty"] = 0.3
    merged.update(overrides)
    return merged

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
    r"\bsalivo\b[^\n.?!]{0,40}\b(made|created|developed|built|owned|written|backed|sponsored|affiliated|from|by)\b[^\n.?!]{0,20}\b(facebook|meta|google|openai|microsoft)\b|"
    r"\b(is|was)\s+(it|salivo)\s+(?:made|created|developed|built|owned|from|by|at|part\s+of)\s+(?:by\s+)?(facebook|meta|google|openai|microsoft)\b|"
    r"\bwho\s+(told|said\s+to)\s+you\s+(that|about\s+facebook|about\s+salivo)\b|"
    r"\bwhy\s+(did\s+you\s+say|say)\s+(facebook|that)\b|"
    r"^\s*(facebook(\s*ai)?|meta(\s*ai)?)\??\s*$",
    re.I
)


TRUSTED_REPO_URLS = (
    "https://github.com/Serion89/cieri-llm",
    "https://huggingface.co/serion78/cieri-7b-salivo",
)
FAKE_SALIVO_URL_RE = re.compile(
    r"^https?://(?:[\w-]+\.)*(?:salivolang|salivo-lang|salivo)\.(?:org|dev|io|net|com|ai|xyz)\b"
    r"|^https?://github\.com/salivo(?:[-_][\w-]+)?(?:/|$)",
    re.I,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_SPECIAL_TAG_OPEN_RE = re.compile(r"<(think|tool_call|tool_result|note)>")


def _normalize_url(url: str) -> str:
    return url.rstrip(".,;:!?)/").lower()


def _url_allowed(url: str, allowed_urls: set[str], strict_salivo: bool = False) -> bool:
    norm = _normalize_url(url)
    if norm in allowed_urls:
        return True
    if any(norm == t.lower() or norm.startswith(t.lower() + "/") for t in TRUSTED_REPO_URLS):
        return True
    if FAKE_SALIVO_URL_RE.match(url):
        return False
    if strict_salivo:
        return False
    return True


def sanitize_links_text(text: str, allowed_urls: set[str], strict_salivo: bool = False) -> str:
    """Defang hallucinated markdown/bare URLs in prose (e.g. fake salivolang.org docs links)."""
    if not text or ("http" not in text):
        return text

    def _repl_md(m):
        label, url = m.group(1), m.group(2)
        return m.group(0) if _url_allowed(url, allowed_urls, strict_salivo) else label

    out = _MD_LINK_RE.sub(_repl_md, text)
    # Remove remaining disallowed bare URLs (avoid touching URLs already kept inside `](url)`)
    def _repl_bare(m):
        url = m.group(0)
        start = m.start()
        if start >= 2 and out[start - 2 : start] == "](":
            return url
        return url if _url_allowed(url, allowed_urls, strict_salivo) else ""

    out = _BARE_URL_RE.sub(_repl_bare, out)
    # Clean up awkward spacing left when a bare URL is dropped
    return re.sub(r"[ \t]{2,}", " ", out)


class StreamLinkFilter:
    """Streaming sanitizer that defangs hallucinated links in prose while leaving code blocks,
    <think>/<tool_call>/<tool_result>/<note> blocks, user URLs, and real web-search URLs untouched."""

    def __init__(self, history, strict_salivo: bool = False):
        self.strict_salivo = strict_salivo
        self.allowed_urls = set()
        for m in history:
            if m.get("role") == "user":
                for u in _BARE_URL_RE.findall(str(m.get("content", ""))):
                    self.allowed_urls.add(_normalize_url(u))
        self.buf = ""
        self.tool_buf = ""
        self.in_code = False
        self.in_tag = None  # "think" | "tool_call" | "tool_result" | "note"

    def _record_tool_urls(self, text: str):
        for u in _BARE_URL_RE.findall(text):
            self.allowed_urls.add(_normalize_url(u))

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)

    def _drain(self, final: bool) -> str:
        out = []
        while self.buf:
            if self.in_tag:
                close_tok = f"</{self.in_tag}>"
                idx = self.buf.find(close_tok)
                if idx == -1:
                    if not final:
                        keep = len(close_tok) - 1
                        if len(self.buf) > keep:
                            piece = self.buf[:-keep]
                            if self.in_tag == "tool_result":
                                self.tool_buf += piece
                            out.append(piece)
                            self.buf = self.buf[-keep:]
                        break
                    else:
                        if self.in_tag == "tool_result":
                            self.tool_buf += self.buf
                            self._record_tool_urls(self.tool_buf)
                            self.tool_buf = ""
                        out.append(self.buf)
                        self.buf = ""
                        break
                end = idx + len(close_tok)
                piece = self.buf[:end]
                if self.in_tag == "tool_result":
                    self.tool_buf += piece
                    self._record_tool_urls(self.tool_buf)
                    self.tool_buf = ""
                out.append(piece)
                self.buf = self.buf[end:]
                self.in_tag = None
                continue

            if self.in_code:
                idx = self.buf.find("```")
                if idx == -1:
                    if not final:
                        keep = 2
                        if len(self.buf) > keep:
                            out.append(self.buf[:-keep])
                            self.buf = self.buf[-keep:]
                        break
                    out.append(self.buf)
                    self.buf = ""
                    break
                end = idx + 3
                out.append(self.buf[:end])
                self.buf = self.buf[end:]
                self.in_code = False
                continue

            # Prose mode: locate earliest special transition (``` or <think>/<tool_call>/<tool_result>/<note>)
            fence_idx = self.buf.find("```")
            tag_m = _SPECIAL_TAG_OPEN_RE.search(self.buf)
            tag_idx = tag_m.start() if tag_m else -1
            cut = -1
            kind = None
            if fence_idx != -1 and (tag_idx == -1 or fence_idx < tag_idx):
                cut, kind = fence_idx, "code"
            elif tag_idx != -1:
                cut, kind = tag_idx, "tag"

            if cut != -1:
                seg = self.buf[:cut]
                out.append(sanitize_links_text(seg, self.allowed_urls, self.strict_salivo))
                if kind == "code":
                    out.append("```")
                    self.buf = self.buf[cut + 3 :]
                    self.in_code = True
                else:
                    tag_name = tag_m.group(1)
                    out.append(tag_m.group(0))
                    self.buf = self.buf[tag_m.end() :]
                    self.in_tag = tag_name
                continue

            if final:
                out.append(sanitize_links_text(self.buf, self.allowed_urls, self.strict_salivo))
                self.buf = ""
                break

            # Hold back only incomplete trailing syntax markers (`[label](http...`, bare `http...`, partial `</`/`<t`/` ``` `)
            hold = len(self.buf)
            # 1. Partial code fence or special tag start at end
            tail_bt = re.search(r"`{1,2}$", self.buf)
            if tail_bt:
                hold = min(hold, tail_bt.start())
            tail_lt = re.search(r"<[a-z_]{0,11}$", self.buf)
            if tail_lt:
                hold = min(hold, tail_lt.start())
            # 2. Potential markdown link `[label](url)` on the current line
            last_lb = self.buf.rfind("[")
            if last_lb != -1 and "\n" not in self.buf[last_lb:] and len(self.buf) - last_lb < 280:
                tail = self.buf[last_lb:]
                if "]" not in tail:
                    hold = min(hold, last_lb)
                elif re.match(r"\[[^\]]+\]\($", tail) or re.match(r"\[[^\]]+\]\(h[^\s)]*$", tail):
                    hold = min(hold, last_lb)
                elif re.match(r"\[[^\]]+\]$", tail):
                    hold = min(hold, last_lb)
            # 3. Partial bare `http...` URL at end
            url_start = max(self.buf.rfind("http://"), self.buf.rfind("https://"))
            if url_start != -1 and not re.search(r"[\s<>\"')\]]", self.buf[url_start:]) and len(self.buf) - url_start < 220:
                hold = min(hold, url_start)
            else:
                partial_http = re.search(r"\b(h|ht|htt|http|https|https:|https:/)$", self.buf)
                if partial_http:
                    hold = min(hold, partial_http.start())

            if hold > 0:
                out.append(sanitize_links_text(self.buf[:hold], self.allowed_urls, self.strict_salivo))
                self.buf = self.buf[hold:]
            break
        return "".join(out)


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
    "lora_scale": None,
    "context": N_CTX,
}


def load_model():
    global llm
    default_7b = MODEL_DIR / "7b" / "Qwen2.5-Coder-7B-Instruct-IQ4_XS.gguf"
    default_7b_lora_v3 = MODEL_DIR / "7b" / "cieri-salivo-7b-lora-v3.gguf"
    default_7b_lora_v2 = MODEL_DIR / "7b" / "cieri-salivo-7b-lora-v2.gguf"
    default_7b_lora_v1 = MODEL_DIR / "7b" / "cieri-salivo-7b-lora.gguf"
    default_7b_lora = (
        default_7b_lora_v3 if default_7b_lora_v3.exists()
        else (default_7b_lora_v2 if default_7b_lora_v2.exists() else default_7b_lora_v1)
    )
    override_path = os.environ.get("CIERI_MODEL_PATH", "").strip()
    lora_env = os.environ.get("CIERI_LORA_PATH", "").strip()
    disable_lora = lora_env.lower() in {"none", "off", "0", "false"}
    if override_path:
        path = Path(override_path)
        if not path.exists():
            raise FileNotFoundError(f"CIERI_MODEL_PATH not found: {path}")
        lora_path = None if disable_lora else (lora_env or None)
    elif default_7b.exists():
        path = default_7b
        lora_path = None if disable_lora else (lora_env or (str(default_7b_lora) if default_7b_lora.exists() else None))
    else:
        path = gguf_path(QUANT)
        weights_mtime = max(f.stat().st_mtime for f in MODEL_DIR.glob("*.safetensors"))  # sharded saves too
        if not path.exists() or path.stat().st_mtime < weights_mtime:
            print("[Cieri] GGUF missing or older than the trained weights: exporting (one-time, ~1 minute)...")
            export(QUANT)
        lora_path = None if disable_lora else (lora_env or None)

    print(f"[Cieri] Loading {path.name} onto the GPU (FlashAttention + optimized batching)...")
    n_threads = min(8, os.cpu_count() or 4)
    is_large = path.stat().st_size > 2_500_000_000
    n_ctx = int(os.environ.get("CIERI_CTX", str(N_CTX)))
    if lora_path and not Path(lora_path).exists():
        raise FileNotFoundError(f"CIERI_LORA_PATH not found: {lora_path}")
    # v3 was trained on the exact serving prompt (full scale=1.0 works cleanly); v1/v2 need lighter scale (0.4)
    raw_scale = os.environ.get("CIERI_LORA_SCALE", "").strip()
    if raw_scale:
        lora_scale = float(raw_scale)
    elif lora_path and "v3" in Path(lora_path).name.lower():
        lora_scale = 1.0
    else:
        lora_scale = 0.4 if is_large else 1.0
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
        llama_kwargs["lora_scale"] = lora_scale
        print(f"[Cieri] Applying live LoRA adapter: {lora_path} (scale={lora_scale})")
    llm = Llama(**llama_kwargs)
    TOOL_TAG_IDS.update(tokens("<tool_call>") + tokens("</tool_call>"))
    ACTIVE_META.update({
        "model": "Cieri 7B + Salivo LoRA" if (is_large and lora_path) else ("Qwen2.5-Coder 7B" if is_large else "Cieri 1.5B"),
        "parameters": "7.6 Billion" if is_large else "1.54 Billion",
        "quant": "IQ4_XS" if "iq4_xs" in path.name.lower() else ("Q4_K_M" if "q4_k_m" in path.name.lower() else QUANT.upper()),
        "lora": Path(lora_path).name if lora_path else None,
        "lora_scale": lora_scale if lora_path else None,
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
    """Brief, targeted opening that keeps thinking concise and prevents code/answers from leaking inside <think>."""
    if WRITE_CODE_HINT.search(message):
        return "<think>\nTask breakdown (brief plan only, no code blocks here):\n"
    return "<think>\n"


def est_tokens(text: str) -> int:
    """Fast token estimate (~4 chars/token) for /compact savings reporting."""
    return max(1, (len(text) + 3) // 4)


def compact_conversation(history, focus: str = "", overrides=None):
    """Summarize earlier conversation turns into a crisp, lossless memory block for /compact."""
    if not history:
        return "Nothing to compact yet.", 0, 0
    transcript_parts = []
    for m in history:
        role = "User" if m.get("role") == "user" else "Cieri"
        content = str(m.get("content", "")).strip()
        if len(content) > 6000:
            content = content[:4500] + "\n...[truncated]...\n" + content[-1000:]
        transcript_parts.append(f"{role}: {content}")
    transcript = "\n\n".join(transcript_parts)
    before_chars = sum(len(str(m.get("content", ""))) for m in history)
    focus_line = f"\nExtra focus requested by user: {focus.strip()}\n" if focus and focus.strip() else ""
    compact_prompt = (
        "Compress the conversation below into a concise, accurate memory summary so future turns can continue seamlessly. "
        "Keep: (1) user goals & preferences, (2) key facts/decisions/numbers, (3) exact code identifiers, signatures, or errors still relevant, "
        "(4) current open question or next step. Drop greetings, repetition, and filler. Use short bullet points."
        f"{focus_line}\n\nConversation:\n{transcript}"
    )
    sys_msg = "You are a precise technical note-taker. Output only the compact bullet summary—no intro or outro."
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": compact_prompt}]
    txt = TEMPLATE.render(messages=msgs, tools=None, add_generation_prompt=True)
    ctx_limit = ACTIVE_META.get("context") or N_CTX
    ids = tokens(txt + NO_THINK_PREFILL)[-(ctx_limit - 1024):]
    comp_overrides = {"temperature": 0.15, "repeat_penalty": 1.08, **(overrides or {})}
    stream = llm.create_completion(
        ids, max_tokens=768, stream=False,
        logits_processor=LogitsProcessorList([AnswerGuard(len(ids), False)]),
        **{**SAMPLING, **comp_overrides},
    )
    summary = stream["choices"][0]["text"].split("</think>")[-1].strip()
    return summary, before_chars, len(summary)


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
    is_salivo_ctx = salivo_in_context(request, history)
    is_writing_code = bool(WRITE_CODE_HINT.search(request))
    is_teaching = bool(TEACH_HINT.search(request))
    has_prev_asst = any(m.get("role") == "assistant" and str(m.get("content", "")).strip() for m in history[:-1])
    explicit_teach = bool(re.search(r"\b(teach me|i said teach|show me how|walk me through|from scratch|from start|from basic|first lesson|tutorial)\b", request, re.I))
    followup = is_followup(request, history)
    # On 7B (with or without LoRA), use the interactive tutor prompt so conversations stay natural and responsive
    if ACTIVE_META.get("parameters") == "7.6 Billion" or ACTIVE_META.get("lora"):
        base_prompt = COMPACT_CHAT_PROMPT
        if (teacher and (is_teaching or is_salivo_ctx or is_writing_code) and not followup) or (explicit_teach and not followup):
            base_prompt += TEACHER_NOTE
        if explicit_teach and not followup:
            base_prompt += (
                "\nTeach RIGHT NOW: Do NOT give a marketing overview or repeat what Salivo is. "
                "Jump straight into Lesson 1 with one short, complete fenced code example in the requested language, "
                "explain its key lines clearly right below it, and end with one quick next-step prompt."
            )
        if followup:
            base_prompt += FOLLOWUP_NOTE
        elif has_prev_asst:
            base_prompt += (
                "\nConversation progression: Do NOT repeat or paraphrase your previous reply or re-introduce the topic. "
                "Move directly forward and answer the user's new request with concrete, fresh content."
            )
    else:
        base_prompt = (CIERI_SYSTEM_PROMPT if teacher else CIERI_ENGINEER_PROMPT) + (FOLLOWUP_NOTE if followup else "")
    salivo_ref = (SALIVO_BRIEF + (SALIVO_CODE_RULES if is_writing_code else "")) if is_salivo_ctx else ""
    stdlib_ctx = ("\n" + stdlib_rag.retrieve_stdlib_context(request)) if (is_salivo_ctx and not followup) else ""
    shorthand_note = ""
    if re.search(r"\bwap\b", request, re.I) or re.search(r"\s+n\s+(binary|linear|search|sort|find|print|check|reverse|merge|insert|delete)\b", request, re.I):
        shorthand_note = "\nUser shorthand note: 'wap' means 'write a program', and 'n' means 'and' (e.g. 'sort an array n binary search' = sort an array AND perform binary search)."
    # When a calculator tool result is already attached, tell the model to state the exact result directly
    calc_note = (
        "\nA calculator tool already computed the exact answer below. State that exact number clearly in one short sentence—do not say 'Great job!' or praise the user."
        if any(m.get("role") == "tool" and m.get("content", "").strip() for m in history[-2:])
        and not web and math_expression(request) else ""
    )
    system = (base_prompt + (RESEARCH_NOTE if research else "") + memory_note()
              + (TOOL_NOTE if with_tools else "") + (WEB_NOTE if web else "")
              + calc_note + shorthand_note
              + salivo_ref
              + stdlib_ctx
              + (VISUAL_REFERENCE if VISUAL_HINT.search(request) else ""))
    think = not prefill.startswith(NO_THINK_PREFILL)
    ctx_limit = ACTIVE_META.get("context") or N_CTX
    budget = ctx_limit - MAX_NEW_TOKENS[think]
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


DECL_SEMI = re.compile(r"^\s*(pub\s+)?(enum|struct|trait)\b.*\}\s*;\s*$")
ARM_ARROW = re.compile(r"^(\s*(?:[\w:.]+(?:\s*\([^)]*\))?|\d+|_|\"[^\"]*\")\s*)->")  # `Mode::Fast ->`, `0 ->`, `_ ->`


def autofix_salivo(code: str, error_msg: str) -> tuple[str, list[str]]:
    """Apply strictly mechanical fixes reported verbatim by the Salivo compiler (`let mut`, `++`/`--`)."""
    lines = code.splitlines()
    applied = []
    # 1. `'x' is reassigned here but declared immutable: declare it 'let mut x' (declared on line N)`
    mut_targets = set()
    for m in re.finditer(r"'(\w+)' is reassigned here but declared immutable: declare it 'let mut \1'\s*\(declared on line (\d+)\)", error_msg):
        mut_targets.add((int(m.group(2)), m.group(1)))
    for lno, var in sorted(mut_targets):
        if 1 <= lno <= len(lines):
            orig = lines[lno - 1]
            # Only match `let <var>` when `mut` is not already present
            updated = re.sub(rf"\blet\s+(?!mut\b){re.escape(var)}\b", f"let mut {var}", orig, count=1)
            if updated != orig:
                lines[lno - 1] = updated
                applied.append(f"line {lno}: `let {var}` → `let mut {var}`")
    # 2. `'++' is not supported` / `'--' is not supported`
    for m in re.finditer(r"Line\s+(\d+)[^\n]*'([+-]{2})' is not supported", error_msg):
        lno, op = int(m.group(1)), m.group(2)
        if 1 <= lno <= len(lines):
            orig = lines[lno - 1]
            repl = "+= 1" if op == "++" else "-= 1"
            updated = re.sub(rf"(\w+)\s*{re.escape(op)}", rf"\1 {repl}", orig)
            if updated != orig:
                lines[lno - 1] = updated
                applied.append(f"line {lno}: `{op}` → `{repl}`")
    # 3. A `;` after the closing brace of an enum/struct/trait declaration: "Expected expression, but found Semicolon"
    for m in re.finditer(r"Line\s+(\d+), Col \d+: UnexpectedToken \{[^}]*found: \"Semicolon\"", error_msg):
        lno = int(m.group(1))
        if 1 <= lno <= len(lines) and DECL_SEMI.match(lines[lno - 1]):
            lines[lno - 1] = re.sub(r"\}\s*;\s*$", "}", lines[lno - 1])
            applied.append(f"line {lno}: removed `;` after the declaration's `}}`")
    # 4. Match arms written `Pattern -> value` instead of `Pattern => value`: "Expected FatArrow, but found Arrow"
    if 'expected: "FatArrow", found: "Arrow"' in error_msg:
        for i, line in enumerate(lines):
            if ARM_ARROW.match(line) and "func " not in line:
                lines[i] = ARM_ARROW.sub(r"\1=>", line, count=1)
                applied.append(f"line {i + 1}: match arm `->` → `=>`")
    return "\n".join(lines), applied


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


MAIN_FN = re.compile(r"\bpub\s+func\s+main\s*\(")
VERIFIED = ("ok", "ok_unrun")


def verify_salivo(code):
    """(status, message, run_result). status: ok (checked and ran, exit 0) | ok_unrun (passes sf check, not run)
    | check (sf check failed) | run (failed to build or run in the sandbox) | blocked (sandbox policy)."""
    chk = tools.check_salivo(code)
    if "Sandbox Security Violation" in chk:
        return "blocked", chk, None
    if not chk.startswith("OK"):
        return "check", chk, None
    if not AUTO_RUN:
        return "ok_unrun", "auto-run is off (CIERI_AUTO_RUN=0)", None
    if not MAIN_FN.search(code):
        return "ok_unrun", "no `pub func main`", None
    run = tools.sandboxed_run_salivo(code)
    if run["status"] == "OK":
        return "ok", run["message"], run
    if run["status"] == "BLOCKED":
        return "ok_unrun", "it uses a capability the sandbox denies (network, registry, services, GPU or UI)", run
    if run["status"] == "UNAVAILABLE":
        return "ok_unrun", run["message"].splitlines()[0], run
    return "run", f"{run['status']}: {run['message']}", run


def verify_note(status, message, run=None):
    if status == "ok":
        out = " ".join((run or {}).get("stdout", "").split())
        shown = f"; output: {out[:160]}{'...' if len(out) > 160 else ''}" if out else ""
        return f"<note>Verified: passes sf check and ran in the sandbox (Kiln build, exit 0){shown}</note>"
    if status == "ok_unrun":
        return f"<note>Passes sf check; not run: {message}</note>"
    if status == "blocked":
        return "<note>Blocked by the sandbox policy: the code asked for prohibited hardware/system access</note>"
    return None


def compiler_hints(result):
    """Targeted repair hints: real stdlib names for unknown symbols, exact `let mut` line fixes, `++`/`--`."""
    hints = stdlib_rag.suggest_fixes(result)
    if "expected 'Vec<T>'" in result:
        hints.append("Import `Vec` AND every helper you call in the same line: `><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};`.")
    if "declared immutable" in result:
        exact_fixes = []
        for lm in re.finditer(r"Line\s+(\d+)[^\n]*declared immutable: declare it 'let mut (\w+)'[^\n]*\n\s*-->\s*([^\n]+)", result):
            lno, var, src_line = lm.group(1), lm.group(2), lm.group(3).strip()
            if re.search(rf"\blet\s+{re.escape(var)}\b", src_line):  # also inside `for (let x = ...)` headers
                fixed_line = re.sub(rf"\blet\s+{re.escape(var)}\b", f"let mut {var}", src_line)
                exact_fixes.append(f"Line {lno}: replace `{src_line}` with `{fixed_line}`")
        hints.append("Apply ALL of these exact line fixes:\n  " + "\n  ".join(exact_fixes) if exact_fixes else
                     "Change EVERY flagged `let x =` (including inside `for (let x = ...)` headers) to `let mut x =`. Check every line number listed above.")
    if 'expected: "FatArrow", found: "Arrow"' in result:
        hints.append("Match arms use `=>`, not `->`: `Mode::Fast => 1,`.")
    if 'found: "Semicolon"' in result:
        hints.append("No `;` after the closing `}` of an `enum`, `struct`, `trait` or `impl` block: write `pub enum Mode { Fast, Slow }`.")
    if "'++' is not supported" in result or "'--' is not supported" in result:
        hints.append("Salivo does NOT support `++` or `--`. Replace every `i++` with `i += 1` or `i = i + 1` (and `i--` with `i -= 1` or `i = i - 1`).")
    if not hints and ("no symbol" in result or "Undeclared" in result):
        hints.append("Remove non-existent symbols from imports and use exact Salivo stdlib names (`Vec, vecNew, push, get, set, veclen`).")
    if "panic:" in result:
        hints.append("The program panicked at run time: check divisions by zero, out-of-range indexes and unwraps of empty values.")
    if result.startswith("TIMEOUT"):
        hints.append("The program did not finish in time: check every loop advances its counter, and do not read input.")
    return hints


def repair_message(status, result, attempt, earlier):
    """The user turn that sends a failed verification back to the model."""
    if status == "blocked":
        return (f"The Salivo sandbox blocked that code:\n{result}\n"
                "Rewrite the program to be completely safe without direct hardware access, raw disk handles, or destructive system calls.")
    head = ("The program passed sf check but failed when built and run in the sandbox" if status == "run"
            else "The Salivo compiler rejected that code")
    hints = compiler_hints(result)
    hint_block = ("\nHint:\n- " + "\n- ".join(hints)) if hints else ""
    history = ("\nEarlier drafts failed with:\n- " + "\n- ".join(earlier)) if earlier else ""
    return (f"{head} (repair attempt {attempt}/{MAX_SALIVO_FIXES}):\n{result}{hint_block}{history}\n"
            "Analyze the root cause briefly, then reply with the corrected complete program.")


def first_error(result):
    lines = [l.strip() for l in result.splitlines() if l.strip() and not l.strip().startswith(("-->", "Compile errors", "Semantic Error"))]
    return (lines[0] if lines else result.strip())[:160]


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
            hold = len(text)
            if not (think and start < len("</think>")):  # while reasoning everything streams
                # possible tool calls are held back even with tools off: they are never shown as text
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
        ctx_limit = ACTIVE_META.get("context") or N_CTX
        return tokens(txt + "<think>\n")[-(ctx_limit - MAX_NEW_TOKENS[True]):]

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
        status, result, _ = verify_salivo(code)
        verdict = "verified" if status in VERIFIED else "FAILED verification"
        compile_note = f"\n\nDeterministic check of the draft (sf check, then Kiln build + sandboxed run) {verdict}:\n{result}"
        hints = compiler_hints(result) if status not in VERIFIED else []
        if hints:
            compile_note += "\nHints:\n- " + "\n- ".join(hints)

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
        status, result, run = verify_salivo(final_code)
        yield verify_note(status, result, run) or f"<note>Still fails verification: {first_error(result)}</note>"


def generate(history, think=True, research=False, web=False, images=(), teacher=True, **overrides):
    """Yields the reply as it is written: reasoning, tool steps, then the answer. Close it to stop early."""
    request = history[-1]["content"]
    compact_mode = bool(overrides.pop("compact", False))
    compact_focus = str(overrides.pop("compact_focus", "") or "").strip()
    if compact_mode or (history[-1]["role"] == "user" and re.match(r"^/compact\b", request.strip(), re.I)):
        if not compact_mode:
            compact_focus = re.sub(r"^/compact\s*", "", request.strip(), flags=re.I).strip()
            target_msgs = history[:-1]
        else:
            target_msgs = history
        if len(target_msgs) < 2:
            yield "<note>Not enough earlier messages to compact yet.</note>\nStart a few turns first, then run `/compact` to compress older context."
            return
        summary, before_chars, after_chars = compact_conversation(target_msgs, focus=compact_focus)
        yield (
            f"<note>Compacted {len(target_msgs)} messages "
            f"(~{est_tokens('x' * before_chars):,} → ~{est_tokens('x' * after_chars):,} tokens)</note>\n"
            f"{summary}"
        )
        return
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
            think = False  # exact result already computed; answer directly without teacher-style <think> overhead
            yield tool_event("calculator", args, result)
            messages += [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": args}}]},
                         {"role": "tool", "content": result}]
    links = URL_RE.findall(request)[:2]
    # a link in the message is opened; the Web toggle or an explicit web-search phrasing searches first
    explicit_search = is_web_search_command(request)
    wants_search = web or explicit_search or (FRESH_HINT.search(request) and not CLOCK_QUESTION.search(request)
                                              and not CODE_HINT.search(request) and not WRITE_CODE_HINT.search(request) and not draw)
    searches = links or ([search_query(request)[:300]] if wants_search else [])
    web_used = False
    for query in searches:
        result = tools.web_search(query, deep=research, allow_private=query in links)  # only links the user typed may be local
        yield tool_event("web_search", {"query": query}, result)
        if is_web_search_ok(result):
            web_used = True
            messages += [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": query}}}]},
                         {"role": "tool", "content": result}]
        else:
            messages += [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": query}}}]},
                         {"role": "tool", "content": f"Search unavailable ({result[:120]}). Answer the user directly from your own knowledge without inventing URLs or placeholder citations."}]
    fixes, tools_on, last_result = 0, not searches and not expression, ""  # with results in hand the model only answers
    repair_at, failed = None, []  # index of the latest repair pair in `messages`; one line per failed draft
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
                    and not ((CODE_HINT.search(request) or WRITE_CODE_HINT.search(request) or SALIVO_HINT.search(request)) and not (web or explicit_search or PATCH_HINT.search(request) or MEDIA_HINT.search(request))))
        opener = draw_opener(request) if draw and step == 0 else ""
        ids = build_prompt(messages, prefill + opener, request, research, with_tools=tools_on, web=web_used, teacher=teacher)
        if thinking:
            yield prefill  # the client sees the start of the thought the model was primed with
        yield opener
        # A drawing block is closed with ``` but the model sometimes writes </think> or </diagram>: stop there
        # outside reasoning the model must not write </think>: when it does, it starts repeating itself
        stop_list = (["</"] if opener else None if thinking else ["</think>", "<tool_response>", "</tool_response>", "This completes the expert Salivo systems developer guide", "```python\n# No external"])
        step_overrides = sampling_for(request, messages, overrides)
        text = opener + (yield from stream_step(ids, thinking, step_overrides, tools_on, stop_list))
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
            if call["name"] == "remember":
                call["arguments"] = {"fact": tools.fact_from_request(str(call["arguments"].get("fact", "")), request)}
            result = last_result = tools.run_tool(call["name"], call["arguments"])
            if call["name"] == "web_search" and is_web_search_ok(result):
                web_used = True
            yield tool_event(call["name"], call["arguments"], result)
            # Multi-step tool chaining is enabled; duplicate calls are prevented via `seen` and MAX_TOOL_STEPS.
            tool_msg = result if (call["name"] != "web_search" or is_web_search_ok(result)) else (
                f"Search unavailable ({result[:120]}). Answer the user directly from your own knowledge without inventing URLs or placeholder citations."
            )
            messages += [{"role": "assistant", "content": before.strip(), "tool_calls": [{"function": call}]},
                         {"role": "tool", "content": tool_msg}]
            continue
        # Guard against the model putting its real answer inside <think> and leaving only a stub/follow-up line after </think>
        ans_stripped = answer.strip()
        leaked_code = bool(WRITE_CODE_HINT.search(request)) and "```" not in ans_stripped
        leaked_prose = (
            len(ans_stripped) < 120
            and not LOGIC_MATH_HINT.search(request)
            and not SHORT_FORMAT_HINT.search(request)
            and bool(re.match(r"^(next,|try\s|feel\s+free|would\s+you\s+like|what\s+do\s+you\s+think|does\s+that\s+make\s+sense|want\s+to\s+try|any\s+questions|let\s+me\s+know|hope\s+this|in\s+summary,?\s*$)", ans_stripped, re.I))
        )
        if (leaked_code or leaked_prose) and fixes == 0 and step == 0 and thinking:
            retry_ids = build_prompt(messages, NO_THINK_PREFILL, request, research, with_tools=False, web=web_used, teacher=teacher)
            retry_text = "".join(stream_step(retry_ids, False, {**step_overrides, "temperature": 0.2}, False, None))
            if (leaked_code and "```" in retry_text) or (leaked_prose and len(retry_text.strip()) > len(ans_stripped)):
                yield "\n\n" + retry_text.strip()
                answer = retry_text
                text = retry_text
        # Explicit code-writing requests verify Salivo code (check, then build + sandboxed run); teaching turns stay conversational
        code = salivo_code(answer) if (WRITE_CODE_HINT.search(request) and not OTHER_LANG_HINT.search(request)) else None
        if code:
            status, result, run = verify_salivo(code)
            if status == "check":
                # Deterministic pass first (up to 3 rounds: parser errors such as `;`/`->`/`++` surface one at a time,
                # then semantic `let mut`), re-verified each time
                cur_code, cur_status, cur_result, cur_run, applied = code, status, result, run, []
                for _ in range(3):
                    fixed_code, fixed = autofix_salivo(cur_code, cur_result)
                    if not fixed:
                        break
                    applied += fixed
                    cur_code = fixed_code
                    cur_status, cur_result, cur_run = verify_salivo(cur_code)
                    if cur_status != "check":
                        break
                if applied and cur_status in VERIFIED:
                    yield f"\n\n<note>Auto-fixed ({', '.join(applied[:5])})</note>{verify_note(cur_status, cur_result, cur_run)}\n\n```salivo\n{cur_code}\n```"
                    return
                if applied and cur_status != "blocked":
                    code, status, result, run = cur_code, cur_status, cur_result, cur_run
            # Results go in a <note> after the answer; a tool step is shown only before a repaired answer, so the
            # text after the last </tool_result> is always the final answer (the UI and eval_reasoning.py rely on it)
            if status in VERIFIED:
                yield verify_note(status, result, run)
            elif fixes < MAX_SALIVO_FIXES and step < MAX_TOOL_STEPS:
                fixes += 1
                if status == "blocked":
                    yield verify_note(status, result)
                yield tool_event("run_salivo" if run else "check_salivo", {}, result)
                # Only the latest failed draft stays in context (older wrong drafts anchor a small model);
                # their errors stay as one line each
                if repair_at is not None:
                    del messages[repair_at:repair_at + 2]
                repair_at = len(messages)
                messages += [{"role": "assistant", "content": answer.strip()},
                             {"role": "user", "content": repair_message(status, result, fixes, failed)}]
                failed.append(first_error(result))
                continue
            else:
                # Optional Best-of-N fallback: sample alternative candidates at higher temperature to find one that verifies
                found = False
                if best_of_n > 1:
                    alt_overrides = {**overrides, "temperature": max(0.65, float(overrides.get("temperature", SAMPLING["temperature"])))}
                    for attempt in range(best_of_n - 1):
                        alt_ids = build_prompt(messages, think_prefill(request, teacher=teacher), request, research, with_tools=False, web=web_used, teacher=teacher)
                        alt_ans = "".join(stream_step(alt_ids, True, alt_overrides, False, None)).split("</think>")[-1]
                        alt_code = salivo_code(alt_ans)
                        alt_status, alt_result, alt_run = verify_salivo(alt_code) if alt_code else ("check", "", None)
                        if alt_status in VERIFIED:
                            yield f"\n\n<note>Best-of-{best_of_n} candidate #{attempt + 2} verified</note>{verify_note(alt_status, alt_result, alt_run)}\n\n"
                            yield alt_ans.strip()
                            found = True
                            break
                if not found:
                    yield f"<note>Still fails verification after {fixes} repair round(s): review before use</note>"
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
            if req.get("compact"):
                extras["compact"] = True
                if req.get("focus"):
                    extras["compact_focus"] = str(req["focus"])[:300]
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

    if history and extras.get("compact"):
        return (history, False, False, False, [], False, extras)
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


def _format_plain(text: str) -> str:
    text = re.sub(r"<tool_call>.*?</tool_call><tool_result>(.*?)</tool_result>", r"[tool] \1", text, flags=re.S)
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
    text = re.sub(r"<tool_result>(.*?)</tool_result>", r"[tool] \1", text, flags=re.S)
    return re.sub(r"<note>(.*?)</note>", r"\n[\1]", text, flags=re.S)


# A browser can reach 127.0.0.1:4242 from any web page; its request starts with an HTTP request line.
# Real clients (the Salivo backend, CLIs) send JSON or plain text, so HTTP is refused outright.
HTTP_REQUEST_LINE = re.compile(r"^(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|CONNECT|TRACE)\s+\S+\s+HTTP/\d", re.I)


def handle_client(conn):
    try:
        buffer = b""
        while b"\n" not in buffer and len(buffer) <= MAX_REQUEST_BYTES:
            data = conn.recv(65536)
            if not data:
                break
            buffer += data
        if b"\n" not in buffer and len(buffer) > MAX_REQUEST_BYTES:
            return
        line = buffer.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
        if not line or line.lower() in ("exit", "quit"):
            return
        if HTTP_REQUEST_LINE.match(line):
            conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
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
                "lora_scale": ACTIVE_META["lora_scale"],
                "context": ACTIVE_META["context"],
                "permission_level": tools.server_permission_level(),  # the ceiling; a request may only ask for less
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
            tools.set_request_permission(perm_override)  # clamped to the CIERI_PERMISSION_LEVEL ceiling
            replies = generate(history, think, research, web, images, teacher, **extras)
            link_filter = StreamLinkFilter(history, strict_salivo=salivo_in_context(history[-1]["content"], history))
            try:
                for piece in replies:
                    safe_piece = link_filter.feed(piece)
                    if not safe_piece:
                        continue
                    if plain:
                        safe_piece = _format_plain(safe_piece)
                    conn.sendall(sanitize_salivo_authorship(safe_piece).encode("utf-8"))
                tail = link_filter.flush()
                if tail:
                    if plain:
                        tail = _format_plain(tail)
                    conn.sendall(sanitize_salivo_authorship(tail).encode("utf-8"))
            except OSError:
                pass  # client hung up (Stop button / closed tab)
            finally:
                replies.close()  # stops llama.cpp at the next token
                tools.set_request_permission(None)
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
