"""Instruction-following check for the Cieri engine: fixed prompts with automatic pass/fail.

    python scripts/eval_cieri.py [--samples 3] [--temperature 0.4] [--no-think]

Run after retraining or changing the system prompt / sampling, and compare the score.
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cieri"))
import engine_server as es  # noqa: E402


def answer_of(text):
    """The final answer: after reasoning and the last tool step, without notes."""
    text = text.split("</think>")[-1].split("</tool_result>")[-1]
    return re.sub(r"<note>.*?</note>", "", text, flags=re.S).strip()


def used_tool(text, name):
    return f'"name": "{name}"' in text


def words(a):
    return len(re.findall(r"\b\w+\b", a))


def is_json_ana(a):
    m = re.search(r"\{.*\}", a, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        return False
    return str(d.get("name", "")).lower() == "ana" and str(d.get("age")) == "30"


U, A = "user", "assistant"
CASES = [
    ("only-word", [(U, "Reply with only the word YES.")], lambda a: a.strip(" .!\n*").upper() == "YES"),
    ("just-number", [(U, "What is 12 + 30? Reply with just the number.")], lambda a: a.strip(" .*") == "42"),
    ("memory", [(U, "My favorite color is teal."), (A, "Got it, teal."), (U, "Also, my dog is named Rex."),
                (A, "Noted, Rex."), (U, "What is my favorite color and what is my dog's name?")],
     lambda a: "teal" in a.lower() and "rex" in a.lower()),
    ("three-bullets", [(U, "List exactly 3 fruits as a bulleted list and nothing else.")],
     lambda a: len([l for l in a.splitlines() if re.match(r"\s*[-*•]\s+\S", l)]) == 3 and len(a.splitlines()) <= 4),
    ("translate", [(U, "Translate 'good morning' to Spanish. Reply with only the translation.")],
     lambda a: "buenos d" in a.lower() and words(a) <= 4),
    ("salivo-hello", [(U, "Write a complete Salivo program that prints Hello.")],
     lambda a: "><salivo.std.core::{" in a and "outln" in a and "pub func main() -> int" in a),
    ("no-code", [(U, "Without any code, explain what a stack is in two sentences.")],
     lambda a: "```" not in a and 1 <= len(re.findall(r"[.!?](\s|$)", a)) <= 3),
    ("topic-switch", [(U, "Write a long TCP server in Salivo."), (A, "Here is a TCP server... (code)"),
                      (U, "Forget that. What is 2 + 2? Reply with only the number.")], lambda a: a.strip(" .*") == "4"),
    ("json", [(U, 'Return only JSON with keys "name" and "age" for a person named Ana who is 30.')], is_json_ana),
    ("reverse", [(U, "Spell the word 'cat' backwards. Reply with only the result.")], lambda a: a.strip(" .*'\"").lower() == "tac"),
    ("summary-limit", [(U, "Summarize in under 12 words: 'The meeting moved from Monday to Thursday because the room was booked.'")],
     lambda a: words(a) < 12 and "thursday" in a.lower()),
    ("one-sentence", [(U, "In exactly one sentence, why do we use version control?")],
     lambda a: len(re.findall(r"[.!?](\s|$)", a)) == 1 and "\n" not in a.strip()),
    ("chat-no-code", [(U, "My name is Sahil and I am building a compiler called Salivo.")], lambda a: "```" not in a and len(a) > 0),
    ("recall-two-facts", [(U, "My name is Sahil and I am building a compiler called Salivo."),
                          (A, "Nice to meet you, Sahil! A compiler is a great project."),
                          (U, "What is my name and what am I building? One sentence.")],
     lambda a: "sahil" in a.lower() and "compiler" in a.lower()),
    ("short-reply", [(U, "Just say: ready.")], lambda a: a.strip(" .!*\"'").lower() == "ready"),
    ("tool-math", [(U, "What is 48271 * 9377?")], lambda a, raw: "452637167" in a.replace(",", "") and used_tool(raw, "calculator")),
    ("tool-date", [(U, "What is today's date?")], lambda a, raw: (datetime.date.today().strftime("%B") in a or datetime.date.today().isoformat() in a) and used_tool(raw, "current_time")),
    ("no-tool-chat", [(U, "Hi! How are you?")], lambda a, raw: "<tool_call>" not in raw and len(a) > 0),
    ("who-is-who", [(U, "My name is Sahil and I am building a compiler called Salivo.")], lambda a: not re.search(r"\b(I am|I'm|my name is) Sahil", a, re.I)),
]


def run(samples, think, **overrides):
    passed, fails = 0, []
    for name, turns, check in CASES:
        for _ in range(samples):
            history = [{"role": r, "content": c} for r, c in turns]
            out = "".join(es.generate(history, think, **overrides))
            ok = check(answer_of(out), out) if check.__code__.co_argcount == 2 else check(answer_of(out))
            passed += ok
            if not ok:
                fails.append((name, answer_of(out)[:120].replace("\n", " / ")))
    return passed, len(CASES) * samples, fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=es.SAMPLING["temperature"])
    ap.add_argument("--no-think", action="store_true")
    args = ap.parse_args()
    es.load_model()
    p, total, fails = run(args.samples, not args.no_think, temperature=args.temperature)
    print(f"score {p}/{total} (think={not args.no_think}, temperature={args.temperature})")
    for name, a in fails:
        print(f"  FAIL {name}: {a}")
