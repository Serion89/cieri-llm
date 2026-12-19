"""Diagram/chart check: generates replies with the engine, then renders them with the UI's own converters + Mermaid.

    python scripts/eval_visuals.py            (needs: pip install playwright; Chrome installed)
"""
import json
import re
import sys

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "cieri"))
OUT = str(BASE / ".cache" / "visuals_eval.json")
STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"

if STAGE in ("all", "gen"):
    import engine_server as es
    es.load_model()
    prompts = ["Draw a flowchart of a user login process.", "Draw a flowchart of how an HTTP request is handled by a web server.",
               "Make a bar chart of monthly sales: Jan 30, Feb 55, Mar 80, Apr 65", "Make a pie chart of my budget: rent 50, food 30, fun 20.",
               "Draw a sequence diagram of a client calling an API that queries a database.", "Show a data flow diagram for an online order system.",
               "Draw an ER diagram for users, orders and products.", "Make a line chart of temperatures: Mon 20, Tue 22, Wed 19, Thu 24, Fri 26.",
               "Draw a mind map about machine learning.", "Draw a state diagram for a traffic light."]
    items = []
    for q in prompts:
        for _ in range(2):
            ans = "".join(es.generate([{"role": "user", "content": q}], True)); ans = ans.split("</think>")[-1] if "<think>" in ans else ans
            m = re.search(r"```(\w*)\s*\n(.*?)(```|$)", ans, re.S)
            items.append({"q": q, "lang": m.group(1).lower() if m else "", "src": m.group(2) if m else None, "answer": ans[:300]})
    Path(OUT).parent.mkdir(exist_ok=True)
    json.dump(items, open(OUT, "w"), indent=1)
    print("generated", len(items))
    if STAGE == "gen":
        sys.exit()

from playwright.sync_api import sync_playwright  # noqa: E402

items = json.load(open(OUT))
mermaid_js = open(r"C:\Cieri-llm-main\frontend\vendor\mermaid.min.js", encoding="utf-8").read()
visuals = open(r"C:\Cieri-llm-main\frontend\visuals.mjs", encoding="utf-8").read()
KINDS = {k: k for k in "diagram flowchart flow dataflow graph mermaid sequence mindmap state statediagram er erdiagram chart bar line pie".split()}
CHECK = """async ([kind, src]) => {
  let err = "no candidates";
  for (const text of window.V.candidates(kind, src)) {
    try { await mermaid.render("x" + Math.random().toString(36).slice(2), text); return "ok"; }
    catch (e) { err = String((e && e.message) || e).split("\\n").slice(0, 2).join(" | "); }
  }
  return err;
}"""
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page()
    pg.set_content("<html><body></body></html>")
    pg.add_script_tag(content=mermaid_js)
    pg.add_script_tag(type="module", content=visuals + "\nwindow.V = { candidates };")
    pg.wait_for_function("window.V")
    pg.evaluate("mermaid.initialize({startOnLoad:false})")
    ok = 0
    for it in items:
        kind = KINDS.get(it["lang"])
        if not it["src"] or not kind:
            print(f"NO-VISUAL ({it['lang'] or 'no block'})", it["q"][:45], "::", it["answer"][:120].replace("\n", " / "))
            continue
        r = pg.evaluate(CHECK, [kind, it["src"]])
        ok += r == "ok"
        if r != "ok":
            print("FAIL", it["lang"], it["q"][:45], "::", r[:120])
            print("   SRC:", it["src"][:300].replace("\n", " \\n "))
    print(f"drawn: {ok}/{len(items)}")
    b.close()
