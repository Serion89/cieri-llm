"""Live Salivo Stdlib Signature RAG.

Indexes real public exports from `C:\\salivo\\std\\*.sal` (or CIERI_STD_DIR) into
`.cache/salivo_stdlib_index.json` and retrieves compact, exact `><salivo.std.*::{...};`
signatures matching the user's request. Zero hallucinations, zero extra training.
"""
import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STD_DIR = Path(os.environ.get("CIERI_STD_DIR", r"C:\salivo\std"))
INDEX_PATH = BASE_DIR / ".cache" / "salivo_stdlib_index.json"

PUB_FUNC_RE = re.compile(r"^\s*pub\s+func\s+([A-Za-z_]\w*)\s*(?:<[^>]+>)?\s*\([^)]*\)(?:\s*->\s*[^\{;]+)?", re.M)
PUB_TYPE_RE = re.compile(r"^\s*pub\s+(struct|enum|trait)\s+([A-Za-z_]\w*)", re.M)
WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{1,}")

# Maps common user terms to likely Salivo stdlib modules
TOPIC_ALIASES = {
    "vec": "collections", "vector": "collections", "array": "collections", "list": "collections",
    "map": "collections", "hashmap": "collections", "dict": "collections", "queue": "collections",
    "stack": "collections", "heap": "collections", "btree": "collections", "set": "collections",
    "abs": "math", "sqrt": "math", "sin": "math", "cos": "math", "pow": "math", "manhattan": "math",
    "sha256": "crypto", "hmac": "crypto", "encrypt": "crypto", "cipher": "crypto", "hash": "hash",
    "tcp": "net", "udp": "net", "socket": "net", "server": "http", "client": "http",
    "rest": "web", "router": "web", "middleware": "web", "websocket": "web", "api": "web",
    "file": "fs", "readfile": "fs", "writefile": "fs", "mkdir": "fs", "directory": "fs", "path": "fs",
    "sql": "db", "sqlite": "db", "postgres": "db", "database": "db", "query": "db", "table": "db",
    "thread": "thread", "mutex": "sync", "atomic": "sync", "lock": "sync", "async": "task",
    "regex": "regex", "json": "json", "csv": "csv", "ini": "ini", "uuid": "uuid",
    "date": "datetime", "clock": "time", "sleep": "time", "timer": "time", "rand": "random",
    "mean": "stats", "median": "stats", "variance": "stats", "print": "core", "outln": "core",
    "drop": "core", "raii": "core", "result": "result", "option": "option", "alloc": "mem",
    "memory": "mem", "string": "strings", "split": "strings", "trim": "strings", "cli": "args",
    "html": "template", "ui": "ui", "browser": "browser", "dom": "browser",
}


def build_index(std_dir: Path = STD_DIR, index_path: Path = INDEX_PATH) -> dict:
    modules = {}
    if not std_dir.is_dir():
        return {"std_dir": str(std_dir), "modules": {}}

    for sal_file in sorted(std_dir.glob("*.sal")):
        mod_name = sal_file.stem
        full_mod = f"salivo.std.{mod_name}"
        text = sal_file.read_text(encoding="utf-8", errors="ignore")

        types = []
        seen_t = set()
        for kind, name in PUB_TYPE_RE.findall(text):
            if name not in seen_t:
                seen_t.add(name)
                types.append({"kind": kind, "name": name})

        funcs = []
        seen_f = set()
        for m in PUB_FUNC_RE.finditer(text):
            name = m.group(1)
            sig = " ".join(m.group(0).strip().split())
            if name not in seen_f:
                seen_f.add(name)
                funcs.append({"name": name, "sig": sig[:120]})

        modules[mod_name] = {
            "module": full_mod,
            "types": types,
            "funcs": funcs,
            "symbols": sorted(seen_t | seen_f),
        }

    data = {"std_dir": str(std_dir), "count": len(modules), "modules": modules}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def load_index(force_rebuild: bool = False) -> dict:
    if not force_rebuild and INDEX_PATH.is_file():
        try:
            data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
            if data.get("modules"):
                return data
        except Exception:
            pass
    return build_index()


STOP_WORDS = {
    "write", "read", "using", "program", "salivo", "code", "make", "show", "create", "build",
    "implement", "function", "func", "with", "that", "from", "into", "this", "what", "when",
    "return", "main", "print", "example", "complete", "simple", "test", "value", "values",
}


def retrieve_stdlib_context(query: str, max_modules: int = 3, max_chars: int = 1200) -> str:
    """Return a compact, exact Salivo stdlib API snippet relevant to `query`."""
    idx = load_index()
    modules = idx.get("modules", {})
    if not modules:
        return ""

    q_words = [w.lower() for w in WORD_RE.findall(query) if w.lower() not in STOP_WORDS]
    q_set = set(q_words)
    if not q_set:
        return ""

    scores: dict[str, tuple[int, list[str]]] = {}
    for mod_name, info in modules.items():
        score = 0
        matched_syms = []
        if mod_name.lower() in q_set:
            score += 12
        for w in q_set:
            if TOPIC_ALIASES.get(w) == mod_name.lower():
                score += 12
                if w not in matched_syms:
                    matched_syms.append(w)
        for sym in info["symbols"]:
            sl = sym.lower()
            if sl in q_set:
                score += 10
                matched_syms.append(sym)
            elif len(sl) >= 5 and any(w == sl or (len(w) >= 5 and w in sl) for w in q_set):
                score += 2
                matched_syms.append(sym)
        if score > 0:
            scores[mod_name] = (score, matched_syms)

    if not scores:
        return ""

    # High-frequency helper groups so core functions aren't crowded out by iterator/container types
    CORE_GROUPS = {
        "collections": ["Vec", "vecNew", "push", "get", "set", "veclen", "HashMap", "HashSet", "Deque"],
        "math": ["abs", "min", "max", "sqrt", "pow"],
        "core": ["outln", "out", "Option", "Result", "Drop"],
    }

    ranked = sorted(scores.items(), key=lambda x: -x[1][0])[:max_modules]
    lines = ["Verified Salivo stdlib exports for this request (use exact module paths):"]
    total_len = len(lines[0])
    for mod_name, (_, matched) in ranked:
        info = modules[mod_name]
        # Always surface exact matched symbols and core module helpers first
        chosen = []
        exact_set = {s for s in matched if s.lower() in q_set}
        for s in matched:
            if s in exact_set and s not in chosen:
                chosen.append(s)
        for s in CORE_GROUPS.get(mod_name, []):
            if s in info["symbols"] and s not in chosen:
                chosen.append(s)
        for s in matched:
            if s not in chosen:
                chosen.append(s)
        for t in info["types"]:
            if t["name"] not in chosen and len(chosen) < 10:
                chosen.append(t["name"])
        for f in info["funcs"]:
            if f["name"] not in chosen and len(chosen) < 12:
                chosen.append(f["name"])

        import_line = f"><{info['module']}::{{{', '.join(chosen[:10])}}};"
        sig_samples = [f["sig"] for f in info["funcs"] if f["name"] in chosen][:4]
        if not sig_samples:
            sig_samples = [f["sig"] for f in info["funcs"][:2]]

        block = import_line
        if sig_samples:
            block += "\n  " + "\n  ".join(sig_samples)
        if total_len + len(block) + 1 > max_chars:
            break
        lines.append(block)
        total_len += len(block) + 1

    return "\n".join(lines) if len(lines) > 1 else ""


if __name__ == "__main__":
    data = build_index()
    print(f"Indexed {data['count']} Salivo stdlib modules from {data['std_dir']} -> {INDEX_PATH}")
    sample = retrieve_stdlib_context("Write a Salivo program using Vec, vecNew, push and abs")
    print("\n--- Sample retrieval ---")
    print(sample)
