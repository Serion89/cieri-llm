"""Aider-style lightweight Repo Map for Cieri's workspace agent harness.

Extracts compact structural symbols (pub func/struct/enum/trait in `.sal`, def/class in `.py`,
function/export in `.js`/`.mjs`/`.ts`) without dumping raw file bodies into context.
"""
import os
import re
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".cache", "corpus", "datasets", "cieri_salivo_model", "vendor"}
SAL_SYM_RE = re.compile(r"^\s*(?:pub\s+)?(?:func|struct|enum|trait)\s+([A-Za-z_]\w*)", re.M)
PY_SYM_RE = re.compile(r"^(?:def|class)\s+([A-Za-z_]\w*)", re.M)
JS_SYM_RE = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_]\w*)", re.M)

EXT_PATTERNS = {
    ".sal": SAL_SYM_RE,
    ".py": PY_SYM_RE,
    ".js": JS_SYM_RE,
    ".mjs": JS_SYM_RE,
    ".ts": JS_SYM_RE,
}


def build_repo_map(workspace: Path, max_files: int = 40, max_chars: int = 2400) -> str:
    """Return a compact structural map of key files and their top-level symbols."""
    entries = []
    for root, dirs, files in os.walk(workspace):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fname in sorted(files):
            ext = Path(fname).suffix.lower()
            if ext not in EXT_PATTERNS:
                continue
            fpath = Path(root) / fname
            rel = str(fpath.relative_to(workspace)).replace("\\", "/")
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            syms = []
            seen = set()
            for name in EXT_PATTERNS[ext].findall(text):
                if name not in seen and not name.startswith("__"):
                    seen.add(name)
                    syms.append(name)
                if len(syms) >= 10:
                    break
            entries.append((len(syms), rel, syms))
            if len(entries) >= max_files * 2:
                break

    # Prioritize files with the richest API surface
    entries.sort(key=lambda x: (-x[0], x[1]))
    lines = ["Workspace Repo Map:"]
    total = len(lines[0])
    for _, rel, syms in entries[:max_files]:
        line = f"  {rel}: {', '.join(syms)}" if syms else f"  {rel}"
        if total + len(line) + 1 > max_chars:
            lines.append("  ... (truncated)")
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


if __name__ == "__main__":
    print(build_repo_map(Path(__file__).resolve().parent.parent))
