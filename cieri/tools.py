"""Tools the Cieri engine lets the model call (Qwen2 function-calling format)."""
import ast
import base64
import datetime
import gzip
import html
import ipaddress
import json
import math
import operator
import os
import re
import shlex
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from cieri.sandbox import sandboxed_check_salivo, sandboxed_run_salivo
except ImportError:
    from sandbox import sandboxed_check_salivo, sandboxed_run_salivo

BASE_DIR = Path(__file__).resolve().parent.parent
MEMORY_FILE = BASE_DIR / "memory.json"
MAX_MEMORIES = 50


# ------------------------------------------------------------------ calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {name: getattr(math, name) for name in
          ("sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "log", "log10", "log2", "exp", "floor", "ceil",
           "factorial", "gcd", "radians", "degrees")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    try:
        value = _eval(ast.parse(expr, mode="eval").body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as e:
        return f"error: {e}"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return f"{expression} = {value}"


# ------------------------------------------------------------------ time
def current_time() -> str:
    return datetime.datetime.now().strftime("%A, %d %B %Y, %H:%M (local time)")


# ------------------------------------------------------------------ web
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0 Safari/537.36"
_NOISE = re.compile(r"<(script|style|noscript|svg|nav|header|footer|aside|form|iframe)\b.*?</\1>", re.S | re.I)


WIKI_UA = "CieriLocalAssistant/0.2 (local desktop app; Python urllib)"


def host_is_public(url: str) -> bool:
    """True when every address the URL's host resolves to is a public internet address
    (not loopback, private LAN, link-local or cloud metadata)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except OSError:
        return True  # unresolvable: the request itself fails
    return all(ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos)


class _PublicRedirects(urllib.request.HTTPRedirectHandler):
    """A public page must not redirect the fetcher onto a local service."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not host_is_public(newurl):
            raise urllib.error.URLError("redirect to a private or local address refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get(url, timeout=8, data=None, user_agent=None, public_only=False):
    if public_only and not host_is_public(url):
        raise urllib.error.URLError("refusing to open a private or local address")
    req = urllib.request.Request(url, data=data, headers={"User-Agent": user_agent or BROWSER_UA, "Accept-Language": "en-US,en;q=0.8",
                                                          "Accept-Encoding": "gzip, deflate"})
    handlers = [_PublicRedirects()] if public_only else []
    try:
        response = urllib.request.build_opener(*handlers).open(req, timeout=timeout)
    except urllib.error.URLError as e:
        # This PC's Windows certificate store holds an expired intermediate that breaks some sites (e.g. Wikipedia);
        # certifi's bundle verifies them correctly
        if not isinstance(e.reason, ssl.SSLCertVerificationError):
            raise
        import certifi
        https = urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=certifi.where()))
        response = urllib.request.build_opener(*handlers, https).open(req, timeout=timeout)
    with response as r:
        body = r.read(5_000_000)
        encoding = (r.headers.get("Content-Encoding") or "").lower()
        if "gzip" in encoding:
            body = gzip.decompress(body)
        elif "deflate" in encoding:
            body = zlib.decompress(body, -zlib.MAX_WBITS)
        return body.decode(r.headers.get_content_charset() or "utf-8", errors="ignore"), r.geturl()


def page_text(page_html, limit):
    """Readable text of a page: the <article>/<main> part when there is one, without menus and scripts."""
    title = re.search(r"<title[^>]*>(.*?)</title>", page_html, re.S | re.I)
    body = _NOISE.sub(" ", page_html)
    main = re.search(r"<(article|main)\b.*?</\1>", body, re.S | re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", main.group(0) if main and len(main.group(0)) > 2000 else body))
    text = " ".join(text.split())
    return (html.unescape(" ".join(title.group(1).split())) if title else ""), text[:limit]


def fetch_page(url, limit=4000, public_only=True):
    """Readable text of a page. Model-chosen URLs may only reach public hosts; links the user pasted may be local."""
    try:
        page, final = _get(url, public_only=public_only)
        title, text = page_text(page, limit)
        return f"{title}\n{final}\n{text}" if text else f"{final}: no readable text."
    except Exception as e:
        return f"{url}: could not open ({e})"


def search_results(query, count=6):
    """Web search through DuckDuckGo's HTML page: [(title, url, snippet)]."""
    page, _ = _get("https://html.duckduckgo.com/html/", data=urllib.parse.urlencode({"q": query}).encode())
    results = []
    for block in page.split('<div class="result results_links')[1:]:
        link = re.search(r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not link or "ad_domain" in block:
            continue
        href = html.unescape(link.group(1))
        target = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [href])[0]
        snippet = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        clean = lambda t: " ".join(html.unescape(re.sub(r"<[^>]+>", "", t)).split())
        results.append((clean(link.group(2)), target, clean(snippet.group(1)) if snippet else ""))
        if len(results) == count:
            break
    return results


def web_search(query: str, deep: bool = False, allow_private: bool = False) -> str:
    """Search the whole web and read the top pages; with a URL, read that page.
    allow_private is only for a URL the user typed themselves."""
    query = query.strip()
    if re.match(r"https?://", query):
        return fetch_page(query, 3500, public_only=not allow_private)
    try:
        results = search_results(query)
    except Exception as e:
        results, error = [], e
    if not results:
        return wikipedia_search(query) if "error" not in locals() else f"web search failed: {error}"
    pages = 4 if deep else 2
    with ThreadPoolExecutor(pages) as pool:  # open the top pages in parallel
        texts = list(pool.map(lambda r: fetch_page(r[1], 2500 if deep else 1500), results[:pages]))
    out = [f'Web results for "{query}":']
    out += [f"[{i}] {t} - {u}\n    {s}" for i, (t, u, s) in enumerate(results, 1)]
    out += [f"\nPage [{i}]: {text}" for i, text in enumerate(texts, 1)]
    return "\n".join(out)


def wikipedia_search(query: str) -> str:
    try:
        api = ("https://en.wikipedia.org/w/api.php?action=query&list=search&utf8=&format=json&srlimit=3&srsearch="
               + urllib.parse.quote_plus(query))
        results = json.loads(_get(api, 6, user_agent=WIKI_UA)[0]).get("query", {}).get("search", [])
        if not results:
            return "No search results found."
        return "\n".join(f"[{x['title']}] https://en.wikipedia.org/wiki/{urllib.parse.quote(x['title'].replace(' ', '_'))}\n    "
                         + html.unescape(re.sub(r"<[^>]+>", "", x["snippet"])) for x in results)
    except Exception as e:
        return f"web search failed: {e}"


# ------------------------------------------------------------------ images
# The model cannot see pictures. Images are turned into text: Windows' built-in OCR reads any writing,
# and PIL reports size and main colours.
_OCR_SCRIPT = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$t) { $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait() | Out-Null; $task.Result }
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:CIERI_OCR_PATH)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$result.Lines | ForEach-Object { $_.Text }
"""
_COLOURS = {"black": (0, 0, 0), "white": (255, 255, 255), "grey": (128, 128, 128), "dark grey": (60, 60, 60),
            "light grey": (200, 200, 200), "red": (200, 40, 40), "orange": (240, 140, 30), "yellow": (240, 220, 50),
            "green": (50, 160, 70), "teal": (30, 150, 150), "blue": (40, 90, 210), "light blue": (140, 190, 240),
            "purple": (130, 60, 170), "pink": (240, 140, 180), "brown": (130, 80, 40), "beige": (225, 205, 170)}


def _colour_name(rgb):
    return min(_COLOURS, key=lambda n: sum((a - b) ** 2 for a, b in zip(_COLOURS[n], rgb)))


def read_image(data_b64: str, name: str = "image") -> str:
    from PIL import Image  # only needed for images

    raw = base64.b64decode(data_b64.split(",", 1)[-1])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "image.png"
        img = Image.open(__import__("io").BytesIO(raw))
        img.convert("RGB").save(path)  # one format Windows OCR always reads
        w, h = img.size
        small = img.convert("RGB").resize((64, max(1, 64 * h // w)))
        counts = {}
        for rgb in getattr(small, "get_flattened_data", small.getdata)():
            counts[_colour_name(rgb)] = counts.get(_colour_name(rgb), 0) + 1
        colours = ", ".join(n for n, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:3])
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _OCR_SCRIPT],
                               capture_output=True, timeout=60, env={**os.environ, "CIERI_OCR_PATH": str(path)})
            text = r.stdout.decode("utf-8", errors="ignore").strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            text = f"(text reading failed: {e})"
    shape = "landscape" if w > h * 1.15 else "portrait" if h > w * 1.15 else "square"
    return (f"Image {name}: {w}x{h} pixels, {shape}, main colours {colours}.\n"
            + (f"Text found in the image:\n{text[:3000]}" if text else "No readable text found in the image.")
            + "\n(You cannot see the picture itself: describe it only from this information.)")


# ------------------------------------------------------------------ Salivo compiler
def check_salivo(code: str) -> str:
    """Type-checks Salivo code with `sf check` (the code is never executed)."""
    return sandboxed_check_salivo(code, timeout=8.0)["message"]


def run_salivo(code: str) -> str:
    """Build with Kiln (capability-denying link) and run at Low integrity inside a Job Object."""
    res = sandboxed_run_salivo(code, timeout=15)
    return f"{res['status']}: {res['message']}"


# ------------------------------------------------------------------ memory
def load_memories() -> list:
    try:
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_memories(items: list):
    MEMORY_FILE.write_text(json.dumps(items[-MAX_MEMORIES:], indent=2), encoding="utf-8")


_WORDS = re.compile(r"[a-z0-9']+")
_FILLER = {"the", "a", "an", "is", "are", "am", "that", "to", "of", "and", "i", "my", "me", "you", "your", "user", "user's"}


def fact_from_request(fact: str, request: str) -> str:
    """The model sometimes invents the fact it saves. Keep its wording only when it matches what the user said;
    otherwise store the user's own words (first person, e.g. "I prefer short answers")."""
    said = re.sub(r"^.*?\b(remember|don'?t forget|keep in mind|note)\b( that)?[:,]?\s*", "", request.strip(), flags=re.I) or request
    words = set(_WORDS.findall(fact.lower())) - _FILLER
    if not words or len(words & set(_WORDS.findall(said.lower()))) / len(words) < 0.6:
        fact = said
    fact = fact.strip(" .?!")
    return fact[:1].upper() + fact[1:] if fact else fact


def remember(fact: str) -> str:
    fact = " ".join(fact.split())
    items = load_memories()
    if fact and fact not in items:
        save_memories(items + [fact])
    return f"Saved to memory: {fact}"


# ------------------------------------------------------------------ permission levels
# readonly: look only. safe (default): also write workspace files, git add/commit, sandboxed runs.
# full: anything except hard-destructive system commands, including unsandboxed shell and Python.
# CIERI_PERMISSION_LEVEL, read when the engine starts a request, is the ceiling: a client may only ask for less.
LEVELS = ("readonly", "safe", "full")
_request = threading.local()


def server_permission_level() -> str:
    lvl = os.environ.get("CIERI_PERMISSION_LEVEL", "safe").strip().lower()
    return lvl if lvl in LEVELS else "safe"


def set_request_permission(level):
    """The level a client asked for, for this thread's request (None clears it). It can never exceed the ceiling."""
    _request.level = level if level in LEVELS else None


def get_permission_level() -> str:
    ceiling = server_permission_level()
    asked = getattr(_request, "level", None)
    return asked if asked and LEVELS.index(asked) < LEVELS.index(ceiling) else ceiling


def _denied(minimum: str, action: str) -> str | None:
    level = get_permission_level()
    if LEVELS.index(level) >= LEVELS.index(minimum):
        return None
    return (f"BLOCKED ({level}): {action} needs permission level '{minimum}' "
            f"(the engine's ceiling is CIERI_PERMISSION_LEVEL={server_permission_level()})")


# ------------------------------------------------------------------ scoped workspace tools
_SECRET_NAME = re.compile(
    r"^(\.env(\..+)?|.+\.(pem|key|pfx|p12|kdbx|keystore)|id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|"
    r"credentials(\.json)?|secrets?\.(json|ya?ml|toml)|\.netrc|\.npmrc|\.pypirc|\.git-credentials)$", re.I)
HARNESS_DIR = BASE_DIR / "cieri"


def _workspace() -> Path:
    return Path(os.environ.get("CIERI_WORKSPACE", str(BASE_DIR))).resolve()


def _workspace_path(rel_path: str) -> tuple[Path | None, str | None]:
    workspace = _workspace()
    try:
        target = (workspace / (rel_path or ".")).resolve()
        target.relative_to(workspace)
        return target, None
    except (ValueError, OSError):
        return None, f"error: path '{rel_path}' escapes workspace '{workspace}'."


def is_secret_path(path: Path) -> bool:
    """Credentials and git internals are never read into the model's context (they could leak through web_search)."""
    return bool(_SECRET_NAME.match(path.name)) or ".git" in path.parts


def _writable(rel_path: str) -> tuple[Path | None, str | None]:
    """A workspace path the model may write: never git internals (hooks run code), credentials,
    or, below full, the harness's own source (it would lift its own limits at the next start)."""
    denied = _denied("safe", "writing files")
    if denied:
        return None, denied
    target, err = _workspace_path(rel_path)
    if err:
        return None, err
    if ".git" in target.parts or _SECRET_NAME.match(target.name):
        return None, f"error: writing '{rel_path}' is not allowed (git internals or credentials)."
    try:
        target.relative_to(HARNESS_DIR.resolve())
        if get_permission_level() != "full":
            return None, f"BLOCKED ({get_permission_level()}): the harness's own source ({HARNESS_DIR.name}/) is writable only at level 'full'."
    except ValueError:
        pass
    return target, None


try:
    from cieri.repo_map import build_repo_map
except ImportError:
    from repo_map import build_repo_map


def repo_map_tool(directory: str = ".") -> str:
    target, err = _workspace_path(directory)
    if err:
        return err
    if not target.is_dir():
        return f"error: directory not found: {directory}"
    return build_repo_map(target)


def list_files(directory: str = ".") -> str:
    target, err = _workspace_path(directory)
    if err:
        return err
    if not target.is_dir():
        return f"error: directory not found: {directory}"
    skip = {".git", "__pycache__", "node_modules", ".cache"}
    entries = []
    for p in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if p.name in skip:
            continue
        entries.append(p.name + ("/" if p.is_dir() else ""))
        if len(entries) >= 80:
            entries.append("... (truncated)")
            break
    return "\n".join(entries) or "(empty directory)"


def read_file_tool(path: str, start_line: str = "1", end_line: str = "120") -> str:
    target, err = _workspace_path(path)
    if err:
        return err
    if is_secret_path(target):
        return f"error: '{path}' holds credentials or git internals and is not readable by tools."
    if not target.is_file():
        return f"error: file not found: {path}"
    try:
        s = max(1, int(start_line))
        e = max(s, min(s + 200, int(end_line)))
        lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
        chunk = [f"{i}: {lines[i - 1]}" for i in range(s, min(e, len(lines)) + 1)]
        return "\n".join(chunk) or "(empty range)"
    except Exception as exc:
        return f"error: read_file failed: {exc}"


def search_code(query: str) -> str:
    workspace = _workspace()
    if not query.strip():
        return "error: empty search query"
    skip = {".git", "__pycache__", "node_modules", ".cache", "corpus", "datasets", "cieri_salivo_model"}
    hits = []
    q_low = query.lower()
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in skip]
        for fname in files:
            if Path(fname).suffix.lower() not in {".sal", ".py", ".js", ".mjs", ".ts", ".json", ".md", ".css", ".html", ".toml"}:
                continue
            fpath = Path(root) / fname
            if is_secret_path(fpath):
                continue
            try:
                for idx, line in enumerate(fpath.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if q_low in line.lower():
                        hits.append(f"{fpath.relative_to(workspace)}:{idx}: {line.strip()[:140]}")
                        if len(hits) >= 25:
                            return "\n".join(hits)
            except OSError:
                continue
    return "\n".join(hits) or f"No matches for '{query}'"


MAX_WRITE_BYTES = 256_000


def write_file(path: str, content: str) -> str:
    """Create a NEW file inside the workspace (existing files are changed with patch_file). .sal files are sf-checked."""
    target, err = _writable(path)
    if err:
        return err
    if target.exists():
        return f"error: {path} already exists; use patch_file to change it."
    data = content.encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        return f"error: content is {len(data)} bytes; the limit is {MAX_WRITE_BYTES}."
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".cieri-tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    note = ""
    if target.suffix.lower() == ".sal":
        note = "\n" + sandboxed_check_salivo(content)["message"]
    return f"OK: created {path} ({len(data)} bytes){note}"


# ------------------------------------------------------------------ permission-gated git & shell
_HARD_BLOCK_RE = re.compile(
    r"\b(format\s+[a-zA-Z]:|diskpart|fdisk|mkfs|vssadmin\s+delete|bcdedit\s+/delete|"
    r"rm\s+-rf\s+(/|\\|[a-zA-Z]:)|del\s+/[fsq]+\s+[a-zA-Z]:\\|rmdir\s+/[sq]+\s+[a-zA-Z]:\\|"
    r"shutdown(\.exe)?\s+[-/][srtf]|reg\s+delete\s+hklm)",
    re.I,
)
_GIT_READONLY = {"status", "diff", "log", "show", "branch", "tag", "rev-parse", "ls-files", "blame", "shortlog"}
_GIT_LIST_ONLY = {"branch", "tag"}  # at readonly these may only list
_GIT_LIST_FLAGS = {"-a", "-r", "-v", "-vv", "-l", "--list", "--all", "--remotes", "--show-current"}
_GIT_SAFE_WRITE = {"add", "commit", "switch", "checkout", "stash", "restore", "merge", "cherry-pick", "init"}
_GIT_DANGEROUS_RE = re.compile(r"(--force\b|-f\b\s+.*push|push\s+.*--force|reset\s+--hard|clean\s+-[a-z]*f|branch\s+-D\b)", re.I)
# Options that run another program, write outside the work tree or point git at another repository
_GIT_ESCAPE_RE = re.compile(
    r"(?:^|\s)(-c|-C|--git-dir|--work-tree|--exec-path|--config-env|--upload-pack|--receive-pack|--exec|--output|"
    r"--ext-diff|--textconv|--namespace|--super-prefix)(?:=|\s|$)", re.I)


def _split_args(command: str) -> list[str]:
    raw = shlex.split(command, posix=(os.name != "nt"))
    # On Windows posix=False keeps the outer quotes around arguments such as commit messages: strip them
    return [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ("'", '"') else a for a in raw]


def check_command_permission(command: str, kind: str = "git") -> tuple[bool, str]:
    """(allowed, reason) for a git command (without the leading 'git') under the current permission level."""
    cmd = " ".join(command.strip().split())
    if not cmd:
        return False, "empty command"
    if _HARD_BLOCK_RE.search(cmd):
        return False, "blocked hard-destructive system command"
    level = get_permission_level()
    if level == "full":
        return True, "full git allowed"
    if _GIT_ESCAPE_RE.search(" " + cmd):
        return False, f"permission level '{level}' blocks git options that run programs or leave the repository"
    parts = cmd.split()
    sub = parts[0].lower()
    if level == "readonly":
        if sub in _GIT_LIST_ONLY and not all(a in _GIT_LIST_FLAGS for a in parts[1:]):
            return False, f"permission level 'readonly' only lists with 'git {sub}'"
        if sub in _GIT_READONLY:
            return True, "readonly allowed"
        return False, f"permission level 'readonly' denies 'git {sub}'"
    if _GIT_DANGEROUS_RE.search(cmd):
        return False, f"permission level 'safe' blocks destructive git flags in 'git {cmd}' (set CIERI_PERMISSION_LEVEL=full to allow)"
    if sub in _GIT_READONLY or sub in _GIT_SAFE_WRITE:
        return True, "safe git allowed"
    if sub == "push":
        return False, "permission level 'safe' blocks 'git push' (set CIERI_PERMISSION_LEVEL=full to allow)"
    return False, f"permission level 'safe' denies 'git {sub}'"


try:
    from cieri.media_tools import generate_pdf, is_html_code, render_animation_or_video, render_html_image
except ImportError:
    from media_tools import generate_pdf, is_html_code, render_animation_or_video, render_html_image


def git_command(command: str) -> str:
    """Run a permission-checked git command inside CIERI_WORKSPACE (never through a shell)."""
    cmd_str = re.sub(r"^\s*git\s+", "", command.strip(), flags=re.I)
    allowed, reason = check_command_permission(cmd_str, kind="git")
    if not allowed:
        return f"BLOCKED ({get_permission_level()}): {reason}"
    try:
        proc = subprocess.run(["git"] + _split_args(cmd_str), cwd=_workspace(), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=30, stdin=subprocess.DEVNULL)
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()[:4000]
        return f"exit={proc.returncode} (level={get_permission_level()})\n{out or '(no output)'}"
    except Exception as exc:
        return f"error: git failed: {exc}"


# Below full there is no shell: one plain command, run directly. Operators would chain other programs.
_SHELL_META = re.compile(r"[&|;<>`^%\r\n]|\$\(")
_SF_READONLY = {"check", "--version", "version"}
_SF_SAFE = _SF_READONLY | {"build", "fmt", "lint", "doc"}  # `sf run` / `sf test` execute code unsandboxed: full only


def _shell_builtin(argv: list[str]) -> str | None:
    """ls/dir, cat/type, pwd and echo are answered in-process, inside the workspace jail."""
    name = argv[0].lower()
    args = [a for a in argv[1:] if not a.startswith(("-", "/"))]
    if name in ("ls", "dir"):
        return list_files(args[0] if args else ".")
    if name in ("cat", "type"):
        return read_file_tool(args[0]) if args else "error: usage: cat <file>"
    if name == "pwd":
        return str(_workspace())
    if name == "echo":
        return " ".join(argv[1:])
    return None


def _shell_permission(argv: list[str], level: str) -> tuple[bool, str]:
    name = Path(argv[0]).name.lower().removesuffix(".exe")
    if name == "sf":
        sub = argv[1].lower() if len(argv) > 1 else ""
        allowed = _SF_SAFE if level == "safe" else _SF_READONLY
        if sub in allowed:
            return True, ""
        return False, f"'sf {sub}' is not allowed at level '{level}' (run code with the sandboxed run_salivo tool, or set CIERI_PERMISSION_LEVEL=full)"
    if name == "python" and argv[1:] in (["--version"], ["-V"]):
        return True, ""
    if name in ("whoami", "where"):
        return True, ""
    return False, (f"'{name}' is not allowed at level '{level}': below 'full' only ls/dir, cat/type, pwd, echo, where, whoami, "
                   f"python --version, git and sf {'/'.join(sorted(_SF_SAFE if level == 'safe' else _SF_READONLY))} run")


def run_shell(command: str) -> str:
    """Run a permission-checked command inside CIERI_WORKSPACE. Only level full gets a real shell."""
    cmd = " ".join(command.strip().split())
    level = get_permission_level()
    if not cmd:
        return "error: empty command"
    if _HARD_BLOCK_RE.search(cmd):
        return f"BLOCKED ({level}): blocked hard-destructive system command"
    try:
        if level == "full":
            proc = subprocess.run(command, cwd=_workspace(), shell=True, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=30, stdin=subprocess.DEVNULL)
        else:
            if _SHELL_META.search(command):
                return f"BLOCKED ({level}): shell operators (& | ; < > ` ^ % $( ) need level 'full'; send one plain command"
            argv = _split_args(command)
            if argv[0].lower() == "git":
                return git_command(command)
            builtin = _shell_builtin(argv)
            if builtin is not None:
                return builtin
            allowed, reason = _shell_permission(argv, level)
            if not allowed:
                return f"BLOCKED ({level}): {reason}"
            exe = shutil.which(argv[0])
            if not exe or (os.name == "nt" and not exe.lower().endswith(".exe")):
                return f"error: '{argv[0]}' is not an installed program"
            proc = subprocess.run([exe] + argv[1:], cwd=_workspace(), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=30, stdin=subprocess.DEVNULL)
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()[:4000]
        return f"exit={proc.returncode} (level={level})\n{out or '(no output)'}"
    except subprocess.TimeoutExpired:
        return "error: shell command timed out (30s)"
    except Exception as exc:
        return f"error: shell failed: {exc}"


# ------------------------------------------------------------------ media (writes files; Python frames run in-process)
def _media_generate_pdf(output_path: str, title: str, content: str) -> str:
    _, err = _writable(output_path)
    return err or generate_pdf(output_path, title, content)


def _media_render_image(output_path: str, code: str, width: str = "1280", height: str = "720") -> str:
    _, err = _writable(output_path)
    return err or render_html_image(output_path, code, width, height)


def _media_render_animation(output_path: str, code: str, width: str = "640", height: str = "360",
                            fps: str = "20", duration_s: str = "2") -> str:
    _, err = _writable(output_path)
    if err:
        return err
    if not is_html_code(code) and get_permission_level() != "full":
        return (f"BLOCKED ({get_permission_level()}): a Python draw_frame script runs unsandboxed, so it needs level 'full'. "
                "Use HTML/Canvas with window.renderFrame(t) instead.")
    return render_animation_or_video(output_path, code, width, height, fps, duration_s)


# ------------------------------------------------------------------ smartenup patcher
PATCHER_SCRIPT = Path(os.environ.get(
    "CIERI_PATCHER_PATH",
    str(Path.home() / ".gemini" / "config" / "skills" / "smartenup" / "scripts" / "patcher.py"),
))


def patch_file(path: str, start_anchor: str, end_anchor: str, replacement: str) -> str:
    """Patch a workspace file with the deterministic smartenup patcher (unique anchors, atomic swap).
    A .sal file that passed sf check on its own must still pass after the patch."""
    target, err = _writable(path)
    if err:
        return err
    if not target.is_file():
        return f"error: file not found: {path}"
    if not PATCHER_SCRIPT.is_file():
        return f"error: smartenup patcher not found at {PATCHER_SCRIPT} (set CIERI_PATCHER_PATH)"

    if target.suffix.lower() == ".sal":
        orig = target.read_text(encoding="utf-8")
        s_idx = orig.find(start_anchor)
        e_idx = orig.find(end_anchor, s_idx + len(start_anchor)) if s_idx >= 0 else -1
        if s_idx >= 0 and e_idx >= 0:
            candidate = orig[:s_idx] + replacement + orig[e_idx + len(end_anchor):]
            # Files that import sibling modules cannot be checked alone: compare against the original instead
            if sandboxed_check_salivo(orig, backend="kiln")["status"] == "OK":
                chk = sandboxed_check_salivo(candidate, backend="kiln")
                if chk["status"] != "OK":
                    return f"error: Salivo pre-patch check failed ({chk['status']}): {chk['message']}"

    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
        tf.write(replacement)
        patch_path = Path(tf.name)
    try:
        cmd = [os.environ.get("PYTHON", "python"), str(PATCHER_SCRIPT), "--target", str(target),
               "--start", start_anchor, "--end", end_anchor, "--patch-file", str(patch_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            return f"error: patcher failed:\n{out[:1200]}"
        # Remove smartenup's temporary .bak file after a verified atomic swap so git repos stay spotless
        target.with_suffix(target.suffix + ".bak").unlink(missing_ok=True)
        return f"OK: patched {path}\n{out[:1500]}"
    except Exception as e:
        return f"error: patch_file exception: {e}"
    finally:
        patch_path.unlink(missing_ok=True)


# ------------------------------------------------------------------ registry
def _schema(name, description, **params):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
                       "required": list(params)}}}


TOOLS = {
    "calculator": (calculator, _schema("calculator", "Exact arithmetic. Use for any calculation instead of doing math in your head.",
                                       expression="Math expression, e.g. 17 * 23 or sqrt(2) ** 3")),
    "current_time": (current_time, _schema("current_time", "The current local date and time.")),
    "web_search": (web_search, _schema("web_search", "Search the whole internet and read the top pages; pass a URL to read that page.",
                                       query="Search words, or a full URL to open")),
    "check_salivo": (check_salivo, _schema("check_salivo", "Parse and type-check Salivo code with sf check (the code is not run).",
                                           code="Complete Salivo source code")),
    "run_salivo": (run_salivo, _schema("run_salivo", "Build Salivo code with Kiln (network denied) and run it in a sandbox (Low integrity, Job Object, timeout); returns exit code, stdout and errors.",
                                       code="Complete Salivo source code")),
    "list_files": (list_files, _schema("list_files", "List files and folders in a directory inside the workspace.",
                                       directory="Relative directory path inside the workspace")),
    "repo_map": (repo_map_tool, _schema("repo_map", "Return an Aider-style compact structural map of files and top-level symbols inside the workspace.",
                                        directory="Relative directory path inside the workspace")),
    "read_file": (read_file_tool, _schema("read_file", "Read numbered lines from a file inside the workspace.",
                                           path="Relative file path inside the workspace",
                                           start_line="First line number (1-indexed)",
                                           end_line="Last line number (inclusive, max 200 lines)")),
    "search_code": (search_code, _schema("search_code", "Search workspace source files for a literal text match.",
                                         query="Text or symbol name to search for")),
    "git_command": (git_command, _schema("git_command", "Run a permission-gated git command inside the workspace (CIERI_PERMISSION_LEVEL: readonly | safe | full).",
                                         command="Git subcommand and args, e.g. 'status' or 'diff --stat'")),
    "run_shell": (run_shell, _schema("run_shell", "Run a permission-gated terminal/shell command inside the workspace (CIERI_PERMISSION_LEVEL: readonly | safe | full).",
                                     command="Shell command to execute inside the workspace")),
    "write_file": (write_file, _schema("write_file", "Create a NEW file inside the workspace (use patch_file to change an existing file).",
                                       path="Relative path of the new file inside the workspace",
                                       content="Complete file content")),
    "generate_pdf": (_media_generate_pdf, _schema("generate_pdf", "Generate a real PDF document inside the workspace from Markdown text or HTML/CSS.",
                                           output_path="Relative .pdf path inside the workspace",
                                           title="Document title",
                                           content="Markdown or HTML/CSS body content")),
    "render_html_image": (_media_render_image, _schema("render_html_image", "Render HTML/CSS/SVG/Canvas code into a crisp PNG image inside the workspace.",
                                                     output_path="Relative .png path inside the workspace",
                                                     code="Complete HTML/CSS, SVG, or Canvas code",
                                                     width="Width in pixels (e.g. 1280)",
                                                     height="Height in pixels (e.g. 720)")),
    "render_animation_or_video": (_media_render_animation, _schema("render_animation_or_video", "Render an animated GIF clip or H.264 MP4 video from HTML/Canvas (optional window.renderFrame(t)); a Python draw_frame(t, width, height) script needs permission level full.",
                                                                     output_path="Relative .gif or .mp4 path inside the workspace",
                                                                     code="HTML/Canvas animation or Python script defining draw_frame(t, width, height)",
                                                                     width="Width in pixels (e.g. 640)",
                                                                     height="Height in pixels (e.g. 360)",
                                                                     fps="Frames per second (e.g. 20)",
                                                                     duration_s="Duration in seconds (max 15)")),
    "patch_file": (patch_file, _schema("patch_file", "Atomically patch a file inside the workspace using smartenup unique start/end anchors (validates syntax & prevents truncation).",
                                 path="Relative file path inside the workspace",
                                 start_anchor="Unique starting line(s) of the block to replace",
                                 end_anchor="Unique ending line(s) (include 1 line before closing brace)",
                                 replacement="Exact replacement code")),
    "remember": (remember, _schema("remember", "Save a fact about the user to long-term memory when they ask you to remember it.",
                                   fact="The fact in the user's own words, e.g. I prefer short answers")),
}
SCHEMAS = [schema for _, schema in TOOLS.values()]


def run_tool(name: str, arguments: dict) -> str:
    if name not in TOOLS:
        return f"error: unknown tool {name}"
    func, schema = TOOLS[name]
    required = schema["function"]["parameters"]["required"]
    try:
        return func(*[str(arguments[k]) for k in required])
    except KeyError as e:
        return f"error: missing argument {e}"


if __name__ == "__main__":
    assert calculator("17 * 23") == "17 * 23 = 391", calculator("17 * 23")
    assert calculator("2^10") == "2^10 = 1024"
    assert calculator("sqrt(16) + 1") == "sqrt(16) + 1 = 5"
    assert calculator("__import__('os')").startswith("error")
    assert calculator("9 ** 99999").startswith("error")
    assert run_tool("nope", {}).startswith("error")
    from PIL import Image, ImageDraw
    import io
    img = Image.new("RGB", (640, 200), "white")
    ImageDraw.Draw(img).text((20, 70), "INVOICE TOTAL 4250", fill="black", font_size=40)
    buf = io.BytesIO(); img.save(buf, "PNG")
    seen = read_image(base64.b64encode(buf.getvalue()).decode(), "test.png")
    assert "INVOICE" in seen and "640x200" in seen, seen
    assert "OK" in check_salivo('module t;\n\n><salivo.std.core::{outln};\n\npub func main() -> int {\n    outln("hi");\n    return 0;\n}\n')
    assert "error" in check_salivo("pub func main() -> int { return x; }").lower()
    assert "Sandbox Security Violation" in check_salivo('pub func main() -> int { let x = "\\\\.\\PhysicalDrive0"; return 0; }')
    print("tools self-check passed")
