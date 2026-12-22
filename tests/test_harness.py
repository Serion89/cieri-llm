"""Harness tests that need no GPU or model weights: permission gates, workspace jail, sandbox, stdlib hints,
engine helpers. Run: python -m pytest tests/test_harness.py -q   (needs `sf` on PATH; Windows for the run sandbox)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cieri"))
sys.path.insert(0, str(ROOT / "scripts"))

import sandbox  # noqa: E402
import stdlib_rag  # noqa: E402
import tools  # noqa: E402

WIN = sys.platform == "win32"
HELLO = 'module t;\n><salivo.std.core::{outln};\npub func main() -> int {\n    outln("hello sandbox");\n    return 0;\n}\n'


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("CIERI_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("CIERI_PERMISSION_LEVEL", "safe")
    tools.set_request_permission(None)
    (tmp_path / "notes.md").write_text("hello\n", encoding="utf-8")
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    yield tmp_path
    tools.set_request_permission(None)


# ------------------------------------------------------------------ permission ceiling
def test_client_can_only_lower_the_level(monkeypatch):
    monkeypatch.setenv("CIERI_PERMISSION_LEVEL", "safe")
    tools.set_request_permission("full")
    assert tools.get_permission_level() == "safe"
    tools.set_request_permission("readonly")
    assert tools.get_permission_level() == "readonly"
    monkeypatch.setenv("CIERI_PERMISSION_LEVEL", "full")
    tools.set_request_permission(None)
    assert tools.get_permission_level() == "full"
    tools.set_request_permission("bogus")
    assert tools.get_permission_level() == "full"
    tools.set_request_permission(None)


# ------------------------------------------------------------------ shell
@pytest.mark.parametrize("cmd", [
    'python -c "print(1)"', "python script.py", "pytest", "sf run app.sal", "sf test",
    "echo hi & whoami", "dir | findstr x", "type notes.md > out.txt", "echo %USERPROFILE%", "powershell -c ls",
])
def test_safe_shell_blocks_code_execution_and_chaining(workspace, cmd):
    assert tools.run_shell(cmd).startswith("BLOCKED"), cmd


def test_safe_shell_allows_plain_inspection(workspace):
    assert "notes.md" in tools.run_shell("dir")
    assert "hello" in tools.run_shell("type notes.md")
    assert tools.run_shell("sf --version").startswith("exit=0")


def test_readonly_shell_denies_builds(workspace):
    tools.set_request_permission("readonly")
    assert tools.run_shell("sf build app.sal").startswith("BLOCKED")
    assert tools.run_shell("sf --version").startswith("exit=0")


def test_hard_block_even_at_full(workspace, monkeypatch):
    monkeypatch.setenv("CIERI_PERMISSION_LEVEL", "full")
    # matches the hard-block pattern, yet would only print text if the gate ever failed
    assert tools.run_shell("echo format C: /q").startswith("BLOCKED")


def test_shell_cannot_read_secrets(workspace):
    assert "API_KEY" not in tools.run_shell("type .env")
    assert "API_KEY" not in tools.read_file_tool(".env")
    assert tools.search_code("API_KEY").startswith("No matches")


# ------------------------------------------------------------------ git
@pytest.mark.parametrize("cmd", [
    "-c core.hooksPath=evil commit -m x", "diff --output=../leak.txt", "-C .. status", "push", "push --force",
    "reset --hard", "clean -fd", "config core.hooksPath evil", "--git-dir=../x status",
])
def test_safe_git_blocks_escapes(workspace, cmd):
    ok, _ = tools.check_command_permission(cmd)
    assert not ok, cmd


def test_readonly_git_only_lists(workspace):
    tools.set_request_permission("readonly")
    assert tools.check_command_permission("branch -a")[0]
    assert tools.check_command_permission("status")[0]
    assert not tools.check_command_permission("branch newbranch")[0]
    assert not tools.check_command_permission("commit -m x")[0]


# ------------------------------------------------------------------ writes
def test_write_file_creates_only_new_files(workspace):
    assert tools.write_file("src/new.md", "x").startswith("OK")
    assert (workspace / "src" / "new.md").read_text() == "x"
    assert "already exists" in tools.write_file("notes.md", "y")


@pytest.mark.parametrize("path", [".git/hooks/pre-commit", "../escape.txt", ".env"])
def test_write_file_refuses_dangerous_paths(workspace, path):
    assert not tools.write_file(path, "x").startswith("OK"), path


def test_write_file_refused_at_readonly(workspace):
    tools.set_request_permission("readonly")
    assert tools.write_file("a.md", "x").startswith("BLOCKED")
    assert tools.patch_file("notes.md", "hello", "hello", "bye").startswith("BLOCKED")


def test_harness_source_is_protected_below_full(monkeypatch):
    monkeypatch.setenv("CIERI_WORKSPACE", str(ROOT))
    monkeypatch.setenv("CIERI_PERMISSION_LEVEL", "safe")
    assert tools.write_file("cieri/evil.py", "x").startswith("BLOCKED")
    assert not (ROOT / "cieri" / "evil.py").exists()


def test_media_python_needs_full(workspace):
    out = tools.run_tool("render_animation_or_video", {"output_path": "a.gif", "code": "def draw_frame(t, w, h): pass",
                                                       "width": "64", "height": "64", "fps": "2", "duration_s": "1"})
    assert out.startswith("BLOCKED")


# ------------------------------------------------------------------ web
@pytest.mark.parametrize("url,public", [
    ("http://127.0.0.1:4242/", False), ("http://localhost:8080/api/chat", False), ("http://169.254.169.254/latest", False),
    ("http://10.0.0.1/", False), ("http://192.168.1.1/", False), ("file:///C:/Windows/win.ini", False), ("http://8.8.8.8/", True),
])
def test_ssrf_guard(url, public):
    assert tools.host_is_public(url) is public


def test_model_chosen_url_cannot_reach_localhost():
    assert "could not open" in tools.web_search("http://127.0.0.1:4242/")


# ------------------------------------------------------------------ sandbox
def test_check_statuses():
    assert sandbox.sandboxed_check_salivo(HELLO)["status"] == "OK"
    assert sandbox.sandboxed_check_salivo("pub func main() -> int { return missing; }")["status"] == "COMPILE_ERROR"
    assert sandbox.sandboxed_check_salivo('pub func main() -> int { let c = "format C: /y"; return 0; }')["status"] == "BLOCKED"


@pytest.mark.skipif(not WIN, reason="the run sandbox needs Windows")
class TestRunSandbox:
    def test_runs_and_captures_stdout(self):
        res = sandbox.sandboxed_run_salivo(HELLO)
        assert res["status"] == "OK" and "hello sandbox" in res["stdout"], res

    def test_runtime_panic_is_reported(self):
        code = ('module t;\n><salivo.std.core::{outln};\npub func main() -> int {\n    let mut i = 0;\n'
                '    while (i < 3) { i = i + 1; }\n    let z: int = 10 / (i - 3);\n    outln($"{z:str}");\n    return 0;\n}\n')
        res = sandbox.sandboxed_run_salivo(code)
        assert res["status"] == "RUNTIME_ERROR" and "division by zero" in res["message"], res

    def test_infinite_loop_times_out(self):
        code = 'module t;\npub func main() -> int {\n    let mut i = 0;\n    while (true) { i = i + 1; }\n    return i;\n}\n'
        assert sandbox.sandboxed_run_salivo(code, timeout=3)["status"] == "TIMEOUT"

    def test_program_has_no_network(self):
        # Kiln's --deny net misses the runtime's ordinal WS2_32 imports, so the AppContainer must stop this
        import socket
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        code = ('module t;\n><salivo.std.core::{outln};\n><salivo.std.net::{tcpconnect};\npub func main() -> int {\n'
                f'    let c = tcpconnect({port});\n'
                '    if (c.is_ok) { outln("connected"); } else { outln("no network"); }\n    return 0;\n}\n')
        try:
            res = sandbox.sandboxed_run_salivo(code, timeout=5)
        finally:
            listener.close()
        # connect fails, or hangs because the AppContainer's packets are dropped: either way nothing gets through
        assert res["status"] in ("OK", "BLOCKED", "TIMEOUT"), res
        assert "connected" not in res["stdout"], res

    def test_program_writes_only_inside_its_folder(self, tmp_path):
        # tmp_path is an ordinary (Medium integrity) folder outside the sandbox, like the user's own files
        target = tmp_path / "probe.txt"
        path = str(target).replace("\\", "/")
        code = ('module t;\n><salivo.std.core::{outln};\n><salivo.std.io::{writeStr};\npub func main() -> int {\n'
                '    let inside = writeStr("inside.txt", "ok");\n'
                f'    let outside = writeStr("{path}", "escaped");\n'
                '    if (inside.is_ok) { outln("inside ok"); }\n    if (outside.is_ok) { outln("outside ok"); }\n    return 0;\n}\n')
        res = sandbox.sandboxed_run_salivo(code)
        assert res["status"] == "OK", res
        assert "inside ok" in res["stdout"] and "outside ok" not in res["stdout"], res
        assert not target.exists()

    def test_backend_gap_is_distinguished(self):
        code = ('module t;\n><salivo.std.core::{outln};\n><salivo.std.collections::{Vec, vecNew, push, get};\n'
                'pub func main() -> int {\n    let mut v: Vec<int> = vecNew();\n    v = push(v, 3);\n    let x = get(v, 0);\n'
                '    outln($"{x:str}");\n    return 0;\n}\n')
        assert sandbox.sandboxed_check_salivo(code)["status"] == "OK"
        assert sandbox.sandboxed_run_salivo(code)["status"] in ("BACKEND_GAP", "OK")  # OK once Stage 3 infers `get`


# ------------------------------------------------------------------ stdlib hints
def test_suggest_fixes_uses_real_exports():
    hints = "\n".join(stdlib_rag.suggest_fixes(
        "Module 'salivo.std.collections' has no symbol 'vec_new'\nModule 'salivo.std.core' has no symbol 'abs'\n"
        "Undeclared variable 'outlnn'\nUndeclared variable 'sqrt'\ncannot determine storage type for binding 'x'"))
    assert "`vecNew`" in hints and "salivo.std.math" in hints and "`outln`" in hints and "let x: int" in hints


# ------------------------------------------------------------------ engine helpers (imports llama_cpp, loads no model)
@pytest.fixture(scope="module")
def engine():
    return pytest.importorskip("engine_server")


def test_http_request_lines_are_refused(engine):
    assert engine.HTTP_REQUEST_LINE.match("POST /api/chat HTTP/1.1")
    assert engine.HTTP_REQUEST_LINE.match("GET /run_shell?x=1 HTTP/1.0")
    assert not engine.HTTP_REQUEST_LINE.match('{"messages": [{"role": "user", "content": "GET / HTTP/1.1"}]}')
    assert not engine.HTTP_REQUEST_LINE.match("what is GET in HTTP/1.1?")


def test_autofix_mut_and_increment(engine):
    code = "let i = 0;\ni++;"
    err = ("'i' is reassigned here but declared immutable: declare it 'let mut i' (declared on line 1)\n"
           "Line 2, Col 2: '++' is not supported")
    fixed, applied = engine.autofix_salivo(code, err)
    assert fixed == "let mut i = 0;\ni += 1;" and len(applied) == 2


def test_autofix_semicolon_after_declaration(engine):
    code = "module app.main;\n\n><salivo.std.core::{outln};\n\npub enum Mode { Fast, Slow };\n\npub func main() -> int {\n    return 0;\n}\n"
    err = engine.tools.check_salivo(code)
    fixed, applied = engine.autofix_salivo(code, err)
    assert applied and "pub enum Mode { Fast, Slow }\n" in fixed
    assert engine.tools.check_salivo(fixed).startswith("OK")


def test_autofix_match_arm_arrow(engine):
    code = ("module app.main;\n><salivo.std.core::{outln};\npub enum Mode { Fast, Slow }\n"
            "pub func score(m: Mode) -> int {\n    match m {\n        Mode::Fast -> 1,\n        Mode::Slow -> 2,\n    }\n}\n"
            "pub func main() -> int {\n    let s = score(Mode::Fast);\n    outln($\"{s:str}\");\n    return 0;\n}\n")
    err = engine.tools.check_salivo(code)
    fixed, applied = engine.autofix_salivo(code, err)
    assert "Mode::Fast => 1" in fixed and "-> int" in fixed, (err, fixed)
    assert engine.tools.check_salivo(fixed).startswith("OK"), engine.tools.check_salivo(fixed)


def test_verify_runs_programs(engine):
    status, msg, _ = engine.verify_salivo(HELLO)
    assert status == ("ok" if WIN else "ok_unrun"), msg
    status, msg, _ = engine.verify_salivo("pub func main() -> int { return missing; }")
    assert status == "check"


def test_repair_message_carries_stdlib_hints(engine):
    msg = engine.repair_message("check", "Module 'salivo.std.core' has no symbol 'abs'", 1, ["earlier error"])
    assert "salivo.std.math" in msg and "earlier error" in msg and "1/3" in msg


def test_link_filter_drops_invented_salivo_docs(engine):
    f = engine.StreamLinkFilter([{"role": "user", "content": "hi"}], strict_salivo=True)
    out = f.feed("See [the docs](https://salivolang.org/docs/vec) now.") + f.flush()
    assert "salivolang.org" not in out and "the docs" in out


def test_parse_request_keeps_permission_request(engine):
    req = engine.parse_request('{"messages": [{"role": "user", "content": "hi"}], "permission_level": "full"}')
    assert req[-1]["permission_level"] == "full"  # handle_client clamps it to the ceiling via tools.set_request_permission
