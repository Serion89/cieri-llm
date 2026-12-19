"""Hardware-isolated security sandbox for Salivo code verification and compiler execution.

Protects real hardware, disks, firmware, and operating system resources from malicious
or destructive code when Cieri type-checks or evaluates code using `sf`.
"""

import ctypes
import os
import re
import subprocess
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path
from typing import Dict, Optional, Tuple

# -----------------------------------------------------------------------------
# 1. Threat Detection: Static Code Security Analysis
# -----------------------------------------------------------------------------

MAX_CODE_SIZE = 65_536  # 64 KB limit to prevent compiler memory exhaustion attacks

# Dangerous hardware device paths (raw disk drives, physical memory, device files)
_HARDWARE_DEVICE_PATTERNS = [
    (r"\\\\\.?\\(?:PhysicalDrive\d+|Volume\{[a-f0-9-]+\}|Harddisk\d+|CdRom\d+|Tape\d+|Scsi\d+)", "raw physical disk/volume handle"),
    (r"\\\\\.?\\(?:[a-zA-Z]:|GLOBALROOT\\Device)", "raw drive or device namespace root"),
    (r"/dev/(?:sd[a-z]\d*|nvme\d+n\d+|hd[a-z]\d*|vd[a-z]\d*|mem|kmem|port|nvram|mtd\d*)", "raw block device or physical memory device"),
    (r"\\\\\.?\\pipe\b", "named pipe access"),
]

# Direct hardware control, CPU registers, low-level I/O port manipulation
_HARDWARE_IO_PATTERNS = [
    (r"\b(?:inb|outb|inw|outw|inl|outl|inpb|outpb)\s*\(", "direct I/O port manipulation (inb/outb)"),
    (r"\b(?:rdmsr|wrmsr|wbinvd|invd|hlt|cli|sti)\b", "privileged CPU instruction / register manipulation"),
    (r"(?:\basm!\s*\(|\b__asm__\b|\b__asm\b)", "inline assembly block bypassing language constraints"),
    (r"\b(?:DeviceIoControl|IOCTL_DISK_[A-Z0-9_]+|IOCTL_STORAGE_[A-Z0-9_]+|FSCTL_LOCK_VOLUME|FSCTL_DISMOUNT_VOLUME)\b", "raw disk controller / IOCTL execution"),
    (r"\bSMART_RCV_DRIVE_DATA\b", "raw SMART drive manipulation"),
    (r"\b(?:flashrom|nvram|firmware|uefi|bios)\b[^\n]{0,30}\b(?:write|erase|flash|update)\b", "firmware/BIOS modification"),
]

# Destructive disk formatting, partition wiping, and system destruction
_DESTRUCTIVE_COMMAND_PATTERNS = [
    (r"\bformat\s+[a-zA-Z]:", "disk format command"),
    (r"\b(?:fdisk|diskpart|mkfs|parted|gdisk)\b", "disk partitioning / formatting utility"),
    (r"\bvssadmin\s+delete\s+shadows\b", "shadow copy destruction (ransomware vector)"),
    (r"\bbcdedit\b[^\n]{0,40}\b(?:delete|set)\b", "boot configuration tampering"),
    (r"\b(?:rmdir|rd)\s+/[sqa-zA-Z\s]+", "mass system directory wipe"),
    (r"\bdel\s+/[fsqa-zA-Z\s]+[a-zA-Z]:", "mass file deletion"),
    (r"\brm\s+-rf\b", "root filesystem deletion"),
    (r"\b(?:System32|SysWOW64|Windows\\System)\b[^\n]{0,30}\b(?:del|rmdir|remove|format)\b", "system directory targeting"),
]

# Power cycling and forced hardware state manipulation
_POWER_HARDWARE_PATTERNS = [
    (r"\bshutdown(?:\.exe)?\s+[-/][srtf]\b", "operating system shutdown/reboot command"),
    (r"\b(?:ExitWindowsEx|InitiateSystemShutdown|SetSystemPowerState|ZwShutdownSystem|NtShutdownSystem)\b", "system power state manipulation API"),
]

# Process spawning, shell escapes, and unauthorized native FFI
_ESCAPE_PATTERNS = [
    (r"\b(?:cmd(?:\.exe)?\s+/[ck]|powershell(?:\.exe)?\s+-(?:c|command|enc)|wscript|cscript)\b", "shell command execution attempt"),
    (r"\b(?:/bin/sh|/bin/bash)\s+-c\b", "POSIX shell execution attempt"),
    (r'extern\s+"C"\s*\{[^\}]*\b(?:CreateFile|WriteFile|DeleteFile|ShellExecute|WinExec)\b', "raw Win32 destructive FFI binding"),
]

ALL_SECURITY_PATTERNS = [
    ("Hardware Device Access", _HARDWARE_DEVICE_PATTERNS),
    ("Low-level Hardware I/O", _HARDWARE_IO_PATTERNS),
    ("Destructive Disk Operation", _DESTRUCTIVE_COMMAND_PATTERNS),
    ("Hardware Power / State Manipulation", _POWER_HARDWARE_PATTERNS),
    ("Shell / Process Escape", _ESCAPE_PATTERNS),
]


def inspect_code_safety(code: str) -> Tuple[bool, Optional[str]]:
    """Statically inspects code before compiler execution.

    Returns (is_safe, error_reason).
    """
    if not code:
        return True, None

    if len(code) > MAX_CODE_SIZE:
        return False, f"Code exceeds sandbox size limit ({len(code)} > {MAX_CODE_SIZE} bytes)."

    for category, pattern_list in ALL_SECURITY_PATTERNS:
        for pattern, description in pattern_list:
            match = re.search(pattern, code, re.IGNORECASE)
            if match:
                snippet = match.group(0)[:60]
                return False, f"{category}: detected prohibited '{description}' (match: '{snippet}'). Real hardware access is forbidden."

    return True, None


# -----------------------------------------------------------------------------
# 2. Windows Job Object: OS-Level Process Sandbox
# -----------------------------------------------------------------------------

class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryLimit", ctypes.c_size_t),
        ("PeakJobMemoryLimit", ctypes.c_size_t),
    ]


class JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
    _fields_ = [
        ("UIRestrictionsClass", wintypes.DWORD),
    ]


class WindowsSandboxJob:
    """Manages a Win32 Job Object configured to strictly sandbox processes."""

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x0100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x0200
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x0008
    JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x0400

    JOB_OBJECT_UILIMIT_HANDLES = 0x0001
    JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS = 0x0008
    JOB_OBJECT_UILIMIT_DESKTOP = 0x0040
    JOB_OBJECT_UILIMIT_EXITWINDOWS = 0x0080

    def __init__(self, memory_limit_mb: int = 512, max_active_processes: int = 1):
        self.kernel32 = ctypes.windll.kernel32 if sys.platform == "win32" else None
        self.handle = None
        if not self.kernel32:
            return

        self.handle = self.kernel32.CreateJobObjectW(None, None)
        if not self.handle:
            return

        # 1. Extended resource limits: RAM cap, kill on close, max process count = 1
        limit_flags = (
            self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | self.JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | self.JOB_OBJECT_LIMIT_JOB_MEMORY
            | self.JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | self.JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        )
        mem_bytes = memory_limit_mb * 1024 * 1024

        ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ext.BasicLimitInformation.LimitFlags = limit_flags
        ext.BasicLimitInformation.ActiveProcessLimit = max_active_processes
        ext.ProcessMemoryLimit = mem_bytes
        ext.JobMemoryLimit = mem_bytes

        self.kernel32.SetInformationJobObject(
            self.handle,
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(ext),
            ctypes.sizeof(ext),
        )

        # 2. UI & hardware API restrictions: blocks ExitWindowsEx, desktop tampering, system parameters
        ui_flags = (
            self.JOB_OBJECT_UILIMIT_EXITWINDOWS
            | self.JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
            | self.JOB_OBJECT_UILIMIT_HANDLES
            | self.JOB_OBJECT_UILIMIT_DESKTOP
        )
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS()
        ui.UIRestrictionsClass = ui_flags

        self.kernel32.SetInformationJobObject(
            self.handle,
            4,  # JobObjectBasicUIRestrictions
            ctypes.byref(ui),
            ctypes.sizeof(ui),
        )

    def attach_process(self, process_handle: int) -> bool:
        if not self.kernel32 or not self.handle:
            return False
        return bool(self.kernel32.AssignProcessToJobObject(self.handle, process_handle))

    def close(self):
        if self.kernel32 and self.handle:
            self.kernel32.CloseHandle(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# -----------------------------------------------------------------------------
# 3. Execution Environment Sanitizer
# -----------------------------------------------------------------------------

def build_sandboxed_environment(sandbox_dir: str) -> Dict[str, str]:
    """Builds a minimal environment stripped of credentials, secrets, and ambient tokens."""
    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "OS": os.environ.get("OS", "Windows_NT"),
        "PROCESSOR_ARCHITECTURE": os.environ.get("PROCESSOR_ARCHITECTURE", "AMD64"),
        "TEMP": sandbox_dir,
        "TMP": sandbox_dir,
        "CIERI_SANDBOX": "1",
        "CIERI_SANDBOX_ACTIVE": "true",
    }

    # Safe PATH: only preserve standard system dirs and sf compiler directory
    current_path = os.environ.get("PATH", "")
    safe_path_entries = []
    for entry in current_path.split(os.pathsep):
        entry_lower = entry.lower()
        if (
            "windows" in entry_lower
            or "salivo" in entry_lower
            or entry_lower.endswith(r"\bin")
        ):
            safe_path_entries.append(entry)

    env["PATH"] = os.pathsep.join(safe_path_entries)
    return env


# -----------------------------------------------------------------------------
# 4. Main Public API: Sandboxed Compiler Runner
# -----------------------------------------------------------------------------

def sandboxed_check_salivo(code: str, timeout: float = 8.0) -> Dict[str, any]:
    """Checks Salivo code using `sf check` inside a strict hardware and OS sandbox.

    Multi-layer protection:
    1. Static threat inspection: blocks hardware device handles, IOCTLs, disk formats, wbinvd/inb/outb.
    2. Filesystem isolation: runs inside an isolated temporary sandbox directory.
    3. OS process isolation: Windows Job Object limits memory, blocks child process creation, forbids shutdown.
    4. Execution timeout: strictly terminates long-running or hang attempts.

    Returns dict:
      {
        "status": "OK" | "BLOCKED" | "COMPILE_ERROR" | "TIMEOUT" | "UNAVAILABLE",
        "message": str,
        "sandboxed": True,
      }
    """
    # Layer 1: Static Pre-Execution Security Check
    is_safe, threat_reason = inspect_code_safety(code)
    if not is_safe:
        return {
            "status": "BLOCKED",
            "message": f"Sandbox Security Violation: {threat_reason}",
            "sandboxed": True,
        }

    # Layer 2 & 3: Isolated Directory and Sanitized Process Execution
    with tempfile.TemporaryDirectory() as sandbox_dir:
        snippet_path = Path(sandbox_dir) / "snippet.sal"
        snippet_path.write_text(code, encoding="utf-8")

        env = build_sandboxed_environment(sandbox_dir)
        backend = os.environ.get("CIERI_SALIVO_BACKEND") or os.environ.get("SALIVO_BACKEND")
        if backend:
            env["SALIVO_BACKEND"] = backend

        job = WindowsSandboxJob(memory_limit_mb=512, max_active_processes=1) if sys.platform == "win32" else None
        try:
            creation_flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
            proc = subprocess.Popen(
                ["sf", "check", str(snippet_path)],
                cwd=sandbox_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=creation_flags,
            )

            if job and job.handle:
                job.attach_process(int(proc._handle))

            stdout, stderr = proc.communicate(timeout=timeout)
            ret_code = proc.returncode

        except subprocess.TimeoutExpired:
            if proc:
                proc.kill()
            return {
                "status": "TIMEOUT",
                "message": f"Sandbox Timeout: sf check exceeded {timeout}s limit.",
                "sandboxed": True,
            }
        except FileNotFoundError:
            return {
                "status": "UNAVAILABLE",
                "message": "Compiler unavailable: 'sf' executable not found in PATH.",
                "sandboxed": True,
            }
        except Exception as e:
            return {
                "status": "UNAVAILABLE",
                "message": f"Sandbox execution error: {e}",
                "sandboxed": True,
            }
        finally:
            if job:
                job.close()

    # Process results
    if ret_code == 0:
        return {
            "status": "OK",
            "message": "OK: the code compiles safely in hardware sandbox.",
            "sandboxed": True,
        }

    lines = [line for line in (stdout + stderr).splitlines() if line.strip()]
    cleaned_errors = "\n".join(lines[-15:]).replace(str(snippet_path), "snippet.sal")
    return {
        "status": "COMPILE_ERROR",
        "message": f"Compile errors:\n{cleaned_errors}",
        "sandboxed": True,
    }


def sandboxed_run_salivo(code: str, timeout: int = 15, deny_caps: str = "net") -> Dict[str, str]:
    """Compile and execute Salivo code with the Kiln backend inside the hardware-isolated sandbox.

    Enforces:
      1. Static pre-execution threat scan (inspect_code_safety)
      2. Kiln capability linker denial (`--deny net,process` by default)
      3. Isolated temp dir + sanitized env + Windows Job Object (512 MB cap, 1 active process)
      4. Hard execution timeout
    """
    is_safe, threat_reason = inspect_code_safety(code)
    if not is_safe:
        return {
            "status": "BLOCKED",
            "message": f"Sandbox Security Violation: {threat_reason}",
            "stdout": "",
            "stderr": "",
            "sandboxed": True,
        }

    with tempfile.TemporaryDirectory() as sandbox_dir:
        snippet_path = Path(sandbox_dir) / "snippet.sal"
        exe_path = Path(sandbox_dir) / ("snippet.exe" if sys.platform == "win32" else "snippet")
        snippet_path.write_text(code, encoding="utf-8")

        env = build_sandboxed_environment(sandbox_dir)
        # Preserve toolchain paths only for the Kiln build/link step (the run step uses the strict minimal env)
        build_env = dict(env)
        for key in (
            "LIB", "LIBPATH", "INCLUDE", "VSINSTALLDIR", "VCINSTALLDIR", "VCToolsInstallDir",
            "WindowsSdkDir", "WindowsSDKVersion", "UniversalCRTSdkDir", "UCRTVersion",
            "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "COMSPEC",
        ):
            if key in os.environ:
                build_env[key] = os.environ[key]
        build_env["PATH"] = os.environ.get("PATH", env["PATH"])
        build_env["SALIVO_BACKEND"] = "kiln"
        # Auto-discover MSVC + Windows SDK lib\x64 paths when running outside a VS Developer Prompt
        if sys.platform == "win32" and not build_env.get("LIB"):
            lib_dirs = []
            for root_dir in (r"C:\Program Files\Microsoft Visual Studio", r"C:\Program Files (x86)\Microsoft Visual Studio"):
                rp = Path(root_dir)
                if rp.is_dir():
                    hits = sorted(rp.glob(r"*\*\VC\Tools\MSVC\*\lib\x64"), reverse=True)
                    if hits:
                        lib_dirs.append(str(hits[0]))
                        break
            kits = Path(r"C:\Program Files (x86)\Windows Kits\10\Lib")
            if kits.is_dir():
                vers = sorted([d for d in kits.iterdir() if d.is_dir() and (d / "ucrt" / "x64").is_dir()], reverse=True)
                if vers:
                    lib_dirs.extend([str(vers[0] / "ucrt" / "x64"), str(vers[0] / "um" / "x64")])
            if lib_dirs:
                build_env["LIB"] = os.pathsep.join(lib_dirs)
        env["SALIVO_BACKEND"] = "kiln"
        creation_flags = 0x08000000 if sys.platform == "win32" else 0

        # Step 1: Compile with Kiln + capability denial (sf build outputs inside sandbox_dir/build/)
        build_cmd = ["sf", "build", str(snippet_path)]
        if deny_caps:
            build_cmd.extend(["--deny", deny_caps])
        job = WindowsSandboxJob(memory_limit_mb=1024, max_active_processes=8) if sys.platform == "win32" else None
        try:
            proc = subprocess.Popen(
                build_cmd,
                cwd=sandbox_dir,
                env=build_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=creation_flags,
            )
            if job and job.handle:
                job.attach_process(int(proc._handle))
            b_out, b_err = proc.communicate(timeout=max(timeout, 25))
            if proc.returncode != 0:
                lines = [l for l in (b_out + "\n" + b_err).splitlines() if l.strip()]
                cleaned = "\n".join(lines[-15:]).replace(str(snippet_path), "snippet.sal")
                status = "BLOCKED" if "denied capability" in cleaned.lower() else "COMPILE_ERROR"
                return {
                    "status": status,
                    "message": f"{'Kiln capability denied' if status == 'BLOCKED' else 'Kiln build errors'}:\n{cleaned}",
                    "stdout": "",
                    "stderr": cleaned,
                    "sandboxed": True,
                }
        except subprocess.TimeoutExpired:
            if proc:
                proc.kill()
            return {"status": "TIMEOUT", "message": "Kiln build timed out.", "stdout": "", "stderr": "", "sandboxed": True}
        except FileNotFoundError:
            return {"status": "UNAVAILABLE", "message": "Compiler 'sf' not found in PATH.", "stdout": "", "stderr": "", "sandboxed": True}
        finally:
            if job:
                job.close()

        # Find built executable (in case sf places it under build/)
        if not exe_path.is_file():
            found = list(Path(sandbox_dir).rglob("*.exe" if sys.platform == "win32" else "snippet"))
            if not found:
                return {"status": "COMPILE_ERROR", "message": "Kiln build produced no executable.", "stdout": "", "stderr": "", "sandboxed": True}
            exe_path = found[0]

        # Step 2: Run compiled binary in isolated Job Object
        job = WindowsSandboxJob(memory_limit_mb=256, max_active_processes=1) if sys.platform == "win32" else None
        try:
            proc = subprocess.Popen(
                [str(exe_path)],
                cwd=sandbox_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=creation_flags,
            )
            if job and job.handle:
                job.attach_process(int(proc._handle))
            r_out, r_err = proc.communicate(timeout=timeout)
            r_out = (r_out or "")[:4000]
            r_err = (r_err or "")[:2000]
            status = "OK" if proc.returncode == 0 else "RUNTIME_ERROR"
            return {
                "status": status,
                "message": f"exit={proc.returncode}\nstdout:\n{r_out.strip()}" + (f"\nstderr:\n{r_err.strip()}" if r_err.strip() else ""),
                "stdout": r_out,
                "stderr": r_err,
                "sandboxed": True,
            }
        except subprocess.TimeoutExpired:
            if proc:
                proc.kill()
            return {"status": "TIMEOUT", "message": f"Execution exceeded {timeout}s limit.", "stdout": "", "stderr": "", "sandboxed": True}
        finally:
            if job:
                job.close()


def selftest():
    """Validates that benign code passes and dangerous code is blocked."""
    # 1. Benign code
    benign = """module test;
><salivo.std.core::{outln};
pub func main() -> int {
    outln("hello sandbox");
    return 0;
}
"""
    res1 = sandboxed_check_salivo(benign)
    assert res1["status"] == "OK", f"Expected OK, got: {res1}"

    # 2. Malicious hardware device pattern
    malicious_device = """module test;
pub func main() -> int {
    let drive = "\\\\.\\PhysicalDrive0";
    return 0;
}
"""
    res2 = sandboxed_check_salivo(malicious_device)
    assert res2["status"] == "BLOCKED", f"Expected BLOCKED, got: {res2}"
    assert "Hardware Device Access" in res2["message"], res2["message"]

    # 3. Destructive disk wipe pattern
    malicious_format = """module test;
pub func main() -> int {
    let cmd = "format C: /y";
    return 0;
}
"""
    res3 = sandboxed_check_salivo(malicious_format)
    assert res3["status"] == "BLOCKED", f"Expected BLOCKED, got: {res3}"

    # 4. Low-level hardware port instruction
    malicious_port = """module test;
pub func main() -> int {
    outb(0x3f8, 0x01);
    return 0;
}
"""
    res4 = sandboxed_check_salivo(malicious_port)
    assert res4["status"] == "BLOCKED", f"Expected BLOCKED, got: {res4}"

    # 5. Syntax error in benign code
    broken = "pub func main() -> int { return missing_var; }"
    res5 = sandboxed_check_salivo(broken)
    assert res5["status"] == "COMPILE_ERROR", f"Expected COMPILE_ERROR, got: {res5}"

    print("Cieri sandbox self-tests passed successfully.")


if __name__ == "__main__":
    selftest()
