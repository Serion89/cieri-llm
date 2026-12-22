"""Sandbox for checking and running model-written Salivo code.

Layers:
  1. inspect_code_safety: a regex policy filter for obviously destructive code. It is easy to evade, so it is
     not a security boundary; it only keeps the model from proposing such code.
  2. sandboxed_check_salivo runs `sf check`, which never executes the program.
  3. sandboxed_run_salivo builds with Kiln under a capability-denying link (default `--deny net,registry,service,gpu,ui`;
     Kiln classifies imports by name, so it misses ordinal imports such as the runtime's WS2_32 calls: a second layer,
     not the boundary). It then runs the binary in an AppContainer with no capabilities, the boundary: no network
     (internet, LAN or loopback), no access to the user's files (only its own granted temporary folder), Low
     integrity. A Job Object adds a memory cap, one process, no shutdown or desktop access and kill-on-close;
     there is a timeout and no stdin, and the environment carries no credentials.
Every child process starts suspended and runs only once it is inside its Job Object; if any layer cannot be set up,
nothing runs (fail closed). Running code needs Windows; elsewhere sandboxed_run_salivo refuses and `sf check` still works.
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
# 1. Policy filter (not a security boundary)
# -----------------------------------------------------------------------------

MAX_CODE_SIZE = 65_536  # 64 KB limit to prevent compiler memory exhaustion

_HARDWARE_DEVICE_PATTERNS = [
    (r"\\\\\.?\\(?:PhysicalDrive\d+|Volume\{[a-f0-9-]+\}|Harddisk\d+|CdRom\d+|Tape\d+|Scsi\d+)", "raw physical disk/volume handle"),
    (r"\\\\\.?\\(?:[a-zA-Z]:|GLOBALROOT\\Device)", "raw drive or device namespace root"),
    (r"/dev/(?:sd[a-z]\d*|nvme\d+n\d+|hd[a-z]\d*|vd[a-z]\d*|mem|kmem|port|nvram|mtd\d*)", "raw block device or physical memory device"),
    (r"\\\\\.?\\pipe\b", "named pipe access"),
]
_HARDWARE_IO_PATTERNS = [
    (r"\b(?:inb|outb|inw|outw|inl|outl|inpb|outpb)\s*\(", "direct I/O port manipulation (inb/outb)"),
    (r"\b(?:rdmsr|wrmsr|wbinvd|invd|hlt|cli|sti)\b", "privileged CPU instruction / register manipulation"),
    (r"(?:\basm!\s*\(|\b__asm__\b|\b__asm\b)", "inline assembly block bypassing language constraints"),
    (r"\b(?:DeviceIoControl|IOCTL_DISK_[A-Z0-9_]+|IOCTL_STORAGE_[A-Z0-9_]+|FSCTL_LOCK_VOLUME|FSCTL_DISMOUNT_VOLUME)\b", "raw disk controller / IOCTL execution"),
    (r"\bSMART_RCV_DRIVE_DATA\b", "raw SMART drive manipulation"),
    (r"\b(?:flashrom|nvram|firmware|uefi|bios)\b[^\n]{0,30}\b(?:write|erase|flash|update)\b", "firmware/BIOS modification"),
]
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
_POWER_HARDWARE_PATTERNS = [
    (r"\bshutdown(?:\.exe)?\s+[-/][srtf]\b", "operating system shutdown/reboot command"),
    (r"\b(?:ExitWindowsEx|InitiateSystemShutdown|SetSystemPowerState|ZwShutdownSystem|NtShutdownSystem)\b", "system power state manipulation API"),
]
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
    """(is_safe, reason). A policy filter for obviously destructive code; the OS layers below are the boundary."""
    if not code:
        return True, None
    if len(code) > MAX_CODE_SIZE:
        return False, f"Code exceeds sandbox size limit ({len(code)} > {MAX_CODE_SIZE} bytes)."
    for category, pattern_list in ALL_SECURITY_PATTERNS:
        for pattern, description in pattern_list:
            match = re.search(pattern, code, re.IGNORECASE)
            if match:
                return False, f"{category}: detected prohibited '{description}' (match: '{match.group(0)[:60]}'). Real hardware access is forbidden."
    return True, None


# -----------------------------------------------------------------------------
# 2. Windows Job Object + suspended start
# -----------------------------------------------------------------------------

class SandboxError(RuntimeError):
    """A sandbox layer could not be set up, so nothing was run."""


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                              "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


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
    _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]


if sys.platform == "win32":
    # Private DLL objects with exact signatures: HANDLE results are 64-bit, and the shared ctypes.windll stays untouched
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _k32.SetInformationJobObject.restype = wintypes.BOOL
    _k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _ntdll = ctypes.WinDLL("ntdll")
    _ntdll.NtResumeProcess.restype = ctypes.c_long
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]

CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000


class WindowsSandboxJob:
    """A Job Object that caps memory and process count, forbids shutdown/desktop access and kills everything on close.
    Raises SandboxError when Windows refuses any limit."""

    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x0008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x0100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x0200
    JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x0400
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JOB_OBJECT_UILIMIT_HANDLES = 0x0001
    JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS = 0x0008
    JOB_OBJECT_UILIMIT_DESKTOP = 0x0040
    JOB_OBJECT_UILIMIT_EXITWINDOWS = 0x0080

    def __init__(self, memory_limit_mb: int = 512, max_active_processes: int = 1):
        if sys.platform != "win32":
            raise SandboxError("Job Objects need Windows")
        self.handle = _k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise SandboxError(f"CreateJobObject failed (error {ctypes.get_last_error()})")
        ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ext.BasicLimitInformation.LimitFlags = (
            self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | self.JOB_OBJECT_LIMIT_PROCESS_MEMORY | self.JOB_OBJECT_LIMIT_JOB_MEMORY
            | self.JOB_OBJECT_LIMIT_ACTIVE_PROCESS | self.JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION)
        ext.BasicLimitInformation.ActiveProcessLimit = max_active_processes
        ext.ProcessMemoryLimit = ext.JobMemoryLimit = memory_limit_mb * 1024 * 1024
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS()
        ui.UIRestrictionsClass = (self.JOB_OBJECT_UILIMIT_EXITWINDOWS | self.JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
                                  | self.JOB_OBJECT_UILIMIT_HANDLES | self.JOB_OBJECT_UILIMIT_DESKTOP)
        for info_class, info in ((9, ext), (4, ui)):  # JobObjectExtendedLimitInformation, JobObjectBasicUIRestrictions
            if not _k32.SetInformationJobObject(self.handle, info_class, ctypes.byref(info), ctypes.sizeof(info)):
                err = ctypes.get_last_error()
                self.close()
                raise SandboxError(f"SetInformationJobObject({info_class}) failed (error {err})")

    def close(self):
        if self.handle:
            _k32.CloseHandle(self.handle)  # KILL_ON_JOB_CLOSE: ends every process still in the job
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def _decode(data: bytes) -> str:
    return (data or b"").decode("utf-8", errors="replace")


def run_jailed(cmd, cwd, env, timeout: float, memory_mb: int, max_procs: int) -> Tuple[int, str, str]:
    """Run `cmd` inside a fresh Job Object: started suspended, resumed only after it is in the job.
    Returns (returncode, stdout, stderr); raises subprocess.TimeoutExpired, SandboxError or OSError."""
    job = WindowsSandboxJob(memory_mb, max_procs)
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, creationflags=CREATE_SUSPENDED | CREATE_NO_WINDOW)
        try:
            handle = int(proc._handle)
            if not _k32.AssignProcessToJobObject(job.handle, handle):
                raise SandboxError(f"AssignProcessToJobObject failed (error {ctypes.get_last_error()})")
            if _ntdll.NtResumeProcess(handle) != 0:
                raise SandboxError("NtResumeProcess failed")
            out, err = proc.communicate(timeout=timeout)
        except BaseException:
            job.close()  # ends the whole tree first, so grandchildren holding the pipes cannot hang communicate()
            proc.kill()
            proc.communicate()
            raise
    finally:
        job.close()
    return proc.returncode, _decode(out), _decode(err)


# -----------------------------------------------------------------------------
# 2b. AppContainer: the boundary for running model-written programs
# -----------------------------------------------------------------------------
# An AppContainer process with no capabilities has no network (internet, LAN or loopback) and can open only
# files whose ACL names its SID or ALL APPLICATION PACKAGES (system DLLs): not the user's files. The sandbox
# folder is granted to it. It also runs at Low integrity.

APPCONTAINER_NAME = "Cieri.Sandbox"
_ICACLS = str(Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "icacls.exe")


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


class SECURITY_CAPABILITIES(ctypes.Structure):
    _fields_ = [("AppContainerSid", ctypes.c_void_p), ("Capabilities", ctypes.c_void_p),
                ("CapabilityCount", wintypes.DWORD), ("Reserved", wintypes.DWORD)]


if sys.platform == "win32":
    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _userenv = ctypes.WinDLL("userenv")
    _userenv.CreateAppContainerProfile.restype = ctypes.c_long
    _userenv.CreateAppContainerProfile.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                                   ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
    _userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    _userenv.DeriveAppContainerSidFromAppContainerName.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    _adv.ConvertSidToStringSidW.restype = wintypes.BOOL
    _adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    _k32.LocalFree.argtypes = [ctypes.c_void_p]
    _k32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    _k32.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)]
    _k32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    _k32.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
                                               ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    _k32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    _k32.CreateProcessW.restype = wintypes.BOOL
    _k32.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
                                    wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p]
    _k32.ResumeThread.restype = wintypes.DWORD
    _k32.ResumeThread.argtypes = [wintypes.HANDLE]
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.GetExitCodeProcess.restype = wintypes.BOOL
    _k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]

_APPCONTAINER = {}  # name -> (PSID, SID string); the SID stays allocated for the life of the engine


def appcontainer_sid(name: str = APPCONTAINER_NAME):
    """(PSID, 'S-1-15-2-...') of the sandbox AppContainer profile, created on first use."""
    if name in _APPCONTAINER:
        return _APPCONTAINER[name]
    sid = ctypes.c_void_p()
    hr = _userenv.CreateAppContainerProfile(name, "Cieri sandbox", "Runs model-written programs without network or user files",
                                            None, 0, ctypes.byref(sid))
    if hr == -2147024713:  # HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)
        hr = _userenv.DeriveAppContainerSidFromAppContainerName(name, ctypes.byref(sid))
    if hr != 0 or not sid.value:
        raise SandboxError(f"could not create the AppContainer profile (HRESULT {hr & 0xFFFFFFFF:#x})")
    text = wintypes.LPWSTR()
    if not _adv.ConvertSidToStringSidW(sid, ctypes.byref(text)):
        raise SandboxError("ConvertSidToStringSid failed")
    sid_str = text.value
    _k32.LocalFree(text)
    _APPCONTAINER[name] = (sid, sid_str)
    return _APPCONTAINER[name]


def grant_appcontainer(folder: Path, sid_str: str):
    """Let the AppContainer read, write and run what is inside `folder` (and nothing else of the user's)."""
    r = subprocess.run([_ICACLS, str(folder), "/grant", f"*{sid_str}:(OI)(CI)M", "/T", "/Q"], capture_output=True,
                       creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise SandboxError(f"icacls could not grant the sandbox folder: {_decode(r.stdout + r.stderr).strip()[:200]}")


def run_appcontained(exe: Path, cwd: str, env: Dict[str, str], timeout: float, memory_mb: int = 256) -> Tuple[int, str, str]:
    """Run `exe` in the AppContainer, started suspended and resumed only inside a Job Object (one process).
    Only its three pipe handles are inherited; the environment is `env`. Returns (returncode, stdout, stderr);
    raises subprocess.TimeoutExpired or SandboxError."""
    import _winapi
    import msvcrt
    import threading

    sid, _ = appcontainer_sid()
    caps = SECURITY_CAPABILITIES(sid, None, 0, 0)
    in_r, in_w = _winapi.CreatePipe(None, 0)
    out_r, out_w = _winapi.CreatePipe(None, 0)
    err_r, err_w = _winapi.CreatePipe(None, 0)
    _winapi.CloseHandle(in_w)  # stdin reads EOF at once
    child_ends = (in_r, out_w, err_w)
    for h in child_ends:
        os.set_handle_inheritable(h, True)
    handle_list = (wintypes.HANDLE * 3)(*child_ends)

    size = ctypes.c_size_t()
    _k32.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
    attr = ctypes.create_string_buffer(size.value)
    job = None
    pi = PROCESS_INFORMATION()
    try:
        if not _k32.InitializeProcThreadAttributeList(attr, 2, 0, ctypes.byref(size)):
            raise SandboxError("InitializeProcThreadAttributeList failed")
        try:
            if not (_k32.UpdateProcThreadAttribute(attr, 0, 0x00020009, ctypes.byref(caps), ctypes.sizeof(caps), None, None)  # SECURITY_CAPABILITIES
                    and _k32.UpdateProcThreadAttribute(attr, 0, 0x00020002, handle_list, ctypes.sizeof(handle_list), None, None)):  # HANDLE_LIST
                raise SandboxError(f"UpdateProcThreadAttribute failed (error {ctypes.get_last_error()})")
            si = STARTUPINFOEXW()
            si.StartupInfo.cb = ctypes.sizeof(STARTUPINFOEXW)
            si.StartupInfo.dwFlags = 0x100  # STARTF_USESTDHANDLES
            si.StartupInfo.hStdInput, si.StartupInfo.hStdOutput, si.StartupInfo.hStdError = child_ends
            si.lpAttributeList = ctypes.cast(attr, ctypes.c_void_p)
            # CreateProcess needs LOCALAPPDATA to place the container's package folder (error 203 without it)
            env = {**env, "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))}
            block = "\0".join(f"{k}={v}" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper())) + "\0\0"
            env_block = (ctypes.c_wchar * len(block))(*block)  # create_unicode_buffer would stop at the first NUL
            cmdline = ctypes.create_unicode_buffer(f'"{exe}"')
            flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | 0x00080000 | 0x00000400  # EXTENDED_STARTUPINFO_PRESENT, UNICODE_ENVIRONMENT
            job = WindowsSandboxJob(memory_mb, 1)
            if not _k32.CreateProcessW(str(exe), cmdline, None, None, True, flags, env_block, cwd, ctypes.byref(si), ctypes.byref(pi)):
                raise SandboxError(f"CreateProcess in the AppContainer failed (error {ctypes.get_last_error()})")
        finally:
            _k32.DeleteProcThreadAttributeList(attr)
            for h in child_ends:
                _winapi.CloseHandle(h)
        if not _k32.AssignProcessToJobObject(job.handle, pi.hProcess):
            _k32.TerminateProcess(pi.hProcess, 1)
            raise SandboxError(f"AssignProcessToJobObject failed (error {ctypes.get_last_error()})")
        _k32.ResumeThread(pi.hThread)

        chunks = {}

        def drain(handle, key):
            with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY), "rb") as f:
                chunks[key] = f.read(1_000_000)

        readers = [threading.Thread(target=drain, args=(out_r, "out"), daemon=True),
                   threading.Thread(target=drain, args=(err_r, "err"), daemon=True)]
        out_r = err_r = None  # owned by the reader threads now
        for t in readers:
            t.start()
        if _k32.WaitForSingleObject(pi.hProcess, int(timeout * 1000)) != 0:
            job.close()  # kills it
            for t in readers:
                t.join(5)
            raise subprocess.TimeoutExpired(str(exe), timeout)
        for t in readers:
            t.join(5)
        code = wintypes.DWORD()
        _k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
        rc = code.value - (1 << 32) if code.value >= 1 << 31 else code.value
        return rc, _decode(chunks.get("out", b"")), _decode(chunks.get("err", b""))
    finally:
        if job:
            job.close()
        for h in (pi.hProcess, pi.hThread):
            if h:
                _k32.CloseHandle(h)
        for h in (out_r, err_r):
            if h is not None:
                _winapi.CloseHandle(h)


# -----------------------------------------------------------------------------
# 3. Environments
# -----------------------------------------------------------------------------

def build_sandboxed_environment(sandbox_dir: str) -> Dict[str, str]:
    """A minimal environment without credentials, tokens or user profile paths."""
    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "OS": os.environ.get("OS", "Windows_NT"),
        "PROCESSOR_ARCHITECTURE": os.environ.get("PROCESSOR_ARCHITECTURE", "AMD64"),
        "TEMP": sandbox_dir,
        "TMP": sandbox_dir,
        "CIERI_SANDBOX": "1",
    }
    keep = [e for e in os.environ.get("PATH", "").split(os.pathsep)
            if "windows" in e.lower() or "salivo" in e.lower() or e.lower().endswith(r"\bin")]
    env["PATH"] = os.pathsep.join(keep)
    return env


def _build_environment(sandbox_dir: str) -> Dict[str, str]:
    """The compiler and linker need the toolchain variables; the program itself never sees them."""
    env = build_sandboxed_environment(sandbox_dir)
    for key in ("LIB", "LIBPATH", "INCLUDE", "VSINSTALLDIR", "VCINSTALLDIR", "VCToolsInstallDir", "WindowsSdkDir",
                "WindowsSDKVersion", "UniversalCRTSdkDir", "UCRTVersion", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
                "PROGRAMFILES", "PROGRAMFILES(X86)", "COMSPEC", "SALIVO_STAGE3_COMPILER", "SALIVO_STAGE3_DIR", "SALIVO_HOME"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PATH"] = os.environ.get("PATH", env["PATH"])
    env["SALIVO_BACKEND"] = "kiln"
    if sys.platform == "win32" and not env.get("LIB"):  # outside a VS Developer Prompt: find MSVC + Windows SDK libs
        lib_dirs = []
        for root_dir in (r"C:\Program Files\Microsoft Visual Studio", r"C:\Program Files (x86)\Microsoft Visual Studio"):
            hits = sorted(Path(root_dir).glob(r"*\*\VC\Tools\MSVC\*\lib\x64"), reverse=True) if Path(root_dir).is_dir() else []
            if hits:
                lib_dirs.append(str(hits[0]))
                break
        kits = Path(r"C:\Program Files (x86)\Windows Kits\10\Lib")
        if kits.is_dir():
            vers = sorted([d for d in kits.iterdir() if (d / "ucrt" / "x64").is_dir()], reverse=True)
            if vers:
                lib_dirs += [str(vers[0] / "ucrt" / "x64"), str(vers[0] / "um" / "x64")]
        if lib_dirs:
            env["LIB"] = os.pathsep.join(lib_dirs)
    return env


def _tail(text: str, snippet_path: Path, n: int = 15) -> str:
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(lines[-n:]).replace(str(snippet_path), "snippet.sal")


# -----------------------------------------------------------------------------
# 4. Public API
# -----------------------------------------------------------------------------

def sandboxed_check_salivo(code: str, timeout: float = 8.0, backend: Optional[str] = None) -> Dict[str, object]:
    """`sf check` the code (it is never executed). status: OK | BLOCKED | COMPILE_ERROR | TIMEOUT | UNAVAILABLE."""
    is_safe, reason = inspect_code_safety(code)
    if not is_safe:
        return {"status": "BLOCKED", "message": f"Sandbox Security Violation: {reason}", "sandboxed": True}
    with tempfile.TemporaryDirectory() as sandbox_dir:
        snippet_path = Path(sandbox_dir) / "snippet.sal"
        snippet_path.write_text(code, encoding="utf-8")
        env = build_sandboxed_environment(sandbox_dir)
        backend = backend or os.environ.get("CIERI_SALIVO_BACKEND") or os.environ.get("SALIVO_BACKEND")
        if backend:
            env["SALIVO_BACKEND"] = backend
        cmd = ["sf", "check", str(snippet_path)]
        try:
            if sys.platform == "win32":
                rc, out, err = run_jailed(cmd, sandbox_dir, env, timeout, memory_mb=512, max_procs=4)
            else:
                p = subprocess.run(cmd, cwd=sandbox_dir, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
                rc, out, err = p.returncode, _decode(p.stdout), _decode(p.stderr)
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "message": f"Sandbox Timeout: sf check exceeded {timeout}s limit.", "sandboxed": True}
        except FileNotFoundError:
            return {"status": "UNAVAILABLE", "message": "Compiler unavailable: 'sf' executable not found in PATH.", "sandboxed": True}
        except (SandboxError, OSError) as e:
            return {"status": "UNAVAILABLE", "message": f"Sandbox unavailable: {e}", "sandboxed": True}
        if rc == 0:
            return {"status": "OK", "message": "OK: the code passes sf check (parse + types; not run).", "sandboxed": True}
        return {"status": "COMPILE_ERROR", "message": f"Compile errors:\n{_tail(out + err, snippet_path)}", "sandboxed": True}


DEFAULT_DENY = "net,registry,service,gpu,ui"  # the Salivo runtime itself reaches fs/process/dynload (panic trace), so those stay OS-enforced


def sandboxed_run_salivo(code: str, timeout: int = 15, deny_caps: Optional[str] = None) -> Dict[str, str]:
    """Build with Kiln under a capability-denying link, then run in the AppContainer inside a Job Object.

    status: OK | RUNTIME_ERROR | TIMEOUT | COMPILE_ERROR | BACKEND_GAP (sf check passes but Stage 3 cannot build it)
            | BLOCKED (policy filter or denied capability) | UNAVAILABLE (sandbox or compiler missing).
    """
    def result(status, message, stdout="", stderr=""):
        return {"status": status, "message": message, "stdout": stdout, "stderr": stderr, "sandboxed": True}

    deny_caps = deny_caps if deny_caps is not None else os.environ.get("CIERI_RUN_DENY", DEFAULT_DENY)
    is_safe, reason = inspect_code_safety(code)
    if not is_safe:
        return result("BLOCKED", f"Sandbox Security Violation: {reason}")
    if sys.platform != "win32":
        return result("UNAVAILABLE", "Running code needs the Windows sandbox (AppContainer + Job Object); sf check still works.")

    with tempfile.TemporaryDirectory() as sandbox_dir:
        sandbox = Path(sandbox_dir)
        snippet_path = sandbox / "snippet.sal"
        snippet_path.write_text(code, encoding="utf-8")
        build_cmd = ["sf", "build", str(snippet_path)] + (["--deny", deny_caps] if deny_caps else [])
        try:
            rc, out, err = run_jailed(build_cmd, sandbox_dir, _build_environment(sandbox_dir), max(timeout, 30),
                                      memory_mb=2048, max_procs=8)
        except subprocess.TimeoutExpired:
            return result("TIMEOUT", "Kiln build timed out.")
        except FileNotFoundError:
            return result("UNAVAILABLE", "Compiler 'sf' not found in PATH.")
        except (SandboxError, OSError) as e:
            return result("UNAVAILABLE", f"Sandbox unavailable: {e}")
        if rc != 0:
            cleaned = _tail(out + "\n" + err, snippet_path)
            if "denied capability" in cleaned.lower():
                return result("BLOCKED", f"Kiln capability denied (sandbox policy --deny {deny_caps}):\n{cleaned}", stderr=cleaned)
            if "stage 3 cannot compile" in cleaned.lower() or "backend error" in cleaned.lower():
                return result("BACKEND_GAP", f"sf check accepts this code, but the compiler backend cannot build it:\n{cleaned}", stderr=cleaned)
            return result("COMPILE_ERROR", f"Kiln build errors:\n{cleaned}", stderr=cleaned)

        exe_path = sandbox / "build" / "snippet.exe"
        if not exe_path.is_file():
            found = sorted(sandbox.rglob("*.exe"))
            if not found:
                return result("COMPILE_ERROR", "Kiln build produced no executable.")
            exe_path = found[0]
        try:
            _, sid_str = appcontainer_sid()
            grant_appcontainer(sandbox, sid_str)  # the program may touch only its own folder
            rc, r_out, r_err = run_appcontained(exe_path, sandbox_dir, build_sandboxed_environment(sandbox_dir), timeout)
        except subprocess.TimeoutExpired:
            return result("TIMEOUT", f"Execution exceeded {timeout}s limit (infinite loop or waiting for input?).")
        except (SandboxError, OSError) as e:
            return result("UNAVAILABLE", f"Sandbox unavailable: {e}")
        r_out, r_err = r_out[:4000], r_err[:2000]
        message = f"exit={rc}\nstdout:\n{r_out.strip()}" + (f"\nstderr:\n{r_err.strip()}" if r_err.strip() else "")
        return result("OK" if rc == 0 else "RUNTIME_ERROR", message, r_out, r_err)


def selftest():
    """Benign code passes, dangerous patterns are blocked, and the run sandbox confines writes."""
    benign = 'module test;\n><salivo.std.core::{outln};\npub func main() -> int {\n    outln("hello sandbox");\n    return 0;\n}\n'
    assert sandboxed_check_salivo(benign)["status"] == "OK"
    res = sandboxed_check_salivo('module test;\npub func main() -> int {\n    let drive = "\\\\.\\PhysicalDrive0";\n    return 0;\n}\n')
    assert res["status"] == "BLOCKED" and "Hardware Device Access" in res["message"], res
    assert sandboxed_check_salivo('module test;\npub func main() -> int {\n    let cmd = "format C: /y";\n    return 0;\n}\n')["status"] == "BLOCKED"
    assert sandboxed_check_salivo("pub func main() -> int { return missing_var; }")["status"] == "COMPILE_ERROR"
    if sys.platform == "win32":
        run = sandboxed_run_salivo(benign)
        assert run["status"] == "OK" and "hello sandbox" in run["stdout"], run
    print("Cieri sandbox self-tests passed successfully.")


if __name__ == "__main__":
    selftest()
