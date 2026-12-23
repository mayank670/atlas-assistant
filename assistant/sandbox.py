"""Sandboxed code execution for skills and ad-hoc Python.

Layers of isolation (process backend):
  1. Fresh throw-away working directory per run; the skill only sees a copy of its own files.
  2. Isolated interpreter: `python -I -S -B` (no site-packages, no user env vars, no PYTHONPATH),
     with a minimal environment block.
  3. In-process policy via PEP 578 audit hooks: blocks sockets, subprocesses, ctypes/FFI,
     registry access, and any file write/delete/list outside the run directory.
  4. Resource limits: wall-clock timeout + output cap always; memory/CPU via rlimit on POSIX
     and a Job Object on Windows (best effort).

Audit hooks are defence in depth, not a hard security boundary. For untrusted code use the
docker backend (ASSISTANT_SANDBOX_BACKEND=docker): no network, read-only rootfs, memory/pid caps.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

BOOTSTRAP = r'''
import json, os, sys, runpy
RUN_DIR = os.path.realpath(os.getcwd())
POLICY = json.loads(os.environ.get("SANDBOX_POLICY", "{}"))
ALLOW_NET = bool(POLICY.get("network"))
READ_ROOTS = [RUN_DIR] + [os.path.realpath(p) for p in {sys.base_prefix, sys.prefix, sys.exec_prefix}]

def _inside(path, roots):
    try:
        p = os.path.realpath(os.fsdecode(path))
    except Exception:
        return False
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)

BLOCKED_PREFIXES = ("subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
                    "os.fork", "os.forkpty", "os.startfile", "os.kill", "os.putenv", "os.unsetenv",
                    "ctypes.", "winreg.", "_winapi.", "msvcrt.", "pty.", "sys.settrace",
                    "sys.setprofile", "webbrowser.", "shutil.chown")
WRITE_EVENTS = {"os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.truncate",
                "os.link", "os.symlink", "shutil.rmtree", "shutil.copyfile", "shutil.move",
                "os.utime", "os.chflags"}
LIST_EVENTS = {"os.listdir", "os.scandir", "glob.glob", "os.walk"}
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

# Raw FFI would bypass every other check. (Process/registry/socket calls are caught by their
# own audit events below, so stdlib modules that merely import _winapi/_socket keep working.)
BLOCKED_MODULES = {"ctypes", "_ctypes", "_testcapi", "_testinternalcapi", "_xxsubinterpreters"}

def _hook(event, args):
    if event == "import":
        root = str(args[0]).split(".")[0]
        if root in BLOCKED_MODULES:
            raise PermissionError(f"sandbox: importing '{args[0]}' is not permitted")
        return
    if event.startswith(BLOCKED_PREFIXES):
        raise PermissionError(f"sandbox: '{event}' is not permitted")
    if event.startswith("socket.") and not ALLOW_NET and event not in ("socket.gethostname",):
        raise PermissionError("sandbox: network access is not permitted for this skill")
    if event == "open":
        path, mode, flags = (list(args) + [None, None, 0])[:3]
        if path is None or isinstance(path, int):
            return
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool((flags or 0) & WRITE_FLAGS)
        roots = [RUN_DIR] if writing else READ_ROOTS
        if not _inside(path, roots):
            raise PermissionError(f"sandbox: {'write' if writing else 'read'} access denied: {path}")
    elif event in WRITE_EVENTS:
        for a in args:
            if isinstance(a, (str, bytes, os.PathLike)) and not _inside(a, [RUN_DIR]):
                raise PermissionError(f"sandbox: '{event}' outside the sandbox: {a}")
    elif event in LIST_EVENTS:
        path = args[0] if args else "."
        if isinstance(path, (str, bytes, os.PathLike)) and not _inside(path, READ_ROOTS):
            raise PermissionError(f"sandbox: listing denied: {path}")

# Import what we need *before* locking down.
import traceback, io
params = json.loads(sys.stdin.read() or "{}")
entry = os.environ["SANDBOX_ENTRY"]
sys.path.insert(0, RUN_DIR)
sys.addaudithook(_hook)

result, error = None, None
try:
    ns = runpy.run_path(entry, run_name="__sandbox__")
    if "run" in ns and callable(ns["run"]):
        result = ns["run"](params)
    else:
        result = ns.get("RESULT")
except SystemExit:
    pass
except BaseException as exc:
    error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    tb = traceback.format_exc().splitlines()[-6:]
    error += "\n" + "\n".join(tb)

try:
    payload = json.dumps({"result": result, "error": error}, default=str)
except Exception as exc:
    payload = json.dumps({"result": repr(result), "error": error})
sys.__stdout__.write("\n<<<SANDBOX_RESULT>>>" + payload + "\n")
sys.__stdout__.flush()
'''

RESULT_MARKER = "<<<SANDBOX_RESULT>>>"


@dataclass
class SandboxPolicy:
    timeout: int = 15
    memory_mb: int = 256
    max_output: int = 20_000
    network: bool = False


@dataclass
class SandboxResult:
    ok: bool
    result: object = None
    error: str | None = None
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    timed_out: bool = False
    files: list[str] = field(default_factory=list)  # files the code created in its run dir

    def to_dict(self) -> dict:
        return asdict(self)


def _python() -> str:
    """The base interpreter, not the venv launcher (which on Windows spawns a second process
    and would trip the Job Object's one-process limit)."""
    return getattr(sys, "_base_executable", None) or sys.executable


def _apply_windows_job_limits(proc: subprocess.Popen, memory_mb: int) -> object | None:
    """Put the child in a Job Object with a memory cap and kill-on-close. Returns the job handle."""
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                        ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x8
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        job = k32.CreateJobObjectW(None, None)
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = (JOB_OBJECT_LIMIT_PROCESS_MEMORY
                                                 | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                                                 | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.ProcessMemoryLimit = memory_mb * 1024 * 1024
        k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
        k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc._handle)))
        return job
    except Exception:
        return None


def _posix_limits(memory_mb: int, cpu_s: int):
    def apply():
        import resource

        mem = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (50 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        os.setsid()
    return apply


class Sandbox:
    def __init__(self, runs_dir: Path, backend: str = "process", docker_image: str = "python:3.12-slim"):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.docker_image = docker_image

    def run_code(self, code: str, params: dict | None = None, policy: SandboxPolicy | None = None) -> SandboxResult:
        """Run an ad-hoc snippet. Define `run(params)` or assign `RESULT`, or just print()."""
        with tempfile.TemporaryDirectory(dir=self.runs_dir) as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "main.py").write_text(code, encoding="utf-8")
            return self.run_skill_dir(src, "main.py", params or {}, policy or SandboxPolicy())

    def run_skill_dir(self, skill_dir: Path, entry: str, params: dict, policy: SandboxPolicy) -> SandboxResult:
        run_dir = self.runs_dir / f"run-{uuid.uuid4().hex[:10]}"
        shutil.copytree(skill_dir, run_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (run_dir / "_sandbox_boot.py").write_text(BOOTSTRAP, encoding="utf-8")
        before = {p.name for p in run_dir.iterdir()}
        try:
            if self.backend == "docker":
                res = self._run_docker(run_dir, entry, params, policy)
            else:
                res = self._run_process(run_dir, entry, params, policy)
            res.files = sorted(p.name for p in run_dir.iterdir() if p.name not in before)
            return res
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)

    # -- backends ------------------------------------------------------------
    def _env(self, entry: str, policy: SandboxPolicy) -> dict:
        env = {"SANDBOX_ENTRY": entry, "SANDBOX_POLICY": json.dumps({"network": policy.network}),
               "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
        for key in ("SYSTEMROOT", "WINDIR", "PATH"):  # Windows needs these for the interpreter to start
            if key in os.environ:
                env[key] = os.environ[key] if key != "PATH" else os.path.dirname(_python())
        return env

    def _run_process(self, run_dir: Path, entry: str, params: dict, policy: SandboxPolicy) -> SandboxResult:
        cmd = [_python(), "-I", "-S", "-B", "_sandbox_boot.py"]
        kwargs: dict = dict(cwd=run_dir, env=self._env(entry, policy), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["preexec_fn"] = _posix_limits(policy.memory_mb, policy.timeout)
        start = time.monotonic()
        proc = subprocess.Popen(cmd, **kwargs)
        job = _apply_windows_job_limits(proc, policy.memory_mb) if os.name == "nt" else None
        try:
            out, err = proc.communicate(json.dumps(params).encode(), timeout=policy.timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            timed_out = True
        finally:
            if job:
                import ctypes
                from ctypes import wintypes
                ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(job))
        return self._parse(out, err, time.monotonic() - start, timed_out, policy)

    def _run_docker(self, run_dir: Path, entry: str, params: dict, policy: SandboxPolicy) -> SandboxResult:
        env_args = []
        for k, v in self._env(entry, policy).items():
            if k not in ("SYSTEMROOT", "WINDIR", "PATH"):
                env_args += ["-e", f"{k}={v}"]
        cmd = ["docker", "run", "--rm", "-i", "--read-only", "--tmpfs", "/tmp:size=16m",
               "--memory", f"{policy.memory_mb}m", "--pids-limit", "32", "--cpus", "1",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "-v", f"{run_dir.resolve()}:/work", "-w", "/work", *env_args]
        if not policy.network:
            cmd += ["--network", "none"]
        cmd += [self.docker_image, "python", "-I", "-S", "-B", "_sandbox_boot.py"]
        start = time.monotonic()
        try:
            cp = subprocess.run(cmd, input=json.dumps(params).encode(), capture_output=True,
                                timeout=policy.timeout + 10)
            return self._parse(cp.stdout, cp.stderr, time.monotonic() - start, False, policy)
        except subprocess.TimeoutExpired as exc:
            return self._parse(exc.stdout or b"", exc.stderr or b"", time.monotonic() - start, True, policy)

    @staticmethod
    def _parse(out: bytes, err: bytes, duration: float, timed_out: bool, policy: SandboxPolicy) -> SandboxResult:
        stdout = out.decode("utf-8", errors="replace")
        stderr = err.decode("utf-8", errors="replace")[-policy.max_output:]
        result, error = None, None
        if RESULT_MARKER in stdout:
            stdout, _, payload = stdout.rpartition(RESULT_MARKER)
            try:
                data = json.loads(payload.strip())
                result, error = data.get("result"), data.get("error")
            except json.JSONDecodeError:
                error = "sandbox: could not decode result"
        elif timed_out:
            error = f"sandbox: timed out after {policy.timeout}s"
        else:
            error = "sandbox: process exited without a result" + (f"\n{stderr[-2000:]}" if stderr else "")
        if len(stdout) > policy.max_output:
            stdout = stdout[: policy.max_output] + "\n...[output truncated]"
        return SandboxResult(ok=error is None and not timed_out, result=result, error=error,
                             stdout=stdout.strip(), stderr=stderr.strip(), duration_s=round(duration, 3),
                             timed_out=timed_out)
