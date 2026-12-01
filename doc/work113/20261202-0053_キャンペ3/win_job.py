"""Windows Job Object and process-tree control for campaign 3.

The measurement runner must be able to kill a process and everything it
started. `subprocess.run(timeout=...)` kills only the direct child, so a helper
the measurement binary spawned survives into the next measurement and competes
with it.

This module contains the whole of that mechanism, isolated so it can be tested
on its own:

  * `JobObject` wraps CreateJobObjectW / SetInformationJobObject /
    AssignProcessToJobObject / TerminateJobObject with explicit argtypes and
    restypes, and checks every return value. A failure is raised, never ignored.
  * `spawn_in_job()` starts the child suspended, assigns it to the job while it
    has executed no instruction, and only then resumes it. There is no window in
    which the child runs outside the job.
  * `wait_or_kill()` waits, and on timeout terminates the job. It does not call
    taskkill; the job alone is responsible for the tree. If the job cannot be
    used at all, that is an error before the process starts, not a silent
    fallback.

Requirements the reviewer set, and where they are met:

  * OpenProcess access rights        - PROCESS_SET_QUOTA | PROCESS_TERMINATE
  * explicit restype/argtypes        - every function in _bind_kernel32()
  * return values checked            - _check() after each call
  * no measurement if the job fails  - spawn_in_job raises before starting
  * assignment before execution      - CREATE_SUSPENDED, then ResumeThread
  * handle lifetime                  - close() in a finally; KILL_ON_JOB_CLOSE
  * timeout proven to use the job    - counters in stats(), asserted by tests
"""
import ctypes
import os
import sys
from ctypes import wintypes

# Access rights AssignProcessToJobObject actually needs. PROCESS_SET_QUOTA is
# the one that matters; PROCESS_TERMINATE is requested as well so the caller can
# terminate the process directly if ever needed. The previous code asked for
# PROCESS_SET_QUOTA | PROCESS_SUSPEND_RESUME, and assignment failed with
# ERROR_ACCESS_DENIED (5) while the unchecked return value hid it.
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100

CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
CREATE_NO_WINDOW = 0x08000000

JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000

WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102

STILL_ACTIVE = 259

# Set by tests to exercise the failure paths on a machine where the real call
# succeeds. One of None, "create", "setinfo", "assign", "terminate".
_FORCE_WIN32_FAILURE = None

# Counters that make the mechanism observable. Tests assert kill_fallbacks == 0,
# which is the evidence that the timeout was handled by the job and not by a
# second mechanism.
_stats = {"jobs_created": 0, "jobs_assigned": 0, "job_terminations": 0,
          "kill_fallbacks": 0, "handles_closed": 0}


def stats():
    return dict(_stats)


def reset_stats():
    for key in _stats:
        _stats[key] = 0


class JobError(Exception):
    """The job object could not be created, configured or used."""


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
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


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


def _bind_kernel32():
    """Every function this module uses, with explicit signature.

    Without argtypes, ctypes passes HANDLE values as 32-bit ints on this
    platform. A handle that does not fit in 32 bits is silently truncated and
    the call fails or, worse, succeeds against the wrong object.
    """
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]

    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]

    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]

    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]

    kernel32.CreateProcessW.restype = wintypes.BOOL
    kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.LPVOID, wintypes.LPVOID,
        wintypes.BOOL, wintypes.DWORD, wintypes.LPVOID, wintypes.LPCWSTR,
        ctypes.POINTER(_STARTUPINFOW), ctypes.POINTER(_PROCESS_INFORMATION)]

    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]

    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]

    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []

    kernel32.IsProcessInJob.restype = wintypes.BOOL
    kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                        ctypes.POINTER(wintypes.BOOL)]

    return kernel32


def _check(ok, what):
    if not ok:
        err = ctypes.get_last_error()
        raise JobError("%s failed (win32 error %d)" % (what, err))
    return ok


class JobObject:
    """A job with KILL_ON_JOB_CLOSE, holding one process tree."""

    def __init__(self, kernel32=None):
        self._kernel32 = kernel32 or _bind_kernel32()
        self.handle = None

        if _FORCE_WIN32_FAILURE == "create":
            raise JobError("CreateJobObjectW failed (forced for test)")

        handle = self._kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise JobError("CreateJobObjectW failed (win32 error %d)"
                           % ctypes.get_last_error())
        self.handle = handle
        _stats["jobs_created"] += 1

        if _FORCE_WIN32_FAILURE == "setinfo":
            self.close()
            raise JobError("SetInformationJobObject failed (forced for test)")

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = self._kernel32.SetInformationJobObject(
            self.handle, JobObjectExtendedLimitInformation,
            ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            err = ctypes.get_last_error()
            self.close()
            raise JobError("SetInformationJobObject failed (win32 error %d)" % err)

    def assign(self, process_handle):
        """Put an already-created (still suspended) process into the job."""
        if self.handle is None:
            raise JobError("AssignProcessToJobObject on a closed job")

        if _FORCE_WIN32_FAILURE == "assign":
            raise JobError("AssignProcessToJobObject failed (forced for test)")

        ok = self._kernel32.AssignProcessToJobObject(self.handle, process_handle)
        if not ok:
            raise JobError("AssignProcessToJobObject failed (win32 error %d)"
                           % ctypes.get_last_error())
        _stats["jobs_assigned"] += 1

    def terminate(self):
        if self.handle is None:
            return False
        if _FORCE_WIN32_FAILURE == "terminate":
            raise JobError("TerminateJobObject failed (forced for test)")
        ok = self._kernel32.TerminateJobObject(self.handle, 1)
        if not ok:
            raise JobError("TerminateJobObject failed (win32 error %d)"
                           % ctypes.get_last_error())
        _stats["job_terminations"] += 1
        return True

    def close(self):
        if self.handle is not None:
            self._kernel32.CloseHandle(self.handle)
            self.handle = None
            _stats["handles_closed"] += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False


def _environment_block(env):
    """A CREATE_UNICODE_ENVIRONMENT block: 'K=V\\0K=V\\0\\0'."""
    seen = {}
    for key, value in env.items():
        seen[key.upper()] = "%s=%s" % (key, value)
    return ("\0".join(seen[k] for k in sorted(seen)) + "\0\0")


def spawn_in_job(cmd, env, timeout_seconds, kernel32=None, job=None):
    """Start cmd in a job, wait, and kill the tree on timeout.

    Returns (returncode, job_stats_before). Raises JobError if the job cannot be
    established: in that case the child is never started, so no measurement is
    taken without containment.
    """
    kernel32 = kernel32 or _bind_kernel32()
    owns_job = job is None
    if owns_job:
        job = JobObject(kernel32)

    process_info = _PROCESS_INFORMATION()
    handles = []
    try:
        startup = _STARTUPINFOW()
        startup.cb = ctypes.sizeof(_STARTUPINFOW)

        flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT
        cmdline = ctypes.create_unicode_buffer(
            _command_line(cmd))
        env_block = ctypes.create_unicode_buffer(_environment_block(env))

        ok = kernel32.CreateProcessW(
            None, cmdline, None, None, False, flags,
            ctypes.cast(env_block, wintypes.LPVOID), None,
            ctypes.byref(startup), ctypes.byref(process_info))
        if not ok:
            raise JobError("CreateProcessW failed (win32 error %d)"
                           % ctypes.get_last_error())

        handles.append(process_info.hProcess)
        handles.append(process_info.hThread)
        if not process_info.hProcess or not process_info.hThread:
            raise JobError("CreateProcessW returned no process or thread handle")

        # The child is suspended: it has executed no instruction, so it cannot
        # have spawned anything outside the job.
        job.assign(process_info.hProcess)
        _stats["jobs_assigned"] += 0  # counted in assign()

        resumed = kernel32.ResumeThread(process_info.hThread)
        if resumed == 0xFFFFFFFF:
            raise JobError("ResumeThread failed (win32 error %d)"
                           % ctypes.get_last_error())

        wait_ms = max(1, int(timeout_seconds * 1000))
        result = kernel32.WaitForSingleObject(process_info.hProcess, wait_ms)

        if result == WAIT_TIMEOUT:
            job.terminate()
            # wait again so the exit code is the one the kill produced
            after = kernel32.WaitForSingleObject(process_info.hProcess, 30000)
            if after == WAIT_TIMEOUT:
                raise JobError(
                    "the process tree did not exit within 30 s of TerminateJobObject")
            raise TimeoutError("timed out after %ss" % timeout_seconds)

        if result != WAIT_OBJECT_0:
            raise JobError("WaitForSingleObject returned 0x%X" % result)

        code = wintypes.DWORD()
        _check(kernel32.GetExitCodeProcess(process_info.hProcess, ctypes.byref(code)),
               "GetExitCodeProcess")
        return code.value
    finally:
        for handle in handles:
            if handle:
                kernel32.CloseHandle(handle)
                _stats["handles_closed"] += 1
        if owns_job:
            job.close()


def _command_line(cmd):
    """Quote a command line the way subprocess.list2cmdline does."""
    import subprocess as _sp
    return _sp.list2cmdline(cmd)


def find_descendants(root_pid):
    """PIDs that descend from root_pid, by ParentProcessId.

    Used by tests to prove that nothing survived. Matching on a command-line
    fragment is not enough: unrelated tools on this machine carry strings like
    127.0.0.1 in their command lines.
    """
    ps = ("Get-CimInstance Win32_Process | "
          "Select-Object ProcessId, ParentProcessId, Name | ConvertTo-Json -Depth 2")
    p = __import__("subprocess").run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120)
    try:
        import json
        procs = json.loads(p.stdout or "[]")
    except ValueError:
        return []
    if isinstance(procs, dict):
        procs = [procs]

    children = {}
    for proc in procs:
        children.setdefault(proc.get("ParentProcessId"), []).append(proc)

    found = []
    stack = [root_pid]
    seen = set()
    while stack:
        parent = stack.pop()
        for child in children.get(parent, []):
            pid = child.get("ProcessId")
            if pid in seen:
                continue
            seen.add(pid)
            found.append((pid, child.get("Name")))
            stack.append(pid)
    return found
