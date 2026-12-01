"""Windows Job Object and process-tree control for campaign 3.

The measurement runner must be able to kill a process and everything it
started, and must not leave anything behind when the setup itself fails.

`subprocess.run(timeout=...)` kills only the direct child, so a helper the
measurement binary spawned survives into the next measurement and competes with
it. This module contains the whole mechanism:

  * `JobObject` wraps the job APIs with explicit argtypes and restypes. Every
    return value is checked; a failure is raised, never ignored.
  * `spawn_in_job()` starts the child suspended, assigns it to the job while it
    has executed no instruction, and only then resumes it.
  * If anything fails between creating the child and returning its exit code,
    the child is terminated with TerminateProcess, waited for, and confirmed
    dead. A suspended process that was never assigned to the job is still a
    live process, and closing the job would not touch it.
  * Standard input, output and error are the NUL device, inherited through an
    explicit handle list, so the child cannot write into this process's console
    and cannot inherit any other handle.

Measured facts behind the design:

  * AssignProcessToJobObject needs PROCESS_SET_QUOTA and PROCESS_TERMINATE.
    With the old mask (SET_QUOTA | SUSPEND_RESUME) it returned 0 and
    GetLastError() = 5, ERROR_ACCESS_DENIED.
  * CreateProcessW returns a process handle with full access, so
    TerminateProcess on it needs no extra OpenProcess call.
"""
import ctypes
import os
import subprocess
import sys
from ctypes import wintypes

# Access rights for an OpenProcess call against a measurement child. The handle
# that CreateProcessW returns already has all of them; this constant exists for
# callers that need to open the process again.
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_ALL_ACCESS_BITS = PROCESS_TERMINATE | PROCESS_SET_QUOTA

CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
CREATE_NO_WINDOW = 0x08000000
EXTENDED_STARTUPINFO_PRESENT = 0x00080000

STARTF_USESTDHANDLES = 0x00000100

JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002

WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
OPEN_EXISTING = 3

EXIT_WAIT_MS = 30000

# Set by tests to exercise the failure paths on a machine where the real call
# succeeds. One of None, "create", "setinfo", "assign", "resume", "terminate",
# "close_job", "close_process", "close_thread".
_FORCE_WIN32_FAILURE = None

_stats = {
    "jobs_created": 0,
    "jobs_assigned": 0,
    "job_terminations": 0,
    "kill_fallbacks": 0,
    "handles_closed": 0,
    "children_terminated": 0,
    "close_failures": [],
    "termination_failures": [],
}


def stats():
    return dict(_stats)


def reset_stats():
    for key in _stats:
        if isinstance(_stats[key], list):
            _stats[key] = []
        else:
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


class _STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [
        ("StartupInfo", _STARTUPINFOW),
        ("lpAttributeList", ctypes.c_void_p),
    ]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


class _SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", wintypes.BOOL),
    ]


def _bind_kernel32():
    """Every function this module uses, with explicit signature."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)

    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]

    k.SetInformationJobObject.restype = wintypes.BOOL
    k.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]

    k.QueryInformationJobObject.restype = wintypes.BOOL
    k.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD)]

    k.AssignProcessToJobObject.restype = wintypes.BOOL
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    k.TerminateJobObject.restype = wintypes.BOOL
    k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]

    k.TerminateProcess.restype = wintypes.BOOL
    k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]

    k.CloseHandle.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]

    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]

    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                              ctypes.POINTER(_SECURITY_ATTRIBUTES),
                              wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]

    k.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    k.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t)]

    k.UpdateProcThreadAttribute.restype = wintypes.BOOL
    k.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]

    k.DeleteProcThreadAttributeList.restype = None
    k.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]

    k.CreateProcessW.restype = wintypes.BOOL
    k.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.LPVOID, wintypes.LPVOID,
        wintypes.BOOL, wintypes.DWORD, wintypes.LPVOID, wintypes.LPCWSTR,
        ctypes.c_void_p, ctypes.POINTER(_PROCESS_INFORMATION)]

    k.ResumeThread.restype = wintypes.DWORD
    k.ResumeThread.argtypes = [wintypes.HANDLE]

    k.WaitForSingleObject.restype = wintypes.DWORD
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]

    k.GetExitCodeProcess.restype = wintypes.BOOL
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]

    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetCurrentProcess.argtypes = []

    k.IsProcessInJob.restype = wintypes.BOOL
    k.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                 ctypes.POINTER(wintypes.BOOL)]

    return k


def _close(k, handle, what):
    """Close a handle, and report the result instead of assuming success."""
    if not handle:
        return True
    if _FORCE_WIN32_FAILURE == "close_" + what:
        # record the failure, then close for real so the test does not leak
        _stats["close_failures"].append({"what": what, "handle": int(handle),
                                         "win32_error": 0, "forced": True})
        k.CloseHandle(handle)
        return False
    ok = k.CloseHandle(handle)
    if not ok:
        _stats["close_failures"].append({"what": what, "handle": int(handle),
                                         "win32_error": ctypes.get_last_error()})
        return False
    _stats["handles_closed"] += 1
    return True


def _wait_gone(k, handle, milliseconds):
    return k.WaitForSingleObject(handle, milliseconds) == WAIT_OBJECT_0


def _ensure_exit(k, pid, process_handle, reason):
    """Terminate a child created by this module and confirm it is gone.

    TerminateProcess is asynchronous, so its success only means the request was
    accepted. The exit is confirmed with WaitForSingleObject, and the exit code
    is read for the record. If confirmation fails the pid and the failed step
    are reported; a leaked process is never silently accepted.
    """
    if _wait_gone(k, process_handle, 0):
        return True

    ctypes.set_last_error(0)
    terminated = bool(k.TerminateProcess(process_handle, 1))
    term_err = ctypes.get_last_error()

    if not _wait_gone(k, process_handle, EXIT_WAIT_MS):
        detail = {
            "pid": pid, "reason": reason,
            "terminate_process_ok": terminated,
            "terminate_win32_error": term_err,
            "wait": "WAIT_TIMEOUT after %d ms" % EXIT_WAIT_MS,
        }
        _stats["termination_failures"].append(detail)
        raise JobError(
            "the child (pid %d) did not exit after TerminateProcess while "
            "handling %s; TerminateProcess ok=%s, win32 error %d"
            % (pid, reason, terminated, term_err))

    code = wintypes.DWORD()
    if not k.GetExitCodeProcess(process_handle, ctypes.byref(code)):
        _stats["termination_failures"].append({
            "pid": pid, "reason": reason,
            "get_exit_code_process": "failed",
            "win32_error": ctypes.get_last_error()})
    _stats["children_terminated"] += 1
    return True


def _open_nul_handles(k):
    """Three inheritable handles on NUL, used for the child's stdio."""
    attributes = _SECURITY_ATTRIBUTES()
    attributes.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
    attributes.lpSecurityDescriptor = None
    attributes.bInheritHandle = True

    handles = []
    try:
        for access in (GENERIC_READ | GENERIC_WRITE,) * 3:
            handle = k.CreateFileW(
                "NUL", access, FILE_SHARE_READ | FILE_SHARE_WRITE,
                ctypes.byref(attributes), OPEN_EXISTING, 0, None)
            if not handle or handle == wintypes.HANDLE(-1).value:
                raise JobError("CreateFileW(NUL) failed (win32 error %d)"
                               % ctypes.get_last_error())
            handles.append(handle)
    except BaseException:
        for handle in handles:
            k.CloseHandle(handle)
        raise
    return handles


def _attribute_list(k, handles):
    """A PROC_THREAD_ATTRIBUTE_HANDLE_LIST naming exactly these handles.

    This is what limits inheritance: CreateProcessW is called with
    bInheritHandles=True, but the child only receives the handles listed here,
    not every inheritable handle in this process.
    """
    size = ctypes.c_size_t(0)
    k.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
    if size.value == 0:
        raise JobError("InitializeProcThreadAttributeList returned no size")

    buffer = ctypes.create_string_buffer(size.value)
    if not k.InitializeProcThreadAttributeList(buffer, 1, 0, ctypes.byref(size)):
        raise JobError("InitializeProcThreadAttributeList failed (win32 error %d)"
                       % ctypes.get_last_error())

    array = (wintypes.HANDLE * len(handles))(*handles)
    if not k.UpdateProcThreadAttribute(
            buffer, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            ctypes.cast(array, ctypes.c_void_p), ctypes.sizeof(array),
            None, None):
        k.DeleteProcThreadAttributeList(buffer)
        raise JobError("UpdateProcThreadAttribute failed (win32 error %d)"
                       % ctypes.get_last_error())

    # the array must stay alive while the call uses it
    return buffer, array


class JobObject:
    """A job with KILL_ON_JOB_CLOSE."""

    def __init__(self, kernel32=None):
        self._kernel32 = kernel32 or _bind_kernel32()
        self.handle = None
        self.closed = False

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
        """Close the job handle. Returns True only if the close succeeded."""
        if self.handle is None:
            return True
        handle = self.handle
        ok = _close(self._kernel32, handle, "job")
        # The handle is invalid after CloseHandle whether or not it succeeded.
        # Treating it as open would invite a double close.
        self.handle = None
        self.closed = ok
        return ok

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False


def _environment_block(env):
    seen = {}
    for key, value in env.items():
        seen[key.upper()] = "%s=%s" % (key, value)
    return "\0".join(seen[k] for k in sorted(seen)) + "\0\0"


def spawn_in_job(cmd, env, timeout_seconds, kernel32=None, job=None,
                 on_spawned=None):
    """Start cmd in a job, wait, and kill the tree on timeout.

    Returns the child's exit code. Raises JobError if the job cannot be
    established: in that case the child is terminated before the exception
    leaves, so no measurement is taken without containment and no suspended
    process is left behind.

    `on_spawned(pid)` is called as soon as the pid is known, which lets a test
    track the process tree even when a later step fails.
    """
    kernel32 = kernel32 or _bind_kernel32()
    owns_job = job is None
    if owns_job:
        job = JobObject(kernel32)

    info = _PROCESS_INFORMATION()
    nul_handles = []
    created = False
    pid = None
    attribute = None
    try:
        nul_handles = _open_nul_handles(kernel32)

        startup = _STARTUPINFOEXW()
        startup.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        startup.StartupInfo.hStdInput = nul_handles[0]
        startup.StartupInfo.hStdOutput = nul_handles[1]
        startup.StartupInfo.hStdError = nul_handles[2]

        attribute = _attribute_list(kernel32, nul_handles)
        startup.lpAttributeList = ctypes.cast(attribute[0], ctypes.c_void_p)

        flags = (CREATE_SUSPENDED | CREATE_NO_WINDOW |
                 CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT)
        cmdline = ctypes.create_unicode_buffer(subprocess.list2cmdline(cmd))
        env_block = ctypes.create_unicode_buffer(_environment_block(env))

        ok = kernel32.CreateProcessW(
            None, cmdline, None, None, True, flags,
            ctypes.cast(env_block, wintypes.LPVOID), None,
            ctypes.byref(startup), ctypes.byref(info))
        if not ok:
            raise JobError("CreateProcessW failed (win32 error %d)"
                           % ctypes.get_last_error())

        created = True
        pid = int(info.dwProcessId)
        if not info.hProcess or not info.hThread:
            raise JobError("CreateProcessW returned no process or thread handle")
        if on_spawned is not None:
            on_spawned(pid)

        try:
            # The child is suspended: it has executed no instruction, so it
            # cannot have spawned anything outside the job.
            job.assign(info.hProcess)

            if _FORCE_WIN32_FAILURE == "resume":
                raise JobError("ResumeThread failed (forced for test)")
            resumed = kernel32.ResumeThread(info.hThread)
            if resumed == 0xFFFFFFFF:
                raise JobError("ResumeThread failed (win32 error %d)"
                               % ctypes.get_last_error())

            wait_ms = max(1, int(timeout_seconds * 1000))
            result = kernel32.WaitForSingleObject(info.hProcess, wait_ms)

            if result == WAIT_TIMEOUT:
                job.terminate()
                if not _wait_gone(kernel32, info.hProcess, EXIT_WAIT_MS):
                    raise JobError(
                        "the process tree (pid %d) did not exit within %d ms of "
                        "TerminateJobObject" % (pid, EXIT_WAIT_MS))
                raise TimeoutError("timed out after %ss" % timeout_seconds)

            if result != WAIT_OBJECT_0:
                raise JobError("WaitForSingleObject returned 0x%X" % result)

            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
                raise JobError("GetExitCodeProcess failed (win32 error %d)"
                               % ctypes.get_last_error())
            return code.value
        except BaseException as exc:
            # Anything that goes wrong after the child exists must leave no
            # process behind. This covers assign failure, resume failure and
            # every other exception raised in this block.
            #
            # If the cleanup itself fails, the original exception is still what
            # the caller sees, but the leaked pid is attached to it as a note so
            # it cannot be lost. Python 3.11+ has add_note; the attribute is the
            # fallback for older interpreters.
            if created:
                try:
                    _ensure_exit(kernel32, pid, info.hProcess, "spawn failure")
                except JobError as cleanup_error:
                    detail = ("cleanup after the original failure also failed; "
                              "pid %s may still be running: %s" % (pid, cleanup_error))
                    print("ERROR: %s" % detail, file=sys.stderr)
                    if hasattr(exc, "add_note"):
                        exc.add_note(detail)
                    else:
                        exc.cleanup_error = cleanup_error
            raise
    finally:
        if attribute is not None:
            kernel32.DeleteProcThreadAttributeList(attribute[0])
        for label, handle in zip(("nul_in", "nul_out", "nul_err"), nul_handles):
            _close(kernel32, handle, label)
        if created:
            _close(kernel32, info.hThread, "thread")
            _close(kernel32, info.hProcess, "process")
        if owns_job:
            job.close()


def find_descendants(root_pid):
    """PIDs that descend from root_pid, by ParentProcessId."""
    ps = ("Get-CimInstance Win32_Process | "
          "Select-Object ProcessId, ParentProcessId, Name | ConvertTo-Json -Depth 2")
    try:
        p = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120)
    except OSError as exc:
        raise JobError("could not list processes to find descendants of %d: %s"
                       % (root_pid, exc))
    except subprocess.TimeoutExpired:
        raise JobError("listing processes to find descendants of %d timed out"
                       % root_pid)
    if p.returncode != 0:
        raise JobError(
            "process listing for descendants of %d failed (rc=%d): %s"
            % (root_pid, p.returncode, (p.stderr or "").strip()[:200]))
    try:
        import json
        procs = json.loads(p.stdout or "[]")
    except ValueError:
        # An unreadable snapshot is not "no descendants": saying so would make
        # the leak test pass for the wrong reason.
        raise JobError(
            "process listing for descendants of %d was not JSON: %r"
            % (root_pid, (p.stdout or "")[:200]))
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
            child_pid = child.get("ProcessId")
            if child_pid in seen:
                continue
            seen.add(child_pid)
            found.append((child_pid, child.get("Name")))
            stack.append(child_pid)
    return found
