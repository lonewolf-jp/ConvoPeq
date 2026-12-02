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

Concurrency: the API is written for a single measurement runner calling it from
one thread at a time. It is not a general multi-threaded utility. Handler-level
CloseHandle failures are tracked per call (see spawn_in_job), so two processes
that happen to run concurrently in separate runners do not mix: each runner is a
separate process with its own module state. Two threads inside one process are
not supported; the statistics in `_stats` are module globals.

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
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000

# Rights needed to clean up a child whose process handle was NULL: terminate it
# (TerminateProcess), wait for it (SYNCHRONIZE), and read its exit code
# (GetExitCodeProcess needs PROCESS_QUERY_LIMITED_INFORMATION). Assign is not
# attempted on a recovered handle, so PROCESS_SET_QUOTA is not requested.
PROCESS_CLEANUP_BITS = (PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION
                        | SYNCHRONIZE)

CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
CREATE_NO_WINDOW = 0x08000000
EXTENDED_STARTUPINFO_PRESENT = 0x00080000

STARTF_USESTDHANDLES = 0x00000100

JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002

WAIT_OBJECT_0 = 0x00000000
WAIT_ABANDONED = 0x00000080
WAIT_TIMEOUT = 0x00000102
WAIT_FAILED = 0xFFFFFFFF
INFINITE = 0xFFFFFFFF

JobObjectBasicAccountingInformation = 1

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
    "wait_failures": [],
    "external_job_untouched": 0,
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
    """A Win32 step failed, or a cleanup could not be confirmed."""


class CloseFailure(JobError):
    """A run finished, but some handle could not be closed.

    `exit_code` is the child's exit code, so a caller can tell a completed
    measurement with a cleanup defect from a measurement that did not complete.
    """

    def __init__(self, message, exit_code=None):
        super().__init__(message)
        self.exit_code = exit_code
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

    k.GetProcessTimes.restype = wintypes.BOOL
    k.GetProcessTimes.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME)]

    return k


def _record_close_failure(what, handle, error, forced, sink):
    record = {"what": what, "handle": int(handle) if handle else None,
              "win32_error": error}
    if forced:
        record["forced"] = True
    _stats["close_failures"].append(record)
    if sink is not None:
        sink.append(dict(record))


def _close(k, handle, what, sink=None):
    """Close a handle, and report the result instead of assuming success.

    `sink` is an optional per-call list. The global statistics are kept for
    callers that read stats(); a caller that must not share them with another
    call passes its own sink and reads the failures from there.
    """
    if not handle:
        return True
    if _FORCE_WIN32_FAILURE == "close_" + what:
        # record the failure, then close for real so the test does not leak
        _record_close_failure(what, handle, 0, True, sink)
        k.CloseHandle(handle)
        return False
    ok = k.CloseHandle(handle)
    if not ok:
        _record_close_failure(what, handle, ctypes.get_last_error(), False, sink)
        return False
    _stats["handles_closed"] += 1
    return True


def _wait_result(k, handle, milliseconds, what="wait"):
    """WaitForSingleObject, with WAIT_FAILED kept distinct from WAIT_TIMEOUT."""
    result = k.WaitForSingleObject(handle, milliseconds)
    if result == WAIT_FAILED:
        error = ctypes.get_last_error()
        _stats["wait_failures"].append(
            {"what": what, "handle": int(handle), "win32_error": error})
        return result, error
    return result, 0


def _wait_gone(k, handle, milliseconds, what="wait"):
    result, error = _wait_result(k, handle, milliseconds, what)
    if result == WAIT_FAILED:
        raise JobError("WaitForSingleObject failed while %s (win32 error %d)"
                       % (what, error))
    return result == WAIT_OBJECT_0


def _ensure_exit(k, pid, process_handle, reason, what="cleanup"):
    """Terminate a child created by this module and confirm it is gone.

    TerminateProcess is asynchronous, so its success only means the request was
    accepted. The exit is confirmed with WaitForSingleObject, and the exit code
    is read for the record. If confirmation fails the pid and the failed step
    are reported; a leaked process is never silently accepted.

    children_terminated is incremented only after the wait has confirmed the
    exit AND GetExitCodeProcess has succeeded. A failed exit-code read is a
    failure, not a zero.
    """
    if not process_handle:
        raise JobError(
            "no process handle for pid %s while %s; the child cannot be waited "
            "for or terminated, so its state is unconfirmed" % (pid, what))
    result, error = _wait_result(k, process_handle, 0, what + ": already gone?")
    if result == WAIT_OBJECT_0:
        return True
    if result == WAIT_FAILED:
        raise JobError("WaitForSingleObject failed while %s (pid %d, win32 "
                       "error %d); cannot confirm the child's state"
                       % (what, pid, error))

    ctypes.set_last_error(0)
    terminated = bool(k.TerminateProcess(process_handle, 1))
    term_err = ctypes.get_last_error()

    result, error = _wait_result(k, process_handle, EXIT_WAIT_MS, what + ": terminate")
    if result != WAIT_OBJECT_0:
        detail = {
            "pid": pid, "reason": reason,
            "terminate_process_ok": terminated,
            "terminate_win32_error": term_err,
            "wait_result": "0x%X" % result if result != WAIT_FAILED else "WAIT_FAILED",
            "wait_win32_error": error,
        }
        _stats["termination_failures"].append(detail)
        raise JobError(
            "the child (pid %d) did not exit after TerminateProcess while "
            "handling %s; TerminateProcess ok=%s, win32 error %d, wait "
            "result %s, wait error %d"
            % (pid, reason, terminated, term_err, detail["wait_result"], error))

    code = wintypes.DWORD()
    if not k.GetExitCodeProcess(process_handle, ctypes.byref(code)):
        error = ctypes.get_last_error()
        _stats["termination_failures"].append({
            "pid": pid, "reason": reason,
            "get_exit_code_process": "failed", "win32_error": error})
        raise JobError(
            "GetExitCodeProcess failed after the child (pid %d) exited while "
            "handling %s (win32 error %d); the exit is not recorded as a "
            "success" % (pid, reason, error))

    _stats["children_terminated"] += 1
    return True


def _open_nul_handles(k, sink=None):
    """Three inheritable handles on NUL, used for the child's stdio."""
    attributes = _SECURITY_ATTRIBUTES()
    attributes.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
    attributes.lpSecurityDescriptor = None
    attributes.bInheritHandle = True

    handles = []
    labels = ("nul_in", "nul_out", "nul_err")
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
        # A close failure while unwinding must reach this call's sink, not be
        # lost behind the CreateFileW failure.
        for label, handle in zip(labels, handles):
            _close(k, handle, label, sink)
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


class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class JobObject:
    """A job with KILL_ON_JOB_CLOSE and an explicit close state.

    The close state is one of "open", "closed" or "failed". On a failed
    CloseHandle the handle value is kept but never passed to CloseHandle again:
    the API's failure does not tell us whether the handle is still valid, and a
    second close could release an unrelated handle that reused the value. The
    failure is reported, not hidden: close() keeps returning False and the
    original error is available in close_error.
    """

    def __init__(self, kernel32=None, close_sink=None):
        self._kernel32 = kernel32 or _bind_kernel32()
        self.handle = None
        self.close_state = "open"
        self.close_error = None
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
            self.close(close_sink)
            raise JobError("SetInformationJobObject failed (forced for test)")

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = self._kernel32.SetInformationJobObject(
            self.handle, JobObjectExtendedLimitInformation,
            ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            err = ctypes.get_last_error()
            # The handle exists but the job is unusable. Close it through the
            # caller's sink, so a close failure is part of the same call's
            # report instead of being visible only in the global statistics.
            self.close(close_sink)
            raise JobError("SetInformationJobObject failed (win32 error %d)" % err)

    def _require_open(self, what):
        if self.close_state != "open" or self.handle is None:
            raise JobError("%s on a job whose close state is %r"
                           % (what, self.close_state))

    def assign(self, process_handle):
        """Put an already-created (still suspended) process into the job."""
        self._require_open("AssignProcessToJobObject")
        if _FORCE_WIN32_FAILURE == "assign":
            raise JobError("AssignProcessToJobObject failed (forced for test)")

        ok = self._kernel32.AssignProcessToJobObject(self.handle, process_handle)
        if not ok:
            raise JobError("AssignProcessToJobObject failed (win32 error %d)"
                           % ctypes.get_last_error())
        _stats["jobs_assigned"] += 1

    def terminate(self):
        """Terminate every process in the job. Only the owner may call this."""
        self._require_open("TerminateJobObject")
        if _FORCE_WIN32_FAILURE == "terminate":
            raise JobError("TerminateJobObject failed (forced for test)")
        ok = self._kernel32.TerminateJobObject(self.handle, 1)
        if not ok:
            raise JobError("TerminateJobObject failed (win32 error %d)"
                           % ctypes.get_last_error())
        _stats["job_terminations"] += 1
        return True

    def active_processes(self):
        """Processes the kernel still counts in this job."""
        self._require_open("QueryInformationJobObject")
        info = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
        returned = wintypes.DWORD()
        ok = self._kernel32.QueryInformationJobObject(
            self.handle, JobObjectBasicAccountingInformation,
            ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(returned))
        if not ok:
            raise JobError("QueryInformationJobObject failed (win32 error %d)"
                           % ctypes.get_last_error())
        return int(info.ActiveProcesses)

    def wait_empty(self, milliseconds, poll_ms=10):
        """Wait until the kernel reports no active process in the job."""
        import time
        deadline = time.monotonic() + milliseconds / 1000.0
        while True:
            active = self.active_processes()
            if active == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_ms / 1000.0)

    def close(self, sink=None):
        """Close the job handle. True only when CloseHandle succeeded.

        A second call after a failure returns False (never True) and does not
        call CloseHandle again. `sink` receives this call's failure records.
        """
        if self.close_state == "closed":
            return True
        if self.close_state == "failed":
            return False
        if self.handle is None:
            raise JobError("job close state is 'open' but the handle is null")

        ok = _close(self._kernel32, self.handle, "job", sink)
        if ok:
            self.handle = None
            self.close_state = "closed"
            self.closed = True
        else:
            self.close_state = "failed"
            self.closed = False
            # Prefer this call's sink; fall back to the global list only for
            # callers that pass no sink.
            failures = sink if sink else _stats["close_failures"]
            self.close_error = failures[-1] if failures else None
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


def _note(exc, text):
    """Attach a cleanup failure to the original exception without replacing it.

    The text is only attached, never also printed here: the caller prints the
    exception once, and printing in both places showed the same close failure
    twice.
    """
    if hasattr(exc, "add_note"):
        exc.add_note(text)
    else:
        setattr(exc, "cleanup_error", text)


def _close_detail(failures):
    """One line describing this call's close failures, with no prefix."""
    return ("%d handle(s) could not be closed: %s"
            % (len(failures),
               "; ".join("%s (handle %s, win32 error %s)"
                         % (f.get("what"), f.get("handle"), f.get("win32_error"))
                         for f in failures)))


def _abort_child(k, job, owns_job, pid, process_handle, reason, assigned=True):
    """Terminate the child, and its tree only when this module owns the job.

    An external job belongs to the caller. Terminating it could kill processes
    the caller put there, so it is never touched: only the root is terminated,
    and the caller is told that descendants may remain. The campaign owns its
    job, so its path always terminates the tree.

    `assigned` is False when the child never reached the job (on_spawned or
    AssignProcessToJobObject failed). Terminating an empty job would be a lie
    about what was cleaned up, and an external job has no member from this call,
    so neither case reports remaining descendants.
    """
    job_problem = None
    if owns_job and assigned:
        try:
            job.terminate()
        except JobError as exc:
            job_problem = "TerminateJobObject failed: %s" % exc
        else:
            try:
                if not job.wait_empty(EXIT_WAIT_MS):
                    job_problem = ("the job still reports active processes after "
                                   "TerminateJobObject")
            except JobError as exc:
                job_problem = "could not query the job after termination: %s" % exc
    elif owns_job:
        # Nothing was assigned: there is no tree to terminate, only the root.
        pass
    elif assigned:
        _stats["external_job_untouched"] += 1

    _ensure_exit(k, pid, process_handle, reason)
    if not owns_job:
        if not assigned:
            return
        raise JobError(
            "the external job was supplied by the caller and was not "
            "terminated; only the root (pid %d) was killed. Descendants may "
            "remain in the caller's job" % pid)
    if job_problem:
        _stats["termination_failures"].append(
            {"pid": pid, "reason": reason, "job": job_problem})
        raise JobError("%s (pid %d); closing the job will kill the remaining "
                       "members" % (job_problem, pid))


def spawn_in_job(cmd, env, timeout_seconds, kernel32=None, job=None,
                 on_spawned=None, close_sink=None):
    """Start cmd in a job, wait, and kill the tree on timeout.

    Ownership contract:

      * job=None: this function creates the job, owns it, terminates it on any
        failure after the child exists, waits for the kernel to report no active
        process, and closes it. Killing the tree is this function's job.
      * job=<JobObject>: the caller owns the job. This function assigns the child
        and never calls TerminateJobObject on it, because the job may contain
        processes the caller owns. On failure only the root is terminated; the
        exception says that descendants may remain, and closing the job (the
        caller's decision) is what kills them.

    The child is created suspended, assigned while it has executed no
    instruction, and only then resumed.

    Returns the child's exit code. Every failure after CreateProcessW succeeds
    goes through cleanup: the root is terminated, its exit is confirmed, and
    only then are handles closed.

    A failure to close a handle after the child is gone is attached to the
    pending exception when there is one (add_note), or raised as JobError when
    the run otherwise succeeded. `close_sink` holds exactly this call's
    records; the global statistics are a separate, for-inspection copy.

    `on_spawned(pid)` is called as soon as the pid is known. If it raises, the
    child is still terminated: the callback runs inside the same cleanup scope
    as the rest of the spawn.

    `close_sink`, when given, is the list that receives this call's CloseHandle
    failures, including one during the job's own construction. A caller that
    must decide from its own failures passes one; it is never mixed with
    another call's list.
    """
    kernel32 = kernel32 or _bind_kernel32()
    owns_job = job is None
    if close_sink is None:
        close_sink = []
    if owns_job:
        try:
            job = JobObject(kernel32, close_sink)
        except BaseException as exc:
            # Construction can fail after the job handle exists. Its close
            # failure belongs to this call, not only to the global statistics.
            if close_sink:
                _note(exc, _close_detail(close_sink))
            raise

    info = _PROCESS_INFORMATION()
    nul_handles = []
    attribute = None
    created = False
    reaped = False
    aborted = False
    assigned = False
    process_handle_is_recovered = False
    pid = None
    if close_sink is None:
        close_sink = []
    outcome = None
    pending_exc = None

    try:
        nul_handles = _open_nul_handles(kernel32, close_sink)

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

        # lpApplicationName is NULL and the module is the first token of the
        # command line. This is deliberate: subprocess.list2cmdline already
        # quotes the executable, and Windows resolves a NULL application name by
        # the documented search order, then passes the rest as argv. Naming the
        # module twice would make a mismatch between the two spellings possible.
        ok = kernel32.CreateProcessW(
            None, cmdline, None, None, True, flags,
            ctypes.cast(env_block, wintypes.LPVOID), None,
            ctypes.byref(startup), ctypes.byref(info))
        if not ok:
            raise JobError("CreateProcessW failed (win32 error %d)"
                           % ctypes.get_last_error())

        # From this point the child exists. Everything below, including the
        # handle checks and on_spawned(), runs inside the cleanup scope.
        created = True
        pid = int(info.dwProcessId)

        try:
            # The two handles are independent. A NULL hProcess must not reach
            # _abort_child: WaitForSingleObject/TerminateProcess on NULL would
            # turn one error into a secondary one and hide the original.
            if not info.hProcess:
                # The child exists and is suspended, so it must be terminated.
                # A NULL handle cannot be waited on or terminated: recover a
                # handle by pid for the cleanup, then report the anomaly. The
                # recovered handle is used only to kill, wait for and read the
                # exit code; it is never assigned to a job or used to continue
                # the measurement. No NULL handle reaches WaitForSingleObject,
                # TerminateProcess or GetExitCodeProcess.
                recovered = kernel32.OpenProcess(PROCESS_CLEANUP_BITS, False, pid)
                if not recovered:
                    # OpenProcess failed, so the child cannot be terminated or
                    # waited for here. Passing NULL to _abort_child would only
                    # add a secondary error and cannot stop the child. Report
                    # the exit as unconfirmed, do not terminate an empty job,
                    # and let the original failure be the one the caller sees.
                    aborted = True
                    raise JobError(
                        "CreateProcessW returned no process handle for pid %s "
                        "and OpenProcess could not recover one (win32 error %d); "
                        "the child's exit is unconfirmed and the suspended "
                        "process may still be running"
                        % (pid, ctypes.get_last_error()))
                info.hProcess = recovered
                process_handle_is_recovered = True
                raise JobError(
                    "CreateProcessW succeeded but returned no process handle "
                    "(pid %s); a handle was recovered by pid so the child can be "
                    "terminated, but the spawn is not usable" % pid)
            if not info.hThread:
                # hProcess is usable, so the suspended child can still be
                # terminated through the normal cleanup path.
                raise JobError(
                    "CreateProcessW succeeded but returned no thread handle "
                    "(pid %s); the child was created suspended and cannot be "
                    "resumed" % pid)
            if on_spawned is not None:
                on_spawned(pid)

            job.assign(info.hProcess)
            assigned = True

            if _FORCE_WIN32_FAILURE == "resume":
                raise JobError("ResumeThread failed (forced for test)")
            resumed = kernel32.ResumeThread(info.hThread)
            if resumed == 0xFFFFFFFF:
                raise JobError("ResumeThread failed (win32 error %d)"
                               % ctypes.get_last_error())

            wait_ms = max(1, int(timeout_seconds * 1000))
            if _FORCE_WIN32_FAILURE == "wait_failed":
                result, wait_error = WAIT_FAILED, 1450
                _stats["wait_failures"].append({
                    "what": "measurement wait", "handle": int(info.hProcess),
                    "win32_error": wait_error, "forced": True})
            else:
                result, wait_error = _wait_result(kernel32, info.hProcess,
                                                  wait_ms, "measurement wait")

            if result == WAIT_TIMEOUT:
                timeout_error = TimeoutError("timed out after %ss" % timeout_seconds)
                if created and not reaped and not aborted:
                    aborted = True
                    try:
                        _abort_child(kernel32, job, owns_job, pid, info.hProcess,
                                     "timeout", assigned=assigned)
                    except BaseException as cleanup_error:
                        _note(timeout_error,
                              "cleanup after the timeout also failed; pid %s may "
                              "still be running: %s" % (pid, cleanup_error))
                raise timeout_error

            if result == WAIT_FAILED:
                raise JobError(
                    "WaitForSingleObject failed (win32 error %d); the wait "
                    "outcome is unknown, so it is not treated as a timeout"
                    % wait_error)
            if result != WAIT_OBJECT_0:
                raise JobError("WaitForSingleObject returned 0x%X" % result)

            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
                raise JobError("GetExitCodeProcess failed (win32 error %d)"
                               % ctypes.get_last_error())
            reaped = True
            outcome = code.value
        except BaseException as exc:
            if created and not reaped and not aborted:
                try:
                    _abort_child(kernel32, job, owns_job, pid, info.hProcess,
                                 "spawn failure", assigned=assigned)
                except BaseException as cleanup_error:
                    _note(exc, "cleanup after the original failure also failed; "
                               "pid %s may still be running: %s"
                               % (pid, cleanup_error))
                aborted = True
            raise
    except BaseException as exc:
        # Keep this call's own in-flight exception. sys.exc_info() in the
        # finally block would also see an exception that the caller is already
        # handling, and would attach a close failure to that unrelated one.
        pending_exc = exc
        raise
    finally:
        if attribute is not None:
            kernel32.DeleteProcThreadAttributeList(attribute[0])
        for label, handle in zip(("nul_in", "nul_out", "nul_err"), nul_handles):
            _close(kernel32, handle, label, close_sink)
        if created:
            # Close only the handles that exist. _close ignores a falsy handle,
            # but naming them separately keeps a NULL from being counted.
            if info.hThread:
                _close(kernel32, info.hThread, "thread", close_sink)
            if info.hProcess:
                _close(kernel32, info.hProcess,
                       "process_recovered" if process_handle_is_recovered
                       else "process", close_sink)
        if owns_job:
            job.close(close_sink)

        # Read this call's failures, not a global slice: another call would
        # otherwise contribute entries. The global list is still appended to,
        # for stats(), but the decision uses the per-call sink.
        #
        # This runs inside finally because an exception would otherwise leave
        # the block before reaching any check. A timeout or a JobError already
        # explains why the run failed, so the close failure is attached to it
        # (add_note) instead of replacing it. With no pending exception, the
        # close failure is the only error and is raised as such.
        if close_sink:
            detail = _close_detail(close_sink)
            pending = pending_exc
            if isinstance(pending, BaseException):
                # The measurement already failed: keep its type and reason, and
                # record the cleanup failure as a note on it. The caller prints
                # the exception once.
                _note(pending, detail)
            else:
                raise CloseFailure(detail, outcome)
    return outcome


_WMI_DATE = None


def _wmi_created_ms(value):
    """CreationDate from CIM JSON: /Date(ms)/, an int, or None."""
    global _WMI_DATE
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        return None
    if _WMI_DATE is None:
        import re
        _WMI_DATE = re.compile(r"/Date\((\d+)(?:[+-]\d+)?\)/")
    match = _WMI_DATE.search(value)
    return int(match.group(1)) if match else None


def process_creation_time(pid, kernel32=None):
    """Creation time of pid in milliseconds since the Unix epoch.

    Used to tell a real descendant from an unrelated process that reused a
    dead parent's PID. Raises JobError when the time cannot be read.
    """
    k = kernel32 or _bind_kernel32()
    handle = k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        raise JobError("OpenProcess(%d) failed (win32 error %d)"
                       % (pid, ctypes.get_last_error()))
    try:
        creation = wintypes.FILETIME()
        exit_time = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        if not k.GetProcessTimes(handle, ctypes.byref(creation),
                                 ctypes.byref(exit_time),
                                 ctypes.byref(kernel), ctypes.byref(user)):
            raise JobError("GetProcessTimes(%d) failed (win32 error %d)"
                           % (pid, ctypes.get_last_error()))
        ticks = ((creation.dwHighDateTime << 32) | creation.dwLowDateTime)
        return (ticks - 116444736000000000) // 10000
    finally:
        # Not counted in handles_closed: this helper handle is not part of a
        # measurement's six-handle contract.
        if not k.CloseHandle(handle):
            _stats["close_failures"].append({
                "what": "process_time", "handle": int(handle),
                "win32_error": ctypes.get_last_error()})
            print("WARNING: could not close the GetProcessTimes handle for pid %d"
                  % pid, file=sys.stderr)


def _list_processes():
    ps = ("Get-CimInstance Win32_Process | "
          "Select-Object ProcessId, ParentProcessId, Name, CreationDate | "
          "ConvertTo-Json -Depth 2")
    try:
        return subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120)
    except OSError as exc:
        raise JobError("could not list processes: %s" % exc)
    except subprocess.TimeoutExpired:
        raise JobError("listing processes timed out")


def find_descendants(root_pid, root_created=None, known=None, runner=None):
    """PIDs that descend from root_pid, by ParentProcessId and creation order.

    `known` is the accumulated membership from earlier calls: a dict of
    pid -> creation-ms. It records which PIDs this function has already
    attributed, so a descendant that has since been reparented (its parent
    exited) can still be recognised. It must not be used to skip the current
    snapshot: every call rebuilds the live descendant set from today's process
    list, and a remembered PID is returned only while it is still present with
    the same creation time.

    Membership rules:

      * The walk starts from the root and from every remembered PID whose
        snapshot entry is the same process (same creation time). Seeds are
        expanded once; a PID reached twice from two parents is walked once.
      * A child is accepted when it is new, or when the snapshot still shows
        the creation time already recorded. A different creation time means the
        PID was reused: the child is not reported and the remembered time is
        kept, so a later snapshot of the original process is still recognised.
      * A remembered time is filled in when it was unknown, never overwritten
        with a different one.
      * Windows keeps the ParentProcessId of a parent that has exited. A parent
        missing from the snapshot is therefore still walked, and its own
        remembered creation time (if any) is used for the reuse comparison; we
        never compare against a time of unknown origin.
      * PID, parent PID and creation time must be integers. bool is a subclass
        of int in Python and is refused explicitly.

    Limits, stated rather than hidden:

      * An intermediate that was never observed while alive cannot be linked:
        its child's ParentProcessId points at a PID with no known creation
        time. The function does not guess. Poll repeatedly and pass `known` to
        close that window.
      * PID reuse is rejected when both creation times are known: a child
        created before its claimed parent cannot be that parent's child, and a
        remembered PID whose creation time changed is a different process.
      * The root is never returned as its own descendant.
      * A process listing that fails, returns null, returns an empty array, or
        is not valid JSON raises JobError. "Cannot verify" is never reported as
        "no descendants".

    Returns every descendant that is alive in the snapshot passed to this
    call, as a list of {"pid", "name", "created"} dicts. A PID returned by an
    earlier call is returned again while it remains alive; only its exit
    removes it. An empty list therefore means "no live descendant in this
    snapshot", not "nothing new since last time".
    """
    if isinstance(root_pid, bool) or not isinstance(root_pid, int):
        raise JobError("root pid must be an integer, got %r" % (root_pid,))
    root_pid = int(root_pid)
    if root_created is not None:
        if isinstance(root_created, bool) or not isinstance(root_created, int):
            raise JobError("root creation time must be an integer, got %r"
                           % (root_created,))
        root_created = int(root_created)
    if known is None:
        known = {}
    for pid, created in list(known.items()):
        if isinstance(pid, bool) or not isinstance(pid, int) \
                or (created is not None
                    and (isinstance(created, bool)
                         or not isinstance(created, int))):
            raise JobError("known entry must be an integer pid and creation "
                           "time, got %r: %r" % (pid, created))
    if root_created is not None:
        known[root_pid] = root_created

    p = (runner or _list_processes)()
    if getattr(p, "returncode", 0) != 0:
        raise JobError(
            "process listing failed (rc=%s): %s"
            % (getattr(p, "returncode", "?"),
               (getattr(p, "stderr", "") or "").strip()[:200]))

    import json
    text = getattr(p, "stdout", "") or ""
    try:
        procs = json.loads(text)
    except ValueError:
        raise JobError("process listing was not JSON: %r" % text[:200])

    if procs is None:
        raise JobError("process listing was JSON null, not a process array")
    if isinstance(procs, dict):
        procs = [procs]
    if not isinstance(procs, list):
        raise JobError("process listing was %s, not an array"
                       % type(procs).__name__)
    if not procs:
        # The query has no filter, so at least PowerShell itself must appear.
        # An empty array means the listing did not work, not "no processes".
        raise JobError("process listing was empty; cannot verify descendants")

    records = []
    for proc in procs:
        if not isinstance(proc, dict):
            raise JobError("process listing entry is not an object: %r"
                           % (proc,))
        pid = proc.get("ProcessId")
        ppid = proc.get("ParentProcessId")
        if isinstance(pid, bool) or isinstance(ppid, bool) \
                or not isinstance(pid, int) or not isinstance(ppid, int):
            raise JobError("process listing entry has no integer pid/parent: %r"
                           % (proc,))
        created = _wmi_created_ms(proc.get("CreationDate"))
        if isinstance(created, bool) or (created is not None
                                        and not isinstance(created, int)):
            raise JobError("process listing entry has an invalid creation "
                           "time: %r" % (proc,))
        records.append({"pid": pid, "parent": ppid,
                        "name": proc.get("Name"),
                        "created": created})

    current = {}
    for record in records:
        # First occurrence wins; duplicate PIDs in one listing are not trusted
        # to be different processes.
        current.setdefault(record["pid"], record)

    children = {}
    for record in records:
        children.setdefault(record["parent"], []).append(record)

    def live_same_process(pid):
        """The snapshot entry for pid, or None when it is gone or reused."""
        record = current.get(pid)
        if record is None:
            return None
        remembered = known.get(pid)
        if remembered is None or record["created"] is None:
            # No creation time to compare; the snapshot cannot show reuse.
            return record
        if record["created"] != remembered:
            return None
        return record

    # Seeds: the root while it is still the same process, plus every remembered
    # member whose snapshot entry is still that process. Expanding a remembered
    # member keeps a grandchild visible after its parent exited and it was
    # reparented away from the root. Each seed appears once.
    seeds = []
    seen_seeds = set()
    if live_same_process(root_pid) is not None or root_pid not in current:
        # A missing root is still walked: Windows children keep the
        # ParentProcessId of a parent that has exited.
        seeds.append(root_pid)
        seen_seeds.add(root_pid)
    for pid in known:
        if pid in seen_seeds:
            continue
        if pid in current:
            if live_same_process(pid) is None:
                continue
        # Not in the snapshot: walk it anyway, because a child may still name it
        # as parent. Its own remembered time is used for the comparison.
        seeds.append(pid)
        seen_seeds.add(pid)

    found = {}
    # Seeds are marked visited: a cycle that returns to a seed must not expand
    # it a second time. visited is the only thing that ends such a cycle when
    # the creation times are equal, so it must contain every seed.
    visited = set(seeds) | {root_pid}
    pending = list(seeds)
    while pending:
        parent = pending.pop()
        parent_created = known.get(parent)
        for child in children.get(parent, []):
            pid = child["pid"]
            if pid == root_pid or pid in visited:
                continue
            created = child["created"]
            remembered = known.get(pid)
            if remembered is not None and created is not None \
                    and created != remembered:
                # The PID now belongs to a different process. Do not report it
                # and do not overwrite the remembered time.
                continue
            if parent_created is not None and created is not None \
                    and created < parent_created:
                # The PID was reused by a process created before the parent.
                continue
            visited.add(pid)
            if remembered is None and created is not None:
                known[pid] = created
            found[pid] = {"pid": pid, "name": child["name"],
                          "created": created}
            pending.append(pid)

    # A remembered member that is still alive is a live descendant even when
    # this snapshot no longer links it to the root (its parent has exited).
    for pid in seeds:
        if pid == root_pid or pid in found:
            continue
        record = current.get(pid)
        if record is None:
            continue
        found[pid] = {"pid": pid, "name": record["name"],
                      "created": record["created"]}

    return sorted(found.values(), key=lambda item: item["pid"])
