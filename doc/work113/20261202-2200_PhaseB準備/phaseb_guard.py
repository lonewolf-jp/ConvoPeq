"""Single-run guard for the Phase B campaign.

The guard owns the sanctioned launch path and keeps the measurement process in a
KILL_ON_JOB_CLOSE Job Object. It does not modify campaign3.py or win_job.py.

On a watchdog stop, the guard sends CTRL_BREAK_EVENT to the child's process
group and waits for a bounded grace period. The current campaign3.py has no
SIGBREAK handler, so the default console handling exits the process without
running its Python partial-output preservation handler. If the child does not
exit within the grace period, the guard terminates the Job Object. Either path
can leave the flushed CSV at .tmp; the guard does not create an .incomplete
file.

A subsequent campaign3.py run that passes its input, interval, and fingerprint
preflight reaches _stash_stale_tmp() and moves the stale file to .tmp.previous
before opening a new .tmp. If that preflight fails first, the stale .tmp remains.

The named mutex protects the sanctioned launcher path only. The watchdog detects
and stops competing runs; a direct invocation of campaign3.py that bypasses this
guard is not prevented by the mutex.

The lock file is a human-readable companion record. The kernel mutex, not the
lock file, provides atomic exclusion.

Usage:
    python phaseb_guard.py --campaign-dir <dir> --settings settings.json
    python phaseb_guard.py --probe-seconds 20        (lock test only)
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import datetime
import json
import ntpath
import os
import subprocess
import sys
import threading
import time

import importlib.util

WIN_JOB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "20261202-0053_キャンペ3", "win_job.py")
_spec = importlib.util.spec_from_file_location("phaseb_win_job", WIN_JOB_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError("could not load the existing campaign 3 win_job.py")
win_job = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(win_job)


HERE = os.path.dirname(os.path.abspath(__file__))
LOCK_PATH = os.path.join(HERE, "phaseb-run.lock")
MUTEX_NAME = r"Local\ConvoPeq.PhaseB.Campaign3.Run"
ERROR_ALREADY_EXISTS = 183
ERROR_NO_MORE_FILES = 18
TH32CS_SNAPPROCESS = 0x2
INVALID_HANDLE_VALUE = wt.HANDLE(-1).value
CREATE_NEW_PROCESS_GROUP = 0x00000200
STARTF_USESTDHANDLES = 0x00000100
HANDLE_FLAG_INHERIT = 0x00000001
CTRL_BREAK_EVENT = 1
STOP_GRACE_SECONDS = 5.0
EXIT_WAIT_MS = 30000

# Test-only fault injection. Never set by the CLI.
_FORCE_ASSIGN_FAILURE = False


class GuardError(Exception):
    """A preflight, Win32, or cleanup operation failed closed."""

    def __init__(self, message, exit_code=5, child_exit_confirmed=None,
                 child_may_have_run=False, job_tree_exit_confirmed=None):
        super().__init__(message)
        self.exit_code = exit_code
        self.child_exit_confirmed = child_exit_confirmed
        self.child_may_have_run = bool(child_may_have_run)
        self.job_tree_exit_confirmed = job_tree_exit_confirmed


class StopResult:
    def __init__(self, ctrl_break_sent, forced, exit_confirmed,
                 returncode, job_tree_exit_confirmed=True, detail=""):
        self.ctrl_break_sent = bool(ctrl_break_sent)
        self.forced = bool(forced)
        self.exit_confirmed = bool(exit_confirmed)
        self.returncode = returncode
        self.job_tree_exit_confirmed = bool(job_tree_exit_confirmed)
        self.detail = detail


def _bind_kernel32():
    """Use the already-audited Win32 declarations from win_job.py."""
    k = win_job._bind_kernel32()

    k.CreateMutexW.restype = wt.HANDLE
    k.CreateMutexW.argtypes = [wt.LPVOID, wt.BOOL, wt.LPCWSTR]

    k.CreateToolhelp32Snapshot.restype = wt.HANDLE
    k.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
    k.Process32FirstW.restype = wt.BOOL
    k.Process32FirstW.argtypes = [wt.HANDLE, wt.LPVOID]
    k.Process32NextW.restype = wt.BOOL
    k.Process32NextW.argtypes = [wt.HANDLE, wt.LPVOID]

    k.CreatePipe.restype = wt.BOOL
    k.CreatePipe.argtypes = [
        ctypes.POINTER(wt.HANDLE), ctypes.POINTER(wt.HANDLE),
        ctypes.POINTER(win_job._SECURITY_ATTRIBUTES), wt.DWORD]
    k.SetHandleInformation.restype = wt.BOOL
    k.SetHandleInformation.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD]

    k.GenerateConsoleCtrlEvent.restype = wt.BOOL
    k.GenerateConsoleCtrlEvent.argtypes = [wt.DWORD, wt.DWORD]

    k.LocalFree.restype = wt.HLOCAL
    k.LocalFree.argtypes = [wt.HLOCAL]
    return k


kernel32 = _bind_kernel32()
shell32 = ctypes.WinDLL("shell32", use_last_error=True)
shell32.CommandLineToArgvW.restype = ctypes.POINTER(wt.LPWSTR)
shell32.CommandLineToArgvW.argtypes = [wt.LPCWSTR, ctypes.POINTER(ctypes.c_int)]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wt.DWORD), ("szExeFile", wt.WCHAR * 260),
    ]


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _win_error(operation):
    return GuardError("%s failed (win32 error %d)"
                      % (operation, ctypes.get_last_error()))


def exe_pids(name="ConvoPeq.exe"):
    """Return matching PIDs; distinguish an empty snapshot from API failure."""
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        raise _win_error("CreateToolhelp32Snapshot")

    pids = []
    primary_error = None
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)

        if not kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            error = ctypes.get_last_error()
            if error != ERROR_NO_MORE_FILES:
                raise GuardError("Process32FirstW failed (win32 error %d)" % error)
            return []

        while True:
            if entry.szExeFile.casefold() == name.casefold():
                pids.append(int(entry.th32ProcessID))
            if kernel32.Process32NextW(snap, ctypes.byref(entry)):
                continue
            error = ctypes.get_last_error()
            if error == ERROR_NO_MORE_FILES:
                break
            raise GuardError("Process32NextW failed (win32 error %d)" % error)
        return pids
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if not kernel32.CloseHandle(snap):
            close_error = GuardError(
                "CloseHandle(snapshot) failed (win32 error %d)"
                % ctypes.get_last_error())
            if primary_error is None:
                raise close_error
            if hasattr(primary_error, "add_note"):
                primary_error.add_note(str(close_error))


def _command_line_argv(command_line):
    """Parse a WMI command line with Windows' native argv quoting rules."""
    if not isinstance(command_line, str) or not command_line.strip():
        raise GuardError("process command line is empty or not text")
    argc = ctypes.c_int()
    argv = shell32.CommandLineToArgvW(command_line, ctypes.byref(argc))
    if not argv:
        raise _win_error("CommandLineToArgvW")
    try:
        values = [argv[index] for index in range(argc.value)]
    finally:
        if kernel32.LocalFree(ctypes.cast(argv, wt.HLOCAL)):
            raise _win_error("LocalFree(CommandLineToArgvW)")
    if len(values) < 2:
        return values
    return values


def _python_script_index(argv):
    """Find the script operand after Python interpreter options."""
    index = 1
    takes_value = {"-W", "-X", "--check-hash-based-pycs"}
    while index < len(argv):
        token = argv[index]
        if token in ("-m", "-c", "-"):
            return None
        if token in takes_value:
            index += 2
            continue
        if token == "--":
            index += 1
            break
        if token.startswith("-"):
            index += 1
            continue
        return index
    return index if index < len(argv) else None


def is_campaign3_run_command(command_line):
    """True only when the Python script operand is campaign3.py and --run is standalone."""
    argv = _command_line_argv(command_line)
    script_index = _python_script_index(argv)
    if script_index is None or script_index >= len(argv):
        return False
    script = ntpath.basename(argv[script_index]).casefold()
    return (script == "campaign3.py"
            and "--run" in argv[script_index + 1:])


def campaign3_runs(timeout=60, executable="powershell"):
    """Return [(pid, command line)] or raise when process enumeration is unsure."""
    ps = (
        "$ErrorActionPreference = 'Stop'; "
        "$rows = @(Get-CimInstance Win32_Process | "
        "Where-Object { $_.Name -eq 'python.exe' } | "
        "Select-Object ProcessId,CommandLine); "
        "ConvertTo-Json -InputObject $rows -Compress"
    )
    try:
        out = subprocess.run(
            [executable, "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise GuardError("PowerShell process query could not be completed: %s" % exc)

    if out.returncode != 0:
        detail = (out.stderr or out.stdout or "").strip()[:300]
        raise GuardError("PowerShell process query exited %d: %s"
                         % (out.returncode, detail or "no diagnostic output"))

    text = (out.stdout or "").strip()
    if not text:
        raise GuardError("PowerShell process query returned empty output")
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise GuardError("PowerShell process query returned invalid JSON: %s" % exc)

    if data is None:
        raise GuardError("PowerShell process query returned JSON null")
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise GuardError("PowerShell process query returned %s, not an array"
                         % type(data).__name__)

    rows = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise GuardError("PowerShell process row %d is not an object" % index)
        pid = item.get("ProcessId")
        command = item.get("CommandLine")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise GuardError("PowerShell process row %d has invalid ProcessId" % index)
        if not isinstance(command, str) or not command.strip():
            raise GuardError("PowerShell process row %d has no readable CommandLine"
                             % index)
        if is_campaign3_run_command(command):
            rows.append((pid, command))
    return rows


def acquire_mutex():
    handle = kernel32.CreateMutexW(None, True, MUTEX_NAME)
    error = ctypes.get_last_error()
    if not handle:
        raise GuardError("CreateMutexW failed (win32 error %d)" % error)
    if error == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return None
    return handle


def read_lock():
    try:
        with open(LOCK_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def write_lock(info):
    # This is a human-readable companion record, not the mutex itself.
    with open(LOCK_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)


def _create_child_in_job(cmd, cwd, force_assign_failure=False):
    """Create suspended, attach stdout pipe, assign to Job Object, then resume."""
    job = None
    process_info = win_job._PROCESS_INFORMATION()
    attribute = None
    read_handle = wt.HANDLE()
    write_handle = wt.HANDLE()
    stdin_handle = wt.HANDLE()
    stdout_stream = None
    stdout_fd = None
    created = False
    assigned = False
    child_may_have_run = False
    job_tree_exit_confirmed = None
    cleanup_error_detail = None
    primary = None

    try:
        job = win_job.JobObject(kernel32)

        security = win_job._SECURITY_ATTRIBUTES()
        security.nLength = ctypes.sizeof(security)
        security.lpSecurityDescriptor = None
        security.bInheritHandle = True

        if not kernel32.CreatePipe(ctypes.byref(read_handle),
                                   ctypes.byref(write_handle),
                                   ctypes.byref(security), 0):
            raise _win_error("CreatePipe(stdout)")
        if not kernel32.SetHandleInformation(
                read_handle, HANDLE_FLAG_INHERIT, 0):
            raise _win_error("SetHandleInformation(stdout read)")

        stdin_handle = kernel32.CreateFileW(
            "NUL", win_job.GENERIC_READ,
            win_job.FILE_SHARE_READ | win_job.FILE_SHARE_WRITE,
            ctypes.byref(security), win_job.OPEN_EXISTING, 0, None)
        if not stdin_handle or stdin_handle == INVALID_HANDLE_VALUE:
            raise _win_error("CreateFileW(NUL stdin)")

        startup = win_job._STARTUPINFOEXW()
        startup.StartupInfo.cb = ctypes.sizeof(win_job._STARTUPINFOEXW)
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        startup.StartupInfo.hStdInput = stdin_handle
        startup.StartupInfo.hStdOutput = write_handle
        startup.StartupInfo.hStdError = write_handle

        attribute = win_job._attribute_list(
            kernel32, [stdin_handle, write_handle])
        startup.lpAttributeList = ctypes.cast(attribute[0], ctypes.c_void_p)

        command_line = ctypes.create_unicode_buffer(
            subprocess.list2cmdline([str(part) for part in cmd]))
        environment = ctypes.create_unicode_buffer(
            win_job._environment_block(os.environ))
        flags = (win_job.CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP |
                 win_job.CREATE_UNICODE_ENVIRONMENT |
                 win_job.EXTENDED_STARTUPINFO_PRESENT)

        ok = kernel32.CreateProcessW(
            str(cmd[0]), command_line, None, None, True, flags,
            ctypes.cast(environment, wt.LPVOID), os.path.abspath(cwd),
            ctypes.byref(startup), ctypes.byref(process_info))
        if not ok:
            raise _win_error("CreateProcessW")

        created = True
        if not process_info.hProcess:
            recovered = kernel32.OpenProcess(
                win_job.PROCESS_CLEANUP_BITS, False,
                process_info.dwProcessId)
            if not recovered:
                raise GuardError(
                    "CreateProcessW returned no process handle for pid %d; "
                    "OpenProcess cleanup recovery failed (win32 error %d)"
                    % (process_info.dwProcessId, ctypes.get_last_error()),
                    child_exit_confirmed=False)
            process_info.hProcess = recovered
            raise win_job.JobError(
                "CreateProcessW returned no process handle for pid %d; "
                "a cleanup-only handle was recovered" % process_info.dwProcessId)
        if not process_info.hThread:
            raise win_job.JobError(
                "CreateProcessW returned no primary thread handle for pid %d"
                % process_info.dwProcessId)
        # Parent must close its copies of the inherited write and stdin handles.
        parent_write = write_handle
        write_handle = wt.HANDLE()
        if not kernel32.CloseHandle(parent_write):
            raise _win_error("CloseHandle(parent stdout write)")
        parent_stdin = stdin_handle
        stdin_handle = wt.HANDLE()
        if not kernel32.CloseHandle(parent_stdin):
            raise _win_error("CloseHandle(parent stdin)")

        import msvcrt
        stdout_fd = msvcrt.open_osfhandle(
            int(read_handle.value), os.O_RDONLY | os.O_BINARY)
        read_handle = wt.HANDLE()
        stdout_stream = os.fdopen(stdout_fd, "r", encoding="utf-8",
                                  errors="replace", newline="")
        stdout_fd = None

        if force_assign_failure or _FORCE_ASSIGN_FAILURE:
            raise win_job.JobError(
                "AssignProcessToJobObject failed (forced for test)")
        job.assign(process_info.hProcess)
        assigned = True

        resumed = kernel32.ResumeThread(process_info.hThread)
        if resumed != 0xFFFFFFFF:
            child_may_have_run = resumed <= 1
        if resumed == 0xFFFFFFFF:
            raise _win_error("ResumeThread")
        if resumed != 1:
            raise GuardError(
                "ResumeThread returned previous suspend count %d; expected 1 "
                "to confirm the primary thread is running" % resumed)

        primary_thread = process_info.hThread
        process_info.hThread = wt.HANDLE()
        if not kernel32.CloseHandle(primary_thread):
            raise _win_error("CloseHandle(primary thread)")

        return GuardChild(kernel32, job, process_info.hProcess,
                          int(process_info.dwProcessId), stdout_stream)
    except BaseException as exc:
        primary = exc
        child_exit_confirmed = getattr(exc, "child_exit_confirmed", None)
        job_tree_exit_confirmed = getattr(
            exc, "job_tree_exit_confirmed", job_tree_exit_confirmed)
        if created and process_info.hProcess:
            if assigned and job is not None:
                try:
                    job.terminate()
                    if not job.wait_empty(EXIT_WAIT_MS):
                        raise win_job.JobError(
                            "job remained active after TerminateJobObject")
                    child_exit_confirmed = True
                    job_tree_exit_confirmed = True
                except Exception as job_error:
                    job_tree_exit_confirmed = False
                    try:
                        win_job._ensure_exit(
                            kernel32, int(process_info.dwProcessId),
                            process_info.hProcess, "spawn failure")
                        child_exit_confirmed = True
                        cleanup_error_detail = (
                            "Job Object cleanup failed (%s); root process exit "
                            "was confirmed, but process-tree exit was not"
                            % job_error)
                    except Exception as root_error:
                        child_exit_confirmed = False
                        cleanup_error_detail = (
                            "Job Object cleanup failed (%s); direct child cleanup "
                            "also failed (%s)" % (job_error, root_error))
            else:
                try:
                    win_job._ensure_exit(
                        kernel32, int(process_info.dwProcessId),
                        process_info.hProcess, "unassigned suspended child")
                    child_exit_confirmed = True
                except Exception as cleanup_error:
                    child_exit_confirmed = False
                    cleanup_error_detail = str(cleanup_error)
        cleanup_errors = []
        if stdout_stream is not None:
            try:
                stdout_stream.close()
            except OSError as close_error:
                cleanup_errors.append("stdout stream close failed: %s" % close_error)
        if stdout_fd is not None:
            try:
                os.close(stdout_fd)
            except OSError as close_error:
                cleanup_errors.append("stdout fd close failed: %s" % close_error)
        if process_info.hThread:
            thread_handle = process_info.hThread
            process_info.hThread = wt.HANDLE()
            if not kernel32.CloseHandle(thread_handle):
                cleanup_errors.append(
                    "primary thread CloseHandle failed (win32 error %d)"
                    % ctypes.get_last_error())
        if process_info.hProcess:
            process_handle = process_info.hProcess
            process_info.hProcess = wt.HANDLE()
            if not kernel32.CloseHandle(process_handle):
                cleanup_errors.append(
                    "process CloseHandle failed (win32 error %d)"
                    % ctypes.get_last_error())
        if job is not None and not job.close():
            cleanup_errors.append(
                "Job Object CloseHandle failed: %s" % job.close_error)
        message = "STOP: child launch failed: %s" % exc
        if cleanup_error_detail:
            message += "; child cleanup: " + cleanup_error_detail
        if cleanup_errors:
            message += "; cleanup: " + "; ".join(cleanup_errors)
        raise GuardError(message, exit_code=5,
                         child_exit_confirmed=child_exit_confirmed,
                         child_may_have_run=child_may_have_run,
                         job_tree_exit_confirmed=job_tree_exit_confirmed) from exc
    finally:
        if attribute is not None:
            kernel32.DeleteProcThreadAttributeList(attribute[0])
        close_errors = []
        for label, handle in (("stdout write", write_handle),
                              ("stdin", stdin_handle), ("stdout read", read_handle)):
            if handle and not kernel32.CloseHandle(handle):
                close_errors.append("%s CloseHandle failed (win32 error %d)"
                                    % (label, ctypes.get_last_error()))
        if close_errors:
            detail = "; ".join(close_errors)
            if primary is not None:
                print("STOP: launch cleanup handle close failure: %s" % detail,
                      file=sys.stderr)
            else:
                raise GuardError(detail, exit_code=5)


class GuardChild:
    def __init__(self, k, job, process_handle, pid, stdout):
        self.kernel32 = k
        self.job = job
        self.process_handle = process_handle
        self.pid = pid
        self.stdout = stdout
        self.returncode = None
        self.closed = False

    def wait(self, timeout=None):
        milliseconds = (0xFFFFFFFF if timeout is None
                        else max(0, int(timeout * 1000)))
        result, error = win_job._wait_result(
            self.kernel32, self.process_handle, milliseconds, "guard child wait")
        if result == win_job.WAIT_TIMEOUT:
            return None
        if result == win_job.WAIT_FAILED:
            raise GuardError("WaitForSingleObject(child) failed (win32 error %d)"
                             % error, exit_code=7)
        if result != win_job.WAIT_OBJECT_0:
            raise GuardError("WaitForSingleObject(child) returned 0x%X"
                             % result, exit_code=7)
        code = wt.DWORD()
        if not self.kernel32.GetExitCodeProcess(
                self.process_handle, ctypes.byref(code)):
            raise GuardError("GetExitCodeProcess(child) failed (win32 error %d)"
                             % ctypes.get_last_error(), exit_code=7)
        self.returncode = int(code.value)
        return self.returncode

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []

        # Reap any member still in the job before releasing its last handle.
        if self.job is not None:
            try:
                active = self.job.active_processes()
                if active:
                    self.job.terminate()
                    if not self.job.wait_empty(EXIT_WAIT_MS):
                        errors.append("Job Object remained active during close")
            except Exception as exc:
                errors.append("Job Object termination/check failed: %s" % exc)
            if not self.job.close():
                errors.append("job CloseHandle failed: %s" % self.job.close_error)

        # KILL_ON_JOB_CLOSE should have ended the root as well. Confirm it before
        # discarding the process handle; a direct-process fallback is last resort.
        if self.process_handle:
            try:
                code = self.wait(EXIT_WAIT_MS / 1000.0)
                if code is None:
                    if not self.kernel32.TerminateProcess(self.process_handle, 1):
                        term_error = ctypes.get_last_error()
                        try:
                            code = self.wait(0)
                        except GuardError:
                            code = None
                        if code is None:
                            errors.append(
                                "TerminateProcess after job close failed "
                                "(win32 error %d); child exit unconfirmed" % term_error)
                    if code is None:
                        try:
                            code = self.wait(EXIT_WAIT_MS / 1000.0)
                        except GuardError as exc:
                            errors.append("child wait after fallback termination failed: %s"
                                          % exc)
                        if code is None:
                            errors.append("child remained active after fallback termination")
            except GuardError as exc:
                errors.append("child exit confirmation failed: %s" % exc)
            if not self.kernel32.CloseHandle(self.process_handle):
                errors.append("process CloseHandle failed (win32 error %d)"
                              % ctypes.get_last_error())
            self.process_handle = None

        if self.stdout is not None:
            try:
                self.stdout.close()
            except OSError as exc:
                errors.append("stdout close: %s" % exc)
        if errors:
            raise GuardError("; ".join(errors), exit_code=7)


def _ensure_job_empty(child, grace_ms=EXIT_WAIT_MS):
    """Return the number of leftover job members that had to be terminated."""
    try:
        active = child.job.active_processes()
        if active == 0:
            return 0
        child.job.terminate()
        if not child.job.wait_empty(grace_ms):
            raise GuardError("Job Object remained active after TerminateJobObject",
                             exit_code=7)
        return active
    except Exception as exc:
        raise GuardError("could not confirm Job Object cleanup: %s" % exc,
                         exit_code=7)


def _stop_child(child, grace_seconds=STOP_GRACE_SECONDS):
    """Request CTRL+BREAK, then force-stop and confirm the process/job."""
    sent = bool(kernel32.GenerateConsoleCtrlEvent(
        CTRL_BREAK_EVENT, child.pid))
    signal_error = None if sent else ctypes.get_last_error()

    try:
        code = child.wait(grace_seconds)
    except GuardError:
        code = None

    if code is not None:
        try:
            leftovers = _ensure_job_empty(child)
            detail_parts = []
            if leftovers:
                detail_parts.append("terminated %d remaining job member(s)" % leftovers)
            if not sent:
                detail_parts.append(
                    "GenerateConsoleCtrlEvent failed (win32 error %d)" % signal_error)
            return StopResult(sent, bool(leftovers), True, code, True,
                              "; ".join(detail_parts))
        except GuardError as exc:
            return StopResult(sent, False, True, code, False, str(exc))

    detail_parts = []
    try:
        child.job.terminate()
        if not child.job.wait_empty(EXIT_WAIT_MS):
            raise GuardError("Job Object did not become empty after termination")
        code = child.wait(EXIT_WAIT_MS / 1000.0)
        if code is None:
            raise GuardError("child did not exit after TerminateJobObject",
                             exit_code=7)
        tree_ok = True
    except Exception as job_error:
        tree_ok = False
        detail_parts.append("TerminateJobObject: %s" % job_error)
        # Fallback for the direct child. Closing the KILL_ON_JOB_CLOSE job in
        # GuardChild.close() remains the final process-tree containment step.
        try:
            code = child.wait(0)
        except GuardError:
            code = None
        if code is None:
            if not child.kernel32.TerminateProcess(child.process_handle, 1):
                term_error = ctypes.get_last_error()
                try:
                    code = child.wait(0)
                except GuardError:
                    code = None
                if code is None:
                    raise GuardError(
                        "TerminateProcess(child) failed (win32 error %d); "
                        "child exit is unconfirmed" % term_error, exit_code=7)
            if code is None:
                code = child.wait(EXIT_WAIT_MS / 1000.0)
        if code is None:
            raise GuardError("child did not exit after TerminateProcess",
                             exit_code=7)

    if not sent:
        detail_parts.append("GenerateConsoleCtrlEvent failed (win32 error %d)"
                            % signal_error)
    return StopResult(sent, True, True, code, tree_ok,
                      "; ".join(detail_parts))

def watchdog_check(state, stop, child_pid, last_cmd_check,
                   now_fn=now, monotonic_fn=time.monotonic):
    """One watchdog iteration. Any inability to observe is a hard violation."""
    try:
        pids = exe_pids()
        state["exe_samples"] += 1
        if len(pids) > state["max_exe"]:
            state["max_exe"] = len(pids)
        if len(pids) > 1:
            state["violations"].append({
                "at": now_fn(), "kind": "more than one ConvoPeq.exe",
                "pids": pids})
            stop.set()
            return last_cmd_check

        current = monotonic_fn()
        if current - last_cmd_check >= 3.0:
            last_cmd_check = current
            state["cmdline_checks"] += 1
            others = [(pid, command) for pid, command in campaign3_runs(timeout=5)
                      if pid != child_pid]
            if others:
                state["other_runs"].append({
                    "at": now_fn(), "processes": others})
                state["violations"].append({
                    "at": now_fn(), "kind": "another campaign3.py --run",
                    "processes": others})
                stop.set()
    except Exception as exc:
        state["violations"].append({
            "at": now_fn(), "kind": "watchdog error", "error": str(exc)})
        stop.set()
    return last_cmd_check


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", default=None)
    ap.add_argument("--settings", default="settings.json")
    ap.add_argument("--probe-seconds", type=int, default=0)
    ap.add_argument("--output-log", default=os.path.join(HERE, "phaseb-run-stdout.log"))
    ap.add_argument("--summary", default=os.path.join(HERE, "phaseb-guard-summary.json"))
    return ap


def main():
    args = build_parser().parse_args()
    started = now()
    pid = os.getpid()

    try:
        mutex = acquire_mutex()
    except GuardError as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 5
    if mutex is None:
        holder = read_lock()
        print("STOP: another Phase B run holds the lock (%s)." % MUTEX_NAME,
              file=sys.stderr)
        if holder:
            print("      pid=%s started=%s cmd=%s"
                  % (holder.get("pid"), holder.get("started"),
                     holder.get("command")), file=sys.stderr)
        return 4

    lock_written = False
    try:
        stale = read_lock()
        if stale is not None:
            print("STOP: stale lock file from pid=%s started=%s. It is not deleted; "
                  "inspect it and remove it deliberately."
                  % (stale.get("pid"), stale.get("started")), file=sys.stderr)
            return 6

        try:
            write_lock({"pid": pid, "started": started,
                        "command": " ".join(sys.argv)})
            lock_written = True
        except OSError as exc:
            print("STOP: could not write lock record: %s" % exc, file=sys.stderr)
            return 5

        if args.probe_seconds:
            print("PROBE: lock held by pid %d for %d s"
                  % (pid, args.probe_seconds))
            time.sleep(args.probe_seconds)
            print("PROBE: released")
            return 0

        if not args.campaign_dir:
            print("STOP: --campaign-dir is required for a run", file=sys.stderr)
            return 5
        campaign_dir = os.path.abspath(args.campaign_dir)
        settings_path = os.path.join(campaign_dir, args.settings)

        try:
            running = campaign3_runs()
            if running:
                print("STOP: another campaign3.py --run is already running: %s"
                      % running, file=sys.stderr)
                return 5
            existing_exe = exe_pids()
            if existing_exe:
                print("STOP: ConvoPeq.exe is already running: %s"
                      % existing_exe, file=sys.stderr)
                return 5
            if not os.path.isfile(settings_path):
                print("STOP: settings not found: %s" % settings_path,
                      file=sys.stderr)
                return 5
        except GuardError as exc:
            print("STOP: preflight could not verify process state: %s"
                  % exc, file=sys.stderr)
            return 5

        try:
            log = open(args.output_log, "w", encoding="utf-8", newline="\n")
        except OSError as exc:
            print("STOP: could not open output log: %s" % exc, file=sys.stderr)
            return 5

        child = None
        state = {"max_exe": 0, "exe_samples": 0, "violations": [],
                 "cmdline_checks": 0, "other_runs": []}
        stop = threading.Event()
        t_pump = None
        t_watch = None
        forced_stop = None
        rc = None
        t0 = time.monotonic()
        try:
            cmd = [sys.executable, "campaign3.py", "--settings", args.settings,
                   "--run"]
            print("guard: pid=%d mutex=%s" % (pid, MUTEX_NAME))
            print("guard: cwd=%s" % campaign_dir)
            print("guard: command=%s" % subprocess.list2cmdline(cmd))
            print("guard: suspended CreateProcessW; Job Object; watchdog 1 s / 3 s")
            try:
                child = _create_child_in_job(cmd, campaign_dir)
            except GuardError as exc:
                print("STOP: %s" % exc, file=sys.stderr)
                if (exc.child_exit_confirmed is False
                        or exc.job_tree_exit_confirmed is False):
                    print(
                        "STOP: child or Job Object tree exit could not be confirmed; "
                        "child_may_have_run=%s child_exit_confirmed=%s "
                        "job_tree_exit_confirmed=%s; no result is usable."
                        % (exc.child_may_have_run, exc.child_exit_confirmed,
                           exc.job_tree_exit_confirmed), file=sys.stderr)
                    return 7
                return 5

            def pump():
                try:
                    for line in child.stdout:
                        log.write(line)
                        log.flush()
                except Exception as exc:
                    state["violations"].append({
                        "at": now(), "kind": "stdout pump error",
                        "error": str(exc)})
                    stop.set()

            def watchdog():
                last_cmd = 0.0
                while not stop.is_set():
                    last_cmd = watchdog_check(
                        state, stop, child.pid, last_cmd)
                    stop.wait(1.0)

            t_pump = threading.Thread(target=pump, daemon=True)
            t_watch = threading.Thread(target=watchdog, daemon=True)
            t_pump.start()
            t_watch.start()

            while True:
                try:
                    rc = child.wait(0.5)
                except GuardError as exc:
                    state["violations"].append({
                        "at": now(), "kind": "child wait error",
                        "error": str(exc)})
                    stop.set()
                    try:
                        forced_stop = _stop_child(child, STOP_GRACE_SECONDS)
                        rc = forced_stop.returncode
                    except GuardError as stop_error:
                        state["violations"].append({
                            "at": now(), "kind": "child stop error",
                            "error": str(stop_error)})
                    break

                if rc is not None:
                    try:
                        leftovers = _ensure_job_empty(child)
                        if leftovers:
                            state["violations"].append({
                                "at": now(),
                                "kind": "child exited with active job members",
                                "terminated_members": leftovers})
                    except GuardError as exc:
                        state["violations"].append({
                            "at": now(), "kind": "job cleanup error",
                            "error": str(exc)})
                    break

                if stop.is_set():
                    try:
                        forced_stop = _stop_child(child, STOP_GRACE_SECONDS)
                        rc = forced_stop.returncode
                        if not forced_stop.job_tree_exit_confirmed:
                            state["violations"].append({
                                "at": now(), "kind": "job tree exit unconfirmed",
                                "detail": forced_stop.detail})
                    except GuardError as exc:
                        state["violations"].append({
                            "at": now(), "kind": "child stop error",
                            "error": str(exc)})
                    break

            stop.set()
            if t_watch is not None:
                t_watch.join(timeout=7)
                if t_watch.is_alive():
                    state["violations"].append({
                        "at": now(), "kind": "watchdog thread did not stop"})
            if t_pump is not None:
                t_pump.join(timeout=5)
                if t_pump.is_alive():
                    state["violations"].append({
                        "at": now(), "kind": "stdout pump did not finish"})

            elapsed = time.monotonic() - t0
            summary = {
                "started": started, "finished": now(), "pid": pid,
                "mutex": MUTEX_NAME, "campaign_dir": campaign_dir,
                "command": subprocess.list2cmdline(cmd),
                "child_pid": child.pid, "child_rc": rc,
                "elapsed_seconds": round(elapsed, 1),
                "exe_samples": state["exe_samples"],
                "max_exe_count": state["max_exe"],
                "cmdline_checks": state["cmdline_checks"],
                "violations": state["violations"],
                "other_runs": state["other_runs"],
                "stop": (None if forced_stop is None else {
                    "ctrl_break_sent": forced_stop.ctrl_break_sent,
                    "forced": forced_stop.forced,
                    "exit_confirmed": forced_stop.exit_confirmed,
                    "job_tree_exit_confirmed":
                        forced_stop.job_tree_exit_confirmed,
                    "detail": forced_stop.detail}),
                "partial_output_policy": (
                    "guard does not create .incomplete; default CTRL_BREAK or "
                    "forced Job Object termination can leave campaign3.csv.tmp. "
                    "A subsequent campaign3.py run that passes its preflight "
                    "moves it to .tmp.previous before opening a new .tmp; if "
                    "preflight fails earlier, the stale .tmp remains"),
                "output_log": args.output_log,
            }
            try:
                with open(args.summary, "w", encoding="utf-8", newline="\n") as fh:
                    json.dump(summary, fh, ensure_ascii=False, indent=1)
            except OSError as exc:
                state["violations"].append({
                    "at": now(), "kind": "summary write error", "error": str(exc)})
                print("STOP: could not write guard summary: %s" % exc,
                      file=sys.stderr)

            print("guard: child rc=%s elapsed=%.1f s max_exe=%d violations=%d"
                  % (rc, elapsed, state["max_exe"], len(state["violations"])))
            if state["violations"]:
                print("STOP: exclusion or monitoring contract violated; "
                      "the measurement is not usable.", file=sys.stderr)
                return 7
            return rc if isinstance(rc, int) else 1
        finally:
            cleanup_error = None
            if child is not None:
                try:
                    child.close()
                except GuardError as exc:
                    cleanup_error = exc
            try:
                log.flush()
                log.close()
            except OSError as exc:
                if cleanup_error is None:
                    cleanup_error = GuardError("output log close failed: %s" % exc,
                                               exit_code=7)
            if cleanup_error is not None:
                raise GuardError("cleanup failed: %s" % cleanup_error,
                                 exit_code=7)
    except GuardError as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return exc.exit_code
    finally:
        if lock_written:
            try:
                os.remove(LOCK_PATH)
            except OSError:
                pass
        kernel32.CloseHandle(mutex)

if __name__ == "__main__":
    sys.exit(main())
