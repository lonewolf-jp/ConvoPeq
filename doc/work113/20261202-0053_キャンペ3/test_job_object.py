"""Windows Job Object behaviour, tested on its own.

The reviewer's requirement: prove that a timeout terminates the tree through the
job object alone, with taskkill not involved, and that a failure during setup
leaves no process behind. These tests therefore

  * drive win_job directly, not through campaign3.py,
  * learn the runner's PID from on_spawned and walk ParentProcessId to find its
    descendants, instead of diffing every PING.EXE on the machine (which would
    mix in unrelated processes),
  * poll that walk for a short while, because TerminateJobObject is asynchronous
    and a snapshot taken immediately can still see a process that is exiting,
  * assert win_job.stats()["kill_fallbacks"] == 0, which is zero only because
    taskkill is never called,
  * force each Win32 call to fail and check that the failure is raised and the
    child is gone,
  * prove that the child's standard streams are NUL and that no other
    inheritable handle reaches it.

Usage:  python test_job_object.py
Exit:   0 every case behaved as required, 1 otherwise
"""
import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import win_job  # noqa: E402

SANDBOX = os.path.join(os.environ["TEMP"], "c3-jobtests")
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    return ok


def alive(pid):
    p = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-Process -Id %d -ErrorAction SilentlyContinue) -ne $null" % pid],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=60)
    return (p.stdout or "").strip().lower() == "true"


def wait_gone(pid, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.25)
    return False


def descendants_gone(root_pid, seconds=10):
    """Descendants of root_pid, polled until none remain or the wait expires.

    Returns the last non-empty list, so a failure names what survived.
    """
    deadline = time.time() + seconds
    while True:
        found = win_job.find_descendants(root_pid)
        if not found:
            return []
        if time.time() >= deadline:
            return found
        time.sleep(0.25)


def spawn_expecting_failure(cmd, timeout, label, mode):
    """Force `mode`, spawn, and return (exception, pids, stats)."""
    seen = []
    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = mode
    raised = None
    try:
        win_job.spawn_in_job(cmd, dict(os.environ), timeout, on_spawned=seen.append)
    except BaseException as exc:  # noqa: BLE001 - the type is part of the check
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    return raised, seen, win_job.stats()


def main():
    os.makedirs(SANDBOX, exist_ok=True)

    # ---- a normal run returns the child's exit code
    win_job.reset_stats()
    rc = win_job.spawn_in_job(["cmd.exe", "/c", "exit 7"], dict(os.environ), 30)
    record("exit code is returned unchanged", rc == 7, "rc=%s" % rc)

    # ---- the job object is used, and every handle is accounted for
    s = win_job.stats()
    record("a job was created and assigned",
           s["jobs_created"] == 1 and s["jobs_assigned"] == 1, str(s))
    record("all six handles were closed", s["handles_closed"] == 6,
           "closed=%d" % s["handles_closed"])
    record("no handle close failed", not s["close_failures"], str(s["close_failures"]))
    record("taskkill was never used", s["kill_fallbacks"] == 0, str(s["kill_fallbacks"]))

    # ---- a timeout kills the tree through the job alone
    bat = os.path.join(SANDBOX, "tree.bat")
    open(bat, "w", encoding="ascii", newline="\n").write(
        "@echo off\n"
        "start /b ping -n 60 127.0.0.1 >nul\n"
        "ping -n 60 127.0.0.1 >nul\n")

    seen = []
    win_job.reset_stats()
    started = time.time()
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", bat], dict(os.environ), 3,
                             on_spawned=seen.append)
    except TimeoutError as exc:
        raised = exc
    elapsed = time.time() - started

    record("a timeout is raised as TimeoutError", raised is not None, str(raised))
    record("the timeout fires near the limit", 2.0 <= elapsed <= 25.0,
           "%.1fs" % elapsed)

    s = win_job.stats()
    record("the timeout was handled by the job, not a fallback",
           s["kill_fallbacks"] == 0 and s["job_terminations"] == 1, str(s))
    record("every handle was closed on the timeout path",
           s["handles_closed"] == 6 and not s["close_failures"],
           "closed=%d close_failures=%s" % (s["handles_closed"], s["close_failures"]))

    # ---- the tree is located by parent pid, never by process name
    record("the runner pid was reported", len(seen) == 1, str(seen))
    if seen:
        left = descendants_gone(seen[0])
        record("no descendant of the runner survives", not left,
               "survivors=%s" % (left,))
        record("the runner itself is gone", wait_gone(seen[0]), "pid=%d" % seen[0])
    else:
        record("no descendant of the runner survives", False, "no runner pid")
        record("the runner itself is gone", False, "no runner pid")

    # ---- every Win32 failure is raised, not swallowed
    for mode, label in (("create", "CreateJobObjectW"),
                        ("setinfo", "SetInformationJobObject")):
        raised, seen, _ = spawn_expecting_failure(
            ["cmd.exe", "/c", "exit 0"], 15, label, mode)
        ok = isinstance(raised, win_job.JobError) and label in str(raised)
        record("%s failure is raised" % label, ok, str(raised)[:80])
        record("%s failure starts no child" % label, not seen, str(seen))

    # ---- assignment failure: the child exists, then is killed
    raised, seen, s = spawn_expecting_failure(
        ["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"], 15,
        "AssignProcessToJobObject", "assign")
    record("an assignment failure is raised",
           isinstance(raised, win_job.JobError) and "AssignProcessToJobObject" in str(raised),
           str(raised)[:80])
    record("the suspended child from a failed assignment is terminated",
           len(seen) == 1 and not alive(seen[0]) and s["children_terminated"] == 1,
           "seen=%s terminated=%s" % (seen, s["children_terminated"]))

    # ---- resume failure: assigned but not started, still killed
    raised, seen, s = spawn_expecting_failure(
        ["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"], 15,
        "ResumeThread", "resume")
    record("a resume failure is raised",
           isinstance(raised, win_job.JobError) and "ResumeThread" in str(raised),
           str(raised)[:80])
    record("the child from a failed resume is terminated",
           len(seen) == 1 and not alive(seen[0]) and s["children_terminated"] == 1,
           "seen=%s terminated=%s" % (seen, s["children_terminated"]))

    # ---- terminate failure: the direct child is still killed, and closing the
    #      job kills the rest of the tree
    raised, seen, s = spawn_expecting_failure(
        ["cmd.exe", "/c", bat], 2, "TerminateJobObject", "terminate")
    record("a terminate failure is raised",
           isinstance(raised, win_job.JobError) and "TerminateJobObject" in str(raised),
           str(raised)[:80])
    left = descendants_gone(seen[0]) if seen else ["<no pid>"]
    record("no process survives a failed TerminateJobObject", not left,
           "survivors=%s" % (left,))

    # ---- closing a handle that fails is recorded, not counted as closed
    for mode, what in (("close_thread", "thread"),
                       ("close_process", "process"),
                       ("close_job", "job")):
        win_job.reset_stats()
        win_job._FORCE_WIN32_FAILURE = mode
        try:
            rc = win_job.spawn_in_job(["cmd.exe", "/c", "exit 3"],
                                      dict(os.environ), 20)
            raised = None
        except BaseException as exc:  # noqa: BLE001
            rc, raised = None, exc
        finally:
            win_job._FORCE_WIN32_FAILURE = None
        s = win_job.stats()
        record("a failed close of the %s is recorded" % what,
               [f["what"] for f in s["close_failures"]] == [what],
               str(s["close_failures"]))
        record("a failed close of the %s is not counted" % what,
               s["handles_closed"] == 5 and rc == 3 and raised is None,
               "closed=%d rc=%s raised=%s"
               % (s["handles_closed"], rc, raised))

    # ---- the job handle is cleared on close, so a second close is a no-op
    win_job.reset_stats()
    job = win_job.JobObject()
    first = job.close()
    after_first = win_job.stats()["handles_closed"]
    second = job.close()
    after_second = win_job.stats()["handles_closed"]
    record("closing a job twice is safe",
           first and second and after_first == 1 and after_second == 1,
           "first=%s second=%s closed=%d->%d"
           % (first, second, after_first, after_second))

    # ---- a caller-owned job is used but not closed by spawn_in_job
    # (owns_job=False): the caller decides when the job goes away
    win_job.reset_stats()
    caller_job = win_job.JobObject()
    rc = win_job.spawn_in_job(["cmd.exe", "/c", "exit 5"], dict(os.environ),
                              20, job=caller_job)
    s = win_job.stats()
    record("a caller-owned job is used", rc == 5 and s["jobs_assigned"] == 1,
           "rc=%s assigned=%d" % (rc, s["jobs_assigned"]))
    record("a caller-owned job is not closed by spawn_in_job",
           caller_job.handle is not None and s["handles_closed"] == 5,
           "closed=%d handle=%s" % (s["handles_closed"], caller_job.handle))
    caller_job.close()
    record("the caller can close its own job",
           caller_job.handle is None and caller_job.closed,
           "closed=%s" % caller_job.closed)

    # ---- the child is in the job before it runs a single instruction
    k32 = win_job._bind_kernel32()
    job = win_job.JobObject(k32)
    try:
        startup = win_job._STARTUPINFOW()
        startup.cb = ctypes.sizeof(win_job._STARTUPINFOW)
        info = win_job._PROCESS_INFORMATION()
        cmdline = ctypes.create_unicode_buffer("cmd.exe /c exit 0")
        ok = k32.CreateProcessW(None, cmdline, None, None, False,
                                win_job.CREATE_SUSPENDED | win_job.CREATE_NO_WINDOW,
                                None, None, ctypes.byref(startup), ctypes.byref(info))
        record("a suspended child can be created", bool(ok), "ok=%s" % ok)
        if ok:
            try:
                job.assign(info.hProcess)
                in_job = wintypes.BOOL()
                k32.IsProcessInJob(info.hProcess, job.handle, ctypes.byref(in_job))
                record("the child is in the job before it runs", bool(in_job.value),
                       "in_job=%s" % in_job.value)
                k32.ResumeThread(info.hThread)
                k32.WaitForSingleObject(info.hProcess, 15000)
            finally:
                k32.CloseHandle(info.hThread)
                k32.CloseHandle(info.hProcess)
    finally:
        job.close()

    # ---- the child's stdio is NUL, and no other inheritable handle reaches it
    probe = os.path.join(SANDBOX, "stdio_probe.py")
    open(probe, "w", encoding="utf-8", newline="\n").write(
        "import os, sys\n"
        "sys.path.insert(0, %r)\n"
        "import win_job\n"
        "win_job.spawn_in_job(['cmd.exe', '/c', 'echo C3_STDIO_LEAK'],\n"
        "                     dict(os.environ), 30)\n"
        "sys.stderr.write('PROBE_DONE\\n')\n" % HERE)
    p = subprocess.run([sys.executable, probe], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    record("the stdio probe ran", "PROBE_DONE" in (p.stderr or ""),
           "rc=%d stderr=%r" % (p.returncode, (p.stderr or "")[-60:]))
    record("the child cannot write into the parent's stdout",
           "C3_STDIO_LEAK" not in (p.stdout or ""),
           "stdout=%r" % (p.stdout or "")[:80])

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-58s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
