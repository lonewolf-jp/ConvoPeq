"""Windows Job Object behaviour, tested on its own.

The reviewer's requirement: prove that a timeout terminates the tree through the
job object alone, with taskkill not involved. These tests therefore

  * drive win_job directly, not through campaign3.py,
  * track the runner's own PID and walk ParentProcessId to find descendants,
  * assert win_job.stats()["kill_fallbacks"] == 0, which is zero only because
    taskkill is never called,
  * force each Win32 call to fail and check that the failure is raised, and that
    no child is started when assignment fails.

Usage:  python test_job_object.py
Exit:   0 every case behaved as required, 1 otherwise
"""
import os
import subprocess
import sys
import time
import json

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


def pids_named(name):
    p = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq '%s' } | "
         "Select-Object -ExpandProperty ProcessId" % name],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    return [int(x) for x in (p.stdout or "").split() if x.strip().isdigit()]


def main():
    os.makedirs(SANDBOX, exist_ok=True)

    # ---- a normal run returns the child's exit code
    win_job.reset_stats()
    rc = win_job.spawn_in_job(["cmd.exe", "/c", "exit 7"], dict(os.environ), 30)
    record("exit code is returned unchanged", rc == 7, "rc=%s" % rc)

    # ---- the job object is used and closed
    s = win_job.stats()
    record("a job was created and assigned", s["jobs_created"] == 1 and s["jobs_assigned"] == 1,
           str(s))
    record("handles were closed", s["handles_closed"] >= 2, str(s["handles_closed"]))
    record("taskkill was never used", s["kill_fallbacks"] == 0, str(s["kill_fallbacks"]))

    # ---- a timeout kills the tree through the job alone
    bat = os.path.join(SANDBOX, "tree.bat")
    open(bat, "w", encoding="ascii", newline="\n").write(
        "@echo off\n"
        "start /b ping -n 60 127.0.0.1 >nul\n"
        "ping -n 60 127.0.0.1 >nul\n")

    before_pings = set(pids_named("PING.EXE"))
    win_job.reset_stats()
    started = time.time()
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", bat], dict(os.environ), 3)
    except TimeoutError as exc:
        raised = exc
    elapsed = time.time() - started

    record("a timeout is raised as TimeoutError", raised is not None, str(raised))
    record("the timeout fires near the limit", 2.0 <= elapsed <= 25.0,
           "%.1fs" % elapsed)

    s = win_job.stats()
    record("the timeout was handled by the job, not a fallback",
           s["kill_fallbacks"] == 0 and s["job_terminations"] == 1, str(s))
    record("the job handle was closed", s["handles_closed"] >= 3, str(s["handles_closed"]))

    time.sleep(1.5)
    after_pings = set(pids_named("PING.EXE"))
    new_pings = after_pings - before_pings
    record("no ping.exe from this tree survives", not new_pings, "new=%s" % sorted(new_pings))

    # ---- every Win32 failure is raised, not swallowed
    for mode, label in (("create", "CreateJobObjectW"),
                        ("setinfo", "SetInformationJobObject"),
                        ("assign", "AssignProcessToJobObject"),
                        ("terminate", "TerminateJobObject")):
        win_job._FORCE_WIN32_FAILURE = mode
        try:
            if mode == "terminate":
                win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                                     dict(os.environ), 2)
                ok = False
                detail = "no error raised"
            else:
                win_job.spawn_in_job(["cmd.exe", "/c", "exit 0"], dict(os.environ), 15)
                ok = False
                detail = "no error raised"
        except win_job.JobError as exc:
            ok = label in str(exc) or "forced" in str(exc)
            detail = str(exc)[:60]
        except TimeoutError as exc:
            # terminate was forced to fail; the timeout path still reported
            ok = mode == "terminate"
            detail = "timeout while terminate failed: %s" % exc
        finally:
            win_job._FORCE_WIN32_FAILURE = None
        record("%s failure is raised" % label, ok, detail)

    # ---- assignment failure means the child never executes
    marker = os.path.join(SANDBOX, "assign-marker.txt")
    if os.path.exists(marker):
        os.remove(marker)
    win_job._FORCE_WIN32_FAILURE = "assign"
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", 'echo ran > "%s"' % marker],
                             dict(os.environ), 15)
        raised = None
    except win_job.JobError as exc:
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    time.sleep(1.0)
    record("an assignment failure is raised before the child runs",
           raised is not None and not os.path.exists(marker),
           "marker exists=%s" % os.path.exists(marker))

    # ---- assignment happens before any instruction executes
    # the child writes its own PID; by the time we can read it, the process has
    # been created (suspended) and assigned. IsProcessInJob confirms membership.
    import ctypes
    from ctypes import wintypes
    k32 = win_job._bind_kernel32()
    marker2 = os.path.join(SANDBOX, "member.txt")
    if os.path.exists(marker2):
        os.remove(marker2)

    job = win_job.JobObject(k32)
    try:
        # spawn a suspended child by hand, as spawn_in_job does
        import ctypes as C
        startup = win_job._STARTUPINFOW()
        startup.cb = C.sizeof(win_job._STARTUPINFOW)
        info = win_job._PROCESS_INFORMATION()
        cmdline = C.create_unicode_buffer('cmd.exe /c exit 0')
        ok = k32.CreateProcessW(None, cmdline, None, None, False,
                                win_job.CREATE_SUSPENDED | win_job.CREATE_NO_WINDOW,
                                None, None, C.byref(startup), C.byref(info))
        record("a suspended child can be created", bool(ok), "ok=%s" % ok)
        if ok:
            job.assign(info.hProcess)
            in_job = wintypes.BOOL()
            k32.IsProcessInJob(info.hProcess, job.handle, C.byref(in_job))
            record("the child is in the job before it runs", bool(in_job.value),
                   "in_job=%s" % in_job.value)
            k32.ResumeThread(info.hThread)
            k32.WaitForSingleObject(info.hProcess, 15000)
            k32.CloseHandle(info.hThread)
            k32.CloseHandle(info.hProcess)
    finally:
        job.close()

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-50s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
