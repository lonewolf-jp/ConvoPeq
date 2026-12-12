"""Windows Job Object behaviour, tested on its own.

The reviewer's requirements:

  * a timeout terminates the tree through the job object alone (no taskkill),
  * a failure after CreateProcessW succeeds leaves no child behind, including
    on_spawned raising and Resume failing,
  * the tree is found from the runner's own PID, not by scanning a process name,
  * a failed CloseHandle is reported and is not turned into success by a later
    close,
  * WAIT_FAILED is not WAIT_TIMEOUT,
  * an externally owned job is never terminated,
  * only the handles on PROC_THREAD_ATTRIBUTE_HANDLE_LIST reach the child, and
    stdin/stdout/stderr each behave as NUL.

Usage:  python test_job_object.py
Exit:   0 every case behaved as required, 1 otherwise
"""
import ctypes
import io
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import win_job  # noqa: E402
import campaign3  # noqa: E402

SANDBOX = os.path.join(os.environ["TEMP"], "c3-jobtests")
results = []

# ResumeThread returns (DWORD)-1 when it fails.
RESUME_THREAD_FAILED = 0xFFFFFFFF


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    return ok


STILL_ACTIVE = 259  # GetExitCodeProcess: the process has not exited


def alive(pid, created=None):
    """True only when pid still names the same process and it is running.

    A bare PID can be reused by an unrelated process once the child exits, so
    callers pass the creation time captured at spawn. With a creation time the
    check is exact: a different (or unreadable) creation time means the child
    is gone. A terminated process can still be opened while a handle keeps its
    object alive, so the exit code is checked as well. Without a creation time,
    fall back to a plain existence check.
    """
    if created is not None:
        k = win_job._bind_kernel32()
        handle = k.OpenProcess(win_job.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False  # cannot open: the process object is gone
        try:
            created_ft = wintypes.FILETIME()
            exit_ft = wintypes.FILETIME()
            kernel_ft = wintypes.FILETIME()
            user_ft = wintypes.FILETIME()
            if not k.GetProcessTimes(handle, ctypes.byref(created_ft),
                                     ctypes.byref(exit_ft),
                                     ctypes.byref(kernel_ft),
                                     ctypes.byref(user_ft)):
                return False
            ticks = (created_ft.dwHighDateTime << 32) | created_ft.dwLowDateTime
            created_ms = (ticks - 116444736000000000) // 10000
            if created_ms != created:
                return False  # the pid now belongs to another process
            code = wintypes.DWORD()
            if not k.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k.CloseHandle(handle)
    p = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-Process -Id %d -ErrorAction SilentlyContinue) -ne $null" % pid],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=60)
    if p.returncode != 0:
        # A failed query is not "the process is gone"; never turn it into False.
        raise RuntimeError("Get-Process for pid %d failed (rc=%d): %s"
                           % (pid, p.returncode, (p.stderr or "").strip()[:200]))
    value = (p.stdout or "").strip().lower()
    if value not in ("true", "false"):
        raise RuntimeError("Get-Process for pid %d returned %r" % (pid, value))
    return value == "true"


def wait_gone(pid, created=None, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if not alive(pid, created):
            return True
        time.sleep(0.25)
    return False


def child_gone(seen, created):
    """True when the one spawned pid no longer names that same process.

    Requires the creation time captured at spawn so a reused PID cannot be
    mistaken for the child.
    """
    return (len(seen) == 1 and len(created) == 1 and created[0] is not None
            and not alive(seen[0], created[0]))


def descendants_gone(root_pid, root_created=None, seconds=10):
    """Descendants of root_pid, polled until none remain or the wait expires.

    `known` accumulates membership across polls, so a grandchild whose parent
    exited between two snapshots is still attributed.
    """
    known = {root_pid: root_created} if root_created is not None else {}
    deadline = time.time() + seconds
    while True:
        found = win_job.find_descendants(root_pid, root_created, known)
        if not found:
            return []
        if time.time() >= deadline:
            return found
        time.sleep(0.25)


def record_pid(seen, created):
    def track(pid):
        seen.append(pid)
        try:
            created.append(win_job.process_creation_time(pid))
        except Exception as exc:  # noqa: BLE001 - reported as a failure below
            created.append(None)
            print("WARNING: creation time for %d unavailable: %s" % (pid, exc))
    return track


def spawn_expecting_failure(cmd, timeout, mode):
    seen, created = [], []
    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = mode
    raised = None
    try:
        win_job.spawn_in_job(cmd, dict(os.environ), timeout,
                             on_spawned=record_pid(seen, created))
    except BaseException as exc:  # noqa: BLE001 - the type is part of the check
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    return raised, seen, created, win_job.stats()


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

    seen, created = [], []
    win_job.reset_stats()
    started = time.time()
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", bat], dict(os.environ), 3,
                             on_spawned=record_pid(seen, created))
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
    record("the runner pid and creation time were reported",
           len(seen) == 1 and created[0] is not None, str(created))
    if seen:
        left = descendants_gone(seen[0], created[0])
        record("no descendant of the runner survives", not left,
               "survivors=%s" % (left,))
        record("the runner itself is gone", wait_gone(seen[0], created[0]),
               "pid=%d" % seen[0])
    else:
        record("no descendant of the runner survives", False, "no runner pid")
        record("the runner itself is gone", False, "no runner pid")

    # ---- find_descendants refuses to turn a broken listing into "no children"
    class Reply:
        def __init__(self, stdout="", returncode=0, stderr=""):
            self.stdout = stdout
            self.returncode = returncode
            self.stderr = stderr

    def listing_error(payload, needle):
        try:
            win_job.find_descendants(1, runner=lambda: payload)
        except win_job.JobError as exc:
            return needle in str(exc)
        return False

    record("a null process listing is an error",
           listing_error(Reply("null"), "JSON null"))
    record("an empty process listing is an error",
           listing_error(Reply("[]"), "empty"))
    record("a non-JSON process listing is an error",
           listing_error(Reply("{oops"), "not JSON"))
    record("a failed process listing is an error",
           listing_error(Reply("", returncode=1, stderr="boom"), "failed"))

    root_only = Reply('[{"ProcessId":1,"ParentProcessId":1,"Name":"self",'
                      '"CreationDate":"/Date(100)/"}]')
    record("the root is never its own descendant",
           win_job.find_descendants(1, 100, runner=lambda: root_only) == [])

    # M-3: a real cycle through the root. Edges are 1 -> 4, 4 -> 2, 2 -> 3,
    # 3 -> 1. Creation times rise along the walk (100, 110, 120, 130), so the
    # creation-order rule cannot be what stops it; only the root rule does.
    cycle = Reply('[{"ProcessId":4,"ParentProcessId":1,"Name":"a","CreationDate":"/Date(110)/"},'
                  '{"ProcessId":2,"ParentProcessId":4,"Name":"b","CreationDate":"/Date(120)/"},'
                  '{"ProcessId":3,"ParentProcessId":2,"Name":"c","CreationDate":"/Date(130)/"},'
                  '{"ProcessId":1,"ParentProcessId":3,"Name":"root","CreationDate":"/Date(100)/"}]')
    found = win_job.find_descendants(1, 100, runner=lambda: cycle)
    record("M-3 a cycle back to the root terminates and is walked once",
           sorted(item["pid"] for item in found) == [2, 3, 4], str(found))
    record("M-3 the root is not reported inside its own cycle",
           1 not in [item["pid"] for item in found], str([i["pid"] for i in found]))
    record("M-3 the cycle edges are closed",
           all(any(r["ProcessId"] == p and r["ParentProcessId"] == q
                   for r in json.loads(cycle.stdout))
               for p, q in ((4, 1), (2, 4), (3, 2), (1, 3))), "")

    # M-3: a cycle that does not contain the root: 5 -> 6 -> 7 -> 5, entered
    # from the root's child 5. All creation times are taken from one snapshot,
    # so every edge has parent_created < child_created and ordering cannot stop
    # the walk. Only `visited` can.
    seed_cycle = Reply('[{"ProcessId":1,"ParentProcessId":0,"Name":"root","CreationDate":"/Date(100)/"},'
                       '{"ProcessId":5,"ParentProcessId":7,"Name":"z","CreationDate":"/Date(110)/"},'
                       '{"ProcessId":6,"ParentProcessId":5,"Name":"x","CreationDate":"/Date(120)/"},'
                       '{"ProcessId":7,"ParentProcessId":6,"Name":"y","CreationDate":"/Date(130)/"}]')
    seed_known = {1: 100, 5: 110}
    seed_found = sorted(item["pid"] for item in
                        win_job.find_descendants(1, 100, seed_known,
                                                 runner=lambda: seed_cycle))
    record("M-3 a cycle not through the root terminates via visited",
           seed_found == [5, 6, 7], str(seed_found))
    record("M-3 the non-root cycle edges are closed",
           all(any(r["ProcessId"] == p and r["ParentProcessId"] == q
                   for r in json.loads(seed_cycle.stdout))
               for p, q in ((5, 7), (6, 5), (7, 6))), "")

    reuse = Reply('[{"ProcessId":2,"ParentProcessId":1,"Name":"old","CreationDate":"/Date(900)/"},'
                  '{"ProcessId":3,"ParentProcessId":1,"Name":"new","CreationDate":"/Date(1100)/"}]')
    found = win_job.find_descendants(1, 1000, runner=lambda: reuse)
    record("a child created before its claimed parent is not attributed",
           [item["pid"] for item in found] == [3], str(found))

    # ---- M-2: PID handling rejects bool, never expands a seed twice and never
    # overwrites a remembered creation time
    bool_cases = (
        ("root pid", lambda: win_job.find_descendants(True, 100, {},
                                                      runner=lambda: root_only),
         "root pid"),
        ("root creation time", lambda: win_job.find_descendants(1, True, {},
                                                               runner=lambda: root_only),
         "root creation time"),
        ("known pid", lambda: win_job.find_descendants(1, 100, {True: 100},
                                                       runner=lambda: root_only),
         "known entry"),
        ("known creation time", lambda: win_job.find_descendants(1, 100, {2: True},
                                                                 runner=lambda: root_only),
         "known entry"),
    )
    for label, call, needle in bool_cases:
        try:
            call()
            record("M-2 a bool %s is refused" % label, False, "accepted")
        except win_job.JobError as exc:
            record("M-2 a bool %s is refused" % label,
                   needle in str(exc) and "Traceback" not in str(exc),
                   str(exc)[:70])

    bool_listing = Reply('[{"ProcessId":true,"ParentProcessId":1,"Name":"x",'
                         '"CreationDate":"/Date(1)/"}]')
    record("M-2 a bool pid in the listing is refused",
           listing_error(bool_listing, "integer pid/parent"))
    bool_created = Reply('[{"ProcessId":2,"ParentProcessId":1,"Name":"x",'
                         '"CreationDate":true}]')
    record("M-2 a bool creation time in the listing is refused",
           listing_error(bool_created, "invalid creation time"))

    # A remembered PID that is also reachable from the root is one seed, not
    # two: the result has no duplicates and the walk terminates.
    twice = Reply('[{"ProcessId":1,"ParentProcessId":0,"Name":"root","CreationDate":"/Date(100)/"},'
                  '{"ProcessId":2,"ParentProcessId":1,"Name":"a","CreationDate":"/Date(110)/"},'
                  '{"ProcessId":3,"ParentProcessId":2,"Name":"b","CreationDate":"/Date(120)/"}]')
    twice_known = {1: 100, 2: 110}
    twice_found = win_job.find_descendants(1, 100, twice_known,
                                           runner=lambda: twice)
    twice_pids = [item["pid"] for item in twice_found]
    record("M-2 a seed reachable twice is expanded once",
           twice_pids == [2, 3] and len(twice_pids) == len(set(twice_pids)),
           str(twice_pids))

    # A remembered time is never overwritten by a different one.
    keep_known = {1: 100, 3: 120}
    win_job.find_descendants(1, 100, keep_known,
                             runner=lambda: Reply(
                                 '[{"ProcessId":1,"ParentProcessId":0,"Name":"root",'
                                 '"CreationDate":"/Date(100)/"},'
                                 '{"ProcessId":3,"ParentProcessId":9,"Name":"other",'
                                 '"CreationDate":"/Date(900)/"}]'))
    record("M-2 a remembered creation time is not overwritten",
           keep_known.get(3) == 120, str(keep_known))

    # A parent missing from the snapshot is still walked, using its remembered
    # time; its live child is reported.
    orphan_known = {1: 100, 2: 110}
    orphans = win_job.find_descendants(
        1, 100, orphan_known,
        runner=lambda: Reply(
            '[{"ProcessId":1,"ParentProcessId":0,"Name":"root",'
            '"CreationDate":"/Date(100)/"},'
            '{"ProcessId":4,"ParentProcessId":2,"Name":"child of a dead parent",'
            '"CreationDate":"/Date(130)/"}]'))
    record("M-2 a parent missing from the snapshot is still walked",
           [item["pid"] for item in orphans] == [4], str(orphans))

    # The root's creation time may be unknown; the walk still starts from it.
    unknown_root = win_job.find_descendants(
        1, None, {},
        runner=lambda: Reply(
            '[{"ProcessId":1,"ParentProcessId":0,"Name":"root",'
            '"CreationDate":"/Date(100)/"},'
            '{"ProcessId":2,"ParentProcessId":1,"Name":"a",'
            '"CreationDate":"/Date(110)/"}]'))
    record("M-2 an unknown root creation time still walks from the root",
           [item["pid"] for item in unknown_root] == [2], str(unknown_root))

    # ---- R6-01: every poll reports live descendants, not only new ones
    live = Reply('[{"ProcessId":1,"ParentProcessId":0,"Name":"root","CreationDate":"/Date(100)/"},'
                 '{"ProcessId":2,"ParentProcessId":1,"Name":"child","CreationDate":"/Date(110)/"},'
                 '{"ProcessId":3,"ParentProcessId":2,"Name":"grand","CreationDate":"/Date(120)/"}]')

    def pids(items):
        return [item["pid"] for item in items]

    known = {}
    first = pids(win_job.find_descendants(1, 100, known, runner=lambda: live))
    second = pids(win_job.find_descendants(1, 100, known, runner=lambda: live))
    record("the same snapshot twice still misses no live descendant",
           first == [2, 3] and second == [2, 3],
           "first=%s second=%s" % (first, second))
    record("two-hop descendants are found in one poll",
           first == [2, 3], str(first))

    # A grandchild is still seen after its parent exits, because `known`
    # recorded it. The dead parent is not reported.
    reparented = Reply(
        '[{"ProcessId":1,"ParentProcessId":0,"Name":"root","CreationDate":"/Date(100)/"},'
        '{"ProcessId":3,"ParentProcessId":9,"Name":"grand","CreationDate":"/Date(120)/"}]')
    survivors = pids(win_job.find_descendants(1, 100, known,
                                              runner=lambda: reparented))
    record("an observed grandchild survives its parent's exit",
           survivors == [3], str(survivors))

    gone = Reply('[{"ProcessId":1,"ParentProcessId":0,"Name":"root","CreationDate":"/Date(100)/"}]')
    after = pids(win_job.find_descendants(1, 100, known, runner=lambda: gone))
    record("a descendant is dropped only after it exits", after == [], str(after))

    # The remembered PID 3 now belongs to another process (different creation
    # time). It must not be mistaken for the earlier descendant.
    reused_desc = Reply(
        '[{"ProcessId":1,"ParentProcessId":0,"Name":"root","CreationDate":"/Date(100)/"},'
        '{"ProcessId":3,"ParentProcessId":9,"Name":"other","CreationDate":"/Date(900)/"}]')
    reused_known = {1: 100, 3: 120}
    reused_found = pids(win_job.find_descendants(1, 100, reused_known,
                                                 runner=lambda: reused_desc))
    record("a reused descendant PID is not treated as the same process",
           reused_found == [], str(reused_found))

    # A reused root PID must not make another process's children descendants.
    reused_root = Reply(
        '[{"ProcessId":1,"ParentProcessId":0,"Name":"newroot","CreationDate":"/Date(900)/"},'
        '{"ProcessId":5,"ParentProcessId":1,"Name":"stranger","CreationDate":"/Date(910)/"}]')
    root_found = pids(win_job.find_descendants(1, 100, {1: 100},
                                               runner=lambda: reused_root))
    record("a reused root PID is not walked as the root", root_found == [],
           str(root_found))

    # Polling with the same live snapshot must never fall to an empty result.
    poll_known = {}
    polls = [pids(win_job.find_descendants(1, 100, poll_known, runner=lambda: live))
             for _ in range(4)]
    record("polling four times never loses a live descendant",
           polls == [[2, 3]] * 4, str(polls))

    # Malformed entries are refused rather than skipped.
    record("an entry that is not an object is an error",
           listing_error(Reply('[42]'), "not an object"))
    record("an entry without integer pid/parent is an error",
           listing_error(Reply('[{"ProcessId":"2","ParentProcessId":1}]'),
                         "integer pid/parent"))
    record("null fields in an entry are an error",
           listing_error(Reply('[{"ProcessId":null,"ParentProcessId":1}]'),
                         "integer pid/parent"))

    # ---- every Win32 failure before CreateProcess is raised, no child starts
    for mode, label in (("create", "CreateJobObjectW"),
                        ("setinfo", "SetInformationJobObject")):
        raised, seen, _, _ = spawn_expecting_failure(["cmd.exe", "/c", "exit 0"],
                                                     15, mode)
        ok = isinstance(raised, win_job.JobError) and label in str(raised)
        record("%s failure is raised" % label, ok, str(raised)[:80])
        record("%s failure starts no child" % label, not seen, str(seen))

    # ---- assignment failure: the child exists, then is killed
    raised, seen, created, s = spawn_expecting_failure(
        ["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"], 15, "assign")
    record("an assignment failure is raised",
           isinstance(raised, win_job.JobError) and "AssignProcessToJobObject" in str(raised),
           str(raised)[:80])
    record("the suspended child from a failed assignment is terminated",
           child_gone(seen, created) and s["children_terminated"] == 1,
           "seen=%s terminated=%s" % (seen, s["children_terminated"]))

    # ---- resume failure: assigned but not started, still killed
    raised, seen, created, s = spawn_expecting_failure(
        ["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"], 15, "resume")
    record("a resume failure is raised",
           isinstance(raised, win_job.JobError) and "ResumeThread" in str(raised),
           str(raised)[:80])
    record("the child from a failed resume is terminated",
           child_gone(seen, created) and s["children_terminated"] == 1,
           "seen=%s terminated=%s" % (seen, s["children_terminated"]))

    # ---- on_spawned raises: the child must still be terminated
    def boom(pid):
        raise RuntimeError("callback boom")

    seen, created = [], []
    win_job.reset_stats()
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                             dict(os.environ), 15, on_spawned=boom)
    except RuntimeError as exc:
        raised = exc
    record("an on_spawned failure propagates", isinstance(raised, RuntimeError),
           type(raised).__name__)
    # the callback raised before it could record the pid; the process is gone
    # because cleanup ran. Check the job accounting, not a remembered pid.
    record("an on_spawned failure terminates the child",
           win_job.stats()["children_terminated"] == 1,
           str(win_job.stats()["children_terminated"]))

    # ---- KeyboardInterrupt during on_spawned still terminates the child
    def interrupt(pid):
        raise KeyboardInterrupt("injected during spawn")

    win_job.reset_stats()
    interrupted = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                             dict(os.environ), 15, on_spawned=interrupt)
    except KeyboardInterrupt as exc:
        interrupted = exc
    record("KeyboardInterrupt during spawn propagates",
           isinstance(interrupted, KeyboardInterrupt), type(interrupted).__name__)
    record("KeyboardInterrupt during spawn still terminates the child",
           win_job.stats()["children_terminated"] == 1,
           str(win_job.stats()["children_terminated"]))

    # ---- WAIT_FAILED is not a timeout
    raised, seen, created, s = spawn_expecting_failure(
        ["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"], 30, "wait_failed")
    record("WAIT_FAILED is raised, not treated as a timeout",
           isinstance(raised, win_job.JobError)
           and "WaitForSingleObject failed" in str(raised)
           and not isinstance(raised, TimeoutError),
           type(raised).__name__ + ": " + str(raised)[:70])
    record("WAIT_FAILED is recorded separately",
           bool(s["wait_failures"]) and s["wait_failures"][-1].get("forced"),
           str(s["wait_failures"][-1:]))
    record("the child is gone after WAIT_FAILED",
           child_gone(seen, created), str(seen))

    # ---- terminate failure during a timeout: root dies, the tree does not
    raised, seen, created, s = spawn_expecting_failure(
        ["cmd.exe", "/c", bat], 2, "terminate")
    notes = " ".join(getattr(raised, "__notes__", []) or [])
    record("a terminate failure during a timeout is reported",
           isinstance(raised, TimeoutError) and "TerminateJobObject" in notes,
           type(raised).__name__ + ": " + notes[:90])
    left = descendants_gone(seen[0], created[0]) if seen else ["<no pid>"]
    record("no process survives a failed TerminateJobObject", not left,
           "survivors=%s" % (left,))

    # ---- closing a handle that fails is recorded, not counted as closed
    for mode, what in (("close_thread", "thread"),
                       ("close_process", "process"),
                       ("close_job", "job")):
        win_job.reset_stats()
        win_job._FORCE_WIN32_FAILURE = mode
        raised = None
        try:
            rc = win_job.spawn_in_job(["cmd.exe", "/c", "exit 3"],
                                      dict(os.environ), 20)
        except BaseException as exc:  # noqa: BLE001
            rc, raised = None, exc
        finally:
            win_job._FORCE_WIN32_FAILURE = None
        s = win_job.stats()
        record("a failed close of the %s is recorded" % what,
               [f["what"] for f in s["close_failures"]] == [what],
               str(s["close_failures"]))
        record("a failed close of the %s is not hidden" % what,
               s["handles_closed"] == 5 and rc is None
               and isinstance(raised, win_job.JobError)
               and "could not be closed" in str(raised),
               "closed=%d rc=%s raised=%s"
               % (s["handles_closed"], rc, type(raised).__name__))

    # ---- A-03: a NULL hProcess must not reach Wait/Terminate
    class NullHandleKernel:
        """Delegates to the real kernel32, but returns a chosen NULL handle."""

        def __init__(self, real, null_process=False, null_thread=False,
                     open_process_fails=False):
            self._real = real
            self._null_process = null_process
            self._null_thread = null_thread
            self._open_process_fails = open_process_fails
            self.saved = []
            self.created = []
            self.open_process_calls = []

        def __getattr__(self, name):
            return getattr(self._real, name)

        def OpenProcess(self, access, inherit, pid):
            self.open_process_calls.append((access, inherit, pid))
            if self._open_process_fails:
                ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED
                return None
            return self._real.OpenProcess(access, inherit, pid)

        def CreateProcessW(self, *args):
            ok = self._real.CreateProcessW(*args)
            if not ok:
                return ok
            info = ctypes.cast(args[-1], ctypes.POINTER(win_job._PROCESS_INFORMATION))
            pid = int(info.contents.dwProcessId)
            self.saved.append((pid, int(info.contents.hProcess),
                               int(info.contents.hThread)))
            # Capture the identity now: the module closes its own handles before
            # the test can look, and a later PID may be a different process.
            try:
                self.created.append(win_job.process_creation_time(pid))
            except Exception:  # noqa: BLE001 - reported below by the check
                self.created.append(None)
            if self._null_process:
                info.contents.hProcess = None
            if self._null_thread:
                info.contents.hThread = None
            return ok

    recovery_calls = []
    for label, kwargs, expect in (
            ("NULL hProcess", {"null_process": True}, "no process handle"),
            ("NULL hThread", {"null_thread": True}, "no thread handle")):
        real = win_job._bind_kernel32()
        wrapper = NullHandleKernel(real, **kwargs)
        win_job.reset_stats()
        raised = None
        try:
            win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                                 dict(os.environ), 15, kernel32=wrapper)
        except BaseException as exc:  # noqa: BLE001
            raised = exc
        if kwargs.get("null_process"):
            recovery_calls = list(wrapper.open_process_calls)
        # clean up the real handles the wrapper hid from the module
        pid, process_handle, thread_handle = wrapper.saved[0]
        created_pid = wrapper.created[0]
        killed = False
        if "no process handle" in str(raised):
            killed = not alive(pid, created_pid)
            if process_handle:
                real.TerminateProcess(process_handle, 1)
                real.WaitForSingleObject(process_handle, 5000)
        else:
            killed = not alive(pid, created_pid)
        if thread_handle:
            real.CloseHandle(thread_handle)
        if process_handle:
            real.CloseHandle(process_handle)
        record("A-03 %s is reported without a secondary fault" % label,
               isinstance(raised, win_job.JobError) and expect in str(raised)
               and "Traceback" not in str(raised), str(raised)[:70])
        record("A-03 %s leaves no live child and no double close" % label,
               killed and not win_job.stats()["close_failures"],
               "alive=%s close_failures=%s"
               % (not killed, win_job.stats()["close_failures"]))

    # The recovery request must be enough for GetExitCodeProcess as well as
    # TerminateProcess/WaitForSingleObject.
    record("A-03 the recovered handle asks for query and synchronize",
           bool(recovery_calls)
           and all(access & win_job.PROCESS_QUERY_LIMITED_INFORMATION
                   and access & win_job.PROCESS_TERMINATE
                   and access & win_job.SYNCHRONIZE
                   for access, _, _ in recovery_calls),
           str(recovery_calls))

    # NULL hProcess and OpenProcess fails: the exit cannot be confirmed. The
    # module must say so, must not pass NULL to Wait/Terminate, and must not
    # terminate an empty job or claim the child is gone.
    real = win_job._bind_kernel32()
    failing = NullHandleKernel(real, null_process=True, open_process_fails=True)
    win_job.reset_stats()
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                             dict(os.environ), 15, kernel32=failing)
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    s = win_job.stats()
    pid, process_handle, thread_handle = failing.saved[0]
    # Its creation time is the reuse-proof identity; the module closed its handle.
    was_alive = alive(pid, failing.created[0])
    record("A-03 a failed OpenProcess reports an unconfirmed exit",
           isinstance(raised, win_job.JobError)
           and "could not recover one" in str(raised)
           and "unconfirmed" in str(raised)
           and "Traceback" not in str(raised), str(raised)[:110])
    record("A-03 a failed OpenProcess does not terminate an empty job",
           s["job_terminations"] == 0 and s["jobs_assigned"] == 0,
           "terminations=%d assigned=%d"
           % (s["job_terminations"], s["jobs_assigned"]))
    record("A-03 a failed OpenProcess leaves the child to be cleaned outside",
           was_alive, "alive=%s" % was_alive)
    if process_handle:
        real.TerminateProcess(process_handle, 1)
        real.WaitForSingleObject(process_handle, 5000)
    if thread_handle:
        real.CloseHandle(thread_handle)
    if process_handle:
        real.CloseHandle(process_handle)
    record("A-03 a failed OpenProcess leaves no handle-close failure",
           not s["close_failures"], str(s["close_failures"]))

    # TerminateProcess fails and the process does not exit: the failure names
    # both the terminate result and the wait result.
    class TerminateFails:
        def __init__(self):
            self.waits = 0

        def WaitForSingleObject(self, handle, ms):
            self.waits += 1
            return win_job.WAIT_TIMEOUT

        def TerminateProcess(self, handle, code):
            ctypes.set_last_error(5)
            return 0

    win_job.reset_stats()
    raised = None
    try:
        win_job._ensure_exit(TerminateFails(), 4244, 1, "test")
    except win_job.JobError as exc:
        raised = exc
    record("A-03 a failed TerminateProcess is reported, not assumed",
           isinstance(raised, win_job.JobError)
           and "TerminateProcess ok=False" in str(raised)
           and "win32 error 5" in str(raised)
           and win_job.stats()["children_terminated"] == 0,
           str(raised)[:120])

    # ---- A-04: a concurrent writer's failure is not this call's failure
    class ForeignFailureKernel:
        def __init__(self, real):
            self._real = real
            self.injected = False

        def __getattr__(self, name):
            return getattr(self._real, name)

        def CloseHandle(self, handle):
            if not self.injected:
                self.injected = True
                # another caller's failure, landing in the shared list
                win_job._stats["close_failures"].append(
                    {"what": "foreign", "handle": 1, "win32_error": 0})
            return self._real.CloseHandle(handle)

    win_job.reset_stats()
    foreign = ForeignFailureKernel(win_job._bind_kernel32())
    try:
        rc = win_job.spawn_in_job(["cmd.exe", "/c", "exit 4"],
                                  dict(os.environ), 20, kernel32=foreign)
        raised = None
    except BaseException as exc:  # noqa: BLE001
        rc, raised = None, exc
    record("A-04 a foreign close failure does not fail this call",
           rc == 4 and raised is None and foreign.injected,
           "rc=%s raised=%s" % (rc, type(raised).__name__ if raised else None))

    # ---- A-04: a close failure during a timeout is reported, not swallowed
    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "close_process"
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                             dict(os.environ), 2)
        raised = None
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    notes = " ".join(getattr(raised, "__notes__", []) or [])
    text = str(raised) + " " + notes
    record("A-04 a close failure during a timeout reaches the caller",
           isinstance(raised, TimeoutError) and "close" in text.lower(),
           text[:100])

    # ---- R6-04: the caller's own except block does not absorb the failure
    outer = ValueError("outer failure")
    raised = None
    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "close_process"
    try:
        try:
            raise outer
        except ValueError:
            try:
                win_job.spawn_in_job(["cmd.exe", "/c", "exit 0"],
                                     dict(os.environ), 20)
            except BaseException as exc:  # noqa: BLE001
                raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    record("R6-04 a close failure inside a caller's except is still raised",
           isinstance(raised, win_job.JobError)
           and "could not be closed" in str(raised)
           and not getattr(outer, "__notes__", None),
           "%s / outer notes=%s" % (type(raised).__name__,
                                    getattr(outer, "__notes__", None)))

    # ---- R6-04: a JobError keeps its identity and gains the close failure
    class FailNthClose:
        """Delegates to the real kernel32; fails the nth CloseHandle call."""

        def __init__(self, real, nth):
            self._real = real
            self._nth = nth
            self.calls = 0
            self.failed = []

        def __getattr__(self, name):
            return getattr(self._real, name)

        def CloseHandle(self, handle):
            self.calls += 1
            if self.calls == self._nth:
                self.failed.append(int(handle))
                ctypes.set_last_error(6)
                return 0
            return self._real.CloseHandle(handle)

    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "resume"
    partial = FailNthClose(win_job._bind_kernel32(), 4)
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "exit 0"], dict(os.environ),
                             20, kernel32=partial)
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    notes = " ".join(getattr(raised, "__notes__", []) or [])
    record("R6-04 a JobError keeps the original failure and the close failure",
           isinstance(raised, win_job.JobError)
           and "ResumeThread failed" in str(raised)
           and "could not be closed" in notes
           and "thread" in notes,
           "%s | notes=%s" % (str(raised)[:60], notes[:90]))
    record("R6-04 only the handle that failed is named",
           len(partial.failed) == 1 and partial.calls == 6,
           "calls=%d failed=%s" % (partial.calls, partial.failed))

    # ---- M-5: a close failure after a completed run is a warning, not a
    # failed measurement, and it is reported once
    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "close_process"
    raised = None
    rc = None
    buf_out, buf_err = io.StringIO(), io.StringIO()
    real_stdout, real_stderr = sys.stdout, sys.stderr
    try:
        sys.stdout, sys.stderr = buf_out, buf_err
        rc = campaign3.run_measured(["cmd.exe", "/c", "exit 0"],
                                    dict(os.environ), 20, "E0", 0, 0)
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    finally:
        sys.stdout, sys.stderr = real_stdout, real_stderr
        win_job._FORCE_WIN32_FAILURE = None
    err = buf_err.getvalue()
    record("M-5 a completed run with a close failure still returns its code",
           raised is None and rc == 0, "rc=%s raised=%s"
           % (rc, type(raised).__name__ if raised else None))
    record("M-5 the close failure is reported once, as a warning",
           err.count("could not be closed") == 1
           and "WARNING" in err and "rc=0" in err, err.strip()[:110])
    record("M-5 the global statistics still record the close failure",
           [f["what"] for f in win_job.stats()["close_failures"]] == ["process"], "")

    # ---- M-5: run_measured keeps the cause of a failed measurement
    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "resume"
    raised = None
    try:
        campaign3.run_measured(["cmd.exe", "/c", "exit 0"], dict(os.environ),
                               20, "E0", 0, 0)
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    record("M-5 a failed measurement keeps the original JobError as its cause",
           isinstance(raised, campaign3.MeasurementError)
           and isinstance(raised.__cause__, win_job.JobError)
           and "ResumeThread" in str(raised),
           "%s <- %s" % (type(raised).__name__,
                         type(getattr(raised, "__cause__", None)).__name__))

    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "close_process"
    raised = None
    try:
        campaign3.run_measured(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                               dict(os.environ), 2, "E0", 0, 0)
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    text = str(raised) + " " + " ".join(getattr(raised, "__notes__", []) or [])
    record("R6-07 a timeout keeps the cleanup failure in its message",
           isinstance(raised, campaign3.MeasurementError)
           and isinstance(raised.__cause__, TimeoutError)
           and "close" in text.lower(),
           "%s | %s" % (type(getattr(raised, "__cause__", None)).__name__,
                        text[:100]))

    # ---- M-5 / L-2: a close failure during JobObject construction reaches the
    # caller's sink instead of only the global statistics
    class CloseFailsOnce:
        def __init__(self, real, nth):
            self._real = real
            self._nth = nth
            self.calls = 0

        def __getattr__(self, name):
            return getattr(self._real, name)

        def CloseHandle(self, handle):
            self.calls += 1
            if self.calls == self._nth:
                ctypes.set_last_error(6)
                return 0
            return self._real.CloseHandle(handle)

    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "setinfo"
    sink = []
    kernel = CloseFailsOnce(win_job._bind_kernel32(), 1)
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "exit 0"], dict(os.environ),
                             20, kernel32=kernel, close_sink=sink)
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    record("L-2 a close failure during job construction reaches the sink",
           isinstance(raised, win_job.JobError)
           and "SetInformationJobObject" in str(raised)
           and [f["what"] for f in sink] == ["job"]
           and "could not be closed" in " ".join(getattr(raised, "__notes__", []) or []),
           "%s | sink=%s" % (str(raised)[:50],
                             [f["what"] for f in sink]))

    # ---- a failed close leaves an explicit state; a second close is not success
    class FakeKernel:
        def __init__(self):
            self.calls = 0

        def CloseHandle(self, handle):
            self.calls += 1
            ctypes.set_last_error(6)
            return 0

    fake = FakeKernel()
    job = win_job.JobObject.__new__(win_job.JobObject)
    job._kernel32 = fake
    job.handle = 1234
    job.close_state = "open"
    job.closed = False
    job.close_error = None
    first = job.close()
    second = job.close()
    record("a failed close is not retried on the same handle",
           first is False and second is False and fake.calls == 1
           and job.close_state == "failed" and job.handle == 1234,
           "first=%s second=%s calls=%d state=%s"
           % (first, second, fake.calls, job.close_state))

    # ---- the job handle is cleared on a successful close
    win_job.reset_stats()
    job = win_job.JobObject()
    first = job.close()
    after_first = win_job.stats()["handles_closed"]
    second = job.close()
    after_second = win_job.stats()["handles_closed"]
    record("closing a job twice after success is safe",
           first and second and after_first == 1 and after_second == 1,
           "first=%s second=%s closed=%d->%d"
           % (first, second, after_first, after_second))

    # ---- GetExitCodeProcess failure is not a successful termination
    class ExitCodeFails:
        def __init__(self):
            self.waits = 0

        def WaitForSingleObject(self, handle, ms):
            self.waits += 1
            return win_job.WAIT_TIMEOUT if self.waits == 1 else win_job.WAIT_OBJECT_0

        def TerminateProcess(self, handle, code):
            return 1

        def GetExitCodeProcess(self, handle, out):
            ctypes.set_last_error(5)
            return 0

    win_job.reset_stats()
    fake = ExitCodeFails()
    raised = None
    try:
        win_job._ensure_exit(fake, 4242, 1, "test")
    except win_job.JobError as exc:
        raised = exc
    record("a failed exit-code read is not counted as terminated",
           isinstance(raised, win_job.JobError)
           and "GetExitCodeProcess failed" in str(raised)
           and win_job.stats()["children_terminated"] == 0,
           str(raised)[:80])

    # ---- WAIT_FAILED during cleanup is an error, not "gone"
    class WaitFails:
        def WaitForSingleObject(self, handle, ms):
            ctypes.set_last_error(6)
            return win_job.WAIT_FAILED

    win_job.reset_stats()
    raised = None
    try:
        win_job._ensure_exit(WaitFails(), 4243, 1, "test")
    except win_job.JobError as exc:
        raised = exc
    record("WAIT_FAILED during cleanup is an error",
           isinstance(raised, win_job.JobError)
           and "WaitForSingleObject failed" in str(raised)
           and win_job.stats()["children_terminated"] == 0,
           str(raised)[:80])

    # ---- a caller-owned job is used but not closed or terminated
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

    # ---- an external job is never terminated on a failure
    caller_job = win_job.JobObject()
    seen, created = [], []
    win_job.reset_stats()
    win_job._FORCE_WIN32_FAILURE = "assign"
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                             dict(os.environ), 15, job=caller_job,
                             on_spawned=record_pid(seen, created))
    except win_job.JobError as exc:
        raised = exc
    finally:
        win_job._FORCE_WIN32_FAILURE = None
    notes = " ".join(getattr(raised, "__notes__", []) or [])
    record("an external job is not terminated",
           isinstance(raised, win_job.JobError)
           and "AssignProcessToJobObject" in str(raised)
           and "external job" not in notes
           and win_job.stats()["external_job_untouched"] == 0,
           "%s | notes=%s" % (str(raised)[:60], notes[:80]))
    record("an unassigned child does not claim descendants remain",
           raised is not None and "descendants" not in (str(raised) + notes),
           (str(raised) + " " + notes)[:100])
    record("the root is still killed under an external job",
           child_gone(seen, created), str(seen))
    record("the external job is left open", caller_job.handle is not None, "")
    caller_job.close()

    # An assigned external job must say descendants may remain, without
    # terminating the caller's job.
    caller_job = win_job.JobObject()
    seen, created = [], []
    win_job.reset_stats()
    raised = None
    try:
        win_job.spawn_in_job(["cmd.exe", "/c", "ping -n 60 127.0.0.1 >nul"],
                             dict(os.environ), 2, job=caller_job,
                             on_spawned=record_pid(seen, created))
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    notes = " ".join(getattr(raised, "__notes__", []) or [])
    record("an assigned external job is not terminated on timeout",
           isinstance(raised, TimeoutError)
           and "external job" in notes
           and win_job.stats()["external_job_untouched"] == 1
           and caller_job.handle is not None,
           "%s | notes=%s" % (type(raised).__name__, notes[:90]))
    record("the root of an assigned external job is still killed",
           child_gone(seen, created), str(seen))
    caller_job.close()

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
                queried = k32.IsProcessInJob(info.hProcess, job.handle,
                                             ctypes.byref(in_job))
                record("the child is in the job before it runs",
                       bool(queried) and bool(in_job.value),
                       "queried=%s in_job=%s err=%s"
                       % (queried, in_job.value, ctypes.get_last_error()))

                resumed = k32.ResumeThread(info.hThread)
                if resumed == RESUME_THREAD_FAILED:
                    # Waiting on a thread that never ran would burn the whole
                    # timeout and hide the failure; report it, stop the child,
                    # and still reach the CloseHandle calls below.
                    record("the suspended child resumes", False,
                           "ResumeThread failed (win32 error %d)"
                           % ctypes.get_last_error())
                    k32.TerminateProcess(info.hProcess, 1)
                    record("a child that failed to resume is terminated",
                           k32.WaitForSingleObject(info.hProcess, 5000)
                           == win_job.WAIT_OBJECT_0, "cleanup wait")
                else:
                    record("the suspended child resumes", True,
                           "previous suspend count=%d" % resumed)
                    waited = k32.WaitForSingleObject(info.hProcess, 15000)
                    if waited == win_job.WAIT_OBJECT_0:
                        exit_code = wintypes.DWORD()
                        got_code = k32.GetExitCodeProcess(
                            info.hProcess, ctypes.byref(exit_code))
                        record("the child ran to completion with exit 0",
                               bool(got_code) and exit_code.value == 0,
                               "GetExitCodeProcess=%s exit=%s"
                               % (got_code, exit_code.value))
                    elif waited == win_job.WAIT_TIMEOUT:
                        record("the child ran to completion with exit 0", False,
                               "WAIT_TIMEOUT after 15000 ms")
                        k32.TerminateProcess(info.hProcess, 1)
                        k32.WaitForSingleObject(info.hProcess, 5000)
                    elif waited == win_job.WAIT_FAILED:
                        record("the child ran to completion with exit 0", False,
                               "WAIT_FAILED (win32 error %d)"
                               % ctypes.get_last_error())
                        k32.TerminateProcess(info.hProcess, 1)
                        k32.WaitForSingleObject(info.hProcess, 5000)
                    else:
                        record("the child ran to completion with exit 0", False,
                               "unexpected wait result=%s" % waited)
                        k32.TerminateProcess(info.hProcess, 1)
                        k32.WaitForSingleObject(info.hProcess, 5000)
            finally:
                k32.CloseHandle(info.hThread)
                k32.CloseHandle(info.hProcess)
    finally:
        job.close()

    # ---- stdio: NUL for all three, and no unrelated inheritable handle
    child = os.path.join(SANDBOX, "stdio_child.py")
    open(child, "w", encoding="utf-8", newline="\n").write(
        "import ctypes, os, sys\n"
        "from ctypes import wintypes\n"
        "mode = sys.argv[1]\n"
        "if mode == 'stdin':\n"
        "    data = sys.stdin.buffer.read()\n"
        "    open(sys.argv[2], 'w', encoding='utf-8').write(repr(data))\n"
        "elif mode == 'fd':\n"
        "    handle = int(sys.argv[2]); out = sys.argv[3]\n"
        "    k = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "    k.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_char_p,\n"
        "        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]\n"
        "    k.WriteFile.restype = wintypes.BOOL\n"
        "    n = wintypes.DWORD(); data = b'C3_FD_LEAK\\n'\n"
        "    ok = k.WriteFile(handle, data, len(data), ctypes.byref(n), None)\n"
        "    open(out, 'w', encoding='utf-8').write(\n"
        "        'OK' if ok else 'FAILED:%d' % ctypes.get_last_error())\n")

    helper = os.path.join(SANDBOX, "stdio_probe.py")
    open(helper, "w", encoding="utf-8", newline="\n").write(
        "import ctypes, msvcrt, os, subprocess, sys\n"
        "from ctypes import wintypes\n"
        "sys.path.insert(0, __HERE__)\n"
        "import win_job\n"
        "child = os.environ['C3_CHILD']\n"
        "env = dict(os.environ)\n"
        "k = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "k.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD,\n"
        "                                  wintypes.DWORD]\n"
        "k.SetHandleInformation.restype = wintypes.BOOL\n"
        "def make_inheritable(handle):\n"
        "    if not k.SetHandleInformation(handle, 1, 1):\n"
        "        raise OSError(ctypes.get_last_error(), 'SetHandleInformation')\n"
        "# stdin: the child must see EOF, not this process's pipe\n"
        "win_job.spawn_in_job([sys.executable, child, 'stdin',\n"
        "                     os.environ['C3_STDIN_RESULT']], env, 30)\n"
        "# fd control: without a handle list the inheritable handle IS inherited\n"
        "fh = open(os.environ['C3_FD_LEAK_CTRL'], 'wb')\n"
        "handle = msvcrt.get_osfhandle(fh.fileno())\n"
        "make_inheritable(handle)\n"
        "subprocess.run([sys.executable, child, 'fd', str(handle),\n"
        "                os.environ['C3_FD_CONTROL']], close_fds=False)\n"
        "fh.close()\n"
        "fh = open(os.environ['C3_FD_LEAK_GUARD'], 'wb')\n"
        "handle = msvcrt.get_osfhandle(fh.fileno())\n"
        "make_inheritable(handle)\n"
        "win_job.spawn_in_job([sys.executable, child, 'fd', str(handle),\n"
        "                     os.environ['C3_FD_GUARDED']], env, 30)\n"
        "fh.close()\n"
        "# stdout/stderr: both are NUL\n"
        "win_job.spawn_in_job(['cmd.exe', '/c',\n"
        "                     'echo C3_STDIO_OUT & echo C3_STDIO_ERR 1>&2'], env, 30)\n"
        "sys.stderr.write('PROBE_DONE\\n')\n".replace("__HERE__", repr(HERE)))

    marker = os.path.join(os.environ["TEMP"], "c3-stdin-result.txt")
    leak_ctrl = os.path.join(os.environ["TEMP"], "c3-fd3-leak-ctrl.txt")
    leak_guard = os.path.join(os.environ["TEMP"], "c3-fd3-leak-guard.txt")
    ctrl = os.path.join(os.environ["TEMP"], "c3-fd3-control.txt")
    guarded = os.path.join(os.environ["TEMP"], "c3-fd3-guarded.txt")
    for path in (marker, leak_ctrl, leak_guard, ctrl, guarded):
        if os.path.exists(path):
            os.remove(path)
    env = dict(os.environ)
    env.update({"C3_CHILD": child, "C3_STDIN_RESULT": marker,
                "C3_FD_LEAK_CTRL": leak_ctrl,
                "C3_FD_LEAK_GUARD": leak_guard,
                "C3_FD_CONTROL": ctrl, "C3_FD_GUARDED": guarded})
    p = subprocess.run([sys.executable, helper], input="C3_STDIN_LEAK\n",
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=180, env=env)
    record("the stdio probe ran", "PROBE_DONE" in (p.stderr or ""),
           "rc=%d stderr=%r" % (p.returncode, (p.stderr or "")[-60:]))
    record("the child cannot write into the parent's stdout",
           "C3_STDIO_OUT" not in (p.stdout or ""),
           "stdout=%r" % (p.stdout or "")[:80])
    record("the child cannot write into the parent's stderr",
           "C3_STDIO_ERR" not in (p.stderr or ""),
           "stderr=%r" % (p.stderr or "")[:80])
    stdin_text = io.open(marker, encoding="utf-8").read() if os.path.exists(marker) else ""
    record("the child's stdin is NUL, not the parent's pipe",
           "C3_STDIN_LEAK" not in stdin_text and stdin_text.strip() == "b''",
           repr(stdin_text[:60]))
    ctrl_text = io.open(ctrl, encoding="utf-8").read() if os.path.exists(ctrl) else ""
    ctrl_leak = io.open(leak_ctrl, encoding="utf-8").read() if os.path.exists(leak_ctrl) else ""
    guarded_text = io.open(guarded, encoding="utf-8").read() if os.path.exists(guarded) else ""
    guard_leak = io.open(leak_guard, encoding="utf-8").read() if os.path.exists(leak_guard) else ""
    record("the inheritable fd 3 reaches a plain child",
           ctrl_text == "OK" and "C3_FD_LEAK" in ctrl_leak,
           "control=%r leak=%r" % (ctrl_text, ctrl_leak[:40]))
    record("the child does not inherit the unrelated handle",
           guarded_text.startswith("FAILED") and "C3_FD_LEAK" not in guard_leak,
           "guarded=%r leak=%r" % (guarded_text, guard_leak[:40]))

    failures = [r for r in results if not r[1]]
    # Remove the test's own residue. On a failure the sandbox is kept so the
    # logs and state can be inspected.
    for path in (marker, leak_ctrl, leak_guard, ctrl, guarded):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    if not failures:
        import shutil
        shutil.rmtree(SANDBOX, ignore_errors=True)
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-58s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
