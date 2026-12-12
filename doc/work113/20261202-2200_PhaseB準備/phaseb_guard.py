"""Single-run guard for the Phase B campaign.

This launcher does not change `campaign3.py`, `settings.json`, or the instrumented
binary. It adds the exclusion the campaign itself does not have: only a process
that holds the named kernel mutex may start `campaign3.py --run`.

Layers, in order:

  1. A named mutex `Local\\ConvoPeq.PhaseB.Campaign3.Run`. Windows creates it
     atomically; a second launcher gets ERROR_ALREADY_EXISTS and refuses to run
     (exit 4). The mutex is released by the kernel when the holder exits, even
     on a crash, so it cannot go stale.
  2. A lock file `phaseb-run.lock` next to this script, created with O_EXCL.
     It holds the PID and command line for the human record. A lock file whose
     PID is gone is reported as stale and still refused, so an earlier crash is
     visible instead of silently ignored.
  3. A pre-flight scan for any other `campaign3.py ... --run` process (exit 5).
  4. A Job object with KILL_ON_JOB_CLOSE: if this launcher dies, the measurement
     process is killed with it. No orphan measurement keeps writing.
  5. A watchdog. Every second it counts `ConvoPeq.exe`; every 3 s it checks
     for another `campaign3.py --run`. More than one measurement process is a
     violation: the guard kills the child (the campaign then preserves its rows
     as `.incomplete`), records the event, and exits 7.

The watchdog is detection and stopping, not prevention: a deliberately crafted
direct call to `campaign3.py --run` that skips this launcher is not blocked by
the kernel. Only the sanctioned path is protected by the mutex. This limit is
recorded in the report.

Usage:
    python phaseb_guard.py --campaign-dir <dir> --settings settings.json
    python phaseb_guard.py --probe-seconds 20        (lock test only)
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import datetime
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK_PATH = os.path.join(HERE, "phaseb-run.lock")
MUTEX_NAME = r"Local\ConvoPeq.PhaseB.Campaign3.Run"
ERROR_ALREADY_EXISTS = 183
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateMutexW.restype = wt.HANDLE
kernel32.CreateMutexW.argtypes = [wt.LPVOID, wt.BOOL, wt.LPCWSTR]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.CreateJobObjectW.restype = wt.HANDLE
kernel32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
kernel32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int,
                                             wt.LPVOID, wt.DWORD]
kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
kernel32.CreateToolhelp32Snapshot.restype = wt.HANDLE
kernel32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
kernel32.Process32FirstW.argtypes = [wt.HANDLE, wt.LPVOID]
kernel32.Process32NextW.argtypes = [wt.HANDLE, wt.LPVOID]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wt.DWORD), ("szExeFile", wt.WCHAR * 260),
    ]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong)]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wt.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD)]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def exe_pids(name="ConvoPeq.exe"):
    """PIDs of running processes with this image name."""
    TH32CS_SNAPPROCESS = 0x2
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wt.HANDLE(-1).value or not snap:
        return []
    pids = []
    entry = PROCESSENTRY32W()
    entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
    try:
        ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() == name.lower():
                pids.append(int(entry.th32ProcessID))
            ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snap)
    return pids


def campaign3_runs():
    """[(pid, cmdline)] of processes running campaign3.py with --run."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -like '*campaign3.py*' -and "
          "$_.CommandLine -like '*--run*' } | "
          "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    text = (out.stdout or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except ValueError:
        return []
    if isinstance(data, dict):
        data = [data]
    return [(int(d.get("ProcessId", 0)), d.get("CommandLine") or "")
            for d in data if isinstance(d, dict)]


def acquire_mutex():
    handle = kernel32.CreateMutexW(None, True, MUTEX_NAME)
    err = ctypes.get_last_error()
    if not handle:
        raise SystemExit("STOP: CreateMutexW failed (win32 error %d)" % err)
    if err == ERROR_ALREADY_EXISTS:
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
    with open(LOCK_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)


def make_job():
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise SystemExit("STOP: CreateJobObject failed")
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = kernel32.SetInformationJobObject(
        job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info),
        ctypes.sizeof(info))
    if not ok:
        raise SystemExit("STOP: SetInformationJobObject failed")
    return job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", default=None)
    ap.add_argument("--settings", default="settings.json")
    ap.add_argument("--probe-seconds", type=int, default=0)
    ap.add_argument("--output-log", default=os.path.join(HERE, "phaseb-run-stdout.log"))
    ap.add_argument("--summary", default=os.path.join(HERE, "phaseb-guard-summary.json"))
    args = ap.parse_args()

    started = now()
    pid = os.getpid()

    # Refuse if any lock holder exists or the lock file names a live process.
    mutex = acquire_mutex()
    if mutex is None:
        holder = read_lock()
        print("STOP: another Phase B run holds the lock (%s)." % MUTEX_NAME,
              file=sys.stderr)
        if holder:
            print("      pid=%s started=%s cmd=%s"
                  % (holder.get("pid"), holder.get("started"),
                     holder.get("command")), file=sys.stderr)
        return 4

    stale = read_lock()
    if stale is not None:
        # We hold the mutex, so no live holder exists. The file is a leftover.
        kernel32.CloseHandle(mutex)
        print("STOP: stale lock file from pid=%s started=%s. It is not deleted; "
              "inspect it and remove it deliberately."
              % (stale.get("pid"), stale.get("started")), file=sys.stderr)
        return 6

    write_lock({"pid": pid, "started": started, "command": " ".join(sys.argv)})

    try:
        if args.probe_seconds:
            print("PROBE: lock held by pid %d for %d s" % (pid, args.probe_seconds))
            time.sleep(args.probe_seconds)
            print("PROBE: released")
            return 0

        if not args.campaign_dir:
            raise SystemExit("STOP: --campaign-dir is required for a run")
        campaign_dir = os.path.abspath(args.campaign_dir)
        settings_path = os.path.join(campaign_dir, args.settings)

        running = campaign3_runs()
        if running:
            print("STOP: another campaign3.py --run is already running: %s"
                  % running, file=sys.stderr)
            return 5
        if exe_pids():
            print("STOP: ConvoPeq.exe is already running: %s" % exe_pids(),
                  file=sys.stderr)
            return 5
        if not os.path.isfile(settings_path):
            print("STOP: settings not found: %s" % settings_path, file=sys.stderr)
            return 5

        job = make_job()
        log = open(args.output_log, "w", encoding="utf-8", newline="\n")
        cmd = [sys.executable, "campaign3.py", "--settings", args.settings,
               "--run"]
        print("guard: pid=%d mutex=%s" % (pid, MUTEX_NAME))
        print("guard: cwd=%s" % campaign_dir)
        print("guard: command=%s" % subprocess.list2cmdline(cmd))
        print("guard: job object with KILL_ON_JOB_CLOSE; watchdog 1 s / 3 s")
        t0 = time.monotonic()
        child = subprocess.Popen(cmd, cwd=campaign_dir, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True,
                                 encoding="utf-8", errors="replace",
                                 bufsize=1,
                                 creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        kernel32.AssignProcessToJobObject(job, wt.HANDLE(child._handle))

        state = {"max_exe": 0, "exe_samples": 0, "violations": [],
                 "cmdline_checks": 0, "other_runs": []}
        stop = threading.Event()

        def pump():
            for line in child.stdout:
                log.write(line)
                log.flush()

        def watchdog():
            last_cmd = 0.0
            while not stop.is_set():
                try:
                    pids = exe_pids()
                    state["exe_samples"] += 1
                    if len(pids) > state["max_exe"]:
                        state["max_exe"] = len(pids)
                    if len(pids) > 1:
                        state["violations"].append(
                            {"at": now(), "kind": "more than one ConvoPeq.exe",
                             "pids": pids})
                        stop.set()
                        break
                    if time.monotonic() - last_cmd >= 3.0:
                        last_cmd = time.monotonic()
                        state["cmdline_checks"] += 1
                        others = [(p, c) for p, c in campaign3_runs()
                                  if p != child.pid]
                        if others:
                            state["other_runs"].append(
                                {"at": now(), "processes": others})
                            state["violations"].append(
                                {"at": now(),
                                 "kind": "another campaign3.py --run",
                                 "processes": others})
                            stop.set()
                            break
                except Exception as exc:  # a watchdog fault must be visible
                    state["violations"].append(
                        {"at": now(), "kind": "watchdog error", "error": str(exc)})
                stop.wait(1.0)

        t_pump = threading.Thread(target=pump, daemon=True)
        t_watch = threading.Thread(target=watchdog, daemon=True)
        t_pump.start()
        t_watch.start()

        rc = None
        while True:
            try:
                rc = child.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if stop.is_set():
                    child.terminate()
                    try:
                        rc = child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        rc = child.wait()
                    break
        stop.set()
        t_watch.join(timeout=5)
        t_pump.join(timeout=5)
        log.flush()
        log.close()
        elapsed = time.monotonic() - t0

        summary = {
            "started": started, "finished": now(), "pid": pid,
            "mutex": MUTEX_NAME, "campaign_dir": campaign_dir,
            "command": subprocess.list2cmdline(cmd),
            "child_pid": child.pid, "child_rc": rc,
            "elapsed_seconds": round(elapsed, 1),
            "exe_samples": state["exe_samples"], "max_exe_count": state["max_exe"],
            "cmdline_checks": state["cmdline_checks"],
            "violations": state["violations"],
            "other_runs": state["other_runs"],
            "output_log": args.output_log,
        }
        with open(args.summary, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)

        print("guard: child rc=%s elapsed=%.1f s max_exe=%d violations=%d"
              % (rc, elapsed, state["max_exe"], len(state["violations"])))
        if state["violations"]:
            print("STOP: exclusion violated; the measurement is not usable.",
                  file=sys.stderr)
            return 7
        return rc if isinstance(rc, int) else 1
    finally:
        try:
            os.remove(LOCK_PATH)
        except OSError:
            pass
        kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    sys.exit(main())
