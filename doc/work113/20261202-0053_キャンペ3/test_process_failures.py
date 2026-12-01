"""Process-level failure handling for campaign 3.

These tests exist because a clean exit code and "no CSV" are not proof that the
expected failure happened. Each case asserts the specific reason, the state of
the output files, and - for the timeout - that no descendant process survived.

The sandbox uses real executables (batch scripts) so the branches exercised are
the same ones a measurement binary would take:

  * exits non-zero after starting
  * hangs, and its child hangs too
  * exits 0 but writes no trace
  * writes a trace that lacks the S2 marks
  * writes a corrupt trace whose timestamps are not numbers
  * succeeds once, then fails: the first row must survive as .incomplete

Usage:  python test_process_failures.py
Exit:   0 every case behaved as required, 1 otherwise
"""
import io
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "campaign3.py")
SETTINGS = os.path.join(HERE, "settings.json")
SANDBOX = os.path.join(HERE, "test-process-sandbox")
results = []

GOOD_MARKS = """app_init_start 1000 0
app_init_end 2000 0
s2_begin 3000 0
noise_begin 3100 0
noise_end 3200 0
close_begin 3300 0
close_end 3400 0
file_begin 3500 0
file_end 3600 0
parse_begin 3700 0
parse_end 3800 0
init_begin 3900 0
init_end 4900 0
prep_begin 5000 0
prep_end 5100 0
channel_begin 5200 0
channel_end 5300 0
restore_begin 5400 0
restore_end 5500 0
s2_end 6000 0
shutdown_start 7000 0
shutdown_end 8000 0
s4_begin 9000 0
s4_end 9500 0
"""


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    return ok


def make_exe(name, body):
    path = os.path.join(SANDBOX, name)
    # the batch files contain only ASCII; encode explicitly so a stray non-ASCII
    # character in a future edit fails here rather than at cmd.exe time
    io.open(path, "w", encoding="ascii", newline="\n").write(
        "@echo off\n" + body.replace("\r\n", "\n"))
    return path


def settings_for(exe, tag, *, rounds=1, timeout=10):
    with io.open(SETTINGS, encoding="utf-8") as fh:
        s = json.load(fh)
    s.update({
        "exe": exe,
        "work_dir": os.path.join(SANDBOX, tag + "-work"),
        "appdata_dir": os.path.join(SANDBOX, tag + "-appdata"),
        "log_file": os.path.join(SANDBOX, tag + "-work", "cli.log"),
        "out_csv": os.path.join(SANDBOX, tag + "-out.csv"),
        "rounds": rounds,
        "timeout_seconds": timeout,
    })
    path = os.path.join(SANDBOX, tag + "-settings.json")
    io.open(path, "w", encoding="utf-8", newline="\n").write(
        json.dumps(s, ensure_ascii=False, indent=1))
    return path, s


def run(settings_path, timeout=180):
    p = subprocess.run([sys.executable, RUNNER, "--settings", settings_path, "--run"],
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


def descendants_of(pid):
    """Every process still alive that descends from pid, by ParentProcessId.

    Matching on a command-line fragment is not enough: other tools on this
    machine carry 127.0.0.1 in their command lines. The process tree is the
    property under test, so it is walked directly.
    """
    ps = (
        "Get-CimInstance Win32_Process | "
        "Select-Object ProcessId, ParentProcessId, Name | ConvertTo-Json -Depth 2"
    )
    p = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=120)
    try:
        procs = json.loads(p.stdout or "[]")
    except ValueError:
        return []
    if isinstance(procs, dict):
        procs = [procs]

    children = {}
    for proc in procs:
        children.setdefault(proc.get("ParentProcessId"), []).append(proc)

    found = []
    stack = [pid]
    while stack:
        parent = stack.pop()
        for child in children.get(parent, []):
            found.append((child.get("ProcessId"), child.get("Name")))
            stack.append(child.get("ProcessId"))
    return found


def find_runner_pid(fragment):
    """Still-alive campaign3.py runs started by a test."""
    ps = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*%s*' } | "
        "Select-Object -ExpandProperty ProcessId" % fragment
    )
    p = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=120)
    return [l for l in (p.stdout or "").split() if l.strip().isdigit()]


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    # ---- exits non-zero after starting
    # the previous version used a two-byte "MZ" file, which Windows refuses to
    # start: the test never reached the returncode branch
    fails = make_exe("fails.bat", "exit /b 1\r\n")
    sp, s = settings_for(fails, "nonzero")
    rc, out, err = run(sp)
    combined = out + err
    record("non-zero exit is reported as a process failure",
           rc == 2 and "measurement process failed" in combined and "rc=1" in combined,
           "rc=%d" % rc)
    record("non-zero exit leaves no finished CSV", not os.path.exists(s["out_csv"]),
           "exists=%s" % os.path.exists(s["out_csv"]))
    record("non-zero exit keeps a .incomplete file",
           os.path.exists(s["out_csv"] + ".incomplete"), "")
    record("non-zero exit leaves no .tmp",
           not os.path.exists(s["out_csv"] + ".tmp"), "")

    # ---- hangs, with a child that also hangs
    # The child is a copy of ping.exe under a name this test owns, so a survivor
    # is attributable to this measurement. A system-wide PING.EXE scan would
    # also report an unrelated ping that happened to be running.
    # %TEMP% is ASCII here; the sandbox path contains Japanese and make_exe
    # refuses non-ASCII batch files on purpose.
    unique_ping = os.path.join(os.environ["TEMP"], "c3ping.exe")
    shutil.copyfile(
        os.path.join(os.environ["SystemRoot"], "System32", "PING.EXE"),
        unique_ping)
    hang = make_exe(
        "hang.bat",
        'start /b "" "%s" -n 60 127.0.0.1 >nul\r\n'
        '"%s" -n 60 127.0.0.1 >nul\r\n' % (unique_ping, unique_ping))
    sp, s = settings_for(hang, "hang", timeout=3)
    rc, out, err = run(sp)
    combined = out + err
    record("timeout is detected", rc == 2 and "timed out" in combined, "rc=%d" % rc)
    record("timeout leaves no finished CSV", not os.path.exists(s["out_csv"]), "")
    record("timeout keeps a .incomplete file",
           os.path.exists(s["out_csv"] + ".incomplete"), "")
    record("timeout leaves no .tmp", not os.path.exists(s["out_csv"] + ".tmp"), "")

    # the measurement binary is cmd.exe running hang.bat; its ping children must
    # be gone. Nothing of the tree may outlive the timeout.
    # Only a runner carrying this case's settings name is this run's runner.
    leftovers = find_runner_pid(os.path.basename(sp))
    record("no measurement runner survives the timeout", not leftovers,
           "pids=%s" % leftovers[:5])
    stray_ping = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'c3ping.exe' } | "
         "Select-Object -ExpandProperty ProcessId"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    pings = [l for l in (stray_ping.stdout or "").split() if l.strip().isdigit()]
    record("no child of the hung measurement survives the timeout", not pings,
           "pids=%s" % pings[:5])

    # ---- exits 0 but writes no trace
    silent = make_exe("silent.bat", "exit /b 0\r\n")
    sp, s = settings_for(silent, "silent", timeout=30)
    rc, out, err = run(sp)
    combined = out + err
    record("missing trace is reported as a trace problem",
           rc == 2 and "trace file was not written" in combined, "rc=%d" % rc)
    record("missing trace leaves no finished CSV", not os.path.exists(s["out_csv"]), "")

    # ---- a trace with the wrong marks
    partial = make_exe(
        "partial.bat",
        'echo app_init_start 100 0 > "%CONVOPEQ_M236_TRACE%"\r\n'
        'echo app_init_end 200 0 >> "%CONVOPEQ_M236_TRACE%"\r\n'
        "exit /b 0\r\n")
    sp, s = settings_for(partial, "partial", timeout=30)
    rc, out, err = run(sp)
    combined = out + err
    record("a trace without the S2 marks is rejected at that run",
           rc == 2 and "missing" in combined and "s2_begin" in combined,
           "rc=%d" % rc)
    record("a mark-less trace leaves no finished CSV",
           not os.path.exists(s["out_csv"]), "")

    # ---- a trace whose timestamps are not numbers
    corrupt = make_exe(
        "corrupt.bat",
        'echo s2_begin not_a_number 0 > "%CONVOPEQ_M236_TRACE%"\r\n'
        "exit /b 0\r\n")
    sp, s = settings_for(corrupt, "corrupt", timeout=30)
    rc, out, err = run(sp)
    combined = out + err
    record("a corrupt trace is an input error, not a traceback",
           rc == 2 and "not numeric" in combined and "Traceback" not in combined,
           "rc=%d" % rc)
    record("a corrupt trace leaves no finished CSV",
           not os.path.exists(s["out_csv"]), "")

    # ---- a CPU value the instrumentation could not read (-1) is a failure
    # GetThreadTimes failing used to be reported as 0, which is indistinguishable
    # from a thread that really used no CPU. The header now writes -1 and the
    # reader refuses the row.
    cpu_unknown = make_exe(
        "cpu_unknown.bat",
        "(\r\n" + "".join(
            "echo %s\r\n" % line
            for line in GOOD_MARKS.replace("init_begin 3900 0",
                                           "init_begin 3900 -1").splitlines())
        + ') > "%CONVOPEQ_M236_TRACE%"\r\n')
    sp, s = settings_for(cpu_unknown, "cpu_unknown", timeout=30)
    rc, out, err = run(sp)
    combined = out + err
    record("an unreadable CPU value is reported, not read as zero",
           rc == 2 and "CPU time could not be read" in combined
           and "init_begin" in combined and "Traceback" not in combined,
           "rc=%d" % rc)
    record("an unreadable CPU value leaves no finished CSV",
           not os.path.exists(s["out_csv"]), "")

    # ---- CPU time that goes backwards is also a failure
    backwards = make_exe(
        "cpu_backwards.bat",
        "(\r\n" + "".join(
            "echo %s\r\n" % line
            for line in GOOD_MARKS.replace("s2_begin 3000 0", "s2_begin 3000 100")
                                  .replace("s2_end 6000 0", "s2_end 6000 50").splitlines())
        + ') > "%CONVOPEQ_M236_TRACE%"\r\n')
    sp, s = settings_for(backwards, "cpu_backwards", timeout=30)
    rc, out, err = run(sp)
    combined = out + err
    record("CPU time that goes backwards is reported",
           rc == 2 and "went backwards" in combined and "Traceback" not in combined,
           "rc=%d" % rc)

    # ---- a trace that cannot be removed is a clean failure naming the slot
    # (a directory squatting on the trace name is one way os.remove fails)
    sp, s = settings_for(silent, "trace_squat", timeout=30)
    squat = os.path.join(s["work_dir"], "c3_E0_r01_p1.txt")
    os.makedirs(squat, exist_ok=True)
    rc, out, err = run(sp)
    combined = out + err
    record("a trace that cannot be removed fails with its slot",
           rc == 2 and "could not remove the previous trace" in combined
           and "cond=E0 round=1 pos=1" in combined and "Traceback" not in combined,
           "rc=%d" % rc)
    record("a trace-removal failure leaves no finished CSV",
           not os.path.exists(s["out_csv"]), "")

    # ---- succeed once, then fail: the first row must survive
    # a counter file decides which measurement this is
    # the batch file must stay ASCII: the sandbox path contains Japanese, so the
    # counter lives under %TEMP% and is referenced through an environment variable
    counter = os.path.join(os.environ["TEMP"], "c3-flaky-counter.txt")
    if os.path.exists(counter):
        os.remove(counter)
    flaky = make_exe(
        "flaky.bat",
        'set /a N=0\r\n'
        'if exist "%C3_COUNTER%" set /p N=<"%C3_COUNTER%"\r\n'
        'set /a N=N+1\r\n'
        'echo %N% > "%C3_COUNTER%"\r\n'
        'if %N% GEQ 2 exit /b 1\r\n'
        '> "%CONVOPEQ_M236_TRACE%" (\r\n'
        + "".join("echo %s\r\n" % line for line in GOOD_MARKS.strip().splitlines())
        + ")\r\n"
        "exit /b 0\r\n")
    sp, s = settings_for(flaky, "flaky", rounds=2, timeout=30)
    os.environ["C3_COUNTER"] = counter
    try:
        rc, out, err = run(sp)
    finally:
        os.environ.pop("C3_COUNTER", None)
    combined = out + err
    record("a failure after a good run stops the campaign",
           rc == 2 and "measurement process failed" in combined, "rc=%d" % rc)
    record("a failure after a good run leaves no finished CSV",
           not os.path.exists(s["out_csv"]), "")

    partial_path = s["out_csv"] + ".incomplete"
    kept_rows = 0
    if os.path.exists(partial_path):
        with io.open(partial_path, encoding="utf-8") as fh:
            kept_rows = max(0, len([l for l in fh.read().splitlines() if l.strip()]) - 1)
    record("partial rows are kept in .incomplete", kept_rows >= 1,
           "%d row(s)" % kept_rows)

    if kept_rows >= 1:
        with io.open(partial_path, encoding="utf-8") as fh:
            first = fh.read().splitlines()[1].split(",")
        record("the kept row carries a real measurement", float(first[4]) > 0,
               "S2=%s" % first[4])
    record("a .incomplete file is not the finished CSV name",
           os.path.exists(partial_path) and not os.path.exists(s["out_csv"]), "")

    # the incomplete file must not validate as a finished campaign
    sys.path.insert(0, HERE)
    import campaign3
    if os.path.exists(partial_path):
        try:
            campaign3.validate_csv(partial_path, 2)
            record("validate_csv rejects the .incomplete file", False, "accepted it")
        except campaign3.SettingsError as exc:
            record("validate_csv rejects the .incomplete file", True, str(exc)[:70])
    else:
        record("validate_csv rejects the .incomplete file", False, "file missing")

    # ---- an existing .incomplete must not be destroyed by a later failure
    # Run the same failing binary twice into the same out_csv. Each run must
    # leave its own record, so the earlier partial data survives.
    sp_b, s_b = settings_for(flaky, "flaky2", rounds=2, timeout=30)
    counter2 = os.path.join(os.environ["TEMP"], "c3-flaky-counter2.txt")

    first_incomplete = s_b["out_csv"] + ".incomplete"
    first_bytes = b""
    for attempt in range(2):
        if os.path.exists(counter2):
            os.remove(counter2)
        os.environ["C3_COUNTER"] = counter2
        try:
            run(sp_b)
        finally:
            os.environ.pop("C3_COUNTER", None)
        if attempt == 0 and os.path.exists(first_incomplete):
            first_bytes = io.open(first_incomplete, "rb").read()

    import glob
    kept = sorted(glob.glob(s_b["out_csv"] + ".incomplete*"))
    record("a previous .incomplete is preserved", len(kept) >= 2,
           "files=%d" % len(kept))
    record("the earlier .incomplete still holds its data",
           bool(first_bytes) and any(io.open(f, "rb").read() == first_bytes
                                     for f in kept),
           "matched=%s" % bool(first_bytes))
    record("no .tmp is left after either failure",
           not os.path.exists(s_b["out_csv"] + ".tmp"), "")

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-52s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
