"""Abnormal termination paths and --judge-only input validation.

Two groups:

  A. --judge-only must report a missing input as an input error, never as a
     Python traceback, and must use the same exit code as every other input
     error (2).

  B. A run that is interrupted, or whose write fails, must leave the measured
     rows in a .incomplete file, never leave a .tmp, never produce a finished
     CSV, and must not replace an earlier .incomplete record.

Usage:  python test_abnormal_exit.py
Exit:   0 every case behaved as required, 1 otherwise
"""
import io
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign3  # noqa: E402

SETTINGS = os.path.join(HERE, "settings.json")
SANDBOX = os.path.join(HERE, "test-abnormal-sandbox")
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


def run_runner(args, timeout=200):
    p = subprocess.run([sys.executable, os.path.join(HERE, "campaign3.py")] + args,
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


def settings_copy(tag, **overrides):
    with io.open(SETTINGS, encoding="utf-8") as fh:
        s = json.load(fh)
    s.update(overrides)
    path = os.path.join(SANDBOX, tag + "-settings.json")
    io.open(path, "w", encoding="utf-8", newline="\n").write(
        json.dumps(s, ensure_ascii=False, indent=1))
    return path, s


# ---------------------------------------------------------------- A. judge-only

def judge_only_cases():
    # a CSV that would judge fine, so the only thing wrong is an input path
    csv_path = os.path.join(SANDBOX, "judgeable.csv")
    with io.open(SETTINGS, encoding="utf-8") as fh:
        s = json.load(fh)

    import csv as _csv
    import statistics
    ref = s["reference_csv"]
    rows = list(_csv.DictReader(io.open(ref, encoding="utf-8")))
    med = {}
    for cond in campaign3.CONDITIONS:
        for column in ("S2", "S4"):
            med[(cond, column)] = statistics.median(
                float(r[column]) for r in rows if r["cond"] == cond)
    exe_sha = campaign3.sha16(s["exe"])
    fx = campaign3.fixtures_fingerprint(s)
    with io.open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(campaign3.COLUMNS) + "\n")
        for r in rows:
            # constant per condition: the copied reference rows contain their
            # own drift, which would make the gate UNDECIDED rather than PASS.
            r["S2"] = "%.1f" % med[(r["cond"], "S2")]
            r["S4"] = "%.1f" % med[(r["cond"], "S4")]
            r["run_id"] = s["campaign_id"]
            r["exe_sha"] = exe_sha
            r["fixtures_sha"] = fx
            r["wall_s"] = "2.90"
            fh.write(",".join(str(r[c]) for c in campaign3.COLUMNS) + "\n")

    sp, _ = settings_copy("ok", out_csv=csv_path)
    rc, out, err = run_runner(["--settings", sp, "--judge-only"])
    record("judge-only runs on a judgeable CSV", rc == 0, "rc=%d" % rc)
    record("judge-only reports VERDICT: PASS", "VERDICT: PASS" in err,
           (err or "").strip()[-50:])
    record("judge-only printed no traceback", "Traceback" not in (out + err), "")

    # each required input removed in turn
    cases = [
        ("campaign CSV", dict(out_csv=os.path.join(SANDBOX, "no-such.csv"))),
        ("measurement binary", dict(exe=os.path.join(SANDBOX, "no-such.exe"))),
        ("reference CSV", dict(reference_csv=os.path.join(SANDBOX, "no-ref.csv"))),
    ]
    for label, override in cases:
        override = dict(override)
        override["out_csv"] = override.get("out_csv", csv_path)
        sp, _ = settings_copy("missing-" + label.split()[0], **override)
        rc, out, err = run_runner(["--settings", sp, "--judge-only"])
        combined = out + err
        ok = (rc == 2 and "STOP:" in combined and "input not found" in combined
              and "Traceback" not in combined)
        record("judge-only stops cleanly when the %s is missing" % label, ok,
               "rc=%d" % rc)

    # a fixture that no longer matches its recorded hash
    fx_dir = os.path.join(SANDBOX, "fx-tampered")
    shutil.copytree(s["fixtures_dir"], fx_dir)
    with io.open(os.path.join(fx_dir, "learned_state.xml"), "a", encoding="utf-8") as fh:
        fh.write("\n<!-- tampered -->\n")
    sp, _ = settings_copy("fx", out_csv=csv_path, fixtures_dir=fx_dir)
    rc, out, err = run_runner(["--settings", sp, "--judge-only"])
    combined = out + err
    record("judge-only stops when a fixture no longer matches",
           rc == 2 and "no longer matches" in combined, "rc=%d" % rc)


# ------------------------------------------------- B. abnormal termination

def abnormal_cases():
    # a binary that measures once and then hangs, so the run is interrupted
    # while a .tmp holds one good row
    counter = os.path.join(os.environ["TEMP"], "c3-abnormal-counter.txt")
    bat = os.path.join(SANDBOX, "once_then_hang.bat")
    io.open(bat, "w", encoding="ascii", newline="\n").write(
        "@echo off\n"
        "set /a N=0\n"
        'if exist "%C3_COUNTER%" set /p N=<"%C3_COUNTER%"\n'
        "set /a N=N+1\n"
        'echo %N% > "%C3_COUNTER%"\n'
        "if %N% GEQ 2 ping -n 60 127.0.0.1 >nul\n"
        '> "%CONVOPEQ_M236_TRACE%" (\n'
        + "".join("echo %s\n" % line for line in GOOD_MARKS.strip().splitlines())
        + ")\n"
        "exit /b 0\n")

    with io.open(SETTINGS, encoding="utf-8") as fh:
        base = json.load(fh)

    s = dict(base)
    s.update({
        "exe": bat,
        "work_dir": os.path.join(SANDBOX, "work"),
        "appdata_dir": os.path.join(SANDBOX, "appdata"),
        "log_file": os.path.join(SANDBOX, "work", "cli.log"),
        "out_csv": os.path.join(SANDBOX, "out.csv"),
        "rounds": 3,
        "timeout_seconds": 4,
    })
    os.makedirs(s["work_dir"], exist_ok=True)
    os.makedirs(s["appdata_dir"], exist_ok=True)
    sp = os.path.join(SANDBOX, "settings.json")
    io.open(sp, "w", encoding="utf-8", newline="\n").write(
        json.dumps(s, ensure_ascii=False, indent=1))

    if os.path.exists(counter):
        os.remove(counter)
    os.environ["C3_COUNTER"] = counter
    try:
        rc, out, err = run_runner(["--settings", sp, "--run"], timeout=300)
    finally:
        os.environ.pop("C3_COUNTER", None)

    combined = out + err
    record("a run that stalls on the second measurement stops", rc == 2, "rc=%d" % rc)
    record("the stall is reported as a timeout",
           "timed out" in combined and "job object" in combined, "")
    record("no finished CSV is produced", not os.path.exists(s["out_csv"]), "")
    record("no .tmp is left behind", not os.path.exists(s["out_csv"] + ".tmp"), "")

    kept = s["out_csv"] + ".incomplete"
    rows = 0
    if os.path.exists(kept):
        rows = max(0, len([l for l in io.open(kept, encoding="utf-8").read().splitlines()
                           if l.strip()]) - 1)
    record("the first measured row is preserved", rows == 1, "%d row(s)" % rows)
    record("the preserved file is not the finished CSV name",
           os.path.exists(kept) and not os.path.exists(s["out_csv"]), "")

    # ---- a write failure after some rows must also preserve what was written
    # simulate by pointing the CSV at a path that becomes unwritable mid-run is
    # not portable; instead call do_run with a writer that raises
    s2 = dict(s)
    s2["out_csv"] = os.path.join(SANDBOX, "writefail.csv")
    s2["rounds"] = 2
    os.makedirs(s2["work_dir"], exist_ok=True)
    if os.path.exists(counter):
        os.remove(counter)
    # do_run expects the parsed form load_settings produces (the *_dt keys)
    sp2 = os.path.join(SANDBOX, "writefail-settings.json")
    io.open(sp2, "w", encoding="utf-8", newline="\n").write(
        json.dumps(s2, ensure_ascii=False, indent=1))
    s2 = campaign3.load_settings(sp2)

    original_write_row = campaign3._write_row
    calls = {"n": 0}

    def failing_write_row(fh, row):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(28, "No space left on device (simulated)")
        original_write_row(fh, row)

    # the binary must succeed twice for this to reach the second write
    quick = os.path.join(SANDBOX, "quick.bat")
    io.open(quick, "w", encoding="ascii", newline="\n").write(
        "@echo off\n"
        '> "%CONVOPEQ_M236_TRACE%" (\n'
        + "".join("echo %s\n" % line for line in GOOD_MARKS.strip().splitlines())
        + ")\n"
        "exit /b 0\n")
    s2["exe"] = quick
    s2["timeout_seconds"] = 30

    campaign3._write_row = failing_write_row
    try:
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try:
                campaign3.do_run(s2)
                raised = None
            except BaseException as exc:
                raised = exc
    finally:
        campaign3._write_row = original_write_row

    record("a write failure propagates instead of being swallowed",
           isinstance(raised, OSError), type(raised).__name__ if raised else "None")
    record("a write failure leaves no .tmp",
           not os.path.exists(s2["out_csv"] + ".tmp"), "")
    record("a write failure leaves no finished CSV",
           not os.path.exists(s2["out_csv"]), "")
    kept2 = s2["out_csv"] + ".incomplete"
    lines = 0
    if os.path.exists(kept2):
        lines = max(0, len([l for l in io.open(kept2, encoding="utf-8").read().splitlines()
                            if l.strip()]) - 1)
    record("the rows written before the failure are preserved", lines == 1,
           "%d row(s)" % lines)


    # ---- an unexpected exception (not OSError) also closes and preserves
    s3 = {k: v for k, v in s2.items() if not k.endswith("_dt")}
    s3["out_csv"] = os.path.join(SANDBOX, "unexpected.csv")
    s3["rounds"] = 1
    sp3 = os.path.join(SANDBOX, "unexpected-settings.json")
    io.open(sp3, "w", encoding="utf-8", newline="\n").write(
        json.dumps(s3, ensure_ascii=False, indent=1))
    s3 = campaign3.load_settings(sp3)

    def exploding_write_row(fh, row):
        raise ValueError("injected unexpected failure")

    campaign3._write_row = exploding_write_row
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                campaign3.do_run(s3)
                unexpected = None
            except BaseException as exc:
                unexpected = exc
    finally:
        campaign3._write_row = original_write_row

    record("an unexpected exception propagates",
           isinstance(unexpected, ValueError), type(unexpected).__name__)
    record("an unexpected exception leaves no .tmp",
           not os.path.exists(s3["out_csv"] + ".tmp"), "")
    record("an unexpected exception preserves a .incomplete",
           os.path.exists(s3["out_csv"] + ".incomplete"), "")

    # ---- a stale .tmp is kept aside, not mistaken for this run's partial data
    stale = {k: v for k, v in s3.items() if not k.endswith("_dt")}
    stale["out_csv"] = os.path.join(SANDBOX, "stale.csv")
    stale["exe"] = quick
    sp_stale = os.path.join(SANDBOX, "stale-settings.json")
    io.open(sp_stale, "w", encoding="utf-8", newline="\n").write(
        json.dumps(stale, ensure_ascii=False, indent=1))
    stale = campaign3.load_settings(sp_stale)
    io.open(stale["out_csv"] + ".tmp", "w", encoding="utf-8").write("stale rows")
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        rc_stale = campaign3.do_run(stale)
    import glob
    kept = glob.glob(stale["out_csv"] + ".tmp.previous*")
    record("a stale .tmp is kept aside", bool(kept) and "stale rows" in io.open(kept[0]).read(),
           "kept=%s" % bool(kept))
    record("a stale .tmp does not block the new CSV", rc_stale == 0
           and os.path.exists(stale["out_csv"]), "rc=%s" % rc_stale)
    record("no .tmp remains after publishing", not os.path.exists(stale["out_csv"] + ".tmp"), "")


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    judge_only_cases()
    abnormal_cases()

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-56s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
