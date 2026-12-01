"""Negative and positive tests for campaign3.py.

Every case breaks one thing on purpose and asserts what the runner does. The
assertions check the reason for the failure, not just the exit code: two
different problems that both exit 2 must not both count as the expected one.

Usage:  python test_campaign3.py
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
RUNNER = os.path.join(HERE, "campaign3.py")
SETTINGS = os.path.join(HERE, "settings.json")
SANDBOX = os.path.join(HERE, "test-sandbox")

results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    return ok


def run(args, timeout=300):
    p = subprocess.run([sys.executable, RUNNER] + args, cwd=HERE,
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


def expect_stop(name, args, must_mention=None, timeout=300, no_traceback=True):
    """The runner must exit 2 with a STOP line naming the expected reason.

    The output inspected is the one produced by THIS call. Reading a previous
    test's out/err would check the wrong process, and a traceback in the run
    under test would go unnoticed.
    """
    rc, out, err = run(args, timeout=timeout)
    combined = out + err
    ok = rc == 2
    detail = "rc=%d" % rc
    if ok and must_mention is not None:
        if must_mention not in combined:
            ok = False
            detail += " but no %r in output" % must_mention
        else:
            detail += " (%s)" % must_mention
    if ok and no_traceback and "Traceback" in combined:
        ok = False
        detail += " but the run printed a traceback"
    if not ok:
        detail += " | " + combined.strip().replace("\n", " ")[:240]
    return record(name, ok, detail)


def fresh_settings(**overrides):
    with io.open(SETTINGS, encoding="utf-8") as fh:
        s = json.load(fh)
    s.update(overrides)
    path = os.path.join(SANDBOX, "settings-case.json")
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, ensure_ascii=False, indent=1)
    return path


def base_settings():
    with io.open(SETTINGS, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)
    base = base_settings()

    # ---- positive control
    rc, out, err = run(["--settings", SETTINGS, "--check"])
    record("baseline --check succeeds", rc == 0 and "CHECK OK" in out, "rc=%d" % rc)

    rc, out, err = run(["--settings", SETTINGS, "--dry-run"])
    record("baseline --dry-run succeeds", rc == 0 and "Dry run OK" in out, "rc=%d" % rc)

    # ---- A. settings file problems
    expect_stop("missing settings file",
                ["--settings", os.path.join(SANDBOX, "nope.json"), "--check"],
                "settings file not found")

    bad = os.path.join(SANDBOX, "bad.json")
    io.open(bad, "w", encoding="utf-8").write("{ not json")
    expect_stop("settings not JSON", ["--settings", bad, "--check"], "not valid JSON")

    for key in ("campaign_id", "exe", "fixtures_dir", "out_csv", "earliest_start",
                "reference_end", "fixtures", "timeout_seconds", "work_dir"):
        s = dict(base)
        s.pop(key)
        p = os.path.join(SANDBOX, "missing-%s.json" % key)
        io.open(p, "w", encoding="utf-8").write(json.dumps(s, ensure_ascii=False))
        expect_stop("missing %s" % key, ["--settings", p, "--check"],
                    "missing required setting")

    expect_stop("rounds=0", ["--settings", fresh_settings(rounds=0), "--check"],
                "rounds must be")
    expect_stop("rounds too large", ["--settings", fresh_settings(rounds=99), "--check"],
                "rounds must be")
    # bool is an int subclass: `true` must not be accepted as 1
    expect_stop("rounds=true (bool, not int)",
                ["--settings", fresh_settings(rounds=True), "--check"],
                "rounds must be an integer")
    expect_stop("exit_ms=true (bool, not int)",
                ["--settings", fresh_settings(exit_ms=True), "--check"],
                "exit_ms must be an integer")
    expect_stop("bad earliest_start",
                ["--settings", fresh_settings(earliest_start="not a date"), "--check"],
                "earliest_start must be")
    expect_stop("unknown setting key",
                ["--settings", fresh_settings(extra_key="typo"), "--check"],
                "unknown setting")

    # ---- B. the 48 hour rule
    expect_stop("earliest_start under 48 h after reference end",
                ["--settings", fresh_settings(earliest_start="2026-11-24 04:50"), "--check"],
                "less than 48 h")
    expect_stop("reference end after earliest start",
                ["--settings", fresh_settings(reference_end="2026-12-01 00:00"), "--check"],
                "less than 48 h")
    expect_stop("bad reference_end",
                ["--settings", fresh_settings(reference_end="not a date"), "--check"],
                "reference_end must be")

    # the wall clock is before the earliest start: both dates stay consistent
    future = fresh_settings(reference_end="2099-01-01 00:00", earliest_start="2099-01-03 00:00")
    expect_stop("wall clock before the earliest start",
                ["--settings", future, "--check"], "48 h separation is not satisfied")
    expect_stop("dry run also enforces the interval",
                ["--settings", future, "--dry-run"], "48 h separation is not satisfied")

    # ---- C. binary and fixtures
    expect_stop("missing binary",
                ["--settings", fresh_settings(exe=os.path.join(SANDBOX, "no-such.exe")),
                 "--check"], "measurement binary not found")
    expect_stop("missing fixtures dir",
                ["--settings", fresh_settings(fixtures_dir=os.path.join(SANDBOX, "no-fx")),
                 "--check"], "fixtures directory not found")

    fx = os.path.join(SANDBOX, "fixtures-ok")
    shutil.copytree(base["fixtures_dir"], fx)
    rc, out, err = run(["--settings", fresh_settings(fixtures_dir=fx), "--check"])
    record("copied fixtures without corruption succeeds", rc == 0, "rc=%d" % rc)

    fx_bad = os.path.join(SANDBOX, "fixtures-bad")
    shutil.copytree(base["fixtures_dir"], fx_bad)
    with io.open(os.path.join(fx_bad, "learned_state.xml"), "a", encoding="utf-8") as fh:
        fh.write("\n<!-- tampered -->\n")
    expect_stop("tampered fixture hash mismatch",
                ["--settings", fresh_settings(fixtures_dir=fx_bad), "--check"],
                "does not match the campaign definition")

    fx_missing = os.path.join(SANDBOX, "fixtures-missing")
    shutil.copytree(base["fixtures_dir"], fx_missing)
    os.remove(os.path.join(fx_missing, "noise_shaper_learn.xml"))
    expect_stop("fixture file missing",
                ["--settings", fresh_settings(fixtures_dir=fx_missing), "--check"],
                "fixture not found")

    # ---- D. output safety
    existing = os.path.join(SANDBOX, "campaign3-exists.csv")
    io.open(existing, "w", encoding="utf-8").write("sentinel\n")
    expect_stop("existing campaign-3 CSV",
                ["--settings", fresh_settings(out_csv=existing), "--check"],
                "already exists")
    kept = io.open(existing, encoding="utf-8").read().strip()
    record("existing CSV not modified", kept == "sentinel", kept)

    # a file where a directory must go
    blocker = os.path.join(SANDBOX, "blocker")
    io.open(blocker, "w", encoding="utf-8").write("x")
    expect_stop("work dir cannot be created",
                ["--settings", fresh_settings(work_dir=os.path.join(blocker, "raw"),
                                              appdata_dir=os.path.join(blocker, "appdata"),
                                              log_file=os.path.join(blocker, "raw", "log.txt"),
                                              out_csv=os.path.join(SANDBOX, "ok-out.csv")),
                 "--check"], "cannot create")

    # an output directory that does not exist yet must be created, not crash
    newdir = os.path.join(SANDBOX, "fresh-out", "nested")
    p = fresh_settings(out_csv=os.path.join(newdir, "c3.csv"),
                       log_file=os.path.join(newdir, "cli.log"),
                       work_dir=os.path.join(SANDBOX, "work-fresh"),
                       appdata_dir=os.path.join(SANDBOX, "appdata-fresh"))
    rc, out, err = run(["--settings", p, "--check"])
    record("a missing output directory is created", rc == 0 and os.path.isdir(newdir),
           "rc=%d exists=%s" % (rc, os.path.isdir(newdir)))

    # an output path whose parent is a file is an input error, not a traceback
    p = fresh_settings(out_csv=os.path.join(blocker, "c3.csv"))
    expect_stop("output parent is a file", ["--settings", p, "--check"],
                "cannot create")
    # expect_stop already checked this run's own output for a traceback; this
    # case states it explicitly so the intent is visible
    rc, out, err = run(["--settings", p, "--check"])
    record("no traceback on an unusable output path",
           rc == 2 and "Traceback" not in (out + err), "rc=%d" % rc)

    # ---- E. judge inputs
    expect_stop("missing reference CSV",
                ["--settings", fresh_settings(reference_csv=os.path.join(SANDBOX, "no-ref.csv")),
                 "--check"], "reference CSV not found")

    # ---- F. CLI shape
    rc, out, err = run(["--settings", SETTINGS])
    record("no mode given is a usage error", rc == 2, "rc=%d" % rc)
    rc, out, err = run(["--settings", SETTINGS, "--check", "--run"])
    record("two modes at once is a usage error", rc == 2, "rc=%d" % rc)

    # ---- G. the CSV formatter must not turn a positive timing into zero
    # The invariant is float(_fmt_ms(v)) > 0 for every finite v > 0; a fixed
    # "%.3f" broke it for 0.0001 ms, and validate_csv then rejected the row.
    record("_fmt_ms writes zero as 0.0", campaign3._fmt_ms(0.0) == "0.0",
           campaign3._fmt_ms(0.0))
    for value in (0.0001, 0.0004, 0.0005, 0.001, 0.0499, 0.05, 0.1):
        text = campaign3._fmt_ms(value)
        record("_fmt_ms keeps %r positive" % value, float(text) > 0.0, text)
    for bad in (float("nan"), float("inf"), -0.1, -1e-9):
        try:
            campaign3._fmt_ms(bad)
            ok, detail = False, "no error raised"
        except campaign3.SettingsError as exc:
            ok, detail = True, str(exc)[:50]
        record("_fmt_ms refuses %r" % bad, ok, detail)

    # ---- report
    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
