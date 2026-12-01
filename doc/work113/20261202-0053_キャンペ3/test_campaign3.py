"""Negative and positive tests for campaign3.py.

Each case breaks one thing on purpose and asserts that the runner stops before
measuring. A case that reports PASS when it should report FAIL is itself a
failure of this test script.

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
RUNNER = os.path.join(HERE, "campaign3.py")
SETTINGS = os.path.join(HERE, "settings.json")
SANDBOX = os.path.join(HERE, "test-sandbox")

results = []


def record(name, expected_rc, actual_rc, output, note=""):
    ok = actual_rc == expected_rc
    results.append((name, ok, expected_rc, actual_rc, output, note))
    return ok


def run(args):
    p = subprocess.run([sys.executable, RUNNER] + args, cwd=HERE,
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def fresh_settings(**overrides):
    with io.open(SETTINGS, encoding="utf-8") as fh:
        s = json.load(fh)
    s.update(overrides)
    path = os.path.join(SANDBOX, "settings-case.json")
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, ensure_ascii=False, indent=1)
    return path


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    # ---- positive control: the real settings must pass --check
    rc, out = run(["--settings", SETTINGS, "--check"])
    record("baseline --check succeeds", 0, rc, out)

    rc, out = run(["--settings", SETTINGS, "--dry-run"])
    record("baseline --dry-run succeeds", 0, rc, out)

    # ---- A. settings file problems
    rc, out = run(["--settings", os.path.join(SANDBOX, "nope.json"), "--check"])
    record("missing settings file -> stop", 2, rc, out)

    p = os.path.join(SANDBOX, "bad.json")
    io.open(p, "w", encoding="utf-8").write("{ not json")
    rc, out = run(["--settings", p, "--check"])
    record("settings not JSON -> stop", 2, rc, out)

    with io.open(SETTINGS, encoding="utf-8") as fh:
        base = json.load(fh)

    for key in ("campaign_id", "exe", "fixtures_dir", "out_csv", "earliest_start",
                "reference_end", "fixtures", "judge_script", "timeout_seconds"):
        s = dict(base); s.pop(key)
        p = os.path.join(SANDBOX, "missing-%s.json" % key)
        io.open(p, "w", encoding="utf-8").write(json.dumps(s, ensure_ascii=False))
        rc, out = run(["--settings", p, "--check"])
        record("missing %s -> stop" % key, 2, rc, out)

    p = fresh_settings(rounds=0)
    rc, out = run(["--settings", p, "--check"])
    record("rounds=0 -> stop", 2, rc, out)

    p = fresh_settings(rounds=99)
    rc, out = run(["--settings", p, "--check"])
    record("rounds too large -> stop", 2, rc, out)

    p = fresh_settings(earliest_start="not a date")
    rc, out = run(["--settings", p, "--check"])
    record("bad earliest_start -> stop", 2, rc, out)

    p = fresh_settings(extra_key="typo")
    rc, out = run(["--settings", p, "--check"])
    record("unknown setting key -> stop", 2, rc, out)

    # ---- B. binary and fixtures
    p = fresh_settings(exe=os.path.join(SANDBOX, "no-such.exe"))
    rc, out = run(["--settings", p, "--check"])
    record("missing binary -> stop", 2, rc, out)

    p = fresh_settings(fixtures_dir=os.path.join(SANDBOX, "no-fixtures"))
    rc, out = run(["--settings", p, "--check"])
    record("missing fixtures dir -> stop", 2, rc, out)

    # copy fixtures, corrupt one, and keep the recorded hash -> must stop
    fx = os.path.join(SANDBOX, "fixtures-ok")
    shutil.copytree(base["fixtures_dir"], fx)
    p = fresh_settings(fixtures_dir=fx)
    rc, out = run(["--settings", p, "--check"])
    record("copied fixtures without corruption -> succeeds", 0, rc, out)

    fx_bad = os.path.join(SANDBOX, "fixtures-bad")
    shutil.copytree(base["fixtures_dir"], fx_bad)
    with io.open(os.path.join(fx_bad, "learned_state.xml"), "a", encoding="utf-8") as fh:
        fh.write("\n<!-- tampered -->\n")
    p = fresh_settings(fixtures_dir=fx_bad)
    rc, out = run(["--settings", p, "--check"])
    record("tampered fixture hash mismatch -> stop", 2, rc, out)

    # a fixture deleted from the set
    fx_missing = os.path.join(SANDBOX, "fixtures-missing")
    shutil.copytree(base["fixtures_dir"], fx_missing)
    os.remove(os.path.join(fx_missing, "noise_shaper_learn.xml"))
    p = fresh_settings(fixtures_dir=fx_missing)
    rc, out = run(["--settings", p, "--check"])
    record("fixture file missing -> stop", 2, rc, out)

    # ---- C. output safety
    existing = os.path.join(SANDBOX, "campaign3-exists.csv")
    io.open(existing, "w", encoding="utf-8").write("sentinel\n")
    p = fresh_settings(out_csv=existing)
    rc, out = run(["--settings", p, "--check"])
    record("existing campaign-3 CSV -> stop", 2, rc, out)
    kept = io.open(existing, encoding="utf-8").read().strip()
    results.append(("existing CSV not modified", kept == "sentinel", "sentinel", kept, "", ""))

    # output directory that cannot be created (a file occupies the path)
    blocker = os.path.join(SANDBOX, "blocker")
    io.open(blocker, "w", encoding="utf-8").write("x")
    p = fresh_settings(work_dir=os.path.join(blocker, "raw"),
                       appdata_dir=os.path.join(blocker, "appdata"),
                       log_file=os.path.join(blocker, "raw", "log.txt"),
                       out_csv=os.path.join(SANDBOX, "ok-out.csv"))
    rc, out = run(["--settings", p, "--check"])
    record("unwritable working dir -> stop", 2, rc, out)

    # ---- D. judge inputs
    p = fresh_settings(reference_csv=os.path.join(SANDBOX, "no-ref.csv"))
    rc, out = run(["--settings", p, "--check"])
    record("missing reference CSV -> stop", 2, rc, out)

    p = fresh_settings(judge_script=os.path.join(SANDBOX, "no-judge.py"))
    rc, out = run(["--settings", p, "--check"])
    record("missing judge script -> stop", 2, rc, out)

    # ---- E. the 48 hour rule
    # the wall clock is before the earliest start: both dates stay consistent
    p = fresh_settings(reference_end="2099-01-01 00:00", earliest_start="2099-01-03 00:00")
    rc, out = run(["--settings", p, "--check"])
    record("48 h not satisfied -> stop", 2, rc, out)

    p = fresh_settings(reference_end="2099-01-01 00:00", earliest_start="2099-01-03 00:00")
    rc, out = run(["--settings", p, "--dry-run"])
    record("dry run also enforces the interval", 2, rc, out)

    # the 48 h rule must hold between reference_end and earliest_start, not be
    # asserted by a hand-entered date
    p = fresh_settings(earliest_start="2026-11-24 04:50")  # only 24 h after
    rc, out = run(["--settings", p, "--check"])
    record("earliest_start under 48 h after reference end -> stop", 2, rc, out)

    p = fresh_settings(reference_end="2026-12-01 00:00")  # after earliest_start
    rc, out = run(["--settings", p, "--check"])
    record("reference end after earliest start -> stop", 2, rc, out)

    p = fresh_settings(reference_end="not a date")
    rc, out = run(["--settings", p, "--check"])
    record("bad reference_end -> stop", 2, rc, out)

    # ---- F. CLI shape
    rc, out = run(["--settings", SETTINGS])
    record("no mode given -> usage error", 2, rc, out)

    rc, out = run(["--settings", SETTINGS, "--check", "--run"])
    record("two modes at once -> usage error", 2, rc, out)

    # ---- report
    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, want, got, out, note in results:
        print("%s  %-46s want=%s got=%s" % ("PASS" if ok else "FAIL", name, want, got))
        if not ok:
            print("      output:", (out or "").strip().replace("\n", " | ")[:300])
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
