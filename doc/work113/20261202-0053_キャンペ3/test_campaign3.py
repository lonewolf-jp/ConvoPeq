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


def _fmt_rejects(fn, values):
    for value in values:
        try:
            fn(value)
        except campaign3.SettingsError:
            continue
        except Exception:
            return False
        return False
    return True


def campaign3_instrument_header():
    """The C++ header text instrument_c3.py writes, without importing it."""
    import importlib.util
    path = os.path.join(HERE, "instrument_c3.py")
    spec = importlib.util.spec_from_file_location("instrument_c3_for_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HEADER


def campaign3_instrument_sources():
    """Every target file and anchor the instrumentation touches, as text."""
    import importlib.util
    path = os.path.join(HERE, "instrument_c3.py")
    spec = importlib.util.spec_from_file_location("instrument_c3_for_test2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parts = [module.HEADER]
    for edit in module.anchors(module.load_original()):
        parts.append(edit[2])
        parts.append(edit[3])
    return "\n".join(parts)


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
    expect_stop("dry run reports a missing binary as input, not a traceback",
                ["--settings", fresh_settings(exe=os.path.join(SANDBOX, "no-such.exe")),
                 "--dry-run"], "measurement binary not found")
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

    # --check is read-only: a missing output directory must not be created
    newdir = os.path.join(SANDBOX, "fresh-out", "nested")
    fresh_work = os.path.join(SANDBOX, "work-fresh")
    fresh_app = os.path.join(SANDBOX, "appdata-fresh")
    p = fresh_settings(out_csv=os.path.join(newdir, "c3.csv"),
                       log_file=os.path.join(newdir, "cli.log"),
                       work_dir=fresh_work,
                       appdata_dir=fresh_app)
    rc, out, err = run(["--settings", p, "--check"])
    record("--check does not create the output directory",
           rc == 0 and not os.path.exists(newdir)
           and not os.path.exists(fresh_work) and not os.path.exists(fresh_app),
           "rc=%d out=%s work=%s app=%s"
           % (rc, os.path.exists(newdir), os.path.exists(fresh_work),
              os.path.exists(fresh_app)))
    rc, out, err = run(["--settings", p, "--dry-run"])
    record("--dry-run does not create the output directory",
           rc == 0 and not os.path.exists(newdir)
           and not os.path.exists(fresh_work) and not os.path.exists(fresh_app),
           "rc=%d out=%s work=%s app=%s"
           % (rc, os.path.exists(newdir), os.path.exists(fresh_work),
              os.path.exists(fresh_app)))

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

    # ---- G. trace parsing: the CPU column is part of the contract
    tags = ["app_init_start", "app_init_end", "s2_begin", "noise_begin",
            "noise_end", "close_begin", "close_end", "file_begin", "file_end",
            "parse_begin", "parse_end", "init_begin", "init_end", "prep_begin",
            "prep_end", "channel_begin", "channel_end", "restore_begin",
            "restore_end", "s2_end", "shutdown_start", "shutdown_end",
            "s4_begin", "s4_end"]
    good_trace = "\n".join("%s %d %d" % (tag, 1000 + i * 100, 0)
                           for i, tag in enumerate(tags)) + "\n"

    def trace_case(name, text, needle=None, cpu_tag=None, cpu_value=None):
        path = os.path.join(SANDBOX, "trace-" + name + ".txt")
        io.open(path, "w", encoding="utf-8", newline="\n").write(text)
        try:
            marks, cpu = campaign3.parse_trace(path)
        except campaign3.MeasurementError as exc:
            record(name, needle is not None and needle in str(exc), str(exc)[:70])
        else:
            if cpu_tag is not None:
                record(name, cpu.get(cpu_tag) == cpu_value,
                       "%s=%r" % (cpu_tag, cpu.get(cpu_tag)))
            else:
                record(name, needle is None, "accepted %d marks" % len(marks))

    trace_case("a normal trace parses", good_trace,
               cpu_tag="s2_begin", cpu_value=0)
    trace_case("a missing CPU column is rejected",
               "s2_begin 100\n", "expected 3")
    trace_case("a non-numeric CPU value is rejected",
               "s2_begin 100 abc\n", "not numeric")
    trace_case("the -1 CPU sentinel parses",
               "s2_begin 100 -1\n", cpu_tag="s2_begin", cpu_value=-1)
    trace_case("a duplicate mark is rejected",
               "s2_begin 100 0\ns2_begin 200 0\n", "repeats")
    path = os.path.join(SANDBOX, "trace-missing.txt")
    io.open(path, "w", encoding="utf-8", newline="\n").write(
        "app_init_start 100 0\napp_init_end 200 0\n")
    marks, _ = campaign3.parse_trace(path)
    absent = campaign3.missing_marks(marks)
    record("a missing required mark is reported",
           "s2_begin" in absent and "s4_end" in absent, str(absent[:6]))

    # ---- H. the required fixture set is defined, not inferred from the file
    base_fixtures = dict(base["fixtures"])
    partial = dict(base_fixtures)
    del partial["learned_state.xml"]
    expect_stop("a missing required fixture is rejected",
                ["--settings", fresh_settings(fixtures=partial), "--check"],
                "missing required file")
    extra = dict(base_fixtures)
    extra["unknown.xml"] = "0123456789abcdef"
    expect_stop("an unknown fixture is rejected",
                ["--settings", fresh_settings(fixtures=extra), "--check"],
                "unknown fixture")

    # ---- I. QPC and exclusive publication
    qpc = campaign3._qpc_per_ms()
    record("QPC ticks per ms is a positive finite number",
           isinstance(qpc, float) and qpc > 0.0, repr(qpc))
    tmp = os.path.join(SANDBOX, "publish.tmp")
    out = os.path.join(SANDBOX, "publish.csv")
    io.open(tmp, "w", encoding="utf-8").write("new")
    io.open(out, "w", encoding="utf-8").write("existing")
    try:
        campaign3._publish_exclusive(tmp, out)
        record("publishing refuses to overwrite an existing CSV", False, "overwrote")
    except campaign3.SettingsError as exc:
        record("publishing refuses to overwrite an existing CSV",
               "appeared while" in str(exc) and io.open(out).read() == "existing",
               str(exc)[:70])
    record("a refused publish leaves the temporary rows in place",
           os.path.exists(tmp) and io.open(tmp).read() == "new", "")

    # ---- A-02: the wall-time producer and validator share one contract
    record("A-02 wall_s of exactly 0 is refused",
           not campaign3.wall_seconds_acceptable(0.0, 120))
    record("A-02 a negative wall_s is refused",
           not campaign3.wall_seconds_acceptable(-0.001, 120))
    record("A-02 a sub-10 ms wall_s is accepted",
           campaign3.wall_seconds_acceptable(0.0049, 120)
           and campaign3.wall_seconds_acceptable(0.0051, 120))
    record("A-02 NaN and infinities are refused",
           not campaign3.wall_seconds_acceptable(float("nan"), 120)
           and not campaign3.wall_seconds_acceptable(float("inf"), 120)
           and not campaign3.wall_seconds_acceptable(float("-inf"), 120))
    record("A-02 the bound is timeout + 60 s",
           campaign3.wall_seconds_acceptable(180.0, 120)
           and not campaign3.wall_seconds_acceptable(180.001, 120)
           and campaign3.wall_upper_bound(120) == 180.0)
    record("A-02 the bound follows a changed timeout",
           campaign3.wall_seconds_acceptable(65.0, 5)
           and not campaign3.wall_seconds_acceptable(66.0, 5))

    record("A-02 a 4 ms wall time keeps three decimals",
           campaign3.fmt_wall_s(0.004) == "0.004", campaign3.fmt_wall_s(0.004))
    record("A-02 a 5 ms wall time stays positive",
           float(campaign3.fmt_wall_s(0.005)) > 0.0, campaign3.fmt_wall_s(0.005))
    record("A-02 wall formatting refuses NaN and negatives",
           _fmt_rejects(campaign3.fmt_wall_s, (float("nan"), -0.1)))

    # a produced row must pass the validator: the exact self-contradiction the
    # audit described (a positive wall_s rounded to 0.00 and then rejected)
    tiny_row_path = os.path.join(SANDBOX, "a02-tiny.csv")
    fx_map = base["fixtures"]
    fx_line = ";".join("%s=%s" % (k, fx_map[k]) for k in sorted(fx_map))
    rows = [",".join(campaign3.COLUMNS)]
    for pos, idx in enumerate(campaign3.SQUARE[campaign3.ROW_ORDER[0]], 1):
        cond = campaign3.CONDITIONS[idx]
        tiny = {c: "0" for c in campaign3.COLUMNS}
        tiny.update({"round": "1", "pos": str(pos), "cond": cond,
                     "S1": "1.0", "S2": "1.0", "S3": "1.0", "S4": "1.0",
                     "S2_noise": "0.1", "S2_close": "0.0", "S2_file": "0.001",
                     "S2_parse": "0.001", "S2_init": "0.1", "S2_prep": "0.1",
                     "S2_channel": "0.0", "S2_restore": "0.1",
                     "S2_final_rebuild": "0.1", "S2_cpu": "0.0",
                     "init_cpu": "0.0",
                     "nsl": "278394" if cond in ("E2", "E3") else "0",
                     "ls": "850" if cond in ("E1", "E3") else "0",
                     "ds_sha": fx_map["device_settings.xml"],
                     "run_id": base["campaign_id"], "exe_sha": "a" * 16,
                     "fixtures_sha": fx_line,
                     "wall_s": campaign3.fmt_wall_s(0.004)})
        tiny["nsl_sha"] = fx_map["noise_shaper_learn.xml"] if cond in ("E2", "E3") else ""
        tiny["ls_sha"] = fx_map["learned_state.xml"] if cond in ("E1", "E3") else ""
        rows.append(",".join(tiny[c] for c in campaign3.COLUMNS))
    io.open(tiny_row_path, "w", encoding="utf-8", newline="\n").write(
        "\n".join(rows) + "\n")
    try:
        campaign3.validate_csv(tiny_row_path, 1, base["fixtures"], 120)
        record("A-02 a 4 ms produced row passes validate_csv", True, "accepted")
    except campaign3.SettingsError as exc:
        record("A-02 a 4 ms produced row passes validate_csv", False,
               str(exc)[:90])
    # the same rows with 70 s wall time exceed a 5 s timeout + 60 s grace
    slow_path = os.path.join(SANDBOX, "a02-slow.csv")
    slow_rows = [rows[0]]
    for line in rows[1:]:
        parts = line.split(",")
        parts[campaign3.COLUMNS.index("wall_s")] = "70.000"
        slow_rows.append(",".join(parts))
    io.open(slow_path, "w", encoding="utf-8", newline="\n").write(
        "\n".join(slow_rows) + "\n")
    try:
        campaign3.validate_csv(slow_path, 1, base["fixtures"], 120)
        record("A-02 validate_csv accepts wall_s inside timeout + 60", True,
               "70 s under a 120 s timeout")
    except campaign3.SettingsError as exc:
        record("A-02 validate_csv accepts wall_s inside timeout + 60", False,
               str(exc)[:80])
    try:
        campaign3.validate_csv(slow_path, 1, base["fixtures"], 5)
        record("A-02 validate_csv rejects wall_s above the bound", False,
               "accepted 70 s with a 5 s timeout")
    except campaign3.SettingsError as exc:
        record("A-02 validate_csv rejects wall_s above the bound",
               "outside" in str(exc), str(exc)[:90])

    # ---- A-05: mark/dump threading contract and slot publication
    # The header is generated text, so it is taken from instrument_c3.py and
    # checked here; compiling it needs a C++ toolchain, which the test suite
    # does not require. The invariants checked are the ones the audit named:
    # a slot is filled before the published counter moves, dump() reads only
    # published slots, and no lock is introduced.
    import re as _re
    header = campaign3_instrument_header()
    record("A-05 the header states the message-thread contract",
           "message thread" in header and "D-02" in header, "")
    record("A-05 the slot is filled before it is published",
           header.index("slot.tag = tag") < header.index("published().store")
           and "std::memory_order_release" in header, "")
    record("A-05 dump reads only published slots",
           "published().load (std::memory_order_acquire)" in header
           and "i < n && i < 256" in header, "")
    record("A-05 mark does not allocate, lock or wait",
           not _re.search(r"\b(malloc|std::mutex|lock_guard|Sleep)\s*\(",
                          header), "")
    sources = campaign3_instrument_sources()
    record("A-05 no anchor places a mark in processBlock",
           "processBlock" not in sources, "")

    # ---- report
    failures = [r for r in results if not r[1]]    # ---- report
    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
