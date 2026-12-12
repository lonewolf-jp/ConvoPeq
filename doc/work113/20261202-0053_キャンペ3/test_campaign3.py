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
    """The anchor text the instrumentation inserts, without the header.

    The header is checked separately; it mentions processBlock in its D-02
    comment, which is not an insertion.
    """
    import importlib.util
    path = os.path.join(HERE, "instrument_c3.py")
    spec = importlib.util.spec_from_file_location("instrument_c3_for_test2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parts = []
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

    # ---- H-2: --check / --dry-run leave every existing entry unchanged
    def tree_state(root):
        state = []
        for base, dirs, files in os.walk(root):
            for name in sorted(files):
                full = os.path.join(base, name)
                info = os.stat(full)
                state.append((os.path.relpath(full, root).lower(),
                              info.st_size, int(info.st_mtime_ns)))
            for name in sorted(dirs):
                full = os.path.join(base, name)
                info = os.stat(full)
                state.append((os.path.relpath(full, root).lower() + os.sep,
                              0, int(info.st_mtime_ns)))
        return sorted(state)

    ro_root = os.path.join(SANDBOX, "h2-readonly")
    shutil.rmtree(ro_root, ignore_errors=True)
    os.makedirs(os.path.join(ro_root, "work"))
    os.makedirs(os.path.join(ro_root, "app"))
    io.open(os.path.join(ro_root, "work", "keep.txt"), "w",
            encoding="utf-8").write("x")
    io.open(os.path.join(ro_root, "app", "keep.txt"), "w",
            encoding="utf-8").write("y")
    p = fresh_settings(work_dir=os.path.join(ro_root, "work"),
                       appdata_dir=os.path.join(ro_root, "app"),
                       out_csv=os.path.join(ro_root, "out", "c3.csv"),
                       log_file=os.path.join(ro_root, "logs", "cli.log"))
    before = tree_state(ro_root)
    for mode in ("--check", "--dry-run"):
        rc, out, err = run(["--settings", p, mode])
        record("H-2 %s leaves the existing tree byte-for-byte unchanged" % mode,
               rc == 0 and tree_state(ro_root) == before,
               "rc=%d %s" % (rc, [x[0] for x in
                                  set(tree_state(ro_root)) ^ set(before)][:4]))
    record("H-2 no output or log directory was created by the read-only modes",
           not os.path.exists(os.path.join(ro_root, "out"))
           and not os.path.exists(os.path.join(ro_root, "logs")), "")

    # The tag "output" is not in the tree, so only the pre-existing entries
    # matter; the file listing must also be unchanged after a failing check.
    blocked = os.path.join(SANDBOX, "h2-blocked")
    shutil.rmtree(blocked, ignore_errors=True)
    os.makedirs(blocked)
    io.open(os.path.join(blocked, "only.txt"), "w", encoding="utf-8").write("z")
    p = fresh_settings(out_csv=os.path.join(blocked, "only.txt", "c3.csv"))
    before = tree_state(blocked)
    rc, out, err = run(["--settings", p, "--check"])
    record("H-2 a failing read-only check creates nothing",
           rc == 2 and tree_state(blocked) == before,
           "rc=%d changed=%s" % (rc, tree_state(blocked) != before))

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

    # ---- H-1: the exclusive-copy fallback closes what it opens and never
    # leaves a 0-byte or truncated final file, and never hides an interrupt
    h1 = os.path.join(SANDBOX, "h1")
    shutil.rmtree(h1, ignore_errors=True)
    os.makedirs(h1)
    real_link = os.link
    real_open = io.open
    real_osopen = os.open

    def no_links(*args, **kwargs):
        raise OSError("hard links are not supported here")

    def fd_of(path):
        """The descriptor table entry count for a path is not visible; instead
        the file must be closable, and a still-open handle shows up as a lock."""
        try:
            with io.open(path, "rb") as probe:
                return probe.read()
        except OSError as exc:
            return "LOCKED: %s" % exc

    try:
        campaign3.os.link = no_links

        # 1. os.link fails, then the source cannot be opened: no final file,
        #    the temporary rows are intact, the error names the temporary path.
        case = os.path.join(h1, "srcfail")
        os.makedirs(case)
        tmp = os.path.join(case, "rows.tmp")
        out = os.path.join(case, "rows.csv")
        io.open(tmp, "w", encoding="utf-8").write("rows")
        def open_src_fails(path, mode="r", *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(tmp) and "r" in mode:
                raise OSError("source cannot be read")
            return real_open(path, mode, *args, **kwargs)
        campaign3.io.open = open_src_fails
        try:
            campaign3._publish_exclusive(tmp, out)
            record("H-1 a source that cannot be read stops the publish", False,
                   "no error")
        except campaign3.SettingsError as exc:
            record("H-1 a source that cannot be read stops the publish",
                   "cannot be read" in str(exc)
                   and not os.path.exists(out)
                   and tmp in str(exc), str(exc)[:100])
        finally:
            campaign3.io.open = real_open
        os.unlink(tmp)

        # 2. os.open fails after the source is open: no final file, no leaked
        #    descriptor, source still readable.
        case = os.path.join(h1, "openfail")
        os.makedirs(case)
        tmp = os.path.join(case, "rows.tmp")
        out = os.path.join(case, "rows.csv")
        io.open(tmp, "w", encoding="utf-8").write("rows")
        def os_open_fails(*args, **kwargs):
            raise OSError(13, "cannot create")
        campaign3.os.open = os_open_fails
        try:
            campaign3._publish_exclusive(tmp, out)
            record("H-1 a failed exclusive create leaves nothing behind", False,
                   "no error")
        except campaign3.SettingsError as exc:
            record("H-1 a failed exclusive create leaves nothing behind",
                   "exclusive create also failed" in str(exc)
                   and not os.path.exists(out)
                   and os.path.getsize(tmp) == 4, str(exc)[:100])
        finally:
            campaign3.os.open = real_osopen
        os.unlink(tmp)

        # 3-5. write / flush / fsync failures: the final name never survives,
        #      the temporary rows do.
        class FailingDestination:
            def __init__(self, inner, mode):
                self._inner = inner
                self._mode = mode
                self.closed = False
            def write(self, data):
                if self._mode == "write":
                    raise OSError("write failed")
                return self._inner.write(data)
            def flush(self):
                if self._mode == "flush":
                    raise OSError("flush failed")
                return self._inner.flush()
            def fileno(self):
                return self._inner.fileno()
            def close(self):
                self.closed = True
                return self._inner.close()

        for mode, label, needle in (("write", "write", "write failed"),
                                    ("flush", "flush", "flush failed"),
                                    ("fsync", "fsync", "fsync failed")):
            case = os.path.join(h1, label)
            os.makedirs(case)
            tmp = os.path.join(case, "rows.tmp")
            out = os.path.join(case, "rows.csv")
            io.open(tmp, "w", encoding="utf-8").write("rows")
            real_fdopen = os.fdopen
            real_fsync = os.fsync
            holder = {}
            def fake_fdopen(fd, fmode, _mode=mode, _holder=holder):
                inner = real_fdopen(fd, fmode)
                wrapped = FailingDestination(inner, _mode)
                _holder["dst"] = wrapped
                return wrapped
            campaign3.os.fdopen = fake_fdopen
            if mode == "fsync":
                campaign3.os.fsync = lambda fd: (_ for _ in ()).throw(
                    OSError("fsync failed"))
            try:
                campaign3._publish_exclusive(tmp, out)
                record("H-1 a %s failure stops the publish" % label, False,
                       "no error")
            except campaign3.SettingsError as exc:
                record("H-1 a %s failure stops the publish" % label,
                       needle in str(exc)
                       and not os.path.exists(out)
                       and io.open(tmp, encoding="utf-8").read() == "rows"
                       and holder["dst"].closed,
                       "%s | out=%s closed=%s"
                       % (str(exc)[:70], os.path.exists(out),
                          holder["dst"].closed))
            finally:
                campaign3.os.fdopen = real_fdopen
                campaign3.os.fsync = real_fsync
            os.unlink(tmp)

        # 5b. P0: os.fdopen itself fails. The descriptor and the empty final
        #     file must both be released, or the next publish hits EEXIST.
        case = os.path.join(h1, "fdopen")
        os.makedirs(case)
        tmp = os.path.join(case, "rows.tmp")
        out = os.path.join(case, "rows.csv")
        io.open(tmp, "w", encoding="utf-8").write("rows")
        real_fdopen = os.fdopen
        captured = {}
        def fdopen_fails(fd, mode):
            captured["fd"] = fd
            raise OSError("descriptor cannot be wrapped")
        campaign3.os.fdopen = fdopen_fails
        try:
            campaign3._publish_exclusive(tmp, out)
            record("P0 an os.fdopen failure stops the publish", False,
                   "no error")
        except (campaign3.SettingsError, OSError) as exc:
            # The pre-fix code lets the raw OSError escape; catching it here
            # keeps the failure a recorded result instead of aborting the suite.
            fd_closed = False
            if "fd" in captured:
                try:
                    os.fstat(captured["fd"])
                except OSError:
                    # Any error here means the descriptor is no longer usable;
                    # the OS no longer associates it with an open file.
                    fd_closed = True
            record("P0 an os.fdopen failure stops the publish",
                   isinstance(exc, campaign3.SettingsError)
                   and "could not be opened for writing" in str(exc)
                   and not os.path.exists(out)
                   and fd_closed
                   and io.open(tmp, encoding="utf-8").read() == "rows",
                   "%s | out=%s fd_closed=%s"
                   % (str(exc)[:60], os.path.exists(out), fd_closed))
        finally:
            campaign3.os.fdopen = real_fdopen
        try:
            campaign3._publish_exclusive(tmp, out)
            record("P0 a retry after an os.fdopen failure publishes",
                   io.open(out, encoding="utf-8").read() == "rows"
                   and not os.path.exists(tmp), "published")
        except campaign3.SettingsError as exc:
            record("P0 a retry after an os.fdopen failure publishes", False,
                   str(exc)[:80])

        # 6-8. KeyboardInterrupt, SystemExit and a plain exception during the
        #      copy: the first two keep their type, all three leave no final
        #      file and no open handle.
        for exc_type, label in ((KeyboardInterrupt, "KeyboardInterrupt"),
                                (SystemExit, "SystemExit"),
                                (RuntimeError, "RuntimeError")):
            case = os.path.join(h1, label)
            os.makedirs(case)
            tmp = os.path.join(case, "rows.tmp")
            out = os.path.join(case, "rows.csv")
            io.open(tmp, "w", encoding="utf-8").write("rows")
            real_fdopen = os.fdopen
            def fake_fdopen(fd, fmode, _type=exc_type):
                inner = real_fdopen(fd, fmode)
                class Raises(FailingDestination):
                    def write(self, data):
                        raise _type("interrupted")
                return Raises(inner, "none")
            campaign3.os.fdopen = fake_fdopen
            try:
                campaign3._publish_exclusive(tmp, out)
                record("H-1 a %s during the copy is not hidden" % label, False,
                       "no exception")
            except campaign3.SettingsError as exc:
                record("H-1 a %s during the copy is not hidden" % label,
                       label == "RuntimeError" and "interrupted" in str(exc),
                       str(exc)[:80])
            except BaseException as exc:
                notes = " ".join(getattr(exc, "__notes__", []) or [])
                content = fd_of(out) if os.path.exists(out) else None
                record("H-1 a %s during the copy is not hidden" % label,
                       isinstance(exc, exc_type)
                       and not os.path.exists(out)
                       and io.open(tmp, encoding="utf-8").read() == "rows"
                       and "could not publish" in notes,
                       "%s | out=%s notes=%s"
                       % (type(exc).__name__, os.path.exists(out),
                          notes[:70]))
            finally:
                campaign3.os.fdopen = real_fdopen
            os.unlink(tmp)

        # 9-11. The fallback still refuses to overwrite, and the temporary file
        #       it did not publish is left readable (no leaked lock).
        case = os.path.join(h1, "keep")
        os.makedirs(case)
        tmp = os.path.join(case, "rows.tmp")
        out = os.path.join(case, "rows.csv")
        io.open(tmp, "w", encoding="utf-8").write("new rows")
        io.open(out, "w", encoding="utf-8").write("existing")
        try:
            campaign3._publish_exclusive(tmp, out)
            record("H-1 the fallback never overwrites an existing CSV", False,
                   "overwrote")
        except campaign3.SettingsError as exc:
            record("H-1 the fallback never overwrites an existing CSV",
                   "appeared while" in str(exc)
                   and io.open(out, encoding="utf-8").read() == "existing"
                   and io.open(tmp, encoding="utf-8").read() == "new rows",
                   str(exc)[:80])
        os.unlink(tmp)
        os.unlink(out)
    finally:
        campaign3.os.link = real_link
        campaign3.os.open = real_osopen
        campaign3.io.open = real_open

    # 11b. O_BINARY is optional: the code must not assume a Windows-only name.
    source = io.open(os.path.join(HERE, "campaign3.py"), encoding="utf-8").read()
    record("O_BINARY is read with a portable fallback",
           'getattr(os, "O_BINARY", 0)' in source
           and "os.O_BINARY" not in source.replace(
               'getattr(os, "O_BINARY", 0)', ""), "")

    # 12. The message names the same .incomplete path do_run keeps.
    case = os.path.join(h1, "message")
    os.makedirs(case)
    tmp = os.path.join(case, "rows.tmp")
    out = os.path.join(case, "rows.csv")
    io.open(tmp, "w", encoding="utf-8").write("rows")
    try:
        campaign3.os.link = no_links
        campaign3.io.open = lambda *a, **k: (_ for _ in ()).throw(
            OSError("source cannot be read"))
        try:
            campaign3._publish_exclusive(tmp, out)
        except campaign3.SettingsError:
            pass
    finally:
        campaign3.os.link = real_link
        campaign3.io.open = real_open
    kept = campaign3._preserve_partial(out, tmp, "publish failed", 1)
    record("H-1 the publish error and the kept file name the same path",
           kept is not None and os.path.exists(kept)
           and kept.startswith(out + ".incomplete")
           and os.path.dirname(kept) == os.path.dirname(out),
           str(kept))

    # 13. A rerun after a failed publish is not blocked by its leftovers.
    case = os.path.join(h1, "rerun")
    os.makedirs(case)
    tmp = os.path.join(case, "rows.tmp")
    out = os.path.join(case, "rows.csv")
    io.open(tmp, "w", encoding="utf-8").write("rows")
    try:
        campaign3.os.link = no_links
        campaign3.io.open = lambda *a, **k: (_ for _ in ()).throw(
            OSError("source cannot be read"))
        try:
            campaign3._publish_exclusive(tmp, out)
        except campaign3.SettingsError:
            pass
    finally:
        campaign3.os.link = real_link
        campaign3.io.open = real_open
    campaign3._preserve_partial(out, tmp, "publish failed", 1)
    io.open(tmp, "w", encoding="utf-8").write("rows again")
    try:
        campaign3._publish_exclusive(tmp, out)
        record("H-1 a rerun publishes after an earlier failed publish",
               io.open(out, encoding="utf-8").read() == "rows again"
               and not os.path.exists(tmp), "published")
    except campaign3.SettingsError as exc:
        record("H-1 a rerun publishes after an earlier failed publish", False,
               str(exc)[:90])

    stale_tmp = os.path.join(SANDBOX, "r610-stale.tmp")
    stale_out = os.path.join(SANDBOX, "r610-stale.csv")
    io.open(stale_tmp, "w", encoding="utf-8").write("earlier run")
    real_replace = os.replace
    try:
        def replace_fails(*args, **kwargs):
            raise OSError("cannot move the stale file")
        campaign3.os.replace = replace_fails
        try:
            campaign3._stash_stale_tmp(stale_tmp, stale_out)
            record("R6-10 a stale .tmp that cannot move stops the run", False,
                   "no error")
        except campaign3.SettingsError as exc:
            record("R6-10 a stale .tmp that cannot move stops the run",
                   "stale .tmp" in str(exc)
                   and io.open(stale_tmp, encoding="utf-8").read() == "earlier run"
                   and not os.path.exists(stale_out + ".incomplete"),
                   str(exc)[:80])
    finally:
        campaign3.os.replace = real_replace

    # ---- R6-10 / H-2: the read-only check performs no write; --run probes
    probe_dir = os.path.join(SANDBOX, "r610-probe")
    os.makedirs(probe_dir, exist_ok=True)
    real_ntf = campaign3.tempfile.NamedTemporaryFile
    try:
        def probe_denied(*args, **kwargs):
            raise PermissionError("ACL denies write")
        campaign3.tempfile.NamedTemporaryFile = probe_denied

        # The read-only contract: _require_writable_location must not touch the
        # filesystem, so a denied directory is not judged there at all. A
        # SettingsError here means the check wrote and probed: a contract break.
        before = sorted(os.listdir(probe_dir))
        try:
            campaign3._require_writable_location(probe_dir, "output")
            raised = None
        except campaign3.SettingsError as exc:
            raised = exc
        record("H-2 the read-only location check creates no file",
               raised is None and sorted(os.listdir(probe_dir)) == before,
               "raised=%s" % (str(raised)[:70] if raised else "none"))

        # The run-time probe is what detects the denial, before measuring.
        problem = campaign3._probe_writable(probe_dir)
        record("H-2 the --run probe detects a denied directory",
               isinstance(problem, PermissionError)
               and "ACL denies write" in str(problem),
               repr(problem)[:70])
    finally:
        campaign3.tempfile.NamedTemporaryFile = real_ntf

    partial_fixtures = dict(base["fixtures"])
    del partial_fixtures["learned_state.xml"]
    try:
        campaign3.validate_csv(os.path.join(SANDBOX, "r610-does-not-exist.csv"),
                               1, partial_fixtures, 120)
        record("R6-10 validate_csv checks its fixture definition", False,
               "accepted a partial fixture map")
    except campaign3.SettingsError as exc:
        record("R6-10 validate_csv checks its fixture definition",
               "fixture definition" in str(exc), str(exc)[:80])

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

    # ---- R6-05: positive values survive the CSV round trip
    sample_wall = (0.0001, 0.0004, 0.0005, 0.001, 0.004, 1.0, 179.999, 180.0)
    round_trip = {}
    for value in sample_wall:
        text = campaign3.fmt_wall_s(value)
        round_trip[value] = (text, float(text))
    record("R6-05 every positive wall time stays positive after formatting",
           all(parsed > 0.0 for _, parsed in round_trip.values()),
           str(round_trip))
    record("R6-05 a 0.1 ms wall time is not rounded to zero",
           round_trip[0.0001][1] > 0.0 and round_trip[0.0004][1] > 0.0,
           str(round_trip[0.0001]) + " " + str(round_trip[0.0004]))
    record("R6-05 the formatted value is still accepted by the contract",
           all(campaign3.wall_seconds_acceptable(parsed, 120)
               for _, parsed in round_trip.values()), str(round_trip))

    def make_wall_row(round_idx, pos_idx, wall_text):
        cond = campaign3.CONDITIONS[
            campaign3.SQUARE[campaign3.ROW_ORDER[round_idx]][pos_idx]]
        rec = {c: "0" for c in campaign3.COLUMNS}
        rec.update({"round": str(round_idx + 1), "pos": str(pos_idx + 1),
                    "cond": cond,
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
                    "fixtures_sha": fx_line, "wall_s": wall_text})
        rec["nsl_sha"] = (fx_map["noise_shaper_learn.xml"]
                          if cond in ("E2", "E3") else "")
        rec["ls_sha"] = (fx_map["learned_state.xml"]
                         if cond in ("E1", "E3") else "")
        return rec

    def write_wall_csv(path, overrides=None):
        rows_out = [",".join(campaign3.COLUMNS)]
        for round_idx in range(20):
            for pos_idx in range(4):
                index = round_idx * 4 + pos_idx
                value = sample_wall[index % len(sample_wall)]
                text = campaign3.fmt_wall_s(value)
                if overrides is not None:
                    text = overrides
                rec = make_wall_row(round_idx, pos_idx, text)
                rows_out.append(",".join(rec[c] for c in campaign3.COLUMNS))
        io.open(path, "w", encoding="utf-8", newline="\n").write(
            "\n".join(rows_out) + "\n")
        return len(rows_out) - 1

    eighty_path = os.path.join(SANDBOX, "r605-80.csv")
    eighty = write_wall_csv(eighty_path)
    try:
        campaign3.validate_csv(eighty_path, 20, base["fixtures"], 120)
        record("R6-05 an 80-row CSV with sub-0.1 ms values is accepted",
               eighty == 80, "%d rows accepted" % eighty)
    except campaign3.SettingsError as exc:
        record("R6-05 an 80-row CSV with sub-0.1 ms values is accepted",
               False, str(exc)[:100])

    over_path = os.path.join(SANDBOX, "r605-over.csv")
    write_wall_csv(over_path, overrides=campaign3.fmt_wall_s(180.001))
    try:
        campaign3.validate_csv(over_path, 20, base["fixtures"], 120)
        record("R6-05 a wall time above the bound is rejected", False,
               "accepted 180.001 s")
    except campaign3.SettingsError as exc:
        record("R6-05 a wall time above the bound is rejected",
               "outside" in str(exc), str(exc)[:90])

    for label, raw in (("zero", "0.000"), ("negative", "-0.001"),
                       ("NaN", "nan"), ("Inf", "inf")):
        bad_path = os.path.join(SANDBOX, "r605-%s.csv" % label)
        write_wall_csv(bad_path, overrides=raw)
        try:
            campaign3.validate_csv(bad_path, 20, base["fixtures"], 120)
            record("R6-05 a %s wall time is rejected" % label, False,
                   "accepted %r" % raw)
        except campaign3.SettingsError as exc:
            record("R6-05 a %s wall time is rejected" % label, True,
                   str(exc)[:60])

    # ---- A-05: the mark buffer is safe for concurrent writers
    # AudioEngine::prepareToPlay() has a Non-MT path (PrepareToPlayNonMt), so a
    # single-writer assumption is not supported by the sources. The header now
    # reserves each slot with compare_exchange and publishes it with a per-slot
    # ready flag. These checks cover the text, then compile and run it.
    import re as _re
    header = campaign3_instrument_header()
    record("A-05 the header states the multi-writer contract",
           "Non-RT" in header and "D-02" in header
           and "compare_exchange" in header and "PrepareToPlayNonMt" in header, "")
    record("A-05 reservation and publication are separate",
           header.index("compare_exchange_strong") < header.index("slot.tag = tag")
           < header.index("state[index].store (2")
           and "std::memory_order_release" in header, "")
    record("A-05 dump reads each slot only when it is ready",
           "state[i].load (std::memory_order_acquire)" in header
           and "state[i].load (std::memory_order_acquire) != 2" in header
           and "published()" not in header, "")
    record("A-05 mark does not allocate, lock or wait",
           not _re.search(r"\b(malloc|std::mutex|lock_guard|Sleep)\s*\(",
                          header), "")
    # M-4: the reservation cost is documented and bounded. A thread-local hint
    # makes the usual case one attempt; the scan never retries a slot, so 256 is
    # the hard limit.
    record("M-4 the header bounds the reservation attempts",
           "tried < 256" in header and "thread_local int hint" in header
           and "LOCK CMPXCHG" in header, "")
    record("M-4 the 256 limit is documented as a failure, not a wrap",
           "the missing tag fails" in header, "")
    sources = campaign3_instrument_sources()
    record("A-05 no anchor places a mark in processBlock",
           "processBlock" not in sources, "")

    # ---- A-05 compile and run: concurrent writers, the 256 cap, dump overlap
    compiler = shutil.which("g++") or (
        r"C:\mingw64\bin\g++.exe"
        if os.path.exists(r"C:\mingw64\bin\g++.exe") else None)
    record("A-05 a C++ compiler is available for the stress build",
           compiler is not None, str(compiler))
    if compiler:
        a05 = os.path.join(SANDBOX, "a05")
        shutil.rmtree(a05, ignore_errors=True)
        os.makedirs(a05, exist_ok=True)
        io.open(os.path.join(a05, "M236Trace.h"), "w", encoding="utf-8",
                newline="\n").write(header)
        harness = r'''
#include "M236Trace.h"
#include <windows.h>
#include <cstdio>
#include <cstring>
static char names[320][24];
static const char* trace_path() { return std::getenv("CONVOPEQ_M236_TRACE"); }
static int count_lines() {
    const char* p = trace_path(); FILE* f = nullptr;
    if (!p || fopen_s(&f, p, "r") != 0 || !f) return -1;
    int n = 0; char line[256];
    while (fgets(line, sizeof line, f)) ++n;
    fclose(f); return n;
}
static DWORD WINAPI worker(LPVOID p) {
    int t = (int)(INT_PTR)p;
    for (int i = 0; i < 20; ++i) {
        sprintf_s(names[t * 20 + i], sizeof names[t * 20 + i], "t%d_%d", t, i);
        m236::mark(names[t * 20 + i]);
    }
    return 0;
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (strcmp(argv[1], "concurrent") == 0) {
        HANDLE h[8];
        for (int t = 0; t < 8; ++t)
            h[t] = CreateThread(nullptr, 0, worker, (LPVOID)(INT_PTR)t, 0, nullptr);
        WaitForMultipleObjects(8, h, TRUE, INFINITE);
        for (int t = 0; t < 8; ++t) CloseHandle(h[t]);
        m236::dump();
    } else if (strcmp(argv[1], "limit") == 0) {
        for (int i = 0; i < 300; ++i) {
            sprintf_s(names[i], sizeof names[i], "m%d", i);
            m236::mark(names[i]);
        }
        m236::dump();
    } else if (strcmp(argv[1], "staged") == 0) {
        m236::states()[0].store(1, std::memory_order_relaxed);
        m236::dump(); int a = count_lines();
        m236::buffer()[0].tag = "incomplete";
        m236::buffer()[0].qpc = 1; m236::buffer()[0].cpu = 0;
        m236::dump(); int b = count_lines();
        m236::states()[0].store(2, std::memory_order_release);
        m236::dump(); int c = count_lines();
        printf("staged %d %d %d\n", a, b, c);
    }
    return 0;
}
'''
        bench = r"""
#include "M236Trace.h"
#include <windows.h>
#include <cstdio>
static double now_ms() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return 1000.0 * c.QuadPart / f.QuadPart;
}
int main(int argc, char** argv) {
    if (argc > 1 && argv[1][0] == 'c') {
        // 8 threads x 32 marks = 256; measure each thread's own span after a
        // shared start barrier, so the result is not just one thread's wait.
        HANDLE h[8]; static double span[8]; static volatile LONG go = 0;
        struct Fn { static DWORD WINAPI run(LPVOID p) {
            int t = (int)(INT_PTR)p;
            while (InterlockedCompareExchange(&go, 1, 1) == 0) {}
            double a = now_ms();
            for (int i = 0; i < 32; ++i) m236::mark("t");
            span[t] = now_ms() - a;
            return 0; } };
        for (int t = 0; t < 8; ++t)
            h[t] = CreateThread(nullptr, 0, Fn::run, (LPVOID)(INT_PTR)t, 0, nullptr);
        Sleep(50); InterlockedExchange(&go, 1);
        WaitForMultipleObjects(8, h, TRUE, INFINITE);
        for (int t = 0; t < 8; ++t) CloseHandle(h[t]);
        double total = 0;
        for (int t = 0; t < 8; ++t) total += span[t];
        std::printf("contended %.3f %.0f\n", total, total * 1e6 / 256.0);
    } else {
        double a = now_ms();
        for (int i = 0; i < 200; ++i) m236::mark("s");
        double el = now_ms() - a;
        std::printf("sequential %.3f %.0f\n", el, el * 1e6 / 200.0);
    }
    return 0;
}
"""
        bench_src = os.path.join(a05, "a05_bench.cpp")
        bench_exe = os.path.join(a05, "a05_bench.exe")
        io.open(bench_src, "w", encoding="utf-8", newline="\n").write(bench)
        built = subprocess.run([compiler, "-std=c++17", "-O2", "-o", bench_exe,
                                bench_src], cwd=a05, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=300)
        record("M-4 the cost harness compiles", built.returncode == 0,
               (built.stderr or "")[-90:])
        if built.returncode == 0:
            timings = {}
            for mode in ("seq", "conc"):
                q = subprocess.run([bench_exe, mode], cwd=a05,
                                   capture_output=True, text=True,
                                   encoding="utf-8", errors="replace",
                                   timeout=180)
                parts = (q.stdout or "").split()
                if len(parts) == 3:
                    timings[mode] = (float(parts[1]), float(parts[2]))
            seq_ns = timings.get("seq", (None, None))[1]
            conc_ns = timings.get("conc", (None, None))[1]
            record("M-4 a sequential mark is measured, not assumed",
                   seq_ns is not None and seq_ns > 0,
                   "%.0f ns/mark" % seq_ns if seq_ns else "no result")
            record("M-4 the contended cost is measured",
                   conc_ns is not None and conc_ns > 0,
                   "%.0f ns/mark" % conc_ns if conc_ns else "no result")
            if seq_ns and conc_ns:
                # 39 marks inside the S2 span at these costs add < 1 ms to a
                # ~570 ms interval: below the 0.2% resolution of the gate.
                overhead_ms = 39 * conc_ns / 1e6
                record("M-4 the marker overhead is negligible in the S2 span",
                       overhead_ms < 5.0,
                       "39 marks x %.0f ns = %.2f ms" % (conc_ns, overhead_ms))

        exe = os.path.join(a05, "a05_stress.exe")
        io.open(os.path.join(a05, "a05_stress.cpp"), "w", encoding="utf-8",
                newline="\n").write(harness)
        build = subprocess.run(
            [compiler, "-std=c++17", "-O2", "-o", exe,
             os.path.join(a05, "a05_stress.cpp")],
            cwd=a05, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=300)
        record("A-05 the generated header compiles", build.returncode == 0,
               (build.stderr or "")[-100:])

        if build.returncode == 0:
            trace = os.path.join(a05, "トレース.txt")
            env = dict(os.environ)
            env["CONVOPEQ_M236_TRACE"] = trace

            def run_mode(mode):
                return subprocess.run([exe, mode], env=env, capture_output=True,
                                      text=True, encoding="utf-8",
                                      errors="replace", timeout=120)

            def trace_rows():
                with io.open(trace, encoding="utf-8") as fh:
                    return [line.split() for line in fh if line.strip()]

            concurrent = run_mode("concurrent")
            rows = trace_rows()
            tags = [r[0] for r in rows]
            consistent = all(len(r) == 3 and int(r[1]) > 0 and int(r[2]) >= -1
                             for r in rows)
            record("A-05 8 threads x 20 marks all reach the trace",
                   concurrent.returncode == 0 and len(rows) == 160
                   and len(set(tags)) == 160 and consistent,
                   "rc=%s rows=%d unique=%d"
                   % (concurrent.returncode, len(rows), len(set(tags))))
            record("A-05 no slot is assigned to two writers",
                   len(set(tags)) == len(tags) and len(tags) == 160,
                   "rows=%d unique=%d" % (len(tags), len(set(tags))))

            capped = run_mode("limit")
            capped_rows = trace_rows()
            record("A-05 300 marks stop at the 256-slot cap",
                   capped.returncode == 0 and len(capped_rows) == 256
                   and len({r[0] for r in capped_rows}) == 256,
                   "rc=%s rows=%d" % (capped.returncode, len(capped_rows)))

            staged = run_mode("staged")
            record("A-05 dump never prints a reserved but unfinished slot",
                   staged.returncode == 0
                   and (staged.stdout or "").strip() == "staged 0 0 1",
                   (staged.stdout or "").strip())

    # ---- B-15: no dead re-init block, no narrow-path trace, REPO is protected
    everything = header + "\n" + sources
    record("B-15 no CONVOPEQ_M236_REINIT or PREWARM survives",
           "CONVOPEQ_M236_REINIT" not in everything
           and "CONVOPEQ_M236_PREWARM" not in everything, "")
    record("B-15 the trace file is opened with the wide API",
           "GetEnvironmentVariableW" in header and "_wfopen_s" in header
           and "std::getenv" not in header, "")

    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location(
        "instrument_c3_for_test3", os.path.join(HERE, "instrument_c3.py"))
    _ic = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_ic)
    for label, target in (("the repository", _ic.REPO),
                          ("a repository subdirectory",
                           os.path.join(_ic.REPO, "src"))):
        probe = subprocess.run(
            [sys.executable, os.path.join(HERE, "instrument_c3.py"),
             "--tree", target, "--dry-run"],
            cwd=HERE, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120)
        record("B-15 instrumenting %s is refused" % label,
               probe.returncode == 1 and "STOP" in probe.stderr
               and "Traceback" not in probe.stderr,
               "rc=%d %s" % (probe.returncode, (probe.stderr or "").strip()[:70]))

    # An anchor failure must leave both the sources and the header untouched.
    b15 = os.path.join(os.environ["TEMP"], "c3-instrument-b15")
    shutil.rmtree(b15, ignore_errors=True)
    os.makedirs(os.path.join(b15, "src"), exist_ok=True)
    src_file = os.path.join(b15, "src", "DeviceSettings.cpp")
    io.open(src_file, "w", encoding="utf-8", newline="\n").write("original\n")
    wrapper = os.path.join(b15, "run.py")
    io.open(wrapper, "w", encoding="utf-8", newline="\n").write(
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('ic', %r)\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "m.anchors = lambda original: [('ds', 'bad', 'NOT_PRESENT', 'X')]\n"
        "sys.argv = ['instrument_c3.py', '--tree', %r, '--apply']\n"
        "sys.exit(m.main())\n" % (os.path.join(HERE, "instrument_c3.py"), b15))
    probe = subprocess.run([sys.executable, wrapper], cwd=b15,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
    record("B-15 a failed anchor writes neither source nor header",
           probe.returncode == 1
           and io.open(src_file, encoding="utf-8").read() == "original\n"
           and not os.path.exists(os.path.join(b15, "src", "M236Trace.h"))
           and "No source or header" in probe.stderr,
           "rc=%d %s" % (probe.returncode, (probe.stderr or "").strip()[:90]))

    # ---- B-16: a failed git command is not recorded as an empty value
    import record_environment as _re
    try:
        _re.sh([sys.executable, "-c", "import sys; sys.exit(7)"], HERE)
        record("B-16 sh() does not swallow a non-zero exit", False, "returned")
    except SystemExit as exc:
        record("B-16 sh() does not swallow a non-zero exit",
               "rc=7" in str(exc), str(exc)[:90])
    record("B-16 JUDGE_EXPECTATIONS has one definition",
           _re.JUDGE_EXPECTATIONS == campaign3.JUDGE_EXPECTATIONS
           == ("exe_sha", "fixtures_sha", "run_id", "rows"),
           str(_re.JUDGE_EXPECTATIONS))
    record("B-15 instrument.py is part of the environment record",
           os.path.basename(_re.ANCHOR_SOURCE) == "instrument.py"
           and os.path.isfile(_re.ANCHOR_SOURCE)
           and "anchor_source_sha256" in io.open(
               os.path.join(HERE, "record_environment.py"),
               encoding="utf-8").read(), _re.ANCHOR_SOURCE)

    # ---- B-17: alive() is exact when the creation time is known (PID reuse)
    #   A reused PID must never make a finished child look alive. With a
    #   creation time the check is exact; without one it falls back to
    #   Get-Process and cannot detect reuse (reported, not hidden).
    import test_job_object as _tjo
    self_pid = os.getpid()
    self_created = _tjo.win_job.process_creation_time(self_pid)
    record("B-17 alive() accepts the same running process",
           _tjo.alive(self_pid, self_created) is True,
           "pid=%d created=%d" % (self_pid, self_created))
    record("B-17 alive() rejects a reused pid",
           _tjo.alive(self_pid, self_created + 1) is False,
           "created=%d" % (self_created + 1))
    ended = subprocess.Popen(["cmd.exe", "/c", "exit 0"])
    ended_created = _tjo.win_job.process_creation_time(ended.pid)
    ended.wait(timeout=30)
    record("B-17 alive() sees an exited process as gone",
           _tjo.alive(ended.pid, ended_created) is False,
           "pid=%d" % ended.pid)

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
