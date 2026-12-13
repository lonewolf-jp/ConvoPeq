"""verify_provenance.py: required columns, provenance and value checks.

The old version read S2 and S4 without declaring them, so a CSV that lacked them
raised KeyError instead of an input error. Every column read is now required, and
every rejection is asserted by reason.

Usage:  python test_verify_provenance.py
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
VERIFY = os.path.join(HERE, "verify_provenance.py")
SANDBOX = os.path.join(HERE, "test-verify-sandbox")
COLS = campaign3.COLUMNS
CONDS = campaign3.CONDITIONS
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    return ok


def sha16(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


FIXTURE_MAP = {}


def build_rows(run_id, exe_sha, fx_sha, rounds=20):
    lines = [",".join(COLS)]
    n = 0
    for r in range(rounds):
        order = campaign3.SQUARE[campaign3.ROW_ORDER[r]]
        for pos, idx in enumerate(order, 1):
            cond = CONDS[idx]
            n += 1
            vals = {c: "0" for c in COLS}
            vals.update({
                "round": str(r + 1), "pos": str(pos), "cond": cond,
                "S1": "1700.0", "S2": "%.1f" % (550.0 + n * 0.7),
                "S3": "400.0", "S4": "30.0",
                "S2_noise": "3.9", "S2_close": "0.0", "S2_file": "0.1",
                "S2_parse": "0.4", "S2_init": "500.0", "S2_prep": "50.0",
                "S2_channel": "0.0", "S2_restore": "15.0",
                "S2_final_rebuild": "30.0", "S2_cpu": "300.0", "init_cpu": "280.0",
                "nsl": "0", "nsl_sha": "", "ls": "0", "ls_sha": "",
                "ds_sha": FIXTURE_MAP["device_settings.xml"],
                "run_id": run_id, "exe_sha": exe_sha, "fixtures_sha": fx_sha,
                "wall_s": "2.10",
            })
            if cond in ("E2", "E3"):
                vals["nsl"] = "278394"
                vals["nsl_sha"] = FIXTURE_MAP["noise_shaper_learn.xml"]
            if cond in ("E1", "E3"):
                vals["ls"] = "850"
                vals["ls_sha"] = FIXTURE_MAP["learned_state.xml"]
            lines.append(",".join(vals[c] for c in COLS))
    return lines


def write_csv(name, lines):
    p = os.path.join(SANDBOX, name)
    io.open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return p


def patch(lines, index, column, value):
    lines = list(lines)
    parts = lines[index].split(",")
    parts[COLS.index(column)] = value
    lines[index] = ",".join(parts)
    return lines


def drop_column(lines, column):
    idx = COLS.index(column)
    out = []
    for line in lines:
        parts = line.split(",")
        out.append(",".join(parts[:idx] + parts[idx + 1:]))
    return out


def verify(csv_path, settings=SETTINGS):
    p = subprocess.run([sys.executable, VERIFY, "--csv", csv_path,
                        "--settings", settings],
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=180)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


def expect(name, csv_path, want_rc, needle=None):
    rc, out, err = verify(csv_path)
    ok = rc == want_rc
    detail = "rc=%d" % rc
    if ok and needle is not None:
        combined = out + err
        if needle not in combined:
            ok = False
            detail += " but no %r" % needle
        else:
            detail += " (%s)" % needle
    if not ok:
        detail += " | " + (out + err).strip().replace("\n", " ")[:200]
    return record(name, ok, detail)


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    with io.open(SETTINGS, encoding="utf-8") as fh:
        s = json.load(fh)
    FIXTURE_MAP.update(s["fixtures"])
    exe_sha = sha16(s["exe"])
    fx = ";".join("%s=%s" % (k, s["fixtures"][k]) for k in sorted(s["fixtures"]))

    # ---- positive control
    good = build_rows(s["campaign_id"], exe_sha, fx)
    p = write_csv("good.csv", good)
    expect("matching provenance accepted", p, 0, "provenance   : OK")

    # ---- provenance contradictions
    expect("wrong binary rejected",
           write_csv("badexe.csv", build_rows(s["campaign_id"], "deadbeefdeadbeef", fx)),
           1, "exe_sha")
    expect("wrong fixtures rejected",
           write_csv("badfx.csv", build_rows(s["campaign_id"], exe_sha, "x=0000000000000000")),
           1, "fixtures_sha")
    expect("wrong run id rejected",
           write_csv("badrun.csv", build_rows("other-run", exe_sha, fx)),
           1, "run_id")

    # empty provenance: the old code only checked that the set was non-empty,
    # so a single empty string satisfied it
    expect("empty exe_sha rejected",
           write_csv("emptyexe.csv", patch(good, 4, "exe_sha", "")),
           1, "exe_sha has an empty value")
    expect("two binaries rejected",
           write_csv("mixed.csv", patch(good, 4, "exe_sha", "aaaaaaaaaaaaaaaa")),
           1, "different values")

    # ---- required columns
    for column in ("S2", "S4", "S1", "run_id"):
        expect("%s column missing is an input error" % column,
               write_csv("no-%s.csv" % column, drop_column(good, column)),
               3, "missing required column")

    # ---- values
    expect("empty S2 rejected",
           write_csv("emptys2.csv", patch(good, 1, "S2", "")), 1, "empty S2")
    expect("non-numeric S4 rejected",
           write_csv("nans4.csv", patch(good, 1, "S4", "abc")), 1, "S4 is not a number")
    expect("negative S1 rejected",
           write_csv("negs1.csv", patch(good, 1, "S1", "-5")), 1, "not a timing")

    # ---- structure
    doubled = list(good) + [good[1]]
    expect("duplicate slot rejected", write_csv("dup.csv", doubled), 1,
           "duplicate measurement slot")

    # copy every value except the slot: the whole-row signature must catch it
    row1 = good[1].split(",")
    parts = good[2].split(",")
    for i, column in enumerate(COLS):
        if column not in ("round", "pos"):
            parts[i] = row1[i]
    one_repeat = list(good)
    one_repeat[2] = ",".join(parts)
    expect("a repeated measurement rejected", write_csv("repeat.csv", one_repeat), 1,
           "repeats every timing")

    expect("short file rejected",
           write_csv("short.csv", build_rows(s["campaign_id"], exe_sha, fx, rounds=5)),
           1, "expected 20")

    # ---- header names: empty and duplicate are input errors
    header = good[0].split(",")
    empty_header = list(header)
    empty_header[0] = ""
    expect("an empty header name is rejected",
           write_csv("empty-header.csv", [",".join(empty_header)] + good[1:]),
           3, "blank column name")

    duplicate_header = list(header)
    duplicate_header[1] = duplicate_header[0]
    expect("a duplicate header name is rejected",
           write_csv("dup-header.csv", [",".join(duplicate_header)] + good[1:]),
           3, "repeats a column name")

    expect("a missing fixture column is an input error",
           write_csv("no-ls_sha.csv", drop_column(good, "ls_sha")),
           3, "missing required column")

    # ---- R6-09: signature columns are required, and a blank header is not empty
    for column in ("S2_noise", "S2_cpu", "init_cpu", "nsl"):
        expect("R6-09 %s column missing is an input error" % column,
               write_csv("r609-no-%s.csv" % column, drop_column(good, column)),
               3, "missing required column")

    blank_header = list(header)
    blank_header[0] = " "
    expect("R6-09 a blank header name is rejected",
           write_csv("r609-blank-header.csv", [",".join(blank_header)] + good[1:]),
           3, "blank column name")

    for label, raw in (("negative", "-1"), ("NaN", "nan"), ("Inf", "inf")):
        expect("R6-09 nsl %s is rejected" % label,
               write_csv("r609-nsl-%s.csv" % label, patch(good, 1, "nsl", raw)),
               1, "finite and non-negative")
        expect("R6-09 ls %s is rejected" % label,
               write_csv("r609-ls-%s.csv" % label, patch(good, 1, "ls", raw)),
               1, "finite and non-negative")

    # ---- M-1: every numeric column is validated, not merely present
    for column in ("S2_init", "S2_noise", "S1", "wall_s"):
        expect("M-1 a non-numeric %s is rejected" % column,
               write_csv("m1-text-%s.csv" % column,
                         patch(good, 1, column, "NOT_A_NUMBER")),
               1, "%s is not a number" % column)

    for column in ("S2_init", "S2_noise", "S1", "wall_s"):
        for label, raw in (("empty", ""), ("negative", "-1"),
                           ("NaN", "nan"), ("Inf", "inf")):
            expect("M-1 a %s %s is rejected" % (label, column),
                   write_csv("m1-%s-%s.csv" % (label, column),
                             patch(good, 1, column, raw)),
                   1, column)

    # round / pos: shape, range, leading zero and non-integer text
    for column, raw, needle in (
            ("round", "abc", "round is not a plain positive integer"),
            ("round", "0", "round is not a plain positive integer"),
            ("round", "021", "round is not a plain positive integer"),
            ("round", "999", "round is 999, outside 1..20"),
            ("pos", "abc", "pos is not a plain positive integer"),
            ("pos", "-5", "pos is not a plain positive integer"),
            ("pos", "5", "pos is 5, outside 1..4"),
            ("pos", "03", "pos is not a plain positive integer")):
        expect("M-1 %s=%r is rejected" % (column, raw),
               write_csv("m1-%s-%s.csv" % (column, raw.replace("-", "neg")),
                         patch(good, 1, column, raw)), 1, needle)

    # the S2_init text and round/pos bad values the audit reported
    audit_bad = patch(good, 1, "S2_init", "NOT_A_NUMBER")
    audit_bad = patch(audit_bad, 1, "round", "abc")
    audit_bad = patch(audit_bad, 1, "pos", "-5")
    expect("M-1 the audit's combined bad row is rejected",
           write_csv("m1-audit.csv", audit_bad), 1, "round is not a plain")

    # ---- M-1: wall_s uses the same upper bound as validate_csv
    timeout = 120
    upper = campaign3.wall_upper_bound(timeout)
    for value, label, wanted in (
            (0.004, "a sub-10 ms value", 0),
            (upper, "the exact upper bound", 0),
            (upper + 0.001, "just above the upper bound", 1),
            (0.0, "zero", 1),
            (-1.0, "a negative value", 1)):
        path = write_csv("m1-wall-%s.csv" % label.replace(" ", "-").replace(".", "_"),
                         patch(good, 1, "wall_s", repr(value)))
        expect("M-1 wall_s %s is handled as the CSV contract says" % label,
               path, wanted, None if wanted == 0 else "wall_s")

    # provenance and CSV validation must agree at the boundary
    for index, value in enumerate((0.0001, 0.004, upper - 0.001, upper,
                                   upper + 0.001)):
        path = write_csv("m1-wall-agree-%d.csv" % index,
                         patch(good, 1, "wall_s", repr(value)))
        csv_ok = campaign3.wall_seconds_acceptable(value, timeout)
        try:
            campaign3.validate_csv(path, 20, FIXTURE_MAP, timeout)
            csv_rc = 0
        except campaign3.SettingsError:
            csv_rc = 1
        rc, out, err = verify(path)
        verify_ok = rc == 0
        record("M-1 CSV and provenance agree on wall_s=%r" % value,
               verify_ok == csv_ok and (csv_rc == 0) == csv_ok,
               "csv_ok=%s csv_rc=%d verify_rc=%d" % (csv_ok, csv_rc, rc))

    # settings timeout_seconds is required and must be a usable integer
    for label, mutate in (
            ("missing", lambda d: d.pop("timeout_seconds")),
            ("zero", lambda d: d.update({"timeout_seconds": 0})),
            ("bool", lambda d: d.update({"timeout_seconds": True})),
            ("string", lambda d: d.update({"timeout_seconds": "120"})),
            ("too large", lambda d: d.update({"timeout_seconds": 3601})),
            ("NaN", lambda d: d.update({"timeout_seconds": float("nan")})),
            ("Infinity", lambda d: d.update({"timeout_seconds": float("inf")}))):
        s2 = json.loads(json.dumps(s))
        mutate(s2)
        path = os.path.join(SANDBOX, "m1-timeout-%s.json"
                            % label.replace(" ", "-"))
        io.open(path, "w", encoding="utf-8", newline="\n").write(
            json.dumps(s2, ensure_ascii=False, indent=1))
        rc, out, err = verify(p, settings=path)
        # NaN / Infinity are rejected by the JSON parser before the key is
        # validated, so accept either message as a rejection reason.
        named = "timeout_seconds" in err or "not valid JSON" in err
        record("M-1 a %s timeout_seconds is rejected" % label,
               rc == 3 and named and "Traceback" not in err,
               "rc=%d %s" % (rc, err.strip()[:70]))

    # JSON constants are rejected during parsing, not accepted as floats
    for label, token in (("NaN", "NaN"), ("Infinity", "Infinity"),
                         ("-Infinity", "-Infinity")):
        text = io.open(SETTINGS, encoding="utf-8").read()
        text = text.replace('"rounds": %d' % s["rounds"],
                            '"rounds": %d, "probe": %s' % (s["rounds"], token), 1)
        path = os.path.join(SANDBOX, "m1-json-%s.json" % label)
        io.open(path, "w", encoding="utf-8", newline="\n").write(text)
        rc, out, err = verify(p, settings=path)
        record("M-1 settings JSON %s is rejected" % label,
               rc == 3 and "not valid JSON" in err and "Traceback" not in err,
               "rc=%d %s" % (rc, err.strip()[:80]))

    # ---- per-row fixture columns are checked against the files
    expect("a row with the wrong device hash is rejected",
           write_csv("row-ds.csv", patch(good, 1, "ds_sha", "ffffffffffffffff")),
           1, "ds_sha")

    # ---- settings must be an object, not null/list/string
    for label, text in (("null", "null"), ("array", "[]"), ("string", '"x"')):
        path = os.path.join(SANDBOX, "settings-%s.json" % label)
        io.open(path, "w", encoding="utf-8", newline="\n").write(text)
        rc, out, err = verify(p, settings=path)
        record("settings that are %s are an input error" % label,
               rc == 3 and "must be a JSON object" in err and "Traceback" not in err,
               "rc=%d" % rc)

    # ---- fixtures_dir is used: a tampered file is a contradiction
    bad_fx_dir = os.path.join(SANDBOX, "fx-bad")
    if os.path.isdir(bad_fx_dir):
        shutil.rmtree(bad_fx_dir)
    shutil.copytree(s["fixtures_dir"], bad_fx_dir)
    with io.open(os.path.join(bad_fx_dir, "learned_state.xml"), "a",
                 encoding="utf-8") as fh:
        fh.write("\n<!-- tampered -->\n")
    bad_settings = dict(s)
    bad_settings["fixtures_dir"] = bad_fx_dir
    bad_path = os.path.join(SANDBOX, "settings-badfx.json")
    io.open(bad_path, "w", encoding="utf-8", newline="\n").write(
        json.dumps(bad_settings, ensure_ascii=False, indent=1))
    rc, out, err = verify(p, settings=bad_path)
    record("a tampered fixture is a contradiction",
           rc == 1 and "does not match the settings" in (out + err),
           "rc=%d" % rc)

    # ---- two rows may share S2/S4; only a whole-row duplicate is a copy
    tie = patch(good, 8, "S2", good[1].split(",")[COLS.index("S2")])
    tie = patch(tie, 8, "S4", good[1].split(",")[COLS.index("S4")])
    tie = patch(tie, 8, "S1", "1701.0")
    expect("equal S2/S4 with other differences is accepted",
           write_csv("tie.csv", tie), 0, "provenance   : OK")

    # ---- A-01: the fixture definition is validated here, not assumed
    def expect_unusable(name, mutate, needle):
        s2 = json.loads(json.dumps(s))
        mutate(s2)
        path = os.path.join(SANDBOX, "a01-" + name + ".json")
        io.open(path, "w", encoding="utf-8", newline="\n").write(
            json.dumps(s2, ensure_ascii=False, indent=1))
        rc, out, err = verify(p, settings=path)
        record(name, rc == 3 and needle in err and "Traceback" not in err,
               "rc=%d %s" % (rc, (err or "").strip().splitlines()[-1][:70]
                             if (err or "").strip() else ""))

    expect_unusable("A-01 one required fixture missing",
                    lambda x: x["fixtures"].pop("learned_state.xml"),
                    "missing required file")
    expect_unusable("A-01 every fixture missing",
                    lambda x: x["fixtures"].clear(),
                    "must not be empty")
    expect_unusable("A-01 fixtures is null",
                    lambda x: x.__setitem__("fixtures", None), "must be an object")
    expect_unusable("A-01 fixtures is an array",
                    lambda x: x.__setitem__("fixtures", []), "must be an object")
    expect_unusable("A-01 fixtures is a string",
                    lambda x: x.__setitem__("fixtures", "x"), "must be an object")
    for label, value in (("null", None), ("number", 5), ("empty", "")):
        expect_unusable("A-01 fixtures_dir is %s" % label,
                        lambda x, v=value: x.__setitem__("fixtures_dir", v),
                        "fixtures_dir")
    expect_unusable("A-01 a fixture hash is a number",
                    lambda x: x["fixtures"].__setitem__("learned_state.xml", 123),
                    "sha256 prefix")
    expect_unusable("A-01 a fixture hash is too short",
                    lambda x: x["fixtures"].__setitem__("learned_state.xml", "abc"),
                    "sha256 prefix")
    expect_unusable("A-01 a fixture hash is not lowercase hex",
                    lambda x: x["fixtures"].__setitem__("learned_state.xml",
                                                        "A" * 16),
                    "sha256 prefix")

    # settings that cannot be decoded, and a settings file that is gone
    bad_utf8 = os.path.join(SANDBOX, "a01-badutf8.json")
    open(bad_utf8, "wb").write(b'\xff\xfe{"campaign_id":1}')
    rc, out, err = verify(p, settings=bad_utf8)
    record("A-01 a non-UTF-8 settings file is an input error",
           rc == 3 and "not UTF-8" in err and "Traceback" not in err, "rc=%d" % rc)
    rc, out, err = verify(p, settings=os.path.join(SANDBOX, "a01-absent.json"))
    record("A-01 a missing settings file is an input error",
           rc == 3 and "settings not found" in err and "Traceback" not in err,
           "rc=%d" % rc)

    # a fixture that is not a readable file
    missing_fx = os.path.join(SANDBOX, "a01-fx-unreadable")
    shutil.copytree(s["fixtures_dir"], missing_fx)
    os.remove(os.path.join(missing_fx, "learned_state.xml"))
    s3 = json.loads(json.dumps(s))
    s3["fixtures_dir"] = missing_fx
    path = os.path.join(SANDBOX, "a01-unreadable.json")
    io.open(path, "w", encoding="utf-8", newline="\n").write(json.dumps(s3))
    rc, out, err = verify(p, settings=path)
    record("A-01 a fixture that is not a file is an input error",
           rc == 3 and ("fixture is gone" in err or "cannot hash" in err)
           and "Traceback" not in err, "rc=%d" % rc)

    # the hash step itself failing: run main() in-process with sha16 raising
    sys.path.insert(0, HERE)
    import importlib
    import verify_provenance as vp
    importlib.reload(vp)
    original_sha16 = vp.sha16
    calls = {"n": 0}

    def failing_sha16(path):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError(13, "permission denied (simulated)")
        return original_sha16(path)

    argv = sys.argv
    vp.sha16 = failing_sha16
    sys.argv = ["verify_provenance.py", "--csv", p, "--settings", SETTINGS]
    captured = io.StringIO()
    import contextlib
    uncaught = None
    try:
        with contextlib.redirect_stderr(captured):
            try:
                vp.main()
                code = 0
            except SystemExit as exc:
                code = exc.code
            except BaseException as exc:  # noqa: BLE001 - the defect under test
                code, uncaught = None, exc
    finally:
        vp.sha16 = original_sha16
        sys.argv = argv
    err = captured.getvalue()
    record("A-01 a failing fixture hash is an input error",
           code == 3 and "cannot hash" in err and uncaught is None,
           "code=%s uncaught=%s %s"
           % (code, type(uncaught).__name__ if uncaught else None,
              err.strip().splitlines()[-1][:50] if err.strip() else ""))

    # ---- unreadable inputs
    rc, out, err = verify(os.path.join(SANDBOX, "nope.csv"))
    record("missing CSV is an input error", rc == 3 and "not found" in err, "rc=%d" % rc)
    rc, out, err = verify(p, settings=os.path.join(SANDBOX, "nope.json"))
    record("missing settings is an input error", rc == 3, "rc=%d" % rc)

    # a settings file that is not JSON must not raise a traceback
    bad = os.path.join(SANDBOX, "bad.json")
    io.open(bad, "w", encoding="utf-8").write("{ nope")
    rc, out, err = verify(p, settings=bad)
    record("invalid settings JSON is an input error",
           rc == 3 and "not valid JSON" in err and "Traceback" not in err, "rc=%d" % rc)

    # a settings file missing a key it needs
    partial = dict(s)
    partial.pop("fixtures")
    pp = os.path.join(SANDBOX, "partial.json")
    io.open(pp, "w", encoding="utf-8").write(json.dumps(partial, ensure_ascii=False))
    rc, out, err = verify(p, settings=pp)
    record("settings without fixtures is an input error",
           rc == 3 and "no 'fixtures'" in err, "rc=%d" % rc)

    # ---- row shape: an extra or missing field must be refused, not absorbed
    extra = list(good)
    extra[3] = extra[3] + ",EXTRA"
    expect("an extra field is refused",
           write_csv("extra.csv", extra), 3, "fields, header has")

    short_row = list(good)
    short_row[4] = ",".join(short_row[4].split(",")[:-1])
    expect("a missing field is refused",
           write_csv("shortrow.csv", short_row), 3, "fields, header has")

    # ---- settings type defects must not reach the later checks
    def broken_settings(mutator, name):
        import copy
        bad = copy.deepcopy(s)
        mutator(bad)
        path = os.path.join(SANDBOX, name)
        io.open(path, "w", encoding="utf-8", newline="\n").write(
            json.dumps(bad, ensure_ascii=False))
        return path

    cases = [
        ("fixtures is a list", lambda d: d.__setitem__("fixtures", ["a"]),
         "must be an object"),
        ("a fixture hash is short",
         lambda d: d["fixtures"].__setitem__("device_settings.xml", "abc"),
         "16-character"),
        ("exe is not a string", lambda d: d.__setitem__("exe", 123),
         "must be a non-empty string"),
        ("rounds is a string", lambda d: d.__setitem__("rounds", "20"),
         "positive integer"),
        ("rounds is a bool", lambda d: d.__setitem__("rounds", True),
         "positive integer"),
    ]
    for label, mutate, needle in cases:
        path = broken_settings(mutate, "bad-%d.json" % len(results))
        rc, out, err = verify(p, settings=path)
        combined = out + err
        record("settings rejected: %s" % label,
               rc == 3 and needle in combined and "Traceback" not in combined,
               "rc=%d" % rc)

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-52s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
