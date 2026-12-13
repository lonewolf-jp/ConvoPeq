"""CSV validation and judge input handling for campaign 3.

The runner validates the CSV before finalising it, and judge_campaign3.py
re-validates it before judging. These tests feed deliberately broken CSVs
straight into both, so a defect in either layer shows up here rather than during
a measurement.

Each case asserts the reason, not just the exit code: a broken CSV must be
rejected for the expected reason, not incidentally for another one.

Usage:  python test_csv_and_judge.py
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

SANDBOX = os.path.join(HERE, "test-csv-sandbox")
COLS = campaign3.COLUMNS
CONDS = campaign3.CONDITIONS
REFERENCE = os.path.join(os.path.dirname(HERE),
                         "20261122-1944_236ゲート改定", "campaign236_c2.csv")
results = []

EXE_SHA = "0123456789abcdef"
DEVICE = "a101915f8ae34a1b"
LEARNED = "af93fe777ff9ef59"
NOISE = "556068237729cb42"
FX_SHA = ("device_settings.xml=%s;learned_state.xml=%s;"
          "noise_shaper_learn.xml=%s" % (DEVICE, LEARNED, NOISE))
RUN_ID = "campaign3-test"
FIXTURE_MAP = {"device_settings.xml": DEVICE, "learned_state.xml": LEARNED,
               "noise_shaper_learn.xml": NOISE}


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    return ok


def reference_medians():
    """The reference's per-condition S2/S4 medians.

    The good CSV is built from these, so the judge's gates are genuinely
    passable. A fixed 550.0 happened to be close, but it produced drift and the
    old test accepted any rc; this makes PASS the expected verdict.
    """
    import csv
    import statistics
    with io.open(REFERENCE, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for cond in CONDS:
        for column in ("S2", "S4"):
            values = [float(r[column]) for r in rows if r["cond"] == cond]
            out[(cond, column)] = statistics.median(values)
    return out


def good_row(round_idx, pos, cond, s2, s4):
    vals = {
        "round": str(round_idx), "pos": str(pos), "cond": cond,
        "S1": "1700.0", "S2": "%.1f" % s2, "S3": "400.0", "S4": "%.1f" % s4,
        "S2_noise": "3.9", "S2_close": "0.0", "S2_file": "0.1", "S2_parse": "0.4",
        "S2_init": "500.0", "S2_prep": "50.0", "S2_channel": "0.0",
        "S2_restore": "15.0", "S2_final_rebuild": "30.0",
        "S2_cpu": "300.0", "init_cpu": "280.0",
        "nsl": "0", "nsl_sha": "", "ls": "0", "ls_sha": "",
        "ds_sha": DEVICE,
        "run_id": RUN_ID, "exe_sha": EXE_SHA, "fixtures_sha": FX_SHA,
        "wall_s": "2.10",
    }
    if cond in ("E2", "E3"):
        vals["nsl"] = "278394"
        vals["nsl_sha"] = NOISE
    if cond in ("E1", "E3"):
        vals["ls"] = "850"
        vals["ls_sha"] = LEARNED
    return ",".join(vals[c] for c in COLS)


def write_case(name, lines):
    p = os.path.join(SANDBOX, name)
    io.open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return p


def build_good(rounds=20):
    med = reference_medians()
    lines = [",".join(COLS)]
    for r in range(rounds):
        order = campaign3.SQUARE[campaign3.ROW_ORDER[r]]
        for pos, idx in enumerate(order, 1):
            cond = CONDS[idx]
            lines.append(good_row(r + 1, pos, cond, med[(cond, "S2")],
                                  med[(cond, "S4")]))
    return lines


def expect_reject(name, path, needle, rounds=20):
    """validate_csv must refuse the file and say why."""
    try:
        campaign3.validate_csv(path, rounds, FIXTURE_MAP)
        return record(name, False, "validator accepted a bad CSV")
    except campaign3.SettingsError as exc:
        message = str(exc)
        ok = needle in message
        return record(name, ok, ("%s" % message)[:70] if ok
                      else "rejected for the wrong reason: %s" % message[:80])
    except Exception as exc:
        return record(name, False, "unexpected %s: %s" % (type(exc).__name__, exc))


def patch_row(lines, index, column, value):
    lines = list(lines)
    parts = lines[index].split(",")
    parts[COLS.index(column)] = value
    lines[index] = ",".join(parts)
    return lines


def judge(csv_path, *extra):
    p = subprocess.run([sys.executable, os.path.join(HERE, "judge_campaign3.py"),
                        REFERENCE, csv_path] + list(extra),
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=180)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    # ---- positive control
    good = build_good()
    p = write_case("good.csv", good)
    try:
        rows = campaign3.validate_csv(p, 20, FIXTURE_MAP)
        record("well-formed CSV accepted", rows == 80, "rows=%d" % rows)
    except Exception as exc:
        record("well-formed CSV accepted", False, str(exc)[:120])

    # ---- shape
    expect_reject("empty CSV rejected", write_case("empty.csv", [""]), "CSV is empty")
    expect_reject("header-only CSV rejected", write_case("hdr.csv", [",".join(COLS)]),
                  "has 0 data rows")
    # a valid prefix: 39 rows in the right order, so only the row count is wrong
    short = good[:40]
    expect_reject("too few rows rejected", write_case("short.csv", short), "expected 80")

    missing_col = [l.replace(",S3,", ",", 1) for l in good]
    expect_reject("missing column rejected", write_case("nocol.csv", missing_col),
                  "header does not match")

    shifted = [",".join(COLS)] + [l.rsplit(",", 1)[0] for l in good[1:]]
    expect_reject("row with a dropped field rejected", write_case("shift.csv", shifted),
                  "fields, expected")

    wrong_header = list(good)
    wrong_header[0] = wrong_header[0].replace("S2_final_rebuild", "S2_final")
    expect_reject("wrong header rejected", write_case("badhdr.csv", wrong_header),
                  "header does not match")

    # ---- values
    expect_reject("non-numeric S2 rejected",
                  write_case("nan.csv", patch_row(good, 1, "S2", "abc")), "non-numeric S2")
    expect_reject("non-finite S2 rejected",
                  write_case("inf.csv", patch_row(good, 1, "S2", "inf")), "non-finite S2")
    expect_reject("negative S2 rejected",
                  write_case("neg.csv", patch_row(good, 1, "S2", "-1.0")), "negative S2")
    expect_reject("S4=0 (missing mark) rejected",
                  write_case("zero.csv", patch_row(good, 1, "S4", "0")), "missing mark")
    expect_reject("S2_init=0 (missing mark) rejected",
                  write_case("zeroinit.csv", patch_row(good, 1, "S2_init", "0")),
                  "missing mark")
    expect_reject("an empty timing cell rejected",
                  write_case("emptycell.csv", patch_row(good, 1, "S2_restore", "")),
                  "non-numeric")

    # S2_close and S2_channel are legitimately zero in campaign 2
    zero_ok = patch_row(good, 1, "S2_close", "0.0")
    zero_ok = patch_row(zero_ok, 1, "S2_channel", "0.0")
    try:
        campaign3.validate_csv(write_case("zero-ok.csv", zero_ok), 20, FIXTURE_MAP)
        record("a legitimately zero interval is accepted", True, "S2_close/S2_channel")
    except campaign3.SettingsError as exc:
        record("a legitimately zero interval is accepted", False, str(exc)[:80])

    # ---- structure
    dup = list(good) + [good[1]]
    expect_reject("duplicate row rejected", write_case("dup.csv", dup), "expected 80")

    duppos = patch_row(good, 2, "round", "1")
    duppos = patch_row(duppos, 2, "pos", "1")
    expect_reject("duplicate round/pos rejected", write_case("duppos.csv", duppos),
                  "repeats round")

    expect_reject("unknown condition rejected",
                  write_case("badcond.csv", patch_row(good, 1, "cond", "E9")),
                  "unknown condition")

    unbal = [",".join(COLS)]
    for line in good[1:]:
        parts = line.split(",")
        parts[COLS.index("cond")] = "E0"
        unbal.append(",".join(parts))
    expect_reject("unbalanced conditions rejected", write_case("unbal.csv", unbal),
                  "campaign order")

    # ---- provenance inside validate_csv
    expect_reject("empty run_id rejected",
                  write_case("norun.csv", patch_row(good, 1, "run_id", "")),
                  "empty run_id")
    expect_reject("empty exe_sha rejected",
                  write_case("noexe.csv", patch_row(good, 1, "exe_sha", "")),
                  "empty exe_sha")
    expect_reject("empty fixtures_sha rejected",
                  write_case("nofx.csv", patch_row(good, 1, "fixtures_sha", "")),
                  "empty fixtures_sha")

    # ---- stricter structure: numeric formats, order, per-row provenance
    expect_reject("a non-integer round is rejected",
                  write_case("roundfrac.csv", patch_row(good, 1, "round", "1.0")),
                  "non-integer round")
    expect_reject("a zero-padded position is rejected",
                  write_case("pospad.csv", patch_row(good, 1, "pos", "05")),
                  "non-integer pos")

    swapped = patch_row(good, 1, "cond", "E1")
    swapped = patch_row(swapped, 2, "cond", "E0")
    expect_reject("a condition outside the campaign order is rejected",
                  write_case("order.csv", swapped), "campaign order")

    wrong_fx = patch_row(good, 3, "nsl_sha", "ffffffffffffffff")
    expect_reject("a row with the wrong fixture hash is rejected",
                  write_case("rowfx.csv", wrong_fx), "expected")

    wrong_ds = patch_row(good, 1, "ds_sha", "ffffffffffffffff")
    expect_reject("a row with the wrong device hash is rejected",
                  write_case("rowds.csv", wrong_ds), "ds_sha")

    mixed_run = patch_row(good, 1, "run_id", "another-run")
    expect_reject("a row that changes the run id is rejected",
                  write_case("mixedrun.csv", mixed_run), "provenance must be")

    # a quoted field with commas is one field, not extra columns
    import io as _io
    import csv as _csv
    quoted = [",".join(COLS)]
    for line in good[1:]:
        parts = line.split(",")
        parts[COLS.index("run_id")] = "run,with,commas"
        buf = _io.StringIO()
        _csv.writer(buf, lineterminator="\n").writerow(parts)
        quoted.append(buf.getvalue().rstrip("\n"))
    try:
        n = campaign3.validate_csv(write_case("quoted.csv", quoted), 20, FIXTURE_MAP)
        record("a quoted field with commas is read as one field", n == 80,
               "rows=%d" % n)
    except campaign3.SettingsError as exc:
        record("a quoted field with commas is read as one field", False,
               str(exc)[:90])

    # ---- the judge
    rc, out, err = judge(p, "--expect-exe", EXE_SHA,
                         "--expect-fixtures", FX_SHA,
                         "--expect-run-id", RUN_ID, "--expect-rows", "20")
    record("judge accepts a well-formed CSV", rc == 0, "rc=%d" % rc)
    record("the verdict is PASS", "VERDICT: PASS" in err,
           (err or "").strip().splitlines()[-1] if (err or "").strip() else "no verdict")
    def gate_is_pass(text, label):
        for line in text.splitlines():
            if label in line:
                rest = line.split(label, 1)[1]
                return "PASS" in rest and "FAIL" not in rest and "UNDECIDED" not in rest
        return False

    record("the median gate is PASS",
           gate_is_pass(out, "campaign medians differ <= 10%"), "gate line missing")
    record("the per-row fixture gate is PASS",
           gate_is_pass(out, "each row used the declared fixtures"),
           "fixture gate missing")

    # an explicit expectation that does not match is a FAIL, not a pass
    rc, out, err = judge(p, "--expect-exe", "deadbeefdeadbeef")
    record("judge fails when --expect-exe does not match", rc == 1, "rc=%d" % rc)
    record("the exe mismatch is named",
           "exe_sha matches" in out and "FAIL" in out, "")

    # A header that renames a column the judge does not read (S2_final_rebuild)
    # still carries cond and S1..S4, so the gate runs; the file is refused by the
    # header check in validate_csv, and the judge never sees it in a real run.
    rc, out, err = judge(os.path.join(SANDBOX, "badhdr.csv"))
    record("judge's gate does not depend on S2_final_rebuild",
           rc == 0 and "VERDICT: PASS" in err and "S2 E2 median" in out,
           "rc=%d" % rc)
    try:
        campaign3.validate_csv(os.path.join(SANDBOX, "badhdr.csv"), 20, FIXTURE_MAP)
        record("validate_csv refuses the renamed header", False, "accepted it")
    except campaign3.SettingsError as exc:
        record("validate_csv refuses the renamed header",
               "header does not match" in str(exc), str(exc)[:60])

    # a CSV with no provenance columns at all is not judgeable as campaign 3
    plain = [",".join(c for c in COLS if c not in
                      ("run_id", "exe_sha", "fixtures_sha", "wall_s"))]
    for line in good[1:]:
        parts = line.split(",")
        plain.append(",".join(parts[COLS.index(c)] for c in COLS
                              if c not in ("run_id", "exe_sha", "fixtures_sha", "wall_s")))
    rc, out, err = judge(write_case("noprov.csv", plain))
    record("judge fails a CSV without provenance columns",
           rc == 1 and "column is missing" in out, "rc=%d" % rc)

    # empty provenance values must not slip through the old "set is non-empty" test
    emptyprov = patch_row(good, 3, "exe_sha", "")
    rc, out, err = judge(write_case("emptyprov.csv", emptyprov))
    record("judge fails a CSV with one empty exe_sha",
           rc == 1 and "empty value" in out, "rc=%d" % rc)

    # two binaries in one file
    mixed = patch_row(good, 3, "exe_sha", "aaaaaaaaaaaaaaaa")
    rc, out, err = judge(write_case("mixed.csv", mixed))
    record("judge fails a CSV with two binaries",
           rc == 1 and "different values" in out, "rc=%d" % rc)

    # wrong fixtures
    wrongfx = patch_row(good, 3, "fixtures_sha", "device_settings.xml=0000000000000000")
    rc, out, err = judge(write_case("wrongfx.csv", wrongfx),
                         "--expect-fixtures", FX_SHA)
    record("judge fails a CSV with the wrong fixtures_sha",
           rc == 1 and "fixtures_sha" in out and "FAIL" in out, "rc=%d" % rc)

    # a row that claims the wrong fixture for its condition
    wrongrow = patch_row(good, 1, "nsl_sha", "556068237729cb42")  # E0 must have none
    rc, out, err = judge(write_case("wrongrow.csv", wrongrow),
                         "--expect-fixtures", FX_SHA)
    record("judge fails a row carrying the wrong fixture",
           rc == 1 and "must not carry" in out, "rc=%d" % rc)

    # the three fixture columns are required, not optional
    for column in ("ds_sha", "ls_sha", "nsl_sha"):
        without = [",".join(v for i, v in enumerate(l.split(","))
                            if i != COLS.index(column))
                   for l in good]
        rc, out, err = judge(write_case("no-%s.csv" % column, without),
                             "--expect-fixtures", FX_SHA)
        record("judge fails a CSV without the %s column" % column,
               rc == 1 and "cannot be verified" in out, "rc=%d" % rc)

    # a fixture definition that omits one of the three files
    partial_fx = "device_settings.xml=a101915f8ae34a1b"
    rc, out, err = judge(p, "--expect-fixtures", partial_fx)
    record("judge fails an incomplete fixture definition",
           rc == 1 and "is not defined" in out, "rc=%d" % rc)

    # L-1: an unknown cond is a data error, never a silently skipped row
    unknown = list(good)
    unknown[1] = unknown[1].replace(",E0,", ",E9,", 1)
    rc, out, err = judge(write_case("l1-unknown-cond.csv", unknown))
    record("L-1 a row with an unknown cond is rejected",
           rc == 3 and "unknown condition" in err, "rc=%d" % rc)

    # L-1: the unknown-condition check and the row selection use the same exact
    # value. A padded " E0 " must be rejected as unknown, not silently skipped
    # and reported as a short condition.
    padded = list(good)
    padded[1] = padded[1].replace(",E0,", ", E0 ,", 1)
    rc, out, err = judge(write_case("l1-padded-cond.csv", padded))
    record("L-1 a padded condition is rejected as unknown",
           rc == 3 and "unknown condition" in err and "' E0 '" in err,
           "rc=%d %s" % (rc, err.strip()[:80]))

    empty_cond = list(good)
    empty_cond[1] = empty_cond[1].replace(",E0,", ",,", 1)
    rc, out, err = judge(write_case("l1-empty-cond.csv", empty_cond))
    record("L-1 an empty condition is rejected",
           rc == 3 and "unknown condition" in err, "rc=%d" % rc)

    # L-1: nested evidence (test-logs/smoke/...) is part of the record
    env_source = io.open(os.path.join(HERE, "record_environment.py"),
                         encoding="utf-8").read()
    record("L-1 record_environment walks nested evidence directories",
           "os.walk(logs_dir)" in env_source
           and "relpath" in env_source, "")

    # missing inputs
    rc, out, err = judge(os.path.join(SANDBOX, "does-not-exist.csv"))
    record("judge reports a missing CSV as unusable input",
           rc == 3 and "cannot be read" in err and "Traceback" not in err,
           "rc=%d" % rc)

    # ---- B-14: row shape, blank/duplicate header, malformed fingerprint
    extra = list(good)
    extra[1] = extra[1] + ",extra"
    rc, out, err = judge(write_case("b14-extra.csv", extra))
    record("B-14 a row with an extra field is unusable",
           rc == 3 and "more fields" in err, "rc=%d" % rc)

    fewer = list(good)
    fewer[1] = ",".join(fewer[1].split(",")[:-1])
    rc, out, err = judge(write_case("b14-fewer.csv", fewer))
    record("B-14 a row with a missing field is unusable",
           rc == 3 and "fewer fields" in err, "rc=%d" % rc)

    blank_hdr = list(good)
    parts = blank_hdr[0].split(",")
    parts[0] = " "
    blank_hdr[0] = ",".join(parts)
    rc, out, err = judge(write_case("b14-blankhdr.csv", blank_hdr))
    record("B-14 a blank header name is unusable",
           rc == 3 and "blank column name" in err, "rc=%d" % rc)

    dup_hdr = list(good)
    parts = dup_hdr[0].split(",")
    parts[1] = parts[0]
    dup_hdr[0] = ",".join(parts)
    rc, out, err = judge(write_case("b14-duphdr.csv", dup_hdr))
    record("B-14 a repeated header name is unusable",
           rc == 3 and "repeats a column name" in err, "rc=%d" % rc)

    rc, out, err = judge(p, "--expect-fixtures",
                         "device_settings.xml=NOTHEX")
    record("B-14 a malformed expected fingerprint is unusable",
           rc == 3 and "not a name=sha16" in err and "Traceback" not in err,
           "rc=%d" % rc)

    bad_fx_row = list(good)
    for index in range(1, len(bad_fx_row)):
        bad_fx_row = patch_row(bad_fx_row, index, "fixtures_sha",
                               "only-an-unkeyed-value")
    rc, out, err = judge(write_case("b14-badfp.csv", bad_fx_row))
    record("B-14 a malformed fixtures_sha in the CSV is unusable",
           rc == 3 and "not a name=sha16" in err, "rc=%d" % rc)

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-52s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
