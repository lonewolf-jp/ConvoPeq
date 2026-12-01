"""Validate campaign3's CSV checks and the judge's rejection of bad input.

The runner validates the CSV before finalising it. These tests feed deliberately
broken CSVs straight into that validator, and into judge_gate.py, so a defect in
either layer shows up here rather than during a measurement.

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

import campaign3  # noqa: E402  (the module under test)

SANDBOX = os.path.join(HERE, "test-csv-sandbox")
COLS = campaign3.COLUMNS
CONDS = campaign3.CONDITIONS
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))


def header():
    return ",".join(COLS)


def good_row(round_idx, pos, cond, s2):
    vals = {
        "round": str(round_idx), "pos": str(pos), "cond": cond,
        "S1": "1700.0", "S2": "%.1f" % s2, "S3": "400.0", "S4": "30.0",
        "S2_noise": "0.1", "S2_close": "0.0", "S2_file": "0.1", "S2_parse": "0.5",
        "S2_init": "500.0", "S2_prep": "60.0", "S2_channel": "0.0",
        "S2_restore": "20.0", "S2_final_rebuild": "30.0",
        "S2_cpu": "300.0", "init_cpu": "280.0",
        "nsl": "0", "nsl_sha": "", "ls": "0", "ls_sha": "",
        "ds_sha": "a101915f8ae34a1b",
        "run_id": "campaign3-test", "exe_sha": "0123456789abcdef",
        "fixtures_sha": "x=y", "wall_s": "2.10",
    }
    return ",".join(vals[c] for c in COLS)


def write_case(name, lines):
    p = os.path.join(SANDBOX, name)
    io.open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return p


def expect_reject(name, path, rounds=20):
    try:
        campaign3.validate_csv(path, rounds)
        record(name, False, "validator accepted a bad CSV")
    except campaign3.SettingsError as exc:
        record(name, True, str(exc)[:90])
    except Exception as exc:
        record(name, False, "unexpected %s: %s" % (type(exc).__name__, exc))


def build_good(rounds=20):
    lines = [header()]
    n = 0
    for r in range(1, rounds + 1):
        for pos, cond in enumerate(CONDS, 1):
            n += 1
            lines.append(good_row(r, pos, cond, 550.0 + n * 0.7))
    return lines


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    # ---- positive control
    good = build_good()
    p = write_case("good.csv", good)
    try:
        rows = campaign3.validate_csv(p, 20)
        record("well-formed CSV accepted", rows == 80, "rows=%d" % rows)
    except Exception as exc:
        record("well-formed CSV accepted", False, str(exc)[:120])

    # ---- broken shapes
    expect_reject("empty CSV rejected", write_case("empty.csv", [""]))
    expect_reject("header-only CSV rejected", write_case("hdr.csv", [header()]))

    short = [header()] + [good_row(1, i, CONDS[i % 4], 550 + i) for i in range(1, 40)]
    expect_reject("too few rows rejected", write_case("short.csv", short))

    missing_col = [l.replace(",S3,", ",", 1) for l in good]
    expect_reject("missing column rejected", write_case("nocol.csv", missing_col))

    shifted = [header()] + [l.rsplit(",", 1)[0] for l in good[1:]]
    expect_reject("row with a dropped field rejected", write_case("shift.csv", shifted))

    bad_num = list(good)
    bad_num[1] = bad_num[1].replace(",S2_", ",S2_")  # no-op, keep structure
    parts = bad_num[1].split(",")
    parts[COLS.index("S2")] = "abc"
    bad_num[1] = ",".join(parts)
    expect_reject("non-numeric S2 rejected", write_case("nan.csv", bad_num))

    neg = list(good)
    parts = neg[1].split(",")
    parts[COLS.index("S2")] = "-1.0"
    neg[1] = ",".join(parts)
    expect_reject("negative S2 rejected", write_case("neg.csv", neg))

    zero = list(good)
    parts = zero[1].split(",")
    parts[COLS.index("S4")] = "0"
    zero[1] = ",".join(parts)
    expect_reject("S4=0 (missing mark) rejected", write_case("zero.csv", zero))

    dup = list(good)
    dup.append(dup[1])
    expect_reject("duplicate row rejected", write_case("dup.csv", dup))

    dup_pos = list(good)
    parts = dup_pos[1].split(",")
    parts[COLS.index("pos")] = parts[COLS.index("pos")]
    dup_pos[2] = ",".join(parts)  # same round/pos as row 1
    expect_reject("duplicate round/pos rejected", write_case("duppos.csv", dup_pos))

    badcond = list(good)
    parts = badcond[1].split(",")
    parts[COLS.index("cond")] = "E9"
    badcond[1] = ",".join(parts)
    expect_reject("unknown condition rejected", write_case("badcond.csv", badcond))

    wrong_header = list(good)
    wrong_header[0] = header().replace("S2_final_rebuild", "S2_final")
    expect_reject("wrong header rejected", write_case("badhdr.csv", wrong_header))

    # unbalanced conditions: move all rows to E0
    unbal = [header()]
    for i, l in enumerate(good[1:], 1):
        parts = l.split(",")
        parts[COLS.index("cond")] = "E0"
        unbal.append(",".join(parts))
    expect_reject("unbalanced conditions rejected", write_case("unbal.csv", unbal))

    # ---- judge: does it refuse the same bad inputs?
    campaign1_dir = os.path.join(os.path.dirname(HERE), "20261122-1944_236ゲート改定")
    # the fixed judge: same gate, but exit 3 for unusable input instead of a traceback
    judge = os.path.join(HERE, "judge_campaign3.py")
    ref = os.path.join(campaign1_dir, "campaign236_c2.csv")

    if os.path.isfile(judge) and os.path.isfile(ref):
        def judge_rc(csv_path):
            r = subprocess.run([sys.executable, judge, ref, csv_path], cwd=HERE,
                               capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=180)
            return r.returncode

        rc = judge_rc(p)
        record("judge accepts a well-formed CSV", rc in (0, 1, 2), "rc=%d" % rc)

        for name in ("short.csv", "nan.csv", "neg.csv", "unbal.csv", "badhdr.csv"):
            q = os.path.join(SANDBOX, name)
            if not os.path.isfile(q):
                continue
            rc = judge_rc(q)
            record("judge rejects %s" % name, rc in (2, 3), "rc=%d" % rc)

        rc = judge_rc(os.path.join(SANDBOX, "nonexistent.csv"))
        record("judge rejects a missing file", rc == 3, "rc=%d" % rc)
    else:
        record("judge present for testing", False, "judge or reference CSV missing")

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
