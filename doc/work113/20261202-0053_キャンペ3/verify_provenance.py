"""Verify that a campaign CSV's provenance matches the inputs actually used.

`judge_gate.py` reads only `cond` and `S1`..`S4`, so it cannot tell whether the
rows came from the binary and fixtures the campaign claims. This script checks
exactly that, and refuses to certify a CSV whose provenance does not match.

Usage:
    python verify_provenance.py --csv <campaign3.csv> --settings settings.json
    python verify_provenance.py --csv <campaign3.csv> --settings settings.json --json

Exit codes:
    0  provenance matches and the shape is intact
    1  the CSV contradicts the inputs (wrong hash, wrong run id, wrong shape)
    3  the inputs or the CSV cannot be read at all
"""
import argparse
import hashlib
import io
import json
import os
import sys

CONDITIONS = ("E0", "E1", "E2", "E3")


def sha16(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def fail(message):
    print("FAIL: %s" % message, file=sys.stderr)
    raise SystemExit(1)


def unusable(message):
    print("ERROR: %s" % message, file=sys.stderr)
    raise SystemExit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--settings", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        unusable("CSV not found: %s" % args.csv)
    if not os.path.isfile(args.settings):
        unusable("settings not found: %s" % args.settings)

    with io.open(args.settings, encoding="utf-8") as fh:
        s = json.load(fh)

    if not os.path.isfile(s["exe"]):
        unusable("measurement binary is gone: %s" % s["exe"])
    expected_exe = sha16(s["exe"])

    with io.open(args.csv, encoding="utf-8") as fh:
        lines = [l for l in fh.read().splitlines() if l.strip()]
    if not lines:
        unusable("CSV is empty")

    header = lines[0].split(",")
    for col in ("cond", "round", "pos", "run_id", "exe_sha", "fixtures_sha"):
        if col not in header:
            fail("CSV has no %r column; it is not a campaign-3 file" % col)

    rows = []
    for n, line in enumerate(lines[1:], 2):
        fields = line.split(",")
        if len(fields) != len(header):
            fail("row %d has %d fields, header has %d" % (n, len(fields), len(header)))
        rows.append(dict(zip(header, fields)))

    problems = []

    # 1. run id
    run_ids = sorted({r["run_id"] for r in rows})
    if run_ids != [s["campaign_id"]]:
        problems.append("run_id %s does not match campaign_id %r"
                        % (run_ids, s["campaign_id"]))

    # 2. binary
    exe_shas = sorted({r["exe_sha"] for r in rows})
    if exe_shas != [expected_exe]:
        problems.append("exe_sha %s does not match the current binary %s"
                        % (exe_shas, expected_exe))

    # 3. fixtures
    expected_fx = ";".join("%s=%s" % (k, s["fixtures"][k]) for k in sorted(s["fixtures"]))
    fx_shas = sorted({r["fixtures_sha"] for r in rows})
    if fx_shas != [expected_fx]:
        problems.append("fixtures_sha %s does not match the campaign definition %s"
                        % (fx_shas, expected_fx))

    # 4. per-condition counts and duplicate detection
    counts = {}
    for cond in CONDITIONS:
        counts[cond] = 0
    seen = set()
    keys = set()
    for r in rows:
        if r["cond"] not in CONDITIONS:
            problems.append("unknown condition %r" % r["cond"])
            continue
        counts[r["cond"]] += 1
        # a measurement slot is identified by (round, pos) alone: each slot
        # holds exactly one condition. Keying on cond as well would let a
        # duplicated slot pass when the copy changed condition.
        key = (r["round"], r["pos"])
        if key in keys:
            problems.append("duplicate measurement slot round=%s pos=%s" % key)
        keys.add(key)
        # a repeated S2 within a condition is suspicious: two runs rarely agree to 0.1 ms
        sig = (r["cond"], r["S2"], r["S4"])
        if sig in seen:
            problems.append("repeated S2/S4 pair in %s: %s / %s" % sig)
        seen.add(sig)

    for cond, n in counts.items():
        if n != s["rounds"]:
            problems.append("condition %s has %d rows, expected %d" % (cond, n, s["rounds"]))

    result = {
        "csv": args.csv,
        "rows": len(rows),
        "campaign_id": s["campaign_id"],
        "exe_sha": expected_exe,
        "counts": counts,
        "problems": problems,
        "ok": not problems,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print("csv          :", result["csv"])
        print("rows         :", result["rows"])
        print("campaign_id  :", result["campaign_id"])
        print("exe_sha      :", result["exe_sha"])
        print("per condition:", counts)
        if problems:
            for p in problems:
                print("  PROBLEM:", p)
        else:
            print("provenance   : OK")

    raise SystemExit(0 if not problems else 1)


if __name__ == "__main__":
    main()
