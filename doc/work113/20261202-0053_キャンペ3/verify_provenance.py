"""Verify that a campaign CSV's provenance matches the inputs actually used.

`judge_gate.py` reads only `cond` and `S1`..`S4`, so it cannot tell whether the
rows came from the binary and fixtures the campaign claims. This script checks
exactly that, and refuses to certify a CSV whose provenance does not match.

It is a standalone gate for inspecting a file; the formal verdict goes through
`judge_campaign3.py`, which enforces the same rules inline.

Every column that is read is required. A missing column is an input error, not
a KeyError. Empty and non-numeric timing values are rejected: an empty cell is
not a measurement.

Usage:
    python verify_provenance.py --csv <campaign3.csv> --settings settings.json
    python verify_provenance.py --csv <campaign3.csv> --settings settings.json --json

Exit codes:
    0  provenance matches and the shape is intact
    1  the CSV contradicts the inputs (wrong hash, wrong run id, wrong shape)
    3  the inputs or the CSV cannot be read at all
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys

CONDITIONS = ("E0", "E1", "E2", "E3")

# Every column this script touches. S2 and S4 are read for the repeated-value
# check, so they are required here; the old list omitted them and would have
# raised KeyError on a CSV that lacked them.
REQUIRED_COLUMNS = (
    "round", "pos", "cond",
    "S1", "S2", "S3", "S4",
    "run_id", "exe_sha", "fixtures_sha",
)
PROVENANCE_COLUMNS = ("run_id", "exe_sha", "fixtures_sha")
TIMING_COLUMNS = ("S1", "S2", "S3", "S4")


def sha16(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def fail(message):
    print("FAIL: %s" % message, file=sys.stderr)
    raise SystemExit(1)


def unusable(message):
    print("ERROR: %s" % message, file=sys.stderr)
    raise SystemExit(3)


def check_row_shape(text):
    """Every line must have the same number of comma-separated fields.

    Returns a message, or None when the shape is consistent. Quoted fields
    containing commas are counted with the csv module, so a legitimate quoted
    value does not look like an extra column.
    """
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error as exc:
        return "CSV is malformed: %s" % exc

    rows = [r for r in rows if r]
    if not rows:
        return "CSV is empty"

    width = len(rows[0])
    for n, row in enumerate(rows, 1):
        if len(row) != width:
            return ("row %d has %d fields, header has %d"
                    % (n, len(row), width))
    return None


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

    try:
        with io.open(args.settings, encoding="utf-8") as fh:
            s = json.load(fh)
    except ValueError as exc:
        unusable("settings is not valid JSON: %s" % exc)
    for key in ("campaign_id", "exe", "fixtures", "rounds", "fixtures_dir"):
        if key not in s:
            unusable("settings has no %r" % key)

    if not isinstance(s["exe"], str) or not s["exe"].strip():
        unusable("settings 'exe' must be a non-empty string")
    if not isinstance(s["fixtures"], dict) or not s["fixtures"]:
        unusable("settings 'fixtures' must be a non-empty object")
    for name, digest in s["fixtures"].items():
        if not isinstance(digest, str) or len(digest) != 16:
            unusable("settings 'fixtures' entry %r must be a 16-character "
                     "sha256 prefix" % name)
    if isinstance(s["rounds"], bool) or not isinstance(s["rounds"], int) \
            or s["rounds"] <= 0:
        unusable("settings 'rounds' must be a positive integer, got %r"
                 % (s["rounds"],))

    if not os.path.isfile(s["exe"]):
        unusable("measurement binary is gone: %s" % s["exe"])
    expected_exe = sha16(s["exe"])
    expected_fx = ";".join("%s=%s" % (k, s["fixtures"][k]) for k in sorted(s["fixtures"]))

    try:
        with io.open(args.csv, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        unusable("CSV cannot be read: %s" % exc)
    except UnicodeDecodeError as exc:
        unusable("CSV is not UTF-8: %s" % exc)

    # DictReader hides two defects: an extra field lands under the None key and a
    # missing field becomes None, and neither raises. The raw line lengths are
    # checked first so the shape is verified before anything is indexed.
    shape_problem = check_row_shape(text)
    if shape_problem:
        unusable(shape_problem)

    try:
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        columns = reader.fieldnames or []
    except csv.Error as exc:
        unusable("CSV is malformed: %s" % exc)

    if not rows:
        unusable("CSV has no data rows")

    if None in columns:
        unusable("the CSV header has an empty column name")

    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        unusable("CSV is missing required column(s): %s" % ", ".join(missing))

    for n, r in enumerate(rows, 2):
        if None in r:
            unusable("row %d has more fields than the header" % n)
        if any(v is None for v in r.values()):
            unusable("row %d has fewer fields than the header" % n)

    problems = []

    # 1. provenance: one value per column, never empty
    for column in PROVENANCE_COLUMNS:
        values = {(r.get(column) or "").strip() for r in rows}
        if "" in values:
            problems.append("%s has an empty value" % column)
            continue
        if len(values) != 1:
            problems.append("%s has %d different values (%s)"
                            % (column, len(values), sorted(values)))
    run_ids = {(r.get("run_id") or "").strip() for r in rows}
    if run_ids and run_ids != {s["campaign_id"]}:
        problems.append("run_id %s does not match campaign_id %r"
                        % (sorted(run_ids), s["campaign_id"]))
    exe_shas = {(r.get("exe_sha") or "").strip() for r in rows}
    if exe_shas and exe_shas != {expected_exe}:
        problems.append("exe_sha %s does not match the current binary %s"
                        % (sorted(exe_shas), expected_exe))
    fx_shas = {(r.get("fixtures_sha") or "").strip() for r in rows}
    if fx_shas and fx_shas != {expected_fx}:
        problems.append("fixtures_sha %s does not match the campaign definition %s"
                        % (sorted(fx_shas), expected_fx))

    # 2. every timing cell is a real positive number
    for n, r in enumerate(rows, 2):
        for column in TIMING_COLUMNS:
            raw = (r.get(column) or "").strip()
            if not raw:
                problems.append("row %d has an empty %s" % (n, column))
                continue
            try:
                value = float(raw)
            except ValueError:
                problems.append("row %d has a non-numeric %s (%r)" % (n, column, raw))
                continue
            if not math.isfinite(value) or value <= 0.0:
                problems.append("row %d has %s=%r, which is not a timing"
                                % (n, column, raw))

    # 3. shape: per-condition counts, unique slots, no repeated measurement
    counts = {cond: 0 for cond in CONDITIONS}
    slots = set()
    signatures = set()
    for n, r in enumerate(rows, 2):
        cond = (r.get("cond") or "").strip()
        if cond not in CONDITIONS:
            problems.append("row %d has an unknown condition %r" % (n, cond))
            continue
        counts[cond] += 1
        slot = ((r.get("round") or "").strip(), (r.get("pos") or "").strip())
        if slot in slots:
            problems.append("duplicate measurement slot round=%s pos=%s" % slot)
        slots.add(slot)
        # two measurements rarely agree to 0.1 ms; an exact pair is a copy
        signature = (cond, (r.get("S2") or "").strip(), (r.get("S4") or "").strip())
        if signature in signatures:
            problems.append("repeated S2/S4 pair in %s: %s / %s" % signature)
        signatures.add(signature)

    rounds = s["rounds"]
    for cond, count in counts.items():
        if count != rounds:
            problems.append("condition %s has %d rows, expected %d" % (cond, count, rounds))

    result = {
        "csv": args.csv,
        "rows": len(rows),
        "campaign_id": s["campaign_id"],
        "exe_sha": expected_exe,
        "fixtures_sha": expected_fx,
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
        print("fixtures_sha :", result["fixtures_sha"])
        print("per condition:", counts)
        if problems:
            for p in problems:
                print("  PROBLEM:", p)
        else:
            print("provenance   : OK")

    raise SystemExit(0 if not problems else 1)


if __name__ == "__main__":
    main()
