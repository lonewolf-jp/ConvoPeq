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
import re
import sys

CONDITIONS = ("E0", "E1", "E2", "E3")

# The runner owns the fixture contract; importing it keeps the two scripts from
# disagreeing about which files are required.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campaign3  # noqa: E402

# Every column this script touches. S2 and S4 are read for the repeated-value
# check, so they are required here; the old list omitted them and would have
# raised KeyError on a CSV that lacked them.
CORE_COLUMNS = (
    "round", "pos", "cond",
    "nsl", "nsl_sha", "ls", "ls_sha", "ds_sha",
    "run_id", "exe_sha", "fixtures_sha",
)
FIXTURE_COLUMNS = ("nsl_sha", "ls_sha", "ds_sha")
SIGNATURE_COLUMNS = (
    "S1", "S2", "S3", "S4", "S2_noise", "S2_close", "S2_file", "S2_parse",
    "S2_init", "S2_prep", "S2_channel", "S2_restore", "S2_final_rebuild",
    "S2_cpu", "init_cpu", "nsl", "ls",
)
# The docstring promises that every column read is required; the signature
# columns are read, so they are required too. dict.fromkeys keeps the order and
# drops the overlap with CORE_COLUMNS.
REQUIRED_COLUMNS = tuple(dict.fromkeys(
    CORE_COLUMNS + SIGNATURE_COLUMNS + ("round", "pos", "wall_s")))
PROVENANCE_COLUMNS = ("run_id", "exe_sha", "fixtures_sha")
TIMING_COLUMNS = ("S1", "S2", "S3", "S4")
# round / pos / wall_s plus every signature column is numeric.
REQUIRED_NUMERIC = tuple(c for c in REQUIRED_COLUMNS
                         if c not in PROVENANCE_COLUMNS + FIXTURE_COLUMNS
                         and c != "cond")

# The same value contract campaign3.validate_csv applies to each numeric column.
# The zero-allowed sets are taken from campaign3, and wall_s uses
# campaign3.wall_seconds_acceptable, so a change there cannot leave this script
# silently behind.
ZERO_ALLOWED = campaign3.ZERO_ALLOWED
CPU_FIELDS = campaign3.CPU_FIELDS


def _reject_constant(name):
    """float() accepts 'nan'/'inf'; a measurement column must not."""
    raise ValueError("non-finite value %s" % name)


def _parse_finite_number(raw):
    """(value, error). Only a finite float is accepted; bool-like text is not."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, "is not a number (%r)" % (raw,)
    if not math.isfinite(value):
        return None, "is not finite (%r)" % (raw,)
    return value, None


def _parse_positive_int(raw, low, high):
    """A plain decimal integer in low..high, without a sign or leading zero."""
    text = (raw or "").strip()
    if not re.match(r"^[1-9][0-9]*$", text):
        return None, "is not a plain positive integer (%r)" % (raw,)
    value = int(text)
    if not low <= value <= high:
        return None, "is %d, outside %d..%d" % (value, low, high)
    return value, None


def _check_numbers(row, n, problems, rounds, timeout_seconds):
    """Every numeric cell, with the same contract the runner validates."""
    for column in REQUIRED_NUMERIC:
        raw = (row.get(column) or "").strip()
        if not raw:
            problems.append("row %d has an empty %s" % (n, column))
            continue
        if column in ("round", "pos"):
            value, error = _parse_positive_int(
                raw, 1, rounds if column == "round" else 4)
            if error:
                problems.append("row %d %s %s" % (n, column, error))
            continue
        value, error = _parse_finite_number(raw)
        if error:
            problems.append("row %d %s %s" % (n, column, error))
            continue
        if column == "wall_s":
            # The producer's own contract, not a second copy of the bounds.
            if not campaign3.wall_seconds_acceptable(value, timeout_seconds):
                problems.append(
                    "row %d has wall_s=%r, outside (0, %.1f] for a %ss timeout"
                    % (n, raw, campaign3.wall_upper_bound(timeout_seconds),
                       timeout_seconds))
        elif column in ("nsl", "ls"):
            if value < 0.0:
                problems.append("row %d has %s=%r; a fixture size must be "
                                "finite and non-negative" % (n, column, raw))
        elif column in ZERO_ALLOWED or column in CPU_FIELDS:
            if value < 0.0:
                problems.append("row %d has a negative %s (%r)"
                                % (n, column, raw))
        elif value <= 0.0:
            problems.append("row %d has %s=%r; a missing mark is not a timing"
                            % (n, column, raw))


def sha16(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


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
            # Python's JSON parser accepts NaN / Infinity / -Infinity by
            # default. A measurement setting must be a real number, so these are
            # rejected during parsing rather than after the fact.
            s = json.load(fh, parse_constant=_reject_constant)
    except OSError as exc:
        unusable("settings cannot be read (%s): %s" % (args.settings, exc))
    except UnicodeDecodeError as exc:
        unusable("settings is not UTF-8 (%s): %s" % (args.settings, exc))
    except ValueError as exc:
        unusable("settings is not valid JSON: %s" % exc)
    if not isinstance(s, dict):
        unusable("settings must be a JSON object, got %s" % type(s).__name__)
    for key in ("campaign_id", "exe", "fixtures", "rounds", "fixtures_dir",
                "timeout_seconds"):
        if key not in s:
            unusable("settings has no %r" % key)

    if not isinstance(s["campaign_id"], str) or not s["campaign_id"].strip():
        unusable("settings 'campaign_id' must be a non-empty string")
    if not isinstance(s["exe"], str) or not s["exe"].strip():
        unusable("settings 'exe' must be a non-empty string")
    if not isinstance(s["fixtures_dir"], str) or not s["fixtures_dir"].strip():
        unusable("settings 'fixtures_dir' must be a non-empty string, got %r"
                 % (s["fixtures_dir"],))

    # The fixture definition is checked with the runner's own function, so the
    # required set cannot drift between the two scripts. A missing fixture is
    # reported here, not as a KeyError later when the fingerprint is built.
    fixture_problems = campaign3.check_fixture_definition(s["fixtures"])
    if fixture_problems:
        unusable("settings fixtures are not usable - "
                 + "; ".join(fixture_problems))

    if isinstance(s["rounds"], bool) or not isinstance(s["rounds"], int) \
            or s["rounds"] <= 0:
        unusable("settings 'rounds' must be a positive integer, got %r"
                 % (s["rounds"],))

    timeout = s.get("timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int) \
            or not 1 <= timeout <= 3600:
        unusable("settings 'timeout_seconds' must be an integer in 1..3600, "
                 "got %r" % (timeout,))

    if not os.path.isfile(s["exe"]):
        unusable("measurement binary is gone: %s" % s["exe"])
    if not os.path.isdir(s["fixtures_dir"]):
        unusable("fixtures directory is gone: %s" % s["fixtures_dir"])
    try:
        expected_exe = sha16(s["exe"])
    except OSError as exc:
        unusable("cannot hash the measurement binary (%s): %s" % (s["exe"], exc))
    expected_fx = ";".join("%s=%s" % (k, s["fixtures"][k]) for k in sorted(s["fixtures"]))

    # The settings fingerprint is only a claim until the files are hashed. The
    # fixtures_dir argument exists for this check; without it the script would
    # certify a CSV against a remembered value.
    pre_problems = []
    for name, digest in sorted(s["fixtures"].items()):
        p = os.path.join(s["fixtures_dir"], name)
        if not os.path.isfile(p):
            unusable("fixture is gone: %s" % p)
        try:
            actual = sha16(p)
        except OSError as exc:
            unusable("cannot hash the fixture %s: %s" % (p, exc))
        if actual != digest:
            pre_problems.append(
                "fixture %s does not match the settings: expected %s, found %s"
                % (name, digest, actual))

    try:
        # newline="" is what the csv module requires: without it a CRLF file
        # read in text mode can hide a stray \r inside the last field.
        with io.open(args.csv, encoding="utf-8", newline="") as fh:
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

    if None in columns or any(not c.strip() for c in columns):
        unusable("the CSV header has an empty or blank column name")
    if len(set(columns)) != len(columns):
        unusable("the CSV header repeats a column name")

    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        unusable("CSV is missing required column(s): %s" % ", ".join(missing))

    for n, r in enumerate(rows, 2):
        if None in r:
            unusable("row %d has more fields than the header" % n)
        if any(v is None for v in r.values()):
            unusable("row %d has fewer fields than the header" % n)

    problems = list(pre_problems)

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

    # 2. every numeric cell, with the runner's contract: signature and timing
    #    columns must be positive (or non-negative where the runner allows 0),
    #    round/pos must be plain integers in range, and NaN/Inf/text is refused.
    for n, r in enumerate(rows, 2):
        _check_numbers(r, n, problems, s["rounds"], timeout)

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

        # A repeated measurement is a duplicate only when the whole row agrees.
        # Comparing S2/S4 alone can flag two honest rows that round to the same
        # 0.1 ms values; the full timing and fixture signature cannot.
        signature = tuple((r.get(c) or "").strip()
                          for c in SIGNATURE_COLUMNS + FIXTURE_COLUMNS + ("cond",))
        if signature in signatures:
            problems.append(
                "row %d repeats every timing and fixture value of an earlier row"
                % n)
        signatures.add(signature)

        if (r.get("ds_sha") or "").strip() != s["fixtures"]["device_settings.xml"]:
            problems.append("row %d ds_sha does not match device_settings.xml" % n)
        for column, name, present in (
                ("ls_sha", "learned_state.xml", cond in ("E1", "E3")),
                ("nsl_sha", "noise_shaper_learn.xml", cond in ("E2", "E3"))):
            got = (r.get(column) or "").strip()
            if present and got != s["fixtures"][name]:
                problems.append("row %d (%s) %s does not match %s"
                                % (n, cond, column, name))
            if not present and got:
                problems.append("row %d (%s) carries %s but the condition does not"
                                % (n, cond, name))
        try:
            nsl = float((r.get("nsl") or "").strip())
            ls = float((r.get("ls") or "").strip())
        except ValueError:
            problems.append("row %d has a non-numeric fixture size" % n)
        else:
            if not math.isfinite(nsl) or nsl < 0.0:
                problems.append("row %d has nsl=%r; a fixture size must be "
                                "finite and non-negative" % (n, nsl))
            elif (cond in ("E2", "E3")) != (nsl > 0.0):
                problems.append("row %d (%s) nsl does not match the fixture set"
                                % (n, cond))
            if not math.isfinite(ls) or ls < 0.0:
                problems.append("row %d has ls=%r; a fixture size must be "
                                "finite and non-negative" % (n, ls))
            elif (cond in ("E1", "E3")) != (ls > 0.0):
                problems.append("row %d (%s) ls does not match the fixture set"
                                % (n, cond))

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
