"""Judge campaign 3 against the reference campaign.

This is `judge_gate.py` with the input handling fixed. The gate itself is
unchanged: S2 E2 median <= 600 ms, IQR/median <= 30 %, cross-campaign medians
within 10 %, S4 300 ms and 150 ms increment, and the C-24 drift rule for the S2
increment. The 400 ms gate stays as history.

What is different from judge_gate.py, and why:

  1. A missing or unreadable CSV raised an uncaught FileNotFoundError, whose
     exit code is 1. That collides with "a measured condition failed", so a
     caller could read a broken input as a legitimate FAIL. It now exits 3.
  2. judge_gate.py reads only `cond` and `S1`..`S4`, so it cannot tell whether
     the rows came from the binary and fixtures the campaign claims. With the
     --expect-* options the provenance columns are mandatory and must match.
  3. A provenance column that is present but empty used to satisfy every check,
     because an empty string is a member of the set of observed values. Missing,
     empty and mixed provenance are now all failures.

Exit codes:
    0 all conditions pass
    1 a measured condition or a provenance claim fails
    2 a condition is undecidable (drift)
    3 the input data is not usable (missing file, missing column, bad number,
      malformed fixture fingerprint)

Usage:
    python judge_campaign3.py <reference.csv> <campaign3.csv>
    python judge_campaign3.py <reference.csv> <campaign3.csv> \\
        --expect-exe <sha16> --expect-fixtures <fingerprint> \\
        --expect-run-id <id> --expect-rows <n>

Without --expect-* the CSV must still carry every provenance column with a
non-empty value, so an incomplete file is never judged.
"""
import csv
import math
import statistics as st
import sys

CONDITIONS = ("E0", "E1", "E2", "E3")
FIELDS = ("S1", "S2", "S3", "S4")
ROWS_PER_CONDITION = 20
PROVENANCE = ("run_id", "exe_sha", "fixtures_sha")


def unusable(message):
    print("ERROR: %s" % message, file=sys.stderr)
    raise SystemExit(3)


def usage(message=None):
    if message:
        print("ERROR: %s" % message, file=sys.stderr)
    print(__doc__)
    raise SystemExit(3)


def parse_args(argv):
    """Split positional paths from the --expect-* options."""
    opts = {}
    positional = []
    known = {"--expect-exe": "exe", "--expect-fixtures": "fixtures",
             "--expect-run-id": "run_id", "--expect-rows": "rows"}
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in known:
            if i + 1 >= len(argv):
                usage("%s needs a value" % token)
            opts[known[token]] = argv[i + 1]
            i += 2
            continue
        if token.startswith("--"):
            usage("unknown option %s" % token)
        positional.append(token)
        i += 1
    if len(positional) != 2:
        usage("expected exactly two CSV paths")
    if "rows" in opts:
        try:
            opts["rows"] = int(opts["rows"])
        except ValueError:
            usage("--expect-rows must be an integer")
    return positional[0], positional[1], opts


def load(path):
    """Read a CSV and return its timings plus its provenance, or exit 3."""
    try:
        # newline="" is the csv module's contract: without it a CRLF file can
        # leave a stray \r in the last field read in text mode.
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            columns = reader.fieldnames or []
    except OSError as exc:
        unusable("%s: cannot be read (%s)" % (path, exc))
    except csv.Error as exc:
        unusable("%s: not valid CSV (%s)" % (path, exc))
    except UnicodeDecodeError as exc:
        unusable("%s: not UTF-8 (%s)" % (path, exc))

    missing = [c for c in ("cond",) + FIELDS if c not in columns]
    if missing:
        unusable("%s: missing column(s) %s" % (path, ", ".join(missing)))

    if not columns:
        unusable("%s: the CSV has no header" % path)
    if any(not (c or "").strip() for c in columns):
        unusable("%s: the CSV header has a blank column name" % path)
    if len(set(columns)) != len(columns):
        unusable("%s: the CSV header repeats a column name" % path)

    for n, r in enumerate(rows, 2):
        if None in r:
            unusable("%s: row %d has more fields than the header" % (path, n))
        if any(v is None for v in r.values()):
            unusable("%s: row %d has fewer fields than the header" % (path, n))

    data = {}
    provenance = {key: set() for key in PROVENANCE}
    # The same exact value is used for the unknown-condition check and for the
    # row selection below. No whitespace normalisation: " E0 " is not "E0",
    # and accepting it here while the selection ignored it would report the
    # wrong reason (a short condition instead of the bad value).
    raw_conds = [r.get("cond") for r in rows]
    unknown = sorted({c for c in raw_conds if c not in CONDITIONS},
                     key=lambda c: (c is None, str(c)))
    if unknown:
        unusable("%s: unknown condition(s) in the data: %s"
                 % (path, ", ".join(repr(c) for c in unknown)))
    for cond in CONDITIONS:
        # Exact match, deliberately without .strip(): see the check above.
        selected = [r for r in rows if r.get("cond") == cond]
        if len(selected) != ROWS_PER_CONDITION:
            unusable("%s: %s has %d rows, expected %d"
                     % (path, cond, len(selected), ROWS_PER_CONDITION))
        data[cond] = {}
        for field in FIELDS:
            values = []
            for r in selected:
                try:
                    v = float(r[field])
                except (TypeError, ValueError):
                    unusable("%s: %s %s is not a number" % (path, cond, field))
                # campaign.py writes -1.0 when a timing mark is missing
                if not math.isfinite(v) or v <= 0.0:
                    unusable("%s: %s %s has a missing or invalid timing (%r)"
                             % (path, cond, field, r[field]))
                values.append(v)
            data[cond][field] = values

    # provenance is collected from every row, so a column that is present in the
    # header but empty in the data is visible as the empty string
    for key in PROVENANCE:
        if key in columns:
            provenance[key] = {(r.get(key) or "").strip() for r in rows}
        else:
            provenance[key] = None  # absent column
    return data, provenance, rows, columns


def med(v):
    return st.median(v)


def p95(v):
    s = sorted(v)
    return s[math.ceil(0.95 * len(s)) - 1]


def iqr_over_med(v):
    s = sorted(v)
    n = len(s)
    return (st.median(s[(n + 1) // 2:]) - st.median(s[:n // 2])) / st.median(s)


def half_drift(v):
    return med(v[10:]) - med(v[:10])


def regression_drift(v):
    n = len(v)
    xs = list(range(n))
    mean_x = (n - 1) / 2.0
    mean_y = sum(v) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, v))
    slope = sxy / sxx if sxx else 0.0
    return slope * (n - 1)


def drift(v):
    return max(abs(half_drift(v)), abs(regression_drift(v)))


def report(name, data):
    print("== %s" % name)
    for cond in CONDITIONS:
        v = data[cond]["S2"]
        print("  S2 %s median=%.1f p95=%.1f IQR/median=%.1f%% max=%.1f" % (
            cond, med(v), p95(v), 100 * iqr_over_med(v), max(v)))
    print("  S4 E2 median=%.1f p95=%.1f" % (med(data["E2"]["S4"]), p95(data["E2"]["S4"])))


def parse_fixture_fingerprint(text):
    """'a=0123456789abcdef;b=...' -> {'a': '0123456789abcdef', ...}.

    Every part must be name=16 lowercase hex digits. A part without '=', an
    empty name, a short/long or non-hex digest, or a repeated name is rejected:
    accepting it would let a malformed claim skip the fixture comparison.
    """
    out = {}
    problems = []
    for part in (text or "").split(";"):
        if not part.strip():
            continue
        name, sep, digest = part.partition("=")
        name = name.strip()
        digest = digest.strip()
        if not sep or not name:
            problems.append("no name=digest form in %r" % part.strip())
        elif len(digest) != 16 or any(c not in "0123456789abcdef" for c in digest):
            problems.append("%s has %r, not 16 lowercase hex digits"
                            % (name, digest))
        elif name in out:
            problems.append("%s is defined more than once" % name)
        else:
            out[name] = digest
    if problems:
        raise ValueError("; ".join(problems))
    return out


FIXTURE_COLUMNS = ("ds_sha", "ls_sha", "nsl_sha")

# Which fixture each condition must carry. device_settings.xml is restored for
# every condition; learned_state.xml only for E1/E3; noise_shaper_learn.xml only
# for E2/E3. This is campaign.py's prepare() rule, stated once.
FIXTURE_RULES = {
    "ds_sha": ("device_settings.xml", lambda cond: True),
    "ls_sha": ("learned_state.xml", lambda cond: cond in ("E1", "E3")),
    "nsl_sha": ("noise_shaper_learn.xml", lambda cond: cond in ("E2", "E3")),
}


def check_fixture_definition(expected):
    """The declared fixture set must define all three files.

    A definition that omits one would otherwise make its column unchecked.
    """
    problems = []
    for column, (name, _) in FIXTURE_RULES.items():
        if not expected.get(name):
            problems.append("%s is not defined in fixtures_sha, so %s cannot be "
                            "verified" % (name, column))
    return problems


def check_row_fixtures(path, rows, expected, columns):
    """The files actually restored for each condition must be the declared ones.

    fixtures_sha says which fixtures the campaign intended to use. Those columns
    say which files each row actually saw. campaign.py copies device_settings.xml
    for every condition, learned_state.xml for E1/E3 and noise_shaper_learn.xml
    for E2/E3, so a row that claims the wrong size or hash did not measure the
    condition it says it did.

    All three columns are required. An earlier version checked a column only if
    it was present, so a CSV that dropped ls_sha passed with that check skipped.
    """
    problems = []

    missing = [c for c in FIXTURE_COLUMNS if c not in (columns or [])]
    if missing:
        return ["CSV has no %s column, so the per-row fixtures cannot be verified"
                % ", ".join(missing)]

    problems.extend(check_fixture_definition(expected))
    if problems:
        return problems

    for n, r in enumerate(rows, 2):
        cond = (r.get("cond") or "").strip()
        if cond not in CONDITIONS:
            problems.append("row %d has an unknown condition %r" % (n, cond))
            continue

        for column, (name, wanted) in FIXTURE_RULES.items():
            got = (r.get(column) or "").strip()
            should_carry = wanted(cond)
            if should_carry:
                if got != expected[name]:
                    problems.append("row %d (%s) %s=%r, expected %s for %s"
                                    % (n, cond, column, got, expected[name], name))
            elif got:
                problems.append("row %d (%s) must not carry %s, got %r"
                                % (n, cond, name, got))
    return problems


def check_provenance(path, prov, opts, *, mandatory):
    """Return a list of (label, ok, detail) for provenance.

    `mandatory` is the campaign-3 rule: all three columns must exist, every row
    must carry a value, and each column must hold exactly one value. The
    reference files from campaigns 1 and 2 predate these columns, so for them
    the columns are checked only when present - but a column that IS present and
    is empty, or holds more than one value, is still a contradiction.

    A contradiction is a FAIL (exit 1). campaign3.do_judge passes all three
    --expect-* options, so the measured file is always checked against the
    binary, fixtures and run id the settings declare.
    """
    checks = []

    def describe(key):
        if prov[key] is None:
            return "absent"
        return ", ".join(sorted(repr(v) for v in prov[key]))

    for key in PROVENANCE:
        observed = prov[key]
        label = "provenance %s" % key

        if observed is None:
            if mandatory:
                checks.append((label + " present", False, "column is missing"))
            continue

        if "" in observed:
            checks.append((label + " non-empty", False,
                           "an empty value is recorded (%s)" % describe(key)))
            continue

        if len(observed) != 1:
            checks.append((label + " single-valued", False,
                           "%d different values: %s" % (len(observed), describe(key))))
            continue

        expected = opts.get({"run_id": "run_id", "exe_sha": "exe",
                             "fixtures_sha": "fixtures"}[key])
        if expected is not None:
            matches = observed == {expected}
            checks.append((label + " matches the declared value", matches,
                           "expected %r, CSV has %s" % (expected, describe(key))))
        else:
            checks.append((label + " is well formed", True, describe(key)))

    return checks


def main():
    reference_path, campaign_path, opts = parse_args(sys.argv[1:])

    a, prov_a, _, _ = load(reference_path)
    b, prov_b, b_rows, cols_b = load(campaign_path)

    rows_per_condition = opts.get("rows")
    if rows_per_condition is not None and rows_per_condition != ROWS_PER_CONDITION:
        usage("--expect-rows %d is not the campaign definition (%d)"
              % (rows_per_condition, ROWS_PER_CONDITION))

    report("reference", a)
    report("campaign 3", b)

    e2a, e2b = med(a["E2"]["S2"]), med(b["E2"]["S2"])
    checks = [
        ("S2 E2 median <= 600 (reference)", e2a <= 600.0, "%.1f ms" % e2a),
        ("S2 E2 median <= 600 (campaign 3)", e2b <= 600.0, "%.1f ms" % e2b),
        ("S2 IQR/median <= 30% (reference)", iqr_over_med(a["E2"]["S2"]) <= 0.30,
         "%.1f%%" % (100 * iqr_over_med(a["E2"]["S2"]))),
        ("S2 IQR/median <= 30% (campaign 3)", iqr_over_med(b["E2"]["S2"]) <= 0.30,
         "%.1f%%" % (100 * iqr_over_med(b["E2"]["S2"]))),
        ("campaign medians differ <= 10%", abs(e2a - e2b) <= 0.10 * max(e2a, e2b),
         "%.1f ms (%.1f%%)" % (abs(e2a - e2b), 100 * abs(e2a - e2b) / max(e2a, e2b))),
        ("S4 E2 median <= 300", med(b["E2"]["S4"]) <= 300.0, "%.1f ms" % med(b["E2"]["S4"])),
        ("S4 E2-E0 <= 150", med(b["E2"]["S4"]) - med(b["E0"]["S4"]) <= 150.0,
         "%.1f ms" % (med(b["E2"]["S4"]) - med(b["E0"]["S4"]))),
    ]

    # The reference is an independent record too: it must carry provenance when
    # the file has the columns. campaign236_c2.csv does; the 22-column
    # campaign236.csv does not, so it cannot be used as the reference.
    # The reference is an older record: its provenance columns are checked when
    # present, but they are not required, because campaigns 1 and 2 never wrote
    # them. The measured file must carry all three.
    checks.extend(check_provenance(reference_path, prov_a, {}, mandatory=False))
    checks.extend(check_provenance(campaign_path, prov_b, opts, mandatory=True))

    # The per-row fixture check runs whether or not --expect-fixtures was given.
    # Without it, the declared set comes from the measured file's own
    # fixtures_sha; with it, from the caller. Either way the three columns must
    # exist and every row must match, so a CSV cannot drop a column to skip the
    # check.
    declared = opts.get("fixtures")
    if declared is None:
        observed = prov_b.get("fixtures_sha") or set()
        if len(observed) == 1:
            declared = next(iter(observed))
    if declared:
        try:
            expected_fixtures = parse_fixture_fingerprint(declared)
        except ValueError as exc:
            unusable("fixtures_sha is not a name=sha16;name=sha16 fingerprint: %s"
                     % exc)
        if not expected_fixtures:
            usage("fixtures_sha is not a name=sha16;name=sha16 fingerprint")
        row_problems = check_row_fixtures(campaign_path, b_rows,
                                          expected_fixtures, cols_b)
        checks.append(("each row used the declared fixtures",
                       not row_problems,
                       "OK" if not row_problems
                       else "; ".join(row_problems[:4])))
    else:
        checks.append(("each row used the declared fixtures", False,
                       "fixtures_sha does not identify one fixture set"))

    inc = med(b["E2"]["S2"]) - med(b["E0"]["S2"])
    dr = max(drift(b["E2"]["S2"]), drift(b["E0"]["S2"]))
    print("  S2 drift (campaign 3): E2 half=%.1f reg=%.1f | E0 half=%.1f reg=%.1f"
          % (half_drift(b["E2"]["S2"]), regression_drift(b["E2"]["S2"]),
             half_drift(b["E0"]["S2"]), regression_drift(b["E0"]["S2"])))
    if dr > 0.2 * abs(inc):
        checks.append(("S2 E2-E0 verdict", None,
                       "%.1f ms, undecidable (drift %.1f ms > 20%% of %.1f ms)"
                       % (inc, dr, abs(inc))))
    else:
        checks.append(("S2 E2-E0 <= 300", inc <= 300.0, "%.1f ms" % inc))

    print("\n== gate")
    failed = False
    undecided = False
    for label, passed, value in checks:
        state = "PASS" if passed else ("UNDECIDED" if passed is None else "FAIL")
        if passed is False:
            failed = True
        elif passed is None:
            undecided = True
        print("  %-46s %-9s %s" % (label, state, value))

    print("\n  400 ms gate (history): reference %.1f ms -> %s" % (
        e2a, "FAIL" if e2a > 400.0 else "PASS"))
    print("  formal pass needs the two campaigns to be at least two days apart")

    if failed:
        print("\nVERDICT: FAIL", file=sys.stderr)
        raise SystemExit(1)
    if undecided:
        print("\nVERDICT: UNDECIDED", file=sys.stderr)
        raise SystemExit(2)
    print("\nVERDICT: PASS", file=sys.stderr)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
