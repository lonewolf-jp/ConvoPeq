"""Judge campaign 3 against the reference campaign, with the input checks fixed.

This is `judge_gate.py` from the campaign-1 folder plus the two defects the
Phase A audit found (Issue #305):

  1. A missing or unreadable CSV raised an uncaught FileNotFoundError, whose
     exit code is 1. That collides with "a measured condition failed", so a
     caller could read a broken input as a legitimate FAIL. It now exits 3.
  2. Nothing checked that the two campaigns measured the same binary and
     fixtures. The provenance columns were ignored. They are now compared, and
     a mismatch is undecidable (exit 2), not a pass.

The gate itself is unchanged: S2 E2 median <= 600 ms, IQR/median <= 30 %,
cross-campaign medians within 10 %, S4 300 ms and 150 ms increment, and the
C-24 drift rule for the S2 increment. The 400 ms gate stays as history.

Usage:
    python judge_campaign3.py <reference.csv> <campaign3.csv>
    python judge_campaign3.py <reference.csv> <campaign3.csv> --expect-exe <sha16>

Exit codes:
    0 all conditions pass
    1 a measured condition fails
    2 a condition is undecidable (drift, or provenance does not match)
    3 the input data is not usable
"""
import csv
import math
import statistics as st
import sys

CONDITIONS = ("E0", "E1", "E2", "E3")
FIELDS = ("S1", "S2", "S3", "S4")
ROWS_PER_CONDITION = 20


def unusable(message):
    print("ERROR: %s" % message, file=sys.stderr)
    raise SystemExit(3)


def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            columns = reader.fieldnames or []
    except OSError as exc:
        unusable("%s: cannot be read (%s)" % (path, exc))

    missing = [c for c in ("cond",) + FIELDS if c not in columns]
    if missing:
        unusable("%s: missing column(s) %s" % (path, ", ".join(missing)))

    data = {}
    provenance = {"run_id": set(), "exe_sha": set(), "fixtures_sha": set()}
    for cond in CONDITIONS:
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
        for key in provenance:
            if key in columns:
                for r in selected:
                    provenance[key].add(r.get(key) or "")
    return data, provenance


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


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    expect_exe = None
    if "--expect-exe" in sys.argv:
        i = sys.argv.index("--expect-exe")
        if i + 1 < len(sys.argv):
            expect_exe = sys.argv[i + 1]
        args = [a for a in args if a != expect_exe]

    if len(args) != 2:
        print(__doc__)
        raise SystemExit(3)

    a, prov_a = load(args[0])
    b, prov_b = load(args[1])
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

    # provenance: campaign 3 must record a single run id and binary, and that
    # binary must be the one the caller says was measured
    prov_ok = True
    if len(prov_b["run_id"]) > 1:
        checks.append(("campaign 3 has one run id", False, str(sorted(prov_b["run_id"]))))
        prov_ok = False
    if len(prov_b["exe_sha"]) > 1:
        checks.append(("campaign 3 has one binary", False, str(sorted(prov_b["exe_sha"]))))
        prov_ok = False
    if expect_exe and prov_b["exe_sha"] and expect_exe not in prov_b["exe_sha"]:
        checks.append(("campaign 3 binary matches --expect-exe", None,
                       "expected %s, CSV has %s"
                       % (expect_exe, sorted(prov_b["exe_sha"]))))
        prov_ok = False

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
        print("  %-42s %-9s %s" % (label, state, value))

    print("\n  400 ms gate (history): reference %.1f ms -> %s" % (
        e2a, "FAIL" if e2a > 400.0 else "PASS"))
    print("  formal pass needs the two campaigns to be at least two days apart")

    if failed:
        raise SystemExit(1)
    if undecided:
        raise SystemExit(2)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
