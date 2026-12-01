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


def build_rows(run_id, exe_sha, fx_sha, rounds=20):
    lines = [",".join(COLS)]
    n = 0
    for r in range(1, rounds + 1):
        for pos, cond in enumerate(CONDS, 1):
            n += 1
            vals = {c: "0" for c in COLS}
            vals.update({
                "round": str(r), "pos": str(pos), "cond": cond,
                "S1": "1700.0", "S2": "%.1f" % (550.0 + n * 0.7),
                "S3": "400.0", "S4": "30.0",
                "S2_noise": "3.9", "S2_close": "0.0", "S2_file": "0.1",
                "S2_parse": "0.4", "S2_init": "500.0", "S2_prep": "50.0",
                "S2_channel": "0.0", "S2_restore": "15.0",
                "S2_final_rebuild": "30.0", "S2_cpu": "300.0", "init_cpu": "280.0",
                "nsl": "0", "nsl_sha": "", "ls": "0", "ls_sha": "",
                "ds_sha": "a101915f8ae34a1b",
                "run_id": run_id, "exe_sha": exe_sha, "fixtures_sha": fx_sha,
                "wall_s": "2.10",
            })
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
           write_csv("nans4.csv", patch(good, 1, "S4", "abc")), 1, "non-numeric S4")
    expect("negative S1 rejected",
           write_csv("negs1.csv", patch(good, 1, "S1", "-5")), 1, "not a timing")

    # ---- structure
    doubled = list(good) + [good[1]]
    expect("duplicate slot rejected", write_csv("dup.csv", doubled), 1,
           "duplicate measurement slot")

    one_repeat = patch(good, 2, "S2", good[1].split(",")[COLS.index("S2")])
    one_repeat = patch(one_repeat, 2, "S4", good[1].split(",")[COLS.index("S4")])
    one_repeat = patch(one_repeat, 2, "cond", good[1].split(",")[COLS.index("cond")])
    expect("a repeated measurement rejected", write_csv("repeat.csv", one_repeat), 1,
           "repeated S2/S4")

    expect("short file rejected",
           write_csv("short.csv", build_rows(s["campaign_id"], exe_sha, fx, rounds=5)),
           1, "expected 20")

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
         "must be a non-empty object"),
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
