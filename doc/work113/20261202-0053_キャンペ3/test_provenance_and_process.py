"""Provenance checks and process-failure handling for campaign 3.

Two things are tested here:

  1. `verify_provenance.py` must refuse a CSV whose binary or fixtures differ
     from the campaign definition. `judge_gate.py` cannot see this.
  2. `campaign3.py` must never report a completed campaign when the measurement
     process crashes, times out, or produces no trace file.

Usage:  python test_provenance_and_process.py
Exit:   0 every case behaved as required, 1 otherwise
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign3  # noqa: E402

SANDBOX = os.path.join(HERE, "test-prov-sandbox")
SETTINGS = os.path.join(HERE, "settings.json")
COLS = campaign3.COLUMNS
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def make_csv(path, run_id, exe_sha, fx_sha, rounds=20, s2base=550.0):
    lines = [",".join(COLS)]
    n = 0
    for r in range(1, rounds + 1):
        for pos, cond in enumerate(campaign3.CONDITIONS, 1):
            n += 1
            row = {c: "0" for c in COLS}
            row.update({
                "round": str(r), "pos": str(pos), "cond": cond,
                "S1": "1700.0", "S2": "%.1f" % (s2base + n * 0.7),
                "S3": "400.0", "S4": "30.0",
                "S2_noise": "0.1", "S2_close": "0.0", "S2_file": "0.1",
                "S2_parse": "0.5", "S2_init": "500.0", "S2_prep": "60.0",
                "S2_channel": "0.0", "S2_restore": "20.0",
                "S2_final_rebuild": "30.0", "S2_cpu": "300.0", "init_cpu": "280.0",
                "nsl": "0", "nsl_sha": "", "ls": "0", "ls_sha": "",
                "ds_sha": "a101915f8ae34a1b",
                "run_id": run_id, "exe_sha": exe_sha, "fixtures_sha": fx_sha,
            })
            lines.append(",".join(row[c] for c in COLS))
    io.open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")


def run_verify(csv_path, settings_path):
    r = subprocess.run([sys.executable, os.path.join(HERE, "verify_provenance.py"),
                        "--csv", csv_path, "--settings", settings_path],
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=180)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    with io.open(SETTINGS, encoding="utf-8") as fh:
        s = json.load(fh)
    exe_sha = sha16(s["exe"])
    fx_sha = ";".join("%s=%s" % (k, s["fixtures"][k]) for k in sorted(s["fixtures"]))

    # ---- provenance
    good = os.path.join(SANDBOX, "good.csv")
    make_csv(good, s["campaign_id"], exe_sha, fx_sha)
    rc, out = run_verify(good, SETTINGS)
    record("matching provenance accepted", rc == 0, "rc=%d" % rc)

    wrong_exe = os.path.join(SANDBOX, "wrong-exe.csv")
    make_csv(wrong_exe, s["campaign_id"], "deadbeefdeadbeef", fx_sha)
    rc, out = run_verify(wrong_exe, SETTINGS)
    record("wrong binary rejected", rc == 1, "rc=%d" % rc)

    wrong_fx = os.path.join(SANDBOX, "wrong-fx.csv")
    make_csv(wrong_fx, s["campaign_id"], exe_sha, "device_settings.xml=0000000000000000")
    rc, out = run_verify(wrong_fx, SETTINGS)
    record("wrong fixtures rejected", rc == 1, "rc=%d" % rc)

    wrong_run = os.path.join(SANDBOX, "wrong-run.csv")
    make_csv(wrong_run, "some-other-run", exe_sha, fx_sha)
    rc, out = run_verify(wrong_run, SETTINGS)
    record("wrong run id rejected", rc == 1, "rc=%d" % rc)

    # mixed provenance inside one file
    mixed = os.path.join(SANDBOX, "mixed.csv")
    make_csv(mixed, s["campaign_id"], exe_sha, fx_sha)
    lines = io.open(mixed, encoding="utf-8").read().splitlines()
    parts = lines[1].split(",")
    parts[COLS.index("exe_sha")] = "aaaaaaaaaaaaaaaa"
    lines[1] = ",".join(parts)
    io.open(mixed, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    rc, out = run_verify(mixed, SETTINGS)
    record("two binaries in one CSV rejected", rc == 1, "rc=%d" % rc)

    # duplicate measurements
    dup = os.path.join(SANDBOX, "dup.csv")
    make_csv(dup, s["campaign_id"], exe_sha, fx_sha)
    lines = io.open(dup, encoding="utf-8").read().splitlines()
    parts = lines[2].split(",")
    parts[COLS.index("round")] = "1"
    parts[COLS.index("pos")] = "1"
    lines[2] = ",".join(parts)
    io.open(dup, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    rc, out = run_verify(dup, SETTINGS)
    record("duplicate round/pos rejected", rc == 1, "rc=%d" % rc)

    # repeated values within the same condition: two runs almost never agree to 0.1 ms
    rep = os.path.join(SANDBOX, "repeat.csv")
    make_csv(rep, s["campaign_id"], exe_sha, fx_sha)
    lines = io.open(rep, encoding="utf-8").read().splitlines()
    e0 = [i for i, l in enumerate(lines)
          if l.split(",")[COLS.index("cond")] == "E0"][:2]
    a = lines[e0[0]].split(",")
    b = lines[e0[1]].split(",")
    b[COLS.index("S2")] = a[COLS.index("S2")]
    b[COLS.index("S4")] = a[COLS.index("S4")]
    lines[e0[1]] = ",".join(b)
    io.open(rep, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    rc, out = run_verify(rep, SETTINGS)
    record("repeated S2/S4 within a condition flagged", rc == 1, "rc=%d" % rc)

    # short file
    short = os.path.join(SANDBOX, "short.csv")
    make_csv(short, s["campaign_id"], exe_sha, fx_sha, rounds=5)
    rc, out = run_verify(short, SETTINGS)
    record("wrong row count rejected", rc == 1, "rc=%d" % rc)

    # missing file
    rc, out = run_verify(os.path.join(SANDBOX, "none.csv"), SETTINGS)
    record("missing CSV rejected", rc in (1, 3), "rc=%d" % rc)

    # ---- process failure handling
    # a binary that exits non-zero
    fake_dir = os.path.join(SANDBOX, "fake")
    os.makedirs(fake_dir, exist_ok=True)
    bad_exe = os.path.join(fake_dir, "crash.exe")
    io.open(bad_exe, "wb").write(b"MZ")  # not a real executable

    s2 = dict(s)
    s2.update({
        "exe": bad_exe,
        "work_dir": os.path.join(SANDBOX, "work2"),
        "appdata_dir": os.path.join(SANDBOX, "appdata2"),
        "log_file": os.path.join(SANDBOX, "work2", "log.txt"),
        "out_csv": os.path.join(SANDBOX, "out2.csv"),
        "rounds": 1,
        "earliest_start": "2026-01-01 00:00",
        "timeout_seconds": 10,
    })
    p2 = os.path.join(SANDBOX, "settings-crash.json")
    io.open(p2, "w", encoding="utf-8").write(json.dumps(s2, ensure_ascii=False, indent=1))

    r = subprocess.run([sys.executable, os.path.join(HERE, "campaign3.py"),
                        "--settings", p2, "--run"],
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=180)
    crashed_ok = r.returncode == 2 and not os.path.exists(s2["out_csv"])
    record("process failure never finalises a CSV", crashed_ok,
           "rc=%d out_exists=%s" % (r.returncode, os.path.exists(s2["out_csv"])))
    detail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    if detail:
        record("failure explains itself", "STOP:" in "\n".join(detail), detail[-1][:80])

    failures = [x for x in results if not x[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-44s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
