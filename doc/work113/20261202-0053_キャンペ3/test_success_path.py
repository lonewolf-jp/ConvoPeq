"""The success path: a complete 80-row CSV, and the judge reading it.

The failure paths were well covered; this covers what happens when everything
works, which the reviewer flagged as missing.

A real 80-run campaign is not started here. Instead the measurement is replaced
by a fake runner that produces a full set of marks, and the real writer,
validator and judge are exercised on what it produces. That way the writer, the
number formatting and validate_csv are all the ones a campaign would use.

Checks:
  1. 80 rows, 4 conditions x 20, correct Latin-square order.
  2. Every numeric column is written and re-read without corruption.
  3. Sub-0.1 ms values are preserved, not rounded to 0.0.
  4. The zero rule holds: S2_close/S2_channel/S2_cpu/init_cpu may be 0, the
     other intervals may not.
  5. validate_csv accepts the finished file.
  6. judge_campaign3.py judges it and reports a gate result.
  7. Broken variants are still rejected.

Usage:  python test_success_path.py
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

SANDBOX = os.path.join(HERE, "test-success-sandbox")
SETTINGS = os.path.join(HERE, "settings.json")
REFERENCE = os.path.join(os.path.dirname(HERE),
                         "20261122-1944_236ゲート改定", "campaign236_c2.csv")
results = []

# A realistic mark set: S2 ~545 ms, S4 ~33 ms, and one interval deliberately
# below 0.1 ms to prove the writer does not flatten it to 0.0.
QPC = 10_000_000.0 / 1000.0  # ticks per ms on a 10 MHz counter
REF_S2 = {}


def reference_medians():
    import csv
    import statistics
    with io.open(REFERENCE, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for cond in campaign3.CONDITIONS:
        out[cond] = statistics.median(
            float(r["S2"]) for r in rows if r["cond"] == cond)
    return out


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    return ok


def marks_for(cond, n):
    """Timestamps in QPC ticks for one run, shaped like M236Trace output."""
    def at(ms):
        return int(ms * QPC)

    # The marks must be monotonic in the order campaign.py reads them:
    #   s2_begin <= noise/close/file/parse/init/prep/channel <= restore_begin
    #   <= restore_end <= s2_end
    # S2_final_rebuild is restore_end -> s2_end, so restore_end has to come
    # before s2_end or that interval is negative. The internal spans total
    # about 515 ms; each condition's S2 is the reference median, which is
    # larger, so the final rebuild stays positive.
    s2_ms = REF_S2[cond]
    t0 = 1690.0
    return {
        "app_init_start": at(0.0), "app_init_end": at(t0),
        "s2_begin": at(t0),
        "noise_begin": at(t0), "noise_end": at(t0 + 4.0),
        "close_begin": at(t0 + 4.0), "close_end": at(t0 + 4.0),
        "file_begin": at(t0 + 4.0), "file_end": at(t0 + 4.1),
        "parse_begin": at(t0 + 4.1), "parse_end": at(t0 + 4.5),
        "init_begin": at(t0 + 4.5), "init_end": at(t0 + 455.0),
        "prep_begin": at(t0 + 455.0), "prep_end": at(t0 + 505.0),
        "channel_begin": at(t0 + 505.0), "channel_end": at(t0 + 505.0),
        "restore_begin": at(t0 + 505.0), "restore_end": at(t0 + 515.0),
        "s2_end": at(t0 + s2_ms),
        "shutdown_start": at(t0 + s2_ms + 60.0), "shutdown_end": at(t0 + s2_ms + 330.0),
        "s4_begin": at(t0 + s2_ms + 40.0), "s4_end": at(t0 + s2_ms + 73.0),
    }


def write_marks(path, marks):
    lines = []
    for tag, ticks in marks.items():
        # CPU column: thread time in 100 ns units, deliberately 0 for one span
        cpu = 0 if tag in ("s2_begin", "s2_end") else ticks * 10
        lines.append("%s %d %d" % (tag, ticks, cpu))
    io.open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")


def build_finished_csv(path, settings):
    """Write a complete 80-row CSV through the real writer."""
    exe_sha = campaign3.sha16(settings["exe"])
    fx_sha = campaign3.fixtures_fingerprint(settings)
    rows = [campaign3.SQUARE[i] for i in campaign3.ROW_ORDER[:settings["rounds"]]]

    fake_dir = os.path.join(SANDBOX, "traces")
    os.makedirs(fake_dir, exist_ok=True)

    n = 0
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(campaign3.COLUMNS) + "\n")
        for r, order in enumerate(rows):
            for pos, idx in enumerate(order):
                cond = campaign3.CONDITIONS[idx]
                n += 1
                marks = marks_for(cond, n)
                trace = os.path.join(fake_dir, "t_%02d_%d.txt" % (r, pos))
                write_marks(trace, marks)

                marks_in, cpu_in = campaign3.parse_trace(trace)
                missing = campaign3.missing_marks(marks_in)
                if missing:
                    raise AssertionError("fake trace is missing %s" % missing)

                def d(a, b):
                    return (marks_in[b] - marks_in[a]) / QPC

                def dc(a, b):
                    return (cpu_in[b] - cpu_in[a]) / 10000.0

                row = {
                    "round": r + 1, "pos": pos + 1, "cond": cond,
                    "S2_cpu": dc("s2_begin", "s2_end"),
                    "init_cpu": dc("init_begin", "init_end"),
                    "nsl": 278394 if cond in ("E2", "E3") else 0,
                    "nsl_sha": settings["fixtures"]["noise_shaper_learn.xml"]
                               if cond in ("E2", "E3") else "",
                    "ls": 850 if cond in ("E1", "E3") else 0,
                    "ls_sha": settings["fixtures"]["learned_state.xml"]
                              if cond in ("E1", "E3") else "",
                    "ds_sha": settings["fixtures"]["device_settings.xml"],
                }
                for field, (a, b) in campaign3.INTERVALS.items():
                    row[field] = d(a, b)
                row["run_id"] = settings["campaign_id"]
                row["exe_sha"] = exe_sha
                row["fixtures_sha"] = fx_sha
                row["wall_s"] = 2.95
                campaign3._write_row(fh, row)
    return path


def judge(csv_path, settings):
    exe_sha = campaign3.sha16(settings["exe"])
    fx_sha = campaign3.fixtures_fingerprint(settings)
    p = subprocess.run([sys.executable, os.path.join(HERE, "judge_campaign3.py"),
                        REFERENCE, csv_path,
                        "--expect-exe", exe_sha,
                        "--expect-fixtures", fx_sha,
                        "--expect-run-id", settings["campaign_id"],
                        "--expect-rows", str(settings["rounds"])],
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=180)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


def read_rows(path):
    import csv
    return list(csv.DictReader(io.open(path, encoding="utf-8")))


def main():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX, exist_ok=True)

    with io.open(SETTINGS, encoding="utf-8") as fh:
        settings = json.load(fh)
    REF_S2.update(reference_medians())

    out = os.path.join(SANDBOX, "finished.csv")
    build_finished_csv(out, settings)

    # ---- 1. shape
    rows = read_rows(out)
    record("80 rows are written", len(rows) == 80, "%d rows" % len(rows))
    counts = {}
    for r in rows:
        counts[r["cond"]] = counts.get(r["cond"], 0) + 1
    record("4 conditions x 20 rows", counts == {"E0": 20, "E1": 20, "E2": 20, "E3": 20},
           str(counts))

    expected_order = []
    for order in [campaign3.SQUARE[i] for i in campaign3.ROW_ORDER[:settings["rounds"]]]:
        expected_order.extend(campaign3.CONDITIONS[i] for i in order)
    record("the Latin-square order is preserved",
           [r["cond"] for r in rows] == expected_order, "")

    # ---- 2. every numeric column survives the round trip
    numeric = [c for c in campaign3.COLUMNS if c not in
               ("cond", "nsl_sha", "ls_sha", "ds_sha", "run_id", "exe_sha",
                "fixtures_sha")]
    bad = []
    for r in rows:
        for c in numeric:
            try:
                float(r[c])
            except ValueError:
                bad.append((r["round"], r["pos"], c, r[c]))
    record("every numeric column re-reads as a number", not bad, str(bad[:3]))

    # ---- 3. sub-0.1 ms values are not flattened
    file_spans = sorted({float(r["S2_file"]) for r in rows})
    record("a 0.1 ms span keeps its value", 0.1 in file_spans, str(file_spans[:4]))
    record("formatting keeps three decimals below 0.05",
           campaign3._fmt_ms(0.0123) == "0.012", campaign3._fmt_ms(0.0123))
    record("formatting keeps one decimal at 0.05 and above",
           campaign3._fmt_ms(0.05) == "0.1" and campaign3._fmt_ms(16.0) == "16.0",
           "%s / %s" % (campaign3._fmt_ms(0.05), campaign3._fmt_ms(16.0)))
    record("a true zero stays a zero", campaign3._fmt_ms(0.0) == "0.0",
           campaign3._fmt_ms(0.0))

    # ---- 4. the zero rule
    record("S2_close is written as 0.0", all(float(r["S2_close"]) == 0.0 for r in rows), "")
    record("S2_channel is written as 0.0",
           all(float(r["S2_channel"]) == 0.0 for r in rows), "")
    record("the CPU spans may be zero",
           all(float(r["S2_cpu"]) == 0.0 for r in rows), "")

    # ---- 5. validate_csv accepts it
    try:
        n = campaign3.validate_csv(out, settings["rounds"], settings["fixtures"])
        record("validate_csv accepts the finished CSV", n == 80, "rows=%d" % n)
    except campaign3.SettingsError as exc:
        record("validate_csv accepts the finished CSV", False, str(exc)[:100])

    # ---- 6. the judge runs on it
    rc, out_text, err = judge(out, settings)
    record("the judge produces PASS", rc == 0, "rc=%d" % rc)
    record("the verdict is PASS", "VERDICT: PASS" in err, (err or "").strip()[-60:])

    def gate_is_pass(text, label):
        for line in text.splitlines():
            if label in line:
                rest = line.split(label, 1)[1]
                return "PASS" in rest and "FAIL" not in rest and "UNDECIDED" not in rest
        return False

    record("the S2 E2 median gate is PASS",
           gate_is_pass(out_text, "S2 E2 median <= 600 (campaign 3)"), "")
    record("the cross-campaign median gate is PASS",
           gate_is_pass(out_text, "campaign medians differ <= 10%"), "")
    record("provenance exe_sha passes",
           gate_is_pass(out_text, "provenance exe_sha matches"), "")
    record("provenance fixtures_sha passes",
           gate_is_pass(out_text, "provenance fixtures_sha matches"), "")
    record("the per-row fixture check passes",
           gate_is_pass(out_text, "each row used the declared fixtures"), "")

    # ---- 7. broken variants of the finished file are still refused
    def refuse(name, mutate, needle):
        lines = io.open(out, encoding="utf-8").read().splitlines()
        bad_lines = mutate(list(lines))
        path = os.path.join(SANDBOX, name + ".csv")
        io.open(path, "w", encoding="utf-8", newline="\n").write("\n".join(bad_lines) + "\n")
        try:
            campaign3.validate_csv(path, settings["rounds"], settings["fixtures"])
            record("rejects " + name, False, "accepted it")
        except campaign3.SettingsError as exc:
            ok = needle in str(exc)
            record("rejects " + name, ok,
                   str(exc)[:60] if ok else "wrong reason: %s" % str(exc)[:70])

    def drop_last(lines):
        return lines[:-1]

    def zero_s2(lines):
        parts = lines[1].split(",")
        parts[campaign3.COLUMNS.index("S2")] = "0.0"
        lines[1] = ",".join(parts)
        return lines

    def nan_s3(lines):
        parts = lines[1].split(",")
        parts[campaign3.COLUMNS.index("S3")] = "abc"
        lines[1] = ",".join(parts)
        return lines

    def blank_exe(lines):
        parts = lines[1].split(",")
        parts[campaign3.COLUMNS.index("exe_sha")] = ""
        lines[1] = ",".join(parts)
        return lines

    refuse("one row short", drop_last, "expected 80")
    refuse("S2 of zero", zero_s2, "missing mark")
    refuse("non-numeric S3", nan_s3, "non-numeric")
    refuse("empty exe_sha", blank_exe, "empty exe_sha")

    # ---- 8. the real run_once/do_run path, with a fake measurement binary
    # build_finished_csv() proves the writer; this proves the loop that feeds it
    # (fixture restore, job object, trace parse, row assembly, validation).
    run_dir = os.path.join(SANDBOX, "realrun")
    os.makedirs(run_dir, exist_ok=True)
    fake_exe = os.path.join(run_dir, "fake_measure.bat")
    marks = [
        ("app_init_start", 1000), ("app_init_end", 2000),
        ("s2_begin", 3000), ("noise_begin", 3100), ("noise_end", 3200),
        ("close_begin", 3300), ("close_end", 3400),
        ("file_begin", 3500), ("file_end", 3600),
        ("parse_begin", 3700), ("parse_end", 3800),
        ("init_begin", 3900), ("init_end", 4900),
        ("prep_begin", 5000), ("prep_end", 5100),
        ("channel_begin", 5200), ("channel_end", 5300),
        ("restore_begin", 5400), ("restore_end", 5500),
        ("s2_end", 6000),
        ("shutdown_start", 7000), ("shutdown_end", 8000),
        ("s4_begin", 9000), ("s4_end", 9500),
    ]
    body = ["@echo off", "("]
    body.extend("echo %s %d 0" % (tag, qpc) for tag, qpc in marks)
    body.append(') > "%CONVOPEQ_M236_TRACE%"')
    body.append("exit /b 0")
    io.open(fake_exe, "w", encoding="ascii", newline="\n").write("\r\n".join(body))

    real = dict(settings)
    real.update({
        "exe": fake_exe,
        "work_dir": os.path.join(run_dir, "work"),
        "appdata_dir": os.path.join(run_dir, "appdata"),
        "log_file": os.path.join(run_dir, "cli.log"),
        "out_csv": os.path.join(run_dir, "real.csv"),
        "rounds": 1,
    })
    real_path = os.path.join(run_dir, "settings.json")
    io.open(real_path, "w", encoding="utf-8", newline="\n").write(
        json.dumps(real, ensure_ascii=False, indent=1))
    real_settings = campaign3.load_settings(real_path)
    run_rc = campaign3.do_run(real_settings)
    record("do_run completes on the real code path", run_rc == 0, "rc=%s" % run_rc)
    record("do_run publishes the CSV", os.path.exists(real["out_csv"]), "")
    real_rows = read_rows(real["out_csv"]) if os.path.exists(real["out_csv"]) else []
    record("do_run wrote 4 rows for rounds=1", len(real_rows) == 4,
           "%d rows" % len(real_rows))
    record("do_run rows carry a positive wall time",
           bool(real_rows) and all(float(r["wall_s"]) > 0 for r in real_rows), "")
    try:
        n_real = campaign3.validate_csv(real["out_csv"], 1, real_settings["fixtures"])
        record("do_run output passes validate_csv", n_real == 4, "rows=%d" % n_real)
    except campaign3.SettingsError as exc:
        record("do_run output passes validate_csv", False, str(exc)[:100])

    failures = [r for r in results if not r[1]]
    print("=" * 78)
    for name, ok, detail in results:
        print("%s  %-52s %s" % ("PASS" if ok else "FAIL", name, detail))
    print("=" * 78)
    print("%d case(s), %d failure(s)" % (len(results), len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
