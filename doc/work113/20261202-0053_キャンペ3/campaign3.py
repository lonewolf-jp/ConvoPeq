"""#252 campaign 3: an independent re-measurement at least 48 hours after campaign 2.

This runner is deliberately separate from `campaign2.py`. Campaign 1 and 2 keep
their own files and their own binary; this script never reads or writes them.

Design rules that came out of the Phase A audit (Issue #305):

  * Every setting is required. Nothing falls back to a module constant or to a
    path that may not exist. Missing or malformed settings stop before the first
    measurement.
  * The campaign-3 outputs live under their own directory and their own names.
    An existing campaign-3 CSV stops the run; it is never appended to.
  * The CSV is written to a temporary file, validated for shape and content, and
    only then moved into place. An incomplete CSV is kept with a `.incomplete`
    suffix so the raw data survives for diagnosis without being mistaken for a
    finished result.
  * The binary and the fixtures are hashed before the run and recorded in the
    CSV, so a later reader can prove which inputs produced the numbers.
  * Judging is a separate step. Raw rows are kept, so the verdict can be
    recomputed without measuring again.

Usage:
    python campaign3.py --settings settings.json --check
    python campaign3.py --settings settings.json --dry-run
    python campaign3.py --settings settings.json --run
    python campaign3.py --judge-only --settings settings.json
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# The four conditions are part of the measurement definition and are fixed.
CONDITIONS = ("E0", "E1", "E2", "E3")
# Balanced Latin square, 4x4, 5 repetitions -> 20 rounds -> 80 measurements.
SQUARE = [[0, 1, 2, 3], [1, 3, 0, 2], [2, 0, 3, 1], [3, 2, 1, 0]]
ROW_ORDER = [0, 3, 2, 2, 1, 2, 0, 2, 1, 2, 3, 0, 1, 3, 3, 1, 1, 0, 0, 3]

COLUMNS = [
    "round", "pos", "cond",
    "S1", "S2", "S3", "S4",
    "S2_noise", "S2_close", "S2_file", "S2_parse", "S2_init", "S2_prep",
    "S2_channel", "S2_restore", "S2_final_rebuild",
    "S2_cpu", "init_cpu",
    "nsl", "nsl_sha", "ls", "ls_sha", "ds_sha",
    # campaign 3 additions: provenance the reader can verify
    "run_id", "exe_sha", "fixtures_sha",
    # wall time of one measurement process: lets a later reader check that the
    # instrumented build did not slow the run down
    "wall_s",
]

REQUIRED_SETTINGS = (
    "campaign_id",
    "exe",
    "fixtures_dir",
    "work_dir",
    "out_csv",
    "log_file",
    "appdata_dir",
    "fixtures",
    "rounds",
    "exit_ms",
    "timeout_seconds",
    "earliest_start",
    "reference_end",
    "reference_csv",
    "judge_script",
)


class SettingsError(Exception):
    """A setting is missing, malformed, or unsafe. Raised before measuring."""


def load_settings(path):
    if not os.path.isfile(path):
        raise SettingsError("settings file not found: %s" % path)
    try:
        with io.open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except ValueError as exc:
        raise SettingsError("settings file is not valid JSON: %s" % exc)

    missing = [k for k in REQUIRED_SETTINGS if k not in raw]
    if missing:
        raise SettingsError("missing required setting(s): %s" % ", ".join(missing))

    unknown = [k for k in raw if k not in REQUIRED_SETTINGS]
    if unknown:
        # a typo in a key name would otherwise silently fall back to nothing
        raise SettingsError("unknown setting(s): %s" % ", ".join(sorted(unknown)))

    s = dict(raw)
    if not isinstance(s["rounds"], int) or s["rounds"] <= 0 or s["rounds"] > len(ROW_ORDER):
        raise SettingsError("rounds must be an integer in 1..%d, got %r"
                            % (len(ROW_ORDER), s["rounds"]))
    for key in ("exit_ms", "timeout_seconds"):
        if not isinstance(s[key], int) or s[key] <= 0:
            raise SettingsError("%s must be a positive integer, got %r" % (key, s[key]))
    if not isinstance(s["fixtures"], dict) or not s["fixtures"]:
        raise SettingsError("fixtures must be a non-empty object of name -> sha16")

    for key in ("earliest_start", "reference_end"):
        try:
            s[key + "_dt"] = datetime.datetime.strptime(s[key], "%Y-%m-%d %H:%M")
        except ValueError:
            raise SettingsError("%s must be 'YYYY-MM-DD HH:MM', got %r"
                                % (key, s[key]))

    # The 48 h rule is checked here, not merely asserted by the two dates.
    # earliest_start is the reference end plus the required separation; if the
    # two disagree the settings are wrong, whatever the wall clock says.
    required = datetime.timedelta(hours=48)
    if s["earliest_start_dt"] - s["reference_end_dt"] < required:
        raise SettingsError(
            "earliest_start (%s) is less than 48 h after reference_end (%s); "
            "the separation rule would not be enforced"
            % (s["earliest_start"], s["reference_end"]))
    return s


def sha16(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def verify_inputs(s, *, require_output_absent):
    """Every precondition, checked before a single measurement runs."""
    if not os.path.isfile(s["exe"]):
        raise SettingsError("measurement binary not found: %s" % s["exe"])
    if not os.path.isdir(s["fixtures_dir"]):
        raise SettingsError("fixtures directory not found: %s" % s["fixtures_dir"])

    for name, expected in sorted(s["fixtures"].items()):
        p = os.path.join(s["fixtures_dir"], name)
        if not os.path.isfile(p):
            raise SettingsError("fixture not found: %s" % p)
        actual = sha16(p)
        if actual != expected:
            raise SettingsError(
                "fixture %s does not match the campaign definition: "
                "expected %s, found %s" % (name, expected, actual))

    if not os.path.isfile(s["reference_csv"]):
        raise SettingsError("reference CSV not found: %s" % s["reference_csv"])
    if not os.path.isfile(s["judge_script"]):
        raise SettingsError("judge script not found: %s" % s["judge_script"])

    out = s["out_csv"]
    if require_output_absent and os.path.exists(out):
        raise SettingsError(
            "campaign-3 CSV already exists: %s\n"
            "The independent record is never appended to or overwritten. "
            "Point out_csv at a new name." % out)

    try:
        os.makedirs(s["work_dir"], exist_ok=True)
        os.makedirs(s["appdata_dir"], exist_ok=True)
    except OSError as exc:
        raise SettingsError("cannot create the working directories: %s" % exc)

    for target in (os.path.dirname(os.path.abspath(out)) or ".",
                   s["work_dir"],
                   os.path.dirname(os.path.abspath(s["log_file"])) or "."):
        probe = tempfile.NamedTemporaryFile(dir=target, delete=True)
        probe.close()


def check_interval(s, now=None):
    """Return (gap since the reference ended, gap since the earliest start)."""
    now = now or datetime.datetime.now()
    gap = now - s["earliest_start_dt"]
    if gap.total_seconds() < 0:
        raise SettingsError(
            "the 48 h separation is not satisfied. reference_end is %s, so the "
            "earliest allowed start is %s; now is %s. Nothing was measured."
            % (s["reference_end_dt"].strftime("%Y-%m-%d %H:%M"),
               s["earliest_start_dt"].strftime("%Y-%m-%d %H:%M"),
               now.strftime("%Y-%m-%d %H:%M")))
    return now - s["reference_end_dt"], gap


def prepare_fixtures(s, cond):
    """Restore the exact fixture set for the condition (campaign 1 and 2 logic)."""
    appdata = s["appdata_dir"]
    for name in ("noise_shaper_learn.xml", "learned_state.xml"):
        p = os.path.join(appdata, name)
        if os.path.exists(p):
            os.remove(p)

    device = os.path.join(s["fixtures_dir"], "device_settings.xml")
    if not os.path.isfile(device):
        raise SettingsError("device_settings.xml is missing from the fixtures")
    with open(device, "rb") as src, open(os.path.join(appdata, "device_settings.xml"), "wb") as dst:
        dst.write(src.read())

    if cond in ("E1", "E3"):
        with open(os.path.join(s["fixtures_dir"], "learned_state.xml"), "rb") as src, \
             open(os.path.join(appdata, "learned_state.xml"), "wb") as dst:
            dst.write(src.read())
    if cond in ("E2", "E3"):
        with open(os.path.join(s["fixtures_dir"], "noise_shaper_learn.xml"), "rb") as src, \
             open(os.path.join(appdata, "noise_shaper_learn.xml"), "wb") as dst:
            dst.write(src.read())


def parse_trace(path):
    marks, cpu = {}, {}
    if not os.path.isfile(path):
        raise SettingsError("trace file was not written: %s" % path)
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                marks[parts[0]] = int(parts[1])
                cpu[parts[0]] = int(parts[2]) if len(parts) > 2 else 0
    return marks, cpu


def run_once(s, cond, round_idx, pos, qpc_per_ms):
    prepare_fixtures(s, cond)

    sizes = {}
    for name in ("noise_shaper_learn.xml", "learned_state.xml", "device_settings.xml"):
        p = os.path.join(s["appdata_dir"], name)
        sizes[name] = (os.path.getsize(p), sha16(p)) if os.path.exists(p) else (0, "")

    trace = os.path.join(s["work_dir"], "c3_%s_r%02d_p%d.txt" % (cond, round_idx + 1, pos + 1))
    if os.path.exists(trace):
        os.remove(trace)

    env = dict(os.environ)
    env["CONVOPEQ_M236_TRACE"] = trace
    env["CONVOPEQ_APPDATA_DIR"] = s["appdata_dir"]

    cmd = [s["exe"], "--cli-run", "--cli-exit-ms", str(s["exit_ms"]),
           "--cli-log-file", s["log_file"]]
    started = datetime.datetime.now()
    try:
        proc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              timeout=s["timeout_seconds"])
    except subprocess.TimeoutExpired:
        raise SettingsError(
            "measurement timed out after %ss (cond=%s round=%d pos=%d). "
            "A timeout is not a measurement." % (s["timeout_seconds"], cond, round_idx + 1, pos + 1))
    except OSError as exc:
        raise SettingsError("could not start the measurement process: %s" % exc)
    ended = datetime.datetime.now()

    if proc.returncode != 0:
        raise SettingsError(
            "measurement process failed: cond=%s round=%d pos=%d rc=%d"
            % (cond, round_idx + 1, pos + 1, proc.returncode))

    marks, cpu = parse_trace(trace)

    def d(a, b):
        return (marks[b] - marks[a]) / qpc_per_ms if (a in marks and b in marks) else -1.0

    def dc(a, b):
        return (cpu[b] - cpu[a]) / 10000.0 if (a in cpu and b in cpu) else -1.0

    row = {
        "round": round_idx + 1, "pos": pos + 1, "cond": cond,
        "S1": d("app_init_start", "app_init_end"),
        "S2": d("s2_begin", "s2_end"),
        "S3": d("shutdown_start", "shutdown_end"),
        "S4": d("s4_begin", "s4_end"),
        "S2_noise": d("noise_begin", "noise_end"),
        "S2_close": d("close_begin", "close_end"),
        "S2_file": d("file_begin", "file_end"),
        "S2_parse": d("parse_begin", "parse_end"),
        "S2_init": d("init_begin", "init_end"),
        "S2_prep": d("prep_begin", "prep_end"),
        "S2_channel": d("channel_begin", "channel_end"),
        "S2_restore": d("restore_begin", "restore_end"),
        "S2_final_rebuild": d("restore_end", "s2_end"),
        "S2_cpu": dc("s2_begin", "s2_end"),
        "init_cpu": dc("init_begin", "init_end"),
        "nsl": sizes["noise_shaper_learn.xml"][0],
        "nsl_sha": sizes["noise_shaper_learn.xml"][1],
        "ls": sizes["learned_state.xml"][0],
        "ls_sha": sizes["learned_state.xml"][1],
        "ds_sha": sizes["device_settings.xml"][1],
    }
    row["_wall_s"] = round((ended - started).total_seconds(), 2)
    row["wall_s"] = row["_wall_s"]
    return row


def validate_csv(path, rounds):
    """Reject a CSV that a reader could mistake for a complete measurement."""
    with io.open(path, encoding="utf-8") as fh:
        lines = [l for l in fh.read().splitlines() if l.strip()]
    if not lines:
        raise SettingsError("CSV is empty: %s" % path)

    header = lines[0].split(",")
    if header != COLUMNS:
        raise SettingsError("CSV header does not match the campaign definition:\n"
                            "  expected %s\n  found    %s"
                            % (",".join(COLUMNS), ",".join(header)))

    expected_rows = rounds * 4
    if len(lines) - 1 != expected_rows:
        raise SettingsError("CSV has %d data rows, expected %d"
                            % (len(lines) - 1, expected_rows))

    counts = {}
    seen_pos = set()
    for n, line in enumerate(lines[1:], 2):
        fields = line.split(",")
        if len(fields) != len(COLUMNS):
            raise SettingsError("CSV row %d has %d fields, expected %d"
                                % (n, len(fields), len(COLUMNS)))
        rec = dict(zip(COLUMNS, fields))
        if rec["cond"] not in CONDITIONS:
            raise SettingsError("CSV row %d has an unknown condition %r" % (n, rec["cond"]))
        key = (rec["round"], rec["pos"])
        if key in seen_pos:
            raise SettingsError("CSV row %d repeats round=%s pos=%s"
                                % (n, rec["round"], rec["pos"]))
        seen_pos.add(key)
        for f in ("S1", "S2", "S3", "S4"):
            try:
                v = float(rec[f])
            except ValueError:
                raise SettingsError("CSV row %d has a non-numeric %s (%r)" % (n, f, rec[f]))
            if v <= 0:
                raise SettingsError("CSV row %d has %s=%r; a missing mark is not a timing"
                                    % (n, f, rec[f]))
        counts[rec["cond"]] = counts.get(rec["cond"], 0) + 1

    for cond in CONDITIONS:
        if counts.get(cond, 0) != rounds:
            raise SettingsError("condition %s has %d rows, expected %d"
                                % (cond, counts.get(cond, 0), rounds))
    return len(lines) - 1


def do_dry_run(s):
    """Everything except the measurement itself."""
    print("== campaign 3 dry run ==")
    print("campaign_id   :", s["campaign_id"])
    print("exe           :", s["exe"])
    print("exe sha256/16 :", sha16(s["exe"]))
    print("fixtures dir  :", s["fixtures_dir"])
    for name, expected in sorted(s["fixtures"].items()):
        p = os.path.join(s["fixtures_dir"], name)
        print("  %-26s %s  %s" % (name, sha16(p), "OK" if sha16(p) == expected else "MISMATCH"))
    print("work dir      :", s["work_dir"])
    print("out csv       :", s["out_csv"])
    print("  exists      :", os.path.exists(s["out_csv"]))
    print("log file      :", s["log_file"])
    print("appdata dir   :", s["appdata_dir"])
    print("rounds        :", s["rounds"], "->", s["rounds"] * 4, "measurements")
    print("exit-ms       :", s["exit_ms"])
    print("timeout       :", s["timeout_seconds"], "s")
    print("reference csv :", s["reference_csv"])
    print("judge script  :", s["judge_script"])

    since_ref, since_earliest = check_interval(s)
    print("reference end :", s["reference_end"], "->", since_ref, "ago")
    print("earliest start:", s["earliest_start"], "->", since_earliest, "ago (satisfied)")
    verify_inputs(s, require_output_absent=True)

    cmd = [s["exe"], "--cli-run", "--cli-exit-ms", str(s["exit_ms"]),
           "--cli-log-file", s["log_file"]]
    print("command       :", subprocess.list2cmdline(cmd))
    print("env           : CONVOPEQ_M236_TRACE=<run trace>, CONVOPEQ_APPDATA_DIR=%s"
          % s["appdata_dir"])
    print("\nDry run OK. Nothing was measured and no existing file was touched.")
    return 0


def do_run(s):
    qpc_per_ms = _qpc_per_ms()
    rows = [SQUARE[i] for i in ROW_ORDER[:s["rounds"]]]
    out = s["out_csv"]
    tmp_out = out + ".tmp"

    print("campaign 3: exe=%s" % s["exe"])
    print("            out=%s" % out)
    verify_inputs(s, require_output_absent=True)
    check_interval(s)

    exe_sha = sha16(s["exe"])
    fixtures_sha = ";".join("%s=%s" % (k, s["fixtures"][k]) for k in sorted(s["fixtures"]))

    completed = 0
    try:
        with io.open(tmp_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(",".join(COLUMNS) + "\n")
            for r, order in enumerate(rows):
                for pos, idx in enumerate(order):
                    cond = CONDITIONS[idx]
                    row = run_once(s, cond, r, pos, qpc_per_ms)
                    row["run_id"] = s["campaign_id"]
                    row["exe_sha"] = exe_sha
                    row["fixtures_sha"] = fixtures_sha
                    fields = []
                    for col in COLUMNS:
                        v = row[col]
                        if isinstance(v, str):
                            fields.append(v)
                        elif col in ("nsl", "ls", "round", "pos"):
                            fields.append(str(v))
                        elif col == "wall_s":
                            fields.append("%.2f" % v)
                        else:
                            fields.append("%.1f" % v)
                    fh.write(",".join(fields) + "\n")
                    fh.flush()
                    completed += 1
                    print("r%02d p%d %s S2=%7.1f  init=%6.1f restore=%5.1f final=%5.1f  %ss"
                          % (r + 1, pos + 1, cond, row["S2"], row["S2_init"],
                             row["S2_restore"], row["S2_final_rebuild"], row["_wall_s"]),
                          flush=True)

        validate_csv(tmp_out, s["rounds"])
    except SettingsError as exc:
        # keep whatever was measured, but never let it pass as complete
        if os.path.exists(tmp_out):
            bad = out + ".incomplete"
            os.replace(tmp_out, bad)
            print("INCOMPLETE: %s" % exc, file=sys.stderr)
            print("partial rows kept at %s (%d measurement(s))" % (bad, completed),
                  file=sys.stderr)
        raise

    os.replace(tmp_out, out)
    print("\nCSV validated and finalised: %s (%d rows)" % (out, s["rounds"] * 4))
    return 0


def do_judge(s):
    cmd = [sys.executable, s["judge_script"], s["reference_csv"], s["out_csv"]]
    print("command:", subprocess.list2cmdline(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return proc.returncode


def _qpc_per_ms():
    """QPC ticks per millisecond, read once so every run shares the divisor."""
    import ctypes
    kernel32 = ctypes.windll.kernel32
    freq = ctypes.c_longlong()
    kernel32.QueryPerformanceFrequency(ctypes.byref(freq))
    return freq.value / 1000.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--judge-only", action="store_true")
    args = ap.parse_args()

    try:
        s = load_settings(args.settings)
        if args.check:
            verify_inputs(s, require_output_absent=True)
            since_ref, since_earliest = check_interval(s)
            print("CHECK OK: reference ended %s ago (>= 48 h); "
                  "inputs verified, output path free" % since_ref)
            return 0
        if args.dry_run:
            return do_dry_run(s)
        if args.judge_only:
            return do_judge(s)
        return do_run(s)
    except SettingsError as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
