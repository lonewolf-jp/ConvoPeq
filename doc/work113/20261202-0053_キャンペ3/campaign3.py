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
  * A measurement that is missing any timing mark is a failure at that
    measurement, not a row of -1.0 discovered after eighty runs.
  * The binary and the fixtures are hashed before the run and recorded in the
    CSV, so a later reader can prove which inputs produced the numbers.
  * A timeout kills the whole process tree, not just the direct child. A
    measurement binary that spawns helpers would otherwise leave them running
    into the next measurement.
  * Judging is a separate step and never falls back to another script. Raw rows
    are kept, so the verdict can be recomputed without measuring again.

Usage:
    python campaign3.py --settings settings.json --check
    python campaign3.py --settings settings.json --dry-run
    python campaign3.py --settings settings.json --run
    python campaign3.py --judge-only --settings settings.json
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# The formal judge for campaign 3. There is no fallback: a settings file that
# names another script is rejected, because the old judge_gate.py ignores
# provenance and cannot tell a broken input from a failed condition.
JUDGE_SCRIPT = os.path.join(HERE, "judge_campaign3.py")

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

# Every interval the campaign derives, and the two marks that bound it. A run
# that does not carry both marks is rejected at that run. The names match
# campaign.py so the numbers mean the same thing as in campaigns 1 and 2.
INTERVALS = {
    "S1": ("app_init_start", "app_init_end"),
    "S2": ("s2_begin", "s2_end"),
    "S3": ("shutdown_start", "shutdown_end"),
    "S4": ("s4_begin", "s4_end"),
    "S2_noise": ("noise_begin", "noise_end"),
    "S2_close": ("close_begin", "close_end"),
    "S2_file": ("file_begin", "file_end"),
    "S2_parse": ("parse_begin", "parse_end"),
    "S2_init": ("init_begin", "init_end"),
    "S2_prep": ("prep_begin", "prep_end"),
    "S2_channel": ("channel_begin", "channel_end"),
    "S2_restore": ("restore_begin", "restore_end"),
    "S2_final_rebuild": ("restore_end", "s2_end"),
}

# Intervals that may legitimately measure zero: the device is already closed and
# the channel selection is already usable, so both spans are a pair of adjacent
# QPC reads. Campaign 2 records 0.0 for both in all 80 rows. Every other interval
# must be strictly positive; zero there means the marks did not bracket any work.
ZERO_ALLOWED = frozenset(("S2_close", "S2_channel"))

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
)


class SettingsError(Exception):
    """A setting is missing, malformed, or unsafe. Raised before measuring."""


class MeasurementError(SettingsError):
    """A single measurement did not produce usable data."""


def _require_int(s, key, low, high):
    value = s[key]
    # bool is a subclass of int in Python, so `rounds: true` would otherwise be
    # accepted as 1 and silently shorten the campaign.
    if isinstance(value, bool) or not isinstance(value, int):
        raise SettingsError("%s must be an integer, got %r" % (key, value))
    if not (low <= value <= high):
        raise SettingsError("%s must be in %d..%d, got %d" % (key, low, high, value))
    return value


def load_settings(path):
    if not os.path.isfile(path):
        raise SettingsError("settings file not found: %s" % path)
    try:
        with io.open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except ValueError as exc:
        raise SettingsError("settings file is not valid JSON: %s" % exc)
    if not isinstance(raw, dict):
        raise SettingsError("settings file must hold a JSON object")

    missing = [k for k in REQUIRED_SETTINGS if k not in raw]
    if missing:
        raise SettingsError("missing required setting(s): %s" % ", ".join(missing))

    unknown = [k for k in raw if k not in REQUIRED_SETTINGS]
    if unknown:
        # a typo in a key name would otherwise silently fall back to nothing
        raise SettingsError("unknown setting(s): %s" % ", ".join(sorted(unknown)))

    s = dict(raw)
    _require_int(s, "rounds", 1, len(ROW_ORDER))
    _require_int(s, "exit_ms", 1, 600000)
    _require_int(s, "timeout_seconds", 1, 3600)

    if not isinstance(s["fixtures"], dict) or not s["fixtures"]:
        raise SettingsError("fixtures must be a non-empty object of name -> sha16")
    for name, digest in s["fixtures"].items():
        if not isinstance(name, str) or not name:
            raise SettingsError("fixture names must be non-empty strings")
        if not isinstance(digest, str) or len(digest) != 16:
            raise SettingsError(
                "fixture %s must map to a 16-character sha256 prefix, got %r"
                % (name, digest))

    for key in ("campaign_id", "exe", "fixtures_dir", "work_dir", "out_csv",
                "log_file", "appdata_dir", "reference_csv"):
        if not isinstance(s[key], str) or not s[key].strip():
            raise SettingsError("%s must be a non-empty string" % key)

    for key in ("earliest_start", "reference_end"):
        try:
            s[key + "_dt"] = datetime.datetime.strptime(s[key], "%Y-%m-%d %H:%M")
        except (TypeError, ValueError):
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


def fixtures_fingerprint(s):
    """The provenance string recorded in every CSV row."""
    return ";".join("%s=%s" % (k, s["fixtures"][k]) for k in sorted(s["fixtures"]))


def ensure_parent_dir(path, what):
    """Create the parent of an output path, or say exactly why it cannot be used."""
    parent = os.path.dirname(os.path.abspath(path)) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        raise SettingsError("cannot create the %s directory %s: %s"
                            % (what, parent, exc))
    if not os.path.isdir(parent):
        raise SettingsError("the %s directory is not a directory: %s" % (what, parent))
    return parent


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
    if not os.path.isfile(JUDGE_SCRIPT):
        raise SettingsError("judge script not found: %s" % JUDGE_SCRIPT)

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

    # the output parents are created here; a probe write proves they are usable
    for path, what in ((out, "output"), (s["log_file"], "log")):
        parent = ensure_parent_dir(path, what)
        try:
            probe = tempfile.NamedTemporaryFile(dir=parent, delete=True)
            probe.close()
        except OSError as exc:
            raise SettingsError("the %s directory %s is not writable: %s"
                                % (what, parent, exc))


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
    try:
        for name in ("noise_shaper_learn.xml", "learned_state.xml"):
            p = os.path.join(appdata, name)
            if os.path.exists(p):
                os.remove(p)

        device = os.path.join(s["fixtures_dir"], "device_settings.xml")
        if not os.path.isfile(device):
            raise SettingsError("device_settings.xml is missing from the fixtures")
        _copy(device, os.path.join(appdata, "device_settings.xml"))

        if cond in ("E1", "E3"):
            _copy(os.path.join(s["fixtures_dir"], "learned_state.xml"),
                  os.path.join(appdata, "learned_state.xml"))
        if cond in ("E2", "E3"):
            _copy(os.path.join(s["fixtures_dir"], "noise_shaper_learn.xml"),
                  os.path.join(appdata, "noise_shaper_learn.xml"))
    except OSError as exc:
        raise MeasurementError(
            "could not restore the fixtures for %s (cond=%s): %s"
            % (cond, cond, exc))


def _copy(src, dst):
    with open(src, "rb") as fh_src:
        data = fh_src.read()
    with open(dst, "wb") as fh_dst:
        fh_dst.write(data)


def parse_trace(path):
    """Read a trace file, turning every malformed line into a clean error."""
    if not os.path.isfile(path):
        raise MeasurementError("trace file was not written: %s" % path)

    marks, cpu = {}, {}
    try:
        with io.open(path, encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) < 2:
                    raise MeasurementError(
                        "trace line %d has no timestamp: %r" % (line_no, line[:80]))
                try:
                    stamp = int(parts[1])
                    cycles = int(parts[2]) if len(parts) > 2 else 0
                except ValueError:
                    raise MeasurementError(
                        "trace line %d is not numeric: %r" % (line_no, line[:80]))
                marks[parts[0]] = stamp
                cpu[parts[0]] = cycles
    except OSError as exc:
        raise MeasurementError("trace file could not be read (%s): %s" % (path, exc))
    return marks, cpu


def missing_marks(marks):
    """Every mark the campaign needs that the trace does not carry."""
    needed = set()
    for a, b in INTERVALS.values():
        needed.add(a)
        needed.add(b)
    return sorted(tag for tag in needed if tag not in marks)


def run_once(s, cond, round_idx, pos, qpc_per_ms):
    try:
        prepare_fixtures(s, cond)
    except OSError as exc:
        raise MeasurementError(
            "fixture restore failed (cond=%s round=%d pos=%d): %s"
            % (cond, round_idx + 1, pos + 1, exc))

    sizes = {}
    try:
        for name in ("noise_shaper_learn.xml", "learned_state.xml", "device_settings.xml"):
            p = os.path.join(s["appdata_dir"], name)
            sizes[name] = (os.path.getsize(p), sha16(p)) if os.path.exists(p) else (0, "")
    except OSError as exc:
        raise MeasurementError(
            "could not read back the restored fixtures (cond=%s round=%d pos=%d): %s"
            % (cond, round_idx + 1, pos + 1, exc))

    trace = os.path.join(s["work_dir"],
                         "c3_%s_r%02d_p%d.txt" % (cond, round_idx + 1, pos + 1))
    if os.path.exists(trace):
        os.remove(trace)

    env = dict(os.environ)
    env["CONVOPEQ_M236_TRACE"] = trace
    env["CONVOPEQ_APPDATA_DIR"] = s["appdata_dir"]

    cmd = [s["exe"], "--cli-run", "--cli-exit-ms", str(s["exit_ms"]),
           "--cli-log-file", s["log_file"]]
    started = datetime.datetime.now()
    returncode = run_measured(cmd, env, s["timeout_seconds"], cond, round_idx, pos)
    ended = datetime.datetime.now()

    if returncode != 0:
        raise MeasurementError(
            "measurement process failed: cond=%s round=%d pos=%d rc=%d"
            % (cond, round_idx + 1, pos + 1, returncode))

    marks, cpu = parse_trace(trace)

    absent = missing_marks(marks)
    if absent:
        raise MeasurementError(
            "trace is missing %d required mark(s) (cond=%s round=%d pos=%d): %s"
            % (len(absent), cond, round_idx + 1, pos + 1, ", ".join(absent)))

    def d(a, b):
        return (marks[b] - marks[a]) / qpc_per_ms

    def dc(a, b):
        return (cpu[b] - cpu[a]) / 10000.0

    row = {
        "round": round_idx + 1, "pos": pos + 1, "cond": cond,
        "S2_cpu": dc("s2_begin", "s2_end"),
        "init_cpu": dc("init_begin", "init_end"),
        "nsl": sizes["noise_shaper_learn.xml"][0],
        "nsl_sha": sizes["noise_shaper_learn.xml"][1],
        "ls": sizes["learned_state.xml"][0],
        "ls_sha": sizes["learned_state.xml"][1],
        "ds_sha": sizes["device_settings.xml"][1],
    }
    for field, (a, b) in INTERVALS.items():
        row[field] = d(a, b)

    # a zero span is allowed only where campaign 2 also records zero
    for field in INTERVALS:
        if field in ZERO_ALLOWED:
            if row[field] < 0.0:
                raise MeasurementError(
                    "%s is negative (%r) at cond=%s round=%d pos=%d: the marks "
                    "are out of order" % (field, row[field], cond, round_idx + 1, pos + 1))
        elif row[field] <= 0.0:
            raise MeasurementError(
                "%s is %r at cond=%s round=%d pos=%d: the interval is empty"
                % (field, row[field], cond, round_idx + 1, pos + 1))

    row["_wall_s"] = round((ended - started).total_seconds(), 2)
    row["wall_s"] = row["_wall_s"]
    return row


def _kill_tree(pid):
    """Terminate a process and every descendant, on Windows."""
    try:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


def run_measured(cmd, env, timeout_seconds, cond, round_idx, pos):
    """Run one measurement, killing the whole process tree if it overruns.

    `subprocess.run(timeout=...)` kills only the direct child. A measurement
    binary that starts a helper leaves the helper running, and it would then be
    competing with the next measurement. The child is put in a Windows Job Object
    with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, so closing the job takes the whole
    tree down; taskkill /T is a second pass for anything that escaped.
    """
    job = None
    try:
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            job = _JobObject()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        if job is not None:
            job.assign(proc.pid)
        try:
            proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)
            if job is not None:
                job.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)
            raise MeasurementError(
                "measurement timed out after %ss (cond=%s round=%d pos=%d). "
                "The process tree was terminated; a timeout is not a measurement."
                % (timeout_seconds, cond, round_idx + 1, pos + 1))
        return proc.returncode
    except OSError as exc:
        raise MeasurementError(
            "could not start the measurement process (cond=%s round=%d pos=%d): %s"
            % (cond, round_idx + 1, pos + 1, exc))
    finally:
        if job is not None:
            job.close()


class _JobObject:
    """A Windows job object that kills its members when the handle closes."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
                ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self._kernel32 = kernel32
        self._types = (JOBOBJECT_EXTENDED_LIMIT_INFORMATION,)
        self.handle = kernel32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            self.handle, 9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            err = ctypes.get_last_error()
            kernel32.CloseHandle(self.handle)
            self.handle = None
            raise OSError(err, "SetInformationJobObject failed")

    def assign(self, pid):
        ctypes = self._ctypes
        process = self._kernel32.OpenProcess(0x0100 | 0x0800, False, pid)  # SET_QUOTA|TERMINATE
        if not process:
            return  # the process may have already exited; nothing to contain
        try:
            self._kernel32.AssignProcessToJobObject(self.handle, process)
        finally:
            self._kernel32.CloseHandle(process)

    def terminate(self):
        if self.handle:
            self._kernel32.TerminateJobObject(self.handle, 1)

    def close(self):
        if self.handle:
            self._kernel32.CloseHandle(self.handle)
            self.handle = None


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

    numeric = [c for c in COLUMNS if c not in
               ("cond", "nsl_sha", "ls_sha", "ds_sha", "run_id", "exe_sha",
                "fixtures_sha")]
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

        for f in numeric:
            try:
                v = float(rec[f])
            except ValueError:
                raise SettingsError("CSV row %d has a non-numeric %s (%r)" % (n, f, rec[f]))
            if not math.isfinite(v):
                raise SettingsError("CSV row %d has a non-finite %s (%r)" % (n, f, rec[f]))
            if v < 0.0:
                raise SettingsError("CSV row %d has a negative %s (%r)" % (n, f, rec[f]))
            if v == 0.0 and f not in ZERO_ALLOWED and f not in ("nsl", "ls"):
                raise SettingsError("CSV row %d has %s=%r; a missing mark is not a timing"
                                    % (n, f, rec[f]))

        for f in ("run_id", "exe_sha", "fixtures_sha"):
            if not rec[f].strip():
                raise SettingsError("CSV row %d has an empty %s" % (n, f))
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
    print("judge script  :", JUDGE_SCRIPT)

    since_ref, since_earliest = check_interval(s)
    print("reference end :", s["reference_end"], "->", since_ref, "ago")
    print("earliest start:", s["earliest_start"], "->", since_earliest, "ago (satisfied)")
    verify_inputs(s, require_output_absent=True)
    print("provenance    : run_id=%s exe_sha=%s"
          % (s["campaign_id"], sha16(s["exe"])))
    print("                fixtures_sha=%s" % fixtures_fingerprint(s))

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
    fx_sha = fixtures_fingerprint(s)

    completed = 0
    try:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        with io.open(tmp_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(",".join(COLUMNS) + "\n")
            fh.flush()
            for r, order in enumerate(rows):
                for pos, idx in enumerate(order):
                    cond = CONDITIONS[idx]
                    row = run_once(s, cond, r, pos, qpc_per_ms)
                    row["run_id"] = s["campaign_id"]
                    row["exe_sha"] = exe_sha
                    row["fixtures_sha"] = fx_sha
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
            if os.path.exists(bad):
                os.remove(bad)
            os.replace(tmp_out, bad)
            print("INCOMPLETE: %s" % exc, file=sys.stderr)
            print("partial rows kept at %s (%d complete measurement(s))"
                  % (bad, completed), file=sys.stderr)
        raise

    os.replace(tmp_out, out)
    print("\nCSV validated and finalised: %s (%d rows)" % (out, s["rounds"] * 4))
    return 0


def do_judge(s):
    """Judge the finished CSV. Provenance is verified, not assumed."""
    if not os.path.isfile(s["out_csv"]):
        raise SettingsError("no campaign-3 CSV to judge: %s" % s["out_csv"])

    expected_exe = sha16(s["exe"])
    expected_fx = fixtures_fingerprint(s)
    cmd = [sys.executable, JUDGE_SCRIPT, s["reference_csv"], s["out_csv"],
           "--expect-exe", expected_exe,
           "--expect-fixtures", expected_fx,
           "--expect-run-id", s["campaign_id"],
           "--expect-rows", str(s["rounds"])]
    print("command:", subprocess.list2cmdline(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600)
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
    except KeyboardInterrupt:
        print("STOP: interrupted; no CSV was finalised", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
