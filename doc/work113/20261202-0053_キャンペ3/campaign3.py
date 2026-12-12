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
import re
import subprocess
import sys
import tempfile
import time

import win_job

HERE = os.path.dirname(os.path.abspath(__file__))

# The formal judge for campaign 3. There is no fallback: a settings file that
# names another script is rejected, because the old judge_gate.py ignores
# provenance and cannot tell a broken input from a failed condition.
JUDGE_SCRIPT = os.path.join(HERE, "judge_campaign3.py")
# The four --expect-* values do_judge passes. record_environment.py reads this
# tuple instead of keeping a second copy that could drift from the command.
JUDGE_EXPECTATIONS = ("exe_sha", "fixtures_sha", "run_id", "rows")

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
# The fixture set the measurement depends on. A settings file that omits one
# of these is rejected before anything runs: the fingerprint in the CSV would
# otherwise claim a set the run never had.
REQUIRED_FIXTURES = ("device_settings.xml", "learned_state.xml",
                     "noise_shaper_learn.xml")

ZERO_ALLOWED = frozenset(("S2_close", "S2_channel"))

# CPU intervals are thread-time, not wall time. A thread that does almost no
# work in the span can legitimately accrue 0.00 ms, so these may be zero. They
# are not "missing": a missing mark is caught before the row is built.
CPU_FIELDS = frozenset(("S2_cpu", "init_cpu"))

def _fmt_ms(value):
    """Format a millisecond value so that a positive value never reads as zero.

    The invariant: if 0 < value < inf then float(_fmt_ms(value)) > 0. A fixed
    "%.3f" breaks it for 0.0001 ms, which rounds to "0.000" and would then be
    rejected by validate_csv as a missing timing.

    One decimal stays the default because campaigns 1 and 2 used it and the
    columns have to remain comparable. Values below 0.05 ms get as many
    decimals as they need to survive the round trip, up to 12; anything smaller
    than that falls back to repr, which is exact.
    """
    if not math.isfinite(value):
        raise SettingsError("refusing to write a non-finite timing (%r)" % value)
    if value < 0.0:
        raise SettingsError("refusing to write a negative timing (%r)" % value)
    if value == 0.0:
        return "0.0"
    if value >= 0.05:
        return "%.1f" % value
    for digits in (3, 6, 9, 12):
        text = "%.*f" % (digits, value)
        if float(text) > 0.0:
            return text
    return repr(float(value))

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
    fixture_problems = check_fixture_definition(s["fixtures"])
    if fixture_problems:
        raise SettingsError("; ".join(fixture_problems))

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


def check_fixture_definition(fixtures, required=REQUIRED_FIXTURES):
    """Problems with a fixture map, shared by the runner and verify_provenance.

    Returns a list of messages; empty means the definition is usable. The
    messages are the ones load_settings has always produced, so existing
    callers and tests keep their contract.
    """
    problems = []
    if not isinstance(fixtures, dict):
        return ["fixtures must be an object of name -> sha16, got %s"
                % type(fixtures).__name__]
    if not fixtures:
        return ["fixtures must not be empty"]
    missing = [n for n in required if n not in fixtures]
    if missing:
        problems.append("the fixture definition is missing required file(s): %s"
                        % ", ".join(missing))
    unknown = [n for n in fixtures if n not in required]
    if unknown:
        problems.append("unknown fixture name(s) in the definition: %s"
                        % ", ".join(sorted(unknown)))
    for name, digest in fixtures.items():
        if not isinstance(name, str) or not name:
            problems.append("fixture names must be non-empty strings, got %r" % (name,))
            continue
        if not isinstance(digest, str) or len(digest) != 16 \
                or any(c not in "0123456789abcdef" for c in digest):
            problems.append(
                "fixture %s must map to a 16-character lowercase sha256 prefix, "
                "got %r" % (name, digest))
    return problems


def sha16(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def _sha16_checked(path, what):
    try:
        return sha16(path)
    except OSError as exc:
        raise SettingsError("cannot read the %s (%s): %s" % (what, path, exc))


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


def _existing_ancestor(path):
    """The nearest existing path at or above `path`, or None."""
    p = os.path.abspath(path)
    while True:
        if os.path.exists(p):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            return None
        p = parent


def _probe_writable(path):
    """Create and remove a zero-byte file, so Windows ACLs are actually tested.

    os.access(path, os.W_OK) on Windows only looks at the read-only attribute;
    an ACL that denies write still returns True. A real create is the only
    reliable check. This writes, so it is used only by --run (create_dirs=True),
    never by --check or --dry-run.
    """
    try:
        probe = tempfile.NamedTemporaryFile(dir=path, prefix=".c3-write-",
                                           delete=True)
        probe.close()
        return None
    except OSError as exc:
        return exc


def _require_writable_location(path, what):
    """Structural check for a path that --check / --dry-run must not create.

    This function performs no write. It checks that an existing path is a
    directory, or that the nearest existing ancestor is a directory and, on
    POSIX, that the current user may write there (os.access consults the real
    permission bits there).

    On Windows os.access does not reflect an ACL, and there is no reliable
    read-only way to evaluate the ACL of the current token. A real probe would
    create a file, which the read-only contract forbids, so on Windows this
    check is structural only and the probe runs at the start of --run. A Windows
    directory that looks writable here can still fail when --run probes it; that
    failure is reported before the first measurement.
    """
    if os.path.exists(path):
        if not os.path.isdir(path):
            raise SettingsError("cannot create the %s path: %s is not a "
                                "directory" % (what, path))
        if os.name != "nt" and not os.access(path, os.W_OK):
            raise SettingsError("the %s path is not writable: %s" % (what, path))
        return
    ancestor = _existing_ancestor(os.path.dirname(os.path.abspath(path)) or ".")
    if ancestor is None or not os.path.isdir(ancestor):
        raise SettingsError("cannot create the %s path: no directory holds %s"
                            % (what, path))
    if os.name != "nt" and not os.access(ancestor, os.W_OK):
        raise SettingsError("the %s path is not writable: %s (nearest existing "
                            "directory %s)" % (what, path, ancestor))


def verify_inputs(s, *, require_output_absent, create_dirs=False):
    """Every precondition, checked before a single measurement runs.

    create_dirs=False is the read-only contract for --check and --dry-run: no
    directory, file, probe or trace is created, and no timestamp is touched.
    Only structural checks and read-only reads (hashing inputs) happen there.

    create_dirs=True is used by do_run before the first measurement. It creates
    the working directories and probes each directory with a temporary file, so
    a Windows ACL that denies write is discovered before measuring. That write
    is part of --run, not of --check / --dry-run.
    """
    if not os.path.isfile(s["exe"]):
        raise SettingsError("measurement binary not found: %s" % s["exe"])
    if not os.path.isdir(s["fixtures_dir"]):
        raise SettingsError("fixtures directory not found: %s" % s["fixtures_dir"])

    for name, expected in sorted(s["fixtures"].items()):
        p = os.path.join(s["fixtures_dir"], name)
        if not os.path.isfile(p):
            raise SettingsError("fixture not found: %s" % p)
        actual = _sha16_checked(p, "fixture %s" % name)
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

    if create_dirs:
        try:
            os.makedirs(s["work_dir"], exist_ok=True)
            os.makedirs(s["appdata_dir"], exist_ok=True)
        except OSError as exc:
            raise SettingsError("cannot create the working directories: %s" % exc)
        for path, what in ((out, "output"), (s["log_file"], "log")):
            parent = ensure_parent_dir(path, what)
            try:
                probe = tempfile.NamedTemporaryFile(dir=parent, delete=True)
                probe.close()
            except OSError as exc:
                raise SettingsError("the %s directory %s is not writable: %s"
                                    % (what, parent, exc))
        return

    # read-only path: verify without creating anything
    for path, what in ((s["work_dir"], "work"), (s["appdata_dir"], "appdata")):
        _require_writable_location(path, what)
    _require_writable_location(os.path.dirname(os.path.abspath(out)) or ".", "output")
    _require_writable_location(os.path.dirname(os.path.abspath(s["log_file"])) or ".", "log")
    if os.path.exists(out) and os.path.isdir(out):
        raise SettingsError("the output CSV path is a directory: %s" % out)
    if os.path.exists(s["log_file"]) and os.path.isdir(s["log_file"]):
        raise SettingsError("the log path is a directory: %s" % s["log_file"])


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
            "could not restore the fixtures (cond=%s): %s"
            % (cond, exc))


def _copy(src, dst):
    with open(src, "rb") as fh_src:
        data = fh_src.read()
    with open(dst, "wb") as fh_dst:
        fh_dst.write(data)


def parse_trace(path):
    """Read a trace file, turning every malformed line into a clean error.

    The contract with the instrumentation is exactly three columns:

        tag  qpc_ticks  cpu_100ns

    A missing CPU column is not "zero": the instrumentation writes -1 when
    GetThreadTimes failed, and a trace that drops the column cannot be told
    apart from a real zero. Missing columns, non-integer values, values below
    -1 and duplicate tags are all MeasurementError.
    """
    if not os.path.isfile(path):
        raise MeasurementError("trace file was not written: %s" % path)

    marks, cpu = {}, {}
    try:
        with io.open(path, encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 3:
                    raise MeasurementError(
                        "trace line %d has %d columns, expected 3 "
                        "(tag qpc cpu): %r"
                        % (line_no, len(parts), line[:80]))
                tag = parts[0]
                if tag in marks:
                    raise MeasurementError(
                        "trace line %d repeats the mark %r; a tag may appear "
                        "only once" % (line_no, tag))
                try:
                    stamp = int(parts[1])
                    cycles = int(parts[2])
                except ValueError:
                    raise MeasurementError(
                        "trace line %d is not numeric: %r" % (line_no, line[:80]))
                if stamp < 0:
                    raise MeasurementError(
                        "trace line %d has a negative timestamp (%d)"
                        % (line_no, stamp))
                if cycles < -1:
                    raise MeasurementError(
                        "trace line %d has an invalid CPU value %d; the only "
                        "negative value is the -1 sentinel" % (line_no, cycles))
                marks[tag] = stamp
                cpu[tag] = cycles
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
        try:
            os.remove(trace)
        except OSError as exc:
            raise MeasurementError(
                "could not remove the previous trace for this slot "
                "(cond=%s round=%d pos=%d, %s): %s"
                % (cond, round_idx + 1, pos + 1, trace, exc)) from exc

    env = dict(os.environ)
    env["CONVOPEQ_M236_TRACE"] = trace
    env["CONVOPEQ_APPDATA_DIR"] = s["appdata_dir"]

    cmd = [s["exe"], "--cli-run", "--cli-exit-ms", str(s["exit_ms"]),
           "--cli-log-file", s["log_file"]]
    started = time.monotonic()
    returncode = run_measured(cmd, env, s["timeout_seconds"], cond, round_idx, pos)
    ended = time.monotonic()
    wall_s = ended - started
    if not wall_seconds_acceptable(wall_s, s["timeout_seconds"]):
        raise MeasurementError(
            "implausible wall time %.3f s at cond=%s round=%d pos=%d "
            "(timeout %ss); the monotonic clock or the process lifetime is wrong"
            % (wall_s, cond, round_idx + 1, pos + 1, s["timeout_seconds"]))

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

    # The instrumentation writes -1 for a CPU value it could not read
    # (GetThreadTimes failed). A true 0 and a failed read are different things,
    # so a negative endpoint is a measurement failure, not a zero.
    def dc(a, b):
        if cpu.get(a, -1) < 0 or cpu.get(b, -1) < 0:
            raise MeasurementError(
                "CPU time could not be read at cond=%s round=%d pos=%d "
                "(%s=%r, %s=%r): the instrumentation reported no value"
                % (cond, round_idx + 1, pos + 1, a, cpu.get(a), b, cpu.get(b)))
        delta = cpu[b] - cpu[a]
        if delta < 0:
            raise MeasurementError(
                "CPU time went backwards at cond=%s round=%d pos=%d "
                "(%s=%d -> %s=%d)" % (cond, round_idx + 1, pos + 1,
                                      a, cpu[a], b, cpu[b]))
        return delta / 10000.0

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

    # Format exactly as the CSV will hold it, so validation sees the same value
    # the file will contain. A value too small for three decimals keeps enough
    # of them to stay positive, and the text that will be written is checked
    # against the same contract before the row is used.
    formatted = fmt_wall_s(wall_s)
    written = float(formatted)
    if not wall_seconds_acceptable(written, s["timeout_seconds"]):
        raise MeasurementError(
            "wall time %r was formatted as %r and no longer satisfies the "
            "wall-time contract at cond=%s round=%d pos=%d"
            % (wall_s, formatted, cond, round_idx + 1, pos + 1))
    row["_wall_s"] = written
    row["wall_s"] = written
    return row


def run_measured(cmd, env, timeout_seconds, cond, round_idx, pos):
    """Run one measurement with its whole process tree inside a job object.

    The child is created suspended, assigned to the job while it has executed no
    instruction, and only then resumed (see win_job). A timeout terminates the
    job; taskkill is not used and not needed. If the job cannot be established
    the child is never started, so no measurement is taken without containment.

    Outcome classes are kept apart in the message:

      * the measurement ran and only a CloseHandle failed: the exit code is
        still returned, and the close failure is reported on stderr as a
        cleanup warning. It does not turn a completed measurement into a
        failure, because the measured process did finish and its code was read.
      * the measurement failed (timeout, containment, start): MeasurementError,
        with any close failure named in the message and chained as the cause.
    """
    close_sink = []

    def close_suffix():
        if not close_sink:
            return ""
        return "; " + win_job._close_detail(close_sink)

    def note_suffix(exc):
        notes = " ".join(getattr(exc, "__notes__", []) or [])
        return ("; cleanup: %s" % notes) if notes else ""

    try:
        returncode = win_job.spawn_in_job(cmd, env, timeout_seconds,
                                          close_sink=close_sink)
        if close_sink:
            print("WARNING: the measurement finished (rc=%d) but %s"
                  % (returncode, win_job._close_detail(close_sink)),
                  file=sys.stderr)
        return returncode
    except win_job.CloseFailure as exc:
        # The child ran to completion and its exit code was read; only the
        # handles leaked. That is a cleanup defect, not a failed measurement.
        print("WARNING: the measurement finished (rc=%s) but %s"
              % (exc.exit_code, exc), file=sys.stderr)
        return exc.exit_code
    except TimeoutError as exc:
        raise MeasurementError(
            "measurement timed out after %ss (cond=%s round=%d pos=%d). "
            "The job object terminated the process tree; a timeout is not a "
            "measurement.%s%s"
            % (timeout_seconds, cond, round_idx + 1, pos + 1, close_suffix(),
               note_suffix(exc))) from exc
    except win_job.JobError as exc:
        raise MeasurementError(
            "process containment failed (cond=%s round=%d pos=%d): %s. "
            "The measurement was not taken.%s%s"
            % (cond, round_idx + 1, pos + 1, exc, close_suffix(),
               note_suffix(exc))) from exc
    except OSError as exc:
        raise MeasurementError(
            "could not start the measurement process (cond=%s round=%d pos=%d): %s%s%s"
            % (cond, round_idx + 1, pos + 1, exc, close_suffix(),
               note_suffix(exc))) from exc


def validate_csv(path, rounds, fixtures, timeout_seconds=None):
    """Reject a CSV that a reader could mistake for a complete measurement.

    This is the runner's own gate, not the judge: it runs before the file is
    published. It uses the csv module (a quoted field must not shift columns),
    requires the exact header, and checks the Latin-square position of every
    row, the per-row fixture hashes, and that provenance is one value per
    column. `fixtures` is the settings fixture map; it is mandatory because a
    per-row fixture check without the declared hashes would be a guess. It is
    validated with the runner's own definition check, so a caller cannot pass a
    partial map that turns the per-row comparison into a KeyError.
    """
    fixture_problems = check_fixture_definition(fixtures)
    if fixture_problems:
        raise SettingsError("CSV fixture definition is not usable - "
                            + "; ".join(fixture_problems))
    try:
        with io.open(path, encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            rows = list(reader)
    except OSError as exc:
        raise SettingsError("CSV cannot be read: %s" % exc)
    except csv.Error as exc:
        raise SettingsError("CSV is malformed: %s" % exc)
    except UnicodeDecodeError as exc:
        raise SettingsError("CSV is not UTF-8: %s" % exc)

    rows = [r for r in rows if r]
    if not rows:
        raise SettingsError("CSV is empty: %s" % path)

    header = rows[0]
    if header != COLUMNS:
        raise SettingsError("CSV header does not match the campaign definition:\n"
                            "  expected %s\n  found    %s"
                            % (",".join(COLUMNS), ",".join(header)))
    if len(set(header)) != len(header):
        raise SettingsError("CSV header repeats a column name")

    expected_rows = rounds * 4
    if len(rows) - 1 != expected_rows:
        raise SettingsError("CSV has %d data rows, expected %d"
                            % (len(rows) - 1, expected_rows))

    text_columns = ("cond", "nsl_sha", "ls_sha", "ds_sha", "run_id",
                    "exe_sha", "fixtures_sha")
    numeric = [c for c in COLUMNS if c not in text_columns]
    counts = {}
    seen_pos = set()
    provenance = {}
    for n, fields in enumerate(rows[1:], 2):
        if len(fields) != len(COLUMNS):
            raise SettingsError("CSV row %d has %d fields, expected %d"
                                % (n, len(fields), len(COLUMNS)))
        rec = dict(zip(COLUMNS, fields))

        for key, high in (("round", rounds), ("pos", 4)):
            raw = rec[key]
            if not re.match(r"^[1-9][0-9]*$", raw):
                raise SettingsError("CSV row %d has a non-integer %s (%r)"
                                    % (n, key, raw))
            value = int(raw)
            if not 1 <= value <= high:
                raise SettingsError("CSV row %d has %s=%d, outside 1..%d"
                                    % (n, key, value, high))

        key = (rec["round"], rec["pos"])
        if key in seen_pos:
            raise SettingsError("CSV row %d repeats round=%s pos=%s"
                                % (n, rec["round"], rec["pos"]))
        seen_pos.add(key)

        cond = rec["cond"]
        if cond not in CONDITIONS:
            raise SettingsError("CSV row %d has an unknown condition %r" % (n, cond))
        round_idx = int(rec["round"]) - 1
        pos_idx = int(rec["pos"]) - 1
        expected_cond = CONDITIONS[SQUARE[ROW_ORDER[round_idx]][pos_idx]]
        if cond != expected_cond:
            raise SettingsError(
                "CSV row %d is %s at round=%s pos=%s, but the campaign order "
                "puts %s there" % (n, cond, rec["round"], rec["pos"], expected_cond))

        for f in numeric:
            try:
                v = float(rec[f])
            except ValueError:
                raise SettingsError("CSV row %d has a non-numeric %s (%r)" % (n, f, rec[f]))
            if not math.isfinite(v):
                raise SettingsError("CSV row %d has a non-finite %s (%r)" % (n, f, rec[f]))
            if v < 0.0:
                raise SettingsError("CSV row %d has a negative %s (%r)" % (n, f, rec[f]))
            if v == 0.0 and f not in ZERO_ALLOWED and f not in CPU_FIELDS \
                    and f not in ("nsl", "ls"):
                raise SettingsError("CSV row %d has %s=%r; a missing mark is not a timing"
                                    % (n, f, rec[f]))
        try:
            wall_value = float(rec["wall_s"])
        except ValueError:
            raise SettingsError("CSV row %d has a non-numeric wall_s (%r)"
                                % (n, rec["wall_s"]))
        # Same contract as the producer. Without timeout_seconds the upper bound
        # cannot be known, so only the positive-finite part is enforced; the
        # runner always passes its setting.
        if timeout_seconds is None:
            if not math.isfinite(wall_value) or wall_value <= 0.0:
                raise SettingsError("CSV row %d has an implausible wall_s (%r)"
                                    % (n, rec["wall_s"]))
        elif not wall_seconds_acceptable(wall_value, timeout_seconds):
            raise SettingsError(
                "CSV row %d has wall_s=%r, outside (0, %.1f] for a %ss timeout"
                % (n, rec["wall_s"], wall_upper_bound(timeout_seconds),
                   timeout_seconds))

        for f in ("run_id", "exe_sha", "fixtures_sha"):
            if not rec[f].strip():
                raise SettingsError("CSV row %d has an empty %s" % (n, f))
            if f not in provenance:
                provenance[f] = rec[f]
            elif provenance[f] != rec[f]:
                raise SettingsError(
                    "CSV row %d changes %s from %r to %r; provenance must be "
                    "the same on every row" % (n, f, provenance[f], rec[f]))

        # per-row fixture columns, exactly as judge_campaign3 checks them
        fx = fixtures
        if rec["ds_sha"] != fx["device_settings.xml"]:
            raise SettingsError("CSV row %d (%s) has ds_sha=%r, expected %s"
                                % (n, cond, rec["ds_sha"], fx["device_settings.xml"]))
        for column, name, present in (
                ("ls_sha", "learned_state.xml", cond in ("E1", "E3")),
                ("nsl_sha", "noise_shaper_learn.xml", cond in ("E2", "E3"))):
            if present:
                if rec[column] != fx[name]:
                    raise SettingsError("CSV row %d (%s) has %s=%r, expected %s"
                                        % (n, cond, column, rec[column], fx[name]))
            elif rec[column]:
                raise SettingsError("CSV row %d (%s) must not carry %s, got %r"
                                    % (n, cond, name, rec[column]))
        if (cond in ("E2", "E3")) != (float(rec["nsl"]) > 0.0):
            raise SettingsError("CSV row %d (%s) nsl=%s does not match the fixture set"
                                % (n, cond, rec["nsl"]))
        if (cond in ("E1", "E3")) != (float(rec["ls"]) > 0.0):
            raise SettingsError("CSV row %d (%s) ls=%s does not match the fixture set"
                                % (n, cond, rec["ls"]))

        counts[cond] = counts.get(cond, 0) + 1

    for cond in CONDITIONS:
        if counts.get(cond, 0) != rounds:
            raise SettingsError("condition %s has %d rows, expected %d"
                                % (cond, counts.get(cond, 0), rounds))
    return len(rows) - 1


def do_dry_run(s):
    """Everything except the measurement itself."""
    print("== campaign 3 dry run ==")
    # Validate first: a missing binary or fixture must be an input error, not a
    # traceback from sha16() before the check has run.
    verify_inputs(s, require_output_absent=True, create_dirs=False)
    print("campaign_id   :", s["campaign_id"])
    print("exe           :", s["exe"])
    print("exe sha256/16 :", _sha16_checked(s["exe"], "measurement binary"))
    print("fixtures dir  :", s["fixtures_dir"])
    for name, expected in sorted(s["fixtures"].items()):
        p = os.path.join(s["fixtures_dir"], name)
        actual = _sha16_checked(p, "fixture %s" % name)
        print("  %-26s %s  %s" % (name, actual, "OK" if actual == expected else "MISMATCH"))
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
    print("provenance    : run_id=%s exe_sha=%s"
          % (s["campaign_id"], _sha16_checked(s["exe"], "measurement binary")))
    print("                fixtures_sha=%s" % fixtures_fingerprint(s))

    cmd = [s["exe"], "--cli-run", "--cli-exit-ms", str(s["exit_ms"]),
           "--cli-log-file", s["log_file"]]
    print("command       :", subprocess.list2cmdline(cmd))
    print("env           : CONVOPEQ_M236_TRACE=<run trace>, CONVOPEQ_APPDATA_DIR=%s"
          % s["appdata_dir"])
    print("\nDry run OK. Nothing was measured and no existing file was touched.")
    return 0


WALL_GRACE_SECONDS = 60.0


def wall_upper_bound(timeout_seconds):
    """The largest wall time a measurement may take, for this timeout."""
    return float(timeout_seconds) + WALL_GRACE_SECONDS


def wall_seconds_acceptable(value, timeout_seconds):
    """The single wall-time contract, used by both the producer and validate_csv.

    A wall time must be a finite positive number no larger than the timeout plus
    the grace period. Producer and validator share this function so a value the
    runner accepts cannot be rejected by its own CSV check.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    value = float(value)
    if not math.isfinite(value):
        return False
    return 0.0 < value <= wall_upper_bound(timeout_seconds)


def fmt_wall_s(value):
    """Wall seconds as a decimal that a positive value survives unchanged.

    Three decimals are the minimum (the campaign-2 files used two, and a value
    below 0.0005 would become "0.000"). More decimals are used when three would
    round a positive value to zero, so the CSV never turns an accepted value
    into one the validator rejects. The value written is the value validated:
    run_once parses the formatted text back and checks the contract before the
    row is used.
    """
    if not math.isfinite(value):
        raise SettingsError("refusing to write a non-finite wall_s (%r)" % value)
    if value < 0.0:
        raise SettingsError("refusing to write a negative wall_s (%r)" % value)
    if value == 0.0:
        return "0.000"
    for decimals in range(3, 18):
        text = "%.*f" % (decimals, value)
        if float(text) > 0.0:
            return text
    # Only subnormal magnitudes reach here; the exponent form still round-trips
    # to a positive float.
    return "%.17g" % value


def _row_fields(row):
    fields = []
    for col in COLUMNS:
        value = row[col]
        if isinstance(value, str):
            fields.append(value)
        elif col in ("nsl", "ls", "round", "pos"):
            fields.append(str(value))
        elif col == "wall_s":
            fields.append(fmt_wall_s(value))
        else:
            fields.append(_fmt_ms(value))
    return fields


def _write_row(fh, row):
    csv.writer(fh, lineterminator="\n").writerow(_row_fields(row))


def _publish_exclusive(tmp_path, out_path):
    """Publish tmp_path as out_path without ever overwriting an existing file.

    os.replace would silently replace a CSV that appeared while the campaign
    was running. A hard link fails with FileExistsError instead, and the link is
    atomic.

    If the filesystem cannot hard-link (FAT, some network shares), the fallback
    creates the destination with O_EXCL and copies the bytes into it. The
    no-overwrite rule still holds, but the published file becomes visible while
    it is being copied, so that path is not atomic. The destination is opened
    only after the source is open: on every failure the destination handle is
    closed before it is removed (Windows cannot delete an open file), and the
    final name is never left as a truncated or 0-byte file. KeyboardInterrupt and
    SystemExit are re-raised unchanged; their failure to clean up is attached to
    them rather than replacing them.

    A failure leaves the completed rows in tmp_path and says so. The message
    names the same path that do_run preserves, so the text and the kept file
    agree.
    """
    try:
        os.link(tmp_path, out_path)
        linked = True
    except FileExistsError:
        raise SettingsError(
            "the output CSV appeared while the campaign was running: %s\n"
            "It was not overwritten. The completed rows remain at %s"
            % (out_path, tmp_path))
    except OSError as link_error:
        src = None
        fd = None
        dst = None
        cleanup_problem = None
        try:
            # Open the source before creating the destination: a failure here
            # cannot leave an empty file under the final name.
            try:
                src = io.open(tmp_path, "rb")
            except OSError as exc:
                raise SettingsError(
                    "could not publish the CSV as %s: hard link failed (%s) and "
                    "the completed rows at %s cannot be read (%s)"
                    % (out_path, link_error, tmp_path, exc))
            try:
                fd = os.open(out_path,
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY
                             | getattr(os, "O_BINARY", 0),
                             0o666)
            except FileExistsError:
                raise SettingsError(
                    "the output CSV appeared while the campaign was running: %s\n"
                    "It was not overwritten. The completed rows remain at %s"
                    % (out_path, tmp_path))
            except OSError as exc:
                raise SettingsError(
                    "could not publish the CSV as %s: hard link failed (%s), and "
                    "an exclusive create also failed (%s). The completed rows "
                    "remain at %s" % (out_path, link_error, exc, tmp_path))
            # fd is owned by dst only once fdopen succeeds. If fdopen itself
            # fails, close fd here and remove the empty file it created: leaving
            # it would make the next attempt fail with FileExistsError.
            try:
                dst = os.fdopen(fd, "wb")
            except BaseException as exc:
                # fdopen may have closed the descriptor itself while unwinding.
                # fstat tells the two cases apart, so a descriptor that was
                # already released is not closed twice.
                already_closed = False
                try:
                    os.fstat(fd)
                except OSError:
                    already_closed = True
                if not already_closed:
                    try:
                        os.close(fd)
                    except OSError as close_exc:
                        cleanup_problem = ("closing the unfinished %s failed (%s)"
                                           % (out_path, close_exc))
                fd = None
                try:
                    os.unlink(out_path)
                except FileNotFoundError:
                    pass
                except OSError as unlink_exc:
                    cleanup_problem = ((cleanup_problem + "; ")
                                       if cleanup_problem else "") + \
                        ("the unfinished %s could not be removed (%s)"
                         % (out_path, unlink_exc))
                detail = ("could not publish the CSV as %s: the destination "
                          "could not be opened for writing (%s) after the hard "
                          "link was unavailable. The completed rows remain at %s"
                          % (out_path, exc, tmp_path))
                if cleanup_problem:
                    detail += "; " + cleanup_problem
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    if hasattr(exc, "add_note"):
                        exc.add_note(detail)
                    else:
                        setattr(exc, "cleanup_error", detail)
                    raise
                raise SettingsError(detail) from exc
            fd = None
            try:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                dst.flush()
                os.fsync(dst.fileno())
                # A close-time failure is still a publish failure, so close
                # here rather than leaving it to the cleanup block.
                dst.close()
                dst = None
            except BaseException as exc:
                if dst is not None:
                    try:
                        dst.close()
                    except OSError as close_exc:
                        cleanup_problem = ("closing the unfinished %s failed (%s)"
                                           % (out_path, close_exc))
                    dst = None
                # Close first: Windows refuses to delete an open file.
                try:
                    os.unlink(out_path)
                except FileNotFoundError:
                    pass
                except OSError as unlink_exc:
                    cleanup_problem = ((cleanup_problem + "; ")
                                       if cleanup_problem else "") + \
                        ("the unfinished %s could not be removed (%s)"
                         % (out_path, unlink_exc))
                detail = ("could not publish the CSV as %s: the copy failed (%s) "
                          "after the hard link was unavailable. The completed "
                          "rows remain at %s" % (out_path, exc, tmp_path))
                if cleanup_problem:
                    detail += "; " + cleanup_problem
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    # Keep the interrupt's type: it must not become a
                    # SettingsError. What could not be cleaned up is attached.
                    if hasattr(exc, "add_note"):
                        exc.add_note(detail)
                    else:
                        setattr(exc, "cleanup_error", detail)
                    raise
                if isinstance(exc, SettingsError):
                    raise SettingsError("%s; %s" % (str(exc), detail)) from exc
                raise SettingsError(detail) from exc
        finally:
            if dst is not None:
                try:
                    dst.close()
                except OSError:
                    pass
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if src is not None:
                try:
                    src.close()
                except OSError:
                    pass
        linked = False

    try:
        os.unlink(tmp_path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print("WARNING: the CSV is published by %s, but the temporary name %s "
              "could not be removed: %s"
              % ("hard link" if linked else "exclusive copy", tmp_path, exc),
              file=sys.stderr)


def _unique_name(path):
    """A free path next to `path`, never overwriting an existing record."""
    if not os.path.exists(path):
        return path
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = "%s.%s" % (path, stamp)
    counter = 2
    while os.path.exists(candidate):
        candidate = "%s.%s-%d" % (path, stamp, counter)
        counter += 1
    return candidate


def _preserve_partial(out, tmp_out, reason, completed):
    """Move the unfinished CSV aside, keeping any earlier failure record.

    Returns the path kept, or None. Never raises: a failure to preserve must not
    replace the original exception with a second one.
    """
    if not os.path.exists(tmp_out):
        return None
    kept = _unique_name(out + ".incomplete")
    try:
        os.replace(tmp_out, kept)
    except OSError as exc:
        print("WARNING: could not preserve the partial CSV (%s); it remains at %s"
              % (exc, tmp_out), file=sys.stderr)
        return None
    print("INCOMPLETE: %s" % reason, file=sys.stderr)
    print("partial rows kept at %s (%d complete measurement(s))" % (kept, completed),
          file=sys.stderr)
    return kept


def _stash_stale_tmp(tmp_out, out):
    """Move an earlier run's .tmp aside, or stop without touching it.

    Returns the path it was kept at, or None when there was none. A failure is a
    SettingsError raised before this run opens its own .tmp, so the older file
    can never be reported as this run's .incomplete.
    """
    if not os.path.exists(tmp_out):
        return None
    kept = _unique_name(out + ".tmp.previous")
    try:
        os.replace(tmp_out, kept)
    except OSError as exc:
        raise SettingsError(
            "a stale .tmp from an earlier run could not be moved aside (%s). "
            "It remains at %s and was not used for this run."
            % (exc, tmp_out))
    return kept


def do_run(s):
    qpc_per_ms = _qpc_per_ms()
    rows = [SQUARE[i] for i in ROW_ORDER[:s["rounds"]]]
    out = s["out_csv"]
    tmp_out = out + ".tmp"

    print("campaign 3: exe=%s" % s["exe"])
    print("            out=%s" % out)
    verify_inputs(s, require_output_absent=True, create_dirs=True)
    check_interval(s)

    exe_sha = _sha16_checked(s["exe"], "measurement binary")
    fx_sha = fixtures_fingerprint(s)

    completed = 0
    fh = None

    # A stale .tmp is itself evidence of an interrupted run. Keep it, and stop
    # if it cannot be moved: the handler below would otherwise mislabel that
    # earlier file as this run's .incomplete.
    kept_stale = _stash_stale_tmp(tmp_out, out)
    if kept_stale is not None:
        print("NOTE: a stale .tmp was kept as %s" % kept_stale, file=sys.stderr)

    try:
        fh = io.open(tmp_out, "w", encoding="utf-8", newline="")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(COLUMNS)
        fh.flush()

        for r, order in enumerate(rows):
            for pos, idx in enumerate(order):
                cond = CONDITIONS[idx]
                row = run_once(s, cond, r, pos, qpc_per_ms)
                row["run_id"] = s["campaign_id"]
                row["exe_sha"] = exe_sha
                row["fixtures_sha"] = fx_sha
                _write_row(fh, row)
                fh.flush()
                completed += 1
                print("r%02d p%d %s S2=%7.1f  init=%6.1f restore=%5.1f final=%5.1f  %ss"
                      % (r + 1, pos + 1, cond, row["S2"], row["S2_init"],
                         row["S2_restore"], row["S2_final_rebuild"], row["_wall_s"]),
                      flush=True)

        fh.close()
        fh = None
        validate_csv(tmp_out, s["rounds"], s["fixtures"],
                     s["timeout_seconds"])
    except BaseException as exc:
        # Every path that leaves an unfinished file goes through the same
        # preservation step: a bad measurement, a write failure, an interrupted
        # run. The original exception is re-raised unchanged so the caller still
        # sees why the run stopped.
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
            fh = None
        _preserve_partial(out, tmp_out, str(exc) or type(exc).__name__, completed)
        raise

    try:
        _publish_exclusive(tmp_out, out)
    except SettingsError as exc:
        _preserve_partial(out, tmp_out, str(exc), completed)
        raise

    print("\nCSV validated and finalised: %s (%d rows)" % (out, s["rounds"] * 4))
    return 0


def judge_inputs(s):
    """Everything do_judge reads, checked before the judge is started.

    --judge-only does not go through verify_inputs(), so a missing binary or a
    missing reference would reach the judge as a traceback. They are checked
    here instead, and reported as the same kind of input error.
    """
    missing = []
    for label, path in (("measurement binary", s["exe"]),
                        ("campaign-3 CSV", s["out_csv"]),
                        ("reference CSV", s["reference_csv"]),
                        ("judge script", JUDGE_SCRIPT)):
        if not os.path.isfile(path):
            missing.append("%s: %s" % (label, path))
    if missing:
        raise SettingsError("cannot judge, input not found - " + "; ".join(missing))

    if not os.path.isdir(s["fixtures_dir"]):
        raise SettingsError("cannot judge, fixtures directory not found: %s"
                            % s["fixtures_dir"])
    for name, expected in sorted(s["fixtures"].items()):
        p = os.path.join(s["fixtures_dir"], name)
        if not os.path.isfile(p):
            raise SettingsError("cannot judge, fixture not found: %s" % p)
        actual = _sha16_checked(p, "fixture %s" % name)
        if actual != expected:
            raise SettingsError(
                "cannot judge, fixture %s no longer matches the campaign "
                "definition: expected %s, found %s" % (name, expected, actual))


def do_judge(s):
    """Judge the finished CSV. Provenance is verified, not assumed."""
    judge_inputs(s)

    expected_exe = _sha16_checked(s["exe"], "measurement binary")
    expected_fx = fixtures_fingerprint(s)
    cmd = [sys.executable, JUDGE_SCRIPT, s["reference_csv"], s["out_csv"],
           "--expect-exe", expected_exe,
           "--expect-fixtures", expected_fx,
           "--expect-run-id", s["campaign_id"],
           "--expect-rows", str(s["rounds"])]
    print("command:", subprocess.list2cmdline(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=600)
    except subprocess.TimeoutExpired:
        raise SettingsError("the judge did not finish within 600 s")
    except OSError as exc:
        raise SettingsError("could not start the judge: %s" % exc)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return proc.returncode


def _qpc_per_ms():
    """QPC ticks per millisecond, read once so every run shares the divisor."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.QueryPerformanceFrequency.restype = wintypes.BOOL
    kernel32.QueryPerformanceFrequency.argtypes = [
        ctypes.POINTER(ctypes.c_longlong)]
    freq = ctypes.c_longlong()
    if not kernel32.QueryPerformanceFrequency(ctypes.byref(freq)):
        raise SettingsError("QueryPerformanceFrequency failed (win32 error %d)"
                            % ctypes.get_last_error())
    if freq.value <= 0:
        raise SettingsError("QueryPerformanceFrequency returned %d; a divisor "
                            "of zero is not usable" % freq.value)
    per_ms = freq.value / 1000.0
    if not math.isfinite(per_ms) or per_ms <= 0.0:
        raise SettingsError("QueryPerformanceFrequency returned an unusable "
                            "frequency %r" % freq.value)
    return per_ms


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
        # do_run has already preserved the partial CSV by the time this is
        # reached; nothing is finalised here.
        print("STOP: interrupted. Any partial data is in a .incomplete file.",
              file=sys.stderr)
        return 2
    except OSError as exc:
        print("STOP: filesystem error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
