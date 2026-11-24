"""Characterise the EngineISR retire-latency tail seen in the 20 s live evidence run.

The 4 s, 10 s and 20 s runs of the live evidence mode all failed the retire_delay
scenario. The EQ domain is flat at 40 observations over 50 ms in every run, which
reads as a start-up burst, but the 20 s run also had two EngineISR observations over
50 ms (max 66.1 ms) that the 4 s and 10 s runs did not. This script repeats the
measurement across durations and across two publication-churn conditions, so the
tail can be judged on more than one sample.

What it measures, per run:
    - the retire-latency aggregates the app writes (retireLatencyClassified), split
      by domain, path and over-50 ms count
    - the retire_delay scenario result, the audio callback count and the device

Each sweep gets its own working directory (%TEMP%\opencode\isrtail_<csv name>), so a
second sweep cannot delete the raw evidence of the first.

What it does not do:
    - it does not change the 50 ms threshold, the gate or any judgement
    - it does not write into the campaign folders; every run uses its own directory
    - it guards %APPDATA%\\ConvoPeq with profile_guard, like the measurement campaigns

Usage:
    python isr_tail_sweep.py            run every condition, write isr_tail_sweep.csv
    python isr_tail_sweep.py --plan     print the conditions and exit
    python isr_tail_sweep.py --kind baseline --ms 20000 --n 20 --out isr_tail_isr20.csv
                                        run one condition many times, for the rate of
                                        the rare EngineISR tail

The output CSV is appended per run, and an existing file is not overwritten: move
it away first, so a second sweep cannot be mistaken for the first.
"""
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "isr_tail_sweep.csv")

EXE = os.environ.get(
    "CONVOPEQ_TAIL_EXE",
    os.path.join(REPO, "build", "ConvoPeq_artefacts", "Release", "ConvoPeq.exe"))

WORK_BASE = os.path.join(
    os.environ.get("TEMP") or os.environ.get("TMP") or os.path.expanduser("~"),
    "opencode")

GUARD_PY = os.path.join(
    REPO, "doc", "work113", "20261122-1944_236ゲート改定", "profile_guard.py")

# (kind, exit_ms, repeats). The durations bracket the earlier 4/10/20 s probes; the
# two burst conditions drive extra publications at the 20 s length.
CONDITIONS = (
    ("baseline", 4000, 3),
    ("baseline", 10000, 3),
    ("baseline", 20000, 3),
    ("baseline", 40000, 3),
    ("bypass_burst", 20000, 2),
    ("intent_burst", 20000, 2),
)

FIELDS = (
    "run", "kind", "exit_ms", "repeat", "rc", "seconds",
    "eq_count", "eq_over50", "eq_max_ms",
    "isr_count", "isr_over50", "isr_max_ms",
    "isr_driver_over50", "isr_driver_max_ms",
    "isr_ebr_over50", "isr_ebr_max_ms",
    "requests", "completions", "excluded",
    "scenario", "scenario_reason", "observations", "scenario_max_ms",
    "callbacks", "device", "status",
)


def load_guard():
    spec = importlib.util.spec_from_file_location("profile_guard", GUARD_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Guard()


def domain(report, name):
    for entry in report["retireLatencyClassified"]["domains"]:
        if entry["id"] == name:
            return entry
    return {}


def path_of(entry, name):
    for row in entry.get("paths", []):
        if row.get("name") == name:
            return row
    return {}


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def command(kind, exit_ms):
    args = [EXE, "--verify-runtime-evidence-live", "--cli-run", "--cli-exit-ms", str(exit_ms)]
    if kind == "bypass_burst":
        args += ["--cli-bypass-burst-count", "10",
                 "--cli-bypass-burst-interval-ms", "1500",
                 "--cli-bypass-burst-alternate", "1"]
    elif kind == "intent_burst":
        args += ["--cli-intent-burst-count", "10",
                 "--cli-intent-burst-interval-ms", "1500"]
    return args


def run_one(index, kind, exit_ms, repeat, work_root):
    work = os.path.join(work_root, "run%02d" % index)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)

    env = dict(os.environ)
    env["CONVO_ISR_RUNTIME_RUN_ID"] = "isrtail-%02d" % index

    started = time.monotonic()
    proc = subprocess.run(command(kind, exit_ms), cwd=work, env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          timeout=exit_ms / 1000.0 + 120.0)
    seconds = round(time.monotonic() - started, 2)

    evidence = os.path.join(work, "evidence")
    hb = read_json(os.path.join(evidence, "hb_violation_report.json")) or {}
    live = read_json(os.path.join(evidence, "live_runtime_evidence.json")) or {}

    eq = domain(hb, "EQ")
    isr = domain(hb, "EngineISR")
    isr_queue = path_of(isr, "queue")
    driver = isr_queue.get("driverWait", {})
    ebr = isr_queue.get("ebrWait", {})
    totals = hb.get("retireLatencyClassified", {}).get("totals", {})
    scenario = {}
    for entry in hb.get("scenarioResults", []):
        if entry.get("name") == "retire_delay":
            scenario = entry

    row = {
        "run": index, "kind": kind, "exit_ms": exit_ms, "repeat": repeat,
        "rc": proc.returncode, "seconds": seconds,
        "eq_count": eq.get("count", ""), "eq_over50": eq.get("over50ms", ""),
        "eq_max_ms": round(eq.get("maxNs", 0) / 1e6, 1) if eq else "",
        "isr_count": isr.get("count", ""), "isr_over50": isr.get("over50ms", ""),
        "isr_max_ms": round(isr.get("maxNs", 0) / 1e6, 1) if isr else "",
        "isr_driver_over50": driver.get("over50ms", ""),
        "isr_driver_max_ms": round(driver.get("maxNs", 0) / 1e6, 1) if driver else "",
        "isr_ebr_over50": ebr.get("over50ms", ""),
        "isr_ebr_max_ms": round(ebr.get("maxNs", 0) / 1e6, 1) if ebr else "",
        "requests": totals.get("requests", ""),
        "completions": totals.get("completions", ""),
        "excluded": totals.get("excluded", ""),
        "scenario": scenario.get("result", ""), "scenario_reason": scenario.get("reason", ""),
        "observations": scenario.get("observations", ""),
        "scenario_max_ms": round(scenario.get("maxLatencyNs", 0) / 1e6, 1) if scenario else "",
        "callbacks": live.get("runtime", {}).get("audioCallbackCount", ""),
        "device": live.get("runtime", {}).get("deviceName", ""),
        "status": hb.get("status", "missing" if not hb else ""),
    }
    print("%02d %-12s %5d ms run%d  rc=%d  EQ %s/%s over50  ISR %s/%s over50  max %s/%s ms  cb=%s"
          % (index, kind, exit_ms, repeat, proc.returncode,
             row["eq_count"], row["eq_over50"], row["isr_count"], row["isr_over50"],
             row["eq_max_ms"], row["isr_max_ms"], row["callbacks"]), flush=True)
    return row


def option(name, default=None):
    if name in sys.argv[1:]:
        index = sys.argv.index(name)
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return default


def conditions():
    kind = option("--kind")
    if kind is None:
        return CONDITIONS, OUT
    exit_ms = int(option("--ms", "20000"))
    repeats = int(option("--n", "20"))
    out = option("--out", "isr_tail_single.csv")
    return ((kind, exit_ms, repeats),), os.path.join(HERE, out)


def main():
    if "--plan" in sys.argv[1:]:
        for kind, exit_ms, repeats in CONDITIONS:
            print("%-12s %5d ms x %d" % (kind, exit_ms, repeats))
        return

    if not os.path.exists(EXE):
        raise SystemExit("measurement binary is missing: %s" % EXE)

    plan, out = conditions()
    if os.path.exists(out):
        raise SystemExit("%s already exists; move it away before a second sweep" % out)

    # One working directory per output file: a second sweep must not delete the raw
    # evidence of the first (this happened once, see the report's limitations).
    work_root = os.path.join(WORK_BASE, "isrtail_" + os.path.splitext(os.path.basename(out))[0])

    guard = load_guard()
    rows = []
    index = 0
    guard.save()
    try:
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            fh.flush()
            for kind, exit_ms, repeats in plan:
                for repeat in range(1, repeats + 1):
                    index += 1
                    row = run_one(index, kind, exit_ms, repeat, work_root)
                    rows.append(row)
                    writer.writerow(row)
                    fh.flush()
    finally:
        guard.restore()

    print("wrote", out, "rows", len(rows))
    over = [r for r in rows if isinstance(r["isr_over50"], int) and r["isr_over50"] > 0]
    print("runs with an EngineISR observation over 50 ms: %d of %d" % (len(over), len(rows)))
    for r in over:
        print("  %-12s %5d ms  max %s ms  over50 %s  (driver %s / ebr %s)"
              % (r["kind"], r["exit_ms"], r["isr_max_ms"], r["isr_over50"],
                 r["isr_driver_over50"], r["isr_ebr_over50"]))


if __name__ == "__main__":
    main()
