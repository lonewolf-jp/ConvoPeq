"""Record the environment a campaign-3 measurement ran in.

Writes `environment.json` next to this script: the binary, the fixtures, the
machine, the interpreter, the git state and the SHA-256 of every script the
campaign depends on. A later reader can compare two campaigns and see whether
the conditions were the same, and can tell which version of each tool produced
the numbers.

Usage:  python record_environment.py --settings settings.json
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign3  # noqa: E402

# The anchor source is what instrument_c3.py edits a scratch copy of. It is
# part of the measurement's provenance too, so it is hashed below.
ANCHOR_SOURCE = os.path.join(os.path.dirname(HERE), "20261122-1652_236原因分析",
                             "instrument.py")

# Every file whose behaviour shapes a campaign-3 result.
SCRIPTS = (
    "campaign3.py",
    "win_job.py",
    "judge_campaign3.py",
    "verify_provenance.py",
    "instrument_c3.py",
    "build_instrumented.bat",
    "settings.json",
    "record_environment.py",
)

# The four --expect-* values campaign3.do_judge always passes to
# judge_campaign3.py. The tuple lives in campaign3, so the record cannot claim a
# different contract from the one the judge was actually called with.
JUDGE_EXPECTATIONS = campaign3.JUDGE_EXPECTATIONS

TESTS = (
    "test_campaign3.py",
    "test_csv_and_judge.py",
    "test_verify_provenance.py",
    "test_process_failures.py",
    "test_job_object.py",
    "test_success_path.py",
    "test_abnormal_exit.py",
)


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def sh(args, cwd):
    """Run a command and return its stdout; a non-zero exit is an error.

    An empty string from a failed command used to be recorded as though it were
    the real value (an empty branch, an empty commit). Now the failure stops the
    record instead of making it look complete.
    """
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit("ERROR: could not run %s: %s"
                         % (subprocess.list2cmdline(args), exc))
    if p.returncode != 0:
        raise SystemExit(
            "ERROR: %s failed (rc=%d): %s"
            % (subprocess.list2cmdline(args), p.returncode,
               (p.stderr or "").strip()[:300]))
    return p.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True)
    ap.add_argument("--repo", default=r"C:\VSC_Project\integ\ConvoPeq")
    ap.add_argument("--out", default=os.path.join(HERE, "environment.json"))
    args = ap.parse_args()

    with io.open(args.settings, encoding="utf-8") as fh:
        s = json.load(fh)

    head = sh(["git", "rev-parse", "HEAD"], args.repo)
    status = sh(["git", "status", "--porcelain"], args.repo)
    # only the files this campaign owns count as its own dirt; the worktree has
    # unrelated changes from other work and they must not be attributed here
    own_prefixes = ("doc/work113/20261202-0053_",)
    # Generated test output is not source dirt, but it is not committed either.
    # It is listed separately and hashed, so the record cannot imply that the
    # logs are part of the commit.
    artifact_markers = ("/test-", "/raw/", "/appdata/", "/__pycache__/")

    def is_artifact(line):
        return any(marker in line for marker in artifact_markers)

    own_lines = [line for line in status.splitlines()
                 if any(prefix in line for prefix in own_prefixes)]
    own_dirty = [line for line in own_lines if not is_artifact(line)]
    artifacts = [line for line in own_lines if is_artifact(line)]

    env = {
        "recorded_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "campaign_id": s["campaign_id"],
        "os": {
            "platform": platform.platform(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "binary": {
            "path": s["exe"],
            "size": os.path.getsize(s["exe"]) if os.path.isfile(s["exe"]) else None,
            "sha256": sha256(s["exe"]) if os.path.isfile(s["exe"]) else None,
        },
        "fixtures": {},
        "git": {
            "repo": args.repo,
            "commit": head,
            "branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], args.repo),
            "worktree_dirty": bool(status),
            "campaign_files_dirty": own_dirty,
            "generated_artifacts": artifacts,
            "test_logs_committed": bool(sh(
                ["git", "ls-files", "--",
                 "doc/work113/20261202-0053_キャンペ3/test-logs"], args.repo)),
        },
        "judging": {
            "script": "judge_campaign3.py",
            "fallback_allowed": False,
            "reference_csv": s["reference_csv"],
            "expectations_passed": list(JUDGE_EXPECTATIONS),
        },
        "instrumentation": {
            "script": "instrument_c3.py",
            "anchor_source": ANCHOR_SOURCE,
            "anchor_source_sha256": (sha256(ANCHOR_SOURCE)
                                     if os.path.isfile(ANCHOR_SOURCE) else None),
            "anchor_source_bytes": (os.path.getsize(ANCHOR_SOURCE)
                                    if os.path.isfile(ANCHOR_SOURCE) else None),
            "generated_header": "src/M236Trace.h",
            "writer_model": ("per-slot compare_exchange reservation and a "
                             "release ready flag; safe for concurrent Non-RT "
                             "writers"),
            "rt_marks": "none (D-02)",
        },
        "scripts": {},
        "tests": {},
        "test_logs": {},
        "environment_variables": {
            "CONVOPEQ_APPDATA_DIR": s["appdata_dir"],
            "CONVOPEQ_M236_TRACE": "<per-run trace file>",
        },
        "measurement": {
            "rounds": s["rounds"],
            "measurements": s["rounds"] * 4,
            "exit_ms": s["exit_ms"],
            "timeout_seconds": s["timeout_seconds"],
            "conditions": ["E0", "E1", "E2", "E3"],
        },
        "command": [s["exe"], "--cli-run", "--cli-exit-ms", str(s["exit_ms"]),
                    "--cli-log-file", s["log_file"]],
    }

    for name in sorted(s["fixtures"]):
        p = os.path.join(s["fixtures_dir"], name)
        env["fixtures"][name] = {
            "path": p,
            "size": os.path.getsize(p) if os.path.isfile(p) else None,
            "sha256": sha256(p) if os.path.isfile(p) else None,
            "sha16_expected": s["fixtures"][name],
        }

    # environment.json is not hashed into itself: that would be circular. It
    # names the commit and the script hashes; the file's own sha256 belongs in
    # the report, computed afterwards.
    for name in SCRIPTS:
        p = os.path.join(HERE, name)
        env["scripts"][name] = {
            "sha256": sha256(p) if os.path.isfile(p) else None,
            "bytes": os.path.getsize(p) if os.path.isfile(p) else None,
        }
    env["self_hashing"] = ("environment.json is excluded from scripts{}; its own "
                           "sha256 is recorded in phase-a-report.md")

    for name in TESTS:
        p = os.path.join(HERE, name)
        env["tests"][name] = {
            "sha256": sha256(p) if os.path.isfile(p) else None,
            "bytes": os.path.getsize(p) if os.path.isfile(p) else None,
        }

    logs_dir = os.path.join(HERE, "test-logs")
    if os.path.isdir(logs_dir):
        for base, dirs, files in os.walk(logs_dir):
            dirs.sort()
            for name in sorted(files):
                p = os.path.join(base, name)
                rel = os.path.relpath(p, logs_dir).replace(os.sep, "/")
                env["test_logs"][rel] = {
                    "sha256": sha256(p),
                    "bytes": os.path.getsize(p),
                }

    with io.open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(env, fh, ensure_ascii=False, indent=1)

    print("wrote", args.out)
    print("  commit :", (head or "<unknown>")[:12],
          "| worktree dirty:", env["git"]["worktree_dirty"],
          "| campaign files dirty:", len(own_dirty))
    print("  binary :", (env["binary"]["sha256"] or "MISSING")[:16])
    for name, info in env["fixtures"].items():
        ok = info["sha256"] and info["sha256"][:16] == info["sha16_expected"]
        print("  %-26s %s %s" % (name, (info["sha256"] or "")[:16],
                                 "OK" if ok else "MISMATCH"))
    for name, info in env["scripts"].items():
        print("  script %-22s %s" % (name, (info["sha256"] or "MISSING")[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
