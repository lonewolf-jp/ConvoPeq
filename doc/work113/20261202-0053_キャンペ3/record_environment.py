"""Record the environment a campaign-3 measurement ran in.

Writes `environment.json` next to this script: the binary, the fixtures, the
machine, the interpreter, and the git state. A later reader can compare two
campaigns and see whether the conditions were the same.

Usage:  python record_environment.py --settings settings.json
"""
import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def sh(args, cwd):
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120)
        return p.stdout.strip()
    except Exception as exc:
        return "<unavailable: %s>" % exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True)
    ap.add_argument("--repo", default=r"C:\VSC_Project\integ\ConvoPeq")
    ap.add_argument("--out", default=os.path.join(HERE, "environment.json"))
    args = ap.parse_args()

    with io.open(args.settings, encoding="utf-8") as fh:
        s = json.load(fh)

    env = {
        "recorded_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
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
            "commit": sh(["git", "rev-parse", "HEAD"], args.repo),
            "branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], args.repo),
            "dirty": bool(sh(["git", "status", "--porcelain"], args.repo)),
        },
        "scripts": {},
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

    for name in ("campaign3.py", "judge_campaign3.py", "verify_provenance.py",
                 "instrument_c3.py", "build_instrumented.bat"):
        p = os.path.join(HERE, name)
        env["scripts"][name] = {
            "sha256": sha256(p) if os.path.isfile(p) else None,
            "git_commit_at_run": env["git"]["commit"],
        }

    with io.open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(env, fh, ensure_ascii=False, indent=1)

    print("wrote", args.out)
    print("  commit :", env["git"]["commit"][:12], "| dirty:", env["git"]["dirty"])
    print("  binary :", env["binary"]["sha256"][:16] if env["binary"]["sha256"] else "MISSING")
    for name, info in env["fixtures"].items():
        ok = info["sha256"] and info["sha256"][:16] == info["sha16_expected"]
        print("  %-26s %s %s" % (name, (info["sha256"] or "")[:16],
                                 "OK" if ok else "MISMATCH"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
