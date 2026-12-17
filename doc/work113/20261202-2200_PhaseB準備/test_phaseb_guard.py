"""Regression tests for the Phase B guard (Issue #311).

Run with:
    python -m unittest -v test_phaseb_guard
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import phaseb_guard as guard


class GuardTestCase(unittest.TestCase):
    def assertGuardError(self, callback):
        try:
            callback()
        except Exception as exc:
            self.assertTrue(hasattr(guard, "GuardError"),
                            "the guard must define GuardError")
            self.assertIsInstance(exc, guard.GuardError)
        else:
            self.fail("operation returned normally instead of failing closed")


class FakeSnapshotKernel:
    def __init__(self, first=None, next_results=None, snapshot=123):
        self.snapshot = snapshot
        self.first = first
        self.next_results = list(next_results or [])
        self.closed = []

    def CreateToolhelp32Snapshot(self, flags, pid):
        return self.snapshot

    def Process32FirstW(self, snap, entry_ptr):
        if callable(self.first):
            return self.first(snap, entry_ptr)
        return self.first if self.first is not None else 0

    def Process32NextW(self, snap, entry_ptr):
        result = self.next_results.pop(0) if self.next_results else 0
        if callable(result):
            return result(snap, entry_ptr)
        return result

    def CloseHandle(self, handle):
        self.closed.append(handle)
        return 1


class PreflightFailureTests(GuardTestCase):
    def _kernel(self, fake, error):
        patcher = mock.patch.object(guard, "kernel32", fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        err = mock.patch.object(guard.ctypes, "get_last_error",
                                return_value=error)
        err.start()
        self.addCleanup(err.stop)

    def test_snapshot_failure_raises_instead_of_empty_list(self):
        for snapshot in (0, guard.INVALID_HANDLE_VALUE):
            with self.subTest(snapshot=snapshot):
                fake = FakeSnapshotKernel(snapshot=snapshot)
                self._kernel(fake, 5)
                self.assertGuardError(guard.exe_pids)
                self.assertEqual(fake.closed, [])
    def test_process32first_failure_raises_and_closes_snapshot(self):
        fake = FakeSnapshotKernel(first=0)
        self._kernel(fake, 5)
        self.assertGuardError(guard.exe_pids)
        self.assertEqual(fake.closed, [123])

    def test_process32first_no_more_files_is_normal_empty_snapshot(self):
        fake = FakeSnapshotKernel(first=0)
        self._kernel(fake, 18)  # ERROR_NO_MORE_FILES
        self.assertEqual(guard.exe_pids(), [])
        self.assertEqual(fake.closed, [123])
    def test_process32next_unexpected_error_raises(self):
        def first(_snap, ptr):
            entry = ctypes.cast(
                ptr, ctypes.POINTER(guard.PROCESSENTRY32W)).contents
            entry.szExeFile = "unrelated.exe"
            return 1

        fake = FakeSnapshotKernel(first=first, next_results=[0])
        self._kernel(fake, 5)
        self.assertGuardError(guard.exe_pids)
        self.assertEqual(fake.closed, [123])

    def test_process32next_no_more_files_is_normal_end(self):
        def first(_snap, ptr):
            entry = ctypes.cast(
                ptr, ctypes.POINTER(guard.PROCESSENTRY32W)).contents
            entry.szExeFile = "unrelated.exe"
            return 1

        fake = FakeSnapshotKernel(first=first, next_results=[0])
        self._kernel(fake, 18)  # ERROR_NO_MORE_FILES
        self.assertEqual(guard.exe_pids(), [])
        self.assertEqual(fake.closed, [123])

    def test_powershell_launch_and_timeout_fail_closed(self):
        for failure in (OSError("powershell unavailable"),
                        subprocess.TimeoutExpired("powershell", 60)):
            with self.subTest(failure=repr(failure)):
                with mock.patch.object(guard.subprocess, "run",
                                       side_effect=failure):
                    self.assertGuardError(guard.campaign3_runs)

    def test_powershell_exit_and_json_failures_fail_closed(self):
        failures = [
            subprocess.CompletedProcess([], 1, "", "provider failed"),
            subprocess.CompletedProcess([], 1, '[{"ProcessId":123,"CommandLine":"python.exe campaign3.py --run"}]', "provider failed"),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "{bad json", ""),
            subprocess.CompletedProcess([], 0, "null", ""),
            subprocess.CompletedProcess([], 0, "{}", ""),
            subprocess.CompletedProcess([], 0, "[null]", ""),
            subprocess.CompletedProcess([], 0, '[{"ProcessId":true,"CommandLine":"x"}]', ""),
            subprocess.CompletedProcess([], 0, '[{"ProcessId":123,"CommandLine":null}]', ""),
        ]
        for failure in failures:
            with self.subTest(failure=repr(failure)):
                with mock.patch.object(guard.subprocess, "run",
                                       return_value=failure):
                    self.assertGuardError(guard.campaign3_runs)

    def test_valid_empty_and_singleton_process_results(self):
        with mock.patch.object(
                guard.subprocess, "run",
                return_value=subprocess.CompletedProcess([], 0, "[]", "")):
            self.assertEqual(guard.campaign3_runs(), [])
        payload = json.dumps({
            "ProcessId": 123,
            "CommandLine": r'python.exe "C:\work\campaign3.py" --run'
        })
        with mock.patch.object(
                guard.subprocess, "run",
                return_value=subprocess.CompletedProcess([], 0, payload, "")):
            self.assertEqual(
                guard.campaign3_runs(),
                [(123, r'python.exe "C:\work\campaign3.py" --run')])


class CommandLineMatchingTests(unittest.TestCase):
    def test_only_exact_script_and_run_tokens_match(self):
        self.assertTrue(hasattr(guard, "is_campaign3_run_command"),
                        "strict command-line parser is missing")
        cases = {
            r'python.exe "C:\work dir\campaign3.py" --settings x --run': True,
            r'python.exe campaign3.py --run': True,
            r'python.exe -u campaign3.py --run': True,
            r'python.exe -X dev "C:\work dir\campaign3.py" --run': True,
            r'python.exe -c "campaign3.py --run"': False,
            r'python.exe other.py campaign3.py --run': False,
            r'python.exe campaign3.py --dry-run': False,
            r'python.exe campaign3.py --runner': False,
            r'python.exe campaign3.py --run=1': False,
            r'python.exe campaign3.py --foo=--run': False,
            r'python.exe not_campaign3.py --run': False,
            r'python.exe campaign3.py.bak --run': False,
            r'python.exe other.py --run': False,
        }
        for command_line, expected in cases.items():
            with self.subTest(command_line=command_line):
                self.assertIs(
                    guard.is_campaign3_run_command(command_line), expected)


class WatchdogFailureTests(GuardTestCase):
    def test_exe_probe_failure_records_violation_and_stops(self):
        self.assertTrue(hasattr(guard, "watchdog_check"),
                        "watchdog_check test seam is missing")
        state = {"max_exe": 0, "exe_samples": 0, "violations": [],
                 "cmdline_checks": 0, "other_runs": []}
        stop = guard.threading.Event()
        with mock.patch.object(guard, "exe_pids",
                               side_effect=RuntimeError("snapshot failed")):
            guard.watchdog_check(state, stop, child_pid=123,
                                 last_cmd_check=0.0, now_fn=lambda: "T0",
                                 monotonic_fn=lambda: 10.0)
        self.assertTrue(stop.is_set())
        self.assertEqual(len(state["violations"]), 1)
        self.assertEqual(state["violations"][0]["kind"], "watchdog error")

    def test_powershell_probe_failure_records_violation_and_stops(self):
        self.assertTrue(hasattr(guard, "watchdog_check"),
                        "watchdog_check test seam is missing")
        state = {"max_exe": 0, "exe_samples": 0, "violations": [],
                 "cmdline_checks": 0, "other_runs": []}
        stop = guard.threading.Event()
        with mock.patch.object(guard, "exe_pids", return_value=[]), \
             mock.patch.object(guard, "campaign3_runs",
                               side_effect=RuntimeError("powershell failed")):
            guard.watchdog_check(state, stop, child_pid=123,
                                 last_cmd_check=0.0, now_fn=lambda: "T0",
                                 monotonic_fn=lambda: 10.0)
        self.assertTrue(stop.is_set())
        self.assertEqual(len(state["violations"]), 1)
        self.assertEqual(state["violations"][0]["kind"], "watchdog error")


class SpawnAndStopIntegrationTests(unittest.TestCase):
    def _wait_for_file(self, path, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if os.path.exists(path):
                return True
            time.sleep(0.02)
        return os.path.exists(path)

    def test_job_object_creation_failure_stops_before_child(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-311-") as temp:
            marker = os.path.join(temp, "marker.txt")
            child_script = os.path.join(temp, "fake_campaign.py")
            with open(child_script, "w", encoding="utf-8") as fh:
                fh.write(
                    "from pathlib import Path\n"
                    f"Path({marker!r}).write_text('ran', encoding='utf-8')\n")
            with mock.patch.object(
                    guard.win_job, "JobObject",
                    side_effect=guard.win_job.JobError(
                        "CreateJobObjectW failed (forced for test)")):
                with self.assertRaises(guard.GuardError) as caught:
                    guard._create_child_in_job(
                        [sys.executable, child_script], cwd=temp)
            self.assertEqual(caught.exception.exit_code, 5)
            self.assertFalse(os.path.exists(marker))
    def test_assign_failure_never_runs_child_and_confirms_exit(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-311-") as temp:
            marker = os.path.join(temp, "marker.txt")
            child_script = os.path.join(temp, "fake_campaign.py")
            with open(child_script, "w", encoding="utf-8") as fh:
                fh.write(
                    "from pathlib import Path\n"
                    f"Path({marker!r}).write_text('ran', encoding='utf-8')\n")
            with self.assertRaises(guard.GuardError) as caught:
                guard._create_child_in_job(
                    [sys.executable, child_script], cwd=temp,
                    force_assign_failure=True)
            self.assertEqual(caught.exception.exit_code, 5)
            self.assertIs(caught.exception.child_exit_confirmed, True)
            self.assertFalse(os.path.exists(marker))

    def test_resume_thread_count_above_one_is_not_treated_as_started(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-311-") as temp:
            marker = os.path.join(temp, "marker.txt")
            child_script = os.path.join(temp, "fake_campaign.py")
            with open(child_script, "w", encoding="utf-8") as fh:
                fh.write(
                    "from pathlib import Path\n"
                    f"Path({marker!r}).write_text('ran', encoding='utf-8')\n")
            with self.assertRaises(guard.GuardError) as caught:
                with mock.patch.object(guard.kernel32, "ResumeThread",
                                      return_value=2):
                    guard._create_child_in_job(
                        [sys.executable, child_script], cwd=temp)
            self.assertEqual(caught.exception.exit_code, 5)
            self.assertIs(caught.exception.child_exit_confirmed, True)
            self.assertFalse(caught.exception.child_may_have_run)
            self.assertFalse(os.path.exists(marker))
    def test_ctrl_break_handler_can_exit_within_grace_period(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-311-") as temp:
            child_script = os.path.join(temp, "break_child.py")
            ready = os.path.join(temp, "ready.txt")
            stopped = os.path.join(temp, "stopped.txt")
            incomplete = os.path.join(temp, "campaign3.csv.incomplete")
            with open(child_script, "w", encoding="utf-8") as fh:
                fh.write(
                    "import signal, time\n"
                    "from pathlib import Path\n"
                    "def stop(_sig, _frame):\n"
                    f"    Path({stopped!r}).write_text('stopped', encoding='utf-8')\n"
                    f"    Path({incomplete!r}).write_text('partial', encoding='utf-8')\n"
                    "    raise SystemExit(0)\n"
                    "signal.signal(signal.SIGBREAK, stop)\n"
                    f"Path({ready!r}).write_text('ready', encoding='utf-8')\n"
                    "while True: time.sleep(0.05)\n")
            child = guard._create_child_in_job([sys.executable, child_script], temp)
            try:
                self.assertTrue(self._wait_for_file(ready))
                result = guard._stop_child(child, grace_seconds=3)
                self.assertTrue(result.ctrl_break_sent)
                self.assertFalse(result.forced)
                self.assertTrue(os.path.exists(stopped))
                self.assertTrue(os.path.isfile(incomplete))
                self.assertTrue(result.exit_confirmed)
            finally:
                child.close()

    def test_default_sigbreak_leaves_tmp_for_campaign3_next_run(self):
        import importlib.util

        with tempfile.TemporaryDirectory(prefix="phaseb-311-") as temp:
            child_script = os.path.join(temp, "default_break.py")
            output_csv = os.path.join(temp, "campaign3.csv")
            tmp_out = output_csv + ".tmp"
            with open(child_script, "w", encoding="utf-8") as fh:
                fh.write(
                    "import time\n"
                    "from pathlib import Path\n"
                    f"Path({tmp_out!r}).write_text('partial', encoding='utf-8')\n"
                    "while True: time.sleep(1)\n")
            child = guard._create_child_in_job(
                [sys.executable, child_script], cwd=temp)
            try:
                self.assertTrue(self._wait_for_file(tmp_out))
                result = guard._stop_child(child, grace_seconds=3)
            finally:
                child.close()

            self.assertTrue(result.ctrl_break_sent)
            self.assertFalse(result.forced)
            self.assertTrue(result.exit_confirmed)
            self.assertTrue(os.path.isfile(tmp_out))
            self.assertFalse(os.path.exists(output_csv + ".incomplete"))

            campaign3_path = os.path.join(
                os.path.dirname(HERE), "20261202-0053_キャンペ3", "campaign3.py")
            spec = importlib.util.spec_from_file_location(
                "campaign3_issue311_test", campaign3_path)
            module = importlib.util.module_from_spec(spec)
            with mock.patch.dict(sys.modules, {"win_job": guard.win_job}):
                spec.loader.exec_module(module)
                kept = module._stash_stale_tmp(tmp_out, output_csv)
            self.assertEqual(kept, output_csv + ".tmp.previous")
            self.assertFalse(os.path.exists(tmp_out))
            with open(kept, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "partial")
    def test_ignored_sigbreak_is_forced_after_grace_period(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-311-") as temp:
            child_script = os.path.join(temp, "ignore_break.py")
            ready = os.path.join(temp, "ready.txt")
            with open(child_script, "w", encoding="utf-8") as fh:
                fh.write(
                    "import signal, time\n"
                    "from pathlib import Path\n"
                    "signal.signal(signal.SIGBREAK, signal.SIG_IGN)\n"
                    f"Path({ready!r}).write_text('ready', encoding='utf-8')\n"
                    "while True: time.sleep(1)\n")
            child = guard._create_child_in_job([sys.executable, child_script], temp)
            try:
                self.assertTrue(self._wait_for_file(ready))
                result = guard._stop_child(child, grace_seconds=0.5)
                self.assertTrue(result.ctrl_break_sent)
                self.assertTrue(result.forced)
                self.assertTrue(result.exit_confirmed)
                self.assertTrue(result.job_tree_exit_confirmed)
            finally:
                child.close()


class StopResultTests(unittest.TestCase):
    def test_ctrl_break_exit_forces_only_remaining_job_members(self):
        class FakeJob:
            terminated = False

            def active_processes(self):
                return 1

            def terminate(self):
                self.terminated = True

            def wait_empty(self, timeout):
                return True

        class FakeChild:
            pid = 43210
            job = FakeJob()

            def wait(self, timeout=None):
                return 0

        child = FakeChild()
        with mock.patch.object(guard.kernel32, "GenerateConsoleCtrlEvent",
                               return_value=1):
            result = guard._stop_child(child, grace_seconds=0.1)
        self.assertTrue(child.job.terminated)
        self.assertTrue(result.ctrl_break_sent)
        self.assertTrue(result.forced)
        self.assertTrue(result.exit_confirmed)
        self.assertTrue(result.job_tree_exit_confirmed)
        self.assertIn("remaining job member", result.detail)

class CliContractTests(unittest.TestCase):
    def test_existing_cli_arguments_remain_available(self):
        parser = guard.build_parser()
        actions = {option for action in parser._actions
                   for option in action.option_strings}
        self.assertTrue({
            "--campaign-dir", "--settings", "--probe-seconds",
            "--output-log", "--summary"
        }.issubset(actions))


class LiveProcessQueryTests(unittest.TestCase):
    def test_powershell_51_and_pwsh_detect_only_exact_run_token(self):
        import shutil
        shells = ["powershell"]
        if shutil.which("pwsh"):
            shells.append("pwsh")
        for executable in shells:
            for argument, expected in (
                    ("--run", True), ("--dry-run", False),
                    ("--runner", False), ("--run=1", False),
                    ("--foo=--run", False)):
                with self.subTest(shell=executable, argument=argument):
                    with tempfile.TemporaryDirectory(prefix="phaseb-query-") as temp:
                        script = os.path.join(temp, "campaign3.py")
                        with open(script, "w", encoding="utf-8") as fh:
                            fh.write("import time\ntime.sleep(60)\n")
                        child = subprocess.Popen(
                            [sys.executable, script, argument], cwd=temp,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=guard.CREATE_NEW_PROCESS_GROUP)
                        try:
                            time.sleep(0.15)
                            matches = guard.campaign3_runs(
                                timeout=10, executable=executable)
                            found = any(pid == child.pid for pid, _ in matches)
                            self.assertIs(found, expected)
                        finally:
                            if child.poll() is None:
                                child.terminate()
                            child.wait(timeout=5)


class MainExitCodeTests(unittest.TestCase):
    def _run_main(self, argv, patch_specs):
        from contextlib import ExitStack
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(guard.sys, "argv", argv))
            for target, attribute, kwargs in patch_specs:
                stack.enter_context(mock.patch.object(target, attribute, **kwargs))
            return guard.main()

    def test_mutex_conflict_remains_exit_4(self):
        self.assertEqual(self._run_main(
            ["phaseb_guard.py"], [
                (guard, "acquire_mutex", {"return_value": None}),
                (guard, "read_lock", {"return_value": None}),
            ]), 4)

    def test_stale_lock_remains_exit_6_and_is_not_deleted(self):
        remove_mock = mock.Mock()
        with tempfile.TemporaryDirectory(prefix="phaseb-main-"):
            result = self._run_main(
                ["phaseb_guard.py"], [
                    (guard, "acquire_mutex", {"return_value": 1234}),
                    (guard, "read_lock", {"return_value": {"pid": 99}}),
                    (guard.kernel32, "CloseHandle", {"return_value": 1}),
                    (guard.os, "remove", {"side_effect": remove_mock}),
                ])
        self.assertEqual(result, 6)
        remove_mock.assert_not_called()
    def test_preflight_query_failure_remains_exit_5(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-main-") as temp:
            self.assertEqual(self._run_main(
                ["phaseb_guard.py", "--campaign-dir", temp], [
                    (guard, "acquire_mutex", {"return_value": 1234}),
                    (guard, "read_lock", {"return_value": None}),
                    (guard, "write_lock", {}),
                    (guard, "campaign3_runs", {
                        "side_effect": guard.GuardError("query failed")}),
                    (guard.kernel32, "CloseHandle", {"return_value": 1}),
                    (guard.os, "remove", {}),
                ]), 5)

    def test_job_assignment_failure_remains_exit_5(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-main-") as temp:
            self.assertEqual(self._run_main(
                ["phaseb_guard.py", "--campaign-dir", temp,
                 "--output-log", os.path.join(temp, "out.log")], [
                    (guard, "acquire_mutex", {"return_value": 1234}),
                    (guard, "read_lock", {"return_value": None}),
                    (guard, "write_lock", {}),
                    (guard, "campaign3_runs", {"return_value": []}),
                    (guard, "exe_pids", {"return_value": []}),
                    (guard.os.path, "isfile", {"return_value": True}),
                    (guard, "_create_child_in_job", {
                        "side_effect": guard.GuardError(
                            "AssignProcessToJobObject failed")}),
                    (guard.kernel32, "CloseHandle", {"return_value": 1}),
                    (guard.os, "remove", {}),
                ]), 5)

    def test_preflight_snapshot_failure_remains_exit_5(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-main-") as temp:
            self.assertEqual(self._run_main(
                ["phaseb_guard.py", "--campaign-dir", temp], [
                    (guard, "acquire_mutex", {"return_value": 1234}),
                    (guard, "read_lock", {"return_value": None}),
                    (guard, "write_lock", {}),
                    (guard, "campaign3_runs", {"return_value": []}),
                    (guard, "exe_pids", {"side_effect": guard.GuardError(
                        "CreateToolhelp32Snapshot failed")}),
                    (guard.kernel32, "CloseHandle", {"return_value": 1}),
                    (guard.os, "remove", {}),
                ]), 5)

    def test_spawn_cleanup_unconfirmed_maps_to_exit_7(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-main-") as temp:
            self.assertEqual(self._run_main(
                ["phaseb_guard.py", "--campaign-dir", temp,
                 "--output-log", os.path.join(temp, "out.log")], [
                    (guard, "acquire_mutex", {"return_value": 1234}),
                    (guard, "read_lock", {"return_value": None}),
                    (guard, "write_lock", {}),
                    (guard, "campaign3_runs", {"return_value": []}),
                    (guard, "exe_pids", {"return_value": []}),
                    (guard.os.path, "isfile", {"return_value": True}),
                    (guard, "_create_child_in_job", {"side_effect": guard.GuardError(
                        "child cleanup unconfirmed", child_exit_confirmed=False)}),
                    (guard.kernel32, "CloseHandle", {"return_value": 1}),
                    (guard.os, "remove", {}),
                ]), 7)
    def test_spawn_job_tree_unconfirmed_maps_to_exit_7(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-main-") as temp:
            self.assertEqual(self._run_main(
                ["phaseb_guard.py", "--campaign-dir", temp,
                 "--output-log", os.path.join(temp, "out.log")], [
                    (guard, "acquire_mutex", {"return_value": 1234}),
                    (guard, "read_lock", {"return_value": None}),
                    (guard, "write_lock", {}),
                    (guard, "campaign3_runs", {"return_value": []}),
                    (guard, "exe_pids", {"return_value": []}),
                    (guard.os.path, "isfile", {"return_value": True}),
                    (guard, "_create_child_in_job", {"side_effect": guard.GuardError(
                        "Job Object tree cleanup unconfirmed",
                        child_exit_confirmed=True,
                        job_tree_exit_confirmed=False,
                        child_may_have_run=True)}),
                    (guard.kernel32, "CloseHandle", {"return_value": 1}),
                    (guard.os, "remove", {}),
                ]), 7)
    def test_watchdog_violation_remains_exit_7(self):
        import io

        class FakeChild:
            pid = 98765
            stdout = io.StringIO("")

            def close(self):
                return None

            def wait(self, timeout=None):
                return None

        def stop_watchdog(state, stop, child_pid, last_cmd):
            state["violations"].append({"kind": "watchdog error",
                                        "error": "forced test failure"})
            stop.set()
            return last_cmd

        with tempfile.TemporaryDirectory(prefix="phaseb-main-") as temp:
            self.assertEqual(self._run_main(
                ["phaseb_guard.py", "--campaign-dir", temp,
                 "--output-log", os.path.join(temp, "out.log"),
                 "--summary", os.path.join(temp, "summary.json")], [
                    (guard, "acquire_mutex", {"return_value": 1234}),
                    (guard, "read_lock", {"return_value": None}),
                    (guard, "write_lock", {}),
                    (guard, "campaign3_runs", {"return_value": []}),
                    (guard, "exe_pids", {"return_value": []}),
                    (guard.os.path, "isfile", {"return_value": True}),
                    (guard, "_create_child_in_job", {"return_value": FakeChild()}),
                    (guard, "watchdog_check", {"side_effect": stop_watchdog}),
                    (guard, "_stop_child", {"return_value": guard.StopResult(
                        True, True, True, 1, True)}),
                    (guard.kernel32, "CloseHandle", {"return_value": 1}),
                    (guard.os, "remove", {}),
                ]), 7)

class GuardMainSuccessTests(unittest.TestCase):
    def test_real_guard_launches_campaign_and_captures_stdout(self):
        with tempfile.TemporaryDirectory(prefix="phaseb-main-live-") as temp:
            script = os.path.join(temp, "campaign3.py")
            settings = os.path.join(temp, "settings.json")
            output_log = os.path.join(temp, "stdout.log")
            summary_path = os.path.join(temp, "summary.json")
            lock_path = os.path.join(temp, "phaseb-run.lock")
            with open(script, "w", encoding="utf-8") as fh:
                fh.write("print('fake-campaign-output', flush=True)\n")
            with open(settings, "w", encoding="utf-8") as fh:
                fh.write("{}")

            from contextlib import ExitStack
            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(guard.sys, "argv", [
                    "phaseb_guard.py", "--campaign-dir", temp,
                    "--settings", "settings.json",
                    "--output-log", output_log, "--summary", summary_path]))
                stack.enter_context(mock.patch.object(guard, "LOCK_PATH", lock_path))
                stack.enter_context(mock.patch.object(
                    guard, "MUTEX_NAME",
                    "Local\\ConvoPeq.PhaseB.Issue311.Test.%d" % os.getpid()))
                stack.enter_context(mock.patch.object(guard, "exe_pids", return_value=[]))
                result = guard.main()

            self.assertEqual(result, 0)
            with open(output_log, encoding="utf-8") as fh:
                self.assertIn("fake-campaign-output", fh.read())
            with open(summary_path, encoding="utf-8") as fh:
                summary = json.load(fh)
            self.assertEqual(summary["child_rc"], 0)
            self.assertEqual(summary["violations"], [])
            self.assertIn(".tmp.previous", summary["partial_output_policy"])
            self.assertFalse(os.path.exists(lock_path))

if __name__ == "__main__":
    unittest.main(verbosity=2)
