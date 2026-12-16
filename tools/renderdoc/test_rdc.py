# SPDX-FileCopyrightText: Copyright 2026 Vibeden contributors
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of rdc.py's side (no RenderDoc needed): argument parsing, the job it writes, and that a replay that fails or
writes nothing, or never starts the script, is never taken as a result (exit 2). qrenderdoc is a stub of Popen.

  python3 -I tools/renderdoc/test_rdc.py [-v]
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rdc  # noqa: E402


class Parsing(unittest.TestCase):
    def test_resource_forms(self):
        self.assertEqual(rdc.resource("120337"), "ResourceId::120337")
        self.assertEqual(rdc.resource("ResourceId::120337"), "ResourceId::120337")
        for bad in ("", "abc", "ResourceId::x", "-5"):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                rdc.resource(bad)

    def test_points(self):
        self.assertEqual(rdc.point("32,160"), [32, 160])
        for bad in ("32", "32,", "a,b", "1,2,3", "-1,4"):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                rdc.point(bad)

    def test_key_value(self):
        self.assertEqual(rdc.key_value("eid=19795"), ("eid", "19795"))
        self.assertEqual(rdc.key_value("note=a=b"), ("note", "a=b"))
        for bad in ("eid", "=5"):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                rdc.key_value(bad)


class Jobs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.capture = Path(self.tmp.name) / "frame.rdc"
        self.capture.write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def job(self, *argv):
        return rdc.job_from_args(rdc.parser().parse_args(list(argv)), "R")

    def test_history_and_walk(self):
        job = self.job("history", str(self.capture), "120337", "1,2", "3,4")
        self.assertEqual(job["resource"], "ResourceId::120337")
        self.assertEqual(job["points"], [[1, 2], [3, 4]])
        self.assertEqual(job["capture"], str(self.capture.resolve()))
        self.assertNotIn("steps", job)
        self.assertEqual(self.job("walk", str(self.capture), "7", "5,6", "--steps", "3")["steps"], 3)

    def test_draw_and_script(self):
        job = self.job("draw", str(self.capture), "19799")
        self.assertEqual((job["eid"], job["save_textures"], job["disasm"]), (19799, None, None))
        job = self.job("script", str(self.capture), str(self.capture), "--arg", "a=1", "--arg", "b=2")
        self.assertEqual(job["args"], {"a": "1", "b": "2"})

    def test_missing_capture_is_a_usage_error(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            rdc.parser().parse_args(["actions", str(Path(self.tmp.name) / "none.rdc")])
        self.assertEqual(stop.exception.code, 2)


class Runs(unittest.TestCase):
    """main() against a stub of qrenderdoc: what the replay writes decides the exit code."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.qrenderdoc = Path(self.tmp.name) / "qrenderdoc.exe"
        self.qrenderdoc.write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, replay_writes, starts=True, extra=()):
        procs = []

        class FakeQrenderdoc:
            """Writes what the replay would at start, then exits at once (starts) or hangs until killed (not)."""

            def __init__(proc, cmd, env, **_):
                self.assertEqual(cmd[1:], ["--python", str(rdc.REPLAY_SCRIPT)])
                job = json.loads(Path(env["VIBERDEN_RDC_JOB"]).read_text())
                if starts:
                    Path(job["started"]).write_text("started")
                    if replay_writes is not None:
                        Path(job["result"]).write_text(json.dumps(replay_writes))
                proc.returncode = 0 if starts else None
                proc.killed = False
                procs.append(proc)

            def poll(proc):
                return proc.returncode

            def kill(proc):
                proc.killed, proc.returncode = True, 1

            def wait(proc):
                return proc.returncode

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(rdc.subprocess, "Popen", FakeQrenderdoc), redirect_stdout(out), redirect_stderr(err):
            code = rdc.main(["actions", str(self.qrenderdoc), "--qrenderdoc", str(self.qrenderdoc), *extra])
        return code, out.getvalue(), err.getvalue(), procs

    def test_result_is_printed(self):
        code, out, _, _ = self.run_main({"log": [], "error": None, "captures": [{"path": "x.rdc", "frame": 9}]})
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["captures"][0]["path"], "x.rdc")

    def test_replay_error_exits_2(self):
        code, out, err, _ = self.run_main({"log": [], "error": "Traceback: boom"})
        self.assertEqual(code, 2)
        self.assertIn("boom", err)
        self.assertIn("boom", out)  # the result is still written for whoever reads it

    def test_no_result_exits_2(self):
        code, out, err, _ = self.run_main(None)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("without a result", err)

    def test_script_never_started_stops_and_kills(self):
        # The qrenderdoc below the WindowsApps python alias hangs without running the script: stop, never wait it out.
        code, out, err, procs = self.run_main(None, starts=False, extra=["--start-wait", "0.2", "--timeout", "30"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("did not start the script", err)
        self.assertTrue(procs[0].killed)

    def test_missing_qrenderdoc_exits_1(self):
        # A wrong --qrenderdoc is an error even when the variable and the default path exist: never another qrenderdoc.
        never = mock.Mock(side_effect=AssertionError("qrenderdoc started"))
        with mock.patch.object(rdc, "DEFAULT_QRENDERDOC", str(self.qrenderdoc)), \
                mock.patch.dict(rdc.os.environ, {"RENDERDOC_QRENDERDOC": str(self.qrenderdoc)}), \
                mock.patch.object(rdc.subprocess, "Popen", never), redirect_stderr(io.StringIO()) as err:
            code = rdc.main(["actions", str(self.qrenderdoc), "--qrenderdoc", str(Path(self.tmp.name) / "none.exe")])
        self.assertEqual(code, 1)
        self.assertIn("qrenderdoc.exe not found", err.getvalue())


class Capture(unittest.TestCase):
    """The capture command against a stub of the emulator's control pipe."""

    class Client:
        def __init__(self, *states):
            self.states, self.calls = list(states), []

        def call(self, method):
            self.calls.append(method)
            if method == "capture_rdc":
                return {"state": "requested"}
            return {"rdc_capture": self.states.pop(0) if len(self.states) > 1 else self.states[0]}

    def test_waits_for_the_file(self):
        client = self.Client({"state": "requested"}, {"state": "capturing"}, {"state": "done", "path": "x.rdc"})
        result = rdc.capture(client, 5, poll=0)
        self.assertEqual(result["captures"], [{"path": "x.rdc"}])
        self.assertEqual(client.calls, ["capture_rdc", "status", "status", "status"])

    def test_failure_and_timeout_are_errors(self):
        with self.assertRaisesRegex(RuntimeError, "not loaded"):
            rdc.capture(self.Client({"state": "failed", "reason": "RenderDoc is not loaded"}), 5, poll=0)
        with self.assertRaisesRegex(RuntimeError, "still requested"):
            rdc.capture(self.Client({"state": "requested"}), 0, poll=0)


if __name__ == "__main__":
    unittest.main()
