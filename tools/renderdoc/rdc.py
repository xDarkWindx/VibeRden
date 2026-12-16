#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Vibeden contributors
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture and inspect a RenderDoc capture of the emulator from the command line (docs/tools.md).

Launch the emulator with the RenderDoc layer and the debug server first:
  tools\\windows\\viberden.ps1 run -Profile renderdoc -DebugServer \\\\.\\pipe\\viberden -Game <path>

  python -I tools/renderdoc/rdc.py capture --pipe \\\\.\\pipe\\viberden [--wait S]
      captures the next guest frame of the running emulator (capture_rdc); prints the .rdc path
  python -I tools/renderdoc/rdc.py actions CAPTURE [--save-last PNG]
      every draw, dispatch, clear, copy, resolve and present with its outputs, and the textures (size, format)
  python -I tools/renderdoc/rdc.py draw CAPTURE EID [--save-textures DIR] [--disasm DIR]
      what the fragment stage of EID reads and writes, its viewport and shaders; textures as PNG, fragment disassembly
  python -I tools/renderdoc/rdc.py history CAPTURE RESOURCE X,Y [X,Y ...]
      pixel history of each point of a texture (RESOURCE: 120337 or ResourceId::120337)
  python -I tools/renderdoc/rdc.py walk CAPTURE RESOURCE X,Y [X,Y ...] [--steps N]
      follows a point back through the draws that wrote it while each samples one texture (the first divergence)
  python -I tools/renderdoc/rdc.py script CAPTURE FILE [--arg KEY=VALUE ...]
      runs FILE inside the replay with ctl, rd, replay, job (job["args"]) and result; it fills result

The result is JSON on stdout (--out FILE writes it there). Each command but capture starts qrenderdoc.exe --python on
tools/renderdoc/rdc_replay.py, which gets the job through the VIBERDEN_RDC_JOB variable; qrenderdoc: --qrenderdoc, else
RENDERDOC_QRENDERDOC, else C:\\Program Files\\RenderDoc\\qrenderdoc.exe. Exit 0 with a result; 2 when the replay
reported an error, wrote nothing or never started the script (the error is printed); 1 on a usage error.

Start it from python.exe itself, not from the "python" alias of the Python install manager
(%LOCALAPPDATA%\\Microsoft\\WindowsApps): the alias runs python.exe under its packaged launcher, and a qrenderdoc
started below it never runs the script. rdc.py then stops after --start-wait seconds and names the python.exe to call.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "debug-server"))
import ctl  # noqa: E402

REPLAY_SCRIPT = HERE / "rdc_replay.py"
DEFAULT_QRENDERDOC = r"C:\Program Files\RenderDoc\qrenderdoc.exe"


def resource(text):
    """120337 or ResourceId::120337 -> ResourceId::120337 (how the replay names resources)."""
    text = text.strip()
    number = text.split("::")[-1]
    if not number.isdigit():
        raise argparse.ArgumentTypeError(f"not a resource id: {text!r}")
    return f"ResourceId::{int(number)}"


def point(text):
    try:
        x, y = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a point X,Y: {text!r}") from None
    if x < 0 or y < 0:
        raise argparse.ArgumentTypeError(f"negative coordinate: {text!r}")
    return [x, y]


def key_value(text):
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"not KEY=VALUE: {text!r}")
    return key, value


def existing_file(text):
    path = Path(text).resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"no such file: {text}")
    return str(path)


def output_dir(text):
    path = Path(text).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--qrenderdoc", help="path of qrenderdoc.exe")
    common.add_argument("--timeout", type=float, default=600, help="seconds the replay may take (default 600)")
    common.add_argument("--start-wait", type=float, default=30,
                        help="seconds qrenderdoc may take to start the script (default 30)")
    common.add_argument("--out", help="write the JSON result to this file instead of stdout")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, help_text):
        return sub.add_parser(name, help=help_text, parents=[common])

    c = add("capture", "capture the running emulator")
    c.add_argument("--pipe", required=True, help="control pipe of the emulator")
    c.add_argument("--wait", type=float, default=120, help="seconds to wait for the capture (default 120)")
    a = add("actions", "list the actions and textures of a capture")
    a.add_argument("capture", type=existing_file)
    a.add_argument("--save-last", help="PNG of the last draw's first colour target")
    d = add("draw", "resources, targets and shaders of one draw")
    d.add_argument("capture", type=existing_file)
    d.add_argument("eid", type=int)
    d.add_argument("--save-textures", type=output_dir, help="directory for the PNG of each texture read and target")
    d.add_argument("--disasm", type=output_dir, help="directory for the fragment shader disassembly")
    h = add("history", "pixel history of points of a texture")
    h.add_argument("capture", type=existing_file)
    h.add_argument("resource", type=resource)
    h.add_argument("points", type=point, nargs="+")
    w = add("walk", "follow points back through single-texture draws")
    w.add_argument("capture", type=existing_file)
    w.add_argument("resource", type=resource)
    w.add_argument("points", type=point, nargs="+")
    w.add_argument("--steps", type=int, default=12)
    s = add("script", "run a file inside the replay")
    s.add_argument("capture", type=existing_file)
    s.add_argument("script", type=existing_file)
    s.add_argument("--arg", type=key_value, action="append", default=[], dest="args")
    return p


def job_from_args(args, result_path):
    """The JSON job rdc_replay.py reads: the command's own fields, plus where to write the result."""
    job = {"command": args.command, "result": str(result_path), "started": str(result_path) + ".started",
           "capture": args.capture}
    if args.command == "actions" and args.save_last:
        job["save_last"] = str(Path(args.save_last).resolve())
    elif args.command == "draw":
        job.update(eid=args.eid, save_textures=args.save_textures, disasm=args.disasm)
    elif args.command in ("history", "walk"):
        job.update(resource=args.resource, points=args.points)
        if args.command == "walk":
            job["steps"] = args.steps
    elif args.command == "script":
        job.update(script=args.script, args=dict(args.args))
    return job


def find_qrenderdoc(explicit):
    for candidate in (explicit, os.environ.get("RENDERDOC_QRENDERDOC"), DEFAULT_QRENDERDOC):
        if candidate:
            if Path(candidate).is_file():
                return candidate
            if candidate is explicit:
                break
    raise FileNotFoundError("qrenderdoc.exe not found: pass --qrenderdoc or set RENDERDOC_QRENDERDOC")


def run_job(qrenderdoc, job, timeout, start_wait):
    """Runs the replay on the job; returns its result, or raises when it never started the script or wrote nothing."""
    with tempfile.TemporaryDirectory(prefix="viberden-rdc-") as tmp:
        job_path = Path(tmp) / "job.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        env = dict(os.environ, VIBERDEN_RDC_JOB=str(job_path))
        proc = subprocess.Popen([qrenderdoc, "--python", str(REPLAY_SCRIPT)], env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started = Path(job["started"])
        begin = time.monotonic()
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - begin
                if not started.is_file() and elapsed > start_wait:
                    raise RuntimeError(f"qrenderdoc did not start the script within {start_wait:g} s (started from "
                                       f"the WindowsApps python alias? run {sys.executable} directly)")
                if elapsed > timeout:
                    raise RuntimeError(f"the replay took more than {timeout:g} s")
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        result_path = Path(job["result"])
        if not result_path.is_file():
            raise RuntimeError(f"qrenderdoc exited {proc.returncode} without a result")
        return json.loads(result_path.read_text(encoding="utf-8"))


def capture(client, wait, poll=0.2):
    """Asks the emulator for a capture and waits for the file; returns the result, or raises RuntimeError."""
    client.call("capture_rdc")
    begin = time.monotonic()
    while True:
        progress = client.call("status").get("rdc_capture", {})
        state = progress.get("state")
        if state == "done":
            return {"log": [], "error": None, "captures": [{"path": progress["path"]}]}
        if state == "failed":
            raise RuntimeError(progress.get("reason", "capture failed"))
        if time.monotonic() - begin > wait:
            raise RuntimeError(f"no capture within {wait:g} s (still {state}): is the game drawing?")
        time.sleep(poll)


def emit(result, out):
    text = json.dumps(result, indent=1)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        print(text)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "capture":
        try:
            emit(capture(ctl.ControlClient(args.pipe), args.wait), args.out)
        except (RuntimeError, ValueError) as e:
            print(f"rdc: {e}", file=sys.stderr)
            return 2
        return 0
    try:
        qrenderdoc = find_qrenderdoc(args.qrenderdoc)
    except FileNotFoundError as e:
        print(f"rdc: {e}", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="viberden-rdc-out-") as tmp:
        job = job_from_args(args, Path(tmp) / "result.json")
        try:
            result = run_job(qrenderdoc, job, args.timeout, args.start_wait)
        except RuntimeError as e:
            print(f"rdc: {e}", file=sys.stderr)
            return 2
    emit(result, args.out)
    if result.get("error"):
        print(f"rdc: the replay failed:\n{result['error']}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
