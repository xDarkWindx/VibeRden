#!/usr/bin/env python3
"""VibeRden RenderDoc CLI helper for first-divergence visual triage (stdlib-only).

Supports `capture`, `actions`, `draw`, `history`, and `pixel` subcommands with
clean error reporting when `renderdoccmd` is absent.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


class RenderDocUnavailableError(RuntimeError):
    """Raised when `renderdoccmd` cannot be found on PATH or at the given path."""


def resolve_renderdoccmd(explicit: str | None = None) -> str:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise RenderDocUnavailableError(
                f"renderdoccmd binary not found at {explicit!r}"
            )
        return str(path)
    found = shutil.which("renderdoccmd")
    if not found:
        raise RenderDocUnavailableError(
            "renderdoccmd was not found on PATH; install RenderDoc or pass --renderdoccmd <path>"
        )
    return found


def build_capture_cmd(
    rdcmd: str,
    exe: str,
    out_dir: str | None = None,
    exe_args: list[str] | None = None,
) -> list[str]:
    cmd = [rdcmd, "capture"]
    if out_dir:
        cmd.extend(["--capture-file", str(Path(out_dir) / "viberden")])
    cmd.append(exe)
    if exe_args:
        cmd.extend(exe_args)
    return cmd


def build_inspect_cmd(
    rdcmd: str,
    mode: str,
    capture_path: str,
    eid: int | None = None,
    x: int | None = None,
    y: int | None = None,
    filter_text: str | None = None,
) -> list[str]:
    if mode not in ("actions", "draw", "history", "pixel"):
        raise ValueError(f"unsupported inspect mode {mode!r}")
    cmd = [rdcmd, "replay", "--mode", mode, capture_path]
    if eid is not None:
        cmd.extend(["--eid", str(eid)])
    if x is not None and y is not None:
        cmd.extend(["--pixel", f"{x},{y}"])
    if filter_text:
        cmd.extend(["--filter", filter_text])
    return cmd


ACTION_LINE_RE = re.compile(
    r"^\s*EID\s+(?P<eid>\d+)\s*:\s*(?P<name>[^(\r\n]+?)(?:\s*\((?P<detail>[^)]*)\))?\s*$"
)
PIXEL_HISTORY_RE = re.compile(
    r"^\s*EID\s+(?P<eid>\d+)\s+rgba=\((?P<r>-?\d+(?:\.\d+)?),(?P<g>-?\d+(?:\.\d+)?),(?P<b>-?\d+(?:\.\d+)?),(?P<a>-?\d+(?:\.\d+)?)\)(?:\s+passed=(?P<passed>true|false))?\s*$"
)


def parse_actions_output(text: str, filter_text: str | None = None) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    needle = filter_text.lower() if filter_text else None
    for line in text.splitlines():
        m = ACTION_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name").strip()
        if needle and needle not in name.lower():
            continue
        actions.append(
            {
                "eid": int(m.group("eid")),
                "name": name,
                "detail": (m.group("detail") or "").strip(),
            }
        )
    return actions


def parse_pixel_history_output(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = PIXEL_HISTORY_RE.match(line)
        if not m:
            continue
        events.append(
            {
                "eid": int(m.group("eid")),
                "rgba": [
                    float(m.group("r")),
                    float(m.group("g")),
                    float(m.group("b")),
                    float(m.group("a")),
                ],
                "passed": m.group("passed") != "false",
            }
        )
    return events


def find_first_divergence(
    reference_events: list[dict[str, Any]],
    candidate_events: list[dict[str, Any]],
    tolerance: float = 1e-4,
) -> dict[str, Any] | None:
    """Return the first EID where pixel history diverges between reference and candidate."""
    limit = min(len(reference_events), len(candidate_events))
    for idx in range(limit):
        ref = reference_events[idx]
        cand = candidate_events[idx]
        if ref["eid"] != cand["eid"] or ref["passed"] != cand["passed"]:
            return {"index": idx, "reference": ref, "candidate": cand}
        if any(abs(a - b) > tolerance for a, b in zip(ref["rgba"], cand["rgba"])):
            return {"index": idx, "reference": ref, "candidate": cand}
    if len(reference_events) != len(candidate_events):
        return {
            "index": limit,
            "reference": reference_events[limit] if limit < len(reference_events) else None,
            "candidate": candidate_events[limit] if limit < len(candidate_events) else None,
        }
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rdc.py",
        description="VibeRden RenderDoc CLI helper for first visual divergence triage",
    )
    parser.add_argument(
        "--renderdoccmd",
        help="Explicit path to renderdoccmd binary (defaults to PATH lookup)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in self-test verifying command builders and parsers",
    )

    sub = parser.add_subparsers(dest="cmd")

    p_cap = sub.add_parser("capture", help="Launch target under renderdoccmd capture")
    p_cap.add_argument("--exe", required=True, help="Target executable to capture")
    p_cap.add_argument("--out", help="Output directory for .rdc capture")
    p_cap.add_argument("exe_args", nargs="*", help="Arguments passed to target executable")

    p_act = sub.add_parser("actions", help="List draw/dispatch actions in a capture")
    p_act.add_argument("capture", help="Path to .rdc file")
    p_act.add_argument("--filter", dest="filter_text", help="Substring filter on action name")

    p_draw = sub.add_parser("draw", help="Inspect a specific draw event ID")
    p_draw.add_argument("capture", help="Path to .rdc file")
    p_draw.add_argument("--eid", type=int, required=True, help="Event ID")

    p_hist = sub.add_parser("history", help="Inspect pixel history at (x, y)")
    p_hist.add_argument("capture", help="Path to .rdc file")
    p_hist.add_argument("--x", type=int, required=True)
    p_hist.add_argument("--y", type=int, required=True)
    p_hist.add_argument("--eid", type=int)

    p_pix = sub.add_parser("pixel", help="Read final pixel RGBA value at (x, y)")
    p_pix.add_argument("capture", help="Path to .rdc file")
    p_pix.add_argument("--x", type=int, required=True)
    p_pix.add_argument("--y", type=int, required=True)
    p_pix.add_argument("--eid", type=int)

    return parser


def run_cli(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.cmd:
        parser.print_help()
        return 2
    try:
        rdcmd = resolve_renderdoccmd(args.renderdoccmd)
        if args.cmd == "capture":
            cmd = build_capture_cmd(rdcmd, args.exe, args.out, args.exe_args)
        elif args.cmd == "actions":
            cmd = build_inspect_cmd(
                rdcmd, "actions", args.capture, filter_text=args.filter_text
            )
        elif args.cmd == "draw":
            cmd = build_inspect_cmd(rdcmd, "draw", args.capture, eid=args.eid)
        elif args.cmd == "history":
            cmd = build_inspect_cmd(
                rdcmd, "history", args.capture, eid=args.eid, x=args.x, y=args.y
            )
        elif args.cmd == "pixel":
            cmd = build_inspect_cmd(
                rdcmd, "pixel", args.capture, eid=args.eid, x=args.x, y=args.y
            )
        else:
            return 2

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "cmd": cmd,
                        "returncode": proc.returncode,
                        "stderr": proc.stderr.strip(),
                    },
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            return proc.returncode
        if args.cmd == "actions":
            print(json.dumps(parse_actions_output(proc.stdout, args.filter_text), sort_keys=True))
        elif args.cmd in ("history", "pixel"):
            print(json.dumps(parse_pixel_history_output(proc.stdout), sort_keys=True))
        else:
            print(proc.stdout, end="")
        return 0
    except RenderDocUnavailableError as exc:
        print(
            json.dumps({"ok": False, "error": "renderdoc_unavailable", "message": str(exc)}),
            file=sys.stderr,
        )
        return 1


def run_self_test() -> int:
    # 1. Verify command builders.
    cap_cmd = build_capture_cmd("renderdoccmd", "viberden-cli.exe", "out_rdc", ["replay"])
    assert cap_cmd[:2] == ["renderdoccmd", "capture"]
    assert cap_cmd[-2:] == ["viberden-cli.exe", "replay"]

    act_cmd = build_inspect_cmd("renderdoccmd", "actions", "frame.rdc", filter_text="Draw")
    assert act_cmd == [
        "renderdoccmd",
        "replay",
        "--mode",
        "actions",
        "frame.rdc",
        "--filter",
        "Draw",
    ]
    draw_cmd = build_inspect_cmd("renderdoccmd", "draw", "frame.rdc", eid=42)
    assert "--eid" in draw_cmd and "42" in draw_cmd
    hist_cmd = build_inspect_cmd("renderdoccmd", "history", "frame.rdc", x=640, y=360)
    assert "--pixel" in hist_cmd and "640,360" in hist_cmd
    pix_cmd = build_inspect_cmd("renderdoccmd", "pixel", "frame.rdc", eid=42, x=10, y=20)
    assert "--mode" in pix_cmd and "pixel" in pix_cmd

    # 2. Verify action & pixel history parsers and first-divergence detection.
    sample_actions = (
        "EID 10: vkCmdBeginRenderPass (color=1)\n"
        "EID 12: vkCmdDrawIndexed (360 indices)\n"
        "EID 18: vkCmdDispatch (16x16x1)\n"
    )
    all_actions = parse_actions_output(sample_actions)
    assert len(all_actions) == 3
    assert all_actions[1] == {
        "eid": 12,
        "name": "vkCmdDrawIndexed",
        "detail": "360 indices",
    }
    filtered = parse_actions_output(sample_actions, filter_text="draw")
    assert len(filtered) == 1 and filtered[0]["eid"] == 12

    ref_hist = parse_pixel_history_output(
        "EID 10 rgba=(0.0,0.0,0.0,1.0) passed=true\n"
        "EID 12 rgba=(0.25,0.5,0.75,1.0) passed=true\n"
    )
    cand_hist = parse_pixel_history_output(
        "EID 10 rgba=(0.0,0.0,0.0,1.0) passed=true\n"
        "EID 12 rgba=(0.25,0.0,0.75,1.0) passed=true\n"
    )
    div = find_first_divergence(ref_hist, cand_hist)
    assert div is not None and div["index"] == 1 and div["candidate"]["eid"] == 12
    assert find_first_divergence(ref_hist, ref_hist) is None

    # 3. Verify clean error reporting when renderdoccmd is absent.
    rc = run_cli(["--renderdoccmd", "__nonexistent_renderdoccmd_bin__", "actions", "a.rdc"])
    assert rc == 1, f"expected rc=1 for missing renderdoccmd, got {rc}"

    print("rdc.py self-test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
