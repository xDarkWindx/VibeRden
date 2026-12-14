#!/usr/bin/env python3
"""VibeRden declarative JSON route runner (stdlib-only).

Executes ordered route steps (`wait_condition`, `input_sequence`, `screenshot`,
`expect`) over the local debug-server transport (`ctl.py`) and aborts
immediately if guest health reports `svc_breaks > 0`, `unmapped_faults > 0`,
or a fatal `last_error`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ctl import (  # noqa: E402
    DEFAULT_PIPE_ENV,
    ControlClient,
    ControlRpcError,
    ControlTransportError,
    MockControlServer,
    extract_health_field,
)


class RouteAbortError(RuntimeError):
    """Raised when a route fails a health guard, timeout, or expectation."""


def check_guest_health(status_result: dict[str, Any]) -> None:
    """Abort immediately on svc_breaks > 0, unmapped_faults > 0, or fatal last_error."""
    svc_breaks = extract_health_field(status_result, "svc_breaks")
    if isinstance(svc_breaks, int) and svc_breaks > 0:
        raise RouteAbortError(f"guest health abort: svc_breaks={svc_breaks}")
    unmapped = extract_health_field(status_result, "unmapped_faults")
    if isinstance(unmapped, int) and unmapped > 0:
        raise RouteAbortError(f"guest health abort: unmapped_faults={unmapped}")
    last_error = status_result.get("last_error")
    if isinstance(last_error, str) and last_error.strip():
        raise RouteAbortError(f"guest fatal error: {last_error}")


def evaluate_condition(status_result: dict[str, Any], step: dict[str, Any]) -> bool:
    field = step.get("field")
    if not isinstance(field, str) or not field:
        raise RouteAbortError("condition step requires non-empty `field`")
    actual = extract_health_field(status_result, field)
    if "equals" in step:
        return actual == step["equals"]
    if "gte" in step:
        return isinstance(actual, (int, float)) and actual >= step["gte"]
    if "lte" in step:
        return isinstance(actual, (int, float)) and actual <= step["lte"]
    raise RouteAbortError("condition step requires one of `equals`, `gte`, or `lte`")


def run_route(
    client: ControlClient,
    route: dict[str, Any],
    out_dir: Path,
    poll_ms: int = 100,
) -> dict[str, Any]:
    steps = route.get("steps")
    if not isinstance(steps, list) or not steps:
        raise RouteAbortError("route requires non-empty `steps` list")
    out_dir.mkdir(parents=True, exist_ok=True)
    screenshots: list[str] = []

    for idx, step in enumerate(steps):
        if not isinstance(step, dict) or "type" not in step:
            raise RouteAbortError(f"step {idx} must be an object with `type`")
        kind = step["type"]
        if kind == "wait_condition":
            timeout_ms = int(step.get("timeout_ms", 5000))
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            while True:
                st = client.call("status")
                check_guest_health(st)
                if evaluate_condition(st, step):
                    break
                if time.monotonic() >= deadline:
                    raise RouteAbortError(
                        f"step {idx} wait_condition timed out after {timeout_ms} ms"
                    )
                time.sleep(max(poll_ms, 1) / 1000.0)
        elif kind == "input_sequence":
            seq_steps = step.get("steps")
            if not isinstance(seq_steps, list) or not seq_steps:
                raise RouteAbortError(f"step {idx} input_sequence requires non-empty `steps`")
            client.call("input_sequence", {"steps": seq_steps})
            check_guest_health(client.call("status"))
        elif kind == "screenshot":
            name = str(step.get("name", f"step_{idx}"))
            res = client.call("screenshot")
            if isinstance(res, dict) and "png_base64" in res:
                target = out_dir / f"{name}.png"
                target.write_bytes(base64.b64decode(res["png_base64"]))
                screenshots.append(str(target))
            check_guest_health(client.call("status"))
        elif kind == "expect":
            st = client.call("status")
            check_guest_health(st)
            if not evaluate_condition(st, step):
                raise RouteAbortError(
                    f"step {idx} expectation failed for field {step.get('field')!r}"
                )
        else:
            raise RouteAbortError(f"step {idx} has unknown type {kind!r}")

    return {
        "ok": True,
        "route": route.get("name", "unnamed"),
        "steps_executed": len(steps),
        "screenshots": screenshots,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_route.py",
        description="VibeRden declarative JSON route runner",
    )
    parser.add_argument(
        "--pipe",
        default=os.environ.get(DEFAULT_PIPE_ENV, ""),
        help=f"Local control pipe/socket path (or ${DEFAULT_PIPE_ENV})",
    )
    parser.add_argument("--route", help="Path to declarative JSON route file")
    parser.add_argument(
        "--out-dir",
        default=".",
        help="Output directory for captured route screenshots",
    )
    parser.add_argument(
        "--poll-ms",
        type=int,
        default=100,
        help="Status poll interval in milliseconds",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in end-to-end self-test and exit",
    )
    return parser


def run_cli(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.route:
        parser.print_help()
        return 2
    try:
        route = json.loads(Path(args.route).read_text(encoding="utf-8"))
        client = ControlClient(args.pipe)
        summary = run_route(client, route, Path(args.out_dir), poll_ms=args.poll_ms)
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (
        RouteAbortError,
        ControlTransportError,
        ControlRpcError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ROUTE ABORTED: {exc}", file=sys.stderr)
        return 1


def run_self_test() -> int:
    fake_png = b"\x89PNG\r\n\x1a\nROUTESELF"
    fake_b64 = base64.b64encode(fake_png).decode("ascii")
    state = {"draws": 0, "svc_breaks": 0, "unmapped_faults": 0, "inputs": 0}

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method")
        if method == "status":
            state["draws"] += 1
            return {
                "id": req_id,
                "ok": True,
                "result": {
                    "state": "Running",
                    "draws_last_frame": state["draws"],
                    "health": {
                        "svc_breaks": state["svc_breaks"],
                        "unmapped_faults": state["unmapped_faults"],
                    },
                    "last_error": None,
                },
            }
        if method == "input_sequence":
            state["inputs"] += len((req.get("params") or {}).get("steps", []))
            return {"id": req_id, "ok": True, "result": {"queued": state["inputs"]}}
        if method == "screenshot":
            return {"id": req_id, "ok": True, "result": {"png_base64": fake_b64}}
        return {
            "id": req_id,
            "ok": False,
            "error": {"code": "unknown_command", "message": f"unknown {method}"},
        }

    route_ok = {
        "name": "selftest-ok",
        "steps": [
            {"type": "wait_condition", "field": "draws_last_frame", "gte": 2, "timeout_ms": 2000},
            {"type": "input_sequence", "steps": [{"buttons": ["A"], "frames": 4}]},
            {"type": "screenshot", "name": "title"},
            {"type": "expect", "field": "state", "equals": "Running"},
        ],
    }

    with MockControlServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
        client = ControlClient(srv.endpoint)
        summary = run_route(client, route_ok, Path(tmp), poll_ms=5)
        assert summary["ok"] is True
        assert summary["steps_executed"] == 4
        assert (Path(tmp) / "title.png").read_bytes() == fake_png

        # Immediate abort on svc_breaks > 0
        state["svc_breaks"] = 1
        try:
            run_route(client, route_ok, Path(tmp), poll_ms=5)
            raise AssertionError("expected RouteAbortError on svc_breaks > 0")
        except RouteAbortError as exc:
            assert "svc_breaks=1" in str(exc)

        # Immediate abort on unmapped_faults > 0
        state["svc_breaks"] = 0
        state["unmapped_faults"] = 2
        try:
            run_route(client, route_ok, Path(tmp), poll_ms=5)
            raise AssertionError("expected RouteAbortError on unmapped_faults > 0")
        except RouteAbortError as exc:
            assert "unmapped_faults=2" in str(exc)

    print("run_route.py self-test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
