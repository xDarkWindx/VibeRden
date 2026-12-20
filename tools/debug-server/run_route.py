#!/usr/bin/env python3
"""VibeRden declarative JSON route runner (stdlib-only).

Executes ordered route steps (`wait_condition`, `input_sequence`, `screenshot`,
`expect`) over the local debug-server transport (`ctl.py`) and aborts
immediately (including BEFORE the first step / any input) if guest health
reports missing required fields, non-zero error counters, dirty/invalid
benchmark state (unless `allow_invalid: true`), or a fatal `last_error`.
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


REQUIRED_HEALTH_COUNTERS = (
    "svc_breaks",
    "unmapped_faults",
    "oom_alloc_failures",
    "gpu_device_errors",
    "verify_mismatches",
)


class RouteAbortError(RuntimeError):
    """Raised when a route fails a health guard, timeout, or expectation."""


def check_guest_health(
    status_result: dict[str, Any],
    *,
    allow_invalid: bool = False,
) -> None:
    """Validate required health fields and abort immediately on any fault or invalid state."""
    if not isinstance(status_result, dict):
        raise RouteAbortError("guest health abort: status result is not an object")

    for field in REQUIRED_HEALTH_COUNTERS:
        val = extract_health_field(status_result, field)
        if isinstance(val, bool) or not isinstance(val, int):
            raise RouteAbortError(
                f"guest health abort: missing required health field `{field}`"
            )
        if val > 0:
            raise RouteAbortError(f"guest health abort: {field}={val}")

    bench_valid = extract_health_field(status_result, "benchmark_valid")
    if not isinstance(bench_valid, bool):
        raise RouteAbortError(
            "guest health abort: missing required health field `benchmark_valid`"
        )
    if not bench_valid and not allow_invalid:
        raise RouteAbortError("guest health abort: benchmark_valid=false")

    dirty = extract_health_field(status_result, "dirty")
    git_dirty = extract_health_field(status_result, "git_dirty")
    bench_clean = extract_health_field(status_result, "benchmark_clean")
    if not allow_invalid:
        if dirty is True or git_dirty is True:
            raise RouteAbortError("guest health abort: dirty=true")
        if bench_clean is False:
            raise RouteAbortError("guest health abort: benchmark_clean=false")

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


def wait_for_server(client: ControlClient, timeout_s: float, poll_ms: int = 250) -> None:
    """Poll `status` until the local control endpoint accepts connections."""
    deadline = time.monotonic() + max(timeout_s, 0.0)
    while True:
        try:
            client.call("status")
            return
        except ControlTransportError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(max(poll_ms, 50) / 1000.0)


def run_route(
    client: ControlClient,
    route: dict[str, Any],
    out_dir: Path,
    poll_ms: int = 100,
) -> dict[str, Any]:
    steps = route.get("steps")
    if not isinstance(steps, list) or not steps:
        raise RouteAbortError("route requires non-empty `steps` list")
    allow_invalid = bool(route.get("allow_invalid", False))

    # Validate guest health BEFORE executing the very first step or sending any input.
    check_guest_health(client.call("status"), allow_invalid=allow_invalid)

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
                check_guest_health(st, allow_invalid=allow_invalid)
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
            check_guest_health(client.call("status"), allow_invalid=allow_invalid)
        elif kind == "screenshot":
            name = str(step.get("name", f"step_{idx}"))
            res = client.call("screenshot")
            if isinstance(res, dict) and "png_base64" in res:
                target = out_dir / f"{name}.png"
                target.write_bytes(base64.b64decode(res["png_base64"]))
                screenshots.append(str(target))
            check_guest_health(client.call("status"), allow_invalid=allow_invalid)
        elif kind == "expect":
            st = client.call("status")
            check_guest_health(st, allow_invalid=allow_invalid)
            if not evaluate_condition(st, step):
                raise RouteAbortError(
                    f"step {idx} expectation failed for field {step.get('field')!r}"
                )
        elif kind == "sleep_s":
            seconds = float(step.get("seconds", 0.0))
            if seconds < 0.0 or seconds > 600.0:
                raise RouteAbortError(f"step {idx} sleep_s `seconds` must be in [0, 600]")
            time.sleep(seconds)
            check_guest_health(client.call("status"), allow_invalid=allow_invalid)
        elif kind == "quit":
            client.call("quit")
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
        "--wait-server",
        type=float,
        default=0.0,
        help="Seconds to wait for the local control pipe/socket before starting (default: 0)",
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
        if args.wait_server > 0.0:
            wait_for_server(client, args.wait_server, poll_ms=args.poll_ms)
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
    state: dict[str, Any] = {
        "draws": 0,
        "svc_breaks": 0,
        "unmapped_faults": 0,
        "oom_alloc_failures": 0,
        "gpu_device_errors": 0,
        "verify_mismatches": 0,
        "benchmark_valid": True,
        "dirty": False,
        "omit_field": None,
        "inputs": 0,
    }

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method")
        if method == "status":
            state["draws"] += 1
            health: dict[str, Any] = {
                "svc_breaks": state["svc_breaks"],
                "unmapped_faults": state["unmapped_faults"],
                "oom_alloc_failures": state["oom_alloc_failures"],
                "gpu_device_errors": state["gpu_device_errors"],
                "verify_mismatches": state["verify_mismatches"],
                "benchmark_valid": state["benchmark_valid"],
                "dirty": state["dirty"],
            }
            if state["omit_field"] is not None:
                health.pop(state["omit_field"], None)
            return {
                "id": req_id,
                "ok": True,
                "result": {
                    "state": "Running",
                    "draws_last_frame": state["draws"],
                    "health": health,
                    "last_error": None,
                },
            }
        if method == "input_sequence":
            state["inputs"] += len((req.get("params") or {}).get("steps", []))
            return {"id": req_id, "ok": True, "result": {"queued": state["inputs"]}}
        if method == "screenshot":
            return {"id": req_id, "ok": True, "result": {"png_base64": fake_b64}}
        if method == "quit":
            state["quit"] = True
            return {"id": req_id, "ok": True, "result": {"quitting": True}}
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
            {"type": "sleep_s", "seconds": 0.01},
            {"type": "screenshot", "name": "title"},
            {"type": "expect", "field": "state", "equals": "Running"},
            {"type": "quit"},
        ],
    }
    route_input_first = {
        "name": "selftest-input-first",
        "steps": [
            {"type": "input_sequence", "steps": [{"buttons": ["A"], "frames": 2}]},
        ],
    }

    with MockControlServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
        client = ControlClient(srv.endpoint)
        wait_for_server(client, 1.0, poll_ms=10)
        summary = run_route(client, route_ok, Path(tmp), poll_ms=5)
        assert summary["ok"] is True
        assert summary["steps_executed"] == 6
        assert state.get("quit") is True
        assert (Path(tmp) / "title.png").read_bytes() == fake_png

        # (a) Missing required health field aborts BEFORE any input is sent.
        for missing in (*REQUIRED_HEALTH_COUNTERS, "benchmark_valid"):
            state["inputs"] = 0
            state["omit_field"] = missing
            try:
                run_route(client, route_input_first, Path(tmp), poll_ms=5)
                raise AssertionError(f"expected RouteAbortError for missing {missing}")
            except RouteAbortError as exc:
                assert missing in str(exc)
                assert state["inputs"] == 0, f"input sent despite missing {missing}"
        state["omit_field"] = None

        # (b) dirty=true and benchmark_valid=false abort BEFORE any input is sent.
        state["inputs"] = 0
        state["dirty"] = True
        try:
            run_route(client, route_input_first, Path(tmp), poll_ms=5)
            raise AssertionError("expected RouteAbortError on dirty=true")
        except RouteAbortError as exc:
            assert "dirty=true" in str(exc)
            assert state["inputs"] == 0
        state["dirty"] = False

        state["inputs"] = 0
        state["benchmark_valid"] = False
        try:
            run_route(client, route_input_first, Path(tmp), poll_ms=5)
            raise AssertionError("expected RouteAbortError on benchmark_valid=false")
        except RouteAbortError as exc:
            assert "benchmark_valid=false" in str(exc)
            assert state["inputs"] == 0

        # Explicit allow_invalid=true permits benchmark_valid=false.
        route_allow = dict(route_input_first, allow_invalid=True)
        res_allow = run_route(client, route_allow, Path(tmp), poll_ms=5)
        assert res_allow["ok"] is True and state["inputs"] == 1
        state["benchmark_valid"] = True

        # (c) Immediate abort on svc_breaks > 0 before any input is sent.
        state["inputs"] = 0
        state["svc_breaks"] = 1
        try:
            run_route(client, route_input_first, Path(tmp), poll_ms=5)
            raise AssertionError("expected RouteAbortError on svc_breaks > 0")
        except RouteAbortError as exc:
            assert "svc_breaks=1" in str(exc)
            assert state["inputs"] == 0
        state["svc_breaks"] = 0

        # Immediate abort on unmapped_faults > 0
        state["inputs"] = 0
        state["unmapped_faults"] = 2
        try:
            run_route(client, route_input_first, Path(tmp), poll_ms=5)
            raise AssertionError("expected RouteAbortError on unmapped_faults > 0")
        except RouteAbortError as exc:
            assert "unmapped_faults=2" in str(exc)
            assert state["inputs"] == 0

    print("run_route.py self-test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
