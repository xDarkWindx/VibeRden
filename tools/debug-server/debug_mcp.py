#!/usr/bin/env python3
"""VibeRden debug-server MCP stdio adapter and `--call` dispatcher (stdlib-only).

Delegates all local IPC transport to `ctl.py` (Windows Named Pipe or POSIX AF_UNIX).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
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
)

MCP_PROTOCOL_VERSION = "2024-11-05"
MCP_TOOLS = [
    {"name": "status", "description": "Query compact session status and guest health"},
    {"name": "screenshot", "description": "Capture current presented frame as PNG"},
    {"name": "input", "description": "Inject bounded input command with frames or ms unit"},
    {"name": "input_sequence", "description": "Inject ordered bounded input sequence"},
    {"name": "log_tail", "description": "Fetch recent bounded log lines"},
    {"name": "gaps", "description": "Fetch deduplicated missing service/shader gap report"},
    {"name": "read_mem", "description": "Read bounded guest CPU or GPU virtual memory"},
    {"name": "dump_shader", "description": "Dump shader package by hash or GPU VA"},
    {"name": "reject_shaders", "description": "Reject or restore listed 64-bit shader hashes"},
    {"name": "effective_policies", "description": "Query formatted effective policy block"},
    {"name": "pause", "description": "Pause guest execution"},
    {"name": "resume", "description": "Resume paused guest execution"},
    {"name": "reset", "description": "Reset current session cleanly"},
    {"name": "quit", "description": "Request orderly session quit"},
    {"name": "schema", "description": "Fetch generated wire schema"},
]


def parse_call_spec(raw_json: str) -> tuple[str, dict[str, Any] | None]:
    obj = json.loads(raw_json)
    if not isinstance(obj, dict):
        raise ValueError("--call payload must be a JSON object")
    method = obj.get("method") or obj.get("name")
    if not isinstance(method, str) or not method:
        raise ValueError("--call payload requires non-empty `method` or `name`")
    params = obj.get("params") if "params" in obj else obj.get("arguments")
    if params is not None and not isinstance(params, dict):
        raise ValueError("`params`/`arguments` must be a JSON object or null")
    return method, params


def execute_call(
    client: ControlClient,
    raw_json: str,
    out_path: str | None = None,
) -> dict[str, Any]:
    method, params = parse_call_spec(raw_json)
    result = client.call(method, params=params)
    if out_path and isinstance(result, dict) and "png_base64" in result:
        Path(out_path).write_bytes(base64.b64decode(result["png_base64"]))
    return {"ok": True, "method": method, "result": result}


def handle_mcp_message(
    client: ControlClient, message: dict[str, Any]
) -> dict[str, Any] | None:
    msg_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "viberden-debug-mcp", "version": "0.1.0"},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "tools": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "inputSchema": {"type": "object"},
                    }
                    for t in MCP_TOOLS
                ]
            },
        }
    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments")
        if not isinstance(tool_name, str) or not tool_name:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": "tools/call requires string `name`"},
            }
        if arguments is not None and not isinstance(arguments, dict):
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": "`arguments` must be an object"},
            }
        try:
            res = client.call(tool_name, params=arguments)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, sort_keys=True)}],
                    "isError": False,
                },
            }
        except (ControlRpcError, ControlTransportError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def serve_stdio(client: ControlClient) -> int:
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            msg = json.loads(stripped)
            if not isinstance(msg, dict):
                raise ValueError("JSON-RPC message must be an object")
            resp = handle_mcp_message(client, msg)
        except Exception as exc:  # noqa: BLE001
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": str(exc)},
            }
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="debug_mcp.py",
        description="VibeRden debug-server MCP stdio adapter and --call dispatcher",
    )
    parser.add_argument(
        "--pipe",
        default=os.environ.get(DEFAULT_PIPE_ENV, ""),
        help=f"Local control pipe/socket path (or ${DEFAULT_PIPE_ENV})",
    )
    parser.add_argument(
        "--call",
        dest="call_json",
        help="Single JSON call payload, e.g. '{\"method\":\"status\"}'",
    )
    parser.add_argument(
        "--out",
        help="Optional output PNG path when calling screenshot",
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
    try:
        client = ControlClient(args.pipe)
        if args.call_json is not None:
            payload = execute_call(client, args.call_json, out_path=args.out)
            print(json.dumps(payload, sort_keys=True))
            return 0
        return serve_stdio(client)
    except (ControlTransportError, ControlRpcError, ValueError, json.JSONDecodeError) as exc:
        print(
            json.dumps({"ok": False, "error": str(exc)}, sort_keys=True),
            file=sys.stderr,
        )
        return 1


def run_self_test() -> int:
    fake_png = b"\x89PNG\r\n\x1a\nMOCKPNG"
    fake_b64 = base64.b64encode(fake_png).decode("ascii")

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method")
        if method == "status":
            return {"id": req_id, "ok": True, "result": {"state": "Running", "svc_breaks": 0}}
        if method == "screenshot":
            return {
                "id": req_id,
                "ok": True,
                "result": {"width": 1280, "height": 720, "png_base64": fake_b64},
            }
        return {
            "id": req_id,
            "ok": False,
            "error": {"code": "unknown_command", "message": f"unknown {method}"},
        }

    with MockControlServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "shot.png"
        rc = run_cli(
            [
                "--pipe",
                srv.endpoint,
                "--call",
                '{"method":"screenshot"}',
                "--out",
                str(out_png),
            ]
        )
        assert rc == 0, f"expected screenshot --call rc=0, got {rc}"
        assert out_png.read_bytes() == fake_png, "PNG bytes mismatch"

        # Error propagation via --call
        rc_err = run_cli(["--pipe", srv.endpoint, "--call", '{"method":"bogus"}'])
        assert rc_err == 1, f"expected error rc=1, got {rc_err}"

        # MCP JSON-RPC message dispatch
        client = ControlClient(srv.endpoint)
        init_resp = handle_mcp_message(client, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_resp is not None and init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

        list_resp = handle_mcp_message(client, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None and len(list_resp["result"]["tools"]) == len(MCP_TOOLS)

        call_ok = handle_mcp_message(
            client,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "status", "arguments": {}},
            },
        )
        assert call_ok is not None and call_ok["result"]["isError"] is False

        call_err = handle_mcp_message(
            client,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "bogus", "arguments": {}},
            },
        )
        assert call_err is not None and call_err["result"]["isError"] is True

    print("debug_mcp.py self-test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
