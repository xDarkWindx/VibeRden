#!/usr/bin/env python3
"""VibeRden local debug-server CLI client and transport (stdlib-only).

Supports Windows local Named Pipes (`\\\\.\\pipe\\...`) and POSIX Unix domain
sockets (`AF_UNIX`). Never opens TCP sockets or remote UNC pipes.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

MAX_LINE_BYTES = 65_536
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_SCREENSHOT_RESPONSE_BYTES = 48 * 1024 * 1024  # Base64-wrapped RGBA 4K PNG with stored blocks.
DEFAULT_PIPE_ENV = "VIBERDEN_CONTROL_PIPE"


class ControlTransportError(RuntimeError):
    """Raised when the local control transport fails or rejects an endpoint."""


class ControlRpcError(RuntimeError):
    """Raised when the control server returns ok=false."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def validate_endpoint(endpoint: str) -> str:
    """Validate that endpoint is strictly local (named pipe on Windows, AF_UNIX on POSIX)."""
    if not endpoint or not endpoint.strip():
        raise ControlTransportError("control endpoint must not be empty")
    ep = endpoint.strip()
    lowered = ep.lower()
    for forbidden in ("tcp://", "http://", "https://", "ws://", "wss://"):
        if lowered.startswith(forbidden):
            raise ControlTransportError(
                f"TCP/network endpoints are forbidden by contract: {ep!r}"
            )
    if os.name == "nt":
        if not ep.startswith("\\\\.\\pipe\\") or len(ep) <= len("\\\\.\\pipe\\"):
            raise ControlTransportError(
                f"Windows endpoint must be a local named pipe (`\\\\.\\pipe\\...`): {ep!r}"
            )
    else:
        if ep.startswith("\\\\"):
            raise ControlTransportError(
                f"UNC pipe path is not valid on POSIX: {ep!r}"
            )
        if ":" in ep and not ep.startswith("/") and not ep.startswith("."):
            raise ControlTransportError(
                f"host:port TCP endpoints are forbidden; use an AF_UNIX socket path: {ep!r}"
            )
    return ep


def _send_recv_windows_pipe(pipe_path: str, payload: bytes, timeout: float, response_limit: int) -> bytes:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32
    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    OPEN_EXISTING = 3
    INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
    ERROR_PIPE_BUSY = 231
    ERROR_BROKEN_PIPE = 109

    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.WaitNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    kernel32.WaitNamedPipeW.restype = wintypes.BOOL
    kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    kernel32.ReadFile.restype = wintypes.BOOL
    kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    kernel32.WriteFile.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    deadline = time.monotonic() + max(timeout, 0.1)
    handle = INVALID_HANDLE_VALUE
    while True:
        handle = kernel32.CreateFileW(
            pipe_path,
            GENERIC_READ | GENERIC_WRITE,
            0,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
        if handle != INVALID_HANDLE_VALUE:
            break
        err = kernel32.GetLastError()
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if err == ERROR_PIPE_BUSY and remaining_ms > 0:
            kernel32.WaitNamedPipeW(pipe_path, min(remaining_ms, 500))
            continue
        raise ControlTransportError(
            f"failed to open Windows named pipe {pipe_path!r} (winerr={err})"
        )

    try:
        written = wintypes.DWORD(0)
        ok = kernel32.WriteFile(
            handle, payload, len(payload), ctypes.byref(written), None
        )
        if not ok or written.value != len(payload):
            raise ControlTransportError(
                f"failed to write to Windows named pipe {pipe_path!r} (winerr={kernel32.GetLastError()})"
            )
        chunks = bytearray()
        buf = ctypes.create_string_buffer(4096)
        read_count = wintypes.DWORD(0)
        while True:
            ok = kernel32.ReadFile(
                handle, buf, len(buf), ctypes.byref(read_count), None
            )
            if not ok:
                err = kernel32.GetLastError()
                if err == ERROR_BROKEN_PIPE:
                    break
                raise ControlTransportError(
                    f"failed to read from Windows named pipe {pipe_path!r} (winerr={err})"
                )
            if read_count.value == 0:
                break
            chunk = buf.raw[: read_count.value]
            chunks.extend(chunk)
            if len(chunks) > response_limit:
                raise ControlTransportError("control response exceeded maximum size")
            if b"\n" in chunk:
                break
        return bytes(chunks)
    finally:
        kernel32.CloseHandle(handle)


def _send_recv_unix_socket(sock_path: str, payload: bytes, timeout: float, response_limit: int) -> bytes:
    if not hasattr(socket, "AF_UNIX"):
        raise ControlTransportError("AF_UNIX sockets are not supported on this platform")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(sock_path)
            sock.sendall(payload)
            chunks = bytearray()
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks.extend(chunk)
                if len(chunks) > response_limit:
                    raise ControlTransportError("control response exceeded maximum size")
                if b"\n" in chunk:
                    break
            return bytes(chunks)
    except OSError as exc:
        raise ControlTransportError(
            f"failed to communicate with Unix socket {sock_path!r}: {exc}"
        ) from exc


class ControlClient:
    """Bounded single-line JSON-RPC client over local named pipe or AF_UNIX socket."""

    def __init__(self, endpoint: str, timeout: float = 5.0) -> None:
        self.endpoint = validate_endpoint(endpoint)
        self.timeout = timeout
        self._next_id = 1

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        req_id: int | None = None,
    ) -> dict[str, Any]:
        if req_id is None:
            req_id = self._next_id
            self._next_id += 1
        envelope: dict[str, Any] = {"id": req_id, "method": method}
        if params is not None:
            envelope["params"] = params
        encoded = (json.dumps(envelope, separators=(",", ":")) + "\n").encode("utf-8")
        if len(encoded) - 1 > MAX_LINE_BYTES:
            raise ControlTransportError(
                f"encoded request length {len(encoded) - 1} exceeds {MAX_LINE_BYTES} bytes"
            )
        response_limit = MAX_SCREENSHOT_RESPONSE_BYTES if method == "screenshot" else MAX_RESPONSE_BYTES
        if os.name == "nt":
            raw = _send_recv_windows_pipe(self.endpoint, encoded, self.timeout, response_limit)
        else:
            raw = _send_recv_unix_socket(self.endpoint, encoded, self.timeout, response_limit)
        line = raw.split(b"\n", 1)[0].decode("utf-8", errors="strict").strip()
        if not line:
            raise ControlTransportError("empty response from control server")
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ControlTransportError(f"invalid JSON response from server: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ControlTransportError("control server response must be a JSON object")
        return parsed

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        resp = self.request(method, params=params)
        if not resp.get("ok", False):
            err = resp.get("error") or {}
            raise ControlRpcError(
                str(err.get("code", "unknown_error")),
                str(err.get("message", "control request failed")),
            )
        return resp.get("result")


def extract_health_field(status_result: dict[str, Any], field: str) -> Any:
    """Read a guest health counter from either top-level or nested `health` dict."""
    if field in status_result:
        return status_result[field]
    health = status_result.get("health")
    if isinstance(health, dict) and field in health:
        return health[field]
    return None


def parse_stick(spec: str) -> dict[str, int]:
    parts = spec.split(",")
    if len(parts) != 2:
        raise ValueError(f"stick spec must be `x,y`, got {spec!r}")
    x, y = int(parts[0]), int(parts[1])
    if not (-1000 <= x <= 1000 and -1000 <= y <= 1000):
        raise ValueError("stick axes must be in -1000..=1000")
    return {"x": x, "y": y}


def parse_int_or_hex(token: str) -> int:
    return int(token, 16) if token.lower().startswith("0x") else int(token, 10)


class MockControlServer:
    """Local IPC mock server for `--self-test` (Windows Named Pipe or POSIX AF_UNIX)."""

    def __init__(self, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self._handler = handler
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.endpoint = ""

    def __enter__(self) -> "MockControlServer":
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    def start(self) -> None:
        if os.name == "nt":
            nonce = f"{os.getpid()}-{int(time.time() * 1_000_000) & 0xFFFFFFFF:08x}"
            self.endpoint = f"\\\\.\\pipe\\viberden-debug-selftest-{nonce}"
            self._thread = threading.Thread(
                target=self._serve_windows, daemon=True
            )
        else:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="viberden-ctl-")
            self.endpoint = os.path.join(self._tmp_dir.name, "control.sock")
            self._thread = threading.Thread(
                target=self._serve_unix, daemon=True
            )
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            raise RuntimeError("mock control server failed to start")

    def stop(self) -> None:
        self._stop.set()
        if os.name == "nt" and self.endpoint:
            try:
                with open(self.endpoint, "r+b", buffering=0):
                    pass
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()

    def _dispatch_line(self, raw_line: bytes) -> bytes:
        try:
            req = json.loads(raw_line.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            resp = {
                "id": None,
                "ok": False,
                "error": {"code": "invalid_request", "message": str(exc)},
            }
        else:
            resp = self._handler(req)
        return (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")

    def _serve_windows(self) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        PIPE_ACCESS_DUPLEX = 0x00000003
        PIPE_TYPE_BYTE = 0x00000000
        PIPE_READMODE_BYTE = 0x00000000
        PIPE_WAIT = 0x00000000
        PIPE_REJECT_REMOTE_CLIENTS = 0x00000008
        INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
        ERROR_PIPE_CONNECTED = 535

        kernel32.CreateNamedPipeW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
        ]
        kernel32.CreateNamedPipeW.restype = wintypes.HANDLE
        kernel32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
        kernel32.ConnectNamedPipe.restype = wintypes.BOOL
        kernel32.ReadFile.argtypes = [
            wintypes.HANDLE,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.LPVOID,
        ]
        kernel32.ReadFile.restype = wintypes.BOOL
        kernel32.WriteFile.argtypes = [
            wintypes.HANDLE,
            wintypes.LPCVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.LPVOID,
        ]
        kernel32.WriteFile.restype = wintypes.BOOL
        kernel32.FlushFileBuffers.argtypes = [wintypes.HANDLE]
        kernel32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        handle = kernel32.CreateNamedPipeW(
            self.endpoint,
            PIPE_ACCESS_DUPLEX,
            PIPE_TYPE_BYTE
            | PIPE_READMODE_BYTE
            | PIPE_WAIT
            | PIPE_REJECT_REMOTE_CLIENTS,
            4,
            65536,
            65536,
            0,
            None,
        )
        self._ready.set()
        if handle == INVALID_HANDLE_VALUE:
            return
        try:
            while not self._stop.is_set():
                connected = kernel32.ConnectNamedPipe(handle, None)
                if not connected and kernel32.GetLastError() != ERROR_PIPE_CONNECTED:
                    continue
                if self._stop.is_set():
                    kernel32.DisconnectNamedPipe(handle)
                    break
                buf = ctypes.create_string_buffer(65536)
                read_count = wintypes.DWORD(0)
                ok = kernel32.ReadFile(
                    handle, buf, len(buf), ctypes.byref(read_count), None
                )
                if ok and read_count.value > 0:
                    reply = self._dispatch_line(buf.raw[: read_count.value])
                    written = wintypes.DWORD(0)
                    kernel32.WriteFile(
                        handle, reply, len(reply), ctypes.byref(written), None
                    )
                    kernel32.FlushFileBuffers(handle)
                kernel32.DisconnectNamedPipe(handle)
        finally:
            kernel32.CloseHandle(handle)

    def _serve_unix(self) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(self.endpoint)
            os.chmod(self.endpoint, 0o600)
            srv.listen(4)
            srv.settimeout(0.2)
            self._ready.set()
            while not self._stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                with conn:
                    data = bytearray()
                    while b"\n" not in data:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        data.extend(chunk)
                    if data:
                        conn.sendall(self._dispatch_line(bytes(data)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctl.py",
        description="VibeRden local debug-server CLI client",
    )
    parser.add_argument(
        "--pipe",
        default=os.environ.get(DEFAULT_PIPE_ENV, ""),
        help=f"Local control pipe/socket path (or ${DEFAULT_PIPE_ENV})",
    )
    parser.add_argument(
        "--allow-breaks",
        action="store_true",
        help="Do not exit non-zero when `status` reports svc_breaks > 0",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in end-to-end self-test and exit",
    )

    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("status", help="Query session status and guest health")

    p_shot = sub.add_parser("shot", help="Capture screenshot")
    p_shot.add_argument("--out", help="Optional output PNG file path")

    p_press = sub.add_parser("press", help="Send a single bounded input hold")
    p_press.add_argument("buttons", help="Comma-separated button names (e.g. A,Plus)")
    dur = p_press.add_mutually_exclusive_group(required=True)
    dur.add_argument("--frames", type=int, help="Hold duration in guest frames")
    dur.add_argument("--ms", type=int, help="Hold duration in milliseconds")
    p_press.add_argument("--player", type=int, default=0, help="Player slot 0..7")
    p_press.add_argument("--left-stick", help="Left stick x,y in -1000..=1000")
    p_press.add_argument("--right-stick", help="Right stick x,y in -1000..=1000")

    p_seq = sub.add_parser("seq", help="Send JSON array of input steps")
    p_seq.add_argument("steps_json", help="JSON array of input step objects")

    p_rm = sub.add_parser("readmem", help="Read guest CPU or GPU virtual memory")
    p_rm.add_argument("space", choices=("cpu", "gpu"))
    p_rm.add_argument("addr", help="Start address (decimal or 0x hex)")
    p_rm.add_argument("length", type=int, help="Byte length")

    p_log = sub.add_parser("log", help="Fetch recent session log lines")
    p_log.add_argument("--lines", type=int, default=100)

    sub.add_parser("gaps", help="Fetch deduplicated gap report")

    p_ds = sub.add_parser("dump-shader", help="Dump shader by hash or GPU VA")
    ds_grp = p_ds.add_mutually_exclusive_group(required=True)
    ds_grp.add_argument("--hash", dest="shader_hash", help="64-bit shader hash")
    ds_grp.add_argument("--gpu-va", dest="gpu_va", help="64-bit GPU VA")

    p_rs = sub.add_parser("reject-shaders", help="Reject or restore shader hashes")
    p_rs.add_argument("hashes", nargs="+", help="64-bit shader hashes (decimal or 0x hex)")
    p_rs.add_argument("--restore", action="store_true", help="Restore instead of reject")

    sub.add_parser("schema", help="Fetch generated wire schema")
    sub.add_parser("quit", help="Request orderly session quit")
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
        client = ControlClient(args.pipe)
        if args.cmd == "status":
            result = client.call("status")
            print(json.dumps(result, sort_keys=True))
            svc_breaks = extract_health_field(result, "svc_breaks")
            if not args.allow_breaks and isinstance(svc_breaks, int) and svc_breaks > 0:
                print(
                    f"ABORT: guest reported svc_breaks={svc_breaks}",
                    file=sys.stderr,
                )
                return 2
            return 0
        if args.cmd == "shot":
            result = client.call("screenshot")
            if args.out and isinstance(result, dict) and "png_base64" in result:
                Path(args.out).write_bytes(base64.b64decode(result["png_base64"]))
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "press":
            buttons = [b.strip() for b in args.buttons.split(",") if b.strip()]
            params: dict[str, Any] = {"player": args.player, "buttons": buttons}
            if args.frames is not None:
                params["frames"] = args.frames
            else:
                params["ms"] = args.ms
            if args.left_stick:
                params["left_stick"] = parse_stick(args.left_stick)
            if args.right_stick:
                params["right_stick"] = parse_stick(args.right_stick)
            result = client.call("input", params)
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "seq":
            steps = json.loads(args.steps_json)
            result = client.call("input_sequence", {"steps": steps})
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "readmem":
            result = client.call(
                "read_mem",
                {
                    "space": args.space,
                    "addr": parse_int_or_hex(args.addr),
                    "len": args.length,
                },
            )
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "log":
            result = client.call("log_tail", {"lines": args.lines})
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "gaps":
            result = client.call("gaps")
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "dump-shader":
            params = (
                {"hash": parse_int_or_hex(args.shader_hash)}
                if args.shader_hash
                else {"gpu_va": parse_int_or_hex(args.gpu_va)}
            )
            result = client.call("dump_shader", params)
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "reject-shaders":
            hashes = [parse_int_or_hex(h) for h in args.hashes]
            result = client.call(
                "reject_shaders", {"hashes": hashes, "reject": not args.restore}
            )
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "schema":
            result = client.call("schema")
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.cmd == "quit":
            result = client.call("quit")
            print(json.dumps(result, sort_keys=True))
            return 0
        return 2
    except (ControlTransportError, ControlRpcError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def run_self_test() -> int:
    # 1. Verify TCP / remote endpoints are rejected.
    for bad in ("tcp://127.0.0.1:9999", "http://localhost:8080", "\\\\remote\\pipe\\x"):
        try:
            validate_endpoint(bad)
            raise AssertionError(f"expected endpoint rejection for {bad!r}")
        except ControlTransportError:
            pass

    state = {"svc_breaks": 0}

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        if method == "status":
            return {
                "id": req_id,
                "ok": True,
                "result": {
                    "state": "Running",
                    "svc_breaks": state["svc_breaks"],
                    "unmapped_faults": 0,
                    "benchmark_valid": state["svc_breaks"] == 0,
                },
            }
        if method == "input":
            return {"id": req_id, "ok": True, "result": {"accepted": params}}
        if method == "schema":
            return {"id": req_id, "ok": True, "result": {"methods": ["status", "quit"]}}
        if method == "quit":
            return {"id": req_id, "ok": True, "result": {"stopping": True}}
        return {
            "id": req_id,
            "ok": False,
            "error": {"code": "unknown_command", "message": f"unknown {method}"},
        }

    with MockControlServer(handler) as srv:
        rc = run_cli(["--pipe", srv.endpoint, "status"])
        assert rc == 0, f"expected status rc=0, got {rc}"

        rc = run_cli(["--pipe", srv.endpoint, "press", "A,Plus", "--frames", "5"])
        assert rc == 0, f"expected press rc=0, got {rc}"

        rc = run_cli(["--pipe", srv.endpoint, "schema"])
        assert rc == 0, f"expected schema rc=0, got {rc}"

        # svc_breaks > 0 MUST abort non-zero unless --allow-breaks is set.
        state["svc_breaks"] = 1
        rc = run_cli(["--pipe", srv.endpoint, "status"])
        assert rc == 2, f"expected svc_breaks abort rc=2, got {rc}"

        rc = run_cli(["--pipe", srv.endpoint, "--allow-breaks", "status"])
        assert rc == 0, f"expected --allow-breaks rc=0, got {rc}"

        rc = run_cli(["--pipe", srv.endpoint, "quit"])
        assert rc == 0, f"expected quit rc=0, got {rc}"

    print("ctl.py self-test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
