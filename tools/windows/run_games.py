#!/usr/bin/env python3
"""Runs titles headless with viberden-cli and shows what each one puts on screen.

    python tools/windows/run_games.py --cli <viberden-cli.exe> --keys <prod.keys> \
        --out <dir> --seconds 120 "broforce=<base.nsp>|<update.nsp>" "kirby=<base.nsp>"

Each title gets its own loopback port, SD and save directories, log, periodic PNG captures and one
contact sheet (`sheet.png`, one row per title). The emulator is always closed on the way out: first
through its control pipe, so the log keeps the final guest state, then by force. Uses only the
standard library. Captures stay outside the repository.
"""

import argparse
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib

SHEET_COLUMNS = 6
TILE_W, TILE_H = 320, 180


def write_png(path, width, height, rgb):
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    rows = b"".join(b"\0" + rgb[y * width * 3 : (y + 1) * width * 3] for y in range(height))
    with open(path, "wb") as out:
        out.write(b"\x89PNG\r\n\x1a\n")
        out.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        out.write(chunk(b"IDAT", zlib.compress(rows, 1)))
        out.write(chunk(b"IEND", b""))


def to_rgb(rgba):
    rgb = bytearray(len(rgba) // 4 * 3)
    for channel in range(3):
        rgb[channel::3] = rgba[channel::4]
    return bytes(rgb)


def shrink(width, height, rgb):
    out = bytearray()
    xs = [x * width // TILE_W * 3 for x in range(TILE_W)]
    for y in range(TILE_H):
        row = y * height // TILE_H * width * 3
        for x in xs:
            out += rgb[row + x : row + x + 3]
    return bytes(out)


class Title:
    def __init__(self, name, paths, args):
        self.name, self.paths, self.args = name, paths, args
        self.dir = os.path.join(args.out, name)
        self.frames = 0
        self.first_frame_s = None
        self.first_visible = None
        self.guest_frame = None
        self.blank = b""
        self.shots = []  # (colors, tile)
        self.error = None
        self.process = None
        self.lock = threading.Lock()
        self.receiver = None

    def path(self, leaf):
        return os.path.join(self.dir, leaf)

    def start(self):
        for leaf in ("sd", "save"):
            os.makedirs(self.path(leaf), exist_ok=True)
        for leaf in os.listdir(self.dir):
            if leaf.endswith(".png") or leaf in ("run.log", "run.out", "run.err"):
                os.remove(self.path(leaf))
        # Port 0: the system hands out a free one, so parallel or leftover runs never collide.
        server = socket.create_server(("127.0.0.1", 0))
        # Room for a whole frame, so a capture in progress does not hold the emulator back.
        server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 << 20)
        server.settimeout(1)
        self.pipe = rf"\\.\pipe\viberden-run-{os.getpid()}-{self.name}"
        command = [self.args.cli, "run", self.paths[0]]
        for update in self.paths[1:]:
            command += ["--update", update]
        if self.args.keys:  # `.nup` trees are plaintext and refuse `--keys`
            command += ["--keys", self.args.keys]
        command += ["--cpu", "dynarmic"]
        command += ["--sd-dir", self.path("sd"), "--save-dir", self.path("save")]
        command += ["--log-file", self.path("run.log"), "--control-pipe", self.pipe]
        command += ["--frame-tcp", f"127.0.0.1:{server.getsockname()[1]}"]
        command += ["--max-steps", str(self.args.steps)]
        env = dict(os.environ)
        if self.args.policy:
            env["VIBERDEN_POLICY"] = self.args.policy
        self.started = time.monotonic()
        with open(self.path("run.out"), "wb") as out, open(self.path("run.err"), "wb") as err:
            self.process = subprocess.Popen(command, stdout=out, stderr=err, env=env)
        self.receiver = threading.Thread(target=self.receive, args=(server,), daemon=True)
        self.receiver.start()

    def receive(self, server):
        try:
            connection = None
            while connection is None:
                try:
                    connection, _ = server.accept()
                except TimeoutError:
                    if self.process.poll() is not None:
                        return
            server.close()
            connection.settimeout(None)
            if self.args.tap:
                threading.Thread(target=self.tap, args=(connection,), daemon=True).start()
            next_shot = 0.0
            while True:
                header = self.read(connection, 36)
                if header[:4] != b"VRFR":
                    raise ValueError("unexpected frame header")
                width, height = struct.unpack("<II", header[4:12])
                if not width or not height or width * height > 8192 * 8192:
                    raise ValueError(f"invalid frame size {width}x{height}")
                rgba = self.read(connection, width * height * 4)
                self.frames += 1
                now = time.monotonic() - self.started
                if self.first_frame_s is None:
                    self.first_frame_s = now
                # The stream can skip frames. Preserve guest indices and ignore alpha.
                self.guest_frame, steps = struct.unpack_from("<QQ", header, 12)
                if self.args.first_visible and self.first_visible is None and rgba:
                    pixel = bytes((0, 0, 0, rgba[3]))
                    if len(self.blank) != len(rgba) or self.blank[:4] != pixel:
                        self.blank = pixel * (width * height)
                    if rgba != self.blank and any(rgba[i::4].strip(b"\0") for i in range(3)):
                        self.first_visible = (self.guest_frame, steps, now)
                        self.blank = b""
                        write_png(self.path("first-visible.png"), width, height, to_rgb(rgba))
                        print(f"{self.name}: first visible received frame={self.guest_frame} "
                              f"steps={steps} elapsed={now:.2f}s", flush=True)
                if now >= next_shot:
                    next_shot = now + self.args.interval
                    self.capture(width, height, rgba, now)
        except (EOFError, ConnectionError):
            pass
        except Exception as err:
            self.error = f"{type(err).__name__}: {err}"
        finally:
            server.close()
            if connection is not None:
                connection.close()


    @staticmethod
    def read(connection, count):
        data = bytearray()
        while len(data) < count:
            part = connection.recv(min(1 << 20, count - len(data)))
            if not part:
                raise EOFError
            data += part
        return bytes(data)

    def capture(self, width, height, rgba, now):
        rgb = to_rgb(rgba)
        tile = shrink(width, height, rgb)
        colors = len({tile[i : i + 3] for i in range(0, len(tile), 3)})
        with self.lock:
            best = max((c for c, _ in self.shots), default=0)
            self.shots.append((colors, tile))
        write_png(self.path(f"t{int(now):04d}.png"), width, height, rgb)
        if colors > best:
            write_png(self.path("best.png"), width, height, rgb)

    def tap(self, connection):
        pressed = False
        while True:
            time.sleep(0.75)
            pressed = not pressed
            try:
                connection.sendall(b"VRIN" + struct.pack("<Qiiii", int(pressed), 0, 0, 0, 0))
            except OSError:
                return

    def stop(self):
        """Asks for a clean exit so the final guest state reaches the log, then insists."""
        if self.process is None or self.process.poll() is not None:
            return
        try:
            with open(self.pipe, "r+b", buffering=0) as pipe:
                pipe.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "quit"}).encode() + b"\n")
                pipe.read(1)
        except OSError:
            pass
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            self.error = self.error or "killed: did not answer the quit request"

    def summary(self):
        try:
            with open(self.path("run.log"), encoding="utf-8", errors="replace") as log:
                text = log.read()
        except OSError:
            text = ""
        health = re.search(r"^\[Health\].*", text, re.M)
        if health and re.search(r"\b(?:svc_breaks|gpu_device_errors|verify_mismatches|unmapped_faults|oom_alloc_failures)=[1-9]", health[0]):
            self.error = self.error or health[0]
        colors = max((c for c, _ in self.shots), default=0)
        first = "-" if self.first_frame_s is None else f"{self.first_frame_s:.1f}s"
        lines = [f"{self.name}: frames={self.frames} first_frame={first} best_colors={colors}"]
        if self.args.first_visible:
            lines.append(f"  last_guest_frame={self.guest_frame} first_visible={self.first_visible}")
        stop = re.search(r"^\[Stop\].*", text, re.M)
        if stop:
            lines.append("  " + stop.group(0)[:200])
        errors = {}
        for line in re.findall(r"^\[Error\].*", text, re.M):
            errors[re.sub(r"count=\d+( \(\+\d+ suppressed\))?", "", line)[:220]] = line[:260]
        lines += ["  " + line for line in list(errors.values())[:12]]
        if self.error:
            lines.append(f"  runner: {self.error}")
        return "\n".join(lines)


def write_sheet(titles, path):
    blank = bytes(TILE_W * TILE_H * 3)
    sheet = bytearray()
    for title in titles:
        shots = [tile for _, tile in title.shots]
        if len(shots) > SHEET_COLUMNS:
            last = len(shots) - 1
            shots = [shots[i * last // (SHEET_COLUMNS - 1)] for i in range(SHEET_COLUMNS)]
        shots += [blank] * (SHEET_COLUMNS - len(shots))
        for y in range(TILE_H):
            for tile in shots:
                sheet += tile[y * TILE_W * 3 : (y + 1) * TILE_W * 3]
    write_png(path, TILE_W * SHEET_COLUMNS, TILE_H * len(titles), bytes(sheet))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cli", required=True, help="viberden-cli executable")
    parser.add_argument("--keys", help="prod.keys path (omit for .nup titles)")
    parser.add_argument("--out", required=True, help="output directory, outside the repository")
    parser.add_argument("--seconds", type=float, default=120, help="wall time per title")
    parser.add_argument("--steps", type=int, default=10**15, help="guest instruction limit")
    parser.add_argument("--interval", type=float, default=5, help="seconds between captures")
    parser.add_argument("--policy", default="gpu_residency=resident", help="VIBERDEN_POLICY value")
    parser.add_argument("--first-visible", action="store_true",
                        help="save the first received frame with nonzero RGB (extra CPU cost)")
    parser.add_argument("--no-tap", dest="tap", action="store_false", help="do not press A")
    parser.add_argument("titles", nargs="+", metavar="name=base[|update...]")
    args = parser.parse_args()

    titles = []
    for spec in args.titles:
        name, separator, paths = spec.partition("=")
        paths = paths.split("|")
        if any(t.name == name for t in titles):
            parser.error(f"duplicate title {name}")
        if not separator or not re.fullmatch(r"[\w-]+", name):
            parser.error(f"expected name=path, got `{spec}`")
        titles.append(Title(name, paths, args))
    missing = [p for p in [args.cli] + ([args.keys] if args.keys else []) + [p for t in titles for p in t.paths] if not os.path.isfile(p)]
    if missing:
        parser.error("not found: " + ", ".join(missing))

    try:
        for title in titles:
            title.start()
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline and any(t.process.poll() is None for t in titles):
            time.sleep(0.25)
    finally:
        stops = [threading.Thread(target=t.stop) for t in titles]
        for thread in stops:
            thread.start()
        for thread in stops:
            thread.join()
    for title in titles:
        title.receiver.join(timeout=5)
        if title.receiver.is_alive():
            title.error = "receiver did not finish"
    write_sheet(titles, os.path.join(args.out, "sheet.png"))
    for title in titles:
        print(title.summary())
    return 0 if all(t.frames and not t.error and t.process.returncode == 0
                    and (not args.first_visible or t.first_visible is not None)
                    for t in titles) else 1


if __name__ == "__main__":
    sys.exit(main())
