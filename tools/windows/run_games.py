#!/usr/bin/env python3
"""Open library games in the Windows GUI and capture their visible Vulkan viewport.

    python tools/windows/run_games.py --gui <viberden-gui.exe> --out <dir> "broforce=<base.nsp>"

Desktop capture requires Pillow and an interactive Windows desktop with the GUI
in the foreground. Use --present-only for a swapchain diagnostic without Pillow.
Titles run sequentially so their windows never cover each other.
Settings, keys, updates, mods and saves come from the player's GUI and library.
"""

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


VIEWPORT_CLASS = "VibeRdenVulkanViewportChild"
WM_CLOSE = 0x0010
BAD_HEALTH = re.compile(
    r"\b(?:svc_breaks|gpu_device_errors|verify_mismatches|unmapped_faults|oom_alloc_failures)=[1-9]"
)
TILE_SIZE = (320, 180)
SHEET_COLUMNS = 6
CONTROL_SCRIPT = Path(__file__).resolve().parents[1] / "debug-server" / "ctl.py"


class Desktop:
    def __init__(self):
        from PIL import Image, ImageGrab

        self.image = Image
        self.grab = ImageGrab.grab
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        hwnd, uint = wintypes.HWND, wintypes.UINT
        self.window_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, hwnd, wintypes.LPARAM)
        signatures = {
            "EnumWindows": (wintypes.BOOL, self.window_callback, wintypes.LPARAM),
            "GetWindowThreadProcessId": (wintypes.DWORD, hwnd, ctypes.POINTER(wintypes.DWORD)),
            "FindWindowExW": (hwnd, hwnd, hwnd, wintypes.LPCWSTR, wintypes.LPCWSTR),
            "GetForegroundWindow": (hwnd,),
            "SetForegroundWindow": (wintypes.BOOL, hwnd),
            "IsWindowVisible": (wintypes.BOOL, hwnd),
            "GetWindowRect": (wintypes.BOOL, hwnd, ctypes.POINTER(wintypes.RECT)),
            "PostMessageW": (wintypes.BOOL, hwnd, uint, wintypes.WPARAM, wintypes.LPARAM),
            "SetThreadDpiAwarenessContext": (wintypes.HANDLE, wintypes.HANDLE),
        }
        for name, (result, *arguments) in signatures.items():
            fn = getattr(self.user32, name)
            fn.restype = result
            fn.argtypes = arguments
        # GetWindowRect must return physical pixels, including on mixed-DPI desktops.
        if not self.user32.SetThreadDpiAwarenessContext(-4):
            raise ctypes.WinError(ctypes.get_last_error())

    def game_window(self, pid):
        windows = []

        @self.window_callback
        def visit(hwnd, _):
            owner = wintypes.DWORD()
            self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid and self.user32.IsWindowVisible(hwnd):
                windows.append(hwnd)
            return True

        self.user32.EnumWindows(visit, 0)
        for hwnd in windows:
            viewport = self.user32.FindWindowExW(hwnd, None, VIEWPORT_CLASS, None)
            if viewport:
                return hwnd, viewport
        return (windows[0], None) if windows else (None, None)

    def capture(self, parent, viewport):
        if not viewport or not self.user32.IsWindowVisible(viewport):
            return None
        if self.user32.GetForegroundWindow() != parent:
            return None
        rect = wintypes.RECT()
        if not self.user32.GetWindowRect(viewport, ctypes.byref(rect)):
            raise ctypes.WinError(ctypes.get_last_error())
        if rect.right <= rect.left or rect.bottom <= rect.top:
            return None
        bounds = wintypes.RECT()
        if not self.user32.GetWindowRect(parent, ctypes.byref(bounds)):
            raise ctypes.WinError(ctypes.get_last_error())
        # A child of a helper window can have the expected dimensions but be
        # entirely clipped. Never count unrelated desktop pixels as game output.
        if not (bounds.left <= rect.left and bounds.top <= rect.top
                and rect.right <= bounds.right and rect.bottom <= bounds.bottom):
            raise RuntimeError("Vulkan viewport lies outside the GUI window")
        return self.grab(
            bbox=(rect.left, rect.top, rect.right, rect.bottom), all_screens=True
        ).convert("RGB")


def run_title(desktop, args, name, game):
    destination = args.out / name
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "run.log"
    log_path.unlink(missing_ok=True)
    for old_capture in destination.glob("frame-*.png"):
        if re.fullmatch(r"frame-\d+\.png", old_capture.name):
            old_capture.unlink()
    (destination / "first-visible.png").unlink(missing_ok=True)
    shot_path = destination / "swapchain-repaint.png"
    shot_path.unlink(missing_ok=True)

    (destination / "control.err").unlink(missing_ok=True)
    command = [args.gui, "--run", game, "--run-log", log_path]
    if args.overrides:
        command.extend(["--", *args.overrides])
    stdout_path = destination / "gui.out"
    print(f"{name}: {subprocess.list2cmdline(command)}", flush=True)
    env = os.environ.copy()
    if args.policy is not None:
        keys = {item.partition("=")[0].strip() for item in args.policy.split(",")}
        inherited = [item for item in env.get("VIBERDEN_POLICY", "").split(",")
                     if item.strip() and item.partition("=")[0].strip() not in keys]
        env["VIBERDEN_POLICY"] = ",".join([*inherited, args.policy])
    with stdout_path.open("wb") as out, (destination / "gui.err").open("wb") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, env=env)
    start = time.monotonic()
    samples = []
    first_visible = None
    capture_count = 0
    focus_requested = False
    errors = []
    next_capture = start
    next_poll = start
    checked = False
    print(f"{name}: {stdout_path} (control pipe and GUI telemetry)", flush=True)
    try:
        while process.poll() is None and time.monotonic() - start < args.seconds:
            # A completed or failed emulation leaves the library window open.
            if "\n[Process]" in read_log(log_path, tail_only=True):
                break
            if time.monotonic() >= next_poll:
                next_poll = time.monotonic() + 2
                output = read_log(stdout_path)
                if f"[GUI] build={args.build}" not in output.splitlines() and "[GUI] build=" in output:
                    errors.append("GUI and CLI builds differ or GUI is dirty")
                    break
                pipe = control_endpoint(stdout_path)
                if pipe:
                    status = query_status(pipe)
                    if status is not None:
                        checked = True
                        clean = status.get("dirty") is False and status.get("benchmark_valid") is True
                        if (not clean and not args.diagnostic) or status.get("svc_breaks") != 0:
                            errors.append(f"invalid session: {status}")
                            break
                    elif checked:
                        errors.append("lost live control connection")
                        break
            frame = None
            if (args.present_only and args.diagnostic and checked and pipe
                    and time.monotonic() >= next_capture):
                # Diagnostic timeline of swapchain repaints; never used for acceptance.
                next_capture = time.monotonic() + args.interval
                capture_count += 1
                control(pipe, destination, "shot", "--out",
                        destination / f"swapchain-{capture_count:04d}.png")
            if desktop is not None and time.monotonic() >= next_capture:
                next_capture = time.monotonic() + args.interval
                parent, viewport = desktop.game_window(process.pid)
                if parent and viewport and not focus_requested:
                    desktop.user32.SetForegroundWindow(parent)
                    focus_requested = True
                try:
                    frame = desktop.capture(parent, viewport)
                except (OSError, RuntimeError) as exc:
                    errors.append(str(exc))
                    break
            if frame is not None:
                capture_count += 1
                elapsed = time.monotonic() - start
                frame.save(destination / f"frame-{capture_count:04d}.png")
                samples.append(frame.resize(TILE_SIZE))
                # Ignore alpha so opaque black is still black.
                if first_visible is None and frame.getbbox():
                    first_visible = elapsed
                    frame.save(destination / "first-visible.png")
            remaining = args.seconds - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(min(0.25, remaining))
        pipe = control_endpoint(stdout_path)
        if args.present_only and not errors and checked and process.poll() is None and pipe:
            control(pipe, destination, "shot", "--out", shot_path)
    finally:
        if process.poll() is None:
            pipe = control_endpoint(stdout_path)
            quitting = pipe and control(pipe, destination, "quit")
            if not quitting and desktop is not None:
                parent, _ = desktop.game_window(process.pid)
                if parent:
                    desktop.user32.PostMessageW(parent, WM_CLOSE, 0, 0)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                errors.append("GUI did not close normally")

    log = read_log(log_path)
    log_lines = log.splitlines()
    output = read_log(stdout_path)
    if not checked or f"[GUI] build={args.build}" not in output.splitlines():
        errors.append("missing live health check or matching GUI build")
    if not any(line.startswith(f"VibeRden build={args.build} ") for line in log_lines):
        errors.append("unexpected CLI build in run.log")
    health_ok = "" if args.diagnostic else "benchmark_valid=true"
    if not any(line.startswith("[Health] ") and health_ok in line for line in log_lines):
        errors.append("missing or invalid final health")
    telemetry = [line for line in output.splitlines() if line.startswith("[GUI] frame=")]
    if not telemetry:
        errors.append("no presented frame reported by the GUI")
    else:
        print(telemetry[-1], flush=True)
    if "[Log] present_path=win32-swapchain" not in log_lines:
        errors.append("no native GUI presentation recorded in run.log")
    if "[Process] exit_code=0x00000000 cause=ok log_complete=true" not in log_lines:
        errors.append("emulator did not log a clean exit")
    bad_health = next(
        (line for line in log_lines if line.startswith("[Health]") and BAD_HEALTH.search(line)),
        None,
    )
    if bad_health:
        errors.append(bad_health)
    if process.returncode != 0:
        errors.append(f"GUI exit={process.returncode}, see gui.err")
    if args.present_only and not shot_path.is_file():
        errors.append("no swapchain diagnostic captured; see control.err")
    elif desktop is not None and not capture_count:
        errors.append("no visible viewport captured; keep the GUI in the foreground")
    elif desktop is not None and first_visible is None:
        errors.append("all captured viewport frames were black")

    result = f"{name}: desktop_captures={capture_count} swapchain_repaint={shot_path.is_file()}"
    if first_visible is not None:
        result += f" first_visible_sample={first_visible:.1f}s"
    print(result, flush=True)
    for error in errors:
        print(f"  {error}", flush=True)
    return samples, not errors


def query_status(pipe):
    try:
        response = subprocess.run(
            [sys.executable, "-I", CONTROL_SCRIPT, "--pipe", pipe, "status"],
            capture_output=True, timeout=3, check=False,
        )
        return json.loads(response.stdout)
    except (subprocess.TimeoutExpired, ValueError):
        # The GUI publishes the pipe before the child binds it.
        return None


def control_endpoint(path):
    prefix = "[Control] pipe="
    return next((line[len(prefix):] for line in read_log(path).splitlines()
                 if line.startswith(prefix)), None)


def control(pipe, destination, *command):
    with (destination / "control.err").open("ab") as err:
        try:
            result = subprocess.run(
                [sys.executable, "-I", CONTROL_SCRIPT, "--pipe", pipe, *command],
                stdout=subprocess.DEVNULL, stderr=err, timeout=10, check=False,
            )
        except subprocess.TimeoutExpired:
            err.write(f"{command[0]}: control request timed out\n".encode("ascii"))
            return False
    return result.returncode == 0


def read_log(path, tail_only=False):
    try:
        with path.open("rb") as log:
            if tail_only:
                log.seek(max(0, path.stat().st_size - 4096))
            return log.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def write_sheet(image, rows, path):
    width, height = TILE_SIZE
    sheet = image.new("RGB", (width * SHEET_COLUMNS, height * len(rows)))
    for row, samples in enumerate(rows):
        if len(samples) > SHEET_COLUMNS:
            last = len(samples) - 1
            samples = [samples[i * last // (SHEET_COLUMNS - 1)] for i in range(SHEET_COLUMNS)]
        for column, sample in enumerate(samples):
            sheet.paste(sample, (column * width, row * height))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Append -- followed by explicit run options, e.g. -- --vsync fifo",
    )
    exe = parser.add_mutually_exclusive_group(required=True)
    exe.add_argument("--gui", type=Path, help="viberden-gui.exe from the build")
    exe.add_argument("--cli", type=Path, help="locate the GUI next to this viberden-cli.exe")
    parser.add_argument("--out", type=Path, required=True, help="output directory outside the repository")
    parser.add_argument("--seconds", type=float, default=120, help="wall time per title")
    parser.add_argument("--interval", type=float, default=5, help="seconds between captures")
    parser.add_argument("--policy", help="VIBERDEN_POLICY inherited by the GUI")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fps-only", action="store_true",
                      help="sample GUI telemetry without screenshots or GPU readback")
    mode.add_argument("--present-only", action="store_true",
                        help="capture the GUI swapchain repaint without desktop capture")
    parser.add_argument("--diagnostic", action="store_true",
                        help="accept a dirty or unconfirmed build for image investigation; results "
                             "are marked diagnostic and are never valid FPS or acceptance evidence")
    parser.add_argument("titles", nargs="+", metavar="name=library-entry-path")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.overrides = argv[split + 1:]

    if sys.platform != "win32":
        parser.error("GUI viewport capture requires Windows")
    if any(not math.isfinite(value) or value <= 0 for value in (args.seconds, args.interval)):
        parser.error("--seconds and --interval must be positive")
    if args.cli is not None:
        args.gui = args.cli.with_name("viberden-gui.exe")
    if not args.gui.is_file():
        parser.error(f"GUI executable not found: {args.gui}")
    args.gui = args.gui.resolve()
    cli = args.gui.with_name("viberden-cli.exe")
    if not cli.is_file() or (args.cli and args.cli.resolve() != cli):
        parser.error(f"expected sibling CLI: {cli}")
    info = subprocess.run([cli, "build-info"], capture_output=True, text=True, check=True).stdout
    identity = re.search(r"VibeRden build=([0-9a-f]+(?:-dirty)?) ", info)
    if not identity:
        parser.error(f"cannot read the build identity: {info}")
    if "benchmark_clean=true" not in info:
        if not args.diagnostic:
            parser.error(f"requires a confirmed clean release (cargo xtask build-cli --release), "
                         f"or --diagnostic for image investigation: {info}")
        print(f"[run_games] DIAGNOSTIC run on an unconfirmed build: {identity[1]}", file=sys.stderr)
    args.build = identity[1]
    args.out = args.out.resolve()
    if args.diagnostic and "benchmark_clean=true" not in info:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "DIAGNOSTIC.txt").write_text(
            "Unconfirmed build: image investigation only, never FPS or acceptance evidence.\n"
            + info, encoding="utf-8")
    games = {}
    for spec in args.titles:
        name, separator, path = spec.partition("=")
        if not separator or not path or not re.fullmatch(r"[\w-]+", name) or name in games:
            parser.error(f"expected a unique name=library-entry-path, got {spec!r}")
        game = Path(path)
        if not game.exists():
            parser.error(f"library entry path not found: {game}")
        games[name] = game.resolve()

    desktop = None
    if not args.present_only and not args.fps_only:
        try:
            desktop = Desktop()
        except ImportError:
            parser.error("use --present-only or install Pillow with python -m pip install Pillow")
    rows = []
    passed = True
    for name, path in games.items():
        samples, ok = run_title(desktop, args, name, path)
        rows.append(samples)
        if not ok:
            passed = False
            break
    if desktop is not None:
        write_sheet(desktop.image, rows, args.out / "sheet.png")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
