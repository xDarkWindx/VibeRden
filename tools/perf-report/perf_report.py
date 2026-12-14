#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""VibeRden log and frametime CSV performance analyzer (Python 3 stdlib only)."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


TIMESTAMP_RE = re.compile(r"^\s*\[?\s*(?:t=)?(\d+(?:\.\d+)?)s?\s*\]?")
KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.-]*)=([^\s,;]+)")

HEALTH_KEYS = (
    "svc_breaks",
    "unmapped_faults",
    "oom_alloc_failures",
    "gpu_device_errors",
    "verify_mismatches",
)


@dataclass
class FrameSample:
    timestamp_s: float
    frametime_ms: float


@dataclass
class ReportData:
    samples: List[FrameSample] = field(default_factory=list)
    draws_per_frame: List[float] = field(default_factory=list)
    clears_per_frame: List[float] = field(default_factory=list)
    stages_ms: Dict[str, List[float]] = field(default_factory=dict)
    health: Dict[str, int] = field(
        default_factory=lambda: {k: 0 for k in HEALTH_KEYS}
    )
    shaders: Dict[str, float] = field(default_factory=dict)
    benchmark_valid: Optional[bool] = None
    dirty_tree: bool = False
    stats_spec: Optional[str] = None
    commit_sha: Optional[str] = None
    log_perf_fps: List[float] = field(default_factory=list)
    log_perf_ms: List[float] = field(default_factory=list)


def _parse_float(raw: str) -> Optional[float]:
    cleaned = raw.rstrip("ms%s")
    try:
        val = float(cleaned)
        if math.isfinite(val):
            return val
    except ValueError:
        pass
    return None


def _parse_int(raw: str) -> Optional[int]:
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_bool(raw: str) -> Optional[bool]:
    low = raw.strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    return None


def _in_window(ts: Optional[float], t_from: Optional[float], t_to: Optional[float]) -> bool:
    if ts is None:
        return True
    if t_from is not None and ts < t_from:
        return False
    if t_to is not None and ts > t_to:
        return False
    return True


def parse_frametimes_csv(
    csv_path: Path,
    t_from: Optional[float] = None,
    t_to: Optional[float] = None,
) -> List[FrameSample]:
    samples: List[FrameSample] = []
    if not csv_path.is_file():
        return samples

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        ts_idx: Optional[int] = None
        ft_idx: Optional[int] = None
        cumulative_s = 0.0

        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or first.startswith("#"):
                continue

            lower = [c.strip().lower() for c in row]
            if ts_idx is None and ft_idx is None:
                # Detect header row if non-numeric.
                if _parse_float(lower[0]) is None:
                    for idx, col in enumerate(lower):
                        if col in ("timestamp_s", "time_s", "t_s", "elapsed_s"):
                            ts_idx = idx
                        elif col in ("frametime_ms", "frame_ms", "dt_ms", "ms"):
                            ft_idx = idx
                    if ft_idx is None:
                        ft_idx = 1 if len(lower) > 1 else 0
                    continue
                # Headerless CSV: 2+ cols => (timestamp_s, frametime_ms), 1 col => (frametime_ms)
                if len(lower) >= 2:
                    ts_idx, ft_idx = 0, 1
                else:
                    ts_idx, ft_idx = None, 0

            if ft_idx is None or ft_idx >= len(row):
                continue
            ft_val = _parse_float(row[ft_idx].strip())
            if ft_val is None or ft_val <= 0.0:
                continue

            if ts_idx is not None and ts_idx < len(row):
                ts_val = _parse_float(row[ts_idx].strip())
                if ts_val is None:
                    cumulative_s += ft_val / 1000.0
                    ts_val = cumulative_s
            else:
                cumulative_s += ft_val / 1000.0
                ts_val = cumulative_s

            if _in_window(ts_val, t_from, t_to):
                samples.append(FrameSample(timestamp_s=ts_val, frametime_ms=ft_val))

    return samples


def parse_log_file(
    log_path: Path,
    t_from: Optional[float] = None,
    t_to: Optional[float] = None,
) -> ReportData:
    data = ReportData()
    if not log_path.is_file():
        return data

    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue

            ts_match = TIMESTAMP_RE.match(line)
            ts_val: Optional[float] = None
            if ts_match:
                ts_val = _parse_float(ts_match.group(1))

            kvs = dict(KV_RE.findall(line))

            # Header / build identity checks (always parsed regardless of time window).
            if "benchmark_valid" in kvs:
                parsed_b = _parse_bool(kvs["benchmark_valid"])
                if parsed_b is not None:
                    data.benchmark_valid = (
                        parsed_b
                        if data.benchmark_valid is None
                        else (data.benchmark_valid and parsed_b)
                    )
            if "benchmark_clean" in kvs:
                parsed_c = _parse_bool(kvs["benchmark_clean"])
                if parsed_c is False:
                    data.dirty_tree = True
            if "git_dirty" in kvs and _parse_bool(kvs["git_dirty"]) is True:
                data.dirty_tree = True
            if "dirty" in kvs and _parse_bool(kvs["dirty"]) is True:
                data.dirty_tree = True
            if "-dirty" in line:
                data.dirty_tree = True
            if "stats" in kvs and data.stats_spec is None:
                data.stats_spec = kvs["stats"]
            if "commit" in kvs and data.commit_sha is None:
                data.commit_sha = kvs["commit"]
            elif "sha" in kvs and data.commit_sha is None:
                data.commit_sha = kvs["sha"]

            if not _in_window(ts_val, t_from, t_to):
                continue

            if "[Health]" in line:
                for key in HEALTH_KEYS:
                    if key in kvs:
                        iv = _parse_int(kvs[key])
                        if iv is not None:
                            data.health[key] = max(data.health[key], iv)
            else:
                # Also catch standalone health counters if emitted on non-[Health] lines.
                for key in HEALTH_KEYS:
                    if key in kvs:
                        iv = _parse_int(kvs[key])
                        if iv is not None:
                            data.health[key] = max(data.health[key], iv)

            if "[Perf]" in line:
                if "fps" in kvs:
                    fv = _parse_float(kvs["fps"])
                    if fv is not None:
                        data.log_perf_fps.append(fv)
                if "frametime_ms" in kvs:
                    fv = _parse_float(kvs["frametime_ms"])
                    if fv is not None:
                        data.log_perf_ms.append(fv)
                if "draws_per_frame" in kvs:
                    fv = _parse_float(kvs["draws_per_frame"])
                    if fv is not None:
                        data.draws_per_frame.append(fv)
                elif "draws" in kvs:
                    fv = _parse_float(kvs["draws"])
                    if fv is not None:
                        data.draws_per_frame.append(fv)
                if "clears_per_frame" in kvs:
                    fv = _parse_float(kvs["clears_per_frame"])
                    if fv is not None:
                        data.clears_per_frame.append(fv)
                elif "clears" in kvs:
                    fv = _parse_float(kvs["clears"])
                    if fv is not None:
                        data.clears_per_frame.append(fv)

            if "[Stages]" in line:
                for k, v in kvs.items():
                    if k in ("t", "window_s", "frames"):
                        continue
                    fv = _parse_float(v)
                    if fv is not None:
                        data.stages_ms.setdefault(k, []).append(fv)

            if "[Shaders]" in line:
                for k, v in kvs.items():
                    if k in ("t", "window_s"):
                        continue
                    fv = _parse_float(v)
                    if fv is not None:
                        prev = data.shaders.get(k, 0.0)
                        data.shaders[k] = max(prev, fv)

    return data


@dataclass
class PerfMetrics:
    frame_count: int
    duration_s: float
    mean_frametime_ms: float
    mean_fps: float
    one_pct_low_fps: float
    gt40_per_min: float
    gt50_per_min: float
    gt100_per_min: float
    mean_draws: Optional[float]
    mean_clears: Optional[float]
    stage_means_ms: Dict[str, float]
    health: Dict[str, int]
    shaders: Dict[str, float]
    benchmark_valid: bool
    dirty_tree: bool


def compute_metrics(data: ReportData) -> PerfMetrics:
    frametimes = [s.frametime_ms for s in data.samples]
    if frametimes:
        frame_count = len(frametimes)
        if len(data.samples) >= 2:
            span = data.samples[-1].timestamp_s - data.samples[0].timestamp_s
            duration_s = span if span > 0.0 else (sum(frametimes) / 1000.0)
        else:
            duration_s = sum(frametimes) / 1000.0
        mean_ft = sum(frametimes) / frame_count
        mean_fps = 1000.0 / mean_ft if mean_ft > 0.0 else 0.0

        sorted_desc = sorted(frametimes, reverse=True)
        worst_n = max(1, math.ceil(frame_count * 0.01))
        worst_mean = sum(sorted_desc[:worst_n]) / worst_n
        one_pct_low = 1000.0 / worst_mean if worst_mean > 0.0 else 0.0

        minutes = duration_s / 60.0 if duration_s > 0.0 else 0.0
        gt40 = sum(1 for ft in frametimes if ft > 40.0)
        gt50 = sum(1 for ft in frametimes if ft > 50.0)
        gt100 = sum(1 for ft in frametimes if ft > 100.0)
        gt40_pm = (gt40 / minutes) if minutes > 0.0 else 0.0
        gt50_pm = (gt50 / minutes) if minutes > 0.0 else 0.0
        gt100_pm = (gt100 / minutes) if minutes > 0.0 else 0.0
    elif data.log_perf_ms or data.log_perf_fps:
        frame_count = max(len(data.log_perf_ms), len(data.log_perf_fps))
        duration_s = 0.0
        mean_ft = (
            sum(data.log_perf_ms) / len(data.log_perf_ms)
            if data.log_perf_ms
            else (
                1000.0 / (sum(data.log_perf_fps) / len(data.log_perf_fps))
                if data.log_perf_fps and sum(data.log_perf_fps) > 0.0
                else 0.0
            )
        )
        mean_fps = (
            sum(data.log_perf_fps) / len(data.log_perf_fps)
            if data.log_perf_fps
            else (1000.0 / mean_ft if mean_ft > 0.0 else 0.0)
        )
        one_pct_low = 0.0
        gt40_pm = 0.0
        gt50_pm = 0.0
        gt100_pm = 0.0
    else:
        frame_count = 0
        duration_s = 0.0
        mean_ft = 0.0
        mean_fps = 0.0
        one_pct_low = 0.0
        gt40_pm = 0.0
        gt50_pm = 0.0
        gt100_pm = 0.0

    mean_draws = (
        sum(data.draws_per_frame) / len(data.draws_per_frame)
        if data.draws_per_frame
        else None
    )
    mean_clears = (
        sum(data.clears_per_frame) / len(data.clears_per_frame)
        if data.clears_per_frame
        else None
    )
    stage_means = {
        k: (sum(vals) / len(vals))
        for k, vals in sorted(data.stages_ms.items())
        if vals
    }
    bench_ok = (data.benchmark_valid is not False) and (not data.dirty_tree)

    return PerfMetrics(
        frame_count=frame_count,
        duration_s=duration_s,
        mean_frametime_ms=mean_ft,
        mean_fps=mean_fps,
        one_pct_low_fps=one_pct_low,
        gt40_per_min=gt40_pm,
        gt50_per_min=gt50_pm,
        gt100_per_min=gt100_pm,
        mean_draws=mean_draws,
        mean_clears=mean_clears,
        stage_means_ms=stage_means,
        health=dict(data.health),
        shaders=dict(sorted(data.shaders.items())),
        benchmark_valid=bench_ok,
        dirty_tree=data.dirty_tree,
    )


def format_report(metrics: PerfMetrics, summary_only: bool = False) -> str:
    health_str = " ".join(f"{k}={metrics.health[k]}" for k in HEALTH_KEYS)
    valid_str = "true" if metrics.benchmark_valid else "false"
    dirty_str = "true" if metrics.dirty_tree else "false"

    if summary_only:
        draws_part = (
            f" draws/f={metrics.mean_draws:.1f}"
            if metrics.mean_draws is not None
            else ""
        )
        clears_part = (
            f" clears/f={metrics.mean_clears:.1f}"
            if metrics.mean_clears is not None
            else ""
        )
        return (
            f"perf_report: frames={metrics.frame_count} dur={metrics.duration_s:.1f}s "
            f"fps={metrics.mean_fps:.1f} ft={metrics.mean_frametime_ms:.2f}ms "
            f"1pct_low={metrics.one_pct_low_fps:.1f} "
            f">40={metrics.gt40_per_min:.2f}/m >50={metrics.gt50_per_min:.2f}/m "
            f">100={metrics.gt100_per_min:.2f}/m"
            f"{draws_part}{clears_part} "
            f"benchmark_valid={valid_str} dirty={dirty_str} "
            f"svc_breaks={metrics.health['svc_breaks']}"
        )

    lines = [
        "=== VibeRden Perf Report ===",
        f"Frames          : {metrics.frame_count} (duration={metrics.duration_s:.2f}s)",
        f"Mean FPS / FT   : {metrics.mean_fps:.2f} FPS / {metrics.mean_frametime_ms:.2f} ms",
        f"1% Low FPS      : {metrics.one_pct_low_fps:.2f} FPS",
        (
            f"Spikes (/min)   : >40ms={metrics.gt40_per_min:.2f}  "
            f">50ms={metrics.gt50_per_min:.2f}  >100ms={metrics.gt100_per_min:.2f}"
        ),
        f"Benchmark Valid : {valid_str} (dirty={dirty_str})",
    ]
    if metrics.mean_draws is not None or metrics.mean_clears is not None:
        d_txt = f"{metrics.mean_draws:.2f}" if metrics.mean_draws is not None else "n/a"
        c_txt = f"{metrics.mean_clears:.2f}" if metrics.mean_clears is not None else "n/a"
        lines.append(f"Draws / Clears  : draws/frame={d_txt}  clears/frame={c_txt}")
    if metrics.stage_means_ms:
        stage_txt = "  ".join(f"{k}={v:.2f}ms" for k, v in metrics.stage_means_ms.items())
        lines.append(f"Stages (mean)   : {stage_txt}")
    lines.append(f"[Health]        : {health_str}")
    if metrics.shaders:
        shader_txt = "  ".join(f"{k}={v:g}" for k, v in metrics.shaders.items())
        lines.append(f"[Shaders]       : {shader_txt}")
    return "\n".join(lines)


def _auto_csv_path(log_path: Path) -> Path:
    if log_path.suffix.lower() == ".log":
        return log_path.with_suffix(".frametimes.csv")
    return Path(f"{log_path}.frametimes.csv")


def analyze_run(
    log_path: Path,
    csv_path: Optional[Path] = None,
    t_from: Optional[float] = None,
    t_to: Optional[float] = None,
) -> PerfMetrics:
    data = parse_log_file(log_path, t_from=t_from, t_to=t_to)
    resolved_csv = csv_path if csv_path is not None else _auto_csv_path(log_path)
    data.samples = parse_frametimes_csv(resolved_csv, t_from=t_from, t_to=t_to)
    return compute_metrics(data)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="viberden-perf-selftest-") as tmp:
        root = Path(tmp)
        log_file = root / "sample.log"
        csv_file = root / "sample.frametimes.csv"

        # Write 100 frames over 2.0s (first 99 at 16.0ms, 1 spike at 120.0ms -> >40, >50, >100).
        rows = ["timestamp_s,frametime_ms"]
        t = 0.0
        for i in range(100):
            ft = 120.0 if i == 50 else 16.0
            t += 0.02
            rows.append(f"{t:.3f},{ft:.2f}")
        csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

        log_lines = [
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true stats=medium",
            "[0.50s] [Perf] fps=60.0 frametime_ms=16.67 draws_per_frame=120 clears_per_frame=4",
            "[1.50s] [Perf] fps=58.0 frametime_ms=17.24 draws_per_frame=140 clears_per_frame=6",
            "[1.50s] [Stages] cpu=3.0ms gpu_front=1.5ms gpu_back=4.5ms present=0.5ms",
            "[1.50s] [Health] svc_breaks=0 unmapped_faults=1 oom_alloc_failures=0 gpu_device_errors=0 verify_mismatches=2",
            "[1.50s] [Shaders] compiled=42 cache_hits=38 cache_misses=4 slow_builds=1",
        ]
        log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        m = analyze_run(log_file)
        assert m.frame_count == 100, f"expected 100 frames, got {m.frame_count}"
        assert m.benchmark_valid is True, "expected benchmark_valid=True"
        assert m.dirty_tree is False, "expected dirty_tree=False"
        assert abs(m.one_pct_low_fps - (1000.0 / 120.0)) < 0.05, f"unexpected 1% low: {m.one_pct_low_fps}"
        assert m.gt40_per_min > 0.0 and m.gt50_per_min > 0.0 and m.gt100_per_min > 0.0
        assert m.mean_draws is not None and abs(m.mean_draws - 130.0) < 0.01
        assert m.mean_clears is not None and abs(m.mean_clears - 5.0) < 0.01
        assert abs(m.stage_means_ms["gpu_back"] - 4.5) < 0.01
        assert m.health["unmapped_faults"] == 1
        assert m.health["verify_mismatches"] == 2
        assert m.shaders["compiled"] == 42.0

        # Window filtering excludes the spike at i=50 (t=1.02s).
        m_win = analyze_run(log_file, t_from=0.0, t_to=0.90)
        assert m_win.frame_count == 45, f"expected 45 windowed frames, got {m_win.frame_count}"
        assert m_win.gt40_per_min == 0.0, f"expected 0 spikes in window, got {m_win.gt40_per_min}"
        assert abs(m_win.one_pct_low_fps - 62.5) < 0.1

        # Summary and full formatting smoke tests.
        summary_txt = format_report(m, summary_only=True)
        assert "1pct_low=" in summary_txt and "benchmark_valid=true" in summary_txt
        full_txt = format_report(m, summary_only=False)
        assert "[Health]" in full_txt and "[Shaders]" in full_txt

        # Dirty tree & svc_breaks health failure check.
        dirty_log = root / "dirty.log"
        dirty_log.write_text(
            "[0.00s] build commit=abc1234-dirty benchmark_valid=true\n"
            "[1.00s] [Health] svc_breaks=3 unmapped_faults=0\n",
            encoding="utf-8",
        )
        m_dirty = analyze_run(dirty_log)
        assert m_dirty.dirty_tree is True
        assert m_dirty.benchmark_valid is False
        assert m_dirty.health["svc_breaks"] == 3

        rc_strict = main([str(dirty_log), "--strict-health", "--summary"])
        assert rc_strict != 0, "expected non-zero exit with --strict-health and svc_breaks > 0"

        rc_ok = main([str(log_file), "--strict-health", "--summary"])
        assert rc_ok == 0, f"expected exit 0 for healthy log, got {rc_ok}"

    print("perf_report.py --self-test: OK (all assertions passed)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze VibeRden .log and .frametimes.csv performance artifacts."
    )
    parser.add_argument("log_path", nargs="?", help="Path to VibeRden .log file")
    parser.add_argument("--csv", dest="csv_path", default=None, help="Explicit .frametimes.csv path")
    parser.add_argument("--from", dest="t_from", type=float, default=None, help="Window start in seconds")
    parser.add_argument("--to", dest="t_to", type=float, default=None, help="Window end in seconds")
    parser.add_argument("--summary", action="store_true", help="Print concise one-line summary")
    parser.add_argument(
        "--strict-health",
        action="store_true",
        help="Exit non-zero if svc_breaks > 0",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-tests")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    if not args.log_path:
        parser.error("log_path is required unless --self-test is specified")

    if args.t_from is not None and args.t_to is not None and args.t_from > args.t_to:
        print("error: --from must be <= --to", file=sys.stderr)
        return 2

    log_path = Path(args.log_path)
    if not log_path.is_file():
        print(f"error: log file not found: {log_path}", file=sys.stderr)
        return 2

    csv_path = Path(args.csv_path) if args.csv_path else None
    metrics = analyze_run(log_path, csv_path=csv_path, t_from=args.t_from, t_to=args.t_to)
    print(format_report(metrics, summary_only=args.summary))

    if args.strict_health and metrics.health.get("svc_breaks", 0) > 0:
        print(
            f"error: strict-health failed (svc_breaks={metrics.health['svc_breaks']})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
