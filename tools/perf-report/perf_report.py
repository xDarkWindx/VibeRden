#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""VibeRden log and frametime CSV performance analyzer (Python 3 stdlib only)."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set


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
    draws_3d: Optional[float] = None
    clears_3d: Optional[float] = None


@dataclass
class ReportData:
    samples: List[FrameSample] = field(default_factory=list)
    draws_per_frame: List[float] = field(default_factory=list)
    clears_per_frame: List[float] = field(default_factory=list)
    stages_ms: Dict[str, List[float]] = field(default_factory=dict)
    gpu_timing_ms: Dict[str, float] = field(default_factory=dict)
    gpu_totals: Dict[str, int] = field(default_factory=dict)
    elapsed_ms: Optional[float] = None
    health: Dict[str, int] = field(
        default_factory=lambda: {k: 0 for k in HEALTH_KEYS}
    )
    seen_health: bool = False
    seen_health_keys: Set[str] = field(default_factory=set)
    seen_exit: bool = False
    exit_status: Optional[str] = None
    shaders: Dict[str, float] = field(default_factory=dict)
    benchmark_valid: Optional[bool] = None
    benchmark_clean: Optional[bool] = None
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
        draws_idx: Optional[int] = None
        clears_idx: Optional[int] = None
        cumulative_s = 0.0

        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or first.startswith("#"):
                continue

            lower = [c.strip().lower() for c in row]
            if ts_idx is None and ft_idx is None:
                if _parse_float(lower[0]) is None:
                    for idx, col in enumerate(lower):
                        if col in ("timestamp_s", "time_s", "t_s", "elapsed_s"):
                            ts_idx = idx
                        elif col in ("frametime_ms", "frame_ms", "dt_ms", "ms"):
                            ft_idx = idx
                        elif col in ("draws_3d", "draws", "draws_per_frame"):
                            draws_idx = idx
                        elif col in ("clears_3d", "clears", "clears_per_frame"):
                            clears_idx = idx
                    if ft_idx is None:
                        ft_idx = 1 if len(lower) > 1 else 0
                    continue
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

            draws_val = (
                _parse_float(row[draws_idx].strip())
                if draws_idx is not None and draws_idx < len(row)
                else None
            )
            clears_val = (
                _parse_float(row[clears_idx].strip())
                if clears_idx is not None and clears_idx < len(row)
                else None
            )

            if _in_window(ts_val, t_from, t_to):
                samples.append(
                    FrameSample(
                        timestamp_s=ts_val,
                        frametime_ms=ft_val,
                        draws_3d=draws_val,
                        clears_3d=clears_val,
                    )
                )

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

            # Disqualifiers and build identity are ALWAYS scanned across the entire log,
            # even outside --from/--to, so windowing can never hide faults or dirty builds.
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
                if parsed_c is not None:
                    data.benchmark_clean = (
                        parsed_c
                        if data.benchmark_clean is None
                        else (data.benchmark_clean and parsed_c)
                    )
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

            if "[Health]" in line:
                data.seen_health = True
            for key in HEALTH_KEYS:
                if key in kvs:
                    iv = _parse_int(kvs[key])
                    if iv is not None:
                        data.seen_health_keys.add(key)
                        data.health[key] = max(data.health[key], iv)
            if "[Exit]" in line:
                data.seen_exit = True
                if "status" in kvs:
                    data.exit_status = kvs["status"].strip().lower()

            if not _in_window(ts_val, t_from, t_to):
                continue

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

            if "[Stats][perf]" in line:
                if "elapsed_ms" in kvs:
                    fv = _parse_float(kvs["elapsed_ms"])
                    if fv is not None:
                        data.elapsed_ms = fv
                if "timing_ms:" in line:
                    for key in ("gpfifo", "compute", "blit2d", "present"):
                        if key in kvs:
                            fv = _parse_float(kvs[key])
                            if fv is not None:
                                data.gpu_timing_ms[key] = fv
                    # `-` is "not timed at this stats level": the key is left out, never read as 0.
                    m_core = re.search(r"core=([^\s)]+)", line)
                    if m_core:
                        for part in m_core.group(1).split("/"):
                            name, _, value = part.partition(":")
                            fv = _parse_float(value)
                            if fv is not None:
                                data.gpu_timing_ms[f"core_{name}"] = fv
                elif "vk3d_ms:" in line:
                    lhs, _, rhs = line.partition("| wk_ms:")
                    # Keep the first occurrence of each key so sub-fields later on the line
                    # (e.g. `vk_land=(n=86 pre=36 ...)`) do not overwrite `draw=(pre=8060.6 ...)`.
                    lhs_kvs: Dict[str, str] = {}
                    for k, v in KV_RE.findall(lhs):
                        lhs_kvs.setdefault(k, v)
                    for src_k, dst_k in (
                        ("draw", "vk3d_draw"),
                        ("pre", "vk3d_pre"),
                        ("cb", "vk3d_cb"),
                        ("gm", "vk3d_gm"),
                        ("sh", "vk3d_sh"),
                        ("rt", "vk3d_rt"),
                        ("tex", "vk3d_tex"),
                        ("heap", "vk3d_heap"),
                        ("ssbo", "vk3d_ssbo"),
                        ("wwait", "vk3d_wwait"),
                        ("vk_wait", "vk_wait"),
                    ):
                        if src_k in lhs_kvs:
                            fv = _parse_float(lhs_kvs[src_k])
                            if fv is not None:
                                data.gpu_timing_ms[dst_k] = fv
                    if rhs:
                        rhs_kvs = dict(KV_RE.findall(rhs))
                        for src_k, dst_k in (
                            ("draw", "wk_draw"),
                            ("desc", "wk_desc"),
                            ("rec", "wk_rec"),
                            ("pipe", "wk_pipe"),
                            ("blit", "wk_blit"),
                        ):
                            if src_k in rhs_kvs:
                                fv = _parse_float(rhs_kvs[src_k])
                                if fv is not None:
                                    data.gpu_timing_ms[dst_k] = fv
                elif "cp_ms:" in line:
                    for src_k, dst_k in (
                        ("cb", "cp_cb"),
                        ("wb", "cp_wb"),
                        ("ssbo", "cp_ssbo"),
                        ("tex", "cp_tex"),
                    ):
                        if src_k in kvs:
                            fv = _parse_float(kvs[src_k])
                            if fv is not None:
                                data.gpu_timing_ms[dst_k] = fv

            if "[Stats][gpu]" in line:
                for key in (
                    "submits_ok",
                    "draws_3d",
                    "clears_3d",
                    "blits_2d",
                    "compute_dispatches",
                    "ssbo_alias_rejects",
                ):
                    if key in kvs:
                        iv = _parse_int(kvs[key])
                        if iv is not None:
                            data.gpu_totals[key] = iv

    return data


@dataclass
class PerfMetrics:
    frame_count: int
    duration_s: float
    mean_frametime_ms: float
    median_frametime_ms: float
    p95_frametime_ms: float
    p99_frametime_ms: float
    mean_fps: float
    one_pct_low_fps: float
    gt40_per_min: float
    gt50_per_min: float
    gt100_per_min: float
    mean_draws: Optional[float]
    mean_clears: Optional[float]
    stage_means_ms: Dict[str, float]
    gpu_timing_ms: Dict[str, float]
    gpu_totals: Dict[str, int]
    elapsed_ms: Optional[float]
    health: Dict[str, int]
    shaders: Dict[str, float]
    benchmark_valid: bool
    session_healthy: bool
    has_perf_samples: bool
    benchmark_clean: bool
    dirty_tree: bool
    disqualifiers: List[str]


def _percentile(sorted_asc: List[float], pct: float) -> float:
    if not sorted_asc:
        return 0.0
    idx = min(len(sorted_asc) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_asc)) - 1))
    return sorted_asc[idx]


def compute_metrics(data: ReportData) -> PerfMetrics:
    frametimes = [s.frametime_ms for s in data.samples]
    if frametimes:
        frame_count = len(frametimes)
        # Each CSV row records an interval ending at `timestamp_s` with length `frametime_ms`.
        # Summing the selected intervals includes the first sample's duration across 1, 2, N,
        # and `--from`/`--to` slices, keeping `frame_count / duration_s == mean_fps`.
        duration_s = sum(frametimes) / 1000.0
        mean_ft = sum(frametimes) / frame_count
        mean_fps = 1000.0 / mean_ft if mean_ft > 0.0 else 0.0

        sorted_asc = sorted(frametimes)
        mid = frame_count // 2
        median_ft = (
            sorted_asc[mid]
            if (frame_count % 2 == 1)
            else 0.5 * (sorted_asc[mid - 1] + sorted_asc[mid])
        )
        p95_ft = _percentile(sorted_asc, 95.0)
        p99_ft = _percentile(sorted_asc, 99.0)

        sorted_desc = list(reversed(sorted_asc))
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
        median_ft = 0.0
        p95_ft = 0.0
        p99_ft = 0.0
        one_pct_low = 0.0
        gt40_pm = 0.0
        gt50_pm = 0.0
        gt100_pm = 0.0
    else:
        frame_count = 0
        duration_s = 0.0
        mean_ft = 0.0
        median_ft = 0.0
        p95_ft = 0.0
        p99_ft = 0.0
        mean_fps = 0.0
        one_pct_low = 0.0
        gt40_pm = 0.0
        gt50_pm = 0.0
        gt100_pm = 0.0

    csv_draws = [s.draws_3d for s in data.samples if s.draws_3d is not None]
    csv_clears = [s.clears_3d for s in data.samples if s.clears_3d is not None]
    draws_src = data.draws_per_frame if data.draws_per_frame else csv_draws
    clears_src = data.clears_per_frame if data.clears_per_frame else csv_clears
    mean_draws = (sum(draws_src) / len(draws_src)) if draws_src else None
    mean_clears = (sum(clears_src) / len(clears_src)) if clears_src else None
    stage_means = {
        k: (sum(vals) / len(vals))
        for k, vals in sorted(data.stages_ms.items())
        if vals
    }

    disqualifiers: List[str] = []
    if data.dirty_tree:
        disqualifiers.append("dirty=true")
    if data.benchmark_clean is None:
        disqualifiers.append("missing_benchmark_clean")
    elif data.benchmark_clean is False:
        disqualifiers.append("benchmark_clean=false")
    if not data.seen_health:
        disqualifiers.append("missing_health")
    else:
        missing_keys = [k for k in HEALTH_KEYS if k not in data.seen_health_keys]
        if missing_keys:
            disqualifiers.append(f"incomplete_health({','.join(missing_keys)})")
    if data.benchmark_valid is None:
        disqualifiers.append("missing_benchmark_valid")
    elif data.benchmark_valid is False:
        disqualifiers.append("benchmark_valid=false")
    if not data.seen_exit:
        disqualifiers.append("missing_exit")
    elif data.exit_status not in ("clean", "quit_requested"):
        disqualifiers.append(f"exit_status={data.exit_status or 'missing'}")
    for key in HEALTH_KEYS:
        val = data.health.get(key, 0)
        if val > 0:
            disqualifiers.append(f"{key}={val}")

    has_perf_samples = bool(frametimes) or (mean_ft > 0.0 and mean_fps > 0.0)
    bench_clean = (data.benchmark_clean is True) and (not data.dirty_tree)
    session_healthy = (data.benchmark_valid is True) and bench_clean and (not disqualifiers)
    if not has_perf_samples:
        disqualifiers.append("no_perf_samples")
    bench_ok = session_healthy and has_perf_samples

    return PerfMetrics(
        frame_count=frame_count,
        duration_s=duration_s,
        mean_frametime_ms=mean_ft,
        median_frametime_ms=median_ft,
        p95_frametime_ms=p95_ft,
        p99_frametime_ms=p99_ft,
        mean_fps=mean_fps,
        one_pct_low_fps=one_pct_low,
        gt40_per_min=gt40_pm,
        gt50_per_min=gt50_pm,
        gt100_per_min=gt100_pm,
        mean_draws=mean_draws,
        mean_clears=mean_clears,
        stage_means_ms=stage_means,
        gpu_timing_ms=dict(data.gpu_timing_ms),
        gpu_totals=dict(data.gpu_totals),
        elapsed_ms=data.elapsed_ms,
        health=dict(data.health),
        shaders=dict(sorted(data.shaders.items())),
        benchmark_valid=bench_ok,
        session_healthy=session_healthy,
        has_perf_samples=has_perf_samples,
        benchmark_clean=bench_clean,
        dirty_tree=data.dirty_tree,
        disqualifiers=disqualifiers,
    )


def format_report(metrics: PerfMetrics, summary_only: bool = False) -> str:
    health_str = " ".join(f"{k}={metrics.health[k]}" for k in HEALTH_KEYS)
    valid_str = "true" if metrics.benchmark_valid else "false"
    dirty_str = "true" if metrics.dirty_tree else "false"
    disq_str = ",".join(metrics.disqualifiers) if metrics.disqualifiers else "none"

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
            f"svc_breaks={metrics.health['svc_breaks']} "
            f"disqualifiers={disq_str}"
        )

    lines = [
        "=== VibeRden Perf Report ===",
        f"Frames          : {metrics.frame_count} (duration={metrics.duration_s:.2f}s)",
        f"Mean FPS / FT   : {metrics.mean_fps:.2f} FPS / {metrics.mean_frametime_ms:.2f} ms",
    ]
    if metrics.median_frametime_ms > 0.0:
        lines.append(
            f"Percentiles     : median={metrics.median_frametime_ms:.2f}ms  "
            f"p95={metrics.p95_frametime_ms:.2f}ms  p99={metrics.p99_frametime_ms:.2f}ms"
        )
    lines.extend([
        f"1% Low FPS      : {metrics.one_pct_low_fps:.2f} FPS",
        (
            f"Spikes (/min)   : >40ms={metrics.gt40_per_min:.2f}  "
            f">50ms={metrics.gt50_per_min:.2f}  >100ms={metrics.gt100_per_min:.2f}"
        ),
        f"Benchmark Valid : {valid_str} (session_healthy={str(metrics.session_healthy).lower()}, clean={str(metrics.benchmark_clean).lower()}, dirty={dirty_str})",
    ])
    if metrics.mean_draws is not None or metrics.mean_clears is not None:
        d_txt = f"{metrics.mean_draws:.2f}" if metrics.mean_draws is not None else "n/a"
        c_txt = f"{metrics.mean_clears:.2f}" if metrics.mean_clears is not None else "n/a"
        lines.append(f"Draws / Clears  : draws/frame={d_txt}  clears/frame={c_txt}")
    if metrics.stage_means_ms:
        stage_txt = "  ".join(f"{k}={v:.2f}ms" for k, v in metrics.stage_means_ms.items())
        lines.append(f"Stages (mean)   : {stage_txt}")
    if metrics.gpu_timing_ms:
        gt = metrics.gpu_timing_ms
        parts: List[str] = []
        if "gpfifo" in gt:
            parts.append(f"gpfifo={gt['gpfifo']:.1f}ms")
        core_keys = [(k, gt[f"core_{k}"]) for k in ("fe", "3f", "3o", "2d", "cp") if f"core_{k}" in gt]
        if core_keys:
            parts.append("core=(" + " ".join(f"{k}={v:.1f}" for k, v in core_keys) + ")")
        for k in ("vk3d_pre", "vk3d_cb", "vk3d_gm", "vk3d_tex", "vk3d_heap", "vk3d_ssbo", "vk3d_wwait", "cp_cb", "cp_wb", "wk_draw", "vk_wait"):
            if k in gt and gt[k] > 0.0:
                parts.append(f"{k}={gt[k]:.1f}ms")
        if metrics.elapsed_ms:
            parts.append(f"elapsed={metrics.elapsed_ms:.1f}ms")
        if parts:
            lines.append("GPU Timing      : " + "  ".join(parts))
    if metrics.gpu_totals:
        tot_txt = "  ".join(f"{k}={v}" for k, v in metrics.gpu_totals.items())
        lines.append(f"[Stats][gpu]    : {tot_txt}")
    lines.append(f"[Health]        : {health_str}")
    if metrics.shaders:
        shader_txt = "  ".join(f"{k}={v:g}" for k, v in metrics.shaders.items())
        lines.append(f"[Shaders]       : {shader_txt}")
    if metrics.disqualifiers:
        lines.append(f"Disqualifiers   : {', '.join(metrics.disqualifiers)}")
    return "\n".join(lines)


def _auto_csv_path(log_path: Path) -> Path:
    if log_path.suffix.lower() == ".log":
        primary = log_path.with_suffix(".frametimes.csv")
        if primary.is_file():
            return primary
        fallback = log_path.with_suffix(".csv")
        if fallback.is_file():
            return fallback
        return primary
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

        rows = ["timestamp_s,frametime_ms"]
        t = 0.0
        for i in range(100):
            ft = 120.0 if i == 50 else 16.0
            t += 0.02
            rows.append(f"{t:.3f},{ft:.2f}")
        csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

        healthy_lines = [
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true stats=medium",
            "[0.50s] [Perf] fps=60.0 frametime_ms=16.67 draws_per_frame=120 clears_per_frame=4",
            "[1.50s] [Perf] fps=58.0 frametime_ms=17.24 draws_per_frame=140 clears_per_frame=6",
            "[1.50s] [Stages] cpu=3.0ms gpu_front=1.5ms gpu_back=4.5ms present=0.5ms",
            "[1.50s] [Health] svc_breaks=0 unmapped_faults=0 oom_alloc_failures=0 gpu_device_errors=0 verify_mismatches=0",
            "[1.50s] [Shaders] compiled=42 cache_hits=38 cache_misses=4 slow_builds=1",
            "[2.00s] [Exit] status=clean",
        ]
        log_file.write_text("\n".join(healthy_lines) + "\n", encoding="utf-8")

        m = analyze_run(log_file)
        assert m.frame_count == 100, f"expected 100 frames, got {m.frame_count}"
        assert m.benchmark_valid is True
        assert m.dirty_tree is False
        assert m.disqualifiers == [], f"unexpected disqualifiers: {m.disqualifiers}"
        assert abs(m.one_pct_low_fps - (1000.0 / 120.0)) < 0.05
        assert m.gt40_per_min > 0.0 and m.gt50_per_min > 0.0 and m.gt100_per_min > 0.0
        assert m.mean_draws is not None and abs(m.mean_draws - 130.0) < 0.01
        assert m.mean_clears is not None and abs(m.mean_clears - 5.0) < 0.01
        assert abs(m.stage_means_ms["gpu_back"] - 4.5) < 0.01
        assert m.shaders["compiled"] == 42.0

        # Healthy run exits 0 by default.
        assert main([str(log_file), "--summary"]) == 0

        # Window filtering excludes the spike at i=50 (t=1.02s).
        m_win = analyze_run(log_file, t_from=0.0, t_to=0.90)
        assert m_win.frame_count == 45
        assert m_win.gt40_per_min == 0.0
        assert abs(m_win.one_pct_low_fps - 62.5) < 0.1

        # Summary and full formatting smoke tests.
        summary_txt = format_report(m, summary_only=True)
        assert "1pct_low=" in summary_txt and "benchmark_valid=true" in summary_txt
        full_txt = format_report(m, summary_only=False)
        assert "[Health]" in full_txt and "[Shaders]" in full_txt

        full_health_zero = (
            "[1.00s] [Health] svc_breaks=0 unmapped_faults=0 "
            "oom_alloc_failures=0 gpu_device_errors=0 verify_mismatches=0\n"
        )
        perf_sample_line = "[0.50s] [Perf] fps=60.0 frametime_ms=16.67\n"
        clean_exit = "[2.00s] [Exit] status=clean\n"

        # Verify EACH disqualifier fails by default and passes only with --allow-invalid.
        disqualifier_cases = [
            (
                "dirty_tag",
                "[0.00s] build commit=abc1234-dirty benchmark_valid=true benchmark_clean=true\n"
                + perf_sample_line
                + full_health_zero
                + clean_exit,
                "dirty=true",
            ),
            (
                "dirty_kv",
                "[0.00s] build commit=abc1234 dirty=true benchmark_valid=true benchmark_clean=true\n"
                + perf_sample_line
                + full_health_zero
                + clean_exit,
                "dirty=true",
            ),
            (
                "bench_clean",
                "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=false\n"
                + perf_sample_line
                + full_health_zero
                + clean_exit,
                "benchmark_clean=false",
            ),
            (
                "bench_valid",
                "[0.00s] build commit=abc1234 benchmark_valid=false benchmark_clean=true\n"
                + perf_sample_line
                + full_health_zero
                + clean_exit,
                "benchmark_valid=false",
            ),
            (
                "svc_breaks",
                "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
                + perf_sample_line
                + "[1.00s] [Health] svc_breaks=1 unmapped_faults=0 oom_alloc_failures=0 gpu_device_errors=0 verify_mismatches=0\n"
                + clean_exit,
                "svc_breaks=1",
            ),
            (
                "unmapped",
                "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
                + perf_sample_line
                + "[1.00s] [Health] svc_breaks=0 unmapped_faults=1 oom_alloc_failures=0 gpu_device_errors=0 verify_mismatches=0\n"
                + clean_exit,
                "unmapped_faults=1",
            ),
            (
                "oom",
                "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
                + perf_sample_line
                + "[1.00s] [Health] svc_breaks=0 unmapped_faults=0 oom_alloc_failures=1 gpu_device_errors=0 verify_mismatches=0\n"
                + clean_exit,
                "oom_alloc_failures=1",
            ),
            (
                "gpu_err",
                "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
                + perf_sample_line
                + "[1.00s] [Health] svc_breaks=0 unmapped_faults=0 oom_alloc_failures=0 gpu_device_errors=1 verify_mismatches=0\n"
                + clean_exit,
                "gpu_device_errors=1",
            ),
            (
                "verify_mm",
                "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
                + perf_sample_line
                + "[1.00s] [Health] svc_breaks=0 unmapped_faults=0 oom_alloc_failures=0 gpu_device_errors=0 verify_mismatches=1\n"
                + clean_exit,
                "verify_mismatches=1",
            ),
        ]
        for label, content, expected_token in disqualifier_cases:
            case_log = root / f"{label}.log"
            case_log.write_text(content, encoding="utf-8")
            cm = analyze_run(case_log)
            assert cm.disqualifiers == [expected_token], (
                f"{label}: expected {[expected_token]!r}, got {cm.disqualifiers!r}"
            )
            assert cm.benchmark_valid is False, f"{label}: expected benchmark_valid=False"
            assert main([str(case_log), "--summary"]) != 0, (
                f"{label}: expected non-zero default exit"
            )
            assert main([str(case_log), "--summary", "--allow-invalid"]) == 0, (
                f"{label}: expected exit 0 with --allow-invalid"
            )

        # Disqualifier occurring OUTSIDE --from/--to window must still fail by default!
        outside_log = root / "outside_window.log"
        outside_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            "[0.50s] [Perf] fps=60.0 frametime_ms=16.67\n"
            "[5.00s] [Health] svc_breaks=1 unmapped_faults=2 oom_alloc_failures=0 gpu_device_errors=0 verify_mismatches=0\n"
            + clean_exit,
            encoding="utf-8",
        )
        m_out = analyze_run(outside_log, t_from=0.0, t_to=1.0)
        assert "svc_breaks=1" in m_out.disqualifiers
        assert "unmapped_faults=2" in m_out.disqualifiers
        assert main([str(outside_log), "--from", "0.0", "--to", "1.0", "--summary"]) != 0
        assert main([str(outside_log), "--from", "0.0", "--to", "1.0", "--summary", "--allow-invalid"]) == 0

        # 1. Exact #169 repro: truncated log without [Health] or [Exit] + 1-row CSV.
        trunc_log = root / "truncated.log"
        trunc_csv = root / "truncated.frametimes.csv"
        trunc_log.write_text("VibeRden build=abc123 benchmark_clean=true\n", encoding="utf-8")
        trunc_csv.write_text("timestamp_s,frametime_ms\n0.016,16.67\n", encoding="utf-8")
        m_trunc = analyze_run(trunc_log)
        assert m_trunc.benchmark_valid is False
        assert "missing_health" in m_trunc.disqualifiers
        assert "missing_exit" in m_trunc.disqualifiers
        assert "missing_benchmark_valid" in m_trunc.disqualifiers
        assert main([str(trunc_log), "--summary"]) != 0
        assert main([str(trunc_log), "--summary", "--allow-invalid"]) == 0

        # 2. Full [Health] + benchmark_valid/clean=true but NO [Exit] -> fails (missing_exit).
        no_exit_log = root / "no_exit.log"
        no_exit_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + perf_sample_line
            + full_health_zero,
            encoding="utf-8",
        )
        m_no_exit = analyze_run(no_exit_log)
        assert m_no_exit.disqualifiers == ["missing_exit"]
        assert m_no_exit.benchmark_valid is False
        assert main([str(no_exit_log), "--summary"]) != 0

        # 3. [Exit] status=clean + benchmark_clean=true + benchmark_valid=true but NO [Health] -> fails (missing_health).
        no_health_log = root / "no_health.log"
        no_health_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + perf_sample_line
            + clean_exit,
            encoding="utf-8",
        )
        m_no_health = analyze_run(no_health_log)
        assert m_no_health.disqualifiers == ["missing_health"]
        assert m_no_health.benchmark_valid is False
        assert main([str(no_health_log), "--summary"]) != 0

        # 4. Incomplete [Health] (only svc_breaks=0) + [Exit] status=clean -> fails (incomplete_health).
        incomp_log = root / "incomplete_health.log"
        incomp_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + perf_sample_line
            + "[1.00s] [Health] svc_breaks=0\n"
            + clean_exit,
            encoding="utf-8",
        )
        m_incomp = analyze_run(incomp_log)
        assert len(m_incomp.disqualifiers) == 1
        assert m_incomp.disqualifiers[0].startswith("incomplete_health(")
        assert m_incomp.benchmark_valid is False
        assert main([str(incomp_log), "--summary"]) != 0

        # 5. [Exit] status=unclean -> fails (exit_status=unclean).
        unclean_log = root / "unclean_exit.log"
        unclean_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + perf_sample_line
            + full_health_zero
            + "[2.00s] [Exit] status=unclean\n",
            encoding="utf-8",
        )
        m_unclean = analyze_run(unclean_log)
        assert m_unclean.disqualifiers == ["exit_status=unclean"]
        assert m_unclean.benchmark_valid is False
        assert main([str(unclean_log), "--summary"]) != 0

        # 6. Missing benchmark_clean -> fails (missing_benchmark_clean).
        no_clean_log = root / "no_clean.log"
        no_clean_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true\n"
            + perf_sample_line
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        m_no_clean = analyze_run(no_clean_log)
        assert m_no_clean.disqualifiers == ["missing_benchmark_clean"]
        assert m_no_clean.benchmark_valid is False
        assert main([str(no_clean_log), "--summary"]) != 0

        # 7. Complete healthy log with [Exit] status=quit_requested + benchmark_valid=true + samples -> passes.
        quit_log = root / "quit_requested.log"
        quit_csv = root / "quit_requested.frametimes.csv"
        quit_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + full_health_zero
            + "[2.00s] [Exit] status=quit_requested\n",
            encoding="utf-8",
        )
        quit_csv.write_text(
            "timestamp_s,frametime_ms,draws_3d,clears_3d\n1.016,16.0,4,1\n",
            encoding="utf-8",
        )
        m_quit = analyze_run(quit_log)
        assert m_quit.disqualifiers == []
        assert m_quit.session_healthy is True
        assert m_quit.has_perf_samples is True
        assert m_quit.benchmark_valid is True
        assert main([str(quit_log), "--summary"]) == 0

        # 8. #173 [B1]: Empty --from window on healthy session -> fails with no_perf_samples.
        empty_win_log = root / "empty_win.log"
        empty_win_csv = root / "empty_win.frametimes.csv"
        empty_win_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        empty_win_csv.write_text(
            "timestamp_s,frametime_ms,draws_3d,clears_3d\n"
            "2.000,16.0,10,2\n"
            "2.016,16.0,10,2\n",
            encoding="utf-8",
        )
        m_ew = analyze_run(empty_win_log, t_from=10.0)
        assert m_ew.frame_count == 0
        assert m_ew.session_healthy is True
        assert m_ew.has_perf_samples is False
        assert m_ew.benchmark_valid is False
        assert m_ew.disqualifiers == ["no_perf_samples"]
        assert main([str(empty_win_log), "--from", "10", "--summary"]) != 0
        assert main([str(empty_win_log), "--from", "10", "--summary", "--allow-invalid"]) == 0

        # 9. #173 [B1]: Header-only CSV (0 or 1 present) on healthy session without [Perf] -> fails.
        hdr_only_log = root / "header_only.log"
        hdr_only_csv = root / "header_only.frametimes.csv"
        hdr_only_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        hdr_only_csv.write_text("timestamp_s,frametime_ms,draws_3d,clears_3d\n", encoding="utf-8")
        m_ho = analyze_run(hdr_only_log)
        assert m_ho.frame_count == 0
        assert m_ho.session_healthy is True
        assert m_ho.has_perf_samples is False
        assert m_ho.benchmark_valid is False
        assert m_ho.disqualifiers == ["no_perf_samples"]
        assert main([str(hdr_only_log), "--summary"]) != 0
        assert main([str(hdr_only_log), "--summary", "--allow-invalid"]) == 0

        # 10. #173 [B1]: Zero [Perf] fallback without CSV -> fails with no_perf_samples.
        zero_perf_log = root / "zero_perf.log"
        zero_perf_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            "[0.50s] [Perf] fps=0.0 frametime_ms=0.0\n"
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        m_zp = analyze_run(zero_perf_log)
        assert m_zp.session_healthy is True
        assert m_zp.has_perf_samples is False
        assert m_zp.benchmark_valid is False
        assert m_zp.disqualifiers == ["no_perf_samples"]
        assert main([str(zero_perf_log), "--summary"]) != 0

        # 11. #173 [B2]: Exact spike rate across 1, 2, N intervals and a windowed slice.
        # 1 interval: 120ms -> 0.120s -> 1 / (0.120/60) = 500.0/m.
        one_iv_log = root / "one_iv.log"
        one_iv_csv = root / "one_iv.frametimes.csv"
        one_iv_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        one_iv_csv.write_text(
            "timestamp_s,frametime_ms,draws_3d,clears_3d\n1.120,120,12,3\n",
            encoding="utf-8",
        )
        m_1 = analyze_run(one_iv_log)
        assert m_1.frame_count == 1
        assert abs(m_1.duration_s - 0.120) < 1e-9
        assert abs(m_1.gt100_per_min - 500.0) < 0.01
        assert main([str(one_iv_log), "--summary"]) == 0

        # 2 intervals (exact #173 repro): 120ms + 16ms -> 0.136s -> 1 / (0.136/60) = 441.18/m.
        two_iv_log = root / "two_iv.log"
        two_iv_csv = root / "two_iv.frametimes.csv"
        two_iv_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        two_iv_csv.write_text(
            "timestamp_s,frametime_ms,draws_3d,clears_3d\n"
            "1.120,120,12,3\n"
            "1.136,16,8,1\n",
            encoding="utf-8",
        )
        m_2 = analyze_run(two_iv_log)
        assert m_2.frame_count == 2
        assert abs(m_2.duration_s - 0.136) < 1e-9
        assert abs(m_2.gt100_per_min - (60.0 / 0.136)) < 0.01
        assert main([str(two_iv_log), "--summary"]) == 0

        # N=10 contiguous intervals (1x120ms + 9x16ms = 0.264s) and 3-interval slice (0.152s).
        n_iv_log = root / "n_iv.log"
        n_iv_csv = root / "n_iv.frametimes.csv"
        n_iv_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        n_rows = ["timestamp_s,frametime_ms,draws_3d,clears_3d"]
        t_cur = 1.000
        for idx in range(10):
            ft = 120.0 if idx == 3 else 16.0
            t_cur += ft / 1000.0
            n_rows.append(f"{t_cur:.3f},{ft:.1f},10,2")
        n_iv_csv.write_text("\n".join(n_rows) + "\n", encoding="utf-8")
        m_n = analyze_run(n_iv_log)
        assert m_n.frame_count == 10
        assert abs(m_n.duration_s - 0.264) < 1e-9
        assert abs(m_n.gt100_per_min - (60.0 / 0.264)) < 0.01
        assert abs(m_n.mean_fps - (10.0 / 0.264)) < 1e-6

        # Slice selecting idx 3, 4, 5 (timestamps 1.168, 1.184, 1.200 -> 120 + 16 + 16 = 0.152s).
        m_slice = analyze_run(n_iv_log, t_from=1.160, t_to=1.205)
        assert m_slice.frame_count == 3
        assert abs(m_slice.duration_s - 0.152) < 1e-9
        assert abs(m_slice.gt100_per_min - (60.0 / 0.152)) < 0.01
        assert m_slice.mean_draws is not None and abs(m_slice.mean_draws - 10.0) < 0.01
        assert m_slice.mean_clears is not None and abs(m_slice.mean_clears - 2.0) < 0.01
        assert abs(m_slice.median_frametime_ms - 16.0) < 0.01
        assert abs(m_slice.p95_frametime_ms - 120.0) < 0.01

        # 12. Sibling <stem>.csv auto-discovery + [Stats][perf]/[Stats][gpu] breakdown parsing.
        sib_log = root / "sibling.log"
        sib_csv = root / "sibling.csv"
        sib_log.write_text(
            "[0.00s] build commit=abc1234 benchmark_valid=true benchmark_clean=true\n"
            "[Stats][perf] steps=0 ticks=100 elapsed_ms=1000.0\n"
            "[Stats][gpu] submits_ok=10 clears_3d=20 draws_3d=500 blits_2d=5 compute_dispatches=30 ssbo_alias_rejects=0\n"
            "[Stats][perf] timing_ms: gpfifo=400.0 (calls=10 core=fe:-/3f:100.0/3o:200.0/cb:7.0/di:3.0/2d:15.0/cp:80.0/af:-)\n"
            "[Stats][perf] vk3d_ms: draw=180.0 (pre=90.0 cb=40.0 gm=20.0) tex=30.0 heap=25.0 ssbo=15.0 wwait=10.0 vk_wait=50.0 | wk_ms: draw=60.0 (desc=20.0 rec=15.0)\n"
            "[Stats][perf] cp_ms: n=30 cb=25.0 wb=35.0 ssbo=10.0\n"
            + full_health_zero
            + clean_exit,
            encoding="utf-8",
        )
        sib_csv.write_text(
            "timestamp_s,frametime_ms,draws_3d,clears_3d\n"
            "1.016,16.0,50,2\n"
            "1.032,16.0,70,4\n",
            encoding="utf-8",
        )
        m_sib = analyze_run(sib_log)
        assert m_sib.frame_count == 2
        assert m_sib.mean_draws is not None and abs(m_sib.mean_draws - 60.0) < 0.01
        assert m_sib.gpu_timing_ms["gpfifo"] == 400.0
        assert m_sib.gpu_timing_ms["core_cp"] == 80.0
        assert "core_fe" not in m_sib.gpu_timing_ms
        assert m_sib.gpu_timing_ms["core_3f"] == 100.0
        assert m_sib.gpu_timing_ms["wk_draw"] == 60.0
        assert m_sib.gpu_timing_ms["cp_wb"] == 35.0
        assert m_sib.gpu_totals["draws_3d"] == 500
        sib_txt = format_report(m_sib, summary_only=False)
        assert "GPU Timing" in sib_txt and "Percentiles" in sib_txt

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
        help="Enforce health disqualifier exit failure (enabled by default; retained for compatibility)",
    )
    parser.add_argument(
        "--allow-invalid",
        action="store_true",
        help="Exit 0 even when benchmark/health disqualifiers are present",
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

    if metrics.disqualifiers and not args.allow_invalid:
        print(
            f"error: run disqualified ({', '.join(metrics.disqualifiers)}); "
            "pass --allow-invalid to ignore",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
