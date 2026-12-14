#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Safe log folder retention pruner for VibeRden run directories (Python 3 stdlib only)."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence


ACTIVE_MARKER = ".active"
STAMP_SUFFIX_RE = re.compile(r"-\d{8}-\d{6}(?:-\d+)?$")


@dataclass
class RunEntry:
    path: Path
    title: str
    mtime: float
    active: bool


@dataclass
class PruneResult:
    kept: List[Path]
    pruned: List[Path]
    skipped_active: List[Path]


def _extract_title(run_dir: Path) -> str:
    info_file = run_dir / "viberden.info"
    if info_file.is_file():
        try:
            for line in info_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("Title") and ":" in line:
                    val = line.split(":", 1)[1].strip()
                    if val:
                        return val
                if line.startswith("Game") and ":" in line:
                    val = line.split(":", 1)[1].strip()
                    if val:
                        return Path(val).stem or val
        except OSError:
            pass
    stripped = STAMP_SUFFIX_RE.sub("", run_dir.name)
    return stripped if stripped else run_dir.name


def scan_runs(runs_dir: Path) -> List[RunEntry]:
    entries: List[RunEntry] = []
    if not runs_dir.is_dir():
        return entries

    for child in sorted(runs_dir.iterdir()):
        if child.is_symlink() or not child.is_dir():
            continue
        active = (child / ACTIVE_MARKER).exists()
        try:
            mtime = child.stat().st_mtime
        except OSError:
            continue
        entries.append(
            RunEntry(
                path=child,
                title=_extract_title(child),
                mtime=mtime,
                active=active,
            )
        )
    return entries


def prune_runs(
    runs_dir: Path,
    keep_days: int,
    max_runs_per_title: int,
    dry_run: bool = False,
    now_s: Optional[float] = None,
) -> PruneResult:
    if keep_days < 0:
        raise ValueError("keep_days must be >= 0")
    if max_runs_per_title < 0:
        raise ValueError("max_runs_per_title must be >= 0")

    current_time = time.time() if now_s is None else now_s
    cutoff_s = current_time - (keep_days * 86400.0)

    entries = scan_runs(runs_dir)
    by_title: Dict[str, List[RunEntry]] = {}
    for entry in entries:
        by_title.setdefault(entry.title, []).append(entry)

    kept: List[Path] = []
    pruned: List[Path] = []
    skipped_active: List[Path] = []

    for title in sorted(by_title.keys()):
        group = sorted(by_title[title], key=lambda e: (e.mtime, e.path.name), reverse=True)
        non_active_kept = 0
        for entry in group:
            if entry.active:
                skipped_active.append(entry.path)
                continue
            too_old = entry.mtime < cutoff_s
            over_limit = non_active_kept >= max_runs_per_title
            if too_old or over_limit:
                pruned.append(entry.path)
                if not dry_run:
                    shutil.rmtree(entry.path)
            else:
                kept.append(entry.path)
                non_active_kept += 1

    return PruneResult(kept=kept, pruned=pruned, skipped_active=skipped_active)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="viberden-prune-selftest-") as tmp:
        root = Path(tmp)
        now = 1_800_000_000.0

        def make_run(name: str, age_days: float, active: bool = False, game: Optional[str] = None) -> Path:
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "viberden.log").write_text("log\n", encoding="utf-8")
            if game:
                (d / "viberden.info").write_text(f"Game : {game}\n", encoding="utf-8")
            if active:
                (d / ACTIVE_MARKER).write_text("pid=1234\n", encoding="utf-8")
            ts = now - age_days * 86400.0
            os.utime(d, (ts, ts))
            return d

        # Non-directory file in runs root must remain untouched.
        stray_file = root / "README.txt"
        stray_file.write_text("keep me\n", encoding="utf-8")

        r_new1 = make_run("run-20261214-010000", age_days=1.0, game="C:\\games\\demo.nro")
        r_new2 = make_run("run-20261213-010000", age_days=2.0, game="C:\\games\\demo.nro")
        r_over = make_run("run-20261212-010000", age_days=3.0, game="C:\\games\\demo.nro")
        r_old = make_run("run-20261101-010000", age_days=40.0, game="C:\\games\\other.nro")
        r_active_old = make_run("run-20261001-010000", age_days=70.0, active=True, game="C:\\games\\demo.nro")

        # Dry run must not delete anything.
        dry = prune_runs(root, keep_days=14, max_runs_per_title=2, dry_run=True, now_s=now)
        assert set(dry.kept) == {r_new1, r_new2}, f"unexpected dry kept: {dry.kept}"
        assert set(dry.pruned) == {r_over, r_old}, f"unexpected dry pruned: {dry.pruned}"
        assert dry.skipped_active == [r_active_old], f"unexpected dry active: {dry.skipped_active}"
        assert r_over.exists() and r_old.exists() and r_active_old.exists()

        # Real run deletes only r_over and r_old, leaving active, kept, and stray file intact.
        real = prune_runs(root, keep_days=14, max_runs_per_title=2, dry_run=False, now_s=now)
        assert set(real.kept) == {r_new1, r_new2}
        assert set(real.pruned) == {r_over, r_old}
        assert real.skipped_active == [r_active_old]
        assert r_new1.exists() and r_new2.exists()
        assert r_active_old.exists(), "active run directory must never be deleted"
        assert not r_over.exists() and not r_old.exists()
        assert stray_file.exists(), "non-directory files must never be deleted"

    print("logs_prune.py --self-test: OK (all assertions passed)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely prune old VibeRden run folders while skipping .active directories."
    )
    parser.add_argument("runs_dir", nargs="?", help="Root directory containing VibeRden run folders")
    parser.add_argument("--keep-days", type=int, default=14, help="Maximum age in days to retain (default: 14)")
    parser.add_argument(
        "--max-runs-per-title",
        type=int,
        default=20,
        help="Maximum runs to keep per title/prefix (default: 20)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report deletions without removing files")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-tests")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    if not args.runs_dir:
        parser.error("runs_dir is required unless --self-test is specified")
    if args.keep_days < 0 or args.max_runs_per_title < 0:
        print("error: --keep-days and --max-runs-per-title must be >= 0", file=sys.stderr)
        return 2

    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_dir():
        print(f"error: runs directory not found: {runs_dir}", file=sys.stderr)
        return 2

    res = prune_runs(
        runs_dir=runs_dir,
        keep_days=args.keep_days,
        max_runs_per_title=args.max_runs_per_title,
        dry_run=args.dry_run,
    )
    mode = "dry-run" if args.dry_run else "pruned"
    for p in res.pruned:
        print(f"[{mode}] {p}")
    print(
        f"logs_prune: kept={len(res.kept)} pruned={len(res.pruned)} "
        f"skipped_active={len(res.skipped_active)} dry_run={str(args.dry_run).lower()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
