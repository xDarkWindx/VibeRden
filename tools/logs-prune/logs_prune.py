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
VIBERDEN_HEADER_PREFIX = "VibeRden"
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
    skipped_non_viberden: List[Path]


def _file_starts_with_viberden(file_path: Path) -> bool:
    if not file_path.is_file() or file_path.is_symlink():
        return False
    try:
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline(256).lstrip("\ufeff").strip()
            return first_line.startswith(VIBERDEN_HEADER_PREFIX)
    except OSError:
        return False


def is_viberden_run_dir(path: Path) -> bool:
    """Return True only when `path` contains a positive VibeRden run marker."""
    if path.is_symlink() or not path.is_dir():
        return False

    run_info = path / "run.info"
    if _file_starts_with_viberden(run_info):
        return True

    try:
        children = sorted(path.iterdir())
    except OSError:
        return False

    for child in children:
        if child.is_symlink() or not child.is_file():
            continue
        name = child.name
        if name.endswith(".info") and _file_starts_with_viberden(child):
            return True
        if (name == "viberden.log" or (name.startswith("viberden-") and name.endswith(".log"))) and _file_starts_with_viberden(child):
            return True
    return False


def _extract_title(run_dir: Path) -> str:
    for info_name in ("run.info", "viberden.info"):
        info_file = run_dir / info_name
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


def scan_runs(runs_dir: Path) -> tuple[List[RunEntry], List[Path]]:
    entries: List[RunEntry] = []
    skipped_non_viberden: List[Path] = []
    if not runs_dir.is_dir():
        return entries, skipped_non_viberden

    for child in sorted(runs_dir.iterdir()):
        if child.is_symlink() or not child.is_dir():
            continue
        if not is_viberden_run_dir(child):
            skipped_non_viberden.append(child)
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
    return entries, skipped_non_viberden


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

    entries, skipped_non_viberden = scan_runs(runs_dir)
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

    return PruneResult(
        kept=kept,
        pruned=pruned,
        skipped_active=skipped_active,
        skipped_non_viberden=skipped_non_viberden,
    )


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="viberden-prune-selftest-") as tmp:
        root = Path(tmp)
        now = 1_800_000_000.0

        def make_run(
            name: str,
            age_days: float,
            active: bool = False,
            game: Optional[str] = None,
            marker_kind: str = "run_info",
        ) -> Path:
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            if marker_kind == "run_info":
                lines = ["VibeRden Run Info"]
                if game:
                    lines.append(f"Game : {game}")
                (d / "run.info").write_text("\n".join(lines) + "\n", encoding="utf-8")
            elif marker_kind == "log":
                (d / "viberden-session.log").write_text(
                    "VibeRden build=abc1234\n", encoding="utf-8"
                )
            if active:
                (d / ACTIVE_MARKER).write_text("pid=1234\n", encoding="utf-8")
            ts = now - age_days * 86400.0
            os.utime(d, (ts, ts))
            return d

        # Non-directory file in runs root must remain untouched.
        stray_file = root / "README.txt"
        stray_file.write_text("keep me\n", encoding="utf-8")

        # Unrelated user directory (20 days old, no VibeRden metadata) must NEVER be touched!
        unrelated = root / "unrelated-files"
        unrelated.mkdir(parents=True, exist_ok=True)
        (unrelated / "notes.txt").write_text("important user notes\n", encoding="utf-8")
        old_ts = now - 20.0 * 86400.0
        os.utime(unrelated, (old_ts, old_ts))
        assert not is_viberden_run_dir(unrelated)

        r_new1 = make_run("run-20261214-010000", age_days=1.0, game="C:\\games\\demo.nro")
        r_new2 = make_run("run-20261213-010000", age_days=2.0, game="C:\\games\\demo.nro")
        r_over = make_run("run-20261212-010000", age_days=3.0, game="C:\\games\\demo.nro")
        r_old = make_run("run-20261101-010000", age_days=40.0, game="C:\\games\\other.nro", marker_kind="log")
        r_active_old = make_run("run-20261001-010000", age_days=70.0, active=True, game="C:\\games\\demo.nro")

        assert is_viberden_run_dir(r_new1)
        assert is_viberden_run_dir(r_old)

        # Dry run must not delete anything and must skip unrelated-files.
        dry = prune_runs(root, keep_days=14, max_runs_per_title=2, dry_run=True, now_s=now)
        assert set(dry.kept) == {r_new1, r_new2}, f"unexpected dry kept: {dry.kept}"
        assert set(dry.pruned) == {r_over, r_old}, f"unexpected dry pruned: {dry.pruned}"
        assert dry.skipped_active == [r_active_old], f"unexpected dry active: {dry.skipped_active}"
        assert dry.skipped_non_viberden == [unrelated], f"unexpected non-viberden: {dry.skipped_non_viberden}"
        assert unrelated not in dry.pruned
        assert r_over.exists() and r_old.exists() and r_active_old.exists() and unrelated.exists()

        # Real run deletes only r_over and r_old, leaving active, kept, stray file, and unrelated intact.
        real = prune_runs(root, keep_days=14, max_runs_per_title=2, dry_run=False, now_s=now)
        assert set(real.kept) == {r_new1, r_new2}
        assert set(real.pruned) == {r_over, r_old}
        assert real.skipped_active == [r_active_old]
        assert real.skipped_non_viberden == [unrelated]
        assert r_new1.exists() and r_new2.exists()
        assert r_active_old.exists(), "active run directory must never be deleted"
        assert unrelated.exists() and (unrelated / "notes.txt").exists(), "unrelated user dir must never be deleted"
        assert not r_over.exists() and not r_old.exists()
        assert stray_file.exists(), "non-directory files must never be deleted"

    print("logs_prune.py --self-test: OK (all assertions passed)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely prune old VibeRden run folders while skipping .active and non-VibeRden directories."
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
        f"skipped_active={len(res.skipped_active)} "
        f"skipped_non_viberden={len(res.skipped_non_viberden)} "
        f"dry_run={str(args.dry_run).lower()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
