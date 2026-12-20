#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Vibeden contributors
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Who waits for whom, from the context switches of a Windows kernel ETL capture.

  python -I tools/etl-ledger/etl_ledger.py <kernel.etl> [--process viberden-cli] [--threads N] [--from-s A --to-s B]

A CPU profile (tools/diagsession-json) only shows threads while they run. This shows the rest: for the busiest threads
of the process, the time on the CPU, the time waiting and who ended each wait; for the two busiest, how long they ran at
the same time and what the second was doing while the first waited for it.

Reads the buffers of the ETL directly (no Windows API): context switches (hook 0x524), ready-thread events (0x532), the
thread and process rundown (names) and the clock frequency of the trace header. The waker of a wait is the thread that
was running on the processor that logged the ready event; `interrupt/timer` means no thread was (a driver or GPU
completion, or a sleep that ended): the trace does not say which.

What it does not see: a spinning thread counts as on the CPU, so waits are a lower bound. A wait still open when the
capture ends is not counted. A thread id reused during the capture is one thread here. The capture itself slows the
game. The trace is data: nothing in it is executed.
"""
import argparse
import collections
import struct
import sys

WAITING = 5  # KTHREAD_STATE Waiting: the thread gave the processor up; anything else was preempted
INTERRUPT = 'interrupt/timer'

Events = collections.namedtuple('Events', 'switches readies threads processes frequency')


def wide_string(blob):
    end = 0
    while end + 1 < len(blob) and (blob[end] or blob[end + 1]):
        end += 2
    return blob[:end].decode('utf-16-le', 'replace')


def read_events(data):
    """Events of the trace. Raises ValueError on anything that is not a plain (uncompressed) ETL."""
    switches, readies, threads, processes = [], [], {}, {}
    frequency = None
    offset = 0
    while offset + 0x48 <= len(data):
        buffer_size, saved = struct.unpack_from('<II', data, offset)
        if buffer_size < 0x48 or saved > buffer_size or offset + buffer_size > len(data):
            raise ValueError(f'not an uncompressed ETL buffer at byte {offset}')
        cpu = data[offset + 0x28]
        pos, end = offset + 0x48, offset + saved
        while pos + 8 <= end:
            header = data[pos + 2]
            if header in (0x11, 2):  # PERFINFO64, SYSTEM64
                size, hook = struct.unpack_from('<HH', data, pos + 4)
                payload = pos + (16 if header == 0x11 else 32)
                if payload > pos + size or pos + size > end:
                    break
                length = pos + size - payload
                stamp = struct.unpack_from('<q', data, pos + (8 if header == 0x11 else 16))[0]
                if hook == 0x524 and length >= 17:
                    new, old, _, _, _, _, _, _, state = struct.unpack_from('<IIbbBbbbb', data, payload)
                    switches.append((stamp, cpu, new, old, state))
                elif hook == 0x532 and length >= 4:
                    readies.append((stamp, cpu, struct.unpack_from('<I', data, payload)[0]))
                elif hook in (0x501, 0x502, 0x503, 0x504) and length >= 8:
                    pid, tid = struct.unpack_from('<II', data, payload)
                    name = wide_string(data[payload + 72:pos + size]) if length > 72 else ''
                    if tid not in threads or name:
                        threads[tid] = (pid, name)
                elif hook == 0x548 and length >= 8:
                    pid, tid = struct.unpack_from('<II', data, payload)
                    threads[tid] = (pid, wide_string(data[payload + 8:pos + size]))
                elif hook in (0x301, 0x303, 0x304) and length >= 12:
                    pid = struct.unpack_from('<I', data, payload + 8)[0]
                    blob = data[payload:pos + size]
                    at = blob.lower().find(b'.exe\0')
                    if at > 0:
                        start = at
                        while start > 0 and 32 < blob[start - 1] < 127:
                            start -= 1
                        processes[pid] = blob[start:at + 4].decode('ascii', 'replace')
                elif hook == 0 and header == 2 and length >= 264 and frequency is None:
                    frequency = struct.unpack_from('<q', data, payload + 256)[0]
            else:
                size = struct.unpack_from('<H', data, pos)[0]
            if size < 8:
                break
            pos += (size + 7) & ~7
        offset += buffer_size
    if not switches:
        raise ValueError('no context switches in the trace (record it with the WPR profile "CPU")')
    if not frequency or frequency < 0:
        raise ValueError('no clock frequency in the trace header')
    return Events(switches, readies, threads, processes, frequency)


def overlap(a, b):
    """Total length shared by two lists of (start, end), each sorted and without overlaps of its own."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def clip(spans, window):
    lo, hi = window
    return [(max(s, lo), min(e, hi), *rest) for s, e, *rest in spans if s < hi and e > lo]


class Ledger:
    """Per thread: when it ran, and each time it was off the CPU with the tid that made it ready."""

    def __init__(self, events):
        self.events = events
        self.busy = collections.defaultdict(list)   # tid -> [(start, end)]
        self.waits = collections.defaultdict(list)  # tid -> [(start, end, waker tid or None)], voluntary only
        self.start = min(s[0] for s in events.switches)
        running, run_start, off, last_ready = {}, {}, {}, {}
        timeline = [(s, 1, cpu, new, old, state) for s, cpu, new, old, state in events.switches]
        timeline += [(s, 0, cpu, tid, 0, 0) for s, cpu, tid in events.readies]
        timeline.sort(key=lambda e: (e[0], e[1]))  # a thread is made ready before the switch that runs it
        for stamp, is_switch, cpu, a, b, state in timeline:
            if not is_switch:
                last_ready[a] = (stamp, running.get(cpu))
                continue
            running[cpu] = a
            if b in run_start:
                self.busy[b].append((run_start.pop(b), stamp))
            off[b] = (stamp, state)
            if a in off:
                since, old_state = off.pop(a)
                if old_state == WAITING:
                    ready = last_ready.get(a)
                    self.waits[a].append((since, stamp, ready[1] if ready and ready[0] >= since else None))
            run_start[a] = stamp

    def pick_process(self, name):
        on_cpu = collections.Counter()
        for tid, spans in self.busy.items():
            owner = self.events.threads.get(tid)
            if owner:
                on_cpu[owner[0]] += sum(e - s for s, e in spans)
        pids = [p for p, image in self.events.processes.items() if name.lower() in image.lower()]
        if not pids:
            raise ValueError(f'no process named like {name!r} in the capture')
        return max(pids, key=lambda p: (on_cpu[p], -p))

    def label(self, tid, pid):
        if tid is None:
            return 'unknown'
        if tid == 0:
            return INTERRUPT
        owner, name = self.events.threads.get(tid, (None, ''))
        if owner == pid:
            return name or f'tid {tid}'
        return self.events.processes.get(owner, 'another process')


def report(events, process, count=4, from_s=None, to_s=None, frames=None):
    ledger = Ledger(events)
    pid = ledger.pick_process(process)
    second = events.frequency
    window = (ledger.start + int((from_s or 0) * second),
              ledger.start + int(to_s * second) if to_s is not None else 1 << 62)
    if window[0] >= window[1]:
        raise ValueError('--to-s must be after --from-s')
    if frames is not None and frames <= 0:
        raise ValueError('--frames must be > 0')
    busy = {t: clip(ledger.busy[t], window) for t, (owner, _) in events.threads.items() if owner == pid}
    busy = {t: spans for t, spans in busy.items() if spans}
    if not busy:
        raise ValueError(f'{events.processes[pid]} ({pid}) did not run inside the window')
    waits = {t: clip(ledger.waits[t], window) for t in busy}
    cpu = {t: sum(e - s for s, e in spans) for t, spans in busy.items()}
    total = sum(cpu.values())
    order = [t for t in sorted(busy, key=lambda t: (-cpu[t], t)) if 100 * cpu[t] >= total][:count]
    lines = [f'{events.processes[pid]} ({pid}): who waits for whom. Percentages are of the life of each thread.']
    for tid in order:
        begin, end = busy[tid][0][0], busy[tid][-1][1]
        life = max(1, end - begin)
        inside = clip(waits[tid], (begin, end))
        waited = sum(e - s for s, e, _ in inside)
        pf = (
            f' ({1000.0 * cpu[tid] / second / frames:.2f} ms/f CPU, '
            f'{1000.0 * waited / second / frames:.2f} ms/f wait)'
            if frames
            else ''
        )
        lines.append(f'{ledger.label(tid, pid)} (tid {tid}): {life / second:.2f} s from '
                     f'{(begin - ledger.start) / second:.2f} s; on the CPU {100 * cpu[tid] / life:.1f}%, '
                     f'waiting {100 * waited / life:.1f}% in {len(inside)} waits{pf}')
        by_waker = collections.defaultdict(lambda: [0, 0])
        for s, e, waker in inside:
            entry = by_waker[ledger.label(waker, pid)]
            entry[0] += 1
            entry[1] += e - s
        for waker, (n, ticks) in sorted(by_waker.items(), key=lambda x: (-x[1][1], x[0]))[:6]:
            if ticks >= life / 1000:
                lines.append(f'    {100 * ticks / life:5.1f}%  {ticks / second:7.2f} s  {n:7d} waits of '
                             f'{1000 * ticks / second / n:8.3f} ms  ended by {waker}')
    if len(order) > 1:
        lines += pair_lines(ledger, pid, order[0], order[1], busy, waits)
    return '\n'.join(lines)


def pair_lines(ledger, pid, a, b, busy, waits):
    """How much two threads really overlap: the limit of what more parallelism between them could give."""
    second = ledger.events.frequency
    shared = (max(busy[a][0][0], busy[b][0][0]), min(busy[a][-1][1], busy[b][-1][1]))
    if shared[0] >= shared[1]:
        return []
    run_a, run_b = clip(busy[a], shared), clip(busy[b], shared)
    both = overlap(run_a, run_b)
    only_a = sum(e - s for s, e in run_a) - both
    only_b = sum(e - s for s, e in run_b) - both
    span = shared[1] - shared[0]
    na, nb = ledger.label(a, pid), ledger.label(b, pid)
    lines = [f'{na} and {nb}, the {span / second:.2f} s both existed:']
    for title, ticks in (('both on the CPU', both), (f'only {na}', only_a), (f'only {nb}', only_b),
                         ('neither', span - both - only_a - only_b)):
        lines.append(f'    {100 * ticks / span:5.1f}%  {ticks / second:7.2f} s  {title}')
    for x, y, nx, ny in ((a, b, na, nb), (b, a, nb, na)):
        blocked = [(s, e) for s, e, waker in clip(waits[x], shared) if waker == y]
        total = sum(e - s for s, e in blocked)
        working = overlap(blocked, clip(busy[y], shared))
        lines.append(f'    {nx} waited {total / second:.2f} s for {ny}: {ny} was on the CPU {working / second:.2f} s of it, '
                     f'off it {(total - working) / second:.2f} s')
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('etl')
    parser.add_argument('--process', default='viberden-cli', help='part of the process name (default: %(default)s)')
    parser.add_argument('--threads', type=int, default=4, help='list at most this many threads, of those with 1%% or more of the CPU time (default: %(default)s)')
    parser.add_argument('--from-s', type=float, help='only from this second of the capture')
    parser.add_argument('--to-s', type=float, help='only up to this second of the capture')
    parser.add_argument('--frames', type=float, help='also print CPU and wait ms/frame divided by this frame count')
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads must be >= 1')
    try:
        with open(args.etl, 'rb') as f:
            data = f.read()
        print(report(read_events(data), args.process, args.threads, args.from_s, args.to_s, args.frames))
    except (OSError, ValueError) as error:
        print(f'etl-ledger: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
