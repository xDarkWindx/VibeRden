#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads the frame trace that `VIBERDEN_FRAME_TRACE` leaves, one `.vrft` file per thread.

usage: frame_trace.py <dir> summary
       frame_trace.py <dir> gantt <frame> [slot_ms]
       frame_trace.py <dir> cores <frame> [slot_ms]
       frame_trace.py <dir> handovers [frame]
       frame_trace.py <dir> gate
       frame_trace.py <dir> guest

A frame runs from one `present` to the next. The numbers of the kinds and the names of the
operations come from the files; the kinds that the views are built on are named in `USED_KINDS`,
which the test holds to the emulator's list. Times are wall time; a class of many small operations
reads longer than it is, by about 40 ns for each recorded event. A directory with the files of
more than one run is read for its latest run, and a line on stderr says so. A file has the name
`.vrft` only once it is whole; one that is damaged all the same is an error that names it.
"""
import bisect
import collections
import glob
import math
import os
import struct
import sys
import time

MAGIC = b'VRFTRACE'
POINT, BEGIN, END, BEGIN_LABELLED = 0, 1, 2, 3
NOT_A_CALL = 0x1000
SLOW_NS_BITS = 40
# Guest calls that park a thread, with the letter of a gantt row; any other call shows as its number.
CALLS = {0x0b: ('sleep', 's'), 0x18: ('wait_sync', 'y'), 0x1a: ('lock', 'l'), 0x1c: ('condvar', 'c'),
         0x21: ('ipc', 'i'), 0x34: ('wait_addr', 'a'), NOT_A_CALL: ('preempted', 'p')}
CALL_LETTER = dict(CALLS.values())
OTHER_CALL_LETTER = 'o'
# Fixed symbols of a stage's gantt row; an operation gets a letter of its name.
FIXED = {'idle': '.', 'between': '-', 'wait_stage': 'W', 'landing': 'L', 'ssbo_readback': 'S', 'gpu_wait': 'G',
         'cpu_landing': 'C'}
# Kinds that this reader looks for by name. A kind that the emulator renames has to be renamed here.
USED_KINDS = ('idle', 'wait_stage', 'landing', 'ssbo_readback', 'gpu_wait', 'cpu_landing', 'present',
              'guest_run', 'guest_halt', 'guest_call_arg', 'guest_submit', 'front_take', 'front_submit',
              'data_batch_end', 'back_batch_end', 'gate_wait', 'gate_hold')
HEADER = struct.Struct('<8sIQ')


def run_of(path):
    """The run number in the file's header: ms since the Unix epoch when its process armed the trace."""
    with open(path, 'rb') as fh:
        head = fh.read(HEADER.size)
    if len(head) < HEADER.size or HEADER.unpack(head)[:2] != (MAGIC, 1):
        raise ValueError(f'{path}: not a frame trace of version 1')
    return HEADER.unpack(head)[2]


class Thread:
    """One thread's file: `points` as (ns, kind, value), `segments` as (start, end, what it was doing)."""

    def __init__(self, path):
        self.run = run_of(path)
        with open(path, 'rb') as fh:
            data = fh.read()
        self.pos = HEADER.size
        self.data = data
        try:
            self.parse(path)
        except (struct.error, UnicodeDecodeError) as err:
            raise ValueError(f'{path}: cut or damaged ({err})') from err
        del self.data
        self.starts = [s[0] for s in self.segments]

    def parse(self, path):
        data = self.data
        self.name = self.text()
        kinds = {}
        for _ in range(self.u32()):
            (kind_id,) = struct.unpack_from('<H', data, self.pos)
            self.pos += 2
            kinds[kind_id] = self.text()
        self.kinds = set(kinds.values())
        labels = [self.text() for _ in range(self.u32())]
        (count,) = struct.unpack_from('<Q', data, self.pos)
        self.pos += 8
        if len(data) - self.pos != count * 24:
            raise ValueError(f'{path}: {count} events promised, {(len(data) - self.pos) / 24:g} present')
        self.points, self.segments, self.spans = [], [], []
        stack, last = [], None
        for t, word, value in struct.iter_unpack('<QQQ', data[self.pos:]):
            phase, kind = word >> 32, kinds.get(word & 0xffffffff, f'kind_{word & 0xffffffff}')
            if phase not in (POINT, BEGIN, END, BEGIN_LABELLED):
                raise ValueError(f'{path}: an event has phase {phase}, which the format does not have')
            if phase == BEGIN_LABELLED and value >= len(labels):
                raise ValueError(f'{path}: an event has label {value} of {len(labels)}')
            if phase == POINT:
                self.points.append((t, kind, value))
                continue
            # Time since the last span edge belongs to the innermost open span, or to no span.
            if last is not None and t > last:
                self.segments.append((last, t, stack[-1][0] if stack else 'between'))
            last = t
            if phase == END:
                if stack:
                    what, start, raw = stack.pop()
                    self.spans.append((start, t, kind, what, raw))
            else:
                what = labels[value] if phase == BEGIN_LABELLED else kind
                stack.append((what, t, value))

    def u32(self):
        (value,) = struct.unpack_from('<I', self.data, self.pos)
        self.pos += 4
        return value

    def text(self):
        size = self.u32()
        raw = self.data[self.pos:self.pos + size]
        self.pos += size
        return raw.decode('utf-8')

    def role(self):
        return self.name[len('viberden-'):] if self.name.startswith('viberden-') else self.name

    def split(self, a, b):
        """ns of [a, b) by what the thread was doing."""
        out = collections.Counter()
        for start, end, what in self.segments[max(0, bisect.bisect_right(self.starts, a) - 1):]:
            if start >= b:
                break
            if end > a:
                out[what] += min(end, b) - max(start, a)
        return out


def load(directory, note=sys.stderr):
    """The threads of the latest run in the directory. Files of older runs are left alone and counted in a
    line to `note`, since their times would otherwise mix with this run's."""
    runs = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(directory, '*.vrft'))):
        try:
            runs[run_of(path)].append(path)
        except ValueError as err:
            # Its header does not tell which run it is of, so it cannot be this run's missing thread for sure.
            print(f'left out: {err}', file=note)
    if not runs:
        raise SystemExit(f'no frame trace file in {directory}')
    latest = max(runs)
    if len(runs) > 1:
        started = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(latest / 1000))
        older = sum(len(paths) for run, paths in runs.items() if run != latest)
        print(f'{directory} holds {len(runs)} runs; reading the latest (run {latest}, armed {started}, '
              f'{len(runs[latest])} files) and leaving {older} older files alone', file=note)
    return [Thread(path) for path in runs[latest]]


def frames(threads):
    """[start, end) of every whole frame: from one present to the next."""
    presents = sorted(t for th in threads for t, kind, _ in th.points if kind == 'present')
    return list(zip(presents, presents[1:]))


def need_frames(threads):
    found = frames(threads)
    if not found:
        raise SystemExit('the window holds no whole frame (fewer than two presents)')
    return found


def frame_at(threads, index):
    found = need_frames(threads)
    if not 0 <= index < len(found):
        raise SystemExit(f'no frame {index}: the window holds frames 0 to {len(found) - 1}')
    return found[index]


def is_core(thread):
    return any(kind == 'guest_run' for _, _, kind, _, _ in thread.spans)


def stage_threads(threads):
    return [th for th in threads if th.segments and not is_core(th)]


class Runs(list):
    """One guest thread's runs in time order as (start, end, reason it ended), with `starts` to search by."""

    def index_starts(self):
        self.sort()
        self.starts = [run[0] for run in self]


def guest_runs(threads):
    """Guest thread id -> its Runs, gathered from every core."""
    runs = collections.defaultdict(Runs)
    for th in threads:
        halts = [(t, value) for t, kind, value in th.points if kind == 'guest_halt']
        times = [h[0] for h in halts]
        for start, end, kind, _, tid in th.spans:
            if kind != 'guest_run':
                continue
            i = bisect.bisect_left(times, end)
            # The halt of a run is the point that the same core writes right after it.
            same = i < len(halts) and halts[i][1] >> 32 == tid & 0xffffffff
            runs[tid].append((start, end, halts[i][1] & 0xffffffff if same else NOT_A_CALL))
    for one in runs.values():
        one.index_starts()
    return runs


def call_name(code):
    return CALLS[code][0] if code in CALLS else f'svc_{code:#04x}'


def guest_split(runs, a, b):
    """ns running and ns away after each kind of call, for one guest thread in [a, b)."""
    out = collections.Counter()
    first = max(0, bisect.bisect_right(runs.starts, a) - 1)
    for i in range(first, bisect.bisect_left(runs.starts, b)):
        start, end, code = runs[i]
        following = runs.starts[i + 1] if i + 1 < len(runs) else b
        out['run'] += max(0, min(end, b) - max(start, a))
        out[call_name(code)] += max(0, min(following, b) - max(end, a))
    return out


def letters(amounts):
    """One symbol for each name, the largest amount choosing first: a fixed one, or the first free one among
    the name's capitals and then its other letters (in lower case), the alphabet, the digits and the capitals.
    Past those 57 names the smallest amounts share `?`."""
    out, used = {}, set(FIXED.values())
    for name in sorted(amounts, key=lambda name: (-amounts[name], name)):
        if name in FIXED:
            out[name] = FIXED[name]
            continue
        own = (''.join(c for c in name if c.isupper()) + name).lower()
        wanted = own + 'abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        pick = next((c for c in wanted if c.isalnum() and c not in used), '?')
        used.add(pick)
        out[name] = pick
    return out


def dominant(amounts):
    return max(amounts.items(), key=lambda kv: kv[1])[0] if amounts else None


def summary(threads, out=sys.stdout):
    found = need_frames(threads)
    a, b, n = found[0][0], found[-1][1], len(found)
    print(f'{n} frames, mean {(b - a) / n / 1e6:.2f} ms; ms per frame below', file=out)
    for th in stage_threads(threads):
        split = th.split(a, b)
        counts = collections.Counter(what for start, _, _, what, _ in th.spans if a <= start < b)
        print(f'{th.role()}', file=out)
        for what, ns in sorted(split.items(), key=lambda kv: -kv[1]):
            each = f'  {counts[what] / n:8.1f} per frame' if counts[what] else ''
            print(f'  {what:<26} {ns / n / 1e6:7.2f}{each}', file=out)
    cores = [th for th in threads if is_core(th)]
    if cores:
        split = sum((th.split(a, b) for th in cores), collections.Counter())
        landing = f', waiting for a landing {split["cpu_landing"] / n / 1e6:.2f}' if split['cpu_landing'] else ''
        print(f'guest cores: {len(cores)}, running guest code {split["guest_run"] / n / 1e6:.2f} ms per frame in all'
              f'{landing}', file=out)
    counts = collections.Counter(kind for th in threads for t, kind, _ in th.points if a <= t < b)
    print('points per frame: ' + ', '.join(f'{k} {v / n:.1f}' for k, v in sorted(counts.items())), file=out)


def columns(a, b, slot_ms):
    """[start, end) of every column of a row over the frame [a, b): `slot_ms` each, the last one shorter so
    that it ends with the frame."""
    if not slot_ms > 0:
        raise SystemExit(f'a column of {slot_ms:g} ms shows nothing: give a length above zero')
    slot = slot_ms * 1e6
    return [(a + i * slot, min(a + (i + 1) * slot, b)) for i in range(max(1, math.ceil((b - a) / slot)))]


def gantt(threads, index, slot_ms=1.0, out=sys.stdout):
    a, b = frame_at(threads, index)
    slots = columns(a, b, slot_ms)
    n = len(slots)
    print(f'frame {index}: {(b - a) / 1e6:.2f} ms, one character = {slot_ms:g} ms', file=out)
    print(f'{"ms":<12}|' + ''.join(f'{i * slot_ms:<10g}' if i % 10 == 0 else '' for i in range(n))[:n] + '|', file=out)
    runs = guest_runs(threads)
    submits = guest_submits(threads)
    for tid in sorted(runs):
        split = guest_split(runs[tid], a, b)
        if split['run'] < 2e5:
            continue
        row = ''
        for x0, x1 in slots:
            handed = sum(1 for t, who, _ in submits if x0 <= t < x1 and who == tid)
            if handed:
                row += '*' if handed > 9 else str(handed)
                continue
            part = guest_split(runs[tid], x0, x1)
            away = dominant({k: v for k, v in part.items() if k != 'run'})
            if part['run'] * 2 > x1 - x0:
                row += 'r'
            else:
                # Before a thread's first run in the window nothing is known of it.
                row += CALL_LETTER.get(away, OTHER_CALL_LETTER) if away else ' '
        print(f'{"guest " + str(tid):<12}|{row}| ran {split["run"] / 1e6:.1f} ms', file=out)
    stages = stage_threads(threads)
    letter = letters(sum((th.split(a, b) for th in stages), collections.Counter()))
    shown = collections.Counter()
    for th in stages:
        row = ''
        for x0, x1 in slots:
            part = th.split(x0, x1)
            what = dominant(part)
            row += letter.get(what, ' ')
            if what is not None:
                shown[what] += part[what]
        print(f'{th.role():<12}|{row}|', file=out)
    print('guest rows: r running, digit = submits handed over (* over 9), then what the thread is away after: '
          + ', '.join(f'{c} {name}' for name, c in CALLS.values()) + f', {OTHER_CALL_LETTER} another call', file=out)
    print('stage rows: ' + '  '.join(f'{letter[name]} {name}' for name, _ in shown.most_common()), file=out)


def guest_submits(threads):
    """(ns, guest thread, number) of every submit: a core writes the point while it serves the thread's call,
    and the number is the submit's place in the Front's queue."""
    out = []
    for th in threads:
        runs = sorted((start, tid) for start, _, kind, _, tid in th.spans if kind == 'guest_run')
        starts = [r[0] for r in runs]
        for t, kind, number in th.points:
            if kind == 'guest_submit':
                i = bisect.bisect_right(starts, t) - 1
                out.append((t, runs[i][1] if i >= 0 else None, number))
    return sorted(out, key=lambda entry: entry[0])


def cores(threads, index, slot_ms=1.0, out=sys.stdout):
    a, b = frame_at(threads, index)
    slots = columns(a, b, slot_ms)
    symbol = {}
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    print(f'frame {index}: {(b - a) / 1e6:.2f} ms, one character = {slot_ms:g} ms; first row: the guest thread that '
          'ran most, second row: tenths of the slot with guest code running', file=out)
    for th in sorted((th for th in threads if is_core(th)), key=Thread.role):
        runs = [(s, e, tid) for s, e, kind, _, tid in th.spans if kind == 'guest_run' and e > a and s < b]
        row = share = ''
        for x0, x1 in slots:
            slot = x1 - x0
            ran = collections.Counter()
            for s, e, tid in runs:
                if e > x0 and s < x1:
                    ran[tid] += min(e, x1) - max(s, x0)
            total = sum(ran.values())
            if total > slot * 0.05:
                tid = dominant(ran)
                symbol.setdefault(tid, alphabet[len(symbol) % len(alphabet)])
                row += symbol[tid]
            else:
                row += '.'
            share += str(min(9, int(total * 10 / slot)))
        print(f'{th.role():<12}|{row}|\n{"":<12}|{share}|', file=out)
    print('guest threads: ' + '  '.join(f'{c}={tid}' for tid, c in sorted(symbol.items(), key=lambda kv: kv[1])), file=out)


def handovers(threads, only=None, out=sys.stdout):
    """Every guest submit: who handed it over and when, when the Front took it from its queue, the operations
    it became, and when the Data stage and the stage that the Front waits for ended the batch with its last
    operation. A submit and its taking carry the same number, so the pairing is exact; the operations are those
    between the start of its commands and the next start of any, which adds to it what a channel that had
    been waiting emitted in between."""
    found = need_frames(threads)
    if only is not None:
        frame_at(threads, only)
    # The Front writes a taking and then the start of the submit's commands, in its own file and in that
    # order, so a submit's commands start at the first start after its taking and before the next taking.
    takes, starts, first_start = {}, [], {}
    for th in threads:
        untaken = None
        for t, kind, value in th.points:
            if kind == 'front_take':
                takes[value] = t
                untaken = value
            elif kind == 'front_submit':
                if untaken is not None:
                    first_start[untaken] = len(starts)
                    untaken = None
                starts.append(value)
    ends = {}
    for kind in ('data_batch_end', 'back_batch_end'):
        batches = sorted((t, v) for th in threads for t, k, v in th.points if k == kind)
        ends[kind] = ([v for _, v in batches], [t for t, _ in batches])

    def done(kind, seq, a):
        values, times = ends[kind]
        i = bisect.bisect_left(values, seq)
        return f'{(times[i] - a) / 1e6:.1f}' if i < len(times) else '?'

    print('ms after the present that opens the frame; "done" = the stage ended the batch with the last '
          'operation of the submit; ? = past the window, - = nothing to wait for', file=out)
    print('frame    len | handed  guest thread | front takes      ops | data done | back done', file=out)
    for index, (a, b) in enumerate(found):
        if only is not None and index != only:
            continue
        for t, who, number in guest_submits(threads):
            if not a <= t < b:
                continue
            taken = takes.get(number)
            front = ops = data = back = '?'
            if taken is not None:
                front = f'{(taken - a) / 1e6:.1f}'
                i = first_start.get(number)
                if i is not None and i + 1 < len(starts):
                    # A start's value is the last operation before it, so the next start's is this one's last.
                    ops = starts[i + 1] - starts[i]
                    data = back = '-'
                    if ops:
                        data = done('data_batch_end', starts[i + 1], a)
                        back = done('back_batch_end', starts[i + 1], a)
                elif i is None and number + 1 in takes:
                    ops, data, back = 0, '-', '-'
            print(f'{index:5d} {(b - a) / 1e6:6.1f} | {(t - a) / 1e6:6.1f} {str(who):>13} | {front:>11} {ops:>8} | '
                  f'{data:>9} | {back:>9}', file=out)


def gate(threads, out=sys.stdout):
    found = need_frames(threads)
    a, b, n = found[0][0], found[-1][1], len(found)
    mask = (1 << SLOW_NS_BITS) - 1
    for kind, title in (('gate_hold', 'holds'), ('gate_wait', 'waits')):
        by = collections.defaultdict(lambda: [0, 0])
        for th in threads:
            who = 'guest cores' if is_core(th) else th.role()
            for t, k, value in th.points:
                if k == kind and a <= t < b:
                    entry = by[(who, value >> SLOW_NS_BITS)]
                    entry[0] += 1
                    entry[1] += value & mask
        print(f'coherence gate, long {title}: thread, line of host_memory.rs that took the gate, per frame, '
              'ms per frame, mean us', file=out)
        for (who, line), (count, ns) in sorted(by.items(), key=lambda kv: -kv[1][1])[:24]:
            print(f'  {who:<14} {line:6d} {count / n:9.1f} {ns / n / 1e6:9.2f} {ns / count / 1e3:9.1f}', file=out)


# Sleeps by the time asked for, in ns: each class ends below its limit.
SLEEPS = ((1, 'yield'), (100_000, 'under 0.1 ms'), (1_000_000, 'under 1 ms'), (2_000_000, '1 to 2 ms'),
          (float('inf'), '2 ms or more'))


def guest(threads, out=sys.stdout):
    found = need_frames(threads)
    a, b, n = found[0][0], found[-1][1], len(found)
    runs = guest_runs(threads)
    print('guest threads, ms per frame: running, then away after each kind of call', file=out)
    for tid in sorted(runs, key=lambda tid: -guest_split(runs[tid], a, b)['run']):
        split = guest_split(runs[tid], a, b)
        if split['run'] < n * 5e4:
            continue
        rest = '  '.join(f'{k} {v / n / 1e6:.1f}' for k, v in sorted(split.items(), key=lambda kv: -kv[1])
                         if k != 'run' and v > n * 5e4)
        print(f'  {tid:5d}  run {split["run"] / n / 1e6:6.2f}  {rest}', file=out)
    # A sleep: the halt for call 0x0b, its argument right after it, and the thread's next run.
    asked = collections.defaultdict(lambda: [0, 0, 0])
    for th in threads:
        points = th.points
        for i, (t, kind, value) in enumerate(points[:-1]):
            if kind != 'guest_halt' or value & 0xffffffff != 0x0b or not a <= t < b:
                continue
            if points[i + 1][1] != 'guest_call_arg':
                continue
            ns = points[i + 1][2]
            ns = ns - (1 << 64) if ns >> 63 else ns
            mine = runs.get(value >> 32)
            j = bisect.bisect_right(mine.starts, t) if mine else 0
            if not mine or j >= len(mine):
                continue
            entry = asked[next(name for limit, name in SLEEPS if ns < limit)]
            entry[0] += 1
            entry[1] += max(ns, 0)
            entry[2] += mine[j][0] - t
    print('guest sleeps per frame, all threads: asked for, calls, ms asked, ms away', file=out)
    for _, bucket in SLEEPS:
        if bucket in asked:
            count, want, away = asked[bucket]
            print(f'  {bucket:<14} {count / n:8.1f} {want / n / 1e6:10.3f} {away / n / 1e6:10.3f}', file=out)


def number(text, kind, what):
    try:
        return kind(text)
    except ValueError:
        raise SystemExit(f'{what} has to be a number, not {text!r}') from None


def main(argv):
    if len(argv) < 3 or argv[2] not in ('summary', 'gantt', 'cores', 'handovers', 'gate', 'guest'):
        print(__doc__, file=sys.stderr)
        return 2
    command = argv[2]
    if command in ('gantt', 'cores') and len(argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        threads = load(argv[1])
    except (ValueError, OSError) as err:
        raise SystemExit(f'cannot read the trace: {err}') from err
    if command in ('gantt', 'cores'):
        slot_ms = number(argv[4], float, 'the length of a column in ms') if len(argv) > 4 else 1.0
        {'gantt': gantt, 'cores': cores}[command](threads, number(argv[3], int, 'the frame'), slot_ms)
    elif command == 'handovers':
        handovers(threads, number(argv[3], int, 'the frame') if len(argv) > 3 else None)
    else:
        {'summary': summary, 'gate': gate, 'guest': guest}[command](threads)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
