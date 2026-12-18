#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Vibeden contributors
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Visual Studio .diagsession (CPU Usage tool) -> compact JSON for performance diagnosis.

Pure Python 3, no dependencies. Reads the kernel ETL inside the package directly (sampled
profile, StackWalk, Image, Process, Thread, DbgID) and keeps only what a reader needs to
find where the CPU time of one process goes: threads, modules, hot functions with callers
and callees, pruned call trees and the seconds whose load deviates from the steady level.

Function names need the PDBs, which only exist on the machine that built the executable:
on Windows the script resolves them through dbghelp.dll, and only when the PDB carries the
GUID the trace recorded. Anywhere else, or with --no-symbols, frames stay module+0xRVA.
See README.md for what is dropped and what the numbers mean.
"""
import argparse, bisect, collections, json, os, struct, sys, time, uuid, zipfile

DBGID_GUID = uuid.UUID('b3e675d7-2554-4f18-830b-2762732560de')
KERNEL_MIN = 0xFFFF800000000000
INF = float('inf')

class Progress:
    """Status on stderr while a long step runs (parse, PDB loads, downloads), so the run does not look frozen.
    Two kinds of line: a step (which process, which phase, each finished download) stays on screen everywhere; on a
    console a transient line below it shows the percentage or the module being handled, rewritten in place at most
    ten times a second, cut to the console width so it never wraps (a wrapped line cannot be rewritten), and erased
    without leaving a blank line. In a pipe or a file only the steps are written. Off with --quiet."""
    def __init__(s, stream=None, enabled=True, cols=None):
        s.f = stream if stream is not None else sys.stderr
        s.on = enabled
        s.tty = enabled and bool(getattr(s.f, 'isatty', lambda: False)())
        s.last = 0.0; s.width = 0
        if cols is None and s.tty:
            try: cols = os.get_terminal_size(s.f.fileno()).columns
            except (OSError, ValueError, AttributeError): cols = 80
        s.cols = cols or 80
    def _clear(s):
        if s.width: s.f.write('\r' + ' '*s.width + '\r'); s.width = 0
    def _line(s, text):
        if s.tty: s._clear()
        s.f.write(text + '\n'); s.f.flush()
    def step(s, text):
        """A line that stays: always shown."""
        if s.on: s._line(text); s.last = time.monotonic()
    def update(s, text):
        """The transient line: only on a console, throttled."""
        if not s.tty: return
        now = time.monotonic()
        if now - s.last < 0.1: return
        s.last = now
        lim = max(s.cols - 1, 8)                   # the last column would wrap on some consoles
        if len(text) > lim: text = text[:lim-3] + '...'
        s.f.write('\r' + text + ' '*max(0, s.width - len(text))); s.f.flush(); s.width = len(text)
    def done(s, text=None):
        """Erases the transient line; text, if any, stays as a step."""
        if not s.on: return
        if text is not None: s._line(text)
        elif s.tty: s._clear(); s.f.flush()
    @staticmethod
    def size(n):
        return '%.1f MiB' % (n/1048576.0) if n >= 1048576 else '%d KiB' % (n//1024)

NO_PROGRESS = Progress(enabled=False)

def wstr(d, off, end):
    e = off
    while e + 1 < end and (d[e] or d[e+1]): e += 2
    return d[off:e].decode('utf-16-le', 'replace'), e + 2
def astr(d, off, end):
    e = d.find(b'\0', off, end)
    if e < 0: e = end
    return d[off:e].decode('latin-1'), e + 1

class Trace:
    def __init__(s):
        s.perf_freq = 10_000_000; s.ncpu = 0; s.interval_100ns = None
        # Ids and addresses are reused during a capture (a tid within seconds, also across processes), so processes,
        # threads and images are kept as raw events and turned into lifetimes by index(); lookups take a timestamp.
        s.proc_events = []    # (ts, type, pid, name, cmd)
        s.thread_events = []  # (ts, type, pid, tid, start, name)
        s.image_events = []   # (ts, type, pid, base, size, path)
        s.dbg_events = []     # (ts, pid, base, guid, age, pdb)
        s.lives = None        # tid -> ([birth ts...], [{tid, pid, name, start, t0}...])
        s.plives = None       # pid -> ([birth ts...], [{pid, name, cmd}...])
        s.images = None       # pid -> [{pid, base, size, path, t0, t1, pdb}...] sorted by base
        s.samples = []        # (ts, tid, ip, cpu)
        s.stacks = collections.defaultdict(list)   # (ts, tid) -> [chunk...], each leaf first; see stack()
        s.events_lost = 0; s.buffers_lost = 0; s.clock = 'qpc'
        s.counts = collections.Counter(); s.unknown = collections.Counter()
        s.t0 = None; s.t1 = None

    def parse(s, d, progress=NO_PROGRESS):
        BS = struct.unpack_from('<I', d, 0)[0]
        if BS < 0x1000 or BS & (BS-1): raise SystemExit('not an ETL file (buffer size %#x)' % BS)
        if len(d) % BS: s.counts['trailing_bytes'] += len(d) % BS
        nb = len(d)//BS
        for b in range(nb):
            if not b & 255: progress.update('reading the trace: %d%% (%s of %s)' % (100*b//max(nb, 1), Progress.size(b*BS), Progress.size(nb*BS)))
            base = b*BS
            end = struct.unpack_from('<I', d, base+0x30)[0]
            if end > BS: s.counts['bad_buffer'] += 1; continue
            cpu = d[base+0x28]
            off = 0x48
            while off + 8 <= end:
                p = base + off
                ht = d[p+2]
                size = struct.unpack_from('<H', d, p if ht in (10, 18, 19, 20) else p+4)[0]
                if size < 8 or off + size > end: s.counts['bad_buffer'] += 1; break
                if ht in (16, 17):      # PERFINFO: marker, size, hook, ts
                    size, hook = struct.unpack_from('<HH', d, p+4)
                    ts = struct.unpack_from('<q', d, p+8)[0]
                    s.event(hook, ts, d, p+16, p+size, cpu, None)
                elif ht in (1, 2):      # SYSTEM: + tid, pid, ts, ktime, utime
                    size, hook = struct.unpack_from('<HH', d, p+4)
                    ts = struct.unpack_from('<q', d, p+16)[0]
                    s.event(hook, ts, d, p+32, p+size, cpu, None)
                elif ht in (3, 4):      # COMPACT
                    size, hook = struct.unpack_from('<HH', d, p+4)
                    ts = struct.unpack_from('<q', d, p+16)[0]
                    s.event(hook, ts, d, p+24, p+size, cpu, None)
                elif ht == 20:          # FULL_HEADER64 (classic, with class GUID)
                    size = struct.unpack_from('<H', d, p)[0]
                    typ = d[p+4]
                    g = uuid.UUID(bytes_le=d[p+24:p+40])
                    if g == DBGID_GUID and typ in (36, 37):     # RSDS, on load and on rundown
                        s.dbgid(struct.unpack_from('<q', d, p+16)[0], d, p+48, p+size)
                    s.counts['classic'] += 1
                elif ht in (18, 19, 10):
                    size = struct.unpack_from('<H', d, p)[0]
                    s.counts['manifest'] += 1
                else:
                    s.counts['bad_buffer'] += 1; break
                off += (size + 7) & ~7

    def event(s, hook, ts, d, o, end, cpu, _):
        grp, typ = hook >> 8, hook & 0xff
        if hook == 0x0f2e:
            ip, tid, count = struct.unpack_from('<QIH', d, o)
            if count != 1: s.counts['sample_count_not_1'] += 1     # every sample is weighed as one interval
            s.samples.append((ts, tid, ip, cpu))
            if s.t0 is None or ts < s.t0: s.t0 = ts
            if s.t1 is None or ts > s.t1: s.t1 = ts
        elif hook == 0x1820:
            ets, pid, tid = struct.unpack_from('<QII', d, o)
            n = (end - o - 16)//8
            if n > 0: s.stacks[(ets, tid)].append(struct.unpack_from('<%dQ' % n, d, o+16))
        elif grp == 0x14 and typ in (2, 3, 4, 10):
            base, size, pid = struct.unpack_from('<QQI', d, o)
            name, _ = wstr(d, o+56, end)
            s.image_events.append((ts, typ, pid, base, size, name)); s.lives = None
        elif grp == 0x03 and typ in (1, 2, 3, 4):
            pid = struct.unpack_from('<I', d, o+8)[0]
            q = o + 36                       # user SID: 4 zero bytes, or TOKEN_USER (2 pointers) + SID
            if struct.unpack_from('<I', d, q)[0] == 0: q += 4
            else: q += 16; q += 8 + 4*d[q+1]
            try:
                name, q = astr(d, q, end); cmd, q = wstr(d, q, end)
            except Exception: name, cmd = '?', ''
            s.proc_events.append((ts, typ, pid, name, cmd)); s.lives = None
        elif grp == 0x05 and typ in (1, 2, 3, 4):
            pid, tid = struct.unpack_from('<II', d, o)
            start = struct.unpack_from('<Q', d, o+48)[0] if end - o >= 56 else 0
            name = wstr(d, o+72, end)[0] if end - o > 74 else ''
            s.thread_events.append((ts, typ, pid, tid, start, name)); s.lives = None
        elif hook == 0x0000:
            s.ncpu, ptr = struct.unpack_from('<I', d, o+12)[0], struct.unpack_from('<I', d, o+44)[0]
            if ptr != 8: raise SystemExit('only 64-bit traces are supported (pointer size %d)' % ptr)
            s.events_lost += struct.unpack_from('<I', d, o+48)[0]; s.buffers_lost += struct.unpack_from('<I', d, o+276)[0]
            clock = struct.unpack_from('<I', d, o+272)[0]      # 1 QPC, 2 system time, 3 CPU cycle counter
            if clock == 2: s.perf_freq = 10_000_000; s.clock = 'system time'
            elif clock == 3: s.perf_freq = struct.unpack_from('<I', d, o+52)[0]*1_000_000; s.clock = 'cpu cycles (nominal MHz)'
            else: s.perf_freq = struct.unpack_from('<q', d, o+256)[0] or s.perf_freq
        elif hook in (0x0f49, 0x0f4a):
            s.interval_100ns = struct.unpack_from('<I', d, o+4)[0]
        else:
            s.unknown[hook] += 1

    def index(s):
        """Lifetimes of threads, processes and images from the raw events.

        Start always opens a lifetime. The rundown at trace start, End and the rundown at trace end describe the one
        already open (that is where a thread name set after creation shows up) and open one only when the id is
        unknown or belongs to someone else, in which case the real birth was not seen and is counted."""
        tl = collections.defaultdict(list)
        for ts, typ, pid, tid, start, name in sorted(s.thread_events):
            lives = tl[tid]
            cur = lives[-1][1] if lives else None
            if cur is None or cur['pid'] != pid or typ == 1:
                if typ in (2, 4) and cur is not None: s.counts['thread_birth_unknown'] += 1
                cur = {'tid': tid, 'pid': pid, 'name': '', 'start': 0, 't0': ts}
                lives.append((ts, cur))
            if name: cur['name'] = name
            if start: cur['start'] = start
        s.lives = {tid: ([b for b, _ in v], [t for _, t in v]) for tid, v in tl.items()}

        pl = collections.defaultdict(list)
        for ts, typ, pid, name, cmd in sorted(s.proc_events):
            lives = pl[pid]
            cur = lives[-1][1] if lives else None
            if cur is None or cur['name'] != name or typ == 1:
                if typ in (2, 4) and cur is not None: s.counts['process_birth_unknown'] += 1
                cur = {'pid': pid, 'name': name, 'cmd': cmd}
                lives.append((ts, cur))
            if cmd: cur['cmd'] = cmd
        s.plives = {pid: ([b for b, _ in v], [t for _, t in v]) for pid, v in pl.items()}

        # Images: Load (10) and Unload (2) carry the time; the rundowns (3 at trace start, 4 at trace end) say the
        # image was there, loaded at an unknown earlier time.
        im = collections.defaultdict(list); opened = {}; closed_at = {}
        for ts, typ, pid, base, size, path in sorted(s.image_events):
            k = (pid, base); cur = opened.get(k)
            if typ == 2:
                if cur is None:
                    cur = {'pid': pid, 'base': base, 'size': size, 'path': path, 't0': closed_at.get(k, -INF), 't1': ts, 'pdb': None}
                    im[pid].append(cur)
                else: cur['t1'] = ts; del opened[k]
                closed_at[k] = ts
                continue
            if cur is not None and typ != 10 and cur['path'] == path and cur['size'] == size: continue
            t0 = ts if typ == 10 else closed_at.get(k, -INF)
            if cur is not None:             # replaced without an Unload event: the switch time is this event's
                cur['t1'] = ts; t0 = ts; closed_at[k] = ts
                if typ != 10: s.counts['image_birth_unknown'] += 1
            cur = {'pid': pid, 'base': base, 'size': size, 'path': path, 't0': t0, 't1': INF, 'pdb': None}
            im[pid].append(cur); opened[k] = cur
        s.images = {pid: sorted(v, key=lambda l: (l['base'], l['t0'])) for pid, v in im.items()}
        by_base = collections.defaultdict(list)
        for v in s.images.values():
            for l in v: by_base[(l['pid'], l['base'])].append(l)
        for ts, pid, base, guid, age, pdb in sorted(s.dbg_events):
            l = pick_life(by_base.get((pid, base), ()), ts)
            if l is None: s.counts['debug_record_without_image'] += 1
            else: l['pdb'] = (guid, age, pdb)

    def proc_at(s, pid, ts):
        """The process that owned this pid at ts (None if the trace never describes the pid)."""
        if s.lives is None: s.index()
        e = s.plives.get(pid)
        if not e: return None
        return e[1][max(bisect.bisect_right(e[0], ts) - 1, 0)]

    def thread_at(s, tid, ts):
        """The thread that owned this tid at ts (None if the trace never describes the tid)."""
        if s.lives is None: s.index()
        e = s.lives.get(tid)
        if not e: return None
        return e[1][max(bisect.bisect_right(e[0], ts) - 1, 0)]

    def stack(s, ts, tid):
        """Joined stack of a sample, leaf first. The kernel half and the user half are separate events and the file
        does not always keep them in that order."""
        chunks = s.stacks.get((ts, tid))
        if not chunks: return None
        if len(chunks) == 1: return chunks[0]
        return [a for c in sorted(chunks, key=lambda c: c[0] < KERNEL_MIN) for a in c]

    def dbgid(s, ts, d, o, end):
        base, pid = struct.unpack_from('<QI', d, o)
        g = uuid.UUID(bytes_le=d[o+12:o+28]); age = struct.unpack_from('<I', d, o+28)[0]
        s.dbg_events.append((ts, pid, base, str(g), age, astr(d, o+32, end)[0])); s.lives = None

def pick_life(cands, ts):
    """Among lifetimes sorted by start, the one alive at ts; else the last one started before ts; else the first.
    The fallbacks keep a frame named when its event sits just outside the lifetime the trace recorded."""
    best = None
    for l in cands:
        if l['t0'] <= ts:
            if ts < l['t1']: return l
            best = l
    return best if best is not None else (cands[0] if cands else None)

def alive_life(cands, ts):
    """Among lifetimes sorted by start, the one alive at ts, or None. Unlike pick_life there is no fallback: before the
    load, after the unload and in the gap between two loads nothing is mapped there, and a frame must not be given to
    an image that was not (README: images are resolved at the sample's time)."""
    for l in cands:
        if l['t0'] <= ts < l['t1']: return l
    return None

NO_MODULE = '[no-module]'      # code outside every loaded image: the JIT
KERNEL_UNKNOWN = '[kernel?]'

def frame_module(f):
    """Module part of a frame name, for both 'mod+0xRVA' and 'mod!Function'."""
    i = f.find('!')
    return f[:i] if i >= 0 else f.split('+0x')[0]

class Resolver:
    """(address, time) -> frame name for one process, plus the kernel images (pid 0).

    symbolize(image, rva) returns a function name or None; None keeps module+0xRVA.
    """
    def __init__(s, tr, pid, symbolize=None):
        if tr.lives is None: tr.index()
        s.tabs = []; s.symbolize = symbolize
        for p in (pid, 0):
            lives = tr.images.get(p, [])
            # Address ranges that two lifetimes share (an image unloaded and another mapped there) need the time.
            reach = 0; shared = 0
            for l in lives:
                if l['base'] < reach: shared += 1
                reach = max(reach, l['base'] + l['size'])
            s.tabs.append(([l['base'] for l in lives], lives, shared, max([l['size'] for l in lives] or [0])))
        s.shared = s.tabs[0][2] + s.tabs[1][2]
        s.cache = {}; s.cands = {}
        s.span = (tr.t0 if tr.t0 is not None else 0, tr.t1 if tr.t1 is not None else 0)
    def images(s):
        """Images of the process and of the kernel, the ones mapped for most of the capture first."""
        lo, hi = s.span
        return sorted(s.tabs[0][1] + s.tabs[1][1], key=lambda l: max(l['t0'], lo) - min(l['t1'], hi))
    def mod(s, a, ts):
        bases, lives, shared, maxsize = s.tabs[1] if a >= KERNEL_MIN else s.tabs[0]
        i = bisect.bisect_right(bases, a) - 1
        if not shared:
            l = lives[i] if i >= 0 and a < bases[i] + lives[i]['size'] else None
            return l if l is not None and l['t0'] <= ts < l['t1'] else None
        c = s.cands.get(a)
        if c is None:
            c = []
            while i >= 0 and a - bases[i] < maxsize:
                if a < bases[i] + lives[i]['size']: c.append(lives[i])
                i -= 1
            c.sort(key=lambda l: l['t0']); s.cands[a] = c
        return alive_life(c, ts)
    def frame(s, a, ts, grain):
        l = s.mod(a, ts)
        k = (a, id(l))              # the same address names different images at different times, or none
        r = s.cache.get(k)
        if r is None:
            if l is None:
                r = KERNEL_UNKNOWN if a >= KERNEL_MIN else NO_MODULE
            else:
                m = l['path'].rsplit('\\', 1)[-1]; rva = a - l['base']
                name = s.symbolize(l, rva) if s.symbolize else None
                r = '%s!%s' % (m, name) if name else '%s+0x%x' % (m, rva & ~(grain-1))
            s.cache[k] = r
        return r

def load_summary(names, timeline, ttl, nsec, ms, tol):
    """Steady level plus only the seconds that deviate from it; the full series is dropped."""
    series = [timeline.get(i, 0) for i in range(nsec)]
    full = series[:-1] if nsec > 1 else series          # last bucket is a partial second
    med = sorted(full)[len(full)//2]
    cores = lambda n: round(n*ms/1000, 2)
    med_t = {}
    for tid in {t for c in ttl.values() for t in c}:
        v = sorted(ttl[i].get(tid, 0) for i in range(len(full))); med_t[tid] = v[len(v)//2]
    out = {'steady_cores_busy': cores(med), 'min_cores_busy': cores(min(full)), 'max_cores_busy': cores(max(full)),
           'deviation_threshold_pct': tol, 'deviations': []}
    i = 0
    while i < len(full):
        dev = lambda j: 100.0*(full[j]-med)/med if med else 0
        if abs(dev(i)) < tol: i += 1; continue
        j = i
        while j + 1 < len(full) and abs(dev(j+1)) >= tol and (dev(j+1) > 0) == (dev(i) > 0): j += 1
        n = j - i + 1
        delta = collections.Counter()
        for k in range(i, j+1):
            for tid in med_t: delta[tid] += ttl[k].get(tid, 0) - med_t[tid]
        who = sorted(delta.items(), key=lambda kv: (-abs(kv[1]), names[kv[0]]['tid']))[:4]
        out['deviations'].append({'from_s': i, 'to_s': j+1, 'cores_busy': cores(sum(full[i:j+1])/n),
            'vs_steady_pct': round(100.0*(sum(full[i:j+1])/n-med)/med, 1),
            'threads': [{'tid': names[t]['tid'], 'name': names[t]['name'], 'delta_cores': cores(d/n)} for t, d in who if d]})
        i = j + 1
    return out

# Never the profiled program: the idle loop and the kernel's own process.
SYSTEM_PIDS = (0, 4)

def build(tr, target, top, min_pct, max_depth, grain, per_thread, tol, symbolizer=None, window=(None, None),
          progress=NO_PROGRESS):
    """target: substring of the process name, or None for the process with the most samples (any program)."""
    if tr.lives is None: tr.index()
    procs = [p for v in tr.plives.values() for p in v[1]]
    if target is None: match = [p for p in procs if p['pid'] not in SYSTEM_PIDS]
    elif target.isdigit(): match = [p for p in procs if p['pid'] == int(target)]
    else: match = [p for p in procs if target.lower() in p['name'].lower()]
    if not match: raise SystemExit('process %r not found; have: %s' % (target, sorted({p['name'] for p in procs})))
    by_proc = collections.Counter(); owner = []       # per sample: (thread, process) alive at that time
    ns = len(tr.samples)
    for i, (ts, tid, ip, cpu) in enumerate(tr.samples):
        if not i & 0xffff: progress.update('assigning samples to threads: %d%%' % (100*i//ns))
        th = tr.thread_at(tid, ts)
        pr = tr.proc_at(th['pid'], ts) if th else None
        owner.append((th, pr)); by_proc[id(pr)] += 1
    if tr.t0 is None: raise SystemExit('no CPU samples in the trace (was the CPU Usage tool enabled?)')
    # Ties by pid, so the same capture always picks the same process.
    proc = max(match, key=lambda p: (by_proc[id(p)], -p['pid']))
    pid = proc['pid']
    chosen = ('the process with the most samples (no --process given)' if target is None
              else '--process %r' % target + (' (%d processes matched; the one with the most samples)' % len(match) if len(match) > 1 else ''))
    progress.step('process: %s, pid %d, %d samples; chosen as %s' % (proc['name'], pid, by_proc[id(proc)], chosen))
    rs = Resolver(tr, pid, symbolizer.name if symbolizer else None)
    sym_report = {}
    if symbolizer:
        # Only the images some frame of this process lands in: a process maps hundreds, and a missing PDB may be
        # fetched from the network.
        used = set(); seen = set()
        for i, ((ts, tid, ip, cpu), (th, pr)) in enumerate(zip(tr.samples, owner)):
            if not i & 0xffff: progress.update('finding the modules the samples land in: %d%%' % (100*i//ns))
            if pr is not proc: continue
            for a in tr.stack(ts, tid) or (ip,):
                if not rs.shared:
                    if a in seen: continue
                    seen.add(a)
                l = rs.mod(a, ts)
                if l is not None: used.add(id(l))
        if hasattr(symbolizer, 'devmap'):
            learn_devices(symbolizer.devmap, proc['cmd'], [l['path'] for l in tr.images.get(pid, [])])
        sym_report = symbolizer.load([l for l in rs.images() if id(l) in used], progress)
    dur = max((tr.t1 - tr.t0)/tr.perf_freq, 1e-9)
    ms = (tr.interval_100ns or 10000)/10000.0
    w0 = window[0] or 0.0; w1 = dur if window[1] is None else min(window[1], dur)
    if w1 <= w0: raise SystemExit('empty window: --from-s %s --to-s %s in a %.1f s capture' % (w0, w1, dur))
    wdur = w1 - w0

    def newnode(): return {'n': 0, 'self': 0, 'c': {}}
    root = newnode(); troots = collections.defaultdict(newnode)
    self_c = collections.Counter(); incl_c = collections.Counter()
    mod_self = collections.Counter(); mod_incl = collections.Counter()
    callers = collections.defaultdict(collections.Counter); callees = collections.defaultdict(collections.Counter)
    tstat = collections.defaultdict(lambda: {'n': 0, 'nostack': 0, 'self': collections.Counter()})
    info = {}                      # id(thread) -> thread; a reused tid is two threads
    timeline = collections.Counter(); nostack = 0; total = 0; ttl = collections.defaultdict(collections.Counter)
    progress.step('resolving frames' + (' (names through dbghelp)' if symbolizer else ''))
    for i, ((ts, tid, ip, cpu), (th, pr)) in enumerate(zip(tr.samples, owner)):
        if not i & 0x3fff: progress.update('resolving frames: %d%%' % (100*i//ns))
        if pr is not proc: continue
        k = id(th); info[k] = th
        t = (ts - tr.t0)/tr.perf_freq
        sec = int(t)
        timeline[sec] += 1; ttl[sec][k] += 1        # load_over_time always covers the whole capture
        if t < w0 or (t >= w1 and w1 < dur): continue   # [from, to); the capture end is inclusive
        total += 1
        st = tr.stack(ts, tid)
        if not st: st = [ip]; nostack += 1; tstat[k]['nostack'] += 1
        frames = []
        for a in st:                       # leaf first
            f = rs.frame(a, ts, grain)
            # A run of JIT addresses is one frame; real functions keep their recursion.
            if frames and frames[-1] == f and f in (NO_MODULE, KERNEL_UNKNOWN): continue
            frames.append(f)
        leaf = frames[0]
        self_c[leaf] += 1; mod_self[frame_module(leaf)] += 1
        for f in set(frames): incl_c[f] += 1
        for m in {frame_module(f) for f in frames}: mod_incl[m] += 1
        for a, b in {(frames[i], frames[i+1]) for i in range(len(frames)-1)}:   # once per sample
            if a != b: callers[a][b] += 1; callees[b][a] += 1
        ti = tstat[k]; ti['n'] += 1; ti['self'][leaf] += 1
        for r in ((root, troots[k]) if per_thread else (root,)):
            node = r; node['n'] += 1
            for f in reversed(frames):
                node = node['c'].setdefault(f, newnode()); node['n'] += 1
            node['self'] += 1

    def pct(n, t=total): return round(100.0*n/t, 2) if t else 0
    def prune(node, t, depth):
        out = []
        for f, c in sorted(node['c'].items(), key=lambda kv: (-kv[1]['n'], kv[0])):
            if 100.0*c['n']/t < min_pct: break      # sorted: the rest is smaller
            e = {'f': f, 'incl_pct': pct(c['n'], t), 'self_pct': pct(c['self'], t)}
            if depth < max_depth:
                ch = prune(c, t, depth+1)
                if ch: e['children'] = ch
            out.append(e)
        return out
    def ranked(cnt, n): return sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:n]     # ties by name: same output every run
    def toplist(cnt, n=top, t=total): return [{'f': f, 'pct': pct(v, t), 'samples': v} for f, v in ranked(cnt, n)]

    hot = [f for f, _ in ranked(self_c, top)]
    threads = []
    for k, ti in sorted(tstat.items(), key=lambda kv: (-kv[1]['n'], info[kv[0]]['tid'])):
        th = info[k]
        e = {'tid': th['tid'], 'name': th['name'], 'start': rs.frame(th['start'], th['t0'], grain) if th['start'] else None,
             'samples': ti['n'], 'cpu_ms': round(ti['n']*ms, 1), 'pct_of_process': pct(ti['n']),
             'core_util_pct': round(100.0*ti['n']*ms/1000/wdur, 1), 'no_stack': ti['nostack'],
             'top_self': toplist(ti['self'], 10, ti['n'])}
        if per_thread and total and 100.0*ti['n']/total >= 1.0: e['tree'] = prune(troots[k], ti['n'], 1)
        threads.append(e)
    rel = lambda t: None if t in (INF, -INF) else round((t - tr.t0)/tr.perf_freq, 3)
    mods = {}
    for l in tr.images.get(pid, []):
        m = l['path'].rsplit('\\', 1)[-1]
        if not mod_incl.get(m): continue
        g = l['pdb']
        e = {'path': l['path'], 'base': hex(l['base']), 'size': l['size'], 'pdb': g and {'guid': g[0], 'age': g[1], 'name': g[2]},
             'symbols': sym_report.get(id(l), 'not attempted')}
        # Times only when the trace saw the load or the unload; an image mapped more than once is a list.
        if rel(l['t0']) is not None: e['loaded_s'] = rel(l['t0'])
        if rel(l['t1']) is not None: e['unloaded_s'] = rel(l['t1'])
        if m in mods: mods[m] = (mods[m] if isinstance(mods[m], list) else [mods[m]]) + [e]
        else: mods[m] = e
    reused = {'thread_ids': sum(len(v[1]) > 1 for v in tr.lives.values()),
              'process_ids': sum(len(v[1]) > 1 for v in tr.plives.values()),
              'image_address_ranges_in_this_process': rs.shared}
    known = {id(p): p for p in procs}
    other = [{'name': known[k]['name'] if k in known else '?', 'pid': known[k]['pid'] if k in known else -1, 'samples': n}
             for k, n in sorted(by_proc.items(), key=lambda kv: (-kv[1], known[kv[0]]['pid'] if kv[0] in known else -1))[:9] if k != id(proc)][:8]
    warnings = []
    if tr.counts.get('bad_buffer'): warnings.append('%d corrupt or unknown buffer(s): events after the bad point of each were dropped' % tr.counts['bad_buffer'])
    if tr.counts.get('trailing_bytes'): warnings.append('%d trailing bytes after the last whole buffer were ignored' % tr.counts['trailing_bytes'])
    if tr.events_lost or tr.buffers_lost: warnings.append('the trace lost %d event(s) and %d buffer(s) while recording' % (tr.events_lost, tr.buffers_lost))
    if tr.interval_100ns is None: warnings.append('no sampling interval event in the trace: 1 ms assumed')
    if tr.clock != 'qpc': warnings.append('timestamps use %s, not the performance counter: durations are approximate' % tr.clock)
    if tr.counts.get('sample_count_not_1'): warnings.append('%d sample(s) carry a count other than 1 and were weighed as 1' % tr.counts['sample_count_not_1'])
    if total and nostack*5 > total: warnings.append('%d of %d samples have no stack: call trees and inclusive numbers are incomplete' % (nostack, total))
    if not total: warnings.append('the process has no samples inside the window')
    return {
        'meta': {'tool': 'diagsession-json', 'process': proc['name'], 'pid': pid, 'cmd': proc['cmd'], 'process_chosen_as': chosen,
                 'duration_s': round(dur, 3), 'window_s': [round(w0, 3), round(w1, 3)], 'cpus': tr.ncpu, 'sample_interval_ms': ms,
                 'samples_all_processes': len(tr.samples), 'samples_process': total, 'samples_without_stack': nostack,
                 'process_cpu_ms': round(total*ms, 1), 'avg_cores_busy': round(total*ms/1000/wdur, 2),
                 'symbols': symbolizer.status if symbolizer else 'off: frames are module+0xRVA',
                 'frame_grain_bytes': grain, 'tree_min_pct': min_pct, 'warnings': warnings,
                 'reused_during_capture': reused,
                 'notes': ['frames: module!Function when the PDB matched, else module+0xRVA',
                           '[no-module] = code outside every loaded image (the JIT); a stack walk that reaches it '
                           'usually stops there, so such stacks are rooted at [no-module] and lose their callers',
                           'pct = share of this process\'s samples inside window_s; 1 sample = sample_interval_ms of CPU',
                           'sampled CPU only: time blocked or waiting on a lock is not in this data',
                           'an inlined function is charged to the function it was inlined into',
                           'load_over_time covers the whole capture, not only window_s',
                           'ids and addresses reused during the capture (reused_during_capture) are resolved by '
                           'the time of each sample: threads[] may list one tid twice']},
        'other_processes': other,
        'load_over_time': load_summary(info, timeline, ttl, int(dur)+1, ms, tol),
        'modules': {'self': toplist(mod_self), 'inclusive': toplist(mod_incl), 'info': mods},
        'threads': threads,
        'top_self': toplist(self_c), 'top_inclusive': toplist(incl_c),
        'hot_functions': [{'f': f, 'self_pct': pct(self_c[f]), 'incl_pct': pct(incl_c[f]),
                           'callers': toplist(callers[f], 8, incl_c[f]), 'callees': toplist(callees[f], 8, incl_c[f])} for f in hot],
        'call_tree': prune(root, total, 1),
    }

class DbgHelpSymbolizer:
    """Function names through dbghelp.dll (Windows). A PDB is used only when its GUID and Age are the
    ones the trace recorded for that image (the RSDS record has both), so a rebuild after the capture, or an
    incremental link that kept the GUID, cannot mislabel frames."""
    def __init__(s, extra_dirs=(), caches=(), server=None, scan_dirs=()):
        import ctypes
        from ctypes import wintypes as w
        s.ct = ctypes; s.dirs = list(extra_dirs); s.loaded = set(); s.status = 'dbghelp'
        s.caches = list(caches); s.server = server; s.downloaded = 0; s.unreachable = None
        s.scan_dirs = list(scan_dirs); s.devmap = dos_devices(ctypes); s.listing = {}
        s.h = w.HANDLE(0x5D1A6)                      # any unique value: no live process is attached
        dh = s.dh = ctypes.WinDLL('dbghelp.dll', use_last_error=True)
        class SYMBOL_INFOW(ctypes.Structure):
            _fields_ = [('SizeOfStruct', w.ULONG), ('TypeIndex', w.ULONG), ('Reserved', ctypes.c_ulonglong*2),
                        ('Index', w.ULONG), ('Size', w.ULONG), ('ModBase', ctypes.c_ulonglong), ('Flags', w.ULONG),
                        ('Value', ctypes.c_ulonglong), ('Address', ctypes.c_ulonglong), ('Register', w.ULONG),
                        ('Scope', w.ULONG), ('Tag', w.ULONG), ('NameLen', w.ULONG), ('MaxNameLen', w.ULONG),
                        ('Name', ctypes.c_wchar*1024)]
        class GUID(ctypes.Structure):
            _fields_ = [('b', ctypes.c_ubyte*16)]
        class IMAGEHLP_MODULEW64(ctypes.Structure):
            _fields_ = [('SizeOfStruct', w.DWORD), ('BaseOfImage', ctypes.c_ulonglong), ('ImageSize', w.DWORD),
                        ('TimeDateStamp', w.DWORD), ('CheckSum', w.DWORD), ('NumSyms', w.DWORD), ('SymType', w.DWORD),
                        ('ModuleName', ctypes.c_wchar*32), ('ImageName', ctypes.c_wchar*256),
                        ('LoadedImageName', ctypes.c_wchar*256), ('LoadedPdbName', ctypes.c_wchar*256),
                        ('CVSig', w.DWORD), ('CVData', ctypes.c_wchar*780), ('PdbSig', w.DWORD), ('PdbSig70', GUID),
                        ('PdbAge', w.DWORD), ('PdbUnmatched', w.BOOL), ('DbgUnmatched', w.BOOL), ('LineNumbers', w.BOOL),
                        ('GlobalSymbols', w.BOOL), ('TypeInfo', w.BOOL), ('SourceIndexed', w.BOOL), ('Publics', w.BOOL),
                        ('MachineType', w.DWORD), ('Reserved', w.DWORD)]
        s.SYMBOL_INFOW, s.MODINFO = SYMBOL_INFOW, IMAGEHLP_MODULEW64
        dh.SymSetOptions.argtypes = [w.DWORD]; dh.SymSetOptions.restype = w.DWORD
        dh.SymInitializeW.argtypes = [w.HANDLE, w.LPCWSTR, w.BOOL]; dh.SymInitializeW.restype = w.BOOL
        dh.SymLoadModuleExW.argtypes = [w.HANDLE, w.HANDLE, w.LPCWSTR, w.LPCWSTR, ctypes.c_ulonglong, w.DWORD,
                                        ctypes.c_void_p, w.DWORD]
        dh.SymLoadModuleExW.restype = ctypes.c_ulonglong
        dh.SymUnloadModule64.argtypes = [w.HANDLE, ctypes.c_ulonglong]; dh.SymUnloadModule64.restype = w.BOOL
        dh.SymGetModuleInfoW64.argtypes = [w.HANDLE, ctypes.c_ulonglong, ctypes.POINTER(IMAGEHLP_MODULEW64)]
        dh.SymGetModuleInfoW64.restype = w.BOOL
        dh.SymFromAddrW.argtypes = [w.HANDLE, ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_ulonglong),
                                    ctypes.POINTER(SYMBOL_INFOW)]
        dh.SymFromAddrW.restype = w.BOOL
        dh.SymSetOptions(0x2 | 0x200)               # SYMOPT_UNDNAME | SYMOPT_FAIL_CRITICAL_ERRORS
        if not dh.SymInitializeW(s.h, None, False):
            raise OSError('SymInitializeW failed: %d' % ctypes.get_last_error())

    def _open(s, pdb, base, size):
        """Loads a PDB at the image base; returns (GUID as text, Age) of the PDB dbghelp opened (None if unreadable)."""
        if not s.dh.SymLoadModuleExW(s.h, None, pdb, None, base, size & 0xFFFFFFFF, None, 0):
            raise OSError('error %d' % s.ct.get_last_error())
        mi = s.MODINFO(); mi.SizeOfStruct = s.ct.sizeof(mi)
        if not s.dh.SymGetModuleInfoW64(s.h, base, mi): return None
        return str(uuid.UUID(bytes_le=bytes(mi.PdbSig70.b))), int(mi.PdbAge)

    def _close(s, base): s.dh.SymUnloadModule64(s.h, base)

    def _lookup(s, addr):
        si = s.SYMBOL_INFOW(); si.SizeOfStruct = 88; si.MaxNameLen = 1023    # 88 = sizeof with Name[1]
        disp = s.ct.c_ulonglong(0)
        if not s.dh.SymFromAddrW(s.h, addr, s.ct.byref(disp), s.ct.byref(si)): return None
        # dbghelp answers with the nearest symbol below the address. When that symbol has a size and the address is
        # past its end, the code has no symbol of its own and the name would be wrong.
        if si.Size and disp.value >= si.Size: return None
        return si.Name or None

    def candidates(s, name, guid=None, age=0):
        """Every existing file that could be this PDB: the recorded path, the symbol folders, then the symbol
        server caches, where a PDB sits under <name>\\<GUID><age>\\ (Visual Studio adds a stripped\\ level)."""
        base = name.replace('/', '\\').rsplit('\\', 1)[-1]
        cands = ([name] if os.path.isabs(name) else []) + [os.path.join(d, base) for d in s.dirs]
        if guid:
            for c in s.caches:
                for key in dict.fromkeys((symbol_key(guid, age), symbol_key(guid, age).lower())):
                    cands += [os.path.join(c, base, key, base), os.path.join(c, base, key, 'stripped', base)]
        seen = set(); out = []
        for c in cands:
            k = os.path.normcase(os.path.abspath(c))
            if k not in seen and os.path.isfile(c): seen.add(k); out.append(c)
        return out

    def pdbs_in(s, d):
        """Every .pdb under a folder the user named (--symbol-path), whatever its name; read once per run."""
        if d not in s.listing:
            found = []
            for root, subs, files in os.walk(d):
                subs.sort()
                found += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith('.pdb')]
            s.listing[d] = found
        return s.listing[d]

    def others(s, image, name):
        """PDBs the name lookup does not reach, for a program built elsewhere (a release of another emulator):
        beside the executable, under the name it recorded or its own stem, then any .pdb in the --symbol-path
        folders, renamed or in a subfolder of an unpacked archive. The GUID check still decides; this only widens
        what is offered to it."""
        base = name.replace('/', '\\').rsplit('\\', 1)[-1]
        out = []
        local = dos_path(image['path'], s.devmap)
        if local:
            local = local.replace('\\', os.sep)        # a no-op on Windows; lets the test run elsewhere
            d, exe = os.path.split(local)
            out += [os.path.join(d, base), os.path.join(d, os.path.splitext(exe)[0] + '.pdb')]
        for d in s.scan_dirs: out += s.pdbs_in(d)
        return out

    def fetch(s, name, guid, age, progress=NO_PROGRESS):
        """Downloads one PDB from the symbol server into the first cache. Returns (path, None), or (None, why);
        why is None when downloading is off."""
        import urllib.request, urllib.error
        if not s.server or not s.caches: return None, None
        base = name.replace('/', '\\').rsplit('\\', 1)[-1]; key = symbol_key(guid, age)
        if not base or base != os.path.basename(base) or base in ('.', '..'): return None, 'symbol server: unusable pdb name %r' % name
        # A PDB whose recorded folder exists here was built on this machine: no server has it, and its name is
        # nobody else's business.
        if os.path.isabs(name) and os.path.isdir(os.path.dirname(name)): return None, 'symbol server: not asked, the PDB was built on this machine'
        dst = os.path.join(s.caches[0], base, key, base)
        if os.path.exists(dst): return None, 'symbol server: not asked, %s is already there' % dst
        url = '%s/%s/%s/%s' % (s.server.rstrip('/'), urllib.request.quote(base), key, urllib.request.quote(base))
        progress.last = 0; progress.update('downloading %s from the symbol server' % base)
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Microsoft-Symbol-Server/10.0.0.0'})
            with urllib.request.urlopen(req, timeout=30) as r:
                total = int(r.headers.get('Content-Length') or 0); parts = []; got = 0
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk: break
                    parts.append(chunk); got += len(chunk)
                    progress.update('downloading %s: %s%s' % (base, Progress.size(got), ' of %s (%d%%)' % (
                        Progress.size(total), 100*got//total) if total else ''))
                data = b''.join(parts)
        except urllib.error.HTTPError as e:
            progress.done(); return None, 'symbol server: does not have it (%s)' % e.code
        except (urllib.error.URLError, OSError) as e:
            # No answer at all: do not wait once per module.
            s.unreachable = 'symbol server: unreachable (%s), not asked again in this run' % getattr(e, 'reason', e)
            s.server = None
            progress.done(); return None, s.unreachable
        if data[:27] != b'Microsoft C/C++ MSF 7.00\r\n\x1a':
            progress.done(); return None, 'symbol server: answered with something that is not a PDB'
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + '.part'
        with open(tmp, 'wb') as f: f.write(data)
        os.replace(tmp, dst); s.downloaded += 1
        progress.done('downloaded %s (%s)' % (base, Progress.size(len(data))))
        return dst, None

    def load(s, images, progress=NO_PROGRESS):
        """Loads the PDB of every image that has one on disk; returns id(image) -> outcome text."""
        rep = {}; taken = []
        progress.step('symbols: looking for the PDBs of %d module(s)' % len(images))
        for n, l in enumerate(images):     # in the order given: on a shared address range the first one wins
            dbg = l['pdb']; base, size = l['base'], l['size']
            if not dbg: rep[id(l)] = 'no debug record in the trace'; continue
            mod = l['path'].rsplit('\\', 1)[-1]
            progress.update('symbols [%d/%d]: %s' % (n+1, len(images), mod))
            cands = s.candidates(dbg[2], dbg[0], dbg[1])
            offered = {os.path.normcase(os.path.abspath(c)) for c in cands}
            # dbghelp holds one module per address range, and two images can use the same range at different times.
            clash = next((o for o in taken if base < o['base'] + o['size'] and o['base'] < base + size), None)
            if clash:
                rep[id(l)] = 'not loaded: its address range was also used by %s, whose PDB is loaded' % clash['path']; continue
            why = []; fetched = False; widened = False
            while True:
                if not cands and not widened:       # nothing by the recorded name fits: other names, other folders
                    widened = True
                    for c in s.others(l, dbg[2]):
                        k = os.path.normcase(os.path.abspath(c))
                        if k not in offered and os.path.isfile(c): offered.add(k); cands.append(c)
                if not cands and not fetched:       # nothing local fits: ask the symbol server once
                    fetched = True
                    got, note = s.fetch(dbg[2], dbg[0], dbg[1], progress)
                    if got: cands = [got]
                    elif note: why.append(note)
                if not cands: break
                pdb = cands.pop(0)
                try: sz = os.path.getsize(pdb)
                except OSError: sz = 0
                progress.update('symbols [%d/%d]: %s, loading %s (%s)' % (n+1, len(images), mod, os.path.basename(pdb), Progress.size(sz)))
                try: got = s._open(pdb, base, size)
                except OSError as e: why.append('%s: dbghelp could not load it (%s)' % (pdb, e)); continue
                if got is not None and tuple(got) == (dbg[0], dbg[1]):
                    s.loaded.add(id(l)); taken.append(l); rep[id(l)] = 'ok: ' + pdb; break
                # A stale copy, a rebuild after the capture or another increment of the same PDB (same GUID, other
                # Age): its names would be wrong, so it is not used and the next candidate is tried.
                s._close(base)
                why.append('%s: guid %s age %s' % (pdb, got[0], got[1]) if got else '%s: identity unreadable' % pdb)
            if id(l) not in rep:
                tried = [w for w in why if not w.startswith('symbol server: ')]
                rep[id(l)] = ('no pdb matches the trace (guid %s age %s); tried %s' % (dbg[0], dbg[1], '; '.join(why)) if tried
                              else 'pdb not found: ' + '; '.join([dbg[2]] + why))
        s.status = 'dbghelp: %d module(s) with a matching PDB%s%s; see modules.info[].symbols' % (
            len(s.loaded), ', %d downloaded' % s.downloaded if s.downloaded else '', '; ' + s.unreachable if s.unreachable else '')
        progress.done('symbols: %d of %d module(s) with a matching PDB' % (len(s.loaded), len(images)))
        return rep

    def name(s, image, rva):
        if id(image) not in s.loaded: return None
        return s._lookup(image['base'] + rva)

# Build outputs of this checkout, tried last. The executable normally records the path of its own PDB, so they only
# matter when the recorded path is not where the PDB is. The GUID check refuses the PDB of another build.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BUILD_DIRS = [os.path.join(REPO_ROOT, 'target', *d) for d in (('controlled', 'release'), ('release',))]

MS_SYMBOL_SERVER = 'https://msdl.microsoft.com/download/symbols'

def dos_devices(ctypes=None):
    """{'\\Device\\HarddiskVolume4': 'C:', ...} on Windows, so the image paths of a kernel trace map to files here.
    Empty elsewhere."""
    if os.name != 'nt' or ctypes is None: return {}
    out = {}; buf = ctypes.create_unicode_buffer(1024)
    q = ctypes.WinDLL('kernel32', use_last_error=True).QueryDosDeviceW
    for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        if q(c + ':', buf, len(buf)): out[buf.value] = c + ':'
    return out

def exe_of(cmd):
    """Executable of a command line, when it is an absolute path with a drive letter; else None."""
    cmd = (cmd or '').strip()
    if cmd.startswith('"'):
        e = cmd.find('"', 1); exe = cmd[1:e] if e > 0 else ''
    else: exe = cmd.split(' ', 1)[0]
    return exe if len(exe) > 3 and exe[1] == ':' and exe[2] == '\\' else None

def learn_devices(devmap, cmd, paths):
    """The trace names images by kernel device (\\Device\\HarddiskVolume4\\...) and the process command line by
    drive letter (E:\\...). When one image is the executable of the command line, the pair says which device is that
    drive, also where QueryDosDevice is not available or the volumes were renumbered since the capture. A device
    already known keeps its letter. Returns the device learned, or None."""
    exe = exe_of(cmd)
    if not exe: return None
    tail = exe[2:].lower()
    for p in paths:
        if p.lower().endswith(tail) and p.startswith('\\Device\\'):
            dev = p[:len(p) - len(tail)]
            if dev and dev not in devmap: devmap[dev] = exe[:2]; return dev
            return None
    return None

def dos_path(path, devmap, sysroot=None):
    """Path of a kernel trace (\\Device\\HarddiskVolumeN\\..., \\SystemRoot\\..., \\??\\C:\\...) as a path on this
    machine, or None when it cannot be mapped."""
    if len(path) > 2 and path[1] == ':' and path[2] == '\\': return path
    if path.startswith('\\??\\'): return dos_path(path[4:], devmap, sysroot)
    low = path.lower()
    if low.startswith('\\systemroot\\'):
        root = sysroot if sysroot is not None else os.environ.get('SystemRoot')
        return root + path[len('\\SystemRoot'):] if root else None
    best = None
    for dev, letter in devmap.items():
        if low.startswith(dev.lower() + '\\') and (best is None or len(dev) > len(best[0])): best = (dev, letter)
    return best[1] + path[len(best[0]):] if best else None

def symbol_key(guid, age):
    """Folder name a symbol server uses for one PDB build: the GUID as 32 hex digits, then the age in hex."""
    return uuid.UUID(guid).hex.upper() + '%X' % age

def default_caches():
    """Where Visual Studio keeps the PDBs it downloads, unless told otherwise in its options."""
    tmp = os.environ.get('TEMP') or os.environ.get('TMP')
    return [os.path.join(tmp, 'SymbolCache')] if tmp else []

def symbol_dirs(extra, install, build_dirs=()):
    dirs = list(extra)
    if install:
        dirs.append(install)
        sym = os.path.join(install, 'symbols')
        if os.path.isdir(sym): dirs += sorted(os.path.join(sym, d) for d in os.listdir(sym) if os.path.isdir(os.path.join(sym, d)))
    return dirs + list(build_dirs)

def make_symbolizer(mode, dirs, caches=(), server=None, scan_dirs=()):
    """mode: 'auto' (dbghelp when on Windows), 'on' (required), 'off'. Returns (symbolizer, note)."""
    if mode == 'off': return None, 'off (--no-symbols): frames are module+0xRVA'
    if os.name != 'nt':
        if mode == 'on': raise SystemExit('--symbols needs Windows (dbghelp.dll)')
        return None, 'off (not on Windows, no dbghelp.dll): frames are module+0xRVA'
    try:
        return DbgHelpSymbolizer(dirs, caches, server, scan_dirs), None
    except OSError as e:
        if mode == 'on': raise SystemExit('dbghelp.dll unavailable: %s' % e)
        return None, 'off (dbghelp.dll unavailable: %s): frames are module+0xRVA' % e

def summary(out, rows=15):
    """The first things to look at, as text. Percentages are shares of the CPU samples of the process: time spent
    waiting is not in them (tools/etl-ledger)."""
    m = out['meta']
    lines = ['%s pid %d: %.2f s of CPU over a %.1f s capture (%d samples)' % (
        m['process'], m['pid'], m['process_cpu_ms']/1000, m['duration_s'], m['samples_process'])]
    lines += ['warning: ' + w for w in m['warnings']]
    lines.append('threads (% of the process):')
    lines += ['  %6.2f  %s' % (t['pct_of_process'], t['name'] or 'tid %d' % t['tid'])
              for t in out['threads'] if t['pct_of_process'] >= 1]
    lines.append('modules, self %:')
    lines += ['  %6.2f  %s' % (r['pct'], r['f']) for r in out['modules']['self'][:6]]
    for key, title in (('top_self', 'functions, self %'), ('top_inclusive', 'functions, with callees %')):
        lines.append(title + ':')
        lines += ['  %6.2f  %s' % (r['pct'], r['f'] if len(r['f']) <= 110 else r['f'][:107] + '...') for r in out[key][:rows]]
    return '\n'.join(lines)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', help='.diagsession or .etl')
    ap.add_argument('-o', '--output', help='default: <input>.json next to the input')
    ap.add_argument('--process', help='substring of the process name, or a pid; default: the process with the most samples')
    ap.add_argument('--top', type=int, default=40, help='length of the top lists')
    ap.add_argument('--from-s', type=float, help='profile only samples from this second of the capture')
    ap.add_argument('--to-s', type=float, help='profile only samples up to this second of the capture')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--symbols', dest='symbols', action='store_const', const='on', default='auto', help='fail if dbghelp is unavailable')
    g.add_argument('--no-symbols', dest='symbols', action='store_const', const='off')
    ap.add_argument('--symbol-path', action='append', default=[],
                    help='extra folder with PDBs (repeatable); any .pdb in it or its subfolders is tried, whatever its name')
    ap.add_argument('--symbol-cache', action='append', default=[],
                    help='symbol server cache folder (<pdb>\\<GUID+age>\\...), repeatable and tried before the default, '
                         "which is Visual Studio's %%TEMP%%\\SymbolCache")
    ap.add_argument('--download-symbols', action='store_true',
                    help='fetch a PDB with no matching local copy from the Microsoft symbol server into the first cache '
                         'folder, for the modules the profile touches. Without it the network is never used')
    ap.add_argument('--install-dir',
                    help='emulator install folder, searched for PDBs with its symbols\\<tree> subfolders')
    ap.add_argument('--summary', action='store_true', help='print threads, modules and hot functions as text on stdout')
    ap.add_argument('--min-pct', type=float, default=0.5, help='drop call tree nodes below this share')
    ap.add_argument('--max-depth', type=int, default=48)
    ap.add_argument('--grain', type=int, default=1, help='round RVAs down to this power of two (unsymbolized grouping)')
    ap.add_argument('--deviation-pct', type=float, default=15.0, help='report only seconds this far from the median load')
    ap.add_argument('--no-thread-trees', action='store_true')
    ap.add_argument('--quiet', action='store_true', help='no progress on stderr (the final summary and warnings stay)')
    a = ap.parse_args(argv)
    pg = Progress(enabled=not a.quiet)
    if a.grain < 1 or a.grain & (a.grain-1): ap.error('--grain must be a power of two')
    if a.deviation_pct <= 0 or a.min_pct < 0 or a.top < 1: ap.error('--deviation-pct must be > 0, --min-pct >= 0, --top >= 1')
    tr = Trace()
    if zipfile.is_zipfile(a.input):
        z = zipfile.ZipFile(a.input)
        etls = [n for n in z.namelist() if n.lower().endswith('.etl')]
        if not etls: raise SystemExit('no .etl inside package')
        for n in etls:
            pg.step('reading %s (%s)' % (n, Progress.size(z.getinfo(n).file_size)))
            tr.parse(z.read(n), pg)
    else:
        pg.step('reading %s (%s)' % (a.input, Progress.size(os.path.getsize(a.input))))
        tr.parse(open(a.input, 'rb').read(), pg)
    pg.done()
    sym, note = make_symbolizer(a.symbols, symbol_dirs(a.symbol_path, a.install_dir, DEFAULT_BUILD_DIRS),
                                a.symbol_cache + default_caches(), MS_SYMBOL_SERVER if a.download_symbols else None,
                                a.symbol_path)
    out = build(tr, a.process, a.top, a.min_pct, a.max_depth, a.grain, not a.no_thread_trees, a.deviation_pct,
                sym, (a.from_s, a.to_s), pg)
    pg.done()
    if note: out['meta']['symbols'] = note
    out['meta']['parse'] = {'events': dict(tr.counts), 'events_lost': tr.events_lost, 'buffers_lost': tr.buffers_lost,
                            'clock': tr.clock, 'ignored_kernel_hooks': {hex(k): v for k, v in tr.unknown.most_common(12)}}
    txt = json.dumps(out, indent=1, ensure_ascii=False)
    dst = a.output or os.path.splitext(a.input)[0] + '.json'
    if a.summary and dst == '-': raise SystemExit('--summary writes to stdout: give -o a file')
    if dst == '-': sys.stdout.write(txt)
    else:
        with open(dst, 'w', encoding='utf-8') as f: f.write(txt)
    if a.summary: print(summary(out))
    m = out['meta']
    print('%s: %d bytes; %s pid %d, %d samples; symbols: %s' % (dst, len(txt), m['process'], m['pid'], m['samples_process'], m['symbols']), file=sys.stderr)
    for w in m['warnings']: print('warning: ' + w, file=sys.stderr)
if __name__ == '__main__': main()
