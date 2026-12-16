#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Vibeden contributors
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for diagsession_json.py against a synthetic ETL built here, event by event.

Run: python3 tools/diagsession-json/test_diagsession_json.py
"""
import io, json, os, struct, sys, tempfile, unittest, uuid, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diagsession_json as dj

BS = 0x1000
FREQ = 2_500_000        # not the parser's default, so a header that is not read shows
GUID_EXE = '11111111-2222-3333-4444-555555555555'
AGE_EXE = 7             # the Age the scenario's debug record carries
EXE, DLL, KRN = 0x7FF700000000, 0x7FFD00000000, 0xFFFFF80000000000
JIT = 0x20000000000
PID, OTHER = 100, 200
T_CPU, T_GPU, T_OTHER = 11, 12, 21

def pad(b): return b + b'\0'*(-len(b) % 8)
def perfinfo(hook, ts, payload): return pad(struct.pack('<HBBHHq', 2, 17, 0xc0, 16+len(payload), hook, ts) + payload)
def system(hook, ts, payload): return pad(struct.pack('<HBBHHIIqII', 2, 2, 0xc0, 32+len(payload), hook, 0, 0, ts, 0, 0) + payload)
def classic(guid, typ, payload, ts=0):
    return pad(struct.pack('<HBBBBHIIq', 48+len(payload), 20, 0xc0, typ, 0, 2, 0, 0, ts) + uuid.UUID(guid).bytes_le + bytes(8) + payload)
def w(s): return s.encode('utf-16-le') + b'\0\0'

def ev_header(ptr=8, clock=1, lost=0, mhz=0, freq=FREQ):
    p = bytearray(280); struct.pack_into('<I', p, 12, 8); struct.pack_into('<q', p, 256, freq)
    struct.pack_into('<III', p, 44, ptr, lost, mhz); struct.pack_into('<I', p, 272, clock)
    return system(0x0000, 0, bytes(p))
def ev_interval(): return system(0x0f49, 0, struct.pack('<III', 0, 10000, 10000))
def ev_process(pid, name, cmd='', sid=None, typ=3, ts=0):
    if sid is None: sid = b'\x01' + bytes(15) + bytes([1, 1]) + bytes(6) + bytes(4)
    return system(0x0300 | typ, ts, struct.pack('<QIIIiQI', 0, pid, 0, 0, 0, 0, 0) + sid + name.encode() + b'\0' + w(cmd))
def ev_thread(pid, tid, name, start=0, typ=3, ts=0):
    return system(0x0500 | typ, ts, struct.pack('<II7QI4B', pid, tid, 0, 0, 0, 0, 0, start, 0, 0, 0, 0, 0, 0) + w(name))
def ev_image(pid, base, size, path, typ=3, ts=0):
    return system(0x1400 | typ, ts, struct.pack('<QQIIIBBHQ4I', base, size, pid, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) + w(path))
def ev_dbgid(pid, base, guid, age, pdb, ts=0):
    return classic(str(dj.DBGID_GUID), 36, struct.pack('<QI', base, pid) + uuid.UUID(guid).bytes_le + struct.pack('<I', age) + pdb.encode() + b'\0', ts)
def ev_sample(ts, tid, ip): return perfinfo(0x0f2e, ts, struct.pack('<QIHH', ip, tid, 1, 0))
def ev_stack(ts, pid, tid, addrs): return perfinfo(0x1820, ts+1, struct.pack('<QII', ts, pid, tid) + struct.pack('<%dQ' % len(addrs), *addrs))

def etl(events, cpu=0):
    out = bytearray(); cur = bytearray()
    def flush():
        h = bytearray(0x48); struct.pack_into('<I', h, 0, BS); struct.pack_into('<I', h, 0x30, 0x48+len(cur)); h[0x28] = cpu
        out.extend(h + cur + b'\xff'*(BS-0x48-len(cur))); cur.clear()
    for e in events:
        if 0x48 + len(cur) + len(e) > BS: flush()
        cur.extend(e)
    flush()
    return bytes(out)

def at(sec, k=0): return int(sec*FREQ) + k*(FREQ//1000)      # k-th millisecond of that second

def base_events():
    return [ev_header(), ev_interval(),
            ev_process(PID, 'vibeden.exe', '"E:\\x\\vibeden.exe" '), ev_process(OTHER, 'other.exe'),
            ev_thread(PID, T_CPU, 'CPUCore_0', EXE+0x500), ev_thread(PID, T_GPU, 'GPUBack', EXE+0x600),
            ev_thread(OTHER, T_OTHER, 'x'),
            ev_image(PID, EXE, 0x10000, '\\Device\\HarddiskVolume4\\x\\vibeden.exe'),
            ev_image(PID, DLL, 0x1000, '\\Device\\HarddiskVolume1\\Windows\\ntdll.dll'),
            ev_image(0, KRN, 0x100000, '\\SystemRoot\\system32\\ntoskrnl.exe'),
            ev_dbgid(PID, EXE, GUID_EXE, 7, 'E:\\x\\vibeden.pdb')]

def scenario():
    """8 samples in vibeden.exe (5 GPUBack, 3 CPUCore_0) and 2 in another process."""
    ev = base_events(); k = 0
    def s(tid, ip, user=None, kernel=None, pid=PID):
        nonlocal k
        ts = at(0, k); k += 1
        ev.append(ev_sample(ts, tid, ip))
        if kernel: ev.append(ev_stack(ts, pid, tid, kernel))     # the kernel half is logged first
        if user: ev.append(ev_stack(ts, pid, tid, user))
    root = DLL+0x10
    for _ in range(3): s(T_GPU, EXE+0x1000, [EXE+0x1000, EXE+0x2000, root])                  # leaf <- A <- root
    s(T_GPU, EXE+0x1000, [EXE+0x1000, EXE+0x3000, root])                                    # leaf <- B <- root
    s(T_GPU, KRN+0x40, [EXE+0x2000, root], kernel=[KRN+0x40, KRN+0x80])                     # kernel + user halves
    s(T_CPU, JIT+0x10, [JIT+0x10, JIT+0x500, JIT+0x900])                                    # JIT run, no caller
    s(T_CPU, EXE+0x4000, [EXE+0x4000, EXE+0x4000, EXE+0x4000, root])                        # direct recursion
    s(T_CPU, EXE+0x10000)                                                                   # no stack, IP one past the image
    s(T_OTHER, EXE+0x1000, [EXE+0x1000], pid=OTHER); s(T_OTHER, EXE+0x1000, pid=OTHER)
    ev.append(ev_sample(at(1), T_OTHER, 0))                 # stretches the capture to 1 s
    return ev

def run(events, **kw):
    tr = dj.Trace(); tr.parse(etl(events))
    args = dict(target='vibeden', top=40, min_pct=0.0, max_depth=48, grain=1, per_thread=True, tol=15.0)
    args.update(kw)
    return dj.build(tr, **args), tr

def by_f(lst): return {e['f']: e for e in lst}

class FakeSymbolizer:
    status = 'fake'
    def load(self, images, progress=None): return {id(l): 'ok: fake' for l in images if l['base'] == EXE}
    def name(self, image, rva):
        return {0x1000: 'Leaf', 0x2000: 'A', 0x3000: 'B', 0x4000: 'Rec'}.get(rva & ~0xfff) if image['base'] == EXE else None

class Parse(unittest.TestCase):
    def test_tables(self):
        out, tr = run(scenario())
        m = out['meta']
        self.assertEqual((m['process'], m['pid'], m['cpus'], m['sample_interval_ms']), ('vibeden.exe', PID, 8, 1.0))
        self.assertEqual(m['cmd'], '"E:\\x\\vibeden.exe" ')
        self.assertEqual((m['samples_all_processes'], m['samples_process'], m['samples_without_stack']), (11, 8, 1))
        self.assertEqual(m['duration_s'], 1.0)
        self.assertEqual(out['other_processes'], [{'name': 'other.exe', 'pid': OTHER, 'samples': 3}])
        self.assertEqual(out['modules']['info']['vibeden.exe']['pdb'], {'guid': GUID_EXE, 'age': 7, 'name': 'E:\\x\\vibeden.pdb'})
        self.assertEqual(tr.counts.get('bad_buffer', 0), 0)

    def test_threads(self):
        out, _ = run(scenario())
        t = {x['name']: x for x in out['threads']}
        self.assertEqual((t['GPUBack']['samples'], t['GPUBack']['pct_of_process'], t['GPUBack']['start']), (5, 62.5, 'vibeden.exe+0x600'))
        self.assertEqual((t['CPUCore_0']['samples'], t['CPUCore_0']['no_stack'], t['CPUCore_0']['cpu_ms']), (3, 1, 3.0))
        self.assertEqual(t['GPUBack']['core_util_pct'], 0.5)       # 5 ms of CPU in a 1 s capture
        self.assertEqual(t['GPUBack']['tree'][0]['f'], 'ntdll.dll+0x10')

    def test_not_etl_and_missing_process(self):
        with self.assertRaises(SystemExit): dj.Trace().parse(b'PK\x03\x04' + bytes(4096))
        with self.assertRaises(SystemExit): run(scenario(), target='nope')
        with self.assertRaises(SystemExit): run(base_events())                       # no samples at all

    def test_corrupt_buffer_is_counted(self):
        d = bytearray(etl(scenario())); d[0x48+2] = 99                               # unknown header type
        tr = dj.Trace(); tr.parse(bytes(d))
        self.assertEqual(tr.counts['bad_buffer'], 1)

class Threads(unittest.TestCase):
    def test_reused_tid_follows_its_owner_in_time(self):
        # tid 50 is another process's thread at the rundown, then a vibeden thread; tid 51 goes the other way.
        ev = base_events() + [
            ev_thread(OTHER, 50, 'old'), ev_thread(PID, 51, 'gone'),
            ev_sample(at(0, 1), 50, EXE+0x1000), ev_sample(at(0, 2), 51, EXE+0x2000),
            ev_sample(at(2, 1), 50, EXE+0x3000), ev_sample(at(2, 2), 51, EXE+0x4000),
            ev_sample(at(3), T_OTHER, 0)]
        ev.insert(3, ev_thread(PID, 50, 'new', typ=1, ts=at(1)))        # file order is not time order
        ev.insert(3, ev_thread(OTHER, 51, '', typ=1, ts=at(1)))
        out, _ = run(ev)
        self.assertEqual(out['meta']['samples_process'], 2)
        self.assertEqual(sorted(by_f(out['top_self'])), ['vibeden.exe+0x2000', 'vibeden.exe+0x3000'])
        self.assertEqual({(t['tid'], t['name']) for t in out['threads']}, {(50, 'new'), (51, 'gone')})
        self.assertEqual(by_f(out['other_processes'] and [{'f': o['name'], **o} for o in out['other_processes']])['other.exe']['samples'], 3)

    def test_same_tid_twice_in_one_process_is_two_threads(self):
        ev = base_events() + [ev_thread(PID, 60, 'first', typ=1, ts=at(0)), ev_sample(at(0, 1), 60, EXE+0x1000),
                              ev_thread(PID, 60, 'first', typ=2, ts=at(1)),
                              ev_thread(PID, 60, 'second', typ=1, ts=at(2)), ev_sample(at(2, 1), 60, EXE+0x1000),
                              ev_sample(at(3), T_OTHER, 0)]
        out, _ = run(ev)
        self.assertEqual(sorted((t['tid'], t['name'], t['samples']) for t in out['threads']), [(60, 'first', 1), (60, 'second', 1)])

    def test_name_set_after_creation_comes_from_the_end_events(self):
        ev = base_events() + [ev_thread(PID, 70, '', typ=1, ts=at(0)), ev_sample(at(0, 1), 70, EXE+0x1000),
                              ev_thread(PID, 70, 'Named', typ=4, ts=at(2)), ev_sample(at(3), T_OTHER, 0)]
        out, tr = run(ev)
        self.assertEqual([(t['tid'], t['name']) for t in out['threads']], [(70, 'Named')])
        self.assertEqual(tr.counts.get('thread_birth_unknown', 0), 0)

    def test_sample_older_than_the_first_thread_event_keeps_its_thread(self):
        # The rundown is written a little after the first samples.
        ev = base_events() + [ev_thread(PID, 90, 'late', ts=at(0, 5)), ev_sample(at(0, 1), 90, EXE+0x1000),
                              ev_sample(at(1), T_OTHER, 0)]
        out, _ = run(ev)
        self.assertEqual([(t['tid'], t['name'], t['samples']) for t in out['threads']], [(90, 'late', 1)])

    def test_end_event_of_an_unannounced_owner_is_counted(self):
        ev = base_events() + [ev_thread(OTHER, 80, 'a'), ev_thread(PID, 80, 'b', typ=4, ts=at(2)),
                              ev_sample(at(2, 5), 80, EXE+0x1000), ev_sample(at(3), T_OTHER, 0)]
        out, tr = run(ev)
        self.assertEqual((tr.counts['thread_birth_unknown'], out['meta']['samples_process']), (1, 1))

class Header(unittest.TestCase):
    def tail(self): return base_events()[1:] + [ev_sample(at(0), T_GPU, EXE+0x1000), ev_sample(at(1), T_GPU, EXE+0x1000)]

    def test_32_bit_trace_is_refused(self):
        with self.assertRaises(SystemExit): run([ev_header(ptr=4)] + self.tail())

    def test_clock_kinds(self):
        out, tr = run([ev_header(clock=3, mhz=10, freq=1)] + self.tail())
        self.assertEqual(out['meta']['duration_s'], 0.25)
        self.assertTrue(any('cpu cycles' in w for w in out['meta']['warnings']))
        out, _ = run([ev_header(clock=2, freq=1)] + self.tail())
        self.assertEqual(out['meta']['duration_s'], FREQ/10_000_000)
        self.assertTrue(any('system time' in w for w in out['meta']['warnings']))

    def test_warnings(self):
        out, _ = run(scenario())
        self.assertEqual(out['meta']['warnings'], [])
        ev = [ev_header(lost=3)] + [e for e in self.tail() if e != ev_interval()]
        w = run(ev)[0]['meta']['warnings']
        self.assertTrue(any('lost 3 event(s)' in x for x in w)); self.assertTrue(any('1 ms assumed' in x for x in w))
        self.assertTrue(any('2 of 2 samples have no stack' in x for x in w))
        d = bytearray(etl(scenario())); d[0x48+2] = 99
        tr = dj.Trace(); tr.parse(bytes(d) + etl(self.tail()[1:]) + b'xx')
        w = dj.build(tr, 'vibeden', 40, 0.0, 48, 1, True, 15.0)['meta']['warnings']
        self.assertTrue(any('1 corrupt' in x for x in w)); self.assertTrue(any('2 trailing bytes' in x for x in w))
        w = run(scenario(), window=(0.5, 0.9))[0]['meta']['warnings']
        self.assertEqual(w, ['the process has no samples inside the window'])

    def test_sample_count_other_than_one_is_reported(self):
        ev = base_events() + [perfinfo(0x0f2e, at(0), struct.pack('<QIHH', EXE+0x1000, T_GPU, 3, 0)), ev_sample(at(1), T_OTHER, 0)]
        self.assertTrue(any('count other than 1' in x for x in run(ev)[0]['meta']['warnings']))

    def test_process_without_sid(self):
        ev = scenario(); ev[2] = ev_process(PID, 'vibeden.exe', 'cmd', sid=bytes(4))
        self.assertEqual(run(ev)[0]['meta']['cmd'], 'cmd')

    def test_event_running_past_the_buffer_is_corrupt(self):
        d = bytearray(etl(scenario()))
        struct.pack_into('<H', d, 0x48+4, 0x2000)                       # first event claims more than the buffer holds
        tr = dj.Trace(); tr.parse(bytes(d))
        self.assertEqual((tr.counts['bad_buffer'], len(tr.samples)), (1, 0))
        d = bytearray(etl(scenario())); struct.pack_into('<I', d, 0x30, BS+8)
        tr = dj.Trace(); tr.parse(bytes(d))
        self.assertEqual((tr.counts['bad_buffer'], len(tr.samples)), (1, 0))

class Stacks(unittest.TestCase):
    def test_user_half_logged_before_the_kernel_half(self):
        ev = base_events() + [ev_sample(at(0), T_GPU, KRN+0x40), ev_stack(at(0), PID, T_GPU, [EXE+0x2000, DLL+0x10]),
                              ev_stack(at(0), PID, T_GPU, [KRN+0x40, KRN+0x80]), ev_sample(at(1), T_OTHER, 0)]
        out, _ = run(ev)
        self.assertEqual(out['top_self'][0]['f'], 'ntoskrnl.exe+0x40')
        self.assertEqual(out['call_tree'][0]['f'], 'ntdll.dll+0x10')

    def test_self_and_inclusive(self):
        out, _ = run(scenario())
        s, i = by_f(out['top_self']), by_f(out['top_inclusive'])
        self.assertEqual(s['vibeden.exe+0x1000']['samples'], 4)
        self.assertEqual(i['vibeden.exe+0x2000']['samples'], 4)      # 3 as caller of the leaf, 1 under the kernel
        self.assertEqual(i['ntdll.dll+0x10']['samples'], 6)
        self.assertEqual(i['vibeden.exe+0x4000']['samples'], 1)      # recursion counts once per sample
        self.assertEqual(by_f(out['modules']['self'])['vibeden.exe']['samples'], 5)
        self.assertEqual(by_f(out['modules']['inclusive'])['vibeden.exe']['samples'], 6)

    def test_kernel_and_user_halves_join(self):
        out, _ = run(scenario())
        root = by_f(out['call_tree'])['ntdll.dll+0x10']
        a = by_f(root['children'])['vibeden.exe+0x2000']
        k = by_f(a['children'])['ntoskrnl.exe+0x80']
        self.assertEqual(k['children'][0]['f'], 'ntoskrnl.exe+0x40')
        self.assertEqual(k['children'][0]['self_pct'], 12.5)

    def test_callers_and_callees(self):
        out, _ = run(scenario())
        h = by_f(out['hot_functions'])
        self.assertEqual({c['f']: c['samples'] for c in h['vibeden.exe+0x1000']['callers']},
                         {'vibeden.exe+0x2000': 3, 'vibeden.exe+0x3000': 1})
        self.assertEqual(h['vibeden.exe+0x1000']['callees'], [])

    def test_image_bounds_and_jit(self):
        out, _ = run(scenario())
        s = by_f(out['top_self'])
        self.assertEqual(s[dj.NO_MODULE]['samples'], 2)              # the JIT leaf and the IP one past the image
        jit = by_f(out['call_tree'])[dj.NO_MODULE]
        self.assertNotIn('children', jit)                            # three JIT addresses are one frame
        self.assertEqual(jit['self_pct'], 25.0)

    def test_recursion_is_kept_for_real_functions(self):
        out, _ = run(scenario())
        rec = by_f(by_f(out['call_tree'])['ntdll.dll+0x10']['children'])['vibeden.exe+0x4000']
        self.assertEqual(rec['children'][0]['children'][0]['f'], 'vibeden.exe+0x4000')

    def test_stack_of_another_thread_is_not_used(self):
        ev = base_events() + [ev_sample(at(0), T_GPU, EXE+0x1000), ev_stack(at(0), PID, T_CPU, [EXE+0x1000, EXE+0x2000]),
                              ev_sample(at(1), T_OTHER, 0)]
        out, _ = run(ev)
        self.assertEqual(out['meta']['samples_without_stack'], 1)
        self.assertNotIn('vibeden.exe+0x2000', by_f(out['top_inclusive']))

    def test_grain_and_prune(self):
        out, _ = run(scenario(), grain=0x4000)
        self.assertEqual(by_f(out['top_self'])['vibeden.exe+0x0']['samples'], 4)
        out, _ = run(scenario(), min_pct=20.0)
        self.assertEqual([c['f'] for c in out['call_tree']], ['ntdll.dll+0x10', dj.NO_MODULE])

class Symbols(unittest.TestCase):
    def test_names_replace_rvas_only_where_resolved(self):
        out, _ = run(scenario(), symbolizer=FakeSymbolizer())
        s = by_f(out['top_self'])
        self.assertEqual(s['vibeden.exe!Leaf']['samples'], 4)
        self.assertIn('ntoskrnl.exe+0x40', s)
        self.assertEqual(by_f(out['modules']['self'])['vibeden.exe']['samples'], 5)
        self.assertEqual(out['modules']['info']['vibeden.exe']['symbols'], 'ok: fake')
        self.assertEqual(out['modules']['info']['ntdll.dll']['symbols'], 'not attempted')
        self.assertEqual(out['meta']['symbols'], 'fake')

    def test_frame_module(self):
        self.assertEqual(dj.frame_module('a.exe!std::vector<int>::f+0x10'), 'a.exe')
        self.assertEqual(dj.frame_module('a.exe+0x10'), 'a.exe')
        self.assertEqual(dj.frame_module(dj.NO_MODULE), dj.NO_MODULE)

    def _dbghelp(self, guids):
        """guids: one PDB identity per candidate file, in search order: a GUID (Age AGE_EXE, what the trace records) or a
        (GUID, Age) pair; None means dbghelp cannot open it."""
        class Fake(dj.DbgHelpSymbolizer):
            def __init__(s):
                s.dirs = []; s.caches = []; s.server = None; s.downloaded = 0; s.unreachable = None; s.loaded = set(); s.closed = []; s.status = ''
                s.scan_dirs = []; s.devmap = {}; s.listing = {}
            def candidates(s, name, guid=None, age=0): return ['pdb%d' % i for i in range(len(guids))] if name.endswith('vibeden.pdb') else []
            def _open(s, pdb, base, size):
                g = guids[int(pdb[3:])]
                if g is None: raise OSError('error 2')
                return g if isinstance(g, tuple) else (g, AGE_EXE)
            def _close(s, base): s.closed.append(base)
            def _lookup(s, addr): return 'Fn'
        return Fake()

    def _images(self, events=None):
        tr = dj.Trace(); tr.parse(etl(events or scenario()))
        ims = dj.Resolver(tr, PID).images()
        return ims, {l['base']: l for l in ims}

    def test_pdb_guid_must_match_the_trace(self):
        ims, at_ = self._images()
        ok = self._dbghelp([GUID_EXE]); rep = ok.load(ims)
        self.assertEqual(rep[id(at_[EXE])], 'ok: pdb0')
        self.assertEqual((ok.name(at_[EXE], 0x10), ok.name(at_[DLL], 0x10)), ('Fn', None))
        self.assertEqual(rep[id(at_[DLL])], 'no debug record in the trace')
        stale = '99999999-2222-3333-4444-555555555555'
        bad = self._dbghelp([stale]); rep = bad.load(ims)
        self.assertIn('no pdb matches the trace', rep[id(at_[EXE])]); self.assertIn('pdb0: guid ' + stale, rep[id(at_[EXE])])
        self.assertEqual((bad.name(at_[EXE], 0x10), bad.closed), (None, [EXE]))
        self.assertEqual(self._dbghelp([]).load(ims)[id(at_[EXE])], 'pdb not found: E:\\x\\vibeden.pdb')

    def test_stale_copy_is_skipped_for_the_matching_one(self):
        ims, at_ = self._images()
        sym = self._dbghelp(['99999999-2222-3333-4444-555555555555', None, GUID_EXE, GUID_EXE])
        rep = sym.load(ims)
        self.assertEqual((rep[id(at_[EXE])], sym.closed, sym.name(at_[EXE], 0x10)), ('ok: pdb2', [EXE], 'Fn'))

    def test_pdb_age_must_match_the_trace(self):
        # Tools-B1: an increment of the same PDB keeps the GUID and changes the Age; its names are another revision's.
        ims, at_ = self._images()
        wrong = self._dbghelp([(GUID_EXE, AGE_EXE+1)]); rep = wrong.load(ims)
        self.assertIn('no pdb matches the trace', rep[id(at_[EXE])]); self.assertIn('pdb0: guid %s age %d' % (GUID_EXE, AGE_EXE+1), rep[id(at_[EXE])])
        self.assertEqual((wrong.name(at_[EXE], 0x10), wrong.closed), (None, [EXE]))
        # the next candidate with the same GUID and the recorded Age is the one used
        sym = self._dbghelp([(GUID_EXE, AGE_EXE+1), (GUID_EXE, AGE_EXE-1), (GUID_EXE, AGE_EXE)]); rep = sym.load(ims)
        self.assertEqual((rep[id(at_[EXE])], sym.closed, sym.name(at_[EXE], 0x10)), ('ok: pdb2', [EXE, EXE], 'Fn'))
        # the control: same GUID and same Age
        ok = self._dbghelp([(GUID_EXE, AGE_EXE)]); self.assertEqual(ok.load(ims)[id(at_[EXE])], 'ok: pdb0')

    def test_two_images_on_one_address_range_load_one_pdb(self):
        # dbghelp keeps one module per range: the longer lived image gets its PDB, the other says why it did not.
        ev = Timeline().events() + [ev_dbgid(PID, Timeline.PLUG, GUID_EXE, AGE_EXE, 'E:\\x\\vibeden.pdb', ts=at(2))]
        ims, _ = self._images(ev)
        a = next(l for l in ims if l['path'].endswith('plug_a.dll')); b = next(l for l in ims if l['path'].endswith('plug_b.dll'))
        self.assertEqual((a['pdb'][2], b['pdb'][2]), ('E:\\x\\a.pdb', 'E:\\x\\vibeden.pdb'))
        sym = self._dbghelp([GUID_EXE]); sym.candidates = lambda name, guid=None, age=0: ['pdb0']
        rep = sym.load(ims)
        self.assertEqual(rep[id(b)], 'ok: pdb0')
        self.assertIn('address range was also used by', rep[id(a)])
        self.assertEqual((sym.name(b, 0x10), sym.name(a, 0x10)), ('Fn', None))

    def test_symbol_folders(self):
        with tempfile.TemporaryDirectory() as d:
            for sub in ('symbols/Main', 'symbols/Pai', 'user'): os.makedirs(os.path.join(d, sub))
            for f in ('vibeden.pdb', 'symbols/Pai/vibeden.pdb'): open(os.path.join(d, f), 'w').close()
            dirs = dj.symbol_dirs(['X'], d, ['B'])
            self.assertEqual(dirs, ['X', d, os.path.join(d, 'symbols', 'Main'), os.path.join(d, 'symbols', 'Pai'), 'B'])
            sym = dj.DbgHelpSymbolizer.__new__(dj.DbgHelpSymbolizer); sym.dirs = dirs; sym.caches = []
            self.assertEqual(sym.candidates('E:\\gone\\vibeden.pdb'),
                             [os.path.join(d, 'vibeden.pdb'), os.path.join(d, 'symbols', 'Pai', 'vibeden.pdb')])
        self.assertEqual(dj.symbol_dirs([], None), [])

    def test_symbol_server_cache_layouts(self):
        # GUID 11111111-2222-3333-4444-555555555555, age 0x1a -> 1111111122223333444455555555555 5 + 1A
        self.assertEqual(dj.symbol_key(GUID_EXE, 0x1a), '111111112222333344445555555555551A')
        with tempfile.TemporaryDirectory() as d:
            vs, std, other = (os.path.join(d, n) for n in ('vs', 'std', 'other'))
            key = dj.symbol_key(GUID_EXE, 0x1a)        # has a letter, so the case of the folder matters here
            files = [os.path.join(vs, 'ntdll.pdb', key if os.name == 'nt' else key.lower(), 'stripped', 'ntdll.pdb'),      # how Visual Studio stores it
                     os.path.join(std, 'ntdll.pdb', key, 'ntdll.pdb'),                         # how symsrv stores it
                     os.path.join(other, 'ntdll.pdb', dj.symbol_key(GUID_EXE, 0x1b), 'ntdll.pdb')]  # another build: not offered
            for f in files: os.makedirs(os.path.dirname(f)); open(f, 'w').close()
            sym = dj.DbgHelpSymbolizer.__new__(dj.DbgHelpSymbolizer); sym.dirs = []; sym.caches = [vs, std, other]
            self.assertEqual(sym.candidates('ntdll.pdb', GUID_EXE, 0x1a), files[:2])
            self.assertEqual(sym.candidates('ntdll.pdb'), [])

    def test_download_into_the_cache(self):
        import http.server, threading
        pdb = b'Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0' + b'x'*64
        key = dj.symbol_key(GUID_EXE, AGE_EXE); seen = []
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(h):
                seen.append(h.path)
                body = {'/sym/vibeden.pdb/%s/vibeden.pdb' % key: pdb, '/sym/page.pdb/%s/page.pdb' % key: b'<html>'}.get(h.path)
                h.send_response(200 if body else 404); h.end_headers()
                if body: h.wfile.write(body)
            def log_message(h, *a): pass
        srv = http.server.HTTPServer(('127.0.0.1', 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                sym = self._dbghelp([GUID_EXE]); sym.caches = [d]; sym.server = 'http://127.0.0.1:%d/sym' % srv.server_port
                sym.candidates = lambda name, guid=None, age=0: dj.DbgHelpSymbolizer.candidates(sym, name, guid, age)
                sym._open = lambda pdb_, base, size: (GUID_EXE, AGE_EXE)
                ims, at_ = self._images()
                said = io.StringIO(); rep = sym.load(ims, dj.Progress(said))
                dst = os.path.join(d, 'vibeden.pdb', key, 'vibeden.pdb')
                self.assertEqual(rep[id(at_[EXE])], 'ok: ' + dst)
                self.assertIn('symbols: looking for the PDBs of 3 module(s)\ndownloaded vibeden.pdb (0 KiB)\nsymbols: 1 of 3 module(s) with a matching PDB\n', said.getvalue())
                with open(dst, 'rb') as f: self.assertEqual(f.read(), pdb)
                self.assertIn('1 downloaded', sym.status)
                self.assertEqual(sym.load(ims)[id(at_[EXE])], 'ok: ' + dst); self.assertEqual(len(seen), 1)   # second time from the cache
                self.assertEqual(sym.fetch('gone.pdb', GUID_EXE, AGE_EXE), (None, 'symbol server: does not have it (404)'))
                self.assertIn('not a PDB', sym.fetch('page.pdb', GUID_EXE, AGE_EXE)[1])
                self.assertFalse(os.path.exists(os.path.join(d, 'page.pdb')))
                self.assertIn('unusable pdb name', sym.fetch('..', GUID_EXE, AGE_EXE)[1])
                # A PDB recorded in a folder that exists here was built here: the server is not asked.
                n = len(seen)
                self.assertIn('built on this machine', sym.fetch(os.path.join(d, 'mine.pdb'), GUID_EXE, AGE_EXE)[1]); self.assertEqual(len(seen), n)
                # With downloading off nothing is asked, even with an empty cache.
                off = self._dbghelp([]); off.caches = [d + '-empty']
                self.assertEqual(off.load(ims)[id(at_[EXE])], 'pdb not found: E:\\x\\vibeden.pdb'); self.assertEqual(len(seen), n)
                # Nothing local and the server lacks it: both facts in the outcome.
                bad = self._dbghelp([]); bad.caches = [d + '-other']; bad.server = sym.server
                tr = dj.Trace(); tr.parse(etl(base_events()[:-1] + [ev_dbgid(PID, EXE, GUID_EXE, AGE_EXE, 'gone.pdb')]))
                rep = bad.load(dj.Resolver(tr, PID).images())
                self.assertEqual([v for v in rep.values() if 'gone.pdb' in v], ['pdb not found: gone.pdb; symbol server: does not have it (404)'])
        finally: srv.shutdown(); srv.server_close()

    def test_local_copy_that_does_not_match_falls_back_to_the_server(self):
        import http.server, threading
        key = dj.symbol_key(GUID_EXE, AGE_EXE); seen = []
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(h):
                seen.append(h.path); h.send_response(200); h.end_headers(); h.wfile.write(b'Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0')
            def log_message(h, *a): pass
        srv = http.server.HTTPServer(('127.0.0.1', 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                ims, at_ = self._images()
                stale = ('99999999-2222-3333-4444-555555555555', AGE_EXE)
                sym = self._dbghelp([stale]); sym.caches = [d]; sym.server = 'http://127.0.0.1:%d' % srv.server_port
                dst = os.path.join(d, 'vibeden.pdb', key, 'vibeden.pdb')
                sym._open = lambda pdb, base, size: (GUID_EXE, AGE_EXE) if pdb == dst else stale
                self.assertEqual(sym.load(ims)[id(at_[EXE])], 'ok: ' + dst)
                self.assertEqual((seen, sym.closed), (['/vibeden.pdb/%s/vibeden.pdb' % key], [EXE]))
                # The downloaded file does not match either: said once, and the server is not asked again for it.
                sym2 = self._dbghelp([stale]); sym2.caches = [d]; sym2.server = sym.server
                sym2.candidates = lambda name, guid=None, age=0: dj.DbgHelpSymbolizer.candidates(sym2, name, guid, age)
                sym2._open = lambda pdb, base, size: stale
                out = sym2.load(ims)[id(at_[EXE])]
                self.assertIn('no pdb matches the trace', out); self.assertIn('already there', out); self.assertEqual(len(seen), 1)
        finally: srv.shutdown(); srv.server_close()

    def test_unreachable_server_is_asked_once(self):
        import socket
        sock = socket.socket(); sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]; sock.close()    # nobody listens here
        with tempfile.TemporaryDirectory() as d:
            sym = self._dbghelp([]); sym.caches = [d]; sym.server = 'http://127.0.0.1:%d' % port
            self.assertIn('unreachable', sym.fetch('a.pdb', GUID_EXE, AGE_EXE)[1])
            self.assertEqual(sym.fetch('b.pdb', GUID_EXE, AGE_EXE), (None, None))
            ims, at_ = self._images(); sym.load(ims)
            self.assertIn('unreachable', sym.status)

    def test_only_images_with_frames_are_loaded(self):
        asked = []
        class Rec(FakeSymbolizer):
            def load(self, images, progress=None): asked.extend(l['path'].rsplit('\\', 1)[-1] for l in images); return {}
        ev = base_events() + [ev_image(PID, 0x7FFC00000000, 0x1000, '\\x\\never_sampled.dll'),
                              ev_sample(at(0), T_GPU, EXE+0x1000), ev_stack(at(0), PID, T_GPU, [EXE+0x1000, DLL+0x10]),
                              ev_sample(at(1), T_OTHER, KRN+0x40)]
        run(ev, symbolizer=Rec())
        self.assertEqual(sorted(asked), ['ntdll.dll', 'vibeden.exe'])       # not never_sampled.dll, not the kernel

    def test_network_is_opt_in(self):
        got = []
        old = dj.make_symbolizer
        dj.make_symbolizer = lambda mode, dirs, caches=(), server=None, scan_dirs=(): (got.append(server), (None, 'x'))[1]
        try:
            with tempfile.TemporaryDirectory() as d:
                f = os.path.join(d, 't.etl')
                with open(f, 'wb') as h: h.write(etl(scenario()))
                err = sys.stderr; sys.stderr = io.StringIO()
                try: dj.main([f]); dj.main([f, '--download-symbols'])
                finally: sys.stderr = err
        finally: dj.make_symbolizer = old
        self.assertEqual(got, [None, dj.MS_SYMBOL_SERVER])

    def test_summary_is_text_on_stdout(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 't.etl')
            with open(f, 'wb') as h: h.write(etl(scenario()))
            old = sys.stdout, sys.stderr; sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
            try:
                dj.main([f, '--no-symbols', '--summary']); text = sys.stdout.getvalue()
                with self.assertRaises(SystemExit): dj.main([f, '--no-symbols', '--summary', '-o', '-'])
            finally: sys.stdout, sys.stderr = old
        self.assertIn('vibeden.exe pid 100: 0.01 s of CPU', text)
        self.assertIn('   62.50  GPUBack', text)
        self.assertIn('vibeden.exe+0x', text)

    def test_symbolizer_modes(self):
        self.assertEqual(dj.make_symbolizer('off', [])[0], None)
        if os.name != 'nt':
            sym, note = dj.make_symbolizer('auto', [])
            self.assertIsNone(sym); self.assertIn('not on Windows', note)
            with self.assertRaises(SystemExit): dj.make_symbolizer('on', [])

class AnyProgram(unittest.TestCase):
    """Any capture converts: the program is found without naming it, and its PDB is found where a release puts it."""
    def test_process_with_the_most_samples_is_the_default(self):
        out, _ = run(scenario(), target=None)
        self.assertEqual((out['meta']['process'], out['meta']['pid']), ('vibeden.exe', PID))
        self.assertIn('most samples', out['meta']['process_chosen_as'])
        # another program dominates: it is the one converted, with no name given
        ev = scenario() + [ev_sample(at(0, 50+i), T_OTHER, EXE+0x1000) for i in range(10)]
        out, _ = run(ev, target=None)
        self.assertEqual((out['meta']['process'], out['meta']['samples_process']), ('other.exe', 13))
        # the idle loop and the System process never stand in for the program
        ev = scenario() + [ev_process(4, 'System'), ev_thread(4, 31, 'k')] + [ev_sample(at(0, 70+i), 31, KRN+0x40) for i in range(20)]
        self.assertEqual(run(ev, target=None)[0]['meta']['process'], 'vibeden.exe')
        out, _ = run(scenario(), target='vibeden')
        self.assertEqual(out['meta']['process_chosen_as'], "--process 'vibeden'")

    def test_main_converts_a_capture_of_another_program(self):
        ev = scenario() + [ev_sample(at(0, 50+i), T_OTHER, EXE+0x1000) for i in range(10)]
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 't.etl'); o = os.path.join(d, 't.json')
            with open(f, 'wb') as h: h.write(etl(ev))
            err = sys.stderr; sys.stderr = io.StringIO()
            try: dj.main([f, '-o', o, '--no-symbols'])
            finally: msg = sys.stderr.getvalue(); sys.stderr = err
            with open(o, encoding='utf-8') as h: self.assertEqual(json.load(h)['meta']['process'], 'other.exe')
        self.assertIn('process: other.exe', msg)

    def test_paths_of_the_trace_on_this_machine(self):
        dev = {'\\Device\\HarddiskVolume4': 'E:', '\\Device\\HarddiskVolume1': 'C:'}
        self.assertEqual(dj.dos_path('\\Device\\HarddiskVolume4\\Emu\\a.exe', dev), 'E:\\Emu\\a.exe')
        self.assertEqual(dj.dos_path('\\Device\\HarddiskVolume40\\Emu\\a.exe', dev), None)     # not volume 4
        self.assertEqual(dj.dos_path('\\SystemRoot\\system32\\x.sys', dev, 'C:\\Windows'), 'C:\\Windows\\system32\\x.sys')
        self.assertEqual(dj.dos_path('\\??\\D:\\y.dll', dev), 'D:\\y.dll')
        self.assertEqual(dj.dos_path('D:\\y.dll', {}), 'D:\\y.dll')
        self.assertEqual(dj.exe_of('"E:\\Emu\\Fritchii\\Fritchii.exe" -g x'), 'E:\\Emu\\Fritchii\\Fritchii.exe')
        self.assertEqual(dj.exe_of('E:\\a.exe -f'), 'E:\\a.exe')
        self.assertEqual((dj.exe_of('a.exe'), dj.exe_of('')), (None, None))
        m = {}
        self.assertEqual(dj.learn_devices(m, '"E:\\Emu\\a.exe" ', ['\\Device\\HarddiskVolume1\\b.dll', '\\Device\\HarddiskVolume7\\Emu\\A.exe']),
                         '\\Device\\HarddiskVolume7')
        self.assertEqual(m, {'\\Device\\HarddiskVolume7': 'E:'})
        m = {'\\Device\\HarddiskVolume7': 'F:'}           # what Windows says wins
        self.assertIsNone(dj.learn_devices(m, '"E:\\Emu\\a.exe"', ['\\Device\\HarddiskVolume7\\Emu\\a.exe']))
        self.assertEqual(m, {'\\Device\\HarddiskVolume7': 'F:'})
        self.assertIsNone(dj.learn_devices({}, 'a.exe', ['\\Device\\HarddiskVolume7\\a.exe']))

    def test_build_learns_the_drive_of_the_executable(self):
        sym = Symbols()._dbghelp([GUID_EXE])
        run(scenario(), symbolizer=sym)
        self.assertEqual(sym.devmap, {'\\Device\\HarddiskVolume4': 'E:'})       # cmd is "E:\x\vibeden.exe"

    def _real_lookup(self, ok_path, scan=()):
        sym = Symbols()._dbghelp([])
        sym.candidates = lambda name, guid=None, age=0: dj.DbgHelpSymbolizer.candidates(sym, name, guid, age)
        sym.scan_dirs = list(scan); tried = []
        def op(pdb, base, size):
            tried.append(pdb); return (GUID_EXE, AGE_EXE) if pdb == ok_path else ('99999999-2222-3333-4444-555555555555', AGE_EXE)
        sym._open = op
        return sym, tried

    def test_pdb_beside_the_executable(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, 'x')); pdb = os.path.join(d, 'x', 'vibeden.pdb'); open(pdb, 'w').close()
            ims, at_ = Symbols()._images()
            sym, tried = self._real_lookup(pdb); sym.devmap = {'\\Device\\HarddiskVolume4': d}
            self.assertEqual(sym.load(ims)[id(at_[EXE])], 'ok: ' + pdb)
            self.assertEqual(sym.name(at_[EXE], 0x10), 'Fn')
            # with the device unknown, the folder of the executable is not reached
            sym, _ = self._real_lookup(pdb)
            self.assertEqual(sym.load(ims)[id(at_[EXE])], 'pdb not found: E:\\x\\vibeden.pdb')

    def test_any_pdb_under_the_symbol_path(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, 'a', 'b'))
            stale = os.path.join(d, 'a', 'eden.pdb'); good = os.path.join(d, 'a', 'b', 'Fritchii.pdb')
            for f in (stale, good, os.path.join(d, 'notes.txt')): open(f, 'w').close()
            ims, at_ = Symbols()._images()
            sym, tried = self._real_lookup(good, [d])
            self.assertEqual(sym.load(ims)[id(at_[EXE])], 'ok: ' + good)
            self.assertEqual(tried, [stale, good])                  # the other name is still held to the GUID
            # a folder with only a PDB of another build: refused, and said
            sym, _ = self._real_lookup(good + '-none', [d])
            out = sym.load(ims)[id(at_[EXE])]
            self.assertIn('no pdb matches the trace', out); self.assertIn(good + ': guid 9999', out)
            # the name lookup comes first: a match by name does not open the rest of the folder
            byname = os.path.join(d, 'vibeden.pdb'); open(byname, 'w').close()
            sym, tried = self._real_lookup(byname, [d]); sym.dirs = [d]
            self.assertEqual((sym.load(ims)[id(at_[EXE])], tried), ('ok: ' + byname, [byname]))

class ProgressOutput(unittest.TestCase):
    class Tty(io.StringIO):
        def isatty(self): return True

    def test_pipe_gets_steps_only(self):
        f = io.StringIO(); p = dj.Progress(f)
        p.step('reading'); p.update('reading: 50%'); p.done('done 1 MiB'); p.done()
        self.assertEqual(f.getvalue(), 'reading\ndone 1 MiB\n')

    def test_console_keeps_steps_and_rewrites_one_line(self):
        f = self.Tty(); p = dj.Progress(f, cols=20)
        p.step('process: a.exe'); p.last = 0; p.update('12345'); p.last = 0; p.update('12')
        p.done()                                                     # erased, no blank line left
        p.last = 0; p.update('a line wider than the console'); p.done('downloaded x')
        self.assertEqual(f.getvalue(), 'process: a.exe\n' '\r12345' '\r12   ' '\r  \r'
                         '\ra line wider tha...' '\r' + ' '*19 + '\r' 'downloaded x\n')
        self.assertNotIn('\n\n', f.getvalue())
        for line in f.getvalue().replace('\r', '\n').split('\n'): self.assertLess(len(line), 20)

    def test_quiet(self):
        f = self.Tty(); p = dj.Progress(f, enabled=False)
        p.step('a'); p.update('b'); p.done('c')
        self.assertEqual(f.getvalue(), '')

    def test_parse_and_build_report_progress(self):
        f = self.Tty(); p = dj.Progress(f)
        tr = dj.Trace(); tr.parse(etl(scenario()), p)
        dj.build(tr, None, 40, 0.0, 48, 1, True, 15.0, FakeSymbolizer(), progress=p)
        out = f.getvalue()
        for s in ('reading the trace: 0%', 'process: vibeden.exe, pid %d, 8 samples' % PID, 'resolving frames'): self.assertIn(s, out)

class Timeline:
    """plug_a.dll is mapped at PLUG for the first second, then unloaded; plug_b.dll takes the same range at 2 s and
    stays (longer). A third image overlaps the range from another base only in the last second."""
    PLUG = 0x7FFE00000000
    def events(self):
        P = self.PLUG
        return base_events() + [
            ev_image(PID, P, 0x2000, '\\x\\plug_a.dll', typ=3),
            ev_dbgid(PID, P, 'aaaaaaaa-2222-3333-4444-555555555555', 1, 'E:\\x\\a.pdb', ts=at(0)),
            ev_image(PID, P, 0x2000, '\\x\\plug_a.dll', typ=2, ts=at(1)),
            ev_image(PID, P, 0x3000, '\\x\\plug_b.dll', typ=10, ts=at(2)),
            ev_image(PID, P, 0x3000, '\\x\\plug_b.dll', typ=4, ts=at(9)),
            ev_sample(at(0, 5), T_GPU, P+0x100), ev_sample(at(3), T_GPU, P+0x100), ev_sample(at(3, 1), T_GPU, P+0x2800),
            # Between the two nothing is mapped there (Tools-B2): the frame is outside every image, not plug_b's.
            ev_sample(at(1, 500), T_GPU, P+0x2800),
            ev_sample(at(3, 2), T_GPU, P+0x3000),                 # one past the end of plug_b
            ev_sample(at(9, 5), T_OTHER, 0)]

class Images(unittest.TestCase):
    def test_address_range_reused_by_another_image(self):
        out, _ = run(Timeline().events())
        s = by_f(out['top_self'])
        self.assertEqual({f: e['samples'] for f, e in s.items()},
                         {'plug_a.dll+0x100': 1, 'plug_b.dll+0x100': 1, 'plug_b.dll+0x2800': 1, dj.NO_MODULE: 2})
        self.assertEqual(out['meta']['reused_during_capture']['image_address_ranges_in_this_process'], 1)
        info = out['modules']['info']
        self.assertEqual((info['plug_a.dll'].get('loaded_s'), info['plug_a.dll']['unloaded_s']), (None, 0.995))    # from the first sample
        self.assertEqual((info['plug_b.dll']['loaded_s'], info['plug_b.dll'].get('unloaded_s')), (1.995, None))
        self.assertEqual(info['plug_a.dll']['pdb']['name'], 'E:\\x\\a.pdb')
        self.assertIsNone(info['plug_b.dll']['pdb'])

    def _frames_at(self, ev, probes):
        """The frame name Resolver gives each (address, seconds) probe, for the process PID."""
        tr = dj.Trace(); tr.parse(etl(ev)); rs = dj.Resolver(tr, PID)
        return [rs.frame(a, at(sec, ms), 1) for a, sec, ms in probes], rs

    def test_frame_outside_the_lifetime_is_in_no_module(self):
        # Tools-B2, path without shared ranges: old.dll is mapped from 1 s to 2 s and nothing else uses the range.
        P = Timeline.PLUG
        ev = base_events() + [
            ev_image(PID, P, 0x1000, '\\x\\old.dll', typ=10, ts=at(1)), ev_image(PID, P, 0x1000, '\\x\\old.dll', typ=2, ts=at(2)),
            ev_sample(at(0), T_GPU, P+0x10), ev_sample(at(3), T_OTHER, 0)]
        got, rs = self._frames_at(ev, [(P+0x10, 0, 0), (P+0x10, 1, 500), (P+0x10, 2, 0), (P+0x10, 3, 0)])
        self.assertEqual(rs.shared, 0)
        self.assertEqual(got, [dj.NO_MODULE, 'old.dll+0x10', dj.NO_MODULE, dj.NO_MODULE])   # before, alive, at the unload, after

    def test_frame_in_the_gap_between_two_loads_is_in_no_module(self):
        # Tools-B2, path with a reused range: a.dll 1 s to 2 s, b.dll from 4 s; at 3 s nothing is mapped, and at 5 s only b.
        P = Timeline.PLUG
        ev = base_events() + [
            ev_image(PID, P, 0x1000, '\\x\\a.dll', typ=10, ts=at(1)), ev_image(PID, P, 0x1000, '\\x\\a.dll', typ=2, ts=at(2)),
            ev_image(PID, P, 0x1000, '\\x\\b.dll', typ=10, ts=at(4)), ev_image(PID, P, 0x1000, '\\x\\b.dll', typ=2, ts=at(6)),
            ev_sample(at(0), T_GPU, P+0x10), ev_sample(at(7), T_OTHER, 0)]
        got, rs = self._frames_at(ev, [(P+0x10, 0, 0), (P+0x10, 1, 500), (P+0x10, 3, 0), (P+0x10, 5, 0), (P+0x10, 7, 0)])
        self.assertEqual(rs.shared, 1)
        self.assertEqual(got, [dj.NO_MODULE, 'a.dll+0x10', dj.NO_MODULE, 'b.dll+0x10', dj.NO_MODULE])   # before, a, gap, b, after b

    def test_overlap_from_another_base_and_reload(self):
        P = Timeline.PLUG
        ev = base_events() + [
            ev_image(PID, P, 0x4000, '\\x\\big.dll', typ=10, ts=at(0)), ev_image(PID, P, 0x4000, '\\x\\big.dll', typ=2, ts=at(1)),
            ev_image(PID, P+0x1000, 0x1000, '\\x\\small.dll', typ=10, ts=at(2)),
            ev_image(PID, P+0x1000, 0x1000, '\\x\\small.dll', typ=2, ts=at(3)),
            ev_image(PID, P+0x1000, 0x1000, '\\x\\small.dll', typ=10, ts=at(4)),     # same image again: a list in info
            ev_sample(at(0, 5), T_GPU, P+0x1010), ev_sample(at(2, 5), T_GPU, P+0x1010), ev_sample(at(4, 5), T_GPU, P+0x1010),
            ev_sample(at(5), T_OTHER, 0)]
        out, _ = run(ev)
        self.assertEqual({f: e['samples'] for f, e in by_f(out['top_self']).items()}, {'big.dll+0x1010': 1, 'small.dll+0x10': 2})
        self.assertEqual([(e['loaded_s'], e.get('unloaded_s')) for e in out['modules']['info']['small.dll']], [(1.995, 2.995), (3.995, None)])

    def test_image_replaced_without_unload_is_counted(self):
        P = Timeline.PLUG
        ev = base_events() + [ev_image(PID, P, 0x1000, '\\x\\one.dll', typ=3), ev_image(PID, P, 0x1000, '\\x\\two.dll', typ=4, ts=at(2)),
                              ev_sample(at(0, 5), T_GPU, P+0x10), ev_sample(at(2, 5), T_GPU, P+0x10), ev_sample(at(3), T_OTHER, 0)]
        out, tr = run(ev)
        self.assertEqual(sorted(by_f(out['top_self'])), ['one.dll+0x10', 'two.dll+0x10'])
        self.assertEqual(tr.counts['image_birth_unknown'], 1)

    def test_debug_record_without_image_is_counted(self):
        _, tr = run(scenario() + [ev_dbgid(PID, 0x123000, GUID_EXE, 1, 'x.pdb')])
        self.assertEqual(tr.counts['debug_record_without_image'], 1)

class Processes(unittest.TestCase):
    def test_reused_pid_follows_its_owner_in_time(self):
        # pid 300 is another program for the first second, then a second vibeden.exe that outlives the first one.
        ev = base_events() + [
            ev_process(300, 'old.exe'), ev_thread(300, 31, 'o'), ev_sample(at(0, 5), 31, EXE+0x1000),
            ev_process(300, 'old.exe', typ=2, ts=at(1)),
            ev_process(300, 'vibeden.exe', 'second', typ=1, ts=at(2)), ev_thread(300, 32, 'n', typ=1, ts=at(2)),
            ev_image(300, EXE, 0x10000, '\\x\\vibeden.exe', typ=10, ts=at(2)),
            ev_sample(at(2, 5), 32, EXE+0x1000), ev_sample(at(2, 6), 32, EXE+0x1000), ev_sample(at(3), T_OTHER, 0)]
        out, _ = run(ev)
        self.assertEqual((out['meta']['pid'], out['meta']['cmd'], out['meta']['samples_process']), (300, 'second', 2))
        self.assertEqual(by_f([{'f': o['name'], **o} for o in out['other_processes']])['old.exe']['samples'], 1)
        self.assertEqual(out['meta']['reused_during_capture']['process_ids'], 1)

    def test_output_does_not_depend_on_hash_order(self):
        import subprocess
        code = ('import sys, json; sys.path.insert(0, %r); import test_diagsession_json as t; '
                'print(json.dumps(t.run(t.scenario())[0]))' % os.path.dirname(os.path.abspath(__file__)))
        outs = {subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                               env=dict(os.environ, PYTHONHASHSEED=str(h))).stdout for h in (1, 2, 3, 4)}
        self.assertEqual(len(outs), 1)

class Load(unittest.TestCase):
    def events(self):
        ev = base_events()
        for sec in range(10):
            n_gpu = 30 if sec in (4, 5) else 10               # GPUBack triples for two seconds
            for k in range(10): ev.append(ev_sample(at(sec, k), T_CPU, EXE+0x1000))
            for k in range(n_gpu): ev.append(ev_sample(at(sec, 100+k), T_GPU, EXE+0x2000))
        ev.append(ev_sample(at(10), T_OTHER, 0))
        return ev

    def test_only_deviations_are_kept(self):
        out, _ = run(self.events())
        l = out['load_over_time']
        self.assertEqual((l['steady_cores_busy'], l['max_cores_busy']), (0.02, 0.04))
        self.assertEqual(len(l['deviations']), 1)
        d = l['deviations'][0]
        self.assertEqual((d['from_s'], d['to_s'], d['vs_steady_pct']), (4, 6, 100.0))
        self.assertEqual(d['threads'], [{'tid': T_GPU, 'name': 'GPUBack', 'delta_cores': 0.02}])
        self.assertNotIn('timeline_samples_per_s', out)

    def test_window(self):
        out, _ = run(self.events(), window=(4.0, 6.0))
        m = out['meta']
        self.assertEqual((m['window_s'], m['samples_process'], m['avg_cores_busy']), ([4.0, 6.0], 80, 0.04))
        self.assertEqual(by_f(out['top_self'])['vibeden.exe+0x2000']['pct'], 75.0)
        self.assertEqual(len(out['load_over_time']['deviations']), 1)          # still the whole capture
        with self.assertRaises(SystemExit): run(self.events(), window=(6.0, 4.0))

class Cli(unittest.TestCase):
    def test_package_in_json_out(self):
        with tempfile.TemporaryDirectory() as d:
            pkg = os.path.join(d, 'r.diagsession')
            with zipfile.ZipFile(pkg, 'w') as z:
                z.writestr('metadata.xml', '<Package/>'); z.writestr('abc/sc.user_aux.etl', etl(scenario()))
            err = io.StringIO(); old = sys.stderr; sys.stderr = err
            try: dj.main([pkg, '--no-symbols'])
            finally: sys.stderr = old
            with open(os.path.join(d, 'r.json'), encoding='utf-8') as f: out = json.load(f)
            self.assertEqual(out['meta']['samples_process'], 8)
            self.assertIn('--no-symbols', out['meta']['symbols'])
            self.assertEqual(out['meta']['parse']['events'], {'classic': 1})
            self.assertIn('8 samples', err.getvalue())
            with zipfile.ZipFile(pkg, 'w') as z: z.writestr('metadata.xml', '<Package/>')
            with self.assertRaises(SystemExit): dj.main([pkg])

if __name__ == '__main__':
    unittest.main(verbosity=1)
