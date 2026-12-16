#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of etl_ledger.py against a synthetic ETL built here. Run: python -I tools/etl-ledger/test_etl_ledger.py"""
import io
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etl_ledger as el  # noqa: E402

FREQ = 2_500_000  # not 10 MHz, so a frequency that is not read shows
PID, OTHER, MAIN, WORK = 100, 200, 11, 12
READY = 1


def system(hook, ms, payload):
    body = struct.pack('<HBBHHIIqII', 2, 2, 0xC0, 32 + len(payload), hook, 0, 0, at(ms), 0, 0) + payload
    return body + bytes(-len(body) % 8)


def at(ms):
    return ms * FREQ // 1000


def header():
    payload = bytearray(280)
    struct.pack_into('<q', payload, 256, FREQ)
    return system(0, 0, bytes(payload))


def process(pid, name):
    return system(0x303, 0, struct.pack('<QI', 0, pid) + bytes(24) + name.encode() + b'\0')


def thread(pid, tid, name):
    return system(0x503, 0, struct.pack('<II', pid, tid) + bytes(64) + name.encode('utf-16-le') + bytes(2))


def switch(ms, new, old, state=el.WAITING):
    return system(0x524, ms, struct.pack('<IIbbBbbbb', new, old, 0, 0, 0, 0, 0, 0, state) + bytes(7))


def ready(ms, tid):
    return system(0x532, ms, struct.pack('<II', tid, 0))


def buffer(cpu, *events):
    body = b''.join(events)
    head = bytearray(0x48)
    struct.pack_into('<II', head, 0, 0x1000, 0x48 + len(body))
    head[0x28] = cpu
    return bytes(head) + body + bytes(0x1000 - 0x48 - len(body))


def names():
    return [header(), process(PID, 'viberden-cli.exe'), process(OTHER, 'other.exe'),
            thread(PID, MAIN, 'main'), thread(PID, WORK, 'worker')]


def scenario():
    """main runs 0-10 ms, waits for worker 10-40, runs 40-50; worker runs 12-20, waits for an interrupt 20-30 and
    runs 30-42, so it overlaps main for 2 ms."""
    return (buffer(0, *names(), switch(0, MAIN, 0), switch(10, 0, MAIN), switch(40, MAIN, 0), switch(50, 0, MAIN))
            + buffer(1, switch(12, WORK, 0), switch(20, 0, WORK), ready(30, WORK), switch(30, WORK, 0),
                     ready(40, MAIN), switch(42, 0, WORK)))


class Report(unittest.TestCase):
    def test_waits_and_overlap(self):
        text = el.report(el.read_events(scenario()), 'viberden')
        self.assertIn('main (tid 11): 0.05 s from 0.00 s; on the CPU 40.0%, waiting 60.0% in 1 waits', text)
        self.assertIn('1 waits of   30.000 ms  ended by worker', text)
        self.assertIn('worker (tid 12): 0.03 s from 0.01 s; on the CPU 66.7%, waiting 33.3% in 1 waits', text)
        self.assertIn('1 waits of   10.000 ms  ended by interrupt/timer', text)
        self.assertIn('  6.7%     0.00 s  both on the CPU', text)   # 2 of the 30 ms both existed
        self.assertIn(' 60.0%     0.02 s  only worker', text)
        self.assertIn(' 33.3%     0.01 s  neither', text)

    def test_preemption_is_not_a_wait(self):
        data = buffer(0, *names(), switch(0, MAIN, 0), switch(10, 0, MAIN, READY), switch(40, MAIN, 0),
                      switch(50, 0, MAIN))
        self.assertIn('waiting 0.0% in 0 waits', el.report(el.read_events(data), 'viberden'))

    def test_threads_below_one_percent_are_left_out(self):
        data = buffer(0, *names(), switch(0, MAIN, 0), switch(1000, WORK, MAIN), switch(1001, 0, WORK))
        text = el.report(el.read_events(data), 'viberden')
        self.assertIn('main (tid 11)', text)
        self.assertNotIn('worker', text)

    def test_window(self):
        text = el.report(el.read_events(scenario()), 'viberden', from_s=0.041, to_s=0.050)
        self.assertIn('main (tid 11): 0.01 s from 0.04 s; on the CPU 100.0%, waiting 0.0% in 0 waits', text)

    def test_the_process_that_ran_most_is_picked(self):
        data = buffer(0, *names(), process(300, 'viberden-cli.exe'), thread(300, 31, 'other run'),
                      switch(0, 31, 0), switch(1, MAIN, 31), switch(9, 0, MAIN))
        self.assertIn(f'viberden-cli.exe ({PID})', el.report(el.read_events(data), 'viberden'))


class Refusals(unittest.TestCase):
    def test_bad_traces(self):
        for data, why in ((b'PK\3\4' + bytes(200), 'not an uncompressed ETL'),
                          (scenario()[:0x1000 + 0x800], 'not an uncompressed ETL'),
                          (buffer(0, *names()), 'no context switches'),
                          (buffer(0, switch(0, MAIN, 0)), 'no clock frequency')):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                el.read_events(data)

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 't.etl')
            with open(path, 'wb') as f:
                f.write(scenario())
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(el.main([path]), 0)
                self.assertEqual(el.main([path, '--process', 'nobody']), 1)
                self.assertEqual(el.main([path + '.missing']), 1)
            self.assertIn('who waits for whom', out.getvalue())
            self.assertIn("no process named like 'nobody'", err.getvalue())


if __name__ == '__main__':
    unittest.main()
