#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of frame_trace.py against traces built here and one file that the emulator's writer made.

Run: python -I tools/frame-trace/test_frame_trace.py
"""
import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frame_trace as ft  # noqa: E402

# Not the emulator's numbers: the reader has to take every kind from the file's header.
KINDS = {21: 'idle', 22: 'op', 23: 'wait_stage', 24: 'present', 25: 'guest_submit', 26: 'front_submit',
         27: 'data_batch_end', 28: 'back_batch_end', 29: 'gate_wait', 30: 'gate_hold', 31: 'guest_run',
         32: 'guest_halt', 33: 'guest_call_arg', 34: 'front_take'}
ID = {name: number for number, name in KINDS.items()}
MS = 1_000_000
RUN = 1_766_900_000_000


def text(value):
    raw = value.encode('utf-8')
    return struct.pack('<I', len(raw)) + raw


def write(directory, thread, labels, events, run=RUN, number=0):
    """events: (ms, phase, kind name, value)."""
    body = b'VRFTRACE' + struct.pack('<IQ', 1, run) + text(thread)
    body += struct.pack('<I', len(KINDS)) + b''.join(struct.pack('<H', n) + text(name) for n, name in KINDS.items())
    body += struct.pack('<I', len(labels)) + b''.join(text(label) for label in labels)
    body += struct.pack('<Q', len(events))
    for ms, phase, kind, value in events:
        body += struct.pack('<QQQ', int(ms * MS), (phase << 32) | ID[kind], value)
    path = os.path.join(directory, f'{thread}-{number}.vrft')
    with open(path, 'wb') as fh:
        fh.write(body)
    return path


def span(start, end, kind, value=0):
    return [(start, ft.BEGIN, kind, value), (end, ft.END, kind, 0)]


def op(start, end, label):
    return [(start, ft.BEGIN_LABELLED, 'op', label), (end, ft.END, 'op', 0)]


def point(ms, kind, value=0):
    return [(ms, ft.POINT, kind, value)]


def session(directory):
    """Two frames of 10 ms: presents at 0, 10 and 20 ms."""
    write(directory, 'viberden-vk-maxwell3d', [],
          point(0, 'present') + point(10, 'present') + point(20, 'present'))
    hold = (4396 << 40) | 524_300
    wait = (2667 << 40) | 55_000
    data = (op(1, 4, 0)[:1] + span(2, 3, 'wait_stage', 100) + point(3, 'gate_hold', hold) + op(1, 4, 0)[1:]
            + span(4, 6, 'idle') + op(6, 7, 1) + point(6.5, 'data_batch_end', 99) + point(6.5, 'gate_wait', wait)
            + point(7, 'data_batch_end', 100) + op(11, 12, 0) + span(12, 20, 'idle'))
    write(directory, 'viberden-gpu-back', ['DrawBase', 'ClearSurface'], data)
    write(directory, 'viberden-gpu-image', [], span(0, 7.5, 'idle') + point(7.5, 'back_batch_end', 100))
    write(directory, 'viberden-gpu-front', [],
          span(0, 5.2, 'idle') + point(5.2, 'front_take', 0) + point(5.2, 'front_submit', 100))
    core = (span(0, 2, 'guest_run', 5) + point(2, 'guest_halt', (5 << 32) | 0x0b) + point(2, 'guest_call_arg', 20_000)
            + span(2.5, 3, 'guest_run', 5) + point(3, 'guest_halt', (5 << 32) | ft.NOT_A_CALL)
            + span(3, 5, 'guest_run', 7) + point(5, 'guest_halt', (7 << 32) | 0x18) + point(5, 'guest_call_arg', 1)
            + point(5.1, 'guest_submit'))
    write(directory, 'viberden-cpu-0', [], core)
    return ft.load(directory)


def printed(command, *args):
    out = io.StringIO()
    command(*args, out=out)
    return out.getvalue()


class FrameTraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.threads = session(self.tmp.name)
        self.by_role = {th.role(): th for th in self.threads}

    def tearDown(self):
        self.tmp.cleanup()

    def test_frames_run_from_one_present_to_the_next(self):
        self.assertEqual(ft.frames(self.threads), [(0, 10 * MS), (10 * MS, 20 * MS)])

    def test_time_inside_a_nested_span_belongs_to_the_inner_one(self):
        split = self.by_role['gpu-back'].split(0, 20 * MS)
        self.assertEqual(dict(split), {'DrawBase': 3 * MS, 'wait_stage': 1 * MS, 'idle': 10 * MS,
                                       'ClearSurface': 1 * MS, 'between': 4 * MS})
        # A slice cuts the spans that cross its ends.
        self.assertEqual(dict(self.by_role['gpu-back'].split(int(2.5 * MS), int(4.5 * MS))),
                         {'wait_stage': MS // 2, 'DrawBase': 1 * MS, 'idle': MS // 2})

    def test_summary_gives_each_stage_per_frame(self):
        text_out = printed(ft.summary, self.threads)
        self.assertIn('2 frames, mean 10.00 ms', text_out)
        back = text_out[text_out.index('gpu-back'):text_out.index('gpu-front')]
        self.assertRegex(back, r'idle\s+5\.00\s+1\.0 per frame')
        self.assertRegex(back, r'DrawBase\s+1\.50\s+1\.0 per frame')
        self.assertRegex(back, r'wait_stage\s+0\.50\s+0\.5 per frame')
        self.assertRegex(back, r'between\s+2\.00\n')
        self.assertIn('guest cores: 1, running guest code 2.25 ms per frame in all', text_out)
        self.assertIn('guest_submit 0.5', text_out)
        self.assertIn('present 1.0', text_out)

    def test_gantt_draws_guest_threads_and_stages_slot_by_slot(self):
        rows = dict(line.split('|')[:2] for line in printed(ft.gantt, self.threads, 0, 1.0).splitlines()
                    if line.count('|') >= 2)
        rows = {name.strip(): row for name, row in rows.items()}
        self.assertEqual(rows['gpu-back'], ' dWd..c---')
        self.assertEqual(rows['guest 5'], 'rrsppppppp')
        self.assertEqual(rows['guest 7'], '   rr1yyyy')
        # A slot shows what the thread did in the part of it that has a span.
        self.assertEqual(rows['gpu-image'], '........  ')

    def test_the_last_column_of_a_row_ends_with_the_frame(self):
        # The second frame is 10 ms; with columns of 3 ms the fourth one is 1 ms long. An operation that
        # the Data stage runs only after the frame is over is no part of any column.
        os.remove(os.path.join(self.tmp.name, 'viberden-gpu-back-0.vrft'))
        write(self.tmp.name, 'viberden-gpu-back', ['DrawBase', 'OnlyLater'],
              op(11, 11.5, 0) + span(12, 19.2, 'idle') + op(19.2, 19.9, 0) + op(20.05, 21.9, 1))
        os.remove(os.path.join(self.tmp.name, 'viberden-cpu-0-0.vrft'))
        write(self.tmp.name, 'viberden-cpu-0', [],
              span(10, 11, 'guest_run', 5) + span(19, 19.5, 'guest_run', 5) + span(20, 22, 'guest_run', 7))
        threads = ft.load(self.tmp.name)
        text_out = printed(ft.gantt, threads, 1, 3.0)
        rows = {line.split('|')[0].strip(): line.split('|')[1] for line in text_out.splitlines()
                if line.count('|') >= 2}
        # The last column is the frame's last millisecond, where the stage drew for 0.7 ms.
        self.assertEqual(rows['gpu-back'], '...d')
        self.assertNotIn('OnlyLater', text_out)
        lines = printed(ft.cores, threads, 1, 3.0).splitlines()
        # Thread 5 ran half of that last millisecond; thread 7 runs only after the frame.
        self.assertEqual(lines[1], 'cpu-0       |A..A|')
        self.assertEqual(lines[2], '            |3005|')
        self.assertIn('A=5', lines[3])
        self.assertNotIn('=7', lines[3])
        for command in (ft.gantt, ft.cores):
            for slot_ms in (0, -1.0, float('nan')):
                with self.assertRaises(SystemExit) as raised:
                    command(threads, 1, slot_ms, out=io.StringIO())
                self.assertIn('above zero', str(raised.exception))

    def test_cores_show_which_guest_thread_each_core_runs(self):
        lines = printed(ft.cores, self.threads, 0, 1.0).splitlines()
        self.assertEqual(lines[1], 'cpu-0       |AAABB.....|')
        self.assertEqual(lines[2], '            |9959900000|')
        self.assertIn('A=5  B=7', lines[3])

    def handover_rows(self, *args):
        lines = printed(ft.handovers, self.threads, *args).splitlines()[2:]
        return [[cell.split() for cell in line.split('|')] for line in lines]

    def test_handovers_follow_each_submit_through_the_stages(self):
        # A second frame: the Front is late, so submits wait for it and it takes them in order.
        os.remove(os.path.join(self.tmp.name, 'viberden-gpu-front-0.vrft'))
        write(self.tmp.name, 'viberden-gpu-front', [],
              point(5.2, 'front_take', 0) + point(5.2, 'front_submit', 100)
              + point(15, 'front_take', 1) + point(15, 'front_submit', 140)
              + point(15.5, 'front_take', 2) + point(15.5, 'front_submit', 140)
              + point(18, 'front_take', 3) + point(18, 'front_submit', 170)
              + point(18.6, 'front_take', 4)
              + point(18.8, 'front_take', 5) + point(18.8, 'front_submit', 175))
        write(self.tmp.name, 'viberden-cpu-1', [],
              span(11, 14, 'guest_run', 9) + point(12, 'guest_submit', 1) + point(13, 'guest_submit', 2)
              + point(14, 'guest_halt', (9 << 32) | 0x18) + point(14, 'guest_call_arg', 1)
              + span(16, 19.8, 'guest_run', 9) + point(17, 'guest_submit', 3) + point(18.5, 'guest_submit', 4)
              + point(18.7, 'guest_submit', 5) + point(19.5, 'guest_submit', 6))
        write(self.tmp.name, 'viberden-gpu-image', [], point(7.5, 'back_batch_end', 100)
              + point(16.5, 'back_batch_end', 139) + point(19, 'back_batch_end', 150)
              + point(19.5, 'back_batch_end', 170))
        self.threads = ft.load(self.tmp.name)
        self.assertEqual(self.handover_rows(), [
            # 40 operations (100 to 140); the Data stage wrote no batch end at or after 140 in the window.
            [['0', '10.0'], ['5.1', '7'], ['5.2', '40'], ['?'], ['19.0']],
            # Handed over at 12 ms and taken at 15: nothing of its own, so there is nothing to end.
            [['1', '10.0'], ['2.0', '9'], ['5.0', '0'], ['-'], ['-']],
            [['1', '10.0'], ['3.0', '9'], ['5.5', '30'], ['?'], ['9.5']],
            # Five operations, and no stage ended a batch with the last of them in the window.
            [['1', '10.0'], ['7.0', '9'], ['8.0', '5'], ['?'], ['?']],
            # Taken, and the next one was taken before any command of this one started.
            [['1', '10.0'], ['8.5', '9'], ['8.6', '0'], ['-'], ['-']],
            # The last start of the window: what follows it is not in the trace.
            [['1', '10.0'], ['8.7', '9'], ['8.8', '?'], ['?'], ['?']],
            # Handed over and not taken before the window closed.
            [['1', '10.0'], ['9.5', '9'], ['?', '?'], ['?'], ['?']],
        ])
        self.assertEqual(self.handover_rows(1), self.handover_rows()[1:])

    def test_a_directory_with_two_runs_is_read_for_its_latest(self):
        # An older run left a file of another thread and one of the same thread under another number.
        write(self.tmp.name, 'viberden-gpu-older', [], point(3, 'present') + point(4, 'present'), run=RUN - 5000)
        write(self.tmp.name, 'viberden-vk-maxwell3d', [], point(1, 'present') + point(2, 'present'),
              run=RUN - 5000, number=7)
        note = io.StringIO()
        threads = ft.load(self.tmp.name, note=note)
        self.assertEqual({th.run for th in threads}, {RUN})
        self.assertEqual(sorted(th.role() for th in threads), sorted(self.by_role))
        self.assertEqual(ft.frames(threads), [(0, 10 * MS), (10 * MS, 20 * MS)])
        self.assertIn('holds 2 runs', note.getvalue())
        self.assertIn(f'run {RUN}', note.getvalue())
        self.assertIn('5 files) and leaving 2 older files alone', note.getvalue())
        # One run alone needs no line.
        with tempfile.TemporaryDirectory() as one:
            write(one, 'viberden-vk-maxwell3d', [], point(0, 'present'))
            ft.load(one, note=note)
        self.assertEqual(note.getvalue().count('\n'), 1)

    def test_a_frame_that_is_not_in_the_window_is_an_error(self):
        for command, args in ((ft.gantt, (2,)), (ft.cores, (2,)), (ft.handovers, (2,)), (ft.gantt, (-1,))):
            with self.assertRaises(SystemExit) as raised:
                command(self.threads, *args, out=io.StringIO())
            self.assertIn('the window holds frames 0 to 1', str(raised.exception))
        self.assertIn('frame 1:', printed(ft.gantt, self.threads, 1))

    def test_gate_lists_long_holds_and_waits_by_thread_and_line(self):
        text_out = printed(ft.gate, self.threads)
        holds, waits = text_out.split('coherence gate, long waits')
        self.assertRegex(holds, r'gpu-back\s+4396\s+0\.5\s+0\.26\s+524\.3')
        self.assertRegex(waits, r'gpu-back\s+2667\s+0\.5\s+0\.03\s+55\.0')

    def test_guest_gives_run_time_and_what_each_thread_waits_after(self):
        text_out = printed(ft.guest, self.threads)
        self.assertRegex(text_out, r'\n\s+5\s+run\s+1\.25\s+preempted 8\.5\s+sleep 0\.2')
        self.assertRegex(text_out, r'\n\s+7\s+run\s+1\.00\s+wait_sync 7\.5')
        self.assertRegex(text_out, r'under 0\.1 ms\s+0\.5\s+0\.010\s+0\.250')
        self.assertNotIn('yield', text_out)

    def test_sleeps_are_classed_by_the_time_asked_for(self):
        def class_of(ns):
            return next(name for limit, name in ft.SLEEPS if ns < limit)
        self.assertEqual([class_of(ns) for ns in (-1, 0, 1, 99_999, 100_000, 999_999, 1_000_000, 1_999_999,
                                                  2_000_000, 10**12)],
                         ['yield', 'yield', 'under 0.1 ms', 'under 0.1 ms', 'under 1 ms', 'under 1 ms', '1 to 2 ms',
                          '1 to 2 ms', '2 ms or more', '2 ms or more'])

    def test_a_call_without_a_name_shows_its_number(self):
        self.assertEqual(ft.call_name(0x0b), 'sleep')
        self.assertEqual(ft.call_name(0x7f), 'svc_0x7f')

    def test_a_guest_row_shows_another_call_with_its_own_letter(self):
        write(self.tmp.name, 'viberden-cpu-2', [],
              span(0, 1, 'guest_run', 8) + point(1, 'guest_halt', (8 << 32) | 0x35) + span(4, 5, 'guest_run', 8))
        row = [line for line in printed(ft.gantt, ft.load(self.tmp.name), 0, 1.0).splitlines()
               if line.startswith('guest 8')]
        # Away after a call without a letter of its own, then after a run that no call ended.
        self.assertEqual(row, ['guest 8     |rooorppppp| ran 2.0 ms'])

    def test_operations_get_distinct_letters_and_fixed_states_keep_theirs(self):
        letter = ft.letters({'idle': 5, 'DrawBase': 4, 'DrawDelta': 3, 'wait_stage': 2, 'between': 1})
        self.assertEqual((letter['idle'], letter['wait_stage'], letter['between']), ('.', 'W', '-'))
        # The capitals come first, then the other letters of the name.
        self.assertEqual((letter['DrawBase'], letter['DrawDelta']), ('d', 'r'))
        # The larger amount chooses first.
        letter = ft.letters({'DrawBase': 1, 'DrawDelta': 9, 'ResidentDrawAsync': 5})
        self.assertEqual((letter['DrawDelta'], letter['ResidentDrawAsync'], letter['DrawBase']), ('d', 'r', 'b'))
        # 57 symbols are free for operations; past them the smallest amounts share one.
        names = [f'op{i:02d}' for i in range(59)]
        letter = ft.letters({name: 100 - i for i, name in enumerate(names)})
        first = [letter[name] for name in names[:57]]
        self.assertEqual(len(set(first)), 57)
        self.assertFalse(set(first) & (set(ft.FIXED.values()) | {'?'}))
        self.assertEqual((letter[names[57]], letter[names[58]]), ('?', '?'))

    def test_a_cut_file_and_an_empty_directory_are_errors(self):
        path = os.path.join(self.tmp.name, 'viberden-gpu-back-0.vrft')
        with open(path, 'rb') as fh:
            whole = fh.read()
        with open(path, 'wb') as fh:
            fh.write(whole[:-8])
        with self.assertRaises(ValueError):
            ft.Thread(path)
        with open(path, 'wb') as fh:
            fh.write(b'NOTTRACE' + whole[8:])
        with self.assertRaises(ValueError):
            ft.Thread(path)
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(SystemExit):
                ft.load(empty)

    def test_a_window_without_a_whole_frame_is_an_error(self):
        with tempfile.TemporaryDirectory() as one:
            write(one, 'viberden-vk-maxwell3d', [], point(0, 'present'))
            with self.assertRaises(SystemExit):
                ft.summary(ft.load(one), out=io.StringIO())

    def test_the_file_that_the_emulator_writes_reads_as_written(self):
        # The emulator's own test holds its writer to these same bytes.
        thread = ft.Thread(os.path.join(HERE, 'fixture.vrft'))
        self.assertEqual(thread.name, 'viberden-gpu-back')
        self.assertEqual(thread.run, 1_766_800_000_000)
        self.assertEqual(thread.points, [(5000, 'present', 0),
                                         (6500, 'gate_hold', (4396 << ft.SLOW_NS_BITS) | 524_300),
                                         (9500, 'guest_halt', (3 << 32) | ft.NOT_A_CALL), (10000, 'present', 0)])
        self.assertEqual(thread.segments, [(1000, 3000, 'DrawBase'), (3000, 4000, 'idle'),
                                           (4000, 6000, 'between'), (6000, 9000, 'ClearSurface')])
        self.assertEqual(thread.spans, [(1000, 3000, 'op', 'DrawBase', 0), (3000, 4000, 'idle', 'idle', 0),
                                        (6000, 9000, 'op', 'ClearSurface', 1)])

    def test_an_event_that_the_format_does_not_have_is_an_error_that_names_the_file(self):
        for events, why in (([(1, 7, 'idle', 0)], 'phase 7'),
                            ([(1, ft.BEGIN_LABELLED, 'op', 2)], 'label 2 of 2')):
            with tempfile.TemporaryDirectory() as directory:
                path = write(directory, 'viberden-gpu-back', ['DrawBase', 'ClearSurface'], events)
                with self.assertRaises(ValueError) as raised:
                    ft.load(directory)
                self.assertIn(why, str(raised.exception))
                self.assertIn(path, str(raised.exception))
                # Run as a program it ends with one line, not with a traceback.
                with self.assertRaises(SystemExit) as raised:
                    ft.main(['frame_trace.py', directory, 'summary'])
                self.assertIn('cannot read the trace', str(raised.exception))
                self.assertIn(why, str(raised.exception))

    def test_a_file_whose_header_cannot_be_read_is_named_and_left_out(self):
        for junk in (b'', b'VRFTRACE', b'NOTATRACE' + bytes(40)):
            with open(os.path.join(self.tmp.name, 'viberden-junk-9.vrft'), 'wb') as fh:
                fh.write(junk)
            note = io.StringIO()
            threads = ft.load(self.tmp.name, note=note)
            self.assertEqual(sorted(th.role() for th in threads), sorted(self.by_role))
            self.assertIn('left out', note.getvalue())
            self.assertIn('viberden-junk-9.vrft', note.getvalue())
        # A directory with nothing else is an error.
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, 'viberden-junk-9.vrft'), 'wb') as fh:
                fh.write(b'')
            with self.assertRaises(SystemExit) as raised:
                ft.load(directory, note=io.StringIO())
            self.assertIn('no frame trace file', str(raised.exception))

    def test_arguments_that_are_no_numbers_end_with_one_line(self):
        for argv, why in ((['gantt', 'first'], "the frame has to be a number, not 'first'"),
                          (['cores', '0', 'wide'], "the length of a column in ms has to be a number, not 'wide'"),
                          (['handovers', '1.5'], "the frame has to be a number, not '1.5'")):
            with self.assertRaises(SystemExit) as raised:
                ft.main(['frame_trace.py', self.tmp.name] + argv)
            self.assertEqual(str(raised.exception), why)
        # A command that is not one, or that lacks its frame, prints the usage and nothing else.
        usage = io.StringIO()
        with contextlib.redirect_stderr(usage):
            self.assertEqual(ft.main(['frame_trace.py', self.tmp.name, 'gantt']), 2)
            self.assertEqual(ft.main(['frame_trace.py', self.tmp.name, 'nothing']), 2)
        self.assertEqual(usage.getvalue().count('usage: frame_trace.py'), 2)

    def test_every_kind_that_the_reader_names_is_one_that_the_emulator_writes(self):
        written = ft.Thread(os.path.join(HERE, 'fixture.vrft')).kinds
        self.assertEqual(sorted(set(ft.USED_KINDS) - written), [])
        self.assertEqual(sorted(set(ft.FIXED) - set(ft.USED_KINDS)), ['between'])


if __name__ == '__main__':
    unittest.main()
