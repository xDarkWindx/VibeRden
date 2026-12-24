"""Stops random threads of one process for random times, as a busy PC does at the worst moments.

    python shake.py <pid> <seconds> [longest stop in ms] [seed]

Only the given process is touched, and every thread is let go again before the program ends.
"""

import ctypes
import random
import sys
import time
from ctypes import wintypes

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
THREAD_SUSPEND_RESUME = 0x0002
TH32CS_SNAPTHREAD = 0x00000004


class ThreadEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", wintypes.LONG),
        ("tpDeltaPri", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
    ]


kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
kernel32.OpenThread.restype = wintypes.HANDLE
for name in ("SuspendThread", "ResumeThread", "CloseHandle"):
    getattr(kernel32, name).argtypes = [wintypes.HANDLE]


def threads_of(pid):
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    entry = ThreadEntry()
    entry.dwSize = ctypes.sizeof(entry)
    found = []
    more = kernel32.Thread32First(snapshot, ctypes.byref(entry))
    while more:
        if entry.th32OwnerProcessID == pid:
            found.append(entry.th32ThreadID)
        more = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
    kernel32.CloseHandle(snapshot)
    return found


def main():
    pid, seconds = int(sys.argv[1]), float(sys.argv[2])
    longest = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.01
    dice = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    end = time.monotonic() + seconds
    stops, ids, looked = 0, [], 0.0
    while time.monotonic() < end:
        if time.monotonic() - looked > 0.5:
            ids, looked = threads_of(pid), time.monotonic()
            if not ids:
                break
        handle = kernel32.OpenThread(THREAD_SUSPEND_RESUME, False, dice.choice(ids))
        if not handle:
            continue
        if kernel32.SuspendThread(handle) != 0xFFFFFFFF:
            try:
                time.sleep(dice.random() ** 3 * longest)
            finally:
                kernel32.ResumeThread(handle)
            stops += 1
        kernel32.CloseHandle(handle)
        time.sleep(dice.random() * 0.002)
    print(f"shake: {stops} stops in {len(ids)} threads")


main()
