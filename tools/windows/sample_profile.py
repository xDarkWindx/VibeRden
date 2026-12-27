#!/usr/bin/env python3
"""Sampling profiler for a running viberden-cli (Windows x64, no driver, no administrator rights).

    python tools/windows/sample_profile.py <pid> --seconds 10 [--threads 2 | --name gpu-back] [--callers 12 | --tree 1]

Suspends the busiest threads of the process a few hundred times per second and reports where each one
was, by symbol. `<jit code>` is translated guest code; `<module>` is a module without symbols. For
names inside viberden-cli build with `CARGO_PROFILE_RELEASE_DEBUG=1`; the PDB is looked up next to the
executable and through `--symbols`. The process slows down a little while it is sampled.

`--callers` scans the stack for return addresses instead of unwinding it, so it also works across JIT
code. It can list stale frames: read it as a hint, not as a call tree.

`--tree <percent>` unwinds each stack and prints the functions with what they call, down to those with
`percent` of the samples. A call without a line of its own is inlined or below that. It takes fewer
samples per second, and stacks end at JIT code.
"""

import argparse
import collections
import ctypes as C
import ctypes.wintypes as W
import os
import time

KERNEL = C.WinDLL("kernel32", use_last_error=True)
HELP = C.WinDLL("dbghelp", use_last_error=True)

PROCESS_QUERY_AND_READ = 0x0410
THREAD_SUSPEND_AND_READ = 0x004A
SNAP_THREADS = 4
CONTEXT_CONTROL, CONTEXT_FULL = 0x100001, 0x10000B
CONTEXT_FLAGS_OFFSET, CONTEXT_RSP_OFFSET, CONTEXT_RIP_OFFSET = 0x30, 0x98, 0xF8
CONTEXT_RBP_OFFSET = 0xA0
CONTEXT_BYTES = 1232
STACK_WORDS, TREE_STACK_WORDS = 512, 8192
MACHINE_AMD64, FLAT_ADDRESS, MAX_FRAMES = 0x8664, 3, 96

KERNEL.OpenProcess.restype = KERNEL.OpenThread.restype = W.HANDLE
KERNEL.CreateToolhelp32Snapshot.restype = W.HANDLE
KERNEL.Thread32First.argtypes = KERNEL.Thread32Next.argtypes = [W.HANDLE, C.c_void_p]
KERNEL.SuspendThread.argtypes = KERNEL.ResumeThread.argtypes = [W.HANDLE]
KERNEL.CloseHandle.argtypes = [W.HANDLE]
KERNEL.GetThreadContext.argtypes = [W.HANDLE, C.c_void_p]
KERNEL.GetThreadTimes.argtypes = [W.HANDLE] + [C.c_void_p] * 4
KERNEL.ReadProcessMemory.argtypes = [W.HANDLE, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]
KERNEL.QueryFullProcessImageNameW.argtypes = [W.HANDLE, W.DWORD, C.c_wchar_p, C.c_void_p]
KERNEL.GetThreadDescription.argtypes = [W.HANDLE, C.c_void_p]
KERNEL.GetThreadDescription.restype = C.c_long
KERNEL.LocalFree.argtypes = [C.c_void_p]
HELP.SymInitializeW.argtypes = [W.HANDLE, C.c_wchar_p, W.BOOL]
HELP.SymFromAddr.argtypes = [W.HANDLE, C.c_uint64, C.c_void_p, C.c_void_p]
HELP.SymGetLineFromAddr64.argtypes = [W.HANDLE, C.c_uint64, C.c_void_p, C.c_void_p]
HELP.SymGetModuleBase64.argtypes = [W.HANDLE, C.c_uint64]
HELP.SymGetModuleBase64.restype = C.c_uint64


class ThreadEntry(C.Structure):
    _fields_ = [(name, W.DWORD) for name in ("size", "usage", "tid", "pid", "base", "delta", "flags")]


class SymbolInfo(C.Structure):
    _fields_ = [
        ("size_of_struct", W.ULONG), ("type_index", W.ULONG), ("reserved", C.c_uint64 * 2),
        ("index", W.ULONG), ("size", W.ULONG), ("module_base", C.c_uint64), ("flags", W.ULONG),
        ("value", C.c_uint64), ("address", C.c_uint64), ("register", W.ULONG), ("scope", W.ULONG),
        ("tag", W.ULONG), ("name_length", W.ULONG), ("max_name", W.ULONG), ("name", C.c_char * 512),
    ]


class SourceLine(C.Structure):
    _fields_ = [
        ("size_of_struct", W.DWORD), ("key", C.c_void_p), ("number", W.DWORD),
        ("file", C.c_char_p), ("address", C.c_uint64),
    ]


class Address(C.Structure):
    _fields_ = [("offset", C.c_uint64), ("segment", W.WORD), ("mode", C.c_uint32)]


class StackFrame(C.Structure):
    _fields_ = [
        ("pc", Address), ("back", Address), ("frame", Address), ("stack", Address),
        ("rest", C.c_uint64 * 48),
    ]


READ_MEMORY = C.WINFUNCTYPE(
    W.BOOL, W.HANDLE, C.c_uint64, C.c_void_p, W.DWORD, C.POINTER(W.DWORD))


class Unwinder:
    """Walks a copy of a stack, so its thread runs on in the meantime."""

    def __init__(self, process):
        self.process, self.start, self.copy, self.size = process, 0, 0, 0
        self.read = READ_MEMORY(self.read_memory)
        HELP.StackWalk64.argtypes = [
            W.DWORD, W.HANDLE, W.HANDLE, C.c_void_p, C.c_void_p, READ_MEMORY] + [C.c_void_p] * 3

    def read_memory(self, _process, address, to, size, done):
        at = address - self.start
        if 0 <= at and at + size <= self.size:
            C.memmove(to, self.copy + at, size)
            done[0] = size
            return True
        count = C.c_size_t()
        ok = KERNEL.ReadProcessMemory(self.process, address, to, size, C.byref(count))
        done[0] = count.value
        return bool(ok)

    def walk(self, thread, context, stack, size):
        """Addresses of the frames from the innermost out. Changes `context`."""
        self.start = C.c_uint64.from_address(context + CONTEXT_RSP_OFFSET).value
        self.copy, self.size = C.addressof(stack), size
        frame = StackFrame()
        for part, offset in (
            (frame.pc, CONTEXT_RIP_OFFSET),
            (frame.frame, CONTEXT_RBP_OFFSET),
            (frame.stack, CONTEXT_RSP_OFFSET),
        ):
            part.offset, part.mode = C.c_uint64.from_address(context + offset).value, FLAT_ADDRESS
        found = []
        while len(found) < MAX_FRAMES and HELP.StackWalk64(
            MACHINE_AMD64, self.process, thread, C.byref(frame), context, self.read,
            HELP.SymFunctionTableAccess64, HELP.SymGetModuleBase64, None,
        ):
            if not frame.pc.offset:
                break
            # A return address belongs to the call before it.
            found.append(frame.pc.offset - (1 if found else 0))
        return found


class Calls:
    """A function with the samples that had it at this place of the stack."""

    def __init__(self):
        self.count, self.below = 0, {}

    def add(self, names):
        node = self
        node.count += 1
        for name in names:
            node = node.below.setdefault(name, Calls())
            node.count += 1

    def show(self, total, least, depth=0):
        for name, node in sorted(self.below.items(), key=lambda item: -item[1].count):
            percent = 100 * node.count / total
            if percent < least:
                break
            own = 100 * (node.count - sum(n.count for n in node.below.values())) / total
            print(f"  {percent:5.1f}% {own:5.1f}% {'| ' * depth}{name[:150]}")
            node.show(total, least, depth + 1)


def thread_ids(pid):
    snapshot = KERNEL.CreateToolhelp32Snapshot(SNAP_THREADS, 0)
    entry = ThreadEntry(size=C.sizeof(ThreadEntry))
    found = []
    more = KERNEL.Thread32First(snapshot, C.byref(entry))
    while more:
        if entry.pid == pid:
            found.append(entry.tid)
        more = KERNEL.Thread32Next(snapshot, C.byref(entry))
    KERNEL.CloseHandle(snapshot)
    return found


def thread_name(handle):
    """Name the thread gave itself (`SetThreadDescription`), or an empty string."""
    text = C.c_void_p()
    if KERNEL.GetThreadDescription(handle, C.byref(text)) < 0 or not text.value:
        return ""
    name = C.wstring_at(text.value)
    KERNEL.LocalFree(text)
    return name


def cpu_ms(handle):
    times = [C.c_uint64() for _ in range(4)]
    if not KERNEL.GetThreadTimes(handle, *[C.byref(t) for t in times]):
        return 0.0
    return (times[2].value + times[3].value) / 10_000


class Symbols:
    def __init__(self, process, extra_path):
        image = C.create_unicode_buffer(1024)
        length = W.DWORD(1024)
        KERNEL.QueryFullProcessImageNameW(process, 0, image, C.byref(length))
        paths = [os.path.dirname(image.value)] + ([extra_path] if extra_path else [])
        HELP.SymSetOptions(0x2 | 0x4 | 0x10)  # undecorated names, loaded on demand, with lines
        if not HELP.SymInitializeW(process, ";".join(paths), True):
            raise C.WinError(C.get_last_error())
        self.process, self.names, self.lines = process, {}, {}

    def name(self, address):
        """Symbol at `address`, or None when it is outside every module."""
        if address not in self.names:
            info = SymbolInfo(size_of_struct=88, max_name=500)
            offset = C.c_uint64()
            if not HELP.SymGetModuleBase64(self.process, address):
                name = None
            elif HELP.SymFromAddr(self.process, address, C.byref(offset), C.byref(info)):
                name = info.name.decode("latin1")
            else:
                name = "<module>"
            self.names[address] = name
        return self.names[address]

    def line(self, address):
        """Innermost source line at `address`, inlined code included, or its symbol."""
        if address not in self.lines:
            found = SourceLine(size_of_struct=C.sizeof(SourceLine))
            offset = W.DWORD()
            if HELP.SymGetLineFromAddr64(self.process, address, C.byref(offset), C.byref(found)):
                path = found.file.decode("latin1").replace("\\", "/")
                self.lines[address] = f"{'/'.join(path.split('/')[-3:])}:{found.number}"
            else:
                self.lines[address] = self.name(address)
        return self.lines[address]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pid", type=int)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--threads", type=int, default=1, help="how many of the busiest threads")
    parser.add_argument("--name", action="append", help="sample the threads with this text in their name instead")
    parser.add_argument("--callers", type=int, default=0, help="callers to list for each symbol")
    parser.add_argument("--tree", type=float, help="show the calls with this percentage or more")
    parser.add_argument("--top", type=int, default=20, help="symbols to list for each thread")
    parser.add_argument("--lines", action="store_true", help="count source lines, not symbols")
    parser.add_argument("--symbols", help="extra directory with PDB files")
    args = parser.parse_args()

    process = KERNEL.OpenProcess(PROCESS_QUERY_AND_READ, False, args.pid)
    if not process:
        raise C.WinError(C.get_last_error())
    handles = {t: KERNEL.OpenThread(THREAD_SUSPEND_AND_READ, False, t) for t in thread_ids(args.pid)}
    handles = {t: h for t, h in handles.items() if h}
    before = {t: cpu_ms(h) for t, h in handles.items()}
    time.sleep(1)
    load = sorted(((cpu_ms(h) - before[t], t) for t, h in handles.items()), reverse=True)
    names = {t: thread_name(h) for t, h in handles.items()}
    if args.name:
        targets = [(busy, t) for busy, t in load if any(part in names[t] for part in args.name)]
        if not targets:
            parser.error(f"no thread named like {args.name}: {sorted(set(names.values()))}")
    else:
        targets = load[: args.threads]
    symbols = Symbols(process, args.symbols)

    raw = C.create_string_buffer(CONTEXT_BYTES + 16)
    context = (C.addressof(raw) + 15) & ~15
    flags = C.c_uint32.from_address(context + CONTEXT_FLAGS_OFFSET)
    rsp = C.c_uint64.from_address(context + CONTEXT_RSP_OFFSET)
    rip = C.c_uint64.from_address(context + CONTEXT_RIP_OFFSET)
    stack = (C.c_uint64 * (TREE_STACK_WORDS if args.tree else STACK_WORDS))()
    unwinder = Unwinder(process)
    calls = {t: Calls() for _, t in targets}
    hits = {t: collections.Counter() for _, t in targets}
    callers = {t: collections.Counter() for _, t in targets}
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        for _, tid in targets:
            handle = handles[tid]
            C.memset(context, 0, CONTEXT_BYTES)
            flags.value = CONTEXT_FULL if args.tree else CONTEXT_CONTROL
            if KERNEL.SuspendThread(handle) == 0xFFFFFFFF:
                continue
            # Nothing that may take a lock of the target runs while it is suspended.
            ok = KERNEL.GetThreadContext(handle, context)
            count = C.c_size_t()
            size = C.sizeof(stack) if args.callers or args.tree else 0
            # A stack may end before the copy does.
            while ok and size and not KERNEL.ReadProcessMemory(
                process, rsp.value, stack, size, C.byref(count)
            ):
                size //= 2
            KERNEL.ResumeThread(handle)
            if not ok:
                continue
            here = (symbols.line if args.lines else symbols.name)(rip.value) or "<jit code>"
            hits[tid][here] += 1
            if args.tree:
                frames = unwinder.walk(handle, context, stack, count.value)
                calls[tid].add([symbols.name(at) or "<jit code>" for at in reversed(frames)])
                continue
            above = {symbols.name(stack[i]) for i in range(count.value // 8)} - {None, "<module>"}
            for name in above:
                callers[tid][(here, name)] += 1
        time.sleep(0.001)

    for busy, tid in targets:
        total = max(1, sum(hits[tid].values()))
        print(f"thread {tid} {names[tid]}: {busy / 10:.0f}% of a core, {total} samples")
        if args.tree:
            print("  total   own")
            calls[tid].show(total, args.tree)
            continue
        for name, count in hits[tid].most_common(args.top):
            print(f"  {100 * count / total:5.1f}% {name[:150]}")
            if args.callers and count * 50 >= total:
                near = [(n, c) for (h, n), c in callers[tid].most_common() if h == name]
                for caller, seen in near[: args.callers]:
                    print(f"           {100 * seen / count:3.0f}% on stack: {caller[:130]}")


if __name__ == "__main__":
    main()
