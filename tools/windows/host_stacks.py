#!/usr/bin/env python3
"""Print the native call stack of every thread of a live Windows process.

    python -I tools/windows/host_stacks.py <pid | process-name.exe> [--max-frames N] [--symbol-path DIR]

For host hangs and deadlocks (the guest snapshot in the session log only shows guest threads).
Each thread is suspended only while its stack is walked, then resumed. Symbols come from the PDB
next to the executable (and any --symbol-path); frames without symbols print as `module+0xoffset`.
Uses `dbghelp.dll` from the Windows SDK debuggers when present (newer PDB support), otherwise the
system copy. Read-only: never writes to the target's memory.
"""

import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import sys

TH32CS_SNAPPROCESS = 0x2
TH32CS_SNAPTHREAD = 0x4
TH32CS_SNAPMODULE = 0x8
TH32CS_SNAPMODULE32 = 0x10
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010
THREAD_GET_CONTEXT = 0x0008
THREAD_SUSPEND_RESUME = 0x0002
THREAD_QUERY_LIMITED_INFORMATION = 0x0800
CONTEXT_AMD64 = 0x00100000
CONTEXT_FULL = CONTEXT_AMD64 | 0x1 | 0x2 | 0x8
IMAGE_FILE_MACHINE_AMD64 = 0x8664
SYMOPT_UNDNAME = 0x2
SYMOPT_DEFERRED_LOADS = 0x4
SYMOPT_LOAD_LINES = 0x10
MAX_SYM_NAME = 2000
SDK_DBGHELP = Path(r"C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\dbghelp.dll")


class THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD), ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG),
                ("dwFlags", wintypes.DWORD)]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]


class MODULEENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("th32ModuleID", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("GlblcntUsage", wintypes.DWORD),
                ("ProccntUsage", wintypes.DWORD), ("modBaseAddr", ctypes.c_void_p),
                ("modBaseSize", wintypes.DWORD), ("hModule", wintypes.HMODULE),
                ("szModule", wintypes.WCHAR * 256), ("szExePath", wintypes.WCHAR * 260)]


class M128A(ctypes.Structure):
    _fields_ = [("Low", ctypes.c_uint64), ("High", ctypes.c_int64)]


class CONTEXT(ctypes.Structure):
    # x64 CONTEXT; must be 16-byte aligned (allocated with an aligned buffer below).
    _fields_ = [("P1Home", ctypes.c_uint64), ("P2Home", ctypes.c_uint64),
                ("P3Home", ctypes.c_uint64), ("P4Home", ctypes.c_uint64),
                ("P5Home", ctypes.c_uint64), ("P6Home", ctypes.c_uint64),
                ("ContextFlags", wintypes.DWORD), ("MxCsr", wintypes.DWORD),
                ("SegCs", wintypes.WORD), ("SegDs", wintypes.WORD), ("SegEs", wintypes.WORD),
                ("SegFs", wintypes.WORD), ("SegGs", wintypes.WORD), ("SegSs", wintypes.WORD),
                ("EFlags", wintypes.DWORD),
                ("Dr0", ctypes.c_uint64), ("Dr1", ctypes.c_uint64), ("Dr2", ctypes.c_uint64),
                ("Dr3", ctypes.c_uint64), ("Dr6", ctypes.c_uint64), ("Dr7", ctypes.c_uint64),
                ("Rax", ctypes.c_uint64), ("Rcx", ctypes.c_uint64), ("Rdx", ctypes.c_uint64),
                ("Rbx", ctypes.c_uint64), ("Rsp", ctypes.c_uint64), ("Rbp", ctypes.c_uint64),
                ("Rsi", ctypes.c_uint64), ("Rdi", ctypes.c_uint64), ("R8", ctypes.c_uint64),
                ("R9", ctypes.c_uint64), ("R10", ctypes.c_uint64), ("R11", ctypes.c_uint64),
                ("R12", ctypes.c_uint64), ("R13", ctypes.c_uint64), ("R14", ctypes.c_uint64),
                ("R15", ctypes.c_uint64), ("Rip", ctypes.c_uint64),
                ("FltSave", ctypes.c_byte * 512),
                ("VectorRegister", M128A * 26), ("VectorControl", ctypes.c_uint64),
                ("DebugControl", ctypes.c_uint64), ("LastBranchToRip", ctypes.c_uint64),
                ("LastBranchFromRip", ctypes.c_uint64), ("LastExceptionToRip", ctypes.c_uint64),
                ("LastExceptionFromRip", ctypes.c_uint64)]


class ADDRESS64(ctypes.Structure):
    _fields_ = [("Offset", ctypes.c_uint64), ("Segment", wintypes.WORD), ("Mode", ctypes.c_int)]


class KDHELP64(ctypes.Structure):
    _fields_ = [("Thread", ctypes.c_uint64), ("ThCallbackStack", wintypes.DWORD),
                ("ThCallbackBStore", wintypes.DWORD), ("NextCallback", wintypes.DWORD),
                ("FramePointer", wintypes.DWORD), ("KiCallUserMode", ctypes.c_uint64),
                ("KeUserCallbackDispatcher", ctypes.c_uint64),
                ("SystemRangeStart", ctypes.c_uint64),
                ("KiUserExceptionDispatcher", ctypes.c_uint64), ("StackBase", ctypes.c_uint64),
                ("StackLimit", ctypes.c_uint64), ("BuildVersion", wintypes.DWORD),
                ("RetpolineStubFunctionTableSize", wintypes.DWORD),
                ("RetpolineStubFunctionTable", ctypes.c_uint64),
                ("RetpolineStubOffset", wintypes.DWORD), ("RetpolineStubSize", wintypes.DWORD),
                ("Reserved0", ctypes.c_uint64 * 2)]


class STACKFRAME64(ctypes.Structure):
    _fields_ = [("AddrPC", ADDRESS64), ("AddrReturn", ADDRESS64), ("AddrFrame", ADDRESS64),
                ("AddrStack", ADDRESS64), ("AddrBStore", ADDRESS64),
                ("FuncTableEntry", ctypes.c_void_p), ("Params", ctypes.c_uint64 * 4),
                ("Far", wintypes.BOOL), ("Virtual", wintypes.BOOL),
                ("Reserved", ctypes.c_uint64 * 3), ("KdHelp", KDHELP64)]


class SYMBOL_INFOW(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wintypes.ULONG), ("TypeIndex", wintypes.ULONG),
                ("Reserved", ctypes.c_uint64 * 2), ("Index", wintypes.ULONG),
                ("Size", wintypes.ULONG), ("ModBase", ctypes.c_uint64),
                ("Flags", wintypes.ULONG), ("Value", ctypes.c_uint64),
                ("Address", ctypes.c_uint64), ("Register", wintypes.ULONG),
                ("Scope", wintypes.ULONG), ("Tag", wintypes.ULONG),
                ("NameLen", wintypes.ULONG), ("MaxNameLen", wintypes.ULONG),
                ("Name", wintypes.WCHAR * MAX_SYM_NAME)]


class IMAGEHLP_LINEW64(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wintypes.DWORD), ("Key", ctypes.c_void_p),
                ("LineNumber", wintypes.DWORD), ("FileName", wintypes.LPWSTR),
                ("Address", ctypes.c_uint64)]


def win_error():
    return ctypes.WinError(ctypes.get_last_error())


def find_pid(target, kernel32):
    if target.isdigit():
        return [int(target)]
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    entry = PROCESSENTRY32W(dwSize=ctypes.sizeof(PROCESSENTRY32W))
    pids = []
    ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
    while ok:
        if entry.szExeFile.lower() == target.lower():
            pids.append(entry.th32ProcessID)
        ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
    kernel32.CloseHandle(snap)
    return pids


def list_modules(pid, kernel32):
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)
    if snap == wintypes.HANDLE(-1).value:
        raise win_error()
    entry = MODULEENTRY32W(dwSize=ctypes.sizeof(MODULEENTRY32W))
    modules = []
    ok = kernel32.Module32FirstW(snap, ctypes.byref(entry))
    while ok:
        modules.append((entry.modBaseAddr or 0, entry.modBaseSize, entry.szModule, entry.szExePath))
        ok = kernel32.Module32NextW(snap, ctypes.byref(entry))
    kernel32.CloseHandle(snap)
    return modules


def list_threads(pid, kernel32):
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    entry = THREADENTRY32(dwSize=ctypes.sizeof(THREADENTRY32))
    tids = []
    ok = kernel32.Thread32First(snap, ctypes.byref(entry))
    while ok:
        if entry.th32OwnerProcessID == pid:
            tids.append(entry.th32ThreadID)
        ok = kernel32.Thread32Next(snap, ctypes.byref(entry))
    kernel32.CloseHandle(snap)
    return tids


def thread_name(handle, kernel32):
    fn = getattr(kernel32, "GetThreadDescription", None)
    if fn is None:
        return ""
    out = wintypes.LPWSTR()
    if fn(handle, ctypes.byref(out)) < 0 or not out:
        return ""
    name = out.value or ""
    kernel32.LocalFree(out)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="process id or executable name (e.g. viberden-cli.exe)")
    parser.add_argument("--max-frames", type=int, default=48)
    parser.add_argument("--symbol-path", action="append", default=[],
                        help="extra PDB directory (repeatable)")
    args = parser.parse_args()

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenThread.restype = wintypes.HANDLE
    kernel32.GetThreadContext.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    kernel32.SuspendThread.restype = wintypes.DWORD
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.GetThreadDescription.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.LPWSTR)]
    kernel32.GetThreadDescription.restype = ctypes.c_long

    dbghelp_path = str(SDK_DBGHELP) if SDK_DBGHELP.exists() else "dbghelp.dll"
    dbghelp = ctypes.WinDLL(dbghelp_path, use_last_error=True)
    dbghelp.SymFunctionTableAccess64.restype = ctypes.c_void_p
    dbghelp.SymFunctionTableAccess64.argtypes = [wintypes.HANDLE, ctypes.c_uint64]
    dbghelp.SymGetModuleBase64.restype = ctypes.c_uint64
    dbghelp.SymGetModuleBase64.argtypes = [wintypes.HANDLE, ctypes.c_uint64]
    dbghelp.SymLoadModuleExW.restype = ctypes.c_uint64
    dbghelp.SymLoadModuleExW.argtypes = [wintypes.HANDLE, wintypes.HANDLE, wintypes.LPCWSTR,
                                         wintypes.LPCWSTR, ctypes.c_uint64, wintypes.DWORD,
                                         ctypes.c_void_p, wintypes.DWORD]
    dbghelp.SymInitializeW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.BOOL]
    dbghelp.SymFromAddrW.argtypes = [wintypes.HANDLE, ctypes.c_uint64,
                                     ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(SYMBOL_INFOW)]
    dbghelp.SymGetLineFromAddrW64.argtypes = [wintypes.HANDLE, ctypes.c_uint64,
                                              ctypes.POINTER(wintypes.DWORD),
                                              ctypes.POINTER(IMAGEHLP_LINEW64)]
    func_table = ctypes.WINFUNCTYPE(ctypes.c_void_p, wintypes.HANDLE, ctypes.c_uint64)(
        lambda h, a: dbghelp.SymFunctionTableAccess64(h, a))
    module_base = ctypes.WINFUNCTYPE(ctypes.c_uint64, wintypes.HANDLE, ctypes.c_uint64)(
        lambda h, a: dbghelp.SymGetModuleBase64(h, a))
    dbghelp.StackWalk64.argtypes = [wintypes.DWORD, wintypes.HANDLE, wintypes.HANDLE,
                                    ctypes.POINTER(STACKFRAME64), ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

    pids = find_pid(args.target, kernel32)
    if len(pids) != 1:
        sys.exit(f"error: expected exactly one process for {args.target!r}, found {pids}")
    pid = pids[0]
    process = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not process:
        raise win_error()

    modules = list_modules(pid, kernel32)
    search = [str(Path(m[3]).parent) for m in modules[:1]] + args.symbol_path
    dbghelp.SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES)
    if not dbghelp.SymInitializeW(process, ";".join(search), False):
        raise win_error()
    for base, size, name, path in modules:
        dbghelp.SymLoadModuleExW(process, None, path, name, base, size, None, 0)

    def module_of(addr):
        for base, size, name, _ in modules:
            if base <= addr < base + size:
                return name, addr - base
        return None, addr

    symbol = SYMBOL_INFOW(SizeOfStruct=ctypes.sizeof(SYMBOL_INFOW) - MAX_SYM_NAME * 2,
                          MaxNameLen=MAX_SYM_NAME)
    line = IMAGEHLP_LINEW64(SizeOfStruct=ctypes.sizeof(IMAGEHLP_LINEW64))

    def describe(addr):
        name, off = module_of(addr)
        disp = ctypes.c_uint64()
        text = f"{name}+0x{off:x}" if name else f"0x{addr:x}"
        if dbghelp.SymFromAddrW(process, addr, ctypes.byref(disp), ctypes.byref(symbol)):
            text = f"{name}!{symbol.Name}+0x{disp.value:x}"
            ldisp = wintypes.DWORD()
            if dbghelp.SymGetLineFromAddrW64(process, addr, ctypes.byref(ldisp), ctypes.byref(line)):
                text += f"  [{os.path.basename(line.FileName)}:{line.LineNumber}]"
        return text

    raw = ctypes.create_string_buffer(ctypes.sizeof(CONTEXT) + 16)
    aligned = (ctypes.addressof(raw) + 15) & ~15
    ctx = CONTEXT.from_address(aligned)

    print(f"pid={pid} modules={len(modules)} dbghelp={dbghelp_path}")
    for tid in list_threads(pid, kernel32):
        thread = kernel32.OpenThread(
            THREAD_GET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_LIMITED_INFORMATION, False, tid)
        if not thread:
            print(f"\n--- tid={tid}: cannot open ({ctypes.get_last_error()})")
            continue
        name = thread_name(thread, kernel32)
        frames = []
        if kernel32.SuspendThread(thread) == 0xFFFFFFFF:
            print(f"\n--- tid={tid} {name}: cannot suspend")
            kernel32.CloseHandle(thread)
            continue
        try:
            ctypes.memset(aligned, 0, ctypes.sizeof(CONTEXT))
            ctx.ContextFlags = CONTEXT_FULL
            if not kernel32.GetThreadContext(thread, ctypes.c_void_p(aligned)):
                frames.append(f"GetThreadContext failed ({ctypes.get_last_error()})")
            else:
                frame = STACKFRAME64()
                frame.AddrPC = ADDRESS64(ctx.Rip, 0, 3)
                frame.AddrFrame = ADDRESS64(ctx.Rbp, 0, 3)
                frame.AddrStack = ADDRESS64(ctx.Rsp, 0, 3)
                for _ in range(args.max_frames):
                    if not dbghelp.StackWalk64(IMAGE_FILE_MACHINE_AMD64, process, thread,
                                               ctypes.byref(frame), ctypes.c_void_p(aligned), None,
                                               func_table, module_base, None):
                        break
                    if frame.AddrPC.Offset == 0:
                        break
                    frames.append(frame.AddrPC.Offset)
        finally:
            kernel32.ResumeThread(thread)
            kernel32.CloseHandle(thread)
        print(f"\n--- tid={tid} {name}")
        for f in frames:
            print(f"    {describe(f) if isinstance(f, int) else f}")
    dbghelp.SymCleanup(process)
    kernel32.CloseHandle(process)


if __name__ == "__main__":
    main()
