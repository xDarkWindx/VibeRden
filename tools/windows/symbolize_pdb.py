#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Vibeden contributors
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolize MSVC crash offsets (RVA or image_base+offset) against a Windows PDB via dbghelp.dll.

Examples:
  python -I tools/windows/symbolize_pdb.py target/release/viberden_cli.pdb 0x5e90ce
  python -I tools/windows/symbolize_pdb.py target/release/viberden_cli.pdb 0x5e90ce 0x12ab34
  python -I tools/windows/symbolize_pdb.py target/release/viberden_cli.pdb --base 0x140000000 0x1405e90ce

Windows-only, standard library only (ctypes + dbghelp.dll).
"""

import argparse
import ctypes
from ctypes import wintypes
import os
import sys
from pathlib import Path

SYMOPT_UNDNAME = 0x00000002
SYMOPT_DEFERRED_LOADS = 0x00000004
SYMOPT_LOAD_LINES = 0x00000010
MAX_SYM_NAME = 1024


class SYMBOL_INFO(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wintypes.ULONG),
        ("TypeIndex", wintypes.ULONG),
        ("Reserved", ctypes.c_uint64 * 2),
        ("Index", wintypes.ULONG),
        ("Size", wintypes.ULONG),
        ("ModBase", ctypes.c_uint64),
        ("Flags", wintypes.ULONG),
        ("Value", ctypes.c_uint64),
        ("Address", ctypes.c_uint64),
        ("Register", wintypes.ULONG),
        ("Scope", wintypes.ULONG),
        ("Tag", wintypes.ULONG),
        ("NameLen", wintypes.ULONG),
        ("MaxNameLen", wintypes.ULONG),
        ("Name", ctypes.c_char * MAX_SYM_NAME),
    ]


class IMAGEHLP_LINE64(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wintypes.ULONG),
        ("Key", ctypes.c_void_p),
        ("LineNumber", wintypes.DWORD),
        ("FileName", ctypes.c_char_p),
        ("Address", ctypes.c_uint64),
    ]


def parse_offset(raw: str, base: int) -> int:
    text = raw.strip()
    if "+" in text:
        text = text.rsplit("+", 1)[1].strip()
    val = int(text, 0)
    if base and val >= base:
        return val - base
    return val


def symbolize(pdb_path: Path, rvas: list[int]) -> list[tuple[int, str, int, str, int]]:
    if os.name != "nt":
        raise RuntimeError("symbolize_pdb.py requires Windows (dbghelp.dll)")
    if not pdb_path.is_file():
        raise FileNotFoundError(f"PDB not found: {pdb_path}")

    dbghelp = ctypes.windll.dbghelp
    kernel32 = ctypes.windll.kernel32

    proc = kernel32.GetCurrentProcess()
    dbghelp.SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES)

    dbghelp.SymInitialize.argtypes = [wintypes.HANDLE, ctypes.c_char_p, wintypes.BOOL]
    dbghelp.SymInitialize.restype = wintypes.BOOL
    dbghelp.SymLoadModuleEx.argtypes = [
        wintypes.HANDLE, wintypes.HANDLE, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_uint64, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
    ]
    dbghelp.SymLoadModuleEx.restype = ctypes.c_uint64
    dbghelp.SymFromAddr.argtypes = [
        wintypes.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(SYMBOL_INFO),
    ]
    dbghelp.SymFromAddr.restype = wintypes.BOOL
    dbghelp.SymGetLineFromAddr64.argtypes = [
        wintypes.HANDLE, ctypes.c_uint64, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(IMAGEHLP_LINE64),
    ]
    dbghelp.SymGetLineFromAddr64.restype = wintypes.BOOL
    dbghelp.SymCleanup.argtypes = [wintypes.HANDLE]
    dbghelp.SymCleanup.restype = wintypes.BOOL

    if not dbghelp.SymInitialize(proc, str(pdb_path.parent).encode("mbcs"), False):
        raise OSError(f"SymInitialize failed: win32 error {kernel32.GetLastError()}")

    fake_base = 0x140000000
    try:
        mod_base = dbghelp.SymLoadModuleEx(
            proc, None, str(pdb_path).encode("mbcs"), None,
            fake_base, int(pdb_path.stat().st_size), None, 0,
        )
        if not mod_base:
            raise OSError(f"SymLoadModuleEx failed: win32 error {kernel32.GetLastError()}")

        results = []
        # Win64 SYMBOL_INFO ends with CHAR Name[1] padded to 8-byte alignment (offset 84 + 1 -> 88).
        sym_header_size = (SYMBOL_INFO.Name.offset + 1 + 7) & ~7
        for rva in rvas:
            addr = mod_base + rva
            sym = SYMBOL_INFO()
            sym.SizeOfStruct = sym_header_size
            sym.MaxNameLen = MAX_SYM_NAME - 1
            disp = ctypes.c_uint64(0)
            if dbghelp.SymFromAddr(proc, addr, ctypes.byref(disp), ctypes.byref(sym)):
                name = sym.Name.decode("utf-8", errors="replace")
            else:
                name = "<unknown>"

            line = IMAGEHLP_LINE64()
            line.SizeOfStruct = ctypes.sizeof(IMAGEHLP_LINE64)
            line_disp = wintypes.DWORD(0)
            if dbghelp.SymGetLineFromAddr64(proc, addr, ctypes.byref(line_disp), ctypes.byref(line)):
                file_name = line.FileName.decode("utf-8", errors="replace") if line.FileName else ""
                line_no = int(line.LineNumber)
            else:
                file_name = ""
                line_no = 0
            results.append((rva, name, int(disp.value), file_name, line_no))
        return results
    finally:
        dbghelp.SymCleanup(proc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Symbolize Windows crash RVAs using a PDB via dbghelp.dll.")
    ap.add_argument("pdb", type=Path, help="Path to the .pdb file (e.g. target/release/viberden_cli.pdb)")
    ap.add_argument("offsets", nargs="+", help="One or more RVAs or module+0x... offsets")
    ap.add_argument("--base", default="0", help="Optional image base to subtract from absolute addresses")
    args = ap.parse_args(argv)

    base = int(args.base, 0)
    rvas = [parse_offset(o, base) for o in args.offsets]
    for rva, name, disp, file_name, line_no in symbolize(args.pdb.resolve(), rvas):
        loc = f" ({file_name}:{line_no})" if file_name else ""
        print(f"{rva:#x}: {name}+{disp:#x}{loc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
