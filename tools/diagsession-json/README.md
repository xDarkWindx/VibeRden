# diagsession-json

Turns a kernel `.etl` (what `viberden.ps1 perf` records) or a Visual Studio `.diagsession` (Performance Profiler, **CPU
Usage** tool) into a compact JSON that an agent can read
to find where the CPU time of the emulator goes. Pure Python 3, no dependencies. It is a diagnosis tool, not a harness: a
run of it does not count as validation of anything.

## Use

On the Windows machine, so that function names are resolved:

```
python -I tools\diagsession-json\diagsession_json.py profile.etl --process viberden-cli --summary
```

Any capture converts, whatever program was profiled: with no `--process`, the
process with the most samples is the one converted (never the idle loop or `System`), and `meta.process_chosen_as` says
how it was picked. Names come from the PDB when one matches; without it every frame is `module+0xRVA` and the rest of
the file (threads, modules, load, trees) is the same.

It writes `Report.json` next to the input and prints one line with the process, the sample count and the state of the
symbols, followed by one `warning:` line for anything that makes the numbers less reliable (also in `meta.warnings`).
While it runs it shows what it is doing on stderr: reading the trace, the process chosen, each PDB being looked up or
loaded and each download from the symbol server with its size. On a console the line is rewritten in place with
percentages; in a pipe or a file only the start of each step. `--quiet` turns it off.
Send the JSON. The script is one file with no imports beyond the standard library, so a copy outside the tree works. The raw `.diagsession` also works in the cloud, but there every frame is `module+0xRVA`.

| Option | Effect |
| --- | --- |
| `-o FILE` | output path (`-` for stdout) |
| `--process NAME` | substring of the process name; default: the process with the most samples. With several matches, the one with most samples |
| `--from-s A --to-s B` | profile only the samples in `[A, B)` seconds of the capture, to keep one regime (see `load_over_time`) |
| `--no-thread-trees` | drop the per-thread call trees, the largest part of the file |
| `--min-pct P` | prune call tree nodes below `P`% (default 0.5) |
| `--top N` | length of the top lists (default 40) |
| `--deviation-pct P` | a second enters `load_over_time.deviations` when it is `P`% away from the median (default 15) |
| `--symbols` / `--no-symbols` | require dbghelp (fail without it) / never resolve names. Default: resolve when on Windows |
| `--symbol-path DIR` | extra folder with PDBs, repeatable. Looked up by the recorded name first; if that finds none that matches, **any** `.pdb` in the folder and its subfolders is tried (a release's renamed PDB, an unpacked symbols archive) |
| `--symbol-cache DIR` | symbol server cache (`<pdb>\<GUID+age>\...`), repeatable, tried before the default: Visual Studio's `%TEMP%\SymbolCache` |
| `--download-symbols` | fetch a PDB with no matching local copy from the Microsoft symbol server into the first cache folder. Without it the network is never used and Windows modules stay `module+0xRVA` unless already cached |
| `--summary` | also print threads, modules and hot functions as text on stdout |
| `--install-dir DIR` | emulator install folder, searched for PDBs together with its `symbols\<tree>` subfolders |
| `--grain N` | round unresolved RVAs down to a power of two, to group addresses of one function by hand |
| `--quiet` | no progress on stderr; the final summary and warnings stay |

## What is in the JSON

- `meta`: process, duration, window, sampling interval, sample counts, state of the symbols, notes on how to read the
  numbers, `warnings` (corrupt buffers, events the recorder lost, a missing sampling interval, a clock other than the
  performance counter, samples without stack above 20%, an empty window) and `parse` (event counts, kernel event kinds
  that were skipped).
- `load_over_time`: the steady load in busy cores and **only** the stretches that deviate from it, each with the threads
  that explain the difference. The per-second series is not kept.
- `threads`: per thread, name, CPU time, share of the process, share of one core, top self frames and its call tree
  (threads with at least 1% of the samples).
- `modules`: self and inclusive share per module, and per module the path, the PDB the trace recorded and what happened
  when resolving it (`symbols`). `loaded_s` and `unloaded_s` appear when the load or the unload happened during the
  capture; a module mapped more than once is a list, one entry per mapping.
- `top_self`, `top_inclusive`, `hot_functions` (callers and callees of the top self frames), `call_tree`.
- `other_processes`: who else used CPU during the capture. A busy neighbour (Windows Update, the profiler itself) makes
  the capture a poor measurement.

One sample is `sample_interval_ms` of CPU. Percentages are shares of the samples of the process inside the window.
Lists are ordered by count and then by name, so the same capture always gives the same file.

Thread ids, process ids and address ranges are reused while a capture runs (a thread id within seconds, also by another
process). Nothing is taken from the final state of the trace: every sample is resolved against the thread, the process
and the images alive at its own timestamp, so `threads` can list one tid twice. An address with no image alive at that moment (before its load, after its unload, in the gap between two loads) is
`[no-module]` (or `[kernel?]`), never the nearest image. `meta.reused_during_capture` counts how
often it happened. When the trace did not record a birth (an image replaced without an unload event, an id that changes
owner with no start event), the switch is placed at the first event that shows the new owner and counted in
`meta.parse.events` (`thread_birth_unknown`, `process_birth_unknown`, `image_birth_unknown`).

## What it does not show

- **Function names without the matching PDB.** Candidates, by the name the executable recorded: the path it recorded (the
  build folder), the `--symbol-path` folders, the install folder with `symbols\<tree>`, the build outputs
  `target\controlled\release` and `target\release` of this checkout, and the symbol server caches. When none of
  them matches, for a program built elsewhere: the folder of the executable itself (the recorded PDB name and
  `<executable>.pdb`), then any `.pdb` under the `--symbol-path` folders, then the symbol server. The trace names
  images by kernel device (`\Device\HarddiskVolume4\...`); the device is mapped to a drive letter by Windows
  (`QueryDosDevice`) and, failing that, by the process command line (`meta.cmd`, which has the letter) matched against
  the executable's own image path. Each is opened and used only when its GUID equals
  the one the trace recorded for the image, so a stale copy is skipped and the next one tried. When none matches (the
  tree was rebuilt and redeployed after the capture), the module stays `module+0xRVA` and `modules.info[].symbols` lists
  what was tried. Windows modules (`ntdll.dll`, `kernel32.dll`, the kernel) get their names from a symbol server cache: the PDBs
  Visual Studio already downloaded into `%TEMP%\SymbolCache` are found by the GUID and age the trace recorded, in its
  own layout (`<pdb>\<key>\stripped\<pdb>`) and in the standard one (`<pdb>\<key>\<pdb>`). Those are public symbols:
  names without sizes. With `--download-symbols`, when no local copy matches, the PDB is fetched from the Microsoft symbol server into the first
  cache folder, so the next conversion finds it there. This happens only for modules some frame of the process lands
  in, never for a PDB whose recorded folder exists on this machine (it was built here), and stops for the rest of the
  run when the server does not answer. A module the server does not have (the NVIDIA driver, for one) stays
  `module+0xRVA`, and its `symbols` field says so.
- **Callers above JIT code.** `[no-module]` is code outside every loaded image, which here is the JIT. The stack walk
  usually stops when it reaches such code, so those stacks are rooted at `[no-module]`. Self cost per frame is still right.
- **Waiting.** Only sampled CPU is read: time blocked, sleeping or waiting on a lock is not in this data. `tools/etl-ledger`
  reads it from the same capture.
- **Inlined functions**: charged to the function they were inlined into.
- **Lines and source files**: not resolved.
- **Code without a symbol of its own**: when the nearest symbol has a size and the address is past its end, the frame
  stays `module+0xRVA` instead of taking that symbol's name. A PDB with public symbols only has no sizes, so there the
  nearest symbol is used.
- **One PDB per address range.** When two images used the same address range at different times and both have a
  matching PDB, only the one mapped for longer is loaded (dbghelp holds one module per range); the other stays
  `module+0xRVA` and its `symbols` field says so.

## Checks

```
python -I tools/diagsession-json/test_diagsession_json.py
```

Cases over a synthetic ETL built in the test (event headers, process, thread, image, debug record, samples, stacks).
The dbghelp calls themselves only run on Windows: the test covers the decision around them (PDB lookup, GUID match,
fallback) with a stand-in backend, not `SymLoadModuleExW`/`SymFromAddrW`.

## Format notes

The package is a zip; the `.etl` inside is a kernel trace in 64 KiB buffers. Events read: `PerfInfo/SampleProf` (hook
`0x0f2e`), `StackWalk` (`0x1820`, joined to the sample by timestamp and thread; the kernel half and the user half are separate
events in either order), `Image` (`0x14xx`),
`Process` (`0x03xx`), `Thread` (`0x05xx`, version with the thread name), `ImageID/DbgID_RSDS` (PDB GUID, age and path),
the trace header (CPU count, clock frequency) and the sampling interval (`0x0f49`). Everything else is skipped and counted
in `meta.parse`. Layouts were checked against a capture from Visual Studio 18.11 on Windows 11 26100; a capture whose
layout differs shows up as `bad_buffer` in `meta.parse` or as a process that is not found, not as a silent wrong number.
