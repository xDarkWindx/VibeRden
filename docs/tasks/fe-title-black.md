# FE (04007EF01F8AE000) title 3D background black

Branch: `exp/fe-title-black`. Oracle: Vibeden (same scene shows the temple; reaches title in ~15 s).

## Done on this branch
- `fa621cd` GPU writes drain a full CpuWriteLog and retry (QMD semaphore release used to fail).
- `c7f7225` VS Position/Generic outputs start as (0,0,0,1) (composite only writes xy).
- `4b5d6e6` WIP: LDG/STG SSBO base from GPR before UR `c[0][0x118]`; null SSBOs 288 -> 4.
  Blocker to promote: 17 missed mutants in `lower_mem.rs` `resolve_global_ssbo_addr`.
- `f36d224` `FastmemArena::protect_range` range-scans views (was 77% CPU in title load; mutants ok).
- `de5db75` compute shared memory sized from `qmd.shared_memory_size` (was 256-word floor).
  Upscaler final pass 31460 staged ~10 KiB and wrote a black history `6501`, which the next
  "prepare" pass reprojected as black. Pending: cargo-mutants on `seed_compute_shared_memory`,
  the `ShaderCacheKey` shared branch and `build_compute_translate_config`.

## Open
- Not yet verified in game: runs stop before the title (see speed below). Check the background
  against Vibeden once the title is reachable.
- Speed: after frame ~280 every compute dispatch reads back and diffs ~10-16 MiB of RW SSBO
  (binding 1315, ring buffer base advancing ~0x1200/dispatch, end fixed) to change ~50 bytes.
  NX2 native pointer has no size, so `probe_contiguous_mapped_len` (`maxwell_3d_sink/ssbos.rs`) grows it
  to `MAX_SSBO_BIND_RANGE`. Vibeden bounds it by the shader write extent
  (`ResolveStorageWriteExtent`, block x grid). Contract change: needs design before code.
- gpu-vk lib tests do not compile on this branch (`bindless_heap.rs:691`, `maxwell_3d_sink/`,
  `kepler_compute_sink.rs:7283`), so `compute_translate_config_sizes_shared_memory_from_qmd`
  has not run.
- If still black: QMD v3 local memory "high" size is decoded as 0 (stack at `c[0][0x28]`).
- Also unchecked: red disc on the "Commoner" panel.

## Tools
- CPU profile: `viberden.ps1 perf -Game <rom> -CliExe <exe> -DelaySeconds 100 -Seconds 25`.
- Counters: `viberden-cli run <rom> --stats full --stats-window 10` (`cp_ms` ssbo/wb).
- Capture: `viberden-cli run <rom> --dump-shaders <dir>` + `tools/renderdoc/rdc.py capture`.
