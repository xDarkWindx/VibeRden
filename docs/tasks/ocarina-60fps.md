# Ocarina of Time (`0400486024DEC000`) — 60 FPS cross-session handoff

Branch: `perf/ocarina-60fps`. Remove this file (`git rm docs/tasks/ocarina-60fps.md`) when the milestone closes.

Scene: saved world, standing still. Machine: Ryzen 7 5800X3D + RX 9070 XT, Windows 11. Policies:
`gpu_threading=split,cpu_threading=multicore,image_alias=gpu,gpu_front_back=on,list_indirect=on,fastmem_fault_site=by-cause,gpu_data_image=on`,
`--vsync immediate --speed-limit 1000 --audio off`, stats medium, 60 FPS mod on, no LTO. Scratch tooling, builds and logs
(outside git): `E:\Temp\oot-60fps\cl\` (`build.ps1`, `run.py`, `sample.py`, `anatomy.py`, `mainwait.py`).

## Where it stands (measured, N=3 alternating, first run of a suite discarded as warm-up)

| Build | FPS | median | p95 | 1% low |
| --- | --- | --- | --- | --- |
| before the yield fix | 23.95 / 24.47 / 24.04 | 39.3 ms | 58.8 / 56.3 / 60.0 ms | 10.0 / 11.8 / 11.4 FPS |
| `hos: take a guest yield ... like any other call` | 25.24 / 25.24 / 24.72 | 39.3 ms | 44.2 / 43.4 / 44.1 ms | 17.1 / 17.9 / 17.0 FPS |
| Vibeden, same machine, stats medium | 59.8 capped, 59.4 uncapped | | | |

The yield fix removes the stalls (a host `thread::yield_now()` after each guest yield came back up to a 15 ms timer tick
later, ~120-136 times per run); it does not move the median. 60 FPS needs every stage under 16.6 ms per frame.

## Frame model (measured by sampling and stage marks)

- The GPU pipeline handles one frame's commands in ~36-37 ms: Front -> Data (`viberden-gpu-back`) -> Image
  (`viberden-gpu-image`) -> worker (`viberden-vk-maxwell3d`). The guest phase (17-24 ms; main thread JIT 8-9 ms, ~15 ms
  waiting on its own job workers, ~7.9 ms on the frame fence) overlaps the previous frame's GPU work, so it is not the
  limit today.
- **The Data stage is the limit**: of a 39.6 ms frame it is idle in `recv` only 12%. CPU 72% (28.5 ms) plus 13% (5.3 ms)
  blocked. Worker ~21 ms and Image ~18 ms come next. Per frame: 2580 draws, 147 compute dispatches, 67 clears, 32.2
  submits, ~177 report pages, 61.6 hand-overs.
- Vibeden per frame on the weaker PC (49.6 FPS): front 11.8, back 17.1 (compute 1.8), render 9.1, worker 9.1 ms.

## Data stage budget (% of wall, frame 39.6 ms; `sample.py y1 ... --names viberden-gpu-back`)

| Item | % | Notes |
| --- | --- | --- |
| draws | 34.7 | cbufs 13.0 (`CbufReadCache::read_cached_tracked_slow` 7.7), SSBOs 5.4, geometry 2.8 |
| compute | 23.0 | `prepare_resident_compute_data` 19.2: window probe 8.2, `register_written_ssbos` 6.9, `locate_ssbo` 1.9 |
| `write_inline_cbuf_batch` | 10.4 | 2.8 of it waiting on the coherence gate |
| `prepare_zpass_report` | 6.3 | `VirtualProtect` 1.6 |
| blocked, all callers | 13.3 | surface landing 4.5, coherence gate 5.3, rule-2 image wait 2.1, SSBO readback 1.4 |
| `VirtualProtect`, all callers | 3.3 | report pages 1.6, written SSBO pages 1.7 |

Compute costs 9.1 ms per frame here against 1.8 ms in Vibeden: the largest single gap.

## Verified findings waiting for a design

1. **Compute buffer on memory an image still owes** (`surf_rb`, 0.7-0.8 per frame, 1.6-2.1 ms each). The game reuses one
   pool for images and buffers at different times of the frame: the 864x480 depth target at phys `0x1537d000`
   (`0x1b0000` bytes) and the buffer bound at GPU VA `0x810056a000` (phys `0x154da000`) share bytes. When dispatch D1
   binds the buffer for writing, `get_or_probe_window` misses (reason `arm_fail`), reads guest memory, and
   `DataGpuMemoryBus::ensure_read_ready_for_phys` lands the plain-bytes leftover of the depth target (`4096x81`,
   `src=hand_over`) through the worker. The bytes are real texels, not padding. Exact way out: give the bytes to the
   buffer window on the GPU, as `HandOver` does between images (architecture §7.4.4 sends them through memory today).
2. **Leftovers keep the padding of the old image.** `HandOver::plan` (`surface_bytes.rs`) makes `rest` from the whole
   footprint of the sources. The 240x135 target at `0x1549f000` ends in block-linear padding where the game keeps the same
   buffer (`+0x3b000`), so a `2048x1` leftover owns the buffer's page. Excluding padding only from the drawn marks was
   tried and does nothing (patch `exp-drawn-padding.patch`, 5% slower): the cut belongs in `rest`.
3. **Pointer-table reads** in `locate_ssbo` (8 bytes at phys `0x172fb4940`, binding 1323) wait for an SSBO readback about
   once per frame (0.3-0.8 ms). ~7 window misses per frame with no cover at VA `0x100000000`, `0x100001190`, `0x100001200`.
4. **Coherence gate**: one mutex for every guest slow-path access and every GPU-side memory operation; the Data stage
   alone waits 2.1 ms per frame on it.
5. **Kernel lock** (for when the guest phase is the limit): `hos_lock svc=` 9.25M acquires, 4.0M contended, 92 s waited
   per run summed over the cores; the timer thread is not starved (1.28-1.34 s per run).
6. **Front capacity cliffs**: `QueuedWrites::recent_inline_runs` (256), `front_qmd_overlays` (32), `QueuedReleases` (256)
   and the 64-slot Front queue filling with `ResumeParked`. Lifting them was measured without the host yield: 24.66 /
   24.36 / 24.50 against 25.39 / 25.32 FPS. No gain until the Data stage is faster.

## Not re-verified this round (from the earlier handoff)

- `DATA_IMAGE_QUEUE_CAP` x `IMAGE_BATCH_LIMIT` lets several frames be in flight (`run.rs`); `SplitDataStage::prepare_compute`
  calls `image_writes.insert_unknown` for compute with writable storage images (rule-2 waits).
- Agent Mail task `#253` (`agy-quarto`, thread `ocarina-60fps`): port the overlay fix onto `origin/dev` as one commit.
- Deferred visual item: flickering fern leaf with `list_indirect=on` (`docs/status.md` keeps it off by default).

## Measuring traps

- The first run of a suite is slower. A leftover `viberden-cli` or a monitor that is off spoils the numbers (Parsec virtual
  display, `docs/tools.md` §9.1).
- `cargo fmt --all -- --check` has 455 diffs that predate this branch.
