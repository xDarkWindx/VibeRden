# Ocarina of Time (`0400486024DEC000`) — 60 FPS cross-session handoff

Branch: `perf/ocarina-60fps`. Remove this file (`git rm docs/tasks/ocarina-60fps.md`) when the milestone closes.

Scene: saved world, standing still. Machine: Ryzen 7 5800X3D + RX 9070 XT, Windows 11. Policies:
`gpu_threading=split,cpu_threading=multicore,image_alias=gpu,gpu_front_back=on,list_indirect=on,fastmem_fault_site=by-cause,gpu_data_image=on`,
`--vsync immediate --speed-limit 1000 --audio off`, stats medium, no LTO. Scratch tooling, builds and logs (outside git):
`E:\Temp\oot-60fps\cl\` (`build.ps1` under `pwsh`, `run.py`, `sample.py`, `gprof.py`, `adlmon.py`, `gpuutil.ps1`).

**Mods, the same on both sides:** Vibeden runs this game with `Max Resolution` and `Dynamic FPS by Dark` on and
`Texture Pool x2` off (`qt-config.ini`, `[DisabledAddOns]`). The shared runner (`E:\Temp\oot-60fps\routes\oot_gui_runner.py`)
turned `Max Resolution` off for VibeRden until 2026-12-27, so every number before that date was taken at the lower dynamic
resolution (864x480 3D targets instead of 2560x1440) and does not compare with Vibeden's. Since that date the runner
leaves out only `Texture Pool x2` by default; `VR_BENCH_DISABLE_MODS="Max Resolution;Texture Pool x2"` repeats the old runs.

## Where it stands (first run of a suite discarded as warm-up)

| Build | Mods | FPS | median | p95 | 1% low |
| --- | --- | --- | --- | --- | --- |
| `hos: take a guest yield ...` (`a15a097e`) | as Vibeden | 20.21 / 20.33 / 19.98 / 20.14 | 48.5-49.9 ms | 54.0-55.8 ms | 13.7-15.2 FPS |
| + rows experiment (`exp/surface-rows`) | as Vibeden | 20.85 / 20.79 | 47.7-47.8 ms | 52.1-53.1 ms | 13.9-15.4 FPS |
| `a15a097e` | Max Resolution off | 24.76 / 25.04 / 25.39 | 39.2-40.3 ms | 42.5-44.6 ms | 17.1-17.5 FPS |
| + rows experiment | Max Resolution off | 25.07 / 24.60 / 24.67 | | 43.9-45.3 ms | 16.5-17.2 FPS |
| Vibeden, same machine, stats medium | its own | 59.8 capped, 59.4 uncapped | | | |

One run of the rows build fell to 5.19 FPS (guest core at 88%, `hos_lock svc` 103 s waited); two repeats were normal.
60 FPS needs every stage under 16.6 ms per frame and no wait for the GPU inside the frame.

## Frame model (Max Resolution on, frame 49.6 ms)

- Front -> Data (`viberden-gpu-back`) -> Image (`viberden-gpu-image`) -> worker (`viberden-vk-maxwell3d`). No thread is
  full. CPU by thread times: Data 39-58% of a core (the sampler adds to it), Image 34%, worker 33%, Front 20%, guest
  cores 28-58%. The `threads:` line of the stats counts waits inside an operation as busy (Data 31-34 ms, worker 24-27,
  Image 22-25, Front 12-15, busiest guest core 27-30).
- **What a millisecond is worth, measured** (`patches/tempexp-stage-delay.patch`: a busy delay of 4 us per draw in one
  stage, or 25 us per guest submit; one run each, base 48.7 and 48.0 ms):

  | Stage | work added per frame | median frame | frame per ms of work |
  | --- | --- | --- | --- |
  | Data | 10.5 ms | 58.9 ms | 1.0 |
  | worker | 10.4 ms | 56.0 ms | 0.73 |
  | Image | 10.4 ms | 54.0 ms | 0.54 |
  | Front | 10.4 ms | 49.4 ms | 0.1 |
  | guest (per submit) | 9.7 ms | 48.0 ms | 0 |

  The three add up to more than 1: the stages run partly one after the other, because the Data stage and the guest
  stop and wait for the worker several times a frame. Work saved in the Front or in the guest buys nothing now.
- Data stage, % of wall (`sample.py e1 prof1`): waiting for input 15.5; blocked 22 (image landing at one address 8.4,
  coherence gate 8.6, rule-2 wait for the Image stage 3.0, SSBO readback in `locate_ssbo` 2.2); draws 29.5 (cbufs 10.6,
  SSBOs 4.4, geometry 2.6); compute 24.1 (window 12.0 with the landing inside, written SSBOs 4.8, `locate_ssbo` 2.3);
  `write_inline_cbuf_batch` 11.8 (6.1 of it waiting for the gate); `prepare_zpass_report` 6.3.
- Worker, % of wall: idle 48.6, draws 23.3 (descriptors 5.9), waits for the GPU 5.8, copy of landed surfaces 2.9.
  Image stage: idle 49.2, draws 26.3, clears with hand-overs 7.3, end of compute 6.4.
- Per frame: 2596 draws, 146 compute dispatches, 66 clears, 31.7 submits, 171 report pages, 50-56 hand-overs.
- With Max Resolution off the frame is 39.6 ms and the Data stage is the limit (CPU 72%, blocked 13%, idle 12%); the
  budget below was taken there.
- Vibeden per frame on the weaker PC (49.6 FPS): front 11.8, back 17.1 (compute 1.8), render 9.1, worker 9.1 ms.

## GPU side (Max Resolution on)

| | FPS | core clock | driver activity | 3D engine of the process | power |
| --- | --- | --- | --- | --- | --- |
| VibeRden | 20.1 | ~1550 MHz | 36-39% | ~32% (16 ms per frame) | ~61 W |
| Vibeden, capped, 6 s before its guest broke | ~60 | ~1595 MHz | 62-64% | ~46-47% (7.8 ms per frame) | ~65 W |
| title screen, uncapped | | 3250-3340 MHz | 100% | 99% | 200-230 W |

The driver keeps the card at half clock while its load is under about 65%, so every wait for the GPU is paid at half
speed, and VibeRden's frame costs the GPU about twice Vibeden's. GPU timestamps over four frames
(`VIBERDEN_GPU_PROFILE=1 VIBERDEN_GPU_PROFILE_WINDOW=24000:128`, summed by `gprof.py`), 16.6 ms per frame:

| Work | Per frame | GPU ms |
| --- | --- | --- |
| render passes | 211 (2120 of the draws at 2560x1440: 4.5 ms) | 6.2 |
| compute dispatches | 150 (one of the game's, grid 64x36: 2.0 ms) | 4.2 |
| image hand-overs | 56, converting 740 MB of image -> bytes -> image | 2.9 |
| between the spans (barriers, copies) | spread thin, no single item over 0.7 | 3.3 |

Passes end mostly for a submit (83 per frame, 3.7 draws each), a list slot (38), SSBO patch copies (35) and a change of
targets (19); breaking them is not where the GPU time goes.

## Data stage budget (Max Resolution off, % of wall, frame 39.6 ms; `sample.py y1 ... --names viberden-gpu-back`)

| Item | % | Notes |
| --- | --- | --- |
| draws | 34.7 | cbufs 13.0 (`CbufReadCache::read_cached_tracked_slow` 7.7), SSBOs 5.4, geometry 2.8 |
| compute | 23.0 | `prepare_resident_compute_data` 19.2: window probe 8.2, `register_written_ssbos` 6.9, `locate_ssbo` 1.9 |
| `write_inline_cbuf_batch` | 10.4 | 2.8 of it waiting on the coherence gate |
| `prepare_zpass_report` | 6.3 | `VirtualProtect` 1.6 |
| blocked, all callers | 13.3 | surface landing 4.5, coherence gate 5.3, rule-2 image wait 2.1, SSBO readback 1.4 |
| `VirtualProtect`, all callers | 3.3 | report pages 1.6, written SSBO pages 1.7 |

Compute costs 9.1 ms per frame here against 1.8 ms in Vibeden: the largest single gap on the CPU side.

## Verified findings waiting for a design

1. **The game reuses render-target memory all frame long, and each reuse is paid in full.** A hand-over turns the old
   image into guest bytes and into new images (target plus plain `4096xN` leftovers) on the GPU, 740 MB per frame, and
   the leftovers are what later lands. With Max Resolution on: `gpu read of 0x4 <- 4096x569` (9.3 MB) 0.9 per frame,
   `gpu write of 0x4 <- 4096x173` (2.8 MB) 0.9 per frame, `gpu read of 0x21c000 <- 1280x720` 0.2 per frame. The staged
   copy of a leftover (`should_stage_ready_rest_copy`) is ready for half of them (`rest_copy_diag` `hit_done=1039
   hit_pend=816 miss=234`); the other half wait for the GPU.
   **The cycle, traced at one address** (`patches/tempdiag-counter-trace-and-drop-rest.patch`, phys `0x17f5f000`, by
   operation number over 85 frames): the depth target 2560x1440 at `0x17317000` is made by a full clear and used for
   the scene (23 thousand operations); then, within 900 operations, the game makes inside its memory a 1280x720
   target at `+0` (leftover `4096x719`), a 960x540 one at `0x176d8000` (leftover `4096x568`) and a 2560x1440 colour
   target at `0x1705e000` (leftover `4096x172` at `0x17f5c800`, the tail of the depth target); 150 operations later a
   compute dispatch binds a buffer at `0x17f5f000`, inside that tail. The bind needs 4 bytes
   (`probe_contiguous_mapped_len` stops the window at a drawn image, so only the first read is left) and lands the
   leftover: one sync landing per frame, counted as `gpu read of 0x4 <- 4096x568` or `<- 4096x172` by how far the
   Image stage got. After it the window is made again from guest memory with 2.8 MB (`DATAREAD len=0x2af000`), every
   frame, because the next clear takes its memory. Nothing wrote to that address in those frames (no compute write,
   no release, no upload): the program may not even read the buffer. The other landing, `gpu write of 0x4 <-
   4096x172 at=-0x2800`, is the Image stage's release of a compute job writing 3 or 4 bytes at the same address
   (`patches/tempexp-skip-small-landings.patch`). Ceiling: with both left unlanded the scene made 21.89 against 20.57
   FPS (one run each) while the landing came back twice a frame as `cpu write of 0x1000 <- 4096x172`, so the exact fix
   is worth more than 6%.
   **The reference does none of this** (Vibeden `e6822ae5`, verified): an image of another shape over an old one only
   links them, no copy and no download (`texture_cache.h:3805`); the buffer cache never asks the texture cache
   (`buffer_cache.h` has no call into it) and a compute write does not touch images. Images and buffers on the same
   guest memory just live apart on the GPU. Its speed here comes from that accepted incoherence, not from a cheaper
   conversion.
   Ways out that keep each byte with one owner, none built: (a) a buffer bound for reading over bytes that a
   plain-bytes image owes gets them by a copy on the GPU, as a texture gets a converted level, and the image goes on
   owing them (architecture §7.4.4 sends them through memory today; `ssbo_cache.rs` is built on bytes that the CPU
   has, so this is a contract change and not a patch); (b) the same for a write, with the window as the target of a
   `HandOver`; (c) leave what is left of an old image in that image until somebody reads it (ownership per entry and
   not per key), which would also end the 740 MB of conversions. Open question before (a): the size that the game
   declared for that buffer (`declared_size`) and whether the program reads it at all.
2. **Rows experiment** (`exp/surface-rows` `c34a5697`, not promoted): `ResidentSurfaceKey::rows()` is the memory that
   holds rows, `phys_ranges` stays the place; every owner mark, `HandOver::plan` and the landing writes use rows. The
   padding after the last row is no longer owned nor zeroed (the console writes only rows), and image landings fall from
   2 to 1 per frame with Max Resolution off (`surf_rb` submits 1729 -> 705). FPS does not move there; with Max
   Resolution on two runs came out 0.5 FPS ahead. Owed before promotion: tests that fail without it (plan `rest`
   leaves padding out, landing leaves the bytes after the last row alone, discard-by-cover), mutation, texture-side
   queries by rows (`textures.rs` `is_covered`, `resident_textures.rs` `converted`), review, architecture §7.4.
3. **Pointer-table reads** in `locate_ssbo` (8 bytes at phys `0x172fb4940`, binding 1323) wait for an SSBO readback about
   once per frame (0.3-0.8 ms). ~7 window misses per frame with no cover at VA `0x100000000`, `0x100001190`, `0x100001200`.
4. **Coherence gate**: one mutex for every guest slow-path access and every GPU-side memory operation; the Data stage
   alone waits 2.1 ms per frame on it.
5. **Work repeated every frame** (not yet measured one by one): written SSBO pages protected and opened again
   (`early_land=20442/227879`), 171 report pages, cbufs read again with equal bytes (`cbuf_diag` `unarm_eq=1.58M`, 4.5 GB
   per run), 32 submits against 21.7 in Vibeden (`idle_eager` two thirds of them).
6. **Kernel lock** (for when the guest phase is the limit): `hos_lock svc=` 9.25M acquires, 4.0M contended, 92 s waited
   per run summed over the cores; the timer thread is not starved (1.28-1.34 s per run).
7. **Front capacity cliffs**: `QueuedWrites::recent_inline_runs` (256), `front_qmd_overlays` (32), `QueuedReleases` (256)
   and the 64-slot Front queue filling with `ResumeParked`. No gain until the Data stage is faster.

## Not re-verified this round (from the earlier handoff)

- `DATA_IMAGE_QUEUE_CAP` x `IMAGE_BATCH_LIMIT` lets several frames be in flight (`run.rs`); `SplitDataStage::prepare_compute`
  calls `image_writes.insert_unknown` for compute with writable storage images (rule-2 waits).
- Agent Mail task `#253` (`agy-quarto`, thread `ocarina-60fps`): port the overlay fix onto `origin/dev` as one commit.
- Deferred visual item: flickering fern leaf with `list_indirect=on` (`docs/status.md` keeps it off by default).

## Coherence gate: who holds it (`patches/tempdiag-gate-timing.patch`, one run)

| Thread | acquisitions | waited | held |
| --- | --- | --- | --- |
| guest cores | 136.4 M (1.2 M per second) | 72.7 s | 22.8 s |
| Data | 4.9 M | 4.5 s | 3.6 s |
| Image | 2.0 M | 1.1 s | 3.4 s |
| worker | 15.8 k | 0.1 s | 1.0 s |

The guest's are reads through the callback path (`read_bytes_internal`, 113 M), writes (`prepare_write_phase1`, 18.8 M)
and atomic loads (4.5 M): instructions that faulted once and now ask the gate on every access. **Measured dead end for
now:** letting a guest read skip the gate while the stamp mirror shows no GPU owner on its pages
(`patches/tempexp-lockfree-guest-reads.patch`, 112.0 M of 112.1 M reads) gave 19.87 against 20.16 FPS (one run each):
the guest has slack, so its waits are not in the frame. An exact version needs the beside-a-producer pages kept on
the gated path (the mirror bit is clear for them); worth doing only when the guest phase becomes the limit.

## Measuring traps

- The first run of a suite is slower. A leftover `viberden-cli` or a monitor that is off spoils the numbers (Parsec virtual
  display, `docs/tools.md` §9.1).
- Vibeden on this PC breaks the guest (`svcBreak`, "Userspace PANIC") 40 to 86 s after start, then runs at full GPU load
  without the game and does not close by itself. Only what comes before the break is a measurement.
- GPU usage alone misleads: compare GPU time per frame at the same clock (`adlmon.py` reads clock, activity and power
  from the AMD driver; `gpuutil.ps1` reads the 3D engine of one process).
- `cargo xtask check` is red on this branch since the Stage 3 checkpoint: the format step is fixed, the clippy step fails
  (`viberden-host-mem` 11 errors, `viberden-gpu-core` 5, `viberden-gpu-vk` at least 2 in `maxwell_3d/hand_over.rs`).
  Nothing here goes to `dev` before that is paid.
