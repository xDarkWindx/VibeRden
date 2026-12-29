# Switch 2 at 60 FPS: Ocarina and Fire Emblem (the one live plan)

Branch: `dev`. Ocarina of Time (`0400486024DEC000`) first, then Fire Emblem (`04007EF01F8AE000`, last
section). Any redesign has to leave room for save states (architecture §3.1, §9.2), Android (§15) and native guest code,
where a page fault is the only notice of an access. `git rm` this file when both scenes hold 60 FPS.

Ocarina's scene: saved world, standing still. Machine: Ryzen 7 5800X3D + RX 9070 XT, Windows 11. Policies:
`gpu_threading=split,cpu_threading=multicore,image_alias=gpu,gpu_front_back=on,fastmem_fault_site=by-cause,gpu_data_image=on`, and `list_indirect=on` in every number up to 2026-12-27.
Since 2026-12-28 a plain start has all of that and the relaxed ones too (`FAST_PRESET`), which is what every later number is taken with,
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
| + rows (`c34a5697`, finding 2) | as Vibeden | 20.85 / 20.79 | 47.7-47.8 ms | 52.1-53.1 ms | 13.9-15.4 FPS |
| `a15a097e` | Max Resolution off | 24.76 / 25.04 / 25.39 | 39.2-40.3 ms | 42.5-44.6 ms | 17.1-17.5 FPS |
| + rows | Max Resolution off | 25.07 / 24.60 / 24.67 | | 43.9-45.3 ms | 16.5-17.2 FPS |
| `689f24cc`, base of the next two rows | as Vibeden | 20.34 / 19.60 | 48.5 / 50.6 ms | 56.7 / 57.4 ms | 14.3 / 13.9 FPS |
| + storage buffers with their declared size (`9971d0cc`; its base in the same session: 19.02 / 19.22) | as Vibeden | 19.06 / 19.01 | 51.7 / 51.9 ms | 59.7 / 61.0 ms | 13.6 / 13.4 FPS |
| + the window over drawn memory stays in the cache (`b8abd169`; its base in the same session: 19.18 / 19.13) | as Vibeden | 19.87 / 20.05 | 50.4 / 49.6 ms | 56.9 / 58.6 ms | 14.1 / 14.7 FPS |
| leftovers of at most 64 rows, on top of the declared size only | as Vibeden | 19.97 / 19.84 | 49.0 / 49.7 ms | 58.1 / 57.0 ms | 9.7 / 13.8 FPS |
| constants written under the gate (`c8b6666d`, key off) | as Vibeden | 19.23 / 19.62 | 51.5 / 50.7 ms | | 14.0 / 13.6 FPS |
| the same executable, constants written without it (`ungated_inline_writes=on`) | as Vibeden | 20.42 / 20.85 | 48.8 / 48.4 ms | | 14.4 / 15.5 FPS |
| `image_to_buffer=land`, with `ungated_inline_writes=on` and `list_indirect=off` from here on (`8d398550`) | as Vibeden | 20.33 / 20.63 | 48.7 / 48.1 ms | | 13.3 / 14.5 FPS |
| the same executable, `image_to_buffer=forget` | as Vibeden | 21.32 / 21.45 | 46.7 / 46.6 ms | | 15.6 / 15.1 FPS |
| `gpu_pointer_read=wait` and `list_indirect=off`, with `image_to_buffer=forget` from here on (`ba71dce7`) | as Vibeden | 21.07 / 20.79 | 47.2 / 47.4 ms | | 15.5 / 14.1 FPS |
| the same executable, `gpu_pointer_read=known` and `list_indirect=on` | as Vibeden | 22.08 / 22.33 | 45.0 / 44.7 ms | | 14.8 / 15.7 FPS |
| both, `heap_texture_read=land` (`3904d2ec`) | as Vibeden | 22.23 / 21.57 | 44.9 / 46.3 ms | | 15.1 / 15.0 FPS |
| the same executable, `heap_texture_read=known` | as Vibeden | 23.13 / 22.87 | 42.8 / 43.3 ms | | 16.0 / 15.3 FPS |
| the same set, before the full clear change (`59476e31`) | as Vibeden | 22.76 / 23.51 | 43.7 / 41.6 ms | | 15.7 / 14.8 FPS |
| + a full clear drops the buffer bytes under it (`244d8a50`) | as Vibeden | 24.25 / 23.76 | 40.6 / 41.3 ms | | 16.4 / 16.2 FPS |
| + the window outlives the old image over it (`4e49347b`; its base in the same session: 23.84 / 24.12) | as Vibeden | 24.17 / 24.19 | 40.7 / 40.7 ms | | 16.6 / 17.2 FPS |
| all of it, as pushed (`d7f25008`; the build before the last review fixes in the same session: 23.78) | as Vibeden | 23.87 / 23.72 | 41.6 / 42.1 ms | 47.8 / 47.9 ms | 16.5 / 16.8 FPS |
| the fast set before the constants looked up ahead (`b4fe8f50` with its review fixes) | as Vibeden | 23.4 / 23.4 | | | |
| + `constants_ahead` (`ce43b6e5`) | as Vibeden | 24.8 / 24.7 | | | |
| the review fixes and the video memory work after it (`b177b071`) | as Vibeden | 25.33 / 25.52 | | | |
| + surfaces trimmed in place (`d727fb4f`), on the virtual display like the next row | as Vibeden | 26.49 / 26.39 | 37.5 / 37.6 ms | 42.9 / 43.0 ms | 17.9 / 18.3 FPS |
| + pages left closed (`654da080`, finding 8; two pairs with the row above) | as Vibeden | 27.04 / 26.75 | 36.7 / 36.9 ms | 42.1 / 43.5 ms | 18.3 / 16.9 FPS |
| Vibeden, same machine, stats medium | its own | 59.8 capped, 59.4 uncapped | | | |

**A buffer of the scene was never written.** A dispatch writes, and the next one reads, a buffer at `0x8102fef000` that the
game declares with `0x1c2000` bytes (1280x720 at 2 bytes, inside the tail of finding 1). Its window ended at the first
surface that still owed memory, so the writer had 4 bytes in 694 of 694 dispatches and the reader old memory. Fixed: a
window has all that the guest declared (architecture §7.4.4), with FPS unchanged. No difference is visible in the standing
view (one picture each).

**The writer of that buffer waited for the card in every frame.** Watching memory that a surface still owes is refused, so the
new window became a copy outside the cache: its dispatch ran with a wait for the card, and the reader made the window again.
Now the window is planned and watched again after the surface came to memory. The reader uses the writer's window in 700 of
750 frames; in the other 50 the second try is refused too and the old path runs (why is not known; a third try after the last
landing left 37 of them and gave 19.46 / 19.68 against 19.76 / 19.95 FPS, dropped). What is left there is the
wait for the surface itself, ~3.4-4 ms of the Data stage per frame.

**That buffer went to memory and back in every frame, for nobody (fixed, `244d8a50` and `4e49347b`).** A dispatch writes it, another
reads it, and then a full clear of a 2560x1440 target takes the same memory. The clear brought the 1.8 MB to memory before it
wrote over them, which also counted as a read, so an early copy brought them after each later write as well. Next frame the
window was lost to the leftover of that image and made again, 2.7 MB. Now a clear that writes every byte ends what the buffer
owes there (exact, no key), and the lookup lets go of the leftover before it gives the window up (`image_to_buffer=forget` only).
Lost windows per run: 1165 -> 9. What is left is the wait for the worker in `forget_leftovers`, ~1.5 ms of the Data stage per
frame: it has to be sure that the worker is not landing the leftover at that moment.

**The game prepares a frame and draws it one after the other, by its own order.** Its render thread hands over a whole frame in
~0.7 ms, waits at once for the fence of that same frame (12-20 ms, our Data stage), presents, and only then do the jobs of the
next frame start (~24-28 ms). So the Data stage and the guest's own CPU add up, and neither hides behind the other. Vibeden
signals the fence at the same place; at 60 FPS its guest part has to fit in ~5 ms. The guest part makes ~2000 kernel calls and
does not get faster with more cores: 7.0 ms without workers, 7.3 with one, 10.4 with two or more.

**The 64-row limit is dead.** Cutting what is left of an old image into surfaces of 1 MiB read 23.45 / 23.11 against 19.81 /
19.97 FPS only because the reader then had 4 bytes too: with the declared size it gives nothing. What it does show is the
price of that one buffer, ~3 FPS (~7 ms per frame), which is a ceiling for doing its hand-over on the card.

**The white stems of `list_indirect=on` are fixed (`806626d7`); the leaves that go and come back are not explained.** A page of
a buffer that the guest rewrites often is compared with a copy of what was sent last. A counter was 0 there, the card
counted to N, N came to memory, the guest wrote 0 again, and 0 against 0 read as "nothing changed": the card went on from N
up to the limit of the list. Now a page that the card wrote goes back whole once after it came to memory. Four runs with
pictures since then, each the first of its build, show leaves and no white stem. Whether the flicker was the same
defect is a hypothesis: it was not seen again, and nobody looked for it in a long run. The lists alone are neutral (20.98 / 21.16
against 21.01 / 21.25 FPS): the wait for the commands (6.8 s per run) came back as waits for two other reads, which the
next two policies take away. A picture counts only when somebody looked at it: a count of white pixels took the name of
the place, which the game writes in white, for the defect.

**The bar since 2026-12-28 is a right picture in practice, not the same bytes** (the user's word). Work that nobody can see
may be skipped by a relaxed policy, with the exact mode still there.

**First relaxed policy of that kind: `image_to_buffer=forget`** (exact mode `land`, the default). What is left of an old image
(`SurfaceOrigin::Leftover`) stops owing its bytes when a shader uses its memory as a buffer: no copy and no wait, and the
buffer sees the bytes from before the image was drawn. +0.9 FPS in both pairs, with the same draws and dispatches per frame.
Landings of leftovers fall from ~945 to ~32 per run. Owes the NVIDIA A/B. Two ways that do not work: only not landing (17.50 / 18.20 against
19.99 / 20.49 FPS: memory that somebody owes cannot be watched, so the dispatch goes back to the path that waits for the
card), and taking the leftover out of the worker (`hand_over_source_is_gone`: the Image stage may have planned to use it).
With it on, the Data stage works ~29 ms per frame and **waits 12 ms for something to do** (26% of a 25 s profile).

**`gpu_pointer_read=known`** (exact mode `wait`): a draw needs the address of a buffer, 8 bytes in a table that a program with
no provable extent may have written. The last address read there stands for it while guest memory still has it, for 64 uses.
Never outdated in ~20 thousand uses per run (`[Stop] gpu_pointer_read:`). +1.3 FPS together with the lists; it gave nothing
without them (finding 3), because the draws then waited for the commands anyway.

**`heap_texture_read=known`** (exact mode `land`): the Image stage prepares every slot of the bindless heap that changed, read by
a shader or not. Slot 3690 is a 2048x225 texture on the very buffer of finding 1 (`0x8102fef000`, `0x1c2000` bytes), which a
compute program writes in each frame: 2 MiB came to memory, were decoded and went back to the card, ~3 ms at the end of
the frame. Painted magenta, it shows nowhere in the scene. Now the slot keeps the texture that it had while the card owes
bytes there, for 64 looks, and up to 512 while the card goes on writing; a texture that a shader names is still read. +0.9 and +1.3 FPS. A game that does draw with such a
slot sees it late, so this one needs eyes on the library before it is a default. The reference has no such case: it
resolves only what the shader asks for, and waits for the buffer there too (`texture_cache.h:2832`, `ReadBlock`).

**One run in a while falls to ~5 FPS** (seen twice, in two builds: rows, 5.19 FPS; declared window, 5.54 FPS on 2026-12-27),
and the next one is normal. The GPU threads do their usual work per frame (back 34-41 ms); one guest core takes 95-135 ms per
frame instead of ~27, so the game waits for its own CPU. Not investigated. Such a run is no measurement.

60 FPS needs every stage under 16.6 ms per frame and no wait for the GPU inside the frame.

**A run could freeze for good (since `9edbb2c5`).** The landing that a write of the Data stage asked for waited for an operation of
the Image stage that the Data stage still held back in its own batch. Seen once in ~100 runs, by the stacks of the frozen process:
Data in `wait_images_for_dirty_ssbos`, Image idle on an empty queue. Whoever lands now sends first what its thread holds back
(architecture §5.4, rule 1). The stop with `readback_eager=off` (below) may have been the same one: not checked.

**The first seconds after the loading screen** are guest code and shaders, not the scene: both are now kept between runs (`92c2426b`,
`eaf88150`). From the first frame of the world, 10 FPS come after ~4.5 s and 20 FPS after ~11 s. In between the guest cores wait 17-24% of
the time for the lock of the kernel, which is held while a submit waits for its queue or for the card to drain. Not fixed.

## Frame model (Max Resolution on; `VIBERDEN_FRAME_TRACE=105:800`, read with `tools/frame-trace/frame_trace.py`)

One run, 13 frames. The frame is 49-50 ms without the trace and 54.5 ms while its window is open, and classes of many
small operations read up to 0.1 us per operation high. `docs/tools.md` §8.6 has the commands.

- Front -> Data (`viberden-gpu-back`) -> Image (`viberden-gpu-image`) -> worker (`viberden-vk-maxwell3d`). The guest
  hands over 12 submits per frame, 35 thousand Data operations (`handovers`): guest thread 3 sends one at the present
  (19-29 thousand operations) and eight more 21-45 ms later, of which only the last is large (6-16 thousand); the main
  thread sends three small ones (60-200 operations) with those eight. The cut between the two large ones moves from
  frame to frame, the stream does not.
- **The frame is the Data stage going once through that stream** (all 13 frames alike; `gantt 4 0.5` shows one):
  busy 40-42 ms, then blocked 5.7-6.7 ms in the image landing (2.8-3.1 in two frames), then idle 2.6-3.4 ms until the
  Front feeds it again. The Front sits 17-18 ms in one `wait_for` on the whole queue, from 32-36 ms after the present
  until 3.0 ms (2.7-3.1) before the next: a command list entry with the sync bit (`fetch_entry_words` sets
  `last_sync_seq` to all that the Front has emitted) that it may not read ahead of the back (`pbw` in the `p16=`
  stats, 4.3 per frame, the other three about 1 ms each). When that wait begins the back is 5.0-5.8 thousand
  operations behind, and they take 17-18 ms because the landing is among them. Which rule refuses the read without
  a wait is not measured: the frame's `DmaClear` runs after the wait is over (50.6 ms) and its `DmaQueryReport`
  before it begins (25-27 ms), so `last_dma_write_seq` is not it; what is left is an entry that is no known list
  shape (`classify_entry`), one in the middle of a method, or bytes under a dirty surface or SSBO
  (`try_read_gpu_clean_nonblocking`). The 0.9-7.5 thousand operations that the Front emits after that wait end
  11-13 ms into the next frame, so the image presented does not have them.
- **The Front is parked most of the frame, and the Data stage runs dry behind it.** Its 21 ms of idle are 271 short
  waits per frame (49 of them over 0.1 ms): a channel stopped at a semaphore acquire that nothing in the queue and
  nothing in memory meets yet, looked at again after every batch of the back (`acqp` in the `p16=` stats, 300 per
  frame; the frame has 46 `SemaphoreRelease` and 24 `SemaphoreReportRelease`). The Data stage is idle 112 times per
  frame for 7.1 ms: 50 times (3.8 ms, 76 us each) while the Front is parked, 3.3 times (2.3 ms) while the Front waits
  for the whole queue, and 59 short ones (1.1 ms) with the Front at work. So the two kinds of wait of the Front cost
  the frame about 6 ms, and the other 41 are work of the Data stage. Which word each park waits on and who releases
  it is not measured (the trace has no event for it).
- The guest is ahead and waits for the pipeline: the main thread runs 6.9 ms per frame and waits 21.7 ms in
  `WaitSynchronization`, the job threads run 4-7 ms each, thread 3 sleeps between its submits. A delay of 850 us in
  every guest submit call (10 ms per frame) leaves the frame where it was (medians 49.78 -> 49.19 and 49.47 -> 50.84
  ms). At real-time speed (`VR_BENCH_SPEED_LIMIT=100`) the scene gives 20.93 FPS (median 47.79 ms), so the fast guest
  clock of the benchmark does not make the frame either.
- Where each stage's time goes, ms per frame (`summary`):
  - Data: draws 15.9 (870 `DrawBase` at a median of 6.9 us, 129 of them over 20 us for 4.2 ms; 2100 `DrawDelta` at
    2.7 us), compute 8.7 (20,559 `ComputeMethod` operations with a median of 0.1 us: the time is in 116 dispatches
    over 20 us), `InlineCbufBatch` 7.3 (5517), idle 6.8 (110 times), landing 5.8 (1.0), reports 3.4 (2315), outside any
    operation 3.5, `wait_for` the Image stage 1.2, SSBO readback 0.8.
  - Image: idle 29.3, draws 13.8 (2616; 2.6 of them over 200 us for 4.2 ms), clears with hand-overs 3.7, compute 2.5,
    landing 0.7.
  - worker: idle 25.2, draws 12.6, `ReadbackDirtySurfaces` 3.4 (1.8), waits for the GPU 2.7 (4.2), hand-overs 1.4,
    compute 1.3; 33.8 submits.
  - Front: idle 21.2 (parked at an acquire), `wait_for` 20.3 (4.3), own work 13.0.
  - Per frame the Data stage also runs 2315 `ZPassCounter` and 2315 `CounterReport` (occlusion counts), 1128
    `RenderCondition`, 82 `ClearSurface`, 53 list snapshots and 12 list landings.
  - Guest cores: 115 ms of guest code per frame over six cores (36 of them thread 86, background) and 7.0 ms inside
    `wait_and_land_outside_gate`.
- **What a millisecond is worth, measured** (`patches/tempexp-stage-delay.patch`: a busy delay of 4 us per draw in one
  stage; one run each, base 48.7 ms):

  | Stage | work added per frame | median frame | frame per ms of work |
  | --- | --- | --- | --- |
  | Data | 10.5 ms | 58.9 ms | 1.0 |
  | worker | 10.4 ms | 56.0 ms | 0.73 |
  | Image | 10.4 ms | 54.0 ms | 0.54 |
  | Front | 10.4 ms | 49.4 ms | 0.1 |

  The three add up to more than 1: the stages run partly one after the other, because the Data stage stops and waits
  for the worker several times a frame.
- Per frame: 2970 draws in the Data stage (2616 reach the Image stage), 146 compute dispatches, 66 clears, 33.8
  submits, 50 hand-overs.
- With Max Resolution off the frame is 39.6 ms and the Data stage is the limit there too; the budget below was taken
  there with the CPU sampler.
- Yardstick: Vibeden's whole back costs 17.1 ms per frame for the same work on the weaker PC (49.6 FPS there: front
  11.8, back 17.1 with compute 1.8, render 9.1, worker 9.1 ms). The Data stage alone is busy 2.4 times that.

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
| image hand-overs (before `d727fb4f`) | 56, converting 740 MB of image -> bytes -> image | 2.9 |
| between the spans (barriers, copies) | spread thin, no single item over 0.7 | 3.3 |

Passes end mostly for a submit (83 per frame, 3.7 draws each), a list slot (38), SSBO patch copies (35) and a change of
targets (19); breaking them is not where the GPU time goes.

## Data stage profile (Max Resolution on, before the declared window; `sample.py t8 ... --names viberden-gpu-back`, 30 s)

| Item | % of wall | Notes |
| --- | --- | --- |
| draws | 29.9 | cbufs 11.4 (`read_cached_tracked_slow` 6.6), SSBOs 4.4, geometry 2.2, `arm_ro_gpu_range` 1.5, texture handles 1.2 |
| compute | 22.5 | image landing inside `get_or_probe_window` 9.3, `register_written_ssbos` 5.2, SSBO readback in `locate_ssbo` 2.6, `refresh_gpu_dirty_clean_pages` 2.0 |
| `write_inline_cbuf_batch` | 11.1 | 6.0 of it waiting on the coherence gate |
| `prepare_zpass_report` | 6.6 | page marks 3.4 |
| page protection, all callers | 4.3 | report pages 2.2, written SSBO pages 2.1 |
| idle | 13.0 | |

No single function has more than about 3% of its own. **Per operation the gap to Vibeden is compute**: 8.7 ms plus 4.9 ms of
waits per frame for ~140 dispatches, against 1.8 ms there (weaker PC). The length probe of a buffer
(`probe_contiguous_mapped_len`) is not the cost: it runs only when a window is missing.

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
   not per key), which would also end the 740 MB of conversions. The game declares `0x1c2000` bytes for that buffer; one dispatch writes it and the
   next reads it.
2. **Rows** (`c34a5697`, in `dev` without a key): `ResidentSurfaceKey::rows()` is the memory that
   holds rows, `phys_ranges` stays the place; every owner mark, `HandOver::plan` and the landing writes use rows. The
   padding after the last row is no longer owned nor zeroed (the console writes only rows), and image landings fall from
   2 to 1 per frame with Max Resolution off (`surf_rb` submits 1729 -> 705). FPS does not move there; with Max
   Resolution on two runs came out 0.5 FPS ahead. Went to `dev` on the user's order and still owes: tests that fail without it (plan `rest`
   leaves padding out, landing leaves the bytes after the last row alone, discard-by-cover), mutation, texture-side
   queries by rows (`textures.rs` `is_covered`, `resident_textures.rs` `converted`), review, architecture §7.4.
3. **Pointer-table reads** in `locate_ssbo` (8 bytes at VA `0x1979e64940`, phys `0x172fb4940`, binding 1323) wait for an SSBO
   readback once per frame (1.8 ms in the trace). Without the lists the last known value gave nothing (20.18 / 20.09 against
   20.02 / 19.83 FPS); with them it is the policy `gpu_pointer_read=known`. An exact way out would have to send the writer to the
   card earlier. ~7 window misses per frame with no cover at VA `0x100000000`, `0x100001190`, `0x100001200`.
4. **Coherence gate**: one mutex for every guest slow-path access and every GPU-side memory operation. Constants no longer
   take it with `ungated_inline_writes=on` (architecture §7.2, off by default): of 2.5 M writes counted in the standing scene
   95.6% go to a page that is watched but `Quiet` or `Untracked`, 4.1% to one that nobody watches, 0.3% to an `Armed` one and none
   to a producer's; 5.7 M batches of a run go without the gate and 10-18 k with it. The draws upload as many new constants
   as before (828 / 836 per frame against 868 / 857). Part of the wait moved to `arm_ro_and_snapshot_physical_pages_inner`
   (0.84 -> 2.0 ms per frame in the throwaway version). **Dead end:** giving the stamps of an already `Armed` page without the gate
   as well made 19.96 / 20.64 against 19.58 / 19.88 FPS, no better than the constants alone, with a worse 1% low
   (11.2 / 12.0 against 13.2 / 14.5).
5. **Work repeated every frame** (not yet measured one by one): written SSBO pages protected and opened again
   (`early_land=20442/227879`), 171 report pages, cbufs read again with equal bytes (`cbuf_diag` `unarm_eq=1.58M`, 4.5 GB
   per run), 32 submits against 21.7 in Vibeden (`idle_eager` two thirds of them).
6. **Kernel lock** (for when the guest phase is the limit): `hos_lock svc=` 9.25M acquires, 4.0M contended, 92 s waited
   per run summed over the cores; the timer thread is not starved (1.28-1.34 s per run).
7. **Front capacity cliffs**: `QueuedWrites::recent_inline_runs` (256), `front_qmd_overlays` (32), `QueuedReleases` (256)
   and the 64-slot Front queue filling with `ResumeParked`. No gain until the Data stage is faster. About two failed
   non-blocking QMD reads per frame leave the Front without its copy of the compute scheduler for a third of the
   signals, and it parks at acquires. Most failures are the 256-run overflow (1.16 M of 1.22 M refused reads in one
   instrumented run); letting DMA block only the bytes that it writes changed nothing. Taking the scheduler back while only
   `CpuMemorySync` is queued broke the scene twice with `gpu_coherence_fault_write_readback`, as did never parking:
   no ceiling was measured, and why that error appears is open.
8. **Pages closed and opened again every frame for data that the CPU never reads: done**, architecture §7.2. The page stays closed after
   the landing and the first access of the CPU opens it. In one run 3.3 M pages were left closed and the CPU opened 0.31 M: +0.36 and +0.55 FPS. Open: the reads
   that go through the gate rose from 0.70 M to 2.0 M per run, three times what the opened pages explain. Suspect, not measured: a site that
   meets a closed page is compiled again without fastmem (`fastmem_fault_site=by-cause`), and there is no way back for it.

## What Vibeden skips by policy, and what of it fits here

Read in its source at `e6822ae5` (`core/policy_registry.h`, 1381 lines, and the places named); its defaults are the relaxed modes.

| Vibeden | What it does not do | Here |
| --- | --- | --- |
| no copy between images of different shapes on one memory (`texture_cache.h:3805` only links them) | the 56 hand-overs and 740 MB per frame | two thirds of them copy nothing since `d727fb4f` (`in_place_trims`, architecture §7.4.3); **the rest is still the largest one left.** Dropping the leftovers alone was a dead end (13.5 FPS, `docs/status.md`): the old image died with them. To try: the old image stays whole and goes on owing its bytes, and the new one takes nothing when a clear covers it |
| `contained_images=discard`, `superseded_targets=sweep` | bringing back a target that a cleared one covers, or that was replaced and unused for 60 frames | goes with the line above; `image_to_buffer=forget` is this for one case |
| `gpu_written_lists=indirect` | waiting for the commands that the card writes | `list_indirect` |
| `native_read_back=trap-early` | copies at fences: a page comes back when the guest reads it, early if it read it before | `readback_eager=history` |
| `VK_QUERY_CONTROL_PRECISE_BIT` only at its High level (`vk_query_cache.cpp:585`) | exact occlusion counts | tried: 21.75 / 21.86 against 21.41-22.04 FPS, nothing |
| `gpu_thread_placement=pin` | leaving the GPU threads to the system | tried: 0.7 FPS slower than ours, which gives them four cores of their own |
| `acquire_answer=noted` | draining the back to answer a semaphore acquire: the last release that the front sent to the word answers | possible; the Front is worth 0.1 ms of frame per ms, so not now |
| `uniform_keep_reuse=pool` | copying the constants again for each draw: a slice is used again by address and size until something writes there | item 4 of the order below |
| semaphores written at once and not in GPU order, below High (`accuracy_parts.h`, `QueryOrdering`) | keeping the guest until the card is there | would wake the guest earlier; it may then write over what the Image stage still has to read, so it needs a trap first |
| `macro_query_reads=stale` | catching the render thread up before a macro reads a count | no: its own registry says that it made the Ocarina flicker |

Vibeden also resolves only the textures that a shader names. Preparing the whole heap is ours, and `heap_texture_read=known`
takes away the wait of it, not the work.

## In `dev`, with something still owed

The user asked for one branch with everything on 2026-12-27, before these were finished. Since 2026-12-28 the relaxed ones are
what a game runs with (`FAST_PRESET`), also the player's word.

| Change | What it makes possible | Owes |
| --- | --- | --- |
| rows (`c34a5697`, no key) | padding after the last row is not owned nor zeroed: one landing less per frame with Max Resolution off | the tests of finding 2, mutation, review, a clean A/B |
| queued inline writes by address (`0108870e`, no key) | no 256-run limit in the Front: failed QMD reads 686 -> 367 in the same span of the log, FPS unchanged | a test that fails without it, mutation, review |
| `image_to_buffer=forget` | what is left of an old image does not come back for a buffer, +0.9 FPS in both pairs | a run on NVIDIA; the whole library |
| `gpu_pointer_read=known` | no draw waits for a buffer address, +1.3 FPS with the lists | the same |
| `heap_texture_read=known` | no heap slot waits for a buffer, +0.9 / +1.3 FPS | the same |
| `list_indirect` | no thread waits for the commands that the card writes | a long run with eyes on the leaves; a run on NVIDIA |
| `ungated_inline_writes` | the Data stage does not wait to write constants, +1.2 FPS in both pairs | a run on NVIDIA |

Not in `dev`: unmapping GPU memory without waiting for the GPU (`crate::services::nvdrv::drain_gpu_backend` in `graphics_supervisor.rs`). It
keeps no core of the guest waiting in a call, and measured nothing to +0.2 FPS. It needs a test with an asynchronous backend first.

## Next, in this order

1. The buffer at `0x8102fef000` on the card: designs (a) and (b) of finding 1. Its bytes go image -> guest memory -> buffer
   with a wait in each frame. With the relaxed policies only ~1.5 ms is left (`4e49347b`: the wait for the worker in
   `forget_leftovers`), and being tried against that is to trim the leftover in place, so that nothing has to be forgotten.
   The design below is for the exact mode, where ~4 ms of the ~7 ms ceiling are left.
   **Design, not built** (second opinion asked and given on 2026-12-27; V = read in the code, H = hypothesis). The Data stage sends the
   Image stage an operation at its place in the stream: "fill these ranges of this window with what the surfaces owe there".
   It marks the window as the owner at once and does not wait. The Image stage moves the bytes on the card, or lands the
   surfaces and patches the window from memory when it cannot.
   - First case: only a surface of plain bytes (the `4096x172` leftover), one `vkCmdCopyImageToBuffer`. The contract between the
     stages does not depend on how the bytes are copied, so tiled and depth surfaces come later without changing it.
   - Fill a window that exists: `LeftOutPages` already knows which pages a surface owes. Making a new one goes through
     `bus.read_gpu` (V, `ssbo_cache.rs`), which lands the surface, the wait that this removes.
   - Order: the window's `WritePos` has to be above that of every surface it takes from, or the page ledger refuses it
     (V, `check_write_order_after`). So only from surfaces already marked when the operation is sent.
   - A guest fault waits for the operation (V, `wait_images_for_dirty_ssbos`). It must have left the batch by then: `push_immediate`.
   - The Image stage lands buffers without a cutoff (V, `run.rs` `is_image_stage_thread`, `None`): at an earlier operation it
     would read the window before it is filled. It has to pass its own position.
   - A refusal patches only the ranges of the surfaces, through `UndoJournal::apply_undo_after`, or bytes written later in the
     stream get into it (H).
   - Off with `exact` and `verify`: the CPU copy of the window would not see the late patch (H).
   - Tests first: a fault while the operation is on its way, and a landing in the Image stage before it.
2. The coherence gate: the Data stage waits 4.7 ms per frame for it (`gate`, `b8abd169`). The longest holds are the Image
   stage changing the owner of memory in a hand-over, `mark_image_producers_batch` 1.56 ms and `discard_image_producers_batch`
   1.28 ms per frame, ~40 us each. Sampled: no page protection in them, only the ledger going over every page twice, once to
   add the new owner and once to take the old one out. Idea, not built: one operation that puts the new owner in the place of
   the old one for whole ranges, with the same state of the pages at the end.
   **Ceiling ~+1 FPS, for removing these holds whole:** 40 us more in each of the 104 calls per frame
   (`patches/tempexp-longer-owner-change.patch`) took the holds from 2.84 to 7.15 ms and the median frame from 50.5 to
   54.2 ms (18.41 / 18.39 against 19.69 / 19.75 FPS), 0.87 ms of frame per ms held. One pass in place of two would win
   about half of it (H), so the constants (item 4) come first.
3. Waits of the Data stage for the Image stage. The render condition no longer waits for a release in flight, whose value is known when
   it is sent: 12.2 waits per frame became 6.2, and 2.6 ms became 1.5, with the FPS as before (24.8 / 25.4 against 25.1 / 24.9). Left: I2M
   uploads and the windows of dispatches. Keeping exact ranges of what images write instead of whole pages gave nothing
   (`exp/exact-image-writes`).
4. Constants: the writes are done (finding 4) and most reads come from the Front. Left: what a draw reads again although nothing wrote it. Vibeden skips a binding that is already resolved
   (`buffer_cache.h` `UpdateUniformBuffers`) and copies an inline write straight to its pool.
5. Report pages (`prepare_zpass_report`).
6. Draws that skip what is kept of a prepared draw. `prepare_draw_with_state_epoch` leaves out both `draw_preambles` and
   `draw_shaders_cache` for a draw with a mesh, tessellation or geometry program (`has_opt_stages`, read in `exact_draw.rs`). In a
   trace taken with the relaxed policies (52 ms frames), 549 of 872 `DrawBase` per frame go the long way and 374 look their
   programs up again; `DrawBase` itself is 5.7 ms and the lookup 0.6. That these 374 are the mesh draws is a hypothesis: count
   them by kind first. A kept entry for a mesh draw also has to check its primitive header, which is in guest memory.
   In the same trace: `CounterReport` 3.8 ms, more than half of it in the slowest 5%, and `ComputeMethod/reg_written` 2.6 ms.

**Data stage now** (25 s sample of `b177b071`'s parent set, 77% of a core, % of samples): draws 30.4 (buffers 7.7, constants 6.7, geometry
3.1, texture handles 2.1), dispatches 20.0 (windows of buffers 11.1, records of what they write 6.6, half of it page protection and the gate),
reports 9.2 (their pages 5.6: page protection 2.0, the gate 2.4), inline constants 5.3, uploads 2.1, idle 16.6. The jump tables and
hashes of compute programs do not show (under 0.7). The frame is ~40 ms and this stage ~28; 1 ms of it is worth ~0.8 ms of frame.
**A sum of small steps does not reach 16.6 ms**: with every wait gone it is still ~23. What is left is to prepare draws beside this
thread, as the constants are: the Front has room, and a guess that is checked costs only the check. Buffers that the card writes are the
hard part, because a guess about them cannot be checked against memory. No design yet.

Where the Data stage's frame went before all this (trace of `b8abd169`, 55 ms frames): idle 7.9 ms, of which 5.2 with the `Front` idle too,
because the guest has handed nothing over yet; waits inside operations ~11 ms (gate 4.7, the surface landing 3.6, the pointer
1.8, the Image stage 1.2); work ~35 ms. With every wait gone the work alone is still twice the 16.6 ms of 60 FPS. Of
20 336 compute methods per frame, 2.5 take 7.1 ms, nearly all of it those waits; 19 993 take under 1 us each, 1.5 ms in all.

- **Video memory was about twice what Vibeden uses in the same scene** (reported by the user on 2026-12-28, read in the Task
  Manager on both). `[Stop] shader_cache:` tells who holds it. 10.6 GB became 8.4 GB by giving no image to passes without a color or
  a depth. Left, in MiB: textures 4200, images that wait to be used again 1171, surfaces 670, buffers 359, copies 293, room in the blocks
  228. Next: the images that wait. `textures_worker_safety_from_device_local` has a fixed margin of 1 GiB, which may sweep on small cards.
  **A smaller card can be played** with `--policy vram_limit=8gb` (tools.md): one run each, 8 GB gives 25.4 FPS with nothing refused
  (7418 allocations refused before), 6 GB gives 20.5 FPS with 8063 refused.

## Not re-verified this round (from the earlier handoff)

- `DATA_IMAGE_QUEUE_CAP` x `IMAGE_BATCH_LIMIT` lets several frames be in flight (`run.rs`); `SplitDataStage::prepare_compute`
  calls `image_writes.insert_unknown` for compute with writable storage images (rule-2 waits).
- `readback_eager=off` (an exact mode) stopped the Ocarina once: `gpu_coherence_fault_write_readback [site=image_op]`, then a
  present fence that never came (`363afbf3`, one run, before the full clear change).
- The leaves that went and came back with `list_indirect=on` (above).

## Coherence gate: who waits and who holds (`frame_trace.py <dir> gate`, same run)

Waits over 3 us and holds over 5 us, per frame; the function is the one that took the gate (`host_memory.rs`).

| Waits | per frame | ms | | Holds | per frame | ms |
| --- | --- | --- | --- | --- | --- | --- |
| guest `read_bytes_internal` | 91.9 | 4.43 | | Image `mark_image_producers_batch` | 34.8 | 1.46 |
| guest `prepare_write_phase1` | 45.9 | 4.35 | | worker `commit_ssbo_producer_landing_batch` | 22.1 | 1.38 |
| Data `try_write_physical_gpu_inline_inner` | 41.8 | 2.11 | | Data `mark_image_producer_physical_ranges_inner` | 118.5 | 1.30 |
| guest `atomic_load_u32_with_scratch` | 62.2 | 1.77 | | Image `discard_image_producers_batch` | 31.2 | 1.22 |
| Data `try_write_physical_gpu_inline_batch_inner` | 17.5 | 1.01 | | Data `try_mark_image_producer_whole_page_if_unwatched` | 122.7 | 0.98 |
| Image `try_write_physical_gpu_inline_inner` | 7.7 | 0.96 | | Data `commit_image_producer_landing_bytes` | 1.0 | 0.55 |
| Data `arm_ro_and_snapshot_physical_pages_inner` | 16.4 | 0.87 | | guest `apply_va_backing_change` | 4.7 | 0.45 |

The Data stage waits 4.7 ms per frame, about 50 us a time, which is the length of the batch holds of the Image stage and
the worker and not of the guest's short ones (who it waits behind is a hypothesis). Over a whole run the guest cores take the gate 136 M times (1.2 M per
second: `read_bytes_internal` 113 M, `prepare_write_phase1` 18.8 M, atomic loads 4.5 M), instructions that faulted
once and now ask the gate on every access. **Measured dead ends:** letting a guest read skip the gate while the stamp
mirror shows no GPU owner on its pages (`patches/tempexp-lockfree-guest-reads.patch`, 112.0 of 112.1 M reads) gave
20.76 / 19.67 / 20.97 against 20.44 / 20.57 / 19.89 FPS (alternating, N=3): the guest waits for the pipeline anyway.
Spinning before blocking on the gate (`VR_EXP_GATE_SPIN=400` in `patches/tempdiag-frame-trace-and-gate-spin.patch`)
left the Data stage's waits at 4.19 against 4.80 ms per frame.

## Measuring traps

- The first run of a suite is slower. A leftover `viberden-cli` or a monitor that is off spoils the numbers (Parsec virtual
  display, `docs/tools.md` §9.1).
- Vibeden on this PC breaks the guest (`svcBreak`, "Userspace PANIC") 40 to 86 s after start, then runs at full GPU load
  without the game and does not close by itself. Only what comes before the break is a measurement.
- GPU usage alone misleads: compare GPU time per frame at the same clock (`adlmon.py` reads clock, activity and power
  from the AMD driver; `gpuutil.ps1` reads the 3D engine of one process).

## Fire Emblem, the plaza

`43.8 FPS` (one run, 2026-12-25) against `60.2` of Vibeden, both with the 60 FPS mod. Goal beyond parity: 20% over Vibeden on
equal terms. Image equal to the reference.

| Thread, ms per frame | Vibeden `bbee4246` (59.3 FPS) | VibeRden `85346907` (32.0 FPS, dirty tree) |
| --- | --- | --- |
| front | 10.8 | 10.5-13 |
| back | 14.8 (4.07 us per draw, 3737 draws) | 23-27 |
| render + worker | 8.9 + 8.1 | ~19 in one thread |
| guest core 0 | 11.8 | 17-20 |

- In Vibeden compute is 1.25 ms per frame for ~204 dispatches; here it was ~5 ms for ~200. The same gap as in Ocarina.
- How Vibeden avoids the work there: 99.7% of its buffer syncs and 99.6% of its storage syncs are skipped, 85.8% of the
  geometry bindings kept, 56.5% of the constant writes dropped as equal, 236 M macro calls answered without running them.
- A frame was its slowest stage plus ~8 ms, once per frame with every GPU stage stopped ~5 ms while guest core 0 ran alone
  (hypothesis: the game starts that part only when the emulated GPU ends the frame before).
- The image fixes of 2026-12-23 cost ~7 FPS; one part was a defect and is fixed, the rest is 3-4 ms of CPU in the back
  (largest step `fa74c811`, the CPU copy of an SSBO window) and guest reads of the current report page (~1500 landings).
- `dk_probe` serves for the cost per draw (10,000 draws in ~21 ms). `TegraBurn` counts dispatches that were refused, so its GPU
  numbers are false. `Furmark-NX` PathTracing shows a flat screen (`2D blit source rect empty or exceeds surface bounds`).
- `--stats perf` takes the plaza from ~32 to 27.2 FPS: good to split cost, never to compare FPS.
