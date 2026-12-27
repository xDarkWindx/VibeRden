# Ocarina of Time (`0400486024DEC000`) — 60 FPS Cross-Session Handoff

Branch: `perf/ocarina-60fps`
Checkpoint commit: `9edbb2c5334b45e1383099a64893c6a2416dde5d` (`9edbb2c5`)

> Remove this file (`git rm docs/tasks/ocarina-60fps.md`) when the milestone work closes.

## Current Baseline & Latest Batch #3 Numbers (`win32-swapchain`, no `--frame-tcp`)

- Baseline (`M15 Stage 2` sequential split): `20.193 FPS` (`Back 40.233 ms/f`).
- `iso-batch3-off`: **`20.742 FPS`** (`med 47.747 ms`, `p95 54.595 ms`, `low1 13.94`, `back 39.617 ms`, `kept_away=0`, `watch landings=0`).
- `diag-full-batch3-split` W20–W26 (before death spiral, even with `--stats full`): **`20.37–21.21 FPS`** (`med 43.0–44.3 ms`, `back 30.1–33.7 ms/f`, `image 21.6–22.5 ms/f`, `tex 6.6–8.1 ms/f`, `iw 3.1–4.5 ms/f`).
- `iso-batch3-split` / `diag-full-batch3-split` W27–W28 (death spiral): **`10.345 FPS`** (`med 101.814 ms`, `image 65.0 ms/f`, `tex` spiked `6.6 -> 40.3 ms/f`, `iw 7333 / 20579.2 ms`, `rest_copy_diag: hit_done=88 hit_pend=443` vs `978 / 0` in `off`).

Artifacts (outside git): `E:\Temp\oot-60fps\m16-batch2\`, `E:\Temp\oot-60fps\m16-batch2b-wpr\`, `E:\Temp\oot-60fps\m16-batch3\`.

## Verified Root Causes Ready for Batch #3b

1. **Unbounded multi-frame lead** — `crates/viberden-cli/src/run.rs:7967,7969`
   - `DATA_IMAGE_QUEUE_CAP = 2048` × `IMAGE_BATCH_LIMIT = 32` allows `65,536` ops in flight (multiple frames), filling `UndoJournal` and causing `rest_copy_diag` `hit_pend` spikes (`0 -> 768`).
   - Fix: right-size to `32` batches × `16` ops (`512` ops) and re-check `hit_pend`.

2. **`UndoJournal` O(N) mutex scan & bloom saturation** — `crates/viberden-gpu-vk/src/maxwell_3d_sink/undo_journal.rs:219,527,572`
   - `active_buckets` is only 512 bits (`BUCKET_WORDS = 8`), and any span `>64` pages (`>256 KiB`) unconditionally returns `true` from `may_overlap_span_lockfree`, locking `inner` and linearly scanning up to `65,536` entries (`guard.entries.iter().rev()`).
   - Fix: add lock-free 4 MiB coarse region bitmask (`16 × AtomicU64`) + `4096`-bit page bloom + O(1) per-page index inside `UndoJournalInner`, plus `[Stop] undo_diag:` telemetry.

3. **Spurious dirty-surface `surf_rb` stalls & generic `"gpu read"` tag** — `crates/viberden-cli/src/run.rs:8964-9045`
   - `DataGpuMemoryBus::{ensure_read_ready_for_phys, prepare_write_phys}` passes hardcoded `"gpu read"` instead of `exec_op_tag`, and lands `240x135x1` (`812×` in split vs `0×` in `off`) / `2048x1x1` (`534×` write + `217×` 1B write) while `DataStage` runs ahead of `ImageStage`.
   - Fix: forward `exec_op_tag` and, before landing a dirty surface (`land_surf == true`), drain `ImageStage` to the highest actually buffered/sent op (`btx.max_op_seq.max(btx.last_sent_op)` — NOT unemitted `prev_emitted_op`), then re-check `overlaps_dirty_phys_ranges`.

4. **Global Rule 2 stalls from compute `insert_unknown`** — `crates/viberden-gpu-vk/src/maxwell_3d_sink/data_image_split.rs:1126-1135`
   - `SplitDataStage::prepare_compute` calls `self.image_writes.insert_unknown(op_seq)` on every compute dispatch with any writable storage image, causing global full-pipeline `iw` waits (`11,724` waits in `diag-full-batch3-split`, `rc = 4.34 ms/f`).
   - Fix: resolve exact writable storage image physical ranges in `prepare_compute` (reusing `cbufs`/`snapshot` like `texel_windows::buffer_images`), keeping `insert_unknown` only as fallback for unresolvable TICs.

## Next CPU Targets After Batch #3b

- `back` (`30.1–32.7 ms/f`): `draw.cb ~5.3 ms/f`, `cp.ssbo ~4.9 ms/f`, `core.cb ~4.5 ms/f` (`unarm_eq = 1.56M / 4.78 GB`, `unarm_chg = 3.31M`).
- `worker` (`24.7–26.5 ms/f`): `desc ~4.1 ms/f` (`cb=1.34s`, `ds=1.08s`, `ss=0.36s`), `rec ~3.0 ms/f`, `ho ~2.0 ms/f`, `idle_eager=20,403`.
- `image` (`21.6–22.5 ms/f`): `tex 6.6–7.5 ms/f`, `heap 2.2 ms/f`, `rt 1.9 ms/f`, `clear 1.8 ms/f`.

## Pending External / Review Task (`#253` from `claudao-quarto`)

- Agent Mail: `http://192.168.31.19:8765/mcp/`, thread `ocarina-60fps`, agent `agy-quarto`, last inbox ID `253`.
- Task: port ONLY the overlay fix (`5f281f7d + b85a99ab`) onto `origin/dev` in a separate worktree + separate `CARGO_TARGET_DIR` as 1 squashed commit, run mutation check on `overlay_blocks_early_land_and_merges_into_landing_until_worker_acks_patch`, pass `cargo xtask check`, run 1 Ocarina check reporting `early_land_blk_ovl`, push a review branch, and send the SHA to `claudao-quarto` before touching `dev`.

## Deferred Visual Item

- Flickering fern leaf (deferred until after major FPS gains).
