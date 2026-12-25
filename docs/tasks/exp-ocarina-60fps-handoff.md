# `exp/ocarina-60fps` — Handoff, Benchmarks & Merge/Conflict Guide

Disposable task/handoff doc (`AGENTS.md` §2/§5 — `git rm` once integrated).

- **Branch:** `exp/ocarina-60fps` (branched from `a97b816e`, 21 commits ahead)
- **Target game & scene:** *The Legend of Zelda: Ocarina of Time* NX2 (`0400486024DEC000`), Kokiri Forest standing (`~2,570–2,595` draws/f, `~138–142` compute dispatches/f, `~67` clears/f)
- **Hardware:** Windows x64, AMD Ryzen 7 5700X (8C/16T), NVIDIA RTX 5060 Ti 16 GB (driver `610.88`)
- **Reference target (same PC, Vibeden sala steady-state):** `50.0 FPS` (`20.0 ms` mean, `19.4 ms` median, `1% low 34.6–37.2 FPS`, `21.7 vkQueueSubmits/f`, `SL-5 2,600/s`, `[ThreadBudget] front 11.7 ms | back (E) 17.0 ms | render (R) 9.0 ms | worker 9.0 ms`)
- **Branch verification discipline:** Experiment branch (`AGENTS.md` §4) — `cargo test`, `cargo-mutants`, and `cargo xtask check` were skipped during rapid iteration and **must run on promotion**. All default-enabled commits (`a97b816e..7ef26755`, plus `6405d746` with SL-5 default OFF) compile cleanly with 0 warnings in workspace crates and passed live RTX 5060 Ti visual verification (`svc_breaks=0`, `gpu_device_errors=0`, `verify_mismatches=0`, zero observed flicker).

---

## 1. Benchmark Progression (Measured on RTX 5060 Ti)

Standard CLI flags across runs:
`--no-config --cpu dynarmic-fast --gpu vulkan --perf-preset fast --policy "cpu_threading=multicore,image_alias=gpu,gpu_front_back=on,cpu_cold_code=translate,cpu_accuracy=unsafe"` (except `base1-clean-medium` which ran default `gpu_front_back=off`).

### Clean runs (`--stats medium`, no WPR, no `--stats perf` timers)

| Run | Commit / Mode | Window | Post Mean (ms / FPS) | Post Med (ms / FPS) | `draws/f` | `acqw_n/f` | `fland/f` | `vk_sub/f` | `vk_wait` (ms/f) | `vk_land` (ms/f) | `cp_bl` / `cp_hl` (/f) | Visuals |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base1-clean-medium` | `a97b816e` (`front_back=off`) | 1280×720 | `122.31` / `8.18` | `117.09` / `8.54` | 2580 | — | — | 59.0 | 7.91 | 10.35 | 28.7 / 8.3 | Clean |
| `exp0-front-back` | `a97b816e` (`front_back=on`) | 1280×720 | `97.61` / `10.24` | `93.37` / `10.71` | 2585 | 99.69 | 13.00 | 60.4 | 6.95 | 12.72 | 31.0 / 9.4 | Clean |
| `r9-policy-clean` | `f5ff5e89` (Rounds 1–9) | 1280×720 | `73.96` / `13.52` | `71.60` / `13.97` | 2584 | 14.80 | 15.34 | 92.7 | 6.41 | 2.93 | 26.8 / 9.6 | Clean |
| **`r12b-clean`** | **`7ef26755` (Rounds 1–12b)** | **1280×720** | **`60.57` / `16.51`** | **`59.94` / `16.68`** | **2573** | **14.72** | **12.83** | **88.6** | **5.88** | **2.90** | **23.1 / 9.0** | **Clean (`shot_088s.png`)** |
| `r13-bisect-off2` | `6405d746` (`SL-5=off`, default) | 2435×1622 | `62.17` / `16.08` | `61.66` / `16.22` | 2577 | 14.76 | 13.11 | 91.5 | 5.83 | 2.90 | 23.3 / 9.1 | **Clean (live verified)** |
| `r13d-clean` | `6405d746` (`VIBERDEN_EXP_LIST_INDIRECT=on`) | 2933×1517 | `65.18` / `15.34` | `63.73` / `15.69` | 2577 | 15.09 | **0.00** | 97.4 | 7.73 | 3.20 | 26.2 / 17.7 | **Delayed foliage flicker** |

*Note:* `r12b-clean` CSV steady-state (`t >= 80s`, 555 frames) = `16.17 FPS` mean (`61.83 ms`), `16.33 FPS` median (`61.25 ms`), `p95 = 69.31 ms`, `p99 = 94.23 ms`. `r13-bisect-off2` CSV (`t >= 75s`, 391 frames) = `16.15 FPS` mean, `16.27 FPS` median. Overall clean gain: **`2.02×` (`8.18 -> 16.51 FPS` post-steady / `8.54 -> 16.68 FPS` median)**.

### Instrumented per-stage breakdown (`--stats medium,perf`, post-steady ms/frame)

| Metric (ms/f) | `base0-diag-wpr` (`a97b816e`) | `r5-wpr-perf` | `r11-wpr-perf` (`1457f070`) | `r12b-diag` (`7ef26755`) |
|---|---:|---:|---:|---:|
| Frame time (mean / med) | 126.64 / 116.81 | 79.94 / 77.42 | 77.26 / 75.95 | **63.17 / 63.61** |
| `front_cpu` (`GPUFront` active) | — | 23.02 | 24.78 | **20.80** |
| `p16_fw` (`GPUFront` wait on Back) | — | 50.72 | 53.56 | **41.14** |
| `wk_cpu` (`VulkanWorker` total) | 32.57 | 18.18 | 16.92 | **14.99** |
| — `wk_draw` (`pipe`/`desc`/`rec`/`fb`) | 19.46 (1.2/4.7/3.7/4.9) | 16.58 (1.2/4.7/3.7/0.9) | 15.03 (1.3/4.9/3.9/1.0) | **13.38 (1.2/4.4/3.4/0.9)** |
| — `wk_retire` / `wk_pres` | 10.31 / 2.79 | 1.29 / 0.32 | 1.56 / 0.33 | **1.31 / 0.31** |
| `vk_draw` (GPUBack 3D draw prep) | 22.31 | 18.35 | 21.67 | **13.81** |
| — `vk_pre` / `vk_cb` / `vk_rt` | 11.56 / 5.30 / 2.85 | 10.99 / 4.53 / 2.48 | 10.77 / 5.04 / 2.65 | **8.49 / 4.34 / 2.18** |
| — `vk_tex` / `vk_heap` / `vk_ssbo` | 9.99 / 4.85 / 4.44 | 6.94 / 4.63 / 4.81 | 7.91 / 4.18 / 3.83 | **4.85 / 3.26 / 2.62** |
| `vk_clear` / `vk_pland` | 4.34 / 3.96 | 3.81 / 3.45 | 3.68 / 3.25 | **3.06 / 2.75** |
| `cp_ssbo` / `cp_tex` / `cp_wb` | 11.15 / 7.01 / 2.15 | 8.64 / 0.36 / 2.11 | 8.56 / 0.38 / 2.35 | **7.47 / 0.31 / 2.07** |

---

## 2. Autonomous Commit Map & Conflict Matrix vs `origin/work/library-titles` (`029c0bec`)

Both branches diverged from `a97b816e` and overlap on **30 files** (because both solved ~7 overlapping areas independently). **Do NOT raw `git merge`** — selectively cherry-pick/port the unique units onto `work/library-titles` in the order below:

### Group A — Unique high-leverage wins (lowest overlap; port FIRST)

1. **GPUFront QMD/Semaphore/Compute MME64 pipeline (4 commits, drops `acqw_n` `99.7 -> 14.7/f`):**
   - `6131c5e0` — `gpu: allow Equal acquire fast path and expand cbuf direct cache` (2 files; overlap: `pipeline_queue.rs`)
   - `77b5b66b` — `gpu: add GPUFront QMD v3.0 release tracking and non-blocking acquire fast path` (4 files; overlap: `run.rs`, `pipeline_queue.rs`)
   - `9dc85987` — `gpu: add PublishedSemaphores, shadow QMD scheduler, O(k log N) bindless retire, and per-range PageLedger landing check` (11 files; overlap: `run.rs`, `pipeline_queue.rs`, `bindless_heap.rs`, `mod.rs`, `worker.rs`, `page_ledger.rs` — *skip `page_ledger.rs` hunk if `work/library-titles` `c6237862`/`7b0e4724` already supersedes it*)
   - `93914d86` — `gpu-core: execute compute MME64 on GPUFront and fast-path between-method reads` (5 files; overlap: `pipeline_queue.rs` only)

2. **Draw / Cbuf / SSBO / Texture / Descriptor hot-path wins (5 commits, drove `13.5 -> 16.5 FPS`):**
   - `358f5432` — `gpu-vk: use ArmedRegionEpochs for texture memo and cache validated content pages` (4 files; overlap: `draw.rs`, `page_ledger.rs`)
   - `3302128a` — `gpu-vk: key mip-chain cache by first physical range and hoist resident UBO check` (5 files; overlap: `batch.rs`, `copy_images.rs`, `mod.rs`, `ssbos.rs`)
   - `c0cb93b0` — `gpu-vk: reduce SSBO/texture cache allocations and add heap fast path` (3 files; overlap: `bindless_heap.rs`)
   - `1457f070` — `mem/gpu-vk: fast-path producer hand-overs, bindless/tex inline epochs, and SSBO write skip` (10 files; overlap: `bindless_heap.rs`, `draw.rs`, `heap_surfaces.rs`, `mod.rs`, `page_ledger.rs`)
   - `7ef26755` — `gpu-vk: optimize draw, bindless heap, cbuf, and ssbo hot paths` (15 files; overlap: 10 `gpu-vk` files — contains major `cbufs.rs`, `draw.rs`, `descriptors.rs`, `pipeline.rs`, `ssbo_cache.rs` speedups: `vk_draw 21.7 -> 13.8 ms`, `vk_tex 7.9 -> 4.8 ms`, `vk_pre 10.8 -> 8.5 ms`)

### Group B — Overlapping areas already addressed on `work/library-titles` (compare & keep best; skip duplicates)

| Our commit | Summary | Parallel commit(s) on `origin/work/library-titles` | Recommendation |
|---|---|---|---|
| `dc198a9c` | Multi-surface GPU texture conversion & copy image pool | `34cfd531`, `9c2c9b1a` | Keep `work/library-titles` version; compare copy pool size |
| `0d918456` | Pool compute storage surfaces and Layers surfaces | `8d59e808` | Keep `work/library-titles` version; check Layers pooling |
| `7032f70f` | Cache swapchain params, batch zpass settle, heap/report tracking | `23a1de17`, `70137a3d`, `bfb05530` | Keep `work/library-titles` zpass/report commits; port swapchain cache hunk |
| `232f2193` | Fast-path `ByAddress`/report spans & proactive eager/report submit | `bcec363e`, `70137a3d` | Compare `ByAddress` & `submit_if_eager_ssbo_pending` (note: proactive submit raises `vk_sub` from 60 -> 90/f; check trade-off) |
| `96abf297` | Skip full-overwrite hand-over target fill & cache clean surfaces | `7921b2eb`, `8d59e808` | Port full-overwrite fill skip hunk if not already present |
| `7009533f` | Remove dead `unique_pages` work & avoid hand-over epoch storm | `f58a4318`, `c6237862`, `7b0e4724` | Check `host_memory.rs` & `hand_over.rs`; skip superseded `page_ledger.rs` hunks |
| `f5319c32` | Incremental bindless `view_tics` & `SeenSurfaces` armed epochs | `6f3d308b`, `02780a45` | Keep `work/library-titles` bindless table copy; compare `SeenSurfaces` |
| `a74ff0c1` | Track ready zpass report pages in O(k) | `23a1de17` | Compare against `work/library-titles` stretched counter reads |
| `f5ff5e89` | Targeted SSBO region invalidation, unbounded `RegionEpochs`, fast report check | `e9abff6f`, `70137a3d` | Port **unbounded `RegionEpochs`** (`texture_cache.rs`) and targeted SSBO region invalidation (`dirty_ssbo.rs`/`ssbo_cache.rs`) |

### Group C — Opt-in SL-5 GPU-Written Indirect Command Lists (3 autonomous layer commits; default OFF)

- `c3b9b299` — `gpu-core: add SL-5 GPU-written indirect command-list tracking` (12 files; only `pipeline_queue.rs` overlaps)
- `15272731` — `gpu-vk: add ListSlotBuffer and indirect dispatch/draw execution for SL-5` (15 files; 9 overlap)
- `6405d746` — `cli: wire opt-in SL-5 indirect lists (VIBERDEN_EXP_LIST_INDIRECT=on)` (1 file: `run.rs`)

**Measured SL-5 telemetry (`r13d-clean`, `VIBERDEN_EXP_LIST_INDIRECT=on`):**
- `[Stop] list_indirect: compute=11842 draw=40443 snap_gpu=18796 snap_cpu=33489 ind_disp=11842 ind_draw=38281 owed=35526 rb_f=1991 rb_b=0 ref_dry=0 ref_slot=0`
- `fland`: **`11,025 -> 1`** (99.99% reduction in `FrontRead::Commands` GPU landings), `pbw`: **`21,340 -> 10,392`** (-51%).
- `100%` of compute indirect calls ran via `vkCmdDispatchIndirect`; `38,281` 3D/mesh draws ran via `vkCmdDrawIndirect` / `vkCmdDrawMeshTasksIndirectEXT` with `0` back readbacks (`rb_b=0`).
- **Why default OFF right now (2 open items):**
  1. **Delayed foliage flicker:** Live visual testing confirmed zero defects with `VIBERDEN_EXP_LIST_INDIRECT=off` (`r13-bisect-off2`), while `VIBERDEN_EXP_LIST_INDIRECT=on` (`r13d-clean`) flickers tree foliage/plants after ~10–20s of steady state (user also noted brief texture degradation right before flicker). Likely suspects to isolate first with a `compute`-only vs `draw`-only toggle:
     - `LandListWord` (`mod.rs:land_list_word_inner`) marks the I2M target page GPU-dirty in `dirty_ssbos` (`cp_ms: cb d=0 -> 686`, `cp_hl 9.0 -> 17.7/f`), interacting with `ssbo_cache` `hot_pages` / `early_ssbo_lander` / `cbuf_read_cache` once `read_history` and `page_rewatch=learned` warm up (~10s).
     - `ListSlotBuffer` slot reuse after 4096 slots (~4–5s) or `try_bind_dirty_ssbo_as_vb` returning a dirty SSBO window while an early landing is transitioning.
  2. **Throughput ceiling until `GPUBack` splits `E || R`:** Single-threaded `GPUBack` (`~56 ms/f`) hides SL-5's `GPUFront` win, while carrying `33K` clean CPU-written 2-word 3D draws (`snap_cpu=33,489`, due to `consumed < last_unknown_mem_write_seq`) splits render passes (`n: 117K -> 166K`) and `LandListWord` raises `cp_hl` (`9.1 -> 17.7/f`) and `vk_sub` (`91.5 -> 97.4/f`).

---

## 3. Remaining Path from 16.5 FPS to 50–60 FPS (from `r12b-diag` budget)

Current steady-state wall time (`~60 ms/f`) is dominated by single-threaded `GPUBack` (`E + R` combined ≈ `55–58 ms/f`), while `GPUFront` is `20.8 ms/f` and `VulkanWorker` is `15.0 ms/f`:

1. **`cp_ssbo` (`7.47 ms/f`)**: `~174/f` dirty SSBO pages miss `hot_pages` promotion (`is_whole == false` partial GPU+CPU pages or `rearm_strikes`).
2. **`vk_pre` (`8.49 ms/f`) + `vk_cb` (`4.34 ms/f`)**: `CbufReadCache::slab` 16K clear storms -> generational retain; per-draw preamble & state diff overhead.
3. **`vk_tex` (`4.85 ms/f`) + `vk_heap` (`3.26 ms/f`)**: content-addressed TIC/TSC decode cache for rotating TIC handles + bindless slow-path elimination.
4. **ZPass occlusion queries (`reports: early=231K`, `vk_sub=88–93/f`)**: port Vibeden's `[OcclFlag]` (~96% of ZPass queries skip HW `vkCmdBeginQuery`/`EndQuery` and dramatically reduce `vkQueueSubmit` churn toward Vibeden's `21.7/f`).
5. **`VulkanWorker` (`15.0 ms/f`: `wk_desc 4.37`, `wk_rec 3.36`)**: descriptor update templates / push-descriptor fast paths + batching once `vk_sub` drops.
6. **Split `GPUBack` into `E || R` (`docs/architecture.md` §5.4) + fix & enable SL-5 + optimize `GPUFront` (`20.8 -> < 12 ms/f`)**: unlocks parallel `Front || E || R || Worker` for `50–60 FPS` (`16.7–20 ms/f`).
