# Vendored `dynarmic-fast` Provenance and Local Patches

## Upstream Source

- **Origin:** `Vibeden` commit `e7749e51` (`src/dynarmic`), three-way merged onto `dynarmic-base`
  over their common ancestor `3c88b753` so all VibeRden C ABI v1 bridge hooks, Win64 SEH shadow
  space, A32 frontend/backend hardening, `RegAllocBranchGuardError`, `host_feature_mask`,
  canonical PC validation, ordered access alignment, and `FastmemFaultSiteMode::ByCause` patches
  remain intact alongside the full `dynarmic-fast` x86-64 JIT optimization suite (`5531e8c5`,
  `c502c8d0`, `f334540b`, `01f48037`..`8396997d`).
- **Built as:** a separate shared library (`viberden_dynarmic_fast`) under the exact same flat
  C ABI v1 (`viberden_dynarmic_v1.h`), leaving `viberden_dynarmic_base` completely untouched.

## VibeRden Adaptations

- Replaced all `EDEN_JIT_*` / `FRITCHII_JIT_*` `std::getenv` reads in `a64_emit_x64.cpp`,
  `a64_interface.cpp`, `emit_x64_vector_floating_point.cpp`, `fritchii_cheap_barriers.h`, and
  `jit_opt_off.h` with deterministic defaults and C ABI v1 `cpu_jit_off_mask` control
  (`viberden_dynarmic_opt_bit_by_name` bits `5..=24` for the 20 `JitOpt` passes), which belongs to
  one core (`UserConfig::jit_off_mask`) and not to the process.
- Kept `kMaxBlockInstructions = 72` (matching `max_superblock_insns`) with unconditional
  `LinkBlock` termination on cap exit and `enable_cycle_counting` safety on `LinkBlockFast`.
- Kept `MAX_NUM_CPU_CORES = 256` with 64-byte cache-line-aligned `ExclusiveMonitor::Reservation`
  slots.
- `ExclusiveMonitor` has a lock for each of 64 groups of addresses instead of one for all of them, in the
  generated code too (`EmitExclusiveLockPointer`). With one, each `LDXR` and `STXR` of a core waited for
  those of the others on unrelated addresses.
- Added `JitOpt::ByteCopy` (`bytecopy`, `TranslateByteCopyLoop`): a byte-by-byte copy loop, which the
  guest's `memmove` falls back to for unaligned moves, copies 16 bytes per turn while the result is the
  same. `LocationDescriptor` gained a `BlockKind` for the blocks that share the loop's PC.
- `SharedMode()` is 0: each core has its own code. One translator for all cores is one lock for all
  of them, and a thread of the game waited in it for the translation of another one.
- `UserConfig::cold_block_runs` and `Jit::EnterColdBlock`: `Run` returns with `UserDefined5` at a block
  that is not translated and ran only a few times, and the owner interprets it. `MarkExclusive`,
  `KeepExclusiveValue` and `StoreExclusive` give the owner this core's place in the exclusive monitor,
  so a load in one engine and a store in the other stay one pair. `GetCodeStats` counts both.
- `RemovedTogether`: a fastmem fault in one half of a copy loop also removes the block that picks a half
  and the other half. The picking block alone went round through the dispatcher forever.
- `Jit::GetBlockMap()`: read-only snapshot of compiled `block_descriptors` with host code address, size,
  guest starting PC, and fastmem vs page-table site counts from `fastmem_patch_info` (indexed relative
  to `block_of_code.getCode()` matching `AddFastmemPatch`) for offline ETL/WPR hotspot attribution
  (`--jit-map`).
