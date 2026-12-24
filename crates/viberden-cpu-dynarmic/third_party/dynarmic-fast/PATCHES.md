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
  (`viberden_dynarmic_opt_bit_by_name` bits `5..=24` for the 20 `JitOpt` passes).
- Kept `kMaxBlockInstructions = 72` (matching `max_superblock_insns`) with unconditional
  `LinkBlock` termination on cap exit and `enable_cycle_counting` safety on `LinkBlockFast`.
- Kept `MAX_NUM_CPU_CORES = 256` with 64-byte cache-line-aligned `ExclusiveMonitor::Reservation`
  slots.
- Added `JitOpt::ByteCopy` (`bytecopy`, `TranslateByteCopyLoop`): a byte-by-byte copy loop, which the
  guest's `memmove` falls back to for unaligned moves, copies 16 bytes per turn while the result is the
  same. `LocationDescriptor` gained a `BlockKind` for the blocks that share the loop's PC.
- Added `UserCallbacks::TranslationRaised` (A64 and A32) with the `TranslationNotice` guard: the core
  tells when it stops its guest to translate code, or to wait for another core that does. The clock of
  the guest stands still for as long.
- Shared code (`shared_code.h`) also works without a page table: the fastmem arena says which cores
  share an address space. The wide byte copy is on with shared code too.
- `A64EmitX64::Reserve` and `SharedCode::expected_blocks` give the tables of the translator their room
  at the start: with shared code, one that grows stops every core meanwhile.
