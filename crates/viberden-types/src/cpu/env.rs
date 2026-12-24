//! Strictly non-reentrant CPU execution environment contract (`CpuEnv`) and cache-op enums.
//!
//! Pure Layer 1 traits and types shared by `viberden-cpu-interp`, `viberden-cpu-dynarmic`,
//! `viberden-host-mem`, and `viberden-hos` (`docs/architecture.md` §6.1, §6.3, §7.2, §14.1).

use std::fmt;

use crate::addr::GuestVAddr;
use crate::cpu::halt::CpuMemoryFault;

/// AArch64 data cache maintenance operation (`DC *`).
///
/// Aligned with the `Dynarmic::A64::DataCacheOperation` variants while remaining pure Layer 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataCacheOp {
    /// `DC CISW` — clean and invalidate data cache by set/way.
    CleanAndInvalidateBySetWay,
    /// `DC CIVAC` — clean and invalidate data cache by virtual address to Point of Coherency.
    CleanAndInvalidateByVaToPoC,
    /// `DC CSW` — clean data cache by set/way.
    CleanBySetWay,
    /// `DC CVAC` — clean data cache by virtual address to Point of Coherency.
    CleanByVaToPoC,
    /// `DC CVAU` — clean data cache by virtual address to Point of Unification.
    CleanByVaToPoU,
    /// `DC CVAP` — clean data cache by virtual address to Point of Persistence.
    CleanByVaToPoP,
    /// `DC ISW` — invalidate data cache by set/way.
    InvalidateBySetWay,
    /// `DC IVAC` — invalidate data cache by virtual address to Point of Coherency.
    InvalidateByVaToPoC,
    /// `DC ZVA` — zero one cache line aligned down to `DCZID_EL0` block size (64 B on Switch 1/2:
    /// `addr & !63`); may return [`CpuMemoryFault`].
    ZeroByVa,
}

impl fmt::Display for DataCacheOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CleanAndInvalidateBySetWay => f.write_str("DC CISW"),
            Self::CleanAndInvalidateByVaToPoC => f.write_str("DC CIVAC"),
            Self::CleanBySetWay => f.write_str("DC CSW"),
            Self::CleanByVaToPoC => f.write_str("DC CVAC"),
            Self::CleanByVaToPoU => f.write_str("DC CVAU"),
            Self::CleanByVaToPoP => f.write_str("DC CVAP"),
            Self::InvalidateBySetWay => f.write_str("DC ISW"),
            Self::InvalidateByVaToPoC => f.write_str("DC IVAC"),
            Self::ZeroByVa => f.write_str("DC ZVA"),
        }
    }
}

/// AArch64 instruction cache maintenance operation (`IC *`).
///
/// Aligned with `Dynarmic::A64::InstructionCacheOperation` while remaining pure Layer 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InstructionCacheOp {
    /// `IC IVAU` — invalidate instruction cache by virtual address to Point of Unification.
    InvalidateByVaToPoU,
    /// `IC IALLU` — invalidate all instruction caches to Point of Unification.
    InvalidateAllToPoU,
    /// `IC IALLUIS` — invalidate all instruction caches to Point of Unification (Inner Shareable).
    InvalidateAllToPoUInnerShareable,
}

impl fmt::Display for InstructionCacheOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidateByVaToPoU => f.write_str("IC IVAU"),
            Self::InvalidateAllToPoU => f.write_str("IC IALLU"),
            Self::InvalidateAllToPoUInnerShareable => f.write_str("IC IALLUIS"),
        }
    }
}

/// Strictly non-reentrant execution environment provided to `CpuCore::run` and `CpuCore::step`.
///
/// By design, `CpuEnv` has **no** callbacks for `SVC`, `BRK`, undefined/unsupported instructions,
/// or memory-fault traps: all of those exit `run()` / `step()` and return a typed
/// [`HaltReason`](crate::cpu::halt::HaltReason) to the caller so the kernel never re-enters from
/// inside a JIT callback.
///
/// Memory reads and writes take `&mut self` because in `exact` mode a CPU read on a GPU-produced
/// page may trigger a `land-first` GPU readback and transition page coherence state. Pure queries
/// (`ticks_remaining`, `cntpct_el0`, `cntfrq_el0`, `is_read_only_memory`) take `&self`.
pub trait CpuEnv {
    /// Fetches a 4-byte little-endian AArch64 instruction at `addr` (requires `Execute`
    /// permission).
    ///
    /// **Speculative JIT translation rule:** a [`CpuMemoryFault`] with
    /// [`MemoryAccessKind::Execute`](crate::cpu::halt::MemoryAccessKind::Execute) returned while a
    /// JIT backend speculatively translates subsequent instructions in a block must **never**
    /// anticipate `HaltReason::MemoryFault` before architectural control flow actually reaches
    /// `addr`. Cold and warm translation caches must match `InterpA64` identically.
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault>;

    /// Reads a little-endian `u8` from guest memory.
    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault>;

    /// Reads a little-endian `u16` from guest memory.
    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault>;

    /// Reads a little-endian `u32` from guest memory.
    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault>;

    /// Reads a little-endian `u64` from guest memory.
    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault>;

    /// Reads a little-endian `u128` from guest memory (`low64` at `addr`, `high64` at `addr + 8`).
    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault>;

    /// Writes a little-endian `u8` to guest memory.
    fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault>;

    /// Writes a little-endian `u16` to guest memory.
    fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault>;

    /// Writes a little-endian `u32` to guest memory.
    fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault>;

    /// Writes a little-endian `u64` to guest memory.
    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault>;

    /// Writes a little-endian `u128` to guest memory (`low64` at `addr`, `high64` at `addr + 8`).
    fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault>;

    /// Exclusive load (`LDXR`/`LDAXR`, 8-bit): translates `addr` to its physical granule,
    /// registers this core's physical reservation, and returns the value.
    ///
    /// **Anti-deadlock invariant (`docs/architecture.md` §5.3 rule 4):** any `land-first` GPU
    /// producer wait must be resolved completely *outside* the exclusive monitor lock, with the
    /// mapping epoch and reservation revalidated upon re-entry.
    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault>;

    /// Exclusive load (`LDXR`/`LDAXR`, 16-bit); see [`Self::read_exclusive_u8`] for reservation
    /// and anti-deadlock invariants.
    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault>;

    /// Exclusive load (`LDXR`/`LDAXR`, 32-bit); see [`Self::read_exclusive_u8`] for reservation
    /// and anti-deadlock invariants.
    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault>;

    /// Exclusive load (`LDXR`/`LDAXR`, 64-bit); see [`Self::read_exclusive_u8`] for reservation
    /// and anti-deadlock invariants.
    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault>;

    /// Exclusive load (`LDXP`/`LDAXP`, 128-bit little-endian `[low64, high64]`); see
    /// [`Self::read_exclusive_u8`] for reservation and anti-deadlock invariants.
    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault>;

    /// Exclusive store (`STXR`/`STLXR`, 8-bit):
    /// - `Ok(true)`: physical reservation was valid and `expected` matched; committed once and
    ///   invalidated overlapping physical reservations.
    /// - `Ok(false)`: rejected — **zero** guest RAM bytes mutated, **zero** epoch increments, and
    ///   **zero** write-log entries emitted.
    /// - `Err(fault)`: memory fault — likewise zero mutations.
    ///
    /// Must resolve any GPU producer wait outside the exclusive monitor lock and revalidate on
    /// re-entry (`docs/architecture.md` §5.3 rule 4).
    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        value: u8,
        expected: u8,
    ) -> Result<bool, CpuMemoryFault>;

    /// Exclusive store (`STXR`/`STLXR`, 16-bit); see [`Self::write_exclusive_u8`].
    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        value: u16,
        expected: u16,
    ) -> Result<bool, CpuMemoryFault>;

    /// Exclusive store (`STXR`/`STLXR`, 32-bit); see [`Self::write_exclusive_u8`].
    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        value: u32,
        expected: u32,
    ) -> Result<bool, CpuMemoryFault>;

    /// Exclusive store (`STXR`/`STLXR`, 64-bit); see [`Self::write_exclusive_u8`].
    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        value: u64,
        expected: u64,
    ) -> Result<bool, CpuMemoryFault>;

    /// Exclusive store (`STXP`/`STLXP`, 128-bit little-endian `[low64, high64]`); see
    /// [`Self::write_exclusive_u8`].
    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        value: u128,
        expected: u128,
    ) -> Result<bool, CpuMemoryFault>;

    /// Promptly disarms this core's physical exclusive reservation and any associated write-watch.
    ///
    /// **Exact clearing events (`R1`):** must be invoked (together with clearing local backend
    /// exclusive state) on:
    /// 1. guest `CLREX`,
    /// 2. `KThread` context switch,
    /// 3. synchronous exception / `SVC` / `ERET` boundary,
    /// 4. save-state restore / core reset (`docs/architecture.md` §9.2).
    ///
    /// **Preservation invariant:** [`HaltReason::StepComplete`](crate::cpu::halt::HaltReason::StepComplete),
    /// [`HaltReason::TicksExhausted`](crate::cpu::halt::HaltReason::TicksExhausted), and
    /// same-thread [`HaltReason::Interrupt`](crate::cpu::halt::HaltReason::Interrupt) **must**
    /// preserve the exclusive reservation (do **not** call `clear_exclusive` on those halts).
    ///
    /// Must never hold another subsystem's guard across a blocking wait
    /// (`docs/architecture.md` §5.3 rule 4).
    fn clear_exclusive(&mut self);

    /// Architectural instruction synchronization barrier (`ISB`). Default is a no-op.
    fn instruction_barrier(&mut self) {}

    /// Executes a data cache maintenance operation (`DC *`).
    ///
    /// Intentionally has no default implementation so `DC ZVA` (`DataCacheOp::ZeroByVa`) cannot
    /// silently succeed without zeroing the 64-byte `DCZID_EL0` block (`addr & !63`) or
    /// reporting a [`CpuMemoryFault`].
    fn data_cache_op(&mut self, op: DataCacheOp, addr: GuestVAddr) -> Result<(), CpuMemoryFault>;

    /// Executes an instruction cache maintenance operation (`IC *`), allowing the environment to
    /// propagate invalidations across virtual cores (`IC IVAU` / `IC IALLUIS`).
    fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr);

    /// Reports `ticks` consumed by the executing CPU core to the deterministic tick budget.
    fn add_ticks(&mut self, ticks: u64);

    /// Returns the remaining tick budget for the current `CpuCore::run` slice.
    fn ticks_remaining(&self) -> u64;

    /// Returns the virtual generic timer counter (`CNTPCT_EL0`).
    fn cntpct_el0(&self) -> u64;

    /// Returns the constant platform timer frequency (`CNTFRQ_EL0`) in Hz (`u32`, derived from
    /// `viberden-hw-spec::PlatformFacts::cntfrq_hz`: `19_200_000` on Switch 1, `31_250_000` on
    /// Switch 2).
    ///
    /// Must match the `cntfrq_el0` value configured when constructing a `DynarmicA64` core.
    fn cntfrq_el0(&self) -> u32;

    /// Conservative cold-path hint for JIT block translation indicating whether `addr` resides in
    /// immutable read-only memory.
    ///
    /// Defaults to `false`, which is always safe in `exact`, `verify-base`, `verify-fast`, and
    /// `InterpA64`.
    fn is_read_only_memory(&self, _addr: GuestVAddr) -> bool {
        false
    }

    /// The core stops its guest to translate code, or to wait for another core that does
    /// (`begins`), or is done with that.
    fn translation(&mut self, _begins: bool) {}
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn data_cache_op_display_and_uniqueness() {
        let cases = [
            (DataCacheOp::CleanAndInvalidateBySetWay, "DC CISW"),
            (DataCacheOp::CleanAndInvalidateByVaToPoC, "DC CIVAC"),
            (DataCacheOp::CleanBySetWay, "DC CSW"),
            (DataCacheOp::CleanByVaToPoC, "DC CVAC"),
            (DataCacheOp::CleanByVaToPoU, "DC CVAU"),
            (DataCacheOp::CleanByVaToPoP, "DC CVAP"),
            (DataCacheOp::InvalidateBySetWay, "DC ISW"),
            (DataCacheOp::InvalidateByVaToPoC, "DC IVAC"),
            (DataCacheOp::ZeroByVa, "DC ZVA"),
        ];

        let mut seen_ops = HashSet::new();
        let mut seen_names = HashSet::new();
        for (op, expected) in cases {
            assert_eq!(op.to_string(), expected);
            assert!(seen_ops.insert(op));
            assert!(seen_names.insert(expected));
        }
        assert_eq!(seen_ops.len(), 9);
    }

    #[test]
    fn instruction_cache_op_display_and_uniqueness() {
        let cases = [
            (InstructionCacheOp::InvalidateByVaToPoU, "IC IVAU"),
            (InstructionCacheOp::InvalidateAllToPoU, "IC IALLU"),
            (
                InstructionCacheOp::InvalidateAllToPoUInnerShareable,
                "IC IALLUIS",
            ),
        ];

        let mut seen_ops = HashSet::new();
        let mut seen_names = HashSet::new();
        for (op, expected) in cases {
            assert_eq!(op.to_string(), expected);
            assert!(seen_ops.insert(op));
            assert!(seen_names.insert(expected));
        }
        assert_eq!(seen_ops.len(), 3);
    }

    struct MinimalEnv;

    impl CpuEnv for MinimalEnv {
        fn read_code(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0xD503_201F)
        }
        fn read_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_u8(&mut self, _addr: GuestVAddr, _value: u8) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u16(&mut self, _addr: GuestVAddr, _value: u16) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u32(&mut self, _addr: GuestVAddr, _value: u32) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u64(&mut self, _addr: GuestVAddr, _value: u64) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u128(&mut self, _addr: GuestVAddr, _value: u128) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn read_exclusive_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_exclusive_u8(
            &mut self,
            _addr: GuestVAddr,
            _value: u8,
            _expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u16(
            &mut self,
            _addr: GuestVAddr,
            _value: u16,
            _expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            _addr: GuestVAddr,
            _value: u32,
            _expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            _addr: GuestVAddr,
            _value: u64,
            _expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            _addr: GuestVAddr,
            _value: u128,
            _expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn clear_exclusive(&mut self) {}
        fn data_cache_op(
            &mut self,
            _op: DataCacheOp,
            _addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
        fn add_ticks(&mut self, _ticks: u64) {}
        fn ticks_remaining(&self) -> u64 {
            0
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
    }

    #[test]
    fn cpu_env_default_methods_are_safe_conservative_noops() {
        let mut env = MinimalEnv;
        env.instruction_barrier();
        assert!(!env.is_read_only_memory(GuestVAddr::new(0x0000_0000_0000_1000)));
        assert!(!env.is_read_only_memory(GuestVAddr::new(0x0000_0008_0000_0000)));
        assert_eq!(env.cntfrq_el0(), 19_200_000);
    }
}
