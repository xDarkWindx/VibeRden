//! [`HostCpuMemoryAdapter`] implementing [`viberden_types::cpu::CpuEnv`] (`1.3.1b`).
//!
//! Routes all data loads/stores, code fetches (`Execute`), `DC ZVA` (`[B4]`), and physical
//! 64-byte granule exclusive operations (`LDXR`/`STXR`/`CLREX`, `[B3]`) through an exclusive
//! SPSC [`HostMemoryAccessGuard`] owned by a single `WriterId::CpuCore(core_id)`.

use std::fmt;

use viberden_memory_model::{GuestAccessError, GuestMemoryAccess};
use viberden_types::cpu::{
    CpuEnv, CpuMemoryFault, DataCacheOp, InstructionCacheOp, MemoryAccessKind, MemoryFaultKind,
};
use viberden_types::{ByteLen, GuestVAddr, WriterId};

use crate::coherence::{GuestAddressTranslator, ProducerLander};
use crate::error::HostMemoryError;
use crate::exclusive::EXCLUSIVE_GRANULE_BYTES;
use crate::host_memory::{HostMemory, HostMemoryAccessGuard};
use crate::page_windows::PageWindows;

const DC_ZVA_MASK: u64 = !63_u64;

/// Maximum queued per-VA instruction-cache invalidation operations before promoting to a full
/// instruction-cache clear (`[D3]`).
pub const ICACHE_OP_QUEUE_CAP: usize = 4096;

/// Pending instruction-cache invalidation recorded by [`HostCpuMemoryAdapter::instruction_cache_op`]
/// for consumption by the JIT core via [`HostCpuMemoryAdapter::drain_icache_ops`] (`[D3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PendingIcacheOp {
    /// `IC IVAU` aligned down to a 64-byte cache line (`[start, start + len)`).
    Range {
        /// 64-byte-aligned starting guest virtual address.
        start: GuestVAddr,
        /// Cache-line length in bytes (`64`).
        len: ByteLen,
    },
    /// `IC IALLU` / `IC IALLUIS` or bounded-queue overflow promotion requiring a full cache clear.
    InvalidateAll,
}

const fn map_access_err(
    err: GuestAccessError,
    fallback_addr: GuestVAddr,
    fallback_size: ByteLen,
    access: MemoryAccessKind,
) -> CpuMemoryFault {
    match err {
        GuestAccessError::Unmapped { addr, len }
        | GuestAccessError::AddressOverflow { addr, len } => CpuMemoryFault {
            addr,
            size: len,
            access,
            kind: MemoryFaultKind::Unmapped,
        },
        GuestAccessError::PermissionDenied { addr, len } => CpuMemoryFault {
            addr,
            size: len,
            access,
            kind: MemoryFaultKind::PermissionDenied,
        },
        GuestAccessError::Alignment { addr, .. } => CpuMemoryFault {
            addr,
            size: fallback_size,
            access,
            kind: MemoryFaultKind::Alignment,
        },
        GuestAccessError::CoherenceFault { addr, len, .. } => CpuMemoryFault {
            addr,
            size: len,
            access,
            kind: MemoryFaultKind::HostArenaFault,
        },
        GuestAccessError::BufferLengthMismatch { .. } => CpuMemoryFault {
            addr: fallback_addr,
            size: fallback_size,
            access,
            kind: MemoryFaultKind::HostArenaFault,
        },
    }
}

/// Per-core [`CpuEnv`] adapter backed by [`HostMemory`] and [`crate::PhysicalExclusiveMonitor`].
pub struct HostCpuMemoryAdapter<'a, T, L> {
    guard: HostMemoryAccessGuard<'a, T, L>,
    core_id: u32,
    ticks_remaining: u64,
    ticks_executed: u64,
    cntpct_el0: u64,
    cntfrq_el0: u32,
    icache_invalidations: u64,
    pending_icache_ops: Vec<PendingIcacheOp>,
    needs_full_icache_clear: bool,
    windows: PageWindows,
}

impl<'a, T, L> HostCpuMemoryAdapter<'a, T, L> {
    /// Opens an exclusive SPSC [`HostMemoryAccessGuard`] for `WriterId::CpuCore(core_id)` and
    /// wraps it as a [`CpuEnv`] adapter.
    pub fn new(
        host: &'a HostMemory<T, L>,
        core_id: u8,
        ticks_remaining: u64,
        cntfrq_el0: u32,
    ) -> Result<Self, HostMemoryError> {
        let guard = host.open_producer_view(WriterId::CpuCore(core_id))?;
        Ok(Self {
            guard,
            core_id: u32::from(core_id),
            ticks_remaining,
            ticks_executed: 0,
            cntpct_el0: 0,
            cntfrq_el0,
            icache_invalidations: 0,
            pending_icache_ops: Vec::new(),
            needs_full_icache_clear: false,
            windows: PageWindows::new(),
        })
    }

    /// Returns the virtual CPU core identifier owning this adapter.
    #[must_use]
    pub const fn core_id(&self) -> u32 {
        self.core_id
    }

    /// How many reads of this core went without the coherence gate.
    #[must_use]
    pub const fn open_reads(&self) -> u64 {
        self.windows.open_reads()
    }

    /// Updates the remaining deterministic tick budget and resets the un-saturated executed-tick
    /// accumulator (`[B3]`).
    pub const fn set_ticks_remaining(&mut self, ticks: u64) {
        self.ticks_remaining = ticks;
        self.ticks_executed = 0;
    }

    /// Returns the exact un-saturated number of ticks reported via [`CpuEnv::add_ticks`] since the
    /// last [`Self::set_ticks_remaining`] call (`[B3]`).
    #[must_use]
    pub const fn ticks_executed(&self) -> u64 {
        self.ticks_executed
    }

    /// Updates the virtual generic timer counter (`CNTPCT_EL0`).
    pub const fn set_cntpct_el0(&mut self, cntpct: u64) {
        self.cntpct_el0 = cntpct;
    }

    /// Returns the number of `IC *` invalidation calls observed by this adapter.
    #[must_use]
    pub const fn icache_invalidations(&self) -> u64 {
        self.icache_invalidations
    }

    /// Drains all pending instruction-cache invalidation operations into `out` and resets the
    /// adapter's pending state (`[D3]`).
    ///
    /// Returns `true` when a full instruction-cache clear is required (either from `IC IALLU` /
    /// `IC IALLUIS` or from promoting a full 64-entry range queue without silent drops).
    pub fn drain_icache_ops(&mut self, out: &mut Vec<PendingIcacheOp>) -> bool {
        out.clear();
        out.append(&mut self.pending_icache_ops);
        let full_clear = self.needs_full_icache_clear;
        self.needs_full_icache_clear = false;
        full_clear
    }

    fn promote_to_full_icache_clear(&mut self) {
        if !self.needs_full_icache_clear {
            self.pending_icache_ops.clear();
            self.pending_icache_ops.push(PendingIcacheOp::InvalidateAll);
            self.needs_full_icache_clear = true;
        }
    }

    /// Returns a shared reference to the underlying [`HostMemoryAccessGuard`].
    #[must_use]
    pub const fn guard(&self) -> &HostMemoryAccessGuard<'a, T, L> {
        &self.guard
    }

    /// Returns a mutable reference to the underlying [`HostMemoryAccessGuard`].
    #[must_use]
    pub const fn guard_mut(&mut self) -> &mut HostMemoryAccessGuard<'a, T, L> {
        &mut self.guard
    }
}

impl<T: GuestAddressTranslator, L: ProducerLander> HostCpuMemoryAdapter<'_, T, L> {
    fn read_fixed<const N: usize>(&mut self, addr: GuestVAddr) -> Result<[u8; N], CpuMemoryFault> {
        let host = self.guard.host();
        if let Some(bytes) = host.read_open_page(addr, MemoryAccessKind::Read, &mut self.windows) {
            return Ok(bytes);
        }
        let mut buf = [0_u8; N];
        let size = ByteLen::new(u64::try_from(N).unwrap_or(u64::MAX));
        let cause = self
            .guard
            .host()
            .classify_fastmem_callback(addr, size, false);
        if let Err(err) = self.guard.read_bytes(addr, &mut buf) {
            return self.settle(err, addr, size, MemoryAccessKind::Read, [0; N]);
        }
        if let Some(cause) = cause {
            self.guard.host().record_fastmem_callback(cause);
        }
        Ok(buf)
    }

    fn write_fixed<const N: usize>(
        &mut self,
        addr: GuestVAddr,
        bytes: [u8; N],
    ) -> Result<(), CpuMemoryFault> {
        let size = ByteLen::new(u64::try_from(N).unwrap_or(u64::MAX));
        let cause = self
            .guard
            .host()
            .classify_fastmem_callback(addr, size, true);
        let writer = self.guard.writer();
        if let Err(err) = self.guard.write_bytes(addr, writer, &bytes) {
            return self.settle(err, addr, size, MemoryAccessKind::Write, ());
        }
        if let Some(cause) = cause {
            self.guard.host().record_fastmem_callback(cause);
        }
        Ok(())
    }

    fn read_exclusive_fixed<const N: usize>(
        &mut self,
        addr: GuestVAddr,
    ) -> Result<[u8; N], CpuMemoryFault> {
        let mut buf = [0_u8; N];
        let size = ByteLen::new(u64::try_from(N).unwrap_or(u64::MAX));
        let core_id = self.core_id;
        let read = self.guard.with_segment_scratch(|host, _writer, segs| {
            host.read_exclusive_with_scratch(core_id, addr, &mut buf, segs)
        });
        match read {
            Ok(()) => Ok(buf),
            Err(err) => self.settle(err, addr, size, MemoryAccessKind::Read, [0; N]),
        }
    }

    fn write_exclusive_fixed<const N: usize>(
        &mut self,
        addr: GuestVAddr,
        value: [u8; N],
        expected: [u8; N],
    ) -> Result<bool, CpuMemoryFault> {
        let size = ByteLen::new(u64::try_from(N).unwrap_or(u64::MAX));
        let core_id = self.core_id;
        self.guard
            .with_segment_scratch(|host, writer, segs| {
                host.write_exclusive_with_scratch(core_id, writer, addr, &value, &expected, segs)
            })
            // One that failed would have the game try again for ever.
            .or_else(|err| self.settle(err, addr, size, MemoryAccessKind::Write, true))
    }

    /// What the guest gets for an access that failed.
    fn settle<V>(
        &self,
        err: GuestAccessError,
        addr: GuestVAddr,
        size: ByteLen,
        access: MemoryAccessKind,
        instead: V,
    ) -> Result<V, CpuMemoryFault> {
        let fault = map_access_err(err, addr, size, access);
        self.guard.host().unmapped_accesses.settle(fault, instead)
    }
}

impl<T: GuestAddressTranslator, L: ProducerLander> CpuEnv for HostCpuMemoryAdapter<'_, T, L> {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let host = self.guard.host();
        let access = MemoryAccessKind::Execute;
        if addr.get().is_multiple_of(4)
            && let Some(bytes) = host.read_open_page(addr, access, &mut self.windows)
        {
            return Ok(u32::from_le_bytes(bytes));
        }
        let mut buf = [0_u8; 4];
        self.guard
            .with_segment_scratch(|host, _writer, segs| {
                host.read_code_with_scratch(addr, &mut buf, segs)
            })
            .map_err(|err| map_access_err(err, addr, ByteLen::new(4), MemoryAccessKind::Execute))?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        Ok(u8::from_le_bytes(self.read_fixed::<1>(addr)?))
    }

    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        Ok(u16::from_le_bytes(self.read_fixed::<2>(addr)?))
    }

    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        Ok(u32::from_le_bytes(self.read_fixed::<4>(addr)?))
    }

    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        Ok(u64::from_le_bytes(self.read_fixed::<8>(addr)?))
    }

    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        Ok(u128::from_le_bytes(self.read_fixed::<16>(addr)?))
    }

    fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
        self.write_fixed(addr, value.to_le_bytes())
    }

    fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
        self.write_fixed(addr, value.to_le_bytes())
    }

    fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
        self.write_fixed(addr, value.to_le_bytes())
    }

    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
        self.write_fixed(addr, value.to_le_bytes())
    }

    fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
        self.write_fixed(addr, value.to_le_bytes())
    }

    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        Ok(u8::from_le_bytes(self.read_exclusive_fixed::<1>(addr)?))
    }

    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        Ok(u16::from_le_bytes(self.read_exclusive_fixed::<2>(addr)?))
    }

    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        Ok(u32::from_le_bytes(self.read_exclusive_fixed::<4>(addr)?))
    }

    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        Ok(u64::from_le_bytes(self.read_exclusive_fixed::<8>(addr)?))
    }

    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        Ok(u128::from_le_bytes(self.read_exclusive_fixed::<16>(addr)?))
    }

    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        value: u8,
        expected: u8,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_fixed(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        value: u16,
        expected: u16,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_fixed(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        value: u32,
        expected: u32,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_fixed(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        value: u64,
        expected: u64,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_fixed(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        value: u128,
        expected: u128,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_fixed(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn clear_exclusive(&mut self) {
        self.guard.host().clear_exclusive(self.core_id);
    }

    fn data_cache_op(&mut self, op: DataCacheOp, addr: GuestVAddr) -> Result<(), CpuMemoryFault> {
        if op == DataCacheOp::ZeroByVa {
            let aligned = GuestVAddr::new(addr.get() & DC_ZVA_MASK);
            let len = ByteLen::new(EXCLUSIVE_GRANULE_BYTES);
            let writer = self.guard.writer();
            if let Err(err) = self.guard.zero_range(aligned, len, writer) {
                return self.settle(err, aligned, len, MemoryAccessKind::Write, ());
            }
        }
        Ok(())
    }

    fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
        self.icache_invalidations = self.icache_invalidations.saturating_add(1);
        match op {
            InstructionCacheOp::InvalidateByVaToPoU => {
                if self.needs_full_icache_clear {
                    return;
                }
                if self.pending_icache_ops.len() >= ICACHE_OP_QUEUE_CAP {
                    self.promote_to_full_icache_clear();
                } else {
                    let start = GuestVAddr::new(addr.get() & DC_ZVA_MASK);
                    self.pending_icache_ops.push(PendingIcacheOp::Range {
                        start,
                        len: ByteLen::new(EXCLUSIVE_GRANULE_BYTES),
                    });
                }
            }
            InstructionCacheOp::InvalidateAllToPoU
            | InstructionCacheOp::InvalidateAllToPoUInnerShareable => {
                self.promote_to_full_icache_clear();
            }
        }
    }

    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_executed = self.ticks_executed.saturating_add(ticks);
        self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
    }

    fn ticks_remaining(&self) -> u64 {
        self.ticks_remaining
    }

    fn cntpct_el0(&self) -> u64 {
        self.cntpct_el0
    }

    fn cntfrq_el0(&self) -> u32 {
        self.cntfrq_el0
    }
}

impl<T: fmt::Debug, L: fmt::Debug> fmt::Debug for HostCpuMemoryAdapter<'_, T, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostCpuMemoryAdapter")
            .field("core_id", &self.core_id)
            .field("ticks_remaining", &self.ticks_remaining)
            .field("ticks_executed", &self.ticks_executed)
            .field("cntpct_el0", &self.cntpct_el0)
            .field("cntfrq_el0", &self.cntfrq_el0)
            .field("icache_invalidations", &self.icache_invalidations)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use viberden_memory_model::{PageRewatchConfig, ReadTrapMode};
    use viberden_types::cpu::CpuEnv;
    use viberden_types::{ByteLen, GUEST_PAGE_SIZE, HostPageSize, WriterId};

    use super::HostCpuMemoryAdapter;
    use crate::{FlatGuestMap, HostMemory, HostMemoryConfig, NoopProducerLander};

    #[test]
    fn ticks_executed_tracks_unsaturated_add_ticks_and_resets_on_set_ticks_remaining() {
        let config = HostMemoryConfig {
            dram_bytes: ByteLen::new(GUEST_PAGE_SIZE),
            host_page_size: HostPageSize::new(GUEST_PAGE_SIZE).unwrap(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let host = HostMemory::new(config, FlatGuestMap::default(), NoopProducerLander).unwrap();
        host.register_writer(WriterId::CpuCore(0)).unwrap();
        let mut adapter = HostCpuMemoryAdapter::new(&host, 0, 0, 19_200_000).unwrap();

        assert_eq!(adapter.ticks_executed(), 0);
        assert_eq!(adapter.ticks_remaining(), 0);

        adapter.set_ticks_remaining(2);
        adapter.add_ticks(5);
        assert_eq!(adapter.ticks_remaining(), 0);
        assert_eq!(adapter.ticks_executed(), 5);

        adapter.set_ticks_remaining(10);
        assert_eq!(adapter.ticks_remaining(), 10);
        assert_eq!(adapter.ticks_executed(), 0);
    }
}
