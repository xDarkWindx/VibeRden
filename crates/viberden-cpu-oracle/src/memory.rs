//! Deterministic 4 KiB paged guest memory and [`CpuEnv`] implementation for differential
//! CPU verification (`viberden-cpu-oracle`).

use std::collections::{BTreeMap, BTreeSet};

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    CpuEnv, CpuMemoryFault, DataCacheOp, InstructionCacheOp, MemoryAccessKind, MemoryFaultKind,
};

/// Guest page size in bytes (4 KiB).
pub const ORACLE_PAGE_SIZE: usize = 4096;
/// Mask to align a guest virtual address down to its 4 KiB page base.
const PAGE_MASK: u64 = !0xFFF;
/// Mask to extract the byte offset within a 4 KiB page.
const PAGE_OFFSET_MASK: u64 = 0xFFF;
/// Physical exclusive monitor granule size in bytes (64 B, AArch64 `ERG`).
pub const EXCLUSIVE_GRANULE_BYTES: u64 = 64;
/// Mask to align a guest virtual address down to its 64-byte exclusive / `DC ZVA` granule.
const GRANULE_MASK: u64 = !63;
/// Default Switch 1 `CNTFRQ_EL0` frequency in Hz (`19.2 MHz`).
pub const DEFAULT_CNTFRQ_HZ: u32 = 19_200_000;

/// Read/write/execute permission bits for a 4 KiB [`OracleMemory`] page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PagePerms {
    /// Page allows data loads.
    pub read: bool,
    /// Page allows data stores and `DC ZVA`.
    pub write: bool,
    /// Page allows instruction fetches (`read_code`).
    pub exec: bool,
}

impl PagePerms {
    /// Read-only data page (`R--`).
    pub const RO: Self = Self {
        read: true,
        write: false,
        exec: false,
    };
    /// Read/write data page (`RW-`).
    pub const RW: Self = Self {
        read: true,
        write: true,
        exec: false,
    };
    /// Read/execute code page (`R-X`).
    pub const RX: Self = Self {
        read: true,
        write: false,
        exec: true,
    };
    /// Read/write/execute page (`RWX`, for self-modifying code tests).
    pub const RWX: Self = Self {
        read: true,
        write: true,
        exec: true,
    };
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OraclePage {
    perms: PagePerms,
    data: Vec<u8>,
}

impl OraclePage {
    fn new(perms: PagePerms) -> Self {
        Self {
            perms,
            data: vec![0_u8; ORACLE_PAGE_SIZE],
        }
    }
}

/// Deterministic 4 KiB paged guest memory image with R/W/X permissions and byte-level write log.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct OracleMemory {
    pages: BTreeMap<u64, OraclePage>,
    written_bytes: BTreeMap<u64, u8>,
    step_written_bytes: BTreeMap<u64, u8>,
}

impl OracleMemory {
    /// Creates an empty guest address space with no mapped pages.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps a zero-initialized 4 KiB page containing `page_base` with `perms`.
    pub fn map_page(&mut self, page_base: GuestVAddr, perms: PagePerms) {
        let aligned = page_base.get() & PAGE_MASK;
        self.pages.insert(aligned, OraclePage::new(perms));
    }

    /// Updates permissions on an existing 4 KiB page, returning `true` if the page was mapped.
    pub fn set_page_perms(&mut self, page_base: GuestVAddr, perms: PagePerms) -> bool {
        let aligned = page_base.get() & PAGE_MASK;
        if let Some(page) = self.pages.get_mut(&aligned) {
            page.perms = perms;
            true
        } else {
            false
        }
    }

    /// Unmaps the 4 KiB page containing `page_base`, returning `true` if it existed.
    pub fn unmap_page(&mut self, page_base: GuestVAddr) -> bool {
        let aligned = page_base.get() & PAGE_MASK;
        self.pages.remove(&aligned).is_some()
    }

    /// Loads raw bytes directly into mapped pages without recording them in the guest write log.
    ///
    /// Fails with [`CpuMemoryFault`] (`Unmapped`) if any target byte lies in an unmapped page.
    pub fn load_bytes(&mut self, addr: GuestVAddr, bytes: &[u8]) -> Result<(), CpuMemoryFault> {
        let len = bytes.len() as u64;
        for (idx, _) in bytes.iter().enumerate() {
            let va = addr.get().wrapping_add(idx as u64);
            if !self.pages.contains_key(&(va & PAGE_MASK)) {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(len),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::Unmapped,
                });
            }
        }
        for (idx, &byte) in bytes.iter().enumerate() {
            let va = addr.get().wrapping_add(idx as u64);
            let off = usize::try_from(va & PAGE_OFFSET_MASK).unwrap_or(0);
            if let Some(page) = self.pages.get_mut(&(va & PAGE_MASK))
                && let Some(slot) = page.data.get_mut(off)
            {
                *slot = byte;
            }
        }
        Ok(())
    }

    /// Loads little-endian 32-bit AArch64 instructions directly into mapped pages without
    /// recording them in the guest write log.
    pub fn load_insns(&mut self, addr: GuestVAddr, insns: &[u32]) -> Result<(), CpuMemoryFault> {
        let mut bytes = Vec::with_capacity(insns.len().saturating_mul(4));
        for &word in insns {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        self.load_bytes(addr, &bytes)
    }

    /// Reads a raw byte from mapped memory regardless of permissions (for oracle inspection).
    #[must_use]
    pub fn peek_byte(&self, addr: GuestVAddr) -> Option<u8> {
        let page = self.pages.get(&(addr.get() & PAGE_MASK))?;
        let off = usize::try_from(addr.get() & PAGE_OFFSET_MASK).ok()?;
        page.data.get(off).copied()
    }

    /// Returns the map of guest virtual addresses written during execution to their final values.
    #[must_use]
    pub const fn written_bytes(&self) -> &BTreeMap<u64, u8> {
        &self.written_bytes
    }

    /// Returns the map of guest virtual addresses written during the current step or run slice.
    #[must_use]
    pub const fn step_written_bytes(&self) -> &BTreeMap<u64, u8> {
        &self.step_written_bytes
    }

    /// Returns the sorted set of 4 KiB page base addresses dirtied during execution.
    #[must_use]
    pub fn written_pages(&self) -> BTreeSet<u64> {
        self.written_bytes
            .keys()
            .map(|&va| va & PAGE_MASK)
            .collect()
    }

    /// Clears only the per-step write log, preserving the cumulative `written_bytes` history.
    pub fn clear_step_write_log(&mut self) {
        self.step_written_bytes.clear();
    }

    /// Clears both cumulative and per-step guest write logs without altering page contents.
    pub fn clear_write_log(&mut self) {
        self.written_bytes.clear();
        self.step_written_bytes.clear();
    }

    fn read_checked<const N: usize>(
        &self,
        addr: GuestVAddr,
        access: MemoryAccessKind,
    ) -> Result<[u8; N], CpuMemoryFault> {
        let mut out = [0_u8; N];
        for (idx, slot) in out.iter_mut().enumerate() {
            let va = addr.get().wrapping_add(idx as u64);
            let Some(page) = self.pages.get(&(va & PAGE_MASK)) else {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(N as u64),
                    access,
                    kind: MemoryFaultKind::Unmapped,
                });
            };
            let allowed = match access {
                MemoryAccessKind::Execute => page.perms.exec,
                MemoryAccessKind::Read => page.perms.read,
                MemoryAccessKind::Write => page.perms.write,
            };
            if !allowed {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(N as u64),
                    access,
                    kind: MemoryFaultKind::PermissionDenied,
                });
            }
            let off = usize::try_from(va & PAGE_OFFSET_MASK).unwrap_or(0);
            *slot = page.data.get(off).copied().unwrap_or(0);
        }
        Ok(out)
    }

    fn write_checked(&mut self, addr: GuestVAddr, bytes: &[u8]) -> Result<(), CpuMemoryFault> {
        let len = bytes.len() as u64;
        // Validate every byte first so faults are strictly atomic (zero partial writes).
        for (idx, _) in bytes.iter().enumerate() {
            let va = addr.get().wrapping_add(idx as u64);
            let Some(page) = self.pages.get(&(va & PAGE_MASK)) else {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(len),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::Unmapped,
                });
            };
            if !page.perms.write {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(len),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                });
            }
        }
        for (idx, &byte) in bytes.iter().enumerate() {
            let va = addr.get().wrapping_add(idx as u64);
            let off = usize::try_from(va & PAGE_OFFSET_MASK).unwrap_or(0);
            if let Some(page) = self.pages.get_mut(&(va & PAGE_MASK))
                && let Some(slot) = page.data.get_mut(off)
            {
                *slot = byte;
            }
            self.written_bytes.insert(va, byte);
            self.step_written_bytes.insert(va, byte);
        }
        Ok(())
    }
}

/// Deterministic [`CpuEnv`] backed by [`OracleMemory`], a 64-byte physical exclusive monitor,
/// and a drainable `IC *` queue.
#[derive(Debug, Clone)]
pub struct OracleEnv {
    memory: OracleMemory,
    ticks_remaining: u64,
    ticks_added: u64,
    cntpct_el0: u64,
    cntfrq_el0: u32,
    exclusive_granule: Option<u64>,
    ic_ops: Vec<(InstructionCacheOp, GuestVAddr)>,
    ic_op_count: u64,
}

impl OracleEnv {
    /// Creates a new [`OracleEnv`] over `memory` with the given tick budget.
    #[must_use]
    pub const fn new(memory: OracleMemory, ticks_remaining: u64) -> Self {
        Self {
            memory,
            ticks_remaining,
            ticks_added: 0,
            cntpct_el0: 0,
            cntfrq_el0: DEFAULT_CNTFRQ_HZ,
            exclusive_granule: None,
            ic_ops: Vec::new(),
            ic_op_count: 0,
        }
    }

    /// Returns a shared reference to the backing [`OracleMemory`].
    #[must_use]
    pub const fn memory(&self) -> &OracleMemory {
        &self.memory
    }

    /// Returns a mutable reference to the backing [`OracleMemory`].
    pub const fn memory_mut(&mut self) -> &mut OracleMemory {
        &mut self.memory
    }

    /// Sets the remaining tick budget for the next `run()` slice.
    pub const fn set_ticks_remaining(&mut self, ticks: u64) {
        self.ticks_remaining = ticks;
    }

    /// Returns the total ticks accumulated via [`CpuEnv::add_ticks`].
    #[must_use]
    pub const fn ticks_added(&self) -> u64 {
        self.ticks_added
    }

    /// Sets the deterministic `CNTPCT_EL0` counter value returned to the guest.
    pub const fn set_cntpct_el0(&mut self, value: u64) {
        self.cntpct_el0 = value;
    }

    /// Returns the currently armed 64-byte exclusive reservation granule, if any.
    #[must_use]
    pub const fn exclusive_granule(&self) -> Option<u64> {
        self.exclusive_granule
    }

    /// Returns the total number of `IC *` operations observed by this environment.
    #[must_use]
    pub const fn ic_op_count(&self) -> u64 {
        self.ic_op_count
    }

    /// Drains and returns all queued `(InstructionCacheOp, GuestVAddr)` notifications in order.
    pub fn drain_ic_ops(&mut self) -> Vec<(InstructionCacheOp, GuestVAddr)> {
        std::mem::take(&mut self.ic_ops)
    }

    fn check_exclusive_alignment(
        addr: GuestVAddr,
        size: u64,
        access: MemoryAccessKind,
    ) -> Result<(), CpuMemoryFault> {
        let align_mask = size.saturating_sub(1);
        if (addr.get() & align_mask) != 0 {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(size),
                access,
                kind: MemoryFaultKind::Alignment,
            });
        }
        Ok(())
    }

    fn invalidate_overlapping_exclusive(&mut self, addr: GuestVAddr, len: u64) {
        let Some(reserved) = self.exclusive_granule else {
            return;
        };
        if len == 0 {
            return;
        }
        let first_granule = addr.get() & GRANULE_MASK;
        let last_va = addr.get().wrapping_add(len.saturating_sub(1));
        let last_granule = last_va & GRANULE_MASK;
        if reserved == first_granule || reserved == last_granule {
            self.exclusive_granule = None;
        }
    }

    fn write_bytes_and_invalidate(
        &mut self,
        addr: GuestVAddr,
        bytes: &[u8],
    ) -> Result<(), CpuMemoryFault> {
        self.memory.write_checked(addr, bytes)?;
        self.invalidate_overlapping_exclusive(addr, bytes.len() as u64);
        Ok(())
    }

    fn read_exclusive_bytes<const N: usize>(
        &mut self,
        addr: GuestVAddr,
    ) -> Result<[u8; N], CpuMemoryFault> {
        Self::check_exclusive_alignment(addr, N as u64, MemoryAccessKind::Read)?;
        let bytes = self
            .memory
            .read_checked::<N>(addr, MemoryAccessKind::Read)?;
        self.exclusive_granule = Some(addr.get() & GRANULE_MASK);
        Ok(bytes)
    }

    fn write_exclusive_bytes<const N: usize>(
        &mut self,
        addr: GuestVAddr,
        value: [u8; N],
        expected: [u8; N],
    ) -> Result<bool, CpuMemoryFault> {
        Self::check_exclusive_alignment(addr, N as u64, MemoryAccessKind::Write)?;
        let reserved = self.exclusive_granule.take();
        if reserved != Some(addr.get() & GRANULE_MASK) {
            return Ok(false);
        }
        let current = self
            .memory
            .read_checked::<N>(addr, MemoryAccessKind::Read)?;
        if current != expected {
            return Ok(false);
        }
        self.memory.write_checked(addr, &value)?;
        Ok(true)
    }
}

impl CpuEnv for OracleEnv {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        if (addr.get() & 3) != 0 {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Alignment,
            });
        }
        let bytes = self
            .memory
            .read_checked::<4>(addr, MemoryAccessKind::Execute)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        Ok(self
            .memory
            .read_checked::<1>(addr, MemoryAccessKind::Read)?[0])
    }

    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        Ok(u16::from_le_bytes(
            self.memory
                .read_checked::<2>(addr, MemoryAccessKind::Read)?,
        ))
    }

    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        Ok(u32::from_le_bytes(
            self.memory
                .read_checked::<4>(addr, MemoryAccessKind::Read)?,
        ))
    }

    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        Ok(u64::from_le_bytes(
            self.memory
                .read_checked::<8>(addr, MemoryAccessKind::Read)?,
        ))
    }

    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        Ok(u128::from_le_bytes(
            self.memory
                .read_checked::<16>(addr, MemoryAccessKind::Read)?,
        ))
    }

    fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
        self.write_bytes_and_invalidate(addr, &[value])
    }

    fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
        self.write_bytes_and_invalidate(addr, &value.to_le_bytes())
    }

    fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
        self.write_bytes_and_invalidate(addr, &value.to_le_bytes())
    }

    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
        self.write_bytes_and_invalidate(addr, &value.to_le_bytes())
    }

    fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
        self.write_bytes_and_invalidate(addr, &value.to_le_bytes())
    }

    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        Ok(self.read_exclusive_bytes::<1>(addr)?[0])
    }

    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        Ok(u16::from_le_bytes(self.read_exclusive_bytes::<2>(addr)?))
    }

    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        Ok(u32::from_le_bytes(self.read_exclusive_bytes::<4>(addr)?))
    }

    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        Ok(u64::from_le_bytes(self.read_exclusive_bytes::<8>(addr)?))
    }

    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        Ok(u128::from_le_bytes(self.read_exclusive_bytes::<16>(addr)?))
    }

    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        value: u8,
        expected: u8,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_bytes(addr, [value], [expected])
    }

    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        value: u16,
        expected: u16,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        value: u32,
        expected: u32,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        value: u64,
        expected: u64,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        value: u128,
        expected: u128,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
    }

    fn clear_exclusive(&mut self) {
        self.exclusive_granule = None;
    }

    fn data_cache_op(&mut self, op: DataCacheOp, addr: GuestVAddr) -> Result<(), CpuMemoryFault> {
        if op == DataCacheOp::ZeroByVa {
            let aligned = GuestVAddr::new(addr.get() & GRANULE_MASK);
            self.write_bytes_and_invalidate(aligned, &[0_u8; 64])?;
        }
        Ok(())
    }

    fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
        self.ic_op_count = self.ic_op_count.saturating_add(1);
        self.ic_ops.push((op, addr));
    }

    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_added = self.ticks_added.saturating_add(ticks);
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
