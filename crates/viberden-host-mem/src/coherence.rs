//! Coherence gate, configuration, counters, and boundary traits for `viberden-host-mem`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockWriteGuard, TryLockError};

use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_memory_model::{
    CoherenceFaultKind, CpuWriteLogBank, DecisionReason, GuestAccessError, MappingEpochClock,
    PageLedger, PageRewatchConfig, ProducerOwner, ReadTrapMode,
};
use viberden_types::{
    ByteLen, FrameId, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr, GuestVAddr,
    HostPageSize, MappingEpoch, PageIndex, WorkSeq, WriterId,
};

use crate::error::HostMemoryError;
use crate::prepare::PreparedMemory;
use crate::scratch::ProducerScratchPool;

/// Session-scoped configuration for [`crate::HostMemory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemoryConfig {
    /// Total physical guest DRAM size in bytes (multiple of 4 KiB).
    pub dram_bytes: ByteLen,
    /// Probed or configured host page alignment.
    pub host_page_size: HostPageSize,
    /// `PageLedger` rewatch policy (`Always` in `exact` mode).
    pub rewatch: PageRewatchConfig,
    /// Active `read_trap` policy mode.
    pub read_trap_mode: ReadTrapMode,
    /// Maximum concurrent writers in `CpuWriteLogBank` and `ProducerScratchPool`.
    pub write_log_max_writers: usize,
    /// Per-writer FIFO capacity in `CpuWriteLogBank`.
    pub write_log_capacity_per_writer: usize,
    /// Closed upper bound on `land-first` / remap revalidation retries per access.
    pub max_land_revalidation_retries: u32,
}

impl HostMemoryConfig {
    /// Derives configuration from `(facts, layout)`, failing closed on unsupported pairs.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit constructor mirroring all HostMemoryConfig fields without defaults."
    )]
    pub fn for_platform(
        facts: PlatformFacts,
        layout: DramLayout,
        host_page_size: HostPageSize,
        rewatch: PageRewatchConfig,
        read_trap_mode: ReadTrapMode,
        write_log_max_writers: usize,
        write_log_capacity_per_writer: usize,
        max_land_revalidation_retries: u32,
    ) -> Result<Self, HostMemoryError> {
        if facts.application_memory_bytes(layout).is_none() {
            return Err(HostMemoryError::UnsupportedPlatformLayout {
                platform: facts.platform,
                layout,
            });
        }
        Ok(Self {
            dram_bytes: layout.total_bytes(),
            host_page_size,
            rewatch,
            read_trap_mode,
            write_log_max_writers,
            write_log_capacity_per_writer,
            max_land_revalidation_retries,
        })
    }
}

/// Observable counters maintained by [`crate::HostMemory`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostMemoryCounters {
    /// Operations rejected because `AdmissionState` was `Closing` or `Drained`.
    pub shutdown_rejected_ops: u64,
    /// Number of `try_arm_ro_and_snapshot_physical_pages` calls that skipped arming because a
    /// covered page still had a live GPU producer (no landing from inside a lander callback).
    pub arm_ro_deferred_live_producer: u64,
    /// Operations aborted because `SessionCoherenceGate` mutex was poisoned.
    pub gate_poison_errors: u64,
    /// Number of `land-first` waits executed outside `SessionCoherenceGate`.
    pub land_first_retries: u64,
    /// Accesses that kept the GPU's commands away because their page was taken again after it landed.
    pub producers_kept_away: u64,
    /// Batches of inline GPU writes that went without the gate, and those that took it.
    pub ungated_inline_write_batches: u64,
    pub gated_inline_write_batches: u64,
    /// Reads of the translator, the interpreter and the fallbacks of native code that went without
    /// the gate (told in steps of some thousands per core), and those that took it.
    pub open_cpu_reads: u64,
    pub gated_cpu_reads: u64,
    /// Pages that stayed closed after a landing, and those that a read of the CPU opened later.
    pub pages_left_closed: u64,
    pub pages_opened_for_cpu: u64,
    /// Number of access retries triggered by a mid-operation `MappingEpoch` change.
    pub remap_revalidations: u64,
    /// Number of writes rejected in Phase 1 because `CpuWriteLogBank` lacked `K` free slots.
    pub write_log_full_rejections: u64,
    /// Number of accesses aborted after hitting `max_land_revalidation_retries`.
    pub max_revalidation_retries_exceeded: u64,
    /// Number of sporadic `GuestPtr` transfers (`T::SIZE > 64`) that allocated a heap buffer.
    pub oversized_pod_heap_allocs: u64,
    /// Number of host-page protection transitions applied to the attached [`crate::FastmemArena`].
    pub fastmem_protection_updates: u64,
    /// Number of OS virtual-memory failures observed during protection-mirror VA updates (`[B2]`).
    pub fastmem_vm_failures: u64,
    /// Number of failed OS virtual-memory rollback operations after a protection-mirror failure (`[D29]`).
    pub fastmem_rollback_failures: u64,
    /// Number of failed protection-mirror disarm operations during `drain_and_close` (`[D29]`).
    pub fastmem_drain_failures: u64,
    /// Number of shared-physical fastmem placeholder splits performed during view unmap.
    pub fastmem_splits: u64,
    /// Number of CPU fallback accesses to fastmem-unmapped guest virtual granules. As the two
    /// below, without the reads that needed no gate (`open_cpu_reads`).
    pub fastmem_cb_unmapped: u64,
    /// Number of CPU fallback accesses to fastmem-mapped pages restricted by OS protection.
    pub fastmem_cb_protected: u64,
    /// Number of CPU fallback accesses to fastmem-mapped, access-permitting pages.
    pub fastmem_cb_marked: u64,
    /// Guest memory given its host pages ahead of the first touch.
    pub prepared: PreparedMemory,
}

/// Virtual-address range protection update synchronized with [`crate::FastmemArena`] (`D21`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VaProtectionUpdate {
    /// 4 KiB-aligned guest virtual start address.
    pub va_start: GuestVAddr,
    /// Non-zero 4 KiB-aligned byte length.
    pub len: ByteLen,
    /// Target guest page permissions (`None` = unmap, `Some(perms)` = map/reprotect).
    pub perms: Option<GuestPagePerms>,
}

/// Virtual-address backing update carrying physical mapping + permissions for shared-physical
/// [`crate::FastmemArena`] synchronization (`Wave 5B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VaBackingUpdate {
    /// 4 KiB-aligned guest virtual start address.
    pub va_start: GuestVAddr,
    /// Non-zero 4 KiB-aligned byte length.
    pub len: ByteLen,
    /// Target physical mapping (`None` = unmap, `Some((paddr, perms))` = map/reprotect).
    pub mapping: Option<(GuestPAddr, GuestPagePerms)>,
}

/// Guest virtual page access permissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GuestPagePerms {
    /// Page is readable by guest data accesses.
    pub read: bool,
    /// Page is writable by guest data accesses.
    pub write: bool,
    /// Page is executable by guest instruction fetches.
    pub execute: bool,
}

impl GuestPagePerms {
    /// Read + write data page.
    pub const READ_WRITE: Self = Self {
        read: true,
        write: true,
        execute: false,
    };
    /// Read-only data page.
    pub const READ_ONLY: Self = Self {
        read: true,
        write: false,
        execute: false,
    };
    /// Read + execute code page.
    pub const READ_EXECUTE: Self = Self {
        read: true,
        write: false,
        execute: true,
    };
    /// Mapped page with no guest access permissions (`None`).
    pub const NONE: Self = Self {
        read: false,
        write: false,
        execute: false,
    };
}

/// Contiguous physical segment yielded by [`GuestAddressTranslator::translate_range`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GuestMappedSegment {
    /// Starting guest physical address of this segment.
    pub paddr: GuestPAddr,
    /// Non-zero byte length of this segment.
    pub len: ByteLen,
    /// Guest virtual permissions covering this segment.
    pub perms: GuestPagePerms,
}

/// Full translation snapshot for a guest virtual range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestTranslation {
    /// Mapping epoch observed during translation.
    pub epoch: MappingEpoch,
    /// Ordered physical segments covering the requested virtual range.
    pub segments: Vec<GuestMappedSegment>,
}

/// Static-dispatch guest VA -> PA translator (leaf lock; never acquires `SessionCoherenceGate`).
pub trait GuestAddressTranslator {
    /// Returns the current monotonic [`MappingEpoch`].
    fn current_mapping_epoch(&self) -> MappingEpoch;

    /// Appends ordered physical segments covering `[addr, addr + len)` into `out_segments`
    /// (clearing it first) and returns the observed [`MappingEpoch`].
    fn translate_range(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        out_segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<MappingEpoch, GuestAccessError>;
}

pub(crate) const fn has_mapping_epoch_headroom(current: MappingEpoch) -> bool {
    current.get() < u64::MAX
}

/// Validated, lock-holding handle returned by [`FlatGuestMap::prepare_map_pages`].
///
/// Mutates zero state until [`Self::commit`] is called; dropping releases the write lock cleanly.
#[derive(Debug)]
pub struct PreparedFlatMap<'a> {
    table: RwLockWriteGuard<'a, BTreeMap<u64, (GuestPAddr, GuestPagePerms)>>,
    epoch: &'a MappingEpochClock,
    start_vpage: u64,
    paddr: GuestPAddr,
    page_count: u64,
    perms: GuestPagePerms,
}

impl PreparedFlatMap<'_> {
    /// Applies the prepared page mapping and advances [`MappingEpoch`] infallibly.
    #[must_use]
    pub fn commit(mut self) -> MappingEpoch {
        for idx in 0..self.page_count {
            let offset = idx.saturating_mul(GUEST_PAGE_SIZE);
            let page_paddr = GuestPAddr::new(self.paddr.get().saturating_add(offset));
            let vpage = self.start_vpage.saturating_add(idx);
            let _ = self.table.insert(vpage, (page_paddr, self.perms));
        }
        self.epoch
            .advance()
            .unwrap_or_else(|_| self.epoch.current())
    }
}

/// Validated, lock-holding handle returned by [`FlatGuestMap::prepare_unmap_pages`].
///
/// Mutates zero state until [`Self::commit`] is called; dropping releases the write lock cleanly.
#[derive(Debug)]
pub struct PreparedFlatUnmap<'a> {
    table: RwLockWriteGuard<'a, BTreeMap<u64, (GuestPAddr, GuestPagePerms)>>,
    epoch: &'a MappingEpochClock,
    start_vpage: u64,
    page_count: u64,
}

impl PreparedFlatUnmap<'_> {
    /// Applies the prepared page unmapping and advances [`MappingEpoch`] infallibly.
    #[must_use]
    pub fn commit(mut self) -> MappingEpoch {
        for idx in 0..self.page_count {
            let vpage = self.start_vpage.saturating_add(idx);
            let _ = self.table.remove(&vpage);
        }
        self.epoch
            .advance()
            .unwrap_or_else(|_| self.epoch.current())
    }
}

/// Simple `RwLock`-backed 4 KiB page map for unit tests and pre-HOS integration (`[B9]`).
#[derive(Debug)]
pub struct FlatGuestMap {
    pages: RwLock<BTreeMap<u64, (GuestPAddr, GuestPagePerms)>>,
    epoch: MappingEpochClock,
}

impl Default for FlatGuestMap {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatGuestMap {
    /// Creates an empty [`FlatGuestMap`] with a fresh [`MappingEpochClock`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            pages: RwLock::new(BTreeMap::new()),
            epoch: MappingEpochClock::new(),
        }
    }

    /// Validates and locks the page table for mapping `page_count` contiguous 4 KiB pages
    /// starting at `(vaddr, paddr)` with `perms` (`[B8]`).
    pub fn prepare_map_pages(
        &self,
        vaddr: GuestVAddr,
        paddr: GuestPAddr,
        page_count: u64,
        perms: GuestPagePerms,
    ) -> Result<PreparedFlatMap<'_>, HostMemoryError> {
        if page_count == 0 {
            return Err(HostMemoryError::EmptyPhysicalRange);
        }
        if (vaddr.get() & GUEST_PAGE_MASK) != 0 || (paddr.get() & GUEST_PAGE_MASK) != 0 {
            return Err(HostMemoryError::MisalignedPhysicalRange {
                paddr,
                len: ByteLen::new(page_count.saturating_mul(GUEST_PAGE_SIZE)),
            });
        }
        let last_idx = page_count.saturating_sub(1);
        let last_offset = last_idx.checked_mul(GUEST_PAGE_SIZE).ok_or(
            HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            },
        )?;
        let last_offset_len = ByteLen::new(last_offset);
        if paddr.checked_add(last_offset_len).is_none()
            || vaddr.checked_add(last_offset_len).is_none()
        {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: last_offset_len,
            });
        }
        let table = self
            .pages
            .write()
            .map_err(|_| HostMemoryError::GatePoisoned)?;
        if !has_mapping_epoch_headroom(self.epoch.current()) {
            return Err(HostMemoryError::CoherenceFault(
                CoherenceFaultKind::LedgerError,
            ));
        }
        Ok(PreparedFlatMap {
            table,
            epoch: &self.epoch,
            start_vpage: vaddr.get() / GUEST_PAGE_SIZE,
            paddr,
            page_count,
            perms,
        })
    }

    /// Validates and locks the page table for unmapping `page_count` contiguous 4 KiB pages
    /// starting at `vaddr` (`[B8]`, `[D]`).
    pub fn prepare_unmap_pages(
        &self,
        vaddr: GuestVAddr,
        page_count: u64,
    ) -> Result<PreparedFlatUnmap<'_>, HostMemoryError> {
        if page_count == 0 {
            return Err(HostMemoryError::EmptyPhysicalRange);
        }
        if (vaddr.get() & GUEST_PAGE_MASK) != 0 {
            return Err(HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(vaddr.get()),
                len: ByteLen::new(page_count.saturating_mul(GUEST_PAGE_SIZE)),
            });
        }
        let last_idx = page_count.saturating_sub(1);
        let last_offset = last_idx.checked_mul(GUEST_PAGE_SIZE).ok_or(
            HostMemoryError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(vaddr.get()),
                len: ByteLen::new(u64::MAX),
            },
        )?;
        let last_offset_len = ByteLen::new(last_offset);
        if vaddr.checked_add(last_offset_len).is_none() {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(vaddr.get()),
                len: last_offset_len,
            });
        }
        let table = self
            .pages
            .write()
            .map_err(|_| HostMemoryError::GatePoisoned)?;
        if !has_mapping_epoch_headroom(self.epoch.current()) {
            return Err(HostMemoryError::CoherenceFault(
                CoherenceFaultKind::LedgerError,
            ));
        }
        Ok(PreparedFlatUnmap {
            table,
            epoch: &self.epoch,
            start_vpage: vaddr.get() / GUEST_PAGE_SIZE,
            page_count,
        })
    }

    /// Maps `page_count` contiguous 4 KiB pages starting at `(vaddr, paddr)` with `perms`,
    /// advancing only `MappingEpoch` (never zeroing RAM or advancing `ContentEpoch`, `[B9]`).
    pub fn map_pages(
        &self,
        vaddr: GuestVAddr,
        paddr: GuestPAddr,
        page_count: u64,
        perms: GuestPagePerms,
    ) -> Result<MappingEpoch, HostMemoryError> {
        Ok(self
            .prepare_map_pages(vaddr, paddr, page_count, perms)?
            .commit())
    }

    /// Unmaps `page_count` contiguous 4 KiB pages starting at `vaddr`, advancing only
    /// `MappingEpoch` (`[B9]`).
    pub fn unmap_pages(
        &self,
        vaddr: GuestVAddr,
        page_count: u64,
    ) -> Result<MappingEpoch, HostMemoryError> {
        Ok(self.prepare_unmap_pages(vaddr, page_count)?.commit())
    }
}

impl GuestAddressTranslator for FlatGuestMap {
    fn current_mapping_epoch(&self) -> MappingEpoch {
        self.epoch.current()
    }

    fn translate_range(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        out_segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<MappingEpoch, GuestAccessError> {
        out_segments.clear();
        if len.is_zero() {
            return Ok(self.epoch.current());
        }
        let Some(end_vaddr) = addr.checked_add(len) else {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        };
        let table = self
            .pages
            .read()
            .map_err(|_| GuestAccessError::CoherenceFault {
                addr,
                len,
                kind: CoherenceFaultKind::Other,
            })?;
        let epoch = self.epoch.current();
        let start_vpage = addr.get() / GUEST_PAGE_SIZE;
        let last_vpage = end_vaddr.get().saturating_sub(1) / GUEST_PAGE_SIZE;
        let end = end_vaddr.get();
        let mut cur = addr.get();
        for vpage in start_vpage..=last_vpage {
            let page_base = vpage.saturating_mul(GUEST_PAGE_SIZE);
            let page_off = cur.saturating_sub(page_base);
            let page_end = page_base.saturating_add(GUEST_PAGE_SIZE);
            let seg_end = end.min(page_end);
            let chunk = seg_end.saturating_sub(cur);
            let Some(&(base_paddr, perms)) = table.get(&vpage) else {
                out_segments.clear();
                return Err(GuestAccessError::Unmapped { addr, len });
            };
            let seg_paddr = base_paddr
                .checked_add(ByteLen::new(page_off))
                .ok_or(GuestAccessError::AddressOverflow { addr, len })?;
            if let Some(last) = out_segments.last_mut()
                && last.perms == perms
                && last.paddr.checked_add(last.len) == Some(seg_paddr)
            {
                last.len = last
                    .len
                    .checked_add(ByteLen::new(chunk))
                    .ok_or(GuestAccessError::AddressOverflow { addr, len })?;
            } else {
                out_segments.push(GuestMappedSegment {
                    paddr: seg_paddr,
                    len: ByteLen::new(chunk),
                    perms,
                });
            }
            cur = seg_end;
        }
        Ok(epoch)
    }
}

/// Request handed to [`ProducerLander::wait_and_land`] strictly outside all host-memory locks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LandRequest {
    /// Physical 4 KiB guest page with an active GPU producer.
    pub page: PageIndex,
    /// Host GPU fence to wait on (named wait).
    pub fence_seq: GpuFenceSeq,
    /// Producer GPU work sequence observed at decision time.
    pub work_seq: WorkSeq,
    /// Explicit coherence decision reason.
    pub reason: DecisionReason,
}

/// Outcome returned by [`ProducerLander::wait_and_land`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LandOutcome {
    /// Producer bytes landed (wholly or partially); caller must re-enter gate and revalidate all.
    Landed,
    /// Session is closing; abort the waiting access immediately.
    SessionClosing,
}

/// Boundary hook connecting `HostMemory` `land-first` waits to the Vulkan `Back` thread.
pub trait ProducerLander {
    /// Waits for `req.fence_seq` and lands producer bytes via `HostMemory::commit_readback_landing`.
    ///
    /// Always called **strictly outside** `SessionCoherenceGate` and `PhysicalExclusiveMonitor`.
    fn wait_and_land(&self, req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind>;

    /// Lets no command of the GPU take pages over until the guard is dropped. An access asks for it
    /// when its page was taken again after it landed, as commands could do that for ever.
    ///
    /// Called outside all host-memory locks, and the guard may be dropped within them.
    fn keep_producers_away(&self) -> Option<Box<dyn Send>> {
        None
    }

    /// Attempts to record exact CPU write overlays for active GPU-producer physical ranges
    /// without waiting for or landing the GPU producer (`producer_cpu_write=overlay`, §7.2 rule 2).
    ///
    /// Returns `Ok(true)` iff every byte of every `(paddr, slice)` range is covered by a producer
    /// supporting overlays (e.g., dirty resident SSBOs with no overlapping dirty resident image).
    /// Implementations must never block on the GPU worker or re-enter `HostMemory`.
    fn try_overlay_cpu_writes(
        &self,
        _writes: &[(GuestPAddr, &[u8])],
    ) -> Result<bool, CoherenceFaultKind> {
        Ok(false)
    }

    /// Returns `Ok(true)` iff every byte in `ranges` resides on an active GPU-producer page whose
    /// exact GPU-written byte spans do not overlap `ranges` (and no dirty surface or in-flight
    /// early landing covers the page), allowing a sub-page CPU read to read directly from
    /// `DeviceMemory` without stalling or landing the GPU producer.
    ///
    /// Implementations must never block on the GPU worker or re-enter `HostMemory`.
    fn can_bypass_producer_read(
        &self,
        _ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<bool, CoherenceFaultKind> {
        Ok(false)
    }

    /// Whether [`Self::read_copy`] may have anything now.
    fn has_copies(&self) -> bool {
        false
    }

    /// Reads bytes that the GPU holds from a copy of what the write `written` of `owner` left
    /// there. Returns `false` if there is none.
    ///
    /// Implementations must never wait or re-enter `HostMemory`.
    fn read_copy(
        &self,
        _owner: ProducerOwner,
        _written: WorkSeq,
        _paddr: GuestPAddr,
        _dst: &mut [u8],
    ) -> bool {
        false
    }

    /// Waits for the copy of what the write `written` of `owner` left, if one is on its way, and
    /// tells whether it is there. Called outside all host-memory locks.
    fn wait_for_copy(&self, _owner: ProducerOwner, _written: WorkSeq) -> bool {
        false
    }

    /// Verification oracle hook for `ReadTrapMode::Verify` (invoked outside `SessionCoherenceGate`
    /// per mapped physical segment).
    fn verify_shadow_read(
        &self,
        _paddr: GuestPAddr,
        _guest_bytes: &[u8],
    ) -> Result<(), CoherenceFaultKind> {
        Ok(())
    }
}

/// Fail-closed lander used when no GPU backend is attached (`PRINCIPLES.md`: never fake success).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopProducerLander;

impl ProducerLander for NoopProducerLander {
    fn wait_and_land(&self, _req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind> {
        Err(CoherenceFaultKind::ReadbackFailed)
    }
}

pub(crate) struct CoherenceState {
    pub(crate) ledger: PageLedger,
    pub(crate) write_log: CpuWriteLogBank,
    pub(crate) write_log_capacity_per_writer: usize,
    pub(crate) read_trap_mode: ReadTrapMode,
    pub(crate) current_frame_id: Option<FrameId>,
    pub(crate) scratch_pool: ProducerScratchPool,
    pub(crate) open_producers: BTreeSet<WriterId>,
    /// Active unwatched whole-page GPU report producers kept `ReadWrite` (zero `VirtualProtect`
    /// `NOACCESS` / VEH fault ping-pong; disabled under `ReadTrapMode::Verify`).
    pub(crate) unprotected_reports: std::collections::BTreeMap<
        viberden_types::ImageHandle,
        (PageIndex, viberden_types::WorkSeq, viberden_types::GpuFenceSeq),
    >,
    /// Reverse index `page -> (image_handle, work_seq, fence_seq)` kept 1:1 with
    /// `unprotected_reports` so `arm_ro` detects active unprotected report pages in O(log R).
    pub(crate) unprotected_report_pages: std::collections::BTreeMap<
        PageIndex,
        (viberden_types::ImageHandle, viberden_types::WorkSeq, viberden_types::GpuFenceSeq),
    >,
}

impl CoherenceState {
    pub(crate) fn insert_unprotected_report(
        &mut self,
        handle: viberden_types::ImageHandle,
        page: PageIndex,
        work_seq: viberden_types::WorkSeq,
        fence_seq: viberden_types::GpuFenceSeq,
    ) {
        if let Some((old_pg, _, _)) = self
            .unprotected_reports
            .insert(handle, (page, work_seq, fence_seq))
            && old_pg != page
            && self
                .unprotected_report_pages
                .get(&old_pg)
                .is_some_and(|&(h, _, _)| h == handle)
        {
            self.unprotected_report_pages.remove(&old_pg);
        }
        self.unprotected_report_pages
            .insert(page, (handle, work_seq, fence_seq));
    }

    pub(crate) fn remove_unprotected_report(
        &mut self,
        handle: viberden_types::ImageHandle,
    ) -> Option<(PageIndex, viberden_types::WorkSeq, viberden_types::GpuFenceSeq)> {
        let removed = self.unprotected_reports.remove(&handle)?;
        if self
            .unprotected_report_pages
            .get(&removed.0)
            .is_some_and(|&(h, _, _)| h == handle)
        {
            self.unprotected_report_pages.remove(&removed.0);
        }
        Some(removed)
    }

    pub(crate) fn first_unprotected_report_in_sorted_pages(
        &self,
        sorted_pages: &[PageIndex],
    ) -> Option<(
        PageIndex,
        viberden_types::ImageHandle,
        viberden_types::WorkSeq,
        viberden_types::GpuFenceSeq,
    )> {
        if self.unprotected_report_pages.is_empty() || sorted_pages.is_empty() {
            return None;
        }
        let first = *sorted_pages.first()?;
        let last = *sorted_pages.last()?;
        let contiguous = last.get().saturating_sub(first.get()).saturating_add(1)
            == u64::try_from(sorted_pages.len()).unwrap_or(u64::MAX);
        for (&pg, &(handle, ws, fs)) in self.unprotected_report_pages.range(first..=last) {
            if contiguous || sorted_pages.binary_search(&pg).is_ok() {
                return Some((pg, handle, ws, fs));
            }
        }
        None
    }
}

/// Session-owned coherence serialization gate (never acquires any GPU cache mutex).
pub struct SessionCoherenceGate {
    inner: Mutex<CoherenceState>,
}

impl SessionCoherenceGate {
    pub(crate) fn new(state: CoherenceState) -> Self {
        Self {
            inner: Mutex::new(state),
        }
    }

    pub(crate) fn lock_state(&self) -> Result<MutexGuard<'_, CoherenceState>, HostMemoryError> {
        self.inner.lock().map_err(|_| HostMemoryError::GatePoisoned)
    }

    pub(crate) fn try_lock_state(&self) -> Option<MutexGuard<'_, CoherenceState>> {
        self.inner.try_lock().ok()
    }

    /// Returns `true` when the gate mutex has been poisoned by a panic.
    #[must_use]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.inner.is_poisoned()
    }

    /// Returns `true` when the gate mutex is currently uncontested/unlocked.
    #[must_use]
    pub fn try_lock_is_free(&self) -> bool {
        match self.inner.try_lock() {
            Ok(_guard) => true,
            Err(TryLockError::WouldBlock | TryLockError::Poisoned(_)) => false,
        }
    }
}

impl std::fmt::Debug for SessionCoherenceGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionCoherenceGate")
            .finish_non_exhaustive()
    }
}
