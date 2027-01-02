//! Session-owned [`HostMemory`] and SPSC [`HostMemoryAccessGuard`] (`[B1]`–`[B4]`, `[B9]`).

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::fmt;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

static PROTECT_TO_NOACCESS: AtomicU64 = AtomicU64::new(0);
static PROTECT_TO_RO: AtomicU64 = AtomicU64::new(0);
static PROTECT_TO_RW: AtomicU64 = AtomicU64::new(0);
static PROTECT_FROM_REMAP: AtomicU64 = AtomicU64::new(0);

/// Call-site attribution for fastmem `VirtualProtect` syscalls (`[na, ro, rw]` per site).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum ProtectSite {
    OpenCpu = 0,
    WriteSeg = 1,
    WriteInline = 2,
    WritePhys = 3,
    WriteAtom = 4,
    ArmRo = 5,
    ArmPart = 6,
    MarkProd = 7,
    MarkBatch = 8,
    MarkRep = 9,
    LandSsbo = 10,
    LandImg = 11,
    Discard = 12,
    FillCopy = 13,
    ExclOther = 14,
}

/// Number of attributed `VirtualProtect` call sites in [`global_protect_sites`].
pub const PROTECT_SITE_COUNT: usize = 15;

/// Labels corresponding to [`global_protect_sites`] indices.
pub const PROTECT_SITE_NAMES: [&str; PROTECT_SITE_COUNT] = [
    "open_cpu",
    "write_seg",
    "write_inl",
    "write_phys",
    "write_atom",
    "arm_ro",
    "arm_part",
    "mark_prod",
    "mark_batch",
    "mark_rep",
    "land_ssbo",
    "land_img",
    "discard",
    "fill_copy",
    "excl_oth",
];

static PROTECT_SITE_COUNTS: [AtomicU64; PROTECT_SITE_COUNT * 3] =
    [const { AtomicU64::new(0) }; PROTECT_SITE_COUNT * 3];

#[inline]
fn record_protect_kind(prot: VmProtect, site: ProtectSite) {
    let kind_off = match prot {
        VmProtect::NoAccess => {
            PROTECT_TO_NOACCESS.fetch_add(1, Ordering::Relaxed);
            0
        }
        VmProtect::ReadOnly => {
            PROTECT_TO_RO.fetch_add(1, Ordering::Relaxed);
            1
        }
        VmProtect::ReadWrite => {
            PROTECT_TO_RW.fetch_add(1, Ordering::Relaxed);
            2
        }
    };
    if let Some(slot) = PROTECT_SITE_COUNTS.get((site as usize) * 3 + kind_off) {
        slot.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns `[to_noaccess, to_ro, to_rw, from_remap]` fastmem `VirtualProtect` counts.
#[must_use]
pub fn global_protect_diag() -> [u64; 4] {
    [
        PROTECT_TO_NOACCESS.load(Ordering::Relaxed),
        PROTECT_TO_RO.load(Ordering::Relaxed),
        PROTECT_TO_RW.load(Ordering::Relaxed),
        PROTECT_FROM_REMAP.load(Ordering::Relaxed),
    ]
}

/// Returns per-site `[to_noaccess, to_ro, to_rw]` fastmem `VirtualProtect` counts.
#[must_use]
pub fn global_protect_sites() -> [[u64; 3]; PROTECT_SITE_COUNT] {
    let mut out = [[0_u64; 3]; PROTECT_SITE_COUNT];
    for (idx, row) in out.iter_mut().enumerate() {
        for (k, cell) in row.iter_mut().enumerate() {
            if let Some(slot) = PROTECT_SITE_COUNTS.get(idx * 3 + k) {
                *cell = slot.load(Ordering::Relaxed);
            }
        }
    }
    out
}
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use viberden_memory_model::{
    ArmRoPagesOutcome, CoherenceFaultKind, ContentEpochClock, CpuReadAction, CpuReadDecisionInput,
    CpuSubrangeWrite, CpuWriteAction, CpuWriteDecisionInput, CpuWriteLogBank, CpuWriteOutcome,
    DisarmOutcome, DrainStats, EmulatorWriteKind, GuestAccessError, GuestMemoryAccess, GuestPod,
    GuestPtr, HostPageAccess, KernelZeroKind, PAGE_STAMP_EPOCH_MASK, PAGE_STAMP_GPU_DIRTY_BIT,
    PageLedger, PageLedgerError, PageProtectionState, PageSnapshot, PageStampMirror,
    ProducerDiscardReason, ProducerOwner, ProtectionBatch, ReadTrapMode, ReadbackError,
    ReadbackLandingResult, ReadbackTicket, WriteLogEntry, WriteLogError, WritePos,
    complete_readback_landing_with, decide_cpu_read, decide_cpu_write,
};
use viberden_types::cpu::{MemoryAccessKind, is_single_copy_atomic};
use viberden_types::{
    ByteLen, ContentEpoch, FrameId, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr,
    GuestVAddr, HostPageIndex, ImageHandle, MappingEpoch, PageIndex, REGION_WRITE_EPOCH_BYTES,
    REGION_WRITE_EPOCH_SHIFT, WorkSeq, WriterId,
};

const NON_INLINE_PAGE_BUCKETS: usize = 8192;
const NON_INLINE_PAGE_BUCKET_MASK: usize = NON_INLINE_PAGE_BUCKETS - 1;
const NON_INLINE_FINE_MAX_PAGES: u64 = 16;

use crate::admission::{AdmissionGate, AdmissionState};
use crate::coherence::{
    CoherenceState, GuestAddressTranslator, GuestMappedSegment, GuestPagePerms, HostMemoryConfig,
    HostMemoryCounters, LandOutcome, LandRequest, ProducerLander, SessionCoherenceGate,
    VaBackingUpdate, VaProtectionUpdate,
};
use crate::device_memory::DeviceMemory;
use crate::error::HostMemoryError;
use crate::exclusive::PhysicalExclusiveMonitor;
use crate::fastmem::{
    FastmemAccessCause, FastmemArena, HostPageProtectionTable, HostPageRangeTransition,
};
use crate::os_vm::VmProtect;
use crate::page_windows::{PageWindow, PageWindows};
use crate::prepare::MemoryPreparer;
use crate::run_map::{RunMap, RunValue};
use crate::scratch::{ProducerScratchPool, ProducerScratchSlot};
use crate::unmapped_access::{UnmappedAccessSink, UnmappedAccesses};

const DEFAULT_EXCLUSIVE_PROCESSORS: u32 = 8;

#[derive(Clone, Copy)]
enum WritePayload<'a> {
    Bytes(&'a [u8]),
    Zero,
}

const fn fault(addr: GuestVAddr, len: ByteLen, kind: CoherenceFaultKind) -> GuestAccessError {
    GuestAccessError::CoherenceFault { addr, len, kind }
}

fn validate_exclusive_access(
    addr: GuestVAddr,
    len_usize: usize,
) -> Result<ByteLen, GuestAccessError> {
    let len_u64 = match len_usize {
        1 => 1_u64,
        2 => 2_u64,
        4 => 4_u64,
        8 => 8_u64,
        16 => 16_u64,
        _ => {
            let len = ByteLen::new(u64::try_from(len_usize).unwrap_or(u64::MAX));
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        }
    };
    if !is_single_copy_atomic(addr, len_u64) {
        return Err(GuestAccessError::Alignment {
            addr,
            required_align: len_usize,
        });
    }
    Ok(ByteLen::new(len_u64))
}

const fn emulator_write_kind_for_writer(writer: WriterId) -> EmulatorWriteKind {
    match writer {
        WriterId::CpuCore(_) => EmulatorWriteKind::CpuTrapWrite,
        WriterId::HleService(_) => EmulatorWriteKind::HleServiceWrite,
    }
}

/// An epoch shares its number with the bits of a page stamp.
pub(crate) const fn has_content_epoch_headroom(current: ContentEpoch, required: u64) -> bool {
    PAGE_STAMP_EPOCH_MASK.saturating_sub(current.get()) >= required
}

/// An image that the GPU writes: `(image_handle, phys_ranges, bump_epochs_if_unchanged)`.
pub type ImageProducerMark<'a> = (ImageHandle, &'a [(GuestPAddr, ByteLen)], bool);

/// An image producer whose owned byte ranges are trimmed: `(image_handle, cut_phys_ranges)`.
pub type ImageProducerTrim<'a> = (ImageHandle, &'a [(GuestPAddr, ByteLen)]);

/// What [`HostMemory::mark_image_producers_batch`] checked of a mark before it changes anything.
type PreparedImageMark = (ProducerOwner, Vec<(u64, u64)>, bool, bool);

fn collect_transition_pages(
    batch: &viberden_memory_model::ProtectionBatch,
    guest_per_host: u64,
    out: &mut Vec<PageIndex>,
) {
    for tr in batch.transitions() {
        let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
        let count = tr.host_page_count.saturating_mul(guest_per_host);
        for idx in p0..p0.saturating_add(count) {
            out.push(PageIndex::new(idx));
        }
    }
}

/// A batch of inline writes with more bytes than this takes the coherence gate.
const MAX_UNGATED_BYTES: usize = 64 * 1024;

fn next_segment_range(
    offset: &mut usize,
    seg: GuestMappedSegment,
    addr: GuestVAddr,
    len: ByteLen,
) -> Result<std::ops::Range<usize>, GuestAccessError> {
    let seg_len =
        usize::try_from(seg.len.get()).map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
    let start = *offset;
    let end = start
        .checked_add(seg_len)
        .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
    *offset = end;
    Ok(start..end)
}

fn page_span_for_range(paddr: GuestPAddr, len: ByteLen) -> Option<(u64, u64)> {
    let end = paddr.checked_add(len)?;
    Some((
        paddr.page_index().get(),
        end.get().div_ceil(GUEST_PAGE_SIZE),
    ))
}

/// Whether a write at `next` goes on in the page where the write of `len` bytes at `start` ended.
fn continues_in_page(start: GuestPAddr, len: ByteLen, next: GuestPAddr) -> bool {
    let last = start.get().saturating_add(len.get().saturating_sub(1));
    next >= start && GuestPAddr::new(last).page_index() == next.page_index()
}

pub(crate) fn prevalidate_ledger_range(
    ledger: &PageLedger,
    paddr: GuestPAddr,
    len: ByteLen,
) -> Result<(), PageLedgerError> {
    let _ = ledger.validate_physical_range(paddr, len)?;
    Ok(())
}

/// How many times one access may land a producer or see its mapping change before it is refused.
///
/// A range may hold a producer per page, and each landing shows one of them: landing another page
/// than the last time is progress and starts the count again, at most once per page.
struct RetryBudget {
    left: u32,
    landed: Option<PageIndex>,
    pages: u64,
    /// Held from the first landing that was no progress to the end of the access.
    producers_away: Option<Box<dyn Send>>,
}

/// Pages a guest range touches, whatever its alignment.
const fn guest_page_count(addr: GuestVAddr, len: ByteLen) -> u64 {
    (addr.get() & GUEST_PAGE_MASK)
        .saturating_add(len.get())
        .div_ceil(GUEST_PAGE_SIZE)
}

fn scan_write_producers(
    ledger: &PageLedger,
    start_page: u64,
    end_page: u64,
) -> Result<Option<LandRequest>, HostMemoryError> {
    ledger
        .first_producer_or_landing_in_range(PageIndex::new(start_page), PageIndex::new(end_page))?
        .map_or(Ok(None), |(page, snap)| land_before_write(page, &snap))
}

/// The landing that has to finish before guest RAM of `page` may be written or watched.
fn land_before_write(
    page: PageIndex,
    snap: &PageSnapshot,
) -> Result<Option<LandRequest>, HostMemoryError> {
    let decision = decide_cpu_write(CpuWriteDecisionInput {
        protection_state: snap.protection_state,
        producer_fence_seq: snap.max_producer_fence_seq(),
        producer_work_seq: snap.max_producer_work_seq(),
        watch_buffers: snap.watch_buffers,
        watch_images: snap.watch_images,
    })
    .map_err(|_| HostMemoryError::CoherenceFault(CoherenceFaultKind::LedgerError))?;
    if let CpuWriteAction::WaitAndLandBeforeWrite {
        fence_seq,
        work_seq,
    } = decision.action
    {
        return Ok(Some(LandRequest {
            page,
            fence_seq,
            work_seq,
            reason: decision.reason,
        }));
    }
    Ok(None)
}

fn scan_read_producers(
    ledger: &PageLedger,
    read_trap_mode: ReadTrapMode,
    segments: &[GuestMappedSegment],
) -> Result<(Option<LandRequest>, bool), CoherenceFaultKind> {
    let mut shadow_verify = false;
    for seg in segments {
        let Some((start_page, end_page)) = page_span_for_range(seg.paddr, seg.len) else {
            return Err(CoherenceFaultKind::Other);
        };
        for page_idx in start_page..end_page {
            let page = PageIndex::new(page_idx);
            let snap = ledger
                .page_snapshot(page)
                .map_err(|_| CoherenceFaultKind::LedgerError)?;
            if snap.producers_in_ram {
                continue;
            }
            let decision = decide_cpu_read(CpuReadDecisionInput {
                protection_state: snap.protection_state,
                producer_fence_seq: snap.max_producer_fence_seq(),
                producer_work_seq: snap.max_producer_work_seq(),
                has_live_resources: snap.has_live_resources(),
                read_trap_mode,
            })
            .map_err(|_| CoherenceFaultKind::LedgerError)?;
            match decision.action {
                CpuReadAction::WaitAndLandProducer {
                    fence_seq,
                    work_seq,
                } => {
                    return Ok((
                        Some(LandRequest {
                            page,
                            fence_seq,
                            work_seq,
                            reason: decision.reason,
                        }),
                        false,
                    ));
                }
                CpuReadAction::ReadGuestAndVerifyShadow => shadow_verify = true,
                CpuReadAction::ReadGuestDirect => {}
            }
        }
    }
    Ok((None, shadow_verify))
}

/// One SSBO / report producer landing inside [`HostMemory::commit_ssbo_producer_landing_batch`].
#[derive(Debug)]
pub struct SsboProducerLandingBatchItem<'a> {
    pub image_handle: ImageHandle,
    pub full_phys_ranges: &'a [(GuestPAddr, ByteLen)],
    pub changed_writes: &'a [(GuestPAddr, &'a [u8])],
    pub fence_seq: GpuFenceSeq,
    pub max_work_seq: Option<WorkSeq>,
}

/// Outcome of one item inside [`HostMemory::commit_ssbo_producer_landing_batch_with_rearm`].
#[derive(Debug, Default)]
pub struct SsboProducerLandingBatchOutcome {
    /// `true` iff the item landed (not superseded by a newer `work_seq`).
    pub landed: bool,
    /// Guest pages transitioned directly from GPU producer to `Armed` (`PAGE_READONLY`) under the
    /// same coherence gate lock, as `(page, pre_land_epoch, post_land_epoch)`.
    pub rearmed_stamps: Vec<(PageIndex, ContentEpoch, ContentEpoch)>,
}

/// Whether guest RAM got the bytes that the GPU holds from copies of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FromCopies {
    Done,
    /// There is no copy of this write yet. It may be on its way.
    Coming(ProducerOwner, WorkSeq),
    Missing,
}

/// Guest physical page and permissions a guest virtual page maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VaTarget {
    pa_page: u64,
    perms: GuestPagePerms,
}

impl RunValue for VaTarget {
    fn advance(&self, n: u64) -> Self {
        Self {
            pa_page: self.pa_page.saturating_add(n),
            perms: self.perms,
        }
    }
}

/// Guest virtual pages mapping one physical page, ascending (one unless the page is aliased).
#[derive(Debug, Clone, PartialEq, Eq)]
struct VaAliases(Vec<u64>);

impl RunValue for VaAliases {
    fn advance(&self, n: u64) -> Self {
        Self(self.0.iter().map(|va| va.saturating_add(n)).collect())
    }
}

#[derive(Clone)]
struct FastmemMirrorState {
    prot_table: HostPageProtectionTable,
    /// Guest virtual page runs -> `(physical page, permissions)` for shared-physical view
    /// synthesis and reverse lookup.
    va_mappings: RunMap<VaTarget>,
    /// Physical page runs -> guest virtual pages mapping them (for syncing `Armed -> Quiet`
    /// transitions on CPU trap writes).
    pa_to_vas: RunMap<VaAliases>,
    /// Reusable scratch buffers for `sync_shared_fastmem_for_physical_pages` (zero heap
    /// allocations inside the global coherence gate).
    scratch_vas: Vec<PageIndex>,
    scratch_va_runs: Vec<(u64, u64, VmProtect, u64)>,
    scratch_runs: Vec<(u64, u64, VmProtect)>,
    scratch_dirty_pa: Vec<(u64, u64)>,
    scratch_transitions: Vec<HostPageRangeTransition>,
}

impl FastmemMirrorState {
    fn new(prot_table: HostPageProtectionTable) -> Self {
        Self {
            prot_table,
            va_mappings: RunMap::new(),
            pa_to_vas: RunMap::new(),
            scratch_vas: Vec::new(),
            scratch_va_runs: Vec::new(),
            scratch_runs: Vec::new(),
            scratch_dirty_pa: Vec::new(),
            scratch_transitions: Vec::new(),
        }
    }

    /// Records that guest pages `[va_page, va_page + len)` map physical `[pa_page, ..)`.
    fn add_alias(&mut self, pa_page: u64, len: u64, va_page: u64) {
        for (start, count, aliases) in self.pa_to_vas.pieces(pa_page, len) {
            let va = va_page.saturating_add(start.saturating_sub(pa_page));
            let mut vas = aliases.map_or_else(Vec::new, |a| a.0);
            if let Err(pos) = vas.binary_search(&va) {
                vas.insert(pos, va);
            }
            let _ = self.pa_to_vas.assign(start, count, Some(VaAliases(vas)));
        }
    }

    /// Drops the record that guest pages `[va_page, ..)` map physical `[pa_page, pa_page + len)`.
    fn remove_alias(&mut self, pa_page: u64, len: u64, va_page: u64) {
        for (start, count, aliases) in self.pa_to_vas.pieces(pa_page, len) {
            let Some(VaAliases(mut vas)) = aliases else {
                continue;
            };
            let va = va_page.saturating_add(start.saturating_sub(pa_page));
            if let Ok(pos) = vas.binary_search(&va) {
                vas.remove(pos);
            }
            let kept = (!vas.is_empty()).then_some(VaAliases(vas));
            let _ = self.pa_to_vas.assign(start, count, kept);
        }
    }
}

struct FastmemBinding {
    arena: Arc<FastmemArena>,
    /// Leaf lock (`3c`) ordered strictly after `SessionCoherenceGate` (`2`) and translator (`3a`),
    /// and strictly before `FastmemArena::state`.
    mirror: Mutex<FastmemMirrorState>,
    /// Latched to `true` if an OS VM rollback fails so subsequent updates fail closed (`[B2]`, `[D29]`).
    faulted: AtomicBool,
}

struct StagedFastmemCommit<'a> {
    binding: &'a FastmemBinding,
    mirror: MutexGuard<'a, FastmemMirrorState>,
    prot_undo: Vec<(PageIndex, u64, Option<VmProtect>)>,
    undo_log: Vec<(u64, u64, VmProtect, VmProtect)>,
}

const fn vm_protect_of(access: HostPageAccess) -> VmProtect {
    match access {
        HostPageAccess::NoAccess => VmProtect::NoAccess,
        HostPageAccess::ReadOnly => VmProtect::ReadOnly,
        HostPageAccess::ReadWrite => VmProtect::ReadWrite,
    }
}

fn effective_shared_page_protect(
    ledger: &PageLedger,
    reserved_pages: &[PageIndex],
    paddr: GuestPAddr,
    perms: GuestPagePerms,
) -> VmProtect {
    let guest_prot = VmProtect::from_guest_perms(perms);
    let page = paddr.page_index();
    let ledger_cap = ledger
        .page_snapshot(page)
        .map_or(VmProtect::NoAccess, |snap| vm_protect_of(snap.cpu_access()));
    let mut eff = guest_prot.most_restrictive(ledger_cap);
    if reserved_pages.contains(&page) {
        eff = eff.most_restrictive(VmProtect::ReadOnly);
    }
    eff
}

fn prevalidate_va_backing_updates(
    va_updates: &[VaBackingUpdate],
    arena_size: Option<u64>,
    dram_bytes: ByteLen,
) -> Result<(), HostMemoryError> {
    for update in va_updates {
        if update.len.is_zero() {
            return Err(HostMemoryError::EmptyPhysicalRange);
        }
        if (update.va_start.get() & GUEST_PAGE_MASK) != 0
            || (update.len.get() & GUEST_PAGE_MASK) != 0
        {
            return Err(HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(update.va_start.get()),
                len: update.len,
            });
        }
        let Some(end) = update.va_start.checked_add(update.len) else {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(update.va_start.get()),
                len: update.len,
            });
        };
        if let Some(limit) = arena_size
            && end.get() > limit
        {
            return Err(HostMemoryError::PhysicalRangeOutOfBounds {
                paddr: GuestPAddr::new(update.va_start.get()),
                len: update.len,
                dram_bytes: ByteLen::new(limit),
            });
        }
        if let Some((paddr, _perms)) = update.mapping {
            if (paddr.get() & GUEST_PAGE_MASK) != 0 {
                return Err(HostMemoryError::MisalignedPhysicalRange {
                    paddr,
                    len: update.len,
                });
            }
            let Some(pa_end) = paddr.checked_add(update.len) else {
                return Err(HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: update.len,
                });
            };
            if pa_end.get() > dram_bytes.get() {
                return Err(HostMemoryError::PhysicalRangeOutOfBounds {
                    paddr,
                    len: update.len,
                    dram_bytes,
                });
            }
        }
    }
    Ok(())
}

/// Records `va_updates` in the mirror and returns the granule-aligned guest page ranges whose
/// mapping changed, ascending and merged.
fn record_va_backing_updates(
    mirror: &mut FastmemMirrorState,
    va_updates: &[VaBackingUpdate],
    gran: u64,
) -> Vec<(u64, u64)> {
    let pages_per_gran = gran.checked_div(GUEST_PAGE_SIZE).unwrap_or(1).max(1);
    let mut affected: Vec<(u64, u64)> = Vec::new();
    for update in va_updates {
        let start = update.va_start.get() / GUEST_PAGE_SIZE;
        let count = update.len.get() / GUEST_PAGE_SIZE;
        let new = update.mapping.map(|(paddr, perms)| VaTarget {
            pa_page: paddr.page_index().get(),
            perms,
        });
        for (piece_start, piece_len, old) in mirror.va_mappings.assign(start, count, new) {
            let new_here = new.map(|t| t.advance(piece_start.saturating_sub(start)));
            if old == new_here {
                continue;
            }
            if let Some(old) = old {
                mirror.remove_alias(old.pa_page, piece_len, piece_start);
            }
            if let Some(new_here) = new_here {
                mirror.add_alias(new_here.pa_page, piece_len, piece_start);
            }
            let first = piece_start
                .checked_div(pages_per_gran)
                .unwrap_or(0)
                .saturating_mul(pages_per_gran);
            let end = piece_start
                .saturating_add(piece_len)
                .div_ceil(pages_per_gran)
                .saturating_mul(pages_per_gran);
            affected.push((first, end.saturating_sub(first)));
        }
    }
    merge_page_runs(affected)
}

/// Sorts `(start, len)` runs and merges overlapping or touching ones.
fn merge_page_runs(mut runs: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    runs.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(runs.len());
    for (start, len) in runs {
        if let Some(last) = out.last_mut()
            && last.0.saturating_add(last.1) >= start
        {
            let end = last.0.saturating_add(last.1).max(start.saturating_add(len));
            last.1 = end.saturating_sub(last.0);
        } else {
            out.push((start, len));
        }
    }
    out
}

/// Splits the granule-aligned guest pages `[start, start + count)` into runs of granules that
/// can be backed by a shared view (`Some(first physical page)`: one physically contiguous,
/// granule-aligned mapping, whatever the permissions) and runs that cannot (`None`). Mappings
/// were validated inside DRAM before they entered the mirror.
fn granule_eligibility_runs(
    mirror: &FastmemMirrorState,
    start: u64,
    count: u64,
    pages_per_gran: u64,
) -> Vec<(u64, u64, Option<u64>)> {
    // Physically contiguous segments: `(va, len, Some(pa))`, holes as `None`.
    let mut segments: Vec<(u64, u64, Option<u64>)> = Vec::new();
    for (piece_start, piece_len, target) in mirror.va_mappings.pieces(start, count) {
        let pa = target.map(|t| t.pa_page);
        if let Some(last) = segments.last_mut()
            && let (Some(last_pa), Some(pa)) = (last.2, pa)
            && last_pa.saturating_add(last.1) == pa
        {
            last.1 = last.1.saturating_add(piece_len);
            continue;
        }
        segments.push((piece_start, piece_len, pa));
    }
    let mut eligible: Vec<(u64, u64, u64)> = Vec::new();
    for (seg_start, seg_len, pa) in segments {
        let Some(pa) = pa else {
            continue;
        };
        let first = seg_start
            .div_ceil(pages_per_gran)
            .saturating_mul(pages_per_gran);
        let end = seg_start
            .saturating_add(seg_len)
            .checked_div(pages_per_gran)
            .unwrap_or(0)
            .saturating_mul(pages_per_gran);
        let first_pa = pa.saturating_add(first.saturating_sub(seg_start));
        if first < end && first_pa.is_multiple_of(pages_per_gran) {
            eligible.push((first, end.saturating_sub(first), first_pa));
        }
    }
    let mut out = Vec::new();
    let mut cursor = start;
    for (first, len, pa) in eligible {
        if first > cursor {
            out.push((cursor, first.saturating_sub(cursor), None));
        }
        out.push((first, len, Some(pa)));
        cursor = first.saturating_add(len);
    }
    let end = start.saturating_add(count);
    if cursor < end {
        out.push((cursor, end.saturating_sub(cursor), None));
    }
    out
}

/// Effective host protections of physical pages `[pa_page, pa_page + len)` mapped with `perms`,
/// as `(first physical page, len, protection)` runs (see [`effective_shared_page_protect`]).
fn effective_shared_protect_runs(
    ledger: &PageLedger,
    reserved_pages: &[PageIndex],
    pa_page: u64,
    len: u64,
    perms: GuestPagePerms,
) -> Vec<(u64, u64, VmProtect)> {
    let guest_prot = VmProtect::from_guest_perms(perms);
    let mut runs: Vec<(u64, u64, VmProtect)> =
        match ledger.cpu_access_runs(PageIndex::new(pa_page), len) {
            Ok(states) => states
                .into_iter()
                .map(|(page, count, access)| {
                    (
                        page.get(),
                        count,
                        guest_prot.most_restrictive(vm_protect_of(access)),
                    )
                })
                .collect(),
            Err(_) => vec![(pa_page, len, VmProtect::NoAccess)],
        };
    let mut reserved: Vec<u64> = reserved_pages.iter().map(|p| p.get()).collect();
    reserved.sort_unstable();
    reserved.dedup();
    let mut out: Vec<(u64, u64, VmProtect)> = Vec::with_capacity(runs.len().saturating_add(2));
    for (first, count, protect) in runs.drain(..) {
        let run_end = first.saturating_add(count);
        let mut cursor = first;
        for &page in reserved.iter().filter(|p| (first..run_end).contains(p)) {
            if page > cursor {
                out.push((cursor, page.saturating_sub(cursor), protect));
            }
            out.push((page, 1, protect.most_restrictive(VmProtect::ReadOnly)));
            cursor = page.saturating_add(1);
        }
        if cursor < run_end {
            out.push((cursor, run_end.saturating_sub(cursor), protect));
        }
    }
    out
}

fn execute_shared_fastmem_ops(
    binding: &FastmemBinding,
    unmap_runs: &[(u64, u64)],
    map_runs: &[(u64, u64, u64, Vec<VmProtect>)],
    protect_ops: &[(u64, u64, VmProtect)],
    vm_failures: &AtomicU64,
    protection_updates: &AtomicU64,
) -> Result<(), HostMemoryError> {
    let mut applied: u64 = 0;
    for &(va, len) in unmap_runs {
        if binding.arena.unmap_physical_range(va, len).is_err() {
            binding.faulted.store(true, Ordering::Release);
            vm_failures.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
        }
        applied = applied.saturating_add(1);
    }
    for (va, paddr, len, prots) in map_runs {
        if binding
            .arena
            .map_physical_range_with_protects(*va, *paddr, *len, prots)
            .is_err()
        {
            binding.faulted.store(true, Ordering::Release);
            vm_failures.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
        }
        applied = applied.saturating_add(1);
    }
    for &(off, len, prot) in protect_ops {
        if binding.arena.protect_range(off, len, prot).is_err() {
            binding.faulted.store(true, Ordering::Release);
            vm_failures.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
        }
        applied = applied.saturating_add(1);
    }
    protection_updates.fetch_add(applied, Ordering::Relaxed);
    if applied > 0 {
        PROTECT_FROM_REMAP.fetch_add(applied, Ordering::Relaxed);
    }
    Ok(())
}

/// Appends byte run `(start, len)`, extending the last one when it touches it.
fn push_byte_run(runs: &mut Vec<(u64, u64)>, start: u64, len: u64) {
    if let Some(last) = runs.last_mut()
        && last.0.saturating_add(last.1) == start
    {
        last.1 = last.1.saturating_add(len);
    } else {
        runs.push((start, len));
    }
}

fn apply_shared_fastmem_backing_updates(
    binding: &FastmemBinding,
    ledger: &PageLedger,
    reserved_pages: &[PageIndex],
    va_updates: &[VaBackingUpdate],
    vm_failures: &AtomicU64,
    protection_updates: &AtomicU64,
) -> Result<(), HostMemoryError> {
    if binding.faulted.load(Ordering::Acquire) {
        return Err(HostMemoryError::FastmemMirrorFaulted);
    }
    if va_updates.is_empty() {
        return Ok(());
    }
    let mut mirror = binding
        .mirror
        .lock()
        .map_err(|_| HostMemoryError::GatePoisoned)?;
    let gran = binding.arena.view_granularity();
    let hp_bytes = binding.arena.host_page_size().get().max(1);
    let pages_per_gran = gran.checked_div(GUEST_PAGE_SIZE).unwrap_or(1).max(1);
    let affected = record_va_backing_updates(&mut mirror, va_updates, gran);

    let mut unmap_runs: Vec<(u64, u64)> = Vec::new();
    let mut map_runs: Vec<(u64, u64, u64, Vec<VmProtect>)> = Vec::new();
    let mut protect_ops: Vec<(u64, u64, VmProtect)> = Vec::new();

    for (start, count) in affected {
        for (run_start, run_len, target) in
            granule_eligibility_runs(&mirror, start, count, pages_per_gran)
        {
            let run_va = run_start.saturating_mul(GUEST_PAGE_SIZE);
            let run_bytes = run_len.saturating_mul(GUEST_PAGE_SIZE);
            let views = binding.arena.mapped_view_pieces(run_va, run_bytes);
            let Some(first_pa) = target else {
                let _ = mirror
                    .prot_table
                    .set_range(PageIndex::new(run_start), run_len, None);
                for (va, len, _) in views {
                    push_byte_run(&mut unmap_runs, va, len);
                }
                continue;
            };

            let mut transitions = Vec::new();
            for (piece_start, piece_len, target) in mirror.va_mappings.pieces(run_start, run_len) {
                let Some(target) = target else {
                    continue;
                };
                for (pa, len, protect) in effective_shared_protect_runs(
                    ledger,
                    reserved_pages,
                    target.pa_page,
                    piece_len,
                    target.perms,
                ) {
                    let va_page = piece_start.saturating_add(pa.saturating_sub(target.pa_page));
                    let (tr, _) =
                        mirror
                            .prot_table
                            .set_range(PageIndex::new(va_page), len, Some(protect));
                    transitions.extend(tr);
                }
            }

            // Parts already viewing the right physical pages only need their protection
            // transitions; the rest is (re)mapped with the full table protections.
            let run_paddr = first_pa.saturating_mul(GUEST_PAGE_SIZE);
            let mut remap: Vec<(u64, u64)> = Vec::new();
            let mut kept: Vec<(u64, u64)> = Vec::new();
            let mut cursor = run_va;
            for (va, len, paddr) in views {
                if va > cursor {
                    push_byte_run(&mut remap, cursor, va.saturating_sub(cursor));
                }
                if paddr == run_paddr.saturating_add(va.saturating_sub(run_va)) {
                    push_byte_run(&mut kept, va, len);
                } else {
                    push_byte_run(&mut remap, va, len);
                }
                cursor = va.saturating_add(len);
            }
            let run_end = run_va.saturating_add(run_bytes);
            if cursor < run_end {
                push_byte_run(&mut remap, cursor, run_end.saturating_sub(cursor));
            }

            for tr in transitions {
                let tr_start = tr.first.get().saturating_mul(hp_bytes);
                let tr_end = tr_start.saturating_add(tr.count.saturating_mul(hp_bytes));
                for &(keep_start, keep_len) in &kept {
                    let start = tr_start.max(keep_start);
                    let end = tr_end.min(keep_start.saturating_add(keep_len));
                    if start < end {
                        protect_ops.push((start, end.saturating_sub(start), tr.new_protect));
                    }
                }
            }

            for (va, len) in remap {
                let mut prots = Vec::new();
                for (_, count, protect) in mirror.prot_table.effective_protection_runs(
                    HostPageIndex::new(va.checked_div(hp_bytes).unwrap_or(0)),
                    len.checked_div(hp_bytes).unwrap_or(0),
                ) {
                    prots.extend(std::iter::repeat_n(
                        protect,
                        usize::try_from(count).unwrap_or(0),
                    ));
                }
                let paddr = run_paddr.saturating_add(va.saturating_sub(run_va));
                if let Some(last) = map_runs.last_mut()
                    && last.0.saturating_add(last.2) == va
                    && last.1.saturating_add(last.2) == paddr
                {
                    last.2 = last.2.saturating_add(len);
                    last.3.extend_from_slice(&prots);
                } else {
                    map_runs.push((va, paddr, len, prots));
                }
            }
        }
    }

    execute_shared_fastmem_ops(
        binding,
        &unmap_runs,
        &map_runs,
        &protect_ops,
        vm_failures,
        protection_updates,
    )?;
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "single pass that groups the page changes into runs and applies them"
)]
fn sync_shared_fastmem_for_physical_pages(
    binding: &FastmemBinding,
    device_memory: &DeviceMemory,
    ledger: &PageLedger,
    reserved_pages: &[PageIndex],
    pages: &[PageIndex],
    vm_failures: &AtomicU64,
    protection_updates: &AtomicU64,
    site: ProtectSite,
) -> Result<(), HostMemoryError> {
    if !binding.arena.shares_physical_backing() {
        return Ok(());
    }
    if binding.faulted.load(Ordering::Acquire) {
        return Err(HostMemoryError::FastmemMirrorFaulted);
    }
    let mut mirror = binding
        .mirror
        .lock()
        .map_err(|_| HostMemoryError::GatePoisoned)?;
    let hp_bytes = binding.arena.host_page_size().get();

    // Zero-allocation fast path for single-page updates (CPU fastmem write/read faults).
    if let [pa_page] = pages {
        let Some(vas) = mirror.pa_to_vas.get(pa_page.get()) else {
            return Ok(());
        };
        if let [single_va] = vas.0.as_slice() {
            let vpage = PageIndex::new(*single_va);
            let Some(target) = mirror.va_mappings.get(vpage.get()) else {
                return Ok(());
            };
            let mapped_pa = GuestPAddr::new(target.pa_page.saturating_mul(GUEST_PAGE_SIZE));
            let eff =
                effective_shared_page_protect(ledger, reserved_pages, mapped_pa, target.perms);
            if let Some(tr) = mirror.prot_table.set_subpage_protection(vpage, eff)
                && let Some(off) = tr.host_page_index.get().checked_mul(hp_bytes)
            {
                match binding
                    .arena
                    .protect_shared_unlocked(off, hp_bytes, tr.new_protect)
                {
                    Ok(true) => {
                        protection_updates.fetch_add(1, Ordering::Relaxed);
                        record_protect_kind(tr.new_protect, site);
                        if tr.new_protect == VmProtect::ReadWrite {
                            device_memory.mark_physical_dirty(
                                GuestPAddr::new(
                                    mapped_pa.page_index().get().saturating_mul(GUEST_PAGE_SIZE),
                                ),
                                ByteLen::new(GUEST_PAGE_SIZE),
                            );
                        }
                    }
                    Ok(false) => {}
                    Err(_) => {
                        binding.faulted.store(true, Ordering::Release);
                        vm_failures.fetch_add(1, Ordering::Relaxed);
                        return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
                    }
                }
            }
            return Ok(());
        }
    }

    let FastmemMirrorState {
        prot_table,
        va_mappings,
        pa_to_vas,
        scratch_vas: updated_vas,
        scratch_va_runs: va_runs,
        scratch_runs: runs,
        scratch_dirty_pa: dirty_pa_runs,
        scratch_transitions: transitions,
    } = &mut *mirror;
    updated_vas.clear();
    let mut cached_pa_run: Option<(u64, u64, VaAliases)> = None;
    for &pa_page in pages {
        let p = pa_page.get();
        let vas_opt = if let Some((rs, re, ref rv)) = cached_pa_run
            && p >= rs
            && p < re
        {
            Some(rv.advance(p.saturating_sub(rs)))
        } else if let Some((rs, rl, rv)) = pa_to_vas.get_run(p) {
            let val = rv.advance(p.saturating_sub(rs));
            cached_pa_run = Some((rs, rs.saturating_add(rl), rv.clone()));
            Some(val)
        } else {
            None
        };
        if let Some(vas) = vas_opt {
            updated_vas.extend(vas.0.into_iter().map(PageIndex::new));
        }
    }
    if updated_vas.is_empty() {
        return Ok(());
    }
    updated_vas.sort_unstable();
    updated_vas.dedup();

    // Coalesce contiguous `(vpage, eff, contiguous_pa)` runs so bulk arm/disarm (e.g. 16 MiB SSBO)
    // updates `HostPageProtectionTable` in O(runs) instead of 4096 single-page BTreeMap mutations.
    va_runs.clear();
    let mut last_target_run: Option<(u64, u64, VaTarget)> = None;
    for &vpage in updated_vas.iter() {
        let vp = vpage.get();
        let target_opt = if let Some((rs, re, rv)) = last_target_run
            && vp >= rs
            && vp < re
        {
            Some(rv.advance(vp.saturating_sub(rs)))
        } else if let Some((rs, rl, rv)) = va_mappings.get_run(vp) {
            let rv_copy = *rv;
            last_target_run = Some((rs, rs.saturating_add(rl), rv_copy));
            Some(rv_copy.advance(vp.saturating_sub(rs)))
        } else {
            None
        };
        let Some(target) = target_opt else {
            continue;
        };
        let mapped_pa = GuestPAddr::new(target.pa_page.saturating_mul(GUEST_PAGE_SIZE));
        let eff = effective_shared_page_protect(ledger, reserved_pages, mapped_pa, target.perms);
        if let Some(last) = va_runs.last_mut()
            && last.0.saturating_add(last.1) == vp
            && last.2 == eff
            && last.3.saturating_add(last.1) == target.pa_page
        {
            last.1 = last.1.saturating_add(1);
        } else {
            va_runs.push((vp, 1, eff, target.pa_page));
        }
    }

    runs.clear();
    dirty_pa_runs.clear();
    let per = prot_table
        .host_page_size()
        .guest_pages_per_host_page()
        .max(1);
    for &(va_start, va_len, eff, pa_start) in va_runs.iter() {
        transitions.clear();
        prot_table.set_range_transitions_into(
            PageIndex::new(va_start),
            va_len,
            Some(eff),
            transitions,
        );
        for tr in transitions.iter() {
            let Some(tr_off) = tr.first.get().checked_mul(hp_bytes) else {
                continue;
            };
            let Some(tr_bytes) = tr.count.checked_mul(hp_bytes) else {
                continue;
            };
            if tr_bytes == 0 {
                continue;
            }
            if let Some(last) = runs.last_mut()
                && last.0.saturating_add(last.1) == tr_off
                && last.2 == tr.new_protect
            {
                last.1 = last.1.saturating_add(tr_bytes);
            } else {
                runs.push((tr_off, tr_bytes, tr.new_protect));
            }
            if tr.new_protect == VmProtect::ReadWrite && per == 1 {
                let sub_pages_off = tr_off
                    .checked_div(GUEST_PAGE_SIZE)
                    .unwrap_or(0)
                    .saturating_sub(va_start);
                let sub_pages = tr_bytes.checked_div(GUEST_PAGE_SIZE).unwrap_or(0);
                let dirty_pa = pa_start
                    .saturating_add(sub_pages_off)
                    .saturating_mul(GUEST_PAGE_SIZE);
                let dirty_len = sub_pages.saturating_mul(GUEST_PAGE_SIZE);
                if dirty_len > 0 {
                    if let Some(last) = dirty_pa_runs.last_mut()
                        && last.0.saturating_add(last.1) == dirty_pa
                    {
                        last.1 = last.1.saturating_add(dirty_len);
                    } else {
                        dirty_pa_runs.push((dirty_pa, dirty_len));
                    }
                }
            } else if tr.new_protect == VmProtect::ReadWrite {
                let dirty_pa = pa_start.saturating_mul(GUEST_PAGE_SIZE);
                let dirty_len = va_len.saturating_mul(GUEST_PAGE_SIZE);
                if dirty_len > 0 {
                    dirty_pa_runs.push((dirty_pa, dirty_len));
                }
            }
        }
    }

    if runs.is_empty() {
        return Ok(());
    }

    for &(run_start, run_len, prot) in runs.iter() {
        match binding
            .arena
            .protect_shared_unlocked(run_start, run_len, prot)
        {
            Ok(true) => {
                protection_updates.fetch_add(1, Ordering::Relaxed);
                record_protect_kind(prot, site);
            }
            Ok(false) => {}
            Err(_) => {
                binding.faulted.store(true, Ordering::Release);
                vm_failures.fetch_add(1, Ordering::Relaxed);
                return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
            }
        }
    }

    for &(pa_aligned, dirty_len) in dirty_pa_runs.iter() {
        device_memory.mark_physical_dirty(GuestPAddr::new(pa_aligned), ByteLen::new(dirty_len));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal fastmem sync helper takes backing, ledger, and counter refs"
)]
fn sync_shared_fastmem_for_physical_range(
    binding: &FastmemBinding,
    device_memory: &DeviceMemory,
    ledger: &PageLedger,
    reserved_pages: &[PageIndex],
    paddr: GuestPAddr,
    len: ByteLen,
    vm_failures: &AtomicU64,
    protection_updates: &AtomicU64,
    site: ProtectSite,
) {
    if !binding.arena.shares_physical_backing() {
        return;
    }
    let Some((start_pa_page, end_pa_page)) = page_span_for_range(paddr, len) else {
        return;
    };
    let count = usize::try_from(end_pa_page.saturating_sub(start_pa_page)).unwrap_or(usize::MAX);
    if count <= 64 {
        let mut stack_pages = [PageIndex::new(0); 64];
        for (i, slot) in stack_pages.iter_mut().take(count).enumerate() {
            *slot = PageIndex::new(start_pa_page.saturating_add(i as u64));
        }
        let _ = sync_shared_fastmem_for_physical_pages(
            binding,
            device_memory,
            ledger,
            reserved_pages,
            stack_pages.get(..count).unwrap_or(&[]),
            vm_failures,
            protection_updates,
            site,
        );
        return;
    }
    let pages: Vec<PageIndex> = (start_pa_page..end_pa_page).map(PageIndex::new).collect();
    let _ = sync_shared_fastmem_for_physical_pages(
        binding,
        device_memory,
        ledger,
        reserved_pages,
        &pages,
        vm_failures,
        protection_updates,
        site,
    );
}

fn remark_shared_fastmem_rw_dirty(
    binding: &FastmemBinding,
    device_memory: &DeviceMemory,
    paddr: GuestPAddr,
    len: ByteLen,
) {
    if !binding.arena.shares_physical_backing() {
        return;
    }
    let Some((start_pa_page, end_pa_page)) = page_span_for_range(paddr, len) else {
        return;
    };
    let Ok(mirror) = binding.mirror.lock() else {
        return;
    };
    // A physical page is dirty-able when any guest page aliasing it is mapped writable.
    let span = end_pa_page.saturating_sub(start_pa_page);
    for (pa_start, count, vas) in mirror.pa_to_vas.pieces(start_pa_page, span) {
        let Some(vas) = vas else {
            continue;
        };
        let mut writable: Vec<(u64, u64)> = Vec::new();
        for &va in &vas.0 {
            for (vpage, n, protect) in mirror
                .prot_table
                .subpage_protection_runs(PageIndex::new(va), count)
            {
                if protect == Some(VmProtect::ReadWrite) {
                    let pa = pa_start.saturating_add(vpage.get().saturating_sub(va));
                    writable.push((pa, n));
                }
            }
        }
        for (pa, n) in merge_page_runs(writable) {
            device_memory.mark_physical_dirty(
                GuestPAddr::new(pa.saturating_mul(GUEST_PAGE_SIZE)),
                ByteLen::new(n.saturating_mul(GUEST_PAGE_SIZE)),
            );
        }
    }
}

fn prevalidate_va_updates(
    va_updates: &[VaProtectionUpdate],
    arena_size: Option<u64>,
) -> Result<(), HostMemoryError> {
    for update in va_updates {
        if update.len.is_zero() {
            return Err(HostMemoryError::EmptyPhysicalRange);
        }
        if (update.va_start.get() & GUEST_PAGE_MASK) != 0
            || (update.len.get() & GUEST_PAGE_MASK) != 0
        {
            return Err(HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(update.va_start.get()),
                len: update.len,
            });
        }
        let Some(end) = update.va_start.checked_add(update.len) else {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(update.va_start.get()),
                len: update.len,
            });
        };
        if let Some(limit) = arena_size
            && end.get() > limit
        {
            return Err(HostMemoryError::PhysicalRangeOutOfBounds {
                paddr: GuestPAddr::new(update.va_start.get()),
                len: update.len,
                dram_bytes: ByteLen::new(limit),
            });
        }
    }
    Ok(())
}

fn rollback_fastmem_ops(
    binding: &FastmemBinding,
    undo_log: &[(u64, u64, VmProtect, VmProtect)],
    rollback_failures: &AtomicU64,
) {
    for &(offset, len, old_protect, new_protect) in undo_log.iter().rev() {
        let res = match (old_protect, new_protect) {
            (VmProtect::NoAccess, _) => binding.arena.uncommit_range(offset, len),
            (old, VmProtect::NoAccess) => binding.arena.commit_range(offset, len, old),
            (old, _) => binding.arena.protect_range(offset, len, old),
        };
        if res.is_err() {
            binding.faulted.store(true, Ordering::Release);
            rollback_failures.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn rollback_prot_table(
    prot_table: &mut HostPageProtectionTable,
    prot_undo: &[(PageIndex, u64, Option<VmProtect>)],
) {
    for &(guest_page, count, prev_protect) in prot_undo.iter().rev() {
        let _ = prot_table.set_range(guest_page, count, prev_protect);
    }
}

fn apply_fastmem_va_updates<'a>(
    binding: &'a FastmemBinding,
    va_updates: &[VaProtectionUpdate],
    vm_failures: &AtomicU64,
    rollback_failures: &AtomicU64,
) -> Result<StagedFastmemCommit<'a>, HostMemoryError> {
    if binding.faulted.load(Ordering::Acquire) {
        return Err(HostMemoryError::FastmemMirrorFaulted);
    }
    let mut mirror = binding
        .mirror
        .lock()
        .map_err(|_| HostMemoryError::GatePoisoned)?;
    let mut prot_undo: Vec<(PageIndex, u64, Option<VmProtect>)> = Vec::new();
    let mut undo_log: Vec<(u64, u64, VmProtect, VmProtect)> = Vec::new();
    let hp_bytes = binding.arena.host_page_size().get();
    for update in va_updates {
        let start_page = PageIndex::new(update.va_start.get() / GUEST_PAGE_SIZE);
        let page_count = update.len.get() / GUEST_PAGE_SIZE;
        let protect = update.perms.map(VmProtect::from_guest_perms);
        let (transitions, old) = mirror.prot_table.set_range(start_page, page_count, protect);
        prot_undo.extend(old);
        for transition in transitions {
            let (Some(offset), Some(len)) = (
                transition.first.get().checked_mul(hp_bytes),
                transition.count.checked_mul(hp_bytes),
            ) else {
                rollback_prot_table(&mut mirror.prot_table, &prot_undo);
                rollback_fastmem_ops(binding, &undo_log, rollback_failures);
                vm_failures.fetch_add(1, Ordering::Relaxed);
                return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
            };
            let res = match (transition.old_protect, transition.new_protect) {
                (VmProtect::NoAccess, next) => binding.arena.commit_range(offset, len, next),
                (_, VmProtect::NoAccess) => binding.arena.uncommit_range(offset, len),
                (_, next) => binding.arena.protect_range(offset, len, next),
            };
            if res.is_err() {
                rollback_prot_table(&mut mirror.prot_table, &prot_undo);
                rollback_fastmem_ops(binding, &undo_log, rollback_failures);
                vm_failures.fetch_add(1, Ordering::Relaxed);
                return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
            }
            undo_log.push((offset, len, transition.old_protect, transition.new_protect));
        }
    }
    Ok(StagedFastmemCommit {
        binding,
        mirror,
        prot_undo,
        undo_log,
    })
}

/// Session-owned host memory coordinator uniting [`DeviceMemory`], [`SessionCoherenceGate`],
/// [`AdmissionGate`], [`GuestAddressTranslator`], [`ProducerLander`], and optional
/// [`FastmemArena`].
pub struct HostMemory<T, L> {
    device_memory: DeviceMemory,
    admission: AdmissionGate,
    gate: SessionCoherenceGate,
    exclusive_monitor: PhysicalExclusiveMonitor,
    /// Write-protect fastmem pages while a core holds a reservation on them.
    trap_reserved_pages: bool,
    fastmem: Option<FastmemBinding>,
    translator: T,
    lander: L,
    max_land_revalidation_retries: u32,
    shutdown_rejected_ops: AtomicU64,
    arm_ro_deferred_live_producer: AtomicU64,
    gate_poison_errors: AtomicU64,
    land_first_retries: AtomicU64,
    producers_kept_away: AtomicU64,
    remap_revalidations: AtomicU64,
    write_log_full_rejections: AtomicU64,
    max_revalidation_retries_exceeded: AtomicU64,
    oversized_pod_heap_allocs: AtomicU64,
    fastmem_protection_updates: AtomicU64,
    fastmem_vm_failures: AtomicU64,
    fastmem_rollback_failures: AtomicU64,
    fastmem_drain_failures: AtomicU64,
    fastmem_cb_diag_enabled: AtomicBool,
    fastmem_cb_unmapped: AtomicU64,
    fastmem_cb_protected: AtomicU64,
    fastmem_cb_marked: AtomicU64,
    preparer: OnceLock<MemoryPreparer>,
    pub(crate) unmapped_accesses: UnmappedAccesses,
    producer_cpu_write_overlay: AtomicBool,
    /// When `true` (single-host non-verify runs), skips enqueuing `CpuWriteLogBank` entries while
    /// preserving writer registration validation and all coherence/epoch updates.
    write_log_discard: AtomicBool,
    write_log_non_empty: AtomicBool,
    /// When `true` (`cpu_accuracy=fast` with inline fastmem exclusives), Dynarmic's own
    /// `ExclusiveMonitor` has already verified and cleared the exclusive reservation before
    /// invoking `MemoryWriteExclusive*` fallback callbacks on protected pages; perform a direct
    /// hardware atomic compare-exchange instead of requiring a Rust `PhysicalExclusiveMonitor`
    /// reservation. An exclusive read makes none either: it would write-protect the page for
    /// a reservation that nobody looks at.
    fastmem_inline_exclusives: AtomicBool,
    producer_write_lands: AtomicU64,
    producer_read_lands: AtomicU64,
    producer_overlay_hits: AtomicU64,
    producer_overlay_fallbacks: AtomicU64,
    /// Global monotonic write-epoch bumped whenever CPU/HLE/GPU/fastmem-disarm writes to guest
    /// physical memory or disarms an `Armed` page (`Lote 3B`).
    pub write_epoch: AtomicU64,
    /// Monotonic write-epoch bumped on every guest physical write EXCEPT tracked GPU inline
    /// constant-buffer batches (`try_write_physical_gpu_inline_cbuf_batch`), allowing
    /// `CbufReadCache` to stay O(1) coherent across unrelated inline cbuf updates while still
    /// observing CPU/HLE/DMA/I2M/landing writes and physical aliases.
    non_inline_write_epoch: AtomicU64,
    /// Moves before the number of a region does, while `write_epoch` moves after.
    begun_write_epoch: AtomicU64,
    settled_write_epoch: AtomicU64,
    /// The same for the numbers of regions whose armed pages are invalidated.
    begun_armed_invalidation_epoch: AtomicU64,
    /// Monotonic mirror of [`PageLedger::armed_invalidation_epoch`], bumped only when a
    /// `PageProtectionState::Armed` page is written, unwatched, or marked GPU producer.
    armed_invalidation_epoch: AtomicU64,
    /// Per-2 MiB physical DRAM region write-epoch table (`[O1]`).
    region_write_epochs: Box<[AtomicU64]>,
    /// Per-2 MiB physical DRAM region write-epoch table bumped only by non-inline writes
    /// (CPU/HLE/DMA/overlay/landing/zero, or inline writes with `bump_non_inline = true`).
    non_inline_region_write_epochs: Box<[AtomicU64]>,
    /// Per-2 MiB physical DRAM region wide non-inline write counter, bumped only by non-inline
    /// writes spanning `> NON_INLINE_FINE_MAX_PAGES` (`> 64 KiB`), paired with
    /// `non_inline_page_buckets` so 4 KiB-page checks avoid 2 MiB false sharing and wide loops.
    non_inline_region_wide_epochs: Box<[AtomicU32]>,
    /// Direct-mapped 8192-bucket (`32 KiB`, collision-free across 32 MiB) per-4 KiB-page
    /// non-inline write counter, bumped for non-inline writes spanning `<= 16` pages (`<= 64 KiB`).
    non_inline_page_buckets: Box<[AtomicU32]>,
    /// Per-2 MiB physical DRAM region armed-invalidation mirror of
    /// [`PageLedger::region_armed_invalidation_epoch`].
    region_armed_invalidation_epochs: Box<[AtomicU64]>,
    /// Per-64 KiB physical DRAM sub-region armed-invalidation mirror of
    /// [`PageLedger::subregion_armed_invalidation_epoch`]. Updated with `Release` BEFORE
    /// `region_armed_invalidation_epochs` and `armed_invalidation_epoch`.
    subregion_armed_invalidation_epochs: Box<[AtomicU32]>,
    /// Lock-free per-4 KiB guest page mirror of [`PageLedger::packed_page_stamp`]: bits `0..62`
    /// hold `ContentEpoch`, bit 63 (`PAGE_STAMP_GPU_DIRTY_BIT`) flags active GPU ownership
    /// without a `stamped_beside_producer` exemption and bit 62 (`PAGE_STAMP_CLOSED_BIT`) a page
    /// that is written with the gate only. Updated before epoch bumps and on [`GateGuard`] drop.
    page_stamp_mirror: PageStampMirror,
    /// The clock of the ledger, for the writes that do not take the gate.
    content_epochs: ContentEpochClock,
    /// See [`Self::set_ungated_inline_writes`].
    ungated_inline_writes: AtomicBool,
    ungated_inline_write_batches: AtomicU64,
    gated_inline_write_batches: AtomicU64,
    open_cpu_reads: AtomicU64,
    gated_cpu_reads: AtomicU64,
    pages_opened_for_cpu: AtomicU64,
    /// `ReadTrapMode::Verify` compares what is read, which only the holder of the gate can do.
    has_verified_reads: bool,
    /// [`Self::begun_write_epoch`] and [`Self::settled_write_epoch`] have the writes under the
    /// gate, of which one ends before the next begins, and these the others (split into inline vs
    /// non-inline so `constants_ahead` does not spuriously reject draws during inline cbuf writes).
    begun_ungated_write_epoch: AtomicU64,
    settled_ungated_write_epoch: AtomicU64,
    begun_ungated_ni_write_epoch: AtomicU64,
    settled_ungated_ni_write_epoch: AtomicU64,
}

/// RAII wrapper around the `SessionCoherenceGate` guard guaranteeing that any dirty
/// [`PageLedger::packed_page_stamp`] ranges are flushed to `page_stamp_mirror` before releasing
/// the lock, even on early returns.
pub(crate) struct GateGuard<'a> {
    guard: MutexGuard<'a, CoherenceState>,
    page_stamp_mirror: &'a PageStampMirror,
    /// Frame trace of a long hold. Declared after `guard`, so its time ends once the gate is free
    /// and writing the event keeps nobody waiting.
    _held: viberden_frame_trace::Slow,
}

/// A wait for the gate shorter than this leaves no event in the frame trace.
const GATE_WAIT_TRACED_NS: u64 = 3_000;
/// A hold of the gate shorter than this leaves no event in the frame trace.
const GATE_HOLD_TRACED_NS: u64 = 5_000;

impl std::ops::Deref for GateGuard<'_> {
    type Target = CoherenceState;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl std::ops::DerefMut for GateGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl Drop for GateGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        sync_page_stamp_mirror_slice(&mut self.guard.ledger, self.page_stamp_mirror);
        debug_assert!(!self.guard.ledger.has_dirty_stamp_ranges());
    }
}

#[inline]
fn sync_page_stamp_mirror_slice(ledger: &mut PageLedger, mirror: &PageStampMirror) {
    if !ledger.has_dirty_stamp_ranges() {
        return;
    }
    ledger.flush_dirty_page_stamps_into_mirror(mirror);
}

impl<T, L> HostMemory<T, L> {
    /// Allocates physical guest DRAM per `config` and constructs a clean session [`HostMemory`].
    pub fn new(
        config: HostMemoryConfig,
        translator: T,
        lander: L,
    ) -> Result<Self, HostMemoryError> {
        let device_memory = DeviceMemory::new_aligned(config.dram_bytes, config.host_page_size)?;
        Self::with_device_memory(device_memory, config, translator, lander)
    }

    /// Constructs a [`HostMemory`] from a pre-allocated [`DeviceMemory`] and `config`.
    pub fn with_device_memory(
        device_memory: DeviceMemory,
        config: HostMemoryConfig,
        translator: T,
        lander: L,
    ) -> Result<Self, HostMemoryError> {
        Self::build(device_memory, config, translator, lander, None)
    }

    /// Constructs a [`HostMemory`] from `config`, a pre-allocated [`DeviceMemory`], and an
    /// attached [`FastmemArena`] for active JIT fastmem execution (`[B6]`, `D21`).
    ///
    /// Fails closed with [`HostMemoryError::FastmemSharedBackingUnsupported`] when `arena` does
    /// not share physical backing with [`DeviceMemory`], or [`HostMemoryError::InvalidAlignment`]
    /// when `arena.host_page_size()` differs from `config.host_page_size`.
    pub fn with_fastmem(
        config: HostMemoryConfig,
        device_mem: DeviceMemory,
        translator: T,
        lander: L,
        arena: Arc<FastmemArena>,
    ) -> Result<Self, HostMemoryError> {
        if !arena.shares_physical_backing() {
            return Err(HostMemoryError::FastmemSharedBackingUnsupported);
        }
        Self::with_protection_mirror(config, device_mem, translator, lander, arena)
    }

    /// Constructs a [`HostMemory`] from `config`, a pre-allocated [`DeviceMemory`], and a
    /// [`crate::FastmemBackingMode::ProtectionMirrorOnly`] [`FastmemArena`] for OS
    /// protection-table mirroring while keeping all RAM access on software translation
    /// (`DeviceMemory` + `HostCpuMemoryAdapter`, `[B6]`, `[D30]`).
    ///
    /// Fails closed with [`HostMemoryError::InvalidAlignment`] when `arena.host_page_size()`
    /// differs from `config.host_page_size`.
    pub fn with_protection_mirror(
        config: HostMemoryConfig,
        device_mem: DeviceMemory,
        translator: T,
        lander: L,
        arena: Arc<FastmemArena>,
    ) -> Result<Self, HostMemoryError> {
        if arena.host_page_size() != config.host_page_size {
            return Err(HostMemoryError::InvalidAlignment {
                align: arena.host_page_size(),
            });
        }
        Self::mirrored(config, device_mem, translator, lander, arena)
    }

    /// The pages of `arena` may be smaller than those of the ledger, so that a test sees each part
    /// of a large host page by itself.
    pub(crate) fn mirrored(
        config: HostMemoryConfig,
        device_mem: DeviceMemory,
        translator: T,
        lander: L,
        arena: Arc<FastmemArena>,
    ) -> Result<Self, HostMemoryError> {
        let prot_table = HostPageProtectionTable::new(arena.host_page_size());
        Self::build(
            device_mem,
            config,
            translator,
            lander,
            Some(FastmemBinding {
                arena,
                mirror: Mutex::new(FastmemMirrorState::new(prot_table)),
                faulted: AtomicBool::new(false),
            }),
        )
    }

    /// Declares that one host thread executes every guest core.
    ///
    /// Trapping fastmem stores to a reserved page exists to catch another core racing an
    /// `LDXR`/`STXR` pair. With a single executor the only fastmem store that can land in between
    /// comes from the reserving core, which leaves the reservation alone architecturally; thread
    /// switches clear it explicitly and every slower writer clears it through the monitor. The trap
    /// would only add two protection system calls to each guest atomic.
    #[must_use]
    pub fn with_single_cpu_executor(mut self) -> Self {
        self.trap_reserved_pages = false;
        self
    }

    fn trapped_reservation_pages(&self) -> Vec<PageIndex> {
        if self.trap_reserved_pages {
            self.exclusive_monitor.snapshot_reserved_pages()
        } else {
            Vec::new()
        }
    }

    fn build(
        device_memory: DeviceMemory,
        config: HostMemoryConfig,
        translator: T,
        lander: L,
        fastmem: Option<FastmemBinding>,
    ) -> Result<Self, HostMemoryError> {
        let region_count =
            usize::try_from(device_memory.len().get().div_ceil(REGION_WRITE_EPOCH_BYTES))
                .unwrap_or(1)
                .max(1);
        let region_write_epochs = (0..region_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let non_inline_region_write_epochs = (0..region_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let non_inline_region_wide_epochs = (0..region_count)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let non_inline_page_buckets = (0..NON_INLINE_PAGE_BUCKETS)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let region_armed_invalidation_epochs = (0..region_count)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let total_guest_pages = device_memory.total_guest_pages();
        let subregion_count = usize::try_from(total_guest_pages.div_ceil(16))
            .unwrap_or(1)
            .max(1);
        let subregion_armed_invalidation_epochs = (0..subregion_count)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let page_stamp_count = usize::try_from(total_guest_pages).map_err(|_| {
            HostMemoryError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(0),
                len: device_memory.len(),
            }
        })?;
        let page_stamp_mirror = PageStampMirror::new(page_stamp_count);
        let ledger = PageLedger::new(total_guest_pages, config.host_page_size, config.rewatch)?;
        let content_epochs = ledger.content_epoch_clock();
        let write_log = CpuWriteLogBank::new(
            config.write_log_max_writers,
            config.write_log_capacity_per_writer,
        )?;
        let state = CoherenceState {
            ledger,
            write_log,
            write_log_capacity_per_writer: config.write_log_capacity_per_writer,
            read_trap_mode: config.read_trap_mode,
            current_frame_id: None,
            scratch_pool: ProducerScratchPool::new(config.write_log_max_writers),
            open_producers: BTreeSet::new(),
            unprotected_reports: std::collections::BTreeMap::new(),
            unprotected_report_pages: std::collections::BTreeMap::new(),
        };
        Ok(Self {
            device_memory,
            admission: AdmissionGate::new(),
            gate: SessionCoherenceGate::new(state),
            exclusive_monitor: PhysicalExclusiveMonitor::new(DEFAULT_EXCLUSIVE_PROCESSORS),
            trap_reserved_pages: true,
            fastmem,
            translator,
            lander,
            max_land_revalidation_retries: config.max_land_revalidation_retries,
            shutdown_rejected_ops: AtomicU64::new(0),
            arm_ro_deferred_live_producer: AtomicU64::new(0),
            gate_poison_errors: AtomicU64::new(0),
            land_first_retries: AtomicU64::new(0),
            producers_kept_away: AtomicU64::new(0),
            remap_revalidations: AtomicU64::new(0),
            write_log_full_rejections: AtomicU64::new(0),
            max_revalidation_retries_exceeded: AtomicU64::new(0),
            oversized_pod_heap_allocs: AtomicU64::new(0),
            fastmem_protection_updates: AtomicU64::new(0),
            fastmem_vm_failures: AtomicU64::new(0),
            fastmem_rollback_failures: AtomicU64::new(0),
            fastmem_drain_failures: AtomicU64::new(0),
            fastmem_cb_diag_enabled: AtomicBool::new(cfg!(test)),
            fastmem_cb_unmapped: AtomicU64::new(0),
            fastmem_cb_protected: AtomicU64::new(0),
            fastmem_cb_marked: AtomicU64::new(0),
            preparer: OnceLock::new(),
            unmapped_accesses: UnmappedAccesses::default(),
            producer_cpu_write_overlay: AtomicBool::new(false),
            write_log_discard: AtomicBool::new(false),
            write_log_non_empty: AtomicBool::new(false),
            fastmem_inline_exclusives: AtomicBool::new(false),
            producer_write_lands: AtomicU64::new(0),
            producer_read_lands: AtomicU64::new(0),
            producer_overlay_hits: AtomicU64::new(0),
            producer_overlay_fallbacks: AtomicU64::new(0),
            write_epoch: AtomicU64::new(0),
            non_inline_write_epoch: AtomicU64::new(0),
            begun_write_epoch: AtomicU64::new(0),
            settled_write_epoch: AtomicU64::new(0),
            begun_armed_invalidation_epoch: AtomicU64::new(0),
            armed_invalidation_epoch: AtomicU64::new(0),
            region_write_epochs,
            non_inline_region_write_epochs,
            non_inline_region_wide_epochs,
            non_inline_page_buckets,
            region_armed_invalidation_epochs,
            subregion_armed_invalidation_epochs,
            page_stamp_mirror,
            content_epochs,
            ungated_inline_writes: AtomicBool::new(false),
            ungated_inline_write_batches: AtomicU64::new(0),
            gated_inline_write_batches: AtomicU64::new(0),
            open_cpu_reads: AtomicU64::new(0),
            gated_cpu_reads: AtomicU64::new(0),
            pages_opened_for_cpu: AtomicU64::new(0),
            has_verified_reads: config.read_trap_mode == ReadTrapMode::Verify,
            begun_ungated_write_epoch: AtomicU64::new(0),
            settled_ungated_write_epoch: AtomicU64::new(0),
            begun_ungated_ni_write_epoch: AtomicU64::new(0),
            settled_ungated_ni_write_epoch: AtomicU64::new(0),
        })
    }

    /// Configures whether inline fastmem exclusives (`VIBERDEN_CFG_FASTMEM_EXCLUSIVE_ACCESS`)
    /// own exclusive reservations in Dynarmic's monitor, so `write_exclusive` fallbacks perform a
    /// direct hardware atomic compare-exchange against `DeviceMemory`.
    pub fn set_fastmem_inline_exclusives(&self, enabled: bool) {
        self.fastmem_inline_exclusives
            .store(enabled, Ordering::Release);
    }

    /// Returns the attached active fastmem [`FastmemArena`] only when it shares physical DRAM
    /// backing with [`DeviceMemory`] (`[B6]`). Returns `None` when unattached or in
    /// protection-mirror-only mode.
    #[must_use]
    pub fn fastmem_arena(&self) -> Option<&Arc<FastmemArena>> {
        self.fastmem
            .as_ref()
            .filter(|binding| binding.arena.shares_physical_backing())
            .map(|binding| &binding.arena)
    }

    #[inline]
    pub(crate) fn classify_fastmem_callback(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        is_write: bool,
    ) -> Option<FastmemAccessCause> {
        if !self.fastmem_cb_diag_enabled.load(Ordering::Relaxed) {
            return None;
        }
        self.fastmem_arena()
            .map(|arena| arena.classify_access(addr.get(), len.get(), is_write))
    }

    pub(crate) fn record_fastmem_callback(&self, cause: FastmemAccessCause) {
        let counter = match cause {
            FastmemAccessCause::Unmapped => &self.fastmem_cb_unmapped,
            FastmemAccessCause::Protected => &self.fastmem_cb_protected,
            FastmemAccessCause::Marked => &self.fastmem_cb_marked,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// From now on the guest CPU reads zeros from an address that the game never mapped, and its
    /// writes there go nowhere, instead of ending the game. `sink` hears of each one.
    pub fn pass_unmapped_accesses(&self, sink: UnmappedAccessSink) {
        self.unmapped_accesses.pass_to(sink);
    }

    /// Enables or disables the relaxed CPU-write overlay path over live GPU `Producer` pages.
    pub fn set_producer_cpu_write_overlay(&self, enabled: bool) {
        self.producer_cpu_write_overlay
            .store(enabled, Ordering::Release);
    }

    #[must_use]
    pub fn producer_cpu_write_overlay(&self) -> bool {
        self.producer_cpu_write_overlay.load(Ordering::Acquire)
    }

    /// Returns `(read_lands, write_lands, overlay_hits, overlay_fallbacks)`.
    #[must_use]
    pub fn producer_access_diag(&self) -> (u64, u64, u64, u64) {
        (
            self.producer_read_lands.load(Ordering::Relaxed),
            self.producer_write_lands.load(Ordering::Relaxed),
            self.producer_overlay_hits.load(Ordering::Relaxed),
            self.producer_overlay_fallbacks.load(Ordering::Relaxed),
        )
    }

    /// Returns the optional [`FastmemArena`] attached for OS protection-table mirroring
    /// (`[B6]`, `[D30]`).
    #[must_use]
    pub fn protection_mirror(&self) -> Option<&Arc<FastmemArena>> {
        self.fastmem.as_ref().map(|binding| &binding.arena)
    }

    /// Returns the active fastmem base pointer only when a shared-backing [`FastmemArena`] is
    /// attached (`[B6]`). Fails closed with [`HostMemoryError::FastmemSharedBackingUnsupported`]
    /// otherwise.
    pub fn active_fastmem_arena_ptr(&self) -> Result<*mut c_void, HostMemoryError> {
        let Some(arena) = self.fastmem_arena() else {
            return Err(HostMemoryError::FastmemSharedBackingUnsupported);
        };
        arena
            .active_fastmem_ptr()
            .map_err(|_| HostMemoryError::FastmemSharedBackingUnsupported)
    }

    /// Returns `true` if the attached protection-mirror arena entered a faulted state after a
    /// failed virtual-memory rollback (`[B2]`, `[D29]`).
    #[must_use]
    pub fn is_fastmem_mirror_faulted(&self) -> bool {
        self.fastmem
            .as_ref()
            .is_some_and(|binding| binding.faulted.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(crate) fn mark_fastmem_mirror_faulted_for_test(&self) {
        if let Some(binding) = &self.fastmem {
            binding.faulted.store(true, Ordering::Release);
        }
    }

    /// Returns the current [`AdmissionState`].
    #[must_use]
    pub fn admission_state(&self) -> AdmissionState {
        self.admission.state()
    }

    /// Returns `true` when the admission gate is [`AdmissionState::Open`] (`[D1]`).
    #[must_use]
    pub fn is_accepting_ops(&self) -> bool {
        self.admission.is_accepting()
    }

    /// Transitions `Open -> Closing`, rejecting all subsequent reads, writes, and mapping changes.
    pub fn begin_shutdown(&self) {
        self.admission.begin_shutdown();
    }

    /// Waits for all admitted in-flight operations to finish, transitions to `Drained`, and
    /// disarms any active host pages in the attached [`FastmemArena`] (`D21`).
    ///
    /// A core in the middle of an ungated read (`read_open_page`) is not waited for: it
    /// changes nothing, and the memory is there for as long as `self`. Whoever needs the cores to
    /// have stopped, like a save state, stops them first.
    pub fn drain_and_close(&self) {
        self.admission.drain_and_close();
        if let Some(binding) = &self.fastmem {
            match binding.mirror.lock() {
                Ok(mut mirror) => {
                    let hp_bytes = binding.arena.host_page_size().get();
                    let active_runs = mirror.prot_table.clear_and_drain_active_runs();
                    if binding.arena.shares_physical_backing() {
                        let gran = binding.arena.view_granularity().max(1);
                        let mut granule_runs = Vec::new();
                        for (first, count) in active_runs {
                            let start = first.get().saturating_mul(hp_bytes);
                            let end = start.saturating_add(count.saturating_mul(hp_bytes));
                            let g0 = start.checked_div(gran).unwrap_or(0);
                            granule_runs.push((g0, end.div_ceil(gran).saturating_sub(g0)));
                        }
                        let runs = merge_page_runs(granule_runs);
                        let granules = runs.iter().map(|(_, count)| *count).sum();
                        // Every view whole and once: cutting a run out of a multi-GiB view remaps and
                        // reprotects all of its rest, page by page, which took seconds.
                        let all = binding.arena.arena_size();
                        let outcome = if binding.arena.unmap_physical_range(0, all).is_ok() {
                            &self.fastmem_protection_updates
                        } else {
                            &self.fastmem_drain_failures
                        };
                        outcome.fetch_add(granules, Ordering::Relaxed);
                        mirror.va_mappings.clear();
                        mirror.pa_to_vas.clear();
                    } else {
                        for (first, count) in active_runs {
                            if let (Some(offset), Some(len)) = (
                                first.get().checked_mul(hp_bytes),
                                count.checked_mul(hp_bytes),
                            ) && binding.arena.uncommit_range(offset, len).is_ok()
                            {
                                self.fastmem_protection_updates
                                    .fetch_add(count, Ordering::Relaxed);
                            } else {
                                self.fastmem_drain_failures
                                    .fetch_add(count, Ordering::Relaxed);
                            }
                        }
                    }
                }
                Err(_) => {
                    self.fastmem_drain_failures.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Updates the active frame identifier forwarded to `PageLedger::record_guest_ram_write`.
    pub fn set_current_frame_id(&self, frame_id: Option<FrameId>) -> Result<(), HostMemoryError> {
        let mut state = self.lock_gate()?;
        state.current_frame_id = frame_id;
        Ok(())
    }

    /// Advances the active frame identifier and ages tracked `Volatile` pages under
    /// [`PageRewatchConfig::Learned`], syncing fastmem protections if any page demotes.
    pub fn advance_frame_id(&self, frame_id: FrameId) -> Result<(), HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;
        state.current_frame_id = Some(frame_id);
        state
            .ledger
            .sync_volatile_pages_from_mirror(&self.page_stamp_mirror, frame_id);
        let (demoted_pages, batch) = state.ledger.advance_frame(frame_id);
        if !demoted_pages.is_empty() {
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
        }
        if !batch.is_empty()
            && !demoted_pages.is_empty()
            && let Some(binding) = &self.fastmem
        {
            let reserved_pages = self.trapped_reservation_pages();
            let _ = sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &demoted_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::ExclOther,
            );
        }
        Ok(())
    }

    /// Registers `writer` in both `CpuWriteLogBank` and `ProducerScratchPool`.
    pub fn register_writer(&self, writer: WriterId) -> Result<(), HostMemoryError> {
        let mut state = self.lock_gate()?;
        state.write_log.register_writer(writer)?;
        if let Err(err) = state.scratch_pool.register(writer) {
            let _ = state.write_log.unregister_writer(writer);
            return Err(err);
        }
        Ok(())
    }

    /// Unregisters `writer` (rejects if a producer view for `writer` is currently open or if
    /// unconsumed write-log entries remain for `writer`, `[B7]`).
    pub fn unregister_writer(&self, writer: WriterId) -> Result<(), HostMemoryError> {
        let mut state = self.lock_gate()?;
        if state.open_producers.contains(&writer) {
            return Err(HostMemoryError::ProducerAlreadyOpen(writer));
        }
        let pending = state.write_log.queue_len(writer)?;
        if pending > 0 {
            return Err(HostMemoryError::WriterHasPendingWrites {
                writer,
                pending_entries: pending,
            });
        }
        let _ = state.write_log.unregister_writer(writer)?;
        state.scratch_pool.unregister(writer)
    }

    /// Returns the global monotonic write-epoch counter (`Lote 3B`).
    #[must_use]
    pub fn global_write_epoch(&self) -> u64 {
        self.write_epoch.load(Ordering::Acquire)
    }

    /// Returns the monotonic write-epoch bumped on all guest RAM writes except tracked GPU inline
    /// constant-buffer batches (`try_write_physical_gpu_inline_cbuf_batch`).
    #[must_use]
    pub fn non_inline_write_epoch(&self) -> u64 {
        self.non_inline_write_epoch.load(Ordering::Acquire)
    }

    /// Counts writes before the number of any region moves for them. Whoever read the numbers of
    /// regions knows from it whether they count a write that began since an earlier look: the
    /// epochs of whole memory only move after the regions.
    #[must_use]
    pub fn begun_write_epoch(&self) -> u64 {
        let gated = self.begun_write_epoch.load(Ordering::Acquire);
        gated
            .wrapping_add(self.begun_ungated_write_epoch.load(Ordering::Acquire))
            .wrapping_add(self.begun_ungated_ni_write_epoch.load(Ordering::Acquire))
    }

    /// How many of the writes of [`Self::begun_write_epoch`] all epochs tell of. Neither part of
    /// it ever passes its part there, so whoever reads this first and then finds the same number
    /// there knows that both parts are the same.
    #[must_use]
    pub fn settled_write_epoch(&self) -> u64 {
        let gated = self.settled_write_epoch.load(Ordering::Acquire);
        gated
            .wrapping_add(self.settled_ungated_write_epoch.load(Ordering::Acquire))
            .wrapping_add(self.settled_ungated_ni_write_epoch.load(Ordering::Acquire))
    }

    /// Like [`Self::begun_write_epoch`], excluding ungated inline constant-buffer batches that
    /// never modify non-inline region or per-page epochs.
    #[must_use]
    pub fn begun_non_inline_write_epoch(&self) -> u64 {
        let gated = self.begun_write_epoch.load(Ordering::Acquire);
        gated.wrapping_add(self.begun_ungated_ni_write_epoch.load(Ordering::Acquire))
    }

    /// Like [`Self::settled_write_epoch`], paired with [`Self::begun_non_inline_write_epoch`].
    #[must_use]
    pub fn settled_non_inline_write_epoch(&self) -> u64 {
        let gated = self.settled_write_epoch.load(Ordering::Acquire);
        gated.wrapping_add(self.settled_ungated_ni_write_epoch.load(Ordering::Acquire))
    }

    /// Like [`Self::begun_write_epoch`], for
    /// [`Self::physical_region_armed_invalidation_epoch`].
    #[must_use]
    pub fn begun_armed_invalidation_epoch(&self) -> u64 {
        self.begun_armed_invalidation_epoch.load(Ordering::Acquire)
    }

    #[inline]
    fn bump_all_write_epochs(&self) {
        // The epoch of all writes is the last one that a write moves: whoever read it before the
        // others and finds one of them as it was may take it over.
        self.non_inline_write_epoch.fetch_add(1, Ordering::Release);
        self.bump_write_epoch();
    }

    #[inline]
    fn bump_write_epoch(&self) {
        self.write_epoch.fetch_add(1, Ordering::Release);
        // The gate is held from the begin of a gated write on, so that these are all told of.
        let begun = self.begun_write_epoch.load(Ordering::Relaxed);
        self.settled_write_epoch.store(begun, Ordering::Release);
    }

    /// Enables or disables discarding per-writer `CpuWriteLogBank` entries for single-host
    /// non-verify runs that never consume the write log.
    pub fn set_write_log_discard(&self, discard: bool) {
        self.write_log_discard.store(discard, Ordering::Release);
    }

    /// Returns the monotonic epoch bumped only when a `PageProtectionState::Armed` page is
    /// invalidated (written, unwatched, or claimed by a GPU producer).
    #[must_use]
    pub fn armed_invalidation_epoch(&self) -> u64 {
        self.armed_invalidation_epoch.load(Ordering::Acquire)
    }

    #[inline]
    fn sync_armed_invalidation_epoch(&self, ledger: &mut PageLedger) {
        sync_page_stamp_mirror_slice(ledger, &self.page_stamp_mirror);
        let next = ledger.armed_invalidation_epoch();
        if self.armed_invalidation_epoch.load(Ordering::Relaxed) != next {
            (self.begun_armed_invalidation_epoch).store(next, Ordering::Release);
            // Publish fine 64 KiB sub-regions BEFORE coarse 2 MiB regions BEFORE global armed
            // epoch so lock-free readers checking `armed -> region -> subregion` never miss a
            // concurrent invalidation (sound on weak ARM64 and x86-64).
            for (sub, ep) in ledger.drain_dirty_armed_subregions() {
                if let Some(slot) = self.subregion_armed_invalidation_epochs.get(sub) {
                    slot.store(ep, Ordering::Release);
                }
            }
            for (reg, ep) in ledger.drain_dirty_armed_regions() {
                if let Some(slot) = self.region_armed_invalidation_epochs.get(reg) {
                    slot.store(ep, Ordering::Release);
                }
            }
            self.armed_invalidation_epoch.store(next, Ordering::Release);
        }
    }

    /// Returns the monotonic write-epoch counter for 2 MiB physical region `region_idx`,
    /// or `None` if `region_idx` is out of bounds.
    #[inline]
    #[must_use]
    pub fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
        self.region_write_epochs
            .get(region_idx)
            .map(|slot| slot.load(Ordering::Acquire))
    }

    /// Returns the monotonic non-inline write-epoch counter for 2 MiB physical region `region_idx`,
    /// bumped only by non-inline writes (or inline writes with `bump_non_inline = true`).
    #[inline]
    #[must_use]
    pub fn physical_region_non_inline_write_epoch(&self, region_idx: usize) -> Option<u64> {
        self.non_inline_region_write_epochs
            .get(region_idx)
            .map(|slot| slot.load(Ordering::Acquire))
    }

    /// Returns the raw slice of per-2 MiB-region non-inline write epoch atomics so hot batch
    /// verifiers can hoist the slice pointer once outside per-window loops.
    #[inline]
    #[must_use]
    pub fn non_inline_region_write_epochs_slice(&self) -> &[AtomicU64] {
        &self.non_inline_region_write_epochs
    }

    /// Lock-free per-4 KiB-page non-inline write epoch combining the 2 MiB wide-write counter
    /// (upper 32 bits) and the 8192-bucket fine page counter (lower 32 bits).
    ///
    /// Changes on every non-inline write touching `page`, while ignoring inline writes and
    /// `<= 64 KiB` non-inline writes to unrelated pages in the same 2 MiB region.
    #[inline]
    #[must_use]
    pub fn physical_page_non_inline_write_epoch(&self, page: u64) -> Option<u64> {
        let region = usize::try_from(page >> 9).ok()?;
        let wide = self
            .non_inline_region_wide_epochs
            .get(region)?
            .load(Ordering::Acquire);
        let bucket = usize::try_from(page).ok()? & NON_INLINE_PAGE_BUCKET_MASK;
        let fine = self
            .non_inline_page_buckets
            .get(bucket)?
            .load(Ordering::Acquire);
        Some((u64::from(wide) << 32) | u64::from(fine))
    }

    /// Captures the shared 2 MiB wide non-inline epoch and up to 16 per-4 KiB-page fine bucket
    /// epochs covering `[phys, phys + len)` when all pages lie in one 2 MiB region.
    #[inline]
    #[must_use]
    pub fn capture_non_inline_page_epochs(
        &self,
        phys: u64,
        len: u64,
        out_fines: &mut [u32; 16],
    ) -> (u32, u8) {
        if len == 0 {
            return (0, 0);
        }
        let end = phys.saturating_add(len.saturating_sub(1));
        let region = match usize::try_from(phys >> REGION_WRITE_EPOCH_SHIFT) {
            Ok(r) if (phys >> REGION_WRITE_EPOCH_SHIFT) == (end >> REGION_WRITE_EPOCH_SHIFT) => r,
            _ => return (0, 0),
        };
        let Some(wide_slot) = self.non_inline_region_wide_epochs.get(region) else {
            return (0, 0);
        };
        let p0 = phys >> 12;
        let p1 = end >> 12;
        let count_u64 = p1.saturating_sub(p0).saturating_add(1);
        if count_u64 == 0 || count_u64 > 16 {
            return (0, 0);
        }
        let wide = wide_slot.load(Ordering::Acquire);
        let count = usize::try_from(count_u64).unwrap_or(0);
        let buckets = &self.non_inline_page_buckets;
        for (i, dst) in out_fines.iter_mut().take(count).enumerate() {
            let bucket = usize::try_from(p0.wrapping_add(i as u64)).unwrap_or(0)
                & NON_INLINE_PAGE_BUCKET_MASK;
            let Some(slot) = buckets.get(bucket) else {
                return (0, 0);
            };
            *dst = slot.load(Ordering::Acquire);
        }
        (wide, u8::try_from(count).unwrap_or(0))
    }

    /// Returns `true` iff the 2 MiB wide epoch and all `fines` bucket epochs for pages starting at
    /// `phys >> 12` still match live non-inline epochs.
    #[inline]
    #[must_use]
    pub fn non_inline_page_epochs_match(&self, phys: u64, wide: u32, fines: &[u32]) -> bool {
        if fines.is_empty() {
            return false;
        }
        let Ok(region) = usize::try_from(phys >> REGION_WRITE_EPOCH_SHIFT) else {
            return false;
        };
        let Some(wide_slot) = self.non_inline_region_wide_epochs.get(region) else {
            return false;
        };
        if wide_slot.load(Ordering::Acquire) != wide {
            return false;
        }
        let p0 = phys >> 12;
        let buckets = &self.non_inline_page_buckets;
        if let &[exp] = fines {
            let bucket = usize::try_from(p0).unwrap_or(0) & NON_INLINE_PAGE_BUCKET_MASK;
            return buckets
                .get(bucket)
                .is_some_and(|slot| slot.load(Ordering::Acquire) == exp);
        }
        for (i, &exp) in fines.iter().enumerate() {
            let bucket = usize::try_from(p0.wrapping_add(i as u64)).unwrap_or(0)
                & NON_INLINE_PAGE_BUCKET_MASK;
            if !buckets
                .get(bucket)
                .is_some_and(|slot| slot.load(Ordering::Acquire) == exp)
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` iff `[phys, phys + len)` spans `1..=16` valid 4 KiB pages and none has
    /// `PAGE_STAMP_GPU_DIRTY_BIT` set in `PageStampMirror`.
    #[inline]
    #[must_use]
    pub fn all_pages_gpu_clean(&self, phys: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let p0 = phys >> 12;
        let p1 = phys.saturating_add(len.saturating_sub(1)) >> 12;
        if p1.saturating_sub(p0) >= 16 {
            return false;
        }
        let mut pg = p0;
        while pg <= p1 {
            let Some(st) = self.page_stamp_mirror.stamp(pg) else {
                return false;
            };
            if (st & viberden_memory_model::PAGE_STAMP_GPU_DIRTY_BIT) != 0 {
                return false;
            }
            pg = pg.saturating_add(1);
        }
        true
    }

    /// Returns `true` iff `[phys, phys + len)` spans `1..=16` valid 4 KiB pages and every page
    /// currently has `PAGE_STAMP_CLOSED_BIT` set and `PAGE_STAMP_GPU_DIRTY_BIT` clear in
    /// `PageStampMirror` (i.e. host PTE is `PAGE_READONLY` or `NoAccess`, so no fastmem CPU write
    /// can succeed without faulting and advancing `region_armed_invalidation_epochs`).
    #[inline]
    #[must_use]
    pub fn all_pages_armed_ro(&self, phys: u64, len: u64) -> bool {
        self.pages_stamp_state(phys, len) == 2
    }

    /// Single-pass lock-free inspection of `PageStampMirror` across `[phys, phys + len)` (`1..=16`
    /// 4 KiB pages):
    /// - `0`: empty/out-of-range/`>16` pages or at least one page has `PAGE_STAMP_GPU_DIRTY_BIT`.
    /// - `1`: every page is GPU-clean (`GPU_DIRTY_BIT == 0`), at least one is unarmed (`CLOSED_BIT == 0`).
    /// - `2`: every page is GPU-clean AND armed (`CLOSED_BIT == 1`, host PTE `RO` or `NoAccess`).
    #[inline]
    #[must_use]
    pub fn pages_stamp_state(&self, phys: u64, len: u64) -> u8 {
        if len == 0 {
            return 1;
        }
        let p0 = phys >> 12;
        let p1 = phys.saturating_add(len.saturating_sub(1)) >> 12;
        if p1.saturating_sub(p0) >= 16 {
            return 0;
        }
        let dirty_bit = viberden_memory_model::PAGE_STAMP_GPU_DIRTY_BIT;
        let closed_bit = viberden_memory_model::PAGE_STAMP_CLOSED_BIT;
        let mut all_closed = true;
        let mut pg = p0;
        while pg <= p1 {
            let Some(raw) = self.page_stamp_mirror.raw_stamp(pg) else {
                return 0;
            };
            if (raw & dirty_bit) != 0 {
                return 0;
            }
            if (raw & closed_bit) == 0 {
                all_closed = false;
            }
            pg = pg.saturating_add(1);
        }
        if all_closed { 2 } else { 1 }
    }

    /// Lock-free filter over `(page, expected_epoch)` pairs: appends `page` to `out_still_clean`
    /// iff its `PageStampMirror` raw stamp currently proves `GPU_DIRTY_BIT == 0`,
    /// `CLOSED_BIT == 1` (`PageProtectionState::Armed`, zero active producers), and
    /// `content_epoch == expected_epoch`.
    pub fn filter_still_armed_at_epochs(
        &self,
        checks: &[(PageIndex, ContentEpoch)],
        out_still_clean: &mut Vec<PageIndex>,
    ) {
        let ep_mask = viberden_memory_model::PAGE_STAMP_EPOCH_MASK;
        let mask = viberden_memory_model::PAGE_STAMP_GPU_DIRTY_BIT
            | viberden_memory_model::PAGE_STAMP_CLOSED_BIT
            | ep_mask;
        let closed = viberden_memory_model::PAGE_STAMP_CLOSED_BIT;
        for &(pg, ep) in checks {
            let Some(raw) = self.page_stamp_mirror.raw_stamp(pg.get()) else {
                continue;
            };
            if (raw & mask) == (closed | (ep.get() & ep_mask)) {
                out_still_clean.push(pg);
            }
        }
    }

    #[inline]
    fn bump_non_inline_fine_or_wide(&self, start: u64, end_incl: u64) {
        let start_page = start >> 12;
        let end_page = end_incl >> 12;
        if end_page.saturating_sub(start_page) < NON_INLINE_FINE_MAX_PAGES {
            for pg in start_page..=end_page {
                let bucket = usize::try_from(pg).unwrap_or(0) & NON_INLINE_PAGE_BUCKET_MASK;
                if let Some(slot) = self.non_inline_page_buckets.get(bucket) {
                    slot.fetch_add(1, Ordering::Release);
                }
            }
        } else if !self.non_inline_region_wide_epochs.is_empty() {
            let max_idx = self.non_inline_region_wide_epochs.len().saturating_sub(1);
            let start_region =
                usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
            if start_region <= max_idx {
                let end_region = usize::try_from(end_incl >> REGION_WRITE_EPOCH_SHIFT)
                    .unwrap_or(max_idx)
                    .min(max_idx);
                for idx in start_region..=end_region {
                    if let Some(slot) = self.non_inline_region_wide_epochs.get(idx) {
                        slot.fetch_add(1, Ordering::Release);
                    }
                }
            }
        }
    }

    /// Returns the monotonic armed-invalidation counter for 2 MiB physical region `region_idx`
    /// (`phys_page >> 9`), bumped only when an RO-armed page in that exact region is written,
    /// unwatched, or claimed by a GPU producer.
    #[must_use]
    pub fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
        self.region_armed_invalidation_epochs
            .get(region_idx)
            .map(|slot| slot.load(Ordering::Acquire))
    }

    /// Checks whether every `(region_idx, expected_epoch)` pair matches its live 2 MiB region
    /// armed-invalidation epoch in a single slice scan.
    #[must_use]
    pub fn all_region_armed_epochs_match(&self, pairs: &[(usize, u64)]) -> bool {
        let epochs = &self.region_armed_invalidation_epochs;
        pairs.iter().all(|&(region_idx, expected)| {
            epochs
                .get(region_idx)
                .is_some_and(|slot| slot.load(Ordering::Acquire) == expected)
        })
    }

    /// Returns the monotonic armed-invalidation counter for 64 KiB physical sub-region
    /// `subregion_idx` (`phys_page >> 4`), bumped only when an RO-armed page in that exact
    /// 64 KiB block is written, unwatched, or claimed by a GPU producer.
    #[inline]
    #[must_use]
    pub fn physical_subregion_armed_invalidation_epoch(&self, subregion_idx: usize) -> Option<u32> {
        self.subregion_armed_invalidation_epochs
            .get(subregion_idx)
            .map(|slot| slot.load(Ordering::Acquire))
    }

    /// Checks whether every `(subregion_idx, expected_epoch)` pair matches its live 64 KiB
    /// sub-region armed-invalidation epoch in a single slice scan.
    #[must_use]
    pub fn all_subregion_armed_epochs_match(&self, pairs: &[(usize, u32)]) -> bool {
        let epochs = &self.subregion_armed_invalidation_epochs;
        pairs.iter().all(|&(sub_idx, expected)| {
            epochs
                .get(sub_idx)
                .is_some_and(|slot| slot.load(Ordering::Acquire) == expected)
        })
    }

    /// Returns a deterministic digest mixing the `Acquire`-loaded write epoch of each distinct
    /// 2 MiB physical DRAM region touched by `ranges` (`[O1]`) together with the coalesced
    /// `(paddr, len)` physical range identity (`#378 [D1/D2]`).
    ///
    /// Empty, zero-length, or out-of-bounds ranges are ignored without panicking; returns `0` when
    /// no in-bounds region is touched.
    #[must_use]
    pub fn region_write_epoch_for_ranges(&self, ranges: &[(GuestPAddr, ByteLen)]) -> u64 {
        if ranges.is_empty() || self.region_write_epochs.is_empty() {
            return 0;
        }
        let max_idx = self.region_write_epochs.len().saturating_sub(1);
        if let &[(paddr, len)] = ranges {
            if len.get() == 0 {
                return 0;
            }
            let start = paddr.get();
            let end_inclusive = start.saturating_add(len.get()).saturating_sub(1);
            let start_region =
                usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
            if start_region > max_idx {
                return 0;
            }
            let end_region = usize::try_from(end_inclusive >> REGION_WRITE_EPOCH_SHIFT)
                .unwrap_or(max_idx)
                .min(max_idx);
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for region_idx in start_region..=end_region {
                let Some(slot) = self.region_write_epochs.get(region_idx) else {
                    continue;
                };
                let epoch = slot.load(Ordering::Acquire);
                hash ^= (region_idx as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
                hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                hash ^= epoch;
                hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
                hash ^= hash >> 31;
            }
            let range_len = start.saturating_add(len.get()).saturating_sub(start);
            hash ^= start.wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash ^= range_len;
            hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
            return hash;
        }
        let mut regions: Vec<usize> = Vec::new();
        let mut intervals: Vec<(u64, u64)> = Vec::new();
        for &(paddr, len) in ranges {
            if len.get() == 0 {
                continue;
            }
            let start = paddr.get();
            let end_inclusive = start.saturating_add(len.get()).saturating_sub(1);
            let start_region =
                usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
            if start_region > max_idx {
                continue;
            }
            let end_region = usize::try_from(end_inclusive >> REGION_WRITE_EPOCH_SHIFT)
                .unwrap_or(max_idx)
                .min(max_idx);
            for idx in start_region..=end_region {
                regions.push(idx);
            }
            intervals.push((start, start.saturating_add(len.get())));
        }
        if regions.is_empty() {
            return 0;
        }
        regions.sort_unstable();
        regions.dedup();
        intervals.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(intervals.len());
        for (start, end) in intervals {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                merged.push((start, end));
            }
        }

        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for region_idx in regions {
            let Some(slot) = self.region_write_epochs.get(region_idx) else {
                continue;
            };
            let epoch = slot.load(Ordering::Acquire);
            hash ^= (region_idx as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash ^= epoch;
            hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
        }
        for (start, end) in merged {
            let range_len = end.saturating_sub(start);
            hash ^= start.wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash ^= range_len;
            hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
        }
        hash
    }

    fn bump_region_write_epochs(&self, ledger: &mut PageLedger, paddr: GuestPAddr, len: ByteLen) {
        self.bump_region_write_epochs_with_kind(ledger, paddr, len, true);
    }

    fn bump_region_write_epochs_with_kind(
        &self,
        ledger: &mut PageLedger,
        paddr: GuestPAddr,
        len: ByteLen,
        is_non_inline: bool,
    ) {
        sync_page_stamp_mirror_slice(ledger, &self.page_stamp_mirror);
        let _ = self.bump_regions(paddr, len, is_non_inline, &self.begun_write_epoch);
    }

    /// Moves the numbers of the regions of a write, and before them `begun`. Returns how often
    /// that moved.
    fn bump_regions(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
        is_non_inline: bool,
        begun: &AtomicU64,
    ) -> u64 {
        if len.get() == 0 || self.region_write_epochs.is_empty() {
            return 0;
        }
        let start = paddr.get();
        let end = start.saturating_add(len.get()).saturating_sub(1);
        let max_idx = self.region_write_epochs.len().saturating_sub(1);
        let start_region = usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
        if start_region > max_idx {
            return 0;
        }
        let end_region = usize::try_from(end >> REGION_WRITE_EPOCH_SHIFT)
            .unwrap_or(max_idx)
            .min(max_idx);
        begun.fetch_add(1, Ordering::Release);
        // Must precede `non_inline_region_write_epochs` (Release-Acquire order) so any reader
        // observing the new 2 MiB region epoch is guaranteed to also see the fine/wide bump.
        if is_non_inline {
            self.bump_non_inline_fine_or_wide(start, end);
        }
        for idx in start_region..=end_region {
            if is_non_inline && let Some(slot) = self.non_inline_region_write_epochs.get(idx) {
                slot.fetch_add(1, Ordering::Release);
            }
            if let Some(slot) = self.region_write_epochs.get(idx) {
                slot.fetch_add(1, Ordering::Release);
            }
        }
        1
    }

    /// Lock-free read of a single physical page's `PageStampMirror` stamp (`PAGE_STAMP_GPU_DIRTY_BIT`
    /// preserved, closed bits stripped). Returns `None` if `page` is out of bounds.
    #[inline]
    #[must_use]
    pub fn physical_page_stamp(&self, page: u64) -> Option<u64> {
        self.page_stamp_mirror.stamp(page)
    }

    /// Lock-free validation against `page_stamp_mirror` that every `(PageIndex, ContentEpoch)`
    /// in `stamps` still matches the current `PageLedger` epoch and has no active GPU producer
    /// (unless exempted by `stamped_beside_producer`).
    #[must_use]
    pub fn validate_physical_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
        let mirror = &self.page_stamp_mirror;
        for &(page, expected) in stamps {
            if mirror.stamp(page.get()) != Some(expected.get()) {
                return false;
            }
        }
        true
    }

    /// Lock-free exact comparison of raw `page_stamp_mirror` words (including
    /// `PAGE_STAMP_GPU_DIRTY_BIT` and `PAGE_STAMP_CLOSED_BIT`) for future-producer watches.
    #[must_use]
    pub fn validate_raw_physical_page_stamps(&self, raw_stamps: &[(PageIndex, u64)]) -> bool {
        let mirror = &self.page_stamp_mirror;
        for &(page, expected) in raw_stamps {
            if mirror.stamp(page.get()) != Some(expected) {
                return false;
            }
        }
        true
    }

    /// Lock-free scan appending every `(page, expected_epoch)` in `stamps` whose current epoch
    /// or producer state no longer matches `page_stamp_mirror` into `out_dirty_pages`.
    pub fn find_dirty_physical_pages(
        &self,
        stamps: &[(PageIndex, ContentEpoch)],
        out_dirty_pages: &mut Vec<PageIndex>,
    ) -> bool {
        let mirror = &self.page_stamp_mirror;
        for &(page, expected) in stamps {
            if mirror.stamp(page.get()) != Some(expected.get()) {
                out_dirty_pages.push(page);
            }
        }
        true
    }

    /// Lock-free scan over all `(page, expected_epoch)` sub-slices of `stamps` falling within
    /// `regions`, appending changed pages into `out_dirty_pages`.
    pub fn find_dirty_physical_pages_in_regions(
        &self,
        stamps: &[(PageIndex, ContentEpoch)],
        regions: &[usize],
        out_dirty_pages: &mut Vec<PageIndex>,
    ) -> bool {
        if regions.is_empty() || stamps.is_empty() {
            return true;
        }
        let mirror = &self.page_stamp_mirror;
        for &region in regions {
            let first_page = (region as u64) << viberden_types::REGION_WRITE_EPOCH_PAGE_SHIFT;
            let end_page =
                (region as u64).saturating_add(1) << viberden_types::REGION_WRITE_EPOCH_PAGE_SHIFT;
            let lo = stamps.partition_point(|&(p, _)| p.get() < first_page);
            let hi = stamps.partition_point(|&(p, _)| p.get() < end_page);
            if let Some(tracked) = stamps.get(lo..hi) {
                for &(page, expected) in tracked {
                    if mirror.stamp(page.get()) != Some(expected.get()) {
                        out_dirty_pages.push(page);
                    }
                }
            }
        }
        true
    }

    /// Lock-free scan over all `(page, expected_epoch)` sub-slices of `stamps` falling within
    /// 64 KiB `subregions`, appending changed pages into `out_dirty_pages`.
    pub fn find_dirty_physical_pages_in_subregions(
        &self,
        stamps: &[(PageIndex, ContentEpoch)],
        subregions: &[usize],
        out_dirty_pages: &mut Vec<PageIndex>,
    ) -> bool {
        if subregions.is_empty() || stamps.is_empty() {
            return true;
        }
        let mirror = &self.page_stamp_mirror;
        for &sub in subregions {
            let first_page = (sub as u64) << viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT;
            let end_page = (sub as u64).saturating_add(1)
                << viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT;
            let lo = stamps.partition_point(|&(p, _)| p.get() < first_page);
            let hi = stamps.partition_point(|&(p, _)| p.get() < end_page);
            if let Some(tracked) = stamps.get(lo..hi) {
                for &(page, expected) in tracked {
                    if mirror.stamp(page.get()) != Some(expected.get()) {
                        out_dirty_pages.push(page);
                    }
                }
            }
        }
        true
    }

    /// Lock-free refresh updating changed `(PageIndex, ContentEpoch)` entries in `stamps` in
    /// place and appending their indices to `out_dirty_indices`.
    pub fn refresh_dirty_physical_page_epochs(
        &self,
        stamps: &mut [(PageIndex, ContentEpoch)],
        out_dirty_indices: &mut Vec<usize>,
    ) -> bool {
        let mirror = &self.page_stamp_mirror;
        for (idx, (page, expected)) in stamps.iter_mut().enumerate() {
            let Some(packed) = mirror.stamp(page.get()) else {
                out_dirty_indices.push(idx);
                continue;
            };
            if packed != expected.get() {
                if (packed & PAGE_STAMP_GPU_DIRTY_BIT) == 0 {
                    *expected = ContentEpoch::new(packed & PAGE_STAMP_EPOCH_MASK);
                }
                out_dirty_indices.push(idx);
            }
        }
        true
    }

    /// Returns a lock-free snapshot of all [`HostMemoryCounters`].
    #[must_use]
    pub fn counters(&self) -> HostMemoryCounters {
        HostMemoryCounters {
            shutdown_rejected_ops: self.shutdown_rejected_ops.load(Ordering::Relaxed),
            arm_ro_deferred_live_producer: self
                .arm_ro_deferred_live_producer
                .load(Ordering::Relaxed),
            gate_poison_errors: self.gate_poison_errors.load(Ordering::Relaxed),
            land_first_retries: self.land_first_retries.load(Ordering::Relaxed),
            producers_kept_away: self.producers_kept_away.load(Ordering::Relaxed),
            ungated_inline_write_batches: self.ungated_inline_write_batches.load(Ordering::Relaxed),
            gated_inline_write_batches: self.gated_inline_write_batches.load(Ordering::Relaxed),
            open_cpu_reads: self.open_cpu_reads.load(Ordering::Relaxed),
            gated_cpu_reads: self.gated_cpu_reads.load(Ordering::Relaxed),
            pages_opened_for_cpu: self.pages_opened_for_cpu.load(Ordering::Relaxed),
            pages_left_closed: self
                .gate
                .try_lock_state()
                .map_or(0, |state| state.ledger.counters().pages_left_closed),
            remap_revalidations: self.remap_revalidations.load(Ordering::Relaxed),
            write_log_full_rejections: self.write_log_full_rejections.load(Ordering::Relaxed),
            max_revalidation_retries_exceeded: self
                .max_revalidation_retries_exceeded
                .load(Ordering::Relaxed),
            oversized_pod_heap_allocs: self.oversized_pod_heap_allocs.load(Ordering::Relaxed),
            fastmem_protection_updates: self.fastmem_protection_updates.load(Ordering::Relaxed),
            fastmem_vm_failures: self.fastmem_vm_failures.load(Ordering::Relaxed),
            fastmem_rollback_failures: self.fastmem_rollback_failures.load(Ordering::Relaxed),
            fastmem_drain_failures: self.fastmem_drain_failures.load(Ordering::Relaxed),
            fastmem_splits: self.fastmem.as_ref().map_or(0, |b| b.arena.split_count()),
            fastmem_cb_unmapped: self.fastmem_cb_unmapped.load(Ordering::Relaxed),
            fastmem_cb_protected: self.fastmem_cb_protected.load(Ordering::Relaxed),
            fastmem_cb_marked: self.fastmem_cb_marked.load(Ordering::Relaxed),
            prepared: self.preparer.get().map_or_default(MemoryPreparer::progress),
        }
    }

    /// Returns a shared reference to the underlying [`DeviceMemory`].
    #[must_use]
    pub const fn device_memory(&self) -> &DeviceMemory {
        &self.device_memory
    }

    /// Returns a shared reference to the attached [`GuestAddressTranslator`].
    #[must_use]
    pub const fn translator(&self) -> &T {
        &self.translator
    }

    /// Returns a shared reference to the attached [`ProducerLander`].
    #[must_use]
    pub const fn lander(&self) -> &L {
        &self.lander
    }

    /// Returns a shared reference to the session [`PhysicalExclusiveMonitor`].
    #[must_use]
    pub const fn exclusive_monitor(&self) -> &PhysicalExclusiveMonitor {
        &self.exclusive_monitor
    }

    /// Gives the pages of `[paddr, paddr + len)` the protection that the ledger has for them now, if
    /// `changes` says that it changed. The ledger tells of a change once: a page that is passed over
    /// here stays closed to native code.
    fn follow_ledger(
        &self,
        ledger: &mut PageLedger,
        paddr: GuestPAddr,
        len: ByteLen,
        changes: &ProtectionBatch,
        site: ProtectSite,
    ) {
        if changes.is_empty() {
            return;
        }
        if let Some(binding) = &self.fastmem {
            sync_page_stamp_mirror_slice(ledger, &self.page_stamp_mirror);
            sync_shared_fastmem_for_physical_range(
                binding,
                &self.device_memory,
                ledger,
                &self.trapped_reservation_pages(),
                paddr,
                len,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                site,
            );
        }
    }

    fn sync_cleared_exclusive_pages(&self, ledger: &PageLedger, cleared_pages: &[PageIndex]) {
        if !self.trap_reserved_pages {
            return;
        }
        if !cleared_pages.is_empty()
            && let Some(binding) = &self.fastmem
            && binding.arena.shares_physical_backing()
        {
            let reserved_pages = self.trapped_reservation_pages();
            let _ = sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                ledger,
                &reserved_pages,
                cleared_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::ExclOther,
            );
        }
    }

    /// Clears `core_id`'s local exclusive reservation and restores any fastmem write-watch
    /// protection on the released physical page (`#84 [B1]`).
    ///
    /// Fast-paths immediately without acquiring any lock when no exclusive reservations are
    /// active across the session.
    pub fn clear_exclusive(&self, core_id: u32) {
        if !self.exclusive_monitor.has_active_reservations() {
            return;
        }
        let Ok(state) = self.lock_gate() else {
            self.exclusive_monitor.clear_processor(core_id);
            return;
        };
        let Some(cleared_page) = self.exclusive_monitor.clear_core_returning_prev(core_id) else {
            return;
        };
        self.sync_cleared_exclusive_pages(&state.ledger, std::slice::from_ref(&cleared_page));
    }

    /// Returns `true` when `SessionCoherenceGate` is currently unlocked (for wait-path checks).
    #[must_use]
    pub fn try_lock_gate_free(&self) -> bool {
        self.gate.try_lock_is_free()
    }

    /// Returns `true` when `PhysicalExclusiveMonitor` (rank `3b`) is currently unlocked.
    #[must_use]
    pub fn try_lock_exclusive_free(&self) -> bool {
        self.exclusive_monitor.try_lock_is_free()
    }

    /// Executes a closure with mutable access to [`PageLedger`] under `SessionCoherenceGate`.
    ///
    /// # Shared fastmem coherence
    ///
    /// Because `record_va_backing_updates` skips pages whose `(paddr, perms)` pair is
    /// unchanged, any caller that transitions pages to `Armed` or `Producer` via
    /// `with_ledger_mut` must explicitly synchronize the shared fastmem mirror
    /// (`sync_shared_fastmem_for_physical_pages` / `sync_shared_fastmem_for_physical_range`)
    /// so `FastmemArena` protections stay coherent.
    pub fn with_ledger_mut<R, F>(&self, f: F) -> Result<R, HostMemoryError>
    where
        F: FnOnce(&mut PageLedger) -> R,
    {
        let mut state = self.lock_gate()?;
        let res = f(&mut state.ledger);
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        Ok(res)
    }

    /// Drains all registered writer queues in deterministic [`WriterId`] order (`Back` consume).
    pub fn drain_write_log<F>(&self, f: F) -> Result<DrainStats, HostMemoryError>
    where
        F: FnMut(WriteLogEntry) -> ControlFlow<()>,
    {
        if !self.write_log_non_empty.load(Ordering::Acquire) {
            if self.gate.is_poisoned() {
                self.gate_poison_errors.fetch_add(1, Ordering::Relaxed);
                return Err(HostMemoryError::GatePoisoned);
            }
            return Ok(DrainStats::default());
        }
        let mut state = self.lock_gate()?;
        let drained = state.write_log.drain_all_in_order(f);
        if state.write_log.is_empty() {
            self.write_log_non_empty.store(false, Ordering::Release);
        }
        Ok(drained)
    }

    /// Opens an exclusive SPSC [`HostMemoryAccessGuard`] for `writer` (`09563d63`).
    pub fn open_producer_view(
        &self,
        writer: WriterId,
    ) -> Result<HostMemoryAccessGuard<'_, T, L>, HostMemoryError> {
        let mut state = self.lock_gate()?;
        if state.open_producers.contains(&writer) {
            return Err(HostMemoryError::ProducerAlreadyOpen(writer));
        }
        let slot = state.scratch_pool.take_slot(writer)?;
        let _ = state.open_producers.insert(writer);
        Ok(HostMemoryAccessGuard {
            host: self,
            writer,
            slot: Some(slot),
        })
    }

    /// Atomically stamps `PageLedger::record_mapping_change` and publishes the translator leaf
    /// (`[B3]`, `[B8]`). Strictly non-blocking: never invokes `ProducerLander` or waits on GPU
    /// fences.
    ///
    /// Two-phase contract under `SessionCoherenceGate`:
    /// 1. Pre-validates all `physical_stamps` and invokes fallible `prepare_translator`. On error,
    ///    zero state is mutated in `PageLedger` or the translator.
    /// 2. Infallibly stamps all `physical_stamps` in `PageLedger` and invokes `commit_translator`.
    ///
    /// For `viberden-hos` integration (`[D2]`), pass a `PublishedTranslator(RwLock<PublishedPageTable>)`
    /// leaf write-lock guard from `prepare_translator` to `commit_translator` while holding
    /// `KernelLock`, preserving the acyclic order `KernelLock -> SessionCoherenceGate -> translator leaf`.
    pub fn apply_mapping_change<'a, P, FPrepare, FCommit>(
        &'a self,
        physical_stamps: &[(GuestPAddr, ByteLen)],
        new_epoch: MappingEpoch,
        prepare_translator: FPrepare,
        commit_translator: FCommit,
    ) -> Result<(), HostMemoryError>
    where
        FPrepare: FnOnce(&'a T) -> Result<P, HostMemoryError>,
        FCommit: FnOnce(&'a T, P),
    {
        self.apply_va_mapping_change(
            physical_stamps,
            &[],
            new_epoch,
            prepare_translator,
            commit_translator,
        )
    }

    /// Atomically stamps `PageLedger::record_mapping_change`, publishes the translator leaf, and
    /// synchronizes optional [`FastmemArena`] host-page protections (`[B3]`, `[B8]`, `D21`).
    ///
    /// Preserves strict lock order: `1. KernelLock -> 2. SessionCoherenceGate -> 3a. translator ->
    /// 3c. fastmem prot_table -> FastmemArena::committed_pages`.
    /// Pre-validates all `physical_stamps` and `va_updates` before mutating ledger, translator,
    /// or arena.
    pub fn apply_va_mapping_change<'a, P, FPrepare, FCommit>(
        &'a self,
        physical_stamps: &[(GuestPAddr, ByteLen)],
        va_updates: &[VaProtectionUpdate],
        new_epoch: MappingEpoch,
        prepare_translator: FPrepare,
        commit_translator: FCommit,
    ) -> Result<(), HostMemoryError>
    where
        FPrepare: FnOnce(&'a T) -> Result<P, HostMemoryError>,
        FCommit: FnOnce(&'a T, P),
    {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;
        for &(paddr, len) in physical_stamps {
            if len.is_zero() {
                return Err(HostMemoryError::EmptyPhysicalRange);
            }
            let _ = self.device_memory.validate_physical_range(paddr, len)?;
            prevalidate_ledger_range(&state.ledger, paddr, len)?;
        }
        let arena_size = self.fastmem.as_ref().map(|b| b.arena.arena_size());
        prevalidate_va_updates(va_updates, arena_size)?;
        let prepared = prepare_translator(&self.translator)?;
        let staged_fastmem = if let Some(binding) = &self.fastmem {
            if binding.arena.shares_physical_backing() {
                return Err(HostMemoryError::FastmemSharedBackingUnsupported);
            }
            Some(apply_fastmem_va_updates(
                binding,
                va_updates,
                &self.fastmem_vm_failures,
                &self.fastmem_rollback_failures,
            )?)
        } else {
            None
        };
        for &(paddr, len) in physical_stamps {
            if let Err(err) = state.ledger.record_mapping_change(paddr, len, new_epoch) {
                if let Some(mut staged) = staged_fastmem {
                    rollback_prot_table(&mut staged.mirror.prot_table, &staged.prot_undo);
                    rollback_fastmem_ops(
                        staged.binding,
                        &staged.undo_log,
                        &self.fastmem_rollback_failures,
                    );
                }
                return Err(err.into());
            }
        }
        if let Some(staged) = staged_fastmem {
            let applied = u64::try_from(staged.undo_log.len()).unwrap_or(u64::MAX);
            drop(staged);
            self.fastmem_protection_updates
                .fetch_add(applied, Ordering::Relaxed);
        }
        commit_translator(&self.translator, prepared);
        self.page_stamp_mirror.wait_for_writes();
        Ok(())
    }

    /// Atomically stamps `PageLedger::record_mapping_change`, publishes the translator leaf, and
    /// synchronizes an attached shared-physical [`FastmemArena`] (`Wave 5B`).
    ///
    /// Strictly intersects guest page permissions with `PageLedger` protection state
    /// (`Producer`/`Landing` -> `NoAccess`, `Armed` -> cap `ReadOnly`, `Untracked`/`Quiet` ->
    /// `from_guest_perms`) and cleanly leaves sub-granularity / misaligned ranges unmapped
    /// (`NoAccess`) so Dynarmic falls back to Rust callbacks.
    pub fn apply_va_backing_change<'a, P, FPrepare, FCommit>(
        &'a self,
        physical_stamps: &[(GuestPAddr, ByteLen)],
        va_updates: &[VaBackingUpdate],
        new_epoch: MappingEpoch,
        prepare_translator: FPrepare,
        commit_translator: FCommit,
    ) -> Result<(), HostMemoryError>
    where
        FPrepare: FnOnce(&'a T) -> Result<P, HostMemoryError>,
        FCommit: FnOnce(&'a T, P),
    {
        if self
            .fastmem
            .as_ref()
            .is_none_or(|b| !b.arena.shares_physical_backing())
        {
            let prot_updates: Vec<VaProtectionUpdate> = va_updates
                .iter()
                .map(|u| VaProtectionUpdate {
                    va_start: u.va_start,
                    len: u.len,
                    perms: u.mapping.map(|(_, perms)| perms),
                })
                .collect();
            return self.apply_va_mapping_change(
                physical_stamps,
                &prot_updates,
                new_epoch,
                prepare_translator,
                commit_translator,
            );
        }

        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;
        for &(paddr, len) in physical_stamps {
            if len.is_zero() {
                return Err(HostMemoryError::EmptyPhysicalRange);
            }
            let _ = self.device_memory.validate_physical_range(paddr, len)?;
            prevalidate_ledger_range(&state.ledger, paddr, len)?;
        }
        let arena_size = self.fastmem.as_ref().map(|b| b.arena.arena_size());
        prevalidate_va_backing_updates(va_updates, arena_size, self.device_memory.len())?;
        let prepared = prepare_translator(&self.translator)?;
        if let Some(binding) = &self.fastmem {
            // Fastmem JIT writes directly to `SharedMemorySection`, bypassing `write_physical`;
            // mark mapped physical ranges dirty before exposing the fastmem view.
            for update in va_updates {
                if let Some((paddr, _perms)) = update.mapping {
                    self.device_memory.mark_physical_dirty(paddr, update.len);
                }
            }
            let reserved_pages = self.trapped_reservation_pages();
            apply_shared_fastmem_backing_updates(
                binding,
                &state.ledger,
                &reserved_pages,
                va_updates,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
            )?;
        }
        for &(paddr, len) in physical_stamps {
            if let Err(err) = state.ledger.record_mapping_change(paddr, len, new_epoch) {
                if let Some(binding) = &self.fastmem {
                    binding.faulted.store(true, Ordering::Release);
                    self.fastmem_vm_failures.fetch_add(1, Ordering::Relaxed);
                }
                return Err(err.into());
            }
        }
        commit_translator(&self.translator, prepared);
        // One that still goes by the old mapping must not hit a page that is given to others.
        self.page_stamp_mirror.wait_for_writes();
        drop(state);
        if let Some(preparer) = self.preparer.get() {
            for update in va_updates.iter().filter(|update| update.mapping.is_some()) {
                preparer.push(update.va_start.get(), update.len.get());
            }
        }
        Ok(())
    }

    /// Has a thread give the memory mapped from now on its host pages before the guest touches it.
    /// Without fastmem there is nothing to prepare: the guest does not touch host pages itself.
    pub fn prepare_memory_ahead(&self) -> std::io::Result<()> {
        if let Some(binding) = &self.fastmem
            && binding.arena.shares_physical_backing()
            && self.preparer.get().is_none()
        {
            let preparer = MemoryPreparer::new(Arc::clone(&binding.arena))?;
            let _ = self.preparer.set(preparer);
        }
        Ok(())
    }

    /// Single entry point for `Back` GPU -> host safe readback landing (`cef42c45`, `f9d2d0c9`).
    pub fn commit_readback_landing(
        &self,
        ticket: &ReadbackTicket,
        completed_fence_seq: GpuFenceSeq,
        cpu_writes: &[CpuSubrangeWrite],
        staging: &[u8],
    ) -> Result<ReadbackLandingResult, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter_landing() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;
        let frame_id = state.current_frame_id;
        let dram_len = usize::try_from(self.device_memory.len().get()).unwrap_or(usize::MAX);
        let mut cleared_pages: Vec<PageIndex> = Vec::new();
        let mut written_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::new();
        let result = complete_readback_landing_with(
            ticket,
            completed_fence_seq,
            cpu_writes,
            &mut state.ledger,
            frame_id,
            |plan| {
                let mut bounds = Vec::with_capacity(plan.copies.len());
                for &copy in &plan.copies {
                    let staging_err = || ReadbackError::StagingOutOfBounds {
                        offset: copy.staging_offset,
                        len: copy.len,
                        staging_len: staging.len(),
                    };
                    let src_start =
                        usize::try_from(copy.staging_offset.get()).map_err(|_| staging_err())?;
                    let byte_len = usize::try_from(copy.len.get()).map_err(|_| staging_err())?;
                    let src_end = src_start.checked_add(byte_len).ok_or_else(staging_err)?;
                    if src_end > staging.len() {
                        return Err(staging_err());
                    }
                    self.device_memory
                        .validate_physical_range(copy.paddr, copy.len)
                        .map_err(|_| ReadbackError::GuestRamOutOfBounds {
                            paddr: copy.paddr,
                            len: copy.len,
                            guest_ram_len: dram_len,
                        })?;
                    bounds.push((copy.paddr, src_start, src_end));
                }
                for (paddr, src_start, src_end) in bounds {
                    if let Some(src) = staging.get(src_start..src_end) {
                        let copy_len = ByteLen::new(u64::try_from(src.len()).unwrap_or(u64::MAX));
                        self.device_memory.write_physical(paddr, src).map_err(|_| {
                            ReadbackError::GuestRamOutOfBounds {
                                paddr,
                                len: copy_len,
                                guest_ram_len: dram_len,
                            }
                        })?;
                        written_ranges.push((paddr, copy_len));
                        let invalidated = self
                            .exclusive_monitor
                            .invalidate_physical_range_returning_cleared(paddr, copy_len);
                        for page in invalidated {
                            if !cleared_pages.contains(&page) {
                                cleared_pages.push(page);
                            }
                        }
                    }
                }
                Ok(())
            },
        )?;
        for (paddr, copy_len) in written_ranges {
            self.bump_region_write_epochs(&mut state.ledger, paddr, copy_len);
        }
        self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        self.bump_all_write_epochs();
        Ok(result)
    }

    /// Registers `image_handle` as a GPU producer over `ranges` at `(work_seq, fence_seq)`
    /// and synchronizes any attached shared fastmem backing to `VmProtect::NoAccess` so CPU
    /// fastmem accesses trap into `land-first`.
    pub fn mark_image_producer_physical_ranges(
        &self,
        image_handle: ImageHandle,
        ranges: &[(GuestPAddr, ByteLen)],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
    ) -> Result<(), HostMemoryError> {
        let _ = self.mark_image_producer_physical_ranges_inner(
            image_handle,
            ranges,
            fence_seq,
            work_seq,
            true,
        )?;
        Ok(())
    }

    /// Like [`Self::mark_image_producer_physical_ranges`], returning `(pre_armed, post_armed)`
    /// captured while holding `SessionCoherenceGate` so callers can distinguish their own armed
    /// invalidation bump from concurrent writes by other windows.
    pub fn mark_image_producer_physical_ranges_with_armed_epochs(
        &self,
        image_handle: ImageHandle,
        ranges: &[(GuestPAddr, ByteLen)],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
    ) -> Result<(u64, u64), HostMemoryError> {
        let (pre, post, _) = self.mark_image_producer_physical_ranges_inner_ex(
            image_handle,
            ranges,
            fence_seq,
            work_seq,
            true,
            None,
            None,
            None,
        )?;
        Ok((pre, post))
    }

    /// Like [`Self::mark_image_producer_physical_ranges_with_armed_epochs`], also preserving
    /// `stamped_beside_producer` on eligible partial boundary pages and returning per-page
    /// `(page, prev_epoch, new_epoch)` and per-region `(region, pre_reg_ep, post_reg_ep)`
    /// transitions captured atomically under `SessionCoherenceGate`.
    pub fn mark_image_producer_physical_ranges_preserving_beside(
        &self,
        image_handle: ImageHandle,
        ranges: &[(GuestPAddr, ByteLen)],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
        out_restamped: &mut Vec<(PageIndex, ContentEpoch, ContentEpoch)>,
        out_reg_transitions: &mut Vec<(usize, u64, u64)>,
        out_subreg_transitions: &mut Vec<(usize, u32, u32)>,
    ) -> Result<(u64, u64, bool), HostMemoryError> {
        out_restamped.clear();
        out_reg_transitions.clear();
        out_subreg_transitions.clear();
        self.mark_image_producer_physical_ranges_inner_ex(
            image_handle,
            ranges,
            fence_seq,
            work_seq,
            true,
            Some(out_restamped),
            Some(out_reg_transitions),
            Some(out_subreg_transitions),
        )
    }

    /// Advances `work_seq` on an already-active GPU producer without bumping `write_epoch` or
    /// `region_write_epochs` when all covered pages are already `NoAccess`. If any page was
    /// concurrently disarmed (e.g. by async early landing), it re-arms `NoAccess` and bumps epochs.
    pub fn advance_image_producer_work_seq(
        &self,
        image_handle: ImageHandle,
        ranges: &[(GuestPAddr, ByteLen)],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
    ) -> Result<(), HostMemoryError> {
        {
            let mut state = self.lock_gate()?;
            if let Some(&(pg, old_ws, old_fs)) = state.unprotected_reports.get(&image_handle) {
                let new_ws = old_ws.max(work_seq);
                let new_fs = old_fs.max(fence_seq);
                state.insert_unprotected_report(image_handle, pg, new_ws, new_fs);
                return Ok(());
            }
        }
        let _ = self.mark_image_producer_physical_ranges_inner(
            image_handle,
            ranges,
            fence_seq,
            work_seq,
            false,
        )?;
        Ok(())
    }

    fn mark_image_producer_physical_ranges_inner(
        &self,
        image_handle: ImageHandle,
        ranges: &[(GuestPAddr, ByteLen)],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
        bump_epochs_if_unchanged: bool,
    ) -> Result<(u64, u64), HostMemoryError> {
        let (pre, post, _) = self.mark_image_producer_physical_ranges_inner_ex(
            image_handle,
            ranges,
            fence_seq,
            work_seq,
            bump_epochs_if_unchanged,
            None,
            None,
            None,
        )?;
        Ok((pre, post))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single ordered gate-locked producer mark with optional partial-page beside restamping"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper carrying optional restamped-page and per-region epoch outputs"
    )]
    fn mark_image_producer_physical_ranges_inner_ex(
        &self,
        image_handle: ImageHandle,
        ranges: &[(GuestPAddr, ByteLen)],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
        bump_epochs_if_unchanged: bool,
        preserve_beside_out: Option<&mut Vec<(PageIndex, ContentEpoch, ContentEpoch)>>,
        mut reg_transitions_out: Option<&mut Vec<(usize, u64, u64)>>,
        mut subreg_transitions_out: Option<&mut Vec<(usize, u32, u32)>>,
    ) -> Result<(u64, u64, bool), HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        if work_seq == WorkSeq::ZERO {
            return Err(PageLedgerError::InvalidWritePos.into());
        }
        let mut single_buf = [(0_u64, 0_u64); 1];
        let mut multi_buf: Vec<(u64, u64)> = Vec::new();
        let merged: &[(u64, u64)] = if let &[(paddr, len)] = ranges {
            if len.is_zero() {
                let cur = self.armed_invalidation_epoch.load(Ordering::Acquire);
                return Ok((cur, cur, true));
            }
            let _ = self.device_memory.validate_physical_range(paddr, len)?;
            let _ = page_span_for_range(paddr, len)
                .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
            let start = paddr.get();
            if let Some(slot) = single_buf.first_mut() {
                *slot = (start, start.saturating_add(len.get()));
            }
            &single_buf
        } else {
            multi_buf.reserve(ranges.len());
            for &(paddr, len) in ranges {
                if len.is_zero() {
                    continue;
                }
                let _ = self.device_memory.validate_physical_range(paddr, len)?;
                let _ = page_span_for_range(paddr, len)
                    .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
                let start = paddr.get();
                multi_buf.push((start, start.saturating_add(len.get())));
            }
            if multi_buf.is_empty() {
                let cur = self.armed_invalidation_epoch.load(Ordering::Acquire);
                return Ok((cur, cur, true));
            }
            multi_buf.sort_unstable();
            multi_buf.dedup_by(|next, last| {
                let joined = next.0 <= last.1;
                if joined {
                    last.1 = last.1.max(next.1);
                }
                joined
            });
            &multi_buf
        };

        let mut partial_pages: Vec<PageIndex> = Vec::new();
        if preserve_beside_out.is_some() {
            for &(start, end) in merged {
                if (start & 0xFFF) != 0 {
                    let p0 = PageIndex::new(start >> 12);
                    if !partial_pages.contains(&p0) {
                        partial_pages.push(p0);
                    }
                }
                if (end & 0xFFF) != 0 {
                    let p1 = PageIndex::new(end.saturating_sub(1) >> 12);
                    if !partial_pages.contains(&p1) {
                        partial_pages.push(p1);
                    }
                }
            }
        }

        let mut state = self.lock_gate()?;
        let pre_armed = self.armed_invalidation_epoch.load(Ordering::Acquire);
        if let Some(regs_out) = reg_transitions_out.as_deref_mut() {
            regs_out.clear();
            let reg_count = self.region_armed_invalidation_epochs.len();
            if reg_count > 0 {
                let max_reg = reg_count.saturating_sub(1);
                for &(start, end) in merged {
                    if end <= start {
                        continue;
                    }
                    let r0 = usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(max_reg);
                    let r1 = usize::try_from(end.saturating_sub(1) >> REGION_WRITE_EPOCH_SHIFT)
                        .unwrap_or(max_reg)
                        .min(max_reg);
                    for r in r0..=r1 {
                        if regs_out.last().is_none_or(|&(last_r, _, _)| last_r != r)
                            && let Some(slot) = self.region_armed_invalidation_epochs.get(r)
                        {
                            let pre_r = slot.load(Ordering::Acquire);
                            regs_out.push((r, pre_r, pre_r));
                        }
                    }
                }
            }
        }
        if let Some(subs_out) = subreg_transitions_out.as_deref_mut() {
            const MAX_CAPTURED_SUBREG_TRANSITIONS: usize = 256;
            subs_out.clear();
            let sub_count = self.subregion_armed_invalidation_epochs.len();
            if sub_count > 0 {
                let max_sub = sub_count.saturating_sub(1);
                let mut overflow = false;
                for &(start, end) in merged {
                    if end <= start {
                        continue;
                    }
                    let s0 = usize::try_from(start >> viberden_types::SUBREGION_ARMED_EPOCH_SHIFT)
                        .unwrap_or(max_sub);
                    let s1 = usize::try_from(
                        end.saturating_sub(1) >> viberden_types::SUBREGION_ARMED_EPOCH_SHIFT,
                    )
                    .unwrap_or(max_sub)
                    .min(max_sub);
                    for s in s0..=s1 {
                        if subs_out.last().is_some_and(|&(last_s, _, _)| last_s == s) {
                            continue;
                        }
                        if subs_out.len() >= MAX_CAPTURED_SUBREG_TRANSITIONS {
                            overflow = true;
                            break;
                        }
                        if let Some(slot) = self.subregion_armed_invalidation_epochs.get(s) {
                            let pre_s = slot.load(Ordering::Acquire);
                            subs_out.push((s, pre_s, pre_s));
                        }
                    }
                    if overflow {
                        subs_out.clear();
                        break;
                    }
                }
            }
        }
        let owner = ProducerOwner::Image(image_handle);
        let mut eligible_partials: Vec<(PageIndex, ContentEpoch)> = Vec::new();
        if preserve_beside_out.is_some() && !partial_pages.is_empty() {
            eligible_partials.reserve(partial_pages.len());
            for &p in &partial_pages {
                if state.ledger.is_page_eligible_for_self_beside(owner, p) {
                    let pre_ep =
                        ContentEpoch::new(state.ledger.packed_page_stamp(p) & PAGE_STAMP_EPOCH_MASK);
                    eligible_partials.push((p, pre_ep));
                }
            }
        }
        let mut all_partial_ok =
            preserve_beside_out.is_some() && eligible_partials.len() == partial_pages.len();
        let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
        let stamps_before = state.ledger.armed_invalidation_epoch();
        let mut changed_pages: Vec<PageIndex> = Vec::new();
        let mut stack_ranges = [(GuestPAddr::ZERO, ByteLen::ZERO); 16];
        let mut heap_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::new();
        let range_slice: &[(GuestPAddr, ByteLen)] = if merged.len() <= stack_ranges.len() {
            for (slot, &(start, end)) in stack_ranges.iter_mut().zip(merged.iter()) {
                *slot = (GuestPAddr::new(start), ByteLen::new(end.saturating_sub(start)));
            }
            stack_ranges.get(..merged.len()).unwrap_or(&[])
        } else {
            heap_ranges.extend(
                merged
                    .iter()
                    .map(|&(start, end)| (GuestPAddr::new(start), ByteLen::new(end.saturating_sub(start)))),
            );
            heap_ranges.as_slice()
        };
        let batch = state.ledger.mark_gpu_producer_ranges_batch_only(
            owner,
            range_slice,
            work_seq,
            fence_seq,
        )?;
        for tr in batch.transitions() {
            let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
            let count = tr.host_page_count.saturating_mul(guest_per_host);
            for idx in p0..p0.saturating_add(count) {
                changed_pages.push(PageIndex::new(idx));
            }
        }
        let mut any_restamped = false;
        if !eligible_partials.is_empty()
            && let Some(out) = preserve_beside_out
        {
            out.reserve(eligible_partials.len());
            for &(p, pre_ep) in &eligible_partials {
                if let Some((_, ep)) = state
                    .ledger
                    .restamp_sole_producer_beside_page_with_prev(owner, p)?
                {
                    out.push((p, pre_ep, ep));
                    any_restamped = true;
                } else {
                    all_partial_ok = false;
                }
            }
        }
        if !changed_pages.is_empty()
            && let Some(binding) = &self.fastmem
        {
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
            changed_pages.sort_unstable();
            changed_pages.dedup();
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &changed_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::MarkProd,
            )?;
        } else if any_restamped {
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
        }
        // A page that stays `NoAccess` can still gain bytes that someone else had stamped.
        let stamps_ended = state.ledger.armed_invalidation_epoch() != stamps_before;
        if bump_epochs_if_unchanged || stamps_ended || !changed_pages.is_empty() {
            for &(start, end) in merged {
                self.bump_region_write_epochs(
                    &mut state.ledger,
                    GuestPAddr::new(start),
                    ByteLen::new(end.saturating_sub(start)),
                );
            }
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
        }
        if let Some(regs_out) = reg_transitions_out.as_deref_mut() {
            for (r, _, post_r) in regs_out.iter_mut() {
                if let Some(slot) = self.region_armed_invalidation_epochs.get(*r) {
                    *post_r = slot.load(Ordering::Acquire);
                }
            }
        }
        if let Some(subs_out) = subreg_transitions_out.as_deref_mut() {
            for (s, _, post_s) in subs_out.iter_mut() {
                if let Some(slot) = self.subregion_armed_invalidation_epochs.get(*s) {
                    *post_s = slot.load(Ordering::Acquire);
                }
            }
        }
        let post_armed = self.armed_invalidation_epoch.load(Ordering::Acquire);
        Ok((pre_armed, post_armed, all_partial_ok))
    }

    /// Marks multiple GPU image producers under one coherence gate lock, syncing shared fastmem
    /// protections and bumping global/non-inline write epochs at most once at the end.
    ///
    /// Each entry is `(image_handle, phys_ranges, bump_epochs_if_unchanged)`.
    /// On a mid-batch error after some pages have already transitioned, fastmem protections are
    /// synchronized for those pages before the error is returned.
    pub fn mark_image_producers_batch(
        &self,
        items: &[ImageProducerMark<'_>],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
    ) -> Result<(), HostMemoryError> {
        self.mark_and_trim_image_producers_batch(items, &[], &[], fence_seq, work_seq)
    }

    /// Trims overwritten physical byte ranges from multiple GPU image producers under one
    /// coherence gate lock and one shared fastmem protection sync.
    pub fn trim_image_producers_batch(
        &self,
        trims: &[ImageProducerTrim<'_>],
    ) -> Result<(), HostMemoryError> {
        self.mark_and_trim_image_producers_batch(
            &[],
            trims,
            &[],
            GpuFenceSeq::new(0),
            WorkSeq::ZERO,
        )
    }

    #[expect(
        clippy::type_complexity,
        reason = "internal helper returning validated marks and trims for mark_and_trim_image_producers_batch"
    )]
    fn prepare_image_marks_and_trims<'a>(
        &self,
        marks: &[ImageProducerMark<'_>],
        trims: &[ImageProducerTrim<'a>],
    ) -> Result<
        (
            Vec<PreparedImageMark>,
            Vec<(ProducerOwner, &'a [(GuestPAddr, ByteLen)])>,
        ),
        HostMemoryError,
    > {
        let mut prepared_marks: Vec<PreparedImageMark> = Vec::with_capacity(marks.len());
        for &(image_handle, ranges, bump_if_unchanged) in marks {
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
            for &(paddr, len) in ranges {
                if len.is_zero() {
                    continue;
                }
                let _ = self.device_memory.validate_physical_range(paddr, len)?;
                let _ = page_span_for_range(paddr, len)
                    .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
                let start = paddr.get();
                merged.push((start, start.saturating_add(len.get())));
            }
            if merged.is_empty() {
                continue;
            }
            merged.sort_unstable();
            merged.dedup_by(|next, last| {
                let joined = next.0 <= last.1;
                if joined {
                    last.1 = last.1.max(next.1);
                }
                joined
            });
            prepared_marks.push((
                ProducerOwner::Image(image_handle),
                merged,
                bump_if_unchanged,
                false,
            ));
        }
        let mut validated_trims: Vec<(ProducerOwner, &'a [(GuestPAddr, ByteLen)])> =
            Vec::with_capacity(trims.len());
        for &(image_handle, ranges) in trims {
            let mut any_non_zero = false;
            for &(paddr, len) in ranges {
                if len.is_zero() {
                    continue;
                }
                let _ = self.device_memory.validate_physical_range(paddr, len)?;
                let _ = page_span_for_range(paddr, len)
                    .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
                any_non_zero = true;
            }
            if any_non_zero {
                validated_trims.push((ProducerOwner::Image(image_handle), ranges));
            }
        }
        Ok((prepared_marks, validated_trims))
    }

    /// Atomically marks new GPU image producers, trims partially overwritten producers, and
    /// discards fully overwritten producers under one coherence gate lock and at most one
    /// shared fastmem protection sync.
    ///
    /// `marks` run before `trims` and `discards` so overlapping pages stay `NoAccess` throughout
    /// the ownership handoff without bouncing host protections.
    pub fn mark_and_trim_image_producers_batch(
        &self,
        marks: &[ImageProducerMark<'_>],
        trims: &[ImageProducerTrim<'_>],
        discards: &[ImageHandle],
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
    ) -> Result<(), HostMemoryError> {
        if marks.is_empty() && trims.is_empty() && discards.is_empty() {
            return Ok(());
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        if !marks.is_empty() && work_seq == WorkSeq::ZERO {
            return Err(PageLedgerError::InvalidWritePos.into());
        }
        let (mut prepared_marks, validated_trims) =
            self.prepare_image_marks_and_trims(marks, trims)?;
        if prepared_marks.is_empty() && validated_trims.is_empty() && discards.is_empty() {
            return Ok(());
        }

        let mut state = self.lock_gate()?;
        let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
        let mut changed_pages: Vec<PageIndex> = Vec::new();
        let mut any_epoch_bump = false;
        let mut batch_err: Option<HostMemoryError> = None;

        let mut stack_ranges = [(GuestPAddr::ZERO, ByteLen::ZERO); 16];
        let mut heap_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::new();
        // Fast single-pass atomic hand-over when newly marked owners are disjoint from trimmed and
        // discarded owners: fuse the primary new mark with ALL eligible discards and trims in ONE
        // `replace_owners_ranges_chunked` walk (zero `One -> Two -> One` or `PageStampMirror`
        // churn, supporting multi-source hand-overs and non-4 KiB BlockLinear footprints). Any
        // remaining marks/trims/discards run with all marks BEFORE trims/discards so shared pages
        // stay continuously `GPU_DIRTY` without spurious `Empty (left_closed)` transitions.
        let mut handled_primary_mark: Option<usize> = None;
        let mut handled_discards_mask: u64 = 0;
        let mut handled_trims_mask: u64 = 0;
        let all_marks_disjoint = !prepared_marks.is_empty()
            && (!validated_trims.is_empty() || !discards.is_empty())
            && validated_trims
                .iter()
                .all(|&(trim_owner, _)| !prepared_marks.iter().any(|(mo, ..)| *mo == trim_owner))
            && discards.iter().all(|&img_id| {
                let d_owner = ProducerOwner::Image(img_id);
                !prepared_marks.iter().any(|(mo, ..)| *mo == d_owner)
            });
        if all_marks_disjoint {
            let primary_mark_idx = prepared_marks
                .iter()
                .enumerate()
                .max_by_key(|(_, (_, merged, ..))| {
                    merged
                        .iter()
                        .fold(0_u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)))
                })
                .map_or(0, |(idx, _)| idx);
            if let Some((new_owner, merged, bump_if_unchanged, needs_bump)) =
                prepared_marks.get_mut(primary_mark_idx)
            {
                let range_slice: &[(GuestPAddr, ByteLen)] = if merged.len() <= stack_ranges.len() {
                    for (slot, &(start, end)) in stack_ranges.iter_mut().zip(merged.iter()) {
                        *slot = (GuestPAddr::new(start), ByteLen::new(end.saturating_sub(start)));
                    }
                    stack_ranges.get(..merged.len()).unwrap_or(&[])
                } else {
                    heap_ranges.clear();
                    heap_ranges.extend(merged.iter().map(|&(start, end)| {
                        (GuestPAddr::new(start), ByteLen::new(end.saturating_sub(start)))
                    }));
                    heap_ranges.as_slice()
                };
                let mut stack_discards =
                    [(*new_owner, ProducerDiscardReason::PolicyEvictionRecovery); 8];
                let mut heap_discards: Vec<(ProducerOwner, ProducerDiscardReason)> = Vec::new();
                let discard_slice: &[(ProducerOwner, ProducerDiscardReason)] =
                    if discards.len() <= stack_discards.len() {
                        for (slot, &img_id) in stack_discards.iter_mut().zip(discards.iter()) {
                            *slot = (
                                ProducerOwner::Image(img_id),
                                ProducerDiscardReason::PolicyEvictionRecovery,
                            );
                        }
                        stack_discards.get(..discards.len()).unwrap_or(&[])
                    } else {
                        heap_discards.extend(discards.iter().map(|&img_id| {
                            (
                                ProducerOwner::Image(img_id),
                                ProducerDiscardReason::PolicyEvictionRecovery,
                            )
                        }));
                        heap_discards.as_slice()
                    };
                let stamps_before = state.ledger.armed_invalidation_epoch();
                let item_pages_before = changed_pages.len();
                let replaced = state.ledger.try_replace_producers_for_mark_batch_only(
                    discard_slice,
                    &validated_trims,
                    *new_owner,
                    range_slice,
                    work_seq,
                    fence_seq,
                );
                if let Some(res) = replaced {
                    handled_primary_mark = Some(primary_mark_idx);
                    match res {
                        Ok((batch, d_mask, t_mask)) => {
                            handled_discards_mask = d_mask;
                            handled_trims_mask = t_mask;
                            collect_transition_pages(&batch, guest_per_host, &mut changed_pages);
                        }
                        Err(err) => {
                            batch_err = Some(err.into());
                        }
                    }
                    let stamps_ended = state.ledger.armed_invalidation_epoch() != stamps_before;
                    let item_had_prot_change = changed_pages.len() != item_pages_before;
                    if *bump_if_unchanged || stamps_ended || item_had_prot_change {
                        *needs_bump = true;
                        any_epoch_bump = true;
                    }
                }
            }
        }
        if batch_err.is_none() {
            for (mi, (owner, merged, bump_if_unchanged, needs_bump)) in
                prepared_marks.iter_mut().enumerate()
            {
                if handled_primary_mark == Some(mi) {
                    continue;
                }
                let stamps_before = state.ledger.armed_invalidation_epoch();
                let item_pages_before = changed_pages.len();
                let range_slice: &[(GuestPAddr, ByteLen)] = if merged.len() <= stack_ranges.len() {
                    for (slot, &(start, end)) in stack_ranges.iter_mut().zip(merged.iter()) {
                        *slot = (GuestPAddr::new(start), ByteLen::new(end.saturating_sub(start)));
                    }
                    stack_ranges.get(..merged.len()).unwrap_or(&[])
                } else {
                    heap_ranges.clear();
                    heap_ranges.extend(merged.iter().map(|&(start, end)| {
                        (GuestPAddr::new(start), ByteLen::new(end.saturating_sub(start)))
                    }));
                    heap_ranges.as_slice()
                };
                match state.ledger.mark_gpu_producer_ranges_batch_only(
                    *owner,
                    range_slice,
                    work_seq,
                    fence_seq,
                ) {
                    Ok(batch) => {
                        collect_transition_pages(&batch, guest_per_host, &mut changed_pages);
                    }
                    Err(err) => {
                        batch_err = Some(err.into());
                    }
                }
                let stamps_ended = state.ledger.armed_invalidation_epoch() != stamps_before;
                let item_had_prot_change = changed_pages.len() != item_pages_before;
                if *bump_if_unchanged || stamps_ended || item_had_prot_change {
                    *needs_bump = true;
                    any_epoch_bump = true;
                }
                if batch_err.is_some() {
                    break;
                }
            }
        }
        if batch_err.is_none() {
            for (ti, &(owner, ranges)) in validated_trims.iter().enumerate() {
                if ti < 64 && (handled_trims_mask & (1_u64 << ti)) != 0 {
                    continue;
                }
                let outcome = state.ledger.trim_producer_owner_ranges(owner, ranges);
                collect_transition_pages(
                    &outcome.protection_batch,
                    guest_per_host,
                    &mut changed_pages,
                );
            }
            for (di, &image_handle) in discards.iter().enumerate() {
                if di < 64 && (handled_discards_mask & (1_u64 << di)) != 0 {
                    continue;
                }
                let outcome = state.ledger.discard_producer_owner_for_recovery(
                    ProducerOwner::Image(image_handle),
                    ProducerDiscardReason::PolicyEvictionRecovery,
                );
                collect_transition_pages(
                    &outcome.protection_batch,
                    guest_per_host,
                    &mut changed_pages,
                );
            }
        }
        let mut sync_err: Option<HostMemoryError> = None;
        // Always publish dirty `PageStampMirror` entries even when `changed_pages` is empty
        // (e.g. `forget_leftovers` trims/discards leaving host PTEs `NoAccess` via `left_closed`
        // while clearing `GPU_DIRTY_BIT` and restoring `PageProtectionState::Armed`).
        sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
        if !changed_pages.is_empty()
            && let Some(binding) = &self.fastmem
        {
            changed_pages.sort_unstable();
            changed_pages.dedup();
            let reserved_pages = self.trapped_reservation_pages();
            if let Err(err) = sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &changed_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::MarkBatch,
            ) {
                sync_err = Some(err);
            }
        }
        // Bump region and global epochs AFTER protection sync so ordering matches
        // `mark_image_producer_physical_ranges_inner`.
        if any_epoch_bump && (sync_err.is_none() || batch_err.is_some()) {
            for (_, merged, _, needs_bump) in &prepared_marks {
                if *needs_bump {
                    for &(start, end) in merged {
                        self.bump_region_write_epochs(
                            &mut state.ledger,
                            GuestPAddr::new(start),
                            ByteLen::new(end.saturating_sub(start)),
                        );
                    }
                }
            }
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
        }
        if let Some(err) = batch_err {
            return Err(err);
        }
        if let Some(err) = sync_err {
            return Err(err);
        }
        Ok(())
    }

    /// Registers a single 4 KiB report page as a whole-page GPU producer when unwatched, or only
    /// `[exact_paddr, exact_paddr + exact_len)` otherwise. Returns `true` if registered whole-page.
    pub fn try_mark_image_producer_whole_page_if_unwatched(
        &self,
        image_handle: ImageHandle,
        page_paddr: GuestPAddr,
        exact_paddr: GuestPAddr,
        exact_len: ByteLen,
        fence_seq: GpuFenceSeq,
        work_seq: WorkSeq,
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        if work_seq == WorkSeq::ZERO {
            return Err(PageLedgerError::InvalidWritePos.into());
        }
        if exact_len.is_zero() {
            return Ok(false);
        }
        let _ = self
            .device_memory
            .validate_physical_range(page_paddr, ByteLen::new(GUEST_PAGE_SIZE))?;
        let _ = self
            .device_memory
            .validate_physical_range(exact_paddr, exact_len)?;
        let mut state = self.lock_gate()?;
        let owner = ProducerOwner::Image(image_handle);
        let page_start = page_paddr.get();
        let page_end = page_start.saturating_add(GUEST_PAGE_SIZE);
        let exact_end = exact_paddr.get().saturating_add(exact_len.get());
        let valid_page = (page_start & (GUEST_PAGE_SIZE - 1)) == 0
            && exact_paddr.get() >= page_start
            && exact_end <= page_end;
        if state.read_trap_mode != ReadTrapMode::Verify
            && valid_page
            && let Some((pg, is_left_closed)) = state.ledger.is_page_unwatched_for_report(page_paddr)?
            && !state
                .unprotected_report_pages
                .get(&pg)
                .is_some_and(|&(other, _, _)| other != image_handle)
        {
            if is_left_closed {
                let opened = state.ledger.open_left_closed_run(
                    pg,
                    PageIndex::new(pg.get().saturating_add(1)),
                    0,
                    false,
                );
                if !opened.is_empty()
                    && let Some(binding) = &self.fastmem
                {
                    sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
                    let reserved_pages = self.trapped_reservation_pages();
                    sync_shared_fastmem_for_physical_pages(
                        binding,
                        &self.device_memory,
                        &state.ledger,
                        &reserved_pages,
                        &opened,
                        &self.fastmem_vm_failures,
                        &self.fastmem_protection_updates,
                        ProtectSite::OpenCpu,
                    )?;
                }
            }
            state.insert_unprotected_report(image_handle, pg, work_seq, fence_seq);
            return Ok(true);
        }
        state.remove_unprotected_report(image_handle);
        let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
        let stamps_before = state.ledger.armed_invalidation_epoch();
        let (whole_page, batch) = state.ledger.mark_gpu_producer_whole_page_if_unwatched(
            owner,
            page_paddr,
            exact_paddr,
            exact_len,
            work_seq,
            fence_seq,
        )?;
        sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
        let mut changed_stack = [PageIndex::new(0); 8];
        let mut changed_len = 0usize;
        let mut changed_overflow: Vec<PageIndex> = Vec::new();
        for tr in batch.transitions() {
            let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
            let count = tr.host_page_count.saturating_mul(guest_per_host);
            for idx in p0..p0.saturating_add(count) {
                let pg = PageIndex::new(idx);
                if changed_overflow.is_empty()
                    && let Some(slot) = changed_stack.get_mut(changed_len)
                {
                    *slot = pg;
                    changed_len = changed_len.saturating_add(1);
                } else {
                    if changed_overflow.is_empty() {
                        changed_overflow
                            .extend_from_slice(changed_stack.get(..changed_len).unwrap_or(&[]));
                    }
                    changed_overflow.push(pg);
                }
            }
        }
        if (changed_len > 0 || !changed_overflow.is_empty())
            && let Some(binding) = &self.fastmem
        {
            let reserved_pages = self.trapped_reservation_pages();
            let changed_slice = if changed_overflow.is_empty() {
                let s = changed_stack.get_mut(..changed_len).unwrap_or(&mut []);
                s.sort_unstable();
                let mut write = 0usize;
                for read in 0..s.len() {
                    if write == 0 || s.get(read) != s.get(write.saturating_sub(1)) {
                        if let Some(&val) = s.get(read)
                            && let Some(dst) = s.get_mut(write)
                        {
                            *dst = val;
                        }
                        write = write.saturating_add(1);
                    }
                }
                s.get(..write).unwrap_or(&[])
            } else {
                changed_overflow.sort_unstable();
                changed_overflow.dedup();
                changed_overflow.as_slice()
            };
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                changed_slice,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::MarkRep,
            )?;
        }
        let stamps_ended = state.ledger.armed_invalidation_epoch() != stamps_before;
        // Unwatched whole-page report registration writes no bytes to guest RAM yet (landing
        // writes and bumps write epochs) and invalidates zero watches; `dirty_ssbos` +
        // `PageStampMirror` + fastmem `NoAccess` already guard every reader. Avoiding global
        // `non_inline_write_epoch` bumps here prevents ~75/frame cross-subsystem cache churn.
        if !whole_page || stamps_ended {
            if whole_page {
                self.bump_region_write_epochs(
                    &mut state.ledger,
                    page_paddr,
                    ByteLen::new(GUEST_PAGE_SIZE),
                );
            } else {
                self.bump_region_write_epochs(&mut state.ledger, exact_paddr, exact_len);
            }
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
        }
        Ok(whole_page)
    }

    /// Narrows a previously whole-page report producer extent on `page_paddr` to `exact_ranges`.
    pub fn narrow_image_producer_page_extents(
        &self,
        image_handle: ImageHandle,
        page_paddr: GuestPAddr,
        exact_ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        if exact_ranges.is_empty() {
            return Ok(false);
        }
        let _ = self
            .device_memory
            .validate_physical_range(page_paddr, ByteLen::new(GUEST_PAGE_SIZE))?;
        let mut state = self.lock_gate()?;
        if let Some((_rep_pg, rep_ws, rep_fs)) = state.remove_unprotected_report(image_handle) {
            let page_start = page_paddr.get();
            let page_end = page_start.saturating_add(GUEST_PAGE_SIZE);
            let owner = ProducerOwner::Image(image_handle);
            let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
            let stamps_before = state.ledger.armed_invalidation_epoch();
            let mut changed_pages: Vec<PageIndex> = Vec::new();
            let mut any_clipped = false;
            for &(pa, len) in exact_ranges {
                let s = pa.get().max(page_start);
                let e = pa.get().saturating_add(len.get()).min(page_end);
                if s >= e {
                    continue;
                }
                any_clipped = true;
                let batch = state.ledger.mark_gpu_producer_batch_only(
                    owner,
                    GuestPAddr::new(s),
                    ByteLen::new(e.saturating_sub(s)),
                    rep_ws,
                    rep_fs,
                )?;
                collect_transition_pages(&batch, guest_per_host, &mut changed_pages);
            }
            if any_clipped {
                sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
                if !changed_pages.is_empty()
                    && let Some(binding) = &self.fastmem
                {
                    changed_pages.sort_unstable();
                    changed_pages.dedup();
                    let reserved_pages = self.trapped_reservation_pages();
                    sync_shared_fastmem_for_physical_pages(
                        binding,
                        &self.device_memory,
                        &state.ledger,
                        &reserved_pages,
                        &changed_pages,
                        &self.fastmem_vm_failures,
                        &self.fastmem_protection_updates,
                        ProtectSite::MarkRep,
                    )?;
                }
                if state.ledger.armed_invalidation_epoch() != stamps_before {
                    self.bump_region_write_epochs(
                        &mut state.ledger,
                        page_paddr,
                        ByteLen::new(GUEST_PAGE_SIZE),
                    );
                    self.sync_armed_invalidation_epoch(&mut state.ledger);
                    self.bump_all_write_epochs();
                }
            }
            return Ok(any_clipped);
        }
        Ok(state.ledger.narrow_gpu_producer_page_extents(
            ProducerOwner::Image(image_handle),
            page_paddr,
            exact_ranges,
        )?)
    }

    /// Discards unlanded producer extents for an image that was completely overwritten on the GPU
    /// (typically called right after the superseding image has already armed the same pages).
    pub fn discard_image_producer_for_overwrite(
        &self,
        image_handle: ImageHandle,
    ) -> Result<(), HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;
        let _ = state.remove_unprotected_report(image_handle);
        let outcome = state.ledger.discard_producer_owner_for_recovery(
            ProducerOwner::Image(image_handle),
            ProducerDiscardReason::PolicyEvictionRecovery,
        );
        if !outcome.protection_batch.transitions().is_empty()
            && let Some(binding) = &self.fastmem
        {
            let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
            let mut affected_pages = Vec::new();
            for tr in outcome.protection_batch.transitions() {
                let start = tr.start_host_page.get().saturating_mul(guest_per_host);
                let count = tr.host_page_count.saturating_mul(guest_per_host);
                for idx in start..start.saturating_add(count) {
                    affected_pages.push(PageIndex::new(idx));
                }
            }
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &affected_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::Discard,
            )?;
        }
        Ok(())
    }

    /// Discards unlanded producer extents for multiple overwritten images under one coherence
    /// gate lock and one shared fastmem protection sync.
    pub fn discard_image_producers_batch(
        &self,
        image_handles: &[ImageHandle],
    ) -> Result<(), HostMemoryError> {
        if image_handles.is_empty() {
            return Ok(());
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;
        let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
        let mut affected_pages: Vec<PageIndex> = Vec::new();
        for &image_handle in image_handles {
            let _ = state.remove_unprotected_report(image_handle);
            let outcome = state.ledger.discard_producer_owner_for_recovery(
                ProducerOwner::Image(image_handle),
                ProducerDiscardReason::PolicyEvictionRecovery,
            );
            for tr in outcome.protection_batch.transitions() {
                let start = tr.start_host_page.get().saturating_mul(guest_per_host);
                let count = tr.host_page_count.saturating_mul(guest_per_host);
                for idx in start..start.saturating_add(count) {
                    affected_pages.push(PageIndex::new(idx));
                }
            }
        }
        sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
        if !affected_pages.is_empty()
            && let Some(binding) = &self.fastmem
        {
            affected_pages.sort_unstable();
            affected_pages.dedup();
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &affected_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::Discard,
            )?;
        }
        Ok(())
    }

    /// Atomically lands GPU-produced `ranges_and_bytes` for `image_handle` into guest DRAM if
    /// `expected_still_current()` holds under `SessionCoherenceGate`.
    ///
    /// Returns `Ok(false)` without modifying DRAM or clearing `Producer` state when
    /// `expected_still_current()` returns `false` (stale producer generation guard).
    /// Otherwise writes landed bytes to `DeviceMemory` (bumping `write_epoch`,
    /// `region_write_epochs`, and `dirty_pages`), settles matching `PageLedger` producer extents
    /// up to `fence_seq`, and synchronizes shared fastmem protections, returning `Ok(true)`.
    pub fn commit_image_producer_landing_bytes(
        &self,
        image_handle: ImageHandle,
        ranges_and_bytes: &[(GuestPAddr, &[u8])],
        fence_seq: GpuFenceSeq,
        expected_still_current: impl FnOnce() -> bool,
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter_landing() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;
        if !expected_still_current() {
            return Ok(false);
        }

        let mut validated: Vec<(GuestPAddr, ByteLen, &[u8])> =
            Vec::with_capacity(ranges_and_bytes.len());
        let mut affected_pages: Vec<PageIndex> = Vec::new();
        for &(paddr, bytes) in ranges_and_bytes {
            let raw_len =
                u64::try_from(bytes.len()).map_err(|_| HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: ByteLen::new(u64::MAX),
                })?;
            let byte_len = ByteLen::new(raw_len);
            if byte_len.is_zero() {
                continue;
            }
            let _ = self
                .device_memory
                .validate_physical_range(paddr, byte_len)?;
            let (start_page, end_page) = page_span_for_range(paddr, byte_len).ok_or(
                HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: byte_len,
                },
            )?;
            for page_idx in start_page..end_page {
                affected_pages.push(PageIndex::new(page_idx));
            }
            validated.push((paddr, byte_len, bytes));
        }
        if validated.is_empty() {
            return Ok(true);
        }

        let non_empty_u64 = u64::try_from(validated.len()).unwrap_or(u64::MAX);
        if !has_content_epoch_headroom(state.ledger.current_content_epoch(), non_empty_u64) {
            return Err(HostMemoryError::CoherenceFault(
                CoherenceFaultKind::LedgerError,
            ));
        }

        let frame_id = state.current_frame_id;
        let owner = ProducerOwner::Image(image_handle);
        let max_write_pos = WritePos::submit_end(WorkSeq::new(u64::MAX));
        if state.remove_unprotected_report(image_handle).is_some() {
            let mut cleared_pages: Vec<PageIndex> = Vec::new();
            let mut prot_pages: Vec<PageIndex> = Vec::new();
            let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
            let mut bumped_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::with_capacity(validated.len());
            for (paddr, byte_len, bytes) in validated {
                if bytes.len() == 16 {
                    self.device_memory.write_physical(paddr, &bytes[..8])?;
                    std::sync::atomic::fence(Ordering::Release);
                    self.device_memory.write_physical(
                        GuestPAddr::new(paddr.get().saturating_add(8)),
                        &bytes[8..],
                    )?;
                } else {
                    self.device_memory.write_physical(paddr, bytes)?;
                }
                bumped_ranges.push((paddr, byte_len));
                let invalidated = self
                    .exclusive_monitor
                    .invalidate_physical_range_returning_cleared(paddr, byte_len);
                for page in invalidated {
                    if !cleared_pages.contains(&page) {
                        cleared_pages.push(page);
                    }
                }
                if let CpuWriteOutcome::Applied {
                    protection_batch, ..
                } = state.ledger.record_guest_ram_write(
                    paddr,
                    byte_len,
                    EmulatorWriteKind::ReadbackLanding,
                    frame_id,
                )? {
                    for tr in protection_batch.transitions() {
                        let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
                        let count = tr.host_page_count.saturating_mul(guest_per_host);
                        for idx in p0..p0.saturating_add(count) {
                            prot_pages.push(PageIndex::new(idx));
                        }
                    }
                }
            }
            prot_pages.extend(cleared_pages);
            if !prot_pages.is_empty()
                && let Some(binding) = &self.fastmem
            {
                prot_pages.sort_unstable();
                prot_pages.dedup();
                sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
                let reserved_pages = self.trapped_reservation_pages();
                sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    &prot_pages,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                    ProtectSite::LandImg,
                )?;
            }
            for (paddr, byte_len) in bumped_ranges {
                self.bump_region_write_epochs(&mut state.ledger, paddr, byte_len);
            }
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
            return Ok(true);
        }
        let mut cleared_pages: Vec<PageIndex> = Vec::new();
        let mut bumped_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::with_capacity(validated.len());

        for (paddr, byte_len, bytes) in validated {
            self.device_memory.write_physical(paddr, bytes)?;
            bumped_ranges.push((paddr, byte_len));
            let invalidated = self
                .exclusive_monitor
                .invalidate_physical_range_returning_cleared(paddr, byte_len);
            for page in invalidated {
                if !cleared_pages.contains(&page) {
                    cleared_pages.push(page);
                }
            }
            let _ = state.ledger.record_guest_ram_write(
                paddr,
                byte_len,
                EmulatorWriteKind::ReadbackLanding,
                frame_id,
            )?;
            let extents =
                state
                    .ledger
                    .owner_extents_in_range_at(owner, paddr, byte_len, max_write_pos)?;
            for ext in extents {
                state
                    .ledger
                    .record_landed_write_pos(ext.paddr, ext.len, ext.write_pos)?;
                if matches!(
                    state.ledger.disarm_gpu_producer_extent_at(
                        owner,
                        ext.paddr,
                        ext.len,
                        ext.arm_gen,
                        ext.write_pos,
                        ext.fence_seq,
                        ext.write_pos,
                        fence_seq,
                    )?,
                    DisarmOutcome::StaleSuperseded { .. }
                ) {
                    return Err(HostMemoryError::CoherenceFault(
                        CoherenceFaultKind::LedgerError,
                    ));
                }
            }
        }

        affected_pages.extend(cleared_pages);
        affected_pages.sort_unstable();
        affected_pages.dedup();
        if let Some(binding) = &self.fastmem {
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &affected_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::LandImg,
            )?;
        }
        for (paddr, byte_len) in bumped_ranges {
            self.bump_region_write_epochs(&mut state.ledger, paddr, byte_len);
        }
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        self.bump_all_write_epochs();
        Ok(true)
    }

    /// Atomically lands sparse GPU-modified spans of a resident SSBO producer into guest DRAM and
    /// disarms `ProducerOwner::Image(image_handle)` across all `full_phys_ranges` (including pages
    /// whose contents did not change), restoring shared fastmem protections.
    pub fn commit_ssbo_producer_landing_bytes(
        &self,
        image_handle: ImageHandle,
        full_phys_ranges: &[(GuestPAddr, ByteLen)],
        changed_writes: &[(GuestPAddr, &[u8])],
        fence_seq: GpuFenceSeq,
    ) -> Result<(), HostMemoryError> {
        let _ = self.commit_ssbo_producer_landing_bytes_inner(
            image_handle,
            full_phys_ranges,
            changed_writes,
            fence_seq,
            None,
        )?;
        Ok(())
    }

    /// Commits a batch of sparse GPU-modified SSBO / report producer landings under ONE
    /// `AdmissionGate` guard, ONE `SessionCoherenceGate` lock, ONE coalesced shared-fastmem
    /// protection update, and ONE `armed_invalidation_epoch` + `write_epoch` publication.
    ///
    /// Stale items (where `max_work_seq` has been superseded or no active extent remains) and
    /// empty items record `false` in the returned vector without aborting the rest of the batch.
    #[expect(
        clippy::too_many_lines,
        reason = "single ordered batch landing sharing one gate, fastmem sync, and epoch bump"
    )]
    pub fn commit_ssbo_producer_landing_batch(
        &self,
        items: &[SsboProducerLandingBatchItem<'_>],
    ) -> Result<Vec<bool>, HostMemoryError> {
        let rearm_flags = vec![false; items.len()];
        self.commit_ssbo_producer_landing_batch_inner(items, &rearm_flags)
            .map(|outs| outs.into_iter().map(|o| o.landed).collect())
    }

    /// Like [`Self::commit_ssbo_producer_landing_batch`], but for items with `rearm_ro[i] == true`
    /// atomically transitions newly unowned landed pages from `Untracked`/`Quiet` directly to
    /// `Armed` (`PAGE_READONLY`) inside the same coherence gate lock and `VirtualProtect` batch,
    /// returning `(page, pre_land_epoch, post_land_epoch)` so `SsboContentCache` can advance its
    /// stamps without a second `VirtualProtect` or a redundant readback-and-upload round-trip.
    pub fn commit_ssbo_producer_landing_batch_with_rearm(
        &self,
        items: &[SsboProducerLandingBatchItem<'_>],
        rearm_ro: &[bool],
    ) -> Result<Vec<SsboProducerLandingBatchOutcome>, HostMemoryError> {
        self.commit_ssbo_producer_landing_batch_inner(items, rearm_ro)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single ordered batch landing sharing one gate, fastmem sync, optional RO re-arm, and epoch bump"
    )]
    fn commit_ssbo_producer_landing_batch_inner(
        &self,
        items: &[SsboProducerLandingBatchItem<'_>],
        rearm_ro: &[bool],
    ) -> Result<Vec<SsboProducerLandingBatchOutcome>, HostMemoryError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let Some(_admission) = self.admission.try_enter_landing() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        // Pre-validate every item OUTSIDE the global coherence gate so guest CPU cores and GPU
        // threads never stall on range validation or Vec allocations.
        let mut prepared_items = Vec::with_capacity(items.len());
        let mut total_non_empty_writes: u64 = 0;
        for (idx, item) in items.iter().enumerate() {
            let mut validated_writes: Vec<(GuestPAddr, ByteLen, &[u8])> =
                Vec::with_capacity(item.changed_writes.len());
            for &(paddr, bytes) in item.changed_writes {
                let raw_len = u64::try_from(bytes.len()).map_err(|_| {
                    HostMemoryError::PhysicalRangeOverflow {
                        paddr,
                        len: ByteLen::new(u64::MAX),
                    }
                })?;
                let byte_len = ByteLen::new(raw_len);
                if byte_len.is_zero() {
                    continue;
                }
                let _ = self
                    .device_memory
                    .validate_physical_range(paddr, byte_len)?;
                validated_writes.push((paddr, byte_len, bytes));
            }
            let mut validated_full: Vec<(GuestPAddr, ByteLen)> =
                Vec::with_capacity(item.full_phys_ranges.len());
            for &(paddr, byte_len) in item.full_phys_ranges {
                if byte_len.is_zero() {
                    continue;
                }
                let _ = self
                    .device_memory
                    .validate_physical_range(paddr, byte_len)?;
                let _ = page_span_for_range(paddr, byte_len).ok_or(
                    HostMemoryError::PhysicalRangeOverflow {
                        paddr,
                        len: byte_len,
                    },
                )?;
                validated_full.push((paddr, byte_len));
            }
            total_non_empty_writes = total_non_empty_writes
                .saturating_add(u64::try_from(validated_writes.len()).unwrap_or(u64::MAX));
            let want_rearm = rearm_ro.get(idx).copied().unwrap_or(false);
            prepared_items.push((item, validated_writes, validated_full, want_rearm));
        }

        let mut state = self.lock_gate()?;
        let frame_id = state.current_frame_id;
        let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
        let max_write_pos = WritePos::submit_end(WorkSeq::new(u64::MAX));
        let mut results: Vec<SsboProducerLandingBatchOutcome> = Vec::with_capacity(items.len());
        let mut affected_pages: Vec<PageIndex> = Vec::new();
        let mut cleared_pages: Vec<PageIndex> = Vec::new();
        let mut bumped_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::new();
        let mut any_landed = false;
        let mut any_bytes_written = false;
        if total_non_empty_writes > 0
            && !has_content_epoch_headroom(
                state.ledger.current_content_epoch(),
                total_non_empty_writes,
            )
        {
            return Err(HostMemoryError::CoherenceFault(
                CoherenceFaultKind::LedgerError,
            ));
        }

        let mut apply_res: Result<(), HostMemoryError> = Ok(());
        for (item, validated_writes, validated_full, want_rearm) in prepared_items {
            if validated_writes.is_empty() && validated_full.is_empty() {
                results.push(SsboProducerLandingBatchOutcome {
                    landed: item.max_work_seq.is_none(),
                    rearmed_stamps: Vec::new(),
                });
                continue;
            }
            if let Some(&(_rep_pg, rep_ws, _rep_fs)) =
                state.unprotected_reports.get(&item.image_handle)
            {
                if let Some(limit_ws) = item.max_work_seq
                    && rep_ws > limit_ws
                {
                    results.push(SsboProducerLandingBatchOutcome {
                        landed: false,
                        rearmed_stamps: Vec::new(),
                    });
                    continue;
                }
                let mut written: Vec<(GuestPAddr, ByteLen)> = Vec::new();
                for (paddr, byte_len, bytes) in validated_writes {
                    // For 16-byte report writes (value + timestamp), publish value before timestamp
                    // with a Release fence so polling guest cores see the completed value.
                    if bytes.len() == 16 {
                        if let Err(err) = self.device_memory.write_physical(paddr, &bytes[..8]) {
                            apply_res = Err(err);
                            break;
                        }
                        std::sync::atomic::fence(Ordering::Release);
                        if let Err(err) = self.device_memory.write_physical(
                            GuestPAddr::new(paddr.get().saturating_add(8)),
                            &bytes[8..],
                        ) {
                            apply_res = Err(err);
                            break;
                        }
                    } else if let Err(err) = self.device_memory.write_physical(paddr, bytes) {
                        apply_res = Err(err);
                        break;
                    }
                    match written.last_mut() {
                        Some((start, len)) if continues_in_page(*start, *len, paddr) => {
                            let end = paddr.get().saturating_add(byte_len.get());
                            *len = ByteLen::new(len.get().max(end.saturating_sub(start.get())));
                        }
                        _ => written.push((paddr, byte_len)),
                    }
                }
                if apply_res.is_err() {
                    break;
                }
                if !written.is_empty() {
                    any_bytes_written = true;
                    any_landed = true;
                }
                for (paddr, byte_len) in written {
                    bumped_ranges.push((paddr, byte_len));
                    let invalidated = self
                        .exclusive_monitor
                        .invalidate_physical_range_returning_cleared(paddr, byte_len);
                    for page in invalidated {
                        if !cleared_pages.contains(&page) {
                            cleared_pages.push(page);
                        }
                    }
                    match state.ledger.record_guest_ram_write(
                        paddr,
                        byte_len,
                        EmulatorWriteKind::ReadbackLanding,
                        frame_id,
                    ) {
                        Ok(CpuWriteOutcome::Applied {
                            protection_batch, ..
                        }) => {
                            for tr in protection_batch.transitions() {
                                let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
                                let count = tr.host_page_count.saturating_mul(guest_per_host);
                                for idx in p0..p0.saturating_add(count) {
                                    affected_pages.push(PageIndex::new(idx));
                                }
                            }
                        }
                        Ok(_) => {
                            apply_res = Err(HostMemoryError::CoherenceFault(
                                CoherenceFaultKind::LedgerError,
                            ));
                            break;
                        }
                        Err(err) => {
                            apply_res = Err(err.into());
                            break;
                        }
                    }
                }
                if apply_res.is_err() {
                    break;
                }
                if !validated_full.is_empty() {
                    let _ = state.remove_unprotected_report(item.image_handle);
                }
                results.push(SsboProducerLandingBatchOutcome {
                    landed: true,
                    rearmed_stamps: Vec::new(),
                });
                continue;
            }
            let owner = ProducerOwner::Image(item.image_handle);
            if let Some(limit_ws) = item.max_work_seq {
                let limit_pos = WritePos::submit_end(limit_ws);
                let mut any_extent = false;
                let mut superseded = false;
                for &(paddr, byte_len) in &validated_full {
                    let extents = match state.ledger.owner_extents_in_range_at(
                        owner,
                        paddr,
                        byte_len,
                        max_write_pos,
                    ) {
                        Ok(extents) => extents,
                        Err(err) => {
                            apply_res = Err(err.into());
                            break;
                        }
                    };
                    for ext in extents {
                        any_extent = true;
                        if ext.write_pos > limit_pos {
                            superseded = true;
                            break;
                        }
                    }
                    if superseded {
                        break;
                    }
                }
                if apply_res.is_err() {
                    break;
                }
                if !any_extent || superseded {
                    results.push(SsboProducerLandingBatchOutcome {
                        landed: false,
                        rearmed_stamps: Vec::new(),
                    });
                    continue;
                }
            }
            const MAX_REARM_PAGES_PER_ITEM: usize = 2048;
            let mut cand_pre: Vec<(PageIndex, ContentEpoch)> = Vec::new();
            if want_rearm && !validated_full.is_empty() {
                for &(paddr, byte_len) in &validated_full {
                    if cand_pre.len() >= MAX_REARM_PAGES_PER_ITEM {
                        break;
                    }
                    if let Some((p0, p1)) = page_span_for_range(paddr, byte_len) {
                        for raw_pg in p0..p1 {
                            if cand_pre.len() >= MAX_REARM_PAGES_PER_ITEM {
                                break;
                            }
                            let pg = PageIndex::new(raw_pg);
                            if let Ok(snap) = state.ledger.page_snapshot(pg) {
                                cand_pre.push((pg, snap.content_epoch));
                            }
                        }
                    }
                }
                if cand_pre.len() > 1 {
                    cand_pre.sort_unstable_by_key(|&(pg, _)| pg);
                    cand_pre.dedup_by_key(|(pg, _)| *pg);
                }
            }
            let mut written: Vec<(GuestPAddr, ByteLen)> = Vec::new();
            for (paddr, byte_len, bytes) in validated_writes {
                if let Err(err) = self.device_memory.write_physical(paddr, bytes) {
                    apply_res = Err(err);
                    break;
                }
                match written.last_mut() {
                    Some((start, len)) if continues_in_page(*start, *len, paddr) => {
                        let end = paddr.get().saturating_add(byte_len.get());
                        *len = ByteLen::new(len.get().max(end.saturating_sub(start.get())));
                    }
                    _ => written.push((paddr, byte_len)),
                }
            }
            if !written.is_empty() {
                any_bytes_written = true;
                any_landed = true;
            }
            if apply_res.is_err() {
                break;
            }
            for (paddr, byte_len) in written {
                bumped_ranges.push((paddr, byte_len));
                let invalidated = self
                    .exclusive_monitor
                    .invalidate_physical_range_returning_cleared(paddr, byte_len);
                for page in invalidated {
                    if !cleared_pages.contains(&page) {
                        cleared_pages.push(page);
                    }
                }
                match state.ledger.record_guest_ram_write(
                    paddr,
                    byte_len,
                    EmulatorWriteKind::ReadbackLanding,
                    frame_id,
                ) {
                    Ok(CpuWriteOutcome::Applied {
                        protection_batch, ..
                    }) => {
                        for tr in protection_batch.transitions() {
                            let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
                            let count = tr.host_page_count.saturating_mul(guest_per_host);
                            for idx in p0..p0.saturating_add(count) {
                                affected_pages.push(PageIndex::new(idx));
                            }
                        }
                    }
                    Ok(CpuWriteOutcome::BlockedByProducer { .. }) => {}
                    Err(err) => {
                        apply_res = Err(err.into());
                        break;
                    }
                }
            }
            if apply_res.is_err() {
                break;
            }
            for (paddr, byte_len) in validated_full {
                let extents = match state.ledger.owner_extents_in_range_at(
                    owner,
                    paddr,
                    byte_len,
                    max_write_pos,
                ) {
                    Ok(extents) => extents,
                    Err(err) => {
                        apply_res = Err(err.into());
                        break;
                    }
                };
                for ext in extents {
                    if let Err(err) =
                        state
                            .ledger
                            .record_landed_write_pos(ext.paddr, ext.len, ext.write_pos)
                    {
                        apply_res = Err(err.into());
                        break;
                    }
                    any_landed = true;
                    match state.ledger.disarm_gpu_producer_extent_at(
                        owner,
                        ext.paddr,
                        ext.len,
                        ext.arm_gen,
                        ext.write_pos,
                        ext.fence_seq,
                        ext.write_pos,
                        item.fence_seq,
                    ) {
                        Ok(DisarmOutcome::StaleSuperseded { .. }) => {
                            apply_res = Err(HostMemoryError::CoherenceFault(
                                CoherenceFaultKind::LedgerError,
                            ));
                            break;
                        }
                        Ok(DisarmOutcome::Disarmed {
                            protection_batch, ..
                        }) => {
                            for tr in protection_batch.transitions() {
                                let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
                                let count = tr.host_page_count.saturating_mul(guest_per_host);
                                for idx in p0..p0.saturating_add(count) {
                                    affected_pages.push(PageIndex::new(idx));
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            apply_res = Err(err.into());
                            break;
                        }
                    }
                }
                if apply_res.is_err() {
                    break;
                }
            }
            if apply_res.is_err() {
                break;
            }
            let mut rearmed_stamps: Vec<(PageIndex, ContentEpoch, ContentEpoch)> = Vec::new();
            if !cand_pre.is_empty() {
                let mut rearm_pages: Vec<PageIndex> = Vec::with_capacity(cand_pre.len());
                let mut kept_pre: Vec<(PageIndex, ContentEpoch)> =
                    Vec::with_capacity(cand_pre.len());
                for (pg, pre_ep) in cand_pre {
                    if !state.ledger.page_skip_land_rearm(pg)
                        && let Ok(snap) = state.ledger.page_snapshot(pg)
                        && matches!(
                            snap.protection_state,
                            PageProtectionState::Untracked
                                | PageProtectionState::Quiet
                                | PageProtectionState::Armed
                        )
                    {
                        rearm_pages.push(pg);
                        kept_pre.push((pg, pre_ep));
                    }
                }
                if !rearm_pages.is_empty()
                    && let Ok(ArmRoPagesOutcome::Armed {
                        changed_pages,
                        stamps,
                    }) = state
                        .ledger
                        .arm_ro_and_snapshot_pages_for_land(&rearm_pages, &[])
                {
                    affected_pages.extend(changed_pages);
                    rearmed_stamps.reserve(stamps.len());
                    for ((pre_pg, pre_ep), (post_pg, post_ep)) in
                        kept_pre.into_iter().zip(stamps.into_iter())
                    {
                        if pre_pg == post_pg {
                            rearmed_stamps.push((post_pg, pre_ep, post_ep));
                        }
                    }
                }
            }
            any_landed = true;
            results.push(SsboProducerLandingBatchOutcome {
                landed: true,
                rearmed_stamps,
            });
        }

        // Always sync fastmem protections and epochs if ANY item mutated RAM or ledger.
        let mut finalize_res: Result<(), HostMemoryError> = Ok(());
        if any_landed {
            affected_pages.extend(cleared_pages);
            affected_pages.sort_unstable();
            affected_pages.dedup();
            if !affected_pages.is_empty()
                && let Some(binding) = &self.fastmem
            {
                sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
                let reserved_pages = self.trapped_reservation_pages();
                finalize_res = sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    &affected_pages,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                    ProtectSite::LandSsbo,
                );
            }
            for (paddr, byte_len) in bumped_ranges {
                self.bump_region_write_epochs(&mut state.ledger, paddr, byte_len);
            }
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            if any_bytes_written {
                self.bump_all_write_epochs();
            }
        }
        apply_res?;
        finalize_res?;
        Ok(results)
    }

    /// Conditionally commits sparse GPU-modified SSBO bytes and disarms `image_handle` ONLY IF
    /// every active extent of `image_handle` in `full_phys_ranges` has `write_pos <= max_work_seq`
    /// (atomically under `SessionCoherenceGate`).
    ///
    /// Returns `Ok(true)` if the producer was still at or below `max_work_seq` and landed;
    /// returns `Ok(false)` (leaving guest RAM and producer protections untouched) if a newer GPU
    /// write (`work_seq > max_work_seq`) already superseded it or it was already landed.
    pub fn commit_ssbo_producer_landing_bytes_if_work_seq(
        &self,
        image_handle: ImageHandle,
        full_phys_ranges: &[(GuestPAddr, ByteLen)],
        changed_writes: &[(GuestPAddr, &[u8])],
        fence_seq: GpuFenceSeq,
        max_work_seq: WorkSeq,
    ) -> Result<bool, HostMemoryError> {
        self.commit_ssbo_producer_landing_bytes_inner(
            image_handle,
            full_phys_ranges,
            changed_writes,
            fence_seq,
            Some(max_work_seq),
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single ordered landing with its rollback"
    )]
    fn commit_ssbo_producer_landing_bytes_inner(
        &self,
        image_handle: ImageHandle,
        full_phys_ranges: &[(GuestPAddr, ByteLen)],
        changed_writes: &[(GuestPAddr, &[u8])],
        fence_seq: GpuFenceSeq,
        max_work_seq: Option<WorkSeq>,
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter_landing() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut state = self.lock_gate()?;

        let mut validated_writes: Vec<(GuestPAddr, ByteLen, &[u8])> =
            Vec::with_capacity(changed_writes.len());
        let mut affected_pages: Vec<PageIndex> = Vec::new();
        for &(paddr, bytes) in changed_writes {
            let raw_len =
                u64::try_from(bytes.len()).map_err(|_| HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: ByteLen::new(u64::MAX),
                })?;
            let byte_len = ByteLen::new(raw_len);
            if byte_len.is_zero() {
                continue;
            }
            let _ = self
                .device_memory
                .validate_physical_range(paddr, byte_len)?;
            validated_writes.push((paddr, byte_len, bytes));
        }

        let mut validated_full: Vec<(GuestPAddr, ByteLen)> =
            Vec::with_capacity(full_phys_ranges.len());
        for &(paddr, byte_len) in full_phys_ranges {
            if byte_len.is_zero() {
                continue;
            }
            let _ = self
                .device_memory
                .validate_physical_range(paddr, byte_len)?;
            let (start_page, end_page) = page_span_for_range(paddr, byte_len).ok_or(
                HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: byte_len,
                },
            )?;
            for page_idx in start_page..end_page {
                affected_pages.push(PageIndex::new(page_idx));
            }
            validated_full.push((paddr, byte_len));
        }

        if validated_writes.is_empty() && validated_full.is_empty() {
            return Ok(max_work_seq.is_none());
        }
        let non_empty_u64 = u64::try_from(validated_writes.len()).unwrap_or(u64::MAX);
        if non_empty_u64 > 0
            && !has_content_epoch_headroom(state.ledger.current_content_epoch(), non_empty_u64)
        {
            return Err(HostMemoryError::CoherenceFault(
                CoherenceFaultKind::LedgerError,
            ));
        }

        let frame_id = state.current_frame_id;
        let owner = ProducerOwner::Image(image_handle);
        let max_write_pos = WritePos::submit_end(WorkSeq::new(u64::MAX));
        if let Some(&(_rep_pg, rep_ws, _rep_fs)) = state.unprotected_reports.get(&image_handle) {
            if let Some(limit_ws) = max_work_seq
                && rep_ws > limit_ws
            {
                return Ok(false);
            }
            let mut cleared_pages: Vec<PageIndex> = Vec::new();
            let mut prot_pages: Vec<PageIndex> = Vec::new();
            let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
            let mut written: Vec<(GuestPAddr, ByteLen)> = Vec::new();
            for (paddr, byte_len, bytes) in validated_writes {
                if bytes.len() == 16 {
                    self.device_memory.write_physical(paddr, &bytes[..8])?;
                    std::sync::atomic::fence(Ordering::Release);
                    self.device_memory.write_physical(
                        GuestPAddr::new(paddr.get().saturating_add(8)),
                        &bytes[8..],
                    )?;
                } else {
                    self.device_memory.write_physical(paddr, bytes)?;
                }
                match written.last_mut() {
                    Some((start, len)) if continues_in_page(*start, *len, paddr) => {
                        let end = paddr.get().saturating_add(byte_len.get());
                        *len = ByteLen::new(len.get().max(end.saturating_sub(start.get())));
                    }
                    _ => written.push((paddr, byte_len)),
                }
            }
            let mut bumped_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::with_capacity(written.len());
            for (paddr, byte_len) in written {
                bumped_ranges.push((paddr, byte_len));
                let invalidated = self
                    .exclusive_monitor
                    .invalidate_physical_range_returning_cleared(paddr, byte_len);
                for page in invalidated {
                    if !cleared_pages.contains(&page) {
                        cleared_pages.push(page);
                    }
                }
                if let CpuWriteOutcome::Applied {
                    protection_batch, ..
                } = state.ledger.record_guest_ram_write(
                    paddr,
                    byte_len,
                    EmulatorWriteKind::ReadbackLanding,
                    frame_id,
                )? {
                    for tr in protection_batch.transitions() {
                        let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
                        let count = tr.host_page_count.saturating_mul(guest_per_host);
                        for idx in p0..p0.saturating_add(count) {
                            prot_pages.push(PageIndex::new(idx));
                        }
                    }
                }
            }
            let _ = state.remove_unprotected_report(image_handle);
            prot_pages.extend(cleared_pages);
            if !prot_pages.is_empty()
                && let Some(binding) = &self.fastmem
            {
                prot_pages.sort_unstable();
                prot_pages.dedup();
                sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
                let reserved_pages = self.trapped_reservation_pages();
                sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    &prot_pages,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                    ProtectSite::LandSsbo,
                )?;
            }
            for (paddr, byte_len) in bumped_ranges {
                self.bump_region_write_epochs(&mut state.ledger, paddr, byte_len);
            }
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
            return Ok(true);
        }
        if let Some(limit_ws) = max_work_seq {
            let limit_pos = WritePos::submit_end(limit_ws);
            let mut any_extent = false;
            for &(paddr, byte_len) in &validated_full {
                let extents = state.ledger.owner_extents_in_range_at(
                    owner,
                    paddr,
                    byte_len,
                    max_write_pos,
                )?;
                for ext in extents {
                    any_extent = true;
                    if ext.write_pos > limit_pos {
                        return Ok(false);
                    }
                }
            }
            if !any_extent {
                return Ok(false);
            }
        }
        let mut cleared_pages: Vec<PageIndex> = Vec::new();

        // A page is tracked as a whole, so runs that follow each other in one share a single round.
        let mut written: Vec<(GuestPAddr, ByteLen)> = Vec::new();
        for (paddr, byte_len, bytes) in validated_writes {
            self.device_memory.write_physical(paddr, bytes)?;
            match written.last_mut() {
                Some((start, len)) if continues_in_page(*start, *len, paddr) => {
                    let end = paddr.get().saturating_add(byte_len.get());
                    *len = ByteLen::new(len.get().max(end.saturating_sub(start.get())));
                }
                _ => written.push((paddr, byte_len)),
            }
        }
        let mut bumped_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::with_capacity(written.len());
        for (paddr, byte_len) in written {
            let (start_page, end_page) = page_span_for_range(paddr, byte_len).ok_or(
                HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: byte_len,
                },
            )?;
            affected_pages.extend((start_page..end_page).map(PageIndex::new));
            bumped_ranges.push((paddr, byte_len));
            let invalidated = self
                .exclusive_monitor
                .invalidate_physical_range_returning_cleared(paddr, byte_len);
            for page in invalidated {
                if !cleared_pages.contains(&page) {
                    cleared_pages.push(page);
                }
            }
            let _ = state.ledger.record_guest_ram_write(
                paddr,
                byte_len,
                EmulatorWriteKind::ReadbackLanding,
                frame_id,
            )?;
        }

        for (paddr, byte_len) in validated_full {
            let extents =
                state
                    .ledger
                    .owner_extents_in_range_at(owner, paddr, byte_len, max_write_pos)?;
            for ext in extents {
                state
                    .ledger
                    .record_landed_write_pos(ext.paddr, ext.len, ext.write_pos)?;
                if matches!(
                    state.ledger.disarm_gpu_producer_extent_at(
                        owner,
                        ext.paddr,
                        ext.len,
                        ext.arm_gen,
                        ext.write_pos,
                        ext.fence_seq,
                        ext.write_pos,
                        fence_seq,
                    )?,
                    DisarmOutcome::StaleSuperseded { .. }
                ) {
                    return Err(HostMemoryError::CoherenceFault(
                        CoherenceFaultKind::LedgerError,
                    ));
                }
            }
        }

        affected_pages.extend(cleared_pages);
        affected_pages.sort_unstable();
        affected_pages.dedup();
        if let Some(binding) = &self.fastmem {
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &affected_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::LandSsbo,
            )?;
        }
        for (paddr, byte_len) in bumped_ranges {
            self.bump_region_write_epochs(&mut state.ledger, paddr, byte_len);
        }
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        if non_empty_u64 > 0 {
            self.bump_all_write_epochs();
        }
        Ok(true)
    }

    /// Reads exact raw bytes from physical guest DRAM `[paddr, paddr + dst.len())`.
    ///
    /// Acquires an [`AdmissionGate`] operation guard (failing closed with
    /// [`HostMemoryError::SessionClosing`] when closing or drained) and validates bounds against
    /// [`DeviceMemory`]. An empty `dst` succeeds after the admission and bounds checks.
    pub fn read_physical_bytes(
        &self,
        paddr: GuestPAddr,
        dst: &mut [u8],
    ) -> Result<(), HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        self.device_memory.read_physical(paddr, dst)
    }

    /// Reads like [`Self::read_physical_bytes`] without a look at pages that nothing was written to,
    /// and returns whether there were others.
    pub fn read_physical_written(
        &self,
        paddr: GuestPAddr,
        dst: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        self.device_memory.read_physical_written(paddr, dst)
    }

    /// Zero-copy comparison of physical guest DRAM `[paddr, paddr + expected.len())` against
    /// `expected` (word-granular, exiting on the first differing byte).
    pub fn bytes_equal_physical(
        &self,
        paddr: GuestPAddr,
        expected: &[u8],
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        self.device_memory.bytes_equal_physical(paddr, expected)
    }

    /// Fused compare-and-read of physical guest DRAM: returns `Ok(false)` without touching `dst`
    /// when all bytes match `expected`; otherwise fills `dst` with the updated bytes and returns
    /// `Ok(true)`.
    pub fn read_physical_if_changed(
        &self,
        paddr: GuestPAddr,
        expected: &[u8],
        dst: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        self.device_memory
            .read_physical_if_changed(paddr, expected, dst)
    }

    /// Single-pass in-place compare-and-read of physical guest DRAM: returns `Ok(false)` without
    /// modifying `buf` when every byte matches; otherwise updates only the differing tail and
    /// returns `Ok(true)`.
    pub fn read_physical_if_changed_in_place(
        &self,
        paddr: GuestPAddr,
        buf: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        self.device_memory
            .read_physical_if_changed_in_place(paddr, buf)
    }

    /// Fast direct-physical GPU inline write (e.g. `CONST_BUFFER_DATA`), with lock-free
    /// `CbEqualSkip` when `skip_if_equal` is set and bytes already match guest RAM.
    ///
    /// Returns `Ok(true)` if the write was skipped as equal or committed atomically under the
    /// coherence gate after re-verifying `verify_mapping()`. Returns `Ok(false)` when the caller
    /// must fall back to the full VA `write_two_phase` path (mapping invalidated, GPU producer
    /// overlap, or write log full).
    ///
    /// `verify_mapping` must not take a lock, here and in the batches below: the holder of the gate
    /// may be waiting for this write.
    pub fn try_write_physical_gpu_inline<F: FnMut() -> bool>(
        &self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
        skip_if_equal: bool,
        verify_mapping: F,
    ) -> Result<bool, HostMemoryError> {
        self.try_write_physical_gpu_inline_inner(
            paddr,
            src,
            writer,
            skip_if_equal,
            true,
            verify_mapping,
        )
        .map(|outcome| outcome.is_some())
    }

    fn try_write_physical_gpu_inline_inner<F: FnMut() -> bool>(
        &self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
        skip_if_equal: bool,
        bump_non_inline: bool,
        mut verify_mapping: F,
    ) -> Result<Option<bool>, HostMemoryError> {
        if src.is_empty() {
            return Ok(Some(false));
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        if skip_if_equal && self.device_memory.bytes_equal_physical(paddr, src)? {
            return Ok(verify_mapping().then_some(false));
        }
        let len_u64 =
            u64::try_from(src.len()).map_err(|_| HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            })?;
        let len = ByteLen::new(len_u64);
        let Some((start_page, end_page)) = page_span_for_range(paddr, len) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        let write = [(paddr, src, start_page, end_page)];
        if self.write_open_pages(&write, bump_non_inline, &mut verify_mapping)? {
            return Ok(Some(true));
        }
        let mut state = self.lock_gate()?;
        if !verify_mapping() {
            return Ok(None);
        }
        prevalidate_ledger_range(&state.ledger, paddr, len)?;
        if !has_content_epoch_headroom(state.ledger.current_content_epoch(), 1) {
            return Ok(None);
        }
        if scan_write_producers(&state.ledger, start_page, end_page)?.is_some() {
            return Ok(None);
        }
        let discard_log = self.write_log_discard.load(Ordering::Relaxed);
        if !discard_log {
            let Ok(queued) = state.write_log.queue_len(writer) else {
                return Ok(None);
            };
            if state.write_log_capacity_per_writer.saturating_sub(queued) < 1 {
                return Ok(None);
            }
        }
        self.device_memory.write_physical(paddr, src)?;
        let cleared_pages = self
            .exclusive_monitor
            .invalidate_physical_range_returning_cleared(paddr, len);
        let frame_id = state.current_frame_id;
        let outcome = state.ledger.record_guest_ram_write_verified_non_producer(
            PageIndex::new(start_page),
            PageIndex::new(end_page),
            emulator_write_kind_for_writer(writer),
            frame_id,
        )?;
        let CpuWriteOutcome::Applied {
            latest_content_epoch,
            protection_batch,
            ..
        } = outcome
        else {
            return Ok(None);
        };
        self.follow_ledger(
            &mut state.ledger,
            paddr,
            len,
            &protection_batch,
            ProtectSite::WriteInline,
        );
        if !cleared_pages.is_empty() {
            self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
        }
        self.bump_region_write_epochs_with_kind(&mut state.ledger, paddr, len, bump_non_inline);
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        if bump_non_inline {
            self.bump_all_write_epochs();
        } else {
            self.bump_write_epoch();
        }
        if !discard_log {
            let _ = state
                .write_log
                .push(writer, paddr, len, latest_content_epoch);
            self.write_log_non_empty.store(true, Ordering::Release);
        }
        Ok(Some(true))
    }

    /// Has inline writes of the GPU go without the coherence gate where every page is open (see
    /// [`PageStampMirror`]): the guest's own stores there do not take it either.
    pub fn set_ungated_inline_writes(&self, enabled: bool) {
        self.ungated_inline_writes.store(enabled, Ordering::Release);
    }

    /// Writes `(address, bytes, first page, page after the last)` without the coherence gate, and
    /// returns `true`, if all the pages are open. Otherwise nothing is written. No page beyond the
    /// memory is.
    fn write_open_pages(
        &self,
        writes: &[(GuestPAddr, &[u8], u64, u64)],
        bump_non_inline: bool,
        verify_mapping: &mut impl FnMut() -> bool,
    ) -> Result<bool, HostMemoryError> {
        let is_written = self.ungated_inline_writes.load(Ordering::Acquire)
            && self.try_write_open_pages(writes, bump_non_inline, verify_mapping)?;
        let counter = if is_written {
            &self.ungated_inline_write_batches
        } else {
            &self.gated_inline_write_batches
        };
        counter.fetch_add(1, Ordering::Relaxed);
        Ok(is_written)
    }

    fn try_write_open_pages(
        &self,
        writes: &[(GuestPAddr, &[u8], u64, u64)],
        bump_non_inline: bool,
        verify_mapping: &mut impl FnMut() -> bool,
    ) -> Result<bool, HostMemoryError> {
        // Whoever reads the write log needs the order that only the gate gives. And who waits for
        // the write holds the gate.
        let bytes = writes.iter().map(|(_, src, ..)| src.len()).sum::<usize>();
        if !self.write_log_discard.load(Ordering::Acquire) || bytes > MAX_UNGATED_BYTES {
            return Ok(false);
        }
        // Until this is dropped the gate must not be taken, see `begin_write`.
        let writing = self.page_stamp_mirror.begin_write();
        if self.exclusive_monitor.has_active_reservations()
            || !verify_mapping()
            || !(writes.iter()).all(|&(_, _, start, end)| writing.are_open(start, end))
        {
            return Ok(false);
        }
        let Ok(epoch) = self.content_epochs.advance() else {
            return Ok(false);
        };
        // Even a write that fails settles what it began, or no epoch would tell of others again.
        let mut result = Ok(true);
        let region_count = self.region_write_epochs.len();
        let (begun_counter, settled_counter) = if bump_non_inline {
            (
                &self.begun_ungated_ni_write_epoch,
                &self.settled_ungated_ni_write_epoch,
            )
        } else {
            (
                &self.begun_ungated_write_epoch,
                &self.settled_ungated_write_epoch,
            )
        };
        let mut begun = 0_u64;
        if region_count > 0 && !writes.is_empty() {
            begun_counter.fetch_add(1, Ordering::Release);
            begun = 1;
        }
        let max_region_idx = region_count.saturating_sub(1);
        let mut touched_regions = [usize::MAX; 8];
        let mut touched_region_len = 0_usize;
        let mut prev_pub: (u64, u64) = (u64::MAX, u64::MAX);
        let mut prev_ni_pages: (u64, u64) = (u64::MAX, u64::MAX);
        for &(paddr, src, start_page, end_page) in writes {
            let written = self.device_memory.write_physical(paddr, src);
            if (start_page, end_page) != prev_pub {
                writing.publish(start_page, end_page, epoch);
                prev_pub = (start_page, end_page);
            }
            if region_count > 0 && !src.is_empty() {
                let start = paddr.get();
                let end = start.saturating_add(src.len() as u64).saturating_sub(1);
                if bump_non_inline && (start_page, end_page) != prev_ni_pages {
                    self.bump_non_inline_fine_or_wide(start, end);
                    prev_ni_pages = (start_page, end_page);
                }
                let start_region =
                    usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
                if start_region <= max_region_idx {
                    let end_region = usize::try_from(end >> REGION_WRITE_EPOCH_SHIFT)
                        .unwrap_or(max_region_idx)
                        .min(max_region_idx);
                    for idx in start_region..=end_region {
                        let already = touched_regions
                            .get(..touched_region_len)
                            .is_some_and(|s| s.contains(&idx));
                        if !already {
                            if let Some(slot) = touched_regions.get_mut(touched_region_len) {
                                *slot = idx;
                                touched_region_len = touched_region_len.saturating_add(1);
                            } else {
                                if bump_non_inline
                                    && let Some(slot) =
                                        self.non_inline_region_write_epochs.get(idx)
                                {
                                    slot.fetch_add(1, Ordering::Release);
                                }
                                if let Some(slot) = self.region_write_epochs.get(idx) {
                                    slot.fetch_add(1, Ordering::Release);
                                }
                            }
                        }
                    }
                }
            }
            if written.is_err() {
                result = written.map(|()| true);
                break;
            }
        }
        for &idx in touched_regions.get(..touched_region_len).unwrap_or(&[]) {
            if bump_non_inline && let Some(slot) = self.non_inline_region_write_epochs.get(idx) {
                slot.fetch_add(1, Ordering::Release);
            }
            if let Some(slot) = self.region_write_epochs.get(idx) {
                slot.fetch_add(1, Ordering::Release);
            }
        }
        if bump_non_inline {
            self.non_inline_write_epoch.fetch_add(1, Ordering::Release);
        }
        self.write_epoch.fetch_add(1, Ordering::Release);
        if begun > 0 {
            settled_counter.fetch_add(begun, Ordering::Release);
        }
        // Whoever waited for this write finds all of it told of.
        drop(writing);
        result
    }

    /// Batched direct-physical GPU inline writes (e.g. multiple `CONST_BUFFER_DATA` runs), with
    /// lock-free `CbEqualSkip` per run and a single coherence-gate acquisition + single
    /// `write_epoch` bump for all differing runs in the batch.
    ///
    /// Returns `Ok(true)` if all writes were skipped as equal or committed atomically in order
    /// under one `lock_gate()`. Returns `Ok(false)` when the caller must fall back to sequential
    /// single writes (batch > 64 runs, overlapping physical ranges, mapping invalidated, GPU
    /// producer overlap, or write log full).
    pub fn try_write_physical_gpu_inline_batch<F: FnMut() -> bool>(
        &self,
        writes: &[(GuestPAddr, &[u8])],
        origin: WriterId,
        skip_if_equal: bool,
        verify_mapping: F,
    ) -> Result<bool, HostMemoryError> {
        self.try_write_physical_gpu_inline_batch_inner::<64, _>(
            writes,
            origin,
            skip_if_equal,
            true,
            None,
            verify_mapping,
        )
        .map(|dirty_opt| dirty_opt.is_some())
    }

    /// Like [`Self::try_write_physical_gpu_inline_batch`], but for GPU inline constant-buffer
    /// batches whose dirty physical writes are explicitly forwarded to `CbufReadCache`: leaves
    /// `non_inline_write_epoch` unchanged on success and fills `out_dirty_indices[..count]` with
    /// the indices in `writes` that actually modified guest DRAM.
    ///
    /// A batch of more than `MAX` writes is for the caller to write one by one.
    pub fn try_write_physical_gpu_inline_cbuf_batch<const MAX: usize, F: FnMut() -> bool>(
        &self,
        writes: &[(GuestPAddr, &[u8])],
        origin: WriterId,
        skip_if_equal: bool,
        out_dirty_indices: &mut [usize; MAX],
        verify_mapping: F,
    ) -> Result<Option<usize>, HostMemoryError> {
        self.try_write_physical_gpu_inline_batch_inner(
            writes,
            origin,
            skip_if_equal,
            false,
            Some(out_dirty_indices),
            verify_mapping,
        )
    }

    /// Fast path for [`Self::try_write_physical_gpu_inline_cbuf_batch`] when the caller has
    /// already verified all runs are non-empty, physically disjoint, and dirty against guest DRAM:
    /// skips redundant aliasing and equal-skip scans on the 99.9% ungated open-pages path.
    pub fn try_write_physical_gpu_inline_cbuf_disjoint_dirty<
        const MAX: usize,
        F: FnMut() -> bool,
    >(
        &self,
        writes: &[(GuestPAddr, &[u8])],
        origin: WriterId,
        mut verify_mapping: F,
    ) -> Result<bool, HostMemoryError> {
        if writes.is_empty() {
            return Ok(true);
        }
        if writes.len() > MAX {
            return Ok(false);
        }
        if let &[(paddr, src)] = writes {
            return self
                .try_write_physical_gpu_inline_inner(
                    paddr,
                    src,
                    origin,
                    false,
                    false,
                    verify_mapping,
                )
                .map(|r| r.is_some());
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let nothing: &[u8] = &[];
        let mut open_writes = [(GuestPAddr::new(0), nothing, 0_u64, 0_u64); MAX];
        for (dst, &(paddr, src)) in open_writes.iter_mut().zip(writes.iter()) {
            let len_u64 =
                u64::try_from(src.len()).map_err(|_| HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: ByteLen::new(u64::MAX),
                })?;
            let len = ByteLen::new(len_u64);
            let Some((start_page, end_page)) = page_span_for_range(paddr, len) else {
                return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
            };
            *dst = (paddr, src, start_page, end_page);
        }
        let open_slice = open_writes.get(..writes.len()).unwrap_or(&[]);
        if self.write_open_pages(open_slice, false, &mut verify_mapping)? {
            return Ok(true);
        }
        drop(_admission);
        self.try_write_physical_gpu_inline_batch_inner::<MAX, _>(
            writes,
            origin,
            false,
            false,
            None,
            verify_mapping,
        )
        .map(|r| r.is_some())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "shared fast-path batch commit keeps equal-skip, gate validation, and ledger updates atomic in one function"
    )]
    fn try_write_physical_gpu_inline_batch_inner<const MAX: usize, F: FnMut() -> bool>(
        &self,
        writes: &[(GuestPAddr, &[u8])],
        origin: WriterId,
        skip_if_equal: bool,
        bump_non_inline: bool,
        mut out_dirty_indices: Option<&mut [usize; MAX]>,
        mut verify_mapping: F,
    ) -> Result<Option<usize>, HostMemoryError> {
        if writes.is_empty() {
            return Ok(Some(0));
        }
        if writes.len() > MAX {
            return Ok(None);
        }
        if let &[(paddr, src)] = writes {
            return match self.try_write_physical_gpu_inline_inner(
                paddr,
                src,
                origin,
                skip_if_equal,
                bump_non_inline,
                verify_mapping,
            )? {
                None => Ok(None),
                Some(false) => Ok(Some(0)),
                Some(true) => {
                    if let Some(out) = out_dirty_indices.as_deref_mut()
                        && let Some(first) = out.first_mut()
                    {
                        *first = 0;
                    }
                    Ok(Some(1))
                }
            };
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };

        let mut seen_phys = [(0_u64, 0_u64); MAX];
        let mut seen_count = 0_usize;
        let mut max_seen_end = 0_u64;
        let mut dirty_entries: [(GuestPAddr, ByteLen, u64, u64, usize); MAX] =
            [(GuestPAddr::new(0), ByteLen::new(0), 0, 0, 0); MAX];
        let mut dirty_count = 0_usize;

        for (idx, &(paddr, src)) in writes.iter().enumerate() {
            if src.is_empty() {
                continue;
            }
            let len_u64 =
                u64::try_from(src.len()).map_err(|_| HostMemoryError::PhysicalRangeOverflow {
                    paddr,
                    len: ByteLen::new(u64::MAX),
                })?;
            let len = ByteLen::new(len_u64);
            let start_pa = paddr.get();
            let Some(end_pa) = start_pa.checked_add(len_u64) else {
                return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
            };
            // Physical aliasing between runs in the same batch must fall back to sequential order
            // so `CbEqualSkip` never skips a write invalidated by an earlier write in the batch.
            // Fast O(1) check for ascending non-overlapping runs (common case for inline cbufs).
            if start_pa < max_seen_end
                && let Some(prev_slice) = seen_phys.get(..seen_count)
            {
                for &(prev_start, prev_end) in prev_slice {
                    if start_pa < prev_end && prev_start < end_pa {
                        return Ok(None);
                    }
                }
            }
            if end_pa > max_seen_end {
                max_seen_end = end_pa;
            }
            if let Some(slot) = seen_phys.get_mut(seen_count) {
                *slot = (start_pa, end_pa);
                seen_count = seen_count.saturating_add(1);
            }
            let Some((start_page, end_page)) = page_span_for_range(paddr, len) else {
                return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
            };
            if skip_if_equal && self.device_memory.bytes_equal_physical(paddr, src)? {
                continue;
            }
            if let Some(slot) = dirty_entries.get_mut(dirty_count) {
                *slot = (paddr, len, start_page, end_page, idx);
                dirty_count = dirty_count.saturating_add(1);
            }
        }

        if dirty_count == 0 {
            return Ok(verify_mapping().then_some(0));
        }

        let dirty_slice = dirty_entries.get(..dirty_count).unwrap_or(&[]);
        let nothing: &[u8] = &[];
        let mut open_writes = [(GuestPAddr::new(0), nothing, 0_u64, 0_u64); MAX];
        for (to, &(paddr, _, start_page, end_page, idx)) in open_writes.iter_mut().zip(dirty_slice)
        {
            let src = writes.get(idx).map_or(nothing, |&(_, src)| src);
            *to = (paddr, src, start_page, end_page);
        }
        let open_writes = open_writes.get(..dirty_count).unwrap_or(&[]);
        if self.write_open_pages(open_writes, bump_non_inline, &mut verify_mapping)? {
            if let Some(out) = out_dirty_indices.as_deref_mut() {
                for (to, &(.., idx)) in out.iter_mut().zip(dirty_slice) {
                    *to = idx;
                }
            }
            return Ok(Some(dirty_count));
        }
        let mut state = self.lock_gate()?;
        if !verify_mapping() {
            return Ok(None);
        }
        let dirty_u64 = u64::try_from(dirty_count).unwrap_or(u64::MAX);
        if !has_content_epoch_headroom(state.ledger.current_content_epoch(), dirty_u64) {
            return Ok(None);
        }
        let discard_log = self.write_log_discard.load(Ordering::Relaxed);
        if !discard_log {
            let Ok(queued) = state.write_log.queue_len(origin) else {
                return Ok(None);
            };
            if state.write_log_capacity_per_writer.saturating_sub(queued) < dirty_count {
                return Ok(None);
            }
        }
        for &(paddr, len, start_page, end_page, _) in dirty_slice {
            prevalidate_ledger_range(&state.ledger, paddr, len)?;
            if scan_write_producers(&state.ledger, start_page, end_page)?.is_some() {
                return Ok(None);
            }
        }

        let write_kind = emulator_write_kind_for_writer(origin);
        let frame_id = state.current_frame_id;
        let guest_per_host = (state.ledger.host_page_size().get() / GUEST_PAGE_SIZE).max(1);
        let mut changed_stack = [PageIndex::new(0); 16];
        let mut changed_len = 0usize;
        let mut changed_overflow: Vec<PageIndex> = Vec::new();
        for (dirty_pos, &(paddr, len, start_page, end_page, idx)) in dirty_slice.iter().enumerate()
        {
            let Some(&(_, src)) = writes.get(idx) else {
                return Ok(None);
            };
            self.device_memory.write_physical(paddr, src)?;
            let cleared_pages = self
                .exclusive_monitor
                .invalidate_physical_range_returning_cleared(paddr, len);
            let outcome = state.ledger.record_guest_ram_write_verified_non_producer(
                PageIndex::new(start_page),
                PageIndex::new(end_page),
                write_kind,
                frame_id,
            )?;
            let CpuWriteOutcome::Applied {
                latest_content_epoch,
                protection_batch,
                ..
            } = outcome
            else {
                return Ok(None);
            };
            if !protection_batch.is_empty() && self.fastmem.is_some() {
                for tr in protection_batch.transitions() {
                    let p0 = tr.start_host_page.get().saturating_mul(guest_per_host);
                    let count = tr.host_page_count.saturating_mul(guest_per_host);
                    for p in p0..p0.saturating_add(count) {
                        let pg = PageIndex::new(p);
                        if changed_overflow.is_empty()
                            && let Some(slot) = changed_stack.get_mut(changed_len)
                        {
                            *slot = pg;
                            changed_len = changed_len.saturating_add(1);
                        } else {
                            if changed_overflow.is_empty() {
                                changed_overflow.extend_from_slice(
                                    changed_stack.get(..changed_len).unwrap_or(&[]),
                                );
                            }
                            changed_overflow.push(pg);
                        }
                    }
                }
            }
            if !cleared_pages.is_empty() {
                self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
            }
            if !discard_log {
                let _ = state
                    .write_log
                    .push(origin, paddr, len, latest_content_epoch);
                self.write_log_non_empty.store(true, Ordering::Release);
            }
            if let Some(out) = out_dirty_indices.as_deref_mut()
                && let Some(slot) = out.get_mut(dirty_pos)
            {
                *slot = idx;
            }
        }
        if (changed_len > 0 || !changed_overflow.is_empty())
            && let Some(binding) = &self.fastmem
        {
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
            let reserved_pages = self.trapped_reservation_pages();
            let changed_slice = if changed_overflow.is_empty() {
                let s = changed_stack.get_mut(..changed_len).unwrap_or(&mut []);
                s.sort_unstable();
                let mut write = 0usize;
                for read in 0..s.len() {
                    if write == 0 || s.get(read) != s.get(write.saturating_sub(1)) {
                        if let Some(&val) = s.get(read)
                            && let Some(dst) = s.get_mut(write)
                        {
                            *dst = val;
                        }
                        write = write.saturating_add(1);
                    }
                }
                s.get(..write).unwrap_or(&[])
            } else {
                changed_overflow.sort_unstable();
                changed_overflow.dedup();
                changed_overflow.as_slice()
            };
            let _ = sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                changed_slice,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::WriteInline,
            );
        }
        // Bump each unique touched region ONCE strictly after every write, ledger update, and
        // fastmem sync in the batch has settled (`settled_write_epoch` contract).
        sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
        if !self.region_write_epochs.is_empty() {
            let max_idx = self.region_write_epochs.len().saturating_sub(1);
            let mut reg_stack = [0usize; 16];
            let mut reg_len = 0usize;
            let mut reg_overflow: Vec<usize> = Vec::new();
            let mut record_reg = |reg: usize| {
                let present = if reg_overflow.is_empty() {
                    reg_stack.get(..reg_len).unwrap_or(&[]).contains(&reg)
                } else {
                    reg_overflow.contains(&reg)
                };
                if present {
                    return;
                }
                if reg_overflow.is_empty()
                    && let Some(slot) = reg_stack.get_mut(reg_len)
                {
                    *slot = reg;
                    reg_len = reg_len.saturating_add(1);
                } else {
                    if reg_overflow.is_empty() {
                        reg_overflow.extend_from_slice(reg_stack.get(..reg_len).unwrap_or(&[]));
                    }
                    reg_overflow.push(reg);
                }
            };
            for &(paddr, len, ..) in dirty_slice {
                if len.get() == 0 {
                    continue;
                }
                let start = paddr.get();
                let end = start.saturating_add(len.get()).saturating_sub(1);
                let start_region =
                    usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
                if start_region > max_idx {
                    continue;
                }
                let end_region = usize::try_from(end >> REGION_WRITE_EPOCH_SHIFT)
                    .unwrap_or(max_idx)
                    .min(max_idx);
                for reg in start_region..=end_region {
                    record_reg(reg);
                }
            }
            let regs = if reg_overflow.is_empty() {
                reg_stack.get(..reg_len).unwrap_or(&[])
            } else {
                reg_overflow.as_slice()
            };
            if !regs.is_empty() {
                self.begun_write_epoch.fetch_add(1, Ordering::Release);
                if bump_non_inline {
                    let mut prev_ni_pages: (u64, u64) = (u64::MAX, u64::MAX);
                    for &(paddr, len, ..) in dirty_slice {
                        if len.get() == 0 {
                            continue;
                        }
                        let start = paddr.get();
                        let end = start.saturating_add(len.get()).saturating_sub(1);
                        let pspan = (start >> 12, end >> 12);
                        if pspan != prev_ni_pages {
                            self.bump_non_inline_fine_or_wide(start, end);
                            prev_ni_pages = pspan;
                        }
                    }
                }
                for &idx in regs {
                    if bump_non_inline
                        && let Some(slot) = self.non_inline_region_write_epochs.get(idx)
                    {
                        slot.fetch_add(1, Ordering::Release);
                    }
                    if let Some(slot) = self.region_write_epochs.get(idx) {
                        slot.fetch_add(1, Ordering::Release);
                    }
                }
            }
        }
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        if bump_non_inline {
            self.bump_all_write_epochs();
        } else {
            self.bump_write_epoch();
        }
        Ok(Some(dirty_count))
    }

    /// The frame trace names a long wait or hold by the line of the caller.
    #[track_caller]
    pub(crate) fn lock_gate(&self) -> Result<GateGuard<'_>, HostMemoryError> {
        let taken_at = std::panic::Location::caller().line();
        let wait = viberden_frame_trace::slow(
            viberden_frame_trace::Kind::GateWait,
            taken_at,
            GATE_WAIT_TRACED_NS,
        );
        let guard = self.gate.lock_state().inspect_err(|_| {
            self.gate_poison_errors.fetch_add(1, Ordering::Relaxed);
        })?;
        Ok(GateGuard {
            guard,
            page_stamp_mirror: &self.page_stamp_mirror,
            // The end of the wait is the start of the hold: one clock read inside the gate. A
            // wait that was long also has its point pushed here, with the gate held, so the hold
            // that follows reads that much longer (a thread's first event makes its buffer too).
            _held: wait.then(viberden_frame_trace::Kind::GateHold, GATE_HOLD_TRACED_NS),
        })
    }

    const fn retry_budget(&self, pages: u64) -> RetryBudget {
        RetryBudget {
            left: self.max_land_revalidation_retries,
            landed: None,
            pages,
            producers_away: None,
        }
    }

    fn consume_retry_budget(&self, budget: &mut RetryBudget) -> Result<(), CoherenceFaultKind> {
        let Some(left) = budget.left.checked_sub(1) else {
            self.max_revalidation_retries_exceeded
                .fetch_add(1, Ordering::Relaxed);
            return Err(CoherenceFaultKind::ReadbackFailed);
        };
        budget.left = left;
        Ok(())
    }
}

impl<T, L: ProducerLander> HostMemory<T, L> {
    fn wait_and_land_outside_gate(
        &self,
        req: LandRequest,
        budget: &mut RetryBudget,
    ) -> Result<(), HostMemoryError> {
        let _traced =
            viberden_frame_trace::span(viberden_frame_trace::Kind::CpuLanding, req.page.get());
        if budget.landed.replace(req.page) != Some(req.page)
            && let Some(pages) = budget.pages.checked_sub(1)
        {
            budget.pages = pages;
            budget.left = self.max_land_revalidation_retries;
        } else if budget.producers_away.is_none() {
            budget.producers_away = self.lander.keep_producers_away();
            if budget.producers_away.is_some() {
                self.producers_kept_away.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.consume_retry_budget(budget)
            .map_err(HostMemoryError::CoherenceFault)?;
        self.land_first_retries.fetch_add(1, Ordering::Relaxed);
        match self
            .lander
            .wait_and_land(req)
            .map_err(HostMemoryError::CoherenceFault)?
        {
            LandOutcome::Landed => Ok(()),
            LandOutcome::SessionClosing => {
                self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
                Err(HostMemoryError::SessionClosing)
            }
        }
    }

    /// Arms all physical pages covered by `ranges` as `Armed` (`ReadOnly` in shared fastmem) and
    /// snapshots their `(PageIndex, ContentEpoch)` pairs (`Lote 3B`).
    ///
    /// Enforces the strict ordering:
    /// 1. Wait for any active `Producer` / `Landing` pages outside `SessionCoherenceGate`.
    /// 2. Arm pages in `PageLedger` (`Armed`).
    /// 3. Sync shared fastmem protections (`ReadOnly`).
    /// 4. Snapshot `(PageIndex, ContentEpoch)` for every unique page in `ranges`.
    pub fn arm_ro_and_snapshot_physical_pages(
        &self,
        ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<Vec<(PageIndex, ContentEpoch)>, HostMemoryError> {
        self.arm_ro_and_snapshot_physical_pages_inner(ranges, true)
            .map(Option::unwrap_or_default)
    }

    /// Like [`Self::arm_ro_and_snapshot_physical_pages`], but never lands: returns `Ok(None)`
    /// (counted in `arm_ro_deferred_live_producer`) when any covered page still has a live GPU
    /// producer. For callers that already run inside a [`ProducerLander`] callback (renewing RO
    /// tracking right after a landing), where landing a sibling producer that shares a page would
    /// re-enter the lander.
    pub fn try_arm_ro_and_snapshot_physical_pages(
        &self,
        ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, HostMemoryError> {
        self.arm_ro_and_snapshot_physical_pages_inner(ranges, false)
    }

    /// Like [`Self::try_arm_ro_and_snapshot_physical_pages`], but tolerates up to `max_volatile`
    /// `Volatile` pages, returning `(armed_stamps, unarmed_volatile_pages, future_producer_stamps)`.
    #[expect(
        clippy::type_complexity,
        reason = "returns armed stamps, skipped volatile pages, and raw future-producer stamps"
    )]
    pub fn try_arm_ro_partial_and_snapshot_physical_pages(
        &self,
        ranges: &[(GuestPAddr, ByteLen)],
        max_volatile: usize,
    ) -> Result<
        Option<(
            Vec<(PageIndex, ContentEpoch)>,
            Vec<PageIndex>,
            Vec<(PageIndex, u64)>,
        )>,
        HostMemoryError,
    > {
        self.try_arm_ro_partial_and_snapshot_physical_pages_with_filter(
            ranges,
            max_volatile,
            |_| false,
        )
    }

    /// Like [`Self::try_arm_ro_partial_and_snapshot_physical_pages`], but also accepts overlapping
    /// producer pages whose owners all satisfy `allow_producer`, returning their raw
    /// `page_stamp_mirror` words (with `PAGE_STAMP_GPU_DIRTY_BIT` preserved) in the third vector.
    #[expect(
        clippy::type_complexity,
        reason = "returns armed stamps, skipped volatile pages, and raw future-producer stamps"
    )]
    pub fn try_arm_ro_partial_and_snapshot_physical_pages_with_filter(
        &self,
        ranges: &[(GuestPAddr, ByteLen)],
        max_volatile: usize,
        allow_producer: impl Fn(ProducerOwner) -> bool,
    ) -> Result<
        Option<(
            Vec<(PageIndex, ContentEpoch)>,
            Vec<PageIndex>,
            Vec<(PageIndex, u64)>,
        )>,
        HostMemoryError,
    > {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut unique_pages = Vec::new();
        let mut spans = 0usize;
        for &(paddr, len) in ranges {
            if len.is_zero() {
                continue;
            }
            let _ = self.device_memory.validate_physical_range(paddr, len)?;
            let (start_page, end_page) = page_span_for_range(paddr, len)
                .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
            spans = spans.saturating_add(1);
            for page_idx in start_page..end_page {
                unique_pages.push(PageIndex::new(page_idx));
            }
        }
        if unique_pages.is_empty() {
            return Ok(Some((Vec::new(), Vec::new(), Vec::new())));
        }
        if spans > 1 {
            unique_pages.sort_unstable();
            unique_pages.dedup();
        }
        let mut state = self.lock_gate()?;
        if state
            .first_unprotected_report_in_sorted_pages(&unique_pages)
            .is_some()
        {
            return Ok(None);
        }
        let (changed_pages, mut stamps, unarmed_volatile, producer_pages) = match state
            .ledger
            .arm_ro_and_snapshot_pages_partial(&unique_pages, ranges, max_volatile, allow_producer)?
        {
            viberden_memory_model::ArmRoPartialOutcome::Armed {
                changed_pages,
                stamps,
                unarmed_volatile,
                producer_pages,
            } => (changed_pages, stamps, unarmed_volatile, producer_pages),
            viberden_memory_model::ArmRoPartialOutcome::TooManyVolatile { .. }
            | viberden_memory_model::ArmRoPartialOutcome::ProducerBlocked => return Ok(None),
        };
        sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
        for (page, epoch) in &mut stamps {
            if let Some(stamp) = self.page_stamp_mirror.stamp(page.get()) {
                *epoch = ContentEpoch::new(stamp & PAGE_STAMP_EPOCH_MASK);
            }
        }
        let mut future_producer_stamps = Vec::with_capacity(producer_pages.len());
        for page in producer_pages {
            let Some(raw) = self.page_stamp_mirror.stamp(page.get()) else {
                return Ok(None);
            };
            future_producer_stamps.push((page, raw));
        }
        if !changed_pages.is_empty()
            && let Some(binding) = &self.fastmem
        {
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &changed_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
                ProtectSite::ArmPart,
            )?;
        }
        Ok(Some((stamps, unarmed_volatile, future_producer_stamps)))
    }

    fn arm_ro_and_snapshot_physical_pages_inner(
        &self,
        ranges: &[(GuestPAddr, ByteLen)],
        land_producers: bool,
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut unique_pages = Vec::new();
        let mut spans = 0usize;
        for &(paddr, len) in ranges {
            if len.is_zero() {
                continue;
            }
            let _ = self.device_memory.validate_physical_range(paddr, len)?;
            let (start_page, end_page) = page_span_for_range(paddr, len)
                .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
            spans = spans.saturating_add(1);
            for page_idx in start_page..end_page {
                unique_pages.push(PageIndex::new(page_idx));
            }
        }
        if unique_pages.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if spans > 1 {
            unique_pages.sort_unstable();
            unique_pages.dedup();
        }

        let mut budget = self.retry_budget(u64::try_from(unique_pages.len()).unwrap_or(u64::MAX));
        loop {
            let mut state = self.lock_gate()?;
            // Only a producer of these very bytes has to land: one that merely shares a page keeps
            // the page `NoAccess`, which already traps the CPU writes the stamps must notice.
            let producer = state.ledger.first_producer_of_bytes(ranges)?;
            if let Some((page, snap)) = producer
                && let Some(mut req) = land_before_write(page, &snap)?
            {
                if !land_producers {
                    self.arm_ro_deferred_live_producer
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
                req.reason = viberden_memory_model::DecisionReason::WatchArmProducer;
                drop(state);
                self.wait_and_land_outside_gate(req, &mut budget)?;
                continue;
            }
            if let Some((rep_page, _rep_handle, rep_ws, rep_fs)) =
                state.first_unprotected_report_in_sorted_pages(&unique_pages)
            {
                if !land_producers {
                    self.arm_ro_deferred_live_producer
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
                let req = LandRequest {
                    page: rep_page,
                    fence_seq: rep_fs,
                    work_seq: rep_ws,
                    reason: viberden_memory_model::DecisionReason::WatchArmProducer,
                };
                drop(state);
                self.wait_and_land_outside_gate(req, &mut budget)?;
                continue;
            }

            let (changed_pages, mut stamps) = match state
                .ledger
                .arm_ro_and_snapshot_pages(&unique_pages, ranges)?
            {
                ArmRoPagesOutcome::Armed {
                    changed_pages,
                    stamps,
                } => (changed_pages, stamps),
                ArmRoPagesOutcome::Volatile => return Ok(None),
                ArmRoPagesOutcome::ProducerBlocked => {
                    return Err(HostMemoryError::CoherenceFault(
                        CoherenceFaultKind::LedgerError,
                    ));
                }
            };

            // Closes the pages. A write without the gate may have left a newer epoch there.
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
            for (page, epoch) in &mut stamps {
                if let Some(stamp) = self.page_stamp_mirror.stamp(page.get()) {
                    *epoch = ContentEpoch::new(stamp & PAGE_STAMP_EPOCH_MASK);
                }
            }
            if !changed_pages.is_empty()
                && let Some(binding) = &self.fastmem
            {
                let reserved_pages = self.trapped_reservation_pages();
                sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    &changed_pages,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                    ProtectSite::ArmRo,
                )?;
            }

            return Ok(Some(stamps));
        }
    }

    /// Zero-initializes a 4 KiB-aligned physical range `[paddr, paddr + len)` before virtual
    /// publication (`[B2]`), strictly callable **outside `KernelLock`**.
    pub fn kernel_zero_physical_range(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
        writer: WriterId,
        kind: KernelZeroKind,
    ) -> Result<(), HostMemoryError> {
        if len.is_zero() {
            return Ok(());
        }
        if (paddr.get() & GUEST_PAGE_MASK) != 0 || (len.get() & GUEST_PAGE_MASK) != 0 {
            return Err(HostMemoryError::MisalignedPhysicalRange { paddr, len });
        }
        let _ = self.device_memory.validate_physical_range(paddr, len)?;
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let (start_page, end_page) = page_span_for_range(paddr, len)
            .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;

        let mut budget = self.retry_budget(end_page.saturating_sub(start_page));
        loop {
            let mut state = self.lock_gate()?;
            if let Some(req) = scan_write_producers(&state.ledger, start_page, end_page)? {
                drop(state);
                self.wait_and_land_outside_gate(req, &mut budget)?;
                continue;
            }
            if !has_content_epoch_headroom(state.ledger.current_content_epoch(), 1) {
                return Err(HostMemoryError::CoherenceFault(
                    CoherenceFaultKind::LedgerError,
                ));
            }
            let discard_log = self.write_log_discard.load(Ordering::Relaxed);
            let queued = state.write_log.queue_len(writer).map_err(|err| match err {
                WriteLogError::UnknownWriter(w) => HostMemoryError::WriterNotRegistered(w),
                other => HostMemoryError::WriteLog(other),
            })?;
            if !discard_log && state.write_log_capacity_per_writer.saturating_sub(queued) < 1 {
                self.write_log_full_rejections
                    .fetch_add(1, Ordering::Relaxed);
                return Err(HostMemoryError::WriteLogFull { writer });
            }

            // Phase 2: indivisible commit under SessionCoherenceGate.
            self.device_memory.zero_physical(paddr, len)?;
            if let Some(binding) = &self.fastmem {
                remark_shared_fastmem_rw_dirty(binding, &self.device_memory, paddr, len);
            }
            let cleared_pages = self
                .exclusive_monitor
                .invalidate_physical_range_returning_cleared(paddr, len);
            let frame_id = state.current_frame_id;
            let outcome = state.ledger.record_guest_ram_write(
                paddr,
                len,
                kind.to_emulator_write_kind(),
                frame_id,
            )?;
            let CpuWriteOutcome::Applied {
                latest_content_epoch,
                protection_batch,
                ..
            } = outcome
            else {
                return Err(HostMemoryError::CoherenceFault(
                    CoherenceFaultKind::LedgerError,
                ));
            };
            self.follow_ledger(
                &mut state.ledger,
                paddr,
                len,
                &protection_batch,
                ProtectSite::WritePhys,
            );
            self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
            self.bump_region_write_epochs(&mut state.ledger, paddr, len);
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
            if !discard_log {
                state
                    .write_log
                    .push(writer, paddr, len, latest_content_epoch)?;
                self.write_log_non_empty.store(true, Ordering::Release);
            }
            return Ok(());
        }
    }

    /// Coherently writes raw bytes `src` to physical guest DRAM `[paddr, paddr + src.len())`
    /// attributed to `writer`, strictly callable **outside `KernelLock`** (`[B2]`, `[B4]`).
    ///
    /// Unlike virtual `GuestMemoryAccess::write_bytes`, this bypasses guest page permissions and
    /// works before virtual publication (e.g., initializing `time` shared memory mapped read-only
    /// to the guest). Reuses the admission, bounded land-first outside `SessionCoherenceGate`,
    /// `PageLedger`, `CpuWriteLog`, and exclusive-reservation invalidation discipline.
    pub fn write_physical_bytes(
        &self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let len = ByteLen::new(u64::try_from(src.len()).map_err(|_| {
            HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        let _ = self.device_memory.validate_physical_range(paddr, len)?;
        if src.is_empty() {
            let state = self.lock_gate()?;
            let _ = state.write_log.queue_len(writer).map_err(|err| match err {
                WriteLogError::UnknownWriter(w) => HostMemoryError::WriterNotRegistered(w),
                other => HostMemoryError::WriteLog(other),
            })?;
            return Ok(());
        }
        let (start_page, end_page) = page_span_for_range(paddr, len)
            .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;

        let mut budget = self.retry_budget(end_page.saturating_sub(start_page));
        loop {
            let mut state = self.lock_gate()?;
            if let Some(req) = scan_write_producers(&state.ledger, start_page, end_page)? {
                drop(state);
                self.wait_and_land_outside_gate(req, &mut budget)?;
                continue;
            }
            if !has_content_epoch_headroom(state.ledger.current_content_epoch(), 1) {
                return Err(HostMemoryError::CoherenceFault(
                    CoherenceFaultKind::LedgerError,
                ));
            }
            let discard_log = self.write_log_discard.load(Ordering::Relaxed);
            let queued = state.write_log.queue_len(writer).map_err(|err| match err {
                WriteLogError::UnknownWriter(w) => HostMemoryError::WriterNotRegistered(w),
                other => HostMemoryError::WriteLog(other),
            })?;
            if !discard_log && state.write_log_capacity_per_writer.saturating_sub(queued) < 1 {
                self.write_log_full_rejections
                    .fetch_add(1, Ordering::Relaxed);
                return Err(HostMemoryError::WriteLogFull { writer });
            }

            // Phase 2: indivisible commit under SessionCoherenceGate.
            self.device_memory.write_physical(paddr, src)?;
            let latest_content_epoch = self.record_physical_write(&mut state, paddr, len, writer)?;
            if !discard_log {
                state
                    .write_log
                    .push(writer, paddr, len, latest_content_epoch)?;
                self.write_log_non_empty.store(true, Ordering::Release);
            }
            return Ok(());
        }
    }

    /// Tells everyone who follows these pages that [`Self::write_physical_bytes`] wrote them.
    fn record_physical_write(
        &self,
        state: &mut CoherenceState,
        paddr: GuestPAddr,
        len: ByteLen,
        writer: WriterId,
    ) -> Result<ContentEpoch, HostMemoryError> {
        let cleared_pages = self
            .exclusive_monitor
            .invalidate_physical_range_returning_cleared(paddr, len);
        let frame_id = state.current_frame_id;
        let outcome = state.ledger.record_guest_ram_write(
            paddr,
            len,
            emulator_write_kind_for_writer(writer),
            frame_id,
        )?;
        let CpuWriteOutcome::Applied {
            latest_content_epoch,
            protection_batch,
            ..
        } = outcome
        else {
            return Err(HostMemoryError::CoherenceFault(
                CoherenceFaultKind::LedgerError,
            ));
        };
        self.follow_ledger(
            &mut state.ledger,
            paddr,
            len,
            &protection_batch,
            ProtectSite::WritePhys,
        );
        self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
        self.bump_region_write_epochs(&mut state.ledger, paddr, len);
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        self.bump_all_write_epochs();
        Ok(latest_content_epoch)
    }

    /// Puts the memory of a save state in its place, in a session whose guest did not run yet.
    /// Several threads may do that at once: the copy is outside of the gate, because until the
    /// guest runs nobody reads what is written here. `None` stands for zeros, which cost nothing
    /// where nothing was written before.
    pub fn restore_physical_bytes(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
        src: Option<&[u8]>,
    ) -> Result<(), HostMemoryError> {
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let overflow = HostMemoryError::PhysicalRangeOverflow { paddr, len };
        let _ = self.device_memory.validate_physical_range(paddr, len)?;
        if let Some(src) = src {
            if u64::try_from(src.len()) != Ok(len.get()) {
                return Err(overflow);
            }
            self.device_memory.write_physical(paddr, src)?;
        } else {
            if !self.device_memory.was_written(paddr, len) {
                return Ok(());
            }
            self.device_memory.zero_physical(paddr, len)?;
        }
        let (start_page, end_page) = page_span_for_range(paddr, len).ok_or(overflow)?;
        let mut state = self.lock_gate()?;
        if scan_write_producers(&state.ledger, start_page, end_page)?.is_some() {
            // The GPU has work in a session that did not run.
            return Err(HostMemoryError::CoherenceFault(
                CoherenceFaultKind::LedgerError,
            ));
        }
        // Not in the log of the writers: that is for who followed the pages before this.
        self.record_physical_write(&mut state, paddr, len, WriterId::HleService(0))
            .map(drop)
    }
}

impl<T: GuestAddressTranslator, L: ProducerLander> HostMemory<T, L> {
    fn validate_segments(
        &self,
        addr: GuestVAddr,
        expected_len: ByteLen,
        segments: &[GuestMappedSegment],
        require_read: bool,
        require_write: bool,
        require_execute: bool,
    ) -> Result<(), GuestAccessError> {
        let mut total = 0_u64;
        for seg in segments {
            if seg.len.is_zero() {
                return Err(fault(addr, expected_len, CoherenceFaultKind::Other));
            }
            total = total
                .checked_add(seg.len.get())
                .ok_or_else(|| fault(addr, expected_len, CoherenceFaultKind::Other))?;
            if (require_read && !seg.perms.read)
                || (require_write && !seg.perms.write)
                || (require_execute && !seg.perms.execute)
            {
                return Err(GuestAccessError::PermissionDenied {
                    addr,
                    len: expected_len,
                });
            }
            if self
                .device_memory
                .validate_physical_range(seg.paddr, seg.len)
                .is_err()
            {
                return Err(fault(addr, expected_len, CoherenceFaultKind::Other));
            }
        }
        if total != expected_len.get() {
            return Err(fault(addr, expected_len, CoherenceFaultKind::Other));
        }
        Ok(())
    }

    fn map_land_err(addr: GuestVAddr, len: ByteLen, err: HostMemoryError) -> GuestAccessError {
        match err {
            HostMemoryError::CoherenceFault(kind) => fault(addr, len, kind),
            _ => fault(addr, len, CoherenceFaultKind::Other),
        }
    }

    fn read_bytes_with_scratch(
        &self,
        addr: GuestVAddr,
        dst: &mut [u8],
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(), GuestAccessError> {
        self.read_bytes_internal(addr, dst, true, false, None, false, segments)
    }

    fn read_bytes_skip_producer_land_with_scratch(
        &self,
        addr: GuestVAddr,
        dst: &mut [u8],
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(), GuestAccessError> {
        self.read_bytes_internal(addr, dst, true, false, None, true, segments)
    }

    /// Reads the `N` bytes at `addr` from guest RAM as native guest code does, without the gate.
    /// `None` where the gate has something to decide or a fault to tell: the caller takes it then.
    #[inline]
    pub(crate) fn read_open_page<const N: usize>(
        &self,
        addr: GuestVAddr,
        access: MemoryAccessKind,
        windows: &mut PageWindows,
    ) -> Option<[u8; N]> {
        let bytes = self.try_read_open_page(addr, access, windows);
        if bytes.is_none() {
            self.gated_cpu_reads.fetch_add(1, Ordering::Relaxed);
        } else if let Some(reads) = windows.count_read() {
            self.open_cpu_reads.fetch_add(reads, Ordering::Relaxed);
        }
        bytes
    }

    #[inline]
    fn try_read_open_page<const N: usize>(
        &self,
        addr: GuestVAddr,
        access: MemoryAccessKind,
        windows: &mut PageWindows,
    ) -> Option<[u8; N]> {
        let offset = addr.get() & GUEST_PAGE_MASK;
        let end = offset.checked_add(u64::try_from(N).ok()?)?;
        // The RAM is there for as long as `self`, so a shutdown need not wait for this read.
        if end > GUEST_PAGE_SIZE || self.has_verified_reads || !self.admission.is_accepting() {
            return None;
        }
        let page = addr.get() / GUEST_PAGE_SIZE;
        let window = match windows.get(page, self.translator.current_mapping_epoch()) {
            Some(window) => window,
            None => self.look_up_page(addr, page, windows)?,
        };
        let is_allowed = match access {
            MemoryAccessKind::Execute => window.perms.execute,
            MemoryAccessKind::Read => window.perms.read,
            MemoryAccessKind::Write => false,
        };
        let ram_page = window.paddr.page_index().get();
        let stamp = self.page_stamp_mirror.open_stamp(ram_page)?;
        if !is_allowed {
            return None;
        }
        let mut bytes = [0_u8; N];
        let paddr = window.paddr.checked_add(ByteLen::new(offset))?;
        self.device_memory.read_physical(paddr, &mut bytes).ok()?;
        // A page is given to others only after its mapping changed, so the bytes are the guest's
        // own if the mapping is still the one that was looked up. And a producer closes the page
        // before it lands, byte by byte: under the same stamp none did. An ungated inline write
        // tells of itself only afterwards, to this read as to native code.
        fence(Ordering::Acquire);
        (self.translator.current_mapping_epoch() == window.epoch
            && self.page_stamp_mirror.open_stamp(ram_page) == Some(stamp))
        .then_some(bytes)
    }

    #[cold]
    fn look_up_page(
        &self,
        addr: GuestVAddr,
        page: u64,
        windows: &mut PageWindows,
    ) -> Option<PageWindow> {
        let start = GuestVAddr::new(addr.get() & !GUEST_PAGE_MASK);
        let len = ByteLen::new(GUEST_PAGE_SIZE);
        let epoch = self
            .translator
            .translate_range(start, len, &mut windows.segments)
            .ok()?;
        let segment = windows.whole_page()?;
        let window = PageWindow {
            paddr: segment.paddr,
            perms: segment.perms,
            epoch,
        };
        windows.keep(page, window);
        Some(window)
    }

    /// Lock-free single-page read path for HLE/IPC `HostMemoryAccessGuard::read_bytes`.
    /// Pure read-only (writes zero shared atomics) so it never contends with `gpu-back` L1d lines.
    /// Returns `true` iff `dst` was populated coherently without acquiring `SessionCoherenceGate`.
    #[inline]
    fn try_read_open_slice(
        &self,
        addr: GuestVAddr,
        dst: &mut [u8],
        windows: &mut PageWindows,
    ) -> bool {
        if dst.is_empty() || self.has_verified_reads || !self.admission.is_accepting() {
            return false;
        }
        let Ok(len_u64) = u64::try_from(dst.len()) else {
            return false;
        };
        let offset = addr.get() & GUEST_PAGE_MASK;
        let Some(end) = offset.checked_add(len_u64) else {
            return false;
        };
        if end > GUEST_PAGE_SIZE || addr.checked_add(ByteLen::new(len_u64)).is_none() {
            return false;
        }
        let page = addr.get() / GUEST_PAGE_SIZE;
        let Some(window) = windows
            .get(page, self.translator.current_mapping_epoch())
            .or_else(|| self.look_up_page(addr, page, windows))
        else {
            return false;
        };
        if !window.perms.read {
            return false;
        }
        let ram_page = window.paddr.page_index().get();
        let Some(stamp) = self.page_stamp_mirror.open_stamp(ram_page) else {
            return false;
        };
        let Some(paddr) = window.paddr.checked_add(ByteLen::new(offset)) else {
            return false;
        };
        if self.device_memory.read_physical(paddr, dst).is_err() {
            return false;
        }
        fence(Ordering::Acquire);
        self.translator.current_mapping_epoch() == window.epoch
            && self.page_stamp_mirror.open_stamp(ram_page) == Some(stamp)
    }

    /// Lock-free read-only `atomic_load_u32` on open guest RAM pages (avoids nesting
    /// `HostMemory::lock_gate` under the HOS multicore kernel mutex during `ArbitrateLock`,
    /// `WaitForAddress`, and `SignalToAddress` without touching any shared write atomics).
    #[inline]
    fn try_atomic_load_u32_open(
        &self,
        addr: GuestVAddr,
        windows: &mut PageWindows,
    ) -> Option<u32> {
        if self.has_verified_reads || !self.admission.is_accepting() {
            return None;
        }
        let offset = addr.get() & GUEST_PAGE_MASK;
        let page = addr.get() / GUEST_PAGE_SIZE;
        let window = match windows.get(page, self.translator.current_mapping_epoch()) {
            Some(window) => window,
            None => self.look_up_page(addr, page, windows)?,
        };
        if !window.perms.read {
            return None;
        }
        let ram_page = window.paddr.page_index().get();
        let stamp = self.page_stamp_mirror.open_stamp(ram_page)?;
        let paddr = window.paddr.checked_add(ByteLen::new(offset))?;
        let value = self.device_memory.atomic_load_u32(paddr).ok()?;
        fence(Ordering::Acquire);
        (self.translator.current_mapping_epoch() == window.epoch
            && self.page_stamp_mirror.open_stamp(ram_page) == Some(stamp))
        .then_some(value)
    }

    /// Lock-free read-only `atomic_load_u64` on open guest RAM pages.
    #[inline]
    fn try_atomic_load_u64_open(
        &self,
        addr: GuestVAddr,
        windows: &mut PageWindows,
    ) -> Option<u64> {
        if self.has_verified_reads || !self.admission.is_accepting() {
            return None;
        }
        let offset = addr.get() & GUEST_PAGE_MASK;
        let page = addr.get() / GUEST_PAGE_SIZE;
        let window = match windows.get(page, self.translator.current_mapping_epoch()) {
            Some(window) => window,
            None => self.look_up_page(addr, page, windows)?,
        };
        if !window.perms.read {
            return None;
        }
        let ram_page = window.paddr.page_index().get();
        let stamp = self.page_stamp_mirror.open_stamp(ram_page)?;
        let paddr = window.paddr.checked_add(ByteLen::new(offset))?;
        let value = self.device_memory.atomic_load_u64(paddr).ok()?;
        fence(Ordering::Acquire);
        (self.translator.current_mapping_epoch() == window.epoch
            && self.page_stamp_mirror.open_stamp(ram_page) == Some(stamp))
        .then_some(value)
    }

    /// Lock-free atomic `u32` compare-exchange on open guest RAM pages when `ungated_inline_writes`
    /// and `write_log_discard` are active and no exclusive reservations exist.
    ///
    /// Avoids nesting `SessionCoherenceGate` under the HOS multicore kernel mutex during user-space
    /// mutex/condvar/arbiter SVCs (`svcArbitrateLock`, `svcArbitrateUnlock`,
    /// `svcWaitProcessWideKeyAtomic`, `svcSignalProcessWideKey`, `svcWaitForAddress`,
    /// `svcSignalToAddress`) while preserving the exact `PageStampMirror::begin_write` / epoch
    /// visibility protocol of [`Self::try_write_open_pages`].
    #[inline]
    fn try_atomic_compare_exchange_u32_open(
        &self,
        addr: GuestVAddr,
        expected: u32,
        desired: u32,
        windows: &mut PageWindows,
    ) -> Option<Result<u32, u32>> {
        if !self.ungated_inline_writes.load(Ordering::Acquire)
            || !self.write_log_discard.load(Ordering::Acquire)
            || self.has_verified_reads
            || !self.admission.is_accepting()
        {
            return None;
        }
        let offset = addr.get() & GUEST_PAGE_MASK;
        let page = addr.get() / GUEST_PAGE_SIZE;
        let window = match windows.get(page, self.translator.current_mapping_epoch()) {
            Some(window) => window,
            None => self.look_up_page(addr, page, windows)?,
        };
        if !window.perms.read || !window.perms.write {
            return None;
        }
        let ram_page = window.paddr.page_index().get();
        let next_ram_page = ram_page.checked_add(1)?;
        let paddr = window.paddr.checked_add(ByteLen::new(offset))?;
        // Until `writing` drops, the coherence gate must not be acquired; any thread that closes
        // this page, changes mappings, or creates an exclusive reservation waits for `writing`.
        let writing = self.page_stamp_mirror.begin_write();
        if self.exclusive_monitor.has_active_reservations()
            || self.translator.current_mapping_epoch() != window.epoch
            || !writing.are_open(ram_page, next_ram_page)
        {
            return None;
        }
        if expected == desired {
            let cas = self
                .device_memory
                .atomic_compare_exchange_u32(paddr, expected, desired)
                .ok()?;
            return Some(cas);
        }
        let Ok(epoch) = self.content_epochs.advance() else {
            return None;
        };
        let region_count = self.region_write_epochs.len();
        if region_count > 0 {
            self.begun_ungated_ni_write_epoch
                .fetch_add(1, Ordering::Release);
        }
        let cas = match self
            .device_memory
            .atomic_compare_exchange_u32(paddr, expected, desired)
        {
            Ok(cas) => cas,
            Err(_) => {
                if region_count > 0 {
                    self.settled_ungated_ni_write_epoch
                        .fetch_add(1, Ordering::Release);
                }
                return None;
            }
        };
        if cas.is_ok() {
            writing.publish(ram_page, next_ram_page, epoch);
            if region_count > 0 {
                let start = paddr.get();
                let end = start.saturating_add(3);
                self.bump_non_inline_fine_or_wide(start, end);
                let region_idx =
                    usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
                if let Some(slot) = self.non_inline_region_write_epochs.get(region_idx) {
                    slot.fetch_add(1, Ordering::Release);
                }
                if let Some(slot) = self.region_write_epochs.get(region_idx) {
                    slot.fetch_add(1, Ordering::Release);
                }
            }
            self.non_inline_write_epoch.fetch_add(1, Ordering::Release);
            self.write_epoch.fetch_add(1, Ordering::Release);
        }
        if region_count > 0 {
            self.settled_ungated_ni_write_epoch
                .fetch_add(1, Ordering::Release);
        }
        drop(writing);
        Some(cas)
    }

    pub(crate) fn read_code_with_scratch(
        &self,
        addr: GuestVAddr,
        dst: &mut [u8; 4],
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(), GuestAccessError> {
        if (addr.get() & 3) != 0 {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: 4,
            });
        }
        self.read_bytes_internal(addr, dst, false, true, None, false, segments)
    }

    pub(crate) fn read_exclusive_with_scratch(
        &self,
        core_id: u32,
        addr: GuestVAddr,
        dst: &mut [u8],
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(), GuestAccessError> {
        let _ = validate_exclusive_access(addr, dst.len())?;
        self.read_bytes_internal(addr, dst, true, false, Some(core_id), false, segments)
    }

    /// Copies what is in `segments`, which cover `[addr, addr + len)`, to `dst`.
    fn read_segments(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        segments: &[GuestMappedSegment],
        dst: &mut [u8],
    ) -> Result<(), GuestAccessError> {
        let mut offset = 0_usize;
        for &seg in segments {
            let range = next_segment_range(&mut offset, seg, addr, len)?;
            let slice = dst
                .get_mut(range)
                .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
            self.device_memory
                .read_physical(seg.paddr, slice)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal shared guest-read path with explicit permission, exclusive-monitor, and producer-land controls"
    )]
    fn read_bytes_internal(
        &self,
        addr: GuestVAddr,
        dst: &mut [u8],
        require_read: bool,
        require_execute: bool,
        mark_exclusive_core: Option<u32>,
        skip_producer_land: bool,
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(), GuestAccessError> {
        if dst.is_empty() {
            return Ok(());
        }
        let len = ByteLen::new(u64::try_from(dst.len()).map_err(|_| {
            GuestAccessError::AddressOverflow {
                addr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        };

        // A copy that was newer writes away when it came is not waited for again.
        let mut waited = false;
        let mut budget = self.retry_budget(guest_page_count(addr, len));
        if skip_producer_land && mark_exclusive_core.is_none() {
            // Fast path for GPU-coherent reads (`DirtySurfaceIndex` already landed exact overlaps):
            // `DeviceMemory::read_physical` uses relaxed byte atomics over a session-lifetime backing
            // buffer, so try once lock-free and validate `MappingEpoch` after copying. On a
            // concurrent mapping change during a large read, fall through to the
            // `SessionCoherenceGate`-serialized path below so heavy multicore VA churn cannot
            // livelock the reader into exhausting `max_land_revalidation_retries`.
            let epoch = self.translator.translate_range(addr, len, segments)?;
            self.validate_segments(addr, len, segments, require_read, false, require_execute)?;
            self.read_segments(addr, len, segments, dst)?;
            if self.translator.current_mapping_epoch() == epoch {
                return Ok(());
            }
            self.consume_retry_budget(&mut budget)
                .map_err(|kind| fault(addr, len, kind))?;
            self.remap_revalidations.fetch_add(1, Ordering::Relaxed);
        }

        let needs_shadow_verify = loop {
            let mut state = self
                .lock_gate()
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            let epoch = self.translator.translate_range(addr, len, segments)?;
            self.validate_segments(addr, len, segments, require_read, false, require_execute)?;

            let (land_req, shadow_verify) = if skip_producer_land {
                (None, false)
            } else {
                scan_read_producers(&state.ledger, state.read_trap_mode, segments)
                    .map_err(|kind| fault(addr, len, kind))?
            };
            if let Some(req) = land_req {
                if !shadow_verify && self.try_bypass_producer_read_segments(&state.ledger, segments)
                {
                    // Clean sub-page bytes on an SSBO Producer page can be read directly from RAM.
                } else {
                    let filled = self
                        .fill_from_copies(&mut state, segments)
                        .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
                    drop(state);
                    match filled {
                        FromCopies::Done => continue,
                        FromCopies::Coming(owner, written)
                            if !std::mem::replace(&mut waited, true)
                                && self.lander.wait_for_copy(owner, written) =>
                        {
                            continue;
                        }
                        _ => {}
                    }
                    self.producer_read_lands.fetch_add(1, Ordering::Relaxed);
                    self.wait_and_land_outside_gate(req, &mut budget)
                        .map_err(|err| Self::map_land_err(addr, len, err))?;
                    continue;
                }
            }
            if self.translator.current_mapping_epoch() != epoch {
                drop(state);
                self.consume_retry_budget(&mut budget)
                    .map_err(|kind| fault(addr, len, kind))?;
                self.remap_revalidations.fetch_add(1, Ordering::Relaxed);
                continue;
            }

            // Reserved before the bytes are read: a write without the gate either sees the
            // reservation, and takes the gate to clear it, or is over when they are read.
            let mut reserved = None;
            if let Some(core_id) = mark_exclusive_core
                && !self.fastmem_inline_exclusives.load(Ordering::Acquire)
            {
                let first = segments
                    .first()
                    .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                let Some(prev_page) = self
                    .exclusive_monitor
                    .mark_granule_returning_prev(core_id, first.paddr)
                else {
                    return Err(fault(addr, len, CoherenceFaultKind::Other));
                };
                self.page_stamp_mirror.wait_for_writes();
                reserved = Some((core_id, first.paddr, prev_page));
            }
            if let Err(err) = self.read_segments(addr, len, segments, dst) {
                if let Some((core_id, ..)) = reserved {
                    let _ = self.exclusive_monitor.clear_core_returning_prev(core_id);
                }
                return Err(err);
            }
            if let Some((core_id, first_paddr, prev_page)) = reserved
                && let Some(binding) = &self.fastmem
                && binding.arena.shares_physical_backing()
                && self.trap_reserved_pages
            {
                let new_page = first_paddr.page_index();
                let reserved_pages = self.trapped_reservation_pages();
                let sync_pages_two = [new_page, prev_page.unwrap_or(new_page)];
                let sync_slice: &[PageIndex] = if prev_page.is_some_and(|prev| prev != new_page) {
                    &sync_pages_two
                } else {
                    std::slice::from_ref(&new_page)
                };
                if sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    sync_slice,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                    ProtectSite::ExclOther,
                )
                .is_err()
                {
                    let _ = self.exclusive_monitor.clear_core_returning_prev(core_id);
                    return Err(fault(addr, len, CoherenceFaultKind::Other));
                }
            }
            if !skip_producer_land {
                self.open_for_cpu(&mut state, segments);
            }
            break shadow_verify;
        };

        if needs_shadow_verify {
            self.verify_shadow_segments(addr, len, segments, dst)?;
        }
        Ok(())
    }

    /// Opens the pages of `segments` that a producer had left closed, for the CPU that wants them now.
    /// Every way in for the guest does this, also for an exchange that fails: what is left out finds
    /// the page closed for ever, because nothing else opens it.
    /// Closing and opening a page costs a call to the system each, and most of what the GPU leaves
    /// behind is written by it again before the CPU looks at it.
    fn open_for_cpu(&self, state: &mut CoherenceState, segments: &[GuestMappedSegment]) {
        for seg in segments {
            let Some((start, end)) = page_span_for_range(seg.paddr, seg.len) else {
                continue;
            };
            let opened = (state.ledger).open_left_closed_run(
                PageIndex::new(start),
                PageIndex::new(end),
                64,
                false,
            );
            if opened.is_empty() {
                continue;
            }
            self.pages_opened_for_cpu
                .fetch_add(opened.len() as u64, Ordering::Relaxed);
            sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
            if let Some(binding) = &self.fastmem {
                // A failure is kept in `fastmem_vm_failures`, and the mirror refuses what comes next.
                let _ = sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &self.trapped_reservation_pages(),
                    &opened,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                    ProtectSite::OpenCpu,
                );
            }
        }
    }

    /// Brings what the GPU holds on the pages of `segments` to guest RAM from copies of it. The GPU
    /// keeps the pages, and the CPU may read them until the next GPU write.
    fn fill_from_copies(
        &self,
        state: &mut CoherenceState,
        segments: &[GuestMappedSegment],
    ) -> Result<FromCopies, HostMemoryError> {
        if !self.lander.has_copies() || state.read_trap_mode == ReadTrapMode::Verify {
            return Ok(FromCopies::Missing);
        }
        for seg in segments {
            let Some((start_page, end_page)) = page_span_for_range(seg.paddr, seg.len) else {
                return Ok(FromCopies::Missing);
            };
            for page in (start_page..end_page).map(PageIndex::new) {
                let snap = state.ledger.page_snapshot(page)?;
                match snap.protection_state {
                    PageProtectionState::Producer if !snap.producers_in_ram => {}
                    PageProtectionState::Landing(_) => return Ok(FromCopies::Missing),
                    _ => continue,
                }
                let mut pieces = Vec::new();
                for write in state.ledger.writes_on_page(page)? {
                    let mut bytes = vec![0; usize::try_from(write.len.get()).unwrap_or(0)];
                    let (owner, written) = (write.owner, write.work_seq());
                    if !self
                        .lander
                        .read_copy(owner, written, write.paddr, &mut bytes)
                    {
                        return Ok(FromCopies::Coming(owner, written));
                    }
                    pieces.push((write, bytes));
                }
                for (write, bytes) in &pieces {
                    self.device_memory.write_physical(write.paddr, bytes)?;
                    // Reservations on the bytes are on this page, which gets its protection below.
                    let _ = self
                        .exclusive_monitor
                        .invalidate_physical_range_returning_cleared(write.paddr, write.len);
                }
                let _ = state.ledger.note_producers_in_ram(page)?;
                if let Some(binding) = &self.fastmem {
                    sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
                    sync_shared_fastmem_for_physical_pages(
                        binding,
                        &self.device_memory,
                        &state.ledger,
                        &self.trapped_reservation_pages(),
                        &[page],
                        &self.fastmem_vm_failures,
                        &self.fastmem_protection_updates,
                        ProtectSite::FillCopy,
                    )?;
                }
            }
        }
        Ok(FromCopies::Done)
    }

    /// Checks whether all `PageProtectionState::Producer` sub-slices of `segments` can safely
    /// bypass GPU landing (sub-page read outside exact GPU-written SSBO bytes, with no `Landing`
    /// transition in flight). Must be called while holding `SessionCoherenceGate`.
    fn try_bypass_producer_read_segments(
        &self,
        ledger: &PageLedger,
        segments: &[GuestMappedSegment],
    ) -> bool {
        let mut stack_ranges = [(GuestPAddr::new(0), ByteLen::new(0)); 8];
        let mut stack_len = 0_usize;
        let mut heap_ranges: Vec<(GuestPAddr, ByteLen)> = Vec::new();
        for &seg in segments {
            let mut cur_pa = seg.paddr.get();
            let seg_end = cur_pa.saturating_add(seg.len.get());
            while cur_pa < seg_end {
                let page_end = (cur_pa & !GUEST_PAGE_MASK)
                    .saturating_add(GUEST_PAGE_SIZE)
                    .min(seg_end);
                let chunk_len = page_end.saturating_sub(cur_pa);
                let Ok(snap) = ledger.page_snapshot(PageIndex::new(cur_pa / GUEST_PAGE_SIZE))
                else {
                    return false;
                };
                match snap.protection_state {
                    PageProtectionState::Producer => {
                        let entry = (GuestPAddr::new(cur_pa), ByteLen::new(chunk_len));
                        if heap_ranges.is_empty() && stack_len < stack_ranges.len() {
                            if let Some(slot) = stack_ranges.get_mut(stack_len) {
                                *slot = entry;
                                stack_len = stack_len.saturating_add(1);
                            }
                        } else {
                            if heap_ranges.is_empty() {
                                heap_ranges.extend_from_slice(
                                    stack_ranges.get(..stack_len).unwrap_or(&[]),
                                );
                            }
                            heap_ranges.push(entry);
                        }
                    }
                    PageProtectionState::Landing(_) => return false,
                    _ => {}
                }
                cur_pa = page_end;
            }
        }
        let slice = if heap_ranges.is_empty() {
            stack_ranges.get(..stack_len).unwrap_or(&[])
        } else {
            heap_ranges.as_slice()
        };
        if slice.is_empty() {
            return false;
        }
        self.lander.can_bypass_producer_read(slice).unwrap_or(false)
    }

    fn verify_shadow_segments(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        segments: &[GuestMappedSegment],
        dst: &[u8],
    ) -> Result<(), GuestAccessError> {
        let mut offset = 0_usize;
        for &seg in segments {
            let range = next_segment_range(&mut offset, seg, addr, len)?;
            let slice = dst
                .get(range)
                .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
            self.lander
                .verify_shadow_read(seg.paddr, slice)
                .map_err(|kind| fault(addr, len, kind))?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one retry loop over the producers of a write"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "one retry loop over the producers of a write"
    )]
    fn prepare_write_phase1<'a>(
        &'a self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        require_write_perm: bool,
        overlay_bytes: Option<&[u8]>,
        defer_open_left_closed: bool,
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(GateGuard<'a>, bool), GuestAccessError> {
        let mut budget = self.retry_budget(guest_page_count(addr, len));
        let overlay_enabled =
            overlay_bytes.is_some() && self.producer_cpu_write_overlay.load(Ordering::Acquire);
        loop {
            let mut state = self
                .lock_gate()
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            let epoch = self.translator.translate_range(addr, len, segments)?;
            self.validate_segments(addr, len, segments, false, require_write_perm, false)?;

            let mut land_req = None;
            let mut has_landing = false;
            for seg in segments.iter() {
                let Some((start_page, end_page)) = page_span_for_range(seg.paddr, seg.len) else {
                    return Err(fault(addr, len, CoherenceFaultKind::Other));
                };
                if let Some(req) = scan_write_producers(&state.ledger, start_page, end_page)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?
                {
                    if overlay_enabled {
                        let snap = state
                            .ledger
                            .page_snapshot(req.page)
                            .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
                        if !matches!(snap.protection_state, PageProtectionState::Producer) {
                            has_landing = true;
                        }
                    }
                    land_req = Some(req);
                    break;
                }
            }
            if let Some(req) = land_req
                && (!overlay_enabled || has_landing)
            {
                drop(state);
                self.producer_write_lands.fetch_add(1, Ordering::Relaxed);
                self.wait_and_land_outside_gate(req, &mut budget)
                    .map_err(|err| Self::map_land_err(addr, len, err))?;
                continue;
            }
            let use_overlay = land_req.is_some();

            let seg_count = segments.len();
            let seg_count_u64 = u64::try_from(seg_count)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
            if !has_content_epoch_headroom(state.ledger.current_content_epoch(), seg_count_u64) {
                return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
            }
            let discard_log = self.write_log_discard.load(Ordering::Relaxed);
            let queued = state.write_log.queue_len(writer).map_err(|err| match err {
                WriteLogError::UnknownWriter(_) => {
                    fault(addr, len, CoherenceFaultKind::UnknownWriter)
                }
                _ => fault(addr, len, CoherenceFaultKind::Other),
            })?;
            if !discard_log
                && state.write_log_capacity_per_writer.saturating_sub(queued) < seg_count
            {
                self.write_log_full_rejections
                    .fetch_add(1, Ordering::Relaxed);
                return Err(fault(addr, len, CoherenceFaultKind::WriteLogFull));
            }
            if self.translator.current_mapping_epoch() != epoch {
                drop(state);
                self.consume_retry_budget(&mut budget)
                    .map_err(|kind| fault(addr, len, kind))?;
                self.remap_revalidations.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            for &seg in segments.iter() {
                prevalidate_ledger_range(&state.ledger, seg.paddr, seg.len)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
            }
            if use_overlay && let Some(src) = overlay_bytes {
                // Collect only slices residing on live `Producer` pages; reject if any
                // overlapping page transitioned to `Landing` or the lander cannot overlay.
                // Stack-stage up to 4 producer pages to avoid a heap allocation per faulted store.
                let mut inline_slices: [(GuestPAddr, &[u8]); 4] = [(GuestPAddr::new(0), &[]); 4];
                let mut inline_len = 0_usize;
                let mut overflow_slices: Vec<(GuestPAddr, &[u8])> = Vec::new();
                let mut offset = 0_usize;
                let mut reject_overlay = false;
                for &seg in segments.iter() {
                    let range = next_segment_range(&mut offset, seg, addr, len)?;
                    let seg_bytes = src
                        .get(range)
                        .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                    let mut seg_off = 0_usize;
                    let mut cur_pa = seg.paddr.get();
                    let seg_end = cur_pa.saturating_add(seg.len.get());
                    while cur_pa < seg_end {
                        let page_end = (cur_pa & !GUEST_PAGE_MASK)
                            .saturating_add(GUEST_PAGE_SIZE)
                            .min(seg_end);
                        let chunk_len = usize::try_from(page_end.saturating_sub(cur_pa))
                            .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
                        let snap = state
                            .ledger
                            .page_snapshot(PageIndex::new(cur_pa / GUEST_PAGE_SIZE))
                            .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
                        match snap.protection_state {
                            PageProtectionState::Producer => {
                                if let Some(slice) =
                                    seg_bytes.get(seg_off..seg_off.saturating_add(chunk_len))
                                {
                                    let item = (GuestPAddr::new(cur_pa), slice);
                                    if !overflow_slices.is_empty() {
                                        overflow_slices.push(item);
                                    } else if let Some(slot) = inline_slices.get_mut(inline_len) {
                                        *slot = item;
                                        inline_len = inline_len.saturating_add(1);
                                    } else {
                                        overflow_slices.reserve(inline_len.saturating_add(4));
                                        overflow_slices.extend_from_slice(
                                            inline_slices.get(..inline_len).unwrap_or(&[]),
                                        );
                                        overflow_slices.push(item);
                                    }
                                }
                            }
                            PageProtectionState::Landing(_) => {
                                reject_overlay = true;
                                break;
                            }
                            _ => {}
                        }
                        cur_pa = page_end;
                        seg_off = seg_off.saturating_add(chunk_len);
                    }
                    if reject_overlay {
                        break;
                    }
                }
                let producer_slices: &[(GuestPAddr, &[u8])] = if overflow_slices.is_empty() {
                    inline_slices.get(..inline_len).unwrap_or(&[])
                } else {
                    &overflow_slices
                };
                let overlaid = !reject_overlay
                    && !producer_slices.is_empty()
                    && self
                        .lander
                        .try_overlay_cpu_writes(producer_slices)
                        .map_err(|kind| fault(addr, len, kind))?;
                if overlaid {
                    self.producer_overlay_hits.fetch_add(1, Ordering::Relaxed);
                    self.open_for_cpu(&mut state, segments);
                    return Ok((state, true));
                }
                self.producer_overlay_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                let Some(req) = land_req else {
                    return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
                };
                drop(state);
                self.producer_write_lands.fetch_add(1, Ordering::Relaxed);
                self.wait_and_land_outside_gate(req, &mut budget)
                    .map_err(|err| Self::map_land_err(addr, len, err))?;
                continue;
            }
            if !defer_open_left_closed {
                self.open_for_cpu(&mut state, segments);
            }
            return Ok((state, false));
        }
    }

    fn atomic_load_u32_with_scratch(
        &self,
        addr: GuestVAddr,
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<u32, GuestAccessError> {
        if (addr.get() & 3) != 0 {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: 4,
            });
        }
        let len = ByteLen::new(4);
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        };
        let mut budget = self.retry_budget(guest_page_count(addr, len));
        loop {
            let mut state = self
                .lock_gate()
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            let epoch = self.translator.translate_range(addr, len, segments)?;
            self.validate_segments(addr, len, segments, true, false, false)?;
            let (land_req, shadow_verify) =
                scan_read_producers(&state.ledger, state.read_trap_mode, segments)
                    .map_err(|kind| fault(addr, len, kind))?;
            if let Some(req) = land_req {
                if !shadow_verify && self.try_bypass_producer_read_segments(&state.ledger, segments)
                {
                    // Clean sub-page bytes on an SSBO Producer page can be read directly from RAM.
                } else {
                    drop(state);
                    self.producer_read_lands.fetch_add(1, Ordering::Relaxed);
                    self.wait_and_land_outside_gate(req, &mut budget)
                        .map_err(|err| Self::map_land_err(addr, len, err))?;
                    continue;
                }
            }
            if self.translator.current_mapping_epoch() != epoch {
                drop(state);
                self.consume_retry_budget(&mut budget)
                    .map_err(|kind| fault(addr, len, kind))?;
                self.remap_revalidations.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let Some(&seg) = segments.first() else {
                return Err(fault(addr, len, CoherenceFaultKind::Other));
            };
            if segments.len() != 1 || seg.len != len {
                return Err(fault(addr, len, CoherenceFaultKind::Other));
            }
            let value = self
                .device_memory
                .atomic_load_u32(seg.paddr)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            self.open_for_cpu(&mut state, segments);
            drop(state);
            if shadow_verify {
                self.verify_shadow_segments(addr, len, segments, &value.to_le_bytes())?;
            }
            return Ok(value);
        }
    }

    fn atomic_load_u64_with_scratch(
        &self,
        addr: GuestVAddr,
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<u64, GuestAccessError> {
        if (addr.get() & 7) != 0 {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: 8,
            });
        }
        let len = ByteLen::new(8);
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        };
        let mut budget = self.retry_budget(guest_page_count(addr, len));
        loop {
            let mut state = self
                .lock_gate()
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            let epoch = self.translator.translate_range(addr, len, segments)?;
            self.validate_segments(addr, len, segments, true, false, false)?;
            let (land_req, shadow_verify) =
                scan_read_producers(&state.ledger, state.read_trap_mode, segments)
                    .map_err(|kind| fault(addr, len, kind))?;
            if let Some(req) = land_req {
                if !shadow_verify && self.try_bypass_producer_read_segments(&state.ledger, segments)
                {
                    // Clean sub-page bytes on an SSBO Producer page can be read directly from RAM.
                } else {
                    drop(state);
                    self.producer_read_lands.fetch_add(1, Ordering::Relaxed);
                    self.wait_and_land_outside_gate(req, &mut budget)
                        .map_err(|err| Self::map_land_err(addr, len, err))?;
                    continue;
                }
            }
            if self.translator.current_mapping_epoch() != epoch {
                drop(state);
                self.consume_retry_budget(&mut budget)
                    .map_err(|kind| fault(addr, len, kind))?;
                self.remap_revalidations.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let Some(&seg) = segments.first() else {
                return Err(fault(addr, len, CoherenceFaultKind::Other));
            };
            if segments.len() != 1 || seg.len != len {
                return Err(fault(addr, len, CoherenceFaultKind::Other));
            }
            let value = self
                .device_memory
                .atomic_load_u64(seg.paddr)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            self.open_for_cpu(&mut state, segments);
            drop(state);
            if shadow_verify {
                self.verify_shadow_segments(addr, len, segments, &value.to_le_bytes())?;
            }
            return Ok(value);
        }
    }

    fn atomic_compare_exchange_u32_with_scratch(
        &self,
        addr: GuestVAddr,
        writer: WriterId,
        expected: u32,
        desired: u32,
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<Result<u32, u32>, GuestAccessError> {
        if (addr.get() & 3) != 0 {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: 4,
            });
        }
        let len = ByteLen::new(4);
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        };
        let (mut state, _overlaid) =
            self.prepare_write_phase1(addr, len, writer, true, None, false, segments)?;
        self.validate_segments(addr, len, segments, true, true, false)?;
        let Some(&seg) = segments.first() else {
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        };
        if segments.len() != 1 || seg.len != len {
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        }
        prevalidate_ledger_range(&state.ledger, seg.paddr, seg.len)
            .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
        let cas = self
            .device_memory
            .atomic_compare_exchange_u32(seg.paddr, expected, desired)
            .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
        let Ok(prev) = cas else {
            return Ok(cas);
        };
        let cleared_pages = self
            .exclusive_monitor
            .invalidate_physical_range_returning_cleared(seg.paddr, seg.len);
        let frame_id = state.current_frame_id;
        let write_kind = emulator_write_kind_for_writer(writer);
        let outcome = state
            .ledger
            .record_guest_ram_write(seg.paddr, seg.len, write_kind, frame_id)
            .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
        let CpuWriteOutcome::Applied {
            latest_content_epoch,
            protection_batch,
            ..
        } = outcome
        else {
            return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
        };
        self.follow_ledger(
            &mut state.ledger,
            seg.paddr,
            seg.len,
            &protection_batch,
            ProtectSite::WriteAtom,
        );
        self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
        self.bump_region_write_epochs(&mut state.ledger, seg.paddr, seg.len);
        self.sync_armed_invalidation_epoch(&mut state.ledger);
        self.bump_all_write_epochs();
        if !self.write_log_discard.load(Ordering::Relaxed) {
            state
                .write_log
                .push(writer, seg.paddr, seg.len, latest_content_epoch)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::WriteLogFull))?;
            self.write_log_non_empty.store(true, Ordering::Release);
        }
        Ok(Ok(prev))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared internal two-phase write path unifying write_bytes, zero_range, and kernel_zero_range."
    )]
    fn write_two_phase(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        payload: WritePayload<'_>,
        write_kind: EmulatorWriteKind,
        require_write_perm: bool,
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(), GuestAccessError> {
        if len.is_zero() {
            return Ok(());
        }
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        };
        let overlay_bytes = match payload {
            WritePayload::Bytes(src) => Some(src),
            WritePayload::Zero => None,
        };
        let (mut state, overlaid) = self.prepare_write_phase1(
            addr,
            len,
            writer,
            require_write_perm,
            overlay_bytes,
            true,
            segments,
        )?;
        self.commit_write_segments(
            &mut state, addr, len, writer, payload, write_kind, overlaid, segments,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Phase 2 commit helper receiving pre-validated write context under SessionCoherenceGate."
    )]
    fn commit_write_segments(
        &self,
        state: &mut CoherenceState,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        payload: WritePayload<'_>,
        write_kind: EmulatorWriteKind,
        overlaid: bool,
        segments: &[GuestMappedSegment],
    ) -> Result<(), GuestAccessError> {
        for &seg in segments {
            prevalidate_ledger_range(&state.ledger, seg.paddr, seg.len)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
        }
        let frame_id = state.current_frame_id;
        let mut offset = 0_usize;
        for &seg in segments {
            match payload {
                WritePayload::Bytes(src) => {
                    let range = next_segment_range(&mut offset, seg, addr, len)?;
                    let slice = src
                        .get(range)
                        .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                    self.device_memory
                        .write_physical(seg.paddr, slice)
                        .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
                }
                WritePayload::Zero => {
                    self.device_memory
                        .zero_physical(seg.paddr, seg.len)
                        .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
                    if let Some(binding) = &self.fastmem {
                        remark_shared_fastmem_rw_dirty(
                            binding,
                            &self.device_memory,
                            seg.paddr,
                            seg.len,
                        );
                    }
                }
            }
            let cleared_pages = self
                .exclusive_monitor
                .invalidate_physical_range_returning_cleared(seg.paddr, seg.len);
            let mut opened = if !overlaid
                && let Some((s, e)) = page_span_for_range(seg.paddr, seg.len)
            {
                let opened = (state.ledger).open_left_closed_run(
                    PageIndex::new(s),
                    PageIndex::new(e),
                    64,
                    true,
                );
                if !opened.is_empty() {
                    self.pages_opened_for_cpu
                        .fetch_add(opened.len() as u64, Ordering::Relaxed);
                }
                opened
            } else {
                Vec::new()
            };
            let (latest_content_epoch, protection_batch, disarm_paddr, disarm_len) = if overlaid {
                let (ep, batch) = state
                    .ledger
                    .record_producer_overlay_write(seg.paddr, seg.len, frame_id)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
                (ep, batch, seg.paddr, seg.len)
            } else if write_kind == EmulatorWriteKind::CpuTrapWrite
                && self.write_log_discard.load(Ordering::Relaxed)
                && state.read_trap_mode != ReadTrapMode::Verify
            {
                let reserved = self.trapped_reservation_pages();
                let (outcome, dp, dl) = state
                    .ledger
                    .record_guest_ram_write_coalesced(
                        seg.paddr,
                        seg.len,
                        write_kind,
                        frame_id,
                        &reserved,
                    )
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
                let CpuWriteOutcome::Applied {
                    latest_content_epoch,
                    protection_batch,
                    ..
                } = outcome
                else {
                    return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
                };
                (latest_content_epoch, protection_batch, dp, dl)
            } else {
                let outcome = state
                    .ledger
                    .record_guest_ram_write(seg.paddr, seg.len, write_kind, frame_id)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
                let CpuWriteOutcome::Applied {
                    latest_content_epoch,
                    protection_batch,
                    ..
                } = outcome
                else {
                    return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
                };
                (latest_content_epoch, protection_batch, seg.paddr, seg.len)
            };
            if opened.is_empty() {
                self.follow_ledger(
                    &mut state.ledger,
                    disarm_paddr,
                    disarm_len,
                    &protection_batch,
                    ProtectSite::WriteSeg,
                );
            } else if let Some(binding) = &self.fastmem {
                // Fuse `left_closed` reopen and `Armed -> Quiet` transition into ONE VirtualProtect
                // syscall (`NoAccess -> ReadWrite`) instead of `NoAccess -> ReadOnly -> ReadWrite`.
                if !protection_batch.is_empty()
                    && let Some((s, e)) = page_span_for_range(disarm_paddr, disarm_len)
                    && !(opened.first().is_some_and(|p| p.get() <= s)
                        && opened.last().is_some_and(|p| p.get().saturating_add(1) >= e))
                {
                    opened.extend((s..e).map(PageIndex::new));
                    opened.sort_unstable();
                    opened.dedup();
                }
                sync_page_stamp_mirror_slice(&mut state.ledger, &self.page_stamp_mirror);
                let _ = sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &self.trapped_reservation_pages(),
                    &opened,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                    ProtectSite::WriteSeg,
                );
            }
            self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
            self.bump_region_write_epochs(&mut state.ledger, disarm_paddr, disarm_len);
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
            if !self.write_log_discard.load(Ordering::Relaxed) {
                state
                    .write_log
                    .push(writer, seg.paddr, seg.len, latest_content_epoch)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::WriteLogFull))?;
                self.write_log_non_empty.store(true, Ordering::Release);
            }
        }
        Ok(())
    }

    pub(crate) fn write_exclusive_with_scratch(
        &self,
        core_id: u32,
        writer: WriterId,
        addr: GuestVAddr,
        value: &[u8],
        expected: &[u8],
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<bool, GuestAccessError> {
        let len_usize = value.len();
        let len = validate_exclusive_access(addr, len_usize)?;
        if expected.len() != len_usize {
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        }
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(fault(addr, len, CoherenceFaultKind::Other));
        };

        let (mut state, _) =
            self.prepare_write_phase1(addr, len, writer, true, None, false, segments)?;
        let (committed, cleared_pages) = if self.fastmem_inline_exclusives.load(Ordering::Acquire) {
            let committed = if let &[seg] = segments.as_slice() {
                self.device_memory
                    .atomic_compare_exchange_bytes(seg.paddr, expected, value)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?
            } else {
                let mut current = [0_u8; 16];
                let mut offset = 0_usize;
                for &seg in segments.iter() {
                    let range = next_segment_range(&mut offset, seg, addr, len)?;
                    let dst_slice = current
                        .get_mut(range)
                        .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                    self.device_memory
                        .read_physical(seg.paddr, dst_slice)
                        .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
                }
                if current.get(..len_usize) == Some(expected) {
                    let mut write_off = 0_usize;
                    for &seg in segments.iter() {
                        let range = next_segment_range(&mut write_off, seg, addr, len)?;
                        let src_slice = value
                            .get(range)
                            .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                        self.device_memory
                            .write_physical(seg.paddr, src_slice)
                            .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
                    }
                    true
                } else {
                    false
                }
            };
            let mut cleared = Vec::new();
            if committed {
                for &seg in segments.iter() {
                    cleared.extend(
                        self.exclusive_monitor
                            .invalidate_physical_range_returning_cleared(seg.paddr, seg.len),
                    );
                }
            }
            (committed, cleared)
        } else {
            self.exclusive_monitor
                .commit_segments_with_lock(core_id, segments, || {
                    if let &[seg] = segments.as_slice() {
                        return self
                            .device_memory
                            .atomic_compare_exchange_bytes(seg.paddr, expected, value)
                            .map_err(|_| fault(addr, len, CoherenceFaultKind::Other));
                    }
                    let mut current = [0_u8; 16];
                    let mut offset = 0_usize;
                    for &seg in segments.iter() {
                        let range = next_segment_range(&mut offset, seg, addr, len)?;
                        let dst_slice = current
                            .get_mut(range)
                            .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                        self.device_memory
                            .read_physical(seg.paddr, dst_slice)
                            .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
                    }
                    if current.get(..len_usize) != Some(expected) {
                        return Ok(false);
                    }
                    let mut write_off = 0_usize;
                    for &seg in segments.iter() {
                        let range = next_segment_range(&mut write_off, seg, addr, len)?;
                        let src_slice = value
                            .get(range)
                            .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                        self.device_memory
                            .write_physical(seg.paddr, src_slice)
                            .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
                    }
                    Ok(true)
                })?
        };

        if !committed {
            self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
            return Ok(false);
        }

        let frame_id = state.current_frame_id;
        for &seg in segments.iter() {
            let outcome = state
                .ledger
                .record_guest_ram_write(
                    seg.paddr,
                    seg.len,
                    EmulatorWriteKind::CpuTrapWrite,
                    frame_id,
                )
                .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
            let CpuWriteOutcome::Applied {
                latest_content_epoch,
                protection_batch,
                ..
            } = outcome
            else {
                return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
            };
            self.follow_ledger(
                &mut state.ledger,
                seg.paddr,
                seg.len,
                &protection_batch,
                ProtectSite::WriteAtom,
            );
            self.bump_region_write_epochs(&mut state.ledger, seg.paddr, seg.len);
            self.sync_armed_invalidation_epoch(&mut state.ledger);
            self.bump_all_write_epochs();
            if !self.write_log_discard.load(Ordering::Relaxed) {
                state
                    .write_log
                    .push(writer, seg.paddr, seg.len, latest_content_epoch)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::WriteLogFull))?;
                self.write_log_non_empty.store(true, Ordering::Release);
            }
        }
        self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
        Ok(true)
    }
}

impl<T: fmt::Debug, L: fmt::Debug> fmt::Debug for HostMemory<T, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostMemory")
            .field("device_memory", &self.device_memory)
            .field("admission", &self.admission)
            .field("gate", &self.gate)
            .field("translator", &self.translator)
            .field("lander", &self.lander)
            .finish_non_exhaustive()
    }
}

/// Exclusive SPSC producer view implementing [`GuestMemoryAccess`] with reusable scratch buffers.
pub struct HostMemoryAccessGuard<'a, T, L> {
    host: &'a HostMemory<T, L>,
    writer: WriterId,
    slot: Option<ProducerScratchSlot>,
}

impl<'a, T, L> HostMemoryAccessGuard<'a, T, L> {
    /// Returns the [`WriterId`] owning this SPSC view.
    #[must_use]
    pub const fn writer(&self) -> WriterId {
        self.writer
    }

    /// Returns a shared reference to the underlying [`HostMemory`].
    #[must_use]
    pub const fn host(&self) -> &'a HostMemory<T, L> {
        self.host
    }

    pub(crate) fn with_segment_scratch<R, F>(&mut self, f: F) -> R
    where
        F: FnOnce(&HostMemory<T, L>, WriterId, &mut Vec<GuestMappedSegment>) -> R,
    {
        let mut slot = self.slot.take().unwrap_or_default();
        let res = f(self.host, self.writer, &mut slot.segment_scratch);
        self.slot = Some(slot);
        res
    }

    #[cfg(test)]
    pub(crate) fn segment_scratch_capacity(&self) -> usize {
        self.slot.as_ref().map_or(0, |s| {
            s.segment_scratch
                .capacity()
                .max(s.windows.segments.capacity())
        })
    }
}

impl<T: GuestAddressTranslator, L: ProducerLander> HostMemoryAccessGuard<'_, T, L> {
    /// Reads `ptr` reusing this producer's dedicated `pod_scratch` buffer (`T::SIZE > 64`).
    pub fn read_pod<P: GuestPod>(&mut self, ptr: GuestPtr<P>) -> Result<P, GuestAccessError> {
        let mut scratch = self
            .slot
            .as_mut()
            .map_or_default(|s| std::mem::take(&mut s.pod_scratch));
        let res = ptr.read_with_scratch(self, &mut scratch);
        if let Some(slot) = self.slot.as_mut() {
            slot.pod_scratch = scratch;
        }
        res
    }

    /// Writes `value` to `ptr` reusing this producer's dedicated `pod_scratch` buffer (`T::SIZE > 64`).
    pub fn write_pod<P: GuestPod>(
        &mut self,
        ptr: GuestPtr<P>,
        value: P,
    ) -> Result<(), GuestAccessError> {
        let mut scratch = self
            .slot
            .as_mut()
            .map_or_default(|s| std::mem::take(&mut s.pod_scratch));
        let res = ptr.write_with_scratch(self, self.writer, value, &mut scratch);
        if let Some(slot) = self.slot.as_mut() {
            slot.pod_scratch = scratch;
        }
        res
    }

    /// Reads guest bytes after the caller has already landed any exact byte-overlapping GPU
    /// producers (`DirtySurfaceIndex`), skipping the 4 KiB page-granular producer trap so disjoint
    /// sub-page resident surfaces (e.g. small mip levels sharing one 4 KiB page) do not falsely
    /// land each other.
    pub fn read_bytes_gpu_coherent(
        &mut self,
        addr: GuestVAddr,
        dst: &mut [u8],
    ) -> Result<(), GuestAccessError> {
        let mut slot = self.slot.take().unwrap_or_default();
        let res = self.host.read_bytes_skip_producer_land_with_scratch(
            addr,
            dst,
            &mut slot.segment_scratch,
        );
        self.slot = Some(slot);
        res
    }

    /// Reads physical guest DRAM directly using a caller-validated physical address (the caller
    /// must verify `perms.read`, producer landing, and mapping-epoch stability around this call).
    #[inline]
    pub fn read_physical_bytes(
        &self,
        paddr: GuestPAddr,
        dst: &mut [u8],
    ) -> Result<(), HostMemoryError> {
        self.host.device_memory.read_physical(paddr, dst)
    }

    /// Zero-copy word-granular comparison of physical guest DRAM `[paddr, paddr + expected.len())`
    /// against `expected` using a caller-validated physical address (same preconditions as
    /// [`Self::read_physical_bytes`]).
    #[inline]
    pub fn bytes_equal_physical(
        &self,
        paddr: GuestPAddr,
        expected: &[u8],
    ) -> Result<bool, HostMemoryError> {
        self.host
            .device_memory
            .bytes_equal_physical(paddr, expected)
    }

    /// Fused compare-and-read of physical guest DRAM (see
    /// [`HostMemory::read_physical_if_changed`]).
    #[inline]
    pub fn read_physical_if_changed(
        &self,
        paddr: GuestPAddr,
        expected: &[u8],
        dst: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        self.host
            .device_memory
            .read_physical_if_changed(paddr, expected, dst)
    }

    /// Single-pass in-place compare-and-read of physical guest DRAM using a caller-validated
    /// physical address (same preconditions as [`Self::read_physical_bytes`]).
    #[inline]
    pub fn read_physical_bytes_if_changed(
        &self,
        paddr: GuestPAddr,
        buf: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        self.host
            .device_memory
            .read_physical_if_changed_in_place(paddr, buf)
    }

    /// Single-pass physical page diff directly into `shadow` (see
    /// [`DeviceMemory::diff_physical_into_shadow`]).
    #[inline]
    pub fn diff_physical_into_shadow(
        &self,
        paddr: GuestPAddr,
        shadow: &mut [u8],
        scratch_tail: &mut [u8; 4096],
    ) -> Result<Option<(usize, Vec<u8>)>, HostMemoryError> {
        self.host
            .device_memory
            .diff_physical_into_shadow(paddr, shadow, scratch_tail)
    }

    /// Prefetches the leading cache lines of physical guest DRAM at `paddr` and `shadow`.
    #[inline]
    pub fn prefetch_physical_and_shadow(&self, paddr: GuestPAddr, shadow: &[u8]) {
        self.host
            .device_memory
            .prefetch_physical_and_shadow(paddr, shadow);
    }

    /// Zero-allocation physical page diff directly into `shadow` and `out_data` (see
    /// [`DeviceMemory::diff_physical_into_shadow_packed`]).
    #[inline]
    pub fn diff_physical_into_shadow_packed(
        &self,
        paddr: GuestPAddr,
        shadow: &mut [u8],
        scratch_tail: &mut [u8; 4096],
        out_data: &mut Vec<u8>,
    ) -> Result<Option<(usize, u32, u32)>, HostMemoryError> {
        self.host
            .device_memory
            .diff_physical_into_shadow_packed(paddr, shadow, scratch_tail, out_data)
    }

    /// Batched zero-allocation physical page diff hoisting `atomic_slice` lookup, AVX2 dispatch,
    /// and `vzeroupper` boundaries out of the per-page loop (see
    /// [`DeviceMemory::diff_physical_into_shadow_packed_batch`]).
    #[inline]
    pub fn diff_physical_into_shadow_packed_batch<I, FPeek, FGet, FSet>(
        &self,
        items: &mut [I],
        scratch_tail: &mut [u8; 4096],
        out_data: &mut Vec<u8>,
        peek_prefetch: FPeek,
        get_pending: FGet,
        set_outcome: FSet,
    ) where
        FPeek: FnMut(&I) -> Option<(GuestPAddr, &[u8])>,
        FGet: FnMut(&mut I) -> Option<(GuestPAddr, &mut [u8])>,
        FSet: FnMut(&mut I, Result<Option<(usize, u32, u32)>, HostMemoryError>),
    {
        self.host
            .device_memory
            .diff_physical_into_shadow_packed_batch(
                items,
                scratch_tail,
                out_data,
                peek_prefetch,
                get_pending,
                set_outcome,
            );
    }

    /// Direct-physical GPU inline write with optional `CbEqualSkip` (see
    /// [`HostMemory::try_write_physical_gpu_inline`]).
    pub fn try_write_physical_gpu_inline<F: FnMut() -> bool>(
        &self,
        paddr: GuestPAddr,
        src: &[u8],
        skip_if_equal: bool,
        verify_mapping: F,
    ) -> Result<bool, HostMemoryError> {
        self.host.try_write_physical_gpu_inline(
            paddr,
            src,
            self.writer,
            skip_if_equal,
            verify_mapping,
        )
    }

    /// Batched direct-physical GPU inline writes with optional `CbEqualSkip` (see
    /// [`HostMemory::try_write_physical_gpu_inline_batch`]).
    pub fn try_write_physical_gpu_inline_batch<F: FnMut() -> bool>(
        &self,
        writes: &[(GuestPAddr, &[u8])],
        skip_if_equal: bool,
        verify_mapping: F,
    ) -> Result<bool, HostMemoryError> {
        self.host.try_write_physical_gpu_inline_batch(
            writes,
            self.writer,
            skip_if_equal,
            verify_mapping,
        )
    }

    /// Batched direct-physical GPU inline constant-buffer writes reporting exact dirty indices
    /// while preserving `non_inline_write_epoch` (see
    /// [`HostMemory::try_write_physical_gpu_inline_cbuf_batch`]).
    pub fn try_write_physical_gpu_inline_cbuf_batch<const MAX: usize, F: FnMut() -> bool>(
        &self,
        writes: &[(GuestPAddr, &[u8])],
        skip_if_equal: bool,
        out_dirty_indices: &mut [usize; MAX],
        verify_mapping: F,
    ) -> Result<Option<usize>, HostMemoryError> {
        self.host.try_write_physical_gpu_inline_cbuf_batch(
            writes,
            self.writer,
            skip_if_equal,
            out_dirty_indices,
            verify_mapping,
        )
    }

    /// Fast path for [`Self::try_write_physical_gpu_inline_cbuf_batch`] when runs are already
    /// verified non-empty, physically disjoint, and dirty.
    pub fn try_write_physical_gpu_inline_cbuf_disjoint_dirty<
        const MAX: usize,
        F: FnMut() -> bool,
    >(
        &self,
        writes: &[(GuestPAddr, &[u8])],
        verify_mapping: F,
    ) -> Result<bool, HostMemoryError> {
        self.host
            .try_write_physical_gpu_inline_cbuf_disjoint_dirty::<MAX, _>(
                writes,
                self.writer,
                verify_mapping,
            )
    }

    /// Translates `[addr, addr + len)` through the session's published page table into ordered
    /// physical segments without mutating memory or coherence state.
    pub fn translate_guest_range(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        out_segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<MappingEpoch, GuestAccessError> {
        self.host
            .translator
            .translate_range(addr, len, out_segments)
    }

    /// Writes `src` as this view's writer from the `Back` stage; when the write log refuses the
    /// write as full, drains the log and retries once.
    ///
    /// `Back` is the consumer of the write log (`docs/architecture.md` §7.3), while the CPU loop
    /// drains only between quanta, so one guest GPU operation can outgrow the per-writer FIFO on
    /// its own (a pitch DMA of 65k+ short rows queues one entry per row). The capacity check
    /// refuses before any byte or ledger change, so the retry writes exactly once.
    pub fn write_bytes_draining_full_log(
        &mut self,
        addr: GuestVAddr,
        src: &[u8],
    ) -> Result<(), GuestAccessError> {
        let writer = self.writer;
        match self.write_bytes(addr, writer, src) {
            Err(
                full @ GuestAccessError::CoherenceFault {
                    kind: CoherenceFaultKind::WriteLogFull,
                    ..
                },
            ) => {
                if self
                    .host
                    .drain_write_log(|_| ControlFlow::Continue(()))
                    .is_err()
                {
                    return Err(full);
                }
                self.write_bytes(addr, writer, src)
            }
            other => other,
        }
    }
}

impl<T: GuestAddressTranslator, L: ProducerLander> GuestMemoryAccess
    for HostMemoryAccessGuard<'_, T, L>
{
    fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        if dst.is_empty() {
            return Ok(());
        }
        let mut slot = self.slot.take().unwrap_or_default();
        let res = if self.host.try_read_open_slice(addr, dst, &mut slot.windows) {
            Ok(())
        } else {
            self.host
                .read_bytes_with_scratch(addr, dst, &mut slot.segment_scratch)
        };
        self.slot = Some(slot);
        res
    }

    fn write_bytes(
        &mut self,
        addr: GuestVAddr,
        writer: WriterId,
        src: &[u8],
    ) -> Result<(), GuestAccessError> {
        let len = ByteLen::new(u64::try_from(src.len()).map_err(|_| {
            GuestAccessError::AddressOverflow {
                addr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        if writer != self.writer {
            return Err(fault(addr, len, CoherenceFaultKind::UnknownWriter));
        }
        let mut slot = self.slot.take().unwrap_or_default();
        let res = self.host.write_two_phase(
            addr,
            len,
            writer,
            WritePayload::Bytes(src),
            emulator_write_kind_for_writer(writer),
            true,
            &mut slot.segment_scratch,
        );
        self.slot = Some(slot);
        res
    }

    fn zero_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
    ) -> Result<(), GuestAccessError> {
        if writer != self.writer {
            return Err(fault(addr, len, CoherenceFaultKind::UnknownWriter));
        }
        let mut slot = self.slot.take().unwrap_or_default();
        let res = self.host.write_two_phase(
            addr,
            len,
            writer,
            WritePayload::Zero,
            emulator_write_kind_for_writer(writer),
            true,
            &mut slot.segment_scratch,
        );
        self.slot = Some(slot);
        res
    }

    fn kernel_zero_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        kind: KernelZeroKind,
    ) -> Result<(), GuestAccessError> {
        if writer != self.writer {
            return Err(fault(addr, len, CoherenceFaultKind::UnknownWriter));
        }
        let mut slot = self.slot.take().unwrap_or_default();
        let res = self.host.write_two_phase(
            addr,
            len,
            writer,
            WritePayload::Zero,
            kind.to_emulator_write_kind(),
            false,
            &mut slot.segment_scratch,
        );
        self.slot = Some(slot);
        res
    }

    fn atomic_load_u32(&mut self, addr: GuestVAddr) -> Result<u32, GuestAccessError> {
        if (addr.get() & 3) != 0 {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: 4,
            });
        }
        if addr.checked_add(ByteLen::new(4)).is_none() {
            return Err(GuestAccessError::AddressOverflow {
                addr,
                len: ByteLen::new(4),
            });
        }
        let mut slot = self.slot.take().unwrap_or_default();
        let res = if let Some(val) = self.host.try_atomic_load_u32_open(addr, &mut slot.windows) {
            Ok(val)
        } else {
            self.host
                .atomic_load_u32_with_scratch(addr, &mut slot.segment_scratch)
        };
        self.slot = Some(slot);
        res
    }

    fn atomic_load_u64(&mut self, addr: GuestVAddr) -> Result<u64, GuestAccessError> {
        if (addr.get() & 7) != 0 {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: 8,
            });
        }
        if addr.checked_add(ByteLen::new(8)).is_none() {
            return Err(GuestAccessError::AddressOverflow {
                addr,
                len: ByteLen::new(8),
            });
        }
        let mut slot = self.slot.take().unwrap_or_default();
        let res = if let Some(val) = self.host.try_atomic_load_u64_open(addr, &mut slot.windows) {
            Ok(val)
        } else {
            self.host
                .atomic_load_u64_with_scratch(addr, &mut slot.segment_scratch)
        };
        self.slot = Some(slot);
        res
    }

    fn atomic_compare_exchange_u32(
        &mut self,
        addr: GuestVAddr,
        writer: WriterId,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, GuestAccessError> {
        if writer != self.writer {
            return Err(fault(
                addr,
                ByteLen::new(4),
                CoherenceFaultKind::UnknownWriter,
            ));
        }
        if (addr.get() & 3) != 0 {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: 4,
            });
        }
        if addr.checked_add(ByteLen::new(4)).is_none() {
            return Err(GuestAccessError::AddressOverflow {
                addr,
                len: ByteLen::new(4),
            });
        }
        let mut slot = self.slot.take().unwrap_or_default();
        let res = if let Some(cas) = self.host.try_atomic_compare_exchange_u32_open(
            addr,
            expected,
            desired,
            &mut slot.windows,
        ) {
            Ok(cas)
        } else {
            self.host.atomic_compare_exchange_u32_with_scratch(
                addr,
                writer,
                expected,
                desired,
                &mut slot.segment_scratch,
            )
        };
        self.slot = Some(slot);
        res
    }

    fn record_oversized_pod_heap_alloc(&mut self) {
        self.host
            .oversized_pod_heap_allocs
            .fetch_add(1, Ordering::Relaxed);
    }
}

impl<T, L> Drop for HostMemoryAccessGuard<'_, T, L> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.host.gate.lock_state() {
            let _ = state.open_producers.remove(&self.writer);
            if let Some(slot) = self.slot.take() {
                state.scratch_pool.return_slot(self.writer, slot);
            }
        }
    }
}

impl<T: fmt::Debug, L: fmt::Debug> fmt::Debug for HostMemoryAccessGuard<'_, T, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostMemoryAccessGuard")
            .field("writer", &self.writer)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coherence::{GuestPagePerms, HostMemoryConfig};
    use crate::device_memory::DeviceMemory;
    use crate::os_vm::{probe_allocation_granularity, probe_host_page_size};
    use crate::{FlatGuestMap, NoopProducerLander};
    use viberden_memory_model::PageRewatchConfig;
    use viberden_policy::ReadTrapMode;
    use viberden_types::{ByteLen, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr, HostPageSize};

    fn backing(
        va_page: u64,
        pages: u64,
        pa_page: Option<u64>,
        perms: GuestPagePerms,
    ) -> VaBackingUpdate {
        VaBackingUpdate {
            va_start: GuestVAddr::new(va_page.saturating_mul(GUEST_PAGE_SIZE)),
            len: ByteLen::new(pages.saturating_mul(GUEST_PAGE_SIZE)),
            mapping: pa_page.map(|pa| (GuestPAddr::new(pa.saturating_mul(GUEST_PAGE_SIZE)), perms)),
        }
    }

    #[test]
    fn mirror_tracks_aliases_and_reports_only_changed_granules() {
        let hp = probe_host_page_size().unwrap();
        let mut mirror = super::FastmemMirrorState::new(HostPageProtectionTable::new(hp));
        let rw = GuestPagePerms::READ_WRITE;
        let gran = 4 * GUEST_PAGE_SIZE;
        // Two VA ranges alias physical pages 100..108; a huge range stays one run.
        let changed = super::record_va_backing_updates(
            &mut mirror,
            &[
                backing(0, 8, Some(100), rw),
                backing(64, 8, Some(100), rw),
                backing(1 << 20, 2_510_848, Some(4096), rw),
            ],
            gran,
        );
        assert_eq!(changed, [(0, 8), (64, 8), (1 << 20, 2_510_848)]);
        assert_eq!(mirror.pa_to_vas.get(103).map(|a| a.0), Some(vec![3, 67]));
        assert_eq!(
            mirror.pa_to_vas.get(4096 + 9).map(|a| a.0),
            Some(vec![(1 << 20) + 9])
        );
        // Remapping identically changes nothing; unmapping one alias keeps the other.
        let changed =
            super::record_va_backing_updates(&mut mirror, &[backing(0, 8, Some(100), rw)], gran);
        assert_eq!(changed, []);
        let changed =
            super::record_va_backing_updates(&mut mirror, &[backing(65, 1, None, rw)], gran);
        assert_eq!(changed, [(64, 4)]);
        assert_eq!(mirror.pa_to_vas.get(101).map(|a| a.0), Some(vec![1]));
        assert_eq!(mirror.pa_to_vas.get(102).map(|a| a.0), Some(vec![2, 66]));
        let _ = super::record_va_backing_updates(&mut mirror, &[backing(0, 2, None, rw)], gran);
        assert_eq!(mirror.pa_to_vas.get(100).map(|a| a.0), Some(vec![64]));
        assert_eq!(mirror.pa_to_vas.get(101), None);
    }

    #[test]
    fn granule_eligibility_needs_one_aligned_contiguous_mapping_per_granule() {
        let hp = probe_host_page_size().unwrap();
        let mut mirror = super::FastmemMirrorState::new(HostPageProtectionTable::new(hp));
        let rw = GuestPagePerms::READ_WRITE;
        let ro = GuestPagePerms::READ_ONLY;
        let gran = 4 * GUEST_PAGE_SIZE;
        let _ = super::record_va_backing_updates(
            &mut mirror,
            &[
                // Granules 0..2: aligned and contiguous across a permission change.
                backing(0, 6, Some(40), rw),
                backing(6, 2, Some(46), ro),
                // Granule 2: misaligned physical base.
                backing(8, 4, Some(61), rw),
                // Granule 3: half mapped.
                backing(12, 2, Some(80), rw),
                // Granule 4: contiguous but its second page continues elsewhere.
                backing(16, 2, Some(88), rw),
                backing(18, 2, Some(200), rw),
                // Granules 5..7: aligned and contiguous.
                backing(20, 8, Some(92), rw),
            ],
            gran,
        );
        // A range ending on an eligible run has no trailing hole.
        assert_eq!(
            super::granule_eligibility_runs(&mirror, 0, 8, 4),
            [(0, 8, Some(40))]
        );
        assert_eq!(
            super::granule_eligibility_runs(&mirror, 0, 32, 4),
            [
                (0, 8, Some(40)),
                (8, 12, None),
                (20, 8, Some(92)),
                (28, 4, None)
            ]
        );
    }

    #[test]
    fn merge_page_runs_sorts_and_joins_touching_or_overlapping_runs() {
        assert_eq!(super::merge_page_runs(Vec::new()), vec![]);
        assert_eq!(
            super::merge_page_runs(vec![(7, 2), (0, 2), (2, 1), (5, 1), (1, 1), (8, 3)]),
            vec![(0, 3), (5, 1), (7, 4)]
        );
    }

    #[test]
    fn drain_and_close_unmaps_contiguous_runs_with_gaps_and_updates_counters() {
        let hp = probe_host_page_size().unwrap();
        let alloc_gran = probe_allocation_granularity().unwrap().max(hp.get());
        let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(4));
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        let gran = arena.view_granularity();
        let cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let host = HostMemory::with_fastmem(
            cfg,
            dev_mem,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();

        // Map granules 0, 1 (contiguous run of 2) and granule 3 (gap at 2 -> run of 1).
        let pages_per_gran = gran.checked_div(GUEST_PAGE_SIZE).unwrap_or(1);
        let map_granule = |g: u64, epoch: u64| {
            let va = GuestVAddr::new(g.saturating_mul(gran));
            let pa = GuestPAddr::new(g.saturating_mul(gran));
            let len = ByteLen::new(gran);
            host.apply_va_backing_change(
                &[(pa, len)],
                &[VaBackingUpdate {
                    va_start: va,
                    len,
                    mapping: Some((pa, GuestPagePerms::READ_WRITE)),
                }],
                MappingEpoch::new(epoch),
                |t| t.prepare_map_pages(va, pa, pages_per_gran, GuestPagePerms::READ_WRITE),
                |_t, prepared| {
                    let _ = prepared.commit();
                },
            )
            .unwrap();
        };
        map_granule(0, 1);
        map_granule(1, 2);
        map_granule(3, 3);

        let before = host.counters().fastmem_protection_updates;
        host.begin_shutdown();
        host.drain_and_close();
        let after = host.counters().fastmem_protection_updates;
        assert_eq!(after.saturating_sub(before), 3);
        assert_eq!(host.counters().fastmem_drain_failures, 0);
        // After drain, all mapped granules must be unmapped from the fastmem arena.
        let mut buf = [0u8; 4];
        for g in [0u64, 1, 3] {
            assert!(
                arena
                    .read_committed(g.saturating_mul(gran), &mut buf)
                    .is_err()
            );
        }
    }

    #[test]
    fn apply_fastmem_va_updates_rollback_restores_prot_table_on_mid_batch_failure() {
        let hp = probe_host_page_size().unwrap();
        let hp_bytes = hp.get();
        let arena = Arc::new(FastmemArena::new(20).unwrap());
        let binding = super::FastmemBinding {
            arena: Arc::clone(&arena),
            mirror: Mutex::new(super::FastmemMirrorState::new(
                HostPageProtectionTable::new(hp),
            )),
            faulted: AtomicBool::new(false),
        };
        let vm_failures = AtomicU64::new(0);
        let rollback_failures = AtomicU64::new(0);

        // Initial commit: page 0 = ReadWrite, page 1 = ReadOnly.
        let initial = [
            VaProtectionUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(hp_bytes),
                perms: Some(GuestPagePerms::READ_WRITE),
            },
            VaProtectionUpdate {
                va_start: GuestVAddr::new(hp_bytes),
                len: ByteLen::new(hp_bytes),
                perms: Some(GuestPagePerms::READ_ONLY),
            },
        ];
        let staged =
            super::apply_fastmem_va_updates(&binding, &initial, &vm_failures, &rollback_failures)
                .unwrap();
        drop(staged);

        // Inject VM failure so a multi-update batch (commit + uncommit + failing protect_range)
        // fails mid-batch and must roll back `prot_table` identically to the pre-batch state.
        arena.set_inject_vm_failure_for_test(true);
        let batch = [
            VaProtectionUpdate {
                va_start: GuestVAddr::new(hp_bytes.saturating_mul(2)),
                len: ByteLen::new(hp_bytes),
                perms: Some(GuestPagePerms::READ_WRITE),
            },
            VaProtectionUpdate {
                va_start: GuestVAddr::new(hp_bytes),
                len: ByteLen::new(hp_bytes),
                perms: None,
            },
            VaProtectionUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(hp_bytes),
                perms: Some(GuestPagePerms::READ_ONLY),
            },
        ];
        let res =
            super::apply_fastmem_va_updates(&binding, &batch, &vm_failures, &rollback_failures);
        assert!(res.is_err());
        assert_eq!(vm_failures.load(Ordering::Relaxed), 1);
        assert_eq!(rollback_failures.load(Ordering::Relaxed), 0);

        let mirror = binding.mirror.lock().unwrap();
        let p0 = PageIndex::new(0);
        let p1 = PageIndex::new(hp_bytes.checked_div(GUEST_PAGE_SIZE).unwrap_or(0));
        let p2 = PageIndex::new(
            hp_bytes
                .saturating_mul(2)
                .checked_div(GUEST_PAGE_SIZE)
                .unwrap_or(0),
        );
        assert_eq!(
            mirror.prot_table.subpage_protection(p0),
            Some(VmProtect::ReadWrite)
        );
        assert_eq!(
            mirror.prot_table.subpage_protection(p1),
            Some(VmProtect::ReadOnly)
        );
        assert_eq!(mirror.prot_table.subpage_protection(p2), None);
        assert_eq!(
            mirror
                .prot_table
                .effective_protection(HostPageIndex::new(0)),
            VmProtect::ReadWrite
        );
        assert_eq!(
            mirror
                .prot_table
                .effective_protection(HostPageIndex::new(1)),
            VmProtect::ReadOnly
        );
        assert_eq!(
            mirror
                .prot_table
                .effective_protection(HostPageIndex::new(2)),
            VmProtect::NoAccess
        );
    }

    #[test]
    fn apply_shared_fastmem_backing_updates_skips_noop_remap_and_applies_real_changes() {
        let hp = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap().max(hp.get());
        let dram_bytes = ByteLen::new(gran.saturating_mul(4));
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        let cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let host = HostMemory::with_fastmem(
            cfg,
            dev_mem,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();

        let pages_per_gran = gran.checked_div(GUEST_PAGE_SIZE).unwrap_or(1);
        let va = GuestVAddr::new(0);
        let pa0 = GuestPAddr::new(0);
        let pa1 = GuestPAddr::new(gran);
        let len = ByteLen::new(gran);

        let map_it = |pa: GuestPAddr, perms: GuestPagePerms, epoch: u64| {
            host.apply_va_backing_change(
                &[(pa, len)],
                &[VaBackingUpdate {
                    va_start: va,
                    len,
                    mapping: Some((pa, perms)),
                }],
                MappingEpoch::new(epoch),
                |t| t.prepare_map_pages(va, pa, pages_per_gran, perms),
                |_t, prepared| {
                    let _ = prepared.commit();
                },
            )
            .unwrap();
        };

        // Initial map: VA 0 -> PA 0, ReadWrite.
        map_it(pa0, GuestPagePerms::READ_WRITE, 1);
        let after_initial = host.counters().fastmem_protection_updates;
        assert!(after_initial > 0);

        // No-op remap (identical VA -> PA and perms): skips redundant VM ops.
        map_it(pa0, GuestPagePerms::READ_WRITE, 2);
        assert_eq!(host.counters().fastmem_protection_updates, after_initial);

        // Real permission change (ReadWrite -> ReadOnly): updates VM.
        map_it(pa0, GuestPagePerms::READ_ONLY, 3);
        let after_perm_change = host.counters().fastmem_protection_updates;
        assert!(after_perm_change > after_initial);
        arena.write_committed(0, &[0xAB; 4]).unwrap_err();
        let mut buf = [0u8; 4];
        arena.read_committed(0, &mut buf).unwrap();

        // Real PA change (PA 0 -> PA gran, ReadWrite): updates VM.
        map_it(pa1, GuestPagePerms::READ_WRITE, 4);
        assert!(host.counters().fastmem_protection_updates > after_perm_change);
        arena.write_committed(0, &[0xCD; 4]).unwrap();
        arena.read_committed(0, &mut buf).unwrap();
        assert_eq!(buf, [0xCD; 4]);
    }

    #[test]
    fn extending_a_mapping_around_an_existing_view_remaps_only_the_gaps() {
        let hp = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap().max(hp.get());
        let dram_bytes = ByteLen::new(gran.saturating_mul(4));
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        let cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let host = HostMemory::with_fastmem(
            cfg,
            dev_mem,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();
        let identity = |start: u64, len: u64, perms: GuestPagePerms, epoch: u64| {
            host.apply_va_backing_change(
                &[(GuestPAddr::new(start), ByteLen::new(len))],
                &[VaBackingUpdate {
                    va_start: GuestVAddr::new(start),
                    len: ByteLen::new(len),
                    mapping: Some((GuestPAddr::new(start), perms)),
                }],
                MappingEpoch::new(epoch),
                |_t| Ok(()),
                |_t, ()| {},
            )
            .unwrap();
        };
        identity(gran, gran, GuestPagePerms::READ_WRITE, 1);
        arena.write_committed(gran, &[0x11; 4]).unwrap();
        let updates = host.counters().fastmem_protection_updates;
        // The middle granule already views the right pages: it only changes protection, and
        // the gap on each side of it is mapped.
        identity(0, gran.saturating_mul(3), GuestPagePerms::READ_ONLY, 2);
        assert_eq!(host.counters().fastmem_protection_updates, updates + 3);
        assert_eq!(
            arena.mapped_view_pieces(0, gran.saturating_mul(4)),
            [
                (0, gran, 0),
                (gran, gran, gran),
                (gran.saturating_mul(2), gran, gran.saturating_mul(2)),
            ]
        );
        let mut buf = [0u8; 4];
        arena.read_committed(gran, &mut buf).unwrap();
        assert_eq!(buf, [0x11; 4]);
        arena.read_committed(0, &mut buf).unwrap();
        arena
            .read_committed(gran.saturating_mul(2), &mut buf)
            .unwrap();
        arena.write_committed(gran, &[0x22; 4]).unwrap_err();
    }

    #[test]
    fn effective_shared_protect_runs_cap_reserved_pages_to_read_only() {
        let hp = probe_host_page_size().unwrap();
        let ledger = PageLedger::new(64, hp, PageRewatchConfig::Always).unwrap();
        let rw = GuestPagePerms::READ_WRITE;
        let reserved = [
            PageIndex::new(10),
            PageIndex::new(12),
            PageIndex::new(19),
            PageIndex::new(25),
        ];
        assert_eq!(
            super::effective_shared_protect_runs(&ledger, &reserved, 10, 10, rw),
            [
                (10, 1, VmProtect::ReadOnly),
                (11, 1, VmProtect::ReadWrite),
                (12, 1, VmProtect::ReadOnly),
                (13, 6, VmProtect::ReadWrite),
                (19, 1, VmProtect::ReadOnly),
            ]
        );
        assert_eq!(
            super::effective_shared_protect_runs(&ledger, &reserved[1..2], 10, 10, rw),
            [
                (10, 2, VmProtect::ReadWrite),
                (12, 1, VmProtect::ReadOnly),
                (13, 7, VmProtect::ReadWrite),
            ]
        );
        // A reserved page just past the range is not part of it.
        assert_eq!(
            super::effective_shared_protect_runs(&ledger, &reserved[2..], 13, 6, rw),
            [(13, 6, VmProtect::ReadWrite)]
        );
        assert_eq!(
            super::effective_shared_protect_runs(&ledger, &[], 10, 10, GuestPagePerms::READ_ONLY),
            [(10, 10, VmProtect::ReadOnly)]
        );
        // Pages past the ledger cannot be accessed.
        assert_eq!(
            super::effective_shared_protect_runs(&ledger, &reserved, 60, 8, rw),
            [(60, 8, VmProtect::NoAccess)]
        );
    }

    #[test]
    fn landed_runs_keep_the_bytes_between_them_and_renew_every_page_they_touch() {
        use viberden_types::{GpuFenceSeq, ImageHandle, WorkSeq};

        const PAGES: u64 = 4;
        let hp = probe_host_page_size().unwrap();
        let dram_bytes = ByteLen::new(hp.get().max(GUEST_PAGE_SIZE) * PAGES);
        let cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let memory = DeviceMemory::new_aligned(dram_bytes, hp).unwrap();
        let host =
            HostMemory::with_device_memory(memory, cfg, FlatGuestMap::new(), NoopProducerLander)
                .unwrap();
        let owner = ImageHandle::from_raw_parts(1, 1).unwrap();
        let everything = [(GuestPAddr::new(0), ByteLen::new(PAGES * GUEST_PAGE_SIZE))];
        host.device_memory
            .write_physical(GuestPAddr::new(0), &[7; 0x4000])
            .unwrap();
        host.mark_image_producer_physical_ranges(
            owner,
            &everything,
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
        let mut stamps: Vec<(PageIndex, ContentEpoch)> = (0..PAGES)
            .map(|page| (PageIndex::new(page), ContentEpoch::new(0)))
            .collect();
        let mut changed = Vec::new();
        host.refresh_dirty_physical_page_epochs(&mut stamps, &mut changed);

        // Two runs in page 0, one from page 0 into page 1, one that goes back within page 1, and two
        // in page 3 of which the second starts first.
        let runs: [(u64, &[u8]); 7] = [
            (0x10, &[1; 4]),
            (0x20, &[2; 4]),
            (0xFFC, &[3; 8]),
            (0x1100, &[4; 4]),
            (0x1080, &[5; 4]),
            (0x3010, &[6; 4]),
            (0x3004, &[8; 4]),
        ];
        let writes: Vec<(GuestPAddr, &[u8])> = runs
            .iter()
            .map(|&(at, bytes)| (GuestPAddr::new(at), bytes))
            .collect();
        let epoch = || {
            let state = host.lock_gate().unwrap();
            state.ledger.current_content_epoch().get()
        };
        let before = epoch();
        host.commit_ssbo_producer_landing_bytes(owner, &everything, &writes, GpuFenceSeq::new(1))
            .unwrap();
        assert_eq!(epoch() - before, 3, "one for every span of pages");

        let mut expected = [7_u8; 0x4000];
        for (at, bytes) in runs {
            let at = usize::try_from(at).unwrap();
            expected[at..at + bytes.len()].copy_from_slice(bytes);
        }
        let mut ram = [0_u8; 0x4000];
        host.read_physical_bytes(GuestPAddr::new(0), &mut ram)
            .unwrap();
        assert_eq!(ram, expected);
        changed.clear();
        host.refresh_dirty_physical_page_epochs(&mut stamps, &mut changed);
        assert_eq!(changed, [0, 1, 3]);
    }

    #[test]
    fn producer_read_bypass_skips_landing_for_clean_subpage_and_lands_dirty_subpage() {
        use std::sync::atomic::AtomicU64;
        use viberden_types::{GpuFenceSeq, ImageHandle, WorkSeq};

        struct SubpageBypassLander {
            dirty_end: u64,
            bypass_calls: AtomicU64,
            land_calls: AtomicU64,
        }
        impl ProducerLander for SubpageBypassLander {
            fn wait_and_land(&self, _req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind> {
                self.land_calls.fetch_add(1, Ordering::Relaxed);
                Err(CoherenceFaultKind::ReadbackFailed)
            }

            fn can_bypass_producer_read(
                &self,
                ranges: &[(GuestPAddr, ByteLen)],
            ) -> Result<bool, CoherenceFaultKind> {
                self.bypass_calls.fetch_add(1, Ordering::Relaxed);
                Ok(ranges.iter().all(|&(pa, len)| {
                    let s = pa.get();
                    let e = s.saturating_add(len.get());
                    s >= self.dirty_end || e == 0
                }))
            }
        }

        let hp = probe_host_page_size().unwrap();
        let dram_bytes = ByteLen::new(hp.get().max(GUEST_PAGE_SIZE).saturating_mul(4));
        let dev_mem = DeviceMemory::new_aligned(dram_bytes, hp).unwrap();
        dev_mem
            .write_physical(GuestPAddr::new(0xE30), &0x1234_5678u32.to_le_bytes())
            .unwrap();
        let map = FlatGuestMap::new();
        let _ = map
            .prepare_map_pages(
                GuestVAddr::new(0),
                GuestPAddr::new(0),
                4,
                GuestPagePerms::READ_WRITE,
            )
            .unwrap()
            .commit();
        let lander = SubpageBypassLander {
            dirty_end: 0x2D0,
            bypass_calls: AtomicU64::new(0),
            land_calls: AtomicU64::new(0),
        };
        let cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let host = HostMemory::with_device_memory(dev_mem, cfg, map, lander).unwrap();
        host.mark_image_producer_physical_ranges(
            ImageHandle::from_raw_parts(1, 1).unwrap(),
            &[(GuestPAddr::new(0), ByteLen::new(GUEST_PAGE_SIZE))],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();

        host.register_writer(WriterId::CpuCore(0)).unwrap();
        let mut guard = host.open_producer_view(WriterId::CpuCore(0)).unwrap();
        // Clean sibling offset [0xE30..0xE34) bypasses wait_and_land on both byte and atomic reads.
        let mut raw = [0u8; 4];
        guard.read_bytes(GuestVAddr::new(0xE30), &mut raw).unwrap();
        assert_eq!(u32::from_le_bytes(raw), 0x1234_5678);
        assert_eq!(
            guard.atomic_load_u32(GuestVAddr::new(0xE30)).unwrap(),
            0x1234_5678
        );
        assert_eq!(host.lander().land_calls.load(Ordering::Relaxed), 0);
        assert_eq!(host.lander().bypass_calls.load(Ordering::Relaxed), 2);

        // Dirty offset [0x100..0x104) MUST NOT bypass and MUST invoke wait_and_land.
        assert!(guard.read_bytes(GuestVAddr::new(0x100), &mut raw).is_err());
        assert_eq!(host.lander().land_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn commit_ssbo_producer_landing_batch_coalesces_locks_epochs_and_skips_stale() {
        let dram = ByteLen::new(GUEST_PAGE_SIZE * 4);
        let hp = probe_host_page_size().unwrap();
        let cfg = HostMemoryConfig {
            dram_bytes: dram,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let dev_mem = DeviceMemory::new_aligned(dram, hp).unwrap();
        let host =
            HostMemory::with_device_memory(dev_mem, cfg, FlatGuestMap::new(), NoopProducerLander)
                .unwrap();

        let h0 = ImageHandle::from_raw_parts(1, 1).unwrap();
        let h1 = ImageHandle::from_raw_parts(2, 1).unwrap();
        let h2 = ImageHandle::from_raw_parts(3, 1).unwrap();
        let h3 = ImageHandle::from_raw_parts(4, 1).unwrap();
        let p0 = GuestPAddr::new(0);
        let p1 = GuestPAddr::new(GUEST_PAGE_SIZE);
        let p2 = GuestPAddr::new(GUEST_PAGE_SIZE * 2);
        let len = ByteLen::new(GUEST_PAGE_SIZE);

        host.mark_image_producer_physical_ranges(
            h0,
            &[(p0, len)],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
        host.mark_image_producer_physical_ranges(
            h1,
            &[(p1, len)],
            GpuFenceSeq::new(2),
            WorkSeq::new(2),
        )
        .unwrap();
        host.mark_image_producer_physical_ranges(
            h2,
            &[(p2, len)],
            GpuFenceSeq::new(5),
            WorkSeq::new(5),
        )
        .unwrap();
        // Arm a separate RO page so `armed_invalidation_epoch` is tracked.
        let ep_before = host.global_write_epoch();
        let armed_before = host.armed_invalidation_epoch();

        let b0 = [0xAA_u8; 4];
        let b1 = [0xBB_u8; 4];
        let b2 = [0xCC_u8; 4];
        let r0 = [(p0, len)];
        let r1 = [(p1, len)];
        let r2 = [(p2, len)];
        let w0 = [(p0, &b0[..])];
        let w1 = [(p1, &b1[..])];
        let w2 = [(p2, &b2[..])];
        let items = [
            SsboProducerLandingBatchItem {
                image_handle: h0,
                full_phys_ranges: &r0,
                changed_writes: &w0,
                fence_seq: GpuFenceSeq::new(10),
                max_work_seq: Some(WorkSeq::new(2)),
            },
            SsboProducerLandingBatchItem {
                image_handle: h1,
                full_phys_ranges: &r1,
                changed_writes: &w1,
                fence_seq: GpuFenceSeq::new(10),
                max_work_seq: Some(WorkSeq::new(2)),
            },
            SsboProducerLandingBatchItem {
                image_handle: h2,
                full_phys_ranges: &r2,
                changed_writes: &w2,
                fence_seq: GpuFenceSeq::new(10),
                max_work_seq: Some(WorkSeq::new(2)),
            },
            SsboProducerLandingBatchItem {
                image_handle: h3,
                full_phys_ranges: &[],
                changed_writes: &[],
                fence_seq: GpuFenceSeq::new(10),
                max_work_seq: Some(WorkSeq::new(2)),
            },
        ];

        let out = host.commit_ssbo_producer_landing_batch(&items).unwrap();
        assert_eq!(out, vec![true, true, false, false]);

        let mut check = [0u8; 4];
        host.read_physical_bytes(p0, &mut check).unwrap();
        assert_eq!(check, b0);
        host.read_physical_bytes(p1, &mut check).unwrap();
        assert_eq!(check, b1);
        host.read_physical_bytes(p2, &mut check).unwrap();
        assert_eq!(check, [0u8; 4], "superseded item must not touch DRAM");

        // Global write epoch MUST bump ONCE for the entire batch (not twice!).
        assert_eq!(host.global_write_epoch(), ep_before.wrapping_add(1));
        assert_eq!(host.armed_invalidation_epoch(), armed_before);
    }

    #[test]
    fn mark_and_discard_image_producers_batch_bumps_global_epoch_once() {
        let dram = ByteLen::new(GUEST_PAGE_SIZE * 8);
        let hp = probe_host_page_size().unwrap();
        let cfg = HostMemoryConfig {
            dram_bytes: dram,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let dev_mem = DeviceMemory::new_aligned(dram, hp).unwrap();
        let host =
            HostMemory::with_device_memory(dev_mem, cfg, FlatGuestMap::new(), NoopProducerLander)
                .unwrap();
        let h0 = ImageHandle::from_raw_parts(1, 1).unwrap();
        let h1 = ImageHandle::from_raw_parts(2, 1).unwrap();
        let p0 = GuestPAddr::new(0x2000);
        let p1 = GuestPAddr::new(0x4000);
        let len = ByteLen::new(GUEST_PAGE_SIZE);
        let r0 = [(p0, len)];
        let r1 = [(p1, len)];

        let ep0 = host.global_write_epoch();
        host.mark_image_producers_batch(
            &[(h0, &r0, true), (h1, &r1, false)],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
        assert_eq!(host.global_write_epoch(), ep0.wrapping_add(1));

        // Second batch with `bump_if_unchanged = false` on already-marked ranges must not bump.
        let ep1 = host.global_write_epoch();
        host.mark_image_producers_batch(
            &[(h0, &r0, false), (h1, &r1, false)],
            GpuFenceSeq::new(2),
            WorkSeq::new(2),
        )
        .unwrap();
        assert_eq!(host.global_write_epoch(), ep1);

        // Mixed batch: only `h0` asks to bump when unchanged -> single global bump at end.
        host.mark_image_producers_batch(
            &[(h0, &r0, true), (h1, &r1, false)],
            GpuFenceSeq::new(3),
            WorkSeq::new(3),
        )
        .unwrap();
        assert_eq!(host.global_write_epoch(), ep1.wrapping_add(1));

        host.discard_image_producers_batch(&[h0, h1]).unwrap();
    }

    #[test]
    fn mark_image_producer_physical_ranges_with_armed_epochs_reports_bump() {
        let hp = viberden_types::HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let dram = ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(4));
        let cfg = HostMemoryConfig {
            dram_bytes: dram,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let dev_mem = DeviceMemory::new_aligned(dram, hp).unwrap();
        let host =
            HostMemory::with_device_memory(dev_mem, cfg, FlatGuestMap::new(), NoopProducerLander)
                .unwrap();
        let p0 = GuestPAddr::new(0);
        let len = ByteLen::new(GUEST_PAGE_SIZE);
        let _ = host
            .with_ledger_mut(|ledger| {
                ledger.arm_ro_and_snapshot_pages(&[PageIndex::new(0)], &[(p0, len)])
            })
            .unwrap()
            .unwrap();
        let h = ImageHandle::from_raw_parts(42, 1).unwrap();
        let (pre, post) = host
            .mark_image_producer_physical_ranges_with_armed_epochs(
                h,
                &[(p0, len)],
                GpuFenceSeq::new(1),
                WorkSeq::new(1),
            )
            .unwrap();
        assert_eq!(post, pre.wrapping_add(1));
        assert_eq!(host.armed_invalidation_epoch(), post);
        // Re-marking the already-producer page does not bump armed epoch again.
        let (pre2, post2) = host
            .mark_image_producer_physical_ranges_with_armed_epochs(
                h,
                &[(p0, len)],
                GpuFenceSeq::new(2),
                WorkSeq::new(2),
            )
            .unwrap();
        assert_eq!(pre2, post);
        assert_eq!(post2, post);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one page after the other through every query"
    )]
    fn page_stamp_mirror_matches_ledger_across_lock_free_queries() {
        let hp = viberden_types::HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let dram = ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(8));
        let cfg = HostMemoryConfig {
            dram_bytes: dram,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let dev_mem = DeviceMemory::new_aligned(dram, hp).unwrap();
        let host =
            HostMemory::with_device_memory(dev_mem, cfg, FlatGuestMap::new(), NoopProducerLander)
                .unwrap();

        let p0 = PageIndex::new(0);
        let p1 = PageIndex::new(1);
        let mut stamps = [(p0, ContentEpoch::ZERO), (p1, ContentEpoch::ZERO)];
        assert!(host.validate_physical_page_epochs(&stamps));

        // Direct physical write on page 0 invalidates stamp in lock-free mirror.
        host.register_writer(WriterId::HleService(0)).unwrap();
        let mut out_dirty = [0_usize; 4];
        let written = host
            .try_write_physical_gpu_inline_cbuf_batch(
                &[(GuestPAddr::new(0), &[1, 2, 3, 4])],
                WriterId::HleService(0),
                false,
                &mut out_dirty,
                || true,
            )
            .unwrap();
        assert_eq!(written, Some(1));
        assert!(!host.validate_physical_page_epochs(&stamps));
        let mut dirty_pages = Vec::new();
        assert!(host.find_dirty_physical_pages(&stamps, &mut dirty_pages));
        assert_eq!(dirty_pages, vec![p0]);
        dirty_pages.clear();
        assert!(host.find_dirty_physical_pages_in_regions(&stamps, &[0], &mut dirty_pages));
        assert_eq!(dirty_pages, vec![p0]);

        let mut dirty_indices = Vec::new();
        assert!(host.refresh_dirty_physical_page_epochs(&mut stamps, &mut dirty_indices));
        assert_eq!(dirty_indices, vec![0]);
        assert!(host.validate_physical_page_epochs(&stamps));

        // Partial GPU producer on page 2 sets GPU-dirty bit in mirror.
        let p2 = PageIndex::new(2);
        let h_part = ImageHandle::from_raw_parts(8, 1).unwrap();
        host.mark_image_producer_physical_ranges(
            h_part,
            &[(GuestPAddr::new(2 * GUEST_PAGE_SIZE), ByteLen::new(0x100))],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
        assert_ne!(
            host.page_stamp_mirror[2].load(Ordering::Acquire) & PAGE_STAMP_GPU_DIRTY_BIT,
            0
        );
        assert_eq!(
            host.page_stamp_mirror[2].load(Ordering::Acquire),
            host.lock_gate().unwrap().ledger.packed_page_stamp(p2)
        );

        // Arming beside producer on page 2 clears GPU-dirty bit in mirror.
        let ArmRoPagesOutcome::Armed {
            stamps: beside_stamps,
            ..
        } = host
            .with_ledger_mut(|ledger| {
                ledger.arm_ro_and_snapshot_pages(
                    &[p2],
                    &[(
                        GuestPAddr::new(2 * GUEST_PAGE_SIZE + 0x200),
                        ByteLen::new(0x10),
                    )],
                )
            })
            .unwrap()
            .unwrap()
        else {
            panic!("expected Armed outcome beside producer");
        };
        assert_eq!(
            host.page_stamp_mirror[2].load(Ordering::Acquire) & PAGE_STAMP_GPU_DIRTY_BIT,
            0
        );
        assert_eq!(
            host.page_stamp_mirror[2].load(Ordering::Acquire),
            host.lock_gate().unwrap().ledger.packed_page_stamp(p2)
        );
        assert!(host.validate_physical_page_epochs(&beside_stamps));

        // GPU write overlapping beside-producer bytes restores GPU-dirty bit in mirror.
        host.mark_image_producer_physical_ranges(
            h_part,
            &[(
                GuestPAddr::new(2 * GUEST_PAGE_SIZE + 0x200),
                ByteLen::new(0x10),
            )],
            GpuFenceSeq::new(2),
            WorkSeq::new(2),
        )
        .unwrap();
        assert_ne!(
            host.page_stamp_mirror[2].load(Ordering::Acquire) & PAGE_STAMP_GPU_DIRTY_BIT,
            0
        );
        assert!(!host.validate_physical_page_epochs(&beside_stamps));

        // Readback landing begin + commit keeps mirror equal to ledger.
        let owner = ProducerOwner::Image(h_part);
        let _ = host
            .with_ledger_mut(|ledger| ledger.begin_landing(owner, &[p2], GpuFenceSeq::new(3)))
            .unwrap()
            .unwrap();
        assert_eq!(
            host.page_stamp_mirror[2].load(Ordering::Acquire),
            host.lock_gate().unwrap().ledger.packed_page_stamp(p2)
        );
        assert!(
            host.commit_image_producer_landing_bytes(
                h_part,
                &[(GuestPAddr::new(2 * GUEST_PAGE_SIZE), &[0u8; 0x210])],
                GpuFenceSeq::new(3),
                || true,
            )
            .unwrap()
        );
        assert_eq!(
            host.page_stamp_mirror[2].load(Ordering::Acquire),
            host.lock_gate().unwrap().ledger.packed_page_stamp(p2)
        );

        // Unwatch on page 2 keeps mirror equal to ledger.
        let ro_owner = viberden_memory_model::ResourceOwner::Buffer(
            viberden_types::BufferHandle::from_raw_parts(3, 1).unwrap(),
        );
        host.with_ledger_mut(|ledger| {
            let _ = ledger.watch_write(
                ro_owner,
                GuestPAddr::new(2 * GUEST_PAGE_SIZE),
                ByteLen::new(GUEST_PAGE_SIZE),
            );
            let _ = ledger.unwatch_write(ro_owner);
        })
        .unwrap();
        assert_eq!(
            host.page_stamp_mirror[2].load(Ordering::Acquire),
            host.lock_gate().unwrap().ledger.packed_page_stamp(p2)
        );

        // Marking page 1 as GPU producer sets GPU-dirty bit in mirror and keeps epoch unchanged on refresh.
        let h = ImageHandle::from_raw_parts(7, 1).unwrap();
        host.mark_image_producer_physical_ranges(
            h,
            &[(
                GuestPAddr::new(GUEST_PAGE_SIZE),
                ByteLen::new(GUEST_PAGE_SIZE),
            )],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
        assert!(!host.validate_physical_page_epochs(&stamps));
        dirty_indices.clear();
        let prev_p1_ep = stamps[1].1;
        assert!(host.refresh_dirty_physical_page_epochs(&mut stamps, &mut dirty_indices));
        assert_eq!(dirty_indices, vec![1]);
        assert_eq!(stamps[1].1, prev_p1_ep);

        // Discarding producer clears GPU-dirty bit so validation succeeds again.
        host.discard_image_producers_batch(&[h]).unwrap();
        assert!(host.validate_physical_page_epochs(&stamps));
        assert_eq!(
            host.page_stamp_mirror[1].load(Ordering::Acquire),
            host.lock_gate().unwrap().ledger.packed_page_stamp(p1)
        );
    }

    const GPU: WriterId = WriterId::HleService(0);
    const PAGE: ByteLen = ByteLen::new(GUEST_PAGE_SIZE);

    fn config_of(dram_bytes: u64, host_page_size: HostPageSize) -> HostMemoryConfig {
        HostMemoryConfig {
            dram_bytes: ByteLen::new(dram_bytes),
            host_page_size,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 2,
        }
    }

    /// Four pages, mapped from address 0 on, whose inline writes go without the gate.
    fn host_without_gate() -> HostMemory<FlatGuestMap, NoopProducerLander> {
        let host_page = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let config = config_of(4 * GUEST_PAGE_SIZE, host_page);
        let host = HostMemory::new(config, FlatGuestMap::new(), NoopProducerLander).unwrap();
        host.translator()
            .map_pages(
                GuestVAddr::new(0),
                GuestPAddr::new(0),
                4,
                GuestPagePerms::READ_WRITE,
            )
            .unwrap();
        host.register_writer(GPU).unwrap();
        host.set_write_log_discard(true);
        host.set_ungated_inline_writes(true);
        host
    }

    fn page(index: u64) -> GuestPAddr {
        GuestPAddr::new(index.saturating_mul(GUEST_PAGE_SIZE))
    }

    /// Writes to the GPU's constants, and returns how many batches went (without, with) the gate.
    fn inline(
        host: &HostMemory<FlatGuestMap, NoopProducerLander>,
        writes: &[(GuestPAddr, &[u8])],
    ) -> (u64, u64) {
        let before = host.counters();
        let mut dirty = [0_usize; 4];
        let _ = host
            .try_write_physical_gpu_inline_cbuf_batch(writes, GPU, false, &mut dirty, || true)
            .unwrap();
        let after = host.counters();
        let went = |of: fn(&HostMemoryCounters) -> u64| of(&after).wrapping_sub(of(&before));
        (
            went(|counters| counters.ungated_inline_write_batches),
            went(|counters| counters.gated_inline_write_batches),
        )
    }

    fn bytes_at<const N: usize>(
        host: &HostMemory<FlatGuestMap, NoopProducerLander>,
        paddr: GuestPAddr,
    ) -> [u8; N] {
        let mut bytes = [0; N];
        host.read_physical_bytes(paddr, &mut bytes).unwrap();
        bytes
    }

    #[test]
    fn an_inline_write_to_open_pages_does_not_wait_for_the_gate() {
        let host = host_without_gate();
        let stamps = [(PageIndex::new(1), ContentEpoch::ZERO)];
        let region = host.physical_region_write_epoch(0).unwrap();
        let all = host.global_write_epoch();
        let not_inline = host.non_inline_write_epoch();
        let (done, is_done) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let gate = host.lock_gate().unwrap();
            let host = &host;
            scope.spawn(move || {
                let went = inline(host, &[(page(1), &[1, 2]), (page(2), &[3])]);
                let single = host.try_write_physical_gpu_inline(page(3), &[4], GPU, false, || true);
                done.send((went, single.unwrap())).unwrap();
            });
            let went = is_done.recv_timeout(std::time::Duration::from_secs(10));
            assert_eq!(went, Ok(((1, 0), true)));
            drop(gate);
        });
        assert_eq!(bytes_at::<2>(&host, page(1)), [1, 2]);
        assert_eq!(bytes_at::<1>(&host, page(2)), [3]);
        assert_eq!(bytes_at::<1>(&host, page(3)), [4]);
        // Whoever keeps what it read learns of it at every level.
        assert!(!host.validate_physical_page_epochs(&stamps));
        assert!(host.physical_region_write_epoch(0).unwrap() > region);
        assert_eq!(host.global_write_epoch(), all + 2);
        // Of the two, only the single write is not one of constants.
        assert_eq!(host.non_inline_write_epoch(), not_inline + 1);
        assert_eq!(host.settled_write_epoch(), host.begun_write_epoch());
        // One for the batch and one for the single write.
        assert_eq!(host.begun_write_epoch(), 2);
    }

    #[test]
    fn an_inline_write_takes_the_gate_where_it_has_something_to_decide() {
        let host = host_without_gate();
        let one: [(GuestPAddr, &[u8]); 1] = [(page(0), &[1])];
        assert_eq!(inline(&host, &one), (1, 0));

        // Watched: the write opens it again.
        let stamps = host
            .arm_ro_and_snapshot_physical_pages(&[(page(0), PAGE)])
            .unwrap();
        assert!(host.validate_physical_page_epochs(&stamps));
        assert_eq!(inline(&host, &one), (0, 1));
        assert!(!host.validate_physical_page_epochs(&stamps));
        assert_eq!(inline(&host, &one), (1, 0));

        // One watched page is enough for the whole batch.
        let _ = host
            .arm_ro_and_snapshot_physical_pages(&[(page(1), PAGE)])
            .unwrap();
        assert_eq!(inline(&host, &[(page(0), &[1]), (page(1), &[1])]), (0, 1));

        // A reservation, which the write may have to clear.
        assert!(host.exclusive_monitor.mark_granule(0, page(0)));
        assert_eq!(inline(&host, &one), (0, 1));
        assert_eq!(host.exclusive_monitor.reservation_of(0), None);
        assert_eq!(inline(&host, &one), (1, 0));

        // Somebody reads the log of the writes.
        host.set_write_log_discard(false);
        assert_eq!(inline(&host, &one), (0, 1));
        host.set_write_log_discard(true);

        // Drawn to, also beside the bytes of the drawing.
        host.mark_image_producer_physical_ranges(
            ImageHandle::from_raw_parts(8, 1).unwrap(),
            &[(page(2), ByteLen::new(0x100))],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
        assert_eq!(inline(&host, &[(page(2), &[1])]).0, 0);
        assert_eq!(
            inline(&host, &[(GuestPAddr::new(page(2).get() + 0x800), &[1])]).0,
            0
        );

        // One of them is nowhere: then none is written.
        let mut dirty = [0_usize; 4];
        let nowhere: [(GuestPAddr, &[u8]); 2] = [(page(0), &[9]), (page(4), &[9])];
        let refused =
            host.try_write_physical_gpu_inline_cbuf_batch(&nowhere, GPU, false, &mut dirty, || {
                true
            });
        assert!(refused.is_err());
        assert_eq!(bytes_at::<1>(&host, page(0)), [1]);

        // Not where the address says any more, and switched off.
        let is_mapped = || false;
        let moved =
            host.try_write_physical_gpu_inline_cbuf_batch(&one, GPU, false, &mut dirty, is_mapped);
        assert_eq!(moved.unwrap(), None);
        host.set_ungated_inline_writes(false);
        assert_eq!(inline(&host, &one), (0, 1));
    }

    /// Who waits for a write has the gate, and all the others wait for that one.
    #[test]
    fn a_long_inline_write_takes_the_gate() {
        let host_page = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let dram = u64::try_from(MAX_UNGATED_BYTES).unwrap() + GUEST_PAGE_SIZE;
        let host = HostMemory::new(
            config_of(dram, host_page),
            FlatGuestMap::new(),
            NoopProducerLander,
        )
        .unwrap();
        host.register_writer(GPU).unwrap();
        host.set_write_log_discard(true);
        host.set_ungated_inline_writes(true);
        let bytes = vec![7; MAX_UNGATED_BYTES + 1];
        assert_eq!(inline(&host, &[(page(0), &bytes[1..])]), (1, 0));
        assert_eq!(inline(&host, &[(page(0), &bytes)]), (0, 1));
    }

    /// A reservation is made before the bytes are read, and must not outlive a read that fails: it
    /// would send every inline write to the gate.
    #[test]
    fn an_exclusive_read_that_fails_leaves_no_reservation() {
        let host = host_without_gate();
        host.translator()
            .map_pages(
                GuestVAddr::new(0x10_0000),
                page(100),
                1,
                GuestPagePerms::READ_WRITE,
            )
            .unwrap();
        let mut bytes = [0; 4];
        let mut read =
            |at| host.read_exclusive_with_scratch(0, GuestVAddr::new(at), &mut bytes, &mut vec![]);
        assert!(read(0x10_0000).is_err());
        assert_eq!(host.exclusive_monitor.reservation_of(0), None);
        assert!(read(0).is_ok());
        assert!(host.exclusive_monitor.reservation_of(0).is_some());
    }

    #[test]
    fn a_watch_begins_with_the_last_write_that_went_without_the_gate() {
        let host = host_without_gate();
        assert_eq!(inline(&host, &[(page(1), &[7])]), (1, 0));
        let stamps = host
            .arm_ro_and_snapshot_physical_pages(&[(page(1), PAGE)])
            .unwrap();
        assert!(stamps[0].1 > ContentEpoch::ZERO);
        assert!(host.validate_physical_page_epochs(&stamps));
        let of_ledger = host
            .with_ledger_mut(|ledger| ledger.page_snapshot(PageIndex::new(1)).unwrap())
            .unwrap();
        assert_eq!(of_ledger.content_epoch, stamps[0].1);
    }

    /// Runs `act` while a write is under way without the gate: it must not end before that does.
    fn ends_after_the_write(
        host: &HostMemory<FlatGuestMap, NoopProducerLander>,
        act: impl FnOnce(&HostMemory<FlatGuestMap, NoopProducerLander>) + Send,
    ) {
        let (done, is_done) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let writing = host.page_stamp_mirror.begin_write();
            scope.spawn(move || {
                act(host);
                done.send(()).unwrap();
            });
            let early = is_done.recv_timeout(std::time::Duration::from_millis(100));
            assert_eq!(early, Err(std::sync::mpsc::RecvTimeoutError::Timeout));
            drop(writing);
            let late = is_done.recv_timeout(std::time::Duration::from_secs(10));
            assert_eq!(late, Ok(()));
        });
    }

    #[test]
    fn what_a_write_without_the_gate_goes_by_changes_only_after_it() {
        let host = host_without_gate();
        ends_after_the_write(&host, |host| {
            let _ = host
                .arm_ro_and_snapshot_physical_pages(&[(page(0), PAGE)])
                .unwrap();
        });
        ends_after_the_write(&host, |host| {
            let image = ImageHandle::from_raw_parts(8, 1).unwrap();
            let (fence, work) = (GpuFenceSeq::new(1), WorkSeq::new(1));
            host.mark_image_producer_physical_ranges(image, &[(page(1), PAGE)], fence, work)
                .unwrap();
        });
        ends_after_the_write(&host, |host| {
            let mut bytes = [0; 4];
            host.read_exclusive_with_scratch(0, GuestVAddr::new(0x2000), &mut bytes, &mut vec![])
                .unwrap();
        });
        ends_after_the_write(&host, |host| {
            let pages = [(page(3), PAGE)];
            host.apply_va_mapping_change(&pages, &[], MappingEpoch::new(1), |_| Ok(()), |_, ()| {})
                .unwrap();
        });

        let host_page = probe_host_page_size().unwrap();
        let dram = probe_allocation_granularity().unwrap().max(host_page.get());
        let (memory, arena) =
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(dram), host_page, 24).unwrap();
        let config = config_of(dram, host_page);
        let shared = HostMemory::with_fastmem(
            config,
            memory,
            FlatGuestMap::new(),
            NoopProducerLander,
            arena,
        )
        .unwrap();
        ends_after_the_write(&shared, |host| {
            host.apply_va_backing_change(&[], &[], MappingEpoch::new(1), |_| Ok(()), |_, ()| {})
                .unwrap();
        });

        // Nothing of it is in the way of a plain read.
        let writing = host.page_stamp_mirror.begin_write();
        let _: [u8; 4] = bytes_at(&host, page(0));
        drop(writing);
    }

    /// What a cache does: it takes the stamps, reads, and trusts what it read for as long as the
    /// stamps hold. It may read bytes that are newer than its stamps, but no write that is over
    /// may be missing from them. The guest writes beside, with the gate, and so with epochs that
    /// come between those of the other writes.
    #[test]
    fn no_write_that_is_over_hides_from_a_watch() {
        let host = host_without_gate();
        host.register_writer(WriterId::CpuCore(0)).unwrap();
        let stop = AtomicBool::new(false);
        let over = AtomicU64::new(0);
        let begin = std::time::Instant::now();
        let hidden = std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut round = 0_u64;
                while !stop.load(Ordering::Relaxed) {
                    round += 1;
                    let _ = inline(&host, &[(page(1), &round.to_le_bytes())]);
                    over.store(round, Ordering::Release);
                }
            });
            scope.spawn(|| {
                let beside = GuestPAddr::new(page(1).get() + 0x800);
                while !stop.load(Ordering::Relaxed) {
                    let _ = host.write_physical_bytes(beside, &[1], WriterId::CpuCore(0));
                }
            });
            let mut hidden = None;
            while hidden.is_none() && begin.elapsed() < std::time::Duration::from_millis(1500) {
                let Ok(stamps) = host.arm_ro_and_snapshot_physical_pages(&[(page(1), PAGE)]) else {
                    break;
                };
                let read = u64::from_le_bytes(bytes_at(&host, page(1)));
                for _ in 0..8 {
                    let written = over.load(Ordering::Acquire);
                    if !host.validate_physical_page_epochs(&stamps) {
                        break;
                    }
                    if read < written {
                        hidden = Some((read, written));
                    }
                }
            }
            stop.store(true, Ordering::Relaxed);
            hidden
        });
        assert_eq!(hidden, None, "(what was read, what was written by then)");
        let counters = host.counters();
        assert!(counters.ungated_inline_write_batches > 0);
        assert!(counters.gated_inline_write_batches > 0);
        assert_eq!(host.settled_write_epoch(), host.begun_write_epoch());
    }

    #[test]
    fn mark_and_trim_image_producers_batch_hands_off_atomically_without_protection_churn() {
        let host_page = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap().max(host_page.get());
        let dram = gran.max(host_page.get().saturating_mul(8));
        let (memory, arena) =
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(dram), host_page, 24).unwrap();
        let config = config_of(dram, host_page);
        let host = HostMemory::with_fastmem(
            config,
            memory,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();

        let pages_per_gran = gran.checked_div(GUEST_PAGE_SIZE).unwrap_or(1);
        let guest_vaddr = GuestVAddr::new(0);
        let phys_base = GuestPAddr::new(0);
        let map_len = ByteLen::new(gran);
        host.apply_va_backing_change(
            &[(phys_base, map_len)],
            &[VaBackingUpdate {
                va_start: guest_vaddr,
                len: map_len,
                mapping: Some((phys_base, GuestPagePerms::READ_WRITE)),
            }],
            MappingEpoch::new(1),
            |t| {
                t.prepare_map_pages(
                    guest_vaddr,
                    phys_base,
                    pages_per_gran,
                    GuestPagePerms::READ_WRITE,
                )
            },
            |_t, prepared| {
                let _ = prepared.commit();
            },
        )
        .unwrap();

        let img_a = ImageHandle::from_raw_parts(10, 1).unwrap();
        let img_b = ImageHandle::from_raw_parts(11, 1).unwrap();
        let img_c = ImageHandle::from_raw_parts(12, 1).unwrap();

        // Mark C on [page 0, page 1) and A on [page 1, page 3).
        let range_c = [(page(0), PAGE)];
        let range_a = [(page(1), ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)))];
        host.mark_image_producers_batch(
            &[(img_c, &range_c, true), (img_a, &range_a, true)],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
        arena
            .write_committed(GUEST_PAGE_SIZE.saturating_mul(2), &[0x11; 4])
            .unwrap_err();

        let updates_before = host.fastmem_protection_updates.load(Ordering::Relaxed);

        // Atomic handoff: B overwrites [page 0, page 2), A is trimmed by [page 1, page 2), C is discarded.
        let range_b = [(page(0), ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)))];
        let trim_a = [(page(1), PAGE)];
        host.mark_and_trim_image_producers_batch(
            &[(img_b, &range_b, true)],
            &[(img_a, &trim_a)],
            &[img_c],
            GpuFenceSeq::new(2),
            WorkSeq::new(2),
        )
        .unwrap();

        // Pages 0..2 stayed NoAccess throughout the atomic handoff: zero protection updates.
        assert_eq!(
            host.fastmem_protection_updates.load(Ordering::Relaxed),
            updates_before
        );
        let states = host
            .with_ledger_mut(|ledger| {
                [
                    ledger
                        .page_snapshot(PageIndex::new(0))
                        .unwrap()
                        .protection_state,
                    ledger
                        .page_snapshot(PageIndex::new(1))
                        .unwrap()
                        .protection_state,
                    ledger
                        .page_snapshot(PageIndex::new(2))
                        .unwrap()
                        .protection_state,
                ]
            })
            .unwrap();
        assert_eq!(
            states,
            [
                PageProtectionState::Producer,
                PageProtectionState::Producer,
                PageProtectionState::Producer,
            ]
        );

        // Now trim A's remaining untouched page 2 with no replacement producer -> returns to
        // Untracked, and stays closed until the CPU wants it.
        let range_p2 = [(page(2), PAGE)];
        host.trim_image_producers_batch(&[(img_a, &range_p2)])
            .unwrap();
        assert_eq!(
            host.fastmem_protection_updates.load(Ordering::Relaxed),
            updates_before
        );
        let page_2 = GUEST_PAGE_SIZE.saturating_mul(2);
        arena.write_committed(page_2, &[0x5A; 4]).unwrap_err();
        let core = WriterId::CpuCore(0);
        host.register_writer(core).unwrap();
        let mut guard = host.open_producer_view(core).unwrap();
        guard.atomic_load_u32(GuestVAddr::new(page_2)).unwrap();
        arena.write_committed(page_2, &[0x5A; 4]).unwrap();
        let p2_state = host
            .with_ledger_mut(|ledger| {
                ledger
                    .page_snapshot(PageIndex::new(2))
                    .unwrap()
                    .protection_state
            })
            .unwrap();
        assert_eq!(p2_state, PageProtectionState::Untracked);
    }

    #[test]
    fn partial_arm_future_producer_raw_stamp_invalidation() {
        let hp = viberden_types::HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let dram = ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(4));
        let cfg = HostMemoryConfig {
            dram_bytes: dram,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let dev_mem = DeviceMemory::new_aligned(dram, hp).unwrap();
        let host =
            HostMemory::with_device_memory(dev_mem, cfg, FlatGuestMap::new(), NoopProducerLander)
                .unwrap();
        let img = ImageHandle::from_raw_parts(171, 0x8000_0000).unwrap();
        let owner = ProducerOwner::Image(img);
        let p0 = PageIndex::new(0);
        let p1 = PageIndex::new(1);
        let pa1 = GuestPAddr::new(GUEST_PAGE_SIZE);
        let page_len = ByteLen::new(GUEST_PAGE_SIZE);

        host.mark_image_producer_physical_ranges(
            img,
            &[(pa1, page_len)],
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();

        let (armed, unarm, fut) = host
            .try_arm_ro_partial_and_snapshot_physical_pages_with_filter(
                &[(GuestPAddr::new(0), ByteLen::new(GUEST_PAGE_SIZE * 2))],
                0,
                |o| o == owner,
            )
            .unwrap()
            .expect("filtered future producer should succeed");
        assert_eq!(armed.len(), 1);
        assert_eq!(armed[0].0, p0);
        assert!(unarm.is_empty());
        assert_eq!(fut.len(), 1);
        assert_eq!(fut[0].0, p1);
        // Raw stamp keeps PAGE_STAMP_GPU_DIRTY_BIT: validate_physical_page_epochs rejects it,
        // while validate_raw_physical_page_stamps accepts it.
        assert_ne!(fut[0].1 & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        assert!(!host.validate_physical_page_epochs(&[(p1, ContentEpoch::new(fut[0].1 & PAGE_STAMP_EPOCH_MASK))]));
        assert!(host.validate_raw_physical_page_stamps(&fut));

        // Overlay write on producer page bumps ContentEpoch and invalidates raw stamp.
        host.with_ledger_mut(|ledger| {
            let _ = ledger
                .record_producer_overlay_write(pa1, page_len, None)
                .unwrap();
        })
        .unwrap();
        assert!(!host.validate_raw_physical_page_stamps(&fut));

        // Re-capture raw stamp, then land with 0 changed bytes -> clears GPU dirty bit -> invalidates.
        let (_, _, fut2) = host
            .try_arm_ro_partial_and_snapshot_physical_pages_with_filter(
                &[(pa1, page_len)],
                0,
                |o| o == owner,
            )
            .unwrap()
            .expect("re-capture should succeed");
        assert!(host.validate_raw_physical_page_stamps(&fut2));
        host.commit_ssbo_producer_landing_bytes(img, &[(pa1, page_len)], &[], GpuFenceSeq::new(2))
            .unwrap();
        assert!(!host.validate_raw_physical_page_stamps(&fut2));
    }

    #[test]
    fn atomic_compare_exchange_u32_uses_ungated_open_path_and_falls_back_when_closed() {
        let host = host_without_gate();
        let writer = GPU;
        let mut guard = host.open_producer_view(writer).unwrap();
        let va0 = GuestVAddr::new(0x100);
        let va1 = GuestVAddr::new(GUEST_PAGE_SIZE + 0x100);

        // Initial open-page CAS succeeds via ungated fast path even while `SessionCoherenceGate`
        // is held on this thread (proving zero gate lock nesting) and advances write/page epochs.
        let epoch_before = host.write_epoch.load(Ordering::Acquire);
        let ni_before = host.non_inline_write_epoch();
        let stamp_before = host.page_stamp_mirror.stamp(0).unwrap();
        {
            let _gate = host.lock_gate().unwrap();
            assert_eq!(
                guard.atomic_compare_exchange_u32(va0, writer, 0, 0x1234_5678),
                Ok(Ok(0))
            );
            assert_eq!(guard.atomic_load_u32(va0), Ok(0x1234_5678));
            assert!(host.write_epoch.load(Ordering::Acquire) > epoch_before);
            assert!(host.non_inline_write_epoch() > ni_before);
            assert!(host.page_stamp_mirror.stamp(0).unwrap() > stamp_before);

            // CAS mismatch leaves memory and epochs untouched without taking the gate.
            let epoch_mid = host.write_epoch.load(Ordering::Acquire);
            assert_eq!(
                guard.atomic_compare_exchange_u32(va0, writer, 0, 0x9999),
                Ok(Err(0x1234_5678))
            );
            assert_eq!(host.write_epoch.load(Ordering::Acquire), epoch_mid);

            // No-op CAS (`expected == desired`) succeeds without bumping write epochs.
            assert_eq!(
                guard.atomic_compare_exchange_u32(va0, writer, 0x1234_5678, 0x1234_5678),
                Ok(Ok(0x1234_5678))
            );
            assert_eq!(host.write_epoch.load(Ordering::Acquire), epoch_mid);
        }

        // Armed RO page closes the page so CAS falls back to the gated path and invalidates watch.
        let armed = host
            .arm_ro_and_snapshot_physical_pages(&[(page(1), PAGE)])
            .unwrap();
        assert!(host.validate_physical_page_epochs(&armed));
        assert_eq!(
            guard.atomic_compare_exchange_u32(va1, writer, 0, 0xCAFE_BABE),
            Ok(Ok(0))
        );
        assert_eq!(guard.atomic_load_u32(va1), Ok(0xCAFE_BABE));
        assert!(!host.validate_physical_page_epochs(&armed));

        // Exclusive reservation forces fallback to gated path which clears the reservation.
        assert!(host.exclusive_monitor.mark_granule(0, GuestPAddr::new(0x100)));
        assert!(host.exclusive_monitor.has_active_reservations());
        assert_eq!(
            guard.atomic_compare_exchange_u32(va0, writer, 0x1234_5678, 0xDEAD_BEEF),
            Ok(Ok(0x1234_5678))
        );
        assert_eq!(host.exclusive_monitor.reservation_of(0), None);
        assert_eq!(guard.atomic_load_u32(va0), Ok(0xDEAD_BEEF));

        // Disabling `write_log_discard` falls back to gated path and records the write log entry.
        host.set_write_log_discard(false);
        assert_eq!(
            guard.atomic_compare_exchange_u32(va0, writer, 0xDEAD_BEEF, 7),
            Ok(Ok(0xDEAD_BEEF))
        );
        let mut drained = 0usize;
        let _ = host
            .drain_write_log(|_| {
                drained += 1;
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(drained, 1);
    }
}
