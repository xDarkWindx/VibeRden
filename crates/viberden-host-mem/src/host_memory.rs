//! Session-owned [`HostMemory`] and SPSC [`HostMemoryAccessGuard`] (`[B1]`–`[B4]`, `[B9]`).

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::ffi::c_void;
use std::fmt;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use viberden_memory_model::{
    CoherenceFaultKind, CpuReadAction, CpuReadDecisionInput, CpuSubrangeWrite, CpuWriteAction,
    CpuWriteDecisionInput, CpuWriteLogBank, CpuWriteOutcome, DisarmOutcome, DrainStats,
    EmulatorWriteKind, GuestAccessError, GuestMemoryAccess, GuestPod, GuestPtr, KernelZeroKind,
    PageLedger, PageLedgerError, PageProtectionState, ProducerArmToken, ProducerOwner,
    ReadTrapMode, ReadbackError, ReadbackLandingResult, ReadbackTicket, ResourceOwner,
    WriteLogEntry, WriteLogError, WritePos, complete_readback_landing_with, decide_cpu_read,
    decide_cpu_write,
};
use viberden_types::{
    ByteLen, ContentEpoch, FrameId, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr,
    GuestVAddr, HostPageIndex, ImageHandle, MappingEpoch, PageIndex, WorkSeq, WriterId,
};

use crate::admission::{AdmissionGate, AdmissionState};
use crate::coherence::{
    CoherenceState, GuestAddressTranslator, GuestMappedSegment, GuestPagePerms, HostMemoryConfig,
    HostMemoryCounters, LandOutcome, LandRequest, ProducerLander, SessionCoherenceGate,
    VaBackingUpdate, VaProtectionUpdate,
};
use crate::device_memory::DeviceMemory;
use crate::error::HostMemoryError;
use crate::exclusive::PhysicalExclusiveMonitor;
use crate::fastmem::{FastmemAccessCause, FastmemArena, HostPageProtectionTable};
use crate::os_vm::VmProtect;
use crate::scratch::{ProducerScratchPool, ProducerScratchSlot};

const DEFAULT_EXCLUSIVE_PROCESSORS: u32 = 8;
const REGION_WRITE_EPOCH_SHIFT: u32 = 21; // 2 MiB = 1 << 21
const REGION_WRITE_EPOCH_BYTES: u64 = 1_u64 << REGION_WRITE_EPOCH_SHIFT;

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
    if (addr.get() & len_u64.wrapping_sub(1)) != 0 {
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

pub(crate) const fn has_content_epoch_headroom(current: ContentEpoch, required: u64) -> bool {
    u64::MAX.saturating_sub(current.get()) >= required
}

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

pub(crate) fn prevalidate_ledger_range(
    ledger: &PageLedger,
    paddr: GuestPAddr,
    len: ByteLen,
) -> Result<(), PageLedgerError> {
    if len.is_zero() {
        return Err(PageLedgerError::EmptyRange);
    }
    let Some((_, end_page)) = page_span_for_range(paddr, len) else {
        return Err(PageLedgerError::RangeOverflow { paddr, len });
    };
    let last_page = PageIndex::new(end_page.saturating_sub(1));
    let _ = ledger.page_snapshot(last_page)?;
    Ok(())
}

fn scan_write_producers(
    ledger: &PageLedger,
    start_page: u64,
    end_page: u64,
) -> Result<Option<LandRequest>, HostMemoryError> {
    for page_idx in start_page..end_page {
        let page = PageIndex::new(page_idx);
        let snap = ledger.page_snapshot(page)?;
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

#[derive(Clone)]
enum VaPageSet {
    One(PageIndex),
    Many(BTreeSet<PageIndex>),
}

impl VaPageSet {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Many(set) if set.is_empty())
    }

    fn insert(&mut self, vpage: PageIndex) {
        match self {
            Self::One(existing) => {
                if *existing != vpage {
                    let mut set = BTreeSet::new();
                    set.insert(*existing);
                    set.insert(vpage);
                    *self = Self::Many(set);
                }
            }
            Self::Many(set) => {
                set.insert(vpage);
            }
        }
    }

    fn remove(&mut self, vpage: PageIndex) -> bool {
        match self {
            Self::One(existing) => {
                if *existing == vpage {
                    *self = Self::Many(BTreeSet::new());
                    true
                } else {
                    false
                }
            }
            Self::Many(set) => {
                let removed = set.remove(&vpage);
                if removed
                    && set.len() == 1
                    && let Some(&sole) = set.iter().next()
                {
                    *self = Self::One(sole);
                }
                removed
            }
        }
    }

    fn extend_into(&self, out: &mut Vec<PageIndex>) {
        match self {
            Self::One(vp) => out.push(*vp),
            Self::Many(set) => out.extend(set.iter().copied()),
        }
    }
}

fn insert_pa_to_va(
    pa_to_vas: &mut BTreeMap<PageIndex, VaPageSet>,
    pa_page: PageIndex,
    vpage: PageIndex,
) {
    match pa_to_vas.entry(pa_page) {
        Entry::Vacant(e) => {
            e.insert(VaPageSet::One(vpage));
        }
        Entry::Occupied(mut e) => {
            e.get_mut().insert(vpage);
        }
    }
}

fn remove_pa_to_va(
    pa_to_vas: &mut BTreeMap<PageIndex, VaPageSet>,
    pa_page: PageIndex,
    vpage: PageIndex,
) {
    if let Some(set) = pa_to_vas.get_mut(&pa_page) {
        let _ = set.remove(vpage);
        if set.is_empty() {
            pa_to_vas.remove(&pa_page);
        }
    }
}

#[derive(Clone)]
struct FastmemMirrorState {
    prot_table: HostPageProtectionTable,
    /// Per-4KiB guest virtual page -> `(GuestPAddr, GuestPagePerms)` for shared-physical view
    /// synthesis and reverse lookup.
    va_mappings: BTreeMap<PageIndex, (GuestPAddr, GuestPagePerms)>,
    /// Reverse index from 4 KiB physical page -> guest virtual pages mapping it (for syncing
    /// `Armed -> Quiet` transitions on CPU trap writes).
    pa_to_vas: BTreeMap<PageIndex, VaPageSet>,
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
    prot_undo: Vec<(PageIndex, Option<VmProtect>)>,
    undo_log: Vec<(u64, VmProtect, VmProtect)>,
    hp_bytes: u64,
}

const fn ledger_state_cap(state: PageProtectionState) -> VmProtect {
    match state {
        PageProtectionState::Producer | PageProtectionState::Landing(_) => VmProtect::NoAccess,
        PageProtectionState::Armed => VmProtect::ReadOnly,
        PageProtectionState::Untracked
        | PageProtectionState::Quiet
        | PageProtectionState::Volatile => VmProtect::ReadWrite,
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
        .map_or(VmProtect::NoAccess, |snap| {
            ledger_state_cap(snap.protection_state)
        });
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

fn record_va_backing_updates(
    mirror: &mut FastmemMirrorState,
    va_updates: &[VaBackingUpdate],
    gran: u64,
) -> BTreeSet<u64> {
    let pages_per_gran = gran.checked_div(GUEST_PAGE_SIZE).unwrap_or(1).max(1);
    let mut affected_granules: BTreeSet<u64> = BTreeSet::new();
    for update in va_updates {
        let start_vpage = update
            .va_start
            .get()
            .checked_div(GUEST_PAGE_SIZE)
            .unwrap_or(0);
        let page_count = update.len.get().checked_div(GUEST_PAGE_SIZE).unwrap_or(0);
        for idx in 0..page_count {
            let vpage_raw = start_vpage.saturating_add(idx);
            let vpage = PageIndex::new(vpage_raw);
            let new_entry = update.mapping.map(|(base_paddr, perms)| {
                let paddr = GuestPAddr::new(
                    base_paddr
                        .get()
                        .saturating_add(idx.saturating_mul(GUEST_PAGE_SIZE)),
                );
                (paddr, perms)
            });
            if mirror.va_mappings.get(&vpage).copied() == new_entry {
                continue;
            }
            if let Some((old_paddr, _)) = mirror.va_mappings.remove(&vpage) {
                remove_pa_to_va(&mut mirror.pa_to_vas, old_paddr.page_index(), vpage);
            }
            if let Some((paddr, perms)) = new_entry {
                mirror.va_mappings.insert(vpage, (paddr, perms));
                insert_pa_to_va(&mut mirror.pa_to_vas, paddr.page_index(), vpage);
            }
            affected_granules.insert(vpage_raw.checked_div(pages_per_gran).unwrap_or(0));
        }
    }
    affected_granules
}

fn find_eligible_granule_paddr(
    mirror: &FastmemMirrorState,
    gran_start_vpage: u64,
    gran: u64,
    pages_per_gran: u64,
    dram_bytes: u64,
) -> Option<u64> {
    let &(first_pa, _) = mirror.va_mappings.get(&PageIndex::new(gran_start_vpage))?;
    let base_pa = first_pa.get();
    if !base_pa.is_multiple_of(gran) || base_pa.saturating_add(gran) > dram_bytes {
        return None;
    }
    for i in 1..pages_per_gran {
        let vp = PageIndex::new(gran_start_vpage.saturating_add(i));
        let expected_pa = base_pa.saturating_add(i.saturating_mul(GUEST_PAGE_SIZE));
        if mirror
            .va_mappings
            .get(&vp)
            .is_none_or(|&(pa, _)| pa.get() != expected_pa)
        {
            return None;
        }
    }
    Some(base_pa)
}

/// Groups ascending indices into `(first, count)` runs of consecutive values.
fn contiguous_runs(sorted: BTreeSet<u64>) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for idx in sorted {
        match runs.last_mut() {
            Some((first, count)) if first.saturating_add(*count) == idx => {
                *count = count.saturating_add(1);
            }
            _ => runs.push((idx, 1)),
        }
    }
    runs
}

fn execute_shared_fastmem_ops(
    binding: &FastmemBinding,
    hp_bytes: u64,
    unmap_runs: &[(u64, u64)],
    map_runs: &[(u64, u64, u64, Vec<VmProtect>)],
    protect_ops: &[(u64, VmProtect)],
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
    for &(off, prot) in protect_ops {
        if binding.arena.protect_range(off, hp_bytes, prot).is_err() {
            binding.faulted.store(true, Ordering::Release);
            vm_failures.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
        }
        applied = applied.saturating_add(1);
    }
    protection_updates.fetch_add(applied, Ordering::Relaxed);
    Ok(())
}

fn apply_shared_fastmem_backing_updates(
    binding: &FastmemBinding,
    ledger: &PageLedger,
    reserved_pages: &[PageIndex],
    dram_bytes: u64,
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
    let hp_bytes = binding.arena.host_page_size().get();
    let pages_per_gran = gran.checked_div(GUEST_PAGE_SIZE).unwrap_or(1);
    let host_pages_per_gran = gran.checked_div(hp_bytes).unwrap_or(1);
    let affected_granules = record_va_backing_updates(&mut mirror, va_updates, gran);
    if affected_granules.is_empty() {
        return Ok(());
    }

    let mut unmap_runs: Vec<(u64, u64)> = Vec::new();
    let mut map_runs: Vec<(u64, u64, u64, Vec<VmProtect>)> = Vec::new();
    let mut protect_ops: Vec<(u64, VmProtect)> = Vec::new();
    let mut transitions = Vec::new();
    let mut gran_prots = Vec::with_capacity(usize::try_from(host_pages_per_gran).unwrap_or(0));

    for g in affected_granules {
        transitions.clear();
        gran_prots.clear();
        let gran_va = g.saturating_mul(gran);
        let gran_start_vpage = gran_va / GUEST_PAGE_SIZE;
        let Some(target_paddr) = find_eligible_granule_paddr(
            &mirror,
            gran_start_vpage,
            gran,
            pages_per_gran,
            dram_bytes,
        ) else {
            for i in 0..pages_per_gran {
                let _ = mirror
                    .prot_table
                    .unmap_subpage(PageIndex::new(gran_start_vpage.saturating_add(i)));
            }
            if binding.arena.mapped_paddr_for_granule(gran_va).is_some() {
                if let Some(last) = unmap_runs.last_mut()
                    && last.0.saturating_add(last.1) == gran_va
                {
                    last.1 = last.1.saturating_add(gran);
                } else {
                    unmap_runs.push((gran_va, gran));
                }
            }
            continue;
        };

        for i in 0..pages_per_gran {
            let vp = PageIndex::new(gran_start_vpage.saturating_add(i));
            if let Some(&(pa, perms)) = mirror.va_mappings.get(&vp) {
                let eff = effective_shared_page_protect(ledger, reserved_pages, pa, perms);
                if let Some(tr) = mirror.prot_table.set_subpage_protection(vp, eff) {
                    transitions.push(tr);
                }
            }
        }

        if binding.arena.mapped_paddr_for_granule(gran_va) == Some(target_paddr) {
            for tr in &transitions {
                if let Some(off) = tr.host_page_index.get().checked_mul(hp_bytes) {
                    protect_ops.push((off, tr.new_protect));
                }
            }
        } else {
            let start_hp = gran_va.checked_div(hp_bytes).unwrap_or(0);
            for h in 0..host_pages_per_gran {
                gran_prots.push(
                    mirror
                        .prot_table
                        .effective_protection(HostPageIndex::new(start_hp.saturating_add(h))),
                );
            }
            if let Some(last) = map_runs.last_mut()
                && last.0.saturating_add(last.2) == gran_va
                && last.1.saturating_add(last.2) == target_paddr
            {
                last.2 = last.2.saturating_add(gran);
                last.3.extend_from_slice(&gran_prots);
            } else {
                map_runs.push((gran_va, target_paddr, gran, gran_prots.clone()));
            }
        }
    }

    execute_shared_fastmem_ops(
        binding,
        hp_bytes,
        &unmap_runs,
        &map_runs,
        &protect_ops,
        vm_failures,
        protection_updates,
    )?;
    Ok(())
}

fn sync_shared_fastmem_for_physical_pages(
    binding: &FastmemBinding,
    device_memory: &DeviceMemory,
    ledger: &PageLedger,
    reserved_pages: &[PageIndex],
    pages: &[PageIndex],
    vm_failures: &AtomicU64,
    protection_updates: &AtomicU64,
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
    let gran = binding.arena.view_granularity();
    let mut updated_vas = Vec::new();
    for &pa_page in pages {
        if let Some(vas) = mirror.pa_to_vas.get(&pa_page) {
            vas.extend_into(&mut updated_vas);
        }
    }
    updated_vas.sort_unstable();
    updated_vas.dedup();
    let mut protect_ops: Vec<(u64, VmProtect)> = Vec::new();
    let mut dirty_pas: Vec<GuestPAddr> = Vec::new();
    for vpage in updated_vas {
        let Some(&(mapped_pa, perms)) = mirror.va_mappings.get(&vpage) else {
            continue;
        };
        let eff = effective_shared_page_protect(ledger, reserved_pages, mapped_pa, perms);
        if let Some(tr) = mirror.prot_table.set_subpage_protection(vpage, eff)
            && let Some(off) = tr.host_page_index.get().checked_mul(hp_bytes)
        {
            let gran_va = off.checked_div(gran).unwrap_or(0).saturating_mul(gran);
            if binding.arena.mapped_paddr_for_granule(gran_va).is_some() {
                protect_ops.push((off, tr.new_protect));
                if tr.new_protect == VmProtect::ReadWrite {
                    dirty_pas.push(GuestPAddr::new(
                        mapped_pa.page_index().get().saturating_mul(GUEST_PAGE_SIZE),
                    ));
                }
            }
        }
    }

    if protect_ops.is_empty() {
        return Ok(());
    }

    protect_ops.sort_by_key(|&(off, _)| off);
    let mut runs: Vec<(u64, u64, VmProtect)> = Vec::new();
    for (off, prot) in protect_ops {
        if let Some(last) = runs.last_mut()
            && last.0.saturating_add(last.1) == off
            && last.2 == prot
        {
            last.1 = last.1.saturating_add(hp_bytes);
        } else {
            runs.push((off, hp_bytes, prot));
        }
    }

    for (run_start, run_len, prot) in runs {
        if binding
            .arena
            .protect_range(run_start, run_len, prot)
            .is_ok()
        {
            protection_updates.fetch_add(1, Ordering::Relaxed);
        } else {
            binding.faulted.store(true, Ordering::Release);
            vm_failures.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
        }
    }

    for pa_aligned in dirty_pas {
        device_memory.mark_physical_dirty(pa_aligned, ByteLen::new(GUEST_PAGE_SIZE));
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
) {
    if !binding.arena.shares_physical_backing() {
        return;
    }
    let Some((start_pa_page, end_pa_page)) = page_span_for_range(paddr, len) else {
        return;
    };
    let pages: Vec<PageIndex> = (start_pa_page..end_pa_page).map(PageIndex::new).collect();
    let _ = sync_shared_fastmem_for_physical_pages(
        binding,
        device_memory,
        ledger,
        reserved_pages,
        &pages,
        vm_failures,
        protection_updates,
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
    let mut tmp = Vec::new();
    for (&pa_page, vas) in mirror
        .pa_to_vas
        .range(PageIndex::new(start_pa_page)..PageIndex::new(end_pa_page))
    {
        tmp.clear();
        vas.extend_into(&mut tmp);
        if tmp
            .iter()
            .any(|vpage| mirror.prot_table.subpage_protection(*vpage) == Some(VmProtect::ReadWrite))
        {
            let pa_aligned = GuestPAddr::new(pa_page.get().saturating_mul(GUEST_PAGE_SIZE));
            device_memory.mark_physical_dirty(pa_aligned, ByteLen::new(GUEST_PAGE_SIZE));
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
    undo_log: &[(u64, VmProtect, VmProtect)],
    hp_bytes: u64,
    rollback_failures: &AtomicU64,
) {
    for &(offset, old_protect, new_protect) in undo_log.iter().rev() {
        let res = match (old_protect, new_protect) {
            (VmProtect::NoAccess, _) => binding.arena.uncommit_range(offset, hp_bytes),
            (old, VmProtect::NoAccess) => binding.arena.commit_range(offset, hp_bytes, old),
            (old, _) => binding.arena.protect_range(offset, hp_bytes, old),
        };
        if res.is_err() {
            binding.faulted.store(true, Ordering::Release);
            rollback_failures.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn rollback_prot_table(
    prot_table: &mut HostPageProtectionTable,
    prot_undo: &[(PageIndex, Option<VmProtect>)],
) {
    for &(guest_page, prev_protect) in prot_undo.iter().rev() {
        match prev_protect {
            Some(prot) => {
                let _ = prot_table.set_subpage_protection(guest_page, prot);
            }
            None => {
                let _ = prot_table.unmap_subpage(guest_page);
            }
        }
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
    let mut prot_undo: Vec<(PageIndex, Option<VmProtect>)> = Vec::new();
    let mut undo_log: Vec<(u64, VmProtect, VmProtect)> = Vec::new();
    let hp_bytes = binding.arena.host_page_size().get();
    for update in va_updates {
        let start_page = update.va_start.get() / GUEST_PAGE_SIZE;
        let page_count = update.len.get() / GUEST_PAGE_SIZE;
        for idx in 0..page_count {
            let guest_page = PageIndex::new(start_page.saturating_add(idx));
            let prev = mirror.prot_table.subpage_protection(guest_page);
            prot_undo.push((guest_page, prev));
            let transition = match update.perms {
                Some(perms) => mirror.prot_table.set_subpage_perms(guest_page, perms),
                None => mirror.prot_table.unmap_subpage(guest_page),
            };
            if let Some(transition) = transition {
                let Some(offset) = transition.host_page_index.get().checked_mul(hp_bytes) else {
                    rollback_prot_table(&mut mirror.prot_table, &prot_undo);
                    rollback_fastmem_ops(binding, &undo_log, hp_bytes, rollback_failures);
                    vm_failures.fetch_add(1, Ordering::Relaxed);
                    return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
                };
                let res = match (transition.old_protect, transition.new_protect) {
                    (VmProtect::NoAccess, next) => {
                        binding.arena.commit_range(offset, hp_bytes, next)
                    }
                    (_, VmProtect::NoAccess) => binding.arena.uncommit_range(offset, hp_bytes),
                    (_, next) => binding.arena.protect_range(offset, hp_bytes, next),
                };
                if res.is_err() {
                    rollback_prot_table(&mut mirror.prot_table, &prot_undo);
                    rollback_fastmem_ops(binding, &undo_log, hp_bytes, rollback_failures);
                    vm_failures.fetch_add(1, Ordering::Relaxed);
                    return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
                }
                undo_log.push((offset, transition.old_protect, transition.new_protect));
            }
        }
    }
    Ok(StagedFastmemCommit {
        binding,
        mirror,
        prot_undo,
        undo_log,
        hp_bytes,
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
    gate_poison_errors: AtomicU64,
    land_first_retries: AtomicU64,
    remap_revalidations: AtomicU64,
    write_log_full_rejections: AtomicU64,
    max_revalidation_retries_exceeded: AtomicU64,
    oversized_pod_heap_allocs: AtomicU64,
    fastmem_protection_updates: AtomicU64,
    fastmem_vm_failures: AtomicU64,
    fastmem_rollback_failures: AtomicU64,
    fastmem_drain_failures: AtomicU64,
    fastmem_cb_unmapped: AtomicU64,
    fastmem_cb_protected: AtomicU64,
    fastmem_cb_marked: AtomicU64,
    /// Global monotonic write-epoch bumped whenever CPU/HLE/fastmem-disarm writes to guest
    /// physical memory or disarms an `Armed` page (`Lote 3B`).
    pub write_epoch: AtomicU64,
    /// Per-2 MiB physical DRAM region write-epoch table (`[O1]`).
    region_write_epochs: Box<[AtomicU64]>,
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
        let prot_table = HostPageProtectionTable::new(config.host_page_size);
        Self::build(
            device_mem,
            config,
            translator,
            lander,
            Some(FastmemBinding {
                arena,
                mirror: Mutex::new(FastmemMirrorState {
                    prot_table,
                    va_mappings: BTreeMap::new(),
                    pa_to_vas: BTreeMap::new(),
                }),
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
        let ledger = PageLedger::new(
            device_memory.total_guest_pages(),
            config.host_page_size,
            config.rewatch,
        )?;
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
            gate_poison_errors: AtomicU64::new(0),
            land_first_retries: AtomicU64::new(0),
            remap_revalidations: AtomicU64::new(0),
            write_log_full_rejections: AtomicU64::new(0),
            max_revalidation_retries_exceeded: AtomicU64::new(0),
            oversized_pod_heap_allocs: AtomicU64::new(0),
            fastmem_protection_updates: AtomicU64::new(0),
            fastmem_vm_failures: AtomicU64::new(0),
            fastmem_rollback_failures: AtomicU64::new(0),
            fastmem_drain_failures: AtomicU64::new(0),
            fastmem_cb_unmapped: AtomicU64::new(0),
            fastmem_cb_protected: AtomicU64::new(0),
            fastmem_cb_marked: AtomicU64::new(0),
            write_epoch: AtomicU64::new(0),
            region_write_epochs,
        })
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

    pub(crate) fn classify_fastmem_callback(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        is_write: bool,
    ) -> Option<FastmemAccessCause> {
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
    pub fn drain_and_close(&self) {
        self.admission.drain_and_close();
        if let Some(binding) = &self.fastmem {
            match binding.mirror.lock() {
                Ok(mut mirror) => {
                    let hp_bytes = binding.arena.host_page_size().get();
                    let active_pages = mirror.prot_table.clear_and_drain_active_pages();
                    if binding.arena.shares_physical_backing() {
                        let gran = binding.arena.view_granularity();
                        let mut active_granules = BTreeSet::new();
                        for host_page in active_pages {
                            if let Some(offset) = host_page.get().checked_mul(hp_bytes) {
                                active_granules.insert(offset.checked_div(gran).unwrap_or(0));
                            }
                        }
                        // One call per contiguous run: peeling a multi-GiB view granule by granule
                        // remaps and reprotects its whole remainder every time (quadratic).
                        for (first, count) in contiguous_runs(active_granules) {
                            let run_va = first.saturating_mul(gran);
                            let run_len = count.saturating_mul(gran);
                            if binding.arena.unmap_physical_range(run_va, run_len).is_ok() {
                                self.fastmem_protection_updates
                                    .fetch_add(count, Ordering::Relaxed);
                            } else {
                                self.fastmem_drain_failures
                                    .fetch_add(count, Ordering::Relaxed);
                            }
                        }
                        mirror.va_mappings.clear();
                        mirror.pa_to_vas.clear();
                    } else {
                        for host_page in active_pages {
                            if let Some(offset) = host_page.get().checked_mul(hp_bytes)
                                && binding.arena.uncommit_range(offset, hp_bytes).is_ok()
                            {
                                self.fastmem_protection_updates
                                    .fetch_add(1, Ordering::Relaxed);
                            } else {
                                self.fastmem_drain_failures.fetch_add(1, Ordering::Relaxed);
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

    fn bump_region_write_epochs(&self, paddr: GuestPAddr, len: ByteLen) {
        if len.get() == 0 || self.region_write_epochs.is_empty() {
            return;
        }
        let start = paddr.get();
        let end = start.saturating_add(len.get()).saturating_sub(1);
        let max_idx = self.region_write_epochs.len().saturating_sub(1);
        let start_region = usize::try_from(start >> REGION_WRITE_EPOCH_SHIFT).unwrap_or(usize::MAX);
        if start_region > max_idx {
            return;
        }
        let end_region = usize::try_from(end >> REGION_WRITE_EPOCH_SHIFT)
            .unwrap_or(max_idx)
            .min(max_idx);
        for idx in start_region..=end_region {
            if let Some(slot) = self.region_write_epochs.get(idx) {
                slot.fetch_add(1, Ordering::Release);
            }
        }
    }

    /// Validates under `SessionCoherenceGate` that every `(PageIndex, ContentEpoch)` in `stamps`
    /// still matches the current `PageLedger` epoch and has no active GPU producer (`Lote 3B`,
    /// `#381 [B1]`).
    #[must_use]
    pub fn validate_physical_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
        let Ok(state) = self.lock_gate() else {
            return false;
        };
        stamps.iter().all(|&(page, expected_epoch)| {
            state.ledger.page_snapshot(page).is_ok_and(|snap| {
                snap.content_epoch == expected_epoch
                    && !snap.has_any_producer()
                    && !snap.protection_state.is_producer_or_landing()
            })
        })
    }

    /// Returns a lock-free snapshot of all [`HostMemoryCounters`].
    #[must_use]
    pub fn counters(&self) -> HostMemoryCounters {
        HostMemoryCounters {
            shutdown_rejected_ops: self.shutdown_rejected_ops.load(Ordering::Relaxed),
            gate_poison_errors: self.gate_poison_errors.load(Ordering::Relaxed),
            land_first_retries: self.land_first_retries.load(Ordering::Relaxed),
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
        Ok(f(&mut state.ledger))
    }

    /// Drains all registered writer queues in deterministic [`WriterId`] order (`Back` consume).
    pub fn drain_write_log<F>(&self, f: F) -> Result<DrainStats, HostMemoryError>
    where
        F: FnMut(WriteLogEntry) -> ControlFlow<()>,
    {
        let mut state = self.lock_gate()?;
        Ok(state.write_log.drain_all_in_order(f))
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
                        staged.hp_bytes,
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
                self.device_memory.len().get(),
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
                        self.bump_region_write_epochs(paddr, copy_len);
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
        self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
        self.write_epoch.fetch_add(1, Ordering::Release);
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
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        if work_seq == WorkSeq::ZERO {
            return Err(PageLedgerError::InvalidWritePos.into());
        }
        let mut intervals: Vec<(u64, u64)> = Vec::new();
        let mut unique_pages: Vec<PageIndex> = Vec::new();
        for &(paddr, len) in ranges {
            if len.is_zero() {
                continue;
            }
            let _ = self.device_memory.validate_physical_range(paddr, len)?;
            let (start_page, end_page) = page_span_for_range(paddr, len)
                .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
            let start = paddr.get();
            let end = start.saturating_add(len.get());
            intervals.push((start, end));
            for page_idx in start_page..end_page {
                unique_pages.push(PageIndex::new(page_idx));
            }
        }
        if intervals.is_empty() {
            return Ok(());
        }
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
        unique_pages.sort_unstable();
        unique_pages.dedup();

        let mut state = self.lock_gate()?;
        let owner = ProducerOwner::Image(image_handle);
        for &(start, end) in &merged {
            let _ = state.ledger.mark_gpu_producer(
                owner,
                GuestPAddr::new(start),
                ByteLen::new(end.saturating_sub(start)),
                work_seq,
                fence_seq,
            )?;
        }
        if let Some(binding) = &self.fastmem {
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &unique_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
            )?;
        }
        for &(start, end) in &merged {
            self.bump_region_write_epochs(
                GuestPAddr::new(start),
                ByteLen::new(end.saturating_sub(start)),
            );
        }
        self.write_epoch.fetch_add(1, Ordering::Release);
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
        let mut cleared_pages: Vec<PageIndex> = Vec::new();

        for (paddr, byte_len, bytes) in validated {
            self.device_memory.write_physical(paddr, bytes)?;
            self.bump_region_write_epochs(paddr, byte_len);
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
                if let Some((start_page, end_page)) = page_span_for_range(ext.paddr, ext.len) {
                    for page_idx in start_page..end_page {
                        let token = ProducerArmToken {
                            page: PageIndex::new(page_idx),
                            owner,
                            arm_gen: ext.arm_gen,
                            write_pos: ext.write_pos,
                            fence_seq: ext.fence_seq,
                        };
                        if matches!(
                            state.ledger.disarm_gpu_producer_ranges_at(
                                token,
                                &[(ext.paddr, ext.len)],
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
            }
        }

        affected_pages.extend(cleared_pages);
        affected_pages.sort_unstable();
        affected_pages.dedup();
        if let Some(binding) = &self.fastmem {
            let reserved_pages = self.trapped_reservation_pages();
            sync_shared_fastmem_for_physical_pages(
                binding,
                &self.device_memory,
                &state.ledger,
                &reserved_pages,
                &affected_pages,
                &self.fastmem_vm_failures,
                &self.fastmem_protection_updates,
            )?;
        }
        self.write_epoch.fetch_add(1, Ordering::Release);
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

    fn lock_gate(&self) -> Result<std::sync::MutexGuard<'_, CoherenceState>, HostMemoryError> {
        self.gate.lock_state().inspect_err(|_| {
            self.gate_poison_errors.fetch_add(1, Ordering::Relaxed);
        })
    }

    fn consume_retry_budget(&self, retries: &mut u32) -> Result<(), CoherenceFaultKind> {
        if *retries >= self.max_land_revalidation_retries {
            self.max_revalidation_retries_exceeded
                .fetch_add(1, Ordering::Relaxed);
            return Err(CoherenceFaultKind::ReadbackFailed);
        }
        *retries = retries.saturating_add(1);
        Ok(())
    }
}

impl<T, L: ProducerLander> HostMemory<T, L> {
    fn wait_and_land_outside_gate(
        &self,
        req: LandRequest,
        retries: &mut u32,
    ) -> Result<(), HostMemoryError> {
        self.consume_retry_budget(retries)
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
        let Some(_admission) = self.admission.try_enter() else {
            self.shutdown_rejected_ops.fetch_add(1, Ordering::Relaxed);
            return Err(HostMemoryError::SessionClosing);
        };
        let mut unique_pages = Vec::new();
        let mut non_empty_spans = Vec::new();
        for &(paddr, len) in ranges {
            if len.is_zero() {
                continue;
            }
            let _ = self.device_memory.validate_physical_range(paddr, len)?;
            let (start_page, end_page) = page_span_for_range(paddr, len)
                .ok_or(HostMemoryError::PhysicalRangeOverflow { paddr, len })?;
            non_empty_spans.push((start_page, end_page));
            for page_idx in start_page..end_page {
                unique_pages.push(PageIndex::new(page_idx));
            }
        }
        if unique_pages.is_empty() {
            return Ok(Vec::new());
        }
        unique_pages.sort_unstable();
        unique_pages.dedup();

        let mut retries: u32 = 0;
        for _attempt in 0..=self.max_land_revalidation_retries {
            let mut state = self.lock_gate()?;
            let mut producer_req = None;
            for &(start_page, end_page) in &non_empty_spans {
                if let Some(req) = scan_write_producers(&state.ledger, start_page, end_page)? {
                    producer_req = Some(req);
                    break;
                }
            }
            if let Some(req) = producer_req {
                drop(state);
                self.wait_and_land_outside_gate(req, &mut retries)?;
                continue;
            }

            for &page in &unique_pages {
                let snap = state.ledger.page_snapshot(page)?;
                let page_paddr = GuestPAddr::new(page.get().saturating_mul(GUEST_PAGE_SIZE));
                let page_len = ByteLen::new(GUEST_PAGE_SIZE);
                match snap.protection_state {
                    PageProtectionState::Armed => {}
                    PageProtectionState::Quiet if snap.has_any_watch() => {
                        let _ = state.ledger.rearm_write_watch(page_paddr, page_len)?;
                    }
                    PageProtectionState::Untracked | PageProtectionState::Quiet => {
                        let raw_idx = u32::try_from(page.get()).map_err(|_| {
                            HostMemoryError::PhysicalRangeOverflow {
                                paddr: page_paddr,
                                len: page_len,
                            }
                        })?;
                        let handle = ImageHandle::from_raw_parts(raw_idx, u32::MAX).ok_or(
                            HostMemoryError::CoherenceFault(CoherenceFaultKind::LedgerError),
                        )?;
                        let _ = state.ledger.watch_write_ranges(
                            ResourceOwner::Image(handle),
                            &[(page_paddr, page_len)],
                        )?;
                    }
                    PageProtectionState::Volatile
                    | PageProtectionState::Producer
                    | PageProtectionState::Landing(_) => {
                        return Err(HostMemoryError::CoherenceFault(
                            CoherenceFaultKind::LedgerError,
                        ));
                    }
                }
                if state.ledger.page_snapshot(page)?.protection_state != PageProtectionState::Armed
                {
                    return Err(HostMemoryError::CoherenceFault(
                        CoherenceFaultKind::LedgerError,
                    ));
                }
            }

            if let Some(binding) = &self.fastmem {
                let reserved_pages = self.trapped_reservation_pages();
                sync_shared_fastmem_for_physical_pages(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    &unique_pages,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                )?;
            }

            let mut stamps = Vec::with_capacity(unique_pages.len());
            for &page in &unique_pages {
                let snap = state.ledger.page_snapshot(page)?;
                stamps.push((page, snap.content_epoch));
            }
            return Ok(stamps);
        }
        self.max_revalidation_retries_exceeded
            .fetch_add(1, Ordering::Relaxed);
        Err(HostMemoryError::CoherenceFault(
            CoherenceFaultKind::ReadbackFailed,
        ))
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

        let mut retries: u32 = 0;
        for _attempt in 0..=self.max_land_revalidation_retries {
            let mut state = self.lock_gate()?;
            if let Some(req) = scan_write_producers(&state.ledger, start_page, end_page)? {
                drop(state);
                self.wait_and_land_outside_gate(req, &mut retries)?;
                continue;
            }
            if !has_content_epoch_headroom(state.ledger.current_content_epoch(), 1) {
                return Err(HostMemoryError::CoherenceFault(
                    CoherenceFaultKind::LedgerError,
                ));
            }
            let queued = state.write_log.queue_len(writer).map_err(|err| match err {
                WriteLogError::UnknownWriter(w) => HostMemoryError::WriterNotRegistered(w),
                other => HostMemoryError::WriteLog(other),
            })?;
            if state.write_log_capacity_per_writer.saturating_sub(queued) < 1 {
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
                ..
            } = outcome
            else {
                return Err(HostMemoryError::CoherenceFault(
                    CoherenceFaultKind::LedgerError,
                ));
            };
            self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
            self.bump_region_write_epochs(paddr, len);
            self.write_epoch.fetch_add(1, Ordering::Release);
            state
                .write_log
                .push(writer, paddr, len, latest_content_epoch)?;
            return Ok(());
        }
        self.max_revalidation_retries_exceeded
            .fetch_add(1, Ordering::Relaxed);
        Err(HostMemoryError::CoherenceFault(
            CoherenceFaultKind::ReadbackFailed,
        ))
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

        let mut retries: u32 = 0;
        for _attempt in 0..=self.max_land_revalidation_retries {
            let mut state = self.lock_gate()?;
            if let Some(req) = scan_write_producers(&state.ledger, start_page, end_page)? {
                drop(state);
                self.wait_and_land_outside_gate(req, &mut retries)?;
                continue;
            }
            if !has_content_epoch_headroom(state.ledger.current_content_epoch(), 1) {
                return Err(HostMemoryError::CoherenceFault(
                    CoherenceFaultKind::LedgerError,
                ));
            }
            let queued = state.write_log.queue_len(writer).map_err(|err| match err {
                WriteLogError::UnknownWriter(w) => HostMemoryError::WriterNotRegistered(w),
                other => HostMemoryError::WriteLog(other),
            })?;
            if state.write_log_capacity_per_writer.saturating_sub(queued) < 1 {
                self.write_log_full_rejections
                    .fetch_add(1, Ordering::Relaxed);
                return Err(HostMemoryError::WriteLogFull { writer });
            }

            // Phase 2: indivisible commit under SessionCoherenceGate.
            self.device_memory.write_physical(paddr, src)?;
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
                ..
            } = outcome
            else {
                return Err(HostMemoryError::CoherenceFault(
                    CoherenceFaultKind::LedgerError,
                ));
            };
            self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
            self.bump_region_write_epochs(paddr, len);
            self.write_epoch.fetch_add(1, Ordering::Release);
            state
                .write_log
                .push(writer, paddr, len, latest_content_epoch)?;
            return Ok(());
        }
        self.max_revalidation_retries_exceeded
            .fetch_add(1, Ordering::Relaxed);
        Err(HostMemoryError::CoherenceFault(
            CoherenceFaultKind::ReadbackFailed,
        ))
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
        self.read_bytes_internal(addr, dst, true, false, None, segments)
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
        self.read_bytes_internal(addr, dst, false, true, None, segments)
    }

    pub(crate) fn read_exclusive_with_scratch(
        &self,
        core_id: u32,
        addr: GuestVAddr,
        dst: &mut [u8],
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<(), GuestAccessError> {
        let _ = validate_exclusive_access(addr, dst.len())?;
        self.read_bytes_internal(addr, dst, true, false, Some(core_id), segments)
    }

    fn read_bytes_internal(
        &self,
        addr: GuestVAddr,
        dst: &mut [u8],
        require_read: bool,
        require_execute: bool,
        mark_exclusive_core: Option<u32>,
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

        let mut retries: u32 = 0;
        let mut needs_shadow_verify = None;
        for _attempt in 0..=self.max_land_revalidation_retries {
            let state = self
                .lock_gate()
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            let epoch = self.translator.translate_range(addr, len, segments)?;
            self.validate_segments(addr, len, segments, require_read, false, require_execute)?;

            let (land_req, shadow_verify) =
                scan_read_producers(&state.ledger, state.read_trap_mode, segments)
                    .map_err(|kind| fault(addr, len, kind))?;
            if let Some(req) = land_req {
                drop(state);
                self.wait_and_land_outside_gate(req, &mut retries)
                    .map_err(|err| Self::map_land_err(addr, len, err))?;
                continue;
            }
            if self.translator.current_mapping_epoch() != epoch {
                drop(state);
                self.consume_retry_budget(&mut retries)
                    .map_err(|kind| fault(addr, len, kind))?;
                self.remap_revalidations.fetch_add(1, Ordering::Relaxed);
                continue;
            }

            let mut offset = 0_usize;
            for &seg in segments.iter() {
                let range = next_segment_range(&mut offset, seg, addr, len)?;
                let slice = dst
                    .get_mut(range)
                    .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                self.device_memory
                    .read_physical(seg.paddr, slice)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            }
            if let Some(core_id) = mark_exclusive_core {
                let first = segments
                    .first()
                    .ok_or_else(|| fault(addr, len, CoherenceFaultKind::Other))?;
                let Some(prev_page) = self
                    .exclusive_monitor
                    .mark_granule_returning_prev(core_id, first.paddr)
                else {
                    return Err(fault(addr, len, CoherenceFaultKind::Other));
                };
                if let Some(binding) = &self.fastmem
                    && binding.arena.shares_physical_backing()
                    && self.trap_reserved_pages
                {
                    let new_page = first.paddr.page_index();
                    let reserved_pages = self.trapped_reservation_pages();
                    let sync_pages_two = [new_page, prev_page.unwrap_or(new_page)];
                    let sync_slice: &[PageIndex] = if prev_page.is_some_and(|prev| prev != new_page)
                    {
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
                    )
                    .is_err()
                    {
                        let _ = self.exclusive_monitor.clear_core_returning_prev(core_id);
                        return Err(fault(addr, len, CoherenceFaultKind::Other));
                    }
                }
            }
            needs_shadow_verify = Some(shadow_verify);
            break;
        }
        let Some(needs_shadow_verify) = needs_shadow_verify else {
            self.max_revalidation_retries_exceeded
                .fetch_add(1, Ordering::Relaxed);
            return Err(fault(addr, len, CoherenceFaultKind::ReadbackFailed));
        };

        if needs_shadow_verify {
            self.verify_shadow_segments(addr, len, segments, dst)?;
        }
        Ok(())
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

    fn prepare_write_phase1<'a>(
        &'a self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        require_write_perm: bool,
        segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<std::sync::MutexGuard<'a, CoherenceState>, GuestAccessError> {
        let mut retries: u32 = 0;
        for _attempt in 0..=self.max_land_revalidation_retries {
            let state = self
                .lock_gate()
                .map_err(|_| fault(addr, len, CoherenceFaultKind::Other))?;
            let epoch = self.translator.translate_range(addr, len, segments)?;
            self.validate_segments(addr, len, segments, false, require_write_perm, false)?;

            let mut land_req = None;
            for seg in segments.iter() {
                let Some((start_page, end_page)) = page_span_for_range(seg.paddr, seg.len) else {
                    return Err(fault(addr, len, CoherenceFaultKind::Other));
                };
                if let Some(req) = scan_write_producers(&state.ledger, start_page, end_page)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?
                {
                    land_req = Some(req);
                    break;
                }
            }
            if let Some(req) = land_req {
                drop(state);
                self.wait_and_land_outside_gate(req, &mut retries)
                    .map_err(|err| Self::map_land_err(addr, len, err))?;
                continue;
            }

            let seg_count = segments.len();
            let seg_count_u64 = u64::try_from(seg_count)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
            if !has_content_epoch_headroom(state.ledger.current_content_epoch(), seg_count_u64) {
                return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
            }
            let queued = state.write_log.queue_len(writer).map_err(|err| match err {
                WriteLogError::UnknownWriter(_) => {
                    fault(addr, len, CoherenceFaultKind::UnknownWriter)
                }
                _ => fault(addr, len, CoherenceFaultKind::Other),
            })?;
            if state.write_log_capacity_per_writer.saturating_sub(queued) < seg_count {
                self.write_log_full_rejections
                    .fetch_add(1, Ordering::Relaxed);
                return Err(fault(addr, len, CoherenceFaultKind::WriteLogFull));
            }
            if self.translator.current_mapping_epoch() != epoch {
                drop(state);
                self.consume_retry_budget(&mut retries)
                    .map_err(|kind| fault(addr, len, kind))?;
                self.remap_revalidations.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            for &seg in segments.iter() {
                prevalidate_ledger_range(&state.ledger, seg.paddr, seg.len)
                    .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
            }
            return Ok(state);
        }
        self.max_revalidation_retries_exceeded
            .fetch_add(1, Ordering::Relaxed);
        Err(fault(addr, len, CoherenceFaultKind::ReadbackFailed))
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
        let mut state =
            self.prepare_write_phase1(addr, len, writer, require_write_perm, segments)?;
        self.commit_write_segments(&mut state, addr, len, writer, payload, write_kind, segments)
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
            if !protection_batch.is_empty()
                && let Some(binding) = &self.fastmem
            {
                let reserved_pages = self.trapped_reservation_pages();
                sync_shared_fastmem_for_physical_range(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    seg.paddr,
                    seg.len,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                );
            }
            self.sync_cleared_exclusive_pages(&state.ledger, &cleared_pages);
            self.bump_region_write_epochs(seg.paddr, seg.len);
            self.write_epoch.fetch_add(1, Ordering::Release);
            state
                .write_log
                .push(writer, seg.paddr, seg.len, latest_content_epoch)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::WriteLogFull))?;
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

        let mut state = self.prepare_write_phase1(addr, len, writer, true, segments)?;
        let (committed, cleared_pages) =
            self.exclusive_monitor
                .commit_segments_with_lock(core_id, segments, || {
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
                })?;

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
            if !protection_batch.is_empty()
                && let Some(binding) = &self.fastmem
            {
                let reserved_pages = self.trapped_reservation_pages();
                sync_shared_fastmem_for_physical_range(
                    binding,
                    &self.device_memory,
                    &state.ledger,
                    &reserved_pages,
                    seg.paddr,
                    seg.len,
                    &self.fastmem_vm_failures,
                    &self.fastmem_protection_updates,
                );
            }
            self.bump_region_write_epochs(seg.paddr, seg.len);
            self.write_epoch.fetch_add(1, Ordering::Release);
            state
                .write_log
                .push(writer, seg.paddr, seg.len, latest_content_epoch)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::WriteLogFull))?;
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
        self.slot
            .as_ref()
            .map_or(0, |s| s.segment_scratch.capacity())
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
}

impl<T: GuestAddressTranslator, L: ProducerLander> GuestMemoryAccess
    for HostMemoryAccessGuard<'_, T, L>
{
    fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        let mut slot = self.slot.take().unwrap_or_default();
        let res = self
            .host
            .read_bytes_with_scratch(addr, dst, &mut slot.segment_scratch);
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
    use viberden_types::{ByteLen, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr};

    #[test]
    fn contiguous_runs_groups_adjacent_indices_and_splits_on_gaps() {
        assert_eq!(super::contiguous_runs(BTreeSet::new()), vec![]);
        assert_eq!(
            super::contiguous_runs(BTreeSet::from([0, 1, 2, 5, 7, 8])),
            vec![(0, 3), (5, 1), (7, 2)]
        );
    }

    #[test]
    fn drain_and_close_unmaps_contiguous_runs_with_gaps_and_updates_counters() {
        let hp = probe_host_page_size().unwrap();
        let alloc_gran = probe_allocation_granularity().unwrap().max(hp.get());
        let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(2));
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
    fn va_page_set_single_and_aliased_insert_remove_transitions() {
        let p0 = PageIndex::new(10);
        let p1 = PageIndex::new(20);
        let p2 = PageIndex::new(30);

        let mut set = super::VaPageSet::One(p0);
        assert!(!set.is_empty());
        let mut out = Vec::new();
        set.extend_into(&mut out);
        assert_eq!(out, vec![p0]);

        // Duplicate insert stays One
        set.insert(p0);
        assert!(matches!(set, super::VaPageSet::One(p) if p == p0));

        // Removing absent page from One is a no-op
        assert!(!set.remove(p1));
        assert!(!set.is_empty());

        // One -> Many
        set.insert(p1);
        set.insert(p2);
        assert!(matches!(set, super::VaPageSet::Many(_)));
        out.clear();
        set.extend_into(&mut out);
        assert_eq!(out, vec![p0, p1, p2]);

        // Remove middle -> still Many; remove second -> collapses to One(p0)
        assert!(set.remove(p1));
        assert!(matches!(set, super::VaPageSet::Many(_)));
        assert!(set.remove(p2));
        assert!(matches!(set, super::VaPageSet::One(p) if p == p0));
        assert!(!set.is_empty());

        // Remove sole entry -> empty
        assert!(set.remove(p0));
        assert!(set.is_empty());
        out.clear();
        set.extend_into(&mut out);
        assert_eq!(out, []);
    }

    #[test]
    fn apply_fastmem_va_updates_rollback_restores_prot_table_on_mid_batch_failure() {
        let hp = probe_host_page_size().unwrap();
        let hp_bytes = hp.get();
        let arena = Arc::new(FastmemArena::new(20).unwrap());
        let binding = super::FastmemBinding {
            arena: Arc::clone(&arena),
            mirror: Mutex::new(super::FastmemMirrorState {
                prot_table: HostPageProtectionTable::new(hp),
                va_mappings: BTreeMap::new(),
                pa_to_vas: BTreeMap::new(),
            }),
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
}
