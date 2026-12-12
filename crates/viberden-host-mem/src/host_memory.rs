//! Session-owned [`HostMemory`] and SPSC [`HostMemoryAccessGuard`] (`[B1]`–`[B4]`, `[B9]`).

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::fmt;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use viberden_memory_model::{
    CoherenceFaultKind, CpuReadAction, CpuReadDecisionInput, CpuSubrangeWrite, CpuWriteAction,
    CpuWriteDecisionInput, CpuWriteLogBank, CpuWriteOutcome, DrainStats, EmulatorWriteKind,
    GuestAccessError, GuestMemoryAccess, GuestPod, GuestPtr, KernelZeroKind, PageLedger,
    PageLedgerError, ReadTrapMode, ReadbackError, ReadbackLandingResult, ReadbackTicket,
    WriteLogEntry, WriteLogError, complete_readback_landing_with, decide_cpu_read,
    decide_cpu_write,
};
use viberden_types::{
    ByteLen, ContentEpoch, FrameId, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr,
    GuestVAddr, MappingEpoch, PageIndex, WriterId,
};

use crate::admission::{AdmissionGate, AdmissionState};
use crate::coherence::{
    CoherenceState, GuestAddressTranslator, GuestMappedSegment, HostMemoryConfig,
    HostMemoryCounters, LandOutcome, LandRequest, ProducerLander, SessionCoherenceGate,
    VaProtectionUpdate,
};
use crate::device_memory::DeviceMemory;
use crate::error::HostMemoryError;
use crate::exclusive::PhysicalExclusiveMonitor;
use crate::fastmem::{FastmemArena, HostPageProtectionTable};
use crate::os_vm::VmProtect;
use crate::scratch::{ProducerScratchPool, ProducerScratchSlot};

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

struct FastmemBinding {
    arena: Arc<FastmemArena>,
    /// Leaf lock (`3c`) ordered strictly after `SessionCoherenceGate` (`2`) and translator (`3a`),
    /// and strictly before `FastmemArena::committed_pages`.
    prot_table: Mutex<HostPageProtectionTable>,
    /// Latched to `true` if an OS VM rollback fails so subsequent updates fail closed (`[B2]`, `[D29]`).
    faulted: AtomicBool,
}

struct StagedFastmemCommit<'a> {
    binding: &'a FastmemBinding,
    prot_table: MutexGuard<'a, HostPageProtectionTable>,
    staged_prot_table: HostPageProtectionTable,
    undo_log: Vec<(u64, VmProtect, VmProtect)>,
    hp_bytes: u64,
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

fn apply_fastmem_va_updates<'a>(
    binding: &'a FastmemBinding,
    va_updates: &[VaProtectionUpdate],
    vm_failures: &AtomicU64,
    rollback_failures: &AtomicU64,
) -> Result<StagedFastmemCommit<'a>, HostMemoryError> {
    if binding.faulted.load(Ordering::Acquire) {
        return Err(HostMemoryError::FastmemMirrorFaulted);
    }
    let prot_table = binding
        .prot_table
        .lock()
        .map_err(|_| HostMemoryError::GatePoisoned)?;
    let mut staged_prot_table = prot_table.clone();
    let mut undo_log: Vec<(u64, VmProtect, VmProtect)> = Vec::new();
    let hp_bytes = binding.arena.host_page_size().get();
    for update in va_updates {
        let start_page = update.va_start.get() / GUEST_PAGE_SIZE;
        let page_count = update.len.get() / GUEST_PAGE_SIZE;
        for idx in 0..page_count {
            let guest_page = PageIndex::new(start_page.saturating_add(idx));
            let transition = match update.perms {
                Some(perms) => staged_prot_table.set_subpage_perms(guest_page, perms),
                None => staged_prot_table.unmap_subpage(guest_page),
            };
            if let Some(transition) = transition {
                let Some(offset) = transition.host_page_index.get().checked_mul(hp_bytes) else {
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
        prot_table,
        staged_prot_table,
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
                prot_table: Mutex::new(prot_table),
                faulted: AtomicBool::new(false),
            }),
        )
    }

    fn build(
        device_memory: DeviceMemory,
        config: HostMemoryConfig,
        translator: T,
        lander: L,
        fastmem: Option<FastmemBinding>,
    ) -> Result<Self, HostMemoryError> {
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
        })
    }

    /// Returns the attached active fastmem [`FastmemArena`] only when it shares physical DRAM
    /// backing with [`DeviceMemory`] (`[B6]`). Returns `None` when unattached or in
    /// protection-mirror-only mode.
    #[must_use]
    pub const fn fastmem_arena(&self) -> Option<&Arc<FastmemArena>> {
        None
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
            match binding.prot_table.lock() {
                Ok(mut prot_table) => {
                    let hp_bytes = binding.arena.host_page_size().get();
                    let active_pages = prot_table.clear_and_drain_active_pages();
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
                if let Some(staged) = staged_fastmem {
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
        if let Some(mut staged) = staged_fastmem {
            let applied = u64::try_from(staged.undo_log.len()).unwrap_or(u64::MAX);
            *staged.prot_table = staged.staged_prot_table;
            drop(staged.prot_table);
            self.fastmem_protection_updates
                .fetch_add(applied, Ordering::Relaxed);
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
                        self.exclusive_monitor
                            .invalidate_physical_range(paddr, copy_len);
                    }
                }
                Ok(())
            },
        )?;
        Ok(result)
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
            self.exclusive_monitor.invalidate_physical_range(paddr, len);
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
            self.exclusive_monitor.invalidate_physical_range(paddr, len);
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
                if !self.exclusive_monitor.mark_granule(core_id, first.paddr) {
                    return Err(fault(addr, len, CoherenceFaultKind::Other));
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
                }
            }
            self.exclusive_monitor
                .invalidate_physical_range(seg.paddr, seg.len);
            let outcome = state
                .ledger
                .record_guest_ram_write(seg.paddr, seg.len, write_kind, frame_id)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::LedgerError))?;
            let CpuWriteOutcome::Applied {
                latest_content_epoch,
                ..
            } = outcome
            else {
                return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
            };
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
        let committed =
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
                ..
            } = outcome
            else {
                return Err(fault(addr, len, CoherenceFaultKind::LedgerError));
            };
            state
                .write_log
                .push(writer, seg.paddr, seg.len, latest_content_epoch)
                .map_err(|_| fault(addr, len, CoherenceFaultKind::WriteLogFull))?;
        }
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

    pub(crate) const fn host(&self) -> &'a HostMemory<T, L> {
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
