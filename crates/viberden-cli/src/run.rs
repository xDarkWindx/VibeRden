//! Layer 3 `viberden-cli run` execution engine: `interp`, `dynarmic`, and single-kernel dual-CPU
//! `verify-base` (`docs/tasks/fase1-r2-runner-cli.md` §5.3, `#47 [B4]/[B5]`, `#48 [B2]/[B3]`).
//!
//! Glues pure Layer 1 (`viberden-hos`, `viberden-cpu-interp`, `viberden-cpu-oracle`,
//! `viberden-hw-spec`, `viberden-policy`) with Layer 2 (`viberden-host-mem`, optional
//! `viberden-cpu-dynarmic`) while keeping `#![forbid(unsafe_code)]` in the CLI binary.

#[cfg(any(test, feature = "dynarmic"))]
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{RwLock, RwLockWriteGuard};

use viberden_cpu_interp::InterpA64;
use viberden_cpu_oracle::DEFAULT_NOT_COMPARED;
#[cfg(any(test, feature = "dynarmic"))]
use viberden_cpu_oracle::{ComparePolicy, DivergenceReport, StateMismatch};
use viberden_hos::homebrew::{
    DEFAULT_ARGV, HomebrewBootConfig, HomebrewBootPlan, compute_required_code_region_size,
    exit_trampoline_bytes, plan_homebrew_boot,
};
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::ipc::IpcBridge;
use viberden_hos::ipc::{IpcRouter, ServiceGapKind, ServiceRegistry};
use viberden_hos::kernel_objects::DEFAULT_MAX_KERNEL_OBJECTS;
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::kernel_objects::{KObject, ThreadState};
use viberden_hos::loader::{LoaderError, NroImage, load_nro_into_page_table, plan_nro_load};
use viberden_hos::memory_types::{AddressSpaceKind, MemoryPermission, MemoryState, RegionBounds};
use viberden_hos::page_table::{
    DEFAULT_MAX_VM_REGIONS, PageTableConfig, PageTableError, ZeroedPhysicalReceipt,
};
use viberden_hos::published_table::{
    MappingChangeBatch, PublishedPageTable, VaMappingUpdate, VaTranslation,
};
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::result::ResultCode;
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::runner::{DEFAULT_QUANTUM_TICKS, PendingSvcWriteback, ThreadExecState};
use viberden_hos::runner::{
    GuestMachine, GuestRunnerEnv, IcacheDrain, MappingPublisher, RunReport, RunnerConfig,
    RunnerError, StopReason,
};
use viberden_hos::scheduler::ThreadCreateParams;
use viberden_hos::services::hid::HID_SHARED_MEMORY_SIZE;
use viberden_hos::services::sd_fs::{MemorySdFs, VirtualSdFs};
use viberden_hos::services::time::TIME_SHARED_MEMORY_SIZE;
use viberden_hos::services::{ServiceSet, register_default_services};
use viberden_hos::svc::{KernelConfig, KernelState, SvcPayload, SvcRequest};
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::svc_abi::{SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc};
use viberden_host_mem::{
    GuestAddressTranslator, GuestMappedSegment, GuestPagePerms, HostCpuMemoryAdapter, HostMemory,
    HostMemoryAccessGuard, HostMemoryConfig, HostMemoryError, NoopProducerLander, PendingIcacheOp,
    probe_host_page_size,
};
use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_memory_model::{
    CoherenceFaultKind, GuestAccessError, GuestMemoryAccess, KernelZeroKind, MappingEpochClock,
    PageRewatchConfig, ReadTrapMode,
};
use viberden_policy::{PolicyProblem, PolicySet};
use viberden_types::{
    ByteLen, CpuCore, CpuEnv, CpuMemoryFault, DataCacheOp, GUEST_PAGE_MASK, GuestPAddr, GuestVAddr,
    InstructionCacheOp, KernelObjectHandle, MappingEpoch, Platform, TitleId, WriterId,
};
#[cfg(any(test, feature = "dynarmic"))]
use viberden_types::{CpuContext, HaltReason, InterruptMask};

#[cfg(feature = "dynarmic")]
use viberden_cpu_dynarmic::{
    CoreExecutionMode, DynarmicA64, DynarmicImageKind, ExclusiveMonitor,
    VIBERDEN_DYNARMIC_ABI_VERSION, ViberdenCpuConfig, base_library_path, process_image_registry,
};

use crate::args::{CpuBackend, RunArgs};
use crate::host_sd_fs::HostSdFs;
use crate::replay::format_build_info_line;

/// Maximum `.nro` file size accepted by `viberden-cli run` (`256 MiB`).
const MAX_NRO_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Default physical guest DRAM pool allocated for Phase 1 homebrew execution (`64 MiB`).
const DEFAULT_CLI_DRAM_BYTES: u64 = 64 * 1024 * 1024;
/// Per-writer FIFO capacity in `CpuWriteLogBank` (sufficient for a full 10k-tick quantum).
const WRITE_LOG_CAPACITY_PER_WRITER: usize = 65_536;
/// Maximum concurrent writers registered in `HostMemory` (`CpuCore(0)` + `HleService(0)`).
const WRITE_LOG_MAX_WRITERS: usize = 4;
/// Default `sm:` named port session limit.
const SM_MAX_SESSIONS: u32 = 64;
/// Main thread default priority (`44`, matching standard Horizon homebrew).
const MAIN_THREAD_PRIORITY: u8 = 44;
/// Default JIT code cache size for `dynarmic-base` (`32 MiB`).
#[cfg(feature = "dynarmic")]
const DYNARMIC_CODE_CACHE_BYTES: u32 = 32 * 1024 * 1024;
/// `CONFIG_FLAG_HOOK_DATA_CACHE_OPS` bit (`1 << 1`).
#[cfg(feature = "dynarmic")]
const DYNARMIC_FLAG_HOOK_DC_OPS: u32 = viberden_cpu_dynarmic::abi::CONFIG_FLAG_HOOK_DATA_CACHE_OPS;
/// `CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD` bit (`1 << 7`).
#[cfg(feature = "dynarmic")]
const DYNARMIC_FLAG_REGALLOC_GUARD: u32 =
    viberden_cpu_dynarmic::abi::CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD;

type CliHostMemory = HostMemory<PublishedTranslator, NoopProducerLander>;

/// Leaf `RwLock<PublishedPageTable>` translator implementing [`GuestAddressTranslator`]
/// (strict lock rank `3a`, never acquires `KernelLock` or `SessionCoherenceGate`).
#[derive(Debug)]
struct PublishedTranslator {
    table: RwLock<PublishedPageTable>,
}

impl PublishedTranslator {
    fn new(initial_epoch: MappingEpoch) -> Self {
        Self {
            table: RwLock::new(PublishedPageTable::new(initial_epoch)),
        }
    }

    fn prepare_batch(
        &self,
        batch: &MappingChangeBatch,
    ) -> Result<RwLockWriteGuard<'_, PublishedPageTable>, HostMemoryError> {
        let guard = self
            .table
            .write()
            .map_err(|_| HostMemoryError::GatePoisoned)?;
        let current = guard.current_epoch();
        if batch.new_epoch < current || (batch.new_epoch == current && !batch.va_updates.is_empty())
        {
            return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
        }
        for &update in &batch.va_updates {
            match update {
                VaMappingUpdate::Unmap { va_start, len } => {
                    if !len.is_zero() && va_start.checked_add(len).is_none() {
                        return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
                    }
                }
                VaMappingUpdate::Map {
                    va_start,
                    len,
                    paddr,
                    ..
                } => {
                    if !len.is_zero()
                        && (va_start.checked_add(len).is_none() || paddr.checked_add(len).is_none())
                    {
                        return Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other));
                    }
                }
            }
        }
        Ok(guard)
    }

    #[cfg(any(test, feature = "dynarmic"))]
    fn find_va_for_paddr(&self, paddr: GuestPAddr) -> Option<GuestVAddr> {
        let guard = self.table.read().ok()?;
        let target = paddr.get();
        for run in guard.runs() {
            let start = run.paddr.get();
            let end = start.saturating_add(run.len.get());
            if target >= start && target < end {
                let offset = target.saturating_sub(start);
                return run.va_start.checked_add(ByteLen::new(offset));
            }
        }
        None
    }
}

const fn memory_perm_to_guest_perms(perm: MemoryPermission) -> GuestPagePerms {
    GuestPagePerms {
        read: perm.contains(MemoryPermission::READ),
        write: perm.contains(MemoryPermission::WRITE),
        execute: perm.contains(MemoryPermission::EXECUTE),
    }
}

impl GuestAddressTranslator for PublishedTranslator {
    fn current_mapping_epoch(&self) -> MappingEpoch {
        self.table
            .read()
            .map_or(MappingEpoch::ZERO, |t| t.current_epoch())
    }

    fn translate_range(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        out_segments: &mut Vec<GuestMappedSegment>,
    ) -> Result<MappingEpoch, GuestAccessError> {
        out_segments.clear();
        let guard = self
            .table
            .read()
            .map_err(|_| GuestAccessError::CoherenceFault {
                addr,
                len,
                kind: CoherenceFaultKind::Other,
            })?;
        let mut translated: Vec<VaTranslation> = Vec::new();
        let epoch = guard
            .translate_range(addr, len, &mut translated)
            .map_err(|err| match err {
                PageTableError::AddressOverflow { addr: a, len: l } => {
                    GuestAccessError::AddressOverflow { addr: a, len: l }
                }
                PageTableError::Unmapped { addr: u } => GuestAccessError::Unmapped { addr: u, len },
                _ => GuestAccessError::CoherenceFault {
                    addr,
                    len,
                    kind: CoherenceFaultKind::Other,
                },
            })?;
        for seg in translated {
            out_segments.push(GuestMappedSegment {
                paddr: seg.paddr,
                len: seg.len,
                perms: memory_perm_to_guest_perms(seg.permission),
            });
        }
        Ok(epoch)
    }
}

/// Deterministic page-aligned bump allocator over `[0, limit)` physical guest DRAM.
#[derive(Debug, Clone, Copy)]
struct PhysicalAllocator {
    next: u64,
    limit: u64,
}

impl PhysicalAllocator {
    const fn new(limit: u64) -> Self {
        Self { next: 0, limit }
    }

    fn alloc(&mut self, len: ByteLen) -> Option<GuestPAddr> {
        if len.is_zero() {
            return None;
        }
        let aligned_start = self
            .next
            .checked_add(GUEST_PAGE_MASK)
            .map(|v| v & !GUEST_PAGE_MASK)?;
        let aligned_len = len
            .get()
            .checked_add(GUEST_PAGE_MASK)
            .map(|v| v & !GUEST_PAGE_MASK)?;
        let end = aligned_start.checked_add(aligned_len)?;
        if end > self.limit {
            return None;
        }
        self.next = end;
        Some(GuestPAddr::new(aligned_start))
    }
}

/// Single-host [`MappingPublisher`] backed by [`HostMemory`] and [`PhysicalAllocator`].
struct HostMappingPublisher<'a> {
    host: &'a CliHostMemory,
    phys_alloc: PhysicalAllocator,
}

impl<'a> HostMappingPublisher<'a> {
    fn new(host: &'a CliHostMemory) -> Self {
        Self {
            host,
            phys_alloc: PhysicalAllocator::new(host.device_memory().len().get()),
        }
    }
}

fn publish_batch_to_host(
    host: &CliHostMemory,
    batch: &MappingChangeBatch,
) -> Result<(), RunnerError> {
    host.apply_mapping_change(
        &batch.physical_stamps,
        batch.new_epoch,
        |tr| tr.prepare_batch(batch),
        |_tr, mut guard| {
            let _ = guard.apply_batch(batch);
        },
    )
    .map_err(|err| RunnerError::MappingPublish(err.to_string()))
}

impl MappingPublisher for HostMappingPublisher<'_> {
    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), RunnerError> {
        publish_batch_to_host(self.host, batch)
    }

    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
        self.phys_alloc.alloc(len)
    }

    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, RunnerError> {
        self.host
            .kernel_zero_physical_range(paddr, len, WriterId::HleService(0), kind)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))?;
        Ok(ZeroedPhysicalReceipt { paddr, len, kind })
    }

    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), RunnerError> {
        self.host
            .write_physical_bytes(paddr, src, writer)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))
    }
}

/// Layer 1 + Layer 2 execution environment binding two distinct SPSC guards on one [`HostMemory`]:
/// `WriterId::CpuCore(0)` for guest CPU accesses and `WriterId::HleService(0)` for all kernel/SVC/
/// IPC/mutex/time-shmem accesses (`#47 [B4]`, `#48 [B2]`).
struct HostRunnerEnv<'a> {
    host: &'a CliHostMemory,
    cpu: HostCpuMemoryAdapter<'a, PublishedTranslator, NoopProducerLander>,
    hle: HostMemoryAccessGuard<'a, PublishedTranslator, NoopProducerLander>,
    icache_scratch: Vec<PendingIcacheOp>,
}

impl<'a> HostRunnerEnv<'a> {
    fn new(host: &'a CliHostMemory, cntfrq_el0: u32) -> Result<Self, HostMemoryError> {
        let cpu = HostCpuMemoryAdapter::new(host, 0, 0, cntfrq_el0)?;
        let hle = host.open_producer_view(WriterId::HleService(0))?;
        Ok(Self {
            host,
            cpu,
            hle,
            icache_scratch: Vec::new(),
        })
    }
}

fn convert_icache_ops(full_clear: bool, ops: &[PendingIcacheOp]) -> IcacheDrain {
    if full_clear {
        return IcacheDrain::ClearAll;
    }
    if ops.is_empty() {
        return IcacheDrain::None;
    }
    let mut ranges = Vec::with_capacity(ops.len());
    for &op in ops {
        match op {
            PendingIcacheOp::Range { start, len } => ranges.push((start, len)),
            PendingIcacheOp::InvalidateAll => return IcacheDrain::ClearAll,
        }
    }
    IcacheDrain::Ranges(ranges)
}

impl CpuEnv for HostRunnerEnv<'_> {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        self.cpu.read_code(addr)
    }
    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        self.cpu.read_u8(addr)
    }
    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        self.cpu.read_u16(addr)
    }
    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        self.cpu.read_u32(addr)
    }
    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        self.cpu.read_u64(addr)
    }
    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        self.cpu.read_u128(addr)
    }
    fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
        self.cpu.write_u8(addr, value)
    }
    fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
        self.cpu.write_u16(addr, value)
    }
    fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
        self.cpu.write_u32(addr, value)
    }
    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
        self.cpu.write_u64(addr, value)
    }
    fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
        self.cpu.write_u128(addr, value)
    }
    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        self.cpu.read_exclusive_u8(addr)
    }
    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        self.cpu.read_exclusive_u16(addr)
    }
    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        self.cpu.read_exclusive_u32(addr)
    }
    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        self.cpu.read_exclusive_u64(addr)
    }
    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        self.cpu.read_exclusive_u128(addr)
    }
    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        value: u8,
        expected: u8,
    ) -> Result<bool, CpuMemoryFault> {
        self.cpu.write_exclusive_u8(addr, value, expected)
    }
    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        value: u16,
        expected: u16,
    ) -> Result<bool, CpuMemoryFault> {
        self.cpu.write_exclusive_u16(addr, value, expected)
    }
    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        value: u32,
        expected: u32,
    ) -> Result<bool, CpuMemoryFault> {
        self.cpu.write_exclusive_u32(addr, value, expected)
    }
    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        value: u64,
        expected: u64,
    ) -> Result<bool, CpuMemoryFault> {
        self.cpu.write_exclusive_u64(addr, value, expected)
    }
    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        value: u128,
        expected: u128,
    ) -> Result<bool, CpuMemoryFault> {
        self.cpu.write_exclusive_u128(addr, value, expected)
    }
    fn clear_exclusive(&mut self) {
        self.cpu.clear_exclusive();
    }
    fn data_cache_op(&mut self, op: DataCacheOp, addr: GuestVAddr) -> Result<(), CpuMemoryFault> {
        self.cpu.data_cache_op(op, addr)
    }
    fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
        self.cpu.instruction_cache_op(op, addr);
    }
    fn add_ticks(&mut self, ticks: u64) {
        self.cpu.add_ticks(ticks);
    }
    fn ticks_remaining(&self) -> u64 {
        self.cpu.ticks_remaining()
    }
    fn cntpct_el0(&self) -> u64 {
        self.cpu.cntpct_el0()
    }
    fn cntfrq_el0(&self) -> u32 {
        self.cpu.cntfrq_el0()
    }
}

impl GuestRunnerEnv for HostRunnerEnv<'_> {
    fn hle_memory(&mut self) -> &mut dyn GuestMemoryAccess {
        &mut self.hle
    }

    fn set_ticks_remaining(&mut self, ticks: u64) {
        self.cpu.set_ticks_remaining(ticks);
    }

    fn set_cntpct_el0(&mut self, cntpct: u64) {
        self.cpu.set_cntpct_el0(cntpct);
    }

    fn drain_icache_invalidation(&mut self) -> IcacheDrain {
        // Drain accumulated write-log entries between quanta so long runs never saturate the
        // per-writer FIFO in `HostMemory`.
        let _ = self.host.drain_write_log(|_| ControlFlow::Continue(()));
        let full_clear = self.cpu.drain_icache_ops(&mut self.icache_scratch);
        convert_icache_ops(full_clear, &self.icache_scratch)
    }
}

/// Allocates a [`CliHostMemory`] and registers both `WriterId::CpuCore(0)` and
/// `WriterId::HleService(0)`.
fn create_host_memory(dram_bytes: u64) -> Result<CliHostMemory, String> {
    let host_page_size =
        probe_host_page_size().map_err(|err| format!("failed to probe host page size: {err}"))?;
    let config = HostMemoryConfig {
        dram_bytes: ByteLen::new(dram_bytes),
        host_page_size,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: WRITE_LOG_MAX_WRITERS,
        write_log_capacity_per_writer: WRITE_LOG_CAPACITY_PER_WRITER,
        max_land_revalidation_retries: 8,
    };
    let host = HostMemory::new(
        config,
        PublishedTranslator::new(MappingEpoch::ZERO),
        NoopProducerLander,
    )
    .map_err(|err| format!("failed to initialize HostMemory: {err}"))?;
    host.register_writer(WriterId::CpuCore(0))
        .map_err(|err| format!("failed to register CpuCore(0) writer: {err}"))?;
    host.register_writer(WriterId::HleService(0))
        .map_err(|err| format!("failed to register HleService(0) writer: {err}"))?;
    Ok(host)
}

/// Cleanly drains pending writes, unregisters both writers, and closes `HostMemory` admission.
fn teardown_host_memory(host: &CliHostMemory) -> Result<(), String> {
    let _ = host
        .drain_write_log(|_| ControlFlow::Continue(()))
        .map_err(|err| format!("failed to drain HostMemory write log on teardown: {err}"))?;
    host.unregister_writer(WriterId::CpuCore(0))
        .map_err(|err| format!("failed to unregister CpuCore(0) writer: {err}"))?;
    host.unregister_writer(WriterId::HleService(0))
        .map_err(|err| format!("failed to unregister HleService(0) writer: {err}"))?;
    host.begin_shutdown();
    host.drain_and_close();
    Ok(())
}

/// Bootstrapped kernel, IPC router, main thread, and `HomebrewBootPlan` ready for execution.
struct BootedGuest {
    kernel: KernelState,
    ipc: IpcRouter,
    main_thread: KernelObjectHandle,
    plan: HomebrewBootPlan,
    time_shmem_paddr: GuestPAddr,
    time_shmem_image: [u8; TIME_SHARED_MEMORY_SIZE],
}

fn map_fresh_region<P: MappingPublisher>(
    kernel: &mut KernelState,
    publisher: &mut P,
    va: GuestVAddr,
    len: ByteLen,
    state: MemoryState,
    perm: MemoryPermission,
    initial_bytes: Option<&[u8]>,
) -> Result<(), String> {
    let paddr = publisher
        .alloc_physical(len)
        .ok_or_else(|| format!("out of physical DRAM allocating {len} for {state:?} at {va}"))?;
    let reservation = kernel
        .page_table_mut()
        .reserve_fresh_pages(
            va,
            paddr,
            len,
            state,
            perm,
            KernelZeroKind::FreshAllocationZero,
        )
        .map_err(|err| format!("reserve_fresh_pages({state:?}, {va}) failed: {err}"))?;
    let receipt = match publisher.zero_physical(paddr, len, KernelZeroKind::FreshAllocationZero) {
        Ok(r) => r,
        Err(err) => {
            let _ = kernel.page_table_mut().abort_fresh_pages(reservation);
            return Err(format!("zero_physical({state:?}, {paddr}) failed: {err}"));
        }
    };
    if let Some(bytes) = initial_bytes
        && !bytes.is_empty()
        && let Err(err) = publisher.write_physical(paddr, bytes, WriterId::HleService(0))
    {
        let _ = kernel.page_table_mut().abort_fresh_pages(reservation);
        return Err(format!("write_physical({state:?}, {paddr}) failed: {err}"));
    }
    let batch = kernel
        .page_table_mut()
        .commit_fresh_pages(reservation, receipt)
        .map_err(|(res, err)| {
            let _ = kernel.page_table_mut().abort_fresh_pages(res);
            format!("commit_fresh_pages({state:?}, {va}) failed: {err}")
        })?;
    kernel
        .published_page_table_mut()
        .apply_batch(&batch)
        .map_err(|err| format!("kernel published_page_table apply_batch failed: {err}"))?;
    publisher
        .publish_batch(&batch)
        .map_err(|err| format!("publish_batch({state:?}, {va}) failed: {err}"))?;
    Ok(())
}

fn create_boot_kernel_and_main_thread(
    image: &NroImage,
    platform: Platform,
    boot_cfg: &HomebrewBootConfig,
) -> Result<(KernelState, KernelObjectHandle, HomebrewBootPlan), String> {
    let code_region_size = compute_required_code_region_size(image, boot_cfg)
        .map_err(|err| format!("failed to compute NRO code region size: {err}"))?;
    let (platform_facts, dram_layout) = match platform {
        Platform::Switch1 => (PlatformFacts::SWITCH1, DramLayout::Gb4),
        Platform::Switch2 => (PlatformFacts::SWITCH2, DramLayout::Gb12),
    };
    let kernel_cfg = KernelConfig {
        page_table: PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform: platform_facts,
            dram_layout,
            code_range: RegionBounds::new(boot_cfg.code_base_va, code_region_size),
            max_regions: DEFAULT_MAX_VM_REGIONS,
        },
        handle_table_size: 256,
        max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
        max_threads: 64,
        program_id: TitleId::new(0x0100_0000_0000_0001),
        process_id: 1,
    };
    let mut kernel = KernelState::new(kernel_cfg, MappingEpochClock::new())
        .map_err(|rc| format!("KernelState::new failed: {rc}"))?;

    // Create the real main thread handle before planning `ConfigEntry` (which must embed a real
    // `GuestHandle`, never a pseudo-handle).
    let pre_plan = plan_nro_load(image, boot_cfg.code_base_va)
        .map_err(|err| format!("plan_nro_load failed: {err}"))?;
    let entry_va = pre_plan
        .segments
        .first()
        .ok_or_else(|| String::from("NRO image has no loadable segments"))?
        .va;
    let stack_top_va = kernel
        .page_table()
        .stack_region()
        .start
        .checked_add(boot_cfg.main_stack_size)
        .ok_or_else(|| String::from("main stack address overflow"))?;
    let tls_va = kernel.page_table().kernel_map_region().start;

    let dummy_caller = KernelObjectHandle::from_raw_parts(0, 1)
        .ok_or_else(|| String::from("internal dummy handle error"))?;
    let create_resp = kernel.dispatch_svc(
        dummy_caller,
        SvcRequest::CreateThread(ThreadCreateParams {
            entry: entry_va,
            arg: 0,
            stack_top: stack_top_va,
            tls_addr: tls_va,
            priority: MAIN_THREAD_PRIORITY,
            ideal_core: 0,
            affinity_mask: 0,
        }),
        None,
    );
    if !create_resp.result.is_success() {
        return Err(format!(
            "main thread creation failed: {}",
            create_resp.result
        ));
    }
    let SvcPayload::Handle(main_guest_handle) = create_resp.payload else {
        return Err(String::from("main thread creation did not return a handle"));
    };
    let main_thread = kernel
        .handle_table()
        .resolve_without_pseudo(main_guest_handle.raw())
        .map_err(|err| format!("failed to resolve main thread handle: {err}"))?;
    let start_resp = kernel.dispatch_svc(
        main_thread,
        SvcRequest::StartThread {
            handle: main_guest_handle.raw(),
        },
        None,
    );
    if !start_resp.result.is_success() {
        return Err(format!("main thread start failed: {}", start_resp.result));
    }
    let plan = plan_homebrew_boot(image, kernel.page_table(), main_guest_handle, boot_cfg)
        .map_err(|err| format!("plan_homebrew_boot failed: {err}"))?;
    Ok((kernel, main_thread, plan))
}

fn map_boot_segments_and_regions<P: MappingPublisher>(
    kernel: &mut KernelState,
    publisher: &mut P,
    image: &NroImage,
    raw_nro: &[u8],
    boot_cfg: &HomebrewBootConfig,
    plan: &HomebrewBootPlan,
) -> Result<(), String> {
    // Pre-allocate physical ranges for all NRO segments so `load_nro_into_page_table`'s two
    // closures do not alias `&mut publisher`.
    let mut nro_paddrs: VecDeque<GuestPAddr> =
        VecDeque::with_capacity(plan.nro_plan.segments.len());
    for seg in &plan.nro_plan.segments {
        let paddr = publisher.alloc_physical(seg.mem_size).ok_or_else(|| {
            format!(
                "out of physical DRAM allocating {} for NRO segment at {}",
                seg.mem_size, seg.va
            )
        })?;
        nro_paddrs.push_back(paddr);
    }

    let mut loader_published = kernel.published_page_table().clone();
    let nro_result = load_nro_into_page_table(
        kernel.page_table_mut(),
        &mut loader_published,
        image,
        raw_nro,
        boot_cfg.code_base_va,
        |_len| nro_paddrs.pop_front(),
        |paddr, mem_size, zero_kind, file_bytes, _bss_size| {
            let receipt = publisher
                .zero_physical(paddr, mem_size, zero_kind)
                .map_err(|_| LoaderError::AllocationFailed)?;
            if !file_bytes.is_empty() {
                publisher
                    .write_physical(paddr, file_bytes, WriterId::HleService(0))
                    .map_err(|_| LoaderError::AllocationFailed)?;
            }
            Ok(receipt)
        },
    )
    .map_err(|err| format!("load_nro_into_page_table failed: {err}"))?;

    for batch in &nro_result.batches {
        kernel
            .published_page_table_mut()
            .apply_batch(batch)
            .map_err(|err| format!("kernel published_page_table NRO apply_batch failed: {err}"))?;
        publisher
            .publish_batch(batch)
            .map_err(|err| format!("publish_batch(NRO) failed: {err}"))?;
    }

    let trampoline_bytes = exit_trampoline_bytes();
    map_fresh_region(
        kernel,
        publisher,
        plan.exit_trampoline_va,
        plan.exit_trampoline_size,
        MemoryState::Code,
        MemoryPermission::READ_EXECUTE,
        Some(&trampoline_bytes),
    )?;
    map_fresh_region(
        kernel,
        publisher,
        plan.config_va,
        plan.config_size,
        MemoryState::CodeData,
        MemoryPermission::READ_WRITE,
        Some(&plan.config_image),
    )?;
    map_fresh_region(
        kernel,
        publisher,
        plan.stack_base_va,
        plan.stack_size,
        MemoryState::Stack,
        MemoryPermission::READ_WRITE,
        None,
    )?;
    map_fresh_region(
        kernel,
        publisher,
        plan.tls_va,
        plan.tls_page_size,
        MemoryState::ThreadLocal,
        MemoryPermission::READ_WRITE,
        Some(&plan.tls_slot_image),
    )
}

fn init_boot_services_and_shmem<P: MappingPublisher>(
    kernel: &mut KernelState,
    publisher: &mut P,
    sd_fs: Box<dyn VirtualSdFs>,
) -> Result<(IpcRouter, GuestPAddr, [u8; TIME_SHARED_MEMORY_SIZE]), String> {
    let hid_len = ByteLen::new(
        u64::try_from(HID_SHARED_MEMORY_SIZE)
            .map_err(|_| String::from("HID shared memory size overflow"))?,
    );
    let hid_paddr = publisher
        .alloc_physical(hid_len)
        .ok_or_else(|| String::from("out of physical DRAM allocating HID shared memory"))?;
    let _ = publisher
        .zero_physical(hid_paddr, hid_len, KernelZeroKind::FreshAllocationZero)
        .map_err(|err| format!("zero_physical(hid) failed: {err}"))?;

    let time_len = ByteLen::new(
        u64::try_from(TIME_SHARED_MEMORY_SIZE)
            .map_err(|_| String::from("time shared memory size overflow"))?,
    );
    let time_paddr = publisher
        .alloc_physical(time_len)
        .ok_or_else(|| String::from("out of physical DRAM allocating time shared memory"))?;
    let _ = publisher
        .zero_physical(time_paddr, time_len, KernelZeroKind::FreshAllocationZero)
        .map_err(|err| format!("zero_physical(time) failed: {err}"))?;

    let _ = kernel
        .register_named_port("sm:", SM_MAX_SESSIONS)
        .map_err(|rc| format!("failed to register named port `sm:`: {rc}"))?;
    let mut registry = ServiceRegistry::new();
    let service_set: ServiceSet = register_default_services(&mut registry)
        .map_err(|rc| format!("failed to register default HOS services: {rc}"))?;
    let time_shmem_image = service_set.clock().encode_shared_memory();
    let mut ipc = IpcRouter::with_registry_and_sd(registry, sd_fs)
        .map_err(|rc| format!("IpcRouter::with_registry_and_sd failed: {rc}"))?;
    ipc.set_hid_shared_memory_paddr(Some(hid_paddr));
    ipc.set_time_shared_memory_paddr(Some(time_paddr));

    // Initialize `time` shared memory once at session boot under `WriterId::HleService(0)`.
    publisher
        .write_physical(time_paddr, &time_shmem_image, WriterId::HleService(0))
        .map_err(|err| format!("failed to initialize time shared memory: {err}"))?;

    Ok((ipc, time_paddr, time_shmem_image))
}

/// Boots an NRO image into a single authoritative `KernelState` + `IpcRouter` + `ServiceSet`,
/// publishing all initial mappings, zeroing `.bss`/stack/TLS/`hid`/`time`, and initializing
/// `time` shared memory once at boot via `publisher`.
fn boot_nro_guest<P: MappingPublisher>(
    raw_nro: &[u8],
    platform: Platform,
    argv: Option<&str>,
    sd_fs: Box<dyn VirtualSdFs>,
    publisher: &mut P,
) -> Result<BootedGuest, String> {
    let image = NroImage::parse(raw_nro).map_err(|err| format!("invalid NRO image: {err}"))?;
    let boot_cfg = HomebrewBootConfig {
        argv: argv.unwrap_or(DEFAULT_ARGV).to_owned(),
        ..HomebrewBootConfig::default()
    };
    let (mut kernel, main_thread, plan) =
        create_boot_kernel_and_main_thread(&image, platform, &boot_cfg)?;
    map_boot_segments_and_regions(&mut kernel, publisher, &image, raw_nro, &boot_cfg, &plan)?;
    let (ipc, time_shmem_paddr, time_shmem_image) =
        init_boot_services_and_shmem(&mut kernel, publisher, sd_fs)?;

    Ok(BootedGuest {
        kernel,
        ipc,
        main_thread,
        plan,
        time_shmem_paddr,
        time_shmem_image,
    })
}

/// Builds a `DynarmicA64<E>` instance backed by `dynarmic-base` in `mode` (`Exact` or `Verify`),
/// with `check_halt_on_memory_access = 1`, `enable_cycle_counting = 1`, and zero
/// `ALLOW_UNSAFE_OPTIMIZATIONS`.
#[cfg(feature = "dynarmic")]
fn create_dynarmic_base_core<E: CpuEnv>(
    platform_facts: PlatformFacts,
    mode: CoreExecutionMode,
) -> Result<DynarmicA64<E>, String> {
    let image = process_image_registry()
        .load_from_path(DynarmicImageKind::Base, base_library_path())
        .map_err(|err| format!("failed to load dynarmic-base image: {err}"))?;
    let monitor = ExclusiveMonitor::new(image.clone(), 1)
        .map_err(|err| format!("failed to create Dynarmic exclusive monitor: {err}"))?;
    let config = ViberdenCpuConfig {
        abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
        struct_size: 80,
        cntfrq_el0: platform_facts.cntfrq_hz,
        address_space_bits: 39,
        fastmem_address_space_bits: 0,
        code_cache_size: DYNARMIC_CODE_CACHE_BYTES,
        processor_id: 0,
        processor_count: 1,
        exclusive_monitor: monitor.raw_ptr(),
        fastmem_arena_ptr: std::ptr::null_mut(),
        fastmem_arena_size: 0,
        cpu_jit_off_mask: 0,
        host_feature_mask: 0,
        enable_cycle_counting: 1,
        check_halt_on_memory_access: 1,
        detect_misaligned_vaddr: 0,
        fastmem_fault_site_mode: 0,
        config_flags: DYNARMIC_FLAG_HOOK_DC_OPS | DYNARMIC_FLAG_REGALLOC_GUARD,
    };
    DynarmicA64::new(image, &monitor, &config, mode)
        .map_err(|err| format!("failed to create DynarmicA64 core: {err}"))
}

/// Runs an NRO image on a single CPU core (`InterpA64` or `DynarmicA64`) over `host`.
fn execute_single_cpu_on_host<'a, C>(
    host: &'a CliHostMemory,
    raw_nro: &[u8],
    platform: Platform,
    argv: Option<&str>,
    max_steps: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    make_core: impl FnOnce(PlatformFacts) -> Result<C, String>,
) -> Result<RunReport, String>
where
    C: CpuCore<HostRunnerEnv<'a>>,
{
    let mut publisher = HostMappingPublisher::new(host);
    let booted = boot_nro_guest(raw_nro, platform, argv, sd_fs, &mut publisher)?;
    let platform_facts = booted.kernel.platform();
    let core = make_core(platform_facts)?;
    let env = HostRunnerEnv::new(host, platform_facts.cntfrq_hz)
        .map_err(|err| format!("failed to open HostRunnerEnv: {err}"))?;
    let mut machine = GuestMachine::new(
        core,
        env,
        publisher,
        booted.kernel,
        booted.ipc,
        booted.main_thread,
        booted.plan.initial_context,
        booted.plan.tls_va,
        RunnerConfig::default(),
    )
    .map_err(|err| format!("GuestMachine::new failed: {err}"))?;
    // Record `time` shared memory paddr on the machine as well (boot-once image is already
    // written above; re-applying through `init_time_shared_memory` keeps `time_shmem_paddr`
    // observable on `GuestMachine`).
    machine
        .init_time_shared_memory(booted.time_shmem_paddr, &booted.time_shmem_image)
        .map_err(|err| format!("init_time_shared_memory failed: {err}"))?;
    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    machine
        .run_until_stop(max_steps)
        .map_err(|err| format!("guest execution failed: {err}"))
}

fn run_with_single_host<F>(dram_bytes: u64, f: F) -> Result<RunReport, String>
where
    F: for<'a> FnOnce(&'a CliHostMemory) -> Result<RunReport, String>,
{
    let host = create_host_memory(dram_bytes)?;
    let run_result = f(&host);
    let teardown_result = teardown_host_memory(&host);
    match (run_result, teardown_result) {
        (Ok(report), Ok(())) => Ok(report),
        (Err(err), _) => Err(err),
        (Ok(_), Err(td)) => Err(td),
    }
}

// ---------------------------------------------------------------------------
// Single-kernel dual-CPU `verify-base` (`#48 [B3]`, `#47 [B5]`)
// ---------------------------------------------------------------------------

/// Detailed divergence payload emitted by single-kernel dual-CPU `verify-base`.
#[cfg(any(test, feature = "dynarmic"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VerifyDivergence {
    /// 1-based lock-step index where the first divergence occurred.
    pub(crate) step_index: u64,
    /// Guest PC of the diverging instruction (before execution).
    pub(crate) pc: GuestVAddr,
    /// Raw 32-bit instruction word fetched at `pc` (if mapped).
    pub(crate) opcode: Option<u32>,
    /// Underlying oracle [`DivergenceReport`] with `ref_halt`, `cand_halt`, and all mismatches.
    pub(crate) report: DivergenceReport,
}

/// Outcome of a single-kernel dual-CPU verification run.
#[cfg(any(test, feature = "dynarmic"))]
#[derive(Debug)]
pub(crate) enum VerifyOutcome {
    /// Completed with zero architectural or RAM-byte divergences.
    Matched(RunReport),
    /// Stopped immediately on the first architectural or RAM-byte divergence.
    Diverged(Box<VerifyDivergence>),
}

/// Mirrors every mapping batch, physical zero, and privileged physical write identically to both
/// `host_a` (reference) and `host_b` (candidate) using a single [`PhysicalAllocator`].
#[cfg(any(test, feature = "dynarmic"))]
struct MirroringPublisher<'a> {
    host_a: &'a CliHostMemory,
    host_b: &'a CliHostMemory,
    phys_alloc: PhysicalAllocator,
}

#[cfg(any(test, feature = "dynarmic"))]
impl<'a> MirroringPublisher<'a> {
    fn new(host_a: &'a CliHostMemory, host_b: &'a CliHostMemory) -> Self {
        let limit = host_a
            .device_memory()
            .len()
            .get()
            .min(host_b.device_memory().len().get());
        Self {
            host_a,
            host_b,
            phys_alloc: PhysicalAllocator::new(limit),
        }
    }
}

#[cfg(any(test, feature = "dynarmic"))]
impl MappingPublisher for MirroringPublisher<'_> {
    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), RunnerError> {
        publish_batch_to_host(self.host_a, batch)?;
        publish_batch_to_host(self.host_b, batch)
    }

    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
        self.phys_alloc.alloc(len)
    }

    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, RunnerError> {
        self.host_a
            .kernel_zero_physical_range(paddr, len, WriterId::HleService(0), kind)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))?;
        self.host_b
            .kernel_zero_physical_range(paddr, len, WriterId::HleService(0), kind)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))?;
        Ok(ZeroedPhysicalReceipt { paddr, len, kind })
    }

    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), RunnerError> {
        self.host_a
            .write_physical_bytes(paddr, src, writer)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))?;
        self.host_b
            .write_physical_bytes(paddr, src, writer)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))
    }
}

/// [`GuestMemoryAccess`] wrapper for single-kernel dual-CPU SVC/IPC dispatch:
/// reads from `hle_a` (already verified byte-identical to `host_b`) and mirrors every write/zero
/// identically to both `hle_a` and `hle_b` under `WriterId::HleService(0)`.
#[cfg(any(test, feature = "dynarmic"))]
struct MirroringGuestMemory<'a, 'h> {
    hle_a: &'a mut HostMemoryAccessGuard<'h, PublishedTranslator, NoopProducerLander>,
    hle_b: &'a mut HostMemoryAccessGuard<'h, PublishedTranslator, NoopProducerLander>,
}

#[cfg(any(test, feature = "dynarmic"))]
impl GuestMemoryAccess for MirroringGuestMemory<'_, '_> {
    fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        self.hle_a.read_bytes(addr, dst)
    }

    fn write_bytes(
        &mut self,
        addr: GuestVAddr,
        writer: WriterId,
        src: &[u8],
    ) -> Result<(), GuestAccessError> {
        self.hle_a.write_bytes(addr, writer, src)?;
        self.hle_b.write_bytes(addr, writer, src)
    }

    fn zero_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
    ) -> Result<(), GuestAccessError> {
        self.hle_a.zero_range(addr, len, writer)?;
        self.hle_b.zero_range(addr, len, writer)
    }

    fn kernel_zero_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        kind: KernelZeroKind,
    ) -> Result<(), GuestAccessError> {
        self.hle_a.kernel_zero_range(addr, len, writer, kind)?;
        self.hle_b.kernel_zero_range(addr, len, writer, kind)
    }
}

#[cfg(any(test, feature = "dynarmic"))]
struct MirroringSvcHost<'a, 'h, R, C> {
    ref_core: &'a mut R,
    cand_core: &'a mut C,
    publisher: &'a mut MirroringPublisher<'h>,
}

#[cfg(any(test, feature = "dynarmic"))]
impl<'h, R, C> SvcHostOps for MirroringSvcHost<'_, 'h, R, C>
where
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>>,
{
    type Error = RunnerError;

    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), Self::Error> {
        self.publisher.publish_batch(batch)
    }

    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
        self.publisher.alloc_physical(len)
    }

    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, Self::Error> {
        self.publisher.zero_physical(paddr, len, kind)
    }

    fn invalidate_icache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), Self::Error> {
        self.ref_core
            .invalidate_cache_range(addr, len)
            .map_err(RunnerError::CpuControl)?;
        self.cand_core
            .invalidate_cache_range(addr, len)
            .map_err(RunnerError::CpuControl)
    }
}

/// Compares two [`CpuContext`] snapshots under [`ComparePolicy`], collecting every mismatch.
#[cfg(any(test, feature = "dynarmic"))]
fn compare_contexts_with_policy(
    ref_ctx: &CpuContext,
    cand_ctx: &CpuContext,
    policy: ComparePolicy,
    mismatches: &mut Vec<StateMismatch>,
) {
    for (idx, (&r, &c)) in ref_ctx.x.iter().zip(cand_ctx.x.iter()).enumerate() {
        if r != c {
            mismatches.push(StateMismatch::Gpr {
                reg: u8::try_from(idx).unwrap_or(0),
                reference: r,
                candidate: c,
            });
        }
    }
    if ref_ctx.sp != cand_ctx.sp {
        mismatches.push(StateMismatch::Sp {
            reference: ref_ctx.sp,
            candidate: cand_ctx.sp,
        });
    }
    if ref_ctx.pc != cand_ctx.pc {
        mismatches.push(StateMismatch::Pc {
            reference: ref_ctx.pc,
            candidate: cand_ctx.pc,
        });
    }
    let ref_nzcv = ref_ctx.pstate.nzcv_bits();
    let cand_nzcv = cand_ctx.pstate.nzcv_bits();
    if ref_nzcv != cand_nzcv {
        mismatches.push(StateMismatch::PstateNzcv {
            reference: ref_nzcv,
            candidate: cand_nzcv,
        });
    }
    for (idx, (&r, &c)) in ref_ctx.v.iter().zip(cand_ctx.v.iter()).enumerate() {
        if r != c {
            mismatches.push(StateMismatch::Simd {
                reg: u8::try_from(idx).unwrap_or(0),
                reference: r,
                candidate: c,
            });
        }
    }
    let ref_fp_ctrl = ref_ctx.fpcr.raw() & policy.fpcr_mask;
    let cand_fp_ctrl = cand_ctx.fpcr.raw() & policy.fpcr_mask;
    if ref_fp_ctrl != cand_fp_ctrl {
        mismatches.push(StateMismatch::Fpcr {
            mask: policy.fpcr_mask,
            reference: ref_fp_ctrl,
            candidate: cand_fp_ctrl,
        });
    }
    let ref_fp_status = ref_ctx.fpsr.raw() & policy.fpsr_mask;
    let cand_fp_status = cand_ctx.fpsr.raw() & policy.fpsr_mask;
    if ref_fp_status != cand_fp_status {
        mismatches.push(StateMismatch::Fpsr {
            mask: policy.fpsr_mask,
            reference: ref_fp_status,
            candidate: cand_fp_status,
        });
    }
    if ref_ctx.tpidr_el0 != cand_ctx.tpidr_el0 {
        mismatches.push(StateMismatch::TpidrEl0 {
            reference: ref_ctx.tpidr_el0,
            candidate: cand_ctx.tpidr_el0,
        });
    }
    if ref_ctx.tpidrro_el0 != cand_ctx.tpidrro_el0 {
        mismatches.push(StateMismatch::TpidrroEl0 {
            reference: ref_ctx.tpidrro_el0,
            candidate: cand_ctx.tpidrro_el0,
        });
    }
}

/// Merges overlapping or adjacent half-open physical byte intervals `[start, end)` into sorted
/// disjoint spans.
#[cfg(any(test, feature = "dynarmic"))]
fn merge_physical_ranges(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    spans.retain(|&(start, end)| end > start);
    spans.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// Drains `CpuWriteLog` from BOTH `host_a` and `host_b` and compares actual physical RAM bytes
/// over the union of touched physical ranges (catching different values written to the same
/// address).
#[cfg(any(test, feature = "dynarmic"))]
fn drain_and_compare_ram_writes(
    host_a: &CliHostMemory,
    host_b: &CliHostMemory,
    mismatches: &mut Vec<StateMismatch>,
) -> Result<(), String> {
    let mut raw_spans: Vec<(u64, u64)> = Vec::new();
    let _ = host_a
        .drain_write_log(|entry| {
            let start = entry.paddr.get();
            let end = start.saturating_add(entry.len.get());
            raw_spans.push((start, end));
            ControlFlow::Continue(())
        })
        .map_err(|err| format!("failed to drain host_a write log: {err}"))?;
    let _ = host_b
        .drain_write_log(|entry| {
            let start = entry.paddr.get();
            let end = start.saturating_add(entry.len.get());
            raw_spans.push((start, end));
            ControlFlow::Continue(())
        })
        .map_err(|err| format!("failed to drain host_b write log: {err}"))?;

    let merged = merge_physical_ranges(raw_spans);
    let mut buf_a = Vec::new();
    let mut buf_b = Vec::new();
    for (start, end) in merged {
        let len_u64 = end.saturating_sub(start);
        let len_usize = usize::try_from(len_u64)
            .map_err(|_| format!("write-log span length overflow: {len_u64}"))?;
        buf_a.resize(len_usize, 0);
        buf_b.resize(len_usize, 0);
        let paddr = GuestPAddr::new(start);
        host_a
            .read_physical_bytes(paddr, &mut buf_a)
            .map_err(|err| format!("failed to read host_a RAM at {paddr}: {err}"))?;
        host_b
            .read_physical_bytes(paddr, &mut buf_b)
            .map_err(|err| format!("failed to read host_b RAM at {paddr}: {err}"))?;

        for (offset, (&ba, &bb)) in buf_a.iter().zip(buf_b.iter()).enumerate() {
            if ba != bb {
                let off_u64 = u64::try_from(offset).unwrap_or(u64::MAX);
                let byte_paddr = GuestPAddr::new(start.saturating_add(off_u64));
                let reported_addr = host_a
                    .translator()
                    .find_va_for_paddr(byte_paddr)
                    .unwrap_or_else(|| GuestVAddr::new(byte_paddr.get()));
                mismatches.push(StateMismatch::RamByte {
                    addr: reported_addr,
                    reference: Some(ba),
                    candidate: Some(bb),
                });
            }
        }
    }
    Ok(())
}

#[cfg(any(test, feature = "dynarmic"))]
fn drain_core_icache<'h, C>(
    core: &mut C,
    adapter: &mut HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>,
    scratch: &mut Vec<PendingIcacheOp>,
) -> Result<(), RunnerError>
where
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>>,
{
    let full_clear = adapter.drain_icache_ops(scratch);
    match convert_icache_ops(full_clear, scratch) {
        IcacheDrain::None => Ok(()),
        IcacheDrain::Ranges(ranges) => {
            for (addr, len) in ranges {
                core.invalidate_cache_range(addr, len)?;
            }
            Ok(())
        }
        IcacheDrain::ClearAll => {
            core.clear_cache()?;
            Ok(())
        }
    }
}

#[cfg(any(test, feature = "dynarmic"))]
fn build_run_report(
    kernel: &KernelState,
    ipc: &IpcRouter,
    stop_reason: StopReason,
    total_steps: u64,
) -> RunReport {
    let mut svc_histogram = BTreeMap::new();
    for (imm_idx, &count) in kernel.svc_counts().iter().enumerate() {
        if count > 0
            && let Ok(imm) = u8::try_from(imm_idx)
        {
            svc_histogram.insert(imm, count);
        }
    }
    RunReport {
        stop_reason,
        total_steps,
        total_ticks: kernel.system_tick(),
        svc_histogram,
        debug_strings: kernel.debug_log().to_vec(),
        break_events: kernel.break_events().to_vec(),
        service_gaps: ipc.gaps().clone(),
    }
}

/// Single-kernel dual-CPU lock-step verification session (`#48 [B3]`, `#47 [B5]`).
#[cfg(any(test, feature = "dynarmic"))]
struct VerifySession<'h, R, C> {
    host_a: &'h CliHostMemory,
    host_b: &'h CliHostMemory,
    publisher: MirroringPublisher<'h>,
    kernel: KernelState,
    ipc: IpcRouter,
    ref_core: R,
    cand_core: C,
    cpu_a: HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>,
    cpu_b: HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>,
    hle_a: HostMemoryAccessGuard<'h, PublishedTranslator, NoopProducerLander>,
    hle_b: HostMemoryAccessGuard<'h, PublishedTranslator, NoopProducerLander>,
    threads: BTreeMap<KernelObjectHandle, ThreadExecState>,
    active_thread: Option<KernelObjectHandle>,
    next_core_cursor: u8,
    tls_allocator: TlsSlotAllocator,
    icache_scratch_a: Vec<PendingIcacheOp>,
    icache_scratch_b: Vec<PendingIcacheOp>,
    policy: ComparePolicy,
}

#[cfg(any(test, feature = "dynarmic"))]
enum StepResult {
    Agreed {
        halt: HaltReason,
        ctx: Box<CpuContext>,
        executed: u64,
    },
    Diverged(Box<VerifyDivergence>),
}

#[cfg(any(test, feature = "dynarmic"))]
impl<'h, R, C> VerifySession<'h, R, C>
where
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>>,
{
    fn switch_and_apply_writeback(
        &mut self,
        next_handle: KernelObjectHandle,
    ) -> Result<(), String> {
        let switching = self.active_thread != Some(next_handle);
        if switching {
            if let Some(prev_handle) = self.active_thread
                && let Some(prev_state) = self.threads.get_mut(&prev_handle)
            {
                prev_state.ctx = self
                    .ref_core
                    .context()
                    .map_err(|err| format!("ref_core.context failed: {err}"))?;
            }
            self.ref_core
                .clear_exclusive_state(&mut self.cpu_a)
                .map_err(|err| format!("ref_core.clear_exclusive_state failed: {err}"))?;
            self.cand_core
                .clear_exclusive_state(&mut self.cpu_b)
                .map_err(|err| format!("cand_core.clear_exclusive_state failed: {err}"))?;
        }

        let pending = self
            .threads
            .get(&next_handle)
            .ok_or_else(|| format!("missing ThreadExecState for {next_handle:?}"))?
            .pending_writeback;
        let mut need_load_ctx = switching;
        match pending {
            PendingSvcWriteback::None => {}
            PendingSvcWriteback::WaitSync => {
                let (wait_result, wait_index) = self
                    .kernel
                    .objects()
                    .get(next_handle)
                    .ok()
                    .and_then(KObject::as_thread)
                    .map_or((ResultCode::SUCCESS, None), |t| {
                        (t.wait_result, t.wait_index)
                    });
                if let Some(ts) = self.threads.get_mut(&next_handle) {
                    let _ = ts.ctx.set_gpr(0, u64::from(wait_result.raw()));
                    let _ = ts.ctx.set_gpr(1, u64::from(wait_index.unwrap_or(u32::MAX)));
                    ts.pending_writeback = PendingSvcWriteback::None;
                }
                need_load_ctx = true;
            }
            PendingSvcWriteback::ResultOnly => {
                let wait_result = self
                    .kernel
                    .objects()
                    .get(next_handle)
                    .ok()
                    .and_then(KObject::as_thread)
                    .map_or(ResultCode::SUCCESS, |t| t.wait_result);
                if let Some(ts) = self.threads.get_mut(&next_handle) {
                    let _ = ts.ctx.set_gpr(0, u64::from(wait_result.raw()));
                    ts.pending_writeback = PendingSvcWriteback::None;
                }
                need_load_ctx = true;
            }
        }

        if need_load_ctx {
            let ts = self
                .threads
                .get(&next_handle)
                .ok_or_else(|| format!("missing ThreadExecState for {next_handle:?}"))?;
            self.ref_core
                .set_context(&ts.ctx)
                .map_err(|err| format!("ref_core.set_context failed: {err}"))?;
            self.ref_core
                .set_tpidrro_el0(ts.tls_va.get())
                .map_err(|err| format!("ref_core.set_tpidrro_el0 failed: {err}"))?;
            self.cand_core
                .set_context(&ts.ctx)
                .map_err(|err| format!("cand_core.set_context failed: {err}"))?;
            self.cand_core
                .set_tpidrro_el0(ts.tls_va.get())
                .map_err(|err| format!("cand_core.set_tpidrro_el0 failed: {err}"))?;
            self.active_thread = Some(next_handle);
        }
        Ok(())
    }

    fn step_and_compare(&mut self, total_steps: u64) -> Result<StepResult, String> {
        let pre_step_pc = self
            .ref_core
            .context()
            .map_err(|err| format!("ref_core.context failed: {err}"))?
            .pc;
        let pre_step_opcode = self.cpu_a.read_code(pre_step_pc).ok();

        let sys_tick = self.kernel.system_tick();
        self.cpu_a.set_ticks_remaining(1);
        self.cpu_a.set_cntpct_el0(sys_tick);
        self.cpu_b.set_ticks_remaining(1);
        self.cpu_b.set_cntpct_el0(sys_tick);

        let ref_halt = self.ref_core.step(&mut self.cpu_a);
        let cand_halt = self.cand_core.step(&mut self.cpu_b);

        drain_core_icache(
            &mut self.ref_core,
            &mut self.cpu_a,
            &mut self.icache_scratch_a,
        )
        .map_err(|err| format!("ref icache drain failed: {err}"))?;
        drain_core_icache(
            &mut self.cand_core,
            &mut self.cpu_b,
            &mut self.icache_scratch_b,
        )
        .map_err(|err| format!("cand icache drain failed: {err}"))?;

        let ref_ctx = self
            .ref_core
            .context()
            .map_err(|err| format!("ref_core.context failed: {err}"))?;
        let cand_ctx = self
            .cand_core
            .context()
            .map_err(|err| format!("cand_core.context failed: {err}"))?;

        let mut mismatches = Vec::new();
        if ref_halt != cand_halt {
            mismatches.push(StateMismatch::HaltReason {
                reference: ref_halt,
                candidate: cand_halt,
            });
        }
        compare_contexts_with_policy(&ref_ctx, &cand_ctx, self.policy, &mut mismatches);
        let compare_ticks =
            self.policy.compare_ticks_on_step && !ComparePolicy::is_trap_halt(ref_halt);
        if compare_ticks && self.cpu_a.ticks_remaining() != self.cpu_b.ticks_remaining() {
            mismatches.push(StateMismatch::TicksRemaining {
                reference: self.cpu_a.ticks_remaining(),
                candidate: self.cpu_b.ticks_remaining(),
            });
        }
        drain_and_compare_ram_writes(self.host_a, self.host_b, &mut mismatches)?;

        if !mismatches.is_empty() {
            let step_index = total_steps.saturating_add(1);
            return Ok(StepResult::Diverged(Box::new(VerifyDivergence {
                step_index,
                pc: pre_step_pc,
                opcode: pre_step_opcode,
                report: DivergenceReport {
                    step_index,
                    ref_halt,
                    cand_halt,
                    ref_pc: ref_ctx.pc,
                    cand_pc: cand_ctx.pc,
                    mismatches,
                },
            })));
        }

        let executed = 1_u64.saturating_sub(self.cpu_a.ticks_remaining());
        Ok(StepResult::Agreed {
            halt: ref_halt,
            ctx: Box::new(ref_ctx),
            executed,
        })
    }

    fn apply_svc_thread_state(
        &mut self,
        caller: KernelObjectHandle,
        ctx: &CpuContext,
    ) -> Result<(), String> {
        let current_state = self
            .kernel
            .objects()
            .get(caller)
            .ok()
            .and_then(KObject::as_thread)
            .map(|t| t.state);
        if current_state == Some(ThreadState::Running) {
            self.ref_core
                .set_context(ctx)
                .map_err(|err| format!("ref_core.set_context failed: {err}"))?;
            self.cand_core
                .set_context(ctx)
                .map_err(|err| format!("cand_core.set_context failed: {err}"))?;
        } else {
            self.active_thread = None;
            let writeback = match current_state {
                Some(ThreadState::WaitingSync) => PendingSvcWriteback::WaitSync,
                Some(ThreadState::WaitingMutex | ThreadState::WaitingCondVar) => {
                    PendingSvcWriteback::ResultOnly
                }
                _ => PendingSvcWriteback::None,
            };
            if let Some(ts) = self.threads.get_mut(&caller) {
                ts.pending_writeback = writeback;
            }
        }
        Ok(())
    }

    fn handle_verified_svc(
        &mut self,
        imm: u16,
        caller: KernelObjectHandle,
        mut ctx: CpuContext,
    ) -> Result<Option<StopReason>, String> {
        self.ref_core
            .clear_exclusive_state(&mut self.cpu_a)
            .map_err(|err| format!("ref_core.clear_exclusive_state failed: {err}"))?;
        self.cand_core
            .clear_exclusive_state(&mut self.cpu_b)
            .map_err(|err| format!("cand_core.clear_exclusive_state failed: {err}"))?;

        let tls_va = self
            .threads
            .get(&caller)
            .ok_or_else(|| format!("missing ThreadExecState for {caller:?}"))?
            .tls_va;
        let outcome = {
            let mut mirror_mem = MirroringGuestMemory {
                hle_a: &mut self.hle_a,
                hle_b: &mut self.hle_b,
            };
            let mut mirror_host = MirroringSvcHost {
                ref_core: &mut self.ref_core,
                cand_core: &mut self.cand_core,
                publisher: &mut self.publisher,
            };
            handle_svc(
                imm,
                caller,
                tls_va,
                &mut ctx,
                &mut self.kernel,
                &mut mirror_mem,
                &mut mirror_host,
                &mut self.ipc,
                &mut self.tls_allocator,
                false,
            )
            .map_err(|err| format!("SVC 0x{imm:02x} handling failed: {err}"))?
        };

        let _ = self.host_a.drain_write_log(|_| ControlFlow::Continue(()));
        let _ = self.host_b.drain_write_log(|_| ControlFlow::Continue(()));

        if let Some(ts) = self.threads.get_mut(&caller) {
            ts.ctx = ctx.clone();
        }
        match outcome {
            SvcOutcome::ProcessExited => return Ok(Some(StopReason::ProcessExited)),
            SvcOutcome::GuestBreak(ev) => return Ok(Some(StopReason::GuestBreak(ev))),
            SvcOutcome::UnimplementedSvc { imm: raw_imm } => {
                return Ok(Some(StopReason::UnimplementedSvc { imm: raw_imm }));
            }
            SvcOutcome::ThreadCreated {
                thread_handle,
                entry,
                arg,
                stack_top,
                tls_va: child_tls,
            } => {
                let mut child_ctx = CpuContext {
                    pc: entry,
                    sp: stack_top.get(),
                    tpidrro_el0: child_tls.get(),
                    ..CpuContext::default()
                };
                let _ = child_ctx.set_gpr(0, arg);
                let _ = child_ctx.set_gpr(30, 0);
                self.threads.insert(
                    thread_handle,
                    ThreadExecState {
                        ctx: child_ctx,
                        tls_va: child_tls,
                        pending_writeback: PendingSvcWriteback::None,
                        remaining_quantum: DEFAULT_QUANTUM_TICKS,
                    },
                );
            }
            SvcOutcome::ThreadReclaimed { thread } | SvcOutcome::ThreadExited { thread } => {
                if let Some(exec) = self.threads.remove(&thread) {
                    self.tls_allocator.release_slot(exec.tls_va);
                }
            }
            SvcOutcome::Continue => {}
        }

        self.apply_svc_thread_state(caller, &ctx)?;
        Ok(None)
    }

    fn dispatch_verified_halt(
        &mut self,
        halt: HaltReason,
        caller: KernelObjectHandle,
        ctx: CpuContext,
    ) -> Result<Option<StopReason>, String> {
        match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => Ok(None),
            HaltReason::Svc { imm } => self.handle_verified_svc(imm, caller, ctx),
            HaltReason::Breakpoint { pc, imm } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::Breakpoint { pc, imm }))
            }
            HaltReason::MemoryFault { pc, fault } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::MemoryFault { pc, fault }))
            }
            HaltReason::UndefinedInstruction { pc, opcode } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::UndefinedInstruction { pc, opcode }))
            }
            HaltReason::UnsupportedInstruction { pc, opcode } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::UnsupportedInstruction { pc, opcode }))
            }
            HaltReason::InternalFault(kind) => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::InternalFault(kind)))
            }
            HaltReason::Interrupt(active) => {
                if active.contains(InterruptMask::STOP) || active.contains(InterruptMask::PAUSE) {
                    return Ok(Some(StopReason::Interrupted(active)));
                }
                let edge = active
                    .mask()
                    .difference(InterruptMask::PAUSE)
                    .difference(InterruptMask::STOP);
                if !edge.is_empty() {
                    let _ = self
                        .ref_core
                        .take_interrupt(edge)
                        .map_err(|err| format!("ref take_interrupt failed: {err}"))?;
                    let _ = self
                        .cand_core
                        .take_interrupt(edge)
                        .map_err(|err| format!("cand take_interrupt failed: {err}"))?;
                }
                Ok(None)
            }
        }
    }

    fn run_until_stop(&mut self, max_steps: u64) -> Result<VerifyOutcome, String> {
        let mut total_steps: u64 = 0;
        loop {
            if total_steps >= max_steps {
                return Ok(VerifyOutcome::Matched(build_run_report(
                    &self.kernel,
                    &self.ipc,
                    StopReason::StepLimitReached,
                    total_steps,
                )));
            }

            let Some((selected_core, next_handle)) =
                select_running_thread(&self.kernel, self.next_core_cursor)
            else {
                if let Some(deadline) = self.kernel.next_wake_tick() {
                    let _ = self.kernel.set_system_tick(deadline);
                    continue;
                }
                let blocked_threads = count_blocked_threads(&self.kernel, &self.threads);
                let reason = if blocked_threads > 0 {
                    let _ = self.ipc.gaps_mut().mark_last_causal();
                    StopReason::Deadlock { blocked_threads }
                } else {
                    StopReason::AllThreadsExited
                };
                return Ok(VerifyOutcome::Matched(build_run_report(
                    &self.kernel,
                    &self.ipc,
                    reason,
                    total_steps,
                )));
            };

            self.switch_and_apply_writeback(next_handle)?;
            if let Some(ts) = self.threads.get_mut(&next_handle)
                && ts.remaining_quantum == 0
            {
                ts.remaining_quantum = DEFAULT_QUANTUM_TICKS;
            }

            let (halt, ctx, executed) = match self.step_and_compare(total_steps)? {
                StepResult::Agreed {
                    halt,
                    ctx,
                    executed,
                } => (halt, ctx, executed),
                StepResult::Diverged(div) => return Ok(VerifyOutcome::Diverged(div)),
            };

            total_steps = total_steps.saturating_add(executed);
            if executed != 0 {
                let _ = self.kernel.advance_ticks(executed);
            }
            if let Some(ts) = self.threads.get_mut(&next_handle) {
                ts.remaining_quantum = ts.remaining_quantum.saturating_sub(executed);
            }

            if let Some(stop_reason) = self.dispatch_verified_halt(halt, next_handle, *ctx)? {
                return Ok(VerifyOutcome::Matched(build_run_report(
                    &self.kernel,
                    &self.ipc,
                    stop_reason,
                    total_steps,
                )));
            }

            if self
                .threads
                .get(&next_handle)
                .is_some_and(|ts| ts.remaining_quantum == 0)
            {
                let core_count = self.kernel.scheduler().core_count().max(1);
                let next_cursor = selected_core.saturating_add(1);
                self.next_core_cursor = if next_cursor >= core_count {
                    0
                } else {
                    next_cursor
                };
            }

            if total_steps >= max_steps {
                return Ok(VerifyOutcome::Matched(build_run_report(
                    &self.kernel,
                    &self.ipc,
                    StopReason::StepLimitReached,
                    total_steps,
                )));
            }
        }
    }
}

/// Runs a single authoritative `KernelState` + `IpcRouter` + `ServiceSet` driving two lock-step
/// CPUs (`ref_core` over `host_a` and `cand_core` over `host_b`, `single_step = true`).
#[cfg(any(test, feature = "dynarmic"))]
#[expect(
    clippy::too_many_arguments,
    reason = "binds both HostMemory instances, guest boot params, and dual-core factory explicitly"
)]
fn execute_verify_dual_cpu_on_hosts<'h, R, C>(
    host_a: &'h CliHostMemory,
    host_b: &'h CliHostMemory,
    raw_nro: &[u8],
    platform: Platform,
    argv: Option<&str>,
    max_steps: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    make_cores: impl FnOnce(PlatformFacts) -> Result<(R, C), String>,
) -> Result<VerifyOutcome, String>
where
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>>,
{
    let mut publisher = MirroringPublisher::new(host_a, host_b);
    let booted = boot_nro_guest(raw_nro, platform, argv, sd_fs, &mut publisher)?;
    let platform_facts = booted.kernel.platform();
    let (ref_core, cand_core) = make_cores(platform_facts)?;
    let cpu_a = HostCpuMemoryAdapter::new(host_a, 0, 0, platform_facts.cntfrq_hz)
        .map_err(|err| format!("failed to open ref CpuEnv: {err}"))?;
    let cpu_b = HostCpuMemoryAdapter::new(host_b, 0, 0, platform_facts.cntfrq_hz)
        .map_err(|err| format!("failed to open cand CpuEnv: {err}"))?;
    let hle_a = host_a
        .open_producer_view(WriterId::HleService(0))
        .map_err(|err| format!("failed to open ref HLE guard: {err}"))?;
    let hle_b = host_b
        .open_producer_view(WriterId::HleService(0))
        .map_err(|err| format!("failed to open cand HLE guard: {err}"))?;

    // Drain boot-time writes so step 1 only compares writes produced by step 1.
    let _ = host_a.drain_write_log(|_| ControlFlow::Continue(()));
    let _ = host_b.drain_write_log(|_| ControlFlow::Continue(()));

    let mut threads = BTreeMap::new();
    threads.insert(
        booted.main_thread,
        ThreadExecState {
            ctx: booted.plan.initial_context,
            tls_va: booted.plan.tls_va,
            pending_writeback: PendingSvcWriteback::None,
            remaining_quantum: DEFAULT_QUANTUM_TICKS,
        },
    );
    let mut session = VerifySession {
        host_a,
        host_b,
        publisher,
        kernel: booted.kernel,
        ipc: booted.ipc,
        ref_core,
        cand_core,
        cpu_a,
        cpu_b,
        hle_a,
        hle_b,
        threads,
        active_thread: None,
        next_core_cursor: 0,
        tls_allocator: TlsSlotAllocator::with_initial_page(booted.plan.tls_va, 1),
        icache_scratch_a: Vec::new(),
        icache_scratch_b: Vec::new(),
        policy: ComparePolicy::x64_verify(),
    };
    session.run_until_stop(max_steps)
}

#[cfg(any(test, feature = "dynarmic"))]
fn run_with_dual_hosts<F>(dram_bytes: u64, f: F) -> Result<VerifyOutcome, String>
where
    F: for<'h> FnOnce(&'h CliHostMemory, &'h CliHostMemory) -> Result<VerifyOutcome, String>,
{
    let host_a = create_host_memory(dram_bytes)?;
    let host_b = match create_host_memory(dram_bytes) {
        Ok(h) => h,
        Err(err) => {
            let _ = teardown_host_memory(&host_a);
            return Err(err);
        }
    };
    let run_result = f(&host_a, &host_b);
    let td_a = teardown_host_memory(&host_a);
    let td_b = teardown_host_memory(&host_b);
    match (run_result, td_a, td_b) {
        (Ok(outcome), Ok(()), Ok(())) => Ok(outcome),
        (Err(err), _, _) | (Ok(_), Err(err), _) | (Ok(_), Ok(()), Err(err)) => Err(err),
    }
}

#[cfg(any(test, feature = "dynarmic"))]
fn select_running_thread(kernel: &KernelState, cursor: u8) -> Option<(u8, KernelObjectHandle)> {
    let core_count = kernel.scheduler().core_count().max(1);
    let start = if cursor >= core_count { 0 } else { cursor };
    for offset in 0..core_count {
        let sum = start.saturating_add(offset);
        let core = if sum >= core_count {
            sum.saturating_sub(core_count)
        } else {
            sum
        };
        if let Some(handle) = kernel.scheduler().running_thread(core) {
            return Some((core, handle));
        }
    }
    None
}

#[cfg(any(test, feature = "dynarmic"))]
fn count_blocked_threads(
    kernel: &KernelState,
    threads: &BTreeMap<KernelObjectHandle, ThreadExecState>,
) -> usize {
    threads
        .keys()
        .filter(|&&handle| {
            kernel
                .objects()
                .get(handle)
                .ok()
                .and_then(KObject::as_thread)
                .is_some_and(|t| {
                    matches!(
                        t.state,
                        ThreadState::WaitingSync
                            | ThreadState::WaitingMutex
                            | ThreadState::WaitingCondVar
                            | ThreadState::Sleeping
                    )
                })
        })
        .count()
}

// ---------------------------------------------------------------------------
// CLI entry point, policy resolution, and text / JSON report formatting
// ---------------------------------------------------------------------------

fn resolve_run_policy(
    env_result: Result<Option<String>, PolicyProblem>,
) -> Result<PolicySet, String> {
    let raw = env_result.map_err(|p| format!("VIBERDEN_POLICY: {p}"))?;
    let res = PolicySet::resolve(&[], raw.as_deref());
    if let Some(problem) = res.problems.first() {
        return Err(format!("VIBERDEN_POLICY: {problem}"));
    }
    Ok(res.effective)
}

fn read_bounded_reader<R: std::io::Read>(
    reader: R,
    max_bytes: u64,
    path: &Path,
) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| format!("failed to read NRO `{}`: {err}", path.display()))?;
    if u64::try_from(buf.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(format!(
            "NRO `{}` exceeds maximum supported size of {max_bytes} bytes",
            path.display()
        ));
    }
    Ok(buf)
}

fn read_bounded_nro(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path)
        .map_err(|err| format!("failed to open NRO `{}`: {err}", path.display()))?;
    read_bounded_reader(file, MAX_NRO_FILE_BYTES, path)
}

const fn platform_str(platform: Platform) -> &'static str {
    match platform {
        Platform::Switch1 => "switch1",
        Platform::Switch2 => "switch2",
    }
}

fn stop_reason_label(reason: StopReason) -> String {
    match reason {
        StopReason::ProcessExited => String::from("process_exited"),
        StopReason::AllThreadsExited => String::from("all_threads_exited"),
        StopReason::StepLimitReached => String::from("step_limit_reached"),
        StopReason::GuestBreak(ev) => format!(
            "guest_break(reason=0x{:x},addr=0x{:x},size=0x{:x})",
            ev.reason, ev.address, ev.size
        ),
        StopReason::UnimplementedSvc { imm } => format!("unimplemented_svc(0x{imm:02x})"),
        StopReason::Deadlock { blocked_threads } => {
            format!("deadlock(blocked_threads={blocked_threads})")
        }
        StopReason::Breakpoint { pc, imm } => format!("breakpoint(pc={pc},imm=0x{imm:04x})"),
        StopReason::MemoryFault { pc, fault } => format!(
            "memory_fault(pc={pc},addr={},size={},access={:?},kind={:?})",
            fault.addr, fault.size, fault.access, fault.kind
        ),
        StopReason::UndefinedInstruction { pc, opcode } => {
            format!("undefined_instruction(pc={pc},opcode=0x{opcode:08x})")
        }
        StopReason::UnsupportedInstruction { pc, opcode } => {
            format!("unsupported_instruction(pc={pc},opcode=0x{opcode:08x})")
        }
        StopReason::InternalFault(kind) => format!("internal_fault({kind:?})"),
        StopReason::Interrupted(active) => format!("interrupted({active:?})"),
    }
}

const fn gap_kind_str(kind: ServiceGapKind) -> &'static str {
    match kind {
        ServiceGapKind::MissingService => "missing_service",
        ServiceGapKind::UnimplementedCommand => "unimplemented_command",
        ServiceGapKind::StubOkCommand => "stub_ok_command",
        ServiceGapKind::UnknownSvc => "unknown_svc",
        ServiceGapKind::UnknownNvdrvIoctl => "unknown_nvdrv_ioctl",
    }
}

fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(any(test, feature = "dynarmic"))]
fn format_divergence_error(
    args: &RunArgs,
    policies: &PolicySet,
    sd_display: &str,
    div: &VerifyDivergence,
) -> String {
    let mut out = String::new();
    let _ = write!(out, "{}", format_build_info_line());
    let _ = writeln!(
        out,
        "session: platform={} cpu_backend={} sd_dir={}",
        platform_str(args.platform),
        args.cpu.as_str(),
        sd_display
    );
    let _ = writeln!(out, "{}", policies.format_effective_log());
    let opcode_str = div
        .opcode
        .map_or_else(|| String::from("unmapped"), |op| format!("0x{op:08x}"));
    let _ = writeln!(
        out,
        "verify: status=diverged step={} pc={} opcode={} ref_halt={} cand_halt={} mismatches={} not_compared={}",
        div.step_index,
        div.pc,
        opcode_str,
        div.report.ref_halt,
        div.report.cand_halt,
        div.report.mismatches.len(),
        DEFAULT_NOT_COMPARED.len()
    );
    for (idx, m) in div.report.mismatches.iter().enumerate() {
        let _ = writeln!(out, "mismatch[{idx}]: {m}");
    }
    out
}

fn format_run_report_text(
    args: &RunArgs,
    policies: &PolicySet,
    sd_display: &str,
    report: &RunReport,
    verify_ok: bool,
) -> String {
    let mut out = String::new();
    let _ = write!(out, "{}", format_build_info_line());
    let _ = writeln!(
        out,
        "session: platform={} cpu_backend={} sd_dir={}",
        platform_str(args.platform),
        args.cpu.as_str(),
        sd_display
    );
    let _ = writeln!(out, "{}", policies.format_effective_log());
    let _ = writeln!(
        out,
        "stop_reason: {}",
        stop_reason_label(report.stop_reason)
    );
    let _ = writeln!(out, "total_steps: {}", report.total_steps);
    let _ = writeln!(out, "total_ticks: {}", report.total_ticks);
    if verify_ok {
        let _ = writeln!(
            out,
            "verify: status=ok compared_steps={} not_compared={}",
            report.total_steps,
            DEFAULT_NOT_COMPARED.len()
        );
    }
    let _ = write!(out, "svc_histogram:");
    if report.svc_histogram.is_empty() {
        let _ = writeln!(out, " none");
    } else {
        for (&imm, &count) in &report.svc_histogram {
            let _ = write!(out, " 0x{imm:02x}={count}");
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "debug_strings: {}", report.debug_strings.len());
    for (idx, msg) in report.debug_strings.iter().enumerate() {
        let _ = writeln!(out, "debug[{idx}]: {}", msg.replace(['\r', '\n'], " "));
    }
    let _ = writeln!(out, "break_events: {}", report.break_events.len());
    for (idx, ev) in report.break_events.iter().enumerate() {
        let _ = writeln!(
            out,
            "break[{idx}]: reason=0x{:x} addr=0x{:x} size=0x{:x}",
            ev.reason, ev.address, ev.size
        );
    }
    let ranked = report.service_gaps.ranked_entries();
    let _ = writeln!(
        out,
        "service_gaps: count={} overflow={}",
        ranked.len(),
        report.service_gaps.overflow_count()
    );
    for (idx, entry) in ranked.iter().enumerate() {
        let _ = writeln!(
            out,
            "gap[{idx}]: kind={} service=\"{}\" cmd=0x{:x} hits={} causal={}",
            gap_kind_str(entry.key.gap_kind),
            json_escape(&entry.key.service_name),
            entry.key.cmd_id,
            entry.hit_count,
            entry.triggered_fault_or_break
        );
    }
    out
}

fn format_run_report_json(
    args: &RunArgs,
    policies: &PolicySet,
    sd_display: &str,
    report: &RunReport,
    verify_ok: bool,
) -> String {
    let mut out = String::new();
    let build_line = format_build_info_line();
    let build_trimmed = build_line.trim_end_matches(['\r', '\n']);
    let policy_line = policies.format_effective_log();
    let _ = write!(
        out,
        "{{\"build_info\":\"{}\",\"platform\":\"{}\",\"cpu_backend\":\"{}\",\"effective_policies\":\"{}\",\"sd_dir\":\"{}\",\"stop_reason\":\"{}\",\"total_steps\":{},\"total_ticks\":{},\"svc_histogram\":{{",
        json_escape(build_trimmed),
        platform_str(args.platform),
        args.cpu.as_str(),
        json_escape(&policy_line),
        json_escape(sd_display),
        json_escape(&stop_reason_label(report.stop_reason)),
        report.total_steps,
        report.total_ticks
    );
    for (idx, (&imm, &count)) in report.svc_histogram.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"0x{imm:02x}\":{count}");
    }
    out.push_str("},\"debug_strings\":[");
    for (idx, msg) in report.debug_strings.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", json_escape(msg));
    }
    out.push_str("],\"break_events\":[");
    for (idx, ev) in report.break_events.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"reason\":{},\"address\":{},\"size\":{}}}",
            ev.reason, ev.address, ev.size
        );
    }
    out.push_str("],\"service_gaps\":{\"overflow\":");
    let _ = write!(
        out,
        "{},\"entries\":[",
        report.service_gaps.overflow_count()
    );
    let ranked = report.service_gaps.ranked_entries();
    for (idx, entry) in ranked.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"kind\":\"{}\",\"service\":\"{}\",\"cmd_id\":{},\"hits\":{},\"causal\":{}}}",
            gap_kind_str(entry.key.gap_kind),
            json_escape(&entry.key.service_name),
            entry.key.cmd_id,
            entry.hit_count,
            entry.triggered_fault_or_break
        );
    }
    out.push_str("]}");
    if verify_ok {
        let _ = write!(
            out,
            ",\"verify\":{{\"status\":\"ok\",\"compared_steps\":{},\"not_compared\":[",
            report.total_steps
        );
        for (idx, nc) in DEFAULT_NOT_COMPARED.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"field\":\"{}\",\"reason\":\"{}\"}}",
                json_escape(nc.field),
                json_escape(nc.reason)
            );
        }
        out.push_str("]}");
    }
    out.push_str("}\n");
    out
}

/// Executes `viberden-cli run <file.nro> ...` and returns the formatted text or `--json` report.
pub(crate) fn run_nro(
    args: &RunArgs,
    env_policy: Result<Option<String>, PolicyProblem>,
) -> Result<String, String> {
    let policies = resolve_run_policy(env_policy)?;

    // Fail closed early if the selected CPU backend is unavailable in this build.
    #[cfg(not(feature = "dynarmic"))]
    if matches!(args.cpu, CpuBackend::Dynarmic | CpuBackend::VerifyBase) {
        return Err(format!(
            "`--cpu {}` requires building `viberden-cli` with the `dynarmic` feature enabled",
            args.cpu.as_str()
        ));
    }

    let (sd_fs, sd_display): (Box<dyn VirtualSdFs>, String) = match args.sd_dir.as_deref() {
        Some(dir) => {
            let host_sd = HostSdFs::new(dir).map_err(|err| format!("invalid `--sd-dir`: {err}"))?;
            let display = host_sd.root().display().to_string();
            (Box::new(host_sd), display)
        }
        None => (Box::new(MemorySdFs::new()), String::from("<memory>")),
    };

    let raw_nro = read_bounded_nro(&args.nro_path)?;
    run_nro_bytes(
        args,
        &raw_nro,
        &policies,
        sd_fs,
        &sd_display,
        DEFAULT_CLI_DRAM_BYTES,
    )
}

fn run_nro_bytes(
    args: &RunArgs,
    raw_nro: &[u8],
    policies: &PolicySet,
    sd_fs: Box<dyn VirtualSdFs>,
    sd_display: &str,
    dram_bytes: u64,
) -> Result<String, String> {
    let (report, verify_ok) = match args.cpu {
        CpuBackend::Interp => {
            let report = run_with_single_host(dram_bytes, |host| {
                execute_single_cpu_on_host(
                    host,
                    raw_nro,
                    args.platform,
                    args.argv.as_deref(),
                    args.max_steps.get(),
                    sd_fs,
                    |_facts| Ok(InterpA64::new()),
                )
            })?;
            (report, false)
        }
        CpuBackend::Dynarmic => {
            #[cfg(feature = "dynarmic")]
            {
                let report = run_with_single_host(dram_bytes, |host| {
                    execute_single_cpu_on_host(
                        host,
                        raw_nro,
                        args.platform,
                        args.argv.as_deref(),
                        args.max_steps.get(),
                        sd_fs,
                        |facts| create_dynarmic_base_core(facts, CoreExecutionMode::Exact),
                    )
                })?;
                (report, false)
            }
            #[cfg(not(feature = "dynarmic"))]
            {
                return Err(String::from(
                    "`--cpu dynarmic` requires building `viberden-cli` with the `dynarmic` feature enabled",
                ));
            }
        }
        CpuBackend::VerifyBase => {
            #[cfg(feature = "dynarmic")]
            {
                let outcome = run_with_dual_hosts(dram_bytes, |host_a, host_b| {
                    execute_verify_dual_cpu_on_hosts(
                        host_a,
                        host_b,
                        raw_nro,
                        args.platform,
                        args.argv.as_deref(),
                        args.max_steps.get(),
                        sd_fs,
                        |facts| {
                            let cand = create_dynarmic_base_core(facts, CoreExecutionMode::Verify)?;
                            Ok((InterpA64::new(), cand))
                        },
                    )
                })?;
                match outcome {
                    VerifyOutcome::Matched(report) => (report, true),
                    VerifyOutcome::Diverged(div) => {
                        return Err(format_divergence_error(args, policies, sd_display, &div));
                    }
                }
            }
            #[cfg(not(feature = "dynarmic"))]
            {
                return Err(String::from(
                    "`--cpu verify-base` requires building `viberden-cli` with the `dynarmic` feature enabled",
                ));
            }
        }
    };

    if args.json {
        Ok(format_run_report_json(
            args, policies, sd_display, &report, verify_ok,
        ))
    } else {
        Ok(format_run_report_text(
            args, policies, sd_display, &report, verify_ok,
        ))
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "synthetic A64 fixture builders in unit tests use concise offset arithmetic"
)]
mod tests {
    use std::env;
    use std::fs;
    use std::num::NonZeroU64;
    use std::ops::ControlFlow;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_cpu_interp::InterpA64;
    use viberden_cpu_oracle::StateMismatch;
    use viberden_hos::homebrew::TLS_IPC_BUFFER_OFFSET;
    use viberden_hos::ipc::wire::{
        BufferDescriptorABW, BufferDescriptorX, CMIF_ALIGNMENT_WORDS, CMIF_IN_MAGIC, CommandHeader,
        CommandType, IPC_BUFFER_SIZE,
    };
    use viberden_hos::loader::nro_fixture::{SyntheticNroSpec, build_synthetic_nro};
    use viberden_hos::memory_types::{MemoryPermission, MemoryState};
    use viberden_hos::runner::StopReason;
    use viberden_hos::services::sd_fs::{MemorySdFs, NormalizedSdPath, VirtualSdFs};
    use viberden_hos::services::time::{SessionClock, TIME_SHARED_MEMORY_SIZE};
    use viberden_hos::svc_abi::GuestWordMemory;
    use viberden_hos::user_mutex::UserWordMemory;
    use viberden_host_mem::{HostCpuMemoryAdapter, NoopProducerLander};
    use viberden_memory_model::GuestMemoryAccess;
    use viberden_policy::PolicySet;
    use viberden_types::{
        ByteLen, CpuContext, CpuControlError, CpuCore, CpuEnv, CpuInterruptHandle, CpuStateError,
        GUEST_PAGE_SIZE, GuestVAddr, HaltReason, InterruptControlError, InterruptMask, Platform,
        WriterId,
    };

    use super::{
        HostMappingPublisher, PublishedTranslator, VerifyOutcome, boot_nro_guest,
        create_host_memory, execute_single_cpu_on_host, execute_verify_dual_cpu_on_hosts, run_nro,
        run_with_dual_hosts, run_with_single_host, teardown_host_memory,
    };
    use crate::args::{CpuBackend, RunArgs};
    use crate::host_sd_fs::HostSdFs;

    const TEST_DRAM_BYTES: u64 = 16 * 1024 * 1024;
    static RUN_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct RunTempDir(PathBuf);

    impl RunTempDir {
        fn new(label: &str) -> Self {
            let seq = RUN_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "viberden-cli-run-{}-{seq}-{label}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for RunTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    // Minimal AArch64 instruction encoders for synthetic NRO test programs.
    const OP_RET: u32 = 0xD65F_03C0;
    const fn op_svc(imm: u16) -> u32 {
        0xD400_0001 | ((imm as u32) << 5)
    }
    fn op_movz(rd: u32, imm16: u16, shift: u32) -> u32 {
        let hw = (shift / 16) & 3;
        0xD280_0000 | (hw << 21) | (u32::from(imm16) << 5) | (rd & 31)
    }
    fn op_movk(rd: u32, imm16: u16, shift: u32) -> u32 {
        let hw = (shift / 16) & 3;
        0xF280_0000 | (hw << 21) | (u32::from(imm16) << 5) | (rd & 31)
    }
    const fn op_mov_reg(rd: u32, rm: u32) -> u32 {
        0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31)
    }
    const fn op_mrs_tpidrro(rt: u32) -> u32 {
        0xD53B_D060 | (rt & 31)
    }
    const fn op_ldr_u32_imm(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0xB940_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }
    const fn op_str_u64_imm(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0xF900_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }
    const fn op_ldr_u64_imm(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0xF940_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }
    const fn op_add_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
        0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
    }
    const fn op_sub_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
        0xD100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
    }
    const fn op_cbnz(rt: u32, imm19_words: i32) -> u32 {
        let imm19 = imm19_words.cast_unsigned() & 0x7_FFFF;
        0xB500_0000 | (imm19 << 5) | (rt & 31)
    }

    fn emit_load_u64(insns: &mut Vec<u32>, rd: u32, val: u64) {
        insns.push(op_movz(rd, (val & 0xFFFF) as u16, 0));
        let h1 = ((val >> 16) & 0xFFFF) as u16;
        let h2 = ((val >> 32) & 0xFFFF) as u16;
        let h3 = ((val >> 48) & 0xFFFF) as u16;
        if h1 != 0 {
            insns.push(op_movk(rd, h1, 16));
        }
        if h2 != 0 {
            insns.push(op_movk(rd, h2, 32));
        }
        if h3 != 0 {
            insns.push(op_movk(rd, h3, 48));
        }
    }

    fn build_cmif_frame(
        send_pid: bool,
        buffers_x: &[BufferDescriptorX],
        buffers_a: &[BufferDescriptorABW],
        cmd_id: u32,
        raw_in: &[u8],
    ) -> [u8; IPC_BUFFER_SIZE] {
        let mut words = Vec::<u32>::new();
        words.push(0);
        words.push(0);
        if send_pid {
            words.push(1);
            words.push(0);
            words.push(0);
        }
        for x in buffers_x {
            words.extend_from_slice(&x.encode());
        }
        for a in buffers_a {
            words.extend_from_slice(&a.encode());
        }
        let raw_start = words.len();
        let pad =
            (CMIF_ALIGNMENT_WORDS - (raw_start % CMIF_ALIGNMENT_WORDS)) % CMIF_ALIGNMENT_WORDS;
        words.extend(std::iter::repeat_n(0, pad));
        let mut payload = Vec::new();
        payload.extend_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(&cmd_id.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(raw_in);
        while !payload.len().is_multiple_of(4) {
            payload.push(0);
        }
        for chunk in payload.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
        let post_pad = CMIF_ALIGNMENT_WORDS.saturating_sub(pad);
        words.extend(std::iter::repeat_n(0, post_pad));
        let data_words = u16::try_from(words.len() - raw_start).unwrap();
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: u8::try_from(buffers_x.len()).unwrap(),
            num_buf_a: u8::try_from(buffers_a.len()).unwrap(),
            num_buf_b: 0,
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: viberden_hos::ipc::wire::BufferCFlags::Disabled,
            enable_handle_descriptor: send_pid,
        };
        let [w0, w1] = hdr.encode();
        words[0] = w0;
        words[1] = w1;
        let mut out = [0u8; IPC_BUFFER_SIZE];
        for (i, &w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Emits a loop copying `256` bytes (`32 * 8`) from `[src_va]` into `[X19]` (TLS).
    fn emit_copy_256_to_tls(insns: &mut Vec<u32>, src_va: u64) {
        emit_load_u64(insns, 10, src_va);
        insns.push(op_mov_reg(11, 19)); // dst = TLS
        insns.push(op_movz(12, 32, 0)); // 32 qwords = 256 bytes
        // Loop body (4 insns): LDR X13,[X10]; STR X13,[X11]; ADD X10,#8; ADD X11,#8; SUB X12,#1; CBNZ X12,-5
        insns.push(op_ldr_u64_imm(13, 10, 0));
        insns.push(op_str_u64_imm(13, 11, 0));
        insns.push(op_add_imm(10, 10, 8));
        insns.push(op_add_imm(11, 11, 8));
        insns.push(op_sub_imm(12, 12, 1));
        insns.push(op_cbnz(12, -5));
    }

    const OFF_DEBUG: u64 = 0x000;
    const OFF_PORT: u64 = 0x020;
    const OFF_PAYLOAD: u64 = 0x040;
    const OFF_SD_PATH: u64 = 0x080;
    const OFF_F_SM_INIT: u64 = 0x400;
    const OFF_F_SM_GET: u64 = 0x500;
    const OFF_F_OPEN_SD: u64 = 0x600;
    const OFF_F_CREATE_FILE: u64 = 0x700;
    const OFF_F_OPEN_FILE: u64 = 0x800;
    const OFF_F_WRITE_FILE: u64 = 0x900;

    fn build_exercise_rodata(ro_va: u64) -> Vec<u8> {
        let debug_msg = b"hello-viberden";
        let port_name = b"sm:\0";
        let mut sd_path_bytes = [0u8; 0x301];
        sd_path_bytes[..9].copy_from_slice(b"/diag.txt");
        let payload_bytes = b"ok-from-nro";

        let f_sm_init = build_cmif_frame(true, &[], &[], 0, &0_u64.to_le_bytes());
        let mut fsp_name = [0u8; 8];
        fsp_name[..7].copy_from_slice(b"fsp-srv");
        let f_sm_get = build_cmif_frame(false, &[], &[], 1, &fsp_name);
        let f_open_sd = build_cmif_frame(false, &[], &[], 18, &[]);
        let mut create_raw = [0u8; 16];
        // CreateFile raw_in: [option: u32 (0=None), pad: u32, size: i64].
        create_raw[8..16]
            .copy_from_slice(&i64::try_from(payload_bytes.len()).unwrap().to_le_bytes());
        let f_create_file = build_cmif_frame(
            false,
            &[BufferDescriptorX {
                size: 0x301,
                counter: 0,
                address: ro_va + OFF_SD_PATH,
            }],
            &[],
            0,
            &create_raw,
        );
        let f_open_file = build_cmif_frame(
            false,
            &[BufferDescriptorX {
                size: 0x301,
                counter: 0,
                address: ro_va + OFF_SD_PATH,
            }],
            &[],
            8,
            &7_u32.to_le_bytes(),
        );
        let mut write_raw = [0u8; 24];
        write_raw[0..4].copy_from_slice(&1_u32.to_le_bytes());
        write_raw[8..16].copy_from_slice(&0_u64.to_le_bytes());
        write_raw[16..24].copy_from_slice(&(payload_bytes.len() as u64).to_le_bytes());
        let f_write_file = build_cmif_frame(
            false,
            &[],
            &[BufferDescriptorABW {
                size: payload_bytes.len() as u64,
                address: ro_va + OFF_PAYLOAD,
                flags: 0,
            }],
            1,
            &write_raw,
        );

        let mut rodata = vec![0u8; 0xA00];
        rodata[OFF_DEBUG as usize..OFF_DEBUG as usize + debug_msg.len()].copy_from_slice(debug_msg);
        rodata[OFF_PORT as usize..OFF_PORT as usize + port_name.len()].copy_from_slice(port_name);
        rodata[OFF_PAYLOAD as usize..OFF_PAYLOAD as usize + payload_bytes.len()]
            .copy_from_slice(payload_bytes);
        rodata[OFF_SD_PATH as usize..OFF_SD_PATH as usize + sd_path_bytes.len()]
            .copy_from_slice(&sd_path_bytes);
        rodata[OFF_F_SM_INIT as usize..OFF_F_SM_INIT as usize + 256].copy_from_slice(&f_sm_init);
        rodata[OFF_F_SM_GET as usize..OFF_F_SM_GET as usize + 256].copy_from_slice(&f_sm_get);
        rodata[OFF_F_OPEN_SD as usize..OFF_F_OPEN_SD as usize + 256].copy_from_slice(&f_open_sd);
        rodata[OFF_F_CREATE_FILE as usize..OFF_F_CREATE_FILE as usize + 256]
            .copy_from_slice(&f_create_file);
        rodata[OFF_F_OPEN_FILE as usize..OFF_F_OPEN_FILE as usize + 256]
            .copy_from_slice(&f_open_file);
        rodata[OFF_F_WRITE_FILE as usize..OFF_F_WRITE_FILE as usize + 256]
            .copy_from_slice(&f_write_file);
        rodata
    }

    /// Builds a realistic synthetic NRO exercising debug output, tick, heap growth, `sm:` +
    /// `fsp-srv` SD write, handle close, and clean `RET` -> exit trampoline `svcExitProcess`.
    fn build_full_exercise_nro() -> Vec<u8> {
        let base_va: u64 = viberden_hos::HOS_ASLR_START_39;
        let ro_va = base_va + 0x1000;
        let rodata = build_exercise_rodata(ro_va);

        let mut insns = Vec::new();
        insns.push(op_mrs_tpidrro(19));

        emit_load_u64(&mut insns, 0, ro_va + OFF_DEBUG);
        insns.push(op_movz(1, 14, 0));
        insns.push(op_svc(0x27));

        insns.push(op_svc(0x1E));
        insns.push(op_mov_reg(20, 0));

        emit_load_u64(&mut insns, 1, 0x20_0000);
        insns.push(op_svc(0x01));
        insns.push(op_str_u64_imm(20, 1, 0));

        emit_load_u64(&mut insns, 1, ro_va + OFF_PORT);
        insns.push(op_svc(0x1F));
        insns.push(op_mov_reg(21, 1));

        emit_copy_256_to_tls(&mut insns, ro_va + OFF_F_SM_INIT);
        insns.push(op_mov_reg(0, 21));
        insns.push(op_svc(0x21));

        emit_copy_256_to_tls(&mut insns, ro_va + OFF_F_SM_GET);
        insns.push(op_mov_reg(0, 21));
        insns.push(op_svc(0x21));
        insns.push(op_ldr_u32_imm(22, 19, 12));

        emit_copy_256_to_tls(&mut insns, ro_va + OFF_F_OPEN_SD);
        insns.push(op_mov_reg(0, 22));
        insns.push(op_svc(0x21));
        insns.push(op_ldr_u32_imm(23, 19, 12));

        emit_copy_256_to_tls(&mut insns, ro_va + OFF_F_CREATE_FILE);
        insns.push(op_mov_reg(0, 23));
        insns.push(op_svc(0x21));

        emit_copy_256_to_tls(&mut insns, ro_va + OFF_F_OPEN_FILE);
        insns.push(op_mov_reg(0, 23));
        insns.push(op_svc(0x21));
        insns.push(op_ldr_u32_imm(24, 19, 12));

        emit_copy_256_to_tls(&mut insns, ro_va + OFF_F_WRITE_FILE);
        insns.push(op_mov_reg(0, 24));
        insns.push(op_svc(0x21));

        for reg in [24, 23, 22, 21] {
            insns.push(op_mov_reg(0, reg));
            insns.push(op_svc(0x16));
        }

        insns.push(OP_RET);

        let spec = SyntheticNroSpec {
            text_insns: &insns,
            rodata: &rodata,
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0xA5; 32],
        };
        let (bytes, layout) = build_synthetic_nro(&spec).unwrap();
        assert_eq!(layout.rodata_offset, 0x1000);
        bytes
    }

    #[test]
    fn synthetic_nro_runs_end_to_end_in_interp_with_host_sd_and_json() {
        let tmp = RunTempDir::new("interp_e2e");
        let nro_bytes = build_full_exercise_nro();
        let nro_path = tmp.0.join("diag.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();

        let sd_dir = tmp.0.join("sd");
        fs::create_dir_all(&sd_dir).unwrap();

        let args = RunArgs {
            nro_path: nro_path.clone(),
            cpu: CpuBackend::Interp,
            sd_dir: Some(sd_dir.clone()),
            argv: Some(String::from("diag --test")),
            max_steps: NonZeroU64::new(100_000).unwrap(),
            platform: Platform::Switch1,
            json: false,
        };
        let text = run_nro(&args, Ok(None)).unwrap();
        assert!(text.contains("VibeRden build="));
        assert!(text.contains("platform=switch1 cpu_backend=interp"));
        assert!(text.contains("stop_reason: process_exited\n"));
        assert!(text.contains("debug[0]: hello-viberden\n"));
        assert_eq!(fs::read(sd_dir.join("diag.txt")).unwrap(), b"ok-from-nro");

        // Also verify --json output on a clean SD directory.
        let sd_json = tmp.0.join("sd_json");
        fs::create_dir_all(&sd_json).unwrap();
        let json_args = RunArgs {
            sd_dir: Some(sd_json.clone()),
            json: true,
            ..args
        };
        let json = run_nro(&json_args, Ok(None)).unwrap();
        assert!(json.starts_with("{\"build_info\":"));
        assert!(json.contains("\"stop_reason\":\"process_exited\""));
        assert!(json.contains("\"debug_strings\":[\"hello-viberden\"]"));
        assert_eq!(fs::read(sd_json.join("diag.txt")).unwrap(), b"ok-from-nro");
    }

    #[cfg(feature = "dynarmic")]
    #[test]
    fn synthetic_nro_runs_end_to_end_in_dynarmic_and_verify_base() {
        let tmp = RunTempDir::new("dynarmic_verify_e2e");
        let nro_bytes = build_full_exercise_nro();
        let nro_path = tmp.0.join("diag.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();

        // 1. `--cpu dynarmic`
        let sd_dyn = tmp.0.join("sd_dyn");
        fs::create_dir_all(&sd_dyn).unwrap();
        let dyn_args = RunArgs {
            nro_path: nro_path.clone(),
            cpu: CpuBackend::Dynarmic,
            sd_dir: Some(sd_dyn.clone()),
            argv: None,
            max_steps: NonZeroU64::new(100_000).unwrap(),
            platform: Platform::Switch1,
            json: false,
        };
        let dyn_text = run_nro(&dyn_args, Ok(None)).unwrap();
        assert!(dyn_text.contains("cpu_backend=dynarmic"));
        assert!(dyn_text.contains("stop_reason: process_exited\n"));
        assert!(dyn_text.contains("debug[0]: hello-viberden\n"));
        assert_eq!(fs::read(sd_dyn.join("diag.txt")).unwrap(), b"ok-from-nro");

        // 2. `--cpu verify-base` with `--sd-dir` (single kernel -> exactly 1 SD write, 0 divergences)
        let sd_ver = tmp.0.join("sd_ver");
        fs::create_dir_all(&sd_ver).unwrap();
        let ver_args = RunArgs {
            nro_path,
            cpu: CpuBackend::VerifyBase,
            sd_dir: Some(sd_ver.clone()),
            argv: None,
            max_steps: NonZeroU64::new(100_000).unwrap(),
            platform: Platform::Switch1,
            json: true,
        };
        let ver_json = run_nro(&ver_args, Ok(None)).unwrap();
        assert!(ver_json.contains("\"cpu_backend\":\"verify-base\""));
        assert!(ver_json.contains("\"stop_reason\":\"process_exited\""));
        assert!(ver_json.contains("\"verify\":{\"status\":\"ok\""));
        assert_eq!(fs::read(sd_ver.join("diag.txt")).unwrap(), b"ok-from-nro");
    }

    #[test]
    fn host_memory_hle_service_writer_handles_tls_query_mutex_and_time_shmem_zero_mismatch() {
        let host = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let mut publisher = HostMappingPublisher::new(&host);
            let nro_bytes = build_full_exercise_nro();
            let booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();

            // Verify boot-once `time` shared memory (0x1000 B) landed under HleService(0).
            let mut time_readback = vec![0u8; TIME_SHARED_MEMORY_SIZE];
            host.read_physical_bytes(booted.time_shmem_paddr, &mut time_readback)
                .unwrap();
            assert_eq!(time_readback, SessionClock::new().encode_shared_memory());

            // Open dedicated HleService(0) guard and write TLS, QueryMemory-sized buffer, and
            // user-mutex word through GuestWordMemory.
            let mut hle = host.open_producer_view(WriterId::HleService(0)).unwrap();
            let tls_va = booted.plan.tls_va;
            let ipc_va = tls_va
                .checked_add(ByteLen::new(TLS_IPC_BUFFER_OFFSET as u64))
                .unwrap();
            hle.write_bytes(ipc_va, WriterId::HleService(0), &[0x11, 0x22, 0x33, 0x44])
                .unwrap();

            // Write 40-byte QueryMemory output into stack page under HleService(0).
            let qm_va = booted.plan.stack_base_va;
            hle.write_bytes(qm_va, WriterId::HleService(0), &[0x5A; 40])
                .unwrap();

            // User-mutex CAS via GuestWordMemory under HleService(0).
            let mutex_va = booted
                .plan
                .stack_base_va
                .checked_add(ByteLen::new(0x100))
                .unwrap();
            {
                let mut word_mem = GuestWordMemory::new(&mut hle);
                assert_eq!(word_mem.load_u32(mutex_va), Ok(0));
                assert_eq!(
                    word_mem.compare_exchange_u32(mutex_va, 0, 0x0001_0001),
                    Ok(Ok(0))
                );
                assert_eq!(word_mem.load_u32(mutex_va), Ok(0x0001_0001));
            }

            // Confirm every recorded write-log entry is attributed to HleService(0) with zero
            // WriterMismatch or rejections.
            let mut writers_seen = Vec::new();
            let _ = host
                .drain_write_log(|entry| {
                    writers_seen.push(entry.writer);
                    ControlFlow::Continue(())
                })
                .unwrap();
            assert_ne!(writers_seen, [] as [WriterId; 0]);
            assert!(writers_seen.iter().all(|&w| w == WriterId::HleService(0)));

            // Map a dummy MemoryState::Io/Normal page check on booted kernel still valid.
            let (info, _page_info) = booted.kernel.page_table().query_memory(booted.plan.tls_va);
            assert_eq!(info.state(), Some(MemoryState::ThreadLocal));
            assert_eq!(info.permission, MemoryPermission::READ_WRITE);
            assert_eq!(info.size, ByteLen::new(GUEST_PAGE_SIZE));
        }
        teardown_host_memory(&host).unwrap();
    }

    type TestEnv<'h> = HostCpuMemoryAdapter<'h, PublishedTranslator, NoopProducerLander>;

    struct CorruptAtSpOnStep {
        inner: InterpA64,
        step: u32,
        target_step: u32,
        corrupt_byte: u8,
    }

    impl<'h> CpuCore<TestEnv<'h>> for CorruptAtSpOnStep {
        fn run(&mut self, env: &mut TestEnv<'h>) -> HaltReason {
            self.inner.run(env)
        }
        fn step(&mut self, env: &mut TestEnv<'h>) -> HaltReason {
            self.step = self.step.saturating_add(1);
            let halt = self.inner.step(env);
            if self.step == self.target_step {
                let sp = <InterpA64 as CpuCore<TestEnv<'h>>>::context(&self.inner)
                    .unwrap()
                    .sp;
                let _ = env.write_u8(GuestVAddr::new(sp), self.corrupt_byte);
            }
            halt
        }
        fn context(&self) -> Result<CpuContext, CpuStateError> {
            <InterpA64 as CpuCore<TestEnv<'h>>>::context(&self.inner)
        }
        fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
            <InterpA64 as CpuCore<TestEnv<'h>>>::set_context(&mut self.inner, ctx)
        }
        fn set_tpidrro_el0(&mut self, value: u64) -> Result<(), CpuStateError> {
            <InterpA64 as CpuCore<TestEnv<'h>>>::set_tpidrro_el0(&mut self.inner, value)
        }
        fn interrupt_handle(&self) -> CpuInterruptHandle {
            <InterpA64 as CpuCore<TestEnv<'h>>>::interrupt_handle(&self.inner)
        }
        fn take_interrupt(
            &mut self,
            mask: InterruptMask,
        ) -> Result<InterruptMask, InterruptControlError> {
            <InterpA64 as CpuCore<TestEnv<'h>>>::take_interrupt(&mut self.inner, mask)
        }
        fn invalidate_cache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            <InterpA64 as CpuCore<TestEnv<'h>>>::invalidate_cache_range(&mut self.inner, addr, len)
        }
        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            <InterpA64 as CpuCore<TestEnv<'h>>>::clear_cache(&mut self.inner)
        }
        fn clear_exclusive_state(&mut self, env: &mut TestEnv<'h>) -> Result<(), CpuControlError> {
            self.inner.clear_exclusive_state(env)
        }
    }

    #[test]
    fn verify_base_detects_different_value_written_to_same_guest_address() {
        // Program:
        //   MOVZ X2, #0x42
        //   SUB  SP, SP, #16
        //   STR  X2, [SP, #0]
        //   RET
        // Both cores store to the exact same guest address (`SP`), while candidate corrupts the
        // low byte to `0x99` instead of `0x42`.
        let insns = [
            op_movz(2, 0x0042, 0),
            op_sub_imm(31, 31, 16),
            op_str_u64_imm(2, 31, 0),
            OP_RET,
        ];
        let spec = SyntheticNroSpec {
            text_insns: &insns,
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: false,
            build_id: [0x11; 32],
        };
        let (nro_bytes, _) = build_synthetic_nro(&spec).unwrap();

        // Step 1: B +0x80 (NRO header entry branch)
        // Step 2: MOVZ X2, #0x42
        // Step 3: SUB SP, SP, #16
        // Step 4: STR X2, [SP, #0]
        let outcome = run_with_dual_hosts(TEST_DRAM_BYTES, |host_a, host_b| {
            execute_verify_dual_cpu_on_hosts(
                host_a,
                host_b,
                &nro_bytes,
                Platform::Switch1,
                None,
                64,
                Box::new(MemorySdFs::new()),
                |_facts| {
                    Ok((
                        InterpA64::new(),
                        CorruptAtSpOnStep {
                            inner: InterpA64::new(),
                            step: 0,
                            target_step: 4,
                            corrupt_byte: 0x99,
                        },
                    ))
                },
            )
        })
        .unwrap();

        let VerifyOutcome::Diverged(div) = outcome else {
            panic!("expected RAM-byte divergence, got {outcome:?}");
        };
        assert_eq!(div.step_index, 4);
        assert!(div.opcode.is_some());
        let ram_mismatch = div
            .report
            .mismatches
            .iter()
            .find_map(|m| match *m {
                StateMismatch::RamByte {
                    addr,
                    reference,
                    candidate,
                } => Some((addr, reference, candidate)),
                _ => None,
            })
            .expect("expected StateMismatch::RamByte");
        assert_eq!(ram_mismatch.1, Some(0x42));
        assert_eq!(ram_mismatch.2, Some(0x99));
        assert_ne!(ram_mismatch.0.get(), 0);

        // Also exercise the `VerifyOutcome::Matched(report)` path with two matching `InterpA64`
        // cores so `--no-default-features` builds test both `VerifyOutcome` variants.
        let matched = run_with_dual_hosts(TEST_DRAM_BYTES, |host_a, host_b| {
            execute_verify_dual_cpu_on_hosts(
                host_a,
                host_b,
                &nro_bytes,
                Platform::Switch1,
                None,
                64,
                Box::new(MemorySdFs::new()),
                |_facts| Ok((InterpA64::new(), InterpA64::new())),
            )
        })
        .unwrap();
        let VerifyOutcome::Matched(rep) = matched else {
            panic!("expected VerifyOutcome::Matched, got {matched:?}");
        };
        assert_eq!(rep.stop_reason, StopReason::ProcessExited);
    }

    #[test]
    fn memory_sd_fs_is_used_when_sd_dir_omitted_and_single_cpu_succeeds() {
        let nro_bytes = build_full_exercise_nro();
        let report = run_with_single_host(TEST_DRAM_BYTES, |host| {
            execute_single_cpu_on_host(
                host,
                &nro_bytes,
                Platform::Switch1,
                None,
                100_000,
                Box::new(MemorySdFs::new()),
                |_facts| Ok(InterpA64::new()),
            )
        })
        .unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.debug_strings, vec![String::from("hello-viberden")]);
        assert!(report.total_steps > 0);
        assert!(report.total_ticks > 0);

        // Smoke-check HostSdFs direct check and PolicySet default formatting.
        let tmp = RunTempDir::new("sd_check");
        let mut host_sd = HostSdFs::new(&tmp.0).unwrap();
        let p = NormalizedSdPath::parse_str("/ping.txt").unwrap();
        host_sd.create_file(&p, 0).unwrap();
        assert_ne!(PolicySet::default().format_effective_log(), "");
    }

    #[test]
    fn e2e_all_three_micro_nros_run_interp_and_inspect_cleanly() {
        use viberden_hos::loader::nro_fixture::{
            MICRO_NRO_NXDIAG_REPORT_BYTES, MICRO_NRO_SYSINFO_DEBUG_MSG,
            micro_nro_multithread_mutex, micro_nro_nxdiag_sd_export, micro_nro_sysinfo_debug,
        };

        let tmp = RunTempDir::new("w3_micro_nros_interp");

        // 1. micro_nro_sysinfo_debug (--cpu interp)
        let sysinfo_bytes = micro_nro_sysinfo_debug().unwrap();
        let sysinfo_path = tmp.0.join("sysinfo.nro");
        fs::write(&sysinfo_path, &sysinfo_bytes).unwrap();
        let sysinfo_out = run_nro(
            &RunArgs {
                nro_path: sysinfo_path,
                cpu: CpuBackend::Interp,
                sd_dir: None,
                argv: None,
                max_steps: NonZeroU64::new(100_000).unwrap(),
                platform: Platform::Switch1,
                json: false,
            },
            Ok(None),
        )
        .unwrap();
        assert!(sysinfo_out.contains("stop_reason: process_exited\n"));
        assert!(sysinfo_out.contains(&format!("debug[0]: {MICRO_NRO_SYSINFO_DEBUG_MSG}\n")));

        // 2. micro_nro_nxdiag_sd_export (--cpu interp + empty --sd-dir + inspect cross-check)
        let nxdiag_bytes = micro_nro_nxdiag_sd_export().unwrap();
        let inspected = crate::inspect::inspect_bytes(&nxdiag_bytes).unwrap();
        let crate::inspect::InspectReport::Nro(nro_rep) = inspected else {
            panic!("expected NRO inspect report, got {inspected:?}");
        };
        assert!(nro_rep.heuristic_static_rodata_scan);
        assert!(
            nro_rep.services.iter().any(|s| s.name == "sm:"),
            "expected sm: in rodata scan: {:?}",
            nro_rep.services
        );

        let nxdiag_path = tmp.0.join("nxdiag_sim.nro");
        fs::write(&nxdiag_path, &nxdiag_bytes).unwrap();
        let sd_dir = tmp.0.join("sd_nxdiag_interp");
        fs::create_dir_all(&sd_dir).unwrap();
        let nxdiag_out = run_nro(
            &RunArgs {
                nro_path: nxdiag_path,
                cpu: CpuBackend::Interp,
                sd_dir: Some(sd_dir.clone()),
                argv: None,
                max_steps: NonZeroU64::new(200_000).unwrap(),
                platform: Platform::Switch1,
                json: false,
            },
            Ok(None),
        )
        .unwrap();
        assert!(nxdiag_out.contains("stop_reason: process_exited\n"));
        let report_path = sd_dir.join("nxdiag").join("report.json");
        assert_eq!(
            fs::read(&report_path).unwrap(),
            MICRO_NRO_NXDIAG_REPORT_BYTES
        );
        let dir_entries: Vec<_> = fs::read_dir(sd_dir.join("nxdiag"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(dir_entries, vec!["report.json"]);

        // 3. micro_nro_multithread_mutex (--cpu interp)
        let mt_bytes = micro_nro_multithread_mutex().unwrap();
        let mt_path = tmp.0.join("mt_mutex.nro");
        fs::write(&mt_path, &mt_bytes).unwrap();
        let mt_out = run_nro(
            &RunArgs {
                nro_path: mt_path,
                cpu: CpuBackend::Interp,
                sd_dir: None,
                argv: None,
                max_steps: NonZeroU64::new(200_000).unwrap(),
                platform: Platform::Switch1,
                json: false,
            },
            Ok(None),
        )
        .unwrap();
        assert!(mt_out.contains("stop_reason: process_exited\n"));
    }

    #[cfg(feature = "dynarmic")]
    #[test]
    fn e2e_all_three_micro_nros_run_dynarmic_and_verify_base_with_zero_divergences() {
        use viberden_hos::loader::nro_fixture::{
            MICRO_NRO_NXDIAG_REPORT_BYTES, MICRO_NRO_SYSINFO_DEBUG_MSG,
            micro_nro_multithread_mutex, micro_nro_nxdiag_sd_export, micro_nro_sysinfo_debug,
        };

        let tmp = RunTempDir::new("w3_micro_nros_verify");

        // 1. micro_nro_sysinfo_debug (dynarmic + verify-base)
        let sysinfo_path = tmp.0.join("sysinfo.nro");
        fs::write(&sysinfo_path, micro_nro_sysinfo_debug().unwrap()).unwrap();
        for backend in [CpuBackend::Dynarmic, CpuBackend::VerifyBase] {
            let out = run_nro(
                &RunArgs {
                    nro_path: sysinfo_path.clone(),
                    cpu: backend,
                    sd_dir: None,
                    argv: None,
                    max_steps: NonZeroU64::new(100_000).unwrap(),
                    platform: Platform::Switch1,
                    json: true,
                },
                Ok(None),
            )
            .unwrap();
            assert!(out.contains("\"stop_reason\":\"process_exited\""));
            assert!(out.contains(&format!("\"{MICRO_NRO_SYSINFO_DEBUG_MSG}\"")));
            if backend == CpuBackend::VerifyBase {
                assert!(out.contains("\"verify\":{\"status\":\"ok\""));
            }
        }

        // 2. micro_nro_nxdiag_sd_export (dynarmic + verify-base from EMPTY --sd-dir)
        let nxdiag_path = tmp.0.join("nxdiag_sim.nro");
        fs::write(&nxdiag_path, micro_nro_nxdiag_sd_export().unwrap()).unwrap();
        for (idx, backend) in [CpuBackend::Dynarmic, CpuBackend::VerifyBase]
            .into_iter()
            .enumerate()
        {
            let sd_dir = tmp.0.join(format!("sd_nxdiag_{idx}"));
            fs::create_dir_all(&sd_dir).unwrap();
            let out = run_nro(
                &RunArgs {
                    nro_path: nxdiag_path.clone(),
                    cpu: backend,
                    sd_dir: Some(sd_dir.clone()),
                    argv: None,
                    max_steps: NonZeroU64::new(200_000).unwrap(),
                    platform: Platform::Switch1,
                    json: true,
                },
                Ok(None),
            )
            .unwrap();
            assert!(out.contains("\"stop_reason\":\"process_exited\""));
            if backend == CpuBackend::VerifyBase {
                assert!(out.contains("\"verify\":{\"status\":\"ok\""));
            }
            let report_path = sd_dir.join("nxdiag").join("report.json");
            assert_eq!(
                fs::read(&report_path).unwrap(),
                MICRO_NRO_NXDIAG_REPORT_BYTES
            );
            let dir_entries: Vec<_> = fs::read_dir(sd_dir.join("nxdiag"))
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect();
            assert_eq!(dir_entries, vec!["report.json"]);
        }

        // 3. micro_nro_multithread_mutex (dynarmic + verify-base)
        let mt_path = tmp.0.join("mt_mutex.nro");
        fs::write(&mt_path, micro_nro_multithread_mutex().unwrap()).unwrap();
        for backend in [CpuBackend::Dynarmic, CpuBackend::VerifyBase] {
            let out = run_nro(
                &RunArgs {
                    nro_path: mt_path.clone(),
                    cpu: backend,
                    sd_dir: None,
                    argv: None,
                    max_steps: NonZeroU64::new(200_000).unwrap(),
                    platform: Platform::Switch1,
                    json: true,
                },
                Ok(None),
            )
            .unwrap();
            assert!(out.contains("\"stop_reason\":\"process_exited\""));
            if backend == CpuBackend::VerifyBase {
                assert!(out.contains("\"verify\":{\"status\":\"ok\""));
            }
        }
    }

    #[test]
    fn max_nro_file_bytes_and_read_bounded_reader_enforce_exact_limit() {
        use std::io::Cursor;

        assert_eq!(super::MAX_NRO_FILE_BYTES, 256 * 1024 * 1024);
        let label = PathBuf::from("test.nro");

        let under = super::read_bounded_reader(Cursor::new(vec![0xAB; 7]), 8, &label).unwrap();
        assert_eq!(under.len(), 7);

        let exact = super::read_bounded_reader(Cursor::new(vec![0xCD; 8]), 8, &label).unwrap();
        assert_eq!(exact.len(), 8);

        let over_one = super::read_bounded_reader(Cursor::new(vec![0xEF; 9]), 8, &label);
        assert!(over_one.is_err());

        let over_many = super::read_bounded_reader(Cursor::new(vec![0x11; 20]), 8, &label);
        assert!(over_many.is_err());

        let tmp = RunTempDir::new("bounded_nro");
        let file_path = tmp.0.join("small.nro");
        fs::write(&file_path, b"NRO0").unwrap();
        assert_eq!(super::read_bounded_nro(&file_path).unwrap(), b"NRO0");
    }

    #[test]
    fn published_translator_prepare_batch_find_va_and_translate_range_errors() {
        use viberden_hos::published_table::{MappingChangeBatch, VaMappingUpdate};
        use viberden_types::{GuestPAddr, MappingEpoch};

        let translator = PublishedTranslator::new(MappingEpoch::new(5));

        // Epoch regression must fail even with no VA updates.
        let regressed = MappingChangeBatch {
            new_epoch: MappingEpoch::new(4),
            physical_stamps: Vec::new(),
            va_updates: Vec::new(),
        };
        assert!(translator.prepare_batch(&regressed).is_err());

        // Same epoch with empty VA updates is a valid no-op batch.
        let noop_same = MappingChangeBatch {
            new_epoch: MappingEpoch::new(5),
            physical_stamps: Vec::new(),
            va_updates: Vec::new(),
        };
        assert!(translator.prepare_batch(&noop_same).is_ok());

        // Same epoch with non-empty VA updates must fail.
        let non_empty_same = MappingChangeBatch {
            new_epoch: MappingEpoch::new(5),
            physical_stamps: Vec::new(),
            va_updates: vec![VaMappingUpdate::Unmap {
                va_start: GuestVAddr::new(0x1000),
                len: ByteLen::new(0x1000),
            }],
        };
        assert!(translator.prepare_batch(&non_empty_same).is_err());

        // Valid Unmap on newer epoch succeeds; overflowing Unmap fails.
        let ok_unmap = MappingChangeBatch {
            new_epoch: MappingEpoch::new(6),
            physical_stamps: Vec::new(),
            va_updates: vec![VaMappingUpdate::Unmap {
                va_start: GuestVAddr::new(0x1000),
                len: ByteLen::new(0x1000),
            }],
        };
        assert!(translator.prepare_batch(&ok_unmap).is_ok());

        let overflow_unmap = MappingChangeBatch {
            new_epoch: MappingEpoch::new(6),
            physical_stamps: Vec::new(),
            va_updates: vec![VaMappingUpdate::Unmap {
                va_start: GuestVAddr::new(u64::MAX),
                len: ByteLen::new(0x1000),
            }],
        };
        assert!(translator.prepare_batch(&overflow_unmap).is_err());

        // Map VA overflow (PA valid) and PA overflow (VA valid) must both fail.
        let va_overflow_map = MappingChangeBatch {
            new_epoch: MappingEpoch::new(6),
            physical_stamps: Vec::new(),
            va_updates: vec![VaMappingUpdate::Map {
                va_start: GuestVAddr::new(u64::MAX),
                paddr: GuestPAddr::new(0x2000),
                len: ByteLen::new(0x1000),
                perms: MemoryPermission::READ_WRITE,
            }],
        };
        assert!(translator.prepare_batch(&va_overflow_map).is_err());

        let pa_overflow_map = MappingChangeBatch {
            new_epoch: MappingEpoch::new(6),
            physical_stamps: Vec::new(),
            va_updates: vec![VaMappingUpdate::Map {
                va_start: GuestVAddr::new(0x8000_0000),
                paddr: GuestPAddr::new(u64::MAX),
                len: ByteLen::new(0x1000),
                perms: MemoryPermission::READ_WRITE,
            }],
        };
        assert!(translator.prepare_batch(&pa_overflow_map).is_err());
    }

    #[test]
    fn published_translator_find_va_for_paddr_and_translate_range_errors() {
        use viberden_hos::published_table::{MappingChangeBatch, VaMappingUpdate};
        use viberden_host_mem::GuestAddressTranslator;
        use viberden_memory_model::GuestAccessError;
        use viberden_types::{GuestPAddr, MappingEpoch};

        let translator = PublishedTranslator::new(MappingEpoch::new(5));

        // Apply a valid mapping `[0x8000_0000, +0x2000) -> PA [0x2000, 0x4000)`.
        let valid_map = MappingChangeBatch {
            new_epoch: MappingEpoch::new(6),
            physical_stamps: Vec::new(),
            va_updates: vec![VaMappingUpdate::Map {
                va_start: GuestVAddr::new(0x8000_0000),
                paddr: GuestPAddr::new(0x2000),
                len: ByteLen::new(0x2000),
                perms: MemoryPermission::READ_WRITE,
            }],
        };
        {
            let mut guard = translator.prepare_batch(&valid_map).unwrap();
            guard.apply_batch(&valid_map).unwrap();
        }

        // `find_va_for_paddr` boundaries: before start, start, middle, end-1, end, after end.
        assert_eq!(translator.find_va_for_paddr(GuestPAddr::new(0x1FFF)), None);
        assert_eq!(
            translator.find_va_for_paddr(GuestPAddr::new(0x2000)),
            Some(GuestVAddr::new(0x8000_0000))
        );
        assert_eq!(
            translator.find_va_for_paddr(GuestPAddr::new(0x2500)),
            Some(GuestVAddr::new(0x8000_0500))
        );
        assert_eq!(
            translator.find_va_for_paddr(GuestPAddr::new(0x3FFF)),
            Some(GuestVAddr::new(0x8000_1FFF))
        );
        assert_eq!(translator.find_va_for_paddr(GuestPAddr::new(0x4000)), None);
        assert_eq!(translator.find_va_for_paddr(GuestPAddr::new(0x5000)), None);

        // `translate_range` maps PageTableError::AddressOverflow and Unmapped explicitly.
        let mut segs = Vec::new();
        let overflow_err = translator
            .translate_range(
                GuestVAddr::new(u64::MAX - 0x10),
                ByteLen::new(0x100),
                &mut segs,
            )
            .unwrap_err();
        assert!(matches!(
            overflow_err,
            GuestAccessError::AddressOverflow { .. }
        ));

        let unmapped_err = translator
            .translate_range(
                GuestVAddr::new(0x9000_0000),
                ByteLen::new(0x1000),
                &mut segs,
            )
            .unwrap_err();
        assert!(matches!(unmapped_err, GuestAccessError::Unmapped { .. }));
    }

    #[test]
    fn physical_allocator_enforces_exact_capacity_boundary() {
        use viberden_types::GuestPAddr;

        let mut alloc = super::PhysicalAllocator::new(0x2000);
        assert_eq!(alloc.alloc(ByteLen::new(0)), None);
        assert_eq!(alloc.alloc(ByteLen::new(0x1000)), Some(GuestPAddr::new(0)));
        // Exact remaining capacity (`end == limit`) must succeed.
        assert_eq!(
            alloc.alloc(ByteLen::new(0x1000)),
            Some(GuestPAddr::new(0x1000))
        );
        // Any further allocation (`end > limit`) must fail.
        assert_eq!(alloc.alloc(ByteLen::new(0x1000)), None);
    }

    #[test]
    fn convert_icache_ops_maps_all_cases() {
        use viberden_hos::runner::IcacheDrain;
        use viberden_host_mem::PendingIcacheOp;

        assert_eq!(super::convert_icache_ops(false, &[]), IcacheDrain::None);
        assert_eq!(super::convert_icache_ops(true, &[]), IcacheDrain::ClearAll);
        assert_eq!(
            super::convert_icache_ops(
                false,
                &[PendingIcacheOp::Range {
                    start: GuestVAddr::new(0x1000),
                    len: ByteLen::new(64),
                }]
            ),
            IcacheDrain::Ranges(vec![(GuestVAddr::new(0x1000), ByteLen::new(64))])
        );
        assert_eq!(
            super::convert_icache_ops(
                false,
                &[
                    PendingIcacheOp::Range {
                        start: GuestVAddr::new(0x1000),
                        len: ByteLen::new(64),
                    },
                    PendingIcacheOp::InvalidateAll,
                ]
            ),
            IcacheDrain::ClearAll
        );
    }

    #[test]
    fn host_runner_env_exercises_all_cpu_and_guest_env_methods() {
        use viberden_hos::runner::{GuestRunnerEnv, IcacheDrain};
        use viberden_types::{DataCacheOp, InstructionCacheOp};

        let host = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let mut publisher = HostMappingPublisher::new(&host);
            let nro_bytes = build_full_exercise_nro();
            let booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();

            let stack_va = booted.plan.stack_base_va;
            let code_va = booted.plan.nro_plan.segments[0].va;
            let mut env = super::HostRunnerEnv::new(&host, 19_200_000).unwrap();

            // Basic read/write for u8, u16, u128.
            env.write_u8(stack_va, 0xA5).unwrap();
            assert_eq!(env.read_u8(stack_va).unwrap(), 0xA5);

            let addr16 = stack_va.checked_add(ByteLen::new(0x10)).unwrap();
            env.write_u16(addr16, 0xBEEF).unwrap();
            assert_eq!(env.read_u16(addr16).unwrap(), 0xBEEF);

            let addr128 = stack_va.checked_add(ByteLen::new(0x20)).unwrap();
            let wide_val: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
            env.write_u128(addr128, wide_val).unwrap();
            assert_eq!(env.read_u128(addr128).unwrap(), wide_val);

            // Exclusive read/write (both success=true and mismatch=false) for u8/u16/u32/u64/u128.
            assert_eq!(env.read_exclusive_u8(stack_va).unwrap(), 0xA5);
            assert!(env.write_exclusive_u8(stack_va, 0x5A, 0xA5).unwrap());
            assert_eq!(env.read_u8(stack_va).unwrap(), 0x5A);
            assert_eq!(env.read_exclusive_u8(stack_va).unwrap(), 0x5A);
            assert!(!env.write_exclusive_u8(stack_va, 0x11, 0xFF).unwrap());

            assert_eq!(env.read_exclusive_u16(addr16).unwrap(), 0xBEEF);
            assert!(env.write_exclusive_u16(addr16, 0xCAFE, 0xBEEF).unwrap());
            assert_eq!(env.read_u16(addr16).unwrap(), 0xCAFE);
            assert_eq!(env.read_exclusive_u16(addr16).unwrap(), 0xCAFE);
            assert!(!env.write_exclusive_u16(addr16, 0x0001, 0xDEAD).unwrap());

            let addr32 = stack_va.checked_add(ByteLen::new(0x40)).unwrap();
            env.write_u32(addr32, 0x1122_3344).unwrap();
            assert_eq!(env.read_exclusive_u32(addr32).unwrap(), 0x1122_3344);
            assert!(
                env.write_exclusive_u32(addr32, 0x5566_7788, 0x1122_3344)
                    .unwrap()
            );
            assert_eq!(env.read_exclusive_u32(addr32).unwrap(), 0x5566_7788);
            assert!(
                !env.write_exclusive_u32(addr32, 0x9999_9999, 0x0000_0001)
                    .unwrap()
            );

            // `clear_exclusive` must cause subsequent matching store-exclusive to fail.
            assert_eq!(env.read_exclusive_u32(addr32).unwrap(), 0x5566_7788);
            env.clear_exclusive();
            assert!(
                !env.write_exclusive_u32(addr32, 0xAAAA_BBBB, 0x5566_7788)
                    .unwrap()
            );

            let addr64 = stack_va.checked_add(ByteLen::new(0x50)).unwrap();
            env.write_u64(addr64, 0x0123_4567_89AB_CDEF).unwrap();
            assert_eq!(
                env.read_exclusive_u64(addr64).unwrap(),
                0x0123_4567_89AB_CDEF
            );
            assert!(
                env.write_exclusive_u64(addr64, 0xFEDC_BA98_7654_3210, 0x0123_4567_89AB_CDEF)
                    .unwrap()
            );
            assert_eq!(
                env.read_exclusive_u64(addr64).unwrap(),
                0xFEDC_BA98_7654_3210
            );
            assert!(!env.write_exclusive_u64(addr64, 7, 9).unwrap());

            assert_eq!(env.read_exclusive_u128(addr128).unwrap(), wide_val);
            let wide_val_b: u128 = 0x1020_3040_5060_7080_90A0_B0C0_D0E0_F001;
            assert!(
                env.write_exclusive_u128(addr128, wide_val_b, wide_val)
                    .unwrap()
            );
            assert_eq!(env.read_exclusive_u128(addr128).unwrap(), wide_val_b);
            assert!(!env.write_exclusive_u128(addr128, 3, 4).unwrap());

            // Read-only memory check defaults to `false` (safe for exact/verify/interp).
            assert!(!env.is_read_only_memory(code_va));
            assert!(!env.is_read_only_memory(stack_va));

            // Data cache ZeroByVa must zero the 64-byte line and fail on unmapped VA.
            let zva = stack_va.checked_add(ByteLen::new(0x80)).unwrap();
            env.write_u64(zva, 0xDEAD_BEEF_CAFE_BABE).unwrap();
            env.data_cache_op(DataCacheOp::ZeroByVa, zva).unwrap();
            assert_eq!(env.read_u64(zva).unwrap(), 0);
            assert!(
                env.data_cache_op(DataCacheOp::ZeroByVa, GuestVAddr::new(0x1000))
                    .is_err()
            );

            // Instruction cache op + drain_icache_invalidation.
            env.instruction_cache_op(InstructionCacheOp::InvalidateByVaToPoU, code_va);
            assert!(matches!(
                env.drain_icache_invalidation(),
                IcacheDrain::Ranges(ref r) if !r.is_empty()
            ));
            env.instruction_cache_op(InstructionCacheOp::InvalidateAllToPoU, GuestVAddr::new(0));
            assert_eq!(env.drain_icache_invalidation(), IcacheDrain::ClearAll);

            // Ticks and CNTPCT_EL0.
            env.set_ticks_remaining(42);
            assert_eq!(env.ticks_remaining(), 42);
            env.set_cntpct_el0(12_345);
            assert_eq!(env.cntpct_el0(), 12_345);
        }
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn teardown_host_memory_closes_host_admission() {
        let host = create_host_memory(TEST_DRAM_BYTES).unwrap();
        teardown_host_memory(&host).unwrap();
        assert!(host.open_producer_view(WriterId::CpuCore(0)).is_err());
    }

    #[test]
    fn boot_nro_guest_propagates_custom_argv_into_config_image() {
        let host = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let mut publisher = HostMappingPublisher::new(&host);
            let nro_bytes = build_full_exercise_nro();
            let custom = "custom-nro --flag=42";
            let booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                Some(custom),
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            assert!(
                booted
                    .plan
                    .config_image
                    .windows(custom.len())
                    .any(|w| w == custom.as_bytes()),
                "expected custom argv in config_image"
            );
        }
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn mirroring_guest_memory_zero_range_and_kernel_zero_range_zero_both_hosts() {
        use viberden_memory_model::KernelZeroKind;

        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let mut publisher = super::MirroringPublisher::new(&host_a, &host_b);
            let nro_bytes = build_full_exercise_nro();
            let booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            let va = booted.plan.stack_base_va;
            let mut hle_a = host_a.open_producer_view(WriterId::HleService(0)).unwrap();
            let mut hle_b = host_b.open_producer_view(WriterId::HleService(0)).unwrap();

            {
                let mut mirror = super::MirroringGuestMemory {
                    hle_a: &mut hle_a,
                    hle_b: &mut hle_b,
                };
                mirror
                    .write_bytes(va, WriterId::HleService(0), &[0xAA; 64])
                    .unwrap();
                mirror
                    .zero_range(va, ByteLen::new(64), WriterId::HleService(0))
                    .unwrap();
            }
            let mut buf_a = [0xFFu8; 64];
            let mut buf_b = [0xFFu8; 64];
            hle_a.read_bytes(va, &mut buf_a).unwrap();
            hle_b.read_bytes(va, &mut buf_b).unwrap();
            assert_eq!(buf_a, [0u8; 64]);
            assert_eq!(buf_b, [0u8; 64]);

            {
                let mut mirror = super::MirroringGuestMemory {
                    hle_a: &mut hle_a,
                    hle_b: &mut hle_b,
                };
                mirror
                    .write_bytes(va, WriterId::HleService(0), &[0xBB; 64])
                    .unwrap();
                mirror
                    .kernel_zero_range(
                        va,
                        ByteLen::new(64),
                        WriterId::HleService(0),
                        KernelZeroKind::FreshAllocationZero,
                    )
                    .unwrap();
            }
            buf_a.fill(0xFF);
            buf_b.fill(0xFF);
            hle_a.read_bytes(va, &mut buf_a).unwrap();
            hle_b.read_bytes(va, &mut buf_b).unwrap();
            assert_eq!(buf_a, [0u8; 64]);
            assert_eq!(buf_b, [0u8; 64]);
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    struct RecordingCore {
        ctx: CpuContext,
        ctrl: viberden_types::CpuInterruptController,
        step_halt: HaltReason,
        step_ticks: u64,
        invalidated_ranges: Vec<(GuestVAddr, ByteLen)>,
        clear_cache_calls: usize,
        taken_interrupts: Vec<InterruptMask>,
    }

    impl RecordingCore {
        fn new(step_halt: HaltReason, step_ticks: u64) -> Self {
            Self {
                ctx: CpuContext::default(),
                ctrl: viberden_types::CpuInterruptController::new(None),
                step_halt,
                step_ticks,
                invalidated_ranges: Vec::new(),
                clear_cache_calls: 0,
                taken_interrupts: Vec::new(),
            }
        }
    }

    impl<'h> CpuCore<TestEnv<'h>> for RecordingCore {
        fn run(&mut self, env: &mut TestEnv<'h>) -> HaltReason {
            self.step(env)
        }
        fn step(&mut self, env: &mut TestEnv<'h>) -> HaltReason {
            if self.step_ticks > 0 {
                env.add_ticks(self.step_ticks);
            }
            self.step_halt
        }
        fn context(&self) -> Result<CpuContext, CpuStateError> {
            Ok(self.ctx.clone())
        }
        fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
            self.ctx = ctx.clone();
            Ok(())
        }
        fn set_tpidrro_el0(&mut self, value: u64) -> Result<(), CpuStateError> {
            self.ctx.tpidrro_el0 = value;
            Ok(())
        }
        fn interrupt_handle(&self) -> CpuInterruptHandle {
            self.ctrl.handle()
        }
        fn take_interrupt(
            &mut self,
            mask: InterruptMask,
        ) -> Result<InterruptMask, InterruptControlError> {
            self.taken_interrupts.push(mask);
            self.ctrl.take(mask)
        }
        fn invalidate_cache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            self.invalidated_ranges.push((addr, len));
            Ok(())
        }
        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            self.clear_cache_calls += 1;
            Ok(())
        }
        fn clear_exclusive_state(&mut self, env: &mut TestEnv<'h>) -> Result<(), CpuControlError> {
            env.clear_exclusive();
            Ok(())
        }
    }

    #[test]
    fn mirroring_svc_host_and_drain_core_icache_forward_invalidations() {
        use viberden_hos::svc_abi::SvcHostOps;
        use viberden_types::InstructionCacheOp;

        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let mut publisher = super::MirroringPublisher::new(&host_a, &host_b);
            let mut ref_core = RecordingCore::new(HaltReason::StepComplete, 1);
            let mut cand_core = RecordingCore::new(HaltReason::StepComplete, 1);
            {
                let mut svc_host = super::MirroringSvcHost {
                    ref_core: &mut ref_core,
                    cand_core: &mut cand_core,
                    publisher: &mut publisher,
                };
                svc_host
                    .invalidate_icache_range(GuestVAddr::new(0x1000), ByteLen::new(0x40))
                    .unwrap();
            }
            assert_eq!(
                ref_core.invalidated_ranges,
                vec![(GuestVAddr::new(0x1000), ByteLen::new(0x40))]
            );
            assert_eq!(
                cand_core.invalidated_ranges,
                vec![(GuestVAddr::new(0x1000), ByteLen::new(0x40))]
            );

            let mut adapter = HostCpuMemoryAdapter::new(&host_a, 0, 0, 19_200_000).unwrap();
            let mut scratch = Vec::new();
            adapter.instruction_cache_op(
                InstructionCacheOp::InvalidateByVaToPoU,
                GuestVAddr::new(0x2000),
            );
            super::drain_core_icache(&mut ref_core, &mut adapter, &mut scratch).unwrap();
            assert_eq!(ref_core.invalidated_ranges.len(), 2);

            adapter
                .instruction_cache_op(InstructionCacheOp::InvalidateAllToPoU, GuestVAddr::new(0));
            super::drain_core_icache(&mut ref_core, &mut adapter, &mut scratch).unwrap();
            assert_eq!(ref_core.clear_cache_calls, 1);
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn compare_contexts_with_policy_detects_all_architectural_mismatches() {
        use viberden_cpu_oracle::ComparePolicy;
        use viberden_types::{Fpcr, Fpsr, Pstate};

        let ref_ctx = CpuContext::default();
        let mut mismatches = Vec::new();
        super::compare_contexts_with_policy(
            &ref_ctx,
            &ref_ctx,
            ComparePolicy::x64_verify(),
            &mut mismatches,
        );
        assert_eq!(mismatches, [] as [StateMismatch; 0]);

        let mut cand_ctx = CpuContext::default();
        let _ = cand_ctx.set_gpr(3, 0x1234);
        cand_ctx.sp = 0x8000;
        cand_ctx.pc = GuestVAddr::new(0x4000);
        cand_ctx.pstate = Pstate::new(1 << 31);
        cand_ctx.v[1] = 0xDEAD_BEEF;
        cand_ctx.fpcr = Fpcr::new(1 << 22);
        cand_ctx.fpsr = Fpsr::new(1 << 27);
        cand_ctx.tpidr_el0 = 0xAA;
        cand_ctx.tpidrro_el0 = 0xBB;

        super::compare_contexts_with_policy(
            &ref_ctx,
            &cand_ctx,
            ComparePolicy::x64_verify(),
            &mut mismatches,
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::Gpr { reg: 3, .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::Sp { .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::Pc { .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::PstateNzcv { .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::Simd { reg: 1, .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::Fpcr { .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::Fpsr { .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::TpidrEl0 { .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::TpidrroEl0 { .. }))
        );
    }

    #[test]
    fn merge_physical_ranges_drops_empty_and_merges_adjacent_or_overlapping() {
        assert_eq!(
            super::merge_physical_ranges(vec![(10, 10), (20, 15)]),
            vec![]
        );
        assert_eq!(
            super::merge_physical_ranges(vec![(40, 50), (10, 20), (20, 30), (15, 25)]),
            vec![(10, 30), (40, 50)]
        );
    }

    #[test]
    fn build_run_report_excludes_zero_count_svcs() {
        use viberden_hos::svc::SvcRequest;

        let host = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let mut publisher = HostMappingPublisher::new(&host);
            let nro_bytes = build_full_exercise_nro();
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            let _ = booted
                .kernel
                .dispatch_svc(booted.main_thread, SvcRequest::GetSystemTick, None);
            let report =
                super::build_run_report(&booted.kernel, &booted.ipc, StopReason::ProcessExited, 5);
            assert_eq!(report.svc_histogram.get(&0x1E), Some(&1));
            assert!(!report.svc_histogram.contains_key(&0x00));
            assert!(report.svc_histogram.values().all(|&c| c > 0));
        }
        teardown_host_memory(&host).unwrap();
    }

    fn make_recording_verify_session<'h>(
        host_a: &'h super::CliHostMemory,
        host_b: &'h super::CliHostMemory,
        ref_core: RecordingCore,
        cand_core: RecordingCore,
    ) -> (
        super::VerifySession<'h, RecordingCore, RecordingCore>,
        viberden_types::KernelObjectHandle,
    ) {
        use std::collections::BTreeMap;
        use viberden_cpu_oracle::ComparePolicy;
        use viberden_hos::runner::{DEFAULT_QUANTUM_TICKS, PendingSvcWriteback, ThreadExecState};
        use viberden_hos::svc_abi::TlsSlotAllocator;

        let mut publisher = super::MirroringPublisher::new(host_a, host_b);
        let nro_bytes = build_full_exercise_nro();
        let booted = boot_nro_guest(
            &nro_bytes,
            Platform::Switch1,
            None,
            Box::new(MemorySdFs::new()),
            &mut publisher,
        )
        .unwrap();
        let facts = booted.kernel.platform();
        let cpu_a = HostCpuMemoryAdapter::new(host_a, 0, 0, facts.cntfrq_hz).unwrap();
        let cpu_b = HostCpuMemoryAdapter::new(host_b, 0, 0, facts.cntfrq_hz).unwrap();
        let hle_a = host_a.open_producer_view(WriterId::HleService(0)).unwrap();
        let hle_b = host_b.open_producer_view(WriterId::HleService(0)).unwrap();
        let _ = host_a.drain_write_log(|_| ControlFlow::Continue(()));
        let _ = host_b.drain_write_log(|_| ControlFlow::Continue(()));
        let mut threads = BTreeMap::new();
        threads.insert(
            booted.main_thread,
            ThreadExecState {
                ctx: booted.plan.initial_context,
                tls_va: booted.plan.tls_va,
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: DEFAULT_QUANTUM_TICKS,
            },
        );
        let session = super::VerifySession {
            host_a,
            host_b,
            publisher,
            kernel: booted.kernel,
            ipc: booted.ipc,
            ref_core,
            cand_core,
            cpu_a,
            cpu_b,
            hle_a,
            hle_b,
            threads,
            active_thread: None,
            next_core_cursor: 0,
            tls_allocator: TlsSlotAllocator::with_initial_page(booted.plan.tls_va, 1),
            icache_scratch_a: Vec::new(),
            icache_scratch_b: Vec::new(),
            policy: ComparePolicy::x64_verify(),
        };
        (session, booted.main_thread)
    }

    #[test]
    fn verify_session_step_compare_ticks_svc_child_writeback_and_interrupts() {
        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            // 1. Trap halt (SVC) must NOT compare ticks_remaining even if they differ.
            let (mut session, main_handle) = make_recording_verify_session(
                &host_a,
                &host_b,
                RecordingCore::new(HaltReason::Svc { imm: 0x1E }, 1),
                RecordingCore::new(HaltReason::Svc { imm: 0x1E }, 0),
            );
            session.switch_and_apply_writeback(main_handle).unwrap();
            assert!(matches!(
                session.step_and_compare(0).unwrap(),
                super::StepResult::Agreed { .. }
            ));

            // 2. Non-trap halt (StepComplete) MUST detect ticks_remaining mismatch.
            session.ref_core.step_halt = HaltReason::StepComplete;
            session.cand_core.step_halt = HaltReason::StepComplete;
            let div_step = session.step_and_compare(1).unwrap();
            let super::StepResult::Diverged(div) = div_step else {
                panic!("expected ticks_remaining divergence on StepComplete");
            };
            assert!(
                div.report
                    .mismatches
                    .iter()
                    .any(|m| matches!(m, StateMismatch::TicksRemaining { .. }))
            );
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn verify_session_svc_child_writeback_and_interrupt_dispatch() {
        use viberden_hos::kernel_objects::ThreadState;
        use viberden_hos::runner::PendingSvcWriteback;

        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let (mut session, main_handle) = make_recording_verify_session(
                &host_a,
                &host_b,
                RecordingCore::new(HaltReason::StepComplete, 1),
                RecordingCore::new(HaltReason::StepComplete, 1),
            );

            // 3. `handle_verified_svc` for CreateThread (0x08) populates child `sp` & `tpidrro_el0`.
            let entry_va = session.threads[&main_handle].ctx.pc;
            let child_stack_top = session.threads[&main_handle].ctx.sp;
            let mut create_ctx = CpuContext::default();
            let _ = create_ctx.set_gpr(1, entry_va.get());
            let _ = create_ctx.set_gpr(2, 0xCAFE);
            let _ = create_ctx.set_gpr(3, child_stack_top);
            let _ = create_ctx.set_gpr(4, 44);
            let _ = create_ctx.set_gpr(5, 1);
            assert_eq!(
                session
                    .handle_verified_svc(0x08, main_handle, create_ctx)
                    .unwrap(),
                None
            );
            let (&child_handle, child_state) = session
                .threads
                .iter()
                .find(|&(&h, _)| h != main_handle)
                .expect("expected child thread in VerifySession::threads");
            assert_eq!(child_state.ctx.sp, child_stack_top);
            assert_eq!(child_state.ctx.tpidrro_el0, child_state.tls_va.get());
            assert_ne!(child_state.ctx.sp, 0);
            assert_ne!(child_state.ctx.tpidrro_el0, 0);

            // 4. `apply_svc_thread_state` sets `ResultOnly` for WaitingMutex and WaitingCondVar.
            if let Ok(obj) = session.kernel.objects_mut().get_mut(child_handle)
                && let Some(t) = obj.as_thread_mut()
            {
                t.state = ThreadState::WaitingMutex;
            }
            session
                .apply_svc_thread_state(child_handle, &CpuContext::default())
                .unwrap();
            assert_eq!(
                session.threads[&child_handle].pending_writeback,
                PendingSvcWriteback::ResultOnly
            );
            if let Ok(obj) = session.kernel.objects_mut().get_mut(child_handle)
                && let Some(t) = obj.as_thread_mut()
            {
                t.state = ThreadState::WaitingCondVar;
            }
            session
                .threads
                .get_mut(&child_handle)
                .unwrap()
                .pending_writeback = PendingSvcWriteback::None;
            session
                .apply_svc_thread_state(child_handle, &CpuContext::default())
                .unwrap();
            assert_eq!(
                session.threads[&child_handle].pending_writeback,
                PendingSvcWriteback::ResultOnly
            );
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn verify_session_dispatch_verified_halt_handles_breakpoint_and_interrupts() {
        use viberden_types::ActiveInterrupts;

        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let (mut session, main_handle) = make_recording_verify_session(
                &host_a,
                &host_b,
                RecordingCore::new(HaltReason::StepComplete, 1),
                RecordingCore::new(HaltReason::StepComplete, 1),
            );
            let entry_va = session.threads[&main_handle].ctx.pc;

            // 5. `dispatch_verified_halt`: Breakpoint, STOP, PAUSE, and edge IRQ.
            let bp = session
                .dispatch_verified_halt(
                    HaltReason::Breakpoint {
                        pc: entry_va,
                        imm: 0x42,
                    },
                    main_handle,
                    CpuContext::default(),
                )
                .unwrap();
            assert_eq!(
                bp,
                Some(StopReason::Breakpoint {
                    pc: entry_va,
                    imm: 0x42
                })
            );

            let stop_int = ActiveInterrupts::new(InterruptMask::STOP).unwrap();
            assert_eq!(
                session
                    .dispatch_verified_halt(
                        HaltReason::Interrupt(stop_int),
                        main_handle,
                        CpuContext::default()
                    )
                    .unwrap(),
                Some(StopReason::Interrupted(stop_int))
            );
            let pause_int = ActiveInterrupts::new(InterruptMask::PAUSE).unwrap();
            assert_eq!(
                session
                    .dispatch_verified_halt(
                        HaltReason::Interrupt(pause_int),
                        main_handle,
                        CpuContext::default()
                    )
                    .unwrap(),
                Some(StopReason::Interrupted(pause_int))
            );
            let irq_int = ActiveInterrupts::new(InterruptMask::IRQ).unwrap();
            assert_eq!(
                session
                    .dispatch_verified_halt(
                        HaltReason::Interrupt(irq_int),
                        main_handle,
                        CpuContext::default()
                    )
                    .unwrap(),
                None
            );
            assert_eq!(session.ref_core.taken_interrupts, vec![InterruptMask::IRQ]);
            assert_eq!(session.cand_core.taken_interrupts, vec![InterruptMask::IRQ]);
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn verify_session_quantum_ticks_cursor_select_and_deadlock_paths() {
        use viberden_hos::runner::DEFAULT_QUANTUM_TICKS;

        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let (mut session, main_handle) = make_recording_verify_session(
                &host_a,
                &host_b,
                RecordingCore::new(HaltReason::StepComplete, 1),
                RecordingCore::new(HaltReason::StepComplete, 1),
            );

            // Non-zero remaining_quantum (2) decrements to 1 (not reset) and advances ticks.
            session
                .threads
                .get_mut(&main_handle)
                .unwrap()
                .remaining_quantum = 2;
            let VerifyOutcome::Matched(rep1) = session.run_until_stop(1).unwrap() else {
                panic!("expected Matched");
            };
            assert_eq!(rep1.stop_reason, StopReason::StepLimitReached);
            assert_eq!(rep1.total_ticks, 1);
            assert_eq!(session.threads[&main_handle].remaining_quantum, 1);
            assert_eq!(session.next_core_cursor, 0);

            // Reaching 0 remaining_quantum rotates `next_core_cursor` from 0 -> 1.
            let VerifyOutcome::Matched(rep2) = session.run_until_stop(1).unwrap() else {
                panic!("expected Matched");
            };
            assert_eq!(rep2.total_ticks, 2);
            assert_eq!(session.threads[&main_handle].remaining_quantum, 0);
            assert_eq!(session.next_core_cursor, 1);

            // Starting a step with remaining_quantum == 0 refills to DEFAULT_QUANTUM_TICKS.
            let VerifyOutcome::Matched(_) = session.run_until_stop(1).unwrap() else {
                panic!("expected Matched");
            };
            assert_eq!(
                session.threads[&main_handle].remaining_quantum,
                DEFAULT_QUANTUM_TICKS - 1
            );
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn verify_session_select_running_count_blocked_deadlock_and_all_exited() {
        use viberden_hos::kernel_objects::ThreadState;
        use viberden_hos::runner::DEFAULT_QUANTUM_TICKS;
        use viberden_hos::scheduler::ThreadCreateParams;
        use viberden_hos::svc::{SvcPayload, SvcRequest};

        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let (mut session, main_handle) = make_recording_verify_session(
                &host_a,
                &host_b,
                RecordingCore::new(HaltReason::StepComplete, 1),
                RecordingCore::new(HaltReason::StepComplete, 1),
            );

            // `select_running_thread`: spawn & start a second thread on core 1.
            let entry_va = session.threads[&main_handle].ctx.pc;
            let sp_va = GuestVAddr::new(session.threads[&main_handle].ctx.sp);
            let tls_va = session.threads[&main_handle].tls_va;
            let c_resp = session.kernel.dispatch_svc(
                main_handle,
                SvcRequest::CreateThread(ThreadCreateParams {
                    entry: entry_va,
                    arg: 0,
                    stack_top: sp_va,
                    tls_addr: tls_va,
                    priority: 44,
                    ideal_core: 1,
                    affinity_mask: 0,
                }),
                None,
            );
            let SvcPayload::Handle(gh2) = c_resp.payload else {
                panic!("expected thread handle");
            };
            let t2_handle = session
                .kernel
                .handle_table()
                .resolve_without_pseudo(gh2.raw())
                .unwrap();
            let _ = session.kernel.dispatch_svc(
                main_handle,
                SvcRequest::StartThread { handle: gh2.raw() },
                None,
            );
            assert_eq!(
                super::select_running_thread(&session.kernel, 1).map(|(c, _)| c),
                Some(1)
            );
            assert_eq!(
                super::select_running_thread(&session.kernel, 4).map(|(c, _)| c),
                Some(0)
            );

            // `count_blocked_threads`: 0, 1, and 2 blocked threads.
            session.threads.insert(
                t2_handle,
                viberden_hos::runner::ThreadExecState {
                    ctx: CpuContext::default(),
                    tls_va,
                    pending_writeback: viberden_hos::runner::PendingSvcWriteback::None,
                    remaining_quantum: DEFAULT_QUANTUM_TICKS,
                },
            );
            assert_eq!(
                super::count_blocked_threads(&session.kernel, &session.threads),
                0
            );

            if let Ok(obj) = session.kernel.objects_mut().get_mut(t2_handle)
                && let Some(t) = obj.as_thread_mut()
            {
                t.state = ThreadState::WaitingMutex;
            }
            assert_eq!(
                super::count_blocked_threads(&session.kernel, &session.threads),
                1
            );

            if let Ok(obj) = session.kernel.objects_mut().get_mut(main_handle)
                && let Some(t) = obj.as_thread_mut()
            {
                t.state = ThreadState::WaitingSync;
            }
            assert_eq!(
                super::count_blocked_threads(&session.kernel, &session.threads),
                2
            );
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn verify_session_run_until_stop_reports_deadlock_and_all_threads_exited() {
        use viberden_hos::kernel_objects::ThreadState;
        use viberden_hos::svc::SvcRequest;

        let host_a = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let host_b = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let (mut session, main_handle) = make_recording_verify_session(
                &host_a,
                &host_b,
                RecordingCore::new(HaltReason::StepComplete, 1),
                RecordingCore::new(HaltReason::StepComplete, 1),
            );
            let _ = session
                .kernel
                .dispatch_svc(main_handle, SvcRequest::ExitThread, None);
            if let Ok(obj) = session.kernel.objects_mut().get_mut(main_handle)
                && let Some(t) = obj.as_thread_mut()
            {
                t.state = ThreadState::WaitingMutex;
            }
            let VerifyOutcome::Matched(deadlock_rep) = session.run_until_stop(10).unwrap() else {
                panic!("expected Matched(Deadlock)");
            };
            assert_eq!(
                deadlock_rep.stop_reason,
                StopReason::Deadlock { blocked_threads: 1 }
            );

            if let Ok(obj) = session.kernel.objects_mut().get_mut(main_handle)
                && let Some(t) = obj.as_thread_mut()
            {
                t.state = ThreadState::Terminated;
            }
            let VerifyOutcome::Matched(exited_rep) = session.run_until_stop(10).unwrap() else {
                panic!("expected Matched(AllThreadsExited)");
            };
            assert_eq!(exited_rep.stop_reason, StopReason::AllThreadsExited);
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn policy_gap_kind_json_escape_divergence_and_json_report_formatting() {
        use viberden_cpu_oracle::DivergenceReport;
        use viberden_hos::ipc::ServiceGapKind;

        // `resolve_run_policy`: rejects unknown policy key; accepts None.
        assert!(super::resolve_run_policy(Ok(None)).is_ok());
        assert!(super::resolve_run_policy(Ok(Some(String::from("nonexistent.policy=1")))).is_err());

        // `gap_kind_str`: all 5 variants.
        assert_eq!(
            super::gap_kind_str(ServiceGapKind::MissingService),
            "missing_service"
        );
        assert_eq!(
            super::gap_kind_str(ServiceGapKind::UnimplementedCommand),
            "unimplemented_command"
        );
        assert_eq!(
            super::gap_kind_str(ServiceGapKind::StubOkCommand),
            "stub_ok_command"
        );
        assert_eq!(
            super::gap_kind_str(ServiceGapKind::UnknownSvc),
            "unknown_svc"
        );
        assert_eq!(
            super::gap_kind_str(ServiceGapKind::UnknownNvdrvIoctl),
            "unknown_nvdrv_ioctl"
        );

        // `json_escape`: control chars 0x00 and 0x1F escaped; boundary 0x20 (' ') NOT escaped.
        assert_eq!(
            super::json_escape("\x00\x1f \"\\\n\r\t"),
            "\\u0000\\u001f \\\"\\\\\\n\\r\\t"
        );

        // `format_divergence_error`: structured output with both Some(opcode) and None.
        let args = RunArgs {
            nro_path: PathBuf::from("test.nro"),
            cpu: CpuBackend::VerifyBase,
            sd_dir: None,
            argv: None,
            max_steps: NonZeroU64::new(100).unwrap(),
            platform: Platform::Switch1,
            json: false,
        };
        let div = super::VerifyDivergence {
            step_index: 4,
            pc: GuestVAddr::new(0x8000_0088),
            opcode: Some(0xD280_0842),
            report: DivergenceReport {
                step_index: 4,
                ref_halt: HaltReason::StepComplete,
                cand_halt: HaltReason::StepComplete,
                ref_pc: GuestVAddr::new(0x8000_008C),
                cand_pc: GuestVAddr::new(0x8000_008C),
                mismatches: vec![StateMismatch::Gpr {
                    reg: 2,
                    reference: 0x42,
                    candidate: 0x99,
                }],
            },
        };
        let err_str =
            super::format_divergence_error(&args, &PolicySet::default(), "<memory>", &div);
        assert!(
            err_str
                .contains("verify: status=diverged step=4 pc=0x0000000080000088 opcode=0xd2800842")
        );
        assert!(err_str.contains("mismatch[0]: "));
    }

    #[test]
    fn format_run_report_json_places_commas_correctly_across_multi_entry_arrays() {
        use std::collections::BTreeMap;
        use viberden_hos::ipc::{ServiceGapKey, ServiceGapKind, ServiceGapReport};
        use viberden_hos::runner::RunReport;
        use viberden_hos::svc::BreakEvent;

        let args = RunArgs {
            nro_path: PathBuf::from("test.nro"),
            cpu: CpuBackend::VerifyBase,
            sd_dir: None,
            argv: None,
            max_steps: NonZeroU64::new(100).unwrap(),
            platform: Platform::Switch1,
            json: true,
        };

        // `format_run_report_json`: multiple entries in every array/map verify comma placement.
        let mut svc_histogram = BTreeMap::new();
        svc_histogram.insert(0x01, 2);
        svc_histogram.insert(0x1E, 5);
        svc_histogram.insert(0x27, 1);

        let mut service_gaps = ServiceGapReport::new();
        for (svc, cmd, kind) in [
            ("sm:", 1, ServiceGapKind::UnimplementedCommand),
            ("hid", 2, ServiceGapKind::StubOkCommand),
            ("nvdrv", 3, ServiceGapKind::UnknownNvdrvIoctl),
        ] {
            service_gaps.record(
                ServiceGapKey {
                    service_name: String::from(svc),
                    cmd_id: cmd,
                    gap_kind: kind,
                },
                None,
                None,
            );
        }

        let report = RunReport {
            stop_reason: StopReason::ProcessExited,
            total_steps: 10,
            total_ticks: 20,
            svc_histogram,
            debug_strings: vec![String::from("a"), String::from("b"), String::from("c")],
            break_events: vec![
                BreakEvent {
                    reason: 1,
                    address: 2,
                    size: 3,
                },
                BreakEvent {
                    reason: 4,
                    address: 5,
                    size: 6,
                },
                BreakEvent {
                    reason: 7,
                    address: 8,
                    size: 9,
                },
            ],
            service_gaps,
        };
        let json =
            super::format_run_report_json(&args, &PolicySet::default(), "<memory>", &report, true);
        assert!(json.contains("\"svc_histogram\":{\"0x01\":2,\"0x1e\":5,\"0x27\":1}"));
        assert!(json.contains("\"debug_strings\":[\"a\",\"b\",\"c\"]"));
        assert!(json.contains(
            "\"break_events\":[{\"reason\":1,\"address\":2,\"size\":3},{\"reason\":4,\"address\":5,\"size\":6},{\"reason\":7,\"address\":8,\"size\":9}]"
        ));
        assert!(json.contains("\"entries\":[{\"kind\":"));
        assert!(!json.contains("\"entries\":[,"));
        assert!(!json.contains("}{\"kind\":"));
        assert!(json.contains("\"not_compared\":[{\"field\":"));
        assert!(!json.contains("\"not_compared\":[,"));
        assert!(!json.contains("}{\"field\":"));
    }
}
