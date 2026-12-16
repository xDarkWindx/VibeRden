//! Layer 3 `viberden-cli run` execution engine: `interp`, `dynarmic`, and single-kernel dual-CPU
//! `verify-base` (`docs/tasks/fase1-r2-runner-cli.md` §5.3, `#47 [B4]/[B5]`, `#48 [B2]/[B3]`).
//!
//! Glues pure Layer 1 (`viberden-hos`, `viberden-cpu-interp`, `viberden-cpu-oracle`,
//! `viberden-hw-spec`, `viberden-policy`) with Layer 2 (`viberden-host-mem`, optional
//! `viberden-cpu-dynarmic`) while keeping `#![forbid(unsafe_code)]` in the CLI binary.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockWriteGuard};
use std::time::Instant;

use viberden_cpu_interp::{InterpA32, InterpA64};
use viberden_cpu_oracle::DEFAULT_NOT_COMPARED;
#[cfg(any(test, feature = "dynarmic"))]
use viberden_cpu_oracle::{ComparePolicy, DivergenceReport, StateMismatch};
use viberden_gpu_core::maxwell::{
    Fermi2dBlitSink, GpuExecError, GpuMemoryBus, KeplerComputeDispatchSnapshot, KeplerComputeSink,
    Maxwell2dBlitOp, Maxwell3dClearSnapshot, Maxwell3dDrawSink, Maxwell3dDrawSnapshot,
    MaxwellChannelExecutor, SubmitStats,
};
use viberden_gpu_core::replay::LiveTraceRecorder;
use viberden_gpu_core::{
    PixelFormat, PresentLayer, PresentTransform, SurfaceBacking, SurfaceMemoryLayout, SurfaceRect,
    VrTraceCodec, VrTraceLimits, VrTraceMetadata, encode_trace,
};
use viberden_gpu_vk::{
    VkFermi2dSink, VkFermi2dSinkConfig, VkKeplerComputeSink, VkKeplerComputeSinkConfig,
    VkMaxwell3dLandHandle, VkMaxwell3dSink, VkMaxwell3dSinkConfig,
};
use viberden_hos::homebrew::{
    DEFAULT_ARGV, DEFAULT_MAIN_STACK_SIZE, EXIT_TRAMPOLINE_PAGE_SIZE, HomebrewBootConfig,
    HomebrewBootPlan, TLS_MAIN_THREAD_HANDLE_OFFSET, compute_required_code_region_size,
    exit_trampoline_bytes, plan_homebrew_boot,
};
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::ipc::{IpcBridge, SessionStopRequest};
use viberden_hos::ipc::{IpcRouter, ServiceGapKind, ServiceRegistry};
use viberden_hos::kernel_objects::DEFAULT_MAX_KERNEL_OBJECTS;
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::kernel_objects::{KObject, ThreadState};
use viberden_hos::loader::{
    EXEFS_NSO_LOAD_ORDER, ExefsLoadPlan, ExefsModuleInput, LoaderError, NpdmMetadata, NroImage,
    load_exefs_into_page_table, load_nro_into_page_table, plan_exefs_load, plan_nro_load,
};
use viberden_hos::memory_types::{AddressSpaceKind, MemoryPermission, MemoryState, RegionBounds};
use viberden_hos::page_table::{
    DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_32, HOS_ASLR_START_39, HOS_MAP_SMALL_END_32,
    HOS_REGION_ALIGNMENT, PageTableConfig, PageTableError, ZeroedPhysicalReceipt,
};
use viberden_hos::published_table::{MappingChangeBatch, PublishedPageTable, VaMappingUpdate};
use viberden_hos::result::ResultCode;
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::runner::{
    DEFAULT_QUANTUM_TICKS, PendingSvcWriteback, ThreadExecState, build_live_a64_thread_context,
};
use viberden_hos::runner::{
    GuestMachine, GuestRunnerEnv, IcacheDrain, MappingPublisher, RunReport, RunnerConfig,
    RunnerError, StopReason,
};
use viberden_hos::runner_a32::{GuestMachineA32, build_initial_cpu_context_a32};
use viberden_hos::scheduler::ThreadCreateParams;
use viberden_hos::services::fsp_srv::SaveDataBackend;
use viberden_hos::services::hid::HID_SHARED_MEMORY_SIZE;
use viberden_hos::services::nvdrv::{
    NvDrvState, NvGpuChannelBackend, NvResult, OwnedNvGpuAsView, SyncpointTable,
};
use viberden_hos::services::pl::{
    FontRegion, PL_BFTTF_MAGIC, PL_SHARED_FONT_COUNT, PL_SHARED_FONT_FILENAMES,
    PL_SHARED_MEMORY_SIZE,
};
use viberden_hos::services::sd_fs::{MemorySdFs, VirtualSdFs};
use viberden_hos::services::time::TIME_SHARED_MEMORY_SIZE;
use viberden_hos::services::{
    FileSystemProxy, HEADLESS_BUFFER_QUEUE_MODE, ServiceDiagnostics, ServiceSet, VirtualStorage,
};
use viberden_hos::svc::{KernelConfig, KernelState, SvcPayload, SvcRequest};
#[cfg(any(test, feature = "dynarmic"))]
use viberden_hos::svc_abi::{SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc};
#[cfg(feature = "dynarmic")]
use viberden_host_mem::{DeviceMemory, FastmemArena};
use viberden_host_mem::{
    GuestAddressTranslator, GuestMappedSegment, GuestPagePerms, HostCpuMemoryAdapter, HostMemory,
    HostMemoryAccessGuard, HostMemoryConfig, HostMemoryError, LandOutcome, LandRequest,
    PendingIcacheOp, ProducerLander, VaBackingUpdate, probe_host_page_size,
};
use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_memory_model::{
    CoherenceFaultKind, GuestAccessError, GuestMemoryAccess, KernelZeroKind, MappingEpochClock,
    PageRewatchConfig, ReadTrapMode,
};
use viberden_policy::{
    GpuResidencyMode, MemoryLayoutMode, PolicyId, PolicyOrigin, PolicyProblem, PolicySet,
};
use viberden_types::{
    ByteLen, ChannelHandle, ContentEpoch, CpuContext, CpuContextA32, CpuCore, CpuCoreA32, CpuEnv,
    CpuMemoryFault, DataCacheOp, GUEST_PAGE_MASK, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, GpuFenceSeq,
    GpuVAddr, GuestArch, GuestPAddr, GuestVAddr, ImageHandle, InstructionCacheOp,
    KernelObjectHandle, MappingEpoch, PageIndex, Platform, TitleId, WorkSeq, WriterId,
};
#[cfg(any(test, feature = "dynarmic"))]
use viberden_types::{HaltReason, InterruptMask};

#[cfg(feature = "dynarmic")]
use viberden_cpu_dynarmic::{
    CoreExecutionMode, DYNARMIC_MAX_BLOCK_INSTRUCTIONS, DynarmicA32, DynarmicA64,
    DynarmicImageKind, ExclusiveMonitor, FastmemFaultSiteMode, VIBERDEN_DYNARMIC_ABI_VERSION,
    ViberdenCpuConfig, base_library_path, fastmem_arena_owner, process_image_registry,
};

use crate::args::{CpuBackend, RunArgs, RunTarget};
use crate::control_server::{ControlServerHandle, ControlSessionState, LiveControlMetrics};
use crate::host_romfs::HostDirRomFsStorage;
use crate::host_sd_fs::{HostSaveDataBackend, HostSdFs};
use crate::inspect::load_keyset_from_path;
use crate::replay::format_build_info_line;
use crate::session_log::{
    ExitMarker, FrametimeSample, HealthSummary, SessionLogWriter, resolve_log_selection,
    write_service_gaps_json,
};

/// Maximum `.nro` file size accepted by `viberden-cli run` (`256 MiB`).
const MAX_NRO_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum `main.npdm` file size accepted in an `ExeFS` directory (`1 MiB`).
const MAX_NPDM_FILE_BYTES: u64 = 0x0010_0000;
/// Maximum single NSO module file size accepted in an `ExeFS` directory (`256 MiB`).
const MAX_EXEFS_MODULE_BYTES: u64 = 0x1000_0000;
/// Maximum cumulative raw bytes across all NSO modules in an `ExeFS` directory (`512 MiB`).
const MAX_EXEFS_TOTAL_BYTES: u64 = 0x2000_0000;
/// Upper bound passed to [`plan_exefs_load`] before sizing the exact `2 MiB`-aligned code region (`1 GiB`).
const MAX_EXEFS_CODE_REGION_BYTES: u64 = 0x4000_0000;
/// Default physical guest DRAM pool allocated for Phase 1 homebrew execution (`128 MiB`).
const DEFAULT_CLI_DRAM_BYTES: u64 = 128 * 1024 * 1024;
/// Reserved headroom inside physical DRAM for dynamic TLS / `TransferMemory` pages (`4 MiB`).
const DYNAMIC_BOOT_RESERVE_BYTES: u64 = 4 * 1024 * 1024;
/// Bitmask for aligning byte lengths down to `HOS_REGION_ALIGNMENT` (`2 MiB`).
const HOS_REGION_MASK: u64 = HOS_REGION_ALIGNMENT - 1;
/// Alignment used for physical DRAM allocations `>= 64 KiB` so guest views align to Windows
/// `MapViewOfFile3` allocation granularity (`Wave 5B`).
const FASTMEM_ALIGN_BYTES: u64 = 0x1_0000;
/// Bitmask for aligning addresses up to [`FASTMEM_ALIGN_BYTES`].
const FASTMEM_ALIGN_MASK: u64 = FASTMEM_ALIGN_BYTES - 1;
/// Guest virtual address-space width in bits for 64-bit Horizon processes (`512 GiB`).
#[cfg(feature = "dynarmic")]
const GUEST_ADDRESS_SPACE_BITS: u32 = 39;
/// Per-writer FIFO capacity in `CpuWriteLogBank` (sufficient for a full 10k-tick quantum).
const WRITE_LOG_CAPACITY_PER_WRITER: usize = 65_536;
/// Maximum concurrent writers registered in `HostMemory` (`CpuCore(0)` + `HleService(0)` +
/// `HleService(1)` for synchronous Maxwell GPU execution).
const WRITE_LOG_MAX_WRITERS: usize = 4;
/// Dedicated `HostMemory` writer ID for synchronous Maxwell GPU command execution (`Wave 7`).
const GPU_WRITER_ID: WriterId = WriterId::HleService(1);
/// Maximum concurrent Maxwell GPU channels tracked per session (prevents guest OOM).
const MAX_GPU_CHANNELS: usize = 64;
/// Default `sm:` named port session limit.
const SM_MAX_SESSIONS: u32 = 64;
/// Main thread default priority (`44`, matching standard Horizon homebrew).
const MAIN_THREAD_PRIORITY: u8 = 44;
/// JIT code cache size for `dynarmic-base`.
///
/// A full cache drops every compiled block, so a title whose working set does not fit recompiles
/// forever. Same size as `Vibeden` `arm_dynarmic_64.cpp:363`; pages are touched only as code grows.
#[cfg(feature = "dynarmic")]
const DYNARMIC_CODE_CACHE_BYTES: u32 = 512 * 1024 * 1024;
/// `CONFIG_FLAG_HOOK_DATA_CACHE_OPS` bit (`1 << 1`).
#[cfg(feature = "dynarmic")]
const DYNARMIC_FLAG_HOOK_DC_OPS: u32 = viberden_cpu_dynarmic::abi::CONFIG_FLAG_HOOK_DATA_CACHE_OPS;
/// `CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS` bit (`1 << 8`).
#[cfg(feature = "dynarmic")]
const DYNARMIC_FLAG_FASTMEM_EXCLUSIVES: u32 =
    viberden_cpu_dynarmic::abi::CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS;
/// `CONFIG_FLAG_ENABLE_PAUTH_RETURNS`: decode the ARMv8.3 pointer-authentication instructions
/// with the HOS key state (keys disabled, so authentication preserves pointers). Switch 2
/// (Cortex-A78C) programs are built with PAC; the Switch 1 Cortex-A57 has none.
#[cfg(feature = "dynarmic")]
const DYNARMIC_FLAG_PAUTH: u32 = viberden_cpu_dynarmic::abi::CONFIG_FLAG_ENABLE_PAUTH_RETURNS;
/// `CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD` bit (`1 << 7`).
#[cfg(feature = "dynarmic")]
const DYNARMIC_FLAG_REGALLOC_GUARD: u32 =
    viberden_cpu_dynarmic::abi::CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD;

type ProducerLandCallback =
    Box<dyn Fn(LandRequest) -> Result<LandOutcome, CoherenceFaultKind> + Send + Sync>;

/// Dynamic [`ProducerLander`] for [`CliHostMemory`] that fails closed with
/// [`CoherenceFaultKind::ReadbackFailed`] when no GPU residency backend is attached.
#[derive(Clone, Default)]
struct DynamicGpuProducerLander {
    callback: Arc<Mutex<Option<ProducerLandCallback>>>,
    land_handle: Arc<Mutex<Option<VkMaxwell3dLandHandle>>>,
}

impl std::fmt::Debug for DynamicGpuProducerLander {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let attached = self.callback.lock().is_ok_and(|g| g.is_some());
        let has_land_handle = self.land_handle.lock().is_ok_and(|g| g.is_some());
        f.debug_struct("DynamicGpuProducerLander")
            .field("attached", &attached)
            .field("land_handle", &has_land_handle)
            .finish()
    }
}

fn commit_image_landing_to_host(
    host: &CliHostMemory,
    image_id: u64,
    writes: &[(u64, &[u8])],
    still_current: bool,
) -> Result<bool, GpuExecError> {
    let handle = image_handle_from_id(image_id)
        .ok_or(GpuExecError::InvalidSurface("invalid_image_handle"))?;
    let paddr_writes: Vec<(GuestPAddr, &[u8])> = writes
        .iter()
        .map(|&(paddr, bytes)| (GuestPAddr::new(paddr), bytes))
        .collect();
    host.commit_image_producer_landing_bytes(
        handle,
        &paddr_writes,
        GpuFenceSeq::new(u64::MAX),
        || still_current,
    )
    .map_err(|_| GpuExecError::InvalidSurface("commit_image_producer_landing_bytes_failed"))
}

fn rearm_landed_phys_ranges(
    host: &CliHostMemory,
    ranges: &[(u64, u64)],
) -> (Vec<(PageIndex, ContentEpoch)>, Option<u64>) {
    let phys_ranges: Vec<(GuestPAddr, ByteLen)> = ranges
        .iter()
        .map(|&(s, l)| (GuestPAddr::new(s), ByteLen::new(l)))
        .collect();
    let stamps = host
        .arm_ro_and_snapshot_physical_pages(&phys_ranges)
        .unwrap_or_default();
    let epoch = (!stamps.is_empty()).then(|| host.region_write_epoch_for_ranges(&phys_ranges));
    (stamps, epoch)
}

impl DynamicGpuProducerLander {
    fn attach_land_handle(
        &self,
        handle: VkMaxwell3dLandHandle,
        host_weak: std::sync::Weak<CliHostMemory>,
    ) {
        let cb_handle = handle.clone();
        if let Ok(mut guard) = self.callback.lock() {
            *guard = Some(Box::new(move |req| {
                let Some(host) = host_weak.upgrade() else {
                    return Err(CoherenceFaultKind::ReadbackFailed);
                };
                let Some(paddr) = req.page.base_paddr() else {
                    return Err(CoherenceFaultKind::ReadbackFailed);
                };
                match cb_handle.land_overlapping_phys_ranges_with_rearm(
                    &[(paddr.get(), GUEST_PAGE_SIZE)],
                    &mut |image_id, writes, still_current| {
                        commit_image_landing_to_host(&host, image_id, writes, still_current)
                    },
                    &mut |ranges| rearm_landed_phys_ranges(&host, ranges),
                ) {
                    Ok(_) => Ok(LandOutcome::Landed),
                    Err(_) => Err(CoherenceFaultKind::ReadbackFailed),
                }
            }));
        }
        if let Ok(mut guard) = self.land_handle.lock() {
            *guard = Some(handle);
        }
    }

    fn detach(&self) {
        if let Ok(mut guard) = self.callback.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.land_handle.lock() {
            *guard = None;
        }
    }

    fn flush_dirty_surfaces(&self, host: &CliHostMemory) -> Result<(), GpuExecError> {
        let handle = self.land_handle.lock().ok().and_then(|guard| guard.clone());
        if let Some(handle) = handle
            && handle.dirty_surface_count() > 0
        {
            let _ = handle.land_all_dirty_surfaces_with_rearm(
                &mut |image_id, writes, still_current| {
                    commit_image_landing_to_host(host, image_id, writes, still_current)
                },
                &mut |ranges| rearm_landed_phys_ranges(host, ranges),
            )?;
        }
        Ok(())
    }

    fn flush_overlapping_guest_range(
        &self,
        host: &CliHostMemory,
        guest_va: GuestVAddr,
        len: usize,
    ) -> Result<(), GpuExecError> {
        let Some(handle) = self.land_handle.lock().ok().and_then(|guard| guard.clone()) else {
            return Ok(());
        };
        if len == 0 || handle.dirty_surface_count() == 0 {
            return Ok(());
        }
        let Ok(len_u64) = u64::try_from(len) else {
            return self.flush_dirty_surfaces(host);
        };
        let mut phys_segs = Vec::new();
        let translated = host
            .open_producer_view(GPU_WRITER_ID)
            .ok()
            .and_then(|guard| {
                guard
                    .translate_guest_range(guest_va, ByteLen::new(len_u64), &mut phys_segs)
                    .ok()
            });
        if translated.is_none() {
            return self.flush_dirty_surfaces(host);
        }
        let phys_ranges: Vec<(u64, u64)> = phys_segs
            .iter()
            .map(|seg| (seg.paddr.get(), seg.len.get()))
            .collect();
        if !phys_ranges.is_empty() {
            let _ = handle.land_overlapping_phys_ranges_with_rearm(
                &phys_ranges,
                &mut |image_id, writes, still_current| {
                    commit_image_landing_to_host(host, image_id, writes, still_current)
                },
                &mut |ranges| rearm_landed_phys_ranges(host, ranges),
            )?;
        }
        Ok(())
    }
}

impl ProducerLander for DynamicGpuProducerLander {
    fn wait_and_land(&self, req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind> {
        let guard = self
            .callback
            .lock()
            .map_err(|_| CoherenceFaultKind::ReadbackFailed)?;
        let Some(cb) = guard.as_ref() else {
            return Err(CoherenceFaultKind::ReadbackFailed);
        };
        cb(req)
    }
}

type CliHostMemory = HostMemory<PublishedTranslator, DynamicGpuProducerLander>;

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

    fn current_epoch(&self) -> Option<MappingEpoch> {
        self.table.read().ok().map(|guard| guard.current_epoch())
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
        let Some(end) = addr.get().checked_add(len.get()) else {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        };
        let guard = self
            .table
            .read()
            .map_err(|_| GuestAccessError::CoherenceFault {
                addr,
                len,
                kind: CoherenceFaultKind::Other,
            })?;
        let epoch = guard.current_epoch();
        if len.is_zero() {
            return Ok(epoch);
        }
        let runs = guard.runs();
        let mut idx =
            runs.partition_point(|r| r.va_start.get().saturating_add(r.len.get()) <= addr.get());
        let mut cursor = addr.get();
        while cursor < end {
            let Some(run) = runs.get(idx) else {
                out_segments.clear();
                return Err(GuestAccessError::Unmapped {
                    addr: GuestVAddr::new(cursor),
                    len,
                });
            };
            if run.va_start.get() > cursor {
                out_segments.clear();
                return Err(GuestAccessError::Unmapped {
                    addr: GuestVAddr::new(cursor),
                    len,
                });
            }
            let run_end = run.va_start.get().saturating_add(run.len.get());
            let offset = cursor.saturating_sub(run.va_start.get());
            let seg_end = run_end.min(end);
            let seg_len = seg_end.saturating_sub(cursor);
            let Some(seg_paddr) = run.paddr.get().checked_add(offset) else {
                out_segments.clear();
                return Err(GuestAccessError::AddressOverflow {
                    addr: GuestVAddr::new(cursor),
                    len: ByteLen::new(seg_len),
                });
            };
            out_segments.push(GuestMappedSegment {
                paddr: GuestPAddr::new(seg_paddr),
                len: ByteLen::new(seg_len),
                perms: memory_perm_to_guest_perms(run.perms),
            });
            cursor = seg_end;
            idx = idx.saturating_add(1);
        }
        Ok(epoch)
    }
}

/// Deterministic page-aligned coalescing free-list allocator over `[0, limit)` physical guest DRAM.
#[derive(Debug, Clone)]
struct PhysicalAllocator {
    free_ranges: BTreeMap<u64, u64>,
    limit: u64,
}

impl PhysicalAllocator {
    fn new(limit: u64) -> Self {
        let mut free_ranges = BTreeMap::new();
        if limit > 0 {
            free_ranges.insert(0, limit);
        }
        Self { free_ranges, limit }
    }

    fn alloc(&mut self, len: ByteLen) -> Option<GuestPAddr> {
        if len.is_zero() {
            return None;
        }
        let aligned_len = len
            .get()
            .checked_add(GUEST_PAGE_MASK)
            .map(|v| v & !GUEST_PAGE_MASK)?;
        if aligned_len >= FASTMEM_ALIGN_BYTES {
            let aligned_fit = self.free_ranges.iter().find_map(|(&start, &rlen)| {
                let range_end = start.checked_add(rlen)?;
                let aligned_start = start
                    .checked_add(FASTMEM_ALIGN_MASK)
                    .map(|v| v & !FASTMEM_ALIGN_MASK)?;
                let alloc_end = aligned_start.checked_add(aligned_len)?;
                (alloc_end <= range_end).then_some((start, rlen, aligned_start, alloc_end))
            });
            if let Some((start, rlen, aligned_start, alloc_end)) = aligned_fit {
                let _ = self.free_ranges.remove(&start);
                let prefix = aligned_start.saturating_sub(start);
                if prefix > 0 {
                    self.free_ranges.insert(start, prefix);
                }
                let range_end = start.checked_add(rlen)?;
                let suffix = range_end.saturating_sub(alloc_end);
                if suffix > 0 {
                    self.free_ranges.insert(alloc_end, suffix);
                }
                return Some(GuestPAddr::new(aligned_start));
            }
        }
        let (&start, &range_len) = self
            .free_ranges
            .iter()
            .find(|&(_, &rlen)| rlen >= aligned_len)?;
        let _ = self.free_ranges.remove(&start);
        let rem = range_len.checked_sub(aligned_len)?;
        if rem > 0 {
            let next_start = start.checked_add(aligned_len)?;
            self.free_ranges.insert(next_start, rem);
        }
        Some(GuestPAddr::new(start))
    }

    fn free(&mut self, paddr: GuestPAddr, len: ByteLen) -> bool {
        let start = paddr.get();
        let raw_len = len.get();
        if raw_len == 0 || (start & GUEST_PAGE_MASK) != 0 || (raw_len & GUEST_PAGE_MASK) != 0 {
            return false;
        }
        let Some(end) = start.checked_add(raw_len) else {
            return false;
        };
        if end > self.limit {
            return false;
        }

        let prev = self
            .free_ranges
            .range(..=start)
            .next_back()
            .map(|(&k, &v)| (k, v));
        if let Some((prev_start, prev_len)) = prev {
            let Some(prev_end) = prev_start.checked_add(prev_len) else {
                return false;
            };
            if prev_end > start {
                return false;
            }
        }

        let next = self
            .free_ranges
            .range(start..)
            .next()
            .map(|(&k, &v)| (k, v));
        if let Some((next_start, _)) = next
            && next_start < end
        {
            return false;
        }

        let mut new_start = start;
        let mut new_end = end;
        if let Some((prev_start, prev_len)) = prev
            && prev_start.checked_add(prev_len) == Some(start)
        {
            let _ = self.free_ranges.remove(&prev_start);
            new_start = prev_start;
        }
        if let Some((next_start, next_len)) = next
            && next_start == end
        {
            let Some(merged_end) = next_start.checked_add(next_len) else {
                return false;
            };
            let _ = self.free_ranges.remove(&next_start);
            new_end = merged_end;
        }
        let Some(new_len) = new_end.checked_sub(new_start) else {
            return false;
        };
        self.free_ranges.insert(new_start, new_len);
        true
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
    let mut apply_err: Option<PageTableError> = None;
    if host.fastmem_arena().is_some() {
        let backing_updates: Vec<VaBackingUpdate> = batch
            .va_updates
            .iter()
            .filter_map(|&u| match u {
                VaMappingUpdate::Map {
                    va_start,
                    len,
                    paddr,
                    perms,
                } => (!len.is_zero()).then_some(VaBackingUpdate {
                    va_start,
                    len,
                    mapping: Some((paddr, memory_perm_to_guest_perms(perms))),
                }),
                VaMappingUpdate::Unmap { va_start, len } => {
                    (!len.is_zero()).then_some(VaBackingUpdate {
                        va_start,
                        len,
                        mapping: None,
                    })
                }
            })
            .collect();
        host.apply_va_backing_change(
            &batch.physical_stamps,
            &backing_updates,
            batch.new_epoch,
            |tr| tr.prepare_batch(batch),
            |_tr, mut guard| {
                if let Err(err) = guard.apply_batch(batch) {
                    apply_err = Some(err);
                }
            },
        )
        .map_err(|err| RunnerError::MappingPublish(err.to_string()))?;
    } else {
        host.apply_mapping_change(
            &batch.physical_stamps,
            batch.new_epoch,
            |tr| tr.prepare_batch(batch),
            |_tr, mut guard| {
                if let Err(err) = guard.apply_batch(batch) {
                    apply_err = Some(err);
                }
            },
        )
        .map_err(|err| RunnerError::MappingPublish(err.to_string()))?;
    }
    if let Some(err) = apply_err {
        return Err(RunnerError::MappingPublish(format!(
            "published page table apply_batch failed: {err}"
        )));
    }
    Ok(())
}

impl MappingPublisher for HostMappingPublisher<'_> {
    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), RunnerError> {
        publish_batch_to_host(self.host, batch)?;
        for &(paddr, len) in &batch.released_physical {
            if !self.phys_alloc.free(paddr, len) {
                return Err(RunnerError::MappingPublish(format!(
                    "failed to reclaim released physical range ({paddr}, {len})"
                )));
            }
        }
        Ok(())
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

    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), RunnerError> {
        self.host
            .read_physical_bytes(paddr, dst)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))
    }
}

/// Layer 1 + Layer 2 execution environment binding two distinct SPSC guards on one [`HostMemory`]:
/// `WriterId::CpuCore(0)` for guest CPU accesses and `WriterId::HleService(0)` for all kernel/SVC/
/// IPC/mutex/time-shmem accesses (`#47 [B4]`, `#48 [B2]`).
struct HostRunnerEnv<'a> {
    host: &'a CliHostMemory,
    cpu: HostCpuMemoryAdapter<'a, PublishedTranslator, DynamicGpuProducerLander>,
    hle: HostMemoryAccessGuard<'a, PublishedTranslator, DynamicGpuProducerLander>,
    icache_scratch: Vec<PendingIcacheOp>,
    write_log_error: Rc<RefCell<Option<String>>>,
}

impl<'a> HostRunnerEnv<'a> {
    fn new(
        host: &'a CliHostMemory,
        cntfrq_el0: u32,
        write_log_error: Rc<RefCell<Option<String>>>,
    ) -> Result<Self, HostMemoryError> {
        let cpu = HostCpuMemoryAdapter::new(host, 0, 0, cntfrq_el0)?;
        let hle = host.open_producer_view(WriterId::HleService(0))?;
        Ok(Self {
            host,
            cpu,
            hle,
            icache_scratch: Vec::new(),
            write_log_error,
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

    fn ticks_executed(&self) -> u64 {
        self.cpu.ticks_executed()
    }

    fn set_cntpct_el0(&mut self, cntpct: u64) {
        self.cpu.set_cntpct_el0(cntpct);
    }

    fn drain_icache_invalidation(&mut self) -> IcacheDrain {
        // Drain accumulated write-log entries between quanta so long runs never saturate the
        // per-writer FIFO in `HostMemory`.
        if let Err(err) = self.host.drain_write_log(|_| ControlFlow::Continue(())) {
            let mut slot = self.write_log_error.borrow_mut();
            if slot.is_none() {
                *slot = Some(format!("failed to drain HostMemory write log: {err}"));
            }
        }
        let full_clear = self.cpu.drain_icache_ops(&mut self.icache_scratch);
        convert_icache_ops(full_clear, &self.icache_scratch)
    }
}

/// Allocates a [`CliHostMemory`] and registers `WriterId::CpuCore(0)`, `WriterId::HleService(0)`,
/// and `WriterId::HleService(1)` (GPU backend).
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
        DynamicGpuProducerLander::default(),
    )
    .map_err(|err| format!("failed to initialize HostMemory: {err}"))?;
    host.register_writer(WriterId::CpuCore(0))
        .map_err(|err| format!("failed to register CpuCore(0) writer: {err}"))?;
    host.register_writer(WriterId::HleService(0))
        .map_err(|err| format!("failed to register HleService(0) writer: {err}"))?;
    host.register_writer(GPU_WRITER_ID)
        .map_err(|err| format!("failed to register HleService(1) GPU writer: {err}"))?;
    Ok(host)
}

/// Allocates a shared-physical [`CliHostMemory`] paired with a 39-bit [`FastmemArena`] for
/// single-CPU `--cpu dynarmic` (`Exact`) execution (`Wave 5B`).
#[cfg(feature = "dynarmic")]
fn create_host_memory_with_fastmem(dram_bytes: u64) -> Result<CliHostMemory, String> {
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
    let (device_mem, arena) = DeviceMemory::new_shared_with_fastmem(
        config.dram_bytes,
        host_page_size,
        GUEST_ADDRESS_SPACE_BITS,
    )
    .map_err(|err| format!("failed to allocate shared fastmem DRAM: {err}"))?;
    let host = HostMemory::with_fastmem(
        config,
        device_mem,
        PublishedTranslator::new(MappingEpoch::ZERO),
        DynamicGpuProducerLander::default(),
        arena,
    )
    .map_err(|err| format!("failed to initialize fastmem HostMemory: {err}"))?
    .with_single_cpu_executor();
    host.register_writer(WriterId::CpuCore(0))
        .map_err(|err| format!("failed to register CpuCore(0) writer: {err}"))?;
    host.register_writer(WriterId::HleService(0))
        .map_err(|err| format!("failed to register HleService(0) writer: {err}"))?;
    host.register_writer(GPU_WRITER_ID)
        .map_err(|err| format!("failed to register HleService(1) GPU writer: {err}"))?;
    Ok(host)
}

/// Cleanly drains pending writes, unregisters all writers, and closes `HostMemory` admission.
fn teardown_host_memory(host: &CliHostMemory) -> Result<(), String> {
    let _ = host
        .drain_write_log(|_| ControlFlow::Continue(()))
        .map_err(|err| format!("failed to drain HostMemory write log on teardown: {err}"))?;
    host.unregister_writer(WriterId::CpuCore(0))
        .map_err(|err| format!("failed to unregister CpuCore(0) writer: {err}"))?;
    host.unregister_writer(WriterId::HleService(0))
        .map_err(|err| format!("failed to unregister HleService(0) writer: {err}"))?;
    host.unregister_writer(GPU_WRITER_ID)
        .map_err(|err| format!("failed to unregister HleService(1) GPU writer: {err}"))?;
    host.begin_shutdown();
    host.drain_and_close();
    Ok(())
}

/// Maps a [`GpuExecError`] returned by [`MaxwellChannelExecutor`] to a fail-closed [`NvResult`].
const fn map_gpu_exec_error(err: GpuExecError) -> NvResult {
    match err {
        GpuExecError::UnsupportedOp { .. } => NvResult::NotImplemented,
        GpuExecError::UnmappedGpuVa { .. } => NvResult::InvalidAddress,
        GpuExecError::LimitExceeded { .. } => NvResult::InsufficientMemory,
        GpuExecError::Front(_) | GpuExecError::InvalidSurface(_) => NvResult::BadValue,
    }
}

fn image_handle_from_id(image_id: u64) -> Option<ImageHandle> {
    let index = u32::try_from(image_id & u64::from(u32::MAX)).ok()?;
    let generation = u32::try_from(image_id >> 32).ok()?.max(1);
    ImageHandle::from_raw_parts(index, generation)
}

/// Maps a [`GuestAccessError`] from [`HostMemoryAccessGuard`] to [`GpuExecError`], preserving
/// coherence failures as `InvalidSurface("gpu_coherence_fault")` rather than `UnmappedGpuVa`.
const fn map_guest_access_error(
    err: GuestAccessError,
    gpu_va: GpuVAddr,
    len: ByteLen,
) -> GpuExecError {
    match err {
        GuestAccessError::CoherenceFault { .. } => {
            GpuExecError::InvalidSurface("gpu_coherence_fault")
        }
        GuestAccessError::Unmapped { .. }
        | GuestAccessError::PermissionDenied { .. }
        | GuestAccessError::Alignment { .. }
        | GuestAccessError::AddressOverflow { .. }
        | GuestAccessError::BufferLengthMismatch { .. } => {
            GpuExecError::UnmappedGpuVa { gpu_va, len }
        }
    }
}

/// Stack-local [`GpuMemoryBus`] bridging [`OwnedNvGpuAsView`] GPU VA translations and
/// [`SyncpointTable`] to one or more [`CliHostMemory`] instances under `WriterId::HleService(1)`.
struct CliGpuMemoryBus<'a> {
    guards: Vec<HostMemoryAccessGuard<'a, PublishedTranslator, DynamicGpuProducerLander>>,
    as_space: &'a OwnedNvGpuAsView,
    syncpoints: &'a mut SyncpointTable,
    gpu_time_ns: u64,
    land_handle: Option<VkMaxwell3dLandHandle>,
}

impl CliGpuMemoryBus<'_> {
    fn flush_overlapping_resident_surfaces(
        &mut self,
        gpu_va: GpuVAddr,
        len: usize,
    ) -> Result<(), GpuExecError> {
        let Some(handle) = self.land_handle.clone() else {
            return Ok(());
        };
        if len == 0 || handle.dirty_surface_count() == 0 {
            return Ok(());
        }
        let Ok(len_u64) = u64::try_from(len) else {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(u64::MAX),
            });
        };
        let mut phys_ranges = Vec::new();
        if self
            .resolve_backing_ranges(gpu_va, len_u64, &mut phys_ranges)
            .is_ok()
            && !phys_ranges.is_empty()
        {
            let _ = handle.land_overlapping_phys_ranges(&phys_ranges, self)?;
        }
        Ok(())
    }
}

impl GpuMemoryBus for CliGpuMemoryBus<'_> {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.flush_overlapping_resident_surfaces(gpu_va, dst.len())?;
        let total_len = ByteLen::new(u64::try_from(dst.len()).unwrap_or(u64::MAX));
        let Some(primary) = self.guards.first_mut() else {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: total_len,
            });
        };
        let mut cur_gpu_va = gpu_va.get();
        let mut remaining = dst;
        while !remaining.is_empty() {
            let rem_u64 =
                u64::try_from(remaining.len()).map_err(|_| GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: total_len,
                })?;
            let Some((guest_va, chunk_u64)) = self.as_space.translate_gpu_va(cur_gpu_va, rem_u64)
            else {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                });
            };
            let chunk_len =
                usize::try_from(chunk_u64).map_err(|_| GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                })?;
            let Some((head, tail)) = remaining.split_at_mut_checked(chunk_len) else {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                });
            };
            if head.is_empty() {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                });
            }
            primary.read_bytes(guest_va, head).map_err(|err| {
                map_guest_access_error(err, GpuVAddr::new(cur_gpu_va), ByteLen::new(chunk_u64))
            })?;
            cur_gpu_va = cur_gpu_va
                .checked_add(chunk_u64)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                })?;
            remaining = tail;
        }
        Ok(())
    }

    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        self.flush_overlapping_resident_surfaces(gpu_va, src.len())?;
        let total_len = ByteLen::new(u64::try_from(src.len()).unwrap_or(u64::MAX));
        if self.guards.is_empty() {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: total_len,
            });
        }
        let mut cur_gpu_va = gpu_va.get();
        let mut remaining = src;
        while !remaining.is_empty() {
            let rem_u64 =
                u64::try_from(remaining.len()).map_err(|_| GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: total_len,
                })?;
            let Some((guest_va, chunk_u64)) = self.as_space.translate_gpu_va(cur_gpu_va, rem_u64)
            else {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                });
            };
            let chunk_len =
                usize::try_from(chunk_u64).map_err(|_| GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                })?;
            let Some((head, tail)) = remaining.split_at_checked(chunk_len) else {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                });
            };
            if head.is_empty() {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                });
            }
            for guard in &mut self.guards {
                guard
                    .write_bytes(guest_va, GPU_WRITER_ID, head)
                    .map_err(|err| {
                        map_guest_access_error(
                            err,
                            GpuVAddr::new(cur_gpu_va),
                            ByteLen::new(chunk_u64),
                        )
                    })?;
            }
            cur_gpu_va = cur_gpu_va
                .checked_add(chunk_u64)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem_u64),
                })?;
            remaining = tail;
        }
        Ok(())
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.syncpoints
            .increment_sync(id, 1)
            .map(|_| ())
            .ok_or(GpuExecError::InvalidSurface("syncpoint id out of range"))
    }

    fn timestamp_ns(&self) -> u64 {
        self.gpu_time_ns
    }

    fn resolve_backing_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: u64,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        let Some(primary) = self.guards.first() else {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(len),
            });
        };
        if len == 0 || gpu_va.get().checked_add(len).is_none() {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(len),
            });
        }
        let mut cur_gpu_va = gpu_va.get();
        let mut rem = len;
        let mut phys_segs = Vec::new();
        while rem > 0 {
            let Some((guest_va, chunk_u64)) = self.as_space.translate_gpu_va(cur_gpu_va, rem)
            else {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem),
                });
            };
            if chunk_u64 == 0 {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem),
                });
            }
            let next_rem = rem
                .checked_sub(chunk_u64)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem),
                })?;
            phys_segs.clear();
            primary
                .translate_guest_range(guest_va, ByteLen::new(chunk_u64), &mut phys_segs)
                .map_err(|_| GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(chunk_u64),
                })?;
            for seg in &phys_segs {
                let seg_start = seg.paddr.get();
                let seg_len = seg.len.get();
                if let Some((prev_start, prev_len)) = out.last_mut()
                    && prev_start.checked_add(*prev_len) == Some(seg_start)
                    && let Some(merged) = prev_len.checked_add(seg_len)
                {
                    *prev_len = merged;
                } else {
                    out.push((seg_start, seg_len));
                }
            }
            cur_gpu_va = cur_gpu_va
                .checked_add(chunk_u64)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(cur_gpu_va),
                    len: ByteLen::new(rem),
                })?;
            rem = next_rem;
        }
        Ok(())
    }

    fn global_write_epoch(&self) -> Option<u64> {
        self.guards
            .first()
            .map(|primary| primary.host().global_write_epoch())
    }

    fn arm_ro_gpu_range(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
        let Some(primary) = self.guards.first() else {
            return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
        };
        if len.is_zero() {
            return Ok(Some(Vec::new()));
        }
        let mut raw_ranges = Vec::new();
        self.resolve_backing_ranges(gpu_va, len.get(), &mut raw_ranges)?;
        let phys_ranges: Vec<(GuestPAddr, ByteLen)> = raw_ranges
            .into_iter()
            .map(|(start, run_len)| (GuestPAddr::new(start), ByteLen::new(run_len)))
            .collect();
        match primary
            .host()
            .arm_ro_and_snapshot_physical_pages(&phys_ranges)
        {
            Ok(stamps) => Ok(Some(stamps)),
            Err(_) => Ok(None),
        }
    }

    fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
        self.guards
            .first()
            .is_some_and(|primary| primary.host().validate_physical_page_epochs(stamps))
    }

    fn gmmu_mapping_generation(&self) -> Option<u64> {
        Some(self.as_space.mapping_generation())
    }

    fn host_mapping_epoch(&self) -> Option<u64> {
        self.guards
            .first()
            .and_then(|primary| primary.host().translator().current_epoch())
            .map(MappingEpoch::get)
    }

    fn region_write_epoch_for_gpu_range(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
        let primary = self.guards.first()?;
        if len.is_zero() {
            return Some(0);
        }
        let mut raw_ranges = Vec::new();
        self.resolve_backing_ranges(gpu_va, len.get(), &mut raw_ranges)
            .ok()?;
        let phys_ranges: Vec<(GuestPAddr, ByteLen)> = raw_ranges
            .into_iter()
            .map(|(start, run_len)| (GuestPAddr::new(start), ByteLen::new(run_len)))
            .collect();
        Some(primary.host().region_write_epoch_for_ranges(&phys_ranges))
    }

    fn validate_gpu_page_epochs_for_range(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        stamps: &[(PageIndex, ContentEpoch)],
    ) -> bool {
        let Some(primary) = self.guards.first() else {
            return false;
        };
        if len.is_zero() {
            return stamps.is_empty() && primary.host().validate_physical_page_epochs(stamps);
        }
        let mut raw_ranges = Vec::new();
        if self
            .resolve_backing_ranges(gpu_va, len.get(), &mut raw_ranges)
            .is_err()
        {
            return false;
        }
        let mut unique_pages = Vec::new();
        for (start, run_len) in raw_ranges {
            if run_len == 0 {
                continue;
            }
            let Some(end) = start.checked_add(run_len) else {
                return false;
            };
            let Some(last_byte) = end.checked_sub(1) else {
                continue;
            };
            let start_page = start >> GUEST_PAGE_SHIFT;
            let end_page = (last_byte >> GUEST_PAGE_SHIFT).saturating_add(1);
            for page_idx in start_page..end_page {
                unique_pages.push(PageIndex::new(page_idx));
            }
        }
        unique_pages.sort_unstable();
        unique_pages.dedup();
        if stamps.len() != unique_pages.len()
            || !stamps
                .iter()
                .zip(unique_pages.iter())
                .all(|(&(stamp_page, _), &expected_page)| stamp_page == expected_page)
        {
            return false;
        }
        primary.host().validate_physical_page_epochs(stamps)
    }

    fn resolve_gpu_physical_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        self.resolve_backing_ranges(gpu_va, len.get(), out)
    }

    fn mark_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        if phys_ranges.is_empty() {
            return Ok(());
        }
        let handle = image_handle_from_id(image_id)
            .ok_or(GpuExecError::InvalidSurface("invalid_image_handle"))?;
        let ranges: Vec<(GuestPAddr, ByteLen)> = phys_ranges
            .iter()
            .map(|&(start, len)| (GuestPAddr::new(start), ByteLen::new(len)))
            .collect();
        let fence_seq = GpuFenceSeq::new(work_seq.get());
        for guard in &self.guards {
            guard
                .host()
                .mark_image_producer_physical_ranges(handle, &ranges, fence_seq, work_seq)
                .map_err(|_| {
                    GpuExecError::InvalidSurface("mark_image_producer_physical_ranges_failed")
                })?;
        }
        Ok(())
    }

    fn land_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        writes: &[(u64, &[u8])],
        still_current: bool,
    ) -> Result<bool, GpuExecError> {
        if self.guards.is_empty() {
            return Err(GpuExecError::InvalidSurface(
                "land_gpu_image_producer_ranges_no_host",
            ));
        }
        let mut all_committed = true;
        for guard in &self.guards {
            let committed =
                commit_image_landing_to_host(guard.host(), image_id, writes, still_current)?;
            all_committed &= committed;
        }
        Ok(all_committed)
    }
}

type SharedLiveTraceRecorder = Arc<Mutex<Option<LiveTraceRecorder>>>;

fn record_live_trace_drop(recorder: &SharedLiveTraceRecorder) {
    if let Ok(mut guard) = recorder.lock()
        && let Some(rec) = guard.as_mut()
    {
        rec.record_capture_drop();
    }
}

struct RecordingGpuBus<'a> {
    inner: CliGpuMemoryBus<'a>,
    recorder: Option<&'a SharedLiveTraceRecorder>,
}

impl RecordingGpuBus<'_> {
    fn sync_gpu_access(&self, gpu_va: GpuVAddr, data: &[u8], is_gpu_write: bool) {
        let Some(rec_arc) = self.recorder else {
            return;
        };
        if data.is_empty() {
            return;
        }
        let Ok(mut guard) = rec_arc.lock() else {
            return;
        };
        let Some(rec) = guard.as_mut() else {
            return;
        };
        let Some(primary) = self.inner.guards.first() else {
            rec.record_capture_drop();
            return;
        };
        let mut cur_va = gpu_va.get();
        let mut off = 0_usize;
        let Ok(mut rem) = u64::try_from(data.len()) else {
            rec.record_capture_drop();
            return;
        };
        let mut phys_segs = Vec::new();
        while rem != 0 {
            let Some((guest_va, chunk_u64)) = self.inner.as_space.translate_gpu_va(cur_va, rem)
            else {
                rec.record_capture_drop();
                break;
            };
            phys_segs.clear();
            if primary
                .translate_guest_range(guest_va, ByteLen::new(chunk_u64), &mut phys_segs)
                .is_err()
            {
                rec.record_capture_drop();
                break;
            }
            let mut seg_va = cur_va;
            for seg in &phys_segs {
                let seg_len = seg.len.get();
                let Ok(take) = usize::try_from(seg_len) else {
                    rec.record_capture_drop();
                    return;
                };
                rec.sync_gpu_mapping(GpuVAddr::new(seg_va), seg.paddr, seg.len);
                if let Some(slice) = data.get(off..off.saturating_add(take)) {
                    if is_gpu_write {
                        rec.record_gpu_write(seg.paddr, slice);
                    } else {
                        rec.sync_cpu_bytes(seg.paddr, slice);
                    }
                } else {
                    rec.record_capture_drop();
                }
                off = off.saturating_add(take);
                seg_va = seg_va.saturating_add(seg_len);
            }
            cur_va = cur_va.saturating_add(chunk_u64);
            rem = rem.saturating_sub(chunk_u64);
        }
    }
}

impl GpuMemoryBus for RecordingGpuBus<'_> {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.inner.read_gpu(gpu_va, dst)?;
        self.sync_gpu_access(gpu_va, dst, false);
        Ok(())
    }

    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        self.inner.write_gpu(gpu_va, src)?;
        self.sync_gpu_access(gpu_va, src, true);
        Ok(())
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.inner.increment_syncpoint(id)?;
        if let Some(rec_arc) = self.recorder
            && let Some(slot) = self.inner.syncpoints.slot(id)
            && let Ok(mut guard) = rec_arc.lock()
            && let Some(rec) = guard.as_mut()
        {
            rec.record_syncpoint(id, u64::from(slot.min_val));
        }
        Ok(())
    }

    fn timestamp_ns(&self) -> u64 {
        self.inner.timestamp_ns()
    }

    fn resolve_backing_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: u64,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        self.inner.resolve_backing_ranges(gpu_va, len, out)
    }

    fn global_write_epoch(&self) -> Option<u64> {
        self.inner.global_write_epoch()
    }

    fn arm_ro_gpu_range(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
        self.inner.arm_ro_gpu_range(gpu_va, len)
    }

    fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
        self.inner.validate_gpu_page_epochs(stamps)
    }

    fn gmmu_mapping_generation(&self) -> Option<u64> {
        self.inner.gmmu_mapping_generation()
    }

    fn host_mapping_epoch(&self) -> Option<u64> {
        self.inner.host_mapping_epoch()
    }

    fn region_write_epoch_for_gpu_range(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
        self.inner.region_write_epoch_for_gpu_range(gpu_va, len)
    }

    fn validate_gpu_page_epochs_for_range(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        stamps: &[(PageIndex, ContentEpoch)],
    ) -> bool {
        self.inner
            .validate_gpu_page_epochs_for_range(gpu_va, len, stamps)
    }

    fn resolve_gpu_physical_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        self.inner.resolve_gpu_physical_ranges(gpu_va, len, out)
    }

    fn mark_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        self.inner
            .mark_gpu_image_producer_ranges(image_id, phys_ranges, work_seq)
    }

    fn land_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        writes: &[(u64, &[u8])],
        still_current: bool,
    ) -> Result<bool, GpuExecError> {
        self.inner
            .land_gpu_image_producer_ranges(image_id, writes, still_current)
    }
}

/// Maximum distinct GPU execution error detail strings tracked per run before incrementing
/// `exec_errors_overflow`.
const MAX_GPU_EXEC_ERROR_KINDS: usize = 32;

/// Bounded per-run Maxwell GPU execution counters and error breakdown (`#127 D-W10-5`, `#128`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CliGpuExecDiagnostics {
    vk_validation: bool,
    submits_ok: u64,
    clears_3d: u64,
    draws_3d: u64,
    blits_2d: u64,
    blits_2d_cpu_fallback: u64,
    dma_ops: u64,
    i2m_uploads: u64,
    compute_dispatches: u64,
    pipelines_evicted: u64,
    pipeline_cache_loaded: u64,
    pipeline_cache_rebuilt: u64,
    pipeline_cache_saved: u64,
    pipeline_cache_save_errors: u64,
    last_pipeline_cache_save_error: Option<String>,
    shader_watchdog_reports: u64,
    last_shader_watchdog: Option<String>,
    failed_shader_dump_errors: u64,
    last_failed_shader_dump_error: Option<String>,
    ssbo_probed_bytes: u64,
    ssbo_alias_rejects: u64,
    null_texture_bindings: u64,
    zero_cbuf_bindings: u64,
    oob_vertex_index_draws: u64,
    volatile_promotions: u64,
    epoch_fast_hits: u64,
    epoch_fallback_hits: u64,
    texture_verify_mismatches: u64,
    resident_rt_hits: u64,
    resident_rt_misses: u64,
    resident_rt_landings: u64,
    resident_rt_as_tex_hits: u64,
    resident_rt_feedback_copies: u64,
    resident_2d_blits: u64,
    rt_verify_mismatches: u64,
    rt_verify_skipped: u64,
    /// Monotonic count of NVDEC submit attempts (`NvDrvState::nvdec_submits`).
    nvdec_submits: u64,
    /// Monotonic count of failed NVDEC submits (`NvDrvState::nvdec_errors`).
    nvdec_errors: u64,
    /// Monotonic count of completed VIC submits (`NvDrvState::vic_submits`).
    vic_submits: u64,
    /// Monotonic count of failed VIC submits (`NvDrvState::vic_errors`).
    vic_errors: u64,
    exec_errors: BTreeMap<String, u64>,
    /// Distinct `exec_errors` details in first-seen order (the first one is usually the cause).
    exec_error_order: Vec<String>,
    exec_errors_overflow: u64,
}

/// Host `--romfs-dir` backing-file I/O and LRU cache diagnostics (`#160 D-W15-2`, `#161 [D1]`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CliRomFsDiagnostics {
    io_errors: u64,
    last_io_error: Option<String>,
    open_files: usize,
    evictions: u64,
}

impl CliRomFsDiagnostics {
    fn from_host_romfs(storage: &HostDirRomFsStorage) -> Self {
        let (open_files, _open_count, evictions) = storage.open_file_stats();
        Self {
            io_errors: storage.io_errors(),
            last_io_error: storage.last_io_error(),
            open_files,
            evictions,
        }
    }
}

impl CliGpuExecDiagnostics {
    fn new(vk_validation: bool) -> Self {
        Self {
            vk_validation,
            ..Self::default()
        }
    }

    fn sync_sink_diag(&mut self, sink_3d: &VkMaxwell3dSink, sink_compute: &VkKeplerComputeSink) {
        self.pipelines_evicted = sink_3d.pipelines_evicted();
        self.pipeline_cache_loaded = sink_3d.pipeline_cache_loaded();
        self.pipeline_cache_rebuilt = sink_3d.pipeline_cache_rebuilt();
        self.pipeline_cache_saved = sink_3d.pipeline_cache_saved();
        self.pipeline_cache_save_errors = sink_3d.pipeline_cache_save_errors();
        self.last_pipeline_cache_save_error = sink_3d.last_pipeline_cache_save_error();
        self.shader_watchdog_reports = sink_3d.shader_watchdog_reports();
        self.last_shader_watchdog = sink_3d.last_shader_watchdog().map(str::to_owned);
        self.failed_shader_dump_errors = sink_3d.failed_shader_dump_errors();
        self.last_failed_shader_dump_error =
            sink_3d.last_failed_shader_dump_error().map(str::to_owned);
        self.ssbo_probed_bytes = sink_3d
            .ssbo_probed_bytes()
            .saturating_add(sink_compute.ssbo_probed_bytes());
        self.ssbo_alias_rejects = sink_3d
            .ssbo_alias_rejects()
            .saturating_add(sink_compute.ssbo_alias_rejects());
        self.null_texture_bindings = sink_3d
            .null_texture_bindings()
            .saturating_add(sink_compute.null_texture_bindings());
        self.zero_cbuf_bindings = sink_3d
            .zero_cbuf_bindings()
            .saturating_add(sink_compute.zero_cbuf_bindings());
        self.oob_vertex_index_draws = sink_3d.oob_vertex_index_draws();
        self.volatile_promotions = sink_3d.volatile_promotions();
        self.epoch_fast_hits = sink_3d.epoch_fast_hits();
        self.epoch_fallback_hits = sink_3d.epoch_fallback_hits();
        self.texture_verify_mismatches = sink_3d.texture_verify_mismatches();
        self.resident_rt_hits = sink_3d.resident_rt_hits();
        self.resident_rt_misses = sink_3d.resident_rt_misses();
        self.resident_rt_landings = sink_3d.resident_rt_landings();
        self.resident_rt_as_tex_hits = sink_3d.resident_rt_as_tex_hits();
        self.resident_rt_feedback_copies = sink_3d.resident_rt_feedback_copies();
        self.resident_2d_blits = sink_3d.resident_2d_blits();
        self.rt_verify_mismatches = sink_3d.rt_verify_mismatches();
        self.rt_verify_skipped = sink_3d.rt_verify_skipped();
    }

    fn record_ok(&mut self, stats: SubmitStats) {
        self.submits_ok = self.submits_ok.saturating_add(1);
        self.clears_3d = self.clears_3d.saturating_add(stats.clears_3d);
        self.draws_3d = self.draws_3d.saturating_add(stats.draws_3d);
        self.blits_2d = self.blits_2d.saturating_add(stats.blits_2d);
        self.blits_2d_cpu_fallback = self
            .blits_2d_cpu_fallback
            .saturating_add(stats.blits_2d_cpu_fallback);
        self.dma_ops = self
            .dma_ops
            .saturating_add(stats.dma_copies.saturating_add(stats.dma_clears));
        self.i2m_uploads = self.i2m_uploads.saturating_add(stats.i2m_uploads);
        self.compute_dispatches = self
            .compute_dispatches
            .saturating_add(stats.compute_dispatches);
    }

    /// `(detail, count)` in first-seen order.
    fn exec_errors_in_order(&self) -> impl Iterator<Item = (&str, u64)> {
        self.exec_error_order.iter().map(|detail| {
            (
                detail.as_str(),
                self.exec_errors.get(detail).copied().unwrap_or(0),
            )
        })
    }

    fn record_err(&mut self, label: String) {
        if let Some(count) = self.exec_errors.get_mut(&label) {
            *count = count.saturating_add(1);
        } else if self.exec_errors.len() < MAX_GPU_EXEC_ERROR_KINDS {
            self.exec_error_order.push(label.clone());
            let _ = self.exec_errors.insert(label, 1);
        } else {
            self.exec_errors_overflow = self.exec_errors_overflow.saturating_add(1);
        }
    }
}

fn format_gpu_exec_error_label(
    err: &GpuExecError,
    vk_3d_error: Option<&str>,
    vk_compute_error: Option<&str>,
    vk_2d_error: Option<&str>,
) -> String {
    match err {
        GpuExecError::InvalidSurface(
            tag @ ("maxwell3d_vk_backend_error"
            | "maxwell3d_vs_translate_failed"
            | "maxwell3d_fs_translate_failed"),
        ) => {
            if let Some(detail) = vk_3d_error {
                format!("{tag}: {detail}")
            } else {
                err.to_string()
            }
        }
        GpuExecError::InvalidSurface(
            tag @ ("vk_compute_init_failed"
            | "kepler_compute_shader_translate_failed"
            | "vk_compute_dispatch_failed"
            | "vk_compute_worker_disconnected"),
        ) => {
            if let Some(detail) = vk_compute_error {
                format!("{tag}: {detail}")
            } else {
                err.to_string()
            }
        }
        GpuExecError::UnsupportedOp {
            op:
                tag @ ("fermi2d_vk_init"
                | "fermi2d_vk_blit"
                | "fermi2d_worker_spawn"
                | "fermi2d_worker_send"
                | "fermi2d_worker_recv"
                | "fermi2d_worker_dead"),
        } => {
            if let Some(detail) = vk_2d_error {
                format!("{tag}: {detail}")
            } else {
                err.to_string()
            }
        }
        _ => err.to_string(),
    }
}

fn snapshot_gpu_exec_diag(diag: &Arc<Mutex<CliGpuExecDiagnostics>>) -> CliGpuExecDiagnostics {
    diag.lock().map_or_default(|g| g.clone())
}

fn snapshot_gpu_exec_diag_with_nvdrv(
    diag: &Arc<Mutex<CliGpuExecDiagnostics>>,
    nvdrv_state: &Arc<Mutex<NvDrvState>>,
) -> CliGpuExecDiagnostics {
    let mut snap = snapshot_gpu_exec_diag(diag);
    if let Ok(nv) = nvdrv_state.lock() {
        snap.nvdec_submits = nv.nvdec_submits();
        snap.nvdec_errors = nv.nvdec_errors();
        snap.vic_submits = nv.vic_submits();
        snap.vic_errors = nv.vic_errors();
    }
    snap
}

/// Concrete Phase 1 `nvdrv` GPU command-channel backend backed by [`MaxwellChannelExecutor`]
/// and one or more [`CliHostMemory`] instances (1 host in `GuestMachine`, 2 mirrored hosts in
/// `VerifySession`).
///
/// # Preconditions (`Wave 7C [D1]`)
/// Phase 1 executes single-threaded and non-reentrantly: each call to
/// [`NvGpuChannelBackend::read_guest_bytes`] or [`NvGpuChannelBackend::submit_gpfifo`] opens a
/// short-lived `WriterId::HleService(1)` producer view on each [`CliHostMemory`] and drops it
/// before returning, guaranteeing no concurrent `HleService(1)` producer views exist.
/// Records operations the GPU backend could not run. Only the failed operation is lost, as in
/// `Vibeden`: rejecting the whole submission would also drop every later draw of the frame.
struct SkippedGpuOps<'a> {
    diag: &'a Mutex<CliGpuExecDiagnostics>,
    live: Option<&'a LiveControlMetrics>,
}

impl SkippedGpuOps<'_> {
    fn record(&self, label: String) -> bool {
        if let Ok(mut diag) = self.diag.lock() {
            diag.record_err(label);
        }
        if let Some(live) = self.live {
            live.record_gpu_device_error();
        }
        true
    }
}

struct SharedMaxwell3dSink<'a> {
    sink: &'a RefCell<&'a mut VkMaxwell3dSink>,
    skipped: &'a SkippedGpuOps<'a>,
}

impl Maxwell3dDrawSink for SharedMaxwell3dSink<'_> {
    fn clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.sink
            .try_borrow_mut()
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_sink_reentrant_borrow"))?
            .clear(cmd, bus)
    }

    fn draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.sink
            .try_borrow_mut()
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_sink_reentrant_borrow"))?
            .draw(cmd, bus)
    }

    fn skip_failed(&mut self, err: &GpuExecError) -> bool {
        let sink_ref = self.sink.try_borrow().ok();
        let vk_err = sink_ref.as_deref().and_then(|s| s.last_vk_error());
        self.skipped
            .record(format_gpu_exec_error_label(err, vk_err, None, None))
    }
}

fn fermi2d_surface_phys_ranges(
    surf: &viberden_gpu_core::Fermi2dSurface,
    bus: &dyn GpuMemoryBus,
    out: &mut Vec<(u64, u64)>,
) -> bool {
    let Ok(footprint) = viberden_gpu_vk::fermi_2d_sink::fermi2d_surface_footprint_bytes(surf)
    else {
        return false;
    };
    footprint > 0
        && bus
            .resolve_gpu_physical_ranges(surf.address, viberden_types::ByteLen::new(footprint), out)
            .is_ok()
}

struct UnifiedFermi2dSink<'a> {
    skipped: &'a SkippedGpuOps<'a>,
    sink_3d: &'a RefCell<&'a mut VkMaxwell3dSink>,
    sink_2d: &'a mut VkFermi2dSink,
    land_handle: Option<&'a VkMaxwell3dLandHandle>,
}

impl Fermi2dBlitSink for UnifiedFermi2dSink<'_> {
    fn can_execute_2d_blit(&self, op: &Maxwell2dBlitOp) -> bool {
        self.sink_3d
            .try_borrow()
            .is_ok_and(|s| s.can_execute_resident_2d_blit(op))
            || self.sink_2d.can_execute_2d_blit(op)
    }

    fn blit_2d(
        &mut self,
        op: &Maxwell2dBlitOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let handled = self
            .sink_3d
            .try_borrow_mut()
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_sink_reentrant_borrow"))?
            .try_resident_blit_2d(op, bus)?;
        if handled {
            return Ok(());
        }
        if let Some(handle) = self.land_handle
            && handle.dirty_surface_count() > 0
        {
            let mut ranges = Vec::new();
            let resolved = fermi2d_surface_phys_ranges(&op.src, bus, &mut ranges)
                && fermi2d_surface_phys_ranges(&op.dst, bus, &mut ranges)
                && !ranges.is_empty();
            if resolved {
                let _ = handle.land_overlapping_phys_ranges(&ranges, bus)?;
            } else {
                let _ = handle.land_all_dirty_surfaces(bus)?;
            }
        }
        self.sink_2d.blit_2d(op, bus)
    }

    fn skip_failed(&mut self, err: &GpuExecError) -> bool {
        self.skipped.record(format_gpu_exec_error_label(
            err,
            None,
            None,
            self.sink_2d.last_vk_error(),
        ))
    }
}

struct FlushBeforeComputeSink<'a> {
    skipped: &'a SkippedGpuOps<'a>,
    inner: &'a mut VkKeplerComputeSink,
    land_handle: Option<&'a VkMaxwell3dLandHandle>,
}

impl KeplerComputeSink for FlushBeforeComputeSink<'_> {
    fn dispatch(
        &mut self,
        snapshot: &KeplerComputeDispatchSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if let Some(handle) = self.land_handle
            && handle.dirty_surface_count() > 0
        {
            let _ = handle.land_all_dirty_surfaces(bus)?;
        }
        self.inner.dispatch(snapshot, bus)
    }

    fn skip_failed(&mut self, err: &GpuExecError) -> bool {
        self.skipped.record(format_gpu_exec_error_label(
            err,
            None,
            self.inner.last_vk_error(),
            None,
        ))
    }
}

struct CliMaxwellGpuBackend {
    hosts: Vec<Arc<CliHostMemory>>,
    executors: BTreeMap<i32, MaxwellChannelExecutor>,
    sink_3d: VkMaxwell3dSink,
    sink_compute: VkKeplerComputeSink,
    sink_2d: VkFermi2dSink,
    land_handle: Option<VkMaxwell3dLandHandle>,
    diag: Arc<Mutex<CliGpuExecDiagnostics>>,
    live_control: Option<Arc<LiveControlMetrics>>,
    trace_recorder: Option<SharedLiveTraceRecorder>,
    next_work_seq: u64,
}

/// Resolves `path` to `(resolved_path, containment_key)` by canonicalizing the deepest existing
/// ancestor and re-appending only genuinely absent (`ErrorKind::NotFound`) leaf components.
/// Fails closed (`None`) if any component exists on disk (e.g., dangling symlink or Windows
/// reparse point / junction whose target is absent) yet fails `canonicalize`, or if no existing
/// canonicalizable ancestor is found (`#322 [B4]`, `#326 [B]`).
fn normalize_path_for_containment(path: &Path) -> Option<(PathBuf, PathBuf)> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut cleaned = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                let _ = cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    let mut existing = cleaned.as_path();
    let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
    let resolved = loop {
        if let Ok(canon) = std::fs::canonicalize(existing) {
            let mut full = canon;
            for part in tail.into_iter().rev() {
                full.push(part);
            }
            break full;
        }
        // Distinguish genuinely absent components from existing reparse points / dangling
        // symlinks / unresolvable entries (#326 [B]).
        match std::fs::symlink_metadata(existing) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let (Some(parent), Some(name)) = (existing.parent(), existing.file_name()) else {
                    return None;
                };
                tail.push(name);
                existing = parent;
            }
            Ok(_) | Err(_) => return None,
        }
    };
    #[cfg(windows)]
    let containment_key = {
        let s = resolved.to_string_lossy();
        let trimmed = s.strip_prefix(r"\\?\").unwrap_or(&s);
        PathBuf::from(trimmed.to_ascii_lowercase())
    };
    #[cfg(not(windows))]
    let containment_key = resolved.clone();
    Some((resolved, containment_key))
}

fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[expect(
    clippy::disallowed_methods,
    reason = "CLI entrypoint resolves host-private pipeline cache root from OS standard cache env var (#322 B2)"
)]
fn host_private_pipeline_cache_root() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA");
        host_private_pipeline_cache_root_from(local.as_deref(), None)
    }
    #[cfg(not(windows))]
    {
        let xdg = std::env::var_os("XDG_CACHE_HOME");
        let home = std::env::var_os("HOME");
        host_private_pipeline_cache_root_from(xdg.as_deref(), home.as_deref())
    }
}

/// Resolves the host-private cache root strictly from user-owned environment variables, failing
/// closed (`None`) when unset rather than falling back to shared `/tmp` (`#322 [B4]`).
fn host_private_pipeline_cache_root_from(
    primary_cache_dir: Option<&std::ffi::OsStr>,
    unix_home_dir: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    let env = viberden_session::UserDataEnv {
        windows_local_appdata: primary_cache_dir,
        unix_xdg_cache_home: primary_cache_dir,
        unix_home: unix_home_dir,
        is_windows: cfg!(windows) && unix_home_dir.is_none(),
        ..viberden_session::UserDataEnv::default()
    };
    viberden_session::resolve_host_private_pipeline_cache_root(&env)
}

/// Resolves a host-private `VkPipelineCache` path keyed by canonical `sd_dir` hash, failing closed
/// (`None`) if any path contains an unresolvable reparse point/symlink or if the resolved path
/// falls inside any guest-visible root (`sd_dir`, `save_dir`, `nand_dir`) (`#322 [B2]`, `#323 [B1]`,
/// `#326 [B]`).
fn resolve_private_pipeline_cache_path(
    sd_dir: &Path,
    guest_visible_roots: &[&Path],
    host_cache_root: &Path,
) -> Option<PathBuf> {
    let (_, sd_key) = normalize_path_for_containment(sd_dir)?;
    let sd_hash = fnv1a_64_bytes(sd_key.to_string_lossy().as_bytes());
    let candidate = host_cache_root
        .join(format!("{sd_hash:016x}"))
        .join("maxwell3d.vkcache");
    let (resolved_candidate, cand_key) = normalize_path_for_containment(&candidate)?;
    if cand_key.starts_with(&sd_key) {
        return None;
    }
    for &root in guest_visible_roots {
        let (_, root_key) = normalize_path_for_containment(root)?;
        if cand_key.starts_with(&root_key) {
            return None;
        }
    }
    Some(resolved_candidate)
}

/// Host-private on-disk `VkPipelineCache` path when `--sd-dir` is configured (`#312 [D6]`, `#322 [B2]`, `#323 [B1]`).
fn default_pipeline_cache_path(
    sd_dir: Option<&Path>,
    save_dir: Option<&Path>,
    nand_dir: Option<&Path>,
) -> Option<PathBuf> {
    let sd = sd_dir?;
    let host_root = host_private_pipeline_cache_root()?;
    let mut guest_roots: Vec<&Path> = Vec::with_capacity(2);
    if let Some(save) = save_dir {
        guest_roots.push(save);
    }
    if let Some(nand) = nand_dir {
        guest_roots.push(nand);
    }
    resolve_private_pipeline_cache_path(sd, &guest_roots, &host_root)
}

impl CliMaxwellGpuBackend {
    #[expect(
        clippy::too_many_arguments,
        reason = "passes host memories, policies, validation, GPU filter, resolution scale, pipeline cache, dump dir, control, and recorder explicitly"
    )]
    fn new_with_options(
        hosts: Vec<Arc<CliHostMemory>>,
        policies: PolicySet,
        vk_validation: bool,
        gpu_adapter: Option<String>,
        resolution_scale: viberden_session::ResolutionScale,
        pipeline_cache_path: Option<PathBuf>,
        shader_dump: Option<viberden_gpu_vk::ShaderDumpTarget>,
        live_control: Option<Arc<LiveControlMetrics>>,
        trace_recorder: Option<SharedLiveTraceRecorder>,
    ) -> Result<Self, String> {
        if hosts.is_empty() {
            return Err(String::from(
                "CliMaxwellGpuBackend requires at least one HostMemory",
            ));
        }
        // Re-validate containment/reparse-point safety immediately before constructing the sink
        // so dangling junctions/symlinks are rejected even on direct callers (#326 [B]).
        let verified_cache_path = pipeline_cache_path
            .and_then(|p| normalize_path_for_containment(&p).map(|(resolved, _)| resolved));
        let mut sink_3d = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: policies.gpu_residency_mode(),
            policies: policies.clone(),
            validation: vk_validation,
            device_name_filter: gpu_adapter.clone(),
            resolution_scale,
            pipeline_cache_path: verified_cache_path,
        });
        sink_3d.set_shader_dump(shader_dump);
        sink_3d.set_rdc_capture(
            live_control
                .as_ref()
                .map(|live| Arc::clone(&live.rdc_capture)),
        );
        let land_handle = (policies.gpu_residency_mode() != GpuResidencyMode::Exact)
            .then(|| sink_3d.land_handle());
        if let Some(ref handle) = land_handle {
            for host in &hosts {
                host.lander()
                    .attach_land_handle(handle.clone(), Arc::downgrade(host));
            }
        }
        let sink_compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            policies,
            validation: vk_validation,
            device_name_filter: gpu_adapter.clone(),
        });
        let sink_2d = VkFermi2dSink::new(VkFermi2dSinkConfig {
            validation: vk_validation,
            device_name_filter: gpu_adapter,
        });
        let diag = Arc::new(Mutex::new(CliGpuExecDiagnostics::new(
            sink_3d.validation_enabled(),
        )));
        Ok(Self {
            hosts,
            executors: BTreeMap::new(),
            sink_3d,
            sink_compute,
            sink_2d,
            land_handle,
            diag,
            live_control,
            trace_recorder,
            next_work_seq: 0,
        })
    }

    #[cfg(test)]
    fn new(hosts: Vec<Arc<CliHostMemory>>, policies: PolicySet) -> Result<Self, String> {
        Self::new_with_options(
            hosts,
            policies,
            cfg!(debug_assertions),
            None,
            viberden_session::ResolutionScale::Native,
            None,
            None,
            None,
            None,
        )
    }

    fn diagnostics(&self) -> Arc<Mutex<CliGpuExecDiagnostics>> {
        Arc::clone(&self.diag)
    }
}

impl Drop for CliMaxwellGpuBackend {
    fn drop(&mut self) {
        self.sink_3d.shutdown_worker();
        for host in &self.hosts {
            host.lander().detach();
        }
        if let Ok(mut diag) = self.diag.lock() {
            diag.sync_sink_diag(&self.sink_3d, &self.sink_compute);
        }
    }
}

impl CliMaxwellGpuBackend {}

impl NvGpuChannelBackend for CliMaxwellGpuBackend {
    fn submit_gpfifo(
        &mut self,
        channel_fd: i32,
        entries: &[u64],
        as_space: &OwnedNvGpuAsView,
        syncpoints: &mut SyncpointTable,
        gpu_time_ns: u64,
    ) -> NvResult {
        if !self.executors.contains_key(&channel_fd) {
            if self.executors.len() >= MAX_GPU_CHANNELS {
                return NvResult::InsufficientMemory;
            }
            let Ok(channel_index) = u32::try_from(channel_fd) else {
                return NvResult::BadValue;
            };
            let Some(channel_handle) = ChannelHandle::from_raw_parts(channel_index, 1) else {
                return NvResult::BadValue;
            };
            let Ok(executor) = MaxwellChannelExecutor::with_defaults(channel_handle) else {
                return NvResult::InvalidState;
            };
            let _ = self.executors.insert(channel_fd, executor);
        }

        let mut guards = Vec::with_capacity(self.hosts.len());
        for host in &self.hosts {
            let Ok(guard) = host.open_producer_view(GPU_WRITER_ID) else {
                return NvResult::InvalidState;
            };
            guards.push(guard);
        }

        let Ok(channel_index) = u32::try_from(channel_fd) else {
            return NvResult::BadValue;
        };
        let Some(channel_handle) = ChannelHandle::from_raw_parts(channel_index, 1) else {
            return NvResult::BadValue;
        };
        let Some(executor) = self.executors.get_mut(&channel_fd) else {
            return NvResult::InvalidState;
        };
        let work_seq = WorkSeq::new(self.next_work_seq);
        self.next_work_seq = self.next_work_seq.saturating_add(1);
        let mut bus = RecordingGpuBus {
            inner: CliGpuMemoryBus {
                guards,
                as_space,
                syncpoints,
                gpu_time_ns,
                land_handle: self.land_handle.clone(),
            },
            recorder: self.trace_recorder.as_ref(),
        };
        let skipped = SkippedGpuOps {
            diag: &self.diag,
            live: self.live_control.as_deref(),
        };
        let sink_3d_cell = RefCell::new(&mut self.sink_3d);
        let mut sink_3d = SharedMaxwell3dSink {
            sink: &sink_3d_cell,
            skipped: &skipped,
        };
        let mut sink_compute = FlushBeforeComputeSink {
            skipped: &skipped,
            inner: &mut self.sink_compute,
            land_handle: self.land_handle.as_ref(),
        };
        let mut sink_2d = UnifiedFermi2dSink {
            skipped: &skipped,
            sink_3d: &sink_3d_cell,
            sink_2d: &mut self.sink_2d,
            land_handle: self.land_handle.as_ref(),
        };
        match executor.submit_gpfifo_with_all_sinks(
            work_seq,
            entries,
            &mut bus,
            &mut sink_3d,
            &mut sink_compute,
            &mut sink_2d,
        ) {
            Ok(stats) => {
                if let Some(rec_arc) = &self.trace_recorder
                    && let Ok(mut guard) = rec_arc.lock()
                    && let Some(rec) = guard.as_mut()
                {
                    rec.record_gpu_submit(channel_handle, entries);
                }
                if let Ok(mut d) = self.diag.lock() {
                    d.record_ok(stats);
                    d.sync_sink_diag(&self.sink_3d, &self.sink_compute);
                }
                NvResult::Success
            }
            Err(err) => {
                let label = format_gpu_exec_error_label(
                    &err,
                    self.sink_3d.last_vk_error(),
                    self.sink_compute.last_vk_error(),
                    self.sink_2d.last_vk_error(),
                );
                if let Ok(mut d) = self.diag.lock() {
                    d.record_err(label);
                    d.sync_sink_diag(&self.sink_3d, &self.sink_compute);
                }
                if let Some(live) = &self.live_control {
                    live.record_gpu_device_error();
                }
                map_gpu_exec_error(err)
            }
        }
    }

    fn read_guest_bytes(&mut self, va: GuestVAddr, dst: &mut [u8]) -> Result<(), NvResult> {
        let primary = self.hosts.first().ok_or(NvResult::InvalidState)?;
        let mut guard = primary
            .open_producer_view(GPU_WRITER_ID)
            .map_err(|_| NvResult::InvalidState)?;
        guard
            .read_bytes(va, dst)
            .map_err(|_| NvResult::InvalidAddress)
    }

    fn on_channel_close(&mut self, channel_fd: i32) {
        let _ = self.executors.remove(&channel_fd);
    }
}

/// Attaches a [`CliMaxwellGpuBackend`] to `nvdrv_state` for synchronous Maxwell I2M, DMA,
/// Fermi 2D, and lazy Vulkan 1.3 Maxwell 3D execution, returning its shared execution diagnostics.
#[expect(
    clippy::too_many_arguments,
    reason = "forwards nvdrv_state, host memories, policies, GPU options, and diagnostics handles explicitly"
)]
fn attach_maxwell_gpu_backend_with_options(
    nvdrv_state: &Arc<Mutex<NvDrvState>>,
    hosts: Vec<Arc<CliHostMemory>>,
    policies: &PolicySet,
    vk_validation: bool,
    gpu_adapter: Option<String>,
    resolution_scale: viberden_session::ResolutionScale,
    pipeline_cache_path: Option<PathBuf>,
    failed_shader_dump_dir: Option<viberden_gpu_vk::ShaderDumpTarget>,
    live_control: Option<Arc<LiveControlMetrics>>,
    trace_recorder: Option<SharedLiveTraceRecorder>,
) -> Result<Arc<Mutex<CliGpuExecDiagnostics>>, String> {
    let backend = CliMaxwellGpuBackend::new_with_options(
        hosts,
        policies.clone(),
        vk_validation,
        gpu_adapter,
        resolution_scale,
        pipeline_cache_path,
        failed_shader_dump_dir,
        live_control,
        trace_recorder,
    )?;
    let diag = backend.diagnostics();
    let mut guard = nvdrv_state
        .lock()
        .map_err(|_| String::from("nvdrv_state mutex poisoned while attaching GPU backend"))?;
    guard.attach_gpu_backend(Box::new(backend));
    Ok(diag)
}

/// Detaches the GPU backend from `nvdrv_state` so [`CliMaxwellGpuBackend::drop`] flushes the
/// Vulkan worker, persists any `VkPipelineCache`, and syncs teardown counters into `gpu_diag`
/// before the final diagnostic snapshot is read (`[B1]`).
fn detach_gpu_backend_from_nvdrv(nvdrv_state: &Arc<Mutex<NvDrvState>>) {
    if let Ok(mut guard) = nvdrv_state.lock() {
        guard.detach_gpu_backend();
    }
}

#[cfg(test)]
fn attach_maxwell_gpu_backend(
    nvdrv_state: &Arc<Mutex<NvDrvState>>,
    hosts: Vec<Arc<CliHostMemory>>,
    policies: &PolicySet,
) -> Result<Arc<Mutex<CliGpuExecDiagnostics>>, String> {
    attach_maxwell_gpu_backend_with_options(
        nvdrv_state,
        hosts,
        policies,
        cfg!(debug_assertions),
        None,
        viberden_session::ResolutionScale::Native,
        None,
        None,
        None,
        None,
    )
}

/// Bootstrapped kernel, IPC router, main thread, and `HomebrewBootPlan` ready for execution.
struct BootedGuest {
    kernel: KernelState,
    ipc: IpcRouter,
    main_thread: KernelObjectHandle,
    plan: HomebrewBootPlan,
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    hid_shmem_paddr: GuestPAddr,
    #[cfg(test)]
    time_shmem_paddr: GuestPAddr,
    vi_state: std::sync::Arc<std::sync::Mutex<viberden_hos::services::ViState>>,
    service_set: ServiceSet,
}

/// Loader-agnostic bootstrapped guest process (homebrew NRO or multi-NSO `ExeFS`).
struct BootedProcess {
    guest_arch: GuestArch,
    kernel: KernelState,
    ipc: IpcRouter,
    main_thread: KernelObjectHandle,
    initial_context: CpuContext,
    initial_context_a32: Option<CpuContextA32>,
    tls_va: GuestVAddr,
    hid_shmem_paddr: GuestPAddr,
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    vi_state: Arc<Mutex<viberden_hos::services::ViState>>,
    service_set: ServiceSet,
}

impl BootedGuest {
    fn into_process(self) -> BootedProcess {
        BootedProcess {
            guest_arch: GuestArch::A64,
            kernel: self.kernel,
            ipc: self.ipc,
            main_thread: self.main_thread,
            initial_context: self.plan.initial_context,
            initial_context_a32: None,
            tls_va: self.plan.tls_va,
            hid_shmem_paddr: self.hid_shmem_paddr,
            nvdrv_state: self.nvdrv_state,
            vi_state: self.vi_state,
            service_set: self.service_set,
        }
    }
}

const fn guest_arch_str(arch: GuestArch) -> &'static str {
    match arch {
        GuestArch::A64 => "a64",
        GuestArch::A32 => "a32",
    }
}

fn detect_guest_arch(image: &GuestImage<'_>) -> Result<GuestArch, String> {
    match image {
        GuestImage::Nro(_) => Ok(GuestArch::A64),
        GuestImage::Exefs { npdm_bytes, .. } => {
            let npdm = NpdmMetadata::parse(npdm_bytes)
                .map_err(|err| format!("failed to parse NPDM metadata: {err}"))?;
            Ok(if npdm.header.is_64_bit {
                GuestArch::A64
            } else {
                GuestArch::A32
            })
        }
    }
}

/// Guest binary image passed to single-CPU and dual-CPU execution paths.
enum GuestImage<'a> {
    Nro(&'a [u8]),
    Exefs {
        npdm_bytes: &'a [u8],
        modules: &'a [ExefsModuleInput],
        romfs_storage: Option<Arc<dyn VirtualStorage>>,
    },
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

fn compute_application_memory_cap(
    dram_bytes: u64,
    platform_facts: PlatformFacts,
    dram_layout: DramLayout,
    pre_plan: &viberden_hos::loader::NroLoadPlan,
    code_region_size: ByteLen,
    boot_cfg: &HomebrewBootConfig,
) -> Result<ByteLen, String> {
    let platform_limit = platform_facts
        .application_memory_bytes(dram_layout)
        .ok_or_else(|| {
            format!(
                "dram_layout {dram_layout:?} is incompatible with platform {}",
                platform_str(platform_facts.platform)
            )
        })?;
    let nro_segments_bytes = pre_plan
        .segments
        .iter()
        .try_fold(0_u64, |acc, seg| acc.checked_add(seg.mem_size.get()))
        .ok_or_else(|| String::from("NRO segment size sum overflow"))?;
    let nro_span = pre_plan
        .total_size
        .get()
        .checked_add(GUEST_PAGE_MASK)
        .map(|v| v & !GUEST_PAGE_MASK)
        .ok_or_else(|| String::from("NRO span alignment overflow"))?;
    let config_size = code_region_size
        .get()
        .saturating_sub(nro_span)
        .saturating_sub(EXIT_TRAMPOLINE_PAGE_SIZE);
    let hid_bytes = u64::try_from(HID_SHARED_MEMORY_SIZE)
        .map_err(|_| String::from("HID shared memory size overflow"))?;
    let time_bytes = u64::try_from(TIME_SHARED_MEMORY_SIZE)
        .map_err(|_| String::from("time shared memory size overflow"))?;
    let pl_bytes = u64::try_from(PL_SHARED_MEMORY_SIZE)
        .map_err(|_| String::from("pl:u shared memory size overflow"))?;
    let fixed_boot_bytes = nro_segments_bytes
        .saturating_add(EXIT_TRAMPOLINE_PAGE_SIZE)
        .saturating_add(config_size)
        .saturating_add(boot_cfg.main_stack_size.get())
        .saturating_add(GUEST_PAGE_SIZE)
        .saturating_add(hid_bytes)
        .saturating_add(time_bytes)
        .saturating_add(pl_bytes)
        .saturating_add(DYNAMIC_BOOT_RESERVE_BYTES);
    let available = dram_bytes.saturating_sub(fixed_boot_bytes);
    let aligned_available = available & !HOS_REGION_MASK;
    let aligned_platform_limit = platform_limit.get() & !HOS_REGION_MASK;
    let cap = aligned_available.min(aligned_platform_limit);
    if cap == 0 {
        return Err(String::from("DRAM pool too small for NRO and heap"));
    }
    Ok(ByteLen::new(cap))
}

fn create_boot_kernel_and_main_thread(
    image: &NroImage,
    platform: Platform,
    dram_layout: DramLayout,
    dram_bytes: u64,
    boot_cfg: &HomebrewBootConfig,
) -> Result<(KernelState, KernelObjectHandle, HomebrewBootPlan), String> {
    let code_region_size = compute_required_code_region_size(image, boot_cfg)
        .map_err(|err| format!("failed to compute NRO code region size: {err}"))?;
    let pre_plan = plan_nro_load(image, boot_cfg.code_base_va)
        .map_err(|err| format!("plan_nro_load failed: {err}"))?;
    let platform_facts = PlatformFacts::for_platform(platform);
    let app_memory_cap = compute_application_memory_cap(
        dram_bytes,
        platform_facts,
        dram_layout,
        &pre_plan,
        code_region_size,
        boot_cfg,
    )?;
    let kernel_cfg = KernelConfig {
        page_table: PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform: platform_facts,
            dram_layout,
            code_range: RegionBounds::new(boot_cfg.code_base_va, code_region_size),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: Some(app_memory_cap),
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
    // Clear bootstrap CreateThread/StartThread counts so guest `svc_histogram` only reflects
    // actual guest SVC invocations.
    kernel.reset_svc_counts();
    let plan = plan_homebrew_boot(image, kernel.page_table(), main_guest_handle, boot_cfg)
        .map_err(|err| format!("plan_homebrew_boot failed: {err}"))?;
    Ok((kernel, main_thread, plan))
}

fn allocate_nro_segment_paddrs<P: MappingPublisher>(
    publisher: &mut P,
    plan: &HomebrewBootPlan,
) -> Result<VecDeque<GuestPAddr>, String> {
    let mut nro_paddrs: VecDeque<GuestPAddr> =
        VecDeque::with_capacity(plan.nro_plan.segments.len());
    let contiguous_span = (|| -> Option<(u64, u64)> {
        let first = plan.nro_plan.segments.first()?;
        let first_va = first.va.get();
        let mut cursor = first_va;
        for seg in &plan.nro_plan.segments {
            if seg.va.get() != cursor {
                return None;
            }
            cursor = cursor.checked_add(seg.mem_size.get())?;
        }
        let total = cursor.checked_sub(first_va)?;
        Some((first_va, total))
    })();
    if let Some((first_va, total_span)) = contiguous_span
        && let Some(base_paddr) = publisher.alloc_physical(ByteLen::new(total_span))
    {
        for seg in &plan.nro_plan.segments {
            let offset = seg.va.get().saturating_sub(first_va);
            let seg_paddr = base_paddr
                .checked_add(ByteLen::new(offset))
                .ok_or_else(|| String::from("NRO segment physical address overflow"))?;
            nro_paddrs.push_back(seg_paddr);
        }
        return Ok(nro_paddrs);
    }
    for seg in &plan.nro_plan.segments {
        let paddr = publisher.alloc_physical(seg.mem_size).ok_or_else(|| {
            format!(
                "out of physical DRAM allocating {} for NRO segment at {}",
                seg.mem_size, seg.va
            )
        })?;
        nro_paddrs.push_back(paddr);
    }
    Ok(nro_paddrs)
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
    // closures do not alias `&mut publisher`, preserving `paddr % 64 KiB == va % 64 KiB` for
    // contiguous segments (`Wave 5B`).
    let mut nro_paddrs = allocate_nro_segment_paddrs(publisher, plan)?;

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

#[derive(Debug, Clone, Copy, Default)]
struct BootHostResources<'a> {
    save_dir: Option<&'a Path>,
    shared_font_dir: Option<&'a Path>,
    locale: Option<&'a viberden_session::SystemLocaleConfig>,
    controller: viberden_session::ControllerStyle,
}

const fn controller_style_to_hid_npad_style(
    style: viberden_session::ControllerStyle,
) -> viberden_hos::services::hid::HidNpadStyle {
    match style {
        viberden_session::ControllerStyle::ProController => {
            viberden_hos::services::hid::HidNpadStyle::Fullkey
        }
        viberden_session::ControllerStyle::DualJoycon => {
            viberden_hos::services::hid::HidNpadStyle::JoyDual
        }
        viberden_session::ControllerStyle::LeftJoycon => {
            viberden_hos::services::hid::HidNpadStyle::JoyLeft
        }
        viberden_session::ControllerStyle::RightJoycon => {
            viberden_hos::services::hid::HidNpadStyle::JoyRight
        }
        viberden_session::ControllerStyle::Handheld => {
            viberden_hos::services::hid::HidNpadStyle::Handheld
        }
        viberden_session::ControllerStyle::GameCube => {
            viberden_hos::services::hid::HidNpadStyle::Gc
        }
    }
}

fn apply_controller_style_to_hid_state(
    hid_state: &viberden_hos::HidSharedState,
    style: viberden_session::ControllerStyle,
) {
    let connected = style != viberden_session::ControllerStyle::Handheld;
    let _ = hid_state.set_player_slot(0, connected, controller_style_to_hid_npad_style(style));
}

#[derive(Debug, Clone, Copy)]
struct RunSessionMeta {
    dram_bytes: u64,
    update_title_id: Option<u64>,
    mod_report: Option<crate::mods::ModLoadReport>,
}

impl Default for RunSessionMeta {
    fn default() -> Self {
        Self {
            dram_bytes: DEFAULT_CLI_DRAM_BYTES,
            update_title_id: None,
            mod_report: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct JsonReportExtra<'a> {
    pl_shared_font: &'a str,
    update_title_id: Option<u64>,
    mod_report: Option<crate::mods::ModLoadReport>,
}

fn system_language_to_hos_code(language: viberden_session::SystemLanguage) -> u64 {
    use viberden_session::SystemLanguage as L;
    let idx = match language {
        L::Japanese => 0,
        L::AmericanEnglish => 1,
        L::French => 2,
        L::German => 3,
        L::Italian => 4,
        L::Spanish => 5,
        L::Chinese => 6,
        L::Korean => 7,
        L::Dutch => 8,
        L::Portuguese => 9,
        L::Russian => 10,
        L::Taiwanese => 11,
        L::BritishEnglish => 12,
        L::CanadianFrench => 13,
        L::LatinAmericanSpanish => 14,
        L::SimplifiedChinese => 15,
        L::TraditionalChinese => 16,
        L::BrazilianPortuguese => 17,
    };
    viberden_hos::services::AVAILABLE_LANGUAGE_CODES
        .get(idx)
        .copied()
        .unwrap_or(viberden_hos::services::LANG_EN_US)
}

fn apply_session_locale_to_services(
    service_set: &mut ServiceSet,
    locale: &viberden_session::SystemLocaleConfig,
) {
    let lang_code = system_language_to_hos_code(locale.language);
    let region_code =
        viberden_hos::services::SystemRegionCode::from_locale_name(locale.region.as_str())
            .unwrap_or(viberden_hos::services::SystemRegionCode::Usa);
    let op_mode = match locale.docked_mode {
        viberden_session::DockedMode::Docked => viberden_hos::services::OperationMode::Docked,
        viberden_session::DockedMode::Handheld => viberden_hos::services::OperationMode::Handheld,
    };
    service_set.set_locale(lang_code, region_code);
    service_set.set_profile_name(&locale.profile_name);
    service_set.set_operation_mode(op_mode);
}

fn format_display_config_log(
    display: &viberden_session::DisplayConfig,
    effective_filter: viberden_policy::PresentFilterMode,
) -> String {
    format!(
        "[Log] display: filter={} aa={} fsr_sharpness={} vsync={} aspect={} speed_limit={} scale={}",
        effective_filter,
        display.present_aa,
        display.fsr_sharpness_percent,
        display.vsync,
        display.aspect_ratio,
        display.speed_limiter.limit_percent,
        display.resolution_scale,
    )
}

fn format_locale_config_log(locale: &viberden_session::SystemLocaleConfig) -> String {
    format!(
        "[Log] locale: language={} region={} timezone={} mode={}",
        locale.language, locale.region, locale.time_zone, locale.docked_mode,
    )
}

fn is_compatible_update_title_id(base_title_id: u64, update_title_id: u64) -> bool {
    (base_title_id & !0xFFF) == (update_title_id & !0xFFF)
}

fn resolve_save_dir(save_dir: Option<&Path>, sd_dir: Option<&Path>) -> Option<PathBuf> {
    viberden_session::resolve_effective_save_dir(save_dir, sd_dir)
}

const fn pl_shared_font_label(has_host_dir: bool) -> &'static str {
    if has_host_dir { "host" } else { "builtin" }
}

const BFTTF_ENCRYPTED_MAGIC: u32 = 0x36F8_1A1E;
const BFTTF_DECRYPTED_MAGIC: u32 = 0x7F9A_0218;
const PL_FONT_SLOT_ALIGN: usize = 0x1000;
/// Built-in fonts (licences in `assets/fonts/README.md`). Titles look up glyphs without checking
/// for failure, so serving an empty font crashes them.
const BUILTIN_TEXT_FONT: &[u8] = include_bytes!("../assets/fonts/OpenSans-Regular.ttf");
const BUILTIN_EXTENSION_FONT: &[u8] = include_bytes!("../assets/fonts/YuzuOSSExtension.ttf");
const PL_EXTENSION_FONT_INDEX: usize =
    viberden_hos::services::SharedFontType::NintendoExtended.index();

fn encode_bfttf_slot(raw: &[u8]) -> Result<(Vec<u8>, u32), String> {
    let Some(magic_bytes) = raw.get(0..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
        return Err(String::from("shared font file is smaller than 8 bytes"));
    };
    if raw.len() < 8 {
        return Err(String::from("shared font file is smaller than 8 bytes"));
    }
    let first_word = u32::from_be_bytes(magic_bytes);
    if first_word == BFTTF_ENCRYPTED_MAGIC {
        if !raw.len().is_multiple_of(4) {
            return Err(String::from(
                "encrypted .bfttf shared font length must be a multiple of 4 bytes",
            ));
        }
        let key = BFTTF_ENCRYPTED_MAGIC ^ BFTTF_DECRYPTED_MAGIC;
        let mut out = Vec::with_capacity(raw.len());
        for (idx, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
            let word_be = u32::from_be_bytes(*chunk);
            if idx == 1 {
                out.extend_from_slice(&word_be.to_le_bytes());
            } else {
                out.extend_from_slice(&(word_be ^ key).to_be_bytes());
            }
        }
        let payload_len = u32::try_from(out.len().saturating_sub(8))
            .map_err(|_| String::from("shared font payload size exceeds u32"))?;
        return Ok((out, payload_len));
    }
    let payload_len =
        u32::try_from(raw.len()).map_err(|_| String::from("shared font file size exceeds u32"))?;
    let mut out = Vec::with_capacity(raw.len().saturating_add(8));
    out.extend_from_slice(&PL_BFTTF_MAGIC);
    out.extend_from_slice(&payload_len.to_be_bytes());
    out.extend_from_slice(raw);
    Ok((out, payload_len))
}

fn read_host_shared_font(path: &Path) -> Result<Vec<u8>, String> {
    let file_len = fs::metadata(path)
        .map_err(|err| format!("failed to stat shared font `{}`: {err}", path.display()))?
        .len();
    if file_len > PL_SHARED_MEMORY_SIZE as u64 {
        return Err(format!(
            "shared font `{}` ({file_len} bytes) is larger than PL_SHARED_MEMORY_SIZE ({PL_SHARED_MEMORY_SIZE} bytes)",
            path.display()
        ));
    }
    fs::read(path).map_err(|err| format!("failed to read shared font `{}`: {err}", path.display()))
}

fn load_shared_font_image(
    shared_font_dir: Option<&Path>,
) -> Result<(Vec<u8>, Option<[FontRegion; PL_SHARED_FONT_COUNT]>), String> {
    if let Some(dir) = shared_font_dir
        && !dir.is_dir()
    {
        return Err(format!(
            "`--shared-font-dir` `{}` is not an existing directory",
            dir.display()
        ));
    }
    let mut image = Vec::new();
    let mut regions = [FontRegion { offset: 8, size: 0 }; PL_SHARED_FONT_COUNT];
    let mut loaded_count = 0_usize;
    // Slots served by the same built-in font share one copy.
    let mut builtin_text_region = None;
    for (idx, filename) in PL_SHARED_FONT_FILENAMES.iter().enumerate() {
        let host_font = shared_font_dir
            .map(|dir| dir.join(filename))
            .filter(|path| path.exists())
            .map(|path| read_host_shared_font(&path))
            .transpose()?;
        let is_builtin_text = host_font.is_none() && idx != PL_EXTENSION_FONT_INDEX;
        if is_builtin_text && let Some(region) = builtin_text_region {
            if let Some(slot) = regions.get_mut(idx) {
                *slot = region;
            }
            continue;
        }
        let (slot_bytes, payload_len) = match &host_font {
            Some(raw) => {
                loaded_count = loaded_count.saturating_add(1);
                encode_bfttf_slot(raw)?
            }
            None if is_builtin_text => encode_bfttf_slot(BUILTIN_TEXT_FONT)?,
            None => encode_bfttf_slot(BUILTIN_EXTENSION_FONT)?,
        };
        let slot_start = image.len().next_multiple_of(PL_FONT_SLOT_ALIGN);
        image.resize(slot_start, 0);
        image.extend_from_slice(&slot_bytes);
        if image.len() > PL_SHARED_MEMORY_SIZE {
            return Err(format!(
                "shared fonts exceed PL_SHARED_MEMORY_SIZE ({PL_SHARED_MEMORY_SIZE} bytes)"
            ));
        }
        let region = FontRegion {
            offset: u32::try_from(slot_start.saturating_add(8))
                .map_err(|_| String::from("shared font offset overflow"))?,
            size: payload_len,
        };
        if is_builtin_text {
            builtin_text_region = Some(region);
        }
        if let Some(slot) = regions.get_mut(idx) {
            *slot = region;
        }
    }
    if let Some(dir) = shared_font_dir
        && loaded_count == 0
    {
        return Err(format!(
            "`--shared-font-dir` `{}` contains none of the recognized Switch .bfttf font files",
            dir.display()
        ));
    }
    Ok((image, Some(regions)))
}

struct BootServicesInit {
    ipc: IpcRouter,
    hid_shmem_paddr: GuestPAddr,
    time_shmem_paddr: GuestPAddr,
    vi_state: Arc<Mutex<viberden_hos::services::ViState>>,
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    service_set: ServiceSet,
}

fn init_boot_services_and_shmem<P: MappingPublisher>(
    kernel: &mut KernelState,
    publisher: &mut P,
    sd_fs: Box<dyn VirtualSdFs>,
    romfs_storage: Option<Arc<dyn VirtualStorage>>,
    resources: BootHostResources<'_>,
) -> Result<BootServicesInit, String> {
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

    let (pl_bytes, pl_custom_regions) = load_shared_font_image(resources.shared_font_dir)?;
    let pl_len = ByteLen::new(
        u64::try_from(PL_SHARED_MEMORY_SIZE)
            .map_err(|_| String::from("pl:u shared memory size overflow"))?,
    );
    let pl_paddr = publisher
        .alloc_physical(pl_len)
        .ok_or_else(|| String::from("out of physical DRAM allocating pl:u shared font memory"))?;
    let _ = publisher
        .zero_physical(pl_paddr, pl_len, KernelZeroKind::FreshAllocationZero)
        .map_err(|err| format!("zero_physical(pl:u) failed: {err}"))?;
    publisher
        .write_physical(pl_paddr, &pl_bytes, WriterId::HleService(0))
        .map_err(|err| format!("failed to initialize pl:u shared font memory: {err}"))?;

    let _ = kernel
        .register_named_port("sm:", SM_MAX_SESSIONS)
        .map_err(|rc| format!("failed to register named port `sm:`: {rc}"))?;
    let mut registry = ServiceRegistry::new();
    let mut service_set = ServiceSet::new();
    if let Some(locale) = resources.locale {
        apply_session_locale_to_services(&mut service_set, locale);
    }
    service_set
        .register_into(&mut registry)
        .map_err(|rc| format!("failed to register default HOS services: {rc}"))?;
    {
        let pl_arc = service_set.pl_state();
        let mut pl_guard = pl_arc
            .lock()
            .map_err(|_| String::from("pl:u state lock poisoned"))?;
        pl_guard
            .set_shared_memory_paddr(pl_paddr)
            .map_err(|rc| format!("failed to configure pl:u shared memory paddr: {rc}"))?;
        if let Some(regions) = pl_custom_regions {
            pl_guard
                .set_regions(regions)
                .map_err(|rc| format!("failed to configure pl:u shared font regions: {rc}"))?;
        }
    }
    let save_backend: Option<Arc<dyn SaveDataBackend>> = match resources.save_dir {
        Some(dir) => {
            let backend = HostSaveDataBackend::new(dir, kernel.program_id().get())
                .map_err(|err| format!("invalid `--save-dir` `{}`: {err}", dir.display()))?;
            Some(Arc::new(backend))
        }
        None => None,
    };
    if romfs_storage.is_some() || save_backend.is_some() {
        let _ = registry.unregister("fsp-srv");
        let dir_tracker = service_set.dir_tracker();
        let save_data_fs = Arc::new(Mutex::new(BTreeMap::new()));
        let clock_fsp = service_set.clock();
        registry
            .register("fsp-srv", move || {
                let mut proxy = FileSystemProxy::with_shared(
                    Arc::clone(&dir_tracker),
                    Arc::clone(&save_data_fs),
                    clock_fsp.clone(),
                );
                if let Some(storage) = &romfs_storage {
                    proxy = proxy.with_romfs_storage(Arc::clone(storage));
                }
                if let Some(backend) = &save_backend {
                    proxy = proxy.with_save_data_backend(Arc::clone(backend));
                }
                Box::new(proxy)
            })
            .map_err(|rc| format!("failed to register fsp-srv with host storage: {rc}"))?;
    }
    let time_shmem_image = service_set
        .clock()
        .encode_shared_memory()
        .map_err(|rc| format!("failed to encode initial time shared memory: {rc}"))?;
    let mut ipc = IpcRouter::with_registry_and_sd(registry, sd_fs)
        .map_err(|rc| format!("IpcRouter::with_registry_and_sd failed: {rc}"))?;
    ipc.attach_service_set(&service_set);
    ipc.set_hid_shared_memory_paddr(Some(hid_paddr));
    ipc.set_time_shared_memory_paddr(Some(time_paddr));

    // Apply configured Player 1 controller style before encoding initial `hid` shared memory.
    let hid_state = service_set.hid_state();
    apply_controller_style_to_hid_state(hid_state.as_ref(), resources.controller);

    // Initialize `hid` and `time` shared memory once at session boot under `WriterId::HleService(0)`.
    let hid_shmem_image =
        viberden_hos::encode_hid_shared_memory_for_config(hid_state.publication_config());
    publisher
        .write_physical(hid_paddr, &hid_shmem_image, WriterId::HleService(0))
        .map_err(|err| format!("failed to initialize hid shared memory: {err}"))?;
    publisher
        .write_physical(time_paddr, &time_shmem_image, WriterId::HleService(0))
        .map_err(|err| format!("failed to initialize time shared memory: {err}"))?;

    let vi_state = service_set.vi_state();
    let nvdrv_state = service_set.nvdrv_state();
    Ok(BootServicesInit {
        ipc,
        hid_shmem_paddr: hid_paddr,
        time_shmem_paddr: time_paddr,
        vi_state,
        nvdrv_state,
        service_set,
    })
}

/// Boots an NRO image into a single authoritative `KernelState` + `IpcRouter` + `ServiceSet`,
/// publishing all initial mappings, zeroing `.bss`/stack/TLS/`hid`/`time`, and initializing
/// `time` shared memory once at boot via `publisher`.
#[cfg(test)]
fn boot_nro_guest<P: MappingPublisher>(
    raw_nro: &[u8],
    platform: Platform,
    dram_layout: DramLayout,
    dram_bytes: u64,
    argv: Option<&str>,
    sd_fs: Box<dyn VirtualSdFs>,
    publisher: &mut P,
) -> Result<BootedGuest, String> {
    boot_nro_guest_with_resources(
        raw_nro,
        platform,
        dram_layout,
        dram_bytes,
        argv,
        sd_fs,
        publisher,
        BootHostResources::default(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "binds NRO image, platform/DRAM config, argv, SD FS, publisher, and host save/font resources"
)]
fn boot_nro_guest_with_resources<P: MappingPublisher>(
    raw_nro: &[u8],
    platform: Platform,
    dram_layout: DramLayout,
    dram_bytes: u64,
    argv: Option<&str>,
    sd_fs: Box<dyn VirtualSdFs>,
    publisher: &mut P,
    resources: BootHostResources<'_>,
) -> Result<BootedGuest, String> {
    let image = NroImage::parse(raw_nro).map_err(|err| format!("invalid NRO image: {err}"))?;
    let boot_cfg = HomebrewBootConfig {
        argv: argv.unwrap_or(DEFAULT_ARGV).to_owned(),
        ..HomebrewBootConfig::default()
    };
    let (mut kernel, main_thread, plan) =
        create_boot_kernel_and_main_thread(&image, platform, dram_layout, dram_bytes, &boot_cfg)?;
    map_boot_segments_and_regions(&mut kernel, publisher, &image, raw_nro, &boot_cfg, &plan)?;
    let BootServicesInit {
        ipc,
        hid_shmem_paddr,
        time_shmem_paddr,
        vi_state,
        nvdrv_state,
        service_set,
    } = init_boot_services_and_shmem(&mut kernel, publisher, sd_fs, None, resources)?;
    #[cfg(not(test))]
    let _ = time_shmem_paddr;

    Ok(BootedGuest {
        kernel,
        ipc,
        main_thread,
        plan,
        nvdrv_state,
        hid_shmem_paddr,
        #[cfg(test)]
        time_shmem_paddr,
        vi_state,
        service_set,
    })
}

fn compute_exefs_application_memory_cap(
    dram_bytes: u64,
    platform_facts: PlatformFacts,
    dram_layout: DramLayout,
    total_code_bytes: u64,
    main_stack_size: u64,
) -> Result<ByteLen, String> {
    let platform_limit = platform_facts
        .application_memory_bytes(dram_layout)
        .ok_or_else(|| {
            format!(
                "dram_layout {dram_layout:?} is incompatible with platform {}",
                platform_str(platform_facts.platform)
            )
        })?;
    let hid_bytes = u64::try_from(HID_SHARED_MEMORY_SIZE)
        .map_err(|_| String::from("HID shared memory size overflow"))?;
    let time_bytes = u64::try_from(TIME_SHARED_MEMORY_SIZE)
        .map_err(|_| String::from("time shared memory size overflow"))?;
    let pl_bytes = u64::try_from(PL_SHARED_MEMORY_SIZE)
        .map_err(|_| String::from("pl:u shared memory size overflow"))?;
    let fixed_boot_bytes = total_code_bytes
        .saturating_add(main_stack_size)
        .saturating_add(GUEST_PAGE_SIZE)
        .saturating_add(hid_bytes)
        .saturating_add(time_bytes)
        .saturating_add(pl_bytes)
        .saturating_add(DYNAMIC_BOOT_RESERVE_BYTES);
    let available = dram_bytes.saturating_sub(fixed_boot_bytes);
    let aligned_available = available & !HOS_REGION_MASK;
    let aligned_platform_limit = platform_limit.get() & !HOS_REGION_MASK;
    let cap = aligned_available.min(aligned_platform_limit);
    if cap == 0 {
        return Err(String::from("DRAM pool too small for ExeFS and heap"));
    }
    Ok(ByteLen::new(cap))
}

fn allocate_exefs_segment_paddrs<P: MappingPublisher>(
    publisher: &mut P,
    plan: &ExefsLoadPlan,
) -> Result<VecDeque<GuestPAddr>, String> {
    let seg_count = plan.modules.iter().map(|m| m.segments.len()).sum();
    let mut paddrs: VecDeque<GuestPAddr> = VecDeque::with_capacity(seg_count);
    for module in &plan.modules {
        for seg in &module.segments {
            let paddr = publisher.alloc_physical(seg.mem_size).ok_or_else(|| {
                format!(
                    "out of physical DRAM allocating {} for ExeFS `{}` segment at {}",
                    seg.mem_size, module.name, seg.va
                )
            })?;
            paddrs.push_back(paddr);
        }
    }
    Ok(paddrs)
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test convenience wrapper over boot_exefs_guest_with_resources"
)]
fn boot_exefs_guest<P: MappingPublisher>(
    npdm_bytes: &[u8],
    modules: &[ExefsModuleInput],
    platform: Platform,
    dram_layout: DramLayout,
    dram_bytes: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    romfs_storage: Option<Arc<dyn VirtualStorage>>,
    publisher: &mut P,
) -> Result<BootedProcess, String> {
    boot_exefs_guest_with_resources(
        npdm_bytes,
        modules,
        platform,
        dram_layout,
        dram_bytes,
        sd_fs,
        romfs_storage,
        publisher,
        BootHostResources::default(),
    )
}

/// Boots a multi-NSO `ExeFS` bundle (`main.npdm` + `rtld`/`main`/`subsdk0..9`/`sdk`) with
/// optional lazy `RomFS` storage and host save/font resources into a single authoritative
/// `KernelState` + `IpcRouter`.
#[expect(
    clippy::too_many_arguments,
    reason = "binds ExeFS inputs, platform, DRAM layout, virtual FS/RomFS, publisher, and host resources explicitly"
)]
fn boot_exefs_guest_with_resources<P: MappingPublisher>(
    npdm_bytes: &[u8],
    modules: &[ExefsModuleInput],
    platform: Platform,
    dram_layout: DramLayout,
    dram_bytes: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    romfs_storage: Option<Arc<dyn VirtualStorage>>,
    publisher: &mut P,
    resources: BootHostResources<'_>,
) -> Result<BootedProcess, String> {
    let npdm_probe =
        NpdmMetadata::parse(npdm_bytes).map_err(|err| format!("plan_exefs_load failed: {err}"))?;
    let guest_arch = if npdm_probe.header.is_64_bit {
        GuestArch::A64
    } else {
        GuestArch::A32
    };
    let (code_base_va, max_code_region_bytes) = match guest_arch {
        GuestArch::A64 => (
            GuestVAddr::new(HOS_ASLR_START_39),
            MAX_EXEFS_CODE_REGION_BYTES,
        ),
        GuestArch::A32 => (
            GuestVAddr::new(HOS_ASLR_START_32),
            HOS_MAP_SMALL_END_32.saturating_sub(HOS_ASLR_START_32),
        ),
    };
    let plan = plan_exefs_load(
        code_base_va,
        ByteLen::new(max_code_region_bytes),
        npdm_bytes,
        modules,
    )
    .map_err(|err| format!("plan_exefs_load failed: {err}"))?;
    let code_region_bytes = plan
        .total_code_bytes
        .get()
        .checked_add(HOS_REGION_MASK)
        .map(|v| (v & !HOS_REGION_MASK).max(HOS_REGION_ALIGNMENT))
        .ok_or_else(|| String::from("ExeFS code region alignment overflow"))?;
    let raw_stack = u64::from(plan.npdm.header.main_thread_stack_size);
    let main_stack_bytes = if raw_stack == 0 {
        DEFAULT_MAIN_STACK_SIZE
    } else {
        raw_stack
            .checked_add(GUEST_PAGE_MASK)
            .map(|v| v & !GUEST_PAGE_MASK)
            .ok_or_else(|| String::from("ExeFS main stack alignment overflow"))?
    };
    let platform_facts = PlatformFacts::for_platform(platform);
    let app_memory_cap = compute_exefs_application_memory_cap(
        dram_bytes,
        platform_facts,
        dram_layout,
        plan.total_code_bytes.get(),
        main_stack_bytes,
    )?;
    let kernel_cfg = KernelConfig {
        page_table: PageTableConfig {
            address_space_kind: plan.npdm.header.address_space_kind,
            platform: platform_facts,
            dram_layout,
            code_range: RegionBounds::new(code_base_va, ByteLen::new(code_region_bytes)),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: Some(app_memory_cap),
        },
        handle_table_size: plan.npdm.handle_table_size,
        max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
        max_threads: 64,
        program_id: TitleId::new(plan.npdm.aci.title_id),
        process_id: 1,
    };
    let mut kernel = KernelState::new(kernel_cfg, MappingEpochClock::new())
        .map_err(|rc| format!("KernelState::new failed: {rc}"))?;
    kernel.set_system_resource_size(u64::from(plan.npdm.header.system_resource_size));

    let (stack_base_va, stack_top_va, tls_va) =
        select_exefs_stack_and_tls(kernel.page_table(), main_stack_bytes)?;

    let dummy_caller = KernelObjectHandle::from_raw_parts(0, 1)
        .ok_or_else(|| String::from("internal dummy handle error"))?;
    let create_resp = kernel.dispatch_svc(
        dummy_caller,
        SvcRequest::CreateThread(ThreadCreateParams {
            entry: plan.entry_va,
            arg: 0,
            stack_top: stack_top_va,
            tls_addr: tls_va,
            priority: plan.npdm.header.main_thread_priority,
            ideal_core: i32::from(plan.npdm.header.main_thread_core_number),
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
    kernel.reset_svc_counts();

    let mut exefs_paddrs = allocate_exefs_segment_paddrs(publisher, &plan)?;
    map_exefs_modules_and_stack_tls(
        &mut kernel,
        publisher,
        &plan,
        modules,
        &mut exefs_paddrs,
        stack_base_va,
        main_stack_bytes,
        tls_va,
        main_guest_handle.raw(),
    )?;

    let BootServicesInit {
        ipc,
        hid_shmem_paddr: hid_paddr,
        time_shmem_paddr: _time_paddr,
        vi_state,
        nvdrv_state,
        service_set,
    } = init_boot_services_and_shmem(&mut kernel, publisher, sd_fs, romfs_storage, resources)?;

    let (initial_context, initial_context_a32) = build_boot_initial_contexts(
        guest_arch,
        plan.entry_va,
        stack_top_va,
        tls_va,
        main_guest_handle.raw(),
    );

    Ok(BootedProcess {
        guest_arch,
        kernel,
        ipc,
        main_thread,
        initial_context,
        initial_context_a32,
        tls_va,
        hid_shmem_paddr: hid_paddr,
        nvdrv_state,
        vi_state,
        service_set,
    })
}

fn select_exefs_stack_and_tls(
    pt: &viberden_hos::KPageTable,
    main_stack_bytes: u64,
) -> Result<(GuestVAddr, GuestVAddr, GuestVAddr), String> {
    let stack_len = ByteLen::new(main_stack_bytes);
    let stack_base_va = pt
        .find_free_area(pt.stack_region(), stack_len, GUEST_PAGE_SIZE)
        .ok_or_else(|| String::from("no free space in stack_region for ExeFS main stack"))?;
    let stack_top_va = stack_base_va
        .checked_add(stack_len)
        .ok_or_else(|| String::from("ExeFS main stack address overflow"))?;
    let km_region = pt.kernel_map_region();
    let tls_search_region = if km_region.contains_range(stack_base_va, stack_len) {
        let km_end = km_region
            .end()
            .ok_or_else(|| String::from("kernel_map_region end overflow"))?;
        RegionBounds::new(
            stack_top_va,
            ByteLen::new(km_end.get().saturating_sub(stack_top_va.get())),
        )
    } else {
        km_region
    };
    let tls_va = pt
        .find_free_area(
            tls_search_region,
            ByteLen::new(GUEST_PAGE_SIZE),
            GUEST_PAGE_SIZE,
        )
        .ok_or_else(|| String::from("no free space in kernel_map_region for ExeFS main TLS"))?;
    Ok((stack_base_va, stack_top_va, tls_va))
}

fn build_boot_initial_contexts(
    guest_arch: GuestArch,
    entry_va: GuestVAddr,
    stack_top_va: GuestVAddr,
    tls_va: GuestVAddr,
    main_guest_handle: u32,
) -> (CpuContext, Option<viberden_types::CpuContextA32>) {
    let mut ctx_a64 = CpuContext {
        pc: entry_va,
        sp: stack_top_va.get(),
        tpidrro_el0: tls_va.get(),
        ..CpuContext::default()
    };
    ctx_a64.x[1] = u64::from(main_guest_handle);
    let ctx_a32 = (guest_arch == GuestArch::A32).then(|| {
        let mut ctx = build_initial_cpu_context_a32(entry_va, 0, stack_top_va, tls_va);
        ctx.r[1] = main_guest_handle;
        ctx
    });
    (ctx_a64, ctx_a32)
}

#[expect(
    clippy::too_many_arguments,
    reason = "maps ExeFS NSO segments, main stack, and initial TLS slot into kernel and publisher"
)]
fn map_exefs_modules_and_stack_tls<P: MappingPublisher>(
    kernel: &mut KernelState,
    publisher: &mut P,
    plan: &ExefsLoadPlan,
    modules: &[ExefsModuleInput],
    exefs_paddrs: &mut VecDeque<GuestPAddr>,
    stack_base_va: GuestVAddr,
    main_stack_bytes: u64,
    tls_va: GuestVAddr,
    main_guest_handle_raw: u32,
) -> Result<(), String> {
    let mut loader_published = kernel.published_page_table().clone();
    let exefs_result = load_exefs_into_page_table(
        kernel.page_table_mut(),
        &mut loader_published,
        plan,
        modules,
        |_len| exefs_paddrs.pop_front(),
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
    .map_err(|err| format!("load_exefs_into_page_table failed: {err}"))?;

    for batch in &exefs_result.batches {
        kernel
            .published_page_table_mut()
            .apply_batch(batch)
            .map_err(|err| {
                format!("kernel published_page_table ExeFS apply_batch failed: {err}")
            })?;
        publisher
            .publish_batch(batch)
            .map_err(|err| format!("publish_batch(ExeFS) failed: {err}"))?;
    }

    map_fresh_region(
        kernel,
        publisher,
        stack_base_va,
        ByteLen::new(main_stack_bytes),
        MemoryState::Stack,
        MemoryPermission::READ_WRITE,
        None,
    )?;
    let mut tls_page = vec![
        0u8;
        usize::try_from(GUEST_PAGE_SIZE)
            .map_err(|_| String::from("TLS page size overflow"))?
    ];
    let handle_end = TLS_MAIN_THREAD_HANDLE_OFFSET
        .checked_add(4)
        .ok_or_else(|| String::from("TLS handle offset overflow"))?;
    let handle_slot = tls_page
        .get_mut(TLS_MAIN_THREAD_HANDLE_OFFSET..handle_end)
        .ok_or_else(|| String::from("TLS handle slot out of bounds"))?;
    handle_slot.copy_from_slice(&main_guest_handle_raw.to_le_bytes());
    map_fresh_region(
        kernel,
        publisher,
        tls_va,
        ByteLen::new(GUEST_PAGE_SIZE),
        MemoryState::ThreadLocal,
        MemoryPermission::READ_WRITE,
        Some(&tls_page),
    )
}

#[cfg(test)]
fn boot_guest_image<P: MappingPublisher>(
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    dram_bytes: u64,
    argv: Option<&str>,
    sd_fs: Box<dyn VirtualSdFs>,
    publisher: &mut P,
) -> Result<BootedProcess, String> {
    boot_guest_image_with_resources(
        image,
        platform,
        dram_layout,
        dram_bytes,
        argv,
        sd_fs,
        publisher,
        BootHostResources::default(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches NRO vs ExeFS boot with host save/font resources"
)]
fn boot_guest_image_with_resources<P: MappingPublisher>(
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    dram_bytes: u64,
    argv: Option<&str>,
    sd_fs: Box<dyn VirtualSdFs>,
    publisher: &mut P,
    resources: BootHostResources<'_>,
) -> Result<BootedProcess, String> {
    match image {
        GuestImage::Nro(raw_nro) => boot_nro_guest_with_resources(
            raw_nro,
            platform,
            dram_layout,
            dram_bytes,
            argv,
            sd_fs,
            publisher,
            resources,
        )
        .map(BootedGuest::into_process),
        GuestImage::Exefs {
            npdm_bytes,
            modules,
            romfs_storage,
        } => boot_exefs_guest_with_resources(
            npdm_bytes,
            modules,
            platform,
            dram_layout,
            dram_bytes,
            sd_fs,
            romfs_storage.clone(),
            publisher,
            resources,
        ),
    }
}

/// Builds a `DynarmicA64<E>` instance backed by `dynarmic-base` in `mode` (`Exact` or `Verify`),
/// with `check_halt_on_memory_access = 1`, `enable_cycle_counting = 1`, and zero
/// `ALLOW_UNSAFE_OPTIMIZATIONS`.
#[cfg(feature = "dynarmic")]
fn create_dynarmic_base_core<E: CpuEnv>(
    platform_facts: PlatformFacts,
    mode: CoreExecutionMode,
) -> Result<DynarmicA64<E>, String> {
    create_dynarmic_base_core_opt_fastmem(platform_facts, mode, None, GpuResidencyMode::Exact)
}

#[cfg(feature = "dynarmic")]
fn create_dynarmic_base_core_opt_fastmem<E: CpuEnv>(
    platform_facts: PlatformFacts,
    mode: CoreExecutionMode,
    fastmem_arena: Option<Arc<FastmemArena>>,
    gpu_residency_mode: GpuResidencyMode,
) -> Result<DynarmicA64<E>, String> {
    let image = process_image_registry()
        .load_from_path(DynarmicImageKind::Base, base_library_path())
        .map_err(|err| format!("failed to load dynarmic-base image: {err}"))?;
    let monitor = ExclusiveMonitor::new(image.clone(), 1)
        .map_err(|err| format!("failed to create Dynarmic exclusive monitor: {err}"))?;
    // A callback per `LDXR`/`STXR` takes four locks and a page-table walk; lock-heavy engines spend
    // most of the CPU time there. The JIT pairs its own monitor with a compare-exchange on fastmem,
    // as `Vibeden` `arm_dynarmic_64.cpp:305` does.
    let inline_exclusives = mode == CoreExecutionMode::Fast && fastmem_arena.is_some();
    let config = ViberdenCpuConfig {
        abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
        struct_size: 80,
        cntfrq_el0: platform_facts.cntfrq_hz,
        address_space_bits: GUEST_ADDRESS_SPACE_BITS,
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
        fastmem_fault_site_mode: if fastmem_arena.is_some() {
            if gpu_residency_mode == GpuResidencyMode::Exact {
                FastmemFaultSiteMode::Recompile as u8
            } else {
                FastmemFaultSiteMode::ByCause as u8
            }
        } else {
            0
        },
        config_flags: DYNARMIC_FLAG_HOOK_DC_OPS
            | DYNARMIC_FLAG_REGALLOC_GUARD
            | if platform_facts.platform == Platform::Switch2 {
                DYNARMIC_FLAG_PAUTH
            } else {
                0
            }
            | if inline_exclusives {
                DYNARMIC_FLAG_FASTMEM_EXCLUSIVES
            } else {
                0
            },
    };
    if let Some(arena) = fastmem_arena {
        let owner = fastmem_arena_owner(arena)
            .map_err(|err| format!("failed to wrap FastmemArenaOwner: {err}"))?;
        DynarmicA64::new_with_fastmem(image, &monitor, &config, mode, owner)
            .map_err(|err| format!("failed to create DynarmicA64 core with fastmem: {err}"))
    } else {
        DynarmicA64::new(image, &monitor, &config, mode)
            .map_err(|err| format!("failed to create DynarmicA64 core: {err}"))
    }
}

#[cfg(feature = "dynarmic")]
fn create_dynarmic_a32_core<E: CpuEnv>(
    platform_facts: PlatformFacts,
    mode: CoreExecutionMode,
) -> Result<DynarmicA32<E>, String> {
    let image = process_image_registry()
        .load_from_path(DynarmicImageKind::Base, base_library_path())
        .map_err(|err| format!("failed to load dynarmic-base image: {err}"))?;
    let monitor = ExclusiveMonitor::new(image.clone(), 1)
        .map_err(|err| format!("failed to create Dynarmic exclusive monitor: {err}"))?;
    let config = ViberdenCpuConfig {
        abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
        struct_size: 80,
        cntfrq_el0: platform_facts.cntfrq_hz,
        address_space_bits: 32,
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
        config_flags: DYNARMIC_FLAG_REGALLOC_GUARD,
    };
    DynarmicA32::new(image, &monitor, &config, mode)
        .map_err(|err| format!("failed to create DynarmicA32 core: {err}"))
}

/// Observable counters for `--frame-tcp` streaming and live HID SHM updates.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct FrameStreamDiagnostics {
    frames_sent: u64,
    frames_dropped: u64,
    frame_decode_errors: u64,
    present_pass_errors: u64,
    last_present_pass_error: Option<String>,
    send_errors: u64,
    disconnect_events: u64,
    shm_write_errors: u64,
}

fn format_frame_stream_summary_line(diag: &FrameStreamDiagnostics) -> String {
    let mut line = format!(
        "frame_stream: frames_sent={} frames_dropped={} frame_decode_errors={} present_pass_errors={} send_errors={} disconnect_events={} shm_write_errors={}\n",
        diag.frames_sent,
        diag.frames_dropped,
        diag.frame_decode_errors,
        diag.present_pass_errors,
        diag.send_errors,
        diag.disconnect_events,
        diag.shm_write_errors
    );
    if diag.present_pass_errors > 0
        && let Some(ref err) = diag.last_present_pass_error
    {
        let _ = writeln!(line, "last_present_pass_error: {err}");
    }
    line
}

fn format_service_diag_summary_line(diag: &ServiceDiagnostics) -> String {
    format!(
        "service_diag: offline_net_rejects={} bsd_offline={} nifm_offline={} friend_offline={} sfdnsres_offline={} nsd_offline={} ssl_offline={} bsd_inf_timeout_returns={} audout_instant_releases={}\n",
        diag.total_offline_network_rejections(),
        diag.bsd_offline_rejections,
        diag.nifm_offline_rejections,
        diag.friend_offline_rejections,
        diag.sfdnsres_offline_rejections,
        diag.nsd_offline_rejections,
        diag.ssl_offline_rejections,
        diag.bsd_infinite_timeout_immediate_returns,
        diag.audout_instant_releases
    )
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ActiveHidSources {
    xinput: bool,
    remote_npad: bool,
    remote_kb: bool,
}

/// Single authoritative HID shared-memory publisher synchronizing per-session
/// [`viberden_hos::HidSharedState`] Npad configuration and optional live host input into guest
/// physical memory with atomic staging/commit (`#194/#197 [B2]`, `#217 [B1]`).
struct HidShmPublisher {
    hid_mirror: Vec<u8>,
    hid_staging: Vec<u8>,
    applied_cfg: viberden_hos::HidNpadPublicationConfig,
    current_live_npad: Option<viberden_hos::HidInputSample>,
    last_published_npad: Option<viberden_hos::HidInputSample>,
    last_keyboard: Option<viberden_hos::HidKeyboardSample>,
    shm_write_errors: u64,
}

impl HidShmPublisher {
    fn new() -> Self {
        let applied_cfg = viberden_hos::HidNpadPublicationConfig::default();
        Self {
            hid_mirror: viberden_hos::encode_hid_shared_memory_for_config(applied_cfg),
            hid_staging: Vec::with_capacity(viberden_hos::services::HID_SHARED_MEMORY_SIZE),
            applied_cfg,
            current_live_npad: None,
            last_published_npad: None,
            last_keyboard: None,
            shm_write_errors: 0,
        }
    }

    const fn applied_generation(&self) -> u64 {
        self.applied_cfg.generation
    }

    const fn shm_write_errors(&self) -> u64 {
        self.shm_write_errors
    }

    fn publish_with_writer<E>(
        &mut self,
        hid_state: Option<&viberden_hos::HidSharedState>,
        target_npad: Option<viberden_hos::HidInputSample>,
        target_kb: Option<viberden_hos::HidKeyboardSample>,
        write_shm: impl FnOnce(&[u8]) -> Result<(), E>,
    ) -> Result<bool, E> {
        let config_dirty = hid_state.is_some_and(|s| s.generation() != self.applied_generation());
        let effective_npad = target_npad.or(self.current_live_npad);
        let npad_changed =
            target_npad.is_some_and(|sample| self.last_published_npad != Some(sample));
        let pending_kb = target_kb.filter(|&kb| self.last_keyboard != Some(kb));
        if !config_dirty && !npad_changed && pending_kb.is_none() {
            return Ok(false);
        }
        let next_cfg = if config_dirty {
            hid_state.map_or(
                self.applied_cfg,
                viberden_hos::HidSharedState::publication_config,
            )
        } else {
            self.applied_cfg
        };
        // Stage into a scratch copy so failed SHM writes never poison hid_mirror or applied_cfg.
        self.hid_staging.clone_from(&self.hid_mirror);
        let npad_mutated = viberden_hos::apply_hid_npad_publication(
            &mut self.hid_staging,
            self.applied_cfg,
            next_cfg,
            effective_npad,
            npad_changed,
        );
        let kb_pushed = pending_kb
            .filter(|&kb| viberden_hos::push_hid_keyboard_sample(&mut self.hid_staging, kb));
        let wrote = npad_mutated || kb_pushed.is_some();
        if wrote {
            if let Err(err) = write_shm(&self.hid_staging) {
                self.shm_write_errors = self.shm_write_errors.saturating_add(1);
                return Err(err);
            }
            std::mem::swap(&mut self.hid_mirror, &mut self.hid_staging);
        }
        self.applied_cfg = next_cfg;
        if let Some(sample) = target_npad {
            self.current_live_npad = Some(sample);
            self.last_published_npad = Some(sample);
        }
        if let Some(kb) = kb_pushed {
            self.last_keyboard = Some(kb);
        }
        Ok(wrote)
    }

    fn sync_config_with_writer<E>(
        &mut self,
        hid_state: &viberden_hos::HidSharedState,
        write_shm: impl FnOnce(&[u8]) -> Result<(), E>,
    ) -> Result<bool, E> {
        self.publish_with_writer(Some(hid_state), None, None, write_shm)
    }

    #[cfg(test)]
    fn sync_config(
        &mut self,
        host: &CliHostMemory,
        hid_paddr: GuestPAddr,
        hid_state: &viberden_hos::HidSharedState,
    ) -> Result<bool, viberden_host_mem::HostMemoryError> {
        self.sync_config_with_writer(hid_state, |buf| {
            host.write_physical_bytes(hid_paddr, buf, WriterId::HleService(0))
        })
    }
}

fn sync_standalone_hid_for_observer<E>(
    publisher: &mut HidShmPublisher,
    hid_state: &viberden_hos::HidSharedState,
    sync_error: &mut Option<String>,
    write_shm: impl FnOnce(&[u8]) -> Result<(), E>,
    format_err: impl FnOnce(E) -> String,
) -> bool {
    match publisher.sync_config_with_writer(hid_state, write_shm) {
        Ok(_) => false,
        Err(err) => {
            *sync_error = Some(format_err(err));
            true
        }
    }
}

#[cfg(any(test, feature = "dynarmic"))]
fn sync_verify_dual_hid_for_observer<E: std::fmt::Display>(
    publisher: &mut HidShmPublisher,
    hid_state: &viberden_hos::HidSharedState,
    sync_error: &mut Option<String>,
    write_a: impl FnOnce(&[u8]) -> Result<(), E>,
    write_b: impl FnOnce(&[u8]) -> Result<(), E>,
) -> bool {
    sync_standalone_hid_for_observer(
        publisher,
        hid_state,
        sync_error,
        |buf| {
            write_a(buf).map_err(|err| {
                format!("failed to publish HID shared memory to verify host_a: {err}")
            })?;
            write_b(buf).map_err(|err| {
                format!(
                    "failed to publish HID shared memory to verify host_b after host_a write succeeded: {err}"
                )
            })
        },
        std::convert::identity,
    )
}

const fn should_override_with_hid_sync_error(hid_sync_error: Option<&str>) -> bool {
    hid_sync_error.is_some()
}

fn finalize_observer_hid_sync<T>(
    run_result: Result<T, String>,
    hid_sync_error: Option<String>,
) -> Result<T, String> {
    if should_override_with_hid_sync_error(hid_sync_error.as_deref()) {
        return Err(hid_sync_error.unwrap_or_default());
    }
    run_result
}

fn poll_live_input_for_observer(
    input_arc: &Arc<Mutex<LiveInputHub>>,
    hid_sync_error: &mut Option<String>,
    on_live_hub: impl FnOnce(&mut LiveInputHub),
) -> bool {
    if let Ok(mut hub) = input_arc.lock() {
        on_live_hub(&mut hub);
        false
    } else {
        *hid_sync_error = Some(String::from("live input hub mutex poisoned"));
        true
    }
}

trait RunnableSingleCpu {
    fn run_until_stop_with_observer<F>(
        &mut self,
        max_steps: Option<u64>,
        on_quantum: F,
    ) -> Result<RunReport, viberden_hos::RunnerError>
    where
        F: FnMut(viberden_hos::RunnerQuantumProgress) -> bool;
}

impl<'a, C> RunnableSingleCpu
    for GuestMachine<C, HostRunnerEnv<'a>, HostMappingPublisher<'a>, viberden_hos::IpcRouter>
where
    C: CpuCore<HostRunnerEnv<'a>>,
{
    fn run_until_stop_with_observer<F>(
        &mut self,
        max_steps: Option<u64>,
        on_quantum: F,
    ) -> Result<RunReport, viberden_hos::RunnerError>
    where
        F: FnMut(viberden_hos::RunnerQuantumProgress) -> bool,
    {
        GuestMachine::run_until_stop_with_optional_limit(self, max_steps, on_quantum)
    }
}

impl<'a, C> RunnableSingleCpu
    for GuestMachineA32<C, HostRunnerEnv<'a>, HostMappingPublisher<'a>, viberden_hos::IpcRouter>
where
    C: CpuCoreA32<HostRunnerEnv<'a>>,
{
    fn run_until_stop_with_observer<F>(
        &mut self,
        max_steps: Option<u64>,
        on_quantum: F,
    ) -> Result<RunReport, viberden_hos::RunnerError>
    where
        F: FnMut(viberden_hos::RunnerQuantumProgress) -> bool,
    {
        GuestMachineA32::run_until_stop_with_optional_limit(self, max_steps, on_quantum)
    }
}

fn run_single_cpu_with_hid_sync<M, E: std::fmt::Display>(
    machine: &mut M,
    max_steps: impl Into<Option<u64>>,
    hid_state: &viberden_hos::HidSharedState,
    live_input: Option<&Arc<Mutex<LiveInputHub>>>,
    mut on_live_hub: impl FnMut(&mut LiveInputHub),
    mut write_standalone_shm: impl FnMut(&[u8]) -> Result<(), E>,
    mut on_progress: impl FnMut(viberden_hos::RunnerQuantumProgress) -> bool,
) -> Result<RunReport, String>
where
    M: RunnableSingleCpu,
{
    let mut standalone_hid = live_input.is_none().then(HidShmPublisher::new);
    let mut hid_sync_error: Option<String> = None;
    let run_res = machine
        .run_until_stop_with_observer(max_steps.into(), |progress| {
            if let Some(input_arc) = live_input {
                if poll_live_input_for_observer(input_arc, &mut hid_sync_error, &mut on_live_hub) {
                    return true;
                }
            } else if let Some(standalone) = standalone_hid.as_mut()
                && sync_standalone_hid_for_observer(
                    standalone,
                    hid_state,
                    &mut hid_sync_error,
                    |buf| write_standalone_shm(buf),
                    |err| format!("failed to publish HID shared memory: {err}"),
                )
            {
                return true;
            }
            on_progress(progress)
        })
        .map_err(|err| format!("guest execution failed: {err}"));
    finalize_observer_hid_sync(run_res, hid_sync_error)
}

#[cfg(any(test, feature = "dynarmic"))]
fn run_verify_with_hid_sync<'h, R, C, E: std::fmt::Display>(
    session: &mut VerifySession<'h, R, C>,
    max_steps: impl Into<Option<u64>>,
    hid_state: &viberden_hos::HidSharedState,
    mut write_a: impl FnMut(&[u8]) -> Result<(), E>,
    mut write_b: impl FnMut(&[u8]) -> Result<(), E>,
    mut on_progress: impl FnMut(viberden_hos::RunnerQuantumProgress) -> bool,
) -> Result<VerifyOutcome, String>
where
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
{
    let mut standalone_hid = HidShmPublisher::new();
    let mut hid_sync_error: Option<String> = None;
    let run_res = session.run_until_stop_with_observer(max_steps.into(), |progress| {
        if sync_verify_dual_hid_for_observer(
            &mut standalone_hid,
            hid_state,
            &mut hid_sync_error,
            |buf| write_a(buf),
            |buf| write_b(buf),
        ) {
            return true;
        }
        on_progress(progress)
    });
    finalize_observer_hid_sync(run_res, hid_sync_error)
}

/// Wall-clock pacing of the host input devices.
///
/// The hub runs once per CPU quantum, tens of thousands of times per second, while each device
/// read is a system call; probing an empty `XInput` slot is slower still.
#[derive(Debug, Default)]
struct DevicePoll {
    next_remote: Option<Instant>,
    next_xinput: Option<Instant>,
    xinput: Option<viberden_hos::HidInputSample>,
}

impl DevicePoll {
    /// Twice the guest's own 4 ms HID sampling rate.
    const ACTIVE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(2);
    /// How long a newly plugged controller may take to be noticed.
    const ABSENT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);
}

/// Live host input hub merging Windows `XInput` (Xbox-as-Pro-Controller) and `--frame-tcp`
/// (`VRIN` / `VRKB`) into guest HID shared memory without per-quantum overhead when idle.
/// Returns `true` when `display` configures a post-processing filter, anti-aliasing pass,
/// non-default FSR sharpness, or non-16:9 aspect ratio that requires [`PresentPassExecutor`].
fn display_uses_present_pass_chain(display: &viberden_session::DisplayConfig) -> bool {
    !matches!(
        display.present_filter,
        viberden_policy::PresentFilterMode::Bilinear | viberden_policy::PresentFilterMode::Nearest
    ) || display.present_aa != viberden_session::PresentAaMode::None
        || display.aspect_ratio != viberden_session::AspectRatioMode::Default16x9
        || display.fsr_sharpness_percent != viberden_session::DEFAULT_FSR_SHARPNESS_PERCENT
}

struct PresentFrameReq {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    reply: std::sync::mpsc::SyncSender<Result<Vec<u8>, String>>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct PresentPipelineTeardownState {
    initial_destroy_deferred: bool,
    teardown_error: Option<String>,
    vl_error_count: Option<u64>,
}

fn classify_present_teardown_vl_error(error_count: u64) -> Option<String> {
    (error_count > 0).then(|| format!("present_pass_validation_errors={error_count}"))
}

fn finish_present_worker_teardown(
    exec: viberden_gpu_vk::PresentPassExecutor,
    mut ctx: viberden_gpu_vk::VkHeadlessContext,
    shutdown_timeout_ns: u64,
    teardown: &Arc<Mutex<PresentPipelineTeardownState>>,
) {
    let mut deferred = false;
    let destroy_res = match exec.destroy(&ctx) {
        Ok(()) => Ok(()),
        Err((exec, _)) => {
            deferred = true;
            exec.drain_and_destroy_on_shutdown(&ctx, shutdown_timeout_ns)
        }
    };
    let (vl_error_count, teardown_error) = match destroy_res {
        Ok(()) => match ctx.finish() {
            Ok(report) => {
                let err = classify_present_teardown_vl_error(report.error_count);
                (Some(report.error_count), err)
            }
            Err(err) => (None, Some(format!("present_pass_ctx_finish_error={err}"))),
        },
        Err((_exec, err)) => {
            // Abandon in-flight Vulkan device handles explicitly so `Drop for VkHeadlessContext`
            // never blocks in blind `vkDeviceWaitIdle` or calls `vkDestroyDevice` with live children (#322 [B1]).
            ctx.abandon_in_flight();
            (None, Some(format!("present_pass_teardown_error={err}")))
        }
    };
    if let Some(ref msg) = teardown_error {
        let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!("[Log] {msg}\n"));
    }
    if let Ok(mut guard) = teardown.lock() {
        guard.initial_destroy_deferred = deferred;
        guard.vl_error_count = vl_error_count;
        guard.teardown_error = teardown_error;
    }
}

/// Safe `Send` handle to a dedicated single-owner Vulkan thread executing
/// [`viberden_gpu_vk::PresentPassExecutor`] for `--frame-tcp` output frames.
struct FrameStreamPresentPipeline {
    tx: Option<std::sync::mpsc::SyncSender<PresentFrameReq>>,
    join: Option<std::thread::JoinHandle<()>>,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "inspectable shared teardown state for present pipeline shutdown diagnostics"
        )
    )]
    teardown: Arc<Mutex<PresentPipelineTeardownState>>,
    #[cfg(test)]
    worker_alive: Arc<AtomicBool>,
}

impl FrameStreamPresentPipeline {
    fn open(
        gpu_adapter: Option<String>,
        display: viberden_session::DisplayConfig,
    ) -> Result<Self, String> {
        Self::open_inner(
            gpu_adapter,
            display,
            false,
            5_000_000_000,
            #[cfg(test)]
            None,
        )
    }

    fn open_inner(
        gpu_adapter: Option<String>,
        display: viberden_session::DisplayConfig,
        require_validation: bool,
        shutdown_timeout_ns: u64,
        #[cfg(test)] inject_delayed_fence: Option<std::time::Duration>,
    ) -> Result<Self, String> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PresentFrameReq>(2);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let teardown = Arc::new(Mutex::new(PresentPipelineTeardownState::default()));
        let teardown_bg = Arc::clone(&teardown);
        #[cfg(test)]
        let worker_alive = Arc::new(AtomicBool::new(true));
        #[cfg(test)]
        let worker_alive_bg = Arc::clone(&worker_alive);
        let join = std::thread::Builder::new()
            .name(String::from("viberden-present-pass"))
            .spawn(move || {
                let ctx = match viberden_gpu_vk::VkHeadlessContext::new(
                    &viberden_gpu_vk::VkHeadlessConfig {
                        require_validation,
                        extra_instance_extensions: Vec::new(),
                        extra_device_extensions: Vec::new(),
                        device_name_filter: gpu_adapter,
                    },
                ) {
                    Ok(c) => c,
                    Err(err) => {
                        #[cfg(test)]
                        worker_alive_bg.store(false, Ordering::Release);
                        let _ = init_tx.send(Err(format!(
                            "failed to open Vulkan context for present passes: {err}"
                        )));
                        return;
                    }
                };
                let mut exec = match viberden_gpu_vk::PresentPassExecutor::new(&ctx) {
                    Ok(e) => e,
                    Err(err) => {
                        let _ = ctx.finish();
                        #[cfg(test)]
                        worker_alive_bg.store(false, Ordering::Release);
                        let _ = init_tx
                            .send(Err(format!("failed to create PresentPassExecutor: {err}")));
                        return;
                    }
                };
                #[cfg(test)]
                if let Some(delay) = inject_delayed_fence
                    && let Err(err) =
                        exec.inject_delayed_pending_submission_for_shutdown_test(&ctx, delay)
                {
                    if exec.destroy(&ctx).is_ok() {
                        let _ = ctx.finish();
                    } else {
                        let mut ctx = ctx;
                        ctx.abandon_in_flight();
                    }
                    worker_alive_bg.store(false, Ordering::Release);
                    let _ = init_tx.send(Err(format!(
                        "failed to inject delayed pending fence: {err}"
                    )));
                    return;
                }
                let _ = init_tx.send(Ok(()));
                while let Ok(req) = rx.recv() {
                    let res = exec
                        .execute_rgba8(
                            &ctx, &req.rgba, req.width, req.height, req.width, req.height, &display,
                        )
                        .map_err(|err| format!("PresentPassExecutor failed: {err}"));
                    let _ = req.reply.send(res);
                }
                finish_present_worker_teardown(exec, ctx, shutdown_timeout_ns, &teardown_bg);
                #[cfg(test)]
                worker_alive_bg.store(false, Ordering::Release);
            })
            .map_err(|err| format!("failed to spawn present-pass thread: {err}"))?;
        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                join: Some(join),
                teardown,
                #[cfg(test)]
                worker_alive,
            }),
            Ok(Err(err)) => {
                let _ = join.join();
                Err(err)
            }
            Err(_) => {
                let _ = join.join();
                Err(String::from("present-pass thread terminated during init"))
            }
        }
    }

    fn process_rgba8(&mut self, rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
        let Some(tx) = self.tx.as_ref() else {
            return Err(String::from("present_pipeline_closed"));
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        tx.send(PresentFrameReq {
            rgba: rgba.to_vec(),
            width,
            height,
            reply: reply_tx,
        })
        .map_err(|_| String::from("present_pipeline_disconnected"))?;
        reply_rx
            .recv()
            .map_err(|_| String::from("present_pipeline_reply_dropped"))?
    }
}

impl Drop for FrameStreamPresentPipeline {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

struct LiveInputHub {
    gamepad: crate::gamepad::GamepadSelection,
    layout: crate::gamepad::GamepadLayout,
    xinput: Option<crate::gamepad::XInputPoller>,
    frame_client: Option<crate::frame_stream::FrameStreamClient>,
    present_pipeline: Option<FrameStreamPresentPipeline>,
    decode_scratch: crate::frame_stream::FrameDecodeScratch,
    publisher: HidShmPublisher,
    active_sources: ActiveHidSources,
    control_state: Option<Arc<Mutex<ControlSessionState>>>,
    active_control_hold: Option<(viberden_hos::HidInputSample, Instant)>,
    device_poll: DevicePoll,
    control_hold_needs_release: bool,
    frame_decode_errors: u64,
    present_pass_errors: u64,
    last_present_pass_error: Option<String>,
    disconnect_logged: bool,
}

impl LiveInputHub {
    #[cfg(test)]
    fn open(log_args: &crate::args::RunLogArgs) -> Result<Option<Self>, String> {
        Self::open_with_filter(log_args, log_args.display.present_filter)
    }

    fn open_with_filter(
        log_args: &crate::args::RunLogArgs,
        effective_present_filter: viberden_policy::PresentFilterMode,
    ) -> Result<Option<Self>, String> {
        let gamepad = log_args.effective_gamepad();
        let frame_client = match log_args.frame_tcp {
            Some(addr) => Some(crate::frame_stream::FrameStreamClient::connect(addr)?),
            None => None,
        };
        if gamepad == crate::gamepad::GamepadSelection::Off && frame_client.is_none() {
            return Ok(None);
        }
        let mut effective_display = log_args.display;
        effective_display.present_filter = effective_present_filter;
        let present_pipeline =
            if frame_client.is_some() && display_uses_present_pass_chain(&effective_display) {
                Some(FrameStreamPresentPipeline::open(
                    log_args.gpu.clone(),
                    effective_display,
                )?)
            } else {
                None
            };
        let xinput = if gamepad == crate::gamepad::GamepadSelection::Off {
            None
        } else {
            crate::gamepad::XInputPoller::open()
        };
        Ok(Some(Self {
            gamepad,
            layout: log_args.gamepad_layout,
            xinput,
            frame_client,
            present_pipeline,
            decode_scratch: crate::frame_stream::FrameDecodeScratch::default(),
            publisher: HidShmPublisher::new(),
            active_sources: ActiveHidSources::default(),
            control_state: None,
            active_control_hold: None,
            device_poll: DevicePoll::default(),
            control_hold_needs_release: false,
            frame_decode_errors: 0,
            present_pass_errors: 0,
            last_present_pass_error: None,
            disconnect_logged: false,
        }))
    }

    const fn has_frame_client(&self) -> bool {
        self.frame_client.is_some()
    }

    const fn is_frame_stream_disconnected(&self) -> bool {
        match self.frame_client.as_ref() {
            Some(client) => client.is_disconnected(),
            None => true,
        }
    }

    fn take_decode_scratch(&mut self) -> crate::frame_stream::FrameDecodeScratch {
        std::mem::take(&mut self.decode_scratch)
    }

    fn restore_decode_scratch(&mut self, scratch: crate::frame_stream::FrameDecodeScratch) {
        self.decode_scratch = scratch;
    }

    fn record_frame_decode_error(&mut self) {
        self.frame_decode_errors = self.frame_decode_errors.saturating_add(1);
    }

    fn take_unlogged_disconnect_reason(&mut self) -> Option<String> {
        let client = self.frame_client.as_ref()?;
        if !client.is_disconnected() || self.disconnect_logged {
            return None;
        }
        self.disconnect_logged = true;
        Some(
            client
                .disconnect_reason()
                .unwrap_or("disconnected")
                .to_owned(),
        )
    }

    fn frame_stream_diagnostics(&self) -> FrameStreamDiagnostics {
        let (frames_sent, frames_dropped, send_errors, disconnect_events) =
            self.frame_client.as_ref().map_or((0, 0, 0, 0), |c| {
                (
                    c.frames_sent(),
                    c.frames_dropped(),
                    c.send_errors(),
                    c.disconnect_events(),
                )
            });
        FrameStreamDiagnostics {
            frames_sent,
            frames_dropped,
            frame_decode_errors: self.frame_decode_errors,
            present_pass_errors: self.present_pass_errors,
            last_present_pass_error: self.last_present_pass_error.clone(),
            send_errors,
            disconnect_events,
            shm_write_errors: self.publisher.shm_write_errors(),
        }
    }

    fn apply_polled_samples_with_state_and_writer<E>(
        &mut self,
        hid_state: Option<&viberden_hos::HidSharedState>,
        xinput_sample: Option<viberden_hos::HidInputSample>,
        remote_npad: Option<viberden_hos::HidInputSample>,
        remote_kb: Option<viberden_hos::HidKeyboardSample>,
        write_shm: impl FnOnce(&[u8]) -> Result<(), E>,
    ) {
        let target_npad = match (xinput_sample, remote_npad) {
            (Some(local), Some(remote)) => Some(crate::gamepad::merge_hid_samples(local, remote)),
            (Some(local), None) => Some(local),
            (None, Some(remote)) => Some(remote),
            (None, None) => (self.active_sources.xinput || self.active_sources.remote_npad)
                .then(viberden_hos::HidInputSample::default),
        };
        let target_kb = match remote_kb {
            Some(kb) => Some(kb),
            None => self
                .active_sources
                .remote_kb
                .then(viberden_hos::HidKeyboardSample::default),
        };
        if self
            .publisher
            .publish_with_writer(hid_state, target_npad, target_kb, write_shm)
            .is_err()
        {
            return;
        }
        self.active_sources.xinput = xinput_sample.is_some();
        self.active_sources.remote_npad = remote_npad.is_some();
        self.active_sources.remote_kb = remote_kb.is_some();
    }

    #[cfg(test)]
    fn apply_polled_samples_with_writer<E>(
        &mut self,
        xinput_sample: Option<viberden_hos::HidInputSample>,
        remote_npad: Option<viberden_hos::HidInputSample>,
        remote_kb: Option<viberden_hos::HidKeyboardSample>,
        write_shm: impl FnOnce(&[u8]) -> Result<(), E>,
    ) {
        self.apply_polled_samples_with_state_and_writer(
            None,
            xinput_sample,
            remote_npad,
            remote_kb,
            write_shm,
        );
    }

    fn attach_control(&mut self, ctrl_state: Arc<Mutex<ControlSessionState>>) {
        self.control_state = Some(ctrl_state);
    }

    fn poll_control_input(&mut self) -> Option<viberden_hos::HidInputSample> {
        let now = Instant::now();
        if let Some((sample, deadline)) = self.active_control_hold {
            if now < deadline {
                return Some(sample);
            }
            self.active_control_hold = None;
            self.control_hold_needs_release = true;
        }
        if self.control_hold_needs_release {
            self.control_hold_needs_release = false;
            return Some(viberden_hos::HidInputSample::default());
        }
        if let Some(ctrl_arc) = self.control_state.as_ref()
            && let Ok(mut guard) = ctrl_arc.try_lock()
            && let Some(cmd) = guard.pending_inputs.pop_front()
        {
            let sample = input_command_to_hid_sample(cmd);
            let dur = match cmd.hold {
                viberden_control::input::InputDuration::Frames(f) => {
                    std::time::Duration::from_micros(u64::from(f).saturating_mul(16_667))
                }
                viberden_control::input::InputDuration::Milliseconds(ms) => {
                    std::time::Duration::from_millis(u64::from(ms))
                }
            };
            self.active_control_hold = Some((sample, now.checked_add(dur).unwrap_or(now)));
            return Some(sample);
        }
        None
    }

    fn poll_and_apply(
        &mut self,
        host: &CliHostMemory,
        hid_paddr: GuestPAddr,
        hid_state: Option<&viberden_hos::HidSharedState>,
    ) {
        let now = Instant::now();
        if self.device_poll.next_remote.is_none_or(|due| now >= due) {
            self.device_poll.next_remote = now.checked_add(DevicePoll::ACTIVE_INTERVAL);
            if let Some(client) = self.frame_client.as_mut() {
                let _ = client.poll_inputs();
            }
        }
        if let Some(poller) = self.xinput.as_ref()
            && self.device_poll.next_xinput.is_none_or(|due| now >= due)
        {
            self.device_poll.xinput = poller.poll(self.gamepad, self.layout);
            let wait = if self.device_poll.xinput.is_some() {
                DevicePoll::ACTIVE_INTERVAL
            } else {
                DevicePoll::ABSENT_INTERVAL
            };
            self.device_poll.next_xinput = now.checked_add(wait);
        }
        let xinput_sample = self.device_poll.xinput;
        let frame_remote_npad = self
            .frame_client
            .as_ref()
            .and_then(crate::frame_stream::FrameStreamClient::latest_npad);
        let control_npad = self.poll_control_input();
        let remote_npad = match (frame_remote_npad, control_npad) {
            (Some(a), Some(b)) => Some(crate::gamepad::merge_hid_samples(a, b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let remote_kb = self
            .frame_client
            .as_ref()
            .and_then(crate::frame_stream::FrameStreamClient::latest_keyboard);
        self.apply_polled_samples_with_state_and_writer(
            hid_state,
            xinput_sample,
            remote_npad,
            remote_kb,
            |buf| host.write_physical_bytes(hid_paddr, buf, WriterId::HleService(0)),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "sends decoded RGBA8 framebuffer and frame telemetry in one VRFR packet"
    )]
    fn send_present_frame(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
        frame_index: u64,
        steps: u64,
        draws_3d: u64,
        clears_3d: u64,
    ) {
        let Some(client) = self.frame_client.as_mut() else {
            return;
        };
        let hdr = crate::frame_stream::FrameStreamHeader {
            width,
            height,
            frame_index,
            steps,
            draws_3d: u32::try_from(draws_3d).unwrap_or(u32::MAX),
            clears_3d: u32::try_from(clears_3d).unwrap_or(u32::MAX),
        };
        if let Some(pipeline) = self.present_pipeline.as_mut() {
            match pipeline.process_rgba8(rgba, width, height) {
                Ok(processed) => {
                    let _ = client.send_frame(hdr, &processed);
                }
                Err(err) => {
                    self.present_pass_errors = self.present_pass_errors.saturating_add(1);
                    self.last_present_pass_error = Some(err);
                }
            }
            return;
        }
        let _ = client.send_frame(hdr, rgba);
    }
}

/// Runs a guest image (`NRO` or `ExeFS`) on a single CPU core (`InterpA64` or `DynarmicA64`) over `host`.
struct SingleCpuRuntimeOptions<'a> {
    vk_validation: bool,
    gpu_adapter: Option<String>,
    resolution_scale: viberden_session::ResolutionScale,
    pipeline_cache_path: Option<PathBuf>,
    failed_shader_dump_dir: Option<viberden_gpu_vk::ShaderDumpTarget>,
    control: Option<(&'a Arc<LiveControlMetrics>, &'a Arc<AtomicBool>)>,
    session_log: Option<Arc<Mutex<SessionLogWriter>>>,
    selection: viberden_policy::LogSelection,
    run_started: Instant,
    live_input: Option<Arc<Mutex<LiveInputHub>>>,
    trace_recorder: Option<SharedLiveTraceRecorder>,
}

impl SingleCpuRuntimeOptions<'_> {
    fn live_control(&self) -> Option<Arc<LiveControlMetrics>> {
        self.control.map(|(live, _)| Arc::clone(live))
    }
}

#[cfg(test)]
impl<'a> SingleCpuRuntimeOptions<'a> {
    fn test_with_control(
        control: Option<(&'a Arc<LiveControlMetrics>, &'a Arc<AtomicBool>)>,
    ) -> Self {
        Self {
            vk_validation: false,
            gpu_adapter: None,
            resolution_scale: viberden_session::ResolutionScale::Native,
            pipeline_cache_path: None,
            failed_shader_dump_dir: None,
            control,
            session_log: None,
            selection: viberden_policy::LogSelection::default(),
            run_started: Instant::now(),
            live_input: None,
            trace_recorder: None,
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "binds host memory, guest boot params, overshoot guard, and core factory explicitly"
)]
fn execute_single_cpu_on_host<'a, C>(
    host: &'a Arc<CliHostMemory>,
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    policies: &PolicySet,
    argv: Option<&str>,
    max_steps: impl Into<Option<u64>>,
    max_run_overshoot_guard: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    make_core: impl FnOnce(PlatformFacts) -> Result<C, String>,
) -> Result<(RunReport, CliGpuExecDiagnostics), String>
where
    C: CpuCore<HostRunnerEnv<'a>>,
{
    execute_single_cpu_on_host_with_control(
        host,
        image,
        platform,
        dram_layout,
        policies,
        argv,
        max_steps,
        max_run_overshoot_guard,
        sd_fs,
        SingleCpuRuntimeOptions {
            vk_validation: cfg!(debug_assertions),
            gpu_adapter: None,
            resolution_scale: viberden_session::ResolutionScale::Native,
            pipeline_cache_path: None,
            failed_shader_dump_dir: None,
            control: None,
            session_log: None,
            selection: viberden_policy::LogSelection::off(),
            run_started: Instant::now(),
            live_input: None,
            trace_recorder: None,
        },
        make_core,
    )
    .map(|(report, gpu_diag, _)| (report, gpu_diag))
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors execute_single_cpu_on_host_with_control for static-dispatch A32 cores"
)]
#[cfg(test)]
fn execute_single_cpu_a32_on_host<'a, C>(
    host: &'a Arc<CliHostMemory>,
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    policies: &PolicySet,
    argv: Option<&str>,
    max_steps: impl Into<Option<u64>>,
    max_run_overshoot_guard: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    opts: SingleCpuRuntimeOptions<'_>,
    make_core: impl FnOnce(PlatformFacts) -> Result<C, String>,
) -> Result<(RunReport, CliGpuExecDiagnostics, ServiceDiagnostics), String>
where
    C: CpuCoreA32<HostRunnerEnv<'a>>,
{
    execute_single_cpu_a32_on_host_with_resources(
        host,
        image,
        platform,
        dram_layout,
        policies,
        argv,
        max_steps,
        max_run_overshoot_guard,
        sd_fs,
        BootHostResources::default(),
        opts,
        make_core,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors execute_single_cpu_on_host_with_resources for static-dispatch A32 cores"
)]
fn execute_single_cpu_a32_on_host_with_resources<'a, C>(
    host: &'a Arc<CliHostMemory>,
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    policies: &PolicySet,
    argv: Option<&str>,
    max_steps: impl Into<Option<u64>>,
    max_run_overshoot_guard: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    resources: BootHostResources<'_>,
    mut opts: SingleCpuRuntimeOptions<'_>,
    make_core: impl FnOnce(PlatformFacts) -> Result<C, String>,
) -> Result<(RunReport, CliGpuExecDiagnostics, ServiceDiagnostics), String>
where
    C: CpuCoreA32<HostRunnerEnv<'a>>,
{
    let mut publisher = HostMappingPublisher::new(host.as_ref());
    let dram_bytes = host.device_memory().len().get();
    let booted = boot_guest_image_with_resources(
        image,
        platform,
        dram_layout,
        dram_bytes,
        argv,
        sd_fs,
        &mut publisher,
        resources,
    )?;
    if booted.guest_arch != GuestArch::A32 {
        return Err(String::from(
            "internal error: A32 runner invoked for non-A32 image",
        ));
    }
    let initial_ctx_a32 = booted
        .initial_context_a32
        .ok_or_else(|| String::from("internal error: missing A32 initial context"))?;
    let gpu_diag = attach_maxwell_gpu_backend_with_options(
        &booted.nvdrv_state,
        vec![Arc::clone(host)],
        policies,
        opts.vk_validation,
        opts.gpu_adapter.clone(),
        opts.resolution_scale,
        opts.pipeline_cache_path.take(),
        opts.failed_shader_dump_dir.take(),
        opts.live_control(),
        opts.trace_recorder.clone(),
    )?;
    install_vi_present_hook(
        &booted.vi_state,
        &booted.nvdrv_state,
        host,
        &gpu_diag,
        &opts,
    );
    let platform_facts = booted.kernel.platform();
    let core = make_core(platform_facts)?;
    let write_log_error = Rc::new(RefCell::new(None));
    let (report, watch) = {
        let env = HostRunnerEnv::new(
            host.as_ref(),
            platform_facts.cntfrq_hz,
            Rc::clone(&write_log_error),
        )
        .map_err(|err| format!("failed to open HostRunnerEnv: {err}"))?;
        let mut machine = GuestMachineA32::new(
            core,
            env,
            booted.kernel,
            publisher,
            booted.ipc,
            booted.main_thread,
            initial_ctx_a32,
            booted.tls_va,
            RunnerConfig {
                max_run_overshoot_guard,
                ..RunnerConfig::default()
            }
            .with_platform_clock(platform_facts),
        )
        .map_err(|err| format!("GuestMachineA32::new failed: {err}"))?;
        let _ = host
            .drain_write_log(|_| ControlFlow::Continue(()))
            .map_err(|err| format!("failed to drain HostMemory write log before run: {err}"))?;
        let mut watch =
            GuestWatch::new(&booted.vi_state, opts.session_log.as_ref(), Instant::now());
        machine.set_diagnostics(Arc::clone(&watch.diagnostics));
        let mut periodic = opts
            .session_log
            .as_ref()
            .filter(|_| opts.selection.is_enabled())
            .map(|_| PeriodicStatsState::new(opts.run_started, opts.selection));
        let hid_shmem_paddr = booted.hid_shmem_paddr;
        let hid_state = booted.service_set.hid_state();
        let report = run_single_cpu_with_hid_sync(
            &mut machine,
            max_steps.into(),
            hid_state.as_ref(),
            opts.live_input.as_ref(),
            |hub| {
                hub.poll_and_apply(host.as_ref(), hid_shmem_paddr, Some(hid_state.as_ref()));
                if let Some(reason) = hub.take_unlogged_disconnect_reason()
                    && let Some(log_arc) = opts.session_log.as_ref()
                    && let Ok(mut writer) = log_arc.lock()
                    && let Err(err) = writer.emit_stats_line(
                        viberden_policy::LogGroup::Gpu,
                        viberden_policy::StatsLevel::Basic,
                        false,
                        &format!("frame_stream_warning: disconnected ({reason})"),
                    )
                {
                    writer.record_deferred_error(err);
                }
            },
            |buf| host.write_physical_bytes(hid_shmem_paddr, buf, WriterId::HleService(0)),
            |progress| {
                watch.on_quantum();
                if let (Some(p), Some(log_arc)) = (periodic.as_mut(), opts.session_log.as_ref()) {
                    let _ = p.maybe_emit_at(Instant::now(), progress, &gpu_diag, log_arc);
                }
                if let Some((live, quit)) = opts.control {
                    live.steps.store(progress.total_steps, Ordering::Relaxed);
                    live.set_svc_breaks(progress.svc_breaks);
                    quit.load(Ordering::Acquire)
                } else {
                    false
                }
            },
        )?;
        (report, watch)
    };
    log_run_stop(
        opts.session_log.as_ref(),
        &stop_reason_label(report.stop_reason),
        Some(&report),
    );
    watch.write_pending("stop");
    if let Some((live, _)) = opts.control {
        live.set_svc_breaks(u64::try_from(report.break_events.len()).unwrap_or(u64::MAX));
        if matches!(report.stop_reason, StopReason::MemoryFault { .. }) {
            live.record_unmapped_fault();
        }
    }
    if let Some(err) = write_log_error.borrow_mut().take() {
        return Err(err);
    }
    let service_diag = booted.service_set.diagnostics_snapshot();
    detach_gpu_backend_from_nvdrv(&booted.nvdrv_state);
    Ok((
        report,
        snapshot_gpu_exec_diag_with_nvdrv(&gpu_diag, &booted.nvdrv_state),
        service_diag,
    ))
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "binds host memory, guest image, platform, DRAM layout, policy set, CLI args, SD FS, control/log hooks, and CPU constructor"
)]
fn execute_single_cpu_on_host_with_control<'a, C>(
    host: &'a Arc<CliHostMemory>,
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    policies: &PolicySet,
    argv: Option<&str>,
    max_steps: impl Into<Option<u64>>,
    max_run_overshoot_guard: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    opts: SingleCpuRuntimeOptions<'_>,
    make_core: impl FnOnce(PlatformFacts) -> Result<C, String>,
) -> Result<(RunReport, CliGpuExecDiagnostics, ServiceDiagnostics), String>
where
    C: CpuCore<HostRunnerEnv<'a>>,
{
    execute_single_cpu_on_host_with_resources(
        host,
        image,
        platform,
        dram_layout,
        policies,
        argv,
        max_steps,
        max_run_overshoot_guard,
        sd_fs,
        BootHostResources::default(),
        opts,
        make_core,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "binds host memory, guest image, platform, DRAM layout, policy set, CLI args, SD FS, host resources, control/log hooks, and CPU constructor"
)]
fn execute_single_cpu_on_host_with_resources<'a, C>(
    host: &'a Arc<CliHostMemory>,
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    policies: &PolicySet,
    argv: Option<&str>,
    max_steps: impl Into<Option<u64>>,
    max_run_overshoot_guard: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    resources: BootHostResources<'_>,
    mut opts: SingleCpuRuntimeOptions<'_>,
    make_core: impl FnOnce(PlatformFacts) -> Result<C, String>,
) -> Result<(RunReport, CliGpuExecDiagnostics, ServiceDiagnostics), String>
where
    C: CpuCore<HostRunnerEnv<'a>>,
{
    let mut publisher = HostMappingPublisher::new(host.as_ref());
    let dram_bytes = host.device_memory().len().get();
    let booted = boot_guest_image_with_resources(
        image,
        platform,
        dram_layout,
        dram_bytes,
        argv,
        sd_fs,
        &mut publisher,
        resources,
    )?;
    let gpu_diag = attach_maxwell_gpu_backend_with_options(
        &booted.nvdrv_state,
        vec![Arc::clone(host)],
        policies,
        opts.vk_validation,
        opts.gpu_adapter.clone(),
        opts.resolution_scale,
        opts.pipeline_cache_path.take(),
        opts.failed_shader_dump_dir.take(),
        opts.live_control(),
        opts.trace_recorder.clone(),
    )?;
    install_vi_present_hook(
        &booted.vi_state,
        &booted.nvdrv_state,
        host,
        &gpu_diag,
        &opts,
    );
    let platform_facts = booted.kernel.platform();
    let core = make_core(platform_facts)?;
    let write_log_error = Rc::new(RefCell::new(None));
    let (report, watch) = {
        let env = HostRunnerEnv::new(
            host.as_ref(),
            platform_facts.cntfrq_hz,
            Rc::clone(&write_log_error),
        )
        .map_err(|err| format!("failed to open HostRunnerEnv: {err}"))?;
        let mut machine = GuestMachine::new(
            core,
            env,
            publisher,
            booted.kernel,
            booted.ipc,
            booted.main_thread,
            booted.initial_context,
            booted.tls_va,
            RunnerConfig {
                max_run_overshoot_guard,
                ..RunnerConfig::default()
            }
            .with_platform_clock(platform_facts),
        )
        .map_err(|err| format!("GuestMachine::new failed: {err}"))?;
        let _ = host
            .drain_write_log(|_| ControlFlow::Continue(()))
            .map_err(|err| format!("failed to drain HostMemory write log before run: {err}"))?;
        let mut watch =
            GuestWatch::new(&booted.vi_state, opts.session_log.as_ref(), Instant::now());
        machine.set_diagnostics(Arc::clone(&watch.diagnostics));
        let mut periodic = opts
            .session_log
            .as_ref()
            .filter(|_| opts.selection.is_enabled())
            .map(|_| PeriodicStatsState::new(opts.run_started, opts.selection));
        let hid_shmem_paddr = booted.hid_shmem_paddr;
        let hid_state = booted.service_set.hid_state();
        let report = run_single_cpu_with_hid_sync(
            &mut machine,
            max_steps.into(),
            hid_state.as_ref(),
            opts.live_input.as_ref(),
            |hub| {
                hub.poll_and_apply(host.as_ref(), hid_shmem_paddr, Some(hid_state.as_ref()));
                if let Some(reason) = hub.take_unlogged_disconnect_reason()
                    && let Some(log_arc) = opts.session_log.as_ref()
                    && let Ok(mut writer) = log_arc.lock()
                    && let Err(err) = writer.emit_stats_line(
                        viberden_policy::LogGroup::Gpu,
                        viberden_policy::StatsLevel::Basic,
                        false,
                        &format!("frame_stream_warning: disconnected ({reason})"),
                    )
                {
                    writer.record_deferred_error(err);
                }
            },
            |buf| host.write_physical_bytes(hid_shmem_paddr, buf, WriterId::HleService(0)),
            |progress| {
                watch.on_quantum();
                if let (Some(p), Some(log_arc)) = (periodic.as_mut(), opts.session_log.as_ref()) {
                    let _ = p.maybe_emit_at(Instant::now(), progress, &gpu_diag, log_arc);
                }
                if let Some((live, quit)) = opts.control {
                    live.steps.store(progress.total_steps, Ordering::Relaxed);
                    live.set_svc_breaks(progress.svc_breaks);
                    quit.load(Ordering::Acquire)
                } else {
                    false
                }
            },
        )?;
        (report, watch)
    };
    log_run_stop(
        opts.session_log.as_ref(),
        &stop_reason_label(report.stop_reason),
        Some(&report),
    );
    watch.write_pending("stop");
    if let Some((live, _)) = opts.control {
        live.set_svc_breaks(u64::try_from(report.break_events.len()).unwrap_or(u64::MAX));
        if matches!(report.stop_reason, StopReason::MemoryFault { .. }) {
            live.record_unmapped_fault();
        }
    }
    if let Some(err) = write_log_error.borrow_mut().take() {
        return Err(err);
    }
    let service_diag = booted.service_set.diagnostics_snapshot();
    detach_gpu_backend_from_nvdrv(&booted.nvdrv_state);
    Ok((
        report,
        snapshot_gpu_exec_diag_with_nvdrv(&gpu_diag, &booted.nvdrv_state),
        service_diag,
    ))
}

fn run_with_single_host<T, F>(dram_bytes: u64, f: F) -> Result<T, String>
where
    F: for<'a> FnOnce(&'a Arc<CliHostMemory>) -> Result<T, String>,
{
    let host = Arc::new(create_host_memory(dram_bytes)?);
    let run_result = f(&host);
    let teardown_result = teardown_host_memory(&host);
    match (run_result, teardown_result) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(err), _) => Err(err),
        (Ok(_), Err(td)) => Err(td),
    }
}

#[cfg(feature = "dynarmic")]
fn run_with_single_host_fastmem<T, F>(
    dram_bytes: u64,
    f: F,
) -> Result<(T, FastmemSessionDiag), String>
where
    F: for<'a> FnOnce(&'a Arc<CliHostMemory>) -> Result<T, String>,
{
    let host = Arc::new(create_host_memory_with_fastmem(dram_bytes)?);
    let run_result = f(&host);
    let counters = host.counters();
    let fastmem_diag = FastmemSessionDiag::from_counters(&counters);
    let teardown_result = teardown_host_memory(&host);
    match (run_result, teardown_result) {
        (Ok(value), Ok(())) => Ok((value, fastmem_diag)),
        (Err(err), _) => Err(err),
        (Ok(_), Err(td)) => Err(td),
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FastmemSessionDiag {
    splits: u64,
    cb_unmapped: u64,
    cb_protected: u64,
    cb_marked: u64,
}

impl FastmemSessionDiag {
    #[cfg(feature = "dynarmic")]
    const fn from_counters(c: &viberden_host_mem::HostMemoryCounters) -> Self {
        Self {
            splits: c.fastmem_splits,
            cb_unmapped: c.fastmem_cb_unmapped,
            cb_protected: c.fastmem_cb_protected,
            cb_marked: c.fastmem_cb_marked,
        }
    }
}

fn format_fastmem_diag_summary_line(diag: &FastmemSessionDiag) -> String {
    format!(
        "fastmem_diag: splits={} cb_unmapped={} cb_protected={} cb_marked={}\n",
        diag.splits, diag.cb_unmapped, diag.cb_protected, diag.cb_marked
    )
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
    Matched(Box<RunReport>),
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
        publish_batch_to_host(self.host_b, batch)?;
        for &(paddr, len) in &batch.released_physical {
            if !self.phys_alloc.free(paddr, len) {
                return Err(RunnerError::MappingPublish(format!(
                    "failed to reclaim released physical range ({paddr}, {len})"
                )));
            }
        }
        Ok(())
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

    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), RunnerError> {
        self.host_a
            .read_physical_bytes(paddr, dst)
            .map_err(|err| RunnerError::MappingPublish(err.to_string()))
    }
}

/// [`GuestMemoryAccess`] wrapper for single-kernel dual-CPU SVC/IPC dispatch:
/// reads from `hle_a` (already verified byte-identical to `host_b`) and mirrors every write/zero
/// identically to both `hle_a` and `hle_b` under `WriterId::HleService(0)`.
#[cfg(any(test, feature = "dynarmic"))]
struct MirroringGuestMemory<'a, 'h> {
    hle_a: &'a mut HostMemoryAccessGuard<'h, PublishedTranslator, DynamicGpuProducerLander>,
    hle_b: &'a mut HostMemoryAccessGuard<'h, PublishedTranslator, DynamicGpuProducerLander>,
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
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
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

    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), Self::Error> {
        self.publisher.write_physical(paddr, src, writer)
    }

    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), Self::Error> {
        self.publisher.read_physical(paddr, dst)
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
    adapter: &mut HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>,
    scratch: &mut Vec<PendingIcacheOp>,
) -> Result<(), RunnerError>
where
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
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
        gpu_counters: ipc.gpu_counters(),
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
    cpu_a: HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>,
    cpu_b: HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>,
    hle_a: HostMemoryAccessGuard<'h, PublishedTranslator, DynamicGpuProducerLander>,
    hle_b: HostMemoryAccessGuard<'h, PublishedTranslator, DynamicGpuProducerLander>,
    threads: BTreeMap<KernelObjectHandle, ThreadExecState>,
    active_thread: Option<KernelObjectHandle>,
    next_core_cursor: u8,
    tls_allocator: TlsSlotAllocator,
    clock: viberden_hos::runner::StepClock,
    clock_config: RunnerConfig,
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
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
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

        let _ = self
            .host_a
            .drain_write_log(|_| ControlFlow::Continue(()))
            .map_err(|err| format!("failed to drain host_a write log after SVC: {err}"))?;
        let _ = self
            .host_b
            .drain_write_log(|_| ControlFlow::Continue(()))
            .map_err(|err| format!("failed to drain host_b write log after SVC: {err}"))?;

        if let Some(ts) = self.threads.get_mut(&caller) {
            ts.ctx = ctx.clone();
        }
        match outcome {
            SvcOutcome::ProcessExited => return Ok(Some(StopReason::ProcessExited)),
            SvcOutcome::GuestBreak(ev) => return Ok(Some(StopReason::GuestBreak(ev))),
            SvcOutcome::UnimplementedSvc { imm: raw_imm } => {
                return Ok(Some(StopReason::UnimplementedSvc { imm: raw_imm }));
            }
            SvcOutcome::SessionStopped(req) => {
                return Ok(Some(match req {
                    SessionStopRequest::Fatal {
                        error_code,
                        policy,
                        pc,
                    } => StopReason::GuestFatal {
                        error_code,
                        policy,
                        pc,
                    },
                    SessionStopRequest::AppletExit => StopReason::AppletExit,
                }));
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
            SvcOutcome::GetThreadContext3 {
                target,
                out_context,
            } => {
                let rc = self.write_verified_thread_context(target, out_context)?;
                let _ = ctx.set_gpr(0, u64::from(rc.raw()));
                if let Some(ts) = self.threads.get_mut(&caller) {
                    let _ = ts.ctx.set_gpr(0, u64::from(rc.raw()));
                }
            }
            SvcOutcome::Continue => {}
        }

        self.apply_svc_thread_state(caller, &ctx)?;
        Ok(None)
    }

    fn write_verified_thread_context(
        &mut self,
        target: KernelObjectHandle,
        out_context: GuestVAddr,
    ) -> Result<ResultCode, String> {
        let live_ctx = if self.active_thread == Some(target) {
            self.ref_core
                .context()
                .map_err(|err| format!("ref_core.context failed: {err}"))?
        } else {
            let Some(ts) = self.threads.get(&target) else {
                return Ok(ResultCode::KERNEL_INVALID_HANDLE);
            };
            ts.ctx.clone()
        };
        let pending = self
            .threads
            .get(&target)
            .map_or(PendingSvcWriteback::None, |ts| ts.pending_writeback);
        let encoded = build_live_a64_thread_context(&self.kernel, target, &live_ctx, pending);
        let mut mirror_mem = MirroringGuestMemory {
            hle_a: &mut self.hle_a,
            hle_b: &mut self.hle_b,
        };
        let write_res = mirror_mem.write_bytes(out_context, WriterId::HleService(0), &encoded);
        let _ = self
            .host_a
            .drain_write_log(|_| ControlFlow::Continue(()))
            .map_err(|err| {
                format!("failed to drain host_a write log after GetThreadContext3: {err}")
            })?;
        let _ = self
            .host_b
            .drain_write_log(|_| ControlFlow::Continue(()))
            .map_err(|err| {
                format!("failed to drain host_b write log after GetThreadContext3: {err}")
            })?;
        if write_res.is_err() {
            return Ok(ResultCode::KERNEL_INVALID_POINTER);
        }
        Ok(ResultCode::SUCCESS)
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

    fn matched_report(&self, reason: StopReason, total_steps: u64) -> VerifyOutcome {
        VerifyOutcome::Matched(Box::new(build_run_report(
            &self.kernel,
            &self.ipc,
            reason,
            total_steps,
        )))
    }

    #[cfg(test)]
    fn run_until_stop(&mut self, max_steps: u64) -> Result<VerifyOutcome, String> {
        self.run_until_stop_with_observer(Some(max_steps), |_| false)
    }

    fn run_until_stop_with_observer<F>(
        &mut self,
        max_steps: Option<u64>,
        mut on_step: F,
    ) -> Result<VerifyOutcome, String>
    where
        F: FnMut(viberden_hos::RunnerQuantumProgress) -> bool,
    {
        let mut total_steps: u64 = 0;
        loop {
            let progress = viberden_hos::RunnerQuantumProgress {
                total_steps,
                total_ticks: self.kernel.system_tick(),
                svc_breaks: u64::try_from(self.kernel.break_events().len()).unwrap_or(u64::MAX),
            };
            if on_step(progress) {
                return Ok(self.matched_report(StopReason::QuitRequested, total_steps));
            }
            if let Some(limit) = max_steps
                && total_steps >= limit
            {
                return Ok(self.matched_report(StopReason::StepLimitReached, total_steps));
            }

            let Some((selected_core, next_handle)) =
                select_running_thread(&self.kernel, self.next_core_cursor)
            else {
                let blocked_threads = count_blocked_threads(&self.kernel, &self.threads);
                if blocked_threads == 0 {
                    return Ok(self.matched_report(StopReason::AllThreadsExited, total_steps));
                }
                let now_tick = self.kernel.system_tick();
                let kernel_wake = self.kernel.next_wake_tick();
                let periodic_wake = self
                    .ipc
                    .next_periodic_event_tick(now_tick)
                    .filter(|&t| t > now_tick);
                let next_deadline = match (kernel_wake, periodic_wake) {
                    (Some(kw), Some(pw)) => Some(kw.min(pw)),
                    (Some(kw), None) => Some(kw),
                    (None, Some(pw)) => Some(pw),
                    (None, None) => None,
                };
                if let Some(deadline) = next_deadline {
                    let _ = self.kernel.set_system_tick(deadline);
                    self.ipc
                        .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                    if select_running_thread(&self.kernel, self.next_core_cursor).is_some() {
                        continue;
                    }
                    if let Some(kw) = kernel_wake {
                        let _ = self.kernel.set_system_tick(kw);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        if select_running_thread(&self.kernel, self.next_core_cursor).is_some() {
                            continue;
                        }
                    }
                }
                let _ = self.ipc.gaps_mut().mark_last_causal();
                return Ok(
                    self.matched_report(StopReason::Deadlock { blocked_threads }, total_steps)
                );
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
                let ticks = self.clock.ticks_for(executed, &self.clock_config);
                let _ = self.kernel.advance_ticks(ticks);
                self.ipc
                    .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
            }
            if let Some(ts) = self.threads.get_mut(&next_handle) {
                ts.remaining_quantum = ts.remaining_quantum.saturating_sub(executed);
            }

            if let Some(stop_reason) = self.dispatch_verified_halt(halt, next_handle, *ctx)? {
                return Ok(self.matched_report(stop_reason, total_steps));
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

            if let Some(limit) = max_steps
                && total_steps >= limit
            {
                return Ok(VerifyOutcome::Matched(Box::new(build_run_report(
                    &self.kernel,
                    &self.ipc,
                    StopReason::StepLimitReached,
                    total_steps,
                ))));
            }
        }
    }
}

/// Runs a single authoritative `KernelState` + `IpcRouter` + `ServiceSet` driving two lock-step
/// CPUs (`ref_core` over `host_a` and `cand_core` over `host_b`, `single_step = true`).
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "binds both HostMemory instances, guest boot params, and dual-core factory explicitly"
)]
fn execute_verify_dual_cpu_on_hosts<'h, R, C>(
    host_a: &'h Arc<CliHostMemory>,
    host_b: &'h Arc<CliHostMemory>,
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    policies: &PolicySet,
    argv: Option<&str>,
    max_steps: impl Into<Option<u64>>,
    sd_fs: Box<dyn VirtualSdFs>,
    make_cores: impl FnOnce(PlatformFacts) -> Result<(R, C), String>,
) -> Result<(VerifyOutcome, CliGpuExecDiagnostics), String>
where
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
{
    execute_verify_dual_cpu_on_hosts_with_options(
        host_a,
        host_b,
        image,
        platform,
        dram_layout,
        policies,
        argv,
        max_steps,
        sd_fs,
        BootHostResources::default(),
        SingleCpuRuntimeOptions {
            vk_validation: cfg!(debug_assertions),
            gpu_adapter: None,
            resolution_scale: viberden_session::ResolutionScale::Native,
            pipeline_cache_path: None,
            failed_shader_dump_dir: None,
            control: None,
            session_log: None,
            selection: viberden_policy::LogSelection::off(),
            run_started: Instant::now(),
            live_input: None,
            trace_recorder: None,
        },
        make_cores,
    )
    .map(|(outcome, gpu_diag, _)| (outcome, gpu_diag))
}

#[cfg(any(test, feature = "dynarmic"))]
#[expect(
    clippy::too_many_arguments,
    reason = "binds both HostMemory instances, guest boot params, runtime options, and dual-core factory explicitly"
)]
fn execute_verify_dual_cpu_on_hosts_with_options<'h, R, C>(
    host_a: &'h Arc<CliHostMemory>,
    host_b: &'h Arc<CliHostMemory>,
    image: &GuestImage<'_>,
    platform: Platform,
    dram_layout: DramLayout,
    policies: &PolicySet,
    argv: Option<&str>,
    max_steps: impl Into<Option<u64>>,
    sd_fs: Box<dyn VirtualSdFs>,
    resources: BootHostResources<'_>,
    mut opts: SingleCpuRuntimeOptions<'_>,
    make_cores: impl FnOnce(PlatformFacts) -> Result<(R, C), String>,
) -> Result<(VerifyOutcome, CliGpuExecDiagnostics, ServiceDiagnostics), String>
where
    R: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
    C: CpuCore<HostCpuMemoryAdapter<'h, PublishedTranslator, DynamicGpuProducerLander>>,
{
    let mut publisher = MirroringPublisher::new(host_a.as_ref(), host_b.as_ref());
    let dram_bytes = host_a
        .device_memory()
        .len()
        .get()
        .min(host_b.device_memory().len().get());
    let mut booted = boot_guest_image_with_resources(
        image,
        platform,
        dram_layout,
        dram_bytes,
        argv,
        sd_fs,
        &mut publisher,
        resources,
    )?;
    let gpu_diag = attach_maxwell_gpu_backend_with_options(
        &booted.nvdrv_state,
        vec![Arc::clone(host_a), Arc::clone(host_b)],
        policies,
        opts.vk_validation,
        opts.gpu_adapter.clone(),
        opts.resolution_scale,
        opts.pipeline_cache_path.take(),
        opts.failed_shader_dump_dir.take(),
        opts.live_control(),
        opts.trace_recorder.clone(),
    )?;
    install_vi_present_hook(
        &booted.vi_state,
        &booted.nvdrv_state,
        host_a,
        &gpu_diag,
        &opts,
    );
    let platform_facts = booted.kernel.platform();
    let (ref_core, cand_core) = make_cores(platform_facts)?;
    let cpu_a = HostCpuMemoryAdapter::new(host_a.as_ref(), 0, 0, platform_facts.cntfrq_hz)
        .map_err(|err| format!("failed to open ref CpuEnv: {err}"))?;
    let cpu_b = HostCpuMemoryAdapter::new(host_b.as_ref(), 0, 0, platform_facts.cntfrq_hz)
        .map_err(|err| format!("failed to open cand CpuEnv: {err}"))?;
    let hle_a = host_a
        .open_producer_view(WriterId::HleService(0))
        .map_err(|err| format!("failed to open ref HLE guard: {err}"))?;
    let hle_b = host_b
        .open_producer_view(WriterId::HleService(0))
        .map_err(|err| format!("failed to open cand HLE guard: {err}"))?;

    // Drain boot-time writes so step 1 only compares writes produced by step 1.
    let _ = host_a
        .drain_write_log(|_| ControlFlow::Continue(()))
        .map_err(|err| format!("failed to drain host_a boot write log: {err}"))?;
    let _ = host_b
        .drain_write_log(|_| ControlFlow::Continue(()))
        .map_err(|err| format!("failed to drain host_b boot write log: {err}"))?;

    let mut threads = BTreeMap::new();
    threads.insert(
        booted.main_thread,
        ThreadExecState {
            ctx: booted.initial_context,
            tls_va: booted.tls_va,
            pending_writeback: PendingSvcWriteback::None,
            remaining_quantum: DEFAULT_QUANTUM_TICKS,
        },
    );
    let tls_allocator = TlsSlotAllocator::for_process(booted.tls_va, &mut booted.kernel);
    let mut session = VerifySession {
        host_a: host_a.as_ref(),
        host_b: host_b.as_ref(),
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
        tls_allocator,
        clock: viberden_hos::runner::StepClock::default(),
        clock_config: RunnerConfig::default().with_platform_clock(platform_facts),
        icache_scratch_a: Vec::new(),
        icache_scratch_b: Vec::new(),
        policy: ComparePolicy::x64_verify(),
    };
    let mut periodic = opts
        .session_log
        .as_ref()
        .filter(|_| opts.selection.is_enabled())
        .map(|_| PeriodicStatsState::new(opts.run_started, opts.selection));
    let hid_shmem_paddr = booted.hid_shmem_paddr;
    let hid_state = booted.service_set.hid_state();
    let outcome = run_verify_with_hid_sync(
        &mut session,
        max_steps.into(),
        hid_state.as_ref(),
        |buf| host_a.write_physical_bytes(hid_shmem_paddr, buf, WriterId::HleService(0)),
        |buf| host_b.write_physical_bytes(hid_shmem_paddr, buf, WriterId::HleService(0)),
        |progress| {
            if progress.total_steps.is_multiple_of(256)
                && let (Some(p), Some(log_arc)) = (periodic.as_mut(), opts.session_log.as_ref())
            {
                let _ = p.maybe_emit_at(Instant::now(), progress, &gpu_diag, log_arc);
            }
            if let Some((live, quit)) = opts.control {
                live.steps.store(progress.total_steps, Ordering::Relaxed);
                live.set_svc_breaks(progress.svc_breaks);
                quit.load(Ordering::Acquire)
            } else {
                false
            }
        },
    )?;
    match &outcome {
        VerifyOutcome::Matched(report) => log_run_stop(
            opts.session_log.as_ref(),
            &stop_reason_label(report.stop_reason),
            Some(report),
        ),
        VerifyOutcome::Diverged(_) => {
            log_run_stop(opts.session_log.as_ref(), "verify_diverged", None);
        }
    }
    if let Some((live, _)) = opts.control {
        match &outcome {
            VerifyOutcome::Matched(report) => {
                live.set_svc_breaks(u64::try_from(report.break_events.len()).unwrap_or(u64::MAX));
                if matches!(report.stop_reason, StopReason::MemoryFault { .. }) {
                    live.record_unmapped_fault();
                }
            }
            VerifyOutcome::Diverged(_) => {
                live.record_verify_mismatch();
            }
        }
    }
    let service_diag = booted.service_set.diagnostics_snapshot();
    detach_gpu_backend_from_nvdrv(&booted.nvdrv_state);
    Ok((
        outcome,
        snapshot_gpu_exec_diag_with_nvdrv(&gpu_diag, &booted.nvdrv_state),
        service_diag,
    ))
}

#[cfg(any(test, feature = "dynarmic"))]
fn run_with_dual_hosts<T, F>(dram_bytes: u64, f: F) -> Result<T, String>
where
    F: for<'h> FnOnce(&'h Arc<CliHostMemory>, &'h Arc<CliHostMemory>) -> Result<T, String>,
{
    let host_a = Arc::new(create_host_memory(dram_bytes)?);
    let host_b = match create_host_memory(dram_bytes) {
        Ok(h) => Arc::new(h),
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
            kernel.scheduler().is_paused(handle)
                || kernel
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

/// Resolved effective configuration for `viberden-cli run` combining CLI flags and
/// `VIBERDEN_POLICY` (`[B4]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedRunConfig {
    pub(crate) cpu: CpuBackend,
    pub(crate) platform: Platform,
    pub(crate) dram_layout: DramLayout,
    pub(crate) policies: PolicySet,
}

/// Formatted CLI output paired with its process exit status (`[D-W3-1]`).
#[derive(Debug)]
pub(crate) struct RunCommandOutput {
    pub(crate) text: String,
    pub(crate) exit_code: ExitCode,
}

const fn cpu_backend_to_policy_mode(cpu: CpuBackend) -> &'static str {
    match cpu {
        CpuBackend::Interp => "interp",
        CpuBackend::Dynarmic => "dynarmic-base",
        CpuBackend::VerifyBase => "verify-base",
    }
}

fn policy_mode_to_cpu_backend(mode: &str) -> Result<CpuBackend, String> {
    match mode {
        "interp" => Ok(CpuBackend::Interp),
        "dynarmic-base" => Ok(CpuBackend::Dynarmic),
        "verify-base" => Ok(CpuBackend::VerifyBase),
        other => Err(format!(
            "VIBERDEN_POLICY: cpu_backend={other} is not supported by Phase 1 `viberden-cli run` (supported: interp | dynarmic-base | verify-base)"
        )),
    }
}

const fn stop_reason_exit_code(reason: StopReason) -> ExitCode {
    match reason {
        StopReason::ProcessExited
        | StopReason::AllThreadsExited
        | StopReason::QuitRequested
        | StopReason::AppletExit => ExitCode::SUCCESS,
        StopReason::StepLimitReached
        | StopReason::GuestBreak(_)
        | StopReason::UnimplementedSvc { .. }
        | StopReason::Deadlock { .. }
        | StopReason::Breakpoint { .. }
        | StopReason::MemoryFault { .. }
        | StopReason::UndefinedInstruction { .. }
        | StopReason::UnsupportedInstruction { .. }
        | StopReason::InternalFault(_)
        | StopReason::Interrupted(_)
        | StopReason::GuestFatal { .. } => ExitCode::FAILURE,
    }
}

pub(crate) fn resolve_run_config(
    args: &RunArgs,
    env_result: Result<Option<String>, PolicyProblem>,
) -> Result<ResolvedRunConfig, String> {
    let raw = env_result.map_err(|p| format!("VIBERDEN_POLICY: {p}"))?;
    let env_res = PolicySet::resolve(&[], raw.as_deref());
    if let Some(problem) = env_res.problems.first() {
        return Err(format!("VIBERDEN_POLICY: {problem}"));
    }

    let env_cpu_sel = env_res.effective.selection(PolicyId::CpuBackend);
    let mut combined_overrides: Vec<String> = Vec::new();
    if let Some(existing) = raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        combined_overrides.push(existing.to_owned());
    }
    let cpu = if let Some(cli_cpu) = args.cpu {
        let cli_mode = cpu_backend_to_policy_mode(cli_cpu);
        if env_cpu_sel.origin == PolicyOrigin::EnvOrCli && env_cpu_sel.mode.name != cli_mode {
            return Err(format!(
                "conflicting CPU backend: `--cpu {}` conflicts with VIBERDEN_POLICY cpu_backend={}",
                cli_cpu.as_str(),
                env_cpu_sel.mode.name
            ));
        }
        if env_cpu_sel.origin != PolicyOrigin::EnvOrCli {
            combined_overrides.push(format!("cpu_backend={cli_mode}"));
        }
        cli_cpu
    } else {
        policy_mode_to_cpu_backend(env_cpu_sel.mode.name)?
    };
    if args.log.present_filter_explicit {
        let cli_filter = args.log.display.present_filter.to_string();
        let env_filter_sel = env_res.effective.selection(PolicyId::PresentFilter);
        if env_filter_sel.origin == PolicyOrigin::EnvOrCli
            && env_filter_sel.mode.name != cli_filter.as_str()
        {
            return Err(format!(
                "conflicting present filter: `--present-filter {cli_filter}` conflicts with VIBERDEN_POLICY present_filter={}",
                env_filter_sel.mode.name
            ));
        }
        if env_filter_sel.origin != PolicyOrigin::EnvOrCli {
            combined_overrides.push(format!("present_filter={cli_filter}"));
        }
    }
    let policies = if combined_overrides.is_empty() {
        env_res.effective
    } else {
        let joined = combined_overrides.join(",");
        let cli_res = PolicySet::resolve(&[], Some(&joined));
        if let Some(problem) = cli_res.problems.first() {
            return Err(format!("VIBERDEN_POLICY: {problem}"));
        }
        cli_res.effective
    };

    for &id in PolicyId::ALL {
        let selected = policies.mode_name(id);
        let default = id.spec().default_mode;
        let supported = match id {
            PolicyId::CpuBackend => {
                matches!(selected, "interp" | "dynarmic-base" | "verify-base")
            }
            PolicyId::PresentFilter => {
                if args.log.frame_tcp.is_some() {
                    matches!(
                        selected,
                        "bilinear" | "nearest" | "bicubic" | "lanczos" | "scaleforce" | "fsr1"
                    )
                } else {
                    selected == default
                }
            }
            PolicyId::MemoryLayout | PolicyId::DepthD24EarlyZ | PolicyId::GpuResidency => true,
            _ => selected == default,
        };
        if !supported {
            return Err(format!(
                "VIBERDEN_POLICY: {}={} is not supported by Phase 1 `viberden-cli run` (default `{}`)",
                id.spec().name,
                selected,
                default,
            ));
        }
    }

    #[cfg(not(feature = "dynarmic"))]
    if matches!(cpu, CpuBackend::Dynarmic | CpuBackend::VerifyBase) {
        return Err(format!(
            "`--cpu {}` requires building `viberden-cli` with the `dynarmic` feature enabled",
            cpu.as_str()
        ));
    }

    // `None` (auto) boots as Switch 1 until `apply_program_platform` reads the program's NPDM.
    let platform = args.platform.unwrap_or(Platform::Switch1);
    let dram_layout = dram_layout_for_platform(platform, &policies)?;

    Ok(ResolvedRunConfig {
        cpu,
        platform,
        dram_layout,
        policies,
    })
}

/// Guest DRAM layout for `platform` under the `memory_layout` policy.
/// `--dump-shaders` dumps every translated shader (and failures) into its dir; otherwise
/// `--dump-failed-shaders` dumps failures only.
fn shader_dump_target(log: &crate::args::RunLogArgs) -> Option<viberden_gpu_vk::ShaderDumpTarget> {
    log.dump_shaders
        .clone()
        .map(|dir| viberden_gpu_vk::ShaderDumpTarget { dir, all: true })
        .or_else(|| {
            log.dump_failed_shaders
                .clone()
                .map(|dir| viberden_gpu_vk::ShaderDumpTarget { dir, all: false })
        })
}

fn dram_layout_for_platform(
    platform: Platform,
    policies: &PolicySet,
) -> Result<DramLayout, String> {
    let facts = PlatformFacts::for_platform(platform);
    let mem_mode = policies.memory_layout_mode();
    let dram_layout = match mem_mode {
        MemoryLayoutMode::Auto => facts.default_dram_layout,
        MemoryLayoutMode::Gb4 => DramLayout::Gb4,
        MemoryLayoutMode::Gb6 => DramLayout::Gb6,
        MemoryLayoutMode::Gb8 => DramLayout::Gb8,
        MemoryLayoutMode::Gb12 => DramLayout::Gb12,
    };
    if facts.application_memory_bytes(dram_layout).is_none() {
        return Err(format!(
            "memory_layout={mem_mode} is incompatible with platform {}",
            platform_str(platform)
        ));
    }
    Ok(dram_layout)
}

/// Platform a program's `main.npdm` asks for: the Switch 2 extended `ACID` prefix means
/// Switch 2, anything else Switch 1.
fn platform_from_npdm(npdm_bytes: &[u8]) -> Result<Platform, String> {
    let npdm = viberden_hos::loader::NpdmMetadata::parse(npdm_bytes)
        .map_err(|err| format!("failed to parse main.npdm: {err}"))?;
    Ok(match npdm.acid.layout {
        viberden_hos::loader::AcidLayout::Switch2Extended => Platform::Switch2,
        viberden_hos::loader::AcidLayout::Switch1 => Platform::Switch1,
    })
}

/// Applies `--platform auto` once the program is known: with no explicit platform the program's
/// NPDM decides, and the DRAM size follows the new platform unless a test overrides it.
fn apply_program_platform(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    npdm_bytes: &[u8],
    dram_override: Option<u64>,
) -> Result<(ResolvedRunConfig, u64), String> {
    let mut out = resolved.clone();
    if args.platform.is_none() {
        let detected = platform_from_npdm(npdm_bytes)?;
        if detected != out.platform {
            out.platform = detected;
            out.dram_layout = dram_layout_for_platform(detected, &out.policies)?;
        }
    }
    let dram =
        dram_override.unwrap_or_else(|| resolve_target_dram_bytes(&args.target, out.dram_layout));
    Ok((out, dram))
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

fn read_bounded_regular_file(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path).map_err(|err| {
        format!(
            "failed to inspect ExeFS {label} `{}`: {err}",
            path.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "ExeFS {label} `{}` must not be a symlink",
            path.display()
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "ExeFS {label} `{}` is not a regular file",
            path.display()
        ));
    }
    let file = File::open(path)
        .map_err(|err| format!("failed to open ExeFS {label} `{}`: {err}", path.display()))?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| format!("failed to read ExeFS {label} `{}`: {err}", path.display()))?;
    if u64::try_from(buf.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(format!(
            "ExeFS {label} `{}` exceeds maximum supported size of {max_bytes} bytes",
            path.display()
        ));
    }
    Ok(buf)
}

fn read_exefs_dir(exefs_dir: &Path) -> Result<(Vec<u8>, Vec<ExefsModuleInput>), String> {
    let root_meta = fs::symlink_metadata(exefs_dir)
        .map_err(|err| format!("invalid `--exefs-dir` `{}`: {err}", exefs_dir.display()))?;
    if root_meta.file_type().is_symlink() {
        return Err(format!(
            "invalid `--exefs-dir` `{}`: symlink directories are not allowed",
            exefs_dir.display()
        ));
    }
    if !root_meta.file_type().is_dir() {
        return Err(format!(
            "invalid `--exefs-dir` `{}`: path is not a directory",
            exefs_dir.display()
        ));
    }

    let mut present_names = BTreeSet::new();
    let entries = fs::read_dir(exefs_dir).map_err(|err| {
        format!(
            "failed to read `--exefs-dir` `{}`: {err}",
            exefs_dir.display()
        )
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|err| {
            format!(
                "failed to enumerate `--exefs-dir` `{}`: {err}",
                exefs_dir.display()
            )
        })?;
        if let Some(name) = entry.file_name().to_str() {
            let _ = present_names.insert(name.to_owned());
        }
    }

    let npdm_bytes = read_bounded_regular_file(
        &exefs_dir.join("main.npdm"),
        MAX_NPDM_FILE_BYTES,
        "main.npdm",
    )?;
    let mut modules = Vec::new();
    let mut total_bytes = 0_u64;
    let mut has_main = false;
    for &name in &EXEFS_NSO_LOAD_ORDER {
        if !present_names.contains(name) {
            continue;
        }
        let candidate = exefs_dir.join(name);
        let bytes = read_bounded_regular_file(&candidate, MAX_EXEFS_MODULE_BYTES, name)?;
        let len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        total_bytes = total_bytes
            .checked_add(len_u64)
            .filter(|&sum| sum <= MAX_EXEFS_TOTAL_BYTES)
            .ok_or_else(|| {
                format!(
                    "ExeFS `{}` exceeds maximum cumulative module size of {MAX_EXEFS_TOTAL_BYTES} bytes",
                    exefs_dir.display()
                )
            })?;
        if name == "main" {
            has_main = true;
        }
        modules.push(ExefsModuleInput {
            name: String::from(name),
            bytes,
        });
    }
    if !has_main {
        return Err(format!(
            "ExeFS directory `{}` is missing required `main` NSO",
            exefs_dir.display()
        ));
    }
    Ok((npdm_bytes, modules))
}

const fn platform_str(platform: Platform) -> &'static str {
    match platform {
        Platform::Switch1 => "switch1",
        Platform::Switch2 => "switch2",
    }
}

fn format_result_code_short(word: u32) -> String {
    let rc = ResultCode::from_raw(word);
    format!("{}-{}", rc.module(), rc.description())
}

fn stop_reason_label(reason: StopReason) -> String {
    match reason {
        StopReason::ProcessExited => String::from("process_exited"),
        StopReason::AllThreadsExited => String::from("all_threads_exited"),
        StopReason::StepLimitReached => String::from("step_limit_reached"),
        StopReason::QuitRequested => String::from("quit_requested"),
        StopReason::GuestBreak(ev) => match ev.payload_u32 {
            Some(word) => format!(
                "guest_break(reason=0x{:x},addr=0x{:x},size=0x{:x},payload_u32=0x{:08x},result_code={})",
                ev.reason,
                ev.address,
                ev.size,
                word,
                format_result_code_short(word)
            ),
            None => format!(
                "guest_break(reason=0x{:x},addr=0x{:x},size=0x{:x})",
                ev.reason, ev.address, ev.size
            ),
        },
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
        StopReason::GuestFatal {
            error_code,
            policy,
            pc,
        } => format!(
            "guest_fatal(error_code={},policy={policy},pc=0x{pc:x})",
            format_result_code_short(error_code)
        ),
        StopReason::AppletExit => String::from("applet_exit"),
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

const fn resolved_uses_fastmem(resolved: &ResolvedRunConfig) -> bool {
    cfg!(feature = "dynarmic") && matches!(resolved.cpu, CpuBackend::Dynarmic)
}

const fn fastmem_label(enabled: bool) -> &'static str {
    if enabled { "on" } else { "off" }
}

#[cfg(any(test, feature = "dynarmic"))]
fn format_divergence_error(
    resolved: &ResolvedRunConfig,
    sd_display: &str,
    div: &VerifyDivergence,
) -> String {
    let mut out = String::new();
    let _ = write!(out, "{}", format_build_info_line());
    let _ = writeln!(
        out,
        "session: platform={} cpu_backend={} fastmem={} sd_dir={}",
        platform_str(resolved.platform),
        resolved.cpu.as_str(),
        fastmem_label(resolved_uses_fastmem(resolved)),
        sd_display
    );
    let _ = writeln!(out, "{}", resolved.policies.format_effective_log());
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
    resolved: &ResolvedRunConfig,
    sd_display: &str,
    report: &RunReport,
    verify_ok: bool,
    gpu_exec_diag: Option<&CliGpuExecDiagnostics>,
    romfs_diag: Option<&CliRomFsDiagnostics>,
) -> String {
    let mut out = String::new();
    let _ = write!(out, "{}", format_build_info_line());
    let _ = writeln!(
        out,
        "session: platform={} cpu_backend={} fastmem={} sd_dir={}",
        platform_str(resolved.platform),
        resolved.cpu.as_str(),
        fastmem_label(resolved_uses_fastmem(resolved)),
        sd_display
    );
    let _ = writeln!(out, "{}", resolved.policies.format_effective_log());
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
        match ev.payload_u32 {
            Some(word) => {
                let _ = writeln!(
                    out,
                    "break[{idx}]: reason=0x{:x} addr=0x{:x} size=0x{:x} payload_u32=0x{:08x} result_code={}",
                    ev.reason,
                    ev.address,
                    ev.size,
                    word,
                    format_result_code_short(word)
                );
            }
            None => {
                let _ = writeln!(
                    out,
                    "break[{idx}]: reason=0x{:x} addr=0x{:x} size=0x{:x}",
                    ev.reason, ev.address, ev.size
                );
            }
        }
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
    append_text_gpu_exec_diag(&mut out, report, gpu_exec_diag);
    if let Some(romfs) = romfs_diag {
        let _ = writeln!(
            out,
            "romfs_diag: romfs_io_errors={} romfs_open_files={} romfs_evictions={}",
            romfs.io_errors, romfs.open_files, romfs.evictions
        );
        if romfs.io_errors > 0
            && let Some(ref err) = romfs.last_io_error
        {
            let _ = writeln!(out, "romfs_last_io_error: {err}");
        }
    }
    out
}

fn append_text_gpu_exec_diag(
    out: &mut String,
    report: &RunReport,
    gpu_exec_diag: Option<&CliGpuExecDiagnostics>,
) {
    match gpu_exec_diag {
        Some(diag) => {
            let _ = writeln!(
                out,
                "gpu_diag: vi_mode={HEADLESS_BUFFER_QUEUE_MODE} vi_queued_frames={} vi_displayed_frames={} nvdrv_gpfifo_submits_rejected={} nvdrv_gpfifo_entries_rejected={} vk_validation={} submits_ok={} clears_3d={} draws_3d={} blits_2d={} blits_2d_cpu_fallback={} dma_ops={} i2m_uploads={} compute_dispatches={} pipelines_evicted={} pipeline_cache_loaded={} pipeline_cache_rebuilt={} pipeline_cache_saved={} pipeline_cache_save_errors={} shader_watchdog_reports={} failed_shader_dump_errors={} ssbo_probed_bytes={} ssbo_alias_rejects={} null_texture_bindings={} zero_cbuf_bindings={} oob_vertex_index_draws={} volatile_promotions={} epoch_fast_hits={} epoch_fallback_hits={} texture_verify_mismatches={} resident_rt_hits={} resident_rt_misses={} resident_rt_landings={} resident_rt_as_tex_hits={} resident_rt_feedback_copies={} resident_2d_blits={} rt_verify_mismatches={} rt_verify_skipped={} nvdec_submits={} nvdec_errors={} vic_submits={} vic_errors={} exec_errors_overflow={}",
                report.gpu_counters.vi_queued_frames,
                report.gpu_counters.vi_displayed_frames,
                report.gpu_counters.nvdrv_gpfifo_submits_rejected,
                report.gpu_counters.nvdrv_gpfifo_entries_rejected,
                diag.vk_validation,
                diag.submits_ok,
                diag.clears_3d,
                diag.draws_3d,
                diag.blits_2d,
                diag.blits_2d_cpu_fallback,
                diag.dma_ops,
                diag.i2m_uploads,
                diag.compute_dispatches,
                diag.pipelines_evicted,
                diag.pipeline_cache_loaded,
                diag.pipeline_cache_rebuilt,
                diag.pipeline_cache_saved,
                diag.pipeline_cache_save_errors,
                diag.shader_watchdog_reports,
                diag.failed_shader_dump_errors,
                diag.ssbo_probed_bytes,
                diag.ssbo_alias_rejects,
                diag.null_texture_bindings,
                diag.zero_cbuf_bindings,
                diag.oob_vertex_index_draws,
                diag.volatile_promotions,
                diag.epoch_fast_hits,
                diag.epoch_fallback_hits,
                diag.texture_verify_mismatches,
                diag.resident_rt_hits,
                diag.resident_rt_misses,
                diag.resident_rt_landings,
                diag.resident_rt_as_tex_hits,
                diag.resident_rt_feedback_copies,
                diag.resident_2d_blits,
                diag.rt_verify_mismatches,
                diag.rt_verify_skipped,
                diag.nvdec_submits,
                diag.nvdec_errors,
                diag.vic_submits,
                diag.vic_errors,
                diag.exec_errors_overflow
            );
            if diag.shader_watchdog_reports > 0
                && let Some(ref last) = diag.last_shader_watchdog
            {
                let _ = writeln!(out, "last_shader_watchdog: {last}");
            }
            if diag.failed_shader_dump_errors > 0
                && let Some(ref last) = diag.last_failed_shader_dump_error
            {
                let _ = writeln!(out, "last_failed_shader_dump_error: {last}");
            }
            if diag.pipeline_cache_save_errors > 0
                && let Some(ref last) = diag.last_pipeline_cache_save_error
            {
                let _ = writeln!(out, "last_pipeline_cache_save_error: {last}");
            }
            for (detail, count) in diag.exec_errors_in_order() {
                let _ = writeln!(out, "gpu_exec_error: count={count} detail={detail}");
            }
        }
        None => {
            let _ = writeln!(
                out,
                "gpu_diag: vi_mode={HEADLESS_BUFFER_QUEUE_MODE} vi_queued_frames={} vi_displayed_frames={} nvdrv_gpfifo_submits_rejected={} nvdrv_gpfifo_entries_rejected={}",
                report.gpu_counters.vi_queued_frames,
                report.gpu_counters.vi_displayed_frames,
                report.gpu_counters.nvdrv_gpfifo_submits_rejected,
                report.gpu_counters.nvdrv_gpfifo_entries_rejected
            );
        }
    }
}

fn format_run_report_json(
    resolved: &ResolvedRunConfig,
    sd_display: &str,
    report: &RunReport,
    verify_ok: bool,
    gpu_exec_diag: Option<&CliGpuExecDiagnostics>,
    romfs_diag: Option<&CliRomFsDiagnostics>,
    extra: JsonReportExtra<'_>,
) -> String {
    let mut out = String::new();
    let build_line = format_build_info_line();
    let build_trimmed = build_line.trim_end_matches(['\r', '\n']);
    let policy_line = resolved.policies.format_effective_log();
    let _ = write!(
        out,
        "{{\"build_info\":\"{}\",\"platform\":\"{}\",\"cpu_backend\":\"{}\",\"fastmem\":{},\"effective_policies\":\"{}\",\"sd_dir\":\"{}\",\"stop_reason\":\"{}\",\"total_steps\":{},\"total_ticks\":{},\"svc_histogram\":{{",
        json_escape(build_trimmed),
        platform_str(resolved.platform),
        resolved.cpu.as_str(),
        resolved_uses_fastmem(resolved),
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
        match ev.payload_u32 {
            Some(word) => {
                let _ = write!(
                    out,
                    "{{\"reason\":{},\"address\":{},\"size\":{},\"payload_u32\":{},\"result_code\":\"{}\"}}",
                    ev.reason,
                    ev.address,
                    ev.size,
                    word,
                    format_result_code_short(word)
                );
            }
            None => {
                let _ = write!(
                    out,
                    "{{\"reason\":{},\"address\":{},\"size\":{}}}",
                    ev.reason, ev.address, ev.size
                );
            }
        }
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
    let _ = write!(
        out,
        ",\"gpu_diag\":{{\"vi_mode\":\"{HEADLESS_BUFFER_QUEUE_MODE}\",\"vi_queued_frames\":{},\"vi_displayed_frames\":{},\"nvdrv_gpfifo_submits_rejected\":{},\"nvdrv_gpfifo_entries_rejected\":{}",
        report.gpu_counters.vi_queued_frames,
        report.gpu_counters.vi_displayed_frames,
        report.gpu_counters.nvdrv_gpfifo_submits_rejected,
        report.gpu_counters.nvdrv_gpfifo_entries_rejected
    );
    if let Some(diag) = gpu_exec_diag {
        append_json_gpu_exec_diag(&mut out, diag);
    }
    out.push('}');
    if let Some(romfs) = romfs_diag {
        let _ = write!(
            out,
            ",\"romfs_diag\":{{\"romfs_io_errors\":{},\"romfs_open_files\":{},\"romfs_evictions\":{}",
            romfs.io_errors, romfs.open_files, romfs.evictions
        );
        if romfs.io_errors > 0
            && let Some(ref err) = romfs.last_io_error
        {
            let _ = write!(out, ",\"romfs_last_io_error\":\"{}\"", json_escape(err));
        }
        out.push('}');
    }
    if verify_ok {
        append_json_verify_section(&mut out, report.total_steps);
    }
    let _ = write!(
        out,
        ",\"pl_shared_font\":\"{}\"",
        json_escape(extra.pl_shared_font)
    );
    if let Some(upd_tid) = extra.update_title_id {
        let _ = write!(out, ",\"update_title_id\":\"0x{upd_tid:016X}\"");
    }
    if let Some(mod_rep) = extra.mod_report {
        let _ = write!(
            out,
            ",\"mods\":{{\"mods_loaded\":{},\"romfs_files_overlaid\":{},\"exefs_files_replaced\":{},\"binary_patches_applied\":{}}}",
            mod_rep.mods_loaded,
            mod_rep.romfs_files_overlaid,
            mod_rep.exefs_files_replaced,
            mod_rep.binary_patches_applied
        );
    }
    out.push_str("}\n");
    out
}

fn append_json_gpu_exec_diag(out: &mut String, diag: &CliGpuExecDiagnostics) {
    let _ = write!(
        out,
        ",\"vk_validation\":{},\"submits_ok\":{},\"clears_3d\":{},\"draws_3d\":{},\"blits_2d\":{},\"blits_2d_cpu_fallback\":{},\"dma_ops\":{},\"i2m_uploads\":{},\"compute_dispatches\":{},\"pipelines_evicted\":{},\"pipeline_cache_loaded\":{},\"pipeline_cache_rebuilt\":{},\"pipeline_cache_saved\":{},\"pipeline_cache_save_errors\":{},\"shader_watchdog_reports\":{},\"failed_shader_dump_errors\":{},\"ssbo_probed_bytes\":{},\"ssbo_alias_rejects\":{},\"null_texture_bindings\":{},\"zero_cbuf_bindings\":{},\"oob_vertex_index_draws\":{},\"volatile_promotions\":{},\"epoch_fast_hits\":{},\"epoch_fallback_hits\":{},\"texture_verify_mismatches\":{},\"resident_rt_hits\":{},\"resident_rt_misses\":{},\"resident_rt_landings\":{},\"resident_rt_as_tex_hits\":{},\"resident_rt_feedback_copies\":{},\"resident_2d_blits\":{},\"rt_verify_mismatches\":{},\"rt_verify_skipped\":{},\"nvdec_submits\":{},\"nvdec_errors\":{},\"vic_submits\":{},\"vic_errors\":{}",
        diag.vk_validation,
        diag.submits_ok,
        diag.clears_3d,
        diag.draws_3d,
        diag.blits_2d,
        diag.blits_2d_cpu_fallback,
        diag.dma_ops,
        diag.i2m_uploads,
        diag.compute_dispatches,
        diag.pipelines_evicted,
        diag.pipeline_cache_loaded,
        diag.pipeline_cache_rebuilt,
        diag.pipeline_cache_saved,
        diag.pipeline_cache_save_errors,
        diag.shader_watchdog_reports,
        diag.failed_shader_dump_errors,
        diag.ssbo_probed_bytes,
        diag.ssbo_alias_rejects,
        diag.null_texture_bindings,
        diag.zero_cbuf_bindings,
        diag.oob_vertex_index_draws,
        diag.volatile_promotions,
        diag.epoch_fast_hits,
        diag.epoch_fallback_hits,
        diag.texture_verify_mismatches,
        diag.resident_rt_hits,
        diag.resident_rt_misses,
        diag.resident_rt_landings,
        diag.resident_rt_as_tex_hits,
        diag.resident_rt_feedback_copies,
        diag.resident_2d_blits,
        diag.rt_verify_mismatches,
        diag.rt_verify_skipped,
        diag.nvdec_submits,
        diag.nvdec_errors,
        diag.vic_submits,
        diag.vic_errors
    );
    if diag.shader_watchdog_reports > 0
        && let Some(ref last) = diag.last_shader_watchdog
    {
        let _ = write!(out, ",\"last_shader_watchdog\":\"{}\"", json_escape(last));
    }
    if diag.failed_shader_dump_errors > 0
        && let Some(ref last) = diag.last_failed_shader_dump_error
    {
        let _ = write!(
            out,
            ",\"last_failed_shader_dump_error\":\"{}\"",
            json_escape(last)
        );
    }
    if diag.pipeline_cache_save_errors > 0
        && let Some(ref last) = diag.last_pipeline_cache_save_error
    {
        let _ = write!(
            out,
            ",\"last_pipeline_cache_save_error\":\"{}\"",
            json_escape(last)
        );
    }
    let _ = write!(
        out,
        ",\"exec_errors_overflow\":{},\"exec_errors\":[",
        diag.exec_errors_overflow
    );
    for (idx, (detail, count)) in diag.exec_errors_in_order().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"detail\":\"{}\",\"count\":{count}}}",
            json_escape(detail)
        );
    }
    out.push(']');
}

fn append_json_verify_section(out: &mut String, compared_steps: u64) {
    let _ = write!(
        out,
        ",\"verify\":{{\"status\":\"ok\",\"compared_steps\":{compared_steps},\"not_compared\":["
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

/// Streaming `VirtualStorage` backed by an encrypted/plaintext NCA `RomFS` section inside a host
/// `.nsp` file (zero multi-GB RAM load).
struct NspRomFsStorage {
    size: u64,
    reader: Mutex<viberden_hos::container::NcaSectionReader<File>>,
}

impl VirtualStorage for NspRomFsStorage {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
        let len_u64 = u64::try_from(dst.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let end = offset
            .checked_add(len_u64)
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        if end > self.size {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        if dst.is_empty() {
            return Ok(());
        }
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| ResultCode::KERNEL_INVALID_STATE)?;
        let _ = reader
            .seek(SeekFrom::Start(offset))
            .map_err(|_| ResultCode::KERNEL_INVALID_STATE)?;
        reader
            .read_exact(dst)
            .map_err(|_| ResultCode::KERNEL_INVALID_STATE)
    }
}

fn validate_headless_run_options(args: &RunArgs) -> Result<(), String> {
    if args.log.nand_dir.is_some() {
        return Err(String::from(
            "`--nand-dir` is not yet wired to `bis_nand_mount` in headless CLI execution",
        ));
    }
    let display = &args.log.display;
    if display.resolution_scale != viberden_session::ResolutionScale::Native {
        return Err(format!(
            "`--resolution-scale {}` requires scaled raw RT transfers in Maxwell3dVkSession (only 1x is currently supported in CLI)",
            display.resolution_scale
        ));
    }
    let has_frame_stream = args.log.frame_tcp.is_some();
    if !has_frame_stream {
        if display.present_filter != viberden_policy::PresentFilterMode::Bilinear {
            return Err(format!(
                "`--present-filter {}` is not yet wired to `present_pipeline` in headless CLI execution",
                display.present_filter
            ));
        }
        if display.present_aa != viberden_session::PresentAaMode::None {
            return Err(format!(
                "`--present-aa {}` is not yet wired to `present_pipeline` in headless CLI execution",
                display.present_aa
            ));
        }
        if args.log.fsr_sharpness_explicit
            || display.fsr_sharpness_percent != viberden_session::DEFAULT_FSR_SHARPNESS_PERCENT
        {
            return Err(String::from(
                "`--fsr-sharpness` is not yet wired to `present_pipeline` in headless CLI execution",
            ));
        }
        if display.aspect_ratio != viberden_session::AspectRatioMode::Default16x9 {
            return Err(format!(
                "`--aspect-ratio {}` is not yet wired to `present_pipeline` in headless CLI execution",
                display.aspect_ratio
            ));
        }
    }
    if display.vsync != viberden_session::VSyncMode::Fifo {
        return Err(format!(
            "`--vsync {}` is not yet wired to `present_pipeline` in headless CLI execution",
            display.vsync
        ));
    }
    if args.log.speed_limit_explicit || display.speed_limiter.limit_percent != 100 {
        return Err(String::from(
            "`--speed-limit` is not yet wired to `frame_pacer` in headless CLI execution",
        ));
    }
    if args.log.locale.time_zone != "Auto" {
        return Err(format!(
            "`--timezone {}` is not yet wired to `time_service` in headless CLI execution",
            args.log.locale.time_zone
        ));
    }
    if let Some(gpu_filter) = args.log.gpu.as_deref() {
        let ctx = viberden_gpu_vk::VkHeadlessContext::new(&viberden_gpu_vk::VkHeadlessConfig {
            require_validation: false,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: Some(gpu_filter.to_owned()),
        })
        .map_err(|err| format!("`--gpu {gpu_filter}` adapter selection failed: {err}"))?;
        let _ = ctx.finish();
    }
    Ok(())
}

const fn resolve_target_dram_bytes(target: &RunTarget, dram_layout: DramLayout) -> u64 {
    match target {
        RunTarget::Nsp { .. }
        | RunTarget::Xci { .. }
        | RunTarget::Exefs { .. }
        | RunTarget::Nup(_) => dram_layout.total_bytes().get(),
        RunTarget::Nro(_) => DEFAULT_CLI_DRAM_BYTES,
    }
}

/// Executes `viberden-cli run (<file.nro> | <file.nsp> [--keys <prod.keys>] | --exefs-dir <dir> [--romfs-dir <dir>]) ...`
/// and returns the formatted text or `--json` report paired with its exit status.
pub(crate) fn run_nro(
    args: &RunArgs,
    env_policy: Result<Option<String>, PolicyProblem>,
) -> Result<RunCommandOutput, String> {
    run_nro_with_dram_override(args, env_policy, None)
}

/// Same as [`run_nro`], with an optional explicit guest DRAM byte override (used by synthetic
/// tests that run in parallel without committing 4 GiB per test).
pub(crate) fn run_nro_with_dram_override(
    args: &RunArgs,
    env_policy: Result<Option<String>, PolicyProblem>,
    dram_override: Option<u64>,
) -> Result<RunCommandOutput, String> {
    validate_headless_run_options(args)?;
    let resolved = resolve_run_config(args, env_policy)?;
    let effective_dram = dram_override
        .unwrap_or_else(|| resolve_target_dram_bytes(&args.target, resolved.dram_layout));

    let (sd_fs, sd_display): (Box<dyn VirtualSdFs>, String) = match args.sd_dir.as_deref() {
        Some(dir) => {
            let host_sd = HostSdFs::new(dir).map_err(|err| format!("invalid `--sd-dir`: {err}"))?;
            let display = host_sd.root().display().to_string();
            (Box::new(host_sd), display)
        }
        None => (Box::new(MemorySdFs::new()), String::from("<memory>")),
    };

    match &args.target {
        RunTarget::Nro(nro_path) => {
            let raw_nro = read_bounded_nro(nro_path)?;
            run_guest_image(
                args,
                &resolved,
                &GuestImage::Nro(&raw_nro),
                None,
                sd_fs,
                &sd_display,
                effective_dram,
            )
        }
        RunTarget::Nsp { .. } | RunTarget::Xci { .. } => {
            run_container_target(args, &resolved, sd_fs, &sd_display, dram_override)
        }
        RunTarget::Nup(nup_path) => {
            run_nup_target(args, &resolved, nup_path, sd_fs, &sd_display, dram_override)
        }
        RunTarget::Exefs {
            exefs_dir,
            romfs_dir,
        } => {
            let (npdm_bytes, modules) = read_exefs_dir(exefs_dir)?;
            let mut exefs = viberden_hos::container::ExefsExtracted {
                npdm_bytes,
                modules,
            };
            let host_romfs: Option<Arc<HostDirRomFsStorage>> = match romfs_dir.as_deref() {
                Some(dir) => {
                    let storage = HostDirRomFsStorage::open(dir)
                        .map_err(|err| format!("invalid `--romfs-dir`: {err}"))?;
                    Some(Arc::new(storage))
                }
                None => None,
            };
            let mut romfs_layers: Vec<Arc<dyn VirtualStorage>> = Vec::new();
            if let Some(s) = host_romfs.as_ref() {
                romfs_layers.push(Arc::clone(s) as Arc<dyn VirtualStorage>);
            }
            let mod_report = if let Some(mod_dir) = args.log.mod_dir.as_deref() {
                let npdm = viberden_hos::loader::NpdmMetadata::parse(&exefs.npdm_bytes)
                    .map_err(|err| format!("failed to parse main.npdm for --mod-dir: {err}"))?;
                Some(crate::mods::apply_title_mods_with(
                    mod_dir,
                    npdm.aci.title_id,
                    &args.log.disabled_mods,
                    &mut exefs,
                    &mut romfs_layers,
                )?)
            } else {
                None
            };
            let romfs_storage = finalize_romfs_layers(romfs_layers)?;
            let (resolved, effective_dram) =
                apply_program_platform(args, &resolved, &exefs.npdm_bytes, dram_override)?;
            run_guest_image_with_meta(
                args,
                &resolved,
                &GuestImage::Exefs {
                    npdm_bytes: &exefs.npdm_bytes,
                    modules: &exefs.modules,
                    romfs_storage,
                },
                host_romfs.as_deref(),
                sd_fs,
                &sd_display,
                RunSessionMeta {
                    dram_bytes: effective_dram,
                    update_title_id: None,
                    mod_report,
                },
            )
        }
    }
}

fn is_xci_container_file(path: &Path) -> bool {
    let probe_magic = File::open(path).map(|mut f| {
        let mut head = [0u8; 4];
        if f.read_exact(&mut head).is_ok()
            && (head == viberden_hos::container::PFS0_MAGIC || head == *b"META" || head == *b"NSO0")
        {
            return Some(false);
        }
        for off in [
            viberden_hos::container::XCI_MAGIC_OFFSET as u64,
            viberden_hos::container::XCI_KEY_AREA_MAGIC_OFFSET as u64,
        ] {
            if f.seek(SeekFrom::Start(off)).is_ok() {
                let mut magic = [0u8; 4];
                if f.read_exact(&mut magic).is_ok() && magic == viberden_hos::container::XCI_MAGIC {
                    return Some(true);
                }
            }
        }
        None
    });
    match probe_magic {
        Ok(Some(is_xci)) => is_xci,
        _ => path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("xci")),
    }
}

fn open_container_romfs_storage(
    container_path: &Path,
    region: &viberden_hos::container::NcaRomFsRegion,
    nca_offset: u64,
) -> Result<Arc<dyn VirtualStorage>, String> {
    let romfs_file = File::open(container_path).map_err(|err| {
        format!(
            "failed to open `{}` for RomFS streaming: {err}",
            container_path.display()
        )
    })?;
    let reader = region.open_reader(romfs_file, nca_offset).map_err(|err| {
        format!(
            "failed to open RomFS stream in `{}`: {err}",
            container_path.display()
        )
    })?;
    Ok(Arc::new(NspRomFsStorage {
        size: region.size,
        reader: Mutex::new(reader),
    }))
}

fn extract_container_program_and_romfs(
    path: &Path,
    is_xci: bool,
    keys: &viberden_hos::container::KeySet,
) -> Result<
    (
        viberden_hos::container::ExtractedNspProgram,
        Option<Arc<dyn VirtualStorage>>,
    ),
    String,
> {
    let kind = if is_xci { ".xci" } else { ".nsp" };
    let file = File::open(path)
        .map_err(|err| format!("failed to open `{kind}` `{}`: {err}", path.display()))?;
    let extracted = if is_xci {
        viberden_hos::container::XciProgramExtractor::extract(file, keys)
    } else {
        viberden_hos::container::NspProgramExtractor::extract(file, keys)
    }
    .map_err(|err| format!("failed to extract `{kind}` `{}`: {err}", path.display()))?;
    let romfs_storage = match &extracted.romfs_region {
        Some(region) => Some(open_container_romfs_storage(
            path,
            region,
            extracted.program_nca_offset,
        )?),
        None => None,
    };
    Ok((extracted, romfs_storage))
}

fn open_container_section_storage(
    container_path: &Path,
    region: &viberden_hos::container::NcaRomFsRegion,
    nca_offset: u64,
) -> Result<Arc<dyn VirtualStorage>, String> {
    let section_file = File::open(container_path).map_err(|err| {
        format!(
            "failed to open `{}` for BKTR base section: {err}",
            container_path.display()
        )
    })?;
    let reader = region
        .open_section_reader(section_file, nca_offset)
        .map_err(|err| {
            format!(
                "failed to open base NCA section stream in `{}`: {err}",
                container_path.display()
            )
        })?;
    Ok(Arc::new(NspRomFsStorage {
        size: region.section_size,
        reader: Mutex::new(reader),
    }))
}

fn finalize_romfs_layers(
    mut romfs_layers: Vec<Arc<dyn VirtualStorage>>,
) -> Result<Option<Arc<dyn VirtualStorage>>, String> {
    match romfs_layers.len() {
        0 => Ok(None),
        1 => Ok(romfs_layers.pop()),
        _ => {
            let overlaid = viberden_hos::services::OverlayRomFsStorage::new(romfs_layers)
                .map_err(|err| format!("failed to build RomFS overlay: {err}"))?;
            Ok(Some(Arc::new(overlaid)))
        }
    }
}

struct ContainerOverlayInput<'a> {
    base_title_id: u64,
    base_container_path: &'a Path,
    base_romfs_meta: Option<(u64, viberden_hos::container::NcaRomFsRegion)>,
    update_path: Option<&'a Path>,
    dlc_path: Option<&'a Path>,
    mod_dir: Option<&'a Path>,
    disabled_mods: &'a [String],
    dram_bytes: u64,
}

struct ContainerOverlayOutput {
    exefs: viberden_hos::container::ExefsExtracted,
    romfs: Option<Arc<dyn VirtualStorage>>,
    meta: RunSessionMeta,
}

fn apply_update_and_dlc_overlays(
    input: &ContainerOverlayInput<'_>,
    mut exefs: viberden_hos::container::ExefsExtracted,
    base_romfs: Option<Arc<dyn VirtualStorage>>,
    keys: &viberden_hos::container::KeySet,
) -> Result<ContainerOverlayOutput, String> {
    let mut romfs_layers: Vec<Arc<dyn VirtualStorage>> = Vec::new();
    if let Some(base) = base_romfs {
        romfs_layers.push(base);
    }
    let mut update_title_id = None;
    if let Some(upd) = input.update_path {
        let upd_is_xci = is_xci_container_file(upd);
        let upd_kind = if upd_is_xci { ".xci" } else { ".nsp" };
        let upd_file = File::open(upd)
            .map_err(|err| format!("failed to open `{upd_kind}` `{}`: {err}", upd.display()))?;
        let upd_prog = if upd_is_xci {
            viberden_hos::container::XciProgramExtractor::extract(upd_file, keys)
        } else {
            viberden_hos::container::NspProgramExtractor::extract(upd_file, keys)
        }
        .map_err(|err| format!("failed to extract `{upd_kind}` `{}`: {err}", upd.display()))?;

        if !is_compatible_update_title_id(input.base_title_id, upd_prog.title_id) {
            return Err(format!(
                "incompatible `--update` title_id 0x{:016X} for base title_id 0x{:016X}",
                upd_prog.title_id, input.base_title_id
            ));
        }
        update_title_id = Some(upd_prog.title_id);
        exefs = viberden_hos::container::overlay_exefs(&exefs, &upd_prog.exefs);

        if let Some(upd_region) = upd_prog.romfs_region {
            if upd_region.bktr.is_some() {
                let (base_nca_off, base_region) = input.base_romfs_meta.ok_or_else(|| {
                    String::from("BKTR update RomFS requires a base NCA with a RomFS section")
                })?;
                if base_region.bktr.is_some() {
                    return Err(String::from(
                        "BKTR update RomFS cannot stack onto a base NCA that is itself BKTR",
                    ));
                }
                let base_section = open_container_section_storage(
                    input.base_container_path,
                    &base_region,
                    base_nca_off,
                )?;
                let patch_file = File::open(upd).map_err(|err| {
                    format!("failed to open BKTR update `{}`: {err}", upd.display())
                })?;
                let patched = viberden_hos::container::BktrPatchedRomFsStorage::open(
                    base_section,
                    patch_file,
                    upd_prog.program_nca_offset,
                    upd_region,
                )
                .map_err(|err| {
                    format!(
                        "failed to open BKTR patched RomFS in `{}`: {err}",
                        upd.display()
                    )
                })?;
                romfs_layers.clear();
                romfs_layers.push(Arc::new(patched));
            } else {
                romfs_layers.push(open_container_romfs_storage(
                    upd,
                    &upd_region,
                    upd_prog.program_nca_offset,
                )?);
            }
        }
    }
    if input.dlc_path.is_some() {
        return Err(String::from(
            "--dlc requires aoc:u + OpenDataStorageByDataId (not yet implemented)",
        ));
    }
    let mod_report = if let Some(dir) = input.mod_dir {
        Some(crate::mods::apply_title_mods_with(
            dir,
            input.base_title_id,
            input.disabled_mods,
            &mut exefs,
            &mut romfs_layers,
        )?)
    } else {
        None
    };
    let final_romfs = finalize_romfs_layers(romfs_layers)?;
    Ok(ContainerOverlayOutput {
        exefs,
        romfs: final_romfs,
        meta: RunSessionMeta {
            dram_bytes: input.dram_bytes,
            update_title_id,
            mod_report,
        },
    })
}

fn run_container_target(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    sd_fs: Box<dyn VirtualSdFs>,
    sd_display: &str,
    dram_override: Option<u64>,
) -> Result<RunCommandOutput, String> {
    let (container_path, is_xci, keys_path) = match &args.target {
        RunTarget::Nsp {
            nsp_path,
            keys_path,
        } => (nsp_path.as_path(), false, keys_path.as_deref()),
        RunTarget::Xci {
            xci_path,
            keys_path,
        } => (xci_path.as_path(), true, keys_path.as_deref()),
        _ => return Err(String::from("internal error: expected NSP or XCI target")),
    };
    let kind = if is_xci { ".xci" } else { ".nsp" };
    let keys_file = keys_path.ok_or_else(|| {
        format!(
            "booting `{kind}` `{}` requires `--keys <prod.keys>`",
            container_path.display()
        )
    })?;
    let keys = load_keyset_from_path(keys_file)?;
    let (extracted, base_romfs) =
        extract_container_program_and_romfs(container_path, is_xci, &keys)?;
    let base_romfs_meta = extracted
        .romfs_region
        .map(|r| (extracted.program_nca_offset, r));
    let overlaid = apply_update_and_dlc_overlays(
        &ContainerOverlayInput {
            base_title_id: extracted.title_id,
            base_container_path: container_path,
            base_romfs_meta,
            update_path: args.log.update.as_deref(),
            dlc_path: args.log.dlc.as_deref(),
            mod_dir: args.log.mod_dir.as_deref(),
            disabled_mods: &args.log.disabled_mods,
            dram_bytes: 0,
        },
        extracted.exefs,
        base_romfs,
        &keys,
    )?;
    let mut overlaid = overlaid;
    let (resolved, dram_bytes) =
        apply_program_platform(args, resolved, &overlaid.exefs.npdm_bytes, dram_override)?;
    overlaid.meta.dram_bytes = dram_bytes;
    run_guest_image_with_meta(
        args,
        &resolved,
        &GuestImage::Exefs {
            npdm_bytes: &overlaid.exefs.npdm_bytes,
            modules: &overlaid.exefs.modules,
            romfs_storage: overlaid.romfs,
        },
        None,
        sd_fs,
        sd_display,
        overlaid.meta,
    )
}

/// Boots a `NUP` container: the selected program's `ExeFS` (the best update's when it has one)
/// and a `RomFS` synthesized over the merged base/update trees, read lazily from the container.
fn run_nup_target(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    nup_path: &Path,
    sd_fs: Box<dyn VirtualSdFs>,
    sd_display: &str,
    dram_override: Option<u64>,
) -> Result<RunCommandOutput, String> {
    let mut file = File::open(nup_path)
        .map_err(|err| format!("failed to open `.nup` `{}`: {err}", nup_path.display()))?;
    let archive = viberden_hos::container::NupArchive::parse(&mut file)
        .map_err(|err| format!("failed to parse `.nup` `{}`: {err}", nup_path.display()))?;
    let selection = archive.select_program().map_err(|err| {
        format!(
            "`.nup` `{}` has no bootable program: {err}",
            nup_path.display()
        )
    })?;
    let mut exefs = archive
        .extract_exefs(&mut file, selection.exefs)
        .map_err(|err| format!("failed to read `.nup` ExeFS: {err}"))?;
    let title_id = archive
        .packages
        .get(selection.program)
        .map_or(0, |p| p.title_id);
    let romfs_files = archive
        .romfs_files(&selection)
        .map_err(|err| format!("failed to walk `.nup` RomFS: {err}"))?;
    let mut romfs_layers: Vec<Arc<dyn VirtualStorage>> = Vec::new();
    if !romfs_files.is_empty() {
        let spill_dir = std::env::temp_dir().join("viberden-nup");
        romfs_layers.push(Arc::new(crate::nup_romfs::NupRomFsStorage::open(
            nup_path,
            &archive,
            &romfs_files,
            spill_dir,
        )?));
    }
    let mod_report = match args.log.mod_dir.as_deref() {
        Some(dir) => Some(crate::mods::apply_title_mods_with(
            dir,
            title_id,
            &args.log.disabled_mods,
            &mut exefs,
            &mut romfs_layers,
        )?),
        None => None,
    };
    let romfs_storage = finalize_romfs_layers(romfs_layers)?;
    let (resolved, dram_bytes) =
        apply_program_platform(args, resolved, &exefs.npdm_bytes, dram_override)?;
    let update_title_id = (selection.exefs != selection.program
        || archive
            .packages
            .get(selection.program)
            .is_some_and(|p| p.kind == viberden_hos::container::NupPackageKind::Update))
    .then(|| archive.packages.get(selection.exefs).map(|p| p.title_id))
    .flatten();
    run_guest_image_with_meta(
        args,
        &resolved,
        &GuestImage::Exefs {
            npdm_bytes: &exefs.npdm_bytes,
            modules: &exefs.modules,
            romfs_storage,
        },
        None,
        sd_fs,
        sd_display,
        RunSessionMeta {
            dram_bytes,
            update_title_id,
            mod_report,
        },
    )
}

#[cfg(test)]
fn run_nro_bytes(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    raw_nro: &[u8],
    sd_fs: Box<dyn VirtualSdFs>,
    sd_display: &str,
    dram_bytes: u64,
) -> Result<RunCommandOutput, String> {
    run_guest_image(
        args,
        resolved,
        &GuestImage::Nro(raw_nro),
        None,
        sd_fs,
        sd_display,
        dram_bytes,
    )
}

fn compute_run_health_summary(
    report: &RunReport,
    gpu_exec_diag: &CliGpuExecDiagnostics,
    selection: viberden_policy::LogSelection,
    build_benchmark_clean: bool,
) -> HealthSummary {
    let clean_exit = matches!(
        report.stop_reason,
        StopReason::ProcessExited | StopReason::AllThreadsExited | StopReason::AppletExit
    );
    let unmapped_faults = u64::from(matches!(report.stop_reason, StopReason::MemoryFault { .. }));
    let gpu_device_errors: u64 = gpu_exec_diag
        .exec_errors
        .values()
        .copied()
        .fold(gpu_exec_diag.exec_errors_overflow, u64::saturating_add);
    let svc_breaks = u64::try_from(report.break_events.len()).unwrap_or(u64::MAX);
    let benchmark_valid = build_benchmark_clean
        && !gpu_exec_diag.vk_validation
        && clean_exit
        && svc_breaks == 0
        && unmapped_faults == 0
        && gpu_device_errors == 0
        && selection.benchmark_valid();
    HealthSummary {
        svc_breaks,
        unmapped_faults,
        oom_alloc_failures: 0,
        gpu_device_errors,
        verify_mismatches: gpu_exec_diag
            .texture_verify_mismatches
            .saturating_add(gpu_exec_diag.rt_verify_mismatches),
        benchmark_valid,
        exit_marker: Some(if matches!(report.stop_reason, StopReason::QuitRequested) {
            ExitMarker::QuitRequested
        } else if clean_exit {
            ExitMarker::Clean
        } else {
            ExitMarker::Unclean
        }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ViPresentEvent {
    FirstFrame { latency_ms: f64 },
    Interval(FrametimeSample),
}

#[derive(Debug, Default)]
struct ViPresentTracker {
    prev_present: Option<Instant>,
    draws_3d: u64,
    clears_3d: u64,
}

impl ViPresentTracker {
    fn on_present_at(
        &mut self,
        now: Instant,
        started: Instant,
        total_draws: u64,
        total_clears: u64,
    ) -> ViPresentEvent {
        if let Some(prev) = self.prev_present {
            let frametime_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
            let delta_draws = total_draws.saturating_sub(self.draws_3d);
            let delta_clears = total_clears.saturating_sub(self.clears_3d);
            self.prev_present = Some(now);
            self.draws_3d = total_draws;
            self.clears_3d = total_clears;
            ViPresentEvent::Interval(FrametimeSample {
                timestamp_s: now.duration_since(started).as_secs_f64(),
                frametime_ms,
                draws_3d: delta_draws,
                clears_3d: delta_clears,
            })
        } else {
            let latency_ms = now.duration_since(started).as_secs_f64() * 1000.0;
            self.prev_present = Some(now);
            self.draws_3d = total_draws;
            self.clears_3d = total_clears;
            ViPresentEvent::FirstFrame { latency_ms }
        }
    }
}

/// Seconds without a new frame before the session log records where the guest is stuck.
const NO_FRAME_REPORT_AFTER: std::time::Duration = std::time::Duration::from_secs(10);
/// Quanta between wall-clock checks, keeping the clock read and the `vi` lock off the hot path.
const GUEST_WATCH_QUANTA: u32 = 1024;

/// Writes a guest snapshot to the session log when the game stops presenting frames and when the
/// run ends, so a hang is as traceable as a crash.
struct GuestWatch {
    diagnostics: Arc<viberden_hos::GuestDiagnostics>,
    vi_state: Arc<Mutex<viberden_hos::services::ViState>>,
    log: Option<Arc<Mutex<SessionLogWriter>>>,
    quanta: u32,
    frames: u64,
    last_frame_at: Instant,
    reported: bool,
}

impl GuestWatch {
    fn new(
        vi_state: &Arc<Mutex<viberden_hos::services::ViState>>,
        log: Option<&Arc<Mutex<SessionLogWriter>>>,
        now: Instant,
    ) -> Self {
        Self {
            diagnostics: Arc::new(viberden_hos::GuestDiagnostics::default()),
            vi_state: Arc::clone(vi_state),
            log: log.cloned(),
            quanta: 0,
            frames: 0,
            last_frame_at: now,
            reported: false,
        }
    }

    fn on_quantum(&mut self) {
        self.quanta = self.quanta.wrapping_add(1);
        if !self.quanta.is_multiple_of(GUEST_WATCH_QUANTA) {
            return;
        }
        let frames = self
            .vi_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_queued_frames();
        self.check(frames, Instant::now());
    }

    fn check(&mut self, frames: u64, now: Instant) {
        self.write_pending("no_frame");
        if frames != self.frames {
            self.frames = frames;
            self.last_frame_at = now;
            self.reported = false;
        } else if !self.reported && now.duration_since(self.last_frame_at) >= NO_FRAME_REPORT_AFTER
        {
            // One report per stall: the next frame re-arms it.
            self.reported = true;
            self.diagnostics.request();
        }
    }

    fn write_pending(&self, trigger: &str) {
        let Some(snapshot) = self.diagnostics.take() else {
            return;
        };
        if let Some(log) = &self.log
            && let Ok(mut writer) = log.lock()
        {
            let written = snapshot
                .log_lines(trigger)
                .iter()
                .try_for_each(|line| writer.write_config_line(line))
                .and_then(|()| writer.flush());
            if let Err(err) = written {
                writer.record_deferred_error(err);
            }
        }
    }
}

struct PeriodicStatsState {
    started: Instant,
    last_emit: Instant,
    interval: std::time::Duration,
    selection: viberden_policy::LogSelection,
}

impl PeriodicStatsState {
    fn new(started: Instant, selection: viberden_policy::LogSelection) -> Self {
        Self {
            started,
            last_emit: started,
            interval: std::time::Duration::from_secs(u64::from(selection.window_s())),
            selection,
        }
    }

    fn maybe_emit_at(
        &mut self,
        now: Instant,
        progress: viberden_hos::RunnerQuantumProgress,
        gpu_diag: &Arc<Mutex<CliGpuExecDiagnostics>>,
        session_log: &Arc<Mutex<SessionLogWriter>>,
    ) -> bool {
        if !self.selection.is_enabled() || now.duration_since(self.last_emit) < self.interval {
            return false;
        }
        // Snapshot `gpu_diag` and drop its lock BEFORE acquiring `session_log` (acyclic order).
        let diag = snapshot_gpu_exec_diag(gpu_diag);
        let elapsed_ms = now.duration_since(self.started).as_secs_f64() * 1000.0;
        if let Ok(mut writer) = session_log.lock() {
            if let Err(err) = writer.emit_stats_line(
                viberden_policy::LogGroup::Perf,
                viberden_policy::StatsLevel::Basic,
                false,
                &format!(
                    "steps={} ticks={} elapsed_ms={elapsed_ms:.3}",
                    progress.total_steps, progress.total_ticks
                ),
            ) {
                writer.record_deferred_error(err);
            }
            if let Err(err) = writer.emit_stats_line(
                viberden_policy::LogGroup::Gpu,
                viberden_policy::StatsLevel::Medium,
                false,
                &format!(
                    "submits_ok={} clears_3d={} draws_3d={} blits_2d={} dma_ops={} compute_dispatches={} ssbo_probed_bytes={} ssbo_alias_rejects={}",
                    diag.submits_ok,
                    diag.clears_3d,
                    diag.draws_3d,
                    diag.blits_2d,
                    diag.dma_ops,
                    diag.compute_dispatches,
                    diag.ssbo_probed_bytes,
                    diag.ssbo_alias_rejects
                ),
            ) {
                writer.record_deferred_error(err);
            }
        }
        self.last_emit = now;
        true
    }
}

fn resolve_nvmap_framebuffer_va(
    handle: &viberden_hos::services::nvdrv::NvMapHandle,
    offset: u32,
    tiled_size: usize,
) -> Option<GuestVAddr> {
    if !handle.allocated || handle.guest_va == 0 {
        return None;
    }
    let offset_u64 = u64::from(offset);
    let tiled_u64 = u64::try_from(tiled_size).ok()?;
    let end_offset = offset_u64.checked_add(tiled_u64)?;
    if end_offset > handle.size {
        return None;
    }
    handle.guest_va.checked_add(offset_u64).map(GuestVAddr::new)
}

fn read_and_decode_presented_frame_into(
    host: &CliHostMemory,
    nvdrv_state: &Arc<Mutex<NvDrvState>>,
    info: viberden_hos::PresentedFrameInfo,
    scratch: &mut crate::frame_stream::FrameDecodeScratch,
) -> Option<(u32, u32)> {
    let tiled_size = crate::frame_stream::presented_frame_tiled_size(info)?;
    let guest_va = {
        let nv_guard = nvdrv_state.lock().ok()?;
        let handle = nv_guard.nvmap().get(info.buffer_handle)?;
        resolve_nvmap_framebuffer_va(handle, info.offset, tiled_size)?
    };
    if host
        .lander()
        .flush_overlapping_guest_range(host, guest_va, tiled_size)
        .is_err()
    {
        return None;
    }
    scratch.tiled.resize(tiled_size, 0);
    let mut guard = host.open_producer_view(GPU_WRITER_ID).ok()?;
    guard
        .read_bytes(guest_va, scratch.tiled.get_mut(..tiled_size)?)
        .ok()?;
    drop(guard);
    crate::frame_stream::decode_presented_rgba8_into(
        info,
        scratch.tiled.get(..tiled_size)?,
        &mut scratch.linear,
        &mut scratch.rgba,
    )
}

/// Says why a frame the guest presented never reaches the screen.
fn describe_undecodable_frame(info: viberden_hos::PresentedFrameInfo) -> String {
    let cause = if crate::frame_stream::presented_frame_tiled_size(info).is_none() {
        "unsupported descriptor"
    } else {
        "framebuffer memory unavailable"
    };
    format!(
        "presented frame not shown: {cause} size={}x{} stride={} format={} external_format={} \
         transform={:#x} crop={:?}",
        info.width,
        info.height,
        info.stride,
        info.format,
        info.external_format,
        info.transform,
        info.crop,
    )
}

#[cfg(test)]
fn read_and_decode_presented_frame(
    host: &CliHostMemory,
    nvdrv_state: &Arc<Mutex<NvDrvState>>,
    info: viberden_hos::PresentedFrameInfo,
) -> Option<(u32, u32, Vec<u8>)> {
    let mut scratch = crate::frame_stream::FrameDecodeScratch::default();
    let (w, h) = read_and_decode_presented_frame_into(host, nvdrv_state, info, &mut scratch)?;
    Some((w, h, scratch.rgba))
}

fn presented_frame_to_layer(
    info: viberden_hos::PresentedFrameInfo,
    backing: SurfaceBacking,
) -> Option<PresentLayer> {
    let raw_fmt = if info.external_format != 0 {
        info.external_format
    } else {
        info.format
    };
    let format = match raw_fmt {
        crate::frame_stream::PIXEL_FORMAT_RGBA8888 | crate::frame_stream::PIXEL_FORMAT_RGBX8888 => {
            PixelFormat::Rgba8Unorm
        }
        crate::frame_stream::PIXEL_FORMAT_BGRA8888 => PixelFormat::Bgra8Unorm,
        _ => return None,
    };
    let transform = match info.transform {
        0 => PresentTransform::Identity,
        crate::frame_stream::TRANSFORM_FLIP_H => PresentTransform::FlipH,
        crate::frame_stream::TRANSFORM_FLIP_V => PresentTransform::FlipV,
        _ => return None,
    };
    let surface_w = info.stride.max(info.width);
    let crop = if info.crop == [0, 0, 0, 0] {
        SurfaceRect {
            x: 0,
            y: 0,
            width: info.width,
            height: info.height,
        }
    } else {
        let [left, top, right, bottom] = info.crop;
        let x = u32::try_from(left).ok()?;
        let y = u32::try_from(top).ok()?;
        let width = u32::try_from(right.checked_sub(left)?).ok()?;
        let height = u32::try_from(bottom.checked_sub(top)?).ok()?;
        SurfaceRect {
            x,
            y,
            width,
            height,
        }
    };
    Some(PresentLayer {
        backing,
        layout: SurfaceMemoryLayout::TegraBlockLinear {
            block_height_log2: 4,
            block_depth_log2: 0,
        },
        width: surface_w,
        height: info.height,
        format,
        crop,
        transform,
    })
}

fn sync_vi_present_segments(
    rec: &mut LiveTraceRecorder,
    phys_segs: &[viberden_host_mem::GuestMappedSegment],
    raw: &[u8],
) -> bool {
    let mut off = 0_usize;
    for seg in phys_segs {
        let Ok(take) = usize::try_from(seg.len.get()) else {
            rec.record_capture_drop();
            return false;
        };
        if let Some(chunk) = raw.get(off..off.saturating_add(take)) {
            rec.sync_cpu_bytes(seg.paddr, chunk);
        } else {
            rec.record_capture_drop();
            return false;
        }
        off = off.saturating_add(take);
    }
    true
}

fn record_vi_present_for_trace(
    host: &CliHostMemory,
    nvdrv_state: &Arc<Mutex<NvDrvState>>,
    info: viberden_hos::PresentedFrameInfo,
    recorder: &SharedLiveTraceRecorder,
) {
    let Some(tiled_size) = crate::frame_stream::presented_frame_tiled_size(info) else {
        record_live_trace_drop(recorder);
        return;
    };
    let Some(guest_va) = nvdrv_state.lock().ok().and_then(|nv| {
        let handle = nv.nvmap().get(info.buffer_handle)?;
        resolve_nvmap_framebuffer_va(handle, info.offset, tiled_size)
    }) else {
        record_live_trace_drop(recorder);
        return;
    };
    if host
        .lander()
        .flush_overlapping_guest_range(host, guest_va, tiled_size)
        .is_err()
    {
        record_live_trace_drop(recorder);
        return;
    }
    let Ok(mut guard) = host.open_producer_view(GPU_WRITER_ID) else {
        record_live_trace_drop(recorder);
        return;
    };
    let mut raw = vec![0_u8; tiled_size];
    if guard.read_bytes(guest_va, &mut raw).is_err() {
        record_live_trace_drop(recorder);
        return;
    }
    let mut phys_segs = Vec::new();
    let Ok(tiled_len) = u64::try_from(tiled_size) else {
        record_live_trace_drop(recorder);
        return;
    };
    if guard
        .translate_guest_range(guest_va, ByteLen::new(tiled_len), &mut phys_segs)
        .is_err()
    {
        record_live_trace_drop(recorder);
        return;
    }
    drop(guard);

    let Ok(mut rec_guard) = recorder.lock() else {
        return;
    };
    let Some(rec) = rec_guard.as_mut() else {
        return;
    };
    if !sync_vi_present_segments(rec, &phys_segs, &raw) {
        return;
    }
    let backing = if let [only] = phys_segs.as_slice() {
        SurfaceBacking::GuestPhysical { paddr: only.paddr }
    } else {
        // Map multi-segment framebuffers at a dedicated high 40-bit GMMU slot.
        let mut cursor_va = 0x00F0_0000_0000_u64;
        let base_va = GpuVAddr::new(cursor_va);
        for seg in &phys_segs {
            rec.sync_gpu_mapping(GpuVAddr::new(cursor_va), seg.paddr, seg.len);
            cursor_va = cursor_va.saturating_add(seg.len.get());
        }
        SurfaceBacking::GpuVirtual {
            address_space: rec.primary_space(),
            gpu_va: base_va,
        }
    };
    if let Some(layer) = presented_frame_to_layer(info, backing) {
        rec.record_present(layer);
    } else {
        rec.record_capture_drop();
    }
}

fn install_vi_present_hook(
    vi_state: &Arc<Mutex<viberden_hos::services::vi::ViState>>,
    nvdrv_state: &Arc<Mutex<NvDrvState>>,
    host: &Arc<CliHostMemory>,
    gpu_diag: &Arc<Mutex<CliGpuExecDiagnostics>>,
    opts: &SingleCpuRuntimeOptions<'_>,
) {
    if opts.session_log.is_none()
        && opts.control.is_none()
        && opts.live_input.is_none()
        && opts.trace_recorder.is_none()
    {
        return;
    }
    let diag_cb = Arc::clone(gpu_diag);
    let log_cb = opts.session_log.clone();
    let live_cb = opts.control.map(|(live, _)| Arc::clone(live));
    if let Some(live) = &live_cb {
        live.rdc_attached.store(true, Ordering::Release);
    }
    let input_cb = opts.live_input.clone();
    let trace_cb = opts.trace_recorder.clone();
    let stream_frames = input_cb
        .as_ref()
        .is_some_and(|arc| arc.lock().is_ok_and(|h| h.has_frame_client()));
    let host_cb = Arc::clone(host);
    let nvdrv_cb = Arc::clone(nvdrv_state);
    let started = opts.run_started;
    let tracker = Mutex::new(ViPresentTracker::default());
    if let Ok(mut vi_guard) = vi_state.lock() {
        vi_guard.set_frame_present_info_callback(Some(Arc::new(move |info| {
            let steps = live_cb.as_ref().map_or(0, |live| {
                live.frames_presented
                    .store(info.frame_number, Ordering::Relaxed);
                live.rdc_capture.on_guest_present();
                live.steps.load(Ordering::Relaxed)
            });
            // Snapshot `gpu_diag` and drop its lock BEFORE reading guest memory or locking `input_cb`.
            let (total_draws, total_clears) =
                diag_cb.lock().map_or((0, 0), |d| (d.draws_3d, d.clears_3d));
            if let Some(rec_arc) = &trace_cb {
                record_vi_present_for_trace(host_cb.as_ref(), &nvdrv_cb, info, rec_arc);
            }
            let mut disconnect_warning: Option<String> = None;
            let mut undecodable: Option<String> = None;
            if stream_frames {
                let maybe_scratch = input_cb.as_ref().and_then(|arc| {
                    let mut hub = arc.lock().ok()?;
                    if hub.is_frame_stream_disconnected() {
                        return None;
                    }
                    Some(hub.take_decode_scratch())
                });
                if let Some(mut scratch) = maybe_scratch {
                    // Read & unswizzle guest framebuffer BEFORE locking `input_cb`!
                    let decoded = read_and_decode_presented_frame_into(
                        host_cb.as_ref(),
                        &nvdrv_cb,
                        info,
                        &mut scratch,
                    );
                    if let Some(input_arc) = &input_cb
                        && let Ok(mut hub) = input_arc.lock()
                    {
                        if let Some((out_w, out_h)) = decoded {
                            hub.send_present_frame(
                                out_w,
                                out_h,
                                &scratch.rgba,
                                info.frame_number,
                                steps,
                                total_draws,
                                total_clears,
                            );
                        } else {
                            hub.record_frame_decode_error();
                            undecodable = Some(describe_undecodable_frame(info));
                        }
                        hub.restore_decode_scratch(scratch);
                        disconnect_warning = hub.take_unlogged_disconnect_reason();
                    }
                }
            }
            if let Some(log_arc) = &log_cb {
                let now = Instant::now();
                let event = tracker
                    .lock()
                    .ok()
                    .map(|mut t| t.on_present_at(now, started, total_draws, total_clears));
                if let Ok(mut writer) = log_arc.lock() {
                    if let Some(reason) = undecodable
                        && let Err(err) = writer.record_critical_error("frame_stream", &reason)
                    {
                        writer.record_deferred_error(err);
                    }
                    if let Some(reason) = disconnect_warning
                        && let Err(err) = writer.emit_stats_line(
                            viberden_policy::LogGroup::Gpu,
                            viberden_policy::StatsLevel::Basic,
                            false,
                            &format!("frame_stream_warning: disconnected ({reason})"),
                        )
                    {
                        writer.record_deferred_error(err);
                    }
                    if let Some(ev) = event {
                        let res = match ev {
                            ViPresentEvent::FirstFrame { latency_ms } => writer
                                .emit_stats_line(
                                    viberden_policy::LogGroup::Perf,
                                    viberden_policy::StatsLevel::Basic,
                                    false,
                                    &format!("first_frame_latency_ms={latency_ms:.3} frame=1"),
                                )
                                .map(|_| ()),
                            ViPresentEvent::Interval(sample) => {
                                writer.record_frametime(sample).map(|_| ())
                            }
                        };
                        if let Err(err) = res {
                            writer.record_deferred_error(err);
                        }
                    }
                }
            }
        })));
    }
}

/// Writes and flushes why the guest stopped before any GPU or memory teardown, so the reason
/// survives even if teardown hangs or the process is killed while shutting down.
fn log_run_stop(
    session_log: Option<&Arc<Mutex<SessionLogWriter>>>,
    reason: &str,
    report: Option<&RunReport>,
) {
    let Some(log_arc) = session_log else {
        return;
    };
    let Ok(mut writer) = log_arc.lock() else {
        return;
    };
    let mut line = format!("[Stop] reason={reason}");
    if let Some(report) = report {
        let _ = write!(
            line,
            " steps={} svc_breaks={} frames_queued={} frames_displayed={}",
            report.total_steps,
            report.break_events.len(),
            report.gpu_counters.vi_queued_frames,
            report.gpu_counters.vi_displayed_frames
        );
        if report.gpu_counters.vi_queued_frames == 0 {
            line.push_str(" note=\"guest never presented a frame\"");
        }
    }
    if let Err(err) = writer
        .write_config_line(&line)
        .and_then(|()| writer.flush())
    {
        writer.record_deferred_error(err);
    }
}

fn finish_session_log_on_error(
    session_log: Option<&Arc<Mutex<SessionLogWriter>>>,
    category: &str,
    err_msg: &str,
    verify_mismatches: u64,
) {
    if let Some(log_arc) = session_log
        && let Ok(mut writer) = log_arc.lock()
    {
        let _ = writer.record_critical_error(category, err_msg);
        // `HealthSummary::default()` keeps `benchmark_valid: false` and `exit_marker: None`,
        // which `SessionLogWriter::finish` writes as `[Exit] status=unclean`.
        let _ = writer.finish(&HealthSummary {
            verify_mismatches,
            ..HealthSummary::default()
        });
    }
}

struct RunArtifactSummary<'a> {
    selection: viberden_policy::LogSelection,
    report: &'a RunReport,
    gpu_exec_diag: &'a CliGpuExecDiagnostics,
    elapsed_s: f64,
    build_benchmark_clean: bool,
}

const fn apply_frame_stream_benchmark_gate(health: &mut HealthSummary, frame_tcp_active: bool) {
    if frame_tcp_active {
        health.benchmark_valid = false;
    }
}

const MAX_CRASH_DEBUG_STRINGS: usize = 16;
const MAX_CRASH_DEBUG_CHARS: usize = 256;
const MAX_CRASH_SERVICE_GAPS: usize = 24;

fn sanitize_crash_debug_string(msg: &str) -> String {
    msg.chars()
        .take(MAX_CRASH_DEBUG_CHARS)
        .map(|c| if c == '\r' || c == '\n' { ' ' } else { c })
        .collect()
}

fn write_unclean_crash_diagnostics(
    writer: &mut SessionLogWriter,
    summary: &RunArtifactSummary<'_>,
) -> Result<(), String> {
    let report = summary.report;
    let diag = summary.gpu_exec_diag;
    let elapsed_ms = summary.elapsed_s * 1000.0;
    let svc_hist = if report.svc_histogram.is_empty() {
        String::from("none")
    } else {
        let mut s = String::new();
        for (idx, (&imm, &count)) in report.svc_histogram.iter().enumerate() {
            if idx > 0 {
                s.push(' ');
            }
            let _ = write!(s, "0x{imm:02x}={count}");
        }
        s
    };
    writer.write_config_line(&format!(
        "[Crash] steps={} ticks={} elapsed_ms={elapsed_ms:.3} svc_histogram={svc_hist}",
        report.total_steps, report.total_ticks
    ))?;

    if !report.debug_strings.is_empty() {
        let total = report.debug_strings.len();
        let shown = total.min(MAX_CRASH_DEBUG_STRINGS);
        writer.write_config_line(&format!(
            "[Crash] debug_strings count={total} shown={shown}"
        ))?;
        let start = total.saturating_sub(shown);
        if let Some(tail) = report.debug_strings.get(start..) {
            for msg in tail {
                let sanitized = sanitize_crash_debug_string(msg);
                writer.write_config_line(&format!("[Crash][debug] {sanitized}"))?;
            }
        }
    }

    let mut ranked = report.service_gaps.ranked_entries();
    ranked.sort_by(|a, b| {
        b.triggered_fault_or_break
            .cmp(&a.triggered_fault_or_break)
            .then_with(|| b.hit_count.cmp(&a.hit_count))
            .then_with(|| a.key.service_name.cmp(&b.key.service_name))
            .then_with(|| a.key.cmd_id.cmp(&b.key.cmd_id))
    });
    writer.write_config_line(&format!(
        "[Crash] service_gaps count={} overflow={}",
        ranked.len(),
        report.service_gaps.overflow_count()
    ))?;
    for entry in ranked.iter().take(MAX_CRASH_SERVICE_GAPS) {
        writer.write_config_line(&format!(
            "[Crash][service_gap] kind={} service=\"{}\" cmd=0x{:x} hits={} causal={}",
            gap_kind_str(entry.key.gap_kind),
            json_escape(&entry.key.service_name),
            entry.key.cmd_id,
            entry.hit_count,
            entry.triggered_fault_or_break
        ))?;
    }

    writer.write_config_line(&format!(
        "[Crash] gpu_diag vi_queued={} vi_displayed={} submits_ok={} clears_3d={} draws_3d={} blits_2d={} blits_2d_cpu_fallback={} dma_ops={} compute_dispatches={} nvdrv_rejected={} null_texture_bindings={} zero_cbuf_bindings={} oob_vertex_index_draws={} nvdec_submits={} nvdec_errors={} vic_submits={} vic_errors={}",
        report.gpu_counters.vi_queued_frames,
        report.gpu_counters.vi_displayed_frames,
        diag.submits_ok,
        diag.clears_3d,
        diag.draws_3d,
        diag.blits_2d,
        diag.blits_2d_cpu_fallback,
        diag.dma_ops,
        diag.compute_dispatches,
        report.gpu_counters.nvdrv_gpfifo_submits_rejected,
        diag.null_texture_bindings,
        diag.zero_cbuf_bindings,
        diag.oob_vertex_index_draws,
        diag.nvdec_submits,
        diag.nvdec_errors,
        diag.vic_submits,
        diag.vic_errors
    ))
}

fn finish_run_session_artifacts(
    args: &RunArgs,
    session_log: Option<&Arc<Mutex<SessionLogWriter>>>,
    summary: &RunArtifactSummary<'_>,
) -> Result<(), String> {
    if let Some(log_arc) = session_log {
        let mut writer = log_arc
            .lock()
            .map_err(|_| String::from("session log mutex poisoned while finishing artifacts"))?;
        for ev in &summary.report.break_events {
            writer.record_critical_error(
                "svc_break",
                &format!("reason=0x{:x} addr=0x{:x}", ev.reason, ev.address),
            )?;
        }
        // Final per-kind totals in first-seen order, outside the live burst budget: that budget
        // would print a running total and a false "suppressed" count across distinct kinds.
        for (order, (detail, count)) in summary.gpu_exec_diag.exec_errors_in_order().enumerate() {
            writer.record_error_total("gpu_exec", order.saturating_add(1), detail, count)?;
        }
        writer.record_critical_error_count(
            "shader_dump",
            summary
                .gpu_exec_diag
                .last_failed_shader_dump_error
                .as_deref()
                .unwrap_or("failed_shader_dump_io_error"),
            summary.gpu_exec_diag.failed_shader_dump_errors,
        )?;
        let mut health = compute_run_health_summary(
            summary.report,
            summary.gpu_exec_diag,
            summary.selection,
            summary.build_benchmark_clean,
        );
        apply_frame_stream_benchmark_gate(&mut health, args.log.frame_tcp.is_some());
        if health.exit_marker != Some(ExitMarker::Clean) {
            writer.record_critical_error("stop", &stop_reason_label(summary.report.stop_reason))?;
            write_unclean_crash_diagnostics(&mut writer, summary)?;
        }
        let duration_ms = summary.elapsed_s * 1000.0;
        let _ = writer.emit_stats_line(
            viberden_policy::LogGroup::Perf,
            viberden_policy::StatsLevel::Basic,
            false,
            &format!(
                "steps={} ticks={} elapsed_ms={duration_ms:.3}",
                summary.report.total_steps, summary.report.total_ticks
            ),
        )?;
        let _ = writer.emit_stats_line(
            viberden_policy::LogGroup::Gpu,
            viberden_policy::StatsLevel::Medium,
            false,
            &format!(
                "submits_ok={} clears_3d={} draws_3d={} blits_2d={} dma_ops={} compute_dispatches={} ssbo_probed_bytes={} ssbo_alias_rejects={}",
                summary.gpu_exec_diag.submits_ok,
                summary.gpu_exec_diag.clears_3d,
                summary.gpu_exec_diag.draws_3d,
                summary.gpu_exec_diag.blits_2d,
                summary.gpu_exec_diag.dma_ops,
                summary.gpu_exec_diag.compute_dispatches,
                summary.gpu_exec_diag.ssbo_probed_bytes,
                summary.gpu_exec_diag.ssbo_alias_rejects
            ),
        )?;
        writer.finish(&health)?;
        if let Some(err) = writer.take_deferred_error() {
            return Err(err);
        }
    }
    if let Some(gaps_path) = args.log.service_gaps.as_deref() {
        write_service_gaps_json(gaps_path, &summary.report.service_gaps)?;
    }
    Ok(())
}

fn sanitize_host_log_field(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_control() {
                ' '
            } else if c == '"' {
                '\''
            } else {
                c
            }
        })
        .collect()
}

fn format_host_system_log_line(info: &viberden_host_mem::HostSystemInfo) -> String {
    format!(
        "[Host] os=\"{}\" cpu=\"{}\" cores={} ram_total_mib={} ram_avail_mib={}",
        sanitize_host_log_field(&info.os_name),
        sanitize_host_log_field(&info.cpu_name),
        info.logical_cores,
        info.ram_total_bytes >> 20,
        info.ram_avail_bytes >> 20,
    )
}

fn format_host_gpu_log_line(gpu: Result<&viberden_gpu_vk::VkAdapterSummary, &str>) -> String {
    match gpu {
        Ok(s) => format!(
            "[Host] gpu=\"{}\" driver=\"{}\" api=\"{}.{}.{}\" vram_mib={}",
            sanitize_host_log_field(&s.device_name),
            sanitize_host_log_field(&s.driver_info),
            s.api_version_major,
            s.api_version_minor,
            s.api_version_patch,
            s.vram_bytes >> 20,
        ),
        Err(reason) => format!(
            "[Host] gpu=unavailable reason=\"{}\"",
            sanitize_host_log_field(reason),
        ),
    }
}

fn format_host_paths_log_line(
    exe_path: &str,
    target_display: &str,
    update_path: Option<&str>,
    romfs_path: Option<&str>,
) -> String {
    let mut line = format!(
        "[Host] exe=\"{}\" target=\"{}\"",
        sanitize_host_log_field(exe_path),
        sanitize_host_log_field(target_display),
    );
    if let Some(upd) = update_path {
        let _ = write!(line, " update=\"{}\"", sanitize_host_log_field(upd));
    }
    if let Some(romfs) = romfs_path {
        let _ = write!(line, " romfs=\"{}\"", sanitize_host_log_field(romfs));
    }
    line
}

fn run_target_host_paths(target: &RunTarget) -> (String, Option<String>) {
    match target {
        RunTarget::Nro(p)
        | RunTarget::Nup(p)
        | RunTarget::Nsp { nsp_path: p, .. }
        | RunTarget::Xci { xci_path: p, .. } => (p.display().to_string(), None),
        RunTarget::Exefs {
            exefs_dir,
            romfs_dir,
        } => (
            exefs_dir.display().to_string(),
            romfs_dir.as_deref().map(|p| p.display().to_string()),
        ),
    }
}

#[derive(Clone, Copy)]
struct SessionLogContext<'a> {
    vk_validation: bool,
    guest_arch: GuestArch,
    meta: RunSessionMeta,
    host_gpu: Option<Result<&'a viberden_gpu_vk::VkAdapterSummary, &'a str>>,
}

fn open_run_session_log(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    selection: viberden_policy::LogSelection,
    build_info: &viberden_build_info::BuildIdentity,
    ctx: SessionLogContext<'_>,
) -> Result<Option<Arc<Mutex<SessionLogWriter>>>, String> {
    if args.log.log_file.is_none() && args.log.frametimes_csv.is_none() {
        return Ok(None);
    }
    let mut writer = SessionLogWriter::create(
        selection,
        args.log.log_file.as_deref(),
        args.log.frametimes_csv.as_deref(),
    )?;
    writer.write_header(
        &format_build_info_line(),
        &resolved
            .policies
            .format_effective_log_with_guest_arch(guest_arch_str(ctx.guest_arch)),
    )?;
    writer.write_runtime_flags(
        build_info.git_dirty,
        build_info.is_benchmark_clean(),
        ctx.vk_validation,
    )?;
    writer.write_pl_shared_font(pl_shared_font_label(args.log.shared_font_dir.is_some()))?;
    writer.write_config_line(&format_display_config_log(
        &args.log.display,
        resolved.policies.present_filter_mode(),
    ))?;
    if !args.log.config_sources.is_empty() || !args.log.config_notes.is_empty() {
        let srcs: Vec<String> = args
            .log
            .config_sources
            .iter()
            .map(|p| format!("\"{}\"", p.display()))
            .collect();
        let mut line = format!("user_config=[{}]", srcs.join(", "));
        if !args.log.config_notes.is_empty() {
            use std::fmt::Write as _;
            let _ = write!(line, " warnings={}", args.log.config_notes.join(" | "));
        }
        writer.write_config_line(&line)?;
    }
    writer.write_config_line(&format_locale_config_log(&args.log.locale))?;
    writer.write_config_line(&format!(
        "[Log] controller={}",
        args.log.controller.as_str()
    ))?;
    if let Some(nand_dir) = args.log.nand_dir.as_deref() {
        writer.write_config_line(&format!("[Log] nand_dir={}", nand_dir.display()))?;
    }
    if let Some(upd_tid) = ctx.meta.update_title_id {
        writer.write_config_line(&format!("[Log] update_title_id=0x{upd_tid:016X}"))?;
    }
    if let Some(mod_rep) = ctx.meta.mod_report {
        writer.write_config_line(&format!("[Log] mods: {mod_rep}"))?;
    }
    if args.log.frame_tcp.is_some() {
        let _ = writer.emit_stats_line(
            viberden_policy::LogGroup::Gpu,
            viberden_policy::StatsLevel::Basic,
            true,
            "frame_stream_active=true non_benchmark=true",
        )?;
    }
    let host_sys = viberden_host_mem::probe_host_system_info();
    writer.write_config_line(&format_host_system_log_line(&host_sys))?;
    let gpu_res = ctx.host_gpu.unwrap_or(Err("not probed"));
    writer.write_config_line(&format_host_gpu_log_line(gpu_res))?;
    let exe_display = std::env::current_exe()
        .map_or_else(|_| String::from("<unknown>"), |p| p.display().to_string());
    let (target_display, romfs_display) = run_target_host_paths(&args.target);
    let update_display = args.log.update.as_deref().map(|p| p.display().to_string());
    writer.write_config_line(&format_host_paths_log_line(
        &exe_display,
        &target_display,
        update_display.as_deref(),
        romfs_display.as_deref(),
    ))?;
    writer.flush()?;
    Ok(Some(Arc::new(Mutex::new(writer))))
}

struct ActiveControlServer {
    server: ControlServerHandle,
    live: Arc<LiveControlMetrics>,
    quit: Arc<AtomicBool>,
    ctrl_state: Arc<Mutex<ControlSessionState>>,
}

fn input_command_to_hid_sample(
    cmd: viberden_control::input::InputCommand,
) -> viberden_hos::HidInputSample {
    use viberden_control::input::ButtonMask;
    use viberden_hos::npad_button;
    let map = [
        (ButtonMask::A, npad_button::A),
        (ButtonMask::B, npad_button::B),
        (ButtonMask::X, npad_button::X),
        (ButtonMask::Y, npad_button::Y),
        (ButtonMask::L, npad_button::L),
        (ButtonMask::R, npad_button::R),
        (ButtonMask::ZL, npad_button::ZL),
        (ButtonMask::ZR, npad_button::ZR),
        (ButtonMask::PLUS, npad_button::PLUS),
        (ButtonMask::MINUS, npad_button::MINUS),
        (ButtonMask::UP, npad_button::UP),
        (ButtonMask::DOWN, npad_button::DOWN),
        (ButtonMask::LEFT, npad_button::LEFT),
        (ButtonMask::RIGHT, npad_button::RIGHT),
        (ButtonMask::STICK_L, npad_button::STICK_L),
        (ButtonMask::STICK_R, npad_button::STICK_R),
    ];
    let mut buttons = 0_u64;
    for (mask, bit) in map {
        if cmd.buttons.contains(mask) {
            buttons |= bit;
        }
    }
    let scale_axis = |v: i16| -> i32 {
        i32::from(v)
            .saturating_mul(i32::from(i16::MAX))
            .checked_div(1_000)
            .unwrap_or(0)
    };
    let (left_x, left_y) = cmd
        .left_stick
        .map_or((0, 0), |s| (scale_axis(s.x.get()), scale_axis(s.y.get())));
    let (right_x, right_y) = cmd
        .right_stick
        .map_or((0, 0), |s| (scale_axis(s.x.get()), scale_axis(s.y.get())));
    viberden_hos::HidInputSample {
        buttons,
        left_x,
        left_y,
        right_x,
        right_y,
    }
}

fn spawn_run_control_server(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    selection: viberden_policy::LogSelection,
    build_info: &viberden_build_info::BuildIdentity,
    vk_validation: bool,
    live_log: Option<Arc<Mutex<SessionLogWriter>>>,
) -> Result<Option<ActiveControlServer>, String> {
    let Some(pipe_path) = args.log.control_pipe.as_deref() else {
        return Ok(None);
    };
    let quit = Arc::new(AtomicBool::new(false));
    let live = Arc::new(LiveControlMetrics::default());
    live.dirty.store(build_info.git_dirty, Ordering::Release);
    live.benchmark_valid.store(
        build_info.is_benchmark_clean()
            && !vk_validation
            && selection.benchmark_valid()
            && args.log.frame_tcp.is_none(),
        Ordering::Release,
    );
    live.log_tail_attached
        .store(live_log.is_some(), Ordering::Release);
    let mut state = ControlSessionState::new(
        resolved.policies.format_effective_log(),
        args.log.allow_read_mem,
        Arc::clone(&quit),
        Arc::clone(&live),
    );
    state.live_log = live_log;
    let ctrl_state = Arc::new(Mutex::new(state));
    let server = ControlServerHandle::spawn(pipe_path, Arc::clone(&ctrl_state), Arc::clone(&quit))?;
    Ok(Some(ActiveControlServer {
        server,
        live,
        quit,
        ctrl_state,
    }))
}

struct GuestBackendExecParams<'a> {
    args: &'a RunArgs,
    resolved: &'a ResolvedRunConfig,
    image: &'a GuestImage<'a>,
    guest_arch: GuestArch,
    sd_display: &'a str,
    dram_bytes: u64,
    runtime: SingleCpuRuntimeOptions<'a>,
}

struct GuestBackendRunOutput {
    report: RunReport,
    gpu_exec_diag: CliGpuExecDiagnostics,
    service_diag: ServiceDiagnostics,
    verify_ok: bool,
    fastmem_diag: Option<FastmemSessionDiag>,
}

fn execute_run_guest_backend_a32(
    params: GuestBackendExecParams<'_>,
    sd_fs: Box<dyn VirtualSdFs>,
) -> Result<GuestBackendRunOutput, (String, u64)> {
    let GuestBackendExecParams {
        args,
        resolved,
        image,
        guest_arch: _,
        sd_display,
        dram_bytes,
        runtime,
    } = params;
    let effective_save_dir = resolve_save_dir(args.log.save_dir.as_deref(), args.sd_dir.as_deref());
    let resources = BootHostResources {
        save_dir: effective_save_dir.as_deref(),
        shared_font_dir: args.log.shared_font_dir.as_deref(),
        locale: Some(&args.log.locale),
        controller: args.log.controller,
    };
    match resolved.cpu {
        CpuBackend::Interp => run_with_single_host(dram_bytes, |host| {
            execute_single_cpu_a32_on_host_with_resources(
                host,
                image,
                resolved.platform,
                resolved.dram_layout,
                &resolved.policies,
                args.argv.as_deref(),
                args.max_steps.map(std::num::NonZeroU64::get),
                0,
                sd_fs,
                resources,
                runtime,
                |_facts| Ok(InterpA32::new()),
            )
        })
        .map(|(r, g, s)| GuestBackendRunOutput {
            report: r,
            gpu_exec_diag: g,
            service_diag: s,
            verify_ok: false,
            fastmem_diag: None,
        })
        .map_err(|e| (e, 0)),
        CpuBackend::Dynarmic => {
            #[cfg(feature = "dynarmic")]
            {
                run_with_single_host(dram_bytes, |host| {
                    execute_single_cpu_a32_on_host_with_resources(
                        host,
                        image,
                        resolved.platform,
                        resolved.dram_layout,
                        &resolved.policies,
                        args.argv.as_deref(),
                        args.max_steps.map(std::num::NonZeroU64::get),
                        DYNARMIC_MAX_BLOCK_INSTRUCTIONS,
                        sd_fs,
                        resources,
                        runtime,
                        |facts| create_dynarmic_a32_core(facts, CoreExecutionMode::Exact),
                    )
                })
                .map(|(r, g, s)| GuestBackendRunOutput {
                    report: r,
                    gpu_exec_diag: g,
                    service_diag: s,
                    verify_ok: false,
                    fastmem_diag: None,
                })
                .map_err(|e| (e, 0))
            }
            #[cfg(not(feature = "dynarmic"))]
            {
                let _ = (runtime, sd_display);
                Err((
                    String::from(
                        "`--cpu dynarmic` requires building `viberden-cli` with the `dynarmic` feature enabled",
                    ),
                    0,
                ))
            }
        }
        CpuBackend::VerifyBase => {
            let _ = (runtime, sd_display);
            Err((
                String::from(
                    "A32 `--cpu verify-base` lockstep CLI mode is scheduled for Wave A32-3",
                ),
                0,
            ))
        }
    }
}

fn execute_run_guest_backend(
    params: GuestBackendExecParams<'_>,
    sd_fs: Box<dyn VirtualSdFs>,
) -> Result<GuestBackendRunOutput, (String, u64)> {
    if params.guest_arch == GuestArch::A32 {
        return execute_run_guest_backend_a32(params, sd_fs);
    }
    let GuestBackendExecParams {
        args,
        resolved,
        image,
        guest_arch: _,
        sd_display,
        dram_bytes,
        runtime,
    } = params;
    let effective_save_dir = resolve_save_dir(args.log.save_dir.as_deref(), args.sd_dir.as_deref());
    let resources = BootHostResources {
        save_dir: effective_save_dir.as_deref(),
        shared_font_dir: args.log.shared_font_dir.as_deref(),
        locale: Some(&args.log.locale),
        controller: args.log.controller,
    };
    match resolved.cpu {
        CpuBackend::Interp => run_with_single_host(dram_bytes, |host| {
            execute_single_cpu_on_host_with_resources(
                host,
                image,
                resolved.platform,
                resolved.dram_layout,
                &resolved.policies,
                args.argv.as_deref(),
                args.max_steps.map(std::num::NonZeroU64::get),
                0,
                sd_fs,
                resources,
                runtime,
                |_facts| Ok(InterpA64::new()),
            )
        })
        .map(|(r, g, s)| GuestBackendRunOutput {
            report: r,
            gpu_exec_diag: g,
            service_diag: s,
            verify_ok: false,
            fastmem_diag: None,
        })
        .map_err(|e| (e, 0)),
        CpuBackend::Dynarmic => {
            #[cfg(feature = "dynarmic")]
            {
                run_with_single_host_fastmem(dram_bytes, |host| {
                    let arena = host.fastmem_arena().cloned();
                    execute_single_cpu_on_host_with_resources(
                        host,
                        image,
                        resolved.platform,
                        resolved.dram_layout,
                        &resolved.policies,
                        args.argv.as_deref(),
                        args.max_steps.map(std::num::NonZeroU64::get),
                        DYNARMIC_MAX_BLOCK_INSTRUCTIONS,
                        sd_fs,
                        resources,
                        runtime,
                        |facts| {
                            // The relaxed profile also lets guest atomics run inside the JIT.
                            let residency = resolved.policies.gpu_residency_mode();
                            let mode = if residency == GpuResidencyMode::Exact {
                                CoreExecutionMode::Exact
                            } else {
                                CoreExecutionMode::Fast
                            };
                            create_dynarmic_base_core_opt_fastmem(facts, mode, arena, residency)
                        },
                    )
                })
                .map(|((r, g, s), fastmem_diag)| GuestBackendRunOutput {
                    report: r,
                    gpu_exec_diag: g,
                    service_diag: s,
                    verify_ok: false,
                    fastmem_diag: Some(fastmem_diag),
                })
                .map_err(|e| (e, 0))
            }
            #[cfg(not(feature = "dynarmic"))]
            {
                let _ = runtime;
                Err((
                    String::from(
                        "`--cpu dynarmic` requires building `viberden-cli` with the `dynarmic` feature enabled",
                    ),
                    0,
                ))
            }
        }
        CpuBackend::VerifyBase => {
            #[cfg(feature = "dynarmic")]
            {
                match run_with_dual_hosts(dram_bytes, |host_a, host_b| {
                    execute_verify_dual_cpu_on_hosts_with_options(
                        host_a,
                        host_b,
                        image,
                        resolved.platform,
                        resolved.dram_layout,
                        &resolved.policies,
                        args.argv.as_deref(),
                        args.max_steps.map(std::num::NonZeroU64::get),
                        sd_fs,
                        resources,
                        runtime,
                        |facts| {
                            let cand = create_dynarmic_base_core(facts, CoreExecutionMode::Verify)?;
                            Ok((InterpA64::new(), cand))
                        },
                    )
                }) {
                    Ok((VerifyOutcome::Matched(report), gpu_diag, service_diag)) => {
                        Ok(GuestBackendRunOutput {
                            report: *report,
                            gpu_exec_diag: gpu_diag,
                            service_diag,
                            verify_ok: true,
                            fastmem_diag: None,
                        })
                    }
                    Ok((VerifyOutcome::Diverged(div), _, _)) => {
                        Err((format_divergence_error(resolved, sd_display, &div), 1))
                    }
                    Err(e) => Err((e, 0)),
                }
            }
            #[cfg(not(feature = "dynarmic"))]
            {
                let _ = (runtime, sd_display);
                Err((
                    String::from(
                        "`--cpu verify-base` requires building `viberden-cli` with the `dynarmic` feature enabled",
                    ),
                    0,
                ))
            }
        }
    }
}

fn format_trace_policy_list(policies: &PolicySet) -> String {
    let raw = policies.format_effective_log();
    raw.strip_prefix("[Policy] effective: ")
        .unwrap_or("")
        .split_whitespace()
        .filter(|tok| tok.contains('='))
        .collect::<Vec<_>>()
        .join(",")
}

const fn trace_memory_layout_str(layout: DramLayout) -> &'static str {
    match layout {
        DramLayout::Gb4 => "4gb",
        DramLayout::Gb6 => "6gb",
        DramLayout::Gb8 => "8gb",
        DramLayout::Gb12 => "12gb",
    }
}

fn open_live_trace_recorder(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    build_info: &viberden_build_info::BuildIdentity,
) -> Result<Option<SharedLiveTraceRecorder>, String> {
    let Some(rec) = args.log.record_trace.as_ref() else {
        return Ok(None);
    };
    if rec.out_trace.is_dir() {
        return Err(format!(
            "`--record-trace` path is a directory: {}",
            rec.out_trace.display()
        ));
    }
    let meta = VrTraceMetadata {
        platform: resolved.platform,
        title_id: TitleId::new(0),
        trace_revision: 1,
        producer_build: build_info.version_tag(),
        memory_layout: String::from(trace_memory_layout_str(resolved.dram_layout)),
        effective_policies: format_trace_policy_list(&resolved.policies),
        surface_width: 1280,
        surface_height: 720,
    };
    let recorder = LiveTraceRecorder::new(meta, VrTraceLimits::default(), rec.from_frame)
        .map_err(|err| format!("failed to initialize live trace recorder: {err}"))?;
    Ok(Some(Arc::new(Mutex::new(Some(recorder)))))
}

fn finish_and_publish_live_trace(
    rec_args: Option<&crate::args::RecordArgs>,
    recorder: Option<SharedLiveTraceRecorder>,
) -> Result<(), String> {
    let (Some(rec), Some(rec_arc)) = (rec_args, recorder) else {
        return Ok(());
    };
    let taken = rec_arc
        .lock()
        .map_err(|_| String::from("live trace recorder mutex poisoned"))?
        .take()
        .ok_or_else(|| String::from("live trace recorder already finalized"))?;
    let doc = taken
        .finish()
        .map_err(|err| format!("failed to finalize live trace capture: {err}"))?;
    let encoded = encode_trace(&doc, VrTraceCodec::Lz4Chunks, &VrTraceLimits::default())
        .map_err(|err| format!("failed to encode live trace capture: {err}"))?;
    crate::replay::publish_atomic_file(&rec.out_trace, &encoded)
}

fn run_guest_image(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    image: &GuestImage<'_>,
    host_romfs: Option<&HostDirRomFsStorage>,
    sd_fs: Box<dyn VirtualSdFs>,
    sd_display: &str,
    dram_bytes: u64,
) -> Result<RunCommandOutput, String> {
    run_guest_image_with_meta(
        args,
        resolved,
        image,
        host_romfs,
        sd_fs,
        sd_display,
        RunSessionMeta {
            dram_bytes,
            ..RunSessionMeta::default()
        },
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "session orchestration with log, control, and trace lifecycle"
)]
fn run_guest_image_with_meta(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    image: &GuestImage<'_>,
    host_romfs: Option<&HostDirRomFsStorage>,
    sd_fs: Box<dyn VirtualSdFs>,
    sd_display: &str,
    meta: RunSessionMeta,
) -> Result<RunCommandOutput, String> {
    let run_started = Instant::now();
    // Resolve and validate `--stats` / `--stats-window` / `VIBERDEN_STATS` BEFORE booting guest.
    let selection = resolve_log_selection(
        args.log.stats.as_deref(),
        args.log.stats_window,
        viberden_policy::read_env_stats(),
    )?;
    if args.log.stats_window.is_some() && (!selection.is_enabled() || args.log.log_file.is_none()) {
        return Err(String::from(
            "`--stats-window` requires enabled `--stats` and `--log-file`",
        ));
    }
    let vk_validation = cfg!(debug_assertions)
        || selection.has_diagnostic(viberden_policy::DiagnosticFlag::VkValidation);
    let guest_arch = detect_guest_arch(image)?;
    let build_info = crate::replay::build_identity();
    let probed_gpu = args.log.log_file.as_ref().map(|_| {
        viberden_gpu_vk::probe_selected_gpu_summary(args.log.gpu.as_deref())
            .map_err(|err| err.to_string())
    });
    let host_gpu = probed_gpu
        .as_ref()
        .map(|res| res.as_ref().map_err(String::as_str));
    let session_log = open_run_session_log(
        args,
        resolved,
        selection,
        build_info,
        SessionLogContext {
            vk_validation,
            guest_arch,
            meta,
            host_gpu,
        },
    )?;
    let control_ctx = match spawn_run_control_server(
        args,
        resolved,
        selection,
        build_info,
        vk_validation,
        args.log
            .log_file
            .is_some()
            .then(|| session_log.clone())
            .flatten(),
    ) {
        Ok(ctx) => ctx,
        Err(err) => {
            finish_session_log_on_error(session_log.as_ref(), "control_server", &err, 0);
            return Err(err);
        }
    };
    let control_ref = control_ctx.as_ref().map(|c| (&c.live, &c.quit));
    let live_input =
        match LiveInputHub::open_with_filter(&args.log, resolved.policies.present_filter_mode()) {
            Ok(hub) => hub.map(|mut h| {
                if let Some(ctrl) = control_ctx.as_ref() {
                    ctrl.live.hid_attached.store(true, Ordering::Release);
                    h.attach_control(Arc::clone(&ctrl.ctrl_state));
                }
                Arc::new(Mutex::new(h))
            }),
            Err(err) => {
                finish_session_log_on_error(session_log.as_ref(), "frame_stream", &err, 0);
                return Err(err);
            }
        };
    let live_input_summary = live_input.clone();
    let trace_recorder = match open_live_trace_recorder(args, resolved, build_info) {
        Ok(rec) => rec,
        Err(err) => {
            finish_session_log_on_error(session_log.as_ref(), "record_trace", &err, 0);
            return Err(err);
        }
    };

    let exec_result = execute_run_guest_backend(
        GuestBackendExecParams {
            args,
            resolved,
            image,
            guest_arch,
            sd_display,
            dram_bytes: meta.dram_bytes,
            runtime: SingleCpuRuntimeOptions {
                vk_validation,
                gpu_adapter: args.log.gpu.clone(),
                resolution_scale: args.log.display.resolution_scale,
                pipeline_cache_path: default_pipeline_cache_path(
                    args.sd_dir.as_deref(),
                    args.log.save_dir.as_deref(),
                    args.log.nand_dir.as_deref(),
                ),
                failed_shader_dump_dir: shader_dump_target(&args.log),
                control: control_ref,
                session_log: session_log.clone(),
                selection,
                run_started,
                live_input,
                trace_recorder: trace_recorder.clone(),
            },
        },
        sd_fs,
    );

    let control_err = shutdown_control_and_log_error(control_ctx, session_log.as_ref());
    let GuestBackendRunOutput {
        report,
        gpu_exec_diag,
        service_diag,
        verify_ok,
        fastmem_diag,
    } = match exec_result {
        Ok(ok) => ok,
        Err((err, verify_mismatches)) => {
            finish_session_log_on_error(session_log.as_ref(), "run_error", &err, verify_mismatches);
            return Err(err);
        }
    };
    if let Err(err) = finish_and_publish_live_trace(args.log.record_trace.as_ref(), trace_recorder)
    {
        finish_session_log_on_error(session_log.as_ref(), "record_trace", &err, 0);
        return Err(err);
    }
    let romfs_diag = host_romfs.map(CliRomFsDiagnostics::from_host_romfs);
    finish_run_session_artifacts(
        args,
        session_log.as_ref(),
        &RunArtifactSummary {
            selection,
            report: &report,
            gpu_exec_diag: &gpu_exec_diag,
            elapsed_s: run_started.elapsed().as_secs_f64(),
            build_benchmark_clean: build_info.is_benchmark_clean(),
        },
    )?;
    if let Some(ctrl_msg) = control_err {
        return Err(ctrl_msg);
    }
    let exit_code = stop_reason_exit_code(report.stop_reason);
    let text = format_final_run_output(
        args,
        resolved,
        sd_display,
        &report,
        verify_ok,
        &gpu_exec_diag,
        romfs_diag.as_ref(),
        &service_diag,
        fastmem_diag.as_ref(),
        live_input_summary.as_ref(),
        meta,
    );
    Ok(RunCommandOutput { text, exit_code })
}

fn shutdown_control_and_log_error(
    control_ctx: Option<ActiveControlServer>,
    session_log: Option<&Arc<Mutex<SessionLogWriter>>>,
) -> Option<String> {
    let control_err = control_ctx.and_then(|mut ctrl| {
        ctrl.server.shutdown();
        ctrl.server
            .last_error()
            .map(|err| format!("control server error: {err}"))
    });
    if let Some(ref ctrl_msg) = control_err
        && let Some(log_arc) = session_log
        && let Ok(mut writer) = log_arc.lock()
    {
        let _ = writer.record_critical_error("control_server", ctrl_msg);
    }
    control_err
}

#[expect(clippy::too_many_arguments, reason = "internal run summary formatter")]
fn format_final_run_output(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    sd_display: &str,
    report: &RunReport,
    verify_ok: bool,
    gpu_exec_diag: &CliGpuExecDiagnostics,
    romfs_diag: Option<&CliRomFsDiagnostics>,
    service_diag: &ServiceDiagnostics,
    fastmem_diag: Option<&FastmemSessionDiag>,
    live_input_summary: Option<&Arc<Mutex<LiveInputHub>>>,
    meta: RunSessionMeta,
) -> String {
    let pl_font_source = pl_shared_font_label(args.log.shared_font_dir.is_some());
    let mut text = if args.json {
        format_run_report_json(
            resolved,
            sd_display,
            report,
            verify_ok,
            Some(gpu_exec_diag),
            romfs_diag,
            JsonReportExtra {
                pl_shared_font: pl_font_source,
                update_title_id: meta.update_title_id,
                mod_report: meta.mod_report,
            },
        )
    } else {
        format_run_report_text(
            resolved,
            sd_display,
            report,
            verify_ok,
            Some(gpu_exec_diag),
            romfs_diag,
        )
    };
    if !args.json {
        text.push_str(&format_service_diag_summary_line(service_diag));
        if let Some(fm) = fastmem_diag {
            text.push_str(&format_fastmem_diag_summary_line(fm));
        }
        let _ = writeln!(text, "pl_shared_font={pl_font_source}");
        if let Some(nand_dir) = args.log.nand_dir.as_deref() {
            let _ = writeln!(text, "nand_dir={}", nand_dir.display());
        }
        if let Some(upd_tid) = meta.update_title_id {
            let _ = writeln!(text, "update_title_id=0x{upd_tid:016X}");
        }
        if let Some(mod_rep) = meta.mod_report {
            let _ = writeln!(text, "mods: {mod_rep}");
        }
    }
    if !args.json
        && args.log.frame_tcp.is_some()
        && let Some(input_arc) = live_input_summary
        && let Ok(hub) = input_arc.lock()
    {
        let diag = hub.frame_stream_diagnostics();
        text.push_str(&format_frame_stream_summary_line(&diag));
    }
    text
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "synthetic A64 fixture builders in unit tests use concise offset arithmetic"
)]
mod tests {
    use std::cell::RefCell;
    use std::env;
    use std::fs;
    use std::num::NonZeroU64;
    use std::ops::ControlFlow;
    use std::path::PathBuf;
    use std::process::ExitCode;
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
    use viberden_host_mem::HostCpuMemoryAdapter;
    use viberden_hw_spec::DramLayout;
    use viberden_memory_model::GuestMemoryAccess;
    use viberden_policy::PolicySet;
    use viberden_types::{
        ByteLen, CpuContext, CpuControlError, CpuCore, CpuEnv, CpuInterruptHandle, CpuStateError,
        GUEST_PAGE_SIZE, GuestVAddr, HaltReason, InterruptControlError, InterruptMask, Platform,
        WriterId,
    };

    use super::{
        GuestImage, HostMappingPublisher, PublishedTranslator, ResolvedRunConfig, VerifyOutcome,
        boot_nro_guest, create_host_memory, execute_single_cpu_on_host,
        execute_verify_dual_cpu_on_hosts, resolve_run_config, run_nro, run_nro_bytes,
        run_nro_with_dram_override, run_with_dual_hosts, run_with_single_host,
        teardown_host_memory,
    };
    use crate::args::{CpuBackend, RunArgs, RunLogArgs, RunTarget};
    use crate::host_sd_fs::HostSdFs;

    const TEST_DRAM_BYTES: u64 = 32 * 1024 * 1024;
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
            target: RunTarget::Nro(nro_path.clone()),
            cpu: Some(CpuBackend::Interp),
            sd_dir: Some(sd_dir.clone()),
            argv: Some(String::from("diag --test")),
            max_steps: Some(NonZeroU64::new(100_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        let out = run_nro(&args, Ok(None)).unwrap();
        assert_eq!(out.exit_code, ExitCode::SUCCESS);
        let text = out.text;
        assert!(text.contains("VibeRden build="));
        assert!(text.contains("platform=switch1 cpu_backend=interp fastmem=off"));
        assert!(text.contains("stop_reason: process_exited\n"));
        assert!(text.contains("debug[0]: hello-viberden\n"));
        assert!(
            !text.contains(" 0x08="),
            "bootstrap CreateThread must not pollute svc_histogram"
        );
        assert!(
            !text.contains(" 0x09="),
            "bootstrap StartThread must not pollute svc_histogram"
        );
        assert_eq!(fs::read(sd_dir.join("diag.txt")).unwrap(), b"ok-from-nro");

        // Also verify --json output on a clean SD directory.
        let sd_json = tmp.0.join("sd_json");
        fs::create_dir_all(&sd_json).unwrap();
        let json_args = RunArgs {
            sd_dir: Some(sd_json.clone()),
            json: true,
            ..args
        };
        let json_out = run_nro(&json_args, Ok(None)).unwrap();
        assert_eq!(json_out.exit_code, ExitCode::SUCCESS);
        let json = json_out.text;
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
            target: RunTarget::Nro(nro_path.clone()),
            cpu: Some(CpuBackend::Dynarmic),
            sd_dir: Some(sd_dyn.clone()),
            argv: None,
            max_steps: Some(NonZeroU64::new(100_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        let dyn_out = run_nro(&dyn_args, Ok(None)).unwrap();
        assert_eq!(dyn_out.exit_code, ExitCode::SUCCESS);
        let dyn_text = dyn_out.text;
        assert!(dyn_text.contains("cpu_backend=dynarmic fastmem=on"));
        assert!(dyn_text.contains("stop_reason: process_exited\n"));
        assert!(dyn_text.contains("debug[0]: hello-viberden\n"));
        assert_eq!(fs::read(sd_dyn.join("diag.txt")).unwrap(), b"ok-from-nro");

        // 2. `--cpu verify-base` with `--sd-dir` (single kernel -> exactly 1 SD write, 0 divergences)
        let sd_ver = tmp.0.join("sd_ver");
        fs::create_dir_all(&sd_ver).unwrap();
        let ver_args = RunArgs {
            target: RunTarget::Nro(nro_path),
            cpu: Some(CpuBackend::VerifyBase),
            sd_dir: Some(sd_ver.clone()),
            argv: None,
            max_steps: Some(NonZeroU64::new(100_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: true,
            log: RunLogArgs::default(),
        };
        let ver_out = run_nro(&ver_args, Ok(None)).unwrap();
        assert_eq!(ver_out.exit_code, ExitCode::SUCCESS);
        let ver_json = ver_out.text;
        assert!(ver_json.contains("\"cpu_backend\":\"verify-base\",\"fastmem\":false"));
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
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();

            // Verify boot-once `hid` and `time` shared memory landed under HleService(0).
            let mut hid_readback = vec![0u8; viberden_hos::services::HID_SHARED_MEMORY_SIZE];
            host.read_physical_bytes(booted.hid_shmem_paddr, &mut hid_readback)
                .unwrap();
            assert_eq!(
                hid_readback,
                viberden_hos::services::encode_hid_shared_memory()
            );
            let mut time_readback = vec![0u8; TIME_SHARED_MEMORY_SIZE];
            host.read_physical_bytes(booted.time_shmem_paddr, &mut time_readback)
                .unwrap();
            assert_eq!(
                time_readback,
                SessionClock::new().encode_shared_memory().unwrap()
            );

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

    type TestEnv<'h> =
        HostCpuMemoryAdapter<'h, PublishedTranslator, super::DynamicGpuProducerLander>;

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
        let (outcome, _gpu_diag) = run_with_dual_hosts(TEST_DRAM_BYTES, |host_a, host_b| {
            execute_verify_dual_cpu_on_hosts(
                host_a,
                host_b,
                &GuestImage::Nro(&nro_bytes),
                Platform::Switch1,
                DramLayout::Gb4,
                &PolicySet::default(),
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
        let (matched, _gpu_diag) = run_with_dual_hosts(TEST_DRAM_BYTES, |host_a, host_b| {
            execute_verify_dual_cpu_on_hosts(
                host_a,
                host_b,
                &GuestImage::Nro(&nro_bytes),
                Platform::Switch1,
                DramLayout::Gb4,
                &PolicySet::default(),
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
        let (report, _gpu_diag) = run_with_single_host(TEST_DRAM_BYTES, |host| {
            execute_single_cpu_on_host(
                host,
                &GuestImage::Nro(&nro_bytes),
                Platform::Switch1,
                DramLayout::Gb4,
                &PolicySet::default(),
                None,
                100_000,
                0,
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
                target: RunTarget::Nro(sysinfo_path),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(100_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap();
        assert_eq!(sysinfo_out.exit_code, ExitCode::SUCCESS);
        assert!(sysinfo_out.text.contains("stop_reason: process_exited\n"));
        assert!(
            sysinfo_out
                .text
                .contains(&format!("debug[0]: {MICRO_NRO_SYSINFO_DEBUG_MSG}\n"))
        );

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
                target: RunTarget::Nro(nxdiag_path),
                cpu: Some(CpuBackend::Interp),
                sd_dir: Some(sd_dir.clone()),
                argv: None,
                max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap();
        assert_eq!(nxdiag_out.exit_code, ExitCode::SUCCESS);
        assert!(nxdiag_out.text.contains("stop_reason: process_exited\n"));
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
                target: RunTarget::Nro(mt_path),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap();
        assert_eq!(mt_out.exit_code, ExitCode::SUCCESS);
        assert!(mt_out.text.contains("stop_reason: process_exited\n"));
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
                    target: RunTarget::Nro(sysinfo_path.clone()),
                    cpu: Some(backend),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(100_000).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: true,
                    log: RunLogArgs::default(),
                },
                Ok(None),
            )
            .unwrap();
            assert_eq!(out.exit_code, ExitCode::SUCCESS);
            assert!(out.text.contains("\"stop_reason\":\"process_exited\""));
            assert!(
                out.text
                    .contains(&format!("\"{MICRO_NRO_SYSINFO_DEBUG_MSG}\""))
            );
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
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
                    target: RunTarget::Nro(nxdiag_path.clone()),
                    cpu: Some(backend),
                    sd_dir: Some(sd_dir.clone()),
                    argv: None,
                    max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: true,
                    log: RunLogArgs::default(),
                },
                Ok(None),
            )
            .unwrap();
            assert_eq!(out.exit_code, ExitCode::SUCCESS);
            assert!(out.text.contains("\"stop_reason\":\"process_exited\""));
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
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
                    target: RunTarget::Nro(mt_path.clone()),
                    cpu: Some(backend),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: true,
                    log: RunLogArgs::default(),
                },
                Ok(None),
            )
            .unwrap();
            assert_eq!(out.exit_code, ExitCode::SUCCESS);
            assert!(out.text.contains("\"stop_reason\":\"process_exited\""));
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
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
            released_physical: Vec::new(),
        };
        assert!(translator.prepare_batch(&regressed).is_err());

        // Same epoch with empty VA updates is a valid no-op batch.
        let noop_same = MappingChangeBatch {
            new_epoch: MappingEpoch::new(5),
            physical_stamps: Vec::new(),
            va_updates: Vec::new(),
            released_physical: Vec::new(),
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
            released_physical: Vec::new(),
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
            released_physical: Vec::new(),
        };
        assert!(translator.prepare_batch(&ok_unmap).is_ok());

        let overflow_unmap = MappingChangeBatch {
            new_epoch: MappingEpoch::new(6),
            physical_stamps: Vec::new(),
            va_updates: vec![VaMappingUpdate::Unmap {
                va_start: GuestVAddr::new(u64::MAX),
                len: ByteLen::new(0x1000),
            }],
            released_physical: Vec::new(),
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
            released_physical: Vec::new(),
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
            released_physical: Vec::new(),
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
            released_physical: Vec::new(),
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
        let host = create_host_memory(TEST_DRAM_BYTES).unwrap();
        {
            let mut publisher = HostMappingPublisher::new(&host);
            let booted = boot_nro_guest(
                &build_full_exercise_nro(),
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            let stack_va = booted.plan.stack_base_va;
            let code_va = booted.plan.nro_plan.segments[0].va;
            let mut env =
                super::HostRunnerEnv::new(&host, 19_200_000, std::rc::Rc::new(RefCell::new(None)))
                    .unwrap();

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

            assert_host_runner_env_cache_and_ticks(&mut env, code_va, stack_va);
        }
        teardown_host_memory(&host).unwrap();
    }

    fn assert_host_runner_env_cache_and_ticks(
        env: &mut super::HostRunnerEnv<'_>,
        code_va: GuestVAddr,
        stack_va: GuestVAddr,
    ) {
        use viberden_hos::runner::{GuestRunnerEnv, IcacheDrain};
        use viberden_types::{DataCacheOp, InstructionCacheOp};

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

        // Ticks, ticks_executed, and CNTPCT_EL0.
        env.set_ticks_remaining(42);
        assert_eq!(env.ticks_remaining(), 42);
        env.add_ticks(10);
        assert_eq!(env.ticks_executed(), 10);
        env.set_cntpct_el0(12_345);
        assert_eq!(env.cntpct_el0(), 12_345);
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
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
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
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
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
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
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
            DramLayout::Gb4,
            TEST_DRAM_BYTES,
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
            clock: viberden_hos::runner::StepClock::default(),
            clock_config: viberden_hos::RunnerConfig::default(),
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

        // `resolve_run_config`: rejects unknown policy key; accepts None.
        let default_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("test.nro")),
            cpu: None,
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(100).unwrap()),
            platform: None,
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        assert!(resolve_run_config(&default_args, Ok(None)).is_ok());
        assert!(
            resolve_run_config(
                &default_args,
                Ok(Some(String::from("nonexistent.policy=1")))
            )
            .is_err()
        );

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
        let resolved = ResolvedRunConfig {
            cpu: CpuBackend::VerifyBase,
            platform: Platform::Switch1,
            dram_layout: DramLayout::Gb4,
            policies: PolicySet::default(),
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
        let err_str = super::format_divergence_error(&resolved, "<memory>", &div);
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
        use viberden_hos::result::ResultCode;
        use viberden_hos::runner::RunReport;
        use viberden_hos::svc::BreakEvent;

        let resolved = ResolvedRunConfig {
            cpu: CpuBackend::VerifyBase,
            platform: Platform::Switch1,
            dram_layout: DramLayout::Gb4,
            policies: PolicySet::default(),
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

        let oom_raw = ResultCode::KERNEL_OUT_OF_MEMORY.raw();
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
                    payload_u32: None,
                },
                BreakEvent {
                    reason: 4,
                    address: 5,
                    size: 4,
                    payload_u32: Some(oom_raw),
                },
                BreakEvent {
                    reason: 7,
                    address: 8,
                    size: 9,
                    payload_u32: None,
                },
            ],
            service_gaps,
            gpu_counters: viberden_hos::HeadlessGpuCounters {
                vi_queued_frames: 7,
                vi_displayed_frames: 0,
                nvdrv_gpfifo_submits_rejected: 3,
                nvdrv_gpfifo_entries_rejected: 11,
            },
        };
        let json = super::format_run_report_json(
            &resolved,
            "<memory>",
            &report,
            true,
            None,
            None,
            super::JsonReportExtra {
                pl_shared_font: "synthetic",
                update_title_id: None,
                mod_report: None,
            },
        );
        assert!(json.contains("\"pl_shared_font\":\"synthetic\""));
        assert!(json.contains("\"svc_histogram\":{\"0x01\":2,\"0x1e\":5,\"0x27\":1}"));
        assert!(json.contains("\"debug_strings\":[\"a\",\"b\",\"c\"]"));
        assert!(json.contains(&format!(
            "\"break_events\":[{{\"reason\":1,\"address\":2,\"size\":3}},{{\"reason\":4,\"address\":5,\"size\":4,\"payload_u32\":{oom_raw},\"result_code\":\"1-104\"}},{{\"reason\":7,\"address\":8,\"size\":9}}]"
        )));
        assert!(json.contains(
            "\"gpu_diag\":{\"vi_mode\":\"headless-auto-recycle\",\"vi_queued_frames\":7,\"vi_displayed_frames\":0,\"nvdrv_gpfifo_submits_rejected\":3,\"nvdrv_gpfifo_entries_rejected\":11}"
        ));
        let text = super::format_run_report_text(&resolved, "<memory>", &report, true, None, None);
        assert!(text.contains(&format!(
            "break[1]: reason=0x4 addr=0x5 size=0x4 payload_u32=0x{oom_raw:08x} result_code=1-104\n"
        )));
        assert!(text.contains(
            "gpu_diag: vi_mode=headless-auto-recycle vi_queued_frames=7 vi_displayed_frames=0 nvdrv_gpfifo_submits_rejected=3 nvdrv_gpfifo_entries_rejected=11\n"
        ));

        assert_gpu_and_romfs_diag_formatting(&resolved, &report);
        assert!(json.contains("\"entries\":[{\"kind\":"));
        assert!(!json.contains("\"entries\":[,"));
        assert!(!json.contains("}{\"kind\":"));
        assert!(json.contains("\"not_compared\":[{\"field\":"));
        assert!(!json.contains("\"not_compared\":[,"));
        assert!(!json.contains("}{\"field\":"));
    }

    fn assert_gpu_and_romfs_diag_formatting(
        resolved: &ResolvedRunConfig,
        report: &viberden_hos::runner::RunReport,
    ) {
        let mut gpu_diag = super::CliGpuExecDiagnostics::new(true);
        gpu_diag.record_ok(viberden_gpu_core::maxwell::SubmitStats {
            clears_3d: 2,
            draws_3d: 5,
            blits_2d: 1,
            blits_2d_cpu_fallback: 2,
            dma_copies: 3,
            dma_clears: 4,
            i2m_uploads: 6,
            compute_dispatches: 2,
            ..Default::default()
        });
        gpu_diag.pipelines_evicted = 4;
        gpu_diag.pipeline_cache_loaded = 1;
        gpu_diag.pipeline_cache_rebuilt = 2;
        gpu_diag.pipeline_cache_saved = 3;
        gpu_diag.pipeline_cache_save_errors = 1;
        gpu_diag.last_pipeline_cache_save_error = Some(String::from("disk full"));
        gpu_diag.shader_watchdog_reports = 2;
        gpu_diag.last_shader_watchdog =
            Some(String::from("pass=lower elapsed_ms=250 ir_nodes=9000"));
        gpu_diag.ssbo_probed_bytes = 512;
        gpu_diag.ssbo_alias_rejects = 3;
        gpu_diag.nvdec_submits = 4;
        gpu_diag.nvdec_errors = 1;
        gpu_diag.vic_submits = 5;
        gpu_diag.vic_errors = 2;
        gpu_diag.record_err(String::from("err_a\"quote\\slash"));
        gpu_diag.record_err(String::from("err_b"));
        gpu_diag.record_err(String::from("err_b"));
        let romfs_diag = super::CliRomFsDiagnostics {
            io_errors: 3,
            last_io_error: Some(String::from("read \"foo\\bar\" failed")),
            open_files: 16,
            evictions: 9,
        };
        let json_diag = super::format_run_report_json(
            resolved,
            "<memory>",
            report,
            false,
            Some(&gpu_diag),
            Some(&romfs_diag),
            super::JsonReportExtra {
                pl_shared_font: "host",
                update_title_id: Some(0x0100_0000_0000_24C8),
                mod_report: Some(crate::mods::ModLoadReport {
                    mods_loaded: 1,
                    romfs_files_overlaid: 2,
                    exefs_files_replaced: 3,
                    binary_patches_applied: 4,
                    mods_disabled: 0,
                }),
            },
        );
        assert!(json_diag.contains("\"pl_shared_font\":\"host\""));
        assert!(json_diag.contains("\"update_title_id\":\"0x01000000000024C8\""));
        assert!(json_diag.contains("\"mods\":{\"mods_loaded\":1,\"romfs_files_overlaid\":2,\"exefs_files_replaced\":3,\"binary_patches_applied\":4}"));
        assert!(json_diag.contains(
            "\"gpu_diag\":{\"vi_mode\":\"headless-auto-recycle\",\"vi_queued_frames\":7,\"vi_displayed_frames\":0,\"nvdrv_gpfifo_submits_rejected\":3,\"nvdrv_gpfifo_entries_rejected\":11,\"vk_validation\":true,\"submits_ok\":1,\"clears_3d\":2,\"draws_3d\":5,\"blits_2d\":1,\"blits_2d_cpu_fallback\":2,\"dma_ops\":7,\"i2m_uploads\":6,\"compute_dispatches\":2,\"pipelines_evicted\":4,\"pipeline_cache_loaded\":1,\"pipeline_cache_rebuilt\":2,\"pipeline_cache_saved\":3,\"pipeline_cache_save_errors\":1,\"shader_watchdog_reports\":2,\"failed_shader_dump_errors\":0,\"ssbo_probed_bytes\":512,\"ssbo_alias_rejects\":3,\"null_texture_bindings\":0,\"zero_cbuf_bindings\":0,\"oob_vertex_index_draws\":0,\"volatile_promotions\":0,\"epoch_fast_hits\":0,\"epoch_fallback_hits\":0,\"texture_verify_mismatches\":0,\"resident_rt_hits\":0,\"resident_rt_misses\":0,\"resident_rt_landings\":0,\"resident_rt_as_tex_hits\":0,\"resident_rt_feedback_copies\":0,\"resident_2d_blits\":0,\"rt_verify_mismatches\":0,\"rt_verify_skipped\":0,\"nvdec_submits\":4,\"nvdec_errors\":1,\"vic_submits\":5,\"vic_errors\":2,\"last_shader_watchdog\":\"pass=lower elapsed_ms=250 ir_nodes=9000\",\"last_pipeline_cache_save_error\":\"disk full\",\"exec_errors_overflow\":0,\"exec_errors\":[{\"detail\":\"err_a\\\"quote\\\\slash\",\"count\":1},{\"detail\":\"err_b\",\"count\":2}]}"
        ));
        assert!(json_diag.contains(
            "\"romfs_diag\":{\"romfs_io_errors\":3,\"romfs_open_files\":16,\"romfs_evictions\":9,\"romfs_last_io_error\":\"read \\\"foo\\\\bar\\\" failed\"}"
        ));
        let text_diag = super::format_run_report_text(
            resolved,
            "<memory>",
            report,
            false,
            Some(&gpu_diag),
            Some(&romfs_diag),
        );
        assert!(text_diag.contains(
            "gpu_diag: vi_mode=headless-auto-recycle vi_queued_frames=7 vi_displayed_frames=0 nvdrv_gpfifo_submits_rejected=3 nvdrv_gpfifo_entries_rejected=11 vk_validation=true submits_ok=1 clears_3d=2 draws_3d=5 blits_2d=1 blits_2d_cpu_fallback=2 dma_ops=7 i2m_uploads=6 compute_dispatches=2 pipelines_evicted=4 pipeline_cache_loaded=1 pipeline_cache_rebuilt=2 pipeline_cache_saved=3 pipeline_cache_save_errors=1 shader_watchdog_reports=2 failed_shader_dump_errors=0 ssbo_probed_bytes=512 ssbo_alias_rejects=3 null_texture_bindings=0 zero_cbuf_bindings=0 oob_vertex_index_draws=0 volatile_promotions=0 epoch_fast_hits=0 epoch_fallback_hits=0 texture_verify_mismatches=0 resident_rt_hits=0 resident_rt_misses=0 resident_rt_landings=0 resident_rt_as_tex_hits=0 resident_rt_feedback_copies=0 resident_2d_blits=0 rt_verify_mismatches=0 rt_verify_skipped=0 nvdec_submits=4 nvdec_errors=1 vic_submits=5 vic_errors=2 exec_errors_overflow=0\n"
        ));
        assert!(text_diag.contains("last_pipeline_cache_save_error: disk full\n"));
        assert!(
            text_diag.contains("last_shader_watchdog: pass=lower elapsed_ms=250 ir_nodes=9000\n")
        );
        assert!(text_diag.contains("gpu_exec_error: count=1 detail=err_a\"quote\\slash\n"));
        assert!(text_diag.contains("gpu_exec_error: count=2 detail=err_b\n"));
        assert!(
            text_diag
                .contains("romfs_diag: romfs_io_errors=3 romfs_open_files=16 romfs_evictions=9\n")
        );
        assert!(text_diag.contains("romfs_last_io_error: read \"foo\\bar\" failed\n"));
    }

    #[test]
    fn format_run_report_omits_last_diagnostics_when_counts_are_zero() {
        use std::collections::BTreeMap;
        use viberden_hos::ipc::ServiceGapReport;
        use viberden_hos::runner::RunReport;

        let resolved = ResolvedRunConfig {
            cpu: CpuBackend::Interp,
            platform: Platform::Switch1,
            dram_layout: DramLayout::Gb4,
            policies: PolicySet::default(),
        };
        let report = RunReport {
            stop_reason: StopReason::ProcessExited,
            total_steps: 1,
            total_ticks: 1,
            svc_histogram: BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: ServiceGapReport::default(),
            gpu_counters: viberden_hos::runner::HeadlessGpuCounters::default(),
        };
        let mut zero_gpu = super::CliGpuExecDiagnostics::new(false);
        zero_gpu.pipelines_evicted = 9;
        zero_gpu.shader_watchdog_reports = 5;
        zero_gpu.last_shader_watchdog = Some(String::from("stale"));
        zero_gpu.ssbo_probed_bytes = 99;
        zero_gpu.ssbo_alias_rejects = 7;
        let fresh_sink = viberden_gpu_vk::VkMaxwell3dSink::new(
            viberden_gpu_vk::VkMaxwell3dSinkConfig::default(),
        );
        let fresh_compute = viberden_gpu_vk::VkKeplerComputeSink::new(
            viberden_gpu_vk::VkKeplerComputeSinkConfig::default(),
        );
        zero_gpu.sync_sink_diag(&fresh_sink, &fresh_compute);
        assert_eq!(zero_gpu.pipelines_evicted, 0);
        assert_eq!(zero_gpu.pipeline_cache_loaded, 0);
        assert_eq!(zero_gpu.pipeline_cache_rebuilt, 0);
        assert_eq!(zero_gpu.pipeline_cache_saved, 0);
        assert_eq!(zero_gpu.pipeline_cache_save_errors, 0);
        assert!(zero_gpu.last_pipeline_cache_save_error.is_none());
        assert_eq!(zero_gpu.shader_watchdog_reports, 0);
        assert_eq!(zero_gpu.last_shader_watchdog, None);
        assert_eq!(zero_gpu.ssbo_probed_bytes, 0);
        assert_eq!(zero_gpu.ssbo_alias_rejects, 0);
        zero_gpu.last_shader_watchdog = Some(String::from("ignored_when_zero"));
        zero_gpu.last_pipeline_cache_save_error = Some(String::from("ignored_when_zero"));
        let zero_romfs = super::CliRomFsDiagnostics {
            io_errors: 0,
            last_io_error: Some(String::from("ignored_when_zero")),
            open_files: 2,
            evictions: 0,
        };
        let json_zero = super::format_run_report_json(
            &resolved,
            "<memory>",
            &report,
            false,
            Some(&zero_gpu),
            Some(&zero_romfs),
            super::JsonReportExtra {
                pl_shared_font: "synthetic",
                update_title_id: None,
                mod_report: None,
            },
        );
        assert!(json_zero.contains(
            "\"romfs_diag\":{\"romfs_io_errors\":0,\"romfs_open_files\":2,\"romfs_evictions\":0}"
        ));
        assert!(!json_zero.contains("last_shader_watchdog"));
        assert!(!json_zero.contains("last_pipeline_cache_save_error"));
        assert!(!json_zero.contains("romfs_last_io_error"));
        let text_zero = super::format_run_report_text(
            &resolved,
            "<memory>",
            &report,
            false,
            Some(&zero_gpu),
            Some(&zero_romfs),
        );
        assert!(
            text_zero
                .contains("romfs_diag: romfs_io_errors=0 romfs_open_files=2 romfs_evictions=0\n")
        );
        assert!(!text_zero.contains("last_shader_watchdog"));
        assert!(!text_zero.contains("last_pipeline_cache_save_error"));
        assert!(!text_zero.contains("romfs_last_io_error"));
    }

    #[test]
    fn w27_d1_b2_pipeline_cache_root_and_containment() {
        assert_eq!(super::default_pipeline_cache_path(None, None, None), None);
        assert_eq!(super::fnv1a_64_bytes(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(super::fnv1a_64_bytes(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(super::classify_present_teardown_vl_error(0), None);
        assert!(super::classify_present_teardown_vl_error(1).is_some());
        assert_eq!(
            super::host_private_pipeline_cache_root_from(Some(std::ffi::OsStr::new("")), None),
            None
        );
        assert_eq!(
            super::host_private_pipeline_cache_root_from(
                None,
                Some(std::ffi::OsStr::new("/home/u"))
            ),
            Some(
                PathBuf::from("/home/u")
                    .join(".cache")
                    .join("viberden")
                    .join("pipeline-cache")
            )
        );
        assert_eq!(
            super::host_private_pipeline_cache_root_from(
                Some(std::ffi::OsStr::new("/xdg-cache")),
                Some(std::ffi::OsStr::new("/home/u"))
            ),
            Some(
                PathBuf::from("/xdg-cache")
                    .join("viberden")
                    .join("pipeline-cache")
            )
        );
        #[cfg(windows)]
        assert_eq!(
            super::host_private_pipeline_cache_root_from(
                Some(std::ffi::OsStr::new("C:\\AppData")),
                None
            ),
            Some(
                PathBuf::from("C:\\AppData")
                    .join("VibeRden")
                    .join("pipeline-cache")
            )
        );
        #[cfg(not(windows))]
        assert_eq!(
            super::host_private_pipeline_cache_root_from(
                Some(std::ffi::OsStr::new("/var/cache")),
                None
            ),
            Some(
                PathBuf::from("/var/cache")
                    .join("viberden")
                    .join("pipeline-cache")
            )
        );
        assert!(
            super::host_private_pipeline_cache_root()
                .as_ref()
                .is_some_and(|p| p.is_absolute())
        );
        let sd_probe = std::env::temp_dir().join("viberden_w27_d1_b2_sd_probe");
        let resolved_pcache =
            super::default_pipeline_cache_path(Some(&sd_probe), None, None).unwrap();
        assert!(!resolved_pcache.starts_with(&sd_probe));
        assert_eq!(
            resolved_pcache.file_name().and_then(|s| s.to_str()),
            Some("maxwell3d.vkcache")
        );
        // Host cache root pointed inside sd_dir, save_dir, or nand_dir MUST fail closed (None).
        let save_probe = std::env::temp_dir().join("viberden_w27_d1_b2_save_probe");
        let nand_probe = std::env::temp_dir().join("viberden_w27_d1_b2_nand_probe");
        assert_eq!(
            super::resolve_private_pipeline_cache_path(
                &sd_probe,
                &[&save_probe, &nand_probe],
                &sd_probe.join("nested"),
            ),
            None
        );
        assert_eq!(
            super::resolve_private_pipeline_cache_path(
                &sd_probe,
                &[&save_probe, &nand_probe],
                &save_probe.join("nested"),
            ),
            None
        );
        assert_eq!(
            super::resolve_private_pipeline_cache_path(
                &sd_probe,
                &[&save_probe, &nand_probe],
                &nand_probe.join("nested"),
            ),
            None
        );
    }

    #[test]
    fn physical_allocator_coalesces_adjacent_frees_and_rejects_overlaps_and_bad_args() {
        use viberden_types::GuestPAddr;

        let mut alloc = super::PhysicalAllocator::new(0x4000);
        let a = alloc.alloc(ByteLen::new(0x1000)).unwrap();
        let b = alloc.alloc(ByteLen::new(0x1000)).unwrap();
        let c = alloc.alloc(ByteLen::new(0x1000)).unwrap();
        let d = alloc.alloc(ByteLen::new(0x1000)).unwrap();
        assert_eq!(
            (a.get(), b.get(), c.get(), d.get()),
            (0x0000, 0x1000, 0x2000, 0x3000)
        );
        assert_eq!(alloc.alloc(ByteLen::new(0x1000)), None);

        // Reject invalid frees: zero len, unaligned addr/len, out-of-bounds.
        assert!(!alloc.free(GuestPAddr::new(0x0000), ByteLen::ZERO));
        assert!(!alloc.free(GuestPAddr::new(0x0001), ByteLen::new(0x1000)));
        assert!(!alloc.free(GuestPAddr::new(0x0000), ByteLen::new(0x0500)));
        assert!(!alloc.free(GuestPAddr::new(0x4000), ByteLen::new(0x1000)));
        assert!(!alloc.free(GuestPAddr::new(0x3000), ByteLen::new(0x2000)));

        // Free `a` and `c` (non-adjacent), then reject double-free / partial overlap.
        assert!(alloc.free(a, ByteLen::new(0x1000)));
        assert!(alloc.free(c, ByteLen::new(0x1000)));
        assert!(!alloc.free(a, ByteLen::new(0x1000)));
        assert!(!alloc.free(a, ByteLen::new(0x2000)));
        assert!(!alloc.free(b, ByteLen::new(0x2000)));

        // Freeing `b` between `a` and `c` coalesces all three into `[0x0000, 0x3000)`.
        assert!(alloc.free(b, ByteLen::new(0x1000)));
        assert_eq!(alloc.alloc(ByteLen::new(0x3000)), Some(GuestPAddr::new(0)));
        assert_eq!(alloc.alloc(ByteLen::new(0x1000)), None);

        // Freeing everything restores full `[0x0000, 0x4000)` capacity.
        assert!(alloc.free(GuestPAddr::new(0), ByteLen::new(0x3000)));
        assert!(alloc.free(d, ByteLen::new(0x1000)));
        assert_eq!(alloc.alloc(ByteLen::new(0x4000)), Some(GuestPAddr::new(0)));
        assert_eq!(alloc.free_ranges.len(), 0);
    }

    #[test]
    fn compute_application_memory_cap_enforces_reserve_and_exact_alignments() {
        use viberden_hos::homebrew::HomebrewBootConfig;
        use viberden_hos::loader::nro_fixture::micro_nro_sysinfo_debug;
        use viberden_hos::loader::{NroImage, plan_nro_load};
        use viberden_hw_spec::PlatformFacts;

        let raw = micro_nro_sysinfo_debug().unwrap();
        let image = NroImage::parse(&raw).unwrap();
        let boot_cfg = HomebrewBootConfig::default();
        let mut pre_plan = plan_nro_load(&image, boot_cfg.code_base_va).unwrap();
        // Use a non-page-aligned `total_size` so `nro_span` rounding is exercised directly.
        pre_plan.total_size = ByteLen::new(0x3001);
        let code_region_size = ByteLen::new(0x10_0000);
        // Fixed boot = seg_sum (0x4000) + tramp (0x1000) + config (0x10_0000 - 0x4000 - 0x1000)
        //            + stack (1 MiB) + tls (4 KiB) + hid (256 KiB) + time (4 KiB) + pl (17 MiB)
        //            + reserve (4 MiB) = 0x0174_2000.
        // Setting DRAM = 0x0174_2000 + 4 MiB sits right on the 2-MiB boundary so any misrounding of
        // `nro_span` or `DYNAMIC_BOOT_RESERVE_BYTES` changes the resulting cap.
        let cap_small = super::compute_application_memory_cap(
            0x0064_2000 + (super::PL_SHARED_MEMORY_SIZE as u64) + 4 * 1024 * 1024,
            PlatformFacts::SWITCH1,
            DramLayout::Gb4,
            &pre_plan,
            code_region_size,
            &boot_cfg,
        )
        .unwrap();
        assert_eq!(cap_small, ByteLen::new(4 * 1024 * 1024));

        // With 4 GiB DRAM, cap is clamped to `platform_limit` (0xCD50_0000) rounded down to 2 MiB
        // (`0xCD40_0000`), exercising the `aligned_platform_limit` mask.
        let cap_clamped = super::compute_application_memory_cap(
            4 * 1024 * 1024 * 1024,
            PlatformFacts::SWITCH1,
            DramLayout::Gb4,
            &pre_plan,
            code_region_size,
            &boot_cfg,
        )
        .unwrap();
        assert_eq!(cap_clamped, ByteLen::new(0xCD40_0000));
    }

    #[test]
    fn e2e_b1_libnx_initheap_passes_in_interp_dynarmic_and_verify_base() {
        use viberden_hos::loader::nro_fixture::micro_nro_libnx_initheap;

        let tmp = RunTempDir::new("w3d_b1_initheap");
        let nro_bytes = micro_nro_libnx_initheap().unwrap();
        let nro_path = tmp.0.join("initheap.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();

        let backends: &[CpuBackend] = {
            #[cfg(feature = "dynarmic")]
            {
                &[
                    CpuBackend::Interp,
                    CpuBackend::Dynarmic,
                    CpuBackend::VerifyBase,
                ]
            }
            #[cfg(not(feature = "dynarmic"))]
            {
                &[CpuBackend::Interp]
            }
        };

        for &backend in backends {
            let out = run_nro(
                &RunArgs {
                    target: RunTarget::Nro(nro_path.clone()),
                    cpu: Some(backend),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(100_000).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: true,
                    log: RunLogArgs::default(),
                },
                Ok(None),
            )
            .unwrap();
            assert_eq!(out.exit_code, ExitCode::SUCCESS, "backend={backend:?}");
            assert!(
                out.text.contains("\"stop_reason\":\"process_exited\""),
                "backend={backend:?} out={}",
                out.text
            );
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
            }
        }
    }

    #[test]
    fn e2e_b2_heap_shrink_reuse_exceeds_dram_capacity_with_zero_stale_data() {
        use viberden_hos::loader::nro_fixture::micro_nro_heap_shrink_reuse;

        let nro_bytes = micro_nro_heap_shrink_reuse().unwrap();
        let dram_64_mib: u64 = 64 * 1024 * 1024;
        let backends: &[CpuBackend] = {
            #[cfg(feature = "dynarmic")]
            {
                &[
                    CpuBackend::Interp,
                    CpuBackend::Dynarmic,
                    CpuBackend::VerifyBase,
                ]
            }
            #[cfg(not(feature = "dynarmic"))]
            {
                &[CpuBackend::Interp]
            }
        };

        for &backend in backends {
            let args = RunArgs {
                target: RunTarget::Nro(PathBuf::from("heap_shrink_reuse.nro")),
                cpu: Some(backend),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: true,
                log: RunLogArgs::default(),
            };
            let resolved = resolve_run_config(&args, Ok(None)).unwrap();
            let out = run_nro_bytes(
                &args,
                &resolved,
                &nro_bytes,
                Box::new(MemorySdFs::new()),
                "<memory>",
                dram_64_mib,
            )
            .unwrap();
            assert_eq!(out.exit_code, ExitCode::SUCCESS, "backend={backend:?}");
            assert!(
                out.text.contains("\"stop_reason\":\"process_exited\""),
                "backend={backend:?} out={}",
                out.text
            );
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
            }
        }
    }

    const fn available_test_backends() -> &'static [CpuBackend] {
        #[cfg(feature = "dynarmic")]
        {
            &[
                CpuBackend::Interp,
                CpuBackend::Dynarmic,
                CpuBackend::VerifyBase,
            ]
        }
        #[cfg(not(feature = "dynarmic"))]
        {
            &[CpuBackend::Interp]
        }
    }

    fn run_nro_json_with_steps(
        nro_path: &std::path::Path,
        backend: CpuBackend,
        max_steps: u64,
    ) -> super::RunCommandOutput {
        run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path.to_path_buf()),
                cpu: Some(backend),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(max_steps).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: true,
                log: RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap()
    }

    #[test]
    fn e2e_b3_max_steps_matches_exact_pc_and_suppresses_overshoot_svc_across_all_modes() {
        use viberden_hos::loader::nro_fixture::{
            micro_nro_long_block_then_exit, micro_nro_max_steps_block_tail,
        };

        let tmp = RunTempDir::new("w3d_b3_max_steps");
        let tail_path = tmp.0.join("block_tail.nro");
        fs::write(&tail_path, micro_nro_max_steps_block_tail().unwrap()).unwrap();
        let long_path = tmp.0.join("long_block.nro");
        fs::write(&long_path, micro_nro_long_block_then_exit(80).unwrap()).unwrap();

        for &backend in available_test_backends() {
            // 1. Short block tail with `--max-steps 2`: StepLimitReached, total_steps == 2, no 0x07.
            let out_short = run_nro_json_with_steps(&tail_path, backend, 2);
            assert_eq!(
                out_short.exit_code,
                ExitCode::FAILURE,
                "backend={backend:?}"
            );
            assert!(
                out_short
                    .text
                    .contains("\"stop_reason\":\"step_limit_reached\"")
            );
            assert!(out_short.text.contains("\"total_steps\":2,"));
            assert!(!out_short.text.contains("\"0x07\""));

            // 2. Long straight-line block (80 NOPs + svcExitProcess) with `--max-steps 70`.
            let out_long = run_nro_json_with_steps(&long_path, backend, 70);
            assert_eq!(out_long.exit_code, ExitCode::FAILURE, "backend={backend:?}");
            assert!(
                out_long
                    .text
                    .contains("\"stop_reason\":\"step_limit_reached\"")
            );
            assert!(out_long.text.contains("\"total_steps\":70,"));
            assert!(!out_long.text.contains("\"0x07\""));

            // 3. Exact budget (`--max-steps 5` = B +0x80 + 3 NOPs + svcExitProcess): ProcessExited.
            let out_exact = run_nro_json_with_steps(&tail_path, backend, 5);
            assert_eq!(
                out_exact.exit_code,
                ExitCode::SUCCESS,
                "backend={backend:?}"
            );
            assert!(
                out_exact
                    .text
                    .contains("\"stop_reason\":\"process_exited\"")
            );
            assert!(out_exact.text.contains("\"0x07\":1"));
        }
    }

    #[cfg(feature = "dynarmic")]
    fn assert_b4_dynarmic_text_and_json_coherence(
        nro_path: &std::path::Path,
        cpu: Option<CpuBackend>,
        env_policy: Option<&str>,
    ) {
        for json in [false, true] {
            let out = run_nro(
                &RunArgs {
                    target: RunTarget::Nro(nro_path.to_path_buf()),
                    cpu,
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(100_000).unwrap()),
                    platform: None,
                    platform_explicit: false,
                    no_config: false,
                    json,
                    log: RunLogArgs::default(),
                },
                Ok(env_policy.map(str::to_owned)),
            )
            .unwrap();
            assert_eq!(out.exit_code, ExitCode::SUCCESS);
            assert!(out.text.contains("cpu_backend=dynarmic-base(env)"));
            if json {
                assert!(out.text.contains("\"cpu_backend\":\"dynarmic\""));
            } else {
                assert!(out.text.contains("cpu_backend=dynarmic "));
            }
        }
    }

    #[test]
    fn b4_unified_cli_and_env_policy_resolution_coherence_and_conflicts() {
        use viberden_hos::loader::nro_fixture::micro_nro_sysinfo_debug;

        let base_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("test.nro")),
            cpu: None,
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(100_000).unwrap()),
            platform: None,
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };

        // 1. Defaults: Switch1, Interp, Gb4, cpu_backend=interp(default).
        let def = resolve_run_config(&base_args, Ok(None)).unwrap();
        assert_eq!(def.cpu, CpuBackend::Interp);
        assert_eq!(def.platform, Platform::Switch1);
        assert_eq!(def.dram_layout, DramLayout::Gb4);
        assert!(
            def.policies
                .format_effective_log()
                .contains("cpu_backend=interp(default)")
        );

        // 2. Conflicting `--cpu interp` + `VIBERDEN_POLICY=cpu_backend=dynarmic-base` rejected.
        let conflict_args = RunArgs {
            cpu: Some(CpuBackend::Interp),
            ..base_args.clone()
        };
        let conflict_err = resolve_run_config(
            &conflict_args,
            Ok(Some(String::from("cpu_backend=dynarmic-base"))),
        )
        .unwrap_err();
        assert!(conflict_err.contains("conflict"), "got: {conflict_err}");

        // 3. Unimplemented `cpu_backend` and Phase 2 GPU policies rejected fail-closed.
        for bad_policy in [
            "cpu_backend=dynarmic-fast",
            "cpu_backend=dynarmic-arm64",
            "cpu_backend=verify-fast",
            "gpu_threading=split",
            "read_trap=verify",
            "present_filter=lanczos",
        ] {
            assert!(
                resolve_run_config(&base_args, Ok(Some(String::from(bad_policy)))).is_err(),
                "expected fail-closed rejection for {bad_policy}"
            );
        }

        // 4. `memory_layout=12gb` rejected on Switch 1 & accepted on `--platform switch2`.
        let err_12gb_sw1 =
            resolve_run_config(&base_args, Ok(Some(String::from("memory_layout=12gb"))))
                .unwrap_err();
        assert!(err_12gb_sw1.contains("incompatible"), "got: {err_12gb_sw1}");

        let sw2_args = RunArgs {
            platform: Some(Platform::Switch2),
            ..base_args.clone()
        };
        let ok_12gb_sw2 =
            resolve_run_config(&sw2_args, Ok(Some(String::from("memory_layout=12gb")))).unwrap();
        assert_eq!(ok_12gb_sw2.platform, Platform::Switch2);
        assert_eq!(ok_12gb_sw2.dram_layout, DramLayout::Gb12);

        // 5. Dynarmic & verify-base CLI/env reconciliation and coherent text + JSON output.
        #[cfg(feature = "dynarmic")]
        {
            let tmp = RunTempDir::new("w3d_b4_policy");
            let nro_path = tmp.0.join("sysinfo.nro");
            fs::write(&nro_path, micro_nro_sysinfo_debug().unwrap()).unwrap();

            assert_b4_dynarmic_text_and_json_coherence(&nro_path, Some(CpuBackend::Dynarmic), None);
            assert_b4_dynarmic_text_and_json_coherence(
                &nro_path,
                None,
                Some("cpu_backend=dynarmic-base"),
            );

            let vb_cfg = resolve_run_config(
                &RunArgs {
                    cpu: Some(CpuBackend::VerifyBase),
                    ..base_args.clone()
                },
                Ok(None),
            )
            .unwrap();
            assert_eq!(vb_cfg.cpu, CpuBackend::VerifyBase);
            assert_eq!(
                vb_cfg
                    .policies
                    .origin(viberden_policy::PolicyId::CpuBackend),
                viberden_policy::PolicyOrigin::EnvOrCli
            );
            assert!(
                vb_cfg
                    .policies
                    .format_effective_log()
                    .contains("cpu_backend=verify-base(env)")
            );
        }

        #[cfg(not(feature = "dynarmic"))]
        {
            let _ = micro_nro_sysinfo_debug().unwrap();
            assert!(
                resolve_run_config(
                    &base_args,
                    Ok(Some(String::from("cpu_backend=dynarmic-base")))
                )
                .is_err()
            );
        }
    }

    #[test]
    fn b4_explicit_cli_cpu_preserves_non_conflicting_env_policy() {
        let args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("dummy.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(1000).unwrap()),
            platform: None,
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        let preserved =
            resolve_run_config(&args, Ok(Some(String::from("memory_layout=4gb")))).unwrap();
        assert_eq!(preserved.cpu, CpuBackend::Interp);
        assert_eq!(preserved.dram_layout, DramLayout::Gb4);
        assert_eq!(
            preserved.policies.memory_layout_mode(),
            viberden_policy::MemoryLayoutMode::Gb4
        );
        assert_eq!(
            preserved
                .policies
                .origin(viberden_policy::PolicyId::CpuBackend),
            viberden_policy::PolicyOrigin::EnvOrCli
        );
    }

    #[test]
    fn abnormal_guest_stops_print_full_report_and_return_failure_exit_code() {
        use viberden_hos::loader::nro_fixture::{enc_brk, micro_nro_max_steps_block_tail};

        let tmp = RunTempDir::new("w3d_exit_codes");

        // 1. StepLimitReached via `run_cli`: full JSON report on stdout AND ExitCode::FAILURE.
        let tail_path = tmp.0.join("tail.nro");
        fs::write(&tail_path, micro_nro_max_steps_block_tail().unwrap()).unwrap();
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let code = crate::run_cli(
            &[
                String::from("run"),
                tail_path.to_string_lossy().into_owned(),
                String::from("--max-steps"),
                String::from("2"),
                String::from("--json"),
            ],
            Ok(None),
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, ExitCode::FAILURE);
        assert_eq!(stderr, b"");
        let out_str = String::from_utf8(stdout).unwrap();
        assert!(out_str.contains("\"stop_reason\":\"step_limit_reached\""));

        // 2. Breakpoint (`BRK #0x42`) via `run_cli`: full text report on stdout AND ExitCode::FAILURE.
        let (brk_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[enc_brk(0x0042)],
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0xC1; 32],
        })
        .unwrap();
        let brk_path = tmp.0.join("brk.nro");
        fs::write(&brk_path, &brk_bytes).unwrap();
        let (mut stdout_b, mut stderr_b) = (Vec::new(), Vec::new());
        let code_b = crate::run_cli(
            &[String::from("run"), brk_path.to_string_lossy().into_owned()],
            Ok(None),
            &mut stdout_b,
            &mut stderr_b,
        );
        assert_eq!(code_b, ExitCode::FAILURE);
        assert_eq!(stderr_b, b"");
        let out_b = String::from_utf8(stdout_b).unwrap();
        assert!(out_b.contains("stop_reason: breakpoint("));
        assert!(out_b.contains("imm=0x0042"));
    }

    #[test]
    fn w5b_physical_allocator_64k_align_and_publish_batch() {
        use super::*;

        let mut alloc = PhysicalAllocator::new(0x4_0000);
        assert_eq!(
            alloc.alloc(ByteLen::new(GUEST_PAGE_SIZE)),
            Some(GuestPAddr::new(0))
        );
        assert_eq!(
            alloc.alloc(ByteLen::new(FASTMEM_ALIGN_BYTES)),
            Some(GuestPAddr::new(0x1_0000))
        );
        assert_eq!(
            alloc.alloc(ByteLen::new(GUEST_PAGE_SIZE)),
            Some(GuestPAddr::new(0x1000))
        );
        assert_eq!(
            alloc.alloc(ByteLen::new(0x2_0000)),
            Some(GuestPAddr::new(0x2_0000))
        );
        assert!(!alloc.free_ranges.contains_key(&0x4_0000));

        let mut exact = PhysicalAllocator::new(FASTMEM_ALIGN_BYTES);
        assert_eq!(
            exact.alloc(ByteLen::new(FASTMEM_ALIGN_BYTES)),
            Some(GuestPAddr::new(0))
        );
        assert!(exact.free_ranges.is_empty());

        #[cfg(feature = "dynarmic")]
        {
            let host = create_host_memory_with_fastmem(0x20_0000).unwrap();
            let arena = host.fastmem_arena().expect("shared fastmem attached");
            let map_batch = MappingChangeBatch {
                new_epoch: MappingEpoch::new(1),
                va_updates: vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1_0000),
                    paddr: GuestPAddr::new(0x1_0000),
                    perms: MemoryPermission::READ_WRITE,
                }],
                physical_stamps: vec![(GuestPAddr::new(0x1_0000), ByteLen::new(0x1_0000))],
                released_physical: Vec::new(),
            };
            publish_batch_to_host(&host, &map_batch).unwrap();
            arena.write_committed(0x1_0000, &[0xAB; 4]).unwrap();
            let mut phys = [0_u8; 4];
            host.read_physical_bytes(GuestPAddr::new(0x1_0000), &mut phys)
                .unwrap();
            assert_eq!(phys, [0xAB; 4]);

            let unmap_batch = MappingChangeBatch {
                new_epoch: MappingEpoch::new(2),
                va_updates: vec![VaMappingUpdate::Unmap {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1_0000),
                }],
                physical_stamps: vec![(GuestPAddr::new(0x1_0000), ByteLen::new(0x1_0000))],
                released_physical: Vec::new(),
            };
            publish_batch_to_host(&host, &unmap_batch).unwrap();
            let mut check = [0_u8; 4];
            assert!(arena.read_committed(0x1_0000, &mut check).is_err());
            teardown_host_memory(&host).unwrap();
        }
    }

    #[test]
    fn w5b_allocate_nro_segment_paddrs_contiguous_and_non_contiguous() {
        use super::*;

        let host = create_host_memory(0x20_0000).unwrap();
        let mut pub_c = HostMappingPublisher::new(&host);
        assert_eq!(
            pub_c.alloc_physical(ByteLen::new(GUEST_PAGE_SIZE)),
            Some(GuestPAddr::new(0))
        );
        let boot_cfg = HomebrewBootConfig::default();
        let base_va = boot_cfg.code_base_va;
        let rodata = vec![0_u8; 0x1_0000];
        let (raw_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD420_0000],
            rodata: &rodata,
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0; 32],
        })
        .unwrap();
        let image = NroImage::parse(&raw_nro).unwrap();
        let kernel = KernelState::new(
            KernelConfig {
                page_table: PageTableConfig {
                    address_space_kind: AddressSpaceKind::Bit64,
                    platform: PlatformFacts::for_platform(Platform::Switch1),
                    dram_layout: DramLayout::Gb4,
                    code_range: RegionBounds::new(base_va, ByteLen::new(0x20_0000)),
                    max_regions: DEFAULT_MAX_VM_REGIONS,
                    application_memory_cap: Some(ByteLen::new(0x20_0000)),
                },
                handle_table_size: 16,
                max_kernel_objects: 32,
                max_threads: 4,
                program_id: TitleId::new(1),
                process_id: 1,
            },
            MappingEpochClock::new(),
        )
        .unwrap();
        let mut plan = plan_homebrew_boot(
            &image,
            kernel.page_table(),
            viberden_hos::handle_table::GuestHandle::from_raw(0x8001),
            &HomebrewBootConfig::default(),
        )
        .unwrap();
        // Contiguous 2-segment NRO (`.text` 4 KiB + `.rodata` 64 KiB = 68 KiB) aligns to `0x1_0000`.
        let paddrs = allocate_nro_segment_paddrs(&mut pub_c, &plan).unwrap();
        assert_eq!(paddrs[0], GuestPAddr::new(0x1_0000));
        assert_eq!(paddrs[1], GuestPAddr::new(0x1_1000));

        // Non-contiguous segments fall back to per-segment allocation (`.text` uses `0x1000`
        // prefix, `.rodata` aligns to `0x3_0000`).
        plan.nro_plan.segments[1].va =
            GuestVAddr::new(plan.nro_plan.segments[1].va.get() + GUEST_PAGE_SIZE);
        let paddrs_nc = allocate_nro_segment_paddrs(&mut pub_c, &plan).unwrap();
        assert_eq!(paddrs_nc[0], GuestPAddr::new(0x1000));
        assert_eq!(paddrs_nc[1], GuestPAddr::new(0x3_0000));
        teardown_host_memory(&host).unwrap();
    }

    fn build_interp_verify_session<'h>(
        host_a: &'h super::CliHostMemory,
        host_b: &'h super::CliHostMemory,
        raw_nro: &[u8],
    ) -> (
        super::VerifySession<'h, InterpA64, InterpA64>,
        viberden_types::KernelObjectHandle,
        std::sync::Arc<std::sync::Mutex<viberden_hos::services::ViState>>,
    ) {
        use std::collections::BTreeMap;
        use viberden_cpu_oracle::ComparePolicy;
        use viberden_hos::runner::{DEFAULT_QUANTUM_TICKS, PendingSvcWriteback, ThreadExecState};
        use viberden_hos::svc_abi::TlsSlotAllocator;

        let mut publisher = super::MirroringPublisher::new(host_a, host_b);
        let booted = boot_nro_guest(
            raw_nro,
            Platform::Switch1,
            DramLayout::Gb4,
            TEST_DRAM_BYTES,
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
            ref_core: InterpA64::new(),
            cand_core: InterpA64::new(),
            cpu_a,
            cpu_b,
            hle_a,
            hle_b,
            threads,
            active_thread: None,
            next_core_cursor: 0,
            tls_allocator: TlsSlotAllocator::with_initial_page(booted.plan.tls_va, 1),
            clock: viberden_hos::runner::StepClock::default(),
            clock_config: viberden_hos::RunnerConfig::default(),
            icache_scratch_a: Vec::new(),
            icache_scratch_b: Vec::new(),
            policy: ComparePolicy::x64_verify(),
        };
        (session, booted.main_thread, booted.vi_state)
    }

    fn run_guest_machine_vsync_wait(wait_nro: &[u8], timeout_ns: u64) -> super::RunReport {
        use std::rc::Rc;
        use viberden_memory_model::GuestMemoryAccess;

        let host_gm = create_host_memory(TEST_DRAM_BYTES).unwrap();
        let rep = {
            let mut pub_gm = HostMappingPublisher::new(&host_gm);
            let mut booted = boot_nro_guest(
                wait_nro,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut pub_gm,
            )
            .unwrap();
            let ev_obj = booted.kernel.create_event_object(false).unwrap();
            let ev_gh = booted.kernel.insert_ipc_handle(ev_obj).unwrap();
            booted
                .vi_state
                .lock()
                .unwrap()
                .register_vsync_event(ev_obj, 0);
            let handles_va = GuestVAddr::new(booted.plan.stack_top_va.get() - 16);
            let mut hle = host_gm.open_producer_view(WriterId::HleService(0)).unwrap();
            hle.write_bytes(
                handles_va,
                WriterId::HleService(0),
                &ev_gh.raw().to_le_bytes(),
            )
            .unwrap();
            drop(hle);
            let mut ctx = booted.plan.initial_context;
            let _ = ctx.set_gpr(1, handles_va.get());
            let _ = ctx.set_gpr(2, 1);
            let _ = ctx.set_gpr(3, timeout_ns);
            let facts = booted.kernel.platform();
            let wle = Rc::new(RefCell::new(None));
            let env = super::HostRunnerEnv::new(&host_gm, facts.cntfrq_hz, wle).unwrap();
            let mut machine = super::GuestMachine::new(
                InterpA64::new(),
                env,
                pub_gm,
                booted.kernel,
                booted.ipc,
                booted.main_thread,
                ctx,
                booted.plan.tls_va,
                super::RunnerConfig::default(),
            )
            .unwrap();
            let rep = machine.run_until_stop(32).unwrap();
            assert_eq!(
                machine.thread_state(booted.main_thread).unwrap().ctx.x[0],
                0
            );
            assert_eq!(
                machine.thread_state(booted.main_thread).unwrap().ctx.x[1],
                0
            );
            rep
        };
        teardown_host_memory(&host_gm).unwrap();
        rep
    }

    #[test]
    fn verify_session_and_guest_machine_wake_on_same_vsync_edge_finite_and_infinite_timeout() {
        use viberden_hos::loader::nro_fixture::enc_svc;
        use viberden_hos::services::VSYNC_INTERVAL_TICKS;
        use viberden_memory_model::GuestMemoryAccess;

        let (wait_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[enc_svc(0x18), enc_svc(0x07)],
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0xD1; 32],
        })
        .unwrap();

        // Test BOTH finite timeout (100 ms = 1_920_000 ticks > 1 VSync period) and infinite (-1).
        for timeout_ns in [100_000_000_u64, u64::MAX] {
            let gm_report = run_guest_machine_vsync_wait(&wait_nro, timeout_ns);

            let (host_a, host_b) = (
                create_host_memory(TEST_DRAM_BYTES).unwrap(),
                create_host_memory(TEST_DRAM_BYTES).unwrap(),
            );
            let vs_report = {
                let (mut session, main_h, vi_state) =
                    build_interp_verify_session(&host_a, &host_b, &wait_nro);
                let ev_obj = session.kernel.create_event_object(false).unwrap();
                let ev_gh = session.kernel.insert_ipc_handle(ev_obj).unwrap();
                vi_state.lock().unwrap().register_vsync_event(ev_obj, 0);
                let handles_va = GuestVAddr::new(session.threads[&main_h].ctx.sp - 16);
                let raw = ev_gh.raw().to_le_bytes();
                session
                    .hle_a
                    .write_bytes(handles_va, WriterId::HleService(0), &raw)
                    .unwrap();
                session
                    .hle_b
                    .write_bytes(handles_va, WriterId::HleService(0), &raw)
                    .unwrap();
                let _ = host_a.drain_write_log(|_| ControlFlow::Continue(()));
                let _ = host_b.drain_write_log(|_| ControlFlow::Continue(()));
                let ctx = &mut session.threads.get_mut(&main_h).unwrap().ctx;
                let _ = ctx.set_gpr(1, handles_va.get());
                let _ = ctx.set_gpr(2, 1);
                let _ = ctx.set_gpr(3, timeout_ns);
                let super::VerifyOutcome::Matched(rep) = session.run_until_stop(32).unwrap() else {
                    panic!("expected Matched");
                };
                assert_eq!(session.threads[&main_h].ctx.x[0], 0);
                assert_eq!(session.threads[&main_h].ctx.x[1], 0);
                *rep
            };
            teardown_host_memory(&host_a).unwrap();
            teardown_host_memory(&host_b).unwrap();

            assert_eq!(gm_report.stop_reason, StopReason::ProcessExited);
            assert_eq!(vs_report.stop_reason, StopReason::ProcessExited);
            assert_eq!(vs_report.total_ticks, gm_report.total_ticks);
            assert!(vs_report.total_ticks >= VSYNC_INTERVAL_TICKS);
            assert!(vs_report.total_ticks < 1_920_000);
        }
    }

    #[test]
    fn verify_session_periodic_active_ticks_o1_sleep_fallback_and_stale_guard() {
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::loader::nro_fixture::enc_svc;
        use viberden_hos::services::VSYNC_INTERVAL_TICKS;

        // 1. Active ticks: NOP; svcExitProcess crossing VSYNC_INTERVAL_TICKS signals VSync.
        let (nop_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD503_201F, enc_svc(0x07)],
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0xD2; 32],
        })
        .unwrap();
        let (host_a, host_b) = (
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
        );
        {
            let (mut session, _main_h, vi_state) =
                build_interp_verify_session(&host_a, &host_b, &nop_nro);
            let ev_obj = session.kernel.create_event_object(false).unwrap();
            vi_state.lock().unwrap().register_vsync_event(ev_obj, 0);
            let _ = session.kernel.set_system_tick(VSYNC_INTERVAL_TICKS - 1);
            let out = session.run_until_stop(16).unwrap();
            assert!(matches!(
                out,
                super::VerifyOutcome::Matched(ref r) if r.stop_reason == StopReason::ProcessExited
            ));
            assert_eq!(
                session.kernel.objects().get(ev_obj).unwrap().is_signaled(),
                Some(true)
            );
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();

        // 2. O(1) sleep fallback: SleepThread(100ms) + registered VSync jumps to kernel_wake
        //    and advances VSync deadline past kernel_wake.
        let (sleep_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[enc_svc(0x0B), enc_svc(0x07)],
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0xD3; 32],
        })
        .unwrap();
        let (host_a, host_b) = (
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
        );
        {
            let (mut session, main_h, vi_state) =
                build_interp_verify_session(&host_a, &host_b, &sleep_nro);
            let ev_obj = session.kernel.create_event_object(false).unwrap();
            vi_state.lock().unwrap().register_vsync_event(ev_obj, 0);
            let _ = session
                .threads
                .get_mut(&main_h)
                .unwrap()
                .ctx
                .set_gpr(0, 100_000_000);
            let super::VerifyOutcome::Matched(rep) = session.run_until_stop(16).unwrap() else {
                panic!("expected Matched");
            };
            assert_eq!(rep.stop_reason, StopReason::ProcessExited);
            assert!(rep.total_ticks >= 1_920_000);
            assert!(session.ipc.next_periodic_event_tick(rep.total_ticks) > Some(rep.total_ticks));
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[test]
    fn verify_session_periodic_deadlock_and_stale_tick_guard() {
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::loader::nro_fixture::enc_svc;
        use viberden_memory_model::GuestMemoryAccess;

        // 3. Deadlock guard + stale periodic tick (`next_vsync_tick == now_tick`).
        let (wait_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[enc_svc(0x18), enc_svc(0x07)],
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0xD4; 32],
        })
        .unwrap();
        let (host_a, host_b) = (
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
        );
        {
            let (mut session, main_h, vi_state) =
                build_interp_verify_session(&host_a, &host_b, &wait_nro);
            let vsync_obj = session.kernel.create_event_object(false).unwrap();
            let other_obj = session.kernel.create_event_object(false).unwrap();
            let other_gh = session.kernel.insert_ipc_handle(other_obj).unwrap();
            vi_state.lock().unwrap().register_vsync_event(vsync_obj, 0);
            let handles_va = GuestVAddr::new(session.threads[&main_h].ctx.sp - 16);
            let raw = other_gh.raw().to_le_bytes();
            session
                .hle_a
                .write_bytes(handles_va, WriterId::HleService(0), &raw)
                .unwrap();
            session
                .hle_b
                .write_bytes(handles_va, WriterId::HleService(0), &raw)
                .unwrap();
            let _ = host_a.drain_write_log(|_| ControlFlow::Continue(()));
            let _ = host_b.drain_write_log(|_| ControlFlow::Continue(()));
            let ctx = &mut session.threads.get_mut(&main_h).unwrap().ctx;
            let _ = ctx.set_gpr(1, handles_va.get());
            let _ = ctx.set_gpr(2, 1);
            let _ = ctx.set_gpr(3, u64::MAX);
            let super::VerifyOutcome::Matched(rep) = session.run_until_stop(16).unwrap() else {
                panic!("expected Matched");
            };
            assert_eq!(rep.stop_reason, StopReason::Deadlock { blocked_threads: 1 });

            // Stale guard: when `now_tick == next_vsync_tick`, idle wakeup must NOT fire.
            let stale_tick = session
                .ipc
                .next_periodic_event_tick(rep.total_ticks)
                .unwrap();
            session
                .kernel
                .objects_mut()
                .get_mut(vsync_obj)
                .unwrap()
                .as_event_mut()
                .unwrap()
                .signaled = false;
            let _ = session.kernel.set_system_tick(stale_tick);
            let super::VerifyOutcome::Matched(stale_rep) = session.run_until_stop(16).unwrap()
            else {
                panic!("expected Matched");
            };
            assert_eq!(
                stale_rep.stop_reason,
                StopReason::Deadlock { blocked_threads: 1 }
            );
            assert_eq!(
                session
                    .kernel
                    .objects()
                    .get(vsync_obj)
                    .unwrap()
                    .is_signaled(),
                Some(false)
            );
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    fn build_raw_cmif_req(
        cmd_id: u32,
        raw: &[u8],
    ) -> [u8; viberden_hos::ipc::wire::IPC_BUFFER_SIZE] {
        use viberden_hos::ipc::wire::{CMIF_IN_MAGIC, IPC_BUFFER_SIZE};
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let data_words = 8_u32 + u32::try_from(raw.len().div_ceil(4)).unwrap();
        buf[0..4].copy_from_slice(&4_u32.to_le_bytes()); // CommandType::Request = 4
        buf[4..8].copy_from_slice(&data_words.to_le_bytes());
        buf[16..20].copy_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        buf[24..28].copy_from_slice(&cmd_id.to_le_bytes());
        buf[32..32 + raw.len()].copy_from_slice(raw);
        buf
    }

    #[test]
    fn verify_session_and_guest_machine_publish_time_shmem_via_svc_send_sync_request() {
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::ipc::wire::IPC_BUFFER_SIZE;
        use viberden_hos::services::time::{
            TIME_SHARED_MEMORY_SIZE, TIME_SHM_LOCAL_CONTEXT_OFFSET,
        };
        use viberden_hos::svc::SvcId;
        use viberden_memory_model::GuestMemoryAccess;

        let nro_bytes = build_full_exercise_nro();
        let (host_a, host_b) = (
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
        );
        {
            let mut publisher = super::MirroringPublisher::new(&host_a, &host_b);
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            let (time_paddr, tls_va) = (booted.time_shmem_paddr, booted.plan.tls_va);
            let mut hle_a = host_a.open_producer_view(WriterId::HleService(0)).unwrap();
            let mut hle_b = host_b.open_producer_view(WriterId::HleService(0)).unwrap();
            let mut mir_mem = super::MirroringGuestMemory {
                hle_a: &mut hle_a,
                hle_b: &mut hle_b,
            };
            let (mut ref_core, mut cand_core) = (InterpA64::new(), InterpA64::new());
            let mut host_ops = super::MirroringSvcHost {
                publisher: &mut publisher,
                ref_core: &mut ref_core,
                cand_core: &mut cand_core,
            };
            let mut tls_alloc =
                viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1);

            let time_a_obj = booted.kernel.create_ipc_session("time:a").unwrap();
            let time_a_gh = booted.kernel.insert_ipc_handle(time_a_obj).unwrap();
            booted
                .ipc
                .attach_port_session(time_a_obj, "time:a")
                .unwrap();

            let mut send_ipc = |sess_gh: u32, cmd_id: u32, raw: &[u8]| {
                mir_mem
                    .write_bytes(
                        tls_va,
                        WriterId::HleService(0),
                        &build_raw_cmif_req(cmd_id, raw),
                    )
                    .unwrap();
                let mut ctx = CpuContext::default();
                ctx.x[0] = u64::from(sess_gh);
                viberden_hos::svc_abi::handle_svc(
                    u16::from(SvcId::SendSyncRequest.as_u8()),
                    booted.main_thread,
                    tls_va,
                    &mut ctx,
                    &mut booted.kernel,
                    &mut mir_mem,
                    &mut host_ops,
                    &mut booted.ipc,
                    &mut tls_alloc,
                    false,
                )
                .unwrap();
                assert_eq!(ctx.x[0], 0);
                let mut resp = [0u8; IPC_BUFFER_SIZE];
                mir_mem.read_bytes(tls_va, &mut resp).unwrap();
                resp
            };

            let open_resp = send_ipc(time_a_gh.raw(), 0, &[]);
            let sys_clock_gh = u32::from_le_bytes(open_resp[12..16].try_into().unwrap());
            let target_posix: i64 = 1_850_000_000;
            let _ = send_ipc(sys_clock_gh, 1, &target_posix.to_le_bytes());

            for host in [&host_a, &host_b] {
                let mut page = [0u8; TIME_SHARED_MEMORY_SIZE];
                host.read_physical_bytes(time_paddr, &mut page).unwrap();
                let counter = u32::from_le_bytes(
                    page[TIME_SHM_LOCAL_CONTEXT_OFFSET..TIME_SHM_LOCAL_CONTEXT_OFFSET + 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(counter, 2);
                assert_eq!(
                    i64::from_le_bytes(page[0x040..0x048].try_into().unwrap()),
                    target_posix
                );
            }
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    fn make_nv_ioctl(group: u8, cmd: u8, len: u16, is_in: bool, is_out: bool) -> u32 {
        u32::from(cmd)
            | (u32::from(group) << 8)
            | (u32::from(len & 0x3FFF) << 16)
            | (if is_in { 1u32 << 30 } else { 0 })
            | (if is_out { 1u32 << 31 } else { 0 })
    }

    fn push_maxwell_one(words: &mut Vec<u32>, subch: u8, method: u16, val: u32) {
        use viberden_hw_spec::maxwell::{MethodHeader, SubmissionMode};
        words.push(
            MethodHeader {
                mode: SubmissionMode::Increasing,
                subchannel: subch,
                method,
                arg_or_count: 1,
            }
            .encode()
            .unwrap(),
        );
        words.push(val);
    }

    fn make_gpfifo_word(addr: u64, word_count: usize) -> u64 {
        use viberden_hw_spec::maxwell::GpfifoEntry;
        use viberden_types::{GpuVAddr, WordCount};
        GpfifoEntry {
            addr: GpuVAddr::new(addr),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(u64::try_from(word_count).unwrap()),
            sync: false,
        }
        .encode()
        .unwrap()
    }

    fn build_nv_cmif_req(
        copy_handles: &[u32],
        a_bufs: &[(u64, u64)],
        b_bufs: &[(u64, u64)],
        cmd_id: u32,
        raw: &[u8],
    ) -> [u8; viberden_hos::ipc::wire::IPC_BUFFER_SIZE] {
        use viberden_hos::ipc::wire::{BufferDescriptorABW, CMIF_IN_MAGIC, IPC_BUFFER_SIZE};
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let mut words: Vec<u32> = Vec::with_capacity(64);
        let w0 = 4u32
            | (u32::try_from(a_bufs.len()).unwrap() << 20)
            | (u32::try_from(b_bufs.len()).unwrap() << 24);
        words.push(w0);
        words.push(0); // patched below with raw_words + has_handle_desc
        if !copy_handles.is_empty() {
            words.push(u32::try_from(copy_handles.len()).unwrap() << 1);
            words.extend_from_slice(copy_handles);
        }
        for &(addr, size) in a_bufs {
            words.extend_from_slice(
                &BufferDescriptorABW {
                    address: addr,
                    size,
                    flags: 0,
                }
                .encode(),
            );
        }
        for &(addr, size) in b_bufs {
            words.extend_from_slice(
                &BufferDescriptorABW {
                    address: addr,
                    size,
                    flags: 0,
                }
                .encode(),
            );
        }
        let pre_pad = (4 - (words.len() % 4)) % 4;
        words.resize(words.len() + pre_pad, 0);
        words.push(CMIF_IN_MAGIC);
        words.push(0);
        words.push(cmd_id);
        words.push(0);
        let raw_words_len = raw.len().div_ceil(4);
        for chunk in raw.chunks(4) {
            let mut w = [0u8; 4];
            w[..chunk.len()].copy_from_slice(chunk);
            words.push(u32::from_le_bytes(w));
        }
        let post_pad = 4 - pre_pad;
        words.resize(words.len() + post_pad, 0);
        let total_raw_words = u32::try_from(pre_pad + 4 + raw_words_len + post_pad).unwrap();
        let has_handle_bit = if copy_handles.is_empty() {
            0
        } else {
            1u32 << 31
        };
        words[1] = total_raw_words | has_handle_bit;
        for (idx, &w) in words.iter().enumerate() {
            let off = idx * 4;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        buf
    }

    fn parse_cmif_resp_raw_out(resp: &[u8]) -> (u32, &[u8]) {
        use viberden_hos::ipc::wire::CMIF_OUT_MAGIC;
        let sfco_off = (0..resp.len())
            .step_by(4)
            .find(|&off| {
                off + 16 <= resp.len()
                    && u32::from_le_bytes(resp[off..off + 4].try_into().unwrap()) == CMIF_OUT_MAGIC
            })
            .unwrap();
        let rc = u32::from_le_bytes(resp[sfco_off + 8..sfco_off + 12].try_into().unwrap());
        (rc, &resp[sfco_off + 16..])
    }

    struct SingleHostOps<'a, 'h> {
        publisher: &'a mut super::HostMappingPublisher<'h>,
    }

    impl viberden_hos::svc_abi::SvcHostOps for SingleHostOps<'_, '_> {
        type Error = viberden_hos::runner::RunnerError;
        fn alloc_physical(&mut self, len: ByteLen) -> Option<viberden_types::GuestPAddr> {
            viberden_hos::runner::MappingPublisher::alloc_physical(self.publisher, len)
        }
        fn zero_physical(
            &mut self,
            paddr: viberden_types::GuestPAddr,
            len: ByteLen,
            kind: viberden_memory_model::KernelZeroKind,
        ) -> Result<
            viberden_hos::page_table::ZeroedPhysicalReceipt,
            viberden_hos::runner::RunnerError,
        > {
            viberden_hos::runner::MappingPublisher::zero_physical(self.publisher, paddr, len, kind)
        }
        fn publish_batch(
            &mut self,
            batch: &viberden_hos::published_table::MappingChangeBatch,
        ) -> Result<(), viberden_hos::runner::RunnerError> {
            viberden_hos::runner::MappingPublisher::publish_batch(self.publisher, batch)
        }
        fn write_physical(
            &mut self,
            paddr: viberden_types::GuestPAddr,
            bytes: &[u8],
            writer: WriterId,
        ) -> Result<(), viberden_hos::runner::RunnerError> {
            viberden_hos::runner::MappingPublisher::write_physical(
                self.publisher,
                paddr,
                bytes,
                writer,
            )
        }
        fn read_physical(
            &self,
            paddr: viberden_types::GuestPAddr,
            dst: &mut [u8],
        ) -> Result<(), viberden_hos::runner::RunnerError> {
            viberden_hos::runner::MappingPublisher::read_physical(self.publisher, paddr, dst)
        }
        fn invalidate_icache_range(
            &mut self,
            _va: GuestVAddr,
            _len: ByteLen,
        ) -> Result<(), viberden_hos::runner::RunnerError> {
            Ok(())
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end nvdrv IPC + mirrored HostMemory + Maxwell I2M/semaphore/syncpoint test"
    )]
    #[test]
    fn cli_maxwell_gpu_backend_e2e_i2m_semaphore_syncpoint_mirror_and_kickoff() {
        use std::sync::Arc;
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::ipc::wire::IPC_BUFFER_SIZE;
        use viberden_hos::memory_types::{MemoryPermission, MemoryState};
        use viberden_hos::services::nvdrv::NvResult;
        use viberden_hos::svc::SvcId;
        use viberden_hw_spec::maxwell::{
            MaxwellEngineClass, MethodHeader, SubmissionMode, i2m_reg, puller_method,
        };
        use viberden_memory_model::GuestMemoryAccess;

        // Empty host list fails closed.
        assert!(super::CliMaxwellGpuBackend::new(Vec::new(), PolicySet::default()).is_err());

        let nro_bytes = build_full_exercise_nro();
        let host_a = Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        let host_b = Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());

        {
            let mut publisher = super::MirroringPublisher::new(host_a.as_ref(), host_b.as_ref());
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            // Advance system tick to 19_200_000 (1.0 s on Switch 1 -> gpu_time_ns == 1_000_000_000).
            let _ = booted.kernel.advance_ticks(19_200_000);
            super::attach_maxwell_gpu_backend(
                &booted.nvdrv_state,
                vec![Arc::clone(&host_a), Arc::clone(&host_b)],
                &PolicySet::default(),
            )
            .unwrap();

            // Map 6 guest pages (5 GPU pages + 1 IPC scratch page) in both hosts.
            let base_va =
                booted.plan.stack_base_va.get() + booted.plan.stack_size.get() + 0x10_0000;
            let pb_va0 = GuestVAddr::new(base_va);
            let pb_va1 = GuestVAddr::new(base_va + 0x1000);
            let dst_va0 = GuestVAddr::new(base_va + 0x2000);
            let dst_va1 = GuestVAddr::new(base_va + 0x3000);
            let misc_va = GuestVAddr::new(base_va + 0x4000);
            let scratch_va = GuestVAddr::new(base_va + 0x5000);
            super::map_fresh_region(
                &mut booted.kernel,
                &mut publisher,
                pb_va0,
                ByteLen::new(0x6000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                None,
            )
            .unwrap();

            let tls_va = booted.plan.tls_va;
            let a_addr = scratch_va.get();
            let inline_addr = scratch_va.get() + 0x400;
            let b_addr = scratch_va.get() + 0x800;

            let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
            let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
            booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
            let tmem_obj = booted.kernel.create_event_object(false).unwrap();
            let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();

            let mut hle_a = host_a.open_producer_view(WriterId::HleService(0)).unwrap();
            let mut hle_b = host_b.open_producer_view(WriterId::HleService(0)).unwrap();
            let mut mir_mem = super::MirroringGuestMemory {
                hle_a: &mut hle_a,
                hle_b: &mut hle_b,
            };
            let (mut ref_core, mut cand_core) = (InterpA64::new(), InterpA64::new());
            let mut host_ops = super::MirroringSvcHost {
                publisher: &mut publisher,
                ref_core: &mut ref_core,
                cand_core: &mut cand_core,
            };
            let mut tls_alloc =
                viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1);

            let mut send_ipc = |req: &[u8; IPC_BUFFER_SIZE]| -> [u8; IPC_BUFFER_SIZE] {
                mir_mem
                    .write_bytes(tls_va, WriterId::HleService(0), req)
                    .unwrap();
                let mut ctx = CpuContext::default();
                ctx.x[0] = u64::from(nv_gh);
                viberden_hos::svc_abi::handle_svc(
                    u16::from(SvcId::SendSyncRequest.as_u8()),
                    booted.main_thread,
                    tls_va,
                    &mut ctx,
                    &mut booted.kernel,
                    &mut mir_mem,
                    &mut host_ops,
                    &mut booted.ipc,
                    &mut tls_alloc,
                    false,
                )
                .unwrap();
                assert_eq!(ctx.x[0], 0);
                let mut resp = [0u8; IPC_BUFFER_SIZE];
                mir_mem.read_bytes(tls_va, &mut resp).unwrap();
                resp
            };

            // Initialize nvdrv.
            let init_resp = send_ipc(&build_nv_cmif_req(
                &[0xFFFF_8001, tmem_gh],
                &[],
                &[],
                3,
                &0x0001_0000_u32.to_le_bytes(),
            ));
            let (rc, raw_out) = parse_cmif_resp_raw_out(&init_resp);
            assert_eq!(rc, 0);
            assert_eq!(
                u32::from_le_bytes(raw_out[0..4].try_into().unwrap()),
                NvResult::Success.as_u32()
            );

            // Drop send_ipc borrow cleanly by driving ioctls through local helpers.
            drop(send_ipc);

            let do_ipc = |booted: &mut super::BootedGuest,
                          mir_mem: &mut super::MirroringGuestMemory<'_, '_>,
                          host_ops: &mut super::MirroringSvcHost<'_, '_, InterpA64, InterpA64>,
                          tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                          req: &[u8; IPC_BUFFER_SIZE]|
             -> [u8; IPC_BUFFER_SIZE] {
                mir_mem
                    .write_bytes(tls_va, WriterId::HleService(0), req)
                    .unwrap();
                let mut ctx = CpuContext::default();
                ctx.x[0] = u64::from(nv_gh);
                viberden_hos::svc_abi::handle_svc(
                    u16::from(SvcId::SendSyncRequest.as_u8()),
                    booted.main_thread,
                    tls_va,
                    &mut ctx,
                    &mut booted.kernel,
                    mir_mem,
                    host_ops,
                    &mut booted.ipc,
                    tls_alloc,
                    false,
                )
                .unwrap();
                assert_eq!(ctx.x[0], 0);
                let mut resp = [0u8; IPC_BUFFER_SIZE];
                mir_mem.read_bytes(tls_va, &mut resp).unwrap();
                resp
            };

            let open_dev =
                |booted: &mut super::BootedGuest,
                 mir_mem: &mut super::MirroringGuestMemory<'_, '_>,
                 host_ops: &mut super::MirroringSvcHost<'_, '_, InterpA64, InterpA64>,
                 tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                 path: &str|
                 -> i32 {
                    mir_mem
                        .write_bytes(
                            GuestVAddr::new(a_addr),
                            WriterId::HleService(0),
                            path.as_bytes(),
                        )
                        .unwrap();
                    let resp = do_ipc(
                        booted,
                        mir_mem,
                        host_ops,
                        tls_alloc,
                        &build_nv_cmif_req(
                            &[],
                            &[(a_addr, u64::try_from(path.len()).unwrap())],
                            &[],
                            0,
                            &[],
                        ),
                    );
                    let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
                    assert_eq!(rc, 0);
                    assert_eq!(
                        u32::from_le_bytes(raw_out[4..8].try_into().unwrap()),
                        NvResult::Success.as_u32()
                    );
                    i32::from_le_bytes(raw_out[0..4].try_into().unwrap())
                };

            let ioctl1 = |booted: &mut super::BootedGuest,
                          mir_mem: &mut super::MirroringGuestMemory<'_, '_>,
                          host_ops: &mut super::MirroringSvcHost<'_, '_, InterpA64, InterpA64>,
                          tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                          fd: i32,
                          code: u32,
                          input: &[u8],
                          out_len: usize|
             -> (u32, Vec<u8>) {
                if !input.is_empty() {
                    mir_mem
                        .write_bytes(GuestVAddr::new(a_addr), WriterId::HleService(0), input)
                        .unwrap();
                }
                if out_len > 0 {
                    mir_mem
                        .write_bytes(
                            GuestVAddr::new(b_addr),
                            WriterId::HleService(0),
                            &vec![0u8; out_len],
                        )
                        .unwrap();
                }
                let mut raw = [0u8; 8];
                raw[0..4].copy_from_slice(&fd.to_le_bytes());
                raw[4..8].copy_from_slice(&code.to_le_bytes());
                let a_bufs = if input.is_empty() {
                    Vec::new()
                } else {
                    vec![(a_addr, u64::try_from(input.len()).unwrap())]
                };
                let b_bufs = if out_len == 0 {
                    Vec::new()
                } else {
                    vec![(b_addr, u64::try_from(out_len).unwrap())]
                };
                let resp = do_ipc(
                    booted,
                    mir_mem,
                    host_ops,
                    tls_alloc,
                    &build_nv_cmif_req(&[], &a_bufs, &b_bufs, 1, &raw),
                );
                let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
                assert_eq!(rc, 0);
                let nvres = u32::from_le_bytes(raw_out[0..4].try_into().unwrap());
                let mut out_bytes = vec![0u8; out_len];
                if out_len > 0 {
                    mir_mem
                        .read_bytes(GuestVAddr::new(b_addr), &mut out_bytes)
                        .unwrap();
                }
                (nvres, out_bytes)
            };

            let nvmap_fd = open_dev(
                &mut booted,
                &mut mir_mem,
                &mut host_ops,
                &mut tls_alloc,
                "/dev/nvmap",
            );
            let as_fd = open_dev(
                &mut booted,
                &mut mir_mem,
                &mut host_ops,
                &mut tls_alloc,
                "/dev/nvhost-as-gpu",
            );
            let gpu_fd = open_dev(
                &mut booted,
                &mut mir_mem,
                &mut host_ops,
                &mut tls_alloc,
                "/dev/nvhost-gpu",
            );

            // Init AS + bind channel.
            let mut init_as = [0u8; 40];
            init_as[0..4].copy_from_slice(&0x2_0000_u32.to_le_bytes());
            assert_eq!(
                ioctl1(
                    &mut booted,
                    &mut mir_mem,
                    &mut host_ops,
                    &mut tls_alloc,
                    as_fd,
                    make_nv_ioctl(b'A', 0x09, 40, true, true),
                    &init_as,
                    40,
                )
                .0,
                NvResult::Success.as_u32()
            );
            assert_eq!(
                ioctl1(
                    &mut booted,
                    &mut mir_mem,
                    &mut host_ops,
                    &mut tls_alloc,
                    as_fd,
                    make_nv_ioctl(b'A', 0x01, 4, true, false),
                    &gpu_fd.to_le_bytes(),
                    0,
                )
                .0,
                NvResult::Success.as_u32()
            );

            // Map 5 separate 4 KiB nvmap handles into `/dev/nvhost-as-gpu`:
            //   pushbuffer: pb_gpu0 + pb_gpu1 (adjacent -> spans 2 mappings!)
            //   dest:       dst_gpu0 + dst_gpu1 (adjacent -> spans 2 mappings!)
            //   sem/misc:   misc_gpu
            let guest_vas = [
                pb_va0.get(),
                pb_va1.get(),
                dst_va0.get(),
                dst_va1.get(),
                misc_va.get(),
            ];
            let mut gpu_vas = [0u64; 5];
            for (idx, guest_va) in guest_vas.into_iter().enumerate() {
                let mut c = [0u8; 8];
                c[0..4].copy_from_slice(&0x1000_u32.to_le_bytes());
                let (rc, cout) = ioctl1(
                    &mut booted,
                    &mut mir_mem,
                    &mut host_ops,
                    &mut tls_alloc,
                    nvmap_fd,
                    make_nv_ioctl(0x01, 0x01, 8, true, true),
                    &c,
                    8,
                );
                assert_eq!(rc, NvResult::Success.as_u32());
                let handle = u32::from_le_bytes(cout[4..8].try_into().unwrap());
                let mut a = [0u8; 32];
                a[0..4].copy_from_slice(&handle.to_le_bytes());
                a[12..16].copy_from_slice(&0x1000_u32.to_le_bytes());
                a[24..32].copy_from_slice(&guest_va.to_le_bytes());
                assert_eq!(
                    ioctl1(
                        &mut booted,
                        &mut mir_mem,
                        &mut host_ops,
                        &mut tls_alloc,
                        nvmap_fd,
                        make_nv_ioctl(0x01, 0x04, 32, true, true),
                        &a,
                        32,
                    )
                    .0,
                    NvResult::Success.as_u32()
                );
                let mut m = [0u8; 40];
                m[8..12].copy_from_slice(&handle.to_le_bytes());
                m[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
                let (mrc, mout) = ioctl1(
                    &mut booted,
                    &mut mir_mem,
                    &mut host_ops,
                    &mut tls_alloc,
                    as_fd,
                    make_nv_ioctl(b'A', 0x06, 40, true, true),
                    &m,
                    40,
                );
                assert_eq!(mrc, NvResult::Success.as_u32());
                gpu_vas[idx] = u64::from_le_bytes(mout[32..40].try_into().unwrap());
            }
            let [pb_gpu0, pb_gpu1, dst_gpu0, dst_gpu1, misc_gpu] = gpu_vas;
            assert_eq!(pb_gpu1, pb_gpu0 + 0x1000);
            assert_eq!(dst_gpu1, dst_gpu0 + 0x1000);

            // AllocGpfifoEx to discover channel syncpoint.
            let (arc, aout) = ioctl1(
                &mut booted,
                &mut mir_mem,
                &mut host_ops,
                &mut tls_alloc,
                gpu_fd,
                make_nv_ioctl(b'H', 0x18, 32, true, true),
                &[0u8; 32],
                32,
            );
            assert_eq!(arc, NvResult::Success.as_u32());
            let ch_sp =
                u32::try_from(i32::from_le_bytes(aout[12..16].try_into().unwrap())).unwrap();

            // Build pushbuffer placed at pb_gpu0 + 0x0FF0 (crosses into pb_gpu1 -> multi-chunk read_gpu):
            // 1. Bind subch 3 = I2M (0xA140)
            // 2. Linear I2M upload of 16 bytes to dst_gpu0 + 0x0FF8 (crosses into dst_gpu1 -> multi-chunk write_gpu)
            // 3. 16-byte semaphore release to misc_gpu (verifies payload + exact gpu_time_ns)
            // 4. Host1x syncpoint increment for `ch_sp`
            let dst_write_gpu = dst_gpu0 + 0x0FF8;
            let mut words = Vec::new();
            push_maxwell_one(
                &mut words,
                3,
                puller_method::SET_OBJECT,
                MaxwellEngineClass::KeplerInlineToMemory as u32,
            );
            push_maxwell_one(&mut words, 3, i2m_reg::LINE_LENGTH_IN, 16);
            push_maxwell_one(&mut words, 3, i2m_reg::LINE_COUNT, 1);
            push_maxwell_one(
                &mut words,
                3,
                i2m_reg::DST_ADDR_HIGH,
                (dst_write_gpu >> 32) as u32,
            );
            push_maxwell_one(&mut words, 3, i2m_reg::DST_ADDR_LOW, dst_write_gpu as u32);
            push_maxwell_one(&mut words, 3, i2m_reg::DST_PITCH, 16);
            push_maxwell_one(&mut words, 3, i2m_reg::LAUNCH_EXEC, 1);
            words.push(
                MethodHeader {
                    mode: SubmissionMode::NonIncreasing,
                    subchannel: 3,
                    method: i2m_reg::LOAD_INLINE_DATA,
                    arg_or_count: 4,
                }
                .encode()
                .unwrap(),
            );
            words.extend_from_slice(&[0x0403_0201, 0x0807_0605, 0x0C0B_0A09, 0x100F_0E0D]);

            push_maxwell_one(
                &mut words,
                0,
                puller_method::SEMAPHORE_ADDRESS_HIGH,
                (misc_gpu >> 32) as u32,
            );
            push_maxwell_one(
                &mut words,
                0,
                puller_method::SEMAPHORE_ADDRESS_LOW,
                misc_gpu as u32,
            );
            push_maxwell_one(
                &mut words,
                0,
                puller_method::SEMAPHORE_SEQUENCE,
                0xCAFE_BABE,
            );
            push_maxwell_one(&mut words, 0, puller_method::SEMAPHORE_TRIGGER, 2);

            push_maxwell_one(&mut words, 0, puller_method::SYNCPOINT_PAYLOAD, 0);
            push_maxwell_one(
                &mut words,
                0,
                puller_method::SYNCPOINT_ACTION,
                1 | (ch_sp << 8),
            );

            let mut pb_bytes = Vec::with_capacity(words.len() * 4);
            for &w in &words {
                pb_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let pb_gpu_va = pb_gpu0 + 0x0FF0;
            let pb_guest_va = GuestVAddr::new(pb_va0.get() + 0x0FF0);
            let gpfifo_entry = make_gpfifo_word(pb_gpu_va, words.len());
            let kickoff_guest_va = GuestVAddr::new(misc_va.get() + 0x100);

            mir_mem
                .write_bytes(pb_guest_va, WriterId::HleService(0), &pb_bytes)
                .unwrap();
            mir_mem
                .write_bytes(
                    kickoff_guest_va,
                    WriterId::HleService(0),
                    &gpfifo_entry.to_le_bytes(),
                )
                .unwrap();

            // Submit via Ioctl1 KickoffPb (0x1B) so BOTH read_guest_bytes AND submit_gpfifo run!
            let mut kickoff_in = [0u8; 24];
            kickoff_in[0..8].copy_from_slice(&kickoff_guest_va.get().to_le_bytes());
            kickoff_in[8..12].copy_from_slice(&1u32.to_le_bytes());
            let (krc, _) = ioctl1(
                &mut booted,
                &mut mir_mem,
                &mut host_ops,
                &mut tls_alloc,
                gpu_fd,
                make_nv_ioctl(b'H', 0x1B, 24, true, true),
                &kickoff_in,
                24,
            );
            assert_eq!(krc, NvResult::Success.as_u32());

            // Verify syncpoint incremented by 1.
            assert_eq!(
                booted
                    .nvdrv_state
                    .lock()
                    .unwrap()
                    .syncpoints()
                    .slot(ch_sp)
                    .unwrap()
                    .max_val,
                1
            );

            // Verify I2M destination bytes and 16-byte semaphore + timestamp in BOTH hosts!
            let expected_dst: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            let mut got_dst_a = [0u8; 16];
            let mut got_dst_b = [0u8; 16];
            mir_mem
                .hle_a
                .read_bytes(GuestVAddr::new(dst_va0.get() + 0x0FF8), &mut got_dst_a)
                .unwrap();
            mir_mem
                .hle_b
                .read_bytes(GuestVAddr::new(dst_va0.get() + 0x0FF8), &mut got_dst_b)
                .unwrap();
            assert_eq!(got_dst_a, expected_dst);
            assert_eq!(got_dst_b, expected_dst);

            for guard in [&mut *mir_mem.hle_a, &mut *mir_mem.hle_b] {
                let mut sem = [0u8; 16];
                guard.read_bytes(misc_va, &mut sem).unwrap();
                assert_eq!(
                    u32::from_le_bytes(sem[0..4].try_into().unwrap()),
                    0xCAFE_BABE
                );
                assert_eq!(u32::from_le_bytes(sem[4..8].try_into().unwrap()), 0);
                assert_eq!(
                    u64::from_le_bytes(sem[8..16].try_into().unwrap()),
                    1_000_000_000
                );
            }

            // Also verify Ioctl2 inline SubmitGpfifo works through the same attached backend.
            let mut i2_hdr = [0u8; 24];
            i2_hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
            mir_mem
                .write_bytes(GuestVAddr::new(a_addr), WriterId::HleService(0), &i2_hdr)
                .unwrap();
            mir_mem
                .write_bytes(
                    GuestVAddr::new(inline_addr),
                    WriterId::HleService(0),
                    &gpfifo_entry.to_le_bytes(),
                )
                .unwrap();
            mir_mem
                .write_bytes(GuestVAddr::new(b_addr), WriterId::HleService(0), &[0u8; 24])
                .unwrap();
            let mut raw = [0u8; 8];
            raw[0..4].copy_from_slice(&gpu_fd.to_le_bytes());
            raw[4..8].copy_from_slice(&make_nv_ioctl(b'H', 0x1B, 24, true, true).to_le_bytes());
            let i2_resp = do_ipc(
                &mut booted,
                &mut mir_mem,
                &mut host_ops,
                &mut tls_alloc,
                &build_nv_cmif_req(
                    &[],
                    &[(a_addr, 24), (inline_addr, 8)],
                    &[(b_addr, 24)],
                    11,
                    &raw,
                ),
            );
            let (rc, raw_out) = parse_cmif_resp_raw_out(&i2_resp);
            assert_eq!(rc, 0);
            assert_eq!(
                u32::from_le_bytes(raw_out[0..4].try_into().unwrap()),
                NvResult::Success.as_u32()
            );
            assert_eq!(
                booted
                    .nvdrv_state
                    .lock()
                    .unwrap()
                    .syncpoints()
                    .slot(ch_sp)
                    .unwrap()
                    .max_val,
                2
            );
        }

        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();
    }

    #[expect(
        clippy::too_many_lines,
        reason = "fail-closed nvdrv + Maxwell GPU backend error-path and 64-channel cap test"
    )]
    #[test]
    fn cli_maxwell_gpu_backend_fail_closed_paths_and_channel_cap() {
        use std::sync::Arc;
        use viberden_gpu_core::maxwell::{GpuExecError, MaxwellFrontError, maxwell3d_reg};
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::ipc::wire::IPC_BUFFER_SIZE;
        use viberden_hos::memory_types::{MemoryPermission, MemoryState};
        use viberden_hos::services::nvdrv::{NvGpuChannelBackend, NvResult};
        use viberden_hos::svc::SvcId;
        use viberden_hw_spec::maxwell::{MaxwellEngineClass, puller_method};
        use viberden_memory_model::GuestMemoryAccess;
        use viberden_types::GpuVAddr;

        // Verify map_gpu_exec_error covers every error class fail-closed.
        assert_eq!(
            super::map_gpu_exec_error(GpuExecError::UnsupportedOp { op: "3d" }),
            NvResult::NotImplemented
        );
        assert_eq!(
            super::map_gpu_exec_error(GpuExecError::UnmappedGpuVa {
                gpu_va: GpuVAddr::new(0x1000),
                len: ByteLen::new(4),
            }),
            NvResult::InvalidAddress
        );
        assert_eq!(
            super::map_gpu_exec_error(GpuExecError::LimitExceeded {
                field: "words",
                actual: 2,
                limit: 1,
            }),
            NvResult::InsufficientMemory
        );
        assert_eq!(
            super::map_gpu_exec_error(GpuExecError::InvalidSurface("bad")),
            NvResult::BadValue
        );
        assert_eq!(
            super::map_gpu_exec_error(GpuExecError::Front(
                MaxwellFrontError::SubchannelOutOfRange(9)
            )),
            NvResult::BadValue
        );

        let nro_bytes = build_full_exercise_nro();
        let host = Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());

        {
            // Direct read_guest_bytes on unmapped VA fails closed with InvalidAddress.
            let mut direct =
                super::CliMaxwellGpuBackend::new(vec![Arc::clone(&host)], PolicySet::default())
                    .unwrap();
            let mut buf = [0u8; 8];
            assert_eq!(
                direct.read_guest_bytes(GuestVAddr::new(0x9000_0000), &mut buf),
                Err(NvResult::InvalidAddress)
            );

            let mut publisher = super::HostMappingPublisher::new(host.as_ref());
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            let _gpu_diag = super::attach_maxwell_gpu_backend(
                &booted.nvdrv_state,
                vec![Arc::clone(&host)],
                &PolicySet::default(),
            )
            .unwrap();

            let base_va =
                booted.plan.stack_base_va.get() + booted.plan.stack_size.get() + 0x10_0000;
            let pb_guest_va = GuestVAddr::new(base_va);
            let scratch_va = GuestVAddr::new(base_va + 0x1000);
            super::map_fresh_region(
                &mut booted.kernel,
                &mut publisher,
                pb_guest_va,
                ByteLen::new(0x2000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                None,
            )
            .unwrap();

            let tls_va = booted.plan.tls_va;
            let a_addr = scratch_va.get();
            let inline_addr = scratch_va.get() + 0x400;
            let b_addr = scratch_va.get() + 0x800;

            let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
            let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
            booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
            let tmem_obj = booted.kernel.create_event_object(false).unwrap();
            let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();

            let mut hle = host.open_producer_view(WriterId::HleService(0)).unwrap();
            let mut tls_alloc =
                viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1);

            let mut host_ops = SingleHostOps {
                publisher: &mut publisher,
            };

            let do_ipc = |booted: &mut super::BootedGuest,
                          hle: &mut viberden_host_mem::HostMemoryAccessGuard<
                '_,
                super::PublishedTranslator,
                super::DynamicGpuProducerLander,
            >,
                          host_ops: &mut SingleHostOps<'_, '_>,
                          tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                          req: &[u8; IPC_BUFFER_SIZE]|
             -> [u8; IPC_BUFFER_SIZE] {
                hle.write_bytes(tls_va, WriterId::HleService(0), req)
                    .unwrap();
                let mut ctx = CpuContext::default();
                ctx.x[0] = u64::from(nv_gh);
                viberden_hos::svc_abi::handle_svc(
                    u16::from(SvcId::SendSyncRequest.as_u8()),
                    booted.main_thread,
                    tls_va,
                    &mut ctx,
                    &mut booted.kernel,
                    hle,
                    host_ops,
                    &mut booted.ipc,
                    tls_alloc,
                    false,
                )
                .unwrap();
                assert_eq!(ctx.x[0], 0);
                let mut resp = [0u8; IPC_BUFFER_SIZE];
                hle.read_bytes(tls_va, &mut resp).unwrap();
                resp
            };

            let open_dev = |booted: &mut super::BootedGuest,
                            hle: &mut viberden_host_mem::HostMemoryAccessGuard<
                '_,
                super::PublishedTranslator,
                super::DynamicGpuProducerLander,
            >,
                            host_ops: &mut SingleHostOps<'_, '_>,
                            tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                            path: &str|
             -> i32 {
                hle.write_bytes(
                    GuestVAddr::new(a_addr),
                    WriterId::HleService(0),
                    path.as_bytes(),
                )
                .unwrap();
                let resp = do_ipc(
                    booted,
                    hle,
                    host_ops,
                    tls_alloc,
                    &build_nv_cmif_req(
                        &[],
                        &[(a_addr, u64::try_from(path.len()).unwrap())],
                        &[],
                        0,
                        &[],
                    ),
                );
                let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
                assert_eq!(rc, 0);
                i32::from_le_bytes(raw_out[0..4].try_into().unwrap())
            };

            let ioctl1 = |booted: &mut super::BootedGuest,
                          hle: &mut viberden_host_mem::HostMemoryAccessGuard<
                '_,
                super::PublishedTranslator,
                super::DynamicGpuProducerLander,
            >,
                          host_ops: &mut SingleHostOps<'_, '_>,
                          tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                          fd: i32,
                          code: u32,
                          input: &[u8],
                          out_len: usize|
             -> (u32, Vec<u8>) {
                if !input.is_empty() {
                    hle.write_bytes(GuestVAddr::new(a_addr), WriterId::HleService(0), input)
                        .unwrap();
                }
                if out_len > 0 {
                    hle.write_bytes(
                        GuestVAddr::new(b_addr),
                        WriterId::HleService(0),
                        &vec![0u8; out_len],
                    )
                    .unwrap();
                }
                let mut raw = [0u8; 8];
                raw[0..4].copy_from_slice(&fd.to_le_bytes());
                raw[4..8].copy_from_slice(&code.to_le_bytes());
                let a_bufs = if input.is_empty() {
                    Vec::new()
                } else {
                    vec![(a_addr, u64::try_from(input.len()).unwrap())]
                };
                let b_bufs = if out_len == 0 {
                    Vec::new()
                } else {
                    vec![(b_addr, u64::try_from(out_len).unwrap())]
                };
                let resp = do_ipc(
                    booted,
                    hle,
                    host_ops,
                    tls_alloc,
                    &build_nv_cmif_req(&[], &a_bufs, &b_bufs, 1, &raw),
                );
                let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
                assert_eq!(rc, 0);
                let nvres = u32::from_le_bytes(raw_out[0..4].try_into().unwrap());
                let mut out_bytes = vec![0u8; out_len];
                if out_len > 0 {
                    hle.read_bytes(GuestVAddr::new(b_addr), &mut out_bytes)
                        .unwrap();
                }
                (nvres, out_bytes)
            };

            let submit_inline = |booted: &mut super::BootedGuest,
                                 hle: &mut viberden_host_mem::HostMemoryAccessGuard<
                '_,
                super::PublishedTranslator,
                super::DynamicGpuProducerLander,
            >,
                                 host_ops: &mut SingleHostOps<'_, '_>,
                                 tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                                 fd: i32,
                                 entries: &[u64]|
             -> u32 {
                let mut hdr = [0u8; 24];
                hdr[8..12].copy_from_slice(&u32::try_from(entries.len()).unwrap().to_le_bytes());
                let mut inl = Vec::with_capacity(entries.len() * 8);
                for &e in entries {
                    inl.extend_from_slice(&e.to_le_bytes());
                }
                hle.write_bytes(GuestVAddr::new(a_addr), WriterId::HleService(0), &hdr)
                    .unwrap();
                hle.write_bytes(GuestVAddr::new(inline_addr), WriterId::HleService(0), &inl)
                    .unwrap();
                hle.write_bytes(GuestVAddr::new(b_addr), WriterId::HleService(0), &[0u8; 24])
                    .unwrap();
                let mut raw = [0u8; 8];
                raw[0..4].copy_from_slice(&fd.to_le_bytes());
                raw[4..8].copy_from_slice(&make_nv_ioctl(b'H', 0x1B, 24, true, true).to_le_bytes());
                let resp = do_ipc(
                    booted,
                    hle,
                    host_ops,
                    tls_alloc,
                    &build_nv_cmif_req(
                        &[],
                        &[
                            (a_addr, 24),
                            (inline_addr, u64::try_from(inl.len()).unwrap()),
                        ],
                        &[(b_addr, 24)],
                        11,
                        &raw,
                    ),
                );
                let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
                assert_eq!(rc, 0);
                u32::from_le_bytes(raw_out[0..4].try_into().unwrap())
            };

            let init_resp = do_ipc(
                &mut booted,
                &mut hle,
                &mut host_ops,
                &mut tls_alloc,
                &build_nv_cmif_req(
                    &[0xFFFF_8001, tmem_gh],
                    &[],
                    &[],
                    3,
                    &0x0001_0000_u32.to_le_bytes(),
                ),
            );
            assert_eq!(
                u32::from_le_bytes(
                    parse_cmif_resp_raw_out(&init_resp).1[0..4]
                        .try_into()
                        .unwrap()
                ),
                NvResult::Success.as_u32()
            );

            let nvmap_fd = open_dev(
                &mut booted,
                &mut hle,
                &mut host_ops,
                &mut tls_alloc,
                "/dev/nvmap",
            );
            let as_fd = open_dev(
                &mut booted,
                &mut hle,
                &mut host_ops,
                &mut tls_alloc,
                "/dev/nvhost-as-gpu",
            );
            let gpu_fd = open_dev(
                &mut booted,
                &mut hle,
                &mut host_ops,
                &mut tls_alloc,
                "/dev/nvhost-gpu",
            );

            let mut init_as = [0u8; 40];
            init_as[0..4].copy_from_slice(&0x2_0000_u32.to_le_bytes());
            assert_eq!(
                ioctl1(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    as_fd,
                    make_nv_ioctl(b'A', 0x09, 40, true, true),
                    &init_as,
                    40,
                )
                .0,
                NvResult::Success.as_u32()
            );
            assert_eq!(
                ioctl1(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    as_fd,
                    make_nv_ioctl(b'A', 0x01, 4, true, false),
                    &gpu_fd.to_le_bytes(),
                    0,
                )
                .0,
                NvResult::Success.as_u32()
            );

            // Map pb_guest_va -> GPU VA 0x20_0000.
            let mut c = [0u8; 8];
            c[0..4].copy_from_slice(&0x1000_u32.to_le_bytes());
            let (_, cout) = ioctl1(
                &mut booted,
                &mut hle,
                &mut host_ops,
                &mut tls_alloc,
                nvmap_fd,
                make_nv_ioctl(0x01, 0x01, 8, true, true),
                &c,
                8,
            );
            let handle = u32::from_le_bytes(cout[4..8].try_into().unwrap());
            let mut a = [0u8; 32];
            a[0..4].copy_from_slice(&handle.to_le_bytes());
            a[12..16].copy_from_slice(&0x1000_u32.to_le_bytes());
            a[24..32].copy_from_slice(&pb_guest_va.get().to_le_bytes());
            assert_eq!(
                ioctl1(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    nvmap_fd,
                    make_nv_ioctl(0x01, 0x04, 32, true, true),
                    &a,
                    32,
                )
                .0,
                NvResult::Success.as_u32()
            );
            let mut m = [0u8; 40];
            m[8..12].copy_from_slice(&handle.to_le_bytes());
            m[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
            let (mrc, mout) = ioctl1(
                &mut booted,
                &mut hle,
                &mut host_ops,
                &mut tls_alloc,
                as_fd,
                make_nv_ioctl(b'A', 0x06, 40, true, true),
                &m,
                40,
            );
            assert_eq!(mrc, NvResult::Success.as_u32());
            let pb_gpu_va = u64::from_le_bytes(mout[32..40].try_into().unwrap());

            // 1. Unmapped GPU VA -> InvalidAddress.
            let unmapped_entry = make_gpfifo_word(pb_gpu_va + 0x10_0000, 2);
            assert_eq!(
                submit_inline(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    gpu_fd,
                    &[unmapped_entry],
                ),
                NvResult::InvalidAddress.as_u32()
            );

            // 2. Unsupported 3D draw op is skipped cleanly per-op (`skip_failed`), returning Success
            //    while keeping the channel healthy for subsequent submits.
            let mut words_3d = Vec::new();
            push_maxwell_one(
                &mut words_3d,
                0,
                puller_method::SET_OBJECT,
                MaxwellEngineClass::Maxwell3d as u32,
            );
            push_maxwell_one(&mut words_3d, 0, maxwell3d_reg::DRAW_BEGIN, 1);
            push_maxwell_one(&mut words_3d, 0, maxwell3d_reg::DRAW_END, 0);
            let mut bytes_3d = Vec::with_capacity(words_3d.len() * 4);
            for &w in &words_3d {
                bytes_3d.extend_from_slice(&w.to_le_bytes());
            }
            hle.write_bytes(pb_guest_va, WriterId::HleService(0), &bytes_3d)
                .unwrap();
            let draw_entry = make_gpfifo_word(pb_gpu_va, words_3d.len());
            assert_eq!(
                submit_inline(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    gpu_fd,
                    &[draw_entry],
                ),
                NvResult::Success.as_u32()
            );

            // 3. Out-of-range syncpoint ID (200 >= 192) -> BadValue.
            let mut words_bad_sp = Vec::new();
            push_maxwell_one(&mut words_bad_sp, 0, puller_method::SYNCPOINT_PAYLOAD, 0);
            push_maxwell_one(
                &mut words_bad_sp,
                0,
                puller_method::SYNCPOINT_ACTION,
                1 | (200 << 8),
            );
            let mut bytes_bad_sp = Vec::with_capacity(words_bad_sp.len() * 4);
            for &w in &words_bad_sp {
                bytes_bad_sp.extend_from_slice(&w.to_le_bytes());
            }
            hle.write_bytes(pb_guest_va, WriterId::HleService(0), &bytes_bad_sp)
                .unwrap();
            let bad_sp_entry = make_gpfifo_word(pb_gpu_va, words_bad_sp.len());
            assert_eq!(
                submit_inline(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    gpu_fd,
                    &[bad_sp_entry],
                ),
                NvResult::BadValue.as_u32()
            );

            // 4. Channel close cleanup (`#99 [B2]`): 65 sequential open -> bind -> submit -> close
            //    cycles must succeed cleanly without exhausting MAX_GPU_CHANNELS = 64.
            let close_dev = |booted: &mut super::BootedGuest,
                             hle: &mut viberden_host_mem::HostMemoryAccessGuard<
                '_,
                super::PublishedTranslator,
                super::DynamicGpuProducerLander,
            >,
                             host_ops: &mut SingleHostOps<'_, '_>,
                             tls_alloc: &mut viberden_hos::svc_abi::TlsSlotAllocator,
                             fd: i32|
             -> u32 {
                let resp = do_ipc(
                    booted,
                    hle,
                    host_ops,
                    tls_alloc,
                    &build_nv_cmif_req(&[], &[], &[], 2, &fd.to_le_bytes()),
                );
                let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
                assert_eq!(rc, 0);
                u32::from_le_bytes(raw_out[0..4].try_into().unwrap())
            };

            let mut empty_pb = Vec::new();
            push_maxwell_one(&mut empty_pb, 0, puller_method::SYNCPOINT_PAYLOAD, 0);
            let mut empty_pb_bytes = Vec::with_capacity(empty_pb.len() * 4);
            for &w in &empty_pb {
                empty_pb_bytes.extend_from_slice(&w.to_le_bytes());
            }
            hle.write_bytes(pb_guest_va, WriterId::HleService(0), &empty_pb_bytes)
                .unwrap();
            let noop_entry = make_gpfifo_word(pb_gpu_va, empty_pb.len());
            assert_eq!(
                submit_inline(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    gpu_fd,
                    &[noop_entry],
                ),
                NvResult::Success.as_u32()
            );
            assert_eq!(
                close_dev(&mut booted, &mut hle, &mut host_ops, &mut tls_alloc, gpu_fd),
                NvResult::Success.as_u32()
            );

            for _ in 0..=super::MAX_GPU_CHANNELS {
                let seq_fd = open_dev(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    "/dev/nvhost-gpu",
                );
                assert_eq!(
                    ioctl1(
                        &mut booted,
                        &mut hle,
                        &mut host_ops,
                        &mut tls_alloc,
                        as_fd,
                        make_nv_ioctl(b'A', 0x01, 4, true, false),
                        &seq_fd.to_le_bytes(),
                        0,
                    )
                    .0,
                    NvResult::Success.as_u32()
                );
                assert_eq!(
                    submit_inline(
                        &mut booted,
                        &mut hle,
                        &mut host_ops,
                        &mut tls_alloc,
                        seq_fd,
                        &[noop_entry],
                    ),
                    NvResult::Success.as_u32()
                );
                assert_eq!(
                    close_dev(&mut booted, &mut hle, &mut host_ops, &mut tls_alloc, seq_fd),
                    NvResult::Success.as_u32()
                );
            }

            // 5. Simultaneous channel cap: 64 simultaneous channels succeed and the 65th fails
            //    closed at MAX_GPU_CHANNELS = 64 with InsufficientMemory.
            let mut open_channels = Vec::with_capacity(super::MAX_GPU_CHANNELS);
            for _ in 0..super::MAX_GPU_CHANNELS {
                let extra_fd = open_dev(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    "/dev/nvhost-gpu",
                );
                assert_eq!(
                    ioctl1(
                        &mut booted,
                        &mut hle,
                        &mut host_ops,
                        &mut tls_alloc,
                        as_fd,
                        make_nv_ioctl(b'A', 0x01, 4, true, false),
                        &extra_fd.to_le_bytes(),
                        0,
                    )
                    .0,
                    NvResult::Success.as_u32()
                );
                assert_eq!(
                    submit_inline(
                        &mut booted,
                        &mut hle,
                        &mut host_ops,
                        &mut tls_alloc,
                        extra_fd,
                        &[noop_entry],
                    ),
                    NvResult::Success.as_u32()
                );
                open_channels.push(extra_fd);
            }
            let overflow_fd = open_dev(
                &mut booted,
                &mut hle,
                &mut host_ops,
                &mut tls_alloc,
                "/dev/nvhost-gpu",
            );
            assert_eq!(
                ioctl1(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    as_fd,
                    make_nv_ioctl(b'A', 0x01, 4, true, false),
                    &overflow_fd.to_le_bytes(),
                    0,
                )
                .0,
                NvResult::Success.as_u32()
            );
            assert_eq!(
                submit_inline(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    overflow_fd,
                    &[noop_entry],
                ),
                NvResult::InsufficientMemory.as_u32()
            );

            // Closing one simultaneous channel immediately frees an executor slot for overflow_fd.
            let freed_fd = open_channels.pop().unwrap();
            assert_eq!(
                close_dev(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    freed_fd,
                ),
                NvResult::Success.as_u32()
            );
            assert_eq!(
                submit_inline(
                    &mut booted,
                    &mut hle,
                    &mut host_ops,
                    &mut tls_alloc,
                    overflow_fd,
                    &[noop_entry],
                ),
                NvResult::Success.as_u32()
            );
        }

        teardown_host_memory(&host).unwrap();

        #[cfg(feature = "dynarmic")]
        {
            let fm_host = super::create_host_memory_with_fastmem(0x20_0000).unwrap();
            {
                let _gpu_guard = fm_host.open_producer_view(super::GPU_WRITER_ID).unwrap();
            }
            teardown_host_memory(&fm_host).unwrap();
        }
    }

    fn build_synthetic_maxwell3d_vs_and_fs() -> (Vec<u8>, Vec<u8>) {
        const PRED_PT: u64 = 7 << 16;
        let enc_nop = (0x50B0u64 << 48) | PRED_PT;
        let enc_exit = (0xE300u64 << 48) | PRED_PT | 0x0F;
        let enc_ald_vec4 =
            (0xEFD8u64 << 48) | (3u64 << 47) | (0x80u64 << 20) | PRED_PT | (255u64 << 8);
        let enc_ast_pos =
            (0xEFF0u64 << 48) | (3u64 << 47) | (0x70u64 << 20) | PRED_PT | (255u64 << 8);
        let enc_ldc = |dest: u8, byte_off: u16| -> u64 {
            (0xEF90u64 << 48)
                | (4u64 << 48)
                | (u64::from(byte_off) << 20)
                | PRED_PT
                | (255u64 << 8)
                | u64::from(dest)
        };
        let pack_bundles = |insns: &[u64]| -> Vec<u8> {
            let mut out = Vec::new();
            for chunk in insns.chunks(3) {
                out.extend_from_slice(&0u64.to_le_bytes());
                for i in 0..3 {
                    let word = chunk.get(i).copied().unwrap_or(enc_nop);
                    out.extend_from_slice(&word.to_le_bytes());
                }
            }
            out
        };

        // 80-byte VTG Vertex SPH: input generic 0 xyzw, output position xyzw.
        let mut vs_hdr = [0u8; 80];
        let vs_common0: u32 = 1u32 | (3 << 5) | (1 << 10) | (1 << 17);
        vs_hdr[0..4].copy_from_slice(&vs_common0.to_le_bytes());
        vs_hdr[24] = 0x0F;
        vs_hdr[53] = 0xF0;
        let mut vs = Vec::from(vs_hdr);
        vs.extend_from_slice(&pack_bundles(&[enc_ald_vec4, enc_ast_pos, enc_exit]));

        // 80-byte PS Fragment SPH: output target 0 rgba.
        let mut fs_hdr = [0u8; 80];
        let fs_common0: u32 = 2u32 | (3 << 5) | (5 << 10) | (1 << 17);
        fs_hdr[0..4].copy_from_slice(&fs_common0.to_le_bytes());
        fs_hdr[72..76].copy_from_slice(&0x0Fu32.to_le_bytes());
        let mut fs = Vec::from(fs_hdr);
        fs.extend_from_slice(&pack_bundles(&[
            enc_ldc(0, 0),
            enc_ldc(1, 4),
            enc_ldc(2, 8),
            enc_ldc(3, 12),
            enc_exit,
        ]));
        (vs, fs)
    }

    fn build_maxwell3d_clear_and_draw_pb(gpu_base: u64, vb_len: u64, w: u32, h: u32) -> Vec<u32> {
        use viberden_gpu_core::maxwell::maxwell3d_reg;
        use viberden_hw_spec::maxwell::{MaxwellEngineClass, puller_method};

        let (prog_base, vs_off, fs_off) = (gpu_base, 0u32, 0x400u32);
        let (vb_va, cb_va, rt_va) = (gpu_base + 0x1000, gpu_base + 0x1100, gpu_base + 0x2000);

        let push_inc = |words: &mut Vec<u32>, method: u16, args: &[u32]| {
            let count = u32::try_from(args.len()).unwrap();
            words.push((1u32 << 29) | (count << 16) | u32::from(method));
            words.extend_from_slice(args);
        };
        let push_non_inc = |words: &mut Vec<u32>, method: u16, args: &[u32]| {
            let count = u32::try_from(args.len()).unwrap();
            words.push((3u32 << 29) | (count << 16) | u32::from(method));
            words.extend_from_slice(args);
        };
        let hi = |va: u64| u32::try_from((va >> 32) & 0xFFFF_FFFF).unwrap();
        let lo = |va: u64| u32::try_from(va & 0xFFFF_FFFF).unwrap();

        let mut pb = Vec::new();
        push_maxwell_one(
            &mut pb,
            0,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::Maxwell3d as u32,
        );
        // Pitch-linear Rgba8Unorm (0xD5) RT[0].
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[hi(rt_va), lo(rt_va), w * 4, h, 0xD5, 1 << 12, 1],
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::RT_CONTROL, 1);

        let half_w = f32::from(u16::try_from(w).unwrap()) * 0.5;
        let half_h = f32::from(u16::try_from(h).unwrap()) * 0.5;
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                half_w.to_bits(),
                half_h.to_bits(),
                1.0f32.to_bits(),
                half_w.to_bits(),
                half_h.to_bits(),
                0.0f32.to_bits(),
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0f32.to_bits(), 1.0f32.to_bits()],
        );
        // Clear RT[0] to solid blue (0, 0, 1, 1).
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::CLEAR_SURFACE, 0x3C);

        // Upload solid green (0, 1, 0, 1) into fragment constant buffer 0.
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH,
            hi(cb_va),
        );
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            lo(cb_va),
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_maxwell_one(&mut pb, 0, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);

        // Bind VS + FS programs and vertex stream 0 (vec4 f32, stride 16).
        push_inc(
            &mut pb,
            maxwell3d_reg::PROGRAM_REGION_BASE,
            &[hi(prog_base), lo(prog_base)],
        );
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, vs_off]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, fs_off]);
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | 0x10, hi(vb_va), lo(vb_va)],
        );
        let vb_limit = vb_va + vb_len - 1;
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[hi(vb_limit), lo(vb_limit)],
        );
        // Location 0: stream 0, offset 0, size 0x01 (4x32), format 7 (Float).
        let attrib0 = (0x01u32 << 21) | (7u32 << 27);
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            attrib0,
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);

        // DRAW_VERTEX_ARRAY: TriangleList (4), first=0, count=3.
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::DRAW_END, 0);
        pb
    }

    struct NvDrvTestClient<'a, 'h> {
        booted: &'a mut super::BootedGuest,
        hle: viberden_host_mem::HostMemoryAccessGuard<
            'h,
            super::PublishedTranslator,
            super::DynamicGpuProducerLander,
        >,
        host_ops: SingleHostOps<'a, 'h>,
        tls_alloc: viberden_hos::svc_abi::TlsSlotAllocator,
        nv_gh: u32,
        a_addr: u64,
        inline_addr: u64,
        b_addr: u64,
    }

    impl NvDrvTestClient<'_, '_> {
        fn do_ipc(&mut self, req: &[u8; IPC_BUFFER_SIZE]) -> [u8; IPC_BUFFER_SIZE] {
            use viberden_hos::svc::SvcId;
            let tls_va = self.booted.plan.tls_va;
            self.hle
                .write_bytes(tls_va, WriterId::HleService(0), req)
                .unwrap();
            let mut ctx = CpuContext::default();
            ctx.x[0] = u64::from(self.nv_gh);
            viberden_hos::svc_abi::handle_svc(
                u16::from(SvcId::SendSyncRequest.as_u8()),
                self.booted.main_thread,
                tls_va,
                &mut ctx,
                &mut self.booted.kernel,
                &mut self.hle,
                &mut self.host_ops,
                &mut self.booted.ipc,
                &mut self.tls_alloc,
                false,
            )
            .unwrap();
            assert_eq!(ctx.x[0], 0);
            let mut resp = [0u8; IPC_BUFFER_SIZE];
            self.hle.read_bytes(tls_va, &mut resp).unwrap();
            resp
        }

        fn open_dev(&mut self, path: &str) -> i32 {
            self.hle
                .write_bytes(
                    GuestVAddr::new(self.a_addr),
                    WriterId::HleService(0),
                    path.as_bytes(),
                )
                .unwrap();
            let resp = self.do_ipc(&build_nv_cmif_req(
                &[],
                &[(self.a_addr, u64::try_from(path.len()).unwrap())],
                &[],
                0,
                &[],
            ));
            let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
            assert_eq!(rc, 0);
            i32::from_le_bytes(raw_out[0..4].try_into().unwrap())
        }

        fn ioctl1(&mut self, fd: i32, code: u32, input: &[u8], out_len: usize) -> (u32, Vec<u8>) {
            self.hle
                .write_bytes(GuestVAddr::new(self.a_addr), WriterId::HleService(0), input)
                .unwrap();
            if out_len > 0 {
                self.hle
                    .write_bytes(
                        GuestVAddr::new(self.b_addr),
                        WriterId::HleService(0),
                        &vec![0u8; out_len],
                    )
                    .unwrap();
            }
            let mut raw = [0u8; 8];
            raw[0..4].copy_from_slice(&fd.to_le_bytes());
            raw[4..8].copy_from_slice(&code.to_le_bytes());
            let b_bufs = if out_len == 0 {
                Vec::new()
            } else {
                vec![(self.b_addr, u64::try_from(out_len).unwrap())]
            };
            let resp = self.do_ipc(&build_nv_cmif_req(
                &[],
                &[(self.a_addr, u64::try_from(input.len()).unwrap())],
                &b_bufs,
                1,
                &raw,
            ));
            let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
            assert_eq!(rc, 0);
            let nvres = u32::from_le_bytes(raw_out[0..4].try_into().unwrap());
            let mut out_bytes = vec![0u8; out_len];
            if out_len > 0 {
                self.hle
                    .read_bytes(GuestVAddr::new(self.b_addr), &mut out_bytes)
                    .unwrap();
            }
            (nvres, out_bytes)
        }

        fn submit_inline(&mut self, fd: i32, entry: u64) -> u32 {
            let mut hdr = [0u8; 24];
            hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
            self.hle
                .write_bytes(GuestVAddr::new(self.a_addr), WriterId::HleService(0), &hdr)
                .unwrap();
            self.hle
                .write_bytes(
                    GuestVAddr::new(self.inline_addr),
                    WriterId::HleService(0),
                    &entry.to_le_bytes(),
                )
                .unwrap();
            self.hle
                .write_bytes(
                    GuestVAddr::new(self.b_addr),
                    WriterId::HleService(0),
                    &[0u8; 24],
                )
                .unwrap();
            let mut raw = [0u8; 8];
            raw[0..4].copy_from_slice(&fd.to_le_bytes());
            raw[4..8].copy_from_slice(&make_nv_ioctl(b'H', 0x1B, 24, true, true).to_le_bytes());
            let resp = self.do_ipc(&build_nv_cmif_req(
                &[],
                &[(self.a_addr, 24), (self.inline_addr, 8)],
                &[(self.b_addr, 24)],
                11,
                &raw,
            ));
            let (rc, raw_out) = parse_cmif_resp_raw_out(&resp);
            assert_eq!(rc, 0);
            u32::from_le_bytes(raw_out[0..4].try_into().unwrap())
        }

        fn write_words(&mut self, guest_va: u64, words: &[u32]) {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.hle
                .write_bytes(GuestVAddr::new(guest_va), WriterId::HleService(0), &bytes)
                .unwrap();
        }

        fn submit_words(
            &mut self,
            gpu_fd: i32,
            pb_guest_va: u64,
            pb_gpu_va: u64,
            words: &[u32],
        ) -> u32 {
            self.write_words(pb_guest_va, words);
            self.submit_inline(gpu_fd, make_gpfifo_word(pb_gpu_va, words.len()))
        }

        fn map_nvmap_handle_ex(
            &mut self,
            as_fd: i32,
            nvmap_handle: u32,
            buffer_offset: u64,
            mapping_size: u64,
            fixed_gpu_va: Option<u64>,
        ) -> u64 {
            use viberden_hos::services::nvdrv::NvResult;
            let mut map_in = [0u8; 40];
            if let Some(gpu_va) = fixed_gpu_va {
                map_in[0..4].copy_from_slice(&1u32.to_le_bytes()); // MAPPING_FLAG_FIXED
                map_in[32..40].copy_from_slice(&gpu_va.to_le_bytes());
            }
            map_in[8..12].copy_from_slice(&nvmap_handle.to_le_bytes());
            map_in[16..24].copy_from_slice(&buffer_offset.to_le_bytes());
            map_in[24..32].copy_from_slice(&mapping_size.to_le_bytes());
            let (mrc, mout) = self.ioctl1(
                as_fd,
                make_nv_ioctl(b'A', 0x06, 40, true, true),
                &map_in,
                40,
            );
            assert_eq!(mrc, NvResult::Success.as_u32());
            u64::from_le_bytes(mout[32..40].try_into().unwrap())
        }

        fn setup_gpu_channel_and_map(
            &mut self,
            tmem_gh: u32,
            gpu_mem_guest_va: u64,
            gpu_mem_bytes: u32,
        ) -> (i32, u64) {
            let (_as_fd, gpu_fd, _nvmap_handle, gpu_base) =
                self.setup_gpu_channel_and_map_ext(tmem_gh, gpu_mem_guest_va, gpu_mem_bytes);
            (gpu_fd, gpu_base)
        }

        fn setup_gpu_channel_and_map_ext(
            &mut self,
            tmem_gh: u32,
            gpu_mem_guest_va: u64,
            gpu_mem_bytes: u32,
        ) -> (i32, i32, u32, u64) {
            use viberden_hos::services::nvdrv::NvResult;
            let init_resp = self.do_ipc(&build_nv_cmif_req(
                &[0xFFFF_8001, tmem_gh],
                &[],
                &[],
                3,
                &0x0001_0000_u32.to_le_bytes(),
            ));
            assert_eq!(
                u32::from_le_bytes(
                    parse_cmif_resp_raw_out(&init_resp).1[0..4]
                        .try_into()
                        .unwrap()
                ),
                NvResult::Success.as_u32()
            );
            let nvmap_fd = self.open_dev("/dev/nvmap");
            let as_fd = self.open_dev("/dev/nvhost-as-gpu");
            let gpu_fd = self.open_dev("/dev/nvhost-gpu");

            let mut init_as = [0u8; 40];
            init_as[0..4].copy_from_slice(&0x2_0000_u32.to_le_bytes());
            assert_eq!(
                self.ioctl1(
                    as_fd,
                    make_nv_ioctl(b'A', 0x09, 40, true, true),
                    &init_as,
                    40
                )
                .0,
                NvResult::Success.as_u32()
            );
            assert_eq!(
                self.ioctl1(
                    as_fd,
                    make_nv_ioctl(b'A', 0x01, 4, true, false),
                    &gpu_fd.to_le_bytes(),
                    0,
                )
                .0,
                NvResult::Success.as_u32()
            );

            let mut create_in = [0u8; 8];
            create_in[0..4].copy_from_slice(&gpu_mem_bytes.to_le_bytes());
            let (crc, cout) = self.ioctl1(
                nvmap_fd,
                make_nv_ioctl(0x01, 0x01, 8, true, true),
                &create_in,
                8,
            );
            assert_eq!(crc, NvResult::Success.as_u32());
            let nvmap_handle = u32::from_le_bytes(cout[4..8].try_into().unwrap());

            let mut alloc_in = [0u8; 32];
            alloc_in[0..4].copy_from_slice(&nvmap_handle.to_le_bytes());
            alloc_in[12..16].copy_from_slice(&0x1000_u32.to_le_bytes());
            alloc_in[24..32].copy_from_slice(&gpu_mem_guest_va.to_le_bytes());
            assert_eq!(
                self.ioctl1(
                    nvmap_fd,
                    make_nv_ioctl(0x01, 0x04, 32, true, true),
                    &alloc_in,
                    32
                )
                .0,
                NvResult::Success.as_u32()
            );

            let gpu_base =
                self.map_nvmap_handle_ex(as_fd, nvmap_handle, 0, u64::from(gpu_mem_bytes), None);
            (as_fd, gpu_fd, nvmap_handle, gpu_base)
        }
    }

    #[test]
    fn cli_maxwell_gpu_backend_rtx_e2e_nvhost_gpu_3d_clear_draw_and_fail_closed() {
        use std::sync::Arc;
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::services::nvdrv::NvResult;

        let nro_bytes = build_full_exercise_nro();
        let host = Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());

        {
            let mut publisher = super::HostMappingPublisher::new(host.as_ref());
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            let gpu_diag = super::attach_maxwell_gpu_backend(
                &booted.nvdrv_state,
                vec![Arc::clone(&host)],
                &PolicySet::default(),
            )
            .unwrap();

            // Map 6 contiguous guest pages:
            // +0x0000 IPC scratch, +0x1000 shaders, +0x2000 VB+CB, +0x3000 RT0, +0x4000 PB1, +0x5000 PB2.
            let base_va =
                booted.plan.stack_base_va.get() + booted.plan.stack_size.get() + 0x10_0000;
            super::map_fresh_region(
                &mut booted.kernel,
                &mut publisher,
                GuestVAddr::new(base_va),
                ByteLen::new(0x6000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                None,
            )
            .unwrap();

            let gpu_mem_guest_va = base_va + 0x1000;
            let (prog_guest_va, vb_guest_va, rt_guest_va, pb1_guest_va, pb2_guest_va) = (
                gpu_mem_guest_va,
                gpu_mem_guest_va + 0x1000,
                gpu_mem_guest_va + 0x2000,
                gpu_mem_guest_va + 0x3000,
                gpu_mem_guest_va + 0x4000,
            );

            let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
            let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
            booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
            let tmem_obj = booted.kernel.create_event_object(false).unwrap();
            let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();

            let tls_va = booted.plan.tls_va;
            let mut client = NvDrvTestClient {
                booted: &mut booted,
                hle: host.open_producer_view(WriterId::HleService(0)).unwrap(),
                host_ops: SingleHostOps {
                    publisher: &mut publisher,
                },
                tls_alloc: viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1),
                nv_gh,
                a_addr: base_va,
                inline_addr: base_va + 0x400,
                b_addr: base_va + 0x800,
            };
            let (gpu_fd, gpu_base) =
                client.setup_gpu_channel_and_map(tmem_gh, gpu_mem_guest_va, 0x5000);

            // Write VS + FS bytecode and half-screen triangle vertex buffer into guest RAM.
            let (vs_bytes, fs_bytes) = build_synthetic_maxwell3d_vs_and_fs();
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(prog_guest_va),
                    WriterId::HleService(0),
                    &vs_bytes,
                )
                .unwrap();
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(prog_guest_va + 0x400),
                    WriterId::HleService(0),
                    &fs_bytes,
                )
                .unwrap();

            let verts_f32: [f32; 12] = [
                -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0,
            ];
            let vertex_bytes: Vec<u8> = verts_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(vb_guest_va),
                    WriterId::HleService(0),
                    &vertex_bytes,
                )
                .unwrap();

            let (w, h) = (16u32, 16u32);
            let pb1_words = build_maxwell3d_clear_and_draw_pb(
                gpu_base,
                u64::try_from(vertex_bytes.len()).unwrap(),
                w,
                h,
            );
            // Submit via Ioctl2 SubmitGpfifo -> CliMaxwellGpuBackend -> VkMaxwell3dSink (RTX 5060 Ti).
            assert_eq!(
                client.submit_words(gpu_fd, pb1_guest_va, gpu_base + 0x3000, &pb1_words),
                NvResult::Success.as_u32()
            );

            // Read guest RT[0] pages directly from CliHostMemory and assert exact RGBA pixels.
            let mut rt_pixels = vec![0u8; usize::try_from(w * h * 4).unwrap()];
            client
                .hle
                .read_bytes(GuestVAddr::new(rt_guest_va), &mut rt_pixels)
                .unwrap();
            let px_at = |x: usize, y: usize| {
                let off = (y * usize::try_from(w).unwrap() + x) * 4;
                &rt_pixels[off..off + 4]
            };
            assert_eq!(px_at(2, 2), [0, 255, 0, 255]);
            assert_eq!(px_at(13, 13), [0, 0, 255, 255]);

            assert_rtx_e2e_followup_submits(&mut client, gpu_fd, pb2_guest_va, gpu_base + 0x4000);
            assert_rtx_e2e_gpu_diag(&gpu_diag);
        }

        teardown_host_memory(&host).unwrap();
    }

    fn assert_rtx_e2e_followup_submits(
        client: &mut NvDrvTestClient<'_, '_>,
        gpu_fd: i32,
        pb_guest_va: u64,
        pb_gpu_va: u64,
    ) {
        use viberden_gpu_core::maxwell::maxwell3d_reg;
        use viberden_hos::services::nvdrv::NvResult;

        let mut pb = Vec::new();
        let mut run_pb = |ops: &[(u16, u32)], expect: NvResult| {
            pb.clear();
            for &(m, v) in ops {
                push_maxwell_one(&mut pb, 0, m, v);
            }
            assert_eq!(
                client.submit_words(gpu_fd, pb_guest_va, pb_gpu_va, &pb),
                expect.as_u32()
            );
        };
        // Wave 13: base_instance != 0 succeeds; invalid GL_CULL_FACE, partial SRGB clear,
        // and invalid RT height=0 are skipped cleanly per-op (`skip_failed`) without crashing submit.
        run_pb(
            &[
                (maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, 1),
                (maxwell3d_reg::DRAW_BEGIN, 4),
                (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
                (maxwell3d_reg::DRAW_END, 0),
            ],
            NvResult::Success,
        );
        run_pb(
            &[
                (maxwell3d_reg::GL_CULL_TEST_ENABLED, 1),
                (maxwell3d_reg::GL_CULL_FACE, 0x9999),
                (maxwell3d_reg::DRAW_BEGIN, 4),
                (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
                (maxwell3d_reg::DRAW_END, 0),
            ],
            NvResult::Success,
        );
        run_pb(
            &[
                (maxwell3d_reg::RT_BASE + 4, 0xD6),
                (maxwell3d_reg::CLEAR_SURFACE, 0x04),
            ],
            NvResult::Success,
        );
        run_pb(
            &[
                (maxwell3d_reg::RT_BASE + 4, 0xD5),
                (maxwell3d_reg::RT_BASE + 3, 0),
                (maxwell3d_reg::CLEAR_SURFACE, 0x3C),
            ],
            NvResult::BadValue,
        );
    }

    fn assert_rtx_e2e_gpu_diag(
        gpu_diag: &std::sync::Arc<std::sync::Mutex<super::CliGpuExecDiagnostics>>,
    ) {
        let snap = super::snapshot_gpu_exec_diag(gpu_diag);
        assert_eq!(snap.vk_validation, cfg!(debug_assertions));
        assert_eq!(snap.submits_ok, 4);
        assert_eq!(snap.clears_3d, 1);
        assert_eq!(snap.draws_3d, 2);
        assert_eq!(snap.exec_errors_overflow, 0);
        assert_eq!(snap.exec_errors.len(), 3);
        assert_eq!(
            snap.exec_errors
                .get("unsupported Maxwell GPU operation: maxwell3d_cull_face")
                .copied(),
            Some(1)
        );
        assert_eq!(
            snap.exec_errors
                .get("unsupported Maxwell GPU operation: maxwell3d_partial_clear_format")
                .copied(),
            Some(1)
        );
        let expected_unbound_rt = viberden_gpu_core::maxwell::GpuExecError::Front(
            viberden_gpu_core::maxwell::MaxwellFrontError::InvalidEngineConfig(
                "CLEAR_SURFACE targets unbound RT",
            ),
        )
        .to_string();
        assert_eq!(snap.exec_errors.get(&expected_unbound_rt).copied(), Some(1));
    }

    #[test]
    fn cli_gpu_exec_diagnostics_caps_error_kinds_and_formats_vk_backend_detail() {
        use viberden_gpu_core::maxwell::{GpuExecError, SubmitStats};

        let mut diag = super::CliGpuExecDiagnostics::new(false);
        assert!(!diag.vk_validation);
        diag.record_ok(SubmitStats {
            clears_3d: 1,
            draws_3d: 2,
            blits_2d: 3,
            blits_2d_cpu_fallback: 2,
            dma_copies: 4,
            dma_clears: 5,
            i2m_uploads: 6,
            ..Default::default()
        });
        assert_eq!(diag.submits_ok, 1);
        assert_eq!(diag.clears_3d, 1);
        assert_eq!(diag.draws_3d, 2);
        assert_eq!(diag.blits_2d, 3);
        assert_eq!(diag.blits_2d_cpu_fallback, 2);
        assert_eq!(diag.dma_ops, 9);
        assert_eq!(diag.i2m_uploads, 6);

        for i in 0..super::MAX_GPU_EXEC_ERROR_KINDS {
            diag.record_err(format!("err_{i}"));
        }
        assert_eq!(diag.exec_errors.len(), super::MAX_GPU_EXEC_ERROR_KINDS);
        assert_eq!(diag.exec_errors_overflow, 0);

        // Existing key increments without overflowing.
        diag.record_err(String::from("err_0"));
        assert_eq!(diag.exec_errors.get("err_0").copied(), Some(2));
        assert_eq!(diag.exec_errors_overflow, 0);

        // New keys past MAX_GPU_EXEC_ERROR_KINDS increment exec_errors_overflow.
        diag.record_err(String::from("overflow_1"));
        diag.record_err(String::from("overflow_2"));
        assert_eq!(diag.exec_errors.len(), super::MAX_GPU_EXEC_ERROR_KINDS);
        assert_eq!(diag.exec_errors_overflow, 2);

        // format_gpu_exec_error_label routes 3D errors to vk_3d_error, compute errors to
        // vk_compute_error, and 2D errors to vk_2d_error without cross-sink masking.
        assert_eq!(
            super::format_gpu_exec_error_label(
                &GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"),
                Some("Vulkan `vkCreateImage` failed: VkResult(-2)"),
                Some("stale_compute_detail"),
                Some("stale_2d_detail"),
            ),
            "maxwell3d_vk_backend_error: Vulkan `vkCreateImage` failed: VkResult(-2)"
        );
        assert_eq!(
            super::format_gpu_exec_error_label(
                &GpuExecError::InvalidSurface("maxwell3d_vs_translate_failed"),
                Some("unsupported Maxwell opcode 0xFFFF"),
                None,
                None,
            ),
            "maxwell3d_vs_translate_failed: unsupported Maxwell opcode 0xFFFF"
        );
        assert_eq!(
            super::format_gpu_exec_error_label(
                &GpuExecError::InvalidSurface("maxwell3d_fs_translate_failed"),
                Some("invalid fragment header"),
                None,
                None,
            ),
            "maxwell3d_fs_translate_failed: invalid fragment header"
        );
        assert_eq!(
            super::format_gpu_exec_error_label(
                &GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"),
                None,
                Some("stale_compute_detail"),
                Some("stale_2d_detail"),
            ),
            "invalid Maxwell surface configuration: maxwell3d_vk_backend_error"
        );
        for compute_tag in [
            "vk_compute_init_failed",
            "kepler_compute_shader_translate_failed",
            "vk_compute_dispatch_failed",
            "vk_compute_worker_disconnected",
        ] {
            assert_eq!(
                super::format_gpu_exec_error_label(
                    &GpuExecError::InvalidSurface(compute_tag),
                    Some("stale_3d_detail"),
                    Some("compute_detail"),
                    Some("stale_2d_detail"),
                ),
                format!("{compute_tag}: compute_detail")
            );
            assert_eq!(
                super::format_gpu_exec_error_label(
                    &GpuExecError::InvalidSurface(compute_tag),
                    Some("stale_3d_detail"),
                    None,
                    Some("stale_2d_detail"),
                ),
                format!("invalid Maxwell surface configuration: {compute_tag}")
            );
        }
        for tag_2d in [
            "fermi2d_vk_init",
            "fermi2d_vk_blit",
            "fermi2d_worker_spawn",
            "fermi2d_worker_send",
            "fermi2d_worker_recv",
            "fermi2d_worker_dead",
        ] {
            assert_eq!(
                super::format_gpu_exec_error_label(
                    &GpuExecError::UnsupportedOp { op: tag_2d },
                    Some("stale_3d_detail"),
                    Some("stale_compute_detail"),
                    Some("vk_2d_detail"),
                ),
                format!("{tag_2d}: vk_2d_detail")
            );
            assert_eq!(
                super::format_gpu_exec_error_label(
                    &GpuExecError::UnsupportedOp { op: tag_2d },
                    Some("stale_3d_detail"),
                    Some("stale_compute_detail"),
                    None,
                ),
                GpuExecError::UnsupportedOp { op: tag_2d }.to_string()
            );
        }
        assert_eq!(
            super::format_gpu_exec_error_label(
                &GpuExecError::InvalidSurface("other_surface_err"),
                Some("stale_detail"),
                Some("stale_compute_detail"),
                Some("stale_2d_detail"),
            ),
            "invalid Maxwell surface configuration: other_surface_err"
        );
    }

    fn build_combined_rt_zeta_clear_pb(rt_va: u64, zeta_va: u64) -> Vec<u32> {
        use viberden_gpu_core::maxwell::maxwell3d_reg;
        let mut pb = Vec::new();
        push_maxwell_one(&mut pb, 0, 0x0000, 0xB197);
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::RT_BASE,
            u32::try_from(rt_va >> 32).unwrap(),
        );
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::RT_BASE + 1,
            u32::try_from(rt_va & 0xFFFF_FFFF).unwrap(),
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::RT_BASE + 2, 16);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::RT_BASE + 3, 4);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::RT_BASE + 4, 0xD5);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::RT_BASE + 5, 1 << 12);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::RT_BASE + 6, 1);
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::ZETA_BASE,
            u32::try_from(zeta_va >> 32).unwrap(),
        );
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::ZETA_BASE + 1,
            u32::try_from(zeta_va & 0xFFFF_FFFF).unwrap(),
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::ZETA_BASE + 2, 0x0A);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::ZETA_BASE + 3, 1 << 12);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::ZETA_BASE + 4, 0);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::ZETA_SIZE_BASE, 4);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::ZETA_SIZE_BASE + 1, 4);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::ZETA_SIZE_BASE + 2, 1);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::ZETA_ENABLE, 1);
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            1.0f32.to_bits(),
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::CLEAR_COLOR_BASE + 1, 0);
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::CLEAR_COLOR_BASE + 2, 0);
        push_maxwell_one(
            &mut pb,
            0,
            maxwell3d_reg::CLEAR_COLOR_BASE + 3,
            1.0f32.to_bits(),
        );
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::CLEAR_DEPTH, 0.0f32.to_bits());
        push_maxwell_one(&mut pb, 0, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        pb
    }

    #[test]
    fn cli_nvdrv_b2_aliased_map_buffer_ex_rt_zeta_rejects_without_mutation() {
        use std::sync::Arc;
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::services::nvdrv::NvResult;
        use viberden_memory_model::GuestMemoryAccess;

        let nro_bytes = build_full_exercise_nro();
        let host = Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        {
            let mut publisher = super::HostMappingPublisher::new(host.as_ref());
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )
            .unwrap();
            let gpu_diag = super::attach_maxwell_gpu_backend(
                &booted.nvdrv_state,
                vec![Arc::clone(&host)],
                &PolicySet::default(),
            )
            .unwrap();

            // Map 5 guest pages: +0x0000 IPC scratch, +0x1000..+0x4000 surfaces (P0,P1,P2), +0x4000 PB.
            let base_va =
                booted.plan.stack_base_va.get() + booted.plan.stack_size.get() + 0x10_0000;
            super::map_fresh_region(
                &mut booted.kernel,
                &mut publisher,
                GuestVAddr::new(base_va),
                ByteLen::new(0x5000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                None,
            )
            .unwrap();
            let gpu_mem_guest_va = base_va + 0x1000;
            let pb_guest_va = base_va + 0x4000;

            let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
            let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
            booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
            let tmem_obj = booted.kernel.create_event_object(false).unwrap();
            let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();

            let tls_va = booted.plan.tls_va;
            let mut client = NvDrvTestClient {
                booted: &mut booted,
                hle: host.open_producer_view(WriterId::HleService(0)).unwrap(),
                host_ops: SingleHostOps {
                    publisher: &mut publisher,
                },
                tls_alloc: viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1),
                nv_gh,
                a_addr: base_va,
                inline_addr: base_va + 0x400,
                b_addr: base_va + 0x800,
            };

            // Map the 4-page nvmap handle TWICE to distinct GPU VAs va_a and va_b (both offset 0).
            let (as_fd, gpu_fd, nvmap_handle, va_a) =
                client.setup_gpu_channel_and_map_ext(tmem_gh, gpu_mem_guest_va, 0x4000);
            let va_b = client.map_nvmap_handle_ex(as_fd, nvmap_handle, 0, 0x4000, None);
            assert_ne!(va_a, va_b);

            // Seed guest RAM with 128 sentinel bytes (0xA5).
            let sentinel = [0xA5u8; 128];
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(gpu_mem_guest_va),
                    WriterId::HleService(0),
                    &sentinel,
                )
                .unwrap();

            // 1) Aliased distinct GPU VAs (RT at va_a, ZETA at va_b, both backing offset 0) ->
            //    skipped per-op with ZERO mutation to guest RAM!
            let pb_alias = build_combined_rt_zeta_clear_pb(va_a, va_b);
            assert_eq!(
                client.submit_words(gpu_fd, pb_guest_va, va_a + 0x3000, &pb_alias),
                NvResult::Success.as_u32()
            );
            let mut after_alias = [0u8; 128];
            client
                .hle
                .read_bytes(GuestVAddr::new(gpu_mem_guest_va), &mut after_alias)
                .unwrap();
            assert_eq!(after_alias, sentinel);
            let diag_after_alias = super::snapshot_gpu_exec_diag(&gpu_diag);
            assert_eq!(diag_after_alias.submits_ok, 1);
            assert!(
                diag_after_alias
                    .exec_errors
                    .keys()
                    .any(|k| k.contains("maxwell3d_rt_zeta_overlap")),
                "expected maxwell3d_rt_zeta_overlap in {:?}",
                diag_after_alias.exec_errors
            );

            // 2) Disjoint control across a 4 KiB guest page boundary (same nvmap handle:
            //    RT at va_a + 0xFE0 [0xFE0..0x1020), ZETA at va_b + 0x1020 [0x1020..0x1060)) ->
            //    exercises multi-page physical segment coalescing in resolve_backing_ranges,
            //    succeeds, RT holds red, ZETA holds 0.0f32 without clobbering RT!
            let pb_disjoint = build_combined_rt_zeta_clear_pb(va_a + 0xFE0, va_b + 0x1020);
            assert_eq!(
                client.submit_words(gpu_fd, pb_guest_va, va_a + 0x3000, &pb_disjoint),
                NvResult::Success.as_u32()
            );
            let mut after_ok = [0u8; 128];
            client
                .hle
                .read_bytes(GuestVAddr::new(gpu_mem_guest_va + 0xFE0), &mut after_ok)
                .unwrap();
            for px in after_ok[0..64].as_chunks::<4>().0 {
                assert_eq!(px, &[255, 0, 0, 255]);
            }
            assert_eq!(&after_ok[64..128], &[0u8; 64]);

            // 3) Non-contiguous physical pages P0 and P2 mapped contiguously in GPU VA space
            //    must NOT falsely coalesce across intervening physical page P1 (ZETA)!
            let mut alloc_sp = [0u8; 24];
            alloc_sp[0..4].copy_from_slice(&2u32.to_le_bytes()); // 2 small pages
            alloc_sp[4..8].copy_from_slice(&0x1000u32.to_le_bytes());
            alloc_sp[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            let (arc, aout) = client.ioctl1(
                as_fd,
                make_nv_ioctl(b'A', 0x02, 24, true, true),
                &alloc_sp,
                24,
            );
            assert_eq!(arc, NvResult::Success.as_u32());
            let split_gpu_va = u64::from_le_bytes(aout[16..24].try_into().unwrap());
            client.map_nvmap_handle_ex(as_fd, nvmap_handle, 0, 0x1000, Some(split_gpu_va));
            client.map_nvmap_handle_ex(
                as_fd,
                nvmap_handle,
                0x2000,
                0x1000,
                Some(split_gpu_va + 0x1000),
            );
            let pb_split = build_combined_rt_zeta_clear_pb(split_gpu_va + 0xFE0, va_a + 0x1000);
            assert_eq!(
                client.submit_words(gpu_fd, pb_guest_va, va_a + 0x3000, &pb_split),
                NvResult::Success.as_u32()
            );
            let diag_after_ok = super::snapshot_gpu_exec_diag(&gpu_diag);
            assert_eq!(diag_after_ok.submits_ok, 3);
            assert_eq!(diag_after_ok.clears_3d, 2);

            assert_cli_bus_resolve_backing_edges(&host, va_a);
        }
        teardown_host_memory(&host).unwrap();
    }

    fn assert_cli_bus_resolve_backing_edges(host: &super::CliHostMemory, va_a: u64) {
        use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
        use viberden_hos::services::nvdrv::{OwnedNvGpuAsView, SyncpointTable};
        use viberden_types::GpuVAddr;

        let unbound_as = OwnedNvGpuAsView::unbound();
        let mut sp = SyncpointTable::new();
        let empty_bus = super::CliGpuMemoryBus {
            guards: Vec::new(),
            as_space: &unbound_as,
            syncpoints: &mut sp,
            gpu_time_ns: 0,
            land_handle: None,
        };
        let mut out = Vec::new();
        assert!(matches!(
            empty_bus.resolve_backing_ranges(GpuVAddr::new(va_a), 64, &mut out),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        drop(empty_bus);
        let live_bus = super::CliGpuMemoryBus {
            guards: vec![host.open_producer_view(WriterId::HleService(1)).unwrap()],
            as_space: &unbound_as,
            syncpoints: &mut sp,
            gpu_time_ns: 0,
            land_handle: None,
        };
        assert!(matches!(
            live_bus.resolve_backing_ranges(GpuVAddr::new(va_a), 0, &mut out),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(matches!(
            live_bus.resolve_backing_ranges(GpuVAddr::new(u64::MAX), 1, &mut out),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(matches!(
            live_bus.resolve_backing_ranges(GpuVAddr::new(0x00FF_0000_0000), 64, &mut out),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
    }

    fn build_synthetic_npdm_64bit(title_id: u64, stack_size: u32) -> Vec<u8> {
        // META (0x80) + ACI0 (0x40) + ACID (0x200 prefix + 0x40 header) = 0x300 bytes.
        let mut buf = vec![0u8; 0x300];
        buf[0x00..0x04].copy_from_slice(b"META");
        buf[0x0C] = 0x01 | (0x03 << 1); // 64-bit + Bit64 address space
        buf[0x0E] = 44; // main_thread_priority
        buf[0x1C..0x20].copy_from_slice(&stack_size.to_le_bytes());
        buf[0x20..0x2C].copy_from_slice(b"exefs_test\0\0");
        // ACI0 at 0x80..0xC0
        buf[0x70..0x74].copy_from_slice(&0x80_u32.to_le_bytes());
        buf[0x74..0x78].copy_from_slice(&0x40_u32.to_le_bytes());
        // ACID at 0xC0..0x300 (size 0x240)
        buf[0x78..0x7C].copy_from_slice(&0xC0_u32.to_le_bytes());
        buf[0x7C..0x80].copy_from_slice(&0x240_u32.to_le_bytes());

        // ACI0 header at 0x80
        buf[0x80..0x84].copy_from_slice(b"ACI0");
        buf[0x90..0x98].copy_from_slice(&title_id.to_le_bytes());
        buf[0xA0..0xA4].copy_from_slice(&0x40_u32.to_le_bytes()); // fah_offset
        buf[0xA8..0xAC].copy_from_slice(&0x40_u32.to_le_bytes()); // sac_offset
        buf[0xB0..0xB4].copy_from_slice(&0x40_u32.to_le_bytes()); // kac_offset

        // ACID header at 0xC0 + 0x200 = 0x2C0
        buf[0x2C0..0x2C4].copy_from_slice(b"ACID");
        buf[0x2C4..0x2C8].copy_from_slice(&0x40_u32.to_le_bytes()); // size
        buf[0x2D0..0x2D8].copy_from_slice(&title_id.to_le_bytes()); // title_id_min
        buf[0x2D8..0x2E0].copy_from_slice(&title_id.to_le_bytes()); // title_id_max
        buf[0x2E0..0x2E4].copy_from_slice(&0x40_u32.to_le_bytes()); // fac_offset
        buf[0x2E8..0x2EC].copy_from_slice(&0x40_u32.to_le_bytes()); // sac_offset
        buf[0x2F0..0x2F4].copy_from_slice(&0x40_u32.to_le_bytes()); // kac_offset
        buf
    }

    fn build_uncompressed_nso(text: &[u8], rodata: &[u8], data: &[u8], bss_size: u32) -> Vec<u8> {
        let mut out = vec![0u8; 0x100];
        out[0x00..0x04].copy_from_slice(b"NSO0");
        let text_file_off = 0x100_u32;
        let text_size = u32::try_from(text.len()).unwrap();
        let text_mem_span = (text_size + 0xFFF) & !0xFFF;

        let ro_file_off = text_file_off + text_size;
        let ro_mem_off = text_mem_span;
        let ro_size = u32::try_from(rodata.len()).unwrap();
        let ro_mem_span = if ro_size == 0 {
            0
        } else {
            (ro_size + 0xFFF) & !0xFFF
        };

        let data_file_off = ro_file_off + ro_size;
        let data_mem_off = ro_mem_off + ro_mem_span;
        let data_size = u32::try_from(data.len()).unwrap();

        // .text segment header (0x10..0x1C) + file_size (0x60)
        out[0x10..0x14].copy_from_slice(&text_file_off.to_le_bytes());
        out[0x14..0x18].copy_from_slice(&0_u32.to_le_bytes());
        out[0x18..0x1C].copy_from_slice(&text_size.to_le_bytes());
        out[0x60..0x64].copy_from_slice(&text_size.to_le_bytes());

        // .rodata segment header (0x20..0x2C) + file_size (0x64)
        out[0x20..0x24].copy_from_slice(&ro_file_off.to_le_bytes());
        out[0x24..0x28].copy_from_slice(&ro_mem_off.to_le_bytes());
        out[0x28..0x2C].copy_from_slice(&ro_size.to_le_bytes());
        out[0x64..0x68].copy_from_slice(&ro_size.to_le_bytes());

        // .data segment header (0x30..0x3C) + bss_size (0x3C) + file_size (0x68)
        out[0x30..0x34].copy_from_slice(&data_file_off.to_le_bytes());
        out[0x34..0x38].copy_from_slice(&data_mem_off.to_le_bytes());
        out[0x38..0x3C].copy_from_slice(&data_size.to_le_bytes());
        out[0x3C..0x40].copy_from_slice(&bss_size.to_le_bytes());
        out[0x68..0x6C].copy_from_slice(&data_size.to_le_bytes());

        out.extend_from_slice(text);
        out.extend_from_slice(rodata);
        out.extend_from_slice(data);
        out
    }

    fn build_cmif_frame_with_b(
        send_pid: bool,
        buffers_b: &[BufferDescriptorABW],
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
        for b in buffers_b {
            words.extend_from_slice(&b.encode());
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
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: u8::try_from(buffers_b.len()).unwrap(),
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

    fn build_exefs_romfs_reader_nso(
        main_base_va: u64,
        expected_total_size: u64,
        file_offset: usize,
        payload_len: usize,
    ) -> Vec<u8> {
        let ro_va = main_base_va + 0x1000;
        let data_va = main_base_va + 0x2000;

        let f_sm_init = build_cmif_frame_with_b(true, &[], 0, &0_u64.to_le_bytes());
        let mut fsp_name = [0u8; 8];
        fsp_name[..7].copy_from_slice(b"fsp-srv");
        let f_sm_get = build_cmif_frame_with_b(false, &[], 1, &fsp_name);
        let f_open_romfs = build_cmif_frame_with_b(false, &[], 200, &[]);
        let f_get_size = build_cmif_frame_with_b(false, &[], 4, &[]);
        let mut read_raw = [0u8; 16];
        read_raw[0..8].copy_from_slice(&i64::try_from(file_offset).unwrap().to_le_bytes());
        read_raw[8..16].copy_from_slice(&i64::try_from(payload_len).unwrap().to_le_bytes());
        let f_read = build_cmif_frame_with_b(
            false,
            &[BufferDescriptorABW {
                size: payload_len as u64,
                address: data_va,
                flags: 0,
            }],
            0,
            &read_raw,
        );

        let mut rodata = vec![0u8; 0x600];
        rodata[0x00..0x04].copy_from_slice(b"sm:\0");
        rodata[0x100..0x200].copy_from_slice(&f_sm_init);
        rodata[0x200..0x300].copy_from_slice(&f_sm_get);
        rodata[0x300..0x400].copy_from_slice(&f_open_romfs);
        rodata[0x400..0x500].copy_from_slice(&f_get_size);
        rodata[0x500..0x600].copy_from_slice(&f_read);

        let mut insns = Vec::<u32>::new();
        insns.push(op_mrs_tpidrro(19)); // X19 = TLS
        emit_load_u64(&mut insns, 1, ro_va);
        insns.push(op_svc(0x1F));
        insns.push(op_mov_reg(21, 1));
        emit_copy_256_to_tls(&mut insns, ro_va + 0x100);
        insns.push(op_mov_reg(0, 21));
        insns.push(op_svc(0x21));
        emit_copy_256_to_tls(&mut insns, ro_va + 0x200);
        insns.push(op_mov_reg(0, 21));
        insns.push(op_svc(0x21));
        insns.push(op_ldr_u32_imm(22, 19, 12));
        emit_copy_256_to_tls(&mut insns, ro_va + 0x300);
        insns.push(op_mov_reg(0, 22));
        insns.push(op_svc(0x21));
        insns.push(op_ldr_u32_imm(23, 19, 12));
        emit_copy_256_to_tls(&mut insns, ro_va + 0x400);
        insns.push(op_mov_reg(0, 23));
        insns.push(op_svc(0x21));
        insns.push(op_ldr_u64_imm(14, 19, 0x20));
        emit_load_u64(&mut insns, 15, expected_total_size);
        insns.push(0xCB0F_01CE); // SUB X14, X14, X15
        insns.push(0xB400_004E); // CBZ X14, +2 instructions (skip BRK)
        insns.push(0xD420_0000); // BRK #0 (fail test if GetSize mismatches)
        emit_copy_256_to_tls(&mut insns, ro_va + 0x500);
        insns.push(op_mov_reg(0, 23));
        insns.push(op_svc(0x21));
        emit_load_u64(&mut insns, 0, data_va);
        insns.push(op_movz(1, u16::try_from(payload_len).unwrap(), 0));
        insns.push(op_svc(0x27));
        insns.push(op_svc(0x07));

        let main_text: Vec<u8> = insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        build_uncompressed_nso(&main_text, &rodata, &[0u8; 64], 0)
    }

    #[test]
    fn e2e_multi_nso_exefs_and_lazy_romfs_run_in_interp_and_dynarmic() {
        use viberden_hos::services::VirtualStorage as _;

        let tmp = RunTempDir::new("w14_exefs_romfs_e2e");
        let romfs_dir = tmp.0.join("romfs");
        fs::create_dir_all(romfs_dir.join("data")).unwrap();
        let expected_payload = b"hello-from-lazy-romfs-storage!";
        fs::write(
            romfs_dir.join("data").join("greeting.txt"),
            expected_payload,
        )
        .unwrap();

        let host_storage = crate::host_romfs::HostDirRomFsStorage::open(&romfs_dir).unwrap();
        let expected_total_size = host_storage.size();
        let mut full_romfs = vec![0u8; usize::try_from(expected_total_size).unwrap()];
        host_storage.read_at(0, &mut full_romfs).unwrap();
        let file_offset = full_romfs
            .windows(expected_payload.len())
            .position(|w| w == expected_payload)
            .expect("payload must appear in RomFS image");

        // Layout: `rtld` at `HOS_ASLR_START_39` (`B +0x1000` -> `main` at `+0x1000`).
        let main_base_va = viberden_hos::HOS_ASLR_START_39 + 0x1000;
        let rtld_insns: [u32; 1] = [0x1400_0400];
        let rtld_text: Vec<u8> = rtld_insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        let rtld_nso = build_uncompressed_nso(&rtld_text, &[], &[], 0);
        let main_nso = build_exefs_romfs_reader_nso(
            main_base_va,
            expected_total_size,
            file_offset,
            expected_payload.len(),
        );
        let npdm = build_synthetic_npdm_64bit(0x0100_1234_5678_0000, 0x20_0000);

        let exefs_dir = tmp.0.join("exefs");
        fs::create_dir_all(&exefs_dir).unwrap();
        fs::write(exefs_dir.join("main.npdm"), &npdm).unwrap();
        fs::write(exefs_dir.join("rtld"), &rtld_nso).unwrap();
        fs::write(exefs_dir.join("main"), &main_nso).unwrap();

        for &backend in available_test_backends() {
            let out = run_nro_with_dram_override(
                &RunArgs {
                    target: RunTarget::Exefs {
                        exefs_dir: exefs_dir.clone(),
                        romfs_dir: Some(romfs_dir.clone()),
                    },
                    cpu: Some(backend),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: true,
                    log: RunLogArgs::default(),
                },
                Ok(None),
                Some(TEST_DRAM_BYTES),
            )
            .unwrap();
            assert_eq!(
                out.exit_code,
                ExitCode::SUCCESS,
                "backend={backend:?} out={}",
                out.text
            );
            assert!(
                out.text.contains("\"stop_reason\":\"process_exited\""),
                "backend={backend:?} out={}",
                out.text
            );
            assert!(
                out.text.contains("hello-from-lazy-romfs-storage!"),
                "backend={backend:?} out={}",
                out.text
            );
            assert!(
                out.text.contains(
                    "\"romfs_diag\":{\"romfs_io_errors\":0,\"romfs_open_files\":1,\"romfs_evictions\":0}"
                ),
                "backend={backend:?} out={}",
                out.text
            );
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
            }
        }

        // Fail-closed checks for `--exefs-dir` and `--romfs-dir`.
        let missing_dir = tmp.0.join("no_such_exefs");
        assert!(super::read_exefs_dir(&missing_dir).is_err());

        let file_as_dir = tmp.0.join("not_a_dir");
        fs::write(&file_as_dir, b"x").unwrap();
        assert!(super::read_exefs_dir(&file_as_dir).is_err());

        let no_main_dir = tmp.0.join("exefs_no_main");
        fs::create_dir_all(&no_main_dir).unwrap();
        fs::write(no_main_dir.join("main.npdm"), &npdm).unwrap();
        let err = super::read_exefs_dir(&no_main_dir).unwrap_err();
        assert!(err.contains("missing required `main`"), "got: {err}");

        let bad_romfs = run_nro(
            &RunArgs {
                target: RunTarget::Exefs {
                    exefs_dir,
                    romfs_dir: Some(tmp.0.join("missing_romfs")),
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(10_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap_err();
        assert!(
            bad_romfs.contains("invalid `--romfs-dir`"),
            "got: {bad_romfs}"
        );
    }

    #[test]
    fn exefs_boot_memory_cap_bounds_and_context_invariants() {
        let tmp = RunTempDir::new("w14_exefs_invariants");
        let facts_s1 = viberden_hw_spec::PlatformFacts::for_platform(Platform::Switch1);

        // 1. `compute_exefs_application_memory_cap` aligns down to 2 MiB and rejects zero/invalid.
        let unaligned_dram = 32 * 1024 * 1024 + 0x12_3000;
        let cap = super::compute_exefs_application_memory_cap(
            unaligned_dram,
            facts_s1,
            DramLayout::Gb4,
            0x3000,
            0x20_0000,
        )
        .unwrap();
        assert_eq!(cap.get() & super::HOS_REGION_MASK, 0);
        assert_eq!(cap.get(), 8 * 1024 * 1024);
        let capped_by_platform = super::compute_exefs_application_memory_cap(
            8 * 1024 * 1024 * 1024,
            facts_s1,
            DramLayout::Gb4,
            0x3000,
            0x20_0000,
        )
        .unwrap();
        assert_eq!(capped_by_platform.get() & super::HOS_REGION_MASK, 0);
        assert!(
            capped_by_platform.get()
                <= facts_s1
                    .application_memory_bytes(DramLayout::Gb4)
                    .unwrap()
                    .get()
        );
        assert!(
            super::compute_exefs_application_memory_cap(
                4 * 1024 * 1024,
                facts_s1,
                DramLayout::Gb4,
                0x3000,
                0x20_0000,
            )
            .is_err()
        );
        assert!(
            super::compute_exefs_application_memory_cap(
                unaligned_dram,
                facts_s1,
                DramLayout::Gb12,
                0x3000,
                0x20_0000,
            )
            .is_err()
        );

        // 2. `read_bounded_regular_file` enforces exact `max_bytes` boundary.
        let exact_file = tmp.0.join("exact.bin");
        fs::write(&exact_file, [0xAB_u8; 16]).unwrap();
        assert_eq!(
            super::read_bounded_regular_file(&exact_file, 16, "exact")
                .unwrap()
                .len(),
            16
        );
        assert!(super::read_bounded_regular_file(&exact_file, 15, "exact").is_err());

        // 3. `read_exefs_dir` rejects an ExeFS dir that has `rtld` + `main.npdm` but lacks `main`.
        let rtld_only_dir = tmp.0.join("exefs_rtld_only");
        fs::create_dir_all(&rtld_only_dir).unwrap();
        let npdm_zero_stack = build_synthetic_npdm_64bit(0x0100_0000_0000_0099, 0);
        let rtld_nso = build_uncompressed_nso(&op_svc(0x07).to_le_bytes(), &[], &[], 0);
        fs::write(rtld_only_dir.join("main.npdm"), &npdm_zero_stack).unwrap();
        fs::write(rtld_only_dir.join("rtld"), &rtld_nso).unwrap();
        let err = super::read_exefs_dir(&rtld_only_dir).unwrap_err();
        assert!(err.contains("missing required `main`"), "got: {err}");

        // 4. `boot_exefs_guest` checks `stack_size == 0` fallback, `code > 2 MiB` region alignment,
        //    `initial_context.sp`, and `initial_context.tpidrro_el0`.
        let large_main_nso =
            build_uncompressed_nso(&op_svc(0x07).to_le_bytes(), &[], &[0u8; 4], 0x20_1000);
        let modules = vec![viberden_hos::loader::ExefsModuleInput {
            name: String::from("main"),
            bytes: large_main_nso,
        }];
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        {
            let mut publisher = HostMappingPublisher::new(host.as_ref());
            let booted = super::boot_exefs_guest(
                &npdm_zero_stack,
                &modules,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                Box::new(MemorySdFs::new()),
                None,
                &mut publisher,
            )
            .unwrap();
            let stack_start = booted.kernel.page_table().stack_region().start.get();
            assert_eq!(
                booted.initial_context.sp,
                stack_start + viberden_hos::homebrew::DEFAULT_MAIN_STACK_SIZE
            );
            assert_eq!(booted.initial_context.tpidrro_el0, booted.tls_va.get());
            assert_ne!(booted.initial_context.x[1], 0);
            assert_eq!(
                booted.kernel.page_table().code_region().size.get(),
                4 * 1024 * 1024
            );
        }
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn exefs_boot_rejects_bad_npdm_address_space_priority_and_core_and_honors_ideal_core_e2e() {
        let tmp = RunTempDir::new("w14_delta_npdm_b2");
        let simple_main = build_uncompressed_nso(&op_svc(0x07).to_le_bytes(), &[], &[], 0);
        let simple_modules = vec![viberden_hos::loader::ExefsModuleInput {
            name: String::from("main"),
            bytes: simple_main,
        }];

        // 1. Fail-closed checks in `boot_exefs_guest`:
        //    - flags = 0x03 (Bit64Deprecated)
        //    - main_thread_priority = 64
        //    - main_thread_core_number = 3 (out of range for Switch 1 3-core app scheduler)
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        {
            let mut npdm_bad_as = build_synthetic_npdm_64bit(0x0100_0000_0000_00B2, 0x20_0000);
            npdm_bad_as[0x0C] = 0x03;
            let mut pub_as = HostMappingPublisher::new(host.as_ref());
            let err_as = super::boot_exefs_guest(
                &npdm_bad_as,
                &simple_modules,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                Box::new(MemorySdFs::new()),
                None,
                &mut pub_as,
            )
            .err()
            .expect("Bit64Deprecated NPDM must fail closed");
            assert!(err_as.contains("address space"), "got: {err_as}");

            let mut npdm_bad_prio = build_synthetic_npdm_64bit(0x0100_0000_0000_00B2, 0x20_0000);
            npdm_bad_prio[0x0E] = 64;
            let mut pub_prio = HostMappingPublisher::new(host.as_ref());
            let err_prio = super::boot_exefs_guest(
                &npdm_bad_prio,
                &simple_modules,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                Box::new(MemorySdFs::new()),
                None,
                &mut pub_prio,
            )
            .err()
            .expect("priority 64 NPDM must fail closed");
            assert!(err_prio.contains("priority"), "got: {err_prio}");

            let mut npdm_bad_core = build_synthetic_npdm_64bit(0x0100_0000_0000_00B2, 0x20_0000);
            npdm_bad_core[0x0F] = viberden_hw_spec::PlatformFacts::SWITCH1.application_cores;
            let mut pub_core = HostMappingPublisher::new(host.as_ref());
            let err_core = super::boot_exefs_guest(
                &npdm_bad_core,
                &simple_modules,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                Box::new(MemorySdFs::new()),
                None,
                &mut pub_core,
            )
            .err()
            .expect("out-of-range core NPDM must fail closed");
            assert!(
                err_core.contains("main thread creation failed"),
                "got: {err_core}"
            );
        }
        teardown_host_memory(&host).unwrap();

        // 2. E2E guest test: NPDM flags = 0x07, main_thread_priority = 44, main_thread_core_number = 1.
        //    Guest calls `svcGetThreadCoreMask(PSEUDO_HANDLE_CURRENT_THREAD)` (`SVC 0x0E`, `W2 = 0xFFFF_8000`)
        //    and verifies `W0 == 0` (success), `W1 == 1` (`ideal_core == 1`), `X2 == 2` (`affinity_mask == 1 << 1`).
        let insns: [u32; 12] = [
            op_movz(2, 0x8000, 0),
            op_movk(2, 0xFFFF, 16),
            op_svc(0x0E), // svcGetThreadCoreMask(W2) -> W0=res, W1=ideal_core, X2=mask
            0xB400_0040,  // CBZ X0, +2 (skip BRK #0)
            0xD420_0000,  // BRK #0 (result != 0)
            op_sub_imm(1, 1, 1),
            0xB400_0041, // CBZ X1, +2 (skip BRK #1)
            0xD420_0020, // BRK #1 (ideal_core != 1)
            op_sub_imm(2, 2, 2),
            0xB400_0042,  // CBZ X2, +2 (skip BRK #2)
            0xD420_0040,  // BRK #2 (affinity_mask != 2)
            op_svc(0x07), // svcExitProcess
        ];

        let main_text: Vec<u8> = insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        let core1_nso = build_uncompressed_nso(&main_text, &[], &[], 0);
        let mut npdm_core1 = build_synthetic_npdm_64bit(0x0100_0000_0000_00B2, 0x20_0000);
        npdm_core1[0x0C] = 0x07;
        npdm_core1[0x0E] = 44;
        npdm_core1[0x0F] = 1;

        let exefs_dir = tmp.0.join("exefs_core1");
        fs::create_dir_all(&exefs_dir).unwrap();
        fs::write(exefs_dir.join("main.npdm"), &npdm_core1).unwrap();
        fs::write(exefs_dir.join("main"), &core1_nso).unwrap();

        for &backend in available_test_backends() {
            let out = run_nro_with_dram_override(
                &RunArgs {
                    target: RunTarget::Exefs {
                        exefs_dir: exefs_dir.clone(),
                        romfs_dir: None,
                    },
                    cpu: Some(backend),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(50_000).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: true,
                    log: RunLogArgs::default(),
                },
                Ok(None),
                Some(TEST_DRAM_BYTES),
            )
            .unwrap();
            assert_eq!(
                out.exit_code,
                ExitCode::SUCCESS,
                "backend={backend:?} out={}",
                out.text
            );
            assert!(
                out.text.contains("\"stop_reason\":\"process_exited\""),
                "backend={backend:?} out={}",
                out.text
            );
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
            }
        }
    }

    fn build_commercial_services_e2e_nso(main_base_va: u64) -> Vec<u8> {
        use viberden_hos::services::DEFAULT_USER_ID;

        let ro_va = main_base_va + 0x1000;
        // 18 CMIF frames + 0x100 header = 0x1300 bytes -> 2 pages of .rodata (+0x1000..+0x3000).
        let data_va = main_base_va + 0x3000;

        let make_sm_get = |name: &str| {
            let mut raw = [0u8; 8];
            raw[..name.len()].copy_from_slice(name.as_bytes());
            build_cmif_frame_with_b(false, &[], 1, &raw)
        };
        let f_sm_init = build_cmif_frame_with_b(true, &[], 0, &0_u64.to_le_bytes());
        let f_get_apm = make_sm_get("apm");
        let f_apm_open = build_cmif_frame_with_b(false, &[], 0, &[]);
        let mut perf_in = [0u8; 8];
        perf_in[0..4].copy_from_slice(&0_u32.to_le_bytes()); // mode = Normal
        perf_in[4..8].copy_from_slice(&0x0002_0003_u32.to_le_bytes()); // config
        let f_apm_set = build_cmif_frame_with_b(false, &[], 0, &perf_in);
        let f_apm_get = build_cmif_frame_with_b(false, &[], 1, &0_u32.to_le_bytes());
        let f_get_set = make_sm_get("set");
        let f_set_lang = build_cmif_frame_with_b(false, &[], 0, &[]);
        let f_get_acc = make_sm_get("acc:u0");
        let f_acc_init = build_cmif_frame_with_b(false, &[], 100, &[]);
        let f_acc_cnt = build_cmif_frame_with_b(false, &[], 0, &[]);
        let f_acc_prof = build_cmif_frame_with_b(false, &[], 5, &DEFAULT_USER_ID);
        let f_prof_base = build_cmif_frame_with_b(false, &[], 1, &[]);
        let f_get_oe = make_sm_get("appletOE");
        // OpenApplicationProxy requires send_pid=true + 1 copy handle (PSEUDO_HANDLE_CURRENT_PROCESS).
        let f_oe_proxy = {
            let mut f = build_cmif_frame_with_b(true, &[], 0, &0_u64.to_le_bytes());
            // Rebuild with copy_count = 1 (bit 1..5 in handle descriptor word 2) + handle 0xFFFF_8001 at word 5.
            let mut words = vec![
                0_u32,
                0,
                1 | (1 << 1), // send_pid=1, num_copy=1
                0,            // pid lo
                0,            // pid hi
                0xFFFF_8001,  // PSEUDO_HANDLE_CURRENT_PROCESS
            ];
            let raw_start = words.len();
            let pad =
                (CMIF_ALIGNMENT_WORDS - (raw_start % CMIF_ALIGNMENT_WORDS)) % CMIF_ALIGNMENT_WORDS;
            words.extend(std::iter::repeat_n(0, pad));
            words.push(CMIF_IN_MAGIC);
            words.push(0);
            words.push(0); // cmd 0: OpenApplicationProxy
            words.push(0);
            words.push(0); // reserved u64 lo
            words.push(0); // reserved u64 hi
            words.extend(std::iter::repeat_n(
                0,
                CMIF_ALIGNMENT_WORDS.saturating_sub(pad),
            ));
            let data_words = u16::try_from(words.len() - raw_start).unwrap();
            let hdr = CommandHeader {
                command_type: CommandType::Request,
                num_buf_x: 0,
                num_buf_a: 0,
                num_buf_b: 0,
                num_buf_w: 0,
                data_words,
                c_descriptor_flags: viberden_hos::ipc::wire::BufferCFlags::Disabled,
                enable_handle_descriptor: true,
            };
            let [w0, w1] = hdr.encode();
            words[0] = w0;
            words[1] = w1;
            f.fill(0);
            for (i, &w) in words.iter().enumerate() {
                f[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            f
        };
        let f_oe_sc = build_cmif_frame_with_b(false, &[], 1, &[]);
        let f_sc_restart = build_cmif_frame_with_b(false, &[], 14, &[1]);
        let f_sc_tick = build_cmif_frame_with_b(false, &[], 90, &[]);
        let f_sc_ev = build_cmif_frame_with_b(false, &[], 91, &[]);

        let frames = [
            f_sm_init,
            f_get_apm,
            f_apm_open,
            f_apm_set,
            f_apm_get,
            f_get_set,
            f_set_lang,
            f_get_acc,
            f_acc_init,
            f_acc_cnt,
            f_acc_prof,
            f_prof_base,
            f_get_oe,
            f_oe_proxy,
            f_oe_sc,
            f_sc_restart,
            f_sc_tick,
            f_sc_ev,
        ];
        let mut rodata = vec![0u8; 0x100 + frames.len() * 0x100];
        rodata[0x00..0x04].copy_from_slice(b"sm:\0");
        for (i, frame) in frames.iter().enumerate() {
            let off = 0x100 + i * 0x100;
            rodata[off..off + 0x100].copy_from_slice(frame);
        }

        let mut insns = Vec::<u32>::new();
        let emit_send = |insns: &mut Vec<u32>, handle_reg: u32, frame_idx: usize| {
            emit_copy_256_to_tls(insns, ro_va + 0x100 + (frame_idx as u64) * 0x100);
            insns.push(op_mov_reg(0, handle_reg));
            insns.push(op_svc(0x21));
            // Check CMIF response result at [TLS + 0x18] == 0 (when no handles) or just check svc result X0 == 0.
            insns.push(0xB400_0040); // CBZ X0, +2
            insns.push(0xD420_0000); // BRK #0
        };

        insns.push(op_mrs_tpidrro(19)); // X19 = TLS
        emit_load_u64(&mut insns, 1, ro_va);
        insns.push(op_svc(0x1F)); // ConnectToNamedPort("sm:")
        insns.push(op_mov_reg(20, 1)); // X20 = sm:

        emit_send(&mut insns, 20, 0); // sm::Initialize
        // apm -> OpenSession -> SetPerformanceConfiguration -> GetPerformanceConfiguration
        emit_send(&mut insns, 20, 1);
        insns.push(op_ldr_u32_imm(21, 19, 12)); // apm
        emit_send(&mut insns, 21, 2);
        insns.push(op_ldr_u32_imm(22, 19, 12)); // ISession
        emit_send(&mut insns, 22, 3); // SetPerformanceConfiguration
        emit_send(&mut insns, 22, 4); // GetPerformanceConfiguration -> [TLS + 0x20] == 0x0002_0003
        insns.push(op_ldr_u32_imm(14, 19, 0x20));
        emit_load_u64(&mut insns, 15, 0x0002_0003);
        insns.push(0xCB0F_01CE); // SUB X14, X14, X15
        insns.push(0xB400_004E); // CBZ X14, +2
        insns.push(0xD420_0020); // BRK #1

        // set -> GetLanguageCode
        emit_send(&mut insns, 20, 5);
        insns.push(op_ldr_u32_imm(21, 19, 12));
        emit_send(&mut insns, 21, 6);

        // acc:u0 -> InitializeApplicationInfo -> GetUserCount -> GetProfile -> IProfile::GetBase
        emit_send(&mut insns, 20, 7);
        insns.push(op_ldr_u32_imm(21, 19, 12)); // acc:u0
        emit_send(&mut insns, 21, 8); // InitializeApplicationInfo
        emit_send(&mut insns, 21, 9); // GetUserCount
        emit_send(&mut insns, 21, 10); // GetProfile
        insns.push(op_ldr_u32_imm(22, 19, 12)); // IProfile
        emit_send(&mut insns, 22, 11); // IProfile::GetBase -> ProfileBase at [TLS + 0x20], username at [TLS + 0x38]
        // Copy 8-byte username ("VibeRden") from [TLS + 0x38] to `data_va` and emit via svcOutputDebugString.
        insns.push(op_ldr_u64_imm(14, 19, 0x38));
        emit_load_u64(&mut insns, 15, data_va);
        insns.push(op_str_u64_imm(14, 15, 0));
        emit_load_u64(&mut insns, 0, data_va);
        insns.push(op_movz(1, 8, 0));
        insns.push(op_svc(0x27));

        // appletOE -> OpenApplicationProxy -> GetSelfController -> cmd 14, 90, 91 (0x5b)
        emit_send(&mut insns, 20, 12);
        insns.push(op_ldr_u32_imm(21, 19, 12)); // appletOE
        emit_send(&mut insns, 21, 13); // OpenApplicationProxy
        insns.push(op_ldr_u32_imm(22, 19, 12)); // IApplicationProxy
        emit_send(&mut insns, 22, 14); // GetSelfController
        insns.push(op_ldr_u32_imm(23, 19, 12)); // ISelfController
        emit_send(&mut insns, 23, 15); // SetRestartMessageEnabled(true)
        emit_send(&mut insns, 23, 16); // GetAccumulatedSuspendedTickValue()
        emit_send(&mut insns, 23, 17); // GetAccumulatedSuspendedTickChangedEvent() (0x5b)

        insns.push(op_svc(0x07)); // svcExitProcess

        let text: Vec<u8> = insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        build_uncompressed_nso(&text, &rodata, &[0u8; 64], 0)
    }

    #[test]
    fn e2e_commercial_bringup_services_apm_set_acc_and_applet_oe_in_interp_and_dynarmic() {
        let tmp = RunTempDir::new("w15_commercial_services_e2e");
        let main_nso = build_commercial_services_e2e_nso(viberden_hos::HOS_ASLR_START_39);
        let npdm = build_synthetic_npdm_64bit(0x0100_0000_0000_00F5, 0x20_0000);
        let exefs_dir = tmp.0.join("exefs");
        fs::create_dir_all(&exefs_dir).unwrap();
        fs::write(exefs_dir.join("main.npdm"), &npdm).unwrap();
        fs::write(exefs_dir.join("main"), &main_nso).unwrap();

        for &backend in available_test_backends() {
            let out = run_nro_with_dram_override(
                &RunArgs {
                    target: RunTarget::Exefs {
                        exefs_dir: exefs_dir.clone(),
                        romfs_dir: None,
                    },
                    cpu: Some(backend),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: true,
                    log: RunLogArgs::default(),
                },
                Ok(None),
                Some(TEST_DRAM_BYTES),
            )
            .unwrap();
            assert_eq!(
                out.exit_code,
                ExitCode::SUCCESS,
                "backend={backend:?} out={}",
                out.text
            );
            assert!(
                out.text.contains("\"stop_reason\":\"process_exited\""),
                "backend={backend:?} out={}",
                out.text
            );
            assert!(
                out.text.contains("\"VibeRden\""),
                "expected IProfile::GetBase username in debug output, backend={backend:?} out={}",
                out.text
            );
            if backend == CpuBackend::VerifyBase {
                assert!(out.text.contains("\"verify\":{\"status\":\"ok\""));
            }
        }
    }

    #[test]
    fn e2e_run_writes_session_log_frametimes_csv_and_service_gaps() {
        let tmp = RunTempDir::new("w16_session_artifacts");
        let nro_path = tmp.0.join("diag.nro");
        fs::write(&nro_path, build_full_exercise_nro()).unwrap();
        let log_path = tmp.0.join("artifacts").join("run.log");
        let csv_path = tmp.0.join("artifacts").join("run.frametimes.csv");
        let gaps_path = tmp.0.join("artifacts").join("gaps.json");

        let out = run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(100_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    stats: Some(String::from("medium,gpu")),
                    stats_window: Some(4),
                    log_file: Some(log_path.clone()),
                    frametimes_csv: Some(csv_path.clone()),
                    service_gaps: Some(gaps_path.clone()),
                    dump_failed_shaders: None,
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
        )
        .unwrap();
        assert_eq!(out.exit_code, ExitCode::SUCCESS);

        let log_text = fs::read_to_string(&log_path).unwrap();
        assert!(log_text.contains("VibeRden build="));
        assert!(log_text.contains("[Policy] effective:"));
        assert!(log_text.contains("[Log] selection:"));
        assert!(log_text.contains("[Log] flags: dirty="));
        assert!(log_text.contains(&format!("vk_validation={}", cfg!(debug_assertions))));
        assert!(log_text.contains("[Stats][perf]"));
        assert!(log_text.contains("[Stats][gpu]"));
        assert!(!log_text.contains("[Error][stop]"));
        assert!(log_text.contains("[Health] svc_breaks=0 "));
        assert!(log_text.contains("benchmark_valid=false"));
        assert!(log_text.contains("[Exit] status=clean"));

        // 0 presented frames -> header-only CSV (zero synthetic rows!).
        let csv_text = fs::read_to_string(&csv_path).unwrap();
        let csv_lines: Vec<&str> = csv_text.lines().collect();
        assert_eq!(csv_lines.len(), 1);
        assert_eq!(csv_lines[0], "timestamp_s,frametime_ms,draws_3d,clears_3d");

        let gaps_text = fs::read_to_string(&gaps_path).unwrap();
        assert!(gaps_text.contains("\"overflow\":0"));
        assert!(gaps_text.contains("\"entries\":[]"));

        // Invalid `--stats` fails pre-boot BEFORE executing the guest.
        let bad_stats_err = run_nro(
            &RunArgs {
                target: RunTarget::Nro(tmp.0.join("diag.nro")),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(100).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    stats: Some(String::from("totally_bogus_spec")),
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
        )
        .unwrap_err();
        assert!(bad_stats_err.contains("invalid `--stats`"));

        // Early boot/run error still flushes critical error + [Health] + [Exit] into `--log-file`.
        let bad_nro = tmp.0.join("corrupt.nro");
        let early_log = tmp.0.join("early_err.log");
        fs::write(&bad_nro, [0x00_u8; 32]).unwrap();
        assert!(
            run_nro(
                &RunArgs {
                    target: RunTarget::Nro(bad_nro),
                    cpu: Some(CpuBackend::Interp),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(100).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: false,
                    log: RunLogArgs {
                        log_file: Some(early_log.clone()),
                        ..RunLogArgs::default()
                    },
                },
                Ok(None),
            )
            .is_err()
        );
        let early_txt = fs::read_to_string(&early_log).unwrap();
        assert!(early_txt.contains("[Error][run_error]"));
        assert!(early_txt.contains("benchmark_valid=false"));
        assert!(early_txt.contains("[Exit] status=unclean"));
    }

    #[test]
    fn session_log_health_summary_and_artifact_error_paths() {
        let tmp = RunTempDir::new("session_log_health");
        // Direct checks on `finish_run_session_artifacts` and all `compute_run_health_summary`
        // `benchmark_valid` gates (`build_benchmark_clean`, `vk_validation`, `selection`, errors).
        let clean_report = viberden_hos::runner::RunReport {
            stop_reason: StopReason::ProcessExited,
            total_steps: 10,
            total_ticks: 10,
            svc_histogram: std::collections::BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: viberden_hos::ipc::ServiceGapReport::new(),
            gpu_counters: viberden_hos::runner::HeadlessGpuCounters::default(),
        };
        let clean_diag = super::CliGpuExecDiagnostics::new(false);
        let vk_val_diag = super::CliGpuExecDiagnostics::new(true);
        let ok_sel = viberden_policy::LogSelection::off();
        assert!(
            super::compute_run_health_summary(&clean_report, &clean_diag, ok_sel, true)
                .benchmark_valid
        );
        assert!(
            !super::compute_run_health_summary(&clean_report, &clean_diag, ok_sel, false)
                .benchmark_valid
        );
        assert!(
            !super::compute_run_health_summary(&clean_report, &vk_val_diag, ok_sel, true)
                .benchmark_valid
        );

        let mut break_rep = clean_report.clone();
        break_rep.break_events.push(viberden_hos::svc::BreakEvent {
            reason: 1,
            address: 0,
            size: 0,
            payload_u32: None,
        });
        assert!(
            !super::compute_run_health_summary(&break_rep, &clean_diag, ok_sel, true)
                .benchmark_valid
        );

        let mut fault_rep = clean_report.clone();
        fault_rep.stop_reason = StopReason::MemoryFault {
            pc: GuestVAddr::new(0x1000),
            fault: viberden_types::CpuMemoryFault {
                addr: GuestVAddr::new(0x2000),
                size: ByteLen::new(4),
                access: viberden_types::MemoryAccessKind::Read,
                kind: viberden_types::MemoryFaultKind::Unmapped,
            },
        };
        assert!(
            !super::compute_run_health_summary(&fault_rep, &clean_diag, ok_sel, true)
                .benchmark_valid
        );

        let mut err_diag = clean_diag.clone();
        err_diag.record_err(String::from("vk_fail"));
        assert!(
            !super::compute_run_health_summary(&clean_report, &err_diag, ok_sel, true)
                .benchmark_valid
        );

        let mut overflow_diag = clean_diag.clone();
        overflow_diag.exec_errors_overflow = 2;
        let overflow_health =
            super::compute_run_health_summary(&clean_report, &overflow_diag, ok_sel, true);
        assert_eq!(overflow_health.gpu_device_errors, 2);
        assert!(!overflow_health.benchmark_valid);

        let mut mismatch_diag = clean_diag.clone();
        mismatch_diag.texture_verify_mismatches = 3;
        let mismatch_health =
            super::compute_run_health_summary(&clean_report, &mismatch_diag, ok_sel, true);
        assert_eq!(mismatch_health.verify_mismatches, 3);

        let full_sel = viberden_policy::parse_stats_spec("full").unwrap();
        assert!(
            !super::compute_run_health_summary(&clean_report, &clean_diag, full_sel, true)
                .benchmark_valid
        );

        let log_only = tmp.0.join("log_only.log");
        let base_sel = viberden_policy::parse_stats_spec("basic").unwrap();
        let base_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("x.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(10).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                stats: Some(String::from("basic")),
                log_file: Some(log_only.clone()),
                ..RunLogArgs::default()
            },
        };
        let lo_writer = std::sync::Arc::new(std::sync::Mutex::new(
            crate::session_log::SessionLogWriter::create(base_sel, Some(&log_only), None).unwrap(),
        ));
        lo_writer
            .lock()
            .unwrap()
            .write_header("VibeRden build=t", "[Policy] effective: d")
            .unwrap();
        let mut dump_err_diag = clean_diag.clone();
        dump_err_diag.failed_shader_dump_errors = 2;
        dump_err_diag.last_failed_shader_dump_error = Some(String::from("disk_full"));
        super::finish_run_session_artifacts(
            &base_args,
            Some(&lo_writer),
            &super::RunArtifactSummary {
                selection: base_sel,
                report: &fault_rep,
                gpu_exec_diag: &dump_err_diag,
                elapsed_s: 1.5,
                build_benchmark_clean: true,
            },
        )
        .unwrap();
        let lo_txt = fs::read_to_string(&log_only).unwrap();
        assert!(lo_txt.contains("[Error][stop]"));
        assert!(lo_txt.contains("[Error][shader_dump] count=2"));
        assert!(lo_txt.contains("disk_full"));
        assert!(lo_txt.contains("elapsed_ms=1500.000"));
        assert!(lo_txt.contains("[Exit] status=unclean"));

        // Verify `finish_session_log_on_error` preserves non-zero `verify_mismatches`.
        let div_log = tmp.0.join("div.log");
        let div_writer = Some(std::sync::Arc::new(std::sync::Mutex::new(
            crate::session_log::SessionLogWriter::create(ok_sel, Some(&div_log), None).unwrap(),
        )));
        super::finish_session_log_on_error(div_writer.as_ref(), "verify", "diverged", 2);
        let div_txt = fs::read_to_string(&div_log).unwrap();
        assert!(div_txt.contains("verify_mismatches=2 benchmark_valid=false"));
        assert!(div_txt.contains("[Exit] status=unclean"));
    }

    #[test]
    fn session_log_shader_dump_report_and_deferred_error_paths() {
        let tmp = RunTempDir::new("session_log_dump_deferred");
        let csv_only = tmp.0.join("csv_only.csv");
        let base_sel = viberden_policy::parse_stats_spec("basic").unwrap();
        let base_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("x.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(10).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                stats: Some(String::from("basic")),
                ..RunLogArgs::default()
            },
        };
        let clean_report = viberden_hos::runner::RunReport {
            stop_reason: StopReason::ProcessExited,
            total_steps: 10,
            total_ticks: 10,
            svc_histogram: std::collections::BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: viberden_hos::ipc::ServiceGapReport::new(),
            gpu_counters: viberden_hos::runner::HeadlessGpuCounters::default(),
        };
        let clean_diag = super::CliGpuExecDiagnostics::new(false);
        let mut dump_err_diag = clean_diag.clone();
        dump_err_diag.failed_shader_dump_errors = 2;
        dump_err_diag.last_failed_shader_dump_error = Some(String::from("disk_full"));

        // Verify `format_run_report_text` and `format_run_report_json` surface `failed_shader_dump_errors`.
        let resolved_fmt = resolve_run_config(&base_args, Ok(None)).unwrap();
        let txt_rep = super::format_run_report_text(
            &resolved_fmt,
            "mem",
            &clean_report,
            false,
            Some(&dump_err_diag),
            None,
        );
        assert!(txt_rep.contains("failed_shader_dump_errors=2"));
        assert!(txt_rep.contains("last_failed_shader_dump_error: disk_full"));
        let json_rep = super::format_run_report_json(
            &resolved_fmt,
            "mem",
            &clean_report,
            false,
            Some(&dump_err_diag),
            None,
            super::JsonReportExtra {
                pl_shared_font: "synthetic",
                update_title_id: None,
                mod_report: None,
            },
        );
        assert!(json_rep.contains("\"failed_shader_dump_errors\":2"));
        assert!(json_rep.contains("\"last_failed_shader_dump_error\":\"disk_full\""));

        // When `failed_shader_dump_errors == 0`, stale `last_failed_shader_dump_error` is omitted.
        let mut zero_dump_diag = clean_diag.clone();
        zero_dump_diag.last_failed_shader_dump_error = Some(String::from("stale_err"));
        let txt_zero = super::format_run_report_text(
            &resolved_fmt,
            "mem",
            &clean_report,
            false,
            Some(&zero_dump_diag),
            None,
        );
        assert!(!txt_zero.contains("last_failed_shader_dump_error"));
        let json_zero = super::format_run_report_json(
            &resolved_fmt,
            "mem",
            &clean_report,
            false,
            Some(&zero_dump_diag),
            None,
            super::JsonReportExtra {
                pl_shared_font: "synthetic",
                update_title_id: None,
                mod_report: None,
            },
        );
        assert!(!json_zero.contains("last_failed_shader_dump_error"));

        // Verify deferred I/O errors recorded on `SessionLogWriter` fail `finish_run_session_artifacts`.
        let csv_writer = std::sync::Arc::new(std::sync::Mutex::new(
            crate::session_log::SessionLogWriter::create(base_sel, None, Some(&csv_only)).unwrap(),
        ));
        csv_writer
            .lock()
            .unwrap()
            .record_deferred_error(String::from("simulated_csv_write_err"));
        let deferred_err = super::finish_run_session_artifacts(
            &base_args,
            Some(&csv_writer),
            &super::RunArtifactSummary {
                selection: base_sel,
                report: &clean_report,
                gpu_exec_diag: &clean_diag,
                elapsed_s: 1.5,
                build_benchmark_clean: true,
            },
        )
        .unwrap_err();
        assert_eq!(deferred_err, "simulated_csv_write_err");
        assert_eq!(
            fs::read_to_string(&csv_only).unwrap(),
            "timestamp_s,frametime_ms,draws_3d,clears_3d\n"
        );
    }

    #[test]
    fn session_log_control_server_gates_and_vi_present_hook() {
        let tmp = RunTempDir::new("session_log_ctrl_vi");
        let ok_sel = viberden_policy::LogSelection::off();
        let full_sel = viberden_policy::parse_stats_spec("full").unwrap();
        let base_ctrl_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("x.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(10).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        let resolved_ctrl = resolve_run_config(&base_ctrl_args, Ok(None)).unwrap();
        let clean_build = viberden_build_info::BuildIdentity {
            git_sha: "0123456789abcdef",
            git_dirty: false,
            rustc_version: "rustc 1.100.0",
            profile: "release",
            opt_level: "3",
            debug_assertions: false,
            binary_build_confirmed: true,
            observed_rustc_argv: None,
            ..*crate::replay::build_identity()
        };
        let dirty_build = viberden_build_info::BuildIdentity {
            git_dirty: true,
            ..clean_build
        };
        for (idx, (build, vk_val, sel, expected_valid)) in [
            (&clean_build, false, ok_sel, true),
            (&dirty_build, false, ok_sel, false),
            (&clean_build, true, ok_sel, false),
            (&clean_build, false, full_sel, false),
        ]
        .into_iter()
        .enumerate()
        {
            let pipe = if cfg!(windows) {
                PathBuf::from(format!(
                    r"\\.\pipe\viberden-ctrl-gate-{}-{idx}",
                    std::process::id()
                ))
            } else {
                tmp.0.join(format!("ctrl_gate_{idx}.sock"))
            };
            let ctrl_args = RunArgs {
                target: RunTarget::Nro(PathBuf::from("x.nro")),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(10).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    control_pipe: Some(pipe),
                    ..RunLogArgs::default()
                },
            };
            let mut active = super::spawn_run_control_server(
                &ctrl_args,
                &resolved_ctrl,
                sel,
                build,
                vk_val,
                None,
            )
            .unwrap()
            .expect("active control server");
            assert_eq!(
                active.live.benchmark_valid.load(Ordering::Acquire),
                expected_valid
            );
            active.server.shutdown();
        }
    }

    #[test]
    fn session_log_vi_present_hook() {
        let tmp = RunTempDir::new("session_log_vi_present");
        let log_path = tmp.0.join("vi.log");
        let csv_path = tmp.0.join("vi.csv");
        let sel = viberden_policy::parse_stats_spec("basic").unwrap();

        // Deterministic `ViPresentTracker` test: 500ms boot delay + two 16ms frame intervals
        // with cumulative GPU counters producing exact per-frame deltas (`#169 [B4], [D2]`).
        let t0 = std::time::Instant::now();
        let t1 = t0 + std::time::Duration::from_millis(500);
        let t2 = t1 + std::time::Duration::from_millis(16);
        let t3 = t2 + std::time::Duration::from_millis(16);
        let mut tracker = super::ViPresentTracker::default();
        assert_eq!(
            tracker.on_present_at(t1, t0, 10, 2),
            super::ViPresentEvent::FirstFrame { latency_ms: 500.0 }
        );
        assert_eq!(
            tracker.on_present_at(t2, t0, 15, 3),
            super::ViPresentEvent::Interval(crate::session_log::FrametimeSample {
                timestamp_s: 0.516,
                frametime_ms: 16.0,
                draws_3d: 5,
                clears_3d: 1,
            })
        );
        assert_eq!(
            tracker.on_present_at(t3, t0, 18, 5),
            super::ViPresentEvent::Interval(crate::session_log::FrametimeSample {
                timestamp_s: 0.532,
                frametime_ms: 16.0,
                draws_3d: 3,
                clears_3d: 2,
            })
        );

        // Live `install_vi_present_hook` streams 1st present to log (`first_frame_latency_ms`,
        // 0 CSV rows) and 2nd present to CSV (1 data row with delta counters) + control-only hook!
        let vi = std::sync::Arc::new(std::sync::Mutex::new(
            viberden_hos::services::vi::ViState::new(),
        ));
        let gpu_diag_arc = std::sync::Arc::new(std::sync::Mutex::new(
            super::CliGpuExecDiagnostics::new(false),
        ));
        let writer = std::sync::Arc::new(std::sync::Mutex::new(
            crate::session_log::SessionLogWriter::create(sel, Some(&log_path), Some(&csv_path))
                .unwrap(),
        ));
        let started = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_millis(5))
            .unwrap_or_else(std::time::Instant::now);
        let nvdrv_arc = std::sync::Arc::new(std::sync::Mutex::new(
            viberden_hos::services::nvdrv::NvDrvState::new(),
        ));
        let host_arc =
            std::sync::Arc::new(create_host_memory(super::DEFAULT_CLI_DRAM_BYTES).unwrap());
        let opts_log = super::SingleCpuRuntimeOptions {
            vk_validation: false,
            gpu_adapter: None,
            resolution_scale: viberden_session::ResolutionScale::Native,
            pipeline_cache_path: None,
            failed_shader_dump_dir: None,
            control: None,
            session_log: Some(std::sync::Arc::clone(&writer)),
            selection: sel,
            run_started: started,
            live_input: None,
            trace_recorder: None,
        };
        super::install_vi_present_hook(&vi, &nvdrv_arc, &host_arc, &gpu_diag_arc, &opts_log);
        let binder_id = {
            let mut g = vi.lock().unwrap();
            let d = g.open_display("Default").unwrap();
            g.create_stray_layer(d).unwrap().1
        };
        let make_binder_parcel = |body: &[u8]| -> Vec<u8> {
            let token = "android.gui.IGraphicBufferProducer";
            let mut p = viberden_hos::services::vi::OutputParcel::new();
            p.write_u32(0x100);
            p.write_u32(u32::try_from(token.len()).unwrap());
            let mut utf16 = Vec::with_capacity((token.len() + 1) * 2);
            for ch in token.encode_utf16() {
                utf16.extend_from_slice(&ch.to_le_bytes());
            }
            utf16.extend_from_slice(&0_u16.to_le_bytes());
            p.write_bytes_aligned(&utf16);
            p.write_bytes_aligned(body);
            p.serialize()
        };
        let queue_one_frame =
            |vi: &std::sync::Arc<std::sync::Mutex<viberden_hos::services::vi::ViState>>| {
                let mut g = vi.lock().unwrap();
                let dq_in: Vec<u8> = [0_u32, 1280, 720, 1, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let (dq_reply, _) = g
                    .transact_binder(binder_id, 3, &make_binder_parcel(&dq_in))
                    .unwrap();
                let slot = i32::from_le_bytes(dq_reply[16..20].try_into().unwrap());
                let _ = g.transact_binder(binder_id, 1, &make_binder_parcel(&slot.to_le_bytes()));
                let q_sz = viberden_hos::services::vi::QUEUE_BUFFER_INPUT_SIZE;
                let mut qb = Vec::with_capacity(12 + q_sz);
                qb.extend_from_slice(&slot.to_le_bytes());
                qb.extend_from_slice(&u32::try_from(q_sz).unwrap().to_le_bytes());
                qb.resize(12 + q_sz, 0);
                let _ = g.transact_binder(binder_id, 7, &make_binder_parcel(&qb));
            };
        {
            let mut d = gpu_diag_arc.lock().unwrap();
            d.draws_3d = 4;
            d.clears_3d = 1;
        }
        queue_one_frame(&vi);
        {
            let mut d = gpu_diag_arc.lock().unwrap();
            d.draws_3d = 7;
            d.clears_3d = 3;
        }
        queue_one_frame(&vi);
        writer
            .lock()
            .unwrap()
            .finish(&crate::session_log::HealthSummary::default())
            .unwrap();
        let log_txt = fs::read_to_string(&log_path).unwrap();
        assert!(log_txt.contains("first_frame_latency_ms="), "log={log_txt}");
        assert!(log_txt.contains("frame=1"), "log={log_txt}");
        let csv_txt = fs::read_to_string(&csv_path).unwrap();
        let csv_lines: Vec<&str> = csv_txt.lines().collect();
        assert_eq!(csv_lines.len(), 2, "csv={csv_txt}");
        assert!(csv_lines[1].ends_with(",3,2"), "row={}", csv_lines[1]);

        let live = std::sync::Arc::new(crate::control_server::LiveControlMetrics::default());
        let quit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let opts_none = super::SingleCpuRuntimeOptions {
            session_log: None,
            selection: viberden_policy::LogSelection::off(),
            ..opts_log
        };
        assert!(opts_none.live_control().is_none());
        let opts_ctrl = super::SingleCpuRuntimeOptions {
            control: Some((&live, &quit)),
            ..opts_none
        };
        assert!(std::sync::Arc::ptr_eq(
            &opts_ctrl.live_control().unwrap(),
            &live
        ));
        super::install_vi_present_hook(&vi, &nvdrv_arc, &host_arc, &gpu_diag_arc, &opts_ctrl);
        queue_one_frame(&vi);
        assert_eq!(live.frames_presented.load(Ordering::Relaxed), 3);
        teardown_host_memory(&host_arc).unwrap();
    }

    #[test]
    fn stats_window_preboot_gate_and_periodic_stats_emission() {
        let tmp = RunTempDir::new("w16d2_stats_window");
        let nro_path = tmp.0.join("diag.nro");
        fs::write(&nro_path, build_full_exercise_nro()).unwrap();

        // Pre-boot rejection: `--stats-window` with `--stats off` or without `--log-file`.
        for (stats, log_file) in [
            (Some(String::from("off")), Some(tmp.0.join("off.log"))),
            (Some(String::from("basic")), None),
        ] {
            let err = run_nro(
                &RunArgs {
                    target: RunTarget::Nro(nro_path.clone()),
                    cpu: Some(CpuBackend::Interp),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(100).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: false,
                    log: RunLogArgs {
                        stats,
                        stats_window: Some(2),
                        log_file,
                        ..RunLogArgs::default()
                    },
                },
                Ok(None),
            )
            .unwrap_err();
            assert!(err.contains("`--stats-window` requires"), "err={err}");
        }

        // Deterministic `PeriodicStatsState::maybe_emit_at` boundary tests.
        let t0 = std::time::Instant::now();
        let gpu_diag = std::sync::Arc::new(std::sync::Mutex::new(
            super::CliGpuExecDiagnostics::new(false),
        ));
        let sel_off = viberden_policy::LogSelection::off();
        let log_off = std::sync::Arc::new(std::sync::Mutex::new(
            crate::session_log::SessionLogWriter::create(sel_off, None, None).unwrap(),
        ));
        let mut p_off = super::PeriodicStatsState::new(t0, sel_off);
        let prog = viberden_hos::RunnerQuantumProgress {
            total_steps: 100,
            total_ticks: 200,
            svc_breaks: 0,
        };
        assert!(!p_off.maybe_emit_at(
            t0 + std::time::Duration::from_secs(10),
            prog,
            &gpu_diag,
            &log_off
        ));

        let sel_med = viberden_policy::parse_stats_spec("medium")
            .unwrap()
            .with_window_s(2)
            .unwrap();
        let log_med = std::sync::Arc::new(std::sync::Mutex::new(
            crate::session_log::SessionLogWriter::create(sel_med, None, None).unwrap(),
        ));
        let mut p_med = super::PeriodicStatsState::new(t0, sel_med);
        assert!(!p_med.maybe_emit_at(
            t0 + std::time::Duration::from_millis(1999),
            prog,
            &gpu_diag,
            &log_med
        ));
        assert!(p_med.maybe_emit_at(
            t0 + std::time::Duration::from_secs(2),
            prog,
            &gpu_diag,
            &log_med
        ));
        assert!(!p_med.maybe_emit_at(
            t0 + std::time::Duration::from_secs(3),
            prog,
            &gpu_diag,
            &log_med
        ));
        assert!(p_med.maybe_emit_at(
            t0 + std::time::Duration::from_secs(4),
            prog,
            &gpu_diag,
            &log_med
        ));
        let tail = log_med.lock().unwrap().tail_lines(16);
        assert_eq!(
            tail.iter().filter(|l| l.contains("[Stats][perf]")).count(),
            2
        );
        assert!(tail.iter().any(|l| l.contains("elapsed_ms=2000.000")));
        assert!(tail.iter().any(|l| l.contains("elapsed_ms=4000.000")));
        assert_eq!(
            tail.iter().filter(|l| l.contains("[Stats][gpu]")).count(),
            2
        );
    }

    #[cfg(windows)]
    #[test]
    fn e2e_periodic_stats_window_streams_live_log_tail_before_quit() {
        use std::fs::OpenOptions;
        use std::io::{BufRead as _, BufReader, Write as _};
        use std::time::Duration;

        let loop_code: [u32; 2] = [0xD503_201F, 0x17FF_FFFF];
        let (loop_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &loop_code,
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x5F; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let dir = RunTempDir::new("w16d2_periodic_e2e");
        let nro_path = dir.0.join("loop.nro");
        let log_path = dir.0.join("periodic.log");
        fs::write(&nro_path, &loop_nro).unwrap();
        let pipe_name = format!(r"\\.\pipe\viberden-e2e-periodic-{}", std::process::id());
        let run_args = RunArgs {
            target: RunTarget::Nro(nro_path),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(500_000_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                stats: Some(String::from("basic")),
                stats_window: Some(1),
                log_file: Some(log_path.clone()),
                control_pipe: Some(PathBuf::from(&pipe_name)),
                ..RunLogArgs::default()
            },
        };
        let handle = std::thread::spawn(move || run_nro(&run_args, Ok(None)));
        let mut client = None;
        for _ in 0..80_usize {
            if let Ok(f) = OpenOptions::new().read(true).write(true).open(&pipe_name) {
                client = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let mut f = client.expect("periodic control pipe ready");
        let mut r = BufReader::new(f.try_clone().unwrap());

        // Wait > 1.0s for at least one periodic `[Stats][perf]` emission while guest is still running!
        std::thread::sleep(Duration::from_millis(1150));
        let mut tail_resp = String::new();
        for _ in 0..50_usize {
            tail_resp.clear();
            writeln!(
                f,
                "{{\"id\":1,\"method\":\"log_tail\",\"params\":{{\"lines\":16}}}}"
            )
            .unwrap();
            f.flush().unwrap();
            r.read_line(&mut tail_resp).unwrap();
            if tail_resp.contains("[Stats][perf]") {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            tail_resp.contains("[Stats][perf]"),
            "expected live periodic stats in log_tail: {tail_resp}"
        );

        writeln!(f, "{{\"id\":2,\"method\":\"quit\"}}").unwrap();
        f.flush().unwrap();
        let mut qresp = String::new();
        r.read_line(&mut qresp).unwrap();
        assert!(qresp.contains("\"quit_requested\":true"), "qresp={qresp}");
        drop(r);
        drop(f);

        let out = handle.join().unwrap().unwrap();
        assert!(out.text.contains("stop_reason: quit_requested"));
        let final_log = fs::read_to_string(&log_path).unwrap();
        let perf_lines = final_log
            .lines()
            .filter(|l| l.contains("[Stats][perf]"))
            .count();
        assert!(
            perf_lines >= 2,
            "expected >= 2 [Stats][perf] lines (periodic + final), got {perf_lines}:\n{final_log}"
        );
    }

    #[test]
    fn e2e_direct_nsp_boot_with_dummy_keys_and_streaming_romfs_storage() {
        let tmp = RunTempDir::new("w16_nsp_direct_boot");
        let romfs_payload = b"hello-from-streaming-nsp-romfs!";
        let romfs_img =
            viberden_hos::services::build_romfs_image(&[viberden_hos::services::RomFsEntry {
                path: String::from("msg.txt"),
                data: romfs_payload.to_vec(),
            }])
            .unwrap();
        let file_offset = romfs_img
            .windows(romfs_payload.len())
            .position(|w| w == romfs_payload)
            .unwrap();
        let main_nso = build_exefs_romfs_reader_nso(
            viberden_hos::HOS_ASLR_START_39,
            u64::try_from(romfs_img.len()).unwrap(),
            file_offset,
            romfs_payload.len(),
        );
        let npdm = build_synthetic_npdm_64bit(0x0100_0000_0000_0099, 0x20_0000);
        let header_key = [0x33_u8; 32];
        let nsp_bytes = crate::inspect::tests::build_synthetic_nocrypto_nsp(
            &npdm,
            &main_nso,
            Some(&romfs_img),
            header_key,
        );
        let nsp_path = tmp.0.join("game.nsp");
        fs::write(&nsp_path, &nsp_bytes).unwrap();
        let keys_path = tmp.0.join("dummy.keys");
        fs::write(
            &keys_path,
            format!(
                "header_key = {}\nkey_area_key_application_00 = {}\n",
                "33".repeat(32),
                "44".repeat(16)
            ),
        )
        .unwrap();

        // Missing --keys fails closed.
        let missing_err = run_nro(
            &RunArgs {
                target: RunTarget::Nsp {
                    nsp_path: nsp_path.clone(),
                    keys_path: None,
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: true,
                log: RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap_err();
        assert!(missing_err.contains("--keys"));

        // Direct .nsp boot with dummy keys + streaming NspRomFsStorage reads exact RomFS payload!
        let out = run_nro_with_dram_override(
            &RunArgs {
                target: RunTarget::Nsp {
                    nsp_path: nsp_path.clone(),
                    keys_path: Some(keys_path.clone()),
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(200_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: true,
                log: RunLogArgs::default(),
            },
            Ok(None),
            Some(TEST_DRAM_BYTES),
        )
        .unwrap();
        assert_eq!(out.exit_code, ExitCode::SUCCESS, "out={}", out.text);
        assert!(out.text.contains("hello-from-streaming-nsp-romfs!"));

        // Verify `NspRomFsStorage::read_at` exact-EOF boundary (`end == size` Ok, `end > size` Err).
        let keys = crate::inspect::load_keyset_from_path(&keys_path).unwrap();
        let file = std::fs::File::open(&nsp_path).unwrap();
        let extracted = viberden_hos::container::NspProgramExtractor::extract(file, &keys).unwrap();
        let region = extracted.romfs_region.unwrap();
        let romfs_file = std::fs::File::open(&nsp_path).unwrap();
        let reader = region
            .open_reader(romfs_file, extracted.program_nca_offset)
            .unwrap();
        let storage = super::NspRomFsStorage {
            size: region.size,
            reader: std::sync::Mutex::new(reader),
        };
        let mut exact_buf = vec![0u8; usize::try_from(region.size).unwrap()];
        viberden_hos::VirtualStorage::read_at(&storage, 0, &mut exact_buf).unwrap();
        assert_eq!(exact_buf, romfs_img);
        let mut oob = [0u8; 1];
        assert_eq!(
            viberden_hos::VirtualStorage::read_at(&storage, region.size, &mut oob),
            Err(viberden_hos::ResultCode::FS_OUT_OF_RANGE)
        );
    }

    #[cfg(windows)]
    #[test]
    fn e2e_control_pipe_live_status_input_and_quit_halts_looping_guest() {
        use std::fs::OpenOptions;
        use std::io::{BufRead as _, BufReader, Write as _};
        use std::time::Duration;

        // Infinite NOP + `b -4` loop NRO so the guest runs continuously until `quit`.
        let code: [u32; 2] = [
            0xD503_201F, // nop
            0x17FF_FFFF, // b -4 (back to nop)
        ];
        let spec = SyntheticNroSpec {
            text_insns: &code,
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x5A; 0x20],
            include_mod0: true,
        };
        let (nro_bytes, _) = build_synthetic_nro(&spec).unwrap();
        let dir = RunTempDir::new("w16_delta_ctrl_quit");
        let nro_path = dir.0.join("loop.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();

        let pipe_name = format!(r"\\.\pipe\viberden-e2e-quit-{}", std::process::id());
        let run_args = RunArgs {
            target: RunTarget::Nro(nro_path),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(500_000_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                control_pipe: Some(PathBuf::from(&pipe_name)),
                ..RunLogArgs::default()
            },
        };
        let handle = std::thread::spawn(move || run_nro(&run_args, Ok(None)));

        // Connect #1: query `status` and verify `steps > 0` + health fields + `input` fails closed.
        let mut c1 = None;
        for _ in 0..80_usize {
            if let Ok(f) = OpenOptions::new().read(true).write(true).open(&pipe_name) {
                c1 = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        {
            let mut f = c1.expect("control pipe should become ready");
            let mut r = BufReader::new(f.try_clone().unwrap());
            // Poll `status` until the guest finishes boot and executes at least one quantum.
            let mut resp1 = String::new();
            for _ in 0..150_usize {
                resp1.clear();
                writeln!(f, "{{\"id\":1,\"method\":\"status\"}}").unwrap();
                f.flush().unwrap();
                r.read_line(&mut resp1).unwrap();
                if !resp1.contains("\"steps\":0,") {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            assert!(resp1.contains("\"ok\":true"), "resp1={resp1}");
            assert!(resp1.contains("\"svc_breaks\":0"), "resp1={resp1}");
            assert!(resp1.contains("\"benchmark_valid\":"), "resp1={resp1}");
            assert!(
                !resp1.contains("\"steps\":0,"),
                "expected live steps > 0: {resp1}"
            );

            writeln!(
                f,
                "{{\"id\":2,\"method\":\"input\",\"params\":{{\"buttons\":[\"A\"],\"frames\":1}}}}"
            )
            .unwrap();
            f.flush().unwrap();
            let mut resp2 = String::new();
            r.read_line(&mut resp2).unwrap();
            assert!(
                resp2.contains("\"code\":\"not_implemented\""),
                "resp2={resp2}"
            );

            // Detached `log_tail` (no `--log-file`) and `gaps` must fail closed (`not_implemented`).
            for (req_id, method_req) in [
                (
                    21_u64,
                    "{\"id\":21,\"method\":\"log_tail\",\"params\":{\"lines\":4}}",
                ),
                (22_u64, "{\"id\":22,\"method\":\"gaps\"}"),
            ] {
                writeln!(f, "{method_req}").unwrap();
                f.flush().unwrap();
                let mut rline = String::new();
                r.read_line(&mut rline).unwrap();
                assert!(
                    rline.contains("\"code\":\"not_implemented\""),
                    "req_id={req_id} rline={rline}"
                );
            }
        }

        // Connect #2 (reconnect): query `status` again, then send `quit`!
        let mut c2 = None;
        for _ in 0..80_usize {
            if let Ok(f) = OpenOptions::new().read(true).write(true).open(&pipe_name) {
                c2 = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        {
            let mut f = c2.expect("second client should reconnect cleanly");
            let mut r = BufReader::new(f.try_clone().unwrap());
            writeln!(f, "{{\"id\":3,\"method\":\"status\"}}").unwrap();
            f.flush().unwrap();
            let mut resp3 = String::new();
            r.read_line(&mut resp3).unwrap();
            assert!(resp3.contains("\"id\":3") && resp3.contains("\"ok\":true"));

            writeln!(f, "{{\"id\":4,\"method\":\"quit\"}}").unwrap();
            f.flush().unwrap();
            let mut resp4 = String::new();
            r.read_line(&mut resp4).unwrap();
            assert!(resp4.contains("\"quit_requested\":true"), "resp4={resp4}");
        }

        let out = handle.join().expect("runner thread joined").unwrap();
        assert_eq!(out.exit_code, ExitCode::SUCCESS, "out={}", out.text);
        assert!(
            out.text.contains("stop_reason: quit_requested"),
            "out={}",
            out.text
        );
    }

    #[test]
    fn e2e_control_pipe_live_svc_break_and_gpu_error_before_exit() {
        // `svcBreak` NRO updates `live.svc_breaks == 1` and flips `live.benchmark_valid = false`.
        let break_code: [u32; 4] = [
            0xD2B0_0000, // movz x0, #0x8000, lsl #16
            0xD280_0001, // movz x1, #0
            0xD280_0002, // movz x2, #0
            0xD400_04C1, // svc #0x26 (svcBreak)
        ];
        let (break_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &break_code,
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x5B; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let live_brk = std::sync::Arc::new(crate::control_server::LiveControlMetrics::default());
        live_brk.benchmark_valid.store(true, Ordering::Release);
        let quit_brk = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (rep, _, _) = run_with_single_host(super::DEFAULT_CLI_DRAM_BYTES, |host| {
            super::execute_single_cpu_on_host_with_control(
                host,
                &GuestImage::Nro(&break_nro),
                Platform::Switch1,
                DramLayout::Gb4,
                &policies,
                None,
                100,
                0,
                Box::new(MemorySdFs::new()),
                super::SingleCpuRuntimeOptions {
                    vk_validation: false,
                    gpu_adapter: None,
                    resolution_scale: viberden_session::ResolutionScale::Native,
                    pipeline_cache_path: None,
                    failed_shader_dump_dir: None,
                    control: Some((&live_brk, &quit_brk)),
                    session_log: None,
                    selection: viberden_policy::LogSelection::off(),
                    run_started: std::time::Instant::now(),
                    live_input: None,
                    trace_recorder: None,
                },
                |_facts| Ok(InterpA64::new()),
            )
        })
        .unwrap();
        assert!(matches!(rep.stop_reason, StopReason::GuestBreak(_)));
        assert_eq!(live_brk.svc_breaks.load(Ordering::Relaxed), 1);
        assert!(!live_brk.benchmark_valid.load(Ordering::Acquire));

        // Live GPU error propagation into `LiveControlMetrics` on rejected `submit_gpfifo`.
        let host = std::sync::Arc::new(create_host_memory(super::DEFAULT_CLI_DRAM_BYTES).unwrap());
        let live = std::sync::Arc::new(crate::control_server::LiveControlMetrics::default());
        live.benchmark_valid.store(true, Ordering::Release);
        let mut backend = super::CliMaxwellGpuBackend::new_with_options(
            vec![std::sync::Arc::clone(&host)],
            policies,
            false,
            None,
            viberden_session::ResolutionScale::Native,
            None,
            None,
            Some(std::sync::Arc::clone(&live)),
            None,
        )
        .unwrap();
        let as_view = viberden_hos::services::nvdrv::OwnedNvGpuAsView::unbound();
        let mut syncpoints = viberden_hos::services::nvdrv::SyncpointTable::new();
        let bad_entry = 0x0000_0000_0001_0000_u64 | (4_u64 << 42);
        let res = viberden_hos::services::nvdrv::NvGpuChannelBackend::submit_gpfifo(
            &mut backend,
            1,
            &[bad_entry],
            &as_view,
            &mut syncpoints,
            0,
        );
        assert_ne!(res, viberden_hos::services::nvdrv::NvResult::Success);
        assert_eq!(live.gpu_device_errors.load(Ordering::Relaxed), 1);
        assert!(!live.benchmark_valid.load(Ordering::Acquire));
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn verify_base_propagates_runtime_options_live_metrics_and_quit() {
        // Loop NRO (`nop; b -4`): dual InterpA64 verify-base honors `quit` and updates live `steps`.
        let loop_code: [u32; 2] = [0xD503_201F, 0x17FF_FFFF];
        let (loop_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &loop_code,
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x5C; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let live = std::sync::Arc::new(crate::control_server::LiveControlMetrics::default());
        let quit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let quit_trigger = std::sync::Arc::clone(&quit);
        let live_poll = std::sync::Arc::clone(&live);
        let killer = std::thread::spawn(move || {
            for _ in 0..200_usize {
                if live_poll.steps.load(Ordering::Relaxed) >= 4 {
                    quit_trigger.store(true, Ordering::Release);
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            quit_trigger.store(true, Ordering::Release);
        });
        let policies = PolicySet::resolve(&[], None).effective;
        let (outcome, gpu_diag, _) =
            super::run_with_dual_hosts(super::DEFAULT_CLI_DRAM_BYTES, |host_a, host_b| {
                super::execute_verify_dual_cpu_on_hosts_with_options(
                    host_a,
                    host_b,
                    &GuestImage::Nro(&loop_nro),
                    Platform::Switch1,
                    DramLayout::Gb4,
                    &policies,
                    None,
                    1_000_000,
                    Box::new(MemorySdFs::new()),
                    super::BootHostResources::default(),
                    super::SingleCpuRuntimeOptions {
                        vk_validation: false,
                        gpu_adapter: None,
                        resolution_scale: viberden_session::ResolutionScale::Native,
                        pipeline_cache_path: None,
                        failed_shader_dump_dir: None,
                        control: Some((&live, &quit)),
                        session_log: None,
                        selection: viberden_policy::LogSelection::off(),
                        run_started: std::time::Instant::now(),
                        live_input: None,
                        trace_recorder: None,
                    },
                    |_facts| Ok((InterpA64::new(), InterpA64::new())),
                )
            })
            .unwrap();
        killer.join().unwrap();
        assert!(!gpu_diag.vk_validation);
        match outcome {
            VerifyOutcome::Matched(rep) => {
                assert_eq!(rep.stop_reason, StopReason::QuitRequested);
                assert!(rep.total_steps >= 4);
            }
            VerifyOutcome::Diverged(div) => panic!("unexpected divergence: {div:?}"),
        }
        assert!(live.steps.load(Ordering::Relaxed) >= 4);

        // Faulting NRO updates `unmapped_faults` in both single-CPU and verify-base paths.
        let fault_code: [u32; 2] = [0xD280_0000, 0xF940_0000]; // mov x0,#0; ldr x0,[x0]
        let (fault_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &fault_code,
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x5D; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let live_f1 = std::sync::Arc::new(crate::control_server::LiveControlMetrics::default());
        live_f1.benchmark_valid.store(true, Ordering::Release);
        let quit_f1 = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _ = run_with_single_host(super::DEFAULT_CLI_DRAM_BYTES, |host| {
            super::execute_single_cpu_on_host_with_control(
                host,
                &GuestImage::Nro(&fault_nro),
                Platform::Switch1,
                DramLayout::Gb4,
                &policies,
                None,
                100,
                0,
                Box::new(MemorySdFs::new()),
                super::SingleCpuRuntimeOptions {
                    vk_validation: false,
                    gpu_adapter: None,
                    resolution_scale: viberden_session::ResolutionScale::Native,
                    pipeline_cache_path: None,
                    failed_shader_dump_dir: None,
                    control: Some((&live_f1, &quit_f1)),
                    session_log: None,
                    selection: viberden_policy::LogSelection::off(),
                    run_started: std::time::Instant::now(),
                    live_input: None,
                    trace_recorder: None,
                },
                |_facts| Ok(InterpA64::new()),
            )
        })
        .unwrap();
        assert_eq!(live_f1.unmapped_faults.load(Ordering::Relaxed), 1);
        assert!(!live_f1.benchmark_valid.load(Ordering::Acquire));

        let live_f2 = std::sync::Arc::new(crate::control_server::LiveControlMetrics::default());
        live_f2.benchmark_valid.store(true, Ordering::Release);
        let quit_f2 = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _ = super::run_with_dual_hosts(super::DEFAULT_CLI_DRAM_BYTES, |host_a, host_b| {
            super::execute_verify_dual_cpu_on_hosts_with_options(
                host_a,
                host_b,
                &GuestImage::Nro(&fault_nro),
                Platform::Switch1,
                DramLayout::Gb4,
                &policies,
                None,
                100,
                Box::new(MemorySdFs::new()),
                super::BootHostResources::default(),
                super::SingleCpuRuntimeOptions {
                    vk_validation: false,
                    gpu_adapter: None,
                    resolution_scale: viberden_session::ResolutionScale::Native,
                    pipeline_cache_path: None,
                    failed_shader_dump_dir: None,
                    control: Some((&live_f2, &quit_f2)),
                    session_log: None,
                    selection: viberden_policy::LogSelection::off(),
                    run_started: std::time::Instant::now(),
                    live_input: None,
                    trace_recorder: None,
                },
                |_facts| Ok((InterpA64::new(), InterpA64::new())),
            )
        })
        .unwrap();
        assert_eq!(live_f2.unmapped_faults.load(Ordering::Relaxed), 1);
        assert!(!live_f2.benchmark_valid.load(Ordering::Acquire));
    }

    #[cfg(all(windows, feature = "dynarmic"))]
    #[test]
    fn e2e_verify_base_control_pipe_quit_halts_looping_guest() {
        use std::fs::OpenOptions;
        use std::io::{BufRead as _, BufReader, Write as _};
        use std::time::Duration;

        let loop_code: [u32; 2] = [0xD503_201F, 0x17FF_FFFF];
        let (loop_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &loop_code,
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x5E; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let dir = RunTempDir::new("w16d2_verify_ctrl");
        let nro_path = dir.0.join("loop.nro");
        fs::write(&nro_path, &loop_nro).unwrap();
        let pipe_name = format!(r"\\.\pipe\viberden-e2e-verify-{}", std::process::id());
        let run_args = RunArgs {
            target: RunTarget::Nro(nro_path),
            cpu: Some(CpuBackend::VerifyBase),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(5_000_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                control_pipe: Some(PathBuf::from(&pipe_name)),
                ..RunLogArgs::default()
            },
        };
        let h = std::thread::spawn(move || run_nro(&run_args, Ok(None)));
        let mut client = None;
        for _ in 0..80_usize {
            if let Ok(f) = OpenOptions::new().read(true).write(true).open(&pipe_name) {
                client = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let mut f = client.expect("verify-base control pipe ready");
        let mut r = BufReader::new(f.try_clone().unwrap());
        let mut resp = String::new();
        for _ in 0..150_usize {
            resp.clear();
            writeln!(f, "{{\"id\":1,\"method\":\"status\"}}").unwrap();
            f.flush().unwrap();
            r.read_line(&mut resp).unwrap();
            if !resp.contains("\"steps\":0,") {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!resp.contains("\"steps\":0,"), "resp={resp}");
        writeln!(f, "{{\"id\":2,\"method\":\"quit\"}}").unwrap();
        f.flush().unwrap();
        let mut qresp = String::new();
        r.read_line(&mut qresp).unwrap();
        assert!(qresp.contains("\"quit_requested\":true"), "qresp={qresp}");
        drop(r);
        drop(f);
        let out = h.join().unwrap().unwrap();
        assert!(out.text.contains("stop_reason: quit_requested"));
    }

    #[test]
    fn live_input_hub_injects_vrin_and_vrkb_into_guest_hid_shmem() {
        use std::io::Write as _;
        use std::net::TcpListener;

        let default_args = crate::args::RunLogArgs::default();
        assert!(super::LiveInputHub::open(&default_args).unwrap().is_none());
        let auto_pad_args = crate::args::RunLogArgs {
            gamepad: Some(crate::gamepad::GamepadSelection::Auto),
            ..crate::args::RunLogArgs::default()
        };
        let auto_hub = super::LiveInputHub::open(&auto_pad_args).unwrap().unwrap();
        assert!(!auto_hub.has_frame_client());
        #[cfg(windows)]
        assert!(auto_hub.xinput.is_some());
        drop(auto_hub);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let srv = std::thread::spawn(move || {
            use std::io::Read as _;
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .unwrap();
            let mut vrin = [0_u8; crate::frame_stream::VRIN_PACKET_SIZE];
            vrin[0..4].copy_from_slice(b"VRIN");
            vrin[4..12].copy_from_slice(&viberden_hos::npad_button::A.to_le_bytes());
            vrin[12..16].copy_from_slice(&20_000_i32.to_le_bytes());
            let mut vrkb = [0_u8; crate::frame_stream::VRKB_PACKET_SIZE];
            vrkb[0..4].copy_from_slice(b"VRKB");
            vrkb[4..12].copy_from_slice(&0x01_u64.to_le_bytes());
            vrkb[12..20].copy_from_slice(&(1_u64 << 4).to_le_bytes());
            sock.write_all(&vrin).unwrap();
            sock.write_all(&vrkb).unwrap();
            let mut vrfr = [0_u8; crate::frame_stream::VRFR_HEADER_SIZE + 4];
            sock.read_exact(&mut vrfr).unwrap();
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(2));
            vrfr
        });

        let log_args = crate::args::RunLogArgs {
            gamepad: Some(crate::gamepad::GamepadSelection::Off),
            frame_tcp: Some(addr),
            ..crate::args::RunLogArgs::default()
        };
        let mut hub = super::LiveInputHub::open(&log_args).unwrap().unwrap();
        assert!(hub.xinput.is_none());
        hub.send_present_frame(1, 1, &[0x11, 0x22, 0x33, 0xFF], 7, 1234, 5, 2);

        let host = std::sync::Arc::new(create_host_memory(super::DEFAULT_CLI_DRAM_BYTES).unwrap());
        let hid_paddr = viberden_types::GuestPAddr::new(0x10_0000);
        let init_img = viberden_hos::services::encode_hid_shared_memory();
        host.write_physical_bytes(
            hid_paddr,
            &init_img,
            viberden_types::WriterId::HleService(0),
        )
        .unwrap();

        for _ in 0..50 {
            hub.poll_and_apply(host.as_ref(), hid_paddr, None);
            if hub.publisher.last_published_npad.is_some() && hub.publisher.last_keyboard.is_some()
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(hub.publisher.last_published_npad.is_some());
        assert!(hub.publisher.last_keyboard.is_some());
        let _ = done_tx.send(());
        let vrfr = srv.join().unwrap();
        assert_eq!(&vrfr[0..4], b"VRFR");
        assert_eq!(u64::from_le_bytes(vrfr[12..20].try_into().unwrap()), 7);
        assert_eq!(
            &vrfr[crate::frame_stream::VRFR_HEADER_SIZE..crate::frame_stream::VRFR_HEADER_SIZE + 4],
            &[0x11, 0x22, 0x33, 0xFF]
        );

        let mut readback = vec![0_u8; viberden_hos::services::HID_SHARED_MEMORY_SIZE];
        host.read_physical_bytes(hid_paddr, &mut readback).unwrap();
        let p1_slot2 = viberden_hos::services::HID_NPAD_SHM_OFFSET
            + viberden_hos::services::HID_NPAD_FIRST_LIFO_OFFSET
            + 0x20
            + 2 * viberden_hos::services::HID_NPAD_ATOMIC_STORAGE_SIZE;
        let p1_btns =
            u64::from_le_bytes(readback[p1_slot2 + 16..p1_slot2 + 24].try_into().unwrap());
        assert_eq!(
            p1_btns,
            viberden_hos::npad_button::A | viberden_hos::npad_button::STICK_L_RIGHT
        );
        let kb_slot2 = viberden_hos::services::HID_KEYBOARD_SHM_OFFSET
            + 0x20
            + 2 * viberden_hos::services::HID_KEYBOARD_ATOMIC_STORAGE_SIZE;
        assert_eq!(
            u64::from_le_bytes(readback[kb_slot2 + 24..kb_slot2 + 32].try_into().unwrap()),
            1_u64 << 4
        );
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn execute_single_cpu_with_live_input_only_polls_observer() {
        use std::io::Write as _;
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (sent_tx, sent_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let srv = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut vrin = [0_u8; crate::frame_stream::VRIN_PACKET_SIZE];
            vrin[0..4].copy_from_slice(b"VRIN");
            vrin[4..12].copy_from_slice(&viberden_hos::npad_button::B.to_le_bytes());
            sock.write_all(&vrin).unwrap();
            sock.flush().unwrap();
            let _ = sent_tx.send(());
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(2));
        });
        let log_args = crate::args::RunLogArgs {
            gamepad: Some(crate::gamepad::GamepadSelection::Off),
            frame_tcp: Some(addr),
            ..crate::args::RunLogArgs::default()
        };
        let hub = std::sync::Arc::new(std::sync::Mutex::new(
            super::LiveInputHub::open(&log_args).unwrap().unwrap(),
        ));
        sent_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));

        let (ret_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0], // RET
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x6A; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let policies = PolicySet::default();
        super::run_with_single_host(super::DEFAULT_CLI_DRAM_BYTES, |host| {
            let _ = super::execute_single_cpu_on_host_with_control(
                host,
                &GuestImage::Nro(&ret_nro),
                Platform::Switch1,
                DramLayout::Gb4,
                &policies,
                None,
                100,
                0,
                Box::new(MemorySdFs::new()),
                super::SingleCpuRuntimeOptions {
                    vk_validation: false,
                    gpu_adapter: None,
                    resolution_scale: viberden_session::ResolutionScale::Native,
                    pipeline_cache_path: None,
                    failed_shader_dump_dir: None,
                    control: None,
                    session_log: None,
                    selection: viberden_policy::LogSelection::off(),
                    run_started: std::time::Instant::now(),
                    live_input: Some(std::sync::Arc::clone(&hub)),
                    trace_recorder: None,
                },
                |_facts| Ok(InterpA64::new()),
            )?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            hub.lock().unwrap().publisher.last_published_npad,
            Some(viberden_hos::HidInputSample {
                buttons: viberden_hos::npad_button::B,
                ..viberden_hos::HidInputSample::default()
            })
        );
        let _ = done_tx.send(());
        srv.join().unwrap();
    }

    #[expect(clippy::too_many_arguments, reason = "unit test IPC helper")]
    fn test_send_nv_cmif(
        host: &super::CliHostMemory,
        booted: &mut super::BootedProcess,
        nv_obj: viberden_types::KernelObjectHandle,
        scratch_va: u64,
        cmd_id: u32,
        copy_handles: &[u32],
        raw_in: &[u8],
        a_bytes: &[u8],
        b_len: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        use viberden_hos::ipc::IpcBridge;

        let a_va = scratch_va;
        let b_va = scratch_va + 0x400;
        let mut hle = host.open_producer_view(WriterId::HleService(0)).unwrap();
        if !a_bytes.is_empty() {
            hle.write_bytes(GuestVAddr::new(a_va), WriterId::HleService(0), a_bytes)
                .unwrap();
        }
        let mut words = vec![0_u32, 0_u32];
        let has_hd = !copy_handles.is_empty();
        if has_hd {
            let copy_n = u32::try_from(copy_handles.len()).unwrap();
            words.push(copy_n << 1);
            words.extend_from_slice(copy_handles);
        }
        let mut a_cnt = 0_u8;
        let mut b_cnt = 0_u8;
        if !a_bytes.is_empty() {
            let d = BufferDescriptorABW {
                address: a_va,
                size: u64::try_from(a_bytes.len()).unwrap(),
                flags: 0,
            };
            words.extend_from_slice(&d.encode());
            a_cnt = 1;
        }
        if b_len > 0 {
            let d = BufferDescriptorABW {
                address: b_va,
                size: u64::try_from(b_len).unwrap(),
                flags: 0,
            };
            words.extend_from_slice(&d.encode());
            b_cnt = 1;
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
        while payload.len() % 4 != 0 {
            payload.push(0);
        }
        for chunk in payload.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
        words.extend(std::iter::repeat_n(
            0,
            CMIF_ALIGNMENT_WORDS.saturating_sub(pad),
        ));
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: a_cnt,
            num_buf_b: b_cnt,
            num_buf_w: 0,
            data_words: u16::try_from(words.len() - raw_start).unwrap(),
            c_descriptor_flags: viberden_hos::ipc::wire::BufferCFlags::Disabled,
            enable_handle_descriptor: has_hd,
        };
        let [w0, w1] = hdr.encode();
        words[0] = w0;
        words[1] = w1;
        let mut frame = [0_u8; IPC_BUFFER_SIZE];
        for (i, w) in words.iter().enumerate() {
            frame[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        hle.write_bytes(booted.tls_va, WriterId::HleService(0), &frame)
            .unwrap();
        let rc = booted.ipc.execute_sync_request(
            &mut booted.kernel,
            booted.main_thread,
            booted.tls_va,
            nv_obj,
            &mut hle,
        );
        assert_eq!(rc, viberden_hos::result::ResultCode::SUCCESS);
        let mut resp_buf = [0_u8; IPC_BUFFER_SIZE];
        hle.read_bytes(booted.tls_va, &mut resp_buf).unwrap();
        let mut out_b = vec![0_u8; b_len];
        if b_len > 0 {
            hle.read_bytes(GuestVAddr::new(b_va), &mut out_b).unwrap();
        }
        (resp_buf[32..64].to_vec(), out_b)
    }

    fn test_prealloc_and_queue_4x2(
        vi: &std::sync::Arc<std::sync::Mutex<viberden_hos::services::vi::ViState>>,
        binder_id: i32,
        fmt: u32,
        handle_id: u32,
        transform: u32,
    ) {
        use viberden_hos::services::vi::{
            NV_GRAPHIC_BUFFER_SIZE, OutputParcel, PARCEL_HEADER_SIZE, QUEUE_BUFFER_INPUT_SIZE,
        };

        let make_parcel = |body: &[u8]| -> Vec<u8> {
            let token = "android.gui.IGraphicBufferProducer";
            let mut p = OutputParcel::new();
            p.write_u32(0x100);
            p.write_u32(u32::try_from(token.len()).unwrap());
            let mut utf16 = Vec::with_capacity((token.len() + 1) * 2);
            for ch in token.encode_utf16() {
                utf16.extend_from_slice(&ch.to_le_bytes());
            }
            utf16.extend_from_slice(&0_u16.to_le_bytes());
            p.write_bytes_aligned(&utf16);
            p.write_bytes_aligned(body);
            p.serialize()
        };
        let mut gbuf = vec![0_u8; NV_GRAPHIC_BUFFER_SIZE];
        gbuf[0x04..0x08].copy_from_slice(&4_u32.to_le_bytes());
        gbuf[0x08..0x0C].copy_from_slice(&2_u32.to_le_bytes());
        gbuf[0x0C..0x10].copy_from_slice(&4_u32.to_le_bytes());
        gbuf[0x10..0x14].copy_from_slice(&fmt.to_le_bytes());
        gbuf[0x2C..0x30].copy_from_slice(&handle_id.to_le_bytes());
        let mut pa_body = Vec::new();
        pa_body.extend_from_slice(&0_i32.to_le_bytes());
        pa_body.extend_from_slice(&1_u32.to_le_bytes());
        pa_body.extend_from_slice(&u32::try_from(gbuf.len()).unwrap().to_le_bytes());
        pa_body.extend_from_slice(&0_u32.to_le_bytes());
        pa_body.extend_from_slice(&gbuf);
        let mut g = vi.lock().unwrap();
        let _ = g.transact_binder(binder_id, 14, &make_parcel(&pa_body));
        let dq_in: Vec<u8> = [0_u32, 4, 2, fmt, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let (dq_reply, _) = g
            .transact_binder(binder_id, 3, &make_parcel(&dq_in))
            .unwrap();
        let dq_slot = i32::from_le_bytes(
            dq_reply[PARCEL_HEADER_SIZE..PARCEL_HEADER_SIZE + 4]
                .try_into()
                .unwrap(),
        );
        let _ = g.transact_binder(binder_id, 1, &make_parcel(&dq_slot.to_le_bytes()));
        let mut q_input = [0_u8; QUEUE_BUFFER_INPUT_SIZE];
        q_input[0x20..0x24].copy_from_slice(&transform.to_le_bytes());
        let mut qb = Vec::new();
        qb.extend_from_slice(&dq_slot.to_le_bytes());
        qb.extend_from_slice(
            &u32::try_from(QUEUE_BUFFER_INPUT_SIZE)
                .unwrap()
                .to_le_bytes(),
        );
        qb.extend_from_slice(&0_u32.to_le_bytes());
        qb.extend_from_slice(&q_input);
        let _ = g.transact_binder(binder_id, 7, &make_parcel(&qb));
    }

    fn test_setup_swizzled_nvmap_surfaces(
        host: &super::CliHostMemory,
        booted: &mut super::BootedProcess,
        publisher: &mut super::HostMappingPublisher<'_>,
        linear1: &[u8],
        linear2: &[u8],
    ) -> (u32, u32, u32) {
        use viberden_gpu_core::maxwell::{
            BlockLinearSubrect, BlockLinearSurfaceDesc, swizzle_subrect,
        };
        use viberden_hos::ipc::IpcBridge;

        let map_base = booted.kernel.page_table().alias_region().start.get();
        let surface_one_va = GuestVAddr::new(map_base);
        let surface_two_va = GuestVAddr::new(map_base + 0x1_0000);
        let scratch_va = map_base + 0x2_0000;
        super::map_fresh_region(
            &mut booted.kernel,
            publisher,
            surface_one_va,
            ByteLen::new(0x2_1000),
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
            None,
        )
        .unwrap();

        let rect_4x2 = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes: 16,
                height: 2,
                depth: 1,
                block_height_log2: crate::frame_stream::SWITCH_DISPLAY_BLOCK_HEIGHT_LOG2,
                block_depth_log2: 0,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: 16,
            num_lines: 2,
            pitch_linear: 16,
            reverse_linear_rows: false,
        };
        let tiled_size = usize::try_from(
            viberden_gpu_core::maxwell::block_linear_footprint_bytes(
                16,
                2,
                1,
                crate::frame_stream::SWITCH_DISPLAY_BLOCK_HEIGHT_LOG2,
                0,
            )
            .unwrap()
            .get(),
        )
        .unwrap();
        let mut tiled1 = vec![0_u8; tiled_size];
        let mut tiled2 = vec![0_u8; tiled_size];
        swizzle_subrect(&mut tiled1, linear1, rect_4x2).unwrap();
        swizzle_subrect(&mut tiled2, linear2, rect_4x2).unwrap();
        {
            let mut hle = host.open_producer_view(WriterId::HleService(0)).unwrap();
            hle.write_bytes(surface_one_va, WriterId::HleService(0), &tiled1)
                .unwrap();
            hle.write_bytes(surface_two_va, WriterId::HleService(0), &tiled2)
                .unwrap();
        }

        let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
        booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
        let ev_obj = booted.kernel.create_event_object(false).unwrap();
        let ev_gh = booted.kernel.insert_ipc_handle(ev_obj).unwrap().raw();
        let _ = test_send_nv_cmif(
            host,
            booted,
            nv_obj,
            scratch_va,
            3, // Initialize
            &[ev_gh, ev_gh],
            &0x1000_u32.to_le_bytes(),
            &[],
            0,
        );
        let (open_raw, _) = test_send_nv_cmif(
            host,
            booted,
            nv_obj,
            scratch_va,
            0,
            &[],
            &[],
            b"/dev/nvmap",
            0,
        );
        let nvmap_fd = i32::from_le_bytes(open_raw[0..4].try_into().unwrap());
        let alloc_nvmap = |booted: &mut super::BootedProcess, va: u64| -> u32 {
            let mut create_in = [0_u8; 8];
            create_in[0..4].copy_from_slice(&0x1_0000_u32.to_le_bytes());
            let mut raw = [0_u8; 8];
            raw[0..4].copy_from_slice(&nvmap_fd.to_le_bytes());
            raw[4..8].copy_from_slice(&0xC008_0101_u32.to_le_bytes());
            let (_, c_out) = test_send_nv_cmif(
                host,
                booted,
                nv_obj,
                scratch_va,
                1,
                &[],
                &raw,
                &create_in,
                8,
            );
            let handle_id = u32::from_le_bytes(c_out[4..8].try_into().unwrap());
            let mut alloc_in = [0_u8; 32];
            alloc_in[0..4].copy_from_slice(&handle_id.to_le_bytes());
            alloc_in[12..16].copy_from_slice(&0x1000_u32.to_le_bytes());
            alloc_in[24..32].copy_from_slice(&va.to_le_bytes());
            raw[4..8].copy_from_slice(&0xC020_0104_u32.to_le_bytes());
            let _ = test_send_nv_cmif(
                host,
                booted,
                nv_obj,
                scratch_va,
                1,
                &[],
                &raw,
                &alloc_in,
                32,
            );
            handle_id
        };
        let handle1 = alloc_nvmap(booted, surface_one_va.get());
        let handle2 = alloc_nvmap(booted, surface_two_va.get());
        let handle_zero_va = alloc_nvmap(booted, 0);
        (handle1, handle2, handle_zero_va)
    }

    fn assert_read_and_decode_frame_bounds(
        host: &super::CliHostMemory,
        nvdrv_state: &std::sync::Arc<std::sync::Mutex<viberden_hos::services::nvdrv::NvDrvState>>,
        valid_handle: u32,
        zero_va_handle: u32,
    ) {
        let probe_info = |buffer_handle: u32, offset: u32| viberden_hos::PresentedFrameInfo {
            frame_number: 1,
            width: 4,
            height: 2,
            stride: 4,
            format: crate::frame_stream::PIXEL_FORMAT_RGBA8888,
            external_format: 0,
            buffer_handle,
            offset,
            transform: 0,
            crop: [0; 4],
        };
        let tiled_u32 = u32::try_from(
            crate::frame_stream::presented_frame_tiled_size(probe_info(valid_handle, 0)).unwrap(),
        )
        .unwrap();
        let exact_off = 0x1_0000_u32 - tiled_u32;
        assert!(
            super::read_and_decode_presented_frame(
                host,
                nvdrv_state,
                probe_info(valid_handle, exact_off),
            )
            .is_some()
        );
        assert!(
            super::read_and_decode_presented_frame(
                host,
                nvdrv_state,
                probe_info(valid_handle, exact_off + 1),
            )
            .is_none()
        );
        assert!(
            super::read_and_decode_presented_frame(
                host,
                nvdrv_state,
                probe_info(zero_va_handle, 0),
            )
            .is_none()
        );
        let base_h = viberden_hos::services::nvdrv::NvMapHandle {
            id: 1,
            size: 0x1_0000,
            orig_size: 0x1_0000,
            align: 0x1000,
            flags: 0,
            kind: 0,
            guest_va: 0x4000_0000,
            allocated: true,
            dups: 1,
            pins: 0,
        };
        assert_eq!(
            super::resolve_nvmap_framebuffer_va(&base_h, 0x100, 0x200),
            Some(GuestVAddr::new(0x4000_0100))
        );
        assert_eq!(
            super::resolve_nvmap_framebuffer_va(
                &viberden_hos::services::nvdrv::NvMapHandle {
                    allocated: false,
                    ..base_h.clone()
                },
                0,
                0x200
            ),
            None
        );
        assert_eq!(
            super::resolve_nvmap_framebuffer_va(
                &viberden_hos::services::nvdrv::NvMapHandle {
                    guest_va: 0,
                    ..base_h
                },
                0,
                0x200
            ),
            None
        );
    }

    fn assert_disconnect_skips_decode(
        hub: &std::sync::Arc<std::sync::Mutex<super::LiveInputHub>>,
        vi_state: &std::sync::Arc<std::sync::Mutex<viberden_hos::services::vi::ViState>>,
        binder_id: i32,
        expected_decode_errors: u64,
    ) {
        for _ in 0..50 {
            let mut g = hub.lock().unwrap();
            let _ = g.frame_client.as_mut().unwrap().poll_inputs();
            if g.is_frame_stream_disconnected() {
                break;
            }
            drop(g);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(hub.lock().unwrap().is_frame_stream_disconnected());
        test_prealloc_and_queue_4x2(
            vi_state,
            binder_id,
            crate::frame_stream::PIXEL_FORMAT_RGBA8888,
            0x9999,
            0,
        );
        assert_eq!(
            hub.lock()
                .unwrap()
                .frame_stream_diagnostics()
                .frame_decode_errors,
            expected_decode_errors
        );
    }

    #[test]
    fn install_vi_present_hook_streams_real_unswizzled_bgra_and_flipv_frames_over_tcp() {
        use std::io::Read as _;
        use std::net::TcpListener;

        let (ret_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x7B; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let host = std::sync::Arc::new(create_host_memory(super::DEFAULT_CLI_DRAM_BYTES).unwrap());
        let mut publisher = super::HostMappingPublisher::new(host.as_ref());
        let mut booted = super::boot_guest_image(
            &GuestImage::Nro(&ret_nro),
            Platform::Switch1,
            DramLayout::Gb4,
            super::DEFAULT_CLI_DRAM_BYTES,
            None,
            Box::new(MemorySdFs::new()),
            &mut publisher,
        )
        .unwrap();

        let mut linear1_bgra = Vec::with_capacity(32);
        let mut expected1_rgba = Vec::with_capacity(32);
        for y in 0_u8..2 {
            for x in 0_u8..4 {
                let (r, g, b, a) = (x * 40 + 10, y * 100 + 20, x * 20 + 5, 0xFF);
                linear1_bgra.extend_from_slice(&[b, g, r, a]);
                expected1_rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        let mut linear2_rgba = Vec::with_capacity(32);
        for y in 0_u8..2 {
            for x in 0_u8..4 {
                linear2_rgba.extend_from_slice(&[y * 120 + 3, x * 50 + 7, 0xCC, 0xEE]);
            }
        }
        let mut expected2_flipv = Vec::with_capacity(32);
        expected2_flipv.extend_from_slice(&linear2_rgba[16..32]);
        expected2_flipv.extend_from_slice(&linear2_rgba[0..16]);

        let (handle1, handle2, handle_zero_va) = test_setup_swizzled_nvmap_surfaces(
            host.as_ref(),
            &mut booted,
            &mut publisher,
            &linear1_bgra,
            &linear2_rgba,
        );
        assert_read_and_decode_frame_bounds(
            host.as_ref(),
            &booted.nvdrv_state,
            handle1,
            handle_zero_va,
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let rx_thread = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .unwrap();
            let mut frames = Vec::new();
            for _ in 0..2 {
                let mut hdr = [0_u8; crate::frame_stream::VRFR_HEADER_SIZE];
                sock.read_exact(&mut hdr).unwrap();
                let w = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                let h = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
                let fidx = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
                let mut px = vec![0_u8; (w as usize) * (h as usize) * 4];
                sock.read_exact(&mut px).unwrap();
                frames.push((w, h, fidx, px));
            }
            frames
        });

        let log_args = crate::args::RunLogArgs {
            gamepad: Some(crate::gamepad::GamepadSelection::Off),
            frame_tcp: Some(addr),
            ..crate::args::RunLogArgs::default()
        };
        let hub = std::sync::Arc::new(std::sync::Mutex::new(
            super::LiveInputHub::open(&log_args).unwrap().unwrap(),
        ));
        let gpu_diag_arc = std::sync::Arc::new(std::sync::Mutex::new(
            super::CliGpuExecDiagnostics::new(false),
        ));
        super::install_vi_present_hook(
            &booted.vi_state,
            &booted.nvdrv_state,
            &host,
            &gpu_diag_arc,
            &super::SingleCpuRuntimeOptions {
                vk_validation: false,
                gpu_adapter: None,
                resolution_scale: viberden_session::ResolutionScale::Native,
                pipeline_cache_path: None,
                failed_shader_dump_dir: None,
                control: None,
                session_log: None,
                selection: viberden_policy::LogSelection::off(),
                run_started: std::time::Instant::now(),
                live_input: Some(std::sync::Arc::clone(&hub)),
                trace_recorder: None,
            },
        );

        let binder_id = {
            let mut g = booted.vi_state.lock().unwrap();
            let d = g.open_display("Default").unwrap();
            g.create_stray_layer(d).unwrap().1
        };
        test_prealloc_and_queue_4x2(
            &booted.vi_state,
            binder_id,
            crate::frame_stream::PIXEL_FORMAT_BGRA8888,
            handle1,
            0,
        );
        test_prealloc_and_queue_4x2(
            &booted.vi_state,
            binder_id,
            crate::frame_stream::PIXEL_FORMAT_RGBA8888,
            handle2,
            crate::frame_stream::TRANSFORM_FLIP_V,
        );
        // Unknown nvmap handle: must NOT send a 1x1 black placeholder, increments frame_decode_errors.
        test_prealloc_and_queue_4x2(
            &booted.vi_state,
            binder_id,
            crate::frame_stream::PIXEL_FORMAT_RGBA8888,
            0x9999,
            0,
        );

        let frames = rx_thread.join().unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], (4, 2, 1, expected1_rgba));
        assert_eq!(frames[1], (4, 2, 2, expected2_flipv));

        let diag = hub.lock().unwrap().frame_stream_diagnostics();
        assert_eq!(diag.frames_sent, 2);
        assert_eq!(diag.frame_decode_errors, 1);
        assert_eq!(diag.frames_dropped, 0);
        assert_eq!(diag.send_errors, 0);
        {
            let h = hub.lock().unwrap();
            assert!(h.decode_scratch.tiled.capacity() > 0);
            assert!(h.decode_scratch.linear.capacity() > 0);
            assert!(h.decode_scratch.rgba.capacity() > 0);
        }
        assert_eq!(
            super::format_frame_stream_summary_line(&diag),
            "frame_stream: frames_sent=2 frames_dropped=0 frame_decode_errors=1 present_pass_errors=0 send_errors=0 disconnect_events=0 shm_write_errors=0\n"
        );
        assert_disconnect_skips_decode(&hub, &booted.vi_state, binder_id, 1);
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn live_input_hub_neutralizes_disconnected_sources_and_retries_shm_write_errors() {
        let make_hub = || super::LiveInputHub {
            gamepad: crate::gamepad::GamepadSelection::Off,
            layout: crate::gamepad::GamepadLayout::Nintendo,
            xinput: None,
            frame_client: None,
            present_pipeline: None,
            decode_scratch: crate::frame_stream::FrameDecodeScratch::default(),
            publisher: super::HidShmPublisher::new(),
            active_sources: super::ActiveHidSources::default(),
            control_state: None,
            active_control_hold: None,
            device_poll: super::DevicePoll::default(),
            control_hold_needs_release: false,
            frame_decode_errors: 0,
            present_pass_errors: 0,
            last_present_pass_error: None,
            disconnect_logged: false,
        };
        let local_a = viberden_hos::HidInputSample {
            buttons: viberden_hos::npad_button::A,
            left_x: 10_000,
            ..viberden_hos::HidInputSample::default()
        };
        let remote_b = viberden_hos::HidInputSample {
            buttons: viberden_hos::npad_button::B,
            right_x: -15_000,
            ..viberden_hos::HidInputSample::default()
        };
        let kb_sample = viberden_hos::HidKeyboardSample {
            modifier: 0x02,
            keys: [1 << 4, 0, 0, 0],
        };

        // 1. Local XInput press -> disconnect -> neutral release; subsequent None does not write.
        let mut hub = make_hub();
        let mut writes = 0_u32;
        hub.apply_polled_samples_with_writer(Some(local_a), None, None, |_| -> Result<(), ()> {
            writes += 1;
            Ok(())
        });
        assert_eq!(writes, 1);
        assert_eq!(hub.publisher.last_published_npad, Some(local_a));
        assert!(hub.active_sources.xinput);
        hub.apply_polled_samples_with_writer(None, None, None, |_| -> Result<(), ()> {
            writes += 1;
            Ok(())
        });
        assert_eq!(writes, 2);
        assert_eq!(
            hub.publisher.last_published_npad,
            Some(viberden_hos::HidInputSample::default())
        );
        assert!(!hub.active_sources.xinput);
        hub.apply_polled_samples_with_writer(None, None, None, |_| -> Result<(), ()> {
            writes += 1;
            Ok(())
        });
        assert_eq!(writes, 2);

        // 2. Simultaneous local + remote -> disconnect remote preserves local; disconnect local preserves remote.
        hub.apply_polled_samples_with_writer(
            Some(local_a),
            Some(remote_b),
            None,
            |_| -> Result<(), ()> { Ok(()) },
        );
        assert_eq!(
            hub.publisher.last_published_npad,
            Some(crate::gamepad::merge_hid_samples(local_a, remote_b))
        );
        hub.apply_polled_samples_with_writer(Some(local_a), None, None, |_| -> Result<(), ()> {
            Ok(())
        });
        assert_eq!(hub.publisher.last_published_npad, Some(local_a));
        assert!(hub.active_sources.xinput && !hub.active_sources.remote_npad);

        hub.apply_polled_samples_with_writer(
            Some(local_a),
            Some(remote_b),
            None,
            |_| -> Result<(), ()> { Ok(()) },
        );
        hub.apply_polled_samples_with_writer(None, Some(remote_b), None, |_| -> Result<(), ()> {
            Ok(())
        });
        assert_eq!(hub.publisher.last_published_npad, Some(remote_b));
        assert!(!hub.active_sources.xinput && hub.active_sources.remote_npad);

        // 3. SHM write failure increments shm_write_errors, leaves last_*/was_active unconfirmed, and succeeds on retry.
        let mut retry_hub = make_hub();
        retry_hub.apply_polled_samples_with_writer(
            Some(local_a),
            None,
            Some(kb_sample),
            |_| -> Result<(), ()> { Err(()) },
        );
        assert_eq!(retry_hub.publisher.shm_write_errors(), 1);
        assert_eq!(retry_hub.publisher.last_published_npad, None);
        assert_eq!(retry_hub.publisher.last_keyboard, None);
        assert!(!retry_hub.active_sources.xinput);
        assert!(!retry_hub.active_sources.remote_kb);

        retry_hub.apply_polled_samples_with_writer(
            Some(local_a),
            None,
            Some(kb_sample),
            |_| -> Result<(), ()> { Ok(()) },
        );
        assert_eq!(retry_hub.publisher.shm_write_errors(), 1);
        assert_eq!(retry_hub.publisher.last_published_npad, Some(local_a));
        assert_eq!(retry_hub.publisher.last_keyboard, Some(kb_sample));
        assert!(retry_hub.active_sources.xinput);
        assert!(retry_hub.active_sources.remote_kb);
    }

    #[test]
    fn live_input_hub_tcp_eof_neutralizes_npad_and_keyboard_while_wouldblock_preserves() {
        use std::io::Write as _;
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (close_tx, close_rx) = std::sync::mpsc::channel::<()>();
        let srv = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut vrin = [0_u8; crate::frame_stream::VRIN_PACKET_SIZE];
            vrin[0..4].copy_from_slice(b"VRIN");
            vrin[4..12].copy_from_slice(&viberden_hos::npad_button::X.to_le_bytes());
            let mut vrkb = [0_u8; crate::frame_stream::VRKB_PACKET_SIZE];
            vrkb[0..4].copy_from_slice(b"VRKB");
            vrkb[4..12].copy_from_slice(&0x04_u64.to_le_bytes());
            vrkb[12..20].copy_from_slice(&(1_u64 << 8).to_le_bytes());
            sock.write_all(&vrin).unwrap();
            sock.write_all(&vrkb).unwrap();
            let _ = close_rx.recv_timeout(std::time::Duration::from_secs(2));
            drop(sock);
        });
        let log_args = crate::args::RunLogArgs {
            gamepad: Some(crate::gamepad::GamepadSelection::Off),
            frame_tcp: Some(addr),
            ..crate::args::RunLogArgs::default()
        };
        let mut tcp_hub = super::LiveInputHub::open(&log_args).unwrap().unwrap();
        let host = std::sync::Arc::new(create_host_memory(super::DEFAULT_CLI_DRAM_BYTES).unwrap());
        let hid_paddr = viberden_types::GuestPAddr::new(0x10_0000);
        host.write_physical_bytes(
            hid_paddr,
            &viberden_hos::services::encode_hid_shared_memory(),
            WriterId::HleService(0),
        )
        .unwrap();
        for _ in 0..50 {
            tcp_hub.poll_and_apply(host.as_ref(), hid_paddr, None);
            if tcp_hub.publisher.last_published_npad.is_some()
                && tcp_hub.publisher.last_keyboard.is_some()
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(
            tcp_hub.publisher.last_published_npad.unwrap().buttons,
            viberden_hos::npad_button::X
        );
        assert_eq!(tcp_hub.publisher.last_keyboard.unwrap().keys[0], 1_u64 << 8);
        // WouldBlock poll preserves active remote input.
        tcp_hub.poll_and_apply(host.as_ref(), hid_paddr, None);
        assert_eq!(
            tcp_hub.publisher.last_published_npad.unwrap().buttons,
            viberden_hos::npad_button::X
        );
        assert_eq!(tcp_hub.take_unlogged_disconnect_reason(), None);

        // Peer EOF neutralizes both npad and keyboard in guest SHM and reports disconnect once.
        let _ = close_tx.send(());
        srv.join().unwrap();
        for _ in 0..50 {
            tcp_hub.poll_and_apply(host.as_ref(), hid_paddr, None);
            if tcp_hub.publisher.last_published_npad
                == Some(viberden_hos::HidInputSample::default())
                && tcp_hub.publisher.last_keyboard
                    == Some(viberden_hos::HidKeyboardSample::default())
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(
            tcp_hub.publisher.last_published_npad,
            Some(viberden_hos::HidInputSample::default())
        );
        assert_eq!(
            tcp_hub.publisher.last_keyboard,
            Some(viberden_hos::HidKeyboardSample::default())
        );
        assert!(tcp_hub.take_unlogged_disconnect_reason().is_some());
        assert_eq!(tcp_hub.take_unlogged_disconnect_reason(), None);
        assert_eq!(tcp_hub.frame_stream_diagnostics().disconnect_events, 1);
        teardown_host_memory(&host).unwrap();
    }

    fn read_npad_lifo_snapshot(
        buf: &[u8],
        entry_idx: usize,
        lifo_idx: usize,
    ) -> (i64, i64, u64, [i32; 4], Vec<u64>) {
        use viberden_hos::services::{
            HID_LIFO_TOTAL_BUFFER_COUNT, HID_NPAD_ATOMIC_STORAGE_SIZE, HID_NPAD_ENTRY_STRIDE,
            HID_NPAD_FIRST_LIFO_OFFSET, HID_NPAD_GENERIC_LIFO_SIZE, HID_NPAD_SHM_OFFSET,
        };
        let lifo_base = HID_NPAD_SHM_OFFSET
            + entry_idx * HID_NPAD_ENTRY_STRIDE
            + HID_NPAD_FIRST_LIFO_OFFSET
            + lifo_idx * HID_NPAD_GENERIC_LIFO_SIZE;
        let tail = i64::from_le_bytes(buf[lifo_base + 0x10..lifo_base + 0x18].try_into().unwrap());
        let count = i64::from_le_bytes(buf[lifo_base + 0x18..lifo_base + 0x20].try_into().unwrap());
        let total = usize::try_from(HID_LIFO_TOTAL_BUFFER_COUNT).unwrap();
        let mut all_slot_buttons = Vec::with_capacity(total);
        for slot in 0..total {
            let slot_base = lifo_base + 0x20 + slot * HID_NPAD_ATOMIC_STORAGE_SIZE;
            let buttons =
                u64::from_le_bytes(buf[slot_base + 0x10..slot_base + 0x18].try_into().unwrap());
            all_slot_buttons.push(buttons);
        }
        let latest_idx = usize::try_from(tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap();
        let latest_base = lifo_base + 0x20 + latest_idx * HID_NPAD_ATOMIC_STORAGE_SIZE;
        let latest_buttons = u64::from_le_bytes(
            buf[latest_base + 0x10..latest_base + 0x18]
                .try_into()
                .unwrap(),
        );
        let latest_sticks = [
            i32::from_le_bytes(
                buf[latest_base + 0x18..latest_base + 0x1C]
                    .try_into()
                    .unwrap(),
            ),
            i32::from_le_bytes(
                buf[latest_base + 0x1C..latest_base + 0x20]
                    .try_into()
                    .unwrap(),
            ),
            i32::from_le_bytes(
                buf[latest_base + 0x20..latest_base + 0x24]
                    .try_into()
                    .unwrap(),
            ),
            i32::from_le_bytes(
                buf[latest_base + 0x24..latest_base + 0x28]
                    .try_into()
                    .unwrap(),
            ),
        ];
        (tail, count, latest_buttons, latest_sticks, all_slot_buttons)
    }

    fn read_keyboard_lifo_snapshot(buf: &[u8]) -> (i64, i64, u32, [u64; 4], Vec<[u64; 4]>) {
        use viberden_hos::services::{
            HID_KEYBOARD_ATOMIC_STORAGE_SIZE, HID_KEYBOARD_SHM_OFFSET, HID_LIFO_TOTAL_BUFFER_COUNT,
        };
        let lifo_base = HID_KEYBOARD_SHM_OFFSET;
        let tail = i64::from_le_bytes(buf[lifo_base + 0x10..lifo_base + 0x18].try_into().unwrap());
        let count = i64::from_le_bytes(buf[lifo_base + 0x18..lifo_base + 0x20].try_into().unwrap());
        let total = usize::try_from(HID_LIFO_TOTAL_BUFFER_COUNT).unwrap();
        let mut all_slot_keys = Vec::with_capacity(total);
        for slot in 0..total {
            let slot_base = lifo_base + 0x20 + slot * HID_KEYBOARD_ATOMIC_STORAGE_SIZE;
            let keys = [
                u64::from_le_bytes(buf[slot_base + 0x18..slot_base + 0x20].try_into().unwrap()),
                u64::from_le_bytes(buf[slot_base + 0x20..slot_base + 0x28].try_into().unwrap()),
                u64::from_le_bytes(buf[slot_base + 0x28..slot_base + 0x30].try_into().unwrap()),
                u64::from_le_bytes(buf[slot_base + 0x30..slot_base + 0x38].try_into().unwrap()),
            ];
            all_slot_keys.push(keys);
        }
        let latest_idx = usize::try_from(tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap();
        let latest_base = lifo_base + 0x20 + latest_idx * HID_KEYBOARD_ATOMIC_STORAGE_SIZE;
        let latest_modifier = u32::from_le_bytes(
            buf[latest_base + 0x10..latest_base + 0x14]
                .try_into()
                .unwrap(),
        );
        let latest_keys = all_slot_keys[latest_idx];
        (tail, count, latest_modifier, latest_keys, all_slot_keys)
    }

    #[test]
    fn live_input_hub_reverts_hid_mirror_on_shm_write_error_for_npad_and_keyboard() {
        let make_hub = || super::LiveInputHub {
            gamepad: crate::gamepad::GamepadSelection::Off,
            layout: crate::gamepad::GamepadLayout::Nintendo,
            xinput: None,
            frame_client: None,
            present_pipeline: None,
            decode_scratch: crate::frame_stream::FrameDecodeScratch::default(),
            publisher: super::HidShmPublisher::new(),
            active_sources: super::ActiveHidSources::default(),
            control_state: None,
            active_control_hold: None,
            device_poll: super::DevicePoll::default(),
            control_hold_needs_release: false,
            frame_decode_errors: 0,
            present_pass_errors: 0,
            last_present_pass_error: None,
            disconnect_logged: false,
        };
        let neutral_npad = viberden_hos::HidInputSample::default();
        let local_a = viberden_hos::HidInputSample {
            buttons: viberden_hos::npad_button::A,
            left_x: 10_000,
            ..viberden_hos::HidInputSample::default()
        };
        let neutral_kb = viberden_hos::HidKeyboardSample::default();
        let kb_sample = viberden_hos::HidKeyboardSample {
            modifier: 0x02,
            keys: [1 << 4, 0, 0, 0],
        };
        let hh_idx = viberden_hos::services::HID_NPAD_HANDHELD_ENTRY_IDX;

        // 1. NPad neutral Ok -> press A Err -> release A + keyboard-only Ok must not leak A.
        let mut hub = make_hub();
        let mut published = Vec::new();
        hub.apply_polled_samples_with_writer(Some(neutral_npad), None, None, |buf| {
            published = buf.to_vec();
            Ok::<(), ()>(())
        });
        for (entry, lifo) in [(0, 0), (hh_idx, 1)] {
            let (tail, count, buttons, sticks, all_buttons) =
                read_npad_lifo_snapshot(&published, entry, lifo);
            assert_eq!((tail, count, buttons, sticks), (2, 3, 0, [0; 4]));
            assert!(all_buttons.iter().all(|&b| b == 0));
        }
        let neutral_snapshot = published.clone();

        hub.apply_polled_samples_with_writer(Some(local_a), None, None, |_| Err::<(), ()>(()));
        assert_eq!(hub.publisher.shm_write_errors(), 1);
        assert_eq!(hub.publisher.last_published_npad, Some(neutral_npad));
        assert!(hub.active_sources.xinput);
        assert_eq!(hub.publisher.hid_mirror, neutral_snapshot);

        hub.apply_polled_samples_with_writer(Some(neutral_npad), None, Some(kb_sample), |buf| {
            published = buf.to_vec();
            Ok::<(), ()>(())
        });
        let (kb_tail, kb_count, kb_mod, kb_keys, _) = read_keyboard_lifo_snapshot(&published);
        assert_eq!(
            (kb_tail, kb_count, kb_mod, kb_keys),
            (2, 3, 0x02, kb_sample.keys)
        );
        for (entry, lifo) in [(0, 0), (hh_idx, 1)] {
            let (tail, count, buttons, sticks, all_buttons) =
                read_npad_lifo_snapshot(&published, entry, lifo);
            assert_eq!((tail, count, buttons, sticks), (2, 3, 0, [0; 4]));
            assert!(all_buttons.iter().all(|&b| b == 0));
        }
        let mut extra_writes = 0_u32;
        hub.apply_polled_samples_with_writer(Some(neutral_npad), None, Some(kb_sample), |_| {
            extra_writes += 1;
            Ok::<(), ()>(())
        });
        assert_eq!(extra_writes, 0);

        // 2a. Active neutral KB -> keypress Err -> remote EOF + local NPad Ok must not leak key.
        let mut kb_hub = make_hub();
        kb_hub.apply_polled_samples_with_writer(None, None, Some(neutral_kb), |buf| {
            published = buf.to_vec();
            Ok::<(), ()>(())
        });
        let kb_neutral_snapshot = published.clone();
        kb_hub.apply_polled_samples_with_writer(None, None, Some(kb_sample), |_| Err::<(), ()>(()));
        assert_eq!(kb_hub.publisher.shm_write_errors(), 1);
        assert_eq!(kb_hub.publisher.last_keyboard, Some(neutral_kb));
        assert!(kb_hub.active_sources.remote_kb);
        assert_eq!(kb_hub.publisher.hid_mirror, kb_neutral_snapshot);

        kb_hub.apply_polled_samples_with_writer(Some(local_a), None, None, |buf| {
            published = buf.to_vec();
            Ok::<(), ()>(())
        });
        let (kb_tail, kb_count, kb_mod, kb_keys, all_kb_keys) =
            read_keyboard_lifo_snapshot(&published);
        assert_eq!((kb_tail, kb_count, kb_mod, kb_keys), (2, 3, 0, [0; 4]));
        assert!(all_kb_keys.iter().all(|&k| k == [0; 4]));
        for (entry, lifo) in [(0, 0), (hh_idx, 1)] {
            let (tail, count, buttons, sticks, _) =
                read_npad_lifo_snapshot(&published, entry, lifo);
            assert_eq!(
                (tail, count, buttons, sticks),
                (2, 3, viberden_hos::npad_button::A, [10_000, 0, 0, 0])
            );
        }
        assert!(!kb_hub.active_sources.remote_kb && kb_hub.active_sources.xinput);

        // 2b. Initial clean KB -> first keypress Err -> remote EOF + local NPad Ok stays initial.
        let mut fresh_kb_hub = make_hub();
        fresh_kb_hub
            .apply_polled_samples_with_writer(None, None, Some(kb_sample), |_| Err::<(), ()>(()));
        assert_eq!(fresh_kb_hub.publisher.shm_write_errors(), 1);
        assert_eq!(fresh_kb_hub.publisher.last_keyboard, None);
        assert!(!fresh_kb_hub.active_sources.remote_kb);
        fresh_kb_hub.apply_polled_samples_with_writer(Some(local_a), None, None, |buf| {
            published = buf.to_vec();
            Ok::<(), ()>(())
        });
        let (kb_tail, kb_count, kb_mod, kb_keys, all_kb_keys) =
            read_keyboard_lifo_snapshot(&published);
        assert_eq!((kb_tail, kb_count, kb_mod, kb_keys), (1, 2, 0, [0; 4]));
        assert!(all_kb_keys.iter().all(|&k| k == [0; 4]));
        for (entry, lifo) in [(0, 0), (hh_idx, 1)] {
            let (tail, count, buttons, sticks, _) =
                read_npad_lifo_snapshot(&published, entry, lifo);
            assert_eq!(
                (tail, count, buttons, sticks),
                (2, 3, viberden_hos::npad_button::A, [10_000, 0, 0, 0])
            );
        }

        // 3. Disconnect neutralization Err then Ok advances LIFO cleanly by exactly one slot.
        let mut disc_hub = make_hub();
        disc_hub.apply_polled_samples_with_writer(Some(local_a), None, None, |buf| {
            published = buf.to_vec();
            Ok::<(), ()>(())
        });
        let pressed_snapshot = published.clone();
        disc_hub.apply_polled_samples_with_writer(None, None, None, |_| Err::<(), ()>(()));
        assert!(disc_hub.active_sources.xinput);
        assert_eq!(disc_hub.publisher.last_published_npad, Some(local_a));
        assert_eq!(disc_hub.publisher.hid_mirror, pressed_snapshot);
        disc_hub.apply_polled_samples_with_writer(None, None, None, |buf| {
            published = buf.to_vec();
            Ok::<(), ()>(())
        });
        assert!(!disc_hub.active_sources.xinput);
        assert_eq!(disc_hub.publisher.last_published_npad, Some(neutral_npad));
        for (entry, lifo) in [(0, 0), (hh_idx, 1)] {
            let (tail, count, buttons, sticks, _) =
                read_npad_lifo_snapshot(&published, entry, lifo);
            assert_eq!((tail, count, buttons, sticks), (3, 4, 0, [0; 4]));
        }
    }

    #[test]
    fn frame_tcp_marks_session_log_non_benchmark_and_gates_benchmark_valid() {
        let tmp = RunTempDir::new("w20b_frame_tcp_non_benchmark");
        let log_on = tmp.0.join("stream_on.log");
        let log_off = tmp.0.join("stream_off.log");
        let args_with_stream = RunArgs {
            target: RunTarget::Nro(PathBuf::from("dummy.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(100).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: crate::args::RunLogArgs {
                log_file: Some(log_on.clone()),
                frame_tcp: Some("127.0.0.1:19876".parse().unwrap()),
                ..crate::args::RunLogArgs::default()
            },
        };
        let resolved = resolve_run_config(&args_with_stream, Ok(None)).unwrap();
        let clean_build = viberden_build_info::BuildIdentity {
            git_sha: "0123456789abcdef",
            git_dirty: false,
            rustc_version: "rustc 1.100.0",
            profile: "release",
            opt_level: "3",
            debug_assertions: false,
            binary_build_confirmed: true,
            observed_rustc_argv: None,
            ..*crate::replay::build_identity()
        };
        assert!(clean_build.is_benchmark_clean());
        let sel = viberden_policy::LogSelection::off();
        assert!(sel.benchmark_valid());

        let clean_report = viberden_hos::runner::RunReport {
            stop_reason: StopReason::ProcessExited,
            total_steps: 10,
            total_ticks: 100,
            svc_histogram: std::collections::BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: viberden_hos::ipc::ServiceGapReport::new(),
            gpu_counters: viberden_hos::runner::HeadlessGpuCounters::default(),
        };
        let clean_diag = super::CliGpuExecDiagnostics::new(false);
        let summary = super::RunArtifactSummary {
            selection: sel,
            report: &clean_report,
            gpu_exec_diag: &clean_diag,
            elapsed_s: 0.05,
            build_benchmark_clean: true,
        };

        // 1. With `--frame-tcp`: session log contains explicit non-benchmark marker and benchmark_valid=false.
        let log_arc = super::open_run_session_log(
            &args_with_stream,
            &resolved,
            sel,
            &clean_build,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: viberden_types::GuestArch::A64,
                meta: super::RunSessionMeta::default(),
                host_gpu: None,
            },
        )
        .unwrap();
        super::finish_run_session_artifacts(&args_with_stream, log_arc.as_ref(), &summary).unwrap();
        let on_txt = fs::read_to_string(&log_on).unwrap();
        assert!(
            on_txt.contains("frame_stream_active=true non_benchmark=true"),
            "log={on_txt}"
        );
        assert!(on_txt.contains("benchmark_valid=false"), "log={on_txt}");

        // 2. Without `--frame-tcp`: no non-benchmark stream marker and benchmark_valid=true.
        let args_no_stream = RunArgs {
            log: crate::args::RunLogArgs {
                log_file: Some(log_off.clone()),
                frame_tcp: None,
                ..crate::args::RunLogArgs::default()
            },
            ..args_with_stream
        };
        let log_arc_off = super::open_run_session_log(
            &args_no_stream,
            &resolved,
            sel,
            &clean_build,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: viberden_types::GuestArch::A64,
                meta: super::RunSessionMeta::default(),
                host_gpu: None,
            },
        )
        .unwrap();
        super::finish_run_session_artifacts(&args_no_stream, log_arc_off.as_ref(), &summary)
            .unwrap();
        let off_txt = fs::read_to_string(&log_off).unwrap();
        assert!(
            !off_txt.contains("frame_stream_active=true"),
            "log={off_txt}"
        );
        assert!(off_txt.contains("benchmark_valid=true"), "log={off_txt}");

        // 3. Control server live.benchmark_valid also reflects frame_tcp gate.
        let pipe_path = if cfg!(windows) {
            PathBuf::from(format!(
                r"\\.\pipe\viberden-w20b-stream-{}",
                std::process::id()
            ))
        } else {
            tmp.0.join("ctrl.sock")
        };
        let args_ctrl_stream = RunArgs {
            log: crate::args::RunLogArgs {
                control_pipe: Some(pipe_path),
                frame_tcp: Some("127.0.0.1:19876".parse().unwrap()),
                ..crate::args::RunLogArgs::default()
            },
            ..args_no_stream
        };
        let mut active = super::spawn_run_control_server(
            &args_ctrl_stream,
            &resolved,
            sel,
            &clean_build,
            false,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(!active.live.benchmark_valid.load(Ordering::Acquire));
        active.server.shutdown();
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test helper building a minimal CMIF frame over a producer memory view"
    )]
    fn dispatch_test_cmif(
        router: &mut viberden_hos::ipc::IpcRouter,
        kernel: &mut viberden_hos::svc::KernelState,
        caller: viberden_types::KernelObjectHandle,
        mem: &mut dyn viberden_memory_model::GuestMemoryAccess,
        tls_va: GuestVAddr,
        sess: viberden_types::KernelObjectHandle,
        cmd_id: u32,
        raw_in: &[u8],
        buf_a: Option<(u64, &[u8])>,
        buf_b: Option<(u64, u64)>,
    ) -> (Vec<u8>, Vec<u32>) {
        let mut frame = [0_u8; 256];
        let a_cnt = u32::from(buf_a.is_some());
        let b_cnt = u32::from(buf_b.is_some());
        if let Some((va, data)) = buf_a {
            mem.write_bytes(GuestVAddr::new(va), WriterId::HleService(0), data)
                .unwrap();
        }
        let raw_words = 4 + raw_in.len().div_ceil(4) + 4;
        frame[0..4].copy_from_slice(&(4_u32 | (a_cnt << 20) | (b_cnt << 24)).to_le_bytes());
        frame[4..8].copy_from_slice(&(raw_words as u32).to_le_bytes());
        let mut off = 8;
        for (va, sz) in buf_a
            .map(|(va, d)| (va, d.len() as u64))
            .into_iter()
            .chain(buf_b)
        {
            frame[off..off + 4].copy_from_slice(&(sz as u32).to_le_bytes());
            frame[off + 4..off + 8].copy_from_slice(&(va as u32).to_le_bytes());
            let flags =
                (((va >> 36) & 0xF) << 2) | (((sz >> 32) & 0xF) << 24) | (((va >> 32) & 0xF) << 28);
            frame[off + 8..off + 12].copy_from_slice(&(flags as u32).to_le_bytes());
            off += 12;
        }
        let raw_off = off + ((16 - (off % 16)) % 16);
        frame[raw_off..raw_off + 4].copy_from_slice(&0x4943_4653_u32.to_le_bytes()); // SFCI
        frame[raw_off + 8..raw_off + 12].copy_from_slice(&cmd_id.to_le_bytes());
        frame[raw_off + 16..raw_off + 16 + raw_in.len()].copy_from_slice(raw_in);
        mem.write_bytes(tls_va, WriterId::HleService(0), &frame)
            .unwrap();
        let pre = router.step1_precopy(tls_va, mem).unwrap();
        let prep = router.step2_dispatch(kernel, caller, sess, &pre);
        let _ = router.step3_writeback_or_rollback(kernel, tls_va, mem, &prep);
        let mut resp = [0_u8; 256];
        mem.read_bytes(tls_va, &mut resp).unwrap();
        let rw1 = u32::from_le_bytes(resp[4..8].try_into().unwrap());
        let mut roff = 8;
        let mut move_handles = Vec::new();
        if (rw1 >> 31) != 0 {
            let sh = u32::from_le_bytes(resp[roff..roff + 4].try_into().unwrap());
            let send_pid = (sh & 1) != 0;
            let copy_cnt = ((sh >> 1) & 0xF) as usize;
            let move_cnt = ((sh >> 5) & 0xF) as usize;
            roff += 4 + if send_pid { 8 } else { 0 } + copy_cnt * 4;
            for _ in 0..move_cnt {
                move_handles.push(u32::from_le_bytes(resp[roff..roff + 4].try_into().unwrap()));
                roff += 4;
            }
        }
        let sfco_off = roff + ((16 - (roff % 16)) % 16);
        (resp[sfco_off + 16..].to_vec(), move_handles)
    }

    #[test]
    fn service_diagnostics_summary_line_formats_real_service_set() {
        use viberden_hos::ipc::IpcBridge as _;
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x9C; 0x20],
            include_mod0: true,
        })
        .unwrap();
        run_with_single_host(TEST_DRAM_BYTES, |host| {
            let mut publisher = HostMappingPublisher::new(host.as_ref());
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )?;
            let mut mem = host.open_producer_view(WriterId::HleService(0)).unwrap();
            let tls_va = booted.plan.tls_va;
            let scratch_va = booted.plan.stack_base_va.get();
            let caller = booted.main_thread;
            let open_svc = |kernel: &mut viberden_hos::svc::KernelState,
                            router: &mut viberden_hos::ipc::IpcRouter,
                            name: &str| {
                let sess = kernel.create_ipc_session(name).unwrap();
                let _ = kernel.insert_ipc_handle(sess).unwrap();
                router.attach_port_session(sess, name).unwrap();
                sess
            };
            let resolve_move = |kernel: &viberden_hos::svc::KernelState, raw: u32| {
                match kernel.handle_table().resolve(raw).unwrap() {
                    viberden_hos::handle_table::ResolvedHandle::Object(h) => h,
                    other => panic!("expected object handle, got {other:?}"),
                }
            };

            // 1. bsd:u -> 1 offline Connect rejection + 5 infinite-timeout Select returns.
            let bsd = open_svc(&mut booted.kernel, &mut booted.ipc, "bsd:u");
            let mut sock_in = Vec::new();
            sock_in.extend_from_slice(&2_u32.to_le_bytes());
            sock_in.extend_from_slice(&1_u32.to_le_bytes());
            sock_in.extend_from_slice(&0_u32.to_le_bytes());
            let (sock_out, _) = dispatch_test_cmif(
                &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, bsd, 2, &sock_in,
                None, None,
            );
            let fd = i32::from_le_bytes(sock_out[..4].try_into().unwrap());
            let _ = dispatch_test_cmif(
                &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, bsd, 14,
                &fd.to_le_bytes(), None, None,
            );
            let mut sel_inf = vec![0_u8; 25];
            sel_inf[0..4].copy_from_slice(&1_i32.to_le_bytes());
            sel_inf[24] = 1;
            for _ in 0..5 {
                let _ = dispatch_test_cmif(
                    &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, bsd, 5,
                    &sel_inf, None, None,
                );
            }

            // 2. nifm:u -> 2 offline GetCurrentIpAddress rejections.
            let nifm = open_svc(&mut booted.kernel, &mut booted.ipc, "nifm:u");
            let (_, nifm_mv) = dispatch_test_cmif(
                &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, nifm, 5, &[], None,
                None,
            );
            let nifm_gen = resolve_move(&booted.kernel, nifm_mv[0]);
            for _ in 0..2 {
                let _ = dispatch_test_cmif(
                    &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, nifm_gen, 12,
                    &[], None, None,
                );
            }

            // 3. friend:u -> 3 offline INotificationService::Pop rejections.
            let friend = open_svc(&mut booted.kernel, &mut booted.ipc, "friend:u");
            let (_, fr_mv) = dispatch_test_cmif(
                &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, friend, 1,
                &[1_u8; 16], None, None,
            );
            let fr_notif = resolve_move(&booted.kernel, fr_mv[0]);
            for _ in 0..3 {
                let _ = dispatch_test_cmif(
                    &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, fr_notif, 2, &[],
                    None, None,
                );
            }

            // 4. audout:u -> 4 instant releases on AppendAudioOutBuffer.
            let audout = open_svc(&mut booted.kernel, &mut booted.ipc, "audout:u");
            let mut open_in = Vec::new();
            open_in.extend_from_slice(&48_000_u32.to_le_bytes());
            open_in.extend_from_slice(&2_u16.to_le_bytes());
            open_in.extend_from_slice(&0_u16.to_le_bytes());
            let (_, ao_mv) = dispatch_test_cmif(
                &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, audout, 1, &open_in,
                None, Some((scratch_va, 256)),
            );
            let ao_sess = resolve_move(&booted.kernel, ao_mv[0]);
            let _ = dispatch_test_cmif(
                &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, ao_sess, 1, &[],
                None, None,
            );
            let mut buf_desc = [0_u8; 40];
            buf_desc[0x18..0x20].copy_from_slice(&480_u64.to_le_bytes());
            for tag in 1_u64..=4 {
                let _ = dispatch_test_cmif(
                    &mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, ao_sess, 3,
                    &tag.to_le_bytes(), Some((scratch_va + 256, &buf_desc)), None,
                );
            }

            // 5. sfdnsres (1), nsd:u (2), ssl (3) offline rejections -> total 1+2+3+1+2+3 = 12.
            let dns = open_svc(&mut booted.kernel, &mut booted.ipc, "sfdnsres");
            let _ = dispatch_test_cmif(&mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, dns, 6, &[0_u8; 16], None, None);
            let nsd = open_svc(&mut booted.kernel, &mut booted.ipc, "nsd:u");
            for cmd in [30_u32, 42] {
                let _ = dispatch_test_cmif(&mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, nsd, cmd, &[], None, None);
            }
            let ssl = open_svc(&mut booted.kernel, &mut booted.ipc, "ssl");
            let (_, ctx_mv) = dispatch_test_cmif(&mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, ssl, 0, &[0_u8; 16], None, None);
            let ssl_ctx = resolve_move(&booted.kernel, ctx_mv[0]);
            let (_, conn_mv) = dispatch_test_cmif(&mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, ssl_ctx, 2, &[], None, None);
            let ssl_conn = resolve_move(&booted.kernel, conn_mv[0]);
            for cmd in [8_u32, 10, 11] {
                let _ = dispatch_test_cmif(&mut booted.ipc, &mut booted.kernel, caller, &mut mem, tls_va, ssl_conn, cmd, &[], None, None);
            }

            let snap = booted.service_set.diagnostics_snapshot();
            assert_eq!(
                super::format_service_diag_summary_line(&snap),
                "service_diag: offline_net_rejects=12 bsd_offline=1 nifm_offline=2 friend_offline=3 sfdnsres_offline=1 nsd_offline=2 ssl_offline=3 bsd_inf_timeout_returns=5 audout_instant_releases=0\n"
            );
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn run_nro_emits_service_diag_line_in_text_mode_only() {
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0], // ret
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x9D; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let tmp = RunTempDir::new("w21d_svc_diag");
        let nro_path = tmp.0.join("ret.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();

        let text_out = super::run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path.clone()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                cpu: Some(CpuBackend::Interp),
                max_steps: Some(NonZeroU64::new(16).unwrap()),
                argv: None,
                sd_dir: None,
                no_config: false,
                json: false,
                log: crate::args::RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap();
        assert!(
            text_out.text.contains(
                "service_diag: offline_net_rejects=0 bsd_offline=0 nifm_offline=0 friend_offline=0 sfdnsres_offline=0 nsd_offline=0 ssl_offline=0 bsd_inf_timeout_returns=0 audout_instant_releases=0\n"
            ),
            "text={}",
            text_out.text
        );

        let json_out = super::run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                cpu: Some(CpuBackend::Interp),
                max_steps: Some(NonZeroU64::new(16).unwrap()),
                argv: None,
                sd_dir: None,
                no_config: false,
                json: true,
                log: crate::args::RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap();
        assert!(
            !json_out.text.contains("service_diag:"),
            "json={}",
            json_out.text
        );
    }

    fn read_hid_entry_style_and_latest_state(
        buf: &[u8],
        entry_idx: usize,
        lifo_idx: usize,
    ) -> (u32, u64, u32) {
        use viberden_hos::services::{
            HID_LIFO_TOTAL_BUFFER_COUNT, HID_NPAD_ATOMIC_STORAGE_SIZE, HID_NPAD_ENTRY_STRIDE,
            HID_NPAD_FIRST_LIFO_OFFSET, HID_NPAD_GENERIC_LIFO_SIZE, HID_NPAD_SHM_OFFSET,
        };
        let base = HID_NPAD_SHM_OFFSET + entry_idx * HID_NPAD_ENTRY_STRIDE;
        let style = u32::from_le_bytes(buf[base..base + 4].try_into().unwrap());
        let lifo_base = base + HID_NPAD_FIRST_LIFO_OFFSET + lifo_idx * HID_NPAD_GENERIC_LIFO_SIZE;
        let tail = i64::from_le_bytes(buf[lifo_base + 0x10..lifo_base + 0x18].try_into().unwrap());
        let slot = usize::try_from(tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap();
        let sbase = lifo_base + 0x20 + slot * HID_NPAD_ATOMIC_STORAGE_SIZE;
        let buttons = u64::from_le_bytes(buf[sbase + 0x10..sbase + 0x18].try_into().unwrap());
        let attr = u32::from_le_bytes(buf[sbase + 0x28..sbase + 0x2C].try_into().unwrap());
        (style, buttons, attr)
    }

    fn send_hid_ipc_cmd(
        host: &super::CliHostMemory,
        booted: &mut super::BootedGuest,
        hid_obj: viberden_types::KernelObjectHandle,
        cmd_id: u32,
        raw_in: &[u8],
        x_buf: Option<&[u8]>,
    ) -> viberden_hos::ResultCode {
        use viberden_hos::ipc::IpcBridge;
        use viberden_hos::ipc::wire::{
            BufferCFlags, BufferDescriptorX, CMIF_ALIGNMENT_WORDS, CMIF_IN_MAGIC, CommandHeader,
            CommandType, IPC_BUFFER_SIZE,
        };

        let mut hle_mem = host.open_producer_view(WriterId::HleService(0)).unwrap();
        let mut words = vec![0_u32, 0_u32, 1, 0, 0];
        let x_count = if let Some(bytes) = x_buf {
            let x_va = booted.plan.stack_base_va.get();
            hle_mem
                .write_bytes(GuestVAddr::new(x_va), WriterId::HleService(0), bytes)
                .unwrap();
            let desc = BufferDescriptorX {
                counter: 0,
                size: u16::try_from(bytes.len()).unwrap(),
                address: x_va,
            };
            words.extend_from_slice(&desc.encode());
            1_u8
        } else {
            0_u8
        };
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
        let [w0, w1] = (CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: x_count,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: true,
        })
        .encode();
        words[0] = w0;
        words[1] = w1;
        let mut frame = [0_u8; IPC_BUFFER_SIZE];
        for (i, &w) in words.iter().enumerate() {
            frame[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let tls_va = booted.plan.tls_va;
        hle_mem
            .write_bytes(tls_va, WriterId::HleService(0), &frame)
            .unwrap();
        let rc = booted.ipc.execute_sync_request(
            &mut booted.kernel,
            booted.main_thread,
            tls_va,
            hid_obj,
            &mut hle_mem,
        );
        assert_eq!(rc, viberden_hos::ResultCode::SUCCESS);
        let mut resp = [0_u8; IPC_BUFFER_SIZE];
        hle_mem.read_bytes(tls_va, &mut resp).unwrap();
        viberden_hos::ResultCode::from_raw(u32::from_le_bytes(resp[24..28].try_into().unwrap()))
    }

    fn make_offline_live_hub() -> super::LiveInputHub {
        super::LiveInputHub {
            gamepad: crate::gamepad::GamepadSelection::Off,
            layout: crate::gamepad::GamepadLayout::Nintendo,
            xinput: None,
            frame_client: None,
            present_pipeline: None,
            decode_scratch: crate::frame_stream::FrameDecodeScratch::default(),
            publisher: super::HidShmPublisher::new(),
            active_sources: super::ActiveHidSources::default(),
            control_state: None,
            active_control_hold: None,
            device_poll: super::DevicePoll::default(),
            control_hold_needs_release: false,
            frame_decode_errors: 0,
            present_pass_errors: 0,
            last_present_pass_error: None,
            disconnect_logged: false,
        }
    }

    #[test]
    fn hid_shm_publisher_ipc_fullkey_handheld_switch_and_deactivate() {
        use viberden_hos::ipc::IpcBridge as _;
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x9E; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        let mut publisher = HostMappingPublisher::new(host.as_ref());
        let mut booted = boot_nro_guest(
            &nro_bytes,
            Platform::Switch1,
            DramLayout::Gb4,
            TEST_DRAM_BYTES,
            None,
            Box::new(MemorySdFs::new()),
            &mut publisher,
        )
        .unwrap();
        let hid_obj = booted.kernel.create_ipc_session("hid").unwrap();
        booted.ipc.attach_port_session(hid_obj, "hid").unwrap();
        let hid_state = booted.service_set.hid_state();
        let mut hub = make_offline_live_hub();
        let hh = viberden_hos::services::HID_NPAD_HANDHELD_ENTRY_IDX;
        let conn = viberden_hos::services::hid::HID_NPAD_ATTR_CONNECTED_WIRED;
        let a_btn = viberden_hos::npad_button::A;
        let a_sample = viberden_hos::HidInputSample {
            buttons: a_btn,
            ..viberden_hos::HidInputSample::default()
        };
        let mut shm = vec![0_u8; viberden_hos::services::HID_SHARED_MEMORY_SIZE];

        // 1. Fullkey-only (`100` mask=1, `102` [0], `103`) + remote VRIN A pressed.
        for (cmd, raw, x) in [
            (100_u32, &1_u32.to_le_bytes()[..], None),
            (102, &[0_u8; 8][..], Some(&0_u32.to_le_bytes()[..])),
            (103, &[0_u8; 8][..], None),
        ] {
            assert_eq!(
                send_hid_ipc_cmd(&host, &mut booted, hid_obj, cmd, raw, x),
                viberden_hos::ResultCode::SUCCESS
            );
        }
        hub.apply_polled_samples_with_state_and_writer(
            Some(hid_state.as_ref()),
            None,
            Some(a_sample),
            None,
            |buf| {
                shm = buf.to_vec();
                Ok::<(), ()>(())
            },
        );
        assert_eq!(
            read_hid_entry_style_and_latest_state(&shm, 0, 0),
            (1, a_btn, conn)
        );
        assert_eq!(
            read_hid_entry_style_and_latest_state(&shm, hh, 1),
            (0, 0, 0)
        );

        // 2. Switch to Handheld-only while A is held (no new VRIN sample -> same Some(a_sample)).
        assert_eq!(
            send_hid_ipc_cmd(&host, &mut booted, hid_obj, 100, &2_u32.to_le_bytes(), None),
            viberden_hos::ResultCode::SUCCESS
        );
        assert_eq!(
            send_hid_ipc_cmd(
                &host,
                &mut booted,
                hid_obj,
                102,
                &[0_u8; 8],
                Some(&0x20_u32.to_le_bytes())
            ),
            viberden_hos::ResultCode::SUCCESS
        );
        hub.apply_polled_samples_with_state_and_writer(
            Some(hid_state.as_ref()),
            None,
            Some(a_sample),
            None,
            |buf| {
                shm = buf.to_vec();
                Ok::<(), ()>(())
            },
        );
        assert_eq!(read_hid_entry_style_and_latest_state(&shm, 0, 0), (0, 0, 0));
        // Wave 28A1 Handheld attributes include IS_CONNECTED|IS_WIRED plus left/right Joy-Con wired bits (0x3F).
        assert_eq!(
            read_hid_entry_style_and_latest_state(&shm, hh, 1),
            (2, a_btn, 0x3F)
        );

        // 3. Deactivate (`104`) while A held -> release A while deactivated -> reactivate (`109`).
        assert_eq!(
            send_hid_ipc_cmd(&host, &mut booted, hid_obj, 104, &[0_u8; 8], None),
            viberden_hos::ResultCode::SUCCESS
        );
        hub.apply_polled_samples_with_state_and_writer(
            Some(hid_state.as_ref()),
            None,
            Some(a_sample),
            None,
            |buf| {
                shm = buf.to_vec();
                Ok::<(), ()>(())
            },
        );
        assert_eq!(
            read_hid_entry_style_and_latest_state(&shm, hh, 1),
            (0, 0, 0)
        );
        let mut writes_while_off = 0_u32;
        hub.apply_polled_samples_with_state_and_writer(
            Some(hid_state.as_ref()),
            None,
            Some(viberden_hos::HidInputSample::default()),
            None,
            |_| {
                writes_while_off += 1;
                Ok::<(), ()>(())
            },
        );
        assert_eq!(writes_while_off, 0);
        let mut rev3 = [0_u8; 16];
        rev3[0..4].copy_from_slice(&3_u32.to_le_bytes());
        assert_eq!(
            send_hid_ipc_cmd(&host, &mut booted, hid_obj, 109, &rev3, None),
            viberden_hos::ResultCode::SUCCESS
        );
        hub.apply_polled_samples_with_state_and_writer(
            Some(hid_state.as_ref()),
            None,
            Some(viberden_hos::HidInputSample::default()),
            None,
            |buf| {
                shm = buf.to_vec();
                Ok::<(), ()>(())
            },
        );
        assert_eq!(
            read_hid_entry_style_and_latest_state(&shm, hh, 1),
            (2, 0, 0x3F)
        );
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn hid_shm_publisher_no_live_input_invalid_102_and_write_error_retry() {
        use viberden_hos::ipc::IpcBridge as _;
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x9F; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        let mut publisher = HostMappingPublisher::new(host.as_ref());
        let mut booted = boot_nro_guest(
            &nro_bytes,
            Platform::Switch1,
            DramLayout::Gb4,
            TEST_DRAM_BYTES,
            None,
            Box::new(MemorySdFs::new()),
            &mut publisher,
        )
        .unwrap();
        let hid_obj = booted.kernel.create_ipc_session("hid").unwrap();
        booted.ipc.attach_port_session(hid_obj, "hid").unwrap();
        let hid_state = booted.service_set.hid_state();
        let mut standalone = super::HidShmPublisher::new();
        let hh = viberden_hos::services::HID_NPAD_HANDHELD_ENTRY_IDX;
        let conn = viberden_hos::services::hid::HID_NPAD_ATTR_CONNECTED_WIRED;

        // 1. No-TCP / --gamepad off: standalone sync_config reflects Fullkey-only in physical SHM.
        assert_eq!(
            send_hid_ipc_cmd(&host, &mut booted, hid_obj, 100, &1_u32.to_le_bytes(), None),
            viberden_hos::ResultCode::SUCCESS
        );
        assert_eq!(
            send_hid_ipc_cmd(
                &host,
                &mut booted,
                hid_obj,
                102,
                &[0_u8; 8],
                Some(&0_u32.to_le_bytes())
            ),
            viberden_hos::ResultCode::SUCCESS
        );
        assert!(
            standalone
                .sync_config(host.as_ref(), booted.hid_shmem_paddr, hid_state.as_ref())
                .unwrap()
        );
        let mut readback = vec![0_u8; viberden_hos::services::HID_SHARED_MEMORY_SIZE];
        host.read_physical_bytes(booted.hid_shmem_paddr, &mut readback)
            .unwrap();
        assert_eq!(
            read_hid_entry_style_and_latest_state(&readback, 0, 0),
            (1, 0, conn)
        );
        assert_eq!(
            read_hid_entry_style_and_latest_state(&readback, hh, 1),
            (0, 0, 0)
        );
        assert_eq!(standalone.applied_generation(), hid_state.generation());

        // 2. Invalid 102 preserves config, generation, and SHM without writing.
        let gen_before = hid_state.generation();
        assert_eq!(
            send_hid_ipc_cmd(
                &host,
                &mut booted,
                hid_obj,
                102,
                &[0_u8; 8],
                Some(&99_u32.to_le_bytes())
            ),
            viberden_hos::services::HID_INVALID_NPAD_ID
        );
        assert_eq!(hid_state.generation(), gen_before);
        let mut invalid_writes = 0_u32;
        assert_eq!(
            standalone.sync_config_with_writer(hid_state.as_ref(), |_| -> Result<(), ()> {
                invalid_writes += 1;
                Ok(())
            }),
            Ok(false)
        );
        assert_eq!(invalid_writes, 0);

        // 3. Failed write_shm preserves hid_mirror + applied_cfg, increments shm_write_errors, and retries cleanly.
        assert_eq!(
            send_hid_ipc_cmd(&host, &mut booted, hid_obj, 100, &2_u32.to_le_bytes(), None),
            viberden_hos::ResultCode::SUCCESS
        );
        assert_eq!(
            send_hid_ipc_cmd(
                &host,
                &mut booted,
                hid_obj,
                102,
                &[0_u8; 8],
                Some(&0x20_u32.to_le_bytes())
            ),
            viberden_hos::ResultCode::SUCCESS
        );
        let mirror_before = standalone.hid_mirror.clone();
        let cfg_before = standalone.applied_cfg;
        assert_eq!(
            standalone.sync_config_with_writer(hid_state.as_ref(), |_| Err::<(), ()>(())),
            Err(())
        );
        assert_eq!(standalone.shm_write_errors(), 1);
        assert_eq!(standalone.applied_cfg, cfg_before);
        assert_eq!(standalone.hid_mirror, mirror_before);

        assert!(
            standalone
                .sync_config(host.as_ref(), booted.hid_shmem_paddr, hid_state.as_ref())
                .unwrap()
        );
        assert_eq!(standalone.applied_generation(), hid_state.generation());
        host.read_physical_bytes(booted.hid_shmem_paddr, &mut readback)
            .unwrap();
        assert_eq!(
            read_hid_entry_style_and_latest_state(&readback, 0, 0),
            (0, 0, 0)
        );
        assert_eq!(
            read_hid_entry_style_and_latest_state(&readback, hh, 1),
            (2, 0, 0x3F)
        );
        teardown_host_memory(&host).unwrap();
    }

    fn build_single_cpu_machine_with_dirty_hid<'a>(
        host: &'a super::CliHostMemory,
        nro_bytes: &[u8],
    ) -> (
        super::GuestMachine<
            InterpA64,
            super::HostRunnerEnv<'a>,
            HostMappingPublisher<'a>,
            viberden_hos::IpcRouter,
        >,
        std::sync::Arc<viberden_hos::HidSharedState>,
        viberden_types::GuestPAddr,
    ) {
        use std::cell::RefCell;
        use std::rc::Rc;
        use viberden_hos::ipc::IpcBridge as _;

        let mut pub_gm = HostMappingPublisher::new(host);
        let mut booted = boot_nro_guest(
            nro_bytes,
            Platform::Switch1,
            DramLayout::Gb4,
            TEST_DRAM_BYTES,
            None,
            Box::new(MemorySdFs::new()),
            &mut pub_gm,
        )
        .unwrap();
        let hid_obj = booted.kernel.create_ipc_session("hid").unwrap();
        booted.ipc.attach_port_session(hid_obj, "hid").unwrap();
        let hid_state = booted.service_set.hid_state();
        let hid_paddr = booted.hid_shmem_paddr;
        assert_eq!(
            send_hid_ipc_cmd(host, &mut booted, hid_obj, 100, &1_u32.to_le_bytes(), None),
            viberden_hos::ResultCode::SUCCESS
        );
        assert_eq!(
            send_hid_ipc_cmd(
                host,
                &mut booted,
                hid_obj,
                102,
                &[0_u8; 8],
                Some(&0_u32.to_le_bytes())
            ),
            viberden_hos::ResultCode::SUCCESS
        );
        let facts = booted.kernel.platform();
        let wle = Rc::new(RefCell::new(None));
        let env = super::HostRunnerEnv::new(host, facts.cntfrq_hz, wle).unwrap();
        let machine = super::GuestMachine::new(
            InterpA64::new(),
            env,
            pub_gm,
            booted.kernel,
            booted.ipc,
            booted.main_thread,
            booted.plan.initial_context,
            booted.plan.tls_va,
            super::RunnerConfig::default(),
        )
        .unwrap();
        (machine, hid_state, hid_paddr)
    }

    fn dummy_live_input_hub() -> super::LiveInputHub {
        super::LiveInputHub {
            gamepad: crate::gamepad::GamepadSelection::Off,
            layout: crate::gamepad::GamepadLayout::Nintendo,
            xinput: None,
            frame_client: None,
            present_pipeline: None,
            decode_scratch: crate::frame_stream::FrameDecodeScratch::default(),
            publisher: super::HidShmPublisher::new(),
            active_sources: super::ActiveHidSources::default(),
            control_state: None,
            active_control_hold: None,
            device_poll: super::DevicePoll::default(),
            control_hold_needs_release: false,
            frame_decode_errors: 0,
            present_pass_errors: 0,
            last_present_pass_error: None,
            disconnect_logged: false,
        }
    }

    #[test]
    fn single_cpu_observer_halts_and_propagates_err_on_hid_shm_write_failure() {
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD503_201F, 0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xA1; 0x20],
            include_mod0: true,
        })
        .unwrap();

        // Case 1: standalone first-write failure -> production helper returns Err, 0 steps executed.
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        {
            let (mut machine, hid_state, _) =
                build_single_cpu_machine_with_dirty_hid(&host, &nro_bytes);
            let mut observed_steps = 0_u64;
            let mut progress_calls = 0_u32;
            let err = super::run_single_cpu_with_hid_sync(
                &mut machine,
                16,
                hid_state.as_ref(),
                None,
                |_| panic!("standalone path must not invoke on_live_hub"),
                |_| Err("injected single-cpu SHM fault"),
                |progress| {
                    progress_calls += 1;
                    observed_steps = progress.total_steps;
                    false
                },
            )
            .unwrap_err();
            assert_eq!(progress_calls, 0);
            assert_eq!(observed_steps, 0);
            assert!(
                err.contains("failed to publish HID shared memory"),
                "err={err}"
            );
            assert!(err.contains("injected single-cpu SHM fault"), "err={err}");
        }
        teardown_host_memory(&host).unwrap();

        // Case 2: standalone happy path -> Ok(report) with total_steps > 0 and Fullkey-only SHM.
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        {
            let (mut machine, hid_state, hid_paddr) =
                build_single_cpu_machine_with_dirty_hid(&host, &nro_bytes);
            let mut progress_calls = 0_u32;
            let report = super::run_single_cpu_with_hid_sync(
                &mut machine,
                16,
                hid_state.as_ref(),
                None,
                |_| panic!("standalone path must not invoke on_live_hub"),
                |buf| host.write_physical_bytes(hid_paddr, buf, WriterId::HleService(0)),
                |_| {
                    progress_calls += 1;
                    false
                },
            )
            .unwrap();
            assert!(report.total_steps > 0);
            assert!(progress_calls > 0);
            let mut rb = vec![0_u8; viberden_hos::services::HID_SHARED_MEMORY_SIZE];
            host.read_physical_bytes(hid_paddr, &mut rb).unwrap();
            let hh = viberden_hos::services::HID_NPAD_HANDHELD_ENTRY_IDX;
            assert_eq!(read_hid_entry_style_and_latest_state(&rb, hh, 1), (0, 0, 0));
        }
        teardown_host_memory(&host).unwrap();

        // Case 3: poisoned live_input mutex -> production helper halts & returns Err, 0 steps.
        let poisoned = std::sync::Arc::new(std::sync::Mutex::new(dummy_live_input_hub()));
        let poison_clone = std::sync::Arc::clone(&poisoned);
        let _ = std::thread::spawn(move || {
            let _guard = poison_clone.lock().unwrap();
            panic!("intentional poison for single_cpu_observer test");
        })
        .join();
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        {
            let (mut machine, hid_state, _) =
                build_single_cpu_machine_with_dirty_hid(&host, &nro_bytes);
            let mut observed_steps = 0_u64;
            let mut progress_calls = 0_u32;
            let err = super::run_single_cpu_with_hid_sync(
                &mut machine,
                16,
                hid_state.as_ref(),
                Some(&poisoned),
                |_| panic!("poisoned lock must not invoke on_live_hub"),
                |_| Ok::<(), &str>(()),
                |progress| {
                    progress_calls += 1;
                    observed_steps = progress.total_steps;
                    false
                },
            )
            .unwrap_err();
            assert_eq!(progress_calls, 0);
            assert_eq!(observed_steps, 0);
            assert!(err.contains("live input hub mutex poisoned"), "err={err}");
        }
        teardown_host_memory(&host).unwrap();

        // Case 4: healthy live_input mutex -> invokes on_live_hub and runs normally.
        let healthy = std::sync::Arc::new(std::sync::Mutex::new(dummy_live_input_hub()));
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        {
            let (mut machine, hid_state, _) =
                build_single_cpu_machine_with_dirty_hid(&host, &nro_bytes);
            let mut live_calls = 0_u32;
            let report = super::run_single_cpu_with_hid_sync(
                &mut machine,
                16,
                hid_state.as_ref(),
                Some(&healthy),
                |_| {
                    live_calls += 1;
                },
                |_| -> Result<(), &str> {
                    panic!("live_input path must not invoke standalone writer")
                },
                |_| false,
            )
            .unwrap();
            assert!(live_calls > 0);
            assert!(report.total_steps > 0);
        }
        teardown_host_memory(&host).unwrap();
    }

    fn build_verify_session_with_dirty_hid<'h>(
        host_a: &'h super::CliHostMemory,
        host_b: &'h super::CliHostMemory,
        raw_nro: &[u8],
    ) -> (
        super::VerifySession<'h, InterpA64, InterpA64>,
        std::sync::Arc<viberden_hos::HidSharedState>,
        viberden_types::GuestPAddr,
    ) {
        use std::collections::BTreeMap;
        use viberden_cpu_oracle::ComparePolicy;
        use viberden_hos::ipc::IpcBridge as _;
        use viberden_hos::runner::{DEFAULT_QUANTUM_TICKS, PendingSvcWriteback, ThreadExecState};
        use viberden_hos::svc_abi::TlsSlotAllocator;

        let mut publisher = super::MirroringPublisher::new(host_a, host_b);
        let mut booted = boot_nro_guest(
            raw_nro,
            Platform::Switch1,
            DramLayout::Gb4,
            TEST_DRAM_BYTES,
            None,
            Box::new(MemorySdFs::new()),
            &mut publisher,
        )
        .unwrap();
        let hid_obj = booted.kernel.create_ipc_session("hid").unwrap();
        booted.ipc.attach_port_session(hid_obj, "hid").unwrap();
        let hid_state = booted.service_set.hid_state();
        let hid_paddr = booted.hid_shmem_paddr;
        assert_eq!(
            send_hid_ipc_cmd(
                host_a,
                &mut booted,
                hid_obj,
                100,
                &1_u32.to_le_bytes(),
                None
            ),
            viberden_hos::ResultCode::SUCCESS
        );
        assert_eq!(
            send_hid_ipc_cmd(
                host_a,
                &mut booted,
                hid_obj,
                102,
                &[0_u8; 8],
                Some(&0_u32.to_le_bytes())
            ),
            viberden_hos::ResultCode::SUCCESS
        );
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
            ref_core: InterpA64::new(),
            cand_core: InterpA64::new(),
            cpu_a,
            cpu_b,
            hle_a,
            hle_b,
            threads,
            active_thread: None,
            next_core_cursor: 0,
            tls_allocator: TlsSlotAllocator::with_initial_page(booted.plan.tls_va, 1),
            clock: viberden_hos::runner::StepClock::default(),
            clock_config: viberden_hos::RunnerConfig::default(),
            icache_scratch_a: Vec::new(),
            icache_scratch_b: Vec::new(),
            policy: ComparePolicy::x64_verify(),
        };
        (session, hid_state, hid_paddr)
    }

    #[test]
    fn verify_base_observer_halts_and_propagates_err_on_host_a_and_host_b_hid_shm_failure() {
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD503_201F, 0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xA2; 0x20],
            include_mod0: true,
        })
        .unwrap();

        // Case 1: host_a succeeds, host_b fails -> production helper returns Err, 0 steps executed.
        let (host_a, host_b) = (
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
        );
        {
            let (mut session, hid_state, hid_paddr) =
                build_verify_session_with_dirty_hid(&host_a, &host_b, &nro_bytes);
            let mut host_a_writes = 0_u32;
            let mut observed_steps = 0_u64;
            let mut progress_calls = 0_u32;
            let err = super::run_verify_with_hid_sync(
                &mut session,
                16,
                hid_state.as_ref(),
                |buf| {
                    host_a_writes += 1;
                    host_a
                        .write_physical_bytes(hid_paddr, buf, WriterId::HleService(0))
                        .map_err(|e| e.to_string())
                },
                |_| Err(String::from("injected host_b fault")),
                |progress| {
                    progress_calls += 1;
                    observed_steps = progress.total_steps;
                    false
                },
            )
            .unwrap_err();
            assert_eq!(host_a_writes, 1);
            assert_eq!(progress_calls, 0);
            assert_eq!(observed_steps, 0);
            assert!(
                err.contains(
                    "failed to publish HID shared memory to verify host_b after host_a write succeeded"
                ),
                "err={err}"
            );
        }
        teardown_host_memory(&host_a).unwrap();
        teardown_host_memory(&host_b).unwrap();

        // Case 2: host_a fails -> host_b not called, production helper returns Err, 0 steps.
        {
            let (host_a, host_b) = (
                create_host_memory(TEST_DRAM_BYTES).unwrap(),
                create_host_memory(TEST_DRAM_BYTES).unwrap(),
            );
            {
                let (mut session, hid_state, _) =
                    build_verify_session_with_dirty_hid(&host_a, &host_b, &nro_bytes);
                let mut host_b_called = false;
                let mut observed_steps = 0_u64;
                let mut progress_calls = 0_u32;
                let err = super::run_verify_with_hid_sync(
                    &mut session,
                    16,
                    hid_state.as_ref(),
                    |_| Err("injected host_a fault"),
                    |_| {
                        host_b_called = true;
                        Ok(())
                    },
                    |progress| {
                        progress_calls += 1;
                        observed_steps = progress.total_steps;
                        false
                    },
                )
                .unwrap_err();
                assert!(!host_b_called);
                assert_eq!(progress_calls, 0);
                assert_eq!(observed_steps, 0);
                assert!(
                    err.contains("failed to publish HID shared memory to verify host_a"),
                    "err={err}"
                );
            }
            teardown_host_memory(&host_a).unwrap();
            teardown_host_memory(&host_b).unwrap();
        }

        // Case 3: happy path -> production helper returns Ok(Matched), both hosts see Fullkey-only.
        {
            let (host_a, host_b) = (
                create_host_memory(TEST_DRAM_BYTES).unwrap(),
                create_host_memory(TEST_DRAM_BYTES).unwrap(),
            );
            {
                let (mut session, hid_state, hid_paddr) =
                    build_verify_session_with_dirty_hid(&host_a, &host_b, &nro_bytes);
                let mut progress_calls = 0_u32;
                let outcome = super::run_verify_with_hid_sync(
                    &mut session,
                    16,
                    hid_state.as_ref(),
                    |buf| host_a.write_physical_bytes(hid_paddr, buf, WriterId::HleService(0)),
                    |buf| host_b.write_physical_bytes(hid_paddr, buf, WriterId::HleService(0)),
                    |_| {
                        progress_calls += 1;
                        false
                    },
                )
                .unwrap();
                let super::VerifyOutcome::Matched(rep) = outcome else {
                    panic!("expected matched verify outcome");
                };
                assert!(rep.total_steps > 0);
                assert!(progress_calls > 0);
                let mut rb_a = vec![0_u8; viberden_hos::services::HID_SHARED_MEMORY_SIZE];
                let mut rb_b = vec![0_u8; viberden_hos::services::HID_SHARED_MEMORY_SIZE];
                host_a.read_physical_bytes(hid_paddr, &mut rb_a).unwrap();
                host_b.read_physical_bytes(hid_paddr, &mut rb_b).unwrap();
                assert_eq!(rb_a, rb_b);
                let hh = viberden_hos::services::HID_NPAD_HANDHELD_ENTRY_IDX;
                assert_eq!(
                    read_hid_entry_style_and_latest_state(&rb_a, hh, 1),
                    (0, 0, 0)
                );
            }
            teardown_host_memory(&host_a).unwrap();
            teardown_host_memory(&host_b).unwrap();
        }
    }

    fn open_test_live_recorder(
        out_trace: PathBuf,
    ) -> (
        crate::args::RecordArgs,
        super::ResolvedRunConfig,
        super::SharedLiveTraceRecorder,
    ) {
        let rec_args = crate::args::RecordArgs {
            out_trace,
            from_frame: NonZeroU64::new(1).unwrap(),
        };
        let run_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("dummy.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(16).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: crate::args::RunLogArgs {
                record_trace: Some(rec_args.clone()),
                ..crate::args::RunLogArgs::default()
            },
        };
        let resolved = resolve_run_config(&run_args, Ok(None)).unwrap();
        let recorder =
            super::open_live_trace_recorder(&run_args, &resolved, crate::replay::build_identity())
                .unwrap()
                .unwrap();
        (rec_args, resolved, recorder)
    }

    #[test]
    fn live_vrtrace_capture_decodes_replays_and_round_trips_with_identical_hashes() {
        let (ret_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xA7; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let tmp = RunTempDir::new("w22_live_vrtrace_rt");
        let (captured_path, re_path, out_dir) = (
            tmp.0.join("captured.vrtrace"),
            tmp.0.join("re.vrtrace"),
            tmp.0.join("replay_out"),
        );

        let mut linear1_bgra = Vec::with_capacity(32);
        let mut expected1_rgba = Vec::with_capacity(32);
        for y in 0_u8..2 {
            for x in 0_u8..4 {
                let (r, g, b, a) = (x * 40 + 10, y * 100 + 20, x * 20 + 5, 0xFF);
                linear1_bgra.extend_from_slice(&[b, g, r, a]);
                expected1_rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        let mut linear2_rgba = Vec::with_capacity(32);
        for y in 0_u8..2 {
            for x in 0_u8..4 {
                linear2_rgba.extend_from_slice(&[y * 120 + 3, x * 50 + 7, 0xCC, 0xEE]);
            }
        }
        let mut expected2_flipv = Vec::with_capacity(32);
        expected2_flipv.extend_from_slice(&linear2_rgba[16..32]);
        expected2_flipv.extend_from_slice(&linear2_rgba[0..16]);

        let (rec_args, resolved, recorder) = open_test_live_recorder(captured_path.clone());

        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        let mut publisher = HostMappingPublisher::new(host.as_ref());
        let mut booted = boot_nro_guest(
            &ret_nro,
            Platform::Switch1,
            DramLayout::Gb4,
            TEST_DRAM_BYTES,
            None,
            Box::new(MemorySdFs::new()),
            &mut publisher,
        )
        .unwrap()
        .into_process();
        let (handle1, handle2, _) = test_setup_swizzled_nvmap_surfaces(
            host.as_ref(),
            &mut booted,
            &mut publisher,
            &linear1_bgra,
            &linear2_rgba,
        );
        let gpu_diag = super::attach_maxwell_gpu_backend_with_options(
            &booted.nvdrv_state,
            vec![std::sync::Arc::clone(&host)],
            &resolved.policies,
            false,
            None,
            viberden_session::ResolutionScale::Native,
            None,
            None,
            None,
            Some(std::sync::Arc::clone(&recorder)),
        )
        .unwrap();
        super::install_vi_present_hook(
            &booted.vi_state,
            &booted.nvdrv_state,
            &host,
            &gpu_diag,
            &super::SingleCpuRuntimeOptions {
                vk_validation: false,
                gpu_adapter: None,
                resolution_scale: viberden_session::ResolutionScale::Native,
                pipeline_cache_path: None,
                failed_shader_dump_dir: None,
                control: None,
                session_log: None,
                selection: viberden_policy::LogSelection::off(),
                run_started: std::time::Instant::now(),
                live_input: None,
                trace_recorder: Some(std::sync::Arc::clone(&recorder)),
            },
        );

        let binder_id = {
            let mut g = booted.vi_state.lock().unwrap();
            let d = g.open_display("Default").unwrap();
            g.create_stray_layer(d).unwrap().1
        };
        test_prealloc_and_queue_4x2(
            &booted.vi_state,
            binder_id,
            crate::frame_stream::PIXEL_FORMAT_BGRA8888,
            handle1,
            0,
        );
        test_prealloc_and_queue_4x2(
            &booted.vi_state,
            binder_id,
            crate::frame_stream::PIXEL_FORMAT_RGBA8888,
            handle2,
            crate::frame_stream::TRANSFORM_FLIP_V,
        );
        drop(booted);
        teardown_host_memory(&host).unwrap();

        super::finish_and_publish_live_trace(Some(&rec_args), Some(recorder)).unwrap();
        assert!(captured_path.is_file());
        let cap_doc = viberden_gpu_core::decode_trace(
            &fs::read(&captured_path).unwrap(),
            &viberden_gpu_core::VrTraceLimits::default(),
        )
        .unwrap();
        assert!(
            !cap_doc.metadata().effective_policies.is_empty()
                && cap_doc.metadata().effective_policies.contains('='),
            "policies={}",
            cap_doc.metadata().effective_policies
        );

        // Decode + replay + round-trip (`--record re.vrtrace --record-from 2`).
        let replay_report = crate::replay::run_replay(
            &crate::args::ReplayArgs {
                input: crate::args::TraceInput::File(captured_path),
                out_dir: out_dir.clone(),
                frame_limit: None,
                validation: false,
                record: Some(crate::args::RecordArgs {
                    out_trace: re_path.clone(),
                    from_frame: NonZeroU64::new(2).unwrap(),
                }),
                gpu: None,
                resolution_scale: viberden_session::ResolutionScale::Native,
            },
            Ok(None),
        )
        .unwrap();
        assert!(
            replay_report.contains("round_trip: status=ok from_frame=2 compared=1"),
            "report={replay_report}"
        );
        assert!(re_path.is_file());
        let h1 = viberden_gpu_core::Xxh3Hash128::of(&expected1_rgba);
        let h2 = viberden_gpu_core::Xxh3Hash128::of(&expected2_flipv);
        let hashes = fs::read_to_string(out_dir.join("hashes.txt")).unwrap();
        assert!(hashes.contains(&format!("1 4x2 {h1}")), "hashes={hashes}");
        assert!(hashes.contains(&format!("2 4x2 {h2}")), "hashes={hashes}");
    }

    #[test]
    fn run_nro_record_trace_fails_closed_on_directory_or_zero_frames() {
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xA8; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let tmp = RunTempDir::new("w22_live_vrtrace_err");
        let nro_path = tmp.0.join("ret.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();

        // 1. Target path is an existing directory -> fail closed before execution.
        let dir_err = super::run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path.clone()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                cpu: Some(CpuBackend::Interp),
                max_steps: Some(NonZeroU64::new(16).unwrap()),
                argv: None,
                sd_dir: None,
                no_config: false,
                json: false,
                log: crate::args::RunLogArgs {
                    record_trace: Some(crate::args::RecordArgs {
                        out_trace: tmp.0.clone(),
                        from_frame: NonZeroU64::new(1).unwrap(),
                    }),
                    ..crate::args::RunLogArgs::default()
                },
            },
            Ok(None),
        )
        .unwrap_err();
        assert!(dir_err.contains("is a directory"), "err={dir_err}");

        // 2. Zero presented frames -> fail closed without creating a partial trace file.
        let zero_path = tmp.0.join("zero.vrtrace");
        let zero_err = super::run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                cpu: Some(CpuBackend::Interp),
                max_steps: Some(NonZeroU64::new(16).unwrap()),
                argv: None,
                sd_dir: None,
                no_config: false,
                json: false,
                log: crate::args::RunLogArgs {
                    record_trace: Some(crate::args::RecordArgs {
                        out_trace: zero_path.clone(),
                        from_frame: NonZeroU64::new(1).unwrap(),
                    }),
                    ..crate::args::RunLogArgs::default()
                },
            },
            Ok(None),
        )
        .unwrap_err();
        assert!(
            zero_err.contains("finalize live trace capture"),
            "err={zero_err}"
        );
        assert!(!zero_path.exists());

        // 3. `presented_frame_to_layer` maps `TRANSFORM_FLIP_H` -> `PresentTransform::FlipH`.
        let flip_h_layer = super::presented_frame_to_layer(
            viberden_hos::PresentedFrameInfo {
                frame_number: 1,
                width: 4,
                height: 2,
                stride: 4,
                format: crate::frame_stream::PIXEL_FORMAT_RGBA8888,
                external_format: 0,
                buffer_handle: 1,
                offset: 0,
                transform: crate::frame_stream::TRANSFORM_FLIP_H,
                crop: [0, 0, 0, 0],
            },
            viberden_gpu_core::SurfaceBacking::GuestPhysical {
                paddr: viberden_types::GuestPAddr::new(0x1000),
            },
        )
        .unwrap();
        assert_eq!(
            flip_h_layer.transform,
            viberden_gpu_core::PresentTransform::FlipH
        );
    }

    #[test]
    fn recording_gpu_bus_captures_real_gpfifo_dma_and_replays_identically() {
        use viberden_hos::ipc::IpcBridge as _;
        let (ret_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xA9; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let tmp = RunTempDir::new("w22_gpfifo_live_cap");
        let (captured_path, re_path, out_dir) = (
            tmp.0.join("dma_cap.vrtrace"),
            tmp.0.join("dma_re.vrtrace"),
            tmp.0.join("dma_replay_out"),
        );
        let (rec_args, resolved, recorder) = open_test_live_recorder(captured_path.clone());

        let expected_pixels = [0x33_u8, 0x66, 0x99, 0xFF].repeat(16);
        run_with_single_host(TEST_DRAM_BYTES, |host| {
            let mut publisher = HostMappingPublisher::new(host.as_ref());
            let mut booted = boot_nro_guest(
                &ret_nro,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )?;
            let _gpu_diag = super::attach_maxwell_gpu_backend_with_options(
                &booted.nvdrv_state,
                vec![std::sync::Arc::clone(host)],
                &resolved.policies,
                false,
                None,
                viberden_session::ResolutionScale::Native,
                None,
                None,
                None,
                Some(std::sync::Arc::clone(&recorder)),
            )?;
            let base_va = 0x2000_0000_u64;
            super::map_fresh_region(
                &mut booted.kernel,
                &mut publisher,
                GuestVAddr::new(base_va),
                ByteLen::new(0x4000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                None,
            )?;
            let (src_guest_va, pb_guest_va) = (base_va + 0x1000, base_va + 0x3000);
            let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
            let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
            booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
            let tmem_obj = booted.kernel.create_event_object(false).unwrap();
            let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();
            let tls_va = booted.plan.tls_va;
            let mut client = NvDrvTestClient {
                booted: &mut booted,
                hle: host.open_producer_view(WriterId::HleService(0)).unwrap(),
                host_ops: SingleHostOps {
                    publisher: &mut publisher,
                },
                tls_alloc: viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1),
                nv_gh,
                a_addr: base_va,
                inline_addr: base_va + 0x400,
                b_addr: base_va + 0x800,
            };
            let (gpu_fd, gpu_base) =
                client.setup_gpu_channel_and_map(tmem_gh, src_guest_va, 0x3000);
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(src_guest_va),
                    WriterId::HleService(0),
                    &expected_pixels,
                )
                .unwrap();
            let (src_gpu, dst_gpu, pb_gpu) = (gpu_base, gpu_base + 0x1000, gpu_base + 0x2000);
            let hdr = |m: u32, cnt: u32, inc: bool| -> u32 {
                (if inc { 1_u32 } else { 3_u32 } << 29) | (cnt << 16) | (4 << 13) | m
            };
            let dma_words = [
                hdr(0x0000, 1, false),
                viberden_hw_spec::maxwell::MaxwellEngineClass::MaxwellDma as u32,
                hdr(0x0100, 4, true),
                (src_gpu >> 32) as u32,
                src_gpu as u32,
                (dst_gpu >> 32) as u32,
                dst_gpu as u32,
                hdr(0x0106, 1, false),
                64,
                hdr(0x00C0, 1, false),
                2 | (1 << 7) | (1 << 8),
            ];
            assert_eq!(
                client.submit_words(gpu_fd, pb_guest_va, pb_gpu, &dma_words),
                viberden_hos::services::nvdrv::NvResult::Success.as_u32()
            );
            let mut g = recorder.lock().unwrap();
            let rec = g.as_mut().unwrap();
            let sp = rec.primary_space();
            rec.record_present(viberden_gpu_core::PresentLayer {
                backing: viberden_gpu_core::SurfaceBacking::GpuVirtual {
                    address_space: sp,
                    gpu_va: viberden_types::GpuVAddr::new(dst_gpu),
                },
                layout: viberden_gpu_core::SurfaceMemoryLayout::Linear { stride_bytes: 16 },
                width: 4,
                height: 4,
                format: viberden_gpu_core::PixelFormat::Rgba8Unorm,
                crop: viberden_gpu_core::SurfaceRect {
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                },
                transform: viberden_gpu_core::PresentTransform::Identity,
            });
            Ok(())
        })
        .unwrap();

        super::finish_and_publish_live_trace(Some(&rec_args), Some(recorder)).unwrap();
        let report = crate::replay::run_replay(
            &crate::args::ReplayArgs {
                input: crate::args::TraceInput::File(captured_path),
                out_dir: out_dir.clone(),
                frame_limit: None,
                validation: false,
                record: Some(crate::args::RecordArgs {
                    out_trace: re_path,
                    from_frame: NonZeroU64::new(1).unwrap(),
                }),
                gpu: None,
                resolution_scale: viberden_session::ResolutionScale::Native,
            },
            Ok(None),
        )
        .unwrap();
        assert!(report.contains("round_trip: status=ok from_frame=1 compared=1"));
        let want_hash = viberden_gpu_core::Xxh3Hash128::of(&expected_pixels);
        let hashes = fs::read_to_string(out_dir.join("hashes.txt")).unwrap();
        assert!(
            hashes.contains(&format!("1 4x4 {want_hash}")),
            "hashes={hashes}"
        );
    }

    fn arm_movw(rd: u32, imm16: u16) -> u32 {
        let imm4 = (u32::from(imm16) >> 12) & 0xF;
        let imm12 = u32::from(imm16) & 0xFFF;
        0xE300_0000 | (imm4 << 16) | (rd << 12) | imm12
    }

    fn arm_movt(rd: u32, imm16: u16) -> u32 {
        let imm4 = (u32::from(imm16) >> 12) & 0xF;
        let imm12 = u32::from(imm16) & 0xFFF;
        0xE340_0000 | (imm4 << 16) | (rd << 12) | imm12
    }

    fn build_a32_synthetic_exefs_nso() -> Vec<u8> {
        let mut text = vec![0_u8; 0x200];
        let mut insns: Vec<u32> = Vec::new();
        let mut fail_patches: Vec<(usize, u32)> = Vec::new();
        let push_branch_to_fail =
            |insns: &mut Vec<u32>, patches: &mut Vec<(usize, u32)>, cond: u32| {
                patches.push((insns.len(), cond));
                insns.push(0);
            };

        // 0. [B3] Verify main_guest_handle in r1 != 0 and GetThreadPriority(r1) == SUCCESS
        insns.push(0xE351_0000); // CMP r1, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x0); // BEQ fail
        insns.push(0xEF00_000C); // SVC #0x0C (GetThreadPriority(r1))
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail

        // 1. SetHeapSize(0x0020_0000) -> r8 = heap_base
        insns.push(arm_movw(1, 0x0000));
        insns.push(arm_movt(1, 0x0020));
        insns.push(0xEF00_0001); // SVC #0x01
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail
        insns.push(0xE1A0_8001); // MOV r8, r1

        // 2. GetSystemTick() -> (r0, r1)
        insns.push(0xEF00_001E); // SVC #0x1E

        // 3. GetInfo(ProgramId=18, CURRENT_PROCESS=0xFFFF_8001, subtype=0) -> (r1, r2)
        insns.push(arm_movw(0, 0));
        insns.push(arm_movw(1, 18));
        insns.push(arm_movw(2, 0x8001));
        insns.push(arm_movt(2, 0xFFFF));
        insns.push(arm_movw(3, 0));
        insns.push(0xEF00_0029); // SVC #0x29
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail

        // 4. QueryMemory(out_info_ptr=r8, addr=0x0020_0000)
        insns.push(0xE1A0_0008); // MOV r0, r8
        insns.push(arm_movw(2, 0x0000));
        insns.push(arm_movt(2, 0x0020));
        insns.push(0xEF00_0006); // SVC #0x06
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail

        // 5. ConnectToNamedPort("sm:") at 0x0020_1000 -> r9 = sm_handle
        insns.push(arm_movw(1, 0x1000));
        insns.push(arm_movt(1, 0x0020));
        insns.push(0xEF00_001F); // SVC #0x1F
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail
        insns.push(0xE1A0_9001); // MOV r9, r1

        // 6. SendSyncRequest(sm_handle): copy 48B CMIF sm:Initialize from 0x0020_1020 to TLS
        insns.push(0xEE1D_AF70); // MRC p15, 0, r10, c13, c0, 3 (main TPIDRURO)
        insns.push(arm_movw(4, 0x1020));
        insns.push(arm_movt(4, 0x0020));
        insns.push(0xE1A0_500A); // MOV r5, r10
        insns.push(arm_movw(6, 12));
        // copy loop: [r4], #4 -> [r5], #4
        insns.push(0xE494_7004); // LDR  r7, [r4], #4
        insns.push(0xE485_7004); // STR  r7, [r5], #4
        insns.push(0xE256_6001); // SUBS r6, r6, #1
        insns.push(0x1AFF_FFFB); // BNE  -12 (back to LDR)
        insns.push(0xE1A0_0009); // MOV  r0, r9
        insns.push(0xEF00_0021); // SVC  #0x21 (SendSyncRequest)
        insns.push(0xE350_0000); // CMP  r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail

        // 7. CreateThread(entry=0x0020_0181 [Thumb], arg=r8, stack=r8+0x10000, prio=0x2C, core=0)
        insns.push(arm_movw(0, 0x2C));
        insns.push(arm_movw(1, 0x0181));
        insns.push(arm_movt(1, 0x0020));
        insns.push(0xE1A0_2008); // MOV r2, r8
        insns.push(0xE288_3801); // ADD r3, r8, #0x10000
        insns.push(arm_movw(4, 0));
        insns.push(0xEF00_0008); // SVC #0x08 (CreateThread)
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail
        insns.push(0xE1A0_B001); // MOV r11, r1 (child_handle)

        // 8. StartThread(child_handle)
        insns.push(0xE1A0_000B); // MOV r0, r11
        insns.push(0xEF00_0009); // SVC #0x09 (StartThread)
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail

        // 9. WaitSynchronization(handles=r8+0x200, count=1, timeout=-1 in (r0, r3))
        insns.push(0xE288_1C02); // ADD r1, r8, #0x200
        insns.push(0xE581_B000); // STR r11, [r1]
        insns.push(arm_movw(2, 1));
        insns.push(0xE3E0_0000); // MVN r0, #0 (timeout_lo = 0xFFFF_FFFF)
        insns.push(0xE3E0_3000); // MVN r3, #0 (timeout_hi = 0xFFFF_FFFF)
        insns.push(0xEF00_0018); // SVC #0x18 (WaitSynchronization)
        insns.push(0xE350_0000); // CMP r0, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x1); // BNE fail

        // 9b. [D5] Verify Thumb-2 worker stored non-zero distinct TPIDRURO at [r8 + 0x40]
        insns.push(0xE598_4040); // LDR r4, [r8, #0x40]
        insns.push(0xE354_0000); // CMP r4, #0
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x0); // BEQ fail
        insns.push(0xE154_000A); // CMP r4, r10
        push_branch_to_fail(&mut insns, &mut fail_patches, 0x0); // BEQ fail

        // 10. OutputDebugString("A32OK", 5) at 0x0020_1008
        insns.push(arm_movw(0, 0x1008));
        insns.push(arm_movt(0, 0x0020));
        insns.push(arm_movw(1, 5));
        insns.push(0xEF00_0027); // SVC #0x27

        // 11. ExitProcess()
        insns.push(0xEF00_0007); // SVC #0x07

        // fail: SVC #0x26 (Break)
        let fail_idx = insns.len();
        insns.push(0xEF00_0026);
        assert!(insns.len() * 4 <= 0x180, "arm_main overlaps thumb_worker");
        for (from_idx, cond) in fail_patches {
            let delta = i32::try_from(fail_idx).unwrap() - i32::try_from(from_idx).unwrap() - 2;
            let imm24 = u32::from_ne_bytes(delta.to_ne_bytes()) & 0x00FF_FFFF;
            insns[from_idx] = (cond << 28) | 0x0A00_0000 | imm24;
        }
        for (i, &w) in insns.iter().enumerate() {
            text[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        // Thumb-2 child thread at +0x180 (entered via odd VA 0x0020_0181 -> CPSR.T=1):
        let thumb_worker: &[u16] = &[
            0xEE1D, 0x4F70, // MRC  p15, 0, r4, c13, c0, 3 (child TPIDRURO)
            0x6404, // STR  r4, [r0, #0x40] (arg = heap_base)
            0xF241, 0x0010, // MOVW r0, #0x1010 ("THMB" at 0x0020_1010)
            0xF2C0, 0x0020, // MOVT r0, #0x0020
            0x2104, // MOVS r1, #4
            0xDF27, // SVC  #0x27 (OutputDebugString)
            0xDF0A, // SVC  #0x0A (ExitThread)
        ];
        for (i, &h) in thumb_worker.iter().enumerate() {
            let off = 0x180 + i * 2;
            text[off..off + 2].copy_from_slice(&h.to_le_bytes());
        }

        let mut rodata = vec![0_u8; 0x100];
        rodata[0x00..0x04].copy_from_slice(b"sm:\0");
        rodata[0x08..0x0D].copy_from_slice(b"A32OK");
        rodata[0x10..0x14].copy_from_slice(b"THMB");
        // Pre-built CMIF `sm:Initialize` (cmd 0, send_pid=true) frame at rodata + 0x20:
        let sm_init_words: [u32; 12] = [
            4,                  // CommandType::Request (4)
            0x000A | (1 << 31), // data_words=10, enable_handle_descriptor=true
            1,                  // HandleDescriptor: send_pid=true
            0,                  // pid lo (overwritten by kernel)
            0,                  // pid hi
            0,                  // padding word to 16-byte align raw section (word 8)
            0,                  // padding
            0,                  // padding
            0x4943_4653,        // "SFCI"
            0,                  // version
            0,                  // cmd_id = 0 (sm:Initialize)
            0,                  // token
        ];
        for (i, &w) in sm_init_words.iter().enumerate() {
            let off = 0x20 + i * 4;
            rodata[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }

        build_uncompressed_nso(&text, &rodata, &[], 0)
    }

    #[test]
    fn e2e_a32_synthetic_arm_thumb2_homebrew_interp_and_dynarmic_gate() {
        let mut npdm_32 = build_synthetic_npdm_64bit(0x0100_0000_0000_A320, 0x10_0000);
        npdm_32[0x0C] = 0x00; // is_64_bit = false, AddressSpaceKind::Bit32 (0)
        let main_nso = build_a32_synthetic_exefs_nso();

        let tmp = RunTempDir::new("w_a32_2_gate");
        let exefs_dir = tmp.0.join("exefs");
        fs::create_dir_all(&exefs_dir).unwrap();
        fs::write(exefs_dir.join("main.npdm"), &npdm_32).unwrap();
        fs::write(exefs_dir.join("main"), &main_nso).unwrap();

        let interp_log = tmp.0.join("interp.log");
        let interp_args = RunArgs {
            target: RunTarget::Exefs {
                exefs_dir: exefs_dir.clone(),
                romfs_dir: None,
            },
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(50_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                log_file: Some(interp_log.clone()),
                ..RunLogArgs::default()
            },
        };
        let interp_out =
            run_nro_with_dram_override(&interp_args, Ok(None), Some(TEST_DRAM_BYTES)).unwrap();
        assert_eq!(interp_out.exit_code, ExitCode::SUCCESS);
        assert!(
            interp_out.text.contains("stop_reason: process_exited"),
            "interp text={}",
            interp_out.text
        );
        let interp_log_text = fs::read_to_string(&interp_log).unwrap();
        assert!(
            interp_log_text.contains("guest_arch=a32"),
            "log must record guest_arch=a32: {interp_log_text}"
        );
        assert!(
            interp_out.text.contains("THMB") && interp_out.text.contains("A32OK"),
            "expected both Thumb-2 worker and ARM main debug strings: {}",
            interp_out.text
        );

        for svc_tok in [
            "0x01=1", "0x06=1", "0x07=1", "0x08=1", "0x09=1", "0x0a=1", "0x0c=1", "0x18=1",
            "0x1e=1", "0x1f=1", "0x21=1", "0x27=2", "0x29=1",
        ] {
            assert!(
                interp_out.text.contains(svc_tok),
                "InterpA32 missing {svc_tok} in svc_histogram: {}",
                interp_out.text
            );
        }

        #[cfg(feature = "dynarmic")]
        {
            let jit_log = tmp.0.join("dynarmic.log");
            let jit_args = RunArgs {
                target: RunTarget::Exefs {
                    exefs_dir,
                    romfs_dir: None,
                },
                cpu: Some(CpuBackend::Dynarmic),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(50_000).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    log_file: Some(jit_log.clone()),
                    ..RunLogArgs::default()
                },
            };
            let jit_out =
                run_nro_with_dram_override(&jit_args, Ok(None), Some(TEST_DRAM_BYTES)).unwrap();
            assert_eq!(jit_out.exit_code, ExitCode::SUCCESS);
            assert!(
                jit_out.text.contains("stop_reason: process_exited"),
                "jit text={}",
                jit_out.text
            );
            assert!(
                jit_out.text.contains("THMB") && jit_out.text.contains("A32OK"),
                "DynarmicA32 must match InterpA32 debug output: {}",
                jit_out.text
            );
            for svc_tok in [
                "0x01=1", "0x06=1", "0x07=1", "0x08=1", "0x09=1", "0x0a=1", "0x0c=1", "0x18=1",
                "0x1e=1", "0x1f=1", "0x21=1", "0x27=2", "0x29=1",
            ] {
                assert!(
                    jit_out.text.contains(svc_tok),
                    "DynarmicA32 missing {svc_tok} in svc_histogram: {}",
                    jit_out.text
                );
            }
            let jit_log_text = fs::read_to_string(&jit_log).unwrap();
            assert!(
                jit_log_text.contains("guest_arch=a32"),
                "DynarmicA32 log must record guest_arch=a32: {jit_log_text}"
            );
        }
    }

    #[test]
    fn e2e_a32_verify_base_fails_closed_and_control_hooks_work() {
        let mut npdm_32 = build_synthetic_npdm_64bit(0x0100_0000_0000_A322, 0x10_0000);
        npdm_32[0x0C] = 0x00;
        let main_nso = build_a32_synthetic_exefs_nso();

        let tmp = RunTempDir::new("w_a32_2_ctrl");
        let exefs_dir = tmp.0.join("exefs");
        fs::create_dir_all(&exefs_dir).unwrap();
        fs::write(exefs_dir.join("main.npdm"), &npdm_32).unwrap();
        fs::write(exefs_dir.join("main"), &main_nso).unwrap();

        // 1. A32 `--cpu verify-base` fails closed cleanly.
        let verify_args = RunArgs {
            target: RunTarget::Exefs {
                exefs_dir: exefs_dir.clone(),
                romfs_dir: None,
            },
            cpu: Some(CpuBackend::VerifyBase),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(50_000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        let err = run_nro(&verify_args, Ok(None)).unwrap_err();
        assert!(
            err.contains("A32") && err.contains("verify-base"),
            "unexpected verify-base error: {err}"
        );

        // 2. [B2] Control hook updates live.steps / svc_breaks and honors quit -> QuitRequested.
        let main_mods = [viberden_hos::ExefsModuleInput {
            name: "main".to_owned(),
            bytes: main_nso,
        }];
        let image = GuestImage::Exefs {
            npdm_bytes: &npdm_32,
            modules: &main_mods,
            romfs_storage: None,
        };
        let live_quit = std::sync::Arc::new(super::LiveControlMetrics::default());
        let quit_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let (rep_quit, _, _) = run_with_single_host(256 * 1024 * 1024, |host| {
            super::execute_single_cpu_a32_on_host(
                host,
                &image,
                Platform::Switch1,
                DramLayout::Gb4,
                &PolicySet::default(),
                None,
                50_000,
                0,
                Box::new(MemorySdFs::new()),
                super::SingleCpuRuntimeOptions::test_with_control(Some((&live_quit, &quit_flag))),
                |_facts| Ok(viberden_cpu_interp::InterpA32::new()),
            )
        })
        .unwrap();
        assert_eq!(rep_quit.stop_reason, StopReason::QuitRequested);

        let live_run = std::sync::Arc::new(super::LiveControlMetrics::default());
        let no_quit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (rep_run, _, _) = run_with_single_host(256 * 1024 * 1024, |host| {
            super::execute_single_cpu_a32_on_host(
                host,
                &image,
                Platform::Switch1,
                DramLayout::Gb4,
                &PolicySet::default(),
                None,
                50_000,
                0,
                Box::new(MemorySdFs::new()),
                super::SingleCpuRuntimeOptions {
                    vk_validation: false,
                    gpu_adapter: None,
                    resolution_scale: viberden_session::ResolutionScale::Native,
                    pipeline_cache_path: None,
                    failed_shader_dump_dir: None,
                    control: Some((&live_run, &no_quit)),
                    session_log: None,
                    selection: viberden_policy::LogSelection::default(),
                    run_started: std::time::Instant::now(),
                    live_input: None,
                    trace_recorder: None,
                },
                |_facts| Ok(viberden_cpu_interp::InterpA32::new()),
            )
        })
        .unwrap();
        assert_eq!(rep_run.stop_reason, StopReason::ProcessExited);
        assert!(live_run.steps.load(std::sync::atomic::Ordering::Relaxed) > 0);
        assert_eq!(
            live_run
                .svc_breaks
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        // Also exercise SVC break counter propagation via a tiny breaking A32 NSO.
        let mut brk_text = vec![0_u8; 0x10];
        brk_text[0..4].copy_from_slice(&0xEF00_0026_u32.to_le_bytes());
        let brk_nso = build_uncompressed_nso(&brk_text, &[], &[], 0);
        let brk_mods = [viberden_hos::ExefsModuleInput {
            name: "main".to_owned(),
            bytes: brk_nso,
        }];
        let brk_image = GuestImage::Exefs {
            npdm_bytes: &npdm_32,
            modules: &brk_mods,
            romfs_storage: None,
        };
        let live_brk = std::sync::Arc::new(super::LiveControlMetrics::default());
        let (rep_brk, _, _) = run_with_single_host(256 * 1024 * 1024, |host| {
            super::execute_single_cpu_a32_on_host(
                host,
                &brk_image,
                Platform::Switch1,
                DramLayout::Gb4,
                &PolicySet::default(),
                None,
                1_000,
                0,
                Box::new(MemorySdFs::new()),
                super::SingleCpuRuntimeOptions {
                    vk_validation: false,
                    gpu_adapter: None,
                    resolution_scale: viberden_session::ResolutionScale::Native,
                    pipeline_cache_path: None,
                    failed_shader_dump_dir: None,
                    control: Some((&live_brk, &no_quit)),
                    session_log: None,
                    selection: viberden_policy::LogSelection::default(),
                    run_started: std::time::Instant::now(),
                    live_input: None,
                    trace_recorder: None,
                },
                |_facts| Ok(viberden_cpu_interp::InterpA32::new()),
            )
        })
        .unwrap();
        assert!(matches!(rep_brk.stop_reason, StopReason::GuestBreak(_)));
        assert_eq!(
            live_brk
                .svc_breaks
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );
    }

    #[cfg(feature = "dynarmic")]
    #[test]
    fn e2e_a32_overshoot_guard_stops_at_exact_max_steps() {
        let mut npdm_32 = build_synthetic_npdm_64bit(0x0100_0000_0000_A323, 0x10_0000);
        npdm_32[0x0C] = 0x00;
        let mut loop_text = vec![0_u8; 0x10];
        // 3-instruction basic block: ADD r0, r0, #1; ADD r0, r0, #1; B -8
        let loop_insns: [u32; 3] = [0xE280_0001, 0xE280_0001, 0xEAFF_FFFC];
        for (i, &w) in loop_insns.iter().enumerate() {
            loop_text[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let loop_nso = build_uncompressed_nso(&loop_text, &[], &[], 0);
        let loop_mods = [viberden_hos::ExefsModuleInput {
            name: "main".to_owned(),
            bytes: loop_nso,
        }];
        let loop_image = GuestImage::Exefs {
            npdm_bytes: &npdm_32,
            modules: &loop_mods,
            romfs_storage: None,
        };
        let (rep_loop, _, _) = run_with_single_host(256 * 1024 * 1024, |host| {
            super::execute_single_cpu_a32_on_host(
                host,
                &loop_image,
                Platform::Switch1,
                DramLayout::Gb4,
                &PolicySet::default(),
                None,
                2,
                super::DYNARMIC_MAX_BLOCK_INSTRUCTIONS,
                Box::new(MemorySdFs::new()),
                super::SingleCpuRuntimeOptions {
                    vk_validation: false,
                    gpu_adapter: None,
                    resolution_scale: viberden_session::ResolutionScale::Native,
                    pipeline_cache_path: None,
                    failed_shader_dump_dir: None,
                    control: None,
                    session_log: None,
                    selection: viberden_policy::LogSelection::default(),
                    run_started: std::time::Instant::now(),
                    live_input: None,
                    trace_recorder: None,
                },
                |facts| {
                    super::create_dynarmic_a32_core(
                        facts,
                        viberden_cpu_dynarmic::CoreExecutionMode::Exact,
                    )
                },
            )
        })
        .unwrap();
        assert_eq!(rep_loop.stop_reason, StopReason::StepLimitReached);
        assert_eq!(rep_loop.total_steps, 2);
    }

    #[test]
    fn recording_gpu_bus_and_vi_present_record_capture_drops_and_fail_finish_closed() {
        use viberden_hos::services::nvdrv::{NvDrvState, SyncpointTable};
        use viberden_types::GpuVAddr;

        let tmp = RunTempDir::new("w22p1_capture_drops");
        let (rec_args, _resolved, recorder) = open_test_live_recorder(tmp.0.join("drop.vrtrace"));
        let host = std::sync::Arc::new(create_host_memory(TEST_DRAM_BYTES).unwrap());
        let nvdrv_state = std::sync::Arc::new(std::sync::Mutex::new(NvDrvState::new()));

        // 1. RecordingGpuBus with empty guards records a capture drop instead of silent return.
        let as_space = super::OwnedNvGpuAsView::default();
        let mut syncpoints = SyncpointTable::new();
        let bus_empty = super::RecordingGpuBus {
            inner: super::CliGpuMemoryBus {
                guards: Vec::new(),
                as_space: &as_space,
                syncpoints: &mut syncpoints,
                gpu_time_ns: 0,
                land_handle: None,
            },
            recorder: Some(&recorder),
        };
        bus_empty.sync_gpu_access(GpuVAddr::new(0x10_0000), &[1, 2, 3, 4], false);
        drop(bus_empty);
        assert_eq!(
            recorder
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .trace_capture_drops(),
            1
        );

        // 2. RecordingGpuBus with unmapped GPU VA records a capture drop.
        let guard = host.open_producer_view(super::GPU_WRITER_ID).unwrap();
        let bus_unmapped = super::RecordingGpuBus {
            inner: super::CliGpuMemoryBus {
                guards: vec![guard],
                as_space: &as_space,
                syncpoints: &mut syncpoints,
                gpu_time_ns: 0,
                land_handle: None,
            },
            recorder: Some(&recorder),
        };
        bus_unmapped.sync_gpu_access(GpuVAddr::new(0x20_0000), &[5, 6, 7, 8], true);
        drop(bus_unmapped);
        assert_eq!(
            recorder
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .trace_capture_drops(),
            2
        );

        // 3. record_vi_present_for_trace with unknown nvmap handle records a capture drop.
        let bad_info = viberden_hos::PresentedFrameInfo {
            frame_number: 1,
            width: 4,
            height: 2,
            stride: 4,
            format: crate::frame_stream::PIXEL_FORMAT_RGBA8888,
            external_format: 0,
            buffer_handle: 0xDEAD_BEEF,
            offset: 0,
            transform: 0,
            crop: [0; 4],
        };
        super::record_vi_present_for_trace(&host, &nvdrv_state, bad_info, &recorder);
        assert_eq!(
            recorder
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .trace_capture_drops(),
            3
        );

        // 4. sync_vi_present_segments copies full multi-segment payloads and records a
        //    capture drop fail-closed when physical segments exceed the read buffer.
        {
            let mut guard = recorder.lock().unwrap();
            let rec = guard.as_mut().unwrap();
            let segs = [
                viberden_host_mem::GuestMappedSegment {
                    paddr: viberden_types::addr::GuestPAddr::new(0x1000),
                    len: ByteLen::new(2),
                    perms: viberden_host_mem::GuestPagePerms::READ_WRITE,
                },
                viberden_host_mem::GuestMappedSegment {
                    paddr: viberden_types::addr::GuestPAddr::new(0x2000),
                    len: ByteLen::new(2),
                    perms: viberden_host_mem::GuestPagePerms::READ_WRITE,
                },
            ];
            assert!(super::sync_vi_present_segments(rec, &segs, &[1, 2, 3, 4]));
            assert_eq!(rec.trace_capture_drops(), 3);
            assert!(!super::sync_vi_present_segments(rec, &segs, &[1, 2, 3]));
            assert_eq!(rec.trace_capture_drops(), 4);
        }

        // 5. finish_and_publish_live_trace fails closed when trace_capture_drops > 0.
        let err =
            super::finish_and_publish_live_trace(Some(&rec_args), Some(recorder)).unwrap_err();
        assert!(err.contains("dropped"), "err={err}");
        assert!(!rec_args.out_trace.exists());
        teardown_host_memory(&host).unwrap();
    }

    #[test]
    fn resolve_run_config_depth_d24_early_z_matches_policy_log_and_vk_session_config() {
        use viberden_gpu_core::PixelFormat;
        use viberden_gpu_vk::Maxwell3dSessionConfig;
        use viberden_policy::DepthD24EarlyZMode;

        let run_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("dummy.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(16).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: crate::args::RunLogArgs::default(),
        };

        let def = resolve_run_config(&run_args, Ok(None)).unwrap();
        assert_eq!(
            def.policies.depth_d24_early_z_mode(),
            DepthD24EarlyZMode::EarlyZPreserved
        );
        assert!(
            def.policies
                .format_effective_log()
                .contains("depth_d24_early_z=early_z_preserved")
        );
        let vk_def =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &def.policies);
        assert_eq!(
            vk_def.depth_d24_early_z,
            DepthD24EarlyZMode::EarlyZPreserved
        );

        let fail = resolve_run_config(
            &run_args,
            Ok(Some(String::from("depth_d24_early_z=fail_on_conflict"))),
        )
        .unwrap();
        assert_eq!(
            fail.policies.depth_d24_early_z_mode(),
            DepthD24EarlyZMode::FailOnConflict
        );
        assert!(
            fail.policies
                .format_effective_log()
                .contains("depth_d24_early_z=fail_on_conflict")
        );
        let vk_fail =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &fail.policies);
        assert_eq!(
            vk_fail.depth_d24_early_z,
            DepthD24EarlyZMode::FailOnConflict
        );
    }

    fn send_cmif_frame_on_host(
        host: &super::CliHostMemory,
        booted: &mut super::BootedGuest,
        sess: viberden_types::KernelObjectHandle,
        frame: &[u8; IPC_BUFFER_SIZE],
    ) -> (u32, Vec<u32>, Vec<u32>, Vec<u8>) {
        use std::rc::Rc;
        use viberden_hos::ipc::IpcBridge as _;
        use viberden_hos::ipc::wire::CommandHeader;
        use viberden_hos::runner::GuestRunnerEnv as _;

        let mut env =
            super::HostRunnerEnv::new(host, 19_200_000, Rc::new(RefCell::new(None))).unwrap();
        let tls_va = booted.plan.tls_va;
        env.hle_memory()
            .write_bytes(tls_va, WriterId::HleService(0), frame)
            .unwrap();
        let rc = booted.ipc.execute_sync_request(
            &mut booted.kernel,
            booted.main_thread,
            tls_va,
            sess,
            env.hle_memory(),
        );
        assert_eq!(rc, viberden_hos::result::ResultCode::SUCCESS);
        let mut resp_buf = [0_u8; IPC_BUFFER_SIZE];
        env.hle_memory().read_bytes(tls_va, &mut resp_buf).unwrap();
        let mut words = [0_u32; IPC_BUFFER_SIZE / 4];
        for (idx, chunk) in resp_buf.as_chunks::<4>().0.iter().enumerate() {
            words[idx] = u32::from_le_bytes(*chunk);
        }
        let hdr = CommandHeader::decode(words[0], words[1]).unwrap();
        let mut cursor = 2_usize;
        let mut copy_handles = Vec::new();
        let mut move_handles = Vec::new();
        if hdr.enable_handle_descriptor {
            let hw = words[cursor];
            cursor += 1;
            if (hw & 1) != 0 {
                cursor += 2;
            }
            for _ in 0..((hw >> 1) & 0xF) {
                copy_handles.push(words[cursor]);
                cursor += 1;
            }
            for _ in 0..((hw >> 5) & 0xF) {
                move_handles.push(words[cursor]);
                cursor += 1;
            }
        }
        let pad = (4 - (cursor % 4)) % 4;
        let raw_start = cursor + pad;
        // CMIF OutHeader: magic "SFCO" (word 0), version (word 1), result (word 2), token (word 3).
        assert_eq!(words[raw_start], 0x4F43_4653);
        let result_raw = words[raw_start + 2];
        let raw_out = resp_buf[(raw_start + 4) * 4..].to_vec();
        (result_raw, copy_handles, move_handles, raw_out)
    }

    fn open_service_via_sm_on_host(
        host: &super::CliHostMemory,
        booted: &mut super::BootedGuest,
        service_name: &str,
    ) -> viberden_types::KernelObjectHandle {
        use viberden_hos::ipc::IpcBridge as _;

        let sm_resp = booted.kernel.dispatch_svc(
            booted.main_thread,
            viberden_hos::svc::SvcRequest::ConnectToNamedPort {
                name: String::from("sm:"),
            },
            None,
        );
        assert!(sm_resp.result.is_success());
        let viberden_hos::svc::SvcPayload::Handle(sm_gh) = sm_resp.payload else {
            panic!("ConnectToNamedPort(sm:) did not return a handle");
        };
        let sm_sess = booted
            .kernel
            .handle_table()
            .resolve_without_pseudo(sm_gh.raw())
            .unwrap();
        booted.ipc.attach_port_session(sm_sess, "sm:").unwrap();

        let f_init = build_cmif_frame(true, &[], &[], 0, &0_u64.to_le_bytes());
        let (rc_init, _, _, _) = send_cmif_frame_on_host(host, booted, sm_sess, &f_init);
        assert_eq!(rc_init, 0);

        let mut name_raw = [0_u8; 8];
        name_raw[..service_name.len()].copy_from_slice(service_name.as_bytes());
        let f_get = build_cmif_frame(false, &[], &[], 1, &name_raw);
        let (rc_get, _, moves, _) = send_cmif_frame_on_host(host, booted, sm_sess, &f_get);
        assert_eq!(rc_get, 0);
        booted
            .kernel
            .handle_table()
            .resolve_without_pseudo(moves[0])
            .unwrap()
    }

    #[test]
    fn w23c_savedata_persistence_across_sessions_and_traversal_rejection() {
        use std::rc::Rc;
        use viberden_hos::ipc::IpcBridge as _;
        use viberden_hos::runner::GuestRunnerEnv as _;

        let p_save = PathBuf::from("my_saves");
        let p_sd = PathBuf::from("my_sd");
        assert_eq!(
            super::resolve_save_dir(Some(&p_save), Some(&p_sd)),
            Some(p_save)
        );
        assert_eq!(
            super::resolve_save_dir(None, Some(&p_sd)),
            Some(p_sd.join("viberden_saves"))
        );
        assert_eq!(super::resolve_save_dir(None, None), None);

        let tmp = RunTempDir::new("w23c_savedata");
        let save_dir = tmp.0.join("saves");
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xC1; 0x20],
            include_mod0: true,
        })
        .unwrap();

        let mut raw_open = vec![0_u8; 0x48];
        raw_open[0] = 1;
        raw_open[8..16].copy_from_slice(&0x0100_0000_0000_23C0_u64.to_le_bytes());
        raw_open[16..32].copy_from_slice(&[0x42; 16]);

        // Session 1: open fsp-srv -> OpenSaveDataFileSystem -> CreateFile -> WriteFile -> Commit.
        run_with_single_host(TEST_DRAM_BYTES, |host| {
            let mut publisher = HostMappingPublisher::new(host.as_ref());
            let mut booted = super::boot_nro_guest_with_resources(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
                super::BootHostResources {
                    save_dir: Some(&save_dir),
                    shared_font_dir: None,
                    locale: None,
                    ..super::BootHostResources::default()
                },
            )?;
            let fsp_sess = open_service_via_sm_on_host(host, &mut booted, "fsp-srv");
            let f_open = build_cmif_frame(false, &[], &[], 51, &raw_open);
            let (rc, _, moves, _) = send_cmif_frame_on_host(host, &mut booted, fsp_sess, &f_open);
            assert_eq!(rc, 0);
            let save_sess = booted
                .kernel
                .handle_table()
                .resolve_without_pseudo(moves[0])
                .unwrap();

            let path_va = booted.plan.stack_base_va.get() + 0x1000;
            let data_va = booted.plan.stack_base_va.get() + 0x2000;
            {
                let mut env =
                    super::HostRunnerEnv::new(host, 19_200_000, Rc::new(RefCell::new(None)))
                        .unwrap();
                let mut pbuf = vec![0_u8; 0x301];
                pbuf[..9].copy_from_slice(b"/save.dat");
                env.hle_memory()
                    .write_bytes(GuestVAddr::new(path_va), WriterId::HleService(0), &pbuf)
                    .unwrap();
                env.hle_memory()
                    .write_bytes(
                        GuestVAddr::new(data_va),
                        WriterId::HleService(0),
                        b"VIBERDEN_23C",
                    )
                    .unwrap();
            }
            let x_desc = [BufferDescriptorX {
                counter: 0,
                address: path_va,
                size: 0x301,
            }];
            let mut create_raw = [0_u8; 16];
            create_raw[8..16].copy_from_slice(&12_i64.to_le_bytes());
            let f_create = build_cmif_frame(false, &x_desc, &[], 0, &create_raw);
            assert_eq!(
                send_cmif_frame_on_host(host, &mut booted, save_sess, &f_create).0,
                0
            );
            let f_open_f = build_cmif_frame(false, &x_desc, &[], 8, &3_u32.to_le_bytes());
            let (rc_of, _, moves_of, _) =
                send_cmif_frame_on_host(host, &mut booted, save_sess, &f_open_f);
            assert_eq!(rc_of, 0);
            let file_sess = booted
                .kernel
                .handle_table()
                .resolve_without_pseudo(moves_of[0])
                .unwrap();
            let a_desc = [BufferDescriptorABW {
                address: data_va,
                size: 12,
                flags: 0,
            }];
            let mut write_raw = [0_u8; 24];
            write_raw[16..24].copy_from_slice(&12_u64.to_le_bytes());
            let f_write = build_cmif_frame(false, &[], &a_desc, 1, &write_raw);
            assert_eq!(
                send_cmif_frame_on_host(host, &mut booted, file_sess, &f_write).0,
                0
            );
            let f_commit = build_cmif_frame(false, &[], &[], 10, &[]);
            assert_eq!(
                send_cmif_frame_on_host(host, &mut booted, save_sess, &f_commit).0,
                0
            );
            booted.ipc.reclaim_session(&mut booted.kernel, file_sess);

            // Traversal `..` attempt fails closed.
            {
                let mut env =
                    super::HostRunnerEnv::new(host, 19_200_000, Rc::new(RefCell::new(None)))
                        .unwrap();
                let mut bad_pbuf = vec![0_u8; 0x301];
                bad_pbuf[..14].copy_from_slice(b"/../escape.dat");
                env.hle_memory()
                    .write_bytes(GuestVAddr::new(path_va), WriterId::HleService(0), &bad_pbuf)
                    .unwrap();
            }
            assert_ne!(
                send_cmif_frame_on_host(host, &mut booted, save_sess, &f_create).0,
                0
            );
            Ok(())
        })
        .unwrap();

        // Session 2: fresh boot reads back exact bytes persisted in Session 1.
        verify_savedata_persisted_in_fresh_session(&nro_bytes, &save_dir, &raw_open);
    }

    fn verify_savedata_persisted_in_fresh_session(
        nro_bytes: &[u8],
        save_dir: &std::path::Path,
        raw_open: &[u8],
    ) {
        use std::rc::Rc;
        use viberden_hos::runner::GuestRunnerEnv as _;

        run_with_single_host(TEST_DRAM_BYTES, |host| {
            let mut publisher = HostMappingPublisher::new(host.as_ref());
            let mut booted = super::boot_nro_guest_with_resources(
                nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
                super::BootHostResources {
                    save_dir: Some(save_dir),
                    shared_font_dir: None,
                    locale: None,
                    ..super::BootHostResources::default()
                },
            )?;
            let fsp_sess = open_service_via_sm_on_host(host, &mut booted, "fsp-srv");
            let f_open = build_cmif_frame(false, &[], &[], 51, raw_open);
            let (rc, _, moves, _) = send_cmif_frame_on_host(host, &mut booted, fsp_sess, &f_open);
            assert_eq!(rc, 0);
            let save_sess = booted
                .kernel
                .handle_table()
                .resolve_without_pseudo(moves[0])
                .unwrap();

            let path_va = booted.plan.stack_base_va.get() + 0x1000;
            let read_va = booted.plan.stack_base_va.get() + 0x2000;
            {
                let mut env =
                    super::HostRunnerEnv::new(host, 19_200_000, Rc::new(RefCell::new(None)))
                        .unwrap();
                let mut pbuf = vec![0_u8; 0x301];
                pbuf[..9].copy_from_slice(b"/save.dat");
                env.hle_memory()
                    .write_bytes(GuestVAddr::new(path_va), WriterId::HleService(0), &pbuf)
                    .unwrap();
            }
            let x_desc = [BufferDescriptorX {
                counter: 0,
                address: path_va,
                size: 0x301,
            }];
            let f_open_f = build_cmif_frame(false, &x_desc, &[], 8, &1_u32.to_le_bytes());
            let (rc_of, _, moves_of, _) =
                send_cmif_frame_on_host(host, &mut booted, save_sess, &f_open_f);
            assert_eq!(rc_of, 0);
            let file_sess = booted
                .kernel
                .handle_table()
                .resolve_without_pseudo(moves_of[0])
                .unwrap();
            let b_desc = [BufferDescriptorABW {
                address: read_va,
                size: 12,
                flags: 0,
            }];
            let mut read_raw = [0_u8; 24];
            read_raw[16..24].copy_from_slice(&12_u64.to_le_bytes());
            let f_read = build_cmif_frame_with_b(false, &b_desc, 0, &read_raw);
            assert_eq!(
                send_cmif_frame_on_host(host, &mut booted, file_sess, &f_read).0,
                0
            );
            let mut env =
                super::HostRunnerEnv::new(host, 19_200_000, Rc::new(RefCell::new(None))).unwrap();
            let mut out = [0_u8; 12];
            env.hle_memory()
                .read_bytes(GuestVAddr::new(read_va), &mut out)
                .unwrap();
            assert_eq!(&out, b"VIBERDEN_23C");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn w23c_bfttf_and_font_image_boundaries() {
        use viberden_hos::services::pl::{PL_BFTTF_MAGIC, PL_SHARED_MEMORY_SIZE};

        assert!(super::encode_bfttf_slot(&[1, 2, 3]).is_err());
        assert!(super::encode_bfttf_slot(&[0; 7]).is_err());
        assert!(super::encode_bfttf_slot(&[0; 8]).is_ok());

        let key = super::BFTTF_ENCRYPTED_MAGIC ^ super::BFTTF_DECRYPTED_MAGIC;
        // Real on-disk `.bfttf` is big-endian (`[0x36, 0xF8, 0x1A, 0x1E, ...]`) encrypting a
        // TrueType prefix `[0x00, 0x01, 0x00, 0x00]`. Word 1 is byte-swapped without XORing.
        let word1_be: u32 = 0x1234_5678;
        let ttf_prefix_be: u32 = 0x0001_0000;
        let mut enc_bfttf = Vec::new();
        enc_bfttf.extend_from_slice(&super::BFTTF_ENCRYPTED_MAGIC.to_be_bytes());
        enc_bfttf.extend_from_slice(&word1_be.to_be_bytes());
        enc_bfttf.extend_from_slice(&(ttf_prefix_be ^ key).to_be_bytes());
        let (dec_slot, dec_len) = super::encode_bfttf_slot(&enc_bfttf).unwrap();
        assert_eq!(dec_len, 4);
        assert_eq!(&dec_slot[0..4], &PL_BFTTF_MAGIC);
        assert_eq!(&dec_slot[4..8], &word1_be.to_le_bytes());
        assert_eq!(&dec_slot[8..12], &[0x00, 0x01, 0x00, 0x00]);

        // Encrypted `.bfttf` magic with non-4-byte-multiple length must fail closed (never fall
        // through to the raw-TTF branch).
        let mut bad_enc_bfttf = enc_bfttf.clone();
        bad_enc_bfttf.push(0xAA);
        assert!(super::encode_bfttf_slot(&bad_enc_bfttf).is_err());

        let tmp = RunTempDir::new("w23c_pl_bounds");
        assert!(super::load_shared_font_image(Some(&tmp.0.join("missing"))).is_err());
        let empty_dir = tmp.0.join("empty_fonts");
        fs::create_dir_all(&empty_dir).unwrap();
        assert!(super::load_shared_font_image(Some(&empty_dir)).is_err());

        // 4 KiB slot alignment between font 0 and font 1 (`%` vs `/` and `+`).
        let align_dir = tmp.0.join("align_fonts");
        fs::create_dir_all(&align_dir).unwrap();
        fs::write(align_dir.join("FontStandard.bfttf"), b"HOSTFONT_W23C!!!").unwrap();
        let (_, align_regions) = super::load_shared_font_image(Some(&align_dir)).unwrap();
        let align_regions = align_regions.unwrap();
        assert_eq!(align_regions[0].offset, 8);
        assert_eq!(align_regions[1].offset, 0x1008);

        // Exact PL_SHARED_MEMORY_SIZE boundary succeeds; 1 byte over fails closed.
        let exact_dir = tmp.0.join("exact_fonts");
        fs::create_dir_all(&exact_dir).unwrap();
        let tail_bytes = (super::BUILTIN_TEXT_FONT.len() + 8).next_multiple_of(0x1000)
            + super::BUILTIN_EXTENSION_FONT.len()
            + 8;
        let slot0_aligned = (PL_SHARED_MEMORY_SIZE - tail_bytes) & !0xFFF;
        let exact_payload = slot0_aligned - 8;
        fs::write(
            exact_dir.join("FontStandard.bfttf"),
            vec![0x55_u8; exact_payload],
        )
        .unwrap();
        assert!(super::load_shared_font_image(Some(&exact_dir)).is_ok());
        fs::write(
            exact_dir.join("FontStandard.bfttf"),
            vec![0x55_u8; exact_payload + 1],
        )
        .unwrap();
        assert!(super::load_shared_font_image(Some(&exact_dir)).is_err());

        // Pre-read metadata guard rejects single files larger than PL_SHARED_MEMORY_SIZE before
        // allocating host RAM, while an exact PL_SHARED_MEMORY_SIZE file passes the pre-read check
        // and fails at total-image packing.
        let huge_path = exact_dir.join("FontStandard.bfttf");
        let huge_file = fs::File::create(&huge_path).unwrap();
        huge_file.set_len(PL_SHARED_MEMORY_SIZE as u64).unwrap();
        drop(huge_file);
        let err_at_cap = super::load_shared_font_image(Some(&exact_dir)).unwrap_err();
        assert!(err_at_cap.contains("exceed PL_SHARED_MEMORY_SIZE"));
        let huge_file = fs::File::create(&huge_path).unwrap();
        huge_file.set_len(PL_SHARED_MEMORY_SIZE as u64 + 1).unwrap();
        drop(huge_file);
        let err_over_cap = super::load_shared_font_image(Some(&exact_dir)).unwrap_err();
        assert!(err_over_cap.contains("is larger than PL_SHARED_MEMORY_SIZE"));
    }

    #[test]
    fn w23c_pl_shared_font_provisioning_synthetic_and_host_bfttf() {
        use std::path::Path;
        use std::rc::Rc;
        use viberden_hos::runner::{GuestRunnerEnv as _, MappingPublisher as _};
        use viberden_hos::services::pl::{
            PL_BFTTF_MAGIC, PL_LOAD_STATE_LOADED, PL_SHARED_MEMORY_SIZE,
        };

        let tmp = RunTempDir::new("w23c_pl_fonts");
        let host_font_dir = tmp.0.join("host_fonts");
        fs::create_dir_all(&host_font_dir).unwrap();
        fs::write(
            host_font_dir.join("FontStandard.bfttf"),
            b"HOSTFONT_W23C!!!",
        )
        .unwrap();

        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xC2; 0x20],
            include_mod0: true,
        })
        .unwrap();

        let verify_pl_boot = |font_dir: Option<&Path>,
                              expected_size: u32,
                              expected_payload: &[u8]| {
            run_with_single_host(TEST_DRAM_BYTES, |host| {
                let mut publisher = HostMappingPublisher::new(host.as_ref());
                let mut booted = super::boot_nro_guest_with_resources(
                    &nro_bytes,
                    Platform::Switch1,
                    DramLayout::Gb4,
                    TEST_DRAM_BYTES,
                    None,
                    Box::new(MemorySdFs::new()),
                    &mut publisher,
                    super::BootHostResources {
                        save_dir: None,
                        shared_font_dir: font_dir,
                        locale: None,
                        ..super::BootHostResources::default()
                    },
                )?;
                let pl_sess = open_service_via_sm_on_host(host, &mut booted, "pl:u");
                let f1 = build_cmif_frame(false, &[], &[], 1, &0_u32.to_le_bytes());
                let (rc1, _, _, raw1) = send_cmif_frame_on_host(host, &mut booted, pl_sess, &f1);
                assert_eq!(rc1, 0);
                assert_eq!(
                    u32::from_le_bytes(raw1[0..4].try_into().unwrap()),
                    PL_LOAD_STATE_LOADED
                );
                let f2 = build_cmif_frame(false, &[], &[], 2, &0_u32.to_le_bytes());
                let (_, _, _, raw2) = send_cmif_frame_on_host(host, &mut booted, pl_sess, &f2);
                assert_eq!(
                    u32::from_le_bytes(raw2[0..4].try_into().unwrap()),
                    expected_size
                );
                let f3 = build_cmif_frame(false, &[], &[], 3, &0_u32.to_le_bytes());
                let (_, _, _, raw3) = send_cmif_frame_on_host(host, &mut booted, pl_sess, &f3);
                let off = u32::from_le_bytes(raw3[0..4].try_into().unwrap());
                assert_eq!(off, 8);
                let f4 = build_cmif_frame(false, &[], &[], 4, &[]);
                let (rc4, copies, _, _) = send_cmif_frame_on_host(host, &mut booted, pl_sess, &f4);
                assert_eq!(rc4, 0);
                let map_va = booted.kernel.page_table().kernel_map_region().start.get() + 0x10_0000;
                let map_resp = booted.kernel.dispatch_svc(
                    booted.main_thread,
                    viberden_hos::svc::SvcRequest::MapSharedMemory {
                        handle: copies[0],
                        addr: GuestVAddr::new(map_va),
                        size: ByteLen::new(PL_SHARED_MEMORY_SIZE as u64),
                        permission: MemoryPermission::READ,
                    },
                    None,
                );
                assert!(map_resp.result.is_success());
                if let Some(batch) = map_resp.mapping_batch {
                    publisher.publish_batch(&batch).unwrap();
                }
                let mut env =
                    super::HostRunnerEnv::new(host, 19_200_000, Rc::new(RefCell::new(None)))
                        .unwrap();
                let mut header = [0_u8; 8];
                env.hle_memory()
                    .read_bytes(GuestVAddr::new(map_va), &mut header)
                    .unwrap();
                assert_eq!(&header[0..4], &PL_BFTTF_MAGIC);
                assert_eq!(&header[4..8], &expected_size.to_be_bytes());
                let mut payload = vec![0_u8; expected_payload.len()];
                env.hle_memory()
                    .read_bytes(GuestVAddr::new(map_va + u64::from(off)), &mut payload)
                    .unwrap();
                assert_eq!(payload.as_slice(), expected_payload);
                Ok(())
            })
            .unwrap();
        };

        verify_pl_boot(
            None,
            u32::try_from(super::BUILTIN_TEXT_FONT.len()).unwrap(),
            &super::BUILTIN_TEXT_FONT[..16],
        );
        verify_pl_boot(Some(&host_font_dir), 16, b"HOSTFONT_W23C!!!");

        let nro_path = tmp.0.join("pl_test.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();
        let out_syn = run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path.clone()),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
        )
        .unwrap();
        assert!(out_syn.text.contains("pl_shared_font=builtin"));

        let out_host = run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    shared_font_dir: Some(host_font_dir),
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
        )
        .unwrap();
        assert!(out_host.text.contains("pl_shared_font=host"));
    }

    #[cfg(feature = "dynarmic")]
    #[test]
    fn w23c_verify_base_honors_save_dir_and_shared_font_dir() {
        let tmp = RunTempDir::new("w23c_verify_base_res");
        let host_font_dir = tmp.0.join("host_fonts");
        fs::create_dir_all(&host_font_dir).unwrap();
        fs::write(
            host_font_dir.join("FontStandard.bfttf"),
            b"HOSTFONT_W23C!!!",
        )
        .unwrap();
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xC3; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let nro_path = tmp.0.join("verify_base_res.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();

        let save_dir = tmp.0.join("verify_base_saves");
        let out_verify = run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path.clone()),
                cpu: Some(CpuBackend::VerifyBase),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    save_dir: Some(save_dir.clone()),
                    shared_font_dir: Some(host_font_dir),
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
        )
        .unwrap();
        assert!(out_verify.text.contains("pl_shared_font=host"));
        assert!(
            save_dir.is_dir(),
            "verify-base must initialize --save-dir host root"
        );

        // Invalid `--shared-font-dir` must fail closed under `--cpu verify-base`.
        let bad_verify = run_nro(
            &RunArgs {
                target: RunTarget::Nro(nro_path),
                cpu: Some(CpuBackend::VerifyBase),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    shared_font_dir: Some(tmp.0.join("nonexistent_font_dir")),
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
        );
        assert!(bad_verify.is_err());
    }

    #[test]
    fn w24c_xci_boot_update_dlc_overlay_and_telemetry() {
        use viberden_hos::services::romfs::{RomFsEntry, RomFsView, build_romfs_image};

        let tmp = RunTempDir::new("w24c_xci_overlay");
        let header_key = [0x11_u8; 32];
        let keys_path = tmp.0.join("dummy.keys");
        fs::write(
            &keys_path,
            format!(
                "header_key = {}\nkey_area_key_application_00 = {}\n",
                "11".repeat(32),
                "22".repeat(16)
            ),
        )
        .unwrap();

        let npdm = build_synthetic_npdm_64bit(0x0100_0000_0000_24C0, 0x20_0000);
        // `mov x0, #0; svc #0x07` (ExitProcess)
        let base_code: Vec<u8> = [0xD280_0000_u32, 0xD400_00E1]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let upd_code: Vec<u8> = [0xD280_0020_u32, 0xD400_00E1]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let base_nso = build_uncompressed_nso(&base_code, &[], &[], 0);
        let upd_nso = build_uncompressed_nso(&upd_code, &[], &[], 0);
        let base_romfs = build_romfs_image(&[
            RomFsEntry {
                path: String::from("keep.txt"),
                data: b"BASE_KEEP".to_vec(),
            },
            RomFsEntry {
                path: String::from("cfg.bin"),
                data: b"BASE_V1".to_vec(),
            },
        ])
        .unwrap();
        let upd_romfs = build_romfs_image(&[
            RomFsEntry {
                path: String::from("cfg.bin"),
                data: b"UPDATE_V2".to_vec(),
            },
            RomFsEntry {
                path: String::from("added.txt"),
                data: b"PATCHED".to_vec(),
            },
        ])
        .unwrap();
        let dlc_romfs = build_romfs_image(&[RomFsEntry {
            path: String::from("dlc/item.dat"),
            data: b"DLC_ITEM".to_vec(),
        }])
        .unwrap();

        let xci_path = tmp.0.join("base.xci");
        fs::write(
            &xci_path,
            crate::inspect::tests::build_synthetic_nocrypto_xci(
                &npdm,
                &base_nso,
                Some(&base_romfs),
                header_key,
            ),
        )
        .unwrap();
        let upd_path = tmp.0.join("update.nsp");
        fs::write(
            &upd_path,
            crate::inspect::tests::build_synthetic_nocrypto_nsp(
                &npdm,
                &upd_nso,
                Some(&upd_romfs),
                header_key,
            ),
        )
        .unwrap();
        let dlc_path = tmp.0.join("dlc.nsp");
        fs::write(
            &dlc_path,
            crate::inspect::tests::build_synthetic_nocrypto_dlc_nsp(&dlc_romfs, header_key),
        )
        .unwrap();

        // Direct overlay helper check: `--dlc` fails closed (`#298 [B4]`) and is never merged into
        // the base program RomFS; `--update` alone updates `main`, overrides `cfg.bin`, adds
        // `added.txt`, and preserves `keep.txt`.
        let keys = super::load_keyset_from_path(&keys_path).unwrap();
        assert!(super::is_xci_container_file(&xci_path));
        assert!(!super::is_xci_container_file(&upd_path));
        let (base_prog, base_store) =
            super::extract_container_program_and_romfs(&xci_path, true, &keys).unwrap();
        let base_meta = base_prog
            .romfs_region
            .map(|r| (base_prog.program_nca_offset, r));
        let mut inp = super::ContainerOverlayInput {
            base_title_id: base_prog.title_id,
            base_container_path: &xci_path,
            base_romfs_meta: base_meta,
            update_path: Some(&upd_path),
            dlc_path: Some(&dlc_path),
            mod_dir: None,
            disabled_mods: &[],
            dram_bytes: TEST_DRAM_BYTES,
        };
        let dlc_err = super::apply_update_and_dlc_overlays(
            &inp,
            base_prog.exefs.clone(),
            base_store.clone(),
            &keys,
        )
        .err()
        .unwrap();
        assert!(
            dlc_err.contains("OpenDataStorageByDataId"),
            "expected fail-closed --dlc error, got {dlc_err}"
        );
        inp.dlc_path = None;
        let overlaid =
            super::apply_update_and_dlc_overlays(&inp, base_prog.exefs, base_store, &keys).unwrap();
        assert_eq!(overlaid.meta.update_title_id, Some(0x0100_0000_0000_0099));
        assert_eq!(overlaid.exefs.modules[0].bytes, upd_nso);
        let romfs = overlaid.romfs.unwrap();
        let mut raw_romfs = vec![0u8; usize::try_from(romfs.size()).unwrap()];
        romfs.read_at(0, &mut raw_romfs).unwrap();
        let view = RomFsView::parse(&raw_romfs).unwrap();
        assert_eq!(view.read_file("keep.txt").unwrap(), Some(&b"BASE_KEEP"[..]));
        assert_eq!(view.read_file("cfg.bin").unwrap(), Some(&b"UPDATE_V2"[..]));
        assert_eq!(view.read_file("added.txt").unwrap(), Some(&b"PATCHED"[..]));
        assert_eq!(view.read_file("dlc/item.dat").unwrap(), None);

        assert_w24c_e2e_xci_update_run(&tmp.0, xci_path, keys_path, upd_path);
    }

    fn assert_w24c_e2e_xci_update_run(
        tmp_dir: &std::path::Path,
        xci_path: PathBuf,
        keys_path: PathBuf,
        upd_path: PathBuf,
    ) {
        let log_path = tmp_dir.join("session.log");
        let out = run_nro_with_dram_override(
            &RunArgs {
                target: RunTarget::Xci {
                    xci_path,
                    keys_path: Some(keys_path),
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: true,
                log: RunLogArgs {
                    stats: Some(String::from("medium")),
                    log_file: Some(log_path.clone()),
                    update: Some(upd_path),
                    dlc: None,
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
            Some(TEST_DRAM_BYTES),
        )
        .unwrap();
        assert_eq!(out.exit_code, ExitCode::SUCCESS);
        for needle in [
            "\"pl_shared_font\":\"builtin\"",
            "\"update_title_id\":\"0x0100000000000099\"",
            "\"ssbo_probed_bytes\":0",
            "\"ssbo_alias_rejects\":0",
        ] {
            assert!(out.text.contains(needle), "missing {needle}");
        }
        let log_text = fs::read_to_string(&log_path).unwrap();
        for needle in [
            "[Log] pl_shared_font=builtin",
            "[Log] update_title_id=0x0100000000000099",
            "ssbo_probed_bytes=0 ssbo_alias_rejects=0",
        ] {
            assert!(log_text.contains(needle), "missing {needle}");
        }
    }

    #[test]
    fn w24c_xci_and_overlay_fail_closed_rejections() {
        let tmp = RunTempDir::new("w24c_xci_err");
        let header_key = [0x11_u8; 32];
        let keys_path = tmp.0.join("dummy.keys");
        fs::write(
            &keys_path,
            format!(
                "header_key = {}\nkey_area_key_application_00 = {}\n",
                "11".repeat(32),
                "22".repeat(16)
            ),
        )
        .unwrap();
        let npdm = build_synthetic_npdm_64bit(0x0100_0000_0000_24C0, 0x20_0000);
        let code: Vec<u8> = [0xD280_0000_u32, 0xD400_00E1]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let nso = build_uncompressed_nso(&code, &[], &[], 0);
        let xci_path = tmp.0.join("base.xci");
        fs::write(
            &xci_path,
            crate::inspect::tests::build_synthetic_nocrypto_xci(&npdm, &nso, None, header_key),
        )
        .unwrap();

        // Missing --keys, corrupt/truncated XCI, missing update, and missing DLC all fail closed.
        let run_case = |path: PathBuf, keys: Option<PathBuf>, log: RunLogArgs| {
            run_nro_with_dram_override(
                &RunArgs {
                    target: RunTarget::Xci {
                        xci_path: path,
                        keys_path: keys,
                    },
                    cpu: Some(CpuBackend::Interp),
                    sd_dir: None,
                    argv: None,
                    max_steps: Some(NonZeroU64::new(100).unwrap()),
                    platform: Some(Platform::Switch1),
                    platform_explicit: false,
                    no_config: false,
                    json: false,
                    log,
                },
                Ok(None),
                Some(TEST_DRAM_BYTES),
            )
        };
        assert!(run_case(xci_path.clone(), None, RunLogArgs::default()).is_err());
        let bad_xci = tmp.0.join("bad.xci");
        fs::write(&bad_xci, b"TRUNCATED_XCI").unwrap();
        assert!(run_case(bad_xci, Some(keys_path.clone()), RunLogArgs::default()).is_err());
        assert!(
            run_case(
                xci_path.clone(),
                Some(keys_path.clone()),
                RunLogArgs {
                    update: Some(tmp.0.join("missing_upd.nsp")),
                    ..RunLogArgs::default()
                },
            )
            .is_err()
        );
        let dlc_err = run_case(
            xci_path,
            Some(keys_path.clone()),
            RunLogArgs {
                dlc: Some(tmp.0.join("missing_dlc.nsp")),
                ..RunLogArgs::default()
            },
        )
        .unwrap_err();
        assert!(dlc_err.contains("OpenDataStorageByDataId"));

        // `is_xci_container_file` matches either `HEAD` magic (at 0x100 or Key Area 0x1100) OR
        // `.xci` extension, while excluding PFS0/META/NSO0 files even if `HEAD` appears at 0x100.
        assert!(super::is_xci_container_file(&tmp.0.join("nonexistent.xci")));
        let magic_only_path = tmp.0.join("cart.bin");
        let mut head_bytes = vec![0u8; 0x200];
        head_bytes[0x100..0x104].copy_from_slice(b"HEAD");
        fs::write(&magic_only_path, &head_bytes).unwrap();
        assert!(super::is_xci_container_file(&magic_only_path));
        let ka_magic_path = tmp.0.join("ka_cart.bin");
        let mut ka_bytes = vec![0u8; 0x1200];
        ka_bytes[0x1100..0x1104].copy_from_slice(b"HEAD");
        fs::write(&ka_magic_path, &ka_bytes).unwrap();
        assert!(super::is_xci_container_file(&ka_magic_path));
        let plain_bin = tmp.0.join("plain.bin");
        fs::write(&plain_bin, vec![0x55u8; 0x200]).unwrap();
        assert!(!super::is_xci_container_file(&plain_bin));
        for (idx, non_xci_magic) in [b"PFS0", b"META", b"NSO0"].iter().enumerate() {
            let p = tmp.0.join(format!("non_xci_{idx}.xci"));
            let mut buf = vec![0u8; 0x200];
            buf[0..4].copy_from_slice(*non_xci_magic);
            buf[0x100..0x104].copy_from_slice(b"HEAD");
            fs::write(&p, &buf).unwrap();
            assert!(!super::is_xci_container_file(&p));
        }

        // `apply_update_and_dlc_overlays` preserves 0-layer (`None`) and 1-layer passthrough
        // without invoking `OverlayRomFsStorage::new`.
        let keys = super::load_keyset_from_path(&keys_path).unwrap();
        let empty_exefs = viberden_hos::container::ExefsExtracted {
            npdm_bytes: Vec::new(),
            modules: Vec::new(),
        };
        let none_romfs = super::apply_update_and_dlc_overlays(
            &super::ContainerOverlayInput {
                base_title_id: 0x0100_0000_0000_24C0,
                base_container_path: &plain_bin,
                base_romfs_meta: None,
                update_path: None,
                dlc_path: None,
                mod_dir: None,
                disabled_mods: &[],
                dram_bytes: TEST_DRAM_BYTES,
            },
            empty_exefs.clone(),
            None,
            &keys,
        )
        .unwrap()
        .romfs;
        assert!(none_romfs.is_none());
        let raw_single: std::sync::Arc<dyn viberden_hos::services::VirtualStorage> =
            std::sync::Arc::new(viberden_hos::services::romfs::MemoryStorage::new(
                b"RAW".to_vec(),
            ));
        let single_romfs = super::apply_update_and_dlc_overlays(
            &super::ContainerOverlayInput {
                base_title_id: 0x0100_0000_0000_24C0,
                base_container_path: &plain_bin,
                base_romfs_meta: None,
                update_path: None,
                dlc_path: None,
                mod_dir: None,
                disabled_mods: &[],
                dram_bytes: TEST_DRAM_BYTES,
            },
            empty_exefs,
            Some(raw_single),
            &keys,
        )
        .unwrap()
        .romfs;
        assert_eq!(single_romfs.unwrap().size(), 3);
    }

    #[test]
    fn w25c_cli_nvdrv_kepler_compute_dispatch_and_periodic_stats_telemetry() {
        use std::sync::{Arc, Mutex};
        use viberden_gpu_core::maxwell::engine_compute::{QMD_WORDS, maxwell_compute_reg};
        use viberden_hos::ipc::IpcBridge as _;
        use viberden_hos::services::nvdrv::NvResult;

        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xC5; 0x20],
            include_mod0: true,
        })
        .unwrap();

        run_with_single_host(TEST_DRAM_BYTES, |host| {
            let mut publisher = HostMappingPublisher::new(host.as_ref());
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )?;
            let policies = PolicySet::resolve(&[], None).effective;
            let gpu_diag = super::attach_maxwell_gpu_backend_with_options(
                &booted.nvdrv_state,
                vec![Arc::clone(host)],
                &policies,
                false,
                None,
                viberden_session::ResolutionScale::Native,
                None,
                None,
                None,
                None,
            )?;

            let base_va = booted.plan.stack_base_va.get();
            let gpu_mem_guest_va = base_va + 0x1000;

            let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
            let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
            booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
            let tmem_obj = booted.kernel.create_event_object(false).unwrap();
            let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();
            let tls_va = booted.plan.tls_va;
            let mut client = NvDrvTestClient {
                booted: &mut booted,
                hle: host.open_producer_view(WriterId::HleService(0)).unwrap(),
                host_ops: SingleHostOps {
                    publisher: &mut publisher,
                },
                tls_alloc: viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1),
                nv_gh,
                a_addr: base_va,
                inline_addr: base_va + 0x400,
                b_addr: base_va + 0x800,
            };
            let (gpu_fd, gpu_base) =
                client.setup_gpu_channel_and_map(tmem_gh, gpu_mem_guest_va, 0x3000);

            // Page 0: minimal compute shader bundle (`EXIT`).
            let exit_insn: u64 = (0xE300u64 << 48) | (7u64 << 16) | 0x0F;
            let mut shader_bytes = Vec::with_capacity(32);
            shader_bytes.extend_from_slice(&0u64.to_le_bytes());
            for _ in 0..3 {
                shader_bytes.extend_from_slice(&exit_insn.to_le_bytes());
            }
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(gpu_mem_guest_va),
                    WriterId::HleService(0),
                    &shader_bytes,
                )
                .unwrap();

            // Page 1: minimal valid v0.6 QMD (1x1x1 grid, 1x1x1 block, program_offset = 0).
            let mut qmd = [0_u32; QMD_WORDS];
            qmd[12] = 1;
            qmd[13] = (1_u32 << 16) | 1;
            qmd[18] = (1_u32 << 16) | 0x06;
            qmd[19] = (1_u32 << 16) | 1;
            qmd[46] = 4_u32 << 24;
            let qmd_bytes: Vec<u8> = qmd.iter().flat_map(|w| w.to_le_bytes()).collect();
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(gpu_mem_guest_va + 0x1000),
                    WriterId::HleService(0),
                    &qmd_bytes,
                )
                .unwrap();

            // Page 2: pushbuffer binding class 0xB1C0 on subchannel 1 and launching QMD.
            let qmd_gpu_va = gpu_base + 0x1000;
            let hdr_inc = |subch: u32, method: u16, count: u32| -> u32 {
                (1u32 << 29) | (count << 16) | (subch << 13) | u32::from(method)
            };
            let pb_words: [u32; 9] = [
                hdr_inc(1, 0x0000, 1),
                0xB1C0,
                hdr_inc(1, maxwell_compute_reg::PROGRAM_REGION_BASE, 2),
                u32::try_from(gpu_base >> 32).unwrap(),
                gpu_base as u32,
                hdr_inc(1, maxwell_compute_reg::LAUNCH_DESC_ADDRESS, 1),
                u32::try_from(qmd_gpu_va >> 8).unwrap(),
                hdr_inc(1, maxwell_compute_reg::SEND_SIGNALING_PCAS_B, 1),
                maxwell_compute_reg::SEND_SIGNALING_PCAS_B_INVALIDATE
                    | maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
            ];
            assert_eq!(
                client.submit_words(
                    gpu_fd,
                    gpu_mem_guest_va + 0x2000,
                    gpu_base + 0x2000,
                    &pb_words
                ),
                NvResult::Success.as_u32()
            );

            let snap = super::snapshot_gpu_exec_diag(&gpu_diag);
            assert_eq!(snap.compute_dispatches, 1);

            // `24C [D5]`: PeriodicStatsState emits `compute_dispatches`, `ssbo_probed_bytes`, and
            // `ssbo_alias_rejects` in periodic `[Stats][gpu]` lines.
            let t0 = std::time::Instant::now();
            let sel = crate::session_log::resolve_log_selection(
                Some("medium"),
                None,
                Ok(viberden_policy::LogSelection::off()),
            )
            .unwrap();
            let log = Arc::new(Mutex::new(
                crate::session_log::SessionLogWriter::create(sel, None, None).unwrap(),
            ));
            let mut periodic = super::PeriodicStatsState::new(t0, sel);
            assert!(periodic.maybe_emit_at(
                t0 + std::time::Duration::from_secs(u64::from(sel.window_s())),
                viberden_hos::RunnerQuantumProgress {
                    total_steps: 10,
                    total_ticks: 100,
                    svc_breaks: 0,
                },
                &gpu_diag,
                &log,
            ));
            let tail = log.lock().unwrap().tail_lines(8);
            assert!(tail.iter().any(|l| {
                l.contains("compute_dispatches=1 ssbo_probed_bytes=0 ssbo_alias_rejects=0")
            }));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn w26c_update_title_id_check_mod_dir_and_display_locale_propagation() {
        use viberden_hos::services::{LANG_PT_BR, OperationMode, SystemRegionCode};
        use viberden_session::{DockedMode, SystemLanguage, SystemLocaleConfig, SystemRegion};

        // #298 D3: compatible title_id family check (low 12 bits differ; upper 52 bits match).
        assert!(super::is_compatible_update_title_id(
            0x0100_0000_0000_24C0,
            0x0100_0000_0000_24C8
        ));
        assert!(!super::is_compatible_update_title_id(
            0x0100_0000_0000_24C0,
            0x0100_0000_0000_34C8
        ));

        // Locale propagation to ServiceSet (pt-BR, Korea -> HongKongTaiwanKorea, Docked/Handheld).
        let mut sset = viberden_hos::services::ServiceSet::new();
        let locale_br_kr_hh = SystemLocaleConfig {
            language: SystemLanguage::BrazilianPortuguese,
            region: SystemRegion::Korea,
            time_zone: String::from("America/Sao_Paulo"),
            device_name: String::from("VibeRden"),
            docked_mode: DockedMode::Handheld,
            profile_name: String::from("VibeRden"),
        };
        super::apply_session_locale_to_services(&mut sset, &locale_br_kr_hh);
        {
            let app = sset.applet_state();
            let g = app.lock().unwrap();
            assert_eq!(g.desired_language, LANG_PT_BR);
            assert_eq!(g.operation_mode, OperationMode::Handheld);
        }
        let locale_docked = SystemLocaleConfig {
            docked_mode: DockedMode::Docked,
            ..locale_br_kr_hh.clone()
        };
        super::apply_session_locale_to_services(&mut sset, &locale_docked);
        {
            let app = sset.applet_state();
            let g = app.lock().unwrap();
            assert_eq!(g.operation_mode, OperationMode::Docked);
        }

        // Formatters for display & locale log lines + exhaustive 18-language mapping.
        for (idx, &lang) in SystemLanguage::ALL.iter().enumerate() {
            assert_eq!(
                super::system_language_to_hos_code(lang),
                viberden_hos::services::AVAILABLE_LANGUAGE_CODES
                    .get(idx)
                    .copied()
                    .unwrap_or(viberden_hos::services::LANG_EN_US)
            );
        }
        let disp_line = super::format_display_config_log(
            &viberden_session::DisplayConfig::default(),
            viberden_policy::PresentFilterMode::Nearest,
        );
        assert!(disp_line.contains("filter=nearest"));
        assert!(disp_line.contains("scale=1x"));
        let loc_line = super::format_locale_config_log(&locale_br_kr_hh);
        assert!(loc_line.contains("language=brazilian_portuguese"));
        assert!(loc_line.contains("region=korea"));
        assert!(loc_line.contains("timezone=America/Sao_Paulo"));
        assert!(loc_line.contains("mode=handheld"));

        // Incompatible --update title_id fails closed in apply_update_and_dlc_overlays.
        let tmp = RunTempDir::new("w26c_upd_mod");
        let header_key = [0x11_u8; 32];
        let keys_path = tmp.0.join("dummy.keys");
        fs::write(
            &keys_path,
            format!(
                "header_key = {}\nkey_area_key_application_00 = {}\n",
                "11".repeat(32),
                "22".repeat(16)
            ),
        )
        .unwrap();
        let base_tid = 0x0100_0000_0000_0099_u64;
        let bad_upd_tid = 0x0100_0000_0000_9998_u64;
        let base_npdm = build_synthetic_npdm_64bit(base_tid, 0x20_0000);
        let bad_upd_npdm = build_synthetic_npdm_64bit(bad_upd_tid, 0x20_0000);
        let code: Vec<u8> = [0xD280_0000_u32, 0xD400_00E1]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let nso = build_uncompressed_nso(&code, &[], &[], 0);
        let base_xci = tmp.0.join("base.xci");
        let bad_upd_nsp = tmp.0.join("bad_upd.nsp");
        fs::write(
            &base_xci,
            crate::inspect::tests::build_synthetic_nocrypto_xci(&base_npdm, &nso, None, header_key),
        )
        .unwrap();
        fs::write(
            &bad_upd_nsp,
            crate::inspect::tests::build_synthetic_nocrypto_nsp_with_title_id(
                bad_upd_tid,
                &bad_upd_npdm,
                &nso,
                None,
                header_key,
            ),
        )
        .unwrap();
        let keys = super::load_keyset_from_path(&keys_path).unwrap();
        let (base_prog, base_store) =
            super::extract_container_program_and_romfs(&base_xci, true, &keys).unwrap();
        let err = super::apply_update_and_dlc_overlays(
            &super::ContainerOverlayInput {
                base_title_id: base_prog.title_id,
                base_container_path: &base_xci,
                base_romfs_meta: None,
                update_path: Some(&bad_upd_nsp),
                dlc_path: None,
                mod_dir: None,
                disabled_mods: &[],
                dram_bytes: TEST_DRAM_BYTES,
            },
            base_prog.exefs,
            base_store,
            &keys,
        )
        .err()
        .unwrap();
        assert!(
            err.contains("incompatible `--update` title_id"),
            "err={err}"
        );

        assert_w26c_e2e_mod_nand_gpu_and_present_filter(
            &tmp.0,
            base_tid,
            base_xci,
            keys_path,
            locale_br_kr_hh,
        );
        let _ = SystemRegionCode::HongKongTaiwanKorea;
    }

    fn assert_w26c_e2e_mod_nand_gpu_and_present_filter(
        tmp_dir: &std::path::Path,
        base_tid: u64,
        base_xci: PathBuf,
        keys_path: PathBuf,
        locale_br_kr_hh: viberden_session::SystemLocaleConfig,
    ) {
        let mod_root = tmp_dir.join("mods");
        let mod_exefs = mod_root
            .join(format!("{base_tid:016X}"))
            .join("01_nop")
            .join("exefs");
        fs::create_dir_all(&mod_exefs).unwrap();
        fs::write(mod_exefs.join("main.pchtxt"), "@enabled\n").unwrap();
        let nand_root = tmp_dir.join("nand");
        fs::create_dir_all(&nand_root).unwrap();
        let log_path = tmp_dir.join("w26c.log");
        let mut locale_br_kr_hh = locale_br_kr_hh;
        locale_br_kr_hh.time_zone = String::from("Auto");
        let disp_bilinear = viberden_session::DisplayConfig {
            present_filter: viberden_policy::PresentFilterMode::Bilinear,
            ..viberden_session::DisplayConfig::default()
        };
        let out = run_nro_with_dram_override(
            &RunArgs {
                target: RunTarget::Xci {
                    xci_path: base_xci.clone(),
                    keys_path: Some(keys_path.clone()),
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    log_file: Some(log_path.clone()),
                    mod_dir: Some(mod_root),
                    present_filter_explicit: true,
                    display: disp_bilinear,
                    locale: locale_br_kr_hh,
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
            Some(TEST_DRAM_BYTES),
        )
        .unwrap();
        assert_eq!(out.exit_code, ExitCode::SUCCESS);
        assert!(out.text.contains("mods: mods_loaded=1"));
        let log_txt = fs::read_to_string(&log_path).unwrap();
        assert!(log_txt.contains("present_filter=bilinear"));
        assert!(log_txt.contains("[Log] display: filter=bilinear"));
        assert!(log_txt.contains("[Log] locale: language=brazilian_portuguese region=korea"));
        assert!(log_txt.contains("[Log] mods: mods_loaded=1"));

        let mut base_run = RunArgs {
            target: RunTarget::Xci {
                xci_path: base_xci,
                keys_path: Some(keys_path),
            },
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(50).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        assert_unconsumed_headless_flags_fail_closed(&mut base_run, nand_root);

        // `#315 [B3]`: `nearest` is NOT wired in headless `viberden-cli run` (without `--frame-tcp`),
        // so both `--present-filter nearest` and `VIBERDEN_POLICY="present_filter=nearest"` must fail closed.
        base_run.log.present_filter_explicit = true;
        base_run.log.display.present_filter = viberden_policy::PresentFilterMode::Nearest;
        assert!(
            run_nro(&base_run, Ok(None))
                .unwrap_err()
                .contains("--present-filter nearest")
        );
        assert!(
            resolve_run_config(&base_run, Ok(None))
                .unwrap_err()
                .contains("present_filter=nearest")
        );

        base_run.log.display.present_filter = viberden_policy::PresentFilterMode::Bilinear;
        let combined_res =
            resolve_run_config(&base_run, Ok(Some(String::from("memory_layout=4gb")))).unwrap();
        assert_eq!(
            combined_res.policies.present_filter_mode(),
            viberden_policy::PresentFilterMode::Bilinear
        );
        assert_eq!(
            combined_res.policies.memory_layout_mode(),
            viberden_policy::MemoryLayoutMode::Gb4
        );
        assert_eq!(
            resolve_run_config(&base_run, Ok(Some(String::from("   "))))
                .unwrap()
                .policies
                .present_filter_mode(),
            viberden_policy::PresentFilterMode::Bilinear
        );
        assert!(
            resolve_run_config(&base_run, Ok(Some(String::from("present_filter=nearest"))))
                .unwrap_err()
                .contains("conflicting present filter")
        );
        base_run.log.present_filter_explicit = false;
        assert!(
            resolve_run_config(&base_run, Ok(Some(String::from("present_filter=nearest"))))
                .unwrap_err()
                .contains("present_filter=nearest")
        );
    }

    fn assert_unconsumed_headless_flags_fail_closed(base_run: &mut RunArgs, nand_root: PathBuf) {
        // `--gpu` with non-existent adapter fails closed via real Vulkan adapter enumeration.
        base_run.log.gpu = Some(String::from("NonExistentGpuAdapter9999"));
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("--gpu NonExistentGpuAdapter9999")
        );
        base_run.log.gpu = None;

        // Non-native `--resolution-scale` fails closed until scaled raw RT transfers land.
        base_run.log.display.resolution_scale = viberden_session::ResolutionScale::Double;
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("--resolution-scale 2x")
        );
        base_run.log.display.resolution_scale = viberden_session::ResolutionScale::Native;

        base_run.log.nand_dir = Some(nand_root);
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("bis_nand_mount")
        );
        base_run.log.nand_dir = None;

        for bad_filter in [
            viberden_policy::PresentFilterMode::Nearest,
            viberden_policy::PresentFilterMode::Fsr1,
        ] {
            base_run.log.display.present_filter = bad_filter;
            assert!(
                run_nro(base_run, Ok(None))
                    .unwrap_err()
                    .contains("present_pipeline")
            );
        }
        base_run.log.display.present_filter = viberden_policy::PresentFilterMode::Bilinear;

        base_run.log.display.present_aa = viberden_session::PresentAaMode::Fxaa;
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("--present-aa")
        );
        base_run.log.display.present_aa = viberden_session::PresentAaMode::None;

        base_run.log.fsr_sharpness_explicit = true;
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("--fsr-sharpness")
        );
        base_run.log.fsr_sharpness_explicit = false;
        base_run.log.display.fsr_sharpness_percent = 50;
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("--fsr-sharpness")
        );
        base_run.log.display.fsr_sharpness_percent =
            viberden_session::DEFAULT_FSR_SHARPNESS_PERCENT;

        base_run.log.display.vsync = viberden_session::VSyncMode::Mailbox;
        assert!(run_nro(base_run, Ok(None)).unwrap_err().contains("--vsync"));
        base_run.log.display.vsync = viberden_session::VSyncMode::Fifo;

        base_run.log.display.aspect_ratio = viberden_session::AspectRatioMode::Force4x3;
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("--aspect-ratio")
        );
        base_run.log.display.aspect_ratio = viberden_session::AspectRatioMode::Default16x9;

        base_run.log.speed_limit_explicit = true;
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("frame_pacer")
        );
        base_run.log.speed_limit_explicit = false;
        base_run.log.display.speed_limiter.limit_percent = 120;
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("frame_pacer")
        );
        base_run.log.display.speed_limiter.limit_percent = 100;

        base_run.log.locale.time_zone = String::from("America/Sao_Paulo");
        assert!(
            run_nro(base_run, Ok(None))
                .unwrap_err()
                .contains("time_service")
        );
        base_run.log.locale.time_zone = String::from("Auto");

        for unsupported_policy in ["present_filter=fsr1", "present_filter=bicubic"] {
            assert!(
                run_nro(base_run, Ok(Some(String::from(unsupported_policy))))
                    .unwrap_err()
                    .contains("VIBERDEN_POLICY: present_filter=")
            );
        }
    }

    #[test]
    fn w26c_run_guest_image_respects_custom_dram_bytes() {
        let tiny_args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("tiny.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(10).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs::default(),
        };
        let (tiny_nro, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x26; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let tiny_res = resolve_run_config(&tiny_args, Ok(None)).unwrap();
        assert!(
            super::run_nro_bytes(
                &tiny_args,
                &tiny_res,
                &tiny_nro,
                Box::new(MemorySdFs::new()),
                "<mem>",
                0
            )
            .is_err()
        );
    }

    #[test]
    fn w26e_cli_nvdrv_fermi2d_blit_and_diag_telemetry() {
        use std::sync::Arc;
        use viberden_gpu_core::maxwell::fermi2d_reg;
        use viberden_hos::ipc::IpcBridge as _;
        use viberden_hos::services::nvdrv::NvResult;

        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x2E; 0x20],
            include_mod0: true,
        })
        .unwrap();

        run_with_single_host(TEST_DRAM_BYTES, |host| {
            let mut publisher = HostMappingPublisher::new(host.as_ref());
            let mut booted = boot_nro_guest(
                &nro_bytes,
                Platform::Switch1,
                DramLayout::Gb4,
                TEST_DRAM_BYTES,
                None,
                Box::new(MemorySdFs::new()),
                &mut publisher,
            )?;
            let policies = PolicySet::resolve(&[], None).effective;
            let gpu_diag = super::attach_maxwell_gpu_backend_with_options(
                &booted.nvdrv_state,
                vec![Arc::clone(host)],
                &policies,
                false,
                None,
                viberden_session::ResolutionScale::Native,
                None,
                None,
                None,
                None,
            )?;

            let base_va = booted.plan.stack_base_va.get();
            let gpu_mem_guest_va = base_va + 0x1000;
            let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
            let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
            booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
            let tmem_obj = booted.kernel.create_event_object(false).unwrap();
            let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();
            let tls_va = booted.plan.tls_va;
            let mut client = NvDrvTestClient {
                booted: &mut booted,
                hle: host.open_producer_view(WriterId::HleService(0)).unwrap(),
                host_ops: SingleHostOps {
                    publisher: &mut publisher,
                },
                tls_alloc: viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(tls_va, 1),
                nv_gh,
                a_addr: base_va,
                inline_addr: base_va + 0x400,
                b_addr: base_va + 0x800,
            };
            let (gpu_fd, gpu_base) =
                client.setup_gpu_channel_and_map(tmem_gh, gpu_mem_guest_va, 0x3000);

            // Page 0: 2x2 RGBA8 source pattern; Page 1: zeroed 2x2 destination.
            let src_pixels: [u8; 16] = [
                0x11, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0xFF, 0x77, 0x88, 0x99, 0xFF, 0xAA, 0xBB,
                0xCC, 0xFF,
            ];
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(gpu_mem_guest_va),
                    WriterId::HleService(0),
                    &src_pixels,
                )
                .unwrap();
            client
                .hle
                .write_bytes(
                    GuestVAddr::new(gpu_mem_guest_va + 0x1000),
                    WriterId::HleService(0),
                    &[0_u8; 16],
                )
                .unwrap();

            // Page 2: Fermi2D (0x902D) pitch-to-pitch 2x2 SrcCopy blit on subchannel 3.
            let src_gpu = gpu_base;
            let dst_gpu = gpu_base + 0x1000;
            let hdr_inc = |subch: u32, method: u16, count: u32| -> u32 {
                (1_u32 << 29) | (count << 16) | (subch << 13) | u32::from(method)
            };
            let mut pb = Vec::new();
            pb.extend_from_slice(&[hdr_inc(3, 0x0000, 1), 0x902D]);
            pb.push(hdr_inc(3, fermi2d_reg::DST_BASE, 10));
            pb.extend_from_slice(&[
                0xD5,
                1,
                0,
                1,
                0,
                8,
                2,
                2,
                u32::try_from(dst_gpu >> 32).unwrap(),
                dst_gpu as u32,
            ]);
            pb.push(hdr_inc(3, fermi2d_reg::SRC_BASE, 10));
            pb.extend_from_slice(&[
                0xD5,
                1,
                0,
                1,
                0,
                8,
                2,
                2,
                u32::try_from(src_gpu >> 32).unwrap(),
                src_gpu as u32,
            ]);
            pb.extend_from_slice(&[hdr_inc(3, fermi2d_reg::OPERATION, 1), 3]);
            pb.push(hdr_inc(3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 12));
            pb.extend_from_slice(&[0, 0, 2, 2, 0, 1, 0, 1, 0, 0, 0, 0]);

            assert_eq!(
                client.submit_words(gpu_fd, gpu_mem_guest_va + 0x2000, gpu_base + 0x2000, &pb,),
                NvResult::Success.as_u32()
            );

            let mut dst_readback = [0_u8; 16];
            client
                .hle
                .read_bytes(
                    GuestVAddr::new(gpu_mem_guest_va + 0x1000),
                    &mut dst_readback,
                )
                .unwrap();
            assert_eq!(dst_readback, src_pixels);
            let snap = super::snapshot_gpu_exec_diag(&gpu_diag);
            assert_eq!(snap.blits_2d, 1);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn w27c_frame_stream_present_pass_executor_and_nvdec_vic_telemetry() {
        use std::io::Read as _;
        use std::net::TcpListener;

        // 1. Pure display_uses_present_pass_chain classification across all 4 triggers.
        let base_disp = viberden_session::DisplayConfig::default();
        assert!(!super::display_uses_present_pass_chain(&base_disp));
        let mut d_near = base_disp;
        d_near.present_filter = viberden_policy::PresentFilterMode::Nearest;
        assert!(!super::display_uses_present_pass_chain(&d_near));
        let mut d_fsr = base_disp;
        d_fsr.present_filter = viberden_policy::PresentFilterMode::Fsr1;
        assert!(super::display_uses_present_pass_chain(&d_fsr));
        let mut d_aa = base_disp;
        d_aa.present_aa = viberden_session::PresentAaMode::Fxaa;
        assert!(super::display_uses_present_pass_chain(&d_aa));
        let mut d_aspect = base_disp;
        d_aspect.aspect_ratio = viberden_session::AspectRatioMode::Force4x3;
        assert!(super::display_uses_present_pass_chain(&d_aspect));
        let mut d_sharp = base_disp;
        d_sharp.fsr_sharpness_percent = 50;
        assert!(super::display_uses_present_pass_chain(&d_sharp));

        // 2. validate_headless_run_options unlocks filter/AA/sharpness/aspect ONLY when --frame-tcp is active.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut stream_run = RunArgs {
            target: RunTarget::Nro(PathBuf::from("dummy.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(10).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                frame_tcp: Some(addr),
                fsr_sharpness_explicit: true,
                display: viberden_session::DisplayConfig {
                    present_filter: viberden_policy::PresentFilterMode::Fsr1,
                    present_aa: viberden_session::PresentAaMode::Fxaa,
                    fsr_sharpness_percent: 60,
                    aspect_ratio: viberden_session::AspectRatioMode::Force4x3,
                    ..viberden_session::DisplayConfig::default()
                },
                ..RunLogArgs::default()
            },
        };
        assert!(super::validate_headless_run_options(&stream_run).is_ok());
        // `[B1]`: resolve_run_config accepts all 6 present filters with --frame-tcp (CLI or env)
        // and rejects non-default filters without --frame-tcp.
        for mode in [
            viberden_policy::PresentFilterMode::Bilinear,
            viberden_policy::PresentFilterMode::Nearest,
            viberden_policy::PresentFilterMode::Bicubic,
            viberden_policy::PresentFilterMode::Lanczos,
            viberden_policy::PresentFilterMode::ScaleForce,
            viberden_policy::PresentFilterMode::Fsr1,
        ] {
            let mut r = stream_run.clone();
            r.log.present_filter_explicit = true;
            r.log.display.present_filter = mode;
            assert_eq!(
                resolve_run_config(&r, Ok(None))
                    .unwrap()
                    .policies
                    .present_filter_mode(),
                mode
            );
        }
        let mut env_stream = stream_run.clone();
        env_stream.log.present_filter_explicit = false;
        env_stream.log.display = viberden_session::DisplayConfig::default();
        assert_eq!(
            resolve_run_config(&env_stream, Ok(Some(String::from("present_filter=fsr1"))))
                .unwrap()
                .policies
                .present_filter_mode(),
            viberden_policy::PresentFilterMode::Fsr1
        );
        let mut env_headless = env_stream.clone();
        env_headless.log.frame_tcp = None;
        for env_val in ["present_filter=fsr1", "present_filter=nearest"] {
            assert!(resolve_run_config(&env_headless, Ok(Some(String::from(env_val)))).is_err());
        }
        // Even with --frame-tcp, unconsumed --vsync stays fail-closed.
        stream_run.log.display.vsync = viberden_session::VSyncMode::Immediate;
        assert!(super::validate_headless_run_options(&stream_run).is_err());
        stream_run.log.display.vsync = viberden_session::VSyncMode::Fifo;

        // 3. Live Vulkan PresentPassExecutor wired into LiveInputHub::open_with_filter & send_present_frame.
        //    Without --frame-tcp, LiveInputHub::open must NOT spawn PresentPassExecutor.
        let no_tcp_hub = super::LiveInputHub::open(&RunLogArgs {
            gamepad: Some(crate::gamepad::GamepadSelection::Auto),
            display: d_fsr,
            ..RunLogArgs::default()
        })
        .unwrap()
        .unwrap();
        assert!(no_tcp_hub.present_pipeline.is_none());

        let accept_thread = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .unwrap();
            let mut hdr_buf = [0u8; crate::frame_stream::VRFR_HEADER_SIZE];
            sock.read_exact(&mut hdr_buf)?;
            let mut payload = vec![0u8; 16 * 16 * 4];
            sock.read_exact(&mut payload)?;
            Ok::<Vec<u8>, std::io::Error>(payload)
        });
        // Prove `VIBERDEN_POLICY=present_filter=fsr1` propagates into LiveInputHub even when
        // `args.log.display.present_filter` stayed at default Bilinear (`[B1]`).
        let mut env_log = stream_run.log.clone();
        env_log.display.present_filter = viberden_policy::PresentFilterMode::Bilinear;
        let mut hub = super::LiveInputHub::open_with_filter(
            &env_log,
            viberden_policy::PresentFilterMode::Fsr1,
        )
        .unwrap()
        .unwrap();
        let worker_alive = std::sync::Arc::clone(
            &hub.present_pipeline
                .as_ref()
                .expect("present_pipeline active")
                .worker_alive,
        );
        assert!(worker_alive.load(Ordering::Acquire));
        let white_16x16 = vec![255u8; 16 * 16 * 4];
        hub.send_present_frame(16, 16, &white_16x16, 1, 10, 1, 1);
        let received = accept_thread.join().unwrap().unwrap();
        let diag = hub.frame_stream_diagnostics();
        assert_eq!(diag.frames_sent, 1);
        assert_eq!(diag.frame_decode_errors, 0);
        let center_off = (8 * 16 + 8) * 4;
        assert!(received[center_off] > 200 && received[center_off + 3] == 255);
        drop(hub);
        assert!(!worker_alive.load(Ordering::Acquire));

        // 4. snapshot_gpu_exec_diag_with_nvdrv forwards GPU + NVDEC/VIC counters from NvDrvState.
        let nvdrv_state = std::sync::Arc::new(std::sync::Mutex::new(
            viberden_hos::services::nvdrv::NvDrvState::new(),
        ));
        let gpu_diag = std::sync::Arc::new(std::sync::Mutex::new(
            super::CliGpuExecDiagnostics::new(false),
        ));
        gpu_diag.lock().unwrap().draws_3d = 7;
        let snap0 = super::snapshot_gpu_exec_diag_with_nvdrv(&gpu_diag, &nvdrv_state);
        assert_eq!(snap0.draws_3d, 7);
        assert_eq!(
            (
                snap0.nvdec_submits,
                snap0.nvdec_errors,
                snap0.vic_submits,
                snap0.vic_errors
            ),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn w27c_replay_resolution_scale_and_gpu_filter() {
        let replay_tmp = RunTempDir::new("w27c_replay_opts");
        let base_replay = crate::args::ReplayArgs {
            input: crate::args::TraceInput::SyntheticClearQuad {
                frames: std::num::NonZeroU32::new(1).unwrap(),
                width: std::num::NonZeroU32::new(16).unwrap(),
                height: std::num::NonZeroU32::new(16).unwrap(),
            },
            out_dir: replay_tmp.0.join("out_ok"),
            frame_limit: None,
            validation: false,
            record: None,
            gpu: None,
            resolution_scale: viberden_session::ResolutionScale::Native,
        };
        let ok_rep = crate::replay::run_replay(&base_replay, Ok(None)).unwrap();
        assert!(ok_rep.contains("frames: 1"), "rep={ok_rep}");
        let mut bad_scale = base_replay.clone();
        bad_scale.out_dir = replay_tmp.0.join("out_scale");
        bad_scale.resolution_scale = viberden_session::ResolutionScale::Double;
        assert!(
            crate::replay::run_replay(&bad_scale, Ok(None))
                .unwrap_err()
                .contains("--resolution-scale 2x")
        );
        let mut bad_gpu = base_replay;
        bad_gpu.out_dir = replay_tmp.0.join("out_gpu");
        bad_gpu.gpu = Some(String::from("NonExistentGpuAdapter9999"));
        assert!(crate::replay::run_replay(&bad_gpu, Ok(None)).is_err());

        // `[B3]`: Maxwell GPFIFO trace with zero 3D ops (Present-only) still fails closed on
        // `--resolution-scale 2x` and `--gpu NonExistentGpuAdapter9999` before lazy sink init.
        let mut rec = viberden_gpu_core::replay::LiveTraceRecorder::new(
            viberden_gpu_core::VrTraceMetadata {
                title_id: viberden_types::TitleId::new(0x0100_0000_0000_27C0),
                platform: Platform::Switch1,
                trace_revision: 1,
                producer_build: String::from("test"),
                memory_layout: String::from("4gb"),
                effective_policies: String::from("present_filter=bilinear"),
                surface_width: 2,
                surface_height: 2,
            },
            viberden_gpu_core::VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        let sp = rec.primary_space();
        rec.record_present(viberden_gpu_core::PresentLayer {
            backing: viberden_gpu_core::SurfaceBacking::GpuVirtual {
                address_space: sp,
                gpu_va: viberden_types::GpuVAddr::new(0x1000),
            },
            layout: viberden_gpu_core::SurfaceMemoryLayout::Linear { stride_bytes: 8 },
            width: 2,
            height: 2,
            format: viberden_gpu_core::PixelFormat::Rgba8Unorm,
            crop: viberden_gpu_core::SurfaceRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            },
            transform: viberden_gpu_core::PresentTransform::Identity,
        });
        let maxwell_doc = rec.finish().unwrap();
        let maxwell_path = replay_tmp.0.join("no3d_maxwell.vrtrace");
        fs::write(
            &maxwell_path,
            viberden_gpu_core::encode_trace(
                &maxwell_doc,
                viberden_gpu_core::VrTraceCodec::Lz4Chunks,
                &viberden_gpu_core::VrTraceLimits::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let maxwell_scale = crate::args::ReplayArgs {
            input: crate::args::TraceInput::File(maxwell_path.clone()),
            out_dir: replay_tmp.0.join("mw_scale"),
            frame_limit: None,
            validation: false,
            record: None,
            gpu: None,
            resolution_scale: viberden_session::ResolutionScale::Double,
        };
        assert!(
            crate::replay::run_replay(&maxwell_scale, Ok(None))
                .unwrap_err()
                .contains("--resolution-scale 2x")
        );
        let maxwell_gpu = crate::args::ReplayArgs {
            input: crate::args::TraceInput::File(maxwell_path),
            out_dir: replay_tmp.0.join("mw_gpu"),
            frame_limit: None,
            validation: false,
            record: None,
            gpu: Some(String::from("NonExistentGpuAdapter9999")),
            resolution_scale: viberden_session::ResolutionScale::Native,
        };
        assert!(crate::replay::run_replay(&maxwell_gpu, Ok(None)).is_err());
    }

    #[test]
    fn w27f_cli_nvdrv_pipeline_cache_cold_save_and_warm_reload_diag() {
        use std::sync::Arc;
        use viberden_gpu_core::maxwell::maxwell3d_reg;
        use viberden_hos::ipc::IpcBridge as _;
        use viberden_hos::services::nvdrv::NvResult;

        let dir =
            std::env::temp_dir().join(format!("viberden_w27f_cli_pcache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sd_dir = dir.join("guest_sd");
        let host_cache_root = dir.join("host_private_cache");
        std::fs::create_dir_all(&sd_dir).unwrap();
        // Guest writes a poisoned `.viberden-cache/maxwell3d.vkcache` via HostSdFs inside `sd_dir`:
        // host-private cache resolution MUST stay completely outside `sd_dir` and never load it!
        let mut host_sd = crate::host_sd_fs::HostSdFs::new(&sd_dir).unwrap();
        let cache_dir_sd =
            viberden_hos::services::sd_fs::NormalizedSdPath::parse_str("/.viberden-cache").unwrap();
        let cache_file_sd = viberden_hos::services::sd_fs::NormalizedSdPath::parse_str(
            "/.viberden-cache/maxwell3d.vkcache",
        )
        .unwrap();
        host_sd.create_dir(&cache_dir_sd).unwrap();
        host_sd.create_file(&cache_file_sd, 20).unwrap();
        let file_h = host_sd
            .open_file(
                &cache_file_sd,
                viberden_hos::services::sd_fs::SdOpenMode::from_raw(0x3).unwrap(),
            )
            .unwrap();
        host_sd
            .write_file(file_h, 0, b"GUEST_POISONED_VBPCA", false)
            .unwrap();
        host_sd.close_file(file_h);
        let cache_path =
            super::resolve_private_pipeline_cache_path(&sd_dir, &[], &host_cache_root).unwrap();
        assert!(!cache_path.starts_with(&sd_dir));

        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0x2F; 0x20],
            include_mod0: true,
        })
        .unwrap();

        let run_once = |path: PathBuf| -> super::CliGpuExecDiagnostics {
            run_with_single_host(TEST_DRAM_BYTES, |host| {
                let mut publisher = HostMappingPublisher::new(host.as_ref());
                let mut booted = boot_nro_guest(
                    &nro_bytes,
                    Platform::Switch1,
                    DramLayout::Gb4,
                    TEST_DRAM_BYTES,
                    None,
                    Box::new(MemorySdFs::new()),
                    &mut publisher,
                )?;
                let policies = PolicySet::resolve(&[], None).effective;
                let gpu_diag = super::attach_maxwell_gpu_backend_with_options(
                    &booted.nvdrv_state,
                    vec![Arc::clone(host)],
                    &policies,
                    false,
                    None,
                    viberden_session::ResolutionScale::Native,
                    Some(path),
                    None,
                    None,
                    None,
                )?;
                let base_va = booted.plan.stack_base_va.get();
                let gpu_mem_guest_va = base_va + 0x1000;
                let nv_obj = booted.kernel.create_ipc_session("nvdrv").unwrap();
                let nv_gh = booted.kernel.insert_ipc_handle(nv_obj).unwrap().raw();
                booted.ipc.attach_port_session(nv_obj, "nvdrv").unwrap();
                let tmem_obj = booted.kernel.create_event_object(false).unwrap();
                let tmem_gh = booted.kernel.insert_ipc_handle(tmem_obj).unwrap().raw();
                let tls_va = booted.plan.tls_va;
                let mut client = NvDrvTestClient {
                    booted: &mut booted,
                    hle: host.open_producer_view(WriterId::HleService(0)).unwrap(),
                    host_ops: SingleHostOps {
                        publisher: &mut publisher,
                    },
                    tls_alloc: viberden_hos::svc_abi::TlsSlotAllocator::with_initial_page(
                        tls_va, 1,
                    ),
                    nv_gh,
                    a_addr: base_va,
                    inline_addr: base_va + 0x400,
                    b_addr: base_va + 0x800,
                };
                let (gpu_fd, gpu_base) =
                    client.setup_gpu_channel_and_map(tmem_gh, gpu_mem_guest_va, 0x3000);
                let rt_gpu = gpu_base;
                let hdr_inc = |subch: u32, method: u16, count: u32| -> u32 {
                    (1_u32 << 29) | (count << 16) | (subch << 13) | u32::from(method)
                };
                let mut pb = Vec::new();
                pb.extend_from_slice(&[hdr_inc(0, 0x0000, 1), 0xB197]);
                pb.push(hdr_inc(0, maxwell3d_reg::RT_BASE, 7));
                pb.extend_from_slice(&[
                    u32::try_from(rt_gpu >> 32).unwrap(),
                    rt_gpu as u32,
                    16, // linear pitch for 4x4 RGBA8
                    4,
                    0xD5, // A8B8G8R8_UNORM
                    0x10, // Linear layout
                    1,
                ]);
                pb.push(hdr_inc(0, maxwell3d_reg::CLEAR_COLOR_BASE, 4));
                pb.extend_from_slice(&[
                    0.0_f32.to_bits(),
                    1.0_f32.to_bits(),
                    0.0_f32.to_bits(),
                    1.0_f32.to_bits(),
                ]);
                pb.extend_from_slice(&[hdr_inc(0, maxwell3d_reg::CLEAR_SURFACE, 1), 0x3C]);
                assert_eq!(
                    client.submit_words(gpu_fd, gpu_mem_guest_va + 0x1000, gpu_base + 0x1000, &pb,),
                    NvResult::Success.as_u32()
                );
                super::detach_gpu_backend_from_nvdrv(&booted.nvdrv_state);
                Ok(super::snapshot_gpu_exec_diag_with_nvdrv(
                    &gpu_diag,
                    &booted.nvdrv_state,
                ))
            })
            .unwrap()
        };

        // 1. Cold run: detaching backend flushes & saves .vkcache before snapshot -> saved == 1!
        let cold = run_once(cache_path.clone());
        assert_eq!(cold.clears_3d, 1);
        assert_eq!(cold.pipeline_cache_loaded, 0);
        assert_eq!(cold.pipeline_cache_saved, 1);
        assert_eq!(cold.pipeline_cache_save_errors, 0);
        assert!(cache_path.is_file());

        // 2. Warm run: reloads .vkcache -> loaded == 1, saved == 1, save_errors == 0!
        let warm = run_once(cache_path);
        assert_eq!(warm.pipeline_cache_loaded, 1);
        assert_eq!(warm.pipeline_cache_rebuilt, 0);
        assert_eq!(warm.pipeline_cache_saved, 1);
        assert_eq!(warm.pipeline_cache_save_errors, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w27_d1_b1_frame_stream_present_pipeline_drains_in_flight_fence_on_shutdown_with_zero_vl_errors()
     {
        let pipe = super::FrameStreamPresentPipeline::open_inner(
            None,
            viberden_session::DisplayConfig::default(),
            true,
            5_000_000_000,
            Some(std::time::Duration::from_millis(50)),
        )
        .unwrap();
        let teardown = std::sync::Arc::clone(&pipe.teardown);
        let alive = std::sync::Arc::clone(&pipe.worker_alive);
        // Drop while the real Vulkan fence is still unsignaled: initial `destroy` must defer to
        // `drain_and_destroy_on_shutdown`, reap once when the queue signals, and finish with 0 VL.
        drop(pipe);
        assert!(!alive.load(Ordering::Acquire));
        let state = teardown.lock().unwrap().clone();
        assert!(state.initial_destroy_deferred);
        assert_eq!(state.teardown_error, None);
        assert_eq!(state.vl_error_count, Some(0));

        // [B1] Timeout during shutdown drain abandons VkHeadlessContext cleanly without hanging
        // in `vkDeviceWaitIdle` or triggering `vkDestroyDevice` VL errors.
        let pipe_to = super::FrameStreamPresentPipeline::open_inner(
            None,
            viberden_session::DisplayConfig::default(),
            true,
            1_000_000, // 1 ms < 120 ms fence delay
            Some(std::time::Duration::from_millis(120)),
        )
        .unwrap();
        let teardown_to = std::sync::Arc::clone(&pipe_to.teardown);
        let started = std::time::Instant::now();
        drop(pipe_to);
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        let state_to = teardown_to.lock().unwrap().clone();
        assert!(state_to.initial_destroy_deferred);
        assert_eq!(state_to.vl_error_count, None);
        assert!(
            state_to
                .teardown_error
                .as_deref()
                .is_some_and(|s| s.contains("present_pass_teardown_error"))
        );

        // [B2] Present-pass errors are tracked separately from TCP frame_decode_errors and formatted.
        let diag_ok = super::FrameStreamDiagnostics {
            frames_sent: 1,
            present_pass_errors: 0,
            last_present_pass_error: Some(String::from("ignored_when_zero")),
            ..Default::default()
        };
        let line_ok = super::format_frame_stream_summary_line(&diag_ok);
        assert!(line_ok.contains("present_pass_errors=0"));
        assert!(!line_ok.contains("last_present_pass_error"));

        let diag_err = super::FrameStreamDiagnostics {
            frames_sent: 1,
            frame_decode_errors: 0,
            present_pass_errors: 1,
            last_present_pass_error: Some(String::from("vk_present_oom")),
            ..Default::default()
        };
        let line_err = super::format_frame_stream_summary_line(&diag_err);
        assert!(line_err.contains("frame_decode_errors=0 present_pass_errors=1"));
        assert!(line_err.contains("last_present_pass_error: vk_present_oom\n"));

        // [B4] Cold non-existent child path behind a symlink/junction pointing into `sd_dir`
        // MUST be caught by ancestor canonicalization and return `None`.
        let j_root =
            std::env::temp_dir().join(format!("viberden_w27_d1_b4_junc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&j_root);
        let real_sd = j_root.join("real_sd");
        let link_dir = j_root.join("cache_link");
        std::fs::create_dir_all(&real_sd).unwrap();
        #[cfg(windows)]
        let linked = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link_dir.to_string_lossy(),
                &real_sd.to_string_lossy(),
            ])
            .status()
            .is_ok_and(|s| s.success());
        #[cfg(not(windows))]
        let linked = std::os::unix::fs::symlink(&real_sd, &link_dir).is_ok();
        assert!(linked, "failed to create test junction/symlink");
        assert_eq!(
            super::resolve_private_pipeline_cache_path(
                &real_sd,
                &[],
                &link_dir.join("cold_nonexistent_subdir"),
            ),
            None
        );
        let _ = std::fs::remove_dir_all(&j_root);
    }

    #[test]
    fn w27_d2_b2_dangling_junction_and_legit_cache_roundtrip() {
        let j_root =
            std::env::temp_dir().join(format!("viberden_w27_d2_b2_junc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&j_root);
        let real_sd = j_root.join("real_sd");
        let missing_future_subdir = real_sd.join("missing_future_subdir");
        let dangling_link = j_root.join("cache_link");
        let legit_host_root = j_root.join("private_host_cache");
        std::fs::create_dir_all(&real_sd).unwrap();
        std::fs::create_dir_all(&legit_host_root).unwrap();

        #[cfg(windows)]
        let linked = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &dangling_link.to_string_lossy(),
                &missing_future_subdir.to_string_lossy(),
            ])
            .status()
            .is_ok_and(|s| s.success());
        #[cfg(not(windows))]
        let linked = std::os::unix::fs::symlink(&missing_future_subdir, &dangling_link).is_ok();
        assert!(linked, "failed to create dangling test junction/symlink");
        assert!(!missing_future_subdir.exists());

        // #326 [B]: existing reparse point / dangling symlink pointing to an absent SD descendant
        // MUST fail closed (`None`) instead of falling back to the outer parent directory.
        assert_eq!(
            super::resolve_private_pipeline_cache_path(&real_sd, &[], &dangling_link),
            None
        );
        assert_eq!(
            super::resolve_private_pipeline_cache_path(
                &real_sd,
                &[],
                &dangling_link.join("nested"),
            ),
            None
        );
        assert_eq!(
            super::resolve_private_pipeline_cache_path(&dangling_link, &[], &legit_host_root),
            None
        );
        assert_eq!(
            super::resolve_private_pipeline_cache_path(
                &real_sd,
                &[&dangling_link],
                &legit_host_root
            ),
            None
        );

        // Even if the target inside `sd_dir` appears later, containment STILL rejects it.
        std::fs::create_dir_all(&missing_future_subdir).unwrap();
        assert_eq!(
            super::resolve_private_pipeline_cache_path(&real_sd, &[], &dangling_link),
            None
        );

        // Legitimate private host cache root resolves cleanly and preserves disk round-trip.
        let legit_path =
            super::resolve_private_pipeline_cache_path(&real_sd, &[], &legit_host_root)
                .expect("legitimate private host cache path should resolve");
        let id = viberden_gpu_vk::PipelineCacheIdentity {
            vendor_id: 0x1002,
            device_id: 0x7550,
            pipeline_cache_uuid: [0x3C; 16],
        };
        viberden_gpu_vk::save_pipeline_cache_to_disk(&legit_path, &id, b"w27-d2-legit").unwrap();
        let (loaded, diag) = viberden_gpu_vk::load_pipeline_cache_from_disk(&legit_path, &id);
        assert_eq!(loaded.as_deref(), Some(&b"w27-d2-legit"[..]));
        assert!(diag.is_none());

        // Non-NotFound metadata error (e.g., NUL byte -> InvalidInput) MUST fail closed (`None`),
        // not treat the invalid leaf as a normal absent component.
        assert_eq!(
            super::normalize_path_for_containment(&real_sd.join("invalid\0leaf")),
            None
        );

        let _ = std::fs::remove_dir_all(&j_root);
    }

    fn build_unclean_crash_fixture() -> (super::RunReport, super::CliGpuExecDiagnostics) {
        use std::collections::BTreeMap;
        use viberden_hos::HeadlessGpuCounters;
        use viberden_hos::ipc::{ServiceGapKey, ServiceGapKind, ServiceGapReport};

        let mut report = super::RunReport {
            stop_reason: StopReason::GuestBreak(viberden_hos::svc::BreakEvent {
                reason: 0x1,
                address: 0xDEAD_BEEF,
                size: 4,
                payload_u32: None,
            }),
            total_steps: 4200,
            total_ticks: 99,
            svc_histogram: BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: ServiceGapReport::new(),
            gpu_counters: HeadlessGpuCounters::default(),
        };
        report.svc_histogram.insert(0x21, 7);
        report.svc_histogram.insert(0x26, 1);
        report.gpu_counters.vi_queued_frames = 3;
        report.gpu_counters.vi_displayed_frames = 2;
        report.gpu_counters.nvdrv_gpfifo_submits_rejected = 1;
        for i in 0..16_u32 {
            report.debug_strings.push(format!("msg_{i}"));
        }
        report
            .debug_strings
            .push(String::from("line1\r\nline2\nend"));
        report.debug_strings.push("é".repeat(300));

        let rec = |gaps: &mut ServiceGapReport, kind: ServiceGapKind, svc: &str, cmd_id: u32| {
            gaps.record(
                ServiceGapKey {
                    service_name: String::from(svc),
                    cmd_id,
                    gap_kind: kind,
                },
                None,
                None,
            );
        };
        for _ in 0..3 {
            rec(
                &mut report.service_gaps,
                ServiceGapKind::UnimplementedCommand,
                "non_causal_high",
                0x99,
            );
        }
        for (svc, cmd_id) in [("causal_b", 0x20), ("causal_a", 0x10), ("causal_a", 0x05)] {
            rec(
                &mut report.service_gaps,
                ServiceGapKind::StubOkCommand,
                svc,
                cmd_id,
            );
            report.service_gaps.mark_last_causal();
        }
        for i in 0..22_u32 {
            rec(
                &mut report.service_gaps,
                ServiceGapKind::StubOkCommand,
                "filler_svc",
                0x100 + i,
            );
        }

        let mut gpu_diag = super::CliGpuExecDiagnostics::new(false);
        gpu_diag.submits_ok = 11;
        gpu_diag.clears_3d = 4;
        gpu_diag.draws_3d = 5;
        gpu_diag.blits_2d = 6;
        gpu_diag.blits_2d_cpu_fallback = 2;
        gpu_diag.dma_ops = 8;
        gpu_diag.compute_dispatches = 3;
        gpu_diag.null_texture_bindings = 9;
        gpu_diag.zero_cbuf_bindings = 10;
        gpu_diag.oob_vertex_index_draws = 12;
        gpu_diag.nvdec_submits = 1;
        gpu_diag.nvdec_errors = 2;
        gpu_diag.vic_submits = 4;
        gpu_diag.vic_errors = 5;
        (report, gpu_diag)
    }

    #[test]
    fn crash_log_diagnostics_emitted_on_unclean_and_omitted_on_clean() {
        use super::{
            RunArtifactSummary, RunSessionMeta, finish_run_session_artifacts, open_run_session_log,
        };
        use viberden_types::GuestArch;

        let dir = std::env::temp_dir().join(format!("viberden-crash-log-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let unclean_path = dir.join("unclean.log");
        let unclean_args = RunArgs {
            target: RunTarget::Nro(dir.join("dummy.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(1000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                log_file: Some(unclean_path.clone()),
                ..RunLogArgs::default()
            },
        };
        let resolved = resolve_run_config(&unclean_args, Ok(None)).unwrap();
        let build_info = crate::replay::build_identity();
        let unclean_log = open_run_session_log(
            &unclean_args,
            &resolved,
            viberden_policy::LogSelection::off(),
            build_info,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: GuestArch::A64,
                meta: RunSessionMeta::default(),
                host_gpu: None,
            },
        )
        .unwrap();

        let (report, gpu_diag) = build_unclean_crash_fixture();
        finish_run_session_artifacts(
            &unclean_args,
            unclean_log.as_ref(),
            &RunArtifactSummary {
                selection: viberden_policy::LogSelection::off(),
                report: &report,
                gpu_exec_diag: &gpu_diag,
                elapsed_s: 1.25,
                build_benchmark_clean: true,
            },
        )
        .unwrap();

        let text = fs::read_to_string(&unclean_path).unwrap();
        assert!(text.contains(
            "[Crash] steps=4200 ticks=99 elapsed_ms=1250.000 svc_histogram=0x21=7 0x26=1"
        ));
        assert!(text.contains("[Crash] debug_strings count=18 shown=16"));
        assert!(!text.lines().any(|l| l == "[Crash][debug] msg_0"));
        assert!(!text.lines().any(|l| l == "[Crash][debug] msg_1"));
        assert!(text.lines().any(|l| l == "[Crash][debug] msg_2"));
        assert!(text.lines().any(|l| l == "[Crash][debug] line1  line2 end"));
        let trunc_expected = format!("[Crash][debug] {}", "é".repeat(256));
        assert!(text.contains(&trunc_expected));
        assert!(!text.contains(&"é".repeat(257)));

        assert!(text.contains("[Crash] service_gaps count=26 overflow=0"));
        let gap_lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("[Crash][service_gap] "))
            .collect();
        assert_eq!(gap_lines.len(), 24);
        assert_eq!(
            gap_lines[0],
            "[Crash][service_gap] kind=stub_ok_command service=\"causal_a\" cmd=0x5 hits=1 causal=true"
        );
        assert_eq!(
            gap_lines[1],
            "[Crash][service_gap] kind=stub_ok_command service=\"causal_a\" cmd=0x10 hits=1 causal=true"
        );
        assert_eq!(
            gap_lines[2],
            "[Crash][service_gap] kind=stub_ok_command service=\"causal_b\" cmd=0x20 hits=1 causal=true"
        );
        assert_eq!(
            gap_lines[3],
            "[Crash][service_gap] kind=unimplemented_command service=\"non_causal_high\" cmd=0x99 hits=3 causal=false"
        );
        assert!(text.contains(
            "[Crash] gpu_diag vi_queued=3 vi_displayed=2 submits_ok=11 clears_3d=4 draws_3d=5 blits_2d=6 blits_2d_cpu_fallback=2 dma_ops=8 compute_dispatches=3 nvdrv_rejected=1 null_texture_bindings=9 zero_cbuf_bindings=10 oob_vertex_index_draws=12 nvdec_submits=1 nvdec_errors=2 vic_submits=4 vic_errors=5"
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn crash_log_diagnostics_empty_unclean_and_omitted_on_clean() {
        use super::{
            CliGpuExecDiagnostics, RunArtifactSummary, RunReport, RunSessionMeta,
            finish_run_session_artifacts, open_run_session_log,
        };
        use std::collections::BTreeMap;
        use viberden_hos::HeadlessGpuCounters;
        use viberden_hos::ipc::ServiceGapReport;
        use viberden_types::GuestArch;

        let dir =
            std::env::temp_dir().join(format!("viberden-crash-log-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let make_run_args = |log_path: PathBuf| RunArgs {
            target: RunTarget::Nro(dir.join("dummy.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(1000).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                log_file: Some(log_path),
                ..RunLogArgs::default()
            },
        };
        let resolved = resolve_run_config(&make_run_args(dir.join("init.log")), Ok(None)).unwrap();
        let build_info = crate::replay::build_identity();

        // 1. Unclean with empty histogram & empty debug strings: `svc_histogram=none` and no `debug_strings` line.
        let empty_path = dir.join("unclean_empty.log");
        let empty_args = make_run_args(empty_path.clone());
        let empty_log = open_run_session_log(
            &empty_args,
            &resolved,
            viberden_policy::LogSelection::off(),
            build_info,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: GuestArch::A64,
                meta: RunSessionMeta::default(),
                host_gpu: None,
            },
        )
        .unwrap();
        // Header must already be flushed to disk before `finish_run_session_artifacts`.
        let pre_finish = fs::read_to_string(&empty_path).unwrap();
        assert!(pre_finish.contains("[Log] flags:"));
        let empty_report = RunReport {
            stop_reason: StopReason::UnimplementedSvc { imm: 0x77 },
            total_steps: 0,
            total_ticks: 0,
            svc_histogram: BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: ServiceGapReport::new(),
            gpu_counters: HeadlessGpuCounters::default(),
        };
        finish_run_session_artifacts(
            &empty_args,
            empty_log.as_ref(),
            &RunArtifactSummary {
                selection: viberden_policy::LogSelection::off(),
                report: &empty_report,
                gpu_exec_diag: &CliGpuExecDiagnostics::new(false),
                elapsed_s: 0.0,
                build_benchmark_clean: true,
            },
        )
        .unwrap();
        let empty_text = fs::read_to_string(&empty_path).unwrap();
        assert!(empty_text.contains("[Crash] steps=0 ticks=0 elapsed_ms=0.000 svc_histogram=none"));
        assert!(!empty_text.contains("[Crash] debug_strings"));

        // 2. Clean session (`ProcessExited`, `svc_breaks == 0`, `LogSelection::off()`): ZERO `[Crash]` lines.
        let clean_path = dir.join("clean.log");
        let clean_args = make_run_args(clean_path.clone());
        let clean_log = open_run_session_log(
            &clean_args,
            &resolved,
            viberden_policy::LogSelection::off(),
            build_info,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: GuestArch::A64,
                meta: RunSessionMeta::default(),
                host_gpu: None,
            },
        )
        .unwrap();
        let clean_report = RunReport {
            stop_reason: StopReason::ProcessExited,
            total_steps: 100,
            total_ticks: 10,
            svc_histogram: BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: ServiceGapReport::new(),
            gpu_counters: HeadlessGpuCounters::default(),
        };
        finish_run_session_artifacts(
            &clean_args,
            clean_log.as_ref(),
            &RunArtifactSummary {
                selection: viberden_policy::LogSelection::off(),
                report: &clean_report,
                gpu_exec_diag: &CliGpuExecDiagnostics::new(false),
                elapsed_s: 0.5,
                build_benchmark_clean: true,
            },
        )
        .unwrap();
        let clean_text = fs::read_to_string(&clean_path).unwrap();
        assert!(!clean_text.contains("[Crash]"));
        assert!(clean_text.contains("[Exit] status=clean"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dram_layout_resolve_target_dram_bytes_matches_target_and_layout() {
        let nsp = RunTarget::Nsp {
            nsp_path: PathBuf::from("game.nsp"),
            keys_path: None,
        };
        let xci = RunTarget::Xci {
            xci_path: PathBuf::from("game.xci"),
            keys_path: None,
        };
        let exefs = RunTarget::Exefs {
            exefs_dir: PathBuf::from("exefs"),
            romfs_dir: None,
        };
        let nro = RunTarget::Nro(PathBuf::from("hb.nro"));

        for (layout, expected_gb) in [
            (DramLayout::Gb4, 4u64),
            (DramLayout::Gb6, 6u64),
            (DramLayout::Gb8, 8u64),
            (DramLayout::Gb12, 12u64),
        ] {
            let expected = expected_gb * 1024 * 1024 * 1024;
            assert_eq!(super::resolve_target_dram_bytes(&nsp, layout), expected);
            assert_eq!(super::resolve_target_dram_bytes(&xci, layout), expected);
            assert_eq!(super::resolve_target_dram_bytes(&exefs, layout), expected);
            assert_eq!(
                super::resolve_target_dram_bytes(&nro, layout),
                super::DEFAULT_CLI_DRAM_BYTES
            );
        }
    }

    #[test]
    fn dram_layout_compute_exefs_cap_accepts_150mib_on_gb4_and_rejects_128mib() {
        let facts = super::PlatformFacts::for_platform(Platform::Switch1);
        let code_150_mib = 150u64 * 1024 * 1024;
        let main_stack = 0x20_0000u64;

        let ok_cap = super::compute_exefs_application_memory_cap(
            DramLayout::Gb4.total_bytes().get(),
            facts,
            DramLayout::Gb4,
            code_150_mib,
            main_stack,
        )
        .expect("4 GiB DRAM pool must fit 150 MiB ExeFS + heap");
        let expected_aligned = facts
            .application_memory_bytes(DramLayout::Gb4)
            .unwrap()
            .get()
            & !super::HOS_REGION_MASK;
        assert_eq!(ok_cap.get(), expected_aligned);
        assert!(ok_cap.get() >= 3284 * 1024 * 1024);

        let err = super::compute_exefs_application_memory_cap(
            super::DEFAULT_CLI_DRAM_BYTES,
            facts,
            DramLayout::Gb4,
            code_150_mib,
            main_stack,
        )
        .unwrap_err();
        assert_eq!(err, "DRAM pool too small for ExeFS and heap");
    }

    #[test]
    fn dram_layout_run_nro_exefs_uses_full_gb4_without_override() {
        let tmp = RunTempDir::new("dram_layout_gb4_exefs");
        let npdm = build_synthetic_npdm_64bit(0x0100_0000_0000_4444, 0x20_0000);
        // Request a 256 MiB heap via SVC #0x01 (SetHeapSize) — succeeds on DramLayout::Gb4
        // (4 GiB) and fails closed if `run_nro` falls back to 128 MiB `DEFAULT_CLI_DRAM_BYTES`.
        //   MOVZ X1, #0x1000, LSL #16  (0x1000_0000 = 256 MiB)
        //   SVC  #0x01                 (SetHeapSize)
        //   CBNZ X0, +8                (branch to BRK #1 if SetHeapSize failed)
        //   SVC  #0x07                 (ExitProcess)
        //   BRK  #1
        let heap256_code: Vec<u8> = [
            0xD2A2_0001_u32,
            0xD400_0021,
            0xB500_0040,
            0xD400_00E1,
            0xD420_0020,
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let heap256_nso = build_uncompressed_nso(&heap256_code, &[], &[], 0);
        let exefs_dir = tmp.0.join("exefs");
        fs::create_dir_all(&exefs_dir).unwrap();
        fs::write(exefs_dir.join("main.npdm"), &npdm).unwrap();
        fs::write(exefs_dir.join("main"), &heap256_nso).unwrap();

        // Real `run_nro` (dram_override = None) boots ExeFS with full DramLayout::Gb4 (4 GiB).
        let log_path = tmp.0.join("gb4.log");
        let out = run_nro(
            &RunArgs {
                target: RunTarget::Exefs {
                    exefs_dir: exefs_dir.clone(),
                    romfs_dir: None,
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    log_file: Some(log_path.clone()),
                    ..RunLogArgs::default()
                },
            },
            Ok(None),
        )
        .unwrap();
        assert_eq!(out.exit_code, ExitCode::SUCCESS, "out={}", out.text);
        assert!(out.text.contains("stop_reason: process_exited"));
        let log_txt = fs::read_to_string(&log_path).unwrap();
        assert!(log_txt.contains("[Exit] status=clean"), "log={log_txt}");
    }

    #[test]
    fn dram_layout_run_nro_with_override_routes_container_and_nro_targets() {
        let tmp = RunTempDir::new("dram_layout_override_routes");
        let npdm = build_synthetic_npdm_64bit(0x0100_0000_0000_4445, 0x20_0000);
        // Container overlay path preserves the supplied dram_bytes in RunSessionMeta, and
        // `run_nro_with_dram_override` routes XCI/NSP/NRO targets cleanly.
        let exit_code: Vec<u8> = [0xD280_0000_u32, 0xD400_00E1]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let main_nso = build_uncompressed_nso(&exit_code, &[], &[], 0);
        let header_key = [0x11_u8; 32];
        let keys_path = tmp.0.join("dummy.keys");
        fs::write(
            &keys_path,
            format!(
                "header_key = {}\nkey_area_key_application_00 = {}\n",
                "11".repeat(32),
                "22".repeat(16)
            ),
        )
        .unwrap();
        let xci_path = tmp.0.join("base.xci");
        fs::write(
            &xci_path,
            crate::inspect::tests::build_synthetic_nocrypto_xci(&npdm, &main_nso, None, header_key),
        )
        .unwrap();
        let keys = super::load_keyset_from_path(&keys_path).unwrap();
        let (base_prog, base_store) =
            super::extract_container_program_and_romfs(&xci_path, true, &keys).unwrap();
        let overlaid = super::apply_update_and_dlc_overlays(
            &super::ContainerOverlayInput {
                base_title_id: base_prog.title_id,
                base_container_path: &xci_path,
                base_romfs_meta: None,
                update_path: None,
                dlc_path: None,
                mod_dir: None,
                disabled_mods: &[],
                dram_bytes: DramLayout::Gb4.total_bytes().get(),
            },
            base_prog.exefs,
            base_store,
            &keys,
        )
        .unwrap();
        assert_eq!(
            overlaid.meta.dram_bytes,
            DramLayout::Gb4.total_bytes().get()
        );

        let xci_out = run_nro_with_dram_override(
            &RunArgs {
                target: RunTarget::Xci {
                    xci_path: xci_path.clone(),
                    keys_path: Some(keys_path.clone()),
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
            Some(TEST_DRAM_BYTES),
        )
        .unwrap();
        assert_eq!(xci_out.exit_code, ExitCode::SUCCESS);
        assert!(xci_out.text.contains("stop_reason: process_exited"));

        // `run_nro_with_dram_override` with `Nro` target also succeeds.
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD280_0000, 0xD400_00E1],
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0x44; 32],
        })
        .unwrap();
        let nro_path = tmp.0.join("minimal.nro");
        fs::write(&nro_path, &nro_bytes).unwrap();
        let nro_out = run_nro_with_dram_override(
            &RunArgs {
                target: RunTarget::Nro(nro_path),
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
            Some(TEST_DRAM_BYTES),
        )
        .unwrap();
        assert_eq!(nro_out.exit_code, ExitCode::SUCCESS);
        assert!(nro_out.text.contains("stop_reason: process_exited"));

        // `run_nro_with_dram_override` routes `RunTarget::Nsp` through `run_container_target`.
        let nsp_err = run_nro_with_dram_override(
            &RunArgs {
                target: RunTarget::Nsp {
                    nsp_path: tmp.0.join("missing.nsp"),
                    keys_path: None,
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: Some(NonZeroU64::new(500).unwrap()),
                platform: Some(Platform::Switch1),
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            },
            Ok(None),
            Some(TEST_DRAM_BYTES),
        )
        .unwrap_err();
        assert!(nsp_err.contains("booting `.nsp`"), "err={nsp_err}");
    }

    #[test]
    fn host_info_format_helpers_and_sanitization() {
        let sys = viberden_host_mem::HostSystemInfo {
            os_name: String::from("Windows 10.0.26100 (x86_64)"),
            cpu_name: String::from("AMD \"Ryzen\"\n9 9950X\r\t"),
            logical_cores: 32,
            ram_total_bytes: 64 * 1024 * 1024 * 1024,
            ram_avail_bytes: 40 * 1024 * 1024 * 1024,
        };
        assert_eq!(
            super::format_host_system_log_line(&sys),
            "[Host] os=\"Windows 10.0.26100 (x86_64)\" cpu=\"AMD 'Ryzen' 9 9950X  \" cores=32 ram_total_mib=65536 ram_avail_mib=40960"
        );

        let gpu = viberden_gpu_vk::VkAdapterSummary {
            device_name: String::from("AMD Radeon RX 9070 XT"),
            vendor_id: 0x1002,
            driver_id: 24,
            driver_version_raw: 0x0080_0001,
            driver_info: String::from("26.1.1 \"Adrenalin\"\n"),
            api_version_major: 1,
            api_version_minor: 4,
            api_version_patch: 303,
            vram_bytes: 16 * 1024 * 1024 * 1024,
        };
        assert_eq!(
            super::format_host_gpu_log_line(Ok(&gpu)),
            "[Host] gpu=\"AMD Radeon RX 9070 XT\" driver=\"26.1.1 'Adrenalin' \" api=\"1.4.303\" vram_mib=16384"
        );
        assert_eq!(
            super::format_host_gpu_log_line(Err("no \"icd\"\nfound")),
            "[Host] gpu=unavailable reason=\"no 'icd' found\""
        );

        assert_eq!(
            super::format_host_paths_log_line(
                "E:\\VibeRden\\viberden-cli.exe",
                "E:\\Games\\game.nsp",
                None,
                None,
            ),
            "[Host] exe=\"E:\\VibeRden\\viberden-cli.exe\" target=\"E:\\Games\\game.nsp\""
        );
        assert_eq!(
            super::format_host_paths_log_line(
                "E:\\VibeRden\\viberden-cli.exe",
                "E:\\Games\\exefs",
                Some("E:\\Games\\upd.nsp"),
                Some("E:\\Games\\romfs"),
            ),
            "[Host] exe=\"E:\\VibeRden\\viberden-cli.exe\" target=\"E:\\Games\\exefs\" update=\"E:\\Games\\upd.nsp\" romfs=\"E:\\Games\\romfs\""
        );
    }

    #[test]
    fn host_info_run_target_paths_extracts_all_variants() {
        assert_eq!(
            super::run_target_host_paths(&RunTarget::Nro(PathBuf::from("a.nro"))),
            (String::from("a.nro"), None)
        );
        assert_eq!(
            super::run_target_host_paths(&RunTarget::Nsp {
                nsp_path: PathBuf::from("b.nsp"),
                keys_path: None,
            }),
            (String::from("b.nsp"), None)
        );
        assert_eq!(
            super::run_target_host_paths(&RunTarget::Xci {
                xci_path: PathBuf::from("c.xci"),
                keys_path: None,
            }),
            (String::from("c.xci"), None)
        );
        assert_eq!(
            super::run_target_host_paths(&RunTarget::Exefs {
                exefs_dir: PathBuf::from("exefs"),
                romfs_dir: Some(PathBuf::from("romfs")),
            }),
            (String::from("exefs"), Some(String::from("romfs")))
        );
    }

    #[test]
    fn host_info_open_run_session_log_emits_host_header_with_stats_off() {
        let tmp = RunTempDir::new("host_info_log");
        let log_ok_path = tmp.0.join("with_gpu.log");
        let args = RunArgs {
            target: RunTarget::Exefs {
                exefs_dir: PathBuf::from("game_exefs"),
                romfs_dir: Some(PathBuf::from("game_romfs")),
            },
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(100).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                log_file: Some(log_ok_path.clone()),
                update: Some(PathBuf::from("game_upd.nsp")),
                ..RunLogArgs::default()
            },
        };
        let resolved = resolve_run_config(&args, Ok(None)).unwrap();
        let build_info = crate::replay::build_identity();
        let gpu = viberden_gpu_vk::VkAdapterSummary {
            device_name: String::from("Synthetic Test GPU"),
            vendor_id: 0x1002,
            driver_id: 24,
            driver_version_raw: 0x0102_0304,
            driver_info: String::from("26.1.1"),
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 280,
            vram_bytes: 8 * 1024 * 1024 * 1024,
        };
        let _log = super::open_run_session_log(
            &args,
            &resolved,
            viberden_policy::LogSelection::off(),
            build_info,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: viberden_types::GuestArch::A64,
                meta: super::RunSessionMeta::default(),
                host_gpu: Some(Ok(&gpu)),
            },
        )
        .unwrap();
        let txt = fs::read_to_string(&log_ok_path).unwrap();
        assert!(txt.contains("[Host] os=\""), "log={txt}");
        assert!(
            txt.contains(
                "[Host] gpu=\"Synthetic Test GPU\" driver=\"26.1.1\" api=\"1.3.280\" vram_mib=8192"
            ),
            "log={txt}"
        );
        assert!(
            txt.contains("target=\"game_exefs\" update=\"game_upd.nsp\" romfs=\"game_romfs\""),
            "log={txt}"
        );

        let log_err_path = tmp.0.join("no_gpu.log");
        let err_args = RunArgs {
            log: RunLogArgs {
                log_file: Some(log_err_path.clone()),
                ..RunLogArgs::default()
            },
            ..args
        };
        let _err_log = super::open_run_session_log(
            &err_args,
            &resolved,
            viberden_policy::LogSelection::off(),
            build_info,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: viberden_types::GuestArch::A64,
                meta: super::RunSessionMeta::default(),
                host_gpu: Some(Err("vulkan icd unavailable")),
            },
        )
        .unwrap();
        let err_txt = fs::read_to_string(&log_err_path).unwrap();
        assert!(
            err_txt.contains("[Host] gpu=unavailable reason=\"vulkan icd unavailable\""),
            "log={err_txt}"
        );
    }

    #[test]
    fn stop_reason_is_on_disk_before_teardown_and_flags_missing_frames() {
        let dir = std::env::temp_dir().join(format!("viberden-stop-line-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.log");
        let writer = crate::session_log::SessionLogWriter::create(
            viberden_policy::LogSelection::off(),
            Some(&path),
            None,
        )
        .unwrap();
        let log = std::sync::Arc::new(std::sync::Mutex::new(writer));
        let (mut report, _) = build_unclean_crash_fixture();
        super::log_run_stop(Some(&log), "quit_requested", Some(&report));
        report.gpu_counters.vi_queued_frames = 0;
        super::log_run_stop(Some(&log), "quit_requested", Some(&report));
        super::log_run_stop(Some(&log), "verify_diverged", None);
        // `log` is still alive and unfinished: all 3 lines must already be readable.
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("[Stop] reason=quit_requested steps=4200 "));
        assert!(lines[0].ends_with("frames_queued=3 frames_displayed=2"));
        assert!(lines[1].ends_with("note=\"guest never presented a frame\""));
        assert_eq!(lines[2], "[Stop] reason=verify_diverged");
        drop(log);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn controller_style_mapping_hid_state_publication_and_session_log_line() {
        use viberden_hos::HidSharedState;
        use viberden_hos::services::hid::HidNpadStyle;
        use viberden_session::ControllerStyle;

        assert_eq!(
            super::controller_style_to_hid_npad_style(ControllerStyle::ProController),
            HidNpadStyle::Fullkey
        );
        assert_eq!(
            super::controller_style_to_hid_npad_style(ControllerStyle::DualJoycon),
            HidNpadStyle::JoyDual
        );
        assert_eq!(
            super::controller_style_to_hid_npad_style(ControllerStyle::LeftJoycon),
            HidNpadStyle::JoyLeft
        );
        assert_eq!(
            super::controller_style_to_hid_npad_style(ControllerStyle::RightJoycon),
            HidNpadStyle::JoyRight
        );
        assert_eq!(
            super::controller_style_to_hid_npad_style(ControllerStyle::Handheld),
            HidNpadStyle::Handheld
        );
        assert_eq!(
            super::controller_style_to_hid_npad_style(ControllerStyle::GameCube),
            HidNpadStyle::Gc
        );

        let hh_state = HidSharedState::new();
        super::apply_controller_style_to_hid_state(&hh_state, ControllerStyle::Handheld);
        let hh_cfg = hh_state.publication_config();
        assert!(!hh_cfg.players[0].enabled);
        assert!(hh_cfg.handheld_enabled);
        assert_eq!(hh_cfg.players[0].style, HidNpadStyle::Handheld);

        for (style, expected_hid, enabled_at_boot) in [
            (ControllerStyle::ProController, HidNpadStyle::Fullkey, true),
            (ControllerStyle::DualJoycon, HidNpadStyle::JoyDual, true),
            (ControllerStyle::LeftJoycon, HidNpadStyle::JoyLeft, false),
            (ControllerStyle::RightJoycon, HidNpadStyle::JoyRight, false),
            (ControllerStyle::GameCube, HidNpadStyle::Gc, false),
        ] {
            let st = HidSharedState::new();
            super::apply_controller_style_to_hid_state(&st, style);
            let cfg = st.publication_config();
            assert_eq!(cfg.players[0].enabled, enabled_at_boot, "style={style:?}");
            assert_eq!(cfg.players[0].style, expected_hid, "style={style:?}");
        }

        let tmp = RunTempDir::new("controller_log_line");
        let log_path = tmp.0.join("controller.log");
        let args = RunArgs {
            target: RunTarget::Nro(PathBuf::from("app.nro")),
            cpu: Some(CpuBackend::Interp),
            sd_dir: None,
            argv: None,
            max_steps: Some(NonZeroU64::new(100).unwrap()),
            platform: Some(Platform::Switch1),
            platform_explicit: false,
            no_config: false,
            json: false,
            log: RunLogArgs {
                log_file: Some(log_path.clone()),
                controller: ControllerStyle::DualJoycon,
                ..RunLogArgs::default()
            },
        };
        let resolved = resolve_run_config(&args, Ok(None)).unwrap();
        let build_info = crate::replay::build_identity();
        let _log = super::open_run_session_log(
            &args,
            &resolved,
            viberden_policy::LogSelection::off(),
            build_info,
            super::SessionLogContext {
                vk_validation: false,
                guest_arch: viberden_types::GuestArch::A64,
                meta: super::RunSessionMeta::default(),
                host_gpu: None,
            },
        )
        .unwrap();
        let txt = fs::read_to_string(&log_path).unwrap();
        assert!(txt.contains("[Log] controller=dual-joycon"), "log={txt}");
    }

    #[test]
    fn verify_write_verified_thread_context_mirrors_0x320_bytes_and_returns_success() {
        let (nro_bytes, _) = build_synthetic_nro(&SyntheticNroSpec {
            text_insns: &[0xD503_201F, 0xD65F_03C0],
            rodata: &[],
            data: &[],
            bss_size: 0,
            build_id: [0xA9; 0x20],
            include_mod0: true,
        })
        .unwrap();
        let (host_a, host_b) = (
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
            create_host_memory(TEST_DRAM_BYTES).unwrap(),
        );
        {
            let (mut session, _, _) =
                build_verify_session_with_dirty_hid(&host_a, &host_b, &nro_bytes);
            let target = *session.threads.keys().next().unwrap();
            let tls_va = session.threads.get(&target).unwrap().tls_va;
            let expected = super::build_live_a64_thread_context(
                &session.kernel,
                target,
                &session.threads.get(&target).unwrap().ctx,
                super::PendingSvcWriteback::None,
            );

            let rc = session
                .write_verified_thread_context(target, tls_va)
                .unwrap();
            assert_eq!(rc, super::ResultCode::SUCCESS);

            let mut buf_a = [0_u8; 0x320];
            let mut buf_b = [0_u8; 0x320];
            session.hle_a.read_bytes(tls_va, &mut buf_a).unwrap();
            session.hle_b.read_bytes(tls_va, &mut buf_b).unwrap();
            assert_eq!(buf_a, expected);
            assert_eq!(buf_b, expected);
        }
        let _ = teardown_host_memory(&host_a);
        let _ = teardown_host_memory(&host_b);
    }

    #[test]
    fn verify_session_paused_thread_reports_deadlock() {
        use viberden_hos::kernel_objects::ThreadActivity;
        use viberden_hos::runner::{
            DEFAULT_QUANTUM_TICKS, PendingSvcWriteback, StopReason, ThreadExecState,
        };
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
                    ideal_core: 0,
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
            assert_eq!(
                session
                    .kernel
                    .dispatch_svc(
                        main_handle,
                        SvcRequest::StartThread { handle: gh2.raw() },
                        None
                    )
                    .result,
                super::ResultCode::SUCCESS
            );
            session.threads.insert(
                t2_handle,
                ThreadExecState {
                    ctx: CpuContext::default(),
                    tls_va,
                    pending_writeback: PendingSvcWriteback::None,
                    remaining_quantum: DEFAULT_QUANTUM_TICKS,
                },
            );

            // Pause t2 and exit main_handle so only the paused thread remains.
            let resp = session.kernel.dispatch_svc(
                main_handle,
                SvcRequest::SetThreadActivity {
                    handle: gh2.raw(),
                    activity: ThreadActivity::Paused as u32,
                },
                None,
            );
            assert_eq!(resp.result, super::ResultCode::SUCCESS);
            assert_eq!(
                session
                    .kernel
                    .dispatch_svc(main_handle, SvcRequest::ExitThread, None)
                    .result,
                super::ResultCode::SUCCESS
            );
            session.threads.remove(&main_handle);
            assert_eq!(
                super::count_blocked_threads(&session.kernel, &session.threads),
                1
            );
            let super::VerifyOutcome::Matched(report) = session.run_until_stop(10).unwrap() else {
                panic!("expected Matched");
            };
            assert_eq!(
                report.stop_reason,
                StopReason::Deadlock { blocked_threads: 1 }
            );
        }
        let _ = teardown_host_memory(&host_a);
        let _ = teardown_host_memory(&host_b);
    }

    #[test]
    fn fastmem_diag_summary_line_formats_all_counters() {
        let diag = super::FastmemSessionDiag {
            splits: 3,
            cb_unmapped: 11,
            cb_protected: 7,
            cb_marked: 5,
        };
        let line = super::format_fastmem_diag_summary_line(&diag);
        assert_eq!(
            line,
            "fastmem_diag: splits=3 cb_unmapped=11 cb_protected=7 cb_marked=5\n"
        );
    }

    #[test]
    fn dynamic_gpu_producer_lander_fails_closed_when_detached_and_flushes_noop() {
        use viberden_host_mem::ProducerLander;
        use viberden_memory_model::{CoherenceFaultKind, DecisionReason};
        use viberden_types::{GpuFenceSeq, PageIndex, WorkSeq};

        let host = super::create_host_memory(TEST_DRAM_BYTES).unwrap();
        let lander = super::DynamicGpuProducerLander::default();
        let req = viberden_host_mem::LandRequest {
            page: PageIndex::new(0),
            fence_seq: GpuFenceSeq::new(1),
            work_seq: WorkSeq::new(1),
            reason: DecisionReason::ActiveGpuProducer,
        };
        assert_eq!(
            lander.wait_and_land(req),
            Err(CoherenceFaultKind::ReadbackFailed)
        );
        assert_eq!(lander.flush_dirty_surfaces(&host), Ok(()));
        assert_eq!(
            lander.flush_overlapping_guest_range(
                &host,
                viberden_types::GuestVAddr::new(0x10_0000),
                4096
            ),
            Ok(())
        );
        let _ = super::teardown_host_memory(&host);
    }

    #[test]
    fn cli_gpu_bus_range_epoch_and_image_producer_hooks() {
        use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
        use viberden_hos::services::nvdrv::{OwnedNvGpuAsView, SyncpointTable};
        use viberden_types::{
            ByteLen, ContentEpoch, GpuVAddr, GuestPAddr, MappingEpoch, PageIndex, WorkSeq, WriterId,
        };

        let host = super::create_host_memory(TEST_DRAM_BYTES).unwrap();
        let unbound_as = OwnedNvGpuAsView::unbound();
        let mut syncpoints = SyncpointTable::new();

        {
            let mut empty_bus = super::CliGpuMemoryBus {
                guards: Vec::new(),
                as_space: &unbound_as,
                syncpoints: &mut syncpoints,
                gpu_time_ns: 0,
                land_handle: None,
            };
            assert!(!empty_bus.validate_gpu_page_epochs_for_range(
                GpuVAddr::new(0x1000),
                ByteLen::ZERO,
                &[],
            ));
            assert!(matches!(
                empty_bus.land_gpu_image_producer_ranges(1, &[], true),
                Err(GpuExecError::InvalidSurface(_))
            ));
        }

        let mut rec_bus = super::RecordingGpuBus {
            inner: super::CliGpuMemoryBus {
                guards: vec![host.open_producer_view(WriterId::HleService(1)).unwrap()],
                as_space: &unbound_as,
                syncpoints: &mut syncpoints,
                gpu_time_ns: 0,
                land_handle: None,
            },
            recorder: None,
        };
        // Zero-length range requires empty stamps; non-empty stamps must fail closed.
        assert!(rec_bus.validate_gpu_page_epochs_for_range(
            GpuVAddr::new(0x1000),
            ByteLen::ZERO,
            &[],
        ));
        assert!(!rec_bus.validate_gpu_page_epochs_for_range(
            GpuVAddr::new(0x1000),
            ByteLen::ZERO,
            &[(PageIndex::new(0), ContentEpoch::new(1))],
        ));
        // Unmapped non-zero range fails closed even with empty stamps.
        assert!(!rec_bus.validate_gpu_page_epochs_for_range(
            GpuVAddr::new(0x1000),
            ByteLen::new(4096),
            &[],
        ));
        let mut phys_out = Vec::new();
        assert!(matches!(
            rec_bus.resolve_gpu_physical_ranges(
                GpuVAddr::new(0x1000),
                ByteLen::new(4096),
                &mut phys_out,
            ),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        // Map a 4 KiB guest VA page to paddr 0, mark + land producer bytes, then verify CPU
        // read_bytes and write_bytes succeed and observe the landed bytes.
        let guest_va = GuestVAddr::new(0x10_0000);
        let batch = viberden_hos::published_table::MappingChangeBatch {
            new_epoch: MappingEpoch::new(1),
            va_updates: vec![viberden_hos::published_table::VaMappingUpdate::Map {
                va_start: guest_va,
                len: ByteLen::new(4096),
                paddr: GuestPAddr::new(0),
                perms: viberden_hos::memory_types::MemoryPermission::READ_WRITE,
            }],
            physical_stamps: vec![(GuestPAddr::new(0), ByteLen::new(4096))],
            released_physical: Vec::new(),
        };
        assert_eq!(rec_bus.host_mapping_epoch(), Some(0));
        super::publish_batch_to_host(&host, &batch).unwrap();
        assert_eq!(rec_bus.host_mapping_epoch(), Some(1));

        assert_eq!(
            rec_bus.mark_gpu_image_producer_ranges(7, &[(0, 4096)], WorkSeq::new(1)),
            Ok(())
        );
        assert_eq!(
            rec_bus.land_gpu_image_producer_ranges(7, &[(0, &[0xAB_u8; 4096])], true),
            Ok(true)
        );
        drop(rec_bus);

        let mut cpu_guard = host.open_producer_view(WriterId::CpuCore(0)).unwrap();
        let mut read_back = [0_u8; 16];
        cpu_guard.read_bytes(guest_va, &mut read_back).unwrap();
        assert_eq!(read_back, [0xAB_u8; 16]);
        cpu_guard
            .write_bytes(guest_va, WriterId::CpuCore(0), &[0xCD_u8; 16])
            .unwrap();
        cpu_guard.read_bytes(guest_va, &mut read_back).unwrap();
        assert_eq!(read_back, [0xCD_u8; 16]);
        drop(cpu_guard);
        let _ = super::teardown_host_memory(&host);
    }

    #[test]
    fn gpu_diag_and_health_summary_include_resident_rt_metrics() {
        use std::collections::BTreeMap;
        use viberden_hos::ipc::ServiceGapReport;
        use viberden_hos::runner::{RunReport, StopReason};

        let mut gpu_diag = super::CliGpuExecDiagnostics::new(false);
        gpu_diag.texture_verify_mismatches = 2;
        gpu_diag.resident_rt_hits = 11;
        gpu_diag.resident_rt_misses = 3;
        gpu_diag.resident_rt_landings = 4;
        gpu_diag.resident_rt_as_tex_hits = 5;
        gpu_diag.resident_rt_feedback_copies = 6;
        gpu_diag.resident_2d_blits = 8;
        gpu_diag.rt_verify_mismatches = 7;
        gpu_diag.rt_verify_skipped = 9;

        let report = RunReport {
            stop_reason: StopReason::QuitRequested,
            total_steps: 100,
            total_ticks: 100,
            svc_histogram: BTreeMap::new(),
            debug_strings: Vec::new(),
            break_events: Vec::new(),
            service_gaps: ServiceGapReport::default(),
            gpu_counters: viberden_hos::runner::HeadlessGpuCounters::default(),
        };
        let mut text = String::new();
        super::append_text_gpu_exec_diag(&mut text, &report, Some(&gpu_diag));
        assert!(text.contains(
            "resident_rt_hits=11 resident_rt_misses=3 resident_rt_landings=4 resident_rt_as_tex_hits=5 resident_rt_feedback_copies=6 resident_2d_blits=8 rt_verify_mismatches=7 rt_verify_skipped=9"
        ));

        let mut json = String::new();
        super::append_json_gpu_exec_diag(&mut json, &gpu_diag);
        assert!(json.contains(
            "\"resident_rt_hits\":11,\"resident_rt_misses\":3,\"resident_rt_landings\":4,\"resident_rt_as_tex_hits\":5,\"resident_rt_feedback_copies\":6,\"resident_2d_blits\":8,\"rt_verify_mismatches\":7,\"rt_verify_skipped\":9"
        ));

        let health = super::compute_run_health_summary(
            &report,
            &gpu_diag,
            viberden_policy::LogSelection::default(),
            true,
        );
        assert_eq!(health.verify_mismatches, 9);
    }
}
