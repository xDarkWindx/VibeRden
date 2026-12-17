//! AArch64 Horizon OS SVC register marshaler, lock-free guest RAM pre-copy, and [`GuestWordMemory`].
//!
//! Pure Layer 1 module (`#![forbid(unsafe_code)]`) implementing `docs/tasks/fase1-r2-runner-cli.md`
//! §3:
//! - Exact A64 `X0..X7` input/output register marshaling for all 53 core [`SvcId`]s.
//! - [`GuestWordMemory`]: [`UserWordMemory`] adapter over `&mut dyn GuestMemoryAccess` attributing
//!   all kernel/HLE writes to `WriterId::HleService(0)`.
//! - Lock-free guest RAM pre-copy for `WaitSynchronization`, `ConnectToNamedPort`, and
//!   `OutputDebugString` with strict upper bounds (`MAX_WAIT_HANDLES`, `MAX_PORT_NAME_LEN`,
//!   `MAX_DEBUG_STRING_BYTES`).
//! - External publication of `SvcResponse::mapping_batch` + instruction cache invalidation on
//!   unmap/shrink/reprotect, 3-step `PendingZero` heap growth, and TLS slot allocation in
//!   `kernel_map_region` for `svcCreateThread`.
//! - Fail-closed handling of unknown/unimplemented SVCs (`ServiceGapKind::UnknownSvc` recorded in
//!   `ServiceGapReport`, `ResultCode::KERNEL_NOT_IMPLEMENTED` in `W0`, zero panics).

use viberden_memory_model::{GuestAccessError, GuestMemoryAccess, GuestPod, KernelZeroKind};
use viberden_types::{
    ByteLen, CpuContext, CpuContextA32, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GuestArch, GuestPAddr,
    GuestVAddr, KernelObjectHandle, WriterId,
};

use crate::homebrew::{TLS_MAIN_THREAD_HANDLE_OFFSET, TLS_SLOT_SIZE};
use crate::ipc::{
    IpcBridge, PhysicalMemoryWriter, ServiceGapKey, ServiceGapKind, SessionStopRequest,
};
use crate::kernel_objects::{KObject, MAX_THREAD_PRIORITY, ThreadState};
use crate::memory_types::{MemoryAttribute, MemoryInfo, MemoryPermission, MemoryState};
use crate::page_table::ZeroedPhysicalReceipt;
use crate::published_table::{MappingChangeBatch, VaMappingUpdate};
use crate::result::ResultCode;
use crate::scheduler::ThreadCreateParams;
use crate::svc::{
    BreakEvent, KernelState, MAX_DEBUG_STRING_BYTES, MAX_WAIT_HANDLES, SvcEffect, SvcId,
    SvcPayload, SvcRequest,
};
use crate::svc_table::{SvcAbiSpec, SvcRegFile, read_svc_inputs, svc_abi_spec, write_svc_outputs};
use crate::user_mutex::UserWordMemory;

/// Maximum byte length (including trailing NUL terminator) read by `svcConnectToNamedPort`.
pub const MAX_PORT_NAME_LEN: usize = 12;

/// Number of `0x200`-byte Horizon TLS slots packed into a single `4 KiB` guest page.
const TLS_SLOTS_PER_PAGE: usize = 8;

/// Host memory, mapping publication, and instruction-cache invalidation operations required by
/// [`handle_svc`].
///
/// Implemented in `runner.rs` over `(&mut C, &mut P)` with zero dynamic dispatch.
pub trait SvcHostOps {
    /// Concrete host error type propagated to the runner.
    type Error;

    /// Publishes an atomic virtual mapping batch to the external `PublishedPageTable`.
    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), Self::Error>;

    /// Allocates `len` contiguous physical bytes for fresh-page or heap-growth mappings.
    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr>;

    /// Zero-initializes `[paddr, paddr + len)` outside `KernelLock` and returns a receipt.
    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, Self::Error>;

    /// Privileged physical write (e.g. `time` shared memory updates under `WriterId::HleService(0)`).
    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), Self::Error>;

    /// Privileged physical read (bypasses guest `MemoryPermission::NONE`, e.g. transfer-memory
    /// reads for `am::IStorage`).
    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), Self::Error>;

    /// Invalidates cached JIT/instruction translations covering `[addr, addr + len)`.
    fn invalidate_icache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), Self::Error>;
}

/// Control-flow outcome returned by [`handle_svc`] to the execution loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvcOutcome {
    /// Normal SVC completion; continue scheduling/executing guest threads.
    Continue,
    /// `svcCreateThread` succeeded and created a new `KThread` that needs a `ThreadExecState`.
    ThreadCreated {
        /// Kernel object handle of the newly created `KThread`.
        thread_handle: KernelObjectHandle,
        /// Initial guest program counter (`PC`).
        entry: GuestVAddr,
        /// Initial `X0` argument passed to the thread entry point.
        arg: u64,
        /// Initial guest stack pointer (`SP`).
        stack_top: GuestVAddr,
        /// Allocated `0x200`-byte TLS slot virtual address (`TPIDRRO_EL0`).
        tls_va: GuestVAddr,
    },
    /// `svcCloseHandle` reclaimed an unstarted (`ThreadState::Created`) `KThread`; release its
    /// `ThreadExecState` and TLS slot exact once.
    ThreadReclaimed {
        /// Reclaimed kernel thread object handle.
        thread: KernelObjectHandle,
    },
    /// `svcExitThread` terminated the calling `KThread`; release its `ThreadExecState` and TLS
    /// slot exact once.
    ThreadExited {
        /// Terminated kernel thread object handle.
        thread: KernelObjectHandle,
    },
    /// `svcExitProcess` terminated the guest process cleanly.
    ProcessExited,
    /// `svcGetThreadContext3` requires the runner to read live registers of `target` and write
    /// the `0x320`-byte `Svc::ThreadContext` to `out_context`.
    GetThreadContext3 {
        /// Target paused `KThread` kernel object handle.
        target: KernelObjectHandle,
        /// Destination guest virtual address.
        out_context: GuestVAddr,
    },
    /// `svcBreak` halted guest execution.
    GuestBreak(BreakEvent),
    /// Unknown/unimplemented SVC halted execution because `halt_on_unimplemented_svc` was set.
    UnimplementedSvc {
        /// Raw 16-bit SVC immediate operand.
        imm: u16,
    },
    /// An HLE service requested session termination (e.g. `fatal:u`, `am::ISelfController::Exit`).
    SessionStopped(SessionStopRequest),
}

/// Pure Layer 1 [`UserWordMemory`] adapter backed by `&mut dyn GuestMemoryAccess`.
///
/// Attributes every user-mutex/condvar write to `WriterId::HleService(0)` and maps
/// [`GuestAccessError`] to Horizon kernel result codes (`KERNEL_INVALID_POINTER` /
/// `KERNEL_INVALID_ADDRESS`).
pub struct GuestWordMemory<'a> {
    mem: &'a mut dyn GuestMemoryAccess,
}

impl std::fmt::Debug for GuestWordMemory<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestWordMemory").finish_non_exhaustive()
    }
}

impl<'a> GuestWordMemory<'a> {
    /// Wraps a `WriterId::HleService(0)` memory guard as a [`UserWordMemory`].
    #[must_use]
    pub fn new(mem: &'a mut dyn GuestMemoryAccess) -> Self {
        Self { mem }
    }
}

impl UserWordMemory for GuestWordMemory<'_> {
    fn load_u32(&mut self, addr: GuestVAddr) -> Result<u32, ResultCode> {
        let mut buf = [0_u8; 4];
        self.mem
            .read_bytes(addr, &mut buf)
            .map_err(map_guest_access_error)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn compare_exchange_u32(
        &mut self,
        addr: GuestVAddr,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, ResultCode> {
        let current = self.load_u32(addr)?;
        if current != expected {
            return Ok(Err(current));
        }
        self.mem
            .write_bytes(addr, WriterId::HleService(0), &desired.to_le_bytes())
            .map_err(map_guest_access_error)?;
        Ok(Ok(current))
    }

    fn load_u64(&mut self, addr: GuestVAddr) -> Result<u64, ResultCode> {
        let mut buf = [0_u8; 8];
        self.mem
            .read_bytes(addr, &mut buf)
            .map_err(map_guest_access_error)?;
        Ok(u64::from_le_bytes(buf))
    }
}

/// Deterministic allocator of `0x200`-byte Horizon TLS slots inside `KPageTable::kernel_map_region`.
///
/// Packs 8 slots per `4 KiB` `MemoryState::ThreadLocal` page, mapping new pages on demand via
/// the 3-step `PendingZero` protocol.
#[derive(Debug, Default, Clone)]
pub struct TlsSlotAllocator {
    current_page_va: Option<GuestVAddr>,
    next_slot_in_page: usize,
    free_slots: Vec<GuestVAddr>,
}

impl TlsSlotAllocator {
    /// Creates an empty TLS allocator with no pre-mapped page.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current_page_va: None,
            next_slot_in_page: TLS_SLOTS_PER_PAGE,
            free_slots: Vec::new(),
        }
    }

    /// Creates a TLS allocator seeded with an already-mapped initial page (such as the main
    /// thread's TLS page from [`crate::homebrew::plan_homebrew_boot`]), marking `used_slots`
    /// (`0..=8`) at the start of that page as already allocated.
    #[must_use]
    pub const fn with_initial_page(page_va: GuestVAddr, used_slots: usize) -> Self {
        let aligned = GuestVAddr::new(page_va.get() & !GUEST_PAGE_MASK);
        let clamped = if used_slots > TLS_SLOTS_PER_PAGE {
            TLS_SLOTS_PER_PAGE
        } else {
            used_slots
        };
        Self {
            current_page_va: Some(aligned),
            next_slot_in_page: clamped,
            free_slots: Vec::new(),
        }
    }

    /// Seeds the allocator for a freshly booted process whose main thread owns the first slot of
    /// `main_tls_va`'s page, and reserves the second one as the process-local region.
    #[must_use]
    pub fn for_process(main_tls_va: GuestVAddr, kernel: &mut KernelState) -> Self {
        let page = main_tls_va.get() & !GUEST_PAGE_MASK;
        let slot = u64::try_from(TLS_SLOT_SIZE).unwrap_or(0);
        kernel.set_process_local_region(GuestVAddr::new(page.saturating_add(slot)));
        Self::with_initial_page(main_tls_va, 2)
    }

    /// Returns a previously allocated slot back to the free list (e.g. if `svcCreateThread`
    /// fails validation after slot reservation).
    pub fn release_slot(&mut self, tls_va: GuestVAddr) {
        self.free_slots.push(tls_va);
    }

    /// Allocates a `0x200`-byte TLS slot, mapping and zeroing a new `4 KiB` `ThreadLocal` page
    /// in `kernel_map_region` when the current page is full.
    pub fn allocate_slot<H: SvcHostOps>(
        &mut self,
        kernel: &mut KernelState,
        host: &mut H,
    ) -> Result<Result<GuestVAddr, ResultCode>, H::Error> {
        if let Some(reused) = self.free_slots.pop() {
            return Ok(Ok(reused));
        }

        if let Some(page_va) = self.current_page_va
            && self.next_slot_in_page < TLS_SLOTS_PER_PAGE
        {
            let offset_u64 =
                u64::try_from(self.next_slot_in_page.saturating_mul(TLS_SLOT_SIZE)).unwrap_or(0);
            if let Some(slot_va) = page_va.checked_add(ByteLen::new(offset_u64)) {
                self.next_slot_in_page = self.next_slot_in_page.saturating_add(1);
                return Ok(Ok(slot_va));
            }
        }

        let Some(new_page_va) = find_free_kernel_map_page(kernel) else {
            return Ok(Err(ResultCode::KERNEL_OUT_OF_MEMORY));
        };
        let page_len = ByteLen::new(GUEST_PAGE_SIZE);
        let Some(paddr) = host.alloc_physical(page_len) else {
            return Ok(Err(ResultCode::KERNEL_OUT_OF_MEMORY));
        };

        let reservation = match kernel.page_table_mut().reserve_fresh_pages(
            new_page_va,
            paddr,
            page_len,
            MemoryState::ThreadLocal,
            MemoryPermission::READ_WRITE,
            KernelZeroKind::FreshAllocationZero,
        ) {
            Ok(res) => res,
            Err(err) => return Ok(Err(err.to_result_code())),
        };

        let receipt = match host.zero_physical(paddr, page_len, KernelZeroKind::FreshAllocationZero)
        {
            Ok(r) => r,
            Err(host_err) => {
                let _ = kernel.page_table_mut().abort_fresh_pages(reservation);
                return Err(host_err);
            }
        };

        let batch = match kernel
            .page_table_mut()
            .commit_fresh_pages(reservation, receipt)
        {
            Ok(b) => b,
            Err((res, err)) => {
                let _ = kernel.page_table_mut().abort_fresh_pages(res);
                return Ok(Err(err.to_result_code()));
            }
        };

        if let Err(err) = kernel.published_page_table_mut().apply_batch(&batch) {
            return Ok(Err(err.to_result_code()));
        }
        host.publish_batch(&batch)?;

        self.current_page_va = Some(new_page_va);
        self.next_slot_in_page = 1;
        Ok(Ok(new_page_va))
    }
}

/// Dispatches an AArch64 `SVC #imm16` trap against [`KernelState`], mutating `ctx` according to
/// the single declarative [`crate::svc_table::SVC_ABI_TABLE`].
#[expect(
    clippy::too_many_arguments,
    reason = "pure SVC ABI dispatcher separates kernel, guest RAM, host ops, IPC bridge, and TLS allocator cleanly without bundling"
)]
pub fn handle_svc<H: SvcHostOps, I: IpcBridge>(
    imm: u16,
    caller: KernelObjectHandle,
    tls_va: GuestVAddr,
    ctx: &mut CpuContext,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    host: &mut H,
    ipc: &mut I,
    tls_allocator: &mut TlsSlotAllocator,
    halt_on_unimplemented_svc: bool,
) -> Result<SvcOutcome, H::Error> {
    handle_svc_with_regs(
        imm,
        caller,
        tls_va,
        ctx,
        kernel,
        hle_mem,
        host,
        ipc,
        tls_allocator,
        halt_on_unimplemented_svc,
    )
}

/// Dispatches an `AArch32` `SVC #imm16` trap against [`KernelState`], mutating `ctx` according to
/// the single declarative [`crate::svc_table::SVC_ABI_TABLE`] (`*64From32` wrappers).
#[expect(
    clippy::too_many_arguments,
    reason = "pure SVC ABI dispatcher separates kernel, guest RAM, host ops, IPC bridge, and TLS allocator cleanly without bundling"
)]
pub fn handle_svc_a32<H: SvcHostOps, I: IpcBridge>(
    imm: u16,
    caller: KernelObjectHandle,
    tls_va: GuestVAddr,
    ctx: &mut CpuContextA32,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    host: &mut H,
    ipc: &mut I,
    tls_allocator: &mut TlsSlotAllocator,
    halt_on_unimplemented_svc: bool,
) -> Result<SvcOutcome, H::Error> {
    handle_svc_with_regs(
        imm,
        caller,
        tls_va,
        ctx,
        kernel,
        hle_mem,
        host,
        ipc,
        tls_allocator,
        halt_on_unimplemented_svc,
    )
}

const fn is_svc_supported_for_arch(spec: &SvcAbiSpec, arch: GuestArch) -> bool {
    spec.a32_supported || !matches!(arch, GuestArch::A32)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared generic A64/A32 SVC ABI dispatcher driven by SVC_ABI_TABLE"
)]
fn handle_svc_with_regs<R: SvcRegFile, H: SvcHostOps, I: IpcBridge>(
    imm: u16,
    caller: KernelObjectHandle,
    tls_va: GuestVAddr,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    host: &mut H,
    ipc: &mut I,
    tls_allocator: &mut TlsSlotAllocator,
    halt_on_unimplemented_svc: bool,
) -> Result<SvcOutcome, H::Error> {
    let Some(spec) = u8::try_from(imm)
        .ok()
        .and_then(SvcId::from_imm)
        .and_then(svc_abi_spec)
    else {
        return Ok(handle_unimplemented_svc(
            imm,
            caller,
            ctx,
            kernel,
            ipc,
            halt_on_unimplemented_svc,
        ));
    };
    if !is_svc_supported_for_arch(spec, ctx.guest_arch()) {
        return Ok(handle_unimplemented_svc(
            imm,
            caller,
            ctx,
            kernel,
            ipc,
            halt_on_unimplemented_svc,
        ));
    }

    let ins = read_svc_inputs(spec, ctx);
    match spec.id {
        SvcId::SetHeapSize => handle_set_heap_size(spec, &ins, caller, ctx, kernel, host),
        SvcId::SetMemoryPermission => {
            handle_set_memory_permission(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::SetMemoryAttribute => {
            handle_set_memory_attribute(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::SetGpuMemoryAttribute => {
            handle_set_gpu_memory_attribute(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::MapMemory => handle_map_memory(spec, &ins, caller, ctx, kernel, host),
        SvcId::UnmapMemory => handle_unmap_memory(spec, &ins, caller, ctx, kernel, host),
        SvcId::QueryMemory => {
            handle_query_memory(spec, &ins, caller, ctx, kernel, hle_mem);
            Ok(SvcOutcome::Continue)
        }
        SvcId::MapSharedMemory => handle_map_shared_memory(spec, &ins, caller, ctx, kernel, host),
        SvcId::UnmapSharedMemory => {
            handle_unmap_shared_memory(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::MapPhysicalMemory => {
            handle_map_physical_memory(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::UnmapPhysicalMemory => {
            handle_unmap_physical_memory(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::MapTransferMemory => {
            handle_map_transfer_memory(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::UnmapTransferMemory => {
            handle_unmap_transfer_memory(spec, &ins, caller, ctx, kernel, host)
        }
        SvcId::FlushEntireDataCache | SvcId::FlushDataCache | SvcId::FlushProcessDataCache => {
            dispatch_cache_abi(spec, &ins, caller, ctx, kernel);
            Ok(SvcOutcome::Continue)
        }
        SvcId::CreateTransferMemory => {
            handle_create_transfer_memory(spec, &ins, caller, ctx, kernel, host)?;
            Ok(SvcOutcome::Continue)
        }
        SvcId::CreateThread => handle_create_thread(
            spec,
            &ins,
            caller,
            ctx,
            kernel,
            hle_mem,
            host,
            tls_allocator,
        ),
        SvcId::ExitThread => {
            let resp = kernel.dispatch_svc(caller, SvcRequest::ExitThread, None);
            if resp.result == ResultCode::SUCCESS {
                Ok(SvcOutcome::ThreadExited { thread: caller })
            } else {
                Ok(SvcOutcome::Continue)
            }
        }
        SvcId::StartThread
        | SvcId::SleepThread
        | SvcId::GetThreadPriority
        | SvcId::SetThreadPriority
        | SvcId::GetThreadCoreMask
        | SvcId::SetThreadCoreMask
        | SvcId::GetCurrentProcessorNumber
        | SvcId::GetThreadId
        | SvcId::SetThreadActivity => {
            dispatch_thread_abi(spec, &ins, caller, ctx, kernel);
            Ok(SvcOutcome::Continue)
        }
        SvcId::GetThreadContext3 => Ok(handle_get_thread_context3(spec, &ins, caller, ctx, kernel)),
        SvcId::SignalEvent
        | SvcId::ClearEvent
        | SvcId::ResetSignal
        | SvcId::WaitSynchronization
        | SvcId::CancelSynchronization
        | SvcId::CreateEvent => {
            dispatch_sync_abi(spec, &ins, caller, ctx, kernel, hle_mem);
            Ok(SvcOutcome::Continue)
        }
        SvcId::ArbitrateLock
        | SvcId::ArbitrateUnlock
        | SvcId::WaitProcessWideKeyAtomic
        | SvcId::SignalProcessWideKey
        | SvcId::WaitForAddress
        | SvcId::SignalToAddress => {
            dispatch_user_mutex_abi(spec, &ins, caller, ctx, kernel, hle_mem);
            Ok(SvcOutcome::Continue)
        }
        SvcId::SendSyncRequest => {
            handle_send_sync_request(spec, &ins, caller, tls_va, ctx, kernel, hle_mem, host, ipc)
        }
        SvcId::SendSyncRequestWithUserBuffer => handle_send_sync_request_with_user_buffer(
            spec, &ins, caller, ctx, kernel, hle_mem, host, ipc,
        ),
        SvcId::ExitProcess
        | SvcId::CloseHandle
        | SvcId::GetSystemTick
        | SvcId::ConnectToNamedPort
        | SvcId::GetProcessId
        | SvcId::Break
        | SvcId::OutputDebugString
        | SvcId::GetInfo
        | SvcId::GetResourceLimitLimitValue
        | SvcId::GetResourceLimitCurrentValue
        | SvcId::SynchronizePreemptionState => {
            dispatch_misc_abi(spec, &ins, caller, ctx, kernel, hle_mem, host, ipc)
        }
    }
}

fn handle_create_transfer_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<(), H::Error> {
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::CreateTransferMemory {
            addr: GuestVAddr::new(ins[0]),
            size: ByteLen::new(ins[1]),
            permission: MemoryPermission::from_raw(as_u32(ins[2])),
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
    }
    if let SvcPayload::Handle(gh) = resp.payload {
        write_svc_outputs(
            spec,
            ctx,
            &[u64::from(resp.result.raw()), u64::from(gh.raw())],
        );
    } else {
        ctx.set_result_code(resp.result);
    }
    Ok(())
}

fn dispatch_thread_abi<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
) {
    match spec.id {
        SvcId::StartThread => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::StartThread {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::SleepThread => {
            let _ = kernel.dispatch_svc(
                caller,
                SvcRequest::SleepThread {
                    timeout_ns: as_i64(ins[0]),
                },
                None,
            );
        }
        SvcId::GetThreadPriority => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::GetThreadPriority {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            if let SvcPayload::U32(prio) = resp.payload {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), u64::from(prio)]);
            } else {
                ctx.set_result_code(resp.result);
            }
        }
        SvcId::SetThreadPriority => {
            let priority = u8::try_from(as_u32(ins[1])).unwrap_or(u8::MAX);
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::SetThreadPriority {
                    handle: as_u32(ins[0]),
                    priority,
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::GetThreadCoreMask => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::GetThreadCoreMask {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            if let SvcPayload::CoreMask {
                ideal_core,
                affinity_mask,
            } = resp.payload
            {
                write_svc_outputs(
                    spec,
                    ctx,
                    &[
                        u64::from(resp.result.raw()),
                        u64::from(ideal_core),
                        affinity_mask,
                    ],
                );
            } else {
                ctx.set_result_code(resp.result);
            }
        }
        SvcId::SetThreadCoreMask => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::SetThreadCoreMask {
                    handle: as_u32(ins[0]),
                    ideal_core: as_i32(ins[1]),
                    affinity_mask: ins[2],
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::GetCurrentProcessorNumber => {
            let resp = kernel.dispatch_svc(caller, SvcRequest::GetCurrentProcessorNumber, None);
            if let SvcPayload::U32(core_id) = resp.payload {
                write_svc_outputs(spec, ctx, &[u64::from(core_id)]);
            }
        }
        SvcId::GetThreadId => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::GetThreadId {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            if let SvcPayload::U64(tid) = resp.payload {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), tid]);
            } else {
                ctx.set_result_code(resp.result);
            }
        }
        SvcId::SetThreadActivity => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::SetThreadActivity {
                    handle: as_u32(ins[0]),
                    activity: as_u32(ins[1]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        _ => {}
    }
}

fn dispatch_sync_abi<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
) {
    match spec.id {
        SvcId::SignalEvent => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::SignalEvent {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::ClearEvent => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::ClearEvent {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::ResetSignal => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::ResetSignal {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::WaitSynchronization => {
            handle_wait_synchronization(spec, ins, caller, ctx, kernel, hle_mem);
        }
        SvcId::CancelSynchronization => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::CancelSynchronization {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::CreateEvent => {
            let resp = kernel.dispatch_svc(caller, SvcRequest::CreateEvent, None);
            if let SvcPayload::HandlePair { first, second } = resp.payload {
                write_svc_outputs(
                    spec,
                    ctx,
                    &[
                        u64::from(resp.result.raw()),
                        u64::from(first.raw()),
                        u64::from(second.raw()),
                    ],
                );
            } else {
                ctx.set_result_code(resp.result);
            }
        }
        _ => {}
    }
}

fn dispatch_user_mutex_abi<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
) {
    let mut word_mem = GuestWordMemory::new(hle_mem);
    match spec.id {
        SvcId::ArbitrateLock => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::ArbitrateLock {
                    holding_handle: as_u32(ins[0]),
                    mutex_addr: GuestVAddr::new(ins[1]),
                    requesting_handle: as_u32(ins[2]),
                },
                Some(&mut word_mem),
            );
            if thread_state(kernel, caller) != Some(ThreadState::WaitingMutex) {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
            }
        }
        SvcId::ArbitrateUnlock => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::ArbitrateUnlock {
                    mutex_addr: GuestVAddr::new(ins[0]),
                },
                Some(&mut word_mem),
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::WaitProcessWideKeyAtomic => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::WaitProcessWideKeyAtomic {
                    mutex_addr: GuestVAddr::new(ins[0]),
                    condvar_addr: GuestVAddr::new(ins[1]),
                    thread_handle: as_u32(ins[2]),
                    timeout_ns: as_i64(ins[3]),
                },
                Some(&mut word_mem),
            );
            if thread_state(kernel, caller) != Some(ThreadState::WaitingCondVar) {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
            }
        }
        SvcId::SignalProcessWideKey => {
            let _ = kernel.dispatch_svc(
                caller,
                SvcRequest::SignalProcessWideKey {
                    condvar_addr: GuestVAddr::new(ins[0]),
                    count: as_i32(ins[1]),
                },
                Some(&mut word_mem),
            );
        }
        SvcId::WaitForAddress => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::WaitForAddress {
                    addr: GuestVAddr::new(ins[0]),
                    arb_type: as_u32(ins[1]),
                    value: as_i64(ins[2]),
                    timeout_ns: as_i64(ins[3]),
                },
                Some(&mut word_mem),
            );
            if thread_state(kernel, caller) != Some(ThreadState::WaitingCondVar) {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
            }
        }
        SvcId::SignalToAddress => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::SignalToAddress {
                    addr: GuestVAddr::new(ins[0]),
                    signal_type: as_u32(ins[1]),
                    value: as_i32(ins[2]),
                    count: as_i32(ins[3]),
                },
                Some(&mut word_mem),
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        _ => {}
    }
}

struct HostPhysicalWriter<'a, H>(&'a mut H);

impl<H: SvcHostOps> PhysicalMemoryWriter for HostPhysicalWriter<'_, H> {
    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), ResultCode> {
        self.0
            .write_physical(paddr, src, writer)
            .map_err(|_| ResultCode::KERNEL_INVALID_STATE)
    }

    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), ResultCode> {
        self.0
            .read_physical(paddr, dst)
            .map_err(|_| ResultCode::KERNEL_INVALID_ADDRESS)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "IPC sync request handler separates spec/inputs, caller, TLS, register file, kernel, RAM, host ops, and IPC bridge"
)]
fn handle_send_sync_request<R: SvcRegFile, H: SvcHostOps, I: IpcBridge>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    tls_va: GuestVAddr,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    host: &mut H,
    ipc: &mut I,
) -> Result<SvcOutcome, H::Error> {
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::SendSyncRequest {
            session_handle: as_u32(ins[0]),
        },
        None,
    );
    let final_rc = if let SvcEffect::IpcSendSyncRequest { session, .. } = resp.effect {
        let mut phys = HostPhysicalWriter(host);
        ipc.execute_sync_request_with_phys(kernel, caller, tls_va, session, hle_mem, &mut phys)
    } else {
        resp.result
    };
    for batch in kernel.take_pending_reclaim_batches() {
        host.publish_batch(&batch)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(final_rc.raw())]);
    kernel.apply_reply_delay(caller);
    Ok(ipc
        .take_stop_request()
        .map_or(SvcOutcome::Continue, SvcOutcome::SessionStopped))
}

#[expect(
    clippy::too_many_arguments,
    reason = "IPC sync request with user buffer separates spec/inputs, caller, register file, kernel, RAM, host ops, and IPC bridge"
)]
fn handle_send_sync_request_with_user_buffer<R: SvcRegFile, H: SvcHostOps, I: IpcBridge>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    host: &mut H,
    ipc: &mut I,
) -> Result<SvcOutcome, H::Error> {
    let message_buffer = GuestVAddr::new(ins[0]);
    let message_buffer_size = ByteLen::new(ins[1]);
    let session_handle = as_u32(ins[2]);
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::SendSyncRequestWithUserBuffer {
            message_buffer,
            message_buffer_size,
            session_handle,
        },
        None,
    );
    let final_rc = if let SvcEffect::IpcSendSyncRequest { session, .. } = resp.effect {
        let mut phys = HostPhysicalWriter(host);
        ipc.execute_sync_request_with_user_buffer(
            kernel,
            caller,
            message_buffer,
            message_buffer_size,
            session,
            hle_mem,
            &mut phys,
        )
    } else {
        resp.result
    };
    for batch in kernel.take_pending_reclaim_batches() {
        host.publish_batch(&batch)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(final_rc.raw())]);
    kernel.apply_reply_delay(caller);
    Ok(ipc
        .take_stop_request()
        .map_or(SvcOutcome::Continue, SvcOutcome::SessionStopped))
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards host batch publisher for CloseHandle alongside IPC/memory access"
)]
fn dispatch_misc_abi<R: SvcRegFile, H: SvcHostOps, I: IpcBridge>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    host: &mut H,
    ipc: &mut I,
) -> Result<SvcOutcome, H::Error> {
    match spec.id {
        SvcId::ExitProcess => {
            let _ = kernel.dispatch_svc(caller, SvcRequest::ExitProcess, None);
            Ok(SvcOutcome::ProcessExited)
        }
        SvcId::CloseHandle => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::CloseHandle {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            if let Some(batch) = resp.mapping_batch {
                host.publish_batch(&batch)?;
            }
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
            match resp.effect {
                SvcEffect::SessionClosed { session } => {
                    ipc.reclaim_session(kernel, session);
                    for batch in kernel.take_pending_reclaim_batches() {
                        host.publish_batch(&batch)?;
                    }
                    Ok(SvcOutcome::Continue)
                }
                SvcEffect::ThreadReclaimed { thread } => Ok(SvcOutcome::ThreadReclaimed { thread }),
                _ => Ok(SvcOutcome::Continue),
            }
        }
        SvcId::GetSystemTick => {
            let resp = kernel.dispatch_svc(caller, SvcRequest::GetSystemTick, None);
            if let SvcPayload::U64(tick) = resp.payload {
                write_svc_outputs(spec, ctx, &[tick]);
            }
            Ok(SvcOutcome::Continue)
        }
        SvcId::ConnectToNamedPort => {
            handle_connect_to_named_port(spec, ins, caller, ctx, kernel, hle_mem, ipc);
            Ok(SvcOutcome::Continue)
        }
        SvcId::GetProcessId => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::GetProcessId {
                    handle: as_u32(ins[0]),
                },
                None,
            );
            if let SvcPayload::U64(pid) = resp.payload {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), pid]);
            } else {
                ctx.set_result_code(resp.result);
            }
            Ok(SvcOutcome::Continue)
        }
        SvcId::Break => Ok(handle_break_svc(ins, caller, kernel, hle_mem, ipc)),
        SvcId::OutputDebugString => {
            handle_output_debug_string(spec, ins, caller, ctx, kernel, hle_mem);
            Ok(SvcOutcome::Continue)
        }
        SvcId::GetInfo => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::GetInfo {
                    info_type: as_u32(ins[0]),
                    handle: as_u32(ins[1]),
                    info_sub_id: ins[2],
                },
                None,
            );
            if let SvcPayload::U64(val) = resp.payload {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), val]);
            } else {
                ctx.set_result_code(resp.result);
            }
            Ok(SvcOutcome::Continue)
        }
        SvcId::GetResourceLimitLimitValue => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::GetResourceLimitLimitValue {
                    handle: as_u32(ins[0]),
                    resource: as_u32(ins[1]),
                },
                None,
            );
            if let SvcPayload::U64(val) = resp.payload {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), val]);
            } else {
                ctx.set_result_code(resp.result);
            }
            Ok(SvcOutcome::Continue)
        }
        SvcId::GetResourceLimitCurrentValue => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::GetResourceLimitCurrentValue {
                    handle: as_u32(ins[0]),
                    resource: as_u32(ins[1]),
                },
                None,
            );
            if let SvcPayload::U64(val) = resp.payload {
                write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), val]);
            } else {
                ctx.set_result_code(resp.result);
            }
            Ok(SvcOutcome::Continue)
        }
        SvcId::SynchronizePreemptionState => {
            let _ = kernel.dispatch_svc(caller, SvcRequest::SynchronizePreemptionState, None);
            Ok(SvcOutcome::Continue)
        }
        _ => Ok(SvcOutcome::Continue),
    }
}

fn handle_break_svc<I: IpcBridge>(
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    ipc: &mut I,
) -> SvcOutcome {
    let address = ins[1];
    let size = ins[2];
    let payload_u32 = if size == 4 {
        let mut buf = [0_u8; 4];
        if hle_mem
            .read_bytes(GuestVAddr::new(address), &mut buf)
            .is_ok()
        {
            Some(u32::from_le_bytes(buf))
        } else {
            None
        }
    } else {
        None
    };
    let ev = BreakEvent {
        reason: as_u32(ins[0]),
        address,
        size,
        payload_u32,
    };
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::Break {
            reason: ev.reason,
            address: ev.address,
            size: ev.size,
            payload_u32: ev.payload_u32,
        },
        None,
    );
    match resp.effect {
        SvcEffect::BreakTriggered(triggered) => {
            let _ = ipc.gaps_mut().mark_last_causal();
            SvcOutcome::GuestBreak(triggered)
        }
        _ => SvcOutcome::Continue,
    }
}

fn handle_unimplemented_svc<R: SvcRegFile, I: IpcBridge>(
    imm: u16,
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    ipc: &mut I,
    halt_on_unimplemented_svc: bool,
) -> SvcOutcome {
    if ctx.guest_arch() == GuestArch::A32 {
        kernel.record_unimplemented_a32_svc();
    }
    if let Ok(imm_u8) = u8::try_from(imm) {
        let _ = kernel.dispatch_svc(caller, SvcRequest::Unknown { imm: imm_u8 }, None);
        let _ = ipc.gaps_mut().record_unimplemented_svc(imm_u8);
    } else {
        let _ = ipc.gaps_mut().record(
            ServiceGapKey {
                service_name: String::from("svc"),
                cmd_id: u32::from(imm),
                gap_kind: ServiceGapKind::UnknownSvc,
            },
            None,
            None,
        );
    }
    ctx.set_result_code(ResultCode::KERNEL_NOT_IMPLEMENTED);
    if halt_on_unimplemented_svc {
        SvcOutcome::UnimplementedSvc { imm }
    } else {
        SvcOutcome::Continue
    }
}

fn handle_set_heap_size<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let size = ByteLen::new(ins[0]);
    let resp = kernel.dispatch_svc(caller, SvcRequest::SetHeapSize { size }, None);

    if let SvcEffect::HeapGrowthRequired { target_size, .. } = resp.effect {
        let reservation = match kernel
            .page_table_mut()
            .begin_heap_growth(target_size, |delta| host.alloc_physical(delta))
        {
            Ok(res) => res,
            Err(err) => {
                ctx.set_result_code(err.to_result_code());
                return Ok(SvcOutcome::Continue);
            }
        };

        let receipt = match host.zero_physical(
            reservation.inner.paddr,
            reservation.inner.len,
            reservation.inner.zero_kind,
        ) {
            Ok(r) => r,
            Err(host_err) => {
                let _ = kernel.page_table_mut().abort_heap_growth(reservation);
                return Err(host_err);
            }
        };

        let (outcome, batch) = match kernel
            .page_table_mut()
            .commit_heap_growth(reservation, receipt)
        {
            Ok(ok) => ok,
            Err((res, err)) => {
                let _ = kernel.page_table_mut().abort_heap_growth(res);
                ctx.set_result_code(err.to_result_code());
                return Ok(SvcOutcome::Continue);
            }
        };

        if let Err(err) = kernel.published_page_table_mut().apply_batch(&batch) {
            ctx.set_result_code(err.to_result_code());
            return Ok(SvcOutcome::Continue);
        }
        host.publish_batch(&batch)?;
        write_svc_outputs(
            spec,
            ctx,
            &[
                u64::from(ResultCode::SUCCESS.raw()),
                outcome.heap_base.get(),
            ],
        );
        return Ok(SvcOutcome::Continue);
    }

    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
        for update in &batch.va_updates {
            if let VaMappingUpdate::Unmap { va_start, len } = *update {
                host.invalidate_icache_range(va_start, len)?;
            }
        }
    }

    if let SvcPayload::U64(heap_base) = resp.payload {
        write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), heap_base]);
    } else {
        ctx.set_result_code(resp.result);
    }
    Ok(SvcOutcome::Continue)
}

fn handle_set_memory_permission<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let addr = GuestVAddr::new(ins[0]);
    let size = ByteLen::new(ins[1]);
    let permission = MemoryPermission::from_raw(as_u32(ins[2]));
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::SetMemoryPermission {
            addr,
            size,
            permission,
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
        host.invalidate_icache_range(addr, size)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_set_memory_attribute<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::SetMemoryAttribute {
            addr: GuestVAddr::new(ins[0]),
            size: ByteLen::new(ins[1]),
            mask: MemoryAttribute::from_raw(as_u32(ins[2])),
            value: MemoryAttribute::from_raw(as_u32(ins[3])),
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_set_gpu_memory_attribute<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::SetGpuMemoryAttribute {
            addr: GuestVAddr::new(ins[0]),
            size: ByteLen::new(ins[1]),
            mask: MemoryAttribute::from_raw(as_u32(ins[2])),
            value: MemoryAttribute::from_raw(as_u32(ins[3])),
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_map_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::MapMemory {
            dst: GuestVAddr::new(ins[0]),
            src: GuestVAddr::new(ins[1]),
            size: ByteLen::new(ins[2]),
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_unmap_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let dst = GuestVAddr::new(ins[0]);
    let src = GuestVAddr::new(ins[1]);
    let size = ByteLen::new(ins[2]);
    let resp = kernel.dispatch_svc(caller, SvcRequest::UnmapMemory { dst, src, size }, None);
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
        host.invalidate_icache_range(dst, size)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_map_shared_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::MapSharedMemory {
            handle: as_u32(ins[0]),
            addr: GuestVAddr::new(ins[1]),
            size: ByteLen::new(ins[2]),
            permission: MemoryPermission::from_raw(as_u32(ins[3])),
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_unmap_shared_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let handle = as_u32(ins[0]);
    let addr = GuestVAddr::new(ins[1]);
    let size = ByteLen::new(ins[2]);
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::UnmapSharedMemory { handle, addr, size },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
        host.invalidate_icache_range(addr, size)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_map_physical_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let addr = GuestVAddr::new(ins[0]);
    let size = ByteLen::new(ins[1]);
    let resp = kernel.dispatch_svc(caller, SvcRequest::MapPhysicalMemory { addr, size }, None);
    if let SvcEffect::PhysicalMemoryMapRequired { addr, size } = resp.effect {
        let reservation =
            match kernel
                .page_table_mut()
                .begin_map_physical_memory(addr, size, |len| host.alloc_physical(len))
            {
                Ok(res) => res,
                Err(err) => {
                    ctx.set_result_code(err.to_result_code());
                    return Ok(SvcOutcome::Continue);
                }
            };

        let receipt = match host.zero_physical(
            reservation.paddr,
            reservation.total_unmapped,
            KernelZeroKind::FreshAllocationZero,
        ) {
            Ok(r) => r,
            Err(host_err) => {
                let _ = kernel
                    .page_table_mut()
                    .abort_map_physical_memory(&reservation);
                return Err(host_err);
            }
        };

        let batch = match kernel
            .page_table_mut()
            .commit_map_physical_memory(reservation, receipt)
        {
            Ok(b) => b,
            Err((res, err)) => {
                let _ = kernel.page_table_mut().abort_map_physical_memory(&res);
                ctx.set_result_code(err.to_result_code());
                return Ok(SvcOutcome::Continue);
            }
        };

        if let Err(err) = kernel.published_page_table_mut().apply_batch(&batch) {
            ctx.set_result_code(err.to_result_code());
            return Ok(SvcOutcome::Continue);
        }
        host.publish_batch(&batch)?;
        write_svc_outputs(spec, ctx, &[u64::from(ResultCode::SUCCESS.raw())]);
        return Ok(SvcOutcome::Continue);
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_unmap_physical_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let addr = GuestVAddr::new(ins[0]);
    let size = ByteLen::new(ins[1]);
    let resp = kernel.dispatch_svc(caller, SvcRequest::UnmapPhysicalMemory { addr, size }, None);
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
        host.invalidate_icache_range(addr, size)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_map_transfer_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::MapTransferMemory {
            handle: as_u32(ins[0]),
            addr: GuestVAddr::new(ins[1]),
            size: ByteLen::new(ins[2]),
            permission: MemoryPermission::from_raw(as_u32(ins[3])),
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn handle_unmap_transfer_memory<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    host: &mut H,
) -> Result<SvcOutcome, H::Error> {
    let addr = GuestVAddr::new(ins[1]);
    let size = ByteLen::new(ins[2]);
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::UnmapTransferMemory {
            handle: as_u32(ins[0]),
            addr,
            size,
        },
        None,
    );
    if let Some(batch) = resp.mapping_batch {
        host.publish_batch(&batch)?;
        host.invalidate_icache_range(addr, size)?;
    }
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
    Ok(SvcOutcome::Continue)
}

fn dispatch_cache_abi<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
) {
    match spec.id {
        SvcId::FlushEntireDataCache => {
            let _ = kernel.dispatch_svc(caller, SvcRequest::FlushEntireDataCache, None);
        }
        SvcId::FlushDataCache => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::FlushDataCache {
                    addr: GuestVAddr::new(ins[0]),
                    size: ByteLen::new(ins[1]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        SvcId::FlushProcessDataCache => {
            let resp = kernel.dispatch_svc(
                caller,
                SvcRequest::FlushProcessDataCache {
                    handle: as_u32(ins[0]),
                    addr: GuestVAddr::new(ins[1]),
                    size: ByteLen::new(ins[2]),
                },
                None,
            );
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
        }
        _ => {}
    }
}

fn handle_get_thread_context3<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
) -> SvcOutcome {
    let out_context = GuestVAddr::new(ins[0]);
    let handle = as_u32(ins[1]);
    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::GetThreadContext3 {
            out_context,
            handle,
        },
        None,
    );
    if let SvcEffect::ReadThreadContext {
        thread,
        out_context,
    } = resp.effect
    {
        write_svc_outputs(
            spec,
            ctx,
            &[u64::from(ResultCode::KERNEL_NOT_IMPLEMENTED.raw())],
        );
        return SvcOutcome::GetThreadContext3 {
            target: thread,
            out_context,
        };
    }
    ctx.set_result_code(resp.result);
    SvcOutcome::Continue
}

fn handle_query_memory<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
) {
    let out_info_ptr = GuestVAddr::new(ins[0]);
    let addr = GuestVAddr::new(ins[1]);
    let resp = kernel.dispatch_svc(caller, SvcRequest::QueryMemory { addr }, None);
    if let SvcPayload::QueryMemory { info, page_info } = resp.payload {
        let mut raw = [0_u8; MemoryInfo::SIZE];
        if info.write_le_bytes(&mut raw).is_err()
            || hle_mem
                .write_bytes(out_info_ptr, WriterId::HleService(0), &raw)
                .is_err()
        {
            ctx.set_result_code(ResultCode::KERNEL_INVALID_POINTER);
            return;
        }
        write_svc_outputs(
            spec,
            ctx,
            &[u64::from(resp.result.raw()), u64::from(page_info.flags)],
        );
    } else {
        ctx.set_result_code(resp.result);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "CreateThread handler separates spec/inputs, caller, register file, kernel, RAM, host ops, and TLS allocator"
)]
fn handle_create_thread<R: SvcRegFile, H: SvcHostOps>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    host: &mut H,
    tls_allocator: &mut TlsSlotAllocator,
) -> Result<SvcOutcome, H::Error> {
    let entry = GuestVAddr::new(ins[0]);
    let arg = ins[1];
    let stack_top = GuestVAddr::new(ins[2]);
    let prio_u32 = as_u32(ins[3]);
    let ideal_core = as_i32(ins[4]);

    let priority = u8::try_from(prio_u32).unwrap_or(u8::MAX);
    if priority > MAX_THREAD_PRIORITY {
        let resp = kernel.dispatch_svc(
            caller,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry,
                arg,
                stack_top,
                tls_addr: GuestVAddr::ZERO,
                priority: u8::MAX,
                ideal_core,
                affinity_mask: 0,
            }),
            None,
        );
        ctx.set_result_code(resp.result);
        return Ok(SvcOutcome::Continue);
    }

    let tls_va = match tls_allocator.allocate_slot(kernel, host)? {
        Ok(va) => va,
        Err(rc) => {
            ctx.set_result_code(rc);
            return Ok(SvcOutcome::Continue);
        }
    };

    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::CreateThread(ThreadCreateParams {
            entry,
            arg,
            stack_top,
            tls_addr: tls_va,
            priority,
            ideal_core,
            affinity_mask: 0,
        }),
        None,
    );
    if let SvcPayload::Handle(gh) = resp.payload {
        let tls_slot_len = ByteLen::new(u64::try_from(TLS_SLOT_SIZE).unwrap_or(0));
        let handle_offset = ByteLen::new(u64::try_from(TLS_MAIN_THREAD_HANDLE_OFFSET).unwrap_or(0));
        let tls_init = hle_mem
            .zero_range(tls_va, tls_slot_len, WriterId::HleService(0))
            .and_then(|()| {
                let handle_va =
                    tls_va
                        .checked_add(handle_offset)
                        .ok_or(GuestAccessError::AddressOverflow {
                            addr: tls_va,
                            len: handle_offset,
                        })?;
                hle_mem.write_bytes(handle_va, WriterId::HleService(0), &gh.raw().to_le_bytes())
            });
        if let Err(err) = tls_init {
            let _ = kernel.close_ipc_handles_rollback(&[gh]);
            tls_allocator.release_slot(tls_va);
            ctx.set_result_code(map_guest_access_error(err));
            return Ok(SvcOutcome::Continue);
        }

        write_svc_outputs(
            spec,
            ctx,
            &[u64::from(resp.result.raw()), u64::from(gh.raw())],
        );
        if let Ok(thread_handle) = kernel.handle_table().resolve_without_pseudo(gh.raw()) {
            return Ok(SvcOutcome::ThreadCreated {
                thread_handle,
                entry,
                arg,
                stack_top,
                tls_va,
            });
        }
    } else {
        ctx.set_result_code(resp.result);
        tls_allocator.release_slot(tls_va);
    }

    Ok(SvcOutcome::Continue)
}

fn handle_wait_synchronization<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
) {
    let handles_ptr = GuestVAddr::new(ins[0]);
    let count_i32 = as_i32(ins[1]);
    let timeout_ns = as_i64(ins[2]);

    let Ok(count) = usize::try_from(count_i32) else {
        ctx.set_result_code(ResultCode::KERNEL_OUT_OF_RANGE);
        return;
    };
    if count > MAX_WAIT_HANDLES {
        ctx.set_result_code(ResultCode::KERNEL_OUT_OF_RANGE);
        return;
    }

    let mut handles = Vec::with_capacity(count);
    if count > 0 {
        let Some(byte_len) = count.checked_mul(4) else {
            ctx.set_result_code(ResultCode::KERNEL_OUT_OF_RANGE);
            return;
        };
        let mut raw_bytes = vec![0_u8; byte_len];
        if hle_mem.read_bytes(handles_ptr, &mut raw_bytes).is_err() {
            ctx.set_result_code(ResultCode::KERNEL_INVALID_POINTER);
            return;
        }
        let (chunks, _) = raw_bytes.as_chunks::<4>();
        for chunk in chunks {
            handles.push(u32::from_le_bytes(*chunk));
        }
    }

    let resp = kernel.dispatch_svc(
        caller,
        SvcRequest::WaitSynchronization {
            handles,
            timeout_ns,
        },
        None,
    );
    if thread_state(kernel, caller) != Some(ThreadState::WaitingSync) {
        if let SvcPayload::U32(idx) = resp.payload {
            write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw()), u64::from(idx)]);
        } else {
            ctx.set_result_code(resp.result);
        }
    }
}

fn handle_connect_to_named_port<R: SvcRegFile, I: IpcBridge>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
    ipc: &mut I,
) {
    let name_ptr = GuestVAddr::new(ins[0]);
    let mut name_bytes = Vec::with_capacity(MAX_PORT_NAME_LEN);
    let mut found_nul = false;

    for offset in 0..MAX_PORT_NAME_LEN {
        let Some(offset_u64) = u64::try_from(offset).ok() else {
            ctx.set_result_code(ResultCode::KERNEL_OUT_OF_RANGE);
            return;
        };
        let Some(addr) = name_ptr.checked_add(ByteLen::new(offset_u64)) else {
            ctx.set_result_code(ResultCode::KERNEL_INVALID_POINTER);
            return;
        };
        let mut byte = [0_u8; 1];
        if hle_mem.read_bytes(addr, &mut byte).is_err() {
            ctx.set_result_code(ResultCode::KERNEL_INVALID_POINTER);
            return;
        }
        if byte[0] == 0 {
            found_nul = true;
            break;
        }
        name_bytes.push(byte[0]);
    }

    if !found_nul {
        ctx.set_result_code(ResultCode::KERNEL_OUT_OF_RANGE);
        return;
    }

    let name = String::from_utf8_lossy(&name_bytes).into_owned();
    let resp = kernel.dispatch_svc(caller, SvcRequest::ConnectToNamedPort { name }, None);
    if let SvcEffect::SessionConnected { session, port_name } = resp.effect
        && let Err(err) = ipc.attach_port_session(session, &port_name)
    {
        if let SvcPayload::Handle(gh) = resp.payload {
            let _ = kernel.close_ipc_handles_rollback(&[gh]);
        }
        ctx.set_result_code(err);
        return;
    }
    if let SvcPayload::Handle(gh) = resp.payload {
        write_svc_outputs(
            spec,
            ctx,
            &[u64::from(resp.result.raw()), u64::from(gh.raw())],
        );
    } else {
        ctx.set_result_code(resp.result);
    }
}

fn handle_output_debug_string<R: SvcRegFile>(
    spec: &SvcAbiSpec,
    ins: &[u64; 6],
    caller: KernelObjectHandle,
    ctx: &mut R,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
) {
    let ptr = GuestVAddr::new(ins[0]);
    let raw_len = ins[1];
    let clamped_len = usize::try_from(raw_len)
        .unwrap_or(MAX_DEBUG_STRING_BYTES)
        .min(MAX_DEBUG_STRING_BYTES);

    let mut bytes = vec![0_u8; clamped_len];
    if !bytes.is_empty() && hle_mem.read_bytes(ptr, &mut bytes).is_err() {
        ctx.set_result_code(ResultCode::KERNEL_INVALID_POINTER);
        return;
    }

    let resp = kernel.dispatch_svc(caller, SvcRequest::OutputDebugString { bytes }, None);
    write_svc_outputs(spec, ctx, &[u64::from(resp.result.raw())]);
}

fn find_free_kernel_map_page(kernel: &KernelState) -> Option<GuestVAddr> {
    let pt = kernel.page_table();
    pt.find_free_area(
        pt.kernel_map_region(),
        ByteLen::new(GUEST_PAGE_SIZE),
        GUEST_PAGE_SIZE,
    )
}

fn thread_state(kernel: &KernelState, handle: KernelObjectHandle) -> Option<ThreadState> {
    kernel
        .objects()
        .get(handle)
        .ok()
        .and_then(KObject::as_thread)
        .map(|t| t.state)
}

const fn map_guest_access_error(err: GuestAccessError) -> ResultCode {
    match err {
        GuestAccessError::Alignment { .. } | GuestAccessError::AddressOverflow { .. } => {
            ResultCode::KERNEL_INVALID_ADDRESS
        }
        GuestAccessError::Unmapped { .. }
        | GuestAccessError::PermissionDenied { .. }
        | GuestAccessError::BufferLengthMismatch { .. }
        | GuestAccessError::CoherenceFault { .. } => ResultCode::KERNEL_INVALID_POINTER,
    }
}

const fn as_u32(val: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

const fn as_i32(val: u64) -> i32 {
    let [b0, b1, b2, b3, ..] = val.to_le_bytes();
    i32::from_le_bytes([b0, b1, b2, b3])
}

const fn as_i64(val: u64) -> i64 {
    i64::from_le_bytes(val.to_le_bytes())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{
        GuestAccessError, GuestMemoryAccess, GuestPod, KernelZeroKind, MappingEpochClock,
    };
    use viberden_types::{
        ByteLen, CpuContext, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr, KernelObjectHandle, TitleId,
        WriterId,
    };

    use super::{
        GuestWordMemory, MAX_PORT_NAME_LEN, SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc,
    };
    use crate::handle_table::PSEUDO_HANDLE_CURRENT_THREAD;
    use crate::homebrew::{TLS_MAIN_THREAD_HANDLE_OFFSET, TLS_SLOT_SIZE};
    use crate::ipc::{IpcBridge, ServiceGapKey, ServiceGapKind, ServiceGapReport};
    use crate::kernel_objects::{DEFAULT_MAX_KERNEL_OBJECTS, KSharedMemory, ThreadState};
    use crate::memory_types::{
        AddressSpaceKind, MemoryAttribute, MemoryInfo, MemoryPermission, MemoryState, RegionBounds,
    };
    use crate::page_table::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_39, HOS_REGION_ALIGNMENT, PageTableConfig,
        ZeroedPhysicalReceipt,
    };
    use crate::published_table::MappingChangeBatch;
    use crate::result::ResultCode;
    use crate::scheduler::ThreadCreateParams;
    use crate::svc::{
        BreakEvent, InfoType, KernelConfig, KernelState, MAX_WAIT_HANDLES, SvcId, SvcPayload,
        SvcRequest,
    };
    use crate::user_mutex::{HANDLE_WAIT_MASK, UserWordMemory};

    #[derive(Default)]
    struct MockMemory {
        bytes: BTreeMap<u64, u8>,
        last_writer: Option<WriterId>,
        fail_writes: bool,
        fail_write_bytes_only: bool,
    }

    impl MockMemory {
        fn map_zeroed(&mut self, addr: GuestVAddr, len: usize) {
            for i in 0..len {
                self.bytes.insert(addr.get().saturating_add(i as u64), 0);
            }
        }

        fn write_raw(&mut self, addr: GuestVAddr, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                self.bytes.insert(addr.get().saturating_add(i as u64), b);
            }
        }

        fn read_u32_raw(&self, addr: GuestVAddr) -> u32 {
            let mut buf = [0_u8; 4];
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = *self
                    .bytes
                    .get(&addr.get().saturating_add(i as u64))
                    .unwrap();
            }
            u32::from_le_bytes(buf)
        }
        fn write_bytes_inner(
            &mut self,
            addr: GuestVAddr,
            writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            let total = ByteLen::new(src.len() as u64);
            if addr.checked_add(total).is_none() {
                return Err(GuestAccessError::AddressOverflow { addr, len: total });
            }
            if self.fail_writes {
                return Err(GuestAccessError::PermissionDenied { addr, len: total });
            }
            self.last_writer = Some(writer);
            for (i, &b) in src.iter().enumerate() {
                let a = addr.checked_add(ByteLen::new(i as u64)).unwrap();
                if !self.bytes.contains_key(&a.get()) {
                    return Err(GuestAccessError::Unmapped {
                        addr: a,
                        len: ByteLen::new(1),
                    });
                }
                self.bytes.insert(a.get(), b);
            }
            Ok(())
        }
    }

    impl GuestMemoryAccess for MockMemory {
        fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            let total = ByteLen::new(dst.len() as u64);
            if addr.checked_add(total).is_none() {
                return Err(GuestAccessError::AddressOverflow { addr, len: total });
            }
            for (i, slot) in dst.iter_mut().enumerate() {
                let a = addr.checked_add(ByteLen::new(i as u64)).unwrap();
                let Some(&b) = self.bytes.get(&a.get()) else {
                    return Err(GuestAccessError::Unmapped {
                        addr: a,
                        len: ByteLen::new(1),
                    });
                };
                *slot = b;
            }
            Ok(())
        }

        fn write_bytes(
            &mut self,
            addr: GuestVAddr,
            writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            if self.fail_write_bytes_only {
                return Err(GuestAccessError::PermissionDenied {
                    addr,
                    len: ByteLen::new(src.len() as u64),
                });
            }
            self.write_bytes_inner(addr, writer, src)
        }

        fn zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
        ) -> Result<(), GuestAccessError> {
            let zeros = vec![0_u8; usize::try_from(len.get()).unwrap()];
            self.write_bytes_inner(addr, writer, &zeros)
        }

        fn kernel_zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
            _kind: KernelZeroKind,
        ) -> Result<(), GuestAccessError> {
            self.zero_range(addr, len, writer)
        }
    }

    #[expect(
        clippy::struct_excessive_bools,
        reason = "test host mock uses independent boolean fault-injection flags"
    )]
    struct MockHost {
        next_paddr: u64,
        published_batches: Vec<MappingChangeBatch>,
        icache_invalidations: Vec<(GuestVAddr, ByteLen)>,
        zeroed_ranges: Vec<(GuestPAddr, ByteLen, KernelZeroKind)>,
        physical_writes: Vec<(GuestPAddr, Vec<u8>, WriterId)>,
        physical_mem: BTreeMap<u64, u8>,
        fail_alloc: bool,
        fail_zero: bool,
        fail_write_physical: bool,
        fail_read_physical: bool,
    }

    impl MockHost {
        fn new() -> Self {
            Self {
                next_paddr: 0x0010_0000,
                published_batches: Vec::new(),
                icache_invalidations: Vec::new(),
                zeroed_ranges: Vec::new(),
                physical_writes: Vec::new(),
                physical_mem: BTreeMap::new(),
                fail_alloc: false,
                fail_zero: false,
                fail_write_physical: false,
                fail_read_physical: false,
            }
        }
    }

    impl SvcHostOps for MockHost {
        type Error = &'static str;

        fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), Self::Error> {
            self.published_batches.push(batch.clone());
            Ok(())
        }

        fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
            if self.fail_alloc {
                return None;
            }
            let aligned = self.next_paddr.saturating_add(0xFFF) & !0xFFF;
            self.next_paddr = aligned.saturating_add(len.get());
            Some(GuestPAddr::new(aligned))
        }

        fn zero_physical(
            &mut self,
            paddr: GuestPAddr,
            len: ByteLen,
            kind: KernelZeroKind,
        ) -> Result<ZeroedPhysicalReceipt, Self::Error> {
            if self.fail_zero {
                return Err("zero failed");
            }
            self.zeroed_ranges.push((paddr, len, kind));
            Ok(ZeroedPhysicalReceipt { paddr, len, kind })
        }

        fn write_physical(
            &mut self,
            paddr: GuestPAddr,
            src: &[u8],
            writer: WriterId,
        ) -> Result<(), Self::Error> {
            if self.fail_write_physical {
                return Err("write_physical failed");
            }
            for (i, &b) in src.iter().enumerate() {
                self.physical_mem
                    .insert(paddr.get().saturating_add(i as u64), b);
            }
            self.physical_writes.push((paddr, src.to_vec(), writer));
            Ok(())
        }

        fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), Self::Error> {
            if self.fail_read_physical {
                return Err("read_physical failed");
            }
            for (i, slot) in dst.iter_mut().enumerate() {
                let pa = paddr.get().saturating_add(i as u64);
                *slot = self.physical_mem.get(&pa).copied().unwrap_or(0);
            }
            Ok(())
        }

        fn invalidate_icache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), Self::Error> {
            self.icache_invalidations.push((addr, len));
            Ok(())
        }
    }

    #[derive(Default)]
    struct MockIpc {
        gaps: ServiceGapReport,
        attached_sessions: Vec<(KernelObjectHandle, String)>,
        reclaimed_sessions: Vec<KernelObjectHandle>,
        sync_requests: Vec<(KernelObjectHandle, GuestVAddr, KernelObjectHandle)>,
        sync_return: ResultCode,
        attach_error: Option<ResultCode>,
    }

    impl IpcBridge for MockIpc {
        fn execute_sync_request(
            &mut self,
            _kernel: &mut KernelState,
            caller: KernelObjectHandle,
            tls_va: GuestVAddr,
            session: KernelObjectHandle,
            _hle_mem: &mut dyn GuestMemoryAccess,
        ) -> ResultCode {
            self.sync_requests.push((caller, tls_va, session));
            self.sync_return
        }

        fn attach_port_session(
            &mut self,
            session: KernelObjectHandle,
            port_name: &str,
        ) -> Result<(), ResultCode> {
            if let Some(err) = self.attach_error {
                return Err(err);
            }
            self.attached_sessions.push((session, port_name.to_owned()));
            Ok(())
        }

        fn reclaim_session(&mut self, _kernel: &mut KernelState, session: KernelObjectHandle) {
            self.reclaimed_sessions.push(session);
        }

        fn gaps(&self) -> &ServiceGapReport {
            &self.gaps
        }

        fn gaps_mut(&mut self) -> &mut ServiceGapReport {
            &mut self.gaps
        }

        fn gpu_counters(&self) -> crate::runner::HeadlessGpuCounters {
            crate::runner::HeadlessGpuCounters::default()
        }
    }

    fn make_kernel_and_main() -> (KernelState, KernelObjectHandle, GuestVAddr) {
        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
            max_threads: 32,
            program_id: TitleId::new(0x0100_0000_0000_1234),
            process_id: 77,
        };
        let mut kernel = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let tls_va = kernel.page_table().kernel_map_region().start;
        let stack_top = kernel
            .page_table()
            .stack_region()
            .start
            .checked_add(ByteLen::new(0x10000))
            .unwrap();
        let dummy_caller = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let create_resp = kernel.dispatch_svc(
            dummy_caller,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: GuestVAddr::new(HOS_ASLR_START_39),
                arg: 0,
                stack_top,
                tls_addr: tls_va,
                priority: 44,
                ideal_core: 0,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(guest_handle) = create_resp.payload else {
            panic!("main thread creation failed");
        };
        let main_h = kernel
            .handle_table()
            .resolve_without_pseudo(guest_handle.raw())
            .unwrap();
        let start_resp = kernel.dispatch_svc(
            main_h,
            SvcRequest::StartThread {
                handle: guest_handle.raw(),
            },
            None,
        );
        assert_eq!(start_resp.result, ResultCode::SUCCESS);
        (kernel, main_h, tls_va)
    }

    #[test]
    fn guest_word_memory_attributes_hle_service_writer_and_maps_errors() {
        let mut mem = MockMemory::default();
        let addr = GuestVAddr::new(0x2000_1000);
        mem.map_zeroed(addr, 8);
        mem.write_raw(addr, &0x1122_3344_u32.to_le_bytes());

        {
            let mut gwm = GuestWordMemory::new(&mut mem);
            assert_eq!(gwm.load_u32(addr), Ok(0x1122_3344));
            assert_eq!(
                gwm.compare_exchange_u32(addr, 0x9999_9999, 0x5566_7788),
                Ok(Err(0x1122_3344))
            );
            assert_eq!(
                gwm.compare_exchange_u32(addr, 0x1122_3344, 0x5566_7788),
                Ok(Ok(0x1122_3344))
            );
            assert_eq!(gwm.load_u32(addr), Ok(0x5566_7788));
            assert_eq!(
                gwm.load_u32(GuestVAddr::new(0x9999_0000)),
                Err(ResultCode::KERNEL_INVALID_POINTER)
            );
            assert_eq!(
                gwm.load_u32(GuestVAddr::new(u64::MAX)),
                Err(ResultCode::KERNEL_INVALID_ADDRESS)
            );
        }
        assert_eq!(mem.last_writer, Some(WriterId::HleService(0)));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive memory SVC register marshaling and batch publication scenario"
    )]
    fn memory_svcs_marshal_registers_publish_batches_and_invalidate_icache() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::new();

        // 0x01 SetHeapSize (grow 2 MiB)
        let mut ctx = CpuContext::default();
        ctx.x[1] = HOS_REGION_ALIGNMENT;
        let outcome = handle_svc(
            u16::from(SvcId::SetHeapSize.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(outcome, SvcOutcome::Continue);
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        let heap_base = GuestVAddr::new(ctx.x[1]);
        assert_eq!(heap_base, kernel.page_table().heap_region().start);
        assert_eq!(host.published_batches.len(), 1);
        assert_eq!(host.zeroed_ranges.len(), 1);
        assert_eq!(host.zeroed_ranges[0].2, KernelZeroKind::HeapGrowthZero);

        // 0x02 SetMemoryPermission (X0=addr, X1=size, W2=perm) -> publishes + invalidates icache
        let mut ctx = CpuContext::default();
        ctx.x[0] = heap_base.get();
        ctx.x[1] = GUEST_PAGE_SIZE;
        ctx.x[2] = u64::from(MemoryPermission::READ.raw());
        handle_svc(
            u16::from(SvcId::SetMemoryPermission.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(host.published_batches.len(), 2);
        assert_eq!(
            host.icache_invalidations.last().copied(),
            Some((heap_base, ByteLen::new(GUEST_PAGE_SIZE)))
        );

        // 0x03 SetMemoryAttribute (X0=addr, X1=size, W2=mask, W3=val)
        let mut ctx = CpuContext::default();
        ctx.x[0] = heap_base.get();
        ctx.x[1] = GUEST_PAGE_SIZE;
        ctx.x[2] = u64::from(MemoryAttribute::UNCACHED.raw());
        ctx.x[3] = u64::from(MemoryAttribute::UNCACHED.raw());
        handle_svc(
            u16::from(SvcId::SetMemoryAttribute.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(host.published_batches.len(), 3);

        // 0x04 MapMemory & 0x05 UnmapMemory (X0=dst, X1=src, X2=size)
        let src_page = heap_base
            .checked_add(ByteLen::new(GUEST_PAGE_SIZE))
            .unwrap();
        let dst_page = kernel.page_table().stack_region().start;
        let mut ctx = CpuContext::default();
        ctx.x[0] = dst_page.get();
        ctx.x[1] = src_page.get();
        ctx.x[2] = GUEST_PAGE_SIZE;
        handle_svc(
            u16::from(SvcId::MapMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(host.published_batches.len(), 4);

        let mut ctx = CpuContext::default();
        ctx.x[0] = dst_page.get();
        ctx.x[1] = src_page.get();
        ctx.x[2] = GUEST_PAGE_SIZE;
        handle_svc(
            u16::from(SvcId::UnmapMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(host.published_batches.len(), 5);
        assert_eq!(
            host.icache_invalidations.last().copied(),
            Some((dst_page, ByteLen::new(GUEST_PAGE_SIZE)))
        );

        // 0x06 QueryMemory (X0=out_info_ptr, X1=sentinel unused, X2=addr) -> W0=res, W1=page_info
        let out_ptr = GuestVAddr::new(0x5000_0000);
        mem.map_zeroed(out_ptr, MemoryInfo::SIZE);
        let mut ctx = CpuContext::default();
        ctx.x[0] = out_ptr.get();
        ctx.x[1] = 0xDEAD_BEEF_CAFE_BABE; // X1 is NOT an input; must be ignored on read
        ctx.x[2] = src_page.get();
        handle_svc(
            u16::from(SvcId::QueryMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 0);
        let mut raw_info = [0_u8; MemoryInfo::SIZE];
        mem.read_bytes(out_ptr, &mut raw_info).unwrap();
        let decoded = MemoryInfo::from_le_bytes(&raw_info).unwrap();
        assert_eq!(decoded.base_address, src_page);
        assert_eq!(decoded.state(), Some(MemoryState::Normal));
        assert_eq!(decoded.permission, MemoryPermission::READ_WRITE);

        // QueryMemory to unmapped output pointer -> KERNEL_INVALID_POINTER
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0x9999_0000;
        ctx.x[2] = src_page.get();
        handle_svc(
            u16::from(SvcId::QueryMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_INVALID_POINTER.raw())
        );

        // 0x13 MapSharedMemory & 0x14 UnmapSharedMemory
        let shm_paddr = host.alloc_physical(ByteLen::new(GUEST_PAGE_SIZE)).unwrap();
        let shm_obj = kernel
            .create_shared_memory_object(KSharedMemory {
                paddr: shm_paddr,
                size: ByteLen::new(GUEST_PAGE_SIZE),
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            })
            .unwrap();
        let shm_gh = kernel.insert_ipc_handle(shm_obj).unwrap();
        let shm_va = kernel
            .page_table()
            .kernel_map_region()
            .start
            .checked_add(ByteLen::new(0x10_0000))
            .unwrap();

        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(shm_gh.raw());
        ctx.x[1] = shm_va.get();
        ctx.x[2] = GUEST_PAGE_SIZE;
        ctx.x[3] = u64::from(MemoryPermission::READ.raw());
        handle_svc(
            u16::from(SvcId::MapSharedMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(host.published_batches.len(), 6);

        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(shm_gh.raw());
        ctx.x[1] = shm_va.get();
        ctx.x[2] = GUEST_PAGE_SIZE;
        handle_svc(
            u16::from(SvcId::UnmapSharedMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(host.published_batches.len(), 7);
        assert_eq!(
            host.icache_invalidations.last().copied(),
            Some((shm_va, ByteLen::new(GUEST_PAGE_SIZE)))
        );

        // 0x15 CreateTransferMemory (X1=addr, X2=size, W3=perm) -> W0=res, W1=handle
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::MAX; // must be overwritten with SUCCESS (0)
        ctx.x[1] = src_page.get();
        ctx.x[2] = GUEST_PAGE_SIZE;
        ctx.x[3] = u64::from(MemoryPermission::READ_WRITE.raw());
        handle_svc(
            u16::from(SvcId::CreateTransferMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_ne!(ctx.x[1], 0);
        assert_ne!(ctx.x[1], src_page.get());
        let tmem_gh = u32::try_from(ctx.x[1]).unwrap();
        assert!(
            kernel
                .handle_table()
                .resolve_without_pseudo(tmem_gh)
                .is_ok()
        );
        assert_eq!(host.published_batches.len(), 8);

        // Close TransferMemory handle so SetHeapSize shrink is no longer blocked by LOCKED.
        let mut close_ctx = CpuContext::default();
        close_ctx.x[0] = u64::from(tmem_gh);
        handle_svc(
            u16::from(SvcId::CloseHandle.as_u8()),
            main_h,
            tls_va,
            &mut close_ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(close_ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(host.published_batches.len(), 9);

        // 0x01 SetHeapSize shrink to 0 -> publishes unmap batch + invalidates icache
        let mut ctx = CpuContext::default();
        ctx.x[1] = 0;
        handle_svc(
            u16::from(SvcId::SetHeapSize.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], heap_base.get());
        assert_eq!(host.published_batches.len(), 10);
        assert_eq!(
            host.icache_invalidations.last().copied(),
            Some((heap_base, ByteLen::new(HOS_REGION_ALIGNMENT)))
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive thread and info SVC register marshaling scenario"
    )]
    fn thread_and_info_svcs_marshal_exact_registers_and_allocate_tls() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::new();

        // 0x08 CreateThread (X1=entry, X2=arg, X3=stack_top, W4=prio, W5=core) -> W0=res, W1=handle
        let expected_tls_page = kernel.page_table().kernel_map_region().start;
        mem.map_zeroed(expected_tls_page, usize::try_from(GUEST_PAGE_SIZE).unwrap());
        let mut ctx = CpuContext::default();
        ctx.x[1] = HOS_ASLR_START_39 + 0x100;
        ctx.x[2] = 0x1234_5678_9ABC_DEF0;
        ctx.x[3] = 0x2000_0000;
        ctx.x[4] = 32;
        ctx.x[5] = 1;
        let outcome = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        let child_gh = u32::try_from(ctx.x[1]).unwrap();
        assert_ne!(child_gh, 0);
        let SvcOutcome::ThreadCreated {
            entry,
            arg,
            stack_top,
            tls_va: child_tls,
            ..
        } = outcome
        else {
            panic!("expected ThreadCreated");
        };
        assert_eq!(entry, GuestVAddr::new(HOS_ASLR_START_39 + 0x100));
        assert_eq!(arg, 0x1234_5678_9ABC_DEF0);
        assert_eq!(stack_top, GuestVAddr::new(0x2000_0000));
        assert_eq!(child_tls, expected_tls_page);
        assert_eq!(
            mem.read_u32_raw(
                child_tls
                    .checked_add(ByteLen::new(TLS_MAIN_THREAD_HANDLE_OFFSET as u64))
                    .unwrap()
            ),
            child_gh
        );

        // Second thread reuses slot 1 (offset 0x200) on the same TLS page without new mapping.
        let batches_before = host.published_batches.len();
        let mut ctx2 = CpuContext::default();
        ctx2.x[1] = HOS_ASLR_START_39 + 0x200;
        ctx2.x[3] = 0x2001_0000;
        ctx2.x[4] = 40;
        ctx2.x[5] = 0;
        let out2 = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx2,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(host.published_batches.len(), batches_before);
        let SvcOutcome::ThreadCreated {
            tls_va: second_tls, ..
        } = out2
        else {
            panic!("expected second ThreadCreated");
        };
        assert_eq!(
            second_tls,
            expected_tls_page
                .checked_add(ByteLen::new(TLS_SLOT_SIZE as u64))
                .unwrap()
        );

        // Invalid priority (> 63) fails without allocating a new page.
        let mut bad_prio = CpuContext::default();
        bad_prio.x[4] = 64;
        handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut bad_prio,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            bad_prio.x[0],
            u64::from(ResultCode::KERNEL_INVALID_PRIORITY.raw())
        );

        // 0x09 StartThread (W0=handle)
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(child_gh);
        handle_svc(
            u16::from(SvcId::StartThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        // 0x0C GetThreadPriority (W1=handle -> W0=res, W1=prio)
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0x9999; // X0 is not input
        ctx.x[1] = u64::from(child_gh);
        handle_svc(
            u16::from(SvcId::GetThreadPriority.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 32);

        // 0x0D SetThreadPriority (W0=handle, W1=prio)
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(child_gh);
        ctx.x[1] = 28;
        handle_svc(
            u16::from(SvcId::SetThreadPriority.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        // 0x0F SetThreadCoreMask (W0=handle, W1=ideal_core, X2=affinity)
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(child_gh);
        ctx.x[1] = 2;
        ctx.x[2] = 0b110;
        handle_svc(
            u16::from(SvcId::SetThreadCoreMask.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        // 0x0E GetThreadCoreMask (W2=handle -> W0=res, W1=ideal_core, X2=affinity)
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0xAAAA;
        ctx.x[1] = 0xBBBB;
        ctx.x[2] = u64::from(child_gh);
        handle_svc(
            u16::from(SvcId::GetThreadCoreMask.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 2);
        assert_eq!(ctx.x[2], 0b110);

        // 0x10 GetCurrentProcessorNumber (no ResultCode, returns core directly in W0)
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0xDEAD_BEEF_FFFF_FFFF;
        handle_svc(
            u16::from(SvcId::GetCurrentProcessorNumber.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);

        // 0x1E GetSystemTick (no ResultCode, returns 64-bit tick directly in X0)
        kernel.set_system_tick(0x0123_4567_89AB_CDEF);
        let mut ctx = CpuContext::default();
        handle_svc(
            u16::from(SvcId::GetSystemTick.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0x0123_4567_89AB_CDEF);

        // 0x0B SleepThread preserves X0 (void return)
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0; // yield
        handle_svc(
            u16::from(SvcId::SleepThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);

        let mut ctx = CpuContext::default();
        let sentinel_ns = 1_000_000_u64;
        ctx.x[0] = sentinel_ns;
        handle_svc(
            u16::from(SvcId::SleepThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], sentinel_ns);

        // 0x24 GetProcessId (W1=handle -> W0=res, X1=pid)
        let mut ctx = CpuContext::default();
        ctx.x[1] = u64::from(PSEUDO_HANDLE_CURRENT_THREAD);
        handle_svc(
            u16::from(SvcId::GetProcessId.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 77);

        // 0x25 GetThreadId (W1=handle -> W0=res, X1=tid)
        let mut ctx = CpuContext::default();
        ctx.x[1] = u64::from(child_gh);
        handle_svc(
            u16::from(SvcId::GetThreadId.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 2);

        // 0x29 GetInfo (W1=type, W2=handle, X3=sub_id -> W0=res, X1=val)
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0xDEAD;
        ctx.x[1] = u64::from(InfoType::ProgramId as u32);
        ctx.x[2] = 0;
        ctx.x[3] = 0;
        handle_svc(
            u16::from(SvcId::GetInfo.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 0x0100_0000_0000_1234);

        // 0x0A ExitThread & 0x07 ExitProcess
        let child_obj = kernel
            .handle_table()
            .resolve_without_pseudo(child_gh)
            .unwrap();
        let mut ctx = CpuContext::default();
        handle_svc(
            u16::from(SvcId::ExitThread.as_u8()),
            child_obj,
            child_tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            kernel
                .objects()
                .get(child_obj)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            ThreadState::Terminated
        );

        let mut ctx = CpuContext::default();
        let exit_out = handle_svc(
            u16::from(SvcId::ExitProcess.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(exit_out, SvcOutcome::ProcessExited);
        assert!(kernel.is_process_exited());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive sync, user-mutex, IPC, debug, break, and unknown SVC scenario"
    )]
    fn sync_mutex_ipc_debug_break_and_unknown_svcs() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::new();

        // Event SVCs: SignalEvent, ClearEvent, ResetSignal, WaitSynchronization, CancelSynchronization
        let ev_obj = kernel.create_event_object(false).unwrap();
        let ev_gh = kernel.insert_ipc_handle(ev_obj).unwrap();

        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(ev_gh.raw());
        handle_svc(
            u16::from(SvcId::SignalEvent.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        // WaitSynchronization with signaled event -> W0=SUCCESS, W1=0
        let handles_va = GuestVAddr::new(0x6000_0000);
        mem.map_zeroed(handles_va, 8);
        mem.write_raw(handles_va, &ev_gh.raw().to_le_bytes());
        let mut ctx = CpuContext::default();
        ctx.x[1] = handles_va.get();
        ctx.x[2] = 1;
        ctx.x[3] = 0;
        handle_svc(
            u16::from(SvcId::WaitSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 0);

        // WaitSynchronization > MAX_WAIT_HANDLES -> KERNEL_OUT_OF_RANGE
        let mut ctx = CpuContext::default();
        ctx.x[1] = handles_va.get();
        ctx.x[2] = (MAX_WAIT_HANDLES as u64) + 1;
        ctx.x[3] = 0;
        handle_svc(
            u16::from(SvcId::WaitSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_OUT_OF_RANGE.raw()));

        // WaitSynchronization invalid pointer -> KERNEL_INVALID_POINTER
        let mut ctx = CpuContext::default();
        ctx.x[1] = 0x7777_0000;
        ctx.x[2] = 1;
        ctx.x[3] = 0;
        handle_svc(
            u16::from(SvcId::WaitSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_INVALID_POINTER.raw())
        );

        // ResetSignal & ClearEvent & CancelSynchronization
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(ev_gh.raw());
        handle_svc(
            u16::from(SvcId::ResetSignal.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(ev_gh.raw());
        handle_svc(
            u16::from(SvcId::ClearEvent.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(PSEUDO_HANDLE_CURRENT_THREAD);
        handle_svc(
            u16::from(SvcId::CancelSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        // User-mutex SVCs: ArbitrateLock, ArbitrateUnlock, WaitProcessWideKeyAtomic, SignalProcessWideKey
        let mutex_va = GuestVAddr::new(0x6000_1000);
        let cv_va = GuestVAddr::new(0x6000_1004);
        mem.map_zeroed(mutex_va, 8);
        mem.write_raw(mutex_va, &0x0001_0001_u32.to_le_bytes());

        // ArbitrateLock blocks and sets HANDLE_WAIT_MASK
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0x0001_0001;
        ctx.x[1] = mutex_va.get();
        ctx.x[2] = 0x0002_0002;
        handle_svc(
            u16::from(SvcId::ArbitrateLock.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(mem.read_u32_raw(mutex_va), 0x0001_0001 | HANDLE_WAIT_MASK);
        assert_eq!(
            kernel
                .objects()
                .get(main_h)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            ThreadState::WaitingMutex
        );

        // ArbitrateUnlock wakes main_h and hands over ownership
        let mut ctx = CpuContext::default();
        ctx.x[0] = mutex_va.get();
        handle_svc(
            u16::from(SvcId::ArbitrateUnlock.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(mem.read_u32_raw(mutex_va), 0x0002_0002);

        // WaitProcessWideKeyAtomic (timeout=0 -> KERNEL_TIMED_OUT) and SignalProcessWideKey (preserves X0!)
        let mut ctx = CpuContext::default();
        ctx.x[0] = mutex_va.get();
        ctx.x[1] = cv_va.get();
        ctx.x[2] = 0x0002_0002;
        ctx.x[3] = 0;
        handle_svc(
            u16::from(SvcId::WaitProcessWideKeyAtomic.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_TIMED_OUT.raw()));
        assert_eq!(ctx.x[1], cv_va.get());

        let mut ctx = CpuContext::default();
        ctx.x[0] = cv_va.get();
        ctx.x[1] = 1;
        handle_svc(
            u16::from(SvcId::SignalProcessWideKey.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], cv_va.get()); // X0 preserved!

        // ConnectToNamedPort (X1=name_ptr -> W0=res, W1=handle) + SendSyncRequest + CloseHandle
        kernel.register_named_port("sm:", 8).unwrap();
        let port_va = GuestVAddr::new(0x6000_2000);
        mem.map_zeroed(port_va, 32);
        mem.write_raw(port_va, b"sm:\0");
        let mut ctx = CpuContext::default();
        ctx.x[1] = port_va.get();
        handle_svc(
            u16::from(SvcId::ConnectToNamedPort.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        let sess_gh = u32::try_from(ctx.x[1]).unwrap();
        assert_eq!(ipc.attached_sessions.len(), 1);
        assert_eq!(ipc.attached_sessions[0].1, "sm:");

        // ConnectToNamedPort without NUL within MAX_PORT_NAME_LEN -> KERNEL_OUT_OF_RANGE
        let long_port_va = GuestVAddr::new(0x6000_2010);
        mem.write_raw(long_port_va, &[b'a'; MAX_PORT_NAME_LEN]);
        let mut ctx = CpuContext::default();
        ctx.x[1] = long_port_va.get();
        handle_svc(
            u16::from(SvcId::ConnectToNamedPort.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_OUT_OF_RANGE.raw()));

        // SendSyncRequest delegates to IpcBridge
        ipc.sync_return = ResultCode::SUCCESS;
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(sess_gh);
        handle_svc(
            u16::from(SvcId::SendSyncRequest.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ipc.sync_requests.len(), 1);
        assert_eq!(ipc.sync_requests[0].1, tls_va);

        // CloseHandle reclaims session via IpcBridge
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(sess_gh);
        handle_svc(
            u16::from(SvcId::CloseHandle.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ipc.reclaimed_sessions.len(), 1);

        // OutputDebugString (X0=ptr, X1=len)
        let dbg_va = GuestVAddr::new(0x6000_3000);
        mem.map_zeroed(dbg_va, 16);
        mem.write_raw(dbg_va, b"hello hos");
        let mut ctx = CpuContext::default();
        ctx.x[0] = dbg_va.get();
        ctx.x[1] = 9;
        handle_svc(
            u16::from(SvcId::OutputDebugString.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(kernel.debug_log(), &["hello hos"]);

        // Unknown SVC records UnknownSvc gap and returns KERNEL_NOT_IMPLEMENTED (or halts)
        let mut ctx = CpuContext::default();
        let out = handle_svc(
            0x7E,
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(out, SvcOutcome::Continue);
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_NOT_IMPLEMENTED.raw())
        );
        assert!(
            ipc.gaps()
                .get(&ServiceGapKey {
                    service_name: String::from("svc"),
                    cmd_id: 0x7E,
                    gap_kind: ServiceGapKind::UnknownSvc,
                })
                .is_some()
        );

        let mut ctx = CpuContext::default();
        let out_halt = handle_svc(
            0x0123,
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            true,
        )
        .unwrap();
        assert_eq!(out_halt, SvcOutcome::UnimplementedSvc { imm: 0x0123 });
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_NOT_IMPLEMENTED.raw())
        );

        // 0x26 Break records BreakEvent and marks last gap causal
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0x5;
        ctx.x[1] = 0x1000;
        ctx.x[2] = 0x20;
        let brk_out = handle_svc(
            u16::from(SvcId::Break.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            brk_out,
            SvcOutcome::GuestBreak(BreakEvent {
                reason: 0x5,
                address: 0x1000,
                size: 0x20,
                payload_u32: None,
            })
        );
        let ranked = ipc.gaps().ranked_entries();
        assert!(ranked[0].triggered_fault_or_break);
        assert_eq!(ranked[0].key.cmd_id, 0x0123);

        // Ensure SvcPayload import is exercised cleanly.
        assert_eq!(
            kernel
                .dispatch_svc(main_h, SvcRequest::GetSystemTick, None)
                .payload,
            SvcPayload::U64(kernel.system_tick())
        );
    }

    #[test]
    fn heap_growth_abort_tls_rollover_and_invalid_pointer_edges() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::new();

        // Heap growth alloc failure -> KERNEL_OUT_OF_MEMORY, no PendingZero leaked.
        host.fail_alloc = true;
        let mut ctx = CpuContext::default();
        ctx.x[1] = HOS_REGION_ALIGNMENT;
        handle_svc(
            u16::from(SvcId::SetHeapSize.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_OUT_OF_MEMORY.raw()));
        assert_eq!(kernel.page_table().stats().pending_zero_count, 0);

        // Heap growth zero failure -> Err propagated and PendingZero aborted cleanly.
        host.fail_alloc = false;
        host.fail_zero = true;
        let mut ctx = CpuContext::default();
        ctx.x[1] = HOS_REGION_ALIGNMENT;
        let zero_err = handle_svc(
            u16::from(SvcId::SetHeapSize.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        );
        assert_eq!(zero_err, Err("zero failed"));
        assert_eq!(kernel.page_table().stats().pending_zero_count, 0);
        host.fail_zero = false;

        // TLS slot rollover: 9 allocations map exactly 2 pages (8 slots on page 0, 1 on page 1).
        let base_tls = kernel.page_table().kernel_map_region().start;
        for i in 0_u64..9 {
            let slot = tls_alloc
                .allocate_slot(&mut kernel, &mut host)
                .unwrap()
                .unwrap();
            let expected = base_tls
                .checked_add(ByteLen::new(i.saturating_mul(TLS_SLOT_SIZE as u64)))
                .unwrap();
            assert_eq!(slot, expected);
        }
        assert_eq!(host.published_batches.len(), 2);

        // WaitSynchronization negative count -> KERNEL_OUT_OF_RANGE.
        let mut ctx = CpuContext::default();
        ctx.x[1] = 0x1000;
        ctx.x[2] = u64::from(u32::MAX); // -1 as i32
        handle_svc(
            u16::from(SvcId::WaitSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_OUT_OF_RANGE.raw()));

        // ConnectToNamedPort invalid pointer -> KERNEL_INVALID_POINTER.
        let mut ctx = CpuContext::default();
        ctx.x[1] = 0x8888_0000;
        handle_svc(
            u16::from(SvcId::ConnectToNamedPort.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_INVALID_POINTER.raw())
        );

        // OutputDebugString invalid pointer -> KERNEL_INVALID_POINTER.
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0x8888_0000;
        ctx.x[1] = 8;
        handle_svc(
            u16::from(SvcId::OutputDebugString.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_INVALID_POINTER.raw())
        );
    }

    #[test]
    fn mutant_killers_debug_tls_boundaries_and_blocking_state_preservation() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();

        // GuestWordMemory Debug formatting.
        {
            let gwm = GuestWordMemory::new(&mut mem);
            assert!(format!("{gwm:?}").contains("GuestWordMemory"));
        }

        // TlsSlotAllocator::with_initial_page masks unaligned page VA, handles exact boundaries
        // (7, 8, 9), and release_slot returns the slot for immediate reuse without mapping.
        let base_page = kernel.page_table().kernel_map_region().start;
        let unaligned_va = base_page
            .checked_add(ByteLen::new(TLS_SLOT_SIZE as u64))
            .unwrap();
        let mut alloc7 = TlsSlotAllocator::with_initial_page(unaligned_va, 7);
        let slot7 = alloc7
            .allocate_slot(&mut kernel, &mut host)
            .unwrap()
            .unwrap();
        assert_eq!(
            slot7,
            base_page
                .checked_add(ByteLen::new(7_u64.saturating_mul(TLS_SLOT_SIZE as u64)))
                .unwrap()
        );
        assert_eq!(host.published_batches.len(), 0);
        alloc7.release_slot(slot7);
        assert_eq!(
            alloc7
                .allocate_slot(&mut kernel, &mut host)
                .unwrap()
                .unwrap(),
            slot7
        );
        assert_eq!(host.published_batches.len(), 0);

        let mut alloc8 = TlsSlotAllocator::with_initial_page(base_page, 8);
        let mapped_p0 = alloc8
            .allocate_slot(&mut kernel, &mut host)
            .unwrap()
            .unwrap();
        assert_eq!(mapped_p0, base_page);
        assert_eq!(host.published_batches.len(), 1);

        let mut alloc9 = TlsSlotAllocator::with_initial_page(base_page, 9);
        let mapped_p1 = alloc9
            .allocate_slot(&mut kernel, &mut host)
            .unwrap()
            .unwrap();
        assert_eq!(
            mapped_p1,
            base_page
                .checked_add(ByteLen::new(GUEST_PAGE_SIZE))
                .unwrap()
        );
        assert_eq!(host.published_batches.len(), 2);

        // CreateThread exact boundary priority == 63 succeeds.
        mem.map_zeroed(mapped_p1, usize::try_from(GUEST_PAGE_SIZE).unwrap());
        let mut tls_alloc = alloc9;
        let mut ctx = CpuContext::default();
        ctx.x[1] = HOS_ASLR_START_39 + 0x300;
        ctx.x[3] = 0x2002_0000;
        ctx.x[4] = 63;
        ctx.x[5] = 0;
        let out63 = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert!(matches!(out63, SvcOutcome::ThreadCreated { .. }));
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        // WaitSynchronization: count == 0 with unmapped pointer does NOT read guest RAM.
        let mut ctx = CpuContext::default();
        ctx.x[1] = 0xDEAD_0000;
        ctx.x[2] = 0;
        ctx.x[3] = 0;
        handle_svc(
            u16::from(SvcId::WaitSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_TIMED_OUT.raw()));

        // WaitSynchronization: exact count == MAX_WAIT_HANDLES (0x40) succeeds.
        let ev_obj = kernel.create_event_object(true).unwrap();
        let ev_gh = kernel.insert_ipc_handle(ev_obj).unwrap();
        let arr_va = GuestVAddr::new(0x6100_0000);
        mem.map_zeroed(arr_va, MAX_WAIT_HANDLES.saturating_mul(4));
        for i in 0..MAX_WAIT_HANDLES {
            let off = (i as u64).saturating_mul(4);
            mem.write_raw(
                arr_va.checked_add(ByteLen::new(off)).unwrap(),
                &ev_gh.raw().to_le_bytes(),
            );
        }
        let mut ctx = CpuContext::default();
        ctx.x[1] = arr_va.get();
        ctx.x[2] = MAX_WAIT_HANDLES as u64;
        ctx.x[3] = 0;
        handle_svc(
            u16::from(SvcId::WaitSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 0);

        // OutputDebugString: len == 0 with unmapped pointer succeeds without reading RAM.
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0xDEAD_0000;
        ctx.x[1] = 0;
        handle_svc(
            u16::from(SvcId::OutputDebugString.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
    }

    #[test]
    fn mutant_killers_user_mutex_nonblocking_and_condvar_signal_wakeup() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::new();

        let mutex_va = GuestVAddr::new(0x6200_0000);
        let cv_va = GuestVAddr::new(0x6200_0004);
        mem.map_zeroed(mutex_va, 8);
        mem.write_raw(mutex_va, &0x0001_0001_u32.to_le_bytes());

        // Non-blocking ArbitrateLock error (misaligned address) MUST write W0 = KERNEL_INVALID_ADDRESS.
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0x0001_0001;
        ctx.x[1] = mutex_va.get().saturating_add(1);
        ctx.x[2] = 0x0002_0002;
        handle_svc(
            u16::from(SvcId::ArbitrateLock.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_INVALID_ADDRESS.raw())
        );

        // Blocking WaitProcessWideKeyAtomic preserves ctx.x[0] (not overwritten to 0),
        // and SignalProcessWideKey actually wakes the blocked thread and clears *cv_va.
        let mut ctx = CpuContext::default();
        ctx.x[0] = mutex_va.get();
        ctx.x[1] = cv_va.get();
        ctx.x[2] = 0x0001_0001;
        ctx.x[3] = u64::MAX; // infinite wait
        handle_svc(
            u16::from(SvcId::WaitProcessWideKeyAtomic.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], mutex_va.get()); // preserved while blocked!
        assert_eq!(
            kernel
                .objects()
                .get(main_h)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            ThreadState::WaitingCondVar
        );

        let mut sig_ctx = CpuContext::default();
        sig_ctx.x[0] = cv_va.get();
        sig_ctx.x[1] = 1;
        handle_svc(
            u16::from(SvcId::SignalProcessWideKey.as_u8()),
            main_h,
            tls_va,
            &mut sig_ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(sig_ctx.x[0], cv_va.get()); // void return preserves X0
        assert_eq!(mem.read_u32_raw(cv_va), 0);
        assert_eq!(
            kernel
                .objects()
                .get(main_h)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            ThreadState::Running
        );

        // Blocking ArbitrateLock preserves ctx.x[0] (not overwritten to 0).
        mem.write_raw(mutex_va, &0x0009_0009_u32.to_le_bytes());
        let mut lock_ctx = CpuContext::default();
        lock_ctx.x[0] = 0x0009_0009;
        lock_ctx.x[1] = mutex_va.get();
        lock_ctx.x[2] = 0x0001_0001;
        handle_svc(
            u16::from(SvcId::ArbitrateLock.as_u8()),
            main_h,
            tls_va,
            &mut lock_ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(lock_ctx.x[0], 0x0009_0009); // preserved while blocked!
        assert_eq!(
            kernel
                .objects()
                .get(main_h)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            ThreadState::WaitingMutex
        );
    }

    fn free_thread_count(kernel: &mut KernelState, caller: KernelObjectHandle) -> u64 {
        match kernel
            .dispatch_svc(
                caller,
                SvcRequest::GetInfo {
                    info_type: InfoType::FreeThreadCount as u32,
                    handle: 0,
                    info_sub_id: 0,
                },
                None,
            )
            .payload
        {
            SvcPayload::U64(v) => v,
            other => panic!("expected U64 FreeThreadCount, got {other:?}"),
        }
    }

    #[test]
    fn create_thread_tls_zero_range_failure_rolls_back_and_retries_cleanly() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        // Pre-allocated initial TLS page (slot 0 used by main), intentionally NOT mapped in `mem`
        // so `hle_mem.zero_range` fails on slot 1 (`tls_va + 0x200`).
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls_va, 1);
        let expected_slot1 = tls_va
            .checked_add(ByteLen::new(TLS_SLOT_SIZE as u64))
            .unwrap();

        let handles_before = kernel.handle_table().len();
        let objects_before = kernel.objects().len();
        let free_threads_before = free_thread_count(&mut kernel, main_h);
        let batches_before = host.published_batches.len();

        let entry = HOS_ASLR_START_39 + 0x400;
        let mut ctx = CpuContext::default();
        ctx.x[1] = entry;
        ctx.x[2] = 0x1111_2222;
        ctx.x[3] = 0x2002_0000;
        ctx.x[4] = 32;
        ctx.x[5] = 0;

        let outcome = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();

        assert_eq!(outcome, SvcOutcome::Continue);
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_INVALID_POINTER.raw())
        );
        assert_ne!(ctx.x[0], 0);
        // W1 must not be overwritten with the rolled-back handle.
        assert_eq!(ctx.x[1], entry);
        assert_eq!(kernel.handle_table().len(), handles_before);
        assert_eq!(kernel.objects().len(), objects_before);
        assert_eq!(free_thread_count(&mut kernel, main_h), free_threads_before);
        assert_eq!(host.published_batches.len(), batches_before);

        // Map the initial TLS page and retry: must reuse the exact rolled-back slot and succeed.
        mem.map_zeroed(tls_va, usize::try_from(GUEST_PAGE_SIZE).unwrap());
        let retry_outcome = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();

        let SvcOutcome::ThreadCreated {
            tls_va: child_tls, ..
        } = retry_outcome
        else {
            panic!("expected ThreadCreated on clean retry, got {retry_outcome:?}");
        };
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        let child_gh = u32::try_from(ctx.x[1]).unwrap();
        assert_ne!(child_gh, 0);
        assert_eq!(child_tls, expected_slot1);
        assert_eq!(
            mem.read_u32_raw(
                child_tls
                    .checked_add(ByteLen::new(TLS_MAIN_THREAD_HANDLE_OFFSET as u64))
                    .unwrap()
            ),
            child_gh
        );
        assert_eq!(kernel.handle_table().len(), handles_before + 1);
        assert_eq!(kernel.objects().len(), objects_before + 1);
        assert_eq!(
            free_thread_count(&mut kernel, main_h),
            free_threads_before - 1
        );
        assert_eq!(host.published_batches.len(), batches_before);
    }

    #[test]
    fn create_thread_tls_write_handle_failure_rolls_back_and_retries_cleanly() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls_va, 1);
        let expected_slot1 = tls_va
            .checked_add(ByteLen::new(TLS_SLOT_SIZE as u64))
            .unwrap();

        // Map the TLS page and poison slot 1 with non-zero bytes so we confirm `zero_range`
        // succeeded before `write_bytes` (writing the thread handle at TLS+0x110) failed.
        mem.map_zeroed(tls_va, usize::try_from(GUEST_PAGE_SIZE).unwrap());
        mem.write_raw(expected_slot1, &[0xAA_u8; 16]);
        mem.fail_write_bytes_only = true;

        let handles_before = kernel.handle_table().len();
        let objects_before = kernel.objects().len();
        let free_threads_before = free_thread_count(&mut kernel, main_h);
        let batches_before = host.published_batches.len();

        let entry = HOS_ASLR_START_39 + 0x500;
        let mut ctx = CpuContext::default();
        ctx.x[1] = entry;
        ctx.x[2] = 0x3333_4444;
        ctx.x[3] = 0x2003_0000;
        ctx.x[4] = 32;
        ctx.x[5] = 0;

        let outcome = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();

        assert_eq!(outcome, SvcOutcome::Continue);
        assert_eq!(
            ctx.x[0],
            u64::from(ResultCode::KERNEL_INVALID_POINTER.raw())
        );
        assert_ne!(ctx.x[0], 0);
        // `zero_range` ran and cleared slot 1, then `write_bytes` failed and triggered rollback.
        assert_eq!(mem.read_u32_raw(expected_slot1), 0);
        // W1 must not be overwritten with the rolled-back handle.
        assert_eq!(ctx.x[1], entry);
        assert_eq!(kernel.handle_table().len(), handles_before);
        assert_eq!(kernel.objects().len(), objects_before);
        assert_eq!(free_thread_count(&mut kernel, main_h), free_threads_before);
        assert_eq!(host.published_batches.len(), batches_before);

        // Clear fault and retry cleanly: must reuse the exact rolled-back slot and succeed.
        mem.fail_write_bytes_only = false;
        let retry_outcome = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();

        let SvcOutcome::ThreadCreated {
            tls_va: child_tls, ..
        } = retry_outcome
        else {
            panic!("expected ThreadCreated on clean retry, got {retry_outcome:?}");
        };
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        let child_gh = u32::try_from(ctx.x[1]).unwrap();
        assert_ne!(child_gh, 0);
        assert_eq!(child_tls, expected_slot1);
        assert_eq!(
            mem.read_u32_raw(
                child_tls
                    .checked_add(ByteLen::new(TLS_MAIN_THREAD_HANDLE_OFFSET as u64))
                    .unwrap()
            ),
            child_gh
        );
        assert_eq!(kernel.handle_table().len(), handles_before + 1);
        assert_eq!(kernel.objects().len(), objects_before + 1);
        assert_eq!(
            free_thread_count(&mut kernel, main_h),
            free_threads_before - 1
        );
        assert_eq!(host.published_batches.len(), batches_before);
    }

    #[test]
    fn close_handle_and_exit_thread_emit_reclaim_and_exit_outcomes() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        mem.map_zeroed(tls_va, usize::try_from(GUEST_PAGE_SIZE).unwrap());
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls_va, 1);

        // Create an unstarted thread and close its handle -> SvcOutcome::ThreadReclaimed.
        let mut create_ctx = CpuContext::default();
        create_ctx.x[1] = HOS_ASLR_START_39 + 0x600;
        create_ctx.x[3] = 0x2004_0000;
        create_ctx.x[4] = 32;
        create_ctx.x[5] = 0;
        let out = handle_svc(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut create_ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        let SvcOutcome::ThreadCreated { thread_handle, .. } = out else {
            panic!("expected ThreadCreated");
        };
        let child_gh = create_ctx.x[1];

        let mut close_ctx = CpuContext::default();
        close_ctx.x[0] = child_gh;
        let close_out = handle_svc(
            u16::from(SvcId::CloseHandle.as_u8()),
            main_h,
            tls_va,
            &mut close_ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(close_ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(
            close_out,
            SvcOutcome::ThreadReclaimed {
                thread: thread_handle
            }
        );

        // ExitThread on a valid running thread -> SvcOutcome::ThreadExited.
        let mut exit_ctx = CpuContext::default();
        let exit_out = handle_svc(
            u16::from(SvcId::ExitThread.as_u8()),
            main_h,
            tls_va,
            &mut exit_ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(exit_out, SvcOutcome::ThreadExited { thread: main_h });
    }

    #[test]
    fn connect_to_named_port_rolls_back_session_and_quota_on_attach_failure() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let _port = kernel
            .register_named_port("sm:", 1)
            .expect("register sm: port");
        let mut mem = MockMemory::default();
        let name_va = GuestVAddr::new(0x0010_0000);
        mem.map_zeroed(name_va, 64);
        mem.write_bytes(name_va, WriterId::HleService(0), b"sm:\0")
            .unwrap();
        let mut host = MockHost::new();
        let mut ipc = MockIpc {
            attach_error: Some(ResultCode::KERNEL_NOT_FOUND),
            ..MockIpc::default()
        };
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls_va, 1);

        let objects_before = kernel.objects().len();
        let handles_before = kernel.handle_table().len();

        // 1. Failing attach_port_session returns error in W0, preserves X1, and rolls back
        //    both the guest handle and the port's active_sessions quota.
        let mut ctx = CpuContext::default();
        ctx.x[1] = name_va.get();
        let out = handle_svc(
            u16::from(SvcId::ConnectToNamedPort.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(out, SvcOutcome::Continue);
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_NOT_FOUND.raw()));
        assert_eq!(ctx.x[1], name_va.get());
        assert_eq!(kernel.objects().len(), objects_before);
        assert_eq!(kernel.handle_table().len(), handles_before);
        assert_eq!(ipc.attached_sessions.len(), 0);

        // 2. Retry succeeds on the max_sessions=1 port, proving active_sessions was restored.
        ipc.attach_error = None;
        let mut retry_ctx = CpuContext::default();
        retry_ctx.x[1] = name_va.get();
        let retry_out = handle_svc(
            u16::from(SvcId::ConnectToNamedPort.as_u8()),
            main_h,
            tls_va,
            &mut retry_ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(retry_out, SvcOutcome::Continue);
        assert_eq!(retry_ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_ne!(retry_ctx.x[1], name_va.get());
        assert_eq!(ipc.attached_sessions.len(), 1);
    }

    #[test]
    fn break_svc_captures_payload_u32_when_size_is_4_and_readable() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::new();

        let payload_va = GuestVAddr::new(0x0000_0001_0000_2000);
        let expected_word: u32 = ResultCode::KERNEL_OUT_OF_MEMORY.raw();
        mem.write_raw(payload_va, &expected_word.to_le_bytes());

        // 1. size == 4 and readable -> captures Some(expected_word).
        let mut ctx = CpuContext::default();
        ctx.x[0] = 0;
        ctx.x[1] = payload_va.get();
        ctx.x[2] = 4;
        let out = handle_svc(
            u16::from(SvcId::Break.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        let expected_ev = BreakEvent {
            reason: 0,
            address: payload_va.get(),
            size: 4,
            payload_u32: Some(expected_word),
        };
        assert_eq!(out, SvcOutcome::GuestBreak(expected_ev));
        assert_eq!(kernel.break_events(), &[expected_ev]);

        // 2. size == 4 and unmapped -> fail-soft None.
        let unmapped_va = GuestVAddr::new(0x0000_0001_0000_9000);
        let mut ctx_unmapped = CpuContext::default();
        ctx_unmapped.x[0] = 1;
        ctx_unmapped.x[1] = unmapped_va.get();
        ctx_unmapped.x[2] = 4;
        let out_unmapped = handle_svc(
            u16::from(SvcId::Break.as_u8()),
            main_h,
            tls_va,
            &mut ctx_unmapped,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            out_unmapped,
            SvcOutcome::GuestBreak(BreakEvent {
                reason: 1,
                address: unmapped_va.get(),
                size: 4,
                payload_u32: None,
            })
        );

        // 3. size != 4 (even on readable address) -> None.
        let mut ctx_wrong_size = CpuContext::default();
        ctx_wrong_size.x[0] = 2;
        ctx_wrong_size.x[1] = payload_va.get();
        ctx_wrong_size.x[2] = 8;
        let out_wrong_size = handle_svc(
            u16::from(SvcId::Break.as_u8()),
            main_h,
            tls_va,
            &mut ctx_wrong_size,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            out_wrong_size,
            SvcOutcome::GuestBreak(BreakEvent {
                reason: 2,
                address: payload_va.get(),
                size: 8,
                payload_u32: None,
            })
        );
    }

    #[test]
    fn create_event_abi_marshals_x0_x1_x2_and_round_trips_signal_wait_reset() {
        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls_va, 1);
        let mut ctx = CpuContext::default();

        let mut invoke = |svc: SvcId, ctx: &mut CpuContext, mem: &mut MockMemory| {
            handle_svc(
                u16::from(svc.as_u8()),
                main_h,
                tls_va,
                ctx,
                &mut kernel,
                mem,
                &mut host,
                &mut ipc,
                &mut tls_alloc,
                false,
            )
            .unwrap()
        };

        let out = invoke(SvcId::CreateEvent, &mut ctx, &mut mem);
        assert_eq!(out, SvcOutcome::Continue);
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        let write_h = u32::try_from(ctx.x[1]).unwrap();
        let read_h = u32::try_from(ctx.x[2]).unwrap();
        assert_ne!(write_h, 0);
        assert_ne!(read_h, 0);
        assert_ne!(write_h, read_h);

        // Signal via write_h, then WaitSynchronization via read_h returns SUCCESS + index 0.
        ctx.x[0] = u64::from(write_h);
        invoke(SvcId::SignalEvent, &mut ctx, &mut mem);
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));

        let handles_va = GuestVAddr::new(0x4000_0000);
        mem.write_raw(handles_va, &read_h.to_le_bytes());
        ctx.x[1] = handles_va.get();
        ctx.x[2] = 1;
        ctx.x[3] = 0;
        invoke(SvcId::WaitSynchronization, &mut ctx, &mut mem);
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        assert_eq!(ctx.x[1], 0);

        // Directionality via A64 ABI: SignalEvent on read_h and WaitSync/ResetSignal on write_h
        // must all return KERNEL_INVALID_HANDLE.
        ctx.x[0] = u64::from(read_h);
        invoke(SvcId::SignalEvent, &mut ctx, &mut mem);
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_INVALID_HANDLE.raw()));

        ctx.x[0] = u64::from(write_h);
        invoke(SvcId::ResetSignal, &mut ctx, &mut mem);
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_INVALID_HANDLE.raw()));

        mem.write_raw(handles_va, &write_h.to_le_bytes());
        ctx.x[1] = handles_va.get();
        ctx.x[2] = 1;
        ctx.x[3] = 0;
        invoke(SvcId::WaitSynchronization, &mut ctx, &mut mem);
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_INVALID_HANDLE.raw()));
    }

    #[test]
    fn send_sync_request_forwards_physical_writer_and_maps_write_failure() {
        use crate::ipc::IpcRouter;
        use crate::services::ServiceSet;
        use crate::services::time::TIME_SHARED_MEMORY_SIZE;

        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut router = IpcRouter::new().unwrap();
        let services = ServiceSet::new();
        services.register_into(router.registry_mut()).unwrap();
        let time_paddr = GuestPAddr::new(0x0050_0000);
        router.set_time_shared_memory_paddr(Some(time_paddr));
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls_va, 1);

        let time_a_obj = kernel.create_ipc_session("time:a").unwrap();
        let time_a_gh = kernel.insert_ipc_handle(time_a_obj).unwrap();
        router.attach_port_session(time_a_obj, "time:a").unwrap();

        let make_cmif = |cmd_id: u32, raw: &[u8]| {
            let mut buf = [0u8; 0x100];
            let data_words = 8_u32 + u32::try_from(raw.len().div_ceil(4)).unwrap();
            buf[0..4].copy_from_slice(&4_u32.to_le_bytes());
            buf[4..8].copy_from_slice(&data_words.to_le_bytes());
            buf[16..20].copy_from_slice(&crate::ipc::wire::CMIF_IN_MAGIC.to_le_bytes());
            buf[24..28].copy_from_slice(&cmd_id.to_le_bytes());
            buf[32..32 + raw.len()].copy_from_slice(raw);
            buf
        };

        // Open ISystemClock (cmd 0) via SendSyncRequest.
        mem.write_raw(tls_va, &make_cmif(0, &[]));
        let mut ctx = CpuContext::default();
        ctx.x[0] = u64::from(time_a_gh.raw());
        handle_svc(
            u16::from(SvcId::SendSyncRequest.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        let mut resp = [0u8; 0x100];
        mem.read_bytes(tls_va, &mut resp).unwrap();
        let sys_gh = u32::from_le_bytes(resp[12..16].try_into().unwrap());

        // SetCurrentTime (cmd 1) succeeds and forwards 0x1000-byte physical write to host.
        mem.write_raw(tls_va, &make_cmif(1, &1_800_000_000_i64.to_le_bytes()));
        ctx.x[0] = u64::from(sys_gh);
        handle_svc(
            u16::from(SvcId::SendSyncRequest.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        assert_eq!(host.physical_writes.len(), 1);
        assert_eq!(host.physical_writes[0].0, time_paddr);
        assert_eq!(host.physical_writes[0].1.len(), TIME_SHARED_MEMORY_SIZE);
        assert_eq!(host.physical_writes[0].2, WriterId::HleService(0));

        // Failing host.write_physical maps to KERNEL_INVALID_STATE and preserves SessionClock.
        let before = services.clock().snapshot().unwrap();
        host.fail_write_physical = true;
        mem.write_raw(tls_va, &make_cmif(1, &1_900_000_000_i64.to_le_bytes()));
        ctx.x[0] = u64::from(sys_gh);
        handle_svc(
            u16::from(SvcId::SendSyncRequest.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], u64::from(ResultCode::KERNEL_INVALID_STATE.raw()));
        assert_eq!(services.clock().snapshot().unwrap(), before);
    }

    fn make_a32_kernel_and_main() -> (KernelState, KernelObjectHandle, GuestVAddr) {
        use crate::page_table::HOS_ASLR_START_32;

        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit32,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_32),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
            max_threads: 32,
            program_id: TitleId::new(0x0100_0000_0000_3232),
            process_id: 32,
        };
        let mut kernel = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let tls_va = kernel.page_table().kernel_map_region().start;
        let stack_top = kernel
            .page_table()
            .stack_region()
            .start
            .checked_add(ByteLen::new(0x10_0000))
            .unwrap();
        let dummy_caller = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let create_resp = kernel.dispatch_svc(
            dummy_caller,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: GuestVAddr::new(HOS_ASLR_START_32),
                arg: 0,
                stack_top,
                tls_addr: tls_va,
                priority: 0x2C,
                ideal_core: 0,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(gh) = create_resp.payload else {
            panic!("expected main thread handle");
        };
        let main_h = kernel
            .handle_table()
            .resolve_without_pseudo(gh.raw())
            .unwrap();
        let _ = kernel.dispatch_svc(main_h, SvcRequest::StartThread { handle: gh.raw() }, None);
        (kernel, main_h, tls_va)
    }

    #[test]
    fn a32_svc_abi_end_to_end_marshaling_and_unimplemented_counter() {
        use super::handle_svc_a32;
        use viberden_types::CpuContextA32;

        let (mut kernel, main_h, tls_va) = make_a32_kernel_and_main();
        let mut mem = MockMemory::default();
        mem.write_raw(tls_va, &[0u8; 0x1000]);
        let mut host = MockHost::new();
        let mut ipc = MockIpc::default();
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls_va, 1);
        let mut ctx = CpuContextA32::default();

        // 1. GetSystemTick -> 64-bit split in (r0, r1).
        kernel.set_system_tick(0x0000_0003_ABCD_1234);
        assert_eq!(
            handle_svc_a32(
                u16::from(SvcId::GetSystemTick.as_u8()),
                main_h,
                tls_va,
                &mut ctx,
                &mut kernel,
                &mut mem,
                &mut host,
                &mut ipc,
                &mut tls_alloc,
                false,
            )
            .unwrap(),
            SvcOutcome::Continue
        );
        assert_eq!(ctx.r[0], 0xABCD_1234);
        assert_eq!(ctx.r[1], 0x0000_0003);

        // 2. GetInfo(ProgramId = 18, CURRENT_PROCESS, subtype=0) -> r0=0, (r1, r2)=title_id.
        ctx.r[0] = 0; // subtype lo
        ctx.r[1] = 18; // InfoType::ProgramId
        ctx.r[2] = crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
        ctx.r[3] = 0; // subtype hi
        handle_svc_a32(
            u16::from(SvcId::GetInfo.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.r[0], 0);
        let pid_out = u64::from(ctx.r[1]) | (u64::from(ctx.r[2]) << 32);
        assert_eq!(pid_out, kernel.program_id().get());

        // 3. CreateThread: r1=entry, r2=arg, r3=stack, r0=prio, r4=core -> r0=0, r1=handle.
        ctx.r[0] = 0x2C; // priority
        ctx.r[1] = 0x0020_1001; // Thumb entry
        ctx.r[2] = 0xCAFE_0001; // arg
        ctx.r[3] = 0x0030_0000; // stack_top
        ctx.r[4] = 1; // ideal_core
        let outcome = handle_svc_a32(
            u16::from(SvcId::CreateThread.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.r[0], 0);
        assert_ne!(ctx.r[1], 0);
        assert!(matches!(
            outcome,
            SvcOutcome::ThreadCreated {
                entry,
                arg: 0xCAFE_0001,
                ..
            } if entry == GuestVAddr::new(0x0020_1001)
        ));

        // 4. WaitSynchronization with 0 handles and 0 timeout in (r0, r3) -> TIMED_OUT.
        ctx.r[0] = 0; // timeout lo
        ctx.r[1] = 0; // handles ptr
        ctx.r[2] = 0; // count
        ctx.r[3] = 0; // timeout hi
        handle_svc_a32(
            u16::from(SvcId::WaitSynchronization.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.r[0], ResultCode::KERNEL_TIMED_OUT.raw());

        // 5. OutputDebugString with len=0 and unmapped ptr=0 succeeds without reading guest RAM.
        ctx.r[0] = 0;
        ctx.r[1] = 0;
        handle_svc_a32(
            u16::from(SvcId::OutputDebugString.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.r[0], 0);

        // 6. Spec without A32 support is allowed on A64 and rejected on A32.
        let a64_only = crate::svc_table::SvcAbiSpec {
            id: SvcId::ExitProcess,
            a32_supported: false,
            inputs: &[],
            outputs: &[],
        };
        assert!(super::is_svc_supported_for_arch(
            &a64_only,
            viberden_types::GuestArch::A64
        ));
        assert!(!super::is_svc_supported_for_arch(
            &a64_only,
            viberden_types::GuestArch::A32
        ));

        // 7. Unknown A32 SVC -> KERNEL_NOT_IMPLEMENTED + observable counter incremented.
        assert_eq!(kernel.unimplemented_a32_svc_count(), 0);
        let unk = handle_svc_a32(
            0x7E,
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            true,
        )
        .unwrap();
        assert_eq!(unk, SvcOutcome::UnimplementedSvc { imm: 0x7E });
        assert_eq!(ctx.r[0], ResultCode::KERNEL_NOT_IMPLEMENTED.raw());
        assert_eq!(kernel.unimplemented_a32_svc_count(), 1);
    }

    #[test]
    fn find_free_kernel_map_page_skips_code_region_and_pending_zero() {
        use crate::page_table::HOS_ASLR_START_32;

        let (mut kernel, _main_h, _tls_va) = make_a32_kernel_and_main();
        let code_end = HOS_ASLR_START_32 + 0x40_0000;

        // First free kernel_map page skips the overlapping 32-bit `code_region`.
        let first = super::find_free_kernel_map_page(&kernel).unwrap();
        assert_eq!(first, GuestVAddr::new(code_end));

        // Reserve that page as `PendingZero` (not yet committed): `find_free_kernel_map_page`
        // must skip `PendingZero` as well and advance to the next free page.
        let _pending = kernel
            .page_table_mut()
            .reserve_fresh_pages(
                first,
                GuestPAddr::new(0x4000_0000),
                ByteLen::new(GUEST_PAGE_SIZE),
                MemoryState::ThreadLocal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        let second = super::find_free_kernel_map_page(&kernel).unwrap();
        assert_eq!(second, GuestVAddr::new(first.get() + GUEST_PAGE_SIZE));
    }

    #[test]
    fn a64_and_a32_abi_dispatch_new_svcs() {
        use super::handle_svc_a32;
        use crate::ipc::IpcRouter;
        use viberden_types::CpuContextA32;

        let (mut kernel, main_h, tls_va) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut ipc = IpcRouter::new().unwrap();
        let mut tls_alloc = TlsSlotAllocator::new();

        // A64 MapPhysicalMemory + UnmapPhysicalMemory.
        kernel.set_system_resource_size(0x20_0000);
        let alias_va = kernel.page_table().alias_region().start;
        let mut ctx = CpuContext::default();
        assert!(ctx.set_gpr(0, alias_va.get()));
        assert!(ctx.set_gpr(1, 0x20_0000));
        handle_svc(
            u16::from(SvcId::MapPhysicalMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.gpr(0).unwrap(), 0);
        assert_eq!(
            kernel.page_table().mapped_physical_memory_size().get(),
            0x20_0000
        );

        assert!(ctx.set_gpr(0, alias_va.get()));
        assert!(ctx.set_gpr(1, 0x20_0000));
        handle_svc(
            u16::from(SvcId::UnmapPhysicalMemory.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.gpr(0).unwrap(), 0);
        assert_eq!(kernel.page_table().mapped_physical_memory_size().get(), 0);

        // A64 SynchronizePreemptionState & FlushEntireDataCache preserve X0.
        assert!(ctx.set_gpr(0, 0x1234_5678));
        handle_svc(
            u16::from(SvcId::SynchronizePreemptionState.as_u8()),
            main_h,
            tls_va,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.gpr(0).unwrap(), 0x1234_5678);

        // A32 FlushProcessDataCache uses split 64-bit regs: r0=handle, (r2,r3)=addr, (r1,r4)=size.
        let (mut k32, m32, tls32) = make_a32_kernel_and_main();
        let mut a32 = CpuContextA32::default();
        a32.r[0] = crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
        a32.r[2] = 0x1000_0000;
        a32.r[3] = 0;
        a32.r[1] = 0x1000;
        a32.r[4] = 0;
        handle_svc_a32(
            u16::from(SvcId::FlushProcessDataCache.as_u8()),
            m32,
            tls32,
            &mut a32,
            &mut k32,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(a32.r[0], 0);

        // A32 GetResourceLimitLimitValue via GetInfo(ResourceLimit).
        a32.r[1] = crate::svc::InfoType::ResourceLimit as u32;
        a32.r[2] = 0;
        a32.r[0] = 0;
        a32.r[3] = 0;
        handle_svc_a32(
            u16::from(SvcId::GetInfo.as_u8()),
            m32,
            tls32,
            &mut a32,
            &mut k32,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(a32.r[0], 0);
        a32.r[2] = crate::kernel_objects::LimitableResource::ThreadCountMax as u32;
        handle_svc_a32(
            u16::from(SvcId::GetResourceLimitLimitValue.as_u8()),
            m32,
            tls32,
            &mut a32,
            &mut k32,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(a32.r[0], 0);
        assert_eq!(a32.r[1], 32);
        assert_eq!(a32.r[2], 0);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end SVC 0x22 user-buffer state/attribute validation and >256B round-trip"
    )]
    #[test]
    fn send_sync_request_with_user_buffer_validates_state_attr_and_large_payload() {
        use crate::ipc::{
            CMIF_IN_MAGIC, CMIF_OUT_MAGIC, CommandHeader, CommandType, IpcContext, IpcRequest,
            IpcResponse, IpcRouter, ServiceCmdMeta, ServiceHandler, ServiceRegistry,
        };
        use crate::memory_types::MemoryAttribute;
        use crate::services::sd_fs::MemorySdFs;

        struct EchoHandler;
        impl ServiceHandler for EchoHandler {
            fn service_name(&self) -> &'static str {
                "echo:ub"
            }

            fn interface_name(&self) -> &'static str {
                "echo::IUserBuffer"
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                &[]
            }

            fn handle_request(
                &mut self,
                _ctx: &mut IpcContext<'_>,
                req: &IpcRequest<'_>,
            ) -> IpcResponse {
                IpcResponse::ok_raw(req.raw_in.to_vec())
            }
        }

        let (mut kernel, main_t, tls) = make_kernel_and_main();
        let mut mem = MockMemory::default();
        let mut host = MockHost::new();
        let mut tls_alloc = TlsSlotAllocator::new();

        let mut registry = ServiceRegistry::new();
        registry
            .register("echo:ub", || Box::new(EchoHandler))
            .unwrap();
        let mut ipc =
            IpcRouter::with_registry_and_sd(registry, Box::new(MemorySdFs::new())).unwrap();

        let (sess_obj, gh) = kernel.create_and_insert_ipc_session("echo:ub").unwrap();
        ipc.attach_port_session(sess_obj, "echo:ub").unwrap();
        let mut ctx = CpuContext::default();
        let sess_handle = u64::from(gh.raw());

        // Map a Normal RW heap region at heap_start for the user buffer via SetHeapSize SVC.
        let heap_va = kernel.page_table().heap_region().start;
        assert!(ctx.set_gpr(1, crate::page_table::HOS_REGION_ALIGNMENT));
        handle_svc(
            u16::from(SvcId::SetHeapSize.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.gpr(0).unwrap(), 0);

        let large_payload: Vec<u8> = (0..320_usize)
            .map(|i| u8::try_from((i * 3) & 0xFF).unwrap())
            .collect();
        let data_words = u16::try_from(4 + 4 + (large_payload.len() / 4)).unwrap();
        let mut frame = vec![0u8; 0x1000];
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: crate::ipc::BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        frame[0..4].copy_from_slice(&hdr[0].to_le_bytes());
        frame[4..8].copy_from_slice(&hdr[1].to_le_bytes());
        frame[16..20].copy_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        frame[24..28].copy_from_slice(&7_u32.to_le_bytes());
        frame[32..32 + large_payload.len()].copy_from_slice(&large_payload);
        mem.write_raw(heap_va, &frame);

        // Non-NONE attribute (Uncached) on Normal page must be rejected.
        let attr_set_rc = kernel
            .dispatch_svc(
                main_t,
                SvcRequest::SetMemoryAttribute {
                    addr: heap_va,
                    size: ByteLen::new(0x1000),
                    mask: MemoryAttribute::UNCACHED,
                    value: MemoryAttribute::UNCACHED,
                },
                None,
            )
            .result;
        assert_eq!(attr_set_rc, ResultCode::SUCCESS);
        assert!(ctx.set_gpr(0, heap_va.get()));
        assert!(ctx.set_gpr(1, 0x1000));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.gpr(0).unwrap(),
            u64::from(ResultCode::KERNEL_INVALID_CURRENT_MEMORY.raw())
        );

        // Clear Uncached attribute -> succeeds and echoes >256 B request & response.
        let attr_clr_rc = kernel
            .dispatch_svc(
                main_t,
                SvcRequest::SetMemoryAttribute {
                    addr: heap_va,
                    size: ByteLen::new(0x1000),
                    mask: MemoryAttribute::UNCACHED,
                    value: MemoryAttribute::NONE,
                },
                None,
            )
            .result;
        assert_eq!(attr_clr_rc, ResultCode::SUCCESS);
        assert!(ctx.set_gpr(0, heap_va.get()));
        assert!(ctx.set_gpr(1, 0x1000));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.gpr(0).unwrap(), 0);
        let mut resp = vec![0u8; 0x200];
        mem.read_bytes(heap_va, &mut resp).unwrap();
        let magic = u32::from_le_bytes(resp[16..20].try_into().unwrap());
        let rc = u32::from_le_bytes(resp[24..28].try_into().unwrap());
        assert_eq!(magic, CMIF_OUT_MAGIC);
        assert_eq!(rc, 0);
        assert_eq!(&resp[32..32 + large_payload.len()], &large_payload[..]);

        // Ineligible memory state (ThreadLocal TLS page) must be rejected.
        assert!(ctx.set_gpr(0, tls.get()));
        assert!(ctx.set_gpr(1, 0x1000));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.gpr(0).unwrap(),
            u64::from(ResultCode::KERNEL_INVALID_CURRENT_MEMORY.raw())
        );

        // Valid mapped 2 MiB user buffer succeeds (no artificial 1 MiB cap; Step 1 reads only
        // MAX_HIPC_WIRE_FRAME_BYTES = 8 KiB).
        let mut frame_8k = vec![0u8; crate::ipc::MAX_HIPC_WIRE_FRAME_BYTES];
        frame_8k[..frame.len()].copy_from_slice(&frame);
        mem.write_raw(heap_va, &frame_8k);
        let two_mib = crate::page_table::HOS_REGION_ALIGNMENT;
        assert_eq!(two_mib, 2 * 1024 * 1024);
        assert!(ctx.set_gpr(0, heap_va.get()));
        assert!(ctx.set_gpr(1, two_mib));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.gpr(0).unwrap(), 0);
        let mut resp_2m = vec![0u8; 0x200];
        mem.read_bytes(heap_va, &mut resp_2m).unwrap();
        assert_eq!(
            u32::from_le_bytes(resp_2m[16..20].try_into().unwrap()),
            CMIF_OUT_MAGIC
        );
        assert_eq!(&resp_2m[32..32 + large_payload.len()], &large_payload[..]);

        // Zero size -> KERNEL_INVALID_SIZE.
        assert!(ctx.set_gpr(0, heap_va.get()));
        assert!(ctx.set_gpr(1, 0));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.gpr(0).unwrap(),
            u64::from(ResultCode::KERNEL_INVALID_SIZE.raw())
        );

        // Misaligned address -> KERNEL_INVALID_ADDRESS.
        assert!(ctx.set_gpr(0, heap_va.get() + 0x100));
        assert!(ctx.set_gpr(1, 0x1000));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.gpr(0).unwrap(),
            u64::from(ResultCode::KERNEL_INVALID_ADDRESS.raw())
        );

        // Misaligned size -> KERNEL_INVALID_SIZE.
        assert!(ctx.set_gpr(0, heap_va.get()));
        assert!(ctx.set_gpr(1, 0x1800));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.gpr(0).unwrap(),
            u64::from(ResultCode::KERNEL_INVALID_SIZE.raw())
        );

        // Unmapped tail page past 2 MiB mapped heap -> KERNEL_INVALID_CURRENT_MEMORY.
        assert!(ctx.set_gpr(0, heap_va.get()));
        assert!(ctx.set_gpr(1, two_mib + 0x1000));
        assert!(ctx.set_gpr(2, sess_handle));
        handle_svc(
            u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut ipc,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(
            ctx.gpr(0).unwrap(),
            u64::from(ResultCode::KERNEL_INVALID_CURRENT_MEMORY.raw())
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end SVC/IPC test exercises heap, tmem, appletOE, storage open and close"
    )]
    fn tmem_reclaim_after_handle_storage_close_publishes_restore_batch() {
        use crate::ipc::IpcRouter;
        use crate::services::applet::ApplicationProxyService;

        let (mut kernel, main_t, tls) = make_kernel_and_main();
        kernel.register_named_port("appletOE", 8).unwrap();
        let mut mem = MockMemory::default();
        mem.map_zeroed(tls, 0x1000);
        let mut host = MockHost::new();
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("appletOE", || Box::new(ApplicationProxyService::new()))
            .unwrap();
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls, 1);

        // 1. SetHeapSize(HOS_REGION_ALIGNMENT) -> guest heap region.
        let mut ctx = CpuContext::default();
        ctx.x[1] = HOS_REGION_ALIGNMENT;
        handle_svc(
            u16::from(SvcId::SetHeapSize.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        let heap_va = GuestVAddr::new(ctx.x[1]);
        mem.map_zeroed(heap_va, usize::try_from(HOS_REGION_ALIGNMENT).unwrap());

        // 2. CreateTransferMemory(heap_va, 0x1000, NONE) -> tmem_gh.
        ctx = CpuContext::default();
        ctx.x[1] = heap_va.get();
        ctx.x[2] = 0x1000;
        ctx.x[3] = u64::from(MemoryPermission::NONE.raw());
        handle_svc(
            u16::from(SvcId::CreateTransferMemory.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        let tmem_gh = u32::try_from(ctx.x[1]).unwrap();

        // 3. ConnectToNamedPort("appletOE") -> oe_gh.
        let port_va = heap_va.checked_add(ByteLen::new(0x800)).unwrap();
        mem.write_raw(port_va, b"appletOE\0");
        ctx = CpuContext::default();
        ctx.x[1] = port_va.get();
        handle_svc(
            u16::from(SvcId::ConnectToNamedPort.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        let oe_gh = u32::try_from(ctx.x[1]).unwrap();

        let send_cmif_req = |sess_gh: u32,
                             cmd_id: u32,
                             send_pid: bool,
                             copy_handles: &[u32],
                             raw: &[u8],
                             mem: &mut MockMemory,
                             kernel: &mut KernelState,
                             host: &mut MockHost,
                             router: &mut IpcRouter,
                             tls_alloc: &mut TlsSlotAllocator|
         -> Vec<u8> {
            let req = crate::services::test_harness::build_cmif_req(
                send_pid,
                copy_handles,
                &[],
                &[],
                &[],
                &[],
                cmd_id,
                raw,
            );
            mem.write_raw(tls, &req);

            let mut c = CpuContext::default();
            c.x[0] = u64::from(sess_gh);
            handle_svc(
                u16::from(SvcId::SendSyncRequest.as_u8()),
                main_t,
                tls,
                &mut c,
                kernel,
                mem,
                host,
                router,
                tls_alloc,
                false,
            )
            .unwrap();
            assert_eq!(c.x[0], 0);
            let mut out = vec![0u8; 0x100];
            mem.read_bytes(tls, &mut out).unwrap();
            out
        };

        // 4. OpenApplicationProxy (cmd 0) -> proxy_gh, GetLibraryAppletCreator (cmd 11) -> lac_gh.
        let out_proxy = send_cmif_req(
            oe_gh,
            0,
            true,
            &[0xFFFF_8001],
            &[0u8; 8],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let proxy_gh = u32::from_le_bytes(out_proxy[12..16].try_into().unwrap());
        let out_lac = send_cmif_req(
            proxy_gh,
            11,
            false,
            &[],
            &[],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let lac_gh = u32::from_le_bytes(out_lac[12..16].try_into().unwrap());

        // 5. CreateHandleStorage (cmd 12) -> storage_gh (acquires service ref on tmem).
        let out_st = send_cmif_req(
            lac_gh,
            12,
            false,
            &[tmem_gh],
            &4096_i64.to_le_bytes(),
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let storage_gh = u32::from_le_bytes(out_st[12..16].try_into().unwrap());

        // 6. CloseHandle(tmem_gh): service ref still held, so NO restore batch published yet.
        let batches_before_close_tmem = host.published_batches.len();
        ctx = CpuContext::default();
        ctx.x[0] = u64::from(tmem_gh);
        handle_svc(
            u16::from(SvcId::CloseHandle.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        assert_eq!(host.published_batches.len(), batches_before_close_tmem);

        // 7. CloseHandle(storage_gh): releases last service ref -> publishes Map(READ_WRITE) batch!
        ctx = CpuContext::default();
        ctx.x[0] = u64::from(storage_gh);
        handle_svc(
            u16::from(SvcId::CloseHandle.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        assert_eq!(host.published_batches.len(), batches_before_close_tmem + 1);
        let restore_batch = host.published_batches.last().unwrap();
        assert!(restore_batch.va_updates.iter().any(|u| {
            matches!(
                u,
                crate::published_table::VaMappingUpdate::Map { va_start, perms, .. }
                    if *va_start == heap_va && *perms == MemoryPermission::READ_WRITE
            )
        }));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end privileged tmem test covers both cmd 11 and cmd 12 under Perm_None"
    )]
    fn tmem_storage_privileged_physical_read_bypasses_guest_perm_none() {
        use crate::ipc::IpcRouter;
        use crate::services::applet::ApplicationProxyService;

        struct PermNoneRejectingMem {
            inner: MockMemory,
            denied_va: GuestVAddr,
            denied_len: u64,
        }

        impl GuestMemoryAccess for PermNoneRejectingMem {
            fn read_bytes(
                &mut self,
                addr: GuestVAddr,
                dst: &mut [u8],
            ) -> Result<(), GuestAccessError> {
                let end = addr.get().saturating_add(dst.len() as u64);
                let denied_end = self.denied_va.get().saturating_add(self.denied_len);
                if addr.get() < denied_end && end > self.denied_va.get() {
                    return Err(GuestAccessError::PermissionDenied {
                        addr,
                        len: ByteLen::new(dst.len() as u64),
                    });
                }
                self.inner.read_bytes(addr, dst)
            }

            fn write_bytes(
                &mut self,
                addr: GuestVAddr,
                writer: WriterId,
                src: &[u8],
            ) -> Result<(), GuestAccessError> {
                self.inner.write_bytes(addr, writer, src)
            }

            fn zero_range(
                &mut self,
                addr: GuestVAddr,
                len: ByteLen,
                writer: WriterId,
            ) -> Result<(), GuestAccessError> {
                self.inner.zero_range(addr, len, writer)
            }

            fn kernel_zero_range(
                &mut self,
                addr: GuestVAddr,
                len: ByteLen,
                writer: WriterId,
                kind: KernelZeroKind,
            ) -> Result<(), GuestAccessError> {
                self.inner.kernel_zero_range(addr, len, writer, kind)
            }
        }

        let (mut kernel, main_t, tls) = make_kernel_and_main();
        kernel.register_named_port("appletOE", 8).unwrap();
        let mut raw_mem = MockMemory::default();
        raw_mem.map_zeroed(tls, 0x1000);
        let mut host = MockHost::new();
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("appletOE", || Box::new(ApplicationProxyService::new()))
            .unwrap();
        let mut tls_alloc = TlsSlotAllocator::with_initial_page(tls, 1);

        // Allocate heap region: page 0 for TransferMemory (NONE), page 1 for IPC B/port.
        let mut ctx = CpuContext::default();
        ctx.x[1] = HOS_REGION_ALIGNMENT;
        handle_svc(
            u16::from(SvcId::SetHeapSize.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut raw_mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        let tmem_va = GuestVAddr::new(ctx.x[1]);
        let io_va = tmem_va.checked_add(ByteLen::new(0x1000)).unwrap();
        raw_mem.map_zeroed(tmem_va, 0x1000);
        raw_mem.map_zeroed(io_va, 0x1000);

        // Populate physical RAM backing `tmem_va` with payload before guest loses permission.
        let segs = kernel
            .page_table()
            .translate_va(tmem_va, ByteLen::new(0x1000))
            .unwrap();
        let tmem_paddr = segs[0].paddr;
        for (i, &b) in b"TMEM_PHYS_OK".iter().enumerate() {
            host.physical_mem
                .insert(tmem_paddr.get().saturating_add(i as u64), b);
        }

        // CreateTransferMemory with MemoryPermission::NONE.
        ctx = CpuContext::default();
        ctx.x[1] = tmem_va.get();
        ctx.x[2] = 0x1000;
        ctx.x[3] = u64::from(MemoryPermission::NONE.raw());
        handle_svc(
            u16::from(SvcId::CreateTransferMemory.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut raw_mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        assert_eq!(ctx.x[0], 0);
        let tmem_gh = u32::try_from(ctx.x[1]).unwrap();

        let mut mem = PermNoneRejectingMem {
            inner: raw_mem,
            denied_va: tmem_va,
            denied_len: 0x1000,
        };

        // Connect to appletOE -> OpenApplicationProxy -> GetLibraryAppletCreator.
        mem.inner.write_raw(io_va, b"appletOE\0");
        ctx = CpuContext::default();
        ctx.x[1] = io_va.get();
        handle_svc(
            u16::from(SvcId::ConnectToNamedPort.as_u8()),
            main_t,
            tls,
            &mut ctx,
            &mut kernel,
            &mut mem,
            &mut host,
            &mut router,
            &mut tls_alloc,
            false,
        )
        .unwrap();
        let oe_gh = u32::try_from(ctx.x[1]).unwrap();

        let send_cmif = |sess_gh: u32,
                         cmd_id: u32,
                         send_pid: bool,
                         copy_handles: &[u32],
                         b_descs: &[(u64, u64)],
                         raw: &[u8],
                         mem: &mut PermNoneRejectingMem,
                         kernel: &mut KernelState,
                         host: &mut MockHost,
                         router: &mut IpcRouter,
                         tls_alloc: &mut TlsSlotAllocator|
         -> Vec<u8> {
            let b_vec: Vec<crate::ipc::wire::BufferDescriptorABW> = b_descs
                .iter()
                .map(|&(address, size)| crate::ipc::wire::BufferDescriptorABW {
                    address,
                    size,
                    flags: 0,
                })
                .collect();
            let req = crate::services::test_harness::build_cmif_req(
                send_pid,
                copy_handles,
                &[],
                &[],
                &b_vec,
                &[],
                cmd_id,
                raw,
            );
            mem.inner.write_raw(tls, &req);

            let mut c = CpuContext::default();
            c.x[0] = u64::from(sess_gh);
            handle_svc(
                u16::from(SvcId::SendSyncRequest.as_u8()),
                main_t,
                tls,
                &mut c,
                kernel,
                mem,
                host,
                router,
                tls_alloc,
                false,
            )
            .unwrap();
            assert_eq!(c.x[0], 0);
            let mut out = vec![0u8; 0x100];
            mem.read_bytes(tls, &mut out).unwrap();
            out
        };

        let out_proxy = send_cmif(
            oe_gh,
            0,
            true,
            &[0xFFFF_8001],
            &[],
            &[0u8; 8],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let proxy_gh = u32::from_le_bytes(out_proxy[12..16].try_into().unwrap());
        let out_lac = send_cmif(
            proxy_gh,
            11,
            false,
            &[],
            &[],
            &[],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let lac_gh = u32::from_le_bytes(out_lac[12..16].try_into().unwrap());

        // cmd 11 (CreateTransferMemoryStorage) must succeed despite MemoryPermission::NONE!
        let mut tmem_req_raw = Vec::new();
        tmem_req_raw.extend_from_slice(&1_u64.to_le_bytes());
        tmem_req_raw.extend_from_slice(&4096_i64.to_le_bytes());
        let out_st11 = send_cmif(
            lac_gh,
            11,
            false,
            &[tmem_gh],
            &[],
            &tmem_req_raw,
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let st11_gh = u32::from_le_bytes(out_st11[12..16].try_into().unwrap());
        let out_acc11 = send_cmif(
            st11_gh,
            0,
            false,
            &[],
            &[],
            &[],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let acc11_gh = u32::from_le_bytes(out_acc11[12..16].try_into().unwrap());
        let read_out_va = io_va.checked_add(ByteLen::new(0x100)).unwrap();
        let _ = send_cmif(
            acc11_gh,
            11,
            false,
            &[],
            &[(read_out_va.get(), 12)],
            &0_i64.to_le_bytes(),
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let mut read_buf = [0u8; 12];
        mem.read_bytes(read_out_va, &mut read_buf).unwrap();
        assert_eq!(&read_buf, b"TMEM_PHYS_OK");

        // cmd 12 (CreateHandleStorage) must also succeed despite MemoryPermission::NONE!
        let out_st12 = send_cmif(
            lac_gh,
            12,
            false,
            &[tmem_gh],
            &[],
            &4096_i64.to_le_bytes(),
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let st12_gh = u32::from_le_bytes(out_st12[12..16].try_into().unwrap());
        let out_tacc12 = send_cmif(
            st12_gh,
            1,
            false,
            &[],
            &[],
            &[],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        let tacc12_gh = u32::from_le_bytes(out_tacc12[12..16].try_into().unwrap());
        let tacc_sz_resp = send_cmif(
            tacc12_gh,
            0,
            false,
            &[],
            &[],
            &[],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        assert_eq!(
            i64::from_le_bytes(tacc_sz_resp[32..40].try_into().unwrap()),
            4096
        );
        let tacc_handle_resp = send_cmif(
            tacc12_gh,
            1,
            false,
            &[],
            &[],
            &[],
            &mut mem,
            &mut kernel,
            &mut host,
            &mut router,
            &mut tls_alloc,
        );
        assert_eq!(
            u32::from_le_bytes(tacc_handle_resp[24..28].try_into().unwrap()),
            0
        );
        assert_ne!(
            u32::from_le_bytes(tacc_handle_resp[4..8].try_into().unwrap()),
            0
        );
    }
}
