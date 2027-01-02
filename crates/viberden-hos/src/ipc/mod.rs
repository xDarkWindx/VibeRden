//! Horizon OS pure Layer 1 IPC subsystem (`#![forbid(unsafe_code)]`).
//!
//! Houses:
//! - [`wire`]: HIPC / CMIF / TIPC wire format parser and builder over the 256-byte TLS buffer.
//! - [`domain`]: Bounded 1-based CMIF domain virtual object table (`DomainTable`).
//! - [`gap_report`]: Deduplicated service/SVC gap telemetry with causal fault ranking.
//! - [`sm`]: Named port `"sm:"` (`nn::sm::detail::IUserInterface`) over CMIF and TIPC.
//! - [`IpcRouter`] / [`IpcBridge`]: Refcounted generational arenas, `Control 0..=4`,
//!   `Close`/`TipcClose`, and the 3-step lock-free guest RAM protocol (`step1_precopy` →
//!   `step2_dispatch` → `step3_writeback_or_rollback`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use viberden_hw_spec::PlatformFacts;
use viberden_memory_model::GuestMemoryAccess;
use viberden_state::{StateError, StateReader, StateWriter};
use viberden_types::{
    ByteLen, GuestPAddr, GuestVAddr, Handle, KernelObjectHandle, SlotMap, TitleId, WriterId,
};

use crate::guest_report::{NvdrvCallEvent, ServiceCallStats};
use crate::handle_table::{GuestHandle, ResolvedHandle};
use crate::kernel_objects::{KObject, KSharedMemory, KTransferMemory};
use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;
use crate::runner::HeadlessGpuCounters;
use crate::services::audio_renderer::AudioRendererCore;
use crate::services::fsp_srv::SaveDataFsHandle;
use crate::services::nvdrv::{PendingGpuSubmit, PendingMultimediaSubmit};
use crate::services::ro::PendingRoOp;
use crate::services::romfs::VirtualStorage;
use crate::services::sd_fs::{MemorySdFs, SdFileId, VirtualSdFs};
use crate::services::time::{SessionClock, SystemClockState, TIME_SHARED_MEMORY_SIZE};
use crate::services::{AppletState, AudioPcmSink, AudioState, FramesShown};
use crate::services::{
    NvDrvState, ServiceSet, ViState,
    graphics_supervisor::{PendingVideo, VideoWait, ready_native_waits},
};
use crate::svc::KernelState;

pub mod domain;
pub mod gap_report;
pub(crate) mod saved;
pub mod sm;
pub mod wire;

pub(crate) use saved::saved_service;

pub use domain::{DomainObjectId, DomainTable, MAX_DOMAIN_OBJECTS_PER_SESSION};
pub use gap_report::{
    IpcWireSummary, LogBudget, MAX_GAP_ENTRIES, PAYLOAD_SAMPLE_CAPACITY, ServiceGapEntry,
    ServiceGapKey, ServiceGapKind, ServiceGapReport,
};
pub use sm::{SM_COMMANDS, SM_SERVICE_NAME_LEN, SmUserInterface, decode_service_name};
pub use wire::{
    BufferCFlags, BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX, CMIF_ALIGNMENT_WORDS,
    CMIF_DOMAIN_HEADER_BYTES, CMIF_HEADER_BYTES, CMIF_IN_MAGIC, CMIF_OUT_MAGIC, CMIF_PADDING_WORDS,
    CmifDomainCommand, CmifDomainInHeader, CmifDomainOutHeader, CmifInHeader, CmifOutHeader,
    CmifResponseSpec, CommandHeader, CommandType, HandleDescriptor, IPC_BUFFER_SIZE,
    IPC_BUFFER_WORDS, MAX_DESCRIPTOR_HANDLES, ParsedIpcMessage, ParsedPayload,
    PreparsedDescriptors, TipcResponseSpec, WireCounters, WireError, build_cmif_response,
    build_tipc_response, parse_request, preparse_descriptors,
};

/// Maximum live refcounted `ServiceHandler` instances in [`IpcRouter`].
pub const MAX_IPC_HANDLERS: u32 = 1024;
/// Maximum live refcounted CMIF domain tables in [`IpcRouter`].
pub const MAX_IPC_DOMAINS: u32 = 256;
/// Maximum byte length copied from a single guest IPC buffer descriptor (`16 MiB`).
pub const MAX_BUFFER_COPY_BYTES_PER_DESC: usize = 16 * 1024 * 1024;
/// Maximum aggregate byte length copied across all descriptors in one IPC request (`32 MiB`).
pub const MAX_BUFFER_COPY_BYTES_TOTAL: usize = 32 * 1024 * 1024;
/// Upper bound on bytes read from a guest user IPC buffer (`svcSendSyncRequestWithUserBuffer`) in
/// Step 1 (`8 KiB`).
///
/// The HIPC wire layout has a strict mathematical upper bound:
/// - `8` B command header (2 words)
/// - `+ 132` B special/handle header (`4` B header + `8` B PID + `15 * 4` B copy + `15 * 4` B move)
/// - `+ 15 * 8` B `X` descriptors (`120` B)
/// - `+ 15 * 12` B `A` descriptors (`180` B)
/// - `+ 15 * 12` B `B` descriptors (`180` B)
/// - `+ 15 * 12` B `W` descriptors (`180` B)
/// - `+ 1023 * 4` B raw data section (`4,092` B, 10-bit `data_words`)
/// - `+ 13 * 8` B trailing `C` receive-list descriptors (`104` B)
///
/// Total mathematical wire upper bound: **4,996 bytes** (`< 8,192` B).
///
/// Reading only `buffer_size.min(MAX_HIPC_WIRE_FRAME_BYTES)` lets guests pass arbitrarily large
/// mapped user buffers (e.g. `2 MiB` or `64 MiB`) while bounding host Step 1 allocation to `8 KiB`.
pub const MAX_HIPC_WIRE_FRAME_BYTES: usize = 8192;
/// Chunk size (`2 MiB`) used to stream `fsp-srv` `IStorage::Read`, `IFile::Read`, and
/// `IFile::Write` transfers in IPC Step 3 outside `KernelLock`.
pub const STORAGE_STREAM_CHUNK_BYTES: usize = 2 * 1024 * 1024;
/// Default CMIF pointer buffer size returned by `Control::QueryPointerBufferSize` (`0x500`).
pub const DEFAULT_POINTER_BUFFER_SIZE: u16 = 0x500;

/// Defensive IPC buffer, truncation, and chunked-streaming diagnostic counters owned by
/// [`IpcRouter`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IpcDiagStats {
    /// Requests rejected for exceeding `MAX_BUFFER_COPY_BYTES_PER_DESC` / `MAX_BUFFER_COPY_BYTES_TOTAL`.
    pub buffer_copy_limit_rejections: u64,
    /// Output `B` buffer payloads truncated to fit the guest descriptor capacity.
    pub out_buffer_b_truncations: u64,
    /// Output `C` buffer payloads truncated to fit the guest descriptor capacity.
    pub out_buffer_c_truncations: u64,
    /// High-water mark in bytes of any single `B` writeback or streamed storage/file read.
    pub max_out_buffer_b_bytes: u64,
    /// High-water mark in bytes of any single `IStorage::Read` or `IFile::Read`.
    pub max_storage_read_bytes: u64,
    /// High-water mark in bytes of any single `IFile::Write`.
    pub max_storage_write_bytes: u64,
    /// Total completed streamed `IStorage::Read` / `IFile::Read` transfers.
    pub storage_stream_reads: u64,
    /// Total bytes delivered across completed streamed storage/file reads.
    pub storage_stream_read_bytes: u64,
    /// Total completed streamed `IFile::Write` transfers.
    pub storage_stream_writes: u64,
    /// Total bytes written across completed streamed file writes.
    pub storage_stream_write_bytes: u64,
    /// Mid-stream `hle_mem.write_bytes` faults during Step 3 `PendingStorageRead` execution.
    pub streaming_partial_write_faults: u64,
    /// Native video waits dropped because resuming them failed (image gone, guest memory
    /// unmapped); the IPC call that happened to run them is not affected.
    pub video_resume_failures: u64,
}

/// Generational arena marker domain for refcounted IPC [`ServiceHandler`] instances.
#[derive(Debug)]
pub struct HandlerDomain;

/// Generational handle identifying a refcounted IPC [`ServiceHandler`] in [`IpcRouter`].
pub type HandlerId = Handle<HandlerDomain>;

/// Generational arena marker domain for refcounted CMIF [`DomainTable`] instances.
#[derive(Debug)]
pub struct IpcDomainDomain;

/// Generational handle identifying a refcounted CMIF [`DomainTable`] in [`IpcRouter`].
pub type DomainId = Handle<IpcDomainDomain>;

/// Session dispatch mode bound to a live `KClientSession`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum SessionMode {
    /// Standard (non-domain) session routing directly to a single [`HandlerId`].
    Plain(HandlerId),
    /// Converted CMIF domain session routing through a refcounted [`DomainId`].
    Domain(DomainId),
}

/// Implementation status metadata for a single HOS service command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ServiceCmdStatus {
    /// Command is implemented with functional HOS semantics.
    Implemented,
    /// Command returns a declared `SUCCESS` stub and records `StubOkCommand`.
    StubOk,
    /// Command is not implemented and records `UnimplementedCommand`.
    Unimplemented,
}

/// Static metadata describing one command in a [`ServiceHandler::command_table`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServiceCmdMeta {
    /// Numeric CMIF or TIPC command ID.
    pub cmd_id: u32,
    /// Canonical HOS command name.
    pub name: &'static str,
    /// Implementation status.
    pub status: ServiceCmdStatus,
}

/// Pre-copied, validated IPC request delivered to [`ServiceHandler::handle_request`].
#[derive(Debug)]
pub struct IpcRequest<'a> {
    /// `true` for TIPC requests, `false` for CMIF requests.
    pub is_tipc: bool,
    /// Decoded CMIF or TIPC command identifier.
    pub cmd_id: u32,
    /// Kernel-verified caller PID when `send_pid == true` in `HandleDescriptor`.
    pub caller_pid: Option<u64>,
    /// Raw input payload bytes following the CMIF header (or raw TIPC body).
    pub raw_in: &'a [u8],
    /// Pre-copied `X` (pointer) input buffers.
    pub buffers_x: &'a [Vec<u8>],
    /// Pre-copied `A` (send map-alias) input buffers.
    pub buffers_a: &'a [Vec<u8>],
    /// Byte capacities of `B` (receive map-alias) output descriptors.
    pub buffer_b_lens: &'a [usize],
    /// Byte capacities of `C` (receive pointer) output descriptors.
    pub buffer_c_lens: &'a [usize],
    /// Copy handles pre-resolved through `KHandleTable::resolve` before invoking the handler.
    pub copy_handles: &'a [ResolvedHandle],
    /// Raw move handle words from `HandleDescriptor`.
    pub move_handles: &'a [u32],
    /// Trailing input domain object IDs (non-empty only on CMIF domain `SendMessage`).
    pub domain_in_objects: &'a [u32],
}

impl<'a> IpcRequest<'a> {
    /// `HipcAutoSelect` input `idx`: the non-empty `A` buffer, else the `X` buffer. Clients send
    /// both descriptors and leave the unused one empty.
    #[must_use]
    pub fn auto_in(&self, idx: usize) -> &'a [u8] {
        match (self.buffers_a.get(idx), self.buffers_x.get(idx)) {
            (Some(a), _) if !a.is_empty() => a,
            (_, Some(x)) => x,
            _ => &[],
        }
    }

    /// `HipcAutoSelect` output capacity at `idx`: the non-empty `B` descriptor, else `C`.
    #[must_use]
    pub fn auto_out_cap(&self, idx: usize) -> usize {
        match (self.buffer_b_lens.get(idx), self.buffer_c_lens.get(idx)) {
            (Some(&b), _) if b > 0 => b,
            (_, Some(&c)) => c,
            _ => 0,
        }
    }
}

/// Outgoing kernel object or HLE sub-interface returned in [`IpcResponse::out_objects`].
pub enum OutObject {
    /// Existing kernel object returned via a copy handle slot.
    CopyHandle(KernelObjectHandle),
    /// Move handle slot (`None` encodes null handle `0`, required for TIPC `sm::GetService` errors).
    MoveHandle(Option<KernelObjectHandle>),
    /// Newly created HLE interface (becomes a `DomainObjectId` in domain sessions unless
    /// `always_move_handles == true`, otherwise becomes a new `KClientSession` move handle).
    Interface(Box<dyn ServiceHandler>),
    /// Newly created HLE interface always materialized as a plain `KClientSession` and returned
    /// via a **copy handle** slot (required by `ISelfController::GetGraphicsSupervisor`).
    CopySession(Box<dyn ServiceHandler>),
}

impl fmt::Debug for OutObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CopyHandle(h) => f.debug_tuple("CopyHandle").field(h).finish(),
            Self::MoveHandle(h) => f.debug_tuple("MoveHandle").field(h).finish(),
            Self::Interface(handler) => f
                .debug_tuple("Interface")
                .field(&handler.interface_name())
                .finish(),
            Self::CopySession(handler) => f
                .debug_tuple("CopySession")
                .field(&handler.interface_name())
                .finish(),
        }
    }
}

/// Response returned by [`ServiceHandler::handle_request`].
#[derive(Debug)]
pub struct IpcResponse {
    /// Horizon OS result code placed in `CmifOutHeader` or TIPC word 0.
    pub result: ResultCode,
    /// Raw output bytes placed after the response header.
    pub raw_out: Vec<u8>,
    /// Output payloads `(descriptor_index, bytes)` to write into guest `B` buffers.
    pub out_buffers_b: Vec<(usize, Vec<u8>)>,
    /// Output payloads `(descriptor_index, bytes)` to write into guest `C` buffers.
    pub out_buffers_c: Vec<(usize, Vec<u8>)>,
    /// Outgoing copy handles, move handles, or sub-interfaces.
    pub out_objects: Vec<OutObject>,
    /// When `true`, `OutObject::Interface` always allocates a new `KClientSession` move handle
    /// even if the current session has been converted to a CMIF domain (required by `sm:`).
    pub always_move_handles: bool,
}

impl IpcResponse {
    /// Writes `bytes` (truncated to the capacity) into the `HipcAutoSelect` output `idx` that
    /// [`IpcRequest::auto_out_cap`] chose; nothing when both descriptors are empty.
    pub fn push_auto_out(&mut self, req: &IpcRequest<'_>, idx: usize, mut bytes: Vec<u8>) {
        if let Some(&cap) = req.buffer_b_lens.get(idx)
            && cap > 0
        {
            bytes.truncate(cap);
            self.out_buffers_b.push((idx, bytes));
        } else if let Some(&cap) = req.buffer_c_lens.get(idx)
            && cap > 0
        {
            bytes.truncate(cap);
            self.out_buffers_c.push((idx, bytes));
        }
    }

    /// Constructs an empty `SUCCESS` response.
    #[must_use]
    pub const fn ok() -> Self {
        Self {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    /// Constructs a `SUCCESS` response carrying `raw_out` payload bytes.
    #[must_use]
    pub const fn ok_raw(raw_out: Vec<u8>) -> Self {
        Self {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    /// Constructs an empty error response with `result`.
    #[must_use]
    pub const fn err(result: ResultCode) -> Self {
        Self {
            result,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

/// Pure Layer 1 HOS service/interface handler contract.
pub trait ServiceHandler: Send {
    /// Registered HOS service name (e.g. `"sm:"`, `"fsp-srv"`, `"hid"`).
    fn service_name(&self) -> &'static str;
    /// Canonical HOS interface name (e.g. `"fsp-srv::IFileSystem"`).
    fn interface_name(&self) -> &'static str;
    /// Static command metadata table for diagnostics and auditing.
    fn command_table(&self) -> &'static [ServiceCmdMeta];
    /// Returns `true` if this handler accepts TIPC commands (`CommandType::Tipc`).
    fn supports_tipc(&self) -> bool {
        false
    }
    /// Returns `true` if command `cmd_id` streams oversized `A` descriptors in Step 3 instead of
    /// requiring eager Step 1 pre-copy within `MAX_BUFFER_COPY_BYTES_PER_DESC` /
    /// `MAX_BUFFER_COPY_BYTES_TOTAL`.
    fn accepts_deferred_buffer_a(&self, _cmd_id: u32) -> bool {
        false
    }
    /// Pointer buffer size reported by `Control::QueryPointerBufferSize`.
    fn pointer_buffer_size(&self) -> u16 {
        DEFAULT_POINTER_BUFFER_SIZE
    }
    /// Dispatches a validated, pre-copied IPC request.
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse;
    /// Invoked **exactly once** when this handler's refcount reaches `0`
    /// (`CloseVirtualHandle`, `Close`/`TipcClose`, `reclaim_session`, or step-3 rollback).
    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {}
    /// Stops what this service does beside the calls of the guest, and has it go on (`false`).
    fn stand_still(&self, _still: bool) {}
    /// Runs once on a service that came out of a save state, for what other parts of the session
    /// have to know about it.
    fn state_loaded(&mut self) {}
    /// Writes the name of the type and its state ([`saved::saved_service`]).
    fn save_state(&self, _w: &mut StateWriter) -> Result<(), StateError> {
        Err(StateError::Unsupported(self.interface_name().to_owned()))
    }
    /// Optional downcast hook for services that receive another HLE sub-interface as a CMIF input
    /// object (e.g. `IApplicationFunctions::UnpopToUserChannel` receiving `am::IStorage`).
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
}

/// Metadata recorded when a guest registers a dynamic service via `sm::RegisterService`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct DynamicServiceInfo {
    /// Whether the service was registered as a light session service.
    pub is_light: bool,
    /// Maximum concurrent sessions requested by the guest.
    pub max_sessions: u32,
}

type ServiceFactory = Box<dyn Fn() -> Box<dyn ServiceHandler> + Send>;

/// Cold-path registry mapping HOS service names to per-session handler factories.
///
/// Zero mutable globals: owned by [`IpcRouter`] under a single emulator session.
#[derive(Default)]
pub struct ServiceRegistry {
    factories: BTreeMap<String, ServiceFactory>,
    dynamic_services: BTreeMap<String, DynamicServiceInfo>,
}

impl fmt::Debug for ServiceRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.factories.keys().map(String::as_str).collect();
        f.debug_struct("ServiceRegistry")
            .field("factories", &names)
            .field("dynamic_services", &self.dynamic_services)
            .finish()
    }
}

impl ServiceRegistry {
    /// Creates an empty [`ServiceRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a service factory for `name`, failing closed with `SM_ALREADY_REGISTERED` if
    /// `name` is already registered as either a built-in HLE service or dynamic service.
    pub fn register<F>(&mut self, name: impl Into<String>, factory: F) -> Result<(), ResultCode>
    where
        F: Fn() -> Box<dyn ServiceHandler> + Send + 'static,
    {
        let key = name.into();
        if self.contains(&key) {
            return Err(ResultCode::SM_ALREADY_REGISTERED);
        }
        self.factories.insert(key, Box::new(factory));
        Ok(())
    }

    /// Registers a guest-owned dynamic service entry (`sm::RegisterService`), failing closed on
    /// duplicate names.
    pub fn register_dynamic(
        &mut self,
        name: String,
        is_light: bool,
        max_sessions: u32,
    ) -> Result<(), ResultCode> {
        if self.contains(&name) {
            return Err(ResultCode::SM_ALREADY_REGISTERED);
        }
        self.dynamic_services.insert(
            name,
            DynamicServiceInfo {
                is_light,
                max_sessions,
            },
        );
        Ok(())
    }

    /// Unregisters a service by name, returning `SM_NOT_REGISTERED` if absent.
    pub fn unregister(&mut self, name: &str) -> Result<(), ResultCode> {
        let removed_factory = self.factories.remove(name).is_some();
        let removed_dynamic = self.dynamic_services.remove(name).is_some();
        if removed_factory || removed_dynamic {
            Ok(())
        } else {
            Err(ResultCode::SM_NOT_REGISTERED)
        }
    }

    /// Returns `true` if `name` is registered as either a built-in factory or dynamic service.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.factories.contains_key(name) || self.dynamic_services.contains_key(name)
    }

    /// Instantiates a fresh [`ServiceHandler`] for `name`, if a factory is registered.
    #[must_use]
    pub fn create(&self, name: &str) -> Option<Box<dyn ServiceHandler>> {
        self.factories.get(name).map(|f| f())
    }

    /// Returns metadata for a dynamically registered service, if present.
    #[must_use]
    pub fn dynamic_service_info(&self, name: &str) -> Option<DynamicServiceInfo> {
        self.dynamic_services.get(name).copied()
    }

    /// Returns the total count of registered services (built-in + dynamic).
    #[must_use]
    pub fn len(&self) -> usize {
        self.factories
            .len()
            .saturating_add(self.dynamic_services.len())
    }

    /// Returns `true` when no services are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.factories.is_empty() && self.dynamic_services.is_empty()
    }
}

/// Privileged physical memory writer used during IPC Step 3 (outside `KernelLock`) to publish
/// service-owned shared memory updates (such as the `0x1000`-byte `time` shared memory page)
/// while bypassing guest read-only permissions.
pub trait PhysicalMemoryWriter {
    /// Writes `src` directly to physical address `paddr` under `writer`.
    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), ResultCode>;

    /// Reads `dst.len()` bytes directly from physical address `paddr` (bypassing guest
    /// `MemoryPermission::NONE` on transfer memory).
    fn read_physical(&self, _paddr: GuestPAddr, _dst: &mut [u8]) -> Result<(), ResultCode> {
        Err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Deferred `time` shared-memory publication + [`SessionClock`] state commit executed atomically
/// in IPC Step 3 outside `KernelLock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingTimeClockCommit {
    /// Physical address of the `0x1000`-byte `time` shared memory page.
    pub paddr: GuestPAddr,
    /// Encoded double-buffered `time` shared memory page to publish.
    pub page_bytes: Box<[u8; TIME_SHARED_MEMORY_SIZE]>,
    /// Target [`SessionClock`] committed only after physical publication succeeds.
    pub clock: SessionClock,
    /// Candidate [`SystemClockState`] committed upon successful physical publication.
    pub next_state: SystemClockState,
}

/// Typed session-level stop request raised by an HLE service (e.g. `fatal:u`, `ISelfController::Exit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionStopRequest {
    /// Guest invoked `fatal:u` with a policy that terminates execution.
    Fatal {
        /// Raw 32-bit Horizon OS `ResultCode` supplied by the guest.
        error_code: u32,
        /// Raw `FatalPolicy` byte (`0` = `ErrorReportAndScreen`, `1` = `ErrorReport`, `2` = `ErrorScreen`).
        policy: u8,
        /// Program counter (`PC`) from `FatalCpuContext` if provided, or `0`.
        pc: u64,
    },
    /// Guest invoked `am::ISelfController::Exit`.
    AppletExit,
    /// Guest invoked `am::IApplicationFunctions::ExecuteProgram`: the session ends and another
    /// program of the same application takes its place.
    ExecuteProgram {
        /// Number of that program inside the application.
        index: u8,
    },
}

/// Deferred `audren:u::IAudioRenderer::RequestUpdate` DSP execution in IPC Step 3 (outside `KernelLock`).
#[derive(Debug, Clone)]
pub struct PendingAudrenUpdate {
    /// Shared per-session DSP core.
    pub core: Arc<Mutex<AudioRendererCore>>,
    /// Copied `RequestUpdate` input buffer from Step 1.
    pub in_buf: Vec<u8>,
    /// Guest output buffer byte capacity.
    pub out_cap: usize,
    /// `true` when the guest output buffer is a `C` descriptor, `false` for `B`.
    pub out_is_c: bool,
    /// Whether the renderer has been started (`Start` cmd 5).
    pub active: bool,
    /// Number of 5 ms DSP frames due on the guest clock (`0` when polled early).
    pub frames_to_render: u32,
    /// Current `IAudioDevice` per-target output volumes.
    pub device_volumes: [f32; 3],
    /// Current `audctl` effective master volume.
    pub master_volume: f32,
    /// Destination Layer 2 PCM output sink.
    pub sink: Arc<dyn AudioPcmSink>,
}

/// Deferred `audout:u` guest PCM buffer read executed in IPC Step 3 (outside `KernelLock`).
#[derive(Debug, Clone)]
pub struct PendingAudioOutPcm {
    /// Guest virtual base address of interleaved signed 16-bit LE PCM samples.
    pub address: GuestVAddr,
    /// Pre-translated contiguous physical runs `(paddr, len)` resolved in Step 2 under `KernelLock`.
    pub phys_runs: Vec<(GuestPAddr, usize)>,
    /// Byte length to read from `address` (even, frame-aligned, capped).
    pub len: usize,
    /// Destination Layer 2 PCM sink.
    pub sink: Arc<dyn AudioPcmSink>,
    /// Unique stream identifier allocated by [`AudioState`].
    pub stream_id: u32,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Interleaved channel count.
    pub channel_count: u32,
    /// Effective linear gain (`session_volume * master_volume`).
    pub volume: f32,
}

/// Deferred guest transfer-memory read executed in IPC Step 3 (outside `KernelLock`).
#[derive(Debug, Clone)]
pub struct PendingTmemRead {
    /// Guest virtual base address of the `KTransferMemory` object.
    pub address: GuestVAddr,
    /// Pre-translated contiguous physical runs `(paddr, len)` resolved in Step 2 under `KernelLock`.
    pub phys_runs: Vec<(GuestPAddr, usize)>,
    /// Shared destination buffer owned by `am::IStorage`.
    pub dst: Arc<Mutex<Vec<u8>>>,
    /// Byte length to read from `address`.
    pub len: usize,
}

/// Source backing a deferred [`PendingStorageRead`] streamed in IPC Step 3 (outside `KernelLock`).
#[derive(Clone)]
pub enum StorageReadSource {
    /// Read-only random-access `fsp-srv::IStorage` (`RomFs`, NCA section, or synthetic storage).
    VirtualStorage(Arc<dyn VirtualStorage>),
    /// Open file on the session's SD card [`VirtualSdFs`].
    SdFile {
        /// Open file handle inside `IpcRouter::sd_fs`.
        file_id: SdFileId,
        /// POSIX timestamp snapshotted in Step 2 for `set_current_posix_secs`.
        now_posix: i64,
    },
    /// Open file on a mounted save-data [`VirtualSdFs`].
    MountedFile {
        /// Shared save-data filesystem mutex held outside `KernelLock` across the chunk loop.
        mounted_fs: SaveDataFsHandle,
        /// Open file handle inside `mounted_fs`.
        file_id: SdFileId,
        /// POSIX timestamp snapshotted in Step 2 for `set_current_posix_secs`.
        now_posix: i64,
    },
}

impl fmt::Debug for StorageReadSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VirtualStorage(st) => f
                .debug_struct("VirtualStorage")
                .field("size", &st.size())
                .finish(),
            Self::SdFile { file_id, now_posix } => f
                .debug_struct("SdFile")
                .field("file_id", file_id)
                .field("now_posix", now_posix)
                .finish(),
            Self::MountedFile {
                file_id, now_posix, ..
            } => f
                .debug_struct("MountedFile")
                .field("file_id", file_id)
                .field("now_posix", now_posix)
                .finish_non_exhaustive(),
        }
    }
}

/// Deferred chunked storage/file read streamed into guest `B[0]` during IPC Step 3
/// (outside `KernelLock`) in `<= STORAGE_STREAM_CHUNK_BYTES` chunks.
#[derive(Debug, Clone)]
pub struct PendingStorageRead {
    /// Backing storage or file source read in Step 3.
    pub source: StorageReadSource,
    /// Starting byte offset within the storage or file.
    pub offset: u64,
    /// Guest virtual base address of `B[0]`.
    pub dst_va: GuestVAddr,
    /// Planned byte count to stream (`<= B[0].size`).
    pub len: usize,
    /// When `true` (`fsp-srv::IFile::Read`), re-encodes `total_bytes_read: i64` into `tls_out`.
    pub report_bytes_read: bool,
    /// Whether the reply is encoded as a CMIF domain response (stamped by `dispatch_service_call`).
    pub is_domain: bool,
}

/// Destination backing a deferred [`PendingStorageWrite`] streamed in IPC Step 3
/// (outside `KernelLock`).
#[derive(Clone)]
pub enum StorageWriteTarget {
    /// Open file on the session's SD card [`VirtualSdFs`].
    SdFile {
        /// Open file handle inside `IpcRouter::sd_fs`.
        file_id: SdFileId,
        /// POSIX timestamp snapshotted in Step 2 for `set_current_posix_secs`.
        now_posix: i64,
    },
    /// Open file on a mounted save-data [`VirtualSdFs`].
    MountedFile {
        /// Shared save-data filesystem mutex held outside `KernelLock` across the chunk loop.
        mounted_fs: SaveDataFsHandle,
        /// Open file handle inside `mounted_fs`.
        file_id: SdFileId,
        /// POSIX timestamp snapshotted in Step 2 for `set_current_posix_secs`.
        now_posix: i64,
    },
}

impl fmt::Debug for StorageWriteTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SdFile { file_id, now_posix } => f
                .debug_struct("SdFile")
                .field("file_id", file_id)
                .field("now_posix", now_posix)
                .finish(),
            Self::MountedFile {
                file_id, now_posix, ..
            } => f
                .debug_struct("MountedFile")
                .field("file_id", file_id)
                .field("now_posix", now_posix)
                .finish_non_exhaustive(),
        }
    }
}

/// Deferred chunked file write streamed from guest `A[0]` during IPC Step 3 (outside `KernelLock`)
/// in `<= STORAGE_STREAM_CHUNK_BYTES` chunks.
#[derive(Debug, Clone)]
pub struct PendingStorageWrite {
    /// Backing file destination written in Step 3.
    pub target: StorageWriteTarget,
    /// Starting byte offset within the file.
    pub offset: u64,
    /// Guest virtual base address of `A[0]`.
    pub src_va: GuestVAddr,
    /// Total byte count to stream from guest `A[0]`.
    pub len: usize,
    /// Whether `WriteOption::Flush` (`option & 1 != 0`) was requested (applied after the last chunk).
    pub flush: bool,
    /// Whether the reply is encoded as a CMIF domain response (stamped by `dispatch_service_call`).
    pub is_domain: bool,
}

struct InputObjectLookup<'a> {
    handlers: &'a SlotMap<HandlerDomain, RefCountedHandler>,
    domains: &'a SlotMap<IpcDomainDomain, RefCountedDomain>,
    sessions: &'a BTreeMap<KernelObjectHandle, SessionMode>,
    domain_id: Option<DomainId>,
}

/// Pure execution context passed to [`ServiceHandler::handle_request`] and
/// [`ServiceHandler::on_close`].
pub struct IpcContext<'a> {
    kernel: &'a mut KernelState,
    registry: &'a mut ServiceRegistry,
    gaps: &'a mut ServiceGapReport,
    sd_fs: &'a mut dyn VirtualSdFs,
    hid_shared_memory_paddr: Option<GuestPAddr>,
    time_shared_memory_paddr: Option<GuestPAddr>,
    current_service_name: &'static str,
    gap_recorded_this_call: bool,
    pending_time_commit: Option<PendingTimeClockCommit>,
    pub(crate) pending_video: Option<PendingVideo>,
    pub(crate) pending_ro: Option<PendingRoOp>,
    pending_gpu_submit: Option<PendingGpuSubmit>,
    pending_multimedia_submit: Option<PendingMultimediaSubmit>,
    pending_tmem_reads: Vec<PendingTmemRead>,
    pending_audio_out_pcm: Vec<PendingAudioOutPcm>,
    pending_audren_update: Option<PendingAudrenUpdate>,
    pending_guest_writes: Vec<(GuestVAddr, Vec<u8>)>,
    pending_storage_read: Option<PendingStorageRead>,
    pending_storage_write: Option<PendingStorageWrite>,
    direct_storage_write_bytes: u64,
    pending_stop_request: Option<SessionStopRequest>,
    nvdrv_event: Option<NvdrvCallEvent>,
    input_lookup: Option<InputObjectLookup<'a>>,
    buffers_a_descs: &'a [BufferDescriptorABW],
    buffers_b_descs: &'a [BufferDescriptorABW],
    deferred_buffers_a: &'a [(usize, GuestVAddr, usize)],
}

impl fmt::Debug for IpcContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IpcContext")
            .field("current_service_name", &self.current_service_name)
            .field("hid_shared_memory_paddr", &self.hid_shared_memory_paddr)
            .field("time_shared_memory_paddr", &self.time_shared_memory_paddr)
            .finish_non_exhaustive()
    }
}

impl IpcContext<'_> {
    /// Creates a new `KEvent` kernel object without inserting a guest handle yet.
    pub fn create_event(&mut self, signaled: bool) -> Result<KernelObjectHandle, ResultCode> {
        self.kernel.create_event_object(signaled)
    }

    /// Creates a persistent service-owned `KEvent` kernel object (`service_ref_count = 1`),
    /// consuming zero guest handle slots until delivered via `OutObject::CopyHandle`.
    pub fn create_owned_event(&mut self, signaled: bool) -> Result<KernelObjectHandle, ResultCode> {
        self.kernel.create_owned_event_object(signaled)
    }

    /// Creates a new `KSharedMemory` kernel object without inserting a guest handle yet.
    pub fn create_shared_memory(
        &mut self,
        shm: KSharedMemory,
    ) -> Result<KernelObjectHandle, ResultCode> {
        self.kernel.create_shared_memory_object(shm)
    }

    /// Creates a persistent service-owned `KSharedMemory` kernel object (`service_ref_count = 1`),
    /// consuming zero guest handle slots until delivered via `OutObject::CopyHandle`.
    pub fn create_owned_shared_memory(
        &mut self,
        shm: KSharedMemory,
    ) -> Result<KernelObjectHandle, ResultCode> {
        self.kernel.create_owned_shared_memory_object(shm)
    }

    /// Acquires one persistent service reference on `obj_h`.
    pub fn acquire_service_ref(&mut self, obj_h: KernelObjectHandle) -> Result<(), ResultCode> {
        self.kernel.acquire_service_ref(obj_h)
    }

    /// Releases one persistent service reference on `obj_h`, reclaiming the kernel object slot
    /// once both service and guest reference counts reach `0`.
    pub fn release_service_ref(&mut self, obj_h: KernelObjectHandle) -> Result<bool, ResultCode> {
        self.kernel.release_service_ref(obj_h)
    }

    /// Returns the [`KTransferMemory`] metadata for `obj_h` if it is a `TransferMemory` object.
    #[must_use]
    pub fn transfer_memory_info(&self, obj_h: KernelObjectHandle) -> Option<KTransferMemory> {
        match self.kernel.objects().get(obj_h).ok()? {
            KObject::TransferMemory(tm) => Some(*tm),
            _ => None,
        }
    }

    /// Defers an `audren:u` `RequestUpdate` DSP step to IPC Step 3 (outside `KernelLock`).
    pub fn defer_audren_update(&mut self, op: PendingAudrenUpdate) {
        self.pending_audren_update = Some(op);
    }

    /// Defers an `audout:u` guest PCM buffer read to IPC Step 3 (outside `KernelLock`).
    #[expect(
        clippy::too_many_arguments,
        reason = "carries pre-translated guest PCM range and audio stream metadata to IPC Step 3"
    )]
    pub fn defer_audio_out_pcm(
        &mut self,
        address: GuestVAddr,
        len: usize,
        sink: Arc<dyn AudioPcmSink>,
        stream_id: u32,
        sample_rate: u32,
        channel_count: u32,
        volume: f32,
    ) {
        let phys_runs = u64::try_from(len)
            .ok()
            .and_then(|n| {
                self.kernel
                    .page_table()
                    .translate_va(address, ByteLen::new(n))
                    .ok()
            })
            .map_or_default(|segs| {
                segs.into_iter()
                    .filter_map(|seg| usize::try_from(seg.len.get()).ok().map(|l| (seg.paddr, l)))
                    .collect()
            });
        self.pending_audio_out_pcm.push(PendingAudioOutPcm {
            address,
            phys_runs,
            len,
            sink,
            stream_id,
            sample_rate,
            channel_count,
            volume,
        });
    }

    /// Defers a guest transfer-memory read to IPC Step 3 (outside `KernelLock`).
    pub fn defer_tmem_read(&mut self, address: GuestVAddr, dst: Arc<Mutex<Vec<u8>>>, len: usize) {
        let phys_runs = u64::try_from(len)
            .ok()
            .and_then(|n| {
                self.kernel
                    .page_table()
                    .translate_va(address, ByteLen::new(n))
                    .ok()
            })
            .map_or_default(|segs| {
                segs.into_iter()
                    .filter_map(|seg| usize::try_from(seg.len.get()).ok().map(|l| (seg.paddr, l)))
                    .collect()
            });
        self.pending_tmem_reads.push(PendingTmemRead {
            address,
            phys_runs,
            dst,
            len,
        });
    }

    /// Defers a direct write into guest virtual memory to IPC Step 3 (outside `KernelLock`).
    /// Only applied when the service response succeeds.
    pub fn defer_guest_write(&mut self, address: GuestVAddr, bytes: Vec<u8>) {
        if !bytes.is_empty() {
            self.pending_guest_writes.push((address, bytes));
        }
    }

    /// Returns `true` when the active IPC session is a CMIF domain.
    #[must_use]
    pub fn is_domain(&self) -> bool {
        self.input_lookup
            .as_ref()
            .is_some_and(|lookup| lookup.domain_id.is_some())
    }

    /// Defers a guest-memory `ldr:ro` NRR/NRO operation to IPC Step 3 (outside `KernelLock`).
    pub(crate) fn defer_ro_op(&mut self, op: PendingRoOp) {
        self.pending_ro = Some(op);
    }

    /// Unmaps an `ldr:ro` NRO alias and queues the mapping batch + icache invalidation.
    pub(crate) fn unmap_alias_code_nro(
        &mut self,
        dst: GuestVAddr,
        nro_src: GuestVAddr,
        nro_size: ByteLen,
        bss_src: GuestVAddr,
        bss_size: ByteLen,
    ) -> Result<(), ResultCode> {
        self.kernel
            .unmap_alias_code_nro(dst, nro_src, nro_size, bss_src, bss_size)
    }

    /// Returns `true` when `[addr, addr + size)` is mapped in the current process page table.
    #[must_use]
    pub fn is_range_mapped(&self, addr: GuestVAddr, size: u64) -> bool {
        if size == 0 || addr.get().checked_add(size).is_none() {
            return false;
        }
        self.kernel
            .page_table()
            .translate_va(addr, ByteLen::new(size))
            .is_ok()
    }

    /// Validates that `[addr, addr + size)` lies within the current process address space and
    /// every mapped page carries `MemoryAttribute::GPU_ACCESSIBLE` (`0x20`).
    pub fn validate_gpu_accessible_range(
        &self,
        addr: GuestVAddr,
        size: u64,
    ) -> Result<(), ResultCode> {
        let Some(end) = addr.get().checked_add(size) else {
            return Err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        };
        if size == 0 || end > self.kernel.page_table().address_limit() {
            return Err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        }
        let mut cur = addr.get();
        while cur < end {
            let (info, _page) = self.kernel.page_table().query_memory(GuestVAddr::new(cur));
            if !info
                .attribute
                .contains(crate::memory_types::MemoryAttribute::GPU_ACCESSIBLE)
            {
                return Err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
            }
            let Some(next) = info.base_address.get().checked_add(info.size.get()) else {
                return Err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
            };
            if next <= cur {
                return Err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
            }
            cur = next;
        }
        Ok(())
    }

    /// Records a typed session-level stop request (e.g. `fatal:u` or `ISelfController::Exit`).
    pub fn request_stop(&mut self, req: SessionStopRequest) {
        self.pending_stop_request = Some(req);
    }

    /// Defers a `time` shared-memory physical write + [`SessionClock`] commit to IPC Step 3
    /// (outside `KernelLock`).
    pub fn defer_time_clock_commit(&mut self, commit: PendingTimeClockCommit) {
        self.pending_time_commit = Some(commit);
    }

    /// Defers a `/dev/nvhost-gpu` `SubmitGpfifo` backend execution to IPC Step 3 (outside
    /// `KernelLock` and outside `Mutex<NvDrvState>`).
    pub fn defer_gpu_submit(&mut self, submit: PendingGpuSubmit) {
        self.pending_gpu_submit = Some(submit);
    }

    /// Defers a `/dev/nvhost-nvdec` / `/dev/nvhost-vic` Host1x submit to IPC Step 3 (outside
    /// `KernelLock`, with live guest memory access).
    pub fn defer_multimedia_submit(&mut self, submit: PendingMultimediaSubmit) {
        self.pending_multimedia_submit = Some(submit);
    }

    /// Defers a chunked `fsp-srv` storage or file read to IPC Step 3 (outside `KernelLock`).
    pub fn defer_storage_read(&mut self, read: PendingStorageRead) {
        self.pending_storage_read = Some(read);
    }

    /// Defers a chunked `fsp-srv` file write from a deferred `A` descriptor to IPC Step 3
    /// (outside `KernelLock`).
    pub fn defer_storage_write(&mut self, write: PendingStorageWrite) {
        self.pending_storage_write = Some(write);
    }

    /// Records the byte size of an eagerly-copied `IFile::Write` so `IpcDiagStats::max_storage_write_bytes`
    /// reflects both eager and streamed writes.
    pub fn record_direct_storage_write(&mut self, len: usize) {
        let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
        self.direct_storage_write_bytes = self.direct_storage_write_bytes.max(len_u64);
    }

    /// Returns `(guest_va, size)` of the `index`-th `B` (receive map-alias) descriptor.
    #[must_use]
    pub fn buffer_b_descriptor(&self, index: usize) -> Option<(GuestVAddr, usize)> {
        let desc = self.buffers_b_descs.get(index)?;
        let size = usize::try_from(desc.size).unwrap_or(usize::MAX);
        Some((GuestVAddr::new(desc.address), size))
    }

    /// Returns `(guest_va, size)` of the `index`-th `A` (send map-alias) descriptor.
    #[must_use]
    pub fn buffer_a_descriptor(&self, index: usize) -> Option<(GuestVAddr, usize)> {
        let desc = self.buffers_a_descs.get(index)?;
        let size = usize::try_from(desc.size).unwrap_or(usize::MAX);
        Some((GuestVAddr::new(desc.address), size))
    }

    /// Returns `(guest_va, size)` if the `index`-th `A` descriptor was deferred in Step 1 because
    /// it exceeded the eager pre-copy cap.
    #[must_use]
    pub fn deferred_buffer_a(&self, index: usize) -> Option<(GuestVAddr, usize)> {
        self.deferred_buffers_a
            .iter()
            .find(|&&(i, _, _)| i == index)
            .map(|&(_, va, len)| (va, len))
    }

    /// Signals a [`KEvent`](crate::kernel_objects::KEvent) kernel object by internal handle.
    pub fn signal_event(&mut self, obj_h: KernelObjectHandle) -> Result<(), ResultCode> {
        self.kernel.signal_event_object(obj_h)
    }

    /// Clears the signaled state of a [`KEvent`](crate::kernel_objects::KEvent) kernel object.
    pub fn clear_event(&mut self, obj_h: KernelObjectHandle) -> Result<(), ResultCode> {
        self.kernel.clear_event_object(obj_h)
    }

    /// Records a declared `StubOkCommand` gap in [`ServiceGapReport`].
    pub fn record_stub_ok(&mut self, interface: &'static str, cmd_id: u32) {
        self.gap_recorded_this_call = true;
        let _ = self.gaps.record(
            ServiceGapKey {
                service_name: self.current_service_name.to_owned(),
                cmd_id,
                gap_kind: ServiceGapKind::StubOkCommand,
            },
            Some(interface),
            None,
        );
    }

    /// Records an `UnimplementedCommand` gap with a captured [`IpcWireSummary`].
    pub fn record_unimplemented(
        &mut self,
        interface: &'static str,
        cmd_id: u32,
        req: &IpcRequest<'_>,
    ) {
        self.gap_recorded_this_call = true;
        let summary = capture_wire_summary(req);
        let _ = self.gaps.record(
            ServiceGapKey {
                service_name: self.current_service_name.to_owned(),
                cmd_id,
                gap_kind: ServiceGapKind::UnimplementedCommand,
            },
            Some(interface),
            Some(summary),
        );
    }

    /// Records an [`ServiceGapKind::UnknownNvdrvIoctl`] gap for `device_path` and `raw_ioctl`
    /// while preserving `gap_recorded_this_call = true` so `dispatch_service_call` does not clear
    /// the causal pointer when the outer CMIF reply returns `ResultCode::SUCCESS`.
    /// Records one `nvdrv` device or ioctl outcome for session crash diagnostics.
    pub fn record_nvdrv_event(&mut self, event: NvdrvCallEvent) {
        self.nvdrv_event = Some(event);
    }

    pub fn record_unknown_nvdrv_ioctl(
        &mut self,
        device_path: &str,
        raw_ioctl: u32,
        req: &IpcRequest<'_>,
    ) {
        self.gap_recorded_this_call = true;
        let summary = capture_wire_summary(req);
        let _ = self.gaps.record(
            ServiceGapKey {
                service_name: format!("{}:{device_path}", self.current_service_name),
                cmd_id: raw_ioctl,
                gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
            },
            None,
            Some(summary),
        );
    }

    /// Records an unimplemented `IHOSBinderDriver` parcel transaction code while preserving
    /// `gap_recorded_this_call = true` across CMIF `ResultCode::SUCCESS` responses.
    pub fn record_binder_unimplemented(&mut self, code: u32, req: &IpcRequest<'_>) {
        self.gap_recorded_this_call = true;
        let summary = capture_wire_summary(req);
        let _ = self.gaps.record(
            ServiceGapKey {
                service_name: format!("{}:binder", self.current_service_name),
                cmd_id: code,
                gap_kind: ServiceGapKind::UnimplementedCommand,
            },
            None,
            Some(summary),
        );
    }

    /// Returns the guest generic timer frequency (`CNTFRQ_EL0`).
    #[must_use]
    pub const fn cntfrq_hz(&self) -> u32 {
        self.kernel.platform().cntfrq_hz
    }

    /// Delivers the reply of the current request only at guest tick `tick`.
    pub const fn delay_reply_until(&mut self, tick: u64) {
        self.kernel.delay_reply_until(tick);
    }

    /// Delivers the reply of the current request only once the program is done with `frame`.
    pub(crate) fn delay_reply_until_shown(&mut self, frame: u64, shown: FramesShown) {
        self.kernel.delay_reply_until_shown(frame, shown);
    }

    /// Returns the monotonic guest system tick (`CNTPCT_EL0`).
    #[must_use]
    pub const fn system_tick(&self) -> u64 {
        self.kernel.system_tick()
    }

    /// Returns the current guest process identifier (`ProcessId`).
    #[must_use]
    pub const fn process_id(&self) -> u64 {
        self.kernel.process_id()
    }

    /// Returns the configured guest program identifier (`TitleId`).
    #[must_use]
    pub const fn program_id(&self) -> TitleId {
        self.kernel.program_id()
    }

    /// Resolves the `index`-th CMIF input object (`domain_in_objects[index]` in domain sessions or
    /// `move_handles[index]` in plain sessions) to its [`ServiceHandler::as_any`] view.
    #[must_use]
    pub fn resolve_input_object_any(&self, req: &IpcRequest<'_>, index: usize) -> Option<&dyn Any> {
        let lookup = self.input_lookup.as_ref()?;
        let target_hid = if let Some(did) = lookup.domain_id {
            let dom_obj = DomainObjectId::new(*req.domain_in_objects.get(index)?)?;
            lookup.domains.get(did).ok()?.table.get(dom_obj)?
        } else {
            let move_raw = *req.move_handles.get(index)?;
            let ResolvedHandle::Object(obj_h) =
                self.kernel.handle_table().resolve(move_raw).ok()?
            else {
                return None;
            };
            let SessionMode::Plain(hid) = *lookup.sessions.get(&obj_h)? else {
                return None;
            };
            hid
        };
        lookup
            .handlers
            .get(target_hid)
            .ok()?
            .handler
            .as_deref()?
            .as_any()
    }

    /// Returns the immutable [`PlatformFacts`] for this emulator session.
    #[must_use]
    pub const fn platform(&self) -> PlatformFacts {
        self.kernel.platform()
    }

    /// Returns mutable access to the virtual SD card filesystem (`MemorySdFs` or `HostSdFs`).
    pub fn sd_fs(&mut self) -> &mut dyn VirtualSdFs {
        self.sd_fs
    }

    /// Returns the guest physical address backing HID shared memory, if configured.
    #[must_use]
    pub const fn hid_shared_memory_paddr(&self) -> Option<GuestPAddr> {
        self.hid_shared_memory_paddr
    }

    /// Returns the guest physical address backing Time shared memory, if configured.
    #[must_use]
    pub const fn time_shared_memory_paddr(&self) -> Option<GuestPAddr> {
        self.time_shared_memory_paddr
    }

    pub(crate) fn record_missing_service(&mut self, service_name: &str) {
        self.gap_recorded_this_call = true;
        let _ = self.gaps.record_missing_service(service_name);
    }

    pub(crate) fn create_registered_service(&self, name: &str) -> Option<Box<dyn ServiceHandler>> {
        self.registry.create(name)
    }

    pub(crate) fn register_dynamic_service(
        &mut self,
        name: String,
        is_light: bool,
        max_sessions: u32,
    ) -> Result<(), ResultCode> {
        self.registry.register_dynamic(name, is_light, max_sessions)
    }

    pub(crate) fn unregister_service(&mut self, name: &str) -> Result<(), ResultCode> {
        self.registry.unregister(name)
    }
}

fn capture_wire_summary(req: &IpcRequest<'_>) -> IpcWireSummary {
    IpcWireSummary::capture(
        req.is_tipc,
        req.raw_in,
        req.buffers_x.len(),
        req.buffers_a.len(),
        req.buffer_b_lens.len(),
        0,
        req.buffer_c_lens.len(),
        req.copy_handles.len(),
        req.move_handles.len(),
    )
}

/// Pre-copied guest IPC input frame (`0x100` B stack-backed for `0x21`, heap-backed for `0x22`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "Fixed([u8; 256]) intentionally avoids heap allocation on the standard 0x21 TLS IPC path"
)]
pub enum IpcTlsIn {
    /// Standard `0x100`-byte TLS IPC frame (zero heap allocation).
    Fixed([u8; IPC_BUFFER_SIZE]),
    /// Variable-length user IPC buffer (`svcSendSyncRequestWithUserBuffer`).
    Heap(Vec<u8>),
}

impl IpcTlsIn {
    /// Returns the pre-copied input bytes as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Fixed(buf) => buf.as_slice(),
            Self::Heap(buf) => buf.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Fixed(buf) => buf.as_mut_slice(),
            Self::Heap(buf) => buf.as_mut_slice(),
        }
    }
}

impl core::ops::Deref for IpcTlsIn {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Output of Step 1 ([`IpcRouter::step1_precopy`]) executed outside `KernelLock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecopiedIpcRequest {
    /// Raw guest IPC wire frame snapshot (`0x100` bytes for TLS, `buffer_size.min(MAX_HIPC_WIRE_FRAME_BYTES)`
    /// for user buffer).
    pub tls_in: IpcTlsIn,
    /// Full guest-declared IPC message buffer capacity (`0x100` for TLS `0x21`, `message_buffer_size`
    /// for `0x22`). Used in Step 3 to verify `reply.len() <= user_buffer_size`.
    pub user_buffer_size: usize,
    /// Preparsed command header, handle descriptor, and `X`/`A`/`B`/`C` descriptors.
    pub descriptors: PreparsedDescriptors,
    /// Pre-copied `X` input buffers.
    pub buffers_x: Vec<Vec<u8>>,
    /// Pre-copied `A` input buffers (empty placeholder `Vec::new()` for any deferred slot).
    pub buffers_a: Vec<Vec<u8>>,
    /// Oversized `A` descriptors `(descriptor_index, guest_va, len)` deferred without Step 1
    /// allocation. Rejected fail-closed in Step 2 unless the target handler opts in via
    /// [`ServiceHandler::accepts_deferred_buffer_a`].
    pub deferred_buffers_a: Vec<(usize, GuestVAddr, usize)>,
}

/// Output of Step 2 ([`IpcRouter::step2_dispatch`]) executed purely under `KernelLock`.
///
/// Consumed by Step 3 ([`IpcRouter::step3_writeback_or_rollback`]) outside `KernelLock`.
#[derive(Debug, Clone)]
pub struct PreparedIpcWriteback {
    /// Response frame to write back (`None` for bodyless `Close`/`TipcClose` or kernel errors).
    pub tls_out: Option<Vec<u8>>,
    /// Maximum reply byte length accepted by the guest's IPC message buffer (`0x100` for TLS or
    /// `message_buffer_size` for `SVC #0x22`).
    pub max_reply_bytes: usize,
    /// Guest `B` output buffer writes `(addr, bytes)`.
    pub out_buffers_b: Vec<(GuestVAddr, Vec<u8>)>,
    /// Guest `C` output buffer writes `(addr, bytes)`.
    pub out_buffers_c: Vec<(GuestVAddr, Vec<u8>)>,
    /// Guest handles inserted during Step 2, rolled back if any Step 3 write fails.
    pub created_guest_handles: Vec<GuestHandle>,
    /// Domain objects allocated during Step 2, rolled back if any Step 3 write fails.
    pub created_domain_objects: Vec<(KernelObjectHandle, DomainObjectId)>,
    /// Domain conversion `(session, original_handler, created_domain)` performed during Step 2
    /// (`Control 0`), reverted if any Step 3 write fails without releasing the original handler.
    pub converted_domain: Option<(KernelObjectHandle, HandlerId, DomainId)>,
    /// Deferred `time` shared-memory physical write + [`SessionClock`] commit executed in Step 3.
    pub pending_time_commit: Option<PendingTimeClockCommit>,
    pub(crate) pending_video: Option<PendingVideo>,
    pub(crate) pending_ro: Option<PendingRoOp>,
    /// Deferred `/dev/nvhost-gpu` `SubmitGpfifo` executed in Step 3 outside `KernelLock` and
    /// `Mutex<NvDrvState>`.
    pub pending_gpu_submit: Option<PendingGpuSubmit>,
    /// Deferred `/dev/nvhost-nvdec` / `/dev/nvhost-vic` Host1x submit executed in Step 3 outside
    /// `KernelLock`.
    pub pending_multimedia_submit: Option<PendingMultimediaSubmit>,
    /// Deferred transfer-memory reads executed in Step 3 outside `KernelLock`.
    pub pending_tmem_reads: Vec<PendingTmemRead>,
    /// Deferred `audout:u` PCM buffer reads executed in Step 3 outside `KernelLock`.
    pub pending_audio_out_pcm: Vec<PendingAudioOutPcm>,
    /// Deferred `audren:u` DSP update + render executed in Step 3 outside `KernelLock`.
    pub pending_audren_update: Option<PendingAudrenUpdate>,
    /// Deferred chunked `fsp-srv` storage/file read streamed into guest `B[0]` in Step 3.
    pub pending_storage_read: Option<PendingStorageRead>,
    /// Deferred chunked `fsp-srv` file write streamed from guest `A[0]` in Step 3.
    pub pending_storage_write: Option<PendingStorageWrite>,
    /// Typed session-level stop request raised during Step 2.
    pub pending_stop_request: Option<SessionStopRequest>,
    /// SVC return code placed in `W0` upon completion of `svcSendSyncRequest`.
    pub svc_result: ResultCode,
}

impl PreparedIpcWriteback {
    const fn error_only(svc_result: ResultCode) -> Self {
        Self {
            tls_out: None,
            max_reply_bytes: IPC_BUFFER_SIZE,
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            created_guest_handles: Vec::new(),
            created_domain_objects: Vec::new(),
            converted_domain: None,
            pending_time_commit: None,
            pending_video: None,
            pending_ro: None,
            pending_gpu_submit: None,
            pending_multimedia_submit: None,
            pending_tmem_reads: Vec::new(),
            pending_audio_out_pcm: Vec::new(),
            pending_audren_update: None,
            pending_storage_read: None,
            pending_storage_write: None,
            pending_stop_request: None,
            svc_result,
        }
    }

    /// Returns `true` when all deferred Step 3 work in this writeback is self-contained (`Arc` /
    /// owned data + thread-safe guest memory) and can execute outside the global multi-core kernel
    /// lock (`docs/architecture.md` §5.2).
    #[must_use]
    pub fn can_execute_unlocked(&self) -> bool {
        self.tls_out.is_some()
            && self.pending_video.is_none()
            && self.pending_ro.is_none()
            && self.pending_time_commit.is_none()
            && self.pending_tmem_reads.is_empty()
            && self.pending_audio_out_pcm.is_empty()
            && self
                .pending_storage_read
                .as_ref()
                .is_none_or(|r| !matches!(r.source, StorageReadSource::SdFile { .. }))
            && self
                .pending_storage_write
                .as_ref()
                .is_none_or(|w| !matches!(w.target, StorageWriteTarget::SdFile { .. }))
    }
}

/// Output of lock-free Step 1 [`precopy_ipc_unlocked`] prior to acquiring `KernelLock`.
#[derive(Debug)]
pub struct UnlockedPrecopyOk {
    /// Pre-copied request frame and `X`/`A` buffers.
    pub precopied: PrecopiedIpcRequest,
    /// Wire-parser counters to merge into [`IpcRouter`] under `KernelLock`.
    pub wire_counters: WireCounters,
    /// Number of host buffer allocations performed during Step 1.
    pub buffer_allocs: u64,
}

/// Failure output of lock-free Step 1 [`precopy_ipc_unlocked`].
#[derive(Debug, Clone, Copy)]
pub struct UnlockedPrecopyErr {
    /// Resulting HOS error code if the target session handle is valid.
    pub rc: ResultCode,
    /// Wire-parser counters to merge into [`IpcRouter`] under `KernelLock`.
    pub wire_counters: WireCounters,
    /// Number of host buffer allocations performed before failing.
    pub buffer_allocs: u64,
    /// Whether `buffer_copy_limit_rejections` should be incremented.
    pub copy_limit_rejected: bool,
}

/// Result of lock-free Step 3 [`execute_step3_unlocked`] committed under `KernelLock`.
#[derive(Debug, Clone, Copy)]
pub enum UnlockedStep3Outcome {
    /// No reply frame (`tls_out == None`); return `rc` immediately.
    EarlyReturn(ResultCode),
    /// Guest RAM write or deferred operation failed; roll back Step 2 kernel mutations.
    Rollback {
        /// Error code to return in `W0`.
        rc: ResultCode,
        /// Bytes streamed before failure, if any.
        storage_read_bytes: Option<u64>,
        /// Bytes written before failure, if any.
        storage_write_bytes: Option<u64>,
        /// Whether a partial guest write fault occurred during streaming storage read.
        partial_write_fault: bool,
    },
    /// Reply and output buffers were written to guest memory cleanly.
    Committed {
        /// Bytes streamed by `pending_storage_read`, if any.
        storage_read_bytes: Option<u64>,
        /// Bytes streamed by `pending_storage_write`, if any.
        storage_write_bytes: Option<u64>,
    },
}

fn check_copy_budget_unlocked(desc_len: usize, running_total: usize) -> Result<usize, ResultCode> {
    if desc_len > MAX_BUFFER_COPY_BYTES_PER_DESC {
        return Err(ResultCode::KERNEL_OUT_OF_MEMORY);
    }
    let next = running_total
        .checked_add(desc_len)
        .ok_or(ResultCode::KERNEL_OUT_OF_MEMORY)?;
    if next > MAX_BUFFER_COPY_BYTES_TOTAL {
        return Err(ResultCode::KERNEL_OUT_OF_MEMORY);
    }
    Ok(next)
}

/// Lock-free Step 1 IPC precopy (`IpcRouter::step1_precopy_with_buffer_size`) usable outside the
/// global multi-core kernel lock with a per-core SPSC [`GuestMemoryAccess`] view.
pub fn precopy_ipc_unlocked(
    msg_va: GuestVAddr,
    buffer_size: usize,
    hle_mem: &mut dyn GuestMemoryAccess,
    address_limit: u64,
) -> Result<UnlockedPrecopyOk, UnlockedPrecopyErr> {
    let mut wire_counters = WireCounters::default();
    let mut buffer_allocs = 0_u64;
    if buffer_size == usize::MAX {
        return Err(UnlockedPrecopyErr {
            rc: ResultCode::KERNEL_OUT_OF_MEMORY,
            wire_counters,
            buffer_allocs,
            copy_limit_rejected: true,
        });
    }
    if buffer_size < 8 {
        return Err(UnlockedPrecopyErr {
            rc: ResultCode::HIPC_INVALID_MESSAGE,
            wire_counters,
            buffer_allocs,
            copy_limit_rejected: false,
        });
    }
    let frame_read_len = buffer_size.min(MAX_HIPC_WIRE_FRAME_BYTES);
    let mut tls_in = if frame_read_len == IPC_BUFFER_SIZE {
        IpcTlsIn::Fixed([0u8; IPC_BUFFER_SIZE])
    } else {
        IpcTlsIn::Heap(vec![0u8; frame_read_len])
    };
    if hle_mem.read_bytes(msg_va, tls_in.as_mut_slice()).is_err() {
        return Err(UnlockedPrecopyErr {
            rc: ResultCode::KERNEL_INVALID_ADDRESS,
            wire_counters,
            buffer_allocs,
            copy_limit_rejected: false,
        });
    }

    let descriptors =
        match wire::preparse_descriptors_slice(&tls_in, address_limit, &mut wire_counters) {
            Ok(d) => d,
            Err(err) => {
                return Err(UnlockedPrecopyErr {
                    rc: err.to_result_code(),
                    wire_counters,
                    buffer_allocs,
                    copy_limit_rejected: false,
                });
            }
        };

    if descriptors.header.command_type.is_close() {
        return Ok(UnlockedPrecopyOk {
            precopied: PrecopiedIpcRequest {
                tls_in,
                user_buffer_size: buffer_size,
                descriptors,
                buffers_x: Vec::new(),
                buffers_a: Vec::new(),
                deferred_buffers_a: Vec::new(),
            },
            wire_counters,
            buffer_allocs,
        });
    }

    let mut total_bytes = 0usize;
    for desc_x in &descriptors.buffers_x {
        let sz = usize::from(desc_x.size);
        match check_copy_budget_unlocked(sz, total_bytes) {
            Ok(next) => total_bytes = next,
            Err(rc) => {
                return Err(UnlockedPrecopyErr {
                    rc,
                    wire_counters,
                    buffer_allocs,
                    copy_limit_rejected: true,
                });
            }
        }
    }

    let mut a_fits_eager = true;
    let mut planned_a_sizes: Vec<usize> = Vec::with_capacity(descriptors.buffers_a.len());
    for desc_a in &descriptors.buffers_a {
        let fits = usize::try_from(desc_a.size).ok().and_then(|sz| {
            if sz > MAX_BUFFER_COPY_BYTES_PER_DESC {
                return None;
            }
            let next = total_bytes.checked_add(sz)?;
            if next > MAX_BUFFER_COPY_BYTES_TOTAL {
                return None;
            }
            Some((sz, next))
        });
        if let Some((sz, next)) = fits {
            total_bytes = next;
            planned_a_sizes.push(sz);
        } else {
            a_fits_eager = false;
            break;
        }
    }

    let mut buffers_x = Vec::with_capacity(descriptors.buffers_x.len());
    for desc_x in &descriptors.buffers_x {
        let sz = usize::from(desc_x.size);
        if sz == 0 {
            buffers_x.push(Vec::new());
        } else {
            buffer_allocs = buffer_allocs.saturating_add(1);
            let mut data = vec![0u8; sz];
            if hle_mem
                .read_bytes(GuestVAddr::new(desc_x.address), &mut data)
                .is_err()
            {
                return Err(UnlockedPrecopyErr {
                    rc: ResultCode::KERNEL_INVALID_ADDRESS,
                    wire_counters,
                    buffer_allocs,
                    copy_limit_rejected: false,
                });
            }
            buffers_x.push(data);
        }
    }

    let mut buffers_a = Vec::with_capacity(descriptors.buffers_a.len());
    let mut deferred_buffers_a: Vec<(usize, GuestVAddr, usize)> = Vec::new();
    if a_fits_eager {
        for (desc_a, sz) in descriptors.buffers_a.iter().zip(planned_a_sizes) {
            if sz == 0 {
                buffers_a.push(Vec::new());
            } else {
                buffer_allocs = buffer_allocs.saturating_add(1);
                let mut data = vec![0u8; sz];
                if hle_mem
                    .read_bytes(GuestVAddr::new(desc_a.address), &mut data)
                    .is_err()
                {
                    return Err(UnlockedPrecopyErr {
                        rc: ResultCode::KERNEL_INVALID_ADDRESS,
                        wire_counters,
                        buffer_allocs,
                        copy_limit_rejected: false,
                    });
                }
                buffers_a.push(data);
            }
        }
    } else {
        for (idx, desc_a) in descriptors.buffers_a.iter().enumerate() {
            let len = usize::try_from(desc_a.size).unwrap_or(usize::MAX);
            buffers_a.push(Vec::new());
            deferred_buffers_a.push((idx, GuestVAddr::new(desc_a.address), len));
        }
    }

    Ok(UnlockedPrecopyOk {
        precopied: PrecopiedIpcRequest {
            tls_in,
            user_buffer_size: buffer_size,
            descriptors,
            buffers_x,
            buffers_a,
            deferred_buffers_a,
        },
        wire_counters,
        buffer_allocs,
    })
}

/// Executes self-contained Step 3 operations (GPU/multimedia submit, `audren` DSP render,
/// `VirtualStorage`/`MountedFile` streaming I/O, and guest `B`/`C`/TLS reply writes) completely
/// outside the global multi-core kernel lock. Caller must have checked
/// [`PreparedIpcWriteback::can_execute_unlocked`].
#[expect(
    clippy::too_many_lines,
    reason = "mirrors step3_writeback_or_rollback_inner in exact execution order"
)]
pub fn execute_step3_unlocked(
    tls_va: GuestVAddr,
    writeback: &mut PreparedIpcWriteback,
    hle_mem: &mut dyn GuestMemoryAccess,
) -> UnlockedStep3Outcome {
    let Some(mut tls_out) = writeback.tls_out.take() else {
        return UnlockedStep3Outcome::EarlyReturn(writeback.svc_result);
    };

    let mut patched_out_b: Option<Vec<u8>> = None;
    let mut patched_out_c: Option<Vec<u8>> = None;
    if let Some(submit) = &writeback.pending_gpu_submit {
        match IpcRouter::execute_pending_gpu_submit(
            submit,
            writeback,
            tls_out.len().max(IPC_BUFFER_SIZE),
        ) {
            Ok(gpu_wb) => {
                tls_out = gpu_wb.tls_out;
                patched_out_b = gpu_wb.out_b;
                patched_out_c = gpu_wb.out_c;
            }
            Err(rc) => {
                return UnlockedStep3Outcome::Rollback {
                    rc,
                    storage_read_bytes: None,
                    storage_write_bytes: None,
                    partial_write_fault: false,
                };
            }
        }
    }
    if let Some(mm_submit) = &writeback.pending_multimedia_submit {
        match IpcRouter::execute_pending_multimedia_submit(
            mm_submit,
            writeback,
            hle_mem,
            tls_out.len().max(IPC_BUFFER_SIZE),
        ) {
            Ok(mm_wb) => {
                tls_out = mm_wb.tls_out;
                patched_out_b = mm_wb.out_b;
                patched_out_c = mm_wb.out_c;
            }
            Err(rc) => {
                return UnlockedStep3Outcome::Rollback {
                    rc,
                    storage_read_bytes: None,
                    storage_write_bytes: None,
                    partial_write_fault: false,
                };
            }
        }
    }
    if let Some(audren) = &writeback.pending_audren_update
        && let Ok(mut core) = audren.core.lock()
    {
        let rendered_out = core.update_and_render_frames(
            &audren.in_buf,
            audren.out_cap,
            audren.active,
            audren.frames_to_render,
            audren.device_volumes,
            audren.master_volume,
            hle_mem,
            &audren.sink,
        );
        if audren.out_is_c {
            patched_out_c = Some(rendered_out);
        } else {
            patched_out_b = Some(rendered_out);
        }
    }

    let mut storage_read_bytes: Option<u64> = None;
    if let Some(read) = &writeback.pending_storage_read {
        let outcome = match &read.source {
            StorageReadSource::VirtualStorage(storage) => stream_virtual_storage_read(
                storage.as_ref(),
                read.offset,
                read.dst_va,
                read.len,
                hle_mem,
            ),
            StorageReadSource::MountedFile {
                mounted_fs,
                file_id,
                now_posix,
            } => {
                if let Ok(mut guard) = mounted_fs.lock() {
                    stream_sd_file_read(
                        guard.as_mut(),
                        *file_id,
                        *now_posix,
                        read.offset,
                        read.dst_va,
                        read.len,
                        hle_mem,
                    )
                } else {
                    StreamReadOutcome::FsError(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            StorageReadSource::SdFile { .. } => {
                StreamReadOutcome::FsError(ResultCode::KERNEL_INVALID_STATE)
            }
        };
        let reply_cap = writeback.max_reply_bytes.min(MAX_HIPC_WIRE_FRAME_BYTES);
        match outcome {
            StreamReadOutcome::GuestWriteFault => {
                return UnlockedStep3Outcome::Rollback {
                    rc: ResultCode::KERNEL_INVALID_ADDRESS,
                    storage_read_bytes: None,
                    storage_write_bytes: None,
                    partial_write_fault: true,
                };
            }
            StreamReadOutcome::FsError(fs_rc) => {
                match reencode_cmif_reply(fs_rc, &[], read.is_domain, reply_cap) {
                    Ok(reencoded) => tls_out = reencoded,
                    Err(rc) => {
                        return UnlockedStep3Outcome::Rollback {
                            rc,
                            storage_read_bytes: None,
                            storage_write_bytes: None,
                            partial_write_fault: false,
                        };
                    }
                }
            }
            StreamReadOutcome::Completed { bytes_read } => {
                storage_read_bytes = Some(u64::try_from(bytes_read).unwrap_or(u64::MAX));
                if read.report_bytes_read {
                    let reencoded = if let Ok(read_i64) = i64::try_from(bytes_read) {
                        reencode_cmif_reply(
                            ResultCode::SUCCESS,
                            &read_i64.to_le_bytes(),
                            read.is_domain,
                            reply_cap,
                        )
                    } else {
                        reencode_cmif_reply(
                            ResultCode::FS_INVALID_SIZE,
                            &[],
                            read.is_domain,
                            reply_cap,
                        )
                    };
                    match reencoded {
                        Ok(raw) => tls_out = raw,
                        Err(rc) => {
                            return UnlockedStep3Outcome::Rollback {
                                rc,
                                storage_read_bytes,
                                storage_write_bytes: None,
                                partial_write_fault: false,
                            };
                        }
                    }
                }
            }
        }
    }

    let mut storage_write_bytes: Option<u64> = None;
    if let Some(write) = &writeback.pending_storage_write {
        let outcome = match &write.target {
            StorageWriteTarget::MountedFile {
                mounted_fs,
                file_id,
                now_posix,
            } => {
                if let Ok(mut guard) = mounted_fs.lock() {
                    stream_sd_file_write(
                        guard.as_mut(),
                        *file_id,
                        *now_posix,
                        write.offset,
                        write.src_va,
                        write.len,
                        write.flush,
                        hle_mem,
                    )
                } else {
                    StreamWriteOutcome::FsError(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            StorageWriteTarget::SdFile { .. } => {
                StreamWriteOutcome::FsError(ResultCode::KERNEL_INVALID_STATE)
            }
        };
        let reply_cap = writeback.max_reply_bytes.min(MAX_HIPC_WIRE_FRAME_BYTES);
        match outcome {
            StreamWriteOutcome::GuestReadFault => {
                return UnlockedStep3Outcome::Rollback {
                    rc: ResultCode::KERNEL_INVALID_ADDRESS,
                    storage_read_bytes,
                    storage_write_bytes: None,
                    partial_write_fault: false,
                };
            }
            StreamWriteOutcome::FsError(fs_rc) => {
                match reencode_cmif_reply(fs_rc, &[], write.is_domain, reply_cap) {
                    Ok(reencoded) => tls_out = reencoded,
                    Err(rc) => {
                        return UnlockedStep3Outcome::Rollback {
                            rc,
                            storage_read_bytes,
                            storage_write_bytes: None,
                            partial_write_fault: false,
                        };
                    }
                }
            }
            StreamWriteOutcome::Completed { bytes_written } => {
                storage_write_bytes = Some(u64::try_from(bytes_written).unwrap_or(u64::MAX));
            }
        }
    }

    if tls_out.len() > writeback.max_reply_bytes {
        return UnlockedStep3Outcome::Rollback {
            rc: ResultCode::CMIF_INVALID_OUT_RAW_SIZE,
            storage_read_bytes,
            storage_write_bytes,
            partial_write_fault: false,
        };
    }

    let mut write_ok = true;
    let mut first_b_override = patched_out_b.as_deref().into_iter();
    for (addr, bytes) in &writeback.out_buffers_b {
        let src = first_b_override.next().unwrap_or(bytes.as_slice());
        if hle_mem
            .write_bytes(*addr, WriterId::HleService(0), src)
            .is_err()
        {
            write_ok = false;
            break;
        }
    }
    if write_ok {
        let mut recv_ptr_override = patched_out_c.as_deref().into_iter();
        for (addr, bytes) in &writeback.out_buffers_c {
            let src = recv_ptr_override.next().unwrap_or(bytes.as_slice());
            if hle_mem
                .write_bytes(*addr, WriterId::HleService(0), src)
                .is_err()
            {
                write_ok = false;
                break;
            }
        }
    }
    if write_ok
        && hle_mem
            .write_bytes(tls_va, WriterId::HleService(0), &tls_out)
            .is_err()
    {
        write_ok = false;
    }

    if !write_ok {
        return UnlockedStep3Outcome::Rollback {
            rc: ResultCode::KERNEL_INVALID_ADDRESS,
            storage_read_bytes,
            storage_write_bytes,
            partial_write_fault: false,
        };
    }

    UnlockedStep3Outcome::Committed {
        storage_read_bytes,
        storage_write_bytes,
    }
}

/// Lock-free seam between the CPU/SVC runner (`viberden-session`) and the pure IPC router.
pub trait IpcBridge {
    /// Executes a complete `svcSendSyncRequest` using the 3-step lock-free protocol.
    ///
    /// `hle_mem` MUST be bound exclusively to `WriterId::HleService(0)` — never the CPU adapter.
    fn execute_sync_request(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        tls_va: GuestVAddr,
        session: KernelObjectHandle,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) -> ResultCode;

    /// Executes a complete `svcSendSyncRequest` with an attached [`PhysicalMemoryWriter`] for
    /// privileged service-owned shared memory updates (e.g. `time` shared memory) in Step 3.
    fn execute_sync_request_with_phys(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        tls_va: GuestVAddr,
        session: KernelObjectHandle,
        hle_mem: &mut dyn GuestMemoryAccess,
        _phys_writer: &mut dyn PhysicalMemoryWriter,
    ) -> ResultCode {
        self.execute_sync_request(kernel, caller, tls_va, session, hle_mem)
    }

    /// Executes `svcSendSyncRequestWithUserBuffer` over `[message_buffer, message_buffer + buffer_size)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors execute_sync_request_with_phys plus explicit user buffer byte size"
    )]
    fn execute_sync_request_with_user_buffer(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        message_buffer: GuestVAddr,
        _buffer_size: ByteLen,
        session: KernelObjectHandle,
        hle_mem: &mut dyn GuestMemoryAccess,
        phys_writer: &mut dyn PhysicalMemoryWriter,
    ) -> ResultCode {
        self.execute_sync_request_with_phys(
            kernel,
            caller,
            message_buffer,
            session,
            hle_mem,
            phys_writer,
        )
    }

    /// Returns `true` when this bridge supports lock-free Step 1 / Step 3 execution outside the
    /// global multi-core kernel lock.
    fn supports_unlocked_step1_and_3(&self) -> bool {
        false
    }

    /// Records counters from a failed lock-free Step 1 [`precopy_ipc_unlocked`] once the session
    /// handle has been validated under `KernelLock`.
    fn record_unlocked_precopy_err(&mut self, _err: UnlockedPrecopyErr) {}

    /// Runs Step 2 dispatch under `KernelLock` for a request pre-copied by
    /// [`precopy_ipc_unlocked`], returning the prepared Step 3 writeback.
    fn dispatch_precopied_sync_request(
        &mut self,
        _kernel: &mut KernelState,
        _caller: KernelObjectHandle,
        _session: KernelObjectHandle,
        _precopy: &UnlockedPrecopyOk,
    ) -> Option<PreparedIpcWriteback> {
        None
    }

    /// Commits or rolls back the result of [`execute_step3_unlocked`] under `KernelLock`.
    fn finish_unlocked_sync_request(
        &mut self,
        _kernel: &mut KernelState,
        _hle_mem: &mut dyn GuestMemoryAccess,
        _writeback: &PreparedIpcWriteback,
        _outcome: UnlockedStep3Outcome,
    ) -> ResultCode {
        ResultCode::KERNEL_INVALID_STATE
    }

    /// Runs Step 3 under `KernelLock` for writebacks where `!can_execute_unlocked()`.
    fn finish_locked_sync_request(
        &mut self,
        _kernel: &mut KernelState,
        _tls_va: GuestVAddr,
        _hle_mem: &mut dyn GuestMemoryAccess,
        _phys_writer: &mut dyn PhysicalMemoryWriter,
        _writeback: PreparedIpcWriteback,
    ) -> ResultCode {
        ResultCode::KERNEL_INVALID_STATE
    }

    /// Attaches a newly connected named-port `KClientSession` (`SvcEffect::SessionConnected`).
    ///
    /// Fails closed with `KERNEL_NOT_FOUND` (recording a missing-service gap) if no handler is
    /// registered for `port_name`, or `KERNEL_OUT_OF_RESOURCE` if the handler arena is full.
    fn attach_port_session(
        &mut self,
        session: KernelObjectHandle,
        port_name: &str,
    ) -> Result<(), ResultCode>;

    /// Reclaims a closed `KClientSession` (`SvcEffect::SessionClosed`), decrementing refcounts
    /// and invoking `on_close` once if zero. Idempotent if already reclaimed by `Close`/`TipcClose`.
    fn reclaim_session(&mut self, kernel: &mut KernelState, session: KernelObjectHandle);

    /// Shared access to the owned [`ServiceGapReport`].
    fn gaps(&self) -> &ServiceGapReport;

    /// Mutable access to the owned [`ServiceGapReport`].
    fn gaps_mut(&mut self) -> &mut ServiceGapReport;

    /// Returns a live snapshot of headless `vi` / `nvdrv` diagnostic counters.
    fn gpu_counters(&self) -> HeadlessGpuCounters;

    /// Returns a live snapshot of defensive IPC buffer and streaming diagnostic counters.
    fn ipc_diag_stats(&self) -> IpcDiagStats {
        IpcDiagStats::default()
    }

    /// Per-command service call counters, or `None` when the bridge does not track them.
    fn call_stats(&self) -> Option<&ServiceCallStats> {
        None
    }

    /// Returns the next guest system tick at which a periodic service event (e.g. `VSync`) should
    /// fire, or `None` if no periodic events are armed.
    fn next_periodic_event_tick(&self, _now_tick: u64) -> Option<u64> {
        None
    }

    /// Returns the next guest system tick for a periodic event (e.g. `VSync` or an already-fenced
    /// display buffer release) that currently has a blocked guest thread waiting on its `KEvent`.
    fn next_waited_periodic_event_tick(
        &self,
        _now_tick: u64,
        _kernel: &KernelState,
    ) -> Option<u64> {
        None
    }

    /// Advances any periodic service events due at or before `now_tick` (e.g. signaling `VSync`
    /// `KEvent`s in `kernel`).
    fn advance_periodic_events(&mut self, _now_tick: u64, _kernel: &mut KernelState) {}

    /// Returns `true` when at least one async GPU submit is queued or executing on the puller.
    fn has_async_gpu_in_flight(&self) -> bool {
        false
    }

    /// Returns `true` when an async GPU submit is in flight and at least one `nvhost-ctrl`
    /// syncpoint `KEvent` wait is armed.
    fn has_pending_async_gpu_wait(&self) -> bool {
        false
    }

    /// Polls any newly completed async GPU puller syncpoint updates without blocking.
    fn poll_async_gpu_progress(
        &mut self,
        _now_tick: u64,
        _kernel: &mut KernelState,
        _hle_mem: &mut dyn GuestMemoryAccess,
    ) {
    }

    /// Registers (or clears) a coordinator [`std::sync::Condvar`] woken immediately when async
    /// GPU puller or `PresentQueue` completions advance the syncpoint notification generation.
    fn set_async_gpu_wake_condvar(&mut self, _cv: Option<Arc<std::sync::Condvar>>) {}

    /// Returns `true` when async GPU/present completions arrived since the last poll.
    fn has_unpolled_async_gpu_progress(&self) -> bool {
        false
    }

    /// Waits briefly for an in-flight async GPU puller submit when all guest threads are blocked.
    /// Returns `false` when no async GPU submit is in flight so the caller can declare deadlock.
    fn wait_for_async_gpu_progress(
        &mut self,
        _now_tick: u64,
        _kernel: &mut KernelState,
        _hle_mem: &mut dyn GuestMemoryAccess,
        _timeout: std::time::Duration,
    ) -> bool {
        false
    }

    /// Prepares an unlocked wait handle for an in-flight async GPU submit so multi-core idle
    /// loops can drop the global kernel mutex before blocking on the syncpoint condvar.
    fn prepare_unlocked_async_gpu_wait(
        &mut self,
        _now_tick: u64,
        _kernel: &mut KernelState,
        _hle_mem: &mut dyn GuestMemoryAccess,
    ) -> AsyncGpuWaitPrep {
        AsyncGpuWaitPrep::Unsupported
    }

    /// Polls syncpoint waiters and periodic events after returning from [`AsyncGpuWaitHandle::wait`].
    fn finish_unlocked_async_gpu_wait(
        &mut self,
        _now_tick: u64,
        _kernel: &mut KernelState,
        _hle_mem: &mut dyn GuestMemoryAccess,
    ) {
    }

    /// Has the services stop what they do beside the calls of the guest, or go on with it.
    fn stand_still(&self, _still: bool) {}

    /// Writes the services into a save state.
    fn save_state(&self, _w: &mut StateWriter) -> Result<(), StateError> {
        Err(StateError::Unsupported("these services".to_owned()))
    }

    /// Replaces the services by those of a save state.
    fn restore_state(&mut self, _r: &mut StateReader<'_>) -> Result<(), StateError> {
        Err(StateError::Unsupported("these services".to_owned()))
    }

    /// Takes any pending [`SessionStopRequest`] raised during IPC dispatch.
    fn take_stop_request(&mut self) -> Option<SessionStopRequest> {
        None
    }
}

struct RefCountedHandler {
    refcount: u32,
    handler: Option<Box<dyn ServiceHandler>>,
}

impl fmt::Debug for RefCountedHandler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RefCountedHandler")
            .field("refcount", &self.refcount)
            .field(
                "interface",
                &self
                    .handler
                    .as_deref()
                    .map_or("<in-dispatch>", ServiceHandler::interface_name),
            )
            .finish()
    }
}

#[derive(Debug, viberden_state::SaveState)]
struct RefCountedDomain {
    refcount: u32,
    table: DomainTable,
}

/// Pure Layer 1 HOS IPC router owning refcounted handler/domain arenas, [`ServiceRegistry`],
/// [`ServiceGapReport`], and [`VirtualSdFs`].
pub struct IpcRouter {
    handlers: SlotMap<HandlerDomain, RefCountedHandler>,
    domains: SlotMap<IpcDomainDomain, RefCountedDomain>,
    sessions: BTreeMap<KernelObjectHandle, SessionMode>,
    registry: ServiceRegistry,
    gaps: ServiceGapReport,
    call_stats: ServiceCallStats,
    wire_counters: WireCounters,
    sd_fs: Box<dyn VirtualSdFs>,
    /// What the services share, for the save state.
    services: Option<ServiceSet>,
    hid_shared_memory_paddr: Option<GuestPAddr>,
    time_shared_memory_paddr: Option<GuestPAddr>,
    vi_state: Option<Arc<Mutex<ViState>>>,
    applet_state: Option<(Arc<AtomicBool>, Arc<Mutex<AppletState>>)>,
    audio_state: Option<Arc<Mutex<AudioState>>>,
    nvdrv_state: Option<Arc<Mutex<NvDrvState>>>,
    nvdrv_syncpoint_notify: Option<Arc<crate::services::nvdrv::SyncpointNotify>>,
    last_polled_syncpoint_gen: u64,
    video_waits: Vec<VideoWait>,
    ipc_buffer_allocs: u64,
    ipc_diag: IpcDiagStats,
    pending_stop_request: Option<SessionStopRequest>,
    storage_bytes_per_sec: Option<NonZeroU64>,
    /// Guest tick when the storage finishes the reads already asked for.
    storage_free_tick: u64,
}

impl fmt::Debug for IpcRouter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IpcRouter")
            .field("live_handlers", &self.handlers.len())
            .field("live_domains", &self.domains.len())
            .field("live_sessions", &self.sessions.len())
            .field("registry", &self.registry)
            .field("wire_counters", &self.wire_counters)
            .field("ipc_buffer_allocs", &self.ipc_buffer_allocs)
            .field("ipc_diag", &self.ipc_diag)
            .finish_non_exhaustive()
    }
}

impl IpcRouter {
    /// Creates an [`IpcRouter`] with an empty [`ServiceRegistry`] and in-memory [`MemorySdFs`].
    pub fn new() -> Result<Self, ResultCode> {
        Self::with_registry_and_sd(ServiceRegistry::new(), Box::new(MemorySdFs::new()))
    }

    /// Creates an [`IpcRouter`] with a caller-supplied [`ServiceRegistry`] and [`VirtualSdFs`].
    pub fn with_registry_and_sd(
        registry: ServiceRegistry,
        sd_fs: Box<dyn VirtualSdFs>,
    ) -> Result<Self, ResultCode> {
        let handlers =
            SlotMap::with_max_slots(MAX_IPC_HANDLERS).ok_or(ResultCode::KERNEL_INVALID_ARGUMENT)?;
        let domains =
            SlotMap::with_max_slots(MAX_IPC_DOMAINS).ok_or(ResultCode::KERNEL_INVALID_ARGUMENT)?;
        Ok(Self {
            handlers,
            domains,
            sessions: BTreeMap::new(),
            registry,
            gaps: ServiceGapReport::new(),
            call_stats: ServiceCallStats::default(),
            wire_counters: WireCounters::default(),
            sd_fs,
            services: None,
            hid_shared_memory_paddr: None,
            time_shared_memory_paddr: None,
            vi_state: None,
            applet_state: None,
            audio_state: None,
            nvdrv_state: None,
            nvdrv_syncpoint_notify: None,
            last_polled_syncpoint_gen: 0,
            video_waits: Vec::new(),
            ipc_buffer_allocs: 0,
            ipc_diag: IpcDiagStats::default(),
            pending_stop_request: None,
            storage_bytes_per_sec: None,
            storage_free_tick: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn attach_nvdrv_state(&mut self, state: Arc<Mutex<NvDrvState>>) {
        self.nvdrv_state = Some(state);
    }

    /// Attaches shared `vi` and `nvdrv` state handles from `set` so [`IpcBridge::gpu_counters`]
    /// snapshots live headless GPU/display counters into [`crate::runner::RunReport`].
    pub fn attach_service_set(&mut self, set: &ServiceSet) {
        self.services = Some(set.clone());
        self.vi_state = Some(set.vi_state());
        let applet = set.applet_state();
        let unsignaled = applet
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .operation_mode_unsignaled();
        self.applet_state = Some((unsignaled, applet));
        let audio_state = set.audio_state();
        audio_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .enable_guest_clock_pacing();
        self.audio_state = Some(audio_state);
        let nvdrv = set.nvdrv_state();
        self.nvdrv_syncpoint_notify = nvdrv.lock().ok().map(|g| g.syncpoint_notify());
        self.nvdrv_state = Some(nvdrv);
    }

    /// Makes reads take at least as long as from a storage of this speed; `None` removes the limit.
    pub const fn set_storage_speed(&mut self, bytes_per_sec: Option<NonZeroU64>) {
        self.storage_bytes_per_sec = bytes_per_sec;
    }

    /// Holds the reply to a read back until the storage would have delivered it. There is one
    /// storage, so a read starts when the one before it ends.
    fn pace_storage_read(&mut self, kernel: &mut KernelState, bytes: u64) {
        let Some(speed) = self.storage_bytes_per_sec else {
            return;
        };
        let ticks = u128::from(kernel.platform().cntfrq_hz)
            .saturating_mul(u128::from(bytes))
            .div_ceil(u128::from(speed.get()));
        self.storage_free_tick = self
            .storage_free_tick
            .max(kernel.system_tick())
            .saturating_add(u64::try_from(ticks).unwrap_or(u64::MAX));
        kernel.delay_reply_until(self.storage_free_tick);
    }

    /// Attaches a Layer 2 [`AudioPcmSink`] to the session's shared [`AudioState`].
    pub fn set_audio_pcm_sink(&mut self, sink: Arc<dyn AudioPcmSink>) {
        if let Some(st) = &self.audio_state
            && let Ok(mut guard) = st.lock()
        {
            guard.set_pcm_sink(sink);
        }
    }

    fn refresh_async_syncpoint_waiters(
        &mut self,
        now_tick: u64,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) {
        let Some(state) = &self.nvdrv_state else {
            return;
        };
        let mut video_went_on = false;
        for wait in &self.video_waits {
            video_went_on |= wait.poll_ahead(kernel);
        }
        if video_went_on {
            // A channel may be parked at the fence of a picture. One that cannot resume says so
            // at the next submit.
            let _ = crate::services::nvdrv::resume_parked_gpu_channels(state);
        }
        let (answered, ready) = {
            let Ok(mut nv) = state.lock() else {
                return;
            };
            let answered = nv.syncpoint_cache.take().and_then(|mut cache| {
                let ans = cache.refresh(nv.syncpoints(), hle_mem);
                nv.syncpoint_cache = Some(cache);
                ans
            });
            let ready = ready_native_waits(&mut nv);
            (answered, ready)
        };
        if let Some(answered) = answered {
            let _ = kernel.clear_event_object(answered.request_event);
            let _ = kernel.signal_event_object(answered.completed_event);
        }
        for ev in ready {
            let _ = kernel.signal_event_object(ev);
        }
        self.advance_periodic_events(now_tick, kernel);
    }

    /// Takes any pending [`SessionStopRequest`] raised during IPC dispatch.
    pub fn take_stop_request(&mut self) -> Option<SessionStopRequest> {
        self.pending_stop_request.take()
    }

    /// Configures the guest physical address backing HID shared memory.
    pub fn set_hid_shared_memory_paddr(&mut self, paddr: Option<GuestPAddr>) {
        self.hid_shared_memory_paddr = paddr;
    }

    /// Configures the guest physical address backing Time shared memory.
    pub fn set_time_shared_memory_paddr(&mut self, paddr: Option<GuestPAddr>) {
        self.time_shared_memory_paddr = paddr;
    }

    /// Returns a shared reference to the [`ServiceRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &ServiceRegistry {
        &self.registry
    }

    /// Returns a mutable reference to the [`ServiceRegistry`].
    pub fn registry_mut(&mut self) -> &mut ServiceRegistry {
        &mut self.registry
    }

    /// Returns fail-closed wire parser diagnostic counters.
    #[must_use]
    pub const fn wire_counters(&self) -> WireCounters {
        self.wire_counters
    }

    /// Returns the total number of `Vec<u8>` guest IPC buffer allocations performed in Step 1.
    #[must_use]
    pub const fn ipc_buffer_allocs(&self) -> u64 {
        self.ipc_buffer_allocs
    }

    /// Returns the number of requests rejected for exceeding `MAX_BUFFER_COPY_BYTES`.
    #[must_use]
    pub const fn buffer_copy_limit_rejections(&self) -> u64 {
        self.ipc_diag.buffer_copy_limit_rejections
    }

    /// Returns a snapshot of defensive IPC buffer, truncation, and streaming diagnostic counters.
    #[must_use]
    pub const fn ipc_diag_stats(&self) -> IpcDiagStats {
        self.ipc_diag
    }

    /// Returns the number of live refcounted handlers currently in the arena.
    #[must_use]
    pub const fn live_handler_count(&self) -> u32 {
        self.handlers.len()
    }

    /// Returns the number of live refcounted domains currently in the arena.
    #[must_use]
    pub const fn live_domain_count(&self) -> u32 {
        self.domains.len()
    }

    /// Returns the number of live IPC sessions currently tracked.
    #[must_use]
    pub fn live_session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Records an unimplemented SVC immediate in the owned [`ServiceGapReport`].
    pub fn record_unimplemented_svc(&mut self, imm: u8) -> bool {
        self.gaps.record_unimplemented_svc(imm)
    }

    /// Marks the most recently recorded gap as causal for a subsequent `svcBreak` or fault.
    pub fn mark_last_causal(&mut self) -> bool {
        self.gaps.mark_last_causal()
    }

    /// **Step 1 (outside `KernelLock`):** Reads the 256-byte TLS IPC frame, validates descriptor
    /// bounds against [`crate::page_table::HOS_VA_LIMIT_39`] and `MAX_BUFFER_COPY_BYTES` before
    /// allocating, and pre-copies `X` and `A` buffers.
    pub fn step1_precopy(
        &mut self,
        tls_va: GuestVAddr,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) -> Result<PrecopiedIpcRequest, ResultCode> {
        self.step1_precopy_with_address_limit(tls_va, hle_mem, crate::page_table::HOS_VA_LIMIT_39)
    }

    /// **Step 1 (outside `KernelLock`):** Reads the 256-byte TLS IPC frame, validates descriptor
    /// bounds against `address_limit` (`HOS_VA_LIMIT_39` for A64, `HOS_VA_LIMIT_32` for A32) and
    /// `MAX_BUFFER_COPY_BYTES` before allocating, and pre-copies `X` and `A` buffers.
    pub fn step1_precopy_with_address_limit(
        &mut self,
        tls_va: GuestVAddr,
        hle_mem: &mut dyn GuestMemoryAccess,
        address_limit: u64,
    ) -> Result<PrecopiedIpcRequest, ResultCode> {
        self.step1_precopy_with_buffer_size(tls_va, IPC_BUFFER_SIZE, hle_mem, address_limit)
    }

    /// **Step 1 (outside `KernelLock`):** Reads `buffer_size.min(MAX_HIPC_WIRE_FRAME_BYTES)` bytes
    /// from `msg_va`, validates descriptor bounds against `address_limit`, eagerly pre-copies `X`
    /// and in-budget `A` buffers, and defers oversized `A` descriptors without host allocation
    /// (verified fail-closed in Step 2 unless the target handler opts in).
    pub fn step1_precopy_with_buffer_size(
        &mut self,
        msg_va: GuestVAddr,
        buffer_size: usize,
        hle_mem: &mut dyn GuestMemoryAccess,
        address_limit: u64,
    ) -> Result<PrecopiedIpcRequest, ResultCode> {
        if buffer_size < 8 {
            return Err(ResultCode::HIPC_INVALID_MESSAGE);
        }
        // Read only up to the mathematical HIPC wire frame upper bound (`MAX_HIPC_WIRE_FRAME_BYTES`
        // = 8 KiB > 4,996 B max wire frame) so arbitrarily large mapped user buffers (e.g. 2 MiB
        // or 64 MiB) allocate at most 8 KiB on the host.
        let frame_read_len = buffer_size.min(MAX_HIPC_WIRE_FRAME_BYTES);
        let mut tls_in = if frame_read_len == IPC_BUFFER_SIZE {
            IpcTlsIn::Fixed([0u8; IPC_BUFFER_SIZE])
        } else {
            IpcTlsIn::Heap(vec![0u8; frame_read_len])
        };
        hle_mem
            .read_bytes(msg_va, tls_in.as_mut_slice())
            .map_err(|_| ResultCode::KERNEL_INVALID_ADDRESS)?;

        let descriptors =
            wire::preparse_descriptors_slice(&tls_in, address_limit, &mut self.wire_counters)
                .map_err(WireError::to_result_code)?;

        // Bodyless fast-path for Close (2) and TipcClose (15) — zero buffer copies.
        if descriptors.header.command_type.is_close() {
            return Ok(PrecopiedIpcRequest {
                tls_in,
                user_buffer_size: buffer_size,
                descriptors,
                buffers_x: Vec::new(),
                buffers_a: Vec::new(),
                deferred_buffers_a: Vec::new(),
            });
        }

        // Validate X descriptors up front BEFORE allocating (X sizes are u16, always well under cap).
        let mut total_bytes = 0usize;
        for desc_x in &descriptors.buffers_x {
            let sz = usize::from(desc_x.size);
            total_bytes = self.check_copy_budget(sz, total_bytes)?;
        }

        // Pre-check whether ALL A descriptors fit the eager copy budget BEFORE allocating any A
        // buffer. If any A descriptor exceeds `MAX_BUFFER_COPY_BYTES_PER_DESC` or the aggregate
        // exceeds `MAX_BUFFER_COPY_BYTES_TOTAL`, defer ALL A descriptors with zero Step 1
        // allocation; Step 2 fails closed with `KERNEL_OUT_OF_MEMORY` (and zero wasted host
        // allocations) unless the target handler explicitly opts in via
        // `ServiceHandler::accepts_deferred_buffer_a` (e.g. `fsp-srv::IFile::Write`).
        let mut a_fits_eager = true;
        let mut planned_a_sizes: Vec<usize> = Vec::with_capacity(descriptors.buffers_a.len());
        for desc_a in &descriptors.buffers_a {
            let fits = usize::try_from(desc_a.size).ok().and_then(|sz| {
                if sz > MAX_BUFFER_COPY_BYTES_PER_DESC {
                    return None;
                }
                let next = total_bytes.checked_add(sz)?;
                if next > MAX_BUFFER_COPY_BYTES_TOTAL {
                    return None;
                }
                Some((sz, next))
            });
            if let Some((sz, next)) = fits {
                total_bytes = next;
                planned_a_sizes.push(sz);
            } else {
                a_fits_eager = false;
                break;
            }
        }

        let mut buffers_x = Vec::with_capacity(descriptors.buffers_x.len());
        for desc_x in &descriptors.buffers_x {
            let sz = usize::from(desc_x.size);
            if sz == 0 {
                buffers_x.push(Vec::new());
            } else {
                self.ipc_buffer_allocs = self.ipc_buffer_allocs.saturating_add(1);
                let mut data = vec![0u8; sz];
                hle_mem
                    .read_bytes(GuestVAddr::new(desc_x.address), &mut data)
                    .map_err(|_| ResultCode::KERNEL_INVALID_ADDRESS)?;
                buffers_x.push(data);
            }
        }

        let mut buffers_a = Vec::with_capacity(descriptors.buffers_a.len());
        let mut deferred_buffers_a: Vec<(usize, GuestVAddr, usize)> = Vec::new();
        if a_fits_eager {
            for (desc_a, sz) in descriptors.buffers_a.iter().zip(planned_a_sizes) {
                if sz == 0 {
                    buffers_a.push(Vec::new());
                } else {
                    self.ipc_buffer_allocs = self.ipc_buffer_allocs.saturating_add(1);
                    let mut data = vec![0u8; sz];
                    hle_mem
                        .read_bytes(GuestVAddr::new(desc_a.address), &mut data)
                        .map_err(|_| ResultCode::KERNEL_INVALID_ADDRESS)?;
                    buffers_a.push(data);
                }
            }
        } else {
            for (idx, desc_a) in descriptors.buffers_a.iter().enumerate() {
                let len = usize::try_from(desc_a.size).unwrap_or(usize::MAX);
                buffers_a.push(Vec::new());
                deferred_buffers_a.push((idx, GuestVAddr::new(desc_a.address), len));
            }
        }

        Ok(PrecopiedIpcRequest {
            tls_in,
            user_buffer_size: buffer_size,
            descriptors,
            buffers_x,
            buffers_a,
            deferred_buffers_a,
        })
    }

    /// **Step 2 (pure under `KernelLock`, zero `GuestMemoryAccess`):** Validates the session,
    /// resolves `copy_handles`, dispatches `Close`/`Control`/`Domain`/`ServiceHandler`, and
    /// prepares the atomic writeback + rollback ledger.
    pub fn step2_dispatch(
        &mut self,
        kernel: &mut KernelState,
        _caller: KernelObjectHandle,
        session: KernelObjectHandle,
        precopied: &PrecopiedIpcRequest,
    ) -> PreparedIpcWriteback {
        let port_name = match kernel.objects().get(session) {
            Ok(KObject::ClientSession(sess)) => {
                if sess.closed {
                    return PreparedIpcWriteback::error_only(ResultCode::KERNEL_SESSION_CLOSED);
                }
                sess.port_name.clone()
            }
            _ => return PreparedIpcWriteback::error_only(ResultCode::KERNEL_INVALID_HANDLE),
        };

        let Some(session_mode) = self.sessions.get(&session).copied() else {
            return PreparedIpcWriteback::error_only(ResultCode::KERNEL_SESSION_CLOSED);
        };

        // Bodyless fast-path for Close (2) and TipcClose (15): single on_close, TLS untouched.
        if precopied.descriptors.header.command_type.is_close() {
            let _ = kernel.mark_session_closed(session);
            self.reclaim_session(kernel, session);
            return PreparedIpcWriteback::error_only(ResultCode::KERNEL_SESSION_CLOSED);
        }

        let is_domain = matches!(session_mode, SessionMode::Domain(_));
        let parsed = match wire::parse_request_slice(
            &precopied.tls_in,
            is_domain,
            Some(kernel.process_id()),
            kernel.page_table().address_limit(),
            &mut self.wire_counters,
        ) {
            Ok(msg) => msg,
            Err(err) => return PreparedIpcWriteback::error_only(err.to_result_code()),
        };

        // Resolve all copy_handles via KHandleTable::resolve BEFORE invoking any handler.
        let incoming_handles =
            match resolve_incoming_handles(kernel, parsed.descriptors.handle_descriptor.as_ref()) {
                Ok(v) => v,
                Err(rc) => return PreparedIpcWriteback::error_only(rc),
            };

        let mut wb = self.dispatch_parsed_payload(
            kernel,
            session,
            session_mode,
            &port_name,
            parsed.payload,
            incoming_handles.caller_pid,
            precopied,
            &incoming_handles.copy_handles,
            incoming_handles.move_handles,
        );
        wb.max_reply_bytes = precopied.user_buffer_size;
        wb
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "routes decoded CMIF/Domain/Control/TIPC payload without re-allocating"
    )]
    fn dispatch_parsed_payload(
        &mut self,
        kernel: &mut KernelState,
        session: KernelObjectHandle,
        session_mode: SessionMode,
        port_name: &str,
        payload: ParsedPayload,
        caller_pid: Option<u64>,
        precopied: &PrecopiedIpcRequest,
        resolved_copy_handles: &[ResolvedHandle],
        raw_move_handles: &[u32],
    ) -> PreparedIpcWriteback {
        match payload {
            ParsedPayload::Close { .. } => {
                let _ = kernel.mark_session_closed(session);
                self.reclaim_session(kernel, session);
                PreparedIpcWriteback::error_only(ResultCode::KERNEL_SESSION_CLOSED)
            }
            ParsedPayload::Control { header, raw_in } => {
                if !precopied.deferred_buffers_a.is_empty() {
                    self.ipc_diag.buffer_copy_limit_rejections =
                        self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
                    return PreparedIpcWriteback::error_only(ResultCode::KERNEL_OUT_OF_MEMORY);
                }
                self.dispatch_control(
                    kernel,
                    session,
                    session_mode,
                    port_name,
                    header.cmd_id,
                    &raw_in,
                )
            }
            ParsedPayload::DomainCloseVirtualHandle { object_id } => {
                if !precopied.deferred_buffers_a.is_empty() {
                    self.ipc_diag.buffer_copy_limit_rejections =
                        self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
                    return PreparedIpcWriteback::error_only(ResultCode::KERNEL_OUT_OF_MEMORY);
                }
                self.dispatch_domain_close_virtual_handle(kernel, session_mode, object_id)
            }
            ParsedPayload::CmifRequest { header, raw_in } => {
                let SessionMode::Plain(hid) = session_mode else {
                    return PreparedIpcWriteback::error_only(ResultCode::HIPC_INVALID_MESSAGE);
                };
                self.dispatch_service_call(
                    kernel,
                    session,
                    None,
                    hid,
                    false,
                    header.cmd_id,
                    caller_pid,
                    &raw_in,
                    precopied,
                    resolved_copy_handles,
                    raw_move_handles,
                    &[],
                )
            }
            ParsedPayload::DomainRequest {
                object_id,
                header,
                raw_in,
                domain_in_objects,
            } => {
                let SessionMode::Domain(did) = session_mode else {
                    return PreparedIpcWriteback::error_only(ResultCode::HIPC_INVALID_MESSAGE);
                };
                let target_hid = DomainObjectId::new(object_id).and_then(|dom_obj| {
                    self.domains
                        .get(did)
                        .ok()
                        .and_then(|dom| dom.table.get(dom_obj))
                });
                let Some(hid) = target_hid else {
                    if !precopied.deferred_buffers_a.is_empty() {
                        self.ipc_diag.buffer_copy_limit_rejections =
                            self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
                        return PreparedIpcWriteback::error_only(ResultCode::KERNEL_OUT_OF_MEMORY);
                    }
                    return build_cmif_error_writeback(ResultCode::CMIF_TARGET_NOT_FOUND, true);
                };
                self.dispatch_service_call(
                    kernel,
                    session,
                    Some(did),
                    hid,
                    false,
                    header.cmd_id,
                    caller_pid,
                    &raw_in,
                    precopied,
                    resolved_copy_handles,
                    raw_move_handles,
                    &domain_in_objects,
                )
            }
            ParsedPayload::Tipc { cmd_id, raw_in } => {
                let SessionMode::Plain(hid) = session_mode else {
                    return build_tipc_error_writeback(ResultCode::HIPC_NOT_SUPPORTED);
                };
                self.dispatch_service_call(
                    kernel,
                    session,
                    None,
                    hid,
                    true,
                    cmd_id,
                    caller_pid,
                    &raw_in,
                    precopied,
                    resolved_copy_handles,
                    raw_move_handles,
                    &[],
                )
            }
        }
    }

    /// **Step 3 (outside `KernelLock`, re-acquiring only on write failure):** Writes `B`/`C`
    /// output buffers and `tls_out` with `WriterId::HleService(0)`, rolling back all newly
    /// created guest handles (multi-session) and domain objects atomically if any write fails.
    pub fn step3_writeback_or_rollback(
        &mut self,
        kernel: &mut KernelState,
        tls_va: GuestVAddr,
        hle_mem: &mut dyn GuestMemoryAccess,
        writeback: &PreparedIpcWriteback,
    ) -> ResultCode {
        self.step3_writeback_or_rollback_with_phys(kernel, tls_va, hle_mem, None, writeback)
    }

    /// Step 3 of the 3-step IPC protocol with an optional [`PhysicalMemoryWriter`] for privileged
    /// service-owned shared memory writes (outside `KernelLock`).
    pub fn step3_writeback_or_rollback_with_phys(
        &mut self,
        kernel: &mut KernelState,
        tls_va: GuestVAddr,
        hle_mem: &mut dyn GuestMemoryAccess,
        phys_writer: Option<&mut dyn PhysicalMemoryWriter>,
        writeback: &PreparedIpcWriteback,
    ) -> ResultCode {
        let tls_out = writeback.tls_out.clone();
        self.step3_writeback_or_rollback_inner(
            kernel,
            tls_va,
            hle_mem,
            phys_writer,
            tls_out,
            writeback,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single ordered writeback with one rollback path"
    )]
    fn step3_writeback_or_rollback_inner(
        &mut self,
        kernel: &mut KernelState,
        tls_va: GuestVAddr,
        hle_mem: &mut dyn GuestMemoryAccess,
        mut phys_writer: Option<&mut dyn PhysicalMemoryWriter>,
        tls_out: Option<Vec<u8>>,
        writeback: &PreparedIpcWriteback,
    ) -> ResultCode {
        let Some(mut tls_out) = tls_out else {
            return writeback.svc_result;
        };

        if let Some(video) = &writeback.pending_video {
            match video.execute(
                kernel,
                hle_mem,
                writeback.max_reply_bytes,
                &mut self.video_waits,
            ) {
                Ok(reply) => tls_out = reply,
                Err(code) => return code,
            }
        }
        if let Some(ro_op) = &writeback.pending_ro {
            let (rc, raw_out) = ro_op.execute(kernel, hle_mem);
            let reply_cap = writeback.max_reply_bytes.min(MAX_HIPC_WIRE_FRAME_BYTES);
            match reencode_cmif_reply(rc, &raw_out, ro_op.is_domain(), reply_cap) {
                Ok(reply) => tls_out = reply,
                Err(err_rc) => return err_rc,
            }
        }
        let mut patched_out_b: Option<Vec<u8>> = None;
        let mut patched_out_c: Option<Vec<u8>> = None;
        if let Some(submit) = &writeback.pending_gpu_submit {
            match Self::execute_pending_gpu_submit(
                submit,
                writeback,
                tls_out.len().max(IPC_BUFFER_SIZE),
            ) {
                Ok(gpu_wb) => {
                    tls_out = gpu_wb.tls_out;
                    patched_out_b = gpu_wb.out_b;
                    patched_out_c = gpu_wb.out_c;
                }
                Err(rc) => {
                    self.rollback_writeback(
                        kernel,
                        &writeback.created_guest_handles,
                        &writeback.created_domain_objects,
                        writeback.converted_domain,
                    );
                    return rc;
                }
            }
        }
        if let Some(mm_submit) = &writeback.pending_multimedia_submit {
            match Self::execute_pending_multimedia_submit(
                mm_submit,
                writeback,
                hle_mem,
                tls_out.len().max(IPC_BUFFER_SIZE),
            ) {
                Ok(mm_wb) => {
                    tls_out = mm_wb.tls_out;
                    patched_out_b = mm_wb.out_b;
                    patched_out_c = mm_wb.out_c;
                }
                Err(rc) => {
                    self.rollback_writeback(
                        kernel,
                        &writeback.created_guest_handles,
                        &writeback.created_domain_objects,
                        writeback.converted_domain,
                    );
                    return rc;
                }
            }
        }

        if let Some(commit) = &writeback.pending_time_commit
            && let Err(rc) = Self::execute_pending_time_commit(commit, phys_writer.as_deref_mut())
        {
            self.rollback_writeback(
                kernel,
                &writeback.created_guest_handles,
                &writeback.created_domain_objects,
                writeback.converted_domain,
            );
            return rc;
        }

        if let Err(rc) = Self::execute_pending_tmem_reads(
            hle_mem,
            phys_writer.as_deref(),
            &writeback.pending_tmem_reads,
        ) {
            self.rollback_writeback(
                kernel,
                &writeback.created_guest_handles,
                &writeback.created_domain_objects,
                writeback.converted_domain,
            );
            return rc;
        }

        if !writeback.pending_audio_out_pcm.is_empty() {
            Self::execute_pending_audio_out_pcm(
                hle_mem,
                phys_writer.as_deref(),
                &writeback.pending_audio_out_pcm,
            );
        }

        if let Some(audren) = &writeback.pending_audren_update
            && let Ok(mut core) = audren.core.lock()
        {
            let rendered_out = core.update_and_render_frames(
                &audren.in_buf,
                audren.out_cap,
                audren.active,
                audren.frames_to_render,
                audren.device_volumes,
                audren.master_volume,
                hle_mem,
                &audren.sink,
            );
            if audren.out_is_c {
                patched_out_c = Some(rendered_out);
            } else {
                patched_out_b = Some(rendered_out);
            }
        }

        // Stream deferred `fsp-srv` storage/file read into guest `B[0]` in `<= 2 MiB` chunks.
        // Note: once a streaming chunk is written into guest RAM, earlier chunks cannot be undone;
        // Step 2 pre-validated the entire `[dst_va, dst_va + len)` mapping under `KernelLock` so a
        // Step 3 `hle_mem.write_bytes` fault only occurs under concurrent unmap. On such a fault,
        // `execute_pending_storage_read` increments `ipc_diag.streaming_partial_write_faults`,
        // we still roll back any created kernel handles/domain objects, and return
        // `ResultCode::KERNEL_INVALID_ADDRESS` without writing `tls_out`.
        if let Some(read) = &writeback.pending_storage_read {
            let read_before = self.ipc_diag.storage_stream_read_bytes;
            match self.execute_pending_storage_read(read, hle_mem, writeback.max_reply_bytes) {
                Ok(reencoded) => {
                    let bytes = self
                        .ipc_diag
                        .storage_stream_read_bytes
                        .saturating_sub(read_before);
                    self.pace_storage_read(kernel, bytes);
                    if let Some(reencoded) = reencoded {
                        tls_out = reencoded;
                    }
                }
                Err(rc) => {
                    self.rollback_writeback(
                        kernel,
                        &writeback.created_guest_handles,
                        &writeback.created_domain_objects,
                        writeback.converted_domain,
                    );
                    return rc;
                }
            }
        }

        // Stream deferred `fsp-srv` `IFile::Write` from guest `A[0]` in `<= 2 MiB` chunks.
        if let Some(write) = &writeback.pending_storage_write {
            match self.execute_pending_storage_write(write, hle_mem, writeback.max_reply_bytes) {
                Ok(Some(reencoded)) => tls_out = reencoded,
                Ok(None) => {}
                Err(rc) => {
                    self.rollback_writeback(
                        kernel,
                        &writeback.created_guest_handles,
                        &writeback.created_domain_objects,
                        writeback.converted_domain,
                    );
                    return rc;
                }
            }
        }

        // Verify the encoded reply fits within the guest's IPC message buffer (`0x100` for TLS or
        // `message_buffer_size` for `SVC #0x22`) before writing any reply frame bytes.
        if tls_out.len() > writeback.max_reply_bytes {
            self.rollback_writeback(
                kernel,
                &writeback.created_guest_handles,
                &writeback.created_domain_objects,
                writeback.converted_domain,
            );
            return ResultCode::CMIF_INVALID_OUT_RAW_SIZE;
        }

        let mut write_ok = true;
        let mut first_b_override = patched_out_b.as_deref().into_iter();
        for (addr, bytes) in &writeback.out_buffers_b {
            let src = first_b_override.next().unwrap_or(bytes.as_slice());
            if hle_mem
                .write_bytes(*addr, WriterId::HleService(0), src)
                .is_err()
            {
                write_ok = false;
                break;
            }
        }
        if write_ok {
            let mut recv_ptr_override = patched_out_c.as_deref().into_iter();
            for (addr, bytes) in &writeback.out_buffers_c {
                let src = recv_ptr_override.next().unwrap_or(bytes.as_slice());
                if hle_mem
                    .write_bytes(*addr, WriterId::HleService(0), src)
                    .is_err()
                {
                    write_ok = false;
                    break;
                }
            }
        }
        if write_ok
            && hle_mem
                .write_bytes(tls_va, WriterId::HleService(0), &tls_out)
                .is_err()
        {
            write_ok = false;
        }

        if !write_ok {
            self.rollback_writeback(
                kernel,
                &writeback.created_guest_handles,
                &writeback.created_domain_objects,
                writeback.converted_domain,
            );
            return ResultCode::KERNEL_INVALID_ADDRESS;
        }

        self.commit_step3_post_writeback(kernel, hle_mem, writeback)
    }

    fn commit_step3_post_writeback(
        &mut self,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
        writeback: &PreparedIpcWriteback,
    ) -> ResultCode {
        // GPU release may satisfy a queued decoder while the guest is waiting for
        // its acquisition. Progress before waking the syncpoint supervisor.
        for i in (0..self.video_waits.len()).rev() {
            let Some(wait) = self.video_waits.get_mut(i) else {
                continue;
            };
            match wait.resume(kernel, hle_mem) {
                Ok(true) => {}
                Ok(false) => {
                    self.video_waits.swap_remove(i);
                }
                Err(_) => {
                    // The failure belongs to the decoder, not to the call being written back.
                    self.video_waits.swap_remove(i);
                    self.ipc_diag.video_resume_failures =
                        self.ipc_diag.video_resume_failures.saturating_add(1);
                }
            }
        }
        // Publish only after guest writes, including the image behind a video fence.
        if let Some(state) = &self.nvdrv_state {
            // A channel stalled at a semaphore acquire may be released by the CPU or by the
            // submit this request just ran; its fences must move before waiters are checked.
            if crate::services::nvdrv::resume_parked_gpu_channels(state).is_err() {
                return ResultCode::KERNEL_INVALID_STATE;
            }
            let Ok(mut nv) = state.lock() else {
                return ResultCode::KERNEL_INVALID_STATE;
            };
            // The guest reads counters from its syncpoint cache: answer its requests and move
            // the counters it already reads, as the real service does on every increment.
            let answered = nv.syncpoint_cache.take().and_then(|mut cache| {
                let answered = cache.refresh(nv.syncpoints(), hle_mem);
                nv.syncpoint_cache = Some(cache);
                answered
            });
            let ready = ready_native_waits(&mut nv);
            drop(nv);
            if let Some(answered) = answered {
                if let Err(rc) = kernel.clear_event_object(answered.request_event) {
                    return rc;
                }
                if let Err(rc) = kernel.signal_event_object(answered.completed_event) {
                    return rc;
                }
            }
            for ev in ready {
                if let Err(rc) = kernel.signal_event_object(ev) {
                    return rc;
                }
            }
        }
        if writeback.pending_stop_request.is_some() {
            self.pending_stop_request = writeback.pending_stop_request;
        }

        writeback.svc_result
    }

    fn merge_unlocked_wire_counters(&mut self, c: &WireCounters, buffer_allocs: u64) {
        self.wire_counters.unsupported_w_descriptors = self
            .wire_counters
            .unsupported_w_descriptors
            .saturating_add(c.unsupported_w_descriptors);
        self.wire_counters.unsupported_inline_c_buffers = self
            .wire_counters
            .unsupported_inline_c_buffers
            .saturating_add(c.unsupported_inline_c_buffers);
        self.wire_counters.malformed_messages = self
            .wire_counters
            .malformed_messages
            .saturating_add(c.malformed_messages);
        self.ipc_buffer_allocs = self.ipc_buffer_allocs.saturating_add(buffer_allocs);
    }

    fn execute_pending_gpu_submit(
        submit: &PendingGpuSubmit,
        writeback: &PreparedIpcWriteback,
        max_bytes: usize,
    ) -> Result<GpuSubmitWriteback, ResultCode> {
        let (nv_res, out_header) = submit.execute();
        let raw_out = nv_res.to_le_bytes();
        let reencoded = wire::build_cmif_response_with_max_bytes(
            &CmifResponseSpec {
                result: ResultCode::SUCCESS,
                raw_out: &raw_out,
                copy_handles: &[],
                move_handles: &[],
                domain_out_objects: if submit.is_domain { Some(&[]) } else { None },
            },
            max_bytes,
        )
        .map_err(|_| ResultCode::HIPC_INVALID_MESSAGE)?;

        let mut patched_out_b = None;
        let mut patched_out_c = None;
        if submit.ioctl_is_out {
            if let Some((_, buf)) = writeback.out_buffers_b.first() {
                let mut patched = buf.clone();
                let copy_len = patched.len().min(out_header.len());
                if let (Some(dst), Some(src)) =
                    (patched.get_mut(..copy_len), out_header.get(..copy_len))
                {
                    dst.copy_from_slice(src);
                }
                patched_out_b = Some(patched);
            } else if let Some((_, buf)) = writeback.out_buffers_c.first() {
                let mut patched = buf.clone();
                let copy_len = patched.len().min(out_header.len());
                if let (Some(dst), Some(src)) =
                    (patched.get_mut(..copy_len), out_header.get(..copy_len))
                {
                    dst.copy_from_slice(src);
                }
                patched_out_c = Some(patched);
            }
        }
        Ok(GpuSubmitWriteback {
            tls_out: reencoded,
            out_b: patched_out_b,
            out_c: patched_out_c,
        })
    }

    fn execute_pending_multimedia_submit(
        submit: &PendingMultimediaSubmit,
        writeback: &PreparedIpcWriteback,
        hle_mem: &mut dyn GuestMemoryAccess,
        max_bytes: usize,
    ) -> Result<GpuSubmitWriteback, ResultCode> {
        let (nv_res, out_payload) = submit.execute(hle_mem);
        let raw_out = nv_res.to_le_bytes();
        let reencoded = wire::build_cmif_response_with_max_bytes(
            &CmifResponseSpec {
                result: ResultCode::SUCCESS,
                raw_out: &raw_out,
                copy_handles: &[],
                move_handles: &[],
                domain_out_objects: if submit.is_domain { Some(&[]) } else { None },
            },
            max_bytes,
        )
        .map_err(|_| ResultCode::HIPC_INVALID_MESSAGE)?;

        let mut patched_out_b = None;
        let mut patched_out_c = None;
        if submit.ioctl_is_out {
            if let Some((_, buf)) = writeback.out_buffers_b.first() {
                let mut patched = buf.clone();
                let copy_len = patched.len().min(out_payload.len());
                if let (Some(dst), Some(src)) =
                    (patched.get_mut(..copy_len), out_payload.get(..copy_len))
                {
                    dst.copy_from_slice(src);
                }
                patched_out_b = Some(patched);
            } else if let Some((_, buf)) = writeback.out_buffers_c.first() {
                let mut patched = buf.clone();
                let copy_len = patched.len().min(out_payload.len());
                if let (Some(dst), Some(src)) =
                    (patched.get_mut(..copy_len), out_payload.get(..copy_len))
                {
                    dst.copy_from_slice(src);
                }
                patched_out_c = Some(patched);
            }
        }
        Ok(GpuSubmitWriteback {
            tls_out: reencoded,
            out_b: patched_out_b,
            out_c: patched_out_c,
        })
    }

    fn execute_pending_time_commit(
        commit: &PendingTimeClockCommit,
        phys_writer: Option<&mut (dyn PhysicalMemoryWriter + '_)>,
    ) -> Result<(), ResultCode> {
        let Some(phys) = phys_writer else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        phys.write_physical(
            commit.paddr,
            commit.page_bytes.as_slice(),
            WriterId::HleService(0),
        )?;
        commit.clock.commit_state(commit.next_state)
    }

    fn execute_pending_storage_read(
        &mut self,
        read: &PendingStorageRead,
        hle_mem: &mut dyn GuestMemoryAccess,
        max_reply_bytes: usize,
    ) -> Result<Option<Vec<u8>>, ResultCode> {
        let outcome = match &read.source {
            StorageReadSource::VirtualStorage(storage) => stream_virtual_storage_read(
                storage.as_ref(),
                read.offset,
                read.dst_va,
                read.len,
                hle_mem,
            ),
            StorageReadSource::SdFile { file_id, now_posix } => stream_sd_file_read(
                &mut *self.sd_fs,
                *file_id,
                *now_posix,
                read.offset,
                read.dst_va,
                read.len,
                hle_mem,
            ),
            StorageReadSource::MountedFile {
                mounted_fs,
                file_id,
                now_posix,
            } => {
                // Lock ordering: `KernelLock` is already dropped in Step 3, and
                // `hle_mem.write_bytes` never acquires any `fsp-srv` mutex (no lock-order
                // inversion). Holding this per-`SaveDataFsHandle` mutex across a single
                // `PendingStorageRead` prevents torn reads from concurrent writes to the same
                // save file.
                if let Ok(mut guard) = mounted_fs.lock() {
                    stream_sd_file_read(
                        guard.as_mut(),
                        *file_id,
                        *now_posix,
                        read.offset,
                        read.dst_va,
                        read.len,
                        hle_mem,
                    )
                } else {
                    StreamReadOutcome::FsError(ResultCode::KERNEL_INVALID_STATE)
                }
            }
        };

        let reply_cap = max_reply_bytes.min(MAX_HIPC_WIRE_FRAME_BYTES);
        match outcome {
            StreamReadOutcome::GuestWriteFault => {
                self.ipc_diag.streaming_partial_write_faults = self
                    .ipc_diag
                    .streaming_partial_write_faults
                    .saturating_add(1);
                Err(ResultCode::KERNEL_INVALID_ADDRESS)
            }
            StreamReadOutcome::FsError(fs_rc) => {
                let reencoded = reencode_cmif_reply(fs_rc, &[], read.is_domain, reply_cap)?;
                Ok(Some(reencoded))
            }
            StreamReadOutcome::Completed { bytes_read } => {
                let bytes_u64 = u64::try_from(bytes_read).unwrap_or(u64::MAX);
                self.ipc_diag.storage_stream_reads =
                    self.ipc_diag.storage_stream_reads.saturating_add(1);
                self.ipc_diag.storage_stream_read_bytes = self
                    .ipc_diag
                    .storage_stream_read_bytes
                    .saturating_add(bytes_u64);
                self.ipc_diag.max_storage_read_bytes =
                    self.ipc_diag.max_storage_read_bytes.max(bytes_u64);
                self.ipc_diag.max_out_buffer_b_bytes =
                    self.ipc_diag.max_out_buffer_b_bytes.max(bytes_u64);
                if read.report_bytes_read {
                    let raw = if let Ok(read_i64) = i64::try_from(bytes_read) {
                        reencode_cmif_reply(
                            ResultCode::SUCCESS,
                            &read_i64.to_le_bytes(),
                            read.is_domain,
                            reply_cap,
                        )?
                    } else {
                        reencode_cmif_reply(
                            ResultCode::FS_INVALID_SIZE,
                            &[],
                            read.is_domain,
                            reply_cap,
                        )?
                    };
                    Ok(Some(raw))
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn execute_pending_storage_write(
        &mut self,
        write: &PendingStorageWrite,
        hle_mem: &mut dyn GuestMemoryAccess,
        max_reply_bytes: usize,
    ) -> Result<Option<Vec<u8>>, ResultCode> {
        let outcome = match &write.target {
            StorageWriteTarget::SdFile { file_id, now_posix } => stream_sd_file_write(
                &mut *self.sd_fs,
                *file_id,
                *now_posix,
                write.offset,
                write.src_va,
                write.len,
                write.flush,
                hle_mem,
            ),
            StorageWriteTarget::MountedFile {
                mounted_fs,
                file_id,
                now_posix,
            } => {
                // Lock ordering: `KernelLock` is already dropped in Step 3, and
                // `hle_mem.read_bytes` never acquires any `fsp-srv` mutex (no lock-order
                // inversion). Holding this per-`SaveDataFsHandle` mutex across a single
                // `PendingStorageWrite` prevents interleaved writes to the same save file.
                if let Ok(mut guard) = mounted_fs.lock() {
                    stream_sd_file_write(
                        guard.as_mut(),
                        *file_id,
                        *now_posix,
                        write.offset,
                        write.src_va,
                        write.len,
                        write.flush,
                        hle_mem,
                    )
                } else {
                    StreamWriteOutcome::FsError(ResultCode::KERNEL_INVALID_STATE)
                }
            }
        };

        let reply_cap = max_reply_bytes.min(MAX_HIPC_WIRE_FRAME_BYTES);
        match outcome {
            StreamWriteOutcome::GuestReadFault => Err(ResultCode::KERNEL_INVALID_ADDRESS),
            StreamWriteOutcome::FsError(fs_rc) => {
                let reencoded = reencode_cmif_reply(fs_rc, &[], write.is_domain, reply_cap)?;
                Ok(Some(reencoded))
            }
            StreamWriteOutcome::Completed { bytes_written } => {
                let bytes_u64 = u64::try_from(bytes_written).unwrap_or(u64::MAX);
                self.ipc_diag.storage_stream_writes =
                    self.ipc_diag.storage_stream_writes.saturating_add(1);
                self.ipc_diag.storage_stream_write_bytes = self
                    .ipc_diag
                    .storage_stream_write_bytes
                    .saturating_add(bytes_u64);
                self.ipc_diag.max_storage_write_bytes =
                    self.ipc_diag.max_storage_write_bytes.max(bytes_u64);
                Ok(None)
            }
        }
    }

    fn execute_pending_tmem_reads(
        hle_mem: &mut dyn GuestMemoryAccess,
        phys_writer: Option<&dyn PhysicalMemoryWriter>,
        reads: &[PendingTmemRead],
    ) -> Result<(), ResultCode> {
        for tmem_read in reads {
            let mut buf = vec![0u8; tmem_read.len];
            if let Some(phys) = phys_writer {
                if tmem_read.phys_runs.is_empty() && tmem_read.len > 0 {
                    return Err(ResultCode::KERNEL_INVALID_ADDRESS);
                }
                let mut offset = 0usize;
                for &(paddr, run_len) in &tmem_read.phys_runs {
                    let Some(end) = offset.checked_add(run_len) else {
                        return Err(ResultCode::KERNEL_INVALID_ADDRESS);
                    };
                    let Some(dst_slice) = buf.get_mut(offset..end) else {
                        return Err(ResultCode::KERNEL_INVALID_ADDRESS);
                    };
                    phys.read_physical(paddr, dst_slice)?;
                    offset = end;
                }
                if offset != tmem_read.len {
                    return Err(ResultCode::KERNEL_INVALID_ADDRESS);
                }
            } else if hle_mem.read_bytes(tmem_read.address, &mut buf).is_err() {
                return Err(ResultCode::KERNEL_INVALID_ADDRESS);
            }
            let Ok(mut guard) = tmem_read.dst.lock() else {
                return Err(ResultCode::KERNEL_INVALID_STATE);
            };
            *guard = buf;
        }
        Ok(())
    }

    fn execute_pending_audio_out_pcm(
        hle_mem: &mut dyn GuestMemoryAccess,
        phys_writer: Option<&dyn PhysicalMemoryWriter>,
        reads: &[PendingAudioOutPcm],
    ) {
        let mut raw_bytes: Vec<u8> = Vec::new();
        let mut samples: Vec<i16> = Vec::new();
        for pcm in reads {
            if pcm.len < 2 {
                continue;
            }
            raw_bytes.resize(pcm.len, 0);
            let mut read_ok = false;
            if let Some(phys) = phys_writer
                && !pcm.phys_runs.is_empty()
            {
                let mut offset = 0usize;
                let mut ok = true;
                for &(paddr, run_len) in &pcm.phys_runs {
                    let Some(end) = offset.checked_add(run_len) else {
                        ok = false;
                        break;
                    };
                    let Some(dst_slice) = raw_bytes.get_mut(offset..end) else {
                        ok = false;
                        break;
                    };
                    if phys.read_physical(paddr, dst_slice).is_err() {
                        ok = false;
                        break;
                    }
                    offset = end;
                }
                read_ok = ok && offset == pcm.len;
            }
            if !read_ok {
                read_ok = hle_mem.read_bytes(pcm.address, &mut raw_bytes).is_ok();
            }
            if !read_ok {
                continue;
            }
            samples.clear();
            let (pairs, _) = raw_bytes.as_chunks::<2>();
            samples.reserve(pairs.len());
            for &[lo, hi] in pairs {
                samples.push(i16::from_le_bytes([lo, hi]));
            }
            pcm.sink.submit_pcm_i16(
                pcm.stream_id,
                pcm.sample_rate,
                pcm.channel_count,
                pcm.volume,
                &samples,
            );
        }
    }

    fn check_copy_budget(
        &mut self,
        desc_len: usize,
        running_total: usize,
    ) -> Result<usize, ResultCode> {
        if desc_len > MAX_BUFFER_COPY_BYTES_PER_DESC {
            self.ipc_diag.buffer_copy_limit_rejections =
                self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
            return Err(ResultCode::KERNEL_OUT_OF_MEMORY);
        }
        let Some(new_total) = running_total.checked_add(desc_len) else {
            self.ipc_diag.buffer_copy_limit_rejections =
                self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
            return Err(ResultCode::KERNEL_OUT_OF_MEMORY);
        };
        if new_total > MAX_BUFFER_COPY_BYTES_TOTAL {
            self.ipc_diag.buffer_copy_limit_rejections =
                self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
            return Err(ResultCode::KERNEL_OUT_OF_MEMORY);
        }
        Ok(new_total)
    }

    fn dispatch_control(
        &mut self,
        kernel: &mut KernelState,
        session: KernelObjectHandle,
        session_mode: SessionMode,
        port_name: &str,
        cmd_id: u32,
        raw_in: &[u8],
    ) -> PreparedIpcWriteback {
        match cmd_id {
            0 => self.control_convert_to_domain(session, session_mode),
            1 => self.control_copy_from_domain(kernel, session_mode, raw_in),
            2 | 4 => self.control_clone_object(kernel, session_mode, port_name),
            3 => self.control_query_pointer_buffer_size(session_mode),
            _ => build_cmif_error_writeback(ResultCode::HIPC_NOT_SUPPORTED, false),
        }
    }

    fn control_convert_to_domain(
        &mut self,
        session: KernelObjectHandle,
        session_mode: SessionMode,
    ) -> PreparedIpcWriteback {
        match session_mode {
            SessionMode::Domain(_) => {
                build_cmif_error_writeback(ResultCode::HIPC_DOMAIN_ALREADY_CONVERTED, false)
            }
            SessionMode::Plain(hid) => {
                let Ok(did) = self.domains.insert(RefCountedDomain {
                    refcount: 1,
                    table: DomainTable::new(hid),
                }) else {
                    return build_cmif_error_writeback(ResultCode::KERNEL_OUT_OF_RESOURCE, false);
                };
                // Ownership of `hid`'s single ref transfers from Plain to DomainTable[1].
                self.sessions.insert(session, SessionMode::Domain(did));
                let raw_out = DomainObjectId::ROOT.get().to_le_bytes();
                let mut wb = build_cmif_raw_writeback(
                    ResultCode::SUCCESS,
                    &raw_out,
                    &[],
                    &[],
                    None,
                    Vec::new(),
                    Vec::new(),
                );
                wb.converted_domain = Some((session, hid, did));
                wb
            }
        }
    }

    fn control_copy_from_domain(
        &mut self,
        kernel: &mut KernelState,
        session_mode: SessionMode,
        raw_in: &[u8],
    ) -> PreparedIpcWriteback {
        let SessionMode::Domain(did) = session_mode else {
            return build_cmif_error_writeback(ResultCode::HIPC_INVALID_MESSAGE, false);
        };
        let Some(raw_obj_id) = read_u32_le(raw_in, 0) else {
            return build_cmif_error_writeback(ResultCode::CMIF_INVALID_IN_RAW_SIZE, false);
        };
        let Some(dom_obj_id) = DomainObjectId::new(raw_obj_id) else {
            return build_cmif_error_writeback(ResultCode::CMIF_INVALID_IN_OBJECT, false);
        };
        let Some(hid) = self
            .domains
            .get(did)
            .ok()
            .and_then(|dom| dom.table.get(dom_obj_id))
        else {
            return build_cmif_error_writeback(ResultCode::CMIF_INVALID_IN_OBJECT, false);
        };
        let Ok(rc_handler) = self.handlers.get_mut(hid) else {
            return build_cmif_error_writeback(ResultCode::CMIF_INVALID_IN_OBJECT, false);
        };
        let Some(new_rc) = rc_handler.refcount.checked_add(1) else {
            return build_cmif_error_writeback(ResultCode::KERNEL_OUT_OF_RESOURCE, false);
        };
        let Some(sub_name) = rc_handler
            .handler
            .as_deref()
            .map(|h| h.service_name().to_owned())
        else {
            return build_cmif_error_writeback(ResultCode::KERNEL_INVALID_STATE, false);
        };
        rc_handler.refcount = new_rc;

        let (new_sess, gh) = match kernel.create_and_insert_ipc_session(sub_name) {
            Ok(pair) => pair,
            Err(rc) => {
                self.release_handler(kernel, hid);
                return build_cmif_error_writeback(rc, false);
            }
        };
        self.sessions.insert(new_sess, SessionMode::Plain(hid));
        build_cmif_raw_writeback(
            ResultCode::SUCCESS,
            &[],
            &[],
            &[gh.raw()],
            None,
            vec![gh],
            Vec::new(),
        )
    }

    fn control_clone_object(
        &mut self,
        kernel: &mut KernelState,
        session_mode: SessionMode,
        port_name: &str,
    ) -> PreparedIpcWriteback {
        match session_mode {
            SessionMode::Plain(hid) => {
                let Ok(rc_h) = self.handlers.get_mut(hid) else {
                    return build_cmif_error_writeback(ResultCode::KERNEL_SESSION_CLOSED, false);
                };
                let Some(next) = rc_h.refcount.checked_add(1) else {
                    return build_cmif_error_writeback(ResultCode::KERNEL_OUT_OF_RESOURCE, false);
                };
                rc_h.refcount = next;
            }
            SessionMode::Domain(did) => {
                let Ok(rc_d) = self.domains.get_mut(did) else {
                    return build_cmif_error_writeback(ResultCode::KERNEL_SESSION_CLOSED, false);
                };
                let Some(next) = rc_d.refcount.checked_add(1) else {
                    return build_cmif_error_writeback(ResultCode::KERNEL_OUT_OF_RESOURCE, false);
                };
                rc_d.refcount = next;
            }
        }

        let (new_sess, gh) = match kernel.create_and_insert_ipc_session(port_name.to_owned()) {
            Ok(pair) => pair,
            Err(rc) => {
                match session_mode {
                    SessionMode::Plain(hid) => self.release_handler(kernel, hid),
                    SessionMode::Domain(did) => self.release_domain(kernel, did),
                }
                return build_cmif_error_writeback(rc, false);
            }
        };
        self.sessions.insert(new_sess, session_mode);
        build_cmif_raw_writeback(
            ResultCode::SUCCESS,
            &[],
            &[],
            &[gh.raw()],
            None,
            vec![gh],
            Vec::new(),
        )
    }

    fn control_query_pointer_buffer_size(&self, session_mode: SessionMode) -> PreparedIpcWriteback {
        let root_hid = match session_mode {
            SessionMode::Plain(hid) => Some(hid),
            SessionMode::Domain(did) => self
                .domains
                .get(did)
                .ok()
                .and_then(|dom| dom.table.get(DomainObjectId::ROOT)),
        };
        let ptr_buf_size = root_hid
            .and_then(|hid| self.handlers.get(hid).ok())
            .and_then(|rc_h| rc_h.handler.as_deref())
            .map_or(
                DEFAULT_POINTER_BUFFER_SIZE,
                ServiceHandler::pointer_buffer_size,
            );
        let raw_out = ptr_buf_size.to_le_bytes();
        build_cmif_raw_writeback(
            ResultCode::SUCCESS,
            &raw_out,
            &[],
            &[],
            None,
            Vec::new(),
            Vec::new(),
        )
    }

    fn dispatch_domain_close_virtual_handle(
        &mut self,
        kernel: &mut KernelState,
        session_mode: SessionMode,
        object_id: u32,
    ) -> PreparedIpcWriteback {
        let SessionMode::Domain(did) = session_mode else {
            return PreparedIpcWriteback::error_only(ResultCode::HIPC_INVALID_MESSAGE);
        };
        let Some(dom_obj_id) = DomainObjectId::new(object_id) else {
            return build_cmif_error_writeback(ResultCode::CMIF_INVALID_IN_OBJECT, true);
        };
        let removed_hid = self
            .domains
            .get_mut(did)
            .ok()
            .and_then(|dom| dom.table.close_virtual_handle(dom_obj_id));
        let Some(hid) = removed_hid else {
            return build_cmif_error_writeback(ResultCode::CMIF_INVALID_IN_OBJECT, true);
        };

        self.release_handler(kernel, hid);
        build_cmif_raw_writeback(
            ResultCode::SUCCESS,
            &[],
            &[],
            &[],
            Some(&[]),
            Vec::new(),
            Vec::new(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pure Step 2 service dispatch passes validated request fields without re-allocating"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "flat translation of the request into the service call"
    )]
    fn dispatch_service_call(
        &mut self,
        kernel: &mut KernelState,
        session: KernelObjectHandle,
        domain_id: Option<DomainId>,
        hid: HandlerId,
        is_tipc: bool,
        cmd_id: u32,
        caller_pid: Option<u64>,
        raw_in: &[u8],
        precopied: &PrecopiedIpcRequest,
        resolved_copy_handles: &[ResolvedHandle],
        raw_move_handles: &[u32],
        domain_in_objects: &[u32],
    ) -> PreparedIpcWriteback {
        let is_domain = domain_id.is_some();

        let map_alias_b_lens: Vec<usize> = precopied
            .descriptors
            .buffers_b
            .iter()
            .map(|b| usize::try_from(b.size).unwrap_or(usize::MAX))
            .collect();
        let pointer_c_lens: Vec<usize> = precopied
            .descriptors
            .buffers_c
            .iter()
            .map(|c| usize::from(c.size))
            .collect();

        let mut invoked = match self.invoke_handler(
            kernel,
            domain_id,
            hid,
            is_tipc,
            cmd_id,
            caller_pid,
            raw_in,
            precopied,
            &map_alias_b_lens,
            &pointer_c_lens,
            resolved_copy_handles,
            raw_move_handles,
            domain_in_objects,
        ) {
            Ok(out) => out,
            Err(InvokeError::SvcError(rc)) => return PreparedIpcWriteback::error_only(rc),
            Err(InvokeError::CmifError(rc)) => {
                return if is_tipc {
                    build_tipc_error_writeback(rc)
                } else {
                    build_cmif_error_writeback(rc, is_domain)
                };
            }
        };

        if let Some(submit) = invoked.pending_gpu_submit.as_mut() {
            submit.is_domain = is_domain;
        }
        if let Some(mm_submit) = invoked.pending_multimedia_submit.as_mut() {
            mm_submit.is_domain = is_domain;
        }
        if invoked.direct_storage_write_bytes > 0 {
            self.ipc_diag.max_storage_write_bytes = self
                .ipc_diag
                .max_storage_write_bytes
                .max(invoked.direct_storage_write_bytes);
        }

        let is_success = invoked.response.result.is_success();
        if is_success
            && !prevalidate_deferred_storage(
                kernel,
                is_domain,
                invoked.pending_storage_read.as_mut(),
                invoked.pending_storage_write.as_mut(),
            )
        {
            self.drain_unmaterialized_out_objects(kernel, invoked.response.out_objects.into_iter());
            return PreparedIpcWriteback::error_only(ResultCode::KERNEL_INVALID_ADDRESS);
        }

        if is_success && !invoked.gap_recorded {
            self.gaps.clear_last_recorded();
        }

        let materialized = match self.materialize_out_objects(
            kernel,
            session,
            domain_id,
            invoked.response.always_move_handles,
            invoked.response.out_objects,
        ) {
            Ok(m) => m,
            Err(rc) => return PreparedIpcWriteback::error_only(rc),
        };

        let mut out_buffers_b = collect_out_buffers_b(
            &precopied.descriptors.buffers_b,
            invoked.response.out_buffers_b,
            &mut self.ipc_diag,
        );
        if is_success {
            out_buffers_b.extend(invoked.pending_guest_writes);
        }
        let out_buffers_c = collect_out_buffers_c(
            &precopied.descriptors.buffers_c,
            invoked.response.out_buffers_c,
            &mut self.ipc_diag,
        );

        let max_wire_reply = precopied.user_buffer_size.min(MAX_HIPC_WIRE_FRAME_BYTES);
        match encode_service_response(
            is_tipc,
            cmd_id,
            is_domain,
            invoked.response.result,
            &invoked.response.raw_out,
            &materialized,
            max_wire_reply,
        ) {
            Ok(tls_out) => PreparedIpcWriteback {
                tls_out: Some(tls_out),
                max_reply_bytes: precopied.user_buffer_size,
                out_buffers_b,
                out_buffers_c,
                created_guest_handles: materialized.created_guest_handles,
                created_domain_objects: materialized.created_domain_objects,
                converted_domain: None,
                pending_video: invoked.pending_video.filter(|_| is_success),
                pending_ro: invoked.pending_ro.filter(|_| is_success),
                pending_time_commit: if is_success {
                    invoked.pending_time_commit
                } else {
                    None
                },
                pending_gpu_submit: if is_success {
                    invoked.pending_gpu_submit
                } else {
                    None
                },
                pending_multimedia_submit: if is_success {
                    invoked.pending_multimedia_submit
                } else {
                    None
                },
                pending_tmem_reads: if is_success {
                    invoked.pending_tmem_reads
                } else {
                    Vec::new()
                },
                pending_audio_out_pcm: if is_success {
                    invoked.pending_audio_out_pcm
                } else {
                    Vec::new()
                },
                pending_audren_update: if is_success {
                    invoked.pending_audren_update
                } else {
                    None
                },
                pending_storage_read: if is_success {
                    invoked.pending_storage_read
                } else {
                    None
                },
                pending_storage_write: if is_success {
                    invoked.pending_storage_write
                } else {
                    None
                },
                pending_stop_request: invoked.pending_stop_request,
                svc_result: ResultCode::SUCCESS,
            },
            Err(err) => {
                self.rollback_writeback(
                    kernel,
                    &materialized.created_guest_handles,
                    &materialized.created_domain_objects,
                    None,
                );
                PreparedIpcWriteback::error_only(err.to_result_code())
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper splitting dispatch_service_call below clippy::too_many_lines"
    )]
    fn invoke_handler(
        &mut self,
        kernel: &mut KernelState,
        domain_id: Option<DomainId>,
        hid: HandlerId,
        is_tipc: bool,
        cmd_id: u32,
        caller_pid: Option<u64>,
        raw_in: &[u8],
        precopied: &PrecopiedIpcRequest,
        map_alias_b_lens: &[usize],
        pointer_c_lens: &[usize],
        resolved_copy_handles: &[ResolvedHandle],
        raw_move_handles: &[u32],
        domain_in_objects: &[u32],
    ) -> Result<HandlerInvokeOutput, InvokeError> {
        let Ok(rc_handler) = self.handlers.get_mut(hid) else {
            return Err(InvokeError::CmifError(ResultCode::KERNEL_SESSION_CLOSED));
        };
        let Some(mut handler) = rc_handler.handler.take() else {
            return Err(InvokeError::CmifError(ResultCode::KERNEL_INVALID_STATE));
        };
        if !precopied.deferred_buffers_a.is_empty() && !handler.accepts_deferred_buffer_a(cmd_id) {
            rc_handler.handler = Some(handler);
            self.ipc_diag.buffer_copy_limit_rejections =
                self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
            return Err(InvokeError::SvcError(ResultCode::KERNEL_OUT_OF_MEMORY));
        }
        if is_tipc && !handler.supports_tipc() {
            rc_handler.handler = Some(handler);
            return Err(InvokeError::CmifError(ResultCode::HIPC_NOT_SUPPORTED));
        }

        let req = IpcRequest {
            is_tipc,
            cmd_id,
            caller_pid,
            raw_in,
            buffers_x: &precopied.buffers_x,
            buffers_a: &precopied.buffers_a,
            buffer_b_lens: map_alias_b_lens,
            buffer_c_lens: pointer_c_lens,
            copy_handles: resolved_copy_handles,
            move_handles: raw_move_handles,
            domain_in_objects,
        };

        let service_name = handler.service_name();
        let output = {
            let mut ctx = IpcContext {
                kernel,
                registry: &mut self.registry,
                gaps: &mut self.gaps,
                sd_fs: &mut *self.sd_fs,
                hid_shared_memory_paddr: self.hid_shared_memory_paddr,
                time_shared_memory_paddr: self.time_shared_memory_paddr,
                current_service_name: service_name,
                gap_recorded_this_call: false,
                pending_time_commit: None,
                pending_video: None,
                pending_ro: None,
                pending_gpu_submit: None,
                pending_multimedia_submit: None,
                pending_tmem_reads: Vec::new(),
                pending_audio_out_pcm: Vec::new(),
                pending_audren_update: None,
                pending_guest_writes: Vec::new(),
                pending_storage_read: None,
                pending_storage_write: None,
                direct_storage_write_bytes: 0,
                pending_stop_request: None,
                nvdrv_event: None,
                input_lookup: Some(InputObjectLookup {
                    handlers: &self.handlers,
                    domains: &self.domains,
                    sessions: &self.sessions,
                    domain_id,
                }),
                buffers_a_descs: &precopied.descriptors.buffers_a,
                buffers_b_descs: &precopied.descriptors.buffers_b,
                deferred_buffers_a: &precopied.deferred_buffers_a,
            };
            let response = handler.handle_request(&mut ctx, &req);
            HandlerInvokeOutput {
                response,
                gap_recorded: ctx.gap_recorded_this_call,
                pending_time_commit: ctx.pending_time_commit,
                pending_video: ctx.pending_video,
                pending_ro: ctx.pending_ro,
                pending_gpu_submit: ctx.pending_gpu_submit,
                pending_multimedia_submit: ctx.pending_multimedia_submit,
                pending_tmem_reads: ctx.pending_tmem_reads,
                pending_audio_out_pcm: ctx.pending_audio_out_pcm,
                pending_audren_update: ctx.pending_audren_update,
                pending_guest_writes: ctx.pending_guest_writes,
                pending_storage_read: ctx.pending_storage_read,
                pending_storage_write: ctx.pending_storage_write,
                direct_storage_write_bytes: ctx.direct_storage_write_bytes,
                pending_stop_request: ctx.pending_stop_request,
                nvdrv_event: ctx.nvdrv_event,
            }
        };
        self.call_stats
            .record(handler.interface_name(), cmd_id, output.response.result);
        if let Some(ev) = output.nvdrv_event.clone() {
            self.call_stats.record_nvdrv(ev);
        }
        if let Ok(slot) = self.handlers.get_mut(hid) {
            slot.handler = Some(handler);
        }
        Ok(output)
    }

    fn materialize_out_objects(
        &mut self,
        kernel: &mut KernelState,
        session: KernelObjectHandle,
        domain_id: Option<DomainId>,
        always_move_handles: bool,
        out_objects: Vec<OutObject>,
    ) -> Result<MaterializedOutObjects, ResultCode> {
        let mut out = MaterializedOutObjects::default();
        let mut iter = out_objects.into_iter();

        while let Some(obj) = iter.next() {
            let step_res = match obj {
                OutObject::CopyHandle(obj_h) => match kernel.insert_ipc_handle(obj_h) {
                    Ok(gh) => {
                        out.created_guest_handles.push(gh);
                        out.copy_handles_out.push(gh.raw());
                        Ok(())
                    }
                    Err(rc) => {
                        // Safe for owned/shared objects: `discard_uninserted_ipc_object` rejects
                        // any object with `guest_refs > 0 || service_refs > 0`.
                        let _ = kernel.discard_uninserted_ipc_object(obj_h);
                        Err(rc)
                    }
                },
                OutObject::MoveHandle(None) => {
                    out.move_handles_out.push(0);
                    Ok(())
                }
                OutObject::MoveHandle(Some(obj_h)) => match kernel.insert_ipc_handle(obj_h) {
                    Ok(gh) => {
                        out.created_guest_handles.push(gh);
                        out.move_handles_out.push(gh.raw());
                        Ok(())
                    }
                    Err(rc) => {
                        let _ = kernel.discard_uninserted_ipc_object(obj_h);
                        Err(rc)
                    }
                },
                OutObject::Interface(sub_handler) => self.materialize_interface(
                    kernel,
                    session,
                    domain_id,
                    always_move_handles,
                    sub_handler,
                    &mut out,
                ),
                OutObject::CopySession(sub_handler) => {
                    self.materialize_copy_session(kernel, sub_handler, &mut out)
                }
            };

            if let Err(rc) = step_res {
                self.drain_unmaterialized_out_objects(kernel, iter);
                self.rollback_writeback(
                    kernel,
                    &out.created_guest_handles,
                    &out.created_domain_objects,
                    None,
                );
                return Err(rc);
            }
        }
        Ok(out)
    }

    fn drain_unmaterialized_out_objects(
        &mut self,
        kernel: &mut KernelState,
        remaining: impl Iterator<Item = OutObject>,
    ) {
        for obj in remaining {
            match obj {
                OutObject::CopyHandle(obj_h) | OutObject::MoveHandle(Some(obj_h)) => {
                    let _ = kernel.discard_uninserted_ipc_object(obj_h);
                }
                OutObject::MoveHandle(None) => {}
                OutObject::Interface(mut sub_handler) | OutObject::CopySession(mut sub_handler) => {
                    let service_name = sub_handler.service_name();
                    let mut ctx = IpcContext {
                        kernel,
                        registry: &mut self.registry,
                        gaps: &mut self.gaps,
                        sd_fs: &mut *self.sd_fs,
                        hid_shared_memory_paddr: self.hid_shared_memory_paddr,
                        time_shared_memory_paddr: self.time_shared_memory_paddr,
                        current_service_name: service_name,
                        gap_recorded_this_call: false,
                        pending_time_commit: None,
                        pending_video: None,
                        pending_ro: None,
                        pending_gpu_submit: None,
                        pending_multimedia_submit: None,
                        pending_tmem_reads: Vec::new(),
                        pending_audio_out_pcm: Vec::new(),
                        pending_audren_update: None,
                        pending_guest_writes: Vec::new(),
                        pending_storage_read: None,
                        pending_storage_write: None,
                        direct_storage_write_bytes: 0,
                        pending_stop_request: None,
                        nvdrv_event: None,
                        input_lookup: None,
                        buffers_a_descs: &[],
                        buffers_b_descs: &[],
                        deferred_buffers_a: &[],
                    };
                    sub_handler.on_close(&mut ctx);
                }
            }
        }
    }

    fn materialize_interface(
        &mut self,
        kernel: &mut KernelState,
        session: KernelObjectHandle,
        domain_id: Option<DomainId>,
        always_move_handles: bool,
        mut sub_handler: Box<dyn ServiceHandler>,
        out: &mut MaterializedOutObjects,
    ) -> Result<(), ResultCode> {
        let sub_service_name = sub_handler.service_name();
        if self.handlers.len() >= MAX_IPC_HANDLERS {
            // Invoke `on_close` before dropping so sub-handlers (e.g. `IFile`/`IDirectory`) do not
            // leak resources when the handler arena is exhausted.
            let mut ctx = IpcContext {
                kernel,
                registry: &mut self.registry,
                gaps: &mut self.gaps,
                sd_fs: &mut *self.sd_fs,
                hid_shared_memory_paddr: self.hid_shared_memory_paddr,
                time_shared_memory_paddr: self.time_shared_memory_paddr,
                current_service_name: sub_service_name,
                gap_recorded_this_call: false,
                pending_time_commit: None,
                pending_video: None,
                pending_ro: None,
                pending_gpu_submit: None,
                pending_multimedia_submit: None,
                pending_tmem_reads: Vec::new(),
                pending_audio_out_pcm: Vec::new(),
                pending_audren_update: None,
                pending_guest_writes: Vec::new(),
                pending_storage_read: None,
                pending_storage_write: None,
                direct_storage_write_bytes: 0,
                pending_stop_request: None,
                nvdrv_event: None,
                input_lookup: None,
                buffers_a_descs: &[],
                buffers_b_descs: &[],
                deferred_buffers_a: &[],
            };
            sub_handler.on_close(&mut ctx);
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        let Ok(sub_hid) = self.handlers.insert(RefCountedHandler {
            refcount: 1,
            handler: Some(sub_handler),
        }) else {
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };

        if let Some(did) = domain_id
            && !always_move_handles
        {
            let alloc_res = self
                .domains
                .get_mut(did)
                .map_err(|_| ResultCode::KERNEL_SESSION_CLOSED)
                .and_then(|dom| dom.table.allocate(sub_hid));
            match alloc_res {
                Ok(dom_obj_id) => {
                    out.created_domain_objects.push((session, dom_obj_id));
                    out.domain_out_objects.push(dom_obj_id.get());
                    Ok(())
                }
                Err(rc) => {
                    self.release_handler(kernel, sub_hid);
                    Err(rc)
                }
            }
        } else {
            let (new_sess, gh) = match kernel.create_and_insert_ipc_session(sub_service_name) {
                Ok(pair) => pair,
                Err(rc) => {
                    self.release_handler(kernel, sub_hid);
                    return Err(rc);
                }
            };
            self.sessions.insert(new_sess, SessionMode::Plain(sub_hid));
            out.created_guest_handles.push(gh);
            out.move_handles_out.push(gh.raw());
            Ok(())
        }
    }

    fn materialize_copy_session(
        &mut self,
        kernel: &mut KernelState,
        mut sub_handler: Box<dyn ServiceHandler>,
        out: &mut MaterializedOutObjects,
    ) -> Result<(), ResultCode> {
        let sub_service_name = sub_handler.service_name();
        if self.handlers.len() >= MAX_IPC_HANDLERS {
            let mut ctx = IpcContext {
                kernel,
                registry: &mut self.registry,
                gaps: &mut self.gaps,
                sd_fs: &mut *self.sd_fs,
                hid_shared_memory_paddr: self.hid_shared_memory_paddr,
                time_shared_memory_paddr: self.time_shared_memory_paddr,
                current_service_name: sub_service_name,
                gap_recorded_this_call: false,
                pending_time_commit: None,
                pending_video: None,
                pending_ro: None,
                pending_gpu_submit: None,
                pending_multimedia_submit: None,
                pending_tmem_reads: Vec::new(),
                pending_audio_out_pcm: Vec::new(),
                pending_audren_update: None,
                pending_guest_writes: Vec::new(),
                pending_storage_read: None,
                pending_storage_write: None,
                direct_storage_write_bytes: 0,
                pending_stop_request: None,
                nvdrv_event: None,
                input_lookup: None,
                buffers_a_descs: &[],
                buffers_b_descs: &[],
                deferred_buffers_a: &[],
            };
            sub_handler.on_close(&mut ctx);
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        let Ok(sub_hid) = self.handlers.insert(RefCountedHandler {
            refcount: 1,
            handler: Some(sub_handler),
        }) else {
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        let (new_sess, gh) = match kernel.create_and_insert_ipc_session(sub_service_name) {
            Ok(pair) => pair,
            Err(rc) => {
                self.release_handler(kernel, sub_hid);
                return Err(rc);
            }
        };
        self.sessions.insert(new_sess, SessionMode::Plain(sub_hid));
        out.created_guest_handles.push(gh);
        out.copy_handles_out.push(gh.raw());
        Ok(())
    }

    fn rollback_writeback(
        &mut self,
        kernel: &mut KernelState,
        created_guest_handles: &[GuestHandle],
        created_domain_objects: &[(KernelObjectHandle, DomainObjectId)],
        converted_domain: Option<(KernelObjectHandle, HandlerId, DomainId)>,
    ) {
        let dead_sessions = kernel.close_ipc_handles_rollback(created_guest_handles);
        for dead_sess in dead_sessions {
            self.reclaim_session(kernel, dead_sess);
        }

        for &(sess_h, dom_obj_id) in created_domain_objects {
            if let Some(SessionMode::Domain(did)) = self.sessions.get(&sess_h).copied() {
                let removed = self
                    .domains
                    .get_mut(did)
                    .ok()
                    .and_then(|dom| dom.table.close_virtual_handle(dom_obj_id));
                if let Some(hid) = removed {
                    self.release_handler(kernel, hid);
                }
            }
        }

        if let Some((sess, orig_hid, created_did)) = converted_domain {
            // Transfer ownership of `orig_hid`'s single ref back from `DomainTable[1]` to
            // `SessionMode::Plain` without decrementing refcount or invoking `on_close`.
            self.sessions.insert(sess, SessionMode::Plain(orig_hid));
            let _ = self.domains.remove(created_did);
        }
    }

    fn release_handler(&mut self, kernel: &mut KernelState, hid: HandlerId) {
        let should_drop = match self.handlers.get_mut(hid) {
            Ok(rc_h) => {
                if rc_h.refcount > 1 {
                    rc_h.refcount = rc_h.refcount.saturating_sub(1);
                    false
                } else {
                    true
                }
            }
            Err(_) => false,
        };
        if should_drop
            && let Ok(mut removed) = self.handlers.remove(hid)
            && let Some(mut handler) = removed.handler.take()
        {
            let service_name = handler.service_name();
            let mut ctx = IpcContext {
                kernel,
                registry: &mut self.registry,
                gaps: &mut self.gaps,
                sd_fs: &mut *self.sd_fs,
                hid_shared_memory_paddr: self.hid_shared_memory_paddr,
                time_shared_memory_paddr: self.time_shared_memory_paddr,
                current_service_name: service_name,
                gap_recorded_this_call: false,
                pending_time_commit: None,
                pending_video: None,
                pending_ro: None,
                pending_gpu_submit: None,
                pending_multimedia_submit: None,
                pending_tmem_reads: Vec::new(),
                pending_audio_out_pcm: Vec::new(),
                pending_audren_update: None,
                pending_guest_writes: Vec::new(),
                pending_storage_read: None,
                pending_storage_write: None,
                direct_storage_write_bytes: 0,
                pending_stop_request: None,
                nvdrv_event: None,
                input_lookup: None,
                buffers_a_descs: &[],
                buffers_b_descs: &[],
                deferred_buffers_a: &[],
            };
            handler.on_close(&mut ctx);
        }
    }

    fn release_domain(&mut self, kernel: &mut KernelState, did: DomainId) {
        let should_drop = match self.domains.get_mut(did) {
            Ok(rc_d) => {
                if rc_d.refcount > 1 {
                    rc_d.refcount = rc_d.refcount.saturating_sub(1);
                    false
                } else {
                    true
                }
            }
            Err(_) => false,
        };
        if should_drop && let Ok(mut removed) = self.domains.remove(did) {
            let live_handlers = removed.table.drain_live_handlers();
            for hid in live_handlers {
                self.release_handler(kernel, hid);
            }
        }
    }
}

impl IpcBridge for IpcRouter {
    fn execute_sync_request(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        tls_va: GuestVAddr,
        session: KernelObjectHandle,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) -> ResultCode {
        let address_limit = kernel.page_table().address_limit();
        let precopied = match self.step1_precopy_with_address_limit(tls_va, hle_mem, address_limit)
        {
            Ok(p) => p,
            Err(rc) => return rc,
        };
        let mut writeback = self.step2_dispatch(kernel, caller, session, &precopied);
        let tls_out = writeback.tls_out.take();
        self.step3_writeback_or_rollback_inner(kernel, tls_va, hle_mem, None, tls_out, &writeback)
    }

    fn execute_sync_request_with_phys(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        tls_va: GuestVAddr,
        session: KernelObjectHandle,
        hle_mem: &mut dyn GuestMemoryAccess,
        phys_writer: &mut dyn PhysicalMemoryWriter,
    ) -> ResultCode {
        let address_limit = kernel.page_table().address_limit();
        let precopied = match self.step1_precopy_with_address_limit(tls_va, hle_mem, address_limit)
        {
            Ok(p) => p,
            Err(rc) => return rc,
        };
        let mut writeback = self.step2_dispatch(kernel, caller, session, &precopied);
        let tls_out = writeback.tls_out.take();
        self.step3_writeback_or_rollback_inner(
            kernel,
            tls_va,
            hle_mem,
            Some(phys_writer),
            tls_out,
            &writeback,
        )
    }

    fn execute_sync_request_with_user_buffer(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        message_buffer: GuestVAddr,
        buffer_size: ByteLen,
        session: KernelObjectHandle,
        hle_mem: &mut dyn GuestMemoryAccess,
        phys_writer: &mut dyn PhysicalMemoryWriter,
    ) -> ResultCode {
        let Ok(buf_len) = usize::try_from(buffer_size.get()) else {
            self.ipc_diag.buffer_copy_limit_rejections =
                self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
            return ResultCode::KERNEL_OUT_OF_MEMORY;
        };
        let address_limit = kernel.page_table().address_limit();
        let precopied = match self.step1_precopy_with_buffer_size(
            message_buffer,
            buf_len,
            hle_mem,
            address_limit,
        ) {
            Ok(p) => p,
            Err(rc) => return rc,
        };
        let mut writeback = self.step2_dispatch(kernel, caller, session, &precopied);
        let tls_out = writeback.tls_out.take();
        self.step3_writeback_or_rollback_inner(
            kernel,
            message_buffer,
            hle_mem,
            Some(phys_writer),
            tls_out,
            &writeback,
        )
    }

    fn supports_unlocked_step1_and_3(&self) -> bool {
        true
    }

    fn record_unlocked_precopy_err(&mut self, err: UnlockedPrecopyErr) {
        self.merge_unlocked_wire_counters(&err.wire_counters, err.buffer_allocs);
        if err.copy_limit_rejected {
            self.ipc_diag.buffer_copy_limit_rejections =
                self.ipc_diag.buffer_copy_limit_rejections.saturating_add(1);
        }
    }

    fn dispatch_precopied_sync_request(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        session: KernelObjectHandle,
        precopy: &UnlockedPrecopyOk,
    ) -> Option<PreparedIpcWriteback> {
        self.merge_unlocked_wire_counters(&precopy.wire_counters, precopy.buffer_allocs);
        Some(self.step2_dispatch(kernel, caller, session, &precopy.precopied))
    }

    fn finish_unlocked_sync_request(
        &mut self,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
        writeback: &PreparedIpcWriteback,
        outcome: UnlockedStep3Outcome,
    ) -> ResultCode {
        match outcome {
            UnlockedStep3Outcome::EarlyReturn(rc) => rc,
            UnlockedStep3Outcome::Rollback {
                rc,
                storage_read_bytes,
                storage_write_bytes,
                partial_write_fault,
            } => {
                if partial_write_fault {
                    self.ipc_diag.streaming_partial_write_faults = self
                        .ipc_diag
                        .streaming_partial_write_faults
                        .saturating_add(1);
                }
                if let Some(bytes) = storage_read_bytes {
                    self.ipc_diag.storage_stream_reads =
                        self.ipc_diag.storage_stream_reads.saturating_add(1);
                    self.ipc_diag.storage_stream_read_bytes = self
                        .ipc_diag
                        .storage_stream_read_bytes
                        .saturating_add(bytes);
                    self.ipc_diag.max_storage_read_bytes =
                        self.ipc_diag.max_storage_read_bytes.max(bytes);
                    self.ipc_diag.max_out_buffer_b_bytes =
                        self.ipc_diag.max_out_buffer_b_bytes.max(bytes);
                }
                if let Some(bytes) = storage_write_bytes {
                    self.ipc_diag.storage_stream_writes =
                        self.ipc_diag.storage_stream_writes.saturating_add(1);
                    self.ipc_diag.storage_stream_write_bytes = self
                        .ipc_diag
                        .storage_stream_write_bytes
                        .saturating_add(bytes);
                    self.ipc_diag.max_storage_write_bytes =
                        self.ipc_diag.max_storage_write_bytes.max(bytes);
                }
                self.rollback_writeback(
                    kernel,
                    &writeback.created_guest_handles,
                    &writeback.created_domain_objects,
                    writeback.converted_domain,
                );
                rc
            }
            UnlockedStep3Outcome::Committed {
                storage_read_bytes,
                storage_write_bytes,
            } => {
                if let Some(bytes) = storage_read_bytes {
                    self.ipc_diag.storage_stream_reads =
                        self.ipc_diag.storage_stream_reads.saturating_add(1);
                    self.ipc_diag.storage_stream_read_bytes = self
                        .ipc_diag
                        .storage_stream_read_bytes
                        .saturating_add(bytes);
                    self.ipc_diag.max_storage_read_bytes =
                        self.ipc_diag.max_storage_read_bytes.max(bytes);
                    self.ipc_diag.max_out_buffer_b_bytes =
                        self.ipc_diag.max_out_buffer_b_bytes.max(bytes);
                    self.pace_storage_read(kernel, bytes);
                }
                if let Some(bytes) = storage_write_bytes {
                    self.ipc_diag.storage_stream_writes =
                        self.ipc_diag.storage_stream_writes.saturating_add(1);
                    self.ipc_diag.storage_stream_write_bytes = self
                        .ipc_diag
                        .storage_stream_write_bytes
                        .saturating_add(bytes);
                    self.ipc_diag.max_storage_write_bytes =
                        self.ipc_diag.max_storage_write_bytes.max(bytes);
                }
                self.commit_step3_post_writeback(kernel, hle_mem, writeback)
            }
        }
    }

    fn finish_locked_sync_request(
        &mut self,
        kernel: &mut KernelState,
        tls_va: GuestVAddr,
        hle_mem: &mut dyn GuestMemoryAccess,
        phys_writer: &mut dyn PhysicalMemoryWriter,
        mut writeback: PreparedIpcWriteback,
    ) -> ResultCode {
        let tls_out = writeback.tls_out.take();
        self.step3_writeback_or_rollback_inner(
            kernel,
            tls_va,
            hle_mem,
            Some(phys_writer),
            tls_out,
            &writeback,
        )
    }

    fn attach_port_session(
        &mut self,
        session: KernelObjectHandle,
        port_name: &str,
    ) -> Result<(), ResultCode> {
        let handler: Option<Box<dyn ServiceHandler>> = if port_name == "sm:" {
            Some(Box::new(SmUserInterface::new()))
        } else {
            self.registry.create(port_name)
        };
        let Some(h) = handler else {
            let _ = self.gaps.record_missing_service(port_name);
            return Err(ResultCode::KERNEL_NOT_FOUND);
        };
        let Ok(hid) = self.handlers.insert(RefCountedHandler {
            refcount: 1,
            handler: Some(h),
        }) else {
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        self.sessions.insert(session, SessionMode::Plain(hid));
        Ok(())
    }

    fn reclaim_session(&mut self, kernel: &mut KernelState, session: KernelObjectHandle) {
        let Some(mode) = self.sessions.remove(&session) else {
            return;
        };
        match mode {
            SessionMode::Plain(hid) => self.release_handler(kernel, hid),
            SessionMode::Domain(did) => self.release_domain(kernel, did),
        }
    }

    fn gaps(&self) -> &ServiceGapReport {
        &self.gaps
    }

    fn gaps_mut(&mut self) -> &mut ServiceGapReport {
        &mut self.gaps
    }

    fn gpu_counters(&self) -> HeadlessGpuCounters {
        let vi_queued_frames = self.vi_state.as_ref().map_or(0, |st| {
            st.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_queued_frames()
        });
        let (nvdrv_gpfifo_submits_rejected, nvdrv_gpfifo_entries_rejected) =
            self.nvdrv_state.as_ref().map_or((0, 0), |st| {
                let guard = st.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                (
                    guard.gpfifo_submits_rejected(),
                    guard.gpfifo_entries_rejected(),
                )
            });
        HeadlessGpuCounters {
            vi_queued_frames,
            vi_displayed_frames: 0,
            nvdrv_gpfifo_submits_rejected,
            nvdrv_gpfifo_entries_rejected,
        }
    }

    fn ipc_diag_stats(&self) -> IpcDiagStats {
        self.ipc_diag
    }

    fn call_stats(&self) -> Option<&ServiceCallStats> {
        Some(&self.call_stats)
    }

    fn next_periodic_event_tick(&self, now_tick: u64) -> Option<u64> {
        let (mut vsync, hooks) = self.vi_state.as_ref().map_or((None, Vec::new()), |st| {
            let guard = st.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                guard.next_vsync_tick(now_tick),
                guard.periodic_hooks_snapshot(),
            )
        });
        for hook in &hooks {
            if let Some(tick) = hook.next_release_tick(now_tick) {
                vsync = Some(vsync.map_or(tick, |cur| cur.min(tick)));
            }
        }
        let audio = self.audio_state.as_ref().and_then(|st| {
            st.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next_event_tick()
        });
        match (vsync, audio) {
            (Some(v), Some(a)) => Some(v.min(a)),
            (v, a) => v.or(a),
        }
    }

    fn next_waited_periodic_event_tick(&self, now_tick: u64, kernel: &KernelState) -> Option<u64> {
        let (mut vsync, hooks) = self.vi_state.as_ref().map_or((None, Vec::new()), |st| {
            let guard = st.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                guard.next_waited_vsync_tick(now_tick, kernel),
                guard.periodic_hooks_snapshot(),
            )
        });
        for hook in &hooks {
            if let Some(tick) = hook.next_ready_waited_release_tick(now_tick, kernel) {
                vsync = Some(vsync.map_or(tick, |cur| cur.min(tick)));
            }
        }
        let audio = self.audio_state.as_ref().and_then(|st| {
            st.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next_waited_event_tick(kernel)
        });
        match (vsync, audio) {
            (Some(v), Some(a)) => Some(v.min(a)),
            (v, a) => v.or(a),
        }
    }

    fn advance_periodic_events(&mut self, now_tick: u64, kernel: &mut KernelState) {
        kernel.release_shown_frames();
        if let Some(st) = &self.vi_state {
            let hooks = {
                let mut guard = st.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = guard.signal_due_vsync_events(now_tick, kernel);
                guard.periodic_hooks_snapshot()
            };
            let mut dead_hooks = Vec::new();
            for hook in &hooks {
                if !hook.advance_releases(now_tick, kernel) {
                    dead_hooks.push(Arc::clone(hook));
                }
            }
            if !dead_hooks.is_empty() {
                let mut guard = st.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.retain_periodic_hooks(|h| !dead_hooks.iter().any(|d| Arc::ptr_eq(h, d)));
            }
        }
        if let Some(st) = &self.audio_state {
            st.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .signal_due_events(now_tick, kernel);
        }
        if let Some((unsignaled, applet)) = &self.applet_state
            && unsignaled.load(Ordering::Acquire)
        {
            applet
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .signal_operation_mode_change(kernel);
        }
    }

    fn has_async_gpu_in_flight(&self) -> bool {
        self.nvdrv_syncpoint_notify
            .as_ref()
            .is_some_and(|n| n.has_in_flight())
    }

    fn has_pending_async_gpu_wait(&self) -> bool {
        self.nvdrv_syncpoint_notify
            .as_ref()
            .is_some_and(|n| n.has_in_flight() && n.has_pending_native_waits())
    }

    fn poll_async_gpu_progress(
        &mut self,
        now_tick: u64,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) {
        let Some(notify) = &self.nvdrv_syncpoint_notify else {
            return;
        };
        let cur_gen = notify.generation();
        if cur_gen == self.last_polled_syncpoint_gen {
            return;
        }
        self.last_polled_syncpoint_gen = cur_gen;
        self.refresh_async_syncpoint_waiters(now_tick, kernel, hle_mem);
    }

    fn set_async_gpu_wake_condvar(&mut self, cv: Option<Arc<std::sync::Condvar>>) {
        if let Some(notify) = &self.nvdrv_syncpoint_notify {
            notify.set_wake_condvar(cv);
        }
    }

    fn has_unpolled_async_gpu_progress(&self) -> bool {
        self.nvdrv_syncpoint_notify
            .as_ref()
            .is_some_and(|n| n.generation() != self.last_polled_syncpoint_gen)
    }

    fn wait_for_async_gpu_progress(
        &mut self,
        now_tick: u64,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
        timeout: std::time::Duration,
    ) -> bool {
        let Some(notify) = self.nvdrv_syncpoint_notify.as_ref().map(Arc::clone) else {
            return false;
        };
        let cur_gen = notify.generation();
        if cur_gen != self.last_polled_syncpoint_gen {
            self.last_polled_syncpoint_gen = cur_gen;
            self.refresh_async_syncpoint_waiters(now_tick, kernel, hle_mem);
            return true;
        }
        if !notify.has_in_flight() {
            self.refresh_async_syncpoint_waiters(now_tick, kernel, hle_mem);
            return false;
        }
        let _ = notify.wait_for_change(cur_gen, Some(timeout));
        let new_gen = notify.generation();
        self.last_polled_syncpoint_gen = new_gen;
        self.refresh_async_syncpoint_waiters(now_tick, kernel, hle_mem);
        true
    }

    fn prepare_unlocked_async_gpu_wait(
        &mut self,
        now_tick: u64,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) -> AsyncGpuWaitPrep {
        let Some(notify) = self.nvdrv_syncpoint_notify.as_ref().map(Arc::clone) else {
            return AsyncGpuWaitPrep::NoGpuInFlight;
        };
        let cur_gen = notify.generation();
        if cur_gen != self.last_polled_syncpoint_gen {
            self.last_polled_syncpoint_gen = cur_gen;
            self.refresh_async_syncpoint_waiters(now_tick, kernel, hle_mem);
            return AsyncGpuWaitPrep::Progressed;
        }
        if !notify.has_in_flight() {
            self.refresh_async_syncpoint_waiters(now_tick, kernel, hle_mem);
            return AsyncGpuWaitPrep::NoGpuInFlight;
        }
        AsyncGpuWaitPrep::WaitUnlocked(AsyncGpuWaitHandle {
            notify,
            syncpoint_gen: cur_gen,
        })
    }

    fn finish_unlocked_async_gpu_wait(
        &mut self,
        now_tick: u64,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) {
        if let Some(notify) = &self.nvdrv_syncpoint_notify {
            self.last_polled_syncpoint_gen = notify.generation();
        }
        self.refresh_async_syncpoint_waiters(now_tick, kernel, hle_mem);
    }

    fn stand_still(&self, still: bool) {
        Self::stand_still(self, still);
    }

    fn save_state(&self, w: &mut StateWriter) -> Result<(), StateError> {
        Self::save_state(self, w)
    }

    fn restore_state(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        Self::restore_state(self, r)
    }

    fn take_stop_request(&mut self) -> Option<SessionStopRequest> {
        self.pending_stop_request.take()
    }
}

/// Unlocked wait handle for an in-flight async GPU submit, allowing callers to drop the global
/// multi-core kernel mutex before blocking on the syncpoint notification condvar.
pub struct AsyncGpuWaitHandle {
    notify: Arc<crate::services::nvdrv::SyncpointNotify>,
    syncpoint_gen: u64,
}

impl std::fmt::Debug for AsyncGpuWaitHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncGpuWaitHandle")
            .field("syncpoint_gen", &self.syncpoint_gen)
            .finish_non_exhaustive()
    }
}

impl AsyncGpuWaitHandle {
    /// Blocks until the async GPU syncpoint generation advances past the captured snapshot or
    /// `timeout` expires. Returns `true` if the generation advanced.
    pub fn wait(self, timeout: std::time::Duration) -> bool {
        self.notify.wait_for_change(self.syncpoint_gen, Some(timeout))
    }
}

/// Outcome of [`IpcBridge::prepare_unlocked_async_gpu_wait`].
#[derive(Debug)]
pub enum AsyncGpuWaitPrep {
    /// New GPU syncpoint progress was already available and polled immediately into `kernel`.
    Progressed,
    /// Caller should drop the kernel mutex, wait on the handle, re-lock, and call
    /// [`IpcBridge::finish_unlocked_async_gpu_wait`].
    WaitUnlocked(AsyncGpuWaitHandle),
    /// No async GPU submit is in flight.
    NoGpuInFlight,
    /// Bridge does not support unlocked waits; fall back to [`IpcBridge::wait_for_async_gpu_progress`].
    Unsupported,
}

fn build_cmif_error_writeback(result: ResultCode, is_domain: bool) -> PreparedIpcWriteback {
    build_cmif_raw_writeback(
        result,
        &[],
        &[],
        &[],
        if is_domain { Some(&[]) } else { None },
        Vec::new(),
        Vec::new(),
    )
}

fn build_cmif_raw_writeback(
    result: ResultCode,
    raw_out: &[u8],
    copy_handles: &[u32],
    move_handles: &[u32],
    domain_out_objects: Option<&[u32]>,
    created_guest_handles: Vec<GuestHandle>,
    created_domain_objects: Vec<(KernelObjectHandle, DomainObjectId)>,
) -> PreparedIpcWriteback {
    match wire::build_cmif_response_with_max_bytes(
        &CmifResponseSpec {
            result,
            raw_out,
            copy_handles,
            move_handles,
            domain_out_objects,
        },
        IPC_BUFFER_SIZE,
    ) {
        Ok(tls_out) => PreparedIpcWriteback {
            tls_out: Some(tls_out),
            max_reply_bytes: IPC_BUFFER_SIZE,
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            created_guest_handles,
            created_domain_objects,
            converted_domain: None,
            pending_time_commit: None,
            pending_video: None,
            pending_ro: None,
            pending_gpu_submit: None,
            pending_multimedia_submit: None,
            pending_tmem_reads: Vec::new(),
            pending_audio_out_pcm: Vec::new(),
            pending_audren_update: None,
            pending_storage_read: None,
            pending_storage_write: None,
            pending_stop_request: None,
            svc_result: ResultCode::SUCCESS,
        },
        Err(err) => PreparedIpcWriteback::error_only(err.to_result_code()),
    }
}

fn build_tipc_error_writeback(result: ResultCode) -> PreparedIpcWriteback {
    match wire::build_tipc_response_with_max_bytes(
        &TipcResponseSpec {
            result,
            raw_out: &[],
            copy_handles: &[],
            move_handles: &[],
        },
        IPC_BUFFER_SIZE,
    ) {
        Ok(tls_out) => PreparedIpcWriteback {
            tls_out: Some(tls_out),
            max_reply_bytes: IPC_BUFFER_SIZE,
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            created_guest_handles: Vec::new(),
            created_domain_objects: Vec::new(),
            converted_domain: None,
            pending_time_commit: None,
            pending_video: None,
            pending_ro: None,
            pending_gpu_submit: None,
            pending_multimedia_submit: None,
            pending_tmem_reads: Vec::new(),
            pending_audio_out_pcm: Vec::new(),
            pending_audren_update: None,
            pending_storage_read: None,
            pending_storage_write: None,
            pending_stop_request: None,
            svc_result: ResultCode::SUCCESS,
        },
        Err(err) => PreparedIpcWriteback::error_only(err.to_result_code()),
    }
}

struct GpuSubmitWriteback {
    tls_out: Vec<u8>,
    out_b: Option<Vec<u8>>,
    out_c: Option<Vec<u8>>,
}

enum InvokeError {
    CmifError(ResultCode),
    SvcError(ResultCode),
}

fn prevalidate_deferred_storage(
    kernel: &KernelState,
    is_domain: bool,
    pending_read: Option<&mut PendingStorageRead>,
    pending_write: Option<&mut PendingStorageWrite>,
) -> bool {
    // Step 2 pre-validation under `KernelLock`: verify the full guest buffer mapping BEFORE
    // Step 3 allocates or streams any chunks. Empty page tables (synthetic pure service unit
    // tests) skip range lookup; live guest processes always have mapped regions (code, stack,
    // heap, TLS).
    if let Some(read) = pending_read {
        read.is_domain = is_domain;
        if !validate_streaming_guest_range(kernel, read.dst_va, read.len, MemoryPermission::WRITE) {
            return false;
        }
    }
    if let Some(write) = pending_write {
        write.is_domain = is_domain;
        if !validate_streaming_guest_range(kernel, write.src_va, write.len, MemoryPermission::READ)
        {
            return false;
        }
    }
    true
}

struct HandlerInvokeOutput {
    response: IpcResponse,
    gap_recorded: bool,
    pending_time_commit: Option<PendingTimeClockCommit>,
    pub(crate) pending_video: Option<PendingVideo>,
    pub(crate) pending_ro: Option<PendingRoOp>,
    pending_gpu_submit: Option<PendingGpuSubmit>,
    pending_multimedia_submit: Option<PendingMultimediaSubmit>,
    pending_tmem_reads: Vec<PendingTmemRead>,
    pending_audio_out_pcm: Vec<PendingAudioOutPcm>,
    pending_audren_update: Option<PendingAudrenUpdate>,
    pending_guest_writes: Vec<(GuestVAddr, Vec<u8>)>,
    pending_storage_read: Option<PendingStorageRead>,
    pending_storage_write: Option<PendingStorageWrite>,
    direct_storage_write_bytes: u64,
    pending_stop_request: Option<SessionStopRequest>,
    nvdrv_event: Option<NvdrvCallEvent>,
}

fn validate_streaming_guest_range(
    kernel: &KernelState,
    addr: GuestVAddr,
    len: usize,
    required: MemoryPermission,
) -> bool {
    if len == 0 {
        return true;
    }
    let pt = kernel.page_table();
    if !pt.has_mapped_regions() {
        return true;
    }
    let Ok(len_u64) = u64::try_from(len) else {
        return false;
    };
    pt.validate_mapped_permission(addr, ByteLen::new(len_u64), required)
        .is_ok()
}

enum StreamReadOutcome {
    Completed { bytes_read: usize },
    FsError(ResultCode),
    GuestWriteFault,
}

enum StreamWriteOutcome {
    Completed { bytes_written: usize },
    FsError(ResultCode),
    GuestReadFault,
}

fn stream_virtual_storage_read(
    storage: &dyn VirtualStorage,
    offset: u64,
    dst_va: GuestVAddr,
    len: usize,
    hle_mem: &mut dyn GuestMemoryAccess,
) -> StreamReadOutcome {
    let chunk_cap = len.min(STORAGE_STREAM_CHUNK_BYTES);
    let mut chunk = if chunk_cap == 0 {
        Vec::new()
    } else {
        vec![0u8; chunk_cap]
    };
    let mut done = 0usize;
    while done < len {
        let want = len.saturating_sub(done).min(chunk.len());
        let Some(buf) = chunk.get_mut(..want) else {
            return StreamReadOutcome::FsError(ResultCode::FS_INVALID_SIZE);
        };
        let Ok(done_u64) = u64::try_from(done) else {
            return StreamReadOutcome::FsError(ResultCode::FS_INVALID_SIZE);
        };
        let Some(cur_off) = offset.checked_add(done_u64) else {
            return StreamReadOutcome::FsError(ResultCode::FS_OUT_OF_RANGE);
        };
        if let Err(rc) = storage.read_at(cur_off, buf) {
            return StreamReadOutcome::FsError(rc);
        }
        let Some(cur_va) = dst_va.get().checked_add(done_u64) else {
            return StreamReadOutcome::GuestWriteFault;
        };
        if hle_mem
            .write_bytes(GuestVAddr::new(cur_va), WriterId::HleService(0), buf)
            .is_err()
        {
            return StreamReadOutcome::GuestWriteFault;
        }
        done = done.saturating_add(want);
    }
    StreamReadOutcome::Completed { bytes_read: done }
}

fn stream_sd_file_read(
    fs: &mut dyn VirtualSdFs,
    file_id: SdFileId,
    now_posix: i64,
    offset: u64,
    dst_va: GuestVAddr,
    len: usize,
    hle_mem: &mut dyn GuestMemoryAccess,
) -> StreamReadOutcome {
    fs.set_current_posix_secs(now_posix);
    let chunk_cap = len.min(STORAGE_STREAM_CHUNK_BYTES);
    let mut chunk = if chunk_cap == 0 {
        Vec::new()
    } else {
        vec![0u8; chunk_cap]
    };
    let mut done = 0usize;
    while done < len {
        let want = len.saturating_sub(done).min(chunk.len());
        let Some(buf) = chunk.get_mut(..want) else {
            return StreamReadOutcome::FsError(ResultCode::FS_INVALID_SIZE);
        };
        let Ok(done_u64) = u64::try_from(done) else {
            return StreamReadOutcome::FsError(ResultCode::FS_INVALID_SIZE);
        };
        let Some(cur_off) = offset.checked_add(done_u64) else {
            return StreamReadOutcome::FsError(ResultCode::FS_OUT_OF_RANGE);
        };
        let n = match fs.read_file(file_id, cur_off, buf) {
            Ok(0) => break,
            Ok(read_n) => read_n.min(want),
            Err(rc) => return StreamReadOutcome::FsError(rc),
        };
        let Some(written_slice) = buf.get(..n) else {
            return StreamReadOutcome::FsError(ResultCode::FS_INVALID_SIZE);
        };
        let Some(cur_va) = dst_va.get().checked_add(done_u64) else {
            return StreamReadOutcome::GuestWriteFault;
        };
        if hle_mem
            .write_bytes(
                GuestVAddr::new(cur_va),
                WriterId::HleService(0),
                written_slice,
            )
            .is_err()
        {
            return StreamReadOutcome::GuestWriteFault;
        }
        done = done.saturating_add(n);
        if n < want {
            break;
        }
    }
    StreamReadOutcome::Completed { bytes_read: done }
}

#[expect(
    clippy::too_many_arguments,
    reason = "pure Step 3 chunked file-write helper keeps IpcRouter borrow scopes disjoint"
)]
fn stream_sd_file_write(
    fs: &mut dyn VirtualSdFs,
    file_id: SdFileId,
    now_posix: i64,
    offset: u64,
    src_va: GuestVAddr,
    len: usize,
    flush: bool,
    hle_mem: &mut dyn GuestMemoryAccess,
) -> StreamWriteOutcome {
    fs.set_current_posix_secs(now_posix);
    let chunk_cap = len.min(STORAGE_STREAM_CHUNK_BYTES);
    let mut chunk = if chunk_cap == 0 {
        Vec::new()
    } else {
        vec![0u8; chunk_cap]
    };
    let mut done = 0usize;
    while done < len {
        let want = len.saturating_sub(done).min(chunk.len());
        let Some(buf) = chunk.get_mut(..want) else {
            return StreamWriteOutcome::FsError(ResultCode::FS_INVALID_SIZE);
        };
        let Ok(done_u64) = u64::try_from(done) else {
            return StreamWriteOutcome::FsError(ResultCode::FS_INVALID_SIZE);
        };
        let Some(cur_va) = src_va.get().checked_add(done_u64) else {
            return StreamWriteOutcome::GuestReadFault;
        };
        if hle_mem.read_bytes(GuestVAddr::new(cur_va), buf).is_err() {
            return StreamWriteOutcome::GuestReadFault;
        }
        let Some(cur_off) = offset.checked_add(done_u64) else {
            return StreamWriteOutcome::FsError(ResultCode::FS_OUT_OF_RANGE);
        };
        let next_done = done.saturating_add(want);
        let flush_now = flush && next_done == len;
        if let Err(rc) = fs.write_file(file_id, cur_off, buf, flush_now) {
            return StreamWriteOutcome::FsError(rc);
        }
        done = next_done;
    }
    StreamWriteOutcome::Completed {
        bytes_written: done,
    }
}

fn reencode_cmif_reply(
    result: ResultCode,
    raw_out: &[u8],
    is_domain: bool,
    max_bytes: usize,
) -> Result<Vec<u8>, ResultCode> {
    wire::build_cmif_response_with_max_bytes(
        &CmifResponseSpec {
            result,
            raw_out,
            copy_handles: &[],
            move_handles: &[],
            domain_out_objects: if is_domain { Some(&[]) } else { None },
        },
        max_bytes,
    )
    .map_err(WireError::to_result_code)
}

#[derive(Default)]
struct MaterializedOutObjects {
    copy_handles_out: Vec<u32>,
    move_handles_out: Vec<u32>,
    domain_out_objects: Vec<u32>,
    created_guest_handles: Vec<GuestHandle>,
    created_domain_objects: Vec<(KernelObjectHandle, DomainObjectId)>,
}

struct ResolvedIncomingHandles<'a> {
    caller_pid: Option<u64>,
    copy_handles: Vec<ResolvedHandle>,
    move_handles: &'a [u32],
}

fn resolve_incoming_handles<'a>(
    kernel: &KernelState,
    hd: Option<&'a HandleDescriptor>,
) -> Result<ResolvedIncomingHandles<'a>, ResultCode> {
    let Some(hd) = hd else {
        return Ok(ResolvedIncomingHandles {
            caller_pid: None,
            copy_handles: Vec::new(),
            move_handles: &[],
        });
    };
    let caller_pid = if hd.send_pid { hd.pid } else { None };
    let mut copy_handles = Vec::with_capacity(hd.copy_handles.len());
    for &raw_h in &hd.copy_handles {
        let h = kernel
            .handle_table()
            .resolve(raw_h)
            .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?;
        copy_handles.push(h);
    }
    Ok(ResolvedIncomingHandles {
        caller_pid,
        copy_handles,
        move_handles: &hd.move_handles,
    })
}

fn encode_service_response(
    is_tipc: bool,
    cmd_id: u32,
    is_domain: bool,
    result: ResultCode,
    raw_out: &[u8],
    materialized: &MaterializedOutObjects,
    max_response_bytes: usize,
) -> Result<Vec<u8>, WireError> {
    if is_tipc {
        let cmd_type = u16::try_from(cmd_id).map_or(CommandType::Invalid, CommandType::Tipc);
        wire::build_tipc_response_with_type_and_max_bytes(
            cmd_type,
            &TipcResponseSpec {
                result,
                raw_out,
                copy_handles: &materialized.copy_handles_out,
                move_handles: &materialized.move_handles_out,
            },
            max_response_bytes,
        )
    } else {
        wire::build_cmif_response_with_max_bytes(
            &CmifResponseSpec {
                result,
                raw_out,
                copy_handles: &materialized.copy_handles_out,
                move_handles: &materialized.move_handles_out,
                domain_out_objects: if is_domain {
                    Some(&materialized.domain_out_objects)
                } else {
                    None
                },
            },
            max_response_bytes,
        )
    }
}

fn collect_out_buffers_b(
    descriptors: &[BufferDescriptorABW],
    outputs: Vec<(usize, Vec<u8>)>,
    diag: &mut IpcDiagStats,
) -> Vec<(GuestVAddr, Vec<u8>)> {
    let mut out = Vec::with_capacity(outputs.len());
    for (idx, mut data) in outputs {
        if let Some(desc) = descriptors.get(idx) {
            // Each service enforces its own output bound (large storage/file reads stream via
            // `PendingStorageRead` in `<= 2 MiB` chunks). Cap to the guest descriptor's declared
            // size and count any truncation in `IpcDiagStats::out_buffer_b_truncations`.
            let cap = usize::try_from(desc.size).unwrap_or(usize::MAX);
            if data.len() > cap {
                diag.out_buffer_b_truncations = diag.out_buffer_b_truncations.saturating_add(1);
            }
            data.truncate(cap);
            if !data.is_empty() {
                let written = u64::try_from(data.len()).unwrap_or(u64::MAX);
                diag.max_out_buffer_b_bytes = diag.max_out_buffer_b_bytes.max(written);
                out.push((GuestVAddr::new(desc.address), data));
            }
        }
    }
    out
}

fn collect_out_buffers_c(
    descriptors: &[BufferDescriptorC],
    outputs: Vec<(usize, Vec<u8>)>,
    diag: &mut IpcDiagStats,
) -> Vec<(GuestVAddr, Vec<u8>)> {
    let mut out = Vec::with_capacity(outputs.len());
    for (idx, mut data) in outputs {
        if let Some(desc) = descriptors.get(idx) {
            let cap = usize::from(desc.size).min(MAX_BUFFER_COPY_BYTES_PER_DESC);
            if data.len() > cap {
                diag.out_buffer_c_truncations = diag.out_buffer_c_truncations.saturating_add(1);
            }
            data.truncate(cap);
            if !data.is_empty() {
                out.push((GuestVAddr::new(desc.address), data));
            }
        }
    }
    out
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "unit tests use direct arithmetic and multi-step end-to-end IPC fixtures"
)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{
        GuestAccessError, GuestMemoryAccess, KernelZeroKind, MappingEpochClock,
    };
    use viberden_types::{ByteLen, GuestVAddr, TitleId, WriterId};

    use super::*;
    use crate::handle_table::{PSEUDO_HANDLE_CURRENT_PROCESS, ResolvedHandle};
    use crate::ipc::sm::encode_service_name;
    use crate::memory_types::{AddressSpaceKind, RegionBounds};
    use crate::page_table::{HOS_ASLR_START_39, PageTableConfig};
    use crate::svc::{KernelConfig, KernelState, SvcEffect, SvcPayload, SvcRequest};

    // -------------------------------------------------------------------------
    // Test helpers: mock GuestMemoryAccess, KernelState fixture, test handlers
    // -------------------------------------------------------------------------

    struct MockGuestMem {
        bytes: BTreeMap<u64, u8>,
        fail_read_addr: Option<u64>,
        fail_write_addr: Option<u64>,
        last_writer: Option<WriterId>,
    }

    impl MockGuestMem {
        fn new() -> Self {
            Self {
                bytes: BTreeMap::new(),
                fail_read_addr: None,
                fail_write_addr: None,
                last_writer: None,
            }
        }

        fn write_raw(&mut self, addr: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                self.bytes.insert(addr + u64::try_from(i).unwrap(), b);
            }
        }

        fn read_raw(&self, addr: u64, len: usize) -> Vec<u8> {
            (0..len)
                .map(|i| {
                    self.bytes
                        .get(&(addr + u64::try_from(i).unwrap()))
                        .copied()
                        .unwrap_or(0)
                })
                .collect()
        }
    }

    impl GuestMemoryAccess for MockGuestMem {
        fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            let base = addr.get();
            if self.fail_read_addr == Some(base) {
                return Err(GuestAccessError::Unmapped {
                    addr,
                    len: ByteLen::new(u64::try_from(dst.len()).unwrap()),
                });
            }
            for (i, byte) in dst.iter_mut().enumerate() {
                *byte = self
                    .bytes
                    .get(&(base + u64::try_from(i).unwrap()))
                    .copied()
                    .unwrap_or(0);
            }
            Ok(())
        }

        fn write_bytes(
            &mut self,
            addr: GuestVAddr,
            writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            self.last_writer = Some(writer);
            let base = addr.get();
            if self.fail_write_addr == Some(base) {
                return Err(GuestAccessError::PermissionDenied {
                    addr,
                    len: ByteLen::new(u64::try_from(src.len()).unwrap()),
                });
            }
            for (i, &b) in src.iter().enumerate() {
                self.bytes.insert(base + u64::try_from(i).unwrap(), b);
            }
            Ok(())
        }

        fn zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
        ) -> Result<(), GuestAccessError> {
            let zeros = vec![0u8; usize::try_from(len.get()).unwrap()];
            self.write_bytes(addr, writer, &zeros)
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

    fn make_kernel() -> (KernelState, KernelObjectHandle) {
        let config = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x20_0000),
                ),
                max_regions: 256,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: 512,
            max_threads: 32,
            program_id: TitleId::new(0x0100_0000_0000_1234),
            process_id: 0x0000_0000_0000_0042,
        };
        let mut kernel = KernelState::new(config, MappingEpochClock::new()).expect("kernel");
        kernel
            .register_named_port("sm:", 64)
            .expect("register sm: port");
        let caller = kernel
            .create_event_object(false)
            .expect("dummy caller object");
        (kernel, caller)
    }

    fn write_word(buf: &mut [u8; IPC_BUFFER_SIZE], idx: usize, val: u32) {
        let off = idx * 4;
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn read_word(buf: &[u8], idx: usize) -> u32 {
        let off = idx * 4;
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn build_cmif_req(
        cmd_type: CommandType,
        send_pid: bool,
        copy_handles: &[u32],
        buf_x: &[BufferDescriptorX],
        buf_a: &[BufferDescriptorABW],
        buf_b: &[BufferDescriptorABW],
        buf_c: &[BufferDescriptorC],
        domain_hdr: Option<CmifDomainInHeader>,
        cmd_id: u32,
        raw_in: &[u8],
    ) -> [u8; IPC_BUFFER_SIZE] {
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let has_hd = send_pid || !copy_handles.is_empty();
        let mut w = 2usize;
        if has_hd {
            let hw = u32::from(send_pid) | (u32::try_from(copy_handles.len()).unwrap() << 1);
            write_word(&mut buf, w, hw);
            w += 1;
            if send_pid {
                // Guest writes bogus PID; kernel must overwrite with kernel.process_id().
                write_word(&mut buf, w, 0xDEAD_BEEF);
                write_word(&mut buf, w + 1, 0xCAFE_BABE);
                w += 2;
            }
            for &ch in copy_handles {
                write_word(&mut buf, w, ch);
                w += 1;
            }
        }
        for &x in buf_x {
            let enc = x.encode();
            write_word(&mut buf, w, enc[0]);
            write_word(&mut buf, w + 1, enc[1]);
            w += 2;
        }
        for &a in buf_a {
            let enc = a.encode();
            write_word(&mut buf, w, enc[0]);
            write_word(&mut buf, w + 1, enc[1]);
            write_word(&mut buf, w + 2, enc[2]);
            w += 3;
        }
        for &b in buf_b {
            let enc = b.encode();
            write_word(&mut buf, w, enc[0]);
            write_word(&mut buf, w + 1, enc[1]);
            write_word(&mut buf, w + 2, enc[2]);
            w += 3;
        }

        let unaligned = w;
        let aligned = (unaligned + 3) & !3;
        let mut cur = aligned;
        if let Some(dh) = domain_hdr {
            let enc = dh.encode();
            buf[cur * 4..cur * 4 + 16].copy_from_slice(&enc);
            cur += 4;
            if dh.command == CmifDomainCommand::SendMessage {
                let sfci = CmifInHeader {
                    magic: CMIF_IN_MAGIC,
                    version: 0,
                    cmd_id,
                    token: 0,
                }
                .encode();
                buf[cur * 4..cur * 4 + 16].copy_from_slice(&sfci);
                cur += 4;
                buf[cur * 4..cur * 4 + raw_in.len()].copy_from_slice(raw_in);
                cur += raw_in.len().div_ceil(4);
            }
        } else {
            let sfci = CmifInHeader {
                magic: CMIF_IN_MAGIC,
                version: 0,
                cmd_id,
                token: 0,
            }
            .encode();
            buf[cur * 4..cur * 4 + 16].copy_from_slice(&sfci);
            cur += 4;
            buf[cur * 4..cur * 4 + raw_in.len()].copy_from_slice(raw_in);
            cur += raw_in.len().div_ceil(4);
        }

        let data_words = u16::try_from(cur - unaligned).unwrap();
        let c_flags = match buf_c.len() {
            0 => BufferCFlags::Disabled,
            1 => BufferCFlags::Single,
            n => BufferCFlags::Multi(u8::try_from(n).unwrap()),
        };
        let hdr = CommandHeader {
            command_type: cmd_type,
            num_buf_x: u8::try_from(buf_x.len()).unwrap(),
            num_buf_a: u8::try_from(buf_a.len()).unwrap(),
            num_buf_b: u8::try_from(buf_b.len()).unwrap(),
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: c_flags,
            enable_handle_descriptor: has_hd,
        }
        .encode();
        write_word(&mut buf, 0, hdr[0]);
        write_word(&mut buf, 1, hdr[1]);

        let mut c_cur = unaligned + usize::from(data_words);
        for &c in buf_c {
            let enc = c.encode();
            write_word(&mut buf, c_cur, enc[0]);
            write_word(&mut buf, c_cur + 1, enc[1]);
            c_cur += 2;
        }
        buf
    }

    fn build_tipc_req(tipc_cmd_id: u16, send_pid: bool, raw_in: &[u8]) -> [u8; IPC_BUFFER_SIZE] {
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let mut w = 2usize;
        if send_pid {
            write_word(&mut buf, w, 1);
            write_word(&mut buf, w + 1, 0);
            write_word(&mut buf, w + 2, 0);
            w += 3;
        }
        let start = w * 4;
        buf[start..start + raw_in.len()].copy_from_slice(raw_in);
        let data_words = u16::try_from(raw_in.len().div_ceil(4)).unwrap();
        let hdr = CommandHeader {
            command_type: CommandType::Tipc(tipc_cmd_id),
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: send_pid,
        }
        .encode();
        write_word(&mut buf, 0, hdr[0]);
        write_word(&mut buf, 1, hdr[1]);
        buf
    }

    /// Reads `(result_code, raw_out_slice, move_handles, domain_out_ids)` from a CMIF response.
    fn decode_cmif_resp(buf: &[u8], is_domain: bool) -> (ResultCode, Vec<u8>, Vec<u32>, Vec<u32>) {
        let hdr = CommandHeader::decode(read_word(buf, 0), read_word(buf, 1)).expect("hdr");
        let mut w = 2usize;
        let mut move_handles = Vec::new();
        if hdr.enable_handle_descriptor {
            let hw = read_word(buf, w);
            w += 1;
            let send_pid = (hw & 1) != 0;
            let num_copy = usize::try_from((hw >> 1) & 0xF).unwrap();
            let num_move = usize::try_from((hw >> 5) & 0xF).unwrap();
            if send_pid {
                w += 2;
            }
            w += num_copy;
            for _ in 0..num_move {
                move_handles.push(read_word(buf, w));
                w += 1;
            }
        }
        let aligned = (w + 3) & !3;
        let mut cur = aligned;
        let num_dom_out = if is_domain {
            let n = usize::try_from(read_word(buf, cur)).unwrap();
            cur += 4;
            n
        } else {
            0
        };
        assert_eq!(read_word(buf, cur), CMIF_OUT_MAGIC);
        let result = ResultCode::from_raw(read_word(buf, cur + 2));
        cur += 4;
        let pre_pad = aligned - w;
        let post_pad = CMIF_PADDING_WORDS - pre_pad;
        let raw_end_word = w + usize::from(hdr.data_words) - post_pad - num_dom_out;
        let raw_out = buf[cur * 4..raw_end_word * 4].to_vec();
        let mut dom_ids = Vec::new();
        for i in 0..num_dom_out {
            dom_ids.push(read_word(buf, raw_end_word + i));
        }
        (result, raw_out, move_handles, dom_ids)
    }

    /// Reads `(result_code, move_handles)` from a TIPC response.
    fn decode_tipc_resp(buf: &[u8]) -> (ResultCode, Vec<u32>) {
        let hdr = CommandHeader::decode(read_word(buf, 0), read_word(buf, 1)).expect("hdr");
        let mut w = 2usize;
        let mut move_handles = Vec::new();
        if hdr.enable_handle_descriptor {
            let hw = read_word(buf, w);
            w += 1;
            let num_copy = usize::try_from((hw >> 1) & 0xF).unwrap();
            let num_move = usize::try_from((hw >> 5) & 0xF).unwrap();
            w += num_copy;
            for _ in 0..num_move {
                move_handles.push(read_word(buf, w));
                w += 1;
            }
        }
        let result = ResultCode::from_raw(read_word(buf, w));
        (result, move_handles)
    }

    /// Test handler tracking `on_close` count, supporting sub-interface creation, buffer echo,
    /// multi-session creation, and `copy_handle` inspection.
    struct TrackedHandler {
        name: &'static str,
        close_count: Arc<AtomicU32>,
        child_close_count: Arc<AtomicU32>,
        ptr_buf_size: u16,
    }

    const TRACKED_CMDS: &[ServiceCmdMeta] = &[
        ServiceCmdMeta {
            cmd_id: 1,
            name: "Ping",
            status: ServiceCmdStatus::Implemented,
        },
        ServiceCmdMeta {
            cmd_id: 2,
            name: "CreateChild",
            status: ServiceCmdStatus::Implemented,
        },
        ServiceCmdMeta {
            cmd_id: 3,
            name: "CreateTwoSessionsAndChild",
            status: ServiceCmdStatus::Implemented,
        },
        ServiceCmdMeta {
            cmd_id: 4,
            name: "EchoBuffers",
            status: ServiceCmdStatus::Implemented,
        },
        ServiceCmdMeta {
            cmd_id: 5,
            name: "InspectCopyHandles",
            status: ServiceCmdStatus::Implemented,
        },
    ];

    impl ServiceHandler for TrackedHandler {
        fn service_name(&self) -> &'static str {
            self.name
        }

        fn interface_name(&self) -> &'static str {
            "test::ITracked"
        }

        fn command_table(&self) -> &'static [ServiceCmdMeta] {
            TRACKED_CMDS
        }

        fn pointer_buffer_size(&self) -> u16 {
            self.ptr_buf_size
        }

        fn handle_request(
            &mut self,
            _ctx: &mut IpcContext<'_>,
            req: &IpcRequest<'_>,
        ) -> IpcResponse {
            match req.cmd_id {
                // Ping: returns caller_pid (or 0) + 0x11223344
                1 => {
                    let mut out = Vec::new();
                    out.extend_from_slice(&0x1122_3344u32.to_le_bytes());
                    out.extend_from_slice(&req.caller_pid.unwrap_or(0).to_le_bytes());
                    IpcResponse::ok_raw(out)
                }
                // CreateChild: returns 1 OutObject::Interface (domain object or session)
                2 => IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(Self {
                        name: "child",
                        close_count: Arc::clone(&self.child_close_count),
                        child_close_count: Arc::clone(&self.child_close_count),
                        ptr_buf_size: 0x400,
                    }))],
                    always_move_handles: false,
                },
                // CreateTwoSessionsAndChild: 2 move sessions (via always_move_handles or plain)
                // plus B buffer write so step-3 writeback can fail and trigger rollback.
                3 => {
                    let always_move = req.raw_in.first().copied().unwrap_or(0) != 0;
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: vec![(0, vec![0xAA; 8])],
                        out_buffers_c: Vec::new(),
                        out_objects: vec![
                            OutObject::Interface(Box::new(Self {
                                name: "child-a",
                                close_count: Arc::clone(&self.child_close_count),
                                child_close_count: Arc::clone(&self.child_close_count),
                                ptr_buf_size: 0x400,
                            })),
                            OutObject::Interface(Box::new(Self {
                                name: "child-b",
                                close_count: Arc::clone(&self.child_close_count),
                                child_close_count: Arc::clone(&self.child_close_count),
                                ptr_buf_size: 0x400,
                            })),
                        ],
                        always_move_handles: always_move,
                    }
                }
                // EchoBuffers: copies A[0] -> B[0] and X[0] -> C[0].
                4 => {
                    let mut resp = IpcResponse::ok();
                    if let Some(a0) = req.buffers_a.first() {
                        resp.out_buffers_b.push((0, a0.clone()));
                    }
                    if let Some(x0) = req.buffers_x.first() {
                        resp.out_buffers_c.push((0, x0.clone()));
                    }
                    resp
                }
                // InspectCopyHandles: encodes 1 if first copy_handle is CurrentProcess, 2 if Object.
                5 => {
                    let tag: u32 = match req.copy_handles.first() {
                        Some(ResolvedHandle::CurrentProcess) => 1,
                        Some(ResolvedHandle::Object(_)) => 2,
                        Some(ResolvedHandle::CurrentThread) => 3,
                        None => 0,
                    };
                    IpcResponse::ok_raw(tag.to_le_bytes().to_vec())
                }
                _ => IpcResponse::err(ResultCode::HIPC_NOT_SUPPORTED),
            }
        }

        fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
            self.close_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn connect_sm(
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        router: &mut IpcRouter,
    ) -> (GuestHandle, KernelObjectHandle) {
        let resp = kernel.dispatch_svc(
            caller,
            SvcRequest::ConnectToNamedPort {
                name: String::from("sm:"),
            },
            None,
        );
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let SvcPayload::Handle(gh) = resp.payload else {
            panic!("expected session handle");
        };
        let SvcEffect::SessionConnected { session, port_name } = resp.effect else {
            panic!("expected SessionConnected effect");
        };
        assert_eq!(port_name, "sm:");
        router
            .attach_port_session(session, &port_name)
            .expect("attach_port_session");
        (gh, session)
    }

    // -------------------------------------------------------------------------
    // §7.2(2): Refcounted arenas, domain conversion, Clone, CopyFromCurrentDomain,
    //          Close/TipcClose, and copy_handles resolution
    // -------------------------------------------------------------------------

    #[test]
    fn domain_convert_send_close_virtual_handle_and_already_converted_error() {
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x1000_0000);

        let root_closes = Arc::new(AtomicU32::new(0));
        let child_closes = Arc::new(AtomicU32::new(0));
        let sess = kernel.create_ipc_session("test").expect("sess");
        let _gh = kernel.insert_ipc_handle(sess).expect("gh");
        router
            .registry_mut()
            .register("test", {
                let rc = Arc::clone(&root_closes);
                let cc = Arc::clone(&child_closes);
                move || {
                    Box::new(TrackedHandler {
                        name: "test",
                        close_count: Arc::clone(&rc),
                        child_close_count: Arc::clone(&cc),
                        ptr_buf_size: 0x600,
                    })
                }
            })
            .expect("register");
        router
            .attach_port_session(sess, "test")
            .expect("attach_port_session");

        // QueryPointerBufferSize (Control 3) returns custom 0x600.
        let q_req = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            3,
            &[],
        );
        mem.write_raw(tls_va.get(), &q_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, raw, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(u16::from_le_bytes([raw[0], raw[1]]), 0x600);

        // ConvertCurrentObjectToDomain (Control 0) -> object_id = 1.
        let conv = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, raw, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 1);

        // Second ConvertCurrentObjectToDomain fails closed with HIPC_DOMAIN_ALREADY_CONVERTED.
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::HIPC_DOMAIN_ALREADY_CONVERTED);

        // Domain SendMessage cmd 2 -> creates child virtual object (object_id = 2).
        let create_child = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::SendMessage,
                input_object_count: 0,
                data_payload_size: 16,
                object_id: 1,
            }),
            2,
            &[],
        );
        mem.write_raw(tls_va.get(), &create_child);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, _, dom_out) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), true);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(dom_out, vec![2]);

        // CloseVirtualHandle on child (object_id = 2) invokes on_close once.
        let close_child = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::CloseVirtualHandle,
                input_object_count: 0,
                data_payload_size: 0,
                object_id: 2,
            }),
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &close_child);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        assert_eq!(child_closes.load(Ordering::SeqCst), 1);
        assert_eq!(root_closes.load(Ordering::SeqCst), 0);

        // Subsequent SendMessage to closed virtual object_id = 2 fails closed.
        let ping_closed = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::SendMessage,
                input_object_count: 0,
                data_payload_size: 16,
                object_id: 2,
            }),
            1,
            &[],
        );
        mem.write_raw(tls_va.get(), &ping_closed);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), true);
        assert_eq!(rc, ResultCode::CMIF_TARGET_NOT_FOUND);
    }

    #[test]
    fn clone_current_object_and_copy_from_domain_refcount_lifetime() {
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x2000_0000);

        let root_closes = Arc::new(AtomicU32::new(0));
        let child_closes = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("test", {
                let rc = Arc::clone(&root_closes);
                let cc = Arc::clone(&child_closes);
                move || {
                    Box::new(TrackedHandler {
                        name: "test",
                        close_count: Arc::clone(&rc),
                        child_close_count: Arc::clone(&cc),
                        ptr_buf_size: DEFAULT_POINTER_BUFFER_SIZE,
                    })
                }
            })
            .expect("register");

        let sess1 = kernel.create_ipc_session("test").expect("sess1");
        let _gh1 = kernel.insert_ipc_handle(sess1).expect("gh1");
        router
            .attach_port_session(sess1, "test")
            .expect("attach_port_session");

        // CloneCurrentObject (Control 2) and CloneCurrentObjectEx (Control 4).
        let clone_req = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            2,
            &[],
        );
        mem.write_raw(tls_va.get(), &clone_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess1, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, moves, _) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(moves.len(), 1);
        let ResolvedHandle::Object(sess2) = kernel
            .handle_table()
            .resolve(moves[0])
            .expect("resolve clone")
        else {
            panic!("expected Object");
        };

        // Close original session -> clone remains active, on_close NOT called yet!
        router.reclaim_session(&mut kernel, sess1);
        assert_eq!(root_closes.load(Ordering::SeqCst), 0);

        // Convert clone sess2 to domain, allocate child object_id = 2, then CopyFromCurrentDomain.
        let conv = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess2, &mut mem),
            ResultCode::SUCCESS
        );
        let create_child = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::SendMessage,
                input_object_count: 0,
                data_payload_size: 16,
                object_id: 1,
            }),
            2,
            &[],
        );
        mem.write_raw(tls_va.get(), &create_child);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess2, &mut mem),
            ResultCode::SUCCESS
        );

        // CopyFromCurrentDomain (Control 1) for object_id = 2.
        let copy_req = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &2u32.to_le_bytes(),
        );
        mem.write_raw(tls_va.get(), &copy_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess2, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, moves, _) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        let ResolvedHandle::Object(copied_child_sess) = kernel
            .handle_table()
            .resolve(moves[0])
            .expect("resolve copy")
        else {
            panic!("expected Object");
        };

        // CloseVirtualHandle on object_id = 2 in domain -> copied session still holds refcount 1!
        let close_vh = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::CloseVirtualHandle,
                input_object_count: 0,
                data_payload_size: 0,
                object_id: 2,
            }),
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &close_vh);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess2, &mut mem),
            ResultCode::SUCCESS
        );
        assert_eq!(child_closes.load(Ordering::SeqCst), 0);

        // Copied child session still responds to Ping!
        let ping = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &[],
        );
        mem.write_raw(tls_va.get(), &ping);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, copied_child_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, raw, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(raw[0..4].try_into().unwrap()),
            0x1122_3344
        );

        // Closing copied_child_sess fires child on_close once; closing sess2 fires root on_close once.
        router.reclaim_session(&mut kernel, copied_child_sess);
        assert_eq!(child_closes.load(Ordering::SeqCst), 1);
        router.reclaim_session(&mut kernel, sess2);
        assert_eq!(root_closes.load(Ordering::SeqCst), 1);
        assert_eq!(router.live_handler_count(), 0);
        assert_eq!(router.live_domain_count(), 0);
    }

    #[test]
    fn close_and_tipc_close_fire_single_on_close_preserve_tls_and_stay_idempotent() {
        for raw_cmd in [2u32, 15u32] {
            let (mut kernel, caller) = make_kernel();
            let mut router = IpcRouter::new().expect("router");
            let mut mem = MockGuestMem::new();
            let tls_va = GuestVAddr::new(0x3000_0000);

            let closes = Arc::new(AtomicU32::new(0));
            router
                .registry_mut()
                .register("test", {
                    let c = Arc::clone(&closes);
                    move || {
                        Box::new(TrackedHandler {
                            name: "test",
                            close_count: Arc::clone(&c),
                            child_close_count: Arc::clone(&c),
                            ptr_buf_size: DEFAULT_POINTER_BUFFER_SIZE,
                        })
                    }
                })
                .expect("register");

            let sess = kernel.create_ipc_session("test").expect("sess");
            let gh = kernel.insert_ipc_handle(sess).expect("gh");
            router
                .attach_port_session(sess, "test")
                .expect("attach_port_session");

            // Sentinel pattern in TLS beyond words 0..2 must remain untouched.
            let mut tls = [0x5Au8; IPC_BUFFER_SIZE];
            write_word(&mut tls, 0, raw_cmd);
            write_word(&mut tls, 1, 0);
            mem.write_raw(tls_va.get(), &tls);

            let rc = router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem);
            assert_eq!(rc, ResultCode::KERNEL_SESSION_CLOSED);
            assert_eq!(closes.load(Ordering::SeqCst), 1);
            // TLS was not overwritten.
            assert_eq!(mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), tls.to_vec());

            // Subsequent svcCloseHandle -> SessionClosed -> reclaim_session is idempotent (still 1).
            let close_resp =
                kernel.dispatch_svc(caller, SvcRequest::CloseHandle { handle: gh.raw() }, None);
            assert_eq!(close_resp.result, ResultCode::SUCCESS);
            if let SvcEffect::SessionClosed { session } = close_resp.effect {
                router.reclaim_session(&mut kernel, session);
            }
            assert_eq!(closes.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn copy_handles_resolve_pseudo_process_and_reject_invalid_before_handler() {
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x4000_0000);

        let closes = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("test", {
                let c = Arc::clone(&closes);
                move || {
                    Box::new(TrackedHandler {
                        name: "test",
                        close_count: Arc::clone(&c),
                        child_close_count: Arc::clone(&c),
                        ptr_buf_size: DEFAULT_POINTER_BUFFER_SIZE,
                    })
                }
            })
            .expect("register");
        let sess = kernel.create_ipc_session("test").expect("sess");
        let _gh = kernel.insert_ipc_handle(sess).expect("gh");
        router
            .attach_port_session(sess, "test")
            .expect("attach_port_session");

        // PSEUDO_HANDLE_CURRENT_PROCESS (0xFFFF_8001) resolves to ResolvedHandle::CurrentProcess.
        let valid_req = build_cmif_req(
            CommandType::Request,
            false,
            &[PSEUDO_HANDLE_CURRENT_PROCESS],
            &[],
            &[],
            &[],
            &[],
            None,
            5,
            &[],
        );
        mem.write_raw(tls_va.get(), &valid_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, raw, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 1);

        // Invalid/stale copy handle fails closed with KERNEL_INVALID_HANDLE before handler.
        let bad_req = build_cmif_req(
            CommandType::Request,
            false,
            &[0x1234_5678],
            &[],
            &[],
            &[],
            &[],
            None,
            5,
            &[],
        );
        mem.write_raw(tls_va.get(), &bad_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_INVALID_HANDLE
        );
    }

    // -------------------------------------------------------------------------
    // §7.2(3): sm: CMIF + TIPC end-to-end
    // -------------------------------------------------------------------------

    #[test]
    fn sm_cmif_and_tipc_initialize_get_service_register_order_and_detach() {
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x5000_0000);

        let dummy_closes = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("hid", {
                let c = Arc::clone(&dummy_closes);
                move || {
                    Box::new(TrackedHandler {
                        name: "hid",
                        close_count: Arc::clone(&c),
                        child_close_count: Arc::clone(&c),
                        ptr_buf_size: DEFAULT_POINTER_BUFFER_SIZE,
                    })
                }
            })
            .expect("register hid");

        let (_sm_gh, sm_sess) = connect_sm(&mut kernel, caller, &mut router);

        // 1. GetService before Initialize -> SM_INVALID_CLIENT (CMIF: no move handle).
        let hid_name = encode_service_name("hid").expect("hid");
        let get_hid = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &hid_name,
        );
        mem.write_raw(tls_va.get(), &get_hid);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, moves, _) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SM_INVALID_CLIENT);
        assert_eq!(moves, Vec::<u32>::new());

        // 2. Initialize without send_pid -> SM_INVALID_CLIENT.
        let init_no_pid = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &0u64.to_le_bytes(),
        );
        mem.write_raw(tls_va.get(), &init_no_pid);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SM_INVALID_CLIENT);

        // 3. Initialize WITH send_pid -> SUCCESS.
        let init_pid = build_cmif_req(
            CommandType::Request,
            true,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &0u64.to_le_bytes(),
        );
        mem.write_raw(tls_va.get(), &init_pid);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);

        // 4. CMIF GetService("hid") -> SUCCESS + valid move handle.
        mem.write_raw(tls_va.get(), &get_hid);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, moves, _) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(moves.len(), 1);
        assert_ne!(moves[0], 0);

        // 5. CMIF GetService("missing") -> SM_NOT_REGISTERED, no move handle, records MissingService.
        let missing_name = encode_service_name("missing").expect("missing");
        let get_missing_cmif = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &missing_name,
        );
        mem.write_raw(tls_va.get(), &get_missing_cmif);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, moves, _) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SM_NOT_REGISTERED);
        assert_eq!(moves, Vec::<u32>::new());
        assert!(
            router
                .gaps()
                .get(&ServiceGapKey {
                    service_name: String::from("missing"),
                    cmd_id: 0,
                    gap_kind: ServiceGapKind::MissingService,
                })
                .is_some()
        );

        // 6. TIPC GetService("missing") -> SM_NOT_REGISTERED + MoveHandle(0)!
        let get_missing_tipc = build_tipc_req(1, false, &missing_name);
        mem.write_raw(tls_va.get(), &get_missing_tipc);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, moves) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::SM_NOT_REGISTERED);
        assert_eq!(moves, vec![0]);

        // 7. TIPC GetService("hid") -> SUCCESS + non-zero MoveHandle.
        let get_hid_tipc = build_tipc_req(1, false, &hid_name);
        mem.write_raw(tls_va.get(), &get_hid_tipc);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, moves) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(moves.len(), 1);
        assert_ne!(moves[0], 0);

        // 8. RegisterService distinct ABI order:
        //    CMIF: (name, is_light=1, max_sessions=17)
        let mut cmif_reg_raw = Vec::new();
        cmif_reg_raw.extend_from_slice(&encode_service_name("dyn:cmf").expect("name"));
        cmif_reg_raw.extend_from_slice(&1u32.to_le_bytes());
        cmif_reg_raw.extend_from_slice(&17u32.to_le_bytes());
        let reg_cmif = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            2,
            &cmif_reg_raw,
        );
        mem.write_raw(tls_va.get(), &reg_cmif);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        assert_eq!(
            router.registry().dynamic_service_info("dyn:cmf"),
            Some(DynamicServiceInfo {
                is_light: true,
                max_sessions: 17,
            })
        );

        //    TIPC: (name, max_sessions=23, is_light=1)
        let mut tipc_reg_raw = Vec::new();
        tipc_reg_raw.extend_from_slice(&encode_service_name("dyn:tpc").expect("name"));
        tipc_reg_raw.extend_from_slice(&23u32.to_le_bytes());
        tipc_reg_raw.extend_from_slice(&1u32.to_le_bytes());
        let reg_tipc = build_tipc_req(2, false, &tipc_reg_raw);
        mem.write_raw(tls_va.get(), &reg_tipc);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(
            router.registry().dynamic_service_info("dyn:tpc"),
            Some(DynamicServiceInfo {
                is_light: true,
                max_sessions: 23,
            })
        );

        // Duplicate RegisterService fails with SM_ALREADY_REGISTERED.
        mem.write_raw(tls_va.get(), &reg_tipc);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::SM_ALREADY_REGISTERED);

        // UnregisterService removes dyn:tpc; second call returns SM_NOT_REGISTERED.
        let unreg_tipc = build_tipc_req(3, false, &encode_service_name("dyn:tpc").expect("name"));
        mem.write_raw(tls_va.get(), &unreg_tipc);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::SUCCESS);
        mem.write_raw(tls_va.get(), &unreg_tipc);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::SM_NOT_REGISTERED);

        // DetachClient (cmd 4) resets initialized = false.
        let detach = build_tipc_req(4, false, &[]);
        mem.write_raw(tls_va.get(), &detach);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        mem.write_raw(tls_va.get(), &get_hid_tipc);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, moves) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::SM_INVALID_CLIENT);
        assert_eq!(moves, vec![0]);
    }

    // -------------------------------------------------------------------------
    // §7.2(5): Lock-free 3-step handoff, A/X/B/C echo, read failure, and atomic
    //          Step-3 rollback of multiple KClientSessions AND domain objects
    // -------------------------------------------------------------------------

    #[test]
    fn lock_free_handoff_echoes_xabc_buffers_and_enforces_copy_limits() {
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x6000_0000);
        let va_pointer_x = 0x6001_0000u64;
        let va_send_a = 0x6002_0000u64;
        let va_recv_b = 0x6003_0000u64;
        let va_recv_c = 0x6004_0000u64;

        let closes = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("echo", {
                let c = Arc::clone(&closes);
                move || {
                    Box::new(TrackedHandler {
                        name: "echo",
                        close_count: Arc::clone(&c),
                        child_close_count: Arc::clone(&c),
                        ptr_buf_size: DEFAULT_POINTER_BUFFER_SIZE,
                    })
                }
            })
            .expect("register");
        let sess = kernel.create_ipc_session("echo").expect("sess");
        let _gh = kernel.insert_ipc_handle(sess).expect("gh");
        router
            .attach_port_session(sess, "echo")
            .expect("attach_port_session");

        mem.write_raw(va_pointer_x, b"hello-X!");
        mem.write_raw(va_send_a, b"world-A!");

        let req = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[BufferDescriptorX {
                counter: 0,
                address: va_pointer_x,
                size: 8,
            }],
            &[BufferDescriptorABW {
                address: va_send_a,
                size: 8,
                flags: 0,
            }],
            &[BufferDescriptorABW {
                address: va_recv_b,
                size: 8,
                flags: 0,
            }],
            &[BufferDescriptorC {
                address: va_recv_c,
                size: 8,
            }],
            None,
            4,
            &[],
        );
        mem.write_raw(tls_va.get(), &req);

        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        assert_eq!(mem.last_writer, Some(WriterId::HleService(0)));
        assert_eq!(mem.read_raw(va_recv_b, 8), b"world-A!");
        assert_eq!(mem.read_raw(va_recv_c, 8), b"hello-X!");
        assert_eq!(router.ipc_buffer_allocs(), 2);

        // Read failure in A buffer leaves kernel intact and returns KERNEL_INVALID_ADDRESS.
        mem.fail_read_addr = Some(va_send_a);
        mem.write_raw(tls_va.get(), &req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        mem.fail_read_addr = None;

        // Oversized A buffer (> 16 MiB) rejected fail-closed BEFORE allocation.
        let allocs_before = router.ipc_buffer_allocs();
        let oversized = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[BufferDescriptorABW {
                address: va_send_a,
                size: u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC + 1).unwrap(),
                flags: 0,
            }],
            &[],
            &[],
            None,
            4,
            &[],
        );
        mem.write_raw(tls_va.get(), &oversized);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
        assert_eq!(router.ipc_buffer_allocs(), allocs_before);
        assert_eq!(router.buffer_copy_limit_rejections(), 1);
    }

    #[test]
    fn step3_write_failure_rolls_back_multiple_sessions_and_domain_objects_atomically() {
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x7000_0000);
        let buf_b_va = 0x7001_0000u64;

        let root_closes = Arc::new(AtomicU32::new(0));
        let child_closes = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("rb", {
                let rc = Arc::clone(&root_closes);
                let cc = Arc::clone(&child_closes);
                move || {
                    Box::new(TrackedHandler {
                        name: "rb",
                        close_count: Arc::clone(&rc),
                        child_close_count: Arc::clone(&cc),
                        ptr_buf_size: DEFAULT_POINTER_BUFFER_SIZE,
                    })
                }
            })
            .expect("register");

        let sess = kernel.create_ipc_session("rb").expect("sess");
        let _gh = kernel.insert_ipc_handle(sess).expect("gh");
        router
            .attach_port_session(sess, "rb")
            .expect("attach_port_session");

        // Case A: Plain session creating TWO new KClientSessions + failing B-buffer write in Step 3.
        let guest_handles_before = kernel.handle_table().stats().live_count;
        let sessions_before = router.live_session_count();
        let live_handlers_before = router.live_handler_count();

        let req_two_sessions = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[BufferDescriptorABW {
                address: buf_b_va,
                size: 8,
                flags: 0,
            }],
            &[],
            None,
            3,
            &[1u8],
        );
        mem.write_raw(tls_va.get(), &req_two_sessions);
        mem.fail_write_addr = Some(buf_b_va);

        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        // Both newly created KClientSessions were rolled back and their on_close fired!
        assert_eq!(
            kernel.handle_table().stats().live_count,
            guest_handles_before
        );
        assert_eq!(router.live_session_count(), sessions_before);
        assert_eq!(router.live_handler_count(), live_handlers_before);
        assert_eq!(child_closes.load(Ordering::SeqCst), 2);

        // Case B: Domain session creating TWO new domain objects + failing tls_out write in Step 3.
        mem.fail_write_addr = None;
        let conv = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );

        let req_two_dom_objs = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[BufferDescriptorABW {
                address: buf_b_va,
                size: 8,
                flags: 0,
            }],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::SendMessage,
                input_object_count: 0,
                data_payload_size: 20,
                object_id: 1,
            }),
            3,
            &[0u8, 0, 0, 0],
        );
        mem.write_raw(tls_va.get(), &req_two_dom_objs);
        // Fail on tls_va writeback!
        mem.fail_write_addr = Some(tls_va.get());

        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        // Both domain objects were removed from DomainTable and their on_close fired (total 4)!
        assert_eq!(router.live_handler_count(), live_handlers_before);
        assert_eq!(child_closes.load(Ordering::SeqCst), 4);
        assert_eq!(root_closes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn domain_clone_ex_context_helpers_total_copy_limit_and_malformed_close() {
        use crate::kernel_objects::KSharedMemory;
        use crate::memory_types::MemoryPermission;
        use viberden_types::GuestPAddr;

        struct CtxProbeHandler {
            close_count: Arc<AtomicU32>,
        }

        impl ServiceHandler for CtxProbeHandler {
            fn service_name(&self) -> &'static str {
                "probe"
            }

            fn interface_name(&self) -> &'static str {
                "probe::IProbe"
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                &[]
            }

            fn handle_request(
                &mut self,
                ctx: &mut IpcContext<'_>,
                req: &IpcRequest<'_>,
            ) -> IpcResponse {
                match req.cmd_id {
                    // cmd 1: exercise create_event, create_shared_memory, tick, platform, sd_fs, paddrs
                    1 => {
                        let ev = ctx.create_event(true).expect("event");
                        let shm = ctx
                            .create_shared_memory(KSharedMemory {
                                paddr: GuestPAddr::new(0x8000_0000),
                                size: ByteLen::new(0x1000),
                                owner_permission: MemoryPermission::READ_WRITE,
                                user_permission: MemoryPermission::READ,
                            })
                            .expect("shm");
                        let mut out = Vec::new();
                        out.extend_from_slice(&ctx.system_tick().to_le_bytes());
                        out.extend_from_slice(
                            &ctx.hid_shared_memory_paddr()
                                .map_or(0u64, GuestPAddr::get)
                                .to_le_bytes(),
                        );
                        out.extend_from_slice(
                            &ctx.time_shared_memory_paddr()
                                .map_or(0u64, GuestPAddr::get)
                                .to_le_bytes(),
                        );
                        out.extend_from_slice(
                            &u32::from(ctx.platform().application_cores).to_le_bytes(),
                        );
                        assert!(
                            ctx.sd_fs()
                                .total_space(&crate::services::sd_fs::NormalizedSdPath::root())
                                .is_ok()
                        );
                        IpcResponse {
                            result: ResultCode::SUCCESS,
                            raw_out: out,
                            out_buffers_b: Vec::new(),
                            out_buffers_c: Vec::new(),
                            out_objects: vec![
                                OutObject::CopyHandle(ev),
                                OutObject::MoveHandle(Some(shm)),
                            ],
                            always_move_handles: false,
                        }
                    }
                    // cmd 2: record_stub_ok
                    2 => {
                        ctx.record_stub_ok(self.interface_name(), 2);
                        IpcResponse::ok()
                    }
                    // cmd 3: record_unimplemented
                    _ => {
                        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                        IpcResponse::err(ResultCode::HIPC_NOT_SUPPORTED)
                    }
                }
            }

            fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
                self.close_count.fetch_add(1, Ordering::SeqCst);
            }
        }

        let (mut kernel, caller) = make_kernel();
        kernel.set_system_tick(0x1234_5678);
        let mut router = IpcRouter::new().expect("router");
        router.set_hid_shared_memory_paddr(Some(GuestPAddr::new(0x9000_0000)));
        router.set_time_shared_memory_paddr(Some(GuestPAddr::new(0x9100_0000)));
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x8000_0000);

        let closes = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("probe", {
                let c = Arc::clone(&closes);
                move || {
                    Box::new(CtxProbeHandler {
                        close_count: Arc::clone(&c),
                    })
                }
            })
            .expect("register");

        let sess = kernel.create_ipc_session("probe").expect("sess");
        let _gh = kernel.insert_ipc_handle(sess).expect("gh");
        router
            .attach_port_session(sess, "probe")
            .expect("attach_port_session");

        // Exercise IpcContext helpers + CopyHandle + MoveHandle(Some) + causal clearing.
        let req_ctx = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &[],
        );
        mem.write_raw(tls_va.get(), &req_ctx);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, raw, moves, _) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            0x1234_5678
        );
        assert_eq!(
            u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            0x9000_0000
        );
        assert_eq!(
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            0x9100_0000
        );
        assert_eq!(moves.len(), 1);

        // record_stub_ok & record_unimplemented + mark_last_causal.
        let req_stub = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            2,
            &[],
        );
        mem.write_raw(tls_va.get(), &req_stub);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        assert!(router.mark_last_causal());

        let req_unimpl = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            99,
            &[1, 2, 3],
        );
        mem.write_raw(tls_va.get(), &req_unimpl);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        assert!(
            router
                .gaps()
                .get(&ServiceGapKey {
                    service_name: String::from("probe"),
                    cmd_id: 99,
                    gap_kind: ServiceGapKind::UnimplementedCommand,
                })
                .is_some()
        );

        // TIPC on non-TIPC handler returns HIPC_NOT_SUPPORTED.
        let tipc_req = build_tipc_req(1, false, &[]);
        mem.write_raw(tls_va.get(), &tipc_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _) = decode_tipc_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE));
        assert_eq!(rc, ResultCode::HIPC_NOT_SUPPORTED);

        // Total copy budget (> 32 MiB across three 12 MiB A descriptors) rejected before allocation.
        let allocs_before = router.ipc_buffer_allocs();
        let twelve_mib = 12 * 1024 * 1024u64;
        let over_total = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[
                BufferDescriptorABW {
                    address: 0x1000,
                    size: twelve_mib,
                    flags: 0,
                },
                BufferDescriptorABW {
                    address: 0x2000,
                    size: twelve_mib,
                    flags: 0,
                },
                BufferDescriptorABW {
                    address: 0x3000,
                    size: twelve_mib,
                    flags: 0,
                },
            ],
            &[],
            &[],
            None,
            1,
            &[],
        );
        mem.write_raw(tls_va.get(), &over_total);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
        assert_eq!(router.ipc_buffer_allocs(), allocs_before);

        // Malformed Close ([2, 1] with data_words = 1) fails closed and does NOT close session.
        let mut bad_close = [0u8; IPC_BUFFER_SIZE];
        write_word(&mut bad_close, 0, 2);
        write_word(&mut bad_close, 1, 1);
        mem.write_raw(tls_va.get(), &bad_close);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::HIPC_INVALID_MESSAGE
        );
        assert_eq!(closes.load(Ordering::SeqCst), 0);

        // Convert to domain + CloneCurrentObjectEx (Control 4): on_close fires only when BOTH close.
        let conv = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let clone_ex = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            4,
            &[],
        );
        mem.write_raw(tls_va.get(), &clone_ex);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, _, moves, _) =
            decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        let ResolvedHandle::Object(sess_clone) =
            kernel.handle_table().resolve(moves[0]).expect("clone")
        else {
            panic!("expected Object");
        };

        router.reclaim_session(&mut kernel, sess);
        assert_eq!(closes.load(Ordering::SeqCst), 0);
        assert_eq!(router.live_domain_count(), 1);
        router.reclaim_session(&mut kernel, sess_clone);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
        assert_eq!(router.live_domain_count(), 0);
        assert_eq!(router.live_handler_count(), 0);
    }

    #[test]
    fn mutant_killers_constants_debug_registry_budget_gaps_mut_and_sm_is_light_false() {
        // 1. Exact copy-limit constants.
        assert_eq!(MAX_BUFFER_COPY_BYTES_PER_DESC, 16 * 1024 * 1024);
        assert_eq!(MAX_BUFFER_COPY_BYTES_TOTAL, 32 * 1024 * 1024);

        // 2. Default ServiceHandler::pointer_buffer_size() == 0x500.
        let sm_handler = SmUserInterface::new();
        assert_eq!(sm_handler.pointer_buffer_size(), 0x500);

        // 3. ServiceRegistry::len() and is_empty() across empty / static-only / dynamic-only / both.
        let mut reg = ServiceRegistry::new();
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);
        reg.register("static-a", || Box::new(SmUserInterface::new()))
            .expect("register static");
        assert!(!reg.is_empty());
        assert_eq!(reg.len(), 1);
        reg.register_dynamic(String::from("dyn-b"), false, 4)
            .expect("register dynamic");
        assert!(!reg.is_empty());
        assert_eq!(reg.len(), 2);
        reg.unregister("static-a").expect("unregister static");
        assert!(!reg.is_empty());
        assert_eq!(reg.len(), 1);
        reg.unregister("dyn-b").expect("unregister dynamic");
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);

        // 4. Debug impls for OutObject, ServiceRegistry, RefCountedHandler, IpcRouter, IpcContext.
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        assert!(format!("{reg:?}").contains("ServiceRegistry"));
        assert!(format!("{router:?}").contains("IpcRouter"));

        let out_copy = OutObject::CopyHandle(caller);
        let out_move = OutObject::MoveHandle(Some(caller));
        let out_iface = OutObject::Interface(Box::new(SmUserInterface::new()));
        assert!(format!("{out_copy:?}").contains("CopyHandle"));
        assert!(format!("{out_move:?}").contains("MoveHandle"));
        assert!(format!("{out_iface:?}").contains("sm::IUserInterface"));

        let rc_handler = RefCountedHandler {
            refcount: 2,
            handler: Some(Box::new(SmUserInterface::new())),
        };
        assert!(format!("{rc_handler:?}").contains("RefCountedHandler"));

        // Exercise IpcContext Debug directly + SmUserInterface::is_initialized() transitions.
        let mut sm_direct = SmUserInterface::new();
        assert!(!sm_direct.is_initialized());
        {
            let mut ctx = IpcContext {
                kernel: &mut kernel,
                registry: &mut router.registry,
                gaps: &mut router.gaps,
                sd_fs: &mut *router.sd_fs,
                hid_shared_memory_paddr: None,
                time_shared_memory_paddr: None,
                current_service_name: "sm:",
                gap_recorded_this_call: false,
                pending_time_commit: None,
                pending_video: None,
                pending_ro: None,
                pending_gpu_submit: None,
                pending_multimedia_submit: None,
                pending_tmem_reads: Vec::new(),
                pending_audio_out_pcm: Vec::new(),
                pending_audren_update: None,
                pending_guest_writes: Vec::new(),
                pending_storage_read: None,
                pending_storage_write: None,
                direct_storage_write_bytes: 0,
                pending_stop_request: None,
                nvdrv_event: None,
                input_lookup: None,
                buffers_a_descs: &[],
                buffers_b_descs: &[],
                deferred_buffers_a: &[],
            };
            assert!(format!("{ctx:?}").contains("IpcContext"));
            let init_req = IpcRequest {
                is_tipc: false,
                cmd_id: 0,
                caller_pid: Some(42),
                raw_in: &[],
                buffers_x: &[],
                buffers_a: &[],
                buffer_b_lens: &[],
                buffer_c_lens: &[],
                copy_handles: &[],
                move_handles: &[],
                domain_in_objects: &[],
            };
            assert_eq!(
                sm_direct.handle_request(&mut ctx, &init_req).result,
                ResultCode::SUCCESS
            );
            assert!(sm_direct.is_initialized());
            let detach_req = IpcRequest {
                cmd_id: 4,
                ..init_req
            };
            assert_eq!(
                sm_direct.handle_request(&mut ctx, &detach_req).result,
                ResultCode::SUCCESS
            );
            assert!(!sm_direct.is_initialized());
        }

        // 5. IpcRouter counters, live counts, record_unimplemented_svc, mark_last_causal, gaps_mut.
        assert_eq!(router.buffer_copy_limit_rejections(), 0);
        assert_eq!(router.live_handler_count(), 0);
        assert_eq!(router.live_session_count(), 0);
        assert!(!router.mark_last_causal());

        for hit in 1u64..=9u64 {
            let logged = router.record_unimplemented_svc(0x55);
            assert_eq!(logged, hit <= 8);
        }
        assert!(router.mark_last_causal());
        router.gaps_mut().record_missing_service("via-gaps-mut");
        assert!(
            router
                .gaps()
                .get(&ServiceGapKey {
                    service_name: String::from("via-gaps-mut"),
                    cmd_id: 0,
                    gap_kind: ServiceGapKind::MissingService,
                })
                .is_some()
        );

        // 6. check_copy_budget exact boundaries (== MAX accepted, +1 rejected).
        assert_eq!(
            router.check_copy_budget(MAX_BUFFER_COPY_BYTES_PER_DESC, 0),
            Ok(MAX_BUFFER_COPY_BYTES_PER_DESC)
        );
        assert_eq!(
            router.check_copy_budget(
                MAX_BUFFER_COPY_BYTES_PER_DESC,
                MAX_BUFFER_COPY_BYTES_PER_DESC
            ),
            Ok(MAX_BUFFER_COPY_BYTES_TOTAL)
        );
        assert_eq!(router.buffer_copy_limit_rejections(), 0);
        assert_eq!(
            router.check_copy_budget(MAX_BUFFER_COPY_BYTES_PER_DESC + 1, 0),
            Err(ResultCode::KERNEL_OUT_OF_MEMORY)
        );
        assert_eq!(router.buffer_copy_limit_rejections(), 1);
        assert_eq!(
            router.check_copy_budget(1, MAX_BUFFER_COPY_BYTES_TOTAL),
            Err(ResultCode::KERNEL_OUT_OF_MEMORY)
        );
        assert_eq!(router.buffer_copy_limit_rejections(), 2);

        // 7. sm::RegisterService with is_light = 0 (false) in BOTH CMIF and TIPC.
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x9000_0000);
        let (_sm_gh1, sm_sess1) = connect_sm(&mut kernel, caller, &mut router);
        assert_eq!(router.live_session_count(), 1);
        assert_eq!(router.live_handler_count(), 1);
        let (_sm_gh2, _sm_sess2) = connect_sm(&mut kernel, caller, &mut router);
        assert_eq!(router.live_session_count(), 2);
        assert_eq!(router.live_handler_count(), 2);

        let init_pid = build_cmif_req(
            CommandType::Request,
            true,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &0u64.to_le_bytes(),
        );
        mem.write_raw(tls_va.get(), &init_pid);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess1, &mut mem),
            ResultCode::SUCCESS
        );

        // CMIF RegisterService(name="cmf:off", is_light=0, max_sessions=9)
        let mut cmif_off = Vec::new();
        cmif_off.extend_from_slice(&encode_service_name("cmf:off").expect("name"));
        cmif_off.extend_from_slice(&0u32.to_le_bytes());
        cmif_off.extend_from_slice(&9u32.to_le_bytes());
        let reg_cmif_off = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            2,
            &cmif_off,
        );
        mem.write_raw(tls_va.get(), &reg_cmif_off);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess1, &mut mem),
            ResultCode::SUCCESS
        );
        assert_eq!(
            router.registry().dynamic_service_info("cmf:off"),
            Some(DynamicServiceInfo {
                is_light: false,
                max_sessions: 9,
            })
        );

        // TIPC RegisterService(name="tpc:off", max_sessions=11, is_light=0)
        let mut tipc_off = Vec::new();
        tipc_off.extend_from_slice(&encode_service_name("tpc:off").expect("name"));
        tipc_off.extend_from_slice(&11u32.to_le_bytes());
        tipc_off.extend_from_slice(&0u32.to_le_bytes());
        let reg_tipc_off = build_tipc_req(2, false, &tipc_off);
        mem.write_raw(tls_va.get(), &reg_tipc_off);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess1, &mut mem),
            ResultCode::SUCCESS
        );
        assert_eq!(
            router.registry().dynamic_service_info("tpc:off"),
            Some(DynamicServiceInfo {
                is_light: false,
                max_sessions: 11,
            })
        );
    }

    #[test]
    fn owned_service_objects_and_transactional_session_insert_prevent_leaks() {
        use crate::kernel_objects::KSharedMemory;
        use crate::memory_types::MemoryPermission;
        use viberden_types::GuestPAddr;

        struct OwnedObjectsHandler {
            owned_event: Option<KernelObjectHandle>,
            owned_shm: Option<KernelObjectHandle>,
            reclaimed_on_close: Arc<AtomicU32>,
        }

        impl ServiceHandler for OwnedObjectsHandler {
            fn service_name(&self) -> &'static str {
                "owned"
            }

            fn interface_name(&self) -> &'static str {
                "owned::IService"
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                &[]
            }

            fn handle_request(
                &mut self,
                ctx: &mut IpcContext<'_>,
                req: &IpcRequest<'_>,
            ) -> IpcResponse {
                match req.cmd_id {
                    // cmd 1: lazily create persistent owned event and deliver CopyHandle
                    1 => {
                        let ev = *self.owned_event.get_or_insert_with(|| {
                            ctx.create_owned_event(true).expect("owned event")
                        });
                        IpcResponse {
                            result: ResultCode::SUCCESS,
                            raw_out: Vec::new(),
                            out_buffers_b: Vec::new(),
                            out_buffers_c: Vec::new(),
                            out_objects: vec![OutObject::CopyHandle(ev)],
                            always_move_handles: false,
                        }
                    }
                    // cmd 2: lazily create persistent owned shared memory and deliver CopyHandle
                    2 => {
                        let shm = *self.owned_shm.get_or_insert_with(|| {
                            ctx.create_owned_shared_memory(KSharedMemory {
                                paddr: GuestPAddr::new(0xA000_0000),
                                size: ByteLen::new(0x1000),
                                owner_permission: MemoryPermission::READ_WRITE,
                                user_permission: MemoryPermission::READ,
                            })
                            .expect("owned shm")
                        });
                        IpcResponse {
                            result: ResultCode::SUCCESS,
                            raw_out: Vec::new(),
                            out_buffers_b: Vec::new(),
                            out_buffers_c: Vec::new(),
                            out_objects: vec![OutObject::CopyHandle(shm)],
                            always_move_handles: false,
                        }
                    }
                    // cmd 3: return a new OutObject::Interface
                    3 => IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: Vec::new(),
                        out_objects: vec![OutObject::Interface(Box::new(SmUserInterface::new()))],
                        always_move_handles: false,
                    },
                    _ => IpcResponse::err(ResultCode::HIPC_NOT_SUPPORTED),
                }
            }

            fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
                if let Some(ev) = self.owned_event.take()
                    && ctx.release_service_ref(ev).expect("release owned event")
                {
                    self.reclaimed_on_close.fetch_add(1, Ordering::SeqCst);
                }
                if let Some(shm) = self.owned_shm.take()
                    && ctx.release_service_ref(shm).expect("release owned shm")
                {
                    self.reclaimed_on_close.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        // Small handle table (capacity = 2) to test exact exhaustion without leaks.
        let config = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x20_0000),
                ),
                max_regions: 256,
                application_memory_cap: None,
            },
            handle_table_size: 2,
            max_kernel_objects: 64,
            max_threads: 8,
            program_id: TitleId::new(0x0100_0000_0000_9999),
            process_id: 77,
        };
        let mut kernel = KernelState::new(config, MappingEpochClock::new()).expect("kernel");
        let caller = kernel.create_event_object(false).expect("caller");
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0xA000_0000);

        let reclaimed = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("owned", {
                let r = Arc::clone(&reclaimed);
                move || {
                    Box::new(OwnedObjectsHandler {
                        owned_event: None,
                        owned_shm: None,
                        reclaimed_on_close: Arc::clone(&r),
                    })
                }
            })
            .expect("register");

        let (sess, sess_gh) = kernel
            .create_and_insert_ipc_session("owned")
            .expect("owned session");
        router
            .attach_port_session(sess, "owned")
            .expect("attach_port_session");

        // 1. Deliver owned event via CopyHandle (fills handle slot 2/2).
        let req_ev = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &[],
        );
        mem.write_raw(tls_va.get(), &req_ev);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let hdr = CommandHeader::decode(
            read_word(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), 0),
            read_word(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), 1),
        )
        .expect("hdr");
        assert!(hdr.enable_handle_descriptor);
        let ev_gh1 = read_word(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), 3);
        let ResolvedHandle::Object(ev_obj) =
            kernel.handle_table().resolve(ev_gh1).expect("resolve ev1")
        else {
            panic!("expected Object");
        };

        // 2. Guest closes ev_gh1 -> object MUST stay alive because service_ref_count == 1!
        assert_eq!(
            kernel
                .dispatch_svc(caller, SvcRequest::CloseHandle { handle: ev_gh1 }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(kernel.objects().get(ev_obj).is_ok());

        // 3. Redeliver same owned event -> succeeds with fresh guest handle pointing to same KEvent.
        mem.write_raw(tls_va.get(), &req_ev);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let ev_gh2 = read_word(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), 3);
        assert_eq!(
            kernel.handle_table().resolve(ev_gh2).expect("resolve ev2"),
            ResolvedHandle::Object(ev_obj)
        );

        // 4. Handle table is now FULL (sess_gh + ev_gh2 = 2/2). Requesting OutObject::Interface
        //    MUST fail with KERNEL_OUT_OF_HANDLES and leak ZERO KClientSession slots in objects()!
        let objects_before = kernel.objects().len();
        let handlers_before = router.live_handler_count();
        let req_sub = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            3,
            &[],
        );
        mem.write_raw(tls_va.get(), &req_sub);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_OUT_OF_HANDLES
        );
        assert_eq!(kernel.objects().len(), objects_before);
        assert_eq!(router.live_handler_count(), handlers_before);

        // 5. Close ev_gh2, deliver owned shared memory, close shm_gh -> both stay alive until on_close.
        assert_eq!(
            kernel
                .dispatch_svc(caller, SvcRequest::CloseHandle { handle: ev_gh2 }, None)
                .result,
            ResultCode::SUCCESS
        );
        let req_shm = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            2,
            &[],
        );
        mem.write_raw(tls_va.get(), &req_shm);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::SUCCESS
        );
        let shm_gh = read_word(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), 3);
        let ResolvedHandle::Object(shm_obj) =
            kernel.handle_table().resolve(shm_gh).expect("resolve shm")
        else {
            panic!("expected Object");
        };
        assert_eq!(
            kernel
                .dispatch_svc(caller, SvcRequest::CloseHandle { handle: shm_gh }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(kernel.objects().get(shm_obj).is_ok());
        assert_eq!(reclaimed.load(Ordering::SeqCst), 0);

        // 6. Close session -> on_close calls release_service_ref on both -> both reclaimed once!
        let close_sess = kernel.dispatch_svc(
            caller,
            SvcRequest::CloseHandle {
                handle: sess_gh.raw(),
            },
            None,
        );
        assert_eq!(close_sess.result, ResultCode::SUCCESS);
        let SvcEffect::SessionClosed { session } = close_sess.effect else {
            panic!("expected SessionClosed");
        };
        router.reclaim_session(&mut kernel, session);
        assert_eq!(reclaimed.load(Ordering::SeqCst), 2);
        assert!(kernel.objects().get(ev_obj).is_err());
        assert!(kernel.objects().get(shm_obj).is_err());
    }

    #[test]
    fn control_convert_to_domain_rolls_back_on_step3_tls_write_failure() {
        struct CloseTrackingHandler {
            closes: Arc<AtomicU32>,
        }

        impl ServiceHandler for CloseTrackingHandler {
            fn service_name(&self) -> &'static str {
                "tracked"
            }

            fn interface_name(&self) -> &'static str {
                "tracked::IService"
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                &[]
            }

            fn handle_request(
                &mut self,
                _ctx: &mut IpcContext<'_>,
                _req: &IpcRequest<'_>,
            ) -> IpcResponse {
                IpcResponse::ok()
            }

            fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
                self.closes.fetch_add(1, Ordering::SeqCst);
            }
        }

        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0xB000_0000);

        // 1. Verbatim `sm:` Control 0 with readable TLS and failing TLS write.
        let (sm_sess, _sm_gh) = kernel
            .create_and_insert_ipc_session("sm:")
            .expect("sm session");
        router
            .attach_port_session(sm_sess, "sm:")
            .expect("attach_port_session");
        let handlers_before = router.live_handler_count();
        assert_eq!(handlers_before, 1);
        assert_eq!(router.live_domain_count(), 0);

        let conv = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &conv);
        mem.fail_write_addr = Some(tls_va.get());

        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert!(matches!(
            router.sessions.get(&sm_sess),
            Some(SessionMode::Plain(_))
        ));
        assert_eq!(router.live_domain_count(), 0);
        assert_eq!(router.live_handler_count(), handlers_before);

        // Immediate retry with writable TLS must succeed with root_id == 1.
        mem.fail_write_addr = None;
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sm_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, raw, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 1);
        assert!(matches!(
            router.sessions.get(&sm_sess),
            Some(SessionMode::Domain(_))
        ));
        assert_eq!(router.live_domain_count(), 1);
        assert_eq!(router.live_handler_count(), handlers_before);

        // 2. Verify handler `on_close` is NOT invoked during rollback on a tracked handler.
        let closes = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("tracked", {
                let c = Arc::clone(&closes);
                move || {
                    Box::new(CloseTrackingHandler {
                        closes: Arc::clone(&c),
                    })
                }
            })
            .expect("register tracked");
        let (tracked_sess, _tracked_gh) = kernel
            .create_and_insert_ipc_session("tracked")
            .expect("tracked session");
        router
            .attach_port_session(tracked_sess, "tracked")
            .expect("attach_port_session");
        let handlers_after_tracked = router.live_handler_count();

        mem.write_raw(tls_va.get(), &conv);
        mem.fail_write_addr = Some(tls_va.get());
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, tracked_sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert_eq!(closes.load(Ordering::SeqCst), 0);
        assert!(matches!(
            router.sessions.get(&tracked_sess),
            Some(SessionMode::Plain(_))
        ));
        assert_eq!(router.live_domain_count(), 1);
        assert_eq!(router.live_handler_count(), handlers_after_tracked);

        mem.fail_write_addr = None;
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, tracked_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc, raw, _, _) = decode_cmif_resp(&mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE), false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 1);
        assert_eq!(closes.load(Ordering::SeqCst), 0);
        assert_eq!(router.live_domain_count(), 2);
    }

    #[test]
    fn materialize_out_objects_drains_trailing_interfaces_and_discards_unowned_objects_on_failure()
    {
        struct TrackedSubHandler {
            closed: Arc<AtomicU32>,
        }

        impl ServiceHandler for TrackedSubHandler {
            fn service_name(&self) -> &'static str {
                "sub"
            }

            fn interface_name(&self) -> &'static str {
                "sub::IChild"
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                &[]
            }

            fn handle_request(
                &mut self,
                _ctx: &mut IpcContext<'_>,
                _req: &IpcRequest<'_>,
            ) -> IpcResponse {
                IpcResponse::ok()
            }

            fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
                self.closed.fetch_add(1, Ordering::SeqCst);
            }
        }

        struct MultiOutHandler {
            sub_closed: Arc<AtomicU32>,
            owned_event: Option<KernelObjectHandle>,
        }

        impl ServiceHandler for MultiOutHandler {
            fn service_name(&self) -> &'static str {
                "multi"
            }

            fn interface_name(&self) -> &'static str {
                "multi::IService"
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                &[]
            }

            fn handle_request(
                &mut self,
                ctx: &mut IpcContext<'_>,
                req: &IpcRequest<'_>,
            ) -> IpcResponse {
                match req.cmd_id {
                    // cmd 1: failing unowned CopyHandle + trailing Interface + trailing unowned MoveHandle.
                    1 => {
                        let ev1 = ctx.create_event(false).expect("ev1");
                        let ev2 = ctx.create_event(false).expect("ev2");
                        IpcResponse {
                            result: ResultCode::SUCCESS,
                            raw_out: Vec::new(),
                            out_buffers_b: Vec::new(),
                            out_buffers_c: Vec::new(),
                            out_objects: vec![
                                OutObject::CopyHandle(ev1),
                                OutObject::Interface(Box::new(TrackedSubHandler {
                                    closed: Arc::clone(&self.sub_closed),
                                })),
                                OutObject::MoveHandle(Some(ev2)),
                            ],
                            always_move_handles: false,
                        }
                    }
                    // cmd 2: failing unowned MoveHandle + trailing Interface.
                    2 => {
                        let ev3 = ctx.create_event(false).expect("ev3");
                        IpcResponse {
                            result: ResultCode::SUCCESS,
                            raw_out: Vec::new(),
                            out_buffers_b: Vec::new(),
                            out_buffers_c: Vec::new(),
                            out_objects: vec![
                                OutObject::MoveHandle(Some(ev3)),
                                OutObject::Interface(Box::new(TrackedSubHandler {
                                    closed: Arc::clone(&self.sub_closed),
                                })),
                            ],
                            always_move_handles: false,
                        }
                    }
                    // cmd 3: failing owned CopyHandle (service_ref_count == 1) + trailing Interface.
                    3 => {
                        let owned = *self.owned_event.get_or_insert_with(|| {
                            ctx.create_owned_event(true).expect("owned event")
                        });
                        IpcResponse {
                            result: ResultCode::SUCCESS,
                            raw_out: Vec::new(),
                            out_buffers_b: Vec::new(),
                            out_buffers_c: Vec::new(),
                            out_objects: vec![
                                OutObject::CopyHandle(owned),
                                OutObject::Interface(Box::new(TrackedSubHandler {
                                    closed: Arc::clone(&self.sub_closed),
                                })),
                            ],
                            always_move_handles: false,
                        }
                    }
                    _ => IpcResponse::err(ResultCode::HIPC_NOT_SUPPORTED),
                }
            }

            fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
                if let Some(ev) = self.owned_event.take() {
                    let _ = ctx.release_service_ref(ev);
                }
            }
        }

        // Handle table capacity = 1: the session handle alone fills it, so every out_object fails.
        let config = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x20_0000),
                ),
                max_regions: 256,
                application_memory_cap: None,
            },
            handle_table_size: 1,
            max_kernel_objects: 64,
            max_threads: 8,
            program_id: TitleId::new(0x0100_0000_0000_8888),
            process_id: 88,
        };
        let mut kernel = KernelState::new(config, MappingEpochClock::new()).expect("kernel");
        let caller = kernel.create_event_object(false).expect("caller");
        let mut router = IpcRouter::new().expect("router");
        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0xC000_0000);

        let sub_closed = Arc::new(AtomicU32::new(0));
        router
            .registry_mut()
            .register("multi", {
                let c = Arc::clone(&sub_closed);
                move || {
                    Box::new(MultiOutHandler {
                        sub_closed: Arc::clone(&c),
                        owned_event: None,
                    })
                }
            })
            .expect("register multi");

        let (sess, sess_gh) = kernel
            .create_and_insert_ipc_session("multi")
            .expect("multi session");
        router
            .attach_port_session(sess, "multi")
            .expect("attach_port_session");

        let objects_before = kernel.objects().len();
        let handlers_before = router.live_handler_count();

        // 1. CopyHandle fails -> ev1 and trailing ev2 discarded, trailing Interface gets on_close.
        let req1 = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &[],
        );
        mem.write_raw(tls_va.get(), &req1);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_OUT_OF_HANDLES
        );
        assert_eq!(sub_closed.load(Ordering::SeqCst), 1);
        assert_eq!(kernel.objects().len(), objects_before);
        assert_eq!(router.live_handler_count(), handlers_before);

        // 2. MoveHandle(Some) fails -> ev3 discarded, trailing Interface gets on_close.
        let req2 = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            2,
            &[],
        );
        mem.write_raw(tls_va.get(), &req2);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_OUT_OF_HANDLES
        );
        assert_eq!(sub_closed.load(Ordering::SeqCst), 2);
        assert_eq!(kernel.objects().len(), objects_before);
        assert_eq!(router.live_handler_count(), handlers_before);

        // 3. Owned CopyHandle fails -> owned KEvent stays alive (service_ref_count == 1),
        //    while trailing Interface still gets on_close.
        let req3 = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            3,
            &[],
        );
        mem.write_raw(tls_va.get(), &req3);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess, &mut mem),
            ResultCode::KERNEL_OUT_OF_HANDLES
        );
        assert_eq!(sub_closed.load(Ordering::SeqCst), 3);
        assert_eq!(kernel.objects().len(), objects_before + 1);
        assert_eq!(router.live_handler_count(), handlers_before);

        // Close session -> releases owned KEvent cleanly.
        let close_sess = kernel.dispatch_svc(
            caller,
            SvcRequest::CloseHandle {
                handle: sess_gh.raw(),
            },
            None,
        );
        assert_eq!(close_sess.result, ResultCode::SUCCESS);
        let SvcEffect::SessionClosed { session } = close_sess.effect else {
            panic!("expected SessionClosed");
        };
        router.reclaim_session(&mut kernel, session);
        assert_eq!(kernel.objects().len(), objects_before - 1);
    }

    #[test]
    fn attach_port_session_reports_missing_service_and_full_handler_arena() {
        let (mut kernel, _caller) = make_kernel();
        let mut router = IpcRouter::new().unwrap();

        // 1. Unknown port -> Err(KERNEL_NOT_FOUND), gap recorded, session not attached.
        let unknown_sess = kernel.create_ipc_session("ghost:port").unwrap();
        assert_eq!(
            router.attach_port_session(unknown_sess, "ghost:port"),
            Err(ResultCode::KERNEL_NOT_FOUND)
        );
        assert_eq!(router.live_session_count(), 0);
        assert_eq!(router.live_handler_count(), 0);
        assert_eq!(
            router
                .gaps()
                .get(&ServiceGapKey {
                    service_name: String::from("ghost:port"),
                    cmd_id: 0,
                    gap_kind: ServiceGapKind::MissingService,
                })
                .map(|entry| entry.hit_count),
            Some(1)
        );

        // 2. Full handler arena -> Err(KERNEL_OUT_OF_RESOURCE), session not attached.
        router.handlers = SlotMap::with_max_slots(1).unwrap();
        let first_sess = kernel.create_ipc_session("sm:").unwrap();
        assert_eq!(router.attach_port_session(first_sess, "sm:"), Ok(()));
        assert_eq!(router.live_session_count(), 1);
        assert_eq!(router.live_handler_count(), 1);

        let second_sess = kernel.create_ipc_session("sm:").unwrap();
        assert_eq!(
            router.attach_port_session(second_sess, "sm:"),
            Err(ResultCode::KERNEL_OUT_OF_RESOURCE)
        );
        assert_eq!(router.live_session_count(), 1);
        assert_eq!(router.live_handler_count(), 1);
    }

    #[test]
    fn gpu_counters_reads_live_attached_service_set_snapshots() {
        let mut router = IpcRouter::new().unwrap();
        assert_eq!(router.gpu_counters(), HeadlessGpuCounters::default());

        let set = ServiceSet::new();
        router.attach_service_set(&set);
        assert_eq!(router.gpu_counters(), HeadlessGpuCounters::default());

        // Queue one frame via ViState::transact_binder and verify live snapshot.
        let (_, binder_id) = set
            .vi_state()
            .lock()
            .unwrap()
            .create_stray_layer(crate::services::DEFAULT_DISPLAY_ID)
            .unwrap();
        let make_parcel = |body: &[u8]| {
            let token = "android.gui.IGraphicBufferProducer";
            let mut data = Vec::new();
            data.extend_from_slice(&0x100_u32.to_le_bytes());
            data.extend_from_slice(&u32::try_from(token.len()).unwrap().to_le_bytes());
            for ch in token.encode_utf16() {
                data.extend_from_slice(&ch.to_le_bytes());
            }
            data.extend_from_slice(&0_u16.to_le_bytes());
            while data.len() % 4 != 0 {
                data.push(0);
            }
            data.extend_from_slice(body);
            let mut out = Vec::new();
            out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
            out.extend_from_slice(&16_u32.to_le_bytes());
            out.extend_from_slice(&0_u32.to_le_bytes());
            out.extend_from_slice(&(16_u32 + u32::try_from(data.len()).unwrap()).to_le_bytes());
            out.extend_from_slice(&data);
            out
        };
        {
            let vi_arc = set.vi_state();
            let mut vi = vi_arc.lock().unwrap();
            let (deq, _) = vi
                .transact_binder(binder_id, 3, &make_parcel(&[0u8; 20]))
                .unwrap();
            let slot = i32::from_le_bytes([deq[16], deq[17], deq[18], deq[19]]);
            let _ = vi
                .transact_binder(binder_id, 1, &make_parcel(&slot.to_le_bytes()))
                .unwrap();
            let mut q_body = Vec::new();
            q_body.extend_from_slice(&slot.to_le_bytes());
            q_body.extend_from_slice(
                &u32::try_from(crate::services::QUEUE_BUFFER_INPUT_SIZE)
                    .unwrap()
                    .to_le_bytes(),
            );
            q_body.extend_from_slice(&0_u32.to_le_bytes());
            q_body.extend_from_slice(&[0u8; crate::services::QUEUE_BUFFER_INPUT_SIZE]);
            let _ = vi.transact_binder(binder_id, 7, &make_parcel(&q_body));
        }

        let counters = router.gpu_counters();
        assert_eq!(counters.vi_queued_frames, 1);
        assert_eq!(counters.vi_displayed_frames, 0);
        assert_eq!(counters.nvdrv_gpfifo_submits_rejected, 0);
        assert_eq!(counters.nvdrv_gpfifo_entries_rejected, 0);
    }

    #[test]
    fn periodic_vsync_events_delegate_to_vi_state_and_wake_blocked_waiter() {
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        router.attach_service_set(&set);

        let (mut kernel, dummy) = make_kernel();
        let create_resp = kernel.dispatch_svc(
            dummy,
            crate::svc::SvcRequest::CreateThread(crate::scheduler::ThreadCreateParams {
                entry: GuestVAddr::new(0x1000),
                arg: 0,
                stack_top: GuestVAddr::new(0x8000),
                tls_addr: GuestVAddr::new(0x9000),
                priority: 44,
                ideal_core: 0,
                affinity_mask: 0,
            }),
            None,
        );
        assert_eq!(create_resp.result, ResultCode::SUCCESS);
        let crate::svc::SvcPayload::Handle(main_gh) = create_resp.payload else {
            panic!("expected thread handle");
        };
        let start_resp = kernel.dispatch_svc(
            dummy,
            crate::svc::SvcRequest::StartThread {
                handle: main_gh.raw(),
            },
            None,
        );
        assert_eq!(start_resp.result, ResultCode::SUCCESS);
        let main_t = kernel
            .handle_table()
            .resolve_without_pseudo(main_gh.raw())
            .unwrap();
        assert_eq!(router.next_periodic_event_tick(100), None);

        let ev_obj = kernel.create_owned_event_object(false).unwrap();
        let ev_gh = kernel.insert_ipc_handle(ev_obj).unwrap();
        set.vi_state()
            .lock()
            .unwrap()
            .register_vsync_event(ev_obj, 100);

        let due = router
            .next_periodic_event_tick(100)
            .expect("armed vsync deadline");
        assert_eq!(due, 100 + crate::services::VSYNC_INTERVAL_TICKS);

        // Block main_t on WaitSynchronization for the VSync event.
        let wait_resp = kernel.dispatch_svc(
            main_t,
            crate::svc::SvcRequest::WaitSynchronization {
                handles: vec![ev_gh.raw()],
                timeout_ns: -1,
            },
            None,
        );
        assert_eq!(wait_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            kernel
                .objects()
                .get(main_t)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            crate::kernel_objects::ThreadState::WaitingSync
        );

        // Advancing before `due` does not wake the waiter.
        router.advance_periodic_events(due - 1, &mut kernel);
        assert_eq!(
            kernel
                .objects()
                .get(main_t)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            crate::kernel_objects::ThreadState::WaitingSync
        );

        // Advancing to `due` signals via KernelState::signal_event_object and wakes main_t.
        router.advance_periodic_events(due, &mut kernel);
        assert_eq!(
            kernel
                .objects()
                .get(main_t)
                .unwrap()
                .as_thread()
                .unwrap()
                .state,
            crate::kernel_objects::ThreadState::Running
        );
        assert_eq!(
            router.next_periodic_event_tick(due),
            Some(due + crate::services::VSYNC_INTERVAL_TICKS)
        );
    }

    struct TaggedPayload {
        tag: u32,
    }

    impl ServiceHandler for TaggedPayload {
        fn service_name(&self) -> &'static str {
            "test:tag"
        }

        fn interface_name(&self) -> &'static str {
            "test::ITaggedPayload"
        }

        fn command_table(&self) -> &'static [ServiceCmdMeta] {
            &[]
        }

        fn handle_request(
            &mut self,
            _ctx: &mut IpcContext<'_>,
            _req: &IpcRequest<'_>,
        ) -> IpcResponse {
            IpcResponse::ok()
        }

        fn as_any(&self) -> Option<&dyn Any> {
            Some(self)
        }
    }

    struct ContextHookTester {
        event_h: Option<KernelObjectHandle>,
    }

    impl ServiceHandler for ContextHookTester {
        fn service_name(&self) -> &'static str {
            "test:hook"
        }

        fn interface_name(&self) -> &'static str {
            "test::IHookTester"
        }

        fn command_table(&self) -> &'static [ServiceCmdMeta] {
            &[]
        }

        fn handle_request(
            &mut self,
            ctx: &mut IpcContext<'_>,
            req: &IpcRequest<'_>,
        ) -> IpcResponse {
            match req.cmd_id {
                0 => IpcResponse::ok_raw(ctx.program_id().get().to_le_bytes().to_vec()),
                1 => {
                    let ev = self.event_h.unwrap_or_else(|| {
                        let h = ctx.create_owned_event(false).expect("event");
                        self.event_h = Some(h);
                        h
                    });
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: Vec::new(),
                        out_objects: vec![OutObject::CopyHandle(ev)],
                        always_move_handles: false,
                    }
                }
                2 => {
                    let Some(ev) = self.event_h else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    match ctx.signal_event(ev) {
                        Ok(()) => IpcResponse::ok(),
                        Err(rc) => IpcResponse::err(rc),
                    }
                }
                3 => {
                    let Some(ev) = self.event_h else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    match ctx.clear_event(ev) {
                        Ok(()) => IpcResponse::ok(),
                        Err(rc) => IpcResponse::err(rc),
                    }
                }
                4 => IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(TaggedPayload {
                        tag: 0xABCD,
                    }))],
                    always_move_handles: false,
                },
                5 => {
                    let Some(any) = ctx.resolve_input_object_any(req, 0) else {
                        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_OBJECT);
                    };
                    let Some(tagged) = any.downcast_ref::<TaggedPayload>() else {
                        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_OBJECT);
                    };
                    IpcResponse::ok_raw(tagged.tag.to_le_bytes().to_vec())
                }
                _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
            }
        }

        fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
            if let Some(ev) = self.event_h.take() {
                let _ = ctx.release_service_ref(ev);
            }
        }
    }

    #[test]
    fn ipc_context_program_id_event_signal_clear_and_input_object_lookup() {
        let tls_va = GuestVAddr::new(0x1000_0000);
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("test:hook", || {
                Box::new(ContextHookTester { event_h: None })
            })
            .expect("register");
        let (sess_obj, _gh) = kernel
            .create_and_insert_ipc_session("test:hook".to_owned())
            .expect("sess");
        router
            .attach_port_session(sess_obj, "test:hook")
            .expect("attach");
        let mut mem = MockGuestMem::new();

        let run_plain = |router: &mut IpcRouter,
                         kernel: &mut KernelState,
                         mem: &mut MockGuestMem,
                         cmd_id: u32,
                         move_handles: &[u32]| {
            let mut frame = build_cmif_req(
                CommandType::Request,
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                None,
                cmd_id,
                &[],
            );
            if !move_handles.is_empty() {
                // Rebuild minimal plain frame with move handles in HandleDescriptor.
                frame = [0u8; IPC_BUFFER_SIZE];
                let mut w = 2usize;
                write_word(
                    &mut frame,
                    w,
                    u32::try_from(move_handles.len()).unwrap() << 5,
                );
                w += 1;
                for &mh in move_handles {
                    write_word(&mut frame, w, mh);
                    w += 1;
                }
                let unaligned = w;
                let aligned = (unaligned + 3) & !3;
                let sfci = CmifInHeader {
                    magic: CMIF_IN_MAGIC,
                    version: 0,
                    cmd_id,
                    token: 0,
                }
                .encode();
                frame[aligned * 4..aligned * 4 + 16].copy_from_slice(&sfci);
                let data_words = u16::try_from(aligned + 4 - unaligned).unwrap();
                let hdr = CommandHeader {
                    command_type: CommandType::Request,
                    num_buf_x: 0,
                    num_buf_a: 0,
                    num_buf_b: 0,
                    num_buf_w: 0,
                    data_words,
                    c_descriptor_flags: BufferCFlags::Disabled,
                    enable_handle_descriptor: true,
                }
                .encode();
                write_word(&mut frame, 0, hdr[0]);
                write_word(&mut frame, 1, hdr[1]);
            }
            mem.write_raw(tls_va.get(), &frame);
            assert_eq!(
                router.execute_sync_request(kernel, caller, tls_va, sess_obj, mem),
                ResultCode::SUCCESS
            );
            mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE)
        };

        // 1. program_id()
        let b0 = run_plain(&mut router, &mut kernel, &mut mem, 0, &[]);
        let (rc0, raw0, _, _) = decode_cmif_resp(&b0, false);
        assert_eq!(rc0, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(raw0[..8].try_into().expect("u64")),
            kernel.program_id().get()
        );

        // 2. signal_event() and clear_event()
        let b1 = run_plain(&mut router, &mut kernel, &mut mem, 1, &[]);
        let (rc1, _, _, _) = decode_cmif_resp(&b1, false);
        assert_eq!(rc1, ResultCode::SUCCESS);
        let ev_gh = read_word(&b1, 3);
        let ResolvedHandle::Object(ev_obj) = kernel.handle_table().resolve(ev_gh).expect("ev")
        else {
            panic!("expected event object");
        };
        assert_eq!(
            kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(false)
        );
        let b2 = run_plain(&mut router, &mut kernel, &mut mem, 2, &[]);
        assert_eq!(decode_cmif_resp(&b2, false).0, ResultCode::SUCCESS);
        assert_eq!(
            kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(true)
        );
        let b3 = run_plain(&mut router, &mut kernel, &mut mem, 3, &[]);
        assert_eq!(decode_cmif_resp(&b3, false).0, ResultCode::SUCCESS);
        assert_eq!(
            kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(false)
        );

        // 3. Plain-session input object lookup via move_handles[0].
        let b4 = run_plain(&mut router, &mut kernel, &mut mem, 4, &[]);
        let (rc4, _, mh4, _) = decode_cmif_resp(&b4, false);
        assert_eq!(rc4, ResultCode::SUCCESS);
        let child_gh = mh4[0];
        let b5 = run_plain(&mut router, &mut kernel, &mut mem, 5, &[child_gh]);
        let (rc5, raw5, _, _) = decode_cmif_resp(&b5, false);
        assert_eq!(rc5, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(raw5[..4].try_into().expect("u32")),
            0xABCD
        );
        // Invalid/missing move handle fails closed.
        let b5_miss = run_plain(&mut router, &mut kernel, &mut mem, 5, &[]);
        assert_eq!(
            decode_cmif_resp(&b5_miss, false).0,
            ResultCode::CMIF_INVALID_IN_OBJECT
        );
        let b5_bad = run_plain(&mut router, &mut kernel, &mut mem, 5, &[0xDEAD]);
        assert_eq!(
            decode_cmif_resp(&b5_bad, false).0,
            ResultCode::CMIF_INVALID_IN_OBJECT
        );

        // 4. Domain-session input object lookup via domain_in_objects[0].
        let conv = build_cmif_req(
            CommandType::Control,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            0,
            &[],
        );
        mem.write_raw(tls_va.get(), &conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess_obj, &mut mem),
            ResultCode::SUCCESS
        );
        let dom_create = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::SendMessage,
                input_object_count: 0,
                data_payload_size: 16,
                object_id: 1,
            }),
            4,
            &[],
        );
        mem.write_raw(tls_va.get(), &dom_create);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess_obj, &mut mem),
            ResultCode::SUCCESS
        );
        let dom_resp_buf = mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE);
        let (drc, _, _, dom_out) = decode_cmif_resp(&dom_resp_buf, true);
        assert_eq!(drc, ResultCode::SUCCESS);
        let child_dom_id = dom_out[0];

        let mut dom_lookup = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::SendMessage,
                input_object_count: 1,
                data_payload_size: 16,
                object_id: 1,
            }),
            5,
            &child_dom_id.to_le_bytes(),
        );
        // Domain header payload_size=16 means the 4 bytes after SFCI are domain_in_objects[0].
        mem.write_raw(tls_va.get(), &dom_lookup);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess_obj, &mut mem),
            ResultCode::SUCCESS
        );
        let lookup_buf = mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE);
        let (lrc, lraw, _, _) = decode_cmif_resp(&lookup_buf, true);
        assert_eq!(lrc, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(lraw[..4].try_into().expect("u32")),
            0xABCD
        );

        // Self object ID fails closed (handler is currently taken for dispatch).
        dom_lookup = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(CmifDomainInHeader {
                command: CmifDomainCommand::SendMessage,
                input_object_count: 1,
                data_payload_size: 16,
                object_id: 1,
            }),
            5,
            &1_u32.to_le_bytes(),
        );
        mem.write_raw(tls_va.get(), &dom_lookup);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sess_obj, &mut mem),
            ResultCode::SUCCESS
        );
        let self_buf = mem.read_raw(tls_va.get(), IPC_BUFFER_SIZE);
        assert_eq!(
            decode_cmif_resp(&self_buf, true).0,
            ResultCode::CMIF_INVALID_IN_OBJECT
        );
    }

    #[test]
    fn user_buffer_large_request_and_response_round_trip() {
        struct NoopPhys;
        impl PhysicalMemoryWriter for NoopPhys {
            fn write_physical(
                &mut self,
                _paddr: GuestPAddr,
                _src: &[u8],
                _writer: WriterId,
            ) -> Result<(), ResultCode> {
                Ok(())
            }
        }

        struct EchoLargeHandler;
        impl ServiceHandler for EchoLargeHandler {
            fn service_name(&self) -> &'static str {
                "echo:lg"
            }

            fn interface_name(&self) -> &'static str {
                "echo::ILarge"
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

        let mut registry = ServiceRegistry::new();
        registry
            .register("echo:lg", || Box::new(EchoLargeHandler))
            .unwrap();
        let mut router =
            IpcRouter::with_registry_and_sd(registry, Box::new(MemorySdFs::new())).unwrap();
        let (mut kernel, caller) = make_kernel();
        let mut mem = MockGuestMem::new();
        let buf_va = GuestVAddr::new(0x1000_0000);
        let (sess_obj, _gh) = kernel.create_and_insert_ipc_session("echo:lg").unwrap();
        router.attach_port_session(sess_obj, "echo:lg").unwrap();

        let large_in: Vec<u8> = (0..512_usize)
            .map(|i| u8::try_from(i & 0xFF).unwrap())
            .collect();
        let data_words_usize = 4 + 4 + (large_in.len() / 4);
        let mut req_frame = vec![0u8; 0x1000];
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: u16::try_from(data_words_usize).unwrap(),
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        req_frame[0..4].copy_from_slice(&hdr[0].to_le_bytes());
        req_frame[4..8].copy_from_slice(&hdr[1].to_le_bytes());
        let sfci_off = 4 * 4;
        req_frame[sfci_off..sfci_off + 4].copy_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        req_frame[sfci_off + 8..sfci_off + 12].copy_from_slice(&42_u32.to_le_bytes());
        req_frame[sfci_off + 16..sfci_off + 16 + large_in.len()].copy_from_slice(&large_in);
        mem.write_raw(buf_va.get(), &req_frame);

        let mut phys = NoopPhys;

        // SVC #0x21 (fixed 0x100 TLS buffer) rejects >256 B message.
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, buf_va, sess_obj, &mut mem),
            ResultCode::HIPC_INVALID_MESSAGE
        );

        // SVC #0x22 with 0x1000-byte user buffer echoes the full 512-byte payload.
        assert_eq!(
            router.execute_sync_request_with_user_buffer(
                &mut kernel,
                caller,
                buf_va,
                ByteLen::new(0x1000),
                sess_obj,
                &mut mem,
                &mut phys,
            ),
            ResultCode::SUCCESS
        );
        let resp_bytes = mem.read_raw(buf_va.get(), 0x400);
        let (rc, raw_out, _, _) = decode_cmif_resp(&resp_bytes, false);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert!(raw_out.len() >= large_in.len());
        assert_eq!(&raw_out[..large_in.len()], &large_in[..]);

        // Large user buffer (2 MiB, previously above the artificial 1 MiB cap) succeeds while
        // reading only MAX_HIPC_WIRE_FRAME_BYTES (8 KiB) in Step 1 and writing only the actual
        // encoded reply bytes in Step 3.
        mem.write_raw(buf_va.get(), &req_frame);
        let large_user_buf = 2_u64 * 1024 * 1024;
        assert_eq!(
            router.execute_sync_request_with_user_buffer(
                &mut kernel,
                caller,
                buf_va,
                ByteLen::new(large_user_buf),
                sess_obj,
                &mut mem,
                &mut phys,
            ),
            ResultCode::SUCCESS
        );
        let resp_bytes_2m = mem.read_raw(buf_va.get(), 0x400);
        let (rc_2m, raw_out_2m, _, _) = decode_cmif_resp(&resp_bytes_2m, false);
        assert_eq!(rc_2m, ResultCode::SUCCESS);
        assert!(raw_out_2m.len() >= large_in.len());
        assert_eq!(&raw_out_2m[..large_in.len()], &large_in[..]);
        // Step 1 read cap verified directly: 2 MiB buffer allocates at most MAX_HIPC_WIRE_FRAME_BYTES.
        mem.write_raw(buf_va.get(), &req_frame);
        let precopied_2m = router
            .step1_precopy_with_buffer_size(
                buf_va,
                usize::try_from(large_user_buf).unwrap(),
                &mut mem,
                crate::page_table::HOS_VA_LIMIT_39,
            )
            .expect("2 MiB user buffer precopy");
        assert_eq!(precopied_2m.tls_in.len(), MAX_HIPC_WIRE_FRAME_BYTES);
        assert_eq!(
            precopied_2m.user_buffer_size,
            usize::try_from(large_user_buf).unwrap()
        );
    }

    #[test]
    fn collect_out_buffers_b_preserves_large_handler_output_beyond_generic_copy_cap() {
        let large_len = MAX_BUFFER_COPY_BYTES_PER_DESC + 64;
        let large_addr = 0x2000_0000_u64;
        let mut payload = vec![0x11_u8; large_len];
        payload[MAX_BUFFER_COPY_BYTES_PER_DESC..].fill(0xA5);

        let descs = [
            BufferDescriptorABW {
                address: large_addr,
                size: u64::try_from(large_len).unwrap(),
                flags: 0,
            },
            BufferDescriptorABW {
                address: 0x3000_0000,
                size: 4,
                flags: 0,
            },
            BufferDescriptorABW {
                address: 0x3000_1000,
                size: 0,
                flags: 0,
            },
        ];

        let mut diag = IpcDiagStats::default();
        let collected = collect_out_buffers_b(
            &descs,
            vec![
                (0, payload),
                (1, vec![1, 2, 3, 4, 5, 6]),
                (2, vec![9, 9]),
                (99, vec![7, 7]),
            ],
            &mut diag,
        );
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].0, GuestVAddr::new(large_addr));
        assert_eq!(collected[0].1.len(), large_len);
        assert_eq!(collected[0].1[MAX_BUFFER_COPY_BYTES_PER_DESC - 1], 0x11);
        assert_eq!(collected[0].1[MAX_BUFFER_COPY_BYTES_PER_DESC], 0xA5);
        assert_eq!(collected[0].1[large_len - 1], 0xA5);
        // Output longer than guest descriptor size is still bounded to desc.size and counted.
        assert_eq!(collected[1].0, GuestVAddr::new(0x3000_0000));
        assert_eq!(collected[1].1, vec![1, 2, 3, 4]);
        // Two truncations: desc[1] (6 -> 4) and desc[2] (2 -> 0).
        assert_eq!(diag.out_buffer_b_truncations, 2);
        assert_eq!(
            diag.max_out_buffer_b_bytes,
            u64::try_from(large_len).unwrap()
        );
    }

    #[test]
    fn ipc_diag_stats_tracks_c_truncations_and_step3_reply_overflow_rolls_back() {
        struct HandleSpawningHandler;
        impl ServiceHandler for HandleSpawningHandler {
            fn service_name(&self) -> &'static str {
                "spawn:h"
            }
            fn interface_name(&self) -> &'static str {
                "spawn::IHandle"
            }
            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                &[]
            }
            fn handle_request(
                &mut self,
                ctx: &mut IpcContext<'_>,
                _req: &IpcRequest<'_>,
            ) -> IpcResponse {
                let ev = ctx.create_event(false).expect("event");
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: vec![0xAB; 32],
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::CopyHandle(ev)],
                    always_move_handles: false,
                }
            }
        }

        // 1. C buffer truncation counter verified directly via collect_out_buffers_c.
        let c_descs = [
            BufferDescriptorC {
                address: 0x4000_0000,
                size: 8,
            },
            BufferDescriptorC {
                address: 0x4000_1000,
                size: 4,
            },
            BufferDescriptorC {
                address: 0x4000_2000,
                size: 4,
            },
        ];
        let mut diag = IpcDiagStats::default();
        // Under-capacity (4 < 8) and exact-fit (4 == 4) must NOT count as truncations.
        let exact_c = collect_out_buffers_c(
            &c_descs,
            vec![(0, vec![1, 2, 3, 4]), (2, vec![5, 6, 7, 8])],
            &mut diag,
        );
        assert_eq!(exact_c.len(), 2);
        assert_eq!(exact_c[0].1, vec![1, 2, 3, 4]);
        assert_eq!(exact_c[1].1, vec![5, 6, 7, 8]);
        assert_eq!(diag.out_buffer_c_truncations, 0);
        // Oversized (6 > 4) truncates and increments the counter once.
        let out_c = collect_out_buffers_c(&c_descs, vec![(1, vec![9, 8, 7, 6, 5, 4])], &mut diag);
        assert_eq!(out_c.len(), 1);
        assert_eq!(out_c[0].1, vec![9, 8, 7, 6]);
        assert_eq!(diag.out_buffer_c_truncations, 1);

        // 2. Step 3 verifies `reply.len() <= max_reply_bytes` and rolls back created handles when
        //    the encoded reply exceeds the guest's user buffer size.
        let (mut kernel, caller) = make_kernel();
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("spawn:h", || Box::new(HandleSpawningHandler))
            .unwrap();
        let (sess_obj, _gh) = kernel.create_and_insert_ipc_session("spawn:h").unwrap();
        router.attach_port_session(sess_obj, "spawn:h").unwrap();

        let mut mem = MockGuestMem::new();
        let tls_va = GuestVAddr::new(0x5000_0000);
        let req = build_cmif_req(
            CommandType::Request,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            1,
            &[],
        );
        mem.write_raw(tls_va.get(), &req);

        let handles_before = kernel.handle_table().len();
        let precopied = router
            .step1_precopy(tls_va, &mut mem)
            .expect("step1 precopy");
        let mut wb = router.step2_dispatch(&mut kernel, caller, sess_obj, &precopied);
        assert_eq!(wb.created_guest_handles.len(), 1);
        assert_eq!(kernel.handle_table().len(), handles_before + 1);
        // Shrink max_reply_bytes below tls_out.len() to verify Step 3 fail-closed check + rollback.
        wb.max_reply_bytes = 32;
        let rc = router.step3_writeback_or_rollback(&mut kernel, tls_va, &mut mem, &wb);
        assert_eq!(rc, ResultCode::CMIF_INVALID_OUT_RAW_SIZE);
        assert_eq!(kernel.handle_table().len(), handles_before);
    }
}
