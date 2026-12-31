//! Horizon OS `time:u` / `time:s` / `time:a` pure Layer 1 services (`#![forbid(unsafe_code)]`).
//!
//! Deterministic virtual clock derived solely from `ctx.system_tick()` and
//! `ctx.platform().cntfrq_hz` — zero host wall-clock (`SystemTime::now()` / `Instant::now()`).
//!
//! Implements:
//! - [`SessionClock`] and boot-once [`SessionClock::encode_shared_memory`] (`0x1000` bytes).
//! - [`TimeStaticService`] (`time::IStaticService`) with distinct [`TimeServiceKind`] permissions
//!   for `time:u` (User), `time:a` (Admin), and `time:s` (System), including persistent owned
//!   `KSharedMemory` on cmd `20` (`GetSharedMemoryNativeHandle`) released in `on_close`.
//! - [`SystemClock`] (`time::ISystemClock`), [`SteadyClock`] (`time::ISteadyClock`), and
//!   [`TimeZoneService`] (`time::ITimeZoneService`) with pure checked UTC civil conversion.

use std::sync::{Arc, Mutex};

use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::{ByteLen, KernelObjectHandle};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, PendingTimeClockCommit, ServiceCmdMeta,
    ServiceCmdStatus, ServiceHandler,
};
use crate::kernel_objects::KSharedMemory;
use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;
use crate::services::time_zone::{self, RuleView, TIME_ZONE_RULE_SIZE};

/// Default session base POSIX timestamp (`2025-01-01T00:00:00Z`).
pub const DEFAULT_BASE_POSIX_SECS: i64 = 1_735_689_600;
/// Deterministic non-zero session clock source UUID matching `steady_time_points` and contexts.
pub const SESSION_CLOCK_SOURCE_ID: [u8; 16] = [
    0x56, 0x69, 0x62, 0x65, 0x52, 0x64, 0x65, 0x6E, 0x43, 0x6C, 0x6F, 0x63, 0x6B, 0x53, 0x72, 0x63,
];
/// Exact size of the Horizon OS `time` shared memory page (`0x1000` bytes).
pub const TIME_SHARED_MEMORY_SIZE: usize = 0x1000;
/// Byte offset of `steady_time_points` inside `SharedMemoryStruct`.
pub const TIME_SHM_STEADY_OFFSET: usize = 0x000;
/// Byte offset of `local_system_clock_contexts` inside `SharedMemoryStruct`.
pub const TIME_SHM_LOCAL_CONTEXT_OFFSET: usize = 0x038;
/// Byte offset of `network_system_clock_contexts` inside `SharedMemoryStruct`.
pub const TIME_SHM_NETWORK_CONTEXT_OFFSET: usize = 0x080;
/// Byte offset of `automatic_corrections` inside `SharedMemoryStruct`.
pub const TIME_SHM_AUTO_CORRECTION_OFFSET: usize = 0x0C8;
/// Byte offset of `continuous_adjustment_time_points` inside `SharedMemoryStruct`.
pub const TIME_SHM_CONTINUOUS_ADJUST_OFFSET: usize = 0x0D0;
/// Exact wire size of `LocationName` (`0x24` bytes).
pub const LOCATION_NAME_SIZE: usize = 0x24;
/// Exact wire size of `RuleVersion` (`0x10` bytes).
pub const RULE_VERSION_SIZE: usize = 0x10;
/// Exact wire size of `ClockSnapshot` (`0xD0` bytes).
pub const CLOCK_SNAPSHOT_SIZE: usize = 0xD0;
/// Static command table for `time::IStaticService`.
pub const TIME_STATIC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetStandardUserSystemClock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetStandardNetworkSystemClock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetStandardSteadyClock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetTimeZoneService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetStandardLocalSystemClock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetEphemeralNetworkSystemClock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "GetSharedMemoryNativeHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "SetStandardSteadyClockInternalOffset",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "GetStandardSteadyClockRtcValue",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "IsStandardUserSystemClockAutomaticCorrectionEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "SetStandardUserSystemClockAutomaticCorrectionEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "GetStandardUserSystemClockInitialYear",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "IsStandardNetworkSystemClockAccuracySufficient",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "GetStandardUserSystemClockAutomaticCorrectionUpdatedTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 300,
        name: "CalculateMonotonicSystemClockBaseTimePoint",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 400,
        name: "GetClockSnapshot",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 401,
        name: "GetClockSnapshotFromSystemClockContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 500,
        name: "CalculateStandardUserSystemClockDifferenceByUser",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 501,
        name: "CalculateSpanBetween",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `time::ISystemClock`.
pub const TIME_SYSTEM_CLOCK_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetCurrentTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetCurrentTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetSystemClockContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SetSystemClockContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetOperationEventReadableHandle",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `time::ISteadyClock`.
pub const TIME_STEADY_CLOCK_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetCurrentTimePoint",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetTestOffset",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SetTestOffset",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "GetRtcValue",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "IsRtcResetDetected",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "GetSetupResultValue",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "GetInternalOffset",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `time::ITimeZoneService`.
pub const TIME_ZONE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetDeviceLocationName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetDeviceLocationName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetTotalLocationNameCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "LoadLocationNameList",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "LoadTimeZoneRule",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetTimeZoneRuleVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "GetDeviceLocationNameAndUpdatedTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "SetDeviceLocationNameWithTimeZoneRule",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "ParseTimeZoneBinary",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "GetDeviceLocationNameOperationEventReadableHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "ToCalendarTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "ToCalendarTimeWithMyRule",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "ToPosixTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "ToPosixTimeWithMyRule",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Shared mutable state for a session's virtual system clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct SystemClockState {
    /// POSIX offset (seconds) added to monotonic steady elapsed seconds.
    pub offset: i64,
    /// Clock source UUID matching `steady_time_points` and `SystemClockContext`.
    pub clock_source_id: [u8; 16],
    /// Monotonic HOS `LockFreeAtomicType::m_counter` for double-buffered shared memory.
    ///
    /// Starts at `1` (active slot `1 & 1 == 1`). Each published update increments this counter
    /// and writes the new context into slot `next_counter & 1` while preserving the previous slot.
    pub update_counter: u32,
}

/// Deterministic session virtual clock shared across `time:u`, `time:a`, and `time:s`.
#[derive(Debug, Clone)]
pub struct SessionClock {
    state: Arc<Mutex<SystemClockState>>,
    location: [u8; LOCATION_NAME_SIZE],
    /// `Tz::Rule` of `location`; none means UTC.
    rule: Option<Arc<Vec<u8>>>,
}

/// The time belongs to the state, the place to the device.
impl SaveState for SessionClock {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.state.save(w)?;
        self.location.save(w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let state = SaveState::load(r)?;
        let location = <[u8; LOCATION_NAME_SIZE]>::load(r)?;
        let name = location.split(|&byte| byte == 0).next().unwrap_or(&[]);
        Ok(Self {
            state,
            location,
            rule: (name != b"UTC")
                .then(|| time_zone::rule(name).map(Arc::new))
                .flatten(),
        })
    }
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.state.restore(r)?;
        <[u8; LOCATION_NAME_SIZE]>::load(r).map(drop)
    }
}

impl PartialEq for SessionClock {
    fn eq(&self, other: &Self) -> bool {
        self.snapshot().ok() == other.snapshot().ok()
    }
}

impl Eq for SessionClock {}

impl Default for SessionClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionClock {
    /// Creates a deterministic [`SessionClock`] anchored at `2025-01-01T00:00:00Z`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_base(DEFAULT_BASE_POSIX_SECS, SESSION_CLOCK_SOURCE_ID)
    }

    /// Creates a [`SessionClock`] with an explicit base POSIX timestamp and source UUID.
    #[must_use]
    pub fn with_base(base_posix_secs: i64, clock_source_id: [u8; 16]) -> Self {
        Self {
            state: Arc::new(Mutex::new(SystemClockState {
                offset: base_posix_secs,
                clock_source_id,
                update_counter: 1,
            })),
            location: *b"UTC\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
            rule: None,
        }
    }

    /// Puts the device in `location`, or returns `None` when the system does not list it.
    #[must_use]
    pub fn in_location(mut self, location: &str) -> Option<Self> {
        let rule = time_zone::rule(location.as_bytes())?;
        self.location = [0; LOCATION_NAME_SIZE];
        write_bytes(&mut self.location, 0, location.as_bytes());
        self.rule = Some(Arc::new(rule));
        Some(self)
    }

    /// Name of the place the device is in, filled up with zeros.
    #[must_use]
    pub const fn location(&self) -> [u8; LOCATION_NAME_SIZE] {
        self.location
    }

    fn device_rule(&self) -> Result<Option<RuleView<'_>>, ResultCode> {
        self.rule.as_deref().map(|r| RuleView::new(r)).transpose()
    }

    /// `CalendarTime` and `CalendarAdditionalInfo` of `posix_time` where the device is.
    fn calendar_bytes(&self, posix_time: i64) -> Result<[u8; 0x20], ResultCode> {
        match self.device_rule()? {
            Some(rule) => calendar_bytes_in(&rule, posix_time),
            None => posix_to_utc_calendar_bytes(posix_time),
        }
    }

    /// Returns a snapshot of the current shared `(offset, clock_source_id, update_counter)` state.
    pub fn snapshot(&self) -> Result<SystemClockState, ResultCode> {
        self.state
            .lock()
            .map(|guard| *guard)
            .map_err(|_| ResultCode::KERNEL_INVALID_STATE)
    }

    /// Computes the candidate [`SystemClockState`] and double-buffered shared-memory page for
    /// `ISystemClock::SetCurrentTime` without mutating the committed state yet.
    pub fn prepare_set_current_time(
        &self,
        posix: i64,
        ticks: u64,
        cntfrq_hz: u64,
    ) -> Result<(SystemClockState, [u8; TIME_SHARED_MEMORY_SIZE]), ResultCode> {
        let steady_secs = Self::elapsed_secs(ticks, cntfrq_hz)?;
        let new_offset = posix
            .checked_sub(steady_secs)
            .ok_or(ResultCode::TIME_INVALID_ARGUMENT)?;
        let prev = self.snapshot()?;
        let next = SystemClockState {
            offset: new_offset,
            clock_source_id: prev.clock_source_id,
            update_counter: prev.update_counter.wrapping_add(1),
        };
        Ok((next, encode_shared_memory_transition(prev, next)))
    }

    /// Computes the candidate [`SystemClockState`] and double-buffered shared-memory page for
    /// `ISystemClock::SetSystemClockContext` without mutating the committed state yet.
    pub fn prepare_set_context(
        &self,
        offset: i64,
        clock_source_id: [u8; 16],
    ) -> Result<(SystemClockState, [u8; TIME_SHARED_MEMORY_SIZE]), ResultCode> {
        let prev = self.snapshot()?;
        let next = SystemClockState {
            offset,
            clock_source_id,
            update_counter: prev.update_counter.wrapping_add(1),
        };
        Ok((next, encode_shared_memory_transition(prev, next)))
    }

    /// Commits a previously prepared [`SystemClockState`] after shared-memory publication succeeds.
    pub fn commit_state(&self, next: SystemClockState) -> Result<(), ResultCode> {
        let Ok(mut guard) = self.state.lock() else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        *guard = next;
        Ok(())
    }

    /// Computes monotonic elapsed seconds from virtual `ticks` and `cntfrq_hz`.
    pub fn elapsed_secs(ticks: u64, cntfrq_hz: u64) -> Result<i64, ResultCode> {
        let secs = ticks
            .checked_div(cntfrq_hz)
            .ok_or(ResultCode::TIME_INVALID_ARGUMENT)?;
        i64::try_from(secs).map_err(|_| ResultCode::TIME_OVERFLOW)
    }

    /// Computes current virtual POSIX time (`offset + elapsed_secs`).
    pub fn current_posix_secs(&self, ticks: u64, cntfrq_hz: u64) -> Result<i64, ResultCode> {
        let elapsed = Self::elapsed_secs(ticks, cntfrq_hz)?;
        let state = self.snapshot()?;
        state
            .offset
            .checked_add(elapsed)
            .ok_or(ResultCode::TIME_OVERFLOW)
    }

    /// Encodes the `0x1000`-byte `time` `SharedMemoryStruct` for the current committed state.
    pub fn encode_shared_memory(&self) -> Result<[u8; TIME_SHARED_MEMORY_SIZE], ResultCode> {
        let state = self.snapshot()?;
        Ok(encode_shared_memory_transition(state, state))
    }
}

fn write_steady_slot(buf: &mut [u8; TIME_SHARED_MEMORY_SIZE], slot_is_one: bool, uuid: &[u8; 16]) {
    let base = if slot_is_one { 0x020 } else { 0x008 };
    write_i64_le(buf, base, 0);
    write_bytes(buf, base.saturating_add(8), uuid);
}

fn write_context_slot(
    buf: &mut [u8; TIME_SHARED_MEMORY_SIZE],
    table_base: usize,
    slot_is_one: bool,
    state: SystemClockState,
) {
    let base = if slot_is_one {
        table_base.saturating_add(0x28)
    } else {
        table_base.saturating_add(8)
    };
    write_i64_le(buf, base, state.offset);
    write_i64_le(buf, base.saturating_add(8), 0);
    write_bytes(buf, base.saturating_add(16), &state.clock_source_id);
}

fn write_continuous_adjustment_slot(
    buf: &mut [u8; TIME_SHARED_MEMORY_SIZE],
    slot_is_one: bool,
    uuid: &[u8; 16],
) {
    // `LockFreeAtomicType<ContinuousAdjustmentTimePoint>` at `0x0D0`: `u32 m_counter` + 4 B pad,
    // followed by two `0x38`-byte slots (`0x0D8`, `0x110`), each with `clock_source_id` at `+0x28`.
    let base: usize = if slot_is_one { 0x110 } else { 0x0D8 };
    write_bytes(buf, base.saturating_add(0x28), uuid);
}

fn encode_shared_memory_transition(
    prev: SystemClockState,
    next: SystemClockState,
) -> [u8; TIME_SHARED_MEMORY_SIZE] {
    let mut buf = [0u8; TIME_SHARED_MEMORY_SIZE];
    let prev_slot_is_one = (prev.update_counter & 1) != 0;
    let next_slot_is_one = (next.update_counter & 1) != 0;

    // 0x000: steady_time_points (LockFreeAtomicType<SteadyClockTimePoint>, 0x18 B per slot).
    write_u32_le(&mut buf, TIME_SHM_STEADY_OFFSET, next.update_counter);
    write_steady_slot(&mut buf, prev_slot_is_one, &prev.clock_source_id);
    write_steady_slot(&mut buf, next_slot_is_one, &next.clock_source_id);

    // 0x038: local_system_clock_contexts (LockFreeAtomicType<SystemClockContext>, 0x20 B per slot).
    write_u32_le(&mut buf, TIME_SHM_LOCAL_CONTEXT_OFFSET, next.update_counter);
    write_context_slot(
        &mut buf,
        TIME_SHM_LOCAL_CONTEXT_OFFSET,
        prev_slot_is_one,
        prev,
    );
    write_context_slot(
        &mut buf,
        TIME_SHM_LOCAL_CONTEXT_OFFSET,
        next_slot_is_one,
        next,
    );

    // 0x080: network_system_clock_contexts (LockFreeAtomicType<SystemClockContext>, 0x20 B per slot).
    write_u32_le(
        &mut buf,
        TIME_SHM_NETWORK_CONTEXT_OFFSET,
        next.update_counter,
    );
    write_context_slot(
        &mut buf,
        TIME_SHM_NETWORK_CONTEXT_OFFSET,
        prev_slot_is_one,
        prev,
    );
    write_context_slot(
        &mut buf,
        TIME_SHM_NETWORK_CONTEXT_OFFSET,
        next_slot_is_one,
        next,
    );

    // 0x0C8: automatic_corrections (m_counter = 1, m_value = [0, 0], pad = [0, 0]).
    write_u32_le(&mut buf, TIME_SHM_AUTO_CORRECTION_OFFSET, 1);

    // 0x0D0: continuous_adjustment_time_points (LockFreeAtomicType<ContinuousAdjustmentTimePoint>,
    // 0x38 B per slot; must carry the active steady `clock_source_id` or `clock_gettime` returns EAGAIN).
    write_u32_le(
        &mut buf,
        TIME_SHM_CONTINUOUS_ADJUST_OFFSET,
        next.update_counter,
    );
    write_continuous_adjustment_slot(&mut buf, prev_slot_is_one, &prev.clock_source_id);
    write_continuous_adjustment_slot(&mut buf, next_slot_is_one, &next.clock_source_id);

    buf
}

/// Distinct permission level for each Horizon OS `time:*` port (`time:u`, `time:a`, `time:s`,
/// `time:r`, `time:su`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum TimeServiceKind {
    /// `time:u` — User (read-only).
    User,
    /// `time:a` — Admin / Menu (may write local/user clocks and timezone).
    Admin,
    /// `time:s` — System (system service permissions, distinct from `time:u`).
    System,
    /// `time:r` — Repair (may write steady clock).
    Repair,
    /// `time:su` — `SystemUser` (may read uninitialized clocks).
    SystemUser,
}

impl TimeServiceKind {
    /// Returns the registered `sm:` service name for this port kind.
    #[must_use]
    pub const fn service_name(self) -> &'static str {
        match self {
            Self::User => "time:u",
            Self::Admin => "time:a",
            Self::System => "time:s",
            Self::Repair => "time:r",
            Self::SystemUser => "time:su",
        }
    }

    /// Returns whether this port permits writing the local/user system clock.
    #[must_use]
    pub const fn can_write_local_clock(self) -> bool {
        matches!(self, Self::Admin)
    }

    /// Returns whether this port permits writing the device timezone.
    #[must_use]
    pub const fn can_write_timezone(self) -> bool {
        matches!(self, Self::Admin)
    }

    /// Returns whether this port permits writing the steady clock (`time:r`).
    #[must_use]
    pub const fn can_write_steady_clock(self) -> bool {
        matches!(self, Self::Repair)
    }

    /// Returns whether this port holds system-level time permissions (`time:s`).
    #[must_use]
    pub const fn is_system(self) -> bool {
        matches!(self, Self::System)
    }
}

/// Horizon OS `time::IStaticService` handler for `time:u`, `time:a`, and `time:s`.
#[derive(Debug, viberden_state::SaveState)]
pub struct TimeStaticService {
    kind: TimeServiceKind,
    clock: SessionClock,
    shm_handle: Option<KernelObjectHandle>,
}

impl TimeStaticService {
    /// Creates a new `time::IStaticService` for `kind` backed by `clock`.
    #[must_use]
    pub const fn new(kind: TimeServiceKind, clock: SessionClock) -> Self {
        Self {
            kind,
            clock,
            shm_handle: None,
        }
    }

    /// Returns the permission kind of this static time service instance.
    #[must_use]
    pub const fn kind(&self) -> TimeServiceKind {
        self.kind
    }

    fn handle_get_shared_memory_native_handle(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(existing) = self.shm_handle {
            existing
        } else {
            let Some(paddr) = ctx.time_shared_memory_paddr() else {
                return IpcResponse::err(ResultCode::TIME_CLOCK_UNINITIALIZED);
            };
            let shm = KSharedMemory {
                paddr,
                size: ByteLen::new(TIME_SHARED_MEMORY_SIZE as u64),
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            };
            match ctx.create_owned_shared_memory(shm) {
                Ok(h) => {
                    self.shm_handle = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(obj_h)],
            always_move_handles: false,
        }
    }

    fn handle_calc_monotonic_base_time_point(&self, req: &IpcRequest<'_>) -> IpcResponse {
        // SystemClockContext layout (0x20 bytes):
        //   0x00..0x08: offset (i64)
        //   0x08..0x10: steady_time_point.time_point (i64)
        //   0x10..0x20: steady_time_point.source_id ([u8; 16])
        let (Some(offset), Some(source_id)) =
            (read_i64_le(req.raw_in, 0), req.raw_in.get(0x10..0x20))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let state = match self.clock.snapshot() {
            Ok(s) => s,
            Err(rc) => return IpcResponse::err(rc),
        };
        if source_id != state.clock_source_id.as_slice() {
            return IpcResponse::err(ResultCode::TIME_CLOCK_MISMATCH);
        }
        // In Horizon `StaticService::CalculateMonotonicSystemClockBaseTimePoint`,
        // `out = (context.offset + steady_tp) - (current_time_ns / 1e9)`. Since `SessionClock`
        // uses a zero steady-clock internal offset (`steady_tp == elapsed_secs`), this reduces
        // directly to `context.offset`.
        IpcResponse::ok_raw(offset.to_le_bytes().to_vec())
    }

    fn handle_get_clock_snapshot(&self, ctx: &IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&time_type) = req.raw_in.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let state = match self.clock.snapshot() {
            Ok(s) => s,
            Err(rc) => return IpcResponse::err(rc),
        };
        let sys_ctx = encode_system_clock_context(state.offset, 0, state.clock_source_id);
        self.build_clock_snapshot_response(ctx, req, time_type, &sys_ctx, &sys_ctx)
    }

    fn handle_get_clock_snapshot_from_context(
        &self,
        ctx: &IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        // Input: u8 type (padded to 8B) + SystemClockContext user (0x20B) + network (0x20B) = 0x48B.
        if req.raw_in.len() < 0x48 {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(&time_type) = req.raw_in.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let (Some(user_ctx_slice), Some(net_ctx_slice)) =
            (req.raw_in.get(0x08..0x28), req.raw_in.get(0x28..0x48))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let (Ok(user_ctx), Ok(net_ctx)) = (
            <[u8; 0x20]>::try_from(user_ctx_slice),
            <[u8; 0x20]>::try_from(net_ctx_slice),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        self.build_clock_snapshot_response(ctx, req, time_type, &user_ctx, &net_ctx)
    }

    fn build_clock_snapshot_response(
        &self,
        ctx: &IpcContext<'_>,
        req: &IpcRequest<'_>,
        time_type: u8,
        user_ctx: &[u8; 0x20],
        net_ctx: &[u8; 0x20],
    ) -> IpcResponse {
        if time_type > 2 {
            return IpcResponse::err(ResultCode::TIME_INVALID_ARGUMENT);
        }
        let Some(&out_cap) = req.buffer_c_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if out_cap < CLOCK_SNAPSHOT_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }

        let ticks = ctx.system_tick();
        let freq = u64::from(ctx.platform().cntfrq_hz);
        let elapsed = match SessionClock::elapsed_secs(ticks, freq) {
            Ok(v) => v,
            Err(rc) => return IpcResponse::err(rc),
        };
        let state = match self.clock.snapshot() {
            Ok(s) => s,
            Err(rc) => return IpcResponse::err(rc),
        };
        if user_ctx.get(0x10..0x20) != Some(&state.clock_source_id) {
            return IpcResponse::err(ResultCode::TIME_CLOCK_MISMATCH);
        }
        let Some(user_offset) = read_i64_le(user_ctx, 0x00) else {
            return IpcResponse::err(ResultCode::TIME_INVALID_ARGUMENT);
        };
        let Some(user_secs) = user_offset.checked_add(elapsed) else {
            return IpcResponse::err(ResultCode::TIME_OVERFLOW);
        };
        let net_secs = if net_ctx.get(0x10..0x20) == Some(&state.clock_source_id) {
            read_i64_le(net_ctx, 0x00)
                .and_then(|off| off.checked_add(elapsed))
                .unwrap_or(0)
        } else {
            0
        };
        let user_cal = match self.clock.calendar_bytes(user_secs) {
            Ok(b) => b,
            Err(rc) => return IpcResponse::err(rc),
        };
        let net_cal = match self.clock.calendar_bytes(net_secs) {
            Ok(b) => b,
            Err(rc) => return IpcResponse::err(rc),
        };

        let mut snap = [0u8; CLOCK_SNAPSHOT_SIZE];
        write_bytes(&mut snap, 0x00, user_ctx);
        write_bytes(&mut snap, 0x20, net_ctx);
        write_i64_le(&mut snap, 0x40, user_secs);
        write_i64_le(&mut snap, 0x48, net_secs);
        if let Some(cal_time) = user_cal.get(0x00..0x08) {
            write_bytes(&mut snap, 0x50, cal_time);
        }
        if let Some(cal_time) = net_cal.get(0x00..0x08) {
            write_bytes(&mut snap, 0x58, cal_time);
        }
        if let Some(cal_add) = user_cal.get(0x08..0x20) {
            write_bytes(&mut snap, 0x60, cal_add);
        }
        if let Some(cal_add) = net_cal.get(0x08..0x20) {
            write_bytes(&mut snap, 0x78, cal_add);
        }
        write_i64_le(&mut snap, 0x90, elapsed);
        write_bytes(&mut snap, 0x98, &state.clock_source_id);
        write_bytes(&mut snap, 0xA8, &self.clock.location());
        if let Some(slot) = snap.get_mut(0xCD) {
            *slot = time_type;
        }

        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: vec![(0, snap.to_vec())],
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_calc_user_clock_diff(req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(a), Some(b)) = (req.buffers_x.first(), req.buffers_x.get(1)) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if a.len() < CLOCK_SNAPSHOT_SIZE || b.len() < CLOCK_SNAPSHOT_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let (Some(a_user_ctx), Some(b_user_ctx)) = (a.get(0x00..0x20), b.get(0x00..0x20)) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let (Some(a_user_id), Some(b_user_id)) = (a.get(0x10..0x20), b.get(0x10..0x20)) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if a_user_ctx == b_user_ctx || a_user_id != b_user_id {
            return IpcResponse::ok_raw(0_i64.to_le_bytes().to_vec());
        }
        let (Some(a_off), Some(b_off)) = (read_i64_le(a, 0x00), read_i64_le(b, 0x00)) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let Some(diff_secs) = b_off.checked_sub(a_off) else {
            return IpcResponse::err(ResultCode::TIME_OVERFLOW);
        };
        let Some(diff_nanos) = diff_secs.checked_mul(1_000_000_000) else {
            return IpcResponse::err(ResultCode::TIME_OVERFLOW);
        };
        let a_auto = a.get(0xCC).copied().unwrap_or(0) != 0;
        let b_auto = b.get(0xCC).copied().unwrap_or(0) != 0;
        if !a_auto || !b_auto {
            return IpcResponse::ok_raw(diff_nanos.to_le_bytes().to_vec());
        }
        let a_net_matches = a.get(0x30..0x40) == a.get(0x98..0xA8);
        let b_net_matches = b.get(0x30..0x40) == b.get(0x98..0xA8);
        if a_net_matches || b_net_matches {
            return IpcResponse::ok_raw(0_i64.to_le_bytes().to_vec());
        }
        IpcResponse::ok_raw(diff_nanos.to_le_bytes().to_vec())
    }

    fn handle_calc_span_between(req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(a), Some(b)) = (req.buffers_x.first(), req.buffers_x.get(1)) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if a.len() < CLOCK_SNAPSHOT_SIZE || b.len() < CLOCK_SNAPSHOT_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let span_secs = if a.get(0x98..0xA8) == b.get(0x98..0xA8) {
            let (Some(a_tp), Some(b_tp)) = (read_i64_le(a, 0x90), read_i64_le(b, 0x90)) else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
            };
            b_tp.checked_sub(a_tp)
        } else {
            let (Some(a_net), Some(b_net)) = (read_i64_le(a, 0x48), read_i64_le(b, 0x48)) else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
            };
            if a_net == 0 || b_net == 0 {
                return IpcResponse::err(ResultCode::TIME_INVALID_ARGUMENT);
            }
            b_net.checked_sub(a_net)
        };
        let Some(span_secs) = span_secs else {
            return IpcResponse::err(ResultCode::TIME_OVERFLOW);
        };
        let Some(span_nanos) = span_secs.checked_mul(1_000_000_000) else {
            return IpcResponse::err(ResultCode::TIME_OVERFLOW);
        };
        IpcResponse::ok_raw(span_nanos.to_le_bytes().to_vec())
    }
}

impl ServiceHandler for TimeStaticService {
    crate::ipc::saved_service!(TimeStaticService);

    fn service_name(&self) -> &'static str {
        self.kind.service_name()
    }

    fn interface_name(&self) -> &'static str {
        "time::IStaticService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        TIME_STATIC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 1 | 4 | 5 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(SystemClock::new(
                    self.kind,
                    self.clock.clone(),
                )))],
                always_move_handles: false,
            },
            2 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(SteadyClock::new(
                    self.kind,
                    self.clock.clone(),
                )))],
                always_move_handles: false,
            },
            3 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(TimeZoneService::with_clock(
                    self.kind,
                    self.clock.clone(),
                )))],
                always_move_handles: false,
            },
            20 => self.handle_get_shared_memory_native_handle(ctx),
            50 => {
                if self.kind.can_write_steady_clock() {
                    if read_i64_le(req.raw_in, 0).is_none() {
                        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                    }
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::TIME_PERMISSION_DENIED)
                }
            }
            51 => match self
                .clock
                .current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
            {
                Ok(secs) => IpcResponse::ok_raw(secs.to_le_bytes().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            },
            100 => IpcResponse::ok_raw(vec![0_u8]),
            101 => {
                if !self.kind.can_write_local_clock() {
                    return IpcResponse::err(ResultCode::TIME_PERMISSION_DENIED);
                }
                if req.raw_in.is_empty() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            102 => IpcResponse::ok_raw(2025_i32.to_le_bytes().to_vec()),
            200 => IpcResponse::ok_raw(vec![1_u8]),
            201 => match self.clock.snapshot() {
                Ok(state) => {
                    let mut out = Vec::with_capacity(0x18);
                    out.extend_from_slice(&0_i64.to_le_bytes());
                    out.extend_from_slice(&state.clock_source_id);
                    IpcResponse::ok_raw(out)
                }
                Err(rc) => IpcResponse::err(rc),
            },
            300 => self.handle_calc_monotonic_base_time_point(req),
            400 => self.handle_get_clock_snapshot(ctx, req),
            401 => self.handle_get_clock_snapshot_from_context(ctx, req),
            500 => Self::handle_calc_user_clock_diff(req),
            501 => Self::handle_calc_span_between(req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(obj_h) = self.shm_handle.take() {
            let _ = ctx.release_service_ref(obj_h);
        }
    }
}

/// Horizon OS `time::ISystemClock` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct SystemClock {
    kind: TimeServiceKind,
    clock: SessionClock,
    operation_event: Option<KernelObjectHandle>,
}

impl SystemClock {
    /// Creates a new `time::ISystemClock` sub-interface.
    #[must_use]
    pub const fn new(kind: TimeServiceKind, clock: SessionClock) -> Self {
        Self {
            kind,
            clock,
            operation_event: None,
        }
    }

    fn handle_get_operation_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let ev = if let Some(existing) = self.operation_event {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.operation_event = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(ev)],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for SystemClock {
    crate::ipc::saved_service!(SystemClock);

    fn service_name(&self) -> &'static str {
        self.kind.service_name()
    }

    fn interface_name(&self) -> &'static str {
        "time::ISystemClock"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        TIME_SYSTEM_CLOCK_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => match self
                .clock
                .current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
            {
                Ok(secs) => IpcResponse::ok_raw(secs.to_le_bytes().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            },
            1 => {
                if !self.kind.can_write_local_clock() {
                    return IpcResponse::err(ResultCode::TIME_PERMISSION_DENIED);
                }
                let Some(posix) = read_i64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let (next_state, page_bytes) = match self.clock.prepare_set_current_time(
                    posix,
                    ctx.system_tick(),
                    u64::from(ctx.platform().cntfrq_hz),
                ) {
                    Ok(prepared) => prepared,
                    Err(rc) => return IpcResponse::err(rc),
                };
                if let Some(paddr) = ctx.time_shared_memory_paddr() {
                    ctx.defer_time_clock_commit(PendingTimeClockCommit {
                        paddr,
                        page_bytes: Box::new(page_bytes),
                        clock: self.clock.clone(),
                        next_state,
                    });
                    IpcResponse::ok()
                } else {
                    match self.clock.commit_state(next_state) {
                        Ok(()) => IpcResponse::ok(),
                        Err(rc) => IpcResponse::err(rc),
                    }
                }
            }
            2 => match self.clock.snapshot() {
                Ok(state) => {
                    let ctx_bytes =
                        encode_system_clock_context(state.offset, 0, state.clock_source_id);
                    IpcResponse::ok_raw(ctx_bytes.to_vec())
                }
                Err(rc) => IpcResponse::err(rc),
            },
            3 => {
                if !self.kind.can_write_local_clock() {
                    return IpcResponse::err(ResultCode::TIME_PERMISSION_DENIED);
                }
                let (Some(offset), Some(source_slice)) =
                    (read_i64_le(req.raw_in, 0), req.raw_in.get(0x10..0x20))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(source_id): Result<[u8; 16], _> = source_slice.try_into() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let (next_state, page_bytes) =
                    match self.clock.prepare_set_context(offset, source_id) {
                        Ok(prepared) => prepared,
                        Err(rc) => return IpcResponse::err(rc),
                    };
                if let Some(paddr) = ctx.time_shared_memory_paddr() {
                    ctx.defer_time_clock_commit(PendingTimeClockCommit {
                        paddr,
                        page_bytes: Box::new(page_bytes),
                        clock: self.clock.clone(),
                        next_state,
                    });
                    IpcResponse::ok()
                } else {
                    match self.clock.commit_state(next_state) {
                        Ok(()) => IpcResponse::ok(),
                        Err(rc) => IpcResponse::err(rc),
                    }
                }
            }
            4 => self.handle_get_operation_event(ctx),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.operation_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

/// Horizon OS `time::ISteadyClock` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct SteadyClock {
    kind: TimeServiceKind,
    clock: SessionClock,
}

impl SteadyClock {
    /// Creates a new `time::ISteadyClock` sub-interface.
    #[must_use]
    pub const fn new(kind: TimeServiceKind, clock: SessionClock) -> Self {
        Self { kind, clock }
    }
}

impl ServiceHandler for SteadyClock {
    crate::ipc::saved_service!(SteadyClock);

    fn service_name(&self) -> &'static str {
        self.kind.service_name()
    }

    fn interface_name(&self) -> &'static str {
        "time::ISteadyClock"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        TIME_STEADY_CLOCK_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => match (
                SessionClock::elapsed_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz)),
                self.clock.snapshot(),
            ) {
                (Ok(secs), Ok(state)) => {
                    let mut out = Vec::with_capacity(0x18);
                    out.extend_from_slice(&secs.to_le_bytes());
                    out.extend_from_slice(&state.clock_source_id);
                    IpcResponse::ok_raw(out)
                }
                (Err(rc), _) | (_, Err(rc)) => IpcResponse::err(rc),
            },
            2 | 200 => IpcResponse::ok_raw(0_i64.to_le_bytes().to_vec()),
            3 => {
                if self.kind.can_write_steady_clock() {
                    if read_i64_le(req.raw_in, 0).is_none() {
                        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                    }
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::TIME_PERMISSION_DENIED)
                }
            }
            100 => match self
                .clock
                .current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
            {
                Ok(secs) => IpcResponse::ok_raw(secs.to_le_bytes().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            },
            101 => IpcResponse::ok_raw(vec![0_u8]),
            102 => IpcResponse::ok_raw(ResultCode::SUCCESS.raw().to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `time::ITimeZoneService` sub-interface (pure UTC rule).
#[derive(Debug, viberden_state::SaveState)]
pub struct TimeZoneService {
    kind: TimeServiceKind,
    clock: SessionClock,
    operation_event: Option<KernelObjectHandle>,
}

impl TimeZoneService {
    /// Creates a new `time::ITimeZoneService` sub-interface using the default [`SessionClock`].
    #[must_use]
    pub fn new(kind: TimeServiceKind) -> Self {
        Self::with_clock(kind, SessionClock::new())
    }

    /// Creates a new `time::ITimeZoneService` sub-interface bound to `clock`.
    #[must_use]
    pub const fn with_clock(kind: TimeServiceKind, clock: SessionClock) -> Self {
        Self {
            kind,
            clock,
            operation_event: None,
        }
    }

    fn handle_get_operation_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let ev = if let Some(existing) = self.operation_event {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.operation_event = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(ev)],
            always_move_handles: false,
        }
    }

    fn handle_load_location_name_list(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(index) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let max_slots = cap / LOCATION_NAME_SIZE;
        let Ok(start) = usize::try_from(index) else {
            return IpcResponse::err(ResultCode::TIME_INVALID_ARGUMENT);
        };
        let count = time_zone::location_count()
            .saturating_sub(start)
            .min(max_slots);
        let Some(byte_len) = count.checked_mul(LOCATION_NAME_SIZE) else {
            return IpcResponse::err(ResultCode::TIME_OVERFLOW);
        };
        let mut out_buf = vec![0u8; byte_len];
        let (slots, _) = out_buf.as_chunks_mut::<LOCATION_NAME_SIZE>();
        for (slot, name) in slots
            .iter_mut()
            .zip(time_zone::location_names().skip(start))
        {
            write_bytes(slot, 0, name);
        }
        let Ok(count_u32) = u32::try_from(count) else {
            return IpcResponse::err(ResultCode::TIME_OVERFLOW);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: count_u32.to_le_bytes().to_vec(),
            out_buffers_b: vec![(0, out_buf)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_load_time_zone_rule(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(name_raw) = req.raw_in.get(..LOCATION_NAME_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if cap < TIME_ZONE_RULE_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(rule) = decode_cstr(name_raw).and_then(|name| time_zone::rule(name.as_bytes()))
        else {
            return IpcResponse::err(ResultCode::TIME_INVALID_ARGUMENT);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: vec![(0, rule)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_to_calendar_time_with_rule(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(posix_time) = read_i64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(rule_bytes) = req.buffers_a.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        match RuleView::new(rule_bytes).and_then(|rule| calendar_bytes_in(&rule, posix_time)) {
            Ok(bytes) => IpcResponse::ok_raw(bytes.to_vec()),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_to_posix_time(&self, req: &IpcRequest<'_>, use_in_rule: bool) -> IpcResponse {
        let Some(cal_raw) = req.raw_in.get(..8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let rule = if use_in_rule {
            let Some(rule_bytes) = req.buffers_a.first() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
            };
            match RuleView::new(rule_bytes) {
                Ok(rule) => Some(rule),
                Err(rc) => return IpcResponse::err(rc),
            }
        } else {
            match self.clock.device_rule() {
                Ok(rule) => rule,
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        let Some(&cap) = req.buffer_c_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if cap < 8 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let moments =
            utc_calendar_bytes_to_posix(cal_raw).and_then(|as_utc| match (as_utc, &rule) {
                (None, _) => Ok(Vec::new()),
                (Some(utc), None) => Ok(vec![utc]),
                (Some(local), Some(rule)) => rule.moments_of(local),
            });
        let mut moments = match moments {
            Ok(moments) => moments,
            Err(rc) => return IpcResponse::err(rc),
        };
        moments.truncate(cap / 8);
        let count = u32::try_from(moments.len()).unwrap_or(0);
        let bytes: Vec<u8> = moments.iter().flat_map(|t| t.to_le_bytes()).collect();
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: count.to_le_bytes().to_vec(),
            out_buffers_b: Vec::new(),
            out_buffers_c: if bytes.is_empty() {
                Vec::new()
            } else {
                vec![(0, bytes)]
            },
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for TimeZoneService {
    crate::ipc::saved_service!(TimeZoneService);

    fn service_name(&self) -> &'static str {
        self.kind.service_name()
    }

    fn interface_name(&self) -> &'static str {
        "time::ITimeZoneService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        TIME_ZONE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok_raw(self.clock.location().to_vec()),
            1 => {
                if !self.kind.can_write_timezone() {
                    return IpcResponse::err(ResultCode::TIME_PERMISSION_DENIED);
                }
                if req.raw_in.get(..LOCATION_NAME_SIZE).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            2 => {
                let count = u32::try_from(time_zone::location_count()).unwrap_or(0);
                IpcResponse::ok_raw(count.to_le_bytes().to_vec())
            }
            3 => Self::handle_load_location_name_list(req),
            4 => Self::handle_load_time_zone_rule(req),
            5 => {
                let mut ver = [0u8; RULE_VERSION_SIZE];
                write_bytes(&mut ver, 0, time_zone::rule_version());
                IpcResponse::ok_raw(ver.to_vec())
            }
            6 => match self.clock.snapshot() {
                Ok(state) => {
                    // Out<LocationName> (0x24 B) + 4 B alignment pad + Out<SteadyClockTimePoint> (0x18 B) = 0x40 B.
                    let mut out = [0u8; 0x40];
                    write_bytes(&mut out, 0x00, &self.clock.location());
                    write_i64_le(&mut out, 0x28, 0);
                    write_bytes(&mut out, 0x30, &state.clock_source_id);
                    IpcResponse::ok_raw(out.to_vec())
                }
                Err(rc) => IpcResponse::err(rc),
            },
            7 => {
                if !self.kind.can_write_timezone() {
                    return IpcResponse::err(ResultCode::TIME_PERMISSION_DENIED);
                }
                if req.raw_in.get(..LOCATION_NAME_SIZE).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                if req.buffers_a.is_empty() && req.buffers_x.is_empty() {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
                }
                IpcResponse::ok()
            }
            8 => {
                let Some(file) = req.buffers_a.first().or_else(|| req.buffers_x.first()) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
                };
                let Some(rule) = time_zone::rule_from_file(file) else {
                    return IpcResponse::err(ResultCode::TIME_INVALID_ARGUMENT);
                };
                if let Some(&cap) = req.buffer_b_lens.first() {
                    if cap < TIME_ZONE_RULE_SIZE {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
                    }
                    return IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: vec![(0, rule)],
                        out_buffers_c: Vec::new(),
                        out_objects: Vec::new(),
                        always_move_handles: false,
                    };
                }
                if let Some(&cap) = req.buffer_c_lens.first() {
                    if cap < TIME_ZONE_RULE_SIZE {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
                    }
                    return IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: vec![(0, rule)],
                        out_objects: Vec::new(),
                        always_move_handles: false,
                    };
                }
                IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE)
            }
            20 => self.handle_get_operation_event(ctx),
            100 => Self::handle_to_calendar_time_with_rule(req),
            101 => {
                let Some(posix_time) = read_i64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match self.clock.calendar_bytes(posix_time) {
                    Ok(bytes) => IpcResponse::ok_raw(bytes.to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            201 => self.handle_to_posix_time(req, true),
            202 => self.handle_to_posix_time(req, false),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.operation_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

fn encode_system_clock_context(
    offset: i64,
    steady_time_point: i64,
    clock_source_id: [u8; 16],
) -> [u8; 0x20] {
    let mut out = [0u8; 0x20];
    write_i64_le(&mut out, 0x00, offset);
    write_i64_le(&mut out, 0x08, steady_time_point);
    write_bytes(&mut out, 0x10, &clock_source_id);
    out
}

/// Pure checked UTC conversion from `posix_time` to `CalendarTime (8 B) + CalendarAdditionalInfo (24 B)`.
pub fn posix_to_utc_calendar_bytes(posix_time: i64) -> Result<[u8; 0x20], ResultCode> {
    posix_to_calendar_bytes_with_offset(posix_time, 0, 0, *b"UTC\0\0\0\0\0")
}

fn calendar_bytes_in(rule: &RuleView<'_>, posix_time: i64) -> Result<[u8; 0x20], ResultCode> {
    let local = rule.offset_at(posix_time)?;
    let is_dst = i32::from(local.is_dst);
    posix_to_calendar_bytes_with_offset(posix_time, local.ut_offset, is_dst, local.name)
}

fn posix_to_calendar_bytes_with_offset(
    posix_time: i64,
    ut_offset: i32,
    is_dst: i32,
    zone_name: [u8; 8],
) -> Result<[u8; 0x20], ResultCode> {
    let local_time = posix_time
        .checked_add(i64::from(ut_offset))
        .ok_or(ResultCode::TIME_OVERFLOW)?;
    let days = local_time.div_euclid(86_400);
    let rem_secs = local_time.rem_euclid(86_400);

    let hour = i8::try_from(rem_secs / 3_600).map_err(|_| ResultCode::TIME_OVERFLOW)?;
    let minute = i8::try_from((rem_secs % 3_600) / 60).map_err(|_| ResultCode::TIME_OVERFLOW)?;
    let second = i8::try_from(rem_secs % 60).map_err(|_| ResultCode::TIME_OVERFLOW)?;

    // 1970-01-01 was Thursday (4, where 0 = Sunday).
    let dow_i64 = days
        .checked_add(4)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .rem_euclid(7);
    let day_of_week = i32::try_from(dow_i64).map_err(|_| ResultCode::TIME_OVERFLOW)?;

    // Howard Hinnant civil-from-days algorithm using checked i64 arithmetic.
    let z = days.checked_add(719_468).ok_or(ResultCode::TIME_OVERFLOW)?;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097); // [0, 146096]
    let yoe = (doe
        .checked_sub(doe / 1_460)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(doe / 36_524)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_sub(doe / 146_096)
        .ok_or(ResultCode::TIME_OVERFLOW)?)
        / 365; // [0, 399]
    let y_base = yoe
        .checked_add(era.checked_mul(400).ok_or(ResultCode::TIME_OVERFLOW)?)
        .ok_or(ResultCode::TIME_OVERFLOW)?;
    let yoe_365 = yoe.checked_mul(365).ok_or(ResultCode::TIME_OVERFLOW)?;
    let doy_march = doe
        .checked_sub(
            yoe_365
                .checked_add(yoe / 4)
                .ok_or(ResultCode::TIME_OVERFLOW)?
                .checked_sub(yoe / 100)
                .ok_or(ResultCode::TIME_OVERFLOW)?,
        )
        .ok_or(ResultCode::TIME_OVERFLOW)?; // [0, 365]
    let mp = (doy_march
        .checked_mul(5)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(2)
        .ok_or(ResultCode::TIME_OVERFLOW)?)
        / 153; // [0, 11]
    let day_i64 = doy_march
        .checked_sub(
            (mp.checked_mul(153)
                .ok_or(ResultCode::TIME_OVERFLOW)?
                .checked_add(2)
                .ok_or(ResultCode::TIME_OVERFLOW)?)
                / 5,
        )
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(1)
        .ok_or(ResultCode::TIME_OVERFLOW)?; // [1, 31]
    let month_i64 = if mp < 10 {
        mp.checked_add(3).ok_or(ResultCode::TIME_OVERFLOW)?
    } else {
        mp.checked_sub(9).ok_or(ResultCode::TIME_OVERFLOW)?
    };
    let year_i64 = if month_i64 <= 2 {
        y_base.checked_add(1).ok_or(ResultCode::TIME_OVERFLOW)?
    } else {
        y_base
    };

    let year = i16::try_from(year_i64).map_err(|_| ResultCode::TIME_OVERFLOW)?;
    let month = i8::try_from(month_i64).map_err(|_| ResultCode::TIME_OVERFLOW)?;
    let day = i8::try_from(day_i64).map_err(|_| ResultCode::TIME_OVERFLOW)?;

    // Zero-based day of year (0..=365) from Jan 1 of `year_i64`.
    let is_leap = (year_i64.rem_euclid(4) == 0 && year_i64.rem_euclid(100) != 0)
        || year_i64.rem_euclid(400) == 0;
    let month_offsets: [i32; 12] = if is_leap {
        [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    } else {
        [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    };
    let month_idx = usize::try_from(month_i64.checked_sub(1).ok_or(ResultCode::TIME_OVERFLOW)?)
        .map_err(|_| ResultCode::TIME_OVERFLOW)?;
    let month_base = *month_offsets
        .get(month_idx)
        .ok_or(ResultCode::TIME_OVERFLOW)?;
    let day_of_year = month_base
        .checked_add(
            i32::from(day)
                .checked_sub(1)
                .ok_or(ResultCode::TIME_OVERFLOW)?,
        )
        .ok_or(ResultCode::TIME_OVERFLOW)?;

    let mut out = [0u8; 0x20];
    write_bytes(&mut out, 0x00, &year.to_le_bytes());
    out[0x02] = month.to_le_bytes()[0];
    out[0x03] = day.to_le_bytes()[0];
    out[0x04] = hour.to_le_bytes()[0];
    out[0x05] = minute.to_le_bytes()[0];
    out[0x06] = second.to_le_bytes()[0];
    out[0x07] = 0; // pad
    write_bytes(&mut out, 0x08, &day_of_week.to_le_bytes());
    write_bytes(&mut out, 0x0C, &day_of_year.to_le_bytes());
    write_bytes(&mut out, 0x10, &zone_name);
    write_bytes(&mut out, 0x18, &is_dst.to_le_bytes());
    write_bytes(&mut out, 0x1C, &ut_offset.to_le_bytes());
    Ok(out)
}

/// Pure checked UTC conversion from an 8-byte `CalendarTime` to a POSIX timestamp (`Ok(None)` if
/// calendar fields are out of valid civil range).
pub fn utc_calendar_bytes_to_posix(cal: &[u8]) -> Result<Option<i64>, ResultCode> {
    calendar_bytes_to_posix_with_offset(cal, 0)
}

fn calendar_bytes_to_posix_with_offset(
    cal: &[u8],
    ut_offset: i32,
) -> Result<Option<i64>, ResultCode> {
    let year_slice: [u8; 2] = cal
        .get(0..2)
        .and_then(|s| s.try_into().ok())
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    let year = i64::from(i16::from_le_bytes(year_slice));
    let month = i64::from(i8::from_le_bytes([*cal
        .get(2)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?]));
    let day = i64::from(i8::from_le_bytes([*cal
        .get(3)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?]));
    let hour = i64::from(i8::from_le_bytes([*cal
        .get(4)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?]));
    let minute = i64::from(i8::from_le_bytes([*cal
        .get(5)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?]));
    let second = i64::from(i8::from_le_bytes([*cal
        .get(6)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?]));

    if !(1..=12).contains(&month)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=59).contains(&second)
    {
        return Ok(None);
    }
    let is_leap =
        (year.rem_euclid(4) == 0 && year.rem_euclid(100) != 0) || year.rem_euclid(400) == 0;
    let max_day: i64 = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return Ok(None),
    };
    if !(1..=max_day).contains(&day) {
        return Ok(None);
    }

    // Howard Hinnant days-from-civil algorithm using checked i64 arithmetic.
    let y = if month <= 2 {
        year.checked_sub(1).ok_or(ResultCode::TIME_OVERFLOW)?
    } else {
        year
    };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m_adj = if month > 2 {
        month.checked_sub(3).ok_or(ResultCode::TIME_OVERFLOW)?
    } else {
        month.checked_add(9).ok_or(ResultCode::TIME_OVERFLOW)?
    };
    let doy = (m_adj
        .checked_mul(153)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(2)
        .ok_or(ResultCode::TIME_OVERFLOW)?)
        / 5;
    let doy = doy
        .checked_add(day.checked_sub(1).ok_or(ResultCode::TIME_OVERFLOW)?)
        .ok_or(ResultCode::TIME_OVERFLOW)?;
    let doe = yoe
        .checked_mul(365)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(yoe / 4)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_sub(yoe / 100)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(doy)
        .ok_or(ResultCode::TIME_OVERFLOW)?;
    let days = era
        .checked_mul(146_097)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(doe)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_sub(719_468)
        .ok_or(ResultCode::TIME_OVERFLOW)?;

    let local_secs = days
        .checked_mul(86_400)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(hour.checked_mul(3_600).ok_or(ResultCode::TIME_OVERFLOW)?)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(minute.checked_mul(60).ok_or(ResultCode::TIME_OVERFLOW)?)
        .ok_or(ResultCode::TIME_OVERFLOW)?
        .checked_add(second)
        .ok_or(ResultCode::TIME_OVERFLOW)?;
    let posix = local_secs
        .checked_sub(i64::from(ut_offset))
        .ok_or(ResultCode::TIME_OVERFLOW)?;
    Ok(Some(posix))
}

fn decode_cstr(bytes: &[u8]) -> Option<&str> {
    let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let slice = bytes.get(..nul_pos)?;
    std::str::from_utf8(slice).ok()
}

fn write_u32_le(dst: &mut [u8], offset: usize, value: u32) {
    write_bytes(dst, offset, &value.to_le_bytes());
}

fn write_i64_le(dst: &mut [u8], offset: usize, value: i64) {
    write_bytes(dst, offset, &value.to_le_bytes());
}

fn write_bytes(dst: &mut [u8], offset: usize, src: &[u8]) {
    if let Some(target) = dst.get_mut(offset..offset.saturating_add(src.len())) {
        target.copy_from_slice(src);
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_i64_le(bytes: &[u8], offset: usize) -> Option<i64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "time tests verify shmem binary layout and libnx consumer formula"
)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::ResolvedHandle;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::kernel_objects::KObject;
    use crate::services::test_harness::{
        MockGuestMem, TIME_SHM_PADDR, build_cmif_req, make_kernel, open_direct_session,
        resolve_move_session, send_cmif,
    };

    /// Simulates the `libnx` time shared-memory consumer reading `offset + (base_time_ns + ticks_ns) / 1e9`.
    fn libnx_read_posix_from_shm(
        shm: &[u8; TIME_SHARED_MEMORY_SIZE],
        ticks: u64,
        cntfrq_hz: u64,
    ) -> Result<i64, ResultCode> {
        let steady_counter = u32::from_le_bytes(
            shm[TIME_SHM_STEADY_OFFSET..TIME_SHM_STEADY_OFFSET + 4]
                .try_into()
                .expect("u32"),
        );
        let steady_slot = usize::try_from(steady_counter & 1).expect("slot");
        let steady_base = TIME_SHM_STEADY_OFFSET + 8 + steady_slot * 0x18;
        let base_time_ns =
            i64::from_le_bytes(shm[steady_base..steady_base + 8].try_into().expect("i64"));
        let steady_uuid = &shm[steady_base + 8..steady_base + 24];

        let local_counter = u32::from_le_bytes(
            shm[TIME_SHM_LOCAL_CONTEXT_OFFSET..TIME_SHM_LOCAL_CONTEXT_OFFSET + 4]
                .try_into()
                .expect("u32"),
        );
        let local_slot = usize::try_from(local_counter & 1).expect("slot");
        let local_base = TIME_SHM_LOCAL_CONTEXT_OFFSET + 8 + local_slot * 0x20;
        let offset_secs =
            i64::from_le_bytes(shm[local_base..local_base + 8].try_into().expect("i64"));
        let ctx_uuid = &shm[local_base + 16..local_base + 32];

        if steady_uuid != ctx_uuid {
            return Err(ResultCode::TIME_CLOCK_MISMATCH);
        }

        let ticks_ns = u128::from(ticks) * 1_000_000_000 / u128::from(cntfrq_hz);
        let total_ns = i128::from(base_time_ns) + i128::try_from(ticks_ns).expect("i128");
        let elapsed_secs = i64::try_from(total_ns.div_euclid(1_000_000_000)).expect("i64");
        Ok(offset_secs + elapsed_secs)
    }

    #[test]
    fn time_determinism_switch1_switch2_and_boot_once_shmem_formula() {
        for platform in [PlatformFacts::SWITCH1, PlatformFacts::SWITCH2] {
            let (mut kernel, caller) = make_kernel(platform);
            let mut router = IpcRouter::new().expect("router");
            router.set_time_shared_memory_paddr(Some(TIME_SHM_PADDR));
            let clock = SessionClock::new();
            let clock_u = clock.clone();
            let reg_res = router.registry_mut().register("time:u", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::User,
                    clock_u.clone(),
                ))
            });
            reg_res.expect("register time:u");
            let (_gh, time_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
            let mut mem = MockGuestMem::new();

            // Boot-once shmem encoding (written once, never rewritten when ticks advance).
            let shm = clock.encode_shared_memory().expect("encode shmem");
            assert_eq!(
                u32::from_le_bytes(
                    shm[TIME_SHM_STEADY_OFFSET..TIME_SHM_STEADY_OFFSET + 4]
                        .try_into()
                        .expect("u32")
                ),
                1
            );
            assert_eq!(
                u32::from_le_bytes(
                    shm[TIME_SHM_LOCAL_CONTEXT_OFFSET..TIME_SHM_LOCAL_CONTEXT_OFFSET + 4]
                        .try_into()
                        .expect("u32")
                ),
                1
            );
            assert_eq!(
                u32::from_le_bytes(
                    shm[TIME_SHM_NETWORK_CONTEXT_OFFSET..TIME_SHM_NETWORK_CONTEXT_OFFSET + 4]
                        .try_into()
                        .expect("u32")
                ),
                1
            );
            assert_eq!(
                u32::from_le_bytes(
                    shm[TIME_SHM_AUTO_CORRECTION_OFFSET..TIME_SHM_AUTO_CORRECTION_OFFSET + 4]
                        .try_into()
                        .expect("u32")
                ),
                1
            );
            assert_eq!(
                u32::from_le_bytes(
                    shm[TIME_SHM_CONTINUOUS_ADJUST_OFFSET..TIME_SHM_CONTINUOUS_ADJUST_OFFSET + 4]
                        .try_into()
                        .expect("u32")
                ),
                1
            );

            // Open ISystemClock (cmd 0) and ISteadyClock (cmd 2).
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
            let resp = send_cmif(&mut router, &mut kernel, caller, time_sess, &mut mem, &req);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let sys_clock = resolve_move_session(&kernel, resp.move_handles[0]);

            let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]);
            let resp = send_cmif(&mut router, &mut kernel, caller, time_sess, &mut mem, &req);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let steady_clock = resolve_move_session(&kernel, resp.move_handles[0]);

            // Check at t=0, +1s, and +3600s without rewriting shmem (must never double-count).
            for delta_secs in [0_u64, 1, 3_600] {
                let target_ticks = delta_secs * u64::from(platform.cntfrq_hz);
                kernel.set_system_tick(target_ticks);

                let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
                let sys_resp =
                    send_cmif(&mut router, &mut kernel, caller, sys_clock, &mut mem, &req);
                assert_eq!(sys_resp.result, ResultCode::SUCCESS);
                let ipc_posix = i64::from_le_bytes(sys_resp.raw_out[..8].try_into().expect("i64"));

                let shm_posix =
                    libnx_read_posix_from_shm(&shm, target_ticks, u64::from(platform.cntfrq_hz))
                        .expect("matching clock_source_id");
                let expected = DEFAULT_BASE_POSIX_SECS + i64::try_from(delta_secs).expect("i64");
                assert_eq!(ipc_posix, expected);
                assert_eq!(shm_posix, expected);

                let steady_resp = send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    steady_clock,
                    &mut mem,
                    &req,
                );
                assert_eq!(steady_resp.result, ResultCode::SUCCESS);
                let steady_secs =
                    i64::from_le_bytes(steady_resp.raw_out[..8].try_into().expect("i64"));
                assert_eq!(steady_secs, i64::try_from(delta_secs).expect("i64"));
                assert_eq!(&steady_resp.raw_out[8..24], &SESSION_CLOCK_SOURCE_ID);
            }

            // Negative check: corrupting clock_source_id triggers TIME_CLOCK_MISMATCH (116, 102).
            let mut bad_shm = shm;
            bad_shm[0x070] ^= 0xFF;
            assert_eq!(
                libnx_read_posix_from_shm(&bad_shm, 0, u64::from(platform.cntfrq_hz)),
                Err(ResultCode::TIME_CLOCK_MISMATCH)
            );
        }
    }

    #[test]
    fn time_shared_memory_handle_persistent_redelivery_and_on_close_reclaim() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router.set_time_shared_memory_paddr(Some(TIME_SHM_PADDR));
        let clock = SessionClock::new();
        router
            .registry_mut()
            .register("time:u", move || {
                Box::new(TimeStaticService::new(TimeServiceKind::User, clock.clone()))
            })
            .expect("register time:u");
        let (_gh, time_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
        let mut mem = MockGuestMem::new();

        // First cmd 20 delivers KSharedMemory (0x1000 B, Perm_R user).
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 20, &[]);
        let r1 = send_cmif(&mut router, &mut kernel, caller, time_sess, &mut mem, &req);
        assert_eq!(r1.result, ResultCode::SUCCESS);
        assert_eq!(r1.copy_handles.len(), 1);
        let gh1 = r1.copy_handles[0];
        let obj1 = match kernel.handle_table().resolve(gh1).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected object, got {other:?}"),
        };
        match kernel.objects().get(obj1).expect("KSharedMemory") {
            KObject::SharedMemory(shm) => {
                assert_eq!(shm.paddr, TIME_SHM_PADDR);
                assert_eq!(shm.size, ByteLen::new(0x1000));
                assert_eq!(shm.user_permission, MemoryPermission::READ);
            }
            other => panic!("expected SharedMemory, got {other:?}"),
        }

        // Closing the guest copy must NOT destroy the service-owned object!
        let close_resp = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh1 },
            None,
        );
        assert_eq!(close_resp.result, ResultCode::SUCCESS);
        assert!(kernel.objects().get(obj1).is_ok());

        // Redelivery returns the exact same live kernel object!
        let r2 = send_cmif(&mut router, &mut kernel, caller, time_sess, &mut mem, &req);
        assert_eq!(r2.result, ResultCode::SUCCESS);
        let gh2 = r2.copy_handles[0];
        let obj2 = match kernel.handle_table().resolve(gh2).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected object, got {other:?}"),
        };
        assert_eq!(obj1, obj2);

        // Close second guest copy, then reclaim service -> on_close releases service ref and reclaims slot!
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh2 },
            None,
        );
        router.reclaim_session(&mut kernel, time_sess);
        assert!(kernel.objects().get(obj1).is_err());
    }

    #[test]
    fn timezone_location_and_calendar_conversions_and_overflow() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let clock = SessionClock::new();
        let clock_a = clock.clone();
        router
            .registry_mut()
            .register("time:a", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::Admin,
                    clock_a.clone(),
                ))
            })
            .expect("register time:a");
        let (_gh, time_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
        let mut mem = MockGuestMem::new();

        // Permission distinction sanity check.
        assert!(!TimeServiceKind::User.can_write_local_clock());
        assert!(!TimeServiceKind::User.can_write_timezone());
        assert!(!TimeServiceKind::User.is_system());
        assert!(TimeServiceKind::Admin.can_write_local_clock());
        assert!(TimeServiceKind::Admin.can_write_timezone());
        assert!(!TimeServiceKind::Admin.is_system());
        assert!(!TimeServiceKind::System.can_write_local_clock());
        assert!(!TimeServiceKind::System.can_write_timezone());
        assert!(TimeServiceKind::System.is_system());
        assert_eq!(
            TimeStaticService::new(TimeServiceKind::Admin, clock).kind(),
            TimeServiceKind::Admin
        );

        // Leap-year century boundary checks (non-leap 1900/2100 vs leap 2000 vs regular leap 2024).
        // 1900-03-01T00:00:00Z = -2_203_891_200 -> day_of_year == 59 (not 60).
        let y1900 = posix_to_utc_calendar_bytes(-2_203_891_200).expect("1900-03-01");
        assert_eq!(
            i16::from_le_bytes(y1900[0..2].try_into().expect("i16")),
            1900
        );
        assert_eq!(y1900[2], 3);
        assert_eq!(y1900[3], 1);
        assert_eq!(
            i32::from_le_bytes(y1900[12..16].try_into().expect("i32")),
            59
        );

        // 2100-03-01T00:00:00Z = 4_107_542_400 -> day_of_year == 59 (not 60).
        let y2100 = posix_to_utc_calendar_bytes(4_107_542_400).expect("2100-03-01");
        assert_eq!(
            i16::from_le_bytes(y2100[0..2].try_into().expect("i16")),
            2100
        );
        assert_eq!(y2100[2], 3);
        assert_eq!(y2100[3], 1);
        assert_eq!(
            i32::from_le_bytes(y2100[12..16].try_into().expect("i32")),
            59
        );

        // 2000-02-29T00:00:00Z = 951_782_400 (divisible by 400 -> leap year).
        let y2000_feb29 = posix_to_utc_calendar_bytes(951_782_400).expect("2000-02-29");
        assert_eq!(
            i16::from_le_bytes(y2000_feb29[0..2].try_into().expect("i16")),
            2000
        );
        assert_eq!(y2000_feb29[2], 2);
        assert_eq!(y2000_feb29[3], 29);
        assert_eq!(
            i32::from_le_bytes(y2000_feb29[12..16].try_into().expect("i32")),
            59
        );

        // 2000-03-01T00:00:00Z = 951_868_800 -> day_of_year == 60.
        let y2000_mar1 = posix_to_utc_calendar_bytes(951_868_800).expect("2000-03-01");
        assert_eq!(
            i32::from_le_bytes(y2000_mar1[12..16].try_into().expect("i32")),
            60
        );

        // 2024-03-01T00:00:00Z = 1_709_251_200 -> day_of_year == 60.
        let y2024_mar1 = posix_to_utc_calendar_bytes(1_709_251_200).expect("2024-03-01");
        assert_eq!(
            i32::from_le_bytes(y2024_mar1[12..16].try_into().expect("i32")),
            60
        );

        // GetTimeZoneService (cmd 3)
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, time_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let tz_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // GetDeviceLocationName (cmd 0) -> "UTC\0..."
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, tz_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(&resp.raw_out[..4], b"UTC\0");

        // Epoch 0 -> 1970-01-01 00:00:00, Thursday (4), day_of_year 0.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 101, &0_i64.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, tz_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i16::from_le_bytes(resp.raw_out[0..2].try_into().expect("i16")),
            1970
        );
        assert_eq!(resp.raw_out[2], 1);
        assert_eq!(resp.raw_out[3], 1);
        assert_eq!(resp.raw_out[4], 0);
        assert_eq!(resp.raw_out[5], 0);
        assert_eq!(resp.raw_out[6], 0);
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[8..12].try_into().expect("i32")),
            4
        );
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[12..16].try_into().expect("i32")),
            0
        );
        assert_eq!(&resp.raw_out[16..20], b"UTC\0");

        // Leap day: 2024-02-29 12:34:56Z = 1_709_210_096, Thursday (4), day_of_year 59.
        let leap = 1_709_210_096_i64;
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 101, &leap.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, tz_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i16::from_le_bytes(resp.raw_out[0..2].try_into().expect("i16")),
            2024
        );
        assert_eq!(resp.raw_out[2], 2);
        assert_eq!(resp.raw_out[3], 29);
        assert_eq!(resp.raw_out[4], 12);
        assert_eq!(resp.raw_out[5], 34);
        assert_eq!(resp.raw_out[6], 56);
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[8..12].try_into().expect("i32")),
            4
        );
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[12..16].try_into().expect("i32")),
            59
        );

        // Year end: 2025-12-31 23:59:59Z = 1_767_225_599, Wednesday (3), day_of_year 364.
        let end_2025 = 1_767_225_599_i64;
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 101, &end_2025.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, tz_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i16::from_le_bytes(resp.raw_out[0..2].try_into().expect("i16")),
            2025
        );
        assert_eq!(resp.raw_out[2], 12);
        assert_eq!(resp.raw_out[3], 31);
        assert_eq!(resp.raw_out[4], 23);
        assert_eq!(resp.raw_out[5], 59);
        assert_eq!(resp.raw_out[6], 59);
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[8..12].try_into().expect("i32")),
            3
        );
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[12..16].try_into().expect("i32")),
            364
        );

        // Overflow (year outside i16) rejected cleanly with TIME_OVERFLOW.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 101, &i64::MAX.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, tz_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::TIME_OVERFLOW);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers clock context, snapshots, diff/span, permissions, and timezone roundtrips"
    )]
    fn time_context_snapshots_permissions_and_timezone_roundtrips() {
        use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX};
        use crate::services::test_harness::{
            BUF_A0_VA, BUF_B0_VA, BUF_C0_VA, BUF_X0_VA, BUF_X1_VA,
        };

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let clock = SessionClock::new();
        let clock_u = clock.clone();
        router
            .registry_mut()
            .register("time:u", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::User,
                    clock_u.clone(),
                ))
            })
            .expect("register time:u");
        let clock_a = clock.clone();
        router
            .registry_mut()
            .register("time:a", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::Admin,
                    clock_a.clone(),
                ))
            })
            .expect("register time:a");

        let (_gh_u, u_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
        let (_gh_a, a_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
        let mut mem = MockGuestMem::new();

        // Advance clock by 42 seconds.
        let ticks_42 = 42 * u64::from(PlatformFacts::SWITCH1.cntfrq_hz);
        kernel.set_system_tick(ticks_42);

        // Open ISystemClock (0), ISteadyClock (2), ITimeZoneService (3) on time:u.
        let h_sys_u = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles[0];
        let sys_u = resolve_move_session(&kernel, h_sys_u);
        let h_steady_u = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        )
        .move_handles[0];
        let steady_u = resolve_move_session(&kernel, h_steady_u);
        let h_tz_u = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        )
        .move_handles[0];
        let tz_u = resolve_move_session(&kernel, h_tz_u);

        // ISystemClock::GetSystemClockContext (cmd 2) matches steady_clock source ID & offset + steady == user_time.
        let ctx_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(ctx_resp.result, ResultCode::SUCCESS);
        let ctx_offset = i64::from_le_bytes(ctx_resp.raw_out[0..8].try_into().expect("i64"));
        let ctx_tp = i64::from_le_bytes(ctx_resp.raw_out[8..16].try_into().expect("i64"));
        assert_eq!(ctx_offset, DEFAULT_BASE_POSIX_SECS);
        assert_eq!(ctx_tp, 0);
        assert_eq!(&ctx_resp.raw_out[16..32], &SESSION_CLOCK_SOURCE_ID);

        let cur_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let cur_time = i64::from_le_bytes(cur_resp.raw_out[0..8].try_into().expect("i64"));
        assert_eq!(cur_time, ctx_offset + 42);

        // Permission checks on time:u -> TIME_PERMISSION_DENIED across all write commands.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &cur_time.to_le_bytes()),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[0u8; 0x20]),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                steady_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[1u8]),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_u,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    1,
                    &[0u8; LOCATION_NAME_SIZE]
                ),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );

        // Admin port (time:a) permits SetCurrentTime, SetSystemClockContext, SetAutoCorrection, SetDeviceLocationName.
        let h_sys_a = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            a_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles[0];
        let sys_a = resolve_move_session(&kernel, h_sys_a);
        let h_tz_a = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            a_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        )
        .move_handles[0];
        let tz_a = resolve_move_session(&kernel, h_tz_a);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_a,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &cur_time.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let default_ctx =
            encode_system_clock_context(DEFAULT_BASE_POSIX_SECS, 0, SESSION_CLOCK_SOURCE_ID);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_a,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &default_ctx),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                a_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[0u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_a,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    1,
                    &[0u8; LOCATION_NAME_SIZE]
                ),
            )
            .result,
            ResultCode::SUCCESS
        );

        // ISteadyClock GetTestOffset (2) and GetInternalOffset (200) -> 0.
        for cmd in [2_u32, 200] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                steady_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(
                i64::from_le_bytes(r.raw_out[0..8].try_into().expect("i64")),
                0
            );
        }

        // GetClockSnapshot (cmd 400) -> 0xD0 bytes in buffer C.
        let snap_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        let snap1_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[snap_c], 400, &[0u8]),
        );
        assert_eq!(snap1_resp.result, ResultCode::SUCCESS);
        let snap1 = mem.read_raw(BUF_C0_VA, CLOCK_SNAPSHOT_SIZE);
        assert_eq!(
            i64::from_le_bytes(snap1[0x40..0x48].try_into().expect("i64")),
            DEFAULT_BASE_POSIX_SECS + 42
        );
        assert_eq!(
            i64::from_le_bytes(snap1[0x90..0x98].try_into().expect("i64")),
            42
        );
        assert_eq!(&snap1[0xA8..0xAC], b"UTC\0");
        assert_eq!(snap1[0xCD], 0);

        // Advance +10s for snap2 and verify CalculateStandardUserSystemClockDifferenceByUser (500) & CalculateSpanBetween (501).
        kernel.set_system_tick(52 * u64::from(PlatformFacts::SWITCH1.cntfrq_hz));
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[snap_c], 400, &[0u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let snap2 = mem.read_raw(BUF_C0_VA, CLOCK_SNAPSHOT_SIZE);
        mem.write_raw(BUF_X0_VA, &snap1);
        mem.write_raw(BUF_X1_VA, &snap2);
        let x0 = BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        let x1 = BufferDescriptorX {
            counter: 1,
            address: BUF_X1_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        let diff_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[x0, x1], &[], &[], &[], 500, &[]),
        );
        assert_eq!(diff_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(diff_resp.raw_out[0..8].try_into().expect("i64")),
            0
        );
        let span_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[x0, x1], &[], &[], &[], 501, &[]),
        );
        assert_eq!(span_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(span_resp.raw_out[0..8].try_into().expect("i64")),
            10_000_000_000
        );

        // ITimeZoneService: GetTotalLocationNameCount (2), LoadLocationNameList (3), LoadTimeZoneRule (4),
        // GetTimeZoneRuleVersion (5), GetDeviceLocationNameAndUpdatedTime (6).
        let cnt_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(cnt_resp.result, ResultCode::SUCCESS);
        let total = u32::from_le_bytes(cnt_resp.raw_out[0..4].try_into().expect("u32"));
        assert_eq!(
            total,
            u32::try_from(time_zone::location_count()).expect("u32")
        );

        let list_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(LOCATION_NAME_SIZE * 4).expect("u64"),
            flags: 0,
        };
        let list_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[list_b],
                &[],
                3,
                &0_u32.to_le_bytes(),
            ),
        );
        assert_eq!(list_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(list_resp.raw_out[0..4].try_into().expect("u32")),
            4
        );
        let first: Vec<u8> = time_zone::location_names().next().expect("a name").to_vec();
        assert_eq!(mem.read_raw(BUF_B0_VA, first.len()), first);

        let mut utc_loc = [0u8; LOCATION_NAME_SIZE];
        utc_loc[..3].copy_from_slice(b"UTC");
        let rule_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(TIME_ZONE_RULE_SIZE).expect("u64"),
            flags: 0,
        };
        let rule_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[rule_b], &[], 4, &utc_loc),
        );
        assert_eq!(rule_resp.result, ResultCode::SUCCESS);
        let loaded_rule = mem.read_raw(BUF_B0_VA, TIME_ZONE_RULE_SIZE);
        assert_eq!(
            i32::from_le_bytes(loaded_rule[4..8].try_into().expect("i32")),
            1
        );

        let ver_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(ver_resp.result, ResultCode::SUCCESS);
        assert_eq!(&ver_resp.raw_out[..7], b"230326\0");

        let loc_upd = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[]),
        );
        assert_eq!(loc_upd.result, ResultCode::SUCCESS);
        assert_eq!(&loc_upd.raw_out[0..4], b"UTC\0");
        assert_eq!(&loc_upd.raw_out[0x30..0x40], &SESSION_CLOCK_SOURCE_ID);

        // ToCalendarTime (100) + ToPosixTime (201) + ToPosixTimeWithMyRule (202) round-trip
        // for epoch 0, 1_700_000_000 (2023-11-14 22:13:20), 2025-01-01, and leap day 2024-02-29.
        mem.write_raw(BUF_A0_VA, &loaded_rule);
        let rule_a = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(TIME_ZONE_RULE_SIZE).expect("u64"),
            flags: 0,
        };
        let posix_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 16,
        };
        for ts in [0_i64, 1_700_000_000, 1_709_164_800, DEFAULT_BASE_POSIX_SECS] {
            let cal_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[rule_a], &[], &[], 100, &ts.to_le_bytes()),
            );
            assert_eq!(cal_resp.result, ResultCode::SUCCESS);
            let cal8 = &cal_resp.raw_out[0..8];

            // ToPosixTime (201) with loaded rule.
            let p1 = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[rule_a], &[], &[posix_c], 201, cal8),
            );
            assert_eq!(p1.result, ResultCode::SUCCESS);
            assert_eq!(
                u32::from_le_bytes(p1.raw_out[0..4].try_into().expect("u32")),
                1
            );
            assert_eq!(
                i64::from_le_bytes(mem.read_raw(BUF_C0_VA, 8).try_into().expect("i64")),
                ts
            );

            // ToPosixTimeWithMyRule (202).
            let p2 = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[posix_c], 202, cal8),
            );
            assert_eq!(p2.result, ResultCode::SUCCESS);
            assert_eq!(
                u32::from_le_bytes(p2.raw_out[0..4].try_into().expect("u32")),
                1
            );
            assert_eq!(
                i64::from_le_bytes(mem.read_raw(BUF_C0_VA, 8).try_into().expect("i64")),
                ts
            );
        }

        // Invalid civil date (2025-02-29) returns SUCCESS with out_count == 0.
        let mut bad_cal = [0u8; 8];
        bad_cal[0..2].copy_from_slice(&2025_i16.to_le_bytes());
        bad_cal[2] = 2;
        bad_cal[3] = 29;
        let bad_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[posix_c], 202, &bad_cal),
        );
        assert_eq!(bad_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(bad_resp.raw_out[0..4].try_into().expect("u32")),
            0
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "kills boundary, error-branch, and rule-parsing mutants across time services"
    )]
    fn time_snapshot_diff_span_rule_and_civil_boundary_mutant_killers() {
        use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX};
        use crate::services::test_harness::{
            BUF_A0_VA, BUF_B0_VA, BUF_C0_VA, BUF_X0_VA, BUF_X1_VA,
        };

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let clock = SessionClock::new();
        let clock_u = clock.clone();
        router
            .registry_mut()
            .register("time:u", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::User,
                    clock_u.clone(),
                ))
            })
            .expect("register time:u");
        let clock_a = clock.clone();
        router
            .registry_mut()
            .register("time:a", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::Admin,
                    clock_a.clone(),
                ))
            })
            .expect("register time:a");

        let (_gh_u, u_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
        let (_gh_a, a_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
        let mut mem = MockGuestMem::new();

        // Cmd 100 IsStandardUserSystemClockAutomaticCorrectionEnabled -> 0.
        let auto_r = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
        );
        assert_eq!(auto_r.result, ResultCode::SUCCESS);
        assert_eq!(auto_r.raw_out[0], 0);

        // GetClockSnapshot (400): type == 2 succeeds, type == 3 fails, short buffer C fails.
        let snap_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[snap_c], 400, &[2u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let base_snap = mem.read_raw(BUF_C0_VA, CLOCK_SNAPSHOT_SIZE);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[snap_c], 400, &[3u8]),
            )
            .result,
            ResultCode::TIME_INVALID_ARGUMENT
        );
        let short_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE - 1).expect("u16"),
        };
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[short_c], 400, &[0u8]),
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );

        // CalculateStandardUserSystemClockDifferenceByUser (500) & CalculateSpanBetween (501):
        // 1-byte-short buffers (0xCF) rejected individually (kills || -> &&), and larger buffers
        // (0xD0 + 16) accepted (kills < -> >).
        let x0_ok = BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        let x1_ok = BufferDescriptorX {
            counter: 1,
            address: BUF_X1_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        let x0_short = BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE - 1).expect("u16"),
        };
        let x1_short = BufferDescriptorX {
            counter: 1,
            address: BUF_X1_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE - 1).expect("u16"),
        };
        let x0_large = BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE + 16).expect("u16"),
        };
        let x1_large = BufferDescriptorX {
            counter: 1,
            address: BUF_X1_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE + 16).expect("u16"),
        };
        mem.write_raw(BUF_X0_VA, &base_snap);
        mem.write_raw(BUF_X1_VA, &base_snap);
        for cmd in [500_u32, 501] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    u_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[x0_short, x1_ok], &[], &[], &[], cmd, &[]),
                )
                .result,
                ResultCode::KERNEL_INVALID_SIZE
            );
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    u_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[x0_ok, x1_short], &[], &[], &[], cmd, &[]),
                )
                .result,
                ResultCode::KERNEL_INVALID_SIZE
            );
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    u_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[x0_large, x1_large], &[], &[], &[], cmd, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
        }

        // Diff with different user offsets (+5s) and same clock_source_id:
        // (1) both auto=false -> +5e9; (2) a_auto=true, b_auto=false -> +5e9;
        // (3) a_auto=false, b_auto=true -> +5e9; (4) both auto=true & a_net matches -> 0;
        // (5) both auto=true & b_net matches (a_net mismatches) -> 0;
        // (6) both auto=true & neither net matches -> +5e9;
        // (7) different user clock_source_id -> 0.
        let mut snap_a = base_snap.clone();
        let mut snap_b = base_snap.clone();
        let new_off = DEFAULT_BASE_POSIX_SECS + 5;
        snap_b[0x00..0x08].copy_from_slice(&new_off.to_le_bytes());
        for (a_auto, b_auto, a_net_flip, b_net_flip, flip_user_id, expected_diff) in [
            (0_u8, 0_u8, false, false, false, 5_000_000_000_i64),
            (1, 0, false, false, false, 5_000_000_000),
            (0, 1, false, false, false, 5_000_000_000),
            (1, 1, false, true, false, 0),
            (1, 1, true, false, false, 0),
            (1, 1, true, true, false, 5_000_000_000),
            (0, 0, false, false, true, 0),
        ] {
            let mut a = snap_a.clone();
            let mut b = snap_b.clone();
            a[0xCC] = a_auto;
            b[0xCC] = b_auto;
            if a_net_flip {
                a[0x30] ^= 0xFF;
            }
            if b_net_flip {
                b[0x30] ^= 0xFF;
            }
            if flip_user_id {
                b[0x10] ^= 0xFF;
            }
            mem.write_raw(BUF_X0_VA, &a);
            mem.write_raw(BUF_X1_VA, &b);
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x0_ok, x1_ok], &[], &[], &[], 500, &[]),
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(
                i64::from_le_bytes(r.raw_out[0..8].try_into().expect("i64")),
                expected_diff
            );
        }

        // CalculateSpanBetween (501) fallback to network_time when steady IDs mismatch.
        snap_b[0x98] ^= 0xFF;
        snap_a[0x48..0x50].copy_from_slice(&100_i64.to_le_bytes());
        snap_b[0x48..0x50].copy_from_slice(&107_i64.to_le_bytes());
        mem.write_raw(BUF_X0_VA, &snap_a);
        mem.write_raw(BUF_X1_VA, &snap_b);
        let net_span = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[x0_ok, x1_ok], &[], &[], &[], 501, &[]),
        );
        assert_eq!(net_span.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(net_span.raw_out[0..8].try_into().expect("i64")),
            7_000_000_000
        );
        // Zero a_net or zero b_net fails with TIME_INVALID_ARGUMENT.
        snap_a[0x48..0x50].copy_from_slice(&0_i64.to_le_bytes());
        mem.write_raw(BUF_X0_VA, &snap_a);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x0_ok, x1_ok], &[], &[], &[], 501, &[]),
            )
            .result,
            ResultCode::TIME_INVALID_ARGUMENT
        );
        snap_a[0x48..0x50].copy_from_slice(&100_i64.to_le_bytes());
        snap_b[0x48..0x50].copy_from_slice(&0_i64.to_le_bytes());
        mem.write_raw(BUF_X0_VA, &snap_a);
        mem.write_raw(BUF_X1_VA, &snap_b);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x0_ok, x1_ok], &[], &[], &[], 501, &[]),
            )
            .result,
            ResultCode::TIME_INVALID_ARGUMENT
        );

        // Open ITimeZoneService on time:u and test LoadLocationNameList with index=1 ("Etc/GMT"),
        // LoadTimeZoneRule with short buffer B, ToPosixTimeWithMyRule with exact 8-byte and 4-byte C buffers.
        let h_tz = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        )
        .move_handles[0];
        let tz_u = resolve_move_session(&kernel, h_tz);
        let list_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(LOCATION_NAME_SIZE).expect("u64"),
            flags: 0,
        };
        let list_r = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[list_b],
                &[],
                3,
                &1_u32.to_le_bytes(),
            ),
        );
        assert_eq!(list_r.result, ResultCode::SUCCESS);
        assert_eq!(&mem.read_raw(BUF_B0_VA, 8), b"CST6CDT\0");

        let mut utc_loc = [0u8; LOCATION_NAME_SIZE];
        utc_loc[..3].copy_from_slice(b"UTC");
        let short_rule_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        };
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[short_rule_b], &[], 4, &utc_loc),
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );

        let cal_epoch = posix_to_utc_calendar_bytes(0).expect("epoch");
        let exact8_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 8,
        };
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[exact8_c], 202, &cal_epoch[..8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let tiny_posix_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 4,
        };
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_u,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[tiny_posix_c],
                    202,
                    &cal_epoch[..8]
                ),
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );

        // The rule of a place the program loaded gives that place's clock: Paris in the summer of 2024.
        let summer = 1_720_000_000_i64;
        let custom_rule = time_zone::rule(b"Europe/Paris").expect("listed");
        mem.write_raw(BUF_A0_VA, &custom_rule);
        let rule_a = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(TIME_ZONE_RULE_SIZE).expect("u64"),
            flags: 0,
        };
        let cal_cest = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[rule_a],
                &[],
                &[],
                100,
                &summer.to_le_bytes(),
            ),
        );
        assert_eq!(cal_cest.result, ResultCode::SUCCESS);
        assert_eq!(cal_cest.raw_out[4], 11); // 09:46:40 UT
        assert_eq!(&cal_cest.raw_out[0x10..0x15], b"CEST\0");
        assert_eq!(
            i32::from_le_bytes(cal_cest.raw_out[0x18..0x1C].try_into().expect("i32")),
            1
        );
        assert_eq!(
            i32::from_le_bytes(cal_cest.raw_out[0x1C..0x20].try_into().expect("i32")),
            7200
        );

        // Cmd 201 goes back from that clock to the moment.
        let posix_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 16,
        };
        let back = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_u,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[rule_a],
                &[],
                &[posix_c],
                201,
                &cal_cest.raw_out[..8],
            ),
        );
        assert_eq!(back.result, ResultCode::SUCCESS);
        assert_eq!(back.raw_out[..4], 1_u32.to_le_bytes());
        assert_eq!(mem.read_raw(posix_c.address, 8), summer.to_le_bytes());

        // Direct utc_calendar_bytes_to_posix tests (valid + invalid month/hour/minute/second).
        assert_eq!(utc_calendar_bytes_to_posix(&cal_epoch[..8]), Ok(Some(0)));
        let cal_2025 = posix_to_utc_calendar_bytes(DEFAULT_BASE_POSIX_SECS).expect("2025");
        assert_eq!(
            utc_calendar_bytes_to_posix(&cal_2025[..8]),
            Ok(Some(DEFAULT_BASE_POSIX_SECS))
        );
        for (idx, bad_val) in [(2_usize, 13_u8), (4, 24), (5, 60), (6, 60)] {
            let mut bad = [0u8; 8];
            bad[..8].copy_from_slice(&cal_epoch[..8]);
            bad[idx] = bad_val;
            assert_eq!(utc_calendar_bytes_to_posix(&bad), Ok(None));
        }

        // Direct boundary checks for SystemClock cmd 3 (len < 0x20) and TimeZoneService cmd 1 (len < 0x24)
        // on Admin port (avoiding CMIF 16-byte alignment padding).
        let h_sys_a = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            a_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles[0];
        let sys_a = resolve_move_session(&kernel, h_sys_a);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_a,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[0u8; 8]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        let h_tz_a = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            a_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        )
        .move_handles[0];
        let tz_a = resolve_move_session(&kernel, h_tz_a);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_a,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[0u8; 8]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_a,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    1,
                    &[0u8; LOCATION_NAME_SIZE]
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn time_admin_set_current_time_persists_across_sessions() {
        use crate::services::ServiceSet;
        use crate::svc::KernelState;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let services = ServiceSet::new();
        services.register_into(router.registry_mut()).expect("reg");
        let (_, a_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
        let (_, u_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
        let (_, s_sess) = open_direct_session(&mut kernel, &mut router, "time:s");
        let mut mem = MockGuestMem::new();
        let call =
            |r: &mut IpcRouter, k: &mut KernelState, m: &mut MockGuestMem, s, c, raw: &[u8]| {
                let req = build_cmif_req(false, &[], &[], &[], &[], &[], c, raw);
                send_cmif(r, k, caller, s, m, &req)
            };
        let h_a = call(&mut router, &mut kernel, &mut mem, a_sess, 0, &[]).move_handles[0];
        let h_u = call(&mut router, &mut kernel, &mut mem, u_sess, 0, &[]).move_handles[0];
        let h_s = call(&mut router, &mut kernel, &mut mem, s_sess, 0, &[]).move_handles[0];
        let (sys_a, sys_u, sys_s) = (
            resolve_move_session(&kernel, h_a),
            resolve_move_session(&kernel, h_u),
            resolve_move_session(&kernel, h_s),
        );

        kernel.set_system_tick(42 * u64::from(PlatformFacts::SWITCH1.cntfrq_hz));
        let target_posix: i64 = 1_800_000_000;
        let set_r = call(
            &mut router,
            &mut kernel,
            &mut mem,
            sys_a,
            1,
            &target_posix.to_le_bytes(),
        );
        assert_eq!(set_r.result, ResultCode::SUCCESS);
        for sess in [sys_a, sys_u] {
            let out = call(&mut router, &mut kernel, &mut mem, sess, 0, &[]);
            assert_eq!(out.result, ResultCode::SUCCESS);
            assert_eq!(
                i64::from_le_bytes(out.raw_out[..8].try_into().expect("i64")),
                target_posix
            );
        }
        assert_ne!(services.clock(), SessionClock::new());
        let ovf = call(
            &mut router,
            &mut kernel,
            &mut mem,
            sys_a,
            1,
            &i64::MIN.to_le_bytes(),
        );
        assert_eq!(ovf.result, ResultCode::TIME_INVALID_ARGUMENT);
        for ro_sess in [sys_u, sys_s] {
            let r = call(
                &mut router,
                &mut kernel,
                &mut mem,
                ro_sess,
                1,
                &0_i64.to_le_bytes(),
            );
            assert_eq!(r.result, ResultCode::TIME_PERMISSION_DENIED);
        }
    }

    #[test]
    fn time_admin_set_system_clock_context_persists_across_sessions() {
        use crate::ipc::wire::BufferDescriptorC;
        use crate::services::ServiceSet;
        use crate::services::test_harness::BUF_C0_VA;
        use crate::svc::KernelState;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let services = ServiceSet::new();
        services.register_into(router.registry_mut()).expect("reg");
        let (_, a_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
        let (_, u_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
        let (_, s_sess) = open_direct_session(&mut kernel, &mut router, "time:s");
        let mut mem = MockGuestMem::new();
        let call =
            |r: &mut IpcRouter, k: &mut KernelState, m: &mut MockGuestMem, s, c, raw: &[u8]| {
                let req = build_cmif_req(false, &[], &[], &[], &[], &[], c, raw);
                send_cmif(r, k, caller, s, m, &req)
            };
        let h_a = call(&mut router, &mut kernel, &mut mem, a_sess, 0, &[]).move_handles[0];
        let h_u = call(&mut router, &mut kernel, &mut mem, u_sess, 0, &[]).move_handles[0];
        let h_s = call(&mut router, &mut kernel, &mut mem, s_sess, 0, &[]).move_handles[0];
        let (sys_a, sys_u, sys_s) = (
            resolve_move_session(&kernel, h_a),
            resolve_move_session(&kernel, h_u),
            resolve_move_session(&kernel, h_s),
        );

        kernel.set_system_tick(42 * u64::from(PlatformFacts::SWITCH1.cntfrq_hz));
        let (new_offset, new_source) = (1_900_000_000_i64, [0xA5_u8; 16]);
        let ctx_in = encode_system_clock_context(new_offset, 0, new_source);
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, sys_a, 3, &ctx_in).result,
            ResultCode::SUCCESS
        );
        for sess in [sys_a, sys_u] {
            let ctx_out = call(&mut router, &mut kernel, &mut mem, sess, 2, &[]);
            assert_eq!(ctx_out.result, ResultCode::SUCCESS);
            assert_eq!(
                i64::from_le_bytes(ctx_out.raw_out[0..8].try_into().expect("i64")),
                new_offset
            );
            assert_eq!(&ctx_out.raw_out[16..32], &new_source);
            let time_out = call(&mut router, &mut kernel, &mut mem, sess, 0, &[]);
            assert_eq!(
                i64::from_le_bytes(time_out.raw_out[..8].try_into().expect("i64")),
                new_offset + 42
            );
        }
        let snap_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        let snap_req = build_cmif_req(false, &[], &[], &[], &[], &[snap_c], 400, &[0_u8]);
        let snap_r = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_sess,
            &mut mem,
            &snap_req,
        );
        assert_eq!(snap_r.result, ResultCode::SUCCESS);
        let snap = mem.read_raw(BUF_C0_VA, CLOCK_SNAPSHOT_SIZE);
        assert_eq!(
            i64::from_le_bytes(snap[0x00..0x08].try_into().expect("i64")),
            new_offset
        );
        assert_eq!(&snap[0x10..0x20], &new_source);
        assert_eq!(
            i64::from_le_bytes(snap[0x40..0x48].try_into().expect("i64")),
            new_offset + 42
        );
        for ro_sess in [sys_u, sys_s] {
            assert_eq!(
                call(&mut router, &mut kernel, &mut mem, ro_sess, 3, &ctx_in).result,
                ResultCode::TIME_PERMISSION_DENIED
            );
        }
    }

    struct MemPhysPage {
        expected_paddr: viberden_types::GuestPAddr,
        page: [u8; TIME_SHARED_MEMORY_SIZE],
        writes: usize,
    }

    impl crate::ipc::PhysicalMemoryWriter for MemPhysPage {
        fn write_physical(
            &mut self,
            paddr: viberden_types::GuestPAddr,
            src: &[u8],
            writer: viberden_types::WriterId,
        ) -> Result<(), ResultCode> {
            assert_eq!(paddr, self.expected_paddr);
            assert_eq!(writer, viberden_types::WriterId::HleService(0));
            assert_eq!(src.len(), TIME_SHARED_MEMORY_SIZE);
            self.page.copy_from_slice(src);
            self.writes += 1;
            Ok(())
        }
    }

    struct TimeShmemHarness {
        kernel: crate::svc::KernelState,
        caller: viberden_types::KernelObjectHandle,
        router: IpcRouter,
        mem: MockGuestMem,
        phys: MemPhysPage,
        sys_a: viberden_types::KernelObjectHandle,
        sys_u: viberden_types::KernelObjectHandle,
    }

    impl TimeShmemHarness {
        fn new() -> Self {
            use crate::services::ServiceSet;
            let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
            let mut router = IpcRouter::new().expect("router");
            let services = ServiceSet::new();
            services.register_into(router.registry_mut()).expect("reg");
            router.set_time_shared_memory_paddr(Some(TIME_SHM_PADDR));
            let phys = MemPhysPage {
                expected_paddr: TIME_SHM_PADDR,
                page: services.clock().encode_shared_memory().expect("boot shmem"),
                writes: 0,
            };
            let (_, a_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
            let (_, u_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
            let mut mem = MockGuestMem::new();
            let shm_req = build_cmif_req(false, &[], &[], &[], &[], &[], 20, &[]);
            let shm_r = send_cmif(&mut router, &mut kernel, caller, u_sess, &mut mem, &shm_req);
            assert_eq!(shm_r.result, ResultCode::SUCCESS);
            let ResolvedHandle::Object(shm_obj) = kernel
                .handle_table()
                .resolve(shm_r.copy_handles[0])
                .unwrap()
            else {
                panic!("expected KSharedMemory object");
            };
            assert!(matches!(
                kernel.objects().get(shm_obj).unwrap(),
                KObject::SharedMemory(s) if s.paddr == TIME_SHM_PADDR
            ));
            let open_sys = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
            let h_a = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                a_sess,
                &mut mem,
                &open_sys,
            )
            .move_handles[0];
            let h_u = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_sess,
                &mut mem,
                &open_sys,
            )
            .move_handles[0];
            let (sys_a, sys_u) = (
                resolve_move_session(&kernel, h_a),
                resolve_move_session(&kernel, h_u),
            );
            Self {
                kernel,
                caller,
                router,
                mem,
                phys,
                sys_a,
                sys_u,
            }
        }

        fn send_admin_with_phys(&mut self, cmd_id: u32, raw: &[u8]) {
            use crate::ipc::IpcBridge;
            use crate::services::test_harness::{TLS_VA, decode_cmif_resp};
            use viberden_memory_model::GuestMemoryAccess;
            use viberden_types::WriterId;

            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, raw);
            self.mem
                .write_bytes(TLS_VA, WriterId::HleService(0), &req)
                .unwrap();
            let rc = self.router.execute_sync_request_with_phys(
                &mut self.kernel,
                self.caller,
                TLS_VA,
                self.sys_a,
                &mut self.mem,
                &mut self.phys,
            );
            assert_eq!(rc, ResultCode::SUCCESS);
            assert_eq!(
                decode_cmif_resp(&self.mem.read_raw(TLS_VA.get(), 0x100)).result,
                ResultCode::SUCCESS
            );
        }

        fn assert_ipc_and_shmem_match(&mut self, tick_secs: u64, expected: i64) {
            let freq = u64::from(PlatformFacts::SWITCH1.cntfrq_hz);
            self.kernel.set_system_tick(tick_secs * freq);
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
            let get_r = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.sys_u,
                &mut self.mem,
                &req,
            );
            assert_eq!(
                i64::from_le_bytes(get_r.raw_out[..8].try_into().unwrap()),
                expected
            );
            assert_eq!(
                libnx_read_posix_from_shm(&self.phys.page, tick_secs * freq, freq),
                Ok(expected)
            );
        }
    }

    #[test]
    fn time_shmem_coherence_across_set_current_time_and_context_without_remap() {
        let mut h = TimeShmemHarness::new();
        let freq = u64::from(PlatformFacts::SWITCH1.cntfrq_hz);
        h.kernel.set_system_tick(42 * freq);

        // 1. SetCurrentTime on time:a -> counter 1->2, slot 0 active, slot 1 preserves boot.
        let target_posix: i64 = 1_800_000_000;
        h.send_admin_with_phys(1, &target_posix.to_le_bytes());
        assert_eq!(h.phys.writes, 1);
        assert_eq!(
            u32::from_le_bytes(h.phys.page[0x038..0x03C].try_into().unwrap()),
            2
        );
        assert_eq!(
            i64::from_le_bytes(h.phys.page[0x060..0x068].try_into().unwrap()),
            DEFAULT_BASE_POSIX_SECS
        );
        assert_eq!(
            i64::from_le_bytes(h.phys.page[0x088..0x090].try_into().unwrap()),
            target_posix - 42
        );
        h.assert_ipc_and_shmem_match(42, target_posix);
        h.assert_ipc_and_shmem_match(43, target_posix + 1);

        // 2. SetSystemClockContext on time:a -> counter 2->3, slot 1 active, slot 0 preserves previous.
        let (new_offset, new_uuid) = (1_900_000_000_i64, [0xA5_u8; 16]);
        let ctx_in = encode_system_clock_context(new_offset, 0, new_uuid);
        h.send_admin_with_phys(3, &ctx_in);
        assert_eq!(h.phys.writes, 2);
        assert_eq!(
            u32::from_le_bytes(h.phys.page[0x038..0x03C].try_into().unwrap()),
            3
        );
        assert_eq!(
            i64::from_le_bytes(h.phys.page[0x040..0x048].try_into().unwrap()),
            target_posix - 42
        );
        assert_eq!(
            i64::from_le_bytes(h.phys.page[0x060..0x068].try_into().unwrap()),
            new_offset
        );
        assert_eq!(&h.phys.page[0x070..0x080], &new_uuid);
        assert_eq!(&h.phys.page[0x0B8..0x0C8], &new_uuid);
        h.assert_ipc_and_shmem_match(43, new_offset + 43);
        h.assert_ipc_and_shmem_match(44, new_offset + 44);
    }

    #[test]
    fn time_shmem_write_failure_preserves_previous_clock_state() {
        use crate::ipc::{IpcBridge, PhysicalMemoryWriter};
        use crate::services::ServiceSet;
        use crate::services::test_harness::TLS_VA;
        use viberden_memory_model::GuestMemoryAccess;
        use viberden_types::{GuestPAddr, WriterId};

        struct FailingPhysWriter;
        impl PhysicalMemoryWriter for FailingPhysWriter {
            fn write_physical(
                &mut self,
                _paddr: GuestPAddr,
                _src: &[u8],
                _writer: WriterId,
            ) -> Result<(), ResultCode> {
                Err(ResultCode::KERNEL_INVALID_STATE)
            }
        }

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let services = ServiceSet::new();
        services.register_into(router.registry_mut()).expect("reg");
        router.set_time_shared_memory_paddr(Some(TIME_SHM_PADDR));
        let (_, a_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
        let mut mem = MockGuestMem::new();
        let h_a = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            a_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles[0];
        let sys_a = resolve_move_session(&kernel, h_a);
        let before = services.clock().snapshot().expect("snapshot");

        // 1. Failing PhysicalMemoryWriter preserves SessionClock state.
        let set_req = build_cmif_req(
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            1,
            &1_800_000_000_i64.to_le_bytes(),
        );
        mem.write_bytes(TLS_VA, WriterId::HleService(0), &set_req)
            .unwrap();
        let rc = router.execute_sync_request_with_phys(
            &mut kernel,
            caller,
            TLS_VA,
            sys_a,
            &mut mem,
            &mut FailingPhysWriter,
        );
        assert_eq!(rc, ResultCode::KERNEL_INVALID_STATE);
        assert_eq!(services.clock().snapshot().expect("snapshot"), before);

        // 2. Calling execute_sync_request without a PhysicalMemoryWriter when shmem paddr is set
        //    also fails closed and preserves SessionClock state.
        let ctx_in = encode_system_clock_context(1_900_000_000, 0, [0xCC; 16]);
        let ctx_req = build_cmif_req(false, &[], &[], &[], &[], &[], 3, &ctx_in);
        mem.write_bytes(TLS_VA, WriterId::HleService(0), &ctx_req)
            .unwrap();
        let rc2 = router.execute_sync_request(&mut kernel, caller, TLS_VA, sys_a, &mut mem);
        assert_eq!(rc2, ResultCode::KERNEL_INVALID_STATE);
        assert_eq!(services.clock().snapshot().expect("snapshot"), before);
    }

    #[test]
    fn static_service_calc_monotonic_base_time_point_validates_source_id_and_offset() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let _services = crate::services::register_default_services(router.registry_mut())
            .expect("register_default_services");
        let (_gh, time_u) = open_direct_session(&mut kernel, &mut router, "time:u");
        let mut mem = MockGuestMem::new();

        // Matching clock_source_id returns context.offset.
        let valid_ctx = encode_system_clock_context(1_735_689_600, 0, SESSION_CLOCK_SOURCE_ID);
        let ok_req = build_cmif_req(false, &[], &[], &[], &[], &[], 300, &valid_ctx);
        let ok_resp = send_cmif(&mut router, &mut kernel, caller, time_u, &mut mem, &ok_req);
        assert_eq!(ok_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(ok_resp.raw_out[..8].try_into().expect("i64")),
            1_735_689_600
        );

        // Mismatched clock_source_id fails closed with TIME_CLOCK_MISMATCH.
        let bad_ctx = encode_system_clock_context(1_735_689_600, 0, [0xEE; 16]);
        let bad_req = build_cmif_req(false, &[], &[], &[], &[], &[], 300, &bad_ctx);
        let bad_resp = send_cmif(&mut router, &mut kernel, caller, time_u, &mut mem, &bad_req);
        assert_eq!(bad_resp.result, ResultCode::TIME_CLOCK_MISMATCH);
    }

    #[test]
    fn time_static_and_system_clock_new_commands() {
        use crate::ipc::wire::BufferDescriptorC;
        use crate::services::test_harness::BUF_C0_VA;

        assert_eq!(TimeServiceKind::Repair.service_name(), "time:r");
        assert_eq!(TimeServiceKind::SystemUser.service_name(), "time:su");
        assert!(TimeServiceKind::Repair.can_write_steady_clock());
        assert!(!TimeServiceKind::User.can_write_steady_clock());

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let clock = SessionClock::new();
        let clk_su = clock.clone();
        router
            .registry_mut()
            .register("time:su", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::SystemUser,
                    clk_su.clone(),
                ))
            })
            .expect("register time:su");

        let (_gh_su, time_su) = open_direct_session(&mut kernel, &mut router, "time:su");
        let mut mem = MockGuestMem::new();

        // IStaticService 5: GetEphemeralNetworkSystemClock + ISystemClock::4 GetOperationEventReadableHandle.
        let r5 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_su,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(r5.result, ResultCode::SUCCESS);
        let sys_sess = resolve_move_session(&kernel, r5.move_handles[0]);
        let r_ev = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(r_ev.result, ResultCode::SUCCESS);
        assert_eq!(r_ev.copy_handles.len(), 1);
        router.reclaim_session(&mut kernel, sys_sess);

        // IStaticService 51, 102, 200, 201.
        let r51 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_su,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 51, &[]),
        );
        assert_eq!(r51.result, ResultCode::SUCCESS);
        assert!(r51.raw_out.len() >= 8);

        let r102 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_su,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 102, &[]),
        );
        assert_eq!(r102.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(r102.raw_out[..4].try_into().expect("i32")),
            2025
        );

        let r200 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_su,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 200, &[]),
        );
        assert_eq!(r200.result, ResultCode::SUCCESS);
        assert_eq!(r200.raw_out[0], 1);

        let r201 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_su,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 201, &[]),
        );
        assert_eq!(r201.result, ResultCode::SUCCESS);
        assert!(r201.raw_out.len() >= 0x18);

        // 401: GetClockSnapshotFromSystemClockContext.
        let mut raw_401 = [0u8; 0x48];
        raw_401[0] = 0; // TimeType::UserSystemClock
        let ctx_bytes = encode_system_clock_context(1_735_689_600, 0, SESSION_CLOCK_SOURCE_ID);
        raw_401[0x08..0x28].copy_from_slice(&ctx_bytes);
        raw_401[0x28..0x48].copy_from_slice(&ctx_bytes);
        let c_desc = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        }];
        let r401 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_su,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &c_desc, 401, &raw_401),
        );
        assert_eq!(r401.result, ResultCode::SUCCESS);
    }

    #[test]
    fn time_repair_and_steady_clock_new_commands() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let clock = SessionClock::new();
        let clk_r = clock.clone();
        router
            .registry_mut()
            .register("time:r", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::Repair,
                    clk_r.clone(),
                ))
            })
            .expect("register time:r");
        let clk_su = clock.clone();
        router
            .registry_mut()
            .register("time:su", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::SystemUser,
                    clk_su.clone(),
                ))
            })
            .expect("register time:su");

        let (_gh_r, time_r) = open_direct_session(&mut kernel, &mut router, "time:r");
        let (_gh_su, time_su) = open_direct_session(&mut kernel, &mut router, "time:su");
        let mut mem = MockGuestMem::new();

        // Repair allows cmd 50 SetStandardSteadyClockInternalOffset; SystemUser denies it.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                time_r,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                time_su,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );

        // ISteadyClock 100..=102 + Repair cmd 3.
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_r,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        let st_sess = resolve_move_session(&kernel, r2.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &10_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
            )
            .raw_out[0],
            0
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 102, &[]),
            )
            .raw_out[..4],
            &0_u32.to_le_bytes()
        );
    }

    #[test]
    fn time_zone_new_commands() {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::{BUF_A0_VA, BUF_B0_VA};

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let clock = SessionClock::new();
        router
            .registry_mut()
            .register("time:su", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::SystemUser,
                    clock.clone(),
                ))
            })
            .expect("register time:su");
        let (_gh_su, time_su) = open_direct_session(&mut kernel, &mut router, "time:su");
        let mut mem = MockGuestMem::new();

        // ITimeZoneService 7 (permission denied on time:su), 8, 20.
        let r3 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_su,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        );
        let tz_sess = resolve_move_session(&kernel, r3.move_handles[0]);
        let a_desc = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 16,
            flags: 0,
        }];
        mem.write_raw(BUF_A0_VA, &[0u8; 16]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &a_desc,
                    &[],
                    &[],
                    7,
                    &[0u8; LOCATION_NAME_SIZE]
                ),
            )
            .result,
            ResultCode::TIME_PERMISSION_DENIED
        );
        let b_desc = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: TIME_ZONE_RULE_SIZE as u64,
            flags: 0,
        }];
        // Cmd 8 reads the file it is given, and refuses what is not one.
        let tokyo = time_zone::file(b"Asia/Tokyo").expect("listed");
        let tokyo_desc = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: tokyo.len() as u64,
            flags: 0,
        }];
        for (desc, expected) in [
            (&a_desc, ResultCode::TIME_INVALID_ARGUMENT),
            (&tokyo_desc, ResultCode::SUCCESS),
        ] {
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tz_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], desc, &b_desc, &[], 8, &[]),
            );
            assert_eq!(resp.result, expected);
            mem.write_raw(BUF_A0_VA, tokyo);
        }
        let rule = mem.read_raw(BUF_B0_VA, TIME_ZONE_RULE_SIZE);
        assert_eq!(Some(rule), time_zone::rule(b"Asia/Tokyo"));
        let tz_ev = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tz_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 20, &[]),
        );
        assert_eq!(tz_ev.result, ResultCode::SUCCESS);
        assert_eq!(tz_ev.copy_handles.len(), 1);
    }

    #[test]
    fn a_device_in_a_place_shows_the_local_time_of_that_place() {
        use crate::ipc::wire::BufferDescriptorC;
        use crate::services::test_harness::BUF_C0_VA;

        const NOON_UTC: i64 = 1_784_116_800; // 2026-07-15T12:00:00Z
        let clock = SessionClock::with_base(NOON_UTC, SESSION_CLOCK_SOURCE_ID)
            .in_location("America/New_York")
            .expect("listed");
        assert_eq!(clock.clone().in_location("America/Nowhere"), None);
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let shared = clock.clone();
        router
            .registry_mut()
            .register("time:u", move || {
                Box::new(TimeStaticService::new(
                    TimeServiceKind::User,
                    shared.clone(),
                ))
            })
            .expect("register time:u");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "time:u");
        let mut mem = MockGuestMem::new();
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        let zone = resolve_move_session(&kernel, resp.move_handles[0]);

        for cmd in [0, 6] {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]);
            let resp = send_cmif(&mut router, &mut kernel, caller, zone, &mut mem, &req);
            assert!(resp.raw_out.starts_with(b"America/New_York\0"), "{cmd}");
        }

        // 12:00 UTC is 08:00 there, in the summer time.
        let calendar = [0xEA, 0x07, 7, 15, 8, 0, 0, 0];
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 101, &NOON_UTC.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, zone, &mut mem, &req);
        assert_eq!(resp.raw_out[..8], calendar);
        assert_eq!(&resp.raw_out[16..20], b"EDT\0");
        let out = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 16,
        };
        let req = build_cmif_req(false, &[], &[], &[], &[], &[out], 202, &calendar);
        let resp = send_cmif(&mut router, &mut kernel, caller, zone, &mut mem, &req);
        assert_eq!(resp.raw_out[..4], 1_u32.to_le_bytes());
        assert_eq!(mem.read_raw(BUF_C0_VA, 8), NOON_UTC.to_le_bytes());

        let out = BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(CLOCK_SNAPSHOT_SIZE).expect("u16"),
        };
        let req = build_cmif_req(false, &[], &[], &[], &[], &[out], 400, &[0]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let snap = mem.read_raw(BUF_C0_VA, CLOCK_SNAPSHOT_SIZE);
        assert_eq!(snap[0x50..0x58], calendar);
        assert!(snap[0xA8..].starts_with(b"America/New_York\0"));
    }
}
