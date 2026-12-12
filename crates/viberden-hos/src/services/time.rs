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

use viberden_types::{ByteLen, KernelObjectHandle};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::kernel_objects::KSharedMemory;
use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;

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
        cmd_id: 20,
        name: "GetSharedMemoryNativeHandle",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `time::ISystemClock`.
pub const TIME_SYSTEM_CLOCK_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetCurrentTime",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `time::ISteadyClock`.
pub const TIME_STEADY_CLOCK_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetCurrentTimePoint",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `time::ITimeZoneService`.
pub const TIME_ZONE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetDeviceLocationName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "ToCalendarTimeWithMyRule",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Deterministic session virtual clock shared across `time:u`, `time:a`, and `time:s`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionClock {
    /// Base POSIX timestamp (seconds since Unix epoch) at virtual tick `0`.
    pub base_posix_secs: i64,
    /// Deterministic non-zero UUID matching `steady_time_points` and `SystemClockContext`.
    pub clock_source_id: [u8; 16],
}

impl Default for SessionClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionClock {
    /// Creates a deterministic [`SessionClock`] anchored at `2025-01-01T00:00:00Z`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base_posix_secs: DEFAULT_BASE_POSIX_SECS,
            clock_source_id: SESSION_CLOCK_SOURCE_ID,
        }
    }

    /// Creates a [`SessionClock`] with an explicit base POSIX timestamp and source UUID.
    #[must_use]
    pub const fn with_base(base_posix_secs: i64, clock_source_id: [u8; 16]) -> Self {
        Self {
            base_posix_secs,
            clock_source_id,
        }
    }

    /// Computes monotonic elapsed seconds from virtual `ticks` and `cntfrq_hz`.
    pub fn elapsed_secs(ticks: u64, cntfrq_hz: u64) -> Result<i64, ResultCode> {
        let secs = ticks
            .checked_div(cntfrq_hz)
            .ok_or(ResultCode::TIME_INVALID_ARGUMENT)?;
        i64::try_from(secs).map_err(|_| ResultCode::TIME_OVERFLOW)
    }

    /// Computes current virtual POSIX time (`base_posix_secs + elapsed_secs`).
    pub fn current_posix_secs(&self, ticks: u64, cntfrq_hz: u64) -> Result<i64, ResultCode> {
        let elapsed = Self::elapsed_secs(ticks, cntfrq_hz)?;
        self.base_posix_secs
            .checked_add(elapsed)
            .ok_or(ResultCode::TIME_OVERFLOW)
    }

    /// Encodes the boot-once `0x1000`-byte `time` `SharedMemoryStruct`.
    ///
    /// Written **once** at session boot (never rewritten per tick): `libnx` computes
    /// `offset + (steady.base_time_ns + armTicksToNs(armGetSystemTick())) / 1_000_000_000`,
    /// where `steady.base_time_ns == 0` and `offset == self.base_posix_secs`.
    #[must_use]
    pub fn encode_shared_memory(&self) -> [u8; TIME_SHARED_MEMORY_SIZE] {
        let mut buf = [0u8; TIME_SHARED_MEMORY_SIZE];

        // 0x000: steady_time_points (LockFreeAtomicType<SteadyClockTimePoint>, 0x18 B each)
        // m_counter = 1 -> active slot is m_value[1] at offset 0x000 + 8 + 0x18 = 0x020.
        write_u32_le(&mut buf, TIME_SHM_STEADY_OFFSET, 1);
        write_i64_le(&mut buf, 0x020, 0); // base_time = 0 ns at ticks = 0
        write_bytes(&mut buf, 0x028, &self.clock_source_id);

        // 0x038: local_system_clock_contexts (LockFreeAtomicType<SystemClockContext>, 0x20 B each)
        // m_counter = 1 -> active slot is m_value[1] at offset 0x038 + 8 + 0x20 = 0x060.
        write_u32_le(&mut buf, TIME_SHM_LOCAL_CONTEXT_OFFSET, 1);
        write_i64_le(&mut buf, 0x060, self.base_posix_secs);
        write_i64_le(&mut buf, 0x068, 0); // steady_time_point.time_point = 0 s
        write_bytes(&mut buf, 0x070, &self.clock_source_id);

        // 0x080: network_system_clock_contexts (LockFreeAtomicType<SystemClockContext>, 0x20 B each)
        // m_counter = 1 -> active slot is m_value[1] at offset 0x080 + 8 + 0x20 = 0x0A8.
        write_u32_le(&mut buf, TIME_SHM_NETWORK_CONTEXT_OFFSET, 1);
        write_i64_le(&mut buf, 0x0A8, self.base_posix_secs);
        write_i64_le(&mut buf, 0x0B0, 0); // steady_time_point.time_point = 0 s
        write_bytes(&mut buf, 0x0B8, &self.clock_source_id);

        // 0x0C8: automatic_corrections (m_counter = 1, m_value = [0, 0], pad = [0, 0])
        write_u32_le(&mut buf, TIME_SHM_AUTO_CORRECTION_OFFSET, 1);

        // 0x0D0: continuous_adjustment_time_points (m_counter = 1, zeroed slots)
        write_u32_le(&mut buf, TIME_SHM_CONTINUOUS_ADJUST_OFFSET, 1);

        buf
    }
}

/// Distinct permission level for each Horizon OS `time:*` port (`time:u`, `time:a`, `time:s`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeServiceKind {
    /// `time:u` — User (read-only).
    User,
    /// `time:a` — Admin / Menu (may write local/user clocks and timezone).
    Admin,
    /// `time:s` — System (system service permissions, distinct from `time:u`).
    System,
}

impl TimeServiceKind {
    /// Returns the registered `sm:` service name for this port kind.
    #[must_use]
    pub const fn service_name(self) -> &'static str {
        match self {
            Self::User => "time:u",
            Self::Admin => "time:a",
            Self::System => "time:s",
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

    /// Returns whether this port holds system-level time permissions (`time:s`).
    #[must_use]
    pub const fn is_system(self) -> bool {
        matches!(self, Self::System)
    }
}

/// Horizon OS `time::IStaticService` handler for `time:u`, `time:a`, and `time:s`.
#[derive(Debug)]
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
}

impl ServiceHandler for TimeStaticService {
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
            0 | 1 | 4 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(SystemClock::new(
                    self.kind, self.clock,
                )))],
                always_move_handles: false,
            },
            2 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(SteadyClock::new(
                    self.kind, self.clock,
                )))],
                always_move_handles: false,
            },
            3 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(TimeZoneService::new(
                    self.kind,
                )))],
                always_move_handles: false,
            },
            20 => self.handle_get_shared_memory_native_handle(ctx),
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
#[derive(Debug)]
pub struct SystemClock {
    kind: TimeServiceKind,
    clock: SessionClock,
}

impl SystemClock {
    /// Creates a new `time::ISystemClock` sub-interface.
    #[must_use]
    pub const fn new(kind: TimeServiceKind, clock: SessionClock) -> Self {
        Self { kind, clock }
    }
}

impl ServiceHandler for SystemClock {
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
        if req.cmd_id == 0 {
            match self
                .clock
                .current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
            {
                Ok(secs) => IpcResponse::ok_raw(secs.to_le_bytes().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `time::ISteadyClock` sub-interface.
#[derive(Debug)]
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
        if req.cmd_id == 0 {
            match SessionClock::elapsed_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
            {
                Ok(secs) => {
                    let mut out = Vec::with_capacity(0x18);
                    out.extend_from_slice(&secs.to_le_bytes());
                    out.extend_from_slice(&self.clock.clock_source_id);
                    IpcResponse::ok_raw(out)
                }
                Err(rc) => IpcResponse::err(rc),
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `time::ITimeZoneService` sub-interface (pure UTC rule).
#[derive(Debug)]
pub struct TimeZoneService {
    kind: TimeServiceKind,
}

impl TimeZoneService {
    /// Creates a new `time::ITimeZoneService` sub-interface.
    #[must_use]
    pub const fn new(kind: TimeServiceKind) -> Self {
        Self { kind }
    }
}

impl ServiceHandler for TimeZoneService {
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
            0 => {
                let mut loc = [0u8; LOCATION_NAME_SIZE];
                write_bytes(&mut loc, 0, b"UTC");
                IpcResponse::ok_raw(loc.to_vec())
            }
            101 => {
                let Some(posix_time) = read_i64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match posix_to_utc_calendar_bytes(posix_time) {
                    Ok(bytes) => IpcResponse::ok_raw(bytes.to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Pure checked UTC conversion from `posix_time` to `CalendarTime (8 B) + CalendarAdditionalInfo (24 B)`.
pub fn posix_to_utc_calendar_bytes(posix_time: i64) -> Result<[u8; 0x20], ResultCode> {
    let days = posix_time.div_euclid(86_400);
    let rem_secs = posix_time.rem_euclid(86_400);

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
    write_bytes(&mut out, 0x10, b"UTC\0\0\0\0\0");
    // is_dst = 0 at 0x18, ut_offset = 0 at 0x1C (already zeroed).
    Ok(out)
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
            router
                .registry_mut()
                .register("time:u", move || {
                    Box::new(TimeStaticService::new(TimeServiceKind::User, clock))
                })
                .expect("register time:u");
            let (_gh, time_sess) = open_direct_session(&mut kernel, &mut router, "time:u");
            let mut mem = MockGuestMem::new();

            // Boot-once shmem encoding (written once, never rewritten when ticks advance).
            let shm = clock.encode_shared_memory();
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
                Box::new(TimeStaticService::new(TimeServiceKind::User, clock))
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
    #[expect(
        clippy::too_many_lines,
        reason = "covers UTC calendar conversions across epoch, leap centuries, and overflow"
    )]
    fn timezone_location_and_calendar_conversions_and_overflow() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let clock = SessionClock::new();
        router
            .registry_mut()
            .register("time:a", move || {
                Box::new(TimeStaticService::new(TimeServiceKind::Admin, clock))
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
}
