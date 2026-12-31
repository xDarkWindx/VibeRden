//! Horizon OS `apm` service and declarative service support classification (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - [`ApmManager`] (`apm::IManager`): `OpenSession` (0), `GetPerformanceMode` (1).
//! - [`ApmSession`] (`apm::ISession`): `SetPerformanceConfiguration` (0),
//!   `GetPerformanceConfiguration` (1).
//! - Single declarative [`DECLARED_SERVICES`] table backing [`ServiceSupportStatus`] and
//!   [`service_status`] (used by `viberden-cli inspect` and validated 1:1 against `hos_catalog`).

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Default Horizon OS performance configuration value for `Normal` mode (`Config7 = 0x20003`).
pub const DEFAULT_NORMAL_PERF_CONFIG: u32 = 0x0002_0003;
/// Default Horizon OS performance configuration value for `Boost` mode (`Config8 = 0x20004`).
pub const DEFAULT_BOOST_PERF_CONFIG: u32 = 0x0002_0004;
/// Horizon OS `PerformanceConfiguration::Config13` (`0x9222_0009`, `CpuBoostMode::FastLoad`).
pub const PERF_CONFIG_FAST_LOAD: u32 = 0x9222_0009;
/// Horizon OS `PerformanceConfiguration::Config15` (`0x9222_000B`, `CpuBoostMode::Partial`).
pub const PERF_CONFIG_PARTIAL: u32 = 0x9222_000B;

/// Static command table for `apm::IManager`.
pub const APM_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "OpenSession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetPerformanceMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "IsCpuOverclockEnabled",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `apm::ISession`.
pub const APM_SESSION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "SetPerformanceConfiguration",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetPerformanceConfiguration",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "SetCpuOverclockEnabled",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `apm:sys::ISystemManager`.
pub const APM_SYS_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetPerformanceEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "SetCpuBoostMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GetCurrentPerformanceConfiguration",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Per-session mutable APM state shared between `apm::IManager`, `apm:sys`, and `apm::ISession`.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct ApmState {
    /// Current performance mode (`0` = Normal, `1` = Boost).
    pub performance_mode: i32,
    /// Performance configuration words indexed by mode (`0` = Normal, `1` = Boost).
    pub configs: [u32; 2],
    /// Whether CPU overclock is enabled (`SetCpuOverclockEnabled` / `IsCpuOverclockEnabled`).
    pub cpu_overclock_enabled: bool,
}

impl Default for ApmState {
    fn default() -> Self {
        Self::new()
    }
}

impl ApmState {
    /// Creates a deterministic default [`ApmState`] in `Normal` mode (`0`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            performance_mode: 0,
            configs: [DEFAULT_NORMAL_PERF_CONFIG, DEFAULT_BOOST_PERF_CONFIG],
            cpu_overclock_enabled: false,
        }
    }

    /// Maps `nn::oe::CpuBoostMode` (`0` = `Normal` -> `Config7`, `1` = `FastLoad` -> `Config13`,
    /// `2` = `Partial` -> `Config15`) onto the active performance configuration.
    pub fn set_cpu_boost_mode(&mut self, mode: u32) -> Result<(), ResultCode> {
        let config = match mode {
            0 => DEFAULT_NORMAL_PERF_CONFIG,
            1 => PERF_CONFIG_FAST_LOAD,
            2 => PERF_CONFIG_PARTIAL,
            _ => return Err(ResultCode::KERNEL_INVALID_ENUM_VALUE),
        };
        self.configs = [config, config];
        Ok(())
    }

    /// Returns the active performance configuration for the current `performance_mode`.
    #[must_use]
    pub fn current_performance_configuration(&self) -> u32 {
        let idx = usize::try_from(self.performance_mode).unwrap_or(0);
        self.configs
            .get(idx)
            .copied()
            .unwrap_or(DEFAULT_NORMAL_PERF_CONFIG)
    }
}

/// Horizon OS `apm::IManager` service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct ApmManager {
    state: Arc<Mutex<ApmState>>,
}

impl Default for ApmManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ApmManager {
    /// Creates an `apm::IManager` with fresh per-session [`ApmState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(ApmState::new())))
    }

    /// Creates an `apm::IManager` sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<ApmState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ApmManager {
    crate::ipc::saved_service!(ApmManager);

    fn service_name(&self) -> &'static str {
        "apm"
    }

    fn interface_name(&self) -> &'static str {
        "apm::IManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APM_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(ApmSession::new(Arc::clone(
                    &self.state,
                ))))],
                always_move_handles: false,
            },
            1 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.performance_mode.to_le_bytes().to_vec())
            }
            6 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.cpu_overclock_enabled)])
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `apm:sys::ISystemManager` service handler (`SetCpuBoostMode`,
/// `GetCurrentPerformanceConfiguration`).
#[derive(Debug, viberden_state::SaveState)]
pub struct ApmSysManager {
    state: Arc<Mutex<ApmState>>,
}

impl Default for ApmSysManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ApmSysManager {
    /// Creates an `apm:sys` manager with fresh per-session [`ApmState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(ApmState::new())))
    }

    /// Creates an `apm:sys` manager sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<ApmState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ApmSysManager {
    crate::ipc::saved_service!(ApmSysManager);

    fn service_name(&self) -> &'static str {
        "apm:sys"
    }

    fn interface_name(&self) -> &'static str {
        "apm:sys::ISystemManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APM_SYS_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(ApmSession::new(Arc::clone(
                    &self.state,
                ))))],
                always_move_handles: false,
            },
            6 => {
                let Some(mode) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.set_cpu_boost_mode(mode) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            7 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(
                    guard
                        .current_performance_configuration()
                        .to_le_bytes()
                        .to_vec(),
                )
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `apm::ISession` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct ApmSession {
    state: Arc<Mutex<ApmState>>,
}

impl ApmSession {
    /// Creates an `apm::ISession` bound to `state`.
    #[must_use]
    pub const fn new(state: Arc<Mutex<ApmState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ApmSession {
    crate::ipc::saved_service!(ApmSession);

    fn service_name(&self) -> &'static str {
        "apm"
    }

    fn interface_name(&self) -> &'static str {
        "apm::ISession"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APM_SESSION_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let (Some(mode), Some(config)) =
                    (read_i32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(idx) = usize::try_from(mode) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(slot) = guard.configs.get_mut(idx) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                *slot = config;
                IpcResponse::ok()
            }
            1 => {
                let Some(mode) = read_i32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(idx) = usize::try_from(mode) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(&config) = guard.configs.get(idx) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                IpcResponse::ok_raw(config.to_le_bytes().to_vec())
            }
            2 => {
                let Some(&enabled) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.cpu_overclock_enabled = enabled != 0;
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Declarative support classification for a named Horizon OS service (`viberden-cli inspect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ServiceSupportStatus {
    /// Service is implemented with functional HOS semantics.
    Implemented,
    /// Service is registered only as a declared `StubOk` surface.
    StubOk,
    /// Service is known in `hos_catalog` and intentionally unimplemented (`ServiceGapReport`).
    Unimplemented,
    /// Service name is not present in the declarative service table.
    Unknown,
}

/// Single entry in the canonical declarative service support table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclaredServiceEntry {
    /// Registered HOS service name (matches `viberden_hw_spec::hos_catalog::SERVICES`).
    pub name: &'static str,
    /// Support classification.
    pub status: ServiceSupportStatus,
}

/// Canonical, strictly sorted declarative table of all known HOS services.
///
/// Single source of truth for [`service_status`] — never duplicated.
pub const DECLARED_SERVICES: &[DeclaredServiceEntry] = &[
    DeclaredServiceEntry {
        name: "aoc:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "apm",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "apm:sys",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "appletAE",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "appletOE",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "auddmg:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "audin:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "audsmx:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "bcat:a",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "bcat:m",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "bcat:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "bcat:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "bpc",
        status: ServiceSupportStatus::Unimplemented,
    },
    DeclaredServiceEntry {
        name: "bt",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "btm:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "caps:a",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "caps:c",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "caps:dc",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "caps:sc",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "caps:ss",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "caps:su",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "caps:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "chat:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "clkrst",
        status: ServiceSupportStatus::Unimplemented,
    },
    DeclaredServiceEntry {
        name: "csrng",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "dispdrv",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ectx:aw",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ectx:r",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ectx:w",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "erpt:c",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "erpt:r",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "fatal:p",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "fatal:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "friend:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "fsp-srv",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "hid",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "hwopus",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "irs",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ldn:m",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ldn:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ldn:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ldr:ro",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "mii:e",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "mii:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "miiimg",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "mm:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nfc:am",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nfc:sys",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nfc:user",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nfp:dbg",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nfp:sys",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nfp:user",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ngc:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ngct:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nifm:a",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nifm:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nifm:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nim:eca",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nsd:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ntc",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nvdrv",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nvdrv:a",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nvdrv:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nvdrv:t",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "nvmemp",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "olsc:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "olsc:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "pcv",
        status: ServiceSupportStatus::Unimplemented,
    },
    DeclaredServiceEntry {
        name: "pl:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "prepo:a",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "prepo:a2",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "prepo:m",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "prepo:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "prepo:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "psm",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "psm:manu",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ro:1",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "ro:dmnt",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "set",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "set:sys",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "sfdnsres",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "sm:",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "spl:",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "spl:es",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "spl:fs",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "spl:manu",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "spl:mig",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "spl:ssl",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "spsm",
        status: ServiceSupportStatus::Unimplemented,
    },
    DeclaredServiceEntry {
        name: "ssl",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "time:a",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "time:r",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "time:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "time:su",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "time:u",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "vi:m",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "vi:s",
        status: ServiceSupportStatus::Implemented,
    },
    DeclaredServiceEntry {
        name: "vi:u",
        status: ServiceSupportStatus::Implemented,
    },
];

/// Returns the declarative [`ServiceSupportStatus`] for a Horizon OS service name.
#[must_use]
pub fn service_status(name: &str) -> ServiceSupportStatus {
    DECLARED_SERVICES
        .binary_search_by_key(&name, |entry| entry.name)
        .ok()
        .and_then(|idx| DECLARED_SERVICES.get(idx))
        .map_or(ServiceSupportStatus::Unknown, |entry| entry.status)
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(i32::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::IpcRouter;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    #[test]
    fn apm_manager_and_session_performance_configuration_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("apm", || Box::new(ApmManager::new()))
            .expect("register apm");
        let (_gh, apm_sess) = open_direct_session(&mut kernel, &mut router, "apm");
        let mut mem = MockGuestMem::new();

        // GetPerformanceMode (1) -> Normal (0).
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, apm_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[..4].try_into().expect("i32")),
            0
        );

        // OpenSession (0) -> apm::ISession.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, apm_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // SetPerformanceConfiguration (0) for mode 1 = 0x1234_5678.
        let mut set_raw = Vec::new();
        set_raw.extend_from_slice(&1_i32.to_le_bytes());
        set_raw.extend_from_slice(&0x1234_5678_u32.to_le_bytes());
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &set_raw);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );

        // GetPerformanceConfiguration (1) for mode 1 -> 0x1234_5678.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &1_i32.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(resp.raw_out[..4].try_into().expect("u32")),
            0x1234_5678
        );

        // Invalid performance mode rejected with KERNEL_INVALID_ENUM_VALUE.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &9_i32.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::KERNEL_INVALID_ENUM_VALUE);

        // SetCpuOverclockEnabled (cmd 2 on ISession) reflected by IsCpuOverclockEnabled (cmd 6 on IManager).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[1u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let oc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            apm_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[]),
        );
        assert_eq!(oc.result, ResultCode::SUCCESS);
        assert_eq!(oc.raw_out[0], 1);
    }

    #[test]
    fn apm_sys_cpu_boost_mode_updates_current_performance_configuration() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let shared = Arc::new(Mutex::new(ApmState::new()));
        let s = Arc::clone(&shared);
        router
            .registry_mut()
            .register("apm:sys", move || {
                Box::new(ApmSysManager::with_state(Arc::clone(&s)))
            })
            .expect("register apm:sys");
        let (_gh, sys_sess) = open_direct_session(&mut kernel, &mut router, "apm:sys");
        let mut mem = MockGuestMem::new();

        // Default -> Config7 (0x20003).
        let r0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(r0.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(r0.raw_out[..4].try_into().expect("u32")),
            DEFAULT_NORMAL_PERF_CONFIG
        );

        // SetCpuBoostMode(FastLoad = 1) -> Config13 (0x9222_0009).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &1_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(r1.raw_out[..4].try_into().expect("u32")),
            PERF_CONFIG_FAST_LOAD
        );

        // SetCpuBoostMode(Normal = 0) -> back to Config7 (0x20003).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &0_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(r2.raw_out[..4].try_into().expect("u32")),
            DEFAULT_NORMAL_PERF_CONFIG
        );

        // Invalid boost mode rejected with KERNEL_INVALID_ENUM_VALUE.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &9_u32.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );

        // SetCpuBoostMode(Partial = 2) -> Config15 (0x9222_000B).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &2_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r3 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(r3.raw_out[..4].try_into().expect("u32")),
            PERF_CONFIG_PARTIAL
        );

        // GetPerformanceEvent (cmd 1) returns an apm::ISession sharing ApmState, and metadata matches.
        let ev_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(ev_resp.result, ResultCode::SUCCESS);
        let sub_sess = resolve_move_session(&kernel, ev_resp.move_handles[0]);
        let cfg = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sub_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &0_i32.to_le_bytes()),
        );
        assert_eq!(cfg.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(cfg.raw_out[..4].try_into().expect("u32")),
            PERF_CONFIG_PARTIAL
        );

        let mgr = ApmSysManager::new();
        assert_eq!(mgr.interface_name(), "apm:sys::ISystemManager");
        assert_eq!(mgr.command_table(), APM_SYS_COMMANDS);
    }

    #[test]
    fn service_status_covers_all_declared_and_unknown_services() {
        assert_eq!(service_status("fsp-srv"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("set:sys"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("set"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("time:u"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("time:a"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("time:s"), ServiceSupportStatus::Implemented);
        assert_eq!(
            service_status("appletOE"),
            ServiceSupportStatus::Implemented
        );
        assert_eq!(
            service_status("appletAE"),
            ServiceSupportStatus::Implemented
        );
        assert_eq!(service_status("hid"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("aoc:u"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("pl:u"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("nsd:u"), ServiceSupportStatus::Implemented);
        assert_eq!(
            service_status("sfdnsres"),
            ServiceSupportStatus::Implemented
        );
        assert_eq!(service_status("ssl"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("csrng"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("apm"), ServiceSupportStatus::Implemented);
        assert_eq!(service_status("sm:"), ServiceSupportStatus::Implemented);
        for name in [
            "nvdrv", "nvdrv:a", "nvdrv:s", "nvdrv:t", "vi:u", "vi:m", "vi:s",
        ] {
            assert_eq!(
                service_status(name),
                ServiceSupportStatus::Implemented,
                "expected Implemented for {name}"
            );
        }

        for name in ["spsm", "bpc", "pcv", "clkrst"] {
            assert_eq!(
                service_status(name),
                ServiceSupportStatus::Unimplemented,
                "expected Unimplemented for {name}"
            );
        }

        assert_eq!(service_status("no:such"), ServiceSupportStatus::Unknown);
        assert_eq!(service_status(""), ServiceSupportStatus::Unknown);
    }
}
