//! Horizon OS `ldn:u`, `ldn:m`, `ldn:s` deterministic offline LDN services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/ldn/` (`ldn.cpp`, `user_local_communication_service.cpp`,
//! `system_local_communication_service.cpp`, `monitor_service.cpp`, `ldn_results.h`, `ldn_types.h`).
//! Implements a clean offline state machine with persistent owned event handles and zero host networking.

use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

const ERROR_MODULE_LDN: u32 = 203;

const fn ldn_err(desc: u32) -> ResultCode {
    ResultCode::from_raw((desc << 9) | ERROR_MODULE_LDN)
}

/// Horizon OS `ldn` result code: bad state (`module = 203, desc = 32`).
pub const LDN_BAD_STATE: ResultCode = ldn_err(32);
/// Horizon OS `ldn` result code: no IP address (`module = 203, desc = 33`).
pub const LDN_NO_IP_ADDRESS: ResultCode = ldn_err(33);
/// Horizon OS `ldn` result code: bad input (`module = 203, desc = 96`).
pub const LDN_BAD_INPUT: ResultCode = ldn_err(96);

/// Exact ABI byte size of `nn::ldn::NetworkInfo` (`0x480`).
pub const LDN_NETWORK_INFO_SIZE: usize = 0x480;
/// Exact ABI byte size of `nn::ldn::SecurityParameter` (`0x20`).
pub const LDN_SECURITY_PARAMETER_SIZE: usize = 0x20;
/// Exact ABI byte size of `nn::ldn::NetworkConfig` (`0x20`).
pub const LDN_NETWORK_CONFIG_SIZE: usize = 0x20;
/// Offline loopback IPv4 address (`127.0.0.1` in `u32::from_be_bytes` / big-endian host value).
pub const LDN_OFFLINE_IPV4_ADDR: u32 = u32::from_be_bytes([127, 0, 0, 1]);
/// Offline subnet mask (`255.0.0.0`).
pub const LDN_OFFLINE_SUBNET_MASK: u32 = u32::from_be_bytes([255, 0, 0, 0]);

/// Horizon OS `nn::ldn::State`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LdnCommState {
    /// Not initialized.
    #[default]
    None = 0,
    /// Initialized and idle.
    Initialized = 1,
    /// Access point opened.
    AccessPointOpened = 2,
    /// Access point network created.
    AccessPointCreated = 3,
    /// Station opened.
    StationOpened = 4,
    /// Station connected.
    StationConnected = 5,
    /// Error / uninitialized state.
    Error = 6,
}

/// Shared per-session offline LDN state.
#[derive(Debug)]
pub struct LdnState {
    /// Current LDN state machine state.
    pub state: LdnCommState,
    /// Whether `Initialize` has been called.
    pub initialized: bool,
    /// Number of offline scans performed.
    pub scans_performed: u64,
}

impl Default for LdnState {
    fn default() -> Self {
        Self::new()
    }
}

impl LdnState {
    /// Creates a new uninitialized [`LdnState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: LdnCommState::None,
            initialized: false,
            scans_performed: 0,
        }
    }
}

/// Static command table for `ldn:u` (`IUserServiceCreator`).
pub const LDN_USER_CREATOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateUserLocalCommunicationService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateClientProcessMonitor",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ldn:s` (`ISystemServiceCreator`).
pub const LDN_SYSTEM_CREATOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateSystemLocalCommunicationService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateClientProcessMonitor",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ldn:m` (`IMonitorServiceCreator`).
pub const LDN_MONITOR_CREATOR_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateMonitorService",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `IUserLocalCommunicationService`.
pub const LDN_USER_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetNetworkInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetIpv4Address",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetDisconnectReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetSecurityParameter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetNetworkConfig",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "AttachStateChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "GetNetworkInfoLatestUpdate",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "Scan",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "ScanPrivate",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 104,
        name: "SetWirelessControllerRestriction",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 106,
        name: "SetProtocol",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "OpenAccessPoint",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "CloseAccessPoint",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "CreateNetwork",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 203,
        name: "CreateNetworkPrivate",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 204,
        name: "DestroyNetwork",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 206,
        name: "SetAdvertiseData",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 207,
        name: "SetStationAcceptPolicy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 208,
        name: "AddAcceptFilterEntry",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 300,
        name: "OpenStation",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 301,
        name: "CloseStation",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 302,
        name: "Connect",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 304,
        name: "Disconnect",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 400,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 401,
        name: "Finalize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 402,
        name: "Initialize2",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ISystemLocalCommunicationService`.
pub const LDN_SYSTEM_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "AttachStateChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 400,
        name: "InitializeSystem",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 401,
        name: "FinalizeSystem",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 403,
        name: "InitializeSystem2",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IMonitorService`.
pub const LDN_MONITOR_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetStateForMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "InitializeMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "FinalizeMonitor",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IClientProcessMonitor`.
pub const LDN_CLIENT_PROCESS_MONITOR_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "RegisterClient",
    status: ServiceCmdStatus::Implemented,
}];

/// Horizon OS `ldn:u` (`IUserServiceCreator`).
#[derive(Debug)]
pub struct LdnUserServiceCreator {
    state: Arc<Mutex<LdnState>>,
}

impl Default for LdnUserServiceCreator {
    fn default() -> Self {
        Self::new()
    }
}

impl LdnUserServiceCreator {
    /// Creates a new `ldn:u` creator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(LdnState::new())),
        }
    }

    /// Creates a new `ldn:u` creator sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<LdnState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for LdnUserServiceCreator {
    fn service_name(&self) -> &'static str {
        "ldn:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::ldn::detail::IUserServiceCreator"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LDN_USER_CREATOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    UserLocalCommunicationService::with_state("ldn:u", Arc::clone(&self.state)),
                ))],
                always_move_handles: false,
            },
            1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(LdnClientProcessMonitor::new(
                    "ldn:u",
                )))],
                always_move_handles: false,
            },
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `ldn:s` (`ISystemServiceCreator`).
#[derive(Debug)]
pub struct LdnSystemServiceCreator {
    state: Arc<Mutex<LdnState>>,
}

impl Default for LdnSystemServiceCreator {
    fn default() -> Self {
        Self::new()
    }
}

impl LdnSystemServiceCreator {
    /// Creates a new `ldn:s` creator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(LdnState::new())),
        }
    }

    /// Creates a new `ldn:s` creator sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<LdnState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for LdnSystemServiceCreator {
    fn service_name(&self) -> &'static str {
        "ldn:s"
    }

    fn interface_name(&self) -> &'static str {
        "nn::ldn::detail::ISystemServiceCreator"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LDN_SYSTEM_CREATOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    SystemLocalCommunicationService::new(Arc::clone(&self.state)),
                ))],
                always_move_handles: false,
            },
            1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(LdnClientProcessMonitor::new(
                    "ldn:s",
                )))],
                always_move_handles: false,
            },
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `ldn:m` (`IMonitorServiceCreator`).
#[derive(Debug, Default)]
pub struct LdnMonitorServiceCreator;

impl LdnMonitorServiceCreator {
    /// Creates a new `ldn:m` creator.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for LdnMonitorServiceCreator {
    fn service_name(&self) -> &'static str {
        "ldn:m"
    }

    fn interface_name(&self) -> &'static str {
        "nn::ldn::detail::IMonitorServiceCreator"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LDN_MONITOR_CREATOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(LdnMonitorService::new()))],
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `IUserLocalCommunicationService` offline state machine.
#[derive(Debug)]
pub struct UserLocalCommunicationService {
    service_name: &'static str,
    state: Arc<Mutex<LdnState>>,
    state_change_event: Option<KernelObjectHandle>,
}

impl UserLocalCommunicationService {
    /// Creates a new `IUserLocalCommunicationService` sharing `state`.
    #[must_use]
    pub const fn with_state(service_name: &'static str, state: Arc<Mutex<LdnState>>) -> Self {
        Self {
            service_name,
            state,
            state_change_event: None,
        }
    }

    fn signal_state_change(&self, ctx: &mut IpcContext<'_>) {
        if let Some(h) = self.state_change_event {
            let _ = ctx.signal_event(h);
        }
    }

    fn handle_get_network_info(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.state != LdnCommState::AccessPointCreated
            && guard.state != LdnCommState::StationConnected
        {
            return IpcResponse::err(LDN_BAD_STATE);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: if req.buffer_c_lens.is_empty() {
                Vec::new()
            } else {
                vec![(0, vec![0_u8; LDN_NETWORK_INFO_SIZE])]
            },
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_attach_state_change_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(h) = self.state_change_event {
            h
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.state_change_event = Some(h);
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

    fn transition_state(
        &self,
        ctx: &mut IpcContext<'_>,
        require_init: bool,
        required_state: Option<LdnCommState>,
        next_state: LdnCommState,
        set_init: Option<bool>,
    ) -> IpcResponse {
        {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            if require_init && !guard.initialized {
                return IpcResponse::err(LDN_BAD_STATE);
            }
            if let Some(req_st) = required_state
                && guard.state != req_st
            {
                return IpcResponse::err(LDN_BAD_STATE);
            }
            if let Some(init) = set_init {
                guard.initialized = init;
            }
            guard.state = next_state;
        }
        self.signal_state_change(ctx);
        IpcResponse::ok()
    }
}

impl ServiceHandler for UserLocalCommunicationService {
    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::ldn::detail::IUserLocalCommunicationService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LDN_USER_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let st = if guard.initialized {
                    guard.state
                } else {
                    LdnCommState::Error
                };
                IpcResponse::ok_raw((st as u32).to_le_bytes().to_vec())
            }
            1 => self.handle_get_network_info(req),
            2 => {
                let mut raw = Vec::with_capacity(8);
                raw.extend_from_slice(&LDN_OFFLINE_IPV4_ADDR.to_le_bytes());
                raw.extend_from_slice(&LDN_OFFLINE_SUBNET_MASK.to_le_bytes());
                IpcResponse::ok_raw(raw)
            }
            3 => IpcResponse::ok_raw(0_i16.to_le_bytes().to_vec()),
            4 => IpcResponse::ok_raw(vec![0_u8; LDN_SECURITY_PARAMETER_SIZE]),
            5 => IpcResponse::ok_raw(vec![0_u8; LDN_NETWORK_CONFIG_SIZE]),
            100 => self.handle_attach_state_change_event(ctx),
            101 => IpcResponse::err(LDN_BAD_STATE),
            302 => {
                ctx.record_stub_ok(self.interface_name(), 302);
                IpcResponse::err(LDN_BAD_STATE)
            }
            102 | 103 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if !guard.initialized {
                    return IpcResponse::err(LDN_BAD_STATE);
                }
                guard.scans_performed = guard.scans_performed.saturating_add(1);
                drop(guard);
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok_raw(0_u16.to_le_bytes().to_vec())
            }
            104 | 106 | 206 | 207 | 208 => IpcResponse::ok(),
            200 => {
                ctx.record_stub_ok(self.interface_name(), 200);
                self.transition_state(ctx, true, None, LdnCommState::AccessPointOpened, None)
            }
            201 | 301 | 304 => {
                self.transition_state(ctx, false, None, LdnCommState::Initialized, None)
            }
            202 | 203 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                self.transition_state(
                    ctx,
                    false,
                    Some(LdnCommState::AccessPointOpened),
                    LdnCommState::AccessPointCreated,
                    None,
                )
            }
            204 => self.transition_state(ctx, false, None, LdnCommState::AccessPointOpened, None),
            300 => {
                ctx.record_stub_ok(self.interface_name(), 300);
                self.transition_state(ctx, true, None, LdnCommState::StationOpened, None)
            }
            400 | 402 => {
                self.transition_state(ctx, false, None, LdnCommState::Initialized, Some(true))
            }
            401 => self.transition_state(ctx, false, None, LdnCommState::None, Some(false)),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(h) = self.state_change_event.take() {
            let _ = ctx.release_service_ref(h);
        }
    }
}

/// Horizon OS `ISystemLocalCommunicationService`.
#[derive(Debug)]
pub struct SystemLocalCommunicationService {
    state: Arc<Mutex<LdnState>>,
    state_change_event: Option<KernelObjectHandle>,
}

impl SystemLocalCommunicationService {
    /// Creates a new `ISystemLocalCommunicationService` sharing `state`.
    #[must_use]
    pub const fn new(state: Arc<Mutex<LdnState>>) -> Self {
        Self {
            state,
            state_change_event: None,
        }
    }
}

impl ServiceHandler for SystemLocalCommunicationService {
    fn service_name(&self) -> &'static str {
        "ldn:s"
    }

    fn interface_name(&self) -> &'static str {
        "nn::ldn::detail::ISystemLocalCommunicationService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LDN_SYSTEM_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw((guard.state as u32).to_le_bytes().to_vec())
            }
            100 => {
                let obj_h = if let Some(h) = self.state_change_event {
                    h
                } else {
                    match ctx.create_owned_event(false) {
                        Ok(h) => {
                            self.state_change_event = Some(h);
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
            400 | 403 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.initialized = true;
                guard.state = LdnCommState::Initialized;
                IpcResponse::ok()
            }
            401 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.initialized = false;
                guard.state = LdnCommState::None;
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(h) = self.state_change_event.take() {
            let _ = ctx.release_service_ref(h);
        }
    }
}

/// Horizon OS `IMonitorService` (`ldn:m`).
#[derive(Debug, Default)]
pub struct LdnMonitorService;

impl LdnMonitorService {
    /// Creates a new `IMonitorService`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for LdnMonitorService {
    fn service_name(&self) -> &'static str {
        "ldn:m"
    }

    fn interface_name(&self) -> &'static str {
        "nn::ldn::detail::IMonitorService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LDN_MONITOR_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok_raw((LdnCommState::None as u32).to_le_bytes().to_vec()),
            100 | 101 => IpcResponse::ok(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `IClientProcessMonitor`.
#[derive(Debug)]
pub struct LdnClientProcessMonitor {
    service_name: &'static str,
}

impl LdnClientProcessMonitor {
    /// Creates a new `IClientProcessMonitor`.
    #[must_use]
    pub const fn new(service_name: &'static str) -> Self {
        Self { service_name }
    }
}

impl ServiceHandler for LdnClientProcessMonitor {
    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::ldn::detail::IClientProcessMonitor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LDN_CLIENT_PROCESS_MONITOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            IpcResponse::ok()
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::wire::BufferDescriptorC;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        BUF_C0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session,
        resolve_move_session, send_cmif,
    };

    #[test]
    fn ldn_user_state_machine_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(LdnState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("ldn:u", move || {
                Box::new(LdnUserServiceCreator::with_state(Arc::clone(&state_ref)))
            })
            .unwrap();

        let (_gh, root) = open_direct_session(&mut kernel, &mut router, "ldn:u");
        let mut mem = MockGuestMem::new();
        let ldn_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let ldn_sess = resolve_move_session(&kernel, ldn_mh);

        let st0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ldn_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(st0.raw_out.get(..4).unwrap().try_into().unwrap()),
            LdnCommState::Error as u32
        );

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ldn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 400, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let scan = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ldn_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 102, &[]),
        );
        assert_eq!(scan.result, ResultCode::SUCCESS);
        assert_eq!(
            u16::from_le_bytes(scan.raw_out.get(..2).unwrap().try_into().unwrap()),
            0
        );
        assert_eq!(state.lock().unwrap().scans_performed, 1);

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ldn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 200, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ldn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 202, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let c0 = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(LDN_NETWORK_INFO_SIZE).unwrap(),
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ldn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &c0, 1, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ldn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 300, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().state, LdnCommState::StationOpened);
    }

    #[test]
    fn ldn_user_event_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("ldn:u", || Box::new(LdnUserServiceCreator::new()))
            .unwrap();
        let (_gh, root) = open_direct_session(&mut kernel, &mut router, "ldn:u");
        let mut mem = MockGuestMem::new();
        let ldn_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let ldn_sess = resolve_move_session(&kernel, ldn_mh);

        let ev_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ldn_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
        );
        assert_eq!(ev_resp.result, ResultCode::SUCCESS);
        let ev_h = *ev_resp.copy_handles.first().unwrap();
        let crate::handle_table::ResolvedHandle::Object(ev_obj) =
            kernel.handle_table().resolve(ev_h).unwrap()
        else {
            panic!("expected state change event");
        };
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: ev_h },
            None,
        );
        router.reclaim_session(&mut kernel, ldn_sess);
        assert!(kernel.objects().get(ev_obj).is_err());
    }

    #[test]
    fn ldn_system_and_monitor_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(LdnState::new()));
        let s_sys = Arc::clone(&state);
        router
            .registry_mut()
            .register("ldn:s", move || {
                Box::new(LdnSystemServiceCreator::with_state(Arc::clone(&s_sys)))
            })
            .unwrap();
        router
            .registry_mut()
            .register("ldn:m", || Box::new(LdnMonitorServiceCreator::new()))
            .unwrap();
        let mut mem = MockGuestMem::new();

        let (_gh_s, sys_root) = open_direct_session(&mut kernel, &mut router, "ldn:s");
        let sys_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let sys_sess = resolve_move_session(&kernel, sys_mh);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 400, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().state, LdnCommState::Initialized);

        let (_gh_m, mon_root) = open_direct_session(&mut kernel, &mut router, "ldn:m");
        let mon_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mon_root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let mon_sess = resolve_move_session(&kernel, mon_mh);
        let mon_st = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mon_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(mon_st.raw_out.get(..4).unwrap().try_into().unwrap()),
            LdnCommState::None as u32
        );
    }
}
