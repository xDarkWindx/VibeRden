//! Horizon OS `ldn:u`, `ldn:m`, `ldn:s` deterministic offline LDN services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/ldn/` (`ldn.cpp`, `user_local_communication_service.cpp`,
//! `system_local_communication_service.cpp`, `monitor_service.cpp`, `ldn_results.h`, `ldn_types.h`).
//! Implements a clean offline state machine with persistent owned event handles and zero host networking:
//! this console can host a network and see itself in it, a scan finds nobody and nothing can be joined.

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
/// Horizon OS `ldn` result code: advertise data too large (`module = 203, desc = 10`).
pub const LDN_ADVERTISE_DATA_TOO_LARGE: ResultCode = ldn_err(10);
/// Horizon OS `ldn` result code: a network without nodes (`module = 203, desc = 30`).
pub const LDN_INVALID_NODE_COUNT: ResultCode = ldn_err(30);
/// Horizon OS `ldn` result code: the network did not answer (`module = 203, desc = 31`).
pub const LDN_CONNECTION_FAILED: ResultCode = ldn_err(31);
/// Horizon OS `ldn` result code: more node updates asked than nodes (`module = 203, desc = 50`).
pub const LDN_INVALID_BUFFER_COUNT: ResultCode = ldn_err(50);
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

/// Byte size of `nn::ldn::CreateNetworkConfig` and of its private form, which carries the security
/// parameter too.
const CREATE_NETWORK_CONFIG_SIZE: usize = 0x98;
const CREATE_NETWORK_CONFIG_PRIVATE_SIZE: usize = 0xB8;
const NODE_COUNT_MAX: usize = 8;
const NODE_INFO_SIZE: usize = 0x40;
const NODE_LATEST_UPDATE_SIZE: usize = 8;
const ADVERTISE_DATA_SIZE_MAX: usize = 384;
/// Channel a network takes when the application leaves the choice to the console.
const DEFAULT_WIFI_CHANNEL: i16 = 6;

/// Field offsets inside `nn::ldn::NetworkInfo`.
mod network_info {
    pub(super) const SESSION_ID: usize = 0x10;
    pub(super) const BSSID: usize = 0x20;
    pub(super) const SSID: usize = 0x26;
    pub(super) const CHANNEL: usize = 0x48;
    pub(super) const LINK_LEVEL: usize = 0x4A;
    pub(super) const NETWORK_TYPE: usize = 0x4B;
    pub(super) const SECURITY_PARAMETER: usize = 0x50;
    pub(super) const SECURITY_MODE: usize = 0x60;
    pub(super) const NODE_COUNT_MAX: usize = 0x66;
    pub(super) const NODE_COUNT: usize = 0x67;
    pub(super) const NODES: usize = 0x68;
    pub(super) const ADVERTISE_DATA_SIZE: usize = 0x26A;
    pub(super) const ADVERTISE_DATA: usize = 0x26C;
}

fn put(out: &mut [u8], offset: usize, bytes: &[u8]) {
    if let Some(slot) = out.get_mut(offset..offset.saturating_add(bytes.len())) {
        slot.copy_from_slice(bytes);
    }
}

fn field(bytes: &[u8], offset: usize, len: usize) -> &[u8] {
    bytes
        .get(offset..offset.saturating_add(len))
        .unwrap_or_default()
}

/// The network this console hosts, with itself as its only node.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct LdnHostedNetwork {
    info: [u8; LDN_NETWORK_INFO_SIZE],
    config: [u8; LDN_NETWORK_CONFIG_SIZE],
    /// What `GetNetworkInfoLatestUpdate` still has to tell about each node (`1` = connected).
    node_changes: [u8; NODE_COUNT_MAX],
}

impl LdnHostedNetwork {
    /// Builds the network `CreateNetwork` (or its private form) asks for. `serial` tells apart the
    /// identifiers of the networks of one session; the console draws them at random.
    fn create(raw: &[u8], private: bool, serial: u64) -> Option<Self> {
        let size = if private {
            CREATE_NETWORK_CONFIG_PRIVATE_SIZE
        } else {
            CREATE_NETWORK_CONFIG_SIZE
        };
        let raw = raw.get(..size)?;
        let security_mode = field(raw, 0, 2);
        let user_name = field(raw, if private { 0x64 } else { 0x44 }, 0x20);
        let mut config = [0_u8; LDN_NETWORK_CONFIG_SIZE];
        config.copy_from_slice(raw.get(size.checked_sub(LDN_NETWORK_CONFIG_SIZE)?..)?);
        if field(&config, 0x10, 2) == [0, 0] {
            put(&mut config, 0x10, &DEFAULT_WIFI_CHANNEL.to_le_bytes());
        }
        let version = field(&config, 0x14, 2);

        let mut parameter = [0_u8; LDN_SECURITY_PARAMETER_SIZE];
        if private {
            parameter.copy_from_slice(field(raw, 0x44, LDN_SECURITY_PARAMETER_SIZE));
        } else {
            for (word, chunk) in (0_u64..).zip(parameter.as_chunks_mut::<8>().0) {
                *chunk = mix(serial.wrapping_mul(4).wrapping_add(word)).to_le_bytes();
            }
        }
        let (random, session_id) = parameter.split_at(0x10);
        // A locally administered unicast address made of the console's own.
        let ip = LDN_OFFLINE_IPV4_ADDR.to_be_bytes();
        let mac = [2, 0, ip[0], ip[1], ip[2], ip[3]];

        let mut info = [0_u8; LDN_NETWORK_INFO_SIZE];
        put(&mut info, 0, field(&config, 0, 0x10));
        put(&mut info, network_info::SESSION_ID, session_id);
        put(&mut info, network_info::BSSID, &mac);
        let digits = session_id.iter().flat_map(|byte| [byte >> 4, byte & 0xF]);
        let ssid: String = digits
            .filter_map(|digit| char::from_digit(u32::from(digit), 16))
            .collect();
        put(&mut info, network_info::SSID, &[32]);
        put(
            &mut info,
            network_info::SSID.saturating_add(1),
            ssid.as_bytes(),
        );
        put(&mut info, network_info::CHANNEL, field(&config, 0x10, 2));
        put(&mut info, network_info::LINK_LEVEL, &[3]);
        put(&mut info, network_info::NETWORK_TYPE, &[2]);
        put(&mut info, network_info::SECURITY_PARAMETER, random);
        put(&mut info, network_info::SECURITY_MODE, security_mode);
        put(
            &mut info,
            network_info::NODE_COUNT_MAX,
            field(&config, 0x12, 1),
        );
        put(&mut info, network_info::NODE_COUNT, &[1]);
        for id in 0_u8..8 {
            let node =
                network_info::NODES.saturating_add(usize::from(id).saturating_mul(NODE_INFO_SIZE));
            put(&mut info, node.saturating_add(0x0A), &[id]);
        }
        let me = network_info::NODES;
        put(&mut info, me, &LDN_OFFLINE_IPV4_ADDR.to_le_bytes());
        put(&mut info, me.saturating_add(0x04), &mac);
        put(&mut info, me.saturating_add(0x0B), &[1]);
        put(&mut info, me.saturating_add(0x0C), user_name);
        put(&mut info, me.saturating_add(0x2E), version);
        Some(Self {
            info,
            config,
            node_changes: [1, 0, 0, 0, 0, 0, 0, 0],
        })
    }

    fn security_parameter(&self) -> Vec<u8> {
        [
            field(&self.info, network_info::SECURITY_PARAMETER, 0x10),
            field(&self.info, network_info::SESSION_ID, 0x10),
        ]
        .concat()
    }

    fn set_advertise_data(&mut self, data: &[u8]) {
        let size = u16::try_from(data.len()).unwrap_or(0);
        put(
            &mut self.info,
            network_info::ADVERTISE_DATA,
            &[0; ADVERTISE_DATA_SIZE_MAX],
        );
        put(&mut self.info, network_info::ADVERTISE_DATA, data);
        put(
            &mut self.info,
            network_info::ADVERTISE_DATA_SIZE,
            &size.to_le_bytes(),
        );
    }
}

/// Step of `SplitMix64`: a well spread identifier out of a small number, never zero in practice.
const fn mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Horizon OS `nn::ldn::State`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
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
#[derive(Debug, viberden_state::SaveState)]
pub struct LdnState {
    /// Current LDN state machine state.
    pub state: LdnCommState,
    /// Whether `Initialize` has been called.
    pub initialized: bool,
    /// Number of offline scans performed.
    pub scans_performed: u64,
    /// Network this console hosts, while the state is [`LdnCommState::AccessPointCreated`].
    pub network: Option<LdnHostedNetwork>,
    /// Data to advertise given before the network exists.
    pub advertise_data: Vec<u8>,
    /// Number of networks created.
    pub networks_created: u64,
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
            network: None,
            advertise_data: Vec::new(),
            networks_created: 0,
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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(LdnUserServiceCreator);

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
                out_objects: vec![OutObject::Interface(Box::new(
                    LdnClientProcessMonitor::new("ldn:u"),
                ))],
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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(LdnSystemServiceCreator);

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
                out_objects: vec![OutObject::Interface(Box::new(
                    LdnClientProcessMonitor::new("ldn:s"),
                ))],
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
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct LdnMonitorServiceCreator;

impl LdnMonitorServiceCreator {
    /// Creates a new `ldn:m` creator.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for LdnMonitorServiceCreator {
    crate::ipc::saved_service!(LdnMonitorServiceCreator);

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
#[derive(Debug, viberden_state::SaveState)]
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
        let Some(network) = &guard.network else {
            return IpcResponse::err(LDN_BAD_STATE);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: if req.buffer_c_lens.is_empty() {
                Vec::new()
            } else {
                vec![(0, network.info.to_vec())]
            },
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    /// `GetNetworkInfoLatestUpdate`: the network, and what changed on each node since last asked.
    fn handle_get_network_info_latest_update(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let entries = req.buffer_c_lens.get(1).map_or(0, |len| {
            len.checked_div(NODE_LATEST_UPDATE_SIZE).unwrap_or(0)
        });
        if entries == 0 {
            return IpcResponse::err(LDN_BAD_INPUT);
        }
        if entries > NODE_COUNT_MAX {
            return IpcResponse::err(LDN_INVALID_BUFFER_COUNT);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(network) = &mut guard.network else {
            return IpcResponse::err(LDN_BAD_STATE);
        };
        let mut updates = vec![0_u8; entries.saturating_mul(NODE_LATEST_UPDATE_SIZE)];
        for (out, change) in updates
            .as_chunks_mut::<NODE_LATEST_UPDATE_SIZE>()
            .0
            .iter_mut()
            .zip(&mut network.node_changes)
        {
            out[0] = std::mem::take(change);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: vec![(0, network.info.to_vec()), (1, updates)],
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    /// Answers with `read` of the hosted network, or refuses while there is none.
    fn with_network(&self, read: impl FnOnce(&LdnHostedNetwork) -> Vec<u8>) -> IpcResponse {
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard
            .network
            .as_ref()
            .map_or(IpcResponse::err(LDN_BAD_STATE), |network| {
                IpcResponse::ok_raw(read(network))
            })
    }

    fn handle_create_network(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            if guard.state != LdnCommState::AccessPointOpened {
                return IpcResponse::err(LDN_BAD_STATE);
            }
            let Some(mut network) =
                LdnHostedNetwork::create(req.raw_in, req.cmd_id == 203, guard.networks_created)
            else {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            };
            network.set_advertise_data(&guard.advertise_data);
            guard.networks_created = guard.networks_created.saturating_add(1);
            guard.network = Some(network);
            guard.state = LdnCommState::AccessPointCreated;
        }
        self.signal_state_change(ctx);
        IpcResponse::ok()
    }

    fn handle_set_advertise_data(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let data = req.auto_in(0);
        if data.len() > ADVERTISE_DATA_SIZE_MAX {
            return IpcResponse::err(LDN_ADVERTISE_DATA_TOO_LARGE);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if !guard.initialized {
            return IpcResponse::err(LDN_BAD_STATE);
        }
        guard.advertise_data = data.to_vec();
        if let Some(network) = &mut guard.network {
            network.set_advertise_data(data);
        }
        IpcResponse::ok()
    }

    /// `Connect`: nobody else is on the air, so a network that names its nodes does not answer.
    fn handle_connect(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.state != LdnCommState::StationOpened {
            return IpcResponse::err(LDN_BAD_STATE);
        }
        match req.auto_in(0).get(network_info::NODE_COUNT) {
            None => IpcResponse::err(LDN_BAD_INPUT),
            Some(0) => IpcResponse::err(LDN_INVALID_NODE_COUNT),
            Some(_) => IpcResponse::err(LDN_CONNECTION_FAILED),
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
            // Whatever the next state is, the network hosted until now is gone.
            guard.network = None;
            guard.state = next_state;
        }
        self.signal_state_change(ctx);
        IpcResponse::ok()
    }
}

impl ServiceHandler for UserLocalCommunicationService {
    crate::ipc::saved_service!(UserLocalCommunicationService);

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
            4 => self.with_network(LdnHostedNetwork::security_parameter),
            5 => self.with_network(|network| network.config.to_vec()),
            100 => self.handle_attach_state_change_event(ctx),
            101 => self.handle_get_network_info_latest_update(req),
            302 => self.handle_connect(req),
            102 | 103 => {
                if req.auto_out_cap(0) < LDN_NETWORK_INFO_SIZE {
                    return IpcResponse::err(LDN_BAD_INPUT);
                }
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
            104 | 106 | 207 | 208 => IpcResponse::ok(),
            206 => self.handle_set_advertise_data(req),
            200 => {
                ctx.record_stub_ok(self.interface_name(), 200);
                self.transition_state(ctx, true, None, LdnCommState::AccessPointOpened, None)
            }
            201 | 301 => self.transition_state(ctx, true, None, LdnCommState::Initialized, None),
            202 | 203 => self.handle_create_network(ctx, req),
            204 => self.transition_state(
                ctx,
                true,
                Some(LdnCommState::AccessPointCreated),
                LdnCommState::AccessPointOpened,
                None,
            ),
            304 => self.transition_state(
                ctx,
                true,
                Some(LdnCommState::StationConnected),
                LdnCommState::StationOpened,
                None,
            ),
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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(SystemLocalCommunicationService);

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
                guard.network = None;
                guard.state = LdnCommState::Initialized;
                IpcResponse::ok()
            }
            401 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.initialized = false;
                guard.network = None;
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
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct LdnMonitorService;

impl LdnMonitorService {
    /// Creates a new `IMonitorService`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for LdnMonitorService {
    crate::ipc::saved_service!(LdnMonitorService);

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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(LdnClientProcessMonitor);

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
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::wire::{BufferDescriptorC, BufferDescriptorX};
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        BUF_C0_VA, BUF_X0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session,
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
        let answer = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(LDN_NETWORK_INFO_SIZE).unwrap(),
        }];
        let scan = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ldn_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &answer, 102, &[]),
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
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    202,
                    &[0; CREATE_NETWORK_CONFIG_SIZE],
                ),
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

    /// `ldn:u` session of one application, with what each command answers.
    struct User {
        kernel: crate::svc::KernelState,
        caller: viberden_types::KernelObjectHandle,
        router: IpcRouter,
        session: viberden_types::KernelObjectHandle,
        mem: MockGuestMem,
    }

    impl User {
        fn open() -> Self {
            let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
            let mut router = IpcRouter::new().unwrap();
            router
                .registry_mut()
                .register("ldn:u", || Box::new(LdnUserServiceCreator::new()))
                .unwrap();
            let (_gh, root) = open_direct_session(&mut kernel, &mut router, "ldn:u");
            let mut mem = MockGuestMem::new();
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
            let made = send_cmif(&mut router, &mut kernel, caller, root, &mut mem, &req);
            let session = resolve_move_session(&kernel, made.move_handles[0]);
            Self {
                kernel,
                caller,
                router,
                session,
                mem,
            }
        }

        /// Sends `cmd` with `data` in a pointer buffer (none if empty) and pointer buffers to
        /// answer into, of the sizes in `room`.
        fn ask(
            &mut self,
            cmd: u32,
            raw: &[u8],
            data: &[u8],
            room: &[u16],
        ) -> (ResultCode, Vec<u8>) {
            let mut x = Vec::new();
            if !data.is_empty() {
                self.mem.write_raw(BUF_X0_VA, data);
                x.push(BufferDescriptorX {
                    address: BUF_X0_VA,
                    size: u16::try_from(data.len()).unwrap(),
                    counter: 0,
                });
            }
            let c: Vec<_> = (0_u64..)
                .zip(room)
                .map(|(i, &size)| BufferDescriptorC {
                    address: BUF_C0_VA + i * 0x800,
                    size,
                })
                .collect();
            let req = build_cmif_req(false, &[], &x, &[], &[], &c, cmd, raw);
            let answer = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            (answer.result, answer.raw_out)
        }

        fn result(&mut self, cmd: u32) -> ResultCode {
            self.ask(cmd, &[], &[], &[]).0
        }

        fn network(&mut self) -> (ResultCode, Vec<u8>) {
            let (result, _) = self.ask(1, &[], &[], &[0x480]);
            (result, self.mem.read_raw(BUF_C0_VA, LDN_NETWORK_INFO_SIZE))
        }

        fn latest(&mut self, entries: u16) -> (ResultCode, Vec<u8>) {
            let (result, _) = self.ask(101, &[], &[], &[0x480, entries * 8]);
            (result, self.mem.read_raw(BUF_C0_VA + 0x800, 8 * 8))
        }
    }

    const INTENT: [u8; 0x10] = [0, 0xD0, 0x0E, 0, 0, 0, 0, 1, 0, 0, 0x5A, 0, 0, 0, 0, 0];

    /// `CreateNetworkConfig`: retail security, four players, version 3, the given channel.
    fn create_config(channel: i16) -> Vec<u8> {
        let mut raw = vec![0_u8; CREATE_NETWORK_CONFIG_SIZE];
        raw[0] = 1;
        raw[0x44..0x49].copy_from_slice(b"Riven");
        raw[0x78..0x88].copy_from_slice(&INTENT);
        raw[0x88..0x8A].copy_from_slice(&channel.to_le_bytes());
        raw[0x8A] = 4;
        raw[0x8C] = 3;
        raw
    }

    #[test]
    fn the_created_network_is_the_one_asked_with_this_console_as_node_0() {
        let mut ldn = User::open();
        assert_eq!(ldn.result(400), ResultCode::SUCCESS);
        assert_eq!(ldn.result(200), ResultCode::SUCCESS);
        assert_eq!(
            ldn.ask(202, &create_config(0)[..0x60], &[], &[]).0,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            ldn.ask(202, &create_config(0), &[], &[]).0,
            ResultCode::SUCCESS
        );

        let (result, info) = ldn.network();
        assert_eq!(result, ResultCode::SUCCESS);
        let session = &info[0x10..0x20];
        assert_eq!(info[..0x10], INTENT);
        assert_ne!(session, [0; 0x10]);
        // SSID: its length, that many characters and the end.
        assert_eq!((info[0x26], info[0x26 + 33]), (32, 0));
        assert!(info[0x27..0x27 + 32].iter().all(u8::is_ascii_hexdigit));
        // Channel chosen by the console, link level, type LDN, retail security.
        assert_eq!(info[0x48..0x4C], [6, 0, 3, 2]);
        assert_eq!(info[0x60..0x62], [1, 0]);
        assert_eq!((info[0x66], info[0x67]), (4, 1));
        let me = &info[0x68..0xA8];
        assert_eq!(me[..4], LDN_OFFLINE_IPV4_ADDR.to_le_bytes());
        assert_eq!(me[4..10], [2, 0, 127, 0, 0, 1]);
        assert_eq!(me[4..10], info[0x20..0x26]);
        assert_eq!(me[0x0A..0x0C], [0, 1]);
        assert_eq!(&me[0x0C..0x12], b"Riven\0");
        assert_eq!(me[0x2E..0x30], [3, 0]);
        for id in 1_u8..8 {
            let node = 0x68 + usize::from(id) * 0x40;
            assert_eq!(info[node + 0x0A..node + 0x0C], [id, 0]);
        }

        let (result, parameter) = ldn.ask(4, &[], &[], &[]);
        assert_eq!(result, ResultCode::SUCCESS);
        assert_eq!(parameter[..0x20], [&info[0x50..0x60], session].concat());
        let (result, config) = ldn.ask(5, &[], &[], &[]);
        assert_eq!(result, ResultCode::SUCCESS);
        assert_eq!(config[..0x10], INTENT);
        assert_eq!(config[0x10..0x16], [6, 0, 4, 0, 3, 0]);

        // The next network is another one, on the channel asked, with the security parameter given.
        assert_eq!(ldn.result(204), ResultCode::SUCCESS);
        assert_eq!(ldn.network().0, LDN_BAD_STATE);
        let public = create_config(11);
        let given: Vec<u8> = (1..=0x20).collect();
        let private = [&public[..0x44], &given, &public[0x44..]].concat();
        assert_eq!(ldn.ask(203, &private, &[], &[]).0, ResultCode::SUCCESS);
        let (_, other) = ldn.network();
        assert_eq!(other[0x48], 11);
        assert_eq!(other[0x68 + 0x0C..0x68 + 0x11], *b"Riven");
        assert_eq!(ldn.ask(4, &[], &[], &[]).1[..0x20], given);
        assert_ne!(other[0x10..0x20], *session);
    }

    #[test]
    fn node_updates_are_told_once_and_advertise_data_is_bounded() {
        let mut ldn = User::open();
        for cmd in [400, 200] {
            assert_eq!(ldn.result(cmd), ResultCode::SUCCESS);
        }
        // Data given before the network exists goes with it.
        assert_eq!(ldn.ask(206, &[], &[9; 3], &[]).0, ResultCode::SUCCESS);
        assert_eq!(
            ldn.ask(202, &create_config(1), &[], &[]).0,
            ResultCode::SUCCESS
        );
        let advertised = |info: &[u8]| {
            let size = usize::from(u16::from_le_bytes([info[0x26A], info[0x26B]]));
            info[0x26C..0x26C + size].to_vec()
        };
        assert_eq!(advertised(&ldn.network().1), [9; 3]);

        assert_eq!(ldn.latest(9).0, LDN_INVALID_BUFFER_COUNT);
        assert_eq!(ldn.latest(0).0, LDN_BAD_INPUT);
        let mut connected = vec![0_u8; 64];
        connected[0] = 1;
        assert_eq!(ldn.latest(8), (ResultCode::SUCCESS, connected));
        assert_eq!(ldn.latest(8), (ResultCode::SUCCESS, vec![0; 64]));

        let data: Vec<u8> = (0..385_u16).map(|i| (i * 7 + 3).to_le_bytes()[0]).collect();
        assert_eq!(ldn.ask(206, &[], &data[..384], &[]).0, ResultCode::SUCCESS);
        assert_eq!(advertised(&ldn.network().1), data[..384]);
        assert_eq!(
            ldn.ask(206, &[], &data, &[]).0,
            LDN_ADVERTISE_DATA_TOO_LARGE
        );
        assert_eq!(advertised(&ldn.network().1), data[..384]);
        assert_eq!(ldn.ask(206, &[], &[], &[]).0, ResultCode::SUCCESS);
        let (_, info) = ldn.network();
        assert_eq!(advertised(&info), Vec::<u8>::new());
        assert_eq!(info[0x26C..0x26C + 384], [0; 384]);
    }

    #[test]
    fn commands_out_of_their_state_are_refused_and_a_station_finds_nobody() {
        let mut ldn = User::open();
        for cmd in [200, 300, 201, 301, 1, 204, 304, 206] {
            assert_eq!(ldn.result(cmd), LDN_BAD_STATE, "{cmd} before Initialize");
        }
        assert_eq!(ldn.result(400), ResultCode::SUCCESS);
        for cmd in [1, 4, 5, 204, 304, 302] {
            assert_eq!(ldn.result(cmd), LDN_BAD_STATE, "{cmd} once initialized");
        }
        assert_eq!(ldn.ask(202, &create_config(1), &[], &[]).0, LDN_BAD_STATE);
        assert_eq!(ldn.latest(8).0, LDN_BAD_STATE);

        assert_eq!(ldn.result(300), ResultCode::SUCCESS);
        assert_eq!(ldn.ask(202, &create_config(1), &[], &[]).0, LDN_BAD_STATE);
        let (result, found) = ldn.ask(102, &[], &[], &[0x480]);
        assert_eq!((result, &found[..2]), (ResultCode::SUCCESS, &[0, 0][..]));
        assert_eq!(ldn.ask(102, &[], &[], &[]).0, LDN_BAD_INPUT);
        assert_eq!(ldn.result(302), LDN_BAD_INPUT);
        let mut network = vec![0_u8; LDN_NETWORK_INFO_SIZE];
        assert_eq!(ldn.ask(302, &[], &network, &[]).0, LDN_INVALID_NODE_COUNT);
        network[0x67] = 1;
        assert_eq!(ldn.ask(302, &[], &network, &[]).0, LDN_CONNECTION_FAILED);
        assert_eq!(ldn.ask(0, &[], &[], &[]).1[..4], 4_u32.to_le_bytes());

        // Closing the access point ends the network with it.
        assert_eq!(ldn.result(301), ResultCode::SUCCESS);
        assert_eq!(ldn.result(200), ResultCode::SUCCESS);
        assert_eq!(
            ldn.ask(202, &create_config(1), &[], &[]).0,
            ResultCode::SUCCESS
        );
        assert_eq!(ldn.result(201), ResultCode::SUCCESS);
        assert_eq!(ldn.network().0, LDN_BAD_STATE);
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
