//! Horizon OS `nfp:*` and `nfc:*` deterministic no-tag NFC/Amiibo services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/nfp/` and `nfc/`.
//! Implements:
//! - `nfp:user` ([`NfpUserManager`] -> [`NfpUser`])
//! - `nfp:sys` ([`NfpSystemManager`] -> [`NfpSystem`])
//! - `nfp:dbg` ([`NfpDebugManager`] -> [`NfpDebug`])
//! - `nfc:user` ([`NfcUserManager`] -> [`NfcUser`])
//! - `nfc:sys` ([`NfcSystemManager`] -> [`NfcSystem`])
//! - `nfc:am` ([`NfcAmManager`] -> [`NfcAm`])
//!
//! Provides a clean idle/no-tag state machine with persistent owned event handles
//! (`AttachActivateEvent`, `AttachDeactivateEvent`, `AttachAvailabilityChangeEvent`).

use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

const ERROR_MODULE_NFP: u32 = 115;
const ERROR_MODULE_NFC: u32 = 127;

const fn nfp_err(desc: u32) -> ResultCode {
    ResultCode::from_raw((desc << 9) | ERROR_MODULE_NFP)
}

const fn nfc_err(desc: u32) -> ResultCode {
    ResultCode::from_raw((desc << 9) | ERROR_MODULE_NFC)
}

/// Horizon OS `nfp` result code: device not found (`module = 115, desc = 64`).
pub const NFP_DEVICE_NOT_FOUND: ResultCode = nfp_err(64);
/// Horizon OS `nfp` result code: invalid argument (`module = 115, desc = 65`).
pub const NFP_INVALID_ARGUMENT: ResultCode = nfp_err(65);
/// Horizon OS `nfp` result code: wrong device state (`module = 115, desc = 73`).
pub const NFP_WRONG_DEVICE_STATE: ResultCode = nfp_err(73);
/// Horizon OS `nfp` result code: tag removed / no tag present (`module = 115, desc = 97`).
pub const NFP_TAG_REMOVED: ResultCode = nfp_err(97);
/// Horizon OS Switch 2 `nfp:user` `InitializeEx` (`cmd 300`) invalid ARUID error (`0x60a`).
pub const NFP_INVALID_ARUID: ResultCode = ResultCode::from_raw(0x60a);

/// Horizon OS `nfc` result code: device not found (`module = 127, desc = 64`).
pub const NFC_DEVICE_NOT_FOUND: ResultCode = nfc_err(64);
/// Horizon OS `nfc` result code: wrong device state (`module = 127, desc = 73`).
pub const NFC_WRONG_DEVICE_STATE: ResultCode = nfc_err(73);
/// Horizon OS `nfc` result code: tag removed (`module = 127, desc = 97`).
pub const NFC_TAG_REMOVED: ResultCode = nfc_err(97);

/// Default virtual NFP/NFC device handle (`Player1` controller).
pub const DEFAULT_NFP_DEVICE_HANDLE: u64 = 1;
/// Default `NpadIdType::Player1` (`0`).
pub const DEFAULT_NFP_NPAD_ID: u32 = 0;
/// Fixed Amiibo application area size (`0xD8` bytes).
pub const NFP_APPLICATION_AREA_SIZE: u32 = 0xD8;

/// Horizon OS `nn::nfc::State`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
pub enum NfcState {
    /// Service is not initialized.
    #[default]
    NonInitialized = 0,
    /// Service is initialized.
    Initialized = 1,
}

/// Horizon OS `nn::nfc::DeviceState`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
pub enum NfcDeviceState {
    /// Device is initialized and idle.
    #[default]
    Initialized = 0,
    /// Device is actively searching for a tag.
    SearchingForTag = 1,
    /// Tag found (never entered in deterministic no-tag mode).
    TagFound = 2,
    /// Tag removed.
    TagRemoved = 3,
    /// Tag mounted.
    TagMounted = 4,
    /// Device unavailable.
    Unavailable = 5,
    /// Device finalized.
    Finalized = 6,
}

/// Shared per-session NFP/NFC state.
#[derive(Debug, viberden_state::SaveState)]
pub struct NfpState {
    /// Current service initialization state.
    pub service_state: NfcState,
    /// Current virtual device state.
    pub device_state: NfcDeviceState,
    /// Whether NFC hardware is enabled in settings.
    pub nfc_enabled: bool,
    /// Number of detection starts requested.
    pub detections_started: u64,
}

impl Default for NfpState {
    fn default() -> Self {
        Self::new()
    }
}

impl NfpState {
    /// Creates a new idle/no-tag [`NfpState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            service_state: NfcState::NonInitialized,
            device_state: NfcDeviceState::Finalized,
            nfc_enabled: true,
            detections_started: 0,
        }
    }
}

/// Static command table for `nfp:user` (`IUserManager`).
pub const NFP_USER_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateUserInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nfp:sys` (`ISystemManager`).
pub const NFP_SYSTEM_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateSystemInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nfp:dbg` (`IDebugManager`).
pub const NFP_DEBUG_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateDebugInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nfc:user` (`NFC_U`).
pub const NFC_USER_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateUserNfcInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nfc:sys` (`NFC_SYS`).
pub const NFC_SYSTEM_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateSystemNfcInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nfc:am` (`NFC_AM`).
pub const NFC_AM_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateAmNfcInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `NFP:IUser` / `NFP:ISystem` / `NFP:IDebug`.
pub const NFP_INTERFACE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Finalize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "ListDevices",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "StartDetection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "StopDetection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "Mount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "Unmount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "OpenApplicationArea",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "GetApplicationArea",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "SetApplicationArea",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "Flush",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "Restore",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "CreateApplicationArea",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetTagInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "GetRegisterInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "GetCommonInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "GetModelInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "AttachActivateEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "AttachDeactivateEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 19,
        name: "GetState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "GetDeviceState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "GetNpadId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "GetApplicationAreaSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "AttachAvailabilityChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "RecreateApplicationArea",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "StartDetectionWithFilter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 300,
        name: "InitializeEx",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `NFC::IUser`.
pub const NFC_USER_INTERFACE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "InitializeOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "FinalizeOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetStateOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "IsNfcEnabledOld",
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
        name: "GetState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 403,
        name: "IsNfcEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 404,
        name: "ListDevices",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 405,
        name: "GetDeviceState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 406,
        name: "GetNpadId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 407,
        name: "AttachAvailabilityChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 408,
        name: "StartDetection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 409,
        name: "StopDetection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 410,
        name: "GetTagInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 411,
        name: "AttachActivateEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 412,
        name: "AttachDeactivateEvent",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `NFC::ISystem`.
pub const NFC_SYSTEM_INTERFACE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "InitializeOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "FinalizeOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetStateOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "IsNfcEnabledOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "SetNfcEnabledOld",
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
        name: "GetState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 403,
        name: "IsNfcEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 404,
        name: "ListDevices",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 405,
        name: "GetDeviceState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 406,
        name: "GetNpadId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 407,
        name: "AttachAvailabilityChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 408,
        name: "StartDetection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 409,
        name: "StopDetection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 410,
        name: "GetTagInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 411,
        name: "AttachActivateEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 412,
        name: "AttachDeactivateEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 500,
        name: "SetNfcEnabled",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `NFC::IAm`.
pub const NFC_AM_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Finalize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "NotifyForegroundApplet",
        status: ServiceCmdStatus::Implemented,
    },
];

#[derive(Debug, Default, viberden_state::SaveState)]
struct NfpEventSlots {
    activate: Option<KernelObjectHandle>,
    deactivate: Option<KernelObjectHandle>,
    availability: Option<KernelObjectHandle>,
}

impl NfpEventSlots {
    fn get_or_create(
        slot: &mut Option<KernelObjectHandle>,
        ctx: &mut IpcContext<'_>,
    ) -> Result<KernelObjectHandle, ResultCode> {
        if let Some(h) = *slot {
            Ok(h)
        } else {
            let h = ctx.create_owned_event(false)?;
            *slot = Some(h);
            Ok(h)
        }
    }

    fn release_all(&mut self, ctx: &mut IpcContext<'_>) {
        for slot in [
            &mut self.activate,
            &mut self.deactivate,
            &mut self.availability,
        ] {
            if let Some(h) = slot.take() {
                let _ = ctx.release_service_ref(h);
            }
        }
    }
}

fn event_response(h: KernelObjectHandle) -> IpcResponse {
    IpcResponse {
        result: ResultCode::SUCCESS,
        raw_out: Vec::new(),
        out_buffers_b: Vec::new(),
        out_buffers_c: Vec::new(),
        out_objects: vec![OutObject::CopyHandle(h)],
        always_move_handles: false,
    }
}

fn read_u64(raw: &[u8]) -> Option<u64> {
    let bytes = raw.get(..8)?;
    Some(u64::from_le_bytes([
        *bytes.first()?,
        *bytes.get(1)?,
        *bytes.get(2)?,
        *bytes.get(3)?,
        *bytes.get(4)?,
        *bytes.get(5)?,
        *bytes.get(6)?,
        *bytes.get(7)?,
    ]))
}

#[derive(Debug, Clone, Copy)]
enum NfpOp {
    Initialize,
    Finalize,
    GetState,
    IsNfcEnabled,
    SetNfcEnabled,
    ListDevices,
    StartDetection,
    StopDetection,
    GetDeviceState,
    GetNpadId,
    GetApplicationAreaSize,
    AttachActivateEvent,
    AttachDeactivateEvent,
    AttachAvailabilityChangeEvent,
    NoTagError,
    WrongStateError,
}

fn handle_list_devices(
    state: &Arc<Mutex<NfpState>>,
    req: &IpcRequest<'_>,
    is_nfc: bool,
    wrong_state: ResultCode,
) -> IpcResponse {
    let c_len = req.buffer_c_lens.first().copied().unwrap_or(0);
    let (use_buffer_c, cap_bytes) = if c_len > 0 {
        (true, c_len)
    } else {
        (false, req.buffer_b_lens.first().copied().unwrap_or(0))
    };
    let max_devs = cap_bytes.checked_div(8).unwrap_or(0).min(10);
    if max_devs == 0 {
        return IpcResponse::err(if is_nfc {
            nfc_err(65)
        } else {
            NFP_INVALID_ARGUMENT
        });
    }
    let Ok(guard) = state.lock() else {
        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
    };
    if guard.service_state != NfcState::Initialized {
        return IpcResponse::err(wrong_state);
    }
    let payload = DEFAULT_NFP_DEVICE_HANDLE.to_le_bytes().to_vec();
    let (out_buffers_b, out_buffers_c) = if use_buffer_c {
        (Vec::new(), vec![(0, payload)])
    } else {
        (vec![(0, payload)], Vec::new())
    };
    IpcResponse {
        result: ResultCode::SUCCESS,
        raw_out: 1_i32.to_le_bytes().to_vec(),
        out_buffers_b,
        out_buffers_c,
        out_objects: Vec::new(),
        always_move_handles: false,
    }
}

fn handle_detection_op(
    state: &Arc<Mutex<NfpState>>,
    req: &IpcRequest<'_>,
    start: bool,
    dev_not_found: ResultCode,
    wrong_state: ResultCode,
) -> IpcResponse {
    let Some(dev) = read_u64(req.raw_in) else {
        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
    };
    if dev != DEFAULT_NFP_DEVICE_HANDLE {
        return IpcResponse::err(dev_not_found);
    }
    let Ok(mut guard) = state.lock() else {
        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
    };
    if guard.service_state != NfcState::Initialized {
        return IpcResponse::err(wrong_state);
    }
    if start {
        guard.device_state = NfcDeviceState::SearchingForTag;
        guard.detections_started = guard.detections_started.saturating_add(1);
    } else {
        guard.device_state = NfcDeviceState::Initialized;
    }
    IpcResponse::ok()
}

fn handle_device_query(
    state: &Arc<Mutex<NfpState>>,
    req: &IpcRequest<'_>,
    op: NfpOp,
    dev_not_found: ResultCode,
) -> IpcResponse {
    let Some(dev) = read_u64(req.raw_in) else {
        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
    };
    match op {
        NfpOp::GetDeviceState => {
            let Ok(guard) = state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            let st = if dev == DEFAULT_NFP_DEVICE_HANDLE {
                guard.device_state
            } else {
                NfcDeviceState::Finalized
            };
            IpcResponse::ok_raw((st as u32).to_le_bytes().to_vec())
        }
        NfpOp::GetNpadId => {
            if dev != DEFAULT_NFP_DEVICE_HANDLE {
                return IpcResponse::err(dev_not_found);
            }
            IpcResponse::ok_raw(DEFAULT_NFP_NPAD_ID.to_le_bytes().to_vec())
        }
        NfpOp::GetApplicationAreaSize => {
            if dev != DEFAULT_NFP_DEVICE_HANDLE {
                return IpcResponse::err(dev_not_found);
            }
            IpcResponse::ok_raw(NFP_APPLICATION_AREA_SIZE.to_le_bytes().to_vec())
        }
        _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
    }
}

fn handle_common_nfp_nfc(
    state: &Arc<Mutex<NfpState>>,
    events: &mut NfpEventSlots,
    ctx: &mut IpcContext<'_>,
    req: &IpcRequest<'_>,
    is_nfc: bool,
    op: NfpOp,
) -> IpcResponse {
    let dev_not_found = if is_nfc {
        NFC_DEVICE_NOT_FOUND
    } else {
        NFP_DEVICE_NOT_FOUND
    };
    let wrong_state = if is_nfc {
        NFC_WRONG_DEVICE_STATE
    } else {
        NFP_WRONG_DEVICE_STATE
    };
    let tag_removed = if is_nfc {
        NFC_TAG_REMOVED
    } else {
        NFP_TAG_REMOVED
    };

    match op {
        NfpOp::Initialize => {
            let Ok(mut guard) = state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.service_state = NfcState::Initialized;
            guard.device_state = NfcDeviceState::Initialized;
            IpcResponse::ok()
        }
        NfpOp::Finalize => {
            let Ok(mut guard) = state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.service_state = NfcState::NonInitialized;
            guard.device_state = NfcDeviceState::Finalized;
            IpcResponse::ok()
        }
        NfpOp::GetState => {
            let Ok(guard) = state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            IpcResponse::ok_raw((guard.service_state as u32).to_le_bytes().to_vec())
        }
        NfpOp::IsNfcEnabled => {
            let Ok(guard) = state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            IpcResponse::ok_raw(vec![u8::from(guard.nfc_enabled)])
        }
        NfpOp::SetNfcEnabled => {
            let Some(&flag) = req.raw_in.first() else {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            };
            let Ok(mut guard) = state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.nfc_enabled = flag != 0;
            IpcResponse::ok()
        }
        NfpOp::ListDevices => handle_list_devices(state, req, is_nfc, wrong_state),
        NfpOp::StartDetection => handle_detection_op(state, req, true, dev_not_found, wrong_state),
        NfpOp::StopDetection => handle_detection_op(state, req, false, dev_not_found, wrong_state),
        NfpOp::GetDeviceState | NfpOp::GetNpadId | NfpOp::GetApplicationAreaSize => {
            handle_device_query(state, req, op, dev_not_found)
        }
        NfpOp::AttachActivateEvent | NfpOp::AttachDeactivateEvent => {
            let Some(dev) = read_u64(req.raw_in) else {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            };
            if dev != DEFAULT_NFP_DEVICE_HANDLE {
                return IpcResponse::err(dev_not_found);
            }
            let slot = if matches!(op, NfpOp::AttachActivateEvent) {
                &mut events.activate
            } else {
                &mut events.deactivate
            };
            match NfpEventSlots::get_or_create(slot, ctx) {
                Ok(h) => event_response(h),
                Err(rc) => IpcResponse::err(rc),
            }
        }
        NfpOp::AttachAvailabilityChangeEvent => {
            match NfpEventSlots::get_or_create(&mut events.availability, ctx) {
                Ok(h) => event_response(h),
                Err(rc) => IpcResponse::err(rc),
            }
        }
        NfpOp::NoTagError | NfpOp::WrongStateError => {
            let Some(dev) = read_u64(req.raw_in) else {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            };
            if dev != DEFAULT_NFP_DEVICE_HANDLE {
                return IpcResponse::err(dev_not_found);
            }
            if matches!(op, NfpOp::NoTagError) {
                IpcResponse::err(tag_removed)
            } else {
                IpcResponse::err(wrong_state)
            }
        }
    }
}

macro_rules! define_nfp_manager {
    ($name:ident, $svc:literal, $iface:literal, $cmds:ident, $child:ident) => {
        /// Horizon OS NFP/NFC manager root service.
        #[derive(Debug, viberden_state::SaveState)]
        pub struct $name {
            state: Arc<Mutex<NfpState>>,
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Creates a new manager with fresh [`NfpState`].
            #[must_use]
            pub fn new() -> Self {
                Self {
                    state: Arc::new(Mutex::new(NfpState::new())),
                }
            }

            /// Creates a new manager sharing `state`.
            #[must_use]
            pub const fn with_state(state: Arc<Mutex<NfpState>>) -> Self {
                Self { state }
            }
        }

        impl ServiceHandler for $name {
            crate::ipc::saved_service!($name);

            fn service_name(&self) -> &'static str {
                $svc
            }

            fn interface_name(&self) -> &'static str {
                $iface
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                $cmds
            }

            fn handle_request(
                &mut self,
                ctx: &mut IpcContext<'_>,
                req: &IpcRequest<'_>,
            ) -> IpcResponse {
                if req.cmd_id == 0 {
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: Vec::new(),
                        out_objects: vec![OutObject::Interface(Box::new($child::new(Arc::clone(
                            &self.state,
                        ))))],
                        always_move_handles: false,
                    }
                } else {
                    ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                    IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
                }
            }
        }
    };
}

macro_rules! define_nfp_interface {
    ($name:ident, $svc:literal, $iface:literal) => {
        /// Horizon OS NFP sub-interface (`NFP:IUser` / `NFP:ISystem` / `NFP:IDebug`).
        #[derive(Debug, viberden_state::SaveState)]
        pub struct $name {
            state: Arc<Mutex<NfpState>>,
            events: NfpEventSlots,
        }

        impl $name {
            /// Creates a new NFP sub-interface sharing `state`.
            #[must_use]
            pub fn new(state: Arc<Mutex<NfpState>>) -> Self {
                Self {
                    state,
                    events: NfpEventSlots::default(),
                }
            }
        }

        impl ServiceHandler for $name {
            crate::ipc::saved_service!($name);

            fn service_name(&self) -> &'static str {
                $svc
            }

            fn interface_name(&self) -> &'static str {
                $iface
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                NFP_INTERFACE_COMMANDS
            }

            fn handle_request(
                &mut self,
                ctx: &mut IpcContext<'_>,
                req: &IpcRequest<'_>,
            ) -> IpcResponse {
                if req.cmd_id == 300
                    && let Some(aruid_slice) = req.raw_in.get(8..16)
                    && let Some(aruid) = read_u64(aruid_slice)
                    && aruid != 0
                    && req.caller_pid.is_some_and(|pid| aruid != pid)
                {
                    return IpcResponse::err(NFP_INVALID_ARUID);
                }
                let op = match req.cmd_id {
                    0 | 300 => NfpOp::Initialize,
                    1 => NfpOp::Finalize,
                    2 => NfpOp::ListDevices,
                    3 | 25 => NfpOp::StartDetection,
                    4 => NfpOp::StopDetection,
                    5 | 13..=16 => NfpOp::NoTagError,
                    6..=12 | 24 => NfpOp::WrongStateError,
                    17 => NfpOp::AttachActivateEvent,
                    18 => NfpOp::AttachDeactivateEvent,
                    19 => NfpOp::GetState,
                    20 => NfpOp::GetDeviceState,
                    21 => NfpOp::GetNpadId,
                    22 => NfpOp::GetApplicationAreaSize,
                    23 => NfpOp::AttachAvailabilityChangeEvent,
                    _ => {
                        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                        return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
                    }
                };
                handle_common_nfp_nfc(&self.state, &mut self.events, ctx, req, false, op)
            }

            fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
                self.events.release_all(ctx);
            }
        }
    };
}

define_nfp_manager!(
    NfpUserManager,
    "nfp:user",
    "nfp::IUserManager",
    NFP_USER_MANAGER_COMMANDS,
    NfpUser
);
define_nfp_manager!(
    NfpSystemManager,
    "nfp:sys",
    "nfp::ISystemManager",
    NFP_SYSTEM_MANAGER_COMMANDS,
    NfpSystem
);
define_nfp_manager!(
    NfpDebugManager,
    "nfp:dbg",
    "nfp::IDebugManager",
    NFP_DEBUG_MANAGER_COMMANDS,
    NfpDebug
);

define_nfp_interface!(NfpUser, "nfp:user", "NFP:IUser");
define_nfp_interface!(NfpSystem, "nfp:sys", "NFP:ISystem");
define_nfp_interface!(NfpDebug, "nfp:dbg", "NFP:IDebug");

define_nfp_manager!(
    NfcUserManager,
    "nfc:user",
    "nfc:user",
    NFC_USER_MANAGER_COMMANDS,
    NfcUser
);
define_nfp_manager!(
    NfcSystemManager,
    "nfc:sys",
    "nfc:sys",
    NFC_SYSTEM_MANAGER_COMMANDS,
    NfcSystem
);
define_nfp_manager!(
    NfcAmManager,
    "nfc:am",
    "nfc:am",
    NFC_AM_MANAGER_COMMANDS,
    NfcAm
);

macro_rules! define_nfc_interface {
    ($name:ident, $svc:literal, $iface:literal, $cmds:ident, $allow_set_enabled:expr) => {
        /// Horizon OS NFC sub-interface (`NFC::IUser` / `NFC::ISystem`).
        #[derive(Debug, viberden_state::SaveState)]
        pub struct $name {
            state: Arc<Mutex<NfpState>>,
            events: NfpEventSlots,
        }

        impl $name {
            /// Creates a new NFC sub-interface sharing `state`.
            #[must_use]
            pub fn new(state: Arc<Mutex<NfpState>>) -> Self {
                Self {
                    state,
                    events: NfpEventSlots::default(),
                }
            }
        }

        impl ServiceHandler for $name {
            crate::ipc::saved_service!($name);

            fn service_name(&self) -> &'static str {
                $svc
            }

            fn interface_name(&self) -> &'static str {
                $iface
            }

            fn command_table(&self) -> &'static [ServiceCmdMeta] {
                $cmds
            }

            fn handle_request(
                &mut self,
                ctx: &mut IpcContext<'_>,
                req: &IpcRequest<'_>,
            ) -> IpcResponse {
                let op = match req.cmd_id {
                    0 | 400 => NfpOp::Initialize,
                    1 | 401 => NfpOp::Finalize,
                    2 | 402 => NfpOp::GetState,
                    3 | 403 => NfpOp::IsNfcEnabled,
                    100 | 500 if $allow_set_enabled => NfpOp::SetNfcEnabled,
                    404 => NfpOp::ListDevices,
                    405 => NfpOp::GetDeviceState,
                    406 => NfpOp::GetNpadId,
                    407 => NfpOp::AttachAvailabilityChangeEvent,
                    408 => NfpOp::StartDetection,
                    409 => NfpOp::StopDetection,
                    410 => NfpOp::NoTagError,
                    411 => NfpOp::AttachActivateEvent,
                    412 => NfpOp::AttachDeactivateEvent,
                    _ => {
                        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                        return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
                    }
                };
                handle_common_nfp_nfc(&self.state, &mut self.events, ctx, req, true, op)
            }

            fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
                self.events.release_all(ctx);
            }
        }
    };
}

define_nfc_interface!(
    NfcUser,
    "nfc:user",
    "NFC::IUser",
    NFC_USER_INTERFACE_COMMANDS,
    false
);
define_nfc_interface!(
    NfcSystem,
    "nfc:sys",
    "NFC::ISystem",
    NFC_SYSTEM_INTERFACE_COMMANDS,
    true
);

/// Horizon OS `NFC::IAm` sub-interface returned by `nfc:am`.
#[derive(Debug, viberden_state::SaveState)]
pub struct NfcAm {
    state: Arc<Mutex<NfpState>>,
}

impl NfcAm {
    /// Creates a new `NFC::IAm` sub-interface sharing `state`.
    #[must_use]
    pub const fn new(state: Arc<Mutex<NfpState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for NfcAm {
    crate::ipc::saved_service!(NfcAm);

    fn service_name(&self) -> &'static str {
        "nfc:am"
    }

    fn interface_name(&self) -> &'static str {
        "NFC::IAm"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NFC_AM_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.service_state = NfcState::Initialized;
                guard.device_state = NfcDeviceState::Initialized;
                IpcResponse::ok()
            }
            1 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.service_state = NfcState::NonInitialized;
                guard.device_state = NfcDeviceState::Finalized;
                IpcResponse::ok()
            }
            2 => IpcResponse::ok(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC};
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        BUF_B0_VA, BUF_C0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session,
        resolve_move_session, send_cmif,
    };

    #[test]
    fn nfp_user_state_machine_and_queries() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(NfpState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("nfp:user", move || {
                Box::new(NfpUserManager::with_state(Arc::clone(&state_ref)))
            })
            .unwrap();
        let (_gh, mgr_sess) = open_direct_session(&mut kernel, &mut router, "nfp:user");
        let mut mem = MockGuestMem::new();

        let iface_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(iface_resp.result, ResultCode::SUCCESS);
        let user_sess = resolve_move_session(&kernel, *iface_resp.move_handles.first().unwrap());

        let st0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 19, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(st0.raw_out.get(..4).unwrap().try_into().unwrap()),
            0
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
            )
            .result,
            NFP_INVALID_ARGUMENT
        );

        let b0 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        let devs = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b0, &[], 2, &[]),
        );
        assert_eq!(devs.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(devs.raw_out.get(..4).unwrap().try_into().unwrap()),
            1
        );
        assert_eq!(
            mem.read_raw(BUF_B0_VA, 8),
            DEFAULT_NFP_DEVICE_HANDLE.to_le_bytes()
        );

        let dev_bytes = DEFAULT_NFP_DEVICE_HANDLE.to_le_bytes();
        let area_sz = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 22, &dev_bytes),
        );
        assert_eq!(area_sz.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(area_sz.raw_out.get(..4).unwrap().try_into().unwrap()),
            NFP_APPLICATION_AREA_SIZE
        );

        let bad_st = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 20, &99_u64.to_le_bytes()),
        );
        assert_eq!(
            u32::from_le_bytes(bad_st.raw_out.get(..4).unwrap().try_into().unwrap()),
            NfcDeviceState::Finalized as u32
        );

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &dev_bytes),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &dev_bytes),
            )
            .result,
            NFP_TAG_REMOVED
        );
    }

    #[test]
    fn nfp_list_devices_buffer_c_and_zero_capacity() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("nfp:user", || Box::new(NfpUserManager::new()))
            .unwrap();
        let (_gh, mgr_sess) = open_direct_session(&mut kernel, &mut router, "nfp:user");
        let mut mem = MockGuestMem::new();
        let iface_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let user_sess = resolve_move_session(&kernel, *iface_resp.move_handles.first().unwrap());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        let c0 = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 16,
        }];
        let devs_c = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &c0, 2, &[]),
        );
        assert_eq!(devs_c.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(devs_c.raw_out.get(..4).unwrap().try_into().unwrap()),
            1
        );
        assert_eq!(
            mem.read_raw(BUF_C0_VA, 8),
            DEFAULT_NFP_DEVICE_HANDLE.to_le_bytes()
        );

        let b0 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        let c_zero = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 0,
        }];
        let devs_b_fallback = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b0, &c_zero, 2, &[]),
        );
        assert_eq!(devs_b_fallback.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(
                devs_b_fallback
                    .raw_out
                    .get(..4)
                    .unwrap()
                    .try_into()
                    .unwrap()
            ),
            1
        );
        assert_eq!(
            mem.read_raw(BUF_B0_VA, 8),
            DEFAULT_NFP_DEVICE_HANDLE.to_le_bytes()
        );

        let b_zero = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &b_zero, &c_zero, 2, &[]),
            )
            .result,
            NFP_INVALID_ARGUMENT
        );
    }

    #[test]
    fn nfp_user_events_and_reclaim() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("nfp:user", || Box::new(NfpUserManager::new()))
            .unwrap();
        let (_gh, mgr_sess) = open_direct_session(&mut kernel, &mut router, "nfp:user");
        let mut mem = MockGuestMem::new();
        let user_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let user_sess = resolve_move_session(&kernel, user_mh);

        let dev_bytes = DEFAULT_NFP_DEVICE_HANDLE.to_le_bytes();
        let ev_avail = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 23, &[]),
        );
        let ev_act = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 17, &dev_bytes),
        );
        let ev_deact = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 18, &dev_bytes),
        );
        assert_eq!(ev_avail.result, ResultCode::SUCCESS);
        assert_eq!(ev_act.result, ResultCode::SUCCESS);
        assert_eq!(ev_deact.result, ResultCode::SUCCESS);

        let h_avail = *ev_avail.copy_handles.first().unwrap();
        let crate::handle_table::ResolvedHandle::Object(ev_obj) =
            kernel.handle_table().resolve(h_avail).unwrap()
        else {
            panic!("expected availability event");
        };
        for h in [
            h_avail,
            *ev_act.copy_handles.first().unwrap(),
            *ev_deact.copy_handles.first().unwrap(),
        ] {
            let _ = kernel.dispatch_svc(
                caller,
                crate::svc::SvcRequest::CloseHandle { handle: h },
                None,
            );
        }
        router.reclaim_session(&mut kernel, user_sess);
        assert!(kernel.objects().get(ev_obj).is_err());
    }

    #[test]
    fn nfc_user_sys_and_am_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(NfpState::new()));
        let s_u = Arc::clone(&state);
        let s_sys = Arc::clone(&state);
        router
            .registry_mut()
            .register("nfc:user", move || {
                Box::new(NfcUserManager::with_state(Arc::clone(&s_u)))
            })
            .unwrap();
        router
            .registry_mut()
            .register("nfc:sys", move || {
                Box::new(NfcSystemManager::with_state(Arc::clone(&s_sys)))
            })
            .unwrap();
        router
            .registry_mut()
            .register("nfc:am", || Box::new(NfcAmManager::new()))
            .unwrap();
        let mut mem = MockGuestMem::new();

        let (_gh, nfc_mgr) = open_direct_session(&mut kernel, &mut router, "nfc:user");
        let nfc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            nfc_mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let nfc_sess = resolve_move_session(&kernel, *nfc_resp.move_handles.first().unwrap());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                nfc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 400, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let c0 = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 80,
        }];
        let nfc_devs = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            nfc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &c0, 404, &[]),
        );
        assert_eq!(nfc_devs.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(nfc_devs.raw_out.get(..4).unwrap().try_into().unwrap()),
            1
        );
        assert_eq!(
            mem.read_raw(BUF_C0_VA, 8),
            DEFAULT_NFP_DEVICE_HANDLE.to_le_bytes()
        );
        // SetNfcEnabled (500) is restricted to nfc:sys.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                nfc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 500, &[0]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        let (_sgh, sys_mgr) = open_direct_session(&mut kernel, &mut router, "nfc:sys");
        let sys_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let sys_sess = resolve_move_session(&kernel, *sys_resp.move_handles.first().unwrap());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 500, &[0]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let en = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            nfc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 403, &[]),
        );
        assert_eq!(en.raw_out.first().copied().unwrap(), 0);

        let (_agh, am_mgr) = open_direct_session(&mut kernel, &mut router, "nfc:am");
        let am_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            am_mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let am_sess = resolve_move_session(&kernel, *am_resp.move_handles.first().unwrap());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                am_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn nfp_initialize_ex_cmd_300_validates_aruid() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH2);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("nfp:user", || Box::new(NfpUserManager::new()))
            .unwrap();
        let (_gh, mgr_sess) = open_direct_session(&mut kernel, &mut router, "nfp:user");
        let mut mem = MockGuestMem::new();
        let user_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let user_sess = resolve_move_session(&kernel, user_resp.move_handles[0]);

        // Mismatched non-zero ARUID fails with 0x60a (NFP_INVALID_ARUID).
        let mut bad_in = [0u8; 16];
        bad_in[8..16].copy_from_slice(&0xDEAD_BEEF_u64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 300, &bad_in),
            )
            .result,
            NFP_INVALID_ARUID
        );

        // Zero ARUID succeeds and transitions state to Initialized (1).
        let ok_in = [0u8; 16];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                user_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 300, &ok_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        let st = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            user_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 19, &[]),
        );
        assert_eq!(st.raw_out.get(..4), Some(1_u32.to_le_bytes().as_slice()));
    }
}
