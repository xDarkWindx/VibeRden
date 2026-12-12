//! Horizon OS `appletOE` / `appletAE` pure Layer 1 services (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - [`ApplicationProxyService`] (`appletOE::IApplicationProxyService`):
//!   `OpenApplicationProxy` (0), `OpenApplicationProxyWithFlags` (10).
//! - [`AllSystemAppletProxiesService`] (`appletAE::IAllSystemAppletProxiesService`):
//!   `OpenSystemAppletProxy` (100), `OpenLibraryAppletProxyOld` (200),
//!   `OpenLibraryAppletProxy` (201).
//! - [`ApplicationProxy`] (`am::IApplicationProxy`) and its sub-interfaces:
//!   [`CommonStateGetter`] (`GetEventHandle` using persistent owned `KEvent` released in `on_close`),
//!   [`SelfController`], [`WindowController`], [`ApplicationFunctions`], plus valid empty-table
//!   sub-interfaces [`AudioController`], [`DisplayController`], [`LibraryAppletCreator`], and
//!   [`DebugFunctions`].

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::handle_table::ResolvedHandle;
use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Default deterministic Applet Resource User ID (`ARUID`) assigned per session.
pub const DEFAULT_SESSION_ARUID: u64 = 1;

/// Horizon OS applet operation mode (`ICommonStateGetter::GetOperationMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperationMode {
    /// Handheld mode (`0`).
    Handheld = 0,
    /// Console / Docked mode (`1`).
    Docked = 1,
}

/// Horizon OS applet performance mode (`ICommonStateGetter::GetPerformanceMode`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppletPerformanceMode {
    /// Normal mode (`0`).
    Normal = 0,
    /// Boost / Docked mode (`1`).
    Boost = 1,
}

/// Horizon OS applet focus state (`ICommonStateGetter::GetCurrentFocusState`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FocusState {
    /// Foreground / in focus (`1`).
    InFocus = 1,
    /// Out of focus (`2`).
    OutOfFocus = 2,
    /// Background (`3`).
    Background = 3,
}

/// Focus-handling booleans persisted by `ISelfController::SetFocusHandlingMode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FocusHandlingMode {
    /// Notify applet on focus change.
    pub notify: bool,
    /// Allow running in background.
    pub background: bool,
    /// Suspend when out of focus.
    pub suspend: bool,
}

/// Notification flags persisted by `ISelfController::Set*ChangedNotification`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AppletNotificationFlags {
    /// Operation-mode change notifications enabled.
    pub operation_mode_changed: bool,
    /// Performance-mode change notifications enabled.
    pub performance_mode_changed: bool,
}

/// Per-session mutable applet state shared across `appletOE`/`appletAE` sub-interfaces.
#[derive(Debug, Clone)]
pub struct AppletState {
    /// Deterministic Applet Resource User ID (`ARUID`).
    pub aruid: u64,
    /// Current operation mode (`Handheld` by default).
    pub operation_mode: OperationMode,
    /// Current performance mode (`Normal` by default).
    pub performance_mode: AppletPerformanceMode,
    /// Current focus state (`InFocus` by default).
    pub focus_state: FocusState,
    /// Notification flags persisted by `ISelfController`.
    pub notifications: AppletNotificationFlags,
    /// Focus-handling flags persisted by `ISelfController::SetFocusHandlingMode`.
    pub focus_handling: FocusHandlingMode,
    /// Set to `true` by `IWindowController::AcquireForegroundRights`.
    pub foreground_rights_acquired: bool,
    /// Set to `true` by `IApplicationFunctions::NotifyRunning`.
    pub running_notified: bool,
    /// Pending applet messages returned by `ICommonStateGetter::ReceiveMessage`.
    pub message_queue: VecDeque<u32>,
}

impl Default for AppletState {
    fn default() -> Self {
        Self::new()
    }
}

impl AppletState {
    /// Creates a deterministic default [`AppletState`] (`Handheld`, `Normal`, `InFocus`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            aruid: DEFAULT_SESSION_ARUID,
            operation_mode: OperationMode::Handheld,
            performance_mode: AppletPerformanceMode::Normal,
            focus_state: FocusState::InFocus,
            notifications: AppletNotificationFlags::default(),
            focus_handling: FocusHandlingMode::default(),
            foreground_rights_acquired: false,
            running_notified: false,
            message_queue: VecDeque::new(),
        }
    }
}

/// Static command table for `appletOE::IApplicationProxyService`.
pub const APPLET_OE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "OpenApplicationProxy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "OpenApplicationProxyWithFlags",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `appletAE::IAllSystemAppletProxiesService`.
pub const APPLET_AE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 100,
        name: "OpenSystemAppletProxy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "OpenLibraryAppletProxyOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "OpenLibraryAppletProxy",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IApplicationProxy`.
pub const APPLICATION_PROXY_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetCommonStateGetter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetSelfController",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetWindowController",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetAudioController",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetDisplayController",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetLibraryAppletCreator",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "GetApplicationFunctions",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1000,
        name: "GetDebugFunctions",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ICommonStateGetter`.
pub const COMMON_STATE_GETTER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetEventHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "ReceiveMessage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetOperationMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "GetPerformanceMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetCurrentFocusState",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ISelfController`.
pub const SELF_CONTROLLER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 11,
        name: "SetOperationModeChangedNotification",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "SetPerformanceModeChangedNotification",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "SetFocusHandlingMode",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IWindowController`.
pub const WINDOW_CONTROLLER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetAppletResourceUserId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "AcquireForegroundRights",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IApplicationFunctions`.
pub const APPLICATION_FUNCTIONS_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 40,
    name: "NotifyRunning",
    status: ServiceCmdStatus::Implemented,
}];

fn validate_process_handle(req: &IpcRequest<'_>) -> Result<(), ResultCode> {
    if req.caller_pid.is_none() {
        return Err(ResultCode::KERNEL_INVALID_ARGUMENT);
    }
    match req.copy_handles.first() {
        Some(ResolvedHandle::CurrentProcess | ResolvedHandle::Object(_)) => Ok(()),
        _ => Err(ResultCode::KERNEL_INVALID_HANDLE),
    }
}

/// Horizon OS `appletOE::IApplicationProxyService` handler.
#[derive(Debug)]
pub struct ApplicationProxyService {
    state: Arc<Mutex<AppletState>>,
}

impl Default for ApplicationProxyService {
    fn default() -> Self {
        Self::new()
    }
}

impl ApplicationProxyService {
    /// Creates an `appletOE` handler with fresh per-session [`AppletState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(AppletState::new())))
    }

    /// Creates an `appletOE` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AppletState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ApplicationProxyService {
    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "appletOE::IApplicationProxyService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APPLET_OE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if let Err(rc) = validate_process_handle(req) {
                    return IpcResponse::err(rc);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(ApplicationProxy::new(
                        "appletOE",
                        Arc::clone(&self.state),
                    )))],
                    always_move_handles: false,
                }
            }
            10 => {
                if let Err(rc) = validate_process_handle(req) {
                    return IpcResponse::err(rc);
                }
                // Raw payload: u64 reserved/pid placeholder (0..8) + u32 flags (8..12, 0 or 2).
                let Some(flags) = read_u32_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if flags != 0 && flags != 2 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(ApplicationProxy::new(
                        "appletOE",
                        Arc::clone(&self.state),
                    )))],
                    always_move_handles: false,
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `appletAE::IAllSystemAppletProxiesService` handler.
#[derive(Debug)]
pub struct AllSystemAppletProxiesService {
    state: Arc<Mutex<AppletState>>,
}

impl Default for AllSystemAppletProxiesService {
    fn default() -> Self {
        Self::new()
    }
}

impl AllSystemAppletProxiesService {
    /// Creates an `appletAE` handler with fresh per-session [`AppletState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(AppletState::new())))
    }

    /// Creates an `appletAE` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AppletState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for AllSystemAppletProxiesService {
    fn service_name(&self) -> &'static str {
        "appletAE"
    }

    fn interface_name(&self) -> &'static str {
        "appletAE::IAllSystemAppletProxiesService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APPLET_AE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            100 | 200 | 201 => {
                if let Err(rc) = validate_process_handle(req) {
                    return IpcResponse::err(rc);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(ApplicationProxy::new(
                        "appletAE",
                        Arc::clone(&self.state),
                    )))],
                    always_move_handles: false,
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `am::IApplicationProxy` sub-interface.
#[derive(Debug)]
pub struct ApplicationProxy {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
}

impl ApplicationProxy {
    /// Creates an `am::IApplicationProxy` bound to `service` and `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for ApplicationProxy {
    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IApplicationProxy"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APPLICATION_PROXY_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let child: Box<dyn ServiceHandler> = match req.cmd_id {
            0 => Box::new(CommonStateGetter::new(
                self.service,
                Arc::clone(&self.state),
            )),
            1 => Box::new(SelfController::new(self.service, Arc::clone(&self.state))),
            2 => Box::new(WindowController::new(self.service, Arc::clone(&self.state))),
            3 => Box::new(EmptyAppletSubInterface::new(
                self.service,
                "am::IAudioController",
            )),
            4 => Box::new(EmptyAppletSubInterface::new(
                self.service,
                "am::IDisplayController",
            )),
            11 => Box::new(EmptyAppletSubInterface::new(
                self.service,
                "am::ILibraryAppletCreator",
            )),
            20 => Box::new(ApplicationFunctions::new(
                self.service,
                Arc::clone(&self.state),
            )),
            1000 => Box::new(EmptyAppletSubInterface::new(
                self.service,
                "am::IDebugFunctions",
            )),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(child)],
            always_move_handles: false,
        }
    }
}

/// Horizon OS `am::ICommonStateGetter` sub-interface owning a persistent `KEvent`.
#[derive(Debug)]
pub struct CommonStateGetter {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
    event_handle: Option<KernelObjectHandle>,
}

impl CommonStateGetter {
    /// Creates an `am::ICommonStateGetter` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self {
            service,
            state,
            event_handle: None,
        }
    }

    fn handle_get_event_handle(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(existing) = self.event_handle {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.event_handle = Some(h);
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

impl ServiceHandler for CommonStateGetter {
    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::ICommonStateGetter"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        COMMON_STATE_GETTER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_get_event_handle(ctx),
            1 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.message_queue.pop_front() {
                    Some(msg) => IpcResponse::ok_raw(msg.to_le_bytes().to_vec()),
                    None => IpcResponse::err(ResultCode::AM_NO_MESSAGES),
                }
            }
            5 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![guard.operation_mode as u8])
            }
            6 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw((guard.performance_mode as i32).to_le_bytes().to_vec())
            }
            9 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![guard.focus_state as u8])
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(obj_h) = self.event_handle.take() {
            let _ = ctx.release_service_ref(obj_h);
        }
    }
}

/// Horizon OS `am::ISelfController` sub-interface.
#[derive(Debug)]
pub struct SelfController {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
}

impl SelfController {
    /// Creates an `am::ISelfController` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for SelfController {
    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::ISelfController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SELF_CONTROLLER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            11 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.notifications.operation_mode_changed = flag != 0;
                IpcResponse::ok()
            }
            12 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.notifications.performance_mode_changed = flag != 0;
                IpcResponse::ok()
            }
            13 => {
                let (Some(&notify), Some(&background), Some(&suspend)) =
                    (req.raw_in.first(), req.raw_in.get(1), req.raw_in.get(2))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.focus_handling = FocusHandlingMode {
                    notify: notify != 0,
                    background: background != 0,
                    suspend: suspend != 0,
                };
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `am::IWindowController` sub-interface.
#[derive(Debug)]
pub struct WindowController {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
}

impl WindowController {
    /// Creates an `am::IWindowController` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for WindowController {
    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IWindowController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        WINDOW_CONTROLLER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.aruid.to_le_bytes().to_vec())
            }
            10 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.foreground_rights_acquired = true;
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `am::IApplicationFunctions` sub-interface.
#[derive(Debug)]
pub struct ApplicationFunctions {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
}

impl ApplicationFunctions {
    /// Creates an `am::IApplicationFunctions` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for ApplicationFunctions {
    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IApplicationFunctions"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APPLICATION_FUNCTIONS_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 40 {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.running_notified = true;
            IpcResponse::ok_raw(vec![1])
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Valid empty-table sub-interface (`IAudioController`, `IDisplayController`,
/// `ILibraryAppletCreator`, `IDebugFunctions`) that records every request as `Unimplemented`.
#[derive(Debug)]
pub struct EmptyAppletSubInterface {
    service: &'static str,
    interface: &'static str,
}

impl EmptyAppletSubInterface {
    /// Creates a valid empty-table applet sub-interface.
    #[must_use]
    pub const fn new(service: &'static str, interface: &'static str) -> Self {
        Self { service, interface }
    }
}

impl ServiceHandler for EmptyAppletSubInterface {
    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        self.interface
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        &[]
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "applet tests exercise full libnx appletInitialize sequence and KEvent lifecycle"
)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::kernel_objects::KObject;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    #[test]
    fn applet_oe_and_ae_full_libnx_init_and_owned_event_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(AppletState::new()));
        let oe_state = Arc::clone(&state);
        let ae_state = Arc::clone(&state);
        router
            .registry_mut()
            .register("appletOE", move || {
                Box::new(ApplicationProxyService::with_state(Arc::clone(&oe_state)))
            })
            .expect("register appletOE");
        router
            .registry_mut()
            .register("appletAE", move || {
                Box::new(AllSystemAppletProxiesService::with_state(Arc::clone(
                    &ae_state,
                )))
            })
            .expect("register appletAE");
        let (_gh_oe, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let (_gh_ae, ae_sess) = open_direct_session(&mut kernel, &mut router, "appletAE");
        let mut mem = MockGuestMem::new();

        // OpenApplicationProxy (0) requires send_pid + CurrentProcess copy handle.
        let bad_req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &bad_req
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );

        let open_req = build_cmif_req(
            true,
            &[PSEUDO_HANDLE_CURRENT_PROCESS],
            &[],
            &[],
            &[],
            &[],
            0,
            &[0u8; 8],
        );
        let resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &open_req,
        );
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let proxy = resolve_move_session(&kernel, resp.move_handles[0]);

        // appletAE OpenLibraryAppletProxy (201) also returns a working IApplicationProxy.
        let ae_req = build_cmif_req(
            true,
            &[PSEUDO_HANDLE_CURRENT_PROCESS],
            &[],
            &[],
            &[],
            &[],
            201,
            &[0u8; 8],
        );
        let ae_resp = send_cmif(&mut router, &mut kernel, caller, ae_sess, &mut mem, &ae_req);
        assert_eq!(ae_resp.result, ResultCode::SUCCESS);

        // IApplicationProxy -> GetCommonStateGetter (0), GetSelfController (1),
        // GetWindowController (2), GetApplicationFunctions (20).
        let r_csg = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let csg = resolve_move_session(&kernel, r_csg.move_handles[0]);
        let r_sc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        let sc = resolve_move_session(&kernel, r_sc.move_handles[0]);
        let win_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        let wc = resolve_move_session(&kernel, win_resp.move_handles[0]);
        let r_af = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 20, &[]),
        );
        let af = resolve_move_session(&kernel, r_af.move_handles[0]);

        // ICommonStateGetter::GetEventHandle (0) -> persistent owned KEvent (signaled=false).
        let ev_req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let ev1 = send_cmif(&mut router, &mut kernel, caller, csg, &mut mem, &ev_req);
        assert_eq!(ev1.result, ResultCode::SUCCESS);
        assert_eq!(ev1.copy_handles.len(), 1);
        let gh1 = ev1.copy_handles[0];
        let ev_obj1 = match kernel.handle_table().resolve(gh1).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected KEvent, got {other:?}"),
        };
        assert!(matches!(
            kernel.objects().get(ev_obj1).expect("obj"),
            KObject::Event(ev) if !ev.signaled
        ));

        // Closing guest copy does NOT destroy KEvent; redelivery returns same object.
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh1 },
            None,
        );
        assert!(kernel.objects().get(ev_obj1).is_ok());
        let ev2 = send_cmif(&mut router, &mut kernel, caller, csg, &mut mem, &ev_req);
        assert_eq!(ev2.result, ResultCode::SUCCESS);
        let gh2 = ev2.copy_handles[0];
        let ev_obj2 = match kernel.handle_table().resolve(gh2).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected KEvent, got {other:?}"),
        };
        assert_eq!(ev_obj1, ev_obj2);

        // ReceiveMessage (1) empty -> AM_NO_MESSAGES; GetOperationMode (5) -> 0;
        // GetPerformanceMode (6) -> 0; GetCurrentFocusState (9) -> 1.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            ResultCode::AM_NO_MESSAGES
        );
        let op = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(op.raw_out[0], OperationMode::Handheld as u8);
        let perf = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[]),
        );
        assert_eq!(
            i32::from_le_bytes(perf.raw_out[..4].try_into().expect("i32")),
            AppletPerformanceMode::Normal as i32
        );
        let focus = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 9, &[]),
        );
        assert_eq!(focus.raw_out[0], FocusState::InFocus as u8);

        // ISelfController cmds 11, 12, 13 persist flags.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 12, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 13, &[1, 0, 1]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // IWindowController::GetAppletResourceUserId (1) -> 1, AcquireForegroundRights (10).
        let aruid_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            wc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(
            u64::from_le_bytes(aruid_resp.raw_out[..8].try_into().expect("u64")),
            DEFAULT_SESSION_ARUID
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                wc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // IApplicationFunctions::NotifyRunning (40) -> true (1).
        let notify_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            af,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 40, &[]),
        );
        assert_eq!(notify_resp.result, ResultCode::SUCCESS);
        assert_eq!(notify_resp.raw_out[0], 1);

        // Verify persisted state.
        {
            let guard = state.lock().expect("lock");
            assert!(guard.notifications.operation_mode_changed);
            assert!(guard.notifications.performance_mode_changed);
            assert!(guard.focus_handling.notify);
            assert!(!guard.focus_handling.background);
            assert!(guard.focus_handling.suspend);
            assert!(guard.foreground_rights_acquired);
            assert!(guard.running_notified);
        }

        // Closing guest handle + reclaiming csg releases service ref and frees KEvent slot.
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh2 },
            None,
        );
        router.reclaim_session(&mut kernel, csg);
        assert!(kernel.objects().get(ev_obj1).is_err());

        // Test OpenApplicationProxyWithFlags (cmd 10): flags 0 and 2 succeed, flags 1 rejected,
        // missing handle / truncated payload rejected.
        let mut flags2_raw = [0u8; 12];
        flags2_raw[8..12].copy_from_slice(&2_u32.to_le_bytes());
        let ok_flags2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                10,
                &flags2_raw,
            ),
        );
        assert_eq!(ok_flags2.result, ResultCode::SUCCESS);

        let mut bad_flags_raw = [0u8; 12];
        bad_flags_raw[8..12].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_cmif_req(
                    true,
                    &[PSEUDO_HANDLE_CURRENT_PROCESS],
                    &[],
                    &[],
                    &[],
                    &[],
                    10,
                    &bad_flags_raw,
                ),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 10, &flags2_raw),
            )
            .result,
            ResultCode::KERNEL_INVALID_HANDLE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_cmif_req(
                    true,
                    &[PSEUDO_HANDLE_CURRENT_PROCESS],
                    &[],
                    &[],
                    &[],
                    &[],
                    10,
                    &[],
                ),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // Verify non-default OperationMode (Docked = 1) and PerformanceMode (Boost = 1).
        {
            let mut guard = state.lock().expect("lock");
            guard.operation_mode = OperationMode::Docked;
            guard.performance_mode = AppletPerformanceMode::Boost;
        }
        let r_csg2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let csg2 = resolve_move_session(&kernel, r_csg2.move_handles[0]);
        let op2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg2,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(op2.raw_out[0], OperationMode::Docked as u8);
        let perf2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg2,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[]),
        );
        assert_eq!(
            i32::from_le_bytes(perf2.raw_out[..4].try_into().expect("i32")),
            AppletPerformanceMode::Boost as i32
        );

        // Verify empty-table sub-interfaces (3 Audio, 4 Display, 11 LibraryAppletCreator, 1000 Debug).
        for cmd_id in [3_u32, 4, 11, 1000] {
            let sub_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                proxy,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, &[]),
            );
            assert_eq!(sub_resp.result, ResultCode::SUCCESS);
            let sub_sess = resolve_move_session(&kernel, sub_resp.move_handles[0]);
            let call_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sub_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            );
            assert_eq!(call_resp.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        }

        // Direct read_u32_le boundary checks.
        assert_eq!(
            read_u32_le(&0x1234_5678_u32.to_le_bytes(), 0),
            Some(0x1234_5678)
        );
        assert_eq!(read_u32_le(&[1, 2, 3], 0), None);
    }
}
