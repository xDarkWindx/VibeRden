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
use crate::services::vi::{DEFAULT_DISPLAY_ID, DisplayResolution, ViState};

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
    /// Whether suspending when out of focus is enabled
    /// (`ISelfController::SetOutOfFocusSuspendingEnabled`).
    pub out_of_focus_suspending_enabled: bool,
    /// Set to `true` by `IWindowController::AcquireForegroundRights`.
    pub foreground_rights_acquired: bool,
    /// Set to `true` by `IApplicationFunctions::NotifyRunning`.
    pub running_notified: bool,
    /// Pending applet messages returned by `ICommonStateGetter::ReceiveMessage`.
    pub message_queue: VecDeque<u32>,
    /// Shared per-session display state used by `ISelfController::CreateManagedDisplayLayer`.
    pub vi_state: Arc<Mutex<ViState>>,
}

impl Default for AppletState {
    fn default() -> Self {
        Self::new()
    }
}

impl AppletState {
    /// Creates a deterministic default [`AppletState`] (`Handheld`, `Normal`, `InFocus`) with a
    /// fresh [`ViState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_vi_state(Arc::new(Mutex::new(ViState::new())))
    }

    /// Creates a deterministic default [`AppletState`] sharing `vi_state` with `vi:*` services.
    #[must_use]
    pub const fn with_vi_state(vi_state: Arc<Mutex<ViState>>) -> Self {
        Self {
            aruid: DEFAULT_SESSION_ARUID,
            operation_mode: OperationMode::Handheld,
            performance_mode: AppletPerformanceMode::Normal,
            focus_state: FocusState::InFocus,
            notifications: AppletNotificationFlags {
                operation_mode_changed: false,
                performance_mode_changed: false,
            },
            focus_handling: FocusHandlingMode {
                notify: false,
                background: false,
                suspend: false,
            },
            out_of_focus_suspending_enabled: false,
            foreground_rights_acquired: false,
            running_notified: false,
            message_queue: VecDeque::new(),
            vi_state,
        }
    }

    /// Returns a cloned handle to the shared per-session [`ViState`].
    #[must_use]
    pub fn vi_state(&self) -> Arc<Mutex<ViState>> {
        Arc::clone(&self.vi_state)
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
    ServiceCmdMeta {
        cmd_id: 60,
        name: "GetDefaultDisplayResolution",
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
    ServiceCmdMeta {
        cmd_id: 16,
        name: "SetOutOfFocusSuspendingEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 40,
        name: "CreateManagedDisplayLayer",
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
            60 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let (width, height): (i32, i32) = match guard.operation_mode {
                    OperationMode::Handheld => (
                        DisplayResolution::UndockedWidth as i32,
                        DisplayResolution::UndockedHeight as i32,
                    ),
                    OperationMode::Docked => (
                        DisplayResolution::DockedWidth as i32,
                        DisplayResolution::DockedHeight as i32,
                    ),
                };
                let mut raw_out = Vec::with_capacity(8);
                raw_out.extend_from_slice(&width.to_le_bytes());
                raw_out.extend_from_slice(&height.to_le_bytes());
                IpcResponse::ok_raw(raw_out)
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
    created_layers: Vec<u64>,
}

impl SelfController {
    /// Creates an `am::ISelfController` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self {
            service,
            state,
            created_layers: Vec::new(),
        }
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
            16 => {
                let Some(&enabled) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.out_of_focus_suspending_enabled = enabled != 0;
                IpcResponse::ok()
            }
            40 => {
                let vi_state = {
                    let Ok(guard) = self.state.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    guard.vi_state()
                };
                let layer_id = {
                    let Ok(mut vi_guard) = vi_state.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    match vi_guard.create_managed_layer(DEFAULT_DISPLAY_ID, ctx.process_id()) {
                        Ok(id) => id,
                        Err(rc) => return IpcResponse::err(rc),
                    }
                };
                self.created_layers.push(layer_id);
                IpcResponse::ok_raw(layer_id.to_le_bytes().to_vec())
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
        let layers = std::mem::take(&mut self.created_layers);
        if layers.is_empty() {
            return;
        }
        let vi_state = {
            let Ok(guard) = self.state.lock() else {
                return;
            };
            guard.vi_state()
        };
        if let Ok(mut vi_guard) = vi_state.lock() {
            for layer_id in layers {
                let _ = vi_guard.destroy_managed_layer(layer_id);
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
    clippy::arithmetic_side_effects,
    reason = "applet tests exercise full libnx appletInitialize sequence, domain framing, and KEvent lifecycle"
)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
    use crate::ipc::wire::{
        BufferCFlags, CMIF_IN_MAGIC, CMIF_OUT_MAGIC, CMIF_PADDING_WORDS, CmifDomainCommand,
        CmifDomainInHeader, CmifInHeader, CommandHeader, CommandType, IPC_BUFFER_SIZE,
    };
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::kernel_objects::KObject;
    use crate::services::stubs::{ApmManager, ApmState};
    use crate::services::test_harness::{
        MockGuestMem, TLS_VA, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };
    use crate::svc::KernelState;

    struct DecodedDomainResp {
        result: ResultCode,
        raw_out: Vec<u8>,
        copy_handles: Vec<u32>,
        domain_out_ids: Vec<u32>,
    }

    fn write_word(buf: &mut [u8], word_idx: usize, val: u32) {
        let off = word_idx * 4;
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn read_word(buf: &[u8], word_idx: usize) -> u32 {
        let off = word_idx * 4;
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    }

    fn build_control_req(cmd_id: u32) -> [u8; IPC_BUFFER_SIZE] {
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let unaligned = 2usize;
        let aligned = 4usize;
        let sfci = CmifInHeader {
            magic: CMIF_IN_MAGIC,
            version: 0,
            cmd_id,
            token: 0,
        }
        .encode();
        buf[aligned * 4..aligned * 4 + 16].copy_from_slice(&sfci);
        let cur = aligned + 4;
        let data_words = u16::try_from(cur - unaligned).expect("data_words");
        let hdr = CommandHeader {
            command_type: CommandType::Control,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_word(&mut buf, 0, hdr[0]);
        write_word(&mut buf, 1, hdr[1]);
        buf
    }

    fn build_domain_req(
        send_pid: bool,
        copy_handles: &[u32],
        domain_cmd: CmifDomainCommand,
        object_id: u32,
        cmd_id: u32,
        raw_in: &[u8],
    ) -> [u8; IPC_BUFFER_SIZE] {
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let has_hd = send_pid || !copy_handles.is_empty();
        let mut w = 2usize;
        if has_hd {
            let copy_n = u32::try_from(copy_handles.len()).expect("copy_count");
            write_word(&mut buf, w, u32::from(send_pid) | (copy_n << 1));
            w += 1;
            if send_pid {
                write_word(&mut buf, w, 0);
                write_word(&mut buf, w + 1, 0);
                w += 2;
            }
            for &ch in copy_handles {
                write_word(&mut buf, w, ch);
                w += 1;
            }
        }
        let unaligned = w;
        let aligned = (unaligned + 3) & !3;
        let mut cur = aligned;
        let payload_size = if domain_cmd == CmifDomainCommand::SendMessage {
            u16::try_from(16 + raw_in.len()).expect("payload_size")
        } else {
            0
        };
        let dh = CmifDomainInHeader {
            command: domain_cmd,
            input_object_count: 0,
            data_payload_size: payload_size,
            object_id,
        }
        .encode();
        buf[cur * 4..cur * 4 + 16].copy_from_slice(&dh);
        cur += 4;
        if domain_cmd == CmifDomainCommand::SendMessage {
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
        let data_words = u16::try_from(cur - unaligned).expect("data_words");
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: has_hd,
        }
        .encode();
        write_word(&mut buf, 0, hdr[0]);
        write_word(&mut buf, 1, hdr[1]);
        buf
    }

    fn send_domain(
        router: &mut IpcRouter,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        session: KernelObjectHandle,
        mem: &mut MockGuestMem,
        frame: &[u8; IPC_BUFFER_SIZE],
    ) -> DecodedDomainResp {
        mem.write_raw(TLS_VA.get(), frame);
        let svc_rc = router.execute_sync_request(kernel, caller, TLS_VA, session, mem);
        assert_eq!(svc_rc, ResultCode::SUCCESS);
        let buf = mem.read_raw(TLS_VA.get(), IPC_BUFFER_SIZE);
        let hdr = CommandHeader::decode(read_word(&buf, 0), read_word(&buf, 1)).expect("hdr");
        let mut w = 2usize;
        let mut copy_handles = Vec::new();
        if hdr.enable_handle_descriptor {
            let hw = read_word(&buf, w);
            w += 1;
            let send_pid = (hw & 1) != 0;
            let num_copy = usize::try_from((hw >> 1) & 0xF).expect("num_copy");
            let num_move = usize::try_from((hw >> 5) & 0xF).expect("num_move");
            if send_pid {
                w += 2;
            }
            for _ in 0..num_copy {
                copy_handles.push(read_word(&buf, w));
                w += 1;
            }
            w += num_move;
        }
        let aligned = (w + 3) & !3;
        let num_dom_out = usize::try_from(read_word(&buf, aligned)).expect("num_dom_out");
        let sfco_word = aligned + 4;
        assert_eq!(read_word(&buf, sfco_word), CMIF_OUT_MAGIC);
        let result = ResultCode::from_raw(read_word(&buf, sfco_word + 2));
        let raw_start_word = sfco_word + 4;
        let pre_pad = aligned - w;
        let post_pad = CMIF_PADDING_WORDS - pre_pad;
        let raw_end_word = w + usize::from(hdr.data_words) - post_pad - num_dom_out;
        let raw_out = buf[raw_start_word * 4..raw_end_word * 4].to_vec();
        let mut domain_out_ids = Vec::with_capacity(num_dom_out);
        for i in 0..num_dom_out {
            domain_out_ids.push(read_word(&buf, raw_end_word + i));
        }
        DecodedDomainResp {
            result,
            raw_out,
            copy_handles,
            domain_out_ids,
        }
    }

    #[test]
    fn applet_oe_and_ae_full_libnx_init_and_owned_event_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(AppletState::new()));
        let oe_state = Arc::clone(&state);
        let ae_state = Arc::clone(&state);
        let apm_state = Arc::new(Mutex::new(ApmState::new()));
        router
            .registry_mut()
            .register("apm", move || {
                Box::new(ApmManager::with_state(Arc::clone(&apm_state)))
            })
            .expect("register apm");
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
        let (_gh_apm, apm_sess) = open_direct_session(&mut kernel, &mut router, "apm");
        let (_gh_oe, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let (_gh_ae, ae_sess) = open_direct_session(&mut kernel, &mut router, "appletAE");
        let mut mem = MockGuestMem::new();

        // 1. Exact literal libnx Application init: apm::OpenSession (cmd 0).
        let apm_open = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            apm_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(apm_open.result, ResultCode::SUCCESS);
        assert_eq!(apm_open.move_handles.len(), 1);

        // 2. appletOE + ConvertToDomain (Control cmd 0 -> domain object ID 1).
        let conv_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_control_req(0),
        );
        assert_eq!(conv_resp.result, ResultCode::SUCCESS);
        let oe_obj_id = u32::from_le_bytes(conv_resp.raw_out[..4].try_into().expect("u32"));
        assert_eq!(oe_obj_id, 1);

        // OpenApplicationProxy (0) requires send_pid + CurrentProcess copy handle.
        let bad_req = build_domain_req(
            false,
            &[],
            CmifDomainCommand::SendMessage,
            oe_obj_id,
            0,
            &[],
        );
        assert_eq!(
            send_domain(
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

        // 3. appletOE::OpenApplicationProxy (cmd 0) with PID + CUR_PROCESS_HANDLE.
        let open_resp = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                CmifDomainCommand::SendMessage,
                oe_obj_id,
                0,
                &[0u8; 8],
            ),
        );
        assert_eq!(open_resp.result, ResultCode::SUCCESS);
        let proxy_id = open_resp.domain_out_ids[0];

        // 4. IApplicationProxy Get* 20/11/0/1/2 in exact libnx order.
        let mut get_sub = |cmd_id: u32| -> u32 {
            let r = send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    proxy_id,
                    cmd_id,
                    &[],
                ),
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            r.domain_out_ids[0]
        };
        let af_id = get_sub(20);
        let lac_id = get_sub(11);
        let csg_id = get_sub(0);
        let sc_id = get_sub(1);
        let wc_id = get_sub(2);

        // 5. IWindowController::GetAppletResourceUserId (1) -> DEFAULT_SESSION_ARUID.
        let aruid_resp = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, wc_id, 1, &[]),
        );
        assert_eq!(aruid_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(aruid_resp.raw_out[..8].try_into().expect("u64")),
            DEFAULT_SESSION_ARUID
        );

        // 6. IApplicationProxy Get* 3/4/1000 in exact libnx order.
        let audio_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, proxy_id, 3, &[]),
        )
        .domain_out_ids[0];
        let disp_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, proxy_id, 4, &[]),
        )
        .domain_out_ids[0];
        let dbg_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                proxy_id,
                1000,
                &[],
            ),
        )
        .domain_out_ids[0];

        // 7. ISelfController cmd 91 (GetAccumulatedSuspendedTickChangedEvent: unimplemented gap,
        //    ignored by libnx on older/stubbed paths).
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 91, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // 8. ICommonStateGetter::GetEventHandle (0) -> persistent owned KEvent (signaled=false).
        let ev_req = build_domain_req(false, &[], CmifDomainCommand::SendMessage, csg_id, 0, &[]);
        let ev1 = send_domain(&mut router, &mut kernel, caller, oe_sess, &mut mem, &ev_req);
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
        let ev2 = send_domain(&mut router, &mut kernel, caller, oe_sess, &mut mem, &ev_req);
        assert_eq!(ev2.result, ResultCode::SUCCESS);
        let gh2 = ev2.copy_handles[0];
        let ev_obj2 = match kernel.handle_table().resolve(gh2).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected KEvent, got {other:?}"),
        };
        assert_eq!(ev_obj1, ev_obj2);

        // 9. ICommonStateGetter::GetCurrentFocusState (9) -> InFocus (1).
        let focus = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, csg_id, 9, &[]),
        );
        assert_eq!(focus.result, ResultCode::SUCCESS);
        assert_eq!(focus.raw_out[0], FocusState::InFocus as u8);

        // 10. IWindowController::AcquireForegroundRights (10).
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, wc_id, 10, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // 11. ISelfController::SetFocusHandlingMode (13) and SetOutOfFocusSuspendingEnabled (16).
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    sc_id,
                    13,
                    &[1, 0, 1],
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(!state.lock().expect("lock").out_of_focus_suspending_enabled);
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 16, &[]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 16, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(state.lock().expect("lock").out_of_focus_suspending_enabled);
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 16, &[0]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(!state.lock().expect("lock").out_of_focus_suspending_enabled);
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 16, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // 12. IApplicationFunctions::NotifyRunning (40) -> true (1).
        let notify_resp = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, af_id, 40, &[]),
        );
        assert_eq!(notify_resp.result, ResultCode::SUCCESS);
        assert_eq!(notify_resp.raw_out[0], 1);

        // 13. ICommonStateGetter::GetOperationMode (5) -> Handheld (0),
        //     GetPerformanceMode (6) -> Normal (0), ReceiveMessage (1) -> AM_NO_MESSAGES.
        let op = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, csg_id, 5, &[]),
        );
        assert_eq!(op.result, ResultCode::SUCCESS);
        assert_eq!(op.raw_out[0], OperationMode::Handheld as u8);
        let perf = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, csg_id, 6, &[]),
        );
        assert_eq!(perf.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(perf.raw_out[..4].try_into().expect("i32")),
            AppletPerformanceMode::Normal as i32
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, csg_id, 1, &[]),
            )
            .result,
            ResultCode::AM_NO_MESSAGES
        );

        // 14. ISelfController cmds 11 & 12 persist notification flags.
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 11, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 12, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Verify persisted state.
        {
            let guard = state.lock().expect("lock");
            assert!(guard.notifications.operation_mode_changed);
            assert!(guard.notifications.performance_mode_changed);
            assert!(guard.focus_handling.notify);
            assert!(!guard.focus_handling.background);
            assert!(guard.focus_handling.suspend);
            assert!(guard.out_of_focus_suspending_enabled);
            assert!(guard.foreground_rights_acquired);
            assert!(guard.running_notified);
        }

        // Verify empty-table sub-interfaces (11 LibraryAppletCreator, 3 Audio, 4 Display, 1000 Debug).
        for sub_id in [lac_id, audio_id, disp_id, dbg_id] {
            let call_resp = send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sub_id, 0, &[]),
            );
            assert_eq!(call_resp.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        }

        // Closing guest handle + CloseVirtualHandle on csg_id releases service ref and frees KEvent slot.
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh2 },
            None,
        );
        let close_csg = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::CloseVirtualHandle,
                csg_id,
                0,
                &[],
            ),
        );
        assert_eq!(close_csg.result, ResultCode::SUCCESS);
        assert!(kernel.objects().get(ev_obj1).is_err());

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

        // Test OpenApplicationProxyWithFlags (cmd 10): flags 0 and 2 succeed, flags 1 rejected,
        // missing handle / truncated payload rejected.
        let mut flags2_raw = [0u8; 12];
        flags2_raw[8..12].copy_from_slice(&2_u32.to_le_bytes());
        let ok_flags2 = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                CmifDomainCommand::SendMessage,
                oe_obj_id,
                10,
                &flags2_raw,
            ),
        );
        assert_eq!(ok_flags2.result, ResultCode::SUCCESS);

        let mut bad_flags_raw = [0u8; 12];
        bad_flags_raw[8..12].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(
                    true,
                    &[PSEUDO_HANDLE_CURRENT_PROCESS],
                    CmifDomainCommand::SendMessage,
                    oe_obj_id,
                    10,
                    &bad_flags_raw,
                ),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(
                    true,
                    &[],
                    CmifDomainCommand::SendMessage,
                    oe_obj_id,
                    10,
                    &flags2_raw,
                ),
            )
            .result,
            ResultCode::KERNEL_INVALID_HANDLE
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(
                    true,
                    &[PSEUDO_HANDLE_CURRENT_PROCESS],
                    CmifDomainCommand::SendMessage,
                    oe_obj_id,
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
        let docked_csg_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, proxy_id, 0, &[]),
        )
        .domain_out_ids[0];
        let op2 = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                docked_csg_id,
                5,
                &[],
            ),
        );
        assert_eq!(op2.raw_out[0], OperationMode::Docked as u8);
        let perf2 = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                docked_csg_id,
                6,
                &[],
            ),
        );
        assert_eq!(
            i32::from_le_bytes(perf2.raw_out[..4].try_into().expect("i32")),
            AppletPerformanceMode::Boost as i32
        );

        // Direct read_u32_le boundary checks.
        assert_eq!(
            read_u32_le(&0x1234_5678_u32.to_le_bytes(), 0),
            Some(0x1234_5678)
        );
        assert_eq!(read_u32_le(&[1, 2, 3], 0), None);
    }

    #[test]
    fn common_state_getter_resolution_and_self_controller_managed_layer_cross_service_vi_flow() {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::{BUF_B0_VA, resolve_move_session};
        use crate::services::vi::{
            NATIVE_WINDOW_PARCEL_SIZE, ViPermission, ViRootService, ViState,
        };

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let vi_state = Arc::new(Mutex::new(ViState::new()));
        let applet_state = Arc::new(Mutex::new(AppletState::with_vi_state(Arc::clone(
            &vi_state,
        ))));

        let oe_state = Arc::clone(&applet_state);
        router
            .registry_mut()
            .register("appletOE", move || {
                Box::new(ApplicationProxyService::with_state(Arc::clone(&oe_state)))
            })
            .expect("reg appletOE");
        let vi_s = Arc::clone(&vi_state);
        router
            .registry_mut()
            .register("vi:u", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::User,
                    Arc::clone(&vi_s),
                ))
            })
            .expect("reg vi:u");

        let mut mem = MockGuestMem::new();
        let (_gh_oe, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let open_proxy = build_cmif_req(
            true,
            &[PSEUDO_HANDLE_CURRENT_PROCESS],
            &[],
            &[],
            &[],
            &[],
            0,
            &[0u8; 8],
        );
        let r_proxy = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &open_proxy,
        );
        assert_eq!(r_proxy.result, ResultCode::SUCCESS);
        let proxy_sess = resolve_move_session(&kernel, r_proxy.move_handles[0]);

        // ICommonStateGetter::GetDefaultDisplayResolution (cmd 60): Handheld -> 1280x720
        let r_csg = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let csg_sess = resolve_move_session(&kernel, r_csg.move_handles[0]);
        let r_res_hh = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 60, &[]),
        );
        assert_eq!(r_res_hh.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(r_res_hh.raw_out[0..4].try_into().expect("w")),
            1280
        );
        assert_eq!(
            i32::from_le_bytes(r_res_hh.raw_out[4..8].try_into().expect("h")),
            720
        );

        // Switch to Docked -> 1920x1080
        applet_state.lock().expect("lock").operation_mode = OperationMode::Docked;
        let r_res_docked = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 60, &[]),
        );
        assert_eq!(r_res_docked.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(r_res_docked.raw_out[0..4].try_into().expect("w")),
            1920
        );
        assert_eq!(
            i32::from_le_bytes(r_res_docked.raw_out[4..8].try_into().expect("h")),
            1080
        );

        // ISelfController::CreateManagedDisplayLayer (cmd 40) -> creates layer in shared ViState
        let r_sc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        let sc_sess = resolve_move_session(&kernel, r_sc.move_handles[0]);
        let r_layer = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 40, &[]),
        );
        assert_eq!(r_layer.result, ResultCode::SUCCESS);
        let layer_id = u64::from_le_bytes(r_layer.raw_out[0..8].try_into().expect("layer_id"));
        assert_eq!(layer_id, 1);
        assert_eq!(
            vi_state
                .lock()
                .expect("lock")
                .layer(layer_id)
                .expect("layer")
                .owner_aruid,
            Some(0x42)
        );

        // Open the managed layer via vi:u -> IApplicationDisplayService::OpenLayer (2020)
        let (_gh_vi, vi_sess) = open_direct_session(&mut kernel, &mut router, "vi:u");
        let r_ads = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            vi_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &0_u32.to_le_bytes()),
        );
        let ads_sess = resolve_move_session(&kernel, r_ads.move_handles[0]);

        let mut open_in = [0u8; 80];
        open_in[0..7].copy_from_slice(b"Default");
        open_in[64..72].copy_from_slice(&layer_id.to_le_bytes());
        let b_nw = BufferDescriptorABW {
            size: 128,
            address: BUF_B0_VA,
            flags: 0,
        };
        let r_open = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[b_nw], &[], 2020, &open_in),
        );
        assert_eq!(r_open.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(r_open.raw_out[0..8].try_into().expect("size")),
            NATIVE_WINDOW_PARCEL_SIZE as u64
        );
        let nw = mem.read_raw(BUF_B0_VA, NATIVE_WINDOW_PARCEL_SIZE);
        assert_eq!(&nw[40..48], b"dispdrv\0");

        // Closing SelfController destroys the managed layer in ViState
        router.reclaim_session(&mut kernel, sc_sess);
        assert_eq!(vi_state.lock().expect("lock").layer_count(), 0);
        assert_eq!(vi_state.lock().expect("lock").binder_count(), 0);
    }
}
