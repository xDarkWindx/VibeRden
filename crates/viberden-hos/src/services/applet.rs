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

use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::handle_table::ResolvedHandle;
use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler, SessionStopRequest,
};
use crate::result::ResultCode;
use crate::services::acc::DEFAULT_USER_ID;
use crate::services::controller_applet;
use crate::services::graphics_supervisor::GraphicsSupervisor;
use crate::services::hid::HidSharedState;
use crate::services::nvdrv::NvDrvState;
use crate::services::program_switch::ProgramSwitch;
use crate::services::set::LANG_EN_US;
use crate::services::stubs::ApmState;
use crate::services::vi::{DEFAULT_DISPLAY_ID, DisplayResolution, ViState};
use crate::svc::KernelState;

/// Default deterministic Applet Resource User ID (`ARUID`) assigned per session.
pub const DEFAULT_SESSION_ARUID: u64 = 1;
/// Minimum allowed applet master volume (`0.0`, 0%).
pub const MIN_ALLOWED_VOLUME: f32 = 0.0;
/// Maximum allowed applet master volume (`1.0`, 100%).
pub const MAX_ALLOWED_VOLUME: f32 = 1.0;
/// Default main applet expected master volume (`0.25`, matching Horizon OS `IAudioController`).
pub const DEFAULT_MAIN_APPLET_VOLUME: f32 = 0.25;
/// Horizon OS `AppletMessage::FocusStateChanged` (`15`, `am_types.h`).
pub const APPLET_MESSAGE_FOCUS_STATE_CHANGED: u32 = 15;
/// Horizon OS `AppletId::Application` (`0x01`, `am_types.h`).
pub const APPLET_ID_APPLICATION: u32 = 0x01;
/// Horizon OS `HdcpAuthenticationState::Authenticated` (`1`).
pub const HDCP_AUTHENTICATION_STATE_AUTHENTICATED: i32 = 1;
/// Horizon OS `Set::PlatformRegion::Global` (`1`, `i32` wire value).
pub const PLATFORM_REGION_GLOBAL: i32 = 1;
/// Maximum byte capacity of a single `am::IStorage` created via `CreateStorage` (`16 MiB`).
pub const MAX_APPLET_STORAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum queued storages per applet channel (`UnpopToUserChannel`).
pub const MAX_APPLET_CHANNEL_ITEMS: usize = 64;
/// AM `ResultInvalidOffset` (`module = 128, desc = 503`).
pub const AM_INVALID_OFFSET: ResultCode = match ResultCode::from_parts(128, 503) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
/// AM `ResultInvalidStorageType` (`module = 128, desc = 511`).
pub const AM_INVALID_STORAGE_TYPE: ResultCode = match ResultCode::from_parts(128, 511) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
/// AM `ResultFatalSectionCountImbalance` (`module = 128, desc = 512`).
pub const AM_FATAL_SECTION_IMBALANCE: ResultCode = match ResultCode::from_parts(128, 512) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_STATE,
};

/// Horizon OS `AppletMessage::DetectShortPressingHomeButton` (`20`, `am_types.h`).
pub const APPLET_MESSAGE_SHORT_PRESS_HOME_BUTTON: u32 = 20;
/// Horizon OS `AppletMessage::OperationModeChanged` (`30`, `am_types.h`).
pub const APPLET_MESSAGE_OPERATION_MODE_CHANGED: u32 = 30;
/// Horizon OS `AppletMessage::PerformanceModeChanged` (`31`, `am_types.h`).
pub const APPLET_MESSAGE_PERFORMANCE_MODE_CHANGED: u32 = 31;
/// Horizon OS `AppletMessage::StartupLogoDisappeared` (`95`, `am_types.h`).
pub const APPLET_MESSAGE_STARTUP_LOGO_DISAPPEARED: u32 = 95;

/// Horizon OS library applet identifiers (`Service::AM::AppletId`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum AppletId {
    /// None (`0x00`).
    None = 0x00,
    /// Application (`0x01`).
    Application = 0x01,
    /// `OverlayDisplay` (`0x02`).
    OverlayDisplay = 0x02,
    /// `QLaunch` (`0x03`).
    QLaunch = 0x03,
    /// Starter (`0x04`).
    Starter = 0x04,
    /// Auth (`0x0A`).
    Auth = 0x0A,
    /// Cabinet (`0x0B`).
    Cabinet = 0x0B,
    /// Controller (`0x0C`).
    Controller = 0x0C,
    /// `DataErase` (`0x0D`).
    DataErase = 0x0D,
    /// Error (`0x0E`).
    Error = 0x0E,
    /// `NetConnect` (`0x0F`).
    NetConnect = 0x0F,
    /// `ProfileSelect` (`0x10`).
    ProfileSelect = 0x10,
    /// `SoftwareKeyboard` (`0x11`).
    SoftwareKeyboard = 0x11,
    /// `MiiEdit` (`0x12`).
    MiiEdit = 0x12,
    /// Web (`0x13`).
    Web = 0x13,
    /// Shop (`0x14`).
    Shop = 0x14,
    /// `PhotoViewer` (`0x15`).
    PhotoViewer = 0x15,
    /// Settings (`0x16`).
    Settings = 0x16,
    /// `OfflineWeb` (`0x17`).
    OfflineWeb = 0x17,
    /// `LoginShare` (`0x18`).
    LoginShare = 0x18,
    /// `WebAuth` (`0x19`).
    WebAuth = 0x19,
    /// `MyPage` (`0x1A`).
    MyPage = 0x1A,
    /// `ControllerNative` (`0x0100_000C`).
    ControllerNative = 0x0100_000C,
    /// `SoftwareKeyboardNative` (`0x0102_0011`).
    SoftwareKeyboardNative = 0x0102_0011,
}

impl AppletId {
    /// Decodes a raw `u32` wire applet ID into [`AppletId`] if recognized.
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0x00 => Some(Self::None),
            0x01 => Some(Self::Application),
            0x02 => Some(Self::OverlayDisplay),
            0x03 => Some(Self::QLaunch),
            0x04 => Some(Self::Starter),
            0x0A => Some(Self::Auth),
            0x0B => Some(Self::Cabinet),
            0x0C => Some(Self::Controller),
            0x0D => Some(Self::DataErase),
            0x0E => Some(Self::Error),
            0x0F => Some(Self::NetConnect),
            0x10 => Some(Self::ProfileSelect),
            0x11 => Some(Self::SoftwareKeyboard),
            0x12 => Some(Self::MiiEdit),
            0x13 => Some(Self::Web),
            0x14 => Some(Self::Shop),
            0x15 => Some(Self::PhotoViewer),
            0x16 => Some(Self::Settings),
            0x17 => Some(Self::OfflineWeb),
            0x18 => Some(Self::LoginShare),
            0x19 => Some(Self::WebAuth),
            0x1A => Some(Self::MyPage),
            0x0100_000C => Some(Self::ControllerNative),
            0x0102_0011 => Some(Self::SoftwareKeyboardNative),
            _ => None,
        }
    }

    /// Maps native applet aliases (`ControllerNative`, `SoftwareKeyboardNative`) to their base
    /// frontend [`AppletId`].
    #[must_use]
    pub const fn normalized(self) -> Self {
        match self {
            Self::ControllerNative => Self::Controller,
            Self::SoftwareKeyboardNative => Self::SoftwareKeyboard,
            other => other,
        }
    }
}

/// Horizon OS applet operation mode (`ICommonStateGetter::GetOperationMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum OperationMode {
    /// Handheld mode (`0`).
    Handheld = 0,
    /// Console / Docked mode (`1`).
    Docked = 1,
}

/// Horizon OS applet performance mode (`ICommonStateGetter::GetPerformanceMode`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum AppletPerformanceMode {
    /// Normal mode (`0`).
    Normal = 0,
    /// Boost / Docked mode (`1`).
    Boost = 1,
}

/// Horizon OS applet focus state (`ICommonStateGetter::GetCurrentFocusState`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum FocusState {
    /// Foreground / in focus (`1`).
    InFocus = 1,
    /// Out of focus (`2`).
    OutOfFocus = 2,
    /// Background (`3`).
    Background = 3,
}

/// Focus-handling booleans persisted by `ISelfController::SetFocusHandlingMode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct FocusHandlingMode {
    /// Notify applet on focus change.
    pub notify: bool,
    /// Allow running in background.
    pub background: bool,
    /// Suspend when out of focus.
    pub suspend: bool,
}

/// Notification flags persisted by `ISelfController::Set*ChangedNotification` and
/// `ISelfController::SetRestartMessageEnabled`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct AppletNotificationFlags {
    /// Operation-mode change notifications enabled.
    pub operation_mode_changed: bool,
    /// Performance-mode change notifications enabled.
    pub performance_mode_changed: bool,
    /// Restart message notifications enabled (`SetRestartMessageEnabled`).
    pub restart_message_enabled: bool,
}

/// Power and VR mode flags persisted on [`AppletState`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct AppletPowerFlags {
    /// Whether VR mode is enabled (`ICommonStateGetter::IsVrModeEnabled` / `SetVrModeEnabled`).
    pub vr_mode_enabled: bool,
    /// Whether auto-sleep is disabled (`ISelfController::SetAutoSleepDisabled`).
    pub auto_sleep_disabled: bool,
}

/// Lifecycle system-event tracking shared between `ICommonStateGetter` and `ISelfController`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
struct AppletSystemEventState {
    focus_state_changed_pending: bool,
    handle: Option<KernelObjectHandle>,
    holders: usize,
}

/// Per-session mutable applet state shared across `appletOE`/`appletAE` sub-interfaces.
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Horizon OS AppletState tracks independent boolean session flags across am sub-interfaces"
)]
#[derive(viberden_state::SaveState)]
#[state(in_place)]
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
    /// Last termination result recorded by `IApplicationFunctions::SetTerminateResult` (cmd `22`).
    pub terminate_result: u32,
    /// Pending applet messages returned by `ICommonStateGetter::ReceiveMessage`.
    pub message_queue: VecDeque<u32>,
    /// Lifecycle system-event state (`ICommonStateGetter::GetEventHandle` / `ReceiveMessage`).
    system_event: AppletSystemEventState,
    /// Whether the applet currently holds the sleep lock (`RequestToAcquireSleepLock`).
    pub sleep_lock_acquired: bool,
    /// Shared sleep-lock event state (`ICommonStateGetter::GetAcquiredSleepLockEvent`).
    sleep_lock_event: AppletSystemEventState,
    /// Shared HDCP authentication state-change event (`GetHdcpAuthenticationStateChangeEvent`).
    hdcp_state_changed_event: AppletSystemEventState,
    /// Shared `GetDefaultDisplayResolutionChangeEvent` event, signaled when the console is docked
    /// or undocked.
    resolution_change_event: AppletSystemEventState,
    /// Set when the user docked or undocked the console and the guest was not told yet. Outside the
    /// lock's data so the per-slice check costs one load.
    operation_mode_unsignaled: Arc<AtomicBool>,
    /// Whether LCD backlight-off mode is enabled (`SetLcdBacklightOffEnabled`).
    pub lcd_backlight_off_enabled: bool,
    /// Whether short-pressing the HOME button is blocked (`!SetHandlingHomeButtonShortPressedEnabled`).
    pub home_button_short_pressed_blocked: bool,
    /// Set to `true` by `SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled` (cmd `900`).
    pub request_exit_to_library_applet_at_execute_next_program_enabled: bool,
    /// Data and journal sizes the application gave each save (`ExtendSaveData`), by save type and
    /// user. Saves are folders of the host and never run out of room: the sizes are only told back.
    save_data_sizes: BTreeMap<(u8, [u8; 16]), [u64; 2]>,
    /// Whether 3D VR mode is enabled (`BeginVrMode3d` / `EndVrMode3d` / `IsVrModeEnabled3d`).
    pub vr_mode_enabled_3d: bool,
    /// Power and VR mode flags (`vr_mode_enabled`, `auto_sleep_disabled`).
    pub power_flags: AppletPowerFlags,
    /// Idle-time detection extension (`0` = Disabled, `1` = Extended, `2` = `ExtendedUnsafe`).
    pub idle_time_detection_extension: u32,
    /// Expected master volume for the main applet (`0.0..=1.0`).
    pub main_applet_volume: f32,
    /// Expected master volume for library applets (`0.0..=1.0`).
    pub library_applet_volume: f32,
    /// Transparent volume rate (`0.0..=1.0`).
    pub transparent_volume_rate: f32,
    /// Last volume transition fade duration in nanoseconds (`ChangeMainAppletMasterVolume`).
    pub volume_fade_time_ns: i64,
    /// Desired application language code returned by `IApplicationFunctions::GetDesiredLanguage`.
    pub desired_language: u64,
    /// The program of the application that runs, and the one it asks for.
    program: ProgramSwitch,
    /// LIFO user-channel storage stack (`UnpopToUserChannel` / `PopLaunchParameter` / `ClearUserChannel`).
    pub user_channel: Vec<Vec<u8>>,
    /// LIFO preselected-user launch parameter stack.
    pub preselected_user_channel: Vec<Vec<u8>>,
    /// LIFO friend-invitation storage channel.
    pub friend_invitation_channel: Vec<Vec<u8>>,
    /// LIFO notification storage channel.
    pub notification_channel: Vec<Vec<u8>>,
    /// General channel storages pushed via `ICommonStateGetter::PushToGeneralChannel`.
    pub general_channel: Vec<Vec<u8>>,
    /// Active fatal section nesting depth (`ISelfController::EnterFatalSection` / `LeaveFatalSection`).
    pub fatal_section_count: u32,
    /// Whether application exit is locked (`ISelfController::LockExit` / `UnlockExit`).
    pub exit_locked: bool,
    /// Screenshot permission (`ISelfController::SetScreenShotPermission`).
    pub screenshot_permission: u32,
    /// Album image orientation (`ISelfController::SetAlbumImageOrientation`).
    pub album_image_orientation: u32,
    /// Whether applet handles request-to-display (`ISelfController::SetHandlesRequestToDisplay`).
    pub handles_request_to_display: bool,
    /// Whether `ISelfController::ApproveToDisplay` was called.
    pub approved_to_display: bool,
    /// Media playback state (`ISelfController::SetMediaPlaybackState` / `IApplicationFunctions::SetMediaPlaybackStateForApplication`).
    pub media_playback_state: bool,
    /// Album image taken notification flag (`ISelfController::SetAlbumImageTakenNotificationEnabled`).
    pub album_image_taken_notification_enabled: bool,
    /// Record volume muted flag (`ISelfController::SetRecordVolumeMuted`).
    pub record_volume_muted: bool,
    /// Whether long-pressing HOME is blocked (`BeginBlockingHomeButton*`).
    pub home_button_long_pressed_blocked: bool,
    /// Whether HOME double-click blocking is active (`BeginBlockingHomeButton`).
    pub home_button_double_click_enabled: bool,
    /// Game play recording state (`IApplicationFunctions::SetGamePlayRecordingState`).
    pub game_play_recording_state: u32,
    /// Crash report enabled flag (`IApplicationFunctions::EnableApplicationCrashReport`).
    pub application_crash_report_enabled: bool,
    /// Whether `IApplicationFunctions::PrepareForJit` was called.
    pub jit_prepared: bool,
    /// Applet window visibility (`IWindowController::SetAppletWindowVisibility`).
    pub window_visible: bool,
    /// Applet GPU time slice in nanoseconds (`IWindowController::SetAppletGpuTimeSlice`).
    pub gpu_time_slice_ns: i64,
    /// Shared library-applet launchable event (`ISelfController::GetLibraryAppletLaunchableEvent`).
    library_applet_launchable_event: AppletSystemEventState,
    /// Shared per-session display state used by `ISelfController::CreateManagedDisplayLayer`.
    pub vi_state: Arc<Mutex<ViState>>,
    /// Shared per-session APM state updated by `ICommonStateGetter::SetCpuBoostMode`.
    pub apm_state: Arc<Mutex<ApmState>>,
    /// Shared per-session `nvdrv` state wired into Switch 2 `IGraphicsSupervisor`.
    nvdrv_state: Option<Arc<Mutex<NvDrvState>>>,
    /// Most recent error code parsed from Error Applet (`0x1000`) input storage.
    pub last_error_applet_code: Option<u32>,
    /// Whether graphics-scale-change notifications are enabled
    /// (`IGraphicsScalingParametersFunctions::SetGraphicsScaleChangedNotificationEnabled`).
    pub graphics_scale_changed_notification_enabled: bool,
    /// Whether CPU overclock is enabled (`IPerformanceFunctions::SetCpuOverclockEnabled`).
    pub cpu_overclock_enabled: bool,
    /// Whether RTC screen-sharing audio is enabled
    /// (`ISelfController::SetRtcScreenSharingAudioEnabled`).
    pub rtc_screen_sharing_audio_enabled: bool,
    /// Controllers of the session, which the controller screen connects.
    pub(super) hid_state: Option<Arc<HidSharedState>>,
}

impl Default for AppletState {
    fn default() -> Self {
        Self::new()
    }
}

impl AppletState {
    /// Creates a deterministic default [`AppletState`] (`Handheld`, `Normal`, `InFocus`) with a
    /// fresh [`ViState`] and [`ApmState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_shared(
            Arc::new(Mutex::new(ViState::new())),
            Arc::new(Mutex::new(ApmState::new())),
        )
    }

    /// Starts with the launch parameters that `switch` brings.
    pub(super) fn start_program(&mut self, switch: ProgramSwitch) {
        self.user_channel.clone_from(&switch.start.user_channel);
        self.program = switch;
    }

    /// Creates a deterministic default [`AppletState`] sharing `vi_state` with `vi:*` services.
    #[must_use]
    pub fn with_vi_state(vi_state: Arc<Mutex<ViState>>) -> Self {
        Self::with_shared(vi_state, Arc::new(Mutex::new(ApmState::new())))
    }

    /// Creates a deterministic default [`AppletState`] sharing `vi_state` and `apm_state`.
    #[must_use]
    pub fn with_shared(vi_state: Arc<Mutex<ViState>>, apm_state: Arc<Mutex<ApmState>>) -> Self {
        Self {
            aruid: DEFAULT_SESSION_ARUID,
            operation_mode: OperationMode::Handheld,
            performance_mode: AppletPerformanceMode::Normal,
            focus_state: FocusState::InFocus,
            notifications: AppletNotificationFlags {
                operation_mode_changed: false,
                performance_mode_changed: false,
                restart_message_enabled: false,
            },
            focus_handling: FocusHandlingMode {
                notify: true,
                background: false,
                suspend: false,
            },
            out_of_focus_suspending_enabled: false,
            foreground_rights_acquired: false,
            running_notified: false,
            terminate_result: 0,
            message_queue: VecDeque::new(),
            system_event: AppletSystemEventState {
                focus_state_changed_pending: true,
                handle: None,
                holders: 0,
            },
            sleep_lock_acquired: false,
            sleep_lock_event: AppletSystemEventState {
                focus_state_changed_pending: false,
                handle: None,
                holders: 0,
            },
            hdcp_state_changed_event: AppletSystemEventState {
                focus_state_changed_pending: false,
                handle: None,
                holders: 0,
            },
            resolution_change_event: AppletSystemEventState {
                focus_state_changed_pending: false,
                handle: None,
                holders: 0,
            },
            operation_mode_unsignaled: Arc::default(),
            lcd_backlight_off_enabled: false,
            home_button_short_pressed_blocked: false,
            request_exit_to_library_applet_at_execute_next_program_enabled: false,
            save_data_sizes: BTreeMap::new(),
            vr_mode_enabled_3d: false,
            power_flags: AppletPowerFlags {
                vr_mode_enabled: false,
                auto_sleep_disabled: false,
            },
            idle_time_detection_extension: 0,
            main_applet_volume: DEFAULT_MAIN_APPLET_VOLUME,
            library_applet_volume: MAX_ALLOWED_VOLUME,
            transparent_volume_rate: MIN_ALLOWED_VOLUME,
            volume_fade_time_ns: 0,
            desired_language: LANG_EN_US,
            program: ProgramSwitch::default(),
            user_channel: Vec::new(),
            preselected_user_channel: Vec::new(),
            friend_invitation_channel: Vec::new(),
            notification_channel: Vec::new(),
            general_channel: Vec::new(),
            fatal_section_count: 0,
            exit_locked: false,
            screenshot_permission: 0,
            album_image_orientation: 0,
            handles_request_to_display: false,
            approved_to_display: false,
            media_playback_state: false,
            album_image_taken_notification_enabled: false,
            record_volume_muted: false,
            home_button_long_pressed_blocked: false,
            home_button_double_click_enabled: false,
            game_play_recording_state: 0,
            application_crash_report_enabled: false,
            jit_prepared: false,
            window_visible: true,
            gpu_time_slice_ns: 0,
            library_applet_launchable_event: AppletSystemEventState {
                focus_state_changed_pending: false,
                handle: None,
                holders: 0,
            },
            vi_state,
            apm_state,
            nvdrv_state: None,
            last_error_applet_code: None,
            graphics_scale_changed_notification_enabled: false,
            cpu_overclock_enabled: false,
            rtc_screen_sharing_audio_enabled: false,
            hid_state: None,
        }
    }

    /// Creates a deterministic default [`AppletState`] sharing `vi_state`, `apm_state`, and
    /// `nvdrv_state` (required so Switch 2 `ISelfController::GetGraphicsSupervisor` shares
    /// syncpoints, `nvmap`, and GPU address spaces with `nvdrv:*`).
    #[must_use]
    pub fn with_shared_and_nvdrv(
        vi_state: Arc<Mutex<ViState>>,
        apm_state: Arc<Mutex<ApmState>>,
        nvdrv_state: Arc<Mutex<NvDrvState>>,
    ) -> Self {
        let mut state = Self::with_shared(vi_state, apm_state);
        state.nvdrv_state = Some(nvdrv_state);
        state
    }

    /// Binds a shared [`NvDrvState`] to this [`AppletState`] for Switch 2 `IGraphicsSupervisor`.
    pub fn set_nvdrv_state(&mut self, nvdrv_state: Arc<Mutex<NvDrvState>>) {
        self.nvdrv_state = Some(nvdrv_state);
    }

    /// Returns a cloned handle to the shared [`NvDrvState`], lazily creating one if unbound.
    #[must_use]
    pub fn nvdrv_state(&mut self) -> Arc<Mutex<NvDrvState>> {
        Arc::clone(
            self.nvdrv_state
                .get_or_insert_with(|| Arc::new(Mutex::new(NvDrvState::new()))),
        )
    }

    /// Updates the applet operation mode and aligns [`AppletPerformanceMode`]
    /// (`Docked` -> `Boost`, `Handheld` -> `Normal`).
    pub const fn set_operation_mode(&mut self, mode: OperationMode) {
        self.operation_mode = mode;
        self.performance_mode = match mode {
            OperationMode::Docked => AppletPerformanceMode::Boost,
            OperationMode::Handheld => AppletPerformanceMode::Normal,
        };
    }

    /// Docks or undocks the console under a running game: queues the messages the guest enabled and
    /// leaves the events to [`Self::signal_operation_mode_change`].
    ///
    /// Returns `false` when the console already was in `mode`.
    pub fn change_operation_mode(&mut self, mode: OperationMode) -> bool {
        if self.operation_mode == mode {
            return false;
        }
        self.set_operation_mode(mode);
        for (enabled, message) in [
            (
                self.notifications.operation_mode_changed,
                APPLET_MESSAGE_OPERATION_MODE_CHANGED,
            ),
            (
                self.notifications.performance_mode_changed,
                APPLET_MESSAGE_PERFORMANCE_MODE_CHANGED,
            ),
        ] {
            // The guest reads the mode itself after the message, so one pending copy is enough.
            if enabled && !self.message_queue.contains(&message) {
                self.message_queue.push_back(message);
            }
        }
        self.operation_mode_unsignaled
            .store(true, Ordering::Release);
        true
    }

    /// Returns the flag raised by [`Self::change_operation_mode`].
    #[must_use]
    pub(crate) fn operation_mode_unsignaled(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.operation_mode_unsignaled)
    }

    /// Signals the guest events of a pending [`Self::change_operation_mode`].
    pub(crate) fn signal_operation_mode_change(&self, kernel: &mut KernelState) {
        if !self.operation_mode_unsignaled.swap(false, Ordering::AcqRel) {
            return;
        }
        let message = self
            .system_event
            .handle
            .filter(|_| self.should_signal_system_event());
        for event in [message, self.resolution_change_event.handle]
            .into_iter()
            .flatten()
        {
            let _ = kernel.signal_event_object(event);
        }
    }

    /// Returns `true` when the applet system event should be signaled
    /// (`LifecycleManager::ShouldSignalSystemEvent`).
    #[must_use]
    pub fn should_signal_system_event(&self) -> bool {
        !self.message_queue.is_empty()
            || (self.focus_handling.notify && self.system_event.focus_state_changed_pending)
    }

    fn sync_system_event(&self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.system_event.handle {
            if self.should_signal_system_event() {
                let _ = ctx.signal_event(ev);
            } else {
                let _ = ctx.clear_event(ev);
            }
        }
    }

    /// Returns a cloned handle to the shared per-session [`ViState`].
    #[must_use]
    pub fn vi_state(&self) -> Arc<Mutex<ViState>> {
        Arc::clone(&self.vi_state)
    }

    /// Returns a cloned handle to the shared per-session [`ApmState`].
    #[must_use]
    pub fn apm_state(&self) -> Arc<Mutex<ApmState>> {
        Arc::clone(&self.apm_state)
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
        cmd_id: 10,
        name: "GetProcessWindingController",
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
        cmd_id: 40,
        name: "GetPerformanceFunctions",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "GetGraphicsScalingParametersFunctions",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1000,
        name: "GetDebugFunctions",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IProcessWindingController`.
pub const PROCESS_WINDING_CONTROLLER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetLaunchReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "OpenCallingLibraryApplet",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "CancelWindingReservation",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IPerformanceFunctions`.
pub const PERFORMANCE_FUNCTIONS_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "IsCpuOverclockEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetCpuOverclockEnabled",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IGraphicsScalingParametersFunctions`.
pub const GRAPHICS_SCALING_PARAMETERS_FUNCTIONS_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetGraphicsScalingParameters",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1000,
        name: "SetSupportingGraphicsScalingParametersForDebug",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1010,
        name: "SetGpuQuotaForDebug",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1020,
        name: "ClearGpuQuotaForDebug",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1030,
        name: "SetScreenRatioForDebug",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1040,
        name: "ClearScreenRatioForDebug",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1050,
        name: "SetGraphicsScaleChangedNotificationEnabled",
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
        cmd_id: 8,
        name: "GetBootMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetCurrentFocusState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "RequestToAcquireSleepLock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "ReleaseSleepLock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "ReleaseSleepLockTransiently",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetAcquiredSleepLockEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "PushToGeneralChannel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 30,
        name: "GetHomeButtonReaderLockAccessor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "GetReaderLockAccessorEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 32,
        name: "GetWriterLockAccessorEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "IsVrModeEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "SetVrModeEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 52,
        name: "SetLcdBacklighOffEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 53,
        name: "BeginVrModeEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 54,
        name: "EndVrModeEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 55,
        name: "IsInControllerFirmwareUpdateSection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "GetDefaultDisplayResolution",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 61,
        name: "GetDefaultDisplayResolutionChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 62,
        name: "GetHdcpAuthenticationState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 63,
        name: "GetHdcpAuthenticationStateChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 66,
        name: "SetCpuBoostMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 68,
        name: "GetBuiltInDisplayType",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 80,
        name: "PerformSystemButtonPressingIfInFocus",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "SetHandlingHomeButtonShortPressedEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 120,
        name: "GetAppletLaunchedHistory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 130,
        name: "EnableStartupLogoDisappearedMessage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "GetOperationModeSystemInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 300,
        name: "GetSettingsPlatformRegion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 900,
        name: "SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1000,
        name: "BeginVrMode3d",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1001,
        name: "EndVrMode3d",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1002,
        name: "IsVrModeEnabled3d",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ILockAccessor`.
pub const LOCK_ACCESSOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "TryLock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Unlock",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "IsLocked",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IAudioController`.
pub const AUDIO_CONTROLLER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "SetExpectedMasterVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetMainAppletExpectedMasterVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetLibraryAppletExpectedMasterVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "ChangeMainAppletMasterVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "SetTransparentVolumeRate",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ISelfController`.
pub const SELF_CONTROLLER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Exit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "LockExit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "UnlockExit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "EnterFatalSection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "LeaveFatalSection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetLibraryAppletLaunchableEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "SetScreenShotPermission",
        status: ServiceCmdStatus::Implemented,
    },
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
        cmd_id: 14,
        name: "SetRestartMessageEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "SetScreenShotAppletIdentityInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "SetOutOfFocusSuspendingEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 19,
        name: "SetAlbumImageOrientation",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 40,
        name: "CreateManagedDisplayLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 44,
        name: "CreateManagedDisplaySeparableLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "SetHandlesRequestToDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "ApproveToDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "OverrideAutoSleepTimeAndDimmingTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 61,
        name: "SetMediaPlaybackState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 62,
        name: "SetIdleTimeDetectionExtension",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 63,
        name: "GetIdleTimeDetectionExtension",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 65,
        name: "ReportUserIsActive",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 67,
        name: "IsIlluminanceAvailable",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 68,
        name: "SetAutoSleepDisabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 69,
        name: "IsAutoSleepDisabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 72,
        name: "SetInputDetectionPolicy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 90,
        name: "GetAccumulatedSuspendedTickValue",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 91,
        name: "GetAccumulatedSuspendedTickChangedEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "SetAlbumImageTakenNotificationEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 120,
        name: "SaveCurrentScreenshot",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 130,
        name: "SetRecordVolumeMuted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 230,
        name: "Unknown230",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 240,
        name: "Unknown240",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2000,
        name: "GetGraphicsSupervisor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2400,
        name: "SetRtcScreenSharingAudioEnabled",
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
    ServiceCmdMeta {
        cmd_id: 11,
        name: "ReleaseForegroundRights",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "RejectToChangeIntoBackground",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "SetAppletWindowVisibility",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "SetAppletGpuTimeSlice",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IDisplayController`.
pub const DISPLAY_CONTROLLER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 8,
        name: "TakeScreenShotOfOwnLayer",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "ClearCaptureBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "AcquireLastApplicationCaptureSharedBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "ReleaseLastApplicationCaptureSharedBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "AcquireLastForegroundCaptureSharedBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "ReleaseLastForegroundCaptureSharedBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 26,
        name: "AcquireCallerAppletCaptureSharedBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 27,
        name: "ReleaseCallerAppletCaptureSharedBuffer",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IApplicationFunctions`.
pub const APPLICATION_FUNCTIONS_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "PopLaunchParameter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "EnsureSaveData",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "GetDesiredLanguage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "SetTerminateResult",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "GetDisplayVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "ExtendSaveData",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 26,
        name: "GetSaveDataSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 27,
        name: "CreateCacheStorage",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 28,
        name: "GetSaveDataSizeMax",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 29,
        name: "GetCacheStorageMax",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 30,
        name: "BeginBlockingHomeButtonShortAndLongPressed",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "EndBlockingHomeButtonShortAndLongPressed",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 32,
        name: "BeginBlockingHomeButton",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 33,
        name: "EndBlockingHomeButton",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 40,
        name: "NotifyRunning",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "GetPseudoDeviceId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "SetMediaPlaybackStateForApplication",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 65,
        name: "IsGamePlayRecordingSupported",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 66,
        name: "InitializeGamePlayRecording",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 67,
        name: "SetGamePlayRecordingState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 90,
        name: "EnableApplicationCrashReport",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "InitializeApplicationCopyrightFrameBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "SetApplicationCopyrightImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "SetApplicationCopyrightVisibility",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 110,
        name: "QueryApplicationPlayStatistics",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 111,
        name: "QueryApplicationPlayStatisticsByUid",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 120,
        name: "ExecuteProgram",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 121,
        name: "ClearUserChannel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 122,
        name: "UnpopToUserChannel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 123,
        name: "GetPreviousProgramIndex",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 130,
        name: "GetGpuErrorDetectedSystemEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 140,
        name: "GetFriendInvitationStorageChannelEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 141,
        name: "TryPopFromFriendInvitationStorageChannel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 150,
        name: "GetNotificationStorageChannelEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 151,
        name: "TryPopFromNotificationStorageChannel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 160,
        name: "GetHealthWarningDisappearedSystemEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 210,
        name: "GetUnknownEvent210",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 320,
        name: "GetScreenShotAndContinuousRecordingInitiallyEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 321,
        name: "Unknown321",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 330,
        name: "Unknown330",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1001,
        name: "PrepareForJit",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ILibraryAppletCreator`.
pub const LIBRARY_APPLET_CREATOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateLibraryApplet",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "CreateLibraryAppletEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "CreateStorage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "CreateTransferMemoryStorage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "CreateHandleStorage",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ILibraryAppletAccessor`.
pub const LIBRARY_APPLET_ACCESSOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetAppletStateChangedEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "IsCompleted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "Start",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "RequestExit",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "Terminate",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 30,
        name: "GetResult",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "SetOutOfFocusApplicationSuspendingEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "PresetLibraryAppletGpuTimeSliceZero",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 90,
        name: "Unknown90",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "PushInData",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "PopOutData",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "PushInteractiveInData",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 104,
        name: "PopInteractiveOutData",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 105,
        name: "GetPopOutDataEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 106,
        name: "GetPopInteractiveOutDataEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 110,
        name: "NeedsToExitProcess",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 120,
        name: "GetLibraryAppletInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 150,
        name: "RequestForAppletToGetForeground",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 160,
        name: "GetIndirectLayerConsumerHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 170,
        name: "Unknown170",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IStorage`.
pub const STORAGE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Open",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "OpenTransferStorage",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ITransferStorageAccessor`.
pub const TRANSFER_STORAGE_ACCESSOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetHandle",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IStorageAccessor`.
pub const STORAGE_ACCESSOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "Write",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
];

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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(ApplicationProxyService);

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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(AllSystemAppletProxiesService);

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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(ApplicationProxy);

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
            3 => Box::new(AudioController::new(self.service, Arc::clone(&self.state))),
            4 => Box::new(DisplayController::new(
                self.service,
                Arc::clone(&self.state),
            )),
            10 => Box::new(ProcessWindingController::new(self.service)),
            11 => Box::new(LibraryAppletCreator::with_state(
                self.service,
                Arc::clone(&self.state),
            )),
            20 => Box::new(ApplicationFunctions::new(
                self.service,
                Arc::clone(&self.state),
            )),
            40 => Box::new(PerformanceFunctions::new(
                self.service,
                Arc::clone(&self.state),
            )),
            60 => Box::new(GraphicsScalingParametersFunctions::new(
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

/// Horizon OS `am::ICommonStateGetter` sub-interface owning persistent `KEvent`s.
#[derive(Debug, viberden_state::SaveState)]
pub struct CommonStateGetter {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
    event_handle: Option<KernelObjectHandle>,
    sleep_lock_event: Option<KernelObjectHandle>,
    hdcp_state_changed_event: Option<KernelObjectHandle>,
    resolution_change_event: Option<KernelObjectHandle>,
}

impl CommonStateGetter {
    /// Creates an `am::ICommonStateGetter` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self {
            service,
            state,
            event_handle: None,
            sleep_lock_event: None,
            hdcp_state_changed_event: None,
            resolution_change_event: None,
        }
    }

    fn acquire_shared_event(
        state: &Arc<Mutex<AppletState>>,
        slot: &mut Option<KernelObjectHandle>,
        ctx: &mut IpcContext<'_>,
        select: fn(&mut AppletState) -> (&mut AppletSystemEventState, bool),
    ) -> IpcResponse {
        let obj_h = {
            let Ok(mut guard) = state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            if let Some(existing) = *slot {
                existing
            } else {
                let (ev_state, initial_signal) = select(&mut guard);
                if let Some(shared) = ev_state.handle {
                    ev_state.holders = ev_state.holders.saturating_add(1);
                    *slot = Some(shared);
                    shared
                } else {
                    match ctx.create_owned_event(initial_signal) {
                        Ok(h) => {
                            ev_state.handle = Some(h);
                            ev_state.holders = ev_state.holders.saturating_add(1);
                            *slot = Some(h);
                            h
                        }
                        Err(rc) => return IpcResponse::err(rc),
                    }
                }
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

    fn release_shared_event(
        state: &Arc<Mutex<AppletState>>,
        slot: &mut Option<KernelObjectHandle>,
        ctx: &mut IpcContext<'_>,
        select: fn(&mut AppletState) -> &mut AppletSystemEventState,
    ) {
        if let Some(obj_h) = slot.take() {
            let release = if let Ok(mut guard) = state.lock() {
                let ev_state = select(&mut guard);
                ev_state.holders = ev_state.holders.saturating_sub(1);
                if ev_state.holders == 0 {
                    ev_state.handle = None;
                    true
                } else {
                    false
                }
            } else {
                true
            };
            if release {
                let _ = ctx.release_service_ref(obj_h);
            }
        }
    }

    fn handle_sleep_lock_update(&self, ctx: &mut IpcContext<'_>, acquire: bool) -> IpcResponse {
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.sleep_lock_acquired = acquire;
        if let Some(ev) = guard.sleep_lock_event.handle {
            if acquire {
                let _ = ctx.signal_event(ev);
            } else {
                let _ = ctx.clear_event(ev);
            }
        }
        IpcResponse::ok()
    }

    fn handle_applet_launched_history(req: &IpcRequest<'_>) -> IpcResponse {
        let out_cap = req.buffer_b_lens.first().copied().unwrap_or(0);
        if out_cap >= 4 {
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: 1_i32.to_le_bytes().to_vec(),
                out_buffers_b: vec![(0, APPLET_ID_APPLICATION.to_le_bytes().to_vec())],
                out_buffers_c: Vec::new(),
                out_objects: Vec::new(),
                always_move_handles: false,
            }
        } else {
            IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec())
        }
    }

    fn handle_bool_state_cmd(
        &self,
        req: &IpcRequest<'_>,
        apply: fn(&mut AppletState, bool),
    ) -> IpcResponse {
        let Some(&flag) = req.raw_in.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        apply(&mut guard, flag != 0);
        IpcResponse::ok()
    }

    fn handle_unit_state_cmd(&self, apply: fn(&mut AppletState)) -> IpcResponse {
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        apply(&mut guard);
        IpcResponse::ok()
    }

    fn handle_default_display_resolution(&self) -> IpcResponse {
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

    fn handle_set_cpu_boost_mode(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(mode) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let apm_state = {
            let Ok(guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.apm_state()
        };
        let Ok(mut apm_guard) = apm_state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match apm_guard.set_cpu_boost_mode(mode) {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn get_or_create_event(
        slot: &mut Option<KernelObjectHandle>,
        ctx: &mut IpcContext<'_>,
    ) -> IpcResponse {
        let obj_h = if let Some(existing) = *slot {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    *slot = Some(h);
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

    fn make_lock_accessor(&self) -> IpcResponse {
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(LockAccessor::new(
                self.service,
            )))],
            always_move_handles: false,
        }
    }
    fn handle_misc_state_cmd(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        match req.cmd_id {
            50 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.power_flags.vr_mode_enabled)])
            }
            51 => self.handle_bool_state_cmd(req, |s, en| s.power_flags.vr_mode_enabled = en),
            52 => self.handle_bool_state_cmd(req, |s, en| s.lcd_backlight_off_enabled = en),
            53 => self.handle_unit_state_cmd(|s| s.power_flags.vr_mode_enabled = true),
            54 => self.handle_unit_state_cmd(|s| s.power_flags.vr_mode_enabled = false),
            60 => self.handle_default_display_resolution(),
            61 => Self::acquire_shared_event(
                &self.state,
                &mut self.resolution_change_event,
                ctx,
                |s| (&mut s.resolution_change_event, false),
            ),
            62 => IpcResponse::ok_raw(
                HDCP_AUTHENTICATION_STATE_AUTHENTICATED
                    .to_le_bytes()
                    .to_vec(),
            ),
            63 => Self::acquire_shared_event(
                &self.state,
                &mut self.hdcp_state_changed_event,
                ctx,
                |s| (&mut s.hdcp_state_changed_event, false),
            ),
            66 => self.handle_set_cpu_boost_mode(req),
            68 => IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec()),
            80 => {
                let Some(button_type) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if button_type == 1 && !guard.home_button_short_pressed_blocked {
                    if guard.message_queue.len() >= MAX_APPLET_CHANNEL_ITEMS {
                        return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                    }
                    guard
                        .message_queue
                        .push_back(APPLET_MESSAGE_SHORT_PRESS_HOME_BUTTON);
                    guard.sync_system_event(ctx);
                }
                IpcResponse::ok()
            }
            100 => {
                self.handle_bool_state_cmd(req, |s, en| s.home_button_short_pressed_blocked = !en)
            }
            120 => Self::handle_applet_launched_history(req),
            130 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.message_queue.len() >= MAX_APPLET_CHANNEL_ITEMS {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
                guard
                    .message_queue
                    .push_back(APPLET_MESSAGE_STARTUP_LOGO_DISAPPEARED);
                guard.sync_system_event(ctx);
                IpcResponse::ok()
            }
            200 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            300 => IpcResponse::ok_raw(PLATFORM_REGION_GLOBAL.to_le_bytes().to_vec()),
            900 => self.handle_unit_state_cmd(|s| {
                s.request_exit_to_library_applet_at_execute_next_program_enabled = true;
            }),
            1000 => self.handle_unit_state_cmd(|s| s.vr_mode_enabled_3d = true),
            1001 => self.handle_unit_state_cmd(|s| s.vr_mode_enabled_3d = false),
            1002 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.vr_mode_enabled_3d)])
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

impl ServiceHandler for CommonStateGetter {
    crate::ipc::saved_service!(CommonStateGetter);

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
            0 => Self::acquire_shared_event(&self.state, &mut self.event_handle, ctx, |s| {
                let initial = s.should_signal_system_event();
                (&mut s.system_event, initial)
            }),
            1 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let popped = if guard.focus_handling.notify
                    && guard.system_event.focus_state_changed_pending
                {
                    guard.system_event.focus_state_changed_pending = false;
                    Some(APPLET_MESSAGE_FOCUS_STATE_CHANGED)
                } else {
                    guard.message_queue.pop_front()
                };
                guard.sync_system_event(ctx);
                match popped {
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
            8 | 55 => IpcResponse::ok_raw(vec![0]),
            9 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![guard.focus_state as u8])
            }
            10 => self.handle_sleep_lock_update(ctx, true),
            11 | 12 => self.handle_sleep_lock_update(ctx, false),
            13 => Self::acquire_shared_event(&self.state, &mut self.sleep_lock_event, ctx, |s| {
                let initial = s.sleep_lock_acquired;
                (&mut s.sleep_lock_event, initial)
            }),
            20 => {
                let Some(storage) = ctx
                    .resolve_input_object_any(req, 0)
                    .and_then(|any| any.downcast_ref::<AppletStorage>())
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_OBJECT);
                };
                let Ok(data) = storage.snapshot_bytes() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.general_channel.len() >= MAX_APPLET_CHANNEL_ITEMS {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
                guard.general_channel.push(data);
                IpcResponse::ok()
            }
            30 => self.make_lock_accessor(),
            31 | 32 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.make_lock_accessor()
            }
            50..=1002 => self.handle_misc_state_cmd(ctx, req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        Self::release_shared_event(&self.state, &mut self.event_handle, ctx, |s| {
            &mut s.system_event
        });
        Self::release_shared_event(&self.state, &mut self.sleep_lock_event, ctx, |s| {
            &mut s.sleep_lock_event
        });
        Self::release_shared_event(&self.state, &mut self.hdcp_state_changed_event, ctx, |s| {
            &mut s.hdcp_state_changed_event
        });
        Self::release_shared_event(&self.state, &mut self.resolution_change_event, ctx, |s| {
            &mut s.resolution_change_event
        });
    }
}

/// Horizon OS `am::ILockAccessor` sub-interface.
///
/// The owned `KEvent` is signaled when it is created and by `Unlock`. Nothing here clears it: the
/// guest looks at it right after `TryLock`, and gives up on a lock it just took if it is cleared.
#[derive(Debug, viberden_state::SaveState)]
pub struct LockAccessor {
    service: &'static str,
    locked: bool,
    event_handle: Option<KernelObjectHandle>,
}

impl LockAccessor {
    /// Creates an unlocked `am::ILockAccessor`.
    #[must_use]
    pub const fn new(service: &'static str) -> Self {
        Self {
            service,
            locked: false,
            event_handle: None,
        }
    }

    fn ensure_event(&mut self, ctx: &mut IpcContext<'_>) -> Result<KernelObjectHandle, ResultCode> {
        if let Some(existing) = self.event_handle {
            return Ok(existing);
        }
        let h = ctx.create_owned_event(true)?;
        self.event_handle = Some(h);
        Ok(h)
    }
}

impl ServiceHandler for LockAccessor {
    crate::ipc::saved_service!(LockAccessor);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::ILockAccessor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LOCK_ACCESSOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => {
                let Some(&return_handle) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let ev = match self.ensure_event(ctx) {
                    Ok(h) => h,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let acquired = !std::mem::replace(&mut self.locked, true);
                let out_objects = if return_handle != 0 {
                    vec![OutObject::CopyHandle(ev)]
                } else {
                    Vec::new()
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: vec![u8::from(acquired)],
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects,
                    always_move_handles: false,
                }
            }
            2 => {
                self.locked = false;
                if let Some(ev) = self.event_handle {
                    let _ = ctx.signal_event(ev);
                }
                IpcResponse::ok()
            }
            3 => {
                let ev = match self.ensure_event(ctx) {
                    Ok(h) => h,
                    Err(rc) => return IpcResponse::err(rc),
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
            4 => IpcResponse::ok_raw(vec![u8::from(self.locked)]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.event_handle.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

/// Horizon OS `am::IAudioController` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioController {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
}

impl AudioController {
    /// Creates an `am::IAudioController` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for AudioController {
    crate::ipc::saved_service!(AudioController);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IAudioController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDIO_CONTROLLER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let (Some(main_vol), Some(lib_vol)) =
                    (read_f32_le(req.raw_in, 0), read_f32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !main_vol.is_finite() || !lib_vol.is_finite() {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.main_applet_volume = main_vol.clamp(MIN_ALLOWED_VOLUME, MAX_ALLOWED_VOLUME);
                guard.library_applet_volume = lib_vol.clamp(MIN_ALLOWED_VOLUME, MAX_ALLOWED_VOLUME);
                IpcResponse::ok()
            }
            1 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.main_applet_volume.to_le_bytes().to_vec())
            }
            2 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.library_applet_volume.to_le_bytes().to_vec())
            }
            3 => {
                let (Some(vol), Some(fade_ns)) =
                    (read_f32_le(req.raw_in, 0), read_i64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !vol.is_finite() {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.main_applet_volume = vol.clamp(MIN_ALLOWED_VOLUME, MAX_ALLOWED_VOLUME);
                guard.volume_fade_time_ns = fade_ns;
                IpcResponse::ok()
            }
            4 => {
                let Some(rate) = read_f32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !rate.is_finite() {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.transparent_volume_rate = rate.clamp(MIN_ALLOWED_VOLUME, MAX_ALLOWED_VOLUME);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `am::ISelfController` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct SelfController {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
    created_layers: Vec<u64>,
    accumulated_suspended_tick_event: Option<KernelObjectHandle>,
    library_applet_launchable_event: Option<KernelObjectHandle>,
}

impl SelfController {
    /// Creates an `am::ISelfController` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self {
            service,
            state,
            created_layers: Vec::new(),
            accumulated_suspended_tick_event: None,
            library_applet_launchable_event: None,
        }
    }

    fn create_vi_layer(&mut self, ctx: &IpcContext<'_>) -> Result<u64, ResultCode> {
        let vi_state = {
            let Ok(guard) = self.state.lock() else {
                return Err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.vi_state()
        };
        let layer_id = {
            let Ok(mut vi_guard) = vi_state.lock() else {
                return Err(ResultCode::KERNEL_INVALID_STATE);
            };
            vi_guard.create_managed_layer(DEFAULT_DISPLAY_ID, ctx.process_id())?
        };
        self.created_layers.push(layer_id);
        Ok(layer_id)
    }

    fn handle_create_managed_display_layer(&mut self, ctx: &IpcContext<'_>) -> IpcResponse {
        match self.create_vi_layer(ctx) {
            Ok(layer_id) => IpcResponse::ok_raw(layer_id.to_le_bytes().to_vec()),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_create_managed_display_separable_layer(
        &mut self,
        ctx: &IpcContext<'_>,
    ) -> IpcResponse {
        let layer_id = match self.create_vi_layer(ctx) {
            Ok(id) => id,
            Err(rc) => return IpcResponse::err(rc),
        };
        let recording_layer_id = match self.create_vi_layer(ctx) {
            Ok(id) => id,
            Err(rc) => return IpcResponse::err(rc),
        };
        let mut raw_out = Vec::with_capacity(16);
        raw_out.extend_from_slice(&layer_id.to_le_bytes());
        raw_out.extend_from_slice(&recording_layer_id.to_le_bytes());
        IpcResponse::ok_raw(raw_out)
    }

    fn handle_lifecycle_cmd(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                ctx.request_stop(SessionStopRequest::AppletExit);
                IpcResponse::ok()
            }
            1 | 2 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.exit_locked = req.cmd_id == 1;
                IpcResponse::ok()
            }
            3 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.fatal_section_count = guard.fatal_section_count.saturating_add(1);
                IpcResponse::ok()
            }
            4 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.fatal_section_count == 0 {
                    return IpcResponse::err(AM_FATAL_SECTION_IMBALANCE);
                }
                guard.fatal_section_count = guard.fatal_section_count.saturating_sub(1);
                IpcResponse::ok()
            }
            10 => {
                let Some(perm) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if perm > 2 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.screenshot_permission = perm;
                IpcResponse::ok()
            }
            11 | 12 | 14 | 16 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match req.cmd_id {
                    11 => guard.notifications.operation_mode_changed = flag != 0,
                    12 => guard.notifications.performance_mode_changed = flag != 0,
                    14 => guard.notifications.restart_message_enabled = flag != 0,
                    _ => guard.out_of_focus_suspending_enabled = flag != 0,
                }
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
                guard.sync_system_event(ctx);
                IpcResponse::ok()
            }
            15 => IpcResponse::ok(),
            19 => {
                let Some(orientation) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.album_image_orientation = orientation;
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_display_sleep_cmd(&self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            50 | 61 | 68 | 100 | 130 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match req.cmd_id {
                    50 => guard.handles_request_to_display = flag != 0,
                    61 => guard.media_playback_state = flag != 0,
                    68 => guard.power_flags.auto_sleep_disabled = flag != 0,
                    100 => guard.album_image_taken_notification_enabled = flag != 0,
                    _ => guard.record_volume_muted = flag != 0,
                }
                IpcResponse::ok()
            }
            51 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.approved_to_display = true;
                IpcResponse::ok()
            }
            60 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            62 => {
                let Some(ext) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if ext > 2 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.idle_time_detection_extension = ext;
                IpcResponse::ok()
            }
            63 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.idle_time_detection_extension.to_le_bytes().to_vec())
            }
            65 => IpcResponse::ok(),
            67 => IpcResponse::ok_raw(vec![0]),
            69 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.power_flags.auto_sleep_disabled)])
            }
            72 | 120 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }
}

impl ServiceHandler for SelfController {
    crate::ipc::saved_service!(SelfController);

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
            0..=4 | 10..=16 | 19 => self.handle_lifecycle_cmd(ctx, req),
            9 => CommonStateGetter::acquire_shared_event(
                &self.state,
                &mut self.library_applet_launchable_event,
                ctx,
                |s| (&mut s.library_applet_launchable_event, true),
            ),
            40 => self.handle_create_managed_display_layer(ctx),
            44 => self.handle_create_managed_display_separable_layer(ctx),
            50 | 51 | 60..=63 | 65 | 67..=69 | 72 | 100 | 120 | 130 => {
                self.handle_display_sleep_cmd(req)
            }
            90 => IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec()),
            91 => CommonStateGetter::get_or_create_event(
                &mut self.accumulated_suspended_tick_event,
                ctx,
            ),
            230 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok_raw(0_u16.to_le_bytes().to_vec())
            }
            240 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            2000 => {
                let (aruid, vi_state, nvdrv_state) = {
                    let Ok(mut guard) = self.state.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    (guard.aruid, guard.vi_state(), guard.nvdrv_state())
                };
                let supervisor =
                    GraphicsSupervisor::new(aruid, Arc::clone(&self.state), vi_state, nvdrv_state);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::CopySession(Box::new(supervisor))],
                    always_move_handles: false,
                }
            }
            2400 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Ok(mut guard) = self.state.lock() {
                    guard.rtc_screen_sharing_audio_enabled = flag != 0;
                }
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        CommonStateGetter::release_shared_event(
            &self.state,
            &mut self.library_applet_launchable_event,
            ctx,
            |s| &mut s.library_applet_launchable_event,
        );
        if let Some(obj_h) = self.accumulated_suspended_tick_event.take() {
            let _ = ctx.release_service_ref(obj_h);
        }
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

/// Horizon OS `am::IProcessWindingController` sub-interface (`IApplicationProxy` cmd `10`).
#[derive(Debug, viberden_state::SaveState)]
pub struct ProcessWindingController {
    service: &'static str,
}

impl ProcessWindingController {
    /// Creates an `am::IProcessWindingController` bound to `service`.
    #[must_use]
    pub const fn new(service: &'static str) -> Self {
        Self { service }
    }
}

impl ServiceHandler for ProcessWindingController {
    crate::ipc::saved_service!(ProcessWindingController);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IProcessWindingController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PROCESS_WINDING_CONTROLLER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            11 => IpcResponse::err(ResultCode::KERNEL_NOT_FOUND),
            23 => IpcResponse::ok(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS Switch 2 `am::IPerformanceFunctions` sub-interface (`IApplicationProxy` cmd `40`).
#[derive(Debug, viberden_state::SaveState)]
pub struct PerformanceFunctions {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
}

impl PerformanceFunctions {
    /// Creates an `am::IPerformanceFunctions` bound to `service` and `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for PerformanceFunctions {
    crate::ipc::saved_service!(PerformanceFunctions);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IPerformanceFunctions"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PERFORMANCE_FUNCTIONS_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let enabled = self.state.lock().is_ok_and(|s| s.cpu_overclock_enabled);
                IpcResponse::ok_raw(vec![u8::from(enabled)])
            }
            1 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Ok(mut guard) = self.state.lock() {
                    guard.cpu_overclock_enabled = flag != 0;
                }
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS Switch 2 `am::IGraphicsScalingParametersFunctions` sub-interface
/// (`IApplicationProxy` cmd `60`).
#[derive(Debug, viberden_state::SaveState)]
pub struct GraphicsScalingParametersFunctions {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
}

impl GraphicsScalingParametersFunctions {
    /// Creates an `am::IGraphicsScalingParametersFunctions` bound to `service` and `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for GraphicsScalingParametersFunctions {
    crate::ipc::saved_service!(GraphicsScalingParametersFunctions);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IGraphicsScalingParametersFunctions"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        GRAPHICS_SCALING_PARAMETERS_FUNCTIONS_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            10 => {
                let mut raw = Vec::with_capacity(12);
                raw.extend_from_slice(&10_u32.to_le_bytes());
                raw.extend_from_slice(&1_u32.to_le_bytes());
                raw.extend_from_slice(&1_u32.to_le_bytes());
                IpcResponse::ok_raw(raw)
            }
            1000 | 1010 | 1020 | 1030 | 1040 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok()
            }
            1050 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Ok(mut guard) = self.state.lock() {
                    guard.graphics_scale_changed_notification_enabled = flag != 0;
                }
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
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(WindowController);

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
            11 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.foreground_rights_acquired = false;
                IpcResponse::ok()
            }
            12 => IpcResponse::ok(),
            20 => {
                let Some(&visible) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.window_visible = visible != 0;
                IpcResponse::ok()
            }
            21 => {
                let Some(slice_ns) = read_i64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.gpu_time_slice_ns = slice_ns;
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `am::IDisplayController` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct DisplayController {
    service: &'static str,
    _state: Arc<Mutex<AppletState>>,
}

impl DisplayController {
    /// Creates an `am::IDisplayController` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self {
            service,
            _state: state,
        }
    }

    fn acquire_shared_buffer_reply() -> IpcResponse {
        let mut raw_out = Vec::with_capacity(8);
        raw_out.push(1); // was_written = true, fbshare_layer_index = 0
        raw_out.resize(8, 0);
        IpcResponse::ok_raw(raw_out)
    }
}

impl ServiceHandler for DisplayController {
    crate::ipc::saved_service!(DisplayController);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IDisplayController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        DISPLAY_CONTROLLER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            8 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                ctx.record_stub_ok(self.interface_name(), 8);
                IpcResponse::ok()
            }
            20 => {
                if req.raw_in.len() < 12 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            22 | 24 | 26 => Self::acquire_shared_buffer_reply(),
            23 | 25 | 27 => IpcResponse::ok(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Saves whose size an application may set: far more than the users and save types there are.
const MAX_SAVE_DATA_SIZES: usize = 64;

/// The save an `IApplicationFunctions` size command names: its type and user.
fn save_data_target(raw: &[u8]) -> Option<(u8, [u8; 16])> {
    Some((*raw.first()?, *raw.get(8..)?.first_chunk()?))
}

/// Horizon OS `am::IApplicationFunctions` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct ApplicationFunctions {
    service: &'static str,
    state: Arc<Mutex<AppletState>>,
    gpu_error_event: Option<KernelObjectHandle>,
    friend_invitation_event: Option<KernelObjectHandle>,
    notification_event: Option<KernelObjectHandle>,
    health_warning_event: Option<KernelObjectHandle>,
    unknown_event_210: Option<KernelObjectHandle>,
}

impl ApplicationFunctions {
    /// Creates an `am::IApplicationFunctions` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self {
            service,
            state,
            gpu_error_event: None,
            friend_invitation_event: None,
            notification_event: None,
            health_warning_event: None,
            unknown_event_210: None,
        }
    }
    fn pop_storage_response(&self, data: Option<Vec<u8>>) -> IpcResponse {
        let Some(bytes) = data else {
            return IpcResponse::err(ResultCode::AM_NO_DATA_IN_CHANNEL);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(AppletStorage::from_data(
                self.service,
                bytes,
            )))],
            always_move_handles: false,
        }
    }

    fn handle_pop_launch_parameter(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(kind) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let popped = match kind {
            1 => guard.user_channel.pop(),
            2 => guard.preselected_user_channel.pop(),
            _ => return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE),
        };
        self.pop_storage_response(popped)
    }

    /// Ends the session and has the next one run another program of the application, or this one
    /// again. It finds the launch parameters of this one's user channel.
    fn handle_execute_program(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        // `ProgramSpecifyKind`. Kind 1 names a program by its ID and needs a debug unit.
        const NUMBERED: u32 = 0;
        const RESTART: u32 = 2;
        let (Some(kind), Some(value)) = (read_u32_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let index = match kind {
            NUMBERED => u8::try_from(value).ok(),
            RESTART => Some(guard.program.start.index),
            _ => None,
        };
        let Some(index) = index else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        let user_channel = std::mem::take(&mut guard.user_channel);
        guard.program.request(index, user_channel);
        ctx.request_stop(SessionStopRequest::ExecuteProgram { index });
        IpcResponse::ok()
    }

    fn handle_unpop_to_user_channel(
        &self,
        ctx: &IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(storage) = ctx
            .resolve_input_object_any(req, 0)
            .and_then(|any| any.downcast_ref::<AppletStorage>())
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_OBJECT);
        };
        let Ok(data) = storage.snapshot_bytes() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.user_channel.len() >= MAX_APPLET_CHANNEL_ITEMS {
            return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        guard.user_channel.push(data);
        IpcResponse::ok()
    }

    fn handle_save_and_cache_cmd(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        match req.cmd_id {
            20 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
            }
            23 => {
                let mut version = Vec::with_capacity(16);
                version.extend_from_slice(b"1.0.0");
                version.resize(16, 0);
                IpcResponse::ok_raw(version)
            }
            25 => {
                let (Some(save), Some(normal), Some(journal)) = (
                    save_data_target(req.raw_in),
                    read_u64_le(req.raw_in, 24),
                    read_u64_le(req.raw_in, 32),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.save_data_sizes.len() >= MAX_SAVE_DATA_SIZES
                    && !guard.save_data_sizes.contains_key(&save)
                {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
                guard.save_data_sizes.insert(save, [normal, journal]);
                // Bytes missing on the storage: none.
                IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
            }
            26 => {
                let Some(save) = save_data_target(req.raw_in) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let sizes = guard.save_data_sizes.get(&save).copied();
                drop(guard);
                if sizes.is_none() {
                    // The size the save was made with is not known here.
                    ctx.record_stub_ok(self.interface_name(), 26);
                }
                IpcResponse::ok_raw(sizes.unwrap_or([0; 2]).map(u64::to_le_bytes).concat())
            }
            27 => {
                if req.raw_in.len() < 24 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                ctx.record_stub_ok(self.interface_name(), 27);
                let mut raw_out = Vec::with_capacity(16);
                raw_out.extend_from_slice(&1_u32.to_le_bytes()); // Nand
                raw_out.resize(16, 0);
                IpcResponse::ok_raw(raw_out)
            }
            28 => {
                let mut raw_out = Vec::with_capacity(16);
                raw_out.extend_from_slice(&0x0FFF_FFFF_u64.to_le_bytes());
                raw_out.extend_from_slice(&0x0FFF_FFFF_u64.to_le_bytes());
                IpcResponse::ok_raw(raw_out)
            }
            29 => {
                ctx.record_stub_ok(self.interface_name(), 29);
                IpcResponse::ok_raw(vec![0u8; 16])
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_home_and_misc_cmd(&self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            30 | 32 => {
                if read_i64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.home_button_short_pressed_blocked = true;
                guard.home_button_long_pressed_blocked = true;
                if req.cmd_id == 32 {
                    guard.home_button_double_click_enabled = true;
                }
                IpcResponse::ok()
            }
            31 | 33 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.home_button_short_pressed_blocked = false;
                guard.home_button_long_pressed_blocked = false;
                if req.cmd_id == 33 {
                    guard.home_button_double_click_enabled = false;
                }
                IpcResponse::ok()
            }
            50 => {
                let aruid = {
                    let Ok(guard) = self.state.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    guard.aruid
                };
                let mut uuid = Vec::with_capacity(16);
                uuid.extend_from_slice(&aruid.to_le_bytes());
                uuid.extend_from_slice(&0x5642_5244_4E5F_4944_u64.to_le_bytes());
                if let Some(b6) = uuid.get_mut(6) {
                    *b6 = (*b6 & 0x0F) | 0x50;
                }
                if let Some(b8) = uuid.get_mut(8) {
                    *b8 = (*b8 & 0x3F) | 0x80;
                }
                IpcResponse::ok_raw(uuid)
            }
            60 | 90 => {
                let Some(&enabled) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if req.cmd_id == 60 {
                    guard.media_playback_state = enabled != 0;
                } else {
                    guard.application_crash_report_enabled = enabled != 0;
                }
                IpcResponse::ok()
            }
            65 => IpcResponse::ok_raw(vec![0]),
            66 => {
                if read_i64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            67 => {
                let Some(rec_state) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.game_play_recording_state = rec_state;
                IpcResponse::ok()
            }
            100 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            101 => {
                if req.raw_in.len() < 20 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            102 => {
                if req.raw_in.is_empty() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            110 | 111 => IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec()),
            1001 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.jit_prepared = true;
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }
}

impl ServiceHandler for ApplicationFunctions {
    crate::ipc::saved_service!(ApplicationFunctions);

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
        match req.cmd_id {
            1 => self.handle_pop_launch_parameter(req),
            20 | 23 | 25..=29 => self.handle_save_and_cache_cmd(ctx, req),
            21 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.desired_language.to_le_bytes().to_vec())
            }
            22 => {
                let Some(rc_raw) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.terminate_result = rc_raw;
                IpcResponse::ok()
            }
            30..=33 | 50 | 60 | 65..=67 | 90 | 100..=102 | 110 | 111 | 1001 => {
                self.handle_home_and_misc_cmd(req)
            }
            40 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.running_notified = true;
                IpcResponse::ok_raw(vec![1])
            }
            120 => self.handle_execute_program(ctx, req),
            121 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.user_channel.clear();
                IpcResponse::ok()
            }
            122 => self.handle_unpop_to_user_channel(ctx, req),
            123 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let previous = guard.program.start.previous.map_or(-1, i32::from);
                IpcResponse::ok_raw(previous.to_le_bytes().to_vec())
            }
            130 => CommonStateGetter::get_or_create_event(&mut self.gpu_error_event, ctx),
            140 => CommonStateGetter::get_or_create_event(&mut self.friend_invitation_event, ctx),
            141 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let popped = guard.friend_invitation_channel.pop();
                self.pop_storage_response(popped)
            }
            150 => CommonStateGetter::get_or_create_event(&mut self.notification_event, ctx),
            151 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let popped = guard.notification_channel.pop();
                self.pop_storage_response(popped)
            }
            160 => CommonStateGetter::get_or_create_event(&mut self.health_warning_event, ctx),
            210 => CommonStateGetter::get_or_create_event(&mut self.unknown_event_210, ctx),
            // Switch 2 [20.0.0+] GetScreenShotAndContinuousRecordingInitiallyEnabled:
            // Out<bool> out_screenshot_enabled, Out<bool> out_recording_enabled.
            320 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                // ScreenshotPermission: 0 = Inherit, 1 = Enable, 2 = Disable.
                let screenshot_enabled = guard.screenshot_permission != 2;
                let recording_enabled = false;
                IpcResponse::ok_raw(vec![
                    u8::from(screenshot_enabled),
                    u8::from(recording_enabled),
                ])
            }
            // Switch 2 [20.0.0+] Unknown321 (Out<bool> = false) & Unknown330 (Out<u8> = 0).
            321 | 330 => IpcResponse::ok_raw(vec![0u8]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        for slot in [
            &mut self.gpu_error_event,
            &mut self.friend_invitation_event,
            &mut self.notification_event,
            &mut self.health_warning_event,
            &mut self.unknown_event_210,
        ] {
            if let Some(obj_h) = slot.take() {
                let _ = ctx.release_service_ref(obj_h);
            }
        }
    }
}

/// Horizon OS `am::ILibraryAppletCreator` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct LibraryAppletCreator {
    service: &'static str,
    state: Option<Arc<Mutex<AppletState>>>,
}

impl LibraryAppletCreator {
    /// Creates an `am::ILibraryAppletCreator` bound to `service`.
    #[must_use]
    pub const fn new(service: &'static str) -> Self {
        Self {
            service,
            state: None,
        }
    }

    /// Creates an `am::ILibraryAppletCreator` bound to `service` and shared `state`.
    #[must_use]
    pub const fn with_state(service: &'static str, state: Arc<Mutex<AppletState>>) -> Self {
        Self {
            service,
            state: Some(state),
        }
    }

    fn handle_create_library_applet(&self, req: &IpcRequest<'_>, min_raw: usize) -> IpcResponse {
        if req.raw_in.len() < min_raw {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(applet_id_raw) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(mode_raw) = read_u32_le(req.raw_in, 4) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(applet_id) = AppletId::from_u32(applet_id_raw) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        if mode_raw > 4 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(
                LibraryAppletAccessor::with_optional_state(
                    self.service,
                    applet_id,
                    mode_raw,
                    self.state.clone(),
                ),
            ))],
            always_move_handles: false,
        }
    }

    fn handle_create_storage(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(size) = read_i64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(len) = usize::try_from(size) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if len == 0 || len > MAX_APPLET_STORAGE_BYTES {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(AppletStorage::from_data(
                self.service,
                vec![0u8; len],
            )))],
            always_move_handles: false,
        }
    }

    fn handle_create_transfer_memory_storage(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(size) = read_i64_le(req.raw_in, 8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(len) = usize::try_from(size) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if len == 0 || len > MAX_APPLET_STORAGE_BYTES {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(ResolvedHandle::Object(handle)) = req.copy_handles.first().copied() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(tmem) = ctx.transfer_memory_info(handle) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if tmem.size.get() < u64::try_from(len).unwrap_or(u64::MAX) {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let data = Arc::new(Mutex::new(Vec::new()));
        ctx.defer_tmem_read(tmem.address, Arc::clone(&data), len);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(
                AppletStorage::from_shared_data(self.service, data),
            ))],
            always_move_handles: false,
        }
    }

    fn handle_create_handle_storage(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(size) = read_i64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(len) = usize::try_from(size) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if len == 0 || len > MAX_APPLET_STORAGE_BYTES {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(ResolvedHandle::Object(handle)) = req.copy_handles.first().copied() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(tmem) = ctx.transfer_memory_info(handle) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if tmem.size.get() < u64::try_from(len).unwrap_or(u64::MAX) {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        if let Err(rc) = ctx.acquire_service_ref(handle) {
            return IpcResponse::err(rc);
        }
        let data = Arc::new(Mutex::new(Vec::new()));
        ctx.defer_tmem_read(tmem.address, Arc::clone(&data), len);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(AppletStorage::from_handle(
                self.service,
                data,
                handle,
            )))],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for LibraryAppletCreator {
    crate::ipc::saved_service!(LibraryAppletCreator);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::ILibraryAppletCreator"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LIBRARY_APPLET_CREATOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_create_library_applet(req, 8),
            3 => self.handle_create_library_applet(req, 16),
            10 => self.handle_create_storage(req),
            11 => self.handle_create_transfer_memory_storage(ctx, req),
            12 => self.handle_create_handle_storage(ctx, req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

const SWKBD_STRING_BUFFER_BYTES: usize = 0x7D4;
const SWKBD_COMMON_CONFIG_MIN_BYTES: usize = 0x3D4;
const SWKBD_NATIVE_CONFIG_BYTES: usize = 0x530;

#[derive(Debug, Clone, Copy, Default)]
struct SwkbdParsedConfig {
    use_utf8: bool,
    min_text_length: u32,
    max_text_length: u32,
    initial_string_offset: u32,
    initial_string_length: u32,
}

fn decode_64bit_error_code(raw64: u64) -> Option<u32> {
    let category = u32::try_from(raw64 >> 32).ok()?;
    let number = u32::try_from(raw64 & 0xFFFF_FFFF).ok()?;
    let module = u16::try_from(category.checked_sub(2000)?).ok()?;
    let desc = u16::try_from(number).ok()?;
    ResultCode::from_parts(module, desc).map(ResultCode::raw)
}

fn parse_error_applet_code(data: &[u8]) -> Option<u32> {
    let mode = *data.first()?;
    match mode {
        // ShowError (0)
        0 if data.len() >= 0x14 => {
            if *data.get(6)? != 0 {
                read_u64_le(data, 8).and_then(decode_64bit_error_code)
            } else {
                read_u32_le(data, 16)
            }
        }
        // ShowSystemError (1) | ShowErrorPctl (4) | ShowErrorRecord (5)
        1 | 4 | 5 if data.len() >= 0x10 => read_u64_le(data, 8).and_then(decode_64bit_error_code),
        // ShowApplicationError (2)
        2 if data.len() >= 0x0C => read_u32_le(data, 8),
        _ => None,
    }
}

fn parse_swkbd_config(data: &[u8]) -> SwkbdParsedConfig {
    if data.len() == SWKBD_NATIVE_CONFIG_BYTES {
        let use_utf8 = data.get(0x3AA).copied().unwrap_or(0) != 0;
        let max_text_length = read_u32_le(data, 0x3AC).unwrap_or(0);
        let min_text_length = read_u32_le(data, 0x3B0).unwrap_or(0);
        let initial_string_offset = read_u32_le(data, 0x3BC).unwrap_or(0);
        let initial_string_length = read_u32_le(data, 0x3C0).unwrap_or(0);
        return SwkbdParsedConfig {
            use_utf8,
            min_text_length,
            max_text_length,
            initial_string_offset,
            initial_string_length,
        };
    }
    if data.len() >= SWKBD_COMMON_CONFIG_MIN_BYTES {
        let max_text_length = read_u32_le(data, 0x3AC).unwrap_or(0);
        let min_text_length = read_u32_le(data, 0x3B0).unwrap_or(0);
        let use_utf8 = data.get(0x3BD).copied().unwrap_or(0) != 0;
        let initial_string_offset = read_u32_le(data, 0x3C0).unwrap_or(0);
        let initial_string_length = read_u32_le(data, 0x3C4).unwrap_or(0);
        return SwkbdParsedConfig {
            use_utf8,
            min_text_length,
            max_text_length,
            initial_string_offset,
            initial_string_length,
        };
    }
    SwkbdParsedConfig::default()
}

fn decode_swkbd_initial_string(work_buf: &[u8], cfg: SwkbdParsedConfig) -> Option<String> {
    if cfg.initial_string_length == 0 {
        return None;
    }
    let start = usize::try_from(cfg.initial_string_offset).ok()?;
    let unit_count = usize::try_from(cfg.initial_string_length).ok()?;
    let byte_len = unit_count.checked_mul(2)?;
    let end = start.checked_add(byte_len)?;
    let slice = work_buf.get(start..end)?;
    let mut units = Vec::with_capacity(unit_count);
    for &chunk in slice.as_chunks::<2>().0 {
        let unit = u16::from_le_bytes(chunk);
        if unit == 0 {
            break;
        }
        units.push(unit);
    }
    if units.is_empty() {
        None
    } else {
        Some(String::from_utf16_lossy(&units))
    }
}

fn resolve_swkbd_text(cfg: SwkbdParsedConfig, work_buf: Option<&[u8]>) -> String {
    let mut text = work_buf
        .and_then(|buf| decode_swkbd_initial_string(buf, cfg))
        .unwrap_or_else(|| String::from("Player"));
    let max_buf_chars = if cfg.use_utf8 {
        SWKBD_STRING_BUFFER_BYTES.saturating_sub(1)
    } else {
        SWKBD_STRING_BUFFER_BYTES
            .saturating_div(2)
            .saturating_sub(1)
    };
    let raw_max = usize::try_from(cfg.max_text_length).unwrap_or(max_buf_chars);
    let max_len = if raw_max == 0 {
        max_buf_chars
    } else {
        raw_max.min(max_buf_chars)
    };
    let min_len = usize::try_from(cfg.min_text_length)
        .unwrap_or(max_buf_chars)
        .min(max_len);
    let char_count = text.chars().count();
    if char_count > max_len {
        text = text.chars().take(max_len).collect();
    } else if char_count < min_len {
        let pad = min_len.saturating_sub(char_count);
        text.reserve(pad);
        text.extend(std::iter::repeat_n('a', pad));
    }
    text
}

fn encode_swkbd_text_body(text: &str, use_utf8: bool) -> (Vec<u8>, u64) {
    let mut body = vec![0u8; SWKBD_STRING_BUFFER_BYTES];
    if use_utf8 {
        let max_bytes = SWKBD_STRING_BUFFER_BYTES.saturating_sub(1);
        let mut used = 0usize;
        for ch in text.chars() {
            let ch_len = ch.len_utf8();
            if used.saturating_add(ch_len) > max_bytes {
                break;
            }
            if let Some(dst) = body.get_mut(used..used.saturating_add(ch_len)) {
                ch.encode_utf8(dst);
                used = used.saturating_add(ch_len);
            }
        }
        let byte_len_with_nul = u64::try_from(used.saturating_add(1)).unwrap_or(1);
        (body, byte_len_with_nul)
    } else {
        let max_units = SWKBD_STRING_BUFFER_BYTES
            .saturating_div(2)
            .saturating_sub(1);
        let mut used_units = 0usize;
        for unit in text.encode_utf16().take(max_units) {
            let offset = used_units.saturating_mul(2);
            if let Some(dst) = body.get_mut(offset..offset.saturating_add(2)) {
                dst.copy_from_slice(&unit.to_le_bytes());
                used_units = used_units.saturating_add(1);
            }
        }
        let byte_len_with_nul =
            u64::try_from(used_units.saturating_add(1).saturating_mul(2)).unwrap_or(2);
        (body, byte_len_with_nul)
    }
}

fn build_swkbd_normal_output(cfg: SwkbdParsedConfig, work_buf: Option<&[u8]>) -> Vec<u8> {
    let text = resolve_swkbd_text(cfg, work_buf);
    let (body, _) = encode_swkbd_text_body(&text, cfg.use_utf8);
    let mut out = Vec::with_capacity(4_usize.saturating_add(SWKBD_STRING_BUFFER_BYTES));
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn build_swkbd_interactive_output(cfg: SwkbdParsedConfig, work_buf: Option<&[u8]>) -> Vec<u8> {
    let text = resolve_swkbd_text(cfg, work_buf);
    let (body, byte_len_with_nul) = encode_swkbd_text_body(&text, cfg.use_utf8);
    let mut out = Vec::with_capacity(8_usize.saturating_add(SWKBD_STRING_BUFFER_BYTES));
    out.extend_from_slice(&byte_len_with_nul.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Builds deterministic offline default output storage bytes for a frontend [`AppletId`].
fn default_offline_applet_output(applet_id: AppletId) -> Vec<u8> {
    match applet_id.normalized() {
        AppletId::Error => vec![0u8; 0x1000],
        AppletId::SoftwareKeyboard => {
            // SwkbdResult::Ok (0_u32) + STRING_BUFFER_SIZE (0x7D4 bytes) = 0x7D8 bytes.
            let mut out = Vec::with_capacity(0x7D8);
            out.extend_from_slice(&0_u32.to_le_bytes());
            let default_utf16: [u16; 6] = [
                u16::from(b'P'),
                u16::from(b'l'),
                u16::from(b'a'),
                u16::from(b'y'),
                u16::from(b'e'),
                u16::from(b'r'),
            ];
            for ch in default_utf16 {
                out.extend_from_slice(&ch.to_le_bytes());
            }
            out.resize(0x7D8, 0);
            out
        }
        AppletId::ProfileSelect => {
            // UiReturnArg (0x18 bytes): result (0_u64) + uuid_selected (DEFAULT_USER_ID).
            let mut out = Vec::with_capacity(0x18);
            out.extend_from_slice(&0_u64.to_le_bytes());
            out.extend_from_slice(&DEFAULT_USER_ID);
            out
        }
        AppletId::Web | AppletId::Shop | AppletId::OfflineWeb | AppletId::LoginShare => {
            // WebCommonReturnValue (0x1010 bytes): exit_reason = 0 (left with the button), empty
            // last_url. `nn::ec` aborts on a shorter one.
            vec![0u8; 0x1010]
        }
        AppletId::MiiEdit => {
            // MiiEditAppletOutput (0x20 bytes): result = Success (0), index = 0.
            vec![0u8; 0x20]
        }
        _ => vec![0u8; 0x100],
    }
}

/// Horizon OS `am::ILibraryAppletAccessor` sub-interface with deterministic offline completion.
#[derive(Debug, viberden_state::SaveState)]
pub struct LibraryAppletAccessor {
    service: &'static str,
    applet_id: AppletId,
    library_applet_mode: u32,
    state: Option<Arc<Mutex<AppletState>>>,
    is_completed: bool,
    in_data: VecDeque<Vec<u8>>,
    out_data: VecDeque<Vec<u8>>,
    interactive_in_data: VecDeque<Vec<u8>>,
    interactive_out_data: VecDeque<Vec<u8>>,
    state_changed_event: Option<KernelObjectHandle>,
    pop_out_data_event: Option<KernelObjectHandle>,
    pop_interactive_out_data_event: Option<KernelObjectHandle>,
    unknown_event: Option<KernelObjectHandle>,
}

impl LibraryAppletAccessor {
    /// Creates an `am::ILibraryAppletAccessor` for `applet_id` and `library_applet_mode`.
    #[must_use]
    pub const fn new(service: &'static str, applet_id: AppletId, library_applet_mode: u32) -> Self {
        Self::with_optional_state(service, applet_id, library_applet_mode, None)
    }

    /// Creates an `am::ILibraryAppletAccessor` for `applet_id`, `library_applet_mode`, and
    /// optional shared [`AppletState`].
    #[must_use]
    pub const fn with_optional_state(
        service: &'static str,
        applet_id: AppletId,
        library_applet_mode: u32,
        state: Option<Arc<Mutex<AppletState>>>,
    ) -> Self {
        Self {
            service,
            applet_id,
            library_applet_mode,
            state,
            is_completed: false,
            in_data: VecDeque::new(),
            out_data: VecDeque::new(),
            interactive_in_data: VecDeque::new(),
            interactive_out_data: VecDeque::new(),
            state_changed_event: None,
            pop_out_data_event: None,
            pop_interactive_out_data_event: None,
            unknown_event: None,
        }
    }

    fn swkbd_config_and_work(&self) -> (SwkbdParsedConfig, Option<&[u8]>) {
        // Horizon OS SWKBD input storages: [0] CommonArguments, [1] SwkbdConfig, [2] work buffer.
        let cfg = self
            .in_data
            .get(1)
            .map_or_else(SwkbdParsedConfig::default, |b| parse_swkbd_config(b));
        let work_buf = self.in_data.get(2).map(Vec::as_slice);
        (cfg, work_buf)
    }

    fn show_controller_screen(&self, ctx: &mut IpcContext<'_>) -> Vec<u8> {
        let hid = self
            .state
            .as_ref()
            .and_then(|state| state.lock().ok()?.hid_state.clone());
        let before = hid.as_ref().map(|hid| hid.generation());
        let storages = self.in_data.iter().map(Vec::as_slice);
        let output = controller_applet::run(storages, hid.as_deref());
        if let Some(hid) = hid.filter(|hid| Some(hid.generation()) != before) {
            for event in hid.style_update_events() {
                let _ = ctx.signal_event(event);
            }
        }
        output
    }

    fn complete_offline(&mut self, ctx: &mut IpcContext<'_>) {
        self.is_completed = true;
        if self.out_data.is_empty() {
            let output = match self.applet_id.normalized() {
                AppletId::SoftwareKeyboard => {
                    let (cfg, work_buf) = self.swkbd_config_and_work();
                    build_swkbd_normal_output(cfg, work_buf)
                }
                AppletId::Controller => self.show_controller_screen(ctx),
                _ => default_offline_applet_output(self.applet_id),
            };
            self.out_data.push_back(output);
        }
        if let Some(ev) = self.state_changed_event {
            let _ = ctx.signal_event(ev);
        }
        if let Some(ev) = self.pop_out_data_event {
            let _ = ctx.signal_event(ev);
        }
    }

    fn get_or_create_signaled_event(
        slot: &mut Option<KernelObjectHandle>,
        ctx: &mut IpcContext<'_>,
        signaled: bool,
    ) -> IpcResponse {
        let obj_h = if let Some(existing) = *slot {
            existing
        } else {
            let Ok(created) = ctx.create_owned_event(signaled) else {
                return IpcResponse::err(ResultCode::KERNEL_OUT_OF_HANDLES);
            };
            *slot = Some(created);
            created
        };
        if signaled {
            let _ = ctx.signal_event(obj_h);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(obj_h)],
            always_move_handles: false,
        }
    }

    fn pop_channel_storage(&self, data: Option<Vec<u8>>) -> IpcResponse {
        let Some(bytes) = data else {
            return IpcResponse::err(ResultCode::AM_NO_DATA_IN_CHANNEL);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(AppletStorage::from_data(
                self.service,
                bytes,
            )))],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for LibraryAppletAccessor {
    crate::ipc::saved_service!(LibraryAppletAccessor);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::ILibraryAppletAccessor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LIBRARY_APPLET_ACCESSOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => Self::get_or_create_signaled_event(
                &mut self.state_changed_event,
                ctx,
                self.is_completed,
            ),
            1 => IpcResponse::ok_raw(vec![u8::from(self.is_completed)]),
            10 | 20 | 25 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                self.complete_offline(ctx);
                IpcResponse::ok()
            }
            30 | 60 | 90 | 150 => IpcResponse::ok(),
            50 => {
                if req.raw_in.is_empty() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            100 => {
                let Some(storage) = ctx
                    .resolve_input_object_any(req, 0)
                    .and_then(|any| any.downcast_ref::<AppletStorage>())
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_OBJECT);
                };
                let Ok(data) = storage.snapshot_bytes() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if self.in_data.len() >= MAX_APPLET_CHANNEL_ITEMS {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
                if self.applet_id.normalized() == AppletId::Error
                    && let Some(code) = parse_error_applet_code(&data)
                    && let Some(state) = &self.state
                    && let Ok(mut guard) = state.lock()
                {
                    guard.last_error_applet_code = Some(code);
                }
                self.in_data.push_back(data);
                IpcResponse::ok()
            }
            101 => {
                let popped = self.out_data.pop_front();
                if self.out_data.is_empty()
                    && let Some(ev) = self.pop_out_data_event
                {
                    let _ = ctx.clear_event(ev);
                }
                self.pop_channel_storage(popped)
            }
            103 => {
                let Some(storage) = ctx
                    .resolve_input_object_any(req, 0)
                    .and_then(|any| any.downcast_ref::<AppletStorage>())
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_OBJECT);
                };
                let Ok(data) = storage.snapshot_bytes() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if self.interactive_in_data.len() >= MAX_APPLET_CHANNEL_ITEMS {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
                self.interactive_in_data.push_back(data);
                if self.interactive_out_data.len() < MAX_APPLET_CHANNEL_ITEMS {
                    let output = if self.applet_id.normalized() == AppletId::SoftwareKeyboard {
                        let (cfg, work_buf) = self.swkbd_config_and_work();
                        build_swkbd_interactive_output(cfg, work_buf)
                    } else {
                        default_offline_applet_output(self.applet_id)
                    };
                    self.interactive_out_data.push_back(output);
                }
                if let Some(ev) = self.pop_interactive_out_data_event {
                    let _ = ctx.signal_event(ev);
                }
                IpcResponse::ok()
            }
            104 => {
                let popped = self.interactive_out_data.pop_front();
                if self.interactive_out_data.is_empty()
                    && let Some(ev) = self.pop_interactive_out_data_event
                {
                    let _ = ctx.clear_event(ev);
                }
                self.pop_channel_storage(popped)
            }
            105 => Self::get_or_create_signaled_event(
                &mut self.pop_out_data_event,
                ctx,
                !self.out_data.is_empty(),
            ),
            106 => Self::get_or_create_signaled_event(
                &mut self.pop_interactive_out_data_event,
                ctx,
                !self.interactive_out_data.is_empty(),
            ),
            110 => IpcResponse::ok_raw(vec![0]),
            120 => {
                let mut raw_out = Vec::with_capacity(8);
                raw_out.extend_from_slice(&(self.applet_id as u32).to_le_bytes());
                raw_out.extend_from_slice(&self.library_applet_mode.to_le_bytes());
                IpcResponse::ok_raw(raw_out)
            }
            160 => IpcResponse::ok_raw(0xDEAD_BEEF_u64.to_le_bytes().to_vec()),
            170 => Self::get_or_create_signaled_event(&mut self.unknown_event, ctx, false),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        for slot in [
            &mut self.state_changed_event,
            &mut self.pop_out_data_event,
            &mut self.pop_interactive_out_data_event,
            &mut self.unknown_event,
        ] {
            if let Some(obj_h) = slot.take() {
                let _ = ctx.release_service_ref(obj_h);
            }
        }
    }
}

/// Horizon OS `am::IStorage` sub-interface owning a bounded byte buffer or transfer-memory handle.
#[derive(Debug, viberden_state::SaveState)]
pub struct AppletStorage {
    service: &'static str,
    data: Arc<Mutex<Vec<u8>>>,
    transfer_handle: Option<KernelObjectHandle>,
}

impl AppletStorage {
    /// Creates an `am::IStorage` backed by `data`.
    #[must_use]
    pub fn from_data(service: &'static str, data: Vec<u8>) -> Self {
        Self {
            service,
            data: Arc::new(Mutex::new(data)),
            transfer_handle: None,
        }
    }

    /// Creates an `am::IStorage` backed by a shared `data` buffer.
    #[must_use]
    pub const fn from_shared_data(service: &'static str, data: Arc<Mutex<Vec<u8>>>) -> Self {
        Self {
            service,
            data,
            transfer_handle: None,
        }
    }

    /// Creates a handle-backed `am::IStorage` (`CreateTransferMemoryStorage` / `CreateHandleStorage`).
    #[must_use]
    pub const fn from_handle(
        service: &'static str,
        data: Arc<Mutex<Vec<u8>>>,
        transfer_handle: KernelObjectHandle,
    ) -> Self {
        Self {
            service,
            data,
            transfer_handle: Some(transfer_handle),
        }
    }

    /// Returns a cloned snapshot of the storage bytes.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, ResultCode> {
        let Ok(guard) = self.data.lock() else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        Ok(guard.clone())
    }
}

impl ServiceHandler for AppletStorage {
    crate::ipc::saved_service!(AppletStorage);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IStorage"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        STORAGE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if self.transfer_handle.is_some() {
                    return IpcResponse::err(AM_INVALID_STORAGE_TYPE);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(StorageAccessor::new(
                        self.service,
                        Arc::clone(&self.data),
                    )))],
                    always_move_handles: false,
                }
            }
            1 => {
                let Some(handle) = self.transfer_handle else {
                    return IpcResponse::err(AM_INVALID_STORAGE_TYPE);
                };
                if let Err(rc) = ctx.acquire_service_ref(handle) {
                    return IpcResponse::err(rc);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        TransferStorageAccessor::new(self.service, Arc::clone(&self.data), handle),
                    ))],
                    always_move_handles: false,
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(handle) = self.transfer_handle.take() {
            let _ = ctx.release_service_ref(handle);
        }
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Horizon OS `am::ITransferStorageAccessor` sub-interface (`GetSize`, `GetHandle`).
#[derive(Debug, viberden_state::SaveState)]
pub struct TransferStorageAccessor {
    service: &'static str,
    data: Arc<Mutex<Vec<u8>>>,
    transfer_handle: KernelObjectHandle,
}

impl TransferStorageAccessor {
    /// Creates an `am::ITransferStorageAccessor` sharing `data` and `transfer_handle`.
    #[must_use]
    pub const fn new(
        service: &'static str,
        data: Arc<Mutex<Vec<u8>>>,
        transfer_handle: KernelObjectHandle,
    ) -> Self {
        Self {
            service,
            data,
            transfer_handle,
        }
    }
}

impl ServiceHandler for TransferStorageAccessor {
    crate::ipc::saved_service!(TransferStorageAccessor);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::ITransferStorageAccessor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        TRANSFER_STORAGE_ACCESSOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let Ok(guard) = self.data.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Ok(size) = i64::try_from(guard.len()) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match req.cmd_id {
            0 => IpcResponse::ok_raw(size.to_le_bytes().to_vec()),
            1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: size.to_le_bytes().to_vec(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::CopyHandle(self.transfer_handle)],
                always_move_handles: false,
            },
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        let _ = ctx.release_service_ref(self.transfer_handle);
    }
}

/// Horizon OS `am::IStorageAccessor` sub-interface (`GetSize`, `Write`, `Read`).
#[derive(Debug, viberden_state::SaveState)]
pub struct StorageAccessor {
    service: &'static str,
    data: Arc<Mutex<Vec<u8>>>,
}

impl StorageAccessor {
    /// Creates an `am::IStorageAccessor` sharing `data`.
    #[must_use]
    pub const fn new(service: &'static str, data: Arc<Mutex<Vec<u8>>>) -> Self {
        Self { service, data }
    }
}

fn checked_storage_range(offset: i64, len: usize, capacity: usize) -> Option<(usize, usize)> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(len)?;
    if end > capacity {
        return None;
    }
    Some((start, end))
}

impl ServiceHandler for StorageAccessor {
    crate::ipc::saved_service!(StorageAccessor);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "am::IStorageAccessor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        STORAGE_ACCESSOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let Ok(guard) = self.data.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Ok(size) = i64::try_from(guard.len()) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(size.to_le_bytes().to_vec())
            }
            10 => {
                let Some(offset) = read_i64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                // `BufferAttr_HipcAutoSelect`: libnx sends both A and X descriptors with size 0 on
                // the inactive descriptor (e.g. A=0, X=data for <= 0x500 B). Prefer non-empty A,
                // then non-empty X, then any present empty descriptor.
                let src = match (req.buffers_a.first(), req.buffers_x.first()) {
                    (Some(a), _) if !a.is_empty() => a.as_slice(),
                    (_, Some(x)) => x.as_slice(),
                    (Some(a), None) => a.as_slice(),
                    (None, None) => return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE),
                };
                let Ok(mut guard) = self.data.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some((start, end)) = checked_storage_range(offset, src.len(), guard.len())
                else {
                    return IpcResponse::err(AM_INVALID_OFFSET);
                };
                let Some(dst) = guard.get_mut(start..end) else {
                    return IpcResponse::err(AM_INVALID_OFFSET);
                };
                dst.copy_from_slice(src);
                IpcResponse::ok()
            }
            11 => {
                let Some(offset) = read_i64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                // `BufferAttr_HipcAutoSelect`: prefer non-empty B, then non-empty C, then any
                // present 0-length descriptor.
                let (use_b, out_len) = match (req.buffer_b_lens.first(), req.buffer_c_lens.first())
                {
                    (Some(&b), _) if b > 0 => (true, b),
                    (_, Some(&c)) => (false, c),
                    (Some(&b), None) => (true, b),
                    (None, None) => return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE),
                };
                let Ok(guard) = self.data.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some((start, end)) = checked_storage_range(offset, out_len, guard.len()) else {
                    return IpcResponse::err(AM_INVALID_OFFSET);
                };
                let Some(slice) = guard.get(start..end) else {
                    return IpcResponse::err(AM_INVALID_OFFSET);
                };
                let payload = slice.to_vec();
                if use_b {
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: vec![(0, payload)],
                        out_buffers_c: Vec::new(),
                        out_objects: Vec::new(),
                        always_move_handles: false,
                    }
                } else {
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: vec![(0, payload)],
                        out_objects: Vec::new(),
                        always_move_handles: false,
                    }
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Valid empty-table sub-interface (`IAudioController`, `IDisplayController`,
/// `ILibraryAppletCreator`, `IDebugFunctions`) that records every request as `Unimplemented`.
#[derive(Debug, viberden_state::SaveState)]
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
    crate::ipc::saved_service!(EmptyAppletSubInterface);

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

fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(f32::from_le_bytes(arr))
}

fn read_i64_le(bytes: &[u8], offset: usize) -> Option<i64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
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
    use crate::services::program_switch::ProgramStart;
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

        // 7. ISelfController unknown cmd 999 -> KERNEL_NOT_IMPLEMENTED.
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                oe_sess,
                &mut mem,
                &build_domain_req(false, &[], CmifDomainCommand::SendMessage, sc_id, 999, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // 8. ICommonStateGetter::GetEventHandle (0) -> persistent owned KEvent (signaled=true due
        //    to initial FocusStateChanged message).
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
            KObject::Event(ev) if ev.signaled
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
        // First ReceiveMessage (1) pops initial FocusStateChanged (15) and clears the system event.
        let first_msg = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, csg_id, 1, &[]),
        );
        assert_eq!(first_msg.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(first_msg.raw_out[..4].try_into().expect("u32")),
            APPLET_MESSAGE_FOCUS_STATE_CHANGED
        );
        assert!(matches!(
            kernel.objects().get(ev_obj1).expect("obj"),
            KObject::Event(ev) if !ev.signaled
        ));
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
        // SetTerminateResult (22) persists termination result cleanly.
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
                    af_id,
                    22,
                    &0x0000_029A_u32.to_le_bytes(),
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().expect("lock").terminate_result, 0x0000_029A);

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

        // Verify remaining empty-table sub-interfaces (1000 Debug), unimplemented DisplayController
        // cmd 0, and unimplemented LibraryAppletCreator cmd 99; AudioController cmd 99 is unimplemented.
        for sub_id in [disp_id, dbg_id] {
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
        let lac_unk = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, lac_id, 99, &[]),
        );
        assert_eq!(lac_unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        let audio_unk = send_domain(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                audio_id,
                99,
                &[],
            ),
        );
        assert_eq!(audio_unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);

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

    #[test]
    fn common_state_getter_cpu_boost_mode_updates_shared_apm_state_and_misc_state_cmds() {
        use crate::services::ServiceSet;
        use crate::services::stubs::{
            DEFAULT_NORMAL_PERF_CONFIG, PERF_CONFIG_FAST_LOAD, PERF_CONFIG_PARTIAL,
        };
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let service_set = ServiceSet::new();
        service_set
            .register_into(router.registry_mut())
            .expect("register defaults");
        let mut mem = MockGuestMem::new();

        let (_gh_oe, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let (_gh_apm, apm_sys_sess) = open_direct_session(&mut kernel, &mut router, "apm:sys");

        // OpenApplicationProxy -> GetCommonStateGetter (0).
        let proxy_resp = send_cmif(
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
                0,
                &[0u8; 8],
            ),
        );
        let proxy_sess = resolve_move_session(&kernel, proxy_resp.move_handles[0]);
        let csg_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let csg_sess = resolve_move_session(&kernel, csg_resp.move_handles[0]);

        // SetCpuBoostMode(FastLoad = 1) -> apm:sys GetCurrentPerformanceConfiguration = Config13.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 66, &1_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let cfg1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            apm_sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(cfg1.raw_out[..4].try_into().expect("u32")),
            PERF_CONFIG_FAST_LOAD
        );

        // SetCpuBoostMode(Partial = 2) -> Config15; Normal (0) -> Config7; invalid (9) rejected.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 66, &2_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let cfg2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            apm_sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(cfg2.raw_out[..4].try_into().expect("u32")),
            PERF_CONFIG_PARTIAL
        );

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 66, &0_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let cfg0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            apm_sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(cfg0.raw_out[..4].try_into().expect("u32")),
            DEFAULT_NORMAL_PERF_CONFIG
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 66, &9_u32.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );

        // GetBootMode (8) -> Normal (0), IsInControllerFirmwareUpdateSection (55) -> false (0),
        // GetSettingsPlatformRegion (300) -> Global (1).
        let boot = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 8, &[]),
        );
        assert_eq!(boot.result, ResultCode::SUCCESS);
        assert_eq!(boot.raw_out[0], 0);

        let fw = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 55, &[]),
        );
        assert_eq!(fw.result, ResultCode::SUCCESS);
        assert_eq!(fw.raw_out[0], 0);

        let region = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 300, &[]),
        );
        assert_eq!(region.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(region.raw_out[..4].try_into().expect("i32")),
            PLATFORM_REGION_GLOBAL
        );

        // IsVrModeEnabled (50) / SetVrModeEnabled (51).
        let vr0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &[]),
        );
        assert_eq!(vr0.raw_out[0], 0);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 51, &[1u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let vr1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &[]),
        );
        assert_eq!(vr1.raw_out[0], 1);

        // GetDefaultDisplayResolutionChangeEvent (61) owns a persistent KEvent released in on_close.
        let ev1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 61, &[]),
        );
        let ev2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 61, &[]),
        );
        let ResolvedHandle::Object(o1) = kernel
            .handle_table()
            .resolve(ev1.copy_handles[0])
            .expect("ev1")
        else {
            panic!("expected event");
        };
        let ResolvedHandle::Object(o2) = kernel
            .handle_table()
            .resolve(ev2.copy_handles[0])
            .expect("ev2")
        else {
            panic!("expected event");
        };
        assert_eq!(o1, o2);
        assert_eq!(kernel.service_ref_count(o1), 1);
        router.reclaim_session(&mut kernel, csg_sess);
        assert_eq!(kernel.service_ref_count(o1), 0);
    }

    #[test]
    fn lock_accessor_self_controller_and_audio_controller_state_transitions() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(AppletState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("appletOE", move || {
                Box::new(ApplicationProxyService::with_state(Arc::clone(&s)))
            })
            .expect("register appletOE");
        let mut mem = MockGuestMem::new();
        let (_gh_oe, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let proxy_resp = send_cmif(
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
                0,
                &[0u8; 8],
            ),
        );
        let proxy_sess = resolve_move_session(&kernel, proxy_resp.move_handles[0]);

        // 1. ILockAccessor via GetHomeButtonReaderLockAccessor (30), GetReaderLockAccessorEx (31),
        //    and GetWriterLockAccessorEx (32).
        let csg_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let csg_sess = resolve_move_session(&kernel, csg_resp.move_handles[0]);
        let lock30_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 30, &[]),
        );
        let lock30 = resolve_move_session(&kernel, lock30_resp.move_handles[0]);
        let lock31 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 31, &1_u32.to_le_bytes()),
        );
        assert_eq!(lock31.result, ResultCode::SUCCESS);
        let lock32 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 32, &2_u32.to_le_bytes()),
        );
        assert_eq!(lock32.result, ResultCode::SUCCESS);

        // Initially unlocked -> IsLocked=false, GetEvent returns signaled KEvent.
        let is_locked0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lock30,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(is_locked0.raw_out[0], 0);
        let ev_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lock30,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        );
        let ResolvedHandle::Object(ev_obj) = kernel
            .handle_table()
            .resolve(ev_resp.copy_handles[0])
            .expect("ev")
        else {
            panic!("expected event");
        };
        assert_eq!(
            kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(true)
        );

        // TryLock(return_handle=1) acquires lock, returns true + handle, and keeps the event signaled.
        let tl1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lock30,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[1u8]),
        );
        assert_eq!(tl1.result, ResultCode::SUCCESS);
        assert_eq!(tl1.raw_out[0], 1);
        assert_eq!(tl1.copy_handles.len(), 1);
        assert_eq!(
            kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(true)
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lock30,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
            )
            .raw_out[0],
            1
        );

        // Second TryLock(return_handle=0) returns false and no handle.
        let tl2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lock30,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[0u8]),
        );
        assert_eq!(tl2.raw_out[0], 0);
        assert_eq!(tl2.copy_handles, []);

        // Unlock re-signals event and clears locked flag; on_close releases service ref.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lock30,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(true)
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lock30,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
            )
            .raw_out[0],
            0
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lock30,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        router.reclaim_session(&mut kernel, lock30);
        assert_eq!(kernel.service_ref_count(ev_obj), 0);

        // 2. ISelfController idle-time extension (62/63) and auto-sleep disabled (68/69).
        let sc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        let sc_sess = resolve_move_session(&kernel, sc_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 62, &2_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let idle = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 63, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(idle.raw_out[..4].try_into().expect("u32")),
            2
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 62, &3_u32.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 69, &[]),
            )
            .raw_out[0],
            0
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 68, &[1u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 69, &[]),
            )
            .raw_out[0],
            1
        );

        // 3. IAudioController (cmds 0..=4) persistence, clamping, and NaN rejection.
        let audio_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        );
        let audio_sess = resolve_move_session(&kernel, audio_resp.move_handles[0]);
        let mut vol_in = Vec::new();
        vol_in.extend_from_slice(&1.5_f32.to_le_bytes()); // clamped to 1.0
        vol_in.extend_from_slice(&(-0.5_f32).to_le_bytes()); // clamped to 0.0
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                audio_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &vol_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mv = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            audio_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(
            f32::from_le_bytes(mv.raw_out[..4].try_into().expect("f32")).to_bits(),
            1.0_f32.to_bits()
        );
        let lv = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            audio_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(lv.result, ResultCode::SUCCESS);
        assert_eq!(
            f32::from_le_bytes(lv.raw_out[..4].try_into().expect("f32")).to_bits(),
            0.0_f32.to_bits()
        );
        // Set non-zero library volume and verify GetLibraryAppletExpectedMasterVolume (2).
        let mut vol_in2 = Vec::new();
        vol_in2.extend_from_slice(&0.4_f32.to_le_bytes());
        vol_in2.extend_from_slice(&0.6_f32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                audio_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &vol_in2),
            )
            .result,
            ResultCode::SUCCESS
        );
        let lv2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            audio_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(lv2.result, ResultCode::SUCCESS);
        assert_eq!(
            f32::from_le_bytes(lv2.raw_out[..4].try_into().expect("f32")).to_bits(),
            0.6_f32.to_bits()
        );

        let mut chg_in = [0u8; 16];
        chg_in[0..4].copy_from_slice(&0.5_f32.to_le_bytes());
        chg_in[8..16].copy_from_slice(&50_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                audio_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &chg_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mv2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            audio_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(
            f32::from_le_bytes(mv2.raw_out[..4].try_into().expect("f32")).to_bits(),
            0.5_f32.to_bits()
        );
        assert_eq!(state.lock().expect("lock").volume_fade_time_ns, 50);

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                audio_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &0.75_f32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            state
                .lock()
                .expect("lock")
                .transparent_volume_rate
                .to_bits(),
            0.75_f32.to_bits()
        );

        // NaN rejected on all volume setters.
        let mut nan_pair = Vec::new();
        nan_pair.extend_from_slice(&f32::NAN.to_le_bytes());
        nan_pair.extend_from_slice(&0.5_f32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                audio_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &nan_pair),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        let mut nan_chg = [0u8; 16];
        nan_chg[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                audio_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &nan_chg),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                audio_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &f32::NAN.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
    }

    fn build_domain_req_with_in_objects(
        object_id: u32,
        cmd_id: u32,
        raw_in: &[u8],
        in_objects: &[u32],
    ) -> [u8; IPC_BUFFER_SIZE] {
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let unaligned = 2usize;
        let aligned = 4usize;
        let mut cur = aligned;
        let payload_size = u16::try_from(16 + raw_in.len()).expect("payload_size");
        let dh = CmifDomainInHeader {
            command: CmifDomainCommand::SendMessage,
            input_object_count: u8::try_from(in_objects.len()).expect("in_obj_count"),
            data_payload_size: payload_size,
            object_id,
        }
        .encode();
        buf[cur * 4..cur * 4 + 16].copy_from_slice(&dh);
        cur += 4;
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
        for &in_obj in in_objects {
            write_word(&mut buf, cur, in_obj);
            cur += 1;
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
            enable_handle_descriptor: false,
        }
        .encode();
        write_word(&mut buf, 0, hdr[0]);
        write_word(&mut buf, 1, hdr[1]);
        buf
    }

    #[test]
    fn storage_accessor_bounds_and_application_functions_lifo_channel_and_events() {
        use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX};
        use crate::services::test_harness::{
            BUF_A0_VA, BUF_B0_VA, BUF_C0_VA, BUF_X0_VA, resolve_move_session,
        };

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(AppletState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("appletOE", move || {
                Box::new(ApplicationProxyService::with_state(Arc::clone(&s)))
            })
            .expect("register appletOE");
        let mut mem = MockGuestMem::new();

        // --- Part A: Plain session testing IStorage / IStorageAccessor (A/X write, B/C read, bounds) ---
        let (_gh_oe, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let proxy_resp = send_cmif(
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
                0,
                &[0u8; 8],
            ),
        );
        let proxy_sess = resolve_move_session(&kernel, proxy_resp.move_handles[0]);
        let lac_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        let lac_sess = resolve_move_session(&kernel, lac_resp.move_handles[0]);

        // Exact cap constant & boundary: MAX_APPLET_STORAGE_BYTES (16 MiB) succeeds, +1 rejected.
        assert_eq!(MAX_APPLET_STORAGE_BYTES, 0x0100_0000);
        let max_st = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                10,
                &i64::try_from(MAX_APPLET_STORAGE_BYTES)
                    .expect("i64")
                    .to_le_bytes(),
            ),
        );
        assert_eq!(max_st.result, ResultCode::SUCCESS);

        // CreateStorage rejects <= 0 and > 16 MiB.
        for bad_size in [
            0_i64,
            -1_i64,
            i64::try_from(MAX_APPLET_STORAGE_BYTES).expect("i64") + 1,
        ] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    lac_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &bad_size.to_le_bytes()),
                )
                .result,
                ResultCode::KERNEL_INVALID_SIZE
            );
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lac_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // Create 16-byte storage -> Open -> GetSize -> Write(A & X) -> Read(B & C) + OOB checks.
        let st_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &16_i64.to_le_bytes()),
        );
        assert_eq!(st_resp.result, ResultCode::SUCCESS);
        let st_sess = resolve_move_session(&kernel, st_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            AM_INVALID_STORAGE_TYPE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        let acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            st_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let acc_sess = resolve_move_session(&kernel, acc_resp.move_handles[0]);
        let size_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(
            i64::from_le_bytes(size_resp.raw_out[..8].try_into().expect("i64")),
            16
        );

        // Write via Buffer A at offset 0 (8 bytes) and Buffer X at offset 8 (8 bytes).
        mem.write_raw(BUF_A0_VA, b"HELLO_AM");
        let desc_a = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 8,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &desc_a, &[], &[], 10, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        mem.write_raw(BUF_X0_VA, b"STORAGE!");
        let desc_x = [BufferDescriptorX {
            address: BUF_X0_VA,
            size: 8,
            counter: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &desc_x, &[], &[], &[], 10, &8_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Read back via Buffer B (full 16 bytes) and Buffer C (slice at offset 6, len 6).
        let desc_b = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &desc_b, &[], 11, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(&mem.read_raw(BUF_B0_VA, 16), b"HELLO_AMSTORAGE!");

        let desc_c = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 6,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &desc_c, 11, &6_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(&mem.read_raw(BUF_C0_VA, 6), b"AMSTOR");

        // HipcAutoSelect dual-descriptor cases:
        // (1) Write with (A=0, X=data) selects X; (2) Write with (A=data, X=0) selects A.
        let empty_a = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 0,
            flags: 0,
        }];
        let empty_x = [BufferDescriptorX {
            address: BUF_X0_VA,
            size: 0,
            counter: 0,
        }];
        mem.write_raw(BUF_X0_VA, b"AUTO_X!!");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &desc_x,
                    &empty_a,
                    &[],
                    &[],
                    10,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        mem.write_raw(BUF_A0_VA, b"AUTO_A!!");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &empty_x,
                    &desc_a,
                    &[],
                    &[],
                    10,
                    &8_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        // Zero-length AutoSelect writes: (A=0, X=0), (A=0, X=None), and (A=None, X=0) succeed.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &empty_x,
                    &empty_a,
                    &[],
                    &[],
                    10,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &empty_a,
                    &[],
                    &[],
                    10,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &empty_x,
                    &[],
                    &[],
                    &[],
                    10,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );

        // (3) Read with (B=0, C=len) selects C; (4) Read with (B=len, C=0) selects B.
        let empty_b = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0,
            flags: 0,
        }];
        let empty_c = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 0,
        }];
        let recv_c_eight = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 8,
        }];
        mem.write_raw(BUF_C0_VA, &[0u8; 8]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &empty_b,
                    &recv_c_eight,
                    11,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(&mem.read_raw(BUF_C0_VA, 8), b"AUTO_X!!");

        let map_alias_out_eight = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 8,
            flags: 0,
        }];
        mem.write_raw(BUF_B0_VA, &[0u8; 8]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &map_alias_out_eight,
                    &empty_c,
                    11,
                    &8_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(&mem.read_raw(BUF_B0_VA, 8), b"AUTO_A!!");

        // Zero-length AutoSelect reads: (B=0, C=0), (B=0, C=None), and (B=None, C=0) succeed.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &empty_b,
                    &empty_c,
                    11,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &empty_b,
                    &[],
                    11,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &empty_c,
                    11,
                    &0_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );

        // OOB, negative offset, overflow, missing buffer, and unknown cmd rejected cleanly.
        for bad_off in [-1_i64, 9_i64, i64::MAX] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_sess,
                    &mut mem,
                    &build_cmif_req(
                        false,
                        &[],
                        &[],
                        &desc_a,
                        &[],
                        &[],
                        10,
                        &bad_off.to_le_bytes()
                    ),
                )
                .result,
                AM_INVALID_OFFSET
            );
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_sess,
                    &mut mem,
                    &build_cmif_req(
                        false,
                        &[],
                        &[],
                        &[],
                        &desc_b,
                        &[],
                        11,
                        &bad_off.to_le_bytes()
                    ),
                )
                .result,
                AM_INVALID_OFFSET
            );
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::HIPC_INVALID_MESSAGE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::HIPC_INVALID_MESSAGE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // --- Part B: IApplicationFunctions commands, 4 owned events, and LIFO user channel ---
        let (_gh_dom, dom_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let conv = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_control_req(0),
        );
        assert_eq!(conv.result, ResultCode::SUCCESS);
        let root_id = u32::from_le_bytes(conv.raw_out[..4].try_into().expect("u32"));
        let dom_proxy_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                CmifDomainCommand::SendMessage,
                root_id,
                0,
                &[0u8; 8],
            ),
        )
        .domain_out_ids[0];
        let dom_lac_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_proxy_id,
                11,
                &[],
            ),
        )
        .domain_out_ids[0];
        let dom_af_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_proxy_id,
                20,
                &[],
            ),
        )
        .domain_out_ids[0];

        // GetDesiredLanguage (21) -> LANG_EN_US; GetPreviousProgramIndex (123) -> -1.
        let lang = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_af_id,
                21,
                &[],
            ),
        );
        assert_eq!(lang.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(lang.raw_out[..8].try_into().expect("u64")),
            LANG_EN_US
        );
        let prev_idx = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_af_id,
                123,
                &[],
            ),
        );
        assert_eq!(prev_idx.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(prev_idx.raw_out[..4].try_into().expect("i32")),
            -1
        );

        // 4 system events (130, 140, 150, 160) return distinct owned KEvents released on close.
        let mut ev_objs = Vec::new();
        for ev_cmd in [130_u32, 140, 150, 160] {
            let er = send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    ev_cmd,
                    &[],
                ),
            );
            assert_eq!(er.result, ResultCode::SUCCESS);
            let ResolvedHandle::Object(oh) = kernel
                .handle_table()
                .resolve(er.copy_handles[0])
                .expect("ev")
            else {
                panic!("expected event");
            };
            assert_eq!(kernel.service_ref_count(oh), 1);
            ev_objs.push(oh);
        }

        // Empty channels return AM_NO_DATA_IN_CHANNEL (0x480); invalid launch kind rejected.
        for pop_cmd in [141_u32, 151] {
            let empty = send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    pop_cmd,
                    &[],
                ),
            );
            assert_eq!(empty.result, ResultCode::AM_NO_DATA_IN_CHANNEL);
            assert_eq!(empty.result.raw(), 0x480);
        }
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    1,
                    &1_u32.to_le_bytes(),
                ),
            )
            .result,
            ResultCode::AM_NO_DATA_IN_CHANNEL
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    1,
                    &2_u32.to_le_bytes(),
                ),
            )
            .result,
            ResultCode::AM_NO_DATA_IN_CHANNEL
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    1,
                    &99_u32.to_le_bytes(),
                ),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );

        // Seed friend invitation (141) and notification (151) channels and pop them.
        {
            let mut guard = state.lock().expect("lock");
            guard.friend_invitation_channel.push(b"INVITE".to_vec());
            guard.notification_channel.push(b"NOTIFY".to_vec());
        }
        for pop_cmd in [141_u32, 151] {
            let popped = send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    pop_cmd,
                    &[],
                ),
            );
            assert_eq!(popped.result, ResultCode::SUCCESS);
            assert_eq!(popped.domain_out_ids.len(), 1);
        }

        // Create two storages in domain, push via UnpopToUserChannel (122), pop in LIFO order (1).
        let s1_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_lac_id,
                10,
                &4_i64.to_le_bytes(),
            ),
        )
        .domain_out_ids[0];
        let s2_id = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_lac_id,
                10,
                &8_i64.to_le_bytes(),
            ),
        )
        .domain_out_ids[0];

        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req_with_in_objects(dom_af_id, 122, &[], &[s1_id]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req_with_in_objects(dom_af_id, 122, &[], &[s2_id]),
            )
            .result,
            ResultCode::SUCCESS
        );
        // Non-storage input object fails closed with CMIF_INVALID_IN_OBJECT.
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req_with_in_objects(dom_af_id, 122, &[], &[dom_lac_id]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_OBJECT
        );

        // First PopLaunchParameter(UserChannel) returns s2 (size 8), second returns s1 (size 4).
        let pop1 = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_af_id,
                1,
                &1_u32.to_le_bytes(),
            ),
        );
        assert_eq!(pop1.result, ResultCode::SUCCESS);
        let pop1_acc = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                pop1.domain_out_ids[0],
                0,
                &[],
            ),
        )
        .domain_out_ids[0];
        let pop1_sz = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, pop1_acc, 0, &[]),
        );
        assert_eq!(
            i64::from_le_bytes(pop1_sz.raw_out[..8].try_into().expect("i64")),
            8
        );

        let pop2 = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                dom_af_id,
                1,
                &1_u32.to_le_bytes(),
            ),
        );
        let pop2_acc = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(
                false,
                &[],
                CmifDomainCommand::SendMessage,
                pop2.domain_out_ids[0],
                0,
                &[],
            ),
        )
        .domain_out_ids[0];
        let pop2_sz = send_domain(
            &mut router,
            &mut kernel,
            caller,
            dom_sess,
            &mut mem,
            &build_domain_req(false, &[], CmifDomainCommand::SendMessage, pop2_acc, 0, &[]),
        );
        assert_eq!(
            i64::from_le_bytes(pop2_sz.raw_out[..8].try_into().expect("i64")),
            4
        );

        // Unpop + ClearUserChannel (121) empties stack.
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req_with_in_objects(dom_af_id, 122, &[], &[s1_id]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    121,
                    &[]
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req(
                    false,
                    &[],
                    CmifDomainCommand::SendMessage,
                    dom_af_id,
                    1,
                    &1_u32.to_le_bytes(),
                ),
            )
            .result,
            ResultCode::AM_NO_DATA_IN_CHANNEL
        );

        // Channel capacity cap enforced.
        {
            let mut guard = state.lock().expect("lock");
            for _ in 0..MAX_APPLET_CHANNEL_ITEMS {
                guard.user_channel.push(vec![0u8; 1]);
            }
        }
        assert_eq!(
            send_domain(
                &mut router,
                &mut kernel,
                caller,
                dom_sess,
                &mut mem,
                &build_domain_req_with_in_objects(dom_af_id, 122, &[], &[s1_id]),
            )
            .result,
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );

        // Closing domain session releases all 4 owned KEvents on IApplicationFunctions.
        router.reclaim_session(&mut kernel, dom_sess);
        for oh in ev_objs {
            assert_eq!(kernel.service_ref_count(oh), 0);
        }
    }

    #[test]
    fn self_controller_restart_message_and_accumulated_suspended_tick_cmds() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let state = Arc::new(Mutex::new(AppletState::new()));
        let mut reg = crate::ipc::ServiceRegistry::new();
        let oe_state = Arc::clone(&state);
        reg.register("appletOE", move || {
            Box::new(ApplicationProxyService::with_state(Arc::clone(&oe_state)))
        })
        .expect("register appletOE");
        let mut router = IpcRouter::with_registry_and_sd(
            reg,
            Box::new(crate::services::sd_fs::MemorySdFs::new()),
        )
        .expect("router");
        let mut mem = MockGuestMem::new();
        let (_oe_gh, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let proxy_resp = send_cmif(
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
                0,
                &0_u64.to_le_bytes(),
            ),
        );
        assert_eq!(proxy_resp.result, ResultCode::SUCCESS);
        let proxy = resolve_move_session(&kernel, proxy_resp.move_handles[0]);

        let sc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(sc_resp.result, ResultCode::SUCCESS);
        let sc = resolve_move_session(&kernel, sc_resp.move_handles[0]);

        // Cmd 14: SetRestartMessageEnabled rejects empty input (via domain framing with exact 0-byte raw_in)
        // and persists bool on valid 1-byte input.
        let mut exact_empty = build_cmif_req(false, &[], &[], &[], &[], &[], 14, &[]);
        // Trim CMIF post-pad words: header at word 0..2, 2 pre-pad words, 4-word SFCI header -> data_words = 6.
        let w1 = u32::from_le_bytes([
            exact_empty[4],
            exact_empty[5],
            exact_empty[6],
            exact_empty[7],
        ]);
        let trimmed_w1 = (w1 & !0x3FF) | 6;
        exact_empty[4..8].copy_from_slice(&trimmed_w1.to_le_bytes());
        let r_bad = send_cmif(&mut router, &mut kernel, caller, sc, &mut mem, &exact_empty);
        assert_eq!(r_bad.result, ResultCode::CMIF_INVALID_IN_RAW_SIZE);

        let r_on = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 14, &[1]),
        );
        assert_eq!(r_on.result, ResultCode::SUCCESS);
        assert!(
            state
                .lock()
                .expect("lock")
                .notifications
                .restart_message_enabled
        );

        let r_off = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 14, &[0]),
        );
        assert_eq!(r_off.result, ResultCode::SUCCESS);
        assert!(
            !state
                .lock()
                .expect("lock")
                .notifications
                .restart_message_enabled
        );

        // Cmd 90: GetAccumulatedSuspendedTickValue returns 0u64.
        let r_tick = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 90, &[]),
        );
        assert_eq!(r_tick.result, ResultCode::SUCCESS);
        assert_eq!(&r_tick.raw_out[..8], &0_u64.to_le_bytes());

        // Cmd 91 (0x5b): GetAccumulatedSuspendedTickChangedEvent returns persistent KEvent
        // reused across calls and released on session close.
        let ev1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 91, &[]),
        );
        assert_eq!(ev1.result, ResultCode::SUCCESS);
        let ev2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 91, &[]),
        );
        assert_eq!(ev2.result, ResultCode::SUCCESS);
        let obj1 = kernel
            .handle_table()
            .resolve_without_pseudo(ev1.copy_handles[0])
            .expect("ev1");
        let obj2 = kernel
            .handle_table()
            .resolve_without_pseudo(ev2.copy_handles[0])
            .expect("ev2");
        assert_eq!(obj1, obj2);
        assert_eq!(kernel.service_ref_count(obj1), 1);

        router.reclaim_session(&mut kernel, sc);
        assert_eq!(kernel.service_ref_count(obj1), 0);
    }

    fn setup_applet_csg_test() -> (
        KernelState,
        KernelObjectHandle,
        Arc<Mutex<AppletState>>,
        IpcRouter,
        MockGuestMem,
        KernelObjectHandle,
    ) {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let state = Arc::new(Mutex::new(AppletState::new()));
        let mut reg = crate::ipc::ServiceRegistry::new();
        let oe_state = Arc::clone(&state);
        reg.register("appletOE", move || {
            Box::new(ApplicationProxyService::with_state(Arc::clone(&oe_state)))
        })
        .expect("register appletOE");
        let mut router = IpcRouter::with_registry_and_sd(
            reg,
            Box::new(crate::services::sd_fs::MemorySdFs::new()),
        )
        .expect("router");
        let mut mem = MockGuestMem::new();
        let (_oe_gh, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let proxy_resp = send_cmif(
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
                0,
                &0_u64.to_le_bytes(),
            ),
        );
        assert_eq!(proxy_resp.result, ResultCode::SUCCESS);
        let proxy = resolve_move_session(&kernel, proxy_resp.move_handles[0]);
        (kernel, caller, state, router, mem, proxy)
    }

    #[test]
    fn common_state_getter_sleep_lock_and_hdcp_events_lifecycle() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller, state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let csg_req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let csg1_h =
            send_cmif(&mut router, &mut kernel, caller, proxy, &mut mem, &csg_req).move_handles[0];
        let csg1 = resolve_move_session(&kernel, csg1_h);
        let csg2_h =
            send_cmif(&mut router, &mut kernel, caller, proxy, &mut mem, &csg_req).move_handles[0];
        let csg2 = resolve_move_session(&kernel, csg2_h);

        let call = |r: &mut IpcRouter,
                    k: &mut KernelState,
                    m: &mut MockGuestMem,
                    sess: KernelObjectHandle,
                    cmd: u32| {
            send_cmif(
                r,
                k,
                caller,
                sess,
                m,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            )
        };

        // Cmd 10 before cmd 13 -> event created initially signaled.
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, csg1, 10).result,
            ResultCode::SUCCESS
        );
        assert!(state.lock().expect("lock").sleep_lock_acquired);

        let ev_a = call(&mut router, &mut kernel, &mut mem, csg1, 13);
        let ev_a2 = call(&mut router, &mut kernel, &mut mem, csg1, 13);
        let ev_b = call(&mut router, &mut kernel, &mut mem, csg2, 13);
        assert_eq!(ev_a.result, ResultCode::SUCCESS);
        let sl_obj = kernel
            .handle_table()
            .resolve_without_pseudo(ev_a.copy_handles[0])
            .expect("sl_obj");
        assert_eq!(
            kernel
                .handle_table()
                .resolve_without_pseudo(ev_a2.copy_handles[0])
                .expect("sl_a2"),
            sl_obj
        );
        assert_eq!(
            kernel
                .handle_table()
                .resolve_without_pseudo(ev_b.copy_handles[0])
                .expect("sl_b"),
            sl_obj
        );
        assert_eq!(
            kernel.objects().get(sl_obj).expect("ev").is_signaled(),
            Some(true)
        );

        // Cmd 11 clears sleep lock + event; cmd 10 re-signals; cmd 12 clears transiently.
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, csg1, 11).result,
            ResultCode::SUCCESS
        );
        assert!(!state.lock().expect("lock").sleep_lock_acquired);
        assert_eq!(
            kernel.objects().get(sl_obj).expect("ev").is_signaled(),
            Some(false)
        );

        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, csg1, 10).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            kernel.objects().get(sl_obj).expect("ev").is_signaled(),
            Some(true)
        );

        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, csg1, 12).result,
            ResultCode::SUCCESS
        );
        assert!(!state.lock().expect("lock").sleep_lock_acquired);
        assert_eq!(
            kernel.objects().get(sl_obj).expect("ev").is_signaled(),
            Some(false)
        );

        // Cmd 62 (GetHdcpAuthenticationState == 1) and Cmd 63 (shared event, initially unsignaled).
        let hdcp_state = call(&mut router, &mut kernel, &mut mem, csg1, 62);
        assert_eq!(hdcp_state.result, ResultCode::SUCCESS);
        assert_eq!(&hdcp_state.raw_out[..4], &1_i32.to_le_bytes());

        let hdcp_ev1 = call(&mut router, &mut kernel, &mut mem, csg1, 63);
        let hdcp_ev2 = call(&mut router, &mut kernel, &mut mem, csg2, 63);
        let hdcp_obj = kernel
            .handle_table()
            .resolve_without_pseudo(hdcp_ev1.copy_handles[0])
            .expect("hdcp_obj");
        assert_eq!(
            kernel
                .handle_table()
                .resolve_without_pseudo(hdcp_ev2.copy_handles[0])
                .expect("hdcp2"),
            hdcp_obj
        );
        assert_eq!(
            kernel.objects().get(hdcp_obj).expect("ev").is_signaled(),
            Some(false)
        );

        // Reclaiming csg1 keeps refcount == 1 while csg2 holds both events; reclaiming csg2 drops to 0.
        router.reclaim_session(&mut kernel, csg1);
        assert_eq!(kernel.service_ref_count(sl_obj), 1);
        assert_eq!(kernel.service_ref_count(hdcp_obj), 1);
        router.reclaim_session(&mut kernel, csg2);
        assert_eq!(kernel.service_ref_count(sl_obj), 0);
        assert_eq!(kernel.service_ref_count(hdcp_obj), 0);
    }

    #[test]
    fn common_state_getter_display_vr_history_and_exit_to_library_applet() {
        use crate::services::test_harness::{BUF_B0_VA, resolve_move_session};

        let (mut kernel, caller, state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let csg_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let csg = resolve_move_session(&kernel, csg_resp.move_handles[0]);

        let build_exact_empty = |cmd_id: u32| {
            let mut buf = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, &[]);
            let w1 = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
            buf[4..8].copy_from_slice(&((w1 & !0x3FF) | 6).to_le_bytes());
            buf
        };
        let call =
            |r: &mut IpcRouter, k: &mut KernelState, m: &mut MockGuestMem, cmd: u32, raw: &[u8]| {
                send_cmif(
                    r,
                    k,
                    caller,
                    csg,
                    m,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw),
                )
            };

        // Cmd 52 (SetLcdBacklightOffEnabled): fail-closed on empty, stores bool otherwise.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg,
                &mut mem,
                &build_exact_empty(52)
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 52, &[1]).result,
            ResultCode::SUCCESS
        );
        assert!(state.lock().expect("lock").lcd_backlight_off_enabled);
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 52, &[0]).result,
            ResultCode::SUCCESS
        );
        assert!(!state.lock().expect("lock").lcd_backlight_off_enabled);

        // Cmd 53 / 54 (BeginVrModeEx / EndVrModeEx) + Cmd 50 (IsVrModeEnabled).
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 53, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 50, &[]).raw_out[0],
            1
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 54, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 50, &[]).raw_out[0],
            0
        );

        // Cmd 68 (GetBuiltInDisplayType == 0) & Cmd 200 (GetOperationModeSystemInfo == 0).
        let disp = call(&mut router, &mut kernel, &mut mem, 68, &[]);
        assert_eq!(disp.result, ResultCode::SUCCESS);
        assert_eq!(&disp.raw_out[..4], &0_i32.to_le_bytes());
        let sys_info = call(&mut router, &mut kernel, &mut mem, 200, &[]);
        assert_eq!(sys_info.result, ResultCode::SUCCESS);
        assert_eq!(&sys_info.raw_out[..4], &0_u32.to_le_bytes());

        // Cmd 100 (SetHandlingHomeButtonShortPressedEnabled): fail-closed on empty, stores !enabled.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg,
                &mut mem,
                &build_exact_empty(100)
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 100, &[0]).result,
            ResultCode::SUCCESS
        );
        assert!(
            state
                .lock()
                .expect("lock")
                .home_button_short_pressed_blocked
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 100, &[1]).result,
            ResultCode::SUCCESS
        );
        assert!(
            !state
                .lock()
                .expect("lock")
                .home_button_short_pressed_blocked
        );

        // Cmd 120 (GetAppletLaunchedHistory): buffer < 4 B -> count=0; >= 4 B -> count=1 + Application.
        let h_empty = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[crate::ipc::wire::BufferDescriptorABW {
                    address: BUF_B0_VA,
                    size: 3,
                    flags: 0,
                }],
                &[],
                120,
                &[],
            ),
        );
        assert_eq!(h_empty.result, ResultCode::SUCCESS);
        assert_eq!(&h_empty.raw_out[..4], &0_i32.to_le_bytes());

        mem.write_raw(BUF_B0_VA, &[0xFF; 8]);
        let h_ok = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            csg,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[crate::ipc::wire::BufferDescriptorABW {
                    address: BUF_B0_VA,
                    size: 4,
                    flags: 0,
                }],
                &[],
                120,
                &[],
            ),
        );
        assert_eq!(h_ok.result, ResultCode::SUCCESS);
        assert_eq!(&h_ok.raw_out[..4], &1_i32.to_le_bytes());
        assert_eq!(
            mem.read_raw(BUF_B0_VA, 4),
            APPLET_ID_APPLICATION.to_le_bytes()
        );

        // Cmd 900 (0x384, SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled).
        assert!(
            !state
                .lock()
                .expect("lock")
                .request_exit_to_library_applet_at_execute_next_program_enabled
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 900, &[]).result,
            ResultCode::SUCCESS
        );
        assert!(
            state
                .lock()
                .expect("lock")
                .request_exit_to_library_applet_at_execute_next_program_enabled
        );

        // Cmd 1000 / 1001 / 1002 (BeginVrMode3d / EndVrMode3d / IsVrModeEnabled3d).
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 1002, &[]).raw_out[0],
            0
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 1000, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 1002, &[]).raw_out[0],
            1
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 1001, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut router, &mut kernel, &mut mem, 1002, &[]).raw_out[0],
            0
        );
    }

    #[test]
    fn library_applet_creator_and_offline_applets() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller, _state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let lac_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        let lac_sess = resolve_move_session(&kernel, lac_resp.move_handles[0]);

        let cases: [(u32, usize); 8] = [
            (AppletId::Error as u32, 0x1000),
            (AppletId::SoftwareKeyboard as u32, 0x7D8),
            (AppletId::ProfileSelect as u32, 0x18),
            (AppletId::Controller as u32, 0xC),
            (AppletId::Web as u32, 0x1010),
            (AppletId::MiiEdit as u32, 0x20),
            (AppletId::Shop as u32, 0x1010),
            (AppletId::LoginShare as u32, 0x1010),
        ];
        for (idx, (applet_id, expected_out_len)) in cases.iter().enumerate() {
            let mut raw = Vec::new();
            raw.extend_from_slice(&applet_id.to_le_bytes());
            raw.extend_from_slice(&0_u32.to_le_bytes());
            let cmd = if idx % 2 == 0 { 0 } else { 3 };
            if cmd == 3 {
                raw.extend_from_slice(&42_u64.to_le_bytes());
            }
            let acc_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lac_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &raw),
            );
            assert_eq!(acc_resp.result, ResultCode::SUCCESS);
            let acc_sess = resolve_move_session(&kernel, acc_resp.move_handles[0]);

            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
                )
                .raw_out
                .first()
                .copied(),
                Some(0)
            );
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
                )
                .raw_out
                .first()
                .copied(),
                Some(1)
            );
            let pop_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
            );
            assert_eq!(pop_resp.result, ResultCode::SUCCESS);
            let out_st = resolve_move_session(&kernel, pop_resp.move_handles[0]);
            let out_acc_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                out_st,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            );
            let out_acc = resolve_move_session(&kernel, out_acc_resp.move_handles[0]);
            let sz_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                out_acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            );
            assert_eq!(
                sz_resp.raw_out.get(0..8),
                Some(
                    i64::try_from(*expected_out_len)
                        .unwrap()
                        .to_le_bytes()
                        .as_slice()
                )
            );
            router.reclaim_session(&mut kernel, acc_sess);
        }
    }

    #[test]
    fn library_applet_accessor_lifecycle_and_events() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller, _state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let lac_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        let lac_sess = resolve_move_session(&kernel, lac_resp.move_handles[0]);
        let mut raw = Vec::new();
        raw.extend_from_slice(&(AppletId::SoftwareKeyboard as u32).to_le_bytes());
        raw.extend_from_slice(&0_u32.to_le_bytes());
        let acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &raw),
        );
        let acc_sess = resolve_move_session(&kernel, acc_resp.move_handles[0]);

        for ev_cmd in [0_u32, 105, 106, 170] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], ev_cmd, &[]),
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(r.copy_handles.len(), 1);
        }
        let info = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 120, &[]),
        );
        assert_eq!(
            info.raw_out.get(0..4),
            Some((AppletId::SoftwareKeyboard as u32).to_le_bytes().as_slice())
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 160, &[]),
            )
            .raw_out
            .get(0..8),
            Some(0xDEAD_BEEF_u64.to_le_bytes().as_slice())
        );
        for cmd_ok in [20_u32, 25, 30, 60, 90, 110, 150] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd_ok, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn transfer_memory_storage_and_accessor() {
        use crate::kernel_objects::{KObject, KTransferMemory};
        use crate::memory_types::MemoryPermission;
        use crate::services::test_harness::{BUF_A0_VA, BUF_B0_VA, resolve_move_session};
        use viberden_types::ByteLen;

        let (mut kernel, caller, _state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let lac_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        let lac_sess = resolve_move_session(&kernel, lac_resp.move_handles[0]);

        // Passing a KEvent instead of KTransferMemory must fail for both cmd 11 and cmd 12.
        let ev_obj = kernel
            .create_event_object(false)
            .expect("event placeholder");
        let ev_gh = kernel.insert_ipc_handle(ev_obj).expect("insert_ipc_handle");
        let mut raw_tmem = Vec::new();
        raw_tmem.extend_from_slice(&1_u64.to_le_bytes());
        raw_tmem.extend_from_slice(&4096_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lac_sess,
                &mut mem,
                &build_cmif_req(false, &[ev_gh.raw()], &[], &[], &[], &[], 11, &raw_tmem),
            )
            .result,
            ResultCode::KERNEL_INVALID_HANDLE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lac_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[ev_gh.raw()],
                    &[],
                    &[],
                    &[],
                    &[],
                    12,
                    &4096_i64.to_le_bytes()
                ),
            )
            .result,
            ResultCode::KERNEL_INVALID_HANDLE
        );

        // Real KTransferMemory with initial guest bytes.
        mem.write_raw(BUF_A0_VA, b"TMEM_INIT");
        let tmem_obj = kernel
            .objects_mut()
            .insert(KObject::TransferMemory(KTransferMemory {
                address: viberden_types::GuestVAddr::new(BUF_A0_VA),
                size: ByteLen::new(4096),
                permission: MemoryPermission::READ_WRITE,
            }))
            .expect("insert KTransferMemory");
        let tmem_gh = kernel
            .insert_ipc_handle(tmem_obj)
            .expect("insert_ipc_handle");

        // cmd 11 (CreateTransferMemoryStorage): reads initial bytes, accepts Open (0), rejects OpenTransferStorage (1).
        let tmem_st_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac_sess,
            &mut mem,
            &build_cmif_req(false, &[tmem_gh.raw()], &[], &[], &[], &[], 11, &raw_tmem),
        );
        assert_eq!(tmem_st_resp.result, ResultCode::SUCCESS);
        let tmem_st_sess = resolve_move_session(&kernel, tmem_st_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tmem_st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            AM_INVALID_STORAGE_TYPE
        );
        let open_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tmem_st_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(open_acc_resp.result, ResultCode::SUCCESS);
        let open_acc_sess = resolve_move_session(&kernel, open_acc_resp.move_handles[0]);
        let desc_b = [crate::ipc::wire::BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 9,
            flags: 0,
        }];
        let read_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            open_acc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc_b, &[], 11, &0_i64.to_le_bytes()),
        );
        assert_eq!(read_resp.result, ResultCode::SUCCESS);
        assert_eq!(&mem.read_raw(BUF_B0_VA, 9), b"TMEM_INIT");

        // cmd 12 (CreateHandleStorage): rejects size > tmem.size without leaking service_ref.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lac_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[tmem_gh.raw()],
                    &[],
                    &[],
                    &[],
                    &[],
                    12,
                    &8192_i64.to_le_bytes(),
                ),
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );
        assert_eq!(kernel.service_ref_count(tmem_obj), 0);

        // cmd 12 (CreateHandleStorage): rejects Open (0), retains ref, accepts OpenTransferStorage (1).
        let h_st_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[tmem_gh.raw()],
                &[],
                &[],
                &[],
                &[],
                12,
                &4096_i64.to_le_bytes(),
            ),
        );
        assert_eq!(h_st_resp.result, ResultCode::SUCCESS);
        assert_eq!(kernel.service_ref_count(tmem_obj), 1);
        let h_st_sess = resolve_move_session(&kernel, h_st_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                h_st_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            AM_INVALID_STORAGE_TYPE
        );
        let t_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            h_st_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(t_acc_resp.result, ResultCode::SUCCESS);
        let t_acc_sess = resolve_move_session(&kernel, t_acc_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                t_acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .raw_out
            .get(0..8),
            Some(4096_i64.to_le_bytes().as_slice())
        );
        let gh_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            t_acc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(gh_resp.result, ResultCode::SUCCESS);
        assert_eq!(gh_resp.copy_handles.len(), 1);
    }

    #[test]
    fn expanded_common_self_window_display_commands() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller, state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let open_sub =
            |router: &mut IpcRouter, kernel: &mut KernelState, mem: &mut MockGuestMem, cmd: u32| {
                let r = send_cmif(
                    router,
                    kernel,
                    caller,
                    proxy,
                    mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
                );
                assert_eq!(r.result, ResultCode::SUCCESS);
                resolve_move_session(kernel, r.move_handles[0])
            };

        let csg = open_sub(&mut router, &mut kernel, &mut mem, 0);
        let sc = open_sub(&mut router, &mut kernel, &mut mem, 1);
        let wc = open_sub(&mut router, &mut kernel, &mut mem, 2);
        let dc = open_sub(&mut router, &mut kernel, &mut mem, 4);

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 80, &1_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                csg,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 130, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            state.lock().expect("lock").message_queue.back().copied(),
            Some(APPLET_MESSAGE_STARTUP_LOGO_DISAPPEARED)
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
            )
            .result,
            AM_FATAL_SECTION_IMBALANCE
        );
        for (cmd, raw) in [
            (0_u32, [].as_slice()),
            (1, &[]),
            (2, &[]),
            (3, &[]),
            (4, &[]),
            (9, &[]),
            (10, &1_u32.to_le_bytes()),
            (15, &[]),
            (19, &2_u32.to_le_bytes()),
            (44, &[]),
            (50, &[1]),
            (51, &[]),
            (60, &[0u8; 16]),
            (61, &[1]),
            (65, &[]),
            (67, &[]),
            (72, &0_u32.to_le_bytes()),
            (100, &[1]),
            (120, &0_u32.to_le_bytes()),
            (130, &[1]),
        ] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sc,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        for (cmd, raw) in [
            (11_u32, [].as_slice()),
            (12, &[]),
            (20, &[0]),
            (21, &16_666_666_i64.to_le_bytes()),
        ] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    wc,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        for (cmd, raw) in [
            (8_u32, [0u8; 8].as_slice()),
            (20, &[0u8; 12]),
            (22, &[]),
            (23, &[]),
            (24, &[]),
            (25, &[]),
            (26, &[]),
            (27, &[]),
        ] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    dc,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
    }

    #[test]
    fn expanded_application_functions_commands() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller, _state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let r = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 20, &[]),
        );
        assert_eq!(r.result, ResultCode::SUCCESS);
        let af = resolve_move_session(&kernel, r.move_handles[0]);

        for (cmd, raw) in [
            (20_u32, [0u8; 16].as_slice()),
            (23, &[]),
            (25, &[0u8; 40]),
            (26, &[0u8; 24]),
            (27, &[0u8; 24]),
            (28, &[]),
            (29, &[]),
            (30, &0_i64.to_le_bytes()),
            (31, &[]),
            (32, &0_i64.to_le_bytes()),
            (33, &[]),
            (50, &[]),
            (60, &[1]),
            (65, &[]),
            (66, &0_i64.to_le_bytes()),
            (67, &1_u32.to_le_bytes()),
            (90, &[1]),
            (100, &[0u8; 16]),
            (101, &[0u8; 20]),
            (102, &[1]),
            (110, &[]),
            (111, &[]),
            (1001, &[]),
        ] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    af,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
    }

    #[test]
    fn the_size_given_to_a_save_reads_back_for_that_save_only() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller, _state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let mut ask = |session, cmd, raw: &[u8]| {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
            send_cmif(&mut router, &mut kernel, caller, session, &mut mem, &req)
        };
        let opened = ask(proxy, 20, &[]);
        let functions = resolve_move_session(&kernel, opened.move_handles[0]);
        let mut ask = |cmd, raw: &[u8]| {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
            let answer = send_cmif(&mut router, &mut kernel, caller, functions, &mut mem, &req);
            (answer.result, answer.raw_out)
        };
        let save = |kind: u8, user: u8| {
            let mut raw = vec![0_u8; 8];
            raw[0] = kind;
            raw.extend_from_slice(&[user; 16]);
            raw
        };
        let sizes = |raw: &[u8]| -> [u64; 2] {
            [0, 8].map(|at| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap()))
        };

        let extend = [
            save(1, 7),
            vec![0, 0, 0x10, 0, 0, 0, 0, 0],
            vec![0, 0x20, 0, 0, 0, 0, 0, 1],
        ];
        let (result, missing) = ask(25, &extend.concat());
        assert_eq!((result, &missing[..8]), (ResultCode::SUCCESS, &[0; 8][..]));
        let (result, read) = ask(26, &save(1, 7));
        assert_eq!(result, ResultCode::SUCCESS);
        assert_eq!(sizes(&read), [0x10_0000, 0x0100_0000_0000_2000]);
        // Another user's save and another type of save keep their own.
        for other in [save(1, 8), save(3, 7)] {
            let (result, read) = ask(26, &other);
            assert_eq!((result, sizes(&read)), (ResultCode::SUCCESS, [0, 0]));
        }
        assert_eq!(
            ask(25, &extend.concat()[..16]).0,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(ask(26, &[1; 4]).0, ResultCode::CMIF_INVALID_IN_RAW_SIZE);

        // A guest naming saves without end is stopped, and may still change the ones it has.
        let named: Vec<_> = (10..100)
            .map(|user| ask(25, &[save(1, user), vec![0; 16]].concat()).0)
            .collect();
        let kept = MAX_SAVE_DATA_SIZES - 1;
        assert!(named[..kept].iter().all(|rc| *rc == ResultCode::SUCCESS));
        assert!(
            named[kept..]
                .iter()
                .all(|rc| *rc == ResultCode::KERNEL_OUT_OF_RESOURCE)
        );
        assert_eq!(ask(25, &extend.concat()).0, ResultCode::SUCCESS);
    }

    #[test]
    fn a_program_ends_with_the_one_to_follow_and_leaves_it_the_launch_parameters() {
        use crate::services::test_harness::resolve_move_session;

        for (kind, value, index) in [
            (0_u32, 3_u64, Some(3)),
            (2, 0, Some(1)),
            (1, 3, None),
            (0, 256, None),
        ] {
            let (mut kernel, caller, state, mut router, mut mem, proxy) = setup_applet_csg_test();
            let switch = ProgramSwitch::new(ProgramStart {
                index: 1,
                previous: Some(0),
                user_channel: vec![vec![1, 2]],
            });
            state.lock().unwrap().start_program(switch.clone());
            let mut send = |session, cmd, raw: &[u8]| {
                let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
                send_cmif(&mut router, &mut kernel, caller, session, &mut mem, &req)
            };
            let functions = send(proxy, 20, &[]);
            let functions = resolve_move_session(&kernel, functions.move_handles[0]);
            let mut send = |cmd, raw: &[u8]| {
                let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
                send_cmif(&mut router, &mut kernel, caller, functions, &mut mem, &req)
            };
            assert_eq!(send(123, &[]).raw_out[..4], 0_i32.to_le_bytes());
            state.lock().unwrap().user_channel.push(vec![9]);

            let mut raw = [0; 16];
            raw[..4].copy_from_slice(&kind.to_le_bytes());
            raw[8..].copy_from_slice(&value.to_le_bytes());
            let result = send(120, &raw).result;
            let Some(index) = index else {
                assert_eq!(result, ResultCode::KERNEL_INVALID_ENUM_VALUE);
                assert_eq!(router.take_stop_request(), None);
                assert_eq!(switch.take_next(), None);
                continue;
            };
            assert_eq!(result, ResultCode::SUCCESS);
            assert_eq!(
                router.take_stop_request(),
                Some(SessionStopRequest::ExecuteProgram { index })
            );
            assert_eq!(
                switch.take_next(),
                Some(ProgramStart {
                    index,
                    previous: Some(1),
                    user_channel: vec![vec![1, 2], vec![9]],
                })
            );
            assert_eq!(switch.take_next(), None);
        }
    }

    #[test]
    fn self_controller_exit_requests_applet_exit_and_stubs_record_gap() {
        use crate::ipc::{IpcBridge, ServiceGapKind};
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller, _state, mut router, mut mem, proxy) = setup_applet_csg_test();

        // ISelfController::Exit (cmd 0) raises SessionStopRequest::AppletExit.
        let sc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        let sc = resolve_move_session(&kernel, sc_resp.move_handles[0]);
        let exit_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(exit_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            router.take_stop_request(),
            Some(SessionStopRequest::AppletExit)
        );

        // StubOk commands record StubOkCommand in ServiceGapReport.
        let dc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        let dc = resolve_move_session(&kernel, dc_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 8, &[0u8; 8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(
            router
                .gaps()
                .ranked_entries()
                .iter()
                .any(|e| e.key.gap_kind == ServiceGapKind::StubOkCommand
                    && e.key.cmd_id == 8
                    && e.key.service_name == "appletOE")
        );
    }

    fn build_cmif_req_with_move(
        move_handles: &[u32],
        cmd_id: u32,
        raw_in: &[u8],
    ) -> [u8; IPC_BUFFER_SIZE] {
        use crate::ipc::wire::{
            BufferCFlags, CMIF_ALIGNMENT_WORDS, CMIF_IN_MAGIC, CommandHeader, CommandType,
        };

        let mut words = Vec::<u32>::new();
        words.push(0);
        words.push(0);
        if !move_handles.is_empty() {
            let move_n = u32::try_from(move_handles.len()).expect("move_count");
            words.push(move_n << 5);
            words.extend_from_slice(move_handles);
        }
        let raw_start = words.len();
        let pad_words =
            (CMIF_ALIGNMENT_WORDS - (raw_start % CMIF_ALIGNMENT_WORDS)) % CMIF_ALIGNMENT_WORDS;
        words.extend(std::iter::repeat_n(0, pad_words));
        let mut payload = Vec::new();
        payload.extend_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(&cmd_id.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(raw_in);
        while payload.len() % 4 != 0 {
            payload.push(0);
        }
        for &chunk in payload.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(chunk));
        }
        let post_pad = CMIF_ALIGNMENT_WORDS.saturating_sub(pad_words);
        words.extend(std::iter::repeat_n(0, post_pad));
        let data_size_words = u16::try_from(words.len().saturating_sub(raw_start)).expect("words");
        let [w0, w1] = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: data_size_words,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: !move_handles.is_empty(),
        }
        .encode();
        words[0] = w0;
        words[1] = w1;
        let mut out = [0u8; IPC_BUFFER_SIZE];
        for (i, w) in words.iter().enumerate() {
            let off = i * 4;
            if off + 4 <= out.len() {
                out[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// Creates a storage that holds `bytes` with the `ILibraryAppletCreator` session `lac`.
    fn create_populated_storage(
        router: &mut IpcRouter,
        kernel: &mut KernelState,
        mem: &mut MockGuestMem,
        (caller, lac): (KernelObjectHandle, KernelObjectHandle),
        bytes: &[u8],
    ) -> u32 {
        use crate::services::test_harness::{BUF_A0_VA, resolve_move_session};

        let st_resp = send_cmif(
            router,
            kernel,
            caller,
            lac,
            mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                10,
                &i64::try_from(bytes.len()).expect("len").to_le_bytes(),
            ),
        );
        let st_gh = st_resp.move_handles[0];
        let st_sess = resolve_move_session(kernel, st_gh);
        let acc_resp = send_cmif(
            router,
            kernel,
            caller,
            st_sess,
            mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let acc_sess = resolve_move_session(kernel, acc_resp.move_handles[0]);
        mem.write_raw(BUF_A0_VA, bytes);
        let desc_a = [crate::ipc::wire::BufferDescriptorABW {
            address: BUF_A0_VA,
            size: bytes.len() as u64,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                router,
                kernel,
                caller,
                acc_sess,
                mem,
                &build_cmif_req(false, &[], &[], &desc_a, &[], &[], 10, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        st_gh
    }

    #[test]
    fn the_controller_screen_connects_what_the_game_asks_for_and_tells_it() {
        use crate::services::hid::HidNpadStyle;
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let set = crate::services::ServiceSet::new();
        set.register_into(router.registry_mut()).expect("services");
        let mut mem = MockGuestMem::new();
        let (_, hid) = open_direct_session(&mut kernel, &mut router, "hid");
        let (_, applet) = open_direct_session(&mut kernel, &mut router, "appletOE");

        let mut call = |kernel: &mut KernelState, session, frame: [u8; IPC_BUFFER_SIZE]| {
            let resp = send_cmif(&mut router, kernel, caller, session, &mut mem, &frame);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            resp
        };
        let plain = |cmd, raw: &[u8]| build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
        let event_req = build_cmif_req(true, &[], &[], &[], &[], &[], 106, &[0; 16]);
        let event = call(&mut kernel, hid, event_req).copy_handles[0];
        let event = resolve_move_session(&kernel, event);
        kernel.clear_event_object(event).expect("event");
        let own = [PSEUDO_HANDLE_CURRENT_PROCESS];
        let proxy_req = build_cmif_req(true, &own, &[], &[], &[], &[], 0, &[0; 8]);
        let proxy = call(&mut kernel, applet, proxy_req).move_handles[0];
        let proxy = resolve_move_session(&kernel, proxy);
        let lac = call(&mut kernel, proxy, plain(11, &[])).move_handles[0];
        let lac = resolve_move_session(&kernel, lac);
        let mut create = (AppletId::Controller as u32).to_le_bytes().to_vec();
        create.extend_from_slice(&[0; 4]);
        let screen = call(&mut kernel, lac, plain(0, &create)).move_handles[0];
        let screen = resolve_move_session(&kernel, screen);

        let mut private = [0; 0x14];
        private[0xC] = 0x04; // JoyDual
        let mut players = [0; 0x430];
        (players[0], players[1]) = (1, 1);
        for bytes in [&[0; 0x20][..], &private, &players] {
            let to = (caller, lac);
            let storage = create_populated_storage(&mut router, &mut kernel, &mut mem, to, bytes);
            let push = build_cmif_req_with_move(&[storage], 100, &[]);
            let resp = send_cmif(&mut router, &mut kernel, caller, screen, &mut mem, &push);
            assert_eq!(resp.result, ResultCode::SUCCESS);
        }
        let signaled = |kernel: &KernelState| matches!(kernel.objects().get(event), Ok(KObject::Event(ev)) if ev.signaled);
        assert!(!signaled(&kernel));
        let start = plain(10, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, screen, &mut mem, &start);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let player = set.hid_state().publication_config().players[0];
        assert_eq!(player.style, HidNpadStyle::JoyDual);
        assert!(signaled(&kernel));
    }

    #[test]
    fn error_applet_records_code_and_swkbd_respects_config() {
        use crate::services::test_harness::{BUF_B0_VA, resolve_move_session};

        let (mut kernel, caller, state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let lac_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        let lac = resolve_move_session(&kernel, lac_resp.move_handles[0]);

        // Error Applet (0x1000) with ShowError (mode 0, 32-bit error_code = 0x0011_2233).
        let mut err_create = Vec::new();
        err_create.extend_from_slice(&(AppletId::Error as u32).to_le_bytes());
        err_create.extend_from_slice(&0_u32.to_le_bytes());
        let err_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &err_create),
        );
        let err_acc = resolve_move_session(&kernel, err_acc_resp.move_handles[0]);
        let mut err_arg = [0u8; 0x14];
        err_arg[16..20].copy_from_slice(&0x0011_2233_u32.to_le_bytes());
        let err_st_gh =
            create_populated_storage(&mut router, &mut kernel, &mut mem, (caller, lac), &err_arg);
        let push_err = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            err_acc,
            &mut mem,
            &build_cmif_req_with_move(&[err_st_gh], 100, &[]),
        );
        assert_eq!(push_err.result, ResultCode::SUCCESS);
        assert_eq!(
            state.lock().expect("lock").last_error_applet_code,
            Some(0x0011_2233)
        );

        // SWKBD through real IPC: [common, cfg(use_utf8=1, max=4, min=6), work("Hi")] -> PushInData -> Start -> PopOutData.
        let mut sw_create = Vec::new();
        sw_create.extend_from_slice(&(AppletId::SoftwareKeyboard as u32).to_le_bytes());
        sw_create.extend_from_slice(&0_u32.to_le_bytes());
        let sw_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &sw_create),
        );
        let sw_acc = resolve_move_session(&kernel, sw_acc_resp.move_handles[0]);

        let common_gh = create_populated_storage(
            &mut router,
            &mut kernel,
            &mut mem,
            (caller, lac),
            &[0u8; 0x20],
        );
        let mut cfg = vec![0u8; 0x3D4];
        cfg[0x3AC..0x3B0].copy_from_slice(&4_u32.to_le_bytes()); // max_text_length
        cfg[0x3B0..0x3B4].copy_from_slice(&6_u32.to_le_bytes()); // min_text_length
        cfg[0x3BD] = 1; // use_utf8
        cfg[0x3C0..0x3C4].copy_from_slice(&0_u32.to_le_bytes()); // initial_string_offset
        cfg[0x3C4..0x3C8].copy_from_slice(&2_u32.to_le_bytes()); // initial_string_length
        let cfg_gh =
            create_populated_storage(&mut router, &mut kernel, &mut mem, (caller, lac), &cfg);
        let mut work = Vec::new();
        work.extend_from_slice(&u16::from(b'H').to_le_bytes());
        work.extend_from_slice(&u16::from(b'i').to_le_bytes());
        let work_gh =
            create_populated_storage(&mut router, &mut kernel, &mut mem, (caller, lac), &work);

        for gh in [common_gh, cfg_gh, work_gh] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sw_acc,
                    &mut mem,
                    &build_cmif_req_with_move(&[gh], 100, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sw_acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let pop_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sw_acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
        );
        assert_eq!(pop_resp.result, ResultCode::SUCCESS);
        let out_st = resolve_move_session(&kernel, pop_resp.move_handles[0]);
        let out_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            out_st,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let out_acc = resolve_move_session(&kernel, out_acc_resp.move_handles[0]);
        let desc_b = [crate::ipc::wire::BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                out_acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &desc_b, &[], 11, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let out_bytes = mem.read_raw(BUF_B0_VA, 10);
        assert_eq!(out_bytes.get(0..4), Some(&0_u32.to_le_bytes()[..]));
        assert_eq!(out_bytes.get(4..9), Some(b"Hiaa\0".as_slice()));

        let parsed = parse_swkbd_config(&cfg);
        let interactive = build_swkbd_interactive_output(parsed, Some(&work));
        assert_eq!(interactive.len(), 0x7DC);
        assert_eq!(interactive.get(0..8), Some(&5_u64.to_le_bytes()[..]));
        assert_eq!(interactive.get(8..13), Some(b"Hiaa\0".as_slice()));
    }

    #[test]
    fn create_handle_storage_transfers_guest_bytes_via_push_in_data() {
        use crate::kernel_objects::{KObject, KTransferMemory};
        use crate::memory_types::MemoryPermission;
        use crate::services::test_harness::{BUF_A0_VA, BUF_B0_VA, resolve_move_session};
        use viberden_types::ByteLen;

        let (mut kernel, caller, _state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let lac_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        let lac = resolve_move_session(&kernel, lac_resp.move_handles[0]);

        let mut work = Vec::new();
        work.extend_from_slice(&u16::from(b'H').to_le_bytes());
        work.extend_from_slice(&u16::from(b'i').to_le_bytes());
        mem.write_raw(BUF_A0_VA, &work);
        let tmem_obj = kernel
            .objects_mut()
            .insert(KObject::TransferMemory(KTransferMemory {
                address: viberden_types::GuestVAddr::new(BUF_A0_VA),
                size: ByteLen::new(4096),
                permission: MemoryPermission::READ_WRITE,
            }))
            .expect("insert KTransferMemory");
        let tmem_gh = kernel
            .insert_ipc_handle(tmem_obj)
            .expect("insert_ipc_handle");

        let h_st_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac,
            &mut mem,
            &build_cmif_req(
                false,
                &[tmem_gh.raw()],
                &[],
                &[],
                &[],
                &[],
                12,
                &4_i64.to_le_bytes(),
            ),
        );
        assert_eq!(h_st_resp.result, ResultCode::SUCCESS);
        let h_st_handle = h_st_resp.move_handles[0];
        let h_st_sess = resolve_move_session(&kernel, h_st_handle);

        let t_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            h_st_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(t_acc_resp.result, ResultCode::SUCCESS);
        let t_acc_sess = resolve_move_session(&kernel, t_acc_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                t_acc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .raw_out
            .get(0..8),
            Some(4_i64.to_le_bytes().as_slice())
        );
        let gh_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            t_acc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(gh_resp.result, ResultCode::SUCCESS);
        assert_eq!(gh_resp.copy_handles.len(), 1);

        let mut sw_create = Vec::new();
        sw_create.extend_from_slice(&(AppletId::SoftwareKeyboard as u32).to_le_bytes());
        sw_create.extend_from_slice(&0_u32.to_le_bytes());
        let sw_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lac,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &sw_create),
        );
        let sw_acc = resolve_move_session(&kernel, sw_acc_resp.move_handles[0]);

        let create_mem_storage = |router: &mut IpcRouter,
                                  kernel: &mut KernelState,
                                  mem: &mut MockGuestMem,
                                  bytes: &[u8]|
         -> u32 {
            let st_resp = send_cmif(
                router,
                kernel,
                caller,
                lac,
                mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    10,
                    &i64::try_from(bytes.len()).expect("len").to_le_bytes(),
                ),
            );
            let st_gh = st_resp.move_handles[0];
            let st_sess = resolve_move_session(kernel, st_gh);
            let acc_resp = send_cmif(
                router,
                kernel,
                caller,
                st_sess,
                mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            );
            let acc = resolve_move_session(kernel, acc_resp.move_handles[0]);
            let desc_a = [crate::ipc::wire::BufferDescriptorABW {
                address: BUF_B0_VA,
                size: bytes.len() as u64,
                flags: 0,
            }];
            mem.write_raw(BUF_B0_VA, bytes);
            assert_eq!(
                send_cmif(
                    router,
                    kernel,
                    caller,
                    acc,
                    mem,
                    &build_cmif_req(false, &[], &[], &desc_a, &[], &[], 10, &0_i64.to_le_bytes()),
                )
                .result,
                ResultCode::SUCCESS
            );
            st_gh
        };

        let common_gh = create_mem_storage(&mut router, &mut kernel, &mut mem, &[0u8; 0x20]);
        let mut cfg = vec![0u8; 0x3D4];
        cfg[0x3AC..0x3B0].copy_from_slice(&4_u32.to_le_bytes());
        cfg[0x3B0..0x3B4].copy_from_slice(&6_u32.to_le_bytes());
        cfg[0x3BD] = 1;
        cfg[0x3C0..0x3C4].copy_from_slice(&0_u32.to_le_bytes());
        cfg[0x3C4..0x3C8].copy_from_slice(&2_u32.to_le_bytes());
        let cfg_gh = create_mem_storage(&mut router, &mut kernel, &mut mem, &cfg);

        for gh in [common_gh, cfg_gh, h_st_handle] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sw_acc,
                    &mut mem,
                    &build_cmif_req_with_move(&[gh], 100, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sw_acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let pop_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sw_acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
        );
        assert_eq!(pop_resp.result, ResultCode::SUCCESS);
        let out_st = resolve_move_session(&kernel, pop_resp.move_handles[0]);
        let out_acc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            out_st,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let out_acc = resolve_move_session(&kernel, out_acc_resp.move_handles[0]);
        let desc_b = [crate::ipc::wire::BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                out_acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &desc_b, &[], 11, &0_i64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let out_bytes = mem.read_raw(BUF_B0_VA, 10);
        assert_eq!(out_bytes.get(0..4), Some(&0_u32.to_le_bytes()[..]));
        assert_eq!(out_bytes.get(4..9), Some(b"Hiaa\0".as_slice()));
    }

    #[test]
    fn application_functions_nx2_screenshot_and_unknown_cmds_320_321_330() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH2);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(AppletState::new()));
        let s_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("appletOE", move || {
                Box::new(ApplicationProxyService::with_state(Arc::clone(&s_clone)))
            })
            .unwrap();
        let (_gh, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let mut mem = MockGuestMem::new();

        let proxy_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                0,
                &0_u64.to_le_bytes(),
            ),
        );
        assert_eq!(proxy_resp.result, ResultCode::SUCCESS);
        let proxy_sess = resolve_move_session(&kernel, proxy_resp.move_handles[0]);

        let self_ctrl_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        let self_ctrl = resolve_move_session(&kernel, self_ctrl_resp.move_handles[0]);
        let app_funcs_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 20, &[]),
        );
        let app_funcs = resolve_move_session(&kernel, app_funcs_resp.move_handles[0]);

        // Default cmd 320 -> screenshot=true (1), recording=false (0).
        let r320_default = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            app_funcs,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 320, &[]),
        );
        assert_eq!(r320_default.result, ResultCode::SUCCESS);
        assert_eq!(r320_default.raw_out.get(0..2), Some([1u8, 0u8].as_slice()));

        // SetScreenShotPermission(Disable = 2) -> cmd 320 reports screenshot=false (0).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                self_ctrl,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &2_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r320_disabled = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            app_funcs,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 320, &[]),
        );
        assert_eq!(r320_disabled.result, ResultCode::SUCCESS);
        assert_eq!(r320_disabled.raw_out.get(0..2), Some([0u8, 0u8].as_slice()));

        // SetScreenShotPermission(Enable = 1) -> cmd 320 reports screenshot=true (1).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                self_ctrl,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &1_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r320_enabled = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            app_funcs,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 320, &[]),
        );
        assert_eq!(r320_enabled.result, ResultCode::SUCCESS);
        assert_eq!(r320_enabled.raw_out.get(0..2), Some([1u8, 0u8].as_slice()));

        // cmd 321 (Unknown321) -> false (0), cmd 330 (Unknown330) -> 0u8.
        for cmd_id in [321_u32, 330_u32] {
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                app_funcs,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, &[]),
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            assert_eq!(resp.raw_out.first().copied(), Some(0u8));
        }
    }

    #[test]
    fn docking_a_running_game_tells_the_guest_once() {
        use crate::services::test_harness::resolve_move_session;
        let (mut kernel, caller, state, mut router, mut mem, proxy) = setup_applet_csg_test();
        let open = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let csg_h =
            send_cmif(&mut router, &mut kernel, caller, proxy, &mut mem, &open).move_handles[0];
        let csg = resolve_move_session(&kernel, csg_h);
        let mut call = |kernel: &mut KernelState, cmd: u32| {
            send_cmif(
                &mut router,
                kernel,
                caller,
                csg,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            )
        };
        macro_rules! messages {
            () => {{
                let mut out: Vec<u32> = Vec::new();
                loop {
                    let resp = call(&mut kernel, 1);
                    if resp.result != ResultCode::SUCCESS {
                        break out;
                    }
                    out.push(u32::from_le_bytes(resp.raw_out[0..4].try_into().unwrap()));
                }
            }};
        }
        assert_eq!(call(&mut kernel, 0).result, ResultCode::SUCCESS);
        assert_eq!(call(&mut kernel, 61).result, ResultCode::SUCCESS);
        let _ = messages!();
        let signaled = |kernel: &KernelState| {
            let guard = state.lock().unwrap();
            [
                guard.system_event.handle,
                guard.resolution_change_event.handle,
            ]
            .map(|h| {
                kernel
                    .objects()
                    .get(h.unwrap())
                    .unwrap()
                    .as_event()
                    .unwrap()
                    .signaled
            })
        };
        assert_eq!(signaled(&kernel), [false, false]);

        // The same mode is no change.
        assert!(
            !state
                .lock()
                .unwrap()
                .change_operation_mode(OperationMode::Handheld)
        );
        state
            .lock()
            .unwrap()
            .signal_operation_mode_change(&mut kernel);
        assert_eq!(signaled(&kernel), [false, false]);

        // Without the notifications only the resolution event moves.
        assert!(
            state
                .lock()
                .unwrap()
                .change_operation_mode(OperationMode::Docked)
        );
        state
            .lock()
            .unwrap()
            .signal_operation_mode_change(&mut kernel);
        assert_eq!(signaled(&kernel), [false, true]);
        assert_eq!(call(&mut kernel, 5).raw_out[0], 1);
        assert_eq!(messages!(), [] as [u32; 0]);

        {
            let mut guard = state.lock().unwrap();
            guard.notifications.operation_mode_changed = true;
            guard.notifications.performance_mode_changed = true;
            assert!(guard.change_operation_mode(OperationMode::Handheld));
            assert!(guard.change_operation_mode(OperationMode::Docked));
            guard.signal_operation_mode_change(&mut kernel);
        }
        assert_eq!(signaled(&kernel), [true, true]);
        assert_eq!(messages!(), [30, 31]);
        assert_eq!(signaled(&kernel), [false, true]);
    }

    #[test]
    fn the_router_delivers_a_pending_dock_change() {
        let (mut kernel, _) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = crate::services::ServiceSet::new();
        router.attach_service_set(&set);
        let applet = set.applet_state();
        let event = kernel.create_owned_event_object(false).unwrap();
        applet.lock().unwrap().resolution_change_event.handle = Some(event);
        applet
            .lock()
            .unwrap()
            .change_operation_mode(OperationMode::Docked);
        router.advance_periodic_events(1, &mut kernel);
        let signaled = kernel
            .objects()
            .get(event)
            .unwrap()
            .as_event()
            .unwrap()
            .signaled;
        assert!(signaled);
    }
}
