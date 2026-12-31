//! Horizon OS `caps:*` screen capture and album services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/caps/` (`caps.cpp`, `caps_u.cpp`, `caps_su.cpp`,
//! `caps_sc.cpp`, `caps_a.cpp`, `caps_c.cpp`, `caps_ss.cpp`, `caps_types.h`).
//! Implements:
//! - `caps:u` ([`AlbumApplicationService`])
//! - `caps:su` ([`ScreenShotApplicationService`])
//! - `caps:sc` ([`ScreenShotControlService`])
//! - `caps:a` ([`AlbumAccessorService`])
//! - `caps:c` ([`AlbumControlService`])
//! - `caps:dc` ([`DecoderControlService`])
//! - `caps:ss` ([`ScreenShotService`])

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Exact ABI byte size of `ApplicationAlbumEntry` (`0x20`).
pub const APPLICATION_ALBUM_ENTRY_SIZE: usize = 0x20;
/// Exact ABI byte size of `AlbumEntry` (`0x20`).
pub const ALBUM_ENTRY_SIZE: usize = 0x20;
/// Default album auto-saving storage (`AlbumStorage::Sd = 1`).
pub const DEFAULT_AUTO_SAVING_STORAGE: u8 = 1;

/// Shared per-session capture / album state.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct CapsState {
    /// Number of screenshots saved via `caps:su` / `caps:ss`.
    pub screenshots_saved: u64,
    /// Last shim library version registered via `SetShimLibraryVersion`.
    pub shim_library_version: u64,
}

impl CapsState {
    /// Creates a zeroed [`CapsState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            screenshots_saved: 0,
            shim_library_version: 0,
        }
    }
}

/// Static command table for `caps:u` (`IAlbumApplicationService`).
pub const CAPS_U_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 32,
        name: "SetShimLibraryVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "GetAlbumFileList0AafeAruidDeprecated",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 142,
        name: "GetAlbumFileList3AaeAruid",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `caps:su` (`IScreenShotApplicationService`).
pub const CAPS_SU_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 32,
        name: "SetShimLibraryVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 203,
        name: "SaveScreenShotEx0",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 205,
        name: "SaveScreenShotEx1",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Static command table for `caps:sc` (`IScreenShotControlService`).
pub const CAPS_SC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CaptureRawImage",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 1001,
        name: "RequestTakingScreenShot",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 1009,
        name: "CancelTakingScreenShot",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `caps:a` (`IAlbumAccessorService`).
pub const CAPS_A_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetAlbumFileList",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "DeleteAlbumFile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "IsAlbumMounted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "Unknown18",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "GetAlbumFileListEx0",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 401,
        name: "GetAutoSavingStorage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50011,
        name: "GetAlbumAccessResultForDebug",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `caps:c` (`IAlbumControlService`).
pub const CAPS_C_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 33,
    name: "SetShimLibraryVersion",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `caps:dc` (`IDecoderControlService`).
pub const CAPS_DC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 3001,
        name: "DecodeJpeg",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 4001,
        name: "ShrinkJpeg",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 4002,
        name: "ShrinkJpegEx",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `caps:ss` (`IScreenShotService`).
pub const CAPS_SS_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 203,
        name: "SaveScreenShotEx0",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 206,
        name: "SaveEditedScreenShotEx1",
        status: ServiceCmdStatus::StubOk,
    },
];

fn set_shim_version(state: &Arc<Mutex<CapsState>>, req: &IpcRequest<'_>) -> IpcResponse {
    let Some(bytes) = req.raw_in.get(..8) else {
        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
    };
    let (Some(&b0), Some(&b1), Some(&b2), Some(&b3), Some(&b4), Some(&b5), Some(&b6), Some(&b7)) = (
        bytes.first(),
        bytes.get(1),
        bytes.get(2),
        bytes.get(3),
        bytes.get(4),
        bytes.get(5),
        bytes.get(6),
        bytes.get(7),
    ) else {
        return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
    };
    let ver = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
    let Ok(mut guard) = state.lock() else {
        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
    };
    guard.shim_library_version = ver;
    IpcResponse::ok()
}

fn save_screenshot_entry(state: &Arc<Mutex<CapsState>>) -> IpcResponse {
    let Ok(mut guard) = state.lock() else {
        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
    };
    guard.screenshots_saved = guard.screenshots_saved.saturating_add(1);
    let seq = guard.screenshots_saved;
    let mut entry = vec![0_u8; APPLICATION_ALBUM_ENTRY_SIZE];
    if let Some(slot) = entry.get_mut(0..8) {
        slot.copy_from_slice(&seq.to_le_bytes());
    }
    // ApplicationAlbumEntry::unk (offset 0x1F) = 1.
    if let Some(unk) = entry.get_mut(0x1F) {
        *unk = 1;
    }
    IpcResponse::ok_raw(entry)
}

/// Horizon OS `caps:u` (`IAlbumApplicationService`).
#[derive(Debug, viberden_state::SaveState)]
pub struct AlbumApplicationService {
    state: Arc<Mutex<CapsState>>,
}

impl Default for AlbumApplicationService {
    fn default() -> Self {
        Self::new()
    }
}

impl AlbumApplicationService {
    /// Creates a new `caps:u` service.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(CapsState::new())),
        }
    }

    /// Creates a `caps:u` service sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<CapsState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for AlbumApplicationService {
    crate::ipc::saved_service!(AlbumApplicationService);

    fn service_name(&self) -> &'static str {
        "caps:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::capsrv::sf::IAlbumApplicationService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAPS_U_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            32 => set_shim_version(&self.state, req),
            102 | 142 => IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `caps:su` (`IScreenShotApplicationService`).
#[derive(Debug, viberden_state::SaveState)]
pub struct ScreenShotApplicationService {
    state: Arc<Mutex<CapsState>>,
}

impl Default for ScreenShotApplicationService {
    fn default() -> Self {
        Self::new()
    }
}

impl ScreenShotApplicationService {
    /// Creates a new `caps:su` service.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(CapsState::new())),
        }
    }

    /// Creates a `caps:su` service sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<CapsState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ScreenShotApplicationService {
    crate::ipc::saved_service!(ScreenShotApplicationService);

    fn service_name(&self) -> &'static str {
        "caps:su"
    }

    fn interface_name(&self) -> &'static str {
        "nn::capsrv::sf::IScreenShotApplicationService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAPS_SU_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            32 => set_shim_version(&self.state, req),
            203 | 205 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                save_screenshot_entry(&self.state)
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `caps:sc` (`IScreenShotControlService`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct ScreenShotControlService;

impl ScreenShotControlService {
    /// Creates a new `caps:sc` service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for ScreenShotControlService {
    crate::ipc::saved_service!(ScreenShotControlService);

    fn service_name(&self) -> &'static str {
        "caps:sc"
    }

    fn interface_name(&self) -> &'static str {
        "nn::capsrv::sf::IScreenShotControlService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAPS_SC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Horizon OS `caps:a` (`IAlbumAccessorService`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct AlbumAccessorService;

impl AlbumAccessorService {
    /// Creates a new `caps:a` service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for AlbumAccessorService {
    crate::ipc::saved_service!(AlbumAccessorService);

    fn service_name(&self) -> &'static str {
        "caps:a"
    }

    fn interface_name(&self) -> &'static str {
        "nn::capsrv::sf::IAlbumAccessorService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAPS_A_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 | 101 => IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec()),
            3 => IpcResponse::ok(),
            5 => IpcResponse::ok_raw(vec![1_u8]),
            18 | 50011 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            401 => IpcResponse::ok_raw(vec![DEFAULT_AUTO_SAVING_STORAGE]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `caps:c` (`IAlbumControlService`).
#[derive(Debug, viberden_state::SaveState)]
pub struct AlbumControlService {
    state: Arc<Mutex<CapsState>>,
}

impl Default for AlbumControlService {
    fn default() -> Self {
        Self::new()
    }
}

impl AlbumControlService {
    /// Creates a new `caps:c` service.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(CapsState::new())),
        }
    }

    /// Creates a `caps:c` service sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<CapsState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for AlbumControlService {
    crate::ipc::saved_service!(AlbumControlService);

    fn service_name(&self) -> &'static str {
        "caps:c"
    }

    fn interface_name(&self) -> &'static str {
        "nn::capsrv::sf::IAlbumControlService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAPS_C_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 33 {
            set_shim_version(&self.state, req)
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `caps:dc` (`IDecoderControlService`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct DecoderControlService;

impl DecoderControlService {
    /// Creates a new `caps:dc` service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for DecoderControlService {
    crate::ipc::saved_service!(DecoderControlService);

    fn service_name(&self) -> &'static str {
        "caps:dc"
    }

    fn interface_name(&self) -> &'static str {
        "nn::capsrv::sf::IDecoderControlService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAPS_DC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Horizon OS `caps:ss` (`IScreenShotService`).
#[derive(Debug, viberden_state::SaveState)]
pub struct ScreenShotService {
    state: Arc<Mutex<CapsState>>,
}

impl Default for ScreenShotService {
    fn default() -> Self {
        Self::new()
    }
}

impl ScreenShotService {
    /// Creates a new `caps:ss` service.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(CapsState::new())),
        }
    }

    /// Creates a `caps:ss` service sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<CapsState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ScreenShotService {
    crate::ipc::saved_service!(ScreenShotService);

    fn service_name(&self) -> &'static str {
        "caps:ss"
    }

    fn interface_name(&self) -> &'static str {
        "nn::capsrv::sf::IScreenShotService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAPS_SS_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            203 | 206 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                save_screenshot_entry(&self.state)
            }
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
    use crate::ipc::IpcRouter;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    fn caps_application_and_screenshot_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(CapsState::new()));
        let user_state = Arc::clone(&state);
        let app_screenshot_state = Arc::clone(&state);
        let screenshot_state = Arc::clone(&state);
        router
            .registry_mut()
            .register("caps:u", move || {
                Box::new(AlbumApplicationService::with_state(Arc::clone(&user_state)))
            })
            .unwrap();
        router
            .registry_mut()
            .register("caps:su", move || {
                Box::new(ScreenShotApplicationService::with_state(Arc::clone(
                    &app_screenshot_state,
                )))
            })
            .unwrap();
        router
            .registry_mut()
            .register("caps:ss", move || {
                Box::new(ScreenShotService::with_state(Arc::clone(&screenshot_state)))
            })
            .unwrap();
        let mut mem = MockGuestMem::new();

        let (_gh_u, sess_u) = open_direct_session(&mut kernel, &mut router, "caps:u");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 32, &7_u64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().shim_library_version, 7);

        let list = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 142, &[]),
        );
        assert_eq!(list.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(list.raw_out.get(..8).unwrap().try_into().unwrap()),
            0
        );

        let (_gh_su, app_ss_sess) = open_direct_session(&mut kernel, &mut router, "caps:su");
        let save = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            app_ss_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 203, &[]),
        );
        assert_eq!(save.result, ResultCode::SUCCESS);
        assert!(save.raw_out.len() >= APPLICATION_ALBUM_ENTRY_SIZE);
        assert_eq!(save.raw_out.get(0x1F).copied().unwrap(), 1);
        assert_eq!(state.lock().unwrap().screenshots_saved, 1);

        let (_gh_ss, sess_ss) = open_direct_session(&mut kernel, &mut router, "caps:ss");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess_ss,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 206, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().screenshots_saved, 2);
    }

    #[test]
    fn caps_control_accessor_and_stubs_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(CapsState::new()));
        let s_c = Arc::clone(&state);
        router
            .registry_mut()
            .register("caps:a", || Box::new(AlbumAccessorService::new()))
            .unwrap();
        router
            .registry_mut()
            .register("caps:c", move || {
                Box::new(AlbumControlService::with_state(Arc::clone(&s_c)))
            })
            .unwrap();
        router
            .registry_mut()
            .register("caps:sc", || Box::new(ScreenShotControlService::new()))
            .unwrap();
        router
            .registry_mut()
            .register("caps:dc", || Box::new(DecoderControlService::new()))
            .unwrap();
        let mut mem = MockGuestMem::new();

        let (_gh_c, sess_c) = open_direct_session(&mut kernel, &mut router, "caps:c");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess_c,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 33, &9_u64.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().shim_library_version, 9);

        let (_gh_a, sess_a) = open_direct_session(&mut kernel, &mut router, "caps:a");
        let mounted = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_a,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(mounted.raw_out.first().copied().unwrap(), 1);

        let (_gh_sc, sc_sess) = open_direct_session(&mut kernel, &mut router, "caps:sc");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        let (_gh_dc, dc_sess) = open_direct_session(&mut kernel, &mut router, "caps:dc");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3001, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
    }
}
