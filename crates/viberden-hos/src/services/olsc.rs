//! Horizon OS `olsc:u` and `olsc:s` offline cloud save services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/olsc/` (`olsc.cpp`,
//! `olsc_service_for_application.cpp`, `olsc_service_for_system_service.cpp`,
//! `daemon_controller.cpp`, `remote_storage_controller.cpp`, `transfer_task_list_controller.cpp`).
//! Provides clean offline cloud-save status with zero host network access.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Exact ABI byte size of `TransferTaskErrorInfo` (`0x30`).
pub const TRANSFER_TASK_ERROR_INFO_SIZE: usize = 0x30;

/// Shared per-session offline OLSC state.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct OlscState {
    /// Whether `olsc:u` has been initialized.
    pub initialized: bool,
    /// Save-data backup setting byte (`0` = disabled/offline).
    pub backup_setting: u8,
}

impl OlscState {
    /// Creates a new offline [`OlscState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            initialized: false,
            backup_setting: 0,
        }
    }
}

/// Static command table for `olsc:u` (`IOlscServiceForApplication`).
pub const OLSC_U_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Initialize",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetSaveDataBackupSetting",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "SetSaveDataBackupSettingEnabled",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Static command table for `olsc:s` (`IOlscServiceForSystemService`).
pub const OLSC_S_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetTransferTaskListController",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetRemoteStorageController",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetDaemonController",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 105,
        name: "GetTransferTaskErrorInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "GetDataTransferPolicy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10000,
        name: "GetOlscServiceForSystemService",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ITransferTaskListController`.
pub const OLSC_TRANSFER_TASK_LIST_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 16,
    name: "GetTransferTaskCount",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `IRemoteStorageController`.
pub const OLSC_REMOTE_STORAGE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 14,
        name: "GetDataNewnessByApplicationId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "GetSecondarySave",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IDaemonController`.
pub const OLSC_DAEMON_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetApplicationAutoTransferSetting",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetApplicationAutoTransferSetting",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetGlobalAutoUploadSetting",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetGlobalAutoDownloadSetting",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `olsc:u` (`IOlscServiceForApplication`).
#[derive(Debug, viberden_state::SaveState)]
pub struct OlscServiceForApplication {
    state: Arc<Mutex<OlscState>>,
}

impl Default for OlscServiceForApplication {
    fn default() -> Self {
        Self::new()
    }
}

impl OlscServiceForApplication {
    /// Creates a new `olsc:u` service.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(OlscState::new())),
        }
    }

    /// Creates an `olsc:u` service sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<OlscState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for OlscServiceForApplication {
    crate::ipc::saved_service!(OlscServiceForApplication);

    fn service_name(&self) -> &'static str {
        "olsc:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::olsc::srv::IOlscServiceForApplication"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        OLSC_U_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.initialized = true;
                drop(guard);
                ctx.record_stub_ok(self.interface_name(), 0);
                IpcResponse::ok()
            }
            13 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![guard.backup_setting])
            }
            14 => {
                let Some(&enabled) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.backup_setting = u8::from(enabled != 0);
                drop(guard);
                ctx.record_stub_ok(self.interface_name(), 14);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `olsc:s` (`IOlscServiceForSystemService`).
#[derive(Debug, viberden_state::SaveState)]
pub struct OlscServiceForSystemService {
    state: Arc<Mutex<OlscState>>,
}

impl Default for OlscServiceForSystemService {
    fn default() -> Self {
        Self::new()
    }
}

impl OlscServiceForSystemService {
    /// Creates a new `olsc:s` service.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(OlscState::new())),
        }
    }

    /// Creates an `olsc:s` service sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<OlscState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for OlscServiceForSystemService {
    crate::ipc::saved_service!(OlscServiceForSystemService);

    fn service_name(&self) -> &'static str {
        "olsc:s"
    }

    fn interface_name(&self) -> &'static str {
        "nn::olsc::srv::IOlscServiceForSystemService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        OLSC_S_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    OlscTransferTaskListController::new(),
                ))],
                always_move_handles: false,
            },
            1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    OlscRemoteStorageController::new(),
                ))],
                always_move_handles: false,
            },
            2 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(OlscDaemonController::new()))],
                always_move_handles: false,
            },
            105 => IpcResponse::ok_raw(vec![0_u8; TRANSFER_TASK_ERROR_INFO_SIZE]),
            200 => IpcResponse::ok_raw(vec![0_u8, 0_u8]),
            10000 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(Self::with_state(
                    Arc::clone(&self.state),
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

/// Horizon OS `ITransferTaskListController`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct OlscTransferTaskListController;

impl OlscTransferTaskListController {
    /// Creates a new `ITransferTaskListController`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for OlscTransferTaskListController {
    crate::ipc::saved_service!(OlscTransferTaskListController);

    fn service_name(&self) -> &'static str {
        "olsc:s"
    }

    fn interface_name(&self) -> &'static str {
        "nn::olsc::srv::ITransferTaskListController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        OLSC_TRANSFER_TASK_LIST_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 16 {
            IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec())
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `IRemoteStorageController`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct OlscRemoteStorageController;

impl OlscRemoteStorageController {
    /// Creates a new `IRemoteStorageController`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for OlscRemoteStorageController {
    crate::ipc::saved_service!(OlscRemoteStorageController);

    fn service_name(&self) -> &'static str {
        "olsc:s"
    }

    fn interface_name(&self) -> &'static str {
        "nn::olsc::srv::IRemoteStorageController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        OLSC_REMOTE_STORAGE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            14 => IpcResponse::ok_raw(vec![0_u8]),
            22 => IpcResponse::ok_raw(vec![0_u8; 32]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `IDaemonController`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct OlscDaemonController;

impl OlscDaemonController {
    /// Creates a new `IDaemonController`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for OlscDaemonController {
    crate::ipc::saved_service!(OlscDaemonController);

    fn service_name(&self) -> &'static str {
        "olsc:s"
    }

    fn interface_name(&self) -> &'static str {
        "nn::olsc::srv::IDaemonController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        OLSC_DAEMON_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 2 | 5 => IpcResponse::ok_raw(vec![0_u8]),
            1 => {
                ctx.record_stub_ok(self.interface_name(), 1);
                IpcResponse::ok()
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
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    #[test]
    fn olsc_application_and_system_offline_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(OlscState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("olsc:u", move || {
                Box::new(OlscServiceForApplication::with_state(Arc::clone(
                    &state_ref,
                )))
            })
            .unwrap();
        router
            .registry_mut()
            .register("olsc:s", || Box::new(OlscServiceForSystemService::new()))
            .unwrap();
        let mut mem = MockGuestMem::new();

        let (_gh_u, sess_u) = open_direct_session(&mut kernel, &mut router, "olsc:u");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(state.lock().unwrap().initialized);
        let setting = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 13, &[]),
        );
        assert_eq!(setting.raw_out.first().copied().unwrap(), 0);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess_u,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 14, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().backup_setting, 1);

        let (_gh_s, sess_s) = open_direct_session(&mut kernel, &mut router, "olsc:s");
        let task_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_s,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(task_resp.result, ResultCode::SUCCESS);
        let task_sess = resolve_move_session(&kernel, *task_resp.move_handles.first().unwrap());
        let cnt = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            task_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 16, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(cnt.raw_out.get(..4).unwrap().try_into().unwrap()),
            0
        );

        let rem_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_s,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        let rem_sess = resolve_move_session(&kernel, *rem_resp.move_handles.first().unwrap());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                rem_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 22, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        let daemon_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_s,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        let daemon_sess = resolve_move_session(&kernel, *daemon_resp.move_handles.first().unwrap());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                daemon_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .raw_out
            .first()
            .copied()
            .unwrap(),
            0
        );

        let policy = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_s,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 200, &[]),
        );
        assert!(policy.raw_out.len() >= 2);
        assert_eq!(policy.raw_out.get(..2).unwrap(), &[0_u8, 0_u8]);
    }
}
