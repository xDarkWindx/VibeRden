//! Horizon OS `pctl` (`pctl`, `pctl:a`, `pctl:s`, `pctl:r`) pure Layer 1 service
//! (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/pctl/parental_control_service_factory.cpp` and
//! `parental_control_service.cpp`.
//!
//! Implements:
//! - [`ParentalControlServiceFactory`] (`pctl::IParentalControlServiceFactory`):
//!   `CreateService` (0), `CreateServiceWithoutInitialize` (1).
//! - [`ParentalControlService`] (`pctl::IParentalControlService`):
//!   `Initialize` (1) and the core unrestricted parental-control query/permission commands
//!   (`1001..=1455`).

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Static command table for `pctl::IParentalControlServiceFactory`.
pub const PCTL_FACTORY_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateServiceWithoutInitialize",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `pctl::IParentalControlService`.
pub const PCTL_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1001,
        name: "CheckFreeCommunicationPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1002,
        name: "ConfirmLaunchApplicationPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1003,
        name: "ConfirmResumeApplicationPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1004,
        name: "ConfirmSnsPostPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1005,
        name: "ConfirmSystemSettingsPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1006,
        name: "IsRestrictionTemporaryUnlocked",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1010,
        name: "IsRestrictedSystemSettingsEntered",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1013,
        name: "ConfirmStereoVisionPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1017,
        name: "EndFreeCommunication",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1018,
        name: "IsFreeCommunicationAvailable",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1019,
        name: "ConfirmLaunchApplicationPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1031,
        name: "IsRestrictionEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1032,
        name: "GetSafetyLevel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1035,
        name: "GetCurrentSettings",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1039,
        name: "GetFreeCommunicationApplicationListCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1061,
        name: "ConfirmStereoVisionRestrictionConfigurable",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1062,
        name: "GetStereoVisionRestriction",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1063,
        name: "SetStereoVisionRestriction",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1064,
        name: "ResetConfirmedStereoVisionPermission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1065,
        name: "IsStereoVisionPermitted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1206,
        name: "GetPinCodeLength",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1403,
        name: "IsPairingActive",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1453,
        name: "IsPlayTimerEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1455,
        name: "IsRestrictedByPlayTimer",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Per-session mutable parental-control state shared across `pctl*` sessions.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct PctlState {
    /// Whether stereo-vision restriction is enabled (`GetStereoVisionRestriction` / `Set`).
    pub stereo_vision_restricted: bool,
    /// Whether `Initialize` (cmd `1`) has been invoked on an `IParentalControlService` session.
    pub initialized: bool,
}

impl Default for PctlState {
    fn default() -> Self {
        Self::new()
    }
}

impl PctlState {
    /// Creates an unrestricted default [`PctlState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stereo_vision_restricted: false,
            initialized: false,
        }
    }
}

/// Horizon OS `pctl` / `pctl:a` / `pctl:s` / `pctl:r` root service factory.
#[derive(Debug, viberden_state::SaveState)]
pub struct ParentalControlServiceFactory {
    service_name: &'static str,
    state: Arc<Mutex<PctlState>>,
}

impl ParentalControlServiceFactory {
    /// Creates a `pctl*` factory bound to `service_name` and shared `state`.
    #[must_use]
    pub const fn new(service_name: &'static str, state: Arc<Mutex<PctlState>>) -> Self {
        Self {
            service_name,
            state,
        }
    }
}

impl ServiceHandler for ParentalControlServiceFactory {
    crate::ipc::saved_service!(ParentalControlServiceFactory);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "pctl::IParentalControlServiceFactory"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PCTL_FACTORY_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(ParentalControlService::new(
                    self.service_name,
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

/// Horizon OS `pctl::IParentalControlService` sub-interface handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct ParentalControlService {
    service_name: &'static str,
    state: Arc<Mutex<PctlState>>,
}

impl ParentalControlService {
    /// Creates an `IParentalControlService` bound to `service_name` and `state`.
    #[must_use]
    pub const fn new(service_name: &'static str, state: Arc<Mutex<PctlState>>) -> Self {
        Self {
            service_name,
            state,
        }
    }
}

impl ServiceHandler for ParentalControlService {
    crate::ipc::saved_service!(ParentalControlService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "pctl::IParentalControlService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PCTL_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.initialized = true;
                }
                IpcResponse::ok()
            }
            1001..=1005 | 1013 | 1017..=1019 | 1061 | 1064 => IpcResponse::ok(),
            1006 | 1010 | 1031 | 1403 | 1453 | 1455 => IpcResponse::ok_raw(vec![0_u8]),
            1032 | 1035 | 1039 | 1206 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            1062 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.stereo_vision_restricted)])
            }
            1063 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.stereo_vision_restricted = flag != 0;
                IpcResponse::ok()
            }
            1065 => IpcResponse::ok_raw(vec![1_u8]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use viberden_hw_spec::PlatformFacts;

    use super::{
        PCTL_FACTORY_COMMANDS, PCTL_SERVICE_COMMANDS, ParentalControlService,
        ParentalControlServiceFactory, PctlState,
    };
    use crate::ipc::{IpcRouter, ServiceHandler};
    use crate::result::ResultCode;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    #[test]
    fn pctl_factory_and_service_commands_roundtrip() {
        let state = Arc::new(Mutex::new(PctlState::default()));
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let st_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("pctl:a", move || {
                Box::new(ParentalControlServiceFactory::new(
                    "pctl:a",
                    Arc::clone(&st_clone),
                ))
            })
            .unwrap();
        let (_gh, factory_sess) = open_direct_session(&mut kernel, &mut router, "pctl:a");
        let mut mem = MockGuestMem::new();

        // Metadata checks.
        let factory = ParentalControlServiceFactory::new("pctl:a", Arc::clone(&state));
        assert_eq!(factory.service_name(), "pctl:a");
        assert_eq!(
            factory.interface_name(),
            "pctl::IParentalControlServiceFactory"
        );
        assert_eq!(factory.command_table(), PCTL_FACTORY_COMMANDS);
        let svc = ParentalControlService::new("pctl:a", Arc::clone(&state));
        assert_eq!(svc.service_name(), "pctl:a");
        assert_eq!(svc.interface_name(), "pctl::IParentalControlService");
        assert_eq!(svc.command_table(), PCTL_SERVICE_COMMANDS);

        // Unknown command on factory fails closed.
        let bad_f = build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                factory_sess,
                &mut mem,
                &bad_f
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // CreateService (0) & CreateServiceWithoutInitialize (1) both return IParentalControlService.
        let create_req = build_cmif_req(true, &[], &[], &[], &[], &[], 0, &0_u64.to_le_bytes());
        let create_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            factory_sess,
            &mut mem,
            &create_req,
        );
        assert_eq!(create_resp.result, ResultCode::SUCCESS);
        let pctl_sess = resolve_move_session(&kernel, create_resp.move_handles[0]);

        let create_no_init = build_cmif_req(true, &[], &[], &[], &[], &[], 1, &0_u64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                factory_sess,
                &mut mem,
                &create_no_init
            )
            .result,
            ResultCode::SUCCESS
        );

        // Initialize (1) sets state.initialized.
        let init_req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pctl_sess,
                &mut mem,
                &init_req
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(state.lock().unwrap().initialized);

        // Unrestricted permission / query commands.
        for ok_cmd in [
            1001_u32, 1002, 1003, 1004, 1005, 1013, 1017, 1018, 1019, 1061, 1064,
        ] {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], ok_cmd, &[]);
            assert_eq!(
                send_cmif(&mut router, &mut kernel, caller, pctl_sess, &mut mem, &req).result,
                ResultCode::SUCCESS
            );
        }
        for false_cmd in [1006_u32, 1010, 1031, 1403, 1453, 1455] {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], false_cmd, &[]);
            let resp = send_cmif(&mut router, &mut kernel, caller, pctl_sess, &mut mem, &req);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            assert_eq!(resp.raw_out[0], 0);
        }
        for zero_u32_cmd in [1032_u32, 1035, 1039, 1206] {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], zero_u32_cmd, &[]);
            let resp = send_cmif(&mut router, &mut kernel, caller, pctl_sess, &mut mem, &req);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            assert_eq!(resp.raw_out[..4], [0, 0, 0, 0]);
        }

        // Stereo vision restriction get/set + IsStereoVisionPermitted (1065 -> true).
        let set_sv = build_cmif_req(false, &[], &[], &[], &[], &[], 1063, &[1]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pctl_sess,
                &mut mem,
                &set_sv
            )
            .result,
            ResultCode::SUCCESS
        );
        let get_sv = build_cmif_req(false, &[], &[], &[], &[], &[], 1062, &[]);
        let get_sv_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pctl_sess,
            &mut mem,
            &get_sv,
        );
        assert_eq!(get_sv_resp.result, ResultCode::SUCCESS);
        assert_eq!(get_sv_resp.raw_out[0], 1);

        let perm_sv = build_cmif_req(false, &[], &[], &[], &[], &[], 1065, &[]);
        let perm_sv_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pctl_sess,
            &mut mem,
            &perm_sv,
        );
        assert_eq!(perm_sv_resp.result, ResultCode::SUCCESS);
        assert_eq!(perm_sv_resp.raw_out[0], 1);

        // Unknown command fails closed.
        let bad_s = build_cmif_req(false, &[], &[], &[], &[], &[], 9999, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pctl_sess,
                &mut mem,
                &bad_s
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
    }
}
