//! Horizon OS `nifm:u` / `nifm:s` deterministic offline network-interface service
//! (`#![forbid(unsafe_code)]`).
//!
//! Per `docs/architecture.md §3.2`, `nifm` NEVER touches host network adapters, Wi-Fi scanners, or
//! OS sockets. It implements `nifm::IStaticService`, `nifm::IGeneralService`, and `nifm::IRequest`
//! purely in-memory with deterministic offline status and result codes.

use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Horizon OS `nifm` result code: no internet connection (`module = 110, desc = 300`).
pub const NIFM_NO_INTERNET_CONNECTION: ResultCode = ResultCode::from_raw(0x0002_586E);

/// Deterministic non-zero `nn::nifm::ClientId` returned by `IGeneralService::GetClientId`.
pub const NIFM_DEFAULT_CLIENT_ID: u64 = 1;

/// `nn::nifm::RequestState` values (`nifm.cpp:74-80`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum NifmRequestState {
    /// Not submitted (or invalid/offline).
    NotSubmitted = 1,
    /// Submitted and held offline.
    OnHold = 2,
    /// Accepted (never reached offline).
    Accepted = 3,
    /// Blocking.
    Blocking = 4,
}

/// Static command table for `nifm::IStaticService` (`nifm:u`, `nifm:s`).
pub const NIFM_STATIC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 4,
        name: "CreateGeneralServiceOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "CreateGeneralService",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `nifm::IGeneralService`.
pub const NIFM_GENERAL_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetClientId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "CreateRequest",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GetCurrentIpAddress",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "GetCurrentIpConfigInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "SetWirelessCommunicationEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "IsWirelessCommunicationEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "GetInternetConnectionStatus",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 19,
        name: "SetEthernetCommunicationEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "IsEthernetCommunicationEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "IsAnyInternetRequestAccepted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "IsAnyForegroundRequestAccepted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 33,
        name: "ConfirmSystemAvailability",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 34,
        name: "SetBackgroundRequestEnabled",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `nifm::IRequest`.
pub const NIFM_REQUEST_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetRequestState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetResult",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetSystemEventReadableHandles",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "Cancel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "Submit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "SetRequirementPreset",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "SetConnectionConfirmationOption",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Shared per-session offline NIFM state.
#[derive(Debug, Default)]
pub struct NifmState {
    wireless_enabled: bool,
    ethernet_enabled: bool,
    background_request_enabled: bool,
}

impl NifmState {
    /// Creates a new offline [`NifmState`] with all radios disabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            wireless_enabled: false,
            ethernet_enabled: false,
            background_request_enabled: false,
        }
    }
}

/// Horizon OS `nifm:u` / `nifm:s` root service (`nifm::IStaticService`).
#[derive(Debug)]
pub struct NifmStaticService {
    service_name: &'static str,
    state: Arc<Mutex<NifmState>>,
}

impl NifmStaticService {
    /// Creates a new `nifm:u` or `nifm:s` root service sharing `state`.
    #[must_use]
    pub const fn new(service_name: &'static str, state: Arc<Mutex<NifmState>>) -> Self {
        Self {
            service_name,
            state,
        }
    }
}

impl ServiceHandler for NifmStaticService {
    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nifm::IStaticService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NIFM_STATIC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            4 | 5 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(NifmGeneralService::new(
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

/// Horizon OS `nifm::IGeneralService` sub-interface.
#[derive(Debug)]
pub struct NifmGeneralService {
    service_name: &'static str,
    state: Arc<Mutex<NifmState>>,
}

impl NifmGeneralService {
    /// Creates a new `nifm::IGeneralService` sharing `state`.
    #[must_use]
    pub const fn new(service_name: &'static str, state: Arc<Mutex<NifmState>>) -> Self {
        Self {
            service_name,
            state,
        }
    }
}

impl ServiceHandler for NifmGeneralService {
    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nifm::IGeneralService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NIFM_GENERAL_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => IpcResponse::ok_raw(NIFM_DEFAULT_CLIENT_ID.to_le_bytes().to_vec()),
            4 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(NifmRequest::new(
                    self.service_name,
                )))],
                always_move_handles: false,
            },
            12 | 15 => IpcResponse::err(NIFM_NO_INTERNET_CONNECTION),
            16 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.wireless_enabled = flag != 0;
                IpcResponse::ok()
            }
            17 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.wireless_enabled)])
            }
            // GetInternetConnectionStatus: (interface_type=Invalid(0), wifi_strength=0, status=0).
            18 => IpcResponse::ok_raw(vec![0_u8, 0, 0]),
            19 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.ethernet_enabled = flag != 0;
                IpcResponse::ok()
            }
            20 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.ethernet_enabled)])
            }
            21 | 22 => IpcResponse::ok_raw(vec![0_u8]),
            33 => IpcResponse::ok(),
            34 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.background_request_enabled = flag != 0;
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nifm::IRequest` offline network request object.
#[derive(Debug)]
pub struct NifmRequest {
    service_name: &'static str,
    state: NifmRequestState,
    requirement_preset: u32,
    confirmation_option: u8,
    event1: Option<KernelObjectHandle>,
    event2: Option<KernelObjectHandle>,
}

impl NifmRequest {
    /// Creates a new unsubmitted offline `nifm::IRequest`.
    #[must_use]
    pub const fn new(service_name: &'static str) -> Self {
        Self {
            service_name,
            state: NifmRequestState::NotSubmitted,
            requirement_preset: 0,
            confirmation_option: 0,
            event1: None,
            event2: None,
        }
    }

    fn handle_get_events(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let h1 = if let Some(h) = self.event1 {
            h
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.event1 = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        let h2 = if let Some(h) = self.event2 {
            h
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.event2 = Some(h);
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
            out_objects: vec![OutObject::CopyHandle(h1), OutObject::CopyHandle(h2)],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for NifmRequest {
    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nifm::IRequest"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NIFM_REQUEST_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok_raw((self.state as u32).to_le_bytes().to_vec()),
            1 => IpcResponse::err(NIFM_NO_INTERNET_CONNECTION),
            2 => self.handle_get_events(ctx),
            3 => {
                self.state = NifmRequestState::NotSubmitted;
                IpcResponse::ok()
            }
            4 => {
                if self.state == NifmRequestState::NotSubmitted {
                    self.state = NifmRequestState::OnHold;
                }
                IpcResponse::ok()
            }
            6 => {
                let Some(preset) = req
                    .raw_in
                    .get(..4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map(u32::from_le_bytes)
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.requirement_preset = preset;
                IpcResponse::ok()
            }
            11 => {
                let Some(&opt) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.confirmation_option = opt;
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(h) = self.event1.take() {
            let _ = ctx.release_service_ref(h);
        }
        if let Some(h) = self.event2.take() {
            let _ = ctx.release_service_ref(h);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    fn empty_unpadded_cmif(cmd_id: u32) -> [u8; 256] {
        let mut buf = [0_u8; 256];
        buf[0..4].copy_from_slice(&4_u32.to_le_bytes());
        buf[4..8].copy_from_slice(&6_u32.to_le_bytes());
        buf[16..20].copy_from_slice(b"SFCI");
        buf[24..28].copy_from_slice(&cmd_id.to_le_bytes());
        buf
    }

    #[test]
    fn nifm_general_service_and_request_offline_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(NifmState::new()));
        let s1 = Arc::clone(&state);
        router
            .registry_mut()
            .register("nifm:u", move || {
                Box::new(NifmStaticService::new("nifm:u", Arc::clone(&s1)))
            })
            .unwrap();
        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "nifm:u");
        let mut mem = MockGuestMem::new();

        assert_eq!(NIFM_NO_INTERNET_CONNECTION.module(), 110);
        assert_eq!(NIFM_NO_INTERNET_CONNECTION.description(), 300);
        let static_srv = NifmStaticService::new("nifm:u", Arc::clone(&state));
        assert_eq!(static_srv.service_name(), "nifm:u");
        assert_eq!(static_srv.interface_name(), "nifm::IStaticService");
        assert_eq!(static_srv.command_table().len(), NIFM_STATIC_COMMANDS.len());
        let gen_srv = NifmGeneralService::new("nifm:u", Arc::clone(&state));
        assert_eq!(gen_srv.service_name(), "nifm:u");
        assert_eq!(gen_srv.interface_name(), "nifm::IGeneralService");
        assert_eq!(gen_srv.command_table().len(), NIFM_GENERAL_COMMANDS.len());
        let req_srv = NifmRequest::new("nifm:u");
        assert_eq!(req_srv.service_name(), "nifm:u");
        assert_eq!(req_srv.interface_name(), "nifm::IRequest");
        assert_eq!(req_srv.command_table().len(), NIFM_REQUEST_COMMANDS.len());

        // Unknown root cmd fails closed.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                root_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // CreateGeneralService (5) & Old (4).
        let gen_old = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(gen_old.result, ResultCode::SUCCESS);
        let gen_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(gen_resp.result, ResultCode::SUCCESS);
        let gen_sess = resolve_move_session(&kernel, gen_resp.move_handles[0]);

        // GetClientId (1) -> 1.
        let cid = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            gen_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(
            u64::from_le_bytes(cid.raw_out[..8].try_into().unwrap()),
            NIFM_DEFAULT_CLIENT_ID
        );

        // Offline IP queries fail deterministically with NIFM_NO_INTERNET_CONNECTION.
        for cmd in [12_u32, 15] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    gen_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
                )
                .result,
                NIFM_NO_INTERNET_CONNECTION
            );
        }
    }

    #[test]
    fn nifm_general_service_radio_toggles_and_status() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(NifmState::new()));
        let state_check = Arc::clone(&state);
        router
            .registry_mut()
            .register("nifm:u", move || {
                Box::new(NifmStaticService::new("nifm:u", Arc::clone(&state)))
            })
            .unwrap();
        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "nifm:u");
        let mut mem = MockGuestMem::new();
        let gen_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        let gen_sess = resolve_move_session(&kernel, gen_resp.move_handles[0]);

        // Wireless/Ethernet toggles & offline status.
        for cmd in [16_u32, 19, 34] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                gen_sess,
                &mut mem,
                &empty_unpadded_cmif(cmd),
            );
            assert_eq!(r.result, ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let mut call_gen = |cmd: u32, raw: &[u8]| {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
            send_cmif(&mut router, &mut kernel, caller, gen_sess, &mut mem, &req)
        };
        assert_eq!(call_gen(17, &[]).raw_out[0], 0);
        assert_eq!(call_gen(16, &[1_u8]).result, ResultCode::SUCCESS);
        assert_eq!(call_gen(17, &[]).raw_out[0], 1);
        assert_eq!(call_gen(20, &[]).raw_out[0], 0);
        assert_eq!(call_gen(19, &[1_u8]).result, ResultCode::SUCCESS);
        assert_eq!(call_gen(20, &[]).raw_out[0], 1);
        let st18 = call_gen(18, &[]);
        assert_eq!(st18.result, ResultCode::SUCCESS);
        assert_eq!(&st18.raw_out[..3], &[0, 0, 0]);
        let r21 = call_gen(21, &[]);
        assert_eq!(r21.result, ResultCode::SUCCESS);
        assert_eq!(r21.raw_out[0], 0);
        let r22 = call_gen(22, &[]);
        assert_eq!(r22.result, ResultCode::SUCCESS);
        assert_eq!(r22.raw_out[0], 0);
        assert_eq!(call_gen(33, &[]).result, ResultCode::SUCCESS);
        assert_eq!(call_gen(34, &[1_u8]).result, ResultCode::SUCCESS);
        assert!(state_check.lock().unwrap().background_request_enabled);
        assert_eq!(call_gen(34, &[0_u8]).result, ResultCode::SUCCESS);
        assert!(!state_check.lock().unwrap().background_request_enabled);
        assert_eq!(call_gen(99, &[]).result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }

    #[test]
    fn nifm_request_state_transitions_and_events() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(NifmState::new()));
        router
            .registry_mut()
            .register("nifm:s", move || {
                Box::new(NifmStaticService::new("nifm:s", Arc::clone(&state)))
            })
            .unwrap();
        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "nifm:s");
        let mut mem = MockGuestMem::new();
        let gen_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        let gen_sess = resolve_move_session(&kernel, gen_resp.move_handles[0]);
        let req_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            gen_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(req_resp.result, ResultCode::SUCCESS);
        let req_sess = resolve_move_session(&kernel, req_resp.move_handles[0]);

        let st0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            req_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(u32::from_le_bytes(st0.raw_out[..4].try_into().unwrap()), 1);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                req_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            NIFM_NO_INTERNET_CONNECTION
        );

        let ev1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            req_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        let ev2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            req_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(ev1.copy_handles.len(), 2);
        assert_eq!(
            kernel.handle_table().resolve(ev1.copy_handles[0]).unwrap(),
            kernel.handle_table().resolve(ev2.copy_handles[0]).unwrap()
        );

        // Submit (4) -> OnHold (2); Cancel (3) -> NotSubmitted (1).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                req_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let st1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            req_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(u32::from_le_bytes(st1.raw_out[..4].try_into().unwrap()), 2);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                req_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let st2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            req_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(u32::from_le_bytes(st2.raw_out[..4].try_into().unwrap()), 1);
        let crate::handle_table::ResolvedHandle::Object(ev_obj1) =
            kernel.handle_table().resolve(ev1.copy_handles[0]).unwrap()
        else {
            panic!("expected event1");
        };
        let crate::handle_table::ResolvedHandle::Object(ev_obj2) =
            kernel.handle_table().resolve(ev1.copy_handles[1]).unwrap()
        else {
            panic!("expected event2");
        };
        for h in [
            ev1.copy_handles[0],
            ev1.copy_handles[1],
            ev2.copy_handles[0],
            ev2.copy_handles[1],
        ] {
            let _ = kernel.dispatch_svc(
                caller,
                crate::svc::SvcRequest::CloseHandle { handle: h },
                None,
            );
        }
        router.reclaim_session(&mut kernel, req_sess);
        assert!(kernel.objects().get(ev_obj1).is_err());
        assert!(kernel.objects().get(ev_obj2).is_err());
    }

    #[test]
    fn nifm_request_presets_and_error_paths() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(NifmState::new()));
        router
            .registry_mut()
            .register("nifm:s", move || {
                Box::new(NifmStaticService::new("nifm:s", Arc::clone(&state)))
            })
            .unwrap();
        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "nifm:s");
        let mut mem = MockGuestMem::new();
        let gen_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        let gen_sess = resolve_move_session(&kernel, gen_resp.move_handles[0]);
        let req_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            gen_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        let req_sess = resolve_move_session(&kernel, req_resp.move_handles[0]);

        // SetRequirementPreset (6) & SetConnectionConfirmationOption (11).
        for cmd in [6_u32, 11] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    req_sess,
                    &mut mem,
                    &empty_unpadded_cmif(cmd),
                )
                .result,
                ResultCode::CMIF_INVALID_IN_RAW_SIZE
            );
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                req_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &2_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                req_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[1_u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                req_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        router.reclaim_session(&mut kernel, req_sess);
    }
}
