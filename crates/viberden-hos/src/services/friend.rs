//! Horizon OS `friend:u` deterministic offline friend service (`#![forbid(unsafe_code)]`).
//!
//! Implements `friend::IServiceCreator`, `friend::IFriendService`, and
//! `friend::INotificationService` with an empty offline friend list and zero host network access.

use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Horizon OS `friend` result code: notification queue empty (`module = 121, desc = 15`).
pub const FRIEND_NOTIFICATION_QUEUE_EMPTY: ResultCode = ResultCode::from_raw(0x0000_1E79);

/// Static command table for `friend::IServiceCreator` (`friend:u`).
pub const FRIEND_CREATOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateFriendService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateNotificationService",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `friend::IFriendService`.
pub const FRIEND_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetCompletionEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Cancel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10100,
        name: "GetFriendListIds",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10101,
        name: "GetFriendList",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10120,
        name: "CheckFriendListAvailability",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10400,
        name: "GetBlockedUserListIds",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10420,
        name: "CheckBlockedUserListAvailability",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10601,
        name: "DeclareCloseOnlinePlaySession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10610,
        name: "UpdateUserPresence",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20100,
        name: "GetFriendCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20101,
        name: "GetNewlyFriendCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20200,
        name: "GetReceivedFriendRequestCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22010,
        name: "GetReceivedFriendInvitationCountCache",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `friend::INotificationService`.
pub const FRIEND_NOTIFICATION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Clear",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Pop",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Shared per-session offline friend service state.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct FriendState {
    offline_rejections: u64,
}

impl FriendState {
    /// Creates a new offline [`FriendState`] with zero rejections.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            offline_rejections: 0,
        }
    }

    /// Returns the number of deterministic offline rejections (`FRIEND_NOTIFICATION_QUEUE_EMPTY`)
    /// returned by `friend::INotificationService::Pop` so far.
    #[must_use]
    pub const fn offline_rejections(&self) -> u64 {
        self.offline_rejections
    }
}

/// Horizon OS `friend:u` root service (`friend::IServiceCreator`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct FriendServiceCreator {
    state: Option<Arc<Mutex<FriendState>>>,
}

impl FriendServiceCreator {
    /// Creates a new `friend:u` service creator.
    #[must_use]
    pub const fn new() -> Self {
        Self { state: None }
    }

    /// Creates a new `friend:u` service creator sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<FriendState>>) -> Self {
        Self { state: Some(state) }
    }
}

impl ServiceHandler for FriendServiceCreator {
    crate::ipc::saved_service!(FriendServiceCreator);

    fn service_name(&self) -> &'static str {
        "friend:u"
    }

    fn interface_name(&self) -> &'static str {
        "friend::IServiceCreator"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FRIEND_CREATOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(FriendService::new()))],
                always_move_handles: false,
            },
            1 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let notif = match &self.state {
                    Some(state) => FriendNotificationService::with_state(Arc::clone(state)),
                    None => FriendNotificationService::new(),
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(notif))],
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

/// Horizon OS `friend::IFriendService` deterministic offline implementation (empty list).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct FriendService {
    completion_event: Option<KernelObjectHandle>,
}

impl FriendService {
    /// Creates a new offline `friend::IFriendService`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            completion_event: None,
        }
    }

    fn handle_get_completion_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(h) = self.completion_event {
            h
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.completion_event = Some(h);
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

impl ServiceHandler for FriendService {
    crate::ipc::saved_service!(FriendService);

    fn service_name(&self) -> &'static str {
        "friend:u"
    }

    fn interface_name(&self) -> &'static str {
        "friend::IFriendService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FRIEND_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_get_completion_event(ctx),
            1 | 10601 | 10610 => IpcResponse::ok(),
            10100 | 10101 | 10400 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            10120 | 10420 => IpcResponse::ok_raw(vec![1_u8]),
            20100 | 20101 | 20200 | 22010 => IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(h) = self.completion_event.take() {
            let _ = ctx.release_service_ref(h);
        }
    }
}

/// Horizon OS `friend::INotificationService` deterministic offline implementation.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct FriendNotificationService {
    state: Option<Arc<Mutex<FriendState>>>,
    event: Option<KernelObjectHandle>,
}

impl FriendNotificationService {
    /// Creates a new offline `friend::INotificationService`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: None,
            event: None,
        }
    }

    /// Creates a new offline `friend::INotificationService` sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<FriendState>>) -> Self {
        Self {
            state: Some(state),
            event: None,
        }
    }

    fn handle_get_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(h) = self.event {
            h
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.event = Some(h);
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

impl ServiceHandler for FriendNotificationService {
    crate::ipc::saved_service!(FriendNotificationService);

    fn service_name(&self) -> &'static str {
        "friend:u"
    }

    fn interface_name(&self) -> &'static str {
        "friend::INotificationService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FRIEND_NOTIFICATION_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_get_event(ctx),
            1 => IpcResponse::ok(),
            2 => {
                if let Some(state) = &self.state
                    && let Ok(mut guard) = state.lock()
                {
                    guard.offline_rejections = guard.offline_rejections.saturating_add(1);
                }
                IpcResponse::err(FRIEND_NOTIFICATION_QUEUE_EMPTY)
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(h) = self.event.take() {
            let _ = ctx.release_service_ref(h);
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    #[test]
    fn friend_service_and_notification_offline_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("friend:u", || Box::new(FriendServiceCreator::new()))
            .unwrap();
        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "friend:u");
        let mut mem = MockGuestMem::new();

        assert_eq!(FRIEND_NOTIFICATION_QUEUE_EMPTY.module(), 121);
        assert_eq!(FRIEND_NOTIFICATION_QUEUE_EMPTY.description(), 15);
        let creator = FriendServiceCreator::new();
        assert_eq!(creator.service_name(), "friend:u");
        assert_eq!(creator.interface_name(), "friend::IServiceCreator");
        assert_eq!(creator.command_table().len(), FRIEND_CREATOR_COMMANDS.len());
        let f_srv = FriendService::new();
        assert_eq!(f_srv.service_name(), "friend:u");
        assert_eq!(f_srv.interface_name(), "friend::IFriendService");
        assert_eq!(f_srv.command_table().len(), FRIEND_SERVICE_COMMANDS.len());
        let n_srv = FriendNotificationService::new();
        assert_eq!(n_srv.service_name(), "friend:u");
        assert_eq!(n_srv.interface_name(), "friend::INotificationService");
        assert_eq!(
            n_srv.command_table().len(),
            FRIEND_NOTIFICATION_COMMANDS.len()
        );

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

        // CreateFriendService (0).
        let fs_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(fs_resp.result, ResultCode::SUCCESS);
        let fs_sess = resolve_move_session(&kernel, fs_resp.move_handles[0]);

        // GetCompletionEvent (0) returns persistent event.
        let ev1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let ev2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(
            kernel.handle_table().resolve(ev1.copy_handles[0]).unwrap(),
            kernel.handle_table().resolve(ev2.copy_handles[0]).unwrap()
        );

        // Cancel / presence / empty lists / availability / zero counts.
        for cmd in [1_u32, 10601, 10610] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    fs_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        for cmd in [10100_u32, 10101, 10400, 20100, 20101, 20200, 22010] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(u32::from_le_bytes(r.raw_out[..4].try_into().unwrap()), 0);
        }
        for cmd in [10120_u32, 10420] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(r.raw_out[0], 1);
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99999, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        let crate::handle_table::ResolvedHandle::Object(ev_obj) =
            kernel.handle_table().resolve(ev1.copy_handles[0]).unwrap()
        else {
            panic!("expected completion event");
        };
        for h in [ev1.copy_handles[0], ev2.copy_handles[0]] {
            let _ = kernel.dispatch_svc(
                caller,
                crate::svc::SvcRequest::CloseHandle { handle: h },
                None,
            );
        }
        router.reclaim_session(&mut kernel, fs_sess);
        assert!(kernel.objects().get(ev_obj).is_err());
    }

    #[test]
    fn friend_notification_service_offline_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("friend:u", || Box::new(FriendServiceCreator::new()))
            .unwrap();
        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "friend:u");
        let mut mem = MockGuestMem::new();

        // CreateNotificationService (1) requires >= 16-byte UserId; exact 16-byte raw_in succeeds.
        let mut exact16 = [0_u8; 256];
        exact16[0..4].copy_from_slice(&4_u32.to_le_bytes());
        exact16[4..8].copy_from_slice(&10_u32.to_le_bytes());
        exact16[16..20].copy_from_slice(b"SFCI");
        exact16[24..28].copy_from_slice(&1_u32.to_le_bytes());
        exact16[32..48].copy_from_slice(&[2_u8; 16]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                root_sess,
                &mut mem,
                &exact16
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                root_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        let notif_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[1_u8; 16]),
        );
        assert_eq!(notif_resp.result, ResultCode::SUCCESS);
        let notif_sess = resolve_move_session(&kernel, notif_resp.move_handles[0]);
        let ne1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            notif_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let ne2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            notif_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(
            kernel.handle_table().resolve(ne1.copy_handles[0]).unwrap(),
            kernel.handle_table().resolve(ne2.copy_handles[0]).unwrap()
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                notif_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                notif_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
            )
            .result,
            FRIEND_NOTIFICATION_QUEUE_EMPTY
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                notif_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        let crate::handle_table::ResolvedHandle::Object(ne_obj) =
            kernel.handle_table().resolve(ne1.copy_handles[0]).unwrap()
        else {
            panic!("expected notification event");
        };
        for h in [ne1.copy_handles[0], ne2.copy_handles[0]] {
            let _ = kernel.dispatch_svc(
                caller,
                crate::svc::SvcRequest::CloseHandle { handle: h },
                None,
            );
        }
        router.reclaim_session(&mut kernel, notif_sess);
        assert!(kernel.objects().get(ne_obj).is_err());
    }

    #[test]
    fn friend_tracks_offline_rejections_on_notification_pop() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(FriendState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("friend:u", move || {
                Box::new(FriendServiceCreator::with_state(Arc::clone(&state_ref)))
            })
            .unwrap();
        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "friend:u");
        let mut mem = MockGuestMem::new();
        assert_eq!(state.lock().unwrap().offline_rejections(), 0);

        let notif_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[1_u8; 16]),
        );
        assert_eq!(notif_resp.result, ResultCode::SUCCESS);
        let notif_sess = resolve_move_session(&kernel, notif_resp.move_handles[0]);

        // Clear (1) succeeds and does not increment offline_rejections.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                notif_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().offline_rejections(), 0);

        // Pop (2) returns FRIEND_NOTIFICATION_QUEUE_EMPTY and increments offline_rejections.
        for expected in [1_u64, 2] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    notif_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
                )
                .result,
                FRIEND_NOTIFICATION_QUEUE_EMPTY
            );
            assert_eq!(state.lock().unwrap().offline_rejections(), expected);
        }
    }
}
