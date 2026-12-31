//! Horizon OS `btm:u` (`nn::btm::IBtmUser` / `nn::btm::IBtmUserCore`) pure Layer 1 service
//! (`#![forbid(unsafe_code)]`).
//!
//! `nn::btm::user::InitializeBtmUserInterface` (BLE accessories such as the Poke Ball Plus) opens
//! `btm:u`, takes the core interface and acquires its BLE events. No BLE device is ever scanned,
//! connected or paired in a session, so each event is valid but never signaled.
//!
//! Implements:
//! - `IBtmUser::GetCore` (cmd 0): returns an [`BtmUserCore`] sub-interface.
//! - `IBtmUserCore::AcquireBleScanEvent` (0), `AcquireBleConnectionEvent` (17),
//!   `AcquireBleServiceDiscoveryEvent` (26), `AcquireBleMtuConfigEvent` (33): `is_valid = true`
//!   plus a persistent owned `KEvent` per kind, released in `on_close`.

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Command table for `nn::btm::IBtmUser`.
pub const BTM_USER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetCore",
    status: ServiceCmdStatus::Implemented,
}];

/// Command table for `nn::btm::IBtmUserCore`.
pub const BTM_USER_CORE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "AcquireBleScanEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "AcquireBleConnectionEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 26,
        name: "AcquireBleServiceDiscoveryEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 33,
        name: "AcquireBleMtuConfigEvent",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `btm:u` root interface (`nn::btm::IBtmUser`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct BtmUser;

impl BtmUser {
    /// Creates a fresh `btm:u` session.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for BtmUser {
    crate::ipc::saved_service!(BtmUser);

    fn service_name(&self) -> &'static str {
        "btm:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::btm::IBtmUser"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BTM_USER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            return IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(BtmUserCore::new()))],
                always_move_handles: false,
            };
        }
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// BLE event kinds exposed by `IBtmUserCore`, in command order.
const BLE_EVENT_CMDS: [u32; 4] = [0, 17, 26, 33];

/// Horizon OS `nn::btm::IBtmUserCore` sub-interface.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct BtmUserCore {
    events: [Option<KernelObjectHandle>; 4],
}

impl BtmUserCore {
    /// Creates a fresh core interface with no event created yet.
    #[must_use]
    pub const fn new() -> Self {
        Self { events: [None; 4] }
    }

    fn acquire_event(&mut self, ctx: &mut IpcContext<'_>, slot: usize) -> IpcResponse {
        let Some(entry) = self.events.get_mut(slot) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let ev = if let Some(existing) = *entry {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    *entry = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            // `Out<bool> is_valid`.
            raw_out: vec![1],
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(ev)],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for BtmUserCore {
    crate::ipc::saved_service!(BtmUserCore);

    fn service_name(&self) -> &'static str {
        "btm:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::btm::IBtmUserCore"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BTM_USER_CORE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if let Some(slot) = BLE_EVENT_CMDS.iter().position(|&c| c == req.cmd_id) {
            return self.acquire_event(ctx, slot);
        }
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        for ev in self.events.iter_mut().filter_map(Option::take) {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::ResolvedHandle;
    use crate::ipc::IpcRouter;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    fn core_events_are_valid_distinct_and_persistent() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("btm:u", || Box::new(BtmUser::new()))
            .expect("register btm:u");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "btm:u");
        let mut mem = MockGuestMem::new();
        let get_core = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let core = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &get_core);
        assert_eq!(core.result, ResultCode::SUCCESS);
        assert_eq!(core.move_handles.len(), 1);
        let core_sess =
            crate::services::test_harness::resolve_move_session(&kernel, core.move_handles[0]);

        let mut seen = Vec::new();
        for cmd in BLE_EVENT_CMDS {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]);
            let first = send_cmif(&mut router, &mut kernel, caller, core_sess, &mut mem, &req);
            assert_eq!(first.result, ResultCode::SUCCESS);
            assert_eq!(first.raw_out.first().copied(), Some(1));
            let again = send_cmif(&mut router, &mut kernel, caller, core_sess, &mut mem, &req);
            let obj = |h| match kernel.handle_table().resolve(h) {
                Ok(ResolvedHandle::Object(o)) => Some(o),
                _ => None,
            };
            let ev = obj(first.copy_handles[0]).expect("event");
            assert_eq!(obj(again.copy_handles[0]), Some(ev));
            assert!(!seen.contains(&ev));
            seen.push(ev);
        }
        let other = build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                core_sess,
                &mut mem,
                &other
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
    }
}
