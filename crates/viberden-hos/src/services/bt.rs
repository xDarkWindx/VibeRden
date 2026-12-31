//! Horizon OS `bt` (`nn::bluetooth::IBluetoothUser`) pure Layer 1 service
//! (`#![forbid(unsafe_code)]`).
//!
//! Titles that support BLE accessories (the Poke Ball Plus) call `nn::bluetooth::InitializeBle`,
//! which opens `bt` and registers for BLE events. No BLE device is ever paired in a session, so the
//! event exists but is never signaled.
//!
//! Implements `RegisterBleEvent` (cmd 9): a persistent owned `KEvent`, released in `on_close`.

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Command table for `nn::bluetooth::IBluetoothUser`.
pub const BT_USER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 9,
    name: "RegisterBleEvent",
    status: ServiceCmdStatus::Implemented,
}];

/// Horizon OS `bt` root interface (`nn::bluetooth::IBluetoothUser`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct BluetoothUser {
    ble_event: Option<KernelObjectHandle>,
}

impl BluetoothUser {
    /// Creates a fresh `bt` session.
    #[must_use]
    pub const fn new() -> Self {
        Self { ble_event: None }
    }

    fn handle_register_ble_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let ev = if let Some(existing) = self.ble_event {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.ble_event = Some(h);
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
            out_objects: vec![OutObject::CopyHandle(ev)],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for BluetoothUser {
    crate::ipc::saved_service!(BluetoothUser);

    fn service_name(&self) -> &'static str {
        "bt"
    }

    fn interface_name(&self) -> &'static str {
        "nn::bluetooth::IBluetoothUser"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BT_USER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 9 {
            return self.handle_register_ble_event(ctx);
        }
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.ble_event.take() {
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
    fn register_ble_event_returns_one_persistent_event() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("bt", || Box::new(BluetoothUser::new()))
            .expect("register bt");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "bt");
        let mut mem = MockGuestMem::new();
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 9, &[]);

        let first = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(first.result, ResultCode::SUCCESS);
        assert_eq!(first.copy_handles.len(), 1);
        let second = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(second.copy_handles.len(), 1);
        let resolve = |h| match kernel.handle_table().resolve(h) {
            Ok(ResolvedHandle::Object(obj)) => Some(obj),
            _ => None,
        };
        let ev1 = resolve(first.copy_handles[0]).expect("event");
        assert_eq!(resolve(second.copy_handles[0]), Some(ev1));

        let other = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(other.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }
}
