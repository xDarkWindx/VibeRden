//! Horizon OS `hid` pure Layer 1 service (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - [`HidServer`] (`hid::IHidServer`): `CreateAppletResource` (0) and explicit `StubOk` commands
//!   required by `libnx` `padConfigureInput` (`100`, `102`, `103`, `109`, `120`, `122`).
//! - [`AppletResource`] (`hid::IAppletResource`): `GetSharedMemoryHandle` (0) returning a
//!   persistent service-owned `KSharedMemory` (`0x40000` bytes, `Perm_R` user) backed by
//!   `ctx.hid_shared_memory_paddr()`, released in `on_close`.

use viberden_types::{ByteLen, KernelObjectHandle};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::kernel_objects::KSharedMemory;
use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;

/// Exact Horizon OS HID shared memory size (`0x40000` bytes = 256 KiB).
pub const HID_SHARED_MEMORY_SIZE: usize = 0x40000;

/// Static command table for `hid::IHidServer`.
pub const HID_SERVER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateAppletResource",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "ActivateTouchScreen",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "SetSupportedNpadStyleSet",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "SetSupportedNpadIdType",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "ActivateNpad",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 109,
        name: "ActivateNpadWithRevision",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 120,
        name: "SetNpadJoyHoldType",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 122,
        name: "SetNpadJoyAssignmentModeSingleByDefault",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Static command table for `hid::IAppletResource`.
pub const HID_APPLET_RESOURCE_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetSharedMemoryHandle",
    status: ServiceCmdStatus::Implemented,
}];

/// Horizon OS `hid::IHidServer` service handler.
#[derive(Debug, Default)]
pub struct HidServer;

impl HidServer {
    /// Creates a new `hid::IHidServer` session handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for HidServer {
    fn service_name(&self) -> &'static str {
        "hid"
    }

    fn interface_name(&self) -> &'static str {
        "hid::IHidServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HID_SERVER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if req.caller_pid.is_none() {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                let Some(aruid) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(AppletResource::new(aruid)))],
                    always_move_handles: false,
                }
            }
            11 | 100 | 102 | 103 | 109 | 120 | 122 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `hid::IAppletResource` sub-interface owning a persistent `KSharedMemory` handle.
#[derive(Debug)]
pub struct AppletResource {
    aruid: u64,
    shm_handle: Option<KernelObjectHandle>,
}

impl AppletResource {
    /// Creates a new `hid::IAppletResource` for `aruid`.
    #[must_use]
    pub const fn new(aruid: u64) -> Self {
        Self {
            aruid,
            shm_handle: None,
        }
    }

    /// Returns the Applet Resource User ID (`ARUID`) bound to this resource.
    #[must_use]
    pub const fn aruid(&self) -> u64 {
        self.aruid
    }

    fn handle_get_shared_memory_handle(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(existing) = self.shm_handle {
            existing
        } else {
            let Some(paddr) = ctx.hid_shared_memory_paddr() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            let shm = KSharedMemory {
                paddr,
                size: ByteLen::new(HID_SHARED_MEMORY_SIZE as u64),
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            };
            match ctx.create_owned_shared_memory(shm) {
                Ok(h) => {
                    self.shm_handle = Some(h);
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

impl ServiceHandler for AppletResource {
    fn service_name(&self) -> &'static str {
        "hid"
    }

    fn interface_name(&self) -> &'static str {
        "hid::IAppletResource"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HID_APPLET_RESOURCE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            self.handle_get_shared_memory_handle(ctx)
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(obj_h) = self.shm_handle.take() {
            let _ = ctx.release_service_ref(obj_h);
        }
    }
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::ResolvedHandle;
    use crate::ipc::{IpcBridge, IpcRouter, ServiceGapKind};
    use crate::kernel_objects::KObject;
    use crate::services::test_harness::{
        HID_SHM_PADDR, MockGuestMem, build_cmif_req, make_kernel, open_direct_session,
        resolve_move_session, send_cmif,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end HID shmem lifecycle and padConfigureInput stub coverage"
    )]
    fn hid_applet_resource_shmem_lifecycle_and_pad_configure_stubs() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router.set_hid_shared_memory_paddr(Some(HID_SHM_PADDR));
        router
            .registry_mut()
            .register("hid", || Box::new(HidServer::new()))
            .expect("register hid");
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        // CreateAppletResource (0) validation: missing send_pid and truncated raw_in fail.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &0x42_u64.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            read_u64_le(&0x1122_3344_5566_7788_u64.to_le_bytes(), 0),
            Some(0x1122_3344_5566_7788)
        );
        assert_eq!(read_u64_le(&[0u8; 7], 0), None);
        assert_eq!(AppletResource::new(0x42).aruid(), 0x42);

        // CreateAppletResource (0) -> IAppletResource
        let create_req = build_cmif_req(true, &[], &[], &[], &[], &[], 0, &0x42_u64.to_le_bytes());
        let resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &create_req,
        );
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let res_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // GetSharedMemoryHandle (0) -> persistent owned KSharedMemory (0x40000 B, Perm_R user).
        let shm_req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            res_sess,
            &mut mem,
            &shm_req,
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        let gh1 = r1.copy_handles[0];
        let obj1 = match kernel.handle_table().resolve(gh1).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected SharedMemory, got {other:?}"),
        };
        match kernel.objects().get(obj1).expect("obj") {
            KObject::SharedMemory(shm) => {
                assert_eq!(shm.paddr, HID_SHM_PADDR);
                assert_eq!(shm.size, ByteLen::new(0x40000));
                assert_eq!(shm.user_permission, MemoryPermission::READ);
            }
            other => panic!("expected SharedMemory, got {other:?}"),
        }

        // Closing guest handle keeps service-owned object alive for redelivery.
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh1 },
            None,
        );
        assert!(kernel.objects().get(obj1).is_ok());
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            res_sess,
            &mut mem,
            &shm_req,
        );
        let gh2 = r2.copy_handles[0];
        let obj2 = match kernel.handle_table().resolve(gh2).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected SharedMemory, got {other:?}"),
        };
        assert_eq!(obj1, obj2);

        // Close guest copy + reclaim IAppletResource -> on_close reclaims kernel slot.
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh2 },
            None,
        );
        router.reclaim_session(&mut kernel, res_sess);
        assert!(kernel.objects().get(obj1).is_err());

        // All 7 declared StubOk commands (ActivateTouchScreen + padConfigureInput) succeed and are
        // counted as StubOkCommand.
        for cmd_id in [11_u32, 100, 102, 103, 109, 120, 122] {
            let req = build_cmif_req(true, &[], &[], &[], &[], &[], cmd_id, &[0u8; 16]);
            let resp = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &req);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            assert!(
                router
                    .gaps()
                    .ranked_entries()
                    .into_iter()
                    .any(|e| e.key.cmd_id == cmd_id
                        && e.key.gap_kind == ServiceGapKind::StubOkCommand),
                "cmd {cmd_id} must be recorded as StubOkCommand"
            );
        }
    }
}
