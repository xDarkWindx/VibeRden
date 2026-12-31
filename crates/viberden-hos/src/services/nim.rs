//! Horizon OS `nim:eca` (offline eShop access interface) and `ntc` (network time check) services
//! (`#![forbid(unsafe_code)]`).
//!
//! Per `docs/architecture.md §3.2`, neither service touches host networks or Nintendo servers:
//! - `nim:eca` exposes `IShopServiceAccessServer` -> `IShopServiceAccessor` -> `IShopServiceAsync`,
//!   fulfilling `Request` deterministically with an empty JSON body (`"{}"`) and signaling its
//!   completion `KEvent`.
//! - `ntc` exposes `IEnsureNetworkClockAvailabilityService`, completing `StartTask` immediately
//!   against the session's deterministic [`SessionClock`].
//!
//! Reference: `Vibeden/src/core/hle/service/nim/nim.cpp`.

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;
use crate::services::time::SessionClock;

/// Static command table for `nim:eca` (`nn::nim::detail::IShopServiceAccessServerInterface`).
pub const NIM_ECA_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateServerInterface",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "IsLargeResourceAvailable",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "CreateServerInterface2",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `nn::nim::detail::IShopServiceAccessServer`.
pub const NIM_SHOP_SERVER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateAccessorInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nn::nim::detail::IShopServiceAccessor`.
pub const NIM_SHOP_ACCESSOR_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "CreateAsyncInterface",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nn::nim::detail::IShopServiceAsync`.
pub const NIM_SHOP_ASYNC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Cancel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetErrorCode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "Request",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "Prepare",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ntc` (`nn::ntc::detail::service::IStaticService`).
pub const NTC_STATIC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "OpenEnsureNetworkClockAvailabilityService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "SuspendAutonomicTimeCorrection",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "ResumeAutonomicTimeCorrection",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Static command table for `nn::ntc::detail::service::IEnsureNetworkClockAvailabilityService`.
pub const NTC_ENSURE_CLOCK_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "StartTask",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetFinishNotificationEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetResult",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "Cancel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "IsProcessing",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetServerTime",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `nim:eca` root service (`nn::nim::detail::IShopServiceAccessServerInterface`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct NimEcaService;

impl NimEcaService {
    /// Creates a new `nim:eca` service instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for NimEcaService {
    crate::ipc::saved_service!(NimEcaService);

    fn service_name(&self) -> &'static str {
        "nim:eca"
    }

    fn interface_name(&self) -> &'static str {
        "nn::nim::detail::IShopServiceAccessServerInterface"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NIM_ECA_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 5 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    ShopServiceAccessServer::new(),
                ))],
                always_move_handles: false,
            },
            4 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok_raw(vec![0_u8])
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nn::nim::detail::IShopServiceAccessServer`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct ShopServiceAccessServer;

impl ShopServiceAccessServer {
    /// Creates a new `IShopServiceAccessServer` instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for ShopServiceAccessServer {
    crate::ipc::saved_service!(ShopServiceAccessServer);

    fn service_name(&self) -> &'static str {
        "nim:eca"
    }

    fn interface_name(&self) -> &'static str {
        "nn::nim::detail::IShopServiceAccessServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NIM_SHOP_SERVER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(ShopServiceAccessor::new()))],
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `nn::nim::detail::IShopServiceAccessor`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct ShopServiceAccessor;

impl ShopServiceAccessor {
    /// Creates a new `IShopServiceAccessor` instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for ShopServiceAccessor {
    crate::ipc::saved_service!(ShopServiceAccessor);

    fn service_name(&self) -> &'static str {
        "nim:eca"
    }

    fn interface_name(&self) -> &'static str {
        "nn::nim::detail::IShopServiceAccessor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NIM_SHOP_ACCESSOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            match ctx.create_owned_event(false) {
                Ok(ev) => IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![
                        OutObject::CopyHandle(ev),
                        OutObject::Interface(Box::new(ShopServiceAsync::new(ev))),
                    ],
                    always_move_handles: false,
                },
                Err(rc) => IpcResponse::err(rc),
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `nn::nim::detail::IShopServiceAsync` (deterministic offline JSON responder).
#[derive(Debug, viberden_state::SaveState)]
pub struct ShopServiceAsync {
    completion_event: Option<KernelObjectHandle>,
    error_code: u32,
    download_data: Vec<u8>,
}

impl ShopServiceAsync {
    /// Creates a new `IShopServiceAsync` owning `completion_event`.
    #[must_use]
    pub const fn new(completion_event: KernelObjectHandle) -> Self {
        Self {
            completion_event: Some(completion_event),
            error_code: 0,
            download_data: Vec::new(),
        }
    }
}

impl ServiceHandler for ShopServiceAsync {
    crate::ipc::saved_service!(ShopServiceAsync);

    fn service_name(&self) -> &'static str {
        "nim:eca"
    }

    fn interface_name(&self) -> &'static str {
        "nn::nim::detail::IShopServiceAsync"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NIM_SHOP_ASYNC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if let Some(ev) = self.completion_event {
                    let _ = ctx.clear_event(ev);
                }
                IpcResponse::ok()
            }
            1 => {
                let len = u64::try_from(self.download_data.len()).unwrap_or(u64::MAX);
                IpcResponse::ok_raw(len.to_le_bytes().to_vec())
            }
            2 => {
                let Some(offset_bytes) = req.raw_in.get(..8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(arr) = <[u8; 8]>::try_from(offset_bytes) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let offset = u64::from_le_bytes(arr);
                let out_cap = req.auto_out_cap(0);
                let slice = usize::try_from(offset)
                    .ok()
                    .and_then(|off| self.download_data.get(off..))
                    .map_or(&[][..], |tail| {
                        let n = out_cap.min(tail.len());
                        tail.get(..n).unwrap_or(&[])
                    });
                let actual_read = u64::try_from(slice.len()).unwrap_or(u64::MAX);
                let mut resp = IpcResponse::ok_raw(actual_read.to_le_bytes().to_vec());
                if !slice.is_empty() {
                    resp.push_auto_out(req, 0, slice.to_vec());
                }
                resp
            }
            3 => IpcResponse::ok_raw(self.error_code.to_le_bytes().to_vec()),
            4 => {
                // Offline deterministic completion: empty JSON object avoids parser failure in SDK clients.
                self.error_code = 0;
                self.download_data = b"{}".to_vec();
                if let Some(ev) = self.completion_event
                    && let Err(rc) = ctx.signal_event(ev)
                {
                    return IpcResponse::err(rc);
                }
                IpcResponse::ok()
            }
            5 => IpcResponse::ok(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.completion_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

/// Horizon OS `ntc` root service (`nn::ntc::detail::service::IStaticService`).
#[derive(Debug, viberden_state::SaveState)]
pub struct NtcStaticService {
    clock: SessionClock,
}

impl Default for NtcStaticService {
    fn default() -> Self {
        Self::new(SessionClock::new())
    }
}

impl NtcStaticService {
    /// Creates a new `ntc` service bound to the session's [`SessionClock`].
    #[must_use]
    pub const fn new(clock: SessionClock) -> Self {
        Self { clock }
    }
}

impl ServiceHandler for NtcStaticService {
    crate::ipc::saved_service!(NtcStaticService);

    fn service_name(&self) -> &'static str {
        "ntc"
    }

    fn interface_name(&self) -> &'static str {
        "nn::ntc::detail::service::IStaticService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NTC_STATIC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => match ctx.create_owned_event(false) {
                Ok(ev) => IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        EnsureNetworkClockAvailabilityService::new(self.clock.clone(), ev),
                    ))],
                    always_move_handles: false,
                },
                Err(rc) => IpcResponse::err(rc),
            },
            100 | 101 => {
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

/// Horizon OS `nn::ntc::detail::service::IEnsureNetworkClockAvailabilityService`.
#[derive(Debug, viberden_state::SaveState)]
pub struct EnsureNetworkClockAvailabilityService {
    clock: SessionClock,
    finished_event: Option<KernelObjectHandle>,
}

impl EnsureNetworkClockAvailabilityService {
    /// Creates a new `IEnsureNetworkClockAvailabilityService` owning `finished_event`.
    #[must_use]
    pub const fn new(clock: SessionClock, finished_event: KernelObjectHandle) -> Self {
        Self {
            clock,
            finished_event: Some(finished_event),
        }
    }
}

impl ServiceHandler for EnsureNetworkClockAvailabilityService {
    crate::ipc::saved_service!(EnsureNetworkClockAvailabilityService);

    fn service_name(&self) -> &'static str {
        "ntc"
    }

    fn interface_name(&self) -> &'static str {
        "nn::ntc::detail::service::IEnsureNetworkClockAvailabilityService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NTC_ENSURE_CLOCK_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if let Some(ev) = self.finished_event
                    && let Err(rc) = ctx.signal_event(ev)
                {
                    return IpcResponse::err(rc);
                }
                IpcResponse::ok()
            }
            1 => {
                let Some(ev) = self.finished_event else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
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
            2 => IpcResponse::ok(),
            3 => {
                if let Some(ev) = self.finished_event
                    && let Err(rc) = ctx.clear_event(ev)
                {
                    return IpcResponse::err(rc);
                }
                IpcResponse::ok()
            }
            4 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            5 => match self
                .clock
                .current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
            {
                Ok(secs) => IpcResponse::ok_raw(secs.to_le_bytes().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            },
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.finished_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::{PlatformFacts, hos_catalog};
    use viberden_memory_model::GuestMemoryAccess;
    use viberden_types::{GuestVAddr, WriterId};

    use super::*;
    use crate::handle_table::ResolvedHandle;
    use crate::ipc::IpcRouter;
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::kernel_objects::KObject;
    use crate::services::register_default_services;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    #[test]
    fn nim_eca_async_request_signals_event_and_serves_json() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let _set = register_default_services(router.registry_mut()).expect("register");
        let mut mem = MockGuestMem::new();

        let (_g, eca_sess) = open_direct_session(&mut kernel, &mut router, "nim:eca");
        let r_srv = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            eca_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r_srv.result, ResultCode::SUCCESS);
        let srv_sess = resolve_move_session(&kernel, r_srv.move_handles[0]);

        let r_acc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            srv_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r_acc.result, ResultCode::SUCCESS);
        let acc_sess = resolve_move_session(&kernel, r_acc.move_handles[0]);

        let r_async = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r_async.result, ResultCode::SUCCESS);
        assert_eq!(r_async.copy_handles.len(), 1);
        assert_eq!(r_async.move_handles.len(), 1);
        let ev_gh = r_async.copy_handles[0];
        let async_sess = resolve_move_session(&kernel, r_async.move_handles[0]);

        let r_req = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            async_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(r_req.result, ResultCode::SUCCESS);

        // Event must be signaled after Request.
        let ResolvedHandle::Object(ev_obj) = kernel.handle_table().resolve(ev_gh).expect("ev")
        else {
            panic!("expected event object");
        };
        let Ok(KObject::Event(ev)) = kernel.objects().get(ev_obj) else {
            panic!("expected KEvent");
        };
        assert!(ev.signaled);

        // GetSize -> 2 ("{}")
        let r_sz = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            async_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(r_sz.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(r_sz.raw_out[..8].try_into().expect("u64")),
            2
        );

        // Read(offset=0) into B buffer -> "{}"
        let out_addr_raw = 0x2000_0000_u64;
        let out_addr = GuestVAddr::new(out_addr_raw);
        mem.write_bytes(out_addr, WriterId::HleService(0), &[0u8; 16])
            .expect("write");
        let b_desc = [BufferDescriptorABW {
            address: out_addr_raw,
            size: 16,
            flags: 0,
        }];
        let r_rd = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            async_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b_desc, &[], 2, &0_u64.to_le_bytes()),
        );
        assert_eq!(r_rd.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(r_rd.raw_out[..8].try_into().expect("u64")),
            2
        );
        let mut out_buf = [0u8; 2];
        mem.read_bytes(out_addr, &mut out_buf).expect("read");
        assert_eq!(&out_buf, b"{}");
    }

    #[test]
    fn ntc_ensure_clock_roundtrip_and_catalog_match() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let _set = register_default_services(router.registry_mut()).expect("register");
        let mut mem = MockGuestMem::new();

        let (_g, ntc_sess) = open_direct_session(&mut kernel, &mut router, "ntc");
        let r_open = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ntc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r_open.result, ResultCode::SUCCESS);
        let ens_sess = resolve_move_session(&kernel, r_open.move_handles[0]);

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ens_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r_time = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ens_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(r_time.result, ResultCode::SUCCESS);
        let posix = i64::from_le_bytes(r_time.raw_out[..8].try_into().expect("i64"));
        assert!(posix >= crate::services::time::DEFAULT_BASE_POSIX_SECS);

        for (iface, table) in [
            (
                "nn::nim::detail::IShopServiceAccessServerInterface",
                NIM_ECA_COMMANDS,
            ),
            (
                "nn::nim::detail::IShopServiceAccessServer",
                NIM_SHOP_SERVER_COMMANDS,
            ),
            (
                "nn::nim::detail::IShopServiceAccessor",
                NIM_SHOP_ACCESSOR_COMMANDS,
            ),
            (
                "nn::nim::detail::IShopServiceAsync",
                NIM_SHOP_ASYNC_COMMANDS,
            ),
            (
                "nn::ntc::detail::service::IStaticService",
                NTC_STATIC_COMMANDS,
            ),
            (
                "nn::ntc::detail::service::IEnsureNetworkClockAvailabilityService",
                NTC_ENSURE_CLOCK_COMMANDS,
            ),
        ] {
            for cmd in table {
                assert_eq!(
                    hos_catalog::lookup_command(iface, cmd.cmd_id),
                    Some(cmd.name),
                    "catalog drift for {iface} cmd {}",
                    cmd.cmd_id
                );
            }
        }
    }
}
