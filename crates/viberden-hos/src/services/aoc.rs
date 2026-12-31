//! Horizon OS `aoc:u` (`aoc::IAddOnContentManager`) pure Layer 1 service
//! (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - `CountAddOnContent` (cmd 2): returns `0` installed add-on contents.
//! - `ListAddOnContent` (cmd 3): rejects out-of-range offsets (`offset > count`) with
//!   [`AOC_APPLICATION_RECORD_NOT_FOUND`] and missing Buffer B with
//!   [`ResultCode::HIPC_INVALID_MESSAGE`]; otherwise returns `0`.
//! - `GetAddOnContentBaseId` (cmd 5): computes `(program_id & !0x1FFF) + 0x1000` from
//!   `ctx.program_id()`.
//! - `PrepareAddOnContent` (cmd 7): validates input size and returns `ResultCode::SUCCESS`.
//! - `GetAddOnContentListChangedEvent` (cmd 8) and
//!   `GetAddOnContentListChangedEventWithProcessId` (cmd 10): returns a persistent owned `KEvent`
//!   released in `on_close`.
//! - `CheckAddOnContentMountStatus` (cmd 50): returns `ResultCode::SUCCESS`.

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// AM/AOC `ResultApplicationRecordNotFound` (`module = 128, desc = 37`).
pub const AOC_APPLICATION_RECORD_NOT_FOUND: ResultCode = match ResultCode::from_parts(128, 37) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};

/// `NIMShop` `ResultNoPurchasedProductInfoAvailable` (`module = 164, desc = 400`).
pub const AOC_NO_PURCHASED_PRODUCT_INFO_AVAILABLE: ResultCode =
    match ResultCode::from_parts(164, 400) {
        Some(rc) => rc,
        None => ResultCode::KERNEL_INVALID_ARGUMENT,
    };

/// Static command table for `aoc::IAddOnContentManager` (`aoc:u`).
pub const AOC_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 2,
        name: "CountAddOnContent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "ListAddOnContent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetAddOnContentBaseId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "PrepareAddOnContent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "GetAddOnContentListChangedEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetAddOnContentListChangedEventWithProcessId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "NotifyMountAddOnContent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "NotifyUnmountAddOnContent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "CheckAddOnContentMountStatus",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "CreateEcPurchasedEventManager",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "CreatePermanentEcPurchasedEventManager",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `aoc::IPurchaseEventManager`.
pub const AOC_PURCHASE_EVENT_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "SetDefaultDeliveryTarget",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetDeliveryTarget",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetPurchasedEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "PopPurchasedProductInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "PopPurchasedProductInfoWithUid",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Computes the canonical Horizon OS AOC base title ID `(program_id & !0x1FFF) + 0x1000`: an update
/// has the id of its program and `0x800`, and add-on content starts at the next `0x1000`.
#[must_use]
pub const fn aoc_base_title_id(program_id: u64) -> u64 {
    (program_id & !0x1FFF).wrapping_add(0x1000)
}

/// Horizon OS `aoc:u` (`aoc::IAddOnContentManager`) service handler.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct AddOnContentManager {
    list_changed_event: Option<KernelObjectHandle>,
}

impl AddOnContentManager {
    /// Creates a fresh `aoc:u` (`aoc::IAddOnContentManager`) handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            list_changed_event: None,
        }
    }

    fn handle_list_changed_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let ev = if let Some(existing) = self.list_changed_event {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.list_changed_event = Some(h);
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

impl ServiceHandler for AddOnContentManager {
    crate::ipc::saved_service!(AddOnContentManager);

    fn service_name(&self) -> &'static str {
        "aoc:u"
    }

    fn interface_name(&self) -> &'static str {
        "aoc::IAddOnContentManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AOC_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            2 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            3 => {
                let (Some(offset), Some(_count)) =
                    (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if req.buffer_b_lens.is_empty() {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                }
                if offset > 0 {
                    return IpcResponse::err(AOC_APPLICATION_RECORD_NOT_FOUND);
                }
                IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec())
            }
            5 => {
                let base_id = aoc_base_title_id(ctx.program_id().get());
                IpcResponse::ok_raw(base_id.to_le_bytes().to_vec())
            }
            7 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            8 | 10 => self.handle_list_changed_event(ctx),
            11 | 12 | 50 => IpcResponse::ok(),
            100 | 101 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(PurchaseEventManager::new()))],
                always_move_handles: false,
            },
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.list_changed_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

/// Horizon OS `aoc::IPurchaseEventManager` sub-interface.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct PurchaseEventManager {
    purchased_event: Option<KernelObjectHandle>,
}

impl PurchaseEventManager {
    /// Creates a fresh `aoc::IPurchaseEventManager` sub-interface.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            purchased_event: None,
        }
    }

    fn handle_get_purchased_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let ev = if let Some(existing) = self.purchased_event {
            existing
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.purchased_event = Some(h);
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

impl ServiceHandler for PurchaseEventManager {
    crate::ipc::saved_service!(PurchaseEventManager);

    fn service_name(&self) -> &'static str {
        "aoc:u"
    }

    fn interface_name(&self) -> &'static str {
        "aoc::IPurchaseEventManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AOC_PURCHASE_EVENT_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok(),
            1 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            2 => self.handle_get_purchased_event(ctx),
            3 | 4 => IpcResponse::err(AOC_NO_PURCHASED_PRODUCT_INFO_AVAILABLE),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.purchased_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::ResolvedHandle;
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        BUF_B0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises all aoc:u commands, owned KEvent lifecycle, and error paths"
    )]
    fn aoc_count_list_base_id_prepare_events_and_error_paths() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("aoc:u", || Box::new(AddOnContentManager::new()))
            .expect("register aoc:u");
        let (gh, sess) = open_direct_session(&mut kernel, &mut router, "aoc:u");
        let mut mem = MockGuestMem::new();

        // 1. CountAddOnContent (cmd 2) -> 0.
        let r_cnt = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 2, &[0u8; 8]),
        );
        assert_eq!(r_cnt.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(r_cnt.raw_out[..4].try_into().expect("u32")),
            0
        );

        // 2. ListAddOnContent (cmd 3): valid offset=0 -> 0; offset>0 rejected; missing buf/raw rejected.
        let desc = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        let mut list_in = Vec::new();
        list_in.extend_from_slice(&0_u32.to_le_bytes());
        list_in.extend_from_slice(&4_u32.to_le_bytes());
        let r_list = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &desc, &[], 3, &list_in),
        );
        assert_eq!(r_list.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(r_list.raw_out[..4].try_into().expect("u32")),
            0
        );

        let mut bad_offset = Vec::new();
        bad_offset.extend_from_slice(&1_u32.to_le_bytes());
        bad_offset.extend_from_slice(&4_u32.to_le_bytes());
        let r_oob = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &desc, &[], 3, &bad_offset),
        );
        assert_eq!(r_oob.result, AOC_APPLICATION_RECORD_NOT_FOUND);

        let r_nobuf = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 3, &list_in),
        );
        assert_eq!(r_nobuf.result, ResultCode::HIPC_INVALID_MESSAGE);

        // Exact-size truncated CMIF frame (no post-pad) for cmd 3 with only 4 raw_in bytes.
        let mut short_list = build_cmif_req(true, &[], &[], &[], &desc, &[], 3, &[0u8; 4]);
        let w1 = u32::from_le_bytes(short_list[4..8].try_into().expect("w1"));
        let exact_w1 = (w1 & !0x3FF) | 5; // 4 SFCI words + 1 raw word = 4 raw bytes
        short_list[4..8].copy_from_slice(&exact_w1.to_le_bytes());
        let r_short = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &short_list,
        );
        assert_eq!(r_short.result, ResultCode::CMIF_INVALID_IN_RAW_SIZE);

        // 3. GetAddOnContentBaseId (cmd 5) -> (program_id & !0x1FFF) + 0x1000.
        let r_base = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 5, &[0u8; 8]),
        );
        assert_eq!(r_base.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(r_base.raw_out[..8].try_into().expect("u64")),
            0x0100_0000_0000_1000
        );
        // A program and its update share the add-on content.
        for program_id in [0x0400_A3A0_1EE4_C000, 0x0400_A3A0_1EE4_C800] {
            assert_eq!(aoc_base_title_id(program_id), 0x0400_A3A0_1EE4_D000);
        }

        // 4. PrepareAddOnContent (cmd 7) validates raw_in and succeeds.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 7, &0_i32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut short_prep = build_cmif_req(true, &[], &[], &[], &[], &[], 7, &[]);
        let pw1 = u32::from_le_bytes(short_prep[4..8].try_into().expect("pw1"));
        // raw_start = 5 (2 hdr + 3 hd), pad_words = 3, SFCI = 4 -> 7 words total = 0 raw bytes.
        let prep_w1 = (pw1 & !0x3FF) | 7;
        short_prep[4..8].copy_from_slice(&prep_w1.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &short_prep
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // 5. GetAddOnContentListChangedEvent (8) and WithProcessId (10) return same owned KEvent.
        let ev1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 8, &[]),
        );
        assert_eq!(ev1.result, ResultCode::SUCCESS);
        let ev2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 10, &[0u8; 8]),
        );
        assert_eq!(ev2.result, ResultCode::SUCCESS);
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

        // 6. CheckAddOnContentMountStatus (cmd 50) -> SUCCESS; unknown cmd -> NOT_IMPLEMENTED.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 999, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // 7. Closing session releases service ref on the owned event.
        router.reclaim_session(&mut kernel, sess);
        let _ = kernel.handle_table_mut().remove(gh.raw());
        assert_eq!(kernel.service_ref_count(o1), 0);

        let mgr = AddOnContentManager::default();
        assert_eq!(mgr.service_name(), "aoc:u");
        assert_eq!(mgr.interface_name(), "aoc::IAddOnContentManager");
        assert_eq!(mgr.command_table(), AOC_MANAGER_COMMANDS);
    }

    #[test]
    fn aoc_mount_notify_and_purchase_event_manager() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("aoc:u", || Box::new(AddOnContentManager::new()))
            .expect("register aoc:u");
        let (gh, sess) = open_direct_session(&mut kernel, &mut router, "aoc:u");
        let mut mem = MockGuestMem::new();

        // 11: NotifyMountAddOnContent, 12: NotifyUnmountAddOnContent.
        for cmd in [11, 12] {
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
        }

        // 100 & 101: CreateEcPurchasedEventManager / CreatePermanentEcPurchasedEventManager.
        for create_cmd in [100, 101] {
            let created = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], create_cmd, &[]),
            );
            assert_eq!(created.result, ResultCode::SUCCESS);
            assert_eq!(created.move_handles.len(), 1);
            let sub_gh = created.move_handles[0];
            let sub_sess = crate::services::test_harness::resolve_move_session(&kernel, sub_gh);

            // 0: SetDefaultDeliveryTarget.
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sub_sess,
                    &mut mem,
                    &build_cmif_req(true, &[], &[], &[], &[], &[], 0, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
            // 1: SetDeliveryTarget (requires 8-byte u64; trimmed CMIF data_words = 7 -> 4 raw bytes).
            let mut short_delivery = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[0u8; 4]);
            let w1 = u32::from_le_bytes(short_delivery[4..8].try_into().expect("w1"));
            let exact_w1 = (w1 & !0x3FF) | 7;
            short_delivery[4..8].copy_from_slice(&exact_w1.to_le_bytes());
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sub_sess,
                    &mut mem,
                    &short_delivery,
                )
                .result,
                ResultCode::CMIF_INVALID_IN_RAW_SIZE
            );
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sub_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &42_u64.to_le_bytes()),
                )
                .result,
                ResultCode::SUCCESS
            );
            // 2: GetPurchasedEvent.
            let ev_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sub_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
            );
            assert_eq!(ev_resp.result, ResultCode::SUCCESS);
            assert_eq!(ev_resp.copy_handles.len(), 1);
            let ResolvedHandle::Object(ev_obj) = kernel
                .handle_table()
                .resolve(ev_resp.copy_handles[0])
                .expect("ev")
            else {
                panic!("expected event");
            };
            assert_eq!(kernel.service_ref_count(ev_obj), 1);

            // 3 & 4: PopPurchasedProductInfo / WithUid -> AOC_NO_PURCHASED_PRODUCT_INFO_AVAILABLE.
            for pop_cmd in [3, 4] {
                assert_eq!(
                    send_cmif(
                        &mut router,
                        &mut kernel,
                        caller,
                        sub_sess,
                        &mut mem,
                        &build_cmif_req(false, &[], &[], &[], &[], &[], pop_cmd, &[]),
                    )
                    .result,
                    AOC_NO_PURCHASED_PRODUCT_INFO_AVAILABLE
                );
            }

            // Reclaiming sub-session releases the owned event.
            router.reclaim_session(&mut kernel, sub_sess);
            let _ = kernel.handle_table_mut().remove(sub_gh);
            assert_eq!(kernel.service_ref_count(ev_obj), 0);
        }

        let pem = PurchaseEventManager::default();
        assert_eq!(pem.service_name(), "aoc:u");
        assert_eq!(pem.interface_name(), "aoc::IPurchaseEventManager");
        assert_eq!(pem.command_table(), AOC_PURCHASE_EVENT_MANAGER_COMMANDS);

        router.reclaim_session(&mut kernel, sess);
        let _ = kernel.handle_table_mut().remove(gh.raw());
    }
}
