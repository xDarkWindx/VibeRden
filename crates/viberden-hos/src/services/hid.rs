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
/// Byte offset of `NpadSharedMemoryFormat` inside `SharedMemoryFormat` (`0x9A00`).
pub const HID_NPAD_SHM_OFFSET: usize = 0x9A00;
/// Number of `NpadSharedMemoryEntry` slots (`10`: No1..No8, Handheld, Other).
pub const HID_NPAD_ENTRY_COUNT: usize = 10;
/// Byte stride of each `NpadSharedMemoryEntry` (`0x5000`).
pub const HID_NPAD_ENTRY_STRIDE: usize = 0x5000;
/// Byte offset of `fullkey_lifo` inside `NpadInternalState` (`0x28`).
pub const HID_NPAD_FIRST_LIFO_OFFSET: usize = 0x28;
/// Number of generic `Lifo<NPadGenericState, 17>` rings per `NpadInternalState` (`7`).
pub const HID_NPAD_GENERIC_LIFO_COUNT: usize = 7;
/// Byte size of a single `Lifo<NPadGenericState, 17>` (`0x350` = `0x20` header + `17 * 0x30`).
pub const HID_NPAD_GENERIC_LIFO_SIZE: usize = 0x350;
/// Total ring buffer capacity of each HID LIFO (`17` entries).
pub const HID_LIFO_TOTAL_BUFFER_COUNT: i64 = 17;
/// Byte size of `AtomicStorage<NPadGenericState>` (`0x30` = `8` outer seq + `0x28` state).
pub const HID_NPAD_ATOMIC_STORAGE_SIZE: usize = 0x30;

/// Allocates and initializes a deterministic `0x40000`-byte Horizon OS HID shared memory image
/// with `>= 2` consecutive valid Npad LIFO states per entry (outer `AtomicStorage::sampling_number`
/// encoded as `state.sampling_number << 1`, incrementing by `1`, zero torn reads).
#[must_use]
pub fn encode_hid_shared_memory() -> Vec<u8> {
    let mut buf = vec![0u8; HID_SHARED_MEMORY_SIZE];
    init_hid_shared_memory(&mut buf);
    buf
}

/// Initializes an existing `0x40000`-byte HID shared memory buffer in place with valid Npad LIFO
/// entries (2 consecutive states at slots `0` and `1` with inner `sampling_number` `1` and `2`
/// and outer `AtomicStorage::sampling_number` `2` and `4`).
pub fn init_hid_shared_memory(buf: &mut [u8]) {
    for entry_idx in 0..HID_NPAD_ENTRY_COUNT {
        let Some(entry_base) =
            HID_NPAD_SHM_OFFSET.checked_add(entry_idx.saturating_mul(HID_NPAD_ENTRY_STRIDE))
        else {
            continue;
        };
        // Mark Handheld (index 8) and Player 1 Fullkey (index 0) as connected styles.
        let (style_tag, connected_attr): (u32, u32) = match entry_idx {
            0 => (1, 1), // NpadStyleSet::Fullkey (1 << 0), is_connected
            8 => (2, 1), // NpadStyleSet::Handheld (1 << 1), is_connected
            _ => (0, 0),
        };
        write_u32_le(buf, entry_base, style_tag);

        for lifo_idx in 0..HID_NPAD_GENERIC_LIFO_COUNT {
            let lifo_base = entry_base
                .saturating_add(HID_NPAD_FIRST_LIFO_OFFSET)
                .saturating_add(lifo_idx.saturating_mul(HID_NPAD_GENERIC_LIFO_SIZE));
            // Lifo header: timestamp (0), total_buffer_count (17), buffer_tail (1), buffer_count (2).
            write_i64_le(buf, lifo_base, 0);
            write_i64_le(
                buf,
                lifo_base.saturating_add(0x08),
                HID_LIFO_TOTAL_BUFFER_COUNT,
            );
            write_i64_le(buf, lifo_base.saturating_add(0x10), 1);
            write_i64_le(buf, lifo_base.saturating_add(0x18), 2);

            // Populate 2 consecutive states (slot 0 -> sampling_number 1, slot 1 -> sampling_number 2).
            for slot in 0..2_usize {
                let seq = i64::try_from(slot.saturating_add(1)).unwrap_or(1);
                let slot_base = lifo_base
                    .saturating_add(0x20)
                    .saturating_add(slot.saturating_mul(HID_NPAD_ATOMIC_STORAGE_SIZE));
                // Outer AtomicStorage::sampling_number (+0x00) is `state.sampling_number << 1`
                // (`ring_lifo.h:50`), paired with inner NPadGenericState::sampling_number (+0x08).
                write_i64_le(buf, slot_base, seq.wrapping_shl(1));
                write_i64_le(buf, slot_base.saturating_add(0x08), seq);
                // connection_status at +0x28 inside AtomicStorage (+0x20 inside NPadGenericState).
                write_u32_le(buf, slot_base.saturating_add(0x28), connected_attr);
            }
        }
    }
}

fn write_u32_le(dst: &mut [u8], offset: usize, val: u32) {
    if let Some(end) = offset.checked_add(4)
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_i64_le(dst: &mut [u8], offset: usize, val: i64) {
    if let Some(end) = offset.checked_add(8)
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(&val.to_le_bytes());
    }
}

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

    #[test]
    fn hid_npad_shared_memory_has_two_consecutive_untorn_states_per_entry() {
        let shm = encode_hid_shared_memory();
        assert_eq!(shm.len(), HID_SHARED_MEMORY_SIZE);

        for entry_idx in 0..HID_NPAD_ENTRY_COUNT {
            let entry_base = HID_NPAD_SHM_OFFSET + entry_idx * HID_NPAD_ENTRY_STRIDE;
            let style =
                u32::from_le_bytes(shm[entry_base..entry_base + 4].try_into().expect("u32"));
            if entry_idx == 0 {
                assert_eq!(style, 1);
            } else if entry_idx == 8 {
                assert_eq!(style, 2);
            } else {
                assert_eq!(style, 0);
            }

            for lifo_idx in 0..HID_NPAD_GENERIC_LIFO_COUNT {
                let lifo_base =
                    entry_base + HID_NPAD_FIRST_LIFO_OFFSET + lifo_idx * HID_NPAD_GENERIC_LIFO_SIZE;
                let total = i64::from_le_bytes(
                    shm[lifo_base + 0x08..lifo_base + 0x10]
                        .try_into()
                        .expect("i64"),
                );
                let tail = i64::from_le_bytes(
                    shm[lifo_base + 0x10..lifo_base + 0x18]
                        .try_into()
                        .expect("i64"),
                );
                let count = i64::from_le_bytes(
                    shm[lifo_base + 0x18..lifo_base + 0x20]
                        .try_into()
                        .expect("i64"),
                );
                assert_eq!(total, HID_LIFO_TOTAL_BUFFER_COUNT);
                assert_eq!(tail, 1);
                assert_eq!(count, 2);

                let s0_base = lifo_base + 0x20;
                let s1_base = s0_base + HID_NPAD_ATOMIC_STORAGE_SIZE;
                let outer0 = i64::from_le_bytes(shm[s0_base..s0_base + 8].try_into().expect("i64"));
                let inner0 =
                    i64::from_le_bytes(shm[s0_base + 8..s0_base + 16].try_into().expect("i64"));
                let outer1 = i64::from_le_bytes(shm[s1_base..s1_base + 8].try_into().expect("i64"));
                let inner1 =
                    i64::from_le_bytes(shm[s1_base + 8..s1_base + 16].try_into().expect("i64"));
                assert_eq!(inner0, 1);
                assert_eq!(inner1, 2);
                assert_eq!(outer0, inner0 * 2);
                assert_eq!(outer1, inner1 * 2);
                assert_eq!(inner1 - inner0, 1);
            }
        }
    }
}
