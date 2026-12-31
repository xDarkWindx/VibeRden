//! Horizon OS `irs` infrared camera service of the right Joy-Con (`#![forbid(unsafe_code)]`).
//!
//! No emulated controller has the camera, so the shared memory says, for every player, that none is
//! connected (`nn::irsensor::IrCameraStatus_Unconnected`). Games read that status there, and the
//! commands answer as they do on a console in that state.
//!
//! Reference: `Vibeden/src/core/hle/service/hid/irs.cpp`, `hid_core/irsensor/irs_types.h`.

use std::sync::{Arc, Mutex};

use viberden_types::{ByteLen, GuestPAddr, KernelObjectHandle};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::kernel_objects::KSharedMemory;
use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;
use crate::services::hid::HID_INVALID_NPAD_ID;

/// Size of the shared memory of `irs` (`nn::irsensor::detail::StatusManager`).
pub const IRS_SHARED_MEMORY_SIZE: usize = 0x8000;
/// Controllers in the shared memory: players 1 to 8 and handheld.
const IRS_DEVICES: usize = 9;
/// Bytes of one `nn::irsensor::detail::DeviceFormat`.
const IRS_DEVICE_STRIDE: usize = 0xE30;
/// `nn::irsensor::IrCameraStatus_Unconnected`.
const IR_CAMERA_UNCONNECTED: u32 = 2;
/// `nn::irsensor::IrCameraInternalStatus_Ready`.
const IR_CAMERA_INTERNAL_READY: u32 = 7;

/// `ResultInvalidIrCameraHandle` (`module = 205, desc = 204`).
pub const IRS_INVALID_CAMERA_HANDLE: ResultCode = match ResultCode::from_parts(205, 204) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};

const fn cmd(cmd_id: u32, name: &'static str) -> ServiceCmdMeta {
    ServiceCmdMeta {
        cmd_id,
        name,
        status: ServiceCmdStatus::Implemented,
    }
}

/// Static command table for `irs`.
pub const IRS_COMMANDS: &[ServiceCmdMeta] = &[
    cmd(302, "ActivateIrsensor"),
    cmd(303, "DeactivateIrsensor"),
    cmd(304, "GetIrsensorSharedMemoryHandle"),
    cmd(305, "StopImageProcessor"),
    cmd(306, "RunMomentProcessor"),
    cmd(307, "RunClusteringProcessor"),
    cmd(308, "RunImageTransferProcessor"),
    cmd(309, "GetImageTransferProcessorState"),
    cmd(310, "RunTeraPluginProcessor"),
    cmd(311, "GetNpadIrCameraHandle"),
    cmd(312, "RunPointingProcessor"),
    cmd(313, "SuspendImageProcessor"),
    cmd(314, "CheckFirmwareVersion"),
    cmd(315, "SetFunctionLevel"),
    cmd(316, "RunImageTransferExProcessor"),
    cmd(317, "RunIrLedProcessor"),
    cmd(318, "StopImageProcessorAsync"),
    cmd(319, "ActivateIrsensorWithFunctionLevel"),
];

/// Initial content of the shared memory: no camera on any controller.
#[must_use]
pub fn encode_irs_shared_memory() -> Vec<u8> {
    let mut page = vec![0_u8; IRS_SHARED_MEMORY_SIZE];
    let (devices, _) = page.as_chunks_mut::<IRS_DEVICE_STRIDE>();
    for device in devices.iter_mut().take(IRS_DEVICES) {
        let (words, _) = device.as_chunks_mut::<4>();
        for (word, value) in words
            .iter_mut()
            .zip([IR_CAMERA_UNCONNECTED, IR_CAMERA_INTERNAL_READY])
        {
            *word = value.to_le_bytes();
        }
    }
    page
}

/// Where the session keeps the shared memory of `irs`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct IrsState {
    shared_memory_paddr: Option<GuestPAddr>,
}

impl IrsState {
    /// Sets the physical address of the page filled with [`encode_irs_shared_memory`].
    pub const fn set_shared_memory_paddr(&mut self, paddr: GuestPAddr) {
        self.shared_memory_paddr = Some(paddr);
    }
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes = buf.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// Camera handle of a controller: its index in the shared memory (`nn::irsensor::IrCameraHandle`,
/// with the npad style left at zero).
const fn camera_handle(npad_id: u32) -> Option<u32> {
    match npad_id {
        0..=7 => Some(npad_id),
        0x20 => Some(8),
        // `Other` has no camera slot of its own.
        0x10 => Some(9),
        _ => None,
    }
}

/// Horizon OS `irs` service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct IrsService {
    state: Arc<Mutex<IrsState>>,
    shm_handle: Option<KernelObjectHandle>,
}

impl IrsService {
    /// Creates an `irs` handler over the shared memory of the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<IrsState>>) -> Self {
        Self {
            state,
            shm_handle: None,
        }
    }

    fn shared_memory(
        &mut self,
        ctx: &mut IpcContext<'_>,
    ) -> Result<KernelObjectHandle, ResultCode> {
        if let Some(existing) = self.shm_handle {
            return Ok(existing);
        }
        let paddr = self
            .state
            .lock()
            .ok()
            .and_then(|state| state.shared_memory_paddr)
            .ok_or(ResultCode::KERNEL_INVALID_STATE)?;
        let handle = ctx.create_owned_shared_memory(KSharedMemory {
            paddr,
            size: ByteLen::new(IRS_SHARED_MEMORY_SIZE as u64),
            owner_permission: MemoryPermission::READ_WRITE,
            user_permission: MemoryPermission::READ,
        })?;
        self.shm_handle = Some(handle);
        Ok(handle)
    }
}

impl ServiceHandler for IrsService {
    crate::ipc::saved_service!(IrsService);

    fn service_name(&self) -> &'static str {
        "irs"
    }

    fn interface_name(&self) -> &'static str {
        "irs::IIrSensorServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        IRS_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            302 | 303 | 319 => IpcResponse::ok(),
            304 => match self.shared_memory(ctx) {
                Ok(handle) => IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::CopyHandle(handle)],
                    always_move_handles: false,
                },
                Err(rc) => IpcResponse::err(rc),
            },
            311 => match read_u32_le(req.raw_in, 0).map(camera_handle) {
                Some(Some(handle)) => IpcResponse::ok_raw(handle.to_le_bytes().to_vec()),
                Some(None) => IpcResponse::err(HID_INVALID_NPAD_ID),
                None => IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE),
            },
            305..=310 | 312..=318 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                // Bytes 0 and 1 are the controller and its style, which has to be the one given.
                if (handle & 0xFFFF) as usize >= IRS_DEVICES {
                    return IpcResponse::err(IRS_INVALID_CAMERA_HANDLE);
                }
                if req.cmd_id == 309 {
                    // No image was ever taken: sample number zero, noise level unknown.
                    return IpcResponse::ok_raw(vec![0; 16]);
                }
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(handle) = self.shm_handle.take() {
            let _ = ctx.release_service_ref(handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::IpcRouter;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    fn shared_memory_says_that_no_controller_has_the_camera() {
        let page = encode_irs_shared_memory();
        assert_eq!(page.len(), IRS_SHARED_MEMORY_SIZE);
        for device in 0..IRS_DEVICES {
            let at = device * IRS_DEVICE_STRIDE;
            assert_eq!(read_u32_le(&page, at), Some(IR_CAMERA_UNCONNECTED));
            assert_eq!(read_u32_le(&page, at + 4), Some(IR_CAMERA_INTERNAL_READY));
            assert!(
                page[at + 8..at + IRS_DEVICE_STRIDE]
                    .iter()
                    .all(|&byte| byte == 0)
            );
        }
        assert!(
            page[IRS_DEVICES * IRS_DEVICE_STRIDE..]
                .iter()
                .all(|&byte| byte == 0)
        );
    }

    #[test]
    fn commands_answer_for_a_console_without_the_camera() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(IrsState::default()));
        let shared = Arc::clone(&state);
        let _ = router.registry_mut().unregister("irs");
        router
            .registry_mut()
            .register("irs", move || {
                Box::new(IrsService::with_state(Arc::clone(&shared)))
            })
            .expect("register irs");
        let (_, session) = open_direct_session(&mut kernel, &mut router, "irs");
        let mut mem = MockGuestMem::new();
        let mut send = |cmd_id, words: &[u32]| {
            let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let req = build_cmif_req(true, &[], &[], &[], &[], &[], cmd_id, &raw);
            send_cmif(&mut router, &mut kernel, caller, session, &mut mem, &req)
        };

        assert_eq!(send(302, &[0, 0]).result, ResultCode::SUCCESS);
        // The handle needs the page of the session; asking again gives the same object.
        assert_eq!(send(304, &[0, 0]).result, ResultCode::KERNEL_INVALID_STATE);
        state
            .lock()
            .unwrap()
            .set_shared_memory_paddr(GuestPAddr::new(0x10_0000));
        assert_eq!(send(304, &[0, 0]).result, ResultCode::SUCCESS);
        assert_eq!(send(304, &[0, 0]).result, ResultCode::SUCCESS);

        for (npad_id, handle) in [(0, 0), (7, 7), (0x20, 8)] {
            let reply = send(311, &[npad_id]);
            assert_eq!(reply.result, ResultCode::SUCCESS);
            assert_eq!(read_u32_le(&reply.raw_out, 0), Some(handle));
            assert_eq!(send(306, &[handle]).result, ResultCode::SUCCESS);
        }
        assert_eq!(send(311, &[8]).result, HID_INVALID_NPAD_ID);
        for handle in [9, 0x100] {
            assert_eq!(send(305, &[handle]).result, IRS_INVALID_CAMERA_HANDLE);
        }
        let image = send(309, &[0, 0, 0, 0]);
        assert_eq!(image.result, ResultCode::SUCCESS);
        assert!(image.raw_out.iter().take(16).all(|&byte| byte == 0));
        assert_eq!(send(320, &[0]).result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }
}
