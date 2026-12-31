//! Horizon OS `bcat:u`, `bcat:a`, `bcat:m`, `bcat:s` offline BCAT services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/bcat/` (`service_creator.cpp`, `bcat_service.cpp`,
//! `delivery_cache_storage_service.cpp`, `delivery_cache_directory_service.cpp`,
//! `delivery_cache_file_service.cpp`, `delivery_cache_progress_service.cpp`, `bcat_result.h`).
//! Returns a clean empty offline BCAT delivery cache with zero host network access.

use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

const ERROR_MODULE_BCAT: u32 = 122;

const fn bcat_err(desc: u32) -> ResultCode {
    ResultCode::from_raw((desc << 9) | ERROR_MODULE_BCAT)
}

/// Horizon OS `bcat` result code: invalid argument (`module = 122, desc = 1`).
pub const BCAT_INVALID_ARGUMENT: ResultCode = bcat_err(1);
/// Horizon OS `bcat` result code: failed to open entity (`module = 122, desc = 2`).
pub const BCAT_FAILED_OPEN_ENTITY: ResultCode = bcat_err(2);
/// Horizon OS `bcat` result code: entity already open (`module = 122, desc = 6`).
pub const BCAT_ENTITY_ALREADY_OPEN: ResultCode = bcat_err(6);
/// Horizon OS `bcat` result code: no open entry (`module = 122, desc = 7`).
pub const BCAT_NO_OPEN_ENTRY: ResultCode = bcat_err(7);

/// Exact ABI byte size of `nn::bcat::DeliveryCacheProgressImpl` (`0x200`).
pub const DELIVERY_CACHE_PROGRESS_IMPL_SIZE: usize = 0x200;
/// Exact ABI byte size of `nn::bcat::DirectoryName` / `FileName` (`0x20`).
pub const BCAT_NAME_SIZE: usize = 0x20;
/// `DeliveryCacheProgressStatus::Done` (`9`).
pub const DELIVERY_CACHE_PROGRESS_STATUS_DONE: i32 = 9;

fn read_u64_le(slice: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let bytes = slice.get(off..end)?;
    Some(u64::from_le_bytes([
        *bytes.first()?,
        *bytes.get(1)?,
        *bytes.get(2)?,
        *bytes.get(3)?,
        *bytes.get(4)?,
        *bytes.get(5)?,
        *bytes.get(6)?,
        *bytes.get(7)?,
    ]))
}

/// Shared per-session offline BCAT state.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct BcatState {
    /// Number of sync requests completed as offline empty cache.
    pub sync_requests: u64,
    /// Number of passphrases configured by the guest.
    pub passphrases_set: u64,
}

impl BcatState {
    /// Creates a zeroed [`BcatState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sync_requests: 0,
            passphrases_set: 0,
        }
    }
}

/// Static command table for `bcat:u` / `bcat:a` / `bcat:m` / `bcat:s` (`IServiceCreator`).
pub const BCAT_CREATOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateBcatService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateDeliveryCacheStorageService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "CreateDeliveryCacheStorageServiceWithApplicationId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "CreateDeliveryCacheProgressService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "CreateDeliveryCacheProgressServiceWithApplicationId",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IBcatService`.
pub const BCAT_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 10100,
        name: "RequestSyncDeliveryCache",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10101,
        name: "RequestSyncDeliveryCacheWithDirectoryName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 30100,
        name: "SetPassphrase",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 30300,
        name: "RegisterSystemApplicationDeliveryTasks",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 90201,
        name: "ClearDeliveryCacheStorage",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IDeliveryCacheStorageService`.
pub const BCAT_STORAGE_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateFileService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateDirectoryService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "EnumerateDeliveryCacheDirectory",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IDeliveryCacheDirectoryService`.
pub const BCAT_DIRECTORY_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Open",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetCount",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IDeliveryCacheFileService`.
pub const BCAT_FILE_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Open",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetDigest",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IDeliveryCacheProgressService`.
pub const BCAT_PROGRESS_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetImpl",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `bcat::IServiceCreator` (`bcat:u`, `bcat:a`, `bcat:m`, `bcat:s`).
#[derive(Debug, viberden_state::SaveState)]
pub struct BcatServiceCreator {
    service_name: &'static str,
    state: Arc<Mutex<BcatState>>,
}

impl Default for BcatServiceCreator {
    fn default() -> Self {
        Self::new("bcat:u")
    }
}

impl BcatServiceCreator {
    /// Creates a new BCAT service creator for `service_name`.
    #[must_use]
    pub fn new(service_name: &'static str) -> Self {
        Self {
            service_name,
            state: Arc::new(Mutex::new(BcatState::new())),
        }
    }

    /// Creates a new BCAT service creator sharing `state`.
    #[must_use]
    pub const fn with_state(service_name: &'static str, state: Arc<Mutex<BcatState>>) -> Self {
        Self {
            service_name,
            state,
        }
    }
}

impl ServiceHandler for BcatServiceCreator {
    crate::ipc::saved_service!(BcatServiceCreator);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::bcat::detail::ipc::IServiceCreator"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BCAT_CREATOR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(BcatService::new(
                        self.service_name,
                        Arc::clone(&self.state),
                    )))],
                    always_move_handles: false,
                }
            }
            1 | 2 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        DeliveryCacheStorageService::new(self.service_name),
                    ))],
                    always_move_handles: false,
                }
            }
            3 | 4 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        DeliveryCacheProgressService::new(self.service_name),
                    ))],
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

/// Horizon OS `nn::bcat::detail::ipc::IBcatService`.
#[derive(Debug, viberden_state::SaveState)]
pub struct BcatService {
    service_name: &'static str,
    state: Arc<Mutex<BcatState>>,
}

impl BcatService {
    /// Creates a new `IBcatService` sharing `state`.
    #[must_use]
    pub const fn new(service_name: &'static str, state: Arc<Mutex<BcatState>>) -> Self {
        Self {
            service_name,
            state,
        }
    }
}

impl ServiceHandler for BcatService {
    crate::ipc::saved_service!(BcatService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::bcat::detail::ipc::IBcatService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BCAT_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            10100 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.sync_requests = guard.sync_requests.saturating_add(1);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        DeliveryCacheProgressService::new(self.service_name),
                    ))],
                    always_move_handles: false,
                }
            }
            10101 => {
                if req.raw_in.len() < BCAT_NAME_SIZE {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.sync_requests = guard.sync_requests.saturating_add(1);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        DeliveryCacheProgressService::new(self.service_name),
                    ))],
                    always_move_handles: false,
                }
            }
            30100 => {
                let Some(app_id) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let passphrase_len = req.buffers_x.first().map_or(0, Vec::len);
                if app_id == 0 || passphrase_len > 0x40 {
                    return IpcResponse::err(BCAT_INVALID_ARGUMENT);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.passphrases_set = guard.passphrases_set.saturating_add(1);
                IpcResponse::ok()
            }
            30300 => IpcResponse::ok(),
            90201 => {
                let Some(app_id) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if app_id == 0 {
                    return IpcResponse::err(BCAT_INVALID_ARGUMENT);
                }
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nn::bcat::detail::ipc::IDeliveryCacheStorageService` (empty offline cache).
#[derive(Debug, viberden_state::SaveState)]
pub struct DeliveryCacheStorageService {
    service_name: &'static str,
}

impl DeliveryCacheStorageService {
    /// Creates a new `IDeliveryCacheStorageService`.
    #[must_use]
    pub const fn new(service_name: &'static str) -> Self {
        Self { service_name }
    }
}

impl ServiceHandler for DeliveryCacheStorageService {
    crate::ipc::saved_service!(DeliveryCacheStorageService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::bcat::detail::ipc::IDeliveryCacheStorageService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BCAT_STORAGE_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    DeliveryCacheFileService::new(self.service_name),
                ))],
                always_move_handles: false,
            },
            1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    DeliveryCacheDirectoryService::new(self.service_name),
                ))],
                always_move_handles: false,
            },
            10 => IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nn::bcat::detail::ipc::IDeliveryCacheDirectoryService` (empty offline directory).
#[derive(Debug, viberden_state::SaveState)]
pub struct DeliveryCacheDirectoryService {
    service_name: &'static str,
}

impl DeliveryCacheDirectoryService {
    /// Creates a new `IDeliveryCacheDirectoryService`.
    #[must_use]
    pub const fn new(service_name: &'static str) -> Self {
        Self { service_name }
    }
}

impl ServiceHandler for DeliveryCacheDirectoryService {
    crate::ipc::saved_service!(DeliveryCacheDirectoryService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::bcat::detail::ipc::IDeliveryCacheDirectoryService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BCAT_DIRECTORY_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if req.raw_in.len() < BCAT_NAME_SIZE {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::err(BCAT_FAILED_OPEN_ENTITY)
            }
            1 | 2 => IpcResponse::err(BCAT_NO_OPEN_ENTRY),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nn::bcat::detail::ipc::IDeliveryCacheFileService` (empty offline file cache).
#[derive(Debug, viberden_state::SaveState)]
pub struct DeliveryCacheFileService {
    service_name: &'static str,
}

impl DeliveryCacheFileService {
    /// Creates a new `IDeliveryCacheFileService`.
    #[must_use]
    pub const fn new(service_name: &'static str) -> Self {
        Self { service_name }
    }
}

impl ServiceHandler for DeliveryCacheFileService {
    crate::ipc::saved_service!(DeliveryCacheFileService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::bcat::detail::ipc::IDeliveryCacheFileService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BCAT_FILE_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if req.raw_in.len() < BCAT_NAME_SIZE.saturating_mul(2) {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::err(BCAT_FAILED_OPEN_ENTITY)
            }
            1..=3 => IpcResponse::err(BCAT_NO_OPEN_ENTRY),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nn::bcat::detail::ipc::IDeliveryCacheProgressService` (signaled complete).
#[derive(Debug, viberden_state::SaveState)]
pub struct DeliveryCacheProgressService {
    service_name: &'static str,
    event: Option<KernelObjectHandle>,
}

impl DeliveryCacheProgressService {
    /// Creates a new `IDeliveryCacheProgressService`.
    #[must_use]
    pub const fn new(service_name: &'static str) -> Self {
        Self {
            service_name,
            event: None,
        }
    }
}

impl ServiceHandler for DeliveryCacheProgressService {
    crate::ipc::saved_service!(DeliveryCacheProgressService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::bcat::detail::ipc::IDeliveryCacheProgressService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BCAT_PROGRESS_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let obj_h = if let Some(h) = self.event {
                    h
                } else {
                    match ctx.create_owned_event(true) {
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
            1 => {
                let mut progress = vec![0_u8; DELIVERY_CACHE_PROGRESS_IMPL_SIZE];
                if let Some(slot) = progress.get_mut(0..4) {
                    slot.copy_from_slice(&DELIVERY_CACHE_PROGRESS_STATUS_DONE.to_le_bytes());
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: if req.buffer_c_lens.is_empty() {
                        Vec::new()
                    } else {
                        vec![(0, progress)]
                    },
                    out_objects: Vec::new(),
                    always_move_handles: false,
                }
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
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC};
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        BUF_B0_VA, BUF_C0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session,
        resolve_move_session, send_cmif,
    };

    #[test]
    fn bcat_empty_offline_cache_and_progress_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(BcatState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("bcat:u", move || {
                Box::new(BcatServiceCreator::with_state(
                    "bcat:u",
                    Arc::clone(&state_ref),
                ))
            })
            .unwrap();
        let (_gh, root) = open_direct_session(&mut kernel, &mut router, "bcat:u");
        let mut mem = MockGuestMem::new();

        let bcat_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &1_u64.to_le_bytes()),
        );
        assert_eq!(bcat_resp.result, ResultCode::SUCCESS);
        let bcat_sess = resolve_move_session(&kernel, *bcat_resp.move_handles.first().unwrap());

        let prog_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            bcat_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10100, &[]),
        );
        assert_eq!(prog_resp.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().unwrap().sync_requests, 1);

        // ProgressService GetEvent (0) + GetImpl (1) + on_close cleanup.
        let prog_sess = resolve_move_session(&kernel, *prog_resp.move_handles.first().unwrap());
        let ev_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prog_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(ev_resp.result, ResultCode::SUCCESS);
        let c0 = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(DELIVERY_CACHE_PROGRESS_IMPL_SIZE).unwrap(),
        }];
        let impl_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prog_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &c0, 1, &[]),
        );
        assert_eq!(impl_resp.result, ResultCode::SUCCESS);
        let prog_bytes = mem.read_raw(BUF_C0_VA, 4);
        assert_eq!(
            i32::from_le_bytes(prog_bytes.try_into().unwrap()),
            DELIVERY_CACHE_PROGRESS_STATUS_DONE
        );
        let ev_h = *ev_resp.copy_handles.first().unwrap();
        let crate::handle_table::ResolvedHandle::Object(ev_obj) =
            kernel.handle_table().resolve(ev_h).unwrap()
        else {
            panic!("expected progress event");
        };
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: ev_h },
            None,
        );
        router.reclaim_session(&mut kernel, prog_sess);
        assert!(kernel.objects().get(ev_obj).is_err());

        // DeliveryCacheStorageService (1) -> EnumerateDeliveryCacheDirectory (10) -> 0.
        let st_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &1_u64.to_le_bytes()),
        );
        assert_eq!(st_resp.result, ResultCode::SUCCESS);
        let st_sess = resolve_move_session(&kernel, *st_resp.move_handles.first().unwrap());

        let b0 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0x40,
            flags: 0,
        }];
        let enum_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            st_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b0, &[], 10, &[]),
        );
        assert_eq!(enum_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(enum_resp.raw_out.get(..4).unwrap().try_into().unwrap()),
            0
        );

        let file_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            st_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        let file_sess = resolve_move_session(&kernel, *file_resp.move_handles.first().unwrap());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                file_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    0,
                    &[0_u8; BCAT_NAME_SIZE * 2],
                ),
            )
            .result,
            BCAT_FAILED_OPEN_ENTITY
        );
    }
}
