//! Horizon OS `ro` (`ldr:ro`, `ro:1`, `ro:dmnt`) pure Layer 1 services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/ro/ro.cpp`, `ro_results.h`, `ro_types.h`.
//! Implements:
//! - [`RoService`] (`IRoInterface` for `ldr:ro` and `ro:1`):
//!   `0:LoadModule`, `1:UnloadModule`, `2:LoadNrr`, `3:UnloadNrr`, `4:Initialize`,
//!   `10:LoadNrrEx`.
//! - [`RoDebugMonitorService`] (`ro:dmnt::IDebugMonitorInterface`):
//!   `0:GetProcessModuleInfo` (fail-closed unimplemented).

use std::sync::{Arc, Mutex};

use crate::handle_table::ResolvedHandle;
use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Horizon OS `ErrorModule::RO` (`22`).
const RO_ERROR_MODULE: u16 = 22;
/// Page alignment required by `ro` for NRR/NRO/BSS addresses and sizes (`4 KiB`).
pub const RO_PAGE_SIZE: u64 = 0x1000;
/// Maximum simultaneously registered NRR regions per session (`0x100`, matching Vibeden).
pub const MAX_NRR_INFOS: usize = 0x100;
/// Maximum simultaneously loaded NRO modules per session (`0x100`, matching Vibeden).
pub const MAX_NRO_INFOS: usize = 0x100;

const fn ro_result(description: u16) -> ResultCode {
    ResultCode::from_raw((RO_ERROR_MODULE as u32) | ((description as u32) << 9))
}

/// RO: module already loaded (`module = 22, desc = 3`).
pub const RO_RESULT_ALREADY_LOADED: ResultCode = ro_result(3);
/// RO: too many NRO modules (`module = 22, desc = 7`).
pub const RO_RESULT_TOO_MANY_NRO: ResultCode = ro_result(7);
/// RO: too many NRR regions (`module = 22, desc = 8`).
pub const RO_RESULT_TOO_MANY_NRR: ResultCode = ro_result(8);
/// RO: invalid address (`module = 22, desc = 1025`).
pub const RO_RESULT_INVALID_ADDRESS: ResultCode = ro_result(1025);
/// RO: invalid size (`module = 22, desc = 1026`).
pub const RO_RESULT_INVALID_SIZE: ResultCode = ro_result(1026);
/// RO: NRO not loaded (`module = 22, desc = 1028`).
pub const RO_RESULT_NOT_LOADED: ResultCode = ro_result(1028);
/// RO: NRR not registered (`module = 22, desc = 1029`).
pub const RO_RESULT_NOT_REGISTERED: ResultCode = ro_result(1029);
/// RO: invalid session (`module = 22, desc = 1030`).
pub const RO_RESULT_INVALID_SESSION: ResultCode = ro_result(1030);
/// RO: invalid process (`module = 22, desc = 1031`).
pub const RO_RESULT_INVALID_PROCESS: ResultCode = ro_result(1031);

/// NRR kind distinguishing user-mode `ldr:ro` from JIT plugin `ro:1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NrrKind {
    /// Standard userland NRR (`ldr:ro`).
    User = 0,
    /// JIT plugin NRR (`ro:1`).
    JitPlugin = 1,
}

/// Static command table for `IRoInterface` (`ldr:ro`, `ro:1`).
pub const RO_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "LoadModule",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "UnloadModule",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "LoadNrr",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "UnloadNrr",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "LoadNrrEx",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ro:dmnt::IDebugMonitorInterface`.
pub const RO_DMNT_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetProcessModuleInfo",
    status: ServiceCmdStatus::Unimplemented,
}];

/// Registered NRR entry tracked in [`RoState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NrrEntry {
    /// Guest NRR heap address (page-aligned).
    pub nrr_address: u64,
    /// Guest NRR heap size (non-zero, page-aligned).
    pub nrr_size: u64,
    /// NRR kind (`User` or `JitPlugin`).
    pub kind: NrrKind,
}

/// Loaded NRO module entry tracked in [`RoState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NroEntry {
    /// Mapped base address returned to the guest.
    pub base_address: u64,
    /// Guest NRO heap source address.
    pub nro_address: u64,
    /// Guest NRO heap size.
    pub nro_size: u64,
    /// Guest BSS heap address.
    pub bss_address: u64,
    /// Guest BSS heap size.
    pub bss_size: u64,
}

/// Per-session bounded NRR/NRO registry state shared across `ldr:ro` and `ro:1`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoState {
    /// Registered NRR entries (bounded by [`MAX_NRR_INFOS`]).
    pub nrr_entries: Vec<NrrEntry>,
    /// Loaded NRO entries (bounded by [`MAX_NRO_INFOS`]).
    pub nro_entries: Vec<NroEntry>,
}

impl RoState {
    /// Creates an empty [`RoState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nrr_entries: Vec::new(),
            nro_entries: Vec::new(),
        }
    }

    /// Registers an NRR region after validating alignment, bounds, and capacity.
    pub fn load_nrr(
        &mut self,
        nrr_address: u64,
        nrr_size: u64,
        kind: NrrKind,
    ) -> Result<(), ResultCode> {
        validate_address_and_non_zero_size(nrr_address, nrr_size)?;
        if self
            .nrr_entries
            .iter()
            .any(|e| e.nrr_address == nrr_address)
        {
            return Err(RO_RESULT_INVALID_ADDRESS);
        }
        if self.nrr_entries.len() >= MAX_NRR_INFOS {
            return Err(RO_RESULT_TOO_MANY_NRR);
        }
        self.nrr_entries.push(NrrEntry {
            nrr_address,
            nrr_size,
            kind,
        });
        Ok(())
    }

    /// Unregisters a previously registered NRR region by address.
    pub fn unload_nrr(&mut self, nrr_address: u64) -> Result<(), ResultCode> {
        if !is_page_aligned(nrr_address) {
            return Err(RO_RESULT_INVALID_ADDRESS);
        }
        let Some(pos) = self
            .nrr_entries
            .iter()
            .position(|e| e.nrr_address == nrr_address)
        else {
            return Err(RO_RESULT_NOT_REGISTERED);
        };
        self.nrr_entries.remove(pos);
        Ok(())
    }

    /// Registers a loaded NRO module after validating sizes, alignment, overflow, and capacity.
    pub fn load_module(
        &mut self,
        nro_address: u64,
        nro_size: u64,
        bss_address: u64,
        bss_size: u64,
    ) -> Result<u64, ResultCode> {
        validate_address_and_non_zero_size(nro_address, nro_size)?;
        validate_address_and_size(bss_address, bss_size)?;
        if nro_size.checked_add(bss_size).is_none() {
            return Err(RO_RESULT_INVALID_SIZE);
        }
        if self
            .nro_entries
            .iter()
            .any(|e| e.nro_address == nro_address || e.base_address == nro_address)
        {
            return Err(RO_RESULT_ALREADY_LOADED);
        }
        if self.nro_entries.len() >= MAX_NRO_INFOS {
            return Err(RO_RESULT_TOO_MANY_NRO);
        }
        let base_address = nro_address;
        self.nro_entries.push(NroEntry {
            base_address,
            nro_address,
            nro_size,
            bss_address,
            bss_size,
        });
        Ok(base_address)
    }

    /// Unloads a previously loaded NRO module by its mapped base address.
    pub fn unload_module(&mut self, base_address: u64) -> Result<(), ResultCode> {
        if !is_page_aligned(base_address) {
            return Err(RO_RESULT_INVALID_ADDRESS);
        }
        let Some(pos) = self
            .nro_entries
            .iter()
            .position(|e| e.base_address == base_address)
        else {
            return Err(RO_RESULT_NOT_LOADED);
        };
        self.nro_entries.remove(pos);
        Ok(())
    }
}

const fn is_page_aligned(value: u64) -> bool {
    value & (RO_PAGE_SIZE - 1) == 0
}

fn validate_address_and_non_zero_size(address: u64, size: u64) -> Result<(), ResultCode> {
    if !is_page_aligned(address) {
        return Err(RO_RESULT_INVALID_ADDRESS);
    }
    if size == 0 || !is_page_aligned(size) {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    if address.checked_add(size).is_none() {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    Ok(())
}

fn validate_address_and_size(address: u64, size: u64) -> Result<(), ResultCode> {
    if !is_page_aligned(address) {
        return Err(RO_RESULT_INVALID_ADDRESS);
    }
    if !is_page_aligned(size) {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    if size != 0 && address.checked_add(size).is_none() {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    Ok(())
}

fn read_u64_le(buf: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

/// Horizon OS `IRoInterface` handler (`ldr:ro` or `ro:1`).
#[derive(Debug)]
pub struct RoService {
    service_name: &'static str,
    nrr_kind: NrrKind,
    registered_pid: Option<u64>,
    state: Arc<Mutex<RoState>>,
}

impl RoService {
    /// Creates an `IRoInterface` handler for `service_name` (`"ldr:ro"` or `"ro:1"`) with fresh
    /// [`RoState`].
    #[must_use]
    pub fn new(service_name: &'static str, nrr_kind: NrrKind) -> Self {
        Self::with_state(service_name, nrr_kind, Arc::new(Mutex::new(RoState::new())))
    }

    /// Creates an `IRoInterface` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(
        service_name: &'static str,
        nrr_kind: NrrKind,
        state: Arc<Mutex<RoState>>,
    ) -> Self {
        Self {
            service_name,
            nrr_kind,
            registered_pid: None,
            state,
        }
    }

    fn resolve_and_validate_pid(&self, req: &IpcRequest<'_>) -> Result<u64, ResultCode> {
        let raw_pid = read_u64_le(req.raw_in, 0).ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
        let pid = req.caller_pid.unwrap_or(raw_pid);
        match self.registered_pid {
            Some(registered) if registered == pid => Ok(pid),
            _ => Err(RO_RESULT_INVALID_PROCESS),
        }
    }
}

impl ServiceHandler for RoService {
    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "ro::IRoInterface"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        RO_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // LoadModule
            0 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let (Some(nro_addr), Some(nro_size), Some(bss_addr), Some(bss_size)) = (
                    read_u64_le(req.raw_in, 8),
                    read_u64_le(req.raw_in, 16),
                    read_u64_le(req.raw_in, 24),
                    read_u64_le(req.raw_in, 32),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.load_module(nro_addr, nro_size, bss_addr, bss_size) {
                    Ok(base_addr) => IpcResponse::ok_raw(base_addr.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // UnloadModule
            1 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let Some(nro_addr) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.unload_module(nro_addr) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // LoadNrr / LoadNrrEx
            2 | 10 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let (Some(nrr_addr), Some(nrr_size)) =
                    (read_u64_le(req.raw_in, 8), read_u64_le(req.raw_in, 16))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.load_nrr(nrr_addr, nrr_size, self.nrr_kind) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // UnloadNrr
            3 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let Some(nrr_addr) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.unload_nrr(nrr_addr) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // Initialize
            4 => {
                let Some(raw_pid) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match req.copy_handles.first() {
                    Some(ResolvedHandle::CurrentProcess | ResolvedHandle::Object(_)) => {}
                    _ => return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE),
                }
                if self.registered_pid.is_some() {
                    return IpcResponse::err(RO_RESULT_INVALID_SESSION);
                }
                let pid = req.caller_pid.unwrap_or(raw_pid);
                self.registered_pid = Some(pid);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `ro:dmnt::IDebugMonitorInterface` handler (fail-closed on unimplemented commands).
#[derive(Debug, Default)]
pub struct RoDebugMonitorService;

impl RoDebugMonitorService {
    /// Creates an `ro:dmnt` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for RoDebugMonitorService {
    fn service_name(&self) -> &'static str {
        "ro:dmnt"
    }

    fn interface_name(&self) -> &'static str {
        "ro:dmnt::IDebugMonitorInterface"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        RO_DMNT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
    use crate::ipc::IpcRouter;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    fn pack_u64s(words: &[u64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len().saturating_mul(8));
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[test]
    fn ro_initialize_and_nrr_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(RoState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("ldr:ro", move || {
                Box::new(RoService::with_state(
                    "ldr:ro",
                    NrrKind::User,
                    Arc::clone(&s),
                ))
            })
            .expect("register ldr:ro");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "ldr:ro");
        let mut mem = MockGuestMem::new();

        // Calling LoadNrr before Initialize fails with RO_RESULT_INVALID_PROCESS.
        let r_uninit = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &pack_u64s(&[0, 0x10000, 0x1000])),
        );
        assert_eq!(r_uninit.result, RO_RESULT_INVALID_PROCESS);

        // Initialize with CurrentProcess copy handle.
        let r_init = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                4,
                &pack_u64s(&[0]),
            ),
        );
        assert_eq!(r_init.result, ResultCode::SUCCESS);

        // Double Initialize fails with RO_RESULT_INVALID_SESSION.
        let r_init2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                4,
                &pack_u64s(&[0]),
            ),
        );
        assert_eq!(r_init2.result, RO_RESULT_INVALID_SESSION);

        // LoadNrr (cmd 2), LoadNrrEx (cmd 10), and UnloadNrr (cmd 3).
        let r_nrr = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 2, &pack_u64s(&[0, 0x20000, 0x1000])),
        );
        assert_eq!(r_nrr.result, ResultCode::SUCCESS);

        let r_nrr_ex = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 10, &pack_u64s(&[0, 0x30000, 0x2000])),
        );
        assert_eq!(r_nrr_ex.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().expect("lock").nrr_entries.len(), 2);

        let r_unrr = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 3, &pack_u64s(&[0, 0x20000])),
        );
        assert_eq!(r_unrr.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().expect("lock").nrr_entries.len(), 1);
    }

    #[test]
    fn ro_load_module_and_unload_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(RoState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("ldr:ro", move || {
                Box::new(RoService::with_state(
                    "ldr:ro",
                    NrrKind::User,
                    Arc::clone(&s),
                ))
            })
            .expect("register ldr:ro");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "ldr:ro");
        let mut mem = MockGuestMem::new();

        let r_init = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                4,
                &pack_u64s(&[0]),
            ),
        );
        assert_eq!(r_init.result, ResultCode::SUCCESS);

        // LoadModule (cmd 0) returns base_address.
        let r_mod = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[],
                &[],
                &[],
                &[],
                &[],
                0,
                &pack_u64s(&[0, 0x10_0000, 0x4000, 0x20_0000, 0x1000]),
            ),
        );
        assert_eq!(r_mod.result, ResultCode::SUCCESS);
        assert_eq!(r_mod.raw_out.get(..8), Some(0x10_0000_u64.to_le_bytes().as_slice()));

        // Duplicate LoadModule (cmd 0) at same address fails with RO_RESULT_ALREADY_LOADED.
        let r_mod_dup = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[],
                &[],
                &[],
                &[],
                &[],
                0,
                &pack_u64s(&[0, 0x10_0000, 0x4000, 0, 0]),
            ),
        );
        assert_eq!(r_mod_dup.result, RO_RESULT_ALREADY_LOADED);

        // UnloadModule (cmd 1).
        let r_umod = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 1, &pack_u64s(&[0, 0x10_0000])),
        );
        assert_eq!(r_umod.result, ResultCode::SUCCESS);
        assert!(state.lock().expect("lock").nro_entries.is_empty());
    }

    #[test]
    fn ro_validates_alignment_overflow_and_capacity() {
        let mut st = RoState::new();
        assert_eq!(
            st.load_nrr(0x1001, 0x1000, NrrKind::User),
            Err(RO_RESULT_INVALID_ADDRESS)
        );
        assert_eq!(
            st.load_nrr(0x1000, 0, NrrKind::User),
            Err(RO_RESULT_INVALID_SIZE)
        );
        assert_eq!(
            st.load_nrr(u64::MAX - 0xFFF, 0x2000, NrrKind::User),
            Err(RO_RESULT_INVALID_SIZE)
        );
        assert_eq!(
            st.load_module(0x1000, 0x1000, 0, u64::MAX - 0xFFF),
            Err(RO_RESULT_INVALID_SIZE)
        );

        for i in 0..MAX_NRR_INFOS {
            let idx = u64::try_from(i).unwrap_or(0);
            let addr = idx.saturating_add(1).saturating_mul(0x1_0000);
            assert_eq!(st.load_nrr(addr, 0x1000, NrrKind::User), Ok(()));
        }
        assert_eq!(
            st.load_nrr(0x2000_0000, 0x1000, NrrKind::User),
            Err(RO_RESULT_TOO_MANY_NRR)
        );

        for i in 0..MAX_NRO_INFOS {
            let idx = u64::try_from(i).unwrap_or(0);
            let addr = idx.saturating_add(1).saturating_mul(0x1_0000);
            assert!(st.load_module(addr, 0x1000, 0, 0).is_ok());
        }
        assert_eq!(
            st.load_module(0x3000_0000, 0x1000, 0, 0),
            Err(RO_RESULT_TOO_MANY_NRO)
        );
    }
}
