//! Horizon OS `nsd:u` (`nsd::IManager`) deterministic offline service (`#![forbid(unsafe_code)]`).
//!
//! Per `docs/architecture.md §3.2`, `nsd:u` NEVER touches host networks or Nintendo servers.
//! Local environment queries (`GetEnvironmentIdentifier`, `GetApplicationServerEnvironmentType`,
//! `SetChangeEnvironmentIdentifierDisabled`, `IsChangeEnvironmentIdentifierDisabled`, `Resolve`,
//! `ResolveEx`) succeed deterministically in-memory; online NAS queries (`GetNasServiceSetting`,
//! `GetNasRequestFqdn`, `GetNasApiFqdn`) return [`NSD_RESULT_OFFLINE`] and increment
//! [`NsdState::offline_rejections`].
//!
//! Reference: `Vibeden/src/core/hle/service/sockets/nsd.cpp`.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Horizon OS `nsd` result code: offline / not available (`module = 141, desc = 3`).
pub const NSD_RESULT_OFFLINE: ResultCode = ResultCode::from_raw(0x0000_068D);

/// Horizon OS `nsd` result code: FQDN overflow (`module = 141, desc = 6`).
pub const NSD_RESULT_OVERFLOW: ResultCode = ResultCode::from_raw(0x0000_0C8D);

/// Maximum `nn::nsd::Fqdn` buffer size in bytes (`0x100` = 256, including NUL terminator).
pub const NSD_FQDN_MAX_LEN: usize = 0x100;

/// Default `nn::nsd::EnvironmentIdentifier` (`"lp1\0\0\0\0\0"`).
pub const NSD_DEFAULT_ENVIRONMENT_ID: [u8; 8] = *b"lp1\0\0\0\0\0";

/// Default `nn::oe::ServerEnvironmentType::Lp` (`1`).
pub const NSD_SERVER_ENV_LP: u32 = 1;

/// Static command table for `nsd::IManager` (`nsd:u`).
pub const NSD_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetEnvironmentIdentifier",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "SetChangeEnvironmentIdentifierDisabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "Resolve",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "ResolveEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 30,
        name: "GetNasServiceSetting",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 40,
        name: "GetNasRequestFqdn",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 42,
        name: "GetNasApiFqdn",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 63,
        name: "IsChangeEnvironmentIdentifierDisabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "GetApplicationServerEnvironmentType",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Shared per-session state for `nsd:u`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct NsdState {
    change_env_id_disabled: bool,
    offline_rejections: u64,
}

impl NsdState {
    /// Creates a new offline [`NsdState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            change_env_id_disabled: false,
            offline_rejections: 0,
        }
    }

    /// Returns the number of deterministic offline rejections returned by `nsd:u` so far.
    #[must_use]
    pub const fn offline_rejections(&self) -> u64 {
        self.offline_rejections
    }

    const fn record_offline_rejection(&mut self) {
        self.offline_rejections = self.offline_rejections.saturating_add(1);
    }
}

/// Horizon OS `nsd:u` (`nsd::IManager`) service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct NsdManager {
    name: &'static str,
    state: Arc<Mutex<NsdState>>,
}

impl Default for NsdManager {
    fn default() -> Self {
        Self::new()
    }
}

impl NsdManager {
    /// Creates a standalone `nsd:u` service with fresh [`NsdState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(NsdState::new())))
    }

    /// Creates an `nsd:u` service sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<NsdState>>) -> Self {
        Self::named("nsd:u", state)
    }

    /// Creates the same `nsd::IManager` under port `name` (`nsd:u` for applications, `nsd:a`
    /// for system modules; one command table on HOS).
    #[must_use]
    pub const fn named(name: &'static str, state: Arc<Mutex<NsdState>>) -> Self {
        Self { name, state }
    }

    fn handle_get_environment_identifier(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if cap < NSD_DEFAULT_ENVIRONMENT_ID.len() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: vec![(0, NSD_DEFAULT_ENVIRONMENT_ID.to_vec())],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_set_change_env_disabled(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&flag) = req.raw_in.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.change_env_id_disabled = flag != 0;
        IpcResponse::ok()
    }

    fn handle_is_change_env_disabled(&self) -> IpcResponse {
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        IpcResponse::ok_raw(vec![u8::from(guard.change_env_id_disabled)])
    }

    fn handle_resolve(req: &IpcRequest<'_>, extended: bool) -> IpcResponse {
        let Some(&out_cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let input = req.buffers_a.first().map_or(&[][..], Vec::as_slice);
        let nul_pos = input.iter().position(|&b| b == 0).unwrap_or(input.len());
        if nul_pos >= NSD_FQDN_MAX_LEN || nul_pos >= out_cap {
            return IpcResponse::err(NSD_RESULT_OVERFLOW);
        }
        let mut out = vec![0_u8; out_cap.min(NSD_FQDN_MAX_LEN)];
        if let (Some(dst), Some(src)) = (out.get_mut(..nul_pos), input.get(..nul_pos)) {
            dst.copy_from_slice(src);
        }
        let raw_out = if extended {
            ResultCode::SUCCESS.raw().to_le_bytes().to_vec()
        } else {
            Vec::new()
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: vec![(0, out)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_offline_nas_query(&self) -> IpcResponse {
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.record_offline_rejection();
        IpcResponse::err(NSD_RESULT_OFFLINE)
    }
}

impl ServiceHandler for NsdManager {
    crate::ipc::saved_service!(NsdManager);

    fn service_name(&self) -> &'static str {
        self.name
    }

    fn interface_name(&self) -> &'static str {
        "nsd::IManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NSD_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            11 => Self::handle_get_environment_identifier(req),
            15 => self.handle_set_change_env_disabled(req),
            20 => Self::handle_resolve(req, false),
            21 => Self::handle_resolve(req, true),
            30 | 40 | 42 => self.handle_offline_nas_query(),
            63 => self.handle_is_change_env_disabled(),
            100 => IpcResponse::ok_raw(NSD_SERVER_ENV_LP.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    fn desc(address: u64, size: u64) -> BufferDescriptorABW {
        BufferDescriptorABW {
            address,
            size,
            flags: 0,
        }
    }

    #[test]
    fn nsd_offline_queries_resolve_and_nas_rejections() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(NsdState::new()));
        let st = Arc::clone(&state);
        router
            .registry_mut()
            .register("nsd:u", move || {
                Box::new(NsdManager::with_state(Arc::clone(&st)))
            })
            .expect("register nsd:u");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "nsd:u");
        let mut mem = MockGuestMem::new();

        // cmd 11: GetEnvironmentIdentifier -> "lp1\0\0\0\0\0".
        let env_addr = 0x0010_0000_u64;
        let r11 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[desc(env_addr, 8)], &[], 11, &[]),
        );
        assert_eq!(r11.result, ResultCode::SUCCESS);
        assert_eq!(mem.read_raw(env_addr, 8), NSD_DEFAULT_ENVIRONMENT_ID);

        // cmd 11 with short buffer (< 8 bytes) rejected.
        let r11_short = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[desc(env_addr, 4)], &[], 11, &[]),
        );
        assert_eq!(r11_short.result, ResultCode::KERNEL_INVALID_SIZE);

        // cmd 15 & 63: Set/IsChangeEnvironmentIdentifierDisabled.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 15, &[1_u8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r63 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 63, &[]),
        );
        assert_eq!(r63.result, ResultCode::SUCCESS);
        assert_eq!(r63.raw_out[0], 1);

        // cmd 100: GetApplicationServerEnvironmentType -> Lp (1).
        let r100 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
        );
        assert_eq!(r100.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(r100.raw_out[..4].try_into().expect("u32")),
            NSD_SERVER_ENV_LP
        );

        // cmd 20 & 21: Resolve / ResolveEx passthrough + overflow rejection.
        let in_addr = 0x0011_0000_u64;
        let out_addr = 0x0012_0000_u64;
        mem.write_raw(in_addr, b"example.invalid\0");
        let r20 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[desc(in_addr, 16)],
                &[desc(out_addr, 256)],
                &[],
                20,
                &[],
            ),
        );
        assert_eq!(r20.result, ResultCode::SUCCESS);
        assert_eq!(&mem.read_raw(out_addr, 16), b"example.invalid\0");

        let r21 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[desc(in_addr, 16)],
                &[desc(out_addr, 256)],
                &[],
                21,
                &[],
            ),
        );
        assert_eq!(r21.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(r21.raw_out[..4].try_into().expect("u32")),
            ResultCode::SUCCESS.raw()
        );

        // Overflow when out buffer is too small for NUL-terminated FQDN.
        let r20_ov = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[desc(in_addr, 16)],
                &[desc(out_addr, 8)],
                &[],
                20,
                &[],
            ),
        );
        assert_eq!(r20_ov.result, NSD_RESULT_OVERFLOW);
    }

    #[test]
    fn nsd_nas_queries_fail_closed_offline_and_record_counter() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(NsdState::new()));
        let st = Arc::clone(&state);
        router
            .registry_mut()
            .register("nsd:u", move || {
                Box::new(NsdManager::with_state(Arc::clone(&st)))
            })
            .expect("register nsd:u");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "nsd:u");
        let mut mem = MockGuestMem::new();

        // cmd 30, 40, 42: NAS queries fail closed offline and increment counter.
        for cmd in [30_u32, 40, 42] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(r.result, NSD_RESULT_OFFLINE);
        }
        assert_eq!(state.lock().expect("lock").offline_rejections(), 3);

        // Unknown command records gap.
        let unk = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 999, &[]),
        );
        assert_eq!(unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        assert!(!router.gaps().is_empty());

        assert_eq!(NSD_RESULT_OFFLINE.raw(), 0x068D);
        assert_eq!(NSD_RESULT_OVERFLOW.raw(), 0x0C8D);

        let svc = NsdManager::default();
        assert_eq!(svc.service_name(), "nsd:u");
        assert_eq!(svc.interface_name(), "nsd::IManager");
        assert_eq!(svc.command_table(), NSD_MANAGER_COMMANDS);
    }
}
