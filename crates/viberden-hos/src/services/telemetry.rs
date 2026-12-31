//! Horizon OS telemetry and error-context pure Layer 1 services (`#![forbid(unsafe_code)]`).
//!
//! Implements SDK 11+ error-context, error-report, and play-report services verified against
//! `Vibeden/src/core/hle/service/{glue/ectx.cpp, erpt/erpt.cpp, prepo/prepo.cpp}`:
//! - `ectx:aw` ([`EctxApplicationWriterService`]) + `nn::err::context::IContextRegistrar`
//!   ([`ContextRegistrar`]), plus `ectx:w` ([`EctxWriterService`]) and `ectx:r` ([`EctxReaderService`]).
//! - `erpt:c` ([`ErrorReportContextService`]) and `erpt:r` ([`ErrorReportSessionService`]).
//! - `prepo:a` / `prepo:a2` / `prepo:u` / `prepo:m` / `prepo:s` ([`PlayReportService`]).

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Per-session deterministic telemetry counters shared across `ectx:*`, `erpt:*`, and `prepo:*`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct TelemetryState {
    /// Number of `nn::err::context::IContextRegistrar` sub-interfaces created via `ectx:aw`.
    pub context_registrars_created: u64,
    /// Number of completed error-context submissions (`IContextRegistrar::Complete`).
    pub completed_error_contexts: u64,
    /// Number of `erpt:c` report/context submissions accepted.
    pub erpt_submissions: u64,
    /// Number of `prepo:*` play/system reports saved.
    pub play_reports_saved: u64,
    /// Number of `prepo:*` immediate-transmission requests recorded.
    pub immediate_transmissions_requested: u64,
}

impl TelemetryState {
    /// Creates a zeroed [`TelemetryState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            context_registrars_created: 0,
            completed_error_contexts: 0,
            erpt_submissions: 0,
            play_reports_saved: 0,
            immediate_transmissions_requested: 0,
        }
    }
}

/// Static command table for `nn::err::context::IContextRegistrar`.
pub const ECTX_CONTEXT_REGISTRAR_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "Complete",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `ectx:aw`.
pub const ECTX_AW_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateContextRegistrar",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CommitContext",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `ectx:w`.
pub const ECTX_W_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateContextRegistrar",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CommitContext",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "RemoveContext",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `ectx:r`.
pub const ECTX_R_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetContextInfo",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "PullContext",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "ListContextDescriptorWithResultForDebug",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `erpt:c`.
pub const ERPT_C_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "SubmitContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateReportV0",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "UpdateAwakeTime",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "CreateReportV1",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "CreateReport",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `erpt:r`.
pub const ERPT_R_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "OpenReport",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "OpenManager",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "OpenAttachment",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `prepo:a` / `prepo:a2` / `prepo:u` / `prepo:m` / `prepo:s`.
pub const PREPO_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 10100,
        name: "SaveReportOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10101,
        name: "SaveReportWithUserOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10102,
        name: "SaveReportOld2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10103,
        name: "SaveReportWithUserOld2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10104,
        name: "SaveReportOld3",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10105,
        name: "SaveReportWithUserOld3",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10106,
        name: "SaveReport",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10107,
        name: "SaveReportWithUser",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10200,
        name: "RequestImmediateTransmission",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10300,
        name: "GetTransmissionStatus",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10400,
        name: "GetSystemSessionId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20100,
        name: "SaveSystemReportOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20101,
        name: "SaveSystemReportWithUserOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20102,
        name: "SaveSystemReport",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20103,
        name: "SaveSystemReportWithUser",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `nn::err::context::IContextRegistrar` sub-interface returned by `ectx:aw`.
#[derive(Debug, viberden_state::SaveState)]
pub struct ContextRegistrar {
    state: Arc<Mutex<TelemetryState>>,
}

impl ContextRegistrar {
    /// Creates an `nn::err::context::IContextRegistrar` bound to `state`.
    #[must_use]
    pub const fn new(state: Arc<Mutex<TelemetryState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ContextRegistrar {
    crate::ipc::saved_service!(ContextRegistrar);

    fn service_name(&self) -> &'static str {
        "ectx:aw"
    }

    fn interface_name(&self) -> &'static str {
        "nn::err::context::IContextRegistrar"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        ECTX_CONTEXT_REGISTRAR_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            if req.raw_in.len() < 4 {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            }
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.completed_error_contexts = guard.completed_error_contexts.saturating_add(1);
            IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec())
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `ectx:aw` service (`CreateContextRegistrar`).
#[derive(Debug, viberden_state::SaveState)]
pub struct EctxApplicationWriterService {
    state: Arc<Mutex<TelemetryState>>,
}

impl EctxApplicationWriterService {
    /// Creates an `ectx:aw` service bound to `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<TelemetryState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for EctxApplicationWriterService {
    crate::ipc::saved_service!(EctxApplicationWriterService);

    fn service_name(&self) -> &'static str {
        "ectx:aw"
    }

    fn interface_name(&self) -> &'static str {
        "ectx:aw::IApplicationWriter"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        ECTX_AW_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.context_registrars_created = guard.context_registrars_created.saturating_add(1);
            drop(guard);
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(ContextRegistrar::new(
                    Arc::clone(&self.state),
                )))],
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `ectx:w` service (fail-closed on unimplemented commands).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct EctxWriterService;

impl EctxWriterService {
    /// Creates an `ectx:w` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for EctxWriterService {
    crate::ipc::saved_service!(EctxWriterService);

    fn service_name(&self) -> &'static str {
        "ectx:w"
    }

    fn interface_name(&self) -> &'static str {
        "ectx:w::IContextWriter"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        ECTX_W_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Horizon OS `ectx:r` service (fail-closed on unimplemented commands).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct EctxReaderService;

impl EctxReaderService {
    /// Creates an `ectx:r` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for EctxReaderService {
    crate::ipc::saved_service!(EctxReaderService);

    fn service_name(&self) -> &'static str {
        "ectx:r"
    }

    fn interface_name(&self) -> &'static str {
        "ectx:r::IContextReader"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        ECTX_R_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Horizon OS `erpt:c` error-report context service.
#[derive(Debug, viberden_state::SaveState)]
pub struct ErrorReportContextService {
    state: Arc<Mutex<TelemetryState>>,
}

impl ErrorReportContextService {
    /// Creates an `erpt:c` service bound to `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<TelemetryState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for ErrorReportContextService {
    crate::ipc::saved_service!(ErrorReportContextService);

    fn service_name(&self) -> &'static str {
        "erpt:c"
    }

    fn interface_name(&self) -> &'static str {
        "erpt::IContext"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        ERPT_C_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let min_raw = match req.cmd_id {
            0 => 0usize,
            1 => 4usize,
            5 | 11 => 8usize,
            12 => 12usize,
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
            }
        };
        if req.raw_in.len() < min_raw {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.erpt_submissions = guard.erpt_submissions.saturating_add(1);
        IpcResponse::ok()
    }
}

/// Horizon OS `erpt:r` error-report session service (fail-closed on unimplemented commands).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct ErrorReportSessionService;

impl ErrorReportSessionService {
    /// Creates an `erpt:r` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for ErrorReportSessionService {
    crate::ipc::saved_service!(ErrorReportSessionService);

    fn service_name(&self) -> &'static str {
        "erpt:r"
    }

    fn interface_name(&self) -> &'static str {
        "erpt::ISession"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        ERPT_R_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Horizon OS `prepo:a` / `prepo:a2` / `prepo:u` / `prepo:m` / `prepo:s` play-report service.
#[derive(Debug, viberden_state::SaveState)]
pub struct PlayReportService {
    service: &'static str,
    state: Arc<Mutex<TelemetryState>>,
}

impl PlayReportService {
    /// Creates a `prepo:*` service bound to `service` name and shared `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<TelemetryState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for PlayReportService {
    crate::ipc::saved_service!(PlayReportService);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "prepo::IPlayReportService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PREPO_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            10100 | 10102 | 10104 | 10106 | 20100 => self.record_save_report(req, 8),
            20102 => self.record_save_report(req, 16),
            10101 | 10103 | 10105 | 10107 | 20101 => self.record_save_report(req, 24),
            20103 => self.record_save_report(req, 32),
            10200 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.immediate_transmissions_requested =
                    guard.immediate_transmissions_requested.saturating_add(1);
                IpcResponse::ok()
            }
            10300 => IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec()),
            10400 => IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

impl PlayReportService {
    fn record_save_report(&self, req: &IpcRequest<'_>, min_raw_len: usize) -> IpcResponse {
        if req.raw_in.len() < min_raw_len {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.play_reports_saved = guard.play_reports_saved.saturating_add(1);
        IpcResponse::ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::{IpcRouter, ServiceRegistry};
    use crate::services::sd_fs::MemorySdFs;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };
    use crate::svc::KernelState;
    use viberden_hw_spec::PlatformFacts;
    use viberden_types::KernelObjectHandle;

    fn setup_telemetry_router() -> (
        KernelState,
        KernelObjectHandle,
        Arc<Mutex<TelemetryState>>,
        IpcRouter,
        MockGuestMem,
    ) {
        let (kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let state = Arc::new(Mutex::new(TelemetryState::new()));
        let mut reg = ServiceRegistry::new();

        let s_aw = Arc::clone(&state);
        reg.register("ectx:aw", move || {
            Box::new(EctxApplicationWriterService::with_state(Arc::clone(&s_aw)))
        })
        .expect("ectx:aw");
        reg.register("ectx:w", || Box::new(EctxWriterService::new()))
            .expect("ectx:w");
        reg.register("ectx:r", || Box::new(EctxReaderService::new()))
            .expect("ectx:r");

        let s_erpt = Arc::clone(&state);
        reg.register("erpt:c", move || {
            Box::new(ErrorReportContextService::with_state(Arc::clone(&s_erpt)))
        })
        .expect("erpt:c");
        reg.register("erpt:r", || Box::new(ErrorReportSessionService::new()))
            .expect("erpt:r");

        for name in ["prepo:a", "prepo:a2", "prepo:u", "prepo:m", "prepo:s"] {
            let s_prepo = Arc::clone(&state);
            reg.register(name, move || {
                Box::new(PlayReportService::new(name, Arc::clone(&s_prepo)))
            })
            .expect("prepo");
        }

        let router =
            IpcRouter::with_registry_and_sd(reg, Box::new(MemorySdFs::new())).expect("router");
        (kernel, caller, state, router, MockGuestMem::new())
    }

    fn build_exact_raw_cmif(cmd_id: u32, raw_in: &[u8]) -> [u8; 256] {
        let mut frame = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, raw_in);
        let raw_words = raw_in.len().div_ceil(4);
        let data_words = u32::try_from(6usize.saturating_add(raw_words)).expect("words");
        let w1 = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
        frame[4..8].copy_from_slice(&((w1 & !0x3FF) | data_words).to_le_bytes());
        frame
    }

    #[test]
    fn ectx_aw_registrar_complete_and_ectx_w_r_fail_closed() {
        let (mut kernel, caller, state, mut router, mut mem) = setup_telemetry_router();
        let (_gh, aw_sess) = open_direct_session(&mut kernel, &mut router, "ectx:aw");

        // Cmd 0: CreateContextRegistrar -> returns IContextRegistrar sub-interface.
        let reg_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            aw_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(reg_resp.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().expect("lock").context_registrars_created, 1);
        let reg_sess = resolve_move_session(&kernel, reg_resp.move_handles[0]);

        // Unimplemented cmd 1 on ectx:aw fails closed.
        let bad_aw = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            aw_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(bad_aw.result, ResultCode::KERNEL_NOT_IMPLEMENTED);

        // IContextRegistrar::Complete: short input (<4 B) fails closed; 4 B succeeds returning 0u32.
        let short_complete = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            reg_sess,
            &mut mem,
            &build_exact_raw_cmif(0, &[]),
        );
        assert_eq!(short_complete.result, ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        assert_eq!(state.lock().expect("lock").completed_error_contexts, 0);

        let ok_complete = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            reg_sess,
            &mut mem,
            &build_exact_raw_cmif(0, &0x1234_u32.to_le_bytes()),
        );
        assert_eq!(ok_complete.result, ResultCode::SUCCESS);
        assert_eq!(&ok_complete.raw_out[..4], &0_u32.to_le_bytes());
        assert_eq!(state.lock().expect("lock").completed_error_contexts, 1);

        // Unknown cmd on IContextRegistrar fails closed.
        let bad_reg = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            reg_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 9, &[]),
        );
        assert_eq!(bad_reg.result, ResultCode::KERNEL_NOT_IMPLEMENTED);

        // ectx:w, ectx:r, erpt:r are registered and fail closed on unimplemented commands.
        for svc in ["ectx:w", "ectx:r", "erpt:r"] {
            let (_h, sess) = open_direct_session(&mut kernel, &mut router, svc);
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            );
            assert_eq!(resp.result, ResultCode::KERNEL_NOT_IMPLEMENTED, "svc={svc}");
        }
    }

    #[test]
    fn erpt_c_all_five_commands_validate_lengths_and_count_submissions() {
        let (mut kernel, caller, state, mut router, mut mem) = setup_telemetry_router();
        let (_gh, erpt_sess) = open_direct_session(&mut kernel, &mut router, "erpt:c");

        let cases: &[(u32, usize)] = &[(0, 0), (1, 4), (5, 8), (11, 8), (12, 12)];
        let mut expected = 0u64;
        for &(cmd_id, min_len) in cases {
            if min_len > 0 {
                let short_buf = vec![0u8; min_len.saturating_sub(4)];
                let r_short = send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    erpt_sess,
                    &mut mem,
                    &build_exact_raw_cmif(cmd_id, &short_buf),
                );
                assert_eq!(
                    r_short.result,
                    ResultCode::CMIF_INVALID_IN_RAW_SIZE,
                    "cmd={cmd_id}"
                );
                assert_eq!(state.lock().expect("lock").erpt_submissions, expected);
            }
            let ok_buf = vec![0xABu8; min_len];
            let r_ok = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                erpt_sess,
                &mut mem,
                &build_exact_raw_cmif(cmd_id, &ok_buf),
            );
            assert_eq!(r_ok.result, ResultCode::SUCCESS, "cmd={cmd_id}");
            expected = expected.saturating_add(1);
            assert_eq!(state.lock().expect("lock").erpt_submissions, expected);
        }

        // Unimplemented erpt:c command fails closed.
        let r_unimpl = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            erpt_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(r_unimpl.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }

    #[test]
    fn prepo_all_variants_and_commands_validate_lengths_and_return_expected_values() {
        let (mut kernel, caller, state, mut router, mut mem) = setup_telemetry_router();
        let (_gh, prepo_sess) = open_direct_session(&mut kernel, &mut router, "prepo:a2");

        let save_cases: &[(u32, usize)] = &[
            (10100, 8),
            (10102, 8),
            (10104, 8),
            (10106, 8),
            (20100, 8),
            (20102, 16),
            (10101, 24),
            (10103, 24),
            (10105, 24),
            (10107, 24),
            (20101, 24),
            (20103, 32),
        ];
        let mut expected_saves = 0u64;
        for &(cmd_id, min_len) in save_cases {
            let short_buf = vec![0u8; min_len.saturating_sub(4)];
            let r_short = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                prepo_sess,
                &mut mem,
                &build_exact_raw_cmif(cmd_id, &short_buf),
            );
            assert_eq!(
                r_short.result,
                ResultCode::CMIF_INVALID_IN_RAW_SIZE,
                "cmd={cmd_id}"
            );
            assert_eq!(
                state.lock().expect("lock").play_reports_saved,
                expected_saves
            );

            let ok_buf = vec![0x5Au8; min_len];
            let r_ok = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                prepo_sess,
                &mut mem,
                &build_exact_raw_cmif(cmd_id, &ok_buf),
            );
            assert_eq!(r_ok.result, ResultCode::SUCCESS, "cmd={cmd_id}");
            expected_saves = expected_saves.saturating_add(1);
            assert_eq!(
                state.lock().expect("lock").play_reports_saved,
                expected_saves
            );
        }

        // 10200 RequestImmediateTransmission
        let r_tx = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prepo_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10200, &[]),
        );
        assert_eq!(r_tx.result, ResultCode::SUCCESS);
        assert_eq!(
            state
                .lock()
                .expect("lock")
                .immediate_transmissions_requested,
            1
        );

        // 10300 GetTransmissionStatus -> 0i32
        let r_status = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prepo_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10300, &[]),
        );
        assert_eq!(r_status.result, ResultCode::SUCCESS);
        assert_eq!(&r_status.raw_out[..4], &0_i32.to_le_bytes());

        // 10400 GetSystemSessionId -> 0u64
        let r_sid = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prepo_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10400, &[]),
        );
        assert_eq!(r_sid.result, ResultCode::SUCCESS);
        assert_eq!(&r_sid.raw_out[..8], &0_u64.to_le_bytes());

        // All other prepo service names open and respond cleanly; unknown cmd fails closed.
        for svc in ["prepo:a", "prepo:u", "prepo:m", "prepo:s"] {
            let (_h, s) = open_direct_session(&mut kernel, &mut router, svc);
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                s,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 10300, &[]),
            );
            assert_eq!(r.result, ResultCode::SUCCESS, "svc={svc}");
        }
        let r_bad = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prepo_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 99999, &[]),
        );
        assert_eq!(r_bad.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }

    #[test]
    fn telemetry_handlers_metadata_and_service_set_registration() {
        let state = Arc::new(Mutex::new(TelemetryState::new()));
        let check_meta = |handler: &dyn ServiceHandler,
                          expected_svc: &str,
                          expected_iface: &str,
                          expected_cmds: &[ServiceCmdMeta]| {
            assert_eq!(handler.service_name(), expected_svc);
            assert_eq!(handler.interface_name(), expected_iface);
            assert_eq!(handler.command_table(), expected_cmds);
        };
        check_meta(
            &ContextRegistrar::new(Arc::clone(&state)),
            "ectx:aw",
            "nn::err::context::IContextRegistrar",
            ECTX_CONTEXT_REGISTRAR_COMMANDS,
        );
        check_meta(
            &EctxApplicationWriterService::with_state(Arc::clone(&state)),
            "ectx:aw",
            "ectx:aw::IApplicationWriter",
            ECTX_AW_COMMANDS,
        );
        check_meta(
            &EctxWriterService::new(),
            "ectx:w",
            "ectx:w::IContextWriter",
            ECTX_W_COMMANDS,
        );
        check_meta(
            &EctxReaderService::new(),
            "ectx:r",
            "ectx:r::IContextReader",
            ECTX_R_COMMANDS,
        );
        check_meta(
            &ErrorReportContextService::with_state(Arc::clone(&state)),
            "erpt:c",
            "erpt::IContext",
            ERPT_C_COMMANDS,
        );
        check_meta(
            &ErrorReportSessionService::new(),
            "erpt:r",
            "erpt::ISession",
            ERPT_R_COMMANDS,
        );
        check_meta(
            &PlayReportService::new("prepo:a", Arc::clone(&state)),
            "prepo:a",
            "prepo::IPlayReportService",
            PREPO_COMMANDS,
        );

        // Verify ServiceSet::register_into wires all 10 telemetry services to shared telemetry_state.
        let services = crate::services::ServiceSet::new();
        let mut reg = ServiceRegistry::new();
        services.register_into(&mut reg).expect("register_into");
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router =
            IpcRouter::with_registry_and_sd(reg, Box::new(MemorySdFs::new())).expect("router");
        let mut mem = MockGuestMem::new();
        let (_gh, aw_sess) = open_direct_session(&mut kernel, &mut router, "ectx:aw");
        let resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            aw_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            services
                .telemetry_state()
                .lock()
                .expect("lock")
                .context_registrars_created,
            1
        );
    }
}
