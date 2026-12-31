//! Horizon OS `sfdnsres` deterministic offline DNS resolver service (`#![forbid(unsafe_code)]`).
//!
//! Per `docs/architecture.md §3.2`, `sfdnsres` NEVER touches host DNS or OS sockets. All name
//! resolution requests deterministically return offline `EAI_AGAIN` / `NetDbError::TryAgain` and
//! increment [`SfdnsresState::offline_rejections`] so nothing fails silently.
//!
//! Reference: `Vibeden/src/core/hle/service/sockets/sfdnsres.cpp`.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Horizon OS `GetAddrInfoError::AGAIN` (`2`, temporary offline name resolution failure).
pub const SFDNSRES_EAI_AGAIN: i32 = 2;

/// Horizon OS `NetDbError::TryAgain` (`2`).
pub const SFDNSRES_NETDB_TRY_AGAIN: i32 = 2;

/// Static command table for `sfdnsres::IResolver`.
pub const SFDNSRES_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetHostByNameRequest",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetGaiStringErrorRequest",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "GetAddrInfoRequest",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetHostByNameRequestWithOptions",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GetAddrInfoRequestWithOptions",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "ResolverSetOptionRequest",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Shared per-session state for offline `sfdnsres`.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct SfdnsresState {
    offline_rejections: u64,
}

impl SfdnsresState {
    /// Creates a new offline [`SfdnsresState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            offline_rejections: 0,
        }
    }

    /// Returns the number of deterministic offline DNS resolution rejections recorded so far.
    #[must_use]
    pub const fn offline_rejections(&self) -> u64 {
        self.offline_rejections
    }

    const fn record_offline_rejection(&mut self) {
        self.offline_rejections = self.offline_rejections.saturating_add(1);
    }
}

/// Horizon OS `sfdnsres` (`sfdnsres::IResolver`) deterministic offline handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct SfdnsresService {
    state: Arc<Mutex<SfdnsresState>>,
}

impl Default for SfdnsresService {
    fn default() -> Self {
        Self::new()
    }
}

impl SfdnsresService {
    /// Creates a standalone `sfdnsres` service with fresh [`SfdnsresState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(SfdnsresState::new())))
    }

    /// Creates an `sfdnsres` service sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<SfdnsresState>>) -> Self {
        Self { state }
    }

    fn record_rejection(&self) -> Result<(), ResultCode> {
        let Ok(mut guard) = self.state.lock() else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.record_offline_rejection();
        Ok(())
    }

    fn handle_get_host_by_name(&self) -> IpcResponse {
        if let Err(rc) = self.record_rejection() {
            return IpcResponse::err(rc);
        }
        // Output: netdb_error (i32) + bsd_errno (i32) + data_size (u32).
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&SFDNSRES_NETDB_TRY_AGAIN.to_le_bytes());
        out.extend_from_slice(&0_i32.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        IpcResponse::ok_raw(out)
    }

    fn handle_get_host_by_name_with_options(&self) -> IpcResponse {
        if let Err(rc) = self.record_rejection() {
            return IpcResponse::err(rc);
        }
        // Output: data_size (u32) + netdb_error (i32) + bsd_errno (i32).
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&SFDNSRES_NETDB_TRY_AGAIN.to_le_bytes());
        out.extend_from_slice(&0_i32.to_le_bytes());
        IpcResponse::ok_raw(out)
    }

    fn handle_get_addr_info(&self) -> IpcResponse {
        if let Err(rc) = self.record_rejection() {
            return IpcResponse::err(rc);
        }
        // Output: bsd_errno (i32) + gai_error (i32) + data_size (u32).
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0_i32.to_le_bytes());
        out.extend_from_slice(&SFDNSRES_EAI_AGAIN.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        IpcResponse::ok_raw(out)
    }

    fn handle_get_addr_info_with_options(&self) -> IpcResponse {
        if let Err(rc) = self.record_rejection() {
            return IpcResponse::err(rc);
        }
        // Output: data_size (u32) + gai_error (i32) + netdb_error (i32) + bsd_errno (i32).
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&SFDNSRES_EAI_AGAIN.to_le_bytes());
        out.extend_from_slice(&SFDNSRES_NETDB_TRY_AGAIN.to_le_bytes());
        out.extend_from_slice(&0_i32.to_le_bytes());
        IpcResponse::ok_raw(out)
    }

    fn handle_get_gai_string_error(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(gai_errno) = read_i32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let msg = gai_error_message(gai_errno).as_bytes();
        let mut out = Vec::with_capacity(cap.min(msg.len().saturating_add(1)));
        if cap > 0 {
            let copy_len = msg.len().min(cap.saturating_sub(1));
            if let Some(prefix) = msg.get(..copy_len) {
                out.extend_from_slice(prefix);
            }
            out.push(0);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: vec![(0, out)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for SfdnsresService {
    crate::ipc::saved_service!(SfdnsresService);

    fn service_name(&self) -> &'static str {
        "sfdnsres"
    }

    fn interface_name(&self) -> &'static str {
        "sfdnsres::IResolver"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SFDNSRES_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            2 => self.handle_get_host_by_name(),
            5 => Self::handle_get_gai_string_error(req),
            6 => self.handle_get_addr_info(),
            10 => self.handle_get_host_by_name_with_options(),
            12 => self.handle_get_addr_info_with_options(),
            14 => IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Maps a Horizon OS `GetAddrInfoError` integer to a deterministic ASCII description.
#[must_use]
pub const fn gai_error_message(gai_errno: i32) -> &'static str {
    match gai_errno {
        0 => "Success",
        2 => "Temporary failure in name resolution",
        7 => "No address associated with hostname",
        8 => "hostname nor servname provided, or not known",
        _ => "Unknown resolver error",
    }
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(i32::from_le_bytes(arr))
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

    fn read_i32(bytes: &[u8], offset: usize) -> i32 {
        read_i32_le(bytes, offset).expect("i32")
    }

    #[test]
    fn sfdnsres_offline_queries_increment_counter_and_format_gai_strings() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(SfdnsresState::new()));
        let st = Arc::clone(&state);
        router
            .registry_mut()
            .register("sfdnsres", move || {
                Box::new(SfdnsresService::with_state(Arc::clone(&st)))
            })
            .expect("register sfdnsres");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "sfdnsres");
        let mut mem = MockGuestMem::new();

        // cmd 2: GetHostByNameRequest -> TryAgain (2), errno 0, size 0.
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[0_u8; 16]),
        );
        assert_eq!(r2.result, ResultCode::SUCCESS);
        assert_eq!(read_i32(&r2.raw_out, 0), SFDNSRES_NETDB_TRY_AGAIN);
        assert_eq!(read_i32(&r2.raw_out, 4), 0);
        assert_eq!(read_i32(&r2.raw_out, 8), 0);

        // cmd 6: GetAddrInfoRequest -> errno 0, EAI_AGAIN (2), size 0.
        let r6 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[0_u8; 16]),
        );
        assert_eq!(r6.result, ResultCode::SUCCESS);
        assert_eq!(read_i32(&r6.raw_out, 0), 0);
        assert_eq!(read_i32(&r6.raw_out, 4), SFDNSRES_EAI_AGAIN);
        assert_eq!(read_i32(&r6.raw_out, 8), 0);

        // cmd 10: GetHostByNameRequestWithOptions -> size 0, TryAgain (2), errno 0.
        let r10 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[0_u8; 16]),
        );
        assert_eq!(r10.result, ResultCode::SUCCESS);
        assert_eq!(read_i32(&r10.raw_out, 0), 0);
        assert_eq!(read_i32(&r10.raw_out, 4), SFDNSRES_NETDB_TRY_AGAIN);
        assert_eq!(read_i32(&r10.raw_out, 8), 0);

        // cmd 12: GetAddrInfoRequestWithOptions -> size 0, EAI_AGAIN, TryAgain, errno 0.
        let r12 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 12, &[0_u8; 16]),
        );
        assert_eq!(r12.result, ResultCode::SUCCESS);
        assert_eq!(read_i32(&r12.raw_out, 0), 0);
        assert_eq!(read_i32(&r12.raw_out, 4), SFDNSRES_EAI_AGAIN);
        assert_eq!(read_i32(&r12.raw_out, 8), SFDNSRES_NETDB_TRY_AGAIN);
        assert_eq!(read_i32(&r12.raw_out, 12), 0);
        assert_eq!(state.lock().expect("lock").offline_rejections(), 4);

        // cmd 14: ResolverSetOptionRequest -> errno 0 (no rejection increment).
        let r14 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 14, &[]),
        );
        assert_eq!(r14.result, ResultCode::SUCCESS);
        assert_eq!(read_i32(&r14.raw_out, 0), 0);
        assert_eq!(state.lock().expect("lock").offline_rejections(), 4);

        // cmd 5: GetGaiStringErrorRequest writes NUL-terminated error message into B-buffer.
        let out_addr = 0x0010_0000_u64;
        let r5 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[BufferDescriptorABW {
                    address: out_addr,
                    size: 64,
                    flags: 0,
                }],
                &[],
                5,
                &SFDNSRES_EAI_AGAIN.to_le_bytes(),
            ),
        );
        assert_eq!(r5.result, ResultCode::SUCCESS);
        let msg = mem.read_raw(out_addr, 36);
        assert!(msg.starts_with(b"Temporary failure in name resolution"));
        assert_eq!(gai_error_message(0), "Success");
        assert_eq!(gai_error_message(7), "No address associated with hostname");
        assert_eq!(
            gai_error_message(8),
            "hostname nor servname provided, or not known"
        );
        assert_eq!(gai_error_message(99), "Unknown resolver error");

        // cmd 5 without B-buffer fails closed with KERNEL_INVALID_SIZE.
        let r5_err = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &0_i32.to_le_bytes()),
        );
        assert_eq!(r5_err.result, ResultCode::KERNEL_INVALID_SIZE);

        // cmd 5 with zero-length B-buffer succeeds with empty output (kills > vs >= mutant).
        let zero_req = IpcRequest {
            is_tipc: false,
            cmd_id: 5,
            caller_pid: None,
            raw_in: &SFDNSRES_EAI_AGAIN.to_le_bytes(),
            buffers_x: &[],
            buffers_a: &[],
            buffer_b_lens: &[0],
            buffer_c_lens: &[],
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
        };
        let r5_zero = SfdnsresService::handle_get_gai_string_error(&zero_req);
        assert_eq!(r5_zero.result, ResultCode::SUCCESS);
        assert_eq!(r5_zero.out_buffers_b[0].1.len(), 0);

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

        let svc = SfdnsresService::default();
        assert_eq!(svc.service_name(), "sfdnsres");
        assert_eq!(svc.interface_name(), "sfdnsres::IResolver");
        assert_eq!(svc.command_table(), SFDNSRES_COMMANDS);
    }
}
