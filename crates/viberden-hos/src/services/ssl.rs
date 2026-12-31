//! Horizon OS `ssl` (`ssl::sf::ISslService` / `ISslContext` / `ISslConnection`) deterministic
//! offline TLS service (`#![forbid(unsafe_code)]`).
//!
//! Per `docs/architecture.md §3.2`, `ssl` NEVER performs host TLS handshakes or opens OS sockets.
//! Context/certificate queries work deterministically in-memory while socket/handshake/I/O
//! operations fail closed with Horizon OS `SSLSrv` errors (`SSL_RESULT_NO_SOCKET` /
//! `SSL_RESULT_INVALID_SOCKET`) and increment [`SslState::offline_rejections`].
//!
//! Reference: `Vibeden/src/core/hle/service/ssl/ssl.cpp` & `ssl_backend.h`.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Horizon OS `ssl` result code: no socket bound (`module = 123, desc = 103`).
pub const SSL_RESULT_NO_SOCKET: ResultCode = ResultCode::from_raw(0x0000_CE7B);

/// Horizon OS `ssl` result code: invalid socket descriptor (`module = 123, desc = 106`).
pub const SSL_RESULT_INVALID_SOCKET: ResultCode = ResultCode::from_raw(0x0000_D47B);

/// Horizon OS `ssl` result code: invalid argument (`module = 123, desc = 200`).
pub const SSL_RESULT_INVALID_ARGUMENT: ResultCode = ResultCode::from_raw(0x0001_907B);

/// Maximum stored TLS SNI hostname length in bytes.
const SSL_MAX_HOSTNAME_BYTES: usize = 256;

/// Static command table for `ssl::sf::ISslService`.
pub const SSL_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetContextCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetCertificates",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetCertificateBufSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "SetInterfaceVersion",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ssl::sf::ISslContext`.
pub const SSL_CONTEXT_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "SetOption",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetOption",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "CreateConnection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetConnectionCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "ImportServerPki",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "ImportClientPki",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "RegisterInternalPki",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ssl::sf::ISslConnection`.
pub const SSL_CONNECTION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "SetSocketDescriptor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetHostName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "SetVerifyOption",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SetIoMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetHostName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "DoHandshake",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "DoHandshakeGetServerCert",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "Write",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "Pending",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "Peek",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "Poll",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Shared per-session offline SSL state.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct SslState {
    interface_version: u32,
    context_count: u32,
    connection_count: u32,
    offline_rejections: u64,
}

impl SslState {
    /// Creates a new offline [`SslState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            interface_version: 0,
            context_count: 0,
            connection_count: 0,
            offline_rejections: 0,
        }
    }

    /// Returns the number of deterministic offline SSL rejections recorded so far.
    #[must_use]
    pub const fn offline_rejections(&self) -> u64 {
        self.offline_rejections
    }

    /// Returns the currently configured SSL interface version (`SetInterfaceVersion`).
    #[must_use]
    pub const fn interface_version(&self) -> u32 {
        self.interface_version
    }

    const fn record_offline_rejection(&mut self) {
        self.offline_rejections = self.offline_rejections.saturating_add(1);
    }
}

/// Horizon OS `ssl` (`ssl::sf::ISslService`) root service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct SslService {
    name: &'static str,
    state: Arc<Mutex<SslState>>,
}

impl Default for SslService {
    fn default() -> Self {
        Self::new()
    }
}

impl SslService {
    /// Creates a standalone `ssl` service with fresh [`SslState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(SslState::new())))
    }

    /// Creates an `ssl` service sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<SslState>>) -> Self {
        Self::named("ssl", state)
    }

    /// Creates the service under port `name`: `ssl` for applications, `ssl:s` for system
    /// modules, which shares commands `0`-`9` and adds the system-only `100`-`103` (not served:
    /// recorded as unimplemented).
    #[must_use]
    pub const fn named(name: &'static str, state: Arc<Mutex<SslState>>) -> Self {
        Self { name, state }
    }
}

impl ServiceHandler for SslService {
    crate::ipc::saved_service!(SslService);

    fn service_name(&self) -> &'static str {
        self.name
    }

    fn interface_name(&self) -> &'static str {
        "ssl::sf::ISslService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SSL_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.context_count = guard.context_count.saturating_add(1);
                drop(guard);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(SslContext::new(Arc::clone(
                        &self.state,
                    ))))],
                    always_move_handles: false,
                }
            }
            1 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.context_count.to_le_bytes().to_vec())
            }
            2 | 3 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            5 => {
                let Some(ver) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.interface_version = ver;
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `ssl::sf::ISslContext` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct SslContext {
    state: Arc<Mutex<SslState>>,
}

impl SslContext {
    /// Creates an `ssl::sf::ISslContext` bound to `state`.
    #[must_use]
    pub const fn new(state: Arc<Mutex<SslState>>) -> Self {
        Self { state }
    }

    fn handle_raw_option_cmd(cmd_id: u32, raw_in: &[u8]) -> Option<IpcResponse> {
        match cmd_id {
            0 => Some(if raw_in.len() < 8 {
                IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE)
            } else {
                IpcResponse::ok()
            }),
            1 => Some(if raw_in.len() < 4 {
                IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE)
            } else {
                IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec())
            }),
            4 => Some(if raw_in.len() < 4 {
                IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE)
            } else {
                IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
            }),
            _ => None,
        }
    }
}

impl ServiceHandler for SslContext {
    crate::ipc::saved_service!(SslContext);

    fn service_name(&self) -> &'static str {
        "ssl"
    }

    fn interface_name(&self) -> &'static str {
        "ssl::sf::ISslContext"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SSL_CONTEXT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if let Some(resp) = Self::handle_raw_option_cmd(req.cmd_id, req.raw_in) {
            return resp;
        }
        match req.cmd_id {
            2 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.connection_count = guard.connection_count.saturating_add(1);
                drop(guard);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(SslConnection::new(
                        Arc::clone(&self.state),
                    )))],
                    always_move_handles: false,
                }
            }
            3 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.connection_count.to_le_bytes().to_vec())
            }
            5 => IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec()),
            8 => IpcResponse::ok(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.context_count = guard.context_count.saturating_sub(1);
        }
    }
}

/// Horizon OS `ssl::sf::ISslConnection` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct SslConnection {
    state: Arc<Mutex<SslState>>,
    hostname: Vec<u8>,
    verify_option: u32,
}

impl SslConnection {
    /// Creates an `ssl::sf::ISslConnection` bound to `state`.
    #[must_use]
    pub const fn new(state: Arc<Mutex<SslState>>) -> Self {
        Self {
            state,
            hostname: Vec::new(),
            verify_option: 0,
        }
    }

    fn reject_offline(&self, code: ResultCode) -> IpcResponse {
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.record_offline_rejection();
        IpcResponse::err(code)
    }

    fn handle_set_host_name(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let raw = req.buffers_a.first().map_or(&[][..], Vec::as_slice);
        let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        if nul > SSL_MAX_HOSTNAME_BYTES {
            return IpcResponse::err(SSL_RESULT_INVALID_ARGUMENT);
        }
        self.hostname.clear();
        if let Some(slice) = raw.get(..nul) {
            self.hostname.extend_from_slice(slice);
        }
        IpcResponse::ok()
    }

    fn handle_get_host_name(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let copy_len = self.hostname.len().min(cap);
        let mut out = Vec::with_capacity(copy_len);
        if let Some(slice) = self.hostname.get(..copy_len) {
            out.extend_from_slice(slice);
        }
        let len_u32 = u32::try_from(copy_len).unwrap_or(0);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: len_u32.to_le_bytes().to_vec(),
            out_buffers_b: vec![(0, out)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for SslConnection {
    crate::ipc::saved_service!(SslConnection);

    fn service_name(&self) -> &'static str {
        "ssl"
    }

    fn interface_name(&self) -> &'static str {
        "ssl::sf::ISslConnection"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SSL_CONNECTION_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.reject_offline(SSL_RESULT_INVALID_SOCKET)
            }
            1 => self.handle_set_host_name(req),
            2 => {
                let Some(opt) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.verify_option = opt;
                IpcResponse::ok()
            }
            3 => {
                let Some(mode) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if mode != 1 && mode != 2 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                }
                self.reject_offline(SSL_RESULT_NO_SOCKET)
            }
            5 => self.handle_get_host_name(req),
            8..=11 | 13 | 14 => self.reject_offline(SSL_RESULT_NO_SOCKET),
            12 => IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.connection_count = guard.connection_count.saturating_sub(1);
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
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    fn desc(address: u64, size: u64) -> BufferDescriptorABW {
        BufferDescriptorABW {
            address,
            size,
            flags: 0,
        }
    }

    #[test]
    fn ssl_context_connection_lifecycle_and_offline_rejections() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(SslState::new()));
        let st = Arc::clone(&state);
        router
            .registry_mut()
            .register("ssl", move || {
                Box::new(SslService::with_state(Arc::clone(&st)))
            })
            .expect("register ssl");
        let (_gh, ssl_sess) = open_direct_session(&mut kernel, &mut router, "ssl");
        let mut mem = MockGuestMem::new();

        // SetInterfaceVersion (5), GetCertificates (2), GetCertificateBufSize (3).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ssl_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &3_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().expect("lock").interface_version(), 3);
        for cmd in [2_u32, 3] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ssl_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(
                u32::from_le_bytes(r.raw_out[..4].try_into().expect("u32")),
                0
            );
        }

        // CreateContext (0) -> GetContextCount (1) == 1.
        let r0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ssl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[0_u8; 16]),
        );
        assert_eq!(r0.result, ResultCode::SUCCESS);
        let ctx_sess = resolve_move_session(&kernel, r0.move_handles[0]);
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ssl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(r1.raw_out[..4].try_into().expect("u32")),
            1
        );

        // Context options + PKI + CreateConnection (2) -> GetConnectionCount (3) == 1.
        for (cmd, raw) in [
            (0_u32, &[0_u8; 8][..]),
            (1, &[0_u8; 4]),
            (4, &[1_u8, 0, 0, 0]),
            (5, &[]),
            (8, &[]),
        ] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    ctx_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        let r_conn = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ctx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(r_conn.result, ResultCode::SUCCESS);
        let conn_sess = resolve_move_session(&kernel, r_conn.move_handles[0]);
        let r_cc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ctx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(r_cc.raw_out[..4].try_into().expect("u32")),
            1
        );

        // Closing connection decrements connection_count on context (kills on_close mutant).
        router.reclaim_session(&mut kernel, conn_sess);
        let r_cc_after = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ctx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(r_cc_after.raw_out[..4].try_into().expect("u32")),
            0
        );

        // Closing context decrements context_count cleanly.
        router.reclaim_session(&mut kernel, ctx_sess);
        let r1_after = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ssl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(r1_after.raw_out[..4].try_into().expect("u32")),
            0
        );

        assert_eq!(SSL_RESULT_NO_SOCKET.raw(), 0xCE7B);
        assert_eq!(SSL_RESULT_INVALID_SOCKET.raw(), 0xD47B);
        let svc = SslService::default();
        assert_eq!(svc.service_name(), "ssl");
        assert_eq!(svc.interface_name(), "ssl::sf::ISslService");
        assert_eq!(svc.command_table(), SSL_SERVICE_COMMANDS);
        let ctx_obj = SslContext::new(Arc::clone(&state));
        assert_eq!(ctx_obj.service_name(), "ssl");
        assert_eq!(ctx_obj.interface_name(), "ssl::sf::ISslContext");
        assert_eq!(ctx_obj.command_table(), SSL_CONTEXT_COMMANDS);
        let conn_obj = SslConnection::new(Arc::clone(&state));
        assert_eq!(conn_obj.service_name(), "ssl");
        assert_eq!(conn_obj.interface_name(), "ssl::sf::ISslConnection");
        assert_eq!(conn_obj.command_table(), SSL_CONNECTION_COMMANDS);
    }

    #[test]
    fn ssl_connection_hostname_and_offline_rejections() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(SslState::new()));
        let st = Arc::clone(&state);
        router
            .registry_mut()
            .register("ssl", move || {
                Box::new(SslService::with_state(Arc::clone(&st)))
            })
            .expect("register ssl");
        let (_gh, ssl_sess) = open_direct_session(&mut kernel, &mut router, "ssl");
        let mut mem = MockGuestMem::new();
        let r0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ssl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[0_u8; 16]),
        );
        let ctx_sess = resolve_move_session(&kernel, r0.move_handles[0]);
        let r_conn = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ctx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        let conn_sess = resolve_move_session(&kernel, r_conn.move_handles[0]);

        // Connection SetHostName (1) / GetHostName (5) / SetVerifyOption (2) / Pending (12).
        let (hn_in, hn_out) = (0x0010_0000_u64, 0x0010_1000_u64);
        mem.write_raw(hn_in, b"tls.invalid\0");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[desc(hn_in, 12)], &[], &[], 1, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r_hn = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            conn_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[desc(hn_out, 32)], &[], 5, &[]),
        );
        assert_eq!(r_hn.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(r_hn.raw_out[..4].try_into().expect("u32")),
            11
        );
        assert_eq!(&mem.read_raw(hn_out, 11), b"tls.invalid");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &0_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r_pend = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            conn_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 12, &[]),
        );
        assert_eq!(r_pend.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(r_pend.raw_out[..4].try_into().expect("i32")),
            0
        );

        // Offline rejections: SetSocketDescriptor (0) -> INVALID_SOCKET; SetIoMode (3) +
        // DoHandshake (8) / DoHandshakeGetServerCert (9) / Read (10) / Write (11) / Peek (13) /
        // Poll (14) -> NO_SOCKET.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &1_i32.to_le_bytes()),
            )
            .result,
            SSL_RESULT_INVALID_SOCKET
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &9_u32.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &1_u32.to_le_bytes()),
            )
            .result,
            SSL_RESULT_NO_SOCKET
        );
        for cmd in [8_u32, 9, 10, 11, 13, 14] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    conn_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
                )
                .result,
                SSL_RESULT_NO_SOCKET
            );
        }
        assert_eq!(state.lock().expect("lock").offline_rejections(), 8);

        let unk = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            conn_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 999, &[]),
        );
        assert_eq!(unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        assert!(!router.gaps().is_empty());
    }

    #[test]
    fn ssl_context_raw_option_length_boundaries() {
        for (cmd, exact, short) in [(0_u32, 8_usize, 4_usize), (1, 4, 2), (4, 4, 2)] {
            let exact_buf = vec![0_u8; exact];
            let short_buf = vec![0_u8; short];
            assert_eq!(
                SslContext::handle_raw_option_cmd(cmd, &exact_buf)
                    .expect("handled")
                    .result,
                ResultCode::SUCCESS
            );
            assert_eq!(
                SslContext::handle_raw_option_cmd(cmd, &short_buf)
                    .expect("handled")
                    .result,
                ResultCode::CMIF_INVALID_IN_RAW_SIZE
            );
        }
    }

    #[test]
    fn ssl_set_host_name_rejects_overlong_without_mutating_stored_hostname() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("ssl", || Box::new(SslService::new()))
            .expect("register ssl");
        let (_gh, ssl_sess) = open_direct_session(&mut kernel, &mut router, "ssl");
        let mut mem = MockGuestMem::new();
        let r0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ssl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[0_u8; 16]),
        );
        let ctx_sess = resolve_move_session(&kernel, r0.move_handles[0]);
        let r_conn = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ctx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        let conn_sess = resolve_move_session(&kernel, r_conn.move_handles[0]);

        // Exact SSL_MAX_HOSTNAME_BYTES (256) succeeds and is stored verbatim.
        let (hn_in, hn_out) = (0x0010_0000_u64, 0x0010_1000_u64);
        let exact = vec![b'a'; SSL_MAX_HOSTNAME_BYTES];
        mem.write_raw(hn_in, &exact);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[desc(hn_in, SSL_MAX_HOSTNAME_BYTES as u64)],
                    &[],
                    &[],
                    1,
                    &[],
                ),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Overlong (SSL_MAX_HOSTNAME_BYTES + 1) fails closed with SSL_RESULT_INVALID_ARGUMENT
        // and leaves stored hostname untouched.
        let overlong = vec![b'z'; SSL_MAX_HOSTNAME_BYTES + 1];
        mem.write_raw(hn_in, &overlong);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[desc(hn_in, (SSL_MAX_HOSTNAME_BYTES + 1) as u64)],
                    &[],
                    &[],
                    1,
                    &[],
                ),
            )
            .result,
            SSL_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(SSL_RESULT_INVALID_ARGUMENT.raw(), 0x0001_907B);

        let r_get = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            conn_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[desc(hn_out, SSL_MAX_HOSTNAME_BYTES as u64)],
                &[],
                5,
                &[],
            ),
        );
        assert_eq!(r_get.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(r_get.raw_out[..4].try_into().expect("u32")),
            u32::try_from(SSL_MAX_HOSTNAME_BYTES).expect("u32")
        );
        assert_eq!(mem.read_raw(hn_out, SSL_MAX_HOSTNAME_BYTES), exact);
    }
}
