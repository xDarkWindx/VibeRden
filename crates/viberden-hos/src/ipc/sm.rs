//! Horizon OS `"sm:"` service manager (`nn::sm::detail::IUserInterface`) over CMIF and TIPC.
//!
//! Pure Layer 1 (`#![forbid(unsafe_code)]`) implementation supporting:
//! - `0`: `Initialize` (CMIF) / `RegisterClient` (TIPC) — requires `send_pid == true`
//! - `1`: `GetService` — strict 8-byte ASCII name, `MissingService` gap reporting, TIPC null move handle on error
//! - `2`: `RegisterService` — distinct CMIF `(name, is_light, max_sessions)` vs TIPC `(name, max_sessions, is_light)` ABI order
//! - `3`: `UnregisterService`
//! - `4`: `DetachClient`

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Exact byte length of an encoded Horizon OS service name (`u64` LE).
pub const SM_SERVICE_NAME_LEN: usize = 8;

/// Static command metadata table for `"sm:"` (`nn::sm::detail::IUserInterface`).
pub const SM_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "RegisterService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "UnregisterService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "DetachClient",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Decodes and strictly validates an 8-byte Horizon OS service name (`u64` LE).
///
/// Rules:
/// - Input must provide at least 8 bytes.
/// - Cut at the first `0x00` byte; must be non-empty (`1..=8` characters).
/// - All characters before the first NUL must be printable non-space ASCII (`0x21..=0x7E`).
/// - All trailing bytes after the first NUL must be `0x00`.
pub fn decode_service_name(raw: &[u8]) -> Result<String, ResultCode> {
    let bytes = raw
        .get(..SM_SERVICE_NAME_LEN)
        .ok_or(ResultCode::SM_INVALID_SERVICE_NAME)?;

    let nul_pos = bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(SM_SERVICE_NAME_LEN);
    if nul_pos == 0 {
        return Err(ResultCode::SM_INVALID_SERVICE_NAME);
    }

    let prefix = bytes
        .get(..nul_pos)
        .ok_or(ResultCode::SM_INVALID_SERVICE_NAME)?;
    if prefix.iter().any(|&b| !(0x21..=0x7E).contains(&b)) {
        return Err(ResultCode::SM_INVALID_SERVICE_NAME);
    }

    let suffix = bytes
        .get(nul_pos..)
        .ok_or(ResultCode::SM_INVALID_SERVICE_NAME)?;
    if suffix.iter().any(|&b| b != 0) {
        return Err(ResultCode::SM_INVALID_SERVICE_NAME);
    }

    let text = std::str::from_utf8(prefix).map_err(|_| ResultCode::SM_INVALID_SERVICE_NAME)?;
    Ok(text.to_owned())
}

/// Encodes a valid ASCII service name into its 8-byte zero-padded Horizon OS wire form.
pub fn encode_service_name(name: &str) -> Result<[u8; SM_SERVICE_NAME_LEN], ResultCode> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || bytes.len() > SM_SERVICE_NAME_LEN
        || bytes.iter().any(|&b| !(0x21..=0x7E).contains(&b))
    {
        return Err(ResultCode::SM_INVALID_SERVICE_NAME);
    }
    let mut out = [0u8; SM_SERVICE_NAME_LEN];
    if let Some(dst) = out.get_mut(..bytes.len()) {
        dst.copy_from_slice(bytes);
    }
    Ok(out)
}

/// Per-session `"sm:"` (`nn::sm::detail::IUserInterface`) handler supporting CMIF and TIPC.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct SmUserInterface {
    initialized: bool,
}

impl SmUserInterface {
    /// Creates a new uninitialized `"sm:"` client session handler.
    #[must_use]
    pub const fn new() -> Self {
        Self { initialized: false }
    }

    /// Returns `true` after `Initialize`/`RegisterClient` and before `DetachClient`.
    #[must_use]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    fn get_service_error(is_tipc: bool, code: ResultCode) -> IpcResponse {
        // TIPC GetService always includes a move-handle slot (0 on error); CMIF omits it on error.
        if is_tipc {
            IpcResponse {
                result: code,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::MoveHandle(None)],
                always_move_handles: true,
            }
        } else {
            IpcResponse::err(code)
        }
    }

    fn handle_initialize(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.caller_pid.is_none() {
            return IpcResponse::err(ResultCode::SM_INVALID_CLIENT);
        }
        self.initialized = true;
        IpcResponse::ok()
    }

    fn handle_get_service(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.initialized {
            return Self::get_service_error(req.is_tipc, ResultCode::SM_INVALID_CLIENT);
        }
        let name = match decode_service_name(req.raw_in) {
            Ok(name) => name,
            Err(rc) => return Self::get_service_error(req.is_tipc, rc),
        };

        if let Some(handler) = ctx.create_registered_service(&name) {
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(handler)],
                always_move_handles: true,
            }
        } else {
            ctx.record_missing_service(&name);
            Self::get_service_error(req.is_tipc, ResultCode::SM_NOT_REGISTERED)
        }
    }

    fn handle_register_service(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if !self.initialized {
            return IpcResponse::err(ResultCode::SM_INVALID_CLIENT);
        }
        let name = match decode_service_name(req.raw_in) {
            Ok(name) => name,
            Err(rc) => return IpcResponse::err(rc),
        };
        let Some(w1) = read_u32_le(req.raw_in, 8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(w2) = read_u32_le(req.raw_in, 12) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        // CMIF orders (name, is_light: u32, max_sessions: u32), whereas TIPC orders
        // (name, max_sessions: u32, is_light: u32).
        let (is_light, max_sessions) = if req.is_tipc {
            ((w2 & 1) != 0, w1)
        } else {
            ((w1 & 1) != 0, w2)
        };

        match ctx.register_dynamic_service(name, is_light, max_sessions) {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_unregister_service(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if !self.initialized {
            return IpcResponse::err(ResultCode::SM_INVALID_CLIENT);
        }
        let name = match decode_service_name(req.raw_in) {
            Ok(name) => name,
            Err(rc) => return IpcResponse::err(rc),
        };
        match ctx.unregister_service(&name) {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_detach_client(&mut self) -> IpcResponse {
        self.initialized = false;
        IpcResponse::ok()
    }
}

impl ServiceHandler for SmUserInterface {
    crate::ipc::saved_service!(SmUserInterface);

    fn service_name(&self) -> &'static str {
        "sm:"
    }

    fn interface_name(&self) -> &'static str {
        "sm::IUserInterface"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SM_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_initialize(req),
            1 => self.handle_get_service(ctx, req),
            2 => self.handle_register_service(ctx, req),
            3 => self.handle_unregister_service(ctx, req),
            4 => self.handle_detach_client(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::HIPC_NOT_SUPPORTED)
            }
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
    use super::{decode_service_name, encode_service_name};
    use crate::result::ResultCode;

    #[test]
    fn decode_service_name_enforces_strict_8_byte_ascii_and_zero_padding() {
        assert_eq!(
            decode_service_name(b"fsp-srv\0"),
            Ok(String::from("fsp-srv"))
        );
        assert_eq!(
            decode_service_name(b"appletOE"),
            Ok(String::from("appletOE"))
        );
        assert_eq!(
            decode_service_name(b"hid\0\0\0\0\0"),
            Ok(String::from("hid"))
        );
        assert_eq!(
            decode_service_name(b"time:u\0\0EXTRA"),
            Ok(String::from("time:u"))
        );

        // Short slice (< 8 bytes) rejected.
        assert_eq!(
            decode_service_name(b"hid"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
        // Empty name (leading NUL) rejected.
        assert_eq!(
            decode_service_name(b"\0\0\0\0\0\0\0\0"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
        // Space (0x20) and control characters (< 0x21) rejected.
        assert_eq!(
            decode_service_name(b"bad name"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
        assert_eq!(
            decode_service_name(b"bad\x1f\0\0\0\0"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
        // DEL (0x7F) and high bytes (>= 0x80) rejected.
        assert_eq!(
            decode_service_name(b"bad\x7f\0\0\0\0"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
        assert_eq!(
            decode_service_name(b"bad\x80\0\0\0\0"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
        // Non-zero garbage after first NUL rejected.
        assert_eq!(
            decode_service_name(b"hid\0junk"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );

        // Boundary printable ASCII 0x21 ('!') and 0x7E ('~') accepted.
        assert_eq!(
            decode_service_name(b"!~\0\0\0\0\0\0"),
            Ok(String::from("!~"))
        );

        // Round-trip encode -> decode, including exact 8-byte boundary.
        let encoded = encode_service_name("set:sys").expect("valid name");
        assert_eq!(&encoded, b"set:sys\0");
        assert_eq!(decode_service_name(&encoded), Ok(String::from("set:sys")));
        let exact_eight = encode_service_name("fsp-srv!").expect("exact 8-byte name");
        assert_eq!(&exact_eight, b"fsp-srv!");
        assert_eq!(
            decode_service_name(&exact_eight),
            Ok(String::from("fsp-srv!"))
        );
        assert_eq!(
            encode_service_name(""),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
        assert_eq!(
            encode_service_name("123456789"),
            Err(ResultCode::SM_INVALID_SERVICE_NAME)
        );
    }

    #[test]
    fn sm_metadata_and_is_initialized_state_transitions() {
        use super::{SM_COMMANDS, SmUserInterface};
        use crate::ipc::ServiceHandler;

        let sm = SmUserInterface::new();
        assert!(!sm.is_initialized());
        assert_eq!(sm.service_name(), "sm:");
        assert_eq!(sm.interface_name(), "sm::IUserInterface");
        assert_eq!(sm.command_table(), SM_COMMANDS);
        assert_ne!(sm.command_table(), []);
        assert!(sm.supports_tipc());
    }
}
