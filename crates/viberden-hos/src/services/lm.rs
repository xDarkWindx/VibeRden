//! Horizon OS `lm` (`LogManager` / `ILogger`) pure Layer 1 service (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/lm/lm.cpp`.
//!
//! Implements:
//! - [`LogManager`] (`lm::ILogService`, registered as `"lm"`): `OpenLogger` (cmd `0`).
//! - [`Logger`] (`lm::ILogger`): `Log` (cmd `0`), `SetDestination` (cmd `1`).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Default Horizon OS `LogDestination::All` bitmask (`0xFFFF`).
pub const LM_DEFAULT_DESTINATION: u32 = 0xFFFF;
/// Size in bytes of Horizon OS `LogPacketHeader` (`0x18` bytes).
pub const LM_PACKET_HEADER_SIZE: usize = 0x18;
/// Maximum number of recent decoded log messages retained per session.
pub const LM_MAX_STORED_ENTRIES: usize = 64;
/// Maximum UTF-8 byte length extracted from a single `TextLog` chunk.
pub const LM_MAX_MESSAGE_BYTES: usize = 256;

const LOG_CHUNK_KEY_TEXT_LOG: u64 = 2;
const LM_MAX_CHUNKS: usize = 64;

/// Static command table for `lm::ILogService` (`"lm"`).
pub const LOG_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "OpenLogger",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `lm::ILogger`.
pub const LOGGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Log",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetDestination",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Per-session bounded state for `lm` / `ILogger`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LmState {
    /// Active `LogDestination` bitmask set via `SetDestination`.
    pub destination: u32,
    /// Total `ILogger::Log` packets accepted.
    pub total_packets: u64,
    /// Count of `ILogger::Log` calls whose buffer was missing or shorter than `0x18` bytes.
    pub short_packets: u64,
    /// Bounded ring of recent `TextLog` messages extracted from guest log packets.
    pub recent_messages: VecDeque<String>,
}

impl Default for LmState {
    fn default() -> Self {
        Self::new()
    }
}

impl LmState {
    /// Creates a fresh per-session [`LmState`] with `destination = LM_DEFAULT_DESTINATION`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            destination: LM_DEFAULT_DESTINATION,
            total_packets: 0,
            short_packets: 0,
            recent_messages: VecDeque::new(),
        }
    }

    fn record_packet(&mut self, packet: Option<&[u8]>) {
        self.total_packets = self.total_packets.saturating_add(1);
        let Some(bytes) = packet else {
            self.short_packets = self.short_packets.saturating_add(1);
            return;
        };
        if bytes.len() < LM_PACKET_HEADER_SIZE {
            self.short_packets = self.short_packets.saturating_add(1);
            return;
        }
        if let Some(msg) = extract_text_log(bytes) {
            if self.recent_messages.len() >= LM_MAX_STORED_ENTRIES {
                let _ = self.recent_messages.pop_front();
            }
            self.recent_messages.push_back(msg);
        }
    }
}

fn read_leb128(data: &[u8]) -> Option<(u64, &[u8])> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    let mut idx = 0_usize;
    for _ in 0..8_usize {
        let &byte = data.get(idx)?;
        idx = idx.saturating_add(1);
        result |= u64::from(byte & 0x7F).checked_shl(shift)?;
        if (byte & 0x80) == 0 {
            return Some((result, data.get(idx..)?));
        }
        shift = shift.saturating_add(7);
    }
    Some((result, data.get(idx..)?))
}

/// Extracts the bounded UTF-8 `TextLog` chunk (`key == 2`) from a Horizon OS `lm` packet, if any.
#[must_use]
pub fn extract_text_log(packet: &[u8]) -> Option<String> {
    let mut rest = packet.get(LM_PACKET_HEADER_SIZE..)?;
    for _ in 0..LM_MAX_CHUNKS {
        if rest.is_empty() {
            break;
        }
        let (key, after_key) = read_leb128(rest)?;
        let (raw_len, after_len) = read_leb128(after_key)?;
        let chunk_len = usize::try_from(raw_len).ok()?;
        let read_len = chunk_len.min(after_len.len());
        let (chunk, tail) = after_len.split_at_checked(read_len)?;
        rest = tail;

        if key == LOG_CHUNK_KEY_TEXT_LOG && !chunk.is_empty() {
            let bounded_len = chunk.len().min(LM_MAX_MESSAGE_BYTES);
            let slice = chunk.get(..bounded_len)?;
            return Some(String::from_utf8_lossy(slice).into_owned());
        }
    }
    None
}

/// Horizon OS `lm` (`lm::ILogService`) root service handler.
#[derive(Debug)]
pub struct LogManager {
    state: Arc<Mutex<LmState>>,
}

impl Default for LogManager {
    fn default() -> Self {
        Self::new()
    }
}

impl LogManager {
    /// Creates a `LogManager` with fresh per-session [`LmState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(LmState::new())))
    }

    /// Creates a `LogManager` sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<LmState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for LogManager {
    fn service_name(&self) -> &'static str {
        "lm"
    }

    fn interface_name(&self) -> &'static str {
        "lm::ILogService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LOG_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            // `OpenLogger`: returns a new `ILogger` sub-session sharing `LmState`.
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(Logger::with_state(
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

/// Horizon OS `lm::ILogger` sub-interface handler.
#[derive(Debug)]
pub struct Logger {
    state: Arc<Mutex<LmState>>,
}

impl Logger {
    /// Creates an `ILogger` sub-session bound to `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<LmState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for Logger {
    fn service_name(&self) -> &'static str {
        "lm"
    }

    fn interface_name(&self) -> &'static str {
        "lm::ILogger"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        LOGGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                // `Log`: Horizon's `ILogger::Log` always returns `SUCCESS` (`lm.cpp:105`),
                // accepting AutoSelect (Type-A or Type-X) log packet buffers without panicking.
                let packet = req
                    .buffers_a
                    .first()
                    .or_else(|| req.buffers_x.first())
                    .map(Vec::as_slice);
                if let Ok(mut guard) = self.state.lock() {
                    guard.record_packet(packet);
                }
                IpcResponse::ok()
            }
            1 => {
                // `SetDestination(u32 destination)`
                let Some(dest_bytes) = req.raw_in.get(..4) else {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                };
                let Ok(arr): Result<[u8; 4], _> = dest_bytes.try_into() else {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                };
                let destination = u32::from_le_bytes(arr);
                if let Ok(mut guard) = self.state.lock() {
                    guard.destination = destination;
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

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use viberden_hw_spec::PlatformFacts;

    use super::{
        LM_DEFAULT_DESTINATION, LM_MAX_MESSAGE_BYTES, LM_MAX_STORED_ENTRIES, LM_PACKET_HEADER_SIZE,
        LOG_MANAGER_COMMANDS, LOGGER_COMMANDS, LmState, LogManager, Logger, extract_text_log,
    };
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorX};
    use crate::ipc::{IpcRouter, ServiceHandler};
    use crate::result::ResultCode;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    fn build_log_packet(text: &[u8]) -> Vec<u8> {
        let mut pkt = vec![0_u8; LM_PACKET_HEADER_SIZE];
        // flags = Head | Tail | LittleEndian (0x07), severity = Info (1)
        pkt[16] = 0x07;
        pkt[18] = 1;
        // Key = 0 (LogSessionBegin), len = 0
        pkt.push(0);
        pkt.push(0);
        // Key = 6 (ModuleName), len = 3 ("app") — must be skipped before TextLog
        pkt.push(6);
        pkt.push(3);
        pkt.extend_from_slice(b"app");
        // Key = 2 (TextLog), LEB128 len
        pkt.push(2);
        let mut rem = text.len();
        loop {
            let mut b = u8::try_from(rem & 0x7F).unwrap();
            rem >>= 7;
            if rem != 0 {
                b |= 0x80;
            }
            pkt.push(b);
            if rem == 0 {
                break;
            }
        }
        pkt.extend_from_slice(text);
        pkt
    }

    #[test]
    fn lm_open_logger_log_and_set_destination_roundtrip() {
        let state = Arc::new(Mutex::new(LmState::default()));
        assert_eq!(state.lock().unwrap().destination, LM_DEFAULT_DESTINATION);

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let st_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("lm", move || {
                Box::new(LogManager::with_state(Arc::clone(&st_clone)))
            })
            .unwrap();
        let (_gh, lm_sess) = open_direct_session(&mut kernel, &mut router, "lm");
        let mut mem = MockGuestMem::new();

        // Check metadata.
        let mgr = LogManager::new();
        assert_eq!(mgr.service_name(), "lm");
        assert_eq!(mgr.interface_name(), "lm::ILogService");
        assert_eq!(mgr.command_table(), LOG_MANAGER_COMMANDS);
        let lg = Logger::with_state(Arc::clone(&state));
        assert_eq!(lg.service_name(), "lm");
        assert_eq!(lg.interface_name(), "lm::ILogger");
        assert_eq!(lg.command_table(), LOGGER_COMMANDS);

        // Unknown command on LogManager fails closed.
        let bad_mgr = build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                lm_sess,
                &mut mem,
                &bad_mgr
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // OpenLogger (cmd 0) returns ILogger sub-session.
        let open_req = build_cmif_req(true, &[], &[], &[], &[], &[], 0, &0_u64.to_le_bytes());
        let open_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            lm_sess,
            &mut mem,
            &open_req,
        );
        assert_eq!(open_resp.result, ResultCode::SUCCESS);
        let logger_sess = resolve_move_session(&kernel, open_resp.move_handles[0]);

        // SetDestination (cmd 1) updates bitmask cleanly.
        let set_dest = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &0x0003_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                logger_sess,
                &mut mem,
                &set_dest
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().unwrap().destination, 0x0003);

        // Unknown command on ILogger fails closed.
        let bad_lg = build_cmif_req(false, &[], &[], &[], &[], &[], 42, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                logger_sess,
                &mut mem,
                &bad_lg
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // Log (cmd 0) via Type-A, Type-X, short (< 0x18), and missing buffers.
        let pkt_a = build_log_packet(b"hello from buffer A");
        let addr_a = 0x0010_0000_u64;
        mem.write_raw(addr_a, &pkt_a);
        let desc_a = BufferDescriptorABW {
            address: addr_a,
            size: u64::try_from(pkt_a.len()).unwrap(),
            flags: 0,
        };
        let pkt_x = build_log_packet(b"hello from buffer X");
        let addr_x = 0x0011_0000_u64;
        mem.write_raw(addr_x, &pkt_x);
        let desc_x = BufferDescriptorX {
            counter: 0,
            address: addr_x,
            size: u16::try_from(pkt_x.len()).unwrap(),
        };
        let short_addr = 0x0012_0000_u64;
        mem.write_raw(short_addr, &[0xAA_u8; 8]);
        let desc_short = BufferDescriptorABW {
            address: short_addr,
            size: 8,
            flags: 0,
        };
        for req in [
            build_cmif_req(false, &[], &[], &[desc_a], &[], &[], 0, &[]),
            build_cmif_req(false, &[], &[desc_x], &[], &[], &[], 0, &[]),
            build_cmif_req(false, &[], &[], &[desc_short], &[], &[], 0, &[]),
            build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        ] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                logger_sess,
                &mut mem,
                &req,
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
        }

        let guard = state.lock().unwrap();
        assert_eq!(guard.total_packets, 4);
        assert_eq!(guard.short_packets, 2);
        assert_eq!(guard.recent_messages.len(), 2);
        assert_eq!(guard.recent_messages[0], "hello from buffer A");
        assert_eq!(guard.recent_messages[1], "hello from buffer X");
    }

    #[test]
    fn lm_state_bounds_ring_and_message_length_and_handles_multi_byte_leb128() {
        let mut st = LmState::new();
        let long_text = "x".repeat(LM_MAX_MESSAGE_BYTES + 40);
        let long_pkt = build_log_packet(long_text.as_bytes());
        let extracted = extract_text_log(&long_pkt).unwrap();
        assert_eq!(extracted.len(), LM_MAX_MESSAGE_BYTES);

        for i in 0..(LM_MAX_STORED_ENTRIES + 5) {
            let pkt = build_log_packet(format!("msg-{i}").as_bytes());
            st.record_packet(Some(&pkt));
        }
        assert_eq!(st.recent_messages.len(), LM_MAX_STORED_ENTRIES);
        assert_eq!(st.recent_messages.front().unwrap(), "msg-5");
        assert_eq!(
            st.recent_messages.back().unwrap(),
            &format!("msg-{}", LM_MAX_STORED_ENTRIES + 4)
        );
        // Header-only packet (exact 0x18 bytes) is not counted as short and produces no text.
        let hdr_only = vec![0_u8; LM_PACKET_HEADER_SIZE];
        st.record_packet(Some(&hdr_only));
        assert_eq!(st.short_packets, 0);
        assert_eq!(extract_text_log(&hdr_only), None);
    }
}
