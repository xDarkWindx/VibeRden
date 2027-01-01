//! Bounded pure-Rust JSON-RPC wire codec and generated schema for `viberden-control` (§11.1).
//!
//! Pure Layer 1 (`#![forbid(unsafe_code)]`, zero external dependencies):
//! - Single source of truth for canonical wire methods ([`WIRE_METHODS`]) and generated JSON
//!   schema ([`schema_json`]).
//! - Enforces [`ControlLimits::max_line_bytes`] before parsing, bounds JSON nesting depth
//!   ([`MAX_JSON_DEPTH`]), and rejects malformed JSON or trailing tokens with
//!   [`ControlError::InvalidRequest`].
//! - Emits single-line RFC 8259 JSON responses with proper string escaping and zero embedded
//!   newlines or carriage returns.

use std::fmt::Write as _;

use viberden_types::{ByteLen, GpuVAddr, GuestVAddr};

use crate::input::{ButtonMask, InputCommand, InputDuration, StickAxis, StickState};
use crate::protocol::{ControlError, ControlLimits, ReadMemSpace, ShaderDumpTarget};

/// Maximum JSON container nesting depth accepted by [`decode_request_line`].
pub const MAX_JSON_DEPTH: usize = 16;

/// Default line count for `log_tail` when `lines` is omitted.
const DEFAULT_LOG_TAIL_LINES: usize = 100;

/// Metadata describing one canonical JSON-RPC control method (§11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireMethodSpec {
    /// Canonical JSON-RPC method name (`snake_case`).
    pub name: &'static str,
    /// Concise human-readable description exported in [`schema_json`].
    pub summary: &'static str,
    /// `true` if the method requires an active running session.
    pub requires_running: bool,
    /// `true` if the method can mutate guest or session execution state.
    pub mutates_guest: bool,
}

/// Canonical control-plane wire methods (single source of truth for [`schema_json`]).
pub static WIRE_METHODS: &[WireMethodSpec] = &[
    WireMethodSpec {
        name: "status",
        summary: "Return compact session status and guest health counters",
        requires_running: false,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "screenshot",
        summary: "Capture the current presented frame as PNG",
        requires_running: true,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "input",
        summary: "Inject a single bounded button/stick hold with explicit frames or ms unit",
        requires_running: true,
        mutates_guest: true,
    },
    WireMethodSpec {
        name: "input_sequence",
        summary: "Inject an ordered sequence of bounded input commands",
        requires_running: true,
        mutates_guest: true,
    },
    WireMethodSpec {
        name: "log_tail",
        summary: "Return recent bounded session log lines",
        requires_running: false,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "gaps",
        summary: "Return deduplicated missing service/SVC/shader gap report",
        requires_running: false,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "read_mem",
        summary: "Read bounded guest CPU or GPU virtual memory when enabled",
        requires_running: true,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "dump_shader",
        summary: "Dump a shader package by 64-bit hash or GPU VA",
        requires_running: true,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "capture_rdc",
        summary: "Capture the next guest frame with RenderDoc; progress is in `status`",
        requires_running: true,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "save_state",
        summary: "Write the running session into the file `path`, and what was there into `backup` if that is given; answers when it is complete",
        requires_running: true,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "reject_shaders",
        summary: "Live-reject or restore listed 64-bit shader hashes",
        requires_running: true,
        mutates_guest: true,
    },
    WireMethodSpec {
        name: "effective_policies",
        summary: "Return the formatted effective policy block",
        requires_running: false,
        mutates_guest: false,
    },
    WireMethodSpec {
        name: "pause",
        summary: "Pause guest execution at the next safe boundary",
        requires_running: false,
        mutates_guest: true,
    },
    WireMethodSpec {
        name: "resume",
        summary: "Resume paused guest execution",
        requires_running: false,
        mutates_guest: true,
    },
    WireMethodSpec {
        name: "reset",
        summary: "Stop and reload the current session cleanly",
        requires_running: false,
        mutates_guest: true,
    },
    WireMethodSpec {
        name: "quit",
        summary: "Request orderly session shutdown and exit",
        requires_running: false,
        mutates_guest: true,
    },
    WireMethodSpec {
        name: "schema",
        summary: "Return the generated JSON schema of supported control methods",
        requires_running: false,
        mutates_guest: false,
    },
];

/// Decoded JSON-RPC command payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireCommand {
    /// Query compact status and guest health counters.
    Status,
    /// Capture current presented frame.
    Screenshot,
    /// Inject a single validated input command.
    Input(InputCommand),
    /// Inject an ordered non-empty sequence of validated input commands.
    InputSequence(Vec<InputCommand>),
    /// Query the most recent `lines` log entries.
    LogTail {
        /// Number of lines requested (`1..=ControlLimits::max_log_tail_lines`).
        lines: usize,
    },
    /// Query deduplicated gap report.
    Gaps,
    /// Read guest CPU or GPU virtual memory.
    ReadMem {
        /// Address space and starting virtual address.
        space: ReadMemSpace,
        /// Byte length (`1..=ControlLimits::max_read_mem_bytes`).
        len: ByteLen,
    },
    /// Dump a shader package by hash or GPU VA.
    DumpShader(ShaderDumpTarget),
    /// Capture the next guest frame with `RenderDoc`.
    CaptureRdc,
    /// Write the running session into a file.
    SaveState {
        /// Where the file goes, on the machine that runs the session.
        path: String,
        /// Where the file goes that is at `path` until then, if it is to be kept.
        backup: Option<String>,
    },
    /// Reject or restore listed 64-bit shader hashes.
    RejectShaders {
        /// Non-empty list of 64-bit shader hashes.
        hashes: Vec<u64>,
        /// `true` to reject; `false` to restore.
        reject: bool,
    },
    /// Query formatted `[Policy] effective:` block.
    EffectivePolicies,
    /// Pause guest execution.
    Pause,
    /// Resume guest execution.
    Resume,
    /// Reset the current session.
    Reset,
    /// Request orderly quit.
    Quit,
    /// Return the generated schema JSON.
    Schema,
}

/// Decoded JSON-RPC request envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireRequest {
    /// Optional client correlation ID.
    pub id: Option<u64>,
    /// Validated command payload.
    pub command: WireCommand,
}

/// Encodable JSON-RPC response envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireResponse {
    /// Successful response carrying a pre-serialized JSON result value.
    Ok {
        /// Correlation ID echoed from the request.
        id: Option<u64>,
        /// JSON value placed under `"result"`.
        result_json: String,
    },
    /// Structured error response.
    Err {
        /// Correlation ID echoed from the request (if known).
        id: Option<u64>,
        /// Stable machine-readable `snake_case` error code.
        code: &'static str,
        /// Human-readable diagnostic message.
        message: String,
    },
}

impl WireResponse {
    /// Converts a [`ControlError`] into a structured [`WireResponse::Err`].
    #[must_use]
    pub fn from_control_error(id: Option<u64>, err: &ControlError) -> Self {
        let code = match err {
            ControlError::LineTooLong { .. } => "line_too_long",
            ControlError::RequestTooLarge { .. } => "request_too_large",
            ControlError::TooManyClients { .. } => "too_many_clients",
            ControlError::NoActiveClient => "no_active_client",
            ControlError::QueueFull { .. } => "queue_full",
            ControlError::InvalidRequest(_) => "invalid_request",
            ControlError::UnknownCommand(_) => "unknown_command",
            ControlError::MemoryInspectionDisabled => "memory_inspection_disabled",
            ControlError::ReadMemTooLarge { .. } => "read_mem_too_large",
            ControlError::SessionMismatch { .. } => "session_mismatch",
            ControlError::InvalidSessionState { .. } => "invalid_session_state",
            ControlError::PolicyRejected(_) => "policy_rejected",
            ControlError::ProfileError(_) => "profile_error",
            ControlError::NotImplemented(_) => "not_implemented",
        };
        Self::Err {
            id,
            code,
            message: err.to_string(),
        }
    }
}

/// Generates the single-line JSON schema directly from [`WIRE_METHODS`].
#[must_use]
pub fn schema_json() -> String {
    let mut out = String::from("{\"protocol\":\"viberden-control-jsonrpc-v1\",\"methods\":[");
    for (idx, spec) in WIRE_METHODS.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_string(&mut out, spec.name);
        out.push_str(",\"summary\":");
        push_json_string(&mut out, spec.summary);
        out.push_str(",\"requires_running\":");
        out.push_str(if spec.requires_running {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"mutates_guest\":");
        out.push_str(if spec.mutates_guest { "true" } else { "false" });
        out.push('}');
    }
    out.push_str("]}");
    out
}

/// Encodes a [`WireResponse`] as a single-line RFC 8259 JSON string with no raw `\n` or `\r`.
#[must_use]
pub fn encode_response_line(resp: &WireResponse) -> String {
    let mut out = String::from("{\"id\":");
    match resp {
        WireResponse::Ok { id, result_json } => {
            push_optional_id(&mut out, *id);
            out.push_str(",\"ok\":true,\"result\":");
            for ch in result_json.chars() {
                if ch == '\n' || ch == '\r' {
                    out.push(' ');
                } else {
                    out.push(ch);
                }
            }
            out.push('}');
        }
        WireResponse::Err { id, code, message } => {
            push_optional_id(&mut out, *id);
            out.push_str(",\"ok\":false,\"error\":{\"code\":");
            push_json_string(&mut out, code);
            out.push_str(",\"message\":");
            push_json_string(&mut out, message);
            out.push_str("}}");
        }
    }
    out
}

/// The line that asks for a save state in `path`. The one that is there becomes `backup`.
#[must_use]
pub fn save_state_request_line(id: u64, path: &str, backup: Option<&str>) -> String {
    let mut out = format!("{{\"id\":{id},\"method\":\"save_state\",\"params\":{{\"path\":");
    push_json_string(&mut out, path);
    if let Some(backup) = backup {
        out.push_str(",\"backup\":");
        push_json_string(&mut out, backup);
    }
    out.push_str("}}");
    out
}

/// Whether the answer in `line` says that it was done, or the message that says why not.
pub fn decode_response_line(line: &str) -> Result<Result<(), String>, ControlError> {
    let invalid = || ControlError::InvalidRequest(String::from("not an answer"));
    let JsonValue::Object(fields) = JsonParser::new(line).parse_value(0)? else {
        return Err(invalid());
    };
    if let Some(JsonValue::Bool(true)) = find_field(&fields, "ok") {
        return Ok(Ok(()));
    }
    let Some(JsonValue::Object(error)) = find_field(&fields, "error") else {
        return Err(invalid());
    };
    match find_field(error, "message") {
        Some(JsonValue::Str(message)) => Ok(Err(message.clone())),
        _ => Err(invalid()),
    }
}

/// Decodes and validates a single JSON-RPC request line under `limits`.
///
/// Enforces `line.len() > limits.max_line_bytes` before parsing.
pub fn decode_request_line(line: &str, limits: ControlLimits) -> Result<WireRequest, ControlError> {
    if line.len() > limits.max_line_bytes {
        return Err(ControlError::LineTooLong {
            actual: line.len(),
            limit: limits.max_line_bytes,
        });
    }

    let mut parser = JsonParser::new(line);
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(invalid("trailing characters after JSON request"));
    }

    let JsonValue::Object(entries) = root else {
        return Err(invalid("request root must be a JSON object"));
    };

    let id = match find_field(&entries, "id") {
        None | Some(JsonValue::Null) => None,
        Some(val) => Some(as_u64(val, "id")?),
    };

    let method = match find_field(&entries, "method") {
        Some(JsonValue::Str(s)) if !s.is_empty() => s.as_str(),
        _ => return Err(invalid("request requires non-empty string `method`")),
    };

    let empty_params: Vec<(String, JsonValue)> = Vec::new();
    let params = match find_field(&entries, "params") {
        None | Some(JsonValue::Null) => empty_params.as_slice(),
        Some(JsonValue::Object(map)) => map.as_slice(),
        Some(_) => return Err(invalid("`params` must be a JSON object or null")),
    };

    let command = decode_command(method, params, limits)?;
    Ok(WireRequest { id, command })
}

fn decode_command(
    method: &str,
    params: &[(String, JsonValue)],
    limits: ControlLimits,
) -> Result<WireCommand, ControlError> {
    match method {
        "status" => Ok(WireCommand::Status),
        "screenshot" => Ok(WireCommand::Screenshot),
        "input" => Ok(WireCommand::Input(parse_input_command(params)?)),
        "input_sequence" => {
            let Some(JsonValue::Array(items)) = find_field(params, "steps") else {
                return Err(invalid("`input_sequence` requires array `steps`"));
            };
            if items.is_empty() {
                return Err(invalid("`input_sequence` `steps` must not be empty"));
            }
            let mut steps = Vec::with_capacity(items.len());
            for item in items {
                let JsonValue::Object(step_obj) = item else {
                    return Err(invalid("each `input_sequence` step must be a JSON object"));
                };
                steps.push(parse_input_command(step_obj)?);
            }
            Ok(WireCommand::InputSequence(steps))
        }
        "log_tail" => {
            let requested = match find_field(params, "lines") {
                None | Some(JsonValue::Null) => {
                    DEFAULT_LOG_TAIL_LINES.min(limits.max_log_tail_lines)
                }
                Some(val) => {
                    let raw = as_u64(val, "lines")?;
                    usize::try_from(raw)
                        .map_err(|_| invalid("`log_tail` `lines` exceeds platform range"))?
                }
            };
            if requested == 0 || requested > limits.max_log_tail_lines {
                return Err(ControlError::InvalidRequest(format!(
                    "log_tail lines {requested} out of range (1..={})",
                    limits.max_log_tail_lines
                )));
            }
            Ok(WireCommand::LogTail { lines: requested })
        }
        "gaps" => Ok(WireCommand::Gaps),
        "read_mem" => decode_read_mem(params, limits),
        "dump_shader" => decode_dump_shader(params),
        "reject_shaders" => decode_reject_shaders(params),
        "effective_policies" => Ok(WireCommand::EffectivePolicies),
        "pause" => Ok(WireCommand::Pause),
        "resume" => Ok(WireCommand::Resume),
        "reset" => Ok(WireCommand::Reset),
        "capture_rdc" => Ok(WireCommand::CaptureRdc),
        "save_state" => {
            let backup = match find_field(params, "backup") {
                None => None,
                Some(JsonValue::Str(backup)) if !backup.is_empty() => Some(backup.clone()),
                Some(_) => return Err(invalid("`save_state` takes text as `backup`")),
            };
            match find_field(params, "path") {
                Some(JsonValue::Str(path)) if !path.is_empty() => Ok(WireCommand::SaveState {
                    path: path.clone(),
                    backup,
                }),
                _ => Err(invalid("`save_state` requires text `path`")),
            }
        }
        "quit" => Ok(WireCommand::Quit),
        "schema" => Ok(WireCommand::Schema),
        other => Err(ControlError::UnknownCommand(String::from(other))),
    }
}

fn decode_read_mem(
    params: &[(String, JsonValue)],
    limits: ControlLimits,
) -> Result<WireCommand, ControlError> {
    let space_str = match find_field(params, "space") {
        Some(JsonValue::Str(s)) => s.as_str(),
        _ => {
            return Err(invalid(
                "`read_mem` requires string `space` (`cpu` or `gpu`)",
            ));
        }
    };
    let addr_val =
        find_field(params, "addr").ok_or_else(|| invalid("`read_mem` requires `addr`"))?;
    let addr = parse_u64_or_hex(addr_val, "addr")?;

    let len_val = find_field(params, "len").ok_or_else(|| invalid("`read_mem` requires `len`"))?;
    let raw_len = as_u64(len_val, "len")?;
    if raw_len == 0 {
        return Err(invalid("`read_mem` `len` must be non-zero"));
    }
    if raw_len > limits.max_read_mem_bytes {
        return Err(ControlError::ReadMemTooLarge {
            requested: raw_len,
            limit: limits.max_read_mem_bytes,
        });
    }
    let len = ByteLen::new(raw_len);
    let space = match space_str {
        "cpu" => {
            let va = GuestVAddr::new(addr);
            if va.checked_add(len).is_none() {
                return Err(invalid("`read_mem` CPU address range overflows u64"));
            }
            ReadMemSpace::GuestVirtual(va)
        }
        "gpu" => {
            let va = GpuVAddr::new(addr);
            if va.checked_add(len).is_none() {
                return Err(invalid("`read_mem` GPU address range overflows u64"));
            }
            ReadMemSpace::GpuVirtual(va)
        }
        _ => return Err(invalid("`read_mem` `space` must be `cpu` or `gpu`")),
    };
    Ok(WireCommand::ReadMem { space, len })
}

fn decode_dump_shader(params: &[(String, JsonValue)]) -> Result<WireCommand, ControlError> {
    let hash_field = find_field(params, "hash");
    let gpu_va_field = find_field(params, "gpu_va");
    match (hash_field, gpu_va_field) {
        (Some(val), None) => Ok(WireCommand::DumpShader(ShaderDumpTarget::Hash(
            parse_u64_or_hex(val, "hash")?,
        ))),
        (None, Some(val)) => Ok(WireCommand::DumpShader(ShaderDumpTarget::GpuVa(
            GpuVAddr::new(parse_u64_or_hex(val, "gpu_va")?),
        ))),
        _ => Err(invalid(
            "`dump_shader` requires exactly one of `hash` or `gpu_va`",
        )),
    }
}

fn decode_reject_shaders(params: &[(String, JsonValue)]) -> Result<WireCommand, ControlError> {
    let Some(JsonValue::Array(items)) = find_field(params, "hashes") else {
        return Err(invalid("`reject_shaders` requires array `hashes`"));
    };
    if items.is_empty() {
        return Err(invalid("`reject_shaders` `hashes` must not be empty"));
    }
    let mut hashes = Vec::with_capacity(items.len());
    for item in items {
        hashes.push(parse_u64_or_hex(item, "hashes[]")?);
    }
    let reject = match find_field(params, "reject") {
        None | Some(JsonValue::Null) => true,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => return Err(invalid("`reject_shaders` `reject` must be a boolean")),
    };
    Ok(WireCommand::RejectShaders { hashes, reject })
}

fn parse_input_command(params: &[(String, JsonValue)]) -> Result<InputCommand, ControlError> {
    let player = match find_field(params, "player") {
        None | Some(JsonValue::Null) => 0_u8,
        Some(val) => {
            let raw = as_u64(val, "player")?;
            u8::try_from(raw).map_err(|_| invalid("`player` out of range"))?
        }
    };

    let mut buttons = ButtonMask::NONE;
    if let Some(val) = find_field(params, "buttons") {
        let JsonValue::Array(list) = val else {
            return Err(invalid("`buttons` must be an array of button names"));
        };
        for item in list {
            let JsonValue::Str(name) = item else {
                return Err(invalid("each button entry must be a string"));
            };
            let Some(mask) = ButtonMask::from_name(name) else {
                return Err(ControlError::InvalidRequest(format!(
                    "unknown button name `{name}`"
                )));
            };
            buttons = buttons.union(mask);
        }
    }

    let left_stick = parse_optional_stick(find_field(params, "left_stick"), "left_stick")?;
    let right_stick = parse_optional_stick(find_field(params, "right_stick"), "right_stick")?;

    let frames_field = find_field(params, "frames");
    let ms_field = find_field(params, "ms");
    let hold = match (frames_field, ms_field) {
        (Some(val), None) => {
            let raw = as_u64(val, "frames")?;
            let count = u32::try_from(raw).map_err(|_| invalid("`frames` out of u32 range"))?;
            InputDuration::Frames(count)
        }
        (None, Some(val)) => {
            let raw = as_u64(val, "ms")?;
            let count = u32::try_from(raw).map_err(|_| invalid("`ms` out of u32 range"))?;
            InputDuration::Milliseconds(count)
        }
        _ => {
            return Err(invalid(
                "input requires exactly one explicit duration unit: `frames` or `ms`",
            ));
        }
    };

    let cmd = InputCommand {
        player,
        buttons,
        left_stick,
        right_stick,
        hold,
    };
    cmd.validate()
        .map_err(|err| ControlError::InvalidRequest(err.to_string()))?;
    Ok(cmd)
}

fn parse_optional_stick(
    field: Option<&JsonValue>,
    name: &str,
) -> Result<Option<StickState>, ControlError> {
    let Some(val) = field else {
        return Ok(None);
    };
    if matches!(val, JsonValue::Null) {
        return Ok(None);
    }
    let JsonValue::Object(obj) = val else {
        return Err(ControlError::InvalidRequest(format!(
            "`{name}` must be an object with integer `x` and `y`"
        )));
    };
    let x_val = find_field(obj, "x")
        .ok_or_else(|| ControlError::InvalidRequest(format!("`{name}` missing `x`")))?;
    let y_val = find_field(obj, "y")
        .ok_or_else(|| ControlError::InvalidRequest(format!("`{name}` missing `y`")))?;
    let x_raw = as_i16(x_val, "x")?;
    let y_raw = as_i16(y_val, "y")?;
    let x = StickAxis::new(x_raw).ok_or_else(|| {
        ControlError::InvalidRequest(format!("`{name}.x` {x_raw} out of range (-1000..=1000)"))
    })?;
    let y = StickAxis::new(y_raw).ok_or_else(|| {
        ControlError::InvalidRequest(format!("`{name}.y` {y_raw} out of range (-1000..=1000)"))
    })?;
    Ok(Some(StickState { x, y }))
}

fn find_field<'a>(entries: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn as_u64(val: &JsonValue, field: &str) -> Result<u64, ControlError> {
    match val {
        JsonValue::Uint(v) => Ok(*v),
        _ => Err(ControlError::InvalidRequest(format!(
            "`{field}` must be a non-negative integer"
        ))),
    }
}

fn as_i16(val: &JsonValue, field: &str) -> Result<i16, ControlError> {
    match val {
        JsonValue::Uint(v) => i16::try_from(*v)
            .map_err(|_| ControlError::InvalidRequest(format!("`{field}` out of i16 range"))),
        JsonValue::Int(v) => i16::try_from(*v)
            .map_err(|_| ControlError::InvalidRequest(format!("`{field}` out of i16 range"))),
        _ => Err(ControlError::InvalidRequest(format!(
            "`{field}` must be an integer"
        ))),
    }
}

fn parse_u64_or_hex(val: &JsonValue, field: &str) -> Result<u64, ControlError> {
    match val {
        JsonValue::Uint(_) | JsonValue::Int(_) => as_u64(val, field),
        JsonValue::Str(s) => {
            let hex = s
                .strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .ok_or_else(|| {
                    ControlError::InvalidRequest(format!(
                        "`{field}` string must be `0x`-prefixed hexadecimal"
                    ))
                })?;
            if hex.is_empty() {
                return Err(ControlError::InvalidRequest(format!(
                    "`{field}` hexadecimal string must not be empty"
                )));
            }
            u64::from_str_radix(hex, 16).map_err(|_| {
                ControlError::InvalidRequest(format!("`{field}` is not valid 64-bit hexadecimal"))
            })
        }
        _ => Err(ControlError::InvalidRequest(format!(
            "`{field}` must be an integer or `0x`-prefixed hex string"
        ))),
    }
}

fn invalid(msg: &str) -> ControlError {
    ControlError::InvalidRequest(String::from(msg))
}

fn push_optional_id(out: &mut String, id: Option<u64>) {
    match id {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.bytes.get(self.pos).copied()?;
        self.pos = self.pos.saturating_add(1);
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos = self.pos.saturating_add(1);
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, ControlError> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(invalid("unexpected end of JSON input"));
        };
        match b {
            b'{' => self.parse_object(depth),
            b'[' => self.parse_array(depth),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => self
                .consume_literal(b"true")
                .map(|()| JsonValue::Bool(true)),
            b'f' => self
                .consume_literal(b"false")
                .map(|()| JsonValue::Bool(false)),
            b'n' => self.consume_literal(b"null").map(|()| JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(invalid("unexpected token in JSON input")),
        }
    }

    fn consume_literal(&mut self, expected: &[u8]) -> Result<(), ControlError> {
        for &exp in expected {
            if self.bump() != Some(exp) {
                return Err(invalid("invalid JSON literal"));
            }
        }
        Ok(())
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, ControlError> {
        let next_depth = depth
            .checked_add(1)
            .filter(|&d| d <= MAX_JSON_DEPTH)
            .ok_or_else(|| invalid("JSON nesting depth exceeds limit"))?;
        let _ = self.bump();
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            let _ = self.bump();
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(invalid("JSON object key must be a string"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(invalid("expected `:` after JSON object key"));
            }
            let value = self.parse_value(next_depth)?;
            entries.push((key, value));
            self.skip_ws();
            match self.bump() {
                Some(b',') => {}
                Some(b'}') => return Ok(JsonValue::Object(entries)),
                _ => return Err(invalid("expected `,` or `}` in JSON object")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, ControlError> {
        let next_depth = depth
            .checked_add(1)
            .filter(|&d| d <= MAX_JSON_DEPTH)
            .ok_or_else(|| invalid("JSON nesting depth exceeds limit"))?;
        let _ = self.bump();
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            let _ = self.bump();
            return Ok(JsonValue::Array(items));
        }
        loop {
            let value = self.parse_value(next_depth)?;
            items.push(value);
            self.skip_ws();
            match self.bump() {
                Some(b',') => {}
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => return Err(invalid("expected `,` or `]` in JSON array")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, ControlError> {
        let _ = self.bump();
        let mut raw_utf8 = Vec::new();
        let mut out = String::new();
        loop {
            let Some(b) = self.bump() else {
                return Err(invalid("unterminated JSON string"));
            };
            if b == b'"' {
                flush_utf8(&mut raw_utf8, &mut out)?;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(invalid("unescaped control character in JSON string"));
            }
            if b == b'\\' {
                flush_utf8(&mut raw_utf8, &mut out)?;
                let Some(esc) = self.bump() else {
                    return Err(invalid("unterminated JSON string escape"));
                };
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                            invalid("unsupported surrogate escape in JSON string")
                        })?;
                        out.push(ch);
                    }
                    _ => return Err(invalid("invalid escape sequence in JSON string")),
                }
            } else {
                raw_utf8.push(b);
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ControlError> {
        let mut buf = [0_u8; 4];
        for slot in &mut buf {
            let Some(b) = self.bump() else {
                return Err(invalid("incomplete \\uXXXX escape"));
            };
            if !b.is_ascii_hexdigit() {
                return Err(invalid("invalid hex digit in \\uXXXX escape"));
            }
            *slot = b;
        }
        let hex = std::str::from_utf8(&buf)
            .map_err(|_| invalid("invalid hex digit in \\uXXXX escape"))?;
        u16::from_str_radix(hex, 16).map_err(|_| invalid("invalid hex digit in \\uXXXX escape"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, ControlError> {
        let negative = if self.peek() == Some(b'-') {
            let _ = self.bump();
            true
        } else {
            false
        };

        let mut digits = String::new();
        if negative {
            digits.push('-');
        }
        let mut digit_count: usize = 0;
        let first = self
            .bump()
            .filter(u8::is_ascii_digit)
            .ok_or_else(|| invalid("invalid JSON number"))?;
        digits.push(char::from(first));
        digit_count = digit_count.saturating_add(1);

        if first == b'0' && self.peek().is_some_and(|b| b.is_ascii_digit()) {
            return Err(invalid("leading zeros are not allowed in JSON numbers"));
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                let _ = self.bump();
                digits.push(char::from(b));
                digit_count = digit_count.saturating_add(1);
            } else if matches!(b, b'.' | b'e' | b'E') {
                return Err(invalid(
                    "floating-point numbers are not supported in control wire protocol",
                ));
            } else {
                break;
            }
        }
        if digit_count == 0 {
            return Err(invalid("invalid JSON number"));
        }

        if negative {
            digits
                .parse::<i64>()
                .map(JsonValue::Int)
                .map_err(|_| invalid("signed integer overflow in JSON number"))
        } else {
            digits
                .parse::<u64>()
                .map(JsonValue::Uint)
                .map_err(|_| invalid("unsigned integer overflow in JSON number"))
        }
    }
}

fn flush_utf8(buf: &mut Vec<u8>, out: &mut String) -> Result<(), ControlError> {
    if buf.is_empty() {
        return Ok(());
    }
    let s = std::str::from_utf8(buf).map_err(|_| invalid("invalid UTF-8 in JSON string"))?;
    out.push_str(s);
    buf.clear();
    Ok(())
}

#[cfg(test)]
mod tests {
    use viberden_types::{ByteLen, GpuVAddr, GuestVAddr};

    use super::{
        MAX_JSON_DEPTH, WIRE_METHODS, WireCommand, WireRequest, WireResponse, decode_request_line,
        decode_response_line, encode_response_line, save_state_request_line, schema_json,
    };
    use crate::input::{ButtonMask, InputCommand, InputDuration, StickAxis, StickState};
    use crate::protocol::{ControlError, ControlLimits, ReadMemSpace, ShaderDumpTarget};

    #[test]
    fn schema_json_is_generated_from_wire_methods_and_single_line() {
        let schema = schema_json();
        assert!(!schema.contains('\n'));
        assert!(!schema.contains('\r'));
        assert!(schema.starts_with("{\"protocol\":\"viberden-control-jsonrpc-v1\",\"methods\":[{"));
        assert!(schema.ends_with("}]}"));
        assert!(!schema.contains("[,"));
        assert!(!schema.contains("}{"));
        assert_eq!(schema.matches("},{").count(), WIRE_METHODS.len() - 1);
        assert_eq!(WIRE_METHODS.len(), 17);
        for expected in [
            "status",
            "screenshot",
            "input",
            "input_sequence",
            "log_tail",
            "gaps",
            "read_mem",
            "dump_shader",
            "capture_rdc",
            "save_state",
            "reject_shaders",
            "effective_policies",
            "pause",
            "resume",
            "reset",
            "quit",
            "schema",
        ] {
            assert!(
                WIRE_METHODS.iter().any(|m| m.name == expected),
                "missing method {expected}"
            );
            assert!(schema.contains(&format!("\"name\":\"{expected}\"")));
        }
        assert!(schema.contains("\"requires_running\":true"));
        assert!(schema.contains("\"requires_running\":false"));
        assert!(schema.contains("\"mutates_guest\":true"));
        assert!(schema.contains("\"mutates_guest\":false"));
    }

    #[test]
    fn decode_enforces_line_length_before_parsing() {
        let limits = ControlLimits {
            max_line_bytes: 16,
            ..ControlLimits::DEFAULT
        };
        let long_invalid = "{".repeat(17);
        assert_eq!(
            decode_request_line(&long_invalid, limits),
            Err(ControlError::LineTooLong {
                actual: 17,
                limit: 16,
            })
        );
        // Exact boundary (16 bytes) proceeds to JSON parsing.
        let exact = "{\"method\":\"gap\"}";
        assert_eq!(exact.len(), 16);
        assert_eq!(
            decode_request_line(exact, limits),
            Err(ControlError::UnknownCommand(String::from("gap")))
        );
    }

    #[test]
    fn decode_handles_all_simple_methods_and_optional_ids() {
        let limits = ControlLimits::DEFAULT;
        let cases = [
            (
                "{\"id\":1,\"method\":\"status\"}",
                Some(1),
                WireCommand::Status,
            ),
            (
                "  { \"id\" : 9 , \"method\" : \"status\" , \"params\" : { } } \t ",
                Some(9),
                WireCommand::Status,
            ),
            (
                "{\"id\":null,\"method\":\"screenshot\",\"params\":null}",
                None,
                WireCommand::Screenshot,
            ),
            ("{\"method\":\"gaps\"}", None, WireCommand::Gaps),
            (
                "{\"id\":42,\"method\":\"effective_policies\",\"params\":{}}",
                Some(42),
                WireCommand::EffectivePolicies,
            ),
            (
                "{\"id\":3,\"method\":\"pause\"}",
                Some(3),
                WireCommand::Pause,
            ),
            (
                "{\"id\":4,\"method\":\"resume\"}",
                Some(4),
                WireCommand::Resume,
            ),
            (
                "{\"id\":5,\"method\":\"reset\"}",
                Some(5),
                WireCommand::Reset,
            ),
            ("{\"id\":6,\"method\":\"quit\"}", Some(6), WireCommand::Quit),
            (
                "{\"id\":7,\"method\":\"capture_rdc\"}",
                Some(7),
                WireCommand::CaptureRdc,
            ),
            (
                "{\"id\":7,\"method\":\"schema\"}",
                Some(7),
                WireCommand::Schema,
            ),
        ];
        for (line, expected_id, expected_cmd) in cases {
            assert_eq!(
                decode_request_line(line, limits),
                Ok(WireRequest {
                    id: expected_id,
                    command: expected_cmd,
                })
            );
        }
    }

    #[test]
    fn decode_read_mem_validates_space_hex_and_caps() {
        let limits = ControlLimits {
            max_read_mem_bytes: 64,
            ..ControlLimits::DEFAULT
        };
        assert_eq!(
            decode_request_line(
                "{\"id\":10,\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":\"0x1000\",\"len\":64}}",
                limits,
            ),
            Ok(WireRequest {
                id: Some(10),
                command: WireCommand::ReadMem {
                    space: ReadMemSpace::GuestVirtual(GuestVAddr::new(0x1000)),
                    len: ByteLen::new(64),
                },
            })
        );
        assert_eq!(
            decode_request_line(
                "{\"id\":11,\"method\":\"read_mem\",\"params\":{\"space\":\"gpu\",\"addr\":8192,\"len\":16}}",
                limits,
            ),
            Ok(WireRequest {
                id: Some(11),
                command: WireCommand::ReadMem {
                    space: ReadMemSpace::GpuVirtual(GpuVAddr::new(8192)),
                    len: ByteLen::new(16),
                },
            })
        );
        assert_eq!(
            decode_request_line(
                "{\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":\"0X20\",\"len\":65}}",
                limits,
            ),
            Err(ControlError::ReadMemTooLarge {
                requested: 65,
                limit: 64,
            })
        );
        assert!(matches!(
            decode_request_line(
                "{\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":0,\"len\":0}}",
                limits,
            ),
            Err(ControlError::InvalidRequest(_))
        ));
        assert!(matches!(
            decode_request_line(
                "{\"method\":\"read_mem\",\"params\":{\"space\":\"dram\",\"addr\":0,\"len\":4}}",
                limits,
            ),
            Err(ControlError::InvalidRequest(_))
        ));
        assert!(matches!(
            decode_request_line(
                "{\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":\"0xffffffffffffffff\",\"len\":1}}",
                limits,
            ),
            Err(ControlError::InvalidRequest(_))
        ));
        assert!(matches!(
            decode_request_line(
                "{\"method\":\"read_mem\",\"params\":{\"space\":\"gpu\",\"addr\":\"0xffffffffffffffff\",\"len\":1}}",
                limits,
            ),
            Err(ControlError::InvalidRequest(_))
        ));
    }

    #[test]
    fn decode_input_and_input_sequence_require_explicit_unit_and_valid_bounds() {
        let limits = ControlLimits::DEFAULT;
        let single = decode_request_line(
            "{\"id\":2,\"method\":\"input\",\"params\":{\"player\":1,\"buttons\":[\"A\",\"Plus\"],\"left_stick\":{\"x\":-1000,\"y\":500},\"right_stick\":{\"x\":0,\"y\":1000},\"frames\":12}}",
            limits,
        );
        assert_eq!(
            single,
            Ok(WireRequest {
                id: Some(2),
                command: WireCommand::Input(InputCommand {
                    player: 1,
                    buttons: ButtonMask::A.union(ButtonMask::PLUS),
                    left_stick: Some(StickState {
                        x: StickAxis::new(-1000).unwrap(),
                        y: StickAxis::new(500).unwrap(),
                    }),
                    right_stick: Some(StickState {
                        x: StickAxis::CENTER,
                        y: StickAxis::new(1000).unwrap(),
                    }),
                    hold: InputDuration::Frames(12),
                }),
            })
        );

        let seq = decode_request_line(
            "{\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"B\"],\"ms\":250,\"left_stick\":null},{\"frames\":5}]}}",
            limits,
        );
        assert_eq!(
            seq,
            Ok(WireRequest {
                id: None,
                command: WireCommand::InputSequence(vec![
                    InputCommand {
                        player: 0,
                        buttons: ButtonMask::B,
                        left_stick: None,
                        right_stick: None,
                        hold: InputDuration::Milliseconds(250),
                    },
                    InputCommand {
                        player: 0,
                        buttons: ButtonMask::NONE,
                        left_stick: None,
                        right_stick: None,
                        hold: InputDuration::Frames(5),
                    },
                ]),
            })
        );

        // Missing duration unit, ambiguous both units, unknown button, out-of-range stick, empty steps.
        for bad in [
            "{\"method\":\"input\",\"params\":{\"buttons\":[\"A\"]}}",
            "{\"method\":\"input\",\"params\":{\"frames\":1,\"ms\":10}}",
            "{\"method\":\"input\",\"params\":{\"buttons\":[\"Nope\"],\"frames\":1}}",
            "{\"method\":\"input\",\"params\":{\"left_stick\":{\"x\":1001,\"y\":0},\"frames\":1}}",
            "{\"method\":\"input\",\"params\":{\"right_stick\":{\"x\":0,\"y\":-1001},\"frames\":1}}",
            "{\"method\":\"input\",\"params\":{\"player\":8,\"frames\":1}}",
            "{\"method\":\"input\",\"params\":{\"frames\":0}}",
            "{\"method\":\"input_sequence\",\"params\":{\"steps\":[]}}",
            "{\"method\":\"input_sequence\",\"params\":{\"steps\":[123]}}",
        ] {
            assert!(
                matches!(
                    decode_request_line(bad, limits),
                    Err(ControlError::InvalidRequest(_))
                ),
                "expected InvalidRequest for {bad}"
            );
        }
    }

    #[test]
    fn decode_log_tail_dump_shader_and_reject_shaders() {
        let limits = ControlLimits {
            max_log_tail_lines: 50,
            ..ControlLimits::DEFAULT
        };
        assert_eq!(
            decode_request_line("{\"method\":\"log_tail\"}", limits),
            Ok(WireRequest {
                id: None,
                command: WireCommand::LogTail { lines: 50 },
            })
        );
        assert_eq!(
            decode_request_line(
                "{\"method\":\"log_tail\",\"params\":{\"lines\":10}}",
                limits
            ),
            Ok(WireRequest {
                id: None,
                command: WireCommand::LogTail { lines: 10 },
            })
        );
        assert!(matches!(
            decode_request_line(
                "{\"method\":\"log_tail\",\"params\":{\"lines\":51}}",
                limits
            ),
            Err(ControlError::InvalidRequest(_))
        ));
        assert!(matches!(
            decode_request_line("{\"method\":\"log_tail\",\"params\":{\"lines\":0}}", limits),
            Err(ControlError::InvalidRequest(_))
        ));

        assert_eq!(
            decode_request_line(
                "{\"method\":\"dump_shader\",\"params\":{\"hash\":\"0xdeadbeef\"}}",
                limits,
            ),
            Ok(WireRequest {
                id: None,
                command: WireCommand::DumpShader(ShaderDumpTarget::Hash(0xdead_beef)),
            })
        );
        assert_eq!(
            decode_request_line(
                "{\"method\":\"dump_shader\",\"params\":{\"gpu_va\":4096}}",
                limits,
            ),
            Ok(WireRequest {
                id: None,
                command: WireCommand::DumpShader(ShaderDumpTarget::GpuVa(GpuVAddr::new(4096))),
            })
        );
        assert!(matches!(
            decode_request_line(
                "{\"method\":\"dump_shader\",\"params\":{\"hash\":1,\"gpu_va\":2}}",
                limits,
            ),
            Err(ControlError::InvalidRequest(_))
        ));

        assert_eq!(
            decode_request_line(
                "{\"method\":\"reject_shaders\",\"params\":{\"hashes\":[\"0x1234\",5678],\"reject\":false}}",
                limits,
            ),
            Ok(WireRequest {
                id: None,
                command: WireCommand::RejectShaders {
                    hashes: vec![0x1234, 5678],
                    reject: false,
                },
            })
        );
        assert_eq!(
            decode_request_line(
                "{\"method\":\"reject_shaders\",\"params\":{\"hashes\":[99],\"reject\":true}}",
                limits,
            ),
            Ok(WireRequest {
                id: None,
                command: WireCommand::RejectShaders {
                    hashes: vec![99],
                    reject: true,
                },
            })
        );
        assert_eq!(
            decode_request_line(
                "{\"method\":\"reject_shaders\",\"params\":{\"hashes\":[99]}}",
                limits,
            ),
            Ok(WireRequest {
                id: None,
                command: WireCommand::RejectShaders {
                    hashes: vec![99],
                    reject: true,
                },
            })
        );
        assert!(matches!(
            decode_request_line(
                "{\"method\":\"reject_shaders\",\"params\":{\"hashes\":[]}}",
                limits,
            ),
            Err(ControlError::InvalidRequest(_))
        ));
    }

    #[test]
    fn decode_rejects_malformed_json_trailing_garbage_and_excessive_depth() {
        let limits = ControlLimits::DEFAULT;
        let too_deep = format!(
            "{{\"method\":\"status\",\"params\":{{\"a\":{}{}}}}}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        for bad in [
            "",
            "[]",
            "{\"method\":\"status\"} trailing",
            "{\"method\":\"status\",}",
            "{\"id\":-1,\"method\":\"status\"}",
            "{\"id\":\"abc\",\"method\":\"status\"}",
            "{\"method\":123}",
            "{\"method\":\"\"}",
            "{\"method\":\"status\",\"params\":[]}",
            "{\"method\":\"status\",\"params\":{\"a\":01}}",
            "{\"method\":\"status\",\"params\":{\"a\":1.5}}",
            "{\"method\":\"status\n\"}",
            "{\"method\":\"\\x\"}",
            "{\"method\":\"\\u12\"}",
            "{\"method\":\"\\uD800\"}",
            too_deep.as_str(),
        ] {
            assert!(
                matches!(
                    decode_request_line(bad, limits),
                    Err(ControlError::InvalidRequest(_))
                ),
                "expected InvalidRequest for {bad}"
            );
        }

        // Valid JSON string escapes (including space 0x20 and lower/upper hex \uXXXX) round-trip.
        assert_eq!(
            decode_request_line(
                "{\"method\":\"a \\\"b\\\\c\\/d\\be\\ff\\ng\\rh\\ti\\u0041\\u006a\\u004F\"}",
                limits,
            ),
            Err(ControlError::UnknownCommand(String::from(
                "a \"b\\c/d\u{0008}e\u{000C}f\ng\rh\tiAjO"
            )))
        );
    }

    #[test]
    fn encode_response_line_escapes_control_chars_and_maps_all_errors() {
        let ok = encode_response_line(&WireResponse::Ok {
            id: Some(7),
            result_json: String::from("{\n\"fps\":60\r\n}"),
        });
        assert_eq!(ok, "{\"id\":7,\"ok\":true,\"result\":{ \"fps\":60  }}");
        assert!(!ok.contains('\n'));
        assert!(!ok.contains('\r'));

        let err = encode_response_line(&WireResponse::Err {
            id: None,
            code: "invalid_request",
            message: String::from("bad \"quote\" \\ \u{0008}\u{000C}\n\r\t\u{0001}"),
        });
        assert_eq!(
            err,
            "{\"id\":null,\"ok\":false,\"error\":{\"code\":\"invalid_request\",\"message\":\"bad \\\"quote\\\" \\\\ \\b\\f\\n\\r\\t\\u0001\"}}"
        );
        assert!(!err.contains('\n'));
        assert!(!err.contains('\r'));

        let error_codes: &[(ControlError, &str)] = &[
            (
                ControlError::LineTooLong {
                    actual: 10,
                    limit: 5,
                },
                "line_too_long",
            ),
            (
                ControlError::RequestTooLarge {
                    estimated_bytes: 10,
                    limit: 5,
                },
                "request_too_large",
            ),
            (
                ControlError::TooManyClients { limit: 4 },
                "too_many_clients",
            ),
            (ControlError::NoActiveClient, "no_active_client"),
            (ControlError::QueueFull { limit: 64 }, "queue_full"),
            (
                ControlError::InvalidRequest(String::from("x")),
                "invalid_request",
            ),
            (
                ControlError::UnknownCommand(String::from("y")),
                "unknown_command",
            ),
            (
                ControlError::MemoryInspectionDisabled,
                "memory_inspection_disabled",
            ),
            (
                ControlError::ReadMemTooLarge {
                    requested: 10,
                    limit: 5,
                },
                "read_mem_too_large",
            ),
            (ControlError::NotImplemented("z"), "not_implemented"),
        ];
        for (ce, expected_code) in error_codes {
            let resp = WireResponse::from_control_error(Some(1), ce);
            assert!(
                matches!(resp, WireResponse::Err { id: Some(1), code, .. } if code == *expected_code)
            );
        }
    }

    #[test]
    fn a_save_state_is_asked_for_and_answered() {
        let path = r#"D:\jogos\Zelda "x"\1.vrstate"#;
        for backup in [None, Some(r#"D:\jogos\Zelda "x"\backup.vrstate"#)] {
            let line = save_state_request_line(7, path, backup);
            let request = decode_request_line(&line, ControlLimits::default()).unwrap();
            assert_eq!(request.id, Some(7));
            assert_eq!(
                request.command,
                WireCommand::SaveState {
                    path: path.to_owned(),
                    backup: backup.map(str::to_owned),
                }
            );
        }
        // A backup that is asked for wrongly is not left out without a word.
        for backup in ["1", "\"\"", "null"] {
            let line = format!(
                r#"{{"id":7,"method":"save_state","params":{{"path":"a","backup":{backup}}}}}"#
            );
            assert!(decode_request_line(&line, ControlLimits::default()).is_err());
        }
        let done = encode_response_line(&WireResponse::Ok {
            id: Some(7),
            result_json: String::from("{\"file_bytes\":1}"),
        });
        assert_eq!(decode_response_line(&done), Ok(Ok(())));
        let refused = encode_response_line(&WireResponse::Err {
            id: Some(7),
            code: "save_state_failed",
            message: String::from("a \"video\""),
        });
        let why = Ok(Err(String::from("a \"video\"")));
        assert_eq!(decode_response_line(&refused), why);
        assert!(decode_response_line("{}").is_err());
        assert!(decode_response_line("").is_err());
    }
}
