//! Local-only JSON-RPC debug control server (`--control-pipe`, `docs/architecture.md` §11.1).
//!
//! Security boundary:
//! - Windows: local Named Pipe (`\\.\pipe\...`) created with `PIPE_REJECT_REMOTE_CLIENTS`
//!   (`0x0000_0008`) and `FILE_FLAG_FIRST_PIPE_INSTANCE`.
//! - Unix: local domain socket (`AF_UNIX`) chmodded to `0o600`.
//! - **NEVER** opens a TCP or UDP socket.
//! - `read_mem` is strictly disabled by default (`--allow-read-mem` required).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use viberden_control::input::InputCommand;
use viberden_control::protocol::{ControlError, ControlLimits, ReadMemSpace};
use viberden_control::wire::{
    WireCommand, WireRequest, WireResponse, decode_request_line, encode_response_line, schema_json,
};

/// Maximum queued input commands buffered by the control server before rejecting with `queue_full`.
const MAX_PENDING_INPUTS: usize = 256;

/// Live session snapshot and mutable queues shared between the control server thread and runner.
#[derive(Debug)]
pub(crate) struct ControlSessionState {
    pub(crate) status_label: String,
    pub(crate) total_steps: u64,
    pub(crate) effective_policies: String,
    pub(crate) tail_lines: Vec<String>,
    pub(crate) gaps_json: String,
    pub(crate) allow_read_mem: bool,
    pub(crate) pending_inputs: VecDeque<InputCommand>,
    pub(crate) quit_requested: Arc<AtomicBool>,
    pub(crate) mem_snapshot: Vec<(u64, Vec<u8>)>,
}

impl ControlSessionState {
    pub(crate) fn new(
        effective_policies: String,
        allow_read_mem: bool,
        quit_requested: Arc<AtomicBool>,
    ) -> Self {
        Self {
            status_label: String::from("running"),
            total_steps: 0,
            effective_policies,
            tail_lines: Vec::new(),
            gaps_json: String::from("{\"overflow\":0,\"entries\":[]}"),
            allow_read_mem,
            pending_inputs: VecDeque::new(),
            quit_requested,
            mem_snapshot: Vec::new(),
        }
    }

    fn read_mem_snapshot(&self, space: ReadMemSpace, len: usize) -> Result<Vec<u8>, ControlError> {
        let base = match space {
            ReadMemSpace::GuestVirtual(va) => va.get(),
            ReadMemSpace::GpuVirtual(va) => va.get(),
        };
        for (region_base, bytes) in &self.mem_snapshot {
            if let Some(rel) = base.checked_sub(*region_base)
                && let Ok(rel_usize) = usize::try_from(rel)
                && let Some(end_usize) = rel_usize.checked_add(len)
                && let Some(slice) = bytes.get(rel_usize..end_usize)
            {
                return Ok(slice.to_vec());
            }
        }
        Err(ControlError::InvalidRequest(String::from(
            "requested memory range is not mapped",
        )))
    }
}

fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Dispatches a single validated [`WireRequest`] against `state` and returns a [`WireResponse`].
pub(crate) fn dispatch_wire_request(
    req: WireRequest,
    state: &Mutex<ControlSessionState>,
) -> WireResponse {
    let id = req.id;
    let Ok(mut guard) = state.lock() else {
        return WireResponse::Err {
            id,
            code: "internal_error",
            message: String::from("control state mutex poisoned"),
        };
    };
    match req.command {
        WireCommand::Status => {
            let result_json = format!(
                "{{\"status\":\"{}\",\"total_steps\":{},\"pending_inputs\":{},\"allow_read_mem\":{},\"quit_requested\":{}}}",
                json_escape(&guard.status_label),
                guard.total_steps,
                guard.pending_inputs.len(),
                guard.allow_read_mem,
                guard.quit_requested.load(Ordering::Acquire)
            );
            WireResponse::Ok { id, result_json }
        }
        WireCommand::EffectivePolicies => {
            let result_json = format!("\"{}\"", json_escape(&guard.effective_policies));
            WireResponse::Ok { id, result_json }
        }
        WireCommand::LogTail { lines } => {
            let skip = guard.tail_lines.len().saturating_sub(lines);
            let mut result_json = String::from("[");
            for (idx, line) in guard.tail_lines.iter().skip(skip).enumerate() {
                if idx > 0 {
                    result_json.push(',');
                }
                let _ = write!(result_json, "\"{}\"", json_escape(line));
            }
            result_json.push(']');
            WireResponse::Ok { id, result_json }
        }
        WireCommand::Gaps => WireResponse::Ok {
            id,
            result_json: guard.gaps_json.trim().to_owned(),
        },
        WireCommand::Input(cmd) => {
            if guard.pending_inputs.len() >= MAX_PENDING_INPUTS {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::QueueFull {
                        limit: MAX_PENDING_INPUTS,
                    },
                );
            }
            guard.pending_inputs.push_back(cmd);
            WireResponse::Ok {
                id,
                result_json: format!("{{\"queued\":1,\"depth\":{}}}", guard.pending_inputs.len()),
            }
        }
        WireCommand::InputSequence(cmds) => {
            let new_len = guard.pending_inputs.len().saturating_add(cmds.len());
            if new_len > MAX_PENDING_INPUTS {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::QueueFull {
                        limit: MAX_PENDING_INPUTS,
                    },
                );
            }
            let count = cmds.len();
            guard.pending_inputs.extend(cmds);
            WireResponse::Ok {
                id,
                result_json: format!(
                    "{{\"queued\":{count},\"depth\":{}}}",
                    guard.pending_inputs.len()
                ),
            }
        }
        WireCommand::ReadMem { space, len } => {
            if !guard.allow_read_mem {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::MemoryInspectionDisabled,
                );
            }
            let Ok(len_usize) = usize::try_from(len.get()) else {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::InvalidRequest(String::from("read_mem length overflow")),
                );
            };
            match guard.read_mem_snapshot(space, len_usize) {
                Ok(bytes) => WireResponse::Ok {
                    id,
                    result_json: format!("{{\"hex\":\"{}\"}}", hex_encode(&bytes)),
                },
                Err(err) => WireResponse::from_control_error(id, &err),
            }
        }
        WireCommand::Schema => WireResponse::Ok {
            id,
            result_json: schema_json(),
        },
        WireCommand::Quit => {
            guard.quit_requested.store(true, Ordering::Release);
            WireResponse::Ok {
                id,
                result_json: String::from("{\"quit_requested\":true}"),
            }
        }
        WireCommand::Screenshot
        | WireCommand::DumpShader(_)
        | WireCommand::RejectShaders { .. }
        | WireCommand::Pause
        | WireCommand::Resume
        | WireCommand::Reset => WireResponse::from_control_error(
            id,
            &ControlError::NotImplemented("command not supported in headless CLI mode"),
        ),
    }
}

fn trim_line_endings(mut bytes: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = bytes.split_last() {
        if last == b'\n' || last == b'\r' {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

/// Serves newline-delimited JSON-RPC requests over an already-connected local stream.
pub(crate) fn handle_client_stream<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    state: &Mutex<ControlSessionState>,
) -> Result<(), String> {
    let limits = ControlLimits::default();
    let max_read = u64::try_from(limits.max_line_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(3);
    let mut raw = Vec::new();
    loop {
        raw.clear();
        let read = reader
            .by_ref()
            .take(max_read)
            .read_until(b'\n', &mut raw)
            .map_err(|err| format!("control stream read error: {err}"))?;
        if read == 0 {
            break;
        }
        let trimmed_bytes = trim_line_endings(&raw);
        if trimmed_bytes.len() > limits.max_line_bytes {
            let response = WireResponse::from_control_error(
                None,
                &ControlError::LineTooLong {
                    actual: trimmed_bytes.len(),
                    limit: limits.max_line_bytes,
                },
            );
            let encoded = encode_response_line(&response);
            writeln!(writer, "{encoded}")
                .map_err(|err| format!("control stream write error: {err}"))?;
            writer
                .flush()
                .map_err(|err| format!("control stream flush error: {err}"))?;
            break;
        }
        let response = match std::str::from_utf8(trimmed_bytes) {
            Ok(trimmed) => match decode_request_line(trimmed, limits) {
                Ok(req) => dispatch_wire_request(req, state),
                Err(err) => WireResponse::from_control_error(None, &err),
            },
            Err(_) => WireResponse::from_control_error(
                None,
                &ControlError::InvalidRequest(String::from(
                    "control request line is not valid UTF-8",
                )),
            ),
        };
        let encoded = encode_response_line(&response);
        writeln!(writer, "{encoded}")
            .map_err(|err| format!("control stream write error: {err}"))?;
        writer
            .flush()
            .map_err(|err| format!("control stream flush error: {err}"))?;
        if matches!(response, WireResponse::Ok { .. })
            && state
                .lock()
                .is_ok_and(|g| g.quit_requested.load(Ordering::Acquire))
        {
            break;
        }
    }
    Ok(())
}

/// Validates that a Windows `--control-pipe` path targets the local Named Pipe namespace
/// (`\\.\pipe\...`) and never a remote host or TCP endpoint.
pub(crate) fn validate_control_pipe_path(path: &Path) -> Result<String, String> {
    let s = path
        .to_str()
        .ok_or_else(|| String::from("`--control-pipe` must be valid UTF-8"))?;
    #[cfg(windows)]
    {
        if !s.starts_with(r"\\.\pipe\") || s.len() <= r"\\.\pipe\".len() {
            return Err(format!(
                "invalid Windows `--control-pipe` `{s}` (must start with `\\\\.\\pipe\\<name>`)"
            ));
        }
    }
    #[cfg(not(windows))]
    {
        if s.is_empty() {
            return Err(String::from("`--control-pipe` path must not be empty"));
        }
    }
    Ok(s.to_owned())
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "Win32 local Named Pipe FFI with PIPE_REJECT_REMOTE_CLIENTS (no TCP)"
)]
mod win_pipe {
    use std::ffi::OsStr;
    use std::fs::File;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{FromRawHandle, RawHandle};
    use std::ptr;

    type Handle = *mut core::ffi::c_void;
    const INVALID_HANDLE_VALUE: Handle = core::ptr::without_provenance_mut(usize::MAX);
    /// `PIPE_ACCESS_DUPLEX` (`0x0000_0003`) | `FILE_FLAG_FIRST_PIPE_INSTANCE` (`0x0008_0000`).
    const PIPE_OPEN_MODE: u32 = 0x0008_0003;
    /// `PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS`.
    const PIPE_MODE: u32 = 0x0000_0008;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const PIPE_BUFFER_BYTES: u32 = 65_536;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *mut core::ffi::c_void,
        ) -> Handle;
        fn ConnectNamedPipe(h_named_pipe: Handle, lp_overlapped: *mut core::ffi::c_void) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn GetLastError() -> u32;
    }

    pub(super) struct LocalPipeListener {
        handle: Handle,
    }

    // SAFETY: Win32 named pipe `HANDLE` is an OS kernel handle safe to move to the server thread.
    unsafe impl Send for LocalPipeListener {}

    impl LocalPipeListener {
        pub(super) fn bind(pipe_name: &str) -> Result<Self, String> {
            let mut wide: Vec<u16> = OsStr::new(pipe_name).encode_wide().collect();
            wide.push(0);
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 string; `lp_security_attributes` is null.
            let handle = unsafe {
                CreateNamedPipeW(
                    wide.as_ptr(),
                    PIPE_OPEN_MODE,
                    PIPE_MODE,
                    1,
                    PIPE_BUFFER_BYTES,
                    PIPE_BUFFER_BYTES,
                    0,
                    ptr::null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                let err = io::Error::last_os_error();
                return Err(format!("CreateNamedPipeW(`{pipe_name}`) failed: {err}"));
            }
            Ok(Self { handle })
        }

        pub(super) fn accept_one(mut self) -> Result<File, String> {
            let handle = self.handle;
            // SAFETY: `handle` is an owned valid Win32 Named Pipe handle; overlapped is null (blocking).
            let ok = unsafe { ConnectNamedPipe(handle, ptr::null_mut()) };
            if ok == 0 {
                // SAFETY: `GetLastError` reads thread-local Win32 error code immediately after failed call.
                let code = unsafe { GetLastError() };
                if code != ERROR_PIPE_CONNECTED {
                    return Err(format!("ConnectNamedPipe failed with Win32 error {code}"));
                }
            }
            self.handle = INVALID_HANDLE_VALUE;
            // SAFETY: ownership of the valid connected Win32 pipe `HANDLE` transfers uniquely to `File`.
            let file = unsafe { File::from_raw_handle(handle as RawHandle) };
            Ok(file)
        }
    }

    impl Drop for LocalPipeListener {
        fn drop(&mut self) {
            if self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: `self.handle` is still owned by `LocalPipeListener` and has not been moved.
                let _ = unsafe { CloseHandle(self.handle) };
            }
        }
    }
}

/// Background local control-plane server handle.
pub(crate) struct ControlServerHandle {
    thread: Option<JoinHandle<Result<(), String>>>,
    #[cfg(windows)]
    pipe_name: String,
    #[cfg(not(windows))]
    socket_path: std::path::PathBuf,
    quit_requested: Arc<AtomicBool>,
}

impl ControlServerHandle {
    /// Binds a local-only Named Pipe (Windows) or `0o600` Unix domain socket and spawns a single
    /// background server thread serving JSON-RPC requests against `state`.
    pub(crate) fn spawn(
        path: &Path,
        state: Arc<Mutex<ControlSessionState>>,
        quit_requested: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let pipe_str = validate_control_pipe_path(path)?;
        #[cfg(windows)]
        {
            let listener = win_pipe::LocalPipeListener::bind(&pipe_str)?;
            let thread = thread::spawn(move || {
                let file = listener.accept_one()?;
                let writer = file
                    .try_clone()
                    .map_err(|err| format!("failed to clone pipe handle: {err}"))?;
                handle_client_stream(BufReader::new(file), writer, &state)
            });
            Ok(Self {
                thread: Some(thread),
                pipe_name: pipe_str,
                quit_requested,
            })
        }
        #[cfg(not(windows))]
        {
            use std::fs;
            use std::os::unix::fs::PermissionsExt as _;
            use std::os::unix::net::UnixListener;

            let socket_path = std::path::PathBuf::from(pipe_str);
            let _ = fs::remove_file(&socket_path);
            let listener = UnixListener::bind(&socket_path)
                .map_err(|err| format!("UnixListener::bind failed: {err}"))?;
            fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))
                .map_err(|err| format!("failed to chmod control socket 0600: {err}"))?;
            let thread = thread::spawn(move || {
                let (stream, _) = listener
                    .accept()
                    .map_err(|err| format!("control socket accept failed: {err}"))?;
                let writer = stream
                    .try_clone()
                    .map_err(|err| format!("failed to clone control socket: {err}"))?;
                handle_client_stream(BufReader::new(stream), writer, &state)
            });
            Ok(Self {
                thread: Some(thread),
                socket_path,
                quit_requested,
            })
        }
    }

    fn shutdown_inner(&mut self) {
        if self.thread.is_none() {
            return;
        }
        self.quit_requested.store(true, Ordering::Release);
        #[cfg(windows)]
        {
            // Connect and immediately drop if the server thread is still waiting in ConnectNamedPipe.
            let _ = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&self.pipe_name);
        }
        #[cfg(not(windows))]
        {
            let _ = std::os::unix::net::UnixStream::connect(&self.socket_path);
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        #[cfg(not(windows))]
        {
            let _ = std::fs::remove_file(&self.socket_path);
        }
    }

    /// Signals shutdown and joins the background server thread (waking a blocked accept if needed).
    pub(crate) fn shutdown(&mut self) {
        self.shutdown_inner();
    }
}

impl Drop for ControlServerHandle {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::io::{BufRead, BufReader, Cursor, Write};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use super::{
        ControlServerHandle, ControlSessionState, handle_client_stream, validate_control_pipe_path,
    };

    static PIPE_SEQ: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn control_stream_dispatches_all_supported_commands_and_gates_read_mem() {
        let quit = Arc::new(AtomicBool::new(false));
        let mut st = ControlSessionState::new(
            String::from("[Policy] effective: default"),
            false,
            Arc::clone(&quit),
        );
        st.tail_lines = vec![
            String::from("line1"),
            String::from("line2\t\"quoted\"\x01"),
            String::from("line3"),
        ];
        st.mem_snapshot.push((0x1000, vec![0xDE, 0xAD, 0xBE, 0xEF]));
        let shared = Arc::new(Mutex::new(st));

        let reqs = concat!(
            "{\"id\":1,\"method\":\"status\"}\n",
            "{\"id\":2,\"method\":\"effective_policies\"}\n",
            "{\"id\":3,\"method\":\"log_tail\",\"params\":{\"lines\":2}}\n",
            "{\"id\":4,\"method\":\"gaps\"}\n",
            "{\"id\":5,\"method\":\"input\",\"params\":{\"buttons\":[\"A\"],\"frames\":3}}\n",
            "{\"id\":6,\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"B\"],\"ms\":50}]}}\n",
            "{\"id\":7,\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":\"0x1000\",\"len\":4}}\n",
            "{\"id\":8,\"method\":\"schema\"}\n",
            "{\"id\":9,\"method\":\"pause\"}\n",
            "{bad json\n",
            "{\"id\":10,\"method\":\"quit\"}\n",
        );
        let mut out = Vec::new();
        handle_client_stream(Cursor::new(reqs.as_bytes()), &mut out, &shared).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 11);
        assert!(lines[0].contains("\"id\":1") && lines[0].contains("\"status\":\"running\""));
        assert!(lines[1].contains("[Policy] effective: default"));
        assert!(lines[2].contains("[\"line2\\t\\\"quoted\\\"\\u0001\",\"line3\"]"));
        assert!(!lines[2].contains("line1"));
        assert!(lines[3].contains("\"overflow\":0"));
        assert!(lines[4].contains("\"queued\":1,\"depth\":1"));
        assert!(lines[5].contains("\"queued\":1,\"depth\":2"));
        assert!(lines[6].contains("\"code\":\"memory_inspection_disabled\""));
        assert!(lines[7].contains("\"methods\""));
        assert!(lines[8].contains("\"code\":\"not_implemented\""));
        assert!(lines[9].contains("\"code\":\"invalid_request\""));
        assert!(lines[10].contains("\"quit_requested\":true"));
        assert!(quit.load(Ordering::Acquire));

        // Verify exact MAX_PENDING_INPUTS boundary for `input_sequence` (`==` ok, `>` queue_full).
        quit.store(false, Ordering::Release);
        {
            let mut g = shared.lock().unwrap();
            let template = g.pending_inputs.front().copied().unwrap();
            while g.pending_inputs.len() + 1 < super::MAX_PENDING_INPUTS {
                g.pending_inputs.push_back(template);
            }
        }
        let boundary_reqs = concat!(
            "{\"id\":11,\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"A\"],\"frames\":1}]}}\n",
            "{\"id\":12,\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"B\"],\"frames\":1}]}}\n",
        );
        let mut out_bound = Vec::new();
        handle_client_stream(
            Cursor::new(boundary_reqs.as_bytes()),
            &mut out_bound,
            &shared,
        )
        .unwrap();
        let text_bound = String::from_utf8(out_bound).unwrap();
        let lines_bound: Vec<&str> = text_bound.lines().collect();
        assert_eq!(lines_bound.len(), 2);
        assert!(lines_bound[0].contains("\"ok\":true"));
        assert!(lines_bound[1].contains("\"code\":\"queue_full\""));

        // Now enable `allow_read_mem` and verify both mapped read_mem (hex) and unmapped error.
        quit.store(false, Ordering::Release);
        shared.lock().unwrap().allow_read_mem = true;
        let read_reqs = concat!(
            "{\"id\":20,\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":\"0x1000\",\"len\":4}}\n",
            "{\"id\":21,\"method\":\"read_mem\",\"params\":{\"space\":\"gpu\",\"addr\":\"0x9000\",\"len\":4}}\n",
        );
        let mut out2 = Vec::new();
        handle_client_stream(Cursor::new(read_reqs.as_bytes()), &mut out2, &shared).unwrap();
        let text2 = String::from_utf8(out2).unwrap();
        let lines2: Vec<&str> = text2.lines().collect();
        assert_eq!(lines2.len(), 2);
        assert!(lines2[0].contains("\"hex\":\"deadbeef\""));
        assert!(lines2[1].contains("\"code\":\"invalid_request\""));
    }

    #[test]
    fn validate_control_pipe_path_rejects_non_local_and_round_trips_local_pipe() {
        #[cfg(windows)]
        {
            assert!(validate_control_pipe_path(Path::new("127.0.0.1:9999")).is_err());
            assert!(validate_control_pipe_path(Path::new(r"\\remote\pipe\x")).is_err());
            assert!(validate_control_pipe_path(Path::new(r"\\.\pipe\")).is_err());
            let seq = PIPE_SEQ.fetch_add(1, Ordering::Relaxed);
            let pipe_name = format!(r"\\.\pipe\viberden-test-{}-{seq}", std::process::id());
            assert!(validate_control_pipe_path(Path::new(&pipe_name)).is_ok());

            let quit = Arc::new(AtomicBool::new(false));
            let state = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("[Policy] effective: ok"),
                false,
                Arc::clone(&quit),
            )));
            let mut server = ControlServerHandle::spawn(
                Path::new(&pipe_name),
                Arc::clone(&state),
                Arc::clone(&quit),
            )
            .unwrap();
            // Give the server thread a moment to enter `ConnectNamedPipe` so `ok != 0` is exercised.
            std::thread::sleep(std::time::Duration::from_millis(25));

            let mut client = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&pipe_name)
                .unwrap();
            let mut reader = BufReader::new(client.try_clone().unwrap());
            writeln!(client, "{{\"id\":42,\"method\":\"status\"}}").unwrap();
            client.flush().unwrap();
            let mut resp1 = String::new();
            reader.read_line(&mut resp1).unwrap();
            assert!(resp1.contains("\"id\":42") && resp1.contains("\"status\":\"running\""));

            writeln!(client, "{{\"id\":43,\"method\":\"quit\"}}").unwrap();
            client.flush().unwrap();
            let mut resp2 = String::new();
            reader.read_line(&mut resp2).unwrap();
            assert!(resp2.contains("\"id\":43") && resp2.contains("\"quit_requested\":true"));
            drop(reader);
            drop(client);
            server.shutdown();
            assert!(quit.load(Ordering::Acquire));

            // Verify `accept_one` handles `ERROR_PIPE_CONNECTED` when a client connects BEFORE
            // `ConnectNamedPipe` is called.
            let pre_pipe = format!(r"\\.\pipe\viberden-pre-{}-{seq}", std::process::id());
            let pre_listener = super::win_pipe::LocalPipeListener::bind(&pre_pipe).unwrap();
            let _pre_client = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&pre_pipe)
                .unwrap();
            let _pre_server = pre_listener.accept_one().unwrap();

            // Verify `LocalPipeListener::drop` releases the OS handle so the same pipe name can be
            // bound again immediately with `FILE_FLAG_FIRST_PIPE_INSTANCE`.
            let drop_pipe = format!(r"\\.\pipe\viberden-drop-{}-{seq}", std::process::id());
            {
                let _first = super::win_pipe::LocalPipeListener::bind(&drop_pipe).unwrap();
                assert!(super::win_pipe::LocalPipeListener::bind(&drop_pipe).is_err());
            }
            let second = super::win_pipe::LocalPipeListener::bind(&drop_pipe).unwrap();
            drop(second);

            // Verify `ControlServerHandle::shutdown` unblocks an idle server with no client and
            // marks `quit_requested = true`.
            let idle_pipe = format!(r"\\.\pipe\viberden-idle-{}-{seq}", std::process::id());
            let idle_quit = Arc::new(AtomicBool::new(false));
            let idle_state = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("[Policy] effective: idle"),
                false,
                Arc::clone(&idle_quit),
            )));
            let mut idle_server = ControlServerHandle::spawn(
                Path::new(&idle_pipe),
                idle_state,
                Arc::clone(&idle_quit),
            )
            .unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            idle_server.shutdown();
            assert!(idle_quit.load(Ordering::Acquire));
            drop(idle_server);
        }
    }

    #[test]
    fn handle_client_stream_bounds_unterminated_overlong_line_without_unbounded_alloc() {
        let limits = viberden_control::protocol::ControlLimits::default();
        let quit = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(ControlSessionState::new(
            String::from("[Policy] effective: default"),
            false,
            quit,
        )));

        // 1) Exact max_line_bytes with CRLF is accepted cleanly (tests `>` vs `>=` and `\r\n` trim).
        let base_req = "{\"id\":1,\"method\":\"status\"}";
        let mut exact_line = String::from(base_req);
        while exact_line.len() < limits.max_line_bytes {
            exact_line.push(' ');
        }
        assert_eq!(exact_line.len(), limits.max_line_bytes);
        exact_line.push_str("\r\n");
        let mut out_exact = Vec::new();
        handle_client_stream(Cursor::new(exact_line.as_bytes()), &mut out_exact, &state).unwrap();
        let text_exact = String::from_utf8(out_exact).unwrap();
        assert!(text_exact.contains("\"ok\":true") && text_exact.contains("\"id\":1"));

        // 2) Invalid UTF-8 line returns InvalidRequest without panicking.
        let mut out_utf8 = Vec::new();
        handle_client_stream(
            Cursor::new(&[0xFFu8, 0xFE, b'\n'][..]),
            &mut out_utf8,
            &state,
        )
        .unwrap();
        let text_utf8 = String::from_utf8(out_utf8).unwrap();
        assert!(
            text_utf8.contains("\"code\":\"invalid_request\"")
                && text_utf8.contains("not valid UTF-8")
        );

        // 3) Unterminated overlong payload (max_line_bytes + 4096, no '\n') returns LineTooLong
        //    and stops reading at the bounded cap instead of buffering all bytes.
        let overlong = vec![b'a'; limits.max_line_bytes + 4096];
        let mut cursor = Cursor::new(overlong.as_slice());
        let mut out_over = Vec::new();
        handle_client_stream(&mut cursor, &mut out_over, &state).unwrap();
        let text_over = String::from_utf8(out_over).unwrap();
        assert!(text_over.contains("\"code\":\"line_too_long\""));
        assert!(
            cursor.position() <= u64::try_from(limits.max_line_bytes).unwrap() + 3,
            "stream consumed {} bytes past bounded cap",
            cursor.position()
        );
    }

    #[test]
    fn control_server_handle_drop_shuts_down_thread_and_releases_pipe() {
        #[cfg(windows)]
        {
            let seq = PIPE_SEQ.fetch_add(1, Ordering::Relaxed);
            let pipe_name = format!(r"\\.\pipe\viberden-raii-drop-{}-{seq}", std::process::id());
            let quit1 = Arc::new(AtomicBool::new(false));
            let state1 = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("[Policy] effective: drop1"),
                false,
                Arc::clone(&quit1),
            )));
            {
                let _server =
                    ControlServerHandle::spawn(Path::new(&pipe_name), state1, Arc::clone(&quit1))
                        .unwrap();
                std::thread::sleep(std::time::Duration::from_millis(20));
                // Drop without calling `.shutdown()`!
            }
            assert!(quit1.load(Ordering::Acquire));

            // Immediately re-binding the exact same pipe name proves Drop joined the thread and
            // released the FILE_FLAG_FIRST_PIPE_INSTANCE OS handle.
            let quit2 = Arc::new(AtomicBool::new(false));
            let state2 = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("[Policy] effective: drop2"),
                false,
                Arc::clone(&quit2),
            )));
            let mut server2 =
                ControlServerHandle::spawn(Path::new(&pipe_name), state2, Arc::clone(&quit2))
                    .unwrap();
            server2.shutdown();
            assert!(quit2.load(Ordering::Acquire));
            drop(server2);
        }
    }
}
