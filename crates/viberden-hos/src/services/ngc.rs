//! Horizon OS `ngc:u` / `ngct:u` profanity-filter services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/ngc/ngc.cpp`.
//! Implements:
//! - [`NgcService`] (`ngc:u` / `ngc::IProfanityFilter`):
//!   `0:GetContentVersion`, `1:CheckProfanityWords`, `2:MaskProfanityWordsInText`,
//!   `3:Reload`, `4:CheckProfanityWords2`, `5:MaskProfanityWordsInText2`.
//! - [`NgctService`] (`ngct:u` / `ngct::IService`):
//!   `0:Match`, `1:Filter`.

use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, MAX_BUFFER_COPY_BYTES_PER_DESC, OutObject, ServiceCmdMeta,
    ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Default profanity-filter database content version (`1`).
pub const NGC_CONTENT_VERSION: u32 = 1;
/// Minimum raw input size for `CheckProfanityWords` / `MaskProfanityWordsInText` (`u32 flags`).
pub const NGC_CHECK_V1_INPUT_SIZE: usize = 4;
/// Size of `u32 flags` + `nn::ngc::detail::ProfanityFilterOption` (`0x20`) = `0x24` bytes.
pub const NGC_CHECK_INPUT_SIZE: usize = 0x24;

/// Static command table for `ngc:u` (`ngc::IProfanityFilter`).
pub const NGC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetContentVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CheckProfanityWords",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "MaskProfanityWordsInText",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "Reload",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "CheckProfanityWords2",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "MaskProfanityWordsInText2",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Static command table for `ngct:u` (`ngct::IService`).
pub const NGCT_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Match",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Filter",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Per-session state shared across `ngc:u` and `ngct:u`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgcState {
    /// Profanity database content version.
    pub content_version: u32,
    /// Number of `Reload` calls observed.
    pub reload_count: u64,
    /// Number of `Check` / `Match` calls observed.
    pub check_count: u64,
    /// Number of `Mask` / `Filter` calls observed.
    pub mask_count: u64,
}

impl Default for NgcState {
    fn default() -> Self {
        Self::new()
    }
}

impl NgcState {
    /// Creates a deterministic default [`NgcState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            content_version: NGC_CONTENT_VERSION,
            reload_count: 0,
            check_count: 0,
            mask_count: 0,
        }
    }
}

fn first_input_buffer<'a>(req: &IpcRequest<'a>) -> &'a [u8] {
    req.buffers_a
        .first()
        .or_else(|| req.buffers_x.first())
        .map_or(&[], Vec::as_slice)
}

struct OutputBuffers {
    b: Vec<(usize, Vec<u8>)>,
    c: Vec<(usize, Vec<u8>)>,
}

fn copy_text_to_output_buffer(
    req: &IpcRequest<'_>,
    input: &[u8],
) -> Result<OutputBuffers, ResultCode> {
    let (is_c, out_cap) = if let Some(&cap) = req.buffer_b_lens.first() {
        (false, cap)
    } else if let Some(&cap) = req.buffer_c_lens.first() {
        (true, cap)
    } else {
        return Err(ResultCode::HIPC_INVALID_MESSAGE);
    };
    if out_cap > MAX_BUFFER_COPY_BYTES_PER_DESC {
        return Err(ResultCode::KERNEL_OUT_OF_MEMORY);
    }
    let text_len = input.iter().position(|&b| b == 0).unwrap_or(input.len());
    let write_len = text_len.saturating_add(1).min(out_cap);
    let copy_len = text_len.min(write_len);
    let mut out = vec![0u8; write_len];
    if let (Some(dst), Some(src)) = (out.get_mut(..copy_len), input.get(..copy_len)) {
        dst.copy_from_slice(src);
    }
    if is_c {
        Ok(OutputBuffers {
            b: Vec::new(),
            c: vec![(0, out)],
        })
    } else {
        Ok(OutputBuffers {
            b: vec![(0, out)],
            c: Vec::new(),
        })
    }
}

/// Horizon OS `ngc:u` (`ngc::IProfanityFilter`) service handler.
#[derive(Debug)]
pub struct NgcService {
    state: Arc<Mutex<NgcState>>,
}

impl Default for NgcService {
    fn default() -> Self {
        Self::new()
    }
}

impl NgcService {
    /// Creates an `ngc:u` handler with fresh [`NgcState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(NgcState::new())))
    }

    /// Creates an `ngc:u` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<NgcState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for NgcService {
    fn service_name(&self) -> &'static str {
        "ngc:u"
    }

    fn interface_name(&self) -> &'static str {
        "ngc::IProfanityFilter"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NGC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // GetContentVersion
            0 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.content_version.to_le_bytes().to_vec())
            }
            // CheckProfanityWords (1: 4-byte flags) / CheckProfanityWords2 (4: 0x24-byte flags+option)
            1 | 4 => {
                let min_raw = if req.cmd_id == 1 {
                    NGC_CHECK_V1_INPUT_SIZE
                } else {
                    NGC_CHECK_INPUT_SIZE
                };
                if req.raw_in.len() < min_raw {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.check_count = guard.check_count.saturating_add(1);
                drop(guard);
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec())
            }
            // MaskProfanityWordsInText (2: 4-byte flags) / MaskProfanityWordsInText2 (5: 0x24-byte flags+option)
            2 | 5 => {
                let min_raw = if req.cmd_id == 2 {
                    NGC_CHECK_V1_INPUT_SIZE
                } else {
                    NGC_CHECK_INPUT_SIZE
                };
                if req.raw_in.len() < min_raw {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let input = first_input_buffer(req);
                let out = match copy_text_to_output_buffer(req, input) {
                    Ok(bufs) => bufs,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.mask_count = guard.mask_count.saturating_add(1);
                drop(guard);
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: 0_u32.to_le_bytes().to_vec(),
                    out_buffers_b: out.b,
                    out_buffers_c: out.c,
                    out_objects: Vec::new(),
                    always_move_handles: false,
                }
            }
            // Reload
            3 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.reload_count = guard.reload_count.saturating_add(1);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `ngct:u` (`ngct::IService`) service handler.
#[derive(Debug)]
pub struct NgctService {
    state: Arc<Mutex<NgcState>>,
}

impl Default for NgctService {
    fn default() -> Self {
        Self::new()
    }
}

impl NgctService {
    /// Creates an `ngct:u` handler with fresh [`NgcState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(NgcState::new())))
    }

    /// Creates an `ngct:u` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<NgcState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for NgctService {
    fn service_name(&self) -> &'static str {
        "ngct:u"
    }

    fn interface_name(&self) -> &'static str {
        "ngct::IService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NGCT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // Match
            0 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.check_count = guard.check_count.saturating_add(1);
                drop(guard);
                ctx.record_stub_ok(self.interface_name(), 0);
                IpcResponse::ok_raw(vec![0u8])
            }
            // Filter
            1 => {
                let input = first_input_buffer(req);
                let out = match copy_text_to_output_buffer(req, input) {
                    Ok(bufs) => bufs,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.mask_count = guard.mask_count.saturating_add(1);
                drop(guard);
                ctx.record_stub_ok(self.interface_name(), 1);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: out.b,
                    out_buffers_c: out.c,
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
}

/// Horizon OS `chat:u` (`nn::chat::IUserService`) error: event already acquired
/// (`module = 226, desc = 2`, raw `0x4e2`).
pub const CHAT_RESULT_ALREADY_TAKEN: ResultCode = ResultCode::from_raw(0x04E2);
/// Size in bytes of `nn::chat::RoomInfo` returned by `chat:u` cmd `11` (`GetRoomInfo`).
pub const CHAT_ROOM_INFO_SIZE: usize = 0xF0;

/// Static command table for `chat:u` (`nn::chat::IUserService`).
pub const CHAT_USER_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetUserShimScopedObject",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetUserLayoutCustomizationShimScopedObject",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetVirtualCameraShimScopedObject",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetUserSelectiveTalkShimScopedObject",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetRoomInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "GetLocalCameraImageProcessingMode",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "SetLocalCameraZoomMagnification",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "GetLocalCameraZoomMagnification",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "SetScreenSharingDisallowList",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "ClearScreenSharingDisallowList",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "SetScreenSharingMode",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 40,
        name: "GetRealtimeAudioLevels",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "CalculateRequiredAudioStreamWorkBufferSize",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "SetSharingKey",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 61,
        name: "ClearSharingKey",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Static command table for `nn::chat::IUserShimScopedObject`.
pub const CHAT_USER_SHIM_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetEvent0",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetEvent1",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetEvent2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetEvent3",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetEvent4",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "GetEvent5",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GetEvent6",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetEvent7",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `nn::chat::IUserLayoutCustomizationShimScopedObject`.
pub const CHAT_USER_LAYOUT_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Initialize",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "EndFullScreenWithLocalCameraAvailableSection",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Switch 2 `nn::chat::IUserShimScopedObject` sub-interface returned by `chat:u` cmd `0`.
#[derive(Debug, Default)]
pub struct ChatUserShimScopedObject {
    events: [Option<KernelObjectHandle>; 8],
    event_taken: [bool; 8],
}

impl ChatUserShimScopedObject {
    /// Creates a fresh `nn::chat::IUserShimScopedObject`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            events: [None; 8],
            event_taken: [false; 8],
        }
    }

    fn take_event(&mut self, ctx: &mut IpcContext<'_>, index: usize) -> IpcResponse {
        let Some(taken) = self.event_taken.get_mut(index) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
        };
        if *taken {
            return IpcResponse::err(CHAT_RESULT_ALREADY_TAKEN);
        }
        let Some(slot) = self.events.get_mut(index) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
        };
        let handle = if let Some(h) = *slot {
            h
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    *slot = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        *taken = true;
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(handle)],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for ChatUserShimScopedObject {
    fn service_name(&self) -> &'static str {
        "chat:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::chat::IUserShimScopedObject"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CHAT_USER_SHIM_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1..=7 => {
                let idx = usize::try_from(req.cmd_id.saturating_sub(1)).unwrap_or(0);
                self.take_event(ctx, idx)
            }
            10 => self.take_event(ctx, 7),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        for slot in &mut self.events {
            if let Some(h) = slot.take() {
                let _ = ctx.release_service_ref(h);
            }
        }
    }
}

/// Switch 2 `nn::chat::IUserLayoutCustomizationShimScopedObject` returned by `chat:u` cmd `2`.
#[derive(Debug, Default)]
pub struct ChatUserLayoutCustomizationShimScopedObject {
    event: Option<KernelObjectHandle>,
}

impl ChatUserLayoutCustomizationShimScopedObject {
    /// Creates a fresh layout customization shim object.
    #[must_use]
    pub const fn new() -> Self {
        Self { event: None }
    }
}

impl ServiceHandler for ChatUserLayoutCustomizationShimScopedObject {
    fn service_name(&self) -> &'static str {
        "chat:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::chat::IUserLayoutCustomizationShimScopedObject"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CHAT_USER_LAYOUT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 12 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
            }
            1 => {
                let handle = if let Some(h) = self.event {
                    h
                } else {
                    match ctx.create_owned_event(false) {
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
                    out_objects: vec![OutObject::CopyHandle(handle)],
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

/// Switch 2 `nn::chat::IVirtualCameraShimScopedObject` returned by `chat:u` cmd `3`.
#[derive(Debug, Default)]
pub struct ChatVirtualCameraShimScopedObject;

impl ChatVirtualCameraShimScopedObject {
    /// Creates a fresh virtual camera shim object.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for ChatVirtualCameraShimScopedObject {
    fn service_name(&self) -> &'static str {
        "chat:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::chat::IVirtualCameraShimScopedObject"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        &[]
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Switch 2 `nn::chat::IUserSelectiveTalkShimScopedObject` returned by `chat:u` cmd `4`.
#[derive(Debug, Default)]
pub struct ChatUserSelectiveTalkShimScopedObject;

impl ChatUserSelectiveTalkShimScopedObject {
    /// Creates a fresh selective-talk shim object.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for ChatUserSelectiveTalkShimScopedObject {
    fn service_name(&self) -> &'static str {
        "chat:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::chat::IUserSelectiveTalkShimScopedObject"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        &[]
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Switch 2 `chat:u` (`nn::chat::IUserService`) `GameChat` service handler.
///
/// Reference: `Vibeden/src/core/hle/service/ngc/ngc.cpp:386-570`.
#[derive(Debug, Default)]
pub struct ChatUserService;

impl ChatUserService {
    /// Creates a fresh `chat:u` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for ChatUserService {
    fn service_name(&self) -> &'static str {
        "chat:u"
    }

    fn interface_name(&self) -> &'static str {
        "nn::chat::IUserService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CHAT_USER_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    ChatUserShimScopedObject::new(),
                ))],
                always_move_handles: false,
            },
            2 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    ChatUserLayoutCustomizationShimScopedObject::new(),
                ))],
                always_move_handles: false,
            },
            3 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    ChatVirtualCameraShimScopedObject::new(),
                ))],
                always_move_handles: false,
            },
            4 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    ChatUserSelectiveTalkShimScopedObject::new(),
                ))],
                always_move_handles: false,
            },
            11 => {
                // GetRoomInfo: zeroed 0xF0-byte nn::chat::RoomInfo outside a GameChat room.
                let (out_buffers_b, out_buffers_c) = if let Some(&cap) = req.buffer_b_lens.first() {
                    (vec![(0, vec![0u8; CHAT_ROOM_INFO_SIZE.min(cap)])], Vec::new())
                } else if let Some(&cap) = req.buffer_c_lens.first() {
                    (Vec::new(), vec![(0, vec![0u8; CHAT_ROOM_INFO_SIZE.min(cap)])])
                } else {
                    (Vec::new(), Vec::new())
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b,
                    out_buffers_c,
                    out_objects: Vec::new(),
                    always_move_handles: false,
                }
            }
            14 | 15 | 16 | 21 | 22 | 23 | 40 | 51 | 60 | 61 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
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
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::IpcRouter;
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC};
    use crate::services::test_harness::{
        BUF_A0_VA, BUF_B0_VA, BUF_C0_VA, MockGuestMem, build_cmif_req, make_kernel,
        open_direct_session, send_cmif,
    };

    fn build_exact_raw_cmif(cmd_id: u32, raw_in: &[u8]) -> [u8; 256] {
        let mut frame = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, raw_in);
        let raw_words = raw_in.len().div_ceil(4);
        let data_words = u32::try_from(6usize.saturating_add(raw_words)).expect("words");
        let w1 = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
        frame[4..8].copy_from_slice(&((w1 & !0x3FF) | data_words).to_le_bytes());
        frame
    }

    #[test]
    fn ngc_profanity_filter_commands_and_validation() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(NgcState::new()));
        let s1 = Arc::clone(&state);
        router
            .registry_mut()
            .register("ngc:u", move || {
                Box::new(NgcService::with_state(Arc::clone(&s1)))
            })
            .expect("register ngc:u");

        let (_gh1, ngc_sess) = open_direct_session(&mut kernel, &mut router, "ngc:u");
        let mut mem = MockGuestMem::new();

        // GetContentVersion (0) -> 1.
        let rv = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ngc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(rv.result, ResultCode::SUCCESS);
        assert_eq!(
            rv.raw_out.get(..4),
            Some(NGC_CONTENT_VERSION.to_le_bytes().as_slice())
        );

        // CheckProfanityWords (1) accepts 4-byte flags.
        let flags4 = 0_u32.to_le_bytes();
        let rc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ngc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &flags4),
        );
        assert_eq!(rc.result, ResultCode::SUCCESS);
        assert_eq!(rc.raw_out.get(..4), Some(0_u32.to_le_bytes().as_slice()));

        // MaskProfanityWordsInText (2) accepts 4-byte flags and echoes text to Buffer B.
        mem.write_raw(BUF_A0_VA, b"hello\0");
        let desc_a = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 6,
            flags: 0,
        }];
        let desc_b = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 6,
            flags: 0,
        }];
        let rm = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ngc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &desc_a, &desc_b, &[], 2, &flags4),
        );
        assert_eq!(rm.result, ResultCode::SUCCESS);
        assert_eq!(rm.raw_out.get(..4), Some(0_u32.to_le_bytes().as_slice()));
        assert_eq!(mem.read_raw(BUF_B0_VA, 6), b"hello\0");

        // CheckProfanityWords2 (4) & MaskProfanityWordsInText2 (5) require 0x24-byte flags+option.
        let opts = vec![0u8; NGC_CHECK_INPUT_SIZE];
        let rc2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ngc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &opts),
        );
        assert_eq!(rc2.result, ResultCode::SUCCESS);
        assert_eq!(rc2.raw_out.get(..4), Some(0_u32.to_le_bytes().as_slice()));

        let desc_c = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 6,
        }];
        let rm2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ngc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &desc_a, &[], &desc_c, 5, &opts),
        );
        assert_eq!(rm2.result, ResultCode::SUCCESS);
        assert_eq!(mem.read_raw(BUF_C0_VA, 6), b"hello\0");

        // Short raw_in fails closed for cmds 1/2 (< 4) and 4/5 (< 0x24).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ngc_sess,
                &mut mem,
                &build_exact_raw_cmif(1, &[]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ngc_sess,
                &mut mem,
                &build_exact_raw_cmif(4, &flags4),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // Reload (3) -> SUCCESS.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ngc_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        let guard = state.lock().expect("lock");
        assert_eq!(guard.reload_count, 1);
        assert_eq!(guard.check_count, 2);
        assert_eq!(guard.mask_count, 2);
    }

    #[test]
    fn ngct_match_filter_and_buffer_validation() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(NgcState::new()));
        let s2 = Arc::clone(&state);
        router
            .registry_mut()
            .register("ngct:u", move || {
                Box::new(NgctService::with_state(Arc::clone(&s2)))
            })
            .expect("register ngct:u");

        let (_gh2, ngct_sess) = open_direct_session(&mut kernel, &mut router, "ngct:u");
        let mut mem = MockGuestMem::new();
        mem.write_raw(BUF_A0_VA, b"hello\0");
        let desc_a = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 6,
            flags: 0,
        }];
        let desc_b = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 6,
            flags: 0,
        }];

        // ngct:u Match (0) -> false (0), Filter (1) -> echoes Buffer A to Buffer B.
        let r_match = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ngct_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &desc_a, &[], &[], 0, &[]),
        );
        assert_eq!(r_match.result, ResultCode::SUCCESS);
        assert_eq!(r_match.raw_out.first().copied(), Some(0u8));

        mem.write_raw(BUF_B0_VA, &[0u8; 6]);
        let r_filter = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ngct_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &desc_a, &desc_b, &[], 1, &[]),
        );
        assert_eq!(r_filter.result, ResultCode::SUCCESS);
        assert_eq!(mem.read_raw(BUF_B0_VA, 6), b"hello\0");

        // Missing or oversized output buffer fails closed.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ngct_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &desc_a, &[], &[], 1, &[]),
            )
            .result,
            ResultCode::HIPC_INVALID_MESSAGE
        );
        let desc_oob = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC)
                .unwrap_or(0)
                .saturating_add(1),
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ngct_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &desc_a, &desc_oob, &[], 1, &[]),
            )
            .result,
            ResultCode::KERNEL_OUT_OF_MEMORY
        );

        let guard = state.lock().expect("lock");
        assert_eq!(guard.check_count, 1);
        assert_eq!(guard.mask_count, 1);
    }

    #[test]
    fn chat_u_room_info_shims_events_and_stubs() {
        use crate::ipc::IpcBridge;
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH2);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("chat:u", || Box::new(ChatUserService::new()))
            .expect("register chat:u");

        let (_gh, chat_sess) = open_direct_session(&mut kernel, &mut router, "chat:u");
        let mut mem = MockGuestMem::new();

        // cmd 11: GetRoomInfo writes 0xF0 zeroed bytes into Buffer B.
        mem.write_raw(BUF_B0_VA, &[0xFF; CHAT_ROOM_INFO_SIZE]);
        let desc_b = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(CHAT_ROOM_INFO_SIZE).expect("size"),
            flags: 0,
        }];
        let room_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            chat_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc_b, &[], 11, &[]),
        );
        assert_eq!(room_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            mem.read_raw(BUF_B0_VA, CHAT_ROOM_INFO_SIZE),
            vec![0u8; CHAT_ROOM_INFO_SIZE]
        );

        // Switchbrew zero-reply stubs return SUCCESS + 0u64.
        for cmd_id in [14_u32, 15, 16, 21, 22, 23, 40, 51, 60, 61] {
            let stub = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                chat_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, &[]),
            );
            assert_eq!(stub.result, ResultCode::SUCCESS);
            assert_eq!(stub.raw_out.get(..8), Some(0_u64.to_le_bytes().as_slice()));
        }

        // cmd 0: GetUserShimScopedObject -> events 1..=7 & 10 handed out once, then 0x4e2.
        let shim_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            chat_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(shim_resp.result, ResultCode::SUCCESS);
        let shim_sess = resolve_move_session(&kernel, shim_resp.move_handles[0]);
        let ev1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            shim_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(ev1.result, ResultCode::SUCCESS);
        assert_eq!(ev1.copy_handles.len(), 1);
        let ev1_dup = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            shim_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(ev1_dup.result, CHAT_RESULT_ALREADY_TAKEN);
        let ev10 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            shim_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
        );
        assert_eq!(ev10.result, ResultCode::SUCCESS);
        assert_eq!(ev10.copy_handles.len(), 1);

        // cmd 2: layout customization shim cmds 0, 1, 12.
        let layout_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            chat_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(layout_resp.result, ResultCode::SUCCESS);
        let layout_sess = resolve_move_session(&kernel, layout_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                layout_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let layout_ev = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            layout_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(layout_ev.result, ResultCode::SUCCESS);
        assert_eq!(layout_ev.copy_handles.len(), 1);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                layout_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 12, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // cmds 3 & 4 open valid sub-interfaces.
        for cmd_id in [3_u32, 4_u32] {
            let sub = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                chat_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], cmd_id, &0_u64.to_le_bytes()),
            );
            assert_eq!(sub.result, ResultCode::SUCCESS);
            assert_eq!(sub.move_handles.len(), 1);
        }

        // Reclaim sessions cleanly releases service event refs.
        router.reclaim_session(&mut kernel, shim_sess);
        router.reclaim_session(&mut kernel, layout_sess);
    }
}
