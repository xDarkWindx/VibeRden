#![forbid(unsafe_code)]

//! Toolkit-agnostic control plane, presentation surface contracts, guest input commands,
//! editable title profiles, and host-agnostic file sources for VibeRden (Layer 1).
//!
//! Enforces `docs/architecture.md` §8.4, §8.6.3, §11.1, §11.2, and §15:
//! - The core never depends on Qt, `winit`, TCP sockets, or platform file paths.
//! - Surface attach/reparent/resize/detach never assume exclusive window ownership and always
//!   emit mandatory `FrameGen` `suspend()` actions before resize or detach.
//! - Guest input carries explicit duration units (`Frames` vs `Milliseconds`) and bounded sticks.
//! - Control queue enforces explicit bounds with a closed error enum and default-off `read_mem`.

pub mod input;
pub mod profile;
pub mod protocol;
pub mod source;
pub mod surface;
pub mod wire;

pub use input::{
    ButtonMask, InputCommand, InputDuration, InputValidationError, MAX_HOLD_FRAMES, MAX_HOLD_MS,
    MAX_PLAYERS, StickAxis, StickState,
};
pub use profile::{MAX_PROFILE_POLICY_ENTRIES, ProfileParseError, TitleProfile};
pub use protocol::{
    ControlError, ControlLimits, ControlQueue, ControlRequest, ControlResponse, ControlStatus,
    LoadTitleRequest, QueuedControlRequest, ReadMemSpace, ShaderDumpTarget,
};
pub use source::{
    HostFs, HostFsError, MAX_LOGICAL_FILENAME_BYTES, MemoryHostFs, SessionStorageRoots,
    StorageRootKind, TitleSource, validate_logical_filename,
};
pub use surface::{
    Extent2D, NativeWindowHandle, PresentTargetSpec, SurfaceAction, SurfaceController,
    SurfaceError, SurfacePlan,
};
pub use wire::{
    MAX_JSON_DEPTH, WIRE_METHODS, WireCommand, WireMethodSpec, WireRequest, WireResponse,
    decode_request_line, encode_response_line, schema_json,
};
