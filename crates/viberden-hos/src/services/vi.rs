//! Horizon OS `vi:u` / `vi:s` / `vi:m` and `nvnflinger::IHOSBinderDriver` pure Layer 1 services
//! (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - [`ViRootService`] (`vi:u`, `vi:s`, `vi:m`): `GetDisplayService` (cmd 0 / 1 / 2).
//! - [`ApplicationDisplayService`] (`vi::IApplicationDisplayService`): relay/system/manager child
//!   services, display open/close/list/resolution/vsync, managed & stray layer open/close/scaling.
//! - [`SystemDisplayService`] (`vi::ISystemDisplayService`): layer Z-order, visibility, display
//!   modes.
//! - [`ManagerDisplayService`] (`vi::IManagerDisplayService`): managed layer creation/destruction,
//!   layer stack, visibility.
//! - [`HosBinderDriver`] (`nvnflinger::IHOSBinderDriver`): `TransactParcel`, `AdjustRefcount`,
//!   `GetNativeHandle`, `TransactParcelAuto`.
//! - Headless [`BinderBufferQueue`] (64 slots) with strict bounds-checked Android
//!   [`InputParcel`] / [`OutputParcel`] framing and single-threaded consumer auto-recycle.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;
use crate::svc::KernelState;

/// Diagnostic mode label describing the Phase 1 headless `BufferQueue` consumer policy.
pub const HEADLESS_BUFFER_QUEUE_MODE: &str = "headless-auto-recycle";

/// Default display identifier (`"Default"`).
pub const DEFAULT_DISPLAY_ID: u64 = 1;
/// Byte size of Horizon OS `vi::DisplayInfo` (`0x60`).
pub const DISPLAY_INFO_SIZE: usize = 0x60;
/// Byte size of Horizon OS `vi::DisplayMode` (`0x10`).
pub const DISPLAY_MODE_SIZE: usize = 0x10;
/// Byte size of Android `NativeWindow` payload (`0x28`).
pub const NATIVE_WINDOW_SIZE: usize = 0x28;
/// Byte size of Android/NVIDIA `NvGraphicBuffer` (`0x16C`).
pub const NV_GRAPHIC_BUFFER_SIZE: usize = 0x16C;
/// Fences a `NvMultiFence` holds.
pub const MAX_ACQUIRE_FENCES: usize = 4;
/// Byte size of Android `QueueBufferInput` body (`84`).
pub const QUEUE_BUFFER_INPUT_SIZE: usize = 84;
/// Byte size of Android `QueueBufferOutput` (`16`).
pub const QUEUE_BUFFER_OUTPUT_SIZE: usize = 16;
/// Byte size of Android `Fence` (`36`).
pub const FENCE_SIZE: usize = 36;
/// Number of buffer slots in Android `BufferQueue` (`64`).
pub const NUM_BUFFER_SLOTS: usize = 64;
/// Byte size of Android `ParcelHeader` (`16`).
pub const PARCEL_HEADER_SIZE: usize = 16;
/// Total serialized byte size of a `NativeWindow` interface parcel (`16 + 40 + 4 = 60`).
pub const NATIVE_WINDOW_PARCEL_SIZE: usize = 60;
/// Maximum number of recent frames retained by `BinderBufferQueue` for `GetBufferHistory`.
pub const BUFFER_HISTORY_CAPACITY: usize = 8;
/// Wire byte size of a single `BufferHistoryInfo` entry (`32` bytes).
pub const BUFFER_HISTORY_INFO_SIZE: usize = 32;
/// Display `VSync` interval in 19.2 MHz ticks (`19_200_000 / 60 = 320_000` ticks = 60 Hz).
pub const VSYNC_INTERVAL_TICKS: u64 = 320_000;
/// Required memory alignment returned by `GetIndirectLayerImageRequiredMemoryInfo` (`0x1000`).
pub const INDIRECT_LAYER_IMAGE_ALIGNMENT: i64 = 0x1000;
/// Required memory size granularity for `GetIndirectLayerImageRequiredMemoryInfo` (`0x20000`).
const INDIRECT_LAYER_IMAGE_GRANULARITY: u64 = 0x20000;

const DISPLAY_NAME_SIZE: usize = 0x40;
const DEFAULT_WIDTH: u32 = DisplayResolution::UndockedWidth as u32;
const DEFAULT_HEIGHT: u32 = DisplayResolution::UndockedHeight as u32;
const DEFAULT_FORMAT_RGBA8888: u32 = 1;
const DEFAULT_MAX_BUFFER_COUNT: usize = 2;

pub(crate) const PREPOPULATED_DISPLAYS: &[(u64, &str)] = &[
    (1, "Default"),
    (2, "External"),
    (3, "Edid"),
    (4, "Internal"),
    (5, "Null"),
];

/// Permission level of a `vi:*` root service instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum ViPermission {
    /// Application / user root service (`vi:u`).
    User,
    /// System root service (`vi:s`).
    System,
    /// Manager root service (`vi:m`).
    Manager,
}

impl ViPermission {
    /// Returns the registered HOS service name (`"vi:u"`, `"vi:s"`, or `"vi:m"`).
    #[must_use]
    pub const fn service_name(self) -> &'static str {
        match self {
            Self::User => "vi:u",
            Self::System => "vi:s",
            Self::Manager => "vi:m",
        }
    }

    /// Returns the canonical HOS root interface name.
    #[must_use]
    pub const fn interface_name(self) -> &'static str {
        match self {
            Self::User => "vi::IApplicationRootService",
            Self::System => "vi::ISystemRootService",
            Self::Manager => "vi::IManagerRootService",
        }
    }

    /// Returns the `GetDisplayService` CMIF command ID for this root service.
    #[must_use]
    pub const fn get_display_service_cmd_id(self) -> u32 {
        match self {
            Self::User => 0,
            Self::System => 1,
            Self::Manager => 2,
        }
    }

    /// Returns `true` if `policy` is permitted under this root service permission level.
    #[must_use]
    pub const fn allows_policy(self, policy: ViPolicy) -> bool {
        match (self, policy) {
            (Self::User, ViPolicy::User) | (Self::System | Self::Manager, _) => true,
            (Self::User, ViPolicy::Compositor) => false,
        }
    }
}

/// Policy requested via `GetDisplayService`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViPolicy {
    /// Standard user display policy (`0`).
    User = 0,
    /// Privileged compositor policy (`1`).
    Compositor = 1,
}

impl ViPolicy {
    /// Decodes a raw `u32` wire value into [`ViPolicy`].
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::User),
            1 => Some(Self::Compositor),
            _ => None,
        }
    }
}

/// Horizon OS `vi` scaling mode input (`SetLayerScalingMode` / `ConvertScalingMode`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NintendoScaleMode {
    /// No scaling (`0`).
    None = 0,
    /// Freeze scaling (`1`).
    Freeze = 1,
    /// Scale to window (`2`).
    ScaleToWindow = 2,
    /// Scale and crop (`3`).
    ScaleAndCrop = 3,
    /// Preserve aspect ratio (`4`).
    PreserveAspectRatio = 4,
}

impl NintendoScaleMode {
    /// Decodes a raw `u32` wire value into [`NintendoScaleMode`].
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Freeze),
            2 => Some(Self::ScaleToWindow),
            3 => Some(Self::ScaleAndCrop),
            4 => Some(Self::PreserveAspectRatio),
            _ => None,
        }
    }

    /// Converts to the Android/nvnflinger [`ConvertedScaleMode`] discriminant.
    #[must_use]
    pub const fn convert(self) -> ConvertedScaleMode {
        match self {
            Self::None => ConvertedScaleMode::None,
            Self::Freeze => ConvertedScaleMode::Freeze,
            Self::ScaleToWindow => ConvertedScaleMode::ScaleToWindow,
            Self::ScaleAndCrop => ConvertedScaleMode::ScaleAndCrop,
            Self::PreserveAspectRatio => ConvertedScaleMode::PreserveAspectRatio,
        }
    }
}

/// Converted Android/nvnflinger scaling mode returned by `ConvertScalingMode`.
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConvertedScaleMode {
    /// Freeze (`0`).
    Freeze = 0,
    /// Scale to window (`1`).
    ScaleToWindow = 1,
    /// Scale and crop (`2`).
    ScaleAndCrop = 2,
    /// None (`3`).
    None = 3,
    /// Preserve aspect ratio (`4`).
    PreserveAspectRatio = 4,
}

/// Canonical Horizon OS docked/undocked display resolution constants.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DisplayResolution {
    /// Docked horizontal resolution (`1920`).
    DockedWidth = 1920,
    /// Docked vertical resolution (`1080`).
    DockedHeight = 1080,
    /// Undocked / handheld horizontal resolution (`1280`).
    UndockedWidth = 1280,
    /// Undocked / handheld vertical resolution (`720`).
    UndockedHeight = 720,
}

/// Android `IGraphicBufferProducer` transaction status codes (`i32` on wire).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinderStatus {
    /// Operation succeeded (`0`).
    NoError = 0,
    /// Buffer needs reallocation flag (`1`).
    BufferNeedsReallocation = 1,
    /// Non-blocking dequeue would block (`-11`).
    WouldBlock = -11,
    /// Queue not initialized / not connected (`-19`).
    NoInit = -19,
    /// Invalid argument or malformed parcel (`-22`).
    BadValue = -22,
    /// Invalid or unsupported operation (`-38`).
    InvalidOperation = -38,
}

/// Lifecycle state of a single [`BinderBufferQueue`] slot.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum BufferSlotState {
    /// Slot is free and eligible for `DequeueBuffer` (`0`).
    Free = 0,
    /// Slot is owned by the producer after `DequeueBuffer` (`1`).
    Dequeued = 1,
    /// Slot has been queued by the producer (`2`).
    Queued = 2,
    /// Slot is currently acquired by the headless consumer (`3`).
    Acquired = 3,
}

/// Metadata of a presented VI framebuffer decoded from `NvGraphicBuffer` and `QueueBufferInput`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct PresentedFrameInfo {
    /// Monotonic presented frame number (`1`-based across the session).
    pub frame_number: u64,
    /// Buffer width in pixels (`NvGraphicBuffer + 0x04`).
    pub width: u32,
    /// Buffer height in pixels (`NvGraphicBuffer + 0x08`).
    pub height: u32,
    /// Buffer stride in pixels (`NvGraphicBuffer + 0x0C`, falling back to `width` if `0`).
    pub stride: u32,
    /// Android/HOS pixel format (`NvGraphicBuffer + 0x10`).
    pub format: u32,
    /// External/NVIDIA pixel format (`NvGraphicBuffer + 0x48`).
    pub external_format: u32,
    /// `/dev/nvmap` buffer handle (`NvGraphicBuffer + 0x2C`, falling back to `+0x74` if `0`).
    pub buffer_handle: u32,
    /// Byte offset inside the `nvmap` backing buffer (`NvGraphicBuffer + 0x78`).
    pub offset: u32,
    /// Buffer transform flags (`QueueBufferInput + 0x20`, falling back to `+0x24` if `0`).
    pub transform: u32,
    /// Crop rectangle `[left, top, right, bottom]` (`QueueBufferInput + 0x0C..0x1C`).
    pub crop: [i32; 4],
    /// Host1x acquire syncpoint fences `(syncpoint_id, threshold)`: all of them must finish before
    /// the framebuffer contents are presented/read back.
    pub fences: [Option<(u32, u32)>; MAX_ACQUIRE_FENCES],
    /// Display refresh intervals this frame stays on screen (`QueueBufferInput + 0x2C`, `1..=4`;
    /// `1` = 60 FPS, `2` = 30 FPS on a 60 Hz panel).
    pub swap_interval: u32,
    /// Target display panel refresh rate in Hz (`60` on Switch 1, `30..=120` from `IVi2Session`
    /// on Switch 2).
    pub refresh_hz: u32,
}

impl PresentedFrameInfo {
    /// Target presentation rate in frames per second derived from `refresh_hz / swap_interval`
    /// (`60` for `swap_interval == 1` at `60 Hz`, `30` for `swap_interval == 2` at `60 Hz`).
    #[must_use]
    pub const fn target_fps(&self) -> u32 {
        let hz = if self.refresh_hz == 0 {
            60
        } else {
            self.refresh_hz
        };
        let interval = if self.swap_interval == 0 {
            1
        } else if self.swap_interval > 4 {
            4
        } else {
            self.swap_interval
        };
        match hz.checked_div(interval) {
            Some(v) if v > 0 => v,
            _ => 1,
        }
    }
}

/// `NATIVE_WINDOW_TRANSFORM_INVERSE_DISPLAY` (`Vibeden` `nvnflinger/window.h:53`).
const TRANSFORM_INVERSE_DISPLAY: u32 = 0x08;

/// Single buffer history entry returned by `IGraphicBufferProducer::GetBufferHistory` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct BufferHistoryInfo {
    /// Monotonic frame number assigned on `QueueBuffer`.
    pub frame_number: u64,
    /// Producer queue timestamp in nanoseconds.
    pub queue_time: i64,
    /// Presentation timestamp in nanoseconds.
    pub presentation_time: i64,
    /// Slot lifecycle state at the time the entry was recorded.
    pub state: BufferSlotState,
}

impl BufferHistoryInfo {
    /// Serializes this entry into its 32-byte wire layout (`u64`, `i64`, `i64`, `u32`, 4 B pad).
    #[must_use]
    pub fn encode(&self) -> [u8; BUFFER_HISTORY_INFO_SIZE] {
        let mut out = [0u8; BUFFER_HISTORY_INFO_SIZE];
        write_bytes_at(&mut out, 0, &self.frame_number.to_le_bytes());
        write_bytes_at(&mut out, 8, &self.queue_time.to_le_bytes());
        write_bytes_at(&mut out, 16, &self.presentation_time.to_le_bytes());
        write_bytes_at(&mut out, 24, &(self.state as u32).to_le_bytes());
        out
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct BufferSlot {
    state: BufferSlotState,
    graphic_buffer: Option<Vec<u8>>,
    request_buffer_called: bool,
    is_preallocated: bool,
    frame_number: u64,
    /// Global [`ViState`] monotonic frame number assigned on the last `QueueBuffer` of this slot.
    global_frame_number: u64,
    /// Tick at which the next frame replaces this one on screen; `None` while nothing does.
    release_tick: Option<u64>,
}

impl Default for BufferSlot {
    fn default() -> Self {
        Self {
            state: BufferSlotState::Free,
            graphic_buffer: None,
            request_buffer_called: false,
            is_preallocated: false,
            frame_number: 0,
            global_frame_number: 0,
            release_tick: None,
        }
    }
}

/// Bounds-checked Android `InputParcel` reader (`#![forbid(unsafe_code)]`, zero panics).
#[derive(Debug, Clone)]
pub struct InputParcel<'a> {
    data: &'a [u8],
    cursor: usize,
}

impl<'a> InputParcel<'a> {
    /// Parses a raw Android parcel buffer, validating header bounds and consuming the leading
    /// UTF-16 interface token. Returns `None` on any truncation, out-of-bounds offset, or overflow.
    #[must_use]
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        let data_size = usize::try_from(read_u32_le(bytes, 0)?).ok()?;
        let data_offset = usize::try_from(read_u32_le(bytes, 4)?).ok()?;
        let objects_size = usize::try_from(read_u32_le(bytes, 8)?).ok()?;
        let objects_offset = usize::try_from(read_u32_le(bytes, 12)?).ok()?;

        if data_offset < PARCEL_HEADER_SIZE {
            return None;
        }
        let data_end = data_offset.checked_add(data_size)?;
        let objects_end = objects_offset.checked_add(objects_size)?;
        if data_end > bytes.len() || objects_end > bytes.len() {
            return None;
        }

        let data = bytes.get(data_offset..data_end)?;
        let mut parcel = Self { data, cursor: 0 };

        // Consume interface token: unknown (u32), len (u32), (len + 1) UTF-16 code units, align 4.
        let _unknown = parcel.read_u32()?;
        let token_len = parcel.read_u32()?;
        let code_units = usize::try_from(token_len).ok()?.checked_add(1)?;
        let byte_len = code_units.checked_mul(2)?;
        let token_end = parcel.cursor.checked_add(byte_len)?;
        if token_end > parcel.data.len() {
            return None;
        }
        let aligned = align_up_4(token_end)?;
        if aligned > parcel.data.len() {
            return None;
        }
        parcel.cursor = aligned;
        Some(parcel)
    }

    /// Reads an aligned little-endian `u32`.
    #[must_use]
    pub fn read_u32(&mut self) -> Option<u32> {
        let slice = self.read_bytes_aligned(4)?;
        read_u32_le(slice, 0)
    }

    /// Reads an aligned little-endian `i32`.
    #[must_use]
    pub fn read_i32(&mut self) -> Option<i32> {
        let slice = self.read_bytes_aligned(4)?;
        read_i32_le(slice, 0)
    }

    /// Reads `len` bytes and advances the cursor aligned up to a 4-byte boundary.
    #[must_use]
    pub fn read_bytes_aligned(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.cursor.checked_add(len)?;
        let slice = self.data.get(self.cursor..end)?;
        let aligned = align_up_4(end)?;
        if aligned > self.data.len() {
            return None;
        }
        self.cursor = aligned;
        Some(slice)
    }

    /// Reads a flattened Android object (`size: u32`, `fd_count: u32`, `expected_size` bytes).
    #[must_use]
    pub fn read_flattened(&mut self, expected_size: usize) -> Option<&'a [u8]> {
        let size = usize::try_from(self.read_u32()?).ok()?;
        let fd_count = self.read_u32()?;
        if size != expected_size || fd_count != 0 {
            return None;
        }
        self.read_bytes_aligned(expected_size)
    }

    /// Reads an optional flattened Android object (`is_valid: u32`, optional flattened payload).
    #[must_use]
    pub fn read_optional_flattened(&mut self, expected_size: usize) -> Option<Option<&'a [u8]>> {
        let is_valid = self.read_u32()?;
        if is_valid == 0 {
            Some(None)
        } else {
            self.read_flattened(expected_size).map(Some)
        }
    }
}

/// Android `OutputParcel` builder producing 4-byte aligned wire parcels.
#[derive(Debug, Clone, Default)]
pub struct OutputParcel {
    data: Vec<u8>,
    objects: Vec<u8>,
}

impl OutputParcel {
    /// Creates an empty [`OutputParcel`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            data: Vec::new(),
            objects: Vec::new(),
        }
    }

    /// Appends a little-endian `u32`.
    pub fn write_u32(&mut self, value: u32) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian `i32`.
    pub fn write_i32(&mut self, value: i32) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian `i64`.
    pub fn write_i64(&mut self, value: i64) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends `bytes` and pads with zeroes up to a 4-byte boundary.
    pub fn write_bytes_aligned(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
        let rem = bytes.len() % 4;
        if rem != 0 {
            let pad = 4usize.saturating_sub(rem);
            self.data.resize(self.data.len().saturating_add(pad), 0);
        }
    }

    /// Appends a flattened object (`0u32` if `None`, else `1u32`, `len as i64`, aligned bytes).
    pub fn write_flattened_object(&mut self, bytes: Option<&[u8]>) {
        match bytes {
            None => self.write_u32(0),
            Some(payload) => {
                self.write_u32(1);
                let len_i64 = i64::try_from(payload.len()).unwrap_or(0);
                self.write_i64(len_i64);
                self.write_bytes_aligned(payload);
            }
        }
    }

    /// Serializes a 60-byte `NativeWindow` interface parcel for `binder_id`.
    #[must_use]
    pub fn write_interface_native_window(binder_id: i32) -> Vec<u8> {
        let mut parcel = Self::new();
        let mut native_window = [0u8; NATIVE_WINDOW_SIZE];
        write_bytes_at(&mut native_window, 0, &2_u32.to_le_bytes());
        write_bytes_at(&mut native_window, 4, &1_u32.to_le_bytes());
        write_bytes_at(&mut native_window, 8, &i64::from(binder_id).to_le_bytes());
        write_bytes_at(&mut native_window, 24, b"dispdrv\0");
        parcel.write_bytes_aligned(&native_window);
        parcel.objects.extend_from_slice(&0_u32.to_le_bytes());
        parcel.serialize()
    }

    /// Finalizes the parcel with its 16-byte `ParcelHeader`.
    #[must_use]
    pub fn serialize(&self) -> Vec<u8> {
        let data_size = u32::try_from(self.data.len()).unwrap_or(u32::MAX);
        let data_offset = u32::try_from(PARCEL_HEADER_SIZE).unwrap_or(16);
        let objects_size = u32::try_from(self.objects.len()).unwrap_or(u32::MAX);
        let objects_offset = data_offset.saturating_add(data_size);

        let total = PARCEL_HEADER_SIZE
            .saturating_add(self.data.len())
            .saturating_add(self.objects.len());
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&data_size.to_le_bytes());
        out.extend_from_slice(&data_offset.to_le_bytes());
        out.extend_from_slice(&objects_size.to_le_bytes());
        out.extend_from_slice(&objects_offset.to_le_bytes());
        out.extend_from_slice(&self.data);
        out.extend_from_slice(&self.objects);
        out
    }
}

/// Headless Android `BufferQueueProducer` (64 slots) with automatic consumer recycling.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct BinderBufferQueue {
    slots: Vec<BufferSlot>,
    default_width: u32,
    default_height: u32,
    default_format: u32,
    default_max_buffer_count: usize,
    override_max_buffer_count: usize,
    connected_api: i32,
    sticky_transform: u32,
    frame_counter: u64,
    queued_frames: u64,
    last_presented_slot: Option<i32>,
    last_presented_frame_info: Option<PresentedFrameInfo>,
    strong_refcount: i32,
    weak_refcount: i32,
    buffer_history: VecDeque<BufferHistoryInfo>,
    now_tick: u64,
    /// First tick at which the display is free for another frame.
    next_display_tick: u64,
    /// When the buffer handed out by the last `DequeueBuffer` leaves the screen.
    dequeue_ready_tick: Option<u64>,
    /// Global frame number of the slot just handed out by `DequeueBuffer`, used by async
    /// `PresentQueue` backpressure so the guest cannot overwrite a slot still being read/blitted.
    last_dequeued_global_frame: Option<u64>,
}

impl Default for BinderBufferQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl BinderBufferQueue {
    /// Creates a new headless [`BinderBufferQueue`] with 64 free slots (`1280x720`, RGBA8888,
    /// `default_max_buffer_count = 2`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: vec![BufferSlot::default(); NUM_BUFFER_SLOTS],
            default_width: DEFAULT_WIDTH,
            default_height: DEFAULT_HEIGHT,
            default_format: DEFAULT_FORMAT_RGBA8888,
            default_max_buffer_count: DEFAULT_MAX_BUFFER_COUNT,
            override_max_buffer_count: 0,
            connected_api: 0,
            sticky_transform: 0,
            frame_counter: 0,
            queued_frames: 0,
            last_presented_slot: None,
            last_presented_frame_info: None,
            strong_refcount: 0,
            weak_refcount: 0,
            buffer_history: VecDeque::with_capacity(BUFFER_HISTORY_CAPACITY),
            now_tick: 0,
            next_display_tick: 0,
            dequeue_ready_tick: None,
            last_dequeued_global_frame: None,
        }
    }

    /// Returns the effective maximum buffer count (`override_max_buffer_count` when non-zero,
    /// otherwise `default_max_buffer_count`).
    #[must_use]
    pub const fn max_buffer_count(&self) -> usize {
        if self.override_max_buffer_count > 0 {
            self.override_max_buffer_count
        } else {
            self.default_max_buffer_count
        }
    }

    /// Returns the total number of queued frames presented to this queue.
    #[must_use]
    pub const fn queued_frames(&self) -> u64 {
        self.queued_frames
    }

    /// Returns the monotonic frame counter.
    #[must_use]
    pub const fn frame_counter(&self) -> u64 {
        self.frame_counter
    }

    /// Returns the most recently presented slot index, if any.
    #[must_use]
    pub const fn last_presented_slot(&self) -> Option<i32> {
        self.last_presented_slot
    }

    /// Returns the decoded [`PresentedFrameInfo`] for the most recently queued frame, if any.
    #[must_use]
    pub const fn last_presented_frame_info(&self) -> Option<PresentedFrameInfo> {
        self.last_presented_frame_info
    }

    /// Returns the currently connected `NativeWindowApi` (`0` when disconnected).
    #[must_use]
    pub const fn connected_api(&self) -> i32 {
        self.connected_api
    }

    /// Adjusts either the weak (`is_strong == false`) or strong (`is_strong == true`) refcount.
    pub fn adjust_refcount(&mut self, addval: i32, is_strong: bool) {
        if is_strong {
            self.strong_refcount = self.strong_refcount.saturating_add(addval);
        } else {
            self.weak_refcount = self.weak_refcount.saturating_add(addval);
        }
    }

    /// Dispatches an `IGraphicBufferProducer` parcel transaction and returns the serialized reply.
    #[must_use]
    pub fn transact(&mut self, code: u32, parcel_data: &[u8]) -> Vec<u8> {
        self.transact_with_status(code, parcel_data).0
    }

    fn transact_with_status(&mut self, code: u32, parcel_data: &[u8]) -> (Vec<u8>, BinderStatus) {
        let mut out = OutputParcel::new();
        let Some(mut parcel) = InputParcel::parse(parcel_data) else {
            out.write_i32(BinderStatus::BadValue as i32);
            return (out.serialize(), BinderStatus::BadValue);
        };

        let status = match code {
            1 => self.tx_request_buffer(&mut parcel, &mut out),
            2 => self.tx_set_buffer_count(&mut parcel),
            3 => self.tx_dequeue_buffer(&mut parcel, &mut out),
            4 => self.tx_detach_buffer(&mut parcel),
            7 => self.tx_queue_buffer(&mut parcel, &mut out),
            8 => self.tx_cancel_buffer(&mut parcel),
            9 => self.tx_query(&mut parcel, &mut out),
            10 => self.tx_connect(&mut parcel, &mut out),
            11 => self.tx_disconnect(&mut parcel),
            14 => self.tx_set_preallocated_buffer(&mut parcel),
            17 => self.tx_get_buffer_history(&mut parcel, &mut out),
            _ => BinderStatus::InvalidOperation,
        };

        out.write_i32(status as i32);
        (out.serialize(), status)
    }

    fn slot_index(slot: i32) -> Option<usize> {
        let idx = usize::try_from(slot).ok()?;
        (idx < NUM_BUFFER_SLOTS).then_some(idx)
    }

    fn tx_request_buffer(
        &mut self,
        parcel: &mut InputParcel<'_>,
        out: &mut OutputParcel,
    ) -> BinderStatus {
        let Some(slot_idx) = parcel.read_i32().and_then(Self::slot_index) else {
            out.write_flattened_object(None);
            return BinderStatus::BadValue;
        };
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            out.write_flattened_object(None);
            return BinderStatus::BadValue;
        };
        if slot.state != BufferSlotState::Dequeued {
            out.write_flattened_object(None);
            return BinderStatus::BadValue;
        }
        slot.request_buffer_called = true;
        out.write_flattened_object(slot.graphic_buffer.as_deref());
        BinderStatus::NoError
    }

    fn tx_set_buffer_count(&mut self, parcel: &mut InputParcel<'_>) -> BinderStatus {
        let Some(count) = parcel.read_i32() else {
            return BinderStatus::BadValue;
        };
        let Ok(count_usize) = usize::try_from(count) else {
            return BinderStatus::BadValue;
        };
        if count_usize > NUM_BUFFER_SLOTS {
            return BinderStatus::BadValue;
        }
        if self
            .slots
            .iter()
            .any(|s| s.state == BufferSlotState::Dequeued)
        {
            return BinderStatus::BadValue;
        }
        self.override_max_buffer_count = count_usize;
        BinderStatus::NoError
    }

    fn tx_dequeue_buffer(
        &mut self,
        parcel: &mut InputParcel<'_>,
        out: &mut OutputParcel,
    ) -> BinderStatus {
        let (Some(_is_async), Some(raw_w), Some(raw_h), Some(raw_fmt), Some(usage)) = (
            parcel.read_u32(),
            parcel.read_u32(),
            parcel.read_u32(),
            parcel.read_u32(),
            parcel.read_u32(),
        ) else {
            out.write_i32(-1);
            out.write_flattened_object(Some(&no_fence_bytes()));
            return BinderStatus::BadValue;
        };

        if (raw_w == 0) != (raw_h == 0) {
            out.write_i32(-1);
            out.write_flattened_object(Some(&no_fence_bytes()));
            return BinderStatus::BadValue;
        }

        let width = if raw_w == 0 {
            self.default_width
        } else {
            raw_w
        };
        let height = if raw_h == 0 {
            self.default_height
        } else {
            raw_h
        };
        let format = if raw_fmt == 0 {
            self.default_format
        } else {
            raw_fmt
        };

        let limit = self.max_buffer_count().min(NUM_BUFFER_SLOTS);
        // Oldest free buffer, else the one that leaves the screen first: the reply then waits for that
        // moment, which is what holds a guest to the display rate.
        let chosen = self
            .slots
            .iter()
            .enumerate()
            .take(limit)
            .filter_map(|(idx, slot)| {
                let ready = match slot.state {
                    BufferSlotState::Free => 0,
                    BufferSlotState::Acquired => slot.release_tick?.max(self.now_tick),
                    _ => return None,
                };
                let wait = ready.saturating_sub(self.now_tick);
                Some((wait, slot.frame_number, idx))
            })
            .min();

        let Some((wait, _, slot_idx)) = chosen else {
            out.write_i32(-1);
            out.write_flattened_object(Some(&no_fence_bytes()));
            return BinderStatus::WouldBlock;
        };

        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return BinderStatus::BadValue;
        };

        let prev_global_frame = slot.global_frame_number;
        slot.state = BufferSlotState::Dequeued;
        slot.release_tick = None;
        self.last_dequeued_global_frame = (prev_global_frame > 0).then_some(prev_global_frame);
        if wait > 0 {
            self.dequeue_ready_tick = Some(self.now_tick.saturating_add(wait));
        }

        let needs_realloc = match slot.graphic_buffer.as_deref() {
            Some(buf) => buffer_needs_reallocation(buf, width, height, format, usage),
            None => true,
        };
        let status = if needs_realloc {
            slot.request_buffer_called = false;
            slot.graphic_buffer = Some(make_synthetic_nv_graphic_buffer(
                width, height, format, usage,
            ));
            BinderStatus::BufferNeedsReallocation
        } else {
            BinderStatus::NoError
        };

        let slot_i32 = i32::try_from(slot_idx).unwrap_or(0);
        out.write_i32(slot_i32);
        out.write_flattened_object(Some(&no_fence_bytes()));
        status
    }

    fn tx_detach_buffer(&mut self, parcel: &mut InputParcel<'_>) -> BinderStatus {
        let Some(slot_idx) = parcel.read_i32().and_then(Self::slot_index) else {
            return BinderStatus::BadValue;
        };
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return BinderStatus::BadValue;
        };
        if slot.state != BufferSlotState::Dequeued || !slot.request_buffer_called {
            return BinderStatus::BadValue;
        }
        *slot = BufferSlot::default();
        BinderStatus::NoError
    }

    fn tx_queue_buffer(
        &mut self,
        parcel: &mut InputParcel<'_>,
        out: &mut OutputParcel,
    ) -> BinderStatus {
        let Some(slot_i32) = parcel.read_i32() else {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        };
        let Some(input_body) = parcel.read_flattened(QUEUE_BUFFER_INPUT_SIZE) else {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        };
        let Some(slot_idx) = Self::slot_index(slot_i32) else {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        };
        let Some(scaling_mode) = read_u32_le(input_body, 28) else {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        };
        if scaling_mode > 4 {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        }
        let timestamp = read_i64_le(input_body, 0).unwrap_or(0);
        let sticky_transform = read_u32_le(input_body, 36).unwrap_or(0);

        let valid_slot = self
            .slots
            .get(slot_idx)
            .is_some_and(|s| s.state == BufferSlotState::Dequeued && s.request_buffer_called);
        if !valid_slot {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        }

        self.sticky_transform = sticky_transform;
        self.frame_counter = self.frame_counter.saturating_add(1);
        self.queued_frames = self.queued_frames.saturating_add(1);
        self.last_presented_slot = Some(slot_i32);
        self.last_presented_frame_info = self
            .slots
            .get(slot_idx)
            .and_then(|s| s.graphic_buffer.as_deref())
            .and_then(|buf| decode_presented_frame_info(self.frame_counter, buf, input_body));

        // The frame goes on screen at the first `VSync` after the previous one had its interval, and
        // takes the previous one off it.
        let interval = normalize_swap_interval(read_i32_le(input_body, 0x2C).unwrap_or(1));
        let display_tick = self
            .now_tick
            .next_multiple_of(VSYNC_INTERVAL_TICKS)
            .max(self.next_display_tick);
        self.next_display_tick =
            display_tick.saturating_add(interval.saturating_mul(VSYNC_INTERVAL_TICKS));
        for s in &mut self.slots {
            if s.state == BufferSlotState::Acquired && s.release_tick.is_none() {
                s.release_tick = Some(display_tick);
            }
        }

        let max_count = self.max_buffer_count();
        let new_state = if max_count >= 2 {
            BufferSlotState::Acquired
        } else {
            BufferSlotState::Free
        };
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            slot.frame_number = self.frame_counter;
            slot.state = new_state;
            slot.release_tick = None;
        }
        if self.buffer_history.len() >= BUFFER_HISTORY_CAPACITY {
            let _ = self.buffer_history.pop_front();
        }
        self.buffer_history.push_back(BufferHistoryInfo {
            frame_number: self.frame_counter,
            queue_time: timestamp,
            presentation_time: timestamp,
            state: new_state,
        });

        self.write_queue_output(out);
        BinderStatus::NoError
    }

    fn tx_cancel_buffer(&mut self, parcel: &mut InputParcel<'_>) -> BinderStatus {
        let Some(slot_idx) = parcel.read_i32().and_then(Self::slot_index) else {
            return BinderStatus::BadValue;
        };
        if parcel.read_flattened(FENCE_SIZE).is_none() {
            return BinderStatus::BadValue;
        }
        if let Some(slot) = self.slots.get_mut(slot_idx)
            && slot.state == BufferSlotState::Dequeued
        {
            slot.state = BufferSlotState::Free;
        }
        BinderStatus::NoError
    }

    fn tx_query(&self, parcel: &mut InputParcel<'_>, out: &mut OutputParcel) -> BinderStatus {
        let Some(what) = parcel.read_i32() else {
            out.write_i32(0);
            return BinderStatus::BadValue;
        };
        let value = match what {
            0 | 6 => i32::try_from(self.default_width).unwrap_or(i32::MAX),
            1 | 7 => i32::try_from(self.default_height).unwrap_or(i32::MAX),
            2 => i32::try_from(self.default_format).unwrap_or(i32::MAX),
            4 | 5 => 1,
            // 3 (`NATIVE_WINDOW_MIN_UNDEQUEUED_BUFFERS`): the console's queue keeps none back. The
            // Vulkan driver adds the answer to the images a game asks for.
            3 | 8..=10 | 13 => 0,
            11 => i32::from_le_bytes(self.sticky_transform.to_le_bytes()),
            12 => i32::try_from(self.max_buffer_count()).unwrap_or(i32::MAX),
            _ => {
                out.write_i32(0);
                return BinderStatus::BadValue;
            }
        };
        out.write_i32(value);
        BinderStatus::NoError
    }

    fn tx_connect(&mut self, parcel: &mut InputParcel<'_>, out: &mut OutputParcel) -> BinderStatus {
        let (Some(_enable_listener), Some(api), Some(_producer_controlled)) =
            (parcel.read_u32(), parcel.read_i32(), parcel.read_u32())
        else {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        };
        if !(1..=4).contains(&api) || self.connected_api != 0 {
            write_zero_queue_output(out);
            return BinderStatus::BadValue;
        }
        self.connected_api = api;
        self.write_queue_output(out);
        BinderStatus::NoError
    }

    fn tx_disconnect(&mut self, parcel: &mut InputParcel<'_>) -> BinderStatus {
        let Some(api) = parcel.read_i32() else {
            return BinderStatus::BadValue;
        };
        if self.connected_api == 0 {
            return BinderStatus::NoInit;
        }
        if !(1..=4).contains(&api) || self.connected_api != api {
            return BinderStatus::BadValue;
        }
        for slot in &mut self.slots {
            slot.state = BufferSlotState::Free;
            slot.request_buffer_called = false;
            if !slot.is_preallocated {
                slot.graphic_buffer = None;
            }
        }
        self.connected_api = 0;
        BinderStatus::NoError
    }

    fn tx_set_preallocated_buffer(&mut self, parcel: &mut InputParcel<'_>) -> BinderStatus {
        let Some(slot_idx) = parcel.read_i32().and_then(Self::slot_index) else {
            return BinderStatus::BadValue;
        };
        let Some(opt_buf) = parcel.read_optional_flattened(NV_GRAPHIC_BUFFER_SIZE) else {
            return BinderStatus::BadValue;
        };
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return BinderStatus::BadValue;
        };

        *slot = BufferSlot::default();
        if let Some(buf_bytes) = opt_buf {
            let width = read_u32_le(buf_bytes, 4).unwrap_or(self.default_width);
            let height = read_u32_le(buf_bytes, 8).unwrap_or(self.default_height);
            let format = read_u32_le(buf_bytes, 16).unwrap_or(self.default_format);
            slot.graphic_buffer = Some(buf_bytes.to_vec());
            slot.is_preallocated = true;

            let prealloc_count = self.slots.iter().filter(|s| s.is_preallocated).count();
            self.override_max_buffer_count = prealloc_count;
            self.default_width = width;
            self.default_height = height;
            self.default_format = format;
        }
        BinderStatus::NoError
    }

    fn tx_get_buffer_history(
        &self,
        parcel: &mut InputParcel<'_>,
        out: &mut OutputParcel,
    ) -> BinderStatus {
        let Some(request) = parcel.read_i32() else {
            out.write_i32(BinderStatus::BadValue as i32);
            out.write_i32(0);
            return BinderStatus::NoError;
        };
        if request <= 0 {
            out.write_i32(BinderStatus::BadValue as i32);
            out.write_i32(0);
            return BinderStatus::NoError;
        }
        let req_usize = usize::try_from(request).unwrap_or(0);
        let count = req_usize.min(self.buffer_history.len());
        let count_i32 = i32::try_from(count).unwrap_or(0);
        out.write_i32(BinderStatus::NoError as i32);
        out.write_i32(count_i32);
        for entry in self.buffer_history.iter().rev().take(count) {
            out.write_bytes_aligned(&entry.encode());
        }
        BinderStatus::NoError
    }

    fn write_queue_output(&self, out: &mut OutputParcel) {
        out.write_u32(self.default_width);
        out.write_u32(self.default_height);
        out.write_u32(0);
        out.write_u32(0);
    }
}

/// Display intervals a frame stays on screen. `0` and below ask for an unlocked rate and `5` and above
/// carry a speed scale; both show one frame per interval (`Vibeden` `hardware_composer.cpp:28`).
fn normalize_swap_interval(raw: i32) -> u64 {
    u64::try_from(raw)
        .ok()
        .filter(|interval| (1..5).contains(interval))
        .unwrap_or(1)
}

fn write_zero_queue_output(out: &mut OutputParcel) {
    out.write_bytes_aligned(&[0u8; QUEUE_BUFFER_OUTPUT_SIZE]);
}

fn no_fence_bytes() -> [u8; FENCE_SIZE] {
    let mut bytes = [0u8; FENCE_SIZE];
    // num_fences = 0 at 0..4; 4 * (id = -1i32, value = 0u32) at 4..36.
    for i in 0_usize..4 {
        let off = 4usize.saturating_add(i.saturating_mul(8));
        write_bytes_at(&mut bytes, off, &(-1_i32).to_le_bytes());
    }
    bytes
}

fn decode_presented_frame_info(
    frame_number: u64,
    graphic_buffer: &[u8],
    queue_input: &[u8],
) -> Option<PresentedFrameInfo> {
    let width = read_u32_le(graphic_buffer, 0x04)?;
    let height = read_u32_le(graphic_buffer, 0x08)?;
    let raw_stride = read_u32_le(graphic_buffer, 0x0C)?;
    let stride = if raw_stride == 0 { width } else { raw_stride };
    let format = read_u32_le(graphic_buffer, 0x10)?;
    let raw_buffer_id = read_u32_le(graphic_buffer, 0x2C)?;
    let raw_handle = read_u32_le(graphic_buffer, 0x74)?;
    let buffer_handle = if raw_buffer_id != 0 {
        raw_buffer_id
    } else {
        raw_handle
    };
    let external_format = read_u32_le(graphic_buffer, 0x48)?;
    let offset = read_u32_le(graphic_buffer, 0x78)?;

    let crop = [
        read_i32_le(queue_input, 0x0C)?,
        read_i32_le(queue_input, 0x10)?,
        read_i32_le(queue_input, 0x14)?,
        read_i32_le(queue_input, 0x18)?,
    ];
    let queue_transform = read_u32_le(queue_input, 0x20)?;
    let sticky_transform = read_u32_le(queue_input, 0x24)?;
    // `INVERSE_DISPLAY` asks the compositor to undo the panel rotation, which is always zero here.
    let raw_transform = if queue_transform != 0 {
        queue_transform
    } else {
        sticky_transform
    };
    let transform = raw_transform & !TRANSFORM_INVERSE_DISPLAY;
    let num_fences =
        usize::try_from(read_u32_le(queue_input, 48).unwrap_or(0)).unwrap_or(usize::MAX);
    let mut fences = [None; MAX_ACQUIRE_FENCES];
    for (i, fence) in fences.iter_mut().enumerate().take(num_fences) {
        let at = i.saturating_mul(8).saturating_add(52);
        let id = read_i32_le(queue_input, at)?;
        let threshold = read_u32_le(queue_input, at.saturating_add(4))?;
        // A negative id is an empty slot of the list.
        *fence = u32::try_from(id).ok().map(|sp_id| (sp_id, threshold));
    }

    let raw_swap_interval = read_i32_le(queue_input, 0x2C).unwrap_or(1);
    let swap_interval = u32::try_from(normalize_swap_interval(raw_swap_interval)).unwrap_or(1);

    Some(PresentedFrameInfo {
        frame_number,
        width,
        height,
        stride,
        format,
        external_format,
        buffer_handle,
        offset,
        transform,
        crop,
        fences,
        swap_interval,
        refresh_hz: 60,
    })
}

fn make_synthetic_nv_graphic_buffer(width: u32, height: u32, format: u32, usage: u32) -> Vec<u8> {
    let mut buf = vec![0u8; NV_GRAPHIC_BUFFER_SIZE];
    write_bytes_at(&mut buf, 4, &width.to_le_bytes());
    write_bytes_at(&mut buf, 8, &height.to_le_bytes());
    write_bytes_at(&mut buf, 16, &format.to_le_bytes());
    write_bytes_at(&mut buf, 20, &usage.to_le_bytes());
    buf
}

fn buffer_needs_reallocation(buf: &[u8], width: u32, height: u32, format: u32, usage: u32) -> bool {
    let Some(buf_w) = read_u32_le(buf, 4) else {
        return true;
    };
    let Some(buf_h) = read_u32_le(buf, 8) else {
        return true;
    };
    let Some(buf_fmt) = read_u32_le(buf, 16) else {
        return true;
    };
    let Some(buf_usage) = read_u32_le(buf, 20) else {
        return true;
    };
    buf_w != width || buf_h != height || buf_fmt != format || (buf_usage & usage) != usage
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct ViDisplay {
    id: u64,
    name: &'static str,
    open_count: u32,
}

/// Display layer tracked in [`ViState`].
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct ViLayer {
    /// Unique 1-based layer identifier.
    pub id: u64,
    /// Owning display identifier.
    pub display_id: u64,
    /// Optional owning Applet Resource User ID (`Some` for managed layers, `None` for stray).
    pub owner_aruid: Option<u64>,
    /// Associated `IHOSBinderDriver` binder identifier.
    pub binder_id: i32,
    /// Whether the layer is currently open (`OpenLayer` / `CreateStrayLayer`).
    pub is_open: bool,
    /// `true` for stray layers, `false` for managed layers.
    pub is_stray: bool,
    /// Layer visibility flag (`SetLayerVisibility`).
    pub visible: bool,
    /// Layer Z-order index (`GetLayerZ` / `SetLayerZ`).
    pub z_index: i32,
}

/// Host-supplied callback invoked with the monotonic frame number whenever a guest presents
/// a frame via `IHOSBinderDriver::TransactParcel(QueueBuffer)`.
#[derive(Clone)]
struct FramePresentHook(Arc<dyn Fn(u64) + Send + Sync>);

impl std::fmt::Debug for FramePresentHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FramePresentHook(..)")
    }
}

/// Host-supplied callback invoked with decoded [`PresentedFrameInfo`] whenever a guest presents
/// a frame via `IHOSBinderDriver::TransactParcel(QueueBuffer)`.
#[derive(Clone)]
struct FramePresentInfoHook(Arc<dyn Fn(PresentedFrameInfo) + Send + Sync>);

impl std::fmt::Debug for FramePresentInfoHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FramePresentInfoHook(..)")
    }
}

/// Periodic VSync/display-release listener driven by [`ViState`] periodic ticks (used by Switch 2
/// `am::IVi2Session` buffer retirement).
pub trait ViPeriodicHook: Send + Sync {
    /// Returns the earliest pending release tick strictly after `now_tick`, if any.
    fn next_release_tick(&self, now_tick: u64) -> Option<u64>;

    /// Returns the earliest release tick strictly after `now_tick` whose GPU fence is already
    /// satisfied and whose notification event currently has a blocked guest waiter.
    fn next_ready_waited_release_tick(&self, _now_tick: u64, _kernel: &KernelState) -> Option<u64> {
        None
    }

    /// Retires buffers whose release deadline has arrived (`<= now_tick`) and signals their guest
    /// notification event on `kernel`. Returns `false` once the owning session has been dropped.
    fn advance_releases(&self, now_tick: u64, kernel: &mut KernelState) -> bool;
}

#[derive(Default)]
struct ViPeriodicHooks(Vec<Arc<dyn ViPeriodicHook>>);

impl std::fmt::Debug for ViPeriodicHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ViPeriodicHooks")
            .field(&self.0.len())
            .finish()
    }
}

/// Snapshot of Switch 2 `IVi2Session` slot queueing and retirement telemetry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Vi2SlotDiagSnapshot {
    pub slots_registered: u32,
    pub max_queued: u64,
    pub releases_total: u64,
    pub releases_with_waiter: u64,
    pub releases_by_queued: [u64; 4],
    pub releases_by_lag: [u64; 4],
    pub polls_zero_avail: u64,
}

/// Lock-free atomic counters updated by Switch 2 `IVi2Session`.
#[derive(Debug, Default, viberden_state::SaveState)]
#[state(shared)]
pub struct Vi2SlotDiagAtomics {
    slots_mask: AtomicU64,
    max_queued: AtomicU64,
    releases_total: AtomicU64,
    releases_with_waiter: AtomicU64,
    releases_by_queued: [AtomicU64; 4],
    releases_by_lag: [AtomicU64; 4],
    polls_zero_avail: AtomicU64,
}

impl Vi2SlotDiagAtomics {
    pub fn record_slot(&self, slot: usize) {
        if slot < 64 {
            self.slots_mask.fetch_or(1u64 << slot, Ordering::Relaxed);
        }
    }

    pub fn record_queued_count(&self, queued: u64) {
        self.max_queued.fetch_max(queued, Ordering::Relaxed);
    }

    pub fn record_release(&self, queued_before: usize, lag: u64, waiter_sleeping: bool) {
        self.releases_total.fetch_add(1, Ordering::Relaxed);
        if waiter_sleeping {
            self.releases_with_waiter.fetch_add(1, Ordering::Relaxed);
        }
        let q_idx = queued_before.saturating_sub(1).min(3);
        if let Some(slot) = self.releases_by_queued.get(q_idx) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
        let l_idx = usize::try_from(lag.min(3)).unwrap_or(3);
        if let Some(slot) = self.releases_by_lag.get(l_idx) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_poll_zero_avail(&self) {
        self.polls_zero_avail.fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> Vi2SlotDiagSnapshot {
        Vi2SlotDiagSnapshot {
            slots_registered: self.slots_mask.load(Ordering::Relaxed).count_ones(),
            max_queued: self.max_queued.load(Ordering::Relaxed),
            releases_total: self.releases_total.load(Ordering::Relaxed),
            releases_with_waiter: self.releases_with_waiter.load(Ordering::Relaxed),
            releases_by_queued: [
                self.releases_by_queued[0].load(Ordering::Relaxed),
                self.releases_by_queued[1].load(Ordering::Relaxed),
                self.releases_by_queued[2].load(Ordering::Relaxed),
                self.releases_by_queued[3].load(Ordering::Relaxed),
            ],
            releases_by_lag: [
                self.releases_by_lag[0].load(Ordering::Relaxed),
                self.releases_by_lag[1].load(Ordering::Relaxed),
                self.releases_by_lag[2].load(Ordering::Relaxed),
                self.releases_by_lag[3].load(Ordering::Relaxed),
            ],
            polls_zero_avail: self.polls_zero_avail.load(Ordering::Relaxed),
        }
    }
}

/// Per-session mutable state shared across `vi:u`/`vi:s`/`vi:m`, `IHOSBinderDriver`, and
/// `am::ISelfController::CreateManagedDisplayLayer`.
#[derive(Debug, viberden_state::SaveState)]
#[state(in_place)]
pub struct ViState {
    displays: BTreeMap<u64, ViDisplay>,
    layers: BTreeMap<u64, ViLayer>,
    next_layer_id: u64,
    binders: BTreeMap<i32, BinderBufferQueue>,
    next_binder_id: i32,
    total_queued_frames: u64,
    total_queued_frames_atomic: Arc<AtomicU64>,
    vsync_events: BTreeSet<KernelObjectHandle>,
    next_vsync_deadline: Option<u64>,
    vsync_interval_ticks: u64,
    #[state(
        skip,
        reason = "each display session registers itself when it is loaded"
    )]
    periodic_hooks: ViPeriodicHooks,
    #[state(skip, reason = "the window of the program")]
    frame_present_hook: Option<FramePresentHook>,
    #[state(skip, reason = "the window of the program")]
    frame_present_info_hook: Option<FramePresentInfoHook>,
    last_native_frame: Option<PresentedFrameInfo>,
    async_present_active: Arc<AtomicBool>,
    present_completed_frame: Arc<AtomicU64>,
    vi2_slot_diag: Arc<Vi2SlotDiagAtomics>,
}

/// How far the program is with the frames that a thread of it shows beside the guest.
#[derive(Debug, Clone, Default)]
pub(crate) struct FramesShown {
    beside_the_guest: Arc<AtomicBool>,
    last: Arc<AtomicU64>,
}

impl FramesShown {
    /// Whether the program does not read the memory of `frame` any more.
    pub(crate) fn has(&self, frame: u64) -> bool {
        !self.beside_the_guest.load(Ordering::Acquire) || self.last.load(Ordering::Acquire) >= frame
    }
}

/// What a binder transaction gives the guest, and when.
#[derive(Debug)]
pub struct BinderReply {
    /// The parcel.
    pub parcel: Vec<u8>,
    /// The status that is also in the parcel.
    pub status: BinderStatus,
    /// The guest must not see the reply before this tick: the buffer it got is on screen until then.
    pub not_before: Option<u64>,
    /// Nor before the program is done with this frame, which was the last one in that buffer.
    pub after_frame: Option<u64>,
}

impl Default for ViState {
    fn default() -> Self {
        Self::new()
    }
}

impl ViState {
    /// Creates a deterministic [`ViState`] pre-populated with the 5 standard Horizon OS displays.
    #[must_use]
    pub fn new() -> Self {
        let mut displays = BTreeMap::new();
        for &(id, name) in PREPOPULATED_DISPLAYS {
            displays.insert(
                id,
                ViDisplay {
                    id,
                    name,
                    open_count: 0,
                },
            );
        }
        Self {
            displays,
            layers: BTreeMap::new(),
            next_layer_id: 1,
            binders: BTreeMap::new(),
            next_binder_id: 1,
            total_queued_frames: 0,
            total_queued_frames_atomic: Arc::new(AtomicU64::new(0)),
            vsync_events: BTreeSet::new(),
            next_vsync_deadline: None,
            vsync_interval_ticks: VSYNC_INTERVAL_TICKS,
            periodic_hooks: ViPeriodicHooks::default(),
            frame_present_hook: None,
            frame_present_info_hook: None,
            last_native_frame: None,
            async_present_active: Arc::new(AtomicBool::new(false)),
            present_completed_frame: Arc::new(AtomicU64::new(0)),
            vi2_slot_diag: Arc::new(Vi2SlotDiagAtomics::default()),
        }
    }

    /// Whether a thread of the program shows the frames and reports when it is done with them.
    pub(crate) fn presents_beside_the_guest(&self) -> bool {
        self.async_present_active.load(Ordering::Acquire)
    }

    /// Registers a periodic VSync/display-release listener (e.g. Switch 2 `IVi2Session`).
    pub fn register_periodic_hook(&mut self, hook: Arc<dyn ViPeriodicHook>) {
        self.periodic_hooks.0.push(hook);
    }

    /// Clones currently registered periodic hooks so callers can invoke them without holding the
    /// `ViState` mutex.
    #[must_use]
    pub fn periodic_hooks_snapshot(&self) -> Vec<Arc<dyn ViPeriodicHook>> {
        self.periodic_hooks.0.clone()
    }

    /// Drops periodic hooks whose owning session has been closed.
    pub fn retain_periodic_hooks(
        &mut self,
        mut keep: impl FnMut(&Arc<dyn ViPeriodicHook>) -> bool,
    ) {
        self.periodic_hooks.0.retain(|h| keep(h));
    }

    /// Registers (or clears) a host callback invoked with the monotonic presented frame count
    /// whenever a guest queues a frame via `transact_binder`.
    pub fn set_frame_present_callback(&mut self, cb: Option<Arc<dyn Fn(u64) + Send + Sync>>) {
        self.frame_present_hook = cb.map(FramePresentHook);
    }

    /// Registers (or clears) a host callback invoked with decoded [`PresentedFrameInfo`]
    /// whenever a guest queues a frame via `transact_binder`.
    pub fn set_frame_present_info_callback(
        &mut self,
        cb: Option<Arc<dyn Fn(PresentedFrameInfo) + Send + Sync>>,
    ) {
        self.frame_present_info_hook = cb.map(FramePresentInfoHook);
    }

    /// Enables or disables async `PresentQueue` slot-release backpressure, returning the shared
    /// counter that the compositor/presenter thread advances after it finishes reading or presenting
    /// the backing framebuffer of a frame. It then wakes the machine with
    /// [`SyncpointNotify::bump_and_notify`](super::nvdrv::SyncpointNotify::bump_and_notify).
    pub fn set_async_present_mode(&mut self, active: bool) -> Arc<AtomicU64> {
        if active {
            self.present_completed_frame
                .store(self.total_queued_frames, Ordering::Release);
        }
        self.async_present_active.store(active, Ordering::Release);
        Arc::clone(&self.present_completed_frame)
    }

    /// The frames that the program is done with, for who has no lock on `self`.
    pub(crate) fn frames_shown(&self) -> FramesShown {
        FramesShown {
            beside_the_guest: Arc::clone(&self.async_present_active),
            last: Arc::clone(&self.present_completed_frame),
        }
    }

    /// Returns lock-free handles `(async_present_active, present_completed_frame)` used by Switch 2
    /// `IVi2Session` slot retirement to avoid releasing a framebuffer while the `PresentQueue`
    /// thread is still reading/blitting it.
    #[must_use]
    pub fn present_completion_handles(&self) -> (Arc<AtomicBool>, Arc<AtomicU64>) {
        (
            Arc::clone(&self.async_present_active),
            Arc::clone(&self.present_completed_frame),
        )
    }

    #[must_use]
    pub fn vi2_slot_diag_handle(&self) -> Arc<Vi2SlotDiagAtomics> {
        Arc::clone(&self.vi2_slot_diag)
    }

    #[must_use]
    pub fn vi2_slot_diag_snapshot(&self) -> Vi2SlotDiagSnapshot {
        self.vi2_slot_diag.snapshot()
    }

    /// Presents a Switch 2 native `IVi2Session` frame directly through `ViState`, incrementing
    /// `total_queued_frames` and firing both host present callbacks.
    pub fn present_native_frame(&mut self, mut info: PresentedFrameInfo) -> u64 {
        self.total_queued_frames = self.total_queued_frames.saturating_add(1);
        self.total_queued_frames_atomic
            .store(self.total_queued_frames, Ordering::Release);
        let frame_number = self.total_queued_frames;
        info.frame_number = frame_number;
        self.last_native_frame = Some(info);
        if let Some(hook) = &self.frame_present_hook {
            (hook.0)(frame_number);
        }
        if let Some(hook) = &self.frame_present_info_hook {
            (hook.0)(info);
        }
        frame_number
    }

    /// Returns the most recent frame presented via Switch 2 `IVi2Session::present_native_frame`.
    #[must_use]
    pub const fn last_native_frame(&self) -> Option<PresentedFrameInfo> {
        self.last_native_frame
    }

    /// Opens a display by canonical name (`"Default"`, `"External"`, `"Edid"`, `"Internal"`,
    /// `"Null"`), returning its `display_id` or `VI_OPERATION_FAILED`.
    pub fn open_display(&mut self, name: &str) -> Result<u64, ResultCode> {
        for display in self.displays.values_mut() {
            if display.name == name {
                display.open_count = display.open_count.saturating_add(1);
                return Ok(display.id);
            }
        }
        Err(ResultCode::VI_OPERATION_FAILED)
    }

    /// Closes an open display by `display_id`, returning `VI_NOT_FOUND` if unknown.
    pub fn close_display(&mut self, display_id: u64) -> Result<(), ResultCode> {
        let display = self
            .displays
            .get_mut(&display_id)
            .ok_or(ResultCode::VI_NOT_FOUND)?;
        display.open_count = display.open_count.saturating_sub(1);
        Ok(())
    }

    /// Returns `true` if `display_id` exists in the display table.
    #[must_use]
    pub fn has_display(&self, display_id: u64) -> bool {
        self.displays.contains_key(&display_id)
    }

    /// Creates a managed layer on `display_id` owned by `owner_aruid` and returns its `layer_id`.
    pub fn create_managed_layer(
        &mut self,
        display_id: u64,
        owner_aruid: u64,
    ) -> Result<u64, ResultCode> {
        if !self.has_display(display_id) {
            return Err(ResultCode::VI_NOT_FOUND);
        }
        let layer_id = self.alloc_layer_id()?;
        let binder_id = self.alloc_binder_id()?;
        self.binders.insert(binder_id, BinderBufferQueue::new());
        self.layers.insert(
            layer_id,
            ViLayer {
                id: layer_id,
                display_id,
                owner_aruid: Some(owner_aruid),
                binder_id,
                is_open: false,
                is_stray: false,
                visible: true,
                z_index: 0,
            },
        );
        Ok(layer_id)
    }

    /// Destroys a managed layer and its associated binder queue.
    pub fn destroy_managed_layer(&mut self, layer_id: u64) -> Result<(), ResultCode> {
        let is_managed = self.layers.get(&layer_id).is_some_and(|l| !l.is_stray);
        if !is_managed {
            return Err(ResultCode::VI_NOT_FOUND);
        }
        if let Some(layer) = self.layers.remove(&layer_id) {
            self.binders.remove(&layer.binder_id);
        }
        Ok(())
    }

    /// Opens an existing layer on `display_name` for `aruid` and returns its `binder_id`.
    pub fn open_layer(
        &mut self,
        display_name: &str,
        layer_id: u64,
        aruid: u64,
    ) -> Result<i32, ResultCode> {
        let display_id = self.open_display(display_name)?;
        let layer = self
            .layers
            .get_mut(&layer_id)
            .ok_or(ResultCode::VI_NOT_FOUND)?;
        if layer.display_id != display_id {
            return Err(ResultCode::VI_NOT_FOUND);
        }
        if let Some(owner) = layer.owner_aruid
            && owner != 0
            && aruid != 0
            && owner != aruid
        {
            return Err(ResultCode::VI_PERMISSION_DENIED);
        }
        layer.is_open = true;
        Ok(layer.binder_id)
    }

    /// Closes an open layer without destroying it.
    pub fn close_layer(&mut self, layer_id: u64) -> Result<(), ResultCode> {
        let layer = self
            .layers
            .get_mut(&layer_id)
            .ok_or(ResultCode::VI_NOT_FOUND)?;
        layer.is_open = false;
        Ok(())
    }

    /// Creates a stray layer on `display_id` and returns `(layer_id, binder_id)`.
    pub fn create_stray_layer(&mut self, display_id: u64) -> Result<(u64, i32), ResultCode> {
        if !self.has_display(display_id) {
            return Err(ResultCode::VI_NOT_FOUND);
        }
        let layer_id = self.alloc_layer_id()?;
        let binder_id = self.alloc_binder_id()?;
        self.binders.insert(binder_id, BinderBufferQueue::new());
        self.layers.insert(
            layer_id,
            ViLayer {
                id: layer_id,
                display_id,
                owner_aruid: None,
                binder_id,
                is_open: true,
                is_stray: true,
                visible: true,
                z_index: 0,
            },
        );
        Ok((layer_id, binder_id))
    }

    /// Destroys a stray layer and its associated binder queue.
    pub fn destroy_stray_layer(&mut self, layer_id: u64) -> Result<(), ResultCode> {
        let is_stray = self.layers.get(&layer_id).is_some_and(|l| l.is_stray);
        if !is_stray {
            return Err(ResultCode::VI_NOT_FOUND);
        }
        if let Some(layer) = self.layers.remove(&layer_id) {
            self.binders.remove(&layer.binder_id);
        }
        Ok(())
    }

    /// Updates layer visibility (`SetLayerVisibility`).
    pub fn set_layer_visibility(&mut self, layer_id: u64, visible: bool) -> Result<(), ResultCode> {
        let layer = self
            .layers
            .get_mut(&layer_id)
            .ok_or(ResultCode::VI_NOT_FOUND)?;
        layer.visible = visible;
        Ok(())
    }

    /// Updates layer Z-order (`SetLayerZ`).
    pub fn set_layer_z(&mut self, layer_id: u64, z: i32) -> Result<(), ResultCode> {
        let layer = self
            .layers
            .get_mut(&layer_id)
            .ok_or(ResultCode::VI_NOT_FOUND)?;
        layer.z_index = z;
        Ok(())
    }

    /// Queries layer Z-order (`GetLayerZ`).
    pub fn get_layer_z(&self, layer_id: u64) -> Result<i32, ResultCode> {
        let layer = self.layers.get(&layer_id).ok_or(ResultCode::VI_NOT_FOUND)?;
        Ok(layer.z_index)
    }

    /// Returns `true` if `binder_id` exists in the binder table.
    #[must_use]
    pub fn has_binder(&self, binder_id: i32) -> bool {
        self.binders.contains_key(&binder_id)
    }

    /// Returns a shared reference to a [`BinderBufferQueue`], if present.
    #[must_use]
    pub fn binder(&self, binder_id: i32) -> Option<&BinderBufferQueue> {
        self.binders.get(&binder_id)
    }

    /// Returns a mutable reference to a [`BinderBufferQueue`], if present.
    pub fn binder_mut(&mut self, binder_id: i32) -> Option<&mut BinderBufferQueue> {
        self.binders.get_mut(&binder_id)
    }

    /// Returns a shared reference to a [`ViLayer`], if present.
    #[must_use]
    pub fn layer(&self, layer_id: u64) -> Option<&ViLayer> {
        self.layers.get(&layer_id)
    }

    /// Returns the number of live layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns the number of live binder queues.
    #[must_use]
    pub fn binder_count(&self) -> usize {
        self.binders.len()
    }

    /// Returns the monotonic count of frames queued across all layers in this session
    /// (preserved even after layers are destroyed).
    #[must_use]
    pub const fn total_queued_frames(&self) -> u64 {
        self.total_queued_frames
    }

    /// Returns a lock-free atomic mirror of [`Self::total_queued_frames`] for hot-path observers.
    #[must_use]
    pub fn total_queued_frames_atomic(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.total_queued_frames_atomic)
    }

    /// [`Self::transact_binder_at`] for a caller that does not follow the display clock.
    pub fn transact_binder(
        &mut self,
        binder_id: i32,
        code: u32,
        parcel_data: &[u8],
    ) -> Option<(Vec<u8>, BinderStatus)> {
        self.transact_binder_at(binder_id, code, parcel_data, 0)
            .map(|reply| (reply.parcel, reply.status))
    }

    /// Dispatches a binder parcel transaction on `binder_id`, updating `total_queued_frames`
    /// whenever a frame is queued.
    pub fn transact_binder_at(
        &mut self,
        binder_id: i32,
        code: u32,
        parcel_data: &[u8],
        now_tick: u64,
    ) -> Option<BinderReply> {
        let binder = self.binders.get_mut(&binder_id)?;
        binder.now_tick = now_tick;
        let before = binder.queued_frames();
        let (parcel, status) = binder.transact_with_status(code, parcel_data);
        let not_before = binder.dequeue_ready_tick.take();
        let after_frame = binder.last_dequeued_global_frame.take();
        let delta = binder.queued_frames().saturating_sub(before);
        let presented_info = binder.last_presented_frame_info();
        self.total_queued_frames = self.total_queued_frames.saturating_add(delta);
        if delta > 0 {
            if let Some(slot_i32) = binder.last_presented_slot()
                && let Some(idx) = BinderBufferQueue::slot_index(slot_i32)
                && let Some(slot) = binder.slots.get_mut(idx)
            {
                slot.global_frame_number = self.total_queued_frames;
            }
            self.total_queued_frames_atomic
                .store(self.total_queued_frames, Ordering::Release);
            if let Some(hook) = &self.frame_present_hook {
                (hook.0)(self.total_queued_frames);
            }
            if let Some(hook) = &self.frame_present_info_hook
                && let Some(mut info) = presented_info
            {
                info.frame_number = self.total_queued_frames;
                (hook.0)(info);
            }
        }
        Some(BinderReply {
            parcel,
            status,
            not_before,
            after_frame,
        })
    }

    /// Registers a display `VSync` event handle for periodic 60 Hz signaling, arming the first
    /// deadline at `now_tick + vsync_interval_ticks` if no deadline is currently pending.
    pub fn register_vsync_event(&mut self, handle: KernelObjectHandle, now_tick: u64) {
        self.vsync_events.insert(handle);
        if self.next_vsync_deadline.is_none() {
            self.next_vsync_deadline = Some(now_tick.saturating_add(self.vsync_interval_ticks));
        }
    }

    /// Registers a display `VSync` event handle using the platform generic timer frequency
    /// (`CNTFRQ_EL0`) so 60 Hz pacing matches both Switch 1 (`19.2 MHz`) and Switch 2 (`31.25 MHz`).
    pub fn register_vsync_event_with_cntfrq(
        &mut self,
        handle: KernelObjectHandle,
        now_tick: u64,
        cntfrq_hz: u32,
    ) {
        let interval = u64::from(cntfrq_hz)
            .checked_div(60)
            .unwrap_or(VSYNC_INTERVAL_TICKS)
            .max(1);
        self.vsync_interval_ticks = interval;
        self.register_vsync_event(handle, now_tick);
    }

    /// Unregisters a display `VSync` event handle and clears the pending deadline if none remain.
    pub fn unregister_vsync_event(&mut self, handle: KernelObjectHandle) {
        self.vsync_events.remove(&handle);
        if self.vsync_events.is_empty() {
            self.next_vsync_deadline = None;
        }
    }

    /// Returns the next 60 Hz `VSync` tick deadline when at least one `VSync` event is registered.
    #[must_use]
    pub fn next_vsync_tick(&self, now_tick: u64) -> Option<u64> {
        if self.vsync_events.is_empty() {
            return None;
        }
        Some(
            self.next_vsync_deadline
                .unwrap_or_else(|| now_tick.saturating_add(self.vsync_interval_ticks)),
        )
    }

    /// Returns the next 60 Hz `VSync` tick deadline only if a guest thread is currently blocked in
    /// `WaitSynchronization` on one of the registered `VSync` events.
    #[must_use]
    pub fn next_waited_vsync_tick(&self, now_tick: u64, kernel: &KernelState) -> Option<u64> {
        if !self
            .vsync_events
            .iter()
            .any(|&h| kernel.event_has_waiter(h))
        {
            return None;
        }
        self.next_vsync_tick(now_tick)
    }

    /// Signals all registered `VSync` events whenever `now_tick` reaches or passes the next `VSync`
    /// deadline, advancing the deadline to the next 60 Hz boundary strictly after `now_tick`.
    pub fn signal_due_vsync_events(&mut self, now_tick: u64, kernel: &mut KernelState) -> usize {
        let interval = u64::from(kernel.platform().cntfrq_hz)
            .checked_div(60)
            .unwrap_or(VSYNC_INTERVAL_TICKS)
            .max(1);
        self.vsync_interval_ticks = interval;
        if self.vsync_events.is_empty() {
            self.next_vsync_deadline = None;
            return 0;
        }
        let deadline = self
            .next_vsync_deadline
            .unwrap_or_else(|| now_tick.saturating_add(interval));
        if now_tick < deadline {
            self.next_vsync_deadline = Some(deadline);
            return 0;
        }
        let mut signaled = 0usize;
        for &handle in &self.vsync_events {
            if kernel.signal_event_object(handle).is_ok() {
                signaled = signaled.saturating_add(1);
            }
        }
        let elapsed = now_tick.saturating_sub(deadline);
        let steps = elapsed.checked_div(interval).unwrap_or(0).saturating_add(1);
        self.next_vsync_deadline = Some(deadline.saturating_add(steps.saturating_mul(interval)));
        signaled
    }

    fn alloc_layer_id(&mut self) -> Result<u64, ResultCode> {
        let id = self.next_layer_id;
        self.next_layer_id = self
            .next_layer_id
            .checked_add(1)
            .ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        Ok(id)
    }

    fn alloc_binder_id(&mut self) -> Result<i32, ResultCode> {
        let id = self.next_binder_id;
        self.next_binder_id = self
            .next_binder_id
            .checked_add(1)
            .ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        Ok(id)
    }
}

/// Static command table for `vi::IApplicationRootService` (`vi:u`).
pub const VI_APPLICATION_ROOT_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetDisplayService",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `vi::ISystemRootService` (`vi:s`).
pub const VI_SYSTEM_ROOT_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 1,
    name: "GetDisplayService",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `vi::IManagerRootService` (`vi:m`).
pub const VI_MANAGER_ROOT_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 2,
    name: "GetDisplayService",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `vi::IApplicationDisplayService`.
pub const APPLICATION_DISPLAY_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 100,
        name: "GetRelayService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "GetSystemDisplayService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "GetManagerDisplayService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "GetIndirectDisplayTransactionService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1000,
        name: "ListDisplays",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1010,
        name: "OpenDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1011,
        name: "OpenDefaultDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1020,
        name: "CloseDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1101,
        name: "SetDisplayEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1102,
        name: "GetDisplayResolution",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2020,
        name: "OpenLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2021,
        name: "CloseLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2030,
        name: "CreateStrayLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2031,
        name: "DestroyStrayLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2101,
        name: "SetLayerScalingMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2102,
        name: "ConvertScalingMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2460,
        name: "GetIndirectLayerImageRequiredMemoryInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5202,
        name: "GetDisplayVsyncEvent",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `vi::ISystemDisplayService`.
pub const SYSTEM_DISPLAY_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 2204,
        name: "GetLayerZ",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2205,
        name: "SetLayerZ",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2207,
        name: "SetLayerVisibility",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3000,
        name: "ListDisplayModes",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3200,
        name: "GetDisplayMode",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `vi::IManagerDisplayService`.
pub const MANAGER_DISPLAY_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 2010,
        name: "CreateManagedLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2011,
        name: "DestroyManagedLayer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6000,
        name: "AddToLayerStack",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6002,
        name: "SetLayerVisibility",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `nvnflinger::IHOSBinderDriver`.
pub const HOS_BINDER_DRIVER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "TransactParcel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "AdjustRefcount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetNativeHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "TransactParcelAuto",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `vi:u` / `vi:s` / `vi:m` root service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct ViRootService {
    permission: ViPermission,
    state: Arc<Mutex<ViState>>,
}

impl ViRootService {
    /// Creates a `vi:*` root service with a fresh per-session [`ViState`].
    #[must_use]
    pub fn new(permission: ViPermission) -> Self {
        Self::with_state(permission, Arc::new(Mutex::new(ViState::new())))
    }

    /// Creates a `vi:*` root service sharing `state` across the session.
    #[must_use]
    pub const fn with_state(permission: ViPermission, state: Arc<Mutex<ViState>>) -> Self {
        Self { permission, state }
    }
}

impl ServiceHandler for ViRootService {
    crate::ipc::saved_service!(ViRootService);

    fn service_name(&self) -> &'static str {
        self.permission.service_name()
    }

    fn interface_name(&self) -> &'static str {
        self.permission.interface_name()
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        match self.permission {
            ViPermission::User => VI_APPLICATION_ROOT_COMMANDS,
            ViPermission::System => VI_SYSTEM_ROOT_COMMANDS,
            ViPermission::Manager => VI_MANAGER_ROOT_COMMANDS,
        }
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == self.permission.get_display_service_cmd_id() {
            let Some(raw_policy) = read_u32_le(req.raw_in, 0) else {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            };
            let Some(policy) = ViPolicy::from_raw(raw_policy) else {
                return IpcResponse::err(ResultCode::VI_PERMISSION_DENIED);
            };
            if !self.permission.allows_policy(policy) {
                return IpcResponse::err(ResultCode::VI_PERMISSION_DENIED);
            }
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    ApplicationDisplayService::new(
                        self.permission.service_name(),
                        Arc::clone(&self.state),
                    ),
                ))],
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `vi::IApplicationDisplayService` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct ApplicationDisplayService {
    service: &'static str,
    state: Arc<Mutex<ViState>>,
    open_layers: BTreeSet<u64>,
    stray_layers: BTreeSet<u64>,
    vsync_events: BTreeMap<u64, KernelObjectHandle>,
}

impl ApplicationDisplayService {
    /// Creates a `vi::IApplicationDisplayService` bound to `service` and `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<ViState>>) -> Self {
        Self {
            service,
            state,
            open_layers: BTreeSet::new(),
            stray_layers: BTreeSet::new(),
            vsync_events: BTreeMap::new(),
        }
    }

    fn handle_list_displays(req: &IpcRequest<'_>) -> IpcResponse {
        let cap = req.buffer_b_lens.first().copied().unwrap_or(0);
        if cap >= DISPLAY_INFO_SIZE {
            let mut info = vec![0u8; DISPLAY_INFO_SIZE];
            write_bytes_at(&mut info, 0, b"Default");
            if let Some(slot) = info.get_mut(0x40) {
                *slot = 1;
            }
            write_bytes_at(&mut info, 0x48, &1_u64.to_le_bytes());
            write_bytes_at(
                &mut info,
                0x50,
                &u64::from(DisplayResolution::DockedWidth as u32).to_le_bytes(),
            );
            write_bytes_at(
                &mut info,
                0x58,
                &u64::from(DisplayResolution::DockedHeight as u32).to_le_bytes(),
            );
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: 1_u64.to_le_bytes().to_vec(),
                out_buffers_b: vec![(0, info)],
                out_buffers_c: Vec::new(),
                out_objects: Vec::new(),
                always_move_handles: false,
            }
        } else {
            IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
        }
    }

    fn handle_open_display(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(name_bytes) = req.raw_in.get(0..DISPLAY_NAME_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(name) = decode_cstr(name_bytes) else {
            return IpcResponse::err(ResultCode::VI_OPERATION_FAILED);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match guard.open_display(name) {
            Ok(display_id) => IpcResponse::ok_raw(display_id.to_le_bytes().to_vec()),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_open_default_display(&self) -> IpcResponse {
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match guard.open_display("Default") {
            Ok(display_id) => IpcResponse::ok_raw(display_id.to_le_bytes().to_vec()),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_close_display(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(display_id) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match guard.close_display(display_id) {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_open_layer(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(name_bytes) = req.raw_in.get(0..DISPLAY_NAME_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(layer_id) = read_u64_le(req.raw_in, 64) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let aruid = match req.caller_pid {
            Some(pid) => pid,
            None => match read_u64_le(req.raw_in, 72) {
                Some(v) => v,
                None => return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE),
            },
        };
        let Some(name) = decode_cstr(name_bytes) else {
            return IpcResponse::err(ResultCode::VI_OPERATION_FAILED);
        };

        let binder_id = {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            match guard.open_layer(name, layer_id, aruid) {
                Ok(id) => id,
                Err(rc) => return IpcResponse::err(rc),
            }
        };

        self.open_layers.insert(layer_id);

        let parcel = OutputParcel::write_interface_native_window(binder_id);
        let parcel_size = u64::try_from(parcel.len()).unwrap_or(0);
        let out_buffers_b = clamp_b_buffer(req, parcel);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: parcel_size.to_le_bytes().to_vec(),
            out_buffers_b,
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_close_layer(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(layer_id) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.open_layers.remove(&layer_id) {
            return IpcResponse::err(ResultCode::VI_NOT_FOUND);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match guard.close_layer(layer_id) {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_create_stray_layer(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(_flags) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(display_id) = read_u64_le(req.raw_in, 8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        let (layer_id, binder_id) = {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            match guard.create_stray_layer(display_id) {
                Ok(pair) => pair,
                Err(rc) => return IpcResponse::err(rc),
            }
        };

        self.stray_layers.insert(layer_id);

        let parcel = OutputParcel::write_interface_native_window(binder_id);
        let parcel_size = u64::try_from(parcel.len()).unwrap_or(0);
        let mut raw_out = Vec::with_capacity(16);
        raw_out.extend_from_slice(&layer_id.to_le_bytes());
        raw_out.extend_from_slice(&parcel_size.to_le_bytes());
        let out_buffers_b = clamp_b_buffer(req, parcel);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b,
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_destroy_stray_layer(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(layer_id) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.stray_layers.remove(&layer_id) {
            return IpcResponse::err(ResultCode::VI_NOT_FOUND);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match guard.destroy_stray_layer(layer_id) {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_get_display_vsync_event(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(display_id) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let exists = {
            let Ok(guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.has_display(display_id)
        };
        if !exists {
            return IpcResponse::err(ResultCode::VI_NOT_FOUND);
        }
        if self.vsync_events.contains_key(&display_id) {
            return IpcResponse::err(ResultCode::VI_PERMISSION_DENIED);
        }
        let obj_h = match ctx.create_owned_event(true) {
            Ok(h) => h,
            Err(rc) => return IpcResponse::err(rc),
        };
        self.vsync_events.insert(display_id, obj_h);
        let now_tick = ctx.system_tick();
        if let Ok(mut guard) = self.state.lock() {
            guard.register_vsync_event(obj_h, now_tick);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(obj_h)],
            always_move_handles: false,
        }
    }

    fn handle_get_indirect_layer_image_required_memory_info(req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(width), Some(height)) = (read_i64_le(req.raw_in, 0), read_i64_le(req.raw_in, 8))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(size) = compute_indirect_layer_image_size(width, height) else {
            return IpcResponse::err(ResultCode::VI_OPERATION_FAILED);
        };
        let mut raw_out = Vec::with_capacity(16);
        raw_out.extend_from_slice(&size.to_le_bytes());
        raw_out.extend_from_slice(&INDIRECT_LAYER_IMAGE_ALIGNMENT.to_le_bytes());
        IpcResponse::ok_raw(raw_out)
    }
}

fn compute_indirect_layer_image_size(width: i64, height: i64) -> Option<i64> {
    if width <= 0 || height <= 0 {
        return None;
    }
    let w = u64::try_from(width).ok()?;
    let h = u64::try_from(height).ok()?;
    let texture_size = w.checked_mul(h)?.checked_mul(4)?;
    let rounded_up = texture_size
        .checked_add(INDIRECT_LAYER_IMAGE_GRANULARITY.saturating_sub(1))?
        / INDIRECT_LAYER_IMAGE_GRANULARITY;
    let total = rounded_up.checked_mul(INDIRECT_LAYER_IMAGE_GRANULARITY)?;
    i64::try_from(total).ok()
}

impl ServiceHandler for ApplicationDisplayService {
    crate::ipc::saved_service!(ApplicationDisplayService);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "vi::IApplicationDisplayService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        APPLICATION_DISPLAY_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            100 | 103 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(HosBinderDriver::new(
                    self.service,
                    Arc::clone(&self.state),
                )))],
                always_move_handles: false,
            },
            101 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(SystemDisplayService::new(
                    self.service,
                    Arc::clone(&self.state),
                )))],
                always_move_handles: false,
            },
            102 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(ManagerDisplayService::new(
                    self.service,
                    Arc::clone(&self.state),
                )))],
                always_move_handles: false,
            },
            1000 => Self::handle_list_displays(req),
            1010 => self.handle_open_display(req),
            1011 => self.handle_open_default_display(),
            1020 => self.handle_close_display(req),
            1101 => {
                if read_u32_le(req.raw_in, 0).is_none() || read_u64_le(req.raw_in, 8).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            1102 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let mut raw_out = Vec::with_capacity(16);
                raw_out.extend_from_slice(
                    &i64::from(DisplayResolution::UndockedWidth as u32).to_le_bytes(),
                );
                raw_out.extend_from_slice(
                    &i64::from(DisplayResolution::UndockedHeight as u32).to_le_bytes(),
                );
                IpcResponse::ok_raw(raw_out)
            }
            2020 => self.handle_open_layer(req),
            2021 => self.handle_close_layer(req),
            2030 => self.handle_create_stray_layer(req),
            2031 => self.handle_destroy_stray_layer(req),
            2101 => {
                let Some(raw_mode) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if read_u64_le(req.raw_in, 8).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Some(mode) = NintendoScaleMode::from_raw(raw_mode) else {
                    return IpcResponse::err(ResultCode::VI_OPERATION_FAILED);
                };
                match mode {
                    NintendoScaleMode::ScaleToWindow | NintendoScaleMode::PreserveAspectRatio => {
                        IpcResponse::ok()
                    }
                    NintendoScaleMode::None
                    | NintendoScaleMode::Freeze
                    | NintendoScaleMode::ScaleAndCrop => {
                        IpcResponse::err(ResultCode::VI_NOT_SUPPORTED)
                    }
                }
            }
            2102 => {
                let Some(raw_mode) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(mode) = NintendoScaleMode::from_raw(raw_mode) else {
                    return IpcResponse::err(ResultCode::VI_OPERATION_FAILED);
                };
                let converted = mode.convert() as u64;
                IpcResponse::ok_raw(converted.to_le_bytes().to_vec())
            }
            2460 => Self::handle_get_indirect_layer_image_required_memory_info(req),
            5202 => self.handle_get_display_vsync_event(ctx, req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        let events = std::mem::take(&mut self.vsync_events);
        if let Ok(mut guard) = self.state.lock() {
            for &obj_h in events.values() {
                guard.unregister_vsync_event(obj_h);
            }
        }
        for (_, obj_h) in events {
            let _ = ctx.release_service_ref(obj_h);
        }
        let open_layers = std::mem::take(&mut self.open_layers);
        let stray_layers = std::mem::take(&mut self.stray_layers);
        if let Ok(mut guard) = self.state.lock() {
            for layer_id in open_layers {
                let _ = guard.close_layer(layer_id);
            }
            for layer_id in stray_layers {
                let _ = guard.destroy_stray_layer(layer_id);
            }
        }
    }
}

/// Horizon OS `vi::ISystemDisplayService` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct SystemDisplayService {
    service: &'static str,
    state: Arc<Mutex<ViState>>,
}

impl SystemDisplayService {
    /// Creates a `vi::ISystemDisplayService` bound to `service` and `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<ViState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for SystemDisplayService {
    crate::ipc::saved_service!(SystemDisplayService);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "vi::ISystemDisplayService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SYSTEM_DISPLAY_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            2204 => {
                let Some(layer_id) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.get_layer_z(layer_id) {
                    Ok(z) => IpcResponse::ok_raw(i64::from(z).to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            2205 => {
                let Some(layer_id) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(z) = read_i32_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.set_layer_z(layer_id, z) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            2207 => {
                let Some(&visible) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(layer_id) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.set_layer_visibility(layer_id, visible != 0) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            3000 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let cap = req.buffer_b_lens.first().copied().unwrap_or(0);
                if cap >= DISPLAY_MODE_SIZE {
                    let mode = encode_display_mode(
                        DisplayResolution::DockedWidth as u32,
                        DisplayResolution::DockedHeight as u32,
                        60.0,
                    );
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: 1_u64.to_le_bytes().to_vec(),
                        out_buffers_b: vec![(0, mode)],
                        out_buffers_c: Vec::new(),
                        out_objects: Vec::new(),
                        always_move_handles: false,
                    }
                } else {
                    IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
                }
            }
            3200 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok_raw(encode_display_mode(
                    DisplayResolution::UndockedWidth as u32,
                    DisplayResolution::UndockedHeight as u32,
                    60.0,
                ))
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `vi::IManagerDisplayService` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct ManagerDisplayService {
    service: &'static str,
    state: Arc<Mutex<ViState>>,
}

impl ManagerDisplayService {
    /// Creates a `vi::IManagerDisplayService` bound to `service` and `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<ViState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for ManagerDisplayService {
    crate::ipc::saved_service!(ManagerDisplayService);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "vi::IManagerDisplayService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        MANAGER_DISPLAY_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            2010 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Some(display_id) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(aruid) = read_u64_le(req.raw_in, 16) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.create_managed_layer(display_id, aruid) {
                    Ok(layer_id) => IpcResponse::ok_raw(layer_id.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            2011 => {
                let Some(layer_id) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.destroy_managed_layer(layer_id) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            6000 => {
                if read_u32_le(req.raw_in, 0).is_none() || read_u64_le(req.raw_in, 8).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            6002 => {
                let Some(&visible) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(layer_id) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.set_layer_visibility(layer_id, visible != 0) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nvnflinger::IHOSBinderDriver` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct HosBinderDriver {
    service: &'static str,
    state: Arc<Mutex<ViState>>,
    native_events: BTreeMap<(i32, u32), KernelObjectHandle>,
}

impl HosBinderDriver {
    /// Creates an `nvnflinger::IHOSBinderDriver` bound to `service` and `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<ViState>>) -> Self {
        Self {
            service,
            state,
            native_events: BTreeMap::new(),
        }
    }

    fn handle_transact(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        auto_select: bool,
    ) -> IpcResponse {
        self.handle_transact_inner(Some(ctx), req, auto_select)
    }

    fn handle_transact_inner(
        &self,
        ctx: Option<&mut IpcContext<'_>>,
        req: &IpcRequest<'_>,
        auto_select: bool,
    ) -> IpcResponse {
        let (Some(binder_id), Some(code), Some(_flags)) = (
            read_i32_le(req.raw_in, 0),
            read_u32_le(req.raw_in, 4),
            read_u32_le(req.raw_in, 8),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        let in_parcel: &[u8] = if auto_select {
            req.buffers_a
                .first()
                .filter(|b| !b.is_empty())
                .or_else(|| req.buffers_x.first())
                .map_or(&[], Vec::as_slice)
        } else {
            req.buffers_a.first().map_or(&[], Vec::as_slice)
        };

        let now_tick = ctx.as_ref().map_or(0, |ctx| ctx.system_tick());
        let (out, shown) = {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            let Some(out) = guard.transact_binder_at(binder_id, code, in_parcel, now_tick) else {
                return IpcResponse::ok();
            };
            (out, guard.frames_shown())
        };
        let reply = out.parcel;
        if let Some(ctx) = ctx {
            if out.status == BinderStatus::InvalidOperation {
                ctx.record_binder_unimplemented(code, req);
            }
            if let Some(tick) = out.not_before {
                ctx.delay_reply_until(tick);
            }
            if let Some(frame) = out.after_frame {
                ctx.delay_reply_until_shown(frame, shown);
            }
        }

        let mut out_buffers_b = Vec::new();
        let mut out_buffers_c = Vec::new();
        if auto_select {
            let b_cap = req.buffer_b_lens.first().copied().unwrap_or(0);
            let c_cap = req.buffer_c_lens.first().copied().unwrap_or(0);
            if b_cap > 0 {
                let mut clamped = reply;
                clamped.truncate(b_cap);
                out_buffers_b.push((0, clamped));
            } else if c_cap > 0 {
                let mut clamped = reply;
                clamped.truncate(c_cap);
                out_buffers_c.push((0, clamped));
            }
        } else {
            out_buffers_b = clamp_b_buffer(req, reply);
        }

        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b,
            out_buffers_c,
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_adjust_refcount(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(binder_id), Some(addval), Some(ref_type)) = (
            read_i32_le(req.raw_in, 0),
            read_i32_le(req.raw_in, 4),
            read_i32_le(req.raw_in, 8),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if ref_type != 0 && ref_type != 1 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if let Some(binder) = guard.binder_mut(binder_id) {
            binder.adjust_refcount(addval, ref_type == 1);
        }
        IpcResponse::ok()
    }

    fn handle_get_native_handle(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let (Some(binder_id), Some(type_id)) =
            (read_i32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        let exists = {
            let Ok(guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            guard.has_binder(binder_id)
        };
        if !exists {
            return IpcResponse::err(ResultCode::VI_NOT_FOUND);
        }

        let key = (binder_id, type_id);
        let obj_h = if let Some(&existing) = self.native_events.get(&key) {
            existing
        } else {
            match ctx.create_owned_event(true) {
                Ok(h) => {
                    self.native_events.insert(key, h);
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
            out_objects: vec![OutObject::CopyHandle(obj_h)],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for HosBinderDriver {
    crate::ipc::saved_service!(HosBinderDriver);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "nvnflinger::IHOSBinderDriver"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HOS_BINDER_DRIVER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_transact(ctx, req, false),
            1 => self.handle_adjust_refcount(req),
            2 => self.handle_get_native_handle(ctx, req),
            3 => self.handle_transact(ctx, req, true),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        let events = std::mem::take(&mut self.native_events);
        for (_, obj_h) in events {
            let _ = ctx.release_service_ref(obj_h);
        }
    }
}

fn clamp_b_buffer(req: &IpcRequest<'_>, mut payload: Vec<u8>) -> Vec<(usize, Vec<u8>)> {
    let cap = req.buffer_b_lens.first().copied().unwrap_or(0);
    if cap == 0 {
        return Vec::new();
    }
    payload.truncate(cap);
    vec![(0, payload)]
}

fn encode_display_mode(width: u32, height: u32, refresh_rate: f32) -> Vec<u8> {
    let mut buf = Vec::with_capacity(DISPLAY_MODE_SIZE);
    buf.extend_from_slice(&width.to_le_bytes());
    buf.extend_from_slice(&height.to_le_bytes());
    buf.extend_from_slice(&refresh_rate.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf
}

fn decode_cstr(bytes: &[u8]) -> Option<&str> {
    let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let slice = bytes.get(..nul_pos)?;
    std::str::from_utf8(slice).ok()
}

const fn align_up_4(n: usize) -> Option<usize> {
    match n.checked_add(3) {
        Some(v) => Some(v & !3),
        None => None,
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    let end = offset.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(i32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn read_i64_le(bytes: &[u8], offset: usize) -> Option<i64> {
    let end = offset.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

fn write_bytes_at(dst: &mut [u8], offset: usize, src: &[u8]) {
    if let Some(end) = offset.checked_add(src.len())
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(src);
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "unit tests for vi and IHOSBinderDriver services"
)]
mod tests {
    use std::sync::{Arc, Mutex};

    use viberden_hw_spec::{PlatformFacts, hos_catalog};

    use super::*;
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX};
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::kernel_objects::ThreadState;
    use crate::services::test_harness::{
        BUF_A0_VA, BUF_B0_VA, BUF_C0_VA, BUF_X0_VA, MockGuestMem, build_cmif_req, make_kernel,
        open_direct_session, resolve_move_session, send_cmif, start_thread,
    };

    /// Builds an Android `InputParcel` carrying an ASCII interface token (`"android.gui.IGraphicBufferProducer"`)
    /// followed by `body` bytes.
    fn build_input_parcel(body: &[u8]) -> Vec<u8> {
        let token = "android.gui.IGraphicBufferProducer";
        let mut data = Vec::new();
        data.extend_from_slice(&0x100_u32.to_le_bytes()); // unknown
        let len_u32 = u32::try_from(token.len()).expect("token len");
        data.extend_from_slice(&len_u32.to_le_bytes());
        for ch in token.encode_utf16() {
            data.extend_from_slice(&ch.to_le_bytes());
        }
        data.extend_from_slice(&0_u16.to_le_bytes()); // NUL terminator
        while data.len() % 4 != 0 {
            data.push(0);
        }
        data.extend_from_slice(body);
        while data.len() % 4 != 0 {
            data.push(0);
        }

        let data_size = u32::try_from(data.len()).expect("data size");
        let data_offset = 16_u32;
        let objects_size = 0_u32;
        let objects_offset = data_offset + data_size;

        let mut out = Vec::with_capacity(16 + data.len());
        out.extend_from_slice(&data_size.to_le_bytes());
        out.extend_from_slice(&data_offset.to_le_bytes());
        out.extend_from_slice(&objects_size.to_le_bytes());
        out.extend_from_slice(&objects_offset.to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    fn parse_reply_data(reply: &[u8]) -> &[u8] {
        let data_size = usize::try_from(read_u32_le(reply, 0).expect("data_size")).expect("usize");
        let data_offset =
            usize::try_from(read_u32_le(reply, 4).expect("data_offset")).expect("usize");
        &reply[data_offset..data_offset + data_size]
    }

    fn build_queue_buffer_input(scaling_mode: u32, sticky_transform: u32) -> Vec<u8> {
        let mut body = vec![0u8; QUEUE_BUFFER_INPUT_SIZE];
        write_bytes_at(&mut body, 28, &scaling_mode.to_le_bytes());
        write_bytes_at(&mut body, 36, &sticky_transform.to_le_bytes());
        let mut out = Vec::with_capacity(8 + QUEUE_BUFFER_INPUT_SIZE);
        out.extend_from_slice(
            &u32::try_from(QUEUE_BUFFER_INPUT_SIZE)
                .expect("queue input size")
                .to_le_bytes(),
        );
        out.extend_from_slice(&0_u32.to_le_bytes()); // fd_count
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn command_tables_match_hos_catalog_for_vi_root_and_application_display() {
        let tables: &[(&str, &[ServiceCmdMeta])] = &[
            ("vi::IApplicationRootService", VI_APPLICATION_ROOT_COMMANDS),
            ("vi::ISystemRootService", VI_SYSTEM_ROOT_COMMANDS),
            ("vi::IManagerRootService", VI_MANAGER_ROOT_COMMANDS),
            (
                "vi::IApplicationDisplayService",
                APPLICATION_DISPLAY_SERVICE_COMMANDS,
            ),
        ];
        for &(iface, cmds) in tables {
            for cmd in cmds {
                assert_eq!(
                    hos_catalog::lookup_command(iface, cmd.cmd_id),
                    Some(cmd.name),
                    "catalog drift for {iface} cmd {}",
                    cmd.cmd_id
                );
            }
        }
    }

    #[test]
    fn output_parcel_native_window_exact_60_byte_layout() {
        let parcel = OutputParcel::write_interface_native_window(7);
        assert_eq!(parcel.len(), NATIVE_WINDOW_PARCEL_SIZE);
        // Header: data_size=40, data_offset=16, objects_size=4, objects_offset=56
        assert_eq!(read_u32_le(&parcel, 0), Some(40));
        assert_eq!(read_u32_le(&parcel, 4), Some(16));
        assert_eq!(read_u32_le(&parcel, 8), Some(4));
        assert_eq!(read_u32_le(&parcel, 12), Some(56));
        // NativeWindow body at offset 16..56
        assert_eq!(read_u32_le(&parcel, 16), Some(2)); // magic
        assert_eq!(read_u32_le(&parcel, 20), Some(1)); // pid
        assert_eq!(read_u64_le(&parcel, 24), Some(7)); // id
        assert_eq!(&parcel[32..40], &[0u8; 8]);
        assert_eq!(&parcel[40..48], b"dispdrv\0");
        assert_eq!(&parcel[48..56], &[0u8; 8]);
        // Object offset at 56..60
        assert_eq!(read_u32_le(&parcel, 56), Some(0));
    }

    #[test]
    fn input_parcel_rejects_malformed_truncated_and_overflowing_inputs() {
        // Too short for header
        assert!(InputParcel::parse(&[]).is_none());
        assert!(InputParcel::parse(&[0u8; 15]).is_none());

        // data_offset < 16
        let mut bad_off = vec![0u8; 32];
        write_bytes_at(&mut bad_off, 0, &4_u32.to_le_bytes());
        write_bytes_at(&mut bad_off, 4, &8_u32.to_le_bytes());
        assert!(InputParcel::parse(&bad_off).is_none());

        // data_offset + data_size overflow
        let mut overflow = vec![0u8; 32];
        write_bytes_at(&mut overflow, 0, &u32::MAX.to_le_bytes());
        write_bytes_at(&mut overflow, 4, &16_u32.to_le_bytes());
        assert!(InputParcel::parse(&overflow).is_none());

        // Token length = u32::MAX overflow
        let mut bad_token = vec![0u8; 32];
        write_bytes_at(&mut bad_token, 0, &16_u32.to_le_bytes());
        write_bytes_at(&mut bad_token, 4, &16_u32.to_le_bytes());
        write_bytes_at(&mut bad_token, 20, &u32::MAX.to_le_bytes());
        assert!(InputParcel::parse(&bad_token).is_none());

        // BinderBufferQueue::transact fails closed with BadValue (-22) on malformed parcel
        let mut queue = BinderBufferQueue::new();
        let reply = queue.transact(10, &[0xFF; 5]);
        let body = parse_reply_data(&reply);
        assert_eq!(read_i32_le(body, 0), Some(BinderStatus::BadValue as i32));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end BufferQueueProducer transaction lifecycle test"
    )]
    fn binder_buffer_queue_headless_double_buffer_recycle_and_transactions() {
        let mut queue = BinderBufferQueue::new();

        // Connect (code 10): enable_listener=0, api=2 (Cpu), producer_controlled=0
        let mut connect_body = Vec::new();
        connect_body.extend_from_slice(&0_u32.to_le_bytes());
        connect_body.extend_from_slice(&2_i32.to_le_bytes());
        connect_body.extend_from_slice(&0_u32.to_le_bytes());
        let reply = queue.transact(10, &build_input_parcel(&connect_body));
        let data = parse_reply_data(&reply);
        assert_eq!(read_u32_le(data, 0), Some(1280));
        assert_eq!(read_u32_le(data, 4), Some(720));
        assert_eq!(read_i32_le(data, 16), Some(BinderStatus::NoError as i32));
        assert_eq!(queue.connected_api(), 2);

        // Duplicate Connect fails with BadValue
        let dup_reply = queue.transact(10, &build_input_parcel(&connect_body));
        assert_eq!(
            read_i32_le(parse_reply_data(&dup_reply), 16),
            Some(BinderStatus::BadValue as i32)
        );

        // Query (code 9) all supported keys + unknown key
        let expected_queries: [(i32, i32); 14] = [
            (0, 1280),
            (1, 720),
            (2, 1),
            (3, 0),
            (4, 1),
            (5, 1),
            (6, 1280),
            (7, 720),
            (8, 0),
            (9, 0),
            (10, 0),
            (11, 0),
            (12, 2),
            (13, 0),
        ];
        for (what, expected) in expected_queries {
            let r = queue.transact(9, &build_input_parcel(&what.to_le_bytes()));
            let d = parse_reply_data(&r);
            assert_eq!(read_i32_le(d, 0), Some(expected), "query {what}");
            assert_eq!(read_i32_le(d, 4), Some(BinderStatus::NoError as i32));
        }
        let bad_q = queue.transact(9, &build_input_parcel(&99_i32.to_le_bytes()));
        assert_eq!(
            read_i32_le(parse_reply_data(&bad_q), 4),
            Some(BinderStatus::BadValue as i32)
        );

        // 4 full Dequeue -> Request -> Queue cycles with default double-buffering (never stalls!)
        for cycle in 0_u64..4 {
            let mut deq_body = Vec::new();
            deq_body.extend_from_slice(&0_u32.to_le_bytes()); // is_async
            deq_body.extend_from_slice(&0_u32.to_le_bytes()); // default width
            deq_body.extend_from_slice(&0_u32.to_le_bytes()); // default height
            deq_body.extend_from_slice(&0_u32.to_le_bytes()); // default format
            deq_body.extend_from_slice(&0_u32.to_le_bytes()); // usage
            let deq_reply = queue.transact(3, &build_input_parcel(&deq_body));
            let deq_data = parse_reply_data(&deq_reply);
            let slot = read_i32_le(deq_data, 0).expect("slot");
            assert!(slot == 0 || slot == 1, "unexpected slot {slot}");
            // Flattened Fence at offset 4: is_valid=1 (4 B), size=36 (8 B), body (36 B) => status at 52
            assert_eq!(read_u32_le(deq_data, 4), Some(1));
            assert_eq!(read_u64_le(deq_data, 8), Some(FENCE_SIZE as u64));
            let expected_status = if cycle < 2 {
                BinderStatus::BufferNeedsReallocation as i32
            } else {
                BinderStatus::NoError as i32
            };
            assert_eq!(read_i32_le(deq_data, 52), Some(expected_status));

            // RequestBuffer (code 1)
            let req_reply = queue.transact(1, &build_input_parcel(&slot.to_le_bytes()));
            let req_data = parse_reply_data(&req_reply);
            assert_eq!(read_u32_le(req_data, 0), Some(1));
            assert_eq!(
                read_u64_le(req_data, 4),
                Some(NV_GRAPHIC_BUFFER_SIZE as u64)
            );
            assert_eq!(read_u32_le(req_data, 12 + 4), Some(1280));
            assert_eq!(read_u32_le(req_data, 12 + 8), Some(720));
            assert_eq!(
                read_i32_le(req_data, 12 + NV_GRAPHIC_BUFFER_SIZE),
                Some(BinderStatus::NoError as i32)
            );

            // QueueBuffer (code 7)
            let mut q_body = Vec::new();
            q_body.extend_from_slice(&slot.to_le_bytes());
            q_body.extend_from_slice(&build_queue_buffer_input(1, 0));
            let q_reply = queue.transact(7, &build_input_parcel(&q_body));
            let q_data = parse_reply_data(&q_reply);
            assert_eq!(read_u32_le(q_data, 0), Some(1280));
            assert_eq!(read_u32_le(q_data, 4), Some(720));
            assert_eq!(read_i32_le(q_data, 16), Some(BinderStatus::NoError as i32));
            assert_eq!(queue.queued_frames(), cycle + 1);
            assert_eq!(queue.last_presented_slot(), Some(slot));
        }

        // Dequeue + CancelBuffer (code 8) + Dequeue + Request + DetachBuffer (code 4)
        let deq_body = [0u8; 20];
        let deq_r = queue.transact(3, &build_input_parcel(&deq_body));
        let slot = read_i32_le(parse_reply_data(&deq_r), 0).expect("slot");

        // SetBufferCount while dequeued must fail with BadValue
        let sbc_fail = queue.transact(2, &build_input_parcel(&3_i32.to_le_bytes()));
        assert_eq!(
            read_i32_le(parse_reply_data(&sbc_fail), 0),
            Some(BinderStatus::BadValue as i32)
        );

        let mut cancel_body = Vec::new();
        cancel_body.extend_from_slice(&slot.to_le_bytes());
        cancel_body
            .extend_from_slice(&u32::try_from(FENCE_SIZE).expect("fence size").to_le_bytes());
        cancel_body.extend_from_slice(&0_u32.to_le_bytes());
        cancel_body.extend_from_slice(&no_fence_bytes());
        let cancel_r = queue.transact(8, &build_input_parcel(&cancel_body));
        assert_eq!(
            read_i32_le(parse_reply_data(&cancel_r), 0),
            Some(BinderStatus::NoError as i32)
        );

        // Now SetBufferCount(3) succeeds
        let sbc_ok = queue.transact(2, &build_input_parcel(&3_i32.to_le_bytes()));
        assert_eq!(
            read_i32_le(parse_reply_data(&sbc_ok), 0),
            Some(BinderStatus::NoError as i32)
        );
        assert_eq!(queue.max_buffer_count(), 3);

        // DetachBuffer flow
        let deq_r2 = queue.transact(3, &build_input_parcel(&deq_body));
        let slot2 = read_i32_le(parse_reply_data(&deq_r2), 0).expect("slot2");
        let _ = queue.transact(1, &build_input_parcel(&slot2.to_le_bytes()));
        let detach_r = queue.transact(4, &build_input_parcel(&slot2.to_le_bytes()));
        assert_eq!(
            read_i32_le(parse_reply_data(&detach_r), 0),
            Some(BinderStatus::NoError as i32)
        );

        // SetPreallocatedBuffer (code 14) with 1920x1080 buffer
        let prealloc_buf = make_synthetic_nv_graphic_buffer(1920, 1080, 1, 0);
        let mut pre_body = Vec::new();
        pre_body.extend_from_slice(&0_i32.to_le_bytes()); // slot 0
        pre_body.extend_from_slice(&1_u32.to_le_bytes()); // is_valid
        pre_body.extend_from_slice(
            &u32::try_from(NV_GRAPHIC_BUFFER_SIZE)
                .expect("buf size")
                .to_le_bytes(),
        );
        pre_body.extend_from_slice(&0_u32.to_le_bytes());
        pre_body.extend_from_slice(&prealloc_buf);
        let pre_r = queue.transact(14, &build_input_parcel(&pre_body));
        assert_eq!(
            read_i32_le(parse_reply_data(&pre_r), 0),
            Some(BinderStatus::NoError as i32)
        );
        assert_eq!(queue.max_buffer_count(), 1);

        // Unknown transaction code -> InvalidOperation (-38)
        let unk = queue.transact(999, &build_input_parcel(&[]));
        assert_eq!(
            read_i32_le(parse_reply_data(&unk), 0),
            Some(BinderStatus::InvalidOperation as i32)
        );

        // Disconnect (code 11)
        let disc_bad = queue.transact(11, &build_input_parcel(&1_i32.to_le_bytes()));
        assert_eq!(
            read_i32_le(parse_reply_data(&disc_bad), 0),
            Some(BinderStatus::BadValue as i32)
        );
        let disc_ok = queue.transact(11, &build_input_parcel(&2_i32.to_le_bytes()));
        assert_eq!(
            read_i32_le(parse_reply_data(&disc_ok), 0),
            Some(BinderStatus::NoError as i32)
        );
        assert_eq!(queue.connected_api(), 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end VI root, display, layer, binder, and on_close test"
    )]
    fn vi_root_permissions_display_layers_binder_and_on_close_cleanup() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let vi_state = Arc::new(Mutex::new(ViState::new()));

        let s_u = Arc::clone(&vi_state);
        router
            .registry_mut()
            .register("vi:u", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::User,
                    Arc::clone(&s_u),
                ))
            })
            .expect("reg vi:u");
        let s_s = Arc::clone(&vi_state);
        router
            .registry_mut()
            .register("vi:s", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::System,
                    Arc::clone(&s_s),
                ))
            })
            .expect("reg vi:s");
        let s_m = Arc::clone(&vi_state);
        router
            .registry_mut()
            .register("vi:m", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::Manager,
                    Arc::clone(&s_m),
                ))
            })
            .expect("reg vi:m");

        let mut mem = MockGuestMem::new();

        // vi:u rejects Policy::Compositor(1), accepts Policy::User(0) on cmd 0
        let (_gh_u, vi_u) = open_direct_session(&mut kernel, &mut router, "vi:u");
        let req_deny = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &1_u32.to_le_bytes());
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, vi_u, &mut mem, &req_deny).result,
            ResultCode::VI_PERMISSION_DENIED
        );
        let req_ok = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &0_u32.to_le_bytes());
        let resp_ads = send_cmif(&mut router, &mut kernel, caller, vi_u, &mut mem, &req_ok);
        assert_eq!(resp_ads.result, ResultCode::SUCCESS);
        let ads_sess = resolve_move_session(&kernel, resp_ads.move_handles[0]);

        // vi:s accepts Policy::Compositor(1) on cmd 1, vi:m on cmd 2
        let (_gh_s, vi_s) = open_direct_session(&mut kernel, &mut router, "vi:s");
        let req_s = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &1_u32.to_le_bytes());
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, vi_s, &mut mem, &req_s).result,
            ResultCode::SUCCESS
        );
        let (_gh_m, vi_m) = open_direct_session(&mut kernel, &mut router, "vi:m");
        let req_m = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &1_u32.to_le_bytes());
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, vi_m, &mut mem, &req_m).result,
            ResultCode::SUCCESS
        );

        // OpenDefaultDisplay (1011), OpenDisplay (1010) invalid -> VI_OPERATION_FAILED,
        // ListDisplays (1000), GetDisplayResolution (1102), SetDisplayEnabled (1101)
        let r_def = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1011, &[]),
        );
        assert_eq!(r_def.result, ResultCode::SUCCESS);
        assert_eq!(read_u64_le(&r_def.raw_out, 0), Some(DEFAULT_DISPLAY_ID));

        let mut bad_disp = [0u8; DISPLAY_NAME_SIZE];
        write_bytes_at(&mut bad_disp, 0, b"InvalidDisp");
        let r_bad = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1010, &bad_disp),
        );
        assert_eq!(r_bad.result, ResultCode::VI_OPERATION_FAILED);

        let b_disp = BufferDescriptorABW {
            size: DISPLAY_INFO_SIZE as u64,
            address: BUF_B0_VA,
            flags: 0,
        };
        let r_list = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[b_disp], &[], 1000, &[]),
        );
        assert_eq!(r_list.result, ResultCode::SUCCESS);
        assert_eq!(read_u64_le(&r_list.raw_out, 0), Some(1));
        let disp_info = mem.read_raw(BUF_B0_VA, DISPLAY_INFO_SIZE);
        assert_eq!(&disp_info[0..7], b"Default");
        assert_eq!(disp_info[0x40], 1);
        assert_eq!(read_u64_le(&disp_info, 0x50), Some(1920));
        assert_eq!(read_u64_le(&disp_info, 0x58), Some(1080));

        let r_res = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                1102,
                &DEFAULT_DISPLAY_ID.to_le_bytes(),
            ),
        );
        assert_eq!(r_res.result, ResultCode::SUCCESS);
        assert_eq!(read_u64_le(&r_res.raw_out, 0), Some(1280));
        assert_eq!(read_u64_le(&r_res.raw_out, 8), Some(720));

        // ConvertScalingMode (2102) & SetLayerScalingMode (2101)
        let r_conv = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2102, &0_u32.to_le_bytes()),
        );
        assert_eq!(r_conv.result, ResultCode::SUCCESS);
        assert_eq!(
            read_u64_le(&r_conv.raw_out, 0),
            Some(ConvertedScaleMode::None as u64)
        );

        let mut scale_in = [0u8; 16];
        write_bytes_at(&mut scale_in, 0, &2_u32.to_le_bytes()); // ScaleToWindow
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2101, &scale_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        write_bytes_at(&mut scale_in, 0, &1_u32.to_le_bytes()); // Freeze -> VI_NOT_SUPPORTED
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2101, &scale_in),
            )
            .result,
            ResultCode::VI_NOT_SUPPORTED
        );

        // GetDisplayVsyncEvent (5202): succeeds once, duplicate returns VI_PERMISSION_DENIED
        let r_vsync = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                5202,
                &DEFAULT_DISPLAY_ID.to_le_bytes(),
            ),
        );
        assert_eq!(r_vsync.result, ResultCode::SUCCESS);
        assert_eq!(r_vsync.copy_handles.len(), 1);
        let r_vsync_dup = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                5202,
                &DEFAULT_DISPLAY_ID.to_le_bytes(),
            ),
        );
        assert_eq!(r_vsync_dup.result, ResultCode::VI_PERMISSION_DENIED);

        // CreateStrayLayer (2030) -> returns layer_id + 60-byte NativeWindow parcel
        let mut stray_in = [0u8; 16];
        write_bytes_at(&mut stray_in, 8, &DEFAULT_DISPLAY_ID.to_le_bytes());
        let b_nw = BufferDescriptorABW {
            size: 128,
            address: BUF_B0_VA,
            flags: 0,
        };
        let r_stray = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[b_nw], &[], 2030, &stray_in),
        );
        assert_eq!(r_stray.result, ResultCode::SUCCESS);
        let stray_layer_id = read_u64_le(&r_stray.raw_out, 0).expect("stray layer id");
        assert_eq!(
            read_u64_le(&r_stray.raw_out, 8),
            Some(NATIVE_WINDOW_PARCEL_SIZE as u64)
        );
        let nw_parcel = mem.read_raw(BUF_B0_VA, NATIVE_WINDOW_PARCEL_SIZE);
        let binder_id =
            i32::try_from(read_u64_le(&nw_parcel, 24).expect("binder id")).expect("i32");

        // GetRelayService (100) -> HosBinderDriver: TransactParcel (0), TransactParcelAuto (3),
        // AdjustRefcount (1), GetNativeHandle (2)
        let r_relay = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
        );
        assert_eq!(r_relay.result, ResultCode::SUCCESS);
        let binder_sess = resolve_move_session(&kernel, r_relay.move_handles[0]);

        // TransactParcel (0): Connect (code 10) via A[0] -> B[0]
        let mut connect_body = Vec::new();
        connect_body.extend_from_slice(&0_u32.to_le_bytes());
        connect_body.extend_from_slice(&2_i32.to_le_bytes());
        connect_body.extend_from_slice(&0_u32.to_le_bytes());
        let connect_parcel = build_input_parcel(&connect_body);
        mem.write_raw(BUF_A0_VA, &connect_parcel);
        let mut tx_in = [0u8; 12];
        write_bytes_at(&mut tx_in, 0, &binder_id.to_le_bytes());
        write_bytes_at(&mut tx_in, 4, &10_u32.to_le_bytes());
        let a_desc = BufferDescriptorABW {
            size: connect_parcel.len() as u64,
            address: BUF_A0_VA,
            flags: 0,
        };
        let b_desc = BufferDescriptorABW {
            size: 128,
            address: BUF_B0_VA,
            flags: 0,
        };
        let r_tx = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            binder_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[a_desc], &[b_desc], &[], 0, &tx_in),
        );
        assert_eq!(r_tx.result, ResultCode::SUCCESS);
        let reply_bytes = mem.read_raw(BUF_B0_VA, 64);
        assert_eq!(read_u32_le(parse_reply_data(&reply_bytes), 0), Some(1280));

        // TransactParcelAuto (3): Query(Width=0) via X[0] -> C[0]
        let query_parcel = build_input_parcel(&0_i32.to_le_bytes());
        mem.write_raw(BUF_X0_VA, &query_parcel);
        write_bytes_at(&mut tx_in, 4, &9_u32.to_le_bytes());
        let x_desc = BufferDescriptorX {
            counter: 0,
            size: u16::try_from(query_parcel.len()).expect("u16"),
            address: BUF_X0_VA,
        };
        let c_desc = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 64,
        };
        let r_tx_auto = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            binder_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[x_desc], &[], &[], &[c_desc], 3, &tx_in),
        );
        assert_eq!(r_tx_auto.result, ResultCode::SUCCESS);
        let auto_reply = mem.read_raw(BUF_C0_VA, 64);
        assert_eq!(read_i32_le(parse_reply_data(&auto_reply), 0), Some(1280));

        // GetNativeHandle (2) caches owned KEvent, returns VI_NOT_FOUND for invalid binder
        let mut nh_in = [0u8; 8];
        write_bytes_at(&mut nh_in, 0, &binder_id.to_le_bytes());
        write_bytes_at(&mut nh_in, 4, &0x0F_u32.to_le_bytes());
        let r_nh1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            binder_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &nh_in),
        );
        assert_eq!(r_nh1.result, ResultCode::SUCCESS);
        assert_eq!(r_nh1.copy_handles.len(), 1);
        let r_nh2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            binder_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &nh_in),
        );
        assert_eq!(r_nh2.result, ResultCode::SUCCESS);

        // SystemDisplayService (101) & ManagerDisplayService (102)
        let r_sys = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
        );
        let sys_sess = resolve_move_session(&kernel, r_sys.move_handles[0]);
        let mut set_z = [0u8; 16];
        write_bytes_at(&mut set_z, 0, &stray_layer_id.to_le_bytes());
        write_bytes_at(&mut set_z, 8, &5_u64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2205, &set_z),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r_get_z = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                2204,
                &stray_layer_id.to_le_bytes(),
            ),
        );
        assert_eq!(r_get_z.result, ResultCode::SUCCESS);
        assert_eq!(read_u64_le(&r_get_z.raw_out, 0), Some(5));

        let r_mode = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                3200,
                &DEFAULT_DISPLAY_ID.to_le_bytes(),
            ),
        );
        assert_eq!(r_mode.result, ResultCode::SUCCESS);
        assert_eq!(read_u32_le(&r_mode.raw_out, 0), Some(1280));
        assert_eq!(read_u32_le(&r_mode.raw_out, 4), Some(720));

        // Reclaiming binder_sess & ads_sess releases owned events and destroys stray layer!
        router.reclaim_session(&mut kernel, binder_sess);
        router.reclaim_session(&mut kernel, ads_sess);
        assert_eq!(vi_state.lock().expect("lock").layer_count(), 0);
        assert_eq!(vi_state.lock().expect("lock").binder_count(), 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers manager, system display, close, and binder refcount paths"
    )]
    fn manager_system_display_close_and_adjust_refcount_paths() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let vi_state = Arc::new(Mutex::new(ViState::new()));
        let s = Arc::clone(&vi_state);
        router
            .registry_mut()
            .register("vi:m", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::Manager,
                    Arc::clone(&s),
                ))
            })
            .expect("reg vi:m");
        let mut mem = MockGuestMem::new();
        let (_gh, vi_m) = open_direct_session(&mut kernel, &mut router, "vi:m");
        let r_ads = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            vi_m,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &1_u32.to_le_bytes()),
        );
        let ads_sess = resolve_move_session(&kernel, r_ads.move_handles[0]);

        // SetDisplayEnabled (1101) & CloseDisplay (1020)
        let mut en_in = [0u8; 16];
        write_bytes_at(&mut en_in, 0, &1_u32.to_le_bytes());
        write_bytes_at(&mut en_in, 8, &DEFAULT_DISPLAY_ID.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1101, &en_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1020, &99_u64.to_le_bytes()),
            )
            .result,
            ResultCode::VI_NOT_FOUND
        );

        // ManagerDisplayService (102): CreateManagedLayer (2010), AddToLayerStack (6000),
        // SetLayerVisibility (6002), DestroyManagedLayer (2011)
        let r_mgr = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 102, &[]),
        );
        let mgr_sess = resolve_move_session(&kernel, r_mgr.move_handles[0]);
        let mut create_in = [0u8; 24];
        write_bytes_at(&mut create_in, 8, &DEFAULT_DISPLAY_ID.to_le_bytes());
        write_bytes_at(&mut create_in, 16, &0x42_u64.to_le_bytes());
        let r_ml = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2010, &create_in),
        );
        assert_eq!(r_ml.result, ResultCode::SUCCESS);
        let ml_id = read_u64_le(&r_ml.raw_out, 0).expect("ml_id");

        let mut stack_in = [0u8; 16];
        write_bytes_at(&mut stack_in, 8, &ml_id.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6000, &stack_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut vis_in = [0u8; 16];
        vis_in[0] = 0;
        write_bytes_at(&mut vis_in, 8, &ml_id.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6002, &vis_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(
            !vi_state
                .lock()
                .expect("lock")
                .layer(ml_id)
                .expect("layer")
                .visible
        );

        // SystemDisplayService (101): ListDisplayModes (3000) & SetLayerVisibility (2207)
        let r_sys = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
        );
        let sys_sess = resolve_move_session(&kernel, r_sys.move_handles[0]);
        let b_mode = BufferDescriptorABW {
            size: DISPLAY_MODE_SIZE as u64,
            address: BUF_B0_VA,
            flags: 0,
        };
        let r_modes = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[b_mode],
                &[],
                3000,
                &DEFAULT_DISPLAY_ID.to_le_bytes(),
            ),
        );
        assert_eq!(r_modes.result, ResultCode::SUCCESS);
        assert_eq!(read_u64_le(&r_modes.raw_out, 0), Some(1));
        let mode_bytes = mem.read_raw(BUF_B0_VA, DISPLAY_MODE_SIZE);
        assert_eq!(read_u32_le(&mode_bytes, 0), Some(1920));
        assert_eq!(read_u32_le(&mode_bytes, 4), Some(1080));

        vis_in[0] = 1;
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2207, &vis_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(
            vi_state
                .lock()
                .expect("lock")
                .layer(ml_id)
                .expect("layer")
                .visible
        );

        // DestroyManagedLayer (2011)
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2011, &ml_id.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(vi_state.lock().expect("lock").layer_count(), 0);

        // HosBinderDriver AdjustRefcount (1) invalid type -> KERNEL_INVALID_ARGUMENT;
        // GetNativeHandle (2) invalid binder -> VI_NOT_FOUND
        let r_ind = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 103, &[]),
        );
        let binder_sess = resolve_move_session(&kernel, r_ind.move_handles[0]);
        let mut adj_bad = [0u8; 12];
        write_bytes_at(&mut adj_bad, 0, &1_i32.to_le_bytes());
        write_bytes_at(&mut adj_bad, 4, &1_i32.to_le_bytes());
        write_bytes_at(&mut adj_bad, 8, &2_i32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                binder_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &adj_bad),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        let mut nh_bad = [0u8; 8];
        write_bytes_at(&mut nh_bad, 0, &999_i32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                binder_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &nh_bad),
            )
            .result,
            ResultCode::VI_NOT_FOUND
        );
    }

    #[test]
    fn binder_queue_preserves_request_buffer_called_across_reuse_and_cancel() {
        let mut queue = BinderBufferQueue::new();

        // Connect API = CPU (2).
        let mut conn_body = Vec::new();
        conn_body.extend_from_slice(&0_u32.to_le_bytes());
        conn_body.extend_from_slice(&2_i32.to_le_bytes());
        conn_body.extend_from_slice(&0_u32.to_le_bytes());
        let r_conn = queue.transact(10, &build_input_parcel(&conn_body));
        assert_eq!(
            read_i32_le(parse_reply_data(&r_conn), QUEUE_BUFFER_OUTPUT_SIZE),
            Some(BinderStatus::NoError as i32)
        );

        // Preallocate slots 0 and 1 (1280x720 RGBA8888).
        let prealloc_buf = make_synthetic_nv_graphic_buffer(1280, 720, 1, 0);
        for slot in [0_i32, 1_i32] {
            let mut body = Vec::new();
            body.extend_from_slice(&slot.to_le_bytes());
            body.extend_from_slice(&1_u32.to_le_bytes()); // is_valid
            body.extend_from_slice(
                &u32::try_from(NV_GRAPHIC_BUFFER_SIZE)
                    .expect("size")
                    .to_le_bytes(),
            );
            body.extend_from_slice(&0_u32.to_le_bytes()); // fd_count
            body.extend_from_slice(&prealloc_buf);
            let reply = queue.transact(14, &build_input_parcel(&body));
            assert_eq!(
                read_i32_le(parse_reply_data(&reply), 0),
                Some(BinderStatus::NoError as i32)
            );
        }

        let mut deq_body = Vec::new();
        deq_body.extend_from_slice(&0_u32.to_le_bytes()); // is_async
        deq_body.extend_from_slice(&1280_u32.to_le_bytes());
        deq_body.extend_from_slice(&720_u32.to_le_bytes());
        deq_body.extend_from_slice(&1_u32.to_le_bytes()); // RGBA8888
        deq_body.extend_from_slice(&0_u32.to_le_bytes()); // usage

        // Frames 1 & 2: Dequeue -> RequestBuffer -> QueueBuffer for slots 0 and 1.
        for expected_slot in [0_i32, 1_i32] {
            let r_deq = queue.transact(3, &build_input_parcel(&deq_body));
            let d = parse_reply_data(&r_deq);
            assert_eq!(read_i32_le(d, 0), Some(expected_slot));
            assert_eq!(
                read_i32_le(d, d.len().saturating_sub(4)),
                Some(BinderStatus::NoError as i32)
            );

            let req_reply = queue.transact(1, &build_input_parcel(&expected_slot.to_le_bytes()));
            let rq = parse_reply_data(&req_reply);
            assert_eq!(
                read_i32_le(rq, rq.len().saturating_sub(4)),
                Some(BinderStatus::NoError as i32)
            );

            let mut q_body = Vec::new();
            q_body.extend_from_slice(&expected_slot.to_le_bytes());
            q_body.extend_from_slice(&build_queue_buffer_input(1, 0));
            let r_q = queue.transact(7, &build_input_parcel(&q_body));
            assert_eq!(
                read_i32_le(parse_reply_data(&r_q), QUEUE_BUFFER_OUTPUT_SIZE),
                Some(BinderStatus::NoError as i32)
            );
        }

        // Frame 3: Dequeue reuses slot 0 with NoError (no realloc); CancelBuffer then re-Dequeue
        // and QueueBuffer MUST succeed without calling RequestBuffer again.
        let r_deq3 = queue.transact(3, &build_input_parcel(&deq_body));
        let d3 = parse_reply_data(&r_deq3);
        assert_eq!(read_i32_le(d3, 0), Some(0));
        assert_eq!(
            read_i32_le(d3, d3.len().saturating_sub(4)),
            Some(BinderStatus::NoError as i32)
        );

        let mut cancel_body = Vec::new();
        cancel_body.extend_from_slice(&0_i32.to_le_bytes());
        cancel_body.extend_from_slice(&u32::try_from(FENCE_SIZE).expect("fence").to_le_bytes());
        cancel_body.extend_from_slice(&0_u32.to_le_bytes());
        cancel_body.extend_from_slice(&no_fence_bytes());
        let r_cancel = queue.transact(8, &build_input_parcel(&cancel_body));
        assert_eq!(
            read_i32_le(parse_reply_data(&r_cancel), 0),
            Some(BinderStatus::NoError as i32)
        );

        let r_deq4 = queue.transact(3, &build_input_parcel(&deq_body));
        let d4 = parse_reply_data(&r_deq4);
        assert_eq!(read_i32_le(d4, 0), Some(0));
        assert_eq!(
            read_i32_le(d4, d4.len().saturating_sub(4)),
            Some(BinderStatus::NoError as i32)
        );

        let mut q3_body = Vec::new();
        q3_body.extend_from_slice(&0_i32.to_le_bytes());
        q3_body.extend_from_slice(&build_queue_buffer_input(1, 0));
        let r_q3 = queue.transact(7, &build_input_parcel(&q3_body));
        assert_eq!(
            read_i32_le(parse_reply_data(&r_q3), QUEUE_BUFFER_OUTPUT_SIZE),
            Some(BinderStatus::NoError as i32)
        );
        assert_eq!(queue.queued_frames(), 3);
    }

    /// Builds a CMIF request frame with exact `raw_in` length (no trailing `post_pad`),
    /// allowing tests to verify exact `raw_in` truncation boundaries.
    fn build_cmif_req_exact(cmd_id: u32, raw_in: &[u8]) -> [u8; crate::ipc::IPC_BUFFER_SIZE] {
        use crate::ipc::wire::{
            BufferCFlags, CMIF_ALIGNMENT_WORDS, CMIF_IN_MAGIC, CommandHeader, CommandType,
        };
        let mut words: Vec<u32> = vec![0, 0];
        let raw_start = words.len();
        let pad_words =
            (CMIF_ALIGNMENT_WORDS - (raw_start % CMIF_ALIGNMENT_WORDS)) % CMIF_ALIGNMENT_WORDS;
        words.extend(std::iter::repeat_n(0, pad_words));

        let mut payload = Vec::new();
        payload.extend_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(&cmd_id.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(raw_in);
        while payload.len() % 4 != 0 {
            payload.push(0);
        }
        for chunk in payload.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
        let data_size_words = u16::try_from(words.len().saturating_sub(raw_start)).expect("words");
        let header = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: data_size_words,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        };
        let [w0, w1] = header.encode();
        words[0] = w0;
        words[1] = w1;

        let mut buf = [0u8; crate::ipc::IPC_BUFFER_SIZE];
        for (i, &w) in words.iter().enumerate() {
            let off = i * 4;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        buf
    }

    #[test]
    fn scale_mode_binder_status_fence_and_reallocation_invariants() {
        // NintendoScaleMode::from_raw arms 3, 4 and out-of-range
        assert_eq!(
            NintendoScaleMode::from_raw(3),
            Some(NintendoScaleMode::ScaleAndCrop)
        );
        assert_eq!(
            NintendoScaleMode::from_raw(4),
            Some(NintendoScaleMode::PreserveAspectRatio)
        );
        assert_eq!(NintendoScaleMode::from_raw(5), None);
        assert_eq!(
            NintendoScaleMode::ScaleAndCrop.convert(),
            ConvertedScaleMode::ScaleAndCrop
        );
        assert_eq!(
            NintendoScaleMode::PreserveAspectRatio.convert(),
            ConvertedScaleMode::PreserveAspectRatio
        );

        // BinderStatus exact signed wire values
        assert_eq!(BinderStatus::WouldBlock as i32, -11);
        assert_eq!(BinderStatus::NoInit as i32, -19);
        assert_eq!(BinderStatus::BadValue as i32, -22);
        assert_eq!(BinderStatus::InvalidOperation as i32, -38);

        // no_fence_bytes exact layout: num_fences=0, 4x (id=-1, value=0)
        let fence = no_fence_bytes();
        assert_eq!(read_u32_le(&fence, 0), Some(0));
        for i in 0_usize..4 {
            assert_eq!(read_i32_le(&fence, 4 + i * 8), Some(-1));
            assert_eq!(read_u32_le(&fence, 8 + i * 8), Some(0));
        }

        // buffer_needs_reallocation: exact match, usage subset, and each single-field mismatch
        let buf = make_synthetic_nv_graphic_buffer(1280, 720, 1, 0b1010);
        assert!(!buffer_needs_reallocation(&buf, 1280, 720, 1, 0b1010));
        assert!(!buffer_needs_reallocation(&buf, 1280, 720, 1, 0b0010));
        assert!(buffer_needs_reallocation(&buf, 640, 720, 1, 0b1010));
        assert!(buffer_needs_reallocation(&buf, 1280, 480, 1, 0b1010));
        assert!(buffer_needs_reallocation(&buf, 1280, 720, 2, 0b1010));
        assert!(buffer_needs_reallocation(&buf, 1280, 720, 1, 0b0100));
    }

    #[test]
    fn parcel_parse_boundaries_read_flattened_and_output_alignment() {
        // Valid parcel with data_offset > PARCEL_HEADER_SIZE (20) and trailing padding
        // (data_end < bytes.len() and objects_end < bytes.len()), plus odd-length token
        // ending exactly at parcel.data.len() (token_end == parcel.data.len()).
        let mut odd_token_data = Vec::new();
        odd_token_data.extend_from_slice(&0_u32.to_le_bytes()); // unknown
        odd_token_data.extend_from_slice(&1_u32.to_le_bytes()); // len = 1 ("a")
        odd_token_data.extend_from_slice(&u16::from(b'a').to_le_bytes());
        odd_token_data.extend_from_slice(&0_u16.to_le_bytes()); // NUL => 12 bytes total

        let mut padded_parcel = vec![0u8; 20 + odd_token_data.len() + 4];
        write_bytes_at(
            &mut padded_parcel,
            0,
            &u32::try_from(odd_token_data.len())
                .expect("len")
                .to_le_bytes(),
        );
        write_bytes_at(&mut padded_parcel, 4, &20_u32.to_le_bytes()); // data_offset = 20 > 16
        write_bytes_at(&mut padded_parcel, 8, &0_u32.to_le_bytes()); // objects_size = 0
        write_bytes_at(&mut padded_parcel, 12, &0_u32.to_le_bytes()); // objects_offset = 0 < len
        write_bytes_at(&mut padded_parcel, 20, &odd_token_data);
        assert!(InputParcel::parse(&padded_parcel).is_some());

        // Invalid parcel with data_offset < 16 even when data_offset..data_end has a valid token
        let mut under_header = vec![0u8; 32];
        write_bytes_at(&mut under_header, 0, &12_u32.to_le_bytes());
        write_bytes_at(&mut under_header, 4, &8_u32.to_le_bytes());
        write_bytes_at(&mut under_header, 8, &odd_token_data);
        assert!(InputParcel::parse(&under_header).is_none());

        // Valid data_end <= len, but objects_end > len must fail (kills || -> &&)
        let mut bad_objects = padded_parcel.clone();
        let bad_obj_len = u32::try_from(bad_objects.len()).expect("len");
        write_bytes_at(&mut bad_objects, 8, &8_u32.to_le_bytes());
        write_bytes_at(&mut bad_objects, 12, &bad_obj_len.to_le_bytes());
        assert!(InputParcel::parse(&bad_objects).is_none());

        // read_flattened: rejects non-zero fd_count even when size == expected_size,
        // and rejects wrong size even when fd_count == 0.
        let mut flat_bad_fd = Vec::new();
        flat_bad_fd.extend_from_slice(&4_u32.to_le_bytes()); // size == expected
        flat_bad_fd.extend_from_slice(&1_u32.to_le_bytes()); // fd_count != 0
        flat_bad_fd.extend_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
        let parcel_bytes = build_input_parcel(&flat_bad_fd);
        let mut p = InputParcel::parse(&parcel_bytes).expect("parse");
        assert!(p.read_flattened(4).is_none());

        let mut flat_bad_size = Vec::new();
        flat_bad_size.extend_from_slice(&8_u32.to_le_bytes()); // size != expected
        flat_bad_size.extend_from_slice(&0_u32.to_le_bytes()); // fd_count == 0
        flat_bad_size.extend_from_slice(&0_u64.to_le_bytes());
        let parcel_bytes2 = build_input_parcel(&flat_bad_size);
        let mut p2 = InputParcel::parse(&parcel_bytes2).expect("parse");
        assert!(p2.read_flattened(4).is_none());

        // OutputParcel::write_bytes_aligned pads non-4-byte-multiple slices to 4 bytes
        let mut out = OutputParcel::new();
        out.write_bytes_aligned(&[1, 2, 3]);
        let ser = out.serialize();
        assert_eq!(parse_reply_data(&ser), &[1, 2, 3, 0]);
    }

    #[test]
    fn binder_buffer_queue_boundary_and_error_paths() {
        let mut queue = BinderBufferQueue::new();

        // slot_index boundary: 63 ok, 64 none, -1 none
        assert_eq!(BinderBufferQueue::slot_index(63), Some(63));
        assert_eq!(BinderBufferQueue::slot_index(64), None);
        assert_eq!(BinderBufferQueue::slot_index(-1), None);

        // adjust_refcount updates strong and weak refcounts independently
        queue.adjust_refcount(2, true);
        queue.adjust_refcount(5, false);
        assert_eq!(queue.strong_refcount, 2);
        assert_eq!(queue.weak_refcount, 5);

        // SetBufferCount: 64 ok, 65 err, 66 err
        for (count, expected) in [
            (64_i32, BinderStatus::NoError as i32),
            (65_i32, BinderStatus::BadValue as i32),
            (66_i32, BinderStatus::BadValue as i32),
        ] {
            let r = queue.transact(2, &build_input_parcel(&count.to_le_bytes()));
            assert_eq!(read_i32_le(parse_reply_data(&r), 0), Some(expected));
        }

        // DequeueBuffer error cases return slot = -1
        let r_trunc = queue.transact(3, &build_input_parcel(&[]));
        assert_eq!(read_i32_le(parse_reply_data(&r_trunc), 0), Some(-1));
        assert_eq!(read_i32_le(parse_reply_data(&r_trunc), 52), Some(-22));

        let mut bad_dim = Vec::new();
        bad_dim.extend_from_slice(&0_u32.to_le_bytes()); // is_async
        bad_dim.extend_from_slice(&1280_u32.to_le_bytes()); // raw_w != 0
        bad_dim.extend_from_slice(&0_u32.to_le_bytes()); // raw_h == 0
        bad_dim.extend_from_slice(&0_u32.to_le_bytes());
        bad_dim.extend_from_slice(&0_u32.to_le_bytes());
        let r_dim = queue.transact(3, &build_input_parcel(&bad_dim));
        assert_eq!(read_i32_le(parse_reply_data(&r_dim), 0), Some(-1));
        assert_eq!(read_i32_le(parse_reply_data(&r_dim), 52), Some(-22));

        // Reset to 3 slots and test:
        // - explicit raw_fmt != 0
        // - DetachBuffer and QueueBuffer fail when Dequeued && !request_buffer_called
        // - QueueBuffer scaling_mode 4 ok, 5 err, 6 err
        // - oldest-frame selection (< vs >)
        // - frame_counter() == 2+
        let _ = queue.transact(2, &build_input_parcel(&3_i32.to_le_bytes()));
        let mut deq_fmt5 = Vec::new();
        deq_fmt5.extend_from_slice(&0_u32.to_le_bytes());
        deq_fmt5.extend_from_slice(&0_u32.to_le_bytes());
        deq_fmt5.extend_from_slice(&0_u32.to_le_bytes());
        deq_fmt5.extend_from_slice(&5_u32.to_le_bytes()); // non-default format = 5
        deq_fmt5.extend_from_slice(&0_u32.to_le_bytes());
        let r_deq0 = queue.transact(3, &build_input_parcel(&deq_fmt5));
        assert_eq!(read_i32_le(parse_reply_data(&r_deq0), 0), Some(0));

        // DetachBuffer before RequestBuffer -> BadValue
        let r_det_early = queue.transact(4, &build_input_parcel(&0_i32.to_le_bytes()));
        assert_eq!(read_i32_le(parse_reply_data(&r_det_early), 0), Some(-22));

        // QueueBuffer before RequestBuffer -> BadValue
        let mut q_early = Vec::new();
        q_early.extend_from_slice(&0_i32.to_le_bytes());
        q_early.extend_from_slice(&build_queue_buffer_input(4, 0));
        let r_q_early = queue.transact(7, &build_input_parcel(&q_early));
        assert_eq!(
            read_i32_le(parse_reply_data(&r_q_early), QUEUE_BUFFER_OUTPUT_SIZE),
            Some(-22)
        );

        // RequestBuffer verifies format == 5
        let req0_reply = queue.transact(1, &build_input_parcel(&0_i32.to_le_bytes()));
        assert_eq!(read_u32_le(parse_reply_data(&req0_reply), 12 + 16), Some(5));

        // QueueBuffer scaling_mode 5 and 6 -> BadValue, scaling_mode 4 -> NoError
        for bad_mode in [5_u32, 6_u32] {
            let mut qb = Vec::new();
            qb.extend_from_slice(&0_i32.to_le_bytes());
            qb.extend_from_slice(&build_queue_buffer_input(bad_mode, 0));
            let r = queue.transact(7, &build_input_parcel(&qb));
            assert_eq!(
                read_i32_le(parse_reply_data(&r), QUEUE_BUFFER_OUTPUT_SIZE),
                Some(-22)
            );
        }
        let r_q0 = queue.transact(7, &build_input_parcel(&q_early));
        assert_eq!(
            read_i32_le(parse_reply_data(&r_q0), QUEUE_BUFFER_OUTPUT_SIZE),
            Some(0)
        );

        // Queue slots 1 and 2 so slot 0 (frame 1) and slot 1 (frame 2) are both Free
        for expected_slot in [1_i32, 2_i32] {
            let rd = queue.transact(3, &build_input_parcel(&deq_fmt5));
            assert_eq!(read_i32_le(parse_reply_data(&rd), 0), Some(expected_slot));
            let _ = queue.transact(1, &build_input_parcel(&expected_slot.to_le_bytes()));
            let mut qb = Vec::new();
            qb.extend_from_slice(&expected_slot.to_le_bytes());
            qb.extend_from_slice(&build_queue_buffer_input(0, 0));
            let rq = queue.transact(7, &build_input_parcel(&qb));
            assert_eq!(
                read_i32_le(parse_reply_data(&rq), QUEUE_BUFFER_OUTPUT_SIZE),
                Some(0)
            );
        }
        assert_eq!(queue.frame_counter(), 3);

        // Next DequeueBuffer MUST pick oldest free slot (slot 0, frame 1) over slot 1 (frame 2)
        let rd_oldest = queue.transact(3, &build_input_parcel(&deq_fmt5));
        assert_eq!(read_i32_le(parse_reply_data(&rd_oldest), 0), Some(0));

        // Dequeue slot 1 too, then all free slots are exhausted -> slot = -1, WouldBlock (-11)
        let rd_second = queue.transact(3, &build_input_parcel(&deq_fmt5));
        assert_eq!(read_i32_le(parse_reply_data(&rd_second), 0), Some(1));
        let rd_block = queue.transact(3, &build_input_parcel(&deq_fmt5));
        assert_eq!(read_i32_le(parse_reply_data(&rd_block), 0), Some(-1));
        assert_eq!(read_i32_le(parse_reply_data(&rd_block), 52), Some(-11));

        // Connect + Disconnect clears non-preallocated slots, keeps preallocated slots
        let mut conn = Vec::new();
        conn.extend_from_slice(&0_u32.to_le_bytes());
        conn.extend_from_slice(&2_i32.to_le_bytes());
        conn.extend_from_slice(&0_u32.to_le_bytes());
        let _ = queue.transact(10, &build_input_parcel(&conn));
        let prealloc = make_synthetic_nv_graphic_buffer(1280, 720, 1, 0);
        let mut pre_body = Vec::new();
        pre_body.extend_from_slice(&0_i32.to_le_bytes());
        pre_body.extend_from_slice(&1_u32.to_le_bytes());
        pre_body.extend_from_slice(
            &u32::try_from(NV_GRAPHIC_BUFFER_SIZE)
                .expect("size")
                .to_le_bytes(),
        );
        pre_body.extend_from_slice(&0_u32.to_le_bytes());
        pre_body.extend_from_slice(&prealloc);
        let _ = queue.transact(14, &build_input_parcel(&pre_body));
        assert!(queue.slots[0].graphic_buffer.is_some());
        assert!(queue.slots[1].graphic_buffer.is_some());

        let r_disc = queue.transact(11, &build_input_parcel(&2_i32.to_le_bytes()));
        assert_eq!(read_i32_le(parse_reply_data(&r_disc), 0), Some(0));
        assert!(queue.slots[0].graphic_buffer.is_some());
        assert!(queue.slots[1].graphic_buffer.is_none());

        // max_buffer_count == 1: QueueBuffer auto-recycles slot to Free immediately
        let mut q1 = BinderBufferQueue::new();
        let _ = q1.transact(2, &build_input_parcel(&1_i32.to_le_bytes()));
        let first_deq = q1.transact(3, &build_input_parcel(&[0u8; 20]));
        assert_eq!(read_i32_le(parse_reply_data(&first_deq), 0), Some(0));
        let _ = q1.transact(1, &build_input_parcel(&0_i32.to_le_bytes()));
        let mut q1_body = Vec::new();
        q1_body.extend_from_slice(&0_i32.to_le_bytes());
        q1_body.extend_from_slice(&build_queue_buffer_input(0, 0));
        let first_queue = q1.transact(7, &build_input_parcel(&q1_body));
        assert_eq!(
            read_i32_le(parse_reply_data(&first_queue), QUEUE_BUFFER_OUTPUT_SIZE),
            Some(0)
        );
        // Immediate second dequeue must succeed (slot 0 recycled to Free, not Acquired)
        let second_deq = q1.transact(3, &build_input_parcel(&[0u8; 20]));
        assert_eq!(read_i32_le(parse_reply_data(&second_deq), 0), Some(0));
        assert_eq!(read_i32_le(parse_reply_data(&second_deq), 52), Some(0));
    }

    #[test]
    fn vi_state_layer_and_binder_accessors_and_open_close_invariants() {
        let mut state = ViState::new();
        assert!(state.has_display(DEFAULT_DISPLAY_ID));
        assert!(!state.has_display(999));

        // Sequential layer & binder ID allocation (1, 2, ...)
        let l1 = state
            .create_managed_layer(DEFAULT_DISPLAY_ID, 0x10)
            .expect("l1");
        let l2 = state
            .create_managed_layer(DEFAULT_DISPLAY_ID, 0x20)
            .expect("l2");
        assert_eq!(l1, 1);
        assert_eq!(l2, 2);
        assert_eq!(state.layer_count(), 2);
        assert_eq!(state.binder_count(), 2);

        // open_layer returns exact binder_id (2), checks owner_aruid & display_id
        assert_eq!(
            state.open_layer("Default", l2, 0x99),
            Err(ResultCode::VI_PERMISSION_DENIED)
        );
        assert_eq!(
            state.open_layer("External", l2, 0x20),
            Err(ResultCode::VI_NOT_FOUND)
        );
        let b2 = state.open_layer("Default", l2, 0x20).expect("open l2");
        assert_eq!(b2, 2);
        assert!(state.layer(l2).expect("l2").is_open);

        // aruid == 0 and owner_aruid == 0 bypass ownership check
        assert_eq!(state.open_layer("Default", l2, 0), Ok(2));
        let l3 = state
            .create_managed_layer(DEFAULT_DISPLAY_ID, 0)
            .expect("l3");
        assert_eq!(state.open_layer("Default", l3, 0x99), Ok(3));

        // close_layer resets is_open and rejects unknown layer
        assert_eq!(state.close_layer(l2), Ok(()));
        assert!(!state.layer(l2).expect("l2").is_open);
        assert_eq!(state.close_layer(999), Err(ResultCode::VI_NOT_FOUND));

        // binder() and binder_mut() return None for missing and live queue for present
        assert!(state.binder(999).is_none());
        assert!(state.binder_mut(999).is_none());
        let mut conn = Vec::new();
        conn.extend_from_slice(&0_u32.to_le_bytes());
        conn.extend_from_slice(&2_i32.to_le_bytes());
        conn.extend_from_slice(&0_u32.to_le_bytes());
        let _ = state
            .binder_mut(b2)
            .expect("binder_mut")
            .transact(10, &build_input_parcel(&conn));
        assert_eq!(state.binder(b2).expect("binder").connected_api(), 2);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers service close/destroy, raw_in boundaries, binder auto paths, refcount, and on_close"
    )]
    fn vi_services_close_truncation_binder_auto_refcount_and_on_close_event_release() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let vi_state = Arc::new(Mutex::new(ViState::new()));
        let s = Arc::clone(&vi_state);
        router
            .registry_mut()
            .register("vi:m", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::Manager,
                    Arc::clone(&s),
                ))
            })
            .expect("reg vi:m");

        let mut mem = MockGuestMem::new();
        let (_gh, vi_m) = open_direct_session(&mut kernel, &mut router, "vi:m");
        let r_ads = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            vi_m,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &1_u32.to_le_bytes()),
        );
        let ads_sess = resolve_move_session(&kernel, r_ads.move_handles[0]);

        // SetDisplayEnabled (1101) with 8-byte raw_in -> CMIF_INVALID_IN_RAW_SIZE
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req_exact(1101, &[0u8; 8]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // OpenLayer (2020) + CloseLayer (2021) + duplicate CloseLayer -> VI_NOT_FOUND
        let ml_id = vi_state
            .lock()
            .expect("lock")
            .create_managed_layer(DEFAULT_DISPLAY_ID, 0)
            .expect("ml");
        let mut open_in = [0u8; 80];
        write_bytes_at(&mut open_in, 0, b"Default");
        write_bytes_at(&mut open_in, 64, &ml_id.to_le_bytes());
        let b_nw = BufferDescriptorABW {
            size: 64,
            address: BUF_B0_VA,
            flags: 0,
        };
        let r_open = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[b_nw], &[], 2020, &open_in),
        );
        assert_eq!(r_open.result, ResultCode::SUCCESS);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2021, &ml_id.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2021, &ml_id.to_le_bytes()),
            )
            .result,
            ResultCode::VI_NOT_FOUND
        );

        // CreateStrayLayer (2030) + DestroyStrayLayer (2031) + duplicate -> VI_NOT_FOUND
        let mut stray_in = [0u8; 16];
        write_bytes_at(&mut stray_in, 8, &DEFAULT_DISPLAY_ID.to_le_bytes());
        let r_stray = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[b_nw], &[], 2030, &stray_in),
        );
        let stray_layer_id = read_u64_le(&r_stray.raw_out, 0).expect("stray_layer_id");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    2031,
                    &stray_layer_id.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                ads_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    2031,
                    &stray_layer_id.to_le_bytes()
                ),
            )
            .result,
            ResultCode::VI_NOT_FOUND
        );

        // SystemDisplayService SetLayerZ (2205) exact raw_in boundary: 12 -> err, 16 -> ok
        let r_sys = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
        );
        let sys_sess = resolve_move_session(&kernel, r_sys.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req_exact(2205, &[0u8; 12]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        let mut set_z_16 = [0u8; 16];
        write_bytes_at(&mut set_z_16, 0, &ml_id.to_le_bytes());
        write_bytes_at(&mut set_z_16, 8, &7_i32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req_exact(2205, &set_z_16),
            )
            .result,
            ResultCode::SUCCESS
        );

        // ManagerDisplayService AddToLayerStack (6000) with 8-byte raw_in -> err
        let r_mgr = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 102, &[]),
        );
        let mgr_sess = resolve_move_session(&kernel, r_mgr.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req_exact(6000, &[0u8; 8]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // HosBinderDriver: TransactParcelAuto (3) via A[0] -> B[0], AdjustRefcount (1) weak/strong,
        // and on_close releasing owned KEvent service ref.
        let binder_id = vi_state
            .lock()
            .expect("lock")
            .layer(ml_id)
            .expect("ml")
            .binder_id;
        let r_relay = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
        );
        let binder_sess = resolve_move_session(&kernel, r_relay.move_handles[0]);

        let query_parcel = build_input_parcel(&0_i32.to_le_bytes());
        mem.write_raw(BUF_A0_VA, &query_parcel);
        mem.write_raw(BUF_B0_VA, &[0u8; 64]);
        let mut tx_in = [0u8; 12];
        write_bytes_at(&mut tx_in, 0, &binder_id.to_le_bytes());
        write_bytes_at(&mut tx_in, 4, &9_u32.to_le_bytes());
        let a_desc = BufferDescriptorABW {
            size: query_parcel.len() as u64,
            address: BUF_A0_VA,
            flags: 0,
        };
        let b_desc = BufferDescriptorABW {
            size: 64,
            address: BUF_B0_VA,
            flags: 0,
        };
        let r_auto_ab = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            binder_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[a_desc], &[b_desc], &[], 3, &tx_in),
        );
        assert_eq!(r_auto_ab.result, ResultCode::SUCCESS);
        let reply_b = mem.read_raw(BUF_B0_VA, 64);
        assert_eq!(read_i32_le(parse_reply_data(&reply_b), 0), Some(1280));

        // Direct check: TransactParcelAuto with zero B/C capacities leaves out_buffers_c empty
        let driver = HosBinderDriver::new("vi:m", Arc::clone(&vi_state));
        let empty_out_req = IpcRequest {
            is_tipc: false,
            cmd_id: 3,
            caller_pid: None,
            raw_in: &tx_in,
            buffers_x: &[],
            buffers_a: std::slice::from_ref(&query_parcel),
            buffer_b_lens: &[],
            buffer_c_lens: &[],
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
        };
        let resp_no_out = driver.handle_transact_inner(None, &empty_out_req, true);
        assert_eq!(resp_no_out.out_buffers_b.len(), 0);
        assert_eq!(resp_no_out.out_buffers_c.len(), 0);

        // AdjustRefcount (1) weak (type 0) and strong (type 1)
        let mut adj_weak = [0u8; 12];
        write_bytes_at(&mut adj_weak, 0, &binder_id.to_le_bytes());
        write_bytes_at(&mut adj_weak, 4, &3_i32.to_le_bytes());
        write_bytes_at(&mut adj_weak, 8, &0_i32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                binder_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &adj_weak),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut adj_strong = [0u8; 12];
        write_bytes_at(&mut adj_strong, 0, &binder_id.to_le_bytes());
        write_bytes_at(&mut adj_strong, 4, &4_i32.to_le_bytes());
        write_bytes_at(&mut adj_strong, 8, &1_i32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                binder_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &adj_strong),
            )
            .result,
            ResultCode::SUCCESS
        );
        {
            let guard = vi_state.lock().expect("lock");
            let b = guard.binder(binder_id).expect("binder");
            assert_eq!(b.weak_refcount, 3);
            assert_eq!(b.strong_refcount, 4);
        }

        // GetNativeHandle (2) acquires a service ref on the owned KEvent; reclaiming binder_sess
        // invokes HosBinderDriver::on_close and drops that service ref back to 0.
        let mut nh_in = [0u8; 8];
        write_bytes_at(&mut nh_in, 0, &binder_id.to_le_bytes());
        write_bytes_at(&mut nh_in, 4, &0x0F_u32.to_le_bytes());
        let r_nh = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            binder_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &nh_in),
        );
        assert_eq!(r_nh.result, ResultCode::SUCCESS);
        let ev_obj = resolve_move_session(&kernel, r_nh.copy_handles[0]);
        assert_eq!(kernel.service_ref_count(ev_obj), 1);

        router.reclaim_session(&mut kernel, binder_sess);
        assert_eq!(kernel.service_ref_count(ev_obj), 0);
    }

    #[test]
    fn unknown_binder_transaction_records_gap_and_preserves_causal_pointer() {
        use crate::ipc::{ServiceGapKey, ServiceGapKind};

        let vi_state = Arc::new(Mutex::new(ViState::new()));
        let (_, binder_id) = vi_state
            .lock()
            .expect("lock")
            .create_stray_layer(DEFAULT_DISPLAY_ID)
            .expect("stray layer");

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let st_clone = Arc::clone(&vi_state);
        router
            .registry_mut()
            .register("vi:u", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::User,
                    Arc::clone(&st_clone),
                ))
            })
            .expect("register");
        let (_, root_sess) = open_direct_session(&mut kernel, &mut router, "vi:u");
        let mut mem = MockGuestMem::new();

        // GetDisplayService -> GetRelayService (IHOSBinderDriver).
        let r_ads = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &0_u32.to_le_bytes()),
        );
        let ads_sess = resolve_move_session(&kernel, r_ads.move_handles[0]);
        let r_binder = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ads_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
        );
        let binder_sess = resolve_move_session(&kernel, r_binder.move_handles[0]);

        let parcel = build_input_parcel(&[]);
        mem.write_raw(BUF_A0_VA, &parcel);
        let desc_a = BufferDescriptorABW {
            size: u64::try_from(parcel.len()).expect("len"),
            address: BUF_A0_VA,
            flags: 0,
        };
        let desc_b = BufferDescriptorABW {
            size: 64,
            address: BUF_B0_VA,
            flags: 0,
        };

        for (cmd_id, code) in [(0_u32, 99_u32), (3_u32, 100_u32)] {
            let mut raw = [0u8; 12];
            write_bytes_at(&mut raw, 0, &binder_id.to_le_bytes());
            write_bytes_at(&mut raw, 4, &code.to_le_bytes());
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                binder_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[desc_a], &[desc_b], &[], cmd_id, &raw),
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let reply = mem.read_raw(BUF_B0_VA, 20);
            assert_eq!(
                read_i32_le(&reply, PARCEL_HEADER_SIZE),
                Some(BinderStatus::InvalidOperation as i32)
            );
        }

        // Causal pointer must survive CMIF ResultCode::SUCCESS and mark code 100.
        assert!(router.mark_last_causal());
        let key_99 = ServiceGapKey {
            service_name: String::from("vi:u:binder"),
            cmd_id: 99,
            gap_kind: ServiceGapKind::UnimplementedCommand,
        };
        let key_100 = ServiceGapKey {
            service_name: String::from("vi:u:binder"),
            cmd_id: 100,
            gap_kind: ServiceGapKind::UnimplementedCommand,
        };
        let e99 = router.gaps().get(&key_99).expect("gap 99");
        assert_eq!(e99.hit_count, 1);
        assert!(!e99.triggered_fault_or_break);
        assert!(e99.wire_summary.is_some());

        let e100 = router.gaps().get(&key_100).expect("gap 100");
        assert_eq!(e100.hit_count, 1);
        assert!(e100.triggered_fault_or_break);
    }

    #[test]
    fn vi_state_total_queued_frames_preserved_across_layer_destruction() {
        assert_eq!(HEADLESS_BUFFER_QUEUE_MODE, "headless-auto-recycle");

        let mut state = ViState::new();
        assert_eq!(state.total_queued_frames(), 0);
        let (layer_id, binder_id) = state
            .create_stray_layer(DEFAULT_DISPLAY_ID)
            .expect("stray layer");

        // Dequeue (code 3) -> RequestBuffer (code 1) -> QueueBuffer (code 7) twice.
        let mut deq_body = Vec::new();
        for w in [0_u32, 0, 0, 0, 0] {
            deq_body.extend_from_slice(&w.to_le_bytes());
        }
        let deq_parcel = build_input_parcel(&deq_body);

        for expected_total in 1_u64..=2 {
            let (deq_reply, _) = state
                .transact_binder(binder_id, 3, &deq_parcel)
                .expect("dequeue");
            let slot = read_i32_le(&deq_reply, PARCEL_HEADER_SIZE).expect("slot");

            let req_parcel = build_input_parcel(&slot.to_le_bytes());
            let (_, req_status) = state
                .transact_binder(binder_id, 1, &req_parcel)
                .expect("request");
            assert_eq!(req_status, BinderStatus::NoError);

            let mut q_body = Vec::new();
            q_body.extend_from_slice(&slot.to_le_bytes());
            q_body.extend_from_slice(
                &u32::try_from(QUEUE_BUFFER_INPUT_SIZE)
                    .expect("size")
                    .to_le_bytes(),
            );
            q_body.extend_from_slice(&0_u32.to_le_bytes()); // fd_count
            q_body.extend_from_slice(&[0u8; QUEUE_BUFFER_INPUT_SIZE]);
            let q_parcel = build_input_parcel(&q_body);
            let (_, q_status) = state
                .transact_binder(binder_id, 7, &q_parcel)
                .expect("queue");
            assert_eq!(q_status, BinderStatus::NoError);
            assert_eq!(state.total_queued_frames(), expected_total);
        }

        // Destroying the layer removes its binder queue, but monotonic total_queued_frames stays 2.
        state.destroy_stray_layer(layer_id).expect("destroy");
        assert_eq!(state.binder_count(), 0);
        assert_eq!(state.total_queued_frames(), 2);
    }

    #[test]
    fn get_indirect_layer_image_required_memory_info_rounds_and_validates() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(ViState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("vi:m", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::Manager,
                    Arc::clone(&s),
                ))
            })
            .expect("register vi:m");
        let (_gh, vi_sess) = open_direct_session(&mut kernel, &mut router, "vi:m");
        let mut mem = MockGuestMem::new();

        // Open IApplicationDisplayService via vi:m cmd 2 (policy = User = 0).
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &0_u32.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, vi_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let disp_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // 1280x720 * 4 = 3,686,400 = 0x384000 -> rounded up to 0x20000 = 0x3A0000; align = 0x1000.
        let mut raw_in = Vec::new();
        raw_in.extend_from_slice(&1280_i64.to_le_bytes());
        raw_in.extend_from_slice(&720_i64.to_le_bytes());
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2460, &raw_in);
        let resp = send_cmif(&mut router, &mut kernel, caller, disp_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[0..8].try_into().expect("i64")),
            0x3A_0000
        );
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[8..16].try_into().expect("i64")),
            0x1000
        );

        // Exact boundary 128x256 * 4 = 0x20000 -> stays 0x20000 (not 0x40000).
        let mut exact_in = Vec::new();
        exact_in.extend_from_slice(&128_i64.to_le_bytes());
        exact_in.extend_from_slice(&256_i64.to_le_bytes());
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2460, &exact_in);
        let resp = send_cmif(&mut router, &mut kernel, caller, disp_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[0..8].try_into().expect("i64")),
            0x2_0000
        );

        // Minimal positive 1x1 * 4 = 4 -> rounds up to 0x20000.
        assert_eq!(compute_indirect_layer_image_size(1, 1), Some(0x2_0000));

        // Zero, negative, overflow, and truncated inputs fail cleanly.
        for (w, h) in [
            (0_i64, 720_i64),
            (1280, 0),
            (-1, 720),
            (1280, -1),
            (i64::MAX, 2),
        ] {
            let mut bad = Vec::new();
            bad.extend_from_slice(&w.to_le_bytes());
            bad.extend_from_slice(&h.to_le_bytes());
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2460, &bad);
            let resp = send_cmif(&mut router, &mut kernel, caller, disp_sess, &mut mem, &req);
            assert_eq!(resp.result, ResultCode::VI_OPERATION_FAILED);
        }
        // Truncated raw_in (< 16 bytes) rejected directly with CMIF_INVALID_IN_RAW_SIZE.
        let short_req = IpcRequest {
            cmd_id: 2460,
            is_tipc: false,
            raw_in: &1280_i64.to_le_bytes(),
            caller_pid: None,
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
            buffers_x: &[],
            buffers_a: &[],
            buffer_b_lens: &[],
            buffer_c_lens: &[],
        };
        assert_eq!(
            ApplicationDisplayService::handle_get_indirect_layer_image_required_memory_info(
                &short_req
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
    }

    #[test]
    fn binder_get_buffer_history_tracks_8_newest_first_and_validates_request() {
        let mut q = BinderBufferQueue::new();

        // Request <= 0 or missing returns inner BadValue + count 0 + trailing NoError.
        for bad_req in [0_i32, -1, i32::MIN] {
            let parcel = build_input_parcel(&bad_req.to_le_bytes());
            let reply = q.transact(17, &parcel);
            let body = &reply[PARCEL_HEADER_SIZE..];
            assert_eq!(
                i32::from_le_bytes(body[0..4].try_into().expect("i32")),
                BinderStatus::BadValue as i32
            );
            assert_eq!(i32::from_le_bytes(body[4..8].try_into().expect("i32")), 0);
            assert_eq!(
                i32::from_le_bytes(body[8..12].try_into().expect("i32")),
                BinderStatus::NoError as i32
            );
        }
        let empty_parcel = build_input_parcel(&[]);
        let empty_reply = q.transact(17, &empty_parcel);
        assert_eq!(
            i32::from_le_bytes(
                empty_reply[PARCEL_HEADER_SIZE..PARCEL_HEADER_SIZE + 4]
                    .try_into()
                    .expect("i32")
            ),
            BinderStatus::BadValue as i32
        );

        // Empty history with positive request returns NoError + count 0.
        let reply = q.transact(17, &build_input_parcel(&4_i32.to_le_bytes()));
        let body = &reply[PARCEL_HEADER_SIZE..];
        assert_eq!(
            i32::from_le_bytes(body[0..4].try_into().expect("i32")),
            BinderStatus::NoError as i32
        );
        assert_eq!(i32::from_le_bytes(body[4..8].try_into().expect("i32")), 0);

        // Queue 10 frames with distinct timestamps so ring buffer evicts frames 1..=2 and keeps 3..=10.
        for frame_idx in 1_u64..=10 {
            let mut dq_in = Vec::new();
            dq_in.extend_from_slice(&0_u32.to_le_bytes());
            dq_in.extend_from_slice(&1280_u32.to_le_bytes());
            dq_in.extend_from_slice(&720_u32.to_le_bytes());
            dq_in.extend_from_slice(&1_u32.to_le_bytes());
            dq_in.extend_from_slice(&0_u32.to_le_bytes());
            let dq_reply = q.transact(3, &build_input_parcel(&dq_in));
            let slot = i32::from_le_bytes(
                dq_reply[PARCEL_HEADER_SIZE..PARCEL_HEADER_SIZE + 4]
                    .try_into()
                    .expect("slot"),
            );
            let _ = q.transact(1, &build_input_parcel(&slot.to_le_bytes()));

            let mut q_input = [0u8; QUEUE_BUFFER_INPUT_SIZE];
            let ts = i64::try_from(frame_idx).expect("i64") * 16_666_666;
            q_input[0..8].copy_from_slice(&ts.to_le_bytes());
            let mut q_body = Vec::new();
            q_body.extend_from_slice(&slot.to_le_bytes());
            q_body.extend_from_slice(
                &u32::try_from(QUEUE_BUFFER_INPUT_SIZE)
                    .expect("size")
                    .to_le_bytes(),
            );
            q_body.extend_from_slice(&0_u32.to_le_bytes());
            q_body.extend_from_slice(&q_input);
            let _ = q.transact(7, &build_input_parcel(&q_body));
        }

        // Request 16 -> clamped to 8 entries, ordered newest-first (frame 10 down to 3).
        let reply = q.transact(17, &build_input_parcel(&16_i32.to_le_bytes()));
        let body = &reply[PARCEL_HEADER_SIZE..];
        assert_eq!(
            i32::from_le_bytes(body[0..4].try_into().expect("i32")),
            BinderStatus::NoError as i32
        );
        assert_eq!(i32::from_le_bytes(body[4..8].try_into().expect("i32")), 8);
        for i in 0..8usize {
            let off = 8 + i * BUFFER_HISTORY_INFO_SIZE;
            let expected_frame = 10_u64 - u64::try_from(i).expect("u64");
            let expected_ts = i64::try_from(expected_frame).expect("i64") * 16_666_666;
            let frame_num = u64::from_le_bytes(body[off..off + 8].try_into().expect("u64"));
            let q_time = i64::from_le_bytes(body[off + 8..off + 16].try_into().expect("i64"));
            let p_time = i64::from_le_bytes(body[off + 16..off + 24].try_into().expect("i64"));
            let st = u32::from_le_bytes(body[off + 24..off + 28].try_into().expect("u32"));
            assert_eq!(frame_num, expected_frame);
            assert_eq!(q_time, expected_ts);
            assert_eq!(p_time, expected_ts);
            assert_eq!(st, BufferSlotState::Acquired as u32);
        }
        let trailing_off = 8 + 8 * BUFFER_HISTORY_INFO_SIZE;
        assert_eq!(
            i32::from_le_bytes(
                body[trailing_off..trailing_off + 4]
                    .try_into()
                    .expect("i32")
            ),
            BinderStatus::NoError as i32
        );

        // Request 3 -> returns only the 3 newest frames (10, 9, 8).
        let reply3 = q.transact(17, &build_input_parcel(&3_i32.to_le_bytes()));
        let body3 = &reply3[PARCEL_HEADER_SIZE..];
        assert_eq!(i32::from_le_bytes(body3[4..8].try_into().expect("i32")), 3);
        assert_eq!(
            u64::from_le_bytes(body3[8..16].try_into().expect("u64")),
            10
        );
        assert_eq!(
            u64::from_le_bytes(
                body3[8 + 2 * BUFFER_HISTORY_INFO_SIZE..16 + 2 * BUFFER_HISTORY_INFO_SIZE]
                    .try_into()
                    .expect("u64")
            ),
            8
        );
    }

    #[test]
    fn vi_state_vsync_tick_and_signal_due_events_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(ViState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("vi:m", move || {
                Box::new(ViRootService::with_state(
                    ViPermission::Manager,
                    Arc::clone(&s),
                ))
            })
            .expect("register vi:m");
        let (_gh, vi_sess) = open_direct_session(&mut kernel, &mut router, "vi:m");
        let mut mem = MockGuestMem::new();

        // Before any vsync event is registered, next_vsync_tick is None and signal_due returns 0.
        {
            let mut guard = state.lock().expect("lock");
            assert_eq!(guard.next_vsync_tick(0), None);
            assert_eq!(guard.signal_due_vsync_events(0, &mut kernel), 0);
        }

        // Open display service and acquire GetDisplayVsyncEvent (cmd 5202) at tick 100.
        kernel.set_system_tick(100);
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &0_u32.to_le_bytes());
        let resp = send_cmif(&mut router, &mut kernel, caller, vi_sess, &mut mem, &req);
        let disp_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        let vsync_req = build_cmif_req(
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            5202,
            &DEFAULT_DISPLAY_ID.to_le_bytes(),
        );
        let vsync_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            disp_sess,
            &mut mem,
            &vsync_req,
        );
        assert_eq!(vsync_resp.result, ResultCode::SUCCESS);
        let ev_obj = resolve_move_session(&kernel, vsync_resp.copy_handles[0]);

        // Clear the initial signaled state to verify periodic re-signaling.
        kernel
            .objects_mut()
            .get_mut(ev_obj)
            .expect("event")
            .as_event_mut()
            .expect("KEvent")
            .signaled = false;

        {
            let mut guard = state.lock().expect("lock");
            // Idle timer-jump: next_vsync_tick(100) -> immediately signal at `due` without any
            // prior call to signal_due_vsync_events(100, ...) MUST signal the 1st VSync!
            let due = guard.next_vsync_tick(100).expect("armed deadline");
            assert_eq!(due, 100 + VSYNC_INTERVAL_TICKS);
            assert_eq!(guard.signal_due_vsync_events(due, &mut kernel), 1);
            assert!(
                kernel
                    .objects()
                    .get(ev_obj)
                    .expect("ev")
                    .as_event()
                    .expect("ev")
                    .signaled
            );
            assert_eq!(guard.next_vsync_tick(due), Some(due + VSYNC_INTERVAL_TICKS));

            // Before the next deadline, signal_due_vsync_events returns 0 without re-signaling.
            kernel
                .objects_mut()
                .get_mut(ev_obj)
                .expect("event")
                .as_event_mut()
                .expect("KEvent")
                .signaled = false;
            assert_eq!(guard.signal_due_vsync_events(due + 100, &mut kernel), 0);
            assert!(
                !kernel
                    .objects()
                    .get(ev_obj)
                    .expect("ev")
                    .as_event()
                    .expect("ev")
                    .signaled
            );

            // Jumping multiple intervals advances cleanly to the next boundary strictly after now_tick.
            let multi_due = due + VSYNC_INTERVAL_TICKS;
            let jump_tick = multi_due + 2 * VSYNC_INTERVAL_TICKS + 123;
            assert_eq!(guard.signal_due_vsync_events(jump_tick, &mut kernel), 1);
            assert_eq!(
                guard.next_vsync_tick(jump_tick),
                Some(multi_due + 3 * VSYNC_INTERVAL_TICKS)
            );
        }

        // Reclaiming display session unregisters the vsync event and clears next_vsync_tick.
        router.reclaim_session(&mut kernel, disp_sess);
        assert_eq!(state.lock().expect("lock").next_vsync_tick(0), None);
    }

    #[test]
    fn a_thread_that_wants_a_buffer_which_is_still_read_sleeps_alone() {
        let set = crate::services::ServiceSet::new();
        let mut router = IpcRouter::new().unwrap();
        router.attach_service_set(&set);
        let vi_state = set.vi_state();
        let (binder_id, last_shown) = {
            let mut vi = vi_state.lock().unwrap();
            let (_, binder_id) = vi.create_stray_layer(DEFAULT_DISPLAY_ID).unwrap();
            (binder_id, vi.set_async_present_mode(true))
        };
        let driver = move || Box::new(HosBinderDriver::new("vi:m", Arc::clone(&vi_state))) as _;
        (router.registry_mut().register("binder", driver)).unwrap();
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let thread = start_thread(&mut kernel, caller);
        let (_, session) = open_direct_session(&mut kernel, &mut router, "binder");
        let mut mem = MockGuestMem::new();
        let mut call =
            |router: &mut IpcRouter, kernel: &mut KernelState, code: u32, body: &[u8]| {
                let parcel = build_input_parcel(body);
                mem.write_raw(BUF_A0_VA, &parcel);
                let desc = |size: usize, address| BufferDescriptorABW {
                    size: u64::try_from(size).unwrap(),
                    address,
                    flags: 0,
                };
                let (a, b) = (desc(parcel.len(), BUF_A0_VA), desc(0x100, BUF_B0_VA));
                let raw = [binder_id.to_le_bytes(), code.to_le_bytes(), [0; 4]].concat();
                let request = build_cmif_req(false, &[], &[], &[a], &[b], &[], 0, &raw);
                let resp = send_cmif(router, kernel, thread, session, &mut mem, &request);
                assert_eq!(resp.result, ResultCode::SUCCESS);
                kernel.apply_reply_delay(thread);
                read_i32_le(&mem.read_raw(BUF_B0_VA, 20), PARCEL_HEADER_SIZE).unwrap()
            };
        let state = |kernel: &KernelState| {
            let object = kernel.objects().get(thread).unwrap();
            crate::kernel_objects::KObject::as_thread(object)
                .unwrap()
                .state
        };
        let dequeue = [0_u32, 1280, 720, 1, 0].map(u32::to_le_bytes).concat();
        for frame in 0..2 {
            let slot = call(&mut router, &mut kernel, 3, &dequeue);
            assert_eq!((slot, state(&kernel)), (frame, ThreadState::Running));
            call(&mut router, &mut kernel, 1, &slot.to_le_bytes());
            let queue = [&slot.to_le_bytes()[..], &build_queue_buffer_input(1, 0)].concat();
            call(&mut router, &mut kernel, 7, &queue);
        }
        let started = std::time::Instant::now();
        assert_eq!(call(&mut router, &mut kernel, 3, &dequeue), 0);
        assert!(started.elapsed().as_secs() < 4, "the service waited itself");
        // Long after the buffer left the screen, but the program still reads it.
        let _ = kernel.set_system_tick(u64::from(kernel.platform().cntfrq_hz));
        let now = kernel.system_tick();
        router.advance_periodic_events(now, &mut kernel);
        assert_eq!(state(&kernel), ThreadState::Sleeping);
        last_shown.store(1, Ordering::Release);
        router.advance_periodic_events(now, &mut kernel);
        assert_eq!(state(&kernel), ThreadState::Running);
    }

    #[test]
    fn a_session_stands_still_once_its_last_frame_was_shown() {
        let set = crate::services::ServiceSet::new();
        let mut router = IpcRouter::new().unwrap();
        router.attach_service_set(&set);
        let last_shown = {
            let vi_state = set.vi_state();
            let mut vi = vi_state.lock().unwrap();
            let (_, binder_id) = vi.create_stray_layer(DEFAULT_DISPLAY_ID).unwrap();
            let last_shown = vi.set_async_present_mode(true);
            let slot = 0_i32.to_le_bytes();
            let dequeue = [0_u32, 1280, 720, 1, 0].map(u32::to_le_bytes).concat();
            let queue = [&slot[..], &build_queue_buffer_input(1, 0)].concat();
            for (code, body) in [(3, dequeue), (1, slot.to_vec()), (7, queue)] {
                let parcel = build_input_parcel(&body);
                vi.transact_binder(binder_id, code, &parcel).unwrap();
            }
            assert_eq!(vi.total_queued_frames(), 1);
            last_shown
        };
        let notify = set.nvdrv_state().lock().unwrap().syncpoint_notify();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(50));
                last_shown.store(1, Ordering::Release);
                notify.bump_and_notify();
            });
            let started = std::time::Instant::now();
            router.stand_still(true);
            assert_eq!(last_shown.load(Ordering::Acquire), 1);
            assert!(started.elapsed().as_secs() < 4, "it waited for the limit");
        });
    }

    #[test]
    fn vi_state_frame_present_callback_fires_only_on_actual_queue_buffer() {
        let mut vi = ViState::new();
        let seen = Arc::new(Mutex::new(Vec::<u64>::new()));
        let seen_cb = Arc::clone(&seen);
        vi.set_frame_present_callback(Some(Arc::new(move |frame_num| {
            seen_cb.lock().expect("lock").push(frame_num);
        })));
        assert!(format!("{vi:?}").contains("FramePresentHook"));
        let disp_id = vi.open_display("Default").expect("open_display");
        let (layer_id, binder_id) = vi.create_stray_layer(disp_id).expect("create_stray_layer");
        assert!(layer_id > 0);

        // Non-present transaction (`CONNECT` = 10) must NOT fire the callback.
        let mut connect_body = Vec::new();
        connect_body.extend_from_slice(&0_u32.to_le_bytes()); // has_listener = false
        connect_body.extend_from_slice(&2_i32.to_le_bytes()); // api = EGL
        connect_body.extend_from_slice(&0_u32.to_le_bytes()); // producer_controlled_by_app
        let _ = vi.transact_binder(binder_id, 10, &build_input_parcel(&connect_body));
        assert!(seen.lock().expect("lock").is_empty());

        // QueueBuffer (`7`) after DequeueBuffer (`3`) fires with monotonic frame count `1`, `2`.
        for expected in [1_u64, 2_u64] {
            let mut dq_in = Vec::new();
            dq_in.extend_from_slice(&0_u32.to_le_bytes());
            dq_in.extend_from_slice(&1280_u32.to_le_bytes());
            dq_in.extend_from_slice(&720_u32.to_le_bytes());
            dq_in.extend_from_slice(&1_u32.to_le_bytes());
            dq_in.extend_from_slice(&0_u32.to_le_bytes());
            let (dq_reply, _) = vi
                .transact_binder(binder_id, 3, &build_input_parcel(&dq_in))
                .expect("dequeue");
            let slot = i32::from_le_bytes(
                dq_reply[PARCEL_HEADER_SIZE..PARCEL_HEADER_SIZE + 4]
                    .try_into()
                    .expect("slot"),
            );
            let _ = vi.transact_binder(binder_id, 1, &build_input_parcel(&slot.to_le_bytes()));

            let mut q_body = Vec::new();
            q_body.extend_from_slice(&slot.to_le_bytes());
            q_body.extend_from_slice(
                &u32::try_from(QUEUE_BUFFER_INPUT_SIZE)
                    .expect("size")
                    .to_le_bytes(),
            );
            q_body.extend_from_slice(&0_u32.to_le_bytes());
            q_body.extend_from_slice(&[0u8; QUEUE_BUFFER_INPUT_SIZE]);
            let _ = vi.transact_binder(binder_id, 7, &build_input_parcel(&q_body));
            assert_eq!(vi.total_queued_frames(), expected);
        }
        assert_eq!(*seen.lock().expect("lock"), vec![1, 2]);
    }

    #[test]
    fn vi_state_presented_frame_info_decodes_nv_graphic_buffer_and_queue_input() {
        // Direct decoder coverage for all offsets and fallback branches.
        assert!(
            decode_presented_frame_info(1, &[0u8; 0x78], &[0u8; QUEUE_BUFFER_INPUT_SIZE]).is_none()
        );
        assert!(
            decode_presented_frame_info(1, &[0u8; NV_GRAPHIC_BUFFER_SIZE], &[0u8; 0x24]).is_none()
        );

        let mut vi = ViState::new();
        let seen_nums = Arc::new(Mutex::new(Vec::<u64>::new()));
        let seen_infos = Arc::new(Mutex::new(Vec::<PresentedFrameInfo>::new()));
        let nums_cb = Arc::clone(&seen_nums);
        let infos_cb = Arc::clone(&seen_infos);
        vi.set_frame_present_callback(Some(Arc::new(move |n| {
            nums_cb.lock().expect("lock").push(n);
        })));
        vi.set_frame_present_info_callback(Some(Arc::new(move |info| {
            infos_cb.lock().expect("lock").push(info);
        })));
        assert!(format!("{vi:?}").contains("FramePresentInfoHook"));

        let disp_id = vi.open_display("Default").expect("open_display");
        let (_, binder1) = vi.create_stray_layer(disp_id).expect("layer1");
        let (_, binder2) = vi.create_stray_layer(disp_id).expect("layer2");

        // Preallocate slot 0 on binder1 with explicit stride, buffer_id (+0x2C), external_format, offset.
        let mut gbuf1 = vec![0u8; NV_GRAPHIC_BUFFER_SIZE];
        write_bytes_at(&mut gbuf1, 0x04, &1280_u32.to_le_bytes());
        write_bytes_at(&mut gbuf1, 0x08, &720_u32.to_le_bytes());
        write_bytes_at(&mut gbuf1, 0x0C, &1344_u32.to_le_bytes()); // explicit stride
        write_bytes_at(&mut gbuf1, 0x10, &1_u32.to_le_bytes()); // format = RGBA8888
        write_bytes_at(&mut gbuf1, 0x2C, &0x11_u32.to_le_bytes()); // buffer_id (preferred)
        write_bytes_at(&mut gbuf1, 0x48, &5_u32.to_le_bytes()); // external_format = BGRA8888
        write_bytes_at(&mut gbuf1, 0x74, &0x22_u32.to_le_bytes()); // handle (ignored since buffer_id != 0)
        write_bytes_at(&mut gbuf1, 0x78, &0x4000_u32.to_le_bytes()); // offset

        let set_prealloc = |vi: &mut ViState, binder_id: i32, buf: &[u8]| {
            let mut body = Vec::new();
            body.extend_from_slice(&0_i32.to_le_bytes()); // slot 0
            body.extend_from_slice(&1_u32.to_le_bytes()); // is_valid = 1
            body.extend_from_slice(&u32::try_from(buf.len()).expect("len").to_le_bytes());
            body.extend_from_slice(&0_u32.to_le_bytes()); // fd_count = 0
            body.extend_from_slice(buf);
            let (_, status) = vi
                .transact_binder(binder_id, 14, &build_input_parcel(&body))
                .expect("set_preallocated");
            assert_eq!(status, BinderStatus::NoError);
        };
        set_prealloc(&mut vi, binder1, &gbuf1);

        let queue_frame = |vi: &mut ViState,
                           binder_id: i32,
                           w: u32,
                           h: u32,
                           fmt: u32,
                           crop: [i32; 4],
                           q_transform: u32,
                           sticky_transform: u32| {
            let mut dq_in = Vec::new();
            dq_in.extend_from_slice(&0_u32.to_le_bytes());
            dq_in.extend_from_slice(&w.to_le_bytes());
            dq_in.extend_from_slice(&h.to_le_bytes());
            dq_in.extend_from_slice(&fmt.to_le_bytes());
            dq_in.extend_from_slice(&0_u32.to_le_bytes());
            let (dq_reply, _) = vi
                .transact_binder(binder_id, 3, &build_input_parcel(&dq_in))
                .expect("dequeue");
            let slot = i32::from_le_bytes(
                dq_reply[PARCEL_HEADER_SIZE..PARCEL_HEADER_SIZE + 4]
                    .try_into()
                    .expect("slot"),
            );
            let _ = vi.transact_binder(binder_id, 1, &build_input_parcel(&slot.to_le_bytes()));

            let mut q_input = [0u8; QUEUE_BUFFER_INPUT_SIZE];
            write_bytes_at(&mut q_input, 0x0C, &crop[0].to_le_bytes());
            write_bytes_at(&mut q_input, 0x10, &crop[1].to_le_bytes());
            write_bytes_at(&mut q_input, 0x14, &crop[2].to_le_bytes());
            write_bytes_at(&mut q_input, 0x18, &crop[3].to_le_bytes());
            write_bytes_at(&mut q_input, 0x20, &q_transform.to_le_bytes());
            write_bytes_at(&mut q_input, 0x24, &sticky_transform.to_le_bytes());

            let mut q_body = Vec::new();
            q_body.extend_from_slice(&slot.to_le_bytes());
            q_body.extend_from_slice(
                &u32::try_from(QUEUE_BUFFER_INPUT_SIZE)
                    .expect("size")
                    .to_le_bytes(),
            );
            q_body.extend_from_slice(&0_u32.to_le_bytes());
            q_body.extend_from_slice(&q_input);
            let (_, status) = vi
                .transact_binder(binder_id, 7, &build_input_parcel(&q_body))
                .expect("queue");
            assert_eq!(status, BinderStatus::NoError);
        };

        // Frame 1 on binder1: explicit stride, buffer_id, queue_transform (overrides sticky).
        queue_frame(&mut vi, binder1, 1280, 720, 1, [4, 8, 640, 360], 0x02, 0x01);

        // Frame 2 on binder2: fallback stride (0 -> width), fallback handle (+0x74), fallback sticky_transform.
        let mut gbuf2 = vec![0u8; NV_GRAPHIC_BUFFER_SIZE];
        write_bytes_at(&mut gbuf2, 0x04, &640_u32.to_le_bytes());
        write_bytes_at(&mut gbuf2, 0x08, &480_u32.to_le_bytes());
        write_bytes_at(&mut gbuf2, 0x0C, &0_u32.to_le_bytes()); // stride fallback -> 640
        write_bytes_at(&mut gbuf2, 0x10, &2_u32.to_le_bytes()); // format = RGBX8888
        write_bytes_at(&mut gbuf2, 0x2C, &0_u32.to_le_bytes()); // buffer_id = 0 -> fallback to +0x74
        write_bytes_at(&mut gbuf2, 0x48, &0_u32.to_le_bytes()); // external_format = 0
        write_bytes_at(&mut gbuf2, 0x74, &0x33_u32.to_le_bytes()); // handle
        write_bytes_at(&mut gbuf2, 0x78, &0x8000_u32.to_le_bytes()); // offset
        set_prealloc(&mut vi, binder2, &gbuf2);

        queue_frame(&mut vi, binder2, 640, 480, 2, [0, 0, 0, 0], 0, 0x01);

        assert_eq!(*seen_nums.lock().expect("lock"), vec![1, 2]);
        let infos = seen_infos.lock().expect("lock").clone();
        assert_eq!(
            infos,
            vec![
                PresentedFrameInfo {
                    frame_number: 1,
                    width: 1280,
                    height: 720,
                    stride: 1344,
                    format: 1,
                    external_format: 5,
                    buffer_handle: 0x11,
                    offset: 0x4000,
                    transform: 0x02,
                    crop: [4, 8, 640, 360],
                    fences: [None; MAX_ACQUIRE_FENCES],
                    swap_interval: 1,
                    refresh_hz: 60,
                },
                PresentedFrameInfo {
                    frame_number: 2, // session total_queued_frames, NOT binder2's local frame_counter (1)!
                    width: 640,
                    height: 480,
                    stride: 640,
                    format: 2,
                    external_format: 0,
                    buffer_handle: 0x33,
                    offset: 0x8000,
                    transform: 0x01,
                    crop: [0, 0, 0, 0],
                    fences: [None; MAX_ACQUIRE_FENCES],
                    swap_interval: 1,
                    refresh_hz: 60,
                },
            ]
        );
        assert_eq!(
            vi.binder(binder2)
                .expect("binder2")
                .last_presented_frame_info()
                .map(|i| i.buffer_handle),
            Some(0x33)
        );
    }

    #[test]
    fn every_fence_of_a_queued_frame_is_kept() {
        let mut gbuf = vec![0u8; NV_GRAPHIC_BUFFER_SIZE];
        write_bytes_at(&mut gbuf, 0x04, &1280_u32.to_le_bytes());
        let mut q = [0u8; QUEUE_BUFFER_INPUT_SIZE];
        for (i, (id, threshold)) in [(1_i32, 10_u32), (-1, 0), (3, 30), (4, 40)]
            .iter()
            .enumerate()
        {
            write_bytes_at(&mut q, 52 + i * 8, &id.to_le_bytes());
            write_bytes_at(&mut q, 56 + i * 8, &threshold.to_le_bytes());
        }
        for (count, fences) in [
            (0_u32, [None; MAX_ACQUIRE_FENCES]),
            (1, [Some((1, 10)), None, None, None]),
            (3, [Some((1, 10)), None, Some((3, 30)), None]),
            // The list holds four, whatever the count says.
            (
                u32::MAX,
                [Some((1, 10)), None, Some((3, 30)), Some((4, 40))],
            ),
        ] {
            write_bytes_at(&mut q, 48, &count.to_le_bytes());
            let info = decode_presented_frame_info(1, &gbuf, &q).expect("decode");
            assert_eq!(info.fences, fences, "{count}");
        }
    }

    #[test]
    fn presented_frame_info_decodes_swap_interval_and_computes_target_fps() {
        let mut gbuf = vec![0u8; NV_GRAPHIC_BUFFER_SIZE];
        write_bytes_at(&mut gbuf, 0x04, &1280_u32.to_le_bytes());
        write_bytes_at(&mut gbuf, 0x08, &720_u32.to_le_bytes());
        write_bytes_at(&mut gbuf, 0x10, &1_u32.to_le_bytes());

        let decode_for = |raw_interval: i32| {
            let mut q = [0u8; QUEUE_BUFFER_INPUT_SIZE];
            write_bytes_at(&mut q, 0x2C, &raw_interval.to_le_bytes());
            decode_presented_frame_info(1, &gbuf, &q).expect("decode")
        };

        let info_60 = decode_for(1);
        assert_eq!(info_60.swap_interval, 1);
        assert_eq!(info_60.refresh_hz, 60);
        assert_eq!(info_60.target_fps(), 60);

        let info_30 = decode_for(2);
        assert_eq!(info_30.swap_interval, 2);
        assert_eq!(info_30.refresh_hz, 60);
        assert_eq!(info_30.target_fps(), 30);

        // Unlocked (0) and speed-scale (>=5) normalize to 1 (60 FPS).
        assert_eq!(decode_for(0).target_fps(), 60);
        assert_eq!(decode_for(5).target_fps(), 60);

        let mut info_120 = info_60;
        info_120.refresh_hz = 120;
        assert_eq!(info_120.target_fps(), 120);
        info_120.swap_interval = 2;
        assert_eq!(info_120.target_fps(), 60);
    }
}
